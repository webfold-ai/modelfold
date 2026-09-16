//! OCR via TokenCountLM with a REAL ViT patch encoder — fontdue rasterizes TrueType
//! fonts to pixels, a uniform patch grid is quantized to the trinity alphabet, and the
//! count fold learns `P(char | visual + linguistic context)` in one pass, zero params.
//!
//! This is NOT glyph encoding. There are no per-character bitmap templates. Each
//! character's pixels come from `font.rasterize(c, px)` on a real `.ttf`, composited
//! left-to-right into one continuous grayscale line image. A uniform PATCH×PATCH grid
//! is laid over the whole line — every block mean-quantized to ternary (dark/boundary/
//! light), regardless of character boundaries. The per-character patch strip (the grid
//! columns the character's ink covers, all rows) is then interleaved with the character
//! label, exactly as `ocr_fold` interleaves a profile.
//!
//! Because the same character renders to DIFFERENT patch patterns across fonts and pixel
//! sizes, the fold must generalize over the visual shape — it cannot memorize a fixed
//! glyph bitmap. Inference is the same guided decode as `ocr_fold`: render the held-out
//! line with a freshly chosen font/size, extract per-character patches, feed them as
//! context, `reader.argmax` predicts each character. No gradient, no glyph matching.
//!
//!   cargo run -p modelfold --release --example ocr_vit_fold -- [--lines N] [--order K] [--patch P]

use modelfold::TokenCountLM;
use std::time::Instant;

// ── The trinity alphabet (patch tokens) ──────────────────────────────────────

/// Dark patch mean — solid ink fill (a glyph stroke covering the block).
const NEG: u32 = 0;
/// Boundary patch mean — anti-aliased edge / partial ink.
const ZERO: u32 = 1;
/// Light patch mean — background (no ink).
const POS: u32 = 2;

/// Character labels start above the ternary alphabet.
const CHAR_BASE: u32 = 3;

/// Patch side in pixels. The grid is uniform: every PATCH×PATCH block is quantized.
const PATCH: usize = 4;

/// Buffer height. 16 px ⇒ 4 patch rows; keeps the per-character patch strip small
/// enough that a modest context order spans several characters of evidence.
const BUF_H: usize = 16;

/// Generous render width; cropped to the line's actual advance after rasterization.
const MAX_W: usize = 1024;

/// The full vocabulary: 3 ternary + 256 (Latin-1).
const VOCAB: usize = 3 + 256;

/// Quantization thresholds (block mean, 0=black .. 1=white).
const DARK_BELOW: f64 = 0.35;
const LIGHT_ABOVE: f64 = 0.65;

// ── Real fonts: load every .ttf that is present on this machine ───────────────

/// The font paths actually installed (Lato is not present on this host, so the
/// 5 fonts below are what `fontdue` rasterizes). Training cycles through all of them
/// so the fold must generalize across sans/serif/mono shapes.
fn font_paths() -> Vec<&'static str> {
    let candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    ];
    candidates
        .iter()
        .filter(|p| std::path::Path::new(p).exists())
        .copied()
        .collect()
}

// ── Render one text line to a grayscale buffer via fontdue ────────────────────

/// Rasterize `text` with `font` at `px` and composite the glyphs left-to-right into a
/// flat grayscale buffer (0.0 = black ink, 1.0 = white background). Returns the buffer
/// cropped to the line's effective width (rounded up to a PATCH multiple) plus the
/// `(x_start, x_end)` pixel range of each source character.
///
/// The crop width `effective_w` is the only thing that varies the patch-column count of
/// a character across fonts/sizes: a wider glyph owns more patch columns.
fn render_line(
    font: &fontdue::Font,
    text: &str,
    px: f32,
) -> (Vec<f32>, usize, Vec<(usize, usize)>) {
    let baseline = (BUF_H as f32 * 0.8) as i32;
    let mut buf = vec![1.0f32; MAX_W * BUF_H]; // white background
    let mut pen = 0.0f32;
    let mut char_ranges = Vec::with_capacity(text.len());

    for c in text.chars() {
        let x_start = pen.round() as usize;
        let (m, cov) = font.rasterize(c, px);
        // Blit the coverage bitmap: bitmap row 0 is the glyph's top edge.
        for y in 0..m.height {
            for x in 0..m.width {
                let gx = (pen.round() as i32) + m.xmin + x as i32;
                let gy = baseline - m.ymin - m.height as i32 + y as i32;
                if gx >= 0 && (gx as usize) < MAX_W && gy >= 0 && (gy as usize) < BUF_H {
                    let cov_f = cov[y * m.width + x] as f32 / 255.0;
                    let px_val = 1.0 - cov_f; // ink darkens
                    let i = (gy as usize) * MAX_W + gx as usize;
                    if px_val < buf[i] {
                        buf[i] = px_val; // min-blend in case adjacent glyphs touch
                    }
                }
            }
        }
        pen += m.advance_width;
        let x_end = pen.round() as usize;
        char_ranges.push((x_start, x_end));
    }

    // Crop to the used width, rounded up to a PATCH multiple so the grid is clean.
    let used_w = pen.round().max(1.0) as usize;
    let mut effective_w = ((used_w + PATCH - 1) / PATCH) * PATCH;
    if effective_w == 0 {
        effective_w = PATCH;
    }
    if effective_w > MAX_W {
        effective_w = MAX_W;
    }
    let mut cropped = vec![1.0f32; effective_w * BUF_H];
    for y in 0..BUF_H {
        for x in 0..effective_w {
            cropped[y * effective_w + x] = buf[y * MAX_W + x];
        }
    }
    (cropped, effective_w, char_ranges)
}

// ── Uniform patch grid → ternary tokens ──────────────────────────────────────

/// Quantize every PATCH×PATCH block of the (effective_w × BUF_H) buffer to one ternary
/// token. Returns the full grid in row-major order.
fn patch_grid(buf: &[f32], effective_w: usize) -> Vec<u32> {
    let n_cols = effective_w / PATCH;
    let n_rows = BUF_H / PATCH;
    let mut tokens = Vec::with_capacity(n_cols * n_rows);
    for py in 0..n_rows {
        for px in 0..n_cols {
            let mut sum = 0.0f64;
            let mut n = 0usize;
            for y in (py * PATCH)..((py + 1) * PATCH) {
                for x in (px * PATCH)..((px + 1) * PATCH) {
                    sum += buf[y * effective_w + x] as f64;
                    n += 1;
                }
            }
            let mean = sum / n.max(1) as f64;
            tokens.push(if mean < DARK_BELOW {
                NEG
            } else if mean > LIGHT_ABOVE {
                POS
            } else {
                ZERO
            });
        }
    }
    tokens
}

/// Extract the per-character patch strips from the full grid. For a character whose
/// ink spans pixel columns `[x_start, x_end)`, its strip is every grid column whose
/// x-range overlaps that interval, across all patch rows — emitted row-major.
/// Wider characters (more advance width) own more patch columns.
fn char_strips(grid: &[u32], effective_w: usize, char_ranges: &[(usize, usize)]) -> Vec<Vec<u32>> {
    let n_cols = effective_w / PATCH;
    let n_rows = BUF_H / PATCH;
    let mut out = Vec::with_capacity(char_ranges.len());
    for &(x_start, x_end) in char_ranges {
        if x_end <= x_start {
            out.push(vec![POS; n_rows]); // zero-advance char: blank column strip
            continue;
        }
        let col_lo = (x_start / PATCH).min(n_cols.saturating_sub(1));
        let col_hi_excl = (((x_end + PATCH - 1) / PATCH).min(n_cols)).max(col_lo + 1);
        let mut strip = Vec::with_capacity((col_hi_excl - col_lo) * n_rows);
        for row in 0..n_rows {
            for col in col_lo..col_hi_excl {
                strip.push(grid[row * n_cols + col]);
            }
        }
        out.push(strip);
    }
    out
}

// ── Stream construction ───────────────────────────────────────────────────────

/// Build the joint stream: `[strip(c0), c0, strip(c1), c1, ...]`.
fn line_stream(strips: &[Vec<u32>], text: &[u8]) -> Vec<u32> {
    let mut stream = Vec::with_capacity(text.len() * 12);
    for (i, &c) in text.iter().enumerate() {
        stream.extend_from_slice(&strips[i]);
        stream.push(CHAR_BASE + c as u32);
    }
    stream
}

/// Token id → character byte (inverse of CHAR_BASE + c).
fn token_to_char(tok: u32) -> Option<u8> {
    if tok >= CHAR_BASE && tok < CHAR_BASE + 256 {
        Some((tok - CHAR_BASE) as u8)
    } else {
        None
    }
}

// ── Guided decode (inference) ─────────────────────────────────────────────────

/// Given the per-character patch strips from the image, predict the character sequence.
/// At each position: feed the strip tokens into the rolling context, then predict the
/// character — restricted to the character alphabet, since a character slot can never
/// emit a patch token (0/1/2). `reader.dist` gives the dense distribution; we argmax over
/// `CHAR_BASE..CHAR_BASE+256` only, so the decode cannot collapse by emitting a patch
/// continuation. The context carries the current character's visual strip PLUS the
/// previously decoded character tokens (linguistic context).
fn guided_decode(
    reader: &modelfold::arch::token_countlm::Reader,
    strips: &[Vec<u32>],
    order: usize,
) -> Vec<u32> {
    let mut ctx: Vec<u32> = Vec::with_capacity(strips.len() * 12);
    let mut predicted = Vec::with_capacity(strips.len());
    let char_end = CHAR_BASE + 256;
    for strip in strips {
        ctx.extend_from_slice(strip);
        let start = ctx.len().saturating_sub(order);
        let dist = reader.dist(&ctx[start..]);
        let mut best = CHAR_BASE; // space is a safe char-vocab default
        let mut best_p = -1.0f64;
        for t in CHAR_BASE..char_end {
            let t = t as usize;
            if t < dist.len() && dist[t] > best_p {
                best_p = dist[t];
                best = t as u32;
            }
        }
        predicted.push(best);
        ctx.push(best);
    }
    predicted
}

// ── CER (character error rate) ────────────────────────────────────────────────

fn cer(predicted: &[u8], truth: &[u8]) -> f64 {
    if truth.is_empty() {
        return 0.0;
    }
    let (m, n) = (predicted.len(), truth.len());
    let mut prev = (0..=n).collect::<Vec<usize>>();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = if predicted[i - 1] == truth[j - 1] {
                0
            } else {
                1
            };
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n] as f64 / n as f64
}

// ── A splitmix-style hash for per-line font/size variation ────────────────────

fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^= x >> 27;
    x.wrapping_mul(0x94D049BB133111EB)
}

// ── Training corpus (same pangrams as ocr_fold, for an apples-to-apples CER) ──

fn corpus_lines() -> Vec<&'static [u8]> {
    vec![
        b"the quick brown fox jumps over the lazy dog",
        b"pack my box with five dozen liquor jugs",
        b"she sells seashells by the seashore",
        b"how vexingly quick daft zebras jump",
        b"the five boxing wizards jump quickly",
        b"a wizard's job is to vex chumps quickly in fog",
        b"waltz, bad nymph, for quick jigs vex",
        b"glib jocks quiz nymph to vex dwarf",
        b"sphinx of black quartz, judge my vow",
        b"two driven jocks help fax my big quiz",
        b"the job requires extra pluck and zeal from every wage earner",
        b"jackie will budget for the most expensive zoology equipment",
        b"we promptly judged antique ivory buckles for the next prize",
        b"crazy fredrick bought many very exquisite opal jewels",
        b"we quickly seized the black axle and the big quarry",
        b"the public was amazed to view his quivery magic",
        b"his bulky quartz jewels defied the exotic magic",
        b"a mad boxer shot a quick, gloved jab to the jaw of his dizzy foe",
        b"back in my quaint garden, jaunty zinnias vie with fancy phlox",
        b"bright vixens jump; dozy fowl quack",
        b"quick wafting zephyrs vex bold jim",
        b"two boxes of old zinc jugs mixed with big fuzzy wigs",
        b"amazingly few discotheques provide jukeboxes",
        b"heavy boxes perform quick waltzes and jigs",
        b"the fox and the box sit on the ox",
        b"five quacking zephyrs jolt my wax bed",
        b"a quiver of bats and a box of mixed jewels",
        b"jumping foxes dodge lazy hunting dogs",
        b"fuzzy lizards quickly grabbed the big moth",
        b"the queen will exhibit her jewels at the expo",
    ]
}

// ── Main ──────────────────────────────────────────────────────────────────────

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_lines: usize = args
        .iter()
        .position(|a| a == "--lines")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(2000);
    let order: usize = args
        .iter()
        .position(|a| a == "--order")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let patch_override: Option<usize> = args
        .iter()
        .position(|a| a == "--patch")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok());
    let _ = (PATCH, patch_override); // PATCH is compile-time; flag accepted for compat.

    let paths = font_paths();
    assert!(
        paths.len() >= 3,
        "need ≥3 fonts on disk for cross-font generalization; found {}",
        paths.len()
    );
    let fonts: Vec<fontdue::Font> = paths
        .iter()
        .map(|p| {
            let data = std::fs::read(p).unwrap_or_else(|e| panic!("read {p}: {e}"));
            fontdue::Font::from_bytes(data, fontdue::FontSettings::default())
                .unwrap_or_else(|e| panic!("fontdue parse {p}: {e}"))
        })
        .collect();

    println!("=== OCR via TokenCountLM (real ViT patch encoder, fontdue) ===");
    println!("fonts: {}", paths.join(", "));
    println!("patch={PATCH}px  buf_h={BUF_H}px  px∈[18,24]  vocab={VOCAB}  order={order}");
    println!();

    let base_lines = corpus_lines();
    let n_train = n_lines * 4 / 5;
    let n_hold = n_lines - n_train;

    // ── Fold (train), rendering each line and folding incrementally ──────────
    let t_total = Instant::now();
    let mut lm = TokenCountLM::with_capacity(order, VOCAB, n_train * 600);
    let mut tokens_seen = 0usize;
    let mut hold_data: Vec<(Vec<Vec<u32>>, Vec<u8>)> = Vec::with_capacity(n_hold);

    for i in 0..n_lines {
        let line = base_lines[i % base_lines.len()];
        let h = mix(i as u64);
        let font_idx = (i % fonts.len()) as usize;
        // px varies in [18, 24] per line; held-out uses a shifted font cycle + px.
        let px = 18.0 + ((h >> 33) % 7) as f32;
        let (buf, eff_w, ranges) =
            render_line(&fonts[font_idx], std::str::from_utf8(line).unwrap(), px);
        let grid = patch_grid(&buf, eff_w);
        let strips = char_strips(&grid, eff_w, &ranges);

        if i < n_train {
            let stream = line_stream(&strips, line);
            tokens_seen += stream.len();
            lm.fold(&stream);
        } else {
            // Held-out: use a DIFFERENT font (shifted by fonts.len()/2) and a fresh px
            // so the strip shape is not a training-time duplicate.
            let hold_font_idx = ((font_idx + fonts.len() / 2) % fonts.len()) as usize;
            let hold_px = 18.0 + ((mix(h) >> 33) % 7) as f32;
            let (b2, w2, r2) = render_line(
                &fonts[hold_font_idx],
                std::str::from_utf8(line).unwrap(),
                hold_px,
            );
            let g2 = patch_grid(&b2, w2);
            let s2 = char_strips(&g2, w2, &r2);
            hold_data.push((s2, line.to_vec()));
        }
    }
    let (tot_count, n_entries) = lm.signature();
    println!(
        "corpus: {} base lines → {} train + {} held-out ({} fonts cycled)",
        base_lines.len(),
        n_train,
        n_hold,
        fonts.len()
    );
    println!(
        "train+hold gen: {} ms  ({} tokens folded, {} entries, {} total count)",
        t_total.elapsed().as_millis(),
        tokens_seen,
        n_entries,
        tot_count
    );

    // ── Freeze ───────────────────────────────────────────────────────────────
    let t_freeze = Instant::now();
    let reader = lm.reader();
    println!(
        "freeze: {} ms  (reader size: {} bytes)",
        t_freeze.elapsed().as_millis(),
        reader.size_bytes()
    );
    println!();

    // ── Guided decode on held-out ─────────────────────────────────────────────
    let t_decode = Instant::now();
    let mut total_chars = 0usize;
    let mut total_errors = 0usize;
    let mut total_cer = 0.0;
    let mut exact_lines = 0usize;

    for (strips, truth) in &hold_data {
        let predicted_tokens = guided_decode(&reader, strips, order);
        let predicted_bytes: Vec<u8> = predicted_tokens
            .iter()
            .filter_map(|&t| token_to_char(t))
            .collect();
        let line_cer = cer(&predicted_bytes, truth);
        total_cer += line_cer;
        total_chars += truth.len();
        let line_errors = predicted_bytes
            .iter()
            .zip(truth.iter())
            .filter(|(p, t)| p != t)
            .count();
        total_errors += line_errors;
        if line_cer == 0.0 {
            exact_lines += 1;
        }
    }
    let decode_ms = t_decode.elapsed().as_millis();

    // ── Report ───────────────────────────────────────────────────────────────
    let mean_cer = total_cer / n_hold.max(1) as f64;
    let char_acc = 1.0 - (total_errors as f64 / total_chars.max(1) as f64);

    println!("─── results ───");
    println!("held-out lines:       {}", n_hold);
    println!(
        "mean CER:             {:.2}%  (ocr_fold synthetic-profile was 2.68%)",
        mean_cer * 100.0
    );
    println!("character accuracy:   {:.2}%", char_acc * 100.0);
    println!(
        "exact lines:          {} / {}  ({:.1}%)",
        exact_lines,
        n_hold,
        100.0 * exact_lines as f64 / n_hold.max(1) as f64
    );
    println!(
        "decode time:          {} ms  ({:.1} µs/char)",
        decode_ms,
        decode_ms as f64 * 1000.0 / total_chars.max(1) as f64
    );
    println!();
    println!("params:               0 (the counts ARE the model)");
    println!("patch encoder:        fontdue rasterize → uniform PATCH grid → ternary mean");
    println!("fold cost:            O(order) per token, one pass, zero gradient");
    println!();

    // ── Sample decode ────────────────────────────────────────────────────────
    if let Some((strips, truth)) = hold_data.first() {
        let predicted_tokens = guided_decode(&reader, strips, order);
        let predicted_bytes: Vec<u8> = predicted_tokens
            .iter()
            .filter_map(|&t| token_to_char(t))
            .collect();
        println!("─── sample ───");
        println!("truth:     {}", String::from_utf8_lossy(truth));
        println!("predicted: {}", String::from_utf8_lossy(&predicted_bytes));
    }
}
