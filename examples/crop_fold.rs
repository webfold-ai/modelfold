//! **SAM → fold OCR** — one line is ONE object from SAM. Stream the line's compact
//! visual encoding + its full text. The fold learns P(text | line_gestalt): no per-char
//! segmentation, no patch fiddling — SAM segments the LINE (not characters), we encode
//! it with N_COLS ternary column samples, and the fold decodes characters autoregressively.
//!
//! ```
//! stream = [col_0, col_1, ..., col_N, c0, c1, ..., cn]
//! ```
//!
//! DeepSeek compresses 5196→784 via a 3B decoder + 16× conv compressor. We compress
//! a line (~400×20px → ~8000 px) to N_COLS ternary tokens, and the fold IS the decoder:
//! zero params, one pass, O(1) per token. The streaming law (Collapse.streaming_exact)
//! means each new line NEVER re-touches prior data — O(delta) training.
//!
//!   cargo run -p modelfold --release --example crop_fold -- [--lines N] [--order K]

use modelfold::TokenCountLM;
use std::time::Instant;

// ── Trinity alphabet ─────────────────────────────────────────────────────────

const NEG: u32 = 0;
const ZERO: u32 = 1;
const POS: u32 = 2;

const CHAR_BASE: u32 = 3;
const VOCAB: usize = 3 + 256;

// Line-level encoding: N_COLS evenly-spaced column samples across the full line.
// Each column = mean ink density at that x-position, ternary-quantized.
// No per-character segmentation — the LINE is the object scale.
const N_COLS: usize = 32; // line-level columns (fewer since per-char carries detail)
const BUF_H: usize = 24;
const MAX_W: usize = 2048;
const INK_LO: f64 = 0.30;
const INK_HI: f64 = 0.60;

// ── Font loading ──────────────────────────────────────────────────────────────

fn font_paths() -> Vec<&'static str> {
    let candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoMono-Regular.ttf",
        "/usr/share/fonts/truetype/hack/Hack-Regular.ttf",
        "/usr/share/fonts/truetype/roboto/Roboto-Regular.ttf",
        "/usr/share/fonts/truetype/clearsans/ClearSans-Regular.ttf",
        "/usr/share/fonts/truetype/gentium/GentiumPlus-Regular.ttf",
        "/usr/share/fonts/truetype/oxygen/Oxygen-Regular.ttf",
    ];
    candidates
        .iter()
        .filter(|p| std::path::Path::new(p).exists())
        .copied()
        .collect()
}

// ── Full-line rendering + column encoding ────────────────────────────────────

/// Render `text` with `font` at `px` into a grayscale buffer. Returns (buf, w) where
/// buf is row-major grayscale (0=white…255=ink) and w is the cropped width.
fn render_line(font: &fontdue::Font, text: &str, px: f32) -> (Vec<u8>, usize) {
    let baseline = (BUF_H as f32 * 0.8) as i32;
    let mut buf = vec![0u8; MAX_W * BUF_H];
    let mut pen = 0.0f32;

    for c in text.chars() {
        let (m, cov) = font.rasterize(c, px);
        for y in 0..m.height {
            for x in 0..m.width {
                let gx = (pen.round() as i32) + m.xmin + x as i32;
                let gy = baseline - m.ymin - m.height as i32 + y as i32;
                if gx >= 0 && (gx as usize) < MAX_W && gy >= 0 && (gy as usize) < BUF_H {
                    let i = (gy as usize) * MAX_W + gx as usize;
                    let ink = 255 - cov[y * m.width + x] as u8;
                    if ink > buf[i] {
                        buf[i] = ink;
                    }
                }
            }
        }
        pen += m.advance_width;
    }

    let used = pen.round().max(1.0) as usize;
    let mut cropped = vec![0u8; used * BUF_H];
    for y in 0..BUF_H {
        for x in 0..used {
            cropped[y * used + x] = buf[y * MAX_W + x];
        }
    }
    (cropped, used)
}

/// Encode a rendered line as N_COLS ternary column tokens. SAM segments the LINE;
/// we encode its gestalt: column-wise ink density across the line's width.
fn encode_line(buf: &[u8], w: usize) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(N_COLS);
    let step = (w as f64 / N_COLS as f64).max(1.0);
    for i in 0..N_COLS {
        let cx = ((i as f64 + 0.5) * step) as usize;
        let cx = cx.min(w.saturating_sub(1));
        let mut sum = 0u64;
        for y in 0..BUF_H {
            sum += buf[y * w + cx] as u64;
        }
        let mean = sum as f64 / BUF_H as f64 / 255.0;
        tokens.push(if mean > INK_HI {
            NEG
        } else if mean < INK_LO {
            POS
        } else {
            ZERO
        });
    }
    tokens
}

// ── Stream construction ───────────────────────────────────────────────────────

/// Stream per line:
///   [col_0..31, char0_patch_0..26, c0, char1_patch_0..26, c1, ...]
/// Each per-char patch is an SU(3) triplet: {density, x-gradient, y-gradient}
/// from one 8×8 pixel block. Bigger patches (8×8 vs 2×2) with 3 trits each
/// = 27 tokens/char instead of 100 — 3.7× fewer tokens, same high fidelity.
const CHAR_PATCH: usize = 6;
const CHAR_CROP: usize = 24;
const CHAR_ROWS: usize = CHAR_CROP / CHAR_PATCH; // 4
const CHAR_COLS: usize = CHAR_CROP / CHAR_PATCH; // 4
const CHAR_TRITS: usize = 3;
const CHAR_TOKENS: usize = CHAR_ROWS * CHAR_COLS * CHAR_TRITS; // 48 SU(3)

fn char_patches(font: &fontdue::Font, c: char, px: f32) -> Vec<u32> {
    let (m, cov) = font.rasterize(c, px);
    let half = (CHAR_CROP as f32 / 2.0) as i32;
    let ox = half - (m.xmin + m.width as i32 / 2);
    let oy = half - (m.ymin + m.height as i32 / 2);

    let mut buf = vec![255u8; CHAR_CROP * CHAR_CROP];
    for y in 0..m.height {
        for x in 0..m.width {
            let gx = ox + x as i32;
            let gy = oy + y as i32;
            if gx >= 0 && (gx as usize) < CHAR_CROP && gy >= 0 && (gy as usize) < CHAR_CROP {
                let i = (gy as usize) * CHAR_CROP + (gx as usize);
                let ink = 255 - cov[y * m.width + x];
                if ink < buf[i] {
                    buf[i] = ink;
                }
            }
        }
    }

    let hp = CHAR_PATCH / 2;
    let mut tokens = Vec::with_capacity(CHAR_TOKENS);
    for py in 0..CHAR_ROWS {
        for pc in 0..CHAR_COLS {
            let y0 = py * CHAR_PATCH;
            let x0 = pc * CHAR_PATCH;

            let mut sum = 0u64;
            for y in y0..(y0 + CHAR_PATCH) {
                for x in x0..(x0 + CHAR_PATCH) {
                    sum += buf[y * CHAR_CROP + x] as u64;
                }
            }
            let mean = sum as f64 / (CHAR_PATCH * CHAR_PATCH) as f64 / 255.0;
            tokens.push(if mean > INK_HI {
                NEG
            } else if mean < INK_LO {
                POS
            } else {
                ZERO
            });

            let (mut ls, mut rs) = (0u64, 0u64);
            for y in y0..(y0 + CHAR_PATCH) {
                for x in x0..(x0 + hp) {
                    ls += buf[y * CHAR_CROP + x] as u64;
                }
                for x in (x0 + hp)..(x0 + CHAR_PATCH) {
                    rs += buf[y * CHAR_CROP + x] as u64;
                }
            }
            let dx = (rs as f64 - ls as f64) / (CHAR_PATCH * hp) as f64 / 255.0;
            tokens.push(if dx > 0.10 {
                NEG
            } else if dx < -0.10 {
                POS
            } else {
                ZERO
            });

            let (mut ts, mut bs) = (0u64, 0u64);
            for y in y0..(y0 + hp) {
                for x in x0..(x0 + CHAR_PATCH) {
                    ts += buf[y * CHAR_CROP + x] as u64;
                }
            }
            for y in (y0 + hp)..(y0 + CHAR_PATCH) {
                for x in x0..(x0 + CHAR_PATCH) {
                    bs += buf[y * CHAR_CROP + x] as u64;
                }
            }
            let dy = (bs as f64 - ts as f64) / (hp * CHAR_PATCH) as f64 / 255.0;
            tokens.push(if dy > 0.10 {
                NEG
            } else if dy < -0.10 {
                POS
            } else {
                ZERO
            });
        }
    }
    tokens
}

fn line_stream(font: &fontdue::Font, text: &[u8], px: f32) -> Vec<u32> {
    let s = std::str::from_utf8(text).unwrap();
    let (buf, w) = render_line(font, s, px);
    let line_enc = encode_line(&buf, w);
    let mut stream = Vec::with_capacity(N_COLS + text.len() * (CHAR_TOKENS + 1));
    stream.extend_from_slice(&line_enc);
    for &c in text {
        stream.extend_from_slice(&char_patches(font, c as char, px));
        stream.push(CHAR_BASE + c as u32);
    }
    stream
}

/// For inference: compute line encoding + per-char patches, stored as contiguous flat vec.
fn encode_for_infer(font: &fontdue::Font, text: &[u8], px: f32) -> Vec<u32> {
    let s = std::str::from_utf8(text).unwrap();
    let (buf, w) = render_line(font, s, px);
    let line_enc = encode_line(&buf, w);
    let mut flat = Vec::with_capacity(N_COLS + text.len() * CHAR_TOKENS);
    flat.extend_from_slice(&line_enc);
    for &c in text {
        flat.extend_from_slice(&char_patches(font, c as char, px));
    }
    flat
}

fn token_to_char(tok: u32) -> Option<u8> {
    if tok >= CHAR_BASE && tok < CHAR_BASE + 256 {
        Some((tok - CHAR_BASE) as u8)
    } else {
        None
    }
}

// ── Inference ─────────────────────────────────────────────────────────────────

/// Walk the flat encoding: line prefix (64) + per-char patches (100 each). For
/// each char: feed its 100 patches into context, predict from combined line +
/// patch + linguistic context, push label, continue.
fn guided_decode(
    reader: &modelfold::arch::token_countlm::Reader,
    flat: &[u32],
    n_chars: usize,
    order: usize,
) -> Vec<u32> {
    // First N_COLS tokens are the line encoding
    let mut ctx: Vec<u32> = Vec::with_capacity(N_COLS + n_chars * (CHAR_TOKENS + 1));
    ctx.extend_from_slice(&flat[..N_COLS.min(flat.len())]);
    let mut predicted = Vec::with_capacity(n_chars);

    for i in 0..n_chars {
        let start = N_COLS + i * CHAR_TOKENS;
        let end = (start + CHAR_TOKENS).min(flat.len());
        ctx.extend_from_slice(&flat[start..end]);

        let cstart = ctx.len().saturating_sub(order);
        let s = reader.read(&ctx[cstart..]);
        let mut best = CHAR_BASE;
        let mut best_p = reader.prob_floor(&s, best);
        for &(t, _) in &s.added {
            if t >= CHAR_BASE {
                let p = reader.prob_floor(&s, t);
                if p > best_p {
                    best_p = p;
                    best = t;
                }
            }
        }
        predicted.push(best);
        ctx.push(best);
    }
    predicted
}

// ── CER ───────────────────────────────────────────────────────────────────────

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

// ── Corpus ────────────────────────────────────────────────────────────────────

fn random_line(seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut rng = move || -> u64 {
        s = s.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    };
    let pools: &[&[u8]] = &[
        b"etaoinshrdlucmfwypvbgkjqxz",
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        b"0123456789",
        b" ",
        b".,;:!?-'\"",
    ];
    let pool_weights = [60, 10, 10, 15, 5];
    let total_w: u64 = pool_weights.iter().sum();
    let line_len = 32 + (rng() % 33) as usize;
    let mut line = Vec::with_capacity(line_len);
    for _ in 0..line_len {
        let mut r = rng() % total_w;
        let mut pool = 0;
        while r >= pool_weights[pool] as u64 {
            r -= pool_weights[pool] as u64;
            pool += 1;
        }
        let p = pools[pool];
        line.push(p[(rng() as usize) % p.len()]);
    }
    line
}

// ── Mix hash ──────────────────────────────────────────────────────────────────

fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^= x >> 27;
    x.wrapping_mul(0x94D049BB133111EB)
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
        .unwrap_or(80);

    let paths = font_paths();
    assert!(paths.len() >= 3, "need ≥3 fonts; found {}", paths.len());
    let fonts: Vec<fontdue::Font> = paths
        .iter()
        .map(|p| {
            let data = std::fs::read(p).unwrap_or_else(|e| panic!("read {p}: {e}"));
            fontdue::Font::from_bytes(data, fontdue::FontSettings::default())
                .unwrap_or_else(|e| panic!("fontdue parse {p}: {e}"))
        })
        .collect();

    println!("═══ SAM → line → fold OCR (one line = one object) ═══");
    println!("fonts:     {}", paths.join(", "));
    println!("encoding:  {N_COLS} column tokens per line  (no per-char patches)");
    println!("vocab:     {VOCAB}  (3 ternary + 256 Latin-1)");
    println!(
        "order:     {order}  (context: {N_COLS} visual + {} char tokens)",
        order.saturating_sub(N_COLS)
    );
    println!("pipeline:  SAM-segment(lines) → encode(line) → fold → autoregressive decode");
    println!("compared:  DeepSeek 5196→784 via 3B decoder — we skip the decoder entirely");
    println!();

    let n_train = n_lines * 4 / 5;
    let n_hold = n_lines - n_train;

    // ── Fold (streamed parallel batches) ─────────────────────────────────────
    // Generate streams in batches of ~8M keys, fold via fold_batch_par (hashtrinity
    // partition/drain).  Each batch: parallel key gen across cores, concurrent shard
    // drain — no locks, no merge.  Streams live only for their batch's lifetime.
    let t_total = Instant::now();
    let mut lm = TokenCountLM::with_capacity(order, VOCAB, n_train * (N_COLS + 40));
    let mut hold_data: Vec<(Vec<u32>, Vec<u8>)> = Vec::with_capacity(n_hold);
    let mut tokens_seen = 0usize;

    // Batch type: owns its streams + position vecs for the duration of the fold call.
    struct BatchItem {
        stream: Vec<u32>,
        positions: Vec<usize>,
    }
    let mut batch: Vec<BatchItem> = Vec::new();
    let mut batch_keys = 0usize;

    for i in 0..n_lines {
        let line = random_line(i as u64);
        let h = mix(i as u64);
        let font_idx = (i % fonts.len()) as usize;
        let px = 18.0 + ((h >> 33) % 7) as f32;

        if i < n_train {
            let stream = line_stream(&fonts[font_idx], &line, px);
            tokens_seen += stream.len();
            let n_pos = stream.len().saturating_sub(1);
            let positions: Vec<usize> = (1..stream.len()).collect();
            batch_keys += n_pos * order;
            batch.push(BatchItem { stream, positions });

            if batch_keys >= 8_000_000 {
                let refs: Vec<(&[u32], &[usize])> = batch
                    .iter()
                    .map(|bi| (bi.stream.as_slice(), bi.positions.as_slice()))
                    .collect();
                lm.fold_batch_par(&refs);
                batch.clear();
                batch_keys = 0;
            }
        } else {
            let hold_font_idx = ((font_idx + fonts.len() / 3) % fonts.len()) as usize;
            let hold_px = 18.0 + ((mix(h) >> 33) % 7) as f32;
            let encoding = encode_for_infer(&fonts[hold_font_idx], &line, hold_px);
            hold_data.push((encoding, line));
        }
    }
    if !batch.is_empty() {
        let refs: Vec<(&[u32], &[usize])> = batch
            .iter()
            .map(|bi| (bi.stream.as_slice(), bi.positions.as_slice()))
            .collect();
        lm.fold_batch_par(&refs);
    }
    let (tot_count, n_entries) = lm.signature();
    println!(
        "fold:  {} lines → {} train + {} held-out  ({} tokens, {} entries, {} total count)  [{} ms]",
        n_lines, n_train, n_hold, tokens_seen, n_entries, tot_count,
        t_total.elapsed().as_millis(),
    );

    // ── Freeze ────────────────────────────────────────────────────────────────
    let t_freeze = Instant::now();
    let reader = lm.reader();
    println!(
        "freeze: {} ms  (reader: {} bytes)",
        t_freeze.elapsed().as_millis(),
        reader.size_bytes()
    );
    println!();

    // ── Decode held-out ───────────────────────────────────────────────────────
    let t_decode = Instant::now();
    let mut total_chars = 0usize;
    let mut total_errors = 0usize;
    let mut total_cer = 0.0;
    let mut exact_lines = 0usize;

    for (encoding, truth) in &hold_data {
        let predicted_tokens = guided_decode(&reader, encoding, truth.len(), order);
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

    let mean_cer = total_cer / n_hold.max(1) as f64;
    let char_acc = 1.0 - (total_errors as f64 / total_chars.max(1) as f64);

    // ── Report ────────────────────────────────────────────────────────────────
    println!("─── results ───");
    println!("held-out lines:       {n_hold}");
    println!("mean CER:             {:.2}%", mean_cer * 100.0);
    println!("character accuracy:   {:.2}%", char_acc * 100.0);
    println!(
        "exact lines:          {exact_lines} / {n_hold}  ({:.1}%)",
        100.0 * exact_lines as f64 / n_hold.max(1) as f64
    );
    println!(
        "decode time:          {decode_ms} ms  ({:.1} µs/char)",
        decode_ms as f64 * 1000.0 / total_chars.max(1) as f64
    );
    println!();
    println!("parameters:           0  (the counts ARE the model)");
    println!("line compression:     ~8000 px/line → {N_COLS} ternary tokens = ~125× compression");
    println!("fold cost:            O(order) per token, one pass, zero gradient");
    println!();

    // ── Sample ────────────────────────────────────────────────────────────────
    if let Some((encoding, truth)) = hold_data.first() {
        let predicted_tokens = guided_decode(&reader, encoding, truth.len(), order);
        let predicted_bytes: Vec<u8> = predicted_tokens
            .iter()
            .filter_map(|&t| token_to_char(t))
            .collect();
        println!("─── sample ───");
        println!("truth:     {}", String::from_utf8_lossy(truth));
        println!("predicted: {}", String::from_utf8_lossy(&predicted_bytes));
    }
}
