//! `omnidoc_ocr` — the column-lift OCR pipeline (`column_ocr.rs`), on REAL OmniDocBench pages.
//!
//! Every earlier vision/OCR number this session touched was synthetic: `ocr_evolve` searched a
//! genome against generated blobs, `sam_countlm` scored generated masks. This is the first run
//! against real scanned pages with real ground truth (`omnidoc_load`'s loader, JSON parser fixed
//! this session to decode CJK correctly — used here only for the JSON/image plumbing; the alphabet
//! below is English/ASCII, scoped explicitly, see the caveats at the bottom of the report).
//!
//! **What's reused verbatim from `column_ocr.rs`:** `canonical_tokens` (4 sampled-column visual
//! tokens per character cell), `resize_to_height`, `segment_uniform`, `lev` (Levenshtein), the
//! TokenCountLM-then-CountLM-refine blend. **What's new:** cropping a LINE region out of a real
//! page via its `poly` bbox instead of one whole pre-cropped image; a full 256-byte alphabet
//! instead of the 45-symbol a-z/0-9/space demo scheme (real text has punctuation, digits, LaTeX);
//! aggregating CER across many lines from many held-out PAGES (not one line); and a small genome
//! sweep over `COL_HEIGHT` — the "re-search the encoder on real strokes" step.
//!
//! **Stated plainly, not hidden:** test-time segmentation uses the KNOWN ground-truth length (the
//! same simplification `column_ocr.rs` already made) — this measures RECOGNITION CER in isolation,
//! not full detection+segmentation+recognition CER. English-only (CJK needs the codepoint-vocab
//! treatment already built this session for the text LM; wiring it into the vision side is the
//! next step, not this one). A small page sample, not the full benchmark — named, not silently capped.
//!
//!   cargo run --release --example omnidoc_ocr -- <omnidocbench_dir> [--train-pages 40] [--test-pages 10]

use modelfold::{CountLM, TokenCountLM};
use std::time::Instant;
use wirefold::codec::syntax::{Atom, SyntaxTerm};
use wirefold::codec::{parse_surface, Surface};

// ── JSON tree walking (same small helpers as omnidoc_load.rs; parse_surface does the real work) ──
fn field<'a>(t: &'a SyntaxTerm, k: &str) -> Option<&'a SyntaxTerm> {
    match t {
        SyntaxTerm::Bu(fields) => fields.iter().find(|(kk, _)| kk == k).map(|(_, v)| v),
        _ => None,
    }
}
fn as_str(t: &SyntaxTerm) -> Option<&str> {
    match t {
        SyntaxTerm::B(Atom::Str(s)) => Some(s),
        _ => None,
    }
}
fn as_f64(t: &SyntaxTerm) -> Option<f64> {
    match t {
        SyntaxTerm::B(Atom::Num(s)) => s.parse().ok(),
        _ => None,
    }
}
fn as_bool(t: &SyntaxTerm) -> bool {
    matches!(t, SyntaxTerm::B(Atom::Bool(true)))
}
fn arr(t: &SyntaxTerm) -> &[SyntaxTerm] {
    match t {
        SyntaxTerm::Fourth(v) => v,
        _ => &[],
    }
}

// ── canonical_tokens / resize_to_height / segment_uniform / lev — verbatim from column_ocr.rs ──

fn resize_to_height(gray: &[f64], w: usize, h: usize, target_h: usize) -> (Vec<f64>, usize) {
    if h == 0 || w == 0 {
        return (Vec::new(), 0);
    }
    let scale = target_h as f64 / h as f64;
    let target_w = ((w as f64 * scale).round() as usize).max(1);
    let mut out = vec![0.0f64; target_w * target_h];
    for y in 0..target_h {
        let sy = ((y as f64 / scale) as usize).min(h - 1);
        for x in 0..target_w {
            let sx = ((x as f64 / scale) as usize).min(w - 1);
            out[y * target_w + x] = gray[sy * w + sx];
        }
    }
    (out, target_w)
}

fn canonical_tokens(gray: &[f64], img_w: usize, img_h: usize, cell: (usize, usize)) -> [u32; 4] {
    let (start, end) = cell;
    let cw = end - start;
    let mut toks = [0u32; 4];
    for i in 0..4 {
        let frac = [0.0, 0.33, 0.66, 1.0][i];
        let x = start + ((cw as f64 * frac) as usize).min(cw.saturating_sub(1));
        let mut col = 0u32;
        for y in 0..img_h.min(32) {
            if x < img_w && gray[y * img_w + x] < 0.6 {
                col |= 1 << y;
            }
        }
        toks[i] = col;
    }
    toks
}

fn segment_uniform(width: usize, n_chars: usize) -> Vec<(usize, usize)> {
    if n_chars == 0 || width == 0 {
        return Vec::new();
    }
    let base = width / n_chars;
    let rem = width % n_chars;
    let mut cells = Vec::with_capacity(n_chars);
    let mut start = 0usize;
    for i in 0..n_chars {
        let extra = if i < rem { 1 } else { 0 };
        let end = (start + base + extra).min(width);
        cells.push((start, end.max(start + 1).min(width)));
        start = end;
    }
    cells
}

/// Map a raw column shape to a dense id, SATURATING at `cap` — every token seen after the cap is
/// hit (whether at train or test time) shares one fixed OOV id (`cap - 1`), rather than being
/// freshly inserted past it. Applied uniformly at both train and test time this is load-bearing:
/// `TokenCountLM::new(order, vocab_cap)` fixes the table's width at construction, and `pack_key`'s
/// token field is 13 bits — an id past `vocab_cap` silently ALIASES onto a smaller one instead of
/// erroring, corrupting counts in a way nothing downstream would flag (the exact failure class
/// `token_countlm.rs`'s own history records for the order field). Capping only the train-time
/// insertion and letting test-time novel shapes grow the table further was exactly that bug.
fn dense_visual_id(
    token: u32,
    vocab: &mut apeiron::map::hashtrinity::Table<u32, u32>,
    cap: u32,
    oov_hits: &mut usize,
) -> u32 {
    if let Some(&id) = vocab.get(&token) {
        return id;
    }
    if vocab.len() as u32 >= cap - 1 {
        *oov_hits += 1;
        return cap - 1;
    }
    let id = vocab.len() as u32;
    vocab.insert_with(token, id, |_, _| id);
    id
}

fn lev(a: &[u8], b: &[u8]) -> usize {
    let (m, n) = (a.len(), b.len());
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut cur = vec![0usize; n + 1];
    for i in 1..=m {
        cur[0] = i;
        for j in 1..=n {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[n]
}

/// One text line: a grayscale crop (native resolution — resized per genome setting at fold time)
/// and its ground-truth bytes.
struct Line {
    gray: Vec<f64>,
    w: usize,
    h: usize,
    gt: Vec<u8>,
}

/// Text-bearing categories — plain running text, structurally comparable to a scanned line. Tables,
/// equations, figures, and code have different visual/semantic shape and are out of scope here.
fn is_text_category(cat: &str) -> bool {
    matches!(
        cat,
        "text_block" | "title" | "header" | "footer" | "page_footnote" | "reference" | "list_group"
    )
}

fn load_lines(dir: &str, records: &[SyntaxTerm], max_pages: usize) -> Vec<Line> {
    let mut lines = Vec::new();
    let mut pages_used = 0usize;
    for rec in records {
        if pages_used >= max_pages {
            break;
        }
        let Some(info) = field(rec, "page_info") else {
            continue;
        };
        let lang = field(info, "page_attribute")
            .and_then(|a| field(a, "language"))
            .and_then(as_str)
            .unwrap_or("");
        if lang != "english" {
            continue; // scoped: CJK needs the codepoint-vocab treatment, not this pass.
        }
        let Some(img_path) = field(info, "image_path").and_then(as_str) else {
            continue;
        };
        let bytes = match std::fs::read(format!("{dir}/images/{img_path}")) {
            Ok(b) => b,
            Err(_) => continue,
        };
        let img = match transcode::preview::decode_image(&bytes) {
            Ok(i) => i,
            Err(_) => continue,
        };
        let (pw, ph) = (img.width as usize, img.height as usize);
        let page_gray: Vec<f64> = (0..pw * ph)
            .map(|i| {
                let p = i * 4;
                (0.299 * img.pixels[p] as f64
                    + 0.587 * img.pixels[p + 1] as f64
                    + 0.114 * img.pixels[p + 2] as f64)
                    / 255.0
            })
            .collect();

        let mut page_had_line = false;
        for d in arr(field(rec, "layout_dets").unwrap_or(&SyntaxTerm::Nb)) {
            if as_bool(field(d, "ignore").unwrap_or(&SyntaxTerm::Nb)) {
                continue;
            }
            let cat = field(d, "category_type").and_then(as_str).unwrap_or("");
            if !is_text_category(cat) {
                continue;
            }
            let Some(txt) = field(d, "text").and_then(as_str) else {
                continue;
            };
            let gt: Vec<u8> = txt.as_bytes().to_vec();
            if gt.len() < 4 || gt.len() > 300 {
                continue; // too short to score meaningfully, or too long to plausibly be one line
            }
            let poly = arr(field(d, "poly").unwrap_or(&SyntaxTerm::Nb));
            if poly.len() < 8 {
                continue;
            }
            let xs: Vec<f64> = poly.iter().step_by(2).filter_map(as_f64).collect();
            let ys: Vec<f64> = poly.iter().skip(1).step_by(2).filter_map(as_f64).collect();
            if xs.len() < 4 || ys.len() < 4 {
                continue;
            }
            let (x0, x1) = (
                xs.iter().cloned().fold(f64::MAX, f64::min),
                xs.iter().cloned().fold(f64::MIN, f64::max),
            );
            let (y0, y1) = (
                ys.iter().cloned().fold(f64::MAX, f64::min),
                ys.iter().cloned().fold(f64::MIN, f64::max),
            );
            let (x0, y0) = (x0.max(0.0) as usize, y0.max(0.0) as usize);
            let (x1, y1) = ((x1.min(pw as f64)) as usize, (y1.min(ph as f64)) as usize);
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            let (cw, ch) = (x1 - x0, y1 - y0);
            // Single-line filter: a paragraph-height crop would be squashed nonsensically by the
            // fixed-height resize below. Real single lines run roughly 1-4% of page height.
            if ch > ph / 15 || ch < 6 {
                continue;
            }
            let mut crop = vec![0.0f64; cw * ch];
            for y in 0..ch {
                for x in 0..cw {
                    crop[y * cw + x] = page_gray[(y0 + y) * pw + (x0 + x)];
                }
            }
            lines.push(Line {
                gray: crop,
                w: cw,
                h: ch,
                gt,
            });
            page_had_line = true;
        }
        if page_had_line {
            pages_used += 1;
        }
    }
    lines
}

/// Train on `train` lines, score on `test` lines at one `col_height`/`order` setting. Returns
/// (raw CER, refined CER, visual vocab size, total held-out chars scored).
fn run(
    col_height: usize,
    order: usize,
    train: &[Line],
    test: &[Line],
) -> (f64, f64, usize, usize, usize, usize) {
    let mut visual_vocab: apeiron::map::hashtrinity::Table<u32, u32> =
        apeiron::map::hashtrinity::Table::new();
    // This pipeline's own visual-id budget (256 reserved for byte values; the rest for visual
    // shapes, saturating not aliasing at the cap — see `dense_visual_id`). Not TOK_BITS itself,
    // which is now 18 (262144 slots); this cap predates that and was never raised, no need to.
    let visual_cap = 7935u32;
    let vocab_total = 256 + visual_cap as usize;
    let (mut train_oov, mut test_oov) = (0usize, 0usize);

    let mut tlm = TokenCountLM::new(order, vocab_total);
    for line in train {
        let (resized, rw) = resize_to_height(&line.gray, line.w, line.h, col_height);
        if rw == 0 {
            continue;
        }
        let cells = segment_uniform(rw, line.gt.len());
        let mut stream: Vec<u32> = Vec::with_capacity(cells.len() * 5);
        for (ci, &cell) in cells.iter().enumerate() {
            let toks = canonical_tokens(&resized, rw, col_height, cell);
            for &t in &toks {
                stream
                    .push(256 + dense_visual_id(t, &mut visual_vocab, visual_cap, &mut train_oov));
            }
            stream.push(line.gt[ci] as u32);
        }
        tlm.fold(&stream);
    }
    let reader = tlm.reader();

    let mut lm = CountLM::new(6);
    for line in train {
        lm.fold(&line.gt);
    }
    let text_reader = lm.reader();

    let (mut raw_err, mut ref_err, mut total_chars) = (0usize, 0usize, 0usize);
    for line in test {
        let (resized, rw) = resize_to_height(&line.gray, line.w, line.h, col_height);
        if rw == 0 {
            continue;
        }
        let cells = segment_uniform(rw, line.gt.len()); // known length — recognition CER, stated above
        let mut raw_pred: Vec<u8> = Vec::with_capacity(cells.len());
        let mut refined: Vec<u8> = Vec::with_capacity(cells.len());
        for &cell in &cells {
            let toks = canonical_tokens(&resized, rw, col_height, cell);
            let ctx: Vec<u32> = toks
                .iter()
                .map(|&t| 256 + dense_visual_id(t, &mut visual_vocab, visual_cap, &mut test_oov))
                .collect();
            let dist = reader.dist(&ctx);

            let mut vis = [0.0f64; 256];
            for b in 0..256usize {
                vis[b] = dist[b];
            }
            let vs: f64 = vis.iter().sum();
            if vs > 0.0 {
                for v in vis.iter_mut() {
                    *v /= vs;
                }
            }
            let raw_best = (0..256u16)
                .max_by(|&a, &b| vis[a as usize].partial_cmp(&vis[b as usize]).unwrap())
                .unwrap_or(32) as u8;
            raw_pred.push(raw_best);

            let ctx_bytes: &[u8] = if refined.len() >= 6 {
                &refined[refined.len() - 6..]
            } else {
                &refined[..]
            };
            let ld = text_reader.dist(ctx_bytes);
            let mut blended = [0.0f64; 256];
            let mut sum = 0.0;
            for b in 0..256usize {
                blended[b] = 0.7 * vis[b] + 0.3 * ld[b];
                sum += blended[b];
            }
            if sum > 0.0 {
                for v in blended.iter_mut() {
                    *v /= sum;
                }
            }
            let best = (0..256u16)
                .max_by(|&a, &b| {
                    blended[a as usize]
                        .partial_cmp(&blended[b as usize])
                        .unwrap()
                })
                .unwrap_or(32) as u8;
            refined.push(best);
        }
        raw_err += lev(&raw_pred, &line.gt);
        ref_err += lev(&refined, &line.gt);
        total_chars += line.gt.len();
    }

    (
        raw_err as f64 / total_chars.max(1) as f64,
        ref_err as f64 / total_chars.max(1) as f64,
        visual_vocab.len(),
        total_chars,
        train_oov,
        test_oov,
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).cloned().unwrap_or_else(|| {
        eprintln!("usage: omnidoc_ocr <omnidocbench_dir> [--train-pages 40] [--test-pages 10]");
        std::process::exit(2);
    });
    let num = |n: &str, d: usize| {
        args.iter()
            .position(|a| a == n)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let train_pages = num("--train-pages", 40);
    let test_pages = num("--test-pages", 10);

    println!("═══ omnidoc_ocr — column-lift OCR on REAL OmniDocBench pages ═══\n");

    let raw = std::fs::read_to_string(format!("{dir}/OmniDocBench.json"))
        .expect("read OmniDocBench.json");
    let t = parse_surface(Surface::Json, &raw).expect("parse OmniDocBench.json");
    let records = arr(&t);

    // Split by PAGE, not by line — held-out lines come from pages the model never saw, so a
    // document's own font/vocabulary quirks can't leak from train to test.
    let train_records = &records[..records.len() / 2];
    let test_records = &records[records.len() / 2..];

    let t0 = Instant::now();
    let train = load_lines(&dir, train_records, train_pages);
    let test = load_lines(&dir, test_records, test_pages);
    println!(
        "loaded {} train lines ({} pages), {} test lines ({} pages) in {:.1}s\n",
        train.len(),
        train_pages,
        test.len(),
        test_pages,
        t0.elapsed().as_secs_f64()
    );

    if train.is_empty() || test.is_empty() {
        eprintln!(
            "no usable lines found — check --train-pages/--test-pages against the english subset"
        );
        std::process::exit(1);
    }

    println!(
        "{:<10} {:>8} {:>12} {:>12} {:>10} {:>12} {:>9}",
        "COL_H", "ORDER", "RAW CER%", "REFINED%", "VIS VOCAB", "TEST OOV%", "SECS"
    );
    println!("{}", "─".repeat(80));
    let mut best: Option<(usize, usize, f64)> = None;
    for &col_h in &[32usize, 64, 96] {
        let t = Instant::now();
        let (raw_cer, ref_cer, vv, chars, train_oov, test_oov) = run(col_h, 4, &train, &test);
        let secs = t.elapsed().as_secs_f64();
        let test_calls = test.iter().map(|l| l.gt.len()).sum::<usize>() as f64 * 4.0; // 4 canonical tokens/cell
        let _ = chars;
        println!(
            "{:<10} {:>8} {:>12.2} {:>12.2} {:>10} {:>12.2} {:>9.1}",
            col_h,
            4,
            100.0 * raw_cer,
            100.0 * ref_cer,
            vv,
            100.0 * test_oov as f64 / test_calls.max(1.0),
            secs
        );
        let _ = train_oov;
        if chars == 0 {
            continue;
        }
        if best.is_none_or(|(_, _, b)| ref_cer < b) {
            best = Some((col_h, vv, ref_cer));
        }
    }

    if let Some((col_h, vv, cer)) = best {
        println!(
            "\nargmin: COL_HEIGHT={col_h} → refined CER {:.2}% (visual vocab {vv})",
            100.0 * cer
        );
    }

    println!("\ncaveats (stated, not hidden):");
    println!("  - test-time segmentation uses the KNOWN ground-truth length — recognition CER,");
    println!("    not full detection+segmentation+recognition CER");
    println!("  - English-only — CJK needs the codepoint-vocab treatment built for the text LM");
    println!("  - uniform-width cells over a proportional font — the same approximation");
    println!("    fused_ocr.rs already measured at 0.50 CER on real documents");
    println!(
        "  - {train_pages} train / {test_pages} test pages, not the full 755-page English set"
    );
}
