//! `omnidoc_jepa` — the SAME real OmniDocBench lines as `omnidoc_ocr.rs`, scored via `FoldJepa`
//! instead of `column_ocr`'s discrete canonical-token classifier.
//!
//! `omnidoc_ocr.rs` measured ~85% CER. Two structural reasons, both named there, and both are
//! exactly what JEPA's embedding-space regression is built to fix:
//!
//! 1. **Crude discrete visual feature.** `canonical_tokens` hard-thresholds 4 sampled columns at
//!    0.6 into an exact-match hash — two glyphs one pixel apart in a slightly different font are
//!    TOTALLY DISTINCT tokens, no notion of "close". `FoldJepa`'s context encoder is
//!    `RandomLayer::map` (`tanh(Wx+b)`) over the RAW resized pixel patch — continuous, so nearby
//!    pixel patterns land near each other in feature space.
//! 2. **One-hot classification collapses under font diversity.** `column_ocr`'s `TokenCountLM`
//!    read a discrete distribution over exact-hash visual tokens it had seen in training; an unseen
//!    shape (measured: 7,934 distinct shapes from 240 lines, i.e. almost every glyph×font instance
//!    is its own token) falls to a shared OOV bucket with no signal at all. `FoldJepa` predicts a
//!    CONTINUOUS embedding and decodes by nearest neighbour — an unseen glyph's projected feature
//!    still lands *somewhere* in the space and gets scored against every target, not silently
//!    collapsed to noise.
//!
//! Same lines, same train/test page split, same known-length-segmentation assumption (named
//! again below), same Levenshtein CER — the only thing that changes is the model.
//!
//!   cargo run --release --example omnidoc_jepa -- <omnidocbench_dir> [--train-pages 40] [--test-pages 10]

use hashtrinity::codec::syntax::{Atom, SyntaxTerm};
use hashtrinity::codec::{parse_surface, Surface};
use modelfold::{FoldJepa, RandomLayer};
use std::time::Instant;

// ── JSON tree walking (identical to omnidoc_ocr.rs / omnidoc_load.rs) ──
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

fn resize(gray: &[f64], w: usize, h: usize, tw: usize, th: usize) -> Vec<f64> {
    if w == 0 || h == 0 {
        return vec![0.0; tw * th];
    }
    let mut out = vec![0.0f64; tw * th];
    for y in 0..th {
        let sy = ((y * h) / th).min(h - 1);
        for x in 0..tw {
            let sx = ((x * w) / tw).min(w - 1);
            out[y * tw + x] = gray[sy * w + sx];
        }
    }
    out
}

fn segment_uniform(width: usize, n_chars: usize) -> Vec<(usize, usize)> {
    if n_chars == 0 || width == 0 {
        return Vec::new();
    }
    let (base, rem) = (width / n_chars, width % n_chars);
    let mut cells = Vec::with_capacity(n_chars);
    let mut start = 0usize;
    for i in 0..n_chars {
        let end = (start + base + usize::from(i < rem)).min(width);
        cells.push((start, end.max(start + 1).min(width)));
        start = end;
    }
    cells
}

fn lev(a: &[u8], b: &[u8]) -> usize {
    let (m, n) = (a.len(), b.len());
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut cur = vec![0usize; n + 1];
    for i in 1..=m {
        cur[0] = i;
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[n]
}

struct Line {
    gray: Vec<f64>,
    w: usize,
    h: usize,
    gt: Vec<u8>,
}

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
            continue;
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
                continue;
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

/// One character cell → a fixed-size raw grayscale patch (`patch_w × col_height`), flattened. The
/// RandomLayer projects this; nothing here is thresholded or hashed.
fn cell_patch(
    resized: &[f64],
    rw: usize,
    col_h: usize,
    cell: (usize, usize),
    patch_w: usize,
) -> Vec<f32> {
    let (s, e) = cell;
    let cw = (e - s).max(1);
    let mut out = vec![0.0f32; patch_w * col_h];
    for y in 0..col_h {
        for x in 0..patch_w {
            let sx = s + (x * cw) / patch_w;
            let sx = sx.min(rw.saturating_sub(1));
            out[y * patch_w + x] = resized[y * rw + sx] as f32;
        }
    }
    out
}

fn run(
    col_h: usize,
    patch_w: usize,
    embed_dim: usize,
    train: &[Line],
    test: &[Line],
) -> (f64, f64, f64) {
    let ctx_dim = 96usize;
    let encoder = RandomLayer::new(patch_w * col_h, ctx_dim, 1);
    let mut jepa = FoldJepa::new(ctx_dim, 256, embed_dim, 1.0, 7);

    for line in train {
        let resized = resize(
            &line.gray,
            line.w,
            line.h,
            {
                let scale = col_h as f64 / line.h.max(1) as f64;
                ((line.w as f64 * scale).round() as usize).max(1)
            },
            col_h,
        );
        let rw = resized.len() / col_h.max(1);
        let cells = segment_uniform(rw, line.gt.len());
        for (ci, &cell) in cells.iter().enumerate() {
            let patch = cell_patch(&resized, rw, col_h, cell, patch_w);
            let feat = encoder.map(&patch, 1);
            jepa.fold(&feat, line.gt[ci] as usize);
        }
    }
    let reader = jepa.reader();

    let (mut err, mut chars, mut mse_sum) = (0usize, 0usize, 0.0f64);
    for line in test {
        let scale = col_h as f64 / line.h.max(1) as f64;
        let rw = ((line.w as f64 * scale).round() as usize).max(1);
        let resized = resize(&line.gray, line.w, line.h, rw, col_h);
        let cells = segment_uniform(rw, line.gt.len());
        let mut pred: Vec<u8> = Vec::with_capacity(cells.len());
        for (ci, &cell) in cells.iter().enumerate() {
            let patch = cell_patch(&resized, rw, col_h, cell, patch_w);
            let feat = encoder.map(&patch, 1);
            pred.push(reader.predict(&feat) as u8);
            mse_sum += reader.embed_mse(&feat, line.gt[ci] as usize);
        }
        err += lev(&pred, &line.gt);
        chars += line.gt.len();
    }
    (
        err as f64 / chars.max(1) as f64,
        mse_sum / chars.max(1) as f64,
        chars as f64,
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).cloned().unwrap_or_else(|| {
        eprintln!("usage: omnidoc_jepa <omnidocbench_dir> [--train-pages 40] [--test-pages 10]");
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

    println!("═══ omnidoc_jepa — FoldJepa on REAL OmniDocBench pages ═══\n");

    let raw = std::fs::read_to_string(format!("{dir}/OmniDocBench.json"))
        .expect("read OmniDocBench.json");
    let t = parse_surface(Surface::Json, &raw).expect("parse OmniDocBench.json");
    let records = arr(&t);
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
        eprintln!("no usable lines found");
        std::process::exit(1);
    }

    println!(
        "{:<10} {:>10} {:>10} {:>12} {:>12} {:>9}",
        "COL_H", "PATCH_W", "EMBED_D", "CER%", "EMBED MSE", "SECS"
    );
    println!("{}", "─".repeat(68));
    let mut best: Option<(usize, usize, usize, f64)> = None;
    for &col_h in &[32usize, 64] {
        for &embed_dim in &[32usize, 64] {
            let t = Instant::now();
            let (cer, mse, chars) = run(col_h, 16, embed_dim, &train, &test);
            let secs = t.elapsed().as_secs_f64();
            println!(
                "{:<10} {:>10} {:>10} {:>12.2} {:>12.6} {:>9.1}",
                col_h,
                16,
                embed_dim,
                100.0 * cer,
                mse,
                secs
            );
            if chars == 0.0 {
                continue;
            }
            if best.is_none_or(|(_, _, _, b)| cer < b) {
                best = Some((col_h, 16, embed_dim, cer));
            }
        }
    }

    if let Some((col_h, patch_w, embed_dim, cer)) = best {
        println!(
            "\nargmin: COL_H={col_h} PATCH_W={patch_w} EMBED_D={embed_dim} → CER {:.2}%",
            100.0 * cer
        );
        println!("compare: omnidoc_ocr.rs (discrete canonical tokens) measured ~85% CER on the same lines");
    }

    println!("\ncaveats (unchanged from omnidoc_ocr.rs — same protocol, different model):");
    println!("  - known-length segmentation (recognition CER, not full pipeline CER)");
    println!("  - English-only; {train_pages} train / {test_pages} test pages");
    println!(
        "  - context encoder is a FIXED random projection (RandomLayer) — per the paper's own"
    );
    println!("    §4, this is the ceiling on all three contestants, not the predictor; a LEARNED");
    println!("    (e.g. spectral coupling) encoder is the open next step, not measured here");
}
