//! `omnidoc_cca` — DOES A LEARNED ENCODER LIFT THE CER? Four arms on the SAME real OmniDocBench lines as `omnidoc_ocr.rs`, scored via `FoldJepa`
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

/// Which encoder an arm uses. Everything else — the pages, the resize, the segmentation, the
/// predictor, the decode, the CER — is identical across arms, so a difference is the encoder.
#[derive(Clone, Copy, PartialEq)]
enum Arm {
    /// Fixed random context projection + fixed Gaussian target table. The published baseline.
    Random,
    /// Fixed random context + target table LEARNED from byte co-occurrence (`spectral`).
    SpectralTarget,
    /// BOTH views learned from the cross-moment SVD (`crossmoment`).
    Cross,
    /// As `Cross`, with ridge-damped diagonal whitening — the cheap approximation to textbook CCA.
    CrossWhitened,
    /// REAL CCA (`modelfold::train::cca`): proper eigenbasis whitening of BOTH views, closed-form, via the
    /// same moments `FoldTrainer` already accumulates for ridge. Unlike `CrossWhitened`'s diagonal
    /// approximation, this one's singular values are genuine `[0,1]`-bounded canonical correlations.
    Cca,
}

impl Arm {
    fn label(self) -> &'static str {
        match self {
            Arm::Random => "random (baseline)",
            Arm::SpectralTarget => "spectral target",
            Arm::Cross => "cross-moment",
            Arm::CrossWhitened => "cross-moment+whiten",
            Arm::Cca => "cca (real, whitened)",
        }
    }
}

/// Walk every training cell once, handing `(patch, byte)` to `f`. Factored out so the encoder-
/// building pass and the predictor-folding pass provably see the SAME cells in the same order.
fn each_train_cell(col_h: usize, patch_w: usize, train: &[Line], mut f: impl FnMut(&[f32], usize)) {
    for line in train {
        let scale = col_h as f64 / line.h.max(1) as f64;
        let rw = ((line.w as f64 * scale).round() as usize).max(1);
        let resized = resize(&line.gray, line.w, line.h, rw, col_h);
        let rw = resized.len() / col_h.max(1);
        let cells = segment_uniform(rw, line.gt.len());
        for (ci, &cell) in cells.iter().enumerate() {
            let patch = cell_patch(&resized, rw, col_h, cell, patch_w);
            f(&patch, line.gt[ci] as usize);
        }
    }
}

/// `score_on` is normally `test`. Passing `train` gives the CLOSED-BOOK diagnostic: if CER stays at
/// the ceiling even when scoring the very lines that were folded in, the features cannot separate
/// characters at all and no amount of encoder or predictor work will help — the information was
/// destroyed upstream, in the segmentation. If instead train-CER collapses, the features are fine
/// and the gap is generalisation. One run distinguishes two completely different research programs.
fn run(
    arm: Arm,
    col_h: usize,
    patch_w: usize,
    embed_dim: usize,
    train: &[Line],
    score_on: &[Line],
) -> (f64, f64, f64) {
    let raw_dim = patch_w * col_h;
    let ctx_dim = 96usize;
    let rnd = RandomLayer::new(raw_dim, ctx_dim, 1);

    // ── Phase 1: build the encoder (itself a fold over the same cells) ──
    let cross: Option<modelfold::CrossEncoder> = match arm {
        Arm::Cross | Arm::CrossWhitened => {
            let mut cm = modelfold::CrossMoment::new(raw_dim, 256);
            each_train_cell(col_h, patch_w, train, |patch, byte| {
                cm.fold_onehot(patch, byte)
            });
            let src = if arm == Arm::CrossWhitened {
                cm.whiten(1e-3)
            } else {
                cm
            };
            Some(src.encoder(embed_dim, 48))
        }
        _ => None,
    };
    // REAL CCA gets its own encoder type (`CcaEncoder`, not `CrossEncoder`) — same `project`/
    // `target_table`/`dim` shape by design, but a distinct concrete type, so it needs its own
    // `Option` slot rather than sharing `cross`'s.
    let cca: Option<modelfold::CcaEncoder> = match arm {
        Arm::Cca => {
            let mut c = modelfold::Cca::new(raw_dim, 256);
            each_train_cell(col_h, patch_w, train, |patch, byte| {
                c.fold_onehot(patch, byte)
            });
            // ry = 256 = dy, NOT embed_dim: Syy's eigensolve is O(ry·iters·dy²), cheap at dy=256,
            // and truncating it is the exact bug `cca.rs`'s own regression test now guards — with a
            // shared small rank, ~85% of the byte alphabet's target rows came back bit-exact zero.
            Some(c.encoder(embed_dim, 256, 48, 1e-6))
        }
        _ => None,
    };
    let spectral_table: Option<Vec<f32>> = match arm {
        Arm::SpectralTarget => {
            // Bytes that co-occur within a line are coupled — the same "window" fold the spectral
            // encoder uses for graphs, applied to the byte alphabet.
            let mut coup = modelfold::Coupling::new(256);
            for line in train {
                let w: Vec<u32> = line.gt.iter().map(|b| u32::from(*b)).collect();
                coup.fold_window(&w);
            }
            Some(coup.encoder(embed_dim, 48).table())
        }
        _ => None,
    };

    // The context feature for an arm, and the JEPA it feeds. `cross` and `cca` are mutually
    // exclusive per-arm (only one is ever `Some`), so checking `cca` first is just precedence, not
    // a real ambiguity.
    let feat = |patch: &[f32]| -> Vec<f32> {
        match (&cca, &cross) {
            (Some(e), _) => e.project(patch),
            (None, Some(e)) => e.project(patch),
            (None, None) => rnd.map(patch, 1),
        }
    };
    let in_dim = match (&cca, &cross) {
        (Some(e), _) => e.dim(),
        (None, Some(e)) => e.dim(),
        (None, None) => ctx_dim,
    };
    let mut jepa = match (&cca, &cross, &spectral_table) {
        (Some(e), _, _) => FoldJepa::with_target_embed(in_dim, 256, e.dim(), 1.0, e.target_table()),
        (None, Some(e), _) => {
            FoldJepa::with_target_embed(in_dim, 256, e.dim(), 1.0, e.target_table())
        }
        (None, None, Some(t)) => {
            FoldJepa::with_target_embed(in_dim, 256, t.len() / 256, 1.0, t.clone())
        }
        (None, None, None) => FoldJepa::new(in_dim, 256, embed_dim, 1.0, 7),
    };

    // ── Phase 2: fold the predictor ──
    each_train_cell(col_h, patch_w, train, |patch, byte| {
        jepa.fold(&feat(patch), byte)
    });
    let reader = jepa.reader();

    // ── Score: identical protocol for every arm ──
    let (mut err, mut chars, mut mse_sum) = (0usize, 0usize, 0.0f64);
    for line in score_on {
        let scale = col_h as f64 / line.h.max(1) as f64;
        let rw = ((line.w as f64 * scale).round() as usize).max(1);
        let resized = resize(&line.gray, line.w, line.h, rw, col_h);
        let rw = resized.len() / col_h.max(1);
        let cells = segment_uniform(rw, line.gt.len());
        let mut pred: Vec<u8> = Vec::with_capacity(cells.len());
        for (ci, &cell) in cells.iter().enumerate() {
            let patch = cell_patch(&resized, rw, col_h, cell, patch_w);
            let f = feat(&patch);
            pred.push(reader.predict(&f) as u8);
            mse_sum += reader.embed_mse(&f, line.gt[ci] as usize);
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

/// Per-position character accuracy, bucketed into deciles of the line. Same training path as
/// [`run`]; only the scoring bookkeeping differs.
fn positional(
    arm: Arm,
    col_h: usize,
    patch_w: usize,
    embed_dim: usize,
    train: &[Line],
    score_on: &[Line],
) -> (
    [usize; 10],
    [usize; 10],
    [usize; 256],
    [usize; 4],
    [usize; 256],
    f64,
    f64,
) {
    let raw_dim = patch_w * col_h;
    // `Arm::Cross`/`Arm::Cca` need different concrete encoder types (`CrossEncoder`/`CcaEncoder`,
    // same `project`/`target_table`/`dim` shape by design) — same dispatch-by-Option pattern `run`
    // uses, so this diagnostic can be pointed at either arm for a direct, scale-invariant compare.
    let cross: Option<modelfold::CrossEncoder> = (arm == Arm::Cross).then(|| {
        let mut cm = modelfold::CrossMoment::new(raw_dim, 256);
        each_train_cell(col_h, patch_w, train, |patch, byte| {
            cm.fold_onehot(patch, byte)
        });
        cm.encoder(embed_dim, 48)
    });
    let cca: Option<modelfold::CcaEncoder> = (arm == Arm::Cca).then(|| {
        let mut c = modelfold::Cca::new(raw_dim, 256);
        each_train_cell(col_h, patch_w, train, |patch, byte| {
            c.fold_onehot(patch, byte)
        });
        c.encoder(embed_dim, 256, 48, 1e-6) // ry = dy — the fix; see Cca::encoder's docs
    });
    let project = |patch: &[f32]| -> Vec<f32> {
        match (&cca, &cross) {
            (Some(e), _) => e.project(patch),
            (None, Some(e)) => e.project(patch),
            (None, None) => unreachable!("positional() called with an arm it doesn't support"),
        }
    };
    let (dim, table) = match (&cca, &cross) {
        (Some(e), _) => (e.dim(), e.target_table()),
        (None, Some(e)) => (e.dim(), e.target_table()),
        (None, None) => unreachable!(),
    };

    let mut jepa = FoldJepa::with_target_embed(dim, 256, dim, 1.0, table);
    each_train_cell(col_h, patch_w, train, |patch, byte| {
        jepa.fold(&project(patch), byte)
    });
    let reader = jepa.reader();

    // Class prior from the TRAINING bytes — the decode-side correction for collapse.
    let mut freq = [0f64; 256];
    let mut ntot = 0f64;
    for line in train {
        for &b in &line.gt {
            freq[b as usize] += 1.0;
            ntot += 1.0;
        }
    }
    // A byte never seen in training must be MASKED, not merely improbable: `cos - lambda*ln p`
    // with a tiny `p` ADDS a large constant, so a floor-valued prior makes unseen classes win
    // outright. +1e9 drives them to -inf under any lambda > 0 and is inert at lambda = 0.
    let log_prior: Vec<f64> = freq
        .iter()
        .map(|c| {
            if *c <= 0.0 {
                1e9
            } else {
                (c / ntot.max(1.0)).ln()
            }
        })
        .collect();

    let (mut ok, mut n) = ([0usize; 10], [0usize; 10]);
    let mut pred_hist = [0usize; 256];
    let mut rank_sum = 0f64;
    let mut rank_n = 0usize;
    let mut top5 = 0usize;
    let mut bal_ok = [0usize; 4];
    let mut bal_hist = [0usize; 256];
    let lambdas = [0.0f64, 0.10, 0.25, 0.50];
    for line in score_on {
        let scale = col_h as f64 / line.h.max(1) as f64;
        let rw = ((line.w as f64 * scale).round() as usize).max(1);
        let resized = resize(&line.gray, line.w, line.h, rw, col_h);
        let rw = resized.len() / col_h.max(1);
        let cells = segment_uniform(rw, line.gt.len());
        let total = cells.len().max(1);
        for (ci, &cell) in cells.iter().enumerate() {
            let patch = cell_patch(&resized, rw, col_h, cell, patch_w);
            let proj = project(&patch);
            let p = reader.predict(&proj) as u8;
            for (li, &lam) in lambdas.iter().enumerate() {
                let bp = reader.predict_balanced(&proj, &log_prior, lam) as u8;
                if bp == line.gt[ci] {
                    bal_ok[li] += 1;
                }
                if li == 2 {
                    bal_hist[bp as usize] += 1;
                }
            }
            // Where does the TRUE byte rank among all 256 cosine scores? Uninformative features
            // put it at the 50th percentile on average; informative ones push it toward 0.
            let sc = reader.scores(&proj);
            let truth = sc[line.gt[ci] as usize];
            let better = sc.iter().filter(|v| **v > truth).count();
            rank_sum += better as f64 / 255.0;
            rank_n += 1;
            if better < 5 {
                top5 += 1;
            }
            let d = ((ci * 10) / total).min(9);
            pred_hist[p as usize] += 1;
            n[d] += 1;
            if p == line.gt[ci] {
                ok[d] += 1;
            }
        }
    }
    (
        ok,
        n,
        pred_hist,
        bal_ok,
        bal_hist,
        rank_sum / rank_n.max(1) as f64,
        top5 as f64 / rank_n.max(1) as f64,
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
        "{:<22} {:>7} {:>8} {:>10} {:>13} {:>8}",
        "ARM", "COL_H", "EMBED_D", "CER%", "EMBED MSE", "SECS"
    );
    println!("{}", "─".repeat(72));
    let score_train = args.iter().any(|a| a == "--score-train");
    let scored: &[Line] = if score_train { &train } else { &test };
    if score_train {
        println!("*** CLOSED-BOOK DIAGNOSTIC: scoring on the TRAINING lines ***\n");
    }
    let arms = [
        Arm::Random,
        Arm::SpectralTarget,
        Arm::Cross,
        Arm::CrossWhitened,
        Arm::Cca,
    ];
    let mut best: Option<(Arm, usize, usize, f64)> = None;
    let mut baseline: Option<f64> = None;

    for &col_h in &[32usize, 64] {
        for &embed_dim in &[32usize, 64] {
            for &arm in &arms {
                let t = Instant::now();
                let (cer, mse, chars) = run(arm, col_h, 16, embed_dim, &train, scored);
                let secs = t.elapsed().as_secs_f64();
                println!(
                    "{:<22} {:>7} {:>8} {:>10.2} {:>13.6} {:>8.1}",
                    arm.label(),
                    col_h,
                    embed_dim,
                    100.0 * cer,
                    mse,
                    secs
                );
                if chars == 0.0 {
                    continue;
                }
                if arm == Arm::Random && baseline.is_none_or(|b| cer < b) {
                    baseline = Some(cer);
                }
                if best.is_none_or(|(_, _, _, b)| cer < b) {
                    best = Some((arm, col_h, embed_dim, cer));
                }
            }
            println!();
        }
    }

    if let (Some((arm, col_h, embed_dim, cer)), Some(base)) = (best, baseline) {
        println!(
            "argmin: {} COL_H={col_h} EMBED_D={embed_dim} → CER {:.2}%",
            arm.label(),
            100.0 * cer
        );
        println!("best random-encoder baseline → CER {:.2}%", 100.0 * base);
        let delta = 100.0 * (base - cer);
        if delta > 0.0 {
            println!("LEARNED ENCODER LIFT: {delta:.2} CER points");
        } else {
            println!(
                "NO LIFT: the learned encoder did not beat the random one ({delta:.2} points)"
            );
        }
    }

    // ── Positional diagnostic: is the ceiling phase drift in the segmentation? ──
    //
    // `segment_uniform` cuts a line into equal-width cells. Real glyphs have unequal advance
    // widths, so the cut boundaries walk out of phase with the actual characters as you move along
    // the line — character 0 is aligned by construction (the crop starts at the text), and the
    // misalignment accumulates from there. If that is the ceiling, per-position accuracy must be
    // high at the start and decay. If accuracy is FLAT across position, drift is not the cause and
    // this hypothesis is wrong.
    {
        println!("\n═══ positional diagnostic (cross-moment, COL_H=32, D=64) ═══");
        let (pos_ok, pos_n, pred_hist, bal_ok, bal_hist, mean_rank, top5) =
            positional(Arm::Cross, 32, 16, 64, &train, scored);
        println!("{:<14} {:>10} {:>10}", "POSITION", "ACC%", "N");
        println!("{}", "─".repeat(36));
        for d in 0..10usize {
            if pos_n[d] == 0 {
                continue;
            }
            println!(
                "{:<14} {:>10.2} {:>10}",
                format!("{}–{}%", d * 10, (d + 1) * 10),
                100.0 * pos_ok[d] as f64 / pos_n[d] as f64,
                pos_n[d]
            );
        }
        // Is the model actually discriminating, or just emitting the majority class? A ridge read
        // decoded by argmax collapses toward the most frequent target when the features carry
        // little signal — and ~15% is suspiciously close to the frequency of a space in English.
        let mut gt_hist = [0usize; 256];
        let mut pr_hist = [0usize; 256];
        for line in scored {
            for &b in &line.gt {
                gt_hist[b as usize] += 1;
            }
        }
        for (b, c) in pred_hist.iter().enumerate() {
            pr_hist[b] = *c;
        }
        let tot_gt: usize = gt_hist.iter().sum();
        let tot_pr: usize = pr_hist.iter().sum();
        let show = |h: &[usize; 256], tot: usize, what: &str| {
            let mut idx: Vec<usize> = (0..256).collect();
            idx.sort_by_key(|i| std::cmp::Reverse(h[*i]));
            let distinct = h.iter().filter(|c| **c > 0).count();
            let top: Vec<String> = idx
                .iter()
                .take(5)
                .filter(|i| h[**i] > 0)
                .map(|i| {
                    let ch = if *i >= 32 && *i < 127 {
                        (*i as u8 as char).to_string()
                    } else {
                        format!("\\x{i:02x}")
                    };
                    format!("'{ch}' {:.1}%", 100.0 * h[*i] as f64 / tot.max(1) as f64)
                })
                .collect();
            println!("{what:<12} distinct={distinct:<4} top: {}", top.join("  "));
        };
        println!();
        show(&gt_hist, tot_gt, "ground truth");
        show(&pr_hist, tot_pr, "predicted");
        let majority =
            100.0 * gt_hist.iter().max().copied().unwrap_or(0) as f64 / tot_gt.max(1) as f64;
        println!("majority-class baseline = {majority:.2}%  (predict the single commonest byte every time)");

        // Does a class-prior correction recover signal the plain argmax threw away?
        let ncells: usize = pos_n.iter().sum();
        println!("\nprior-corrected decode  argmax_t [ cos - lambda*ln p(t) ]:");
        for (li, lam) in [0.0f64, 0.10, 0.25, 0.50].iter().enumerate() {
            println!(
                "  lambda={lam:<5} accuracy {:>6.2}%",
                100.0 * bal_ok[li] as f64 / ncells.max(1) as f64
            );
        }
        show(&bal_hist, bal_hist.iter().sum(), "bal@0.25");
        println!("\nIS THERE ANY SIGNAL?");
        println!(
            "  mean percentile rank of the TRUE byte = {:.3}  (0.500 = pure noise, 0.0 = perfect)",
            mean_rank
        );
        println!(
            "  true byte in top-5 of 256             = {:.2}%  (uniform chance 1.96%)",
            100.0 * top5
        );

        let head = pos_ok[0] as f64 / pos_n[0].max(1) as f64;
        let tail = pos_ok[9] as f64 / pos_n[9].max(1) as f64;
        println!(
            "\nfirst decile {:.2}%  vs  last decile {:.2}%  →  {}",
            100.0 * head,
            100.0 * tail,
            if head > tail + 0.05 {
                "DECAY: consistent with phase drift"
            } else {
                "FLAT: phase drift is NOT the explanation"
            }
        );

        // Is CCA's much-lower embedding MSE real signal or a scale artifact? MSE is NOT
        // comparable across arms — CCA whitens to unit variance per canonical dimension, so its
        // embedding vectors can simply have smaller norms than PLS's raw covariance-scale ones,
        // which alone would shrink MSE with no improvement in what actually gets predicted. Cosine
        // rank is scale-invariant (both sides are normalized before the dot product in
        // `FoldJepaReader::scores`), so it is the fair, direct comparison against Cross's numbers
        // above rather than trusting the MSE column again.
        let (_, _, _, _, _, cca_rank, cca_top5) = positional(Arm::Cca, 32, 16, 64, &train, scored);
        println!("\n═══ same check, CCA arm (scale-invariant — MSE above is NOT comparable across arms) ═══");
        println!("  mean percentile rank of the TRUE byte = {cca_rank:.3}  (cross-moment was {mean_rank:.3})");
        println!(
            "  true byte in top-5 of 256             = {:.2}%  (cross-moment was {:.2}%)",
            100.0 * cca_top5,
            100.0 * top5
        );
    }

    println!("\ncaveats:");
    println!("  - known-length segmentation (recognition CER, not full pipeline CER)");
    println!("  - English-only; {train_pages} train / {test_pages} test pages");
    println!(
        "  - the learned arms are TWO-PHASE folds: pass 1 builds the encoder, pass 2 folds the"
    );
    println!(
        "    predictor. Each phase is order-free and shard-mergeable, but the data is visited"
    );
    println!("    twice. A true single-pass form exists — accumulate the raw Gram alongside the");
    println!("    cross-moment and project it at freeze time, since projection is linear — and is");
    println!("    not implemented here.");
    println!("  - cross-moment SVD is PLS; textbook CCA whitens by both views' full covariance.");
    println!(
        "    The whitened arm uses a DIAGONAL ridge approximation, not the full inverse sqrt."
    );
}
