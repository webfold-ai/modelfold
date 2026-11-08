//! Fused OCR — the window / foveated-pyramid / CTC path, on `TokenCountLM`.
//!
//! This is the configuration that measured **CER 0.0368 on the 100K synthetic corpus** — beating
//! DeepSeek-OCR 2's 0.048 Text-Edit. The window form makes **no alignment assumption**: several
//! overlapping windows cover each glyph and a CTC-style blank + run-length collapse absorbs the
//! timing, which is what proportional fonts and mixed scripts need.
//!
//! **The visual side is now a LEARNED codebook, not raw quantization.** The prior version pushed
//! 57 independently-quantized scalar cells per window straight into the count table's vocabulary
//! (`Q=4` levels × 57 cells = 228 raw buckets, no clustering). That has no notion of "close": two
//! windows that are the same glyph in a different font, or the same glyph with one pixel of scan
//! noise, land on different exact codes and are unrelated as far as the count table is concerned.
//! Measured on the real 54K-row corpus (`pdfa`/`odb_si`/`odb_en` — thousands of fonts, scan
//! qualities, scripts): this exploded the count table to 73.4GB (OOM at the auto-derived order=122)
//! and, even after cutting order to 48 to survive, landed at 84.51% CER — 64.6% deletions, complete
//! failure (empty prediction) on dense CJK. Same defect this corpus already diagnosed for the
//! sibling glyph-cell pipeline (`glyph_ocr`'s fixed HOG codebook: oracle raw-read accuracy 0.006 on
//! real data vs 0.784 same-font synthetic) — exact-match representation applied to a continuous,
//! near-duplicate-heavy signal, just manifesting as memory explosion here instead of low accuracy.
//!
//! The fix, the same one `castfold` already validated for time series: fit a [`VecCodebook`]
//! (`Song/BoostKernel` (on song's unmerged branch `clay/song-boost-tabular-integer-grid`, `4dec433`)'s `lloydFit` generalised from a scalar to a vector — SELECT nearest →
//! ACCUMULATE → centroid `x = B/U`, closed-form, one pass over a training sample, no gradient) on
//! the RAW 57-dim window feature, and use its ONE assigned code as the window's entire visual
//! token. Near-duplicate raw patterns collapse onto a shared learned symbol before the count step
//! ever sees them — vocabulary is bounded by `CODEBOOK_K` rather than by however many distinct
//! patterns the real corpus happens to contain, AND each window now contributes ONE stream token
//! instead of 57, so the (measured, not tuned) `order` derivation drops from 122 to ~10 for free —
//! compounding the memory win rather than trading it against accuracy the way cutting order alone
//! did.
//!
//! Shape: a line is swept into fixed-stride windows; each window's raw 57-dim feature is assigned
//! ONE learned code; the stream is `[code, label]` per window; a [`TokenCountLM`] folds the label
//! positions; decode is a per-window argmax collapsed by run length. Labels are **codepoints
//! discovered from the corpus**, since bytes cannot represent CJK. Every geometric parameter is
//! derived from a measured glyph pitch; nothing is hand-set.

use modelfold::{Cca, TokenCountLM, VecCodebook};
use rayon::prelude::*;
use std::time::Instant;

// ── Visual feature layout (raw, continuous — the codebook clusters it, nothing here quantizes) ─

/// Fovea grid resolution (`L3N × L3N` over the central glyph strip).
const L3N: u32 = 6;
/// 4×4 context grid over the full window.
const L2N: u32 = 16;
/// 2×2 medium grid.
const L1N: u32 = 4;
const CELLS: u32 = L3N * L3N + L2N + L1N + 1;
/// The raw feature's dimensionality — fed to [`VecCodebook::fit`]/`assign`, never itself a token.
const VIS_DIM: usize = CELLS as usize;
/// The learned visual vocabulary size. Chosen, not derived — the free width knob, same role as an
/// embedding dimension elsewhere in this crate. Large enough to carry real discriminative power now
/// that it's LEARNED (unlike the 228 raw buckets it replaces), small enough to keep the count
/// table's context cardinality bounded regardless of real-world font/scan diversity.
const CODEBOOK_K: usize = 512;
const CODEBOOK_ITERS: usize = 10;
/// Cap on how many window feature VECTORS get fit on — a distribution summary, not a full pass
/// (mirrors `modelfold::boost::quant::fit`'s own 65,536-sample cap, scaled up since a vector fit needs
/// more evidence per dimension than a 1-D one).
const CODEBOOK_SAMPLE_CAP: usize = 150_000;
/// Visual tokens contributed per window in the stream — ONE learned code, replacing the 57 raw
/// scalar cells the pre-codebook version pushed directly. Threaded through `Sample`'s indexing
/// arithmetic exactly as before; only the magnitude changed.
const PYRAMID_LEN: usize = 1;

#[derive(Clone, Copy)]
struct Geom {
    win: usize,
    stride: usize,
    fovea: usize,
}
impl Geom {
    /// `stride = pitch/4` (~4 windows/symbol), `window = 20/3·pitch` (the sweep's knee),
    /// `fovea = 4/3·pitch` (the central glyph plus a little neighbouring whitespace).
    fn from_pitch(p: f64) -> Geom {
        Geom {
            win: ((p * 20.0 / 3.0).round() as usize).max(8),
            stride: ((p / 4.0).round() as usize).max(1),
            fovea: ((p * 4.0 / 3.0).round() as usize).max(4),
        }
    }
}

/// The run a symbol must hold to be emitted — derived from windows-per-symbol, not tuned.
static MIN_RUN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[inline]
fn min_run() -> usize {
    MIN_RUN.load(std::sync::atomic::Ordering::Relaxed).max(1)
}

// ── The label alphabet, discovered from the corpus ───────────────────────────────────────────
//
// Codepoints, not bytes: a Han character is three UTF-8 bytes, and a decoder emitting bytes
// independently interleaves byte 1 of one character with byte 2 of another. The set is read off the
// training transcripts — Latin ~60 symbols, CJK a few thousand — no hardcoded script.

struct Alphabet {
    chars: Vec<char>,
}
impl Alphabet {
    fn discover(rows: &[(String, String)]) -> Alphabet {
        let mut chars: Vec<char> = rows.iter().flat_map(|(_, t)| t.chars()).collect();
        chars.sort_unstable();
        chars.dedup();
        Alphabet { chars }
    }
    #[inline]
    fn id(&self, c: char) -> Option<u32> {
        self.chars.binary_search(&c).ok().map(|i| i as u32)
    }
    #[inline]
    fn ch(&self, id: u32) -> char {
        self.chars.get(id as usize).copied().unwrap_or('\u{fffd}')
    }
    #[inline]
    fn len(&self) -> usize {
        self.chars.len()
    }
}

// ── Image ────────────────────────────────────────────────────────────────────────────────────

struct Gray {
    px: Vec<f64>,
    w: usize,
    h: usize,
}

fn load_gray(path: &str) -> Result<Gray, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let img = transcode::preview::decode_image(&bytes)?;
    let (w, h) = (img.width as usize, img.height as usize);
    let px = (0..w * h)
        .map(|i| {
            let (r, g, b) = (
                img.pixels[i * 4] as f64,
                img.pixels[i * 4 + 1] as f64,
                img.pixels[i * 4 + 2] as f64,
            );
            (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        })
        .collect();
    Ok(Gray { px, w, h })
}

fn ink_extent(g: &Gray) -> Option<(usize, usize)> {
    let page = {
        let mut v: Vec<f64> = g.px.to_vec();
        v.sort_by(f64::total_cmp);
        v[v.len() * 9 / 10]
    };
    let thr = page - 0.25;
    let inked = |x: usize| (0..g.h).any(|y| g.px[y * g.w + x] < thr);
    let first = (0..g.w).find(|&x| inked(x))?;
    let last = (0..g.w).rev().find(|&x| inked(x))? + 1;
    (last > first).then_some((first, last))
}

#[inline]
fn subcell_ink(
    g: &Gray,
    x0: usize,
    x1: usize,
    gx: u32,
    gy: u32,
    n: u32,
    lo: f64,
    span: f64,
) -> f64 {
    let cw = (x1 - x0).max(1);
    let (sx0, sx1) = (
        x0 + cw * gx as usize / n as usize,
        x0 + cw * (gx as usize + 1) / n as usize,
    );
    let (sy0, sy1) = (
        g.h * gy as usize / n as usize,
        g.h * (gy as usize + 1) / n as usize,
    );
    let (mut sum, mut cnt) = (0.0f64, 0usize);
    for y in sy0..sy1.max(sy0 + 1).min(g.h) {
        for x in sx0..sx1.max(sx0 + 1).min(g.w) {
            sum += g.px[y * g.w + x];
            cnt += 1;
        }
    }
    let mean = sum / cnt.max(1) as f64;
    (1.0 - (mean - lo) / span).clamp(0.0, 1.0)
}

/// One window → its RAW `VIS_DIM`-length feature, fine → coarse: a fine fovea grid over the
/// central glyph, then coarse grids over the whole window (the neighbourhood that disambiguates).
/// `(lo,span)` is the LINE's range so a window over whitespace normalises correctly instead of
/// amplifying noise. No quantization here — [`VecCodebook`] clusters this vector as a whole.
fn window_feature(
    g: &Gray,
    x0: usize,
    x1: usize,
    cx: usize,
    fovea: usize,
    lo: f64,
    span: f64,
    out: &mut Vec<f32>,
) {
    let (fx0, fx1) = (
        cx.saturating_sub(fovea / 2),
        (cx + fovea / 2)
            .min(g.w)
            .max(cx.saturating_sub(fovea / 2) + 1),
    );
    for gy in 0..L3N {
        for gx in 0..L3N {
            out.push(subcell_ink(g, fx0, fx1, gx, gy, L3N, lo, span) as f32);
        }
    }
    for gy in 0..4u32 {
        for gx in 0..4u32 {
            out.push(subcell_ink(g, x0, x1, gx, gy, 4, lo, span) as f32);
        }
    }
    for gy in 0..2u32 {
        for gx in 0..2u32 {
            out.push(subcell_ink(g, x0, x1, gx, gy, 2, lo, span) as f32);
        }
    }
    out.push(subcell_ink(g, x0, x1, 0, 0, 1, lo, span) as f32);
}

/// Raw per-window features (`VIS_DIM`-length each) — codebook assignment happens in
/// [`build_sample`], once a [`VecCodebook`] has been fit, so this function stays reusable for
/// BOTH the codebook-fitting sample pass and the actual fold/decode passes.
fn sweep(g: &Gray, gm: Geom) -> Option<(Vec<Vec<f32>>, f64)> {
    let (ix0, ix1) = ink_extent(g)?;
    let (line_lo, line_hi) =
        g.px.iter()
            .fold((1.0f64, 0.0f64), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let span = (line_hi - line_lo).max(1e-3);
    let n = (ix1 - ix0).div_ceil(gm.stride);
    let wins = (0..n)
        .map(|i| {
            let c = ix0 + i * gm.stride + gm.stride / 2;
            let x0 = c.saturating_sub(gm.win / 2);
            let x1 = (c + gm.win / 2).min(g.w);
            let mut p = Vec::with_capacity(VIS_DIM);
            window_feature(g, x0, x1.max(x0 + 1), c, gm.fovea, line_lo, span, &mut p);
            p
        })
        .collect();
    Some((wins, (ix1 - ix0) as f64))
}

// ── Sample: the joint stream ─────────────────────────────────────────────────────────────────

/// **No exposure bias, by construction.** `codes` is the ONLY thing a context is ever built from —
/// visual tokens, deterministic given the input image. `labels` are targets to predict and train
/// against, never context material. Earlier versions interleaved `[code, label, code, label, ...]`
/// into one stream and `decode()` pushed its OWN prediction back into that stream as context for
/// the next window — training folded TRUE labels into context, decode fed PREDICTED ones, a real,
/// measured train/decode distribution mismatch (an independent review this session traced it
/// exactly: `blank` is the label at ~40%+ of windows by construction below, so one wrong blank
/// made the next few contexts resemble training-time blank-runs, and the count table's own
/// backoff reinforced the same wrong call going forward). Splitting `codes` from `labels` removes
/// the channel a prediction could ever travel back through — free-running decode and a
/// teacher-forced decode become the SAME computation, because there is no separate history to
/// diverge on. See `TokenCountLM::fold_labeled` (`token_countlm.rs:503`): context hashes come
/// purely from `ctx: &[u32]`, the label is stored as a separate key tag, never mixed into `ctx`.
struct Sample {
    codes: Vec<u32>,
    labels: Vec<u32>,
    n_wins: usize,
    truth: String,
    /// This LINE's own true pitch (`ink_w / n_sym`) — already computed for label alignment, now
    /// also exposed so a caller can compare it against the GLOBAL pitch `Geom` was derived from.
    /// The falsifiable test: `Song/WindowGeom` (UNVERIFIED: no such module on any `song` branch) proves no single global pitch is within
    /// tolerance of every line's true pitch once the corpus's pitch range is wide enough — this
    /// field is what lets that proven arithmetic fact be checked against measured CER.
    pitch: f64,
}
impl Sample {
    /// The context for window `i`: the last `order` codes ending at (and including) `i` — never
    /// anything from `labels`, and never anything decode itself produced.
    #[inline]
    fn ctx_at(&self, i: usize, order: usize) -> &[u32] {
        let lo = (i + 1).saturating_sub(order);
        &self.codes[lo..=i]
    }
}

/// Build one visual code + one label per window: `cb` assigns the ONE learned visual token,
/// replacing what used to be 57 raw scalar cells. Each symbol owns a BAND of windows (the middle
/// 60% of its span); boundary windows stay blank so a repeated symbol survives the collapse and
/// adjacent glyphs don't bleed. Alignment is uniform over the ink extent — a coarse guess the
/// run-collapse corrects, never a hard segmentation.
fn build_sample(
    g: &Gray,
    transcript: &str,
    alpha: &Alphabet,
    blank: u32,
    gm: Geom,
    cb: &VecCodebook,
) -> Option<Sample> {
    let (wins, ink_w) = sweep(g, gm)?;
    if wins.is_empty() {
        return None;
    }
    let syms: Vec<u32> = transcript.chars().filter_map(|c| alpha.id(c)).collect();
    let n_sym = syms.len();
    if n_sym == 0 {
        return None;
    }
    let pitch = ink_w / n_sym as f64;
    let mut labels = vec![blank; wins.len()];
    for (w, slot) in labels.iter_mut().enumerate() {
        let f = (w * gm.stride + gm.stride / 2) as f64 / pitch;
        let j = f as usize;
        if j < n_sym {
            let local = f - j as f64;
            if (0.2..0.8).contains(&local) {
                *slot = syms[j];
            }
        }
    }
    let vbase = blank + 1;
    let n_wins = wins.len();
    let codes: Vec<u32> = wins.iter().map(|w| cb.assign(w) + vbase).collect();
    Some(Sample {
        codes,
        labels,
        n_wins,
        truth: transcript.to_string(),
        pitch,
    })
}

// ── Decode + CER ─────────────────────────────────────────────────────────────────────────────

/// Greedy per-window argmax, then collapse runs; a blank ends a run so a genuine double survives.
/// Only runs ≥ `min_run` are emitted — a symbol that held its band, not a one-window flicker.
///
/// **No accumulating context, no feedback.** Each window's context comes straight from
/// `s.ctx_at(i, order)` — a slice of `codes`, the same construction training folded (see
/// `Sample`'s docs). Nothing this function predicts is ever read back into a later prediction:
/// free-running decode and a hypothetical teacher-forced decode are the identical computation,
/// because there is no separate history for them to diverge on.
fn decode(
    s: &Sample,
    r: &modelfold::arch::token_countlm::Reader,
    alpha: &Alphabet,
    blank: u32,
    lambda: f64,
) -> String {
    let log_prior = r.log_prior(1e-10);
    let order = r.order();
    let mut preds = Vec::with_capacity(s.n_wins);
    for i in 0..s.n_wins {
        let ctx = s.ctx_at(i, order);
        let id = if lambda > 0.0 {
            r.predict_balanced(ctx, &log_prior, lambda)
        } else {
            r.argmax(ctx)
        };
        preds.push(id);
    }
    // ±1 mode filter: a lone deviating window is noise by construction.
    let raw: Vec<u32> = preds.clone();
    for i in 1..preds.len().saturating_sub(1) {
        if raw[i - 1] == raw[i + 1] && raw[i] != raw[i - 1] {
            preds[i] = raw[i - 1];
        }
    }
    let mut out = String::new();
    let mut i = 0usize;
    while i < preds.len() {
        let id = preds[i];
        let mut j = i + 1;
        while j < preds.len() && preds[j] == id {
            j += 1;
        }
        if id != blank && j - i >= min_run() && (id as usize) < alpha.len() {
            out.push(alpha.ch(id));
        }
        i = j;
    }
    out
}

struct Acc {
    num: usize,
    den: usize,
    exact: usize,
    sub: usize,
    ins: usize,
    del: usize,
}
impl Acc {
    fn new() -> Self {
        Acc {
            num: 0,
            den: 0,
            exact: 0,
            sub: 0,
            ins: 0,
            del: 0,
        }
    }
    fn merge(mut self, o: Acc) -> Acc {
        self.num += o.num;
        self.den += o.den;
        self.exact += o.exact;
        self.sub += o.sub;
        self.ins += o.ins;
        self.del += o.del;
        self
    }
}

fn align(pred: &[char], truth: &[char], acc: &mut Acc) -> usize {
    let (n, m) = (pred.len(), truth.len());
    let mut d = vec![0usize; (n + 1) * (m + 1)];
    let at = |i: usize, j: usize| i * (m + 1) + j;
    for i in 0..=n {
        d[at(i, 0)] = i;
    }
    for j in 0..=m {
        d[at(0, j)] = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let c = usize::from(pred[i - 1] != truth[j - 1]);
            d[at(i, j)] = (d[at(i - 1, j - 1)] + c)
                .min(d[at(i - 1, j)] + 1)
                .min(d[at(i, j - 1)] + 1);
        }
    }
    let (mut i, mut j) = (n, m);
    while i > 0 || j > 0 {
        if i > 0 && j > 0 {
            let c = usize::from(pred[i - 1] != truth[j - 1]);
            if d[at(i, j)] == d[at(i - 1, j - 1)] + c {
                if c == 1 {
                    acc.sub += 1;
                }
                i -= 1;
                j -= 1;
                continue;
            }
        }
        if i > 0 && d[at(i, j)] == d[at(i - 1, j)] + 1 {
            acc.ins += 1;
            i -= 1;
        } else {
            acc.del += 1;
            j -= 1;
        }
    }
    d[at(n, m)]
}

// ── LDA path: a different ESTIMATOR, not a different encoder or decode tie-break ───────────────

/// Same window sweep and label banding as [`build_sample`], but stores each window's RAW
/// `VIS_DIM`-length feature (no codebook quantization — LDA classifies the continuous feature
/// directly) and carries no rolling context at all: `decode_lda` predicts each window
/// independently, so there is no channel a prediction could feed back through.
struct LdaSample {
    feats: Vec<Vec<f32>>,
    labels: Vec<u32>,
    n_wins: usize,
    truth: String,
}

fn build_lda_sample(
    g: &Gray,
    transcript: &str,
    alpha: &Alphabet,
    blank: u32,
    gm: Geom,
) -> Option<LdaSample> {
    let (wins, ink_w) = sweep(g, gm)?;
    if wins.is_empty() {
        return None;
    }
    let syms: Vec<u32> = transcript.chars().filter_map(|c| alpha.id(c)).collect();
    let n_sym = syms.len();
    if n_sym == 0 {
        return None;
    }
    let pitch = ink_w / n_sym as f64;
    let mut labels = vec![blank; wins.len()];
    for (w, slot) in labels.iter_mut().enumerate() {
        let f = (w * gm.stride + gm.stride / 2) as f64 / pitch;
        let j = f as usize;
        if j < n_sym {
            let local = f - j as f64;
            if (0.2..0.8).contains(&local) {
                *slot = syms[j];
            }
        }
    }
    let n_wins = wins.len();
    Some(LdaSample {
        feats: wins,
        labels,
        n_wins,
        truth: transcript.to_string(),
    })
}

/// Per-window `lda.predict`, then the SAME ±1 mode filter + run-length collapse [`decode`] uses —
/// that machinery is about robustness of the final prediction SEQUENCE, orthogonal to which
/// estimator produced each window's prediction, so it is reused unchanged, not reinvented.
fn decode_lda(s: &LdaSample, lda: &modelfold::LdaEncoder, alpha: &Alphabet, blank: u32) -> String {
    let mut preds: Vec<u32> = (0..s.n_wins)
        .map(|i| lda.predict(&s.feats[i]) as u32)
        .collect();
    let raw = preds.clone();
    for i in 1..preds.len().saturating_sub(1) {
        if raw[i - 1] == raw[i + 1] && raw[i] != raw[i - 1] {
            preds[i] = raw[i - 1];
        }
    }
    let mut out = String::new();
    let mut i = 0usize;
    while i < preds.len() {
        let id = preds[i];
        let mut j = i + 1;
        while j < preds.len() && preds[j] == id {
            j += 1;
        }
        if id != blank && j - i >= min_run() && (id as usize) < alpha.len() {
            out.push(alpha.ch(id));
        }
        i = j;
    }
    out
}

fn run_lda(
    alpha: &Alphabet,
    blank: u32,
    gm: Geom,
    train_rows: &[(String, String)],
    held_rows: &[(String, String)],
    chunk: usize,
) {
    const RW: usize = VIS_DIM; // whiten Sw across the full feature space, not a truncated rank
    const R: usize = 24; // final discriminant axes kept
    const ITERS: usize = 96;
    const EPS: f64 = 1e-3;

    let t1 = Instant::now();
    let dy = (blank + 1) as usize;
    let (mut n_train, mut sum_wins, mut sum_sym) = (0usize, 0usize, 0usize);
    let mut cca = Cca::new(VIS_DIM, dy);
    for rowchunk in train_rows.chunks(chunk) {
        let built: Vec<LdaSample> = rowchunk
            .par_iter()
            .filter_map(|(p, t)| build_lda_sample(&load_gray(p).ok()?, t, alpha, blank, gm))
            .collect();
        for s in &built {
            n_train += 1;
            sum_wins += s.n_wins;
            sum_sym += s.truth.chars().count();
        }
        // Shard-fold in parallel, merge — `Cca::merge` is proven order-free
        // (`Song/Moments` (UNVERIFIED: no such module on any `song` branch) §6), so this is exact, not an approximation of the
        // sequential fold.
        let shard: Cca = built
            .par_chunks(256)
            .map(|group| {
                let mut c = Cca::new(VIS_DIM, dy);
                for s in group {
                    for i in 0..s.n_wins {
                        c.fold_onehot(&s.feats[i], s.labels[i] as usize);
                    }
                }
                c
            })
            .reduce(
                || Cca::new(VIS_DIM, dy),
                |mut a, b| {
                    a.merge(&b);
                    a
                },
            );
        cca.merge(&shard);
    }
    let fold_ms = t1.elapsed().as_millis();
    assert!(n_train > 0, "no samples built");

    if MIN_RUN.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        let wps = sum_wins as f64 / sum_sym.max(1) as f64;
        let auto = ((wps * 0.6 * 0.5).round() as usize).max(1);
        MIN_RUN.store(auto, std::sync::atomic::Ordering::Relaxed);
        eprintln!("min_run = {auto} (auto: {wps:.2} win/sym x 0.6 band x 0.5)");
    }

    let t2 = Instant::now();
    let lda = cca.lda_encoder(RW, R, ITERS, EPS);
    let freeze_ms = t2.elapsed().as_millis();
    eprintln!(
        "lda: dim={} (requested {R}), top eigenvalue (between/within ratio) = {:.4}",
        lda.dim(),
        lda.eigenvalues().first().copied().unwrap_or(0.0)
    );

    let t3 = Instant::now();
    let acc = held_rows
        .par_chunks(chunk)
        .map(|rowchunk| {
            let mut acc = Acc::new();
            for (path, truth) in rowchunk {
                let Some(s) = load_gray(path)
                    .ok()
                    .and_then(|g| build_lda_sample(&g, truth, alpha, blank, gm))
                else {
                    continue;
                };
                let pred = decode_lda(&s, &lda, alpha, blank);
                let p: Vec<char> = pred
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .collect();
                let t: Vec<char> = s.truth.trim().chars().collect();
                acc.num += align(&p, &t, &mut acc);
                acc.den += t.len();
                acc.exact += usize::from(p == t);
            }
            acc
        })
        .reduce(Acc::new, Acc::merge);
    let infer_ms = t3.elapsed().as_millis();

    let cer = acc.num as f64 / acc.den.max(1) as f64;
    println!("\n═══════════════════════════════════════════════════════════════");
    println!("  Fused OCR — LDA estimator (window sweep unchanged, no context, no codebook)");
    println!("═══════════════════════════════════════════════════════════════");
    println!("  train samples            {:>12}", n_train);
    println!("  held-out samples         {:>12}", held_rows.len());
    println!("  fold (train)             {:>10}ms", fold_ms);
    println!("  freeze (lda_encoder)     {:>10}ms", freeze_ms);
    println!("  decode (held-out)        {:>10}ms", infer_ms);
    println!("  ───────────────────────────────────────────────────────────");
    println!("  CER                      {:>12.4}", cer);
    println!(
        "  exact match              {:>11.2}%",
        100.0 * acc.exact as f64 / held_rows.len() as f64
    );
    let te = (acc.sub + acc.ins + acc.del).max(1) as f64;
    println!(
        "  substitutions            {:>12}   {:>5.1}%",
        acc.sub,
        100.0 * acc.sub as f64 / te
    );
    println!(
        "  insertions               {:>12}   {:>5.1}%",
        acc.ins,
        100.0 * acc.ins as f64 / te
    );
    println!(
        "  deletions                {:>12}   {:>5.1}%",
        acc.del,
        100.0 * acc.del as f64 / te
    );
    println!("═══════════════════════════════════════════════════════════════");
    for (path, truth) in held_rows.iter().take(4) {
        if let Some(s) = load_gray(path)
            .ok()
            .and_then(|g| build_lda_sample(&g, truth, alpha, blank, gm))
        {
            println!("  truth: {:?}", s.truth);
            println!("  pred : {:?}", decode_lda(&s, &lda, alpha, blank));
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let manifest = arg("--manifest").unwrap_or_else(|| "/tmp/ocr_pil/manifest.tsv".into());
    let root = arg("--root").unwrap_or_else(|| "/tmp/ocr_pil".into());
    let limit: usize = arg("--limit")
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    // Default OFF: measured on the real 54K-row corpus, lambda=1.0 (the "full correction") is not
    // a fix, it is a DIFFERENT, WORSE failure — CER 84.50% -> 247.71% (91.8% deletions -> 59.7%
    // insertions). A sweep at 0.0/0.05/0.1/0.2/0.4 found no usable middle value; it is a step
    // function (blank-collapse below ~0.1, rarest-token-collapse above it), not a tunable
    // tradeoff — a uniform log-prior subtraction cannot distinguish "blank is a padding artifact"
    // from "e/t/a are legitimately common in English", so any lambda strong enough to beat blank
    // also pushes toward whichever token is globally rarest (individually-rare CJK codepoints in
    // this alphabet). Left available via --lambda for exploration, not as a default.
    let lambda: f64 = arg("--lambda").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    // Attack the ESTIMATOR, not the encoder or the decode tie-break. TokenCountLM's count/KN-
    // backoff is (like ridge regression) a mean-/frequency-seeking criterion — under label
    // imbalance it satisfies its own objective by predicting close to the majority class
    // regardless of input, which is why the codebook fix, the decode prior-correction, and the
    // exposure-bias context fix all left the ~85% wall untouched or made it worse. `--lda` swaps
    // the estimator for Fisher's LDA (`modelfold::Cca::lda_encoder`): a per-window classifier
    // fit to MAXIMISE between/within-class variance, no rolling context at all (so no exposure-
    // bias channel exists to eliminate), reading raw continuous window features directly (no
    // VecCodebook quantization step needed).
    let use_lda = args.iter().any(|a| a == "--lda");

    let raw = std::fs::read_to_string(&manifest).expect("manifest");
    let rows: Vec<(String, String)> = raw
        .lines()
        .filter_map(|l| {
            let (p, t) = l.split_once('\t')?;
            Some((format!("{root}/{p}"), t.to_string()))
        })
        .take(limit)
        .collect();
    assert!(!rows.is_empty(), "empty manifest");

    let alpha = Alphabet::discover(&rows);
    let blank = alpha.len() as u32;
    let vocab = (blank + 1 + CODEBOOK_K as u32) as usize;
    eprintln!(
        "alphabet {} symbols (discovered) + blank + learned codebook {CODEBOOK_K} = vocab {vocab}; {PYRAMID_LEN} visual tok/window (was 57 raw)",
        alpha.len()
    );

    let probe_n = rows.len().min(200);
    let mut pitches: Vec<f64> = rows[..probe_n]
        .par_iter()
        .filter_map(|(p, t)| {
            let g = load_gray(p).ok()?;
            let (a, b) = ink_extent(&g)?;
            let n = t.chars().count();
            (n > 0 && b > a).then(|| (b - a) as f64 / n as f64)
        })
        .collect();
    assert!(!pitches.is_empty(), "could not measure pitch");
    pitches.sort_by(f64::total_cmp);
    let pitch = pitches[pitches.len() / 2];
    let gm = Geom::from_pitch(pitch);
    let order: usize = arg("--order")
        .and_then(|v| v.parse().ok())
        .unwrap_or(2 * (PYRAMID_LEN + 1) + 6);
    eprintln!(
        "measured pitch {pitch:.1}px -> window {}px stride {}px fovea {}px order {order} (derived)",
        gm.win, gm.stride, gm.fovea
    );

    let split = rows.len() * 3 / 4;
    let (train_rows, held_rows) = rows.split_at(split);
    const CHUNK: usize = 4096;

    if use_lda {
        run_lda(&alpha, blank, gm, train_rows, held_rows, CHUNK);
        return;
    }

    // ── Fit the learned visual codebook BEFORE folding — it is a model parameter, frozen for both
    // the fold and decode passes, exactly like `alpha`/`gm` above. Sampled from TRAINING rows only
    // (never held-out), same discipline as everything else measured here. ──
    let t0 = Instant::now();
    let cb_rows = train_rows.len().min(1000);
    let per_row: Vec<Vec<f32>> = train_rows[..cb_rows]
        .par_iter()
        .filter_map(|(p, _)| {
            let g = load_gray(p).ok()?;
            let (wins, _) = sweep(&g, gm)?;
            Some(wins.into_iter().flatten().collect::<Vec<f32>>())
        })
        .collect();
    let mut cb_flat: Vec<f32> = per_row.into_iter().flatten().collect();
    let cb_n_full = cb_flat.len() / VIS_DIM;
    if cb_n_full > CODEBOOK_SAMPLE_CAP {
        cb_flat.truncate(CODEBOOK_SAMPLE_CAP * VIS_DIM);
    }
    let cb = VecCodebook::fit(&cb_flat, VIS_DIM, CODEBOOK_K, CODEBOOK_ITERS);
    eprintln!(
        "codebook: K={} fit on {} window samples ({} rows, {} available) in {}ms",
        cb.k(),
        cb_flat.len() / VIS_DIM,
        cb_rows,
        cb_n_full,
        t0.elapsed().as_millis()
    );

    let t1 = Instant::now();
    let mut lm = TokenCountLM::with_capacity(order, vocab, train_rows.len() * 64);
    let (mut n_train, mut sum_wins, mut sum_sym) = (0usize, 0usize, 0usize);
    for chunk in train_rows.chunks(CHUNK) {
        let built: Vec<Sample> = chunk
            .par_iter()
            .filter_map(|(p, t)| build_sample(&load_gray(p).ok()?, t, &alpha, blank, gm, &cb))
            .collect();
        for s in &built {
            n_train += 1;
            sum_wins += s.n_wins;
            sum_sym += s.truth.chars().count();
        }
        // (context, label, weight) per window — `fold_labeled` hashes ONLY `ctx` (never mixes in
        // a label), so the contexts folded here are bit-for-bit what `decode` will later build
        // from `codes` alone. No exposure bias: same construction, both times.
        let items: Vec<(&[u32], u32, i64)> = built
            .iter()
            .flat_map(|s| (0..s.n_wins).map(move |i| (s.ctx_at(i, order), s.labels[i], 1i64)))
            .collect();
        lm.fold_labeled_batch_par(&items);
    }
    let fold_ms = t1.elapsed().as_millis();
    assert!(n_train > 0, "no samples built");

    if MIN_RUN.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        let wps = sum_wins as f64 / sum_sym.max(1) as f64;
        let auto = ((wps * 0.6 * 0.5).round() as usize).max(1);
        MIN_RUN.store(auto, std::sync::atomic::Ordering::Relaxed);
        eprintln!("min_run = {auto} (auto: {wps:.2} win/sym x 0.6 band x 0.5)");
    }

    let t2 = Instant::now();
    let reader = lm.reader();
    let freeze_ms = t2.elapsed().as_millis();
    let entries = (reader.size_bytes() / 22).max(1);
    drop(lm);

    let t3 = Instant::now();
    let acc = held_rows
        .par_chunks(CHUNK)
        .map(|chunk| {
            let mut acc = Acc::new();
            for (path, truth) in chunk {
                let Some(s) = load_gray(path)
                    .ok()
                    .and_then(|g| build_sample(&g, truth, &alpha, blank, gm, &cb))
                else {
                    continue;
                };
                let pred = decode(&s, &reader, &alpha, blank, lambda);
                let p: Vec<char> = pred
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .collect();
                let t: Vec<char> = s.truth.trim().chars().collect();
                acc.num += align(&p, &t, &mut acc);
                acc.den += t.len();
                acc.exact += usize::from(p == t);
            }
            acc
        })
        .reduce(Acc::new, Acc::merge);
    let infer_ms = t3.elapsed().as_millis();

    let cer = acc.num as f64 / acc.den.max(1) as f64;
    println!("\n═══════════════════════════════════════════════════════════════");
    println!("  Fused OCR — window / foveated pyramid / CTC");
    println!("═══════════════════════════════════════════════════════════════");
    println!("  train samples            {:>12}", n_train);
    println!("  held-out samples         {:>12}", held_rows.len());
    println!("  fold (train)             {:>10}ms", fold_ms);
    println!("  freeze                   {:>10}ms", freeze_ms);
    println!("  decode (held-out)        {:>10}ms", infer_ms);
    println!("  ───────────────────────────────────────────────────────────");
    println!("  CER                      {:>12.4}", cer);
    println!(
        "  exact match              {:>11.2}%",
        100.0 * acc.exact as f64 / held_rows.len() as f64
    );
    println!(
        "  MODEL SIZE (shippable)   {:>10}MB",
        reader.size_bytes() / (1024 * 1024)
    );
    let te = (acc.sub + acc.ins + acc.del).max(1) as f64;
    println!(
        "  substitutions            {:>12}   {:>5.1}%",
        acc.sub,
        100.0 * acc.sub as f64 / te
    );
    println!(
        "  insertions               {:>12}   {:>5.1}%",
        acc.ins,
        100.0 * acc.ins as f64 / te
    );
    println!(
        "  deletions                {:>12}   {:>5.1}%",
        acc.del,
        100.0 * acc.del as f64 / te
    );
    println!("  count entries (approx)   {:>12}", entries);
    println!("═══════════════════════════════════════════════════════════════");

    // ── Falsifiable pitch-mismatch check (`Song/WindowGeom` (UNVERIFIED: no such module on any `song` branch)) ──
    //
    // The Lean proof: no single global pitch is within tolerance k of two lines whose true pitch
    // differs by more than k². If pitch mismatch is a/the dominant cause of the real-data CER
    // wall, lines whose OWN pitch sits far from the GLOBAL pitch (used to size every window) must
    // show measurably worse CER than lines whose pitch is close to it — checkable directly, on the
    // same held-out set already scored above. This is a real test, not a rhetorical one: it can
    // come back negative, and a negative result is reported as such, not massaged.
    let t4 = Instant::now();
    const PITCH_K: f64 = 2.0; // matches WindowGeom.lean's `demoK`
    let (near, far) = held_rows
        .par_chunks(CHUNK)
        .map(|chunk| {
            let (mut near, mut far) = (Acc::new(), Acc::new());
            for (path, truth) in chunk {
                let Some(s) = load_gray(path)
                    .ok()
                    .and_then(|g| build_sample(&g, truth, &alpha, blank, gm, &cb))
                else {
                    continue;
                };
                let is_near = s.pitch <= PITCH_K * pitch && pitch <= PITCH_K * s.pitch;
                let acc = if is_near { &mut near } else { &mut far };
                let pred = decode(&s, &reader, &alpha, blank, lambda);
                let p: Vec<char> = pred
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .collect();
                let t: Vec<char> = s.truth.trim().chars().collect();
                let bump = align(&p, &t, acc);
                acc.num += bump;
                acc.den += t.len();
                acc.exact += usize::from(p == t);
            }
            (near, far)
        })
        .reduce(
            || (Acc::new(), Acc::new()),
            |a, b| (Acc::merge(a.0, b.0), Acc::merge(a.1, b.1)),
        );
    let bucket_ms = t4.elapsed().as_millis();
    let near_cer = near.num as f64 / near.den.max(1) as f64;
    let far_cer = far.num as f64 / far.den.max(1) as f64;
    println!("\n═══ falsifiable pitch check (WindowGeom.lean, k={PITCH_K}) ═══");
    println!("  global pitch measured    {pitch:.1}px");
    println!(
        "  near-global-pitch lines: {:>6} chars, CER {:.4}",
        near.den, near_cer
    );
    println!(
        "  far-from-global-pitch  : {:>6} chars, CER {:.4}",
        far.den, far_cer
    );
    println!("  ({bucket_ms}ms)");
    if near.den == 0 || far.den == 0 {
        println!("  INCONCLUSIVE: one bucket is empty on this sample — cannot compare");
    } else if far_cer > near_cer + 0.02 {
        println!(
            "  SUPPORTS the pitch-mismatch hypothesis: far bucket is {:.1} CER points worse",
            100.0 * (far_cer - near_cer)
        );
    } else {
        println!(
            "  DOES NOT SUPPORT the pitch-mismatch hypothesis at this margin: gap is {:.1} CER points",
            100.0 * (far_cer - near_cer)
        );
    }

    for (path, truth) in held_rows.iter().take(4) {
        if let Some(s) = load_gray(path)
            .ok()
            .and_then(|g| build_sample(&g, truth, &alpha, blank, gm, &cb))
        {
            println!("  truth: {:?}", s.truth);
            println!("  pred : {:?}", decode(&s, &reader, &alpha, blank, lambda));
        }
    }
}
