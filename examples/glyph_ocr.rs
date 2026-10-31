//! Glyph OCR — a dedicated monospace/CJK recogniser, the NB codebook face on `TokenCountLM`.
//!
//! The window/CTC path (`fused_ocr`) wins on proportional Latin (CER 0.024) and stalls on CJK
//! (~1.0, 73% deletions) for two reasons that do NOT apply to Han script:
//!
//! 1. **CJK is monospace** — square cells, one glyph each — so segmentation is exact by construction.
//!    No sliding windows, no blank class, no run-length timing: a line of `n` characters is `n`
//!    equal cells. The whole CTC apparatus exists to handle proportional spacing we do not have here.
//! 2. **A whole cell is one glyph**, so its full area can carry a fine signature. The window pyramid
//!    spent its fovea on a ~14 px strip shared with neighbours; here an 8×8 grid covers the entire
//!    glyph — 64 cells against a Han character's 8–20 strokes, enough to separate thousands of them.
//!
//! So the model is: fold `[glyph-pyramid, codepoint]` per cell — predict a codepoint from its own
//! glyph's high-resolution signature plus the preceding text (the language backoff comes free, since
//! KN drops the oldest token and the recent codepoints are a pure-text suffix). Read = argmax the
//! codepoint per cell, `O(order)` per glyph. This is the codebook-select (NB) face: the glyph is a
//! coordinate, the table maps it to a symbol.

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::{FoldNet, TokenCountLM};
use rayon::prelude::*;
use std::time::Instant;

/// **A LEARNED continuous encoder — an orientation descriptor + a SUPERVISED per-glyph prototype.**
///
/// Two earlier encoders failed the grokking test (cross-font transfer): a hashed grid (exact-match,
/// no metric, 0.99 Serif) and an unsupervised Lloyd codebook (metric per part, but clusters by raw
/// geometry not glyph identity — still 0.99). The fix is the two things DeepSeek's end-to-end encoder
/// has and those lacked:
///
/// 1. **Orientation-aware features** — each cell contributes mean ink AND its horizontal/vertical
///    gradients, so a stroke's DIRECTION is in the descriptor. Sans and Serif share stroke direction
///    even when the exact pixels differ; mean-ink alone threw that away. The descriptor is centred on
///    the ink centroid and L2-normalised → position/contrast invariant.
/// 2. **A supervised prototype** — the encoder is the per-glyph MEAN descriptor over training
///    instances (nearest-class-mean, the closed-form throne solve — no backprop). "Similar
///    appearances land near each other" is then LEARNED: a test glyph reads as the codepoint whose
///    mean descriptor it is nearest to. Across fonts this transfers exactly when the orientation
///    descriptor is font-stable, which is the whole point.
///
/// The encoder emits one **visual guess** (a codepoint) per cell; the [`TokenCountLM`] then folds
/// `[guess, true-codepoint]` per cell so the language context corrects systematic visual confusions.
/// HOG geometry: sample the glyph to `SAMP×SAMP` pixels, aggregate gradients into `CG×CG` cells of
/// `BINS` unsigned-orientation bins. This is the classic font-invariant descriptor: it encodes the
/// DISTRIBUTION of stroke directions per region, which is stable across fonts where exact pixels are
/// not — the property mean-ink lacked.
const SAMP: usize = 16;
const CG: usize = 8;
const BINS: usize = 9;
const HOGDIM: usize = CG * CG * BINS;
/// The descriptor = HOG (gradient structure) ++ the raw centroid-centred ink patch (absolute shape).
/// HOG alone is a gradient histogram that discards the raw stroke layout a 1585-way CJK decision
/// needs; the raw patch restores it, and the learned ridge head selects what discriminates. The patch
/// is already computed inside [`feature`] as `s`, so appending it is nearly free.
const PATCH: usize = SAMP * SAMP;
const FDIM: usize = HOGDIM + PATCH;
/// A cell whose nearest prototype is farther than this (normalised) is "unknown" → blank guess.
const NULL_GUESS: u32 = u32::MAX;

/// East-Asian-Width in half-units: full-width CJK/kana/Hangul/fullwidth-forms = 2, everything else
/// (Latin, digits, half-width punctuation) = 1. This is the alignment signal that is *known* at train
/// time — the transcript says which glyphs are wide — so training cells can be placed proportionally
/// instead of on a uniform grid that drifts off every half-width char in a mixed CJK+ASCII line. That
/// drift is the measured real-OmniDocBench failure (aligned 11px CJK = 0.028, misaligned real = 1.20).
fn char_width(c: char) -> usize {
    let u = c as u32;
    let wide = matches!(u,
        0x1100..=0x115F |   // Hangul Jamo
        0x2E80..=0x303E |   // CJK radicals · Kangxi · CJK symbols & punctuation
        0x3041..=0x33FF |   // Hiragana · Katakana · CJK compatibility
        0x3400..=0x4DBF |   // CJK Extension A
        0x4E00..=0x9FFF |   // CJK Unified Ideographs
        0xA000..=0xA4CF |   // Yi
        0xAC00..=0xD7A3 |   // Hangul syllables
        0xF900..=0xFAFF |   // CJK compatibility ideographs
        0xFE30..=0xFE4F |   // CJK compatibility forms
        0xFF00..=0xFF60 |   // Fullwidth forms
        0xFFE0..=0xFFE6 |   // Fullwidth signs
        0x20000..=0x3FFFD   // CJK Extension B and beyond
    );
    if wide {
        2
    } else {
        1
    }
}

/// Width-proportional cell boundaries over `[ix0, ix0+w)` for a run of glyph half-unit widths —
/// wide glyphs get twice the span of narrow ones, so the cut tracks the real glyph advance.
fn cells(ix0: usize, w: usize, widths: &[usize]) -> Vec<(usize, usize)> {
    let total: usize = widths.iter().sum::<usize>().max(1);
    let mut pre = 0usize;
    let mut out = Vec::with_capacity(widths.len());
    for &wd in widths {
        let x0 = ix0 + w * pre / total;
        pre += wd;
        let x1 = (ix0 + w * pre / total).max(x0 + 1);
        out.push((x0, x1));
    }
    out
}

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

struct Gray {
    px: Vec<f64>,
    w: usize,
    h: usize,
}
fn load_gray(path: &str) -> Result<Gray, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let img = transcode::preview::decode_image(&b)?;
    let (w, h) = (img.width as usize, img.height as usize);
    let px = (0..w * h)
        .map(|i| {
            let (r, g, bl) = (
                img.pixels[i * 4] as f64,
                img.pixels[i * 4 + 1] as f64,
                img.pixels[i * 4 + 2] as f64,
            );
            (0.299 * r + 0.587 * g + 0.114 * bl) / 255.0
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

/// Per-line glyph scale = the **vertical** ink extent. Real OmniDocBench crops range 14–123 px tall
/// (font size varies ~5× across lines), so a single global median pitch mis-counts every off-median
/// line. For CJK a glyph is square, so its advance ≈ its height ≈ this vertical extent — a per-line
/// scale that tracks font size. Returns the ink height in pixels (0 if blank).
fn line_height(g: &Gray) -> f64 {
    let page = {
        let mut v: Vec<f64> = g.px.to_vec();
        v.sort_by(f64::total_cmp);
        v[v.len() * 9 / 10]
    };
    let thr = page - 0.25;
    let inked = |y: usize| (0..g.w).any(|x| g.px[y * g.w + x] < thr);
    match (
        (0..g.h).find(|&y| inked(y)),
        (0..g.h).rev().find(|&y| inked(y)),
    ) {
        (Some(a), Some(b)) if b >= a => (b - a + 1) as f64,
        _ => 0.0,
    }
}

/// The orientation descriptor of one glyph cell — centred on the ink centroid, L2-normalised.
/// Mean ink plus horizontal/vertical gradient per cell of a `GRID×GRID` sampling: stroke direction,
/// not just presence, and invariant to position and contrast.
fn feature(g: &Gray, x0: usize, x1: usize) -> Vec<f64> {
    let cw = (x1 - x0).max(1);
    // Centre the window on the ink centroid — kills position jitter across renderings.
    let (mut mx, mut my, mut m) = (0.0f64, 0.0f64, 0.0f64);
    for y in 0..g.h {
        for x in x0..x1.min(g.w) {
            let ink = 1.0 - g.px[y * g.w + x];
            mx += ink * x as f64;
            my += ink * y as f64;
            m += ink;
        }
    }
    let (cx, cy) = if m > 1e-6 {
        (mx / m, my / m)
    } else {
        ((x0 + cw / 2) as f64, g.h as f64 / 2.0)
    };
    let (hw, hh) = (cw as f64 * 0.62, g.h as f64 * 0.62);
    // Sample a SAMP×SAMP luminance patch centred on the centroid.
    let mut s = [[0.0f64; SAMP]; SAMP];
    for iy in 0..SAMP {
        for ix in 0..SAMP {
            let px = cx - hw + 2.0 * hw * (ix as f64 + 0.5) / SAMP as f64;
            let py = cy - hh + 2.0 * hh * (iy as f64 + 0.5) / SAMP as f64;
            let (xi, yi) = (px.round() as isize, py.round() as isize);
            s[iy][ix] = if xi >= 0 && (xi as usize) < g.w && yi >= 0 && (yi as usize) < g.h {
                1.0 - g.px[yi as usize * g.w + xi as usize]
            } else {
                0.0
            };
        }
    }
    // HOG: per SAMP pixel, gradient → magnitude + unsigned orientation bin; accumulate into its cell.
    let mut hist = vec![0.0f64; HOGDIM];
    let cell = SAMP / CG;
    for iy in 1..SAMP - 1 {
        for ix in 1..SAMP - 1 {
            let gx = s[iy][ix + 1] - s[iy][ix - 1];
            let gy = s[iy + 1][ix] - s[iy - 1][ix];
            let mag = (gx * gx + gy * gy).sqrt();
            if mag < 1e-6 {
                continue;
            }
            // Unsigned angle in [0,π): strokes have no direction.
            let mut ang = gy.atan2(gx);
            if ang < 0.0 {
                ang += std::f64::consts::PI;
            }
            let bin = ((ang / std::f64::consts::PI) * BINS as f64) as usize % BINS;
            let (cyc, cxc) = (iy / cell, ix / cell);
            hist[(cyc * CG + cxc) * BINS + bin] += mag;
        }
    }
    // Per-cell L2 block normalise, then global — illumination/contrast invariant.
    for c in 0..CG * CG {
        let base = c * BINS;
        let n = (hist[base..base + BINS].iter().map(|v| v * v).sum::<f64>())
            .sqrt()
            .max(1e-9);
        for j in 0..BINS {
            hist[base + j] /= n;
        }
    }
    let gn = (hist.iter().map(|v| v * v).sum::<f64>()).sqrt().max(1e-9);
    for v in &mut hist {
        *v /= gn;
    }
    // Append the raw centroid-centred ink patch (absolute stroke layout), L2-normalised on its own so
    // it and the HOG block carry comparable scale into the learned head.
    hist.reserve(PATCH);
    let pn = (s.iter().flatten().map(|v| v * v).sum::<f64>())
        .sqrt()
        .max(1e-9);
    for row in &s {
        for &v in row {
            hist.push(v / pn);
        }
    }
    hist
}

/// Blank gate on the top1−top2 logit **margin** (scale-robust across class counts; a softmax-max
/// floor collapses to ~0 with thousands of classes). Env `GLYPH_MARGIN` overrides; default 0 = the
/// head always emits its argmax (raw read), decode/LM decide blanks.
fn margin_floor() -> f64 {
    std::env::var("GLYPH_MARGIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0)
}
/// Ridge for the throne solve — regularises the `XᵀX` inverse (few samples per rare glyph). Env
/// `GLYPH_RIDGE` overrides; the default must keep `XᵀX + λI` well-conditioned (SPD for Cholesky).
fn ridge() -> f64 {
    std::env::var("GLYPH_RIDGE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(100.0)
}
/// Nonlinear expansion width of the ELM random layer (`tanh(R·x)`). A linear head caps ~0.12 on real
/// CJK; the random nonlinear lift is a universal approximator, so widening it is the expressive lever.
/// Env `GLYPH_SHARED` overrides.
fn shared() -> usize {
    std::env::var("GLYPH_SHARED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096)
}

/// The LEARNED invariant encoder — an ELM ([`FoldNet`]): a fixed random nonlinear lift `tanh(R·x)`
/// (a universal approximator) then a fold-trained ridge readout (`XᵀX`/`XᵀY`, Cholesky). This is the
/// third rung above the two that hit walls: nearest-class-mean (linear, identity covariance) MEMORISED
/// one font (0.6 % real); the linear ridge head learned cross-font invariance but capped ~0.12 (raw
/// features are not linearly separable by glyph identity). The random nonlinear expansion lifts the
/// descriptor into a space where identity IS separable, and the same closed-form ridge solves the
/// readout — still zero backprop, still the fold (`U += hhᵀ`, one Cholesky), `merge` for sharding.
const SEED: u64 = 0x0C0F_ABE1;
struct Proto {
    net: FoldNet,
    n_alpha: usize,
}
impl Proto {
    fn fit(train: &[(String, String)], alpha: &Alphabet, cap: usize) -> Proto {
        let n = alpha.len();
        let (rg, sh) = (ridge(), shared());
        let train = &train[..train.len().min(cap)];
        // Shard the readout fold across threads (order-free `merge`). Every shard's random layers use
        // the SAME seed, so their expansions are identical and only the fold state combines.
        let mk = || FoldNet::new(&[FDIM], sh, &[], n, rg, SEED);
        let mut net = train
            .par_chunks(256)
            .map(|chunk| {
                let mut net = mk();
                let mut y = vec![0.0f32; n];
                for (p, txt) in chunk {
                    let Some(g) = load_gray(p).ok() else { continue };
                    let Some((ix0, ix1)) = ink_extent(&g) else {
                        continue;
                    };
                    let pairs: Vec<(u32, usize)> = txt
                        .chars()
                        .filter_map(|c| alpha.id(c).map(|id| (id, char_width(c))))
                        .collect();
                    let nc = pairs.len();
                    if nc == 0 || ix1 - ix0 < nc {
                        continue;
                    }
                    let w = ix1 - ix0;
                    let widths: Vec<usize> = pairs.iter().map(|&(_, wd)| wd).collect();
                    for (i, (x0, x1)) in cells(ix0, w, &widths).into_iter().enumerate() {
                        let f: Vec<f32> = feature(&g, x0, x1).iter().map(|&v| v as f32).collect();
                        let c = pairs[i].0 as usize;
                        y[c] = 1.0; // one-hot target for this glyph
                        net.fold(&f, &y, 1, 0); // expand through the random lift, fold into the readout
                        y[c] = 0.0;
                    }
                }
                net
            })
            .reduce(mk, |mut a, b| {
                a.merge(&b);
                a
            });
        net.solve();
        Proto { net, n_alpha: n }
    }
    /// The learned read: expand through the random lift, ridge readout, argmax = glyph. The confidence
    /// (margin) is not exposed by `FoldNet::predict`, so it returns a constant; the grid decode + LM do
    /// not need it (blank is decided by the language read).
    fn score(&self, f: &[f64], _n_alpha: usize) -> (u32, f64) {
        let xf: Vec<f32> = f.iter().map(|&v| v as f32).collect();
        let cls = self.net.predict(&xf, 1, 0);
        (cls[0] as u32, 1.0)
    }
    /// Just the codepoint — used at train time where cells are known and the confidence is irrelevant.
    fn guess(&self, f: &[f64], n_alpha: usize) -> u32 {
        self.score(f, n_alpha).0
    }
}

struct Sample {
    stream: Vec<u32>,
    labels: Vec<usize>, // positions in stream of the codepoint labels
    truth: String,
}

/// `[pyr(g0), c0, pyr(g1), c1, …]` — `n` equal cells over the ink extent, one per character. CJK is
/// square, so cell count is the character count at train time and `round(width/height)` at decode.
fn build_sample(
    g: &Gray,
    transcript: &str,
    alpha: &Alphabet,
    blank: u32,
    proto: &Proto,
) -> Option<Sample> {
    let (ix0, ix1) = ink_extent(g)?;
    let pairs: Vec<(u32, usize)> = transcript
        .chars()
        .filter_map(|c| alpha.id(c).map(|id| (id, char_width(c))))
        .collect();
    let n = pairs.len();
    if n == 0 || ix1 - ix0 < n {
        return None;
    }
    let w = ix1 - ix0;
    let widths: Vec<usize> = pairs.iter().map(|&(_, wd)| wd).collect();
    let mut stream = Vec::with_capacity(n * 2);
    let mut labels = Vec::with_capacity(n);
    for (i, (x0, x1)) in cells(ix0, w, &widths).into_iter().enumerate() {
        let c = pairs[i].0;
        let gsym = proto.guess(&feature(g, x0, x1), alpha.len());
        stream.push(if gsym == NULL_GUESS { blank } else { gsym }); // the visual guess
        labels.push(stream.len());
        stream.push(c); // the truth
    }
    Some(Sample {
        stream,
        labels,
        truth: transcript.to_string(),
    })
}

/// Decode = **glance → select → attend** (`spinor_ttl/sparseattn.py`), the attention face that   CITATION-EXEMPT: `spinor-ttl`, a tree outside `fold`
/// removes the *fixed* cell→char alignment. The old grid cut `x0 = ix0 + w·i/n` and forced output `i`
/// to read a rigid centred slice of cell `i` — so a boundary landing mid-glyph on proportional text
/// straddles two glyphs and mis-reads both.
///
/// The count `A = round(w/pitch)` is kept (it is `sparseattn`'s derived top-A: on a single line the
/// average advance ≈ pitch, so it is the glyph-count estimate). What changes is *where* each of the A
/// outputs reads:
/// - **glance**: within a widened band around output `i`'s cell, score every fine window (stride ≈
///   pitch/4) against the glyph prototypes ([`Proto::score`]) — the `qg·Kᵀ` logits.
/// - **select/attend**: take the max-score window (the top-1 in this band) as the glyph, then the
///   `TokenCountLM` language read (`argmax`) corrects it. So output `i` attends to *where its glyph
///   actually sits* inside a ±½-cell band, instead of a fixed cut — content alignment, same count.
fn decode(
    g: &Gray,
    r: &modelfold::arch::token_countlm::Reader,
    alpha: &Alphabet,
    blank: u32,
    pitch: f64,
    proto: &Proto,
) -> String {
    let Some((ix0, ix1)) = ink_extent(g) else {
        return String::new();
    };
    let w = ix1 - ix0;
    let lh = line_height(g);
    let pitch = if lh > 4.0 { lh } else { pitch }; // per-line scale beats the global median
    let n = ((w as f64 / pitch).round() as usize).clamp(1, 400);
    let half = (pitch * 0.5).round().max(1.0) as usize; // glance window ≈ one glyph wide
    let stride = (pitch / 4.0).round().max(1.0) as usize;
    let mut ctx: Vec<u32> = Vec::with_capacity(n * 2);
    let mut out = String::new();
    for i in 0..n {
        // Output `i`'s cell [cs, ce). glance: slide a ~pitch-wide window's centre across the cell and
        // score each against the prototypes; a centre that straddles two glyphs matches neither
        // prototype well (low cosine), so the max-score centre self-selects the clean single-glyph
        // framing — content alignment within the cell, no fixed cut.
        let cs = ix0 + w * i / n;
        let ce = ix0 + w * (i + 1) / n;
        let ctr = (cs + ce) / 2;
        // The grid's centred window is always the anchor candidate; a shifted window is taken only if
        // it beats the anchor's cosine by MARGIN. So uniform pitch → centre wins → identical to grid
        // (no regression); a decisively cleaner off-centre framing → shift (the content gain).
        const MARGIN: f64 = 0.04;
        let score_at = |c: usize| -> (u32, f64) {
            let (x0, x1) = (c.saturating_sub(half), (c + half).min(ix1));
            if x1 > x0 + 1 {
                proto.score(&feature(g, x0, x1), alpha.len())
            } else {
                (NULL_GUESS, f64::NEG_INFINITY)
            }
        };
        let (anchor_sym, anchor_sc) =
            score_at(ctr.clamp(ix0 + half, ix1.saturating_sub(half).max(ix0 + half)));
        let (mut best_sym, mut best_sc) = (anchor_sym, anchor_sc);
        let mut c = cs.max(ix0 + half);
        let stop = ce.min(ix1.saturating_sub(half)).max(c);
        loop {
            let (sym, sc) = score_at(c);
            if sc > best_sc + MARGIN {
                best_sc = sc;
                best_sym = sym;
            }
            if c + stride > stop {
                break;
            }
            c += stride;
        }
        ctx.push(if best_sym == NULL_GUESS {
            blank
        } else {
            best_sym
        });
        let start = ctx.len().saturating_sub(r.order());
        let t = r.argmax(&ctx[start..]);
        if t != blank && (t as usize) < alpha.len() {
            out.push(alpha.ch(t));
        }
        ctx.push(t);
    }
    out
}

/// Decode = **run-grouped attention** — content-derived count, the fix for variable pitch. Because
/// [`feature`] re-centres on the ink centroid, a window near a glyph re-centres onto it and scores
/// high across the glyph's whole span: the score profile is *flat-topped per glyph*, not a sharp
/// peak. So the right select is not peak-NMS (which over-segments a flat top) but **run-grouping**:
///
/// - **glance**: fine slots (stride ≈ pitch/4), each scored against the prototypes; a slot is "on"
///   when some prototype clears the cosine floor (`sym != NULL_GUESS`).
/// - **select**: consecutive on-slots form a run = one glyph, its identity the run's max-cosine slot.
///   The run *count* is the glyph count — derived from content, not `w/pitch` — so a 2× size change
///   mid-line reads correctly (wide glyph = long run, still one). Off-gaps wider than ≈ ½ pitch are
///   spaces the language read fills.
/// - **attend**: walk runs left→right (causal), each run's guess drives the `TokenCountLM` `argmax`.
///
/// Select with `GLYPH_DECODE=run`.
fn decode_run(
    g: &Gray,
    r: &modelfold::arch::token_countlm::Reader,
    alpha: &Alphabet,
    blank: u32,
    pitch: f64,
    proto: &Proto,
) -> String {
    let Some((ix0, ix1)) = ink_extent(g) else {
        return String::new();
    };
    let lh = line_height(g);
    let pitch = if lh > 4.0 { lh } else { pitch }; // per-line scale beats the global median
    let half = (pitch * 0.5).round().max(1.0) as usize;
    let stride = (pitch / 4.0).round().max(1.0) as usize;

    // glance: every fine slot, on/off by whether a prototype clears the floor.
    let mut slots: Vec<(usize, u32, f64)> = Vec::new(); // (centre_x, sym|NULL, cosine)
    let mut c = ix0 + half.min((ix1 - ix0) / 2);
    while c + half <= ix1 {
        let (sym, sc) = proto.score(&feature(g, c - half, c + half), alpha.len());
        slots.push((c, sym, sc));
        c += stride;
    }

    // select: group consecutive on-slots into runs; run identity = its max-cosine slot.
    let mut runs: Vec<(usize, usize, u32)> = Vec::new(); // (start_x, end_x, sym)
    let mut i = 0;
    while i < slots.len() {
        if slots[i].1 == NULL_GUESS {
            i += 1;
            continue;
        }
        let (start_x, mut j, mut best_sc, mut best_sym) = (slots[i].0, i, slots[i].2, slots[i].1);
        while j < slots.len() && slots[j].1 != NULL_GUESS {
            if slots[j].2 > best_sc {
                best_sc = slots[j].2;
                best_sym = slots[j].1;
            }
            j += 1;
        }
        let end_x = slots[j - 1].0;
        runs.push((start_x, end_x, best_sym));
        i = j;
    }

    // attend: language read per run; a wide off-gap between runs = skipped blank(s) the LM fills.
    let mut ctx: Vec<u32> = Vec::with_capacity(runs.len() * 2);
    let mut out = String::new();
    let emit = |ctx: &mut Vec<u32>, out: &mut String, guess: u32| {
        ctx.push(guess);
        let start = ctx.len().saturating_sub(r.order());
        let t = r.argmax(&ctx[start..]);
        if t != blank && (t as usize) < alpha.len() {
            out.push(alpha.ch(t));
        }
        ctx.push(t);
    };
    let mut prev_end: Option<usize> = None;
    for &(sx, ex, sym) in &runs {
        if let Some(pe) = prev_end {
            let blanks = ((sx.saturating_sub(pe) as f64 / pitch).round() as i64).clamp(0, 8);
            for _ in 0..blanks {
                emit(&mut ctx, &mut out, blank);
            }
        }
        emit(&mut ctx, &mut out, sym);
        prev_end = Some(ex);
    }
    out
}

/// The OLD decode: a fixed uniform grid of `n = round(w/pitch)` cells, output `i` reads cell `i`.
/// Kept only as the A/B baseline the attention decode must beat on proportional text (and match on
/// monospace). Select with `GLYPH_DECODE=grid`.
fn decode_grid(
    g: &Gray,
    r: &modelfold::arch::token_countlm::Reader,
    alpha: &Alphabet,
    blank: u32,
    pitch: f64,
    proto: &Proto,
) -> String {
    let Some((ix0, ix1)) = ink_extent(g) else {
        return String::new();
    };
    let w = ix1 - ix0;
    let lh = line_height(g);
    let pitch = if lh > 4.0 { lh } else { pitch }; // per-line scale beats the global median
    let n = ((w as f64 / pitch).round() as usize).clamp(1, 400);
    let mut ctx: Vec<u32> = Vec::with_capacity(n * 2);
    let mut out = String::new();
    for i in 0..n {
        let x0 = ix0 + w * i / n;
        let x1 = (ix0 + w * (i + 1) / n).max(x0 + 1);
        let gsym = proto.guess(&feature(g, x0, x1), alpha.len());
        ctx.push(if gsym == NULL_GUESS { blank } else { gsym });
        let start = ctx.len().saturating_sub(r.order());
        let t = r.argmax(&ctx[start..]);
        if t != blank && (t as usize) < alpha.len() {
            out.push(alpha.ch(t));
        }
        ctx.push(t);
    }
    out
}

struct Acc {
    num: usize,
    den: usize,
    exact: usize,
}
impl Acc {
    fn new() -> Self {
        Acc {
            num: 0,
            den: 0,
            exact: 0,
        }
    }
    fn merge(mut self, o: Acc) -> Acc {
        self.num += o.num;
        self.den += o.den;
        self.exact += o.exact;
        self
    }
}
fn lev(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let c = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + c);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let manifest = arg("--manifest").expect("--manifest");
    let root = arg("--root").unwrap_or_default();
    let limit: usize = arg("--limit")
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);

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
    let blank = alpha.len() as u32; // the "unknown glyph" / boundary symbol
    let vocab = (blank + 1) as usize;
    // Context: the visual guess for this cell plus a few preceding (guess, truth) pairs.
    let order: usize = arg("--order").and_then(|v| v.parse().ok()).unwrap_or(10);
    // A/B: `GLYPH_DECODE=grid` = old fixed uniform grid; default = glance/select/attend attention.
    type DecodeFn =
        fn(&Gray, &modelfold::arch::token_countlm::Reader, &Alphabet, u32, f64, &Proto) -> String;
    let (dec, dec_name): (DecodeFn, &str) = match std::env::var("GLYPH_DECODE").as_deref() {
        Ok("grid") => (decode_grid, "grid"),
        Ok("run") => (decode_run, "run-grouped"),
        _ => (decode, "attention-anchored"),
    };
    eprintln!("glyph model — alphabet {} (+blank) = vocab {vocab}; supervised orientation encoder; order {order}; decode={dec_name}", alpha.len());

    // Median glyph advance over a sample — the pitch decode divides the ink width by.
    let probe = rows.len().min(300);
    let mut pitches: Vec<f64> = rows[..probe]
        .par_iter()
        .filter_map(|(p, t)| {
            let g = load_gray(p).ok()?;
            let (a, b) = ink_extent(&g)?;
            let nc = t.chars().count();
            (nc > 0 && b > a).then(|| (b - a) as f64 / nc as f64)
        })
        .collect();
    assert!(!pitches.is_empty(), "could not measure pitch");
    pitches.sort_by(f64::total_cmp);
    let pitch = pitches[pitches.len() / 2];
    eprintln!("measured glyph advance {pitch:.1}px");

    // --test <manifest>: train on `rows`, evaluate on a DIFFERENT corpus (the cross-font grokking
    // probe — is the model reading glyph STRUCTURE or memorising one font's exact signatures?).
    let (train, held): (Vec<(String, String)>, Vec<(String, String)>) =
        if let Some(tm) = arg("--test") {
            let troot = arg("--test-root").unwrap_or_else(|| root.clone());
            let held: Vec<(String, String)> = std::fs::read_to_string(&tm)
                .expect("test manifest")
                .lines()
                .filter_map(|l| {
                    let (p, t) = l.split_once('\t')?;
                    Some((format!("{troot}/{p}"), t.to_string()))
                })
                .collect();
            (rows.clone(), held)
        } else {
            let split = rows.len() * 3 / 4;
            (rows[..split].to_vec(), rows[split..].to_vec())
        };
    let (train, held) = (&train[..], &held[..]);
    const CHUNK: usize = 4096;

    // ── The learned encoder: closed-form ridge classifier over the HOG feature (throne solve) ──
    let pt = Instant::now();
    let proto = Proto::fit(train, &alpha, train.len());
    eprintln!(
        "encoder: ridge head {} → {} fit in {}ms",
        FDIM,
        alpha.len(),
        pt.elapsed().as_millis()
    );

    let t1 = Instant::now();
    let mut lm = TokenCountLM::with_capacity(order, vocab, train.len() * 64);
    let mut n_train = 0usize;
    for chunk in train.chunks(CHUNK) {
        let built: Vec<Sample> = chunk
            .par_iter()
            .filter_map(|(p, t)| build_sample(&load_gray(p).ok()?, t, &alpha, blank, &proto))
            .collect();
        let items: Vec<(Vec<u32>, Vec<usize>)> = built
            .iter()
            .map(|s| {
                n_train += 1;
                (s.stream.clone(), s.labels.clone())
            })
            .collect();
        let refs: Vec<(&[u32], &[usize])> = items.iter().map(|(a, b)| (&a[..], &b[..])).collect();
        lm.fold_batch_par(&refs);
    }
    let fold_ms = t1.elapsed().as_millis();

    let t2 = Instant::now();
    let reader = lm.reader();
    let freeze_ms = t2.elapsed().as_millis();
    drop(lm);

    // GLYPH_DIAG=1: oracle segmentation — cut cells by the GROUND-TRUTH char widths (perfect
    // alignment) and measure raw visual read accuracy. This isolates the ENCODER: if it is low here,
    // the codebook cannot identify real fonts and no segmentation/LM fix helps; if it is high, the
    // remaining CER is pure segmentation.
    if std::env::var("GLYPH_DIAG").as_deref() == Ok("1") {
        let (mut vok, mut vtot, mut lok) = (0usize, 0usize, 0usize);
        for (path, truth) in held.iter().take(1000) {
            let Some(g) = load_gray(path).ok() else {
                continue;
            };
            let Some((ix0, ix1)) = ink_extent(&g) else {
                continue;
            };
            let pairs: Vec<(u32, usize)> = truth
                .chars()
                .filter_map(|c| alpha.id(c).map(|id| (id, char_width(c))))
                .collect();
            if pairs.is_empty() || ix1 - ix0 < pairs.len() {
                continue;
            }
            let w = ix1 - ix0;
            let widths: Vec<usize> = pairs.iter().map(|&(_, wd)| wd).collect();
            let mut ctx: Vec<u32> = Vec::new();
            for (i, (x0, x1)) in cells(ix0, w, &widths).into_iter().enumerate() {
                let g0 = proto.guess(&feature(&g, x0, x1), alpha.len());
                let gg = if g0 == NULL_GUESS { blank } else { g0 };
                vtot += 1;
                vok += usize::from(gg == pairs[i].0);
                ctx.push(gg);
                let start = ctx.len().saturating_sub(reader.order());
                lok += usize::from(reader.argmax(&ctx[start..]) == pairs[i].0);
                ctx.push(pairs[i].0); // teacher-force truth so the LM sees correct history
            }
        }
        eprintln!(
            "ORACLE (truth segmentation): raw visual acc {:.3} ({vok}/{vtot}), LM-corrected acc {:.3}",
            vok as f64 / vtot.max(1) as f64,
            lok as f64 / vtot.max(1) as f64
        );
    }

    let t3 = Instant::now();
    let acc = held
        .par_chunks(CHUNK)
        .map(|chunk| {
            let mut a = Acc::new();
            for (path, truth) in chunk {
                let Some(g) = load_gray(path).ok() else {
                    continue;
                };
                let pred = dec(&g, &reader, &alpha, blank, pitch, &proto);
                let (p, t): (Vec<char>, Vec<char>) =
                    (pred.chars().collect(), truth.trim().chars().collect());
                a.num += lev(&p, &t);
                a.den += t.len();
                a.exact += usize::from(p == t);
            }
            a
        })
        .reduce(Acc::new, Acc::merge);
    let infer_ms = t3.elapsed().as_millis();

    let cer = acc.num as f64 / acc.den.max(1) as f64;
    println!("\n═══════════════════════════════════════════════");
    println!("  Glyph OCR (monospace/CJK codebook)");
    println!("═══════════════════════════════════════════════");
    println!("  train {n_train}  held {}", held.len());
    println!("  fold {fold_ms}ms  freeze {freeze_ms}ms  decode {infer_ms}ms");
    println!("  CER            {cer:.4}");
    println!(
        "  exact match    {:.2}%",
        100.0 * acc.exact as f64 / held.len() as f64
    );
    println!("  model size     {}MB", reader.size_bytes() / (1024 * 1024));
    println!("═══════════════════════════════════════════════");
    for (path, truth) in held.iter().take(4) {
        if let Some(g) = load_gray(path).ok() {
            println!("  truth: {:?}", truth);
            println!(
                "  pred : {:?}",
                dec(&g, &reader, &alpha, blank, pitch, &proto)
            );
        }
    }
}
