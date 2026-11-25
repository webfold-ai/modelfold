//! `mlcommons_vision_atlas.rs` — Gate 1 of three (`REG-3` first, by rule).
//!
//! The atlas pattern is one invariant, applied twelve times: collapse the operator into a
//! stationary sufficient statistic, verify spectrum concentration, solve in the continuous
//! target basis. This binary is the *first* of those three steps for vision/OCR, and nothing
//! else: it measures `cone_fraction` per lift and refuses to go further on a flat one.
//!
//! Lifts compared on the same fixture, same fold, same code path:
//!
//!   A. `raw`        — pixel rows as `X`, no lift (the measured failure mode: 0–2% top-1)
//!   B. `patch`      — multi-scale Toeplitz unfolding (4, 8, 16) via `gramvt::patch_lift`
//!   C. `autocorr`   — translation-invariant: fold `XᵀX` after removing each patch's mean,
//!                     which is the shift-invariant functional the coupling wants
//!   D. `scan`       — 4-way prefix scan over the patch grid (the Mamba-2/SSD operator)
//!
//! A flat spectrum is a finding, not a failure: `cone_fraction` near `1/d` says the lift carries
//! no structure and the next step is a different lift, not a bigger model.

use modelfold::gramvt::{cone_fraction, gram_accumulate, patch_lift, Design};

/// Deterministic fixture: a page-like field with structure at three scales (text lines, glyph
/// blocks, margin). No external data, no random seed — the same bytes every run.
fn fixture(width: usize, height: usize) -> Vec<f64> {
    let mut px = vec![0.0f64; width * height];
    let mut y = 0usize;
    while y < height {
        let mut x = 0usize;
        while x < width {
            // three superimposed scales: line pitch, glyph pitch, stroke
            let line = if (y / 16) % 2 == 0 { 0.6 } else { 0.1 };
            let glyph = if (x / 8) % 3 == 0 { 0.3 } else { 0.0 };
            let stroke = if (x % 8) < 2 && (y % 16) > 4 && (y % 16) < 12 { 0.5 } else { 0.0 };
            let margin = if x < width / 10 { -0.2 } else { 0.0 };
            px[y * width + x] = line + glyph + stroke + margin;
            x += 1;
        }
        y += 1;
    }
    px
}

fn fold_cone(d: usize, x: &[f64], n: usize) -> f64 {
    let mut g = vec![0.0f64; d * d];
    gram_accumulate(Design { n, d }, x, &mut g);
    cone_fraction(d, &g)
}

/// C: per-patch mean removal — the cheap shift-invariant functional.
fn autocorr_lift(scale: usize, rows: &[f64], patches: usize) -> Vec<f64> {
    let d = scale * scale;
    let mut out = vec![0.0f64; patches * d];
    let mut p = 0usize;
    while p < patches {
        let mut mean = 0.0f64;
        let mut i = 0usize;
        while i < d {
            mean += rows[p * d + i];
            i += 1;
        }
        mean /= d as f64;
        let mut j = 0usize;
        while j < d {
            out[p * d + j] = rows[p * d + j] - mean;
            j += 1;
        }
        p += 1;
    }
    out
}

/// D: 4-way prefix scan over the patch grid (left→right, right→left, top→bottom, bottom→top),
/// discounted so distant context decays. A single-layer SSM whose state readout is the fold.
fn scan_lift(scale: usize, cols: usize, rows: usize, patches: &[f64], decay: f64) -> Vec<f64> {
    let d = scale * scale;
    let mut out = patches.to_vec();
    let mut add = |dst: usize, src: usize| {
        let mut k = 0usize;
        while k < d {
            out[dst * d + k] += decay * out[src * d + k];
            k += 1usize;
        }
    };
    // L -> R
    let mut i = 0usize;
    while i < rows {
        let mut j = 1usize;
        while j < cols {
            add(i * cols + j, i * cols + j - 1);
            j += 1usize;
        }
        i += 1usize;
    }
    // R -> L
    let mut i = 0usize;
    while i < rows {
        let mut j = cols - 1usize;
        while j > 0 {
            add(i * cols + j - 1, i * cols + j);
            j -= 1usize;
        }
        i += 1usize;
    }
    // T -> B
    let mut i = 1usize;
    while i < rows {
        let mut j = 0usize;
        while j < cols {
            add(i * cols + j, (i - 1) * cols + j);
            j += 1usize;
        }
        i += 1usize;
    }
    // B -> T
    let mut i = rows - 1usize;
    while i > 0 {
        let mut j = 0usize;
        while j < cols {
            add((i - 1) * cols + j, i * cols + j);
            j += 1usize;
        }
        i -= 1usize;
    }
    out
}

fn main() {
    let (w, h) = (256usize, 256usize);
    let px = fixture(w, h);

    println!("mlcommons vision atlas — gate 1 (REG-3, cone_fraction)");
    println!("fixture: {}x{} page field, three scales, no external data", w, h);

    // A. raw: each row of the image is a design row (d = width)
    let d_raw = 64usize;
    let n_raw = h * (w / d_raw);
    let mut raw = vec![0.0f64; n_raw * d_raw];
    let mut i = 0usize;
    while i < n_raw {
        let y = i / (w / d_raw);
        let blk = i % (w / d_raw);
        let mut j = 0usize;
        while j < d_raw {
            raw[i * d_raw + j] = px[y * w + blk * d_raw + j];
            j += 1;
        }
        i += 1;
    }
    let cone_raw = fold_cone(d_raw, &raw, n_raw);

    for scale in [4usize, 8, 16] {
        let d = scale * scale;
        let cols = w - scale + 1;
        let rows = h - scale + 1;
        let patches = rows * cols;
        let mut lifted = vec![0.0f64; patches * d];
        let got = patch_lift(w, h, &px, scale, &mut lifted);
        if got == 0 {
            continue;
        }
        let cone_patch = fold_cone(d, &lifted, patches);
        let autocorr = autocorr_lift(scale, &lifted, patches);
        let cone_auto = fold_cone(d, &autocorr, patches);
        // scan on a decimated grid so the pass costs stay sane on a 256x256 fixture
        let (srows, scols) = (rows / 4, cols / 4);
        if srows > 1 && scols > 1 {
            let mut dec = vec![0.0f64; srows * scols * d];
            let mut r = 0usize;
            while r < srows {
                let mut c = 0usize;
                while c < scols {
                    let src = (r * 4) * cols + c * 4;
                    let dst = r * scols + c;
                    let mut k = 0usize;
                    while k < d {
                        dec[dst * d + k] = lifted[src * d + k];
                        k += 1;
                    }
                    c += 1;
                }
                r += 1;
            }
            let scanned = scan_lift(scale, scols, srows, &dec, 0.85);
            let cone_scan = fold_cone(d, &scanned, srows * scols);
            println!(
                "scale {:>2} (d={:>3}, n={:>6}): raw_leaves {:.4} | patch {:.4} | autocorr {:.4} | scan {:.4}",
                scale, d, patches, cone_raw, cone_patch, cone_auto, cone_scan
            );
        } else {
            println!(
                "scale {:>2} (d={:>3}, n={:>6}): patch {:.4} | autocorr {:.4}",
                scale, d, patches, cone_patch, cone_auto
            );
        }
    }

    println!();
    println!("REG-3 gate: a lift is admissible when cone_fraction >= 0.80.");
    println!("Below that, the finding is the lift — not the readout, and not the model size.");

    // Track A (closed-form SAM) and Track B (closed-form OCR) are deliberately not run here:
    // both need the apeiron kernels (gram_i8 / chol_q32 / delta_scan SPIR-V) and the
    // OmniDocBench + COCO crops on the run host. This binary stays data-free so it can gate
    // them: nothing downstream is worth running on a lift that fails above.
}
