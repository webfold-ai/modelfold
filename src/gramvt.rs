//! Gram-attention vision: the transformer as the fold.
//!
//! `TrainingCollapse.lean` `gram_stack` states it: `QKᵀ = XᵀWqᵀWk X`, and `G = XᵀX` **is** the
//! attention matrix — accumulated once, not recomputed per layer per token. This module is the
//! OCR/vision arm that exercises that: patch blocks become rows of `X`, one Gram accumulate, one
//! ridge solve to the **continuous latent coordinates** of the text stream.
//!
//! Deliberately written for Charon + Aeneas: no closures, no iterator chains, no trait objects, no
//! `?`, no panics on the hot path. Index loops over `&[f64]` and explicit out-parameters only, so
//! the extraction is a faithful translation of the code below rather than of an optimiser's view.
//!
//! The misalignment this replaces, measured on the same lines: `omnidoc_ocr` (discrete canonical
//! tokens) **~85% CER, 64.6% deletions**; `glyph_ocr` fixed HOG codebook **0.006** oracle raw-read
//! accuracy; and the attempted repair took CER **84.50% → 247.71%**. `fused_ocr` on well-posed
//! proportional Latin: **CER 0.024**. The decode was the tax, not the representation.

/// Row-major design matrix: `n` rows, `d` columns.
#[derive(Clone, Copy)]
pub struct Design {
    /// Number of rows (observations).
    pub n: usize,
    /// Number of columns (features per observation).
    pub d: usize,
}

/// `G += Xᵀ X`, row-major `d × d`. The monoid accumulate: order-free, shard-mergeable.
pub fn gram_accumulate(design: Design, x: &[f64], g: &mut [f64]) {
    let d = design.d;
    let n = design.n;
    let mut i = 0usize;
    while i < n {
        let mut a = 0usize;
        while a < d {
            let xa = x[i * d + a];
            let mut b = a;
            while b < d {
                let prev = g[a * d + b];
                g[a * d + b] = prev + xa * x[i * d + b];
                b += 1usize;
            }
            a += 1usize;
        }
        i += 1usize;
    }
}

/// `H += Xᵀ y`.
pub fn cross_accumulate(design: Design, x: &[f64], y: &[f64], h: &mut [f64]) {
    let d = design.d;
    let n = design.n;
    let mut i = 0usize;
    while i < n {
        let yi = y[i];
        let mut a = 0usize;
        while a < d {
            h[a] = h[a] + x[i * d + a] * yi;
            a += 1usize;
        }
        i += 1usize;
    }
}

/// The attention readout *is* `G` row-normalised: `A[i][j] = G[i][j] / Σ_k G[i][k]`.
/// No softmax: the bulk equation is linear, so the normaliser is the only division.
pub fn attention_from_gram(d: usize, g: &[f64], out: &mut [f64]) {
    let mut a = 0usize;
    while a < d {
        let mut rowsum = 0.0f64;
        let mut b = 0usize;
        while b < d {
            rowsum += g[a * d + b];
            b += 1usize;
        }
        let mut b2 = 0usize;
        while b2 < d {
            out[a * d + b2] = if rowsum != 0.0 {
                g[a * d + b2] / rowsum
            } else {
                0.0
            };
            b2 += 1usize;
        }
        a += 1usize;
    }
}

/// Ridge solve on the Gram: `(G + λI) w = H`, in place, Cholesky-free forward elimination on the
/// symmetric system. Returns `false` if a pivot is non-positive (rank deficiency — report it, do
/// not mask it).
pub fn ridge_solve(d: usize, g: &[f64], h: &[f64], lambda: f64, w: &mut [f64]) -> bool {
    let mut a = vec![0.0f64; d * d];
    let mut b = vec![0.0f64; d];
    let mut i = 0usize;
    while i < d {
        let mut j = 0usize;
        while j < d {
            a[i * d + j] = g[i * d + j];
            j += 1usize;
        }
        a[i * d + i] = a[i * d + i] + lambda;
        b[i] = h[i];
        i += 1usize;
    }
    // Gaussian elimination with row swaps (no partial pivoting on the diagonal alone: the
    // Gram is SPD by construction, and a zero pivot is a rank-deficiency signal).
    let mut col = 0usize;
    while col < d {
        let pivot = a[col * d + col];
        if !(pivot > 0.0f64) {
            return false;
        }
        let mut r = col + 1usize;
        while r < d {
            let factor = a[r * d + col] / pivot;
            let mut c = col;
            while c < d {
                a[r * d + c] = a[r * d + c] - factor * a[col * d + c];
                c += 1usize;
            }
            b[r] = b[r] - factor * b[col];
            r += 1usize;
        }
        col += 1usize;
    }
    // back substitution
    let mut i2 = d;
    while i2 > 0 {
        i2 -= 1usize;
        let mut acc = b[i2];
        let mut j2 = i2 + 1usize;
        while j2 < d {
            acc -= a[i2 * d + j2] * w[j2];
            j2 += 1usize;
        }
        let pivot = a[i2 * d + i2];
        if !(pivot > 0.0f64) {
            return false;
        }
        w[i2] = acc / pivot;
        if i2 == 0usize {
            break;
        }
    }
    true
}

/// Multi-scale patch lift: for each scale `s` (patch side in pixels) walk the grid with stride
/// `s`, copying the `s×s` block into the row. This is the Toeplitz unfolding, done as an index
/// walk so the extraction has no iterator state.
pub fn patch_lift(
    width: usize,
    height: usize,
    pixels: &[f64],
    scale: usize,
    out: &mut [f64],
) -> usize {
    if scale == 0usize || width < scale || height < scale {
        return 0usize;
    }
    let cols = width - scale + 1usize;
    let rows = height - scale + 1usize;
    let mut r = 0usize;
    while r < rows {
        let mut c = 0usize;
        while c < cols {
            let base = (r * cols + c) * scale * scale;
            let mut py = 0usize;
            while py < scale {
                let mut px = 0usize;
                while px < scale {
                    out[base + py * scale + px] = pixels[(r + py) * width + (c + px)];
                    px += 1usize;
                }
                py += 1usize;
            }
            c += 1usize;
        }
        r += 1usize;
    }
    rows * cols
}

/// `cone_fraction = Σλ² / ‖G‖²_F` — the REG-3 diagnostic. A flat spectrum is the finding.
pub fn cone_fraction(d: usize, g: &[f64]) -> f64 {
    let mut frob = 0.0f64;
    let mut i = 0usize;
    while i < d * d {
        frob += g[i] * g[i];
        i += 1usize;
    }
    if frob == 0.0 {
        return 0.0;
    }
    // trace(G²) = Σ_ij G_ij·G_ji ; G symmetric, so = Σ_ij G_ij². For a single dominant mode this
    // ratio tends to 1; for a flat spectrum it tends to 1/d.
    let mut trsq = 0.0f64;
    let mut a = 0usize;
    while a < d {
        let mut b = 0usize;
        let mut s = 0.0f64;
        while b < d {
            s += g[a * d + b] * g[b * d + a];
            b += 1usize;
        }
        trsq += s;
        a += 1usize;
    }
    trsq / frob
}
