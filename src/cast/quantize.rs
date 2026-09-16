//! The tokenizer stage — a closed-form replacement for the learned VQ/BSQ encoder.
//!
//! Kronos's tokenizer is a 4-layer Transformer encoder followed by **Binary Spherical
//! Quantization**: the embedding is L2-normalized onto a sphere and sign-binarized into 20 bits,
//! split into two 10-bit token streams (`s1_bits=10`, `s2_bits=10` — two vocabularies of 1024).
//! Encoder and quantizer are trained together by gradient descent against a reconstruction loss
//! plus an entropy regularizer. WindFM describes the same shape without publishing the internals.
//!
//! What that machinery buys is a *hierarchical* discrete code: a coarse token that places the bar,
//! and a second token that refines it. That is obtainable in closed form. This module builds it as
//! a **per-variable two-stage residual Lloyd codebook**:
//!
//! * stage 1 fits `k1` levels to the variable ([`boostfold::quant::fit`] — quantile init, then the
//!   Lloyd step SELECT-nearest → ACCUMULATE → centroid `= x = B/U`, iterated to the fixed point),
//! * stage 2 fits `k2` levels to what stage 1 *missed*, i.e. the residual `x − level₁(x)`.
//!
//! Reconstruction is `level₁ + level₂`, so the two stages compose exactly the way Kronos's `s1`/`s2`
//! pair does: a coarse placement and a refinement. Fitting is accumulate-then-divide over a strided
//! sample — no reconstruction loss, no entropy regularizer, no backward pass, and no learned
//! encoder to carry.
//!
//! The one thing this deliberately does *not* reproduce is BSQ's **joint** code across the six
//! variables. Kronos binarizes a mixed embedding, so one token can express "high volume *and* a
//! narrow bar"; this factorizes per variable and recovers the cross-variable coupling in the model
//! stage instead, through the emission order (see [`crate::cast::model`]). Which of the two is the better
//! division of labour is measured, not asserted — the tokenizer's own reconstruction floor is
//! reported alongside every forecast number.

use crate::boost::quant::{assign, fit, Codebook};
use crate::cast::Coding;

/// A fitted two-stage residual codebook over `D` variables.
#[derive(Clone)]
pub struct Quantizer {
    /// Stage-1 (coarse) codebook per variable — `k1` levels each.
    pub s1: Vec<Codebook>,
    /// Stage-2 (residual) codebook per variable — `k2` levels each.
    pub s2: Vec<Codebook>,
    /// Stage-1 level count.
    pub k1: usize,
    /// Stage-2 level count.
    pub k2: usize,
    /// Whether the quantized quantity is the level or its first difference.
    pub coding: Coding,
    /// Per-variable stage-1 O(1) assignment table.
    l1: Vec<Lut>,
    /// Per-variable stage-2 O(1) assignment table.
    l2: Vec<Lut>,
}

/// An **O(1) nearest-level assigner**: one multiply, one array read, one comparison.
///
/// The obvious implementations are both worse. [`boostfold::quant::assign`] scans all `k` levels
/// linearly (`O(k)` — 32 comparisons at our codebook size), and a binary search over the midpoints
/// is `O(log k)`. Neither is necessary: the input has already been clipped to a known bounded
/// range by [`crate::cast::series::Window`], and a bounded domain admits a direct index.
///
/// `cell[i]` holds the number of decision boundaries strictly below cell `i`'s lower edge. The
/// grid is built fine enough that **no cell can contain more than one boundary**, so the true
/// level index is either `cell[i]` or `cell[i] + 1`, and a single comparison against that one
/// boundary resolves it. The result is bit-identical to the linear scan — this is a faster route
/// to the same answer, not an approximation.
///
/// This matters because assignment is the innermost operation of the entire encode path:
/// `rows × variables × 2 stages` per fold, and the same again per rollout step.
#[derive(Clone)]
struct Lut {
    lo: f64,
    inv_w: f64,
    cell: Vec<u16>,
    bounds: Vec<f64>,
    k: usize,
}

impl Lut {
    /// Build from **sorted** levels.
    fn build(levels: &[f64]) -> Lut {
        let k = levels.len();
        let bounds: Vec<f64> = levels.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
        let (lo, hi) = (levels[0], levels[k - 1]);
        let span = (hi - lo).max(1e-12);
        // the tightest gap between adjacent boundaries sets the grid: at most one boundary per cell
        let min_gap = bounds
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold(span, f64::min)
            .max(span * 1e-6);
        let n = ((span / min_gap) * 4.0).ceil().clamp(16.0, 1_048_576.0) as usize;
        let inv_w = n as f64 / span;
        let cell: Vec<u16> = (0..n)
            .map(|i| {
                let edge = lo + i as f64 / inv_w;
                bounds.partition_point(|&b| b <= edge) as u16
            })
            .collect();
        Lut {
            lo,
            inv_w,
            cell,
            bounds,
            k,
        }
    }

    /// The nearest level's index — `O(1)`, no loop, no search.
    #[inline]
    fn assign(&self, x: f64) -> usize {
        let p = (x - self.lo) * self.inv_w;
        if p <= 0.0 {
            return 0;
        }
        let i = p as usize;
        if i >= self.cell.len() {
            return self.k - 1;
        }
        let c = self.cell[i] as usize;
        // at most one boundary lies inside this cell, so one comparison finishes the job
        if c < self.bounds.len() && x >= self.bounds[c] {
            c + 1
        } else {
            c
        }
    }
}

/// One timestep's emitted token slots, flat: `codes[t * slots + slot]`, with the `D` stage-1 codes
/// first and the `D` stage-2 codes after — the order they are emitted and conditioned on.
pub struct Tokens {
    /// The flat code array.
    pub codes: Vec<u32>,
    /// Slots per timestep (`2 * D`).
    pub slots: usize,
    /// Number of timesteps.
    pub n: usize,
}

impl Tokens {
    /// One timestep's slice of `slots` codes.
    #[inline]
    #[must_use]
    pub fn step(&self, t: usize) -> &[u32] {
        &self.codes[t * self.slots..(t + 1) * self.slots]
    }
}

impl Quantizer {
    /// Fit stage-1 and stage-2 codebooks per variable over the **normalized** columns `cols`.
    ///
    /// Under [`Coding::Delta`] the codebooks are fit to the first difference, since that — not the
    /// level — is what will be tokenized.
    ///
    /// # Panics
    /// Panics if `cols` is empty or `k1`/`k2` is zero.
    #[must_use]
    pub fn fit(cols: &[Vec<f64>], k1: usize, k2: usize, iters: usize, coding: Coding) -> Quantizer {
        assert!(!cols.is_empty(), "need at least one variable");
        assert!(k1 >= 1 && k2 >= 1, "codebooks need at least one level");
        let mut s1 = Vec::with_capacity(cols.len());
        let mut s2 = Vec::with_capacity(cols.len());
        for c in cols {
            let src = coded(c, coding);
            let mut cb1 = fit(&src, k1, iters, 127);
            // Sorting the levels is what makes the O(1) assigner possible; the code index is
            // arbitrary, so reordering costs nothing as long as it happens before any encode.
            cb1.levels.sort_by(f64::total_cmp);
            cb1.levels.dedup();
            // stage 2 fits what stage 1 missed — the residual, which is where BSQ's second token
            // also lives. Fitting it is the same accumulate-then-divide, one level down.
            let resid: Vec<f64> = src
                .iter()
                .map(|&x| x - cb1.levels[assign(x, &cb1.levels)])
                .collect();
            let mut cb2 = fit(&resid, k2, iters, 127);
            cb2.levels.sort_by(f64::total_cmp);
            cb2.levels.dedup();
            s1.push(cb1);
            s2.push(cb2);
        }
        let l1: Vec<Lut> = s1.iter().map(|c| Lut::build(&c.levels)).collect();
        let l2: Vec<Lut> = s2.iter().map(|c| Lut::build(&c.levels)).collect();
        Quantizer {
            s1,
            s2,
            k1,
            k2,
            coding,
            l1,
            l2,
        }
    }

    /// Number of variables.
    #[must_use]
    pub fn dims(&self) -> usize {
        self.s1.len()
    }

    /// Token slots per timestep — `2 * dims()`.
    #[must_use]
    pub fn slots(&self) -> usize {
        2 * self.dims()
    }

    /// The vocabulary of slot `s`: `k1` for a stage-1 slot, `k2` for a stage-2 slot.
    #[must_use]
    pub fn slot_vocab(&self, s: usize) -> usize {
        if s < self.dims() {
            self.k1
        } else {
            self.k2
        }
    }

    /// Encode one variable's coded value (level or delta, already in the right domain) into its
    /// `(stage-1, stage-2)` code pair.
    #[inline]
    #[must_use]
    pub fn encode_value(&self, v: usize, x: f64) -> (u32, u32) {
        let a = self.l1[v].assign(x);
        let r = x - self.s1[v].levels[a];
        (a as u32, self.l2[v].assign(r) as u32)
    }

    /// The reconstruction level a given slot's code stands for — stage-1 levels for the first `D`
    /// slots, stage-2 levels after. Exposed so a decoder can take an **expectation over the
    /// distribution** instead of committing to one code (see [`crate::cast::model::Sampling::mean`]).
    ///
    /// Bounds check: a codebook's `levels` vec may have fewer entries than the nominal `k`
    /// because two quantiles can collapse to one centroid under Lloyd (`dedup` in [`Self::fit`]).
    /// The code's nominal range is `[0, k-1]`, but the safe lookup is `[0, levels.len())` — when a
    /// code exceeds it we clip to the largest level (the same saturation `Lut::assign` already
    /// applies on the encode path, so encode/decode agree).
    #[inline]
    #[must_use]
    pub fn slot_level(&self, slot: usize, code: u32) -> f64 {
        let d = self.dims();
        let levels = if slot < d {
            &self.s1[slot].levels
        } else {
            &self.s2[slot - d].levels
        };
        let i = (code as usize).min(levels.len() - 1);
        levels[i]
    }

    /// Decode one variable's code pair back to its coded value: `level₁ + level₂`.
    #[inline]
    #[must_use]
    pub fn decode_value(&self, v: usize, c1: u32, c2: u32) -> f64 {
        let n1 = self.s1[v].levels.len();
        let n2 = self.s2[v].levels.len();
        self.s1[v].levels[(c1 as usize).min(n1 - 1)] + self.s2[v].levels[(c2 as usize).min(n2 - 1)]
    }

    /// Encode the whole normalized series into its flat token stream.
    #[must_use]
    pub fn encode(&self, cols: &[Vec<f64>]) -> Tokens {
        let (d, n) = (self.dims(), cols[0].len());
        let slots = self.slots();
        let mut codes = vec![0u32; n * slots];
        for (v, c) in cols.iter().enumerate().take(d) {
            let src = coded(c, self.coding);
            for (t, &x) in src.iter().enumerate() {
                let (a, b) = self.encode_value(v, x);
                codes[t * slots + v] = a;
                codes[t * slots + d + v] = b;
            }
        }
        Tokens { codes, slots, n }
    }

    /// Reconstruct one timestep's normalized values from its codes, given the previous timestep's
    /// reconstructed values (needed only under [`Coding::Delta`], where the code is an increment).
    pub fn decode_step(&self, step: &[u32], prev: &[f64], out: &mut [f64]) {
        let d = self.dims();
        for v in 0..d {
            let x = self.decode_value(v, step[v], step[d + v]);
            out[v] = match self.coding {
                Coding::Level => x,
                Coding::Delta => prev[v] + x,
            };
        }
    }

    /// The **reconstruction floor**: encode then decode `cols` over rows `[start, start+len)` and
    /// return the per-variable mean squared error, in normalized units.
    ///
    /// This is the number every discretize-and-generate model is bounded by and none of them
    /// report. No autoregressive head — Transformer or count fold — can beat its own tokenizer's
    /// round-trip on the horizon it is asked to emit, because the head can only ever emit codes.
    /// A forecast MSE at or below this floor is not a better forecast; it is evidence that the
    /// error is dominated by something other than the model.
    #[must_use]
    pub fn floor_mse(&self, cols: &[Vec<f64>], start: usize, len: usize) -> Vec<f64> {
        let d = self.dims();
        let toks = self.encode(cols);
        let (mut out, mut prev) = (vec![0.0; d], vec![0.0; d]);
        let mut acc = vec![0.0f64; d];
        for t in start..start + len {
            for (v, c) in cols.iter().enumerate().take(d) {
                prev[v] = c[t - 1];
            }
            self.decode_step(toks.step(t), &prev, &mut out);
            for (v, c) in cols.iter().enumerate().take(d) {
                let e = out[v] - c[t];
                acc[v] += e * e;
            }
        }
        for a in &mut acc {
            *a /= len as f64;
        }
        acc
    }
}

/// The quantity actually tokenized: the column itself, or its first difference with a leading zero.
fn coded(c: &[f64], coding: Coding) -> Vec<f64> {
    match coding {
        Coding::Level => c.to_vec(),
        Coding::Delta => {
            let mut d = Vec::with_capacity(c.len());
            d.push(0.0);
            for i in 1..c.len() {
                d.push(c[i] - c[i - 1]);
            }
            d
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(n: usize) -> Vec<Vec<f64>> {
        vec![
            (0..n).map(|i| (i as f64 * 0.1).sin()).collect(),
            (0..n).map(|i| i as f64 * 0.01).collect(),
        ]
    }

    /// The second stage strictly refines the first: adding the residual codebook cannot make the
    /// reconstruction worse, and on real structure it makes it better.
    #[test]
    fn stage2_refines_stage1() {
        let cols = ramp(2000);
        let q = Quantizer::fit(&cols, 16, 8, 12, Coding::Level);
        let mut one_stage = 0.0f64;
        let mut two_stage = 0.0f64;
        for (v, c) in cols.iter().enumerate() {
            for &x in c {
                let (a, b) = q.encode_value(v, x);
                let e1 = x - q.s1[v].levels[a as usize];
                let e2 = x - q.decode_value(v, a, b);
                one_stage += e1 * e1;
                two_stage += e2 * e2;
            }
        }
        assert!(
            two_stage <= one_stage,
            "residual stage must not worsen: {two_stage} vs {one_stage}"
        );
        assert!(
            two_stage < one_stage * 0.5,
            "and on real structure it should clearly help"
        );
    }

    /// Delta coding round-trips through the cumulative sum: decoding a series' own codes from its
    /// own previous values reproduces it to within the codebook's resolution.
    #[test]
    fn delta_roundtrip_is_bounded() {
        let cols = ramp(1000);
        let q = Quantizer::fit(&cols, 32, 8, 12, Coding::Delta);
        let mse = q.floor_mse(&cols, 1, 999);
        for (v, m) in mse.iter().enumerate() {
            assert!(
                *m < 1e-4,
                "variable {v} floor {m} should be tight for a smooth series"
            );
        }
    }
}
