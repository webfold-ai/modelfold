//! Delta coding + the **two-stage residual Lloyd codebook** — castfold's tokenizer.
//!
//! This is the closed-form replacement for Kronos's BSQ tokenizer: no encoder, no reconstruction
//! loss, no entropy regularizer, no backward pass. A codebook is fit by
//! *quantile-init → SELECT nearest → ACCUMULATE per cluster → centroid = cluster sum / count*, to a
//! fixed point (`boostfold::quant::fit`, Song `lloydFit`); stage 2 fits what stage 1 missed.
//!
//! # The two pieces
//!
//! **Delta coding.** [`deltas`] encodes a series as its first difference, [`integrate`] inverts.
//! The increment distribution is stationary — which is what a count model wants — where the level
//! distribution drifts and spreads counts thinly over a support that keeps moving. The cost is that
//! quantization error *accumulates* over a rollout, so the tokenizer floor must be measured by
//! chaining each step off its own reconstructed value, never off the truth. See
//! `tests/quantize_test.rs::tokenizer_floor_*`.
//!
//! **Two-stage residual codebook.** Stage 1 fits `k1` levels to the coded quantity. Stage 2 fits
//! `k2` levels to the residual `x − level1(x)`. A symbol is the pair `(c1, c2)` flattened as
//! `c1 * k2 + c2`, so the historical configs are `k32x8` → 256 symbols (a byte alphabet) and
//! `k64x16` → 1024. Reconstruction is `level1[c1] + level2[c2]`.
//!
//! Stage 2 is a *shared* table, not one table per stage-1 cell: `k1 + k2` numbers describe `k1·k2`
//! reconstruction levels. That factorization is the whole economy of the scheme and it is also its
//! only cost relative to a flat `k1·k2`-level codebook — the cost is measured, not asserted, in
//! `tests/quantize_test.rs::factorization_cost_vs_flat_codebook`.
//!
//! # Determinism
//!
//! **No RNG anywhere, and no seed to document.** The initialization is the `(i+0.5)/k` order
//! statistic of a strided sample (deduplicated upward — see [`lloyd`]); the Lloyd step is a
//! deterministic scan; empty clusters keep their previous level rather than being reseeded. Two
//! fits on the same slice are therefore bit-identical, which
//! `tests/quantize_test.rs::fit_is_deterministic` asserts on the level bit patterns, not on an
//! epsilon.

/// Longest a [`lloyd`] fit will iterate before returning whatever it has. Reached only if the
/// relative-shift test never trips; on the real bar series it converges in well under 30.
pub const MAX_ITERS: usize = 100;

/// Cap on the fitting sample. A codebook is a summary of a distribution, not of a dataset, so a
/// stride is taken past this point rather than paying `O(n·k)` per iteration on the full series.
/// Matches `boostfold::quant::fit`.
const MAX_SAMPLE: usize = 65_536;

/// Convergence test: stop once the largest centroid move in one Lloyd step falls below
/// `REL_TOL × spread`, where `spread` is the sample's max − min. Relative so the same constant
/// works for a price near 11 and a turnover near 2·10⁷.
const REL_TOL: f64 = 1e-12;

// ---------------------------------------------------------------------------------------------
// Delta coding
// ---------------------------------------------------------------------------------------------

/// First difference: `out[i] = xs[i+1] − xs[i]`, so `out.len() == xs.len() − 1`.
///
/// Returns empty for fewer than two points. The inverse is [`integrate`], which needs `xs[0]` —
/// the difference alone does not pin the level.
#[must_use]
pub fn deltas(xs: &[f64]) -> Vec<f64> {
    if xs.len() < 2 {
        return Vec::new();
    }
    xs.windows(2).map(|w| w[1] - w[0]).collect()
}

/// Inverse of [`deltas`]: rebuild the levels from a starting value and the increments.
/// `out.len() == ds.len() + 1` and `out[0] == start`.
///
/// `integrate(xs[0], &deltas(xs))` returns `xs` to within accumulated f64 rounding — exact in the
/// sense that the only error is the `n` additions, not a modelling loss.
#[must_use]
pub fn integrate(start: f64, ds: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(ds.len() + 1);
    let mut acc = start;
    out.push(acc);
    for &d in ds {
        acc += d;
        out.push(acc);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Lloyd's algorithm, 1-D
// ---------------------------------------------------------------------------------------------

/// Nearest level to `x` — the SELECT step. Ties go to the lowest index, so the map is a total
/// function of `(x, levels)` with no order dependence.
///
/// Public because a caller that already holds a stage's levels (e.g. to score a one-stage baseline
/// against the identical table) should use the same assignment rule the codebook does rather than
/// re-derive it. A re-export of [`crate::boost::quant::assign`] — the identical nearest-level
/// search, shared rather than kept as a second copy (both this module and `boost::quant` already
/// cited the same law, `boostfold::quant::fit`/Song's `lloydFit`, as their source).
#[inline]
#[must_use]
pub fn assign(x: f64, levels: &[f64]) -> usize {
    crate::boost::quant::assign(x, levels)
}

/// Fit `k` levels to `xs` by Lloyd's algorithm in one dimension.
///
/// **Initialization is by quantile, not by uniform grid and not at random.** The `(i+0.5)/k` order
/// statistic puts the starting levels where the mass is, which matters because delta distributions
/// are sharply peaked at zero with long tails: a uniform grid over `[min, max]` spends most of its
/// levels on tail region that holds a handful of points, and Lloyd — which only ever descends —
/// never recovers from that. Quantile init is also what makes the fit deterministic without a seed.
///
/// **Tie handling.** Financial series are frequently tick-quantized, so the quantile init can
/// return the same value for several consecutive `i` (on a 0.01-tick price, over half the deltas
/// are exactly 0.0). Duplicate levels are dead weight — [`assign`] gives every point to the lowest
/// index and the rest stay empty forever. So a duplicated level is pushed up to the next distinct
/// sample value. When the sample holds fewer than `k` distinct values the top levels do collapse;
/// they are then unreachable symbols, and the reachable ones reproduce the data exactly.
///
/// **The step.** SELECT nearest → ACCUMULATE (sum, count) per cluster → centroid = sum / count.
/// An empty cluster keeps its previous level (it is not reseeded), which is what keeps the fit
/// order-free and reproducible. Iterates until the largest move is below `REL_TOL × spread` or
/// [`MAX_ITERS`] is hit.
///
/// # Panics
/// If `xs` is empty, `k == 0`, or any element is not finite. A non-finite input would silently
/// poison every centroid downstream of it, so it is rejected at the boundary rather than absorbed.
///
/// Deliberately not a call to [`crate::boost::quant::fit`], despite fitting the same law: that
/// version runs a fixed `iters` passes with no convergence check and no duplicate-level push-up,
/// which is fine for its own use (a bounded-iteration integer-grid codebook) but would silently
/// reintroduce the dead-weight-duplicate-level failure mode documented above on tick-quantized
/// data. Only [`assign`], which carries no such tradeoff, is shared.
#[must_use]
pub fn lloyd(xs: &[f64], k: usize) -> Vec<f64> {
    assert!(k >= 1, "lloyd: k must be >= 1");
    assert!(
        !xs.is_empty(),
        "lloyd: cannot fit a codebook to an empty slice"
    );
    assert!(
        xs.iter().all(|v| v.is_finite()),
        "lloyd: input must be all-finite (no NaN/inf)"
    );

    // Strided sample, sorted. `total_cmp` is a total order, so the sort is deterministic even if
    // the input somehow contained -0.0 alongside 0.0.
    let ns = xs.len().min(MAX_SAMPLE);
    let stride = (xs.len() / ns).max(1);
    let mut sample: Vec<f64> = (0..ns)
        .map(|i| xs[(i * stride).min(xs.len() - 1)])
        .collect();
    sample.sort_by(f64::total_cmp);
    let m = sample.len();

    let mut levels = quantile_init(&sample, k);
    let spread = sample[m - 1] - sample[0];
    let tol = REL_TOL * spread.max(f64::MIN_POSITIVE);

    let mut sum = vec![0.0f64; k];
    let mut cnt = vec![0u64; k];
    for _ in 0..MAX_ITERS {
        sum.iter_mut().for_each(|s| *s = 0.0);
        cnt.iter_mut().for_each(|c| *c = 0);
        for &x in &sample {
            let j = assign(x, &levels); // SELECT
            sum[j] += x; // ACCUMULATE
            cnt[j] += 1;
        }
        let mut shift = 0.0f64;
        for j in 0..k {
            if cnt[j] > 0 {
                let c = sum[j] / cnt[j] as f64; // centroid = B/U
                shift = shift.max((c - levels[j]).abs());
                levels[j] = c;
            }
        }
        if shift <= tol {
            break;
        }
    }
    levels
}

/// The `(i+0.5)/k` order statistics of a sorted sample, with duplicates pushed up to the next
/// distinct value present in the data. See [`lloyd`] for why.
fn quantile_init(sorted: &[f64], k: usize) -> Vec<f64> {
    let m = sorted.len();
    let mut levels: Vec<f64> = (0..k)
        .map(|i| {
            let idx = (((i as f64 + 0.5) / k as f64) * m as f64) as usize;
            sorted[idx.min(m - 1)]
        })
        .collect();
    for i in 1..k {
        if levels[i] <= levels[i - 1] {
            // First sample value strictly greater than the level below. `partition_point` is a
            // binary search on the already-sorted sample.
            let p = sorted.partition_point(|&v| v <= levels[i - 1]);
            if p < m {
                levels[i] = sorted[p];
            } else {
                // Data exhausted: fewer than `k` distinct values. This level, and every one above
                // it, is an unreachable symbol.
                levels[i] = levels[i - 1];
            }
        }
    }
    levels
}

// ---------------------------------------------------------------------------------------------
// The two-stage residual codebook
// ---------------------------------------------------------------------------------------------

/// A two-stage residual Lloyd codebook: `k1` coarse levels plus `k2` shared residual levels,
/// addressing `k1 · k2` reconstruction values through a single `u16` symbol `c1 * k2 + c2`.
#[derive(Clone, Debug, PartialEq)]
pub struct Codebook {
    stage1: Vec<f64>,
    stage2: Vec<f64>,
}

impl Codebook {
    /// Fit both stages to `data`.
    ///
    /// Stage 1 is [`lloyd`] over `data`. The residual `x − level1(x)` is then formed for every
    /// point — using the *same* [`assign`] the encoder will use, so the second stage is fit to the
    /// error it will actually have to correct — and stage 2 is [`lloyd`] over that.
    ///
    /// # Panics
    /// If `k1` or `k2` is zero, if `k1 * k2 > 65_536` (symbols must fit a `u16`), or if `data` is
    /// empty or non-finite.
    #[must_use]
    pub fn fit(data: &[f64], k1: usize, k2: usize) -> Codebook {
        assert!(k1 >= 1 && k2 >= 1, "Codebook::fit: k1 and k2 must be >= 1");
        assert!(
            k1.checked_mul(k2).is_some_and(|n| n <= 65_536),
            "Codebook::fit: k1*k2 = {k1}x{k2} does not fit a u16 symbol alphabet"
        );
        let stage1 = lloyd(data, k1);
        let residual: Vec<f64> = data
            .iter()
            .map(|&x| x - stage1[assign(x, &stage1)])
            .collect();
        let stage2 = lloyd(&residual, k2);
        Codebook { stage1, stage2 }
    }

    /// `k1 = 32`, `k2 = 8` — 256 symbols, a byte alphabet. One of the two configs the original
    /// castfold swept.
    #[must_use]
    pub fn k32x8(data: &[f64]) -> Codebook {
        Codebook::fit(data, 32, 8)
    }

    /// `k1 = 64`, `k2 = 16` — 1024 symbols. The other original config.
    #[must_use]
    pub fn k64x16(data: &[f64]) -> Codebook {
        Codebook::fit(data, 64, 16)
    }

    /// Number of stage-1 (coarse) levels.
    #[inline]
    #[must_use]
    pub fn k1(&self) -> usize {
        self.stage1.len()
    }

    /// Number of stage-2 (residual) levels.
    #[inline]
    #[must_use]
    pub fn k2(&self) -> usize {
        self.stage2.len()
    }

    /// Size of the symbol alphabet, `k1 · k2`.
    #[inline]
    #[must_use]
    pub fn n_symbols(&self) -> usize {
        self.stage1.len() * self.stage2.len()
    }

    /// The coarse levels. Exposed so a caller can score the stage-1-only reconstruction against
    /// the identical table the two-stage encoder uses.
    #[inline]
    #[must_use]
    pub fn stage1_levels(&self) -> &[f64] {
        &self.stage1
    }

    /// The shared residual levels.
    #[inline]
    #[must_use]
    pub fn stage2_levels(&self) -> &[f64] {
        &self.stage2
    }

    /// Encode one value to its symbol: nearest coarse level, then nearest residual level to what
    /// that missed.
    ///
    /// This is greedy — stage 1 is chosen without looking at stage 2 — so the symbol is not always
    /// the globally nearest entry of [`levels`](Self::levels). That is deliberate: it is the
    /// structure described for the original, it is `O(k1 + k2)` rather than `O(k1·k2)`, and stage 2
    /// is fit to exactly this greedy residual, so encoder and codebook agree.
    ///
    /// **It is not free.** Measured on 511 real turnover increments at `k32x8`, greedy disagrees
    /// with the exhaustive nearest symbol on 361/511 points and costs **1.34x in MSE**
    /// (1.135e-3 vs 8.496e-4); on tick-quantized closes it disagrees on 72/511 points and costs
    /// nothing measurable. Use [`encode_nearest`](Self::encode_nearest) if that 34% matters more
    /// than the encode cost. See `tests/quantize_test.rs::greedy_encode_vs_exhaustive_nearest`.
    #[inline]
    #[must_use]
    pub fn encode(&self, x: f64) -> u16 {
        let c1 = assign(x, &self.stage1);
        let c2 = assign(x - self.stage1[c1], &self.stage2);
        (c1 * self.stage2.len() + c2) as u16
    }

    /// Encode to the symbol whose [`decode`](Self::decode) is globally nearest `x`, searching all
    /// `k1 · k2` reconstruction levels rather than committing to a coarse level first.
    ///
    /// Never worse than [`encode`](Self::encode) and measured 1.34x better in MSE on real turnover
    /// increments, at `O(k1 · k2)` per value instead of `O(k1 + k2)`. Decoding is unchanged — the
    /// symbol alphabet is the same one — so the two encoders are interchangeable downstream.
    #[must_use]
    pub fn encode_nearest(&self, x: f64) -> u16 {
        let (k2, mut best, mut bd) = (self.stage2.len(), 0usize, f64::INFINITY);
        for (i, &a) in self.stage1.iter().enumerate() {
            for (j, &b) in self.stage2.iter().enumerate() {
                let d = (x - (a + b)).abs();
                if d < bd {
                    bd = d;
                    best = i * k2 + j;
                }
            }
        }
        best as u16
    }

    /// Decode a symbol back to a value: `level1[sym / k2] + level2[sym % k2]`.
    ///
    /// # Panics
    /// If `sym >= n_symbols()`. An out-of-range symbol means the model emitted outside its own
    /// alphabet, which is a bug worth stopping on rather than clamping away.
    #[inline]
    #[must_use]
    pub fn decode(&self, sym: u16) -> f64 {
        let s = sym as usize;
        assert!(
            s < self.n_symbols(),
            "decode: symbol {s} outside alphabet of {}",
            self.n_symbols()
        );
        self.stage1[s / self.stage2.len()] + self.stage2[s % self.stage2.len()]
    }

    /// The decoded value of every symbol, in symbol order — `levels()[sym] == decode(sym)`.
    ///
    /// This is the vector the emission stage dots against a predicted distribution to get a
    /// conditional mean, so the ordering is load-bearing and matches `encode`/`decode` exactly.
    /// Note it is **not** sorted: entry `c1·k2 + c2` is `level1[c1] + level2[c2]`.
    #[must_use]
    pub fn levels(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.n_symbols());
        for &a in &self.stage1 {
            for &b in &self.stage2 {
                out.push(a + b);
            }
        }
        out
    }

    /// [`encode`](Self::encode) over a slice.
    #[must_use]
    pub fn encode_all(&self, xs: &[f64]) -> Vec<u16> {
        xs.iter().map(|&x| self.encode(x)).collect()
    }

    /// [`encode_nearest`](Self::encode_nearest) over a slice.
    #[must_use]
    pub fn encode_all_nearest(&self, xs: &[f64]) -> Vec<u16> {
        xs.iter().map(|&x| self.encode_nearest(x)).collect()
    }

    /// [`decode`](Self::decode) over a slice.
    #[must_use]
    pub fn decode_all(&self, syms: &[u16]) -> Vec<f64> {
        syms.iter().map(|&s| self.decode(s)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The delta/integrate pair is an inverse on a hand-checkable case, with the length
    /// bookkeeping (`n` levels ↔ `n−1` deltas) pinned.
    #[test]
    fn delta_integrate_inverse_small() {
        let xs = [3.0, 5.0, 4.5, 4.5, 9.25];
        let d = deltas(&xs);
        assert_eq!(d, vec![2.0, -0.5, 0.0, 4.75]);
        assert_eq!(integrate(xs[0], &d), xs.to_vec());
        assert_eq!(deltas(&[1.0]).len(), 0);
        assert_eq!(deltas(&[]).len(), 0);
        assert_eq!(integrate(7.0, &[]), vec![7.0]);
    }

    /// Fewer distinct values than `k`: the reachable levels land exactly on the modes, so
    /// reconstruction is exact, and the unreachable surplus levels do not steal any point.
    #[test]
    fn fewer_distinct_values_than_k_is_exact() {
        let xs = [-1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0];
        let lv = lloyd(&xs, 8);
        for &x in &xs {
            assert_eq!(
                lv[assign(x, &lv)],
                x,
                "levels {lv:?} must reproduce {x} exactly"
            );
        }
    }

    /// `levels()[s]` and `decode(s)` are the same function — the emission stage's dot product and
    /// the decoder must not disagree.
    #[test]
    fn levels_agrees_with_decode() {
        let xs: Vec<f64> = (0..500).map(|i| (i as f64 * 0.017).sin() * 3.0).collect();
        let cb = Codebook::fit(&xs, 7, 5);
        let lv = cb.levels();
        assert_eq!(lv.len(), 35);
        for s in 0..35u16 {
            assert_eq!(
                lv[s as usize].to_bits(),
                cb.decode(s).to_bits(),
                "symbol {s}"
            );
        }
    }

    /// Every symbol an encode can produce is in range, and its decode is the pair it names.
    #[test]
    fn encode_symbols_are_in_alphabet() {
        let xs: Vec<f64> = (0..1000).map(|i| ((i * 37) % 101) as f64 - 50.0).collect();
        let cb = Codebook::k32x8(&xs);
        assert_eq!(cb.n_symbols(), 256);
        for &x in &xs {
            let s = cb.encode(x);
            assert!((s as usize) < 256);
            let (c1, c2) = (s as usize / 8, s as usize % 8);
            assert_eq!(
                cb.decode(s),
                cb.stage1_levels()[c1] + cb.stage2_levels()[c2]
            );
        }
    }

    #[test]
    #[should_panic(expected = "u16 symbol alphabet")]
    fn oversized_alphabet_is_rejected() {
        let _ = Codebook::fit(&[1.0, 2.0, 3.0], 512, 256);
    }

    #[test]
    #[should_panic(expected = "all-finite")]
    fn non_finite_input_is_rejected() {
        let _ = Codebook::fit(&[1.0, f64::NAN, 3.0], 4, 2);
    }
}
