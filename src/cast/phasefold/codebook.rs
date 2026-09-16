//! The frozen alphabet over the coded target. Cut verbatim from the pre-split `phasefold` monolith (`be30a64`).

use super::*;

/// A frozen alphabet over the **coded target**: `k` ordered levels and the `k − 1` cuts that
/// assign a value to one of them.
///
/// # How it is fit, and why equal-mass
///
/// The cuts are the empirical `i/k` quantiles of a strided sample of the training rows, and
/// `levels[c]` is the **centroid** of the sampled values that landed in code `c` — quantile init
/// plus one Lloyd step, which is exactly [`boostfold::quant::fit`](../../boostfold)'s
/// initialisation and this crate's own tokenizer recipe.
///
/// Equal-*mass* rather than equal-*width* is forced, independently of [`DfConfig::binning`], and
/// this is a derivation rather than a knob: the coded target under the residual codings is a spike
/// at zero plus tails (on `solar` the night hours *are* the spike), and equal-width bins would put
/// essentially all the mass in one code. A quantile readout off a one-code histogram has no
/// resolution at all, so equal-width codes would not measure the hypothesis, they would erase it.
///
/// An empty code — which happens whenever the marginal has an atom, since duplicate quantiles
/// collapse cuts — takes its lower cut as its level. That keeps `levels` non-decreasing, which
/// [`CodeBook::fit`] asserts, and which every quantile readout depends on.
#[derive(Debug, Clone, PartialEq)]
pub struct CodeBook {
    /// `k − 1` interior cut points, non-decreasing.
    pub(crate) edges: Vec<f64>,
    /// `k` representative levels, non-decreasing.
    pub(crate) levels: Vec<f64>,
}

impl CodeBook {
    /// Fit `k` codes to `sample`. An empty sample yields the single level `0.0` — the correction
    /// that leaves the anchor untouched, matching the empty-history prior in [`DirectFold::fit`].
    pub(crate) fn fit(sample: &[f64], k: usize) -> CodeBook {
        assert!(k >= 1, "CodeBook::fit: k must be >= 1");
        if sample.is_empty() {
            return CodeBook {
                edges: Vec::new(),
                levels: vec![0.0; 1],
            };
        }
        if k == 1 {
            let m = sample.iter().sum::<f64>() / sample.len() as f64;
            return CodeBook {
                edges: Vec::new(),
                levels: vec![m],
            };
        }
        let edges = edges(sample, k, Binning::Quantile);
        let mut sum = vec![0.0f64; k];
        let mut cnt = vec![0u64; k];
        for &y in sample {
            let c = bin(y, &edges);
            sum[c] += y;
            cnt[c] += 1;
        }
        let lo = sample.iter().copied().fold(f64::INFINITY, f64::min);
        // The running max is a repair for FLOAT NOISE, not a modelling choice. A centroid is
        // mathematically confined to its own bin's half-open interval, so raw centroids are
        // non-decreasing by construction; but `sum / cnt` over tens of thousands of values carries
        // an absolute error of order `n · eps · Σ|x|`, and when two adjacent codes straddle a
        // near-tie in the marginal (a periodic series revisits the same value every season) that
        // error can exceed the true gap and invert the pair. Clamping is the projection onto the
        // monotone cone: it is the identity wherever the arithmetic was exact, and every quantile
        // readout depends on the order being real.
        let mut prev = f64::NEG_INFINITY;
        let levels: Vec<f64> = (0..k)
            .map(|c| {
                let raw = if cnt[c] > 0 {
                    sum[c] / cnt[c] as f64
                } else if c == 0 {
                    lo
                } else {
                    edges[c - 1]
                };
                let v = if raw < prev { prev } else { raw };
                prev = v;
                v
            })
            .collect();
        assert!(
            levels.windows(2).all(|w| w[0] <= w[1]),
            "CodeBook: levels are not non-decreasing: {levels:?}"
        );
        CodeBook { edges, levels }
    }

    /// The same alphabet on the **universal grid**: equiprobable bins of the standard normal,
    /// mapped through this sample's own `(mean, sd)`.
    ///
    /// The levels are the exact truncated-normal conditional means rather than the observed bin
    /// centroids, because a centroid is a property of *this* series and the whole point of the
    /// grid is that it is not. Readout is still in the target's units — the scale is local, the
    /// grid is shared. See `modelfold/UNIVERSAL.md`.
    pub(crate) fn universal(sample: &[f64], k: usize) -> CodeBook {
        assert!(k >= 1, "CodeBook::universal: k must be >= 1");
        if sample.is_empty() {
            return CodeBook {
                edges: Vec::new(),
                levels: vec![0.0; 1],
            };
        }
        if k == 1 {
            let m = sample.iter().sum::<f64>() / sample.len() as f64;
            return CodeBook {
                edges: Vec::new(),
                levels: vec![m],
            };
        }
        let (mu, sd) = mean_sd(sample);
        let edges: Vec<f64> = univ_edges(k).into_iter().map(|z| mu + sd * z).collect();
        let levels: Vec<f64> = univ_levels(k).into_iter().map(|z| mu + sd * z).collect();
        assert!(
            levels.windows(2).all(|w| w[0] <= w[1]),
            "CodeBook::universal: levels are not non-decreasing: {levels:?}"
        );
        CodeBook { edges, levels }
    }

    /// The code a coded-space value belongs to. Same tie rule as every other axis in this module:
    /// the number of cuts `<= y`, so ties go to the upper code.
    #[inline]
    pub(crate) fn code(&self, y: f64) -> usize {
        bin(y, &self.edges)
    }

    /// The `k` levels, non-decreasing. `levels()[c]` is what code `c` reads out as.
    #[inline]
    #[must_use]
    pub fn levels(&self) -> &[f64] {
        &self.levels
    }

    /// `k`, the alphabet size actually in force. Equals `cfg.n_codes` except on an unfittable
    /// (empty-sample) history, where it is `1`.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.levels.len()
    }

    /// Whether the alphabet is empty. It never is — `fit` always produces at least one level.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The codebook is an ordered alphabet or the quantile readout is meaningless. Includes the
    /// degenerate marginals — a constant series, and intermittent counts with an atom at zero —
    /// which are exactly where duplicate quantile cuts collapse codes.
    #[test]
    fn codebook_levels_are_non_decreasing_even_on_degenerate_marginals() {
        let cases: Vec<Vec<f64>> = vec![
            (0..600).map(|_| 4.0).collect(),
            (0..600)
                .map(|i| if i % 13 == 0 { 4.0 } else { 0.0 })
                .collect(),
            (0..600).map(|i| 100.0 + 2.0 * i as f64).collect(),
            (0..600)
                .map(|i| ((i % 24) as f64 * 0.7).sin() * 5.0)
                .collect(),
        ];
        for xs in &cases {
            for target in FIXED_CODINGS {
                let m = DirectFold::fit(
                    xs,
                    24,
                    DfConfig {
                        target,
                        ..DfConfig::default()
                    },
                );
                let lv = m.codebook().levels();
                assert_eq!(lv.len(), 32);
                assert!(lv.windows(2).all(|w| w[0] <= w[1]), "{target:?}: {lv:?}");
                assert!(lv.iter().all(|v| v.is_finite()), "{target:?}: {lv:?}");
            }
        }
    }
}
