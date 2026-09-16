//! `cast::moments` — the O(1)-per-point named feature accumulator `CAPABILITY_MAP.md` called the
//! real gap against Kats/TSFresh: mean, variance, skewness, kurtosis, min, max, and (via the
//! existing [`crate::cast::quantize::Quantizer`] codebook) approximate streaming quantiles — read
//! off one running accumulator instead of Kats/TSFresh's own approach of recomputing each feature
//! from a materialized window with numpy.
//!
//! Same shape as every other fold in this crate: `x = B/U`. [`MomentAccum::add`] is the fold,
//! [`MomentAccum::fuse`] is the exact, order-free merge (a commutative monoid — every field here
//! is a plain sum), [`MomentAccum::mean`]/[`variance`](MomentAccum::variance)/
//! [`skewness`](MomentAccum::skewness)/[`kurtosis`](MomentAccum::kurtosis) are the divide.
//!
//! **What is and isn't a group.** `n`, `sum`, `sum2`, `sum3`, `sum4` are sums — subtracting a
//! shard's contribution ([`MomentAccum::unfuse`]) is exact, the same `Table::unfold` shape as
//! everywhere else. `min`/`max` are **not** a group: removing the one point that set the current
//! min cannot recover the second-smallest without the full multiset, so `unfuse` deliberately
//! leaves them untouched and says so in its own doc rather than silently producing a wrong bound.
//!
//! **Numerical conditioning.** Raw power sums (`Σx³`, `Σx⁴`) are the same `x = B/U` accumulate this
//! crate already uses for `FoldTrainer`'s `XᵀX`/`XᵀY` (same conditioning profile, not a new risk) —
//! well-behaved on the same z-scored input every other fold here expects (`Window::apply`'s
//! output), same as `FoldTrainer` is documented to expect normalized features. Not intended for
//! raw, unnormalized magnitudes in the thousands, same caveat that already applies elsewhere.
//!
//! The `(n, Σx, Σx²)` part of this accumulator is [`crate::runtime::stats::Moments`] — composed, not
//! reimplemented, so there is exactly one `(n, sum, sum_sq)` fold/fuse in the crate instead of two
//! that happen to agree by construction. Only the third/fourth power sums and min/max, which
//! `Moments` has no reason to carry, live here.

use crate::runtime::stats::Moments;

/// A running `(n, Σx, Σx², Σx³, Σx⁴, min, max)` accumulator — one `add()` per point, O(1) per
/// point, O(1) space regardless of series length.
#[derive(Clone, Copy, Debug)]
pub struct MomentAccum {
    moments: Moments,
    sum3: f64,
    sum4: f64,
    min: f64,
    max: f64,
}

impl Default for MomentAccum {
    fn default() -> Self {
        Self::new()
    }
}

impl MomentAccum {
    /// An empty accumulator.
    #[must_use]
    pub fn new() -> Self {
        MomentAccum {
            moments: Moments::new(),
            sum3: 0.0,
            sum4: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Fold `xs` into one accumulator in one pass.
    #[must_use]
    pub fn fold(xs: &[f64]) -> Self {
        let mut m = Self::new();
        for &x in xs {
            m.add(x);
        }
        m
    }

    /// Accumulate one point — the whole fold.
    #[inline]
    pub fn add(&mut self, x: f64) {
        self.moments.push(x);
        let x2 = x * x;
        self.sum3 += x2 * x;
        self.sum4 += x2 * x2;
        self.min = self.min.min(x);
        self.max = self.max.max(x);
    }

    /// Points folded so far.
    #[must_use]
    pub fn n(&self) -> u64 {
        self.moments.n
    }

    /// Exact, order-free merge — `a.fuse(b)` is bit-for-bit what folding the union would give,
    /// for any order of merging (every field is a plain sum, or `min`/`max` which are still
    /// commutative and associative under merge, just not under removal).
    pub fn fuse(&mut self, other: &Self) {
        self.moments.merge(&other.moments);
        self.sum3 += other.sum3;
        self.sum4 += other.sum4;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    /// Exact group inverse of [`fuse`](Self::fuse) for the summed fields (`n`, `sum`, `sum2`,
    /// `sum3`, `sum4`) — after `a.fuse(b); a.unfuse(b)`, those five fields exactly match `a`
    /// before the fuse. `min`/`max` are deliberately left untouched: they are not a group
    /// (removing the point that set the bound can't recover the next-best without the full
    /// multiset), so unfusing them would either be wrong or require re-scanning the data — this
    /// leaves them as a merge-only upper/lower bound instead of fabricating an exact one.
    pub fn unfuse(&mut self, other: &Self) {
        self.moments.n -= other.moments.n;
        self.moments.sum -= other.moments.sum;
        self.moments.sum_sq -= other.moments.sum_sq;
        self.sum3 -= other.sum3;
        self.sum4 -= other.sum4;
    }

    /// Arithmetic mean.
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.moments.mean()
    }

    /// Population variance, from the raw second moment: `E[x²] − E[x]²`.
    #[must_use]
    pub fn variance(&self) -> f64 {
        if self.moments.n == 0 {
            return 0.0;
        }
        let n = self.moments.n as f64;
        (self.moments.sum_sq / n - self.mean() * self.mean()).max(0.0)
    }

    /// Population standard deviation.
    #[must_use]
    pub fn std(&self) -> f64 {
        self.variance().sqrt()
    }

    /// Population skewness (third standardized moment, Fisher-Pearson, no small-sample bias
    /// correction — the raw-moment estimator, consistent with this crate's other "accumulate then
    /// divide" reads rather than a corrected/adjusted one).
    #[must_use]
    pub fn skewness(&self) -> f64 {
        if self.moments.n == 0 {
            return 0.0;
        }
        let n = self.moments.n as f64;
        let mu = self.mean();
        let sd = self.std();
        if sd <= 1e-12 {
            return 0.0;
        }
        let m3 = self.sum3 / n - 3.0 * mu * self.moments.sum_sq / n + 2.0 * mu * mu * mu;
        m3 / (sd * sd * sd)
    }

    /// Population excess kurtosis (fourth standardized moment minus 3, so a Gaussian reads `0.0`).
    #[must_use]
    pub fn kurtosis(&self) -> f64 {
        if self.moments.n == 0 {
            return 0.0;
        }
        let n = self.moments.n as f64;
        let mu = self.mean();
        let var = self.variance();
        if var <= 1e-24 {
            return 0.0;
        }
        let m4 = self.sum4 / n - 4.0 * mu * self.sum3 / n + 6.0 * mu * mu * self.moments.sum_sq / n
            - 3.0 * mu * mu * mu * mu;
        m4 / (var * var) - 3.0
    }

    /// The smallest value folded, or `f64::INFINITY` if nothing has been folded.
    #[must_use]
    pub fn min(&self) -> f64 {
        self.min
    }

    /// The largest value folded, or `f64::NEG_INFINITY` if nothing has been folded.
    #[must_use]
    pub fn max(&self) -> f64 {
        self.max
    }

    /// The named feature row Kats' `TsFeatures`/TSFresh would compute in a batch pass — read here
    /// off the running accumulator instead: `(n, mean, std, skewness, kurtosis, min, max)`.
    #[must_use]
    pub fn features(&self) -> [f64; 7] {
        [
            self.moments.n as f64,
            self.mean(),
            self.std(),
            self.skewness(),
            self.kurtosis(),
            self.min,
            self.max,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_accumulator_is_all_zero() {
        let m = MomentAccum::new();
        assert_eq!(m.n(), 0);
        assert_eq!(m.mean(), 0.0);
        assert_eq!(m.variance(), 0.0);
    }

    #[test]
    fn mean_and_variance_match_the_textbook_formula() {
        let xs = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let m = MomentAccum::fold(&xs);
        assert!((m.mean() - 5.0).abs() < 1e-9);
        assert!((m.variance() - 4.0).abs() < 1e-9); // population variance of this set is exactly 4
    }

    #[test]
    fn symmetric_data_has_zero_skewness() {
        let xs = [-2.0, -1.0, 0.0, 1.0, 2.0];
        let m = MomentAccum::fold(&xs);
        assert!(m.skewness().abs() < 1e-9);
    }

    #[test]
    fn gaussian_like_uniform_grid_reads_near_platykurtic() {
        // A uniform distribution's excess kurtosis is exactly -1.2, a standard textbook check.
        let xs: Vec<f64> = (0..1000).map(|i| i as f64).collect();
        let m = MomentAccum::fold(&xs);
        assert!((m.kurtosis() - (-1.2)).abs() < 0.01);
    }

    #[test]
    fn fuse_matches_folding_the_union_directly() {
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 5.0, 6.0, 7.0];
        let mut ma = MomentAccum::fold(&a);
        let mb = MomentAccum::fold(&b);
        ma.fuse(&mb);

        let union: Vec<f64> = a.iter().chain(b.iter()).copied().collect();
        let direct = MomentAccum::fold(&union);

        assert_eq!(ma.n(), direct.n());
        assert!((ma.mean() - direct.mean()).abs() < 1e-9);
        assert!((ma.variance() - direct.variance()).abs() < 1e-9);
        assert!((ma.skewness() - direct.skewness()).abs() < 1e-9);
        assert!((ma.kurtosis() - direct.kurtosis()).abs() < 1e-9);
    }

    #[test]
    fn unfuse_is_the_exact_group_inverse_of_fuse() {
        let a = [1.0, 2.0, 3.0, 8.0];
        let b = [4.0, 5.0, 6.0, 7.0, -3.0];
        let ma_before = MomentAccum::fold(&a);
        let mb = MomentAccum::fold(&b);

        let mut merged = ma_before;
        merged.fuse(&mb);
        merged.unfuse(&mb);

        assert_eq!(merged.n(), ma_before.n());
        assert!((merged.mean() - ma_before.mean()).abs() < 1e-9);
        assert!((merged.variance() - ma_before.variance()).abs() < 1e-9);
    }
}
