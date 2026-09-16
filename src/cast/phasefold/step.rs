//! One forecast step: the scalar [`DfStep`] with its diagnostics, the [`DfDist`] the
//! emission is a functional of, and the one interpolation rule every quantile is read
//! through. Cut verbatim from the pre-split `phasefold` monolith (`be30a64`).

// Nothing in this file's CODE names a sibling, but its doc comments link to `DirectFold`,
// `Read` and `TargetCoding`, and an intra-doc link resolves in the scope of the module it is
// written in. The glob is what keeps those links resolving where they did before the split.
#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------------------------
// One forecast step, with its diagnostics
// ---------------------------------------------------------------------------------------------

/// One direct prediction, with everything needed to tell a prediction from a shrug.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DfStep {
    /// The forecast in the series' own units (already anchored, under the residual codings).
    pub value: f64,
    /// What the ladder produced in coded space: a level, or a departure from the anchor.
    pub coded: f64,
    /// The anchor this step was added to: `0.0` under [`TargetCoding::Level`], the EMA level under
    /// [`TargetCoding::AnchorResidual`], the seasonal-naive forecast for this horizon under
    /// [`TargetCoding::SeasonalResidual`]. `value == anchor + coded` holds exactly, under every
    /// coding, so this field is what makes the fail-safe claim checkable: it is the value the step
    /// degrades to when the ladder contributes nothing. Computed from `context` alone.
    pub anchor: f64,
    /// Steps ahead, `1..=horizon`.
    pub horizon: usize,
    /// The phase bin of the *target* index.
    pub phase: usize,
    /// Observations in the primary `L0` cell. `0` is the diagnostic the n-gram head fails on.
    pub primary_count: u32,
    /// `1 − w₀`: the share of this forecast that did **not** come from the primary cell. `1.0`
    /// means the primary cell was empty and everything came from coarser keys. Report the mean of
    /// this before reporting an error number — this is the column that exposed the n-gram head.
    pub backoff: f64,
    /// The share that reached the unconditional series mean, `∏(1 − w_k)` over the levels that
    /// fired. The model's "I know nothing" weight.
    pub prior_weight: f64,
    /// Finest ladder level with a non-empty cell: `0` = full key … `4` = series mean only.
    pub level_used: u8,
}

// ---------------------------------------------------------------------------------------------
// One forecast step as a DISTRIBUTION, and the functionals read off it
// ---------------------------------------------------------------------------------------------

/// The conditional distribution the ladder produced for one step, plus the anchor it is shifted by.
///
/// This is the object the emission is a *function of*. `mean()` is the old emission, kept as a
/// control; `median()` is the L1-optimal estimate MASE asks for; `quantiles()` is what a CRPS or a
/// prediction interval reads.
///
/// # The interpolation, stated once and not tuned
///
/// The cell holds a categorical over `k` ordered levels — a discrete measure. Its exact inverse CDF
/// is a step function, so the exact median can only ever be one of `k` values, which quantises the
/// emission to the codebook grid and would confound "the median is worse" with "the grid is
/// coarse". So the discrete measure is read as a **piecewise-linear CDF through the code
/// midpoints**:
///
/// ```text
///   F(level[c]) = (Σ_{j<c} P(j)) + P(c)/2          — the knot for each code with mass
///   Q(q)        = linear interpolation in q between adjacent knots
///   Q(q)        = level of the first / last code with mass, outside the knot range
/// ```
///
/// The half-mass offset is what makes the knots the *centres* of each code's mass rather than its
/// leading or trailing edge; without it the readout is biased by half a bin at every quantile.
/// This is the standard midpoint-CDF (Hazen) plotting position, it is symmetric — `Q(q)` and
/// `Q(1 − q)` are reflections when the histogram is — and it degenerates correctly: with a single
/// occupied code every quantile is that code's level, and with `n_codes = 1` every quantile is the
/// same number for every `q`.
///
/// The choice was fixed **before** anything was measured, and no alternative (linear-in-CDF without
/// the half offset, nearest-code, level-midpoint) was tried afterwards. Trying interpolants until
/// one wins is the failure this crate exists to correct.
///
/// # The anchor
///
/// Under [`TargetCoding::AnchorResidual`] and [`TargetCoding::SeasonalResidual`] the distribution is
/// over **residuals**, so the emitted quantile is `anchor + residual_quantile`. Adding a constant is
/// a monotone map, so it commutes with every quantile: `Q_q(a + R) = a + Q_q(R)`. Under
/// [`TargetCoding::Level`] the anchor is `0.0` and the identity is trivial. All three are asserted.
#[derive(Debug, Clone)]
pub struct DfDist<'a> {
    pub(crate) step: DfStep,
    pub(crate) levels: &'a [f64],
    /// The blended categorical over `levels`, or `None` when the model folded no row at all.
    pub(crate) p: Option<Vec<f64>>,
    /// The scalar prior in coded space — what every readout falls through to when `p` is `None`.
    pub(crate) prior_coded: f64,
    /// The ladder's components, **coarse to fine** (`L3, L2, L1, L0`) — exactly the order and the
    /// weights [`DirectFold::blend`] applies. `(w, n, hist)`; an empty cell is `(0.0, 0.0, &[])`
    /// and is skipped, matching `blend`'s `continue`. Populated only when the distribution is.
    pub(crate) comp: [(f64, f64, &'a [u32]); 4],
    /// The `L4` unconditional histogram and its count — the component `blend` starts from.
    pub(crate) prior_hist: &'a [u64],
    pub(crate) prior_n: f64,
}

/// The interpolation rule, in one place: the **midpoint-CDF (Hazen)** inverse of a categorical
/// over `levels`, given unnormalised masses and their total.
///
/// `mass(c)` is code `c`'s unnormalised mass and `total` their sum, so the same code serves a
/// blended `f64` vector (`total = 1.0`, and `x / 1.0` is exact) and a raw integer cell histogram
/// (`total = n`) without allocating a normalised copy of either.
///
/// Returns `None` only when no code carries mass, which is the caller's decision to make.
fn hazen_quantile(
    k: usize,
    mass: impl Fn(usize) -> f64,
    total: f64,
    levels: &[f64],
    q: f64,
) -> Option<f64> {
    let mut cum = 0.0f64;
    let mut prev: Option<(f64, f64)> = None; // (F at knot, level at knot)
    for c in 0..k {
        let pc = mass(c) / total;
        if pc <= 0.0 {
            continue;
        }
        let f = cum + 0.5 * pc;
        let lv = levels[c];
        if q <= f {
            return Some(match prev {
                // Below the first knot: the bottom occupied level, flat.
                None => lv,
                // `f > fp` strictly whenever both codes carry positive mass.
                Some((fp, lp)) => {
                    let t = if f > fp { (q - fp) / (f - fp) } else { 0.0 };
                    lp + t * (lv - lp)
                }
            });
        }
        prev = Some((f, lv));
        cum += pc;
    }
    // Above the last knot: the top occupied level. (Also the single-code case.)
    prev.map(|(_, lv)| lv)
}

impl DfDist<'_> {
    /// The scalar step and its diagnostics — `value`, `anchor`, `backoff`, `primary_count`, …
    #[inline]
    #[must_use]
    pub fn step(&self) -> DfStep {
        self.step
    }

    /// The ladder's own components, **coarse to fine** — `(w, n, hist)` per level, an empty cell
    /// being `(0.0, 0.0, &[])`. Slot `3` is `L0`, the primary cell. Exposed so a harness can read
    /// the statistic a [`Read`] weights by — in particular `hist.iter().filter(|&&c| c > 0).count()`
    /// is the distinct-continuation count `D` that [`Read::BuAdditive`] divides by — without
    /// re-deriving the addressing.
    #[inline]
    #[must_use]
    pub fn components(&self) -> &[(f64, f64, &[u32]); 4] {
        &self.comp
    }

    /// What this step is shifted by: `0.0`, the EMA level, or the seasonal-naive value.
    #[inline]
    #[must_use]
    pub fn anchor(&self) -> f64 {
        self.step.anchor
    }

    /// Steps ahead, `1..=horizon`.
    #[inline]
    #[must_use]
    pub fn horizon(&self) -> usize {
        self.step.horizon
    }

    /// **The emission this crate has always made**: `anchor +` the ladder blend of *exact* cell
    /// means. Bit-for-bit what [`DirectFold::forecast`] returns, and the L2-optimal point estimate.
    ///
    /// It is computed from the retained `(sum, count)` pair, not from the histogram, so it carries
    /// no codebook quantisation at all. That is deliberate: it is the control.
    #[inline]
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.step.value
    }

    /// The same functional — the mean — read off the **histogram**: `anchor + Σ P(c)·level(c)`.
    ///
    /// The instrument that separates the two things a median-vs-mean comparison could be measuring.
    /// `dist_mean` differs from [`DfDist::mean`] by codebook quantisation and by *nothing else*, so
    /// if `dist_mean` scores like `mean` then quantisation is not what a median-vs-mean gap is made
    /// of. Report it beside them.
    #[must_use]
    pub fn dist_mean(&self) -> f64 {
        match &self.p {
            None => self.step.anchor + self.prior_coded,
            Some(p) => {
                let mut s = 0.0;
                for (pc, lv) in p.iter().zip(self.levels) {
                    s += pc * lv;
                }
                self.step.anchor + s
            }
        }
    }

    /// Quantile `0.5` — the **L1-optimal** point estimate, which is the functional MASE's numerator
    /// is minimised by.
    #[inline]
    #[must_use]
    pub fn median(&self) -> f64 {
        self.quantile(0.5)
    }

    /// Quantile `q ∈ [0, 1]` of the emission, anchor included.
    ///
    /// # Panics
    /// If `q` is not a finite value in `[0, 1]`.
    #[must_use]
    pub fn quantile(&self, q: f64) -> f64 {
        assert!(
            q.is_finite() && (0.0..=1.0).contains(&q),
            "DfDist::quantile: q must be a finite value in [0, 1], got {q}"
        );
        self.step.anchor + self.coded_quantile(q)
    }

    /// [`DfDist::quantile`] at several levels at once, in the order given. The natural input to a
    /// CRPS estimator or a prediction-interval emitter.
    #[must_use]
    pub fn quantiles(&self, qs: &[f64]) -> Vec<f64> {
        qs.iter().map(|&q| self.quantile(q)).collect()
    }

    /// The blended categorical over [`DfDist::levels`], or `None` when the model folded no row and
    /// there is no distribution to report.
    #[inline]
    #[must_use]
    pub fn probs(&self) -> Option<&[f64]> {
        self.p.as_deref()
    }

    /// The codebook levels this distribution is over — non-decreasing, in coded space.
    #[inline]
    #[must_use]
    pub fn levels(&self) -> &[f64] {
        self.levels
    }

    /// The quantile in **coded** space, before the anchor is added. Knots at the midpoint of each
    /// occupied code's mass; the blended vector is already normalised, so `total = 1.0`.
    fn coded_quantile(&self, q: f64) -> f64 {
        let Some(p) = &self.p else {
            // No distribution at all — the same shrug the scalar ladder makes.
            return self.prior_coded;
        };
        // `None` means every probability was zero — impossible for a blended distribution, whose
        // components are normalised, but a caller could reach it with an all-zero histogram.
        hazen_quantile(p.len(), |c| p[c], 1.0, self.levels, q).unwrap_or(self.prior_coded)
    }

    /// The same quantile, with the ladder applied to the **estimate** instead of to the measure.
    ///
    /// # Why this exists
    ///
    /// [`DfDist::quantile`] reads `q` off the blended categorical `P = Σ_l w_l · P_l`. That is the
    /// honest quantile *of the emitted distribution*, and it is what a CRPS or a prediction
    /// interval must use. It is **not**, however, a shrinkage estimate of the conditional
    /// quantile, and the difference is not a detail:
    ///
    /// * The ladder is a shrinkage device. Its weights `w_l = n_l / (n_l + α)` say *how much of
    ///   the finest key's estimate to trust against the coarser key's*. That reading is exact for
    ///   the mean and only for the mean, because `P ↦ Σ P(c)·level(c)` is linear:
    ///   `mean(Σ w_l P_l) = Σ w_l mean(P_l)`. Blending the measure IS blending the estimate.
    /// * No other functional commutes. For the median, blending the measure produces the median of
    ///   a **pooled heterogeneous population** — the coarse levels pool regimes the fine key
    ///   separates — and the median of a pool is a *selection*, not an average: where the pool is
    ///   broad or multi-modal it sits inside one mode and is insensitive to the rest of the mass,
    ///   and an ε change in the weights can move it by the whole inter-mode gap. So the L1
    ///   argument, which is about *the conditional law*, is not actually being applied to an
    ///   estimate of the conditional law at all.
    ///
    /// So: run the ladder's own recursion, unchanged and with its own weights, over each level's
    /// own quantile.
    ///
    /// ```text
    ///   est ← Q_q(L4 prior histogram)
    ///   for l in L3, L2, L1, L0:  if n_l > 0 { w = n_l/(n_l+α);  est ← w·Q_q(P_l) + (1−w)·est }
    /// ```
    ///
    /// This introduces **no threshold, no new parameter and no per-dataset rule**. It is the same
    /// estimator class as the mean — the identical recursion with the identical weights — with the
    /// per-level functional changed from `mean` to `Q_q`. At `q`→mean it *is* [`DfDist::dist_mean`]
    /// up to the order of the floating-point sum. It degenerates correctly: with one non-empty
    /// level it is that level's own quantile, and with `w₀ → 1` (a well-populated primary cell) it
    /// is the primary cell's own quantile, which is exactly the regime where the L1 argument holds.
    ///
    /// Like every other readout here it is a function of the integer ledger and the frozen
    /// alphabet alone, so it survives merge and unlearn bit for bit.
    ///
    /// # Panics
    /// If `q` is not a finite value in `[0, 1]`.
    #[must_use]
    pub fn shrunk_quantile(&self, q: f64) -> f64 {
        assert!(
            q.is_finite() && (0.0..=1.0).contains(&q),
            "DfDist::shrunk_quantile: q must be a finite value in [0, 1], got {q}"
        );
        self.step.anchor + self.shrunk_coded_quantile(q)
    }

    /// [`DfDist::shrunk_quantile`] at `0.5` — the readout [`Readout::ShrunkMedian`] selects.
    #[inline]
    #[must_use]
    pub fn shrunk_median(&self) -> f64 {
        self.shrunk_quantile(0.5)
    }

    /// The ladder recursion of [`DfDist::shrunk_quantile`], in coded space.
    fn shrunk_coded_quantile(&self, q: f64) -> f64 {
        if self.p.is_none() {
            // Nothing was ever folded — the same shrug every other readout makes.
            return self.prior_coded;
        }
        let k = self.levels.len();
        let mut est = hazen_quantile(
            k,
            |c| self.prior_hist[c] as f64,
            self.prior_n,
            self.levels,
            q,
        )
        .unwrap_or(self.prior_coded);
        for &(w, n, hist) in &self.comp {
            if w <= 0.0 {
                continue;
            }
            let Some(qc) = hazen_quantile(k, |c| f64::from(hist[c]), n, self.levels, q) else {
                continue;
            };
            est = w * qc + (1.0 - w) * est;
        }
        est
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The blended categorical is a probability vector, and its own mean tracks the exact scalar
    /// mean up to codebook quantisation. If this drifted, the histogram would not be a picture of
    /// the same cell the scalar pair summarises.
    #[test]
    fn the_blended_distribution_is_a_probability_vector_around_the_scalar_mean() {
        let xs: Vec<f64> = (0..900)
            .map(|i| ((i % 24) as f64 * 0.7).sin() * 5.0 + 20.0 + i as f64 * 0.003)
            .collect();
        let m = DirectFold::fit(&xs, 24, DfConfig::default());
        let lv = m.codebook().levels();
        let spread = lv[lv.len() - 1] - lv[0];
        for d in m.forecast_dist(&xs, 48) {
            let p = d.probs().expect("a fitted model has a distribution");
            assert_eq!(p.len(), m.codebook().len());
            assert!(p.iter().all(|&x| x >= 0.0), "a negative probability: {p:?}");
            assert!(
                (p.iter().sum::<f64>() - 1.0).abs() < 1e-12,
                "mass {}",
                p.iter().sum::<f64>()
            );
            // one code width is the quantisation floor; the alphabet's whole spread is a generous
            // bound on it, and this is a sanity check, not a calibration.
            assert!(
                (d.dist_mean() - d.mean()).abs() <= spread,
                "dist_mean {} vs mean {}",
                d.dist_mean(),
                d.mean()
            );
        }
    }

    /// Quantiles are non-decreasing in `q`, `q = 0.5` *is* `median()`, and every readout lies
    /// inside the codebook's own range once the anchor is removed. All three are properties of the
    /// interpolation rule rather than of the data.
    #[test]
    fn quantiles_are_monotone_and_stay_inside_the_alphabet() {
        let xs: Vec<f64> = (0..900)
            .map(|i| ((i % 24) as f64 * 0.7).sin() * 5.0 + 20.0)
            .collect();
        let qs: Vec<f64> = (0..=20).map(|i| i as f64 / 20.0).collect();
        for target in FIXED_CODINGS {
            let m = DirectFold::fit(
                &xs,
                24,
                DfConfig {
                    target,
                    ..DfConfig::default()
                },
            );
            let lv = m.codebook().levels();
            let (lo, hi) = (lv[0], lv[lv.len() - 1]);
            for d in m.forecast_dist(&xs, 48) {
                let q = d.quantiles(&qs);
                assert!(
                    q.windows(2).all(|w| w[0] <= w[1]),
                    "{target:?}: quantiles are not monotone: {q:?}"
                );
                assert_eq!(
                    q[10].to_bits(),
                    d.median().to_bits(),
                    "{target:?}: q=0.5 != median()"
                );
                for (qi, v) in q.iter().enumerate() {
                    let coded = v - d.anchor();
                    assert!(
                        coded >= lo - 1e-9 && coded <= hi + 1e-9,
                        "{target:?}: q{} coded {coded} outside [{lo}, {hi}]",
                        qs[qi]
                    );
                }
            }
        }
    }

    /// **The off-by-one this test exists to catch.** The cell distribution is over residuals, so
    /// every emitted quantile must be `anchor + residual_quantile`. Shifting a series by a constant
    /// shifts every emitted quantile by that constant; under the residual codings the residual
    /// quantile itself must not move at all, because the anchor carried the whole shift.
    #[test]
    fn the_anchor_shifts_every_quantile_and_nothing_else() {
        let xs: Vec<f64> = (0..900)
            .map(|i| ((i % 24) as f64 * 0.7).sin() * 5.0 + 20.0)
            .collect();
        let shift = 137.5;
        let ys: Vec<f64> = xs.iter().map(|x| x + shift).collect();
        let qs = [0.05, 0.25, 0.5, 0.75, 0.95];
        for target in FIXED_CODINGS {
            let cfg = DfConfig {
                target,
                ..DfConfig::default()
            };
            let a = DirectFold::fit(&xs, 24, cfg);
            let b = DirectFold::fit(&ys, 24, cfg);
            let qa = a.forecast_quantiles(&xs, 48, &qs);
            let qb = b.forecast_quantiles(&ys, 48, &qs);
            for (ra, rb) in qa.iter().zip(&qb) {
                for (va, vb) in ra.iter().zip(rb) {
                    assert!(
                        (vb - va - shift).abs() < 1e-6,
                        "{target:?}: quantile did not follow the level shift: {va} -> {vb}"
                    );
                }
            }
            if target != TargetCoding::Level {
                for (da, db) in a
                    .forecast_dist(&xs, 48)
                    .iter()
                    .zip(b.forecast_dist(&ys, 48).iter())
                {
                    for &q in &qs {
                        let ca = da.quantile(q) - da.anchor();
                        let cb = db.quantile(q) - db.anchor();
                        assert!(
                            (ca - cb).abs() < 1e-6,
                            "{target:?}: residual quantile moved with the level: {ca} vs {cb}"
                        );
                    }
                }
            }
        }
    }

    /// A one-code alphabet is a point mass: every quantile is the same number. The ablation that
    /// shows the quantile spread comes from the histogram and from nothing else.
    #[test]
    fn a_single_code_makes_every_quantile_the_same_number() {
        let xs: Vec<f64> = (0..600)
            .map(|i| ((i % 24) as f64 * 0.7).sin() * 5.0 + 20.0)
            .collect();
        let m = DirectFold::fit(
            &xs,
            24,
            DfConfig {
                n_codes: 1,
                ..DfConfig::default()
            },
        );
        assert_eq!(m.codebook().len(), 1);
        for d in m.forecast_dist(&xs, 48) {
            let q = d.quantiles(&[0.0, 0.1, 0.5, 0.9, 1.0]);
            assert!(
                q.windows(2).all(|w| w[0].to_bits() == w[1].to_bits()),
                "{q:?}"
            );
        }
    }
}
