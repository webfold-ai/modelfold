//! The **free-energy chart** — the per-face entropy decomposition of a series.
//!
//! `crate::train::evolve` defines the free energy `F = bits(M) + bits(D|M)` as one score; the per-face
//! decomposition is the chart we currently do not draw. Our benchmarks show the count fold wins
//! where the **residual** (B/U) face dominates (M5 demand +79%, maritime congestion +55%) and
//! loses where a face it ignores dominates (tides = seasonal; COVID = break). This module
//! computes, for one series, the four entropies and the dominant face — so plantfold can report
//! WHICH face to trust per series.
//!
//! The faces correspond to the trinity: [`Face::Seasonal`] = throne (B), [`Face::Residual`] = the
//! fold (B/U), [`Face::Break`] = the flaw (NB). The measurements live on the reader
//! ([`crate::cast::model::CastReader::bits_per_token`]); this module is the **classifier + report**,
//! a pure function of scalar inputs, fully decoupled from the model types — no maps, no sets, no
//! allocation beyond the one [`report`] line.

#![forbid(unsafe_code)]

use std::fmt;

/// The three faces of the count cell on a time series, as a verdict: which one dominates this
/// series' free energy and therefore which fold to trust.
///
/// Corresponds to the trinity — B (throne / seasonal), B/U (the fold / residual), NB (the flaw /
/// break). See [`chart`] for the calibration thresholds that select between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Face {
    /// Seasonal — the **throne (B)**: deterministic periodic structure (the climatology, the `1`).
    /// The face tides live on; a fold that ignores it loses there.
    Seasonal,
    /// Residual — the **fold (B/U)**: the irreducible, de-seasonalized increment. The count fold's
    /// home turf (M5 demand, maritime congestion).
    Residual,
    /// Break — the **flaw (NB)**: a regime shift / structural break (COVID onset, a decay ramp, a
    /// curtailment). A forecast that extrapolates through it is wrong until a face gates it.
    Break,
}

impl fmt::Display for Face {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Face::Seasonal => "Seasonal",
            Face::Residual => "Residual",
            Face::Break => "Break",
        })
    }
}

/// The free-energy chart of one series: the per-face measurements and the classifier verdict naming
/// which face dominates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chart {
    /// The decomposition's **variance-explained R²**, `1 − var(residual)/var(series)`, computed by
    /// the **caller** (which holds the residual and the raw series) and passed in. The Seasonal-face
    /// signal.
    ///
    /// **Not a bits-ratio.** An earlier revision defined this field as `1 − residual_bpt/total_bpt`
    /// — an entropy *ratio* in bits/token — and that metric was a lie. It inflates to ~0.8 even when
    /// the seasonal decomposition removed nothing, because mean-removal concentrates the codebook
    /// and so lowers the residual's *code* entropy without explaining any *variance*. It labelled
    /// COVID (a genuine regime break, no periods found) as Seasonal, which selected the wrong blend
    /// target downstream. R² fixes that: it falls to ~0 when the decomposition explains no variance,
    /// so COVID honestly classifies Break. The caller must compute it as `1 − var(residual)/var(series)`.
    pub seasonal_r2: f64,
    /// Bits/token of the de-seasonalized residual — what remains once the throne is subtracted.
    /// **Diagnostic only**; not used by the classifier. Supplied by the caller from
    /// [`CastReader::bits_per_token`](crate::cast::model::CastReader::bits_per_token).
    pub residual_bpt: f64,
    /// Bits/token of the raw series — the whole free energy `bits(M) + bits(D|M)` before any face
    /// is peeled off. **Diagnostic only**; not used by the classifier. Supplied by the caller.
    pub total_bpt: f64,
    /// `max window-NLL − train-mean-NLL`: the NB spike. The Break-face signal. Expressed in
    /// robust-σ units (the caller fits the gate against a robust, break-free train prefix; see
    /// [`chart`]).
    pub break_surprise: f64,
    /// The classifier verdict — which face dominates, and therefore which fold to trust.
    pub dominant: Face,
}

/// Classify the dominant face of a series from scalar measurements the caller (plantfold) gathers
/// from the reader. Pure arithmetic on those inputs; this holds no model state. Inputs are
/// defensively clamped — NaN and out-of-range values are read as `0.0` — so the function never
/// panics and never returns NaN.
///
/// # The metric
///
/// `seasonal_r2` is the decomposition's **variance-explained R²**, `1 − var(residual)/var(series)`,
/// computed by the caller (which holds both series) and passed in. It is **not** the bits-ratio
/// `1 − residual_bpt/total_bpt` — that ratio inflates to ~0.8 even when the seasonal decomposition
/// removed nothing (mean-removal concentrates the codebook, lowering the residual's *code* entropy
/// without explaining any *variance*), which mislabelled COVID as Seasonal and so selected the wrong
/// blend target downstream. R² falls to ~0 when the decomposition explains no variance, so the
/// Seasonal rule fires honestly. `residual_bpt` / `total_bpt` survive as diagnostics only.
///
/// # Calibration (the diagnostic's thresholds)
///
/// The verdict is decided in this order — the first rule that fires wins, because a regime shift
/// dwarfs any periodic structure riding beneath it:
///
/// 1. **Break** iff `break_surprise > 3.0 · train_nll_sigma` — a window whose NLL lands more than
///    `3σ` above the train mean is a regime shift (COVID, a curtailment ramp); the flaw dominates
///    and no seasonal or residual forecast is honest until it is gated. The `3σ` matches the
///    per-run BATADAL/TEP threshold (see [`crate::cast::regime`]).
/// 2. else **Seasonal** iff `seasonal_r2 > 0.6` — the throne (periodic climatology) explains more
///    than 60% of the series' variance, so the residual fold would be spending capacity re-learning
///    structure it should subtract; trust the seasonal face (tides).
/// 3. else **Residual** — the B/U fold is the right face; the count fold's home turf
///    (M5 demand, maritime congestion).
///
/// # Edge cases
///
/// * `seasonal_r2` is clamped to `[0, 1]`; a NaN is read as `0.0`.
/// * NaN or negative `residual_bpt` / `total_bpt` / `break_surprise` / `train_nll_sigma` are
///   clamped to `0.0` before any comparison.
/// * A clamped-to-`0` `seasonal_r2` falls through to [`Face::Residual`] (the home turf).
#[must_use]
pub fn chart(
    seasonal_r2: f64,
    residual_bpt: f64,
    total_bpt: f64,
    break_surprise: f64,
    train_nll_sigma: f64,
) -> Chart {
    // Defensive clamp — NaN / out-of-range inputs are read as 0.0 so no later step can yield NaN,
    // Inf, or a sign error. seasonal_r2 is a variance-explained R² ∈ [0,1] by definition; the
    // entropies, surprise, and σ are non-negative by definition.
    let seasonal_r2 = if seasonal_r2.is_finite() {
        seasonal_r2.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let residual_bpt = nonneg(residual_bpt);
    let total_bpt = nonneg(total_bpt);
    let break_surprise = nonneg(break_surprise);
    let train_nll_sigma = nonneg(train_nll_sigma);

    // Verdict — the first rule that fires wins (a break dwarfs any structure beneath it).
    let dominant = if break_surprise > 3.0 * train_nll_sigma {
        Face::Break
    } else if seasonal_r2 > 0.6 {
        Face::Seasonal
    } else {
        Face::Residual
    };

    Chart {
        seasonal_r2,
        residual_bpt,
        total_bpt,
        break_surprise,
        dominant,
    }
}

/// Read a scalar as a non-negative finite value: NaN / ±∞ / negatives collapse to `0.0`.
fn nonneg(x: f64) -> f64 {
    if x.is_finite() && x > 0.0 {
        x
    } else {
        0.0
    }
}

/// A one-line diagnostic for plantfold's stdout, e.g.
/// `faces: seasonal_r2=0.92 residual=0.40 bpt break=0.5σ → Seasonal`.
#[must_use]
pub fn report(c: &Chart) -> String {
    format!(
        "faces: seasonal_r2={:.2} residual={:.2} bpt break={:.1}σ → {}",
        c.seasonal_r2, c.residual_bpt, c.break_surprise, c.dominant
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// High R² → the throne explains most of the variance; verdict Seasonal.
    #[test]
    fn seasonal_dominates_when_throne_explains_most() {
        let c = chart(0.92, 0.4, 4.0, 0.5, 1.0);
        assert!((c.seasonal_r2 - 0.92).abs() < 1e-12, "r2={}", c.seasonal_r2);
        assert_eq!(c.dominant, Face::Seasonal);
    }

    /// Low R², no break → the B/U fold is the right face; verdict Residual.
    #[test]
    fn residual_dominates_when_throne_explains_little() {
        let c = chart(0.05, 3.8, 4.0, 0.5, 1.0);
        assert!((c.seasonal_r2 - 0.05).abs() < 1e-12, "r2={}", c.seasonal_r2);
        assert_eq!(c.dominant, Face::Residual);
    }

    /// A window NLL far past the train mean (8σ vs the 3σ gate) → the flaw dominates; verdict
    /// Break — even with a moderate R² that would otherwise say Seasonal.
    #[test]
    fn break_dominates_on_regime_shift() {
        let c = chart(0.5, 2.0, 4.0, 8.0, 1.0);
        assert_eq!(c.dominant, Face::Break);
    }

    /// COVID-shape: R²≈0 (the decomposition explained nothing), high break surprise → Break, NOT
    /// Seasonal. The case the old bits-ratio metric mislabelled (it read ~0.79 from a residual whose
    /// lower code entropy came from mean-removal, not from explained variance).
    #[test]
    fn covid_shape_is_break_not_seasonal() {
        let c = chart(0.0, 0.97, 4.54, 6.0, 1.0);
        assert!(c.seasonal_r2.abs() < 1e-12, "r2={}", c.seasonal_r2);
        assert_eq!(c.dominant, Face::Break);
    }

    /// A flat / empty series carries no information: no panic, no NaN, verdict Residual.
    #[test]
    fn zero_total_is_residual_not_nan() {
        let c = chart(0.0, 0.0, 0.0, 0.0, 1.0);
        assert!(c.seasonal_r2.is_finite());
        assert_eq!(c.seasonal_r2, 0.0);
        assert_eq!(c.dominant, Face::Residual);
    }

    /// `report` is a non-empty one-liner naming the dominant face.
    #[test]
    fn report_names_the_dominant_face() {
        let c = chart(0.92, 0.4, 4.0, 0.5, 1.0);
        let line = report(&c);
        assert!(!line.is_empty());
        assert!(line.contains("Seasonal"), "line={line}");
    }

    /// NaN inputs are clamped, never panic, never propagate NaN.
    #[test]
    fn nan_inputs_never_panic() {
        let c = chart(f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        assert_eq!(c.total_bpt, 0.0);
        assert_eq!(c.seasonal_r2, 0.0);
        assert!(report(&c).contains("Residual"));
    }

    /// `seasonal_r2` is clamped to `[0,1]`; overshoots and NaN both read as the nearest honest
    /// value, not as spurious evidence for the Seasonal face.
    #[test]
    fn seasonal_r2_is_clamped_to_unit_interval() {
        let over = chart(2.0, 0.0, 4.0, 0.0, 1.0);
        assert_eq!(over.seasonal_r2, 1.0);
        let under = chart(-1.0, 0.0, 4.0, 0.0, 1.0);
        assert_eq!(under.seasonal_r2, 0.0);
    }
}
