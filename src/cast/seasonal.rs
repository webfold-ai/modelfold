//! The **throne face** — the seasonal/regime periodicity of a series, read as a closed form.
//!
//! One of the three faces of the count cell on a time series (`NeuralPrimitives.model_is_three_faces`):
//! the **B / throne** face is the deterministic periodic structure (the `1`, the seasonal
//! climatology), which the B/U residual fold should NOT spend capacity learning. Extract it,
//! subtract it, fold the residual ([`crate::cast::regime`] gates the NB breaks).
//!
//! This is the extraction `plantfold` was missing — it folded the RAW series and used `genome.hist`
//! as a crude period, losing wherever the throne face dominates (tide gauges, seasonal control:
//! 2.4× to seasonal-naive because the true M-tide period was never pulled out). [`decompose`]
//! splits the series into `climatology + seasonal + residual`; the rewire folds only the
//! `residual`.
//!
//! Periods are **fractional** (`f64`): the periodogram evaluates the autocorrelation at fractional
//! lags by linear interpolation of the series, so the M2 tide (12.42 h) is recovered exactly
//! rather than smeared into the integer bin 12 or 24. Reuses
//! [`crate::cast::metrics::seasonality_for_freq`] (gluonts-exact period for a known freq) as a
//! seed for the hinted case; the fractional search then refines around it. No maps — the
//! periodogram and phase-binning are pure index arithmetic (Axiom XVII: no `std::collections`,
//! no reinvention).

#![allow(missing_docs)]

use crate::cast::metrics::seasonality_for_freq;

/// The closed-form seasonal split of a series into its level, its periodic (throne) component,
/// and the B/U residual the count fold learns.
///
/// * `climatology` — the train mean, the level the seasonal oscillates around.
/// * `periods` — the dominant periods found, in samples (fractional), ascending; empty when the
///   series is too short, constant, or carries no periodicity above the autocorrelation floor.
/// * `seasonal` — length `n`: the periodic component, the sum of one tiled phase profile per
///   period.
/// * `residual` — length `n`: `series − climatology − seasonal`; what the B/U fold sees.
#[derive(Clone, Debug, PartialEq)]
pub struct Decomposition {
    pub climatology: f64,
    pub periods: Vec<f64>,
    pub seasonal: Vec<f64>,
    pub residual: Vec<f64>,
}

/// Autocorrelation floor below which a candidate lag is treated as noise rather than a real
/// periodicity. A clean period in a finite window lands well above `1/e ≈ 0.37` on its own lag;
/// `0.3` keeps borderline-but-real M-tides (≈0.35 on short windows) while excluding the slow
/// monotone tail a trend prints across every small lag.
const PERIOD_THRESHOLD: f64 = 0.3;

/// The most periods the autocorrelation path will ever return — daily + annual is the ceiling a
/// lean model extracts from the throne face alone; beyond that the structure belongs to the B/U
/// fold, not the closed form. `dominant_periods` caps its `max_k` argument at this value.
const MAX_PERIODS_CAP: usize = 2;

/// Step of the fractional-lag periodogram grid (samples). `0.25` resolves the M2 tide (12.42 h)
/// to within one grid step before parabolic refinement; finer steps buy little and cost linearly.
const GRID_STEP: f64 = 0.25;

/// Linear interpolation of `series` at fractional index `x` (valid for `x ∈ [0, n−1]`).
/// Index arithmetic only — no maps, no unsafe.
fn interp(series: &[f64], x: f64) -> f64 {
    let n = series.len();
    if n == 0 {
        return 0.0;
    }
    if x <= 0.0 {
        return series[0];
    }
    let i = x as usize; // floor, x >= 0
    if i + 1 >= n {
        return series[n - 1];
    }
    let frac = x - i as f64;
    series[i] + (series[i + 1] - series[i]) * frac
}

/// Snap `p` to the nearest integer when it is within `0.01` of one. A period resolved on the
/// [`GRID_STEP`] grid is frequently an exact integer (daily/weekly cycles); the snap removes the
/// sub-`0.01` bias the upsampling interpolation prints on the parabolic refinement, so a pure
/// period-24 reads as `24.0`, not `23.9987`. The band is far inside one grid cell (`0.25`) and
/// forty times smaller than the nearest genuinely-fractional period the throne must keep (the M2
/// tide `12.42` sits `0.42` from `12`), so a real fractional period is left untouched.
fn snap_near_integer(p: f64) -> f64 {
    let r = p.round();
    if (r - p).abs() < 0.01 {
        r
    } else {
        p
    }
}

/// Fractional periodogram peaks over `[lo, hi]`: local maxima of `r(p)` on a [`GRID_STEP`] grid
/// clearing [`PERIOD_THRESHOLD`], each refined to sub-grid precision by parabolic interpolation,
/// then harmonic-de-duped to the **fundamentals**. Returns up to `max_k` fundamentals, ascending.
///
/// `r(p)` is the autocorrelation at fractional lag `p`. Interpolating only the lagged sample is a
/// linear blend of the two neighbouring integer-lag autocorrelations — monotone between integers,
/// so it peaks at the nearest integer and the M2 tide (`12.42 h`) smears back to `12`. Instead the
/// series is **upsampled by linear interpolation** to a `0.25`-spaced grid `y`: a fractional period
/// `p` then lands at the near-integer lag `L = p / GRID_STEP` in `y`, and the standard integer-lag
/// autocorrelation of `y` peaks there — a parabola through `L−1, L, L+1` refines `12.5 → 12.42`.
///
/// Harmonic de-dup keeps the FUNDAMENTAL: peaks are sorted ascending, and for each kept peak
/// `p_i` any later peak whose ratio `p_j / p_i` is within ±5% of an integer `k ≥ 2` is dropped —
/// so `7` survives and its `14/21/28/35/…` echoes die, never the reverse, and the tide's
/// `24.84 = 2·12.42` echo dies while `12.42` survives.
fn fractional_peaks(series: &[f64], lo: f64, hi: f64, max_k: usize) -> Vec<f64> {
    let n = series.len();
    if n < 6 || max_k == 0 || hi <= lo {
        return Vec::new();
    }
    let mean = series.iter().sum::<f64>() / n as f64;
    let denom: f64 = series.iter().map(|x| (x - mean) * (x - mean)).sum();
    if !denom.is_finite() || denom <= 0.0 {
        return Vec::new();
    }

    // Upsample the series to a GRID_STEP-spaced grid; a fractional period p is lag L = p / step.
    let inv = 1.0 / GRID_STEP;
    let last = ((n as f64 - 1.0) * inv).round() as usize;
    let mut y: Vec<f64> = Vec::with_capacity(last + 1);
    for k in 0..=last {
        y.push(interp(series, k as f64 * GRID_STEP));
    }
    let ymean = y.iter().sum::<f64>() / y.len() as f64;
    let ynorm: f64 = y.iter().map(|v| (v - ymean) * (v - ymean)).sum();
    if !ynorm.is_finite() || ynorm <= 0.0 {
        return Vec::new();
    }

    // Integer-lag autocorrelation of y for L = lo/step .. hi/step (one Vec, padded by the window).
    let l_lo = ((lo * inv).ceil() as usize).max(1);
    let l_hi = ((hi * inv).floor() as usize).min(y.len() - 1);
    if l_hi <= l_lo {
        return Vec::new();
    }
    let span = l_hi - l_lo + 1;
    let mut r = vec![0.0_f64; span];
    for idx in 0..span {
        let l = l_lo + idx;
        let mut acc = 0.0;
        for k in 0..(y.len() - l) {
            acc += (y[k] - ymean) * (y[k + l] - ymean);
        }
        r[idx] = acc / ynorm;
    }

    // Local maxima above the floor, refined by a parabola through the three grid points (in L),
    // then converted back to a period p = L · step and snapped to a clean integer if essentially so.
    let mut peaks: Vec<(f64, f64)> = Vec::new(); // (refined_period, grid_r)
    for idx in 1..span.saturating_sub(1) {
        let rv = r[idx];
        if rv <= PERIOD_THRESHOLD {
            continue;
        }
        if rv > r[idx - 1] && rv > r[idx + 1] {
            let (rm, rp) = (r[idx - 1], r[idx + 1]);
            let denom_p = rm - 2.0 * rv + rp;
            let l_peak = if denom_p.abs() > 1e-12 {
                let delta = (0.5 * (rm - rp) / denom_p).clamp(-1.0, 1.0); // in L steps
                (l_lo + idx) as f64 + delta
            } else {
                (l_lo + idx) as f64
            };
            peaks.push((snap_near_integer(l_peak * GRID_STEP), rv));
        }
    }
    if peaks.is_empty() {
        return Vec::new();
    }

    // Harmonic de-dup: keep the FUNDAMENTAL. Ascending; for each kept peak drop later peaks whose
    // ratio pj/pi is within ±5% of an integer k ≥ 2 — every integer multiple (24·7 = 168, the
    // tide's 9·12.42) dies, the smallest survives.
    peaks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut kept = vec![true; peaks.len()];
    for i in 0..peaks.len() {
        if !kept[i] {
            continue;
        }
        let pi = peaks[i].0;
        if pi <= 0.0 {
            continue;
        }
        for j in (i + 1)..peaks.len() {
            if !kept[j] {
                continue;
            }
            let pj = peaks[j].0;
            let k = (pj / pi).round();
            if k >= 2.0 {
                let mult = pi * k;
                if (pj - mult).abs() <= 0.05 * mult {
                    kept[j] = false;
                }
            }
        }
    }
    let mut fund: Vec<(f64, f64)> = peaks
        .iter()
        .enumerate()
        .filter(|(i, _)| kept[*i])
        .map(|(_, pk)| *pk)
        .collect();
    if fund.is_empty() {
        return Vec::new();
    }

    // Rank by strength (desc, ties to smaller period), take max_k, return ascending.
    fund.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
    });
    fund.truncate(max_k);
    fund.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    fund.into_iter().map(|(p, _)| p).collect()
}

/// Autocorrelation-based dominant periods of `series`.
///
/// For each candidate lag `p` on a fine grid (`step 0.25`) over `[2, n/3]` the fractional-lag
/// autocorrelation `r(p)` (see [`autocorr_frac`]) is evaluated. Candidate periods are the **local
/// maxima** of `r(p)` that clear [`PERIOD_THRESHOLD`] — a local maximum, not the global one,
/// because a trend inflates every small-lag `r` monotonically and would otherwise swamp the true
/// period's peak. Each grid maximum is refined to sub-grid precision by parabolic interpolation,
/// then [`fractional_peaks`]'s harmonic de-dup keeps the **fundamental**: the smallest period of
/// a harmonic family survives and its integer multiples (`28 = 4·7`, `24.84 = 2·12.42`) are
/// rejected, so a pure weekly cycle returns `7`, not `28/35`, and the M2 tide returns `12.42`.
/// Up to `max_k` lags are returned, capped at [`MAX_PERIODS_CAP`], ascending.
///
/// Returns empty for a series shorter than six samples, a constant series, or one whose only
/// structure is a monotone trend (no periodic peak).
#[must_use]
pub fn dominant_periods(series: &[f64], max_k: usize) -> Vec<f64> {
    let n = series.len();
    if n < 6 {
        return Vec::new();
    }
    let max_lag_f = n as f64 / 3.0;
    if max_lag_f < 2.0 {
        return Vec::new();
    }
    let k = max_k.min(MAX_PERIODS_CAP);
    fractional_peaks(series, 2.0, max_lag_f, k)
}

/// Build the length-`B` phase profile for fractional period `p` by **linear-interpolated phase
/// binning**: each sample's contribution `(series[t] − clim)` is split between its two adjacent
/// bins by the fractional remainder of its phase, eliminating the bin-edge smear integer binning
/// prints on a non-integer period. `B = round(p)` (≥ 2).
fn seasonal_profile(series: &[f64], clim: f64, p: f64) -> Vec<f64> {
    let n = series.len();
    let b = (((p + 0.5).floor()) as usize).max(2);
    let mut sum = vec![0.0_f64; b];
    let mut wgt = vec![0.0_f64; b];
    for t in 0..n {
        let phi = (t as f64 / p).fract(); // ∈ [0, 1)
        let pos = phi * b as f64; // ∈ [0, b)
        let i0 = (pos as usize).min(b - 1);
        let frac = pos - i0 as f64;
        let i1 = if i0 + 1 < b { i0 + 1 } else { 0 }; // circular wrap
        let v = series[t] - clim;
        sum[i0] += v * (1.0 - frac);
        wgt[i0] += 1.0 - frac;
        sum[i1] += v * frac;
        wgt[i1] += frac;
    }
    (0..b)
        .map(|i| if wgt[i] > 0.0 { sum[i] / wgt[i] } else { 0.0 })
        .collect()
}

/// Linear-interpolated lookup of `profile` at fractional bin position `pos ∈ [0, b)`, with
/// circular wrap on the upper edge so the profile is continuous across the cycle boundary.
fn profile_interp(profile: &[f64], pos: f64) -> f64 {
    let b = profile.len();
    if b == 0 {
        return 0.0;
    }
    let f = pos.floor();
    let i = (f as usize).min(b - 1);
    let frac = pos - f;
    let i1 = if i + 1 >= b { 0 } else { i + 1 };
    profile[i] * (1.0 - frac) + profile[i1] * frac
}

/// Closed-form seasonal decomposition of `series`.
///
/// `climatology` is the train mean. If `freq_hint` is given, `periods` is seeded from
/// [`seasonality_for_freq`] (the gluonts-exact integer period — `H→24`, `M→12`, `15T→96`, …) and
/// the fractional search refines around it over `[seed/2, seed·3/2]`, picking the strongest
/// fundamental — so `--freq H` on a tide still lands on `12.42`, not the seeded `24`; otherwise
/// [`dominant_periods`] extracts up to [`MAX_PERIODS_CAP`] periods from the autocorrelation. For
/// each fractional period `p`, a length-`round(p)` phase profile is built by interpolated phase
/// binning ([`seasonal_profile`]) and tiled back via [`profile_interp`] at the fractional phase
/// `(t/p) mod 1`; the profiles are summed across periods into `seasonal`, and
/// `residual = series − climatology − seasonal`.
///
/// A series too short for any period (`n < 6`), a constant series, or a freq hint whose period
/// cannot tile (`p < 2` or `p ≥ n`) yields empty `periods`, an all-zero `seasonal`, and
/// `residual = series − climatology`.
#[must_use]
pub fn decompose(series: &[f64], freq_hint: Option<&str>) -> Decomposition {
    let n = series.len();
    let climatology = if n == 0 {
        0.0
    } else {
        series.iter().sum::<f64>() / n as f64
    };

    let periods: Vec<f64> = if n < 6 {
        Vec::new()
    } else if let Some(freq) = freq_hint {
        let seed = seasonality_for_freq(freq) as f64;
        if seed < 2.0 || seed >= n as f64 {
            Vec::new()
        } else {
            // Refine around the integer seed, reaching down to seed/2 so a sub-harmonic tide
            // (12.42 ≈ 24/2) is still found; harmonic de-dup then keeps the fundamental.
            let lo = (seed * 0.5).max(2.0);
            let hi = (seed * 1.5).min((n - 1) as f64).max(lo + GRID_STEP * 2.0);
            let mut found = fractional_peaks(series, lo, hi, 1);
            if found.is_empty() {
                found.push(seed); // fall back to the raw hint for weak-but-real seasonality
            }
            found
        }
    } else {
        dominant_periods(series, MAX_PERIODS_CAP)
    };

    let mut seasonal = vec![0.0_f64; n];
    for &p in &periods {
        if p < 2.0 || p >= n as f64 {
            continue;
        }
        let profile = seasonal_profile(series, climatology, p);
        let b = profile.len();
        for t in 0..n {
            let phi = (t as f64 / p).fract();
            seasonal[t] += profile_interp(&profile, phi * b as f64);
        }
    }

    let residual: Vec<f64> = (0..n)
        .map(|t| series[t] - climatology - seasonal[t])
        .collect();
    Decomposition {
        climatology,
        periods,
        seasonal,
        residual,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Pearson correlation between `y` and its own index `t` — how close `y` is to a monotone
    /// line. Used to check a residual really IS the trend (the staircase a phase-binned trend
    /// leaves behind still correlates ≈0.999 with the line it quantises).
    fn linear_correlation(y: &[f64]) -> f64 {
        let n = y.len();
        if n < 2 {
            return 1.0;
        }
        let nf = n as f64;
        let xm = (nf - 1.0) / 2.0;
        let ym = y.iter().sum::<f64>() / nf;
        let (mut sxx, mut sxy, mut syy) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (i, &v) in y.iter().enumerate() {
            let (dx, dy) = (i as f64 - xm, v - ym);
            sxx += dx * dx;
            sxy += dx * dy;
            syy += dy * dy;
        }
        if sxx <= 0.0 || syy <= 0.0 {
            return 1.0;
        }
        sxy / (sxx * syy).sqrt()
    }

    fn rms(x: &[f64]) -> f64 {
        (x.iter().map(|v| v * v).sum::<f64>() / x.len().max(1) as f64).sqrt()
    }

    /// A deterministic uniform-noise generator (a tiny LCG) so the noisy tests are reproducible
    /// across runs and platforms — no external RNG, no `rand` crate.
    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        /// Next sample in `[0, 1)`.
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / ((1u64 << 53) as f64)
        }
        /// Uniform noise in `[-std, std]`.
        fn noise(&mut self, std: f64) -> f64 {
            (self.next_f64() - 0.5) * 2.0 * std
        }
    }

    /// A pure sinusoid of known period is recovered exactly: the autocorrelation finds the
    /// period (within ±1), and the phase profile reconstructs it so the residual is vanishing
    /// next to the seasonal amplitude.
    #[test]
    fn pure_sinusoid_is_recovered_exactly() {
        let p = 24.0_f64;
        let n = 600_usize;
        let amp = 5.0_f64;
        let series: Vec<f64> = (0..n)
            .map(|t| amp * (2.0 * PI * t as f64 / p).sin())
            .collect();

        let dp = dominant_periods(&series, 2);
        assert_eq!(
            dp.len(),
            1,
            "a pure sinusoid has exactly one fundamental period, got {dp:?}"
        );
        assert!((dp[0] - p).abs() <= 1.0, "period {dp:?} should be ~{p}");

        let d = decompose(&series, None);
        assert!(
            (d.climatology).abs() < 1e-9,
            "mean over integer cycles is ~0"
        );
        let resid = rms(&d.residual);
        assert!(
            resid < 0.05 * amp,
            "residual RMS {resid:.3e} should be < 5% of amplitude {}",
            0.05 * amp
        );
    }

    /// A constant series has no periodicity: zero variance ⇒ no autocorrelation peaks; the
    /// seasonal is identically zero and the residual collapses to `series − climatology ≈ 0`.
    #[test]
    fn constant_series_has_no_period() {
        let series = vec![7.5_f64; 100];
        let d = decompose(&series, None);
        assert!(
            d.periods.is_empty(),
            "constant series: periods should be empty, got {:?}",
            d.periods
        );
        assert!(d.seasonal.iter().all(|&x| x.abs() < 1e-12));
        assert!(d.residual.iter().all(|&x| x.abs() < 1e-12));
        assert!((d.climatology - 7.5).abs() < 1e-12);

        // dominant_periods agrees directly.
        assert!(dominant_periods(&series, 2).is_empty());
    }

    /// Linear trend + period-24 sinusoid: the period is found (local maxima survive the trend's
    /// monotone autocorrelation tail), the seasonal absorbs the sinusoid, and the residual IS
    /// the trend — a line explains it to R² > 0.99.
    #[test]
    fn trend_plus_sinusoid_leaves_trend_in_residual() {
        let p = 24.0_f64;
        let n = 600_usize;
        let slope = 0.01_f64;
        let amp = 4.0_f64;
        let series: Vec<f64> = (0..n)
            .map(|t| slope * t as f64 + amp * (2.0 * PI * t as f64 / p).sin())
            .collect();

        let dp = dominant_periods(&series, 2);
        assert!(
            dp.iter().any(|&q| (q - p).abs() <= 1.0),
            "periods {dp:?} should include ~{p}"
        );

        let d = decompose(&series, None);
        assert!(
            d.periods.iter().any(|&q| (q - p).abs() <= 1.0),
            "decompose periods {:?} should include ~{p}",
            d.periods
        );
        let r2 = linear_correlation(&d.residual);
        assert!(
            r2 > 0.99,
            "residual should be ~the linear trend (corr > 0.99), got {r2:.5}"
        );
        // The sinusoid is gone from the residual: had it stayed, the RMS would carry the
        // amplitude's variance (≈ sqrt(amp²/2 + trend_var) > 3); with it extracted the residual
        // carries only the trend's magnitude (≈ 1.7).
        let resid = rms(&d.residual);
        assert!(
            resid < 0.5 * amp,
            "residual RMS {resid:.3} should not carry the sinusoid"
        );
    }

    /// A frequency hint short-circuits the periodogram: `Some("H")` seeds period 24 directly,
    /// so the decomposition recovers an hourly sinusoid even though this is the hint path, not
    /// the autocorrelation path.
    #[test]
    fn freq_hint_seeds_known_period() {
        let p = 24.0_f64;
        let n = 600_usize;
        let amp = 3.0_f64;
        let series: Vec<f64> = (0..n)
            .map(|t| amp * (2.0 * PI * t as f64 / p).sin())
            .collect();

        let d = decompose(&series, Some("H"));
        assert!(
            d.periods.iter().any(|&q| (q - p).abs() < 0.5),
            "freq_hint \"H\" should seed ~{p}, got {:?}",
            d.periods
        );

        let resid = rms(&d.residual);
        assert!(
            resid < 0.05 * amp,
            "hinted decomposition residual RMS {resid:.3e} should be < 5% of amplitude {}",
            0.05 * amp
        );
    }

    /// Series too short for any period (`n < 6`) degrades gracefully: empty periods, zero
    /// seasonal, residual = series − mean.
    #[test]
    fn too_short_degrades_to_mean_subtraction() {
        let series = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0]; // n = 5 < 6
        let d = decompose(&series, None);
        assert!(d.periods.is_empty());
        assert!(d.seasonal.iter().all(|&x| x.abs() < 1e-12));
        assert!((d.climatology - 3.0).abs() < 1e-12);
        assert!(d
            .residual
            .iter()
            .zip(&series)
            .all(|(&r, &s)| (r - (s - 3.0)).abs() < 1e-12));
    }

    /// A pure linear ramp (no sinusoid) has no periodic peak — its autocorrelation is monotone,
    /// so dominant_periods returns empty and decompose leaves the whole structure in residual.
    #[test]
    fn pure_trend_has_no_period() {
        let n = 600_usize;
        let series: Vec<f64> = (0..n).map(|t| 0.05 * t as f64).collect();
        assert!(
            dominant_periods(&series, 2).is_empty(),
            "a monotone ramp has no periodic peak"
        );
        let d = decompose(&series, None);
        assert!(d.periods.is_empty());
        assert!(d.seasonal.iter().all(|&x| x.abs() < 1e-9));
        assert!(linear_correlation(&d.residual) > 0.999);
    }

    // ─── NEW: the three-faces rewire regression suite ─────────────────────────────────

    /// (1) **Weekly fundamental keeps, harmonics die.** A period-7 sinusoid + noise must return
    /// `[7.0]` — NOT `[14, 21, 28]`. The de-dup keeps the smallest (fundamental) member of a
    /// harmonic family.
    #[test]
    fn weekly_period_keeps_fundamental_not_harmonics() {
        let p = 7.0_f64;
        let n = 700_usize;
        let amp = 5.0_f64;
        let noise_std = 0.3_f64;
        let mut lcg = Lcg::new(0x1234_5678_9abc_def0);
        let series: Vec<f64> = (0..n)
            .map(|t| amp * (2.0 * PI * t as f64 / p).sin() + lcg.noise(noise_std))
            .collect();

        let dp = dominant_periods(&series, 2);
        assert_eq!(
            dp.len(),
            1,
            "weekly sinusoid: exactly one fundamental, got {dp:?}"
        );
        assert!(
            (dp[0] - p).abs() < 0.5,
            "fundamental should be ~{p}, got {}",
            dp[0]
        );
        assert!(
            dp.iter().all(|&q| (q - p).abs() < 1.0),
            "no 14/21/28 harmonic echo should survive de-dup: {dp:?}"
        );
    }

    /// (2) **Fractional period (the tide fix — the headline).** A period-12.42 sinusoid (n=720)
    /// is recovered within `[12.2, 12.7]`, and the phase-binned decomposition leaves a residual
    /// whose RMS is < 8% of the seasonal amplitude — integer binning smeared this to ~100%.
    #[test]
    fn fractional_tide_period_is_recovered() {
        let p = 12.42_f64;
        let n = 720_usize;
        let amp = 2.0_f64;
        let series: Vec<f64> = (0..n)
            .map(|t| amp * (2.0 * PI * t as f64 / p).sin())
            .collect();

        let dp = dominant_periods(&series, 2);
        assert!(
            dp.iter().any(|&q| (12.2..=12.7).contains(&q)),
            "tide period should land in [12.2, 12.7], got {dp:?}"
        );

        let d = decompose(&series, None);
        assert!(
            d.periods.iter().any(|&q| (12.2..=12.7).contains(&q)),
            "decompose periods should include ~12.42, got {:?}",
            d.periods
        );
        let resid = rms(&d.residual);
        assert!(
            resid < 0.08 * amp,
            "tide residual RMS {resid:.4} should be < 8% of amplitude {}",
            0.08 * amp
        );
    }

    /// (3) Pure period-24 sinusoid → returns exactly `[24.0]`, residual ≈ 0.
    #[test]
    fn pure_period_twentyfour_recovers_exactly() {
        let p = 24.0_f64;
        let n = 600_usize;
        let amp = 4.0_f64;
        let series: Vec<f64> = (0..n)
            .map(|t| amp * (2.0 * PI * t as f64 / p).sin())
            .collect();

        let dp = dominant_periods(&series, 2);
        assert_eq!(
            dp,
            vec![24.0],
            "pure period-24 → exactly [24.0], got {dp:?}"
        );

        let d = decompose(&series, None);
        let resid = rms(&d.residual);
        assert!(resid < 0.02 * amp, "residual RMS {resid:.3e} should be ≈ 0");
    }

    /// (4) Constant series → periods empty, residual ≈ 0 (already covered by
    /// `constant_series_has_no_period`; this pins the headline assertion directly).
    #[test]
    fn constant_series_residual_is_zero() {
        let series = vec![3.0_f64; 240];
        let d = decompose(&series, None);
        assert!(d.periods.is_empty(), "got {:?}", d.periods);
        assert!(d.seasonal.iter().all(|&x| x.abs() < 1e-12));
        assert!(d.residual.iter().all(|&x| x.abs() < 1e-9));
    }

    /// (5) `freq_hint = Some("H")` on the 12.42 tide lands within `[12.2, 12.7]` — the fractional
    /// search refines around the seeded 24 and the sub-harmonic region picks up 12.42.
    #[test]
    fn freq_hint_hourly_lands_on_tide_fractional_period() {
        let p = 12.42_f64;
        let n = 720_usize;
        let amp = 2.0_f64;
        let series: Vec<f64> = (0..n)
            .map(|t| amp * (2.0 * PI * t as f64 / p).sin())
            .collect();

        let d = decompose(&series, Some("H"));
        assert!(
            d.periods.iter().any(|&q| (12.2..=12.7).contains(&q)),
            "freq_hint \"H\" on a tide should refine to ~12.42, got {:?}",
            d.periods
        );
        let resid = rms(&d.residual);
        assert!(
            resid < 0.08 * amp,
            "hinted tide residual RMS {resid:.4} should be < 8% of amplitude {}",
            0.08 * amp
        );
    }
}
