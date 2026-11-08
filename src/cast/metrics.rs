//! Forecast error metrics, in the units and shapes the target models report them.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use std::fmt;

/// Mean squared error between a forecast and the truth over `steps × vars`.
///
/// This is the metric Kronos's own regression suite reports (`np.mean((obtained − expected)**2)`
/// over `['open','high','low','close']`, in raw price units), so it is computed here the same way:
/// a flat mean over every (step, variable) cell, not a per-variable mean that is then averaged.
#[must_use]
pub fn mse(pred: &[Vec<f64>], truth: &[Vec<f64>]) -> f64 {
    let (mut acc, mut n) = (0.0f64, 0usize);
    for (p, t) in pred.iter().zip(truth) {
        for (a, b) in p.iter().zip(t) {
            acc += (a - b) * (a - b);
            n += 1;
        }
    }
    acc / n.max(1) as f64
}

/// Mean absolute error over `steps × vars`.
#[must_use]
pub fn mae(pred: &[Vec<f64>], truth: &[Vec<f64>]) -> f64 {
    let (mut acc, mut n) = (0.0f64, 0usize);
    for (p, t) in pred.iter().zip(truth) {
        for (a, b) in p.iter().zip(t) {
            acc += (a - b).abs();
            n += 1;
        }
    }
    acc / n.max(1) as f64
}

/// Root mean squared error over `steps × vars`.
#[must_use]
pub fn rmse(pred: &[Vec<f64>], truth: &[Vec<f64>]) -> f64 {
    mse(pred, truth).sqrt()
}

/// The **empirical CRPS** of an ensemble forecast for one variable, averaged over the horizon.
///
/// `ens[i][h]` is member `i`'s value at horizon step `h`; `truth[h]` is the observation. Uses the
/// standard energy-form estimator
///
/// ```text
/// CRPS ≈ (1/m) Σ_i |x_i − y|  −  (1/2m²) Σ_i Σ_j |x_i − x_j|
/// ```
///
/// which reduces to MAE for a single member — so a deterministic forecast scores honestly on the
/// same axis rather than being excluded from the comparison.
#[must_use]
pub fn crps(ens: &[Vec<f64>], truth: &[f64]) -> f64 {
    let m = ens.len();
    if m == 0 {
        return f64::NAN;
    }
    let h = truth.len();
    let mut total = 0.0;
    for step in 0..h {
        let mut term1 = 0.0;
        for e in ens {
            term1 += (e[step] - truth[step]).abs();
        }
        term1 /= m as f64;
        let mut term2 = 0.0;
        for a in ens {
            for b in ens {
                term2 += (a[step] - b[step]).abs();
            }
        }
        term2 /= 2.0 * (m * m) as f64;
        total += term1 - term2;
    }
    total / h.max(1) as f64
}

/// Error function, Abramowitz & Stegun 7.1.26 (error < 1.5e-7).
fn erf_impl(x: f64) -> f64 {
    const A1: f64 = 0.254829592;
    const A2: f64 = -0.284496736;
    const A3: f64 = 1.421413741;
    const A4: f64 = -1.453152027;
    const A5: f64 = 1.061405429;
    const P: f64 = 0.3275911;
    let sign = if x >= 0.0 { 1.0 } else { -1.0 };
    let xa = x.abs();
    let t = 1.0 / (1.0 + P * xa);
    let poly = A1 * t + A2 * t.powi(2) + A3 * t.powi(3) + A4 * t.powi(4) + A5 * t.powi(5);
    let erf = 1.0 - poly * (-xa * xa).exp();
    sign * erf
}

/// Standard normal cumulative distribution function: Φ(x) = 0.5·(1 + erf(x/√2)).
#[must_use]
fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf_impl(x * std::f64::consts::SQRT_2.recip()))
}

/// Standard normal probability density function.
#[must_use]
fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt()
}

/// **Closed-form CRPS for a Gaussian predictive distribution** N(μ, σ²), averaged over steps.
///
/// `pred_mean[h]` and `pred_std[h]` define the forecast at horizon step `h`; `truth[h]` is the
/// observation. Uses the analytic form
/// ```text
/// CRPS = (1/H) Σ_h σ_h · [z_h · (2Φ(z_h) - 1) + 2φ(z_h) - 1/√π]
/// ```
/// where `z_h = (truth[h] - μ_h) / σ_h`. This is exact for a Gaussian forecast — no ensemble
/// sampling noise.
#[must_use]
pub fn crps_gaussian(pred_mean: &[f64], pred_std: &[f64], truth: &[f64]) -> f64 {
    let inv_sqrt_pi = std::f64::consts::PI.sqrt().recip();
    let mut total = 0.0;
    let h = truth.len().min(pred_mean.len()).min(pred_std.len());
    for i in 0..h {
        let s = pred_std[i];
        if s <= 0.0 {
            total += (pred_mean[i] - truth[i]).abs();
            continue;
        }
        let z = (truth[i] - pred_mean[i]) / s;
        total += s * (z * (2.0 * norm_cdf(z) - 1.0) + 2.0 * norm_pdf(z) - inv_sqrt_pi);
    }
    total / h.max(1) as f64
}

/// The **persistence** (random-walk) forecast: every future value equals the last observed one.
///
/// Reported beside every result in this crate. On a near-random-walk series it is not a weak
/// control but the hard one — a forecaster that cannot beat it has not demonstrated that it
/// modelled anything, however large its parameter count.
#[must_use]
pub fn persistence(cols: &[Vec<f64>], upto: usize, horizon: usize) -> Vec<Vec<f64>> {
    let last: Vec<f64> = cols.iter().map(|c| c[upto - 1]).collect();
    vec![last; horizon]
}

/// Slice the ground truth out of `cols` as a `steps × vars` matrix starting at `upto`.
#[must_use]
pub fn truth_window(cols: &[Vec<f64>], upto: usize, horizon: usize) -> Vec<Vec<f64>> {
    (0..horizon)
        .map(|h| cols.iter().map(|c| c[upto + h]).collect())
        .collect()
}

// ── GIFT-Eval's own metric suite ──────────────────────────────────────────────
//
// Transcribed from `gluonts.ev.metrics`/`gluonts.ev.stats`/`gluonts.ev.ts_stats`
// (`awslabs/gluonts`, branch `dev`, fetched 2026-08-02) — the library GIFT-Eval's own
// notebooks call directly (`from gluonts.ev.metrics import MSE, MAE, MASE, ...`), not a
// paraphrase. GIFT-Eval scores every `(dataset, freq, term)` row with `evaluate_model(...,
// axis=None)`, which aggregates over **every (series, window, horizon-step) cell in the whole
// row at once** — a single scalar per metric, not a per-series mean-of-means. Two different
// aggregations are mixed in that one scalar, and conflating them is a real bug, not a style
// choice:
//
// * MSE/MAE/MASE/MAPE/sMAPE/MSIS are a **mean over cells**.
// * ND and the weighted quantile losses are a **ratio of sums** — `sum(numerator) /
//   sum(|label|)` over the whole row — which is *not* the same number as the mean of the
//   per-cell ratios (Jensen's gap on a ratio is generally nonzero).
//
// [`GiftAccum`] mirrors this exactly: it accumulates the sums cell-by-cell via [`update`]
// and only divides once, in [`finish`].

/// The 9 quantile levels GIFT-Eval's own notebooks request (`[0.1, 0.2, ..., 0.9]`).
pub const QUANTILE_LEVELS: [f64; 9] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];

/// Index of the median (`0.5`) within [`QUANTILE_LEVELS`].
pub const MEDIAN_IDX: usize = 4;

/// `alpha` for [`GiftAccum`]'s MSIS term — GIFT-Eval uses `gluonts.ev.metrics.MSIS`'s default,
/// a 95% interval (`lo`/`hi` at quantile levels `0.025`/`0.975`).
pub const MSIS_ALPHA: f64 = 0.05;

/// gluonts' `seasonal_error` (`ts_stats.py`): the mean absolute first difference of `series` at
/// lag `seasonality`, falling back to lag 1 if the series is shorter than the seasonal period.
/// This is the denominator MASE and MSIS scale by — computed **per series, from that series'
/// own context** (everything strictly before the forecast origin), not from the target.
#[must_use]
pub fn seasonal_error(series: &[f64], seasonality: usize) -> f64 {
    let m = if seasonality > series.len() || seasonality == 0 {
        1
    } else {
        seasonality
    };
    if series.len() <= m {
        return f64::NAN;
    }
    // Non-finite pairs are skipped, as `gluonts.ts_stats.seasonal_error` does on a masked array
    // (and as `gluonts::seasonal_error` in this crate already does). Without this a single NaN in
    // the context made the denominator NaN, `GiftAccum` then masked the window, and every task with
    // missing observations reported MASE = MSIS = 0.0000 (hierarchical_sales, jena_weather,
    // kdd_cup_2018, bitbrains_rnd, ...), which reads as a perfect score rather than "not scored".
    let mut sum = 0.0;
    let mut n = 0usize;
    for t in m..series.len() {
        let d = (series[t] - series[t - m]).abs();
        if d.is_finite() {
            sum += d;
            n += 1;
        }
    }
    if n == 0 {
        f64::NAN
    } else {
        sum / n as f64
    }
}

/// gluonts' `get_seasonality` (`time_feature/seasonality.py`)'s `DEFAULT_SEASONALITIES`,
/// keyed by the **normalized** frequency (see [`normalize_freq`]): `S→3600, T→1440, H→24, D→1,
/// W→1, M→12, B→5, Q→4`, else `1`. `n` is any numeric multiplier already stripped by
/// `normalize_freq` (e.g. `"15T"` → base `"T"`, multiplier `15`); when `n` does not evenly
/// divide the base seasonality, gluonts falls back to `1` rather than truncate.
#[must_use]
pub fn seasonality_for_freq(freq: &str) -> usize {
    let (base, n) = normalize_freq(freq);
    let base_seasonality: u64 = match base {
        "S" => 3600,
        "T" => 1440,
        "H" => 24,
        "D" => 1,
        "W" => 1,
        "M" => 12,
        "B" => 5,
        "Q" => 4,
        _ => 1,
    };
    let n = n.max(1) as u64;
    if base_seasonality.is_multiple_of(n) {
        (base_seasonality / n) as usize
    } else {
        1
    }
}

/// Strip a pandas-style frequency string down to `(base_alias, multiplier)`: drop the leading
/// numeric multiplier (`"15T"` → `("T", 15)`) and any anchor suffix (`"W-FRI"` → `("W", 1)`,
/// `"A-DEC"` → `("A", 1)`), then fold pandas' newer lowercase aliases back to the classic ones
/// gluonts' own `norm_freq_str` expects (`"h"→"H"`, `"min"→"T"`, `"s"→"S"`, `"YE"/"Y"→"A"`,
/// `"QE"→"Q"`, `"ME"→"M"`). GIFT-Eval's exported `freq` strings predate that pandas rename, so
/// this is defensive rather than load-bearing.
#[must_use]
pub fn normalize_freq(freq: &str) -> (&str, u32) {
    let digits = freq.len() - freq.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    let mult: u32 = if digits > 0 {
        freq[..digits].parse().unwrap_or(1)
    } else {
        1
    };
    let rest = &freq[digits..];
    let base = rest.split('-').next().unwrap_or(rest);
    let base = match base {
        "Y" | "YE" => "A",
        "QE" => "Q",
        "ME" => "M",
        "h" => "H",
        "min" => "T",
        "s" => "S",
        other => other,
    };
    (base, mult)
}

/// The official GIFT-Eval metric row for one `(dataset, freq, term)` — the same 11 columns as
/// `results/<model>/all_results.csv` on the leaderboard Space, in the same order, so a
/// castfold run is directly diffable against `Seasonal_Naive` or any other published row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GiftRow {
    pub mse_mean: f64,
    pub mse_median: f64,
    pub mae_median: f64,
    pub mase_median: f64,
    pub mape_median: f64,
    pub smape_median: f64,
    pub msis: f64,
    pub rmse_mean: f64,
    pub nrmse_mean: f64,
    pub nd_median: f64,
    pub mean_weighted_sum_quantile_loss: f64,
}

impl fmt::Display for GiftRow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{},{},{},{},{},{},{},{},{},{},{}",
            self.mse_mean,
            self.mse_median,
            self.mae_median,
            self.mase_median,
            self.mape_median,
            self.smape_median,
            self.msis,
            self.rmse_mean,
            self.nrmse_mean,
            self.nd_median,
            self.mean_weighted_sum_quantile_loss
        )
    }
}

/// Streaming accumulator for [`GiftRow`] — one instance per `(dataset, freq, term)` row, folded
/// over every `(series, window, horizon-step)` cell with [`update`](Self::update), then reduced
/// once with [`finish`](Self::finish). Never average partial [`GiftRow`]s together — fold the
/// raw cells (or [`merge`](Self::merge) two accumulators) instead, or the ND/quantile-loss
/// ratio-of-sums silently turns into a mean-of-ratios.
///
/// MAPE, sMAPE, MASE and MSIS each divide by something that can legitimately be exactly zero —
/// `|label|` (MAPE, whenever the true value is zero — routine on an intermittent series),
/// `|label| + |pred|` (sMAPE, whenever *both* are zero — routine on a series like solar power
/// that is exactly `0.0` overnight, if the forecast is also confidently zero there), and
/// `seasonal_error` (MASE/MSIS, on a perfectly flat window). `gluonts.ev` computes these over
/// `numpy` **masked arrays**, so a `0/0` cell is excluded from that metric's own mean rather than
/// propagating as `NaN` and poisoning the whole aggregate — confirmed against the real
/// leaderboard: `Seasonal_Naive`'s published `solar/H/short` row has a finite sMAPE despite solar
/// power hitting literal `0.0` every night. Each of the four division-bearing metrics therefore
/// tracks its **own** valid-cell count (`n_mape`/`n_smape`/`n_mase_msis`) instead of sharing the
/// main `n` — a cell invalid for sMAPE is not necessarily invalid for MAPE or MSE.
#[derive(Clone, Copy, Debug, Default)]
pub struct GiftAccum {
    n: u64,
    sum_abs_label: f64,
    sum_sq_err_mean: f64,
    sum_sq_err_median: f64,
    sum_abs_err_median: f64,
    n_mape: u64,
    sum_ape: f64,
    n_smape: u64,
    sum_smape: f64,
    n_mase_msis: u64,
    sum_mase: f64,
    sum_msis: f64,
    sum_quantile_loss: [f64; 9],
}

impl GiftAccum {
    /// Fold in every horizon-step cell of one test window.
    ///
    /// `mean[h]` is the forecast mean (what `MSE[mean]`/`RMSE[mean]`/`NRMSE[mean]` score);
    /// `quantiles[h]` are the 9 empirical quantiles at [`QUANTILE_LEVELS`] (index
    /// [`MEDIAN_IDX`] is the median, what every other point metric scores); `lo`/`hi` are the
    /// quantiles at `0.025`/`0.975` (MSIS's default 95% interval — request those two levels
    /// from the same ensemble, don't approximate from `quantiles`). `truth[h]` is the target,
    /// and `seasonal_err` is this series' [`seasonal_error`] computed from **this window's own
    /// context** (gluonts scales per-instance, not per-series-once).
    ///
    /// All four slices (`mean`, `quantiles`, `lo`, `hi`, `truth`) must have the same length —
    /// the window's `prediction_length`.
    pub fn update(
        &mut self,
        mean: &[f64],
        quantiles: &[[f64; 9]],
        lo: &[f64],
        hi: &[f64],
        truth: &[f64],
        seasonal_err: f64,
    ) {
        let h = truth.len();
        debug_assert_eq!(mean.len(), h);
        debug_assert_eq!(quantiles.len(), h);
        debug_assert_eq!(lo.len(), h);
        debug_assert_eq!(hi.len(), h);
        for i in 0..h {
            let label = truth[i];
            if !label.is_finite() {
                // `mask_invalid_label=True` in gluonts' own `evaluate_model` call: GIFT-Eval's
                // own convention is that missing observations are NaN (confirmed on real data —
                // electricity/15T alone has ~10M NaN target points across 212/370 series), and a
                // NaN label must be excluded from EVERY metric here, not just the ratio-forming
                // ones — `label - pred` is NaN regardless of division, so leaving this cell in
                // would silently poison MSE/MAE/ND too via plain NaN propagation through
                // subtraction, not just the divisions [`update`]'s masking already guards.
                continue;
            }
            let median = quantiles[i][MEDIAN_IDX];
            self.n += 1;
            self.sum_abs_label += label.abs();

            let e_mean = label - mean[i];
            self.sum_sq_err_mean += e_mean * e_mean;

            let e_med = label - median;
            self.sum_sq_err_median += e_med * e_med;
            self.sum_abs_err_median += e_med.abs();

            if label.abs() > 0.0 {
                self.n_mape += 1;
                self.sum_ape += e_med.abs() / label.abs();
            }
            if label.abs() + median.abs() > 0.0 {
                self.n_smape += 1;
                self.sum_smape += 2.0 * e_med.abs() / (label.abs() + median.abs());
            }

            if seasonal_err.is_finite() && seasonal_err > 0.0 {
                self.n_mase_msis += 1;
                self.sum_mase += e_med.abs() / seasonal_err;

                let (l, u) = (lo[i], hi[i]);
                let mut numer = u - l;
                if label < l {
                    numer += 2.0 / MSIS_ALPHA * (l - label);
                }
                if label > u {
                    numer += 2.0 / MSIS_ALPHA * (label - u);
                }
                self.sum_msis += numer / seasonal_err;
            }

            for (qi, &q) in QUANTILE_LEVELS.iter().enumerate() {
                let pq = quantiles[i][qi];
                let err = label - pq;
                let indicator = if pq >= label { 1.0 } else { 0.0 };
                self.sum_quantile_loss[qi] += 2.0 * (err * (indicator - q)).abs();
            }
        }
    }

    /// Combine two accumulators — folding cells from two shards is exact (every field here is
    /// a plain sum), unlike averaging two already-[`finish`](Self::finish)ed [`GiftRow`]s.
    pub fn merge(&mut self, other: &GiftAccum) {
        self.n += other.n;
        self.sum_abs_label += other.sum_abs_label;
        self.sum_sq_err_mean += other.sum_sq_err_mean;
        self.sum_sq_err_median += other.sum_sq_err_median;
        self.sum_abs_err_median += other.sum_abs_err_median;
        self.n_mape += other.n_mape;
        self.sum_ape += other.sum_ape;
        self.n_smape += other.n_smape;
        self.sum_smape += other.sum_smape;
        self.n_mase_msis += other.n_mase_msis;
        self.sum_mase += other.sum_mase;
        self.sum_msis += other.sum_msis;
        for i in 0..9 {
            self.sum_quantile_loss[i] += other.sum_quantile_loss[i];
        }
    }

    /// Reduce every accumulated sum to the 11 published [`GiftRow`] columns. Cheap and pure —
    /// call it as many times as convenient (e.g. to log progress mid-run) without disturbing the
    /// running accumulation.
    #[must_use]
    pub fn finish(&self) -> GiftRow {
        let n = self.n.max(1) as f64;
        let n_mape = self.n_mape.max(1) as f64;
        let n_smape = self.n_smape.max(1) as f64;
        let n_mase_msis = self.n_mase_msis.max(1) as f64;
        let mse_mean = self.sum_sq_err_mean / n;
        let mse_median = self.sum_sq_err_median / n;
        let mae_median = self.sum_abs_err_median / n;
        let rmse_mean = mse_mean.sqrt();
        let mean_abs_label = self.sum_abs_label / n;
        GiftRow {
            mse_mean,
            mse_median,
            mae_median,
            mase_median: self.sum_mase / n_mase_msis,
            mape_median: self.sum_ape / n_mape,
            smape_median: self.sum_smape / n_smape,
            msis: self.sum_msis / n_mase_msis,
            rmse_mean,
            nrmse_mean: rmse_mean / mean_abs_label,
            nd_median: self.sum_abs_err_median / self.sum_abs_label,
            mean_weighted_sum_quantile_loss: self
                .sum_quantile_loss
                .iter()
                .map(|&s| s / self.sum_abs_label)
                .sum::<f64>()
                / QUANTILE_LEVELS.len() as f64,
        }
    }
}

/// Empirical quantiles of an ensemble at every [`QUANTILE_LEVELS`] level, per horizon step, plus
/// the `0.025`/`0.975` pair MSIS needs — everything [`GiftAccum::update`] takes besides the mean
/// and the truth. `ens[i][h]` is ensemble member `i`'s value at horizon step `h`.
///
/// Uses linear interpolation between order statistics (`numpy.quantile`'s default `method
/// ="linear"`), so results match a `gluonts` reference run to floating-point precision rather
/// than just the right ballpark — nearest-rank quantiles are a visibly different, coarser
/// estimator when `count` is small.
#[must_use]
pub fn ensemble_quantiles(ens: &[Vec<f64>], horizon: usize) -> (Vec<[f64; 9]>, Vec<f64>, Vec<f64>) {
    let m = ens.len();
    let mut quantiles = vec![[0.0f64; 9]; horizon];
    let mut lo = vec![0.0f64; horizon];
    let mut hi = vec![0.0f64; horizon];
    let mut col = vec![0.0f64; m];
    for h in 0..horizon {
        for (i, member) in ens.iter().enumerate() {
            col[i] = member[h];
        }
        col.sort_by(f64::total_cmp);
        for (qi, &q) in QUANTILE_LEVELS.iter().enumerate() {
            quantiles[h][qi] = interpolated_quantile(&col, q);
        }
        lo[h] = interpolated_quantile(&col, 0.025);
        hi[h] = interpolated_quantile(&col, 0.975);
    }
    (quantiles, lo, hi)
}

/// `numpy.quantile(sorted, q, method="linear")` on an already-sorted slice.
fn interpolated_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

// ── Domain metrics consolidated from the benches ─────────────────────────────
//
// These four were hand-rolled, identically, in `manufacturing_bench.rs`, `plantfold_bench.rs`
// and `energy_loop.rs`. One definition lives here now.

/// Variance-explained at a lag: `1 − mean((x[t+lag] − x[t])²) / (2·var(x))` — the ρ² gate for
/// whether a series carries forecastable structure at all (`manufacturing_bench`'s
/// `rho2(s, lag)`, gate `ρ² > 0.01`). For a stationary series this estimates the lag-`lag`
/// autocorrelation: ≈1 means the lag-`lag` difference is small against the series' own spread
/// (strong structure), ≈0 means it is as large as between two independent draws (a random walk
/// scores ≈0 at lag 1), negative when the differences dominate.
///
/// Returns NaN when the statistic is undefined: fewer than 4 overlapping pairs
/// (`series.len() <= lag + 3`), or a **constant series** — variance is zero, the ratio is
/// `0/0`, and clamping the denominator (the bench's `.max(1e-12)`) would return `1.0` and OPEN
/// the gate on a structureless flat line, exactly backwards. NaN fails every
/// `gate > threshold` comparison, so the gate SHUTS.
#[must_use]
pub fn rho2_lag(series: &[f64], lag: usize) -> f64 {
    let n = series.len().saturating_sub(lag);
    if n < 4 {
        return f64::NAN;
    }
    let mean = series.iter().sum::<f64>() / series.len() as f64;
    let mut num = 0.0;
    for i in 0..n {
        let dx = series[i + lag] - series[i];
        num += dx * dx;
    }
    let mut den = 0.0;
    for &x in series {
        let d = x - mean;
        den += d * d;
    }
    if den == 0.0 {
        return f64::NAN;
    }
    1.0 - (num / n as f64) / (2.0 * den / series.len() as f64)
}

/// The **merge/unfold signature-equality protocol** — the bit-exactness check the merge/unfold
/// claim stands on (`manufacturing_bench:64-74`, `plantfold_bench`, the F1–F5 evidence): `a`
/// folded over `[lo, mid)`, `b` over `[mid, hi)`, `full` over `[lo, hi)` of the same token
/// stream. Returns `(merged == full, (merged − b) == a)` where `merged = a ⊕ b`, both decided
/// by [`CastFold::signature`](crate::cast::model::CastFold::signature) — per-slot `(total
/// count, non-zero entries)`, so two models compare equal iff their counts are identical.
///
/// `a` is taken **by value** as the scratch `merged` is built in: `CastFold` is not `Clone`
/// and has no layout-only constructor (only
/// [`CastFold::new`](crate::cast::model::CastFold::new) /
/// [`CastFold::with_order`](crate::cast::model::CastFold::with_order) from a `Quantizer`), so
/// a `&CastFold` cannot be copied into a scratch model. Callers build `a` as a scratch —
/// exactly as the benches build `mmerged` — and the group law guarantees `merged ⊖ b` lands
/// back on `a`'s counts bit-for-bit, which is the second half of the check.
#[must_use]
pub fn merge_unfold_protocol(
    mut a: crate::cast::model::CastFold,
    b: &crate::cast::model::CastFold,
    full: &crate::cast::model::CastFold,
) -> (bool, bool) {
    let a_sig = a.signature();
    a.merge(b);
    let merge_ok = a.signature() == full.signature();
    a.unfold(b);
    let unfold_ok = a.signature() == a_sig;
    (merge_ok, unfold_ok)
}

/// Count of steps at-or-above `threshold`, and the series max — `energy_loop`'s
/// peak-over-threshold counting. The max of an empty series is `f64::NEG_INFINITY`.
#[must_use]
pub fn peak_over_threshold(series: &[f64], threshold: f64) -> (f64, usize) {
    let mut max = f64::NEG_INFINITY;
    let mut count = 0usize;
    for &x in series {
        if x > max {
            max = x;
        }
        if x >= threshold {
            count += 1;
        }
    }
    (max, count)
}

/// Model size in kB for bench reporting (`m.size_bytes() / 1024`).
#[must_use]
pub fn model_size_kb(m: &crate::cast::model::CastFold) -> usize {
    m.size_bytes() / 1024
}

#[cfg(test)]
mod tests {
    #[test]
    fn seasonal_error_skips_missing_values_like_gluonts() {
        // diffs at lag 1: |2-1|=1, NaN (skipped), NaN (skipped), |5-4|=1 -> mean 1.0, not NaN
        let x = [1.0, 2.0, f64::NAN, 4.0, 5.0];
        let e = super::seasonal_error(&x, 1);
        assert!((e - 1.0).abs() < 1e-12, "got {e}");
        // all pairs invalid -> NaN (nothing to scale by), never 0
        assert!(super::seasonal_error(&[f64::NAN, f64::NAN, f64::NAN], 1).is_nan());
    }

    use super::*;

    /// A one-member ensemble's CRPS is exactly its MAE — the estimator's defining degenerate case.
    #[test]
    fn crps_of_one_member_is_mae() {
        let ens = vec![vec![1.0, 2.0, 3.0]];
        let truth = vec![1.5, 2.5, 2.0];
        let want = (0.5 + 0.5 + 1.0) / 3.0;
        assert!((crps(&ens, &truth) - want).abs() < 1e-12);
    }

    /// A spread-out ensemble centred on the truth beats a confidently-wrong point forecast.
    #[test]
    fn crps_rewards_calibrated_spread() {
        let truth = vec![0.0];
        let sharp_wrong = vec![vec![2.0]];
        let spread_right = vec![vec![-1.0], vec![0.0], vec![1.0]];
        assert!(crps(&spread_right, &truth) < crps(&sharp_wrong, &truth));
    }

    /// Gaussian CRPS of a perfect forecast (σ → 0) equals MAE.
    #[test]
    fn gaussian_crps_perfect_is_mae() {
        let mu = vec![1.0, 2.0, 3.0];
        let sigma = vec![0.0, 0.0, 0.0];
        let truth = vec![1.5, 2.5, 2.0];
        let got = crps_gaussian(&mu, &sigma, &truth);
        let want = (0.5 + 0.5 + 1.0) / 3.0;
        assert!(
            (got - want).abs() < 1e-12,
            "gaussian CRPS with σ=0 should equal MAE"
        );
    }

    /// Gaussian CRPS with a calibrated spread is lower than a sharp-but-wrong one.
    #[test]
    fn gaussian_crps_rewards_calibrated_spread() {
        let sharp = crps_gaussian(&[2.0], &[0.01], &[0.0]);
        let spread = crps_gaussian(&[0.0], &[2.0], &[0.0]);
        assert!(
            spread < sharp,
            "a wide-but-calibrated forecast should beat a sharp-but-wrong one"
        );
    }

    /// Norm CDF is a proper CDF: monotonic, Φ(-∞)=0, Φ(0)=0.5, Φ(+∞)=1.
    #[test]
    fn norm_cdf_is_sane() {
        assert!((norm_cdf(-1e8) - 0.0).abs() < 1e-6);
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-6);
        assert!((norm_cdf(1e8) - 1.0).abs() < 1e-6);
        assert!(norm_cdf(-0.5) < norm_cdf(0.5));
    }

    /// Persistence repeats the last observation for the whole horizon.
    #[test]
    fn persistence_is_the_last_bar() {
        let cols = vec![vec![1.0, 2.0, 3.0, 9.0], vec![10.0, 20.0, 30.0, 90.0]];
        let p = persistence(&cols, 3, 2);
        assert_eq!(p, vec![vec![3.0, 30.0], vec![3.0, 30.0]]);
    }

    /// `normalize_freq` strips the numeric multiplier and anchor suffix, and folds pandas'
    /// newer lowercase aliases back to the classic ones — every case GIFT-Eval's own dataset
    /// list actually uses.
    #[test]
    fn normalize_freq_strips_multiplier_and_anchor() {
        assert_eq!(normalize_freq("H"), ("H", 1));
        assert_eq!(normalize_freq("15T"), ("T", 15));
        assert_eq!(normalize_freq("10S"), ("S", 10));
        assert_eq!(normalize_freq("W-FRI"), ("W", 1));
        assert_eq!(normalize_freq("A-DEC"), ("A", 1));
        assert_eq!(normalize_freq("Q-DEC"), ("Q", 1));
        assert_eq!(normalize_freq("min"), ("T", 1));
        assert_eq!(normalize_freq("h"), ("H", 1));
    }

    /// `seasonality_for_freq` matches gluonts' `DEFAULT_SEASONALITIES` at the base aliases, and
    /// divides down for a multiplier that evenly divides the base (`"2H"` → half of 24).
    #[test]
    fn seasonality_matches_gluonts_defaults() {
        assert_eq!(seasonality_for_freq("H"), 24);
        assert_eq!(seasonality_for_freq("D"), 1);
        assert_eq!(seasonality_for_freq("W"), 1);
        assert_eq!(seasonality_for_freq("M"), 12);
        assert_eq!(seasonality_for_freq("Q"), 4);
        assert_eq!(seasonality_for_freq("2H"), 12);
        // 15 evenly divides 1440 (T's base seasonality): 1440/15 = 96
        assert_eq!(seasonality_for_freq("15T"), 96);
        // 7 does not evenly divide 1440 -> gluonts falls back to 1
        assert_eq!(seasonality_for_freq("7T"), 1);
    }

    /// `seasonal_error` is the mean absolute lag-`m` difference, and falls back to lag 1 when
    /// the series is shorter than the requested seasonality.
    #[test]
    fn seasonal_error_matches_hand_computation() {
        let s = vec![1.0, 3.0, 2.0, 6.0, 5.0, 9.0];
        // lag 2: |2-1| + |6-3| + |5-2| + |9-6| = 1+3+3+3 = 10, over 4 terms -> 2.5
        assert!((seasonal_error(&s, 2) - 2.5).abs() < 1e-12);
        // seasonality longer than the series falls back to lag 1
        let short = vec![1.0, 4.0, 2.0];
        assert!((seasonal_error(&short, 100) - seasonal_error(&short, 1)).abs() < 1e-12);
    }

    /// `ensemble_quantiles`' interpolation matches `numpy.quantile(..., method="linear")` on a
    /// known small ensemble: sorted `[1,2,3,4,5]`, q=0.5 -> 3 exactly (falls on an order stat);
    /// q=0.1 -> interpolates between the 1st and 2nd order statistics.
    #[test]
    fn ensemble_quantiles_linear_interpolation() {
        let ens: Vec<Vec<f64>> = (1..=5).map(|v| vec![v as f64]).collect();
        let (q, lo, hi) = ensemble_quantiles(&ens, 1);
        assert!(
            (q[0][MEDIAN_IDX] - 3.0).abs() < 1e-12,
            "median of 1..5 is 3"
        );
        // numpy.quantile([1,2,3,4,5], 0.1) == 1.4
        assert!((q[0][0] - 1.4).abs() < 1e-9);
        // numpy.quantile([1,2,3,4,5], 0.025) == 1.1, 0.975 == 4.9
        assert!((lo[0] - 1.1).abs() < 1e-9);
        assert!((hi[0] - 4.9).abs() < 1e-9);
    }

    /// ND and the weighted quantile loss are a **ratio of sums**, which is NOT the same number
    /// as the mean of the per-cell ratios — this is the whole reason [`GiftAccum`] accumulates
    /// sums instead of averaging per-cell [`GiftRow`]s. Two windows with very different label
    /// magnitudes make the gap concrete: the mean-of-ratios would weight the small-magnitude
    /// window equally, but the ratio-of-sums lets the large-magnitude window dominate.
    #[test]
    fn nd_is_ratio_of_sums_not_mean_of_ratios() {
        let mut acc = GiftAccum::default();
        // window A: label 10, median forecast 12 -> abs error 2, ratio 0.2
        acc.update(&[12.0], &[[12.0; 9]], &[12.0], &[12.0], &[10.0], 1.0);
        // window B: label 1000, median forecast 900 -> abs error 100, ratio 0.1
        acc.update(&[900.0], &[[900.0; 9]], &[900.0], &[900.0], &[1000.0], 1.0);
        let row = acc.finish();
        let mean_of_ratios = (0.2 + 0.1) / 2.0;
        let ratio_of_sums = (2.0 + 100.0) / (10.0 + 1000.0);
        assert!((row.nd_median - ratio_of_sums).abs() < 1e-12);
        assert!(
            (row.nd_median - mean_of_ratios).abs() > 1e-6,
            "ND must not collapse to a mean of per-window ratios"
        );
    }

    /// A `label == 0 && pred == 0` cell (routine on a series like solar power that is exactly
    /// zero overnight) must NOT poison the whole task with `NaN` — it should be excluded from
    /// sMAPE's own mean (masked, matching `gluonts.ev`'s masked-array semantics) while every
    /// other metric that doesn't divide by `|label|+|pred|` stays unaffected by that cell's zero.
    #[test]
    fn zero_label_and_pred_does_not_poison_smape() {
        let mut acc = GiftAccum::default();
        // window A: both label and median forecast are exactly zero (the solar-at-night case)
        acc.update(&[0.0], &[[0.0; 9]], &[0.0], &[0.0], &[0.0], 1.0);
        // window B: an ordinary nonzero cell
        acc.update(&[9.0], &[[9.0; 9]], &[9.0], &[9.0], &[10.0], 1.0);
        let row = acc.finish();
        assert!(
            row.smape_median.is_finite(),
            "sMAPE must not be NaN when one cell is 0/0"
        );
        // sMAPE is masked down to just window B: 2*|10-9|/(10+9) = 2/19
        assert!((row.smape_median - 2.0 / 19.0).abs() < 1e-12);
        // MSE/MAE/ND are NOT masked — window A's (0,0) cell is a legitimate zero-error
        // contribution to those metrics, not an invalid one.
        assert!(row.mse_mean.is_finite());
        assert!((row.mae_median - 0.5).abs() < 1e-12); // (0 + 1) / 2
    }

    /// A label of exactly zero excludes that cell from MAPE specifically, independent of sMAPE.
    #[test]
    fn zero_label_masks_mape_only() {
        let mut acc = GiftAccum::default();
        acc.update(&[5.0], &[[5.0; 9]], &[5.0], &[5.0], &[0.0], 1.0); // label=0, pred=5 -> MAPE undefined, sMAPE fine
        acc.update(&[9.0], &[[9.0; 9]], &[9.0], &[9.0], &[10.0], 1.0);
        let row = acc.finish();
        assert!(row.mape_median.is_finite());
        // MAPE masked down to just the second cell: |10-9|/10 = 0.1
        assert!((row.mape_median - 0.1).abs() < 1e-12);
        // sMAPE sees both cells: 2*5/(0+5) = 2.0, and 2*1/19; mean of the two
        let want_smape = (2.0 * 5.0 / 5.0 + 2.0 * 1.0 / 19.0) / 2.0;
        assert!((row.smape_median - want_smape).abs() < 1e-12);
    }

    /// A `seasonal_error` of exactly zero (a flat window) excludes that cell from MASE and MSIS
    /// but leaves every other metric untouched.
    #[test]
    fn zero_seasonal_error_masks_mase_and_msis_only() {
        let mut acc = GiftAccum::default();
        acc.update(&[5.0], &[[5.0; 9]], &[5.0], &[5.0], &[7.0], 0.0); // seasonal_err=0
        acc.update(&[9.0], &[[9.0; 9]], &[9.0], &[9.0], &[10.0], 2.0);
        let row = acc.finish();
        assert!(row.mase_median.is_finite() && row.msis.is_finite());
        // masked down to just the second cell: MASE = |10-9|/2 = 0.5
        assert!((row.mase_median - 0.5).abs() < 1e-12);
        // MSE is NOT masked: mean of (7-5)^2=4 and (10-9)^2=1 -> 2.5
        assert!((row.mse_mean - 2.5).abs() < 1e-12);
    }

    /// `merge` folding two accumulators in two pieces must land exactly where updating one
    /// accumulator with both windows would — sums are associative, unlike the finished ratios.
    #[test]
    fn merge_matches_single_accumulator() {
        let mut whole = GiftAccum::default();
        whole.update(&[12.0], &[[12.0; 9]], &[12.0], &[12.0], &[10.0], 1.0);
        whole.update(&[900.0], &[[900.0; 9]], &[900.0], &[900.0], &[1000.0], 1.0);

        let mut a = GiftAccum::default();
        a.update(&[12.0], &[[12.0; 9]], &[12.0], &[12.0], &[10.0], 1.0);
        let mut b = GiftAccum::default();
        b.update(&[900.0], &[[900.0; 9]], &[900.0], &[900.0], &[1000.0], 1.0);
        a.merge(&b);

        assert_eq!(whole.finish(), a.finish());
    }
}

#[cfg(test)]
mod extended_tests {
    use super::*;
    use crate::cast::model::CastFold;
    use crate::cast::quantize::Quantizer;
    use crate::cast::Coding;

    fn series(n: usize) -> Vec<Vec<f64>> {
        vec![
            (0..n).map(|i| (i as f64 * 0.05).sin()).collect(),
            (0..n).map(|i| (i as f64 * 0.05).cos()).collect(),
        ]
    }

    /// A constant series has zero variance, so ρ² is `0/0` — undefined, reported as NaN, which
    /// keeps the ρ² gate SHUT on structureless data (see [`rho2_lag`]'s doc). Too-short windows
    /// are NaN regardless of content.
    #[test]
    fn rho2_constant_series_is_nan() {
        assert!(rho2_lag(&[1.0; 10], 1).is_nan());
        assert!(rho2_lag(&[1.0, 2.0, 3.0, 4.0], 1).is_nan());
    }

    /// On a smooth sinusoid the lag-1 difference is tiny against the series' own spread, so ρ²
    /// sits strictly inside (0, 1) — the gate OPEN.
    #[test]
    fn rho2_of_sinusoid_is_in_unit_interval() {
        let x: Vec<f64> = (0..500).map(|t| (t as f64 * 0.1).sin()).collect();
        let r = rho2_lag(&x, 1);
        assert!(r > 0.0 && r < 1.0, "ρ²(sin, lag 1) = {r}");
    }

    #[test]
    fn peak_over_threshold_counts_and_maxes() {
        assert_eq!(peak_over_threshold(&[1.0, 5.0, 2.0, 6.0], 3.0), (6.0, 2));
        assert_eq!(peak_over_threshold(&[], 0.0), (f64::NEG_INFINITY, 0));
    }

    /// The merge/unfold claim end to end on a small synthetic series: `a` over `[hist, mid)`,
    /// `b` over `[mid, n)`, `full` over `[hist, n)` — merged must equal full bit-for-bit, and
    /// unfolding `b` must revert to `a` bit-for-bit.
    #[test]
    fn merge_unfold_protocol_is_bit_exact() {
        let cols = series(600);
        let q = Quantizer::fit(&cols, 16, 4, 10, Coding::Delta);
        let toks = q.encode(&cols);
        let (hist, mid) = (2, toks.n / 2);

        let mut a = CastFold::new(&q, hist);
        a.fold_tokens(&toks, hist, mid);
        let mut b = CastFold::new(&q, hist);
        b.fold_tokens(&toks, mid, toks.n);
        let mut full = CastFold::new(&q, hist);
        full.fold_tokens(&toks, hist, toks.n);

        assert_eq!(merge_unfold_protocol(a, &b, &full), (true, true));
    }

    #[test]
    fn model_size_kb_is_size_bytes_over_1024() {
        let cols = series(600);
        let q = Quantizer::fit(&cols, 16, 4, 10, Coding::Delta);
        let mut m = CastFold::new(&q, 2);
        m.fold(&q, &cols);
        assert_eq!(model_size_kb(&m), m.size_bytes() / 1024);
    }
}
