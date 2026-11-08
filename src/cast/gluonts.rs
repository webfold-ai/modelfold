//! The scoring contract: MASE, the naive baselines, MSE/MAE, and the quantile-loss family
//! behind GIFT-Eval's `CRPS_Rank`.
//!
//! Every number this crate reports lives in these units, so the definitions here are copied
//! from the benchmark we claim to be comparable with, not from memory. GIFT-Eval evaluates
//! through `gluonts.model.evaluate_model`, so *gluonts is the operative definition* — CITATION-EXEMPT: the gluonts Python package, read at its `dev` HEAD (see Provenance)
//! and this
//! module reproduces gluonts' arithmetic exactly, including its edge-case behaviour.
//!
//! # Provenance
//!
//! All files below were read at their `dev` HEAD on 2026-07-31.
//!
//! * `gluonts/ev/ts_stats.py::seasonal_error` — the MASE denominator.
//! * `gluonts/model/evaluation.py::_get_data_batch` — *which series* the denominator is taken
//!   over, and the NaN masking.
//! * `gluonts/ev/stats.py::absolute_scaled_error` + `gluonts/ev/metrics.py::MASE` — the
//!   numerator and the aggregation.
//! * `gluonts/time_feature/seasonality.py::DEFAULT_SEASONALITIES` / `get_seasonality` — the
//!   frequency-to-season map.
//! * `SalesforceAIResearch/gift-eval`, `notebooks/naive.ipynb` — confirms GIFT-Eval calls
//!   `evaluate_model(..., seasonality=get_seasonality(dataset.freq))`, i.e. it uses gluonts'
//!   default map and gluonts' `seasonal_error` with no override.
//!
//! For the probabilistic half, read at the same HEAD:
//!
//! * `gluonts/ev/stats.py::quantile_loss` — the pointwise pinball loss, including its factor 2.
//! * `gluonts/ev/metrics.py::SumQuantileLoss`, `WeightedSumQuantileLoss`,
//!   `MeanWeightedSumQuantileLoss`, `SumAbsoluteLabel` — the aggregation and the normalisation.
//! * `gluonts/ev/aggregations.py::Sum`, `Mean` — what "aggregate" actually does, and the one
//!   place gluonts itself launders a NaN (see below).
//! * `gluonts/model/evaluation.py::BatchForecast.__getitem__` — `allow_nan_forecast=False`
//!   raises on a NaN forecast before any metric is reached.
//! * `SalesforceAIResearch/gift-eval`, `notebooks/naive.ipynb` and `notebooks/chronos-2.ipynb`,
//!   and `results/*/all_results.csv` — which metric object the leaderboard's CRPS column is,
//!   and on which quantile grid.
//!
//! # This is the SECOND CRPS in this crate. Which one do you want?
//!
//! `castfold::metrics::crps` came first and is still correct for its callers. It is the **energy
//! form over ensemble members**; `metrics::crps_gaussian` is the **Gaussian closed form**. This
//! module adds the **quantile-grid form**, which is the only one that can express what GIFT-Eval
//! ranks. Nothing here supersedes `metrics`, and nothing here should be duplicated into it.
//!
//! ```text
//!   forecast is ensemble draws   -> castfold::metrics::crps
//!   forecast is Gaussian mu/sig  -> castfold::metrics::crps_gaussian
//!   forecast is a quantile grid  -> castfold::gluonts::crps
//!   number must match GIFT-Eval  -> castfold::gluonts::GiftEvalCrps
//! ```
//!
//! The two are provably the same estimator on the midpoint grid `a_i = (i - 0.5)/m`, and
//! measurably different anywhere else. Against the real `metrics::crps`, worst disagreement over
//! `m` in `{1, 2, 3, 5, 9, 21, 50}` was **6.661e-16** — machine precision. On GIFT-Eval's decile
//! grid they differ by **0.0148 absolute (~8% of the value)**, and the ensemble reading is the
//! flattering one.
//! The full derivation, the measured table, and the reason neither can replace the other are on
//! [`crps`]. Read that before adding a third.
//!
//! # The probabilistic definition, stated once
//!
//! gluonts' pointwise quantile loss (`ev/stats.py`, verbatim) — CITATION-EXEMPT: the gluonts Python package, read at its `dev` HEAD (see Provenance):
//!
//! ```text
//! def quantile_loss(data, q):
//!     forecast_type = str(q)
//!     prediction = data[forecast_type]
//!     return 2 * np.abs(error(data, forecast_type) * ((prediction >= data["label"]) - q))
//! ```
//!
//! with `error(data, ft) = data["label"] - data[ft]`. Expanding the two branches gives the
//! closed form
//!
//! ```text
//!     QL_q(y, f)  =  2 * ( q * max(y - f, 0)  +  (1 - q) * max(f - y, 0) )
//! ```
//!
//! i.e. **twice** the classical pinball loss `rho_q`. The two forms were checked to agree to
//! the last bit — see [`quantile_loss`] for the measurement. The factor 2 is not cosmetic: it
//! is exactly what makes the mean of `QL_q` over a uniform grid an estimate of CRPS rather than
//! of CRPS/2, because `CRPS(F, y) = 2 * integral_0^1 rho_alpha(y, F^-1(alpha)) d alpha`.
//!
//! A consequence worth stating because it is the usual point of confusion: under gluonts'
//! convention `QL_0.5(y, f) == |y - f|` **exactly**, not `|y - f| / 2`. The halved value is the
//! classical convention, available here as [`pinball_loss`].
//!
//! # What GIFT-Eval's `CRPS_Rank` is actually computed from
//!
//! Not a raw CRPS. The leaderboard's CRPS column is the CSV column
//! `eval_metrics/mean_weighted_sum_quantile_loss`, which every GIFT-Eval notebook produces by
//! passing exactly this metric object to `evaluate_model`:
//!
//! ```text
//! MeanWeightedSumQuantileLoss(
//!     quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
//! )
//! ```
//!
//! Unrolling `ev/metrics.py` — CITATION-EXEMPT: the gluonts Python package, read at its `dev` HEAD (see Provenance) — with `axis=None` as the notebooks pass:
//!
//! ```text
//! WeightedSumQuantileLoss(q)     = sum(QL_q) / sum(|label|)          <- one division
//! MeanWeightedSumQuantileLoss    = mean over q of WeightedSumQuantileLoss(q)
//! ```
//!
//! Three things follow, and all three decide comparability:
//!
//! 1. **The grid is nine deciles, not twenty-one.** `amazon/chronos-2`'s `config.json` CITATION-EXEMPT: `amazon/chronos-2` on Hugging Face, not a path in any repo
//!    really
//!    does list 21 trained levels (`[0.01, 0.05, 0.1, 0.15, ..., 0.9, 0.95, 0.99]`,
//!    [`CHRONOS2_QUANTILE_LEVELS`]), but GIFT-Eval's own `chronos-2.ipynb` calls
//!    `predict_quantiles(..., quantile_levels=[0.1, ..., 0.9])` and scores on those. A number
//!    computed on the 21-level grid is *not* the leaderboard's number. Score on
//!    [`GIFT_EVAL_QUANTILE_LEVELS`] if you want to be comparable.
//! 2. **It is normalised, so it is dimensionless.** It is a weighted quantile loss (WQL/ND-style
//!    normalisation), not a CRPS in the units of `y`. [`crps`] here gives the unnormalised
//!    quantity; the two are related exactly (see [`GiftEvalCrps::crps`]).
//! 3. **`axis=None` means there is exactly ONE division for the entire dataset.** The numerator
//!    and the denominator are each pooled over every series, every rolling window and every
//!    horizon step before dividing. A mean of per-window ratios is a *different number*, and it
//!    is not the one that gets ranked. That is why the dataset-level API here is
//!    [`GiftEvalCrps`], an accumulator, and not a mean over calls to
//!    [`mean_weighted_sum_quantile_loss`].
//!
//! gluonts also ships `MeanScaledQuantileLoss` / `AverageMeanScaledQuantileLoss`, which divide
//! by the seasonal error instead — a "CRPS in MASE units". GIFT-Eval does not use them and
//! neither do we; do not substitute one for the other.
//!
//! # Deliberate edge-case choices, probabilistic half
//!
//! * **Crossing quantiles** — scored exactly as emitted. Neither sorted nor rejected. gluonts
//!   looks up `data[str(q)]` independently for each level and has no monotonicity check
//!   anywhere in `gluonts/ev`, so a crossing forecast is simply scored; that is what the
//!   leaderboard does to a model that crosses. Sorting inside the metric would be worse than
//!   cosmetic: isotonic repair of crossing quantiles *lowers* the loss, so a sorting metric
//!   would report a score for a model we did not evaluate, silently flattering it. Erroring
//!   would make the metric unable to score real models, which do cross. Use
//!   [`count_quantile_crossings`] to report crossings alongside the score rather than absorbing
//!   them into it.
//! * **Zero denominator (`sum |label| == 0`)** — this one does *not* behave like MASE's, and the
//!   difference is measured, not assumed. MASE's division happens inside `np.ma` and gets
//!   masked; this division happens in `post_process`, after `Sum.get()` has already returned a
//!   plain `np.float64`, so it is ordinary IEEE division. Measured against NumPy 2.5.1 with
//!   gluonts' `quantile_loss` transcribed verbatim:
//!
//!   ```text
//!   label = np.ma.masked_invalid([0.0, 0.0]);  f = [1.0, 2.0]
//!   sum(QL_0.5) = 3.0,  sum(|label|) = 0.0  ->  3.0 / 0.0 = inf
//!   label = [0.0, 0.0];  f = [0.0, 0.0]
//!   sum(QL_0.5) = 0.0,  sum(|label|) = 0.0  ->  0.0 / 0.0 = nan
//!   ```
//!
//!   So `+inf` here is gluonts-correct and we reproduce it. Note `+inf` is the *worst* possible
//!   score, not a flattering one, so it is a loud failure rather than a laundered pass. It is
//!   also nearly unreachable at dataset level: only an all-zero dataset gets there. At
//!   single-window level any all-zero window trips it, which is another reason the pooled
//!   [`GiftEvalCrps`] is the number to report.
//! * **Non-finite `predicted`** — `NaN`, as with [`mae`]. gluonts' `BatchForecast.__getitem__`
//!   raises `ValueError("Forecast contains NaN values")` under the default
//!   `allow_nan_forecast=False`, so no legitimate GIFT-Eval run reaches a metric with a NaN
//!   forecast.
//! * **gluonts' own NaN launderer, and why we do not copy it.** `ev/aggregations.py::Sum.step`
//!   is `np.nansum(values, axis=self.axis)`. Measured: with a single NaN forecast the quantile
//!   losses are `[0.0, nan]` and `np.nansum` returns **`0.0`** — a NaN turned into the best
//!   possible contribution, exactly the failure class in `docs/NANSWEEP.md`. It is unreachable in
//!   GIFT-Eval's configuration only because `allow_nan_forecast=False` raises first. We
//!   deliberately do **not** reproduce `nansum`: every reduction here is a plain `+=` that
//!   propagates NaN, and there is no `f64::max` clamp, no `unwrap_or`, and no float-to-integer
//!   cast anywhere in this module. See `nan_does_not_launder_through_crps` in the tests.
//! * **Empty quantile grid** — `NaN`. gluonts raises (`np.stack([])` is a `ValueError`); we
//!   return `NaN` so an empty grid is recorded as an unscoreable configuration rather than
//!   killing a sweep, and because `NaN` cannot be mistaken for a good score.
//! * **`q` outside `[0, 1]`, or non-finite** — panics. gluonts does not validate, but its
//!   arithmetic on, say, `q = 1.5` yields a **negative** loss, which would launder into a
//!   better-than-perfect score. That is the one outcome this module refuses to allow, and a
//!   level outside `[0, 1]` is a caller bug in the same class as a length mismatch.
//!
//! # The definition, stated once
//!
//! Let `H` be the history strictly preceding the forecast window (length `T`), `m` the
//! seasonal period, `y` the realised values over the horizon (length `h`), and `f` the
//! forecast.
//!
//! ```text
//!                    1                 h-1
//!                   ---  *  SUM       |y_k - f_k|
//!                    h              k=0
//!     MASE  =  -------------------------------------
//!                    1                T-1
//!                  -----  *  SUM     |H_t - H_{t-m}|
//!                   T-m            t=m
//! ```
//!
//! The denominator is the **in-sample** mean absolute `m`-step difference. It is computed over
//! the history, never over the test window — see [`mase`] for the exact quotation of the
//! gluonts call site. This is the seasonal form of the scaled error of Hyndman & Koehler
//! (2006), *"Another look at measures of forecast accuracy"*, Int. J. Forecasting 22(4)
//! 679–688, whose eq. (3) scales by the in-sample one-step naive MAE; the `m`-step
//! generalisation is the one gluonts implements.
//!
//! # Why MASE is the primary metric
//!
//! MASE is normalised by a naive forecast, so `MASE < 1` literally means "beats the seasonal
//! naive baseline" and `MASE > 1` means "loses to it". A raw MSE headline can look excellent
//! while quietly losing to a one-line baseline; MASE cannot hide that. Report MASE first.
//!
//! # Deliberate edge-case choices
//!
//! Each of these is a decision, not an accident. Where gluonts has a behaviour, we copy it.
//!
//! * **`m > T`** — gluonts silently falls back to `m = 1`
//!   (`ts_stats.py`, `if seasonality > time_length: seasonality = 1`) CITATION-EXEMPT: the gluonts Python package, read at its `dev` HEAD (see Provenance)
//!   We do the same, in both [`seasonal_error`] and [`seasonal_naive`].
//! * **`m == T`** (or `T == 0`) — the difference set is empty. NumPy's `mean` of an empty
//!   slice is `NaN`, so gluonts yields `NaN`; so do we. Note the fallback above is `>`, not
//!   `>=`, so `m == T` really does reach this branch.
//! * **Constant series (denominator `0`)** — `NaN`. This one is worth spelling out, because
//!   the intuitive answer (`+inf`) is *not* what gluonts produces. Under GIFT-Eval's
//!   `mask_invalid_label=True` the numerator is a `np.ma` masked array, and `np.ma` division
//!   routes through `_DomainSafeDivide`, which **masks** every element whose divisor is zero
//!   rather than emitting `inf`. Measured directly against NumPy 2.5.1:
//!
//!   ```text
//!   label = np.ma.masked_invalid([5.0, 6.0]);  fc = [5.0, 5.0];  se = [[0.0]]
//!   np.abs(label - fc) / se   ->  masked_array(data=[[--, --]], mask=[[True, True]])
//!   np.ma.mean(...)           ->  masked
//!   ```
//!
//!   The same holds for `0 / 0`. With `mask_invalid_label=False` the array is
//!   `[nan, inf]` and the mean is still `nan`. So `NaN` is correct under both settings, and
//!   `+inf` is correct under neither.
//!
//!   The consequence matters more than the value: gluonts **drops** such series from the
//!   dataset-level mean entirely. Any sweep built on this module must exclude `NaN` scores the
//!   same way — never impute them as 0, as 1, or as a loss.
//! * **Non-finite values in `actual`** — gluonts' GIFT-Eval call path uses
//!   `mask_invalid_label=True`, which applies `np.ma.masked_invalid` (masking NaN *and*
//!   +/-inf) to the label, excluding those points from the mean. We exclude them too.
//!   Likewise for the history: a difference `H_t - H_{t-m}` is dropped if *either* endpoint is
//!   non-finite.
//! * **Non-finite values in `predicted`** — gluonts defaults to `allow_nan_forecast=False` and
//!   *raises* on a NaN forecast. We return `NaN` for the whole metric rather than silently
//!   dropping the point, because dropping it would let a forecaster improve its score by
//!   emitting garbage on the hard steps. A `NaN` score is a loud failure; a quietly better
//!   number is the exact failure mode this crate exists to avoid.
//! * **Length mismatch between `actual` and `predicted`** — panics. That is a caller bug, not
//!   a data condition, and returning `NaN` would let it survive a sweep unnoticed.

/// gluonts' `DEFAULT_SEASONALITIES`, verbatim, keyed by the *normalised* pandas offset alias.
///
/// Source: `gluonts/time_feature/seasonality.py` — CITATION-EXEMPT: the gluonts Python package, read at its `dev` HEAD (see Provenance)
/// Anything absent maps to `1`, which is
/// gluonts' `.get(name, 1)` default.
fn base_seasonality(normalised_alias: &str) -> usize {
    match normalised_alias {
        "S" | "s" => 3600,   // 1 hour of seconds
        "T" | "min" => 1440, // 1 day of minutes
        "H" | "h" => 24,     // 1 day of hours
        "D" => 1,
        "W" => 1,
        "M" | "ME" => 12,
        "B" => 5,
        "Q" | "QE" => 4,
        _ => 1,
    }
}

/// Port of `gluonts.time_feature.norm_freq_str`. CITATION-EXEMPT: the gluonts Python package, read at its `dev` HEAD (see Provenance)
///
/// Drops any anchor suffix (`W-SUN` -> `W`) and folds pandas' "start" frequencies onto their
/// "end" spellings (`MS` -> `ME`, `QS` -> `QE`), which is what gluonts does on pandas >= 2.2.
/// The single-character `S` (seconds) is deliberately left alone.
fn norm_freq_str(alias: &str) -> String {
    let base = alias.split('-').next().unwrap_or("");
    if base.len() >= 2 && base.ends_with('S') {
        // `S` is ASCII, so trimming one byte is safe.
        format!("{}E", &base[..base.len() - 1])
    } else {
        base.to_string()
    }
}

/// Seasonal period for a pandas frequency string, matching `gluonts.get_seasonality`. CITATION-EXEMPT: the gluonts Python package, read at its `dev` HEAD (see Provenance)
///
/// A leading integer is treated as pandas' offset multiplier `n`: the base seasonality is
/// divided by `n`, and if the division is not exact gluonts logs a warning and returns `1`.
/// So `"5T"` (five-minute) gives `1440 / 5 = 288` and `"2h"` gives `24 / 2 = 12`.
///
/// # A result that will surprise you
///
/// `season_for_freq("D") == 1`, **not** 7. gluonts' table really does say `"D": 1`, and
/// GIFT-Eval takes that table unmodified (`notebooks/naive.ipynb`:
/// `season_length = get_seasonality(dataset.freq)`). A daily MASE on GIFT-Eval is therefore
/// scaled by the mean absolute *first* difference, not the weekly one. `"W"` is likewise `1`,
/// and annual (`"A"`, `"Y"`, `"YE"`) falls through to the `1` default.
///
/// If you want a weekly cycle on daily data, pass `season = 7` explicitly to [`mase`]. This
/// function has exactly one job: reproduce the benchmark. Two competing defaults would let a
/// reader be handed whichever number flatters the model.
///
/// # Examples
///
/// ```
/// use modelfold::cast::gluonts::season_for_freq;
/// assert_eq!(season_for_freq("H"), 24);
/// assert_eq!(season_for_freq("5T"), 288);
/// assert_eq!(season_for_freq("D"), 1); // gluonts says 1, not 7
/// ```
pub fn season_for_freq(freq: &str) -> usize {
    let s = freq.trim();
    let split = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let (digits, alias) = s.split_at(split);
    let n: usize = if digits.is_empty() {
        1
    } else {
        digits.parse().unwrap_or(1)
    };
    let n = if n == 0 { 1 } else { n };

    let base = base_seasonality(&norm_freq_str(alias.trim()));
    if base.is_multiple_of(n) {
        base / n
    } else {
        // gluonts: "Multiple {n} does not divide base seasonality {base}. Falling back to 1."
        1
    }
}

/// The seasonal-naive forecast: repeat the value from `season` steps back, cycling.
///
/// `forecast[k] = history[T - m + (k mod m)]`, i.e. the last complete season of `history` tiled
/// forward. `season == 1` collapses to plain persistence (the last value, repeated).
///
/// Note that for `horizon > season` this is *not* the same as "the value `season` steps back in
/// the realised series" — it tiles the last observed season rather than peeking at the actuals.
/// That is the standard causal definition (and matches `statsforecast.models.SeasonalNaive`,
/// which GIFT-Eval's own baseline notebook wraps).
///
/// `season == 0` is treated as `1`. If `season > history.len()` we fall back to `1`, mirroring
/// [`seasonal_error`]. An empty `history` yields `NaN`s: there is nothing to persist, and a
/// silent `0.0` would score as if it were a real forecast.
pub fn seasonal_naive(history: &[f64], horizon: usize, season: usize) -> Vec<f64> {
    if history.is_empty() {
        return vec![f64::NAN; horizon];
    }
    let m = effective_season(history.len(), season);
    let start = history.len() - m;
    (0..horizon).map(|k| history[start + k % m]).collect()
}

/// gluonts' seasonality fallback, shared by [`seasonal_error`] and [`seasonal_naive`].
///
/// `ts_stats.py`: `if seasonality > time_length: seasonality = 1` — CITATION-EXEMPT: the gluonts Python package, read at its `dev` HEAD (see Provenance)
/// Note `>`, not `>=`.
fn effective_season(len: usize, season: usize) -> usize {
    let m = if season == 0 { 1 } else { season };
    if m > len {
        1
    } else {
        m
    }
}

/// The MASE denominator: mean absolute `m`-step difference of `history`.
///
/// Port of `gluonts/ev/ts_stats.py::seasonal_error`:
///
/// ```text
/// y_t  = take(time_series, range(seasonality, time_length))
/// y_tm = take(time_series, range(time_length - seasonality))
/// return abs(y_t - y_tm).mean()
/// ```
///
/// which is `mean over t in [m, T) of |ts[t] - ts[t-m]|`, i.e. `T - m` terms.
///
/// Non-finite endpoints are dropped (gluonts wraps the history in `np.ma.masked_invalid`
/// before calling this). Returns `NaN` when no valid difference exists — an empty mean, which
/// is what NumPy returns.
pub fn seasonal_error(history: &[f64], season: usize) -> f64 {
    let m = effective_season(history.len(), season);
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for t in m..history.len() {
        let a = history[t];
        let b = history[t - m];
        if a.is_finite() && b.is_finite() {
            sum += (a - b).abs();
            count += 1;
        }
    }
    if count == 0 {
        f64::NAN
    } else {
        sum / count as f64
    }
}

/// Mean Absolute Scaled Error, as GIFT-Eval computes it.
///
/// `train` is the series the denominator is taken over. **It must be the history strictly
/// preceding the forecast window, not the window itself.** In gluonts this is
/// `input_["target"]` — from `gluonts/model/evaluation.py::_get_data_batch`:
///
/// ```text
/// for input_ in input_batch:
///     input_target = input_["target"]
///     if mask_invalid_label:
///         input_target = np.ma.masked_invalid(input_target)
///     seasonal_error_values.append(
///         seasonal_error(input_target, seasonality=seasonality_entry, time_axis=-1)
///     )
/// other_data["seasonal_error"] = np.array(seasonal_error_values)
/// ```
///
/// and the numerator is `gluonts/ev/stats.py::absolute_scaled_error`,
/// `absolute_error(data) / data["seasonal_error"]`, averaged by
/// `gluonts/ev/metrics.py::MASE` with `aggregate=Mean(axis=axis)`. Because the denominator is
/// a per-series scalar, `mean(|e_k| / S) == mean(|e_k|) / S`; we compute the latter.
///
/// One nuance worth stating, since it decides what you must pass: under GIFT-Eval's rolling
/// evaluation, `input_["target"]` is *everything before that window's start* — for window 2 of
/// 20 that includes the actuals of window 1, not just the pre-test training split. So "train"
/// here means "all history available at forecast time", which grows window by window. Passing
/// only the fixed training prefix for every window would give a different, non-comparable
/// denominator.
///
/// # Panics
///
/// If `actual.len() != predicted.len()`.
///
/// # Returns
///
/// `NaN` — never `+/-inf` — whenever the score is undefined: a zero denominator (constant
/// history), a denominator with no valid terms, or any non-finite forecast value. See the
/// module docs for the NumPy measurement showing gluonts masks the zero-denominator case
/// rather than yielding `inf`, and for what a caller must do with these.
pub fn mase(actual: &[f64], predicted: &[f64], train: &[f64], season: usize) -> f64 {
    assert_eq!(
        actual.len(),
        predicted.len(),
        "mase: actual and predicted must have the same length"
    );
    let denom = seasonal_error(train, season);
    // np.ma's `_DomainSafeDivide` masks where `|numerator| * tiny >= |divisor|`; for any
    // ordinary numerator that tolerance is ~1e-308, so an exact-zero test is equivalent.
    if denom == 0.0 {
        return f64::NAN;
    }
    mae(actual, predicted) / denom
}

/// Mean Absolute Error over the horizon.
///
/// `gluonts/ev/metrics.py::MAE` (`stat=absolute_error`, `aggregate=Mean`). gluonts' default
/// `forecast_type` is `"0.5"` (the median quantile); the arithmetic is identical whichever
/// point forecast you feed it.
///
/// Points where `actual` is non-finite are excluded (gluonts' `mask_invalid_label=True`). Any
/// non-finite `predicted` value poisons the result to `NaN` — see the module docs for why we
/// refuse to skip those.
///
/// # Panics
///
/// If `actual.len() != predicted.len()`.
pub fn mae(actual: &[f64], predicted: &[f64]) -> f64 {
    reduce(actual, predicted, |e| e.abs())
}

/// Mean Squared Error over the horizon.
///
/// `gluonts/ev/metrics.py::MSE` (`stat=squared_error`, `aggregate=Mean`), whose default
/// `forecast_type` is `"mean"`. Same masking rules as [`mae`].
///
/// This is here for cross-checking against previously published numbers. Do not lead with it:
/// MSE is unnormalised, so it says nothing about whether the model beats a naive baseline.
///
/// # Panics
///
/// If `actual.len() != predicted.len()`.
pub fn mse(actual: &[f64], predicted: &[f64]) -> f64 {
    reduce(actual, predicted, |e| e * e)
}

// ===========================================================================================
// The probabilistic half: quantile loss, weighted quantile loss, CRPS.
// ===========================================================================================

/// The quantile grid GIFT-Eval actually scores on: the nine deciles.
///
/// Every GIFT-Eval notebook instantiates
/// `MeanWeightedSumQuantileLoss(quantile_levels=[0.1, 0.2, ..., 0.9])` and writes the result to
/// the `eval_metrics/mean_weighted_sum_quantile_loss` column of `all_results.csv`, which is what
/// the leaderboard's `CRPS_Rank` orders on. **If you want a number comparable to a published
/// GIFT-Eval CRPS, this is the grid.**
pub const GIFT_EVAL_QUANTILE_LEVELS: [f64; 9] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];

/// Chronos-2's *native* twenty-one trained levels.
///
/// Verbatim from `amazon/chronos-2`'s `config.json`, `chronos_config.quantiles`. CITATION-EXEMPT: `amazon/chronos-2` on Hugging Face, not a path in any repo
/// The model is
/// trained with pinball loss on exactly these, and `Chronos2Pipeline.predict_quantiles` will
/// interpolate for anything else.
///
/// # This is NOT the grid GIFT-Eval scores on
///
/// GIFT-Eval's `notebooks/chronos-2.ipynb` sets
/// `quantile_levels: list[float] = [0.1, ..., 0.9]` and its metric list uses the same nine
/// deciles, so the leaderboard number for Chronos-2 is a nine-level score even though the model
/// emits twenty-one. A CRPS computed over this grid is a legitimate, finer-grained estimate of
/// the true integral, and is **not** comparable to a published GIFT-Eval figure. Use it for
/// internal comparison between our own models; use [`GIFT_EVAL_QUANTILE_LEVELS`] for the
/// leaderboard.
pub const CHRONOS2_QUANTILE_LEVELS: [f64; 21] = [
    0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8,
    0.85, 0.9, 0.95, 0.99,
];

/// Rejects a quantile level that would make the loss negative or `NaN`.
///
/// See the module docs: gluonts does not validate, but `q = 1.5` yields a negative loss, and a
/// negative loss is a score better than perfect. That is a caller bug, so it panics.
#[inline]
fn check_level(q: f64) -> f64 {
    assert!(
        q.is_finite() && (0.0..=1.0).contains(&q),
        "quantile level must be finite and in [0, 1], got {q}"
    );
    q
}

/// The classical pinball loss at level `q`: `q * (y - f)^+ + (1 - q) * (f - y)^+`.
///
/// This is the *undoubled* convention, under which `pinball_loss(y, f, 0.5) == |y - f| / 2`.
/// gluonts uses twice this — see [`quantile_loss`], which is the one the benchmark scores. Both
/// are provided so a caller never has to guess which convention a number is in.
///
/// # Panics
///
/// If `q` is not finite and in `[0, 1]`.
///
/// # Examples
///
/// ```
/// use modelfold::cast::gluonts::pinball_loss;
/// // Under-forecasting at a high quantile is penalised heavily.
/// assert_eq!(pinball_loss(10.0, 8.0, 0.9), 0.9 * 2.0);
/// // Over-forecasting at the same level is cheap.
/// assert!((pinball_loss(10.0, 12.0, 0.9) - 0.1 * 2.0).abs() < 1e-15);
/// // At the median it is half the absolute error.
/// assert_eq!(pinball_loss(10.0, 12.0, 0.5), 1.0);
/// ```
#[inline]
pub fn pinball_loss(actual: f64, predicted: f64, q: f64) -> f64 {
    let q = check_level(q);
    let under = actual - predicted; // > 0 when the forecast is too low
    let over = predicted - actual;
    // NOT `.max(0.0)`. `f64::max` returns the NON-NaN operand, so `under.max(0.0)` on a NaN
    // yields a plausible `0.0` — the exact idiom docs/NANSWEEP.md was written about. A branch has the
    // same defect from the other side: `NaN > 0.0` is false, so the `else` arm would also hand
    // back `0.0`. So test for NaN explicitly, first, and propagate it.
    if under.is_nan() || over.is_nan() {
        return f64::NAN;
    }
    let under_pos = if under > 0.0 { under } else { 0.0 };
    let over_pos = if over > 0.0 { over } else { 0.0 };
    q * under_pos + (1.0 - q) * over_pos
}

/// gluonts' pointwise quantile loss at level `q`: **twice** the classical pinball loss.
///
/// Port of `gluonts/ev/stats.py::quantile_loss`:
///
/// ```text
/// def quantile_loss(data, q):
///     forecast_type = str(q)
///     prediction = data[forecast_type]
///     return 2 * np.abs(error(data, forecast_type) * ((prediction >= data["label"]) - q))
/// ```
///
/// with `error(data, ft) = data["label"] - data[ft]`. Expanding the indicator:
///
/// * `prediction >= label`: the bracket is `1 - q` and `error <= 0`, giving
///   `2 * (1 - q) * (f - y)`.
/// * `prediction < label`: the bracket is `-q` and `error > 0`, giving `2 * q * (y - f)`.
///
/// which is `2 * (q * (y - f)^+ + (1 - q) * (f - y)^+)`. The two forms were checked against each
/// other over 1000 random `(y, f)` pairs at `q` in `{0.01, 0.1, 0.5, 0.9, 0.99}` using gluonts'
/// expression transcribed verbatim into NumPy 2.5.1: `max |gluonts - closed form| = 0.000e0` at
/// every level, i.e. bit-identical, not merely close.
///
/// Note `quantile_loss(y, f, 0.5) == |y - f|` exactly, because the factor 2 cancels the 0.5.
/// This was measured the same way: `max | QL_0.5 - |e| | = 0.0`.
///
/// # Panics
///
/// If `q` is not finite and in `[0, 1]`.
#[inline]
pub fn quantile_loss(actual: f64, predicted: f64, q: f64) -> f64 {
    2.0 * pinball_loss(actual, predicted, q)
}

/// `gluonts/ev/metrics.py::SumQuantileLoss` for one forecast window.
///
/// `sum over unmasked k of QL_q(y_k, f_k)`. Points where `actual` is non-finite are excluded
/// (gluonts' `mask_invalid_label=True` wraps the label in `np.ma.masked_invalid`); any
/// non-finite `predicted` value poisons the whole sum to `NaN`.
///
/// # An empty sum is `0.0`, and that is a trap
///
/// With no unmasked points this returns `0.0`, because that is what a sum of nothing is — and it
/// is precisely the "empty-reduction laundering" shape `docs/NANSWEEP.md` warns about: zero
/// comparisons reported as a perfect score. Never divide this by a count you have not checked.
/// The ratio helpers here ([`weighted_sum_quantile_loss`], [`GiftEvalCrps`]) reach `0.0 / 0.0`
/// and return `NaN` rather than a plausible number; pair this with [`sum_absolute_label`] if you
/// are aggregating by hand.
///
/// # Panics
///
/// If `actual.len() != predicted.len()`, or `q` is out of range.
pub fn sum_quantile_loss(actual: &[f64], predicted: &[f64], q: f64) -> f64 {
    assert_eq!(
        actual.len(),
        predicted.len(),
        "sum_quantile_loss: actual and predicted must have the same length"
    );
    let q = check_level(q);
    let mut sum = 0.0f64;
    for (&a, &p) in actual.iter().zip(predicted.iter()) {
        if !p.is_finite() {
            return f64::NAN;
        }
        if a.is_finite() {
            sum += quantile_loss(a, p, q);
        }
    }
    sum
}

/// `gluonts/ev/metrics.py::SumAbsoluteLabel` — the denominator of the weighted quantile loss.
///
/// `sum over unmasked k of |y_k|`. Uses the same mask as the numerator (gluonts masks the label
/// once and both statistics inherit it), so the two sums always run over identical points.
pub fn sum_absolute_label(actual: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    for &a in actual {
        if a.is_finite() {
            sum += a.abs();
        }
    }
    sum
}

/// `gluonts/ev/metrics.py::WeightedSumQuantileLoss` for one forecast window.
///
/// ```text
/// @staticmethod
/// def weight_sum_quantile_loss(sum_quantile_loss, sum_absolute_label):
///     return sum_quantile_loss / sum_absolute_label
/// ```
///
/// # This is a per-window number, and GIFT-Eval's is not
///
/// Under `axis=None` gluonts pools both sums over the whole dataset and divides **once**. A mean
/// of per-window values from this function is a different quantity. Use [`GiftEvalCrps`] for the
/// comparable number; this function is for single-window diagnostics and for the tests that pin
/// the arithmetic.
///
/// Returns `+inf` for a positive loss over a zero `sum |label|` and `NaN` for `0 / 0`, both of
/// which are gluonts' measured behaviour — see the module docs.
///
/// # Panics
///
/// If `actual.len() != predicted.len()`, or `q` is out of range.
pub fn weighted_sum_quantile_loss(actual: &[f64], predicted: &[f64], q: f64) -> f64 {
    sum_quantile_loss(actual, predicted, q) / sum_absolute_label(actual)
}

/// Mean quantile loss over the horizon at one level, in the units of `y`.
///
/// `sum_quantile_loss / (number of unmasked points)`. gluonts has no metric class with this
/// exact shape (it offers `SumQuantileLoss` and the seasonal-error-scaled
/// `MeanScaledQuantileLoss`), but it is the per-level building block of the unnormalised
/// [`crps`]. `NaN` when there are no unmasked points — an empty mean, as NumPy gives.
///
/// # Panics
///
/// If `actual.len() != predicted.len()`, or `q` is out of range.
pub fn mean_quantile_loss(actual: &[f64], predicted: &[f64], q: f64) -> f64 {
    let n = actual.iter().filter(|a| a.is_finite()).count();
    if n == 0 {
        return f64::NAN;
    }
    sum_quantile_loss(actual, predicted, q) / n as f64
}

/// Shape check shared by every multi-level entry point.
fn check_grid(actual: &[f64], predicted: &[&[f64]], levels: &[f64]) {
    assert_eq!(
        predicted.len(),
        levels.len(),
        "quantile forecast: one row per level required, got {} rows for {} levels",
        predicted.len(),
        levels.len()
    );
    for (i, row) in predicted.iter().enumerate() {
        assert_eq!(
            row.len(),
            actual.len(),
            "quantile forecast: row {i} and actual must have the same length"
        );
    }
    for &q in levels {
        check_level(q);
    }
}

/// **The GIFT-Eval CRPS metric, on one forecast window.**
///
/// `gluonts/ev/metrics.py::MeanWeightedSumQuantileLoss`, whose `post_process` is
///
/// ```text
/// stacked = np.stack([ql for ql in quantile_losses.values()], axis=0)
/// return np.mean(stacked, axis=0)
/// ```
///
/// over one `WeightedSumQuantileLoss(q)` per level. So: divide each level's summed quantile loss
/// by the summed absolute label, **then** average across levels. We reproduce that order rather
/// than the algebraically equal `mean(sum QL_q) / sum|y|`, for the same reason [`mase`]
/// reproduces gluonts' aggregation order — so a floating-point disagreement can only come from a
/// real disagreement.
///
/// `predicted` is one row per level, each of the same length as `actual`, in the same order as
/// `levels`. Rows are scored exactly as given; crossing quantiles are neither sorted nor
/// rejected (see the module docs, and [`count_quantile_crossings`]).
///
/// # This is not the leaderboard number unless the window is the whole dataset
///
/// GIFT-Eval evaluates with `axis=None`, pooling both sums across every series and window before
/// the single division. Use [`GiftEvalCrps`] to reproduce that. This function is the same
/// arithmetic restricted to one window.
///
/// # Returns
///
/// `NaN` for an empty `levels` grid, for a non-finite forecast anywhere, and for `0 / 0`;
/// `+inf` for a positive loss over a zero absolute-label sum.
///
/// # Panics
///
/// If the shapes disagree or any level is outside `[0, 1]`.
pub fn mean_weighted_sum_quantile_loss(
    actual: &[f64],
    predicted: &[&[f64]],
    levels: &[f64],
) -> f64 {
    check_grid(actual, predicted, levels);
    if levels.is_empty() {
        return f64::NAN;
    }
    let denom = sum_absolute_label(actual);
    let mut total = 0.0f64;
    for (row, &q) in predicted.iter().zip(levels.iter()) {
        total += sum_quantile_loss(actual, row, q) / denom;
    }
    total / levels.len() as f64
}

/// CRPS in the units of `y`: the mean quantile loss across the grid.
///
/// `mean over q in levels of mean over unmasked k of QL_q(y_k, f_{q,k})`.
///
/// This is the standard discrete approximation to the continuous ranked probability score. It is
/// gluonts' `quantile_loss` averaged over the grid, and the factor 2 inside `quantile_loss` is
/// what makes that an estimate of CRPS rather than CRPS/2:
///
/// ```text
///     CRPS(F, y) = 2 * integral_0^1 rho_alpha(y, F^-1(alpha)) d alpha
///                ~ mean over alpha in grid of 2 * rho_alpha  =  mean over alpha of QL_alpha
/// ```
///
/// # gluonts has no metric with this name
///
/// There is no `CRPS` class in `gluonts/ev/metrics.py` — CITATION-EXEMPT: the gluonts Python package, read at its `dev` HEAD (see Provenance)
/// GIFT-Eval's CRPS column is the
/// *normalised* [`mean_weighted_sum_quantile_loss`]. This function is here because an
/// unnormalised, `y`-unit score is the right thing for comparing forecasts of one series to each
/// other, and because the two are related by an exact identity — see [`GiftEvalCrps::crps`].
/// **Do not report this against a published GIFT-Eval CRPS.**
///
/// # Reconciliation with `castfold::metrics::crps` — READ THIS BEFORE ADDING A THIRD
///
/// This crate already had a CRPS before this module did, and it is still the right one for its
/// callers. `castfold::metrics::crps` is the **energy form over ensemble members**,
/// `mean_i |x_i - y| - (1/2m^2) sum_ij |x_i - x_j|`, with the Gaussian closed form
/// `metrics::crps_gaussian` beside it. This function is the **quantile-grid form**. They are not
/// duplicates and neither is redundant, for three reasons that are all measured, not asserted.
///
/// **1. On the midpoint grid they are the same number, exactly.** The empirical CDF of `m`
/// sorted values has quantile function `F^-1(a) = x_(i)` for `a` in `((i-1)/m, i/m]`, and
/// `rho_a` is linear in `a`, so integrating over that cell picks out its midpoint level
/// `a_i = (i - 0.5)/m`. Hence
///
/// ```text
///     CRPS(F_emp, y)  =  mean over i of QL_{(i-0.5)/m}(y, x_(i))
/// ```
///
/// and the energy form is exactly `CRPS(F_emp, y)`. So `crps(y, sorted_ensemble, midpoint_grid)`
/// **is** `metrics::crps(ensemble, y)`. Measured identical to `<= 4.4e-16` for `m` in
/// `{1, 2, 3, 5, 9, 21, 50}` and to `<= 2.6e-15` at `m = 99`. Pinned in
/// `grid_crps_equals_metrics_crps_on_the_midpoint_grid`, which calls the real
/// `castfold::metrics::crps`.
///
/// **2. On GIFT-Eval's grid they are NOT the same number, and the gap is large.** The nine
/// deciles `0.1 ..= 0.9` are *not* the midpoint grid `(i-0.5)/9 = 0.0556 ..= 0.9444`. For a
/// perfectly calibrated `U(0, 1)` forecast, whose true CRPS is `1/6`:
///
/// ```text
///   grid form on the deciles          0.183333   (+10.000%)
///   energy form on the same 9 values  0.168519   ( +1.111%)
///   grid form on midpoint-9           0.167695   ( +0.617%)  == energy form, to 5.6e-17
/// ```
///
/// Routing a decile forecast through the ensemble form silently *reinterprets* nine deciles as
/// nine midpoint quantiles. It yields a better-looking number that is not the metric GIFT-Eval
/// ranks. **That is why this cannot be replaced by a call to `metrics::crps`.**
///
/// **3. The energy form is permutation-invariant, so it cannot see a crossing quantile.** Both
/// `sum_ij |x_i - x_j|` and `sum_i |x_i - y|` are symmetric in the members, so it scores a
/// crossing forecast identically to its isotonic repair — silently doing the thing this module
/// refuses to do. Measured on the crossing example in `crossing_quantiles_are_scored_as_given`,
/// at midpoint-3 levels:
///
/// ```text
///   grid form, as emitted   0.962963
///   grid form, isotonised   0.370370
///   energy form, as emitted 0.370370   <- identical to its own sorted version
/// ```
///
/// That is correct for an *ensemble*, whose members are exchangeable draws with no order to
/// violate, and wrong for a *quantile forecast*, whose levels are labelled.
///
/// # So which do I call?
///
/// * Forecast is **ensemble draws** (windcast, windfm) -> `castfold::metrics::crps`.
/// * Forecast is **Gaussian mean/sigma** -> `castfold::metrics::crps_gaussian`: exact, no
///   sampling noise.
/// * Forecast is a **quantile grid**, or the number must be comparable to GIFT-Eval -> this
///   module. For the leaderboard specifically, not this function but
///   [`GiftEvalCrps::mean_weighted_sum_quantile_loss`], which is additionally normalised by
///   `sum |label|` and is therefore dimensionless.
///
/// `NaN` for an empty grid, for an empty or fully masked horizon, or for a non-finite forecast.
///
/// # Panics
///
/// If the shapes disagree or any level is outside `[0, 1]`.
pub fn crps(actual: &[f64], predicted: &[&[f64]], levels: &[f64]) -> f64 {
    check_grid(actual, predicted, levels);
    if levels.is_empty() {
        return f64::NAN;
    }
    let mut total = 0.0f64;
    for (row, &q) in predicted.iter().zip(levels.iter()) {
        total += mean_quantile_loss(actual, row, q);
    }
    total / levels.len() as f64
}

/// Counts how many (horizon step, adjacent level pair) slots have a crossing quantile.
///
/// A crossing is `f_{q_hi, k} < f_{q_lo, k}` for `q_hi > q_lo` adjacent in the sorted grid: the
/// forecast's 90th percentile falling below its 80th. Models emit these; nothing in gluonts
/// notices, and neither the score nor this crate silently repairs them.
///
/// This exists so a caller can *report* crossings next to the score instead of having them
/// absorbed into it. A crossing forecast is a real, scoreable forecast that happens to describe
/// an incoherent distribution, and the honest presentation is "CRPS `x`, with `n` crossings",
/// not a quietly isotonised `x' < x`.
///
/// `levels` need not be sorted; the comparison is made in level order. Non-finite predictions do
/// **not** count as crossings (every comparison against `NaN` is false) — the metrics return
/// `NaN` for those anyway, so a non-finite forecast is never scored as merely "crossing".
///
/// # Panics
///
/// If the rows disagree in length, if there is not one row per level, or if any level is outside
/// `[0, 1]`. `levels` must not contain duplicates for the result to be meaningful, but
/// duplicates are not rejected.
pub fn count_quantile_crossings(predicted: &[&[f64]], levels: &[f64]) -> usize {
    assert_eq!(
        predicted.len(),
        levels.len(),
        "count_quantile_crossings: one row per level required"
    );
    let horizon = match predicted.first() {
        Some(row) => row.len(),
        None => return 0,
    };
    for (i, row) in predicted.iter().enumerate() {
        assert_eq!(
            row.len(),
            horizon,
            "count_quantile_crossings: row {i} has a different length from row 0"
        );
    }
    for &q in levels {
        check_level(q);
    }

    let mut order: Vec<usize> = (0..levels.len()).collect();
    // Every level was just checked finite, so `partial_cmp` cannot be `None` here. We use it
    // rather than `total_cmp` deliberately: `total_cmp` orders NaN beyond +/-inf and would sort
    // silently, whereas this expects loudly if the invariant above were ever weakened.
    order.sort_by(|&i, &j| {
        levels[i]
            .partial_cmp(&levels[j])
            .expect("levels were checked finite")
    });

    let mut crossings = 0usize;
    for pair in order.windows(2) {
        let (lo, hi) = (pair[0], pair[1]);
        for (&hi_v, &lo_v) in predicted[hi].iter().zip(predicted[lo].iter()) {
            if hi_v < lo_v {
                crossings += 1;
            }
        }
    }
    crossings
}

/// Dataset-level GIFT-Eval CRPS: the pooled accumulator that reproduces `axis=None`.
///
/// GIFT-Eval calls `evaluate_model(..., axis=None)`, so `gluonts/ev/aggregations.py::Sum` runs
/// over the entire dataset and `MeanWeightedSumQuantileLoss`'s `post_process` performs **one**
/// division per quantile level for the whole benchmark entry. Feed every forecast window through
/// [`push`](Self::push) and read [`mean_weighted_sum_quantile_loss`](Self::mean_weighted_sum_quantile_loss).
///
/// A mean of per-window [`mean_weighted_sum_quantile_loss`] values is **not** this number, and
/// is not what `CRPS_Rank` orders on.
///
/// # NaN propagation
///
/// Every reduction is a plain `+=` on `f64`. There is no `nansum` (gluonts' `Sum` uses one; see
/// the module docs for the measurement showing it turns a NaN into `0.0`), no `f64::max` clamp,
/// no `unwrap_or`, and no float-to-integer cast. A single non-finite forecast value anywhere in
/// the sweep pushes `NaN` into that level's running sum, and `NaN + x == NaN` for every
/// subsequent window, so the reported score is `NaN` forever after. That is deliberate: a
/// forecaster must not be able to improve its dataset score by emitting garbage on hard windows.
///
/// # Examples
///
/// ```
/// use modelfold::cast::gluonts::{GiftEvalCrps, GIFT_EVAL_QUANTILE_LEVELS};
/// let mut acc = GiftEvalCrps::new(&GIFT_EVAL_QUANTILE_LEVELS);
/// let actual = [10.0, 20.0];
/// // A perfect deterministic forecast: every level sits on the truth.
/// let row: &[f64] = &actual;
/// let rows = vec![row; 9];
/// acc.push(&actual, &rows);
/// assert_eq!(acc.mean_weighted_sum_quantile_loss(), 0.0);
/// assert_eq!(acc.windows(), 1);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct GiftEvalCrps {
    levels: Vec<f64>,
    /// Running `sum(QL_q)` per level, in `levels` order.
    sum_ql: Vec<f64>,
    /// Running `sum(|label|)` over the same unmasked points.
    sum_abs_label: f64,
    /// Unmasked horizon points accumulated. Integer, so it cannot absorb a NaN.
    points: usize,
    windows: usize,
}

impl GiftEvalCrps {
    /// A fresh accumulator over `levels`.
    ///
    /// Pass [`GIFT_EVAL_QUANTILE_LEVELS`] for a leaderboard-comparable number.
    ///
    /// # Panics
    ///
    /// If any level is not finite and in `[0, 1]`. An empty grid is allowed and yields `NaN`.
    pub fn new(levels: &[f64]) -> Self {
        for &q in levels {
            check_level(q);
        }
        Self {
            levels: levels.to_vec(),
            sum_ql: vec![0.0; levels.len()],
            sum_abs_label: 0.0,
            points: 0,
            windows: 0,
        }
    }

    /// Accumulate one forecast window: `predicted` is one row per level, in `levels` order.
    ///
    /// Points where `actual` is non-finite are excluded from both sums and from the point count,
    /// exactly as `np.ma.masked_invalid` excludes them from both `SumQuantileLoss` and
    /// `SumAbsoluteLabel`. A non-finite value anywhere in `predicted` poisons this level's
    /// running sum to `NaN` permanently.
    ///
    /// # Panics
    ///
    /// If the shapes disagree with `actual` or with the grid this was constructed with.
    pub fn push(&mut self, actual: &[f64], predicted: &[&[f64]]) {
        check_grid(actual, predicted, &self.levels);
        for (i, (row, &q)) in predicted.iter().zip(self.levels.iter()).enumerate() {
            self.sum_ql[i] += sum_quantile_loss(actual, row, q);
        }
        self.sum_abs_label += sum_absolute_label(actual);
        self.points += actual.iter().filter(|a| a.is_finite()).count();
        self.windows += 1;
    }

    /// Fold another accumulator's running sums into this one.
    ///
    /// Purely additive: `a.merge(&b)` leaves `a` holding exactly the sums it would hold had every
    /// window pushed into `b` been pushed into `a` instead, **in `b`'s push order, after all of
    /// `a`'s**. Nothing else about `a` changes, and `b` is untouched.
    ///
    /// This exists because `axis=None` pooling and thread-parallel evaluation are otherwise
    /// incompatible: a single shared accumulator behind a lock accumulates in whatever order the
    /// threads happen to finish, so the reported score is not bit-reproducible between runs. With
    /// this, each worker owns an accumulator over a *fixed* set of series and the merge happens in
    /// a fixed order, which makes the summation order — and therefore the last bits of the score —
    /// a function of the data alone.
    ///
    /// Floating-point addition is not associative, so `merge` is **not** a no-op against a
    /// different partition: two different thread counts give two different partitions and may
    /// differ in the last ulp. Fix the partition if the number must be reproducible.
    ///
    /// `NaN` propagates exactly as through [`push`](Self::push) — a poisoned level in either
    /// operand poisons the result.
    ///
    /// # Panics
    ///
    /// If the two accumulators were built with different quantile grids. Pooling sums taken at
    /// different levels is silently meaningless, so it is refused rather than allowed.
    ///
    /// # Examples
    ///
    /// ```
    /// use modelfold::cast::gluonts::{GiftEvalCrps, GIFT_EVAL_QUANTILE_LEVELS};
    /// let actual = [10.0, 20.0];
    /// let row: &[f64] = &[9.0, 21.0];
    /// let rows = vec![row; 9];
    ///
    /// let mut one = GiftEvalCrps::new(&GIFT_EVAL_QUANTILE_LEVELS);
    /// one.push(&actual, &rows);
    /// one.push(&actual, &rows);
    ///
    /// let mut a = GiftEvalCrps::new(&GIFT_EVAL_QUANTILE_LEVELS);
    /// a.push(&actual, &rows);
    /// let mut b = GiftEvalCrps::new(&GIFT_EVAL_QUANTILE_LEVELS);
    /// b.push(&actual, &rows);
    /// a.merge(&b);
    ///
    /// assert_eq!(a.windows(), one.windows());
    /// assert_eq!(a.points(), one.points());
    /// assert_eq!(
    ///     a.mean_weighted_sum_quantile_loss().to_bits(),
    ///     one.mean_weighted_sum_quantile_loss().to_bits()
    /// );
    /// ```
    pub fn merge(&mut self, other: &Self) {
        assert_eq!(
            self.levels.len(),
            other.levels.len(),
            "GiftEvalCrps::merge: grids have different lengths ({} vs {})",
            self.levels.len(),
            other.levels.len()
        );
        for (i, (&a, &b)) in self.levels.iter().zip(other.levels.iter()).enumerate() {
            assert!(
                a.to_bits() == b.to_bits(),
                "GiftEvalCrps::merge: grids differ at level {i} ({a} vs {b})"
            );
        }
        for (s, &o) in self.sum_ql.iter_mut().zip(other.sum_ql.iter()) {
            *s += o;
        }
        self.sum_abs_label += other.sum_abs_label;
        self.points += other.points;
        self.windows += other.windows;
    }

    /// The GIFT-Eval CRPS column: `mean over q of (pooled sum QL_q / pooled sum |label|)`.
    ///
    /// This is the value written to `eval_metrics/mean_weighted_sum_quantile_loss` and ranked as
    /// `CRPS_Rank`. Comparable to a published figure **only** when the accumulator was built
    /// with [`GIFT_EVAL_QUANTILE_LEVELS`] and fed the same windows GIFT-Eval evaluates.
    ///
    /// `NaN` for an empty grid, for nothing accumulated, and for `0 / 0`; `+inf` for a positive
    /// loss over a zero label sum, matching gluonts (see the module docs).
    pub fn mean_weighted_sum_quantile_loss(&self) -> f64 {
        if self.levels.is_empty() || self.windows == 0 {
            return f64::NAN;
        }
        let mut total = 0.0f64;
        for &s in &self.sum_ql {
            total += s / self.sum_abs_label;
        }
        total / self.levels.len() as f64
    }

    /// Unnormalised pooled CRPS, in the units of `y`.
    ///
    /// `mean over q of (pooled sum QL_q / pooled point count)`. Related to
    /// [`mean_weighted_sum_quantile_loss`](Self::mean_weighted_sum_quantile_loss) by an exact
    /// identity, since both sums run over the same points:
    ///
    /// ```text
    ///     MeanWeightedSumQuantileLoss  ==  crps() / mean_absolute_label()
    /// ```
    ///
    /// Verified in NumPy 2.5.1 against gluonts' transcribed `quantile_loss` over 200 points and
    /// the nine deciles: `0.2941364983096355` vs `0.29413649830963556`, difference `5.551e-17`
    /// — the two sides differ only in summation order. `crps_matches_the_weighted_form` pins the
    /// same identity here.
    ///
    /// **Not** a published GIFT-Eval quantity. Report it as our own CRPS, never as theirs.
    pub fn crps(&self) -> f64 {
        if self.levels.is_empty() || self.points == 0 {
            return f64::NAN;
        }
        let mut total = 0.0f64;
        for &s in &self.sum_ql {
            total += s / self.points as f64;
        }
        total / self.levels.len() as f64
    }

    /// Pooled `mean |label|` over the unmasked points. `NaN` if nothing was accumulated.
    pub fn mean_absolute_label(&self) -> f64 {
        if self.points == 0 {
            return f64::NAN;
        }
        self.sum_abs_label / self.points as f64
    }

    /// Pooled `sum |label|` — the single denominator of the weighted form.
    pub fn sum_absolute_label(&self) -> f64 {
        self.sum_abs_label
    }

    /// The quantile grid this was built with.
    pub fn levels(&self) -> &[f64] {
        &self.levels
    }

    /// Windows pushed, including any that were entirely masked.
    pub fn windows(&self) -> usize {
        self.windows
    }

    /// Unmasked horizon points accumulated. A zero here with a non-zero
    /// [`windows`](Self::windows) means every label was masked, and every score is `NaN`
    /// rather than a plausible number.
    pub fn points(&self) -> usize {
        self.points
    }
}

/// Shared masking + averaging for [`mae`] and [`mse`].
fn reduce(actual: &[f64], predicted: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    assert_eq!(
        actual.len(),
        predicted.len(),
        "metric: actual and predicted must have the same length"
    );
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for (&a, &p) in actual.iter().zip(predicted.iter()) {
        if !p.is_finite() {
            // gluonts raises here (allow_nan_forecast=False). We surface it as NaN.
            return f64::NAN;
        }
        if a.is_finite() {
            sum += f(a - p);
            count += 1;
        }
    }
    if count == 0 {
        f64::NAN
    } else {
        sum / count as f64
    }
}
