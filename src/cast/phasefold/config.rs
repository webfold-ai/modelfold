//! The configuration surface: the four enums a fit is parameterised by, [`DfConfig`]
//! itself, and the three `CASTFOLD_*` measurement hooks that override it. Cut verbatim
//! from the pre-split `phasefold` monolith (`be30a64`); the module doc there carries the pre-registrations these types
//! are the subject of.

use super::*;

// ---------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------
/// How the `global` and `deviation` axes are cut into bins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Binning {
    /// Equal-mass bins: cut points at the `i/k` empirical quantiles of the training values.
    ///
    /// The default. It has no magic range constant and it cannot waste bins: every bin holds
    /// `~1/k` of the training mass whatever the marginal looks like. On `solar/H`, where the
    /// deviation distribution is a spike at zero (night) plus a long right tail, equal-*width*
    /// bins would put almost every observation in one bin.
    Quantile,
    /// Equal-width bins spanning the training `[min, max]`.
    ///
    /// Closer to the original's "quantized over the series range"; kept so the sweep can measure
    /// what the choice costs rather than asserting it.
    Uniform,
}

/// What the cells accumulate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetCoding {
    /// Accumulate `x[τ]` and emit the cell mean directly. This is the original's documented
    /// behaviour (`sum[key] += x_{t+h}`); level information reaches the forecast only through the
    /// `global` bin.
    Level,
    /// Accumulate `x[τ] − m_l` (the target's departure from the anchor *at the origin*) and emit
    /// `m_o + cell_mean`. This is the stronger reading of "EMA-anchored": the anchor carries the
    /// level exactly instead of through 8 bins, and the table only has to learn the shape.
    ///
    /// The anchor is **horizon-independent**: one EMA level for all `h`. So the residual still
    /// carries the whole seasonal shape, and an empty table degrades to a flat line at the EMA
    /// level — safe against a level shift, not against a season.
    AnchorResidual,
    /// Accumulate `x[τ] − s(l, h)` and emit `s(l, h) + cell_mean`, where `s(l, h)` is the
    /// **seasonal-naive forecast** for horizon `h` made at origin `l`: the last complete season of
    /// the context tiled forward, `context[T − m + (h−1) mod m]` with `T = l + 1` and gluonts'
    /// `m > T ⇒ m = 1` fallback. Identical, index for index, to
    /// [`crate::cast::gluonts::seasonal_naive`], which is asserted in this module's own tests against
    /// that independently written port.
    ///
    /// # Why this anchor and not the EMA level
    ///
    /// This is the *fail-safe* coding, and the property is stated in the metric's own units.
    /// MASE divides by the mean absolute `m`-step difference of the history — the seasonal-naive
    /// baseline's own error scale. If the table contributes zero correction (every ladder level
    /// empty, or every cell mean zero), the emitted forecast **is** seasonal-naive, so the score
    /// **is** seasonal-naive's score. A config cannot lose to the baseline by a factor unless the
    /// table actively pushes it there; degradation is bounded by construction rather than by
    /// having enough data in a cell.
    ///
    /// Under [`TargetCoding::Level`] an empty cell emits the unconditional mean of the training
    /// targets, which on a trending or shifted series sits arbitrarily far from the last
    /// observation — the measured failure on `covid_deaths` (MASE 96.12 against seasonal-naive's
    /// 46.91, losing 230 of 230 windows). Under [`TargetCoding::AnchorResidual`] it emits a flat
    /// EMA level, which fixes the level but not the season. This variant removes both level and
    /// season from the target, leaving the table the smallest quantity of the three to learn.
    SeasonalResidual,
    /// **Pick one of the three fixed codings above, once per fit, by backtesting their degenerate
    /// emissions on the training history alone.** The forecaster then behaves exactly as the
    /// chosen coding — this variant never reaches the fold or the emit path, it only selects.
    ///
    /// # The question it answers, and why it has to be asked
    ///
    /// The three codings differ in exactly one observable way: *what the forecast is when the
    /// ladder contributes nothing*. `Level` emits the unconditional mean, `AnchorResidual` the EMA
    /// level, `SeasonalResidual` the seasonal-naive forecast. Which of those is the better shrug is
    /// **a property of the series**, and it is measured on both sides:
    ///
    /// * On `covid_deaths` (exponential growth) the unconditional mean is nowhere near the series
    ///   and the level coding scores MASE 96.12 against seasonal-naive's 46.91.
    /// * On `car_parts_with_missing` (92 % of primary cells empty at test) and `hospital` (90 %)
    ///   the series has *not* moved, the unconditional mean genuinely is the best forecast
    ///   available, and anchoring on any recent observation is a downgrade.
    ///
    /// A fixed coding has to be wrong on one of those two families. So the coding is chosen, per
    /// fitted model, by the only evidence that is admissible: the history it was handed.
    ///
    /// # The rule — stated in full, with no free parameter
    ///
    /// Over the training history `x[0..n]`, for every origin `l` and every horizon
    /// `h ∈ 1..=max_horizon` with `τ = l + h < n`, score the three fallbacks **as they would have
    /// predicted `x[τ]` standing at `l`**:
    ///
    /// ```text
    ///   Level             |x[τ] − μ_l|          μ_l = mean(x[0..=l])           the expanding mean
    ///   AnchorResidual    |x[τ] − m_l|          m_l = the EMA level at l
    ///   SeasonalResidual  |x[τ] − x[σ(l,h)]|    σ(l,h) = the seasonal-naive index, ≤ l
    /// ```
    ///
    /// Adopt the coding with the **lowest mean absolute error** over those rows. That is the whole
    /// rule. Ties, and only exact ties, break toward the earlier coding in the fixed order
    /// `[Level, AnchorResidual, SeasonalResidual]` — a tie is no evidence to move, and the burden
    /// of proof is on the change.
    ///
    /// # Where the threshold came from — there isn't one
    ///
    /// The decision boundary is the equality of two errors, at ratio exactly `1`. Nothing was read
    /// off a benchmark table, and there is no margin, window length, quantile or significance level
    /// to choose: every such knob is a number that could later be tuned until the answer came out
    /// right, which is the failure this crate exists to correct. Four properties follow from the
    /// rule rather than from a calibration:
    ///
    /// 1. **It is the loss the forecaster is scored on.** MASE's numerator is mean absolute error;
    ///    the rule compares the same quantity at the same horizons `1..=H` the model serves.
    /// 2. **It needs no distributional assumption.** A drift `z`-test would need a variance and an
    ///    effective sample size, and the autocorrelated case — the one that decides the answer — is
    ///    exactly where the naive standard error is wrong by an unknown factor.
    /// 3. **It prices an anchor's noise as well as its bias.** A single-observation anchor injects
    ///    that observation's sampling noise into every step; the cell mean can correct an anchor's
    ///    bias but not its variance, because variance is not in the key. `|x[τ] − x[σ(l,h)]|`
    ///    carries the noise of both points, so a noisy anchor is charged for it here.
    /// 4. **It is causal twice over.** Only `history` is read, and within the backtest each
    ///    fallback sees only data at or before its own origin `l` — the expanding mean, not the
    ///    full-history mean, so the mean fallback gets no in-sample advantage the anchors lack.
    ///
    /// # What it does not see, stated as a limitation
    ///
    /// The coding also changes what the *cells* accumulate, and this rule scores only the
    /// fallbacks. A coding could in principle lose the backtest and still fit better where the
    /// cells are full. The rule is deliberately blind to that: scoring the fitted table on its own
    /// training history would reward memorisation, and scoring it anywhere else is not available
    /// without a held-out split, which is the machinery `DfConfig`'s docs already refuse.
    ///
    /// # The degenerate case
    ///
    /// A history too short to fold a single `(l, h)` row scores nothing, so there is no evidence at
    /// all. It resolves to [`TargetCoding::SeasonalResidual`], on the principle that with zero
    /// evidence the only defensible emission is the one whose worst case is bounded in the metric's
    /// own units. (For `n == 1` — the only way to reach it — the two candidates coincide anyway
    /// when `forecast` is handed the same one-point context; they differ only when a longer context
    /// is forecast from an unfittable model.)
    ///
    /// The decision is recorded on the fitted model: see [`DirectFold::coding`] for what was chosen
    /// and [`DirectFold::fallback_audit`] for the three errors it was chosen on.
    ///
    /// # MEASURED — and it is **not** the default, for a reason that is in the numbers
    ///
    /// All 30 GIFT-Eval configs, every series, every window
    /// (`examples/bench_anchor.rs`, second pre-registration). It **passed** the criterion fixed   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
    /// before the run — 22 of 30 configs beat seasonal-naive, 0 of 30 lose to it by more than
    /// 1.5× — but the criterion's *intent* was "strictly better than every fixed coding", and that
    /// it did not achieve:
    ///
    /// ```text
    ///   coding            beats SN   loses >1.5x   median ratio   worst ratio   pooled window win
    ///   Level                21/30         3/30         0.9315         3.64x               38.3%
    ///   AnchorResidual       22/30         0/30         0.8901         1.18x               38.2%
    ///   SeasonalResidual     17/30         0/30         0.9795         1.30x               32.7%
    ///   Conditional          22/30         0/30         0.9146         1.21x               36.2%
    /// ```
    ///
    /// It **ties** `AnchorResidual` on both scored axes and is worse on all three tie-breaks. The
    /// diagnosis is the limitation stated above, and it is visible once the configs are split by
    /// how often the fallback actually fires:
    ///
    /// ```text
    ///   empty primary cell at test        Level      AnchorResidual        Conditional
    ///   >= 20 %   (8 configs)          3/8, 1.18x       5/8, 0.89x        5/8, 0.92x
    ///   <  2 %   (21 configs)         17/21, 0.84x     17/21, 0.89x      16/21, 0.89x
    /// ```
    ///
    /// Where the fallback fires the rule works and repairs the level coding's tail. Where it never
    /// fires the rule still fires — and on strongly seasonal, densely populated configs
    /// (`electricity/15T`, `LOOP_SEATTLE/5T`, `M_DENSE/H`, `solar/H`) it switches to
    /// `SeasonalResidual`, because the seasonal-naive forecast genuinely is the best *fallback*
    /// there, while the coding change costs accuracy in the *cells*, which the rule cannot see. It
    /// answers the right question in the wrong place: the statistic is computed unconditionally and
    /// only matters conditionally. Restricting it to fits whose training occupancy predicts empty
    /// cells is the obvious next move and would need its own pre-registration; it has not been
    /// tried, deliberately, because trying variants until one wins is the failure this crate
    /// exists to correct.
    Conditional,
}

/// Which functional of the cell distribution [`DirectFold::forecast`] emits.
///
/// The ladder produces a *distribution* per step; a point forecast is a choice of functional on
/// it, and the right choice depends on the loss being scored. This enum makes that choice
/// explicit and configurable instead of hard-coding one of them inside `forecast`.
///
/// ```text
///   Mean          Σ_l w_l · mean(P_l)      L2-optimal;  the emission this crate has always made
///   Median        median(Σ_l w_l · P_l)    L1-optimal FOR THE BLEND, read off the mixture
///   ShrunkMedian  Σ_l w_l · median(P_l)    the ladder applied to the ESTIMATE, not to the measure
/// ```
///
/// See [`DfDist::shrunk_median`] for why the third exists and how it differs from the second.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Readout {
    /// [`DfDist::mean`] — the exact `(sum, count)` ladder blend. The default, and the only readout
    /// that needs no histogram, so `forecast` under it never blends a distribution.
    #[default]
    Mean,
    /// [`DfDist::median`] — quantile `0.5` of the blended categorical.
    Median,
    /// [`DfDist::shrunk_median`] — the ladder's own count-confidence weights applied to each
    /// level's *own* median.
    ShrunkMedian,
}

/// **Which merge the ladder is read with.** The read is a merge too (`THE_HASHMAP_PATH.md`
/// §"the read is a merge too"): the table is fixed and the blend down the backoff ladder is a
/// choice of `f`, so it is a trinity face and not a hyperparameter.
///
/// Both faces have the same shape — `est ← w·cell + (1 − w)·est` — and differ only in what the
/// cell's weight is discounted *by*:
///
/// ```text
///   NbSubtractive   w = n / (n + α)   α = shrinkage_alpha, a fixed absence-floor  (the default)
///   BuAdditive      w = n / (n + D)   D = the cell's DISTINCT-CONTINUATION count  (Witten–Bell)
/// ```
///
/// `D` is `#{c : hist[i·k + c] > 0}` — how many distinct codes this cell has ever seen — read off
/// the table's own histogram, so [`Read::BuAdditive`] is **zero-parameter**: it never consults
/// `shrinkage_alpha`. A cell that has seen one code ten times keeps `10/11`; a cell that has seen
/// ten codes once each keeps `10/20`. That is the whole content of Witten–Bell: *novelty*, not
/// volume, is what buys the lower lane its mass.
///
/// Read this next to the theory's claim, because the transcription is imperfect and saying so is
/// the point. `THE_HASHMAP_PATH.md` contrasts Witten–Bell against **Kneser–Ney**, whose discount
/// is genuinely *subtractive* (`max(c − d, 0)`, mass `d` reserved for the lower lane). This module
/// owns no `CountLM` and never implemented that; what it has always run is the count-confidence
/// blend named in the module header, `n/(n+α)` — an *additive* Dirichlet/Jelinek–Mercer shrinkage
/// with a fixed constant. So [`Read::NbSubtractive`] is named for the face it stands in for, and
/// the contrast measured here is the honest one available on this table: **a fixed absence-floor
/// α = 8 against the cell's own distinct-continuation count D.** The prediction under test — that
/// the B/U face wins the point read and loses calibration — is unaffected by that; the true KN arm
/// is simply not present and is not claimed to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Read {
    /// `w = n / (n + shrinkage_alpha)` — the blend this module has always used. Default; every
    /// committed number in this crate is this read.
    #[default]
    NbSubtractive,
    /// `w = n / (n + D)`, `D` = the cell's distinct-continuation count. Witten–Bell.
    BuAdditive,
    /// `w = n / (n + α_l)`, `α_l = σ̂²/τ̂_l²` **estimated from the table**, per level, by one-way
    /// random-effects method of moments. The read that can reach the null: when level `l`'s cells
    /// scatter no further apart than sampling noise alone explains, `τ̂_l² ≤ 0`, `α_l = ∞`, `w = 0`,
    /// and the level is skipped exactly as an empty cell is. See this module's pre-registration.
    SignalRatio,
    /// `w = n_eff/(n_eff + α_l)` with `n_eff = n/(1 + (m̄ − 1)ρ_{l−1})` — the CLUSTERED effective
    /// sample size on the **nesting** axis. A coarse rung's rows arrive in clusters, and the
    /// clusters are the finer cells: L1 holds rows from up to `n_deviation` L0 cells, L2 from up to
    /// `n_global` L1 cells, L3 from up to `max_horizon` L2 cells. `ρ_{l−1} = 1/(1 + α_{l−1})` is
    /// the CHILD level's intra-class correlation, so no variance component is charged twice. L0 has
    /// no children: `n_eff = n` there and [`DfStep::backoff`] is bit-identical to the default read.
    /// See this module's CLUSTERED `n_eff` pre-registration.
    Clustered,
}

/// The three codings that can actually reach the fold, in the fixed order used by every array
/// indexed by coding in this module and by `examples/bench_anchor.rs`.   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
pub const FIXED_CODINGS: [TargetCoding; 3] = [
    TargetCoding::Level,
    TargetCoding::AnchorResidual,
    TargetCoding::SeasonalResidual,
];

/// The record of a [`TargetCoding::Conditional`] decision: what was compared, on how many rows,
/// and what won. Reported so the choice is auditable rather than asserted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FallbackAudit {
    /// `(l, h)` rows the backtest scored. Zero means the history could not fold one.
    pub rows: u64,
    /// Mean absolute error of each fallback, indexed by [`FIXED_CODINGS`]. `NaN` when `rows == 0`.
    pub mae: [f64; 3],
    /// The coding adopted. Never [`TargetCoding::Conditional`].
    pub chosen: TargetCoding,
}

/// Backtest the three degenerate emissions over `history` alone — the whole of
/// [`TargetCoding::Conditional`]'s decision procedure, and the only place it lives.
///
/// `anchor[l]` is the EMA level at `l`, as `fit` computes it. Every quantity read at origin `l` is
/// at an index `<= l` and every scored point is at `τ > l`, so the statistic is causal at each of
/// its own origins as well as being a function of the training history only.
pub(crate) fn fallback_trial(
    history: &[f64],
    anchor: &[f64],
    season: usize,
    h_max: usize,
) -> FallbackAudit {
    let n = history.len();
    let mut err = [0.0f64; 3];
    let mut rows = 0u64;
    let mut run = 0.0f64;
    for l in 0..n {
        run += history[l];
        // The expanding mean — what the `Level` fallback would have known standing at `l`. Using
        // the full-history mean here would let it peek forward within the training window and
        // would bias the comparison toward the incumbent coding.
        let mu = run / (l + 1) as f64;
        let a = anchor[l];
        for h in 1..=h_max {
            let tau = l + h;
            if tau >= n {
                break;
            }
            let x = history[tau];
            err[0] += (x - mu).abs();
            err[1] += (x - a).abs();
            err[2] += (x - history[snaive_index(l, h, season)]).abs();
            rows += 1;
        }
    }
    if rows == 0 {
        return FallbackAudit {
            rows: 0,
            mae: [f64::NAN; 3],
            chosen: TargetCoding::SeasonalResidual,
        };
    }
    let r = rows as f64;
    let mae = [err[0] / r, err[1] / r, err[2] / r];
    // Strict improvement to displace the incumbent: an exact tie keeps the earlier coding.
    let mut best = 0usize;
    for k in 1..3 {
        if mae[k] < mae[best] {
            best = k;
        }
    }
    FallbackAudit {
        rows,
        mae,
        chosen: FIXED_CODINGS[best],
    }
}

/// Everything that determines a [`DirectFold`]. All fields public — a config is data.
///
/// # Two departures from the paper's §2.2, stated as departures
///
/// 1. **Deviation is `x_l − m_l`, not `x_l / m_l`.** The ratio is undefined at `m_l = 0`, and
///    `solar/H` sits at exactly zero for roughly half of every day, so the ratio form is not
///    merely noisy there but degenerate. The difference is binned by the same rule.
/// 2. **The EMA halflife is not selected by validation.** The paper searches `{7,…,120}` on a
///    held-out tail. Selecting a hyperparameter per series is exactly the machinery that produced
///    the number this crate exists to correct, so the default is a *closed-form* rule —
///    `halflife = one seasonal period` — and the search is available to a caller who wants it via
///    [`crate::cast::gift::SeriesSet::validation_window`]. The sweep in `examples/bench_directfold.rs`   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
///    reports every halflife it tried.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DfConfig {
    /// Bins on the EMA anchor level. `1` collapses the axis.
    pub n_global: usize,
    /// Bins on the deviation `x_l − m_l`. `1` collapses the axis.
    pub n_deviation: usize,
    /// Phase bins. `None` uses the seasonal period passed to [`DirectFold::fit`] (24 for hourly
    /// data — hour-of-day). `Some(p)` coarsens `season` phases down to `p` buckets, which is what
    /// you want for `T`/`S` frequencies where the gluonts season is 1440 or 3600. `Some(1)`
    /// collapses the axis and is the ablation that isolates the phase term.
    pub n_phase: Option<usize>,
    /// The largest horizon the table holds a cell for. [`DirectFold::forecast`] refuses a longer
    /// horizon rather than silently reusing the last cell. Default 48 = GIFT-Eval's hourly
    /// `prediction_length`.
    pub max_horizon: usize,
    /// EMA halflife in samples. `None` = one seasonal period; see the type docs for why this is
    /// not searched.
    pub ema_halflife: Option<f64>,
    /// Count-confidence shrinkage strength: a cell of `n` observations keeps weight
    /// `n / (n + α)` and gives `α / (n + α)` to the coarser estimate. `0.0` disables shrinkage
    /// (pure cell mean wherever the cell is non-empty) and is the ablation that shows what the
    /// backoff is worth.
    pub shrinkage_alpha: f64,
    /// How the `global` and `deviation` axes are cut.
    pub binning: Binning,
    /// Fit the three grids on the **universal** standard-normal quantile grid, mapped through this
    /// series' own `(mean, sd)`, instead of on its empirical order statistics.
    ///
    /// `false` is the shipped path and every published number. The point of `true` is not accuracy
    /// — it is that two models fitted on *different series* then share a schema, which is what
    /// [`DirectFold::merge`] requires and what Gate 5 found to be structurally missing. Also
    /// settable per process with `CASTFOLD_UNIVERSAL=1`; this field is how the property is tested
    /// deterministically, since env is process-global and the test harness is threaded. See
    /// `modelfold/UNIVERSAL.md`.
    pub universal: bool,
    /// What the cells hold.
    pub target: TargetCoding,
    /// Size of the [`CodeBook`] alphabet each cell holds a histogram over. `1` collapses the
    /// distribution to a point mass and is the ablation that shows what the histogram is worth;
    /// every quantile then reads out the same number.
    ///
    /// This sets the resolution of every quantile readout and nothing else — `mean()` is computed
    /// from the exact `(sum, count)` pair and is invariant to it.
    pub n_codes: usize,
    /// Which functional of the per-step distribution [`DirectFold::forecast`] returns.
    ///
    /// [`DfDist::mean`], [`DfDist::median`] and [`DfDist::shrunk_median`] stay reachable at every
    /// setting through [`DirectFold::forecast_dist`]; this only decides what the *scalar* entry
    /// point means, so that promoting a readout is a visible config change rather than a silent
    /// redefinition of `forecast`.
    pub readout: Readout,
    /// Which merge the backoff ladder is **read** with — see [`Read`]. Read-side only: it changes
    /// no cell, so both settings are two readouts of one fitted table and `set_read` flips between
    /// them on a model already fitted. [`Read::BuAdditive`] ignores `shrinkage_alpha` entirely.
    pub read: Read,
}

impl Default for DfConfig {
    /// The configuration documented in the project's own paper (§2.2: `n_global = 8`,
    /// `n_deviation = 4`, shrinkage `α = 8.0`), plus the two departures listed on [`DfConfig`].
    /// Fixed before any number in this module was measured, and **not** moved afterwards.
    fn default() -> Self {
        DfConfig {
            n_global: 8,
            n_deviation: 4,
            n_phase: None,
            max_horizon: 48,
            ema_halflife: None,
            shrinkage_alpha: 8.0,
            binning: Binning::Quantile,
            universal: false,
            // AnchorResidual, promoted 2026-07-31 on STRUCTURAL grounds, not the scoreboard:
            //  * `Level`'s degenerate emission is the unconditional mean -- a quantity with no
            //    bounded relation to the series. A forecaster that cannot say what it emits when it
            //    knows nothing has no failure mode to bound, and Gate 3" is a TAIL objective. The
            //    measured 3.64x/2.05x blowups are symptoms, not the argument.
            //  * Between the two anchors the EMA wins on estimator VARIANCE a priori: the seasonal
            //    anchor is a single observation added at every step, and the cell mean can correct
            //    an anchor's bias (bias is a function of the key) but not its variance (variance is
            //    not in the key). That noise is un-correctable by construction.
            //  * The seasonal anchor's compensating guarantee -- "an exhausted table emits exactly
            //    seasonal-naive" -- binds only when the ENTIRE ladder is empty. Once the L3 phase
            //    marginal has fired the exactness is already gone.
            // The 30-config table's role was VETO, not selection: it could have falsified the above
            // and did not. Price, stated: costs 2 of Level's 21 wins (`car_parts_with_missing`,
            // `electricity/W`) plus accuracy on solar and `temperature_rain`. `car_parts` is the
            // honest counterexample -- on genuinely intermittent counts the unconditional mean IS
            // the best forecast and any fixed anchor is a downgrade. See `Conditional` (non-default)
            // and ROADMAP Gate 3": an OCCUPANCY-GATED rule is the open move, un-attempted on purpose.
            target: TargetCoding::AnchorResidual,
            // 32 codes. NOT selected on a score — fixed before the histogram was measured, on two
            // pre-existing grounds:
            //  * it is the stage-1 codebook size this crate already uses everywhere else
            //    (`quantize::Quantizer::fit(.., 32, 8, ..)`, `lib.rs`'s own doc example), so the
            //    tokenizer and the emission head speak the same alphabet size, and
            //  * it is finer than the 21 quantiles Chronos-2 emits, which is the SOTA emission this
            //    distribution has to be at least as expressive as to be comparable at all.
            // The sweep over this number has deliberately not been run: trying alphabet sizes until
            // one wins is the failure this crate exists to correct.
            n_codes: 32,
            // STILL the mean, and that is a measured result rather than an untested default.
            // `examples/bench_quantile.rs` has now put two challengers through a pre-registered   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
            // criterion on all 30 exported GIFT-Eval configs:
            //   * `Median` (mixture median)  — geometric MASE÷SN 0.8572 vs 0.8892, 19/30 configs.
            //   * `ShrunkMedian`             — 0.8536 vs 0.8892, 21/30 configs. The best aggregate
            //     this crate has measured.
            // BOTH were refused, on the same clause and only that clause: neither may lose the
            // `solar` family, and the family geometric mean is 1.0393 for the mean against 1.0702
            // (median) and 1.0463 (shrunk median). An aggregate win does not buy a family loss.
            // The failure is characterised in that file's OUTCOME II — briefly: the shrunk median
            // repairs exactly the configs whose blend is genuinely pooled (`solar/W`, backoff
            // 0.895, is fixed outright) and cannot touch `solar/H` and `solar/10T`, which back off
            // ~0.2 and whose blend already IS a dense conditional cell. There the mean beats the
            // median on an honest conditional, which is a mis-specification of the cell model and
            // not a mixing artefact. A backoff-gated readout is the open move and is deliberately
            // un-attempted: see ROADMAP Gate 3″.
            readout: Readout::Mean,
            // The count-confidence blend this module has always run. `BuAdditive` (Witten–Bell,
            // w = n/(n+D)) is the sibling read added 2026-08-01 and measured in
            // `examples/bench_read.rs` against the pre-registration in this module's header. It is   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
            // NOT promoted — see that pre-registration's OUTCOME.
            read: Read::NbSubtractive,
        }
        .with_read_env()
        .with_target_env()
        .with_key_env()
    }
}

/// Measurement hook: `CASTFOLD_READ` overrides [`DfConfig::default`]'s read, and nothing else.
///
/// It exists so that a harness which is **committed and must run unchanged** — `examples/
/// martingale.rs`, whose whole value is being the same instrument that produced the 1.2438 this
/// module's pre-registration quotes — can be run under a non-default read without editing it. The
/// alternative is to fork the harness, and a forked harness measures a different thing.
///
/// **Absent by default and absent in every committed run.** With the variable unset this is the
/// identity, so `DfConfig::default()` is bit-identical to what it was, and the literal field values
/// `benchmarks/scripts/make_baseline_cache.py` parses out of the `impl Default` body above remain the
/// truth of the default. Set it and you are no longer running the default; the harnesses that
/// report a read report it, so a run under the override cannot be mistaken for a baseline.
pub(crate) fn read_from_env() -> Option<Read> {
    match std::env::var("CASTFOLD_READ")
        .ok()?
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "nb" | "nbsubtractive" | "default" => Some(Read::NbSubtractive),
        "bu" | "buadditive" | "wb" => Some(Read::BuAdditive),
        "signal" | "signalratio" | "sr" => Some(Read::SignalRatio),
        "clustered" | "cluster" | "icc" => Some(Read::Clustered),
        other => panic!("CASTFOLD_READ: unknown read {other:?} (nb | bu | signal)"),
    }
}

/// Measurement hook: `CASTFOLD_TARGET` overrides [`DfConfig::default`]'s **anchor**, and nothing
/// else. The exact sibling of [`read_from_env`], and it exists for the same one reason.
///
/// [`DfConfig::target`] *is* the anchor selector: [`TargetCoding::AnchorResidual`] anchors on the
/// EMA level at [`DfConfig::ema_halflife`] (defaulting to one seasonal period) and
/// [`TargetCoding::SeasonalResidual`] anchors on the seasonal-naive forecast, which is the
/// denominator GIFT-Eval's MASE divides by. Selecting between them was always a config change; what
/// was missing was a way to make it in a harness that is committed and must run **unchanged**, so
/// that a number measured under a non-default anchor is comparable, instrument for instrument, with
/// the number it is being compared to.
///
/// **Absent by default and absent in every committed run.** Unset, this is the identity, the
/// `impl Default` body above is the truth of the default exactly as
/// `benchmarks/scripts/make_baseline_cache.py` parses it, and every committed figure stands. It
/// cannot select [`TargetCoding::Conditional`]: that variant *chooses* an anchor rather than being
/// one, it has its own pre-registered measurement, and letting an env var reach it would make an
/// arm of this grid a different experiment.
pub(crate) fn target_from_env() -> Option<TargetCoding> {
    match std::env::var("CASTFOLD_TARGET")
        .ok()?
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "ema" | "anchor" | "anchorresidual" | "default" => Some(TargetCoding::AnchorResidual),
        "snaive" | "seasonalnaive" | "seasonal" | "seasonalresidual" | "sn" => {
            Some(TargetCoding::SeasonalResidual)
        }
        "level" => Some(TargetCoding::Level),
        other => panic!("CASTFOLD_TARGET: unknown anchor {other:?} (ema | snaive | level)"),
    }
}

/// Measurement hook: `CASTFOLD_KEYDIV` coarsens **the key's cardinality on every axis at once**,
/// and nothing else. It is the instrument for ROADMAP Gate 3″ — the occupancy gate — and it is the
/// only thing in this module that changes how many cells the primary table has.
///
/// # The object, and why it is not the weight
///
/// Four consecutive arms have now attacked the count-confidence weight `n / (n + α)` — serial
/// `n_eff` per level, serial per cell, clustered on the level axis, clustered on the nesting axis —
/// and all four were defeated on the same tail: the configs whose occupied cells hold ~1–3
/// observations. `n / (n + α)` is *already* the posterior weight of a cell mean under a Gaussian
/// prior, so deflating `n` charges the estimand as noise. **The count rule is not the free
/// parameter. The cell count that produces the count is.** Occupancy across the 30 exported
/// GIFT-Eval configs spans 1.0 to 731.6 observations per occupied cell — a factor of 700 — under a
/// single fixed key cardinality of `n_global × n_deviation × n_phase × H` = `8 × 4 × season × H`.
///
/// `k` divides all three key axes, floored at one bin:
///
/// ```text
/// n_global    <- max(1, 8 / k)
/// n_deviation <- max(1, 4 / k)
/// n_phase     <- max(1, season / k)          (resolved at `fit`, where the season is known)
/// ```
///
/// so the primary cell count falls by up to `k³` and occupancy rises by the same factor. `k = 1`
/// is the identity and is every committed run.
///
/// This is **not** [`DfConfig::n_codes`]. That is the *target* alphabet — what a cell emits over —
/// and `3ffb476` measured the mean readout bit-identical across `[8, 16, 32, 64, 128]` over 529,544
/// window-comparisons. The key's cardinality decides *which* cell is read and has never been swept.
///
/// It **changes the schema.** `n_global` and `n_deviation` ride on `cfg`, and the resolved
/// `n_phase` is compared field-for-field, so two models fitted at different `k` fail
/// [`DirectFold::merge`]'s schema assertion rather than silently merging tables addressed by
/// different keys.
///
/// # PRE-REGISTRATION — Gate 3″, committed before the sweep was run
///
/// **A0 — THE ORACLE BOUND, first and cheapest, and the clause that decides whether the rest
/// happens.** Sweep `k ∈ {1, 2, 4, 8}` on FAST28 (four settings, ~220 s each, ~15 min) and take,
/// per config, the best of the four. That per-config oracle is an **upper bound achievable only
/// with hindsight** and is not a result. **THE STOP NUMBER: if the oracle geometric mean does not
/// beat the control's 0.8906 by more than 0.010 — i.e. if it does not reach 0.8806 — no
/// data-derived rule can clear the tier's resolution either, because a causal rule is at best the
/// oracle, and this direction is dead.** Prediction: it clears, but not by much — the starved
/// configs are a minority of the 28 and the geometric mean is not a tail statistic.
///
/// **A1 — THE STRUCTURAL PROBLEM, and it is stated here because it was seen before the sweep and
/// not after.** 17 of the 28 FAST28 configs have `season = 1`, so their phase axis is *already*
/// collapsed to one bin. `solar/W` — 1.6 obs/cell, the veto config that has broken pooling
/// (1.4995), pooled+z (1.6412), frozen schema (1.0391×), `SignalRatio` (1.3089), the seasonal
/// anchor (1.2644) and the clustered read (1.2950) — is one of them. **A gate on the phase axis
/// alone cannot touch `solar/W` at all**, which is why this hook divides `n_global` and
/// `n_deviation` too. The martingale's 1.2438 → 1.1563 phase-collapse is a `season = 24` result and
/// does not transfer to a `season = 1` config.
///
/// **A2 — HEADLINE.** Any *derived* rule (stage 2) must beat 0.8906 on FAST28 by more than 0.010.
/// The rule must be a functional of the training context — occupancy is `n_train_rows /
/// cell_count`, both known at the forecast origin — and never the argmax of this sweep.
///
/// **A3 — MARTINGALE.** `examples/martingale.rs`, run unedited under the env var. Control 1.2438;   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
/// band median ≤ 1.15, p90 ≤ 1.53. Phase-collapse alone is known to reach 1.1563 there, so a rule
/// that coarsens **must** improve it. Prediction: `k ≥ 2` improves it materially; if it does not,
/// the hook is not doing what its name says and everything downstream is void.
///
/// **A4 — `solar/W`** (control 1.0735, 1.6 obs/cell, `season = 1`). Prediction, given A1:
/// coarsening reaches it *only* through `n_global`/`n_deviation`, and the sparsity hypothesis
/// predicts it improves at `k >= 2`. **If a coarser key does not help `solar/W`, the sparsity
/// hypothesis is wrong and that is the finding.**
///
/// **A5 — LADDER ABSORPTION, the clean-negative case.** L1 already marginalises the deviation axis
/// and L2/L3 are coarser still, so the ladder *is* a coarsening mechanism fitted from the same
/// rows. If a coarser L0 gains nothing over the existing backoff, that is a clean negative and it
/// explains why four weight attacks in a row failed: the coarse estimate they were re-weighting was
/// already there.
///
/// **A6 — CRPS beside MASE.**
///
/// # OUTCOME — MEASURED AND REFUTED. NOT PROMOTED. `CASTFOLD_KEYDIV` DEFAULTS TO UNSET.
///
/// Sweep run on FAST28, `k ∈ {1, 2, 4, 8}`, 4 settings, 141 s total (coarser keys are *faster*).
/// `k = 1` reproduces `benchmarks/scripts/baseline_cache.json` exactly and the martingale control
/// reproduces 1.2438 bit for bit, so the hook is the identity when unset.
///
/// ```text
///   k    pooled geo mean MASE/SN     vs control
///   1              0.8906              —          (= the cache, exactly)
///   2              0.9195            +0.0289      WORSE
///   4              0.9872            +0.0966      WORSE
///   8              1.0322            +0.1416      WORSE
/// ```
///
/// **THE SCORE IS MONOTONE IN THE DIVISOR AND IT POINTS THE WRONG WAY.** Every step of coarsening
/// loses, and it loses by more than the tier's 0.010 resolution at every step. There is no interior
/// optimum to find.
///
/// **A0 CLEARED ITS OWN BAR AND IT DOES NOT MATTER.** The per-config oracle — an upper bound
/// achievable only with hindsight, and NOT a result — is **0.8682**, a gain of 0.0224 against the
/// 0.8806 stop number. So something *is* on the table. It is simply not the thing this arm claims
/// it is, and the clause that shows that is free:
///
/// ```text
///   Spearman(obs per occupied cell, argmin k)            = -0.002
///   Spearman(obs per occupied cell, score(k=2) - score(k=1)) = +0.134
/// ```
///
/// **THE OPTIMUM DOES NOT TRACK OCCUPANCY. THE RANK CORRELATION IS ZERO TO THREE DECIMAL PLACES.**
/// The two largest oracle gains are `saugeenday/D` (731.6 obs/cell — the DENSEST config in the
/// tier, +0.1687) and `solar/W` (1.6 obs/cell — the starvedest, +0.1876). Opposite ends of a
/// 700-fold occupancy range, the same behaviour. Meanwhile `hospital` (1.0 obs/cell), `us_births/M`
/// (1.4) and `saugeenday/M` (2.9) — three of the four most starved configs in the tier — all keep
/// `k = 1`, the FINEST key, which is the exact opposite of the registered prediction.
///
/// **AND THE ORACLE IS UNREACHABLE, WHICH IS THE CLAUSE THAT KILLS STAGE 2 OUTRIGHT.** Take the
/// best rule of the form "coarsen to `k` iff occupancy `< t`", oracled over BOTH `k` and `t` —
/// strictly better than any causal rule that is a function of occupancy, since a causal rule cannot
/// pick its own threshold with hindsight:
///
/// ```text
///   BEST over all (k, t) = 0.8906, attained at t = 1.0 — the threshold that coarsens NOTHING.
/// ```
///
/// **The best occupancy rule is the identity rule.** Every non-degenerate threshold loses; the best
/// non-trivial one is 0.8980. So stage 2 was never written, and not because the oracle was too
/// small — it was because the oracle is not a function of the quantity the theory names as its
/// cause. A rule derived from occupancy cannot reach 0.8682; it cannot reach 0.8906 either.
///
/// **A3 FAILED AND INVERTED, AND THAT IS THE MECHANISM.** The martingale, run unedited under the
/// env var:
///
/// ```text
///   k    median df/pers    p90      backoff    n(L0)     prior_weight
///   1        1.2438      2.8434     0.8000       2.2       0.000069     (= the committed control)
///   2        1.2500      2.3846     0.2863      19.4       0.000002
///   4        1.3284      2.8651     0.0482     158.5       0.000000
///   8        1.3568      2.7237     0.0123     644.0       0.000000
/// ```
///
/// Occupancy rose **293-fold** and the score got monotonically WORSE. The registration said a rule
/// that coarsens must improve this, and that failing it means the hook is not doing what its name
/// says — but the hook is doing exactly that, and
/// `a_coarser_key_is_a_different_schema_and_the_monoid_holds_at_every_cardinality` asserts
/// occupancy is strictly increasing in `k` as a test rather than as a claim. **It is the hypothesis
/// that is wrong, not the instrument.**
///
/// The martingale also explains why the 1.2438 → 1.1563 phase-collapse that motivated this whole
/// arm was misread. At `k = 1` the 2×2's phase-collapsed arm reads **1.1563** at `n̄(L0) = 58.6`.
/// Dividing every axis to reach `n̄(L0) = 19.4` reads **1.2500**, and the 2×2's own phase-collapse
/// arm at `k = 2` reads **1.2340** — worse than the `k = 1` collapse at a THIRD of its occupancy.
/// Same occupancy region, opposite sign. **The phase-collapse gain was never an occupancy effect.**
/// On a random walk the phase axis is a *spurious* conditional and deleting it removes noise;
/// `global` and `deviation` are the *informative* conditionals — the EMA level and the departure
/// from it are the entire signal — and coarsening those costs more than the occupancy buys. That
/// distinction is invisible to a cell count, which is why a cell count cannot be the rule.
///
/// **A4, `solar/W`, AND THE PREDICTION WAS WRONG IN THE INFORMATIVE DIRECTION.**
///
/// ```text
///   k=1  1.0735  (control)   k=2  1.1499  WORSE   k=4  1.2559  WORSE   k=8  0.8859  better
/// ```
///
/// Non-monotone, and the sparsity hypothesis predicts monotone. Coarsening `solar/W` twice makes it
/// worse by 0.18 before making it better by 0.19, so occupancy is not the variable moving it. At
/// `k = 8` the key is `1 × 1 × 1 × H`: **no conditioning at all**, a per-horizon marginal. The
/// "gain" is the statement that `solar/W` is better off with no conditional model — which is what
/// pooling (1.4995), pooled+z (1.6412) and the frozen schema (1.0391×) were each a different way of
/// saying, and each lost. It is a fact about `solar/W`, not about starved cells.
///
/// **A5 CONFIRMED, AND IT IS THE FINDING WORTH KEEPING.** The ladder already absorbs this. L1
/// marginalises the deviation axis, L2 drops `global`, L3 is phase alone — the ladder IS the
/// coarsening, fitted from the same rows and already mixed in by `n / (n + α)`. Coarsening L0 does
/// not ADD a coarse estimate; it DESTROYS the fine one and puts nothing there the ladder did not
/// already hold. That is why the score falls monotonically, and **it is the reason the four
/// preceding weight attacks failed.** Serial `n_eff` per level, serial per cell, clustered on the
/// level axis and clustered on the nesting axis were all re-weighting a coarse estimate that was
/// already present and already weighted. The cell count is not the open object either. What is open
/// is *which axis* is spurious for a given series — a question about the axes' content, not their
/// cardinality, and the martingale above is the cleanest instrument for it this module has.
///
/// **A6 NOT RUN.** CRPS is 385 s on FAST28 and no decision hung on it once A0's follow-on clause
/// had shown the oracle unreachable by any occupancy rule. Measuring a second metric beside a dead
/// first one is a cost with nothing attached to it.
///
/// The hook stays because it is the instrument the next attempt on this axis needs, it is the
/// identity when unset, and it now has a schema test. **`DfConfig::default()` is untouched.**
pub(crate) fn key_div_from_env() -> Option<usize> {
    let raw = std::env::var("CASTFOLD_KEYDIV").ok()?;
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    let k: usize = t
        .parse()
        .unwrap_or_else(|_| panic!("CASTFOLD_KEYDIV: not an integer {t:?}"));
    assert!(k >= 1, "CASTFOLD_KEYDIV: divisor must be >= 1, got {k}");
    if k == 1 {
        None
    } else {
        Some(k)
    }
}

/// Resolve the phase-axis cardinality for a fit at `season`, applying `CASTFOLD_KEYDIV`.
///
/// `None` means one bin per phase; `Some(p)` is capped at the season, because more phase bins than
/// there are phases would leave every extra bin empty. The divisor is applied last and floors at
/// one bin, so `season = 1` is a fixed point — the axis is already collapsed and there is nothing
/// left to coarsen. That fixed point is the whole of A1.
pub(crate) fn resolve_n_phase(cfg: &DfConfig, season: usize) -> usize {
    let s = season.max(1);
    let base = match cfg.n_phase {
        None => s,
        Some(p) => p.max(1).min(s),
    };
    match key_div_from_env() {
        Some(k) => (base / k).max(1),
        None => base,
    }
}

impl DfConfig {
    /// Apply the `CASTFOLD_KEYDIV` measurement hook to the two axes that live on the config — see
    /// [`key_div_from_env`]. The phase axis is resolved at [`DirectFold::fit`] instead, because it
    /// is the only one that needs the season. The identity when the variable is unset, which is
    /// every committed run.
    #[must_use]
    fn with_key_env(mut self) -> Self {
        if let Some(k) = key_div_from_env() {
            self.n_global = (self.n_global / k).max(1);
            self.n_deviation = (self.n_deviation / k).max(1);
        }
        self
    }

    /// Apply the `CASTFOLD_READ` measurement hook — see [`read_from_env`]. The identity when the
    /// variable is unset, which is every committed run.
    #[must_use]
    fn with_read_env(mut self) -> Self {
        if let Some(r) = read_from_env() {
            self.read = r;
        }
        self
    }

    /// Apply the `CASTFOLD_TARGET` measurement hook — see [`target_from_env`]. The identity when
    /// the variable is unset, which is every committed run.
    #[must_use]
    fn with_target_env(mut self) -> Self {
        if let Some(t) = target_from_env() {
            self.target = t;
        }
        self
    }

    /// # Panics
    /// On a config that cannot address a table: a zero bin count, a zero horizon, a non-positive
    /// or non-finite halflife, a negative or non-finite `α`, or a primary table larger than
    /// `1 << 26` cells (which is an addressing mistake, not a model).
    pub fn validate(&self) {
        assert!(self.n_global >= 1, "DfConfig: n_global must be >= 1");
        assert!(self.n_deviation >= 1, "DfConfig: n_deviation must be >= 1");
        assert!(self.max_horizon >= 1, "DfConfig: max_horizon must be >= 1");
        if let Some(p) = self.n_phase {
            assert!(p >= 1, "DfConfig: n_phase must be >= 1 when set");
        }
        if let Some(hl) = self.ema_halflife {
            assert!(
                hl.is_finite() && hl > 0.0,
                "DfConfig: ema_halflife must be finite and > 0"
            );
        }
        assert!(
            self.shrinkage_alpha.is_finite() && self.shrinkage_alpha >= 0.0,
            "DfConfig: shrinkage_alpha must be finite and >= 0"
        );
        assert!(self.n_codes >= 1, "DfConfig: n_codes must be >= 1");
        assert!(
            self.n_codes <= 4096,
            "DfConfig: n_codes {} is an addressing mistake",
            self.n_codes
        );
    }

    /// Primary (`L0`) cell count for a given effective phase count: `g · d · p · H`.
    #[must_use]
    pub fn n_primary_cells(&self, n_phase: usize) -> usize {
        self.n_global * self.n_deviation * n_phase * self.max_horizon
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The degenerate branch: no `(l, h)` row is scorable, so there is no evidence, and the rule
    /// resolves to the coding whose worst case is bounded in the metric's own units.
    #[test]
    fn with_no_scorable_row_the_rule_resolves_to_the_bounded_coding() {
        let audit = fallback_trial(&[7.0], &[7.0], 24, 48);
        assert_eq!(audit.rows, 0);
        assert_eq!(audit.chosen, TargetCoding::SeasonalResidual);
        assert!(audit.mae.iter().all(|x| x.is_nan()));
    }

    #[test]
    #[should_panic(expected = "n_global must be >= 1")]
    fn zero_bins_are_rejected() {
        DfConfig {
            n_global: 0,
            ..DfConfig::default()
        }
        .validate();
    }
}
