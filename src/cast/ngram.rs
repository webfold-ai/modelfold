//! The pipeline: **quantize → fold → roll out → decode**.
//!
//! This module wires wave 1's four independent pieces into a forecaster and adds nothing
//! statistical of its own. Everything here is a composition:
//!
//! ```text
//!   fit(history)      coding      quantize                 fold
//!   ─────────────►  x or Δx  ──► Codebook::fit ──► u8 symbols ──► CountLM(order)
//!
//!   forecast(ctx)     coding      quantize          dist(key)        emit          decode
//!   ─────────────►  x or Δx  ──► symbols ──► Reader::dist ──► conditional_mean ──► + last
//!                                    ▲                                                │
//!                                    └──────────── re-key on the emitted symbol ◄──────┘
//! ```
//!
//! # What is *not* here, deliberately
//!
//! No config sweep, no default chosen because it scored well, no per-window selection. The
//! defaults in [`Config::default`] are the *historical* configuration (`k32x8`, order 8), picked
//! before any number was measured, and they are documented as such. The one data-dependent choice
//! — delta vs. level coding — is exposed as an explicit enum and, in [`Config::auto`], decided by
//! a closed-form statistic of the history, not by trying both and keeping the winner. The original
//! castfold's headline number came from picking the best of six configs on one window; that is the
//! failure this crate exists to correct, so the knobs are the caller's and the rule is written
//! down.
//!
//! # Leakage
//!
//! [`CastFold::fit`] sees `history` and nothing else. [`CastFold::forecast`] sees `context` and
//! nothing else; it never receives, and has no way to reach, the values at or after the forecast
//! origin. The rollout is strictly causal: step `k` is keyed on the context symbols plus the
//! model's *own* first `k` emissions, re-encoded through the same codebook. Consequently
//! `forecast(ctx, h)[..j] == forecast(ctx, j)` for every `j <= h`, which is asserted in
//! `tests/model_test.rs::forecast_is_a_causal_prefix_rollout` — a look-ahead of any kind would
//! break it. The primary leakage test is
//! `tests/model_test.rs::forecast_is_identical_when_the_target_is_destroyed`, which also carries
//! its own positive control — a deliberately leaky pipeline fitted on `context ++ tail`, run
//! through the same three destroyers at a *fixed row count* so that "24 extra rows perturb the
//! codebook" is held constant and only the target's values vary. (A `shift > 0` control was tried
//! first and retired: information-free tails of the same length move the forecast by up to 80x more
//! than the real leak does, so it had no power. The measurement is printed by that test.)
//! `tests/model_test.rs::the_benchmarks_metric_path_never_sees_the_target` covers the second route
//! into the numbers — the benchmark's inlined `fit`+`rollout` and the `mase` denominator slice,
//! neither of which goes through the leakage test's helper.
//!
//! # Alphabet
//!
//! [`CountLM`] counts *bytes*, so the symbol alphabet is capped at 256: `k1 * k2 <= 256`.
//! [`Config::validate`] rejects anything larger rather than letting `k1*k2 = 1024` (the historical
//! `k64x16`) silently wrap through `as u8`. `k64x16` is therefore **not** usable with this
//! pipeline; it would need a `CountLM` over a `u16` alphabet, which does not exist.
//!
//! # Measured behaviour — read this before quoting a number
//!
//! GIFT-Eval hourly datasets, first 10 series by index, **every** test window, MASE at the
//! dataset's own seasonality (`tests/model_test.rs::benchmark_real_datasets`, `--release`):
//!
//! ```text
//!   dataset          n_win  castfold(auto)  castfold(level)  persistence  seasonal-naive  backoff
//!   solar/H            190          2.9295           4.5522       2.0284          0.9231   0.80
//!   LOOP_SEATTLE/H     190          1.7539           1.6020       1.7565          1.4691   0.65
//!   electricity/H      200          3.6878           2.4426       2.0321          0.9263   0.78
//! ```
//!
//! **This forecaster loses to seasonal-naive on all three datasets** — by 3.2x, 1.2x and 4.0x —
//! and beats it on 4.2% / 38.4% / 3.0% of windows. It is at best level with persistence. The
//! number to look at is the last column: **the mean emission backoff is 0.65–0.80**, i.e. two
//! thirds to four fifths of every emitted value is the unconditional prior. The model is mostly
//! shrugging, and the reason is measured in
//! `tests/model_test.rs::continuous_valued_series_have_unique_contexts_so_the_model_backs_off`:
//! with a 256-symbol alphabet and an order-8 key, **100.0% of order-8 contexts are unique in all
//! six (generator, coding) cases measured**, so the top lane holds a single count that Kneser–Ney
//! discounts away. Scope that honestly: those six cases are the three *synthetic* generators
//! (random walk, noisy periodic, AR(1) φ=0.9) under both codings. Nothing in this crate measures
//! context uniqueness on the GIFT-Eval data itself; what the GIFT-Eval runs do measure is the
//! consequence, the 0.65–0.80 backoff column above. Where the
//! symbol stream genuinely repeats — an exactly periodic pattern — the same code is 96x (delta)
//! to 782x (level) better than persistence with backoff 0.001. Recurrence in the symbol stream,
//! not the wiring, is the binding constraint.
//!
//! Two further honest notes. `Config::auto` chose `Delta` on all three datasets, and `Level`
//! scored better on two of them — the `ρ₁ > 1/2` rule is about the *variance of the coded
//! quantity*, which is not the same thing as forecast skill once the emission is dominated by
//! backoff. The defaults have **not** been changed in response to any of this; picking `Level`
//! because it won 2 of 3 test sets is precisely the selection bias this rebuild exists to correct.
//! If you want to choose, choose on [`crate::cast::gift::SeriesSet::validation_window`], which exists
//! for exactly that.
//!
//! # Encoder choice
//!
//! Symbols are produced by [`Codebook::encode_nearest`], not [`Codebook::encode`]. The greedy
//! encoder is what the original described, but wave 1 measured it costs 1.34x in reconstruction
//! MSE on real turnover increments (`quantize.rs`, `greedy_encode_vs_exhaustive_nearest`), and at
//! `k1*k2 <= 256` the exhaustive search is 256 comparisons — irrelevant next to a `dist` call.
//! Both encoders address the same alphabet, so this changes distortion only, never the interface.

use crate::cast::emit::{conditional_mean, emission_backoff_mass, mode, unconditional};
use crate::cast::lloyd::{deltas, Codebook};
use crate::countlm::Reader;
use crate::CountLM;

// ---------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------

/// What the codebook and the count model are built over: the levels themselves, or their first
/// difference.
///
/// # The rule, in closed form
///
/// For a weakly stationary series with variance `V` and lag-1 autocorrelation `ρ₁`,
///
/// ```text
/// Var(Δx) = Var(x_t) + Var(x_{t-1}) - 2 Cov(x_t, x_{t-1}) = 2V(1 - ρ₁)
/// ```
///
/// so `Var(Δx) < Var(x)` **iff `ρ₁ > 1/2`**. A quantiser spends its `k1·k2` levels on whichever
/// quantity it is handed, so the coding that makes the quantity *narrower* gets more resolution
/// per level; and the count model wants a stationary alphabet, which increments give and drifting
/// levels do not. Above `ρ₁ = 1/2` those two pull the same way and delta coding wins. Below it,
/// differencing actively *amplifies* the variance — on a mean-reverting column wave 1 measured
/// level coding winning by 708x — and it also throws away the mean, which for a mean-reverting
/// series is the single most informative number available.
///
/// [`Config::auto`] applies exactly this test. It is a property of the history, not of the crate,
/// which is why the enum is public and the default is not silently "whatever scored better".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Coding {
    /// Model `Δx`; the forecast integrates the emitted increments off the last context value.
    /// Correct when `ρ₁ > 0.5`.
    Delta,
    /// Model `x` directly. Correct when `ρ₁ <= 0.5` (mean-reverting / weakly-correlated series).
    Level,
}

/// How a point forecast is read off a predicted distribution.
///
/// Note this shadows [`crate::cast::emit::Emission`], which is a *result* struct rather than a choice;
/// import both explicitly if you need them in the same scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Emission {
    /// [`conditional_mean`] — `E[level | ctx]`, the L2-optimal point forecast, and the only one
    /// that degrades gracefully: a fully backed-off context emits the unconditional mean.
    Mean,
    /// [`mode`] — the L0-optimal point forecast. Kept for comparison. Its failure mode is the one
    /// this rebuild exists to avoid: the argmax of a fully backed-off distribution is still a
    /// concrete level, so a model that knows nothing still emits a confident number.
    Mode,
}

/// Everything that determines a [`CastFold`]. All fields are public: a config is data, and the
/// caller owns it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Config {
    /// Stage-1 (coarse) codebook levels.
    pub k1: usize,
    /// Stage-2 (residual) codebook levels. `k1 * k2` must be `<= 256`.
    pub k2: usize,
    /// Context order of the [`CountLM`], in symbols. Must be in `1..=64`.
    pub order: usize,
    /// Level vs. delta coding — see [`Coding`].
    pub coding: Coding,
    /// Mean vs. mode emission — see [`Emission`].
    pub emission: Emission,
}

impl Default for Config {
    /// The **historical** configuration, not a tuned one: `k32x8` (32 coarse × 8 residual = a
    /// 256-symbol byte alphabet), order 8 (`modelfold`'s tested default and the largest
    /// losslessly-packed Kneser–Ney order), delta coding, mean emission.
    ///
    /// These were fixed before anything was measured and have not been moved since. Prefer
    /// [`Config::auto`], which keeps them but decides [`Coding`] from the data.
    fn default() -> Self {
        Config {
            k1: 32,
            k2: 8,
            order: 8,
            coding: Coding::Delta,
            emission: Emission::Mean,
        }
    }
}

impl Config {
    /// Explicit constructor. Validates eagerly — see [`Config::validate`].
    #[must_use]
    pub fn new(k1: usize, k2: usize, order: usize, coding: Coding, emission: Emission) -> Config {
        let c = Config {
            k1,
            k2,
            order,
            coding,
            emission,
        };
        c.validate();
        c
    }

    /// [`Config::default`] with [`Coding`] decided by the data: `Delta` iff
    /// `lag1_autocorr(history) > 0.5`, `Level` otherwise. See [`Coding`] for the derivation.
    ///
    /// This measures the history it is given and nothing else, so calling it with a window's
    /// `context` is leak-free; calling it with the full series is not, and is your bug, not the
    /// crate's.
    ///
    /// A constant or single-point history has no defined autocorrelation; [`lag1_autocorr`]
    /// returns `0.0` there and this returns `Level`, which reproduces a constant exactly.
    #[must_use]
    pub fn auto(history: &[f64]) -> Config {
        let coding = if lag1_autocorr(history) > 0.5 {
            Coding::Delta
        } else {
            Coding::Level
        };
        Config {
            coding,
            ..Config::default()
        }
    }

    /// Size of the symbol alphabet, `k1 * k2`.
    #[inline]
    #[must_use]
    pub fn n_symbols(&self) -> usize {
        self.k1 * self.k2
    }

    /// # Panics
    /// If `k1 == 0`, `k2 == 0`, `k1 * k2 > 256` (the alphabet must fit a byte — see the module
    /// docs), or `order` is outside `1..=64` (what [`CountLM::new`] accepts).
    pub fn validate(&self) {
        assert!(
            self.k1 >= 1 && self.k2 >= 1,
            "Config: k1 and k2 must be >= 1"
        );
        assert!(
            self.k1.checked_mul(self.k2).is_some_and(|n| n <= 256),
            "Config: k1*k2 = {}x{} exceeds the 256-symbol byte alphabet a CountLM can count",
            self.k1,
            self.k2
        );
        assert!(
            (1..=64).contains(&self.order),
            "Config: order {} outside CountLM's 1..=64",
            self.order
        );
    }
}

/// Lag-1 autocorrelation of `xs` — the statistic [`Config::auto`] switches on.
///
/// `ρ₁ = Σ_{t≥1}(x_t − x̄)(x_{t−1} − x̄) / Σ_t (x_t − x̄)²`, the standard biased (denominator over
/// all `n` terms) estimator. Returns `0.0` — *not* `NaN` — when it is undefined: fewer than two
/// points, or zero variance. `0.0` routes [`Config::auto`] to [`Coding::Level`], which is the
/// right answer for a constant series (it reproduces the constant exactly) and the conservative
/// one for a series too short to say anything about.
///
/// # Panics
/// If any element is non-finite.
#[must_use]
pub fn lag1_autocorr(xs: &[f64]) -> f64 {
    assert!(
        xs.iter().all(|v| v.is_finite()),
        "lag1_autocorr: input must be all-finite"
    );
    if xs.len() < 2 {
        return 0.0;
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var: f64 = xs.iter().map(|&x| (x - mean) * (x - mean)).sum();
    if var <= 0.0 {
        return 0.0;
    }
    let cov: f64 = xs.windows(2).map(|w| (w[0] - mean) * (w[1] - mean)).sum();
    cov / var
}

// ---------------------------------------------------------------------------------------------
// The forecaster
// ---------------------------------------------------------------------------------------------

/// One step of a rollout, with the diagnostics needed to tell prediction from shrugging.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    /// The forecast value in the series' own units — integrated already, under [`Coding::Delta`].
    pub value: f64,
    /// What the emission produced in *coded* space: an increment under [`Coding::Delta`], a level
    /// under [`Coding::Level`].
    pub coded: f64,
    /// The symbol this step contributed to the rolling key, i.e. `encode_nearest(coded)`.
    pub symbol: u8,
    /// [`emission_backoff_mass`] — the weight this emission placed on the unconditional mean, in
    /// `[0, 1]`. `1.0` means no lane resolved *inside the alphabet*: the model recognised nothing
    /// and emitted its prior. Report the mean of this over a rollout before reporting an error
    /// number; a good MASE built out of `1.0`s is a baseline in disguise.
    pub emission_backoff: f64,
}

/// A fitted forecaster: a two-stage codebook, a count model over the symbols it produces, and the
/// config that built both.
///
/// Not `Clone` — [`CountLM`] is not. Fit once, forecast many times; [`CastFold::forecast`] takes
/// `&self` and mutates nothing, so it is safe to share.
pub struct CastFold {
    cfg: Config,
    codebook: Codebook,
    /// `codebook.levels()`, hoisted: the emission dots against it once per step.
    levels: Vec<f64>,
    lm: CountLM,
    /// Built once at fit time. `CountLM::reader` regroups every count, so building it per
    /// `forecast` call would make the rollout cost scale with the training set.
    reader: Reader,
    /// `reader.dist(&[])`, hoisted for the backoff diagnostic.
    floor: [f64; 256],
}

impl CastFold {
    /// Fit the codebook and the count model to `history`.
    ///
    /// `history` is the **only** data this model will ever see. It must contain nothing at or
    /// after the forecast origin; the crate cannot check that for you, and it is the one error
    /// that invalidates every number downstream.
    ///
    /// Under [`Coding::Delta`] the codebook is fit to `deltas(history)` (`n − 1` values) and the
    /// symbols are increments; under [`Coding::Level`] it is fit to `history` itself. The
    /// `CountLM` then folds the symbol stream, yielding `len − 1` observations (`fold_range`
    /// starts at index 1 — the first symbol is context only).
    ///
    /// # Panics
    /// If `cfg` is invalid ([`Config::validate`]), if `history` holds a non-finite value, or if
    /// the coded stream is empty (`history.len() < 2` under `Delta`, `< 1` under `Level`).
    /// Non-finite input is rejected rather than imputed: a `NaN` would poison every centroid in
    /// the codebook, and the crate has no mandate to invent an imputation policy on your behalf.
    #[must_use]
    pub fn fit(history: &[f64], cfg: Config) -> Self {
        cfg.validate();
        assert!(
            history.iter().all(|v| v.is_finite()),
            "CastFold::fit: history must be all-finite (no NaN/inf) — impute before fitting"
        );
        let coded = code(history, cfg.coding);
        assert!(
            !coded.is_empty(),
            "CastFold::fit: nothing to fit — {:?} coding of a {}-point history is empty",
            cfg.coding,
            history.len()
        );
        let codebook = Codebook::fit(&coded, cfg.k1, cfg.k2);
        let levels = codebook.levels();
        let symbols = to_symbols(&codebook, &coded);
        let mut lm = CountLM::new(cfg.order);
        lm.fold(&symbols);
        let reader = lm.reader();
        let floor = unconditional(&reader);
        CastFold {
            cfg,
            codebook,
            levels,
            lm,
            reader,
            floor,
        }
    }

    /// Roll the model forward `horizon` steps from `context`.
    ///
    /// `context` is everything strictly before the forecast origin. It is *not* re-fit on — the
    /// codebook and the counts are the ones [`CastFold::fit`] built — it is only encoded, to key
    /// the first step. In the standard usage `fit(w.context, cfg)` then `forecast(w.context, h)`
    /// the same slice is passed twice; that is deliberate and is not leakage, since the window's
    /// target is in neither.
    ///
    /// The key is the trailing `order` symbols. **A context shorter than `order` symbols reaches
    /// only the continuation lanes and gets a materially different distribution** — this is a
    /// property of `Reader::dist`, re-measured in this crate by
    /// `tests/emit_test.rs::contract_short_context_reads_a_different_statistic` on a synthetic
    /// order-2 corpus whose true conditional is known in closed form:
    ///
    /// ```text
    ///                            emitted mean   cross-entropy of the true conditional
    ///   full-order context           0.899675                        0.882087 bits
    ///   context one symbol short     1.510345                        2.927100 bits
    ///   analytic truth               0.9                             0.881291 bits (its entropy)
    /// ```
    ///
    /// i.e. the short context emits `1.510` where the truth is `0.9`, and prices that truth at
    /// **3.3x the bits**. (A wave-1 note in an earlier revision of this docstring quoted the two
    /// mean figures as "1.510 vs 0.900 bits"; the numbers were right and the unit was not. The bits
    /// column above is the actual bits, measured here.)
    ///
    /// The context is not padded, because padding would fabricate observations; it is simply a
    /// weaker prediction, and it happens only when `context` is shorter than `order + 1` points.
    ///
    /// Returns exactly `horizon` values, in series units. Every value is finite whenever the
    /// codebook's levels are finite, which they are for any finite history.
    ///
    /// # Panics
    /// If `context` holds a non-finite value, or if `context` is empty under [`Coding::Delta`]
    /// (there is no level to integrate off — an increment model with no anchor is not a forecast).
    #[must_use]
    pub fn forecast(&self, context: &[f64], horizon: usize) -> Vec<f64> {
        self.rollout(context, horizon)
            .into_iter()
            .map(|s| s.value)
            .collect()
    }

    /// [`CastFold::forecast`] with per-step diagnostics. Same computation, same values — this is
    /// the one implementation and `forecast` is a projection of it.
    #[must_use]
    pub fn rollout(&self, context: &[f64], horizon: usize) -> Vec<Step> {
        assert!(
            context.iter().all(|v| v.is_finite()),
            "CastFold::forecast: context must be all-finite (no NaN/inf)"
        );
        assert!(
            !(self.cfg.coding == Coding::Delta && context.is_empty()),
            "CastFold::forecast: delta coding needs at least one context point to integrate from"
        );
        let mut symbols = to_symbols(&self.codebook, &code(context, self.cfg.coding));
        // Only read under `Delta`; `Level` emits absolute values and never touches it.
        let mut last = context.last().copied().unwrap_or(0.0);

        let mut out = Vec::with_capacity(horizon);
        for _ in 0..horizon {
            let key = &symbols[symbols.len().saturating_sub(self.cfg.order)..];
            let dist = self.reader.dist(key);
            let coded = match self.cfg.emission {
                Emission::Mean => conditional_mean(&dist, &self.levels),
                Emission::Mode => mode(&dist, &self.levels),
            };
            let value = match self.cfg.coding {
                Coding::Delta => last + coded,
                Coding::Level => coded,
            };
            last = value;
            // Re-key on the emission's own symbol: the model must condition on what it said, not
            // on anything it has not said yet. This is the whole of the causality argument.
            let symbol = self.codebook.encode_nearest(coded) as u8;
            symbols.push(symbol);
            out.push(Step {
                value,
                coded,
                symbol,
                emission_backoff: emission_backoff_mass(&dist, &self.floor, &self.levels),
            });
        }
        out
    }

    /// The config this model was fit with.
    #[inline]
    #[must_use]
    pub fn config(&self) -> Config {
        self.cfg
    }

    /// The fitted codebook.
    #[inline]
    #[must_use]
    pub fn codebook(&self) -> &Codebook {
        &self.codebook
    }

    /// `codebook().levels()`, already materialised — the vector the emission dots against.
    #[inline]
    #[must_use]
    pub fn levels(&self) -> &[f64] {
        &self.levels
    }

    /// The trained counts, for `signature()` / `merge` / diagnostics.
    #[inline]
    #[must_use]
    pub fn count_model(&self) -> &CountLM {
        &self.lm
    }

    /// The frozen Kneser–Ney read.
    #[inline]
    #[must_use]
    pub fn reader(&self) -> &Reader {
        &self.reader
    }

    /// Encode a slice of series values the way this model does internally: code it, then map each
    /// coded value to its nearest symbol. Exposed for tests and diagnostics.
    ///
    /// # Panics
    /// If `xs` holds a non-finite value.
    #[must_use]
    pub fn symbols(&self, xs: &[f64]) -> Vec<u8> {
        assert!(
            xs.iter().all(|v| v.is_finite()),
            "CastFold::symbols: input must be all-finite"
        );
        to_symbols(&self.codebook, &code(xs, self.cfg.coding))
    }
}

/// Apply the coding. `Delta` drops one point (`deltas` of `n` values is `n − 1`); `Level` copies.
fn code(xs: &[f64], coding: Coding) -> Vec<f64> {
    match coding {
        Coding::Delta => deltas(xs),
        Coding::Level => xs.to_vec(),
    }
}

/// Coded values → the byte alphabet. `Config::validate` guarantees `k1*k2 <= 256`, so the `as u8`
/// is lossless.
fn to_symbols(cb: &Codebook, coded: &[f64]) -> Vec<u8> {
    debug_assert!(cb.n_symbols() <= 256);
    coded.iter().map(|&x| cb.encode_nearest(x) as u8).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The switching statistic on two analytically known cases: a random walk (zero-mean i.i.d.
    /// increments, LCG-generated so the test is deterministic) has `ρ₁ → 1` (delta), an
    /// alternating series has `ρ₁ → −1` (level).
    #[test]
    fn lag1_autocorr_signs_are_right() {
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let walk: Vec<f64> = (0..200)
            .scan(0.0, |a, _| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *a += ((s >> 33) as f64 / (1u64 << 31) as f64) - 0.5;
                Some(*a)
            })
            .collect();
        assert!(
            lag1_autocorr(&walk) > 0.9,
            "random walk rho1 = {}",
            lag1_autocorr(&walk)
        );
        let alt: Vec<f64> = (0..200)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        assert!(
            (lag1_autocorr(&alt) + 1.0).abs() < 0.02,
            "alternating rho1 = {}",
            lag1_autocorr(&alt)
        );
        assert_eq!(
            lag1_autocorr(&[5.0; 50]),
            0.0,
            "constant has no defined rho1"
        );
        assert_eq!(lag1_autocorr(&[]), 0.0);
        assert_eq!(lag1_autocorr(&[1.0]), 0.0);
    }

    #[test]
    #[should_panic(expected = "256-symbol byte alphabet")]
    fn k64x16_is_rejected_not_wrapped() {
        let _ = Config::new(64, 16, 8, Coding::Delta, Emission::Mean);
    }

    #[test]
    #[should_panic(expected = "outside CountLM's 1..=64")]
    fn order_zero_is_rejected() {
        let _ = Config::new(32, 8, 0, Coding::Delta, Emission::Mean);
    }
}
