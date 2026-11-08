//! The anchor's timescale: which rule fills in a `None` [`DfConfig::ema_halflife`], the
//! `CASTFOLD_HALFLIFE` hook that selects it, and the two estimators behind the
//! non-shipped rules. Cut verbatim from the pre-split `phasefold` monolith (`be30a64`).

use super::*;

/// Which rule fills in [`DfConfig::ema_halflife`] when the caller leaves it `None`.
///
/// Selected by the `CASTFOLD_HALFLIFE` measurement hook, defaulting to [`HalflifeRule::Season`],
/// which is the rule this module has always shipped. See this module's `LocalLevel`
/// pre-registration for the derivation and the criteria.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HalflifeRule {
    /// **The shipped rule.** One seasonal period, unconditionally — the last fixed constant on the
    /// anchor path, and bit-identical to every number this project has committed.
    Season,
    /// The halflife implied by the series' own local-level decomposition: the steady-state Kalman
    /// gain of `y_t = μ_t + s_{t mod S} + ε_t`, `μ_t = μ_{t−1} + η_t`, with `σ_η²/σ_ε²` identified
    /// by method of moments off the lag-0 and lag-`S` autocovariances of `Δ_S y`. Nothing is
    /// searched and nothing is fitted to a score; see `local_level_halflife`.
    LocalLevel,
    /// The same local-level identification, applied to **the residual the key cannot explain**
    /// instead of to the raw series: the seasonal term is removed by the model's own
    /// `global × phase` sub-key rather than by `Δ_S`, which lets seasonal *wander* be charged to
    /// the key instead of to the level. A two-turn fixed point started at the incumbent
    /// `halflife = season`. See this module's `KeyResidual` pre-registration and
    /// [`key_residual_halflife`].
    ///
    /// **REFUTED, and kept only so the refutation stays measurable.** It differences the key
    /// residual at lag 1, which has no protection against a *residual* seasonal term, and every
    /// seasonal config collapses onto halflife 0. See the `MEASURED` block in this module's
    /// pre-registration and [`HalflifeRule::KeyResidualSeasonal`], which is the repair.
    KeyResidual,
    /// The repair `KeyResidual`'s refutation registered: the same key residual, differenced at the
    /// **season** rather than at lag 1. `ŝ` charges the seasonal *wander* to the key before the
    /// difference is taken — which is what `11e2a4f` could not do — and `Δ_S` still annihilates
    /// whatever fixed seasonal `ŝ` failed to remove, which is what `Δ_1` could not do. One
    /// property each, and neither predecessor has both.
    KeyResidualSeasonal,
}

/// How many turns of the `h ↦ T(h)` map [`HalflifeRule::KeyResidual`] takes. **Fixed here, decided
/// before measurement, and not adjustable from anywhere** — a tolerance tuned until a score moves
/// would be a fitted parameter wearing a convergence criterion's clothes.
const KEY_RESIDUAL_ITERS: usize = 2;

impl HalflifeRule {
    /// The halflife in samples this rule assigns to `history` at seasonal period `season`.
    ///
    /// [`HalflifeRule::LocalLevel`] falls back to `season` on a history the moment conditions
    /// cannot be formed from — the same "this estimator knows nothing, so do what was being done
    /// before" branch `level_alpha` takes when `τ̂² ≤ 0`.
    ///
    /// Public so the rule is measurable and testable **without** the process-wide
    /// `CASTFOLD_HALFLIFE` hook: `DfConfig { ema_halflife: Some(rule.resolve(h, s)), .. }` fits the
    /// same model the hook would, by construction — the hook's only job is to reach this function
    /// from a harness that must run unedited.
    #[must_use]
    pub fn resolve(self, history: &[f64], season: usize) -> f64 {
        self.resolve_for(history, season, &DfConfig::default())
    }

    /// [`HalflifeRule::resolve`] against a specific configuration's key axes.
    ///
    /// [`HalflifeRule::KeyResidual`] deseasonalises through the `global × phase` sub-key, so it
    /// needs the same `n_global`, `binning` and `n_phase` the table will be addressed by; the
    /// other two rules ignore `cfg` entirely and this is exactly [`HalflifeRule::resolve`] for
    /// them. `fit` calls this with its own `cfg`, so the estimate is formed on the key the model
    /// actually uses rather than on the default one.
    #[must_use]
    pub fn resolve_for(self, history: &[f64], season: usize, cfg: &DfConfig) -> f64 {
        match self {
            HalflifeRule::Season => season as f64,
            HalflifeRule::LocalLevel => {
                local_level_halflife(history, season).unwrap_or(season as f64)
            }
            HalflifeRule::KeyResidual => {
                key_residual_halflife(history, season, cfg, 1, KEY_RESIDUAL_ITERS)
                    .last()
                    .copied()
                    .unwrap_or(season as f64)
            }
            HalflifeRule::KeyResidualSeasonal => {
                key_residual_halflife(history, season, cfg, season.max(1), KEY_RESIDUAL_ITERS)
                    .last()
                    .copied()
                    .unwrap_or(season as f64)
            }
        }
    }
}

/// Measurement hook: `CASTFOLD_HALFLIFE` overrides which [`HalflifeRule`] fills in a `None`
/// halflife, and nothing else. The exact sibling of [`read_from_env`] and [`target_from_env`], and
/// it exists for the same one reason: `examples/martingale.rs` is committed and must run   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
/// **unchanged**, because its whole value is being the same instrument that produced the 1.2438.
///
/// **Absent by default and absent in every committed run.** Unset, this is
/// [`HalflifeRule::Season`], the rule the module has always had, so `DfConfig::default()` and every
/// figure measured under it stand bit for bit.
///
/// It is deliberately not a [`DfConfig`] field: `scripts/make_baseline_cache.py` parses the literal
/// default-impl body for that type, and a new field there marks `baseline_cache.json` stale, which
/// would destroy the control this experiment is measured against.
pub(crate) fn halflife_rule() -> HalflifeRule {
    match std::env::var("CASTFOLD_HALFLIFE") {
        Err(_) => HalflifeRule::Season,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "season" | "fixed" | "default" => HalflifeRule::Season,
            "local" | "locallevel" | "ll" | "estimated" => HalflifeRule::LocalLevel,
            "key" | "keyresidual" | "residual" | "kr" => HalflifeRule::KeyResidual,
            "keys" | "keyseasonal" | "key_s" | "krs" => HalflifeRule::KeyResidualSeasonal,
            other => {
                panic!("CASTFOLD_HALFLIFE: unknown rule {other:?} (season | local | key | keys)")
            }
        },
    }
}

/// The EMA halflife implied by a local-level state-space model of `history`, in samples.
///
/// This is [`level_alpha`]'s decomposition turned ninety degrees: the same one-way variance-
/// components method of moments, applied **along the time axis** instead of across the cells of one
/// level, and read out through the closed-form steady-state gain instead of through a posterior
/// weight. The full derivation is in this module's `HalflifeRule::LocalLevel` pre-registration; the
/// two lines that matter are
///
/// ```text
///   σ̂_ε² = −γ_S        σ̂_η² = (γ_0 + 2γ_S)/S        q̂ = σ̂_η²/σ̂_ε²
///   a = (√(q̂² + 4q̂) − q̂)/2                          halflife = −ln 2 / ln(1 − a)
/// ```
///
/// where `γ_0` and `γ_S` are the autocovariances of the seasonal difference `Δ_S y_t = y_t − y_{t−S}`
/// at lags 0 and `S`. **No free parameter appears**: `S` is the dataset's declared season, already
/// the modulus of the `phase` axis, and every other symbol is a moment of `history`.
///
/// Returns `None` — "this estimator knows nothing, keep the rule that was already shipping" — when
/// the moment conditions cannot be formed: fewer than two lag-`S` pairs of differences, or a
/// seasonal difference with no variance at all (a constant or exactly periodic series, where the
/// anchor's timescale is unidentified because there is nothing for it to track).
///
/// The two interior boundaries are reached **exactly, with no threshold**, exactly as `τ̂² ≤ 0` is
/// in [`level_alpha`]:
///  * `γ_S ≥ 0` ⇒ `σ̂_ε² ≤ 0`: no white component is identified, `q̂ = ∞`, `a = 1`, halflife `0`.
///    The anchor is the last observation. This is the martingale null.
///  * `γ_0 + 2γ_S ≤ 0` ⇒ `σ̂_η² ≤ 0`: no level motion is identified, `q̂ = 0`, `a → 0`. The
///    halflife is clamped at `history.len()`, because an EMA whose halflife exceeds its own history
///    is indistinguishable from one that never updates — a property of the table, not a constant.
///
/// The same clamp bounds the interior solution above, for the same reason and by the same number.
#[must_use]
pub(crate) fn local_level_halflife(history: &[f64], season: usize) -> Option<f64> {
    let n = history.len();
    let s = season.max(1);
    // `Δ_S y` has `n − S` terms and its lag-`S` autocovariance needs at least two products, so the
    // shortest identifiable history is `2S + 2` samples.
    if n < 2 * s + 2 {
        return None;
    }
    let d: Vec<f64> = (s..n).map(|t| history[t] - history[t - s]).collect();
    let m = d.len();
    let mf = m as f64;
    // Centred, so a drift in the level is removed rather than counted as level variance.
    let dbar = d.iter().sum::<f64>() / mf;
    // One divisor for both lags — the standard biased autocovariance, which keeps |γ_S| ≤ γ_0 and
    // so keeps every quantity below on the right side of its own boundary.
    let g0 = d.iter().map(|&x| (x - dbar) * (x - dbar)).sum::<f64>() / mf;
    let gs = (s..m)
        .map(|t| (d[t] - dbar) * (d[t - s] - dbar))
        .sum::<f64>()
        / mf;
    if !matches!(g0.partial_cmp(&0.0), Some(std::cmp::Ordering::Greater))
        || !g0.is_finite()
        || !gs.is_finite()
    {
        return None;
    }

    // An EMA cannot be smoothed over more history than exists.
    let hl_max = n as f64;
    let sigma_e2 = -gs;
    let sigma_h2 = (g0 + 2.0 * gs) / s as f64;
    if sigma_e2 <= 0.0 {
        return Some(0.0); // q̂ = ∞ — the anchor is the last observation.
    }
    if sigma_h2 <= 0.0 {
        return Some(hl_max); // q̂ = 0 — the level does not move.
    }
    let q = sigma_h2 / sigma_e2;
    let a = 0.5 * ((q * q + 4.0 * q).sqrt() - q);
    if !matches!(a.partial_cmp(&0.0), Some(std::cmp::Ordering::Greater)) || a >= 1.0 {
        return Some(if a >= 1.0 { 0.0 } else { hl_max });
    }
    let hl = -std::f64::consts::LN_2 / (1.0 - a).ln();
    if !hl.is_finite() || hl <= 0.0 {
        return Some(0.0);
    }
    Some(hl.min(hl_max))
}

/// The **trajectory** of the `h ↦ T(h)` map [`HalflifeRule::KeyResidual`] iterates: the halflife
/// estimated from the residual the key cannot explain, started at `h⁰ = season` and returned one
/// entry per turn (`iters` entries, oldest first).
///
/// The trajectory rather than the last value is the public object on purpose: whether the iterates
/// **settle or oscillate** is the finding that decides whether a fixed point exists at all, and it
/// is not readable from the endpoint. [`HalflifeRule::resolve_for`] takes `.last()` of exactly this
/// vector at `KEY_RESIDUAL_ITERS` turns; the probe prints the whole thing.
///
/// One turn, given a halflife `h`:
///  1. the anchor `EMA_h(y)` and its deviation `dev_t = y_t − anchor_t`, the two quantities `fit`
///     itself derives from `h`, computed identically;
///  2. the `global` cuts of that anchor, from the same `edges` the table is addressed by;
///  3. `ŝ_t`, the **leave-one-out** mean of `dev` over the key cell `(global bin, phase)`,
///     **centred on its own global bin's leave-one-out mean** — the key's estimate of the seasonal
///     component, conditioned on the LEVEL REGIME so that seasonal amplitude and timing *wander* is
///     carried by `ŝ` rather than dumped into `σ̂_η²`, and centred so that it cannot carry the level
///     regime itself and absorb the motion being measured;
///  4. `local_level_halflife(z, lag)` on `z = y − ŝ` — the same estimator, unmodified.
///
/// `lag` is the differencing lag of that last step and is the **whole difference** between the two
/// key-residual rules. `lag = 1` ([`HalflifeRule::KeyResidual`]) takes literally at face value that
/// `z` is a pure local level with no seasonal term left; it is **refuted**, because a seasonal
/// residue of amplitude `A` that `ŝ` failed to remove adds `+A²cos(2π/S)/2` to `γ_1`, driving
/// `σ̂_ε² = −γ_1` to its boundary and the halflife to 0 on every seasonal config. `lag = season`
/// ([`HalflifeRule::KeyResidualSeasonal`]) does not need `ŝ` to be exact: `Δ_S` annihilates
/// whatever FIXED seasonal `ŝ` left behind, exactly as it did in `local_level_halflife`'s own
/// derivation, while `ŝ` has already removed the seasonal WANDER that `Δ_S` alone could not touch
/// and that `11e2a4f` therefore mis-read as level motion. Each predecessor had one of those two
/// properties; this has both. At `season = 1` all of it coincides and the three rules agree by
/// construction.
///
/// Returns an empty vector when the moment conditions cannot be formed at all (a history shorter
/// than four samples), which [`HalflifeRule::resolve_for`] reads as "this estimator knows nothing,
/// keep the rule that was already shipping", exactly as `local_level_halflife`'s `None` is read.
/// A turn that cannot form them stops the trajectory there rather than inventing a continuation.
#[must_use]
pub fn key_residual_halflife(
    history: &[f64],
    season: usize,
    cfg: &DfConfig,
    lag: usize,
    iters: usize,
) -> Vec<f64> {
    let n = history.len();
    let s = season.max(1);
    let n_phase = resolve_n_phase(cfg, s);
    let mut out = Vec::with_capacity(iters);
    if n < 4 {
        return out;
    }
    // `h⁰ = season` — the incumbent rule, so the first turn is taken at exactly the control's
    // anchor and the map is started from the model that is actually shipping.
    let mut hl = s as f64;
    for _ in 0..iters {
        let a = 1.0 - 0.5f64.powf(1.0 / hl.max(f64::MIN_POSITIVE));
        let mut anchor = Vec::with_capacity(n);
        let mut m = history[0];
        for &x in history {
            m += a * (x - m);
            anchor.push(m);
        }
        let dev: Vec<f64> = history.iter().zip(&anchor).map(|(x, m)| x - m).collect();
        let g_edges = edges(&anchor, cfg.n_global, cfg.binning);
        let n_global = g_edges.len() + 1;

        let mut csum = vec![0.0f64; n_global * n_phase];
        let mut ccnt = vec![0u64; n_global * n_phase];
        let mut gsum = vec![0.0f64; n_global];
        let mut gcnt = vec![0u64; n_global];
        let mut cell = Vec::with_capacity(n);
        for (t, &d) in dev.iter().enumerate() {
            let p = phase_of(t, s, n_phase);
            let g = bin(anchor[t], &g_edges);
            let c = g * n_phase + p;
            csum[c] += d;
            ccnt[c] += 1;
            gsum[g] += d;
            gcnt[g] += 1;
            cell.push((c, g));
        }
        // `ŝ` is the cell mean **centred within its own global bin**, and the centring is the whole
        // difference between an estimator that works and one that returns halflife 0 everywhere.
        // The `global` axis is a bin of the ANCHOR, i.e. a level regime; an uncentred cell mean
        // therefore carries `E[μ − anchor | regime]`, a piecewise-constant function of the level,
        // and subtracting it removes the very level motion being measured — `z` becomes a smooth
        // walk, `γ_1(Δz) ≥ 0`, and every config reports the martingale boundary. Subtracting the
        // bin's own mean leaves only the variation ACROSS PHASES WITHIN a regime: seasonal shape,
        // conditioned on level, which is exactly the amplitude and timing wander `Δ_S` cannot
        // annihilate and nothing else. Both means are leave-one-out on the same row.
        let z: Vec<f64> = (0..n)
            .map(|t| {
                let (c, g) = cell[t];
                let sh = if ccnt[c] >= 2 && gcnt[g] >= 2 {
                    (csum[c] - dev[t]) / (ccnt[c] - 1) as f64
                        - (gsum[g] - dev[t]) / (gcnt[g] - 1) as f64
                } else {
                    0.0
                };
                history[t] - sh
            })
            .collect();
        match local_level_halflife(&z, lag.max(1)) {
            Some(next) => {
                hl = next;
                out.push(next);
            }
            None => break,
        }
    }
    out
}
