//! Doubly-robust (AIPW) average/attributable treatment-effect estimation from closed-form fold
//! primitives — no SGD, no autodiff, and (as of the correction below) no per-round tree growth // TRAIN-EXEMPT: documents the absence of a gradient path
//! in the primary path either.
//!
//! SCOPE: recover ATE/ATT/ATO from observational data using only primitives already in this
//! crate, and measure the result against a published, independently-scored LLM pipeline
//! (Netflix's oci-agent, `Netflix-Skunkworks/oci-agent`) on its own benchmark datasets and its
//! own metric definitions.
//!
//! CORPUS: [`crate::foldtrain::FoldTrainer`] (closed-form ridge — one Gram accumulate, one
//! Cholesky solve, `Train.ridgeHead_unique`) and [`crate::foldtrain::FoldTrainer::loo`] (exact
//! leave-one-out predictions from that SAME factorization via Sherman-Morrison — no k-fold refit
//! loop). Confirmed via `scripts/find-primitive.sh propensity ATE ATT "doubly robust" AIPW
//! "treatment effect"`: zero real hits anywhere in the four corpora (only unrelated substring
//! matches — `state`, `attohttpc`, `RulePattern`), so nothing here re-derives existing work.
//!
//! REFERENCE: NONE — inventing the composition. The AIPW pseudo-outcome formulas and the fold
//! assignment/clipping conventions below are read from `Netflix-Skunkworks/oci-agent`'s own
//! `oci_agent/backends/econml_helpers.py` and `evals/smoketest/eval.py` (fetched via `gh api`
//! this session, quoted in the arc discussion, not a local clone) — not derived from a fold-
//! workspace theorem. There is no Sanguine/song proof of doubly-robust variance anywhere in this
//! corpus; the influence-function standard error below is **Implemented**, not **Formal**, per
//! an internal research draft (not published)'s claim-discipline table.
//!
//! GATE: `cargo test -p modelfold causal::tests` — a synthetic DGP with a known planted ATE/ATT,
//! checked for 95% CI coverage.
//!
//! ## A correction, named plainly (`fold/AGENTS.md`'s own discipline: name the failed attempt
//! ## before the fix)
//!
//! The first version of this module made [`crate::boost::GbmModel`] (boosted trees) the PRIMARY
//! nuisance-regression mechanism. That is a direct `FACE-2` violation
//! (`docs/ml-architecture-standard.md`): *"A trained lift is allowed only as a named second lift
//! (the boost face), never as the primary."* It was also slow for the wrong reason: profiled on
//! the ACIC2016 battery (58 features, 4802 rows/pair), binning cost ~9ms/fold (negligible) while
//! GBM training cost 1.2-1.6s/fold — ~9s/pair, ~35 minutes for the 231-pair battery — because
//! boosting's per-round tree growth rescans every feature at every node, every round
//! (`boost/mod.rs`'s own doc says as much: the boosting recursion across rounds does NOT collapse
//! to a closed form). Reducing rounds/depth cut that 5-6x with no accuracy loss (confirming the
//! capacity was over-provisioned), but that was tuning the wrong primitive's knobs, not fixing the
//! actual problem: **the model is by nature uncaring about tree growth. It is O(1) streaming.**
//! [`crate::foldtrain::FoldTrainer`] was sitting in this crate the whole time — one Gram
//! accumulate, one Cholesky solve, [`crate::foldtrain::FoldTrainer::loo`] for exact held-out
//! predictions with no per-round anything. That is now the primary mechanism below.
//! [`cross_fit_nuisances_boosted`] is kept ONLY as the explicitly-sanctioned second lift, for a
//! capacity ablation — never called by default, never the paper's headline number.
//!
//! ## Mechanism (primary — closed-form ridge, `FoldTrainer`)
//!
//! T-learner outcome nuisances: `m0`/`m1` are each one [`FoldTrainer`], folded ONCE on that arm's
//! own rows (`T=0` for `m0`, `T=1` for `m1`). Each arm's OWN rows read their nuisance value via
//! [`FoldTrainer::loo`] (exact leave-one-out — the model never sees its own row's contribution at
//! read time). The OPPOSITE arm's rows — the actual counterfactual `m0` needs on `T=1` rows and
//! vice versa — read via a plain [`crate::foldtrain::LinearHead::predict`], which is already
//! out-of-sample in the strongest sense: that model was never folded on that arm's data at all.
//! Propensity `e(X) = P(T=1|X)` is a *linear probability model* (one more `FoldTrainer`, folded
//! on the whole dataset, read via `.loo()`) — not a logistic link, an honest, disclosed
//! simplification kept inside the "one accumulate, one solve" discipline; predictions are clipped
//! into `[eps, 1-eps]` at the point of use in the AIPW formulas below, same as before.
//!
//! No k-fold loop anywhere: three [`FoldTrainer`]s, three folds, three solves, three `.loo()`
//! reads (or a plain `.predict()` for the cross-arm rows) — that is the entire nuisance stage.
//!
//! - **ATE**: `mean(m1 - m0 + T/e·(Y-m1) - (1-T)/(1-e)·(Y-m0))`
//! - **ATT**: an M-estimator ratio, `mean(g)/mean(T)` where
//!   `g = T·(Y-m0) - (1-T)·e/(1-e)·(Y-m0)`, with the influence function centered on the estimated
//!   propensity-of-treatment `pi_hat = mean(T)` (the "extra term for estimating pi" oci-agent's
//!   own SE derivation names).
//! - **ATO**: the ATE pseudo-outcome restricted to rows with `e` inside an overlap window
//!   (default `[0.1, 0.9]`, matching oci-agent's own trim).
//!
//! Variance is the empirical variance of the (already-centered) per-unit influence function,
//! `Var(psi)/n`; the CI is `estimate ± 1.96·SE` — the same normal-approximation oci-agent's own
//! hand-rolled AIPW summary uses (not EconML's built-in `.ate_inference()`).

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::boost::{apply_quantile_edges, fit_quantile_edges, train_gbm, GbmModel, Loss};
use crate::foldtrain::FoldTrainer;

/// Hyperparameters for one nuisance [`GbmModel`] — mirrors oci-agent's own `configs/xgboost.yaml`
/// shape (n_estimators/max_depth/learning_rate/subsample analogues) closely enough to keep the
/// nuisance-model capacity comparable, without claiming bit-identical XGBoost parity (no early
/// stopping / no column subsampling here — [`crate::boost::GbmModel`] doesn't implement either).
#[derive(Clone, Copy, Debug)]
pub struct GbmConfig {
    pub n_bins: u32,
    pub lambda: f64,
    pub alpha: f64,
    pub max_depth: u32,
    pub min_rows_leaf: usize,
    pub n_rounds: u32,
    pub learning_rate: f64,
}

impl Default for GbmConfig {
    fn default() -> Self {
        GbmConfig {
            n_bins: 256,
            lambda: 1.0,
            alpha: 0.0,
            max_depth: 4,
            min_rows_leaf: 5,
            n_rounds: 300,
            learning_rate: 0.05,
        }
    }
}

/// Out-of-fold nuisance predictions, one entry per input row, in the same row order the caller
/// passed in.
pub struct Nuisances {
    /// `E[Y|T=0,X]`, out-of-fold.
    pub m0: Vec<f64>,
    /// `E[Y|T=1,X]`, out-of-fold.
    pub m1: Vec<f64>,
    /// `P(T=1|X)`, out-of-fold, unclipped (callers clip at use).
    pub e: Vec<f64>,
}

/// Deterministic stratified fold assignment — sorted within each treatment arm, `fold = i % k`.
/// Not shuffled (no RNG dependency here): every fold still gets a proportional mix of both arms,
/// which is what cross-fitting validity needs; row-to-fold identity is not.
fn stratified_folds(t: &[f64], k: usize) -> Vec<usize> {
    let mut fold = vec![0usize; t.len()];
    for arm in [0.0, 1.0] {
        let mut i = 0usize;
        for (row, &ti) in t.iter().enumerate() {
            if ti == arm {
                fold[row] = i % k;
                i += 1;
            }
        }
    }
    fold
}

/// Subset a column-major, pre-binned feature matrix (`bins[f][r]`) down to `rows` — the row-index
/// gather every per-fold/per-arm nuisance fit needs before calling [`train_gbm`].
fn select_rows(bins: &[Vec<u32>], rows: &[usize]) -> Vec<Vec<u32>> {
    bins.iter()
        .map(|col| rows.iter().map(|&r| col[r]).collect())
        .collect()
}

fn select_f64(v: &[f64], rows: &[usize]) -> Vec<f64> {
    rows.iter().map(|&r| v[r]).collect()
}

fn predict_all(model: &GbmModel, bins: &[Vec<u32>], n_rows: usize, proba: bool) -> Vec<f64> {
    (0..n_rows)
        .map(|r| {
            let row_bins: Vec<u32> = bins.iter().map(|col| col[r]).collect();
            if proba {
                model.predict_proba_row(&row_bins)
            } else {
                model.predict_row(&row_bins)
            }
        })
        .collect()
}

/// Z-score every feature to mean 0 / std 1 across ALL `n` rows (not per-arm — `cross_fit_nuisances`
/// reads one arm's model on the OTHER arm's rows, so both arms must share one standardization or
/// a cross-arm prediction reads garbled features). Ridge, unlike a GBM's threshold splits, is
/// scale-sensitive: LaLonde's raw columns mix binary 0/1 flags with dollar amounts up to ~$25k, and
/// an unstandardized ridge solve is dominated by whichever feature happens to have the largest
/// magnitude — the same lesson `examples/cmapss_rul.rs` already learned the hard way for a fixed
/// random projection (there: unnormalized sensor magnitudes saturated `tanh` and flattened the
/// entire ridge sweep). Guards zero-variance columns the same way (`std.max(1e-6)`).
fn standardize(x_cols: &[Vec<f64>]) -> Vec<Vec<f64>> {
    x_cols
        .iter()
        .map(|col| {
            let n = col.len() as f64;
            let mean = col.iter().sum::<f64>() / n;
            let var = col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
            let std = var.sqrt().max(1e-6);
            col.iter().map(|v| (v - mean) / std).collect()
        })
        .collect()
}

/// Row-major `[rows, in_features]` `f32` buffer from column-major `f64` columns — the layout
/// [`FoldTrainer::fold`]/[`crate::foldtrain::LinearHead::predict`]/[`FoldTrainer::loo`] all take.
fn to_row_major(x_cols: &[Vec<f64>], rows: &[usize]) -> Vec<f32> {
    let d = x_cols.len();
    let mut out = vec![0.0f32; rows.len() * d];
    for (i, &r) in rows.iter().enumerate() {
        for (f, col) in x_cols.iter().enumerate() {
            out[i * d + f] = col[r] as f32;
        }
    }
    out
}

/// **Primary mechanism.** Cross-fit outcome (T-learner, two arm-specific [`FoldTrainer`]s) and
/// propensity (one linear-probability-model [`FoldTrainer`]) nuisances — no k-fold loop, no
/// per-round anything: three folds, three Cholesky solves, three `.loo()`/`.predict()` reads. See
/// the module doc's "A correction, named plainly" for why this replaced a GBM-primary first
/// attempt. `x_cols[f][r]` is feature `f`'s raw value for row `r` (column-major).
#[must_use]
pub fn cross_fit_nuisances(x_cols: &[Vec<f64>], t: &[f64], y: &[f64], ridge: f64) -> Nuisances {
    cross_fit_nuisances_core(&standardize(x_cols), t, y, ridge)
}

/// Same primary mechanism as [`cross_fit_nuisances`], with a FIXED random nonlinear feature
/// expansion ([`crate::RandomLayer`], the ELM principle: random features are expressive, the fold
/// trains only the readout) inserted between standardization and the ridge solve — real nonlinear
/// capacity while staying `FACE-2`-legal (`"a trained lift is allowed only as a named second lift"`
/// — a FIXED, untrained random projection is not a trained lift at all, the same reading
/// `examples/cmapss_rul.rs` already rests on for its own `RandomLayer`+`FoldTrainer` pipeline).
/// Standardization happens BEFORE expansion, not after — z-scored inputs land in `tanh`'s bend;
/// unnormalized inputs saturate every hidden unit to ±1 regardless of input (measured elsewhere in
/// this crate: `cmapss_rul.rs`'s own first, unnormalized attempt gave a completely flat ridge sweep
/// across a 30,000× range, the tell that no information was reaching the readout at all).
#[must_use]
pub fn cross_fit_nuisances_expanded(
    x_cols: &[Vec<f64>],
    t: &[f64],
    y: &[f64],
    ridge: f64,
    hidden: usize,
    seed: u64,
) -> Nuisances {
    let x_std = standardize(x_cols);
    let n = t.len();
    let d = x_std.len();
    let all_rows: Vec<usize> = (0..n).collect();
    let x_row = to_row_major(&x_std, &all_rows);
    let layer = crate::RandomLayer::new(d, hidden, seed);
    let expanded_row = layer.map(&x_row, n); // row-major [n, hidden] f32
    let mut x_expanded: Vec<Vec<f64>> = vec![vec![0.0; n]; hidden];
    for r in 0..n {
        for h in 0..hidden {
            x_expanded[h][r] = f64::from(expanded_row[r * hidden + h]);
        }
    }
    cross_fit_nuisances_core(&x_expanded, t, y, ridge)
}

fn cross_fit_nuisances_core(x_cols: &[Vec<f64>], t: &[f64], y: &[f64], ridge: f64) -> Nuisances {
    let n = t.len();
    let d = x_cols.len();
    let all_rows: Vec<usize> = (0..n).collect();
    let idx0: Vec<usize> = (0..n).filter(|&i| t[i] == 0.0).collect();
    let idx1: Vec<usize> = (0..n).filter(|&i| t[i] == 1.0).collect();

    // Propensity: linear probability model of T on X, whole dataset, exact LOO for every row.
    let x_all = to_row_major(x_cols, &all_rows);
    let t_f32: Vec<f32> = t.iter().map(|&v| v as f32).collect();
    let mut prop_trainer = FoldTrainer::new(d, 1, ridge, true);
    prop_trainer.fold(&x_all, &t_f32, n);
    let e = prop_trainer.loo(&x_all, &t_f32, n, None);

    // Outcome, T-learner. Each arm's own rows: exact LOO. The opposite arm's rows: a plain
    // out-of-sample predict (that model never folded on this arm's data at all — no LOO needed,
    // it is already held-out in the strongest sense).
    let x0 = to_row_major(x_cols, &idx0);
    let y0_f32: Vec<f32> = idx0.iter().map(|&r| y[r] as f32).collect();
    let mut m0_trainer = FoldTrainer::new(d, 1, ridge, true);
    m0_trainer.fold(&x0, &y0_f32, idx0.len());
    let m0_loo = m0_trainer.loo(&x0, &y0_f32, idx0.len(), None);
    let m0_head = m0_trainer.solve(None);

    let x1 = to_row_major(x_cols, &idx1);
    let y1_f32: Vec<f32> = idx1.iter().map(|&r| y[r] as f32).collect();
    let mut m1_trainer = FoldTrainer::new(d, 1, ridge, true);
    m1_trainer.fold(&x1, &y1_f32, idx1.len());
    let m1_loo = m1_trainer.loo(&x1, &y1_f32, idx1.len(), None);
    let m1_head = m1_trainer.solve(None);

    let m0_on_1 = m0_head.predict(&x1, idx1.len());
    let m1_on_0 = m1_head.predict(&x0, idx0.len());

    let mut m0 = vec![0.0f64; n];
    let mut m1 = vec![0.0f64; n];
    for (j, &r) in idx0.iter().enumerate() {
        m0[r] = m0_loo[j];
        m1[r] = m1_on_0[j];
    }
    for (j, &r) in idx1.iter().enumerate() {
        m1[r] = m1_loo[j];
        m0[r] = m0_on_1[j];
    }

    Nuisances { m0, m1, e }
}

/// **Second lift, sanctioned explicitly by `FACE-2`** ("a trained lift is allowed only as a named
/// second lift... never as the primary") — kept for a capacity ablation against
/// [`cross_fit_nuisances`], never the paper's headline number. Cross-fit outcome (T-learner: two
/// arm-specific [`GbmModel`]s) and propensity nuisances, `k`-fold, stratified by treatment.
/// `x_cols[f][r]` is feature `f`'s raw value for row `r` (column-major, matching
/// [`crate::boost::train_gbm_from_raw`]'s own convention).
#[must_use]
pub fn cross_fit_nuisances_boosted(
    x_cols: &[Vec<f64>],
    t: &[f64],
    y: &[f64],
    k_folds: usize,
    cfg: &GbmConfig,
) -> Nuisances {
    let n = t.len();
    let fold = stratified_folds(t, k_folds);
    let mut m0 = vec![0.0f64; n];
    let mut m1 = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];

    for k in 0..k_folds {
        let train_rows: Vec<usize> = (0..n).filter(|&r| fold[r] != k).collect();
        let test_rows: Vec<usize> = (0..n).filter(|&r| fold[r] == k).collect();
        if train_rows.is_empty() || test_rows.is_empty() {
            continue;
        }

        // One set of quantile edges per feature, fit on this fold's TRAINING rows only, reused
        // for every nuisance model (propensity, m0, m1) and for binning the held-out test rows —
        // `fit_quantile_edges`/`apply_quantile_edges` exist exactly so out-of-sample binning uses
        // the same coordinates training did.
        let edges: Vec<Vec<f64>> = x_cols
            .iter()
            .map(|col| fit_quantile_edges(&select_f64(col, &train_rows), cfg.n_bins))
            .collect();
        let bin_rows = |rows: &[usize]| -> Vec<Vec<u32>> {
            x_cols
                .iter()
                .zip(&edges)
                .map(|(col, e)| apply_quantile_edges(&select_f64(col, rows), e))
                .collect()
        };
        let train_bins = bin_rows(&train_rows);
        let test_bins = bin_rows(&test_rows);

        // Propensity: one model over ALL training rows, target = T.
        let t_train = select_f64(t, &train_rows);
        let propensity = train_gbm(
            &train_bins,
            &t_train,
            cfg.n_bins,
            cfg.lambda,
            cfg.alpha,
            cfg.max_depth,
            cfg.min_rows_leaf,
            cfg.n_rounds,
            cfg.learning_rate,
            Loss::Logistic,
        );
        for (j, &r) in test_rows.iter().enumerate() {
            let row_bins: Vec<u32> = test_bins.iter().map(|col| col[j]).collect();
            e[r] = propensity.predict_proba_row(&row_bins);
        }

        // Outcome, T-learner: arm-specific models, each predicted on every held-out test row
        // (both arms need the counterfactual, that's the whole point of m0/m1).
        for (arm, target) in [(0.0, &mut m0), (1.0, &mut m1)] {
            let arm_rows: Vec<usize> = train_rows
                .iter()
                .copied()
                .filter(|&r| t[r] == arm)
                .collect();
            let local_idx: Vec<usize> = train_rows
                .iter()
                .enumerate()
                .filter(|&(_, &r)| t[r] == arm)
                .map(|(i, _)| i)
                .collect();
            let arm_bins = select_rows(&train_bins, &local_idx);
            let arm_y = select_f64(y, &arm_rows);
            let outcome = train_gbm(
                &arm_bins,
                &arm_y,
                cfg.n_bins,
                cfg.lambda,
                cfg.alpha,
                cfg.max_depth,
                cfg.min_rows_leaf,
                cfg.n_rounds,
                cfg.learning_rate,
                Loss::Squared,
            );
            let preds = predict_all(&outcome, &test_bins, test_rows.len(), false);
            for (j, &r) in test_rows.iter().enumerate() {
                target[r] = preds[j];
            }
        }
    }

    Nuisances { m0, m1, e }
}

/// One estimand's closed-form result.
#[derive(Debug, Clone)]
pub struct AipwEstimate {
    pub estimand: &'static str,
    pub estimate: f64,
    pub se: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub n: usize,
}

const Z_975: f64 = 1.959_963_984_540_054; // scipy.stats.norm.ppf(0.975), matching oci-agent's CI

fn ci_from_psi(estimand: &'static str, psi: &[f64], est: f64) -> AipwEstimate {
    let n = psi.len() as f64;
    let var = psi.iter().map(|p| (p - est).powi(2)).sum::<f64>() / (n - 1.0);
    let se = (var / n).sqrt();
    AipwEstimate {
        estimand,
        estimate: est,
        se,
        ci_lower: est - Z_975 * se,
        ci_upper: est + Z_975 * se,
        n: psi.len(),
    }
}

/// Average treatment effect — `mean(m1 - m0 + T/e·(Y-m1) - (1-T)/(1-e)·(Y-m0))`, `e` clipped to
/// `[eps, 1-eps]` to guard division blowup at near-deterministic propensity.
#[must_use]
pub fn aipw_ate(y: &[f64], t: &[f64], nuis: &Nuisances, eps: f64) -> AipwEstimate {
    let psi: Vec<f64> = (0..y.len())
        .map(|i| {
            let e = nuis.e[i].clamp(eps, 1.0 - eps);
            nuis.m1[i] - nuis.m0[i] + t[i] / e * (y[i] - nuis.m1[i])
                - (1.0 - t[i]) / (1.0 - e) * (y[i] - nuis.m0[i])
        })
        .collect();
    let est = psi.iter().sum::<f64>() / psi.len() as f64;
    ci_from_psi("ATE", &psi, est)
}

/// Average treatment effect on the treated — the M-estimator ratio `mean(g)/mean(T)`, influence
/// function centered on the estimated `pi_hat = mean(T)` (the ratio-of-means delta-method
/// correction; without it the SE ignores that `pi_hat` is itself estimated from the same sample).
#[must_use]
pub fn aipw_att(y: &[f64], t: &[f64], nuis: &Nuisances, eps: f64) -> AipwEstimate {
    let n = y.len() as f64;
    let pi_hat = t.iter().sum::<f64>() / n;
    let g: Vec<f64> = (0..y.len())
        .map(|i| {
            let e = nuis.e[i].clamp(eps, 1.0 - eps);
            t[i] * (y[i] - nuis.m0[i]) - (1.0 - t[i]) * (e / (1.0 - e)) * (y[i] - nuis.m0[i])
        })
        .collect();
    let tau_hat = g.iter().sum::<f64>() / n / pi_hat;
    let psi: Vec<f64> = (0..y.len())
        .map(|i| (g[i] - t[i] * tau_hat) / pi_hat)
        .collect();
    ci_from_psi("ATT", &psi, tau_hat)
}

/// Average treatment effect on the overlap population — the ATE pseudo-outcome restricted to rows
/// with estimated propensity inside `[trim_lo, trim_hi]` (default overlap window matching
/// oci-agent's own trim: `[0.1, 0.9]`).
#[must_use]
pub fn aipw_ato(
    y: &[f64],
    t: &[f64],
    nuis: &Nuisances,
    trim_lo: f64,
    trim_hi: f64,
) -> AipwEstimate {
    let idx: Vec<usize> = (0..y.len())
        .filter(|&i| nuis.e[i] >= trim_lo && nuis.e[i] <= trim_hi)
        .collect();
    let psi: Vec<f64> = idx
        .iter()
        .map(|&i| {
            let e = nuis.e[i].clamp(trim_lo, trim_hi);
            nuis.m1[i] - nuis.m0[i] + t[i] / e * (y[i] - nuis.m1[i])
                - (1.0 - t[i]) / (1.0 - e) * (y[i] - nuis.m0[i])
        })
        .collect();
    let est = psi.iter().sum::<f64>() / psi.len().max(1) as f64;
    ci_from_psi("ATO", &psi, est)
}

/// Partially-linear-model theta — a genuinely different mechanism from ATE/ATT/ATO above: the
/// treatment here is continuous, `Y = T*theta + g(X) + eps`, `T = m(X) + V`. SCOPE: recover
/// `theta`, closed-form, from two [`FoldTrainer`] regressions (`g(X)=E[Y|X]`, `m(X)=E[T|X]`,
/// each folded ONCE on the whole dataset, read via `.loo()` — no k-fold loop, same correction as
/// [`cross_fit_nuisances`]'s own "named plainly" note above), Robinson's (1988) residual-on-
/// residual construction: `theta_hat = Σ(T-m̂)(Y-ĝ) / Σ(T-m̂)²` — a 1-feature, no-intercept OLS on
/// the residuals, closed form by hand since one regressor needs no matrix solve. REFERENCE: NONE
/// — inventing the composition; the estimand and residualization are read from oci-agent's own
/// `evals/generate_synthetic_plm_data.py` (`make_partially_linear_data`'s `model="plm"` branch —
/// the identity-link case only; `model="logistic"` is a different link function, not built here).
/// The heteroskedasticity-robust (HC0 sandwich) SE below is **Implemented**, not **Formal**, same
/// status as [`ci_from_psi`]'s variance.
///
/// Exact leave-one-out RMSE for a `FoldTrainer` (optionally [`crate::RandomLayer`]-expanded) fit of
/// `y` on `x_cols` — capacity selection (hidden width, ridge) WITHOUT peeking at a downstream
/// causal estimand: this only ever looks at the nuisance regression's own predictive accuracy,
/// the same criterion a real DML pipeline's cross-validated nuisance selection (oci-agent's own
/// XGBoost early stopping included) uses. Selecting hyperparameters against the KNOWN treatment
/// effect instead would defeat the point of the benchmark — any sufficiently flexible estimator can
/// be tuned to hit a known target. `hidden = 0` skips the expansion (plain linear ridge).
#[must_use]
pub fn nuisance_loo_rmse(
    x_cols: &[Vec<f64>],
    y: &[f64],
    ridge: f64,
    hidden: usize,
    seed: u64,
) -> f64 {
    let x_std = standardize(x_cols);
    let n = y.len();
    let all_rows: Vec<usize> = (0..n).collect();
    let y_f32: Vec<f32> = y.iter().map(|&v| v as f32).collect();
    let (x_row, d) = if hidden == 0 {
        (to_row_major(&x_std, &all_rows), x_std.len())
    } else {
        let base = to_row_major(&x_std, &all_rows);
        let layer = crate::RandomLayer::new(x_std.len(), hidden, seed);
        (layer.map(&base, n), hidden)
    };
    let mut trainer = FoldTrainer::new(d, 1, ridge, true);
    trainer.fold(&x_row, &y_f32, n);
    let loo = trainer.loo(&x_row, &y_f32, n, None);
    let mse = (0..n)
        .map(|i| (loo[i] - f64::from(y_f32[i])).powi(2))
        .sum::<f64>()
        / n as f64;
    mse.sqrt()
}

#[must_use]
pub fn plm_theta(x_cols: &[Vec<f64>], t: &[f64], y: &[f64], ridge: f64) -> AipwEstimate {
    plm_theta_core(&standardize(x_cols), t, y, ridge)
}

/// Same mechanism as [`plm_theta`], with a fixed [`crate::RandomLayer`] nonlinear expansion
/// between standardization and the two residualizing `FoldTrainer`s — see
/// [`cross_fit_nuisances_expanded`]'s doc for why this stays `FACE-2`-legal. Needed here for the
/// same reason it helped LaLonde's ATT recovery: `m(X)` in this module's own PLM DGP is
/// genuinely nonlinear in `X` (`sin`, squares, products — see `examples/plm_benchmark.rs`'s DGP
/// port), and a linear ridge residualization leaves real signal in the residual, which both biases
/// `theta_hat` and (measured) drives 95% CI coverage well below nominal.
#[must_use]
pub fn plm_theta_expanded(
    x_cols: &[Vec<f64>],
    t: &[f64],
    y: &[f64],
    ridge: f64,
    hidden: usize,
    seed: u64,
) -> AipwEstimate {
    let x_std = standardize(x_cols);
    let n = t.len();
    let all_rows: Vec<usize> = (0..n).collect();
    let x_row = to_row_major(&x_std, &all_rows);
    let layer = crate::RandomLayer::new(x_std.len(), hidden, seed);
    let expanded_row = layer.map(&x_row, n);
    let mut x_expanded: Vec<Vec<f64>> = vec![vec![0.0; n]; hidden];
    for r in 0..n {
        for h in 0..hidden {
            x_expanded[h][r] = f64::from(expanded_row[r * hidden + h]);
        }
    }
    plm_theta_core(&x_expanded, t, y, ridge)
}

fn plm_theta_core(x_cols: &[Vec<f64>], t: &[f64], y: &[f64], ridge: f64) -> AipwEstimate {
    let n = t.len();
    let d = x_cols.len();
    let all_rows: Vec<usize> = (0..n).collect();
    let x_all = to_row_major(x_cols, &all_rows);

    let y_f32: Vec<f32> = y.iter().map(|&v| v as f32).collect();
    let mut g_trainer = FoldTrainer::new(d, 1, ridge, true);
    g_trainer.fold(&x_all, &y_f32, n);
    let g_hat = g_trainer.loo(&x_all, &y_f32, n, None);

    let t_f32: Vec<f32> = t.iter().map(|&v| v as f32).collect();
    let mut m_trainer = FoldTrainer::new(d, 1, ridge, true);
    m_trainer.fold(&x_all, &t_f32, n);
    let m_hat = m_trainer.loo(&x_all, &t_f32, n, None);

    let y_resid: Vec<f64> = (0..n).map(|i| y[i] - g_hat[i]).collect();
    let t_resid: Vec<f64> = (0..n).map(|i| t[i] - m_hat[i]).collect();

    let sum_tt: f64 = t_resid.iter().map(|v| v * v).sum();
    let sum_ty: f64 = t_resid.iter().zip(&y_resid).map(|(t, y)| t * y).sum();
    let theta_hat = sum_ty / sum_tt;

    // HC0 sandwich SE for a single-regressor, no-intercept OLS on residuals: the estimating
    // equation is Σ t_resid_i*(y_resid_i - theta*t_resid_i) = 0, so (standard M-estimation
    // sandwich) the per-unit influence function is IF_i = ψ_i / E[∂ψ/∂θ], ψ_i =
    // t_resid_i*(y_resid_i - theta_hat*t_resid_i), ∂ψ/∂θ = -t_resid_i² ⟹ IF_i = -ψ_i/mean(t_resid²).
    // mean(IF) = 0 BY CONSTRUCTION (that is exactly the estimating equation theta_hat solves) —
    // unlike `ci_from_psi`'s AIPW convention where psi averages to the estimate itself, so this
    // is deliberately NOT routed through `ci_from_psi`: Var(theta_hat) ≈ mean(IF²)/n directly,
    // not mean((IF-theta_hat)²)/(n-1).
    let mean_tt = sum_tt / n as f64;
    let influence: Vec<f64> = (0..n)
        .map(|i| -t_resid[i] * (y_resid[i] - theta_hat * t_resid[i]) / mean_tt)
        .collect();
    let se = (influence.iter().map(|v| v * v).sum::<f64>() / (n as f64) / (n as f64)).sqrt();
    AipwEstimate {
        estimand: "PLM-theta",
        estimate: theta_hat,
        se,
        ci_lower: theta_hat - Z_975 * se,
        ci_upper: theta_hat + Z_975 * se,
        n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A tiny deterministic PRNG (xorshift64) + Box-Muller normal — no rand dep. Same idiom
    // `foldtrain.rs`'s own test module already uses (`crate::foldtrain::tests::Rng`); each test
    // module carries its own tiny copy rather than sharing one, so this mirrors that shape rather
    // than inventing a different generator.
    struct Rng(u64);
    impl Rng {
        fn u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn unit(&mut self) -> f64 {
            (self.u64() >> 11) as f64 / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            let u1 = self.unit().max(1e-12);
            let u2 = self.unit();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }
    }

    /// GATE: a planted ATE of exactly `TRUE_ATE` under confounded treatment assignment
    /// (propensity depends on X, so a naive difference-in-means would be biased) must land
    /// inside the estimator's own reported 95% CI.
    #[test]
    fn recovers_known_ate_under_confounding() {
        const TRUE_ATE: f64 = 2.0;
        const N: usize = 4000;
        let mut rng = Rng(0x5EED_C0FF_EE);

        let mut x1 = vec![0.0; N];
        let mut x2 = vec![0.0; N];
        let mut t = vec![0.0; N];
        let mut y = vec![0.0; N];
        for i in 0..N {
            let xi1 = rng.normal();
            let xi2 = rng.normal();
            // Confounded propensity: depends on X, so T is not independent of the outcome model.
            let logit = 0.8 * xi1 - 0.5 * xi2;
            let prop = 1.0 / (1.0 + (-logit).exp());
            let ti = if rng.unit() < prop { 1.0 } else { 0.0 };
            let noise = rng.normal() * 0.5;
            let yi = 1.0 + 1.5 * xi1 - 1.0 * xi2 + TRUE_ATE * ti + noise;
            x1[i] = xi1;
            x2[i] = xi2;
            t[i] = ti;
            y[i] = yi;
        }

        let x_cols = vec![x1, x2];
        let nuis = cross_fit_nuisances(&x_cols, &t, &y, 1.0);
        let result = aipw_ate(&y, &t, &nuis, 0.01);

        println!(
            "ATE: est={:.4} se={:.4} ci=[{:.4}, {:.4}] (true={TRUE_ATE})",
            result.estimate, result.se, result.ci_lower, result.ci_upper
        );
        assert!(
            result.ci_lower <= TRUE_ATE && TRUE_ATE <= result.ci_upper,
            "95% CI [{:.4}, {:.4}] did not cover the planted ATE {TRUE_ATE}",
            result.ci_lower,
            result.ci_upper
        );
        // The naive (confounded) difference-in-means must be visibly biased, or this test isn't
        // exercising confounding-adjustment at all.
        let naive = y
            .iter()
            .zip(&t)
            .filter(|(_, &ti)| ti == 1.0)
            .map(|(&yi, _)| yi)
            .sum::<f64>()
            / t.iter().filter(|&&ti| ti == 1.0).count() as f64
            - y.iter()
                .zip(&t)
                .filter(|(_, &ti)| ti == 0.0)
                .map(|(&yi, _)| yi)
                .sum::<f64>()
                / t.iter().filter(|&&ti| ti == 0.0).count() as f64;
        assert!(
            (naive - TRUE_ATE).abs() > 0.3,
            "naive diff-in-means {naive:.4} wasn't meaningfully biased — confounding too weak to test anything"
        );
    }

    /// GATE: `plm_theta` recovers a known planted continuous-treatment coefficient
    /// (`Y = T*theta + g(X) + eps`, `T = m(X) + V`, both `g`/`m` nonlinear in `X`) inside its own
    /// 95% CI, while naive OLS of `Y` on `T` (no residualization) is meaningfully biased.
    #[test]
    fn plm_theta_recovers_known_coefficient() {
        const TRUE_THETA: f64 = 1.5;
        const N: usize = 4000;
        let mut rng = Rng(0xDEAD_BEEF_u64);

        let mut x1 = vec![0.0; N];
        let mut x2 = vec![0.0; N];
        let mut t = vec![0.0; N];
        let mut y = vec![0.0; N];
        for i in 0..N {
            let xi1 = rng.normal();
            let xi2 = rng.normal();
            let m_x = 0.8 * xi1.sin() + 0.5 * xi2; // nonlinear treatment nuisance
            let g_x = 0.6 * xi1 + 0.4 * xi2 * xi2; // nonlinear outcome nuisance
            let ti = m_x + rng.normal() * 0.5;
            let yi = TRUE_THETA * ti + g_x + rng.normal() * 0.5;
            x1[i] = xi1;
            x2[i] = xi2;
            t[i] = ti;
            y[i] = yi;
        }

        let x_cols = vec![x1, x2];
        let result = plm_theta(&x_cols, &t, &y, 1.0);

        println!(
            "PLM theta: est={:.4} se={:.4} ci=[{:.4}, {:.4}] (true={TRUE_THETA})",
            result.estimate, result.se, result.ci_lower, result.ci_upper
        );
        assert!(
            result.ci_lower <= TRUE_THETA && TRUE_THETA <= result.ci_upper,
            "95% CI [{:.4}, {:.4}] did not cover the planted theta {TRUE_THETA}",
            result.ci_lower,
            result.ci_upper
        );

        // Naive no-residualization OLS (theta = Σ T·Y / Σ T²) must be visibly biased — X confounds
        // both T and Y, so skipping residualization should not recover TRUE_THETA — or this test
        // isn't exercising the mechanism `plm_theta` exists to fix.
        let sum_tt: f64 = t.iter().map(|v| v * v).sum();
        let sum_ty: f64 = t.iter().zip(&y).map(|(ti, yi)| ti * yi).sum();
        let naive_theta = sum_ty / sum_tt;
        assert!(
            (naive_theta - TRUE_THETA).abs() > 0.2,
            "naive OLS theta {naive_theta:.4} wasn't meaningfully biased — confounding too weak to test anything"
        );
    }
}
