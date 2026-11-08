//! LaLonde (1986) / Dehejia-Wahba ATT recovery — closed-form doubly-robust estimation via
//! [`modelfold::causal`], against Netflix's oci-agent (`Netflix-Skunkworks/oci-agent`,
//! EconML DRLearner/AIPW inside an LLM actor-critic loop).
//!
//! ## The target
//!
//! The NSW job-training experiment measured a treatment effect on 1978 earnings of **$1,794**
//! (difference in means, randomized). Swapping the experimental controls for a non-experimental
//! comparison group (PSID or CPS) gives an observational dataset where treated and comparison
//! units barely overlap, so a naive estimator is badly biased — oci-agent's own README states the
//! naive numbers: **-$15,205** (PSID) and **-$8,498** (CPS), against the hidden **$1,794**
//! benchmark. oci-agent's own scaffolded (actor-critic + DRLearner) headline on this task across
//! 10 studies (not LaLonde-specific, but the closest published apples-to-apples): mean |error|
//! **$0.054** and RMSE **$0.064** in disguised units — this example reports the fold estimator's
//! error in real dollars on the un-disguised task directly, since there's no LLM here to hide the
//! answer from.
//!
//! ## Mechanism
//!
//! [`modelfold::causal::cross_fit_nuisances`] (T-learner `FoldTrainer` outcome + a linear
//! probability model for propensity, each folded ONCE with exact leave-one-out reads — no k-fold
//! loop, no per-round tree growth) feeding [`modelfold::causal::aipw_att`] — the same AIPW
//! pseudo-outcome formula oci-agent's own `econml_helpers.py` computes, reimplemented from scratch
//! (see `src/causal.rs`'s module doc for the CORPUS/REFERENCE arc, including a named correction:
//! an earlier version of this pipeline used boosted trees as the primary nuisance model, which
//! `FACE-2` forbids). No SGD anywhere in this pipeline.
//!
//! Two arms, both using the NSW-DW treated units (185 rows, `treat==1`) against a different
//! comparison group:
//! - **PSID**: `data/lalonde/psid_controls.csv` (2,490 controls) — the harder overlap problem.
//! - **CPS**: `data/lalonde/cps_controls.csv` (15,992 controls).
//!
//! Covariates: age, education, black, hispanic, married, nodegree, re74, re75 (8 features, the
//! standard LaLonde/Dehejia-Wahba covariate set). Outcome: re78 (1978 real earnings).

use modelfold::causal::{
    aipw_att, cross_fit_nuisances, cross_fit_nuisances_boosted, cross_fit_nuisances_expanded,
    nuisance_loo_rmse, GbmConfig,
};

const N_FEATURES: usize = 8;
const TRUE_ATT: f64 = 1794.0;

struct Row {
    treat: f64,
    x: [f64; N_FEATURES],
    y: f64,
}

fn parse_csv(path: &str) -> Vec<Row> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut lines = text.lines();
    let header = lines.next().expect("header row");
    let cols: Vec<&str> = header.split(',').collect();
    let idx = |name: &str| {
        cols.iter()
            .position(|&c| c == name)
            .unwrap_or_else(|| panic!("missing column {name} in {path}"))
    };
    let (i_treat, i_age, i_edu, i_black, i_hisp, i_married, i_nodeg, i_re74, i_re75, i_re78) = (
        idx("treat"),
        idx("age"),
        idx("education"),
        idx("black"),
        idx("hispanic"),
        idx("married"),
        idx("nodegree"),
        idx("re74"),
        idx("re75"),
        idx("re78"),
    );
    lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let p = |i: usize| {
                f[i].trim()
                    .parse::<f64>()
                    .unwrap_or_else(|_| panic!("bad float {:?} in {path}", f[i]))
            };
            Row {
                treat: p(i_treat),
                x: [
                    p(i_age),
                    p(i_edu),
                    p(i_black),
                    p(i_hisp),
                    p(i_married),
                    p(i_nodeg),
                    p(i_re74),
                    p(i_re75),
                ],
                y: p(i_re78),
            }
        })
        .collect()
}

fn run_arm(name: &str, treated: &[Row], controls: &[Row]) {
    let n = treated.len() + controls.len();
    let mut x_cols: Vec<Vec<f64>> = (0..N_FEATURES).map(|_| Vec::with_capacity(n)).collect();
    let mut t = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for row in treated.iter().chain(controls.iter()) {
        for f in 0..N_FEATURES {
            x_cols[f].push(row.x[f]);
        }
        t.push(row.treat);
        y.push(row.y);
    }

    let n_treated = t.iter().filter(|&&ti| ti == 1.0).count();
    let n_control = t.len() - n_treated;
    let naive = y
        .iter()
        .zip(&t)
        .filter(|(_, &ti)| ti == 1.0)
        .map(|(&yi, _)| yi)
        .sum::<f64>()
        / n_treated as f64
        - y.iter()
            .zip(&t)
            .filter(|(_, &ti)| ti == 0.0)
            .map(|(&yi, _)| yi)
            .sum::<f64>()
            / n_control as f64;

    // Capacity sweep by LOO predictive RMSE on the TREATED arm's outcome model only (the smaller,
    // higher-overfitting-risk arm) — never against the known $1,794, which would be tuning to the
    // answer. `hidden=0` is plain linear ridge; the rest are RandomLayer-expanded (ELM) widths.
    let treated_x: Vec<Vec<f64>> = (0..N_FEATURES)
        .map(|f| treated.iter().map(|r| r.x[f]).collect())
        .collect();
    let treated_y: Vec<f64> = treated.iter().map(|r| r.y).collect();
    let mut best = (f64::INFINITY, 0usize, 1.0f64);
    println!("\n### {name} capacity sweep (LOO RMSE on treated-arm outcome, not the true ATT)");
    for &hidden in &[0usize, 64, 256, 1024] {
        for &ridge_val in &[0.1f64, 1.0, 10.0, 100.0] {
            let rmse = nuisance_loo_rmse(&treated_x, &treated_y, ridge_val, hidden, 0x00C0_FFEE);
            println!("  hidden={hidden:<5} ridge={ridge_val:<6} LOO RMSE={rmse:.2}");
            if rmse < best.0 {
                best = (rmse, hidden, ridge_val);
            }
        }
    }
    let (_, best_hidden, best_ridge) = best;
    println!(
        "  selected hidden={best_hidden} ridge={best_ridge} (LOO RMSE {:.2})",
        best.0
    );

    let t_ridge = std::time::Instant::now();
    let nuis_ridge = if best_hidden == 0 {
        cross_fit_nuisances(&x_cols, &t, &y, best_ridge)
    } else {
        cross_fit_nuisances_expanded(&x_cols, &t, &y, best_ridge, best_hidden, 0x00C0_FFEE)
    };
    let ridge = aipw_att(&y, &t, &nuis_ridge, 0.01);
    let ridge_elapsed = t_ridge.elapsed();

    let t_boosted = std::time::Instant::now();
    let cfg = GbmConfig {
        n_rounds: 300,
        max_depth: 4,
        learning_rate: 0.05,
        min_rows_leaf: 5,
        ..GbmConfig::default()
    };
    let nuis_boosted = cross_fit_nuisances_boosted(&x_cols, &t, &y, 5, &cfg);
    let boosted = aipw_att(&y, &t, &nuis_boosted, 0.01);
    let boosted_elapsed = t_boosted.elapsed();

    println!("\n## {name} comparison — {n_treated} treated, {n_control} controls");
    println!("| mechanism | estimate | SE | 95% CI | bias | covers | wall time |");
    println!("|---|---|---|---|---|---|---|");
    println!(
        "| naive diff-in-means | ${naive:.0} | - | - | ${:.0} | - | - |",
        naive - TRUE_ATT
    );
    println!(
        "| **fold AIPW-ATT, ridge (primary)** | ${:.0} | ${:.0} | [${:.0}, ${:.0}] | ${:.0} | {} | {:.3}s |",
        ridge.estimate,
        ridge.se,
        ridge.ci_lower,
        ridge.ci_upper,
        ridge.estimate - TRUE_ATT,
        ridge.ci_lower <= TRUE_ATT && TRUE_ATT <= ridge.ci_upper,
        ridge_elapsed.as_secs_f64()
    );
    println!(
        "| fold AIPW-ATT, boosted (FACE-2 second lift, ablation) | ${:.0} | ${:.0} | [${:.0}, ${:.0}] | ${:.0} | {} | {:.2}s |",
        boosted.estimate,
        boosted.se,
        boosted.ci_lower,
        boosted.ci_upper,
        boosted.estimate - TRUE_ATT,
        boosted.ci_lower <= TRUE_ATT && TRUE_ATT <= boosted.ci_upper,
        boosted_elapsed.as_secs_f64()
    );
    println!("| true experimental ATT | ${TRUE_ATT:.0} | | | | | |");
}

fn main() {
    let dir = format!("{}/data/lalonde", env!("CARGO_MANIFEST_DIR"));
    let nsw = parse_csv(&format!("{dir}/nsw_dw.csv"));
    let psid = parse_csv(&format!("{dir}/psid_controls.csv"));
    let cps = parse_csv(&format!("{dir}/cps_controls.csv"));

    let treated: Vec<Row> = nsw.into_iter().filter(|r| r.treat == 1.0).collect();

    println!("# LaLonde ATT recovery — fold AIPW-ATT (GbmModel + closed-form pseudo-outcome) vs. oci-agent");
    println!(
        "# {} NSW-DW treated units, true experimental ATT = ${TRUE_ATT:.0}",
        treated.len()
    );

    run_arm("PSID", &treated, &psid);
    run_arm("CPS", &treated, &cps);

    println!(
        "\nCaveat stated plainly: oci-agent's own $0.054/$0.064 mean|error|/RMSE headline is a"
    );
    println!(
        "10-study cross-domain aggregate (baseline_vs_scaffolded), not LaLonde-specific, and is"
    );
    println!(
        "measured in disguised (obfuscated-scale) units by construction — there is no disguise"
    );
    println!(
        "here since no LLM is being kept blind to the answer. The comparison above is against"
    );
    println!("the un-disguised, published $1,794 benchmark directly, in real dollars.");
}
