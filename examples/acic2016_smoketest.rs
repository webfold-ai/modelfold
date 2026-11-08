//! ACIC-2016-shaped synthetic battery — closed-form AIPW ATE/ATT/ATO via [`modelfold::causal`],
//! against oci-agent's published DRLearner smoketest numbers.
//!
//! SCOPE: run the fold AIPW estimator across an ACIC-2016-shaped battery (many (treatment,
//! response) pairs, independently-known ground truth) and report the same aggregate metrics
//! oci-agent's own `evals/smoketest/eval.py` defines (bias, RMSE, 95% coverage, mean CI width).
//!
//! CORPUS/REFERENCE: the data-generating process below is a line-for-line port of oci-agent's
//! OWN synthetic generator (`Netflix-Skunkworks/oci-agent` `evals/generate_synthetic_acic.py`,
//! fetched via `gh api` this session — same covariate distributions, same propensity/outcome
//! linear weights, same heterogeneous-effect term, same `true_ate_for_treatment` formula). It is
//! **not** the real ACIC 2016 competition release (77 genuinely distinct DGPs over a real
//! 4802-row IHDP-derived covariate matrix) — oci-agent's own README states plainly "the repo does
//! not ship the ACIC 2016 release" and provides this generator specifically so the pipeline can be
//! exercised without it. oci-agent's own published smoketest table (ATE bias 0.015/RMSE
//! 0.173/coverage 84.8%, ATT 0.017/0.083/96.1%, ATO 0.014/0.066/97.0%, 231 pairs) does not state
//! which data source produced it — this comparison is therefore against their own generator and
//! protocol, not confirmed to be the same data their headline table used.
//!
//! **RNG note**: covariate/noise draws use this crate's own xorshift64 + Box-Muller (the idiom
//! `foldtrain.rs`'s and `causal.rs`'s own test modules already use), not numpy's PCG64 — the DGP
//! *formulas and parameters* are reproduced exactly, the random *stream* is not bit-identical.
//! Aggregate bias/RMSE/coverage over 231 replications is a statistical property of the DGP and
//! sample size, not of one specific RNG stream, so this does not change what is being measured.
//!
//! GATE: `cargo run --release --example acic2016_smoketest -- --treatments 3 --responses 1` (a
//! fast, small correctness check) before the full `--treatments 77 --responses 3` battery.

use modelfold::causal::{aipw_ate, aipw_ato, aipw_att, cross_fit_nuisances};

const N_ROWS: usize = 4802;
const N_CONTINUOUS: usize = 30; // x_1..x_30
const N_BINARY: usize = 18; // x_31..x_48
const N_POISSON: usize = 10; // x_49..x_58
const N_FEATURES: usize = N_CONTINUOUS + N_BINARY + N_POISSON;

// 0-indexed positions into the 58-column feature matrix (feature k = x_{k+1}).
const PROP_CONT_IDX: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7]; // x_1..x_8
const PROP_BIN_IDX: [usize; 4] = [30, 31, 32, 33]; // x_31..x_34
const PROP_CONT_W: [f64; 8] = [0.6, -0.4, 0.3, -0.25, 0.2, -0.15, 0.1, 0.1];
const PROP_BIN_W: [f64; 4] = [0.3, -0.2, 0.25, -0.15];
const OUT_CONT_W: [f64; 8] = [0.5, 0.4, -0.3, 0.25, 0.6, -0.2, 0.15, -0.1];
const OUT_BIN_W: [f64; 4] = [0.4, 0.3, -0.25, 0.2];
const X5_IDX: usize = 4; // x_5, the heterogeneous-effect driver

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
    fn bernoulli(&mut self, p: f64) -> f64 {
        if self.unit() < p {
            1.0
        } else {
            0.0
        }
    }
    /// Knuth's algorithm — adequate for the small `lambda=2.0` this DGP uses.
    fn poisson(&mut self, lambda: f64) -> f64 {
        let l = (-lambda).exp();
        let mut k = 0i64;
        let mut p = 1.0;
        loop {
            k += 1;
            p *= self.unit();
            if p <= l {
                break;
            }
        }
        (k - 1) as f64
    }
}

/// One shared `[N_ROWS][N_FEATURES]` covariate matrix, row-major — matches
/// `generate_covariates`'s "one shared covariate matrix" design (real ACIC's own layout).
fn generate_covariates(rng: &mut Rng) -> Vec<[f64; N_FEATURES]> {
    (0..N_ROWS)
        .map(|_| {
            let mut row = [0.0f64; N_FEATURES];
            for f in row.iter_mut().take(N_CONTINUOUS) {
                *f = rng.normal();
            }
            for f in row.iter_mut().skip(N_CONTINUOUS).take(N_BINARY) {
                *f = rng.bernoulli(0.35);
            }
            for f in row.iter_mut().skip(N_CONTINUOUS + N_BINARY).take(N_POISSON) {
                *f = rng.poisson(2.0);
            }
            row
        })
        .collect()
}

struct Zymu {
    z: Vec<f64>,
    y: Vec<f64>, // observed outcome: y1 if z==1 else y0
    mu0: Vec<f64>,
    mu1: Vec<f64>,
    e_true: Vec<f64>,
}

fn generate_zymu(rng: &mut Rng, x: &[[f64; N_FEATURES]], true_ate: f64) -> Zymu {
    let n = x.len();
    let mut z = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut mu0 = vec![0.0; n];
    let mut mu1 = vec![0.0; n];
    let mut e_true = vec![0.0; n];
    for i in 0..n {
        let row = &x[i];
        let mut logit_e = -0.2;
        for (k, &idx) in PROP_CONT_IDX.iter().enumerate() {
            logit_e += row[idx] * PROP_CONT_W[k];
        }
        for (k, &idx) in PROP_BIN_IDX.iter().enumerate() {
            logit_e += row[idx] * PROP_BIN_W[k];
        }
        let e = (1.0 / (1.0 + (-logit_e).exp())).clamp(0.05, 0.95);
        e_true[i] = e;
        z[i] = rng.bernoulli(e);

        let mut base = 1.5;
        for (k, &idx) in PROP_CONT_IDX.iter().enumerate() {
            base += row[idx] * OUT_CONT_W[k];
        }
        for (k, &idx) in PROP_BIN_IDX.iter().enumerate() {
            base += row[idx] * OUT_BIN_W[k];
        }
        let tau = true_ate + 0.4 * row[X5_IDX];
        mu0[i] = base;
        mu1[i] = base + tau;
        let y0 = mu0[i] + rng.normal();
        let y1 = mu1[i] + rng.normal();
        y[i] = if z[i] == 1.0 { y1 } else { y0 };
    }
    Zymu {
        z,
        y,
        mu0,
        mu1,
        e_true,
    }
}

fn true_ate_for_treatment(t: usize) -> f64 {
    1.0 + 4.0 * ((t.saturating_sub(1)) % 77) as f64 / 76.0
}

struct PairResult {
    ate_bias: f64,
    ate_covered: bool,
    ate_width: f64,
    att_bias: f64,
    att_covered: bool,
    att_width: f64,
    ato_bias: f64,
    ato_covered: bool,
    ato_width: f64,
}

fn run_pair(x: &[[f64; N_FEATURES]], zymu: &Zymu, ridge: f64) -> PairResult {
    let n = x.len();
    let x_cols: Vec<Vec<f64>> = (0..N_FEATURES)
        .map(|f| x.iter().map(|r| r[f]).collect())
        .collect();

    let ite: Vec<f64> = (0..n).map(|i| zymu.mu1[i] - zymu.mu0[i]).collect();
    let true_ate = ite.iter().sum::<f64>() / n as f64;
    let treated_ite: Vec<f64> = (0..n)
        .filter(|&i| zymu.z[i] == 1.0)
        .map(|i| ite[i])
        .collect();
    let true_att = treated_ite.iter().sum::<f64>() / treated_ite.len().max(1) as f64;
    let overlap_ite: Vec<f64> = (0..n)
        .filter(|&i| zymu.e_true[i] >= 0.1 && zymu.e_true[i] <= 0.9)
        .map(|i| ite[i])
        .collect();
    let true_ato = overlap_ite.iter().sum::<f64>() / overlap_ite.len().max(1) as f64;

    let nuis = cross_fit_nuisances(&x_cols, &zymu.z, &zymu.y, ridge);
    let ate = aipw_ate(&zymu.y, &zymu.z, &nuis, 0.01);
    let att = aipw_att(&zymu.y, &zymu.z, &nuis, 0.01);
    let ato = aipw_ato(&zymu.y, &zymu.z, &nuis, 0.1, 0.9);

    PairResult {
        ate_bias: ate.estimate - true_ate,
        ate_covered: ate.ci_lower <= true_ate && true_ate <= ate.ci_upper,
        ate_width: ate.ci_upper - ate.ci_lower,
        att_bias: att.estimate - true_att,
        att_covered: att.ci_lower <= true_att && true_att <= att.ci_upper,
        att_width: att.ci_upper - att.ci_lower,
        ato_bias: ato.estimate - true_ato,
        ato_covered: ato.ci_lower <= true_ato && true_ato <= ato.ci_upper,
        ato_width: ato.ci_upper - ato.ci_lower,
    }
}

fn summarize(name: &str, bias: &[f64], covered: &[bool], width: &[f64]) {
    let n = bias.len() as f64;
    let mean_bias = bias.iter().sum::<f64>() / n;
    let rmse = (bias.iter().map(|b| b * b).sum::<f64>() / n).sqrt();
    let coverage = covered.iter().filter(|&&c| c).count() as f64 / n;
    let mean_width = width.iter().sum::<f64>() / n;
    println!(
        "| {name} | {} | {mean_bias:.4} | {rmse:.4} | {:.1}% | {mean_width:.4} |",
        bias.len(),
        coverage * 100.0
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str, default: usize| -> usize {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let n_treatments = get_arg("--treatments", 77);
    let n_responses = get_arg("--responses", 3);

    println!("# ACIC-2016-shaped synthetic battery — fold AIPW (FoldTrainer ridge nuisances, exact LOO) vs oci-agent's published DRLearner smoketest");
    println!("# {n_treatments} treatments x {n_responses} responses = {} pairs, N={N_ROWS} rows/pair, {N_FEATURES} covariates\n", n_treatments * n_responses);

    let mut rng = Rng(0x0000_AC1C_2016_u64);
    let x = generate_covariates(&mut rng);

    let get_arg_f = |flag: &str, default: f64| -> f64 {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let ridge = get_arg_f("--ridge", 1.0);

    let mut ate_bias = Vec::new();
    let mut ate_cov = Vec::new();
    let mut ate_width = Vec::new();
    let mut att_bias = Vec::new();
    let mut att_cov = Vec::new();
    let mut att_width = Vec::new();
    let mut ato_bias = Vec::new();
    let mut ato_cov = Vec::new();
    let mut ato_width = Vec::new();

    let start = std::time::Instant::now();
    for t in 1..=n_treatments {
        let true_ate = true_ate_for_treatment(t);
        for r in 0..n_responses {
            let zymu = generate_zymu(&mut rng, &x, true_ate);
            let res = run_pair(&x, &zymu, ridge);
            ate_bias.push(res.ate_bias);
            ate_cov.push(res.ate_covered);
            ate_width.push(res.ate_width);
            att_bias.push(res.att_bias);
            att_cov.push(res.att_covered);
            att_width.push(res.att_width);
            ato_bias.push(res.ato_bias);
            ato_cov.push(res.ato_covered);
            ato_width.push(res.ato_width);
            println!(
                "  t={t} r={r} ATE_bias={:.4} ATT_bias={:.4} ATO_bias={:.4} ({:.1}s elapsed)",
                res.ate_bias,
                res.att_bias,
                res.ato_bias,
                start.elapsed().as_secs_f64()
            );
        }
    }
    let elapsed = start.elapsed();

    println!(
        "\n## Result — {} pairs, {:.1}s total ({:.2}s/pair)\n",
        ate_bias.len(),
        elapsed.as_secs_f64(),
        elapsed.as_secs_f64() / ate_bias.len() as f64
    );
    println!("| Estimand | N | Bias | RMSE | Coverage 95% | Mean CI width |");
    println!("|---|---|---|---|---|---|");
    summarize("ATE", &ate_bias, &ate_cov, &ate_width);
    summarize("ATT", &att_bias, &att_cov, &att_width);
    summarize("ATO", &ato_bias, &ato_cov, &ato_width);

    println!("\n| oci-agent published (DRLearner, 231 pairs) | N | \\|Bias\\| | RMSE | Coverage 95% | Mean width |");
    println!("|---|---|---|---|---|---|");
    println!("| ATE | 231 | 0.015 | 0.173 | 84.8% | 0.289 |");
    println!("| ATT | 231 | 0.017 | 0.083 | 96.1% | 0.383 |");
    println!("| ATO | 231 | 0.014 | 0.066 | 97.0% | 0.307 |");
    println!("\nCaveat stated plainly: this ran against oci-agent's OWN synthetic ACIC-2016-shaped generator");
    println!(
        "(evals/generate_synthetic_acic.py), reimplemented with matching formulas/parameters but a"
    );
    println!("different (not bit-identical) RNG stream — not the real ACIC 2016 competition release, and");
    println!("not confirmed to be the same data source their published table above used.");
}
