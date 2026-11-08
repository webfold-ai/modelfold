//! Partially-linear-model theta recovery — closed-form Robinson residualization via
//! [`modelfold::causal::plm_theta`], against oci-agent's published PLM capability-ladder headline.
//!
//! SCOPE: recover a continuous-treatment coefficient theta across many synthetic PLM configs and
//! report the same aggregate metrics oci-agent's own `evals/plm` battery uses (mean |bias|, RMSE,
//! 95% coverage).
//!
//! CORPUS/REFERENCE: the data-generating process is a Rust port of oci-agent's OWN
//! `evals/generate_synthetic_plm_data.py::make_partially_linear_data`, `model="plm"` (identity-
//! link) branch only, `treatment="continuous"`, `n_treatments=1` — the `model="logistic"` branch
//! and multi-treatment vectors are NOT built (`plm_theta` doesn't support them either). Configs
//! are drawn from the SAME parameter ranges `evals/plm/materialize.py::sample_config` uses
//! (n∈[2000,8001), p∈[5,16), theta∈U(-1.5,2.0), rho∈U(0,0.7), confounding_strength∈U(0.5,2.0),
//! outcome_signal_strength∈U(0.5,2.5), sigma_t∈U(0.5,2.0), sigma_y∈U(0.5,2.0)) — this crate's own
//! RNG, not numpy's, so not the same 11 pre-generated configs oci-agent's own headline table used,
//! same statistical shape not the same draws (same caveat as `acic2016_smoketest.rs`).
//!
//! oci-agent's published headline (11 configs, 20 theta coordinates, claude-sonnet-4-6,
//! `evals/plm/README.md`): scaffolded arm — mean|bias| 0.040, RMSE 0.058, coverage 18/20 (90%).

use modelfold::causal::{nuisance_loo_rmse, plm_theta, plm_theta_expanded};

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
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + self.unit() * (hi - lo)
    }
    fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.unit() * (hi - lo) as f64) as usize
    }
}

struct PlmConfig {
    n: usize,
    p: usize,
    theta: f64,
    rho: f64,
    confounding_strength: f64,
    outcome_signal_strength: f64,
    sigma_t: f64,
    sigma_y: f64,
}

fn sample_config(rng: &mut Rng) -> PlmConfig {
    PlmConfig {
        n: rng.range_usize(2_000, 8_001),
        p: rng.range_usize(5, 16),
        theta: rng.range(-1.5, 2.0),
        rho: rng.range(0.0, 0.7),
        confounding_strength: rng.range(0.5, 2.0),
        outcome_signal_strength: rng.range(0.5, 2.5),
        sigma_t: rng.range(0.5, 2.0),
        sigma_y: rng.range(0.5, 2.0),
    }
}

/// AR(1)-correlated Gaussian covariates, `n` rows x `p` cols, via a Cholesky-free recursive
/// construction: `x[0] ~ N(0,1)`, `x[j] = rho*x[j-1] + sqrt(1-rho^2)*N(0,1)` — the standard
/// one-pass generator for an AR(1) correlation structure (equivalent in distribution to
/// `rng.multivariate_normal(cov=rho^|i-j|)`, no explicit covariance matrix/decomposition needed).
fn generate_covariates(rng: &mut Rng, n: usize, p: usize, rho: f64) -> Vec<Vec<f64>> {
    let mut cols: Vec<Vec<f64>> = vec![vec![0.0; n]; p];
    for r in 0..n {
        let mut prev = rng.normal();
        cols[0][r] = prev;
        for j in 1..p {
            let cur = rho * prev + (1.0 - rho * rho).sqrt() * rng.normal();
            cols[j][r] = cur;
            prev = cur;
        }
    }
    cols
}

fn standardize_vec(v: &mut [f64]) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt().max(1e-9);
    for x in v.iter_mut() {
        *x = (*x - mean) / std;
    }
}

fn generate_plm_data(rng: &mut Rng, cfg: &PlmConfig) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
    let x = generate_covariates(rng, cfg.n, cfg.p, cfg.rho);
    let (x0, x1, x2, x3, x4) = (&x[0], &x[1], &x[2], &x[3], &x[4]);

    // Treatment nuisance signal: random loadings over an 8-function basis of x0..x4.
    let loadings: [f64; 8] = std::array::from_fn(|_| rng.normal());
    let mut m_signal = vec![0.0; cfg.n];
    for r in 0..cfg.n {
        let basis = [
            x0[r],
            x1[r],
            x2[r].sin(),
            x3[r] * x4[r],
            x0[r] * x0[r],
            (x1[r] + x2[r]).cos(),
            x2[r] * x2[r],
            x0[r] * x3[r],
        ];
        m_signal[r] = basis.iter().zip(&loadings).map(|(b, l)| b * l).sum();
    }
    standardize_vec(&mut m_signal);
    for v in m_signal.iter_mut() {
        *v *= cfg.confounding_strength;
    }

    let t: Vec<f64> = m_signal
        .iter()
        .map(|&m| m + rng.normal() * cfg.sigma_t)
        .collect();

    let mut outcome_signal = vec![0.0; cfg.n];
    for r in 0..cfg.n {
        outcome_signal[r] = x0[r].sin() + 0.7 * x1[r] * x1[r] - 0.5 * x2[r] * x3[r]
            + 0.4 * (-x4[r] * x4[r]).exp()
            + 0.2 * x0[r] * x1[r];
    }
    standardize_vec(&mut outcome_signal);
    for v in outcome_signal.iter_mut() {
        *v *= cfg.outcome_signal_strength;
    }

    let y: Vec<f64> = (0..cfg.n)
        .map(|r| t[r] * cfg.theta + outcome_signal[r] + rng.normal() * cfg.sigma_y)
        .collect();

    (x, t, y)
}

fn main() {
    let n_configs: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);

    println!("# Partially-linear-model theta recovery — fold plm_theta (FoldTrainer, exact LOO) vs oci-agent's published PLM headline");
    println!("# {n_configs} synthetic configs, model=plm (identity-link) treatment=continuous n_treatments=1\n");

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut biases = Vec::new();
    let mut covered = Vec::new();

    let start = std::time::Instant::now();
    for i in 0..n_configs {
        let cfg = sample_config(&mut rng);
        let (x, t, y) = generate_plm_data(&mut rng, &cfg);

        // Capacity selection by LOO predictive RMSE on the OUTCOME nuisance's own regression task
        // (never against the known theta — that would be tuning to the answer). `m(X)` in this
        // DGP is genuinely nonlinear, which is what plain linear ridge (hidden=0) undercovers on.
        let mut best = (f64::INFINITY, 0usize, 1.0f64);
        for &hidden in &[0usize, 128, 512] {
            for &ridge_val in &[1.0f64, 10.0, 100.0] {
                let rmse = nuisance_loo_rmse(&x, &y, ridge_val, hidden, 0x00C0_FFEE);
                if rmse < best.0 {
                    best = (rmse, hidden, ridge_val);
                }
            }
        }
        let (_, hidden, ridge_val) = best;

        let result = if hidden == 0 {
            plm_theta(&x, &t, &y, ridge_val)
        } else {
            plm_theta_expanded(&x, &t, &y, ridge_val, hidden, 0x00C0_FFEE)
        };
        let bias = result.estimate - cfg.theta;
        let covers = result.ci_lower <= cfg.theta && cfg.theta <= result.ci_upper;
        println!(
            "  config {i:>2}: n={:<5} p={:<2} hidden={hidden:<4} ridge={ridge_val:<6} true_theta={:>6.3} est={:>6.3} bias={:>7.4} covers={covers}",
            cfg.n, cfg.p, cfg.theta, result.estimate, bias
        );
        biases.push(bias);
        covered.push(covers);
    }
    let elapsed = start.elapsed();

    let n = biases.len() as f64;
    let mean_abs_bias = biases.iter().map(|b| b.abs()).sum::<f64>() / n;
    let rmse = (biases.iter().map(|b| b * b).sum::<f64>() / n).sqrt();
    let coverage = covered.iter().filter(|&&c| c).count() as f64 / n;

    println!(
        "\n## Result — {n_configs} configs, {:.2}s total ({:.3}s/config)\n",
        elapsed.as_secs_f64(),
        elapsed.as_secs_f64() / n_configs as f64
    );
    println!("| Arm | N | mean \\|bias\\| | RMSE | coverage @ 95% |");
    println!("|---|---|---|---|---|");
    println!("| fold plm_theta (this run) | {n_configs} | {mean_abs_bias:.3} | {rmse:.3} | {:.0}% ({}/{n_configs}) |", coverage * 100.0, covered.iter().filter(|&&c| c).count());
    println!("| oci-agent scaffolded (published, 20 coords) | 20 | 0.040 | 0.058 | 90% (18/20) |");
    println!("| oci-agent prompt+code (published, 18 coords) | 18 | 0.122 | 0.222 | 56% (10/18) |");

    println!(
        "\nCaveat stated plainly: configs are drawn from oci-agent's own `sample_config` parameter"
    );
    println!(
        "RANGES (evals/plm/materialize.py), not their exact 11 pre-generated configs (data is"
    );
    println!(
        "gitignored/non-versioned in their own repo) — same DGP shape, different draws. Only the"
    );
    println!("model=\"plm\" (identity-link), treatment=\"continuous\", n_treatments=1 case is built here;");
    println!("oci-agent's 20 theta-coordinate headline spans configs this run does not attempt to match.");
}
