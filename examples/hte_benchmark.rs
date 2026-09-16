//! Within-school heterogeneous-treatment-effect (HTE) contrast recovery — closed-form AIPW via
//! [`modelfold::causal`], against oci-agent's published HTE capability-ladder (qualitative — no
//! numeric headline table exists in their README, see the caveat at the bottom of this file).
//!
//! SCOPE: recover `alpha(level) - alpha(reference)` (the exact within-school C1 contrast) as a
//! DIFFERENCE OF TWO SUBGROUP AIPW-ATEs — one restricted to `C1==level` rows, one to
//! `C1==reference` rows — both reading nuisance predictions from ONE shared cross-fit over the
//! WHOLE dataset (school one-hot dummies included as covariates, so the school fixed effect the
//! DGP's propensity AND outcome both load on is absorbed by the same linear model that already
//! exists in `cross_fit_nuisances`, rather than needing a new mechanism).
//!
//! CORPUS/REFERENCE: the DGP is a Rust port of oci-agent's OWN
//! `evals/hte/generate_synthetic_hte.py::generate` (default params: 80 groups, 130/group, the
//! same `DEFAULT_ALPHA` contrast vector) — fetched via `gh api` this session. The
//! subgroup-difference estimator composition (REFERENCE: NONE — inventing) is not oci-agent's own
//! mechanism (they use DRLearner + school-fixed-effects OLS); this reuses
//! [`modelfold::causal::cross_fit_nuisances`]/[`modelfold::causal::aipw_ate`] as-is, restricted to
//! two row subsets, rather than a purpose-built estimator.

use modelfold::causal::{aipw_ate, cross_fit_nuisances, AipwEstimate, Nuisances};

const GROUPS: usize = 80;
const PER_GROUP: usize = 130;
const N: usize = GROUPS * PER_GROUP;
const ALPHA: [f64; 8] = [0.30, -0.50, 0.45, -0.20, 0.60, 0.00, -0.35, 0.15];
const N_LEVELS: usize = ALPHA.len();
const GAMMA_SD: f64 = 0.6;
const SIGMA_Y: f64 = 1.0;
const SCHOOL_CONFOUNDING: f64 = 0.8;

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
    fn randint(&mut self, lo: i64, hi_exclusive: i64) -> i64 {
        lo + (self.unit() * (hi_exclusive - lo) as f64) as i64
    }
    fn categorical(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        let mut r = self.unit() * total;
        for (i, &w) in weights.iter().enumerate() {
            if r < w {
                return i;
            }
            r -= w;
        }
        weights.len() - 1
    }
}

fn reference_index() -> usize {
    ALPHA
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.abs().partial_cmp(&b.abs()).unwrap())
        .map(|(i, _)| i)
        .unwrap()
}

struct HteData {
    school: Vec<usize>,
    z: Vec<f64>,
    y: Vec<f64>,
    c1: Vec<usize>,
    // covariates, excluding school/c1 (added separately as one-hot in main)
    s3: Vec<f64>,
    c2: Vec<f64>,
    c3: Vec<f64>,
    xc: Vec<f64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    x3: Vec<f64>,
    x4: Vec<f64>,
    x5: Vec<f64>,
}

fn generate(rng: &mut Rng) -> HteData {
    let gamma: Vec<f64> = (0..GROUPS).map(|_| rng.normal() * GAMMA_SD).collect();
    let x1_school: Vec<f64> = (0..GROUPS).map(|_| rng.normal()).collect();
    let x2_school: Vec<f64> = (0..GROUPS).map(|_| rng.normal()).collect();

    let mut weights = vec![1.0f64; N_LEVELS];
    weights[reference_index()] = 2.0;

    let mut school = vec![0usize; N];
    let mut z = vec![0.0; N];
    let mut y = vec![0.0; N];
    let mut c1 = vec![0usize; N];
    let mut s3 = vec![0.0; N];
    let mut c2 = vec![0.0; N];
    let mut c3 = vec![0.0; N];
    let mut xc = vec![0.0; N];
    let mut x1 = vec![0.0; N];
    let mut x2 = vec![0.0; N];
    let mut x3 = vec![0.0; N];
    let mut x4 = vec![0.0; N];
    let mut x5 = vec![0.0; N];

    let type_baseline: Vec<f64> = (0..N_LEVELS)
        .map(|i| -0.5 + i as f64 * (1.0 / (N_LEVELS as f64 - 1.0)))
        .collect();

    let mut r = 0usize;
    for g in 0..GROUPS {
        for _ in 0..PER_GROUP {
            school[r] = g;
            x1[r] = x1_school[g];
            x2[r] = x2_school[g];
            s3[r] = rng.randint(1, 8) as f64;
            c2[r] = rng.bernoulli(0.45);
            c3[r] = rng.bernoulli(0.30);
            xc[r] = rng.randint(0, 4) as f64;
            x3[r] = rng.normal();
            x4[r] = rng.normal();
            x5[r] = rng.normal();
            c1[r] = rng.categorical(&weights);

            let logit_e = 0.7 * x3[r] - 0.5 * x4[r]
                + 0.4 * x5[r]
                + 0.30 * (s3[r] - 4.0) / 2.0
                + 0.5 * c2[r]
                + SCHOOL_CONFOUNDING * gamma[g]
                - 0.1;
            let e = (1.0 / (1.0 + (-logit_e).exp())).clamp(0.05, 0.95);
            z[r] = rng.bernoulli(e);

            let base = 1.0 * x3[r] + 0.8 * x4[r] - 0.6 * x5[r] + 0.4 * (s3[r] - 4.0) + 0.5 * c2[r]
                - 0.3 * c3[r]
                + 0.2 * xc[r]
                + 0.6 * x1[r]
                - 0.4 * x2[r]
                + gamma[g]
                + type_baseline[c1[r]];
            let tau = 0.2 + ALPHA[c1[r]];
            y[r] = base + z[r] * tau + rng.normal() * SIGMA_Y;
            r += 1;
        }
    }

    HteData {
        school,
        z,
        y,
        c1,
        s3,
        c2,
        c3,
        xc,
        x1,
        x2,
        x3,
        x4,
        x5,
    }
}

/// One-hot expand an integer-coded column into `k` dummy `Vec<f64>` columns.
fn one_hot(codes: &[usize], k: usize) -> Vec<Vec<f64>> {
    (0..k)
        .map(|level| {
            codes
                .iter()
                .map(|&c| if c == level { 1.0 } else { 0.0 })
                .collect()
        })
        .collect()
}

fn subset(
    nuis: &Nuisances,
    y: &[f64],
    t: &[f64],
    rows: &[usize],
) -> (Nuisances, Vec<f64>, Vec<f64>) {
    let m0 = rows.iter().map(|&r| nuis.m0[r]).collect();
    let m1 = rows.iter().map(|&r| nuis.m1[r]).collect();
    let e = rows.iter().map(|&r| nuis.e[r]).collect();
    let ys = rows.iter().map(|&r| y[r]).collect();
    let ts = rows.iter().map(|&r| t[r]).collect();
    (Nuisances { m0, m1, e }, ys, ts)
}

fn subgroup_ate(nuis: &Nuisances, y: &[f64], t: &[f64], rows: &[usize]) -> AipwEstimate {
    let (sub_nuis, ys, ts) = subset(nuis, y, t, rows);
    aipw_ate(&ys, &ts, &sub_nuis, 0.01)
}

fn main() {
    println!("# Within-school HTE contrast recovery — fold subgroup-AIPW (FoldTrainer, exact LOO) vs oci-agent's published HTE ladder");
    println!("# {GROUPS} schools x {PER_GROUP} students = {N} rows, {N_LEVELS} C1 levels, reference=C1={}\n", reference_index());

    let mut rng = Rng(0x4854_4522_0716);
    let data = generate(&mut rng);
    let reference = reference_index();

    // Feature matrix: school one-hot (GROUPS dummies) + C1 one-hot (N_LEVELS dummies, needed so
    // the shared nuisance model can capture the C1-level baseline shift that confounds the overall
    // treated-vs-control gap) + the remaining numeric/categorical covariates.
    let mut x_cols: Vec<Vec<f64>> = one_hot(&data.school, GROUPS);
    x_cols.extend(one_hot(&data.c1, N_LEVELS));
    x_cols.push(data.s3.clone());
    x_cols.push(data.c2.clone());
    x_cols.push(data.c3.clone());
    x_cols.push(data.xc.clone());
    x_cols.push(data.x1.clone());
    x_cols.push(data.x2.clone());
    x_cols.push(data.x3.clone());
    x_cols.push(data.x4.clone());
    x_cols.push(data.x5.clone());
    println!(
        "- {} features ({GROUPS} school dummies + {N_LEVELS} C1 dummies + 9 covariates)",
        x_cols.len()
    );

    let start = std::time::Instant::now();
    let nuis = cross_fit_nuisances(&x_cols, &data.z, &data.y, 1.0);
    let nuis_elapsed = start.elapsed();
    println!(
        "- shared nuisance cross-fit: {:.2}s\n",
        nuis_elapsed.as_secs_f64()
    );

    let ref_rows: Vec<usize> = (0..N).filter(|&r| data.c1[r] == reference).collect();

    println!("| C1 level | true contrast | est contrast | 95% CI | bias | covers |");
    println!("|---|---|---|---|---|---|");

    let mut biases = Vec::new();
    let mut covered = Vec::new();
    for level in 0..N_LEVELS {
        if level == reference {
            continue;
        }
        let level_rows: Vec<usize> = (0..N).filter(|&r| data.c1[r] == level).collect();
        let ate_level = subgroup_ate(&nuis, &data.y, &data.z, &level_rows);
        let ate_ref = subgroup_ate(&nuis, &data.y, &data.z, &ref_rows);

        let contrast = ate_level.estimate - ate_ref.estimate;
        let se = (ate_level.se.powi(2) + ate_ref.se.powi(2)).sqrt();
        let z975 = 1.959_963_984_540_054;
        let ci_lower = contrast - z975 * se;
        let ci_upper = contrast + z975 * se;
        let true_contrast = ALPHA[level] - ALPHA[reference];
        let bias = contrast - true_contrast;
        let covers = ci_lower <= true_contrast && true_contrast <= ci_upper;

        println!(
            "| {level} | {true_contrast:+.3} | {contrast:+.3} | [{ci_lower:+.3}, {ci_upper:+.3}] | {bias:+.4} | {covers} |"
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
        "\n## Result — {} contrasts, {:.2}s total\n",
        biases.len(),
        elapsed.as_secs_f64()
    );
    println!(
        "mean |bias| = {mean_abs_bias:.4}, RMSE = {rmse:.4}, coverage @ 95% = {:.0}% ({}/{})",
        coverage * 100.0,
        covered.iter().filter(|&&c| c).count(),
        biases.len()
    );

    println!(
        "\nCaveat stated plainly: oci-agent's own evals/hte/README.md reports NO numeric headline"
    );
    println!(
        "table for the synthetic dataset (only qualitative: 'accuracy and interval score improve"
    );
    println!(
        "monotonically with capability, fully scaffolded is best or tied on both RMSE and interval"
    );
    println!(
        "score' — the numbers live only in a regenerable plot, not the README text). This run's"
    );
    println!(
        "mean|bias|/RMSE/coverage above has no oci-agent-side number to sit next to, only that"
    );
    println!(
        "qualitative claim. The estimator here also differs in kind from oci-agent's own DRLearner"
    );
    println!(
        "+ school-fixed-effects-OLS: this composes cross_fit_nuisances (school one-hot absorbs the"
    );
    println!(
        "fixed effect) with a subgroup-restricted AIPW-ATE difference, not a purpose-built HTE"
    );
    println!("estimator — REFERENCE: NONE, inventing the composition.");
}
