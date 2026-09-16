//! WindFM's **published** benchmark protocol (arXiv 2509.06311), run on the fold.
//!
//! The repository README ships no metrics, but the paper does. Its zero-shot task is:
//!
//! * test data = 7 hold-out WIND Toolkit sites, year 2013;
//! * **lookback window length equals the forecast horizon** — far shorter context than the
//!   reference example script's `lookback=240`, and the single most consequential difference;
//! * hourly frequency at horizons T = 24, 48, 72 (also 15-min, 45-min, 2-hour bands);
//! * scored by MAE and RMSE on power, and by CRPS / AQL for the probabilistic task.
//!
//! Published averages: WindFM MAE **0.918**, RMSE **1.480**, CRPS **0.703**, AQL **0.380** —
//! ahead of every one of 20+ baselines including TimeMOE, Moirai, TimesFM, Moment, Chronos,
//! PatchTST, iTransformer, TimeMixer, TimeXer, DLinear, TimesNet, FEDformer and NSTransformer.
//!
//! ## The comparison this can and cannot make
//!
//! We do not have the 7 hold-out sites or year 2013. What we have is `examples/data/121522.csv`,
//! 420 hourly rows of one WIND Toolkit site in 2007 — the same source, the same units, the same
//! variables, at the paper's hourly frequency. So the protocol here is theirs and the data is not.
//! Published numbers are printed as a **reference band**, not as a paired comparison; a difference
//! against them confounds method with site and year and is not evidence on its own.
//!
//! What *is* a clean comparison is the one the paper does not make. Table II, IV and V contain
//! twenty-plus learned models and **no naive baseline** — no persistence, no climatology. Those
//! are free, they run on the same rows as everything else here, and on this site they are not weak.

use modelfold::cast::metrics::{crps, mae, rmse};
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;

const VARS: [&str; 6] = [
    "wind_speed",
    "wind_direction",
    "power",
    "density",
    "temperature",
    "pressure",
];
const CLIP: f64 = 5.0;
/// WindFM's published hourly averages (paper Table II / IV), for reference only.
const PUBLISHED: [(&str, f64, f64); 3] = [
    ("T=24", 0.975, 1.548),
    ("T=48", 0.906, 1.479),
    ("T=72", 0.864, 1.418),
];

/// Direction as `(sin, cos)`; returns the matrix and the index of the power column.
fn build(cols: &[Vec<f64>]) -> (Vec<Vec<f64>>, usize) {
    let rad: Vec<f64> = cols[1].iter().map(|d| d.to_radians()).collect();
    let mut m = vec![cols[0].clone()];
    m.push(rad.iter().map(|r| r.sin()).collect());
    m.push(rad.iter().map(|r| r.cos()).collect());
    for c in &cols[2..] {
        m.push(c.clone());
    }
    (m, 3)
}

/// Forecast power `horizon` steps from `idx` with **lookback = horizon**, the paper's setting.
///
/// `train_from` is where folding may begin: `idx - lookback` reproduces the paper's context-only
/// information budget, `0` lets the count model use the site's own past, which is the
/// "site-specific" category the paper's TimeMixer/PatchTST/DLinear rows occupy.
fn forecast(
    m: &[Vec<f64>],
    pcol: usize,
    idx: usize,
    horizon: usize,
    train_from: usize,
    opt: &Sampling,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let lookback = horizon;
    let prefix: Vec<Vec<f64>> = m.iter().map(|c| c[..idx].to_vec()).collect();
    let w = Window::fit(&prefix, idx - lookback, lookback, CLIP);
    let norm = w.apply(&prefix);
    let train: Vec<Vec<f64>> = norm.iter().map(|c| c[train_from..].to_vec()).collect();

    let q = Quantizer::fit(&train, 32, 8, 12, Coding::Delta);
    let hist = 3.min(train[0].len().saturating_sub(2)).max(1);
    let mut model = CastFold::new(&q, hist);
    model.fold(&q, &train);
    let r = model.reader();

    let point = r.forecast(&q, &norm, idx, horizon, &Sampling { mean: true, ..*opt });
    let pt: Vec<f64> = point
        .steps
        .iter()
        .map(|s| w.denorm(pcol, s[pcol]))
        .collect();
    let ens = r.ensemble(&q, &norm, idx, horizon, opt);
    let members: Vec<Vec<f64>> = ens
        .iter()
        .map(|f| f.steps.iter().map(|s| w.denorm(pcol, s[pcol])).collect())
        .collect();
    (pt, members)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    let csv = Csv::read(&format!("{dir}/wind_121522.csv")).expect("wind_121522.csv");
    let cols = csv.select(&VARS);
    let (m, pcol) = build(&cols);
    let power = &cols[2];
    // paper: probabilistic forecasts use 100 samples at T=1.0, top-p=1.0
    let opt = Sampling {
        temperature: 1.0,
        top_k: 32,
        count: 100,
        seed: 123,
        mean: false,
    };

    println!("# WindFM's published protocol (arXiv 2509.06311): hourly, lookback = horizon, scored on power.");
    println!("# Data here is site 121522 / 2007 (the repo's own example), NOT the paper's 7 hold-out sites / 2013.");
    println!("# Published rows are a REFERENCE BAND — different site and year, so differences confound method with data.\n");
    println!("| T | model | windows | MAE | RMSE | CRPS |");
    println!("|---|---|---|---|---|---|");

    for (label, p_mae, p_rmse) in PUBLISHED {
        let horizon: usize = label[2..].parse().unwrap();
        let origins: Vec<usize> = (horizon.max(8)..csv.rows() - horizon).step_by(4).collect();

        // --- naive baselines the paper omits entirely
        let (mut pa, mut pr, mut pc) = (vec![], vec![], vec![]);
        let (mut ca, mut cr, mut cc) = (vec![], vec![], vec![]);
        for &i in &origins {
            let truth: Vec<f64> = (0..horizon).map(|h| power[i + h]).collect();
            let tm: Vec<Vec<f64>> = truth.iter().map(|&x| vec![x]).collect();
            let last = power[i - 1];
            let pv: Vec<Vec<f64>> = vec![vec![last]; horizon];
            pa.push(mae(&pv, &tm));
            pr.push(rmse(&pv, &tm));
            pc.push(crps(&[vec![last; horizon]], &truth));
            let ctx = &power[i - horizon..i];
            let cm = ctx.iter().sum::<f64>() / ctx.len() as f64;
            let cv: Vec<Vec<f64>> = vec![vec![cm]; horizon];
            ca.push(mae(&cv, &tm));
            cr.push(rmse(&cv, &tm));
            // climatological ensemble: draw the lookback window's own empirical distribution
            let ens: Vec<Vec<f64>> = (0..100)
                .map(|k| {
                    (0..horizon)
                        .map(|h| ctx[(k * 7 + h * 13) % ctx.len()])
                        .collect()
                })
                .collect();
            cc.push(crps(&ens, &truth));
        }

        // --- the fold, at both information budgets
        let mut rows: Vec<(String, Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::new();
        for (name, ctx_only) in [
            ("castfold (context-only)", true),
            ("castfold (site history)", false),
        ] {
            let (mut a, mut b, mut c) = (vec![], vec![], vec![]);
            for &i in &origins {
                let from = if ctx_only { i - horizon } else { 0 };
                let (pt, ens) = forecast(&m, pcol, i, horizon, from, &opt);
                let truth: Vec<f64> = (0..horizon).map(|h| power[i + h]).collect();
                let tm: Vec<Vec<f64>> = truth.iter().map(|&x| vec![x]).collect();
                let pv: Vec<Vec<f64>> = pt.iter().map(|&x| vec![x]).collect();
                a.push(mae(&pv, &tm));
                b.push(rmse(&pv, &tm));
                c.push(crps(&ens, &truth));
            }
            rows.push((name.to_string(), a, b, c));
        }

        println!("| {label} | _WindFM published (other sites/year)_ | — | _{p_mae:.3}_ | _{p_rmse:.3}_ | — |");
        println!(
            "| {label} | persistence (last hour) | {} | {:.3} | {:.3} | {:.3} |",
            pa.len(),
            mean(&pa),
            mean(&pr),
            mean(&pc)
        );
        println!(
            "| {label} | climatology (lookback window) | {} | {:.3} | {:.3} | {:.3} |",
            ca.len(),
            mean(&ca),
            mean(&cr),
            mean(&cc)
        );
        for (n, a, b, c) in rows {
            println!(
                "| {label} | {n} | {} | {:.3} | {:.3} | {:.3} |",
                a.len(),
                mean(&a),
                mean(&b),
                mean(&c)
            );
        }
    }
}
