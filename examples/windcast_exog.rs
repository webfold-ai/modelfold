//! **windcast-exog** — the physics the earlier heads threw away: forecast power from the weather.
//!
//! Every head so far forecast power from *power history alone*. But wind power is, to first order, a
//! fixed nonlinear function of wind speed and air density through the turbine curve — the other five
//! channels of every file carry the signal, and all of them were passed as `&[]`.
//!
//! Two changes here, both inside the framework:
//!
//! 1. **Exogenous channels.** [`LinearFold`] with `nglob > 0` appends each global channel's
//!    per-window-normalized lookback to the feature row, so the ridge solve `W = (XᵀX+λI)⁻¹XᵀY`
//!    learns how the recent weather maps to the power horizon. `XᵀX`/`XᵀY` are still commutative
//!    monoids, so sites still fold with `+` and unfold exactly.
//! 2. **Power is the only target.** The stock example folds every channel as a target with one
//!    shared map; here the fold sees `(power | weather)` rows only, so the map is a power model, not
//!    an everything-model averaged into mush.
//!
//! Candidate global sets, lookbacks (`0` = horizon, WindFM's protocol), anchors and λ are all
//! selected on **validation** — the tail of the training sites. The hold-out sites are read once.

use modelfold::cast::direct::Anchor;
use modelfold::cast::linear::{LinearFold, LinearRead};
use modelfold::cast::metrics::{mae, rmse};
use modelfold::cast::series::Csv;

const VARS: [&str; 6] = [
    "wind_speed",
    "wind_direction",
    "power",
    "density",
    "temperature",
    "pressure",
];
const POWER: usize = 2;
const PERIOD: usize = 24;

/// Candidate exogenous sets, by column index into [`VARS`]. `[]` reproduces the power-only head.
const EXOG_SETS: [(&str, &[usize]); 4] = [
    ("none", &[]),
    ("wind", &[0]),
    ("wind+density", &[0, 3]),
    ("wind+density+temp+pres", &[0, 3, 4, 5]),
];

fn list_csvs(dir: &str) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{dir}: {e}"))
        .filter_map(|e| e.ok())
        .map(|e| e.path().to_string_lossy().to_string())
        .filter(|p| p.ends_with(".csv"))
        .collect();
    v.sort();
    v
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// Fold only the power channel of every training site, with `exog` as globals, over `[0, split)`.
fn train(
    files: &[String],
    max_rows: usize,
    lookback: usize,
    horizon: usize,
    anchor: Anchor,
    exog: &[usize],
    val: bool,
) -> LinearFold {
    let mut model = LinearFold::new(lookback, horizon, anchor, PERIOD, false, exog.len());
    for p in files {
        let cols = Csv::read(p).unwrap().select(&VARS);
        let n = cols[0].len().min(max_rows);
        let hi = if val { n * 4 / 5 } else { n };
        let power = vec![cols[POWER].clone()];
        let globs: Vec<Vec<f64>> = exog.iter().map(|&i| cols[i].clone()).collect();
        let mut shard = model.empty_like();
        shard.fold(&power, &globs, 0, hi, 3);
        model.merge(&shard);
    }
    model
}

/// Validation MAE (MW) of `rd` on the held-back tail of the training sites.
fn validate(
    rd: &LinearRead,
    files: &[String],
    max_rows: usize,
    lookback: usize,
    horizon: usize,
    exog: &[usize],
) -> f64 {
    let mut out = vec![0.0; horizon];
    let mut err = Vec::new();
    for p in files.iter().step_by(6) {
        let cols = Csv::read(p).unwrap().select(&VARS);
        let power = &cols[POWER];
        let globs: Vec<Vec<f64>> = exog.iter().map(|&i| cols[i].clone()).collect();
        let n = power.len().min(max_rows);
        let mut o = (n * 4 / 5).max(lookback.max(horizon).max(2) + PERIOD);
        while o + horizon <= n {
            rd.predict(power, &globs, o, &mut out);
            let truth: Vec<Vec<f64>> = (0..horizon).map(|h| vec![power[o + h]]).collect();
            err.push(mae(
                &out.iter().map(|&x| vec![x]).collect::<Vec<_>>(),
                &truth,
            ));
            o += 197;
        }
    }
    mean(&err)
}

fn main() {
    let root = format!(
        "{}/projects/fold/castfold/bench_wtk/hourly",
        std::env::var("HOME").unwrap()
    );
    let train_files = list_csvs(&format!("{root}/train"));
    let test_files = list_csvs(&format!("{root}/test"));
    let max_rows: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(61368);

    println!("# windcast-exog — power from the weather, closed-form ridge, exogenous channels");
    println!(
        "- {} training sites, {} hold-out sites, up to {max_rows} rows each\n",
        train_files.len(),
        test_files.len()
    );

    for horizon in [24usize, 48, 72] {
        // ---- select everything on validation
        let mut best: Option<(f64, usize, Anchor, f64, &str, Vec<usize>)> = None;
        for (ename, exog) in EXOG_SETS {
            for &lb_opt in &[0usize, 168] {
                let lookback = if lb_opt == 0 { horizon } else { lb_opt };
                for anchor in [Anchor::Mean, Anchor::Seasonal] {
                    let m = train(
                        &train_files,
                        max_rows,
                        lookback,
                        horizon,
                        anchor,
                        exog,
                        true,
                    );
                    for lambda in [1e-2f64, 1.0, 10.0, 100.0] {
                        let rd = m.solve(lambda);
                        let v = validate(&rd, &train_files, max_rows, lookback, horizon, exog);
                        if best.as_ref().map_or(true, |b| v < b.0) {
                            best = Some((v, lookback, anchor, lambda, ename, exog.to_vec()));
                        }
                    }
                }
            }
        }
        let (vbest, lookback, anchor, lambda, ename, exog) = best.expect("candidate");
        println!("  [sel T={horizon}] exog={ename} L={lookback} {anchor:?} lambda={lambda} val MAE {vbest:.4}");

        // ---- refit on the FULL training range, evaluate zero-shot on the hold-out sites
        let model = train(
            &train_files,
            max_rows,
            lookback,
            horizon,
            anchor,
            &exog,
            false,
        );
        let rd = model.solve(lambda);

        let (mut pa, mut pr) = (vec![], vec![]);
        let (mut ca, mut cr) = (vec![], vec![]);
        let (mut ea, mut er) = (vec![], vec![]);
        let mut sds = Vec::new();
        let mut out = vec![0.0; horizon];
        for p in &test_files {
            let cols = Csv::read(p).unwrap().select(&VARS);
            let power = &cols[POWER];
            let globs: Vec<Vec<f64>> = exog.iter().map(|&i| cols[i].clone()).collect();
            let n = power.len().min(max_rows);
            let mu = power[..n].iter().sum::<f64>() / n as f64;
            sds.push(
                (power[..n].iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / n as f64).sqrt(),
            );
            let mut o = lookback.max(horizon).max(2) + PERIOD;
            while o + horizon <= n {
                let truth: Vec<Vec<f64>> = (0..horizon).map(|h| vec![power[o + h]]).collect();
                let last = power[o - 1];
                pa.push(mae(&vec![vec![last]; horizon], &truth));
                pr.push(rmse(&vec![vec![last]; horizon], &truth));
                let ctx = &power[o - horizon..o];
                let cm = ctx.iter().sum::<f64>() / ctx.len() as f64;
                ca.push(mae(&vec![vec![cm]; horizon], &truth));
                cr.push(rmse(&vec![vec![cm]; horizon], &truth));
                rd.predict(power, &globs, o, &mut out);
                ea.push(mae(
                    &out.iter().map(|&x| vec![x]).collect::<Vec<_>>(),
                    &truth,
                ));
                er.push(rmse(
                    &out.iter().map(|&x| vec![x]).collect::<Vec<_>>(),
                    &truth,
                ));
                o += 97;
            }
        }
        let sd = mean(&sds);
        let row = |n: &str, w: usize, a: f64, b: f64| {
            println!(
                "| {horizon} | {n} | {w} | {a:.3} | {b:.3} | {:.3} | {:.3} |",
                a / sd,
                b / sd
            )
        };
        println!("| T | model | windows | MAE (MW) | RMSE (MW) | MAE (sigma) | RMSE (sigma) |");
        println!("|---|---|---|---|---|---|---|");
        row("persistence", pa.len(), mean(&pa), mean(&pr));
        row("climatology", ca.len(), mean(&ca), mean(&cr));
        row(
            &format!("**windcast-exog [{ename}]**"),
            ea.len(),
            mean(&ea),
            mean(&er),
        );
        println!(
            "- best direct-fold (power only): T24 0.739/0.876  T48 0.809/0.961  T72 0.825/0.981\n"
        );
    }
    println!("WindFM published: MAE 0.918 sigma, RMSE 1.480 sigma (their 7 hold-out sites, 2013).");
}
