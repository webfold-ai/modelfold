//! **windcast-direct-exog** — the two winning ideas together: the direct count fold's per-instance
//! anchor, conditioned on the physical driver.
//!
//! The progression on this benchmark, each step a face of the same primitive:
//!
//! | head | idea | avg MAE (σ) |
//! |---|---|---|
//! | autoregressive count fold | recursive, unigram floor | 0.997 |
//! | direct count fold (power only) | per-instance anchor + backoff | 0.791 |
//! | ridge + exogenous weather | `x=B/U` at the normal equations, wind/density/temp/pres | 0.747 |
//! | **direct fold + wind-speed global** | both: per-instance anchor AND the turbine-curve driver | measured here |
//!
//! [`DirectFold`]'s tier-2 key is a **cross-channel global**: the quantized current value of an
//! exogenous series, relative to its own lookback. Passing **wind speed** there makes tier 2 read
//! *"at this horizon and phase, when the wind is in this bin, the power is…"* — the turbine curve,
//! learned empirically per horizon, with no turbine model. It is causal: only `o−1` is read.
//!
//! The anchor stays per-instance (this window's own mean), so site identity cancels before anything
//! accumulates — the reason the direct fold beat the shared-slope ridge on power-only. Adding the
//! global keeps that and adds the physics. `global`, `depth`, `α`, anchor and period are selected on
//! **validation** (the tail of the training sites); the hold-out sites are read once.

use modelfold::cast::direct::{Anchor, Config, DirectFold};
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
const WIND: usize = 0;
const PERIOD: usize = 24;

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

/// Fold power (target) with wind speed (global) across every training site into one model.
fn train(files: &[String], max_rows: usize, cfg: Config, val: bool) -> DirectFold {
    let first = Csv::read(&files[0]).unwrap().select(&VARS);
    let n0 = first[0].len().min(max_rows);
    let hi0 = if val { n0 * 4 / 5 } else { n0 };
    let mut model = DirectFold::new(&[first[POWER].clone()], (0, hi0), cfg);
    model.fold(&[first[POWER].clone()], Some(&first[WIND]), 0, hi0, 3);
    for p in &files[1..] {
        let cols = Csv::read(p).unwrap().select(&VARS);
        let n = cols[0].len().min(max_rows);
        let hi = if val { n * 4 / 5 } else { n };
        let mut shard = model.empty_like();
        shard.fold(&[cols[POWER].clone()], Some(&cols[WIND]), 0, hi, 3);
        model.merge(shard);
    }
    model
}

/// Validation MAE (MW) at a borrowed `(depth, α)` read.
fn validate(
    rd: &modelfold::cast::direct::DirectRead,
    files: &[String],
    max_rows: usize,
    horizon: usize,
) -> f64 {
    let mut out = vec![0.0; horizon];
    let mut err = Vec::new();
    for p in files.iter().step_by(6) {
        let cols = Csv::read(p).unwrap().select(&VARS);
        let power = &cols[POWER];
        let wind = &cols[WIND];
        let n = power.len().min(max_rows);
        let mut o = (n * 4 / 5).max(horizon.max(2) + PERIOD);
        while o + horizon <= n {
            rd.predict(power, Some(wind), o, &mut out);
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

    println!("# windcast-direct-exog — direct count fold, conditioned on wind speed (the turbine driver)");
    println!(
        "- {} training sites, {} hold-out sites, up to {max_rows} rows each\n",
        train_files.len(),
        test_files.len()
    );

    for horizon in [24usize, 48, 72] {
        // structural knobs need a refold; (depth, α) are a borrowed read swept for free
        let structural = [
            (Anchor::Mean, 1usize, true, "mean/p1/g"),
            (Anchor::Mean, PERIOD, true, "mean/p24/g"),
            (Anchor::Seasonal, PERIOD, true, "seasonal/p24/g"),
            (Anchor::Mean, 1usize, false, "mean/p1/no-g"),
        ];
        let mut best: Option<(f64, usize, f64, Config)> = None;
        let mut winner: Option<DirectFold> = None;

        for (anchor, period, global, _name) in structural {
            let cfg = Config {
                anchor,
                lookback: horizon,
                horizon,
                period,
                depth: 3,
                alpha: 8.0,
                levels: 16,
                scale: false,
                global,
            };
            let model = train(&train_files, max_rows, cfg, true);
            let mut improved = false;
            for depth in [0usize, 1, 2, 3] {
                for alpha in [4.0f64, 16.0, 64.0, 256.0] {
                    let v = validate(&model.read(depth, alpha), &train_files, max_rows, horizon);
                    if best.as_ref().map_or(true, |b| v < b.0) {
                        best = Some((v, depth, alpha, cfg));
                        improved = true;
                    }
                }
            }
            if improved {
                winner = Some(model);
            }
        }

        let (vbest, depth, alpha, cfg) = best.expect("candidate");
        // refit the winning structure on the FULL training range
        let model = train(&train_files, max_rows, cfg, false);
        let _ = winner;
        let rd = model.read(depth, alpha);
        let gtag = if cfg.global { "wind" } else { "none" };
        println!("  [sel T={horizon}] {:?}/p{} global={gtag} depth={depth} alpha={alpha} val MAE {vbest:.4}, {:.2} MB", cfg.anchor, cfg.period, model.size_bytes() as f64 / 1.048_576e6);

        let (mut pa, mut pr) = (vec![], vec![]);
        let (mut ca, mut cr) = (vec![], vec![]);
        let (mut da, mut dr) = (vec![], vec![]);
        let mut sds = Vec::new();
        let mut out = vec![0.0; horizon];
        for p in &test_files {
            let cols = Csv::read(p).unwrap().select(&VARS);
            let power = &cols[POWER];
            let wind = &cols[WIND];
            let n = power.len().min(max_rows);
            let mu = power[..n].iter().sum::<f64>() / n as f64;
            sds.push(
                (power[..n].iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / n as f64).sqrt(),
            );
            let mut o = horizon.max(2) + PERIOD;
            while o + horizon <= n {
                let truth: Vec<Vec<f64>> = (0..horizon).map(|h| vec![power[o + h]]).collect();
                let last = power[o - 1];
                pa.push(mae(&vec![vec![last]; horizon], &truth));
                pr.push(rmse(&vec![vec![last]; horizon], &truth));
                let ctx = &power[o - horizon..o];
                let cm = ctx.iter().sum::<f64>() / ctx.len() as f64;
                ca.push(mae(&vec![vec![cm]; horizon], &truth));
                cr.push(rmse(&vec![vec![cm]; horizon], &truth));
                rd.predict(power, Some(wind), o, &mut out);
                da.push(mae(
                    &out.iter().map(|&x| vec![x]).collect::<Vec<_>>(),
                    &truth,
                ));
                dr.push(rmse(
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
            &format!("**windcast-direct-exog [{gtag}]**"),
            da.len(),
            mean(&da),
            mean(&dr),
        );
        println!();
    }
    println!("WindFM published: MAE 0.918 sigma, RMSE 1.480 sigma (their 7 hold-out sites, 2013).");
}
