//! **windcast-linear** — WindFM's protocol answered with the closed-form ridge head.
//!
//! Three heads have now been tried on this benchmark, and the progression is the argument:
//!
//! | head | face of the primitive | avg MAE (σ) |
//! |---|---|---|
//! | [`crate::model`] autoregressive count fold | seed-fold, recursive | 0.997 |
//! | [`modelfold::cast::direct`] direct count fold | counter face, `x = B/U` per tier | 0.791 |
//! | [`modelfold::cast::linear`] ridge | `x = B/U` at the normal equations | measured here |
//!
//! `LinearFold` accumulates `XᵀX` and `XᵀY` over every training origin and solves
//! `W = (XᵀX + λI)⁻¹ XᵀY` once. Both accumulators are commutative monoids, so sites fold
//! independently and combine with `+` — the same exact merge and exact unfold the count folds have,
//! at a head that interpolates instead of backing off. A quantized model must *have seen* a context
//! to say anything about it; a linear map extrapolates from the whole lookback continuously, which
//! is what a smooth 24-to-72-hour weather signal actually wants.
//!
//! λ and the anchor are selected on **validation** — the tail of the training sites. The hold-out
//! sites are read once, at the end.

use modelfold::cast::direct::Anchor;
use modelfold::cast::linear::LinearFold;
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

/// Mean absolute error of `read` over the tail of the training sites.
fn validate(
    rd: &modelfold::cast::linear::LinearRead,
    files: &[String],
    max_rows: usize,
    horizon: usize,
) -> f64 {
    let mut out = vec![0.0; horizon];
    let mut err = Vec::new();
    for p in files.iter().step_by(6) {
        let cols = Csv::read(p).unwrap().select(&VARS);
        let power = &cols[POWER];
        let n = power.len().min(max_rows);
        let mut o = (n * 4 / 5).max(horizon.max(2) + PERIOD);
        while o + horizon <= n {
            rd.predict(power, &[], o, &mut out);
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
    // A longer lookback than the horizon is allowed here and is the one protocol deviation, so it
    // is stated: WindFM fixes lookback = horizon, and the ridge head is reported at both.
    let lookbacks: &[usize] = &[0, 168];

    println!("# windcast-linear — closed-form ridge on WindFM's protocol");
    println!(
        "- {} training sites, {} hold-out sites, up to {max_rows} hourly rows each",
        train_files.len(),
        test_files.len()
    );

    for horizon in [24usize, 48, 72] {
        let mut best: Option<(f64, f64, LinearFold, usize, Anchor)> = None;

        for &lb_opt in lookbacks {
            let lookback = if lb_opt == 0 { horizon } else { lb_opt };
            for anchor in [Anchor::Mean, Anchor::Seasonal] {
                let t0 = std::time::Instant::now();
                let mut model = LinearFold::new(lookback, horizon, anchor, PERIOD, false, 0);
                for p in &train_files {
                    let cols = Csv::read(p).unwrap().select(&VARS);
                    let n = cols[0].len().min(max_rows);
                    let mut shard = model.empty_like();
                    shard.fold(&cols, &[], 0, n * 4 / 5, 3);
                    model.merge(&shard);
                }
                let fold_s = t0.elapsed().as_secs_f64();
                for lambda in [1e-3f64, 1e-1, 1.0, 10.0, 100.0] {
                    let rd = model.solve(lambda);
                    let v = validate(&rd, &train_files, max_rows, horizon);
                    if best.as_ref().map_or(true, |b| v < b.0) {
                        best = Some((v, lambda, model.empty_like(), lookback, anchor));
                        // keep the fold itself by re-solving below; empty_like is a cheap placeholder
                    }
                }
                println!("  [val T={horizon}] L={lookback} {anchor:?}: best {:.4} MW (fold {fold_s:.1}s, {} rows)", best.as_ref().unwrap().0, model.rows());
                // hold the winning fold
                if best
                    .as_ref()
                    .map(|b| b.3 == lookback && b.4 == anchor)
                    .unwrap_or(false)
                {
                    let (v, l, _, lb, a) = best.take().unwrap();
                    best = Some((v, l, model, lb, a));
                }
            }
        }

        let (vbest, lambda, model, lookback, anchor) = best.expect("a candidate");
        let rd = model.solve(lambda);
        println!("  [sel T={horizon}] L={lookback} {anchor:?} lambda={lambda} val MAE {vbest:.4}, {} params, {:.2} MB", rd.params(), rd.size_bytes() as f64 / 1.048_576e6);

        let (mut pa, mut pr) = (vec![], vec![]);
        let (mut ca, mut cr) = (vec![], vec![]);
        let (mut la, mut lr) = (vec![], vec![]);
        let mut sds = Vec::new();
        let mut out = vec![0.0; horizon];

        for p in &test_files {
            let cols = Csv::read(p).unwrap().select(&VARS);
            let power = &cols[POWER];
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
                rd.predict(power, &[], o, &mut out);
                let pv: Vec<Vec<f64>> = out.iter().map(|&x| vec![x]).collect();
                la.push(mae(&pv, &truth));
                lr.push(rmse(&pv, &truth));
                o += 97;
            }
        }
        let sd = mean(&sds);
        let row = |n: &str, w: usize, a: f64, b: f64| {
            println!(
                "| {horizon} | {n} | {w} | {a:.3} | {b:.3} | {:.3} | {:.3} |",
                a / sd,
                b / sd
            );
        };
        println!("| T | model | windows | MAE (MW) | RMSE (MW) | MAE (sigma) | RMSE (sigma) |");
        println!("|---|---|---|---|---|---|---|");
        row("persistence (last hour)", pa.len(), mean(&pa), mean(&pr));
        row(
            "climatology (lookback mean)",
            ca.len(),
            mean(&ca),
            mean(&cr),
        );
        row(
            &format!("**windcast-linear [L{lookback} {anchor:?} lam{lambda}]**"),
            la.len(),
            mean(&la),
            mean(&lr),
        );
    }
    println!(
        "\nWindFM published: MAE 0.918 sigma, RMSE 1.480 sigma (their 7 hold-out sites, 2013)."
    );
}
