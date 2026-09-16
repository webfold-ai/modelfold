//! **windcast, direct** — WindFM's protocol answered with [`modelfold::cast::direct`] instead of the
//! autoregressive count fold.
//!
//! The autoregressive head was the wrong face of the primitive for this task, and the measurements
//! said so plainly: at T=72 it scored 1.158 σ MAE against climatology's 0.863, and *got worse* as
//! the corpus grew from 1 to 7 years (1.020 → 1.158). Two defects, one cause.
//!
//! * **Rollout compounds.** Emitting 72 steps autoregressively carries every step's error into the
//!   next context. A direct head reads horizon offset `h` from a table in one lookup chain, so step
//!   72 costs what step 1 costs and inherits none of its error.
//! * **Its fallback was noise.** When an AR context went unseen, Kneser–Ney backed off toward the
//!   unigram distribution — a forecast nobody would choose. [`DirectFold`] accumulates the residual
//!   from an **anchor** (seasonal-naive or the lookback mean) under a nested key chain, so an empty
//!   tier contributes `n = 0` and the estimate falls back one rung coarser. The floor of that chain
//!   is *seasonal-naive* or *climatology* — the exact baselines that had been beating us. They are
//!   inside the model now rather than opposite it.
//!
//! Wind's seasonal period is the diurnal cycle: `period = 24` at hourly resolution.
//!
//! Everything else follows WindFM's published protocol (arXiv 2509.06311 §IV-B): hourly, **lookback
//! = horizon**, T ∈ {24, 48, 72}, scored on power, evaluated on sites held entirely out of the fold.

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
/// Power is index 2 of [`VARS`] — the only channel scored.
const POWER: usize = 2;
/// Hourly data, so the diurnal cycle is 24 samples.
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

    println!("# windcast-direct — DirectFold on WindFM's protocol");
    println!("- {} training sites, {} hold-out sites, up to {max_rows} hourly rows each, period {PERIOD}", train_files.len(), test_files.len());

    for horizon in [24usize, 48, 72] {
        // Anchor and period are SELECTED ON VALIDATION, never on test — the module's own
        // instruction, which the first run ignored by hardcoding Seasonal. Validation is the tail
        // of the TRAINING sites; the hold-out sites are touched only once, at the end.
        let candidates = [
            (Anchor::Mean, 1usize, "mean/p1"),
            (Anchor::Mean, PERIOD, "mean/p24"),
            (Anchor::Seasonal, PERIOD, "seasonal/p24"),
        ];
        let mut best: Option<(f64, usize, f64, usize, &str)> = None;
        let mut folds: Vec<DirectFold> = Vec::new();

        for (ci, (anchor, period, name)) in candidates.iter().enumerate() {
            let cfg = Config {
                anchor: *anchor,
                lookback: horizon,
                horizon,
                period: *period,
                depth: 3,
                alpha: 8.0,
                levels: 16,
                scale: false,
                global: false,
            };
            let t0 = std::time::Instant::now();
            let first = Csv::read(&train_files[0]).unwrap().select(&VARS);
            let n0 = first[0].len().min(max_rows);
            let vsplit = n0 * 4 / 5;
            let mut model = DirectFold::new(&first, (0, vsplit), cfg);
            model.fold(&first, None, 0, vsplit, 3);
            for p in &train_files[1..] {
                let cols = Csv::read(p).unwrap().select(&VARS);
                let n = cols[0].len().min(max_rows);
                let mut shard = model.empty_like();
                shard.fold(&cols, None, 0, n * 4 / 5, 3);
                model.merge(shard);
            }
            let fold_s = t0.elapsed().as_secs_f64();

            // depth and alpha are a BORROWED read of the same fold, so the whole shrinkage grid is
            // swept without refolding. depth 0 emits the anchor untouched — climatology itself —
            // so the baseline is a candidate in the sweep, not a rival outside it. Validation can
            // therefore never select something worse than the anchor.
            let mut out = vec![0.0; horizon];
            for depth in [0usize, 1, 2, 3] {
                for alpha in [4.0f64, 16.0, 64.0, 256.0] {
                    let rd = model.read(depth, alpha);
                    let mut verr = Vec::new();
                    for p in train_files.iter().step_by(6) {
                        let cols = Csv::read(p).unwrap().select(&VARS);
                        let power = &cols[POWER];
                        let n = power.len().min(max_rows);
                        let mut o = (n * 4 / 5).max(horizon.max(2) + PERIOD);
                        while o + horizon <= n {
                            rd.predict(power, None, o, &mut out);
                            let truth: Vec<Vec<f64>> =
                                (0..horizon).map(|h| vec![power[o + h]]).collect();
                            verr.push(mae(
                                &out.iter().map(|&x| vec![x]).collect::<Vec<_>>(),
                                &truth,
                            ));
                            o += 197;
                        }
                    }
                    let v = mean(&verr);
                    if best.as_ref().map_or(true, |b| v < b.0) {
                        best = Some((v, depth, alpha, ci, *name));
                    }
                }
            }
            folds.push(model);
            println!(
                "  [val T={horizon}] {name}: best so far MAE {:.4} MW (fold {fold_s:.1}s)",
                best.as_ref().unwrap().0
            );
        }

        let (vbest, depth, alpha, ci, name) = best.expect("a candidate");
        let model = &folds[ci];
        println!("  [sel T={horizon}] {name} depth={depth} alpha={alpha} val MAE {vbest:.4}");
        let mb = model.size_bytes() as f64 / 1.048_576e6;
        let rd = model.read(depth, alpha);

        let (mut pa, mut pr) = (vec![], vec![]);
        let (mut ca, mut cr) = (vec![], vec![]);
        let (mut da, mut dr) = (vec![], vec![]);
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
            let floor = horizon.max(2) + PERIOD;
            let mut o = floor;
            while o + horizon <= n {
                let truth: Vec<Vec<f64>> = (0..horizon).map(|h| vec![power[o + h]]).collect();
                let last = power[o - 1];
                pa.push(mae(&vec![vec![last]; horizon], &truth));
                pr.push(rmse(&vec![vec![last]; horizon], &truth));
                let ctx = &power[o - horizon..o];
                let cm = ctx.iter().sum::<f64>() / ctx.len() as f64;
                ca.push(mae(&vec![vec![cm]; horizon], &truth));
                cr.push(rmse(&vec![vec![cm]; horizon], &truth));
                rd.predict(power, None, o, &mut out);
                let pv: Vec<Vec<f64>> = out.iter().map(|&x| vec![x]).collect();
                da.push(mae(&pv, &truth));
                dr.push(rmse(&pv, &truth));
                o += 97;
            }
        }
        let sd = mean(&sds);
        let row = |n: &str, w: usize, a: f64, b: f64, m: &str| {
            println!(
                "| {horizon} | {n} | {w} | {a:.3} | {b:.3} | {:.3} | {:.3} | {m} |",
                a / sd,
                b / sd
            );
        };
        println!(
            "| T | model | windows | MAE (MW) | RMSE (MW) | MAE (sigma) | RMSE (sigma) | MB |"
        );
        println!("|---|---|---|---|---|---|---|---|");
        row(
            "persistence (last hour)",
            pa.len(),
            mean(&pa),
            mean(&pr),
            "0",
        );
        row(
            "climatology (lookback mean)",
            ca.len(),
            mean(&ca),
            mean(&cr),
            "0",
        );
        row(
            &format!("**windcast-direct [{name} d{depth} a{alpha:.0}]**"),
            da.len(),
            mean(&da),
            mean(&dr),
            &format!("{mb:.1}"),
        );
    }
    println!("\nWindFM published (7 hold-out WIND Toolkit sites, 2013): MAE 0.918 sigma, RMSE 1.480 sigma.");
    println!("Same dataset and protocol; different sites and year — a reference band, not a paired comparison.");
}
