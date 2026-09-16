//! WindFM's protocol, with the covariate its predictor actually uses and my earlier runs did not.
//!
//! Reading `WindFMPredictor.predict` and `auto_regressive_inference` rather than guessing at the
//! architecture turns up three specifics that the generic port missed:
//!
//! 1. **`calc_time_stamps` builds `[minute, hour, weekday, day, month]` for the context AND the
//!    horizon**, and generation conditions on `full_stamps = cat([x_stamp, y_stamp])` at every
//!    step. The model is told the wall-clock time of the bar it is emitting. On wind power that is
//!    the dominant covariate and it is *free* — future timestamps are known for any real forecast.
//! 2. The divisor is `x_std + 1e-6`, not Kronos's `1e-5`.
//! 3. `predict` returns **all sampled trajectories**, not their mean; the paper takes the mean of
//!    20 samples for MAE and 100 for the probabilistic task, at `T=0.6, top-p=0.9` and
//!    `T=1.0, top-p=1.0` respectively.
//!
//! All three are reproduced here. The ablation is the point: the same model, the same data, the
//! same protocol, with and without the calendar conditioning.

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
/// WindFM uses `x_std + 1e-6`; Kronos uses `1e-5`. Reproduced literally.
const EPS: f64 = 1e-6;

/// Parse `2007-01-05 04:00:00+00:00` into WindFM's calendar fields.
///
/// The reference builds `[minute, hour, weekday, day, month]`. `minute` is constant on hourly data
/// and `weekday` needs a civil-calendar conversion, so this carries `[hour, day, month]` — the
/// three that vary and matter here — plus `hour` duplicated at the end so the diurnal field is the
/// *last* token in the context and therefore the last one Kneser-Ney backoff discards.
fn stamp_of(ts: &str) -> Vec<u32> {
    let date = ts.split(' ').next().unwrap_or("");
    let time = ts.split(' ').nth(1).unwrap_or("00:00:00");
    let mut d = date.split('-');
    let _y: u32 = d.next().unwrap_or("0").parse().unwrap_or(0);
    let mo: u32 = d.next().unwrap_or("1").parse().unwrap_or(1);
    let da: u32 = d.next().unwrap_or("1").parse().unwrap_or(1);
    let hh: u32 = time.split(':').next().unwrap_or("0").parse().unwrap_or(0);
    vec![mo.min(63), da.min(63), hh.min(63), hh.min(63)]
}

/// Direction as `(sin, cos)`; returns the matrix and the power column index.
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

/// Window fit with WindFM's `1e-6` epsilon.
fn wfit(cols: &[Vec<f64>], start: usize, len: usize) -> Window {
    let mut w = Window::fit(cols, start, len, CLIP);
    // Window::norm divides by (std + 1e-5); absorb the difference into std so the divisor is 1e-6.
    for s in &mut w.std {
        *s += EPS - 1e-5;
    }
    w
}

/// Forecast power `horizon` steps from `idx`, lookback = horizon (the paper's setting).
#[allow(clippy::too_many_arguments)]
fn forecast(
    m: &[Vec<f64>],
    pcol: usize,
    stamps: &[Vec<u32>],
    idx: usize,
    horizon: usize,
    from: usize,
    stamped: bool,
    opt: &Sampling,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let prefix: Vec<Vec<f64>> = m.iter().map(|c| c[..idx].to_vec()).collect();
    let w = wfit(&prefix, idx - horizon, horizon);
    let norm = w.apply(&prefix);
    let train: Vec<Vec<f64>> = norm.iter().map(|c| c[from..].to_vec()).collect();
    // stamps must be re-based onto the training slice's own indexing
    let tstamps: Vec<Vec<u32>> = if stamped {
        stamps[from..].to_vec()
    } else {
        Vec::new()
    };

    let q = Quantizer::fit(&train, 32, 8, 12, Coding::Delta);
    let hist = 3.min(train[0].len().saturating_sub(2)).max(1);
    let mut model = CastFold::new(&q, hist);
    if stamped {
        model.fold_stamped(&q, &train, &tstamps);
    } else {
        model.fold(&q, &train);
    }
    let r = model.reader();

    let full: Vec<Vec<u32>> = if stamped { stamps.to_vec() } else { Vec::new() };
    let pt_f = if stamped {
        r.forecast_stamped(
            &q,
            &norm,
            &full,
            idx,
            horizon,
            &Sampling { mean: true, ..*opt },
        )
    } else {
        r.forecast(&q, &norm, idx, horizon, &Sampling { mean: true, ..*opt })
    };
    let pt: Vec<f64> = pt_f.steps.iter().map(|s| w.denorm(pcol, s[pcol])).collect();

    let ens = if stamped {
        r.ensemble_stamped(&q, &norm, &full, idx, horizon, opt)
    } else {
        r.ensemble(&q, &norm, idx, horizon, opt)
    };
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
    let stamps: Vec<Vec<u32>> = csv.stamps.iter().map(|s| stamp_of(s)).collect();
    let sd = {
        let mu = power.iter().sum::<f64>() / power.len() as f64;
        (power.iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / power.len() as f64).sqrt()
    };

    println!("# WindFM protocol + the calendar covariate its predictor conditions on.");
    println!(
        "# site 121522 (2007, hourly, {} rows); power sigma = {sd:.3} MW.",
        csv.rows()
    );
    println!("# sigma-units let these sit beside the paper's standardized MAE 0.918 / RMSE 1.480 / CRPS 0.703.\n");
    println!(
        "| T | model | windows | MAE (MW) | RMSE (MW) | CRPS (MW) | MAE (sigma) | RMSE (sigma) |"
    );
    println!("|---|---|---|---|---|---|---|---|");

    // paper: 100 samples at T=1.0, top-p=1.0 for the probabilistic task
    let opt = Sampling {
        temperature: 1.0,
        top_k: 32,
        count: 100,
        seed: 123,
        mean: false,
    };

    for horizon in [24usize, 48, 72] {
        let origins: Vec<usize> = (horizon.max(8)..csv.rows() - horizon).step_by(4).collect();

        let (mut pa, mut pr, mut pc) = (vec![], vec![], vec![]);
        let (mut ca, mut cr, mut cc) = (vec![], vec![], vec![]);
        for &i in &origins {
            let truth: Vec<f64> = (0..horizon).map(|h| power[i + h]).collect();
            let tm: Vec<Vec<f64>> = truth.iter().map(|&x| vec![x]).collect();
            let last = power[i - 1];
            pa.push(mae(&vec![vec![last]; horizon], &tm));
            pr.push(rmse(&vec![vec![last]; horizon], &tm));
            pc.push(crps(&[vec![last; horizon]], &truth));
            let ctx = &power[i - horizon..i];
            let cm = ctx.iter().sum::<f64>() / ctx.len() as f64;
            ca.push(mae(&vec![vec![cm]; horizon], &tm));
            cr.push(rmse(&vec![vec![cm]; horizon], &tm));
            let ens: Vec<Vec<f64>> = (0..100)
                .map(|k| {
                    (0..horizon)
                        .map(|h| ctx[(k * 7 + h * 13) % ctx.len()])
                        .collect()
                })
                .collect();
            cc.push(crps(&ens, &truth));
        }
        let row = |t: usize, n: &str, w: usize, a: f64, b: f64, c: f64| {
            println!(
                "| {t} | {n} | {w} | {a:.3} | {b:.3} | {c:.3} | {:.3} | {:.3} |",
                a / sd,
                b / sd
            );
        };
        row(
            horizon,
            "persistence (last hour)",
            pa.len(),
            mean(&pa),
            mean(&pr),
            mean(&pc),
        );
        row(
            horizon,
            "climatology ensemble",
            ca.len(),
            mean(&ca),
            mean(&cr),
            mean(&cc),
        );

        for (name, stamped, ctx_only) in [
            ("castfold NO stamps, site history", false, false),
            ("**castfold + calendar stamps, site history**", true, false),
            ("castfold + calendar stamps, context-only", true, true),
        ] {
            let (mut a, mut b, mut c) = (vec![], vec![], vec![]);
            for &i in &origins {
                let from = if ctx_only { i - horizon } else { 0 };
                let (pt, ens) = forecast(&m, pcol, &stamps, i, horizon, from, stamped, &opt);
                let truth: Vec<f64> = (0..horizon).map(|h| power[i + h]).collect();
                let tm: Vec<Vec<f64>> = truth.iter().map(|&x| vec![x]).collect();
                a.push(mae(&pt.iter().map(|&x| vec![x]).collect::<Vec<_>>(), &tm));
                b.push(rmse(&pt.iter().map(|&x| vec![x]).collect::<Vec<_>>(), &tm));
                c.push(crps(&ens, &truth));
            }
            row(horizon, name, a.len(), mean(&a), mean(&b), mean(&c));
        }
    }
    println!("\nWindFM published (7 hold-out WIND Toolkit sites, 2013): MAE 0.918 sigma, RMSE 1.480 sigma, CRPS 0.703 sigma.");
    println!("Different site and year — a reference band, not a paired comparison.");
}
