//! Diagnostic: what gain does the calibration actually fit, and does it improve error in sample?
//!
//! The sweep says calibration makes forecasts worse, which contradicts the least-squares-through-
//! the-origin guarantee (`Σ(a − g·p)² ≤ Σ a²`). Either the gains are not what the fit intends or
//! the guarantee is being applied to a different quantity than the one scored. This prints both.

use modelfold::cast::metrics::{mse, persistence, truth_window};
use modelfold::cast::model::{Calib, CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;

const FEATURES: [&str; 6] = ["open", "high", "low", "close", "volume", "amount"];

fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    let input = Csv::read(&format!("{dir}/regression_input.csv")).unwrap();
    let cols = input.select(&FEATURES);
    let (ctx, horizon) = (512usize, 30usize);
    let opt = Sampling {
        mean: true,
        ..Sampling::default()
    };

    let idx = 1024usize;
    let prefix: Vec<Vec<f64>> = cols.iter().map(|c| c[..idx].to_vec()).collect();
    let w = Window::fit(&prefix, idx - ctx, ctx, 5.0);
    let norm = w.apply(&prefix);
    let train: Vec<Vec<f64>> = norm.iter().map(|c| c[idx - ctx..].to_vec()).collect();

    let q = Quantizer::fit(&train, 32, 8, 12, Coding::Delta);
    let mut m = CastFold::new(&q, 3);
    m.fold(&q, &train);
    let r = m.reader();

    let insample = r.calibrate(&q, &train, 4, train[0].len(), horizon, 8, &opt);
    println!(
        "IN-SAMPLE fit (memorized) mean gain h0/h29: {:+.4} / {:+.4}",
        insample.mean_gain()[0],
        insample.mean_gain()[horizon - 1]
    );

    let calib = m.calibrate_loo(&q, &train, 4, train[0].len(), horizon, 8, 64, &opt);
    let r = m.reader();
    let g = calib.mean_gain();
    println!("\nLEAVE-ONE-OUT fitted mean gain by horizon step:");
    for (h, v) in g.iter().enumerate() {
        if h < 5 || h == horizon - 1 {
            println!(
                "  h={h:2}  gain={v:+.4}   (per-var: {:?})",
                calib.gain[h]
                    .iter()
                    .map(|x| (x * 1000.0).round() / 1000.0)
                    .collect::<Vec<_>>()
            );
        }
    }

    // in-sample check: does applying the gain reduce error on the very windows it was fit on?
    let (mut raw_e, mut cal_e, mut per_e, mut n) = (0.0, 0.0, 0.0, 0usize);
    let mut o = 4usize;
    while o + horizon <= train[0].len() {
        let mut f = r.rollout(&q, &train, o, horizon, &opt, opt.seed);
        let anchor: Vec<f64> = (0..q.dims()).map(|v| train[v][o - 1]).collect();
        let truth = truth_window(&train, o, horizon);
        raw_e += mse(&f.steps, &truth);
        per_e += mse(&persistence(&train, o, horizon), &truth);
        calib.apply(&mut f, &anchor);
        cal_e += mse(&f.steps, &truth);
        n += 1;
        o += 8;
    }
    println!("\nIN-SAMPLE over {n} training origins (normalized units):");
    println!("  raw         {:.6}", raw_e / n as f64);
    println!("  calibrated  {:.6}", cal_e / n as f64);
    println!("  persistence {:.6}", per_e / n as f64);

    // out-of-sample: the actual forecast
    let mut f = r.rollout(&q, &norm, idx, horizon, &opt, opt.seed);
    let anchor: Vec<f64> = (0..q.dims()).map(|v| norm[v][idx - 1]).collect();
    let truth_raw = truth_window(&cols, idx, horizon);
    let denorm = |f: &modelfold::cast::model::Forecast| -> Vec<Vec<f64>> {
        f.steps
            .iter()
            .map(|s| s.iter().enumerate().map(|(v, &z)| w.denorm(v, z)).collect())
            .collect()
    };
    let raw_out = denorm(&f);
    calib.apply(&mut f, &anchor);
    let cal_out = denorm(&f);
    let sc = |m: &[Vec<f64>]| -> Vec<Vec<f64>> { m.iter().map(|r| r[..4].to_vec()).collect() };
    println!("\nOUT-OF-SAMPLE at origin {idx} (raw price units, OHLC):");
    println!("  raw         {:.6}", mse(&sc(&raw_out), &sc(&truth_raw)));
    println!("  calibrated  {:.6}", mse(&sc(&cal_out), &sc(&truth_raw)));
    println!(
        "  persistence {:.6}",
        mse(&sc(&persistence(&cols, idx, horizon)), &sc(&truth_raw))
    );
    let _ = Calib::identity(horizon, q.dims());
}
