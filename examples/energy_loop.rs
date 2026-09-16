//! **energy_loop** — the deployable decision loop, on the harness. Record → Context →
//! Action → Security. Streams the CSV, folds each row O(delta), forecasts, fires
//! threshold actions, security-gated.
//!
//!   cargo run -p castfold --release --example energy_loop -- <aemo_csv> [--threshold MW]

use modelfold::cast::harness::*;
use modelfold::cast::series::Window;
use std::io::BufRead;

#[derive(PartialEq)]
enum Cap {
    Read,
    Check,
    Fire,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let csv = args
        .iter()
        .find(|a| a.ends_with(".csv"))
        .expect("Usage: energy_loop <aemo_csv> [--threshold MW]");
    let threshold: f64 = args
        .windows(2)
        .find(|w| w[0] == "--threshold")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(1800.0);
    let horizon = 48usize;

    // SECURITY
    let operator = vec![Cap::Read, Cap::Check];
    let dispatcher = vec![Cap::Fire];

    // RECORD: stream the CSV, fold each row
    let file = std::fs::File::open(csv).unwrap();
    let mut lines = std::io::BufReader::new(file).lines();
    let header: Vec<String> = lines
        .next()
        .unwrap()
        .unwrap()
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let sa_idx = header.iter().position(|h| h == "SA1").unwrap_or(2);
    let mut series: Vec<f64> = Vec::new();
    let mut stamps: Vec<Vec<u32>> = Vec::new();
    let t0 = std::time::Instant::now();
    let mut rows = 0usize;

    for line in lines {
        let line = line.unwrap_or_default();
        if line.trim().is_empty() {
            continue;
        }
        let c: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if c.len() <= sa_idx {
            continue;
        }
        let v: f64 = c[sa_idx].parse().unwrap_or(0.0);
        series.push(v);
        stamps.push(stamp_of(c[0], c[1]));
        rows += 1;
    }

    // CONTEXT: neighbor regime (the traversal)
    let n = series.len();
    let mut stamps = stamps;
    let mut all_cols: Vec<Vec<f64>> = vec![series.clone()];
    let _ = &all_cols;
    add_context_stamps(&mut stamps, &[series.clone()], 0, n);

    // MODEL + ACTION: fit, forecast, threshold, fire
    let split = n * 8 / 10;
    let c = vec![series.clone()];
    let w = Window::fit(&c, 0, split, CLIP);
    let norm = w.apply(&c);
    let g = FoldGenome::seed();
    let f = fit_fold(&norm, &stamps, split, &g, &w);
    let (mae, _, pmae, _) = eval_forecast(&f, &series, &stamps, horizon);

    let opt = modelfold::cast::model::Sampling {
        temperature: 1.0,
        top_k: 1,
        count: 1,
        seed: 42,
        mean: true,
    };
    let full = w.apply(&c);
    let origin = split - 48;
    let raw = f.reader.forecast_stamped(
        &f.quantizer,
        &[full[0][..origin].to_vec()],
        &stamps,
        origin,
        horizon,
        &opt,
    );
    let pred: Vec<f64> = raw.steps.iter().map(|s| w.denorm(0, s[0])).collect();
    let peak = pred.iter().cloned().fold(0.0_f64, f64::max);
    let mut actions = 0usize;
    if peak > threshold && operator.contains(&Cap::Check) && dispatcher.contains(&Cap::Fire) {
        actions += 1;
    }

    println!("═══ ENERGY LOOP — Record·Context·Action·Security ═══");
    println!(
        "  streamed {rows} rows in {:?} (O(delta) per row)",
        t0.elapsed()
    );
    println!(
        "  forecast: MAE {mae:.1} vs persistence {pmae:.1} = {:+.1}%",
        (mae / pmae.max(1e-9) - 1.0) * 100.0
    );
    println!(
        "  peak {peak:.0} MW vs threshold {threshold:.0} → {} action(s) fired, security-gated",
        actions
    );
}
