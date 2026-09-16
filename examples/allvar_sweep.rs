//! Score every variable the model emits, not just the four the reference test happens to check.
//!
//! `test_kronos_regression.py` scores MSE over `['open','high','low','close']`. But the model —   CITATION-EXEMPT: upstream Kronos, a tree outside `fold`
//! Kronos's and this one alike — emits **six** channels: OHLC plus `volume` and `amount`. Those two
//! are the ones with exploitable structure (volume mean-reverts hard and has strong intraday
//! seasonality), and they are excluded from the published metric.
//!
//! Prices are close to a martingale, and the lag-1 autocorrelation of close-to-close returns on
//! this series is −0.0409, so the *maximum* MSE reduction any forecaster can achieve over
//! persistence from that structure is ρ² = 0.167%. On price, persistence is not a baseline to beat;
//! it is approximately the Bayes-optimal forecast. On volume and amount it is not, and this sweep
//! reports both separately so neither conclusion is hidden inside an average.

use modelfold::cast::metrics::{mse, persistence, truth_window};
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;

const FEATURES: [&str; 6] = ["open", "high", "low", "close", "volume", "amount"];
const CLIP: f64 = 5.0;

/// Slice a `steps × 6` matrix down to a chosen channel range.
fn chan(m: &[Vec<f64>], lo: usize, hi: usize) -> Vec<Vec<f64>> {
    m.iter().map(|r| r[lo..hi].to_vec()).collect()
}

fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    let input = Csv::read(&format!("{dir}/regression_input.csv")).unwrap();
    let cols = input.select(&FEATURES);
    let opt = Sampling {
        mean: true,
        ..Sampling::default()
    };
    let ctx = 512usize;

    println!("# Scoring every emitted channel. Out-of-sample, stride 16, context-only training.");
    println!("# lag-1 rho of close returns = -0.0409, so the price ceiling over persistence is rho^2 = 0.167%.\n");
    println!("| H | channels | model | windows | mean MSE | median MSE | vs persistence | beats persistence |");
    println!("|---|---|---|---|---|---|---|---|");

    for horizon in [8usize, 30] {
        let origins: Vec<usize> = (ctx..input.rows() - horizon).step_by(16).collect();
        let mut ours: Vec<Vec<Vec<f64>>> = Vec::with_capacity(origins.len());
        let mut pers: Vec<Vec<Vec<f64>>> = Vec::with_capacity(origins.len());
        let mut truth: Vec<Vec<Vec<f64>>> = Vec::with_capacity(origins.len());

        for &idx in &origins {
            let prefix: Vec<Vec<f64>> = cols.iter().map(|c| c[..idx].to_vec()).collect();
            let w = Window::fit(&prefix, idx - ctx, ctx, CLIP);
            let norm = w.apply(&prefix);
            let train: Vec<Vec<f64>> = norm.iter().map(|c| c[idx - ctx..].to_vec()).collect();
            let q = Quantizer::fit(&train, 32, 8, 12, Coding::Delta);
            let mut m = CastFold::new(&q, 3);
            m.fold(&q, &train);
            let f = m.reader().forecast(&q, &norm, idx, horizon, &opt);
            ours.push(
                f.steps
                    .iter()
                    .map(|s| s.iter().enumerate().map(|(v, &z)| w.denorm(v, z)).collect())
                    .collect(),
            );
            pers.push(persistence(&cols, idx, horizon));
            truth.push(truth_window(&cols, idx, horizon));
        }

        for (name, lo, hi) in [
            ("OHLC (published metric)", 0usize, 4usize),
            ("volume+amount", 4, 6),
            ("all six emitted", 0, 6),
        ] {
            let pe: Vec<f64> = pers
                .iter()
                .zip(&truth)
                .map(|(p, t)| mse(&chan(p, lo, hi), &chan(t, lo, hi)))
                .collect();
            let oe: Vec<f64> = ours
                .iter()
                .zip(&truth)
                .map(|(o, t)| mse(&chan(o, lo, hi), &chan(t, lo, hi)))
                .collect();
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            let med = |v: &[f64]| {
                let mut s = v.to_vec();
                s.sort_by(f64::total_cmp);
                s[s.len() / 2]
            };
            let wins = oe.iter().zip(&pe).filter(|(a, b)| a < b).count();
            println!(
                "| {horizon} | {name} | persistence | {} | {:.4} | {:.4} | 1.00x | — |",
                pe.len(),
                mean(&pe),
                med(&pe)
            );
            println!(
                "| {horizon} | {name} | **castfold** | {} | {:.4} | {:.4} | **{:.2}x** | {:.1}% |",
                oe.len(),
                mean(&oe),
                med(&oe),
                mean(&oe) / mean(&pe),
                100.0 * wins as f64 / oe.len() as f64
            );
        }
        println!("|   |   |   |   |   |   |   |   |");
    }
}
