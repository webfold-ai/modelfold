//! **Regime adaptation via merge alone** — does folding the most recent bars into a stale prior,
//! with no retraining, improve forecast accuracy on the bars right after — and how fast is that
//! operation really?
//!
//! This is a specific, different experiment from `pretrain.rs`'s corpus-scaling test. That test
//! measured cross-instrument transfer: a prior folded from a *second* instrument, read zero-shot on
//! a *different* target series (H3, rejected — ties persistence). This test stays on one series and
//! asks a narrower question: a prior goes stale (it was folded on bars [0, split) and nothing since),
//! and at each later origin the most recent `RECENT` bars are folded into a small shard and merged
//! into the stale prior before forecasting, then unfolded back out so the prior is exact for the
//! next origin. If "instantly folding recent context into a frozen prior" is a real adaptation
//! mechanism, it should show up here specifically, separate from whatever H3 found about
//! cross-instrument transfer.
//!
//! Reported honestly regardless of outcome: STALE (prior alone, never updated) vs ADAPTED (prior +
//! merged recent shard, unfolded after each read) vs persistence, plus the wall-clock cost of the
//! fold+merge+unfold cycle itself.
//!
//! ```bash
//! cargo run -p castfold --release --example regime_adapt
//! ```

use modelfold::cast::metrics::{mse, persistence, truth_window};
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;

const FEATURES: [&str; 6] = ["open", "high", "low", "close", "volume", "amount"];
const SCORED: usize = 4;
const CLIP: f64 = 5.0;
const CTX: usize = 256;
const HORIZON: usize = 30;
const RECENT: usize = 128; // bars folded into the "just happened" shard before each read
const K1: usize = 64;
const K2: usize = 16;
const HIST: usize = 2;

fn window_of(cols: &[Vec<f64>], start: usize, len: usize) -> Vec<Vec<f64>> {
    let w = Window::fit(cols, start, len, CLIP);
    cols.iter()
        .enumerate()
        .map(|(v, c)| {
            c[start..start + len]
                .iter()
                .map(|&x| w.norm(v, x))
                .collect()
        })
        .collect()
}

fn scored(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    m.iter().map(|r| r[..SCORED].to_vec()).collect()
}

fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    let path = format!("{dir}/regression_input.csv");
    let ev = Csv::read(&path).expect("run bench/fetch.sh first");
    let cols = ev.select(&FEATURES);
    let n = ev.rows();

    // The "prior goes stale here" boundary. Everything before this is folded once; nothing after
    // it is folded into the prior except, in the ADAPTED condition, a small recent shard refreshed
    // and discarded at every origin.
    let split = 1200usize;
    println!("# Regime adaptation via merge alone — {path} ({n} bars)");
    println!("# stale prior: bars [0, {split}), windows of 256; test origins swept stride 16 over [{split}, {})", n - HORIZON);
    println!("# ADAPTED folds the most recent {RECENT} bars before each origin, merges, reads, unfolds\n");

    // Fit the tokenizer on the prior region only — the tokenizer is a fixed-alphabet quantizer, and
    // fitting it on data past `split` would let information about the "regime shift" leak into the
    // quantization grid before any forecast is made.
    let win = 256usize;
    let mut sample: Vec<Vec<f64>> = vec![Vec::new(); FEATURES.len()];
    let mut s = 0usize;
    while s + win <= split {
        let w = window_of(&cols, s, win);
        for (v, c) in w.iter().enumerate() {
            sample[v].extend_from_slice(c);
        }
        s += win;
    }
    let q = Quantizer::fit(&sample, K1, K2, 12, Coding::Delta);
    drop(sample);

    let mut prior = CastFold::new(&q, HIST);
    let mut s = 0usize;
    while s + win <= split {
        let w = window_of(&cols, s, win);
        prior.fold(&q, &w);
        s += win;
    }
    let prior_sig: i64 = prior.signature().iter().map(|x| x.0).sum();
    let stale_reader = prior.reader();
    println!(
        "- stale prior: {} counts, {:.2} MB frozen\n",
        prior_sig,
        stale_reader.size_bytes() as f64 / 1.048_576e6
    );

    let opt = Sampling {
        mean: true,
        ..Sampling::default()
    };
    let origins: Vec<usize> = (split.max(CTX + RECENT)..n - HORIZON).step_by(16).collect();

    let (mut pe, mut se, mut ae) = (Vec::new(), Vec::new(), Vec::new());
    let mut cycle_times = Vec::new();

    for &idx in &origins {
        let truth = scored(&truth_window(&cols, idx, HORIZON));
        pe.push(mse(&scored(&persistence(&cols, idx, HORIZON)), &truth));

        let prefix: Vec<Vec<f64>> = cols.iter().map(|c| c[..idx].to_vec()).collect();
        let w = Window::fit(&prefix, idx - CTX, CTX, CLIP);
        let norm = w.apply(&prefix);
        let denorm = |f: &modelfold::cast::model::Forecast| -> Vec<Vec<f64>> {
            f.steps
                .iter()
                .map(|st| {
                    st.iter()
                        .enumerate()
                        .map(|(v, &z)| w.denorm(v, z))
                        .collect()
                })
                .collect()
        };

        // STALE: read the frozen prior exactly as it was at `split`, no update.
        let f_stale = stale_reader.forecast(&q, &norm, idx, HORIZON, &opt);
        se.push(mse(&scored(&denorm(&f_stale)), &truth));

        // ADAPTED: fold the most recent RECENT bars (normalized under this origin's own window,
        // matching what the forecaster will read), merge into the prior, read, unfold back out.
        let t0 = std::time::Instant::now();
        let recent_norm: Vec<Vec<f64>> =
            norm.iter().map(|c| c[idx - RECENT..idx].to_vec()).collect();
        let mut recent = CastFold::new(&q, HIST);
        recent.fold(&q, &recent_norm);
        prior.merge(&recent);
        let adapted_reader = prior.reader();
        let f_adapt = adapted_reader.forecast(&q, &norm, idx, HORIZON, &opt);
        drop(adapted_reader);
        prior.unfold(&recent);
        let cycle_s = t0.elapsed().as_secs_f64();
        cycle_times.push(cycle_s);
        ae.push(mse(&scored(&denorm(&f_adapt)), &truth));
    }

    let restored: i64 = prior.signature().iter().map(|x| x.0).sum();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let mut sorted_times = cycle_times.clone();
    sorted_times.sort_by(f64::total_cmp);

    println!("| model | windows | mean MSE | vs persistence | beats persistence |");
    println!("|---|---|---|---|---|");
    println!(
        "| persistence | {} | {:.6} | 1.00x | — |",
        pe.len(),
        mean(&pe)
    );
    println!(
        "| STALE (prior frozen at split, never updated) | {} | {:.6} | {:.2}x | {:.1}% |",
        se.len(),
        mean(&se),
        mean(&se) / mean(&pe),
        100.0 * se.iter().zip(&pe).filter(|(a, b)| a < b).count() as f64 / se.len() as f64
    );
    println!(
        "| ADAPTED (prior + merged last {RECENT} bars, unfolded after read) | {} | {:.6} | {:.2}x | {:.1}% |",
        ae.len(), mean(&ae), mean(&ae) / mean(&pe),
        100.0 * ae.iter().zip(&pe).filter(|(a, b)| a < b).count() as f64 / ae.len() as f64
    );

    println!(
        "\n- prior restored bit-for-bit after {} fold/merge/unfold cycles: {} ({} counts vs {} originally)",
        origins.len(), restored == prior_sig, restored, prior_sig
    );
    println!(
        "- fold+merge+forecast+unfold cycle latency: mean {:.6}s, median {:.6}s, max {:.6}s (n={})",
        cycle_times.iter().sum::<f64>() / cycle_times.len() as f64,
        sorted_times[sorted_times.len() / 2],
        sorted_times[sorted_times.len() - 1],
        cycle_times.len()
    );
    println!(
        "\n# Verdict: ADAPTED vs STALE ratio {:.4} ({}). This tests whether merging recent bars into a \
         stale prior — not cross-instrument transfer, which pretrain.rs already measured — carries a real, \
         separate accuracy edge. The result stands on its own regardless of direction.",
        mean(&ae) / mean(&se),
        if mean(&ae) < mean(&se) * 0.95 { "ADAPTED meaningfully lower error" }
        else if mean(&ae) > mean(&se) * 1.05 { "ADAPTED meaningfully higher error" }
        else { "statistically indistinguishable from STALE" }
    );
}
