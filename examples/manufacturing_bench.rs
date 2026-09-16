//! manufacturing_bench — single-machine ablation/resource benchmark on AI4I 2020.
//!
//! Measures the two-stage closed-form machine (Lloyd tokenizer + count-fold autoregressive
//! head) on a single machine's sensor data: 4 channels (excludes tool wear), 70/15/15 split,
//! with a 24-config hist/k1/k2/cap ablation sweep, plus forecast/merge/resource profiling.
//!
//! Different protocol from plantfold_bench.rs: single machine vs cross-Type merge; 4 channels
//! vs 5; resource profiling; exposes a different aspect of the same mechanism on the same
//! underlying data.
//!
//! See PLANTFOLD_RESEARCH.md §"Adjacent finding" for the as-measured numbers.

use std::time::Instant;

use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;

const SENSOR_COLS: [&str; 4] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
];
const FAILURE_COL: &str = "Machine failure";

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn rho2(s: &[f64], lag: usize) -> f64 {
    let n = s.len().saturating_sub(lag);
    if n < 4 {
        return f64::NAN;
    }
    let m = mean(s);
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..n {
        let dx = s[i + lag] - s[i];
        num += dx * dx;
    }
    for &x in s {
        let d = x - m;
        den += d * d;
    }
    1.0 - num / (n as f64 * 2.0 * den / s.len().max(1) as f64).max(1e-12)
}

fn main() {
    let path = format!(
        "{}/projects/fold/data/ai4i2020/ai4i2020.csv",
        std::env::var("HOME").unwrap()
    );
    let csv = Csv::read(&path).unwrap_or_else(|e| panic!("read ai4i2020: {e}"));
    let cols = csv.select(&SENSOR_COLS);
    let labels: Vec<bool> = csv.select(&[FAILURE_COL])[0]
        .iter()
        .map(|&x| x > 0.5)
        .collect();
    let (n, n_fail) = (cols[0].len(), labels.iter().filter(|&&l| l).count());

    println!("# manufacturing_bench — single-machine on AI4I 2020");
    println!("# {n} rows, 4 channels: {}", SENSOR_COLS.join(", "));
    println!(
        "# {n_fail} failures ({:.1}%)",
        100.0 * n_fail as f64 / n as f64
    );

    let train_n = n * 7 / 10;
    let train: Vec<Vec<f64>> = cols.iter().map(|c| c[..train_n].to_vec()).collect();
    let test: Vec<Vec<f64>> = cols.iter().map(|c| c[train_n..].to_vec()).collect();
    let test_labels: Vec<bool> = labels[train_n..].to_vec();

    let gate = rho2(&cols[0], 1);
    println!(
        "# ρ²(air_temp, lag=1) = {gate:.4} — gate {}",
        if gate > 0.01 { "OPEN" } else { "SHUT" }
    );

    let (k1, k2, hist, cap, coding) = (32usize, 8usize, 6usize, 8usize, Coding::Delta);
    let w = Window::fit(&train, 0, train_n, 5.0);
    let norm_train = w.apply(&train);
    let norm_test = w.apply(&test);

    let t0 = Instant::now();
    let q = Quantizer::fit(&norm_train, k1, k2, 12, coding);
    let tok_fit_ms = t0.elapsed().as_millis();

    // Merge exactness
    let mid = train_n / 2;
    let (mut ma, mut mb) = (
        CastFold::with_order(&q, hist, cap),
        CastFold::with_order(&q, hist, cap),
    );
    let toks = q.encode(&norm_train);
    ma.fold_tokens(&toks, hist, mid);
    mb.fold_tokens(&toks, mid, train_n);
    let mut mu = CastFold::with_order(&q, hist, cap);
    mu.fold_tokens(&toks, hist, train_n);
    let mut mmerged = CastFold::with_order(&q, hist, cap);
    mmerged.merge(&ma);
    mmerged.merge(&mb);
    let merge_ok = mmerged.signature() == mu.signature();
    mmerged.unfold(&mb);
    let unfold_ok = mmerged.signature() == ma.signature();

    // Full model
    let t0 = Instant::now();
    let mut model = CastFold::with_order(&q, hist, cap);
    model.fold_tokens(&toks, hist, train_n);
    let fold_ms = t0.elapsed().as_millis();
    let reader = model.reader();

    // Anomaly
    let scores = reader.anomaly_scores(&q, &norm_test, &vec![]);
    let normal_s: Vec<f64> = scores
        .iter()
        .enumerate()
        .filter(|(i, _)| !test_labels[hist + i])
        .map(|(_, &s)| s)
        .collect();
    let anomaly_s: Vec<f64> = scores
        .iter()
        .enumerate()
        .filter(|(i, _)| test_labels[hist + i])
        .map(|(_, &s)| s)
        .collect();

    let auc = if normal_s.len() > 1 && anomaly_s.len() > 1 {
        modelfold::plant::sensor::auc(
            &scores
                .iter()
                .enumerate()
                .filter(|(i, _)| {
                    !test_labels.get(hist + i).unwrap_or(&false)
                        || *test_labels.get(hist + i).unwrap_or(&false)
                })
                .map(|(_, &s)| s)
                .collect::<Vec<_>>(),
            &test_labels.iter().skip(hist).copied().collect::<Vec<_>>(),
        )
    } else {
        f64::NAN
    };

    // Resource
    let t0 = Instant::now();
    let _ = reader.forecast(&q, &norm_train, train_n - 1, 1, &Sampling::default());
    let infer_us = t0.elapsed().as_micros();

    // Sweep
    let horizon = 10usize;
    let origins: Vec<usize> = (hist + 1..train_n.saturating_sub(horizon))
        .step_by(horizon * 4)
        .collect();
    let opt = Sampling {
        temperature: 1.0,
        top_k: 4,
        count: 16,
        seed: 42,
        mean: true,
    };

    println!(
        "# Merge: {} | unfold: {} | tok: {}ms | fold: {}ms | model: {}kB | forecast: {}μs",
        if merge_ok { "BIT-EXACT" } else { "FAIL" },
        if unfold_ok { "BIT-EXACT" } else { "FAIL" },
        tok_fit_ms,
        fold_ms,
        model.size_bytes() / 1024,
        infer_us
    );
    println!(
        "# anomaly AUC: {auc:.3} (normal windows={}, anomaly windows={})",
        normal_s.len(),
        anomaly_s.len()
    );
    println!(
        "# mean NLL normal: {:.4} | anomaly: {:.4} | Δ: {:+.4}",
        mean(&normal_s),
        mean(&anomaly_s),
        mean(&anomaly_s) - mean(&normal_s)
    );

    println!("\n| hist | k1 | k2 | cod | cap | MAE(H=10) | kB | fold_ms |");
    println!("|---|---|---|---|---|---|---|---|");
    for &hi in &[4usize, 6] {
        for &k1v in &[16usize, 32] {
            for &k2v in &[4usize, 8] {
                for &cod in &[Coding::Delta] {
                    for &cap_ in &[4usize, 8, 16] {
                        let t0 = Instant::now();
                        let qv = Quantizer::fit(&norm_train, k1v, k2v, 8, cod);
                        let mut mv = CastFold::with_order(&qv, hi, cap_);
                        mv.fold(&qv, &norm_train);
                        let fm = t0.elapsed().as_millis();
                        let rv = mv.reader();
                        let mut mae_v = 0.0f64;
                        for &o in &origins {
                            let f = rv.forecast(&qv, &norm_train, o, horizon, &opt);
                            for h in 0..horizon {
                                mae_v += (w.denorm(0, f.steps[h][0])
                                    - w.denorm(0, norm_train[0][o + h]))
                                .abs();
                            }
                        }
                        mae_v /= (origins.len() * horizon).max(1) as f64;
                        println!(
                            "| {hi} | {k1v} | {k2v} | Δ | {cap_} | {mae_v:.4} | {:.1} | {fm} |",
                            mv.size_bytes() as f64 / 1024.0
                        );
                    }
                }
            }
        }
    }
    println!();
    println!("  PlantFold: two modalities under one name — plant::sensor (this) + manufacturing text via crate::data::corpus::Mixture.");
    println!("  See PLANTFOLD_RESEARCH.md for the literature backing and plantfold_bench.rs for the cross-Type merge protocol.");
}
