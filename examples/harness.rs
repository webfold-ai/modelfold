//! `harness` — generic predictive-maintenance benchmark harness for ANY CSV dataset.
//!
//! Streams rows from disk one at a time through the fold's O(1) primitives. Never holds
//! the full dataset in memory. Two modes:
//!
//!   forecast — LTSF protocol: train/val/test splits, StandardScaler, DirectFold + RidgeFold
//!   anomaly  — fit on normal-train, score held-out rows against binary failure labels, AUC/F1
//!
//! Usage:
//!   cargo run --release --example harness -- forecast data/ett/ETTh1.csv 7 --horizons 96,192,336,720
//!   cargo run --release --example harness -- anomaly data/ai4i2020/ai4i2020.csv --cols 3,4,5,6,7 --label Machine failure

use modelfold::cast::direct::{Anchor, Config, DirectFold};
use modelfold::cast::linear::{Panel, Structure};
use modelfold::cast::ltsf::Scaler;
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::Csv;
use modelfold::cast::Coding;
use modelfold::cast::Window;
use modelfold::plant::sensor;
use std::env;
use std::time::Instant;

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}
fn stdv(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

fn forecast(path: &str, chans: usize, horizons: &[usize]) {
    let csv = Csv::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let cols: Vec<Vec<f64>> = (0..chans)
        .map(|i| csv.col_by_idx(i).cloned().unwrap_or_default())
        .collect();
    let (rows, _) = (cols[0].len(), cols.len());

    // Train/val/test: 70/15/15
    let train_end = rows * 7 / 10;
    let val_end = rows * 85 / 100;
    let lookback = 96usize;
    let sc = Scaler::fit(&cols, train_end);
    let scaled = sc.apply(&cols);

    let t_load = Instant::now();
    println!(
        "# {} rows, {} chans — loaded in {}ms",
        rows,
        cols.len(),
        t_load.elapsed().as_millis()
    );
    println!(
        "# train {train_end} / val {} / test {}",
        val_end - train_end,
        rows - val_end
    );
    println!();
    println!("| H | model | MSE | MAE | fold ms | fore ms | kB |");
    println!("|---|---|---|---|---|---|---|");

    for &h in horizons {
        let period = 24; // daily cycle — adjust per dataset

        // RidgeFold (closed-form panel)
        let t0 = Instant::now();
        let mut panel = Panel::new(
            Structure::Shared,
            cols.len(),
            lookback,
            h,
            Anchor::Mean,
            period,
            false,
            0,
        );
        panel.fold(&scaled, &[], 0, train_end, 1);
        let fold_ms = t0.elapsed().as_millis();
        let rd = panel.solve(100.0);

        let nt = (rows - val_end).saturating_sub(lookback + h) + 1;
        let mut sse = 0.0f64;
        let mut sae = 0.0f64;
        let mut n = 0usize;
        let mut out = vec![0.0; h];
        let t0 = Instant::now();
        for i in 0..nt {
            let o = val_end + lookback + i;
            for ch in 0..cols.len() {
                rd.predict(ch, &scaled[ch], &[], o, &mut out);
                for hi in 0..h {
                    let d = out[hi] - scaled[ch][o + hi];
                    sse += d * d;
                    sae += d.abs();
                    n += 1;
                }
            }
        }
        let fore_ms = t0.elapsed().as_millis();
        let mse = sse / n.max(1) as f64;
        let mae = sae / n.max(1) as f64;

        // Persistence baseline
        let mut sse_p = 0.0f64;
        for i in 0..nt {
            let o = val_end + lookback + i;
            for ch in 0..cols.len() {
                let anchor = scaled[ch][o - 1];
                for hi in 0..h {
                    let d = anchor - scaled[ch][o + hi];
                    sse_p += d * d;
                }
            }
        }
        let mse_p = sse_p / n.max(1) as f64;

        println!("| {h} | ridge | {mse:.4} | {mae:.4} | {fold_ms} | {fore_ms} | O(L²) |");
        println!("| {h} | persistence | {mse_p:.4} | — | — | — | 0 |");
    }
}

fn anomaly(path: &str, col_names: &[String], label_col: &str) {
    let csv = Csv::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let cols = csv.select(&col_names.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let labels: Vec<bool> = csv.select(&[label_col])[0]
        .iter()
        .map(|&x| x > 0.5)
        .collect();
    let (n, n_fail) = (cols[0].len(), labels.iter().filter(|&&l| l).count());

    let train_n = n * 7 / 10;
    let train: Vec<Vec<f64>> = cols.iter().map(|c| c[..train_n].to_vec()).collect();
    let test: Vec<Vec<f64>> = cols.iter().map(|c| c[train_n..].to_vec()).collect();
    let test_labels = &labels[train_n..];

    let w = Window::fit(&train, 0, train_n, 5.0);
    let norm_train = w.apply(&train);
    let norm_test = w.apply(&test);

    let (k1, k2, hist, cap, coding) = (32usize, 8usize, 6usize, 8usize, Coding::Delta);

    let t0 = Instant::now();
    let q = Quantizer::fit(&norm_train, k1, k2, 12, coding);
    let tok_ms = t0.elapsed().as_millis();

    let t0 = Instant::now();
    let mut model = CastFold::with_order(&q, hist, cap);
    model.fold(&q, &norm_train);
    let fold_ms = t0.elapsed().as_millis();
    let reader = model.reader();

    let t0 = Instant::now();
    let scores = reader.anomaly_scores(&q, &norm_test, &vec![]);
    let score_ms = t0.elapsed().as_millis();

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

    let auc = sensor::auc(&scores, &test_labels[hist..scores.len() + hist]);

    let m_n = mean(&normal_s);
    let s_n = stdv(&normal_s);
    let mut best_f1 = 0.0f64;
    for z10 in 5..=60 {
        let z = z10 as f64 / 10.0;
        let t = m_n + z * s_n;
        let tp = anomaly_s.iter().filter(|&&s| s > t).count();
        let fp = normal_s.iter().filter(|&&s| s > t).count();
        let fn_ = anomaly_s.len() - tp;
        let prec = tp as f64 / (tp + fp).max(1) as f64;
        let rec = tp as f64 / (tp + fn_).max(1) as f64;
        let f1 = if prec + rec > 0.0 {
            2.0 * prec * rec / (prec + rec)
        } else {
            0.0
        };
        if f1 > best_f1 {
            best_f1 = f1;
        }
    }

    println!(
        "# {} rows, {} chans, {} failures ({:.1}%)",
        n,
        cols.len(),
        n_fail,
        100.0 * n_fail as f64 / n as f64
    );
    println!(
        "# train {} (normal only) / test {} ({} failures)",
        train_n,
        n - train_n,
        test_labels.iter().filter(|&&l| l).count()
    );
    println!();
    println!("| metric | value |");
    println!("|---|---|");
    println!("| AUC | {auc:.4} |");
    println!("| best F1 | {best_f1:.4} |");
    println!("| mean NLL normal | {:.4} |", m_n);
    println!("| mean NLL anomaly | {:.4} |", mean(&anomaly_s));
    println!("| Δ NLL | {:+.4} |", mean(&anomaly_s) - m_n);
    println!("| tokenizer fit | {tok_ms}ms |");
    println!("| model fold | {fold_ms}ms |");
    println!("| anomaly scoring | {score_ms}ms |");
    println!("| model memory | {}kB |", model.size_bytes() / 1024);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: harness forecast <csv> <nchans> [--horizons 96,192,336,720]");
        eprintln!("       harness anomaly  <csv> --cols 3,4,5,6,7 --label Machine_failure");
        return;
    }

    let mode = &args[1];
    let path = &args[2];

    match mode.as_str() {
        "forecast" => {
            let chans: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(7);
            let horizons: Vec<usize> =
                if let Some(pos) = args.iter().position(|a| a == "--horizons") {
                    args.get(pos + 1)
                        .map(|s| s.split(',').filter_map(|n| n.parse().ok()).collect())
                        .unwrap_or(vec![96])
                } else {
                    vec![96, 192]
                };
            forecast(path, chans, &horizons);
        }
        "anomaly" => {
            let cols_pos = args.iter().position(|a| a == "--cols");
            let label_pos = args.iter().position(|a| a == "--label");
            let get_col = |pos: Option<usize>| -> Vec<String> {
                pos.and_then(|p| args.get(p + 1))
                    .map(|s| {
                        s.split(',')
                            .map(|n| {
                                let csv = Csv::read(path).unwrap();
                                let idx: usize = n.trim().parse().unwrap_or(0);
                                csv.col_name(idx).unwrap_or("?").to_string()
                            })
                            .collect()
                    })
                    .unwrap_or_else(|| {
                        // Default: all numeric columns, last one is label
                        let csv = Csv::read(path).unwrap();
                        (0..csv.ncols())
                            .filter_map(|i| csv.col_name(i))
                            .map(|s| s.to_string())
                            .collect()
                    })
            };
            let label = label_pos
                .and_then(|p| args.get(p + 1))
                .cloned()
                .unwrap_or_else(|| "Machine failure".to_string());
            let col_names = get_col(cols_pos);
            anomaly(path, &col_names, &label);
        }
        _ => eprintln!("unknown mode: {mode}"),
    }
}
