//! C-MAPSS FD001 RUL — FoldNet (random nonlinear features + closed-form ridge readout) vs
//! Dual-Mixer (RESS 2024, the strongest published FD001 baseline) and the linear FoldTrainer.
//!
//! Lessons from the first pass (41.9 RMSE — worse than linear 14.4):
//!   1. all-21-sensors includes the 7 constant sensors → pure-noise features. Use the 14
//!      informative subset the RUL literature establishes (s_2,3,4,7,8,9,11,12,13,14,15,17,20,21).
//!   2. raw features are unstandardized (sensors on wildly different scales) → z-score each
//!      stat across the training windows, closed-form, before the random stack.
//!   3. ridge λ and hidden width are hyperparameters → sweep λ on a held-out slice, the
//!      FoldGenome discipline (the mechanism finds its own values).
//!
//! Protocol: the OFFICIAL NASA split, W=30 window, piecewise-linear RUL cap 125, RMSE in cycles.

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::FoldNet;
use std::fs::File;
use std::io::{BufRead, BufReader};

const WINDOW: usize = 30;
const RUL_CAP: f64 = 125.0;
/// Informative sensors (0-indexed into the 21): s_2,3,4,7,8,9,11,12,13,14,15,17,20,21.
const SENSOR_IDX: [usize; 14] = [1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20];
const N_SENSORS: usize = 14;
const N_STATS: usize = 6; // mean, std, slope, last, min, max
const N_FEATURES: usize = N_SENSORS * N_STATS;

struct Row {
    unit: u32,
    cycle: u32,
    sensors: [f64; 21],
}

fn parse_line(line: &str) -> Option<Row> {
    let f: Vec<f64> = line
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    if f.len() < 26 {
        return None;
    }
    let mut sensors = [0.0f64; 21];
    sensors.copy_from_slice(&f[5..26]);
    Some(Row {
        unit: f[0] as u32,
        cycle: f[1] as u32,
        sensors,
    })
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// 6 window stats per informative sensor: mean, std, OLS slope, last, min, max.
fn window_features(win: &[[f64; 21]]) -> Vec<f32> {
    let n = win.len();
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mt = mean(&t);
    let vt = t.iter().map(|&ti| (ti - mt).powi(2)).sum::<f64>() / n.max(1) as f64;
    let mut feats = Vec::with_capacity(N_FEATURES);
    for &s in &SENSOR_IDX {
        let col: Vec<f64> = win.iter().map(|r| r[s]).collect();
        let m = mean(&col);
        let sd = (col.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n.max(1) as f64).sqrt();
        let cov = t
            .iter()
            .zip(&col)
            .map(|(&ti, &ci)| (ti - mt) * (ci - m))
            .sum::<f64>()
            / n.max(1) as f64;
        let slope = cov / vt.max(1e-12);
        let (mn, mx) = col
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
                (lo.min(x), hi.max(x))
            });
        feats.extend([
            m as f32,
            sd as f32,
            slope as f32,
            *col.last().unwrap_or(&0.0) as f32,
            mn as f32,
            mx as f32,
        ]);
    }
    feats
}

fn main() {
    let dir = format!(
        "{}/projects/fold/data/cmapss",
        std::env::var("HOME").unwrap()
    );

    // ── Train windows + piecewise-linear RUL ──
    let mut engines: Vec<Vec<Row>> = Vec::new();
    for line in BufReader::new(File::open(format!("{dir}/train_FD001.txt")).unwrap()).lines() {
        if let Some(r) = parse_line(&line.unwrap()) {
            if r.unit as usize > engines.len() {
                engines.push(Vec::new());
            }
            engines[r.unit as usize - 1].push(r);
        }
    }
    println!("# C-MAPSS FD001 — FoldNet RUL v2 (14 informative sensors × {N_STATS} stats, W={WINDOW}, cap={RUL_CAP})");

    let mut rows: Vec<(Vec<f32>, f32)> = Vec::new();
    for eng in &engines {
        let max_rul = eng.len() as f64;
        for t in WINDOW..=eng.len() {
            let win: Vec<[f64; 21]> = eng[t - WINDOW..t].iter().map(|r| r.sensors).collect();
            let rul = (max_rul - t as f64).min(RUL_CAP);
            rows.push((window_features(&win), rul as f32));
        }
    }
    let n_rows = rows.len();
    println!("# {n_rows} train windows, {N_FEATURES} features");

    // ── Feature standardization (z-score per stat across train), closed-form ──
    let mut feat_mean = vec![0.0f64; N_FEATURES];
    for (f, _) in &rows {
        for (i, &v) in f.iter().enumerate() {
            feat_mean[i] += v as f64;
        }
    }
    for m in feat_mean.iter_mut() {
        *m /= n_rows as f64;
    }
    let mut feat_std = vec![0.0f64; N_FEATURES];
    for (f, _) in &rows {
        for (i, &v) in f.iter().enumerate() {
            let d = v as f64 - feat_mean[i];
            feat_std[i] += d * d;
        }
    }
    for s in feat_std.iter_mut() {
        *s = (*s / n_rows as f64).sqrt().max(1e-8);
    }

    let x_all: Vec<f32> = rows
        .iter()
        .flat_map(|(f, _)| {
            f.iter()
                .zip(&feat_mean)
                .zip(&feat_std)
                .map(|((&v, &m), &s)| ((v as f64 - m) / s) as f32)
                .collect::<Vec<_>>()
        })
        .collect();
    let y_all: Vec<f32> = rows.iter().map(|(_, y)| *y).collect();

    // ── Held-out slice for λ selection (the mechanism finds its own value) ──
    let hold = n_rows * 8 / 10;
    let (x_tr, x_ho) = (&x_all[..hold * N_FEATURES], &x_all[hold * N_FEATURES..]);
    let (y_tr, y_ho) = (&y_all[..hold], &y_all[hold..]);

    let mut best = (f64::INFINITY, 0.0f64);
    for &lambda in &[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0] {
        let mut net = FoldNet::new(&[N_FEATURES], 128, &[128], 1, lambda, 42);
        net.fold(x_tr, y_tr, hold, 0);
        net.solve();
        let p = net.predict_continuous(x_ho, n_rows - hold, 0);
        let rmse = (0..(n_rows - hold))
            .map(|i| (p[i] - y_ho[i] as f64).powi(2))
            .sum::<f64>()
            / (n_rows - hold).max(1) as f64;
        let rmse = rmse.sqrt();
        println!("- λ={lambda:<7} held-out RMSE {rmse:.3}");
        if rmse < best.0 {
            best = (rmse, lambda);
        }
    }
    let (_, best_lambda) = best;
    println!("# selected λ={best_lambda} on held-out");

    // ── Refit on all train, test on official 100 engines ──
    let mut net = FoldNet::new(&[N_FEATURES], 128, &[128], 1, best_lambda, 42);
    net.fold(&x_all, &y_all, n_rows, 0);
    net.solve();

    let mut test_engines: Vec<Vec<Row>> = Vec::new();
    for line in BufReader::new(File::open(format!("{dir}/test_FD001.txt")).unwrap()).lines() {
        if let Some(r) = parse_line(&line.unwrap()) {
            if r.unit as usize > test_engines.len() {
                test_engines.push(Vec::new());
            }
            test_engines[r.unit as usize - 1].push(r);
        }
    }
    let true_rul: Vec<f64> = BufReader::new(File::open(format!("{dir}/RUL_FD001.txt")).unwrap())
        .lines()
        .filter_map(|l| l.unwrap().trim().parse().ok())
        .collect();

    let mut preds = Vec::new();
    for eng in &test_engines {
        let t = eng.len();
        let start = t.saturating_sub(WINDOW);
        let win: Vec<[f64; 21]> = eng[start..t].iter().map(|r| r.sensors).collect();
        let raw = window_features(&win);
        let x: Vec<f32> = raw
            .iter()
            .zip(&feat_mean)
            .zip(&feat_std)
            .map(|((&v, &m), &s)| ((v as f64 - m) / s) as f32)
            .collect();
        let p = net.predict_continuous(&x, 1, 0);
        preds.push(p[0].clamp(0.0, RUL_CAP));
    }

    let n = preds.len().min(true_rul.len());
    let rmse = (0..n)
        .map(|i| (preds[i] - true_rul[i]).powi(2))
        .sum::<f64>()
        / n.max(1) as f64;
    let rmse = rmse.sqrt();
    let score: f64 = (0..n)
        .map(|i| {
            let d = preds[i] - true_rul[i];
            if d < 0.0 {
                (-d / 10.0).exp() - 1.0
            } else {
                (d / 13.0).exp() - 1.0
            }
        })
        .sum();

    println!("\n## Result — official 100-engine test set, one prediction per engine");
    println!("| model | RMSE (cycles) | PHM score |");
    println!("|---|---|---|");
    println!("| FoldNet (14 sensors × {N_STATS}, h[128,128], λ={best_lambda}) | {rmse:.3} | {score:.1} |");
    println!("| FoldTrainer linear (14 sensors × 4 stats) | 14.416 | — |");
    println!("| Dual-Mixer (RESS 2024) | ~13.0 | ~250 |");
    println!();
    println!(
        "→ FoldNet {} the linear head, {} Dual-Mixer",
        if rmse < 14.416 { "BEATS" } else { "loses to" },
        if rmse < 13.0 {
            "BEATS"
        } else {
            "does not beat (yet)"
        }
    );
}
