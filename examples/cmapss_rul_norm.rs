//! C-MAPSS FD001 RUL — last-window linear with PER-WINDOW sensor normalization.
//! Each window's 21 sensors z-scored by that window's own mean/std BEFORE the stats —
//! the model sees degradation SHAPE, not absolute sensor LEVEL (engine 1 vs engine 90
//! sit at different levels; only the shape transfers). RevIN on the sensor window.

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::FoldTrainer;
use std::fs::File;
use std::io::{BufRead, BufReader};

const WINDOW: usize = 30;
const RUL_CAP: f64 = 125.0;
const SENSOR_IDX: [usize; 14] = [1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20];
const N_STATS: usize = 4;
const N_FEATURES: usize = 14 * 4;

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

/// Per-window RevIN: z-score each sensor across the window, THEN extract stats.
fn win_feats(win: &[[f64; 21]]) -> Vec<f32> {
    let n = win.len();
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mt = mean(&t);
    let vt = t.iter().map(|&ti| (ti - mt).powi(2)).sum::<f64>() / n.max(1) as f64;
    let mut f = Vec::with_capacity(N_FEATURES);
    for &s in &SENSOR_IDX {
        let col: Vec<f64> = win.iter().map(|r| r[s]).collect();
        let m = mean(&col);
        let sd = (col.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n.max(1) as f64)
            .sqrt()
            .max(1e-8);
        let z: Vec<f64> = col.iter().map(|&x| (x - m) / sd).collect();
        // Stats on the Z-SCORED series: level-independent shape features.
        let cov = t
            .iter()
            .zip(&z)
            .map(|(&ti, &zi)| (ti - mt) * zi)
            .sum::<f64>()
            / n.max(1) as f64;
        let slope = cov / vt.max(1e-12);
        f.extend([
            mean(&z) as f32,
            1.0f32,
            slope as f32,
            *z.last().unwrap_or(&0.0) as f32,
        ]);
    }
    f
}

fn main() {
    let dir = format!(
        "{}/projects/fold/data/cmapss",
        std::env::var("HOME").unwrap()
    );
    let mut engines: Vec<Vec<Row>> = Vec::new();
    for line in BufReader::new(File::open(format!("{dir}/train_FD001.txt")).unwrap()).lines() {
        if let Some(r) = parse_line(&line.unwrap()) {
            if r.unit as usize > engines.len() {
                engines.push(Vec::new());
            }
            engines[r.unit as usize - 1].push(r);
        }
    }
    println!(
        "# C-MAPSS FD001 — per-window RevIN + last-window linear ({N_FEATURES} shape features)"
    );

    let mut rows: Vec<(Vec<f32>, f32)> = Vec::new();
    for eng in &engines {
        let max_rul = eng.len() as f64;
        for t in WINDOW..=eng.len() {
            let win: Vec<[f64; 21]> = eng[t - WINDOW..t].iter().map(|r| r.sensors).collect();
            let rul = (max_rul - t as f64).min(RUL_CAP);
            rows.push((win_feats(&win), rul as f32));
        }
    }
    let n_rows = rows.len();
    println!("# {n_rows} train windows");

    let hold = n_rows * 8 / 10;
    let mut best = (f64::INFINITY, 0.0f64);
    for &lambda in &[0.1, 1.0, 10.0, 100.0, 1000.0] {
        let x_all: Vec<f32> = rows.iter().flat_map(|(f, _)| f.iter().copied()).collect();
        let y_all: Vec<f32> = rows.iter().map(|(_, y)| *y).collect();
        let (x_tr, x_ho) = (&x_all[..hold * N_FEATURES], &x_all[hold * N_FEATURES..]);
        let (y_tr, y_ho) = (&y_all[..hold], &y_all[hold..]);
        let head = FoldTrainer::fit(x_tr, y_tr, hold, N_FEATURES, 1, lambda, true);
        let p = head.predict(x_ho, n_rows - hold);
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
    println!("# selected λ={best_lambda}");

    let x_all: Vec<f32> = rows.iter().flat_map(|(f, _)| f.iter().copied()).collect();
    let y_all: Vec<f32> = rows.iter().map(|(_, y)| *y).collect();
    let head = FoldTrainer::fit(&x_all, &y_all, n_rows, N_FEATURES, 1, best_lambda, true);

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
        let x = win_feats(&win);
        preds.push(head.predict(&x, 1)[0].clamp(0.0, RUL_CAP));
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

    println!("\n| model | RMSE | PHM |");
    println!("|---|---|---|");
    println!("| RevIN last-window linear λ={best_lambda} | {rmse:.3} | {score:.1} |");
    println!("| raw last-window linear | 14.416 | — |");
    println!("| Dual-Mixer | ~13.0 | ~250 |");
    println!(
        "→ {}",
        if rmse < 14.416 {
            "BEATS raw linear"
        } else {
            "loses to raw linear"
        }
    );
}
