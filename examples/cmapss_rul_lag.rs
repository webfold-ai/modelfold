//! C-MAPSS FD001 RUL — linear ridge with LAGGED window features (temporal structure, no gradients).
//! The last-window-only linear gets 14.42. Adding windows at t-30, t-60, t-90 gives the
//! readout the degradation TRAJECTORY — the thing Dual-Mixer's transformer sees.

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::FoldTrainer;
use std::fs::File;
use std::io::{BufRead, BufReader};

const WINDOW: usize = 30;
const RUL_CAP: f64 = 125.0;
const LAGS: usize = 3; // windows at t-30, t-60, t-90
const SENSOR_IDX: [usize; 14] = [1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20];
const N_STATS: usize = 4; // mean, std, slope, last
const FEAT_PER_WIN: usize = 14 * 4;
const N_FEATURES: usize = LAGS * FEAT_PER_WIN;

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

fn win_feats(win: &[[f64; 21]]) -> Vec<f32> {
    let n = win.len();
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mt = mean(&t);
    let vt = t.iter().map(|&ti| (ti - mt).powi(2)).sum::<f64>() / n.max(1) as f64;
    let mut f = Vec::with_capacity(FEAT_PER_WIN);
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
        f.extend([
            m as f32,
            sd as f32,
            (cov / vt.max(1e-12)) as f32,
            *col.last().unwrap_or(&0.0) as f32,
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
    println!("# C-MAPSS FD001 — lagged-window ridge ({LAGS} windows × {FEAT_PER_WIN} feats = {N_FEATURES})");

    let mut rows: Vec<(Vec<f32>, f32)> = Vec::new();
    for eng in &engines {
        let max_rul = eng.len() as f64;
        let need = WINDOW * LAGS;
        for t in need..=eng.len() {
            let mut feats = Vec::with_capacity(N_FEATURES);
            for lag in (0..LAGS).rev() {
                let start = t - WINDOW * (lag + 1);
                let win: Vec<[f64; 21]> = eng[start..start + WINDOW]
                    .iter()
                    .map(|r| r.sensors)
                    .collect();
                feats.extend(win_feats(&win));
            }
            let rul = (max_rul - t as f64).min(RUL_CAP);
            rows.push((feats, rul as f32));
        }
    }
    let n_rows = rows.len();
    println!("# {n_rows} train windows (need {WINDOW}×{LAGS} cycles of history)");

    // Standardize features
    let mut fm = vec![0.0f64; N_FEATURES];
    for (f, _) in &rows {
        for (i, &v) in f.iter().enumerate() {
            fm[i] += v as f64;
        }
    }
    for m in fm.iter_mut() {
        *m /= n_rows as f64;
    }
    let mut fs = vec![0.0f64; N_FEATURES];
    for (f, _) in &rows {
        for (i, &v) in f.iter().enumerate() {
            let d = v as f64 - fm[i];
            fs[i] += d * d;
        }
    }
    for s in fs.iter_mut() {
        *s = (*s / n_rows as f64).sqrt().max(1e-8);
    }
    let x_all: Vec<f32> = rows
        .iter()
        .flat_map(|(f, _)| {
            f.iter()
                .zip(&fm)
                .zip(&fs)
                .map(|((&v, &m), &s)| ((v as f64 - m) / s) as f32)
                .collect::<Vec<_>>()
        })
        .collect();
    let y_all: Vec<f32> = rows.iter().map(|(_, y)| *y).collect();

    // λ selection on held-out 20%
    let hold = n_rows * 8 / 10;
    let (x_tr, x_ho) = (&x_all[..hold * N_FEATURES], &x_all[hold * N_FEATURES..]);
    let (y_tr, y_ho) = (&y_all[..hold], &y_all[hold..]);
    let mut best = (f64::INFINITY, 0.0f64);
    for &lambda in &[1.0, 10.0, 100.0, 1000.0, 10000.0] {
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

    // Refit all, test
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
        let mut feats = Vec::with_capacity(N_FEATURES);
        for lag in (0..LAGS).rev() {
            let start = t.saturating_sub(WINDOW * (lag + 1));
            let end = start + WINDOW;
            if end > eng.len() {
                feats.extend(std::iter::repeat(0.0).take(FEAT_PER_WIN));
                continue;
            }
            let win: Vec<[f64; 21]> = eng[start..end].iter().map(|r| r.sensors).collect();
            feats.extend(win_feats(&win));
        }
        let x: Vec<f32> = feats
            .iter()
            .zip(&fm)
            .zip(&fs)
            .map(|((&v, &m), &s)| ((v as f64 - m) / s) as f32)
            .collect();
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
    println!(
        "| lagged ridge ({LAGS} wins × {FEAT_PER_WIN}) λ={best_lambda} | {rmse:.3} | {score:.1} |"
    );
    println!("| last-window linear (14×4) | 14.416 | — |");
    println!("| Dual-Mixer | ~13.0 | ~250 |");
    println!(
        "→ {}",
        if rmse < 14.416 {
            "BEATS the last-window linear"
        } else {
            "loses to last-window linear"
        }
    );
}
