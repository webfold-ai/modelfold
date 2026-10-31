//! C-MAPSS FD001 — 14-sensor linear, WINDOW LENGTH swept (30/60/90), λ swept.
//! The degradation arc is ~90+ cycles; a 30-cycle window sees only a slice of it.
//! The genome discipline: W and λ both selected on held-out.

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::FoldTrainer;
use std::fs::File;
use std::io::{BufRead, BufReader};

const RUL_CAP: f64 = 125.0;
const SENSOR_IDX: [usize; 14] = [1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20];
const N_STATS: usize = 4;
const N_FEATURES: usize = 56;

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
    let mut f = Vec::with_capacity(N_FEATURES);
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

fn load(path: &str) -> Vec<Vec<Row>> {
    let mut engines: Vec<Vec<Row>> = Vec::new();
    for line in BufReader::new(File::open(path).unwrap()).lines() {
        if let Some(r) = parse_line(&line.unwrap()) {
            if r.unit as usize > engines.len() {
                engines.push(Vec::new());
            }
            engines[r.unit as usize - 1].push(r);
        }
    }
    engines
}

fn main() {
    let dir = format!(
        "{}/projects/fold/data/cmapss",
        std::env::var("HOME").unwrap()
    );
    let engines = load(&format!("{dir}/train_FD001.txt"));
    println!("# C-MAPSS FD001 — 14-sensor linear, W and λ swept on held-out");

    let mut best = (f64::INFINITY, 0usize, 0.0f64);
    for &win in &[30usize, 60, 90] {
        let mut rows: Vec<(Vec<f32>, f32)> = Vec::new();
        for eng in &engines {
            let max_rul = eng.len() as f64;
            for t in win..=eng.len() {
                let w: Vec<[f64; 21]> = eng[t - win..t].iter().map(|r| r.sensors).collect();
                let rul = (max_rul - t as f64).min(RUL_CAP);
                rows.push((win_feats(&w), rul as f32));
            }
        }
        let n_rows = rows.len();
        let hold = n_rows * 8 / 10;
        for &lambda in &[10.0, 100.0, 1000.0, 10000.0] {
            let x_all: Vec<f32> = rows.iter().flat_map(|(f, _)| f.iter().copied()).collect();
            let y_all: Vec<f32> = rows.iter().map(|(_, y)| *y).collect();
            let head = FoldTrainer::fit(
                &x_all[..hold * N_FEATURES],
                &y_all[..hold],
                hold,
                N_FEATURES,
                1,
                lambda,
                true,
            );
            let p = head.predict(&x_all[hold * N_FEATURES..], n_rows - hold);
            let rmse = (0..(n_rows - hold))
                .map(|i| (p[i] - y_all[hold + i] as f64).powi(2))
                .sum::<f64>()
                / (n_rows - hold).max(1) as f64;
            let rmse = rmse.sqrt();
            println!("- W={win:<3} λ={lambda:<7} held-out RMSE {rmse:.3}");
            if rmse < best.0 {
                best = (rmse, win, lambda);
            }
        }
    }
    let (_, best_win, best_lambda) = best;
    println!("# selected W={best_win}, λ={best_lambda}");

    // Refit + test
    let mut rows: Vec<(Vec<f32>, f32)> = Vec::new();
    for eng in &engines {
        let max_rul = eng.len() as f64;
        for t in best_win..=eng.len() {
            let w: Vec<[f64; 21]> = eng[t - best_win..t].iter().map(|r| r.sensors).collect();
            let rul = (max_rul - t as f64).min(RUL_CAP);
            rows.push((win_feats(&w), rul as f32));
        }
    }
    let n_rows = rows.len();
    let x_all: Vec<f32> = rows.iter().flat_map(|(f, _)| f.iter().copied()).collect();
    let y_all: Vec<f32> = rows.iter().map(|(_, y)| *y).collect();
    let head = FoldTrainer::fit(&x_all, &y_all, n_rows, N_FEATURES, 1, best_lambda, true);

    let test = load(&format!("{dir}/test_FD001.txt"));
    let true_rul: Vec<f64> = BufReader::new(File::open(format!("{dir}/RUL_FD001.txt")).unwrap())
        .lines()
        .filter_map(|l| l.unwrap().trim().parse().ok())
        .collect();

    let mut preds = Vec::new();
    for eng in &test {
        let t = eng.len();
        let start = t.saturating_sub(best_win);
        let w: Vec<[f64; 21]> = eng[start..t].iter().map(|r| r.sensors).collect();
        let x = win_feats(&w);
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
    println!("| W={best_win} λ={best_lambda} linear | {rmse:.3} | {score:.1} |");
    println!("| W=30 λ=3000 (cmapss_rul) | 14.416 | — |");
    println!("| Dual-Mixer | ~13.0 | ~250 |");
    println!(
        "→ {}",
        if rmse < 14.416 {
            "BEATS the W=30 baseline"
        } else {
            "loses to W=30"
        }
    );
}
