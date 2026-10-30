//! C-MAPSS FD001 — ridge trained on ALL FOUR sub-datasets (fused corpus), tested on FD001.
//! The corpus algebra: fold FD001+FD002+FD003+FD004 windows into ONE Gram/Cross accumulator,
//! one Cholesky solve. If degradation structure transfers across operating conditions,
//! the fused model beats the FD001-only 14.42.

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::FoldTrainer;
use std::fs::File;
use std::io::{BufRead, BufReader};

const RUL_CAP: f64 = 125.0;
const SENSOR_IDX: [usize; 14] = [1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20];
const N_STATS: usize = 4;
const N_FEATURES: usize = 56;
const WINDOW: usize = 30;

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
/// Fold one dataset's windows into the trainer. Returns (rows_folded, total_rows).
fn fold_dataset(t: &mut FoldTrainer, engines: &[Vec<Row>]) -> (usize, usize) {
    let mut n = 0;
    for eng in engines {
        let max_rul = eng.len() as f64;
        for t_i in WINDOW..=eng.len() {
            let w: Vec<[f64; 21]> = eng[t_i - WINDOW..t_i].iter().map(|r| r.sensors).collect();
            let rul = ((max_rul - t_i as f64).min(RUL_CAP)) as f32;
            t.fold(&win_feats(&w), &[rul], 1);
            n += 1;
        }
    }
    (n, n)
}

fn main() {
    let dir = format!(
        "{}/projects/fold/data/cmapss",
        std::env::var("HOME").unwrap()
    );
    println!("# C-MAPSS FD001 — ridge fused across all 4 sub-datasets (one solve)");

    // λ on FD001-only held-out first (same protocol as cmapss_rul.rs), then fuse for the final.
    // Held-out: fold FD001 train, solve at each λ, score the held-out slice.
    let fds: [&str; 4] = ["001", "002", "003", "004"];
    let all: Vec<Vec<Vec<Row>>> = fds
        .iter()
        .map(|d| load(&format!("{dir}/train_FD{d}.txt")))
        .collect();

    // λ sweep on FD001 20% held-out
    let mut best = (f64::INFINITY, 0.0f64);
    let mut x_all_fd1 = Vec::new();
    let mut y_all_fd1 = Vec::new();
    for eng in &all[0] {
        let max_rul = eng.len() as f64;
        for t_i in WINDOW..=eng.len() {
            let w: Vec<[f64; 21]> = eng[t_i - WINDOW..t_i].iter().map(|r| r.sensors).collect();
            x_all_fd1.extend(win_feats(&w));
            y_all_fd1.push(((max_rul - t_i as f64).min(RUL_CAP)) as f32);
        }
    }
    let n1 = y_all_fd1.len();
    let hold = n1 * 8 / 10;
    for &lambda in &[300.0, 1000.0, 3000.0, 10000.0] {
        let head = FoldTrainer::fit(
            &x_all_fd1[..hold * N_FEATURES],
            &y_all_fd1[..hold],
            hold,
            N_FEATURES,
            1,
            lambda,
            true,
        );
        let p = head.predict(&x_all_fd1[hold * N_FEATURES..], n1 - hold);
        let rmse = (0..(n1 - hold))
            .map(|i| (p[i] - y_all_fd1[hold + i] as f64).powi(2))
            .sum::<f64>()
            / (n1 - hold).max(1) as f64;
        let rmse = rmse.sqrt();
        println!("- FD001-only λ={lambda:<7} held-out {rmse:.3}");
        if rmse < best.0 {
            best = (rmse, lambda);
        }
    }
    let (_, best_lambda) = best;
    println!("# selected λ={best_lambda}");

    // Fused trainer: all 4 datasets folded, one solve
    let mut fused = FoldTrainer::new(N_FEATURES, 1, best_lambda, true);
    let mut total = 0usize;
    for (i, engs) in all.iter().enumerate() {
        let (n, _) = fold_dataset(&mut fused, engs);
        println!(
            "# FD{}: {n} windows folded into the fused accumulator",
            fds[i]
        );
        total += n;
    }
    let head = fused.solve(None);
    println!("# fused solve on {total} windows (one Cholesky)");

    // FD001 test
    let test = load(&format!("{dir}/test_FD001.txt"));
    let true_rul: Vec<f64> = BufReader::new(File::open(format!("{dir}/RUL_FD001.txt")).unwrap())
        .lines()
        .filter_map(|l| l.unwrap().trim().parse().ok())
        .collect();
    let mut preds = Vec::new();
    for eng in &test {
        let t = eng.len();
        let start = t.saturating_sub(WINDOW);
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
    println!("| fused 4-dataset ridge λ={best_lambda} | {rmse:.3} | {score:.1} |");
    println!("| FD001-only ridge (cmapss_rul) | 14.416 | — |");
    println!("| Dual-Mixer | ~13.0 | ~250 |");
    println!(
        "→ {}",
        if rmse < 14.416 {
            "BEATS FD001-only — cross-condition transfer works"
        } else {
            "no transfer gain"
        }
    );
}
