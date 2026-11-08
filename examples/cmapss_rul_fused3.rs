//! C-MAPSS FD001 — RandomLayer(56→1536) + ridge, fused across all 4 sub-datasets, STREAMING.
//! Expand-and-fold during the disk read (never buffer the expanded features): peak memory is
//! one window + the [1537,1537] Gram. Same protocol as cmapss_rul.rs (every-5th-engine held-out).

use modelfold::{FoldTrainer, RandomLayer};
use std::fs::File;
use std::io::{BufRead, BufReader};

const WINDOW: usize = 30;
const RUL_CAP: f64 = 125.0;
const HIDDEN: usize = 1536;
const SENSOR_IDX: [usize; 14] = [1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20];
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
fn window_features(rows: &[Row]) -> [f32; N_FEATURES] {
    let w = rows.len() as f64;
    let t_mean = (w - 1.0) / 2.0;
    let t_var: f64 = (0..rows.len()).map(|i| (i as f64 - t_mean).powi(2)).sum();
    let mut feat = [0.0f32; N_FEATURES];
    for (k, &si) in SENSOR_IDX.iter().enumerate() {
        let vals: Vec<f64> = rows.iter().map(|r| r.sensors[si]).collect();
        let mean = vals.iter().sum::<f64>() / w;
        let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / w;
        let std = var.sqrt();
        let cov: f64 = vals
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as f64 - t_mean) * (v - mean))
            .sum();
        let slope = if t_var > 1e-12 { cov / t_var } else { 0.0 };
        feat[k * 4] = mean as f32;
        feat[k * 4 + 1] = std as f32;
        feat[k * 4 + 2] = slope as f32;
        feat[k * 4 + 3] = *vals.last().unwrap() as f32;
    }
    feat
}

/// Stream engines, collect raw (unnormalized) features per window with val flags.
fn raw_windows(path: &str) -> (Vec<[f32; 56]>, Vec<f64>, Vec<bool>) {
    let mut feats = Vec::new();
    let mut ruls = Vec::new();
    let mut vals = Vec::new();
    let mut n_eng = 0usize;
    let f = File::open(path).unwrap();
    let reader = BufReader::new(f);
    let mut buf: Vec<Row> = Vec::new();
    let mut cur: Option<u32> = None;
    for line in reader.lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let Some(row) = parse_line(&line) else {
            continue;
        };
        if cur.is_some_and(|u| u != row.unit) {
            n_eng += 1;
            let is_val = n_eng.is_multiple_of(5);
            let max_cycle = buf.last().unwrap().cycle as f64;
            for start in 0..=(buf.len() - WINDOW) {
                let w = &buf[start..start + WINDOW];
                let rul = (max_cycle - w.last().unwrap().cycle as f64).min(RUL_CAP);
                feats.push(window_features(w));
                ruls.push(rul);
                vals.push(is_val);
            }
            buf.clear();
        }
        cur = Some(row.unit);
        buf.push(row);
    }
    if !buf.is_empty() {
        n_eng += 1;
        let is_val = n_eng.is_multiple_of(5);
        let max_cycle = buf.last().unwrap().cycle as f64;
        for start in 0..=(buf.len() - WINDOW) {
            let w = &buf[start..start + WINDOW];
            let rul = (max_cycle - w.last().unwrap().cycle as f64).min(RUL_CAP);
            feats.push(window_features(w));
            ruls.push(rul);
            vals.push(is_val);
        }
    }
    (feats, ruls, vals)
}

fn normalize(feats: &[[f32; 56]], is_val: &[bool]) -> (Vec<[f32; 56]>, Vec<f64>, Vec<f64>) {
    let n_fit = is_val.iter().filter(|&&v| !v).count() as f64;
    let mut mean = [0.0f64; 56];
    for (f, &v) in feats.iter().zip(is_val) {
        if !v {
            for i in 0..56 {
                mean[i] += f64::from(f[i]) / n_fit;
            }
        }
    }
    let mut std = [0.0f64; 56];
    for (f, &v) in feats.iter().zip(is_val) {
        if !v {
            for i in 0..56 {
                std[i] += (f64::from(f[i]) - mean[i]).powi(2) / n_fit;
            }
        }
    }
    for s in &mut std {
        *s = s.sqrt().max(1e-6);
    }
    let out: Vec<[f32; 56]> = feats
        .iter()
        .map(|f| {
            let mut o = [0.0f32; 56];
            for i in 0..56 {
                o[i] = ((f64::from(f[i]) - mean[i]) / std[i]) as f32;
            }
            o
        })
        .collect();
    (out, mean.to_vec(), std.to_vec())
}

fn main() {
    let dir = format!(
        "{}/projects/fold/data/cmapss",
        std::env::var("HOME").unwrap()
    );
    let hidden = RandomLayer::new(N_FEATURES, HIDDEN, 0xC0FFEE);

    // FD001: λ selection (every-5th-engine held-out) + normalization stats for test
    let (f1, r1, v1) = raw_windows(&format!("{dir}/train_FD001.txt"));
    let (f1n, f1_mean, f1_std) = normalize(&f1, &v1);
    let mut fit = FoldTrainer::new(HIDDEN, 1, 1.0, true);
    let mut val_x = Vec::new();
    let mut val_y = Vec::new();
    for ((f, r), v) in f1n.iter().zip(&r1).zip(&v1) {
        if *v {
            val_x.extend_from_slice(&hidden.map(f, 1));
            val_y.push(*r);
        } else {
            fit.fold(&hidden.map(f, 1), &[*r as f32], 1);
        }
    }
    let mut best = (f64::INFINITY, 1.0f64);
    for &lambda in &[300.0, 1000.0, 3000.0, 10000.0] {
        let head = fit.solve(Some(lambda));
        let p = head.predict(&val_x, val_y.len());
        let rmse = (0..val_y.len())
            .map(|i| (p[i] - val_y[i]).powi(2))
            .sum::<f64>()
            / val_y.len().max(1) as f64;
        let rmse = rmse.sqrt();
        println!("- FD001-only λ={lambda:<7} held-out {rmse:.3}");
        if rmse < best.0 {
            best = (rmse, lambda);
        }
    }
    let (_, best_lambda) = best;
    println!("# selected λ={best_lambda}");

    // Fused: each dataset normalized by ITS OWN stats, folded into one accumulator
    let mut fused = FoldTrainer::new(HIDDEN, 1, 1.0, true);
    let mut total = 0usize;
    for ds in ["001", "002", "003", "004"] {
        let (f, r, v) = raw_windows(&format!("{dir}/train_FD{ds}.txt"));
        let (fn_, _, _) = normalize(&f, &v);
        let mut n = 0;
        for ((x, rr), vv) in fn_.iter().zip(&r).zip(&v) {
            if !vv {
                fused.fold(&hidden.map(x, 1), &[*rr as f32], 1);
                n += 1;
            }
        }
        println!("# FD{ds}: {n} windows folded");
        total += n;
    }
    let head = fused.solve(Some(best_lambda));
    println!("# fused solve on {total} windows");

    // FD001 test, normalized by FD001 stats
    let mut test_engines: Vec<Vec<Row>> = Vec::new();
    let f = File::open(format!("{dir}/test_FD001.txt")).unwrap();
    let reader = BufReader::new(f);
    let mut buf: Vec<Row> = Vec::new();
    let mut cur: Option<u32> = None;
    for line in reader.lines() {
        let Some(row) = parse_line(&line.unwrap()) else {
            continue;
        };
        if cur.is_some_and(|u| u != row.unit) {
            test_engines.push(std::mem::take(&mut buf));
        }
        cur = Some(row.unit);
        buf.push(row);
    }
    if !buf.is_empty() {
        test_engines.push(buf);
    }
    let true_rul: Vec<f64> = BufReader::new(File::open(format!("{dir}/RUL_FD001.txt")).unwrap())
        .lines()
        .filter_map(|l| l.unwrap().trim().parse().ok())
        .collect();
    let mut preds = Vec::new();
    for eng in &test_engines {
        let t = eng.len();
        let start = t.saturating_sub(WINDOW);
        let raw = window_features(&eng[start..t]);
        let mut x = [0.0f32; 56];
        for i in 0..56 {
            x[i] = ((f64::from(raw[i]) - f1_mean[i]) / f1_std[i]) as f32;
        }
        preds.push(head.predict(&hidden.map(&x, 1), 1)[0].clamp(0.0, RUL_CAP));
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
    println!("| fused 4-dataset (streaming) λ={best_lambda} | {rmse:.3} | {score:.1} |");
    println!("| FD001-only (cmapss_rul) | 14.416 | — |");
    println!("| Dual-Mixer | ~13.0 | ~250 |");
    println!(
        "→ {}",
        if rmse < 14.416 {
            "BEATS FD001-only — transfer works"
        } else {
            "no transfer gain"
        }
    );
}
