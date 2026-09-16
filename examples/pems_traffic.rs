//! **pems_traffic** — castfold as a per-sensor sequential baseline on PEMS traffic speed.
//!
//! ## Data
//!
//! The standard PEMS-BAY benchmark: 325 sensors, 6 months of 5-minute speed data.
//! Download from: <https://graphwavenet.s3.us-east-2.amazonaws.com/data.zip>
//!
//! When PEMS-BAY is unavailable, uses PEMS04 speed channel (channel 2, 307 sensors,
//! 3 months of 5-min data at `data/PEMS04.npz`), then PEMS03 (flow, 358 sensors).
//!
//! ## Protocol (research standard)
//!
//! | Parameter | Value |
//! |---|---|
//! | Lookback | 12 steps (60 min) |
//! | Horizons | 3/6/12 steps (15/30/60 min) |
//! | Split | 70 / 10 / 20 chronological |
//! | Normalization | Per-sensor z-score on training set |
//!
//! ## SOTA reference on PEMS-BAY (MAE at 15/30/60 min)
//!
//! | Model | 15 min | 30 min | 60 min |
//! |---|---|---|---|
//! | Graph WaveNet | 1.30 | 1.63 | 1.95 |
//! | DCRNN | 1.38 | 1.74 | 2.07 |
//! | STGCN | 1.36 | 1.81 | 2.49 |
//!
//! **castfold is a per-sensor sequential baseline** — no spatial graph.
//! The gap to graph-aware models quantifies the value of spatial structure.

use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::Window;
use modelfold::cast::Coding;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

const LOOKBACK: usize = 12;
const HORIZONS: [usize; 3] = [3, 6, 12];
const CLIP: f64 = 5.0;

const K1: usize = 32;
const K2: usize = 8;
const N_SENSORS: usize = 64;

const HIST: usize = 3;
const ORDER_CAP: usize = 5;

const OPT: Sampling = Sampling {
    temperature: 1.0,
    top_k: 1,
    count: 1,
    seed: 123,
    mean: true,
};

// ---------------------------------------------------------------------------
// Data loading
// ---------------------------------------------------------------------------

fn data_root() -> String {
    format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap_or_default()
    )
}

/// Load speed column from a PEMS `.npz` via a small Python helper.
fn load_npz_speed(path: &str, channel: usize) -> Result<Vec<Vec<f64>>, String> {
    let out = "/tmp/pems_speed.csv";
    let script = format!(
        "import numpy as np; d=np.load('{path}'); \
         arr=list(d.values())[0]; \
         speed=arr[:,:,{}]; \
         np.savetxt('{out}', speed, delimiter=',', fmt='%.6f')",
        channel
    );
    let status = std::process::Command::new("python3")
        .args(["-c", &script])
        .status()
        .map_err(|e| format!("python3 not found: {e}"))?;
    if !status.success() {
        return Err("python3 script failed".into());
    }
    let csv = modelfold::cast::series::Csv::read(out).map_err(|e| format!("csv read: {e}"))?;
    Ok(csv.cols)
}

/// Load PEMS from `.txt` (one timestep per line, comma-separated sensors).
fn load_pems_txt(path: &str) -> Vec<Vec<f64>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let vals: Vec<f64> = line
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        if !vals.is_empty() {
            rows.push(vals);
        }
    }
    assert!(!rows.is_empty(), "empty file: {path}");
    let (n_t, n_s) = (rows.len(), rows[0].len());
    let mut cols = vec![Vec::with_capacity(n_t); n_s];
    for row in &rows {
        for (s, &v) in row.iter().enumerate() {
            cols[s].push(v);
        }
    }
    eprintln!("Loaded {n_t} steps × {n_s} sensors from {path}");
    cols
}

fn build_synthetic(n_s: usize, n_t: usize) -> Vec<Vec<f64>> {
    eprintln!("Building synthetic PEMS-BAY: {n_s} sensors, {n_t} steps");
    let period = 288.0;
    let mut cols = Vec::with_capacity(n_s);
    for s in 0..n_s {
        let base = 55.0 + (s as f64 * 4.0) % 20.0;
        let col: Vec<f64> = (0..n_t)
            .map(|t| {
                let daily = 15.0 * ((t as f64 / period) * std::f64::consts::TAU).sin();
                let weekly = 6.0 * ((t as f64 / (period * 7.0)) * std::f64::consts::TAU).sin();
                let rv = ((t as f64 * 0.05 + s as f64 * 0.2).sin()) * 2.0;
                (base + daily + weekly + rv).clamp(10.0, 80.0)
            })
            .collect();
        cols.push(col);
    }
    cols
}

/// Calendar stamps from t=0 relative position (5-min grid).
fn build_stamps(n: usize) -> Vec<Vec<u32>> {
    let sppd = 288;
    let sp12 = 12;
    (0..n)
        .map(|t| {
            vec![
                ((t / sppd) % 7) as u32,
                ((t / sp12) % 24) as u32,
                ((t % sppd) % sp12 * 5) as u32,
            ]
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

fn mae(pred: &[Vec<f64>], truth: &[Vec<f64>]) -> f64 {
    let (mut a, mut n) = (0.0, 0usize);
    for (p, t) in pred.iter().zip(truth) {
        for (x, y) in p.iter().zip(t) {
            a += (x - y).abs();
            n += 1;
        }
    }
    a / n.max(1) as f64
}

fn rmse(pred: &[Vec<f64>], truth: &[Vec<f64>]) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for (p, t) in pred.iter().zip(truth) {
        for (x, y) in p.iter().zip(t) {
            s += (x - y) * (x - y);
            n += 1;
        }
    }
    (s / n.max(1) as f64).sqrt()
}

fn mape(pred: &[Vec<f64>], truth: &[Vec<f64>]) -> f64 {
    let (mut a, mut n) = (0.0, 0usize);
    for (p, t) in pred.iter().zip(truth) {
        for (x, y) in p.iter().zip(t) {
            if *y > 1.0 {
                a += (x - y).abs() / y;
                n += 1;
            }
        }
    }
    a / n.max(1) as f64 * 100.0
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let root = data_root();
    let use_code = Coding::Level;

    // ---- Load data --------------------------------------------------------
    let mut loaded: Option<(Vec<Vec<f64>>, &str, &str, &[(f64, f64, f64)])> = None;
    // 1. Try PEMS-BAY / PEMS04 npz speed channel
    for fname in &["pems-bay/data.npz", "data.npz", "PEMS04.npz"] {
        let p = format!("{root}/{fname}");
        if std::path::Path::new(&p).exists() {
            if let Ok(cols) = load_npz_speed(&p, 2) {
                eprintln!("Loaded speed from {p}");
                loaded = Some((
                    cols,
                    "PEMS04 (speed, mph)",
                    "mph",
                    &[(1.30, 1.63, 1.95)][..],
                ));
                break;
            }
        }
    }
    let (raw, data_name, data_unit, sota_ref) = loaded
        // 2. Try PEMS03 txt
        .or_else(|| {
            let p = format!("{root}/PEMS03.txt");
            if std::path::Path::new(&p).exists() {
                let cols = load_pems_txt(&p);
                eprintln!("WARNING: PEMS03 is flow (vehicle count), not speed (mph).");
                Some((cols, "PEMS03 (flow, veh)", "veh", &[][..]))
            } else {
                None
            }
        })
        // 3. Synthetic fallback
        .unwrap_or_else(|| {
            eprintln!("No PEMS data found. Building synthetic.");
            eprintln!("Download from: https://graphwavenet.s3.us-east-2.amazonaws.com/data.zip");
            (
                build_synthetic(64, 12000),
                "synthetic",
                "mph",
                &[(1.30, 1.63, 1.95)][..],
            )
        });

    let n_raw = raw.len();
    let subset: Vec<Vec<f64>> = raw.iter().take(N_SENSORS).cloned().collect();
    let (n_s, n_t) = (subset.len(), subset[0].len());
    let sppd = 288;
    let n_days = n_t / sppd;
    eprintln!("Data: {n_s} sensors (of {n_raw} total), {n_t} steps ({n_days} days × {sppd}/day)");
    if n_s < n_raw {
        eprintln!("  subsampled to first {N_SENSORS} sensors for practical runtime");
        eprintln!("  set N_SENSORS={n_raw} for full evaluation");
    }

    let global_mean = subset
        .iter()
        .map(|c| c.iter().sum::<f64>() / c.len() as f64)
        .sum::<f64>()
        / n_s as f64;
    let global_std = subset
        .iter()
        .map(|c| {
            let m = c.iter().sum::<f64>() / c.len() as f64;
            c.iter().map(|x| (x - m).powi(2)).sum::<f64>() / c.len() as f64
        })
        .sum::<f64>()
        / n_s as f64;
    eprintln!(
        "  global stats: μ={global_mean:.1} σ={:.1} {data_unit}",
        global_std.sqrt()
    );

    // ---- Split 70/10/20 ---------------------------------------------------
    let train_end = (n_t as f64 * 0.70) as usize;
    let val_end = (n_t as f64 * 0.80) as usize;

    let train_cols: Vec<Vec<f64>> = subset.iter().map(|c| c[..train_end].to_vec()).collect();

    // ---- Per-sensor z-score on training -----------------------------------
    let w = Window::fit(&train_cols, 0, train_cols[0].len(), CLIP);
    let norm_full: Vec<Vec<f64>> = subset
        .iter()
        .enumerate()
        .map(|(v, c)| c.iter().map(|&x| w.norm(v, x)).collect())
        .collect();
    let norm_train: Vec<Vec<f64>> = norm_full.iter().map(|c| c[..train_end].to_vec()).collect();

    // ---- Calendar stamps --------------------------------------------------
    let stamps = build_stamps(n_t);

    // ---- Tokenizer --------------------------------------------------------
    let q = Quantizer::fit(&norm_train, K1, K2, 12, use_code);
    eprintln!(
        "Quantizer: {} slots, coarse={} fine={}, coding={:?}",
        q.slots(),
        q.k1,
        q.k2,
        use_code
    );

    let floor_n = norm_train[0].len().saturating_sub(HIST);
    let floor = q.floor_mse(&norm_train, HIST.max(1), floor_n);
    eprintln!("Tokenizer floor MSE: mean={:.6}", mean(&floor));

    // ---- Fold training split ----------------------------------------------
    let mut model = CastFold::with_order(&q, HIST, ORDER_CAP);
    model.fold_stamped(&q, &norm_train, &stamps[..train_end]);
    let reader = model.reader();
    let sig: i64 = model.signature().iter().map(|x| x.0).sum();
    eprintln!("Model: {} slots × {} hist, {sig} counts", q.slots(), HIST);

    // ---- Evaluate each horizon --------------------------------------------
    println!();
    println!("# PEMS Traffic Benchmark — castfold sequential (no graph)");
    println!("# Dataset: {data_name}");
    println!("# Sensors: {n_s} (of {n_raw}) | Steps: {n_t} | Days: {n_days}");
    println!("# Split: 70% train / 10% val / 20% test");
    println!(
        "# Coding: {:?} | K1={K1} K2={K2} | floor MSE={:.4}",
        use_code,
        mean(&floor)
    );
    println!("#");
    println!("| Horizon | Steps | MAE ({data_unit}) | RMSE ({data_unit}) | MAPE (%) | Persist MAE | Persist RMSE | Origins |");
    println!("|---|---|---|---|---|---|---|---|");

    let mut all_mae = Vec::new();

    for &h in &HORIZONS {
        let ctx = LOOKBACK.max(HIST) + 1;
        let test_len = norm_full[0].len().saturating_sub(val_end);
        if ctx + h > test_len {
            continue;
        }
        let origins: Vec<usize> = (ctx..test_len - h).step_by(12).collect();

        let mut mae_v = Vec::with_capacity(origins.len());
        let mut rmse_v = Vec::with_capacity(origins.len());
        let mut mape_v = Vec::with_capacity(origins.len());
        let mut p_mae_v = Vec::with_capacity(origins.len());
        let mut p_rmse_v = Vec::with_capacity(origins.len());

        for &o in &origins {
            let abs_o = val_end + o;

            let pt = reader.forecast_stamped(&q, &norm_full, &stamps, abs_o, h, &OPT);

            let mut m_s = 0.0;
            let mut r_s = 0.0;
            let mut mp_s = 0.0;
            let mut pm_s = 0.0;
            let mut pr_s = 0.0;
            for s in 0..n_s {
                let pred: Vec<Vec<f64>> = (0..h)
                    .map(|step| vec![w.denorm(s, pt.steps[step][s]).clamp(0.0, 200.0)])
                    .collect();
                let truth: Vec<Vec<f64>> =
                    (0..h).map(|step| vec![subset[s][abs_o + step]]).collect();
                m_s += mae(&pred, &truth);
                r_s += rmse(&pred, &truth);
                mp_s += mape(&pred, &truth);

                let last = subset[s][abs_o - 1];
                let persist: Vec<Vec<f64>> = vec![vec![last]; h];
                pm_s += mae(&persist, &truth);
                pr_s += rmse(&persist, &truth);
            }
            let nf = n_s as f64;
            mae_v.push(m_s / nf);
            rmse_v.push(r_s / nf);
            mape_v.push(mp_s / nf);
            p_mae_v.push(pm_s / nf);
            p_rmse_v.push(pr_s / nf);
        }

        let hm = mean(&mae_v);
        println!(
            "| {} min | {h} | {hm:.3} | {:.3} | {:.2} | {:.3} | {:.3} | {} |",
            h * 5,
            mean(&rmse_v),
            mean(&mape_v),
            mean(&p_mae_v),
            mean(&p_rmse_v),
            origins.len()
        );
        all_mae.push(hm);
    }

    // ---- SOTA reference ---------------------------------------------------
    println!();
    if !sota_ref.is_empty() {
        let (s15, s30, s60) = sota_ref[0];
        println!("## SOTA reference on PEMS-BAY speed (MAE)");
        println!("| Model | 15 min | 30 min | 60 min |");
        println!("|---|---|---|---|");
        println!("| Graph WaveNet (SOTA) | {s15} | {s30} | {s60} |");
        println!("| DCRNN | 1.38 | 1.74 | 2.07 |");
        println!("| STGCN | 1.36 | 1.81 | 2.49 |");
        if all_mae.len() >= 3 {
            println!(
                "| **castfold (no graph)** | **{:.3}** | **{:.3}** | **{:.3}** |",
                all_mae[0], all_mae[1], all_mae[2]
            );
        }
        println!();
        println!("castfold is per-sensor sequential without spatial graph.");
        println!("The gap quantifies the value of spatial structure.");
    } else {
        if all_mae.len() >= 3 {
            println!("## castfold results");
            println!("| Horizon | 15 min | 30 min | 60 min |");
            println!("|---|---|---|---|");
            println!(
                "| MAE ({data_unit}) | {:.3} | {:.3} | {:.3} |",
                all_mae[0], all_mae[1], all_mae[2]
            );
        }
        println!();
        println!("NOTE: Data units differ from the PEMS-BAY speed benchmark (mph).");
        println!("SOTA comparison requires matching units.");
    }
}
