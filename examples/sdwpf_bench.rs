//! **sdwpf_bench** — castfold on the KDD Cup 2022 wind power forecasting benchmark (SDWPF).
//!
//! SDWPF: 134 wind turbines, 10-minute SCADA data over ~245 days.
//! Evaluation metric (KDD Cup 2022): `Score = (MAE + RMSE) / 2` on normalised active power.
//!
//! ## Protocol
//!
//! The data is split by site (107 train, 27 test) matching `windcast_stream`'s zero-shot
//! evaluation. Each train turbine is folded independently with `CastFold::fold_stamped`, then
//! all 107 per-turbine models are merged exactly via `CastFold::merge`. The merged model
//! forecasts the 27 held-out turbines zero-shot.
//!
//! Power is normalised by the turbine's max training power (proxy for rated capacity).
//! Score = (MAE + RMSE) / 2 on [0,1]-normalised power, ×1000 for KDD Cup comparison.
//!
//! ## KDD Cup 2022 baselines (temporal split on 2 years of data)
//!
//! | Model | Score ×1000 |
//! |---|---|
//! | GRU baseline | 47.850 |
//! | Winner — BlueFors | 44.917 |
//!
//! **Note:** The available data runs 245 days vs the KDD Cup's 2 years, and the evaluation
//! uses a site-split (harder: unseen turbines). Scores are on the same metric axis but are not
//! a direct paired comparison.

use modelfold::cast::metrics::{mae, rmse};
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;
use rayon::prelude::*;

// WindFM column layout — the SDWPF converter writes this schema.
const VARS: [&str; 6] = [
    "wind_speed",
    "wind_direction",
    "power",
    "density",
    "temperature",
    "pressure",
];

const CLIP: f64 = 5.0;
const EPS: f64 = 1e-6;

/// Quantizer: per-variable two-stage Lloyd codebook.
const K1: usize = 48;
const K2: usize = 12;

/// Autoregressive context depth.
const HIST: usize = 3;

/// Order cap — bounds memory while keeping merge exact.
const ORDER_CAP: usize = 6;

/// Forecast config.
const LOOKBACK: usize = 144; // 1 day at 10-min resolution
const HORIZON: usize = 144; // 1 day forecast (144 × 10 min = 24 h)
const TRAIN_WIN: usize = 2016; // 2 weeks per fold chunk

// ---------------------------------------------------------------------------
// Feature helpers
// ---------------------------------------------------------------------------

fn stamp_of(ts: &str) -> Vec<u32> {
    let date = ts.split(' ').next().unwrap_or("");
    let time = ts.split(' ').nth(1).unwrap_or("00:00:00");
    let mut d = date.split('-');
    let _yr: u32 = d.next().and_then(|s| s.parse().ok()).unwrap_or(2020);
    let mo: u32 = d.next().and_then(|s| s.parse().ok()).unwrap_or(1);
    let da: u32 = d.next().and_then(|s| s.parse().ok()).unwrap_or(1);
    let hh: u32 = time
        .split(':')
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    vec![mo.min(63), da.min(63), hh.min(63)]
}

/// Direction as `(sin, cos)`. Returns (matrix, power column index in new matrix).
fn build(cols: &[Vec<f64>]) -> (Vec<Vec<f64>>, usize) {
    let rad: Vec<f64> = cols[1].iter().map(|d| d.to_radians()).collect();
    let mut m = vec![cols[0].clone()];
    m.push(rad.iter().map(|r| r.sin()).collect());
    m.push(rad.iter().map(|r| r.cos()).collect());
    for c in &cols[2..] {
        m.push(c.clone());
    }
    // After build: [Wspd(0), sin(1), cos(2), power(3), density(4), temp(5), pressure(6)]
    (m, 3usize)
}

fn wfit(cols: &[Vec<f64>], start: usize, len: usize) -> Window {
    let mut w = Window::fit(cols, start, len, CLIP);
    for s in &mut w.std {
        *s += EPS - 1e-5;
    }
    w
}

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

fn data_root() -> String {
    format!(
        "{}/projects/fold/benchmarks/intl/sdwpf",
        std::env::var("HOME").unwrap_or_default()
    )
}

fn list_csvs(dir: &str) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{dir}: {e}"))
        .filter_map(|e| e.ok())
        .map(|e| e.path().to_string_lossy().to_string())
        .filter(|p| p.ends_with(".csv"))
        .collect();
    v.sort();
    v
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let root = data_root();
    let train_dir = format!("{root}/train");
    let test_dir = format!("{root}/test");
    let train_files = list_csvs(&train_dir);
    let test_files = list_csvs(&test_dir);
    eprintln!(
        "SDWPF root: {root} | train: {} turbines | test: {} turbines",
        train_files.len(),
        test_files.len()
    );

    // ---- stage 1: fit the tokenizer on a strided sample across train sites
    let t0 = std::time::Instant::now();
    let mut sample: Vec<Vec<f64>> = Vec::new();
    for p in train_files
        .iter()
        .step_by((train_files.len() / 16 + 1).max(1))
    {
        let csv = Csv::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
        let cols = csv.select(&VARS);
        let (m, _pwr) = build(&cols);
        if sample.is_empty() {
            sample = vec![Vec::new(); m.len()];
        }
        let n = m[0].len();
        let mut s = 0usize;
        while s + TRAIN_WIN <= n {
            let w = wfit(&m, s, TRAIN_WIN);
            for (v, c) in m.iter().enumerate() {
                sample[v].extend(c[s..s + TRAIN_WIN].iter().map(|&x| w.norm(v, x)));
            }
            s += TRAIN_WIN * 6;
        }
    }
    let q = Quantizer::fit(&sample, K1, K2, 12, Coding::Delta);
    eprintln!(
        "[1/3] tokenizer: {} slots, fit on {} rows in {:.2}s",
        q.slots(),
        sample[0].len(),
        t0.elapsed().as_secs_f64()
    );
    drop(sample);

    // ---- stage 2: fold every train turbine, merge all
    let t1 = std::time::Instant::now();
    let mut model = CastFold::with_order(&q, HIST, ORDER_CAP);
    let mut folded = 0usize;
    let threads = rayon::current_num_threads();

    for (ci, chunk) in train_files.chunks(threads).enumerate() {
        let shards: Vec<(CastFold, usize)> = chunk
            .par_iter()
            .map(|p| {
                let csv = Csv::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
                let cols = csv.select(&VARS);
                let (m, _pwr) = build(&cols);
                let stamps: Vec<Vec<u32>> = csv.stamps.iter().map(|s| stamp_of(s)).collect();
                let n = m[0].len();
                let mut local = CastFold::with_order(&q, HIST, ORDER_CAP);
                let mut rows = 0usize;
                let mut s = 0usize;
                while s + TRAIN_WIN <= n {
                    let w = wfit(&m, s, TRAIN_WIN);
                    let norm: Vec<Vec<f64>> = m
                        .iter()
                        .enumerate()
                        .map(|(v, c)| c[s..s + TRAIN_WIN].iter().map(|&x| w.norm(v, x)).collect())
                        .collect();
                    local.fold_stamped(&q, &norm, &stamps[s..s + TRAIN_WIN]);
                    rows += TRAIN_WIN;
                    s += TRAIN_WIN;
                }
                (local, rows)
            })
            .collect();
        for (sh, sh_rows) in &shards {
            model.merge(sh);
            folded += sh_rows;
        }
        eprintln!(
            "  [chunk {}] {} shards, {} rows",
            ci + 1,
            shards.len(),
            folded
        );
    }
    let fold_s = t1.elapsed().as_secs_f64();
    let sig: i64 = model.signature().iter().map(|x| x.0).sum();
    eprintln!(
        "[2/3] folded {} turbine-rows in {:.1}s ({:.0} rows/s), counts {}",
        folded,
        fold_s,
        folded as f64 / fold_s,
        sig
    );
    let reader = model.reader();
    eprintln!(
        "  frozen model: {:.2} MB",
        reader.size_bytes() as f64 / 1_048_576.0
    );

    // ---- stage 3: zero-shot forecast on held-out test turbines
    let t2 = std::time::Instant::now();
    let opt = Sampling {
        temperature: 1.0,
        top_k: 1,
        count: 1,
        seed: 123,
        mean: true,
    };

    struct Score {
        mae: f64,
        rmse: f64,
        p_mae: f64,
        p_rmse: f64,
        mae_kw: f64,
        rmse_kw: f64,
    }

    let results: Vec<Score> = test_files
        .par_iter()
        .map(|p| {
            let csv = Csv::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
            let cols = csv.select(&VARS);
            let (m, pwr) = build(&cols);
            let stamps: Vec<Vec<u32>> = csv.stamps.iter().map(|s| stamp_of(s)).collect();
            let n = m[0].len();

            // Normalise power by training max (use first 85% as the training portion).
            let train_end = (n as f64 * 0.85) as usize;
            let rated = m[pwr][..train_end]
                .iter()
                .copied()
                .fold(0.0, f64::max)
                .max(1.0);

            // Test origins.
            let test_start = train_end.max(LOOKBACK + HIST + 2);
            let origins: Vec<usize> = (test_start..n - HORIZON).step_by(48).collect();
            if origins.is_empty() {
                return Score {
                    mae: 0.0,
                    rmse: 0.0,
                    p_mae: 0.0,
                    p_rmse: 0.0,
                    mae_kw: 0.0,
                    rmse_kw: 0.0,
                };
            }

            let mut mae_sum = 0.0;
            let mut rmse_sum = 0.0;
            let mut p_mae_sum = 0.0;
            let mut p_rmse_sum = 0.0;
            let mut mae_kw_sum = 0.0;
            let mut rmse_kw_sum = 0.0;
            let mut cnt = 0u32;

            for &o in &origins {
                let prefix: Vec<Vec<f64>> = m.iter().map(|c| c[..o].to_vec()).collect();
                let w = wfit(&prefix, o - LOOKBACK, LOOKBACK);
                let norm = w.apply(&prefix);

                let pt = reader.forecast_stamped(&q, &norm, &stamps, o, HORIZON, &opt);
                let pred: Vec<Vec<f64>> = pt
                    .steps
                    .iter()
                    .map(|s| vec![w.denorm(pwr, s[pwr]).max(0.0)])
                    .collect();
                let truth: Vec<Vec<f64>> =
                    (0..HORIZON).map(|h| vec![m[pwr][o + h].max(0.0)]).collect();

                // Normalised [0,1] score.
                let pn: Vec<Vec<f64>> = pred.iter().map(|s| vec![s[0] / rated]).collect();
                let tn: Vec<Vec<f64>> = truth.iter().map(|s| vec![s[0] / rated]).collect();
                mae_sum += mae(&pn, &tn);
                rmse_sum += rmse(&pn, &tn);

                // Raw kW.
                let pk: Vec<Vec<f64>> = pred.iter().map(|s| vec![s[0]]).collect();
                let tk: Vec<Vec<f64>> = truth.iter().map(|s| vec![s[0]]).collect();
                mae_kw_sum += mae(&pk, &tk);
                rmse_kw_sum += rmse(&pk, &tk);

                // Persistence.
                let last_val = (m[pwr][o - 1] / rated).max(0.0);
                let persist: Vec<Vec<f64>> = vec![vec![last_val]; HORIZON];
                p_mae_sum += mae(&persist, &tn);
                p_rmse_sum += rmse(&persist, &tn);
                cnt += 1;
            }
            Score {
                mae: mae_sum / cnt as f64,
                rmse: rmse_sum / cnt as f64,
                p_mae: p_mae_sum / cnt as f64,
                p_rmse: p_rmse_sum / cnt as f64,
                mae_kw: mae_kw_sum / cnt as f64,
                rmse_kw: rmse_kw_sum / cnt as f64,
            }
        })
        .collect();

    let eval_s = t2.elapsed().as_secs_f64();
    let n_test = results.len();

    let avg_mae = results.iter().map(|s| s.mae).sum::<f64>() / n_test as f64;
    let avg_rmse = results.iter().map(|s| s.rmse).sum::<f64>() / n_test as f64;
    let avg_p_mae = results.iter().map(|s| s.p_mae).sum::<f64>() / n_test as f64;
    let avg_p_rmse = results.iter().map(|s| s.p_rmse).sum::<f64>() / n_test as f64;
    let avg_kw_mae = results.iter().map(|s| s.mae_kw).sum::<f64>() / n_test as f64;
    let avg_kw_rmse = results.iter().map(|s| s.rmse_kw).sum::<f64>() / n_test as f64;

    let score = (avg_mae + avg_rmse) / 2.0;
    let score_x1k = score * 1000.0;
    let p_score = (avg_p_mae + avg_p_rmse) / 2.0;
    let p_score_x1k = p_score * 1000.0;

    let beat_persist = score < p_score;

    // ---- Report
    println!();
    println!("# SDWPF KDD Cup 2022 Benchmark — castfold (zero-shot, site-split)");
    println!(
        "- train: {} turbines, test: {} held-out turbines",
        train_files.len(),
        n_test
    );
    println!(
        "- horizon: {} steps ({}h), lookback: {} steps ({}h)",
        HORIZON,
        HORIZON * 10 / 60,
        LOOKBACK,
        LOOKBACK * 10 / 60
    );
    println!("- power normalised by training max per turbine");
    println!("- evaluated in {eval_s:.1}s");
    println!();

    println!(
        "## Absolute error (kW, averaged over {} held-out turbines)",
        n_test
    );
    println!("| Metric | Value |");
    println!("|---|---|");
    println!("| MAE | {avg_kw_mae:.1} kW |");
    println!("| RMSE | {avg_kw_rmse:.1} kW |");
    println!();

    println!("## Normalised error ([0,1], ×1000)");
    println!("| Model | MAE | RMSE | Score | Score ×1000 |");
    println!("|---|---|---|---|---|");
    println!(
        "| Persistence | {avg_p_mae:.6} | {avg_p_rmse:.6} | {p_score:.6} | {p_score_x1k:.3} |"
    );
    println!("| **castfold (zero-shot)** | **{avg_mae:.6}** | **{avg_rmse:.6}** | **{score:.6}** | **{score_x1k:.3}** |");
    if beat_persist {
        let imp = (1.0 - score / p_score) * 100.0;
        println!("| vs persistence | {:.1}% ↓ |", imp);
    }
    println!();

    println!("## KDD Cup 2022 reference (temporal split, 2-year data)");
    println!("| Model | Score ×1000 | Protocol |");
    println!("|---|---|---|");
    println!("| GRU baseline | 47.850 | temporal, 2 yr |");
    println!("| Winner — BlueFors | 44.917 | temporal, 2 yr |");
    println!("| Persistence | {:.3} | site-split, 245 d |", p_score_x1k);
    println!(
        "| **castfold** | **{:.3}** | **site-split, 245 d** |",
        score_x1k
    );
    println!();
    println!("The KDD Cup's 2-year temporal split is a different protocol than the 245-day");
    println!("site-split used here (unseen turbines → harder). The ×1000 metric axis is the same.");
}
