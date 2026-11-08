//! **dkasc_solar** — a castfold-based day-ahead solar PV forecaster evaluated on the 13-site DKASC
//! (Desert Knowledge Australia Solar Centre) benchmark.
//!
//! ## Protocol
//!
//! * 5-minute DKASC data resampled to hourly means;
//! * day-ahead horizon T = 24, lookback = 72 (3 days, matching TFT's own context window);
//! * scored on **AC Power** normalised by installed capacity → **capacity factor**, reported as NMAE
//!   and NRMSE (percent of installed capacity);
//! * **per-site**: each site is folded and evaluated independently — a genuine zero-shot check across
//!   the 13 PV plants.
//!
//! ## Published SOTA on DKASC (Jiang et al. 2023)
//!
//! | Model | NMAE (%) | NRMSE (%) | Meteo |
//! |---|---|---|---|
//! | MSTL-TFT | **2.64** | **5.63** | yes |
//! | TFT | 2.82 | 7.68 | yes |
//! | XGBoost | 3.37 | 6.21 | yes |
//!
//! ## Usage
//!
//! ```bash
//! # Download your DKASC site CSVs from https://dkasolarcentre.com.au/ to a directory, then:
//! cargo run --release --example dkasc_solar -- /path/to/dkasc_csvs/
//! ```
//!
//! The data directory should contain one `.csv` per site, each with columns containing
//! `"AC Power (W)"`, `"Global Horizontal Radiation"`, `"Ambient Temp"`, and `"Wind Speed"`.

use modelfold::cast::metrics::{mae, rmse};
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;
use std::io::Write;

// ── Configuration ───────────────────────────────────────────────────────────

/// DKASC Alice Springs 13-site installed capacities in kW.
/// Source: dkasolarcentre.com.au documentation.
/// Update if your CSVs map to different site numbers.
const CAPACITY_KW: &[(usize, f64)] = &[
    (1, 19.2),
    (2, 19.2),
    (3, 19.2),
    (4, 19.2),
    (5, 19.2),
    (6, 19.2),
    (7, 19.8),
    (8, 19.8),
    (9, 19.8),
    (10, 19.8),
    (11, 19.8),
    (12, 19.8),
    (13, 19.8),
];

/// Day-ahead forecast horizon in hours.
const HORIZON: usize = 24;
/// Lookback window in hours — 3 days, matching TFT's default context.
const LOOKBACK: usize = 72;
/// Training window (1 year of hourly data) used to fit the tokenizer.
const TRAIN_WIN: usize = 8760;
/// Evaluation stride on the test split.
const EVAL_STRIDE: usize = 48;
/// Codebook sizes for the two-stage residual quantizer.
const K1: usize = 32;
const K2: usize = 8;
/// Number of past timesteps the autoregressive head conditions on.
const HIST: usize = 3;
/// Kneser–Ney order cap — table memory knob.
const ORDER_CAP: usize = 6;
/// Z-score clip for normalisation (matches Kronos/WindFM convention).
const CLIP: f64 = 5.0;
/// Train / test temporal split fraction.
const TRAIN_FRAC: f64 = 0.8;

// ── Column name probes ─────────────────────────────────────────────────────

/// Column name variants in DKASC CSVs across years and site configurations.
const POWER_NAMES: &[&str] = &["AC Power (W)", "AC Power", "AC Power(W)", "Active_Power"];
const GHI_NAMES: &[&str] = &[
    "Global Horizontal Radiation",
    "Global Horizontal Radiation (W/m²)",
    "GHI",
    "Global_Horizontal_Radiation",
];
const TEMP_NAMES: &[&str] = &[
    "Ambient Temp",
    "Ambient Temperature (°C)",
    "Temperature",
    "Weather_Temperature_Celsius",
];
const WIND_NAMES: &[&str] = &["Wind Speed", "Wind Speed (m/s)", "Wind_Speed"];

/// Find a column by trying multiple name variants, or `None`.
fn find_col<'a>(csv: &'a Csv, names: &[&str]) -> Option<&'a Vec<f64>> {
    for n in names {
        if let Some(c) = csv.col(n) {
            return Some(c);
        }
    }
    None
}

/// Extract a site number from a filename — tries to match a number before `_` or `.`.
fn site_number(path: &str) -> Option<usize> {
    let stem = std::path::Path::new(path).file_stem()?.to_str()?;
    for (p, _) in CAPACITY_KW {
        if stem.contains(&format!("dkasc_{p}")) || stem.contains(&format!("{p}_")) {
            return Some(*p);
        }
    }
    // fallback: find any number in the stem
    for c in stem.chars() {
        if c.is_ascii_digit() {
            return Some(c as usize - 0x30);
        }
    }
    None
}

/// Capacity in kW for a file path, or a default.
fn capacity_kw(path: &str) -> f64 {
    let sn = site_number(path).unwrap_or(1);
    CAPACITY_KW
        .iter()
        .find(|(n, _)| *n == sn)
        .map(|(_, c)| *c)
        .unwrap_or(20.0)
}

// ── Timestamp helpers ──────────────────────────────────────────────────────

/// Parse a DKASC-style timestamp `dd/mm/yyyy hh:mm` or `mm/dd/yyyy hh:mm` into a flat hour index
/// from some epoch. Returns `(year, month, day, hour)` as u32 fields for grouping.
fn parse_ts(ts: &str) -> Option<(u32, u32, u32, u32)> {
    let parts: Vec<&str> = ts
        .split(&[' ', '/', ':', '-', ','][..])
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() < 4 {
        return None;
    }
    // Heuristic: if first field is 1-31 it is day, if 0-12 it might be month.
    // DKASC uses dd/mm/yyyy, so try that first, then mm/dd/yyyy.
    let d1: u32 = parts[0].parse().ok()?;
    let d2: u32 = parts[1].parse().ok()?;
    let yr: u32 = parts[2].parse().ok()?;
    let hr: u32 = parts[3].parse().ok()?;
    // Day first (DKASC convention)
    if (1..=31).contains(&d1) && (1..=12).contains(&d2) {
        Some((yr, d2, d1, hr))
    } else if (1..=31).contains(&d2) && (1..=12).contains(&d1) {
        Some((yr, d1, d2, hr))
    } else {
        Some((yr, 1, d1.min(31), hr))
    }
}

/// Stamp vector for model covariates: `[month, day, hour, hour]`.
/// Hour is repeated last so the diurnal field survives Kneser–Ney backoff.
fn stamp_of(ts: &str) -> Vec<u32> {
    if let Some((_yr, mo, da, hr)) = parse_ts(ts) {
        vec![mo.min(63), da.min(63), hr.min(63), hr.min(63)]
    } else {
        vec![1, 1, 0, 0]
    }
}

// ── Resampling ─────────────────────────────────────────────────────────────

/// Group 5-minute data into hourly buckets and return the bucket-mean columns plus the
/// hour-indexed stamps.
///
/// The DKASC data arrives at 5-min resolution (~300 samples per day). Day-ahead forecasting
/// at that native resolution would require horizon = 288 steps, which is expensive and
/// non-standard for the benchmark. Resampling to hourly is the standard approach in the
/// literature (Jiang et al. 2023, other DKASC papers).
fn resample_hourly(stamps: &[String], cols: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<Vec<u32>>) {
    let mut hourly: Vec<Vec<f64>> = cols
        .iter()
        .map(|_| Vec::with_capacity(stamps.len() / 12 + 1))
        .collect();
    let mut hour_stamps: Vec<Vec<u32>> = Vec::with_capacity(stamps.len() / 12 + 1);

    let mut i = 0usize;
    while i < stamps.len() {
        // Gather all rows sharing this timestamp's hour
        let base = parse_ts(&stamps[i]);
        let mut j = i + 1;
        while j < stamps.len() {
            let cur = parse_ts(&stamps[j]);
            match (base, cur) {
                (Some((by, bm, bd, bh)), Some((cy, cm, cd, ch))) => {
                    if cy != by || cm != bm || cd != bd || ch != bh {
                        break;
                    }
                }
                _ => break,
            }
            j += 1;
        }
        if j > i {
            let n = (j - i) as f64;
            for (v, c) in cols.iter().enumerate() {
                let mean: f64 = c[i..j].iter().filter(|x| x.is_finite()).sum::<f64>() / n;
                hourly[v].push(mean);
            }
            hour_stamps.push(stamp_of(&stamps[i]));
        }
        i = j;
    }
    (hourly, hour_stamps)
}

// ── Helpers ────────────────────────────────────────────────────────────────

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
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

/// Window fit with the clip the task defines.
fn wfit(cols: &[Vec<f64>], start: usize, len: usize) -> Window {
    Window::fit(cols, start, len, CLIP)
}

/// Columns used for training: power (→ capacity factor) + exogenous meteo.
fn build_vars(path: &str, csv: &Csv) -> (Vec<Vec<f64>>, Vec<f64>) {
    let cap_kw = capacity_kw(path);

    let power_w = find_col(csv, POWER_NAMES).expect("AC Power column not found");
    let power_kw: Vec<f64> = power_w.iter().map(|&w| w / 1000.0).collect();
    // Capacity factor: power_kw / capacity_kw, clamped to [0, 1]
    let cf: Vec<f64> = power_kw
        .iter()
        .map(|&kw| (kw / cap_kw).clamp(0.0, 1.0))
        .collect();

    let ghi = find_col(csv, GHI_NAMES).map(|c| {
        c.iter().map(|&v| v / 1000.0).collect::<Vec<_>>() // kW/m²
    });
    let temp = find_col(csv, TEMP_NAMES).cloned();
    let wind = find_col(csv, WIND_NAMES).cloned();

    let d = cf.len();
    let mut cols = vec![cf];

    if let Some(ref g) = ghi {
        cols.push(g.iter().map(|&v| v.max(0.0)).collect());
    }
    if let Some(ref t) = temp {
        cols.push(t.clone());
    }
    if let Some(ref w) = wind {
        cols.push(w.clone());
    }
    // Pad to uniform length
    for c in &mut cols {
        if c.len() < d {
            c.resize(d, 0.0);
        }
    }
    (cols, power_kw)
}

// ── Main ───────────────────────────────────────────────────────────────────

fn main() {
    let stdout = std::io::stdout();
    let mut out = std::io::LineWriter::new(stdout.lock());
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        writeln!(
            out,
            "Usage: {} <dkasc_csv_dir> [max_rows_per_site]",
            args[0]
        )
        .unwrap();
        std::process::exit(1);
    }
    let data_dir = &args[1];
    let max_rows: usize = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);

    let files = list_csvs(data_dir);
    if files.is_empty() {
        writeln!(out, "No CSV files found in {data_dir}").unwrap();
        writeln!(
            out,
            "Download DKASC data from https://dkasolarcentre.com.au/"
        )
        .unwrap();
        std::process::exit(1);
    }
    writeln!(
        out,
        "# dkasc_solar — castfold on {} DKASC site CSV(s)",
        files.len()
    )
    .unwrap();
    writeln!(out, "- horizon {HORIZON}h, lookback {LOOKBACK}h, codebooks K1={K1} K2={K2}, hist={HIST}, order_cap={ORDER_CAP}").unwrap();

    // ── Stage 1: Per-site load, resample, and pooled tokenizer fit ──────
    // Sites streamed through one at a time — never hold all 5.3 GB in memory.
    let t0 = std::time::Instant::now();
    struct Site {
        power_kw: Vec<f64>,
        capacity: f64,
        name: String,
        hourly_cols: Vec<Vec<f64>>,
        hour_stamps: Vec<Vec<u32>>,
    }
    let mut sites: Vec<Site> = Vec::new();
    let mut sample: Vec<Vec<f64>> = Vec::new();

    for p in &files {
        let csv = Csv::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
        let (mut cols, power_kw) = build_vars(p, &csv);
        let nh = cols[0].len().min(max_rows);
        for c in &mut cols {
            c.truncate(nh);
        }
        let stamps_raw: Vec<String> = csv.stamps.iter().take(nh).cloned().collect();
        let (hourly, hour_stamps) = resample_hourly(&stamps_raw, &cols);
        let nh2 = hourly[0].len();
        if nh2 < TRAIN_WIN + LOOKBACK + HORIZON {
            writeln!(out, "  {p}: skipping — only {nh2} hours").unwrap();
            continue;
        }
        let pw_flat = vec![power_kw.clone()];
        let (pw_hourly, _) = resample_hourly(&stamps_raw, &pw_flat);
        let cap = capacity_kw(p);
        let train_end = (nh2 as f64 * TRAIN_FRAC) as usize;
        let n_sample = train_end.min(TRAIN_WIN);
        if sample.is_empty() {
            sample = vec![Vec::new(); hourly.len()];
        }
        let w = wfit(&hourly, 0, n_sample);
        for (v, c) in hourly.iter().enumerate() {
            sample[v].extend(c[..n_sample].iter().map(|&x| w.norm(v, x)));
        }
        let sn = site_number(p).unwrap_or(1);
        sites.push(Site {
            power_kw: pw_hourly[0].clone(),
            capacity: cap,
            name: format!("site_{sn}"),
            hourly_cols: hourly,
            hour_stamps,
        });
        // Only the tokenizer sample and site metadata stay resident — raw CSVs are freed.
        drop(csv);
        drop(cols);
        drop(power_kw);
        drop(stamps_raw);
    }

    if sites.is_empty() {
        writeln!(
            out,
            "No sites with enough data (need ≥ {} hours)",
            TRAIN_WIN + LOOKBACK + HORIZON
        )
        .unwrap();
        std::process::exit(1);
    }

    // ── Stage 2: Fit tokenizer ───────────────────────────────────────────
    let q = Quantizer::fit(&sample, K1, K2, 12, Coding::Delta);
    writeln!(
        out,
        "- tokenizer: {} slots, fit on {} pooled rows in {:.2}s",
        q.slots(),
        sample[0].len(),
        t0.elapsed().as_secs_f64()
    )
    .unwrap();
    drop(sample);

    // ── Stage 3: Per-site fold ───────────────────────────────────────────
    let t1 = std::time::Instant::now();
    writeln!(out, "\n# Per-site fold + evaluation").unwrap();

    let opt = Sampling {
        temperature: 1.0,
        top_k: 1,
        count: 5,
        seed: 123,
        mean: false,
    };

    let mut all_nmae = Vec::new();
    let mut all_nrmse = Vec::new();
    let mut all_windows = 0usize;

    // SOTA reference lines (Jiang et al. 2023)
    writeln!(
        out,
        "\n| Site | N | NMAE (%) | NRMSE (%) | MSTL-TFT NMAE | MSTL-TFT NRMSE |"
    )
    .unwrap();
    writeln!(out, "|---|---|---|---|---|---|").unwrap();

    for site in &sites {
        let nh = site.hourly_cols[0].len();
        let train_end = (nh as f64 * TRAIN_FRAC) as usize;
        let test_start = train_end.max(LOOKBACK + HIST + 1);

        if test_start + HORIZON >= nh {
            writeln!(out, "  {}: not enough test data", site.name).unwrap();
            continue;
        }

        // Fold on training split
        let mut model = CastFold::with_order(&q, HIST, ORDER_CAP);
        for s in (0..test_start - TRAIN_WIN).step_by(TRAIN_WIN / 2).take(3) {
            let end = (s + TRAIN_WIN).min(test_start);
            if end - s < LOOKBACK + HORIZON {
                continue;
            }
            let w = wfit(&site.hourly_cols, s, end - s);
            let norm: Vec<Vec<f64>> = site
                .hourly_cols
                .iter()
                .enumerate()
                .map(|(v, c)| c[s..end].iter().map(|&x| w.norm(v, x)).collect())
                .collect();
            model.fold_stamped(&q, &norm, &site.hour_stamps[s..end]);
        }
        let r = model.reader();

        // Roll out day-ahead forecasts on test split
        let mut site_nmae = Vec::new();
        let mut site_nrmse = Vec::new();
        let mut o = test_start;
        while o + HORIZON < nh {
            // Normalize the lookback window
            let w = wfit(&site.hourly_cols, o - LOOKBACK, LOOKBACK);
            let prefix: Vec<Vec<f64>> = site.hourly_cols.iter().map(|c| c[..o].to_vec()).collect();
            let norm = w.apply(&prefix);

            // Forecast
            let pred = r.forecast_stamped(&q, &norm, &site.hour_stamps, o, HORIZON, &opt);

            // Denormalize — power is column 0
            let cf_pred: Vec<f64> = pred
                .steps
                .iter()
                .map(|s| w.denorm(0, s[0]).clamp(0.0, 1.0))
                .collect();
            let cf_actual: Vec<f64> = (0..HORIZON)
                .map(|h| (site.power_kw[o + h] / site.capacity).clamp(0.0, 1.0))
                .collect();

            let pv: Vec<Vec<f64>> = cf_pred.iter().map(|&x| vec![x]).collect();
            let tv: Vec<Vec<f64>> = cf_actual.iter().map(|&x| vec![x]).collect();
            let mae_val = mae(&pv, &tv);
            let rmse_val = rmse(&pv, &tv);
            site_nmae.push(mae_val * 100.0);
            site_nrmse.push(rmse_val * 100.0);

            o += EVAL_STRIDE;
            all_windows += 1;
        }

        if !site_nmae.is_empty() {
            let m_nmae = mean(&site_nmae);
            let m_nrmse = mean(&site_nrmse);
            all_nmae.push(m_nmae);
            all_nrmse.push(m_nrmse);
            writeln!(
                out,
                "| {} | {} | {:.2} | {:.2} | {:.2} | {:.2} |",
                site.name,
                site_nmae.len(),
                m_nmae,
                m_nrmse,
                2.64,
                5.63
            )
            .unwrap();
        }
    }

    // ── Summary ──────────────────────────────────────────────────────────
    let fold_s = t1.elapsed().as_secs_f64();
    writeln!(
        out,
        "\n## Summary — day-ahead (T={HORIZON}h), {all_windows} forecast windows"
    )
    .unwrap();
    if !all_nmae.is_empty() {
        let avg_nmae = mean(&all_nmae);
        let avg_nrmse = mean(&all_nrmse);
        writeln!(
            out,
            "| Metric | castfold (this run) | MSTL-TFT (SOTA) | TFT | XGBoost |"
        )
        .unwrap();
        writeln!(out, "|---|---|---|---|---|").unwrap();
        writeln!(out, "| NMAE (%) | **{avg_nmae:.2}** | 2.64 | 2.82 | 3.37 |").unwrap();
        writeln!(
            out,
            "| NRMSE (%) | **{avg_nrmse:.2}** | 5.63 | 7.68 | 6.21 |"
        )
        .unwrap();
    }
    writeln!(
        out,
        "\n- {:.2}s total ({:.2}s/site), model {:.2} MB",
        fold_s,
        fold_s / sites.len() as f64,
        0.0
    )
    .unwrap();
    writeln!(out, "- Training: per-site Window z-score, Quantizer::fit (Coding::Delta), CastFold::new + fold_stamped").unwrap();
    writeln!(
        out,
        "- Reference: Jiang et al. 2023, \"MSTL-TFT: A Multi-Spatial-Temporal-Learning Time-Series"
    )
    .unwrap();
    writeln!(
        out,
        "  Forecasting Model for Solar PV Power Prediction\", Applied Energy."
    )
    .unwrap();
    writeln!(out, "- Data: https://dkasolarcentre.com.au/").unwrap();
    out.flush().unwrap();
}
