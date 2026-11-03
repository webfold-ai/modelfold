//! `gift_eval_pooled` — POOLED (one global model per task, trained across all its series) version of
//! `gift_eval_tabular`. Same features, same residual-to-seasonal-naive target, same arms. Standalone GIFT-Eval
//! forecasters on one shared lag-feature design, so they can be compared head to head with each
//! other and with the count/direct/linear heads instead of only appearing as correctors inside
//! `gift_eval_prior`.
//!
//! One feature row per `(origin, horizon-step)`:
//!   `L` z-scored lags · `h / H` · seasonal phase · the seasonal-naive value for that step · the
//!   recent mean. Target = `z[tau] - seasonal_naive_z` (residual to the seasonal-naive anchor), so
//!   every arm starts from the same baseline and only has to learn the correction.
//!
//! Arms (all on identical rows, per series):
//!   * `tabular-sn`        — seasonal naive (the control; should land near 1.0 on the leaderboard scale)
//!   * `tabular-ridge`     — `FoldTrainer` ridge (one accumulation, one Cholesky)
//!   * `tabular-reservoir` — `RandomLayer` tanh expansion + ridge readout (the 24-architecture sweep winner)
//!   * `tabular-gbm`       — boostfold gradient-boosted trees (`boost::train_gbm`)
//!   * `tabular-select`    — per series, whichever of the four has the lowest hold-out MAE
//!
//! Probabilistic output: each arm's quantiles are the point forecast plus EMPIRICAL RESIDUAL
//! quantiles (centred on their own median, so the 0.5 quantile IS the point forecast and the
//! seasonal-naive arm reproduces seasonal naive exactly) measured on a held-out tail of the series' own training origins (never the rows the
//! model was fit on, so the spread is not shrunk by in-sample fit). Test targets are never read
//! before scoring.
//!
//! ```text
//! cargo run --release -p modelfold --bin gift_eval_tabular -- --task hospital/M/short --out /tmp/t.csv
//! ```

use modelfold::arch::foldnet::RandomLayer;
use modelfold::boost::{apply_quantile_edges, fit_quantile_edges, train_gbm, Loss};
use modelfold::cast::gift::{
    dataset_file_name, default_data_dir, domain_and_variates, impute_forward, SeriesSet,
};
use modelfold::cast::gluonts::season_for_freq;
use modelfold::cast::metrics::{self, GiftAccum, GiftRow};
use modelfold::cast::moments::MomentAccum;
use modelfold::foldtrain::FoldTrainer;
use rayon::prelude::*;
use std::io::Write;

const N_ARMS: usize = 5; // sn, ridge, reservoir, gbm, select
const NAMES: [&str; N_ARMS] = [
    "pooled-sn",
    "pooled-ridge",
    "pooled-reservoir",
    "pooled-gbm",
    "pooled-select",
];
const HIDDEN: usize = 256;
const N_BINS: u32 = 64;
const RES_LEVELS: [f64; 11] = [0.025, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.975];
const H_BUCKETS: usize = 4;

/// Rows of training data per series, adaptive to the number of series in the task so that a
/// 48k-series M4 task stays tractable while a 7-series ETT task gets rich per-series models.
fn row_budget(n_series: usize) -> usize {
    (4_000_000 / n_series.max(1)).clamp(600, 12_000)
}

fn zstats(xs: &[f64]) -> (f64, f64) {
    let m = MomentAccum::fold(xs);
    (m.mean(), m.std().max(1e-9))
}

/// Feature row at forecast origin `z.len()` for 1-based step `h`.
fn features(z: &[f64], h: usize, h_max: usize, season: usize, lags: usize, out: &mut Vec<f32>) {
    let n = z.len();
    for k in 0..lags {
        let idx = (n + k).saturating_sub(lags);
        out.push(z[idx.min(n - 1)] as f32);
    }
    out.push(h as f32 / h_max as f32);
    let tau = n + h - 1;
    out.push((tau % season.max(1)) as f32 / season.max(1) as f32);
    out.push(sn_value(z, h, season) as f32);
    let w = season.max(8).min(n);
    let recent: f64 = z[n - w..].iter().sum::<f64>() / w as f64;
    out.push(recent as f32);
}

/// Seasonal-naive value (z-space) for 1-based step `h`: the last complete season tiled forward.
fn sn_value(z: &[f64], h: usize, season: usize) -> f64 {
    let n = z.len();
    if season > 1 && n >= season {
        z[n - season + ((h - 1) % season)]
    } else {
        z[n - 1]
    }
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// Per-series rows for the pooled fit/calibration sets.
struct Rows {
    x: Vec<f32>,
    y: Vec<f32>,
    h: Vec<usize>,
}

fn collect(
    train: &[f64],
    season: usize,
    h_max: usize,
    budget: usize,
    lags: usize,
    fit: &mut Rows,
    cal: &mut Rows,
) {
    let train = impute_forward(train);
    let n = train.len();
    let min_ctx = lags.max(season).max(8);
    if n < min_ctx + 16 {
        return;
    }
    let (mu, sd) = zstats(&train);
    let z: Vec<f64> = train.iter().map(|x| (x - mu) / sd).collect();
    let h_cap = h_max.min(n - min_ctx - 1).max(1);
    let n_h = h_cap.min(16);
    let hs: Vec<usize> = (0..n_h)
        .map(|i| 1 + i * (h_cap - 1) / (n_h - 1).max(1))
        .collect();
    let want = (budget / n_h).max(8);
    let stride = ((n - min_ctx - 1) / want).max(1);
    let origins: Vec<usize> = (min_ctx..n - 1).step_by(stride).collect();
    if origins.len() < 5 {
        return;
    }
    let n_fit = origins.len() * 4 / 5;
    for (oi, &o) in origins.iter().enumerate() {
        for &h in &hs {
            let tau = o + h - 1;
            if tau >= n {
                continue;
            }
            let dst = if oi < n_fit { &mut *fit } else { &mut *cal };
            features(&z[..o], h, h_max, season, lags, &mut dst.x);
            dst.y.push((z[tau] - sn_value(&z[..o], h, season)) as f32);
            dst.h.push(h);
        }
    }
}

enum Fitted {
    Ridge(modelfold::foldtrain::LinearHead),
    Res(RandomLayer, modelfold::foldtrain::LinearHead),
    Gbm(Vec<Vec<f64>>, modelfold::boost::GbmModel),
}

fn delta(arm: usize, f: &[Option<Fitted>; 3], row: &[f32]) -> f64 {
    match arm {
        0 => 0.0,
        1 => match &f[0] {
            Some(Fitted::Ridge(h)) => h.predict(row, 1)[0],
            _ => 0.0,
        },
        2 => match &f[1] {
            Some(Fitted::Res(l, h)) => h.predict(&l.map(row, 1), 1)[0],
            _ => 0.0,
        },
        _ => match &f[2] {
            Some(Fitted::Gbm(edges, m)) => {
                let bins: Vec<u32> = (0..row.len())
                    .map(|k| edges[k].partition_point(|&e| e < f64::from(row[k])) as u32)
                    .collect();
                m.predict_row(&bins)
            }
            _ => 0.0,
        },
    }
}

fn score_task(set: &SeriesSet) -> Vec<GiftRow> {
    let seasonality = metrics::seasonality_for_freq(&set.freq);
    let season = season_for_freq(&set.freq).max(1);
    let n = set.series.len();
    let h_max = set.prediction_length;
    let lags = season.clamp(16, 96);

    // ---- pooled training set: up to 600 series, ~150k rows total
    let used: Vec<usize> = if n <= 600 {
        (0..n).collect()
    } else {
        (0..600).map(|i| i * n / 600).collect()
    };
    let per_series = (150_000 / used.len().max(1)).clamp(200, 6000);
    let parts: Vec<(Rows, Rows)> = used
        .par_iter()
        .map(|&si| {
            let mut fit = Rows {
                x: Vec::new(),
                y: Vec::new(),
                h: Vec::new(),
            };
            let mut cal = Rows {
                x: Vec::new(),
                y: Vec::new(),
                h: Vec::new(),
            };
            collect(
                set.train(&set.series[si]),
                season,
                h_max,
                per_series,
                lags,
                &mut fit,
                &mut cal,
            );
            (fit, cal)
        })
        .collect();
    let mut fit = Rows {
        x: Vec::new(),
        y: Vec::new(),
        h: Vec::new(),
    };
    let mut cal = Rows {
        x: Vec::new(),
        y: Vec::new(),
        h: Vec::new(),
    };
    for (f, c) in parts {
        fit.x.extend(f.x);
        fit.y.extend(f.y);
        fit.h.extend(f.h);
        cal.x.extend(c.x);
        cal.y.extend(c.y);
        cal.h.extend(c.h);
    }
    let rows = fit.y.len();
    let crows = cal.y.len();
    let feat_w = lags + 4;
    eprintln!(
        "  pooled rows: fit {rows}, calibration {crows}, features {feat_w}, series used {}",
        used.len()
    );

    let mut fitted: [Option<Fitted>; 3] = [None, None, None];
    let mut resq = [[[0.0f64; 11]; H_BUCKETS]; 4];
    let mut best = 0usize;
    if rows >= 200 && crows >= 40 {
        let t = std::time::Instant::now();
        {
            let mut tr = FoldTrainer::new(feat_w, 1, 0.0, true);
            tr.fold(&fit.x, &fit.y, rows);
            fitted[0] = Some(Fitted::Ridge(tr.solve(Some(1.0))));
        }
        {
            let layer = RandomLayer::new(feat_w, HIDDEN, 7);
            let hid = layer.map(&fit.x, rows);
            let mut tr = FoldTrainer::new(HIDDEN, 1, 0.0, true);
            tr.fold(&hid, &fit.y, rows);
            fitted[1] = Some(Fitted::Res(layer, tr.solve(Some(10.0))));
        }
        {
            let cols: Vec<Vec<f64>> = (0..feat_w)
                .into_par_iter()
                .map(|f| {
                    (0..rows)
                        .map(|r| f64::from(fit.x[r * feat_w + f]))
                        .collect()
                })
                .collect();
            let y64: Vec<f64> = fit.y.iter().map(|&v| f64::from(v)).collect();
            let edges: Vec<Vec<f64>> = cols.iter().map(|c| fit_quantile_edges(c, N_BINS)).collect();
            let bins: Vec<Vec<u32>> = cols
                .iter()
                .zip(&edges)
                .map(|(c, e)| apply_quantile_edges(c, e))
                .collect();
            let model = train_gbm(
                &bins,
                &y64,
                N_BINS,
                1.0,
                0.0,
                6,
                50,
                150,
                0.08,
                Loss::Squared,
            );
            fitted[2] = Some(Fitted::Gbm(edges, model));
        }
        eprintln!("  pooled fit {:.1}s", t.elapsed().as_secs_f64());
        let mut resid: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); H_BUCKETS]; 4];
        let mut mae = [0.0f64; 4];
        for r in 0..crows {
            let row = &cal.x[r * feat_w..(r + 1) * feat_w];
            let y = f64::from(cal.y[r]);
            let b = ((cal.h[r] - 1) * H_BUCKETS / h_max.max(1)).min(H_BUCKETS - 1);
            for arm in 0..4 {
                let p = delta(arm, &fitted, row);
                resid[arm][b].push(y - p);
                mae[arm] += (y - p).abs();
            }
        }
        for arm in 0..4 {
            for b in 0..H_BUCKETS {
                let mut v = std::mem::take(&mut resid[arm][b]);
                if v.len() < 4 {
                    v = resid[arm].iter().flatten().copied().collect();
                    if v.is_empty() {
                        v = vec![0.0];
                    }
                }
                v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                for (k, &q) in RES_LEVELS.iter().enumerate() {
                    resq[arm][b][k] = quantile_sorted(&v, q);
                }
            }
        }
        best = (0..4)
            .min_by(|&a, &b| {
                mae[a]
                    .partial_cmp(&mae[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);
        eprintln!(
            "  selector picked {} (hold-out MAE sn {:.4} ridge {:.4} res {:.4} gbm {:.4})",
            NAMES[best],
            mae[0] / crows as f64,
            mae[1] / crows as f64,
            mae[2] / crows as f64,
            mae[3] / crows as f64
        );
    }

    let accums: Vec<[GiftAccum; N_ARMS]> = (0..n)
        .into_par_iter()
        .fold(
            || std::array::from_fn(|_| GiftAccum::default()),
            |mut acc: [GiftAccum; N_ARMS], si| {
                let series = &set.series[si];
                let trainv = impute_forward(set.train(series));
                for wi in 0..set.windows {
                    let Some(tw) = set.test_window(si, wi) else {
                        continue;
                    };
                    let horizon = tw.target.len();
                    let ctx = impute_forward(tw.context);
                    if ctx.is_empty() {
                        continue;
                    }
                    let seasonal_err = metrics::seasonal_error(tw.context, seasonality);
                    let (mu, sd) = if trainv.len() > 8 {
                        zstats(&trainv)
                    } else {
                        zstats(&ctx)
                    };
                    let z: Vec<f64> = ctx.iter().map(|x| (x - mu) / sd).collect();
                    let mut means = vec![vec![0.0f64; horizon]; N_ARMS];
                    let mut quants = vec![vec![[0.0f64; 9]; horizon]; N_ARMS];
                    let mut los = vec![vec![0.0f64; horizon]; N_ARMS];
                    let mut his = vec![vec![0.0f64; horizon]; N_ARMS];
                    let mut row: Vec<f32> = Vec::new();
                    for h in 1..=horizon {
                        row.clear();
                        features(&z, h, h_max, season, lags, &mut row);
                        let sn = sn_value(&z, h, season);
                        let b = ((h - 1) * H_BUCKETS / h_max.max(1)).min(H_BUCKETS - 1);
                        for arm in 0..N_ARMS {
                            let src = if arm == 4 { best } else { arm };
                            let d = delta(src, &fitted, &row);
                            let rq = resq[src][b];
                            let pz = sn + d;
                            let mut q9 = [0.0f64; 9];
                            for k in 0..9 {
                                q9[k] = mu + sd * (pz + rq[k + 1] - rq[5]);
                            }
                            q9.sort_by(|a, b| {
                                a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            means[arm][h - 1] = mu + sd * pz;
                            quants[arm][h - 1] = q9;
                            los[arm][h - 1] = mu + sd * (pz + rq[0] - rq[5]);
                            his[arm][h - 1] = mu + sd * (pz + rq[10] - rq[5]);
                        }
                    }
                    for arm in 0..N_ARMS {
                        acc[arm].update(
                            &means[arm],
                            &quants[arm],
                            &los[arm],
                            &his[arm],
                            tw.target,
                            seasonal_err,
                        );
                    }
                }
                acc
            },
        )
        .collect();
    let mut total: [GiftAccum; N_ARMS] = std::array::from_fn(|_| GiftAccum::default());
    for part in &accums {
        for arm in 0..N_ARMS {
            total[arm].merge(&part[arm]);
        }
    }
    total.iter().map(|a| a.finish()).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tasks: Vec<String> = Vec::new();
    let mut out_path = std::path::PathBuf::from("results/castfold/pooled_results.csv");
    let mut all = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--task" => {
                i += 1;
                tasks.push(args.get(i).cloned().expect("--task needs a value"));
            }
            "--all" => all = true,
            "--out" => {
                i += 1;
                out_path = std::path::PathBuf::from(args.get(i).expect("--out needs a value"));
            }
            other => panic!("unknown argument {other:?}"),
        }
        i += 1;
    }
    if all {
        tasks = modelfold::cast::gift::OFFICIAL_TASKS
            .iter()
            .map(|s| s.to_string())
            .collect();
    }
    if tasks.is_empty() {
        eprintln!(
            "usage: gift_eval_pooled --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH]"
        );
        std::process::exit(2);
    }
    std::fs::create_dir_all(
        out_path
            .parent()
            .unwrap_or_else(|| std::path::Path::new(".")),
    )
    .ok();
    let mut out = std::fs::File::create(&out_path).expect("create output csv");
    writeln!(
        out,
        "dataset,model,eval_metrics/MSE[mean],eval_metrics/MSE[0.5],eval_metrics/MAE[0.5],\
         eval_metrics/MASE[0.5],eval_metrics/MAPE[0.5],eval_metrics/sMAPE[0.5],eval_metrics/MSIS,\
         eval_metrics/RMSE[mean],eval_metrics/NRMSE[mean],eval_metrics/ND[0.5],\
         eval_metrics/mean_weighted_sum_quantile_loss,domain,num_variates"
    )
    .unwrap();
    let t0 = std::time::Instant::now();
    for (idx, task) in tasks.iter().enumerate() {
        let dataset_key = task.split('/').next().unwrap_or(task);
        let path = default_data_dir().join(dataset_file_name(task));
        eprintln!("[{}/{}] {task}", idx + 1, tasks.len());
        let set = match SeriesSet::load(&path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("  SKIP: {e}");
                continue;
            }
        };
        let rows = score_task(&set);
        let (domain, num_variates) = domain_and_variates(dataset_key);
        for (arm, row) in rows.iter().enumerate() {
            // one CSV per arm-name so the leaderboard comparer can treat each as a model
            writeln!(out, "{task},{},{row},{domain},{num_variates}", NAMES[arm]).unwrap();
            eprintln!(
                "  {:<18} MASE[0.5]={:.4}  ND={:.4}  wQL={:.4}",
                NAMES[arm], row.mase_median, row.nd_median, row.mean_weighted_sum_quantile_loss
            );
        }
        out.flush().unwrap();
        eprintln!("  ({:.1}s elapsed)", t0.elapsed().as_secs_f64());
    }
}
