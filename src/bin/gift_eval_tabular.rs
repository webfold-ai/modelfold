//! `gift_eval_tabular` — the tabular learners modelfold already has, run as STANDALONE GIFT-Eval
//! forecasters on one shared lag-feature design, so they can be compared head to head with each
//! other and with the count/direct/linear heads instead of only appearing as correctors inside
//! `gift_eval_prior`.
//!
//! One feature row per `(origin, horizon-step)`:
//!   `L` lags relative to the context window's own level and scale (per-window instance
//!   normalisation, see `cast::tabular`) · `h / H` · seasonal phase · the seasonal-naive value for
//!   that step · scale ratio · trend. Target = `(y - seasonal_naive) / window_scale`, so every arm
//!   starts from the same baseline and only has to learn the correction.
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
use modelfold::cast::tabular::{
    centred_quantiles, features, h_bucket, lags_for, n_features, row_budget, std_floor, H_BUCKETS,
};
use modelfold::foldtrain::FoldTrainer;
use rayon::prelude::*;
use std::io::Write;

const N_ARMS: usize = 5; // sn, ridge, reservoir, gbm, select
const NAMES: [&str; N_ARMS] = [
    "tabular-sn",
    "tabular-ridge",
    "tabular-reservoir",
    "tabular-gbm",
    "tabular-select",
];
const HIDDEN: usize = 128;
const N_BINS: u32 = 32;

/// Everything fitted for one series.
struct SeriesModel {
    sd_g: f64,
    lags: usize,
    ridge: modelfold::foldtrain::LinearHead,
    res: (RandomLayer, modelfold::foldtrain::LinearHead),
    gbm: Option<(Vec<Vec<f64>>, modelfold::boost::GbmModel)>,
    /// residual quantiles `[arm 0..4][h-bucket][RES_LEVELS]`, median-centred, in window-scale units.
    resq: [[[f64; 11]; H_BUCKETS]; 4],
    /// index (0..4) of the arm with the lowest hold-out MAE.
    best: usize,
}

fn fit_series(
    train: &[f64],
    season: usize,
    h_max: usize,
    budget: usize,
    si: usize,
) -> Option<SeriesModel> {
    let x = impute_forward(train);
    let n = x.len();
    let lags = lags_for(season);
    let min_ctx = lags.max(season).max(8);
    if n < min_ctx + 16 {
        return None;
    }
    let sd_g = std_floor(&x);
    let h_cap = h_max.min(n - min_ctx - 1).max(1);
    let n_h = h_cap.min(32);
    let hs: Vec<usize> = (0..n_h)
        .map(|i| 1 + i * (h_cap - 1) / (n_h - 1).max(1))
        .collect();
    let want_origins = (budget / n_h).max(24);
    let stride = ((n - min_ctx - 1) / want_origins).max(1);
    let origins: Vec<usize> = (min_ctx..n - 1).step_by(stride).collect();
    if origins.len() < 10 {
        return None;
    }
    let n_fit = origins.len() * 4 / 5;
    let feat_w = n_features(lags);

    let (mut xf, mut yf) = (Vec::<f32>::new(), Vec::<f32>::new());
    let (mut xc, mut yc, mut hc) = (Vec::<f32>::new(), Vec::<f32>::new(), Vec::<usize>::new());
    for (oi, &o) in origins.iter().enumerate() {
        for &h in &hs {
            let tau = o + h - 1;
            if tau >= n {
                continue;
            }
            // Purge: a fit row whose target reaches the first hold-out origin would let the model
            // see labels that the hold-out rows (and their residual quantiles) are scored on.
            if oi < n_fit && tau >= origins[n_fit] {
                continue;
            }
            let dst = if oi < n_fit { &mut xf } else { &mut xc };
            let info = features(&x[..o], h, h_max, season, lags, sd_g, dst);
            let y = ((x[tau] - info.sn) / info.scale) as f32;
            if oi < n_fit {
                yf.push(y);
            } else {
                yc.push(y);
                hc.push(h);
            }
        }
    }
    let rows = yf.len();
    let crows = yc.len();
    if rows < 40 || crows < 8 {
        return None;
    }

    let ridge = {
        let mut t = FoldTrainer::new(feat_w, 1, 0.0, true);
        t.fold(&xf, &yf, rows);
        t.solve(Some(1.0))
    };
    let res = {
        let layer = RandomLayer::new(feat_w, HIDDEN, 42 + si as u64);
        let hidden = layer.map(&xf, rows);
        let mut t = FoldTrainer::new(HIDDEN, 1, 0.0, true);
        t.fold(&hidden, &yf, rows);
        (layer, t.solve(Some(10.0)))
    };
    let gbm = (rows >= 64).then(|| {
        let cols: Vec<Vec<f64>> = (0..feat_w)
            .map(|f| (0..rows).map(|r| f64::from(xf[r * feat_w + f])).collect())
            .collect();
        let y64: Vec<f64> = yf.iter().map(|&v| f64::from(v)).collect();
        let edges: Vec<Vec<f64>> = cols.iter().map(|c| fit_quantile_edges(c, N_BINS)).collect();
        let bins: Vec<Vec<u32>> = cols
            .iter()
            .zip(&edges)
            .map(|(c, e)| apply_quantile_edges(c, e))
            .collect();
        let rounds = if rows > 6000 { 50 } else { 80 };
        let model = train_gbm(
            &bins,
            &y64,
            N_BINS,
            1.0,
            0.0,
            4,
            20,
            rounds,
            0.1,
            Loss::Squared,
        );
        (edges, model)
    });

    let mut m = SeriesModel {
        sd_g,
        lags,
        ridge,
        res,
        gbm,
        resq: [[[0.0; 11]; H_BUCKETS]; 4],
        best: 0,
    };
    let mut resid: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); H_BUCKETS]; 4];
    let mut mae = [0.0f64; 4];
    for r in 0..crows {
        let row = &xc[r * feat_w..(r + 1) * feat_w];
        let y = f64::from(yc[r]);
        let b = h_bucket(hc[r], h_max);
        for arm in 0..4 {
            let p = m.delta(arm, row);
            resid[arm][b].push(y - p);
            mae[arm] += (y - p).abs();
        }
    }
    for (arm, buckets) in resid.into_iter().enumerate() {
        m.resq[arm] = centred_quantiles(buckets);
    }
    m.best = (0..4)
        .min_by(|&a, &b| {
            mae[a]
                .partial_cmp(&mae[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);
    Some(m)
}

impl SeriesModel {
    /// Predicted relative residual to seasonal naive for arm `0..4` (0 = seasonal naive itself).
    fn delta(&self, arm: usize, row: &[f32]) -> f64 {
        match arm {
            0 => 0.0,
            1 => self.ridge.predict(row, 1)[0],
            2 => {
                let hid = self.res.0.map(row, 1);
                self.res.1.predict(&hid, 1)[0]
            }
            _ => self.gbm.as_ref().map_or(0.0, |(edges, model)| {
                let bins: Vec<u32> = (0..row.len())
                    .map(|f| edges[f].partition_point(|&e| e < f64::from(row[f])) as u32)
                    .collect();
                model.predict_row(&bins)
            }),
        }
    }
}

fn score_task(set: &SeriesSet) -> Vec<GiftRow> {
    let seasonality = metrics::seasonality_for_freq(&set.freq);
    let season = season_for_freq(&set.freq).max(1);
    let n = set.series.len();
    let budget = row_budget(n);
    let h_max = set.prediction_length;

    let accums: Vec<[GiftAccum; N_ARMS]> = (0..n)
        .into_par_iter()
        .fold(
            || std::array::from_fn(|_| GiftAccum::default()),
            |mut acc: [GiftAccum; N_ARMS], si| {
                let series = &set.series[si];
                let model = fit_series(set.train(series), season, h_max, budget, si);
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
                    // Series too short to fit: every arm degrades to seasonal naive (the same for
                    // all arms, so it cannot favour one) with zero-width residual quantiles.
                    let sd_g = model.as_ref().map_or_else(|| std_floor(&ctx), |m| m.sd_g);
                    let lags = model.as_ref().map_or_else(|| lags_for(season), |m| m.lags);
                    let mut means = vec![vec![0.0f64; horizon]; N_ARMS];
                    let mut quants = vec![vec![[0.0f64; 9]; horizon]; N_ARMS];
                    let mut los = vec![vec![0.0f64; horizon]; N_ARMS];
                    let mut his = vec![vec![0.0f64; horizon]; N_ARMS];
                    let mut row: Vec<f32> = Vec::new();
                    for h in 1..=horizon {
                        row.clear();
                        let info = features(&ctx, h, h_max, season, lags, sd_g, &mut row);
                        let b = h_bucket(h, h_max);
                        for arm in 0..N_ARMS {
                            let src = if arm == 4 {
                                model.as_ref().map_or(0, |m| m.best)
                            } else {
                                arm
                            };
                            let (d, rq) = match &model {
                                Some(m) => (m.delta(src, &row), m.resq[src][b]),
                                None => (0.0, [0.0; 11]),
                            };
                            let mean = info.sn + info.scale * d;
                            let mut q9 = [0.0f64; 9];
                            for k in 0..9 {
                                q9[k] = mean + info.scale * rq[k + 1];
                            }
                            q9.sort_by(|a, b| {
                                a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            means[arm][h - 1] = mean;
                            quants[arm][h - 1] = q9;
                            los[arm][h - 1] = mean + info.scale * rq[0];
                            his[arm][h - 1] = mean + info.scale * rq[10];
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
    let mut out_path = std::path::PathBuf::from("results/castfold/tabular_results.csv");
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
            "usage: gift_eval_tabular --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH]"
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
