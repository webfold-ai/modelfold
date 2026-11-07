//! `gift_eval_chronos2` — run Amazon's **Chronos-2 (120M)** through modelfold's native Rust forward pass
//! (`cast::chronos2`, real checkpoint weights) over GIFT-Eval tasks and write the 11-metric leaderboard CSV.
//!
//! Same CLI and CSV layout as `gift_eval_linear` / `gift_eval_timesfm`:
//!
//! ```text
//! gift_eval_chronos2 --task hospital/M/short --out results/chronos2_hospital.csv \
//!     [--ctx 8192] [--batch 64] [--threads 2] [--format f32|bf16|i8] [--weights PATH] \
//!     [--groups joint|uni] [--nan native|ffill] [--xl B]
//! ```
//!
//! * Context: the last `--ctx` points (default 8192, the model's `context_length` and what `Chronos2Pipeline.predict`
//!   uses when no context length is given) of the **raw** history. Missing values are masked by the model itself
//!   (`--nan native`, the reference behaviour); `--nan ffill` forward-fills like the TimesFM runner instead.
//! * Multivariate datasets arrive as `<item>_dim<i>` series. `--groups joint` (default) forecasts the dims of one item
//!   as ONE group (group attention across variates, what `predict_df` does with several target columns);
//!   `--groups uni` forecasts every dim on its own.
//! * `--xl B` is `cross_learning=True, batch_size=B` of `Chronos2Pipeline.predict`: per window, consecutive items are
//!   packed into batches (items are added until the batch holds >= B series) and each batch is ONE group, so every
//!   series attends to every other series of its batch. **This is the setting that reproduces the public GIFT-Eval
//!   leaderboard row of Chronos-2 (B = 100)**; without it each item is its own group. Forecasts then depend on the
//!   batch partition by design.
//! * The 9 quantiles are the model's native 0.1..0.9 outputs; the "mean" channel fed to `MSE[mean]` is the median (the
//!   reference returns the median as its point forecast, which is why the leaderboard's MSE[mean] equals MSE[0.5]).
//!   MSIS needs the 0.025 / 0.975 levels, which are linearly interpolated from the model's 0.01 / 0.05 and 0.95 / 0.99
//!   quantiles exactly as `Chronos2Pipeline.predict_quantiles` interpolates levels it was not trained on.
//! * Model name column: `chronos-2-modelfold` for fp32, `chronos-2-modelfold-<fmt>` for weight-quantised runs.

use modelfold::cast::chronos2::{
    quantile_at, Chronos2, ForecastCfg, WeightFormat, MEDIAN_IDX, NQ, UNROLL_IDX,
};
use modelfold::cast::gift::{
    dataset_file_name, default_data_dir, domain_and_variates, impute_forward, SeriesSet,
};
use modelfold::cast::metrics::{self, GiftAccum};
use std::io::Write;

/// Consecutive series sharing the `<item>` prefix of `<item>_dim<k>` form one group; any other series is alone.
fn item_groups(names: &[&str]) -> Vec<Vec<usize>> {
    let key = |n: &str, i: usize| -> String {
        if let Some(p) = n.rfind("_dim") {
            if !n[p + 4..].is_empty() && n[p + 4..].bytes().all(|b| b.is_ascii_digit()) {
                return n[..p].to_string();
            }
        }
        format!("\u{0}solo{i}")
    };
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut last: Option<String> = None;
    for (i, n) in names.iter().enumerate() {
        let k = key(n, i);
        if last.as_deref() == Some(k.as_str()) {
            if let Some(g) = groups.last_mut() {
                g.push(i);
            }
        } else {
            groups.push(vec![i]);
        }
        last = Some(k);
    }
    groups
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tasks: Vec<String> = Vec::new();
    let mut out_path = std::path::PathBuf::from("results/chronos2_results.csv");
    let mut ctx = 8192usize;
    let mut batch = 64usize;
    let mut threads = 0usize;
    let mut fmt = WeightFormat::F32;
    let mut weights = "/home/user/mf-chronos2-w/model.safetensors".to_string();
    let mut joint = true;
    let mut native_nan = true;
    let mut xl = 0usize;
    let mut all = false;
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].clone();
        let mut val = || {
            i += 1;
            args.get(i)
                .cloned()
                .unwrap_or_else(|| panic!("{flag} needs a value"))
        };
        match flag.as_str() {
            "--task" => tasks.push(val()),
            "--all" => all = true,
            "--out" => out_path = std::path::PathBuf::from(val()),
            "--ctx" => ctx = val().parse().expect("--ctx N"),
            "--batch" => batch = val().parse().expect("--batch N"),
            "--threads" => threads = val().parse().expect("--threads N"),
            "--format" => fmt = WeightFormat::parse(&val()).expect("--format f32|bf16|i8"),
            "--weights" => weights = val(),
            "--groups" => joint = matches!(val().as_str(), "joint"),
            "--nan" => native_nan = matches!(val().as_str(), "native"),
            "--xl" => xl = val().parse().expect("--xl B"),
            other => panic!("unknown argument {other:?} (usage: --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH] [--ctx N] [--batch N] [--threads N] [--format f32|bf16|i8] [--groups joint|uni] [--nan native|ffill] [--xl B])"),
        }
        i += 1;
    }
    if !all && tasks.is_empty() {
        eprintln!("usage: gift_eval_chronos2 --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH] [--ctx N]");
        std::process::exit(2);
    }
    if all {
        tasks = modelfold::cast::gift::OFFICIAL_TASKS
            .iter()
            .map(|s| s.to_string())
            .collect();
    }
    if threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .expect("thread pool");
    }

    std::fs::create_dir_all(
        out_path
            .parent()
            .unwrap_or_else(|| std::path::Path::new(".")),
    )
    .expect("create output dir");
    let mut out = std::fs::File::create(&out_path).expect("create output csv");
    writeln!(
        out,
        "dataset,model,eval_metrics/MSE[mean],eval_metrics/MSE[0.5],eval_metrics/MAE[0.5],\
         eval_metrics/MASE[0.5],eval_metrics/MAPE[0.5],eval_metrics/sMAPE[0.5],eval_metrics/MSIS,\
         eval_metrics/RMSE[mean],eval_metrics/NRMSE[mean],eval_metrics/ND[0.5],\
         eval_metrics/mean_weighted_sum_quantile_loss,domain,num_variates"
    )
    .unwrap();
    out.flush().unwrap();
    let model_name = match fmt {
        WeightFormat::F32 => "chronos-2-modelfold".to_string(),
        WeightFormat::Bf16 => "chronos-2-modelfold-bf16".to_string(),
        WeightFormat::I8 => "chronos-2-modelfold-int8".to_string(),
    };

    let t_load = std::time::Instant::now();
    let model = Chronos2::load(&weights, fmt).unwrap_or_else(|e| panic!("{e}"));
    eprintln!(
        "loaded chronos-2 ({fmt:?}, {} MB weights) in {:.1}s; threads={}",
        model.weight_bytes() >> 20,
        t_load.elapsed().as_secs_f64(),
        rayon::current_num_threads()
    );
    let cfg = ForecastCfg { ctx };

    let t0 = std::time::Instant::now();
    for (idx, task) in tasks.iter().enumerate() {
        let dataset_key = task.split('/').next().unwrap_or(task);
        let path = default_data_dir().join(dataset_file_name(task));
        eprintln!("[{}/{}] {task} ({path:?})", idx + 1, tasks.len());
        let set = match SeriesSet::load(&path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("  SKIP: {e}");
                continue;
            }
        };
        let seasonality = metrics::seasonality_for_freq(&set.freq);
        let mut accum = GiftAccum::default();
        let horizon = set.prediction_length.max(1);
        let names: Vec<&str> = set.series.iter().map(|s| s.name.as_str()).collect();
        let groups: Vec<Vec<usize>> = if joint {
            item_groups(&names)
        } else {
            (0..set.series.len()).map(|i| vec![i]).collect()
        };
        // a forecast unit = one group of (series, window) members
        let units: Vec<Vec<(usize, usize)>> = if xl == 0 {
            (0..groups.len())
                .flat_map(|g| (0..set.windows).map(move |w| (g, w)))
                .map(|(g, w)| groups[g].iter().map(|&si| (si, w)).collect())
                .collect()
        } else {
            let mut u = Vec::new();
            for w in 0..set.windows {
                let mut cur: Vec<(usize, usize)> = Vec::new();
                for g in &groups {
                    cur.extend(g.iter().map(|&si| (si, w)));
                    if cur.len() >= xl {
                        u.push(std::mem::take(&mut cur));
                    }
                }
                if !cur.is_empty() {
                    u.push(cur);
                }
            }
            u
        };
        let t_task = std::time::Instant::now();
        let mut model_secs = 0.0f64;
        let mut n_fc = 0usize;
        for chunk in units.chunks(batch.max(1)) {
            // contexts as f32 (what the model reads): last `ctx` points of the raw (or forward-filled) history
            let mut ctxs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(chunk.len());
            let mut wins = Vec::with_capacity(chunk.len());
            for unit in chunk {
                let mut cs = Vec::new();
                let mut ws = Vec::new();
                for &(si, w) in unit {
                    if let Some(win) = set.test_window(si, w) {
                        let imp;
                        let src: &[f64] = if native_nan {
                            win.context
                        } else {
                            imp = impute_forward(win.context);
                            &imp
                        };
                        let from = src.len().saturating_sub(ctx);
                        cs.push(src[from..].iter().map(|&v| v as f32).collect::<Vec<f32>>());
                        ws.push(win);
                    }
                }
                ctxs.push(cs);
                wins.push(ws);
            }
            let refs: Vec<Vec<&[f32]>> = ctxs
                .iter()
                .map(|g| g.iter().map(|c| c.as_slice()).collect())
                .collect();
            let t = std::time::Instant::now();
            let fc = model
                .forecast(&refs, horizon, &cfg)
                .unwrap_or_else(|e| panic!("{task}: {e}"));
            model_secs += t.elapsed().as_secs_f64();
            for (ws, gf) in wins.iter().zip(&fc) {
                for (w, f) in ws.iter().zip(gf) {
                    n_fc += 1;
                    let mean: Vec<f64> = f.iter().map(|r| f64::from(r[MEDIAN_IDX])).collect();
                    let quantiles: Vec<[f64; 9]> = f
                        .iter()
                        .map(|r: &[f32; NQ]| {
                            let mut q = [0f64; 9];
                            for (k, &qi) in UNROLL_IDX.iter().enumerate() {
                                q[k] = f64::from(r[qi]);
                            }
                            q
                        })
                        .collect();
                    let lo: Vec<f64> = f.iter().map(|r| f64::from(quantile_at(r, 0.025))).collect();
                    let hi: Vec<f64> = f.iter().map(|r| f64::from(quantile_at(r, 0.975))).collect();
                    let seasonal_err = metrics::seasonal_error(w.context, seasonality);
                    accum.update(&mean, &quantiles, &lo, &hi, w.target, seasonal_err);
                }
            }
        }
        let row = accum.finish();
        let (domain, num_variates) = domain_and_variates(dataset_key);
        writeln!(out, "{task},{model_name},{row},{domain},{num_variates}").unwrap();
        out.flush().unwrap();
        eprintln!(
            "  MASE[0.5]={:.6}  CRPS={:.6}  sMAPE[0.5]={:.4}  ({} forecasts in {} groups, model {:.1}s = {:.1} ms/forecast, task {:.1}s)",
            row.mase_median,
            row.mean_weighted_sum_quantile_loss,
            row.smape_median,
            n_fc,
            units.len(),
            model_secs,
            1e3 * model_secs / n_fc.max(1) as f64,
            t_task.elapsed().as_secs_f64()
        );
    }
    eprintln!("done in {:.1}s -> {out_path:?}", t0.elapsed().as_secs_f64());
}
