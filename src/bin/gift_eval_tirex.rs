//! `gift_eval_tirex` — run NX-AI's **TiRex (35M)** through modelfold's native Rust forward pass (`cast::tirex`, real
//! checkpoint weights) over GIFT-Eval tasks and write the 11-metric leaderboard CSV.
//!
//! Same CLI and CSV layout as `gift_eval_linear` / `gift_eval_timesfm`:
//!
//! ```text
//! gift_eval_tirex --task hospital/M/short --out results/tirex_hospital.csv \
//!     [--weights PATH] [--batch 64] [--threads 2] [--format f32|bf16|i8] [--prec bf16ref|f32] \
//!     [--rollout N] [--impute raw|ffill] [--ctx N]
//! ```
//!
//! * Input: the official GIFT-Eval wrapper (`TiRexGiftEvalWrapper.predict` -> `forecast_gluon`) hands TiRex the raw
//!   history including `NaN`; the model treats `NaN` as missing natively. `--impute raw` (default) does the same;
//!   `--impute ffill` forward-fills first (what the TimesFM runners do).
//! * Horizon beyond one patch: NaN-patch rollout, one model pass per 32 steps (the reference default, `--rollout 1`).
//! * `--sort` sorts the 9 quantiles of every step ascending (a post-processing the model itself does not do).
//! * The 9 quantiles are the model's q0.1..q0.9; the "mean" column is the median (as in the reference).
//! * MSIS needs q0.025/q0.975, which the model does not emit; `lo`/`hi` are q0.1/q0.9.
//! * Model name column: `tirex-modelfold` for the default (fp32 weights, bf16-reference recurrence), with a suffix for variants.

use modelfold::cast::gift::{
    dataset_file_name, default_data_dir, domain_and_variates, impute_forward, SeriesSet,
};
use modelfold::cast::metrics::{self, GiftAccum};
use modelfold::cast::tirex::{ForecastCfg, Prec, Tirex, WeightFormat};
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tasks: Vec<String> = Vec::new();
    let mut out_path = std::path::PathBuf::from("results/tirex_results.csv");
    let mut ctx = 2048usize;
    let mut batch = 64usize;
    let mut threads = 0usize;
    let mut fmt = WeightFormat::F32;
    let mut prec = Prec::Bf16Ref;
    let mut weights = "/home/user/tirex_work/tirex.safetensors".to_string();
    let mut rollout = 1usize;
    let mut ffill = false;
    let mut all = false;
    let mut sort_q = false;
    let mut name_suffix = String::new();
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
            "--prec" => prec = Prec::parse(&val()).expect("--prec bf16ref|f32"),
            "--weights" => weights = val(),
            "--rollout" => rollout = val().parse().expect("--rollout N"),
            "--impute" => ffill = val() == "ffill",
            "--sort" => sort_q = true,
            "--name-suffix" => name_suffix = val(),
            other => panic!("unknown argument {other:?}"),
        }
        i += 1;
    }
    if !all && tasks.is_empty() {
        eprintln!("usage: gift_eval_tirex --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH] [--ctx N]");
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
    let mut model_name = "tirex-modelfold".to_string();
    match fmt {
        WeightFormat::F32 => {}
        WeightFormat::Bf16 => model_name.push_str("-bf16"),
        WeightFormat::I8 => model_name.push_str("-int8"),
    }
    if prec == Prec::F32 {
        model_name.push_str("-f32rec");
    }
    if sort_q {
        model_name.push_str("-sorted");
    }
    if rollout > 1 {
        model_name.push_str(&format!("-roll{rollout}"));
    }
    model_name.push_str(&name_suffix);

    let t_load = std::time::Instant::now();
    let model = Tirex::load(&weights, fmt, prec).unwrap_or_else(|e| panic!("{e}"));
    eprintln!(
        "loaded tirex ({fmt:?}, {prec:?}, {} MB weights) in {:.1}s; threads={}",
        model.weight_bytes() >> 20,
        t_load.elapsed().as_secs_f64(),
        rayon::current_num_threads()
    );
    let cfg = ForecastCfg {
        rollout,
        ..Default::default()
    };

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
        let windows: Vec<_> = set.test_windows().collect();
        let horizon = windows.first().map(|w| w.target.len()).unwrap_or(1);
        let t_task = std::time::Instant::now();
        let mut model_secs = 0.0f64;
        for chunk in windows.chunks(batch.max(1)) {
            let ctxs: Vec<Vec<f32>> = chunk
                .iter()
                .map(|w| {
                    let from = w.context.len().saturating_sub(ctx);
                    if ffill {
                        let imp = impute_forward(w.context);
                        imp[from..].iter().map(|&v| v as f32).collect()
                    } else {
                        w.context[from..].iter().map(|&v| v as f32).collect()
                    }
                })
                .collect();
            let refs: Vec<&[f32]> = ctxs.iter().map(|c| c.as_slice()).collect();
            let t = std::time::Instant::now();
            let fc = model
                .forecast(&refs, horizon, &cfg)
                .unwrap_or_else(|e| panic!("{e}"));
            model_secs += t.elapsed().as_secs_f64();
            for (w, f) in chunk.iter().zip(&fc) {
                let sorted: Vec<[f32; 9]> = f
                    .iter()
                    .map(|r| {
                        let mut r = *r;
                        if sort_q {
                            r.sort_by(|a, b| a.total_cmp(b));
                        }
                        r
                    })
                    .collect();
                let f = &sorted;
                let mean: Vec<f64> = f.iter().map(|r| f64::from(r[4])).collect();
                let quantiles: Vec<[f64; 9]> = f
                    .iter()
                    .map(|r| {
                        let mut q = [0f64; 9];
                        for k in 0..9 {
                            q[k] = f64::from(r[k]);
                        }
                        q
                    })
                    .collect();
                let lo: Vec<f64> = quantiles.iter().map(|q| q[0]).collect();
                let hi: Vec<f64> = quantiles.iter().map(|q| q[8]).collect();
                let seasonal_err = metrics::seasonal_error(w.context, seasonality);
                accum.update(&mean, &quantiles, &lo, &hi, w.target, seasonal_err);
            }
        }
        let row = accum.finish();
        let (domain, num_variates) = domain_and_variates(dataset_key);
        writeln!(out, "{task},{model_name},{row},{domain},{num_variates}").unwrap();
        out.flush().unwrap();
        eprintln!(
            "  MASE[0.5]={:.6}  CRPS={:.6}  sMAPE[0.5]={:.4}  ({} forecasts, model {:.1}s = {:.1} ms/forecast, task {:.1}s)",
            row.mase_median,
            row.mean_weighted_sum_quantile_loss,
            row.smape_median,
            windows.len(),
            model_secs,
            1e3 * model_secs / windows.len().max(1) as f64,
            t_task.elapsed().as_secs_f64()
        );
    }
    eprintln!("done in {:.1}s -> {out_path:?}", t0.elapsed().as_secs_f64());
}
