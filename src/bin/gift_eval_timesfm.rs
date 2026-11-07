//! `gift_eval_timesfm` — run Google's **TimesFM-2.5 (200M)** through modelfold's native Rust forward pass
//! (`cast::timesfm`, real checkpoint weights) over GIFT-Eval tasks and write the 11-metric leaderboard CSV.
//!
//! Same CLI and CSV layout as `gift_eval_linear`:
//!
//! ```text
//! gift_eval_timesfm --task hospital/M/short --out results/timesfm_hospital.csv \
//!     [--ctx 15360] [--batch 16] [--threads 2] [--format f32|bf16|i8] [--weights PATH] [--no-flip] [--ffill]
//! ```
//!
//! * Context: the leaderboard recipe (gift-eval `notebooks/timesfm2p5.ipynb`): every series uses its full history up to a
//!   hard cap of `--ctx` = 15360 points (the last 15360 if longer). Leading NaNs are dropped and the other NaNs linearly
//!   interpolated, as the `timesfm` package does (`--ffill` uses `impute_forward` instead). The notebook predicts in
//!   batches of 1024 series padded to the longest member; that padding only affects the global mean/std, and is mirrored.
//! * Forecast flags are `tfm_run.py`'s: `normalize_inputs`, flip invariance, continuous quantile head,
//!   positivity inference, quantile-crossing fix. (For horizons above 1024 the reference raises; here the continuous
//!   quantile head is switched off for that task.)
//! * The 9 quantiles are the model's q0.1..q0.9 channels; the "mean" channel fed to `MSE[mean]` is the point forecast
//!   (channel 5 = median), as in the reference's `forecast()` return value.
//! * MSIS needs the 0.025/0.975 quantiles, which the model does not emit; `lo`/`hi` are q0.1/q0.9 instead, so the MSIS
//!   column is an 80% interval scored with the 95% penalty and is NOT comparable to the leaderboard's. All other
//!   columns are standard.
//! * Model name column: `timesfm-2.5-modelfold` for fp32, `timesfm-2.5-modelfold-<fmt>` for weight-quantised runs.

use modelfold::cast::gift::{
    dataset_file_name, default_data_dir, domain_and_variates, impute_forward, SeriesSet,
};
use modelfold::cast::metrics::{self, GiftAccum};
use modelfold::cast::timesfm::{ForecastCfg, TimesFm, WeightFormat};
use std::io::Write;

fn find_weights() -> String {
    let base = format!(
        "{}/.cache/huggingface/hub/models--google--timesfm-2.5-200m-pytorch/snapshots",
        std::env::var("HOME").unwrap_or_default()
    );
    let dir = std::fs::read_dir(&base)
        .unwrap_or_else(|e| panic!("{base}: {e} (pass --weights)"))
        .next()
        .expect("no snapshot in hf cache")
        .unwrap()
        .path();
    dir.join("model.safetensors").to_string_lossy().into_owned()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tasks: Vec<String> = Vec::new();
    let mut out_path = std::path::PathBuf::from("results/timesfm_results.csv");
    let mut ctx = 15360usize;
    let mut batch = 16usize;
    let mut threads = 0usize;
    let mut fmt = WeightFormat::F32;
    let mut weights = String::new();
    let mut flip = true;
    let mut ffill = false;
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
            "--no-flip" => flip = false,
            "--ffill" => ffill = true,
            other => panic!("unknown argument {other:?} (usage: --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH] [--ctx N] [--batch N] [--threads N] [--format f32|bf16|i8])"),
        }
        i += 1;
    }
    if !all && tasks.is_empty() {
        eprintln!("usage: gift_eval_timesfm --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH] [--ctx N]");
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
    if weights.is_empty() {
        weights = find_weights();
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
        WeightFormat::F32 => "timesfm-2.5-modelfold".to_string(),
        WeightFormat::Bf16 => "timesfm-2.5-modelfold-bf16".to_string(),
        WeightFormat::I8 => "timesfm-2.5-modelfold-int8".to_string(),
    };

    let t_load = std::time::Instant::now();
    let model = TimesFm::load(&weights, fmt);
    eprintln!(
        "loaded timesfm-2.5 ({fmt:?}, {} MB weights) in {:.1}s; threads={}",
        model.weight_bytes() >> 20,
        t_load.elapsed().as_secs_f64(),
        rayon::current_num_threads()
    );
    // the reference rounds max_context up to a multiple of the patch length before truncating, so do the same
    let ctx = ctx.max(1).div_ceil(32) * 32;
    let cfg = ForecastCfg {
        ctx,
        flip,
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
        // MSIS needs 0.025/0.975 which the model does not emit; keep a few candidate rules and report them all on stderr
        let mut msis_var = [GiftAccum::default(); 3];
        let windows: Vec<_> = set.test_windows().collect();
        let horizon = windows.first().map(|w| w.target.len()).unwrap_or(1);
        let t_task = std::time::Instant::now();
        let mut model_secs = 0.0f64;
        // The leaderboard notebook predicts in batches of 1024 series and pads each batch to its longest member
        // (capped at `ctx`); that padding only enters the model through the global mean/std, so mirror it.
        for big in windows.chunks(1024) {
            let longest = big.iter().map(|w| w.context.len()).max().unwrap_or(1);
            let cfg = ForecastCfg {
                pad_ctx: longest.min(ctx).max(1),
                ..cfg.clone()
            };
            for chunk in big.chunks(batch.max(1)) {
                // raw history as f32 (NaNs kept): the model strips leading NaNs and linearly interpolates the rest like
                // the package does; `--ffill` uses cast::gift::impute_forward instead (what the other runners use)
                let ctxs: Vec<Vec<f32>> = chunk
                    .iter()
                    .map(|w| {
                        let h: Vec<f64> = if ffill {
                            impute_forward(w.context)
                        } else {
                            w.context.to_vec()
                        };
                        let from = h.len().saturating_sub(ctx);
                        h[from..].iter().map(|&v| v as f32).collect()
                    })
                    .collect();
                let refs: Vec<&[f32]> = ctxs.iter().map(|c| c.as_slice()).collect();
                let t = std::time::Instant::now();
                let fc = model.forecast(&refs, horizon, &cfg);
                model_secs += t.elapsed().as_secs_f64();
                for (w, f) in chunk.iter().zip(&fc) {
                    let mean: Vec<f64> = f.iter().map(|r| f64::from(r[5])).collect();
                    let quantiles: Vec<[f64; 9]> = f
                        .iter()
                        .map(|r| {
                            let mut q = [0f64; 9];
                            for k in 0..9 {
                                q[k] = f64::from(r[k + 1]);
                            }
                            q
                        })
                        .collect();
                    let lo: Vec<f64> = quantiles.iter().map(|q| q[0]).collect();
                    let hi: Vec<f64> = quantiles.iter().map(|q| q[8]).collect();
                    let seasonal_err = metrics::seasonal_error(w.context, seasonality);
                    accum.update(&mean, &quantiles, &lo, &hi, w.target, seasonal_err);
                    // variant 1: linear extrapolation from the two outermost quantiles on each side
                    let lo1: Vec<f64> = quantiles
                        .iter()
                        .map(|q| q[0] - (q[1] - q[0]) * 0.75)
                        .collect();
                    let hi1: Vec<f64> = quantiles
                        .iter()
                        .map(|q| q[8] + (q[8] - q[7]) * 0.75)
                        .collect();
                    msis_var[1].update(&mean, &quantiles, &lo1, &hi1, w.target, seasonal_err);
                    // variant 2: normal-theory interval from the q0.1/q0.9 half-width (z0.975/z0.9 = 1.5293)
                    let lo2: Vec<f64> = quantiles
                        .iter()
                        .map(|q| q[4] - (q[4] - q[0]) * 1.5293)
                        .collect();
                    let hi2: Vec<f64> = quantiles
                        .iter()
                        .map(|q| q[4] + (q[8] - q[4]) * 1.5293)
                        .collect();
                    msis_var[2].update(&mean, &quantiles, &lo2, &hi2, w.target, seasonal_err);
                    msis_var[0].update(&mean, &quantiles, &lo, &hi, w.target, seasonal_err);
                }
            }
        }
        let row = accum.finish();
        eprintln!(
            "  MSIS candidates: clip(q0.1,q0.9)={:.5} linear-extrap={:.5} normal-z={:.5}",
            msis_var[0].finish().msis,
            msis_var[1].finish().msis,
            msis_var[2].finish().msis
        );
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
