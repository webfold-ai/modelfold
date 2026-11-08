//! `gift_eval_direct` — run castfold's [`DirectFold`] (`cast::phasefold`) over the full 97-task
//! official GIFT-Eval suite, instead of [`CastFold`]'s autoregressive rollout.
//!
//! # Why this binary exists
//!
//! `gift_eval.rs` uses [`crate::cast::model::CastFold`] — an n-gram-keyed autoregressive rollout,
//! the right machine at Kronos's horizon of ~8 bars. `cast::phasefold`'s own module doc measured
//! *why* it is the wrong one here: on real GIFT-Eval data, **>99% of order-8 contexts are unique**,
//! so the Kneser–Ney read backs off to the unconditional prior 65–80% of the time. `DirectFold`
//! replaces the raw n-gram key with a **structured** one — `[global level, deviation, phase,
//! horizon]`, all EMA/quantile-binned, no rollout, one direct read per horizon step — precisely
//! because a phase (hour-of-day) term resolves what a token-history key cannot. It is already
//! measured at a 0.8892 geometric MASE/seasonal-naive skill on 30 exported GIFT-Eval configs
//! (`cast::phasefold`'s own module doc) — far closer to TimesFM-2.5's real 0.71/0.767 (tsfm.ai /
//! this project's own `ROADMAP.md`) than `CastFold`'s measured 1.58 (`gift_eval.rs`, this repo,
//! 2026-08-04). This binary re-runs it on the **official 97-task suite** this crate already has
//! exported (not just the 30-config subset `phasefold.rs`'s own docs cite), through the exact same
//! `GiftAccum`/CSV scoring path `gift_eval.rs` uses, so the two are directly comparable.
//!
//! `DfConfig::default()` is used unmodified — the module's own pre-registered, shipped
//! configuration (`Readout::Mean`, `TargetCoding::AnchorResidual`, `Read::NbSubtractive`), not a
//! cherry-picked variant. Only `max_horizon` is set per task, to the task's own prediction length
//! (a hard requirement of `DirectFold::forecast`, not a tuned knob).
//!
//! ```text
//! cargo run --release -p modelfold --bin gift_eval_direct -- --all --out results/castfold/direct_results.csv
//! ```

use modelfold::cast::gift::{
    dataset_file_name, default_data_dir, domain_and_variates, impute_forward, SeriesSet,
};
use modelfold::cast::gluonts::season_for_freq;
use modelfold::cast::metrics::{self, GiftAccum, GiftRow, QUANTILE_LEVELS};
use modelfold::cast::phasefold::{DfConfig, DirectFold};
use std::io::Write;

/// `[0.025, 0.1, 0.2, ..., 0.9, 0.975]` — the 9 official GIFT-Eval quantiles plus the MSIS 95%
/// interval's lo/hi, read from `DirectFold::forecast_quantiles` in one call per window so the
/// distribution is walked once, not three times.
fn quantile_request() -> Vec<f64> {
    let mut qs = vec![0.025];
    qs.extend_from_slice(&QUANTILE_LEVELS);
    qs.push(0.975);
    qs
}

/// Score one already-loaded [`SeriesSet`] into a [`GiftRow`] using [`DirectFold`] — the structured
/// direct forecaster — instead of `gift_eval.rs::score_task`'s [`CastFold`] rollout. One
/// `DirectFold::fit` per series (on `train` alone), then one `forecast_quantiles` read per test
/// window from that window's own growing context — no autoregressive state, no rollout decay.
fn score_task(set: &SeriesSet) -> GiftRow {
    let seasonality = metrics::seasonality_for_freq(&set.freq);
    let season = season_for_freq(&set.freq);
    let mut accum = GiftAccum::default();
    let qs = quantile_request();

    {
        let st = set.stats();
        let max_len = set.series.iter().map(|s| s.values.len()).max().unwrap_or(0);
        eprintln!(
            "  [diag] {} series, {} total points, longest series {} points, {} windows/series",
            st.n_series, st.n_points, max_len, set.windows
        );
    }

    // GIFT-Eval fixes one prediction length per (dataset, freq, term) task — read it off the
    // first available test window rather than hardcoding it, and use it as `max_horizon`
    // (`DirectFold::forecast` panics rather than silently truncating a longer horizon).
    let max_horizon = (0..set.series.len())
        .find_map(|si| set.test_window(si, 0))
        .map(|tw| tw.target.len())
        .unwrap_or(48);
    let cfg = DfConfig {
        max_horizon,
        ..DfConfig::default()
    };

    for (si, series) in set.series.iter().enumerate() {
        let train = set.train(series);
        if train.len() < 2 {
            continue; // DirectFold::fit needs at least one point; skip degenerate series honestly
        }
        let train_imputed = impute_forward(train);
        let model = DirectFold::fit(&train_imputed, season, cfg);

        for wi in 0..set.windows {
            let Some(tw) = set.test_window(si, wi) else {
                continue;
            };
            let horizon = tw.target.len();
            if tw.context.is_empty() {
                continue;
            }
            let context = impute_forward(tw.context);

            // One EMA replay over `context` for both the point forecast and the quantiles —
            // `forecast()`/`forecast_quantiles()` called separately would each replay it again,
            // doubling the O(context length) walk for no reason. `DfDist::mean()` is bit-for-bit
            // what `forecast()` returns under `cfg.readout == Readout::Mean` (the default this
            // binary uses), so this is exact, not an approximation.
            let dist = model.forecast_dist(&context, horizon);
            let mut mean = vec![0.0f64; horizon];
            let mut quantiles = vec![[0.0f64; 9]; horizon];
            let mut lo = vec![0.0f64; horizon];
            let mut hi = vec![0.0f64; horizon];
            for h in 0..horizon {
                mean[h] = dist[h].mean();
                let dq = dist[h].quantiles(&qs);
                lo[h] = dq[0];
                quantiles[h].copy_from_slice(&dq[1..10]);
                hi[h] = dq[10];
            }

            let seasonal_err = metrics::seasonal_error(tw.context, seasonality);
            accum.update(&mean, &quantiles, &lo, &hi, tw.target, seasonal_err);
        }
    }
    accum.finish()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tasks: Vec<String> = Vec::new();
    let mut out_path = std::path::PathBuf::from("results/castfold/direct_results.csv");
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
            other => panic!("unknown argument {other:?} (usage: --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH])"),
        }
        i += 1;
    }
    if !all && tasks.is_empty() {
        eprintln!(
            "usage: gift_eval_direct --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH]"
        );
        std::process::exit(2);
    }
    if all {
        tasks = modelfold::cast::gift::OFFICIAL_TASKS
            .iter()
            .map(|s| s.to_string())
            .collect();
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
        let row = score_task(&set);
        drop(set);

        let (domain, num_variates) = domain_and_variates(dataset_key);
        writeln!(out, "{task},castfold-direct,{row},{domain},{num_variates}").unwrap();
        out.flush().unwrap();
        eprintln!(
            "  MASE[0.5]={:.4}  sMAPE[0.5]={:.4}  MSIS={:.4}  ND[0.5]={:.4}  ({:.1}s elapsed)",
            row.mase_median,
            row.smape_median,
            row.msis,
            row.nd_median,
            t0.elapsed().as_secs_f64()
        );
    }
    eprintln!("done in {:.1}s -> {out_path:?}", t0.elapsed().as_secs_f64());
}
