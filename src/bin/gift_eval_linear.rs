//! `gift_eval_linear` — run castfold's [`LinearFold`] (`cast::linear`, DLinear solved as ridge
//! regression) over the full 97-task official GIFT-Eval suite.
//!
//! # Why this binary exists
//!
//! an internal research draft (not published)'s own measured comparison (`README.md` §6.1) found the
//! linear head beating the count/direct head on ETT, Weather, Electricity, Traffic and Solar —
//! everywhere except Exchange and narrow-panel PEMS, where the count/direct head's discrete
//! conditioning wins instead. `gift_eval_direct.rs` tests `DirectFold` alone; this binary tests
//! the other head that paper measured as the stronger one on most datasets, on GIFT-Eval's own
//! 97-task suite and metrics, so the two are directly comparable to each other and to `CastFold`.
//!
//! One ridge map per series, `[lookback → horizon]`, fit by one accumulation + one Cholesky solve
//! (`FoldTrainer`, no gradient step). `scale = false` (centre, don't divide) — Round 4's finding
//! in that paper: the estimator matching the benchmark's own MSE objective is the one that
//! survives a zero-variance lookback, not the RevIN-style divide. `anchor = Seasonal`, `period`
//! from `gluonts::season_for_freq`. `lambda` is chosen per task from a small fixed grid on that
//! task's own validation window — the same protocol `gift_eval.rs` already uses for `CastFold`'s
//! genome, so tuning discipline is comparable across binaries, not just architecture.
//!
//! ```text
//! cargo run --release -p modelfold --bin gift_eval_linear -- --all --out results/castfold/linear_results.csv
//! ```

use modelfold::cast::direct::Anchor;
use modelfold::cast::gift::{
    dataset_file_name, default_data_dir, domain_and_variates, impute_forward, SeriesSet,
};
use modelfold::cast::gluonts::season_for_freq;
use modelfold::cast::linear::LinearFold;
use modelfold::cast::metrics::{self, GiftAccum, GiftRow, QUANTILE_LEVELS};
use std::io::Write;

/// Small, fixed ridge grid — cheap to sweep (`LinearFold::solve` is one Cholesky per value on an
/// already-folded accumulator), picked once per task on its own validation window, never on test.
const LAMBDA_GRID: [f64; 5] = [0.1, 1.0, 10.0, 100.0, 1000.0];

/// Fold each sampled series **once**, then read MAE at every [`LAMBDA_GRID`] value off that same
/// accumulator — `linear.rs`'s own point about ridge: "`λ` enters only at solve time, so the
/// whole ridge path is one accumulation and one Cholesky solve per value." The version this
/// replaced re-folded every series from scratch inside the lambda loop, and worse, called that
/// through `Iterator::min_by`'s comparator (which evaluates both sides of most comparisons), so a
/// 5-value grid over `sample` cost roughly `2 × (5-1) = 8` full refolds per series, not 5. On a
/// long series (millions of generated rows per fold) that redundancy — not the task loader, which
/// runs once per task regardless — is what made the heavy tasks slow.
fn score_lambda_grid(
    set: &SeriesSet,
    lookback: usize,
    period: usize,
    sample: &[usize],
) -> [f64; 5] {
    struct Folded<'a> {
        fold: LinearFold,
        context: Vec<f64>,
        target: &'a [f64],
    }

    let mut folded: Vec<Folded> = Vec::new();
    for &si in sample {
        let series = &set.series[si];
        let train = set.train(series);
        let Some(val) = set.validation_window(si) else {
            continue;
        };
        if train.len() <= lookback + period {
            continue;
        }
        let context = impute_forward(val.context);
        if context.len() < lookback {
            continue;
        }
        let train_imputed = impute_forward(train);
        let mut fold = LinearFold::new(
            lookback,
            val.target.len(),
            Anchor::Seasonal,
            period,
            false,
            0,
        );
        fold.fold(&[train_imputed], &[], 0, train.len(), 1);
        folded.push(Folded {
            fold,
            context,
            target: val.target,
        });
    }

    let mut maes = [0.0f64; 5];
    for (li, &lambda) in LAMBDA_GRID.iter().enumerate() {
        let mut total = 0.0;
        let mut count = 0u32;
        for f in &folded {
            let read = f.fold.solve(lambda);
            let mut out = vec![0.0f64; f.target.len()];
            read.predict(&f.context, &[], f.context.len(), &mut out);
            let mut err = 0.0;
            for (p, t) in out.iter().zip(f.target) {
                err += (p - t).abs();
            }
            total += err / f.target.len().max(1) as f64;
            count += 1;
        }
        maes[li] = if count == 0 {
            f64::MAX
        } else {
            total / count as f64
        };
    }
    maes
}

/// Score one already-loaded [`SeriesSet`] into a [`GiftRow`] using [`LinearFold`]. One ridge map
/// per series (`train` alone); `lambda` chosen once per task on the validation window.
fn score_task(set: &SeriesSet) -> GiftRow {
    let seasonality = metrics::seasonality_for_freq(&set.freq);
    let period = season_for_freq(&set.freq).max(1);
    let mut accum = GiftAccum::default();

    let max_horizon = (0..set.series.len())
        .find_map(|si| set.test_window(si, 0))
        .map(|tw| tw.target.len())
        .unwrap_or(48);
    let lookback = period.clamp(8, 512);

    let n = set.series.len();
    let sample_n = 20.min(n);
    let sample: Vec<usize> = (0..sample_n).map(|i| i * n / sample_n).collect();
    let maes = score_lambda_grid(set, lookback, period, &sample);
    let lambda = LAMBDA_GRID
        .iter()
        .zip(&maes)
        .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(&l, _)| l)
        .unwrap_or(1.0);

    for (si, series) in set.series.iter().enumerate() {
        let train = set.train(series);
        if train.len() <= lookback + period {
            continue; // too short for this lookback/period — skip honestly, don't fake a score
        }
        let train_imputed = impute_forward(train);
        let mut fold = LinearFold::new(lookback, max_horizon, Anchor::Seasonal, period, false, 0);
        fold.fold(&[train_imputed], &[], 0, train.len(), 1);
        let read = fold.solve(lambda);

        for wi in 0..set.windows {
            let Some(tw) = set.test_window(si, wi) else {
                continue;
            };
            let horizon = tw.target.len();
            let context = impute_forward(tw.context);
            if context.len() < lookback {
                continue;
            }

            let mut mean = vec![0.0f64; horizon];
            read.predict(&context, &[], context.len(), &mut mean);

            // LinearFold emits one point estimate, not a distribution — every quantile collapses
            // to the point forecast (a degenerate/point-mass predictive distribution). This is an
            // honest limitation, not a bug: MASE/sMAPE/ND score the point forecast exactly as they
            // do for any head; CRPS-style columns will read as if the model claims zero spread,
            // which is disclosed in the report rather than papered over with a fabricated spread.
            let quantiles: Vec<[f64; 9]> = mean.iter().map(|&m| [m; 9]).collect();
            let lo = mean.clone();
            let hi = mean.clone();
            let _ = QUANTILE_LEVELS;

            let seasonal_err = metrics::seasonal_error(tw.context, seasonality);
            accum.update(&mean, &quantiles, &lo, &hi, tw.target, seasonal_err);
        }
    }
    accum.finish()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tasks: Vec<String> = Vec::new();
    let mut out_path = std::path::PathBuf::from("results/castfold/linear_results.csv");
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
            "usage: gift_eval_linear --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH]"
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
        writeln!(out, "{task},castfold-linear,{row},{domain},{num_variates}").unwrap();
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
