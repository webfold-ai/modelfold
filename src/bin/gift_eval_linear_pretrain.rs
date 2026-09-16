//! `gift_eval_linear_pretrain` — tests the one open question `CAPABILITY_MAP.md` left
//! unanswered: does cross-task pretraining help `LinearFold` the way it measurably *hurt*
//! `CastFold`? Same leave-one-out design as `gift_eval_pretrain.rs`'s deconfounded round (fixed
//! per-target structure, held-out task's own data never folded into the model that scores it),
//! ported to `LinearFold::merge` instead of `CastFold::merge`.
//!
//! `CastFold` is a lookup table: merging in another task's shard adds unrelated raw continuations
//! into the same context buckets, diluting the one thing it had going for it. `LinearFold`'s
//! accumulation (`XᵀX`, `XᵀY`) is a smooth statistical estimator instead — a ridge solve's
//! bias-variance tradeoff can in principle *benefit* from more pooled data even when it comes from
//! a different domain, which is the structurally different bet this binary actually measures
//! rather than assumes.
//!
//! ```text
//! cargo run --release -p modelfold --bin gift_eval_linear_pretrain -- \
//!   --task ett1/H/short --task ett2/H/short --task solar/H/short --out results/castfold/linear_pretrain.csv
//! ```

use modelfold::cast::direct::Anchor;
use modelfold::cast::gift::{
    dataset_file_name, default_data_dir, domain_and_variates, impute_forward, SeriesSet,
};
use modelfold::cast::gluonts::season_for_freq;
use modelfold::cast::linear::LinearFold;
use modelfold::cast::metrics::{self, GiftAccum, GiftRow};
use std::io::Write;

const LAMBDA_GRID: [f64; 5] = [0.1, 1.0, 10.0, 100.0, 1000.0];

/// Fold every series' train split of `set` into one [`LinearFold`] shard at the fixed
/// `lookback`/`period` — the pretraining contribution of one task.
fn fold_task_shard(set: &SeriesSet, lookback: usize, horizon: usize, period: usize) -> LinearFold {
    let mut fold = LinearFold::new(lookback, horizon, Anchor::Seasonal, period, false, 0);
    for series in &set.series {
        let train = set.train(series);
        if train.len() <= lookback + period {
            continue;
        }
        let train_imputed = impute_forward(train);
        fold.fold(&[train_imputed], &[], 0, train.len(), 1);
    }
    fold
}

fn score_zeroshot(set: &SeriesSet, fold: &LinearFold, lambda: f64, lookback: usize) -> GiftRow {
    let seasonality = metrics::seasonality_for_freq(&set.freq);
    let mut accum = GiftAccum::default();
    let read = fold.solve(lambda);

    for (si, _series) in set.series.iter().enumerate() {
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
            let quantiles: Vec<[f64; 9]> = mean.iter().map(|&m| [m; 9]).collect();
            let lo = mean.clone();
            let hi = mean.clone();
            let seasonal_err = metrics::seasonal_error(tw.context, seasonality);
            accum.update(&mean, &quantiles, &lo, &hi, tw.target, seasonal_err);
        }
    }
    accum.finish()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tasks: Vec<String> = Vec::new();
    let mut out_path = std::path::PathBuf::from("results/castfold/linear_pretrain.csv");
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--task" => {
                i += 1;
                tasks.push(args.get(i).cloned().expect("--task needs a value"));
            }
            "--out" => {
                i += 1;
                out_path = std::path::PathBuf::from(args.get(i).expect("--out needs a value"));
            }
            other => panic!("unknown argument {other:?} (usage: --task DATASET/FREQ/TERM [--task ...] [--out PATH])"),
        }
        i += 1;
    }
    assert!(
        !tasks.is_empty(),
        "usage: gift_eval_linear_pretrain --task DATASET/FREQ/TERM [--task ...] [--out PATH]"
    );

    // One fixed structure for every task/shard — season 24 (hourly), lookback clamped the same
    // way `gift_eval_select.rs` does, one shared horizon so every shard is mergeable.
    let lookback = 24usize;
    let period = 24usize;
    let horizon = 48usize;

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

    let t0 = std::time::Instant::now();
    eprintln!("[pass 1/2] folding {} per-task shards (lookback={lookback}, period={period}, horizon={horizon})", tasks.len());
    let mut sets: Vec<(String, SeriesSet)> = Vec::new();
    let mut shards: Vec<(String, LinearFold)> = Vec::new();
    for task in &tasks {
        let path = default_data_dir().join(dataset_file_name(task));
        let Ok(set) = SeriesSet::load(&path) else {
            eprintln!("  SKIP {task:?}: could not load");
            continue;
        };
        let shard = fold_task_shard(&set, lookback, horizon, period);
        eprintln!(
            "  {task} shard folded, {} rows ({:.1}s elapsed)",
            shard.rows(),
            t0.elapsed().as_secs_f64()
        );
        shards.push((task.clone(), shard));
        sets.push((task.clone(), set));
    }

    eprintln!("[pass 2/2] leave-one-out zero-shot scoring, small fixed lambda grid per target");
    for (hi, (held_out_task, held_out_set)) in sets.iter().enumerate() {
        let mut pretrain = LinearFold::new(lookback, horizon, Anchor::Seasonal, period, false, 0);
        for (j, (_, shard)) in shards.iter().enumerate() {
            if j != hi {
                pretrain.merge(shard);
            }
        }

        // Pick lambda on the held-out task's OWN validation window (the fair, leakage-free
        // choice), never on its test windows.
        let n = held_out_set.series.len();
        let sample_n = 15.min(n);
        let sample: Vec<usize> = (0..sample_n).map(|i| i * n / sample_n).collect();
        let mut best_lambda = LAMBDA_GRID[0];
        let mut best_mae = f64::MAX;
        for &lambda in &LAMBDA_GRID {
            let read = pretrain.solve(lambda);
            let mut total = 0.0;
            let mut count = 0u32;
            for &si in &sample {
                let Some(val) = held_out_set.validation_window(si) else {
                    continue;
                };
                let context = impute_forward(val.context);
                if context.len() < lookback {
                    continue;
                }
                let h = val.target.len().min(horizon);
                let mut out_pred = vec![0.0f64; h];
                read.predict(&context, &[], context.len(), &mut out_pred);
                let mut err = 0.0;
                for i in 0..h {
                    err += (out_pred[i] - val.target[i]).abs();
                }
                total += err / h.max(1) as f64;
                count += 1;
            }
            let mae = if count == 0 {
                f64::MAX
            } else {
                total / count as f64
            };
            if mae < best_mae {
                best_mae = mae;
                best_lambda = lambda;
            }
        }

        let dataset_key = held_out_task.split('/').next().unwrap_or(held_out_task);
        let row = score_zeroshot(held_out_set, &pretrain, best_lambda, lookback);
        let (domain, num_variates) = domain_and_variates(dataset_key);
        writeln!(
            out,
            "{held_out_task},castfold-linear-pretrain,{row},{domain},{num_variates}"
        )
        .unwrap();
        out.flush().unwrap();
        eprintln!(
            "  [{}/{}] {held_out_task}  lambda={best_lambda}  MASE[0.5]={:.4}  sMAPE[0.5]={:.4}  ({:.1}s elapsed)",
            hi + 1,
            sets.len(),
            row.mase_median,
            row.smape_median,
            t0.elapsed().as_secs_f64()
        );
    }
    eprintln!("done in {:.1}s -> {out_path:?}", t0.elapsed().as_secs_f64());
}
