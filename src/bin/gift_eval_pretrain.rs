//! `gift_eval_pretrain` — the genuine zero-shot cross-task pretraining test `gift_eval.rs` itself
//! flags as missing: its own `score_task` doc comment says plainly "GIFT-Eval is a
//! zero-shot-per-series protocol here — no cross-series pretraining of the *count model*, but the
//! *tokenizer* is legitimately shared." This binary tests the fix directly, using the fold's own
//! exact-merge machinery instead of gradient descent to buy cross-series transfer.
//!
//! # Round 1 (`--fixed-genome`, kept for the record): confounded, and it lost badly
//!
//! The first version fixed ONE untuned genome (`FoldGenome::seed()`) for every task, folded every
//! task's shard under it, and scored leave-one-out. Every task got worse than the per-task-tuned
//! baseline — 1.3x to 4.2x higher MASE, no exceptions among the 6 that scored. That result
//! confounds two changes made at once: removing per-task hyperparameter tuning, and adding
//! cross-task pretraining. It cannot tell you which one hurt, or whether pretraining helped at all
//! underneath a worse genome. Kept behind `--fixed-genome` rather than deleted, per this
//! workspace's hill-climbing discipline of reporting what failed, not just what worked.
//!
//! # Round 2 (default): deconfounded
//!
//! For each held-out task, its own genome is tuned exactly as `gift_eval.rs` does
//! ([`tune_genome_for_task`], on that task's own validation split only). Every *other* task's
//! train data is then folded under **that same tuned genome** — not its own — and merged via
//! [`CastFold::merge`] into the pretrained model scored zero-shot on the held-out task's official
//! test windows. The only variable that changes relative to the per-task baseline is whether the
//! model has folded other tasks' data; genome quality is held constant. If this still loses to the
//! per-task baseline, the honest conclusion is that this shared count-table mechanism does not
//! transfer across GIFT-Eval's heterogeneous domains — not that tuning was the confound.
//!
//! Cost is O(tasks²) task loads (one target × every source, per target) rather than O(tasks) —
//! the price of a clean isolation. Meant for a bounded task list, not `--all` at full scale yet.
//!
//! ```text
//! cargo run --release -p modelfold --bin gift_eval_pretrain -- \
//!   --task ett1/H/short --task ett2/H/short --task solar/H/short --out results/castfold/pretrain_results.csv
//! ```

use modelfold::cast::gift::{
    clamp_to_series, dataset_file_name, default_data_dir, domain_and_variates, impute_forward,
    SeriesSet,
};
use modelfold::cast::harness::{tune_genome_for_task, FoldGenome, LLOYD_ITERS};
use modelfold::cast::metrics::{self, ensemble_quantiles, GiftAccum, GiftRow};
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::Window;
use std::io::Write;

const CLIP: f64 = 5.0;
/// Series sampled per task toward a cross-task tokenizer pool (Round 1's fixed-genome path only).
const POOL_SERIES_PER_TASK: usize = 3;
const POOL_CAP_PER_SERIES: usize = 4000;

/// Fold every series of `set`'s train split into one [`CastFold`] shard against `q`/`genome`. A
/// series too short for `genome.hist` contributes nothing — skipped, not folded under a
/// shortened context — so every shard folded under the same genome is always mergeable.
fn fold_task_shard(set: &SeriesSet, q: &Quantizer, genome: &FoldGenome) -> CastFold {
    let mut shard = CastFold::with_order(q, genome.hist, genome.order_cap);
    for series in &set.series {
        let train = set.train(series);
        let g = clamp_to_series(genome, train.len());
        if g.hist != genome.hist {
            continue; // too short for this context width
        }
        let train_imputed = impute_forward(train);
        let w = Window::fit(
            std::slice::from_ref(&train_imputed),
            0,
            train_imputed.len(),
            CLIP,
        );
        let norm_train = w.apply(&[train_imputed]);
        shard.fold(q, &norm_train);
    }
    shard
}

/// Score `pretrain_model` zero-shot on `set`'s official test windows — structurally identical to
/// `gift_eval.rs::score_task`'s inner scoring loop, minus the per-task fold: this model's counts
/// come entirely from other tasks. Per-series `Window` normalization is still fit on that
/// series' own context (the same instance-normalization a real foundation model applies at
/// inference time) — preprocessing, not training.
fn score_task_zeroshot(
    set: &SeriesSet,
    pretrain_model: &CastFold,
    q: &Quantizer,
    genome: &FoldGenome,
    sampling_count: usize,
) -> GiftRow {
    let seasonality = metrics::seasonality_for_freq(&set.freq);
    let mut accum = GiftAccum::default();
    let opt = Sampling {
        temperature: 1.0,
        top_k: 4,
        count: sampling_count,
        seed: 1234,
        mean: false,
    };
    let reader = pretrain_model.reader();

    for (si, series) in set.series.iter().enumerate() {
        let train = set.train(series);
        if train.len() <= genome.hist + 1 {
            continue;
        }
        let train_imputed = impute_forward(train);
        let w = Window::fit(
            std::slice::from_ref(&train_imputed),
            0,
            train_imputed.len(),
            CLIP,
        );

        for wi in 0..set.windows {
            let Some(tw) = set.test_window(si, wi) else {
                continue;
            };
            let horizon = tw.target.len();
            let tail_len = genome.hist + 1;
            if tw.context.len() < tail_len {
                continue;
            }
            let tail = impute_forward(&tw.context[tw.context.len() - tail_len..]);
            let norm_tail = w.apply(&[tail]);

            let ens = reader.ensemble(q, &norm_tail, tail_len, horizon, &opt);
            let ens_denorm: Vec<Vec<f64>> = ens
                .iter()
                .map(|f| f.steps.iter().map(|s| w.denorm(0, s[0])).collect())
                .collect();

            let mut mean = vec![0.0f64; horizon];
            for member in &ens_denorm {
                for (m, &v) in mean.iter_mut().zip(member) {
                    *m += v;
                }
            }
            let n = ens_denorm.len().max(1) as f64;
            for m in &mut mean {
                *m /= n;
            }

            let (quantiles, lo, hi) = ensemble_quantiles(&ens_denorm, horizon);
            let seasonal_err = metrics::seasonal_error(tw.context, seasonality);
            accum.update(&mean, &quantiles, &lo, &hi, tw.target, seasonal_err);
        }
    }
    accum.finish()
}

/// Round 1's pooling helper — a small cross-task sample toward one fixed-genome quantizer.
fn pool_task_sample(set: &SeriesSet, pool: &mut Vec<f64>) {
    let n = set.series.len();
    if n == 0 {
        return;
    }
    let sample_n = POOL_SERIES_PER_TASK.min(n);
    for i in 0..sample_n {
        let si = i * n / sample_n;
        let train = impute_forward(set.train(&set.series[si]));
        let cap = train.len().min(POOL_CAP_PER_SERIES);
        if cap < 8 {
            continue;
        }
        let start = train.len() - cap;
        let w = Window::fit(std::slice::from_ref(&train), start, cap, CLIP);
        pool.extend(train[start..].iter().map(|&x| w.norm(0, x)));
    }
}

fn write_header(out: &mut std::fs::File) {
    writeln!(
        out,
        "dataset,model,eval_metrics/MSE[mean],eval_metrics/MSE[0.5],eval_metrics/MAE[0.5],\
         eval_metrics/MASE[0.5],eval_metrics/MAPE[0.5],eval_metrics/sMAPE[0.5],eval_metrics/MSIS,\
         eval_metrics/RMSE[mean],eval_metrics/NRMSE[mean],eval_metrics/ND[0.5],\
         eval_metrics/mean_weighted_sum_quantile_loss,domain,num_variates"
    )
    .unwrap();
    out.flush().unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tasks: Vec<String> = Vec::new();
    let mut out_path = std::path::PathBuf::from("results/castfold/pretrain_results.csv");
    let mut sampling_count: usize = 5;
    let mut tune_iters: u32 = 8;
    let mut all = false;
    let mut fixed_genome = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--task" => {
                i += 1;
                tasks.push(args.get(i).cloned().expect("--task needs a value"));
            }
            "--all" => all = true,
            "--fixed-genome" => fixed_genome = true,
            "--out" => {
                i += 1;
                out_path = std::path::PathBuf::from(args.get(i).expect("--out needs a value"));
            }
            "--samples" => {
                i += 1;
                sampling_count = args
                    .get(i)
                    .expect("--samples needs a value")
                    .parse()
                    .expect("--samples must be a number");
            }
            "--tune-iters" => {
                i += 1;
                tune_iters = args
                    .get(i)
                    .expect("--tune-iters needs a value")
                    .parse()
                    .expect("--tune-iters must be a number");
            }
            other => panic!(
                "unknown argument {other:?} (usage: --task DATASET/FREQ/TERM [--task ...] | --all \
                 [--out PATH] [--samples N] [--tune-iters N] [--fixed-genome])"
            ),
        }
        i += 1;
    }
    if !all && tasks.is_empty() {
        eprintln!("usage: gift_eval_pretrain --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH] [--samples N] [--tune-iters N] [--fixed-genome]");
        std::process::exit(2);
    }
    if all {
        tasks = modelfold::cast::gift::OFFICIAL_TASKS
            .iter()
            .map(|s| s.to_string())
            .collect();
    }

    let t0 = std::time::Instant::now();
    std::fs::create_dir_all(
        out_path
            .parent()
            .unwrap_or_else(|| std::path::Path::new(".")),
    )
    .expect("create output dir");
    let mut out = std::fs::File::create(&out_path).expect("create output csv");
    write_header(&mut out);

    if fixed_genome {
        run_fixed_genome(&tasks, sampling_count, &mut out, t0);
    } else {
        run_per_target_tuned(&tasks, sampling_count, tune_iters, &mut out, t0);
    }
    eprintln!("done in {:.1}s -> {out_path:?}", t0.elapsed().as_secs_f64());
}

/// Round 1: one fixed, untuned genome for every shard — cheap (O(tasks)) but confounded with the
/// loss of per-task tuning. See the module doc's "Round 1" section for the result this produced.
fn run_fixed_genome(
    tasks: &[String],
    sampling_count: usize,
    out: &mut std::fs::File,
    t0: std::time::Instant,
) {
    let genome = FoldGenome::seed();

    eprintln!(
        "[pass 1/3] pooling tokenizer sample across {} tasks",
        tasks.len()
    );
    let mut pool = Vec::new();
    for task in tasks {
        let path = default_data_dir().join(dataset_file_name(task));
        match SeriesSet::load(&path) {
            Ok(set) => pool_task_sample(&set, &mut pool),
            Err(e) => eprintln!("  SKIP (pool) {task:?}: {e}"),
        }
    }
    if pool.is_empty() {
        pool.push(0.0);
    }
    let q = Quantizer::fit(&[pool], genome.k1, genome.k2, LLOYD_ITERS, genome.coding);
    eprintln!(
        "  shared quantizer fit ({:.1}s elapsed)",
        t0.elapsed().as_secs_f64()
    );

    eprintln!("[pass 2/3] folding {} per-task shards", tasks.len());
    let mut shards: Vec<(String, CastFold)> = Vec::new();
    for (idx, task) in tasks.iter().enumerate() {
        let path = default_data_dir().join(dataset_file_name(task));
        let Ok(set) = SeriesSet::load(&path) else {
            eprintln!("  SKIP (fold) {task:?}");
            continue;
        };
        let shard = fold_task_shard(&set, &q, &genome);
        eprintln!(
            "  [{}/{}] {task} shard folded ({:.1}s elapsed)",
            idx + 1,
            tasks.len(),
            t0.elapsed().as_secs_f64()
        );
        shards.push((task.clone(), shard));
    }

    eprintln!("[pass 3/3] leave-one-out zero-shot scoring");
    for (hi, (held_out_task, _)) in shards.iter().enumerate() {
        let mut pretrain_model = CastFold::with_order(&q, genome.hist, genome.order_cap);
        for (j, (_, shard)) in shards.iter().enumerate() {
            if j != hi {
                pretrain_model.merge(shard);
            }
        }
        score_and_write(
            held_out_task,
            &pretrain_model,
            &q,
            &genome,
            sampling_count,
            out,
            hi,
            shards.len(),
            t0,
        );
    }
}

/// Round 2 (default): tune each held-out task's own genome first, then fold every *other* task
/// under that same genome before merging — isolates cross-task pretraining from tuning quality.
fn run_per_target_tuned(
    tasks: &[String],
    sampling_count: usize,
    tune_iters: u32,
    out: &mut std::fs::File,
    t0: std::time::Instant,
) {
    for (hi, held_out_task) in tasks.iter().enumerate() {
        let held_out_path = default_data_dir().join(dataset_file_name(held_out_task));
        let Ok(held_out_set) = SeriesSet::load(&held_out_path) else {
            eprintln!("  SKIP {held_out_task:?}: could not load");
            continue;
        };

        let genome = tune_genome_for_task(&held_out_set, tune_iters);
        eprintln!(
            "[{}/{}] {held_out_task}: tuned genome hist={} order_cap={} k1={} k2={} ({:.1}s elapsed)",
            hi + 1,
            tasks.len(),
            genome.hist,
            genome.order_cap,
            genome.k1,
            genome.k2,
            t0.elapsed().as_secs_f64()
        );

        // One quantizer for this target, fit on a pool drawn from every OTHER task, under the
        // target's own tuned k1/k2/coding — same tokenizer every source task folds against.
        let mut pool = Vec::new();
        for source_task in tasks {
            if source_task == held_out_task {
                continue;
            }
            let path = default_data_dir().join(dataset_file_name(source_task));
            if let Ok(set) = SeriesSet::load(&path) {
                pool_task_sample(&set, &mut pool);
            }
        }
        if pool.is_empty() {
            pool.push(0.0);
        }
        let q = Quantizer::fit(&[pool], genome.k1, genome.k2, LLOYD_ITERS, genome.coding);

        let mut pretrain_model = CastFold::with_order(&q, genome.hist, genome.order_cap);
        for source_task in tasks {
            if source_task == held_out_task {
                continue;
            }
            let path = default_data_dir().join(dataset_file_name(source_task));
            let Ok(source_set) = SeriesSet::load(&path) else {
                continue;
            };
            let shard = fold_task_shard(&source_set, &q, &genome);
            pretrain_model.merge(&shard);
        }

        score_and_write(
            held_out_task,
            &pretrain_model,
            &q,
            &genome,
            sampling_count,
            out,
            hi,
            tasks.len(),
            t0,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn score_and_write(
    task: &str,
    pretrain_model: &CastFold,
    q: &Quantizer,
    genome: &FoldGenome,
    sampling_count: usize,
    out: &mut std::fs::File,
    idx: usize,
    total: usize,
    t0: std::time::Instant,
) {
    let path = default_data_dir().join(dataset_file_name(task));
    let Ok(set) = SeriesSet::load(&path) else {
        eprintln!("  SKIP (score) {task:?}");
        return;
    };
    let dataset_key = task.split('/').next().unwrap_or(task);
    let row = score_task_zeroshot(&set, pretrain_model, q, genome, sampling_count);
    let (domain, num_variates) = domain_and_variates(dataset_key);
    writeln!(
        out,
        "{task},castfold-pretrain,{row},{domain},{num_variates}"
    )
    .unwrap();
    out.flush().unwrap();
    eprintln!(
        "  [{}/{}] {task}  MASE[0.5]={:.4}  sMAPE[0.5]={:.4}  ({:.1}s elapsed)",
        idx + 1,
        total,
        row.mase_median,
        row.smape_median,
        t0.elapsed().as_secs_f64()
    );
}
