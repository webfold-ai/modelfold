//! `gift_eval` — run castfold's [`CastFold`] over exported GIFT-Eval `.cfseries` tasks and score
//! the official 11-metric row (see `cast::metrics`'s GIFT-Eval section).
//!
//! # Memory discipline
//!
//! Each test window forecasts from **only the last `hist` points of its context** — a small,
//! bounded slice cloned and normalized fresh per window — never the whole growing history back
//! to series start. [`CastFold::ensemble`] would otherwise re-tokenize the entire slice handed to
//! it on every single ensemble member, so passing the full context (thousands to tens of
//! thousands of points, growing with every later window) would make each window's cost scale
//! with how deep into the series it sits, not with `hist`. One window's ensemble is reduced into
//! the running [`GiftAccum`] and dropped before the next window starts; results are written to
//! the output CSV one row at a time, not buffered for the whole run. Peak *extra* memory per
//! window is `O(hist * sampling_count)` — kilobytes, not a function of series or dataset size.
//!
//! ```text
//! cargo run --release -p modelfold --bin gift_eval -- --task solar/H/short --task ett1/H/medium
//! cargo run --release -p modelfold --bin gift_eval -- --all --out results/castfold/all_results.csv
//! ```

use modelfold::cast::gift::{clamp_to_series, domain_and_variates, impute_forward, SeriesSet};
use modelfold::cast::harness::{fit_pooled_quantizer, tune_genome_for_task};
use modelfold::cast::metrics::{self, ensemble_quantiles, GiftAccum, GiftRow};
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::Window;
use std::io::Write;

const CLIP: f64 = 5.0;

/// `--maintain-theta`/`--maintain-num`/`--maintain-den`/`--maintain-max-order`: an A/B knob
/// testing `Song.Allostasis.maintain` and `Song.Necessity`'s threshold trigger
/// (`song/Song/{Allostasis,Necessity}.lean`) on the actual count fold, via `CastFold::maintain` —
/// DEPTH-HETEROGENEOUS maintenance: orders `<= max_decay_order` get proportional decay, orders
/// above get pruned, per `CastFold::maintain`'s own doc comment on why a uniform rate is the
/// wrong model. `None` is the existing, unbounded-accumulation baseline (`model.fold(&q,
/// &norm_train)` in one pass, current default behavior everywhere else in this file); `Some`
/// streams the fold in small fixed-size batches and calls `model.maintain(...)` whenever the
/// accumulated pressure counter reaches `theta` — `Song.Necessity.necessary`'s own trigger
/// condition, not a chunk count. **Chunk-count-based triggering was a real bug, not a knob**: a
/// fixed number of chunks makes the maintenance *schedule* a function of series length (long
/// series get big chunks, short series get tiny ones), when a genuinely streaming policy's
/// trigger should depend only on how much has accumulated since the last reset — decoupled from
/// how long the series happens to be, exactly `Necessity.step`'s `state`/`Δ`/`θ` structure, which
/// this now actually implements instead of only being thematically linked to.
#[derive(Clone, Copy, Debug)]
struct Maintenance {
    num: i64,
    den: i64,
    theta: i64,
    max_decay_order: u8,
    prune_min_count: i64,
}

/// How many token positions are folded between each pressure check. Small and FIXED — this is
/// the granularity of streaming, not a schedule parameter; it does not scale with series length
/// and is not what determines when maintenance fires (`theta` does that). A larger batch just
/// means pressure is checked less often between fold calls, trading a little checking overhead
/// for coarser trigger timing; it does not change what "necessary" means.
const STREAM_BATCH: usize = 8;

/// Fold `norm_train` into `model`, either in one pass (`maint = None`, today's baseline) or
/// streamed in `STREAM_BATCH`-sized pieces with a pressure counter that triggers
/// `CastFold::maintain` whenever it reaches `maint.theta` (`Some`) — literally
/// `Song.Necessity.step`'s `if necessary state F Δ then maintain ... else ...`, with `state` the
/// running count of raw observations folded since the last maintenance pass and `Δ` one batch's
/// worth (`STREAM_BATCH * slots`). Encodes `norm_train` to tokens ONCE regardless —
/// `fold_tokens(&toks, start, end)` folds a sub-range of an already-encoded stream, so a batch
/// boundary still sees its full `hist` steps of real prior context (unlike re-slicing
/// `norm_train` itself and re-encoding each piece, which would start every batch after the first
/// with no history at all).
fn fold_with_maintenance(
    model: &mut CastFold,
    q: &Quantizer,
    norm_train: &[Vec<f64>],
    hist: usize,
    maint: Option<Maintenance>,
) {
    let Some(m) = maint else {
        model.fold(q, norm_train);
        return;
    };
    let toks = q.encode(norm_train);
    let n = toks.n;
    if hist >= n {
        return;
    }
    let slots = q.slots() as i64;
    let mut pressure: i64 = 0;
    let mut pos = hist;
    while pos < n {
        let end = (pos + STREAM_BATCH).min(n);
        model.fold_tokens(&toks, pos, end);
        pressure += (end - pos) as i64 * slots;
        if pressure >= m.theta {
            model.maintain(m.num, m.den, m.max_decay_order, m.prune_min_count);
            pressure = 0; // the pressure counter's own reset, mirroring Allostasis.maintain -- the
                          // table itself is decayed/pruned above, this just tracks "since when"
        }
        pos = end;
    }
}

/// Score one already-loaded [`SeriesSet`] (one `dataset/freq/term` task) into a [`GiftRow`].
///
/// Tunes one [`FoldGenome`] for the whole task ([`tune_genome_for_task`]), fits one shared
/// [`Quantizer`] over a pooled sample ([`fit_pooled_quantizer`]), then per series: fold a fresh
/// [`CastFold`] on `train` alone against that shared quantizer (GIFT-Eval is a
/// zero-shot-per-series protocol here — no cross-series pretraining of the *count model*, but the
/// *tokenizer* is legitimately shared, same as `dkasc_stream.rs`), then score every one of
/// [`SeriesSet::test_windows`] — the fixed test windows only, never the validation window (tuning
/// on test windows is exactly the selection bias GIFT-Eval's split exists to prevent).
fn score_task(
    set: &SeriesSet,
    sampling_count: usize,
    tune_iters: u32,
    maint: Option<Maintenance>,
) -> GiftRow {
    let seasonality = metrics::seasonality_for_freq(&set.freq);
    let mut accum = GiftAccum::default();
    // top_k=4 (was 8): draw() sorts the *entire* vocabulary every single call regardless of
    // top_k (cast/model.rs's own cost, not something this harness can avoid without touching
    // that shared code) — halving top_k doesn't cut that sort, but it does halve the weighted-
    // sample step and, more importantly, keeps the ensemble's ranking work smaller per draw.
    // The real lever against the ~71M-draw scale this run hits on long-horizon tasks
    // (electricity/15T/medium: 370 series x 20 windows x 10 samples x 480 steps x 2 slots) is
    // `sampling_count` itself — see `--samples`'s default below.
    let opt = Sampling {
        temperature: 1.0,
        top_k: 4,
        count: sampling_count,
        seed: 1234,
        mean: false,
    };
    let task_genome = tune_genome_for_task(set, tune_iters);
    let q = fit_pooled_quantizer(set, &task_genome);

    for (si, series) in set.series.iter().enumerate() {
        let train = set.train(series);
        let g = clamp_to_series(&task_genome, train.len());
        if train.len() <= g.hist + 1 {
            continue; // too short to leave any context after fitting even hist=1 — skip, don't fake a score
        }

        // Fit this series' own Window (cheap, O(train_len), no iteration — stays per-series) and
        // fold a fresh CastFold against the SHARED quantizer `q`; the model never sees anything
        // at or after `train_end` (the validation window used for tuning ends exactly there too).
        // `train` is imputed before fitting — `Window::fit`'s mean/std would themselves become
        // NaN from even one missing observation otherwise (see `impute_forward`'s doc comment).
        let train_imputed = impute_forward(train);
        let w = Window::fit(
            std::slice::from_ref(&train_imputed),
            0,
            train_imputed.len(),
            CLIP,
        );
        let norm_train = w.apply(&[train_imputed]);
        let mut model = CastFold::with_order(&q, g.hist, g.order_cap);
        fold_with_maintenance(&mut model, &q, &norm_train, g.hist, maint);
        let reader = model.reader();
        drop(norm_train); // training data no longer needed; every window below uses its own tail slice

        for wi in 0..set.windows {
            let Some(tw) = set.test_window(si, wi) else {
                continue;
            };
            let horizon = tw.target.len();
            let tail_len = g.hist + 1;
            if tw.context.len() < tail_len {
                continue; // shouldn't happen (context only grows past `train`), but stay honest
            }
            // Impute the model's input context; `tw.target` stays raw and is scored through
            // `GiftAccum`'s `mask_invalid_label` handling, not imputed — a missing observation is
            // unknown, not zero-error-if-predicted-as-last-value.
            let tail = impute_forward(&tw.context[tw.context.len() - tail_len..]);
            let norm_tail = w.apply(&[tail]);

            let ens = reader.ensemble(&q, &norm_tail, tail_len, horizon, &opt);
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
            // ens / ens_denorm / quantiles / lo / hi / mean all drop here — nothing from this
            // window survives past this iteration.
        }
    }
    accum.finish()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tasks: Vec<String> = Vec::new();
    let mut out_path = std::path::PathBuf::from("results/castfold/all_results.csv");
    let mut sampling_count: usize = 5;
    let mut tune_iters: u32 = 8;
    let mut all = false;
    let mut resume = false;
    let mut maintain_theta: i64 = 0; // 0 = off (baseline, unbounded accumulation)
    let mut maintain_num: i64 = 9;
    let mut maintain_den: i64 = 10;
    let mut maintain_max_order: u8 = 1; // orders <= this decay; orders above are pruned instead
    let mut maintain_prune_min_count: i64 = 2;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--task" => {
                i += 1;
                tasks.push(args.get(i).cloned().expect("--task needs a value"));
            }
            "--all" => all = true,
            "--resume" => resume = true,
            "--out" => {
                i += 1;
                out_path = std::path::PathBuf::from(args.get(i).expect("--out needs a value"));
            }
            "--samples" => {
                i += 1;
                sampling_count = args.get(i).expect("--samples needs a value").parse().expect("--samples must be a number");
            }
            "--tune-iters" => {
                i += 1;
                tune_iters = args.get(i).expect("--tune-iters needs a value").parse().expect("--tune-iters must be a number");
            }
            "--maintain-theta" => {
                i += 1;
                maintain_theta = args.get(i).expect("--maintain-theta needs a value").parse().expect("--maintain-theta must be a number");
            }
            "--maintain-num" => {
                i += 1;
                maintain_num = args.get(i).expect("--maintain-num needs a value").parse().expect("--maintain-num must be a number");
            }
            "--maintain-den" => {
                i += 1;
                maintain_den = args.get(i).expect("--maintain-den needs a value").parse().expect("--maintain-den must be a number");
            }
            "--maintain-max-order" => {
                i += 1;
                maintain_max_order = args.get(i).expect("--maintain-max-order needs a value").parse().expect("--maintain-max-order must be a number");
            }
            "--maintain-prune-min-count" => {
                i += 1;
                maintain_prune_min_count = args.get(i).expect("--maintain-prune-min-count needs a value").parse().expect("--maintain-prune-min-count must be a number");
            }
            other => panic!("unknown argument {other:?} (usage: --task DATASET/FREQ/TERM [--task ...] | --all [--resume] [--out PATH] [--samples N] [--tune-iters N] [--maintain-theta N] [--maintain-num A] [--maintain-den B] [--maintain-max-order O] [--maintain-prune-min-count C])"),
        }
        i += 1;
    }
    if !all && tasks.is_empty() {
        eprintln!("usage: gift_eval --task DATASET/FREQ/TERM [--task ...] | --all [--resume] [--out PATH] [--samples N] [--tune-iters N] [--maintain-theta N] [--maintain-num A] [--maintain-den B] [--maintain-max-order O] [--maintain-prune-min-count C]");
        std::process::exit(2);
    }
    let maint = (maintain_theta > 0).then_some(Maintenance {
        num: maintain_num,
        den: maintain_den,
        theta: maintain_theta,
        max_decay_order: maintain_max_order,
        prune_min_count: maintain_prune_min_count,
    });
    if let Some(m) = maint {
        eprintln!(
            "--maintain-theta {}: orders <= {} decay by {}/{}, orders > {} pruned at min_count {} (Song.Necessity's threshold trigger on the count fold)",
            m.theta, m.max_decay_order, m.num, m.den, m.max_decay_order, m.prune_min_count
        );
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

    // --resume: whatever tasks already have a row in `out_path` (this run or an earlier one that
    // got interrupted, e.g. by memory pressure from an unrelated process) are skipped, and new
    // rows are appended rather than the file being truncated. Without --resume this always starts
    // the file fresh, same as before.
    let already_done: std::collections::HashSet<String> = if resume && out_path.exists() {
        std::fs::read_to_string(&out_path)
            .map(|s| {
                s.lines()
                    .skip(1) // header
                    .filter_map(|line| line.split(',').next())
                    .map(|s| s.to_string())
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Default::default()
    };
    if !already_done.is_empty() {
        tasks.retain(|t| !already_done.contains(t));
        eprintln!(
            "--resume: {} task(s) already in {out_path:?}, skipping those — {} remaining",
            already_done.len(),
            tasks.len()
        );
    }

    let write_header = !(resume && out_path.exists());
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(resume)
        .truncate(!resume)
        .open(&out_path)
        .expect("open output csv");
    if write_header {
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

    let t0 = std::time::Instant::now();
    for (idx, task) in tasks.iter().enumerate() {
        let parts: Vec<&str> = task.split('/').collect();
        let dataset_key = match parts.as_slice() {
            [d, _f, _t] => *d,
            _ => {
                eprintln!("skip {task:?}: expected DATASET/FREQ/TERM");
                continue;
            }
        };
        let path = modelfold::cast::gift::default_data_dir()
            .join(modelfold::cast::gift::dataset_file_name(task));
        eprintln!("[{}/{}] {task} ({path:?})", idx + 1, tasks.len());
        let set = match SeriesSet::load(&path) {
            Ok(s) => s,
            Err(e) if e.is_not_found() => {
                eprintln!("  SKIP: not exported yet — {e}");
                continue;
            }
            Err(e) => {
                eprintln!("  SKIP: {e}");
                continue;
            }
        };
        let row = score_task(&set, sampling_count, tune_iters, maint);
        drop(set); // this task's series data is done; the next task loads its own file fresh

        let (domain, num_variates) = domain_and_variates(dataset_key);
        writeln!(out, "{task},castfold,{row},{domain},{num_variates}").unwrap();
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
