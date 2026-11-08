//! `gift_eval_select` — the cross-architecture selector `CAPABILITY_MAP.md` flagged as the one
//! real remaining gap: nothing measured and picked the best of {CastFold, DirectFold, LinearFold}
//! per task the way `cast::ontology::OntologyForecaster` measures and picks exogenous features.
//!
//! The pattern is not new: `crate::train::evolve::admits(incumbent, cand)` already is a champion/
//! challenger admission gate (an MDL ledger comparison) for byte-level `CountLM`s, and
//! `OntologyForecaster::forecast` already is "discover candidates → score each on validation →
//! keep the winner → report test" for exogenous features. This binary is the same two patterns,
//! applied to *architecture* instead of *byte model* or *feature set*: for each task, every head is
//! folded and scored on that task's own validation window (never test), the lowest-MAE head wins,
//! and only the winner's forecast is scored on the real test windows.
//!
//! ```text
//! cargo run --release -p modelfold --bin gift_eval_select -- --all --out results/castfold/select_results.csv
//! ```

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::cast::direct::Anchor;
use modelfold::cast::gift::{
    clamp_to_series, dataset_file_name, default_data_dir, domain_and_variates, impute_forward,
    SeriesSet,
};
use modelfold::cast::gluonts::season_for_freq;
use modelfold::cast::harness::{fit_pooled_quantizer, tune_genome_for_task, FoldGenome};
use modelfold::cast::linear::LinearFold;
use modelfold::cast::metrics::{self, ensemble_quantiles, GiftAccum, GiftRow};
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::moments::MomentAccum;
use modelfold::cast::phasefold::{DfConfig, DirectFold};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::Window;
use std::io::Write;

const CLIP: f64 = 5.0;
const LAMBDA_GRID: [f64; 5] = [0.1, 1.0, 10.0, 100.0, 1000.0];

/// Which architecture won a task's validation round — recorded alongside the test score so the
/// selection is auditable, not just asserted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
// The variant names are the fold names the selector reports; the shared `Fold` suffix is the point.
#[allow(clippy::enum_variant_names)]
enum Champion {
    CastFold,
    DirectFold,
    LinearFold,
}

impl std::fmt::Display for Champion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Champion::CastFold => "castfold",
            Champion::DirectFold => "directfold",
            Champion::LinearFold => "linearfold",
        };
        write!(f, "{s}")
    }
}

/// How many series each candidate is validated against — same bounded-sample shape as
/// `harness::TASK_TUNE_SAMPLE`, so the selection round costs `O(sample)`, not `O(series)`.
const VALIDATION_SAMPLE: usize = 15;

/// One head's validation evidence, scored the way `crate::train::evolve::admits` scores a candidate: the MDL
/// ledger `f() = bits(M) + bits(D|M)`. `bits_m` is the head's own folded state (bytes × 8) over
/// the sampled series; `bits_d` is the per-series Gaussian code length of its validation
/// residuals, `nᵢ/2·log₂(2πe·σᵢ²)` summed over series (each series coded at its own residual
/// scale, so a large-unit series can't drown the rest).
///
/// This replaces a raw validation-MAE comparison for one specific, measured reason: CastFold's
/// genome search (5 knobs, tuned on the same sampled series the comparison then reads) can
/// overfit its sample and win the screen while losing the test — observed directly on
/// `bitbrains_fast_storage/5T/short` (screen champion castfold at val 4.55, test MASE 0.9039,
/// against DirectFold/LinearFold's standalone 0.6631/0.6615 on the same task). The ledger is the
/// fold's own answer to that: a genome that memorizes carries a bigger table, and `bits_m`
/// charges for exactly that capacity — no second holdout sample, no per-architecture margin
/// heuristics, the same one-line admission rule `evolve.rs` already uses.
#[derive(Clone, Copy, Debug)]
struct Evidence {
    mae: f64,
    bits: f64,
}

/// The flat wire cost per non-zero model entry, in bits — `crate::train::evolve::ModelCost::PerEntry`'s own
/// pricing (120 in `evolve.rs`'s tests), ported here so all three heads are priced symmetrically:
/// castfold's stored pairs, DirectFold's occupied cells, LinearFold's solved parameters are each
/// "one entry". Raw struct bytes (`size_bytes × 8`) was the first cut and over-priced count
/// tables ~4× relative to this wire cost, which is what over-taxed DirectFold on short-window
/// tasks (the ett2 regression).
const PER_ENTRY_BITS: f64 = 120.0;

/// Gaussian two-part code length of one series' validation residuals: `n/2 · log₂(2πe·σ²)`,
/// σ² clamped away from zero so a perfectly-memorized window doesn't emit `-inf` bits.
fn residual_bits(sse: f64, n: u32) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let var = (sse / f64::from(n)).max(1e-12);
    0.5 * f64::from(n) * (2.0 * std::f64::consts::PI * std::f64::consts::E * var).log2()
}

/// CastFold's validation MAE, at the genome `tune_genome_for_task` already picked for it.
fn validate_castfold(
    set: &SeriesSet,
    genome: &FoldGenome,
    q: &Quantizer,
    sample: &[usize],
) -> Evidence {
    let mut total = 0.0;
    let mut count = 0u32;
    let mut bits = 0.0f64;
    for &si in sample {
        let series = &set.series[si];
        let train = set.train(series);
        let Some(val) = set.validation_window(si) else {
            continue;
        };
        let g = clamp_to_series(genome, train.len());
        if train.len() <= g.hist + 1 || val.context.len() < g.hist + 1 {
            continue;
        }
        let train_imputed = impute_forward(train);
        let w = Window::fit(
            std::slice::from_ref(&train_imputed),
            0,
            train_imputed.len(),
            CLIP,
        );
        let norm_train = w.apply(&[train_imputed]);
        let mut model = CastFold::with_order(q, g.hist, g.order_cap);
        model.fold(q, &norm_train);
        let reader = model.reader();
        bits += (reader.size_bytes() / 8) as f64 * PER_ENTRY_BITS; // pairs are 8 bytes each -> entries

        let tail_len = g.hist + 1;
        let tail = impute_forward(&val.context[val.context.len() - tail_len..]);
        let norm_tail = w.apply(&[tail]);
        let opt = Sampling {
            temperature: 1.0,
            top_k: 1,
            count: 1,
            seed: 7,
            mean: true,
        };
        let f = reader.forecast(q, &norm_tail, tail_len, val.target.len(), &opt);

        // GIFT-Eval's own convention (`GiftAccum::update`'s `mask_invalid_label`): a NaN target is
        // an unknown observation, not a zero-error match — masked out of the average, not left to
        // poison it. Unmasked, one NaN in the sample corrupts this whole task's screen (observed:
        // `bitbrains_fast_storage/5T/short` returned NaN here before this fix).
        let mut err = 0.0;
        let mut sse = 0.0;
        let mut h_count = 0u32;
        for h in 0..val.target.len() {
            if !val.target[h].is_finite() {
                continue;
            }
            let e = w.denorm(0, f.steps[h][0]) - val.target[h];
            err += e.abs();
            sse += e * e;
            h_count += 1;
        }
        if h_count > 0 {
            total += err / h_count as f64;
            count += 1;
            bits += residual_bits(sse, h_count);
        }
    }
    if count == 0 {
        Evidence {
            mae: f64::MAX,
            bits: f64::MAX,
        }
    } else {
        Evidence {
            mae: total / count as f64,
            bits,
        }
    }
}

/// DirectFold's validation MAE, at `DfConfig::default()` — the module's own shipped config, never
/// tuned per task, same as `gift_eval_direct.rs`.
/// Per-series z-score stats for pooling heterogeneous series into ONE shared table — mean/std
/// read off [`MomentAccum`] in one pass over the train split.
fn zstats(train_imputed: &[f64]) -> (f64, f64) {
    let m = MomentAccum::fold(train_imputed);
    (m.mean(), m.std().max(1e-9))
}

/// Per-series (solo) DirectFold, deliberately NOT pooled. A pooled `fold_more` variant was built
/// here on 2026-08-05 and reverted the same day after reviewing the pre-registered record:
/// commits `56362ee`/`aefbc59` already measured within-config pooling — including the exact
/// z-scored construction (`A_POOL_Z`, +3.14% worse than solo) and a deliberately-leaking positive
/// control that ALSO lost — and diagnosed the mechanism (`w = n/(n+α)` reads pooled count as
/// confidence when it is really aggregation; no finite α fixes saturation). "No leak-free
/// refinement of this construction is worth trying." Solo per-series tables are load-bearing,
/// not waste.
fn validate_directfold(set: &SeriesSet, season: usize, sample: &[usize]) -> Evidence {
    let mut cfg = DfConfig::default();
    let max_horizon = (0..set.series.len())
        .find_map(|si| set.test_window(si, 0))
        .map(|tw| tw.target.len())
        .unwrap_or(48);
    cfg.max_horizon = max_horizon.max(1);

    let mut total = 0.0;
    let mut count = 0u32;
    let mut bits = 0.0f64;
    for &si in sample {
        let series = &set.series[si];
        let train = set.train(series);
        if train.len() < 2 {
            continue;
        }
        let Some(val) = set.validation_window(si) else {
            continue;
        };
        let train_imputed = impute_forward(train);
        let model = DirectFold::fit(&train_imputed, season, cfg);
        let occ = model.occupancy();
        bits += occ.occupied.iter().sum::<usize>() as f64 * PER_ENTRY_BITS;
        let context = impute_forward(val.context);
        if context.is_empty() {
            continue;
        }
        let horizon = val.target.len().min(cfg.max_horizon);
        let mean = model.forecast(&context, horizon);
        let mut err = 0.0;
        let mut sse = 0.0;
        let mut h_count = 0u32;
        for h in 0..horizon {
            if !val.target[h].is_finite() {
                continue;
            }
            let e = mean[h] - val.target[h];
            err += e.abs();
            sse += e * e;
            h_count += 1;
        }
        if h_count > 0 {
            total += err / h_count as f64;
            count += 1;
            bits += residual_bits(sse, h_count);
        }
    }
    if count == 0 {
        Evidence {
            mae: f64::MAX,
            bits: f64::MAX,
        }
    } else {
        Evidence {
            mae: total / count as f64,
            bits,
        }
    }
}

/// LinearFold's validation MAE at its own best `lambda` from [`LAMBDA_GRID`].
/// Fold each sampled series **once**, then solve at every [`LAMBDA_GRID`] value on that same
/// accumulator — `linear.rs`'s own point about ridge: "`λ` enters only at solve time, so the
/// whole ridge path is one accumulation and one Cholesky solve per value." The previous version
/// of this function re-folded every series from scratch inside the lambda loop (5×  redundant
/// accumulation over potentially millions of rows for a long series) — the real cost behind
/// "the task loader is taking too long" on the heavy tasks; the loader itself loads once per task
/// and was never the bottleneck.
fn validate_linearfold(
    set: &SeriesSet,
    lookback: usize,
    period: usize,
    sample: &[usize],
) -> (f64, Evidence) {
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

    let mut best_lambda = LAMBDA_GRID[0];
    let mut best = Evidence {
        mae: f64::MAX,
        bits: f64::MAX,
    };
    for &lambda in &LAMBDA_GRID {
        let mut total = 0.0;
        let mut count = 0u32;
        let mut bits = 0.0f64;
        for f in &folded {
            let read = f.fold.solve(lambda);
            bits += read.params() as f64 * PER_ENTRY_BITS;
            let mut out = vec![0.0f64; f.target.len()];
            read.predict(&f.context, &[], f.context.len(), &mut out);
            let mut err = 0.0;
            let mut sse = 0.0;
            let mut h_count = 0u32;
            for (&p, &t) in out.iter().zip(f.target) {
                if !t.is_finite() {
                    continue;
                }
                let e = p - t;
                err += e.abs();
                sse += e * e;
                h_count += 1;
            }
            if h_count > 0 {
                total += err / h_count as f64;
                count += 1;
                bits += residual_bits(sse, h_count);
            }
        }
        if count > 0 {
            let cand = Evidence {
                mae: total / count as f64,
                bits,
            };
            if cand.bits < best.bits {
                best = cand;
                best_lambda = lambda;
            }
        }
    }
    (best_lambda, best)
}

/// Score the whole task's test windows with `Champion`'s architecture — the "report test" half of
/// discover→score→select, run exactly once, only for the winner.
#[allow(clippy::too_many_arguments)]
fn score_with_champion(
    set: &SeriesSet,
    champion: Champion,
    genome: &FoldGenome,
    castfold_q: &Quantizer,
    season: usize,
    linear_lookback: usize,
    linear_period: usize,
    linear_lambda: f64,
) -> GiftRow {
    let seasonality = metrics::seasonality_for_freq(&set.freq);
    let mut accum = GiftAccum::default();

    match champion {
        Champion::CastFold => {
            let opt = Sampling {
                temperature: 1.0,
                top_k: 4,
                count: 5,
                seed: 1234,
                mean: false,
            };
            for (si, series) in set.series.iter().enumerate() {
                let train = set.train(series);
                let g = clamp_to_series(genome, train.len());
                if train.len() <= g.hist + 1 {
                    continue;
                }
                let train_imputed = impute_forward(train);
                let w = Window::fit(
                    std::slice::from_ref(&train_imputed),
                    0,
                    train_imputed.len(),
                    CLIP,
                );
                let norm_train = w.apply(&[train_imputed]);
                let mut model = CastFold::with_order(castfold_q, g.hist, g.order_cap);
                model.fold(castfold_q, &norm_train);
                let reader = model.reader();

                for wi in 0..set.windows {
                    let Some(tw) = set.test_window(si, wi) else {
                        continue;
                    };
                    let horizon = tw.target.len();
                    let tail_len = g.hist + 1;
                    if tw.context.len() < tail_len {
                        continue;
                    }
                    let tail = impute_forward(&tw.context[tw.context.len() - tail_len..]);
                    let norm_tail = w.apply(&[tail]);
                    let ens = reader.ensemble(castfold_q, &norm_tail, tail_len, horizon, &opt);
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
        }
        Champion::DirectFold => {
            let mut cfg = DfConfig::default();
            let max_horizon = (0..set.series.len())
                .find_map(|si| set.test_window(si, 0))
                .map(|tw| tw.target.len())
                .unwrap_or(48);
            cfg.max_horizon = max_horizon.max(1);
            let mut qs = vec![0.025];
            qs.extend_from_slice(&metrics::QUANTILE_LEVELS);
            qs.push(0.975);

            // Per-series (solo) fits — see `validate_directfold`'s doc for why the pooled
            // `fold_more` variant was reverted (the pre-registered record already refuted it).
            for (si, series) in set.series.iter().enumerate() {
                let train = set.train(series);
                if train.len() < 2 {
                    continue;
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
        }
        Champion::LinearFold => {
            let max_horizon = (0..set.series.len())
                .find_map(|si| set.test_window(si, 0))
                .map(|tw| tw.target.len())
                .unwrap_or(48);
            for (si, series) in set.series.iter().enumerate() {
                let train = set.train(series);
                if train.len() <= linear_lookback + linear_period {
                    continue;
                }
                let train_imputed = impute_forward(train);
                let mut fold = LinearFold::new(
                    linear_lookback,
                    max_horizon,
                    Anchor::Seasonal,
                    linear_period,
                    false,
                    0,
                );
                fold.fold(&[train_imputed], &[], 0, train.len(), 1);
                let read = fold.solve(linear_lambda);

                for wi in 0..set.windows {
                    let Some(tw) = set.test_window(si, wi) else {
                        continue;
                    };
                    let horizon = tw.target.len();
                    let context = impute_forward(tw.context);
                    if context.len() < linear_lookback {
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
        }
    }
    accum.finish()
}

/// Two-phase selection: a **cheap** screen with every architecture at its untuned default,
/// then expensive per-architecture tuning only for whichever one actually won the screen.
///
/// The version this replaced ran `tune_genome_for_task` (5 candidate genomes × `VALIDATION_SAMPLE`
/// series, each a fresh `Quantizer::fit`+`CastFold::fold` — ~100 full fold cycles) unconditionally,
/// before knowing whether CastFold even had a chance of winning. Every measurement this session
/// has CastFold losing to both other heads on nearly every task, so that tuning cost was being
/// paid up front on the architecture least likely to need it. Screening at `FoldGenome::seed()`
/// first and only tuning the actual winner means the (large, `Quantizer::fit`-heavy) genome search
/// runs on at most one architecture per task, and skips entirely on the — typical — task where
/// CastFold isn't competitive even untuned.
fn select_and_score(set: &SeriesSet, tune_iters: u32) -> (Champion, [f64; 3], GiftRow) {
    let season = season_for_freq(&set.freq);
    let n = set.series.len();
    let sample_n = VALIDATION_SAMPLE.min(n);
    let sample: Vec<usize> = (0..sample_n).map(|i| i * n / sample_n).collect();

    // Phase 1: cheap screen, every head at its default — no genome search yet. Comparison is by
    // the MDL ledger (`Evidence::bits` — see that type's doc), not raw MAE: a bigger table has to
    // buy its accuracy in code-length terms, which is what keeps a many-knob genome from winning
    // the screen by memorizing the sample.
    let seed_genome = FoldGenome::seed();
    let screen_q = fit_pooled_quantizer(set, &seed_genome);
    let castfold_screen = validate_castfold(set, &seed_genome, &screen_q, &sample);
    let direct_ev = validate_directfold(set, season, &sample);
    let linear_lookback = season.clamp(8, 512);
    let (linear_lambda, linear_ev) =
        validate_linearfold(set, linear_lookback, season.max(1), &sample);

    let screen_champion =
        if castfold_screen.bits <= direct_ev.bits && castfold_screen.bits <= linear_ev.bits {
            Champion::CastFold
        } else if direct_ev.bits <= linear_ev.bits {
            Champion::DirectFold
        } else {
            Champion::LinearFold
        };

    // Phase 2: only CastFold winning the screen justifies paying for a real genome search — and
    // the tuned genome must then beat the untuned one on the LEDGER, not just MAE: extra capacity
    // it bought during tuning is charged, so a memorizing genome loses to its own seed here.
    let (genome, castfold_q, castfold_ev, champion) = if screen_champion == Champion::CastFold {
        let tuned = tune_genome_for_task(set, tune_iters);
        let tuned_q = fit_pooled_quantizer(set, &tuned);
        let tuned_ev = validate_castfold(set, &tuned, &tuned_q, &sample);
        if tuned_ev.bits < castfold_screen.bits {
            (tuned, tuned_q, tuned_ev, Champion::CastFold)
        } else {
            (seed_genome, screen_q, castfold_screen, Champion::CastFold)
        }
    } else {
        (seed_genome, screen_q, castfold_screen, screen_champion)
    };

    let scores = [castfold_ev.mae, direct_ev.mae, linear_ev.mae];
    let row = score_with_champion(
        set,
        champion,
        &genome,
        &castfold_q,
        season,
        linear_lookback,
        season.max(1),
        linear_lambda,
    );
    (champion, scores, row)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tasks: Vec<String> = Vec::new();
    let mut out_path = std::path::PathBuf::from("results/castfold/select_results.csv");
    let mut tune_iters: u32 = 4;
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
            "--tune-iters" => {
                i += 1;
                tune_iters = args.get(i).expect("--tune-iters needs a value").parse().expect("--tune-iters must be a number");
            }
            other => panic!("unknown argument {other:?} (usage: --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH] [--tune-iters N])"),
        }
        i += 1;
    }
    if !all && tasks.is_empty() {
        eprintln!("usage: gift_eval_select --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH] [--tune-iters N]");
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
        "dataset,model,champion,val_mae_castfold,val_mae_directfold,val_mae_linearfold,\
         eval_metrics/MSE[mean],eval_metrics/MSE[0.5],eval_metrics/MAE[0.5],\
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
        let (champion, val_scores, row) = select_and_score(&set, tune_iters);
        drop(set);

        let (domain, num_variates) = domain_and_variates(dataset_key);
        writeln!(
            out,
            "{task},castfold-select,{champion},{:.6},{:.6},{:.6},{row},{domain},{num_variates}",
            val_scores[0], val_scores[1], val_scores[2]
        )
        .unwrap();
        out.flush().unwrap();
        eprintln!(
            "  champion={champion}  MASE[0.5]={:.4}  sMAPE[0.5]={:.4}  ({:.1}s elapsed)",
            row.mase_median,
            row.smape_median,
            t0.elapsed().as_secs_f64()
        );
    }
    eprintln!("done in {:.1}s -> {out_path:?}", t0.elapsed().as_secs_f64());
}
