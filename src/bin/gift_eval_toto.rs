//! `gift_eval_toto` — run Datadog's **Toto-Open-Base-1.0** through modelfold's native Rust forward pass
//! (`cast::toto`, real checkpoint weights) over GIFT-Eval tasks and write the 11-metric leaderboard CSV.
//!
//! ```text
//! gift_eval_toto --task hospital/M/short --out results/toto_hospital.csv \
//!     [--samples 256] [--seed 42] [--batch 16] [--threads 2] [--format f32|bf16|i8] [--weights DIR]
//!     [--mode samples|analytic] [--impute zero|ffill] [--cap 4096] [--limit-items N]
//! ```
//!
//! Recipe = the leaderboard notebook (`gift-eval/notebooks/toto.ipynb`, `Toto-Open-Base-1.0`):
//! * 256 sample paths per forecast, KV-cached autoregressive decoding (patch 64), quantiles are nearest-rank order
//!   statistics of the sorted samples (`gluonts SampleForecast.quantile`), `MSE[mean]` uses the sample mean, and MSIS uses
//!   the real 0.025/0.975 sample quantiles (so every column is comparable to the leaderboard's).
//! * Context length per dataset = `max(min(4096, shortest_series - (windows + 1) * prediction_length), 64)`; the last
//!   points of the history are used, front-padded with masked zeros if shorter.
//! * Missing values: `--impute zero` (default) replaces NaN by 0.0 *as a valid observation*, which is what the reference does
//!   (gluonts `AddObservedValuesIndicator` default `DummyValueImputation(0)`); `ffill` forward-fills instead.
//! * Multivariate datasets (`<item>_dim<i>` series) are forecast jointly, one `[V, T]` group per item and window, so the
//!   space-wise attention layer sees all variates, as in the leaderboard run (`to_univariate=False`).
//! * Sampling cannot reproduce torch's random stream; per-(item, window) seeds are derived from `--seed`.
//! * `--mode analytic`: deterministic closed-form mixture quantiles (mean fed back between patches) instead of samples.
//! * Model name column: `toto-modelfold` (fp32 samples); suffixes `-bf16`, `-int8`, `-analytic`, `-s<N>` for other settings.

use modelfold::cast::gift::{
    dataset_file_name, default_data_dir, domain_and_variates, impute_forward, SeriesSet,
};
use modelfold::cast::metrics::{self, GiftAccum};
use modelfold::cast::toto::{nearest_rank_index, Group, Toto, WeightFormat};
use std::io::Write;

const LEVELS: [f64; 11] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.025, 0.975];

struct Item<'a> {
    /// series indices of the variates
    members: Vec<usize>,
    mult: usize,
    window: usize,
    seed: u64,
    _p: std::marker::PhantomData<&'a ()>,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tasks: Vec<String> = Vec::new();
    let mut out_path = std::path::PathBuf::from("results/toto_results.csv");
    let (mut samples, mut seed, mut batch, mut threads, mut cap) =
        (256usize, 42u64, 16usize, 0usize, 4096usize);
    let mut fmt = WeightFormat::F32;
    let mut weights = "/home/user/mf-toto-w/open-base".to_string();
    let (mut analytic, mut ffill, mut all) = (false, false, false);
    let mut limit_items = 0usize;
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
            "--samples" => samples = val().parse().expect("--samples N"),
            "--seed" => seed = val().parse().expect("--seed N"),
            "--batch" => batch = val().parse().expect("--batch N"),
            "--threads" => threads = val().parse().expect("--threads N"),
            "--cap" => cap = val().parse().expect("--cap N"),
            "--format" => fmt = WeightFormat::parse(&val()).expect("--format f32|bf16|i8"),
            "--weights" => weights = val(),
            "--mode" => analytic = val() == "analytic",
            "--impute" => ffill = val() == "ffill",
            "--limit-items" => limit_items = val().parse().expect("--limit-items N"),
            "--name-suffix" => name_suffix = val(),
            other => panic!("unknown argument {other:?}"),
        }
        i += 1;
    }
    if !all && tasks.is_empty() {
        eprintln!("usage: gift_eval_toto --task DATASET/FREQ/TERM [--task ...] | --all [--out PATH] [--samples N] [--seed N]");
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
    let mut model_name = "toto-modelfold".to_string();
    match fmt {
        WeightFormat::F32 => {}
        WeightFormat::Bf16 => model_name.push_str("-bf16"),
        WeightFormat::I8 => model_name.push_str("-int8"),
    }
    if analytic {
        model_name.push_str("-analytic");
    } else if samples != 256 {
        model_name.push_str(&format!("-s{samples}"));
    }
    model_name.push_str(&name_suffix);

    let t_load = std::time::Instant::now();
    let model = Toto::load(&weights, fmt).unwrap_or_else(|e| panic!("load {weights}: {e}"));
    eprintln!(
        "loaded toto ({fmt:?}, {} MB weights) in {:.1}s; threads={}",
        model.weight_bytes() >> 20,
        t_load.elapsed().as_secs_f64(),
        rayon::current_num_threads()
    );
    let patch = model.config().patch;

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
        let horizon = set.prediction_length;
        let wins = set.windows;
        // item groups: `<item>_dim<i>` series belong together (multivariate item); every other series is its own group.
        // Exact duplicates (electricity/15T is exported three times) are run once and counted `mult` times: a duplicate
        // contributes identical cells, so this changes no metric.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut mult: Vec<usize> = Vec::new();
        let mut keys: std::collections::HashMap<String, usize> = Default::default();
        let mut seen_plain: std::collections::HashMap<String, usize> = Default::default();
        for (si, s) in set.series.iter().enumerate() {
            match s.name.rsplit_once("_dim") {
                Some((k, d)) if !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()) => {
                    let gi = *keys.entry(k.to_string()).or_insert_with(|| {
                        groups.push(Vec::new());
                        mult.push(1);
                        groups.len() - 1
                    });
                    groups[gi].push(si);
                }
                _ => {
                    if let Some(&gi) = seen_plain.get(&s.name) {
                        if set.series[groups[gi][0]].values == s.values {
                            mult[gi] += 1;
                            continue;
                        }
                    }
                    seen_plain.entry(s.name.clone()).or_insert(groups.len());
                    groups.push(vec![si]);
                    mult.push(1);
                }
            }
        }
        let min_len = set.series.iter().map(|s| s.len()).min().unwrap_or(0);
        let ctx = (min_len.saturating_sub((wins + 1) * horizon))
            .min(cap)
            .max(patch);
        let mut items: Vec<Item> = Vec::new();
        for (gi, g) in groups.iter().enumerate() {
            for w in 0..wins {
                items.push(Item {
                    members: g.clone(),
                    mult: mult[gi],
                    window: w,
                    seed: seed
                        .wrapping_mul(1_000_003)
                        .wrapping_add((gi * wins + w) as u64),
                    _p: Default::default(),
                });
            }
        }
        if limit_items > 0 {
            items.truncate(limit_items);
        }
        let mut accum = GiftAccum::default();
        let t_task = std::time::Instant::now();
        let mut model_secs = 0.0f64;
        let mut n_fore = 0usize;
        for chunk in items.chunks(batch.max(1)) {
            let mut gs: Vec<Group> = Vec::with_capacity(chunk.len());
            let mut wins_v = Vec::with_capacity(chunk.len());
            for it in chunk {
                let v = it.members.len();
                let mut data = vec![0f32; v * ctx];
                let mut valid = vec![false; v * ctx];
                let mut tw = Vec::with_capacity(v);
                for (vi, &si) in it.members.iter().enumerate() {
                    let w = set.test_window(si, it.window).expect("window");
                    let hist: Vec<f64> = if ffill {
                        impute_forward(w.context)
                    } else {
                        w.context
                            .iter()
                            .map(|&x| if x.is_finite() { x } else { 0.0 })
                            .collect()
                    };
                    let from = hist.len().saturating_sub(ctx);
                    let h = &hist[from..];
                    let pad = ctx - h.len();
                    for (j, &x) in h.iter().enumerate() {
                        data[vi * ctx + pad + j] = x as f32;
                        valid[vi * ctx + pad + j] = true;
                    }
                    tw.push(w);
                }
                gs.push(Group {
                    v,
                    t: ctx,
                    data,
                    valid: Some(valid),
                });
                wins_v.push(tw);
            }
            let seeds: Vec<u64> = chunk.iter().map(|c| c.seed).collect();
            let t = std::time::Instant::now();
            // per group: per variate -> (mean, quantiles, lo, hi)
            type Pred = (Vec<f64>, Vec<[f64; 9]>, Vec<f64>, Vec<f64>);
            let preds: Vec<Vec<Pred>> = if analytic {
                let fc = model.forecast_analytic(&gs, horizon, &LEVELS);
                fc.iter()
                    .map(|f| {
                        (0..f.v)
                            .map(|vi| {
                                let mean: Vec<f64> = (0..horizon)
                                    .map(|h| f64::from(f.mean[vi * horizon + h]))
                                    .collect();
                                let q =
                                    |h: usize, l: usize| f.quantiles[(vi * horizon + h) * 11 + l];
                                let quant: Vec<[f64; 9]> = (0..horizon)
                                    .map(|h| std::array::from_fn(|k| q(h, k)))
                                    .collect();
                                let lo: Vec<f64> = (0..horizon).map(|h| q(h, 9)).collect();
                                let hi: Vec<f64> = (0..horizon).map(|h| q(h, 10)).collect();
                                (mean, quant, lo, hi)
                            })
                            .collect()
                    })
                    .collect()
            } else {
                let fc = model.forecast_samples(&gs, horizon, samples, &seeds);
                fc.iter()
                    .map(|f| {
                        (0..f.v)
                            .map(|vi| {
                                let mut mean = Vec::with_capacity(horizon);
                                let mut quant = Vec::with_capacity(horizon);
                                let (mut lo, mut hi) =
                                    (Vec::with_capacity(horizon), Vec::with_capacity(horizon));
                                for h in 0..horizon {
                                    let mut s = f.at(vi, h).to_vec();
                                    s.sort_by(|a, b| a.total_cmp(b));
                                    mean.push(
                                        s.iter().map(|&x| f64::from(x)).sum::<f64>()
                                            / s.len().max(1) as f64,
                                    );
                                    let at = |q: f64| f64::from(s[nearest_rank_index(s.len(), q)]);
                                    quant.push(std::array::from_fn(|k| at(LEVELS[k])));
                                    lo.push(at(0.025));
                                    hi.push(at(0.975));
                                }
                                (mean, quant, lo, hi)
                            })
                            .collect()
                    })
                    .collect()
            };
            model_secs += t.elapsed().as_secs_f64();
            for ((tw, pg), it) in wins_v.iter().zip(&preds).zip(chunk) {
                n_fore += 1;
                for (w, (mean, quant, lo, hi)) in tw.iter().zip(pg) {
                    let seasonal_err = metrics::seasonal_error(w.context, seasonality);
                    for _ in 0..it.mult {
                        accum.update(mean, quant, lo, hi, w.target, seasonal_err);
                    }
                }
            }
        }
        let row = accum.finish();
        let (domain, num_variates) = domain_and_variates(dataset_key);
        writeln!(out, "{task},{model_name},{row},{domain},{num_variates}").unwrap();
        out.flush().unwrap();
        eprintln!(
            "  MASE[0.5]={:.6}  CRPS={:.6}  MSIS={:.4}  ({} item-forecasts, ctx {}, model {:.1}s = {:.1} ms/forecast, task {:.1}s)",
            row.mase_median,
            row.mean_weighted_sum_quantile_loss,
            row.msis,
            n_fore,
            ctx,
            model_secs,
            1e3 * model_secs / n_fore.max(1) as f64,
            t_task.elapsed().as_secs_f64()
        );
    }
    eprintln!("done in {:.1}s -> {out_path:?}", t0.elapsed().as_secs_f64());
}
