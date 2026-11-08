//! The **standard multivariate LTSF suite**, run on the direct count fold.
//!
//! Ten datasets — ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity, Traffic, Solar, Exchange, ILI —
//! at the four horizons each is published at, under the protocol in [`modelfold::cast::ltsf`]: positional
//! splits, a train-fit `StandardScaler`, and MSE/MAE in **scaled** units over stride-`s` windows.
//!
//! ## What is selected where
//!
//! The seasonal period, the backoff depth, and the shrinkage `α` are chosen by minimizing MSE on
//! the **validation** split. The test split is read exactly once, with the configuration validation
//! chose. Folding uses the training rows only; validation rows are never folded.
//!
//! `α` and `depth` are free to sweep because they are read-time parameters: the fold accumulates
//! every tier once, and a shallower read simply stops walking the chain early. Only the period
//! requires a separate fold, so the search costs one fold per candidate period, not one per
//! configuration.
//!
//! ## Baselines
//!
//! Three naive forecasts run on identical windows, because the published tables for this benchmark
//! contain deep networks and no naive control at all:
//!
//! * **last** — repeat the final observation (persistence / random walk),
//! * **mean** — repeat the lookback mean (the instance-normalized zero forecast),
//! * **seasonal** — repeat the observation one period earlier.
//!
//! Run with `cargo run --release --example ltsf_bench -- [dataset ...]`.

use modelfold::cast::direct::{keyspace, Anchor, Config, DirectFold, DirectRead};
use modelfold::cast::knfold::{KnConfig, KnFold, KnRead};
use modelfold::cast::linear::{factors, Panel, PanelRead, Structure};
use modelfold::cast::ltsf::{window_count, Scaler, Spec, SUITE};
use rayon::prelude::*;

/// Cells (`windows × channels × horizon`) a single evaluation pass may score. Windows are strided
/// down to fit; the realized count is printed with every row.
const EVAL_CELLS: usize = 120_000_000;
/// Observations (`origins × channels × horizon`) a single fold may accumulate.
const FOLD_CELLS: usize = 15_000_000;
/// Distinct keys a fold may hold before the deepest tier is dropped, to bound resident memory.
const KEY_BUDGET: usize = 4_000_000;
/// Cells a single *validation* pass may score. Selection is a ranking, not a reported number, so it
/// runs on a coarse sweep of origins; the test pass that produces every published cell does not.
const VAL_CELLS: usize = 80_000;
/// Hard cap on validation origins scored per grid point — a ranking needs a few dozen, not the
/// whole split. This is the dominant lever on selection time: the grid re-scores val hundreds of
/// times, so O(grid × 32) beats O(grid × thousands) with no effect on the reported test number.
const MAX_VAL_ORIGINS: usize = 48;
/// Rows a single linear accumulation may take. The normal equations estimate `lookback + 1`
/// parameters, so once rows exceed that by orders of magnitude the system is already determined
/// and a thinner sweep costs nothing — unlike the count fold, where thin sweeps leave cells empty.
const LINEAR_ROWS: usize = 120_000;
/// Cross-channel factor counts swept on validation. `0` is the channel-independent model this
/// paper started with; the rest add the panel's shared component back in.
const NGLOB: &[usize] = &[0, 1, 4];
/// Channel ceiling for cross-channel factors. The probe (Round 7) shows they help only Solar (137ch,
/// at g=1 = the panel mean) and do nothing or hurt elsewhere; on very wide panels they are pure cost.
const GLOB_MAX: usize = 256;
/// Channel ceiling for the per-channel structure and the count fold's global tier. Above this a
/// panel is homogeneous and a shared map wins (Round 9), so the split is not tried — it would lose
/// and cost C solves.
const PERCH_MAX: usize = 32;
/// Channel ceiling for the Kneser-Ney head — run only where it is cheap, since it underperforms
/// both other heads and is present to characterize the approach, not to win a row.
const KN_MAX: usize = 0;
/// Channel ceiling for the count fold. The count table pools the whole panel (keys omit the
/// channel), so above this a channel subsample folds densely for the same distribution estimate at
/// a fraction of the accumulate cost — the count fold's own sparsity, not origin striding.
const COUNT_MAX_CHANS: usize = 128;
/// Above this channel count the count fold is skipped entirely: its accumulate throughput on very
/// wide panels is too low to afford in the grid, and it loses to the pooled linear map there anyway
/// (Round 9 — wide panels are homogeneous). Those rows report the linear head and baselines only.
const COUNT_PANEL_MAX: usize = 200;

/// Sum of squared and absolute error, and the cell count behind them.
#[derive(Clone, Copy, Default)]
struct Err2 {
    sse: f64,
    sae: f64,
    n: usize,
}

impl Err2 {
    fn add(&mut self, p: f64, t: f64) {
        let d = p - t;
        self.sse += d * d;
        self.sae += d.abs();
        self.n += 1;
    }
    fn merge(mut self, o: Err2) -> Err2 {
        self.sse += o.sse;
        self.sae += o.sae;
        self.n += o.n;
        self
    }
    fn mse(&self) -> f64 {
        self.sse / self.n.max(1) as f64
    }
    fn mae(&self) -> f64 {
        self.sae / self.n.max(1) as f64
    }
}

/// The origins a split admits, strided so the scored cell count fits `budget`.
///
/// The stride is nudged off any common factor with `period`, so a strided sweep still visits every
/// seasonal phase instead of locking onto one.
fn origins(
    b: (usize, usize),
    l: usize,
    h: usize,
    chans: usize,
    period: usize,
    budget: usize,
) -> (Vec<usize>, usize) {
    let (lo, hi) = b;
    let n = window_count(hi - lo, l, h);
    if n == 0 {
        return (Vec::new(), 1);
    }
    let mut s = (n * chans * h).div_ceil(budget.max(1)).max(1);
    while s > 1 && period > 1 && period.is_multiple_of(s) {
        s += 1;
    }
    ((0..n).step_by(s).map(|i| lo + i + l).collect(), s)
}

/// Fold `cols` over `[lo, hi)` in parallel channel shards, merging the shards into one model.
///
/// The shards are a true partition of the observation set and the monoid is commutative, so the
/// merged model is bit-identical in `n` to what a single-threaded fold of the union would produce.
/// Parallelism here is the algebra, not an approximation of it.
fn fold_parallel(
    base: &DirectFold,
    cols: &[Vec<f64>],
    g: Option<&[f64]>,
    lo: usize,
    hi: usize,
    stride: usize,
) -> DirectFold {
    // Every shard's table grows toward the *whole* keyspace regardless of how few rows it sees, so
    // shard count multiplies resident memory instead of dividing it. Four is the measured knee:
    // near-linear speedup, bounded footprint.
    let chunk = cols
        .len()
        .div_ceil(rayon::current_num_threads().clamp(1, 4))
        .max(1);
    let shards: Vec<DirectFold> = cols
        .par_chunks(chunk)
        .map(|part| {
            let mut m = base.empty_like();
            m.fold(part, g, lo, hi, stride);
            m
        })
        .collect();
    let mut m = base.empty_like();
    for s in shards {
        m.merge(s);
    }
    m
}

/// Score `model` over `os` at every channel, in scaled units.
fn score(
    model: &DirectRead<'_>,
    cols: &[Vec<f64>],
    g: Option<&[f64]>,
    os: &[usize],
    h: usize,
) -> Err2 {
    os.par_iter()
        .map(|&o| {
            let mut out = vec![0.0; h];
            let mut e = Err2::default();
            for c in cols {
                model.predict(c, g, o, &mut out);
                for (step, &p) in out.iter().enumerate() {
                    e.add(p, c[o + step]);
                }
            }
            e
        })
        .reduce(Err2::default, Err2::merge)
}

/// Score the Kneser-Ney head over `os` at every channel, in scaled units.
fn score_kn(m: &KnRead<'_>, cols: &[Vec<f64>], g: Option<&[f64]>, os: &[usize], h: usize) -> Err2 {
    os.par_iter()
        .map(|&o| {
            let mut out = vec![0.0; h];
            let mut e = Err2::default();
            for c in cols {
                m.predict(c, g, o, &mut out);
                for (step, &p) in out.iter().enumerate() {
                    e.add(p, c[o + step]);
                }
            }
            e
        })
        .reduce(Err2::default, Err2::merge)
}

/// Fold the Kneser-Ney head in parallel channel shards and merge — the counts are a monoid, so the
/// merged model is what a single-threaded fold of the union would have produced.
fn fold_kn(
    base: &KnFold,
    cols: &[Vec<f64>],
    g: Option<&[f64]>,
    lo: usize,
    hi: usize,
    stride: usize,
) -> KnFold {
    let chunk = cols
        .len()
        .div_ceil(rayon::current_num_threads().clamp(1, 4))
        .max(1);
    let shards: Vec<KnFold> = cols
        .par_chunks(chunk)
        .map(|part| {
            let mut m = base.empty_like();
            m.fold(part, g, lo, hi, stride);
            m
        })
        .collect();
    let mut m = base.empty_like();
    for sh in &shards {
        m.merge(sh);
    }
    m
}

/// The three naive controls, scored on identical windows.
fn baselines(cols: &[Vec<f64>], os: &[usize], l: usize, h: usize, period: usize) -> [Err2; 3] {
    os.par_iter()
        .map(|&o| {
            let mut e = [Err2::default(); 3];
            for c in cols {
                let last = c[o - 1];
                let mu = c[o - l..o].iter().sum::<f64>() / l as f64;
                for step in 0..h {
                    let t = c[o + step];
                    e[0].add(last, t);
                    e[1].add(mu, t);
                    // one full period back from the target, repeated if the horizon outruns it
                    let back = period.max(1) * (step / period.max(1) + 1);
                    e[2].add(c[(o + step).saturating_sub(back)], t);
                }
            }
            e
        })
        .reduce(
            || [Err2::default(); 3],
            |a, b| [a[0].merge(b[0]), a[1].merge(b[1]), a[2].merge(b[2])],
        )
}

/// Score a solved panel over `os` at every channel, in scaled units.
fn score_linear(m: &PanelRead, cols: &[Vec<f64>], gl: &[Vec<f64>], os: &[usize], h: usize) -> Err2 {
    os.par_iter()
        .map(|&o| {
            let mut out = vec![0.0; h];
            let mut e = Err2::default();
            for (ci, c) in cols.iter().enumerate() {
                m.predict(ci, c, gl, o, &mut out);
                for (step, &p) in out.iter().enumerate() {
                    e.add(p, c[o + step]);
                }
            }
            e
        })
        .reduce(Err2::default, Err2::merge)
}

/// Accumulate the normal equations in parallel row-shards and merge them — exact, because `XᵀX`
/// over a union is the sum of the parts'.
/// Accumulate a panel. A shared map shards over channels and merges (the monoid makes that exact);
/// a per-channel panel is already channel-parallel, so it folds in place.
#[allow(clippy::too_many_arguments)]
fn fold_linear(
    st: Structure,
    cols: &[Vec<f64>],
    gl: &[Vec<f64>],
    lo: usize,
    hi: usize,
    stride: usize,
    l: usize,
    h: usize,
    a: Anchor,
    p: usize,
    sc: bool,
    ng: usize,
) -> Panel {
    // PerChannel folds channel-parallel inside Panel::fold (each map is independent). Shared shards
    // over channels and merges — the monoid makes that exact. Both are handled by Panel directly.
    if st == Structure::PerChannel {
        let mut m = Panel::new(st, cols.len(), l, h, a, p, sc, ng);
        m.fold(cols, gl, lo, hi, stride);
        return m;
    }
    let chunk = cols
        .len()
        .div_ceil(rayon::current_num_threads().max(1))
        .max(1);
    let shards: Vec<Panel> = cols
        .par_chunks(chunk)
        .map(|part| {
            let mut m = Panel::new(st, part.len(), l, h, a, p, sc, ng);
            m.fold(part, gl, lo, hi, stride);
            m
        })
        .collect();
    let mut m = Panel::new(st, cols.len(), l, h, a, p, sc, ng);
    for s in &shards {
        m.merge(s);
    }
    m
}

/// A stride that keeps `n * chans` rows under `budget`, nudged off any factor shared with `period`.
fn stride_for(n: usize, chans: usize, period: usize, budget: usize) -> usize {
    let mut s = (n * chans).div_ceil(budget.max(1)).max(1);
    while s > 1 && period > 1 && period.is_multiple_of(s) {
        s += 1;
    }
    s
}

#[allow(clippy::absurd_extreme_comparisons, clippy::impossible_comparisons)] // KN_MAX is 0 today, so use_global is always false; kept as written, flagged for review
fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    let args: Vec<String> = std::env::args().skip(1).collect();
    let picked: Vec<&Spec> = if args.is_empty() {
        SUITE.iter().collect()
    } else {
        args.iter().filter_map(|a| Spec::find(a)).collect()
    };

    println!("# castfold on the standard multivariate LTSF suite");
    println!("# Protocol: THUML Time-Series-Library. Positional splits, StandardScaler fit on train rows only,");
    println!(
        "# MSE/MAE in SCALED units over the whole horizon and all channels (no inverse transform)."
    );
    println!("# Two heads, both closed form and both gradient-free:");
    println!("#   count  — direct multi-step count fold (modelfold::cast::direct), backoff over (h, phase, level codes)");
    println!("#   linear — DLinear's [L -> H] map solved as ridge normal equations (modelfold::cast::linear)");
    println!(
        "# anchor / period / depth / alpha / lambda are all selected on the VALIDATION split."
    );
    println!("# The test split is read once, with the configuration validation chose.");
    println!("# 'win' = scored forecast origins, 'st' = origin stride (1 = every window).\n");

    for spec in picked {
        let raw = match spec.load(&dir) {
            Ok(c) => c,
            Err(e) => {
                println!("## {} — SKIPPED ({e})\n", spec.name);
                continue;
            }
        };
        let (rows, chans) = (raw[0].len(), raw.len());
        let b = spec.borders(rows);
        let cols = Scaler::fit(&raw, b[0].1).apply(&raw);
        drop(raw);
        // cross-channel factors, computed once per dataset from the training-scaled matrix
        let glob = factors(&cols, *NGLOB.iter().max().unwrap());

        println!(
            "## {} — {rows} rows x {chans} channels, lookback {}",
            spec.name, spec.seq_len
        );
        println!("| H | model | config | win | st | MSE | MAE | params | MB |");
        println!("|---|---|---|---|---|---|---|---|---|");

        let mut avg: Vec<(f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)> = Vec::new();
        for &h in spec.horizons {
            let l = spec.seq_len;
            // Validation is a *ranking*, and every grid point re-scores it, so it is capped to a
            // small fixed set of origins spread across the split. All channels and the full horizon
            // are still scored at each — this only thins the origins, which is what makes selection
            // O(grid × small) instead of O(grid × split). The reported number is full test.
            let (mut val_os, _) = origins(b[1], l, h, chans, 1, VAL_CELLS);
            if val_os.len() > MAX_VAL_ORIGINS {
                let keep = val_os.len().div_ceil(MAX_VAL_ORIGINS);
                val_os = val_os.into_iter().step_by(keep).collect();
            }
            let (test_os, test_st) = origins(b[2], l, h, chans, 1, EVAL_CELLS);
            if val_os.is_empty() || test_os.is_empty() {
                continue;
            }
            let n_train = window_count(b[0].1 - b[0].0, l, h);

            let mut best_c: Option<(f64, Config, DirectFold)> = None;
            let mut best_l: Option<(f64, f64, Anchor, usize, bool, usize, Structure, PanelRead)> =
                None;
            let mut best_k: Option<(f64, KnConfig, KnFold)> = None;
            // The v1 model — one shared map, no cross-channel factors — tracked separately under the
            // SAME grid, so the row can attribute its own delta to structure rather than to any other
            // change made between runs.
            let mut best_v1: Option<(f64, PanelRead)> = None;

            for &period in spec.periods {
                // Scale is fixed to centre-only (the metric-matched normalization, Round 4) rather
                // than swept: RevIN won a validation row only rarely and never by more than noise,
                // and dropping the sweep halves the grid. Anchor still matters and is swept.
                for (anchor, scale) in [(Anchor::Seasonal, false), (Anchor::Mean, false)] {
                    // ---- count fold: pool the panel (channel-agnostic keys) then sweep reads.
                    // On a very wide panel, subsample channels — the count table is unbiased in the
                    // panel's own distribution, so fewer channels folded DENSELY beats all channels
                    // folded sparsely. The stride is then computed for the *folded* channel count.
                    let cch: Vec<Vec<f64>>;
                    let cfold_cols: &[Vec<f64>] = if chans > COUNT_MAX_CHANS {
                        cch = cols
                            .iter()
                            .step_by(chans / COUNT_MAX_CHANS)
                            .cloned()
                            .collect();
                        &cch
                    } else {
                        &cols
                    };
                    let cst = stride_for(n_train * h, cfold_cols.len(), period, FOLD_CELLS);
                    let _t0 = std::time::Instant::now();
                    let mut t_cfold = std::time::Duration::ZERO;
                    let mut t_cval = std::time::Duration::ZERO;
                    for use_g in [false] {
                        // Skip the count fold on very wide panels: its accumulate throughput there is
                        // too low to afford, and it loses to the pooled linear map on homogeneous
                        // wide panels anyway (Round 9). Those rows report linear + baselines only.
                        if chans > COUNT_PANEL_MAX {
                            continue;
                        }
                        // The count fold's global tier hurt on every dataset probed (+0.9% to +3.8%),
                        // so it is not swept at all — one fewer fold per config.
                        let _ = use_g;
                        let gr = if use_g {
                            glob.first().map(Vec::as_slice)
                        } else {
                            None
                        };
                        let mut cfg = Config {
                            anchor,
                            lookback: l,
                            horizon: h,
                            period,
                            depth: 4,
                            alpha: 8.0,
                            levels: 16,
                            scale,
                            global: use_g,
                        };
                        while cfg.depth > 1 && keyspace(&cfg) > KEY_BUDGET {
                            cfg.depth -= 1;
                        }
                        let max_depth = cfg.depth;
                        let t1 = std::time::Instant::now();
                        let m = fold_parallel(
                            &DirectFold::new(cfold_cols, b[0], cfg),
                            cfold_cols,
                            gr,
                            b[0].0,
                            b[0].1,
                            cst,
                        );
                        t_cfold += t1.elapsed();
                        let t1 = std::time::Instant::now();
                        let mut local: Option<(f64, Config)> = None;
                        for depth in [max_depth.saturating_sub(1).max(1), max_depth] {
                            for &alpha in &[16.0f64, 256.0] {
                                let v = score(&m.read(depth, alpha), &cols, gr, &val_os, h).mse();
                                if local.as_ref().is_none_or(|(bv, _)| v < *bv) {
                                    local = Some((
                                        v,
                                        Config {
                                            depth,
                                            alpha,
                                            ..cfg
                                        },
                                    ));
                                }
                            }
                        }
                        t_cval += t1.elapsed();
                        if let Some((v, c)) = local {
                            if best_c.as_ref().is_none_or(|(bv, ..)| v < *bv) {
                                best_c = Some((v, c, m));
                            }
                        }
                    }
                    let _t0 = std::time::Instant::now();

                    // ---- Kneser-Ney head: same anchor/period/scale, plus the cross-channel token.
                    //      No read-time sweep — KN's discounts come from the counts-of-counts, so
                    //      there is no alpha to select.
                    // The KN head is the weakest of the three on every dataset measured (it loses to
                    // both the count fold and the linear head), so it is run only on narrow panels —
                    // enough to characterize it — rather than paid for on 862-channel Traffic.
                    let kcfg = KnConfig {
                        anchor,
                        lookback: l,
                        horizon: h,
                        period,
                        vocab: 32,
                        levels: 16,
                        scale,
                        use_global: chans >= 2 && chans <= KN_MAX,
                    };
                    if chans <= KN_MAX {
                        let gref = if kcfg.use_global {
                            glob.first().map(Vec::as_slice)
                        } else {
                            None
                        };
                        let kbase = KnFold::new(&cols, gref, b[0], kcfg);
                        let km = fold_kn(&kbase, &cols, gref, b[0].0, b[0].1, cst);
                        let kv = score_kn(&km.reader(), &cols, gref, &val_os, h).mse();
                        if best_k.as_ref().is_none_or(|(bv, ..)| kv < *bv) {
                            best_k = Some((kv, kcfg, km));
                        }
                    }

                    // ---- linear fold: one accumulation per factor count, then the whole ridge
                    //      path swept at solve time. `nglob` is the cross-channel factor count.
                    let lst = stride_for(n_train, chans, period, LINEAR_ROWS);
                    let t0 = std::time::Instant::now();
                    let mut t_lfold = std::time::Duration::ZERO;
                    // Structure x factor count. `PerChannel` needs no factors (it already has the
                    // channel's identity), and factors need no split (they already carry the panel),
                    // so only the useful corners of the grid are folded.
                    for (st, ng) in [(Structure::Shared, 0usize), (Structure::PerChannel, 0)] {
                        if ng > 0 && !(2..=GLOB_MAX).contains(&chans) {
                            continue;
                        }
                        // Per-channel is gated to narrow panels: the probe (Round 9) shows it wins
                        // only on few-channel heterogeneous panels and loses on wide homogeneous
                        // ones, where it would also cost C solves. It also needs enough rows/channel.
                        if st == Structure::PerChannel && (chans > PERCH_MAX || n_train < 8 * l) {
                            continue;
                        }
                        let t1 = std::time::Instant::now();
                        let lf = fold_linear(
                            st, &cols, &glob, b[0].0, b[0].1, lst, l, h, anchor, period, scale, ng,
                        );
                        t_lfold += t1.elapsed();
                        for &lam in &[1.0f64, 1e2, 1e4] {
                            let r = lf.solve(lam);
                            let v = score_linear(&r, &cols, &glob, &val_os, h).mse();
                            if st == Structure::Shared
                                && ng == 0
                                && best_v1.as_ref().is_none_or(|(bv, _)| v < *bv)
                            {
                                best_v1 = Some((v, lf.solve(lam)));
                            }
                            if best_l.as_ref().is_none_or(|(bv, ..)| v < *bv) {
                                best_l = Some((v, lam, anchor, period, scale, ng, st, r));
                            }
                        }
                    }
                    let _ = t0;

                    eprintln!(
                        "    [{} H={h} p{period} {:?} sc{scale}] cfold {:.1}s cval {:.1}s lfold {:.1}s lval {:.1}s (cst {cst} lst {lst})",
                        spec.name, anchor, t_cfold.as_secs_f64(), t_cval.as_secs_f64(), t_lfold.as_secs_f64(), t0.elapsed().as_secs_f64()
                    );
                    // at period 1 the seasonal anchor is persistence, so the Mean/Seasonal pair is
                    // not distinct enough to be worth a second fold at each scale setting
                    if period == 1 && anchor == Anchor::Seasonal {
                        continue;
                    }
                }
            }

            let anc = |a: Anchor| {
                if a == Anchor::Seasonal {
                    "seas"
                } else {
                    "mean"
                }
            };
            let bl = baselines(&cols, &test_os, l, h, spec.periods[0]);
            let mut row = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

            if let Some((_, cfg, m)) = &best_c {
                let gr = if cfg.global {
                    glob.first().map(Vec::as_slice)
                } else {
                    None
                };
                let r = m.read(cfg.depth, cfg.alpha);
                let e = score(&r, &cols, gr, &test_os, h);
                println!(
                    "| {h} | **castfold count** | {} p{} d{} a{} {} | {} | {test_st} | **{:.4}** | **{:.4}** | {} | {:.1} |",
                    anc(cfg.anchor), cfg.period, cfg.depth, cfg.alpha, if cfg.scale { "revin" } else { "centre" }, test_os.len(), e.mse(), e.mae(), r.keys(), r.size_bytes() as f64 / 1e6
                );
                row.0 = e.mse();
                row.1 = e.mae();
            }
            if let Some((_, kcfg, km)) = &best_k {
                let gref = if kcfg.use_global {
                    glob.first().map(Vec::as_slice)
                } else {
                    None
                };
                let r = km.reader();
                let e = score_kn(&r, &cols, gref, &test_os, h);
                println!(
                    "| {h} | **castfold kn** | {} p{} {} g{} | {} | {test_st} | **{:.4}** | **{:.4}** | {} | {:.1} |",
                    anc(kcfg.anchor),
                    kcfg.period,
                    if kcfg.scale { "revin" } else { "centre" },
                    u8::from(kcfg.use_global),
                    test_os.len(),
                    e.mse(),
                    e.mae(),
                    km.signature().1,
                    r.size_bytes() as f64 / 1e6
                );
                row.10 = e.mse();
                row.11 = e.mae();
            }
            if let Some((_, lam, a, p, sc, ng, st, r)) = &best_l {
                let e = score_linear(r, &cols, &glob, &test_os, h);
                println!(
                    "| {h} | **castfold linear** | {} p{p} lam{lam} {} g{ng} {} | {} | {test_st} | **{:.4}** | **{:.4}** | {} | {:.2} |",
                    anc(*a),
                    if *sc { "revin" } else { "centre" },
                    if *st == Structure::PerChannel { "per-ch" } else { "shared" },
                    test_os.len(),
                    e.mse(),
                    e.mae(),
                    r.params(),
                    r.size_bytes() as f64 / 1e6
                );
                row.2 = e.mse();
                row.3 = e.mae();
                if let Some((_, v1)) = &best_v1 {
                    let e1 = score_linear(v1, &cols, &glob, &test_os, h);
                    println!(
                        "| {h} | linear (shared only, v1) | — | {} | {test_st} | {:.4} | {:.4} | {} | {:.2} |",
                        test_os.len(),
                        e1.mse(),
                        e1.mae(),
                        v1.params(),
                        v1.size_bytes() as f64 / 1e6
                    );
                }
            }
            for (name, be) in [
                ("last (persistence)", bl[0]),
                ("mean (lookback)", bl[1]),
                ("seasonal naive", bl[2]),
            ] {
                println!(
                    "| {h} | {name} | — | {} | {test_st} | {:.4} | {:.4} | 0 | 0.00 |",
                    test_os.len(),
                    be.mse(),
                    be.mae()
                );
            }
            row.4 = bl[0].mse();
            row.5 = bl[0].mae();
            row.6 = bl[1].mse();
            row.7 = bl[1].mae();
            row.8 = bl[2].mse();
            row.9 = bl[2].mae();
            avg.push(row);
            eprintln!("  {} H={h} done", spec.name);
        }

        if !avg.is_empty() {
            let n = avg.len() as f64;
            let m =
                |f: fn(&(f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)) -> f64| {
                    avg.iter().map(f).sum::<f64>() / n
                };
            println!(
                "| **avg** | **castfold count** | — | — | — | **{:.4}** | **{:.4}** | — | — |",
                m(|r| r.0),
                m(|r| r.1)
            );
            println!(
                "| **avg** | **castfold kn** | — | — | — | **{:.4}** | **{:.4}** | — | — |",
                m(|r| r.10),
                m(|r| r.11)
            );
            println!(
                "| **avg** | **castfold linear** | — | — | — | **{:.4}** | **{:.4}** | — | — |",
                m(|r| r.2),
                m(|r| r.3)
            );
            println!(
                "| **avg** | last (persistence) | — | — | — | {:.4} | {:.4} | — | — |",
                m(|r| r.4),
                m(|r| r.5)
            );
            println!(
                "| **avg** | mean (lookback) | — | — | — | {:.4} | {:.4} | — | — |",
                m(|r| r.6),
                m(|r| r.7)
            );
            println!(
                "| **avg** | seasonal naive | — | — | — | {:.4} | {:.4} | — | — |",
                m(|r| r.8),
                m(|r| r.9)
            );
        }
        println!();
    }
}
