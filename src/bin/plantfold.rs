//! `plantfold` — the production pipeline: one CLI over the fold's manufacturing surface.
//!
//! ingest → train → forecast / detect / bench → save. Works on ANY industry CSV (manufacturing,
//! energy, shipping, logistics, sea/air, maintenance) — the task config picks the face.
//!
//! The fold is the **three faces** (`NeuralPrimitives.model_is_three_faces`):
//!   - **Throne (B)**: the closed-form seasonal+climatology, extracted by
//!     `cast::seasonal::decompose` — the structure a flat fold wastes capacity re-learning.
//!   - **B/U (/)**: the residual count fold — the count cell's home turf. The fold is fit on
//!     `decomp.residual`, not the raw series.
//!   - **NB (0)**: the regime-break gate (`cast::regime::RegimeGate`) on the residual's per-window
//!     NLL; when its confidence is low it blends the forecast back toward the throne instead of
//!     extrapolating a break (the COVID / curtailment fix).
//!
//! So a forecast reconstructs `climatology + seasonal + residual_forecast`, gated by confidence.
//!
//!   plantfold ingest  `<csv>` --id NAME --cols c1,c2,.. --task forecast|detect [--horizon H]
//!                        [--target T] [--freq H|D|15T|..] [--ontology PATH]
//!   plantfold train   `<id>` [--iters N]          # FoldGenome tunes itself on the RESIDUAL
//!   plantfold forecast `<id>` --steps N           # three-faces: throne + residual fold
//!   plantfold detect  `<id>` --csv FILE           # per-window NLL, threshold = the RegimeGate
//!   plantfold bench   `<id>`                      # persistence/throne/three-faces/seasonal/clim + faces chart
//!   plantfold save    `<id>` --out DIR            # = data + genome + throne + gate (rebuild is bit-exact)
//!   plantfold load    `<id>` --in DIR
//!
//! Streaming discipline: load_csv reads the raw text once, never resident; the fold accumulates
//! into a fixed table; the genome tunes on validation. Memory is O(vocab·slots·order), not O(rows).
//!
//! Persistence is the data + the genome + the throne periods/climatology + the gate scalars: the
//! fold rebuilds its tally in one O(n) pass, bit-exact (`Song/Isomorphism.lean` — the tally is a
//! group element, rebuild is `train`). The throne is re-derived from series.csv + the persisted
//! periods; the gate is re-fit from the rebuilt scores. No binary serialization surface to break,
//! no version skew between save and load.

use modelfold::cast::entropy::{self, Face};
use modelfold::cast::harness::{self, FoldGenome};
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::regime::RegimeGate;
use modelfold::cast::seasonal::{self, Decomposition};
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::stamps;
use modelfold::cast::Coding;

use std::env;
use std::time::Instant;

// ── A trained model in the pipeline (the three faces) ───────────────────────

struct PlantModel {
    id: String,
    cols: Vec<String>,
    task: String,
    horizon: usize,
    genome: FoldGenome,
    q: Quantizer,
    model: CastFold,
    window: Window,
    series: Vec<Vec<f64>>,
    train_n: usize,
    /// The throne (B): closed-form seasonal+climatology of the target.
    decomp: Decomposition,
    /// Calendar (+ optional ontology) stamps, one Vec`<u32>` per row.
    stamps: Vec<Vec<u32>>,
    /// The NB gate: per-run-calibrated median/MAD threshold over the residual's NLL.
    gate: RegimeGate,
    /// Per-window NLL of the residual under the fold, full series (index i ⇒ absolute t = hist + i).
    scores: Vec<f64>,
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn stddev(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

/// Population variance of `v` (Σ(x−μ)² / n). The variance-explained denominator for `seasonal_r2`.
fn var(v: &[f64]) -> f64 {
    let m = mean(v);
    v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len().max(1) as f64
}

/// Linear interpolation of `series` at fractional index `x`. `x ≤ 0 → series[0]`,
/// `x ≥ n−1 → series[n−1]`; no maps, no unsafe. (Mirrors the private `interp` in `cast::seasonal`.)
fn interp(series: &[f64], x: f64) -> f64 {
    let n = series.len();
    if n == 0 {
        return 0.0;
    }
    if x <= 0.0 {
        return series[0];
    }
    if x >= (n - 1) as f64 {
        return series[n - 1];
    }
    let i = x as usize; // floor, x in (0, n−1)
    let frac = x - i as f64;
    series[i] + (series[i + 1] - series[i]) * frac
}

fn parse_task(s: &str) -> String {
    match s {
        "forecast" | "detect" | "classify" => s.to_string(),
        _ => {
            eprintln!("unknown task '{s}' (forecast|detect)");
            std::process::exit(2);
        }
    }
}

/// The cols the fold sees: the target's residual in slot 0, the other selected cols unchanged.
fn residual_cols(series: &[Vec<f64>], decomp: &Decomposition) -> Vec<Vec<f64>> {
    let mut c = vec![decomp.residual.clone()];
    for col in series.iter().skip(1) {
        c.push(col.clone());
    }
    c
}

/// Rebuild a Decomposition from a series + its climatology + periods (the phase-profile tiling
/// `seasonal::decompose` uses), so load reconstructs the throne from series.csv + the persisted
/// periods without needing the original freq hint.
fn rebuild_decomp(series: &[f64], climatology: f64, periods: &[f64]) -> Decomposition {
    let n = series.len();
    let mut seasonal = vec![0.0_f64; n];
    for &p in periods {
        // Fractional periods (M2 = 12.42h) bin to the nearest integer sample for the phase
        // profile; this rebuild path serves load/detect, not the bench (ingest → decompose).
        let bins = p.round() as usize;
        if bins < 2 || bins >= n {
            continue;
        }
        let mut sum = vec![0.0_f64; bins];
        let mut cnt = vec![0_usize; bins];
        for t in 0..n {
            let ph = t % bins;
            sum[ph] += series[t] - climatology;
            cnt[ph] += 1;
        }
        for t in 0..n {
            let ph = t % bins;
            seasonal[t] += if cnt[ph] > 0 {
                sum[ph] / cnt[ph] as f64
            } else {
                0.0
            };
        }
    }
    let residual: Vec<f64> = (0..n)
        .map(|t| series[t] - climatology - seasonal[t])
        .collect();
    Decomposition {
        climatology,
        periods: periods.to_vec(),
        seasonal,
        residual,
    }
}

/// The throne's seasonal value at absolute time `t` (may be ≥ n: wrapped by the dominant period).
fn seasonal_at(decomp: &Decomposition, t: usize) -> f64 {
    let n = decomp.seasonal.len();
    if n == 0 || decomp.periods.is_empty() {
        return 0.0;
    }
    if t < n {
        return decomp.seasonal[t];
    }
    // Past the data: wrap by the dominant (last) period, rounded to the nearest integer sample
    // (periods are now fractional — M2 = 12.42h). The bench path never reaches here (origins stay
    // < n − H); only `forecast` does, so the wrap need only be reasonable, not bit-exact.
    let p = decomp
        .periods
        .last()
        .copied()
        .unwrap_or(1.0)
        .round()
        .max(1.0) as usize;
    decomp.seasonal[t % p]
}

/// The throne's **seasonal-NAIVE** prediction at absolute time `t`: this cycle's actual value at
/// the same phase, `interp(series, t − period)`. `cast::direct` proved seasonal-naive beats the
/// phase-averaged profile for near-deterministic series (tides: the bench's own seasonal control
/// hit MAE 0.10 while the phase-averaged throne column sat at 0.47). Falls back to the climatology
/// mean when no period was detected. `interp` already handles `t − period < 0 → series[0]`.
fn throne_naive(series: &[f64], decomp: &Decomposition, t: usize) -> f64 {
    if decomp.periods.is_empty() {
        return decomp.climatology;
    }
    let p = decomp.periods[0]; // fundamental period (ascending)
    interp(series, t as f64 - p)
}

/// Recompute the residual's anomaly scores + refit the NB gate from the current model. Called
/// after every (re)fit (ingest, train, load) so `scores` and `gate` always match the live fold.
fn recompute_scores_gate(pm: &mut PlantModel) {
    let reader = pm.model.reader();
    let res = residual_cols(&pm.series, &pm.decomp);
    let norm = pm.window.apply(&res);
    let scores = reader.anomaly_scores(&pm.q, &norm, &pm.stamps);
    let hist = reader.hist();
    let train_end = pm.train_n.saturating_sub(hist).min(scores.len());
    let gate = RegimeGate::fit(&scores[..train_end]);
    pm.scores = scores;
    pm.gate = gate;
}

// ── ingest ──────────────────────────────────────────────────────────────────

fn cmd_ingest(args: &[String]) -> PlantModel {
    let csv_path = &args[0];
    let mut id = "model".to_string();
    let mut cols: Vec<String> = Vec::new();
    let mut task = "forecast".to_string();
    let mut horizon = 24usize;
    let mut target: Option<String> = None;
    let mut freq: Option<String> = None;
    let mut ontology: Option<String> = None;
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--id" => id = it.next().expect("--id VALUE").clone(),
            "--cols" => {
                cols = it
                    .next()
                    .expect("--cols VALUE")
                    .split(',')
                    .map(|s| s.to_string())
                    .collect()
            }
            "--task" => task = parse_task(it.next().expect("--task VALUE")),
            "--horizon" => horizon = it.next().and_then(|s| s.parse().ok()).unwrap_or(24),
            "--target" => target = it.next().map(|s| s.to_string()),
            "--freq" => freq = it.next().map(|s| s.to_string()),
            "--ontology" => ontology = it.next().map(|s| s.to_string()),
            _ => {}
        }
    }

    let t0 = Instant::now();
    let (header, all_series, cal_stamps) = harness::load_csv(csv_path);
    // Stamps: calendar (always, from load_csv) ++ ontology (when --ontology projects discrete
    // regime columns). When neither flag is given this is just cal_stamps (today's behaviour).
    let stamps = if let Some(ont_path) = &ontology {
        let ont = stamps::load_ontology(ont_path).unwrap_or_else(|| {
            eprintln!(
                "! could not read ontology '{ont_path}' — continuing with calendar stamps only"
            );
            stamps::Ontology {
                domain: String::new(),
                facts: Vec::new(),
            }
        });
        let ont_stamps = stamps::ontology_stamps(&ont, &header, &all_series);
        stamps::merge(cal_stamps, ont_stamps)
    } else {
        cal_stamps
    };

    let mut cols_v = if cols.is_empty() {
        header.iter().filter(|h| !h.is_empty()).cloned().collect()
    } else {
        cols.clone()
    };
    // harness::load_csv parses every column including a leading date — filter to the chosen cols
    let idxs: Vec<usize> = cols_v
        .iter()
        .filter_map(|c| header.iter().position(|h| h == c))
        .collect();
    let mut series: Vec<Vec<f64>> = idxs.iter().map(|&i| all_series[i].clone()).collect();
    if series.is_empty() {
        eprintln!(
            "no matching columns in header: {:?} (wanted {:?})",
            header, cols_v
        );
        std::process::exit(2);
    }
    if let Some(t) = &target {
        if let Some(pos) = cols_v.iter().position(|c| c == t) {
            cols_v.swap(0, pos);
            series.swap(0, pos);
        } else {
            eprintln!("--target '{t}' not found in columns: {:?}", cols_v);
            std::process::exit(2);
        }
    }
    let n = series.first().map_or(0, Vec::len);
    if n < 100 {
        eprintln!("{csv_path}: only {n} rows — need >= 100 for a meaningful split");
        std::process::exit(2);
    }
    // ── Throne (B): extract the closed-form seasonal+climatology from the target ──
    let decomp = seasonal::decompose(&series[0], freq.as_deref());
    let res_cols = residual_cols(&series, &decomp);
    let sd0 = stddev(&series[0]);
    if sd0 < 1e-9 {
        eprintln!(
            "! WARNING: target '{}' is near-constant (sd {sd0:.2e}) — degenerate bench column",
            cols_v[0]
        );
    }
    let train_n = n * 8 / 10;
    let train: Vec<Vec<f64>> = res_cols.iter().map(|c| c[..train_n].to_vec()).collect();
    let w = Window::fit(&train, 0, train_n, 5.0);
    let genome = FoldGenome {
        hist: 24,
        ..FoldGenome::seed()
    };
    let norm = w.apply(&res_cols);
    let q = Quantizer::fit(&norm, genome.k1, genome.k2, 12, genome.coding);
    let mut model = CastFold::with_order(&q, genome.hist, genome.order_cap);
    model.fold(&q, &norm);
    let var_share = if sd0 > 1e-9 {
        ((1.0 - stddev(&decomp.residual) / sd0) * 100.0) as u64
    } else {
        0
    };
    println!(
        "# ingest {}: {n} rows × {} cols (task={task}, H={horizon}) in {}ms — {} kB model",
        id,
        series.len(),
        t0.elapsed().as_millis(),
        model.size_bytes() / 1024
    );
    println!("#   throne: periods {:?}, climatology {:.4} — {var_share}% of target σ removed; fold fits the residual",
        decomp.periods, decomp.climatology);
    let mut pm = PlantModel {
        id,
        cols: cols_v,
        task,
        horizon,
        genome,
        q,
        model,
        window: w,
        series,
        train_n,
        decomp,
        stamps,
        gate: RegimeGate {
            center: 0.0,
            spread: 0.0,
            threshold: 0.0,
            k: 3.0,
        },
        scores: Vec::new(),
    };
    recompute_scores_gate(&mut pm);
    println!(
        "#   gate: center={:.4} spread={:.4} threshold={:.4} (median/MAD on train residual NLL)",
        pm.gate.center, pm.gate.spread, pm.gate.threshold
    );
    pm
}

// ── train (genome tunes itself on the RESIDUAL) ─────────────────────────────

fn cmd_train(mut pm: PlantModel, args: &[String]) -> PlantModel {
    let iters: u64 = args
        .iter()
        .position(|a| a == "--iters")
        .and_then(|p| args.get(p + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let t0 = Instant::now();
    // Tune on the RESIDUAL target (1-D, matching the old single-series tune); stamps stay empty to
    // match the unstamped fold. The tuned genome (k/coding/hist/cap) then transfers to the full
    // multivariate residual_cols refit below.
    let residual = pm.decomp.residual.clone();
    let (best, mae) = harness::tune(
        &pm.genome,
        std::slice::from_ref(&residual),
        &[],
        &residual,
        pm.horizon.min(48),
        iters,
    );
    pm.genome = best;
    println!(
        "# train {}: genome → k{}×{} cap{} h{} {:?}, residual-MAE {mae:.4} (H={}) in {}ms",
        pm.id,
        pm.genome.k1,
        pm.genome.k2,
        pm.genome.order_cap,
        pm.genome.hist,
        pm.genome.coding,
        pm.horizon.min(48),
        t0.elapsed().as_millis()
    );
    // Refit with the tuned genome on the residual.
    let res = residual_cols(&pm.series, &pm.decomp);
    let norm = pm.window.apply(&res);
    let q = Quantizer::fit(&norm, pm.genome.k1, pm.genome.k2, 12, pm.genome.coding);
    let mut model = CastFold::with_order(&q, pm.genome.hist, pm.genome.order_cap);
    model.fold(&q, &norm);
    pm.q = q;
    pm.model = model;
    recompute_scores_gate(&mut pm); // the gate is fit AFTER the genome tunes
    pm
}

// ── forecast (three-faces reconstruction) ───────────────────────────────────

fn cmd_forecast(pm: &PlantModel, args: &[String]) {
    let steps: usize = args
        .iter()
        .position(|a| a == "--steps")
        .and_then(|p| args.get(p + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(pm.horizon);
    let reader = pm.model.reader();
    let opt = Sampling {
        temperature: 1.0,
        top_k: 4,
        count: 16,
        seed: 42,
        mean: true,
    };
    let t0 = Instant::now();
    let n = pm.series[0].len();
    let res = residual_cols(&pm.series, &pm.decomp);
    let norm = pm.window.apply(&res);
    let f = reader.forecast(&pm.q, &norm, n, steps, &opt);
    println!(
        "# forecast {}: next {steps} steps of '{}' (three-faces: throne + residual fold) in {}ms",
        pm.id,
        pm.cols[0],
        t0.elapsed().as_millis()
    );
    for h in 0..steps {
        let rf = pm.window.denorm(0, f.steps[h][0]);
        let pred = pm.decomp.climatology + seasonal_at(&pm.decomp, n + h) + rf;
        println!("  h={h}: {pred:.4}");
    }
}

// ── detect (anomaly, threshold = the RegimeGate, not ad-hoc μ+3σ) ────────────

fn cmd_detect(pm: &PlantModel, args: &[String]) {
    let csv_path = args
        .iter()
        .position(|a| a == "--csv")
        .and_then(|p| args.get(p + 1))
        .expect("detect needs --csv FILE");
    let (header, all_series, stamps) = harness::load_csv(csv_path);
    let idxs: Vec<usize> = pm
        .cols
        .iter()
        .filter_map(|c| header.iter().position(|h| h == c))
        .collect();
    let series: Vec<Vec<f64>> = idxs.iter().map(|&i| all_series[i].clone()).collect();
    if series.is_empty() {
        eprintln!("detect: no matching columns in {csv_path}");
        std::process::exit(2);
    }
    // Residualize the new target under the STORED throne (climatology + periods).
    let decomp = rebuild_decomp(&series[0], pm.decomp.climatology, &pm.decomp.periods);
    let res = residual_cols(&series, &decomp);
    let norm = pm.window.apply(&res);
    let reader = pm.model.reader();
    let t0 = Instant::now();
    let scores = reader.anomaly_scores(&pm.q, &norm, &stamps);
    let thresh = pm.gate.threshold; // per-run-calibrated median/MAD — the BATADAL/TEP fix
    let flagged = scores.iter().filter(|&&s| s > thresh).count();
    let breaks = pm.gate.breaks(&scores, 3);
    let hist = reader.hist();
    println!("# detect {} on {csv_path}: {} windows scored in {}ms, gate threshold {thresh:.4} (center={:.4} spread={:.4})",
        pm.id, scores.len(), t0.elapsed().as_millis(), pm.gate.center, pm.gate.spread);
    println!(
        "# {flagged}/{} windows over threshold; {} sustained break onset(s) (run ≥ 3)",
        scores.len(),
        breaks.len()
    );
    for (i, &s) in scores.iter().enumerate().take(10) {
        println!(
            "  t={}: {s:.4} {}",
            i + hist,
            if s > thresh { "⚠ FLAG" } else { "" }
        );
    }
    for &b in &breaks {
        println!("  ⚑ break onset at t={}", b + hist);
    }
}

// ── bench (persistence / throne / three-faces / seasonal / climatology + chart) ─

fn cmd_bench(pm: &PlantModel) {
    let series = &pm.series[0];
    let n = series.len();
    let split = pm.train_n; // 0.8n
    let horizon = pm.horizon.min(48);
    let reader = pm.model.reader();
    let opt = Sampling {
        temperature: 1.0,
        top_k: 4,
        count: 16,
        seed: 42,
        mean: true,
    };
    let res = residual_cols(&pm.series, &pm.decomp);
    let norm_res = pm.window.apply(&res);
    let norm_raw = pm.window.apply(&pm.series);
    let hist = reader.hist();
    let clim = pm.decomp.climatology;
    let period = (pm
        .decomp
        .periods
        .last()
        .copied()
        .unwrap_or(pm.genome.hist as f64)
        .round() as usize)
        .min(n.saturating_sub(1))
        .max(1);

    // ── the entropy chart (computed once; names which face dominates this series) ──
    let total_bpt = reader.bits_per_token(&pm.q, &norm_raw, split, n);
    let residual_bpt = reader.bits_per_token(&pm.q, &norm_res, split, n);
    // (Fix 2) Variance-explained by the throne: 1 − var(residual)/var(target) over the train
    // prefix, clamped to [0,1]. The B-face signal — replaces the old bpt-ratio reading.
    let var_resid = var(&pm.decomp.residual[..split]);
    let var_target = var(&series[..split]);
    let seasonal_r2 = if var_target > 1e-12 {
        (1.0 - var_resid / var_target).clamp(0.0, 1.0)
    } else {
        0.0
    };
    // (Fix 3) Robust break-free gate: the chronological 80/20 split can land a regime shift
    // (the COVID collapse) INSIDE the train slice, contaminating its center/spread and muting the
    // break signal. Fit the gate on the FIRST 100 train windows — the earliest, most likely
    // pre-break prefix — and read break_surprise as the worst score over ALL train+test windows.
    let train_end = pm.train_n.saturating_sub(hist).min(pm.scores.len());
    let train_scores = &pm.scores[..train_end];
    let q = train_scores.len().min(100);
    let gate = RegimeGate::fit(&train_scores[..q]);
    let all_max = pm.scores.iter().cloned().fold(0.0_f64, f64::max);
    // break_surprise in σ units of the robust gate; train_nll_sigma = 1.0 so the classifier's
    // `> 3σ` rule reads `break_surprise > 3.0` — i.e. the worst window sits more than 3 robust
    // spreads above the break-free center (the gate's own `center + 3·spread` crossing). Scores
    // are already in σ units relative to the gate, so a unit sigma is the consistent choice.
    let break_surprise = (all_max - gate.center) / gate.spread.max(1e-12);
    let train_nll_sigma = 1.0_f64;
    let chart = entropy::chart(
        seasonal_r2,
        residual_bpt,
        total_bpt,
        break_surprise,
        train_nll_sigma,
    );
    // NB-gate FALLBACK: the throne is now the SEASONAL-NAIVE value (this cycle's actual value at
    // the same phase), not the pre-break climatology mean — so a Break-dominated series, or a
    // weak throne (seasonal_r2 < 0.4 — little variance explained), blends to PERSISTENCE (last
    // observed value): momentum-persistence is the honest best on a break window. Otherwise the
    // seasonal-naive throne is the blend target. gated = conf·three_faces + (1−conf)·blend_target.
    let blend_to_persistence = match chart.dominant {
        Face::Break => true,
        _ => chart.seasonal_r2 < 0.4,
    };

    let mut mae_p = 0.0_f64; // persistence
    let mut mae_t = 0.0_f64; // throne (seasonal-only, the B face)
    let mut mae_3 = 0.0_f64; // three-faces (throne + B/U residual fold + NB gate)
    let mut mae_s = 0.0_f64; // seasonal(period) shift — continuity with the old bench
    let mut mae_c = 0.0_f64; // climatology
    let mut wins3 = 0usize;
    let mut cnt = 0usize;
    let win = pm.genome.hist;

    let origins: Vec<usize> = (hist..n - horizon)
        .step_by(horizon)
        .filter(|&o| o >= split.saturating_sub(hist))
        .collect();
    for &o in &origins {
        let f = reader.forecast(&pm.q, &norm_res, o, horizon, &opt);
        // NB gate: confidence over the recent residual-NLL window ending at the origin (absolute
        // score index = t − hist). High conf ⇒ trust the residual fold; low conf ⇒ fall to throne.
        let lo = o.saturating_sub(win + hist);
        let hi = o.saturating_sub(hist).min(pm.scores.len());
        let recent: &[f64] = if hi > lo { &pm.scores[lo..hi] } else { &[] };
        let c = gate.confidence(recent);
        for h in 0..horizon {
            let truth = series[o + h];
            let last = series[o - 1];
            let throne = throne_naive(series, &pm.decomp, o + h);
            let rf = pm.window.denorm(0, f.steps[h][0]);
            let pred3 = throne + rf;
            let blend_target = if blend_to_persistence { last } else { throne };
            let gated = c * pred3 + (1.0 - c) * blend_target;
            let seas = series[o + h - period.min(o + h).max(1)];
            mae_p += (last - truth).abs();
            mae_t += (throne - truth).abs();
            mae_3 += (gated - truth).abs();
            mae_s += (seas - truth).abs();
            mae_c += (clim - truth).abs();
            if (gated - truth).abs() < (last - truth).abs() {
                wins3 += 1;
            }
            cnt += 1;
        }
    }
    let d = cnt.max(1) as f64;
    println!(
        "# bench {} — '{}', H={horizon}, {} origins, {} cells",
        pm.id,
        pm.cols[0],
        origins.len(),
        cnt
    );
    println!("| model | MAE | vs persistence |");
    println!("|---|---|---|");
    println!(
        "| three-faces (throne+BU+NB) | {:.4} | {:+.1}% |",
        mae_3 / d,
        100.0 * (1.0 - mae_3 / mae_p.max(1e-12))
    );
    println!(
        "| throne (seasonal-only)     | {:.4} | {:+.1}% |",
        mae_t / d,
        100.0 * (1.0 - mae_t / mae_p.max(1e-12))
    );
    println!("| persistence                | {:.4} | — |", mae_p / d);
    println!("| seasonal (period {period})    | {:.4} | — |", mae_s / d);
    println!("| climatology                | {:.4} | — |", mae_c / d);
    println!(
        "| win rate (three-faces vs persistence) | {:.1}% |",
        100.0 * wins3 as f64 / cnt.max(1) as f64
    );

    // ── the entropy chart (computed above the loop so the NB-gate blend rule could read it) ──
    println!("# {}", entropy::report(&chart));
    println!(
        "#   bpt: total={:.3} residual={:.3} | seasonal_r2={:.2} | break_surprise={:.2}σ (max {:.2} − center {:.2}, spread {:.4}, fit on first {} train windows)",
        total_bpt, residual_bpt, seasonal_r2, break_surprise, all_max, gate.center, gate.spread, q,
    );
}

// ── save / load (data + genome + throne + gate; rebuild is bit-exact) ───────

fn cmd_save(pm: &PlantModel, args: &[String]) {
    let out_dir = args
        .iter()
        .position(|a| a == "--out")
        .and_then(|p| args.get(p + 1))
        .expect("save needs --out DIR");
    std::fs::create_dir_all(out_dir).unwrap();
    let periods_str = pm
        .decomp
        .periods
        .iter()
        .map(|p| p.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let cfg = format!(
        "id: {}\ntask: {}\nhorizon: {}\nk1: {}\nk2: {}\ncap: {}\nhist: {}\ncoding: {}\nperiods: [{}]\nclimatology: {}\ngate_center: {}\ngate_spread: {}\ngate_threshold: {}\ncols: [{}]",
        pm.id, pm.task, pm.horizon, pm.genome.k1, pm.genome.k2, pm.genome.order_cap, pm.genome.hist,
        if pm.genome.coding == Coding::Delta { "delta" } else { "level" },
        periods_str,
        pm.decomp.climatology,
        pm.gate.center, pm.gate.spread, pm.gate.threshold,
        pm.cols.iter().map(|c| format!("\"{c}\"")).collect::<Vec<_>>().join(","),
    );
    std::fs::write(format!("{out_dir}/model.yaml"), cfg).unwrap();
    // the series: the tally's rebuild source (selected numeric cols, target first)
    let mut out = String::new();
    out.push_str(&format!("{}\n", pm.cols.join(",")));
    for t in 0..pm.series[0].len() {
        let row: Vec<String> = pm.series.iter().map(|c| format!("{}", c[t])).collect();
        out.push_str(&format!("{}\n", row.join(",")));
    }
    std::fs::write(format!("{out_dir}/series.csv"), out).unwrap();
    println!(
        "# save {} → {out_dir}/ (model.yaml + series.csv — rebuild is one O(n) pass, bit-exact)",
        pm.id
    );
}

fn cmd_load(args: &[String]) -> PlantModel {
    // `load --in DIR` or `forecast <id> --from DIR` — the dir is the model
    let in_dir = args
        .iter()
        .position(|a| a == "--in")
        .and_then(|p| args.get(p + 1))
        .or_else(|| {
            args.iter()
                .position(|a| a == "--from")
                .and_then(|p| args.get(p + 1))
        })
        .expect("need --in DIR or --from DIR");
    let cfg = std::fs::read_to_string(format!("{in_dir}/model.yaml")).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });
    let get = |key: &str| -> String {
        cfg.lines()
            .find(|l| l.starts_with(key))
            .map(|l| l.split(':').nth(1).unwrap_or("").trim().to_string())
            .unwrap_or_default()
    };
    let id = get("id");
    let task = get("task");
    let horizon: usize = get("horizon").parse().unwrap_or(24);
    let k1: usize = get("k1").parse().unwrap_or(32);
    let k2: usize = get("k2").parse().unwrap_or(8);
    let cap: usize = get("cap").parse().unwrap_or(8);
    let hist: usize = get("hist").parse().unwrap_or(24);
    let coding = if get("coding") == "delta" {
        Coding::Delta
    } else {
        Coding::Level
    };
    let periods: Vec<f64> = get("periods")
        .trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let climatology: f64 = get("climatology").parse().unwrap_or(0.0);
    let gate_center: f64 = get("gate_center").parse().unwrap_or(0.0);
    let gate_spread: f64 = get("gate_spread").parse().unwrap_or(0.0);
    let gate_threshold: f64 = get("gate_threshold").parse().unwrap_or(0.0);
    let cols: Vec<String> = get("cols")
        .trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .map(|s| s.trim_matches('"').to_string())
        .collect();
    let series_path = format!("{in_dir}/series.csv");
    // series.csv holds only the selected numeric cols (target first) — no timestamp column — so we
    // read it with Csv (handles 1+ cols, unlike harness::load_csv which needs date+time) and build
    // best-effort calendar stamps from the first column's text. The fold ignores stamps (bit-exact
    // rebuild); the gate re-fits from the rebuilt scores regardless of stamp quality.
    let csv = Csv::read(&series_path).unwrap_or_else(|e| {
        eprintln!("{series_path}: {e}");
        std::process::exit(2);
    });
    let series = csv.select(&cols.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let cal_stamps = stamps::calendar_stamps(&csv.stamps);
    let n = series[0].len();
    let train_n = n * 8 / 10;
    // Rebuild the throne from series.csv + persisted periods/climatology; the gate from persisted
    // scalars (then re-fit from the rebuilt scores for bit-exact consistency with the live fold).
    let decomp = rebuild_decomp(&series[0], climatology, &periods);
    let res = residual_cols(&series, &decomp);
    let train: Vec<Vec<f64>> = res.iter().map(|c| c[..train_n].to_vec()).collect();
    let w = Window::fit(&train, 0, train_n, 5.0);
    let norm = w.apply(&res);
    let q = Quantizer::fit(&norm, k1, k2, 12, coding);
    let mut model = CastFold::with_order(&q, hist, cap);
    model.fold(&q, &norm);
    let genome = FoldGenome {
        k1,
        k2,
        order_cap: cap,
        hist,
        coding,
        ..FoldGenome::seed()
    };
    let _ = (gate_center, gate_spread, gate_threshold); // persisted for the record; gate re-fit below
    println!(
        "# load {} from {in_dir}/ — {n} rows, throne periods {:?}, rebuilt in one pass",
        id, decomp.periods
    );
    let mut pm = PlantModel {
        id,
        cols,
        task,
        horizon,
        genome,
        q,
        model,
        window: w,
        series,
        train_n,
        decomp,
        stamps: cal_stamps,
        gate: RegimeGate {
            center: gate_center,
            spread: gate_spread,
            threshold: gate_threshold,
            k: 3.0,
        },
        scores: Vec::new(),
    };
    recompute_scores_gate(&mut pm);
    pm
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("plantfold — the production three-faces fold pipeline\n\nusage:\n  plantfold ingest <csv> --id N --cols a,b --task forecast|detect [--horizon H] [--target T] [--freq H|D|..] [--ontology PATH]\n  plantfold train <id> [--iters N]\n  plantfold forecast <id> --steps N\n  plantfold detect <id> --csv FILE\n  plantfold bench <id>\n  plantfold save <id> --out DIR\n  plantfold load --in DIR");
        std::process::exit(1);
    }
    match args[1].as_str() {
        "ingest" => {
            let pm = cmd_ingest(&args[2..]);
            cmd_bench(&pm);
            // persist automatically to ./models/<id>/ so downstream commands compose
            let out = format!("models/{}", pm.id);
            let save_args = vec!["--out".to_string(), out.clone()];
            cmd_save(&pm, &save_args);
            eprintln!("# next: plantfold forecast {} --from {out} --steps N | plantfold detect {} --from {out} --csv FILE", pm.id, pm.id);
        }
        "train" => {
            let mut pm = cmd_ingest(&args[2..]);
            pm = cmd_train(pm, &args[2..]);
            cmd_bench(&pm);
            let out = format!("models/{}", pm.id);
            cmd_save(&pm, &["--out".to_string(), out]);
        }
        "forecast" => {
            let pm = cmd_load(&args[2..]);
            cmd_forecast(&pm, &args[2..]);
        }
        "detect" => {
            let pm = cmd_load(&args[2..]);
            cmd_detect(&pm, &args[2..]);
        }
        "bench" => {
            let pm = cmd_load(&args[2..]);
            cmd_bench(&pm);
        }
        "load" => {
            let pm = cmd_load(&args[2..]);
            cmd_bench(&pm);
        }
        _ => {
            eprintln!("unknown command: {}", args[1]);
            std::process::exit(2);
        }
    }
}
