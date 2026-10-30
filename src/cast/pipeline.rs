//! `cast::pipeline` — the **three-faces runner** (`Axiom XVII`, the consolidation of
//! `bin/plantfold.rs`'s four subcommands into a single library call).
//!
//! One function (`run_three_faces`) that does what `plantfold` does, but as a library call the
//! niche Python drivers and the thinned Rust examples delegate to:
//!
//! 1. [`harness::load_csv`] → (header, cols, parsed calendar stamps).
//! 2. Resolve the target column by name → idx → 0.
//! 3. Build stamps per `opts.stampext` (Calendar / Ontology / Both / None) via
//!    [`stamps::calendar_stamps`] + [`stamps::load_ontology`] + [`stamps::ontology_stamps`] +
//!    [`stamps::merge`].
//! 4. [`seasonal::decompose`] the target → climatology + periods + seasonal + residual (the throne).
//! 5. Window → Quantizer → [`CastFold`] on the **residual** columns (the B/U fold); tune the genome
//!    when `opts.iters > 0`.
//! 6. NB gate via [`regime::RegimeGate`] on the residual's per-window anomaly scores (the flaw).
//! 7. Bench every cell over origins ∈ `[split, n)` for the six skills (persistence, seasonal-naive,
//!    climatology, throne, three-faces, selected) — three-faces blends toward seasonal-naive via the
//!    chart's NB-σ verdict (the chart-based blend from `bin/plantfold.rs::cmd_bench`), then gates
//!    that blend on a **validation prefix** (paper §4.8 T3/T4): the residual fold ships on the
//!    held-out test tail only where the full three-faces beat the throne alone on `[split, split +
//!    val_frac·(n−split))`, and `selected_skill` reports that shipped model — the max of the two
//!    on held-out, never a drag toward a face the data didn't earn.
//! 8. [`entropy::chart`] from the variance-explained R² + the residual's bpt + the total bpt + the
//!    gate's break-σ.
//!
//! No new files; this module's rustdoc + tests are the record. All primitives it touches already
//! live in the four-face modules — it does not reimplement any of them.

#![forbid(unsafe_code)]
// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::cast::entropy::{self, Chart};
use crate::cast::harness::{self, FoldGenome};
use crate::cast::model::{CastFold, Sampling};
use crate::cast::quantize::Quantizer;
use crate::cast::regime::RegimeGate;
use crate::cast::seasonal::{self, Decomposition};
use crate::cast::series::{Csv, Window};
use crate::cast::stamps;

use std::path::{Path, PathBuf};
use std::time::Instant;

/// What the bench returns. Forecast emits a `three_faces_skill` row; Detect would later add a
/// per-window anomaly summary (the runner today always returns the bench; the variant is reserved
/// for wave-3's API split).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReturnKind {
    /// Default — produce the five-row bench + the entropy chart.
    Forecast,
    /// Detect — reserved; the runner currently returns the same report as [`ReturnKind::Forecast`]
    /// (Detect-specific surface area lives in `regime::RegimeGate::breaks`, exposed separately).
    Detect,
}

/// Which stamp sources to compose into the per-row context stamp vector passed to the fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StampsKind {
    /// Calendar fields only (`[month, day, hour]` from `harness::load_csv`'s column 0/1).
    Calendar,
    /// Ontology regime fields only (no calendar — useful when the calendar adds no signal).
    Ontology,
    /// Both — calendar first, ontology appended per [`stamps::merge`].
    Both,
    /// None — fold runs unstamped. The residual-only path; OK for stationary series.
    None,
}

/// One row of the bench table — the canonical definition lives in [`crate::cast::skill`];
/// re-exported here so `ThreeFacesReport`'s field types stay stable.
pub use crate::cast::skill::Skill;

/// The full three-faces report. The skill rows are persistence → seasonal-naive → climatology →
/// throne → three-faces → selected (in field order). `three_faces_skill` is the chart-gated blend
/// over the whole test region (kept even when the validation gate does not select it, so the
/// comparison is visible); `selected_skill` is the validation-selected model's skill on the
/// held-out test tail — the model we'd actually ship. `blend_decision` names the T3/T4 verdict.
/// `chart` is the entropy verdict naming which face dominates this series; `decomp` is exposed so
/// callers can inspect the throne (periods, climatology) without re-decomposing; `reservations`
/// collects any caveats the runner encountered (missing ontology, single-column CSV, the blend
/// decision, etc.) so downstream code can decide whether to refit.
#[derive(Clone, Debug)]
pub struct ThreeFacesReport {
    pub persistence_skill: Skill,
    pub seasonal_naive_skill: Skill,
    pub climatology_skill: Skill,
    /// The throne alone — climatology + seasonal, no residual fold.
    pub throne_skill: Skill,
    /// The full three faces — throne + residual fold + NB gate, the chart-based blend target.
    pub three_faces_skill: Skill,
    /// The validation-selected model's skill on the held-out test tail — the model we'd ship.
    pub selected_skill: Skill,
    /// The validation-gated verdict (paper §4.8 T3/T4): `"validation-gated: residual_fold_used"`
    /// or `"validation-gated: throne_only (residual <val_mae> vs throne <val_mae>)"`.
    pub blend_decision: String,
    pub chart: Chart,
    pub train_ms: u64,
    pub fold_ms: u64,
    pub bench_ms: u64,
    pub decomp: Decomposition,
    pub reservations: Vec<String>,
}

/// User-facing knobs. All fields default sensibly; the runner never reads an environment variable.
#[derive(Clone, Debug)]
pub struct ThreeFacesOpts {
    /// `--freq` hint for `seasonal::decompose` (`"H"`, `"D"`, `"15T"`, …). `None` ⇒ periodogram.
    pub freq: Option<String>,
    /// Column-name target (resolved against the CSV header, case-sensitive).
    pub target: Option<String>,
    /// Overrides `target` when the header name can't be resolved. `None` ⇒ fall through to 0.
    pub target_idx: Option<usize>,
    /// Forecast horizon in samples.
    pub horizon: usize,
    /// Train/test split as a percentage of `n` (`80` ⇒ 80/20).
    pub train_pct: usize,
    /// Fraction of the test region used as the validation prefix for the T3/T4 gate
    /// (`0.5` ⇒ validation = `[split, split + 0.5·(n−split))`, held-out = the rest). The residual
    /// fold ships on the held-out tail only where it beat the throne alone on this prefix.
    pub val_frac: f64,
    /// Genome-tune iterations. `0` ⇒ seed only (no tune).
    pub iters: u64,
    /// Forecast vs Detect (Detect reserved — see [`ReturnKind`]).
    pub return_kind: ReturnKind,
    /// Stamp source composition.
    pub stampext: StampsKind,
    /// Ontology file path when [`StampsKind`] uses it.
    pub ontology: Option<PathBuf>,
}

impl Default for ThreeFacesOpts {
    fn default() -> Self {
        Self {
            freq: None,
            target: None,
            target_idx: None,
            horizon: 24,
            train_pct: 80,
            val_frac: 0.5,
            iters: 0,
            return_kind: ReturnKind::Forecast,
            stampext: StampsKind::None,
            ontology: None,
        }
    }
}

// ── the runner ───────────────────────────────────────────────────────────────

/// Run the three-faces pipeline against `csv`. Returns the assembled report or an `Err` carrying a
/// human-readable diagnostic. Errors before the runner can produce useful state (missing file,
/// unresolvable target, too-few rows); everything else becomes a `reservations` entry on the
/// report so the caller can decide whether to refit.
pub fn run_three_faces(csv: &Path, opts: &ThreeFacesOpts) -> Result<ThreeFacesReport, String> {
    if !csv.exists() {
        return Err(format!("CSV not found: {}", csv.display()));
    }
    let path_str = csv
        .to_str()
        .ok_or_else(|| format!("non-UTF-8 path: {}", csv.display()))?;

    let t_total = Instant::now();

    // ── 1. load ────────────────────────────────────────────────────────────────
    let (header, all_cols, cal_stamps_via_harness) = harness::load_csv(path_str);
    let n_via_harness = all_cols.first().map_or(0, Vec::len);
    let mut reservations: Vec<String> = Vec::new();

    // `harness::load_csv` requires ≥ 2 columns per row (it splits column 0/1 as date+time and
    // skips rows with fewer cells). Single-column CSVs would otherwise return empty cols — fall
    // through to `series::Csv::read` which handles any column count and feeds the string-stamp
    // path through `stamps::calendar_stamps`. NaN sentinels in the second path are flattened to
    // 0.0 (a quantile of `unwrap_or(0.0)` over NaN still returns 0; the fallback is the same one
    // `harness::load_csv` ships, so the two paths agree on degenerate cells).
    let (header, all_cols, cal_stamps): (Vec<String>, Vec<Vec<f64>>, Vec<Vec<u32>>) =
        if n_via_harness == 0 {
            let loaded = Csv::read(path_str).map_err(|e| format!("{path_str}: {e}"))?;
            let header = loaded.header;
            let cols: Vec<Vec<f64>> = loaded
                .cols
                .into_iter()
                .map(|mut c| {
                    for v in &mut c {
                        if v.is_nan() {
                            *v = 0.0;
                        }
                    }
                    c
                })
                .collect();
            let cal = stamps::calendar_stamps(&loaded.stamps);
            (header, cols, cal)
        } else {
            (header, all_cols, cal_stamps_via_harness)
        };

    let n = all_cols.first().map_or(0, Vec::len);
    if n < 100 {
        return Err(format!(
            "{path_str}: only {n} rows — need ≥ 100 for a meaningful split"
        ));
    }

    // ── 2. target resolution ──────────────────────────────────────────────────
    let target_idx = if let Some(name) = &opts.target {
        header
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| format!("--target '{name}' not in headers: {header:?}"))?
    } else if let Some(i) = opts.target_idx {
        if i >= all_cols.len() {
            return Err(format!(
                "--target-idx {i} out of range ({} cols)",
                all_cols.len()
            ));
        }
        i
    } else {
        0
    };

    // Move target to slot 0 so downstream code can assume `series_cols[0] == target`.
    let mut series_cols = all_cols;
    if target_idx != 0 {
        series_cols.swap(0, target_idx);
    }
    let target_series = series_cols[0].clone();
    if series_cols.len() == 1 {
        reservations.push("single column".to_string());
    }

    // ── 3. stamps ─────────────────────────────────────────────────────────────
    let stamps = build_stamps(opts, &header, &series_cols, cal_stamps, &mut reservations);
    let train_ms = t_total.elapsed().as_millis() as u64;

    let split = n.saturating_mul(opts.train_pct) / 100;
    if split < 50 {
        return Err(format!(
            "train split {split} is too small (need ≥ 50 rows for Window + Quantizer + CastFold.hist)"
        ));
    }

    // ── 4. throne (decompose) ──────────────────────────────────────────────────
    let t_fold = Instant::now();
    let decomp = seasonal::decompose(&target_series, opts.freq.as_deref());

    // ── 5. fold (on the residual columns; slot 0 = target's residual, slots 1+ = other cols raw)
    let res_cols: Vec<Vec<f64>> = std::iter::once(decomp.residual.clone())
        .chain(series_cols.iter().skip(1).cloned())
        .collect();
    let train_slice: Vec<Vec<f64>> = res_cols
        .iter()
        .map(|c| c[..split.min(c.len())].to_vec())
        .collect();
    let window = Window::fit(&train_slice, 0, train_slice[0].len(), 5.0);
    let norm = window.apply(&res_cols);

    let mut genome = FoldGenome {
        hist: 24,
        ..FoldGenome::seed()
    };
    if opts.iters > 0 {
        let (best, _) = harness::tune(
            &genome,
            &norm,
            &stamps,
            &target_series,
            opts.horizon,
            opts.iters,
        );
        genome = best;
    }
    let quantizer = Quantizer::fit(&norm, genome.k1, genome.k2, 12, genome.coding);
    let mut model = CastFold::with_order(&quantizer, genome.hist, genome.order_cap);
    let stamp_train: &[Vec<u32>] = if stamps.is_empty() {
        &[]
    } else {
        &stamps[..split.min(stamps.len())]
    };
    if stamps.is_empty() {
        model.fold(&quantizer, &norm);
    } else {
        model.fold_stamped(&quantizer, &norm, stamp_train);
    }
    let reader = model.reader();
    let fold_ms = t_fold.elapsed().as_millis() as u64;

    // ── 6. NB gate (per-window anomaly scores, robust 3σ median/MAD on the break-free prefix)
    let t_bench = Instant::now();
    let all_scores = reader.anomaly_scores(&quantizer, &res_cols, &stamps);
    let hist = reader.hist();
    let train_score_end = split.saturating_sub(hist).min(all_scores.len());
    let gate_train_len = train_score_end.min(100);
    let gate = RegimeGate::fit(&all_scores[..gate_train_len]);

    // ── 7. entropy chart (one variance-explained R² + two bpts + one break-σ)
    let total_bpt = reader.bits_per_token(&quantizer, &series_cols, split, n);
    let residual_bpt = reader.bits_per_token(&quantizer, &res_cols, split, n);
    let var_resid = variance(&decomp.residual[..split.min(decomp.residual.len())]);
    let var_target = variance(&target_series[..split.min(target_series.len())]);
    let seasonal_r2 = if var_target > 1e-12 {
        (1.0 - var_resid / var_target).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let all_max = all_scores.iter().copied().fold(0.0_f64, f64::max);
    let break_surprise = (all_max - gate.center) / gate.spread.max(1e-12);
    let chart = entropy::chart(seasonal_r2, residual_bpt, total_bpt, break_surprise, 1.0);

    // ── 8. bench (persistence / seasonal-naive / climatology / throne / three-faces / selected)
    let opt = Sampling {
        temperature: 1.0,
        top_k: 4,
        count: 16,
        seed: 42,
        mean: true,
    };
    let horizon = opts.horizon.max(1);
    let period = decomp
        .periods
        .first()
        .copied()
        .unwrap_or(decomp.climatology);
    let blend_to_persistence =
        matches!(chart.dominant, crate::cast::entropy::Face::Break) || chart.seasonal_r2 < 0.4;

    // Validation-gated selector (paper §4.8 T3/T4): the test region `[split, n)` is split into a
    // validation prefix `[split, val_end)` and a held-out tail `[val_end, n)`. The chart-gated
    // three-faces blend fires on the held-out tail ONLY where it beat the throne alone on the
    // validation prefix. "The throne" here is the SEASONAL-NAIVE lookup (this cycle's value at the
    // same phase) — the three-faces forecast is `pred3 = naive + rf`, so the throne-only baseline
    // the fold must demonstrably beat is `naive` itself; the phase-averaged `throne_skill` row is
    // reported separately and stays unchanged. `val_end` is the first held-out origin.
    let val_end =
        split + ((n.saturating_sub(split)) as f64 * opts.val_frac.clamp(0.0, 1.0)) as usize;

    /// One scored cell, held so the T3/T4 decision can be made once over the validation prefix and
    /// applied to the held-out tail (no maps — a plain `Vec`). `in_val` marks the validation prefix
    /// `[split, val_end)`; `in_holdout` marks the held-out tail `[val_end, n)`. Origins below
    /// `split` (the pre-split context warmup) feed the full-region rows only.
    struct Cell {
        in_val: bool,
        in_holdout: bool,
        err_p: f64,
        err_s: f64,
        err_t: f64,
        err_3: f64,
        win_s: bool,
        win_t: bool,
        win_3: bool,
    }

    let mut acc_c = 0.0_f64;
    let mut wins_c = 0usize;
    let mut cells: Vec<Cell> = Vec::new();

    let origins: Vec<usize> = (hist..n.saturating_sub(horizon))
        .step_by(horizon)
        .filter(|&o| o >= split.saturating_sub(hist))
        .collect();

    let score_lo_max = genome.hist + hist;
    for &o in &origins {
        let f = reader.forecast(&quantizer, &norm, o, horizon, &opt);
        let lo = o.saturating_sub(score_lo_max);
        let hi = o.saturating_sub(hist).min(all_scores.len());
        let recent: &[f64] = if hi > lo { &all_scores[lo..hi] } else { &[] };
        let c = gate.confidence(recent);
        for h in 0..horizon {
            let idx = o + h;
            if idx >= target_series.len() || idx == 0 {
                continue;
            }
            let truth = target_series[idx];
            let last = target_series[o - 1];
            let naive = seasonal_naive(&target_series, &decomp, idx, period);
            let throne_val = decomp.climatology + seasonal_lookup(&decomp, idx);
            let rf = window.denorm(0, f.steps[h][0]);
            let pred3 = naive + rf;
            let blend_target = if blend_to_persistence { last } else { naive };
            let gated = c * pred3 + (1.0 - c) * blend_target;

            let err_p = (last - truth).abs();
            let err_s = (naive - truth).abs();
            let err_c = (decomp.climatology - truth).abs();
            let err_t = (throne_val - truth).abs();
            let err_3 = (gated - truth).abs();

            if err_c < err_p {
                wins_c += 1;
            }

            acc_c += err_c;

            cells.push(Cell {
                in_val: o >= split && o < val_end,
                in_holdout: o >= val_end,
                err_p,
                err_s,
                err_t,
                err_3,
                win_s: err_s < err_p,
                win_t: err_t < err_p,
                win_3: err_3 < err_p,
            });
        }
    }

    let cnt = cells.len();
    let d = cnt.max(1) as f64;

    // Full-test-region throne / three-faces accumulators (the existing rows, unchanged) plus the
    // validation-prefix accumulators that drive the T3/T4 decision.
    let mut acc_p = 0.0_f64;
    let mut acc_s = 0.0_f64;
    let mut acc_t = 0.0_f64;
    let mut acc_3 = 0.0_f64;
    let mut wins_s = 0usize;
    let mut wins_t = 0usize;
    let mut wins_3 = 0usize;
    let mut val_acc_s = 0.0_f64;
    let mut val_acc_3 = 0.0_f64;
    let mut val_cnt = 0usize;
    for c in &cells {
        acc_p += c.err_p;
        acc_s += c.err_s;
        acc_t += c.err_t;
        acc_3 += c.err_3;
        if c.win_s {
            wins_s += 1;
        }
        if c.win_t {
            wins_t += 1;
        }
        if c.win_3 {
            wins_3 += 1;
        }
        if c.in_val {
            val_acc_s += c.err_s;
            val_acc_3 += c.err_3;
            val_cnt += 1;
        }
    }

    let throne_val_mae = val_acc_s / val_cnt.max(1) as f64;
    let three_faces_val_mae = val_acc_3 / val_cnt.max(1) as f64;
    // The T3/T4 fix: the residual fold (and its gate blend) fires ONLY where it beat the throne
    // alone on the validation prefix. A wash — or an empty validation prefix — ships the throne:
    // the fold's noise is not added where it doesn't demonstrably help.
    let use_residual_fold = val_cnt > 0 && three_faces_val_mae < throne_val_mae;

    // Held-out tail — the model we'd actually ship, decided by the validation prefix.
    let mut sel_acc = 0.0_f64;
    let mut sel_acc_p = 0.0_f64;
    let mut sel_wins = 0usize;
    let mut sel_cnt = 0usize;
    for c in &cells {
        if !c.in_holdout {
            continue;
        }
        if use_residual_fold {
            sel_acc += c.err_3;
            if c.win_3 {
                sel_wins += 1;
            }
        } else {
            sel_acc += c.err_s;
            if c.win_s {
                sel_wins += 1;
            }
        }
        sel_acc_p += c.err_p;
        sel_cnt += 1;
    }

    let persistence_skill = Skill {
        mae: acc_p / d,
        n: cnt,
        vs_persistence: 0.0,
        win_rate: 0.0,
    };
    let make = |acc: f64, wins: usize| Skill {
        mae: acc / d,
        n: cnt,
        vs_persistence: 100.0 * (1.0 - acc / acc_p.max(1e-12)),
        win_rate: 100.0 * wins as f64 / d,
    };
    let seasonal_naive_skill = make(acc_s, wins_s);
    let climatology_skill = make(acc_c, wins_c);
    let throne_skill = make(acc_t, wins_t);
    let three_faces_skill = make(acc_3, wins_3);
    let selected_skill = Skill {
        mae: sel_acc / sel_cnt.max(1) as f64,
        n: sel_cnt,
        vs_persistence: 100.0 * (1.0 - sel_acc / sel_acc_p.max(1e-12)),
        win_rate: 100.0 * sel_wins as f64 / sel_cnt.max(1) as f64,
    };

    let blend_decision = if use_residual_fold {
        "validation-gated: residual_fold_used".to_string()
    } else if val_cnt == 0 {
        "validation-gated: throne_only (validation empty)".to_string()
    } else {
        format!(
            "validation-gated: throne_only (residual {three_faces_val_mae:.4} vs throne {throne_val_mae:.4})"
        )
    };
    reservations.push(format!(
        "validation-gated: {} (three_faces_val_mae={three_faces_val_mae:.4}, throne_val_mae={throne_val_mae:.4})",
        if use_residual_fold { "residual_fold_used" } else { "throne_only" },
    ));

    let bench_ms = t_bench.elapsed().as_millis() as u64;
    if !reservations.is_empty() {
        // sort for stable test output + deterministic log order
        reservations.sort();
    }
    let _ = t_total; // (kept for any future wall-clock split)

    Ok(ThreeFacesReport {
        persistence_skill,
        seasonal_naive_skill,
        climatology_skill,
        throne_skill,
        three_faces_skill,
        selected_skill,
        blend_decision,
        chart,
        train_ms,
        fold_ms,
        bench_ms,
        decomp,
        reservations,
    })
}

// ── helpers (small, no std::collections) ─────────────────────────────────────

/// Compose the stamp vector per `opts.stampext`. `None` ⇒ empty. Calendar / Ontology / Both pull
/// from the parsed calendar stamps (`cal_stamps`) and the optional ontology file; a missing
/// ontology file degrades to Calendar + a reservation entry, never a hard error.
fn build_stamps(
    opts: &ThreeFacesOpts,
    header: &[String],
    series_cols: &[Vec<f64>],
    cal_stamps: Vec<Vec<u32>>,
    reservations: &mut Vec<String>,
) -> Vec<Vec<u32>> {
    match opts.stampext {
        StampsKind::None => Vec::new(),
        StampsKind::Calendar => cal_stamps,
        StampsKind::Ontology => {
            load_ontology_stamps(&opts.ontology, header, series_cols, reservations)
                .unwrap_or(cal_stamps)
        }
        StampsKind::Both => {
            let ont = load_ontology_stamps(&opts.ontology, header, series_cols, reservations);
            match ont {
                Some(o) => stamps::merge(cal_stamps, o),
                None => cal_stamps,
            }
        }
    }
}

/// `load_ontology` + `ontology_stamps`. Returns `None` when the path is absent, the file is
/// unreadable, the file is empty of facts, or every fact's column is missing — all degrade
/// gracefully upstream via `build_stamps`.
fn load_ontology_stamps(
    path: &Option<PathBuf>,
    header: &[String],
    series_cols: &[Vec<f64>],
    reservations: &mut Vec<String>,
) -> Option<Vec<Vec<u32>>> {
    let p = path.as_ref()?;
    let p_str = p.to_str()?;
    let ont = stamps::load_ontology(p_str)?;
    if ont.facts.is_empty() {
        reservations.push("no ontology facts resolved".to_string());
        return None;
    }
    let s = stamps::ontology_stamps(&ont, header, series_cols);
    if s.is_empty() || s.iter().all(|r| r.is_empty()) {
        reservations.push("no ontology".to_string());
        return None;
    }
    Some(s)
}

/// Population variance. Empty → `0.0`. Used for the seasonal R² denominator.
fn variance(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let m = v.iter().sum::<f64>() / v.len() as f64;
    v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64
}

/// Linear interpolation of `series` at fractional index `x`, clamped to `[0, n−1]`. Used by the
/// seasonal-naive cell lookup; mirrors the private `interp` in `cast::seasonal` (no maps, no
/// unsafe). When `x ≤ 0` or `x ≥ n−1` returns the endpoint exactly.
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
    let i = x as usize;
    let frac = x - i as f64;
    series[i] + (series[i + 1] - series[i]) * frac
}

/// Seasonal-naive prediction at absolute time `t`: this cycle's actual value at the same phase,
/// `interp(series, t − period)`. `period = 0` (the climatology fallback when no period was found)
/// means `t − period = t`, so we look up `series[t]` directly — fine when `t < n` and the caller
/// already bounds the bench origin `o + h < n`.
fn seasonal_naive(series: &[f64], decomp: &Decomposition, t: usize, period: f64) -> f64 {
    if decomp.periods.is_empty() || period <= 0.0 {
        return decomp.climatology;
    }
    interp(series, t as f64 - period)
}

/// The throne's seasonal value at absolute time `t` (`t < n`). Past `n` the bench path never
/// reaches — origins stay in `[split, n − horizon)`.
fn seasonal_lookup(decomp: &Decomposition, t: usize) -> f64 {
    if t < decomp.seasonal.len() {
        decomp.seasonal[t]
    } else {
        0.0
    }
}

// ── tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;
    use std::fs;

    /// A reproducible, dependency-free noise generator so the synthetic tests are deterministic.
    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn noise(&mut self, std: f64) -> f64 {
            let v = (self.next() >> 11) as f64 / ((1u64 << 53) as f64);
            (v - 0.5) * 2.0 * std
        }
    }

    /// Write a period-24 sine CSV (`date,time,lat,lon`) to a per-test temp file and return the path.
    /// The target column is `lat` (a pure sinusoid, deterministic — the throne's periodic recovery
    /// is exact, so three-faces collapses to seasonal-naive, which beats persistence on every cell).
    /// Each call gets a unique path so the four tests can run in parallel without racing on the
    /// same file (cargo test runs tests across threads by default).
    fn write_sine_csv(tag: &str) -> std::path::PathBuf {
        let n: usize = 300;
        let period: f64 = 24.0;
        let amp: f64 = 5.0;
        let mut lcg = Lcg::new(0x1234_5678_9abc_def0);
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("modelfold_pipeline_sine_{tag}.csv"));
        let mut s = String::from("date,time,lat,lon\n");
        for t in 0..n {
            // arbitrary monotonic timestamp; load_csv only consumes column 0/1 for date+time
            let day = t / 24 + 1;
            let hh = t % 24;
            let v = amp * (2.0 * PI * t as f64 / period).sin() + lcg.noise(0.02);
            let w = amp * 0.5 * (2.0 * PI * t as f64 / (period * 1.7)).sin() + lcg.noise(0.02);
            s.push_str(&format!(
                "2023-01-{:02},{:02}:00:00,{:.6},{:.6}\n",
                day.min(28),
                hh,
                v,
                w,
            ));
        }
        fs::write(&path, s).expect("write sine csv");
        path
    }

    /// (1) Synthetic period-24 sine. The throne extracts the period; seasonal-naive (and
    /// therefore three-faces) collapses to "look up `t − 24`" which, on a clean sinusoid with
    /// `h = 1`, lands within a fraction of a sample of the truth; persistence straddles a quarter
    /// period. The test pins both invariants.
    #[test]
    fn three_faces_beats_persistence_on_periodic_series() {
        let path = write_sine_csv("sine");
        let opts = ThreeFacesOpts {
            freq: Some("H".to_string()),
            target: Some("lat".to_string()),
            target_idx: None,
            horizon: 1,
            train_pct: 80,
            val_frac: 0.5,
            iters: 0,
            return_kind: ReturnKind::Forecast,
            stampext: StampsKind::Calendar,
            ontology: None,
        };
        let report = run_three_faces(&path, &opts).expect("run");
        assert!(
            report.three_faces_skill.mae < report.persistence_skill.mae,
            "three_faces_mae={} should be < persistence_mae={}",
            report.three_faces_skill.mae,
            report.persistence_skill.mae
        );
        assert!(
            report.chart.seasonal_r2 > 0.5,
            "throne should explain the sine's variance; got seasonal_r2={}",
            report.chart.seasonal_r2
        );
        let _ = fs::remove_file(&path);
    }

    /// (2) `ThreeFacesOpts::default()` yields the documented defaults — the empty-config contract
    /// every wave-2/3 caller relies on.
    #[test]
    fn defaults_match_documented_contract() {
        let o = ThreeFacesOpts::default();
        assert!(o.freq.is_none());
        assert!(o.target.is_none());
        assert!(o.target_idx.is_none());
        assert_eq!(o.horizon, 24);
        assert_eq!(o.train_pct, 80);
        assert_eq!(o.val_frac, 0.5);
        assert_eq!(o.iters, 0);
        assert_eq!(o.return_kind, ReturnKind::Forecast);
        assert_eq!(o.stampext, StampsKind::None);
        assert!(o.ontology.is_none());
    }

    /// (3) A missing CSV path is an `Err` whose message contains the path. The error fires
    /// before any CSV parsing, so the runner never panics on a missing file (the underlying
    /// `harness::load_csv` would otherwise `expect`-panic).
    #[test]
    fn missing_csv_path_returns_err() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("modelfold_pipeline_does_not_exist_xyz.csv");
        let _ = fs::remove_file(&path);
        let opts = ThreeFacesOpts::default();
        let err = run_three_faces(&path, &opts).unwrap_err();
        assert!(
            err.contains(&path.display().to_string()),
            "err should contain the path, got: {err}"
        );
    }

    /// (4) A `--target` that matches no column header is an `Err` listing the available headers,
    /// so a typo'd column name never silently forecasts the wrong series.
    #[test]
    fn unknown_target_returns_err_listing_headers() {
        let path = write_sine_csv("bad_target");
        let opts = ThreeFacesOpts {
            target: Some("lattice".to_string()),
            ..ThreeFacesOpts::default()
        };
        let err = run_three_faces(&path, &opts).unwrap_err();
        assert!(
            err.contains("'lattice'"),
            "err should name the bad target, got: {err}"
        );
        assert!(
            err.contains("lat") || err.contains("date"),
            "err should list the available headers, got: {err}"
        );
        let _ = fs::remove_file(&path);
    }

    /// (5) The validation-gated report contract: `selected_skill` covers a strict subset of the
    /// test cells (the held-out tail), `blend_decision` names the T3/T4 verdict, the decision note
    /// is surfaced in `reservations`, and the full three-faces row is still reported alongside
    /// `selected_skill` so the comparison stays visible.
    #[test]
    fn validation_gate_reports_selected_and_decision() {
        let path = write_sine_csv("vgate");
        let opts = ThreeFacesOpts {
            freq: Some("H".to_string()),
            target: Some("lat".to_string()),
            target_idx: None,
            horizon: 1,
            train_pct: 80,
            val_frac: 0.5,
            iters: 0,
            return_kind: ReturnKind::Forecast,
            stampext: StampsKind::Calendar,
            ontology: None,
        };
        let report = run_three_faces(&path, &opts).expect("run");
        assert!(
            report.selected_skill.n > 0,
            "held-out tail must be non-empty with val_frac=0.5"
        );
        assert!(
            report.selected_skill.n < report.throne_skill.n,
            "held-out tail is a strict subset of the test region"
        );
        assert!(
            report.blend_decision.starts_with("validation-gated:"),
            "blend_decision={} should carry the T3/T4 verdict",
            report.blend_decision
        );
        assert!(
            report
                .reservations
                .iter()
                .any(|r| r.starts_with("validation-gated:")),
            "the decision note should be surfaced in reservations"
        );
        assert!(report.selected_skill.mae.is_finite());
        assert_eq!(report.three_faces_skill.n, report.throne_skill.n);
        let _ = fs::remove_file(&path);
    }

    /// (6) The paper §4.8 T3/T4 rebench — the four datasets. Ignored by default (real data + a
    /// release build); run with
    /// `cargo test --release -p modelfold --lib cast::pipeline::tests::rebench_validation_gated -- --ignored --nocapture`
    /// to reproduce the validation-gated tables + `blend_decision` lines.
    #[test]
    #[ignore]
    fn rebench_validation_gated_four_datasets() {
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../data");
        let datasets: [(&str, &str, &str, Option<&str>, usize); 4] = [
            (
                "Tides",
                "niche-tides/sf_2023_hourly.csv",
                "water_level",
                Some("H"),
                24,
            ),
            ("M5 total", "ecom/m5_total2.csv", "total_1941d", None, 1),
            ("Steel", "niche-steel/steel_load.csv", "Usage_kWh", None, 48),
            (
                "COVID flights",
                "niche-flights/flights_covid_global_daily.csv",
                "count",
                None,
                7,
            ),
        ];
        for (tag, rel, target, freq, horizon) in datasets {
            let csv = base.join(rel);
            if !csv.exists() {
                println!("\n## {tag}\nSKIP: {} missing", csv.display());
                continue;
            }
            let opts = ThreeFacesOpts {
                freq: freq.map(str::to_string),
                target: Some(target.to_string()),
                target_idx: None,
                horizon,
                train_pct: 80,
                val_frac: 0.5,
                iters: 0,
                return_kind: ReturnKind::Forecast,
                stampext: StampsKind::None,
                ontology: None,
            };
            match run_three_faces(&csv, &opts) {
                Ok(report) => {
                    println!("\n## {tag} — {rel}, H={horizon}");
                    println!("| model | MAE | vs persistence |");
                    println!("|---|---|---|");
                    for (label, skill) in [
                        ("persistence", &report.persistence_skill),
                        ("seasonal-naive", &report.seasonal_naive_skill),
                        ("climatology", &report.climatology_skill),
                        ("throne", &report.throne_skill),
                        ("three-faces", &report.three_faces_skill),
                        ("selected", &report.selected_skill),
                    ] {
                        println!(
                            "| {label} | {:.4} | {:+.1}% |",
                            skill.mae, skill.vs_persistence
                        );
                    }
                    println!(
                        "| win rate (selected vs persistence) | {:.1}% |",
                        report.selected_skill.win_rate
                    );
                    println!("{}", crate::cast::entropy::report(&report.chart));
                    println!("blend_decision: {}", report.blend_decision);
                }
                Err(e) => println!("\n## {tag}\nERROR: {e}"),
            }
        }
    }
}
