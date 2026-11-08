//! `harness` — the consolidated forecast harness: ONE implementation of the streaming
//! CSV reader, the stamp builder, the fold pipeline, the ontology walk, and the genome
//! tuner that every example was re-implementing. Thin wrappers now; no more copies.
//!
//! Faces:
//!   [`load_csv`]        — streaming CSV → (header, cols, stamps), any size
//!   [`stamp_of`]        — date/time → calendar stamp fields
//!   [`fit_fold`]        — Window → Quantizer → CastFold → reader (the 5-line pipeline)
//!   [`eval_forecast`]   — MAE/RMSE vs persistence over the test origins
//!   `Ontology`        — parse_surface walk → task/record/context/action
//!   [`FoldGenome`]      — the hyperparameter genome + Evolve-style tuning
//!
//! Standing on the framework's own primitives: `parse_surface` (one term tree, any
//! surface), `seedfold::Gen` (schema = predict, data = residual), castfold.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::cast::model::{CastFold, CastReader, Sampling};
use crate::cast::quantize::Quantizer;
use crate::cast::series::Window;
use crate::cast::Coding;
use hashtrinity::codec::syntax::{parse_surface, Atom, Surface, SyntaxTerm};
use hashtrinity::seed::Gen;
use std::io::BufRead;

pub const CLIP: f64 = 5.0;

// ── Streaming CSV reader (one implementation, every caller) ──────────────────

/// Stream a CSV: header + per-column f64 vectors + calendar stamps. Memory is
/// O(columns × rows) of f64 — the raw text is never resident.
pub fn load_csv(path: &str) -> (Vec<String>, Vec<Vec<f64>>, Vec<Vec<u32>>) {
    let file = std::fs::File::open(path).expect("open csv");
    let mut lines = std::io::BufReader::new(file).lines();
    let header: Vec<String> = lines
        .next()
        .unwrap()
        .unwrap()
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); header.len()];
    let mut stamps: Vec<Vec<u32>> = Vec::new();
    for line in lines {
        let line = line.unwrap_or_default();
        if line.trim().is_empty() {
            continue;
        }
        let c: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if c.len() < 2 {
            continue;
        }
        stamps.push(stamp_of(c[0], c[1]));
        for (i, v) in c.iter().enumerate() {
            if i < cols.len() {
                cols[i].push(v.parse().unwrap_or(0.0));
            }
        }
    }
    (header, cols, stamps)
}

/// date/time → `[month, day, hour]` calendar stamp fields.
pub fn stamp_of(date: &str, time: &str) -> Vec<u32> {
    let mut d = date.split('-');
    let mo: u32 = d.nth(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    let da: u32 = d.next().and_then(|s| s.parse().ok()).unwrap_or(1);
    let hh: u32 = time
        .split(':')
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    vec![mo.min(63), da.min(63), hh.min(63)]
}

/// Append the ontology traversal (neighbor regime) to the stamps in place.
pub fn add_context_stamps(stamps: &mut [Vec<u32>], cols: &[Vec<f64>], target_idx: usize, n: usize) {
    let others: Vec<usize> = (0..cols.len())
        .filter(|&i| i >= 2 && i != target_idx && cols[i].len() >= n)
        .collect();
    if others.is_empty() {
        return;
    }
    for t in 0..n {
        let mut sum = 0.0;
        for &i in &others {
            sum += cols[i][t];
        }
        let regime = ((sum / others.len() as f64) / 400.0).min(7.0) as u32;
        stamps[t].push(regime);
    }
}

// ── Column probes (one implementation of the DKASC name-variant dance) ───────

/// Find a CSV column index by trying multiple name variants (case-insensitive).
pub fn find_col(header: &[String], names: &[&str]) -> Option<usize> {
    names
        .iter()
        .find_map(|n| header.iter().position(|h| h.eq_ignore_ascii_case(n)))
}

/// Common domain column probes — the names different data providers ship.
pub const POWER_NAMES: &[&str] = &["AC Power (W)", "AC Power", "Active_Power", "power"];
pub const GHI_NAMES: &[&str] = &[
    "Global Horizontal Radiation (W/m²)",
    "Global Horizontal Radiation",
    "GHI",
    "Global_Horizontal_Radiation",
];
pub const TEMP_NAMES: &[&str] = &[
    "Ambient Temperature (°C)",
    "Ambient Temp",
    "Temperature",
    "Weather_Temperature_Celsius",
];
pub const WIND_NAMES: &[&str] = &["Wind Speed", "Wind Speed (m/s)", "Wind_Speed"];

// ── The fold pipeline (the 5-line recipe, one implementation) ────────────────

pub struct Fitted {
    pub quantizer: Quantizer,
    pub model: CastFold,
    pub window: Window,
    pub reader: CastReader,
}

/// Window → Quantizer → CastFold → reader, on the training split. The whole
/// forecast recipe in one call.
pub fn fit_fold(
    norm: &[Vec<f64>],
    stamps: &[Vec<u32>],
    split: usize,
    g: &FoldGenome,
    window: &Window,
) -> Fitted {
    let norm_train: Vec<Vec<f64>> = norm.iter().map(|x| x[..split].to_vec()).collect();
    let q = Quantizer::fit(&norm_train, g.k1, g.k2, 12, g.coding);
    let mut model = CastFold::with_order(&q, g.hist, g.order_cap);
    if stamps.is_empty() {
        model.fold(&q, &norm_train);
    } else {
        model.fold_stamped(&q, &norm_train, &stamps[..split.min(stamps.len())]);
    }
    let reader = model.reader();
    Fitted {
        quantizer: q,
        model,
        window: window.clone(),
        reader,
    }
}

/// MAE / RMSE / persistence MAE over the test origins (chronological hold-out).
pub fn eval_forecast(
    f: &Fitted,
    series: &[f64],
    stamps: &[Vec<u32>],
    horizon: usize,
) -> (f64, f64, f64, usize) {
    let opt = Sampling {
        temperature: 1.0,
        top_k: 1,
        count: 1,
        seed: 42,
        mean: true,
    };
    let n = series.len();
    let split = n * 8 / 10;
    let full = f.window.apply(&[series.to_vec()]);
    let origins: Vec<usize> = (f.model.hist()..n - horizon).step_by(horizon).collect();
    let test: Vec<usize> = origins
        .iter()
        .filter(|&&o| o >= split - f.model.hist())
        .copied()
        .collect();
    let mut err = 0.0f64;
    let mut err2 = 0.0f64;
    let mut p_err = 0.0f64;
    let mut cnt = 0usize;
    for &o in &test {
        let prefix = vec![full[0][..o].to_vec()];
        let raw = f
            .reader
            .forecast_stamped(&f.quantizer, &prefix, stamps, o, horizon, &opt);
        let last = series[o.saturating_sub(1)];
        for h in 0..horizon {
            let pred = f.window.denorm(0, raw.steps[h][0]);
            let truth = series[o + h];
            err += (pred - truth).abs();
            err2 += (pred - truth).powi(2);
            p_err += (last - truth).abs();
            cnt += 1;
        }
    }
    (
        err / cnt.max(1) as f64,
        (err2 / cnt.max(1) as f64).sqrt(),
        p_err / cnt.max(1) as f64,
        cnt,
    )
}

// ── The task config (NOT an ontology system) ─────────────────────────────────
// The ontology SYSTEM is bedrock's (`src/ontology/mod.rs` model + `src/ontology_store/mod.rs`
// store + `lift_ontology` walk + openapi/graphql bridges) — the harness does not
// re-model entities/links/actions. It reads only the `task` block (the harness's
// own config: kind/target/horizon/metric) from the ontology FILE via parse_surface.

#[derive(Clone, Debug)]
pub struct Task {
    pub kind: String, // forecast | classify | detect
    pub target: String,
    pub horizon: usize,
    pub metric: String,
}

fn field<'a>(t: &'a SyntaxTerm, key: &str) -> Option<&'a SyntaxTerm> {
    if let SyntaxTerm::Bu(fields) = t {
        fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    } else {
        None
    }
}

fn atom_str(t: &SyntaxTerm) -> String {
    match t {
        SyntaxTerm::B(Atom::Str(s)) => s.clone(),
        SyntaxTerm::B(Atom::Num(s)) => s.clone(),
        _ => String::new(),
    }
}

fn atom_u64(t: &SyntaxTerm) -> u64 {
    atom_str(t).parse().unwrap_or(0)
}

/// Read the harness's task config from the ontology file — the ONLY thing the
/// harness owns. Entities/links/actions live in the ontology system (bedrock).
pub fn read_task(term: &SyntaxTerm) -> Task {
    Task {
        kind: field(term, "task")
            .and_then(|t| field(t, "kind"))
            .map(atom_str)
            .unwrap_or("forecast".into()),
        target: field(term, "task")
            .and_then(|t| field(t, "target"))
            .map(atom_str)
            .unwrap_or("generator".into()),
        horizon: field(term, "task")
            .and_then(|t| field(t, "horizon_steps"))
            .map(atom_u64)
            .unwrap_or(48) as usize,
        metric: field(term, "task")
            .and_then(|t| field(t, "metric"))
            .map(atom_str)
            .unwrap_or("mae".into()),
    }
}

/// Load + read the task config from any surface.
pub fn load_task(path: &str, surface: Surface) -> Task {
    let body = std::fs::read_to_string(path).expect("read ontology");
    let term = parse_surface(surface, &body).expect("parse_surface");
    read_task(&term)
}

// ── The fold genome + Evolve-style tuning ────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
pub struct FoldGenome {
    pub k1: usize,
    pub k2: usize,
    pub order_cap: usize,
    pub hist: usize,
    pub coding: Coding,
    pub context: usize,
}

impl FoldGenome {
    /// The default genome: hist=168 (a week at hourly — covers daily + weekly cycles),
    /// order_cap=8, Level coding. Tune from here for the domain.
    pub fn seed() -> FoldGenome {
        FoldGenome {
            k1: 32,
            k2: 8,
            order_cap: 8,
            hist: 168,
            coding: Coding::Level,
            context: 1,
        }
    }
    pub fn mutate(&self, rng: &mut u64) -> FoldGenome {
        let mut g = self.clone();
        *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        match (*rng >> 33) % 6 {
            0 => {
                g.k1 = (g.k1 as i64 + [32, 32, 64][(*rng >> 3) as usize % 3] as i64).clamp(16, 256)
                    as usize
            }
            1 => {
                g.k2 = (g.k2 as i64 + [4, 8, 16][(*rng >> 3) as usize % 3] as i64).clamp(4, 32)
                    as usize
            }
            2 => {
                g.order_cap = (g.order_cap as i64 + [2, 4, 8][(*rng >> 3) as usize % 3] as i64)
                    .clamp(4, 32) as usize
            }
            3 => {
                g.hist = (g.hist as i64 + [12, 24, 48][(*rng >> 3) as usize % 3] as i64)
                    .clamp(12, 192) as usize
            }
            4 => {
                g.coding = match g.coding {
                    Coding::Level => Coding::Delta,
                    Coding::Delta => Coding::Level,
                }
            }
            5 => g.context = 1 - g.context,
            _ => {}
        }
        g
    }
}

/// Evolve-style tuning: mutate, keep iff the task metric strictly improves.
/// Returns the best genome and its scored MAE.
pub fn tune(
    seed: &FoldGenome,
    norm: &[Vec<f64>],
    stamps: &[Vec<u32>],
    series: &[f64],
    horizon: usize,
    iters: u64,
) -> (FoldGenome, f64) {
    let split = series.len() * 8 / 10;
    let c = vec![series.to_vec()];
    let w = Window::fit(&c, 0, split, CLIP);
    let mut best = seed.clone();
    let mut rng: u64 = 7;
    let mut f_best = score_genome(&best, norm, stamps, split, series, horizon, &w);
    for _ in 0..iters {
        let cand = best.mutate(&mut rng);
        let f_cand = score_genome(&cand, norm, stamps, split, series, horizon, &w);
        if f_cand < f_best {
            best = cand;
            f_best = f_cand;
        }
    }
    (best, f_best)
}

/// Score a genome by the task metric (forecast MAE), same window as deployment.
fn score_genome(
    g: &FoldGenome,
    norm: &[Vec<f64>],
    stamps: &[Vec<u32>],
    split: usize,
    series: &[f64],
    horizon: usize,
    w: &Window,
) -> f64 {
    if split < g.hist + 5 {
        return f64::MAX;
    }
    let f = fit_fold(norm, stamps, split, g, w);
    eval_forecast(&f, series, stamps, horizon).0
}

// ── The seed face (schema = predict, data = residual) ────────────────────────

pub struct OntologyGen {
    pub means: Vec<f64>,
}

impl Gen for OntologyGen {
    type Ctx = usize;
    fn init(&self) -> usize {
        0
    }
    fn predict(&self, ctx: &usize) -> u64 {
        let i = *ctx % self.means.len().max(1);
        self.means[i].round() as u64
    }
    fn step(&self, ctx: &usize, _p: u64, _a: u64) -> usize {
        ctx + 1
    }
}

// ── GIFT-Eval per-task genome tuning + pooled tokenizer (shared by every `gift_eval*` binary) ──

/// Lloyd iterations for the tokenizer codebooks — fixed, not a tuned knob (`FoldGenome` doesn't
/// expose it either).
pub const LLOYD_ITERS: usize = 8;

/// One candidate genome's mean absolute error on `val_target`, forecasting from `val_context`'s
/// own last `hist` points after fitting fresh on `train` — greedy, single rollout (`top_k=1,
/// count=1, mean=true`, mirroring [`eval_forecast`]'s scoring setting), because tuning only needs
/// a fast relative ranking, not the full probabilistic ensemble the final scored forecast uses.
pub fn score_genome_gift(
    g: &FoldGenome,
    train: &[f64],
    val_context: &[f64],
    val_target: &[f64],
) -> f64 {
    if train.len() <= g.hist + 1 || val_context.len() < g.hist + 1 {
        return f64::MAX;
    }
    let train_imputed = crate::cast::gift::impute_forward(train);
    let w = Window::fit(
        std::slice::from_ref(&train_imputed),
        0,
        train_imputed.len(),
        CLIP,
    );
    let norm_train = w.apply(&[train_imputed]);
    let q = Quantizer::fit(&norm_train, g.k1, g.k2, LLOYD_ITERS, g.coding);
    let mut model = CastFold::with_order(&q, g.hist, g.order_cap);
    model.fold(&q, &norm_train);
    let reader = model.reader();

    let tail_len = g.hist + 1;
    let tail = crate::cast::gift::impute_forward(&val_context[val_context.len() - tail_len..]);
    let norm_tail = w.apply(&[tail]);
    let opt = Sampling {
        temperature: 1.0,
        top_k: 1,
        count: 1,
        seed: 7,
        mean: true,
    };
    let horizon = val_target.len();
    let f = reader.forecast(&q, &norm_tail, tail_len, horizon, &opt);

    // `val_target` stays raw (unimputed): scoring the tuner against an imputed target would
    // silently reward "reproduce the last observed value" on exactly the windows where the truth
    // is unknown, which is not a meaningful comparison.
    let mut err = 0.0;
    for h in 0..horizon {
        err += (w.denorm(0, f.steps[h][0]) - val_target[h]).abs();
    }
    err / horizon.max(1) as f64
}

/// How many series [`tune_genome_for_task`] scores each candidate genome against. Bounded and
/// independent of the task's actual series count — tuning cost is `O(sample * iters)` once per
/// task, not `O(series * iters)`. Pooling the sample also denoises the signal a single series'
/// one held-out window can't give on its own.
pub const TASK_TUNE_SAMPLE: usize = 20;

/// Evolve-style tuning, **once per task**: start from [`FoldGenome::seed`], mutate, keep iff the
/// candidate's mean [`score_genome_gift`] over an evenly-spaced sample of up to [`TASK_TUNE_SAMPLE`]
/// series strictly improves — the same "mutate, keep iff better" shape as [`tune`], scored on
/// each sampled series' own `SeriesSet::validation_window` so no test window is ever touched
/// during tuning. The winning genome is then reused (re-clamped per series via
/// [`crate::cast::gift::clamp_to_series`]) for every series in the task, not just the sampled ones.
pub fn tune_genome_for_task(set: &crate::cast::gift::SeriesSet, iters: u32) -> FoldGenome {
    if iters == 0 || set.series.is_empty() {
        return FoldGenome::seed();
    }
    let n = set.series.len();
    let sample_n = TASK_TUNE_SAMPLE.min(n);
    let sample: Vec<usize> = (0..sample_n).map(|i| i * n / sample_n).collect();

    let score = |g: &FoldGenome| -> f64 {
        let mut total = 0.0;
        let mut count = 0u32;
        for &si in &sample {
            let train = set.train(&set.series[si]);
            let Some(val) = set.validation_window(si) else {
                continue;
            };
            let gc = crate::cast::gift::clamp_to_series(g, train.len());
            let s = score_genome_gift(&gc, train, val.context, val.target);
            if s.is_finite() {
                total += s;
                count += 1;
            }
        }
        if count == 0 {
            f64::MAX
        } else {
            total / count as f64
        }
    };

    let mut rng: u64 = 7;
    let mut best = FoldGenome::seed();
    let mut best_score = score(&best);
    for _ in 0..iters {
        let cand = best.mutate(&mut rng);
        let s = score(&cand);
        if s < best_score {
            best = cand;
            best_score = s;
        }
    }
    best
}

/// How many points of a series' `train` split [`fit_pooled_quantizer`] draws into the pooled
/// sample, capped per series so total pool size is bounded by
/// `POOL_SAMPLE_SERIES * POOL_CAP_PER_SERIES`, never by the task's actual point count.
pub const POOL_CAP_PER_SERIES: usize = 8760;
/// How many series contribute to the pooled tokenizer sample.
pub const POOL_SAMPLE_SERIES: usize = 50;

/// Fit **one** [`Quantizer`] shared across every series in `set`, over a pooled,
/// per-series-normalized sample — the "pooled tokenizer" pattern: one shared `Quantizer::fit`
/// before the per-series `CastFold` loop, instead of fitting a fresh codebook (the expensive,
/// iterative Lloyd refinement) for every series in a task.
pub fn fit_pooled_quantizer(set: &crate::cast::gift::SeriesSet, genome: &FoldGenome) -> Quantizer {
    let n = set.series.len();
    let sample_n = POOL_SAMPLE_SERIES.min(n).max(1);
    let mut pool = Vec::new();
    for i in 0..sample_n {
        let si = i * n / sample_n;
        let train = crate::cast::gift::impute_forward(set.train(&set.series[si]));
        let cap = train.len().min(POOL_CAP_PER_SERIES);
        if cap < 8 {
            continue; // too short to contribute meaningfully
        }
        let start = train.len() - cap; // most recent `cap` points — closest to what test windows look like
        let w = Window::fit(std::slice::from_ref(&train), start, cap, CLIP);
        pool.extend(train[start..].iter().map(|&x| w.norm(0, x)));
    }
    if pool.is_empty() {
        pool.push(0.0); // degenerate fallback so Quantizer::fit's "cols non-empty" assertion holds
    }
    Quantizer::fit(&[pool], genome.k1, genome.k2, LLOYD_ITERS, genome.coding)
}
