//! `auto::tune` — the direct fix for hand-specifying all eight [`DistillConfig`] fields: a small,
//! closed-form grid search, scored by holdout accuracy against the exact baseline
//! [`crate::auto::label::majority_baseline`] measures. Same shape as
//! the `cast` crate's `foundation::Foundation::fit` (propose → score → keep the best) — no gradient,
//! no learning-rate-over-a-learning-rate, a bounded and honestly-reported sweep.
//!
//! `holdout_frac`/`min_holdout_accuracy` stop being caller-facing knobs entirely: fixed
//! internally at `0.2`/`0.0` so every candidate gets a real holdout number to compare on, and the
//! search never fails closed on a floor it is itself trying to beat.
//!
//! ```
//! use modelfold::auto::tune::tune_distill_config;
//! use modelfold::auto::Witness;
//! let witnesses = vec![
//!     Witness { text: "refund my order".into(), class: 0 },
//!     Witness { text: "charged twice".into(), class: 0 },
//!     Witness { text: "app crashes".into(), class: 1 },
//!     Witness { text: "crash on save".into(), class: 1 },
//! ];
//! let (_unit, report) = tune_distill_config(&witnesses, 50).expect("a 2-class corpus should tune");
//! assert!(report.tried > 0);
//! ```

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::label::{majority_baseline, Baseline};
use crate::auto::search::{CemSampler, Direction, Pbt, PbtConfig, SearchStudy, TrialOutcome};
use crate::auto::{AutoUnit, DistillConfig, DistillError, Witness};

/// What the search tried and what won — the three columns (`REG-1`): `tried` is the speed proxy
/// (how many candidates the search cost), `best_holdout_accuracy` is quality,
/// `best_baseline` is the baseline neither of the other two numbers means anything without.
#[derive(Clone, Debug)]
pub struct TuneReport {
    pub tried: usize,
    pub best: DistillConfig,
    pub best_holdout_accuracy: f64,
    pub best_baseline: Baseline,
}

const N_BUCKETS_GRID: [usize; 2] = [64, 256];
const MAX_DEPTH_GRID: [u32; 3] = [3, 4, 6];
const N_ROUNDS_GRID: [u32; 2] = [30, 60];
const ALPHA_MILLI_GRID: [u32; 2] = [100, 200];

/// The four swept knobs, in the order [`candidates`] varies them. The unit-cube encoding below
/// has exactly this many dimensions.
const SWEPT_DIMS: usize = 4;

/// Every candidate the grid names. `n_bins`/`learning_rate` stay at Auto's own ADR defaults —
/// not swept, since tree depth/rounds/bucket count are the levers that matter for a one-vs-rest
/// GBM at this witness scale, not the boosting learning rate; sweeping four knobs already gives
/// `2*3*2*2 = 24` candidates, and a fifth would grow that fast enough to need real justification
/// before it's added, not just because it exists.
fn candidates() -> Vec<DistillConfig> {
    let mut out = Vec::new();
    for &n_buckets in &N_BUCKETS_GRID {
        for &max_depth in &MAX_DEPTH_GRID {
            for &n_rounds in &N_ROUNDS_GRID {
                for &alpha_milli in &ALPHA_MILLI_GRID {
                    out.push(DistillConfig {
                        alpha_milli,
                        n_buckets,
                        n_bins: 16,
                        max_depth,
                        n_rounds,
                        learning_rate: 0.1,
                        holdout_frac: 0.2,
                        min_holdout_accuracy: 0.0,
                    });
                }
            }
        }
    }
    out
}

/// Search for the `DistillConfig` with the best margin over its own baseline (not just the
/// highest raw accuracy — a candidate that wins 0.9 vs a 0.85 baseline is a worse find than one
/// that wins 0.7 vs a 0.3 baseline, and margin is the number that says so). `budget` bounds how
/// many of the grid's candidates are tried, truncated from the front, never silently — the
/// returned [`TuneReport::tried`] always reports the true count run, so a caller can tell
/// "searched the whole grid" from "the budget cut it short."
///
/// Fails closed exactly as [`AutoUnit::distill`] does if EVERY candidate fails to distill at all
/// (fewer than two witnessed classes, too few witnesses) — the last such error is returned; a
/// search that tried and found nothing has no last-known-good config to fall back to.
///
/// **`witnesses` must already be class-interleaved** — [`crate::auto::label::Rubric::witnesses`]'s
/// round-robin order, not the class-major order a hand-built `Vec` collects into by default. Every
/// candidate's holdout split here (and `AutoUnit::distill`'s own) is a POSITIONAL tail cut; a
/// class-major witness set puts one class alone in that tail, and the measured accuracy against it
/// is not a real number. This bit a real caller once (`select_face_demo.rs`'s first version) —
/// documented here so it isn't rediscovered by every new one.
pub fn tune_distill_config(
    witnesses: &[Witness],
    budget: u32,
) -> Result<(AutoUnit, TuneReport), DistillError> {
    let grid = candidates();
    let take_n = (budget as usize).clamp(1, grid.len());

    struct Best {
        unit: AutoUnit,
        cfg: DistillConfig,
        accuracy: f64,
        baseline: Baseline,
        margin: f64,
    }
    let mut best: Option<Best> = None;
    let mut last_err = None;
    let mut tried = 0usize;

    for cfg in grid.into_iter().take(take_n) {
        tried += 1;
        let baseline = majority_baseline(witnesses, &cfg);
        match AutoUnit::distill(witnesses, &cfg) {
            Ok(unit) => {
                let accuracy = unit.holdout_accuracy().unwrap_or(0.0);
                let margin = accuracy - baseline.rate;
                let is_better = best.as_ref().is_none_or(|b| margin > b.margin);
                if is_better {
                    best = Some(Best {
                        unit,
                        cfg,
                        accuracy,
                        baseline,
                        margin,
                    });
                }
            }
            Err(e) => last_err = Some(e),
        }
    }

    match best {
        Some(b) => Ok((
            b.unit,
            TuneReport {
                tried,
                best: b.cfg,
                best_holdout_accuracy: b.accuracy,
                best_baseline: b.baseline,
            },
        )),
        None => Err(last_err.unwrap_or(DistillError::FewerThanTwoClasses)),
    }
}

/// Encodes a config into the unit cube over the four swept knobs (the encoding the ask/tell and
/// PBT surfaces search). Unswept fields are not represented.
#[must_use]
pub fn encode_distill_config(cfg: &DistillConfig) -> Vec<f64> {
    fn index_of<T: PartialEq>(grid: &[T], value: &T) -> f64 {
        let position = grid.iter().position(|g| g == value).unwrap_or(0);
        if grid.len() <= 1 {
            0.0
        } else {
            position as f64 / (grid.len() - 1) as f64
        }
    }
    vec![
        index_of(&N_BUCKETS_GRID, &cfg.n_buckets),
        index_of(&MAX_DEPTH_GRID, &cfg.max_depth),
        index_of(&N_ROUNDS_GRID, &cfg.n_rounds),
        index_of(&ALPHA_MILLI_GRID, &cfg.alpha_milli),
    ]
}

/// Decodes a unit-cube point back to the nearest grid config, keeping the unswept fields at the
/// same fixed values [`candidates`] uses.
#[must_use]
pub fn decode_distill_config(point: &[f64]) -> DistillConfig {
    fn pick<T: Copy>(grid: &[T], value: f64) -> T {
        if grid.len() <= 1 {
            return grid[0];
        }
        let index = (value.clamp(0.0, 1.0) * (grid.len() - 1) as f64).round() as usize;
        grid[index.min(grid.len() - 1)]
    }
    let at = |i: usize| point.get(i).copied().unwrap_or(0.0);
    DistillConfig {
        alpha_milli: pick(&ALPHA_MILLI_GRID, at(3)),
        n_buckets: pick(&N_BUCKETS_GRID, at(0)),
        n_bins: 16,
        max_depth: pick(&MAX_DEPTH_GRID, at(1)),
        n_rounds: pick(&N_ROUNDS_GRID, at(2)),
        learning_rate: 0.1,
        holdout_frac: 0.2,
        min_holdout_accuracy: 0.0,
    }
}

struct BestTrial {
    unit: AutoUnit,
    cfg: DistillConfig,
    accuracy: f64,
    baseline: Baseline,
    margin: f64,
}

fn evaluate_config(
    witnesses: &[Witness],
    cfg: &DistillConfig,
) -> Result<(AutoUnit, f64, Baseline, f64), DistillError> {
    let baseline = majority_baseline(witnesses, cfg);
    let unit = AutoUnit::distill(witnesses, cfg)?;
    let accuracy = unit.holdout_accuracy().unwrap_or(0.0);
    let margin = accuracy - baseline.rate;
    Ok((unit, accuracy, baseline, margin))
}

fn report(
    best: Option<BestTrial>,
    last_err: Option<DistillError>,
    tried: usize,
) -> Result<(AutoUnit, TuneReport), DistillError> {
    match best {
        Some(b) => Ok((
            b.unit,
            TuneReport {
                tried,
                best: b.cfg,
                best_holdout_accuracy: b.accuracy,
                best_baseline: b.baseline,
            },
        )),
        None => Err(last_err.unwrap_or(DistillError::FewerThanTwoClasses)),
    }
}

/// [`tune_distill_config`]'s ask/tell form: each call asks for the next `DistillConfig`, evaluates
/// it, and tells the study the margin (holdout accuracy over its own baseline). Enqueued configs
/// can be seeded ahead of the sampler.
///
/// A failed candidate is told as a failure, not dropped: the study records it and keeps going,
/// and only a search where EVERY candidate failed returns the last error.
///
/// `witnesses` must already be class-interleaved, for the same positional-holdout reason as
/// [`tune_distill_config`].
pub fn tune_distill_config_ask_tell(
    witnesses: &[Witness],
    budget: u32,
    seed: u64,
) -> Result<(AutoUnit, TuneReport), DistillError> {
    let mut study = SearchStudy::new(
        SWEPT_DIMS,
        Direction::Maximize,
        Box::new(CemSampler::default()),
        seed,
    );
    let mut best: Option<BestTrial> = None;
    let mut last_err = None;
    let mut tried = 0usize;

    for _ in 0..budget.max(1) {
        let point = study.ask();
        let cfg = decode_distill_config(&point);
        tried += 1;
        match evaluate_config(witnesses, &cfg) {
            Ok((unit, accuracy, baseline, margin)) => {
                study.tell(point, TrialOutcome::Complete { objective: margin });
                if best.as_ref().is_none_or(|b| margin > b.margin) {
                    best = Some(BestTrial {
                        unit,
                        cfg,
                        accuracy,
                        baseline,
                        margin,
                    });
                }
            }
            Err(error) => {
                study.tell(
                    point,
                    TrialOutcome::Failed {
                        reason: format!("{error:?}"),
                    },
                );
                last_err = Some(error);
            }
        }
    }
    report(best, last_err, tried)
}

/// [`tune_distill_config`] driven by population-based training instead of the grid sweep.
///
/// Each generation evaluates the population, tells every member its margin, and lets
/// [`Pbt::step`] exploit the top performers on the configured horizon. `budget` bounds the total
/// number of candidates evaluated, not the number of generations.
pub fn tune_distill_config_pbt(
    witnesses: &[Witness],
    budget: u32,
    config: PbtConfig,
) -> Result<(AutoUnit, TuneReport), DistillError> {
    let limit = budget.max(1) as usize;
    let mut pbt = Pbt::new(SWEPT_DIMS, config);
    let mut best: Option<BestTrial> = None;
    let mut last_err = None;
    let mut tried = 0usize;

    'generations: while tried < limit {
        let proposals = pbt.proposals();
        for (index, point) in proposals.into_iter().enumerate() {
            if tried >= limit {
                break 'generations;
            }
            tried += 1;
            let cfg = decode_distill_config(&point);
            match evaluate_config(witnesses, &cfg) {
                Ok((unit, accuracy, baseline, margin)) => {
                    pbt.tell(index, margin);
                    if best.as_ref().is_none_or(|b| margin > b.margin) {
                        best = Some(BestTrial {
                            unit,
                            cfg,
                            accuracy,
                            baseline,
                            margin,
                        });
                    }
                }
                Err(error) => {
                    pbt.tell(index, f64::NEG_INFINITY);
                    last_err = Some(error);
                }
            }
        }
        pbt.step();
    }
    report(best, last_err, tried)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn witnesses(a: &[&str], b: &[&str]) -> Vec<Witness> {
        let mut out = Vec::new();
        // Round-robin, matching `label::Rubric::witnesses`'s own class-balanced-tail discipline —
        // `AutoUnit::distill`'s holdout is a positional tail split, and a class-major order would
        // put one class alone in the holdout, making the measured accuracy meaningless.
        let n = a.len().max(b.len());
        for i in 0..n {
            if let Some(t) = a.get(i) {
                out.push(Witness {
                    text: (*t).to_string(),
                    class: 0,
                });
            }
            if let Some(t) = b.get(i) {
                out.push(Witness {
                    text: (*t).to_string(),
                    class: 1,
                });
            }
        }
        out
    }

    #[test]
    fn tunes_a_clean_two_class_corpus_and_beats_baseline() {
        let ws = witnesses(
            &[
                "refund my order please",
                "I was charged twice for this order",
                "please refund the duplicate charge",
                "I need a refund for the wrong item",
                "requesting a refund on this purchase",
            ],
            &[
                "the app crashes when I click save",
                "save button crashes the application",
                "crash on save, every time",
                "the export button also crashes it",
                "opening settings crashes the app",
            ],
        );
        let (_unit, report) =
            tune_distill_config(&ws, 50).expect("a clean 2-class corpus must tune");
        assert!(report.tried > 0 && report.tried <= 24);
        assert!(
            report.best_holdout_accuracy > report.best_baseline.rate,
            "the winning candidate must beat its own baseline: {report:?}"
        );
    }

    #[test]
    fn budget_bounds_how_many_candidates_are_tried_and_reports_the_true_count() {
        let ws = witnesses(
            &["refund my order", "charged twice", "duplicate charge"],
            &["app crashes", "crash on save", "export crashes"],
        );
        let (_unit, report) =
            tune_distill_config(&ws, 3).expect("must still tune within a small budget");
        assert_eq!(
            report.tried, 3,
            "budget=3 must try exactly 3, not silently run the whole grid"
        );
    }

    #[test]
    fn budget_larger_than_the_grid_is_clamped_not_padded() {
        let ws = witnesses(
            &["refund my order", "charged twice"],
            &["app crashes", "crash on save"],
        );
        let (_unit, report) = tune_distill_config(&ws, 10_000).unwrap();
        assert_eq!(
            report.tried, 24,
            "the grid has 24 candidates; a huge budget must not retry any twice"
        );
    }

    #[test]
    fn a_single_class_corpus_fails_closed_not_silently() {
        let ws = vec![
            Witness {
                text: "a".into(),
                class: 0,
            },
            Witness {
                text: "b".into(),
                class: 0,
            },
        ];
        let err = tune_distill_config(&ws, 24)
            .err()
            .expect("one class must refuse, not tune nothing");
        assert_eq!(err, DistillError::FewerThanTwoClasses);
    }

    fn clean_corpus() -> Vec<Witness> {
        witnesses(
            &[
                "refund my order please",
                "I was charged twice for this order",
                "please refund the duplicate charge",
            ],
            &[
                "the app crashes when I click save",
                "save button crashes the application",
                "crash on save, every time",
            ],
        )
    }

    #[test]
    fn enqueued_configs_come_back_in_order_before_suggestions() {
        use crate::auto::search::GridSampler;

        let sampler_point = vec![0.5, 0.5, 0.5, 0.5];
        let mut study = SearchStudy::new(
            SWEPT_DIMS,
            Direction::Maximize,
            Box::new(GridSampler::new(vec![sampler_point.clone()])),
            1,
        );
        let first = decode_distill_config(&[0.0, 0.0, 0.0, 0.0]);
        let second = decode_distill_config(&[1.0, 1.0, 1.0, 1.0]);
        study.enqueue(encode_distill_config(&first));
        study.enqueue(encode_distill_config(&second));

        assert_eq!(decode_distill_config(&study.ask()), first);
        assert_eq!(decode_distill_config(&study.ask()), second);
        assert_eq!(
            decode_distill_config(&study.ask()),
            decode_distill_config(&sampler_point),
            "the sampler is only consulted once the enqueue queue is empty"
        );
    }

    #[test]
    fn ask_tell_tuning_reports_the_true_tried_count() {
        let ws = clean_corpus();
        let (_unit, report) = tune_distill_config_ask_tell(&ws, 6, 11)
            .expect("a clean corpus must tune through ask/tell");
        assert_eq!(report.tried, 6, "the report counts every asked candidate");
    }

    #[test]
    fn pbt_tuning_runs_within_budget() {
        let ws = clean_corpus();
        let config = PbtConfig {
            population: 4,
            horizon: 1,
            ..PbtConfig::default()
        };
        let (_unit, report) =
            tune_distill_config_pbt(&ws, 6, config).expect("a clean corpus must tune through PBT");
        assert_eq!(report.tried, 6, "PBT stops at the evaluation budget");
    }
}
