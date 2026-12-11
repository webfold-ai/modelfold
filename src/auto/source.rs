//! `auto::source` — per-source reliability as the labelling machine's source weighting.
//!
//! [`crate::auto::label`] labels from a rubric whose seeds are already classified: every witness
//! arrives with one class and no notion of who said so. When the seeds come from several labelling
//! sources instead (models, humans, rules), they disagree, and admitting one witness per vote lets
//! the loudest source — not the most accurate one — decide the taxonomy.
//!
//! statfold's `reliability` module estimates each source's accuracy from agreement alone, with no
//! gold set (the Dawid-Skene model: every source has a confusion matrix, the truth is latent).
//! This module is the seam that feeds those estimates into the witness set
//! [`AutoUnit::distill`](crate::auto::AutoUnit) takes: a weighted consensus per witness, each
//! source counted at the reliability the agreement data supports.
//!
//! The estimator is not duplicated here. [`SourceWeights::from_estimates`] takes the numbers
//! statfold reports, so the statistics stay in the statistics crate and this stays a thin adapter.
//! The join is by value on purpose: modelfold does not depend on statfold, and a commit pin between
//! two public repositories is exactly what the dependency policy forbids.

use crate::auto::label::{LabelClass, Rubric};
use crate::auto::Witness;

/// One source's fitted reliability, shaped like `statfold::reliability::SourceReliability`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceEstimate {
    /// Estimated `P(this source is right)`.
    pub accuracy: f64,
    /// Witnesses the source labelled when the estimate was fitted. Zero means no estimate.
    pub labelled: u64,
}

impl SourceEstimate {
    /// An estimate from an accuracy and its denominator.
    #[must_use]
    pub fn new(accuracy: f64, labelled: u64) -> Self {
        SourceEstimate { accuracy, labelled }
    }
}

/// Per-source reliability, as weights over a source's vote.
///
/// Weight is the source's skill `b = (K a - 1) / (K - 1)` floored at zero, so a source at chance
/// carries no weight and a perfect one carries `1`. The skill is the quantity an agreement
/// estimator can identify; the accuracy is what it reports.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourceWeights {
    weights: Vec<f64>,
}

impl SourceWeights {
    /// From per-source accuracy estimates over `classes` classes.
    ///
    /// Total by construction: a non-finite accuracy is read as no better than chance, and every
    /// accuracy is clamped to `[0, 1]` before the skill is taken.
    #[must_use]
    pub fn from_accuracy(accuracies: &[f64], classes: usize) -> Self {
        let k = classes.max(2) as f64;
        SourceWeights {
            weights: accuracies
                .iter()
                .map(|&a| {
                    let a = if a.is_finite() {
                        a.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    ((k * a - 1.0) / (k - 1.0)).max(0.0)
                })
                .collect(),
        }
    }

    /// From statfold's fitted estimates: the same skill, but a source with no labels carries no
    /// weight whatever accuracy the estimator initialised it with.
    #[must_use]
    pub fn from_estimates(estimates: &[SourceEstimate], classes: usize) -> Self {
        let measured: Vec<f64> = estimates
            .iter()
            .map(|e| if e.labelled == 0 { 0.0 } else { e.accuracy })
            .collect();
        Self::from_accuracy(&measured, classes)
    }

    /// The weight of each source, in source order.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The weighted plurality of one witness's votes: each class scores the sum of the weights of
    /// the sources that named it.
    ///
    /// Ties resolve to the lowest class index, so the result is deterministic. `None` when no
    /// source voted, or when every voter has zero weight — that witness carries no supported class
    /// and must not be guessed at.
    #[must_use]
    pub fn consensus(&self, votes: &[Option<usize>]) -> Option<usize> {
        let mut scores: Vec<(usize, f64)> = Vec::new();
        for (source, vote) in votes.iter().enumerate() {
            let Some(class) = *vote else { continue };
            let weight = self.weights.get(source).copied().unwrap_or(0.0);
            if weight <= 0.0 {
                continue;
            }
            match scores.iter_mut().find(|(c, _)| *c == class) {
                Some(slot) => slot.1 += weight,
                None => scores.push((class, weight)),
            }
        }
        let mut best: Option<(usize, f64)> = None;
        for (class, score) in scores {
            if best.is_none_or(|(best_class, best_score)| {
                score > best_score || (score == best_score && class < best_class)
            }) {
                best = Some((class, score));
            }
        }
        best.map(|(class, _)| class)
    }
}

impl Rubric {
    /// Build a rubric from multi-source votes: one witness per text, its class the weighted
    /// consensus of the sources that labelled it.
    ///
    /// `class_names` is the taxonomy's declared classes, indexed like a vote. Texts no source
    /// voted on, or where every voter has zero weight, are dropped rather than defaulted to class
    /// 0 — the guard would otherwise be taught a class nobody named.
    #[must_use]
    pub fn from_sources(
        name: impl Into<String>,
        class_names: &[&str],
        votes: &[(String, Vec<Option<usize>>)],
        weights: &SourceWeights,
    ) -> Self {
        let mut classes: Vec<LabelClass> = class_names
            .iter()
            .map(|n| LabelClass {
                name: (*n).to_string(),
                seeds: Vec::new(),
            })
            .collect();
        for (text, per_source) in votes {
            let Some(class) = weights.consensus(per_source) else {
                continue;
            };
            if let Some(slot) = classes.get_mut(class) {
                slot.seeds.push(text.clone());
            }
        }
        Rubric {
            name: name.into(),
            classes,
        }
    }
}

/// The witness set of a multi-source corpus under the weights: what [`Rubric::witnesses`] would
/// emit, without a rubric in between.
#[must_use]
pub fn witnesses_from_votes(
    votes: &[(String, Vec<Option<usize>>)],
    weights: &SourceWeights,
) -> Vec<Witness> {
    votes
        .iter()
        .filter_map(|(text, per_source)| {
            weights.consensus(per_source).map(|class| Witness {
                text: text.clone(),
                class,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn votes(rows: &[&[Option<usize>]]) -> Vec<(String, Vec<Option<usize>>)> {
        rows.iter()
            .enumerate()
            .map(|(i, row)| (format!("text {i}"), row.to_vec()))
            .collect()
    }

    #[test]
    fn weight_is_skill_so_chance_carries_none() {
        // K = 3: chance accuracy 1/3 -> 0, perfect -> 1, 2/3 -> 1/2.
        let w = SourceWeights::from_accuracy(&[1.0 / 3.0, 1.0, 2.0 / 3.0], 3);
        assert!((w.weights()[0] - 0.0).abs() < 1e-12);
        assert!((w.weights()[1] - 1.0).abs() < 1e-12);
        assert!((w.weights()[2] - 0.5).abs() < 1e-12);
        // Below chance cannot do better than no weight - the sign of b is a convention.
        assert_eq!(SourceWeights::from_accuracy(&[0.1], 3).weights()[0], 0.0);
        // Total on non-finite input: no panic, no NaN weight.
        assert_eq!(
            SourceWeights::from_accuracy(&[f64::NAN, f64::INFINITY], 2).weights(),
            &[0.0, 0.5]
        );
    }

    #[test]
    fn an_unmeasured_source_carries_no_weight() {
        let measured = SourceEstimate::new(0.9, 500);
        let unmeasured = SourceEstimate::new(0.7, 0);
        let w = SourceWeights::from_estimates(&[measured, unmeasured], 2);
        assert!(w.weights()[0] > 0.0);
        assert_eq!(w.weights()[1], 0.0);
        // Its vote cannot decide a witness on its own.
        assert_eq!(w.consensus(&[Some(0), Some(1)]), Some(0));
        assert_eq!(w.consensus(&[None, Some(1)]), None);
    }

    #[test]
    fn consensus_counts_reliability_not_votes() {
        // Two weak sources say class 0, one strong source says class 1.
        let w = SourceWeights::from_accuracy(&[0.4, 0.4, 0.95], 2);
        assert_eq!(w.consensus(&[Some(0), Some(0), Some(1)]), Some(1));
        // Abstentions are not votes.
        assert_eq!(w.consensus(&[Some(0), None, Some(1)]), Some(1));
        // Nothing voted, or only zero-weight voters: no class, never a default.
        assert_eq!(w.consensus(&[None, None]), None);
        assert_eq!(w.consensus(&[Some(0), Some(1)]), None);
    }

    #[test]
    fn consensus_ties_resolve_to_the_lowest_class() {
        let w = SourceWeights::from_accuracy(&[0.9, 0.9], 2);
        assert_eq!(w.consensus(&[Some(2), Some(1)]), Some(1));
    }

    #[test]
    fn from_sources_feeds_the_witness_entry_point() {
        let w = SourceWeights::from_accuracy(&[0.95, 0.55], 2);
        let rows = votes(&[
            &[Some(1), Some(1)], // both agree: class 1
            &[Some(1), Some(0)], // the stronger source says 1
            &[Some(0), Some(0)], // both agree: class 0
            &[None, None],       // nobody voted: dropped
        ]);
        let rubric = Rubric::from_sources("t", &["a", "b"], &rows, &w);
        let witnesses = rubric.witnesses();
        assert_eq!(witnesses.len(), 3);
        assert_eq!(
            witnesses.iter().map(|w| w.class).collect::<Vec<_>>(),
            vec![1, 1, 0]
        );
        assert_eq!(
            witnesses_from_votes(&rows, &w)
                .iter()
                .map(|w| w.text.clone())
                .collect::<Vec<_>>(),
            vec!["text 0", "text 1", "text 2"]
        );
    }

    #[test]
    fn a_weighted_rubric_compiles_into_a_labeller() {
        // Enough seeds per class to clear the distillation floor, each class put together from
        // agreeing sources.
        let w = SourceWeights::from_accuracy(&[0.9, 0.8], 2);
        let rows: Vec<(String, Vec<Option<usize>>)> = (0..8)
            .map(|i| {
                let class = i % 2;
                let word = if class == 0 { "alpha" } else { "beta" };
                (
                    format!("{word} sample number {i}"),
                    vec![Some(class), Some(class)],
                )
            })
            .collect();
        let rubric = Rubric::from_sources("t", &["a", "b"], &rows, &w);
        assert!(rubric
            .compile(&crate::auto::DistillConfig::default())
            .is_ok());
    }
}
