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
//!
//! ## What the seam refuses
//!
//! An agreement estimator can only report what the sample identifies, so the seam carries the
//! estimator's own verdict across: [`SourceEstimate::converged`] and [`SourceEstimate::labelled`].
//! An estimate that did not converge (a label-flipped mode, a boundary fit) or that was never
//! measured is weighted at zero however high its accuracy reads — a flipped-mode fit reports a
//! below-chance source as better than chance.
//!
//! A vote naming a class outside the declared taxonomy is an error ([`VoteError`]), never a
//! silently dropped witness and never a `Witness` carrying a class index the rest of `auto`
//! cannot index by.

use crate::auto::label::{LabelClass, Rubric};
use crate::auto::Witness;

/// Why a vote vector could not be resolved to a class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoteError {
    /// A source named a class index at or beyond the declared class count.
    ///
    /// The taxonomy declares how many classes exist; a vote outside that range is a caller bug,
    /// not a witness to drop quietly.
    ClassOutOfRange {
        /// Index of the source whose vote was out of range.
        source: usize,
        /// The class index it named.
        class: usize,
        /// The declared number of classes it must be below.
        classes: usize,
    },
}

/// One source's fitted reliability, shaped like `statfold::reliability::SourceReliability`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceEstimate {
    /// Estimated `P(this source is right)`.
    pub accuracy: f64,
    /// Witnesses the source labelled when the estimate was fitted. Zero means no estimate.
    pub labelled: u64,
    /// Whether the estimator reached a stationary point on an identifiable sample.
    ///
    /// `false` means the fit hit its iteration cap or a boundary — the label-flipped mode, where
    /// sources planted below chance are reported as better than chance. Such an estimate is
    /// weighted at zero whatever `accuracy` reads.
    pub converged: bool,
}

impl SourceEstimate {
    /// An estimate from an accuracy, its denominator and the estimator's convergence verdict.
    #[must_use]
    pub fn new(accuracy: f64, labelled: u64, converged: bool) -> Self {
        SourceEstimate {
            accuracy,
            labelled,
            converged,
        }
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
    /// The declared class count every vote is bounds-checked against.
    classes: usize,
}

impl SourceWeights {
    /// From per-source accuracy estimates over `classes` classes.
    ///
    /// Total by construction: a non-finite accuracy is read as no better than chance, and every
    /// accuracy is clamped to `[0, 1]` before the skill is taken.
    ///
    /// `classes` is also the bound every vote is checked against by [`Self::consensus`].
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
            classes,
        }
    }

    /// From statfold's fitted estimates: the same skill, but a source with no labels — or one
    /// whose fit did not converge — carries no weight whatever accuracy the estimator reported.
    #[must_use]
    pub fn from_estimates(estimates: &[SourceEstimate], classes: usize) -> Self {
        let measured: Vec<f64> = estimates
            .iter()
            .map(|e| {
                if e.labelled == 0 || !e.converged {
                    0.0
                } else {
                    e.accuracy
                }
            })
            .collect();
        Self::from_accuracy(&measured, classes)
    }

    /// The weight of each source, in source order.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The declared class count votes are bounds-checked against.
    #[must_use]
    pub fn classes(&self) -> usize {
        self.classes
    }

    /// The weighted plurality of one witness's votes: each class scores the sum of the weights of
    /// the sources that named it.
    ///
    /// Ties resolve to the lowest class index, so the result is deterministic. `Ok(None)` when no
    /// source voted, or when every voter has zero weight — that witness carries no supported
    /// class and must not be guessed at.
    ///
    /// `Err(VoteError::ClassOutOfRange)` when any vote names a class at or beyond the declared
    /// class count. The vote is never dropped to make the call succeed.
    ///
    /// A [`SourceWeights::default`] declares no classes, so every vote is out of range: build one
    /// with [`Self::from_accuracy`] or [`Self::from_estimates`].
    pub fn consensus(&self, votes: &[Option<usize>]) -> Result<Option<usize>, VoteError> {
        for (source, vote) in votes.iter().enumerate() {
            if let Some(class) = *vote {
                if class >= self.classes {
                    return Err(VoteError::ClassOutOfRange {
                        source,
                        class,
                        classes: self.classes,
                    });
                }
            }
        }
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
        Ok(best.map(|(class, _)| class))
    }
}

impl Rubric {
    /// Build a rubric from multi-source votes: one witness per text, its class the weighted
    /// consensus of the sources that labelled it.
    ///
    /// `class_names` is the taxonomy's declared classes, indexed like a vote. Texts no source
    /// voted on, or where every voter has zero weight, are dropped rather than defaulted to class
    /// 0 — the guard would otherwise be taught a class nobody named.
    ///
    /// `Err(VoteError::ClassOutOfRange)` when a vote names a class at or beyond the weights'
    /// declared class count (`weights.classes`, bounds-checked for every vote), or when the
    /// resulting consensus class is at or beyond `class_names.len()`. A vote naming a class the
    /// taxonomy does not declare that does not win the plurality is counted in the consensus and
    /// is not refused; the class emitted is always below `class_names.len()`. A witness is never
    /// dropped to make the call succeed.
    pub fn from_sources(
        name: impl Into<String>,
        class_names: &[&str],
        votes: &[(String, Vec<Option<usize>>)],
        weights: &SourceWeights,
    ) -> Result<Self, VoteError> {
        let mut classes: Vec<LabelClass> = class_names
            .iter()
            .map(|n| LabelClass {
                name: (*n).to_string(),
                seeds: Vec::new(),
            })
            .collect();
        for (text, per_source) in votes {
            let Some(class) = weights.consensus(per_source)? else {
                continue;
            };
            if class >= classes.len() {
                let source = per_source
                    .iter()
                    .position(|v| *v == Some(class))
                    .unwrap_or(0);
                return Err(VoteError::ClassOutOfRange {
                    source,
                    class,
                    classes: classes.len(),
                });
            }
            classes[class].seeds.push(text.clone());
        }
        Ok(Rubric {
            name: name.into(),
            classes,
        })
    }
}

/// The witness set of a multi-source corpus under the weights: what [`Rubric::witnesses`] would
/// emit, without a rubric in between.
///
/// `Err(VoteError::ClassOutOfRange)` when a vote names a class at or beyond the weights' declared
/// class count; no witness is emitted for a vote the seam could not resolve.
pub fn witnesses_from_votes(
    votes: &[(String, Vec<Option<usize>>)],
    weights: &SourceWeights,
) -> Result<Vec<Witness>, VoteError> {
    let mut out = Vec::new();
    for (text, per_source) in votes {
        if let Some(class) = weights.consensus(per_source)? {
            out.push(Witness {
                text: text.clone(),
                class,
            });
        }
    }
    Ok(out)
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
        // Total on non-finite input: no panic, no NaN weight. The documented contract is
        // "a non-finite accuracy is read as no better than chance", so both NaN and infinity
        // carry zero weight.
        assert_eq!(
            SourceWeights::from_accuracy(&[f64::NAN, f64::INFINITY], 2).weights(),
            &[0.0, 0.0]
        );
    }

    #[test]
    fn an_unmeasured_source_carries_no_weight() {
        let measured = SourceEstimate::new(0.9, 500, true);
        let unmeasured = SourceEstimate::new(0.7, 0, true);
        let w = SourceWeights::from_estimates(&[measured, unmeasured], 2);
        assert!(w.weights()[0] > 0.0);
        assert_eq!(w.weights()[1], 0.0);
        // Its vote cannot decide a witness on its own.
        assert_eq!(w.consensus(&[Some(0), Some(1)]), Ok(Some(0)));
        assert_eq!(w.consensus(&[None, Some(1)]), Ok(None));
    }

    #[test]
    fn a_non_converged_estimate_carries_no_weight() {
        // A flipped-mode fit reports a below-chance source as better than chance (0.30 planted,
        // 0.71 reported). The seam refuses it whatever the accuracy reads.
        let converged = SourceEstimate::new(0.9, 500, true);
        let flipped = SourceEstimate::new(0.71, 4_000, false);
        let w = SourceWeights::from_estimates(&[converged, flipped], 2);
        assert!(w.weights()[0] > 0.0);
        assert_eq!(w.weights()[1], 0.0);
        // The non-converged source cannot decide a witness the converged one also voted on.
        assert_eq!(w.consensus(&[Some(0), Some(1)]), Ok(Some(0)));
        // Nor on its own.
        assert_eq!(w.consensus(&[None, Some(1)]), Ok(None));
    }

    #[test]
    fn consensus_counts_reliability_not_votes() {
        // Two weak sources say class 0, one strong source says class 1.
        let w = SourceWeights::from_accuracy(&[0.4, 0.4, 0.95], 2);
        assert_eq!(w.consensus(&[Some(0), Some(0), Some(1)]), Ok(Some(1)));
        // Abstentions are not votes.
        assert_eq!(w.consensus(&[Some(0), None, Some(1)]), Ok(Some(1)));
        // Nothing voted, or only zero-weight voters: no class, never a default.
        assert_eq!(w.consensus(&[None, None]), Ok(None));
        assert_eq!(w.consensus(&[Some(0), Some(1)]), Ok(None));
    }

    #[test]
    fn consensus_ties_resolve_to_the_lowest_class() {
        let w = SourceWeights::from_accuracy(&[0.9, 0.9], 3);
        assert_eq!(w.consensus(&[Some(2), Some(1)]), Ok(Some(1)));
    }

    #[test]
    fn an_out_of_range_class_is_an_error_not_a_dropped_vote() {
        let w = SourceWeights::from_accuracy(&[0.9, 0.9], 2);
        // Class 5 does not exist in a two-class taxonomy: the call fails and says which vote.
        assert_eq!(
            w.consensus(&[Some(0), Some(5)]),
            Err(VoteError::ClassOutOfRange {
                source: 1,
                class: 5,
                classes: 2
            })
        );
        // The boundary itself is out of range: `classes == 2` means indices 0 and 1.
        assert_eq!(
            w.consensus(&[Some(2), Some(0)]),
            Err(VoteError::ClassOutOfRange {
                source: 0,
                class: 2,
                classes: 2
            })
        );
        // A default SourceWeights declares no classes at all, so every vote is refused.
        assert_eq!(
            SourceWeights::default().consensus(&[Some(0)]),
            Err(VoteError::ClassOutOfRange {
                source: 0,
                class: 0,
                classes: 0
            })
        );

        // The consumers propagate the error rather than emitting a witness with a bad class.
        let rows = votes(&[&[Some(0), Some(5)]]);
        assert_eq!(
            Rubric::from_sources("t", &["a", "b"], &rows, &w).err(),
            Some(VoteError::ClassOutOfRange {
                source: 1,
                class: 5,
                classes: 2
            })
        );
        assert_eq!(
            witnesses_from_votes(&rows, &w).err(),
            Some(VoteError::ClassOutOfRange {
                source: 1,
                class: 5,
                classes: 2
            })
        );
        assert_eq!(
            Witness::from_source_votes("text 0", &[Some(0), Some(5)], &w).err(),
            Some(VoteError::ClassOutOfRange {
                source: 1,
                class: 5,
                classes: 2
            })
        );
    }

    #[test]
    fn from_sources_rejects_a_class_the_taxonomy_does_not_declare() {
        // The weights allow three classes but the rubric declares two: the mismatch is an error,
        // not a silently discarded seed.
        let w = SourceWeights::from_accuracy(&[0.9, 0.9], 3);
        let rows = votes(&[&[Some(2), Some(2)]]);
        assert_eq!(
            Rubric::from_sources("t", &["a", "b"], &rows, &w).err(),
            Some(VoteError::ClassOutOfRange {
                source: 0,
                class: 2,
                classes: 2
            })
        );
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
        let rubric = Rubric::from_sources("t", &["a", "b"], &rows, &w).expect("all votes in range");
        let witnesses = rubric.witnesses();
        assert_eq!(witnesses.len(), 3);
        assert_eq!(
            witnesses.iter().map(|w| w.class).collect::<Vec<_>>(),
            vec![0, 1, 1]
        );
        assert_eq!(
            witnesses_from_votes(&rows, &w)
                .expect("all votes in range")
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
        let rubric = Rubric::from_sources("t", &["a", "b"], &rows, &w).expect("all votes in range");
        assert!(rubric
            .compile(&crate::auto::DistillConfig::default())
            .is_ok());
    }
}
