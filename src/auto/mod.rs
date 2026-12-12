//! autofold — "Auto: The AGI Compiler" (RightNow-AI/auto, `arxiv.org/abs/2607.04542`) restood in
//! the fold ecosystem, with its distillation model swapped for `boost`'s own GBM.
//!
//! Auto's pipeline has three separable roles this crate keeps separate on purpose:
//! 1. **The admission guard** (`crate::Guard`) — a distribution-free, exchangeability-
//!    conditional coverage test over a trigram-Jaccard distance. NOT touched here: swapping a
//!    learned model in for that test would silently drop the coverage guarantee (a GBM's output
//!    is a probability, not a calibrated nonconformity score). Class-agnostic by construction — a
//!    3-class ticket router calibrates the exact same way a binary drift-guard does.
//! 2. **The distillation model** — Auto's own choice is a sklearn decision tree / small MLP over
//!    hashed-trigram-bucket features (its ADR-0009 featurizer, reproduced verbatim below). THIS
//!    is where "offload the LLM's job to a GBM" lands: `boost`'s joint K-class softmax engine
//!    (`train_gbm_multiclass`/[`MulticlassGbmModel`]) plays that role instead, across however many
//!    classes the witness set names (Auto's own flagship task, ticket-triage, is 3-class:
//!    billing/bug/feature — this crate is no longer binary-only, matching that shape). A joint
//!    softmax over one shared set of per-round trees, not independent one-vs-rest binary GBMs —
//!    the per-class outputs come from ONE distribution that sums to 1 by construction
//!    ([`crate::boost::MulticlassGbmModel::predict_proba_row`]'s softmax), which one-vs-rest's
//!    independent binary probabilities never guaranteed.
//! 3. **The judge role** (Auto's ADR-0021 judged differential) is the SAME slot as (2): a
//!    classifier predicting "accept" from witnessed (divergent-pair, accept/reject) observations.
//!
//! **What this restanding does that Auto's own spec does NOT yet do (a real gap, named in its own
//! docs as "M1... exit code 2 = honest refusal below an accuracy floor" for the distillation
//! trainer subprocess, but not wired as a first-class part of the library's own `distill` call):**
//! [`AutoUnit::distill`] takes a `holdout_frac` and refuses — returns
//! [`DistillError::BelowAccuracyFloor`], never a silently-worse `AutoUnit` — when generalization
//! measured on a held-back split falls below the declared floor, mirroring Auto's own honest-
//! refusal discipline (spec/distillation.md's "holdout accuracy is provenance, never acceptance")
//! but making the CALLER'S declared floor the actual gate on whether an `AutoUnit` exists at all.
//!
//! The decision at request time is: **guard trips -> deopt (fall back to the real agent/LLM,
//! never guessed here); guard admits -> read the distilled GBM (argmax over one-vs-rest
//! probabilities)**, never both, and the GBM is never asked to cover a request the guard didn't
//! already vouch for.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::boost::{
    apply_quantile_edges, bin_dataset_parallel, fit_quantile_edges, train_gbm_multiclass,
    MulticlassGbmModel,
};
use guard::{fnv1a32, Guard, Sketch};

pub mod action;
pub mod artifact;
pub mod contract;
pub mod derive;
pub mod dual;
pub mod episode;
pub mod flow;
pub mod guard;
pub mod interpose;
pub mod label;
pub mod ledger;
pub mod preference;
pub mod pretrain_curate;
pub mod ratchet;
/// Closes `sft_curate`'s own "no gradient path" design note into an actual recursive loop —
/// curate, fold in via `train::evolve::Evolver`, measure, curate the next round against the
/// updated model. See the module doc for why this wasn't just "run `sft_curate` twice".
pub mod recursive_sft;
pub mod resolve;
pub mod route;
pub mod scorecard;
pub mod search;
pub mod select;
pub mod sft_curate;
pub mod source;
pub mod switchyard;
pub mod synth;
pub mod template;
pub mod trace;
pub mod transcript;
pub mod tune;
pub mod witness;

pub use dual::{ConsensusVerdict, DualConfig, DualEngine, OrderReaders};
pub use source::{witnesses_from_votes, SourceEstimate, SourceWeights, VoteError};

/// One recorded observation: the request/response text and which of `n_classes` outcomes the
/// reference (an LLM call, a human reaction, whatever recorded it) resolved to — Auto's
/// `trace.md` span, narrowed to what a distillation model needs. Binary tasks (the drift-guard   CITATION-EXEMPT: Auto's own spec, a tree outside `fold`
/// demo) are just `n_classes == 2`; Auto's own flagship ticket-triage task is `n_classes == 3`.
pub struct Witness {
    pub text: String,
    pub class: usize,
}

impl Witness {
    /// Build a witness from several sources' votes on one text, each source counted at its
    /// estimated reliability ([`SourceWeights`]).
    ///
    /// `Ok(None)` when no weighted source voted. `Err(VoteError::ClassOutOfRange)` when a vote
    /// names a class at or beyond the weights' declared class count — a witness is never emitted
    /// carrying a class index the rest of `auto` cannot index by.
    pub fn from_source_votes(
        text: impl Into<String>,
        votes: &[Option<usize>],
        weights: &SourceWeights,
    ) -> Result<Option<Self>, VoteError> {
        weights.consensus(votes).map(|class| {
            class.map(|class| Witness {
                text: text.into(),
                class,
            })
        })
    }
}

/// Hyperparameters for both the featurizer and the GBM — all the values this crate used to
/// hardcode, now declared once and overridable, matching Auto's own "the contract declares the
/// budgets/thresholds, the mechanism doesn't bake them in" discipline.
#[derive(Clone, Debug, PartialEq)]
pub struct DistillConfig {
    /// Split-conformal guard alpha, in thousandths (Auto's default `100` = alpha 0.1).
    pub alpha_milli: u32,
    /// Hashed-trigram feature-space bucket count (Auto's ADR-0009 featurizer).
    pub n_buckets: usize,
    /// GBM quantile-bin count per feature.
    pub n_bins: u32,
    /// GBM max tree depth.
    pub max_depth: u32,
    /// GBM boosting rounds.
    pub n_rounds: u32,
    /// GBM learning rate.
    pub learning_rate: f64,
    /// Fraction of witnesses held back to measure generalization before accepting the distilled
    /// unit; `0.0` disables the check entirely (Auto's own escape hatch, its CLI's `--holdout 0`
    /// — "generalization at n=60 on real-LLM labels measurably fails; the guard + ratchet are the
    /// coverage story" is Auto's own paper's honest reason to reach for it).
    pub holdout_frac: f64,
    /// The accuracy floor the holdout split must clear for [`AutoUnit::distill`] to succeed.
    /// Ignored when `holdout_frac == 0.0`.
    pub min_holdout_accuracy: f64,
}

impl Default for DistillConfig {
    fn default() -> Self {
        DistillConfig {
            alpha_milli: 100,
            n_buckets: 64,
            n_bins: 16,
            max_depth: 3,
            n_rounds: 100,
            learning_rate: 0.1,
            holdout_frac: 0.0,
            min_holdout_accuracy: 0.0,
        }
    }
}

/// Word-unigram (bag-of-words) featurizer, `guard::words`/`Sketch::of`'s own tokenization —
/// not Auto's original ADR-0009 char-trigram bucketing, and not word-bigrams either; see
/// `guard::Sketch`'s doc for the measured reason both moved together and why bigrams were tried
/// and dropped. `hash % n_buckets`, occurrence COUNT as the feature value (not a 0/1 presence bit
/// — a repeated word is a stronger signal). The SAME hash AND the same tokenization
/// `guard::Sketch` uses, so a witness's guard membership and its GBM features are readings
/// of the one fingerprint, not two.
#[must_use]
pub fn featurize(text: &str, n_buckets: usize) -> Vec<f64> {
    let mut counts = vec![0.0f64; n_buckets];
    for w in guard::words(text) {
        counts[(fnv1a32(w.as_bytes()) as usize) % n_buckets] += 1.0;
    }
    counts
}

/// Where [`AutoUnit::distill`] cuts a witness set into fit and holdout portions: everything before
/// the returned index is fitted on, everything from it is held back.
///
/// Public, and used by both `distill` and [`crate::auto::label::majority_baseline`], so a baseline
/// is scored on the *identical* split rather than on a re-derivation of the formula that could
/// drift from it. The split is **positional, not shuffled** — see
/// [`crate::auto::label::Rubric::witnesses`] for why that makes witness ORDER a correctness
/// concern rather than a cosmetic one.
///
/// Callers reach this only with `n >= 2`; `distill` returns [`DistillError::FewerThanTwoClasses`]
/// for a single witness before any split is attempted.
#[must_use]
pub fn holdout_cut(n: usize, holdout_frac: f64) -> usize {
    let cut = ((n as f64) * (1.0 - holdout_frac)).floor() as usize;
    cut.clamp(1, n.saturating_sub(1).max(1))
}

/// Why [`AutoUnit::distill`] refused to produce a unit — an honest refusal, not a worse artifact.
#[derive(Debug, Clone, PartialEq)]
pub enum DistillError {
    /// No witnesses at all.
    NoWitnesses,
    /// Fewer than two distinct classes named across the witness set — nothing to discriminate.
    FewerThanTwoClasses,
    /// Held-back generalization accuracy fell below the declared floor.
    BelowAccuracyFloor {
        measured: f64,
        required: f64,
        holdout_n: usize,
    },
    /// [`AutoUnit::from_bytes`] read a malformed or truncated buffer.
    Corrupt(String),
}

/// A distilled unit: the calibrated guard plus one joint K-class softmax GBM, built from the SAME
/// witness set in one pass — the guard reads the witnesses' sketches, the model reads their
/// hashed-trigram features; neither is a fresh re-derivation of the other.
#[derive(Debug)]
pub struct AutoUnit {
    guard: Guard,
    model: MulticlassGbmModel,
    edges: Vec<Vec<f64>>,
    n_buckets: usize,
    /// `Some(accuracy)` if a holdout check ran and passed; `None` if `holdout_frac == 0.0`.
    holdout_accuracy: Option<f64>,
}

/// The runtime decision Auto's own tiered runtime makes, restood: never both admit-and-deopt.
/// [`Decision::FastPath`] is this crate's original Choice-shaped read (argmax only); [`Decision::Score`]
/// and [`Decision::Noul`] are TypeSafe's other two System One primitives read off the SAME
/// underlying distribution (`TYPESAFE-API.md` §2) — see [`AutoUnit::decide_score`]/
/// [`AutoUnit::decide_noul`]. Not `Copy` (Score/Noul carry a `Vec<f64>`); every existing
/// `Decision::FastPath`/`Decision::Deopt` call site already consumes the value once per match, so
/// this cost nothing at existing call sites.
#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    /// The guard tripped: this request wasn't close enough to any witness. Fall back to the real
    /// agent/LLM — this crate never guesses here, by construction.
    Deopt,
    /// The guard admitted: read the distilled model instead of calling the LLM — the argmax class
    /// over the joint softmax distribution, carrying that class's own calibrated probability.
    FastPath { class: usize, proba: f64 },
    /// TypeSafe's Score primitive (`TYPESAFE-API.md` §2.2): class index IS the ordered level
    /// number, `score = Σ level × P(level)`, `confidence` derived from the distribution's shape.
    Score {
        score: f64,
        probabilities: Vec<f64>,
        confidence: f64,
    },
    /// TypeSafe's Noul primitive (`TYPESAFE-API.md` §2.3): the single probability of the "yes"
    /// class (class `1`) in a strictly two-class unit. No `confidence` field, matching TypeSafe's
    /// own rationale — a two-outcome distribution is already fully described by one number.
    Noul { noul: f64 },
}

/// TypeSafe leaves `confidence`'s exact formula undefined by design — "a convenient measure that
/// fits most use-cases... you are not locked into their definition" (`TYPESAFE-API.md` §4). This
/// crate's choice: one minus Shannon entropy normalized by its max (`ln(n_classes)`), so a fully
/// concentrated distribution reads `1.0` and a uniform one reads `0.0` — a direct implementation
/// of TypeSafe's own "concentrated = confident, spread = uncertain" description, and (unlike
/// TypeSafe's undisclosed formula) independently checkable from `probabilities` alone.
#[must_use]
fn confidence_from(probabilities: &[f64]) -> f64 {
    let n = probabilities.len();
    if n < 2 {
        return 1.0;
    }
    let entropy: f64 = probabilities
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.ln())
        .sum();
    (1.0 - entropy / (n as f64).ln()).clamp(0.0, 1.0)
}

/// Train the joint K-class softmax GBM plus its shared quantile-bin edges, and return per-witness
/// class predictions for a holdout-accuracy check — the one training routine both the gate-check
/// pass and the final full-data pass call, so they can never silently diverge in method.
fn train_multiclass(
    witnesses: &[&Witness],
    n_classes: usize,
    cfg: &DistillConfig,
) -> (MulticlassGbmModel, Vec<Vec<f64>>) {
    let feats: Vec<Vec<f64>> = witnesses
        .iter()
        .map(|w| featurize(&w.text, cfg.n_buckets))
        .collect();
    let n = feats.len();
    let cols: Vec<Vec<f64>> = (0..cfg.n_buckets)
        .map(|j| (0..n).map(|i| feats[i][j]).collect())
        .collect();
    let edges: Vec<Vec<f64>> = cols
        .iter()
        .map(|c| fit_quantile_edges(c, cfg.n_bins))
        .collect();
    let bins = bin_dataset_parallel(&cols, cfg.n_bins);
    let y_class: Vec<u32> = witnesses.iter().map(|w| w.class as u32).collect();

    let model = train_gbm_multiclass(
        &bins,
        &y_class,
        n_classes,
        cfg.n_bins,
        1.0,
        0.0,
        cfg.max_depth,
        1,
        cfg.n_rounds,
        cfg.learning_rate,
    );

    (model, edges)
}

/// The full per-class probability map for one row — the shape TypeSafe's Choice/Score primitives
/// require (`TYPESAFE-API.md` §2.1/§2.2: "every option → probability; sums to 1"), which the
/// original one-vs-rest argmax-only read discarded.
fn predict_probs(
    model: &MulticlassGbmModel,
    edges: &[Vec<f64>],
    text: &str,
    n_buckets: usize,
) -> Vec<f64> {
    let feat = featurize(text, n_buckets);
    let row_bins: Vec<u32> = (0..n_buckets)
        .map(|j| apply_quantile_edges(&[feat[j]], &edges[j])[0])
        .collect();
    model.predict_proba_row(&row_bins)
}

fn argmax(probabilities: &[f64]) -> (usize, f64) {
    probabilities
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(&b.1).expect("probabilities are never NaN"))
        .expect("probabilities is never empty when this is called")
}

impl AutoUnit {
    /// Distill a witness set under `cfg`. Fails closed per [`DistillError`] rather than ever
    /// returning a unit whose measured generalization is worse than the caller declared
    /// acceptable — Auto's own "holdout accuracy is provenance, never acceptance" made into an
    /// actual gate on whether the value exists.
    pub fn distill(witnesses: &[Witness], cfg: &DistillConfig) -> Result<Self, DistillError> {
        if witnesses.is_empty() {
            return Err(DistillError::NoWitnesses);
        }
        let n_classes = witnesses.iter().map(|w| w.class).max().unwrap_or(0) + 1;
        if witnesses
            .iter()
            .map(|w| w.class)
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            < 2
        {
            return Err(DistillError::FewerThanTwoClasses);
        }

        let holdout_accuracy = if cfg.holdout_frac > 0.0 {
            let cut = holdout_cut(witnesses.len(), cfg.holdout_frac);
            let (fit_set, held_set) = witnesses.split_at(cut);
            let fit_refs: Vec<&Witness> = fit_set.iter().collect();
            let (model, edges) = train_multiclass(&fit_refs, n_classes, cfg);
            let correct = held_set
                .iter()
                .filter(|w| {
                    argmax(&predict_probs(&model, &edges, &w.text, cfg.n_buckets)).0 == w.class
                })
                .count();
            let measured = correct as f64 / held_set.len() as f64;
            if measured < cfg.min_holdout_accuracy {
                return Err(DistillError::BelowAccuracyFloor {
                    measured,
                    required: cfg.min_holdout_accuracy,
                    holdout_n: held_set.len(),
                });
            }
            Some(measured)
        } else {
            None
        };

        // The gate passed (or was skipped) — train the deployed model on every witness, matching
        // Auto's own two-phase shape: the holdout split checks generalization, the shipped
        // artifact still uses all recorded evidence.
        let sketches: Vec<Sketch> = witnesses.iter().map(|w| Sketch::of(&w.text)).collect();
        let guard = Guard::calibrate(sketches, cfg.alpha_milli);
        let all_refs: Vec<&Witness> = witnesses.iter().collect();
        let (model, edges) = train_multiclass(&all_refs, n_classes, cfg);

        Ok(AutoUnit {
            guard,
            model,
            edges,
            n_buckets: cfg.n_buckets,
            holdout_accuracy,
        })
    }

    /// The request-time decision: admit-then-read, or trip-then-deopt, never a blend of both.
    /// TypeSafe's Choice-shaped read (argmax only) — see [`Self::probabilities`] for the full map,
    /// or [`Self::decide_score`]/[`Self::decide_noul`] for the other two System One primitives.
    #[must_use]
    pub fn decide(&self, text: &str) -> Decision {
        let Some(probabilities) = self.probabilities(text) else {
            return Decision::Deopt;
        };
        let (class, proba) = argmax(&probabilities);
        Decision::FastPath { class, proba }
    }

    /// The full per-class probability map — TypeSafe's Choice/Score primitives' "every option →
    /// probability; sums to 1" shape (`TYPESAFE-API.md` §2.1/§2.2), which [`Self::decide`]'s
    /// argmax-only [`Decision::FastPath`] discards. `None` when the guard trips — never a guessed
    /// distribution for a request the guard didn't vouch for.
    #[must_use]
    pub fn probabilities(&self, text: &str) -> Option<Vec<f64>> {
        if !self.guard.admits(&Sketch::of(text)) {
            return None;
        }
        Some(predict_probs(
            &self.model,
            &self.edges,
            text,
            self.n_buckets,
        ))
    }

    /// TypeSafe's Score primitive (`TYPESAFE-API.md` §2.2): treats the class index as an ordered
    /// level number and reads `score = Σ level × P(level)` off the SAME distribution `decide`
    /// uses — only sensible when witness classes were assigned in low→high order. `None` when the
    /// guard trips.
    #[must_use]
    pub fn decide_score(&self, text: &str) -> Option<Decision> {
        let probabilities = self.probabilities(text)?;
        let score = probabilities
            .iter()
            .enumerate()
            .map(|(level, &p)| level as f64 * p)
            .sum();
        let confidence = confidence_from(&probabilities);
        Some(Decision::Score {
            score,
            probabilities,
            confidence,
        })
    }

    /// TypeSafe's Noul primitive (`TYPESAFE-API.md` §2.3): the single "yes" (class `1`)
    /// probability. `None` when the guard trips, OR when this unit wasn't distilled on exactly
    /// two classes — Noul is a genuinely binary read, not a >2-class distribution collapsed down.
    #[must_use]
    pub fn decide_noul(&self, text: &str) -> Option<Decision> {
        if self.n_classes() != 2 {
            return None;
        }
        let probabilities = self.probabilities(text)?;
        Some(Decision::Noul {
            noul: probabilities[1],
        })
    }

    #[must_use]
    pub fn guard(&self) -> &Guard {
        &self.guard
    }

    /// The holdout accuracy measured during distillation, if a holdout check ran.
    #[must_use]
    pub fn holdout_accuracy(&self) -> Option<f64> {
        self.holdout_accuracy
    }

    #[must_use]
    pub fn n_classes(&self) -> usize {
        self.model.trees.len()
    }

    /// Hand-rolled serialization (no serde): the whole unit is data (guard witnesses, GBM trees,
    /// quantile-bin edges) — no code, so this IS the portable form; see [`crate::auto::artifact`] for
    /// the content-addressed wrapper around it.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let guard_bytes = self.guard.to_bytes();
        out.extend_from_slice(&(guard_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&guard_bytes);

        let model_bytes = self.model.to_bytes();
        out.extend_from_slice(&(model_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&model_bytes);

        out.extend_from_slice(&(self.edges.len() as u32).to_le_bytes());
        for col in &self.edges {
            out.extend_from_slice(&(col.len() as u32).to_le_bytes());
            for v in col {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }

        out.extend_from_slice(&(self.n_buckets as u32).to_le_bytes());
        match self.holdout_accuracy {
            Some(acc) => {
                out.push(1);
                out.extend_from_slice(&acc.to_le_bytes());
            }
            None => out.push(0),
        }
        out
    }

    /// Read an [`AutoUnit`] written by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DistillError> {
        Self::from_bytes_inner(bytes).map_err(DistillError::Corrupt)
    }

    fn from_bytes_inner(bytes: &[u8]) -> Result<Self, String> {
        let mut pos = 0usize;
        let read_u32 = |bytes: &[u8], pos: &mut usize| -> Result<u32, String> {
            if *pos + 4 > bytes.len() {
                return Err("AutoUnit::from_bytes: truncated u32".to_string());
            }
            let v = u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Ok(v)
        };

        let guard_len = read_u32(bytes, &mut pos)? as usize;
        if pos + guard_len > bytes.len() {
            return Err("AutoUnit::from_bytes: truncated guard bytes".to_string());
        }
        let guard = Guard::from_bytes(&bytes[pos..pos + guard_len])?;
        pos += guard_len;

        let model_len = read_u32(bytes, &mut pos)? as usize;
        if pos + model_len > bytes.len() {
            return Err("AutoUnit::from_bytes: truncated model bytes".to_string());
        }
        let model = MulticlassGbmModel::from_bytes(&bytes[pos..pos + model_len])?;
        pos += model_len;

        let n_edge_cols = read_u32(bytes, &mut pos)? as usize;
        let mut edges = Vec::with_capacity(n_edge_cols);
        for _ in 0..n_edge_cols {
            let n_vals = read_u32(bytes, &mut pos)? as usize;
            let mut col = Vec::with_capacity(n_vals);
            for _ in 0..n_vals {
                if pos + 8 > bytes.len() {
                    return Err("AutoUnit::from_bytes: truncated edge value".to_string());
                }
                col.push(f64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()));
                pos += 8;
            }
            edges.push(col);
        }

        let n_buckets = read_u32(bytes, &mut pos)? as usize;
        if pos >= bytes.len() {
            return Err("AutoUnit::from_bytes: missing holdout_accuracy flag".to_string());
        }
        let has_holdout = bytes[pos] != 0;
        pos += 1;
        let holdout_accuracy = if has_holdout {
            if pos + 8 > bytes.len() {
                return Err("AutoUnit::from_bytes: truncated holdout_accuracy value".to_string());
            }
            Some(f64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()))
        } else {
            None
        };

        Ok(AutoUnit {
            guard,
            model,
            edges,
            n_buckets,
            holdout_accuracy,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A realistic tool-routing witness set: "is this a refund request" (a discrete agent
    /// decision an LLM would otherwise be re-asked to make on every near-identical phrasing).
    /// Binary here (class 1 = refund, class 0 = tracking) — n_classes == 2 exercises the
    /// one-vs-rest machinery on the smallest nontrivial case.
    fn refund_witnesses() -> Vec<Witness> {
        vec![
            Witness {
                text: "I would like a refund for order 1029".into(),
                class: 1,
            },
            Witness {
                text: "please refund my purchase, order 5521".into(),
                class: 1,
            },
            Witness {
                text: "can I get my money back for order 88".into(),
                class: 1,
            },
            Witness {
                text: "refund request for order number 771".into(),
                class: 1,
            },
            Witness {
                text: "I want a refund on order 42".into(),
                class: 1,
            },
            Witness {
                text: "what is the status of my order 1029".into(),
                class: 0,
            },
            Witness {
                text: "when will order 5521 ship".into(),
                class: 0,
            },
            Witness {
                text: "can you track order 88 for me".into(),
                class: 0,
            },
            Witness {
                text: "update the shipping address for order 771".into(),
                class: 0,
            },
            Witness {
                text: "what items are in order 42".into(),
                class: 0,
            },
        ]
    }

    /// Auto's own flagship shape: a 3-class ticket router (billing/bug/feature), proving this
    /// crate is no longer binary-only.
    fn ticket_witnesses() -> Vec<Witness> {
        const BILLING: usize = 0;
        const BUG: usize = 1;
        const FEATURE: usize = 2;
        vec![
            Witness {
                text: "why was I charged twice for my subscription this month".into(),
                class: BILLING,
            },
            Witness {
                text: "my invoice shows the wrong amount, please fix billing".into(),
                class: BILLING,
            },
            Witness {
                text: "I want a refund on my last payment, overcharged".into(),
                class: BILLING,
            },
            Witness {
                text: "the credit card on file is being billed incorrectly".into(),
                class: BILLING,
            },
            Witness {
                text: "the app crashes every time I open the settings page".into(),
                class: BUG,
            },
            Witness {
                text: "clicking save throws an error and loses my changes".into(),
                class: BUG,
            },
            Witness {
                text: "the page is completely broken on mobile, nothing loads".into(),
                class: BUG,
            },
            Witness {
                text: "getting a 500 error whenever I try to upload a file".into(),
                class: BUG,
            },
            Witness {
                text: "it would be great if you added dark mode support".into(),
                class: FEATURE,
            },
            Witness {
                text: "please add the ability to export data as CSV".into(),
                class: FEATURE,
            },
            Witness {
                text: "can you add a keyboard shortcut for search".into(),
                class: FEATURE,
            },
            Witness {
                text: "requesting support for two factor authentication".into(),
                class: FEATURE,
            },
        ]
    }

    #[test]
    fn near_paraphrase_of_a_witnessed_family_admits_and_predicts_correctly() {
        let unit = AutoUnit::distill(
            &refund_witnesses(),
            &DistillConfig {
                alpha_milli: 200,
                ..Default::default()
            },
        )
        .unwrap();
        match unit.decide("I need a refund for order 9981") {
            Decision::FastPath { class, .. } => {
                assert_eq!(class, 1, "a refund-shaped request should route to class 1")
            }
            Decision::Deopt => {
                panic!("a near-paraphrase of witnessed refund requests should be admitted")
            }
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!("decide() only"),
        }
        match unit.decide("please track my order 9981 for me") {
            Decision::FastPath { class, .. } => assert_eq!(
                class, 0,
                "a tracking-shaped request should route to class 0"
            ),
            Decision::Deopt => {
                panic!("a near-paraphrase of witnessed tracking requests should be admitted")
            }
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!("decide() only"),
        }
    }

    #[test]
    fn genuinely_novel_request_trips_the_guard_not_guessed_by_the_gbm() {
        let unit = AutoUnit::distill(&refund_witnesses(), &DistillConfig::default()).unwrap();
        let d = unit.decide("I forgot my password, please help me reset my account credentials");
        assert_eq!(
            d,
            Decision::Deopt,
            "an out-of-family request must deopt, never be guessed"
        );
    }

    #[test]
    fn empty_witness_set_refuses_rather_than_producing_a_useless_unit() {
        assert_eq!(
            AutoUnit::distill(&[], &DistillConfig::default()).unwrap_err(),
            DistillError::NoWitnesses
        );
    }

    #[test]
    fn single_class_witness_set_refuses() {
        let w = vec![
            Witness {
                text: "always the same thing".into(),
                class: 0,
            },
            Witness {
                text: "still the same thing".into(),
                class: 0,
            },
        ];
        assert_eq!(
            AutoUnit::distill(&w, &DistillConfig::default()).unwrap_err(),
            DistillError::FewerThanTwoClasses
        );
    }

    #[test]
    fn three_class_ticket_routing_works() {
        let unit = AutoUnit::distill(&ticket_witnesses(), &DistillConfig::default()).unwrap();
        assert_eq!(unit.n_classes(), 3);
        match unit.decide("I got double charged on my card, why?") {
            Decision::FastPath { class, .. } => assert_eq!(class, 0, "billing-shaped -> class 0"),
            Decision::Deopt => panic!("a billing paraphrase should admit"),
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!("decide() only"),
        }
        match unit.decide("the settings page throws an error and crashes") {
            Decision::FastPath { class, .. } => assert_eq!(class, 1, "bug-shaped -> class 1"),
            Decision::Deopt => panic!("a bug paraphrase should admit"),
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!("decide() only"),
        }
        match unit.decide("could you add support for dark mode please") {
            Decision::FastPath { class, .. } => assert_eq!(class, 2, "feature-shaped -> class 2"),
            Decision::Deopt => panic!("a feature paraphrase should admit"),
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!("decide() only"),
        }
    }

    #[test]
    fn holdout_gate_refuses_when_floor_is_unreachable() {
        // An impossibly strict floor (100% on a held-back split of a tiny, noisy-by-construction
        // witness set) must refuse rather than silently ship a unit that doesn't clear it.
        let cfg = DistillConfig {
            holdout_frac: 0.5,
            min_holdout_accuracy: 1.01,
            ..Default::default()
        };
        let err = AutoUnit::distill(&refund_witnesses(), &cfg).unwrap_err();
        assert!(matches!(err, DistillError::BelowAccuracyFloor { .. }));
    }

    #[test]
    fn holdout_gate_passes_and_reports_accuracy_when_floor_is_reasonable() {
        let cfg = DistillConfig {
            holdout_frac: 0.3,
            min_holdout_accuracy: 0.0,
            ..Default::default()
        };
        let unit = AutoUnit::distill(&ticket_witnesses(), &cfg).unwrap();
        assert!(unit.holdout_accuracy().is_some());
    }
}
