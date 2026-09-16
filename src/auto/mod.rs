//! autofold — "Auto: The AGI Compiler" (RightNow-AI/auto, `arxiv.org/abs/2607.04542`) restood in
//! the fold ecosystem, with its distillation model swapped for `boostfold`'s own GBM.
//!
//! Auto's pipeline has three separable roles this crate keeps separate on purpose:
//! 1. **The admission guard** (`crate::Guard`) — a distribution-free, exchangeability-
//!    conditional coverage test over a trigram-Jaccard distance. NOT touched here: swapping a
//!    learned model in for that test would silently drop the coverage guarantee (a GBM's output
//!    is a probability, not a calibrated nonconformity score). Class-agnostic by construction — a
//!    3-class ticket router calibrates the exact same way a binary drift-guard does.
//! 2. **The distillation model** — Auto's own choice is a sklearn decision tree / small MLP over
//!    hashed-trigram-bucket features (its ADR-0009 featurizer, reproduced verbatim below). THIS
//!    is where "offload the LLM's job to a GBM" lands: `boostfold`'s already-proven, already-
//!    measured `Loss::Logistic` engine plays that role instead, one-vs-rest across however many
//!    classes the witness set names (Auto's own flagship task, ticket-triage, is 3-class:
//!    billing/bug/feature — this crate is no longer binary-only, matching that shape).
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

use crate::boost::{
    apply_quantile_edges, bin_dataset_parallel, fit_quantile_edges, train_gbm, GbmModel, Loss,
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
pub mod select;
pub mod sft_curate;
pub mod switchyard;
pub mod synth;
pub mod template;
pub mod trace;
pub mod transcript;
pub mod tune;
pub mod witness;

pub use dual::{ConsensusVerdict, DualConfig, DualEngine, OrderReaders};

/// One recorded observation: the request/response text and which of `n_classes` outcomes the
/// reference (an LLM call, a human reaction, whatever recorded it) resolved to — Auto's
/// `trace.md` span, narrowed to what a distillation model needs. Binary tasks (the drift-guard   CITATION-EXEMPT: Auto's own spec, a tree outside `fold`
/// demo) are just `n_classes == 2`; Auto's own flagship ticket-triage task is `n_classes == 3`.
pub struct Witness {
    pub text: String,
    pub class: usize,
}

/// Hyperparameters for both the featurizer and the GBM — all the values this crate used to
/// hardcode, now declared once and overridable, matching Auto's own "the contract declares the
/// budgets/thresholds, the mechanism doesn't bake them in" discipline.
#[derive(Clone, Debug)]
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

/// A distilled unit: the calibrated guard plus one GBM per class (one-vs-rest), built from the
/// SAME witness set in one pass — the guard reads the witnesses' sketches, the classifiers read
/// their hashed-trigram features; neither is a fresh re-derivation of the other.
#[derive(Debug)]
pub struct AutoUnit {
    guard: Guard,
    classifiers: Vec<GbmModel>, // index = class id
    edges: Vec<Vec<f64>>,
    n_buckets: usize,
    /// `Some(accuracy)` if a holdout check ran and passed; `None` if `holdout_frac == 0.0`.
    holdout_accuracy: Option<f64>,
}

/// The runtime decision Auto's own tiered runtime makes, restood: never both admit-and-deopt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Decision {
    /// The guard tripped: this request wasn't close enough to any witness. Fall back to the real
    /// agent/LLM — this crate never guesses here, by construction.
    Deopt,
    /// The guard admitted: read the distilled GBM instead of calling the LLM — the argmax class
    /// over one-vs-rest probabilities, carrying that class's own calibrated probability.
    FastPath { class: usize, proba: f64 },
}

/// Train one one-vs-rest GBM per class plus its shared quantile-bin edges, and return per-witness
/// class predictions for a holdout-accuracy check — the one training routine both the gate-check
/// pass and the final full-data pass call, so they can never silently diverge in method.
fn train_one_vs_rest(
    witnesses: &[&Witness],
    n_classes: usize,
    cfg: &DistillConfig,
) -> (Vec<GbmModel>, Vec<Vec<f64>>) {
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

    let classifiers: Vec<GbmModel> = (0..n_classes)
        .map(|c| {
            let labels: Vec<f64> = witnesses.iter().map(|w| f64::from(w.class == c)).collect();
            train_gbm(
                &bins,
                &labels,
                cfg.n_bins,
                1.0,
                0.0,
                cfg.max_depth,
                1,
                cfg.n_rounds,
                cfg.learning_rate,
                Loss::Logistic,
            )
        })
        .collect();

    (classifiers, edges)
}

fn predict_class(
    classifiers: &[GbmModel],
    edges: &[Vec<f64>],
    text: &str,
    n_buckets: usize,
) -> (usize, f64) {
    let feat = featurize(text, n_buckets);
    let row_bins: Vec<u32> = (0..n_buckets)
        .map(|j| apply_quantile_edges(&[feat[j]], &edges[j])[0])
        .collect();
    classifiers
        .iter()
        .enumerate()
        .map(|(c, m)| (c, m.predict_proba_row(&row_bins)))
        .max_by(|a, b| a.1.partial_cmp(&b.1).expect("probabilities are never NaN"))
        .expect("classifiers is never empty when this is called")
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
            let (classifiers, edges) = train_one_vs_rest(&fit_refs, n_classes, cfg);
            let correct = held_set
                .iter()
                .filter(|w| {
                    predict_class(&classifiers, &edges, &w.text, cfg.n_buckets).0 == w.class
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
        let (classifiers, edges) = train_one_vs_rest(&all_refs, n_classes, cfg);

        Ok(AutoUnit {
            guard,
            classifiers,
            edges,
            n_buckets: cfg.n_buckets,
            holdout_accuracy,
        })
    }

    /// The request-time decision: admit-then-read, or trip-then-deopt, never a blend of both.
    #[must_use]
    pub fn decide(&self, text: &str) -> Decision {
        if !self.guard.admits(&Sketch::of(text)) {
            return Decision::Deopt;
        }
        let (class, proba) = predict_class(&self.classifiers, &self.edges, text, self.n_buckets);
        Decision::FastPath { class, proba }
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
        self.classifiers.len()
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

        out.extend_from_slice(&(self.classifiers.len() as u32).to_le_bytes());
        for c in &self.classifiers {
            let cb = c.to_bytes();
            out.extend_from_slice(&(cb.len() as u32).to_le_bytes());
            out.extend_from_slice(&cb);
        }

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

        let n_classifiers = read_u32(bytes, &mut pos)? as usize;
        let mut classifiers = Vec::with_capacity(n_classifiers);
        for _ in 0..n_classifiers {
            let clen = read_u32(bytes, &mut pos)? as usize;
            if pos + clen > bytes.len() {
                return Err("AutoUnit::from_bytes: truncated classifier bytes".to_string());
            }
            classifiers.push(GbmModel::from_bytes(&bytes[pos..pos + clen])?);
            pos += clen;
        }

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
            classifiers,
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
        }
        match unit.decide("please track my order 9981 for me") {
            Decision::FastPath { class, .. } => assert_eq!(
                class, 0,
                "a tracking-shaped request should route to class 0"
            ),
            Decision::Deopt => {
                panic!("a near-paraphrase of witnessed tracking requests should be admitted")
            }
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
        }
        match unit.decide("the settings page throws an error and crashes") {
            Decision::FastPath { class, .. } => assert_eq!(class, 1, "bug-shaped -> class 1"),
            Decision::Deopt => panic!("a bug paraphrase should admit"),
        }
        match unit.decide("could you add support for dark mode please") {
            Decision::FastPath { class, .. } => assert_eq!(class, 2, "feature-shaped -> class 2"),
            Decision::Deopt => panic!("a feature paraphrase should admit"),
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
