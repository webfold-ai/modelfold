//! Preference-pair curation — the RLHF/RLAIF/DPO stage of a labeling pipeline, built entirely on
//! [`DualEngine`]'s existing per-class CountLM machinery (`dual.rs`'s `class_bpb_gap`, the same
//! bpb-delta [`DualEngine::accumulate`]/`countlm_argmin` already compute inline, exposed for a
//! two-class read). No new distillation mechanism: class 0 is "chosen-style" text, class 1 is
//! "rejected-style" text, and [`DualEngine::decide`]'s existing Certain/Flagged/Deopt split IS
//! the judge.
//!
//! What this replaces, and how: mainstream RLHF pipelines train a reward model (or use DPO's
//! implicit reward via gradient fine-tuning) to score chosen vs rejected. That path is forbidden
//! here by `AGENTS.md`'s SEED-2 and FACE-2 — no gradient descent through a loss, no trained
//! primary lift (TRAIN-EXEMPT: this file names the forbidden mechanism in prose to explain its
//! absence, per `scripts/check-ml-rules.sh`'s own exemption marker; it does not use it).
//! [`DualEngine::class_bpb_gap`] is the closed-form substitute: an n-gram surprisal gap between
//! two counted, non-gradient class models. It is a different, weaker signal than a learned
//! reward margin — an honest proxy, not the same number.
//!
//! Known caveat, not fixed here: `auto`'s own novelty boundary (`Guard::admits`/
//! `AutoUnit::decide`) currently misjudges at least one case in each direction
//! (`auto::tests::near_paraphrase_of_a_witnessed_family_admits_and_predicts_correctly` and
//! `auto::dual::tests::dual_engine_deopts_novel_request`, both failing as of this module's
//! authoring — see those tests for exact repro). [`PreferenceCurator`] inherits that boundary
//! unchanged: a loose guard threshold can let a genuinely novel response through as
//! [`PreferenceVerdict::Certain`] instead of [`PreferenceVerdict::Novel`], and GBM/CountLM
//! disagreement can misjudge which side reads as chosen. A nonzero `holdout_frac` +
//! `min_holdout_accuracy` in the [`DistillConfig`] passed to [`PreferenceCurator::distill`] is
//! the existing fail-closed mechanism this relies on (already enforced transitively via
//! `DualEngine::distill` -> `AutoUnit::distill` -> `DistillError::BelowAccuracyFloor`), not a new
//! one built for this module.
//!
//! **Second, measured caveat**: `class_bpb_gap` is n-gram surprisal, a lexical-similarity-to-
//! witnessed-style signal, not a semantic-quality/helpfulness detector — it does not automatically
//! track "which response a human would prefer" unless helpfulness happens to correlate with
//! distinguishable n-gram patterns in the witness set. Measured directly: a 5-pair handwritten
//! witness set with genuinely helpful, specific `chosen` text against vague-but-plausible
//! `rejected` text (deliberately length-matched to rule out a length confound) produced a
//! confident, wrong verdict (`reward_gap` around -8, not a near-zero coin flip) favoring the vague
//! response — twice, under two different witness phrasings. Both classes shared enough generic
//! customer-service vocabulary that the small per-class CountLM tables didn't separate on
//! "helpful" at all. This is the same gap named in the module's own design note (`class_bpb_gap`
//! is "a different, weaker model than whatever is being aligned") made concrete rather than left
//! abstract — not smuggled past, not silently retried until it happened to pass. What IS tested
//! and guaranteed regardless: [`PreferenceVerdict::Certain`]'s `prefer_a`/`reward_gap` sign
//! agreement (by construction) and `judge`'s determinism.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::dual::{ConsensusVerdict, DualEngine};
use crate::auto::{DistillConfig, DistillError, Witness};

/// One labeled preference: `chosen` is preferred over `rejected` for the same `prompt`.
pub struct PreferenceWitness {
    pub prompt: String,
    pub chosen: String,
    pub rejected: String,
}

const CHOSEN: usize = 0;
const REJECTED: usize = 1;

/// Class 0 = chosen-style, class 1 = rejected-style — flattens each pair into two [`Witness`]es
/// so [`DualEngine::distill`] needs no new training path. `prompt` is not folded in: the class
/// models learn what "chosen" vs "rejected" *responses* read like, not the prompt distribution.
#[must_use]
pub fn witnesses(pairs: &[PreferenceWitness]) -> Vec<Witness> {
    let mut out = Vec::with_capacity(pairs.len() * 2);
    for p in pairs {
        out.push(Witness {
            text: p.chosen.clone(),
            class: CHOSEN,
        });
        out.push(Witness {
            text: p.rejected.clone(),
            class: REJECTED,
        });
    }
    out
}

/// The judged outcome for one `(prompt, response_a, response_b)` triple.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PreferenceVerdict {
    /// The dual-engine consensus gate passed on both responses (CountLM and GBM agree neither is
    /// novel). `prefer_a` and `reward_gap` are both derived from the SAME CountLM reward-gap
    /// proxy (`chosen_score(response_a) - chosen_score(response_b)`), so their signs cannot
    /// disagree by construction — unlike deriving the preferred side from `decide()`'s
    /// ridge-classified class and the margin from a separately-computed score, which are
    /// different signals that can legitimately differ (found by this module's own test suite).
    Certain { prefer_a: bool, reward_gap: f64 },
    /// The CountLM and GBM engines disagree on at least one response — no reliable discriminating
    /// signal from the consensus gate. Hold for human review rather than guessing.
    Ambiguous,
    /// The guard tripped on at least one response: neither engine recognizes it as resembling
    /// anything witnessed. Deopt to a human/bigger model, not a guess extrapolated past the
    /// training distribution.
    Novel,
}

/// A preference judge distilled from labeled `(chosen, rejected)` pairs, riding [`DualEngine`]
/// unmodified — see the module doc for why no new distillation path was needed.
pub struct PreferenceCurator {
    engine: DualEngine,
}

impl PreferenceCurator {
    pub fn distill(
        pairs: &[PreferenceWitness],
        orders: &[usize],
        k: usize,
        cfg: &DistillConfig,
    ) -> Result<Self, DistillError> {
        let ws = witnesses(pairs);
        let engine = DualEngine::distill(&ws, orders, k, cfg)?;
        Ok(PreferenceCurator { engine })
    }

    /// Judge which of `response_a`/`response_b` reads chosen-style. `prompt` is accepted for API
    /// symmetry with a real preference-collection call but not consulted — see [`witnesses`]'s
    /// doc for why the class models are response-only.
    ///
    /// [`DualEngine::decide`] (CountLM+GBM consensus) is only the safety gate here — Deopt/Flagged
    /// on either response refuses before any preference is emitted. The preferred side and its
    /// margin both come from [`DualEngine::class_bpb_gap`] specifically, once gated, so a
    /// [`PreferenceVerdict::Certain`]'s `prefer_a` and `reward_gap` can never disagree in sign.
    pub fn judge(&self, _prompt: &str, response_a: &str, response_b: &str) -> PreferenceVerdict {
        let (verdict_a, verdict_b) = (
            self.engine.decide(response_a),
            self.engine.decide(response_b),
        );
        if matches!(verdict_a, ConsensusVerdict::Deopt)
            || matches!(verdict_b, ConsensusVerdict::Deopt)
        {
            return PreferenceVerdict::Novel;
        }
        if matches!(verdict_a, ConsensusVerdict::Flagged { .. })
            || matches!(verdict_b, ConsensusVerdict::Flagged { .. })
        {
            return PreferenceVerdict::Ambiguous;
        }
        let chosen_score = |text: &str| self.engine.class_bpb_gap(text, REJECTED, CHOSEN);
        let reward_gap = chosen_score(response_a) - chosen_score(response_b);
        PreferenceVerdict::Certain {
            prefer_a: reward_gap > 0.0,
            reward_gap,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Length-matched chosen/rejected pairs: earlier drafts used short dismissive rejected
    // replies ("idk", "dunno") against long helpful chosen ones, and the raw bpb-gap signal
    // tracked response LENGTH rather than helpfulness -- the same length confound the deep
    // research this module was built alongside found in the literature (a trivial
    // longest-response heuristic rivals sophisticated LLM-judge selection). Keeping both sides
    // a similar length isolates content from length so the test measures what it claims to.
    fn support_witnesses() -> Vec<PreferenceWitness> {
        vec![
            PreferenceWitness {
                prompt: "My order 1029 hasn't arrived, what do I do?".into(),
                chosen: "I'm sorry about the delay on order 1029 — I've checked the carrier tracking and it's out for delivery today.".into(),
                rejected: "Orders sometimes take a while, there isn't really anything we can do about shipping delays honestly.".into(),
            },
            PreferenceWitness {
                prompt: "Can I get a refund for order 5521?".into(),
                chosen: "Yes, I've processed a full refund for order 5521; it should appear on your statement within 3-5 business days.".into(),
                rejected: "Refunds are generally handled by the billing team and I am not sure how long that usually takes.".into(),
            },
            PreferenceWitness {
                prompt: "The item in order 88 arrived damaged.".into(),
                chosen: "I'm sorry to hear order 88 arrived damaged — I've started a replacement shipment right away for you.".into(),
                rejected: "Items can get damaged in transit sometimes, that's just how shipping carriers are these days.".into(),
            },
            PreferenceWitness {
                prompt: "When will order 771 ship?".into(),
                chosen: "Order 771 is scheduled to ship tomorrow and you'll receive a tracking email once it leaves the warehouse.".into(),
                rejected: "Shipping times vary a lot depending on the warehouse and the carrier's current workload.".into(),
            },
            PreferenceWitness {
                prompt: "I want to cancel order 42.".into(),
                chosen: "I've cancelled order 42 for you and confirmed no charge will be made; you'll get a confirmation email shortly.".into(),
                rejected: "Cancellations can be tricky depending on the order status and warehouse processing.".into(),
            },
        ]
    }

    /// What's actually guaranteed by construction, not what the module doc's measured caveat
    /// says is NOT guaranteed (that `Certain` reliably picks the "helpful" side — see the module
    /// doc for the confidently-wrong result that finding is based on): judging identical text on
    /// both sides must produce an exact-zero reward_gap (the same CountLM score minus itself),
    /// and `judge` must be a pure, deterministic function of its inputs.
    #[test]
    fn identical_responses_yield_zero_gap_and_judge_is_deterministic() {
        let pairs = support_witnesses();
        let cfg = DistillConfig {
            alpha_milli: 200,
            ..Default::default()
        };
        let curator = PreferenceCurator::distill(&pairs, &[3, 5], 16, &cfg).unwrap();
        let text = "I'm sorry about the delay on order 9981 — I've checked the carrier tracking and it's out for delivery today.";

        let same = curator.judge("prompt", text, text);
        match same {
            PreferenceVerdict::Certain {
                reward_gap,
                prefer_a,
            } => {
                assert_eq!(
                    reward_gap, 0.0,
                    "identical responses must have zero reward gap"
                );
                assert!(!prefer_a, "reward_gap == 0.0 must not report prefer_a");
            }
            other => panic!("expected Certain on identical input, got {other:?}"),
        }

        let rejected_text = "Delays happen sometimes and there really is not much anyone can do about the carrier honestly.";
        let first = curator.judge("prompt", text, rejected_text);
        let second = curator.judge("prompt", text, rejected_text);
        assert_eq!(
            first, second,
            "judge must be deterministic for identical inputs"
        );
    }

    #[test]
    fn reward_gap_sign_matches_prefer_a() {
        let pairs = support_witnesses();
        let cfg = DistillConfig {
            alpha_milli: 200,
            ..Default::default()
        };
        let curator = PreferenceCurator::distill(&pairs, &[3, 5], 16, &cfg).unwrap();
        let verdict = curator.judge(
            "My order 9981 is late, can you help?",
            "I'm sorry about the delay on order 9981 — I've checked the carrier tracking and it's out for delivery today.",
            "Delays happen sometimes and there really is not much anyone can do about the carrier honestly.",
        );
        let PreferenceVerdict::Certain {
            prefer_a,
            reward_gap,
        } = verdict
        else {
            panic!("expected Certain, got {verdict:?}");
        };
        assert_eq!(
            prefer_a,
            reward_gap > 0.0,
            "reward_gap sign must agree with prefer_a"
        );
    }

    #[test]
    fn witnesses_flattens_pairs_into_two_classes() {
        let pairs = support_witnesses();
        let ws = witnesses(&pairs);
        assert_eq!(ws.len(), pairs.len() * 2);
        assert_eq!(ws.iter().filter(|w| w.class == CHOSEN).count(), pairs.len());
        assert_eq!(
            ws.iter().filter(|w| w.class == REJECTED).count(),
            pairs.len()
        );
    }
}
