//! SFT (supervised fine-tuning) data curation — the second stage mapped in this module's design
//! note, reusing existing `auto`/`countlm` primitives, no gradient path (`AGENTS.md` SEED-2).
//!
//! Three pieces:
//! 1. **Self-Instruct-style novelty filter** ([`bootstrap_filter`]) — literally
//!    [`super::guard::Guard::admits`] read inverted: a candidate instruction is worth keeping when
//!    it TRIPS the guard (novel relative to the seed set) and discarded when it admits (a
//!    near-duplicate of something already seeded). Zero new distillation machinery.
//! 2. **IFD-style difficulty scoring** ([`ifd_score`]/[`keep_most_informative`]) — a completion's
//!    CountLM bits-per-byte under a background model is the closed-form substitute for
//!    "how surprising is this completion under what's already known" (Instruction-Following
//!    Difficulty's actual signal is a model's own log-prob; this is a different, weaker n-gram
//!    proxy for it — the same substitution [`crate::auto::dual::DualEngine::class_bpb_gap`]
//!    documents, not a new one invented here).
//! 3. **Self-improvement fold-back gate** ([`self_improvement_action`]) — the module's existing
//!    `Certain`/`Flagged`/`Deopt` split, read as the fold-back/hold/discard decision for whether a
//!    self-generated training example should re-enter the training set. This is precisely what
//!    prevents confident-self-training model collapse (the KITE finding this session's research
//!    verified, arXiv 2607.17043): `Certain` alone folds back, `Flagged` holds for human review
//!    before it can, `Deopt`/novel discards rather than guessing.

use super::guard::{Guard, Sketch};
use crate::auto::dual::ConsensusVerdict;
use crate::countlm::Reader;

/// Filter candidate instructions against an existing seed set: keep only those the calibrated
/// guard does NOT admit (i.e. novel relative to what's already witnessed) — the Self-Instruct
/// bootstrap's own "filter invalid or similar ones before using them" step, done with the guard
/// this crate already has rather than a new similarity mechanism.
#[must_use]
pub fn bootstrap_filter<'a>(
    seed_texts: &[String],
    candidates: &'a [String],
    alpha_milli: u32,
) -> Vec<&'a str> {
    let witnesses: Vec<Sketch> = seed_texts.iter().map(|t| Sketch::of(t)).collect();
    let guard = Guard::calibrate(witnesses, alpha_milli);
    candidates
        .iter()
        .filter(|c| !guard.admits(&Sketch::of(c)))
        .map(String::as_str)
        .collect()
}

/// The closed-form IFD-proxy score for one completion: its CountLM bits-per-byte under
/// `background`, a model folded over already-known/easy examples. Higher means more surprising
/// relative to `background` (informative, IFD-like — keep); lower means redundant (drop).
#[must_use]
pub fn ifd_score(completion: &str, background: &Reader) -> f64 {
    background.bits_per_byte(completion.as_bytes())
}

/// Keep the top `keep_fraction` of `completions` by [`ifd_score`] — the "shrink to the informative
/// 10%" pattern this session's research verified (IFD/Cherry selection). Returns indices into
/// `completions`, sorted most-informative first. `keep_fraction` is clamped to `[0.0, 1.0]`.
#[must_use]
pub fn keep_most_informative(
    completions: &[String],
    background: &Reader,
    keep_fraction: f64,
) -> Vec<usize> {
    let keep_fraction = keep_fraction.clamp(0.0, 1.0);
    let mut scored: Vec<(usize, f64)> = completions
        .iter()
        .enumerate()
        .map(|(i, c)| (i, ifd_score(c, background)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    let keep_n = ((completions.len() as f64) * keep_fraction).round() as usize;
    scored.into_iter().take(keep_n).map(|(i, _)| i).collect()
}

/// What to do with a self-generated training example, given the dual-engine's verdict on it. The
/// fold-back gate the module design note names as preventing confident-self-training collapse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfImprovementAction {
    /// Consensus agreed and it's not novel-to-the-point-of-suspicious — safe to fold back into
    /// the training set.
    FoldBack,
    /// Engines disagreed — hold for human review before it can re-enter the loop.
    HoldForReview,
    /// Novel past the guard's coverage, or otherwise refused — discard rather than guess.
    Discard,
}

/// Map a [`ConsensusVerdict`] to the self-improvement fold-back decision. A pure function, not a
/// new mechanism: it names the mapping the design note specifies, so callers don't each invent
/// their own reading of `Certain`/`Flagged`/`Deopt` for this purpose.
#[must_use]
pub fn self_improvement_action(verdict: ConsensusVerdict) -> SelfImprovementAction {
    match verdict {
        ConsensusVerdict::Certain { .. } => SelfImprovementAction::FoldBack,
        ConsensusVerdict::Flagged { .. } => SelfImprovementAction::HoldForReview,
        ConsensusVerdict::Deopt => SelfImprovementAction::Discard,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CountLM;

    #[test]
    fn bootstrap_filter_drops_near_duplicates_of_the_seed_set() {
        // A single seed makes Guard::calibrate degenerate to a zero threshold (exact-match-only
        // admission, `guard/mod.rs`'s own `n <= 1` case) -- a real split-conformal calibration
        // needs several seeds, same as any real bootstrap round would have.
        let seeds = vec![
            "Write a poem about the ocean".to_string(),
            "Write a short poem about the mountains".to_string(),
            "Write a poem about a quiet forest".to_string(),
        ];
        let candidates = vec![
            "Write a poem about the ocean waves".to_string(), // near-duplicate of seed
            "Explain how photosynthesis works in plants".to_string(), // genuinely novel
        ];
        let kept = bootstrap_filter(&seeds, &candidates, 100);
        assert_eq!(kept, vec!["Explain how photosynthesis works in plants"]);
    }

    #[test]
    fn keep_most_informative_ranks_surprising_completions_first() {
        let mut bg = CountLM::new(3);
        for _ in 0..20 {
            bg.fold(b"the weather today is sunny and warm with a light breeze");
        }
        let reader = bg.reader();
        let completions = vec![
            "the weather today is sunny and warm".to_string(), // redundant, low bpb
            "quantum entanglement violates local realism assumptions".to_string(), // surprising, high bpb
        ];
        let kept = keep_most_informative(&completions, &reader, 0.5);
        assert_eq!(
            kept,
            vec![1],
            "the surprising completion should rank first and be kept"
        );
    }

    #[test]
    fn self_improvement_action_matches_the_documented_mapping() {
        assert_eq!(
            self_improvement_action(ConsensusVerdict::Certain {
                class: 0,
                countlm_class: 0,
                gbm_class: 0
            }),
            SelfImprovementAction::FoldBack
        );
        assert_eq!(
            self_improvement_action(ConsensusVerdict::Flagged {
                countlm_class: 0,
                gbm_class: 1
            }),
            SelfImprovementAction::HoldForReview
        );
        assert_eq!(
            self_improvement_action(ConsensusVerdict::Deopt),
            SelfImprovementAction::Discard
        );
    }
}
