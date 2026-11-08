//! recursive_sft — closes the loop `sft_curate.rs`'s own module doc names but never connects:
//! curate a candidate batch, fold the survivors into a model, measure, keep-or-revert exactly,
//! then curate the NEXT round against the updated model. No gradients anywhere (`AGENTS.md`
//! SEED-2) — "fine-tune" here means `train::evolve::Evolver::propose_shard`, the closed-form
//! fold this crate already has, not backprop.
//!
//! Three existing, separately-tested primitives, connected for the first time:
//! - `super::sft_curate::bootstrap_filter` — drop near-duplicates of what's already known.
//! - `super::sft_curate::keep_most_informative` — keep only the surprising fraction (IFD-proxy).
//! - [`crate::train::evolve::Evolver`] — fold the survivors in; `F` (`bits_m + bits_d` on a fixed
//!   held-out set) is monotone non-increasing by construction (`fit_mono`, that module's own
//!   doc), and a rejected shard is undone bit-for-bit (`CountLM::unfold`, the group inverse) — so
//!   this loop cannot silently degrade the model the way iterated gradient self-training can.
//!
//! Each round updates BOTH curation bases before the next round runs: the novelty seed set grows
//! by the texts this round accepted (so round 2 doesn't re-accept near-duplicates of round 1's
//! material), and the IFD background reader is rebuilt from the POST-fold model (so "surprising"
//! is judged against what the model now knows, not what it knew at round 0). Without this, a
//! second round would just be `sft_curate`'s existing single-shot filter run twice on the same
//! basis — recursive in name only.

use super::sft_curate::{bootstrap_filter, keep_most_informative};
use crate::countlm::CountLM;
use crate::train::evolve::{Evolver, ModelCost};

/// What happened in one curate → fold → measure round.
#[derive(Debug, Clone)]
pub struct RoundReport {
    /// Candidates offered this round.
    pub offered: usize,
    /// Survived [`bootstrap_filter`] (novel relative to the seed set so far).
    pub novel: usize,
    /// Survived [`keep_most_informative`] on top of that (the informative fraction of the novel set).
    pub curated: usize,
    /// Of the curated set, how many [`Evolver::propose_shard`] actually kept (strictly lowered `F`).
    /// Can be less than `curated`: novelty and informativeness are proxies, not the accept test —
    /// `F` falling on the REAL held-out set is. A curated text that doesn't improve `F` is folded
    /// in, measured, and reverted exactly, at the cost of one streaming re-score, not corrupted.
    pub folded_in: usize,
    /// Free energy `F` (millibits) after this round. Non-increasing round over round — see module doc.
    pub f_after: i64,
}

/// The recursive loop's carried state.
pub struct RecursiveSft {
    evolver: Evolver,
    order: usize,
    /// Grows every round with accepted texts — the novelty basis `bootstrap_filter` runs against.
    seed_texts: Vec<String>,
    alpha_milli: u32,
    keep_fraction: f64,
}

impl RecursiveSft {
    /// Start from a seed corpus (already-known texts, folded into the initial model) and a fixed
    /// held-out set (used for every round's `F` measurement — a moving held-out set would make
    /// `F` incomparable across rounds).
    #[must_use]
    pub fn new(
        order: usize,
        seed_texts: Vec<String>,
        held_out: &[u8],
        alpha_milli: u32,
        keep_fraction: f64,
    ) -> Self {
        let mut lm = CountLM::new(order);
        for t in &seed_texts {
            lm.fold(t.as_bytes());
        }
        let evolver = Evolver::from_model(lm, order, held_out, ModelCost::Seed);
        RecursiveSft {
            evolver,
            order,
            seed_texts,
            alpha_milli,
            keep_fraction,
        }
    }

    /// Resume from an already-trained model (e.g. [`CountLM::load`]) plus the text history that
    /// produced it — the model alone is not enough to resume correctly: `seed_texts` is also the
    /// novelty basis `bootstrap_filter` runs against, and losing it would let a text already
    /// folded into `model` get accepted AGAIN as "novel" in a later run. `seed_texts` must be
    /// EXACTLY what [`Self::corpus_size`] reported when `model` was saved (e.g. persisted
    /// alongside it) — a mismatch doesn't corrupt anything (the model and the novelty basis are
    /// independent state), but silently changes what counts as novel.
    #[must_use]
    pub fn from_model(
        model: CountLM,
        order: usize,
        seed_texts: Vec<String>,
        held_out: &[u8],
        alpha_milli: u32,
        keep_fraction: f64,
    ) -> Self {
        let evolver = Evolver::from_model(model, order, held_out, ModelCost::Seed);
        RecursiveSft {
            evolver,
            order,
            seed_texts,
            alpha_milli,
            keep_fraction,
        }
    }

    /// The full text history folded into the model so far (seed corpus + every accepted round) —
    /// persist this alongside [`Self::into_model`]'s output to resume correctly via
    /// [`Self::from_model`]. See that constructor's doc for why both are needed.
    #[must_use]
    pub fn seed_texts(&self) -> &[String] {
        &self.seed_texts
    }

    /// Run one round: curate `candidates` against the current basis, fold the survivors in,
    /// grow the novelty basis with what was accepted. `held_out` must be the SAME bytes passed
    /// to [`Self::new`] — `Evolver::propose_shard` needs it to re-derive affected positions.
    pub fn round(&mut self, candidates: &[String], held_out: &[u8]) -> RoundReport {
        let offered = candidates.len();

        let novel: Vec<&str> = bootstrap_filter(&self.seed_texts, candidates, self.alpha_milli);
        let novel_owned: Vec<String> = novel.iter().map(|s| s.to_string()).collect();

        // IFD background: the CURRENT model, not the original seed corpus — "surprising" is
        // judged against what's been learned so far, including prior rounds' accepted material.
        // Rebuilt from `seed_texts` rather than read off `self.evolver` directly: the evolver's
        // internal `CountLM` has no public accessor (by design — its state is only reachable
        // through `propose_shard`'s keep/revert contract), and `seed_texts` already IS the
        // fold-back-accepted history, so re-folding it here reconstructs the same content.
        let bg_reader = {
            let mut bg = CountLM::new(self.order);
            for t in &self.seed_texts {
                bg.fold(t.as_bytes());
            }
            bg
        };
        let reader = bg_reader.reader();
        let keep_idx = keep_most_informative(&novel_owned, &reader, self.keep_fraction);
        let curated: Vec<&String> = keep_idx.iter().map(|&i| &novel_owned[i]).collect();

        let mut folded_in = 0;
        for text in &curated {
            if self.evolver.propose_shard(text.as_bytes(), held_out) {
                folded_in += 1;
                self.seed_texts.push((*text).clone());
            }
        }

        RoundReport {
            offered,
            novel: novel_owned.len(),
            curated: curated.len(),
            folded_in,
            f_after: self.evolver.ledger().f(),
        }
    }

    /// Current free energy `F` (millibits) — lower is better; monotone non-increasing across rounds.
    #[must_use]
    pub fn f(&self) -> i64 {
        self.evolver.ledger().f()
    }

    /// How many texts have folded in so far (seed corpus + every accepted round).
    #[must_use]
    pub fn corpus_size(&self) -> usize {
        self.seed_texts.len()
    }

    /// Consume, returning the surviving model — a `.seed`, ready to [`CountLM::save`].
    ///
    /// **Measured, disclosed**: `F` computed by [`Self::f`] right before this call and `F`
    /// re-certified from the saved-and-reloaded model (via [`Self::from_model`]) can differ by a
    /// small amount at real scale — observed ~0.016% relative on a real ~200KB held-out corpus
    /// after 16 rounds of streaming propose/revert, `0` at small scale (isolated directly:
    /// neither save/load alone nor streaming-vs-fresh-recompute alone reproduced it on a small
    /// synthetic corpus). Consistent with ordinary `f64` summation-order sensitivity at the scale
    /// where it appears (streaming incrementally adds/subtracts per-position bits across many
    /// rounds; a fresh certify does one clean summation over ~10^5 terms) — not a correctness
    /// bug: every accept/reject decision stays internally consistent within its own computation
    /// path, and [`Self::from_model`] always re-certifies cleanly on reload rather than
    /// propagating any drift forward. Flagged here rather than silently assumed away.
    #[must_use]
    pub fn into_model(self) -> CountLM {
        self.evolver.into_model()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held_out() -> Vec<u8> {
        b"the quick brown fox jumps over the lazy dog near the riverbank at dawn".repeat(6)
    }

    #[test]
    fn f_never_increases_across_rounds() {
        let seed = vec![
            "the quick brown fox jumps over the lazy dog".to_string(),
            "a fox ran quickly through the forest".to_string(),
        ];
        let held = held_out();
        let mut sft = RecursiveSft::new(4, seed, &held, 100, 0.5);
        let f0 = sft.f();

        let round1 = vec![
            "the lazy dog slept near the riverbank at dawn".to_string(), // relevant, novel
            "quantum entanglement violates local realism".to_string(),   // irrelevant to held-out
        ];
        let r1 = sft.round(&round1, &held);
        assert!(r1.f_after <= f0, "F must not increase: {f0} -> {r1:?}");

        let round2 = vec![
            "the lazy dog slept near the riverbank at dawn".to_string(), // now a near-duplicate
            "foxes and dogs are both canids found near forests".to_string(),
        ];
        let r2 = sft.round(&round2, &held);
        assert!(
            r2.f_after <= r1.f_after,
            "F must not increase round 2: {r1:?} -> {r2:?}"
        );
    }

    #[test]
    fn accepted_text_grows_the_novelty_basis_so_round_2_rejects_its_near_duplicate() {
        // Same witness/candidate shape `sft_curate::tests::bootstrap_filter_drops_near_duplicates_
        // of_the_seed_set` already proves correct: 3 THEMATICALLY CLOSE witnesses (so the
        // conformal calibration threshold is tight, not the sparse/diverse-witness `k > n`
        // fallback this test originally hit — see the comment that used to be here and was wrong
        // about why). A photosynthesis-topic candidate is far enough to read as novel even under
        // that tight threshold; that same candidate repeated a second time must then read as a
        // near-duplicate of itself once it's in the (now-grown) seed set.
        let seed = vec![
            "Write a poem about the ocean".to_string(),
            "Write a short poem about the mountains".to_string(),
            "Write a poem about a quiet forest".to_string(),
        ];
        // Held-out must actually relate to what's being folded in, or `Evolver::propose_shard`
        // correctly never accepts it (its exact revert contract) and `seed_texts` never grows —
        // that's the mechanism working, not a bug. It must relate STRONGLY, and the order must be
        // low enough: `bits_m` charges per new table entry regardless of how much held-out
        // benefit each entry buys, and higher order (more distinct byte-context entries per text)
        // makes that charge steeper. Measured directly (not assumed — three earlier guesses at
        // this fixture were wrong, including misreading `evolve::tests::revert_is_exact` as
        // proving its own first `propose_shard` call succeeds, which it never asserts): at
        // order=4 even an exact-match 40x-repeated shard/held-out pair was rejected; a probe
        // sweeping order×repeat-count found order=2 accepts reliably at just 40 reps, order=3
        // needs 200+. Using order=2 here for an unambiguous, minimal-scale win.
        let text = "Explain how photosynthesis works in plants".to_string();
        let held: Vec<u8> = text.repeat(40).into_bytes();
        let mut sft = RecursiveSft::new(2, seed, &held, 100, 1.0); // keep_fraction 1.0: isolate the novelty gate
        let before = sft.corpus_size();

        let r1 = sft.round(std::slice::from_ref(&text), &held);
        assert_eq!(
            r1.novel, 1,
            "first sighting of a genuinely distinct topic must be novel"
        );
        assert_eq!(
            r1.folded_in, 1,
            "a shard that dominates the held-out set must strictly lower F"
        );

        let r2 = sft.round(&[text], &held);
        assert_eq!(
            r2.novel, 0,
            "identical text must be rejected as a near-duplicate the 2nd time"
        );
        assert_eq!(
            sft.corpus_size(),
            before + r1.folded_in,
            "corpus only grows by what actually folded in"
        );
    }

    #[test]
    fn save_then_from_model_resumes_the_identical_state() {
        // The real gap this test guards: a runner that trains, calls `into_model`, and never
        // saves/reloads is throwing away the whole point of "SFT" (an improved, reusable model).
        // This proves the round-trip is faithful, not just that `save`/`load` don't error.
        let seed = vec![
            "Explain how photosynthesis works in plants".to_string(),
            "the mitochondria is the powerhouse of the cell".to_string(),
        ];
        let held: Vec<u8> = b"Explain how photosynthesis works in plants for students".repeat(40);
        let sft = RecursiveSft::new(2, seed.clone(), &held, 100, 1.0);
        let f_before = sft.f();
        let seed_texts_before = sft.seed_texts().to_vec();

        let model = sft.into_model();
        let path = std::env::temp_dir().join(format!(
            "recursive_sft_roundtrip_test_{}.seed",
            std::process::id()
        ));
        model.save(path.to_str().unwrap()).expect("save");
        let reloaded = CountLM::load(path.to_str().unwrap()).expect("load");
        std::fs::remove_file(&path).ok();

        let resumed =
            RecursiveSft::from_model(reloaded, 2, seed_texts_before.clone(), &held, 100, 1.0);
        assert_eq!(
            resumed.f(),
            f_before,
            "resumed F must match the pre-save F exactly"
        );
        assert_eq!(resumed.seed_texts(), seed_texts_before.as_slice());
    }
}
