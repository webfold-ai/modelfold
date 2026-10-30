//! Auto's own flagship (`paper/bench-results.md` H1, "the ratchet curve"): the closed loop that   CITATION-EXEMPT: Auto's own paper, a tree outside `fold`
//! gives the whole architecture its point — guard, deopt, re-record, recompile. A stream of
//! inputs arrives; the current compiled unit (if any) fast-paths whatever it admits; whatever it
//! deopts goes to a supplied oracle (in production, the real agent/LLM call — this crate never
//! guesses at that boundary), the observation gets recorded, and the unit periodically
//! recompiles on the growing witness set. The measurable claim this exists to demonstrate: the
//! oracle-call ("deopt") rate should decay as the unit incorporates more of the stream — Auto's
//! own "windowed cost decays 19 -> 3 µ$/item" is this same curve, on their data.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::contract::Contract;
use crate::auto::{AutoUnit, Decision, DistillConfig, Witness};

#[derive(Clone)]
pub struct RatchetConfig {
    pub distill: DistillConfig,
    /// Recompile once this many NEW witnesses have accumulated since the last recompile.
    pub recompile_every: usize,
    /// The gate a recompiled unit must clear before it REPLACES the currently-active one — "the
    /// recompile's own gate," upstream's own wording for this exact check. `Contract::default()`
    /// (all-zero) declares no checks and trivially passes, matching `contract.rs`'s own honest
    /// "un-opinionated base" default — this crate previously had NO check here at all (any
    /// successfully-distilled unit went live unconditionally), a real gap this closes.
    pub contract: Contract,
}

/// What happened for one stream item.
#[derive(Debug, Clone, PartialEq)]
pub enum StepOutcome {
    /// The current unit admitted and answered — no oracle call.
    FastPath { class: usize, proba: f64 },
    /// No unit yet, or the guard tripped — the oracle was called and the answer recorded.
    Deopted { class: usize },
}

pub struct Ratchet {
    unit: Option<AutoUnit>,
    witnesses: Vec<Witness>,
    pending_since_recompile: usize,
    cfg: RatchetConfig,
    recompile_count: usize,
    /// A recompile that distilled fine but whose OWN contract check failed — distinct from "not
    /// enough witnesses yet" (that's not attempted at all): the unit existed, it just didn't clear
    /// the gate, so the prior unit (or none) stays active. Upstream's own daemon distinguishes
    /// this from a plain distill failure; this crate previously couldn't, since there was no gate.
    rejected_recompile_count: usize,
}

impl Ratchet {
    #[must_use]
    pub fn new(cfg: RatchetConfig) -> Self {
        Ratchet {
            unit: None,
            witnesses: Vec::new(),
            pending_since_recompile: 0,
            cfg,
            recompile_count: 0,
            rejected_recompile_count: 0,
        }
    }

    /// Process one input. Fast-paths through the current unit when it admits; otherwise calls
    /// `oracle` for the ground truth, records it as a new witness, and recompiles once enough
    /// have accumulated since the last recompile. Returns whether THIS step recompiled.
    pub fn step(&mut self, text: &str, oracle: impl FnOnce(&str) -> usize) -> (StepOutcome, bool) {
        if let Some(unit) = &self.unit {
            if let Decision::FastPath { class, proba } = unit.decide(text) {
                return (StepOutcome::FastPath { class, proba }, false);
            }
        }
        let class = oracle(text);
        self.witnesses.push(Witness {
            text: text.to_string(),
            class,
        });
        self.pending_since_recompile += 1;

        let mut recompiled = false;
        if self.pending_since_recompile >= self.cfg.recompile_every {
            // A failed distill (e.g. still fewer than 2 classes witnessed) just keeps the prior
            // unit (or stays unit-less) rather than erroring the whole stream out. A unit that
            // DOES distill but fails ITS OWN contract check is a separate, distinct rejection --
            // "the recompile's own gate" (upstream's wording) -- and is likewise never swapped in.
            if let Ok(new_unit) = AutoUnit::distill(&self.witnesses, &self.cfg.distill) {
                let verdict = self.cfg.contract.verify(&new_unit, &self.witnesses);
                if verdict.blocks_emit() {
                    self.rejected_recompile_count += 1;
                } else {
                    self.unit = Some(new_unit);
                    recompiled = true;
                    self.recompile_count += 1;
                }
            }
            self.pending_since_recompile = 0;
        }
        (StepOutcome::Deopted { class }, recompiled)
    }

    #[must_use]
    pub fn rejected_recompile_count(&self) -> usize {
        self.rejected_recompile_count
    }

    #[must_use]
    pub fn witness_count(&self) -> usize {
        self.witnesses.len()
    }

    #[must_use]
    pub fn recompile_count(&self) -> usize {
        self.recompile_count
    }

    #[must_use]
    pub fn has_unit(&self) -> bool {
        self.unit.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two lexically distinct phrasing sets per class, plus a hard distribution SHIFT at
    /// `shift_at` from phase-A wording to phase-B wording — Auto's own H1 benchmark design
    /// exactly ("shifts at positions 50/120/200"), without needing any external/private data.
    /// A single closed template set (no shift) saturates in ONE recompile — that's a real,
    /// correct outcome, but it doesn't exercise the ratchet's actual point (recovering after the
    /// witnessed distribution moves), so this generator forces that motion instead.
    fn stream(n: usize, shift_at: usize) -> Vec<(String, usize)> {
        const BILLING_A: &[&str] = &[
            "why was I charged twice for order",
            "my invoice is wrong for order",
            "refund request for overcharge on order",
            "billing dispute regarding order",
        ];
        const BUG_A: &[&str] = &[
            "the app crashes when I open order",
            "getting an error page for order",
            "nothing loads on the order page for",
            "a 500 error happens loading order",
        ];
        const FEATURE_A: &[&str] = &[
            "please add CSV export for order",
            "requesting dark mode near order",
            "can you add search filters for order",
            "it would help to add tags to order",
        ];
        const BILLING_B: &[&str] = &[
            "payment processed incorrectly on ticket",
            "double debit needs reversing for ticket",
            "account statement discrepancy for ticket",
            "subscription fee dispute on ticket",
        ];
        const BUG_B: &[&str] = &[
            "console throws a stack trace for ticket",
            "the build fails to load for ticket",
            "session drops unexpectedly on ticket",
            "the widget freezes the page for ticket",
        ];
        const FEATURE_B: &[&str] = &[
            "wishlist idea: bulk actions for ticket",
            "would love keyboard nav support, ticket",
            "suggest adding a timeline view, ticket",
            "roadmap ask: multi-language support, ticket",
        ];
        (0..n)
            .map(|i| {
                let phase_b = i >= shift_at;
                let (templates, class) = match (i % 3, phase_b) {
                    (0, false) => (BILLING_A, 0),
                    (1, false) => (BUG_A, 1),
                    (_, false) => (FEATURE_A, 2),
                    (0, true) => (BILLING_B, 0),
                    (1, true) => (BUG_B, 1),
                    (_, true) => (FEATURE_B, 2),
                };
                let t = templates[i % templates.len()];
                (format!("{t} {}", 10_000 + i), class)
            })
            .collect()
    }

    #[test]
    fn deopt_rate_decays_then_recovers_after_a_distribution_shift() {
        let cfg = RatchetConfig {
            distill: DistillConfig::default(),
            recompile_every: 15,
            contract: Contract::default(),
        };
        let mut ratchet = Ratchet::new(cfg);
        const SHIFT_AT: usize = 120;
        let items = stream(240, SHIFT_AT);

        let mut window_deopts = Vec::new();
        let mut current_window = 0usize;
        const WINDOW: usize = 30;

        for (i, (text, class)) in items.iter().enumerate() {
            let (outcome, _) = ratchet.step(text, |_| *class);
            if matches!(outcome, StepOutcome::Deopted { .. }) {
                current_window += 1;
            }
            if (i + 1) % WINDOW == 0 {
                window_deopts.push(current_window);
                current_window = 0;
            }
        }

        // windows: [0..30) [30..60) [60..90) [90..120) [120..150) [150..180) [180..210) [210..240)
        // the shift lands exactly at the start of window index 4.
        assert!(
            ratchet.recompile_count() >= 2,
            "both phase A and phase B should each force a recompile: {window_deopts:?}"
        );
        let pre_shift_last = window_deopts[3]; // last window before the shift: should be near-zero
        let at_shift = window_deopts[4]; // first window after the shift: should spike
        let post_shift_last = window_deopts[7]; // last window: should have recovered back down
        assert!(
            at_shift > pre_shift_last,
            "the shift should cause a real spike in deopts vs. the settled pre-shift rate: {window_deopts:?}"
        );
        assert!(
            post_shift_last < at_shift,
            "the ratchet should recover (fewer deopts) after absorbing the new phrasing: {window_deopts:?}"
        );
    }

    #[test]
    fn fast_pathed_predictions_agree_with_the_oracle_on_the_witnessed_pattern() {
        let cfg = RatchetConfig {
            distill: DistillConfig::default(),
            recompile_every: 12,
            contract: Contract::default(),
        };
        let mut ratchet = Ratchet::new(cfg);
        let items = stream(120, usize::MAX); // no shift needed for this check
        let mut fastpath_correct = 0;
        let mut fastpath_total = 0;
        for (text, class) in &items {
            let (outcome, _) = ratchet.step(text, |_| *class);
            if let StepOutcome::FastPath {
                class: predicted, ..
            } = outcome
            {
                fastpath_total += 1;
                if predicted == *class {
                    fastpath_correct += 1;
                }
            }
        }
        assert!(
            fastpath_total > 0,
            "the ratchet should have started fast-pathing by the end of the stream"
        );
        assert!(
            fastpath_correct as f64 / fastpath_total as f64 > 0.8,
            "fast-pathed predictions should mostly agree with the oracle: {fastpath_correct}/{fastpath_total}"
        );
    }

    #[test]
    fn an_unreachable_contract_rejects_every_recompile_and_never_installs_a_unit() {
        // "The recompile's own gate" (upstream's wording): a unit that distills fine but can never
        // clear an impossible floor must never go live -- the ratchet should stay unit-less
        // (every input deopts) rather than silently swapping in something that failed its gate.
        let cfg = RatchetConfig {
            distill: DistillConfig::default(),
            recompile_every: 15,
            contract: Contract {
                min_differential_agreement_milli: 1001,
                ..Default::default()
            }, // >100%, unreachable
        };
        let mut ratchet = Ratchet::new(cfg);
        for (text, class) in stream(60, usize::MAX) {
            ratchet.step(&text, |_| class);
        }
        assert!(
            !ratchet.has_unit(),
            "a unit that never clears its own gate must never become active"
        );
        assert!(
            ratchet.rejected_recompile_count() > 0,
            "at least one recompile attempt should have been rejected, not silently skipped"
        );
        assert_eq!(ratchet.recompile_count(), 0);
    }

    #[test]
    fn a_reachable_contract_still_lets_the_ratchet_recompile_normally() {
        let cfg = RatchetConfig {
            distill: DistillConfig::default(),
            recompile_every: 12,
            contract: Contract {
                min_differential_agreement_milli: 1000,
                ..Default::default()
            }, // Auto's own default: exact replay
        };
        let mut ratchet = Ratchet::new(cfg);
        for (text, class) in stream(120, usize::MAX) {
            ratchet.step(&text, |_| class);
        }
        assert!(ratchet.has_unit(), "an achievable contract (exact replay on the unit's own witnesses) should still let recompiles land");
        assert_eq!(ratchet.rejected_recompile_count(), 0);
    }
}
