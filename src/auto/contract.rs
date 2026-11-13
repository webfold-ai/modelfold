//! Auto's `spec/contract.md`, restood: the verification gate an [`AutoUnit`] must clear before   CITATION-EXEMPT: Auto's own spec, a tree outside `fold`
//! it's trusted to run in place of the reference agent. The three-valued verdict IS the trinity
//! `{B, NB, B/U}` (AGENTS.md "THE RULE OF THREE") rather than a bespoke enum invented for this
//! purpose: **Pass = B** (proven — every declared check held), **Fail = NB** (refuted — a check
//! failed outright), **Inconclusive = B/U** (the superposition — not enough evidence either way,
//! e.g. no witnesses to replay). Auto's own rule, reproduced exactly: **Fail beats Inconclusive,
//! and BOTH block emit** — there is no force flag.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::{AutoUnit, Decision, Witness};

/// The verdict — see the module doc for the trinity mapping.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// B — proven: every declared check held.
    Pass,
    /// NB — refuted: at least one check failed outright, with why.
    Fail { reasons: Vec<String> },
    /// B/U — the superposition: not enough evidence to say either way.
    Inconclusive { reason: String },
}

impl Verdict {
    /// Neither `Fail` nor `Inconclusive` may emit — only `Pass` does. No force flag, matching
    /// Auto's own gate exactly.
    #[must_use]
    pub fn blocks_emit(&self) -> bool {
        !matches!(self, Verdict::Pass)
    }

    /// Combine several verdicts under Auto's own rule: Fail beats Inconclusive beats Pass — the
    /// weakest evidence wins, never the strongest (a single refuted check outweighs any number of
    /// passing ones).
    #[must_use]
    pub fn combine(verdicts: Vec<Verdict>) -> Verdict {
        // `any_fail` is tracked explicitly, NOT inferred from `all_fail_reasons.is_empty()` — a
        // `Fail` can legitimately carry an empty `reasons` list (e.g. a threshold check that
        // requires >100% agreement: every witness matches, so there's nothing to name as a
        // mismatch, yet the check still fails on the raw arithmetic). Inferring "was there a
        // Fail?" from "are there any reasons?" silently drops exactly that Fail — a real bug this
        // fixes, found via `ratchet.rs`'s own "unreachable contract" test actually installing a
        // unit it should have refused.
        let mut any_fail = false;
        let mut all_fail_reasons = Vec::new();
        let mut inconclusive_reason = None;
        for v in verdicts {
            match v {
                Verdict::Fail { reasons } => {
                    any_fail = true;
                    all_fail_reasons.extend(reasons);
                }
                Verdict::Inconclusive { reason } => {
                    inconclusive_reason.get_or_insert(reason);
                }
                Verdict::Pass => {}
            }
        }
        if any_fail {
            Verdict::Fail {
                reasons: all_fail_reasons,
            }
        } else if let Some(reason) = inconclusive_reason {
            Verdict::Inconclusive { reason }
        } else {
            Verdict::Pass
        }
    }
}

/// Exact differential replay (Auto's own default, `spec/artifact.md` §7): does the compiled unit   CITATION-EXEMPT: Auto's own spec, a tree outside `fold`
/// reproduce EVERY witnessed input's recorded class exactly? A unit's own witnesses should always
/// pass this (differential parity was measured at 100.0% earlier this session) — a failure here
/// means the unit and its own training data have drifted apart, which should never happen and is
/// exactly the kind of thing this gate exists to catch.
#[must_use]
pub fn differential_replay(unit: &AutoUnit, witnesses: &[Witness]) -> Verdict {
    if witnesses.is_empty() {
        return Verdict::Inconclusive {
            reason: "no witnessed inputs to replay".into(),
        };
    }
    let mut reasons = Vec::new();
    for w in witnesses {
        match unit.decide(&w.text) {
            Decision::FastPath { class, .. } if class == w.class => {}
            Decision::FastPath { class, .. } => {
                reasons.push(format!(
                    "{:?}: replayed class {class}, recorded class {}",
                    w.text, w.class
                ));
            }
            Decision::Deopt => {
                reasons.push(format!(
                    "{:?}: guard tripped replaying its own witness",
                    w.text
                ));
            }
            // `AutoUnit::decide` only ever returns `FastPath`/`Deopt` — `Score`/`Noul` come from
            // the separate `decide_score`/`decide_noul` reads, never from `decide` itself.
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!(
                "AutoUnit::decide never returns Score/Noul; those come from decide_score/decide_noul"
            ),
        }
    }
    if reasons.is_empty() {
        Verdict::Pass
    } else {
        Verdict::Fail { reasons }
    }
}

/// Differential replay with a declared minimum agreement threshold instead of requiring exact
/// 100% match — Auto's own ADR-0018 escape hatch, reproduced with its exact pure-integer-math
/// rule (`matched*1000 >= milli*eligible`, no float division to drift across platforms).
#[must_use]
pub fn differential_replay_thresholded(
    unit: &AutoUnit,
    witnesses: &[Witness],
    min_agreement_milli: u32,
) -> Verdict {
    if witnesses.is_empty() {
        return Verdict::Inconclusive {
            reason: "no witnessed inputs to replay".into(),
        };
    }
    let mut matched: u64 = 0;
    let mut mismatches = Vec::new();
    for w in witnesses {
        match unit.decide(&w.text) {
            Decision::FastPath { class, .. } if class == w.class => matched += 1,
            Decision::FastPath { class, .. } => {
                mismatches.push(format!("{:?}: got {class} want {}", w.text, w.class))
            }
            Decision::Deopt => mismatches.push(format!(
                "{:?}: guard tripped replaying its own witness",
                w.text
            )),
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!(
                "AutoUnit::decide never returns Score/Noul; those come from decide_score/decide_noul"
            ),
        }
    }
    let eligible = witnesses.len() as u64;
    if matched * 1000 >= u64::from(min_agreement_milli) * eligible {
        Verdict::Pass
    } else {
        // Every witness can match (`mismatches` empty) and this still fails, if
        // `min_agreement_milli` itself demands more than 100% -- an honest Fail always names why,
        // so this case gets its own reason rather than shipping an empty-but-still-failing list.
        if mismatches.is_empty() {
            mismatches.push(format!(
                "{matched}/{eligible} witnesses matched (100%), but the declared threshold {min_agreement_milli} \
                 milli ({}%) is mathematically unreachable",
                f64::from(min_agreement_milli) / 10.0
            ));
        }
        Verdict::Fail {
            reasons: mismatches,
        }
    }
}

/// A regex-based SCOPE check — Auto's own closed-set `regex` contract property, restood with
/// `tregex` (this session's own zero-dependency, streaming-law regex engine — already built,
/// already tested, reused here rather than pulling in the `regex` crate or hand-rolling a
/// matcher, per Axiom XVII): every witness recorded under `class` must match `pattern`, catching
/// a witness that doesn't actually belong to the domain it was recorded under — a real check on
/// the recorded DATA's shape, not just the model's replay behavior.
#[must_use]
pub fn regex_scope_check(witnesses: &[Witness], class: usize, pattern: &str) -> Verdict {
    let re = match apeiron::map::hashtrinity::tregex::Regex::new(pattern) {
        Ok(r) => r,
        Err(e) => {
            return Verdict::Inconclusive {
                reason: format!("invalid regex pattern {pattern:?}: {e}"),
            }
        }
    };
    let mut reasons = Vec::new();
    let mut checked = 0usize;
    for w in witnesses {
        if w.class != class {
            continue;
        }
        checked += 1;
        if !re.is_match(w.text.as_bytes()) {
            reasons.push(format!(
                "{:?}: class {class} witness doesn't match scope pattern {pattern:?}",
                w.text
            ));
        }
    }
    if checked == 0 {
        Verdict::Inconclusive {
            reason: format!("no witnesses recorded for class {class} to check"),
        }
    } else if reasons.is_empty() {
        Verdict::Pass
    } else {
        Verdict::Fail { reasons }
    }
}

/// The declared checks an emitted [`AutoUnit`] must clear — Auto's own TOML contract, narrowed to
/// what this crate can actually verify: differential agreement, holdout generalization, and a
/// per-class regex scope check (`tregex`-backed). Auto's richer property language beyond regex
/// (`len_range`/`num_range`/`json_has_keys`/`one_of`) stays a real, named, unbuilt gap rather than
/// a half-implementation.
#[derive(Clone, Debug, Default)]
pub struct Contract {
    /// Minimum differential agreement on the witness set, in thousandths. `1000` = require exact
    /// replay of every witness (Auto's own default). `0` disables this check.
    pub min_differential_agreement_milli: u32,
    /// Minimum acceptable holdout-generalization accuracy, as measured by
    /// [`crate::auto::AutoUnit::holdout_accuracy`]. `0.0` disables this check.
    pub min_holdout_accuracy: f64,
    /// Per-class scope patterns: `(class, tregex pattern)` every witness of that class must
    /// match. Empty disables this check.
    pub scope_patterns: Vec<(usize, String)>,
}

impl Contract {
    /// The Auto-default contract: require exact differential replay, no holdout floor, no scope
    /// patterns declared.
    #[must_use]
    pub fn exact_replay() -> Self {
        Contract {
            min_differential_agreement_milli: 1000,
            ..Default::default()
        }
    }

    /// Run every declared check and combine the verdicts under Auto's own rule (Fail beats
    /// Inconclusive beats Pass).
    #[must_use]
    pub fn verify(&self, unit: &AutoUnit, witnesses: &[Witness]) -> Verdict {
        let mut verdicts = Vec::new();
        if self.min_differential_agreement_milli > 0 {
            verdicts.push(differential_replay_thresholded(
                unit,
                witnesses,
                self.min_differential_agreement_milli,
            ));
        }
        if self.min_holdout_accuracy > 0.0 {
            verdicts.push(match unit.holdout_accuracy() {
                Some(acc) if acc >= self.min_holdout_accuracy => Verdict::Pass,
                Some(acc) => Verdict::Fail {
                    reasons: vec![format!(
                        "holdout accuracy {acc:.3} < declared floor {:.3}",
                        self.min_holdout_accuracy
                    )],
                },
                None => Verdict::Inconclusive {
                    reason: "no holdout check ran during distillation".into(),
                },
            });
        }
        for (class, pattern) in &self.scope_patterns {
            verdicts.push(regex_scope_check(witnesses, *class, pattern));
        }
        Verdict::combine(verdicts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto::DistillConfig;

    fn ticket_witnesses() -> Vec<Witness> {
        vec![
            Witness {
                text: "why was I charged twice for my card".into(),
                class: 0,
            },
            Witness {
                text: "my invoice shows the wrong amount".into(),
                class: 0,
            },
            Witness {
                text: "the app crashes when I open settings".into(),
                class: 1,
            },
            Witness {
                text: "clicking save throws an error".into(),
                class: 1,
            },
            Witness {
                text: "please add dark mode support".into(),
                class: 2,
            },
            Witness {
                text: "add an export to CSV option".into(),
                class: 2,
            },
        ]
    }

    #[test]
    fn a_units_own_witnesses_pass_exact_differential_replay() {
        let ws = ticket_witnesses();
        let unit = AutoUnit::distill(&ws, &DistillConfig::default()).unwrap();
        assert_eq!(differential_replay(&unit, &ws), Verdict::Pass);
    }

    #[test]
    fn no_witnesses_is_inconclusive_not_pass_or_fail() {
        let ws = ticket_witnesses();
        let unit = AutoUnit::distill(&ws, &DistillConfig::default()).unwrap();
        assert!(matches!(
            differential_replay(&unit, &[]),
            Verdict::Inconclusive { .. }
        ));
    }

    #[test]
    fn contract_exact_replay_requires_exact_replay_and_passes_on_witnessed_data() {
        let ws = ticket_witnesses();
        let unit = AutoUnit::distill(&ws, &DistillConfig::default()).unwrap();
        let contract = Contract::exact_replay();
        assert_eq!(contract.verify(&unit, &ws), Verdict::Pass);
        assert!(!contract.verify(&unit, &ws).blocks_emit());
    }

    #[test]
    fn contract_default_disables_every_check_and_trivially_passes() {
        // Contract::default() (all-zero) declares NO checks -- Verdict::combine([]) = Pass. This
        // is the honest, un-opinionated base a caller builds a real contract from, distinct from
        // Contract::exact_replay()'s meaningful default -- never confuse the two.
        let ws = ticket_witnesses();
        let unit = AutoUnit::distill(&ws, &DistillConfig::default()).unwrap();
        assert_eq!(Contract::default().verify(&unit, &ws), Verdict::Pass);
    }

    #[test]
    fn contract_with_unreachable_holdout_floor_fails_and_blocks_emit() {
        let ws = ticket_witnesses();
        let cfg = DistillConfig {
            holdout_frac: 0.3,
            min_holdout_accuracy: 0.0,
            ..Default::default()
        };
        let unit = AutoUnit::distill(&ws, &cfg).unwrap();
        let contract = Contract {
            min_differential_agreement_milli: 1000,
            min_holdout_accuracy: 1.01,
            ..Default::default()
        };
        let verdict = contract.verify(&unit, &ws);
        assert!(matches!(verdict, Verdict::Fail { .. }));
        assert!(verdict.blocks_emit());
    }

    #[test]
    fn regex_scope_check_passes_when_every_class_witness_matches() {
        let ws = ticket_witnesses();
        let verdict = regex_scope_check(&ws, 0, "charged|invoice|payment|card");
        assert_eq!(verdict, Verdict::Pass);
    }

    #[test]
    fn regex_scope_check_fails_on_a_witness_outside_the_declared_pattern() {
        let mut ws = ticket_witnesses();
        ws.push(Witness {
            text: "what a lovely sunny day today".into(),
            class: 0,
        }); // doesn't belong
        let verdict = regex_scope_check(&ws, 0, "charged|invoice|payment|card");
        assert!(matches!(verdict, Verdict::Fail { .. }));
    }

    #[test]
    fn regex_scope_check_is_inconclusive_when_the_class_has_no_witnesses() {
        let ws = ticket_witnesses();
        assert!(matches!(
            regex_scope_check(&ws, 99, "anything"),
            Verdict::Inconclusive { .. }
        ));
    }

    #[test]
    fn contract_combines_differential_and_scope_checks() {
        let ws = ticket_witnesses();
        let unit = AutoUnit::distill(&ws, &DistillConfig::default()).unwrap();
        let contract = Contract {
            min_differential_agreement_milli: 1000,
            scope_patterns: vec![(0, "charged|invoice|payment|card".to_string())],
            ..Default::default()
        };
        assert_eq!(contract.verify(&unit, &ws), Verdict::Pass);
    }

    #[test]
    fn fail_beats_inconclusive_when_combined() {
        let combined = Verdict::combine(vec![
            Verdict::Inconclusive {
                reason: "no data".into(),
            },
            Verdict::Fail {
                reasons: vec!["mismatch".into()],
            },
            Verdict::Pass,
        ]);
        assert!(matches!(combined, Verdict::Fail { .. }));
    }

    #[test]
    fn a_fail_with_empty_reasons_still_blocks_emit_when_combined() {
        // Regression: `Verdict::combine` used to infer "was there a Fail?" from whether the
        // accumulated reasons list was non-empty -- which silently dropped a `Fail { reasons: [] }`
        // (a real, producible case: `differential_replay_thresholded` with a >100% threshold and
        // perfect agreement has nothing to name as a mismatch, yet the check still fails on the
        // raw arithmetic). Found via `ratchet.rs`'s own gating test actually installing a unit
        // that should have been refused.
        let combined = Verdict::combine(vec![Verdict::Pass, Verdict::Fail { reasons: vec![] }]);
        assert!(matches!(combined, Verdict::Fail { .. }));
        assert!(combined.blocks_emit());
    }

    #[test]
    fn an_unreachable_threshold_fails_even_with_perfect_agreement_and_names_why() {
        let ws = ticket_witnesses();
        let unit = AutoUnit::distill(&ws, &DistillConfig::default()).unwrap();
        // 1001 milli = 100.1% -- mathematically unreachable regardless of how well the unit fits.
        let verdict = differential_replay_thresholded(&unit, &ws, 1001);
        match verdict {
            Verdict::Fail { reasons } => assert!(
                !reasons.is_empty(),
                "a Fail must always be able to explain itself"
            ),
            other => panic!("expected Fail, got {other:?}"),
        }
    }
}
