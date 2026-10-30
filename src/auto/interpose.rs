//! `auto::interpose` — make the model's reasoning *mechanically irrelevant* where an answer is derivable.
//!
//! ## Why instruction-following is the wrong lever
//!
//! Measured on the local LFM2.5-8B-A1B at `temperature=0`, one task, three request shapes:
//!
//! | shape | reasoning chars | tokens | result |
//! |---|---:|---:|---|
//! | prose | 1,693 | 429 | `…/src/lex.rs` — **the wrong file** |
//! | + function-calling schema | 2,717 (**+60%**) | 668 | `src/ast.rs` — relative, not absolute |
//! | + "do not deliberate" | 4,474 (**+164%**) | 1024 (capped) | **produced nothing** |
//!
//! Asking for less deliberation produced more of it, then produced nothing at all. So this module
//! does not ask. It sits at the **tool boundary**, where a model's output is already structured,
//! and applies the same rule to every model regardless of tier, vendor, or how well it follows
//! instructions:
//!
//! > If the answer is derivable from facts already in hand, the derivation is the answer.
//!
//! Frontier models are not exempt. The 429-token run above named the wrong file; being larger does
//! not make a model's guess about a path join better than the join.
//!
//! ## The four outcomes, and why `Confirmed` is the valuable one
//!
//! | outcome | when | what it is for |
//! |---|---|---|
//! | [`Interposition::Preempted`] | derivable, model never ran | the saving |
//! | [`Interposition::Corrected`] | model answered, derivation disagreed | the **error caught** |
//! | [`Interposition::Confirmed`] | model answered, derivation agreed | a **witness** |
//! | [`Interposition::PassedThrough`] | nothing derivable | the honest majority |
//!
//! `Confirmed` looks like a no-op and is the point of the design. Each agreement is evidence that
//! *this* model handled *this* request correctly, which is precisely the witness
//! [`crate::auto::Guard`] needs to calibrate on. The measured blocker on routing anything to the
//! small tier has been that no guard is calibrated and the switchyard therefore escalates
//! everything; interposition manufactures that calibration set as a side effect of running
//! normally, from real traffic, with ground truth attached.
//!
//! ## Correction is not an override
//!
//! [`Interposition::Corrected`] fires only when a derivation exists — that is, when the answer was
//! never a matter of judgement. It never overrules a model on anything it was actually asked to
//! think about, because a solver that has no answer returns `None` and this passes through.
//!
//! Every correction is recorded with both values and the derivation, so a disagreement is a
//! reviewable event rather than a silent rewrite. A layer that silently corrected a model would be
//! indistinguishable from one that silently corrupted it.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::derive::{needs_reread, path_join, Answer};

/// What interposition did to one model-bound call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Interposition {
    /// Answered before the model ran.
    Preempted { answer: Answer },
    /// The model answered and the derivation disagreed. The derivation wins; both are kept.
    Corrected { model_said: String, answer: Answer },
    /// The model answered and the derivation agreed — a witness for guard calibration.
    Confirmed { answer: Answer },
    /// Nothing was derivable. The model's answer stands.
    PassedThrough,
}

impl Interposition {
    /// The value the caller should actually use, if interposition produced one.
    #[must_use]
    pub fn value(&self) -> Option<&str> {
        match self {
            Interposition::Preempted { answer }
            | Interposition::Corrected { answer, .. }
            | Interposition::Confirmed { answer } => Some(&answer.value),
            Interposition::PassedThrough => None,
        }
    }

    /// Did this avoid or fix a model call?
    #[must_use]
    pub fn intervened(&self) -> bool {
        !matches!(self, Interposition::PassedThrough)
    }

    /// Is this a witness that the model was right here?
    ///
    /// The calibration set is built from exactly these. A `Corrected` is the opposite evidence and
    /// must never be counted as a witness, or the guard would be calibrated on the model's errors.
    #[must_use]
    pub fn is_witness(&self) -> bool {
        matches!(self, Interposition::Confirmed { .. })
    }

    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Interposition::Preempted { .. } => "preempted",
            Interposition::Corrected { .. } => "corrected",
            Interposition::Confirmed { .. } => "confirmed",
            Interposition::PassedThrough => "passed-through",
        }
    }
}

/// The facts a session already holds, against which a call is checked.
#[derive(Clone, Debug, Default)]
pub struct Facts {
    /// Current working directory, absolute. Empty when unknown.
    pub cwd: String,
    /// Path already read this session.
    pub read_before: bool,
    /// A write to that path was observed since.
    pub wrote_since: bool,
    /// Could every writer have been observed? `false` forces a re-read — an unseen writer is the
    /// case that produced 4 wrong answers out of 6 when a cache tried to serve re-reads.
    pub saw_all_writers: bool,
}

/// A tool call about to be made, or just proposed by a model.
#[derive(Clone, Debug)]
pub struct Call<'a> {
    pub tool: &'a str,
    pub args: &'a [(String, String)],
}

impl<'a> Call<'a> {
    #[must_use]
    pub fn arg(&self, key: &str) -> Option<&str> {
        self.args
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

/// Derive the answer for a call, if the facts determine it.
///
/// This is the whole policy, and it is intentionally small: a shape is here only because a real
/// reasoning trace was measured burning tokens on it.
#[must_use]
pub fn derive_for(call: &Call<'_>, facts: &Facts) -> Option<Answer> {
    match call.tool {
        "Read" | "NotebookRead" => {
            let p = call.arg("file_path")?;
            if p.is_empty() {
                return None;
            }
            // A relative path with a known cwd is a join, not a judgement.
            if !p.starts_with('/') && !facts.cwd.is_empty() {
                return path_join(&facts.cwd, p);
            }
            None
        }
        // "should I read it again?" is a boolean over observed writes.
        "__reread_decision" => {
            needs_reread(facts.read_before, facts.wrote_since, facts.saw_all_writers)
        }
        _ => None,
    }
}

/// Apply interposition **before** any model runs.
#[must_use]
pub fn preempt(call: &Call<'_>, facts: &Facts) -> Interposition {
    match derive_for(call, facts) {
        Some(answer) => Interposition::Preempted { answer },
        None => Interposition::PassedThrough,
    }
}

/// Apply interposition to a call a model has **already** produced.
///
/// `model_value` is what the model put in the argument. Equality is compared on the derived
/// value, so a model that produced the right answer by a longer route is `Confirmed`, not
/// `Corrected` — the objective is a correct call, not an obedient one.
#[must_use]
pub fn check(call: &Call<'_>, facts: &Facts, model_value: &str) -> Interposition {
    match derive_for(call, facts) {
        None => Interposition::PassedThrough,
        Some(answer) => {
            if answer.value == model_value {
                Interposition::Confirmed { answer }
            } else {
                Interposition::Corrected {
                    model_said: model_value.to_string(),
                    answer,
                }
            }
        }
    }
}

/// Running tally over a stream of interpositions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub preempted: u64,
    pub corrected: u64,
    pub confirmed: u64,
    pub passed_through: u64,
}

impl Tally {
    pub fn record(&mut self, i: &Interposition) {
        match i {
            Interposition::Preempted { .. } => self.preempted += 1,
            Interposition::Corrected { .. } => self.corrected += 1,
            Interposition::Confirmed { .. } => self.confirmed += 1,
            Interposition::PassedThrough => self.passed_through += 1,
        }
    }

    #[must_use]
    pub fn total(&self) -> u64 {
        self.preempted + self.corrected + self.confirmed + self.passed_through
    }

    /// Calls where interposition changed or avoided the outcome.
    #[must_use]
    pub fn intervention_rate(&self) -> f64 {
        if self.total() == 0 {
            return 0.0;
        }
        (self.preempted + self.corrected) as f64 / self.total() as f64
    }

    /// Of the calls a model answered AND a derivation existed for, how many it got right.
    ///
    /// `None` when no call was ever checked against a derivation — a model that was never checked
    /// has no measured accuracy, which is different from a perfect one.
    #[must_use]
    pub fn model_agreement(&self) -> Option<f64> {
        let checked = self.confirmed + self.corrected;
        if checked == 0 {
            return None;
        }
        Some(self.confirmed as f64 / checked as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    fn facts_at(cwd: &str) -> Facts {
        Facts {
            cwd: cwd.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn a_derivable_call_is_answered_before_the_model_runs() {
        let a = args(&[("file_path", "src/ast.rs")]);
        let call = Call {
            tool: "Read",
            args: &a,
        };
        let i = preempt(&call, &facts_at("/home/u/proj"));
        assert_eq!(i.value(), Some("/home/u/proj/src/ast.rs"));
        assert_eq!(i.label(), "preempted");
    }

    #[test]
    fn the_models_measured_error_is_caught_and_corrected() {
        // The real probe: 429 reasoning tokens produced `/home/u/proj/src/lex.rs` when the file
        // asked for was ast.rs. A larger model does not make a guess about a join better than the
        // join.
        let a = args(&[("file_path", "src/ast.rs")]);
        let call = Call {
            tool: "Read",
            args: &a,
        };
        let i = check(&call, &facts_at("/home/u/proj"), "/home/u/proj/src/lex.rs");
        match &i {
            Interposition::Corrected { model_said, answer } => {
                assert_eq!(model_said, "/home/u/proj/src/lex.rs");
                assert_eq!(answer.value, "/home/u/proj/src/ast.rs");
                assert!(!answer.because.is_empty(), "the derivation is reviewable");
            }
            other => panic!("expected a correction, got {other:?}"),
        }
        assert!(
            !i.is_witness(),
            "an error must never become a calibration witness"
        );
    }

    #[test]
    fn agreement_produces_a_witness_for_guard_calibration() {
        let a = args(&[("file_path", "src/ast.rs")]);
        let call = Call {
            tool: "Read",
            args: &a,
        };
        let i = check(&call, &facts_at("/home/u/proj"), "/home/u/proj/src/ast.rs");
        assert_eq!(i.label(), "confirmed");
        assert!(
            i.is_witness(),
            "this is how the calibration set gets built from real traffic"
        );
    }

    #[test]
    fn a_right_answer_reached_the_long_way_is_confirmed_not_corrected() {
        // The objective is a correct call, not an obedient one — 2,717 reasoning chars that land
        // on the right path are still the right path.
        let a = args(&[("file_path", "./src/../src/ast.rs")]);
        let call = Call {
            tool: "Read",
            args: &a,
        };
        let i = check(&call, &facts_at("/home/u/proj"), "/home/u/proj/src/ast.rs");
        assert_eq!(i.label(), "confirmed");
    }

    #[test]
    fn nothing_derivable_passes_through_untouched() {
        let a = args(&[("command", "cargo build")]);
        let call = Call {
            tool: "Bash",
            args: &a,
        };
        assert_eq!(
            preempt(&call, &facts_at("/home/u")),
            Interposition::PassedThrough
        );
        assert_eq!(
            check(&call, &facts_at("/home/u"), "anything"),
            Interposition::PassedThrough,
            "a model is never overruled on something it was actually asked to think about"
        );
    }

    #[test]
    fn an_absolute_path_is_not_second_guessed() {
        // Already absolute: there is no join to perform, so there is nothing to derive.
        let a = args(&[("file_path", "/etc/hosts")]);
        let call = Call {
            tool: "Read",
            args: &a,
        };
        assert_eq!(
            preempt(&call, &facts_at("/home/u")),
            Interposition::PassedThrough
        );
    }

    #[test]
    fn an_unknown_cwd_derives_nothing_rather_than_guessing_a_root() {
        let a = args(&[("file_path", "src/ast.rs")]);
        let call = Call {
            tool: "Read",
            args: &a,
        };
        assert_eq!(
            preempt(&call, &Facts::default()),
            Interposition::PassedThrough
        );
    }

    #[test]
    fn the_reread_decision_is_derived_not_deliberated() {
        let call = Call {
            tool: "__reread_decision",
            args: &[],
        };
        let f = Facts {
            read_before: true,
            wrote_since: false,
            saw_all_writers: true,
            ..Default::default()
        };
        assert_eq!(preempt(&call, &f).value(), Some("no"));

        let unseen = Facts {
            saw_all_writers: false,
            ..f.clone()
        };
        assert_eq!(preempt(&call, &unseen).value(), Some("yes"));
    }

    #[test]
    fn the_tally_separates_witnesses_from_errors() {
        let mut t = Tally::default();
        let a = args(&[("file_path", "src/ast.rs")]);
        let call = Call {
            tool: "Read",
            args: &a,
        };
        let f = facts_at("/home/u/proj");

        for _ in 0..8 {
            t.record(&check(&call, &f, "/home/u/proj/src/ast.rs"));
        }
        for _ in 0..2 {
            t.record(&check(&call, &f, "/home/u/proj/src/lex.rs"));
        }
        t.record(&Interposition::PassedThrough);

        assert_eq!(t.confirmed, 8);
        assert_eq!(t.corrected, 2);
        assert!((t.model_agreement().expect("checked") - 0.8).abs() < 1e-9);
    }

    #[test]
    fn an_unchecked_model_has_no_measured_accuracy_not_a_perfect_one() {
        let mut t = Tally::default();
        t.record(&Interposition::PassedThrough);
        assert_eq!(t.model_agreement(), None);
        assert_eq!(t.intervention_rate(), 0.0);
    }
}
