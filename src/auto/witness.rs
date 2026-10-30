//! `auto::witness` — turn interposition's agreements into the guard's calibration set.
//!
//! ## The gap this closes
//!
//! Two finished pieces were not connected, and the disconnection is why neither paid:
//!
//! - [`crate::auto::interpose`] checks a model's tool call against a derivation and reports
//!   `Confirmed` when they agree — *"evidence that this model handled this request correctly,
//!   which is precisely the witness [`crate::auto::Guard`] needs to calibrate on."*
//! - [`crate::auto::switchyard::Switchyard::calibrated_on`] takes exactly such a set and builds
//!   the guard whose admission decides whether a cheap tier may serve.
//!
//! Nothing called either. So no witnesses existed, no guard was calibrated, and — by
//! `switchyard`'s own rule that *"with no calibrated guard there is no evidence a small model
//! suffices, so take the most capable eligible endpoint"* — **every request escalated to the
//! frontier tier**. The local 8B endpoint at 168 tok/s sat idle behind a guard that had nothing
//! to say, and the routing work could not pay for itself no matter how good the routing was.
//!
//! This module is the join: observe calls as they happen, keep the agreements, and hand them to
//! the switchyard. The calibration set is then manufactured from real traffic with ground truth
//! attached, rather than assembled by hand or guessed at.
//!
//! ## Only agreements calibrate, and that is not a detail
//!
//! [`Interposition::is_witness`] is `Confirmed` alone. A `Corrected` is the model getting it
//! *wrong* — calibrating on those would teach the guard that requests the model fails are
//! requests it handles, which is precisely backwards and would route more work to a tier that
//! cannot do it. `Preempted` is not a witness either: the model never ran, so nothing was
//! learned about the model. This module records all four for the tally but admits only
//! `Confirmed` to the set.
//!
//! ## Why it persists
//!
//! A calibration set is only meaningful once it is large enough to be a distribution rather than
//! an anecdote, and a session is far shorter than that. Witnesses are appended to disk so they
//! accumulate across restarts — the same reason `ProviderBreaker` persists its health. A
//! calibration set that resets on restart would keep the guard permanently uncalibrated, which is
//! the exact state this module exists to leave.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::interpose::{Call, Facts, Interposition, Tally};

/// The witness corpus: request texts a model demonstrably handled correctly.
#[derive(Clone, Debug, Default)]
pub struct WitnessLog {
    witnesses: Vec<String>,
    tally: Tally,
}

impl WitnessLog {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Observe one model-answered call: check it against the derivation, record the outcome, and
    /// keep the request text if the model was right.
    ///
    /// Returns the [`Interposition`] so the caller can act on a `Corrected` — a correction is a
    /// reviewable event, not something this module should swallow.
    pub fn observe(
        &mut self,
        call: &Call<'_>,
        facts: &Facts,
        model_value: &str,
        request_text: &str,
    ) -> Interposition {
        let outcome = crate::auto::interpose::check(call, facts, model_value);
        self.tally.record(&outcome);
        if outcome.is_witness() {
            self.witnesses.push(request_text.to_string());
        }
        outcome
    }

    /// Record an interposition observed elsewhere (e.g. a `preempt` on the dispatch path), so the
    /// tally reflects all traffic rather than only the checked subset.
    pub fn record(&mut self, outcome: &Interposition, request_text: &str) {
        self.tally.record(outcome);
        if outcome.is_witness() {
            self.witnesses.push(request_text.to_string());
        }
    }

    #[must_use]
    pub fn witnesses(&self) -> &[String] {
        &self.witnesses
    }

    #[must_use]
    pub fn tally(&self) -> &Tally {
        &self.tally
    }

    /// Whether the set is large enough to calibrate on.
    ///
    /// A guard fitted to three examples is not a measurement, and admitting on it would route
    /// real work to a cheap tier on the strength of an anecdote. The floor is a judgement, so it
    /// is the CALLER's — this only answers the question.
    #[must_use]
    pub fn is_sufficient(&self, floor: usize) -> bool {
        self.witnesses.len() >= floor
    }

    /// Calibrate a switchyard's guard on this set, if it is large enough.
    ///
    /// Returns the switchyard unchanged when it is not — refusing to calibrate leaves the
    /// switchyard escalating, which is the safe direction. Silently calibrating on too little
    /// would send work to a tier nothing has shown can handle it.
    #[must_use]
    pub fn calibrate(
        &self,
        switchyard: crate::auto::switchyard::Switchyard,
        floor: usize,
        alpha_milli: u32,
    ) -> (crate::auto::switchyard::Switchyard, bool) {
        if !self.is_sufficient(floor) {
            return (switchyard, false);
        }
        (switchyard.calibrated_on(&self.witnesses, alpha_milli), true)
    }

    /// Serialise the witness corpus, one request per line.
    ///
    /// Newlines inside a request would corrupt the line framing, so they are escaped rather than
    /// dropped: a truncated witness is a different request, and calibrating on requests that were
    /// never made is worse than having fewer of them.
    #[must_use]
    pub fn to_lines(&self) -> String {
        self.witnesses
            .iter()
            .map(|w| w.replace('\\', "\\\\").replace('\n', "\\n"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Load a corpus written by [`to_lines`](Self::to_lines).
    ///
    /// The tally is NOT restored: it counts what this process observed, and inventing history for
    /// it would make `model_agreement` a number about no particular run.
    #[must_use]
    pub fn from_lines(text: &str) -> Self {
        let witnesses = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| unescape(l))
            .collect();
        Self {
            witnesses,
            tally: Tally::default(),
        }
    }
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('\\') => out.push('\\'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto::switchyard::{Endpoint, Need, Switchyard, Tier};

    fn args(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    fn facts() -> Facts {
        Facts {
            cwd: "/home/u/proj".into(),
            ..Facts::default()
        }
    }

    #[test]
    fn a_model_that_agrees_becomes_a_witness() {
        let mut log = WitnessLog::new();
        let a = args(&[("file_path", "src/ast.rs")]);
        let call = Call {
            tool: "Read",
            args: &a,
        };
        // The model produced the same absolute path the join derives.
        let out = log.observe(
            &call,
            &facts(),
            "/home/u/proj/src/ast.rs",
            "read src/ast.rs",
        );
        assert!(
            out.is_witness(),
            "agreement must witness, got {}",
            out.label()
        );
        assert_eq!(log.witnesses(), &["read src/ast.rs".to_string()]);
        assert_eq!(log.tally().confirmed, 1);
    }

    /// The rule that keeps the guard honest: a model that got it WRONG must never enter the
    /// calibration set, or the guard learns that requests the model fails are requests it handles.
    #[test]
    fn a_correction_is_never_a_witness() {
        let mut log = WitnessLog::new();
        let a = args(&[("file_path", "src/ast.rs")]);
        let call = Call {
            tool: "Read",
            args: &a,
        };
        // The measured failure from interpose's own doc: the model named the wrong file.
        let out = log.observe(
            &call,
            &facts(),
            "/home/u/proj/src/lex.rs",
            "read src/ast.rs",
        );
        assert!(!out.is_witness());
        assert_eq!(out.label(), "corrected");
        assert!(
            log.witnesses().is_empty(),
            "an error must not calibrate anything"
        );
        assert_eq!(log.tally().corrected, 1);
        assert_eq!(log.tally().model_agreement(), Some(0.0));
    }

    #[test]
    fn calibration_is_refused_below_the_floor() {
        let sy = || {
            Switchyard::new(vec![
                Endpoint::new(
                    "local",
                    "http://127.0.0.1:8081/v1",
                    Tier::Small,
                    161_000,
                    true,
                ),
                Endpoint::new("frontier", "https://f/v1", Tier::Frontier, 200_000, true),
            ])
        };
        let mut log = WitnessLog::new();
        let a = args(&[("file_path", "src/ast.rs")]);
        let call = Call {
            tool: "Read",
            args: &a,
        };
        log.observe(&call, &facts(), "/home/u/proj/src/ast.rs", "read one");

        // One witness is an anecdote: refuse, and leave the switchyard escalating.
        let (sy_uncal, did) = log.calibrate(sy(), 32, 100);
        assert!(!did, "must not calibrate on a handful");
        // Uncalibrated, switchyard takes the most capable eligible endpoint — silence is not assent.
        assert_eq!(
            sy_uncal.route(&Need::new("anything", 1_000)).tier(),
            Some(Tier::Frontier)
        );

        // With enough witnesses it calibrates.
        for i in 0..64 {
            log.record(
                &crate::auto::interpose::Interposition::Confirmed {
                    answer: crate::auto::derive::path_join("/home/u/proj", "src/ast.rs")
                        .expect("absolute"),
                },
                &format!("read file {i}"),
            );
        }
        let (_sy_cal, did) = log.calibrate(sy(), 32, 100);
        assert!(did, "a real set must calibrate");
    }

    #[test]
    fn a_witness_survives_the_round_trip_including_newlines() {
        let mut log = WitnessLog::new();
        log.record(
            &crate::auto::interpose::Interposition::Confirmed {
                answer: crate::auto::derive::path_join("/a", "b.rs").expect("absolute"),
            },
            "line one\nline two\\three",
        );
        let restored = WitnessLog::from_lines(&log.to_lines());
        assert_eq!(
            restored.witnesses(),
            &["line one\nline two\\three".to_string()],
            "a mangled witness is a request that was never made"
        );
    }

    #[test]
    fn a_restored_log_does_not_invent_a_tally() {
        let mut log = WitnessLog::new();
        log.record(
            &crate::auto::interpose::Interposition::Confirmed {
                answer: crate::auto::derive::path_join("/a", "b.rs").expect("absolute"),
            },
            "w",
        );
        let restored = WitnessLog::from_lines(&log.to_lines());
        assert_eq!(restored.witnesses().len(), 1);
        assert_eq!(
            restored.tally().model_agreement(),
            None,
            "a restored corpus has no measured agreement for THIS run"
        );
    }
}
