//! `cascade` — the frozen cascade: accept confident, escalate (deopt) the rest.
//!
//! This is the JEV paper's framing restood for `modelfold::auto`:
//!
//! - The paper escalates low-confidence Jev calls to a higher-quality judge
//!   (another LLM call, paid). We do not have that judge, so cascade here is
//!   strictly "accept confident, refuse the rest" — disclosed as such in
//!   `report.md`.
//! - "Confident" is read off the SAME distribution `AutoUnit::decide_score`
//!   publishes (1 − normalized Shannon entropy, see
//!   `modelfold::auto::Decision::Score::confidence`).
//! - The threshold the cascade compares against is the calibrated split-
//!   conformal threshold `AutoUnit::guard().threshold()` — the same scalar
//!   that gates admission, applied now to confidence instead of distance.
//!   The "substrate is the same in spirit" claim in the task lives here.

use modelfold::auto::{AutoUnit, Decision};

/// One row in the cascade report: whatever the unit's admission decision
/// was, the confidence we measured, and what the cascade did with it. The
/// caller (run_eval) aggregates these into accuracy / refuse-rate columns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CascadeVerdict {
    /// Both guard admitted AND confidence >= threshold: accept fully.
    Accept { confidence: f64 },
    /// Guard admitted but confidence < threshold: in JEV's framing this
    /// would escalate to a stronger judge. We don't have one, so this
    /// becomes a refusal. Distinct from GuardTrip — the unit HAD an opinion,
    /// the cascade just didn't trust it.
    Escalate { confidence: f64 },
    /// Guard tripped (Distribution-free, exchangeability-conditional OOD
    /// test failed): distribution-free refusal, by construction.
    GuardTrip,
}

/// Run the frozen cascade on one text. Returns the verdict; the caller
/// looks up the unit's argmax class separately (`unit.decide`) when the
/// verdict is `Accept`. The `decide_score` path is used to recover both
/// the guard-trip signal (it returns `None` when the guard trips) and the
/// calibrated confidence scalar — keeping the cascade on a single
/// primitive read at request time.
pub fn cascade(unit: &AutoUnit, text: &str, confidence_min: f64) -> CascadeVerdict {
    match unit.decide_score(text) {
        Some(Decision::Score { confidence, .. }) => {
            if confidence >= confidence_min {
                CascadeVerdict::Accept { confidence }
            } else {
                CascadeVerdict::Escalate { confidence }
            }
        }
        // `decide_score` only returns Some(Score { .. }) (by construction
        // in `modelfold/src/auto/mod.rs:decide_score`); the other variants
        // cannot appear. Treat them as guard-trip-equivalent refusals
        // (never silently trust an unexpected primitive).
        Some(_) => CascadeVerdict::GuardTrip,
        None => CascadeVerdict::GuardTrip,
    }
}
