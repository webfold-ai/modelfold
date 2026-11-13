//! Auto's spend-cap ledger (M13: "the spend guardrail is hard — cap-0 refuses pre-send with a
//! real key loaded; every paid call is ledgered"), restood on `Song/Table.lean`'s proven **`count`**
//! merge (`Table.count : Nat -> Nat -> Nat := (·+·)`, "combine — counts, histograms, sums"): every
//! recorded spend is an ACCUMULATE, never an overwrite, so `apeiron::map::hashtrinity::Table`'s `add`/`count`
//! (the count merge's Rust rung) is the exact right primitive here, not a bespoke counter.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use apeiron::map::hashtrinity::Table;

/// A spend ledger: micro-dollars spent, accumulated per purpose (Auto's own M13 ledgers by
/// purpose/model — `oracle-call`, `judge-call`, ...), checked against one hard total cap.
pub struct Ledger {
    spent_micro: Table<String, i64>,
    cap_micro: i64,
}

/// Why [`Ledger::try_spend`] refused — the call never happened; this is a pre-send refusal, not a
/// post-hoc report.
#[derive(Debug, Clone, PartialEq)]
pub struct SpendRefused {
    pub purpose: String,
    pub spent_so_far: i64,
    pub attempted: i64,
    pub cap: i64,
}

impl Ledger {
    #[must_use]
    pub fn new(cap_micro: i64) -> Self {
        Ledger {
            spent_micro: Table::default(),
            cap_micro,
        }
    }

    /// The hard check BEFORE spending, not after: would this call, added to everything already
    /// spent across every purpose (the cap is total, matching Auto's own single spend cap), push
    /// past the declared cap? A cap of `0` refuses every call, matching Auto's own fail-closed
    /// default. Only records the spend if it's actually allowed.
    pub fn try_spend(
        &mut self,
        purpose: impl Into<String>,
        micro: i64,
    ) -> Result<(), SpendRefused> {
        let purpose = purpose.into();
        let spent_so_far = self.total_spent();
        if spent_so_far + micro > self.cap_micro {
            return Err(SpendRefused {
                purpose,
                spent_so_far,
                attempted: micro,
                cap: self.cap_micro,
            });
        }
        self.spent_micro.add(purpose, micro);
        Ok(())
    }

    /// Total spent across every purpose — the count merge's fold over the whole table.
    #[must_use]
    pub fn total_spent(&self) -> i64 {
        self.spent_micro.iter().map(|(_, v)| *v).sum()
    }

    #[must_use]
    pub fn spent_on(&self, purpose: &str) -> i64 {
        self.spent_micro.count(&purpose.to_string())
    }

    #[must_use]
    pub fn cap_micro(&self) -> i64 {
        self.cap_micro
    }

    #[must_use]
    pub fn remaining(&self) -> i64 {
        (self.cap_micro - self.total_spent()).max(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spend_within_cap_is_recorded_and_accumulates() {
        let mut ledger = Ledger::new(100);
        assert!(ledger.try_spend("oracle-call", 30).is_ok());
        assert!(ledger.try_spend("oracle-call", 40).is_ok());
        assert_eq!(ledger.spent_on("oracle-call"), 70);
        assert_eq!(ledger.total_spent(), 70);
        assert_eq!(ledger.remaining(), 30);
    }

    #[test]
    fn spend_over_cap_refuses_pre_send_and_records_nothing() {
        let mut ledger = Ledger::new(100);
        ledger.try_spend("oracle-call", 90).unwrap();
        let refused = ledger.try_spend("oracle-call", 20).unwrap_err();
        assert_eq!(
            refused,
            SpendRefused {
                purpose: "oracle-call".into(),
                spent_so_far: 90,
                attempted: 20,
                cap: 100
            }
        );
        // the refused call must NOT have been recorded
        assert_eq!(ledger.total_spent(), 90);
    }

    #[test]
    fn zero_cap_refuses_every_call_fail_closed() {
        let mut ledger = Ledger::new(0);
        assert!(ledger.try_spend("anything", 1).is_err());
        assert_eq!(ledger.total_spent(), 0);
    }

    #[test]
    fn cap_is_total_across_purposes_not_per_purpose() {
        let mut ledger = Ledger::new(50);
        ledger.try_spend("oracle-call", 30).unwrap();
        // a DIFFERENT purpose still counts against the SAME total cap
        let refused = ledger.try_spend("judge-call", 30).unwrap_err();
        assert_eq!(refused.spent_so_far, 30);
    }
}
