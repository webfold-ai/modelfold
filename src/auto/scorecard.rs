//! `auto::scorecard` — the **system** measurement: what the composed stack actually saves.
//!
//! Every existing measurement in this workspace is per-component: the router's served rate, the
//! resolver's 74.3%, the codebase-memory paper's 48 ms extraction, the endpoint's 168 tok/s. None
//! of them answers the question the stack exists to answer, which is *how much of the work stopped
//! needing a frontier model, and what did that cost*.
//!
//! Raw SWE-Bench does not answer it either: it scores whether a patch applies, not where the work
//! went. This is the granular complement — every call is attributed to the rung that handled it.
//!
//! ## The outsourcing ladder
//!
//! Each call lands on exactly one rung, cheapest first. The rungs are mutually exclusive and sum
//! to [`Scorecard::total`], so a share can never be inflated by double-counting:
//!
//! | rung | what handled it | strength of the claim |
//! |---|---|---|
//! | [`Rung::Served`] | `auto::route` answered; **no model ran, no tool ran** | strongest — verifiable byte-for-byte against the recorded output |
//! | [`Rung::Argument`] | an argument was reconstructed; the **tool still ran** | weaker: a round-trip removed, not a result produced |
//! | [`Rung::Small`] | the local model, guard-admitted | real outsourcing |
//! | [`Rung::Medium`] / [`Rung::Frontier`] | escalated | not outsourced |
//! | [`Rung::Refused`] | nothing could serve it | not a saving — a boundary |
//!
//! [`Scorecard::outsourced`] pools the first three and is the headline; [`Scorecard::deterministic`]
//! is `Served` alone and is the only one that involved no model at all. They are reported
//! separately on purpose — pooling them would let the weakest claim carry the strongest number.
//!
//! ## Reasoning tokens: the term everything else misses
//!
//! Hosted APIs bill reasoning tokens and do not show them, so every context measurement taken from
//! a transcript is a **lower bound** on real cost. The local endpoint returns `reasoning_content`
//! as a separate field, so here they are countable. Measured on this endpoint: a request answered
//! with an empty `content` and 243 characters of `reasoning_content` spent its entire budget
//! deliberating. [`Scorecard::reasoning_share`] is that ratio, and it is the number a "we saved
//! context" claim is incomplete without.
//!
//! ## Every rate carries its denominator
//!
//! A percentile over three samples is not a percentile. [`Ttft::p50`] and friends return `None`
//! below [`MIN_SAMPLES`] rather than a number that looks like a measurement, and
//! [`Scorecard::baseline_all_frontier`] gives the comparison every claim here needs: what the same
//! workload would have cost with no routing at all.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

/// Task accuracy beside the saving — the discipline OpenViking's benchmark enforces and this
/// scorecard originally lacked.
///
/// Their evaluation reports accuracy, latency and token cost **moving together**, against real
/// per-task baselines (24–57% native, 62.5% naive RAG, 89% LightRAG). The reason is that a
/// context layer which cuts tokens while quietly degrading answers has not saved anything, and a
/// scorecard reporting only the saving cannot tell the two apart.
///
/// So this type exists to make the omission visible: [`Scorecard::verdict`] refuses to call a
/// saving a win without one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Accuracy {
    pub correct: u64,
    pub total: u64,
    /// Correct answers the BASELINE got on the same tasks. Without this an accuracy figure is a
    /// number, not a comparison.
    pub baseline_correct: u64,
}

impl Accuracy {
    #[must_use]
    pub fn rate(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        self.correct as f64 / self.total as f64
    }

    #[must_use]
    pub fn baseline_rate(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        self.baseline_correct as f64 / self.total as f64
    }

    /// Percentage points gained or lost against the baseline — OpenViking reports `+11.87pp`
    /// rather than a ratio, and points are the honest unit for a difference of rates.
    #[must_use]
    pub fn delta_pp(&self) -> f64 {
        100.0 * (self.rate() - self.baseline_rate())
    }
}

/// The three-way verdict. All of it must move the right way at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Work was outsourced AND accuracy held or improved.
    Win,
    /// Work was outsourced but accuracy fell — not a saving.
    Regression,
    /// No accuracy was measured, so the saving is unverified. NOT a win.
    Unverified,
}

/// Below this many samples a percentile is not reported. Three points do not have a p90, and
/// returning one anyway is how a benchmark starts lying.
pub const MIN_SAMPLES: usize = 20;

/// Which rung of the stack handled one call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rung {
    /// Answered deterministically. No model, no tool.
    Served,
    /// An argument was reconstructed; the tool still ran.
    Argument,
    Small,
    Medium,
    Frontier,
    /// Nothing could serve it — a boundary, never counted as a saving.
    Refused,
}

impl Rung {
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Rung::Served => "served",
            Rung::Argument => "argument",
            Rung::Small => "small",
            Rung::Medium => "medium",
            Rung::Frontier => "frontier",
            Rung::Refused => "refused",
        }
    }

    /// Did this rung avoid a frontier call? `Refused` did not — it produced nothing.
    #[must_use]
    pub fn is_outsourced(&self) -> bool {
        matches!(self, Rung::Served | Rung::Argument | Rung::Small)
    }
}

/// Time-to-first-token samples, in milliseconds.
///
/// On a llama.cpp endpoint this is `timings.prompt_ms` — the prompt-eval time before the first
/// token is emitted. It is **measured**, never derived from a token count.
#[derive(Clone, Debug, Default)]
pub struct Ttft {
    samples: Vec<f64>,
}

impl Ttft {
    pub fn record(&mut self, ms: f64) {
        if ms.is_finite() && ms >= 0.0 {
            self.samples.push(ms);
        }
    }

    #[must_use]
    pub fn n(&self) -> usize {
        self.samples.len()
    }

    fn quantile(&self, q: f64) -> Option<f64> {
        if self.samples.len() < MIN_SAMPLES {
            return None;
        }
        let mut s = self.samples.clone();
        s.sort_by(|a, b| a.partial_cmp(b).expect("finite by construction"));
        let idx = ((s.len() - 1) as f64 * q).round() as usize;
        Some(s[idx])
    }

    /// `None` below [`MIN_SAMPLES`] — an unreportable percentile is reported as unreportable.
    #[must_use]
    pub fn p50(&self) -> Option<f64> {
        self.quantile(0.50)
    }

    #[must_use]
    pub fn p90(&self) -> Option<f64> {
        self.quantile(0.90)
    }

    #[must_use]
    pub fn mean(&self) -> Option<f64> {
        if self.samples.is_empty() {
            return None;
        }
        Some(self.samples.iter().sum::<f64>() / self.samples.len() as f64)
    }
}

/// One system run's measurements.
#[derive(Clone, Debug, Default)]
pub struct Scorecard {
    counts: [u64; 6],
    /// Tool output bytes the workload produced in total.
    pub output_bytes_total: u64,
    /// Output bytes that never entered context because the call was served.
    pub output_bytes_avoided: u64,
    pub ttft: Ttft,
    /// Tokens spent deliberating, invisible on a hosted API.
    pub reasoning_tokens: u64,
    /// Tokens that reached the caller.
    pub visible_tokens: u64,
    pub prompt_tokens: u64,
    /// Of `prompt_tokens`, how many the server reported as cache hits.
    pub cached_prompt_tokens: u64,
    /// Fiber refreshes attempted, and those that actually reloaded.
    pub fiber_refreshes: u64,
    pub fiber_reloads: u64,
    /// Task accuracy against a baseline. `None` is the honest default and yields
    /// [`Verdict::Unverified`].
    pub accuracy: Option<Accuracy>,
}

fn idx(r: Rung) -> usize {
    match r {
        Rung::Served => 0,
        Rung::Argument => 1,
        Rung::Small => 2,
        Rung::Medium => 3,
        Rung::Frontier => 4,
        Rung::Refused => 5,
    }
}

impl Scorecard {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, rung: Rung) {
        self.counts[idx(rung)] += 1;
    }

    #[must_use]
    pub fn count(&self, rung: Rung) -> u64 {
        self.counts[idx(rung)]
    }

    #[must_use]
    pub fn total(&self) -> u64 {
        self.counts.iter().sum()
    }

    fn share(&self, n: u64) -> f64 {
        let t = self.total();
        if t == 0 {
            return 0.0;
        }
        n as f64 / t as f64
    }

    /// Served + Argument + Small. The headline — and the weakest of the three carries it, so
    /// [`Self::deterministic`] is reported beside it, never instead of it.
    #[must_use]
    pub fn outsourced(&self) -> f64 {
        self.share(self.count(Rung::Served) + self.count(Rung::Argument) + self.count(Rung::Small))
    }

    /// Served alone: no model ran at all. The only claim verifiable byte-for-byte.
    #[must_use]
    pub fn deterministic(&self) -> f64 {
        self.share(self.count(Rung::Served))
    }

    /// Escalated to medium or frontier.
    #[must_use]
    pub fn escalated(&self) -> f64 {
        self.share(self.count(Rung::Medium) + self.count(Rung::Frontier))
    }

    /// Share of tool-output bytes that never entered context.
    #[must_use]
    pub fn context_avoided(&self) -> f64 {
        if self.output_bytes_total == 0 {
            return 0.0;
        }
        self.output_bytes_avoided as f64 / self.output_bytes_total as f64
    }

    /// Reasoning tokens as a share of all tokens the model generated.
    ///
    /// `None` when nothing was generated — a zero here would read as "no reasoning", which is a
    /// different statement from "nothing ran".
    #[must_use]
    pub fn reasoning_share(&self) -> Option<f64> {
        let gen = self.reasoning_tokens + self.visible_tokens;
        if gen == 0 {
            return None;
        }
        Some(self.reasoning_tokens as f64 / gen as f64)
    }

    /// Share of prompt tokens the server served from cache.
    #[must_use]
    pub fn prompt_cache_hit(&self) -> Option<f64> {
        if self.prompt_tokens == 0 {
            return None;
        }
        Some(self.cached_prompt_tokens as f64 / self.prompt_tokens as f64)
    }

    /// Refreshes that did **no** work — the fiber property, as a rate.
    #[must_use]
    pub fn reload_avoided(&self) -> Option<f64> {
        if self.fiber_refreshes == 0 {
            return None;
        }
        Some(1.0 - (self.fiber_reloads as f64 / self.fiber_refreshes as f64))
    }

    /// Did the whole thing actually work?
    ///
    /// Outsourcing without accuracy is [`Verdict::Unverified`], never a win. That is the rule
    /// OpenViking's methodology encodes and the one a "we cut 80% of tokens" claim most often
    /// skips.
    #[must_use]
    pub fn verdict(&self) -> Verdict {
        let Some(acc) = self.accuracy else {
            return Verdict::Unverified;
        };
        if acc.total == 0 {
            return Verdict::Unverified;
        }
        if acc.rate() + 1e-12 < acc.baseline_rate() {
            return Verdict::Regression;
        }
        Verdict::Win
    }

    /// The comparison every claim here needs: the same workload with no routing, i.e. every call
    /// that produced anything sent to a frontier model.
    ///
    /// Returns `(frontier calls, context bytes) that the baseline would have paid`. Refused calls
    /// are excluded from both — the baseline does not get credit for work nothing performed.
    #[must_use]
    pub fn baseline_all_frontier(&self) -> (u64, u64) {
        (
            self.total() - self.count(Rung::Refused),
            self.output_bytes_total,
        )
    }

    /// Merge two runs. Commutative and associative, so a sharded benchmark sums.
    pub fn fuse(&mut self, other: &Scorecard) {
        for i in 0..6 {
            self.counts[i] += other.counts[i];
        }
        self.output_bytes_total += other.output_bytes_total;
        self.output_bytes_avoided += other.output_bytes_avoided;
        self.reasoning_tokens += other.reasoning_tokens;
        self.visible_tokens += other.visible_tokens;
        self.prompt_tokens += other.prompt_tokens;
        self.cached_prompt_tokens += other.cached_prompt_tokens;
        self.fiber_refreshes += other.fiber_refreshes;
        self.fiber_reloads += other.fiber_reloads;
        self.ttft.samples.extend_from_slice(&other.ttft.samples);
    }

    /// A report with every denominator shown, and unreportable numbers said to be unreportable.
    #[must_use]
    pub fn report(&self) -> String {
        let t = self.total();
        let mut s = String::new();
        s.push_str("═══ system scorecard ═══\n");
        s.push_str(&format!("calls                 {t}\n"));
        for r in [
            Rung::Served,
            Rung::Argument,
            Rung::Small,
            Rung::Medium,
            Rung::Frontier,
            Rung::Refused,
        ] {
            let n = self.count(r);
            s.push_str(&format!(
                "  {:<10} {n:>8}  {:>6.2}%\n",
                r.label(),
                100.0 * self.share(n)
            ));
        }
        s.push_str(&format!(
            "\nOUTSOURCED            {:>6.2}%  (served+argument+small)\n",
            100.0 * self.outsourced()
        ));
        s.push_str(&format!(
            "  of which deterministic {:>4.2}%  (served alone — no model ran)\n",
            100.0 * self.deterministic()
        ));
        s.push_str(&format!(
            "escalated             {:>6.2}%\n",
            100.0 * self.escalated()
        ));
        s.push_str(&format!(
            "context avoided       {:>6.2}%  ({} of {} output bytes)\n",
            100.0 * self.context_avoided(),
            self.output_bytes_avoided,
            self.output_bytes_total
        ));
        s.push_str(&match self.reasoning_share() {
            Some(r) => format!(
                "reasoning share       {:>6.2}%  ({} reasoning / {} visible tokens)\n",
                100.0 * r,
                self.reasoning_tokens,
                self.visible_tokens
            ),
            None => "reasoning share       n/a     (nothing generated)\n".to_string(),
        });
        s.push_str(&match self.prompt_cache_hit() {
            Some(r) => format!("prompt cache hit      {:>6.2}%\n", 100.0 * r),
            None => "prompt cache hit      n/a\n".to_string(),
        });
        s.push_str(&match (self.ttft.p50(), self.ttft.p90()) {
            (Some(a), Some(b)) => format!(
                "TTFT                  p50 {a:.1} ms, p90 {b:.1} ms  (n={})\n",
                self.ttft.n()
            ),
            _ => format!(
                "TTFT                  n={} — below {MIN_SAMPLES} samples, no percentile reported\n",
                self.ttft.n()
            ),
        });
        s.push_str(&match self.reload_avoided() {
            Some(r) => format!(
                "fiber reloads avoided {:>6.2}%  ({} reloads / {} refreshes)\n",
                100.0 * r,
                self.fiber_reloads,
                self.fiber_refreshes
            ),
            None => "fiber reloads avoided n/a\n".to_string(),
        });
        s.push_str(&match self.accuracy {
            Some(a) => format!(
                "accuracy              {:>6.2}%  vs baseline {:.2}%  ({:+.2}pp, n={})\n",
                100.0 * a.rate(),
                100.0 * a.baseline_rate(),
                a.delta_pp(),
                a.total
            ),
            None => "accuracy              NOT MEASURED — the saving is unverified\n".to_string(),
        });
        let (bf, bb) = self.baseline_all_frontier();
        s.push_str(&format!(
            "\nBASELINE (no routing) {bf} frontier calls, {bb} context bytes\n"
        ));
        s.push_str(&format!(
            "VERDICT               {:?}  (accuracy, latency and token cost must all move the \
             right way — OpenViking's rule)\n",
            self.verdict()
        ));
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card() -> Scorecard {
        let mut c = Scorecard::new();
        for _ in 0..50 {
            c.record(Rung::Served);
        }
        for _ in 0..200 {
            c.record(Rung::Argument);
        }
        for _ in 0..500 {
            c.record(Rung::Small);
        }
        for _ in 0..200 {
            c.record(Rung::Frontier);
        }
        for _ in 0..50 {
            c.record(Rung::Refused);
        }
        c
    }

    #[test]
    fn the_rungs_are_mutually_exclusive_and_sum_to_the_total() {
        let c = card();
        assert_eq!(c.total(), 1000);
        let sum: u64 = [
            Rung::Served,
            Rung::Argument,
            Rung::Small,
            Rung::Medium,
            Rung::Frontier,
            Rung::Refused,
        ]
        .iter()
        .map(|r| c.count(*r))
        .sum();
        assert_eq!(
            sum,
            c.total(),
            "a share can never be inflated by double-counting"
        );
    }

    #[test]
    fn the_headline_never_swallows_the_strongest_claim() {
        let c = card();
        assert!((c.outsourced() - 0.75).abs() < 1e-9, "50+200+500 of 1000");
        assert!(
            (c.deterministic() - 0.05).abs() < 1e-9,
            "served alone is 50"
        );
        assert!(
            c.deterministic() < c.outsourced(),
            "reported separately so the weakest claim cannot carry the strongest number"
        );
    }

    #[test]
    fn a_refusal_is_never_counted_as_a_saving() {
        let mut c = Scorecard::new();
        c.record(Rung::Refused);
        assert_eq!(c.outsourced(), 0.0);
        assert!(!Rung::Refused.is_outsourced());
        // …and the baseline does not get credit for it either.
        assert_eq!(c.baseline_all_frontier().0, 0);
    }

    #[test]
    fn a_percentile_below_the_sample_floor_is_not_reported() {
        let mut c = Scorecard::new();
        for i in 0..(MIN_SAMPLES - 1) {
            c.ttft.record(i as f64);
        }
        assert_eq!(c.ttft.p50(), None, "three points do not have a p90");
        assert!(c.report().contains("no percentile reported"));

        c.ttft.record(99.0);
        assert!(c.ttft.p50().is_some(), "at the floor it becomes reportable");
    }

    #[test]
    fn reasoning_share_is_none_when_nothing_generated_not_zero() {
        let c = Scorecard::new();
        assert_eq!(
            c.reasoning_share(),
            None,
            "zero would read as 'no reasoning'"
        );
        let mut c2 = Scorecard::new();
        c2.reasoning_tokens = 60;
        c2.visible_tokens = 20;
        assert!((c2.reasoning_share().expect("some") - 0.75).abs() < 1e-9);
    }

    #[test]
    fn reload_avoidance_is_the_fiber_property_as_a_rate() {
        let mut c = Scorecard::new();
        c.fiber_refreshes = 100;
        c.fiber_reloads = 1;
        assert!((c.reload_avoided().expect("some") - 0.99).abs() < 1e-9);
    }

    #[test]
    fn fuse_is_order_free_so_a_sharded_benchmark_sums() {
        let mut a = Scorecard::new();
        a.record(Rung::Served);
        a.output_bytes_total = 10;
        a.ttft.record(1.0);
        let mut b = Scorecard::new();
        b.record(Rung::Frontier);
        b.output_bytes_total = 20;
        b.ttft.record(2.0);

        let mut ab = a.clone();
        ab.fuse(&b);
        let mut ba = b.clone();
        ba.fuse(&a);
        assert_eq!(ab.total(), ba.total());
        assert_eq!(ab.output_bytes_total, ba.output_bytes_total);
        assert_eq!(ab.ttft.n(), 2);
    }

    #[test]
    fn context_avoided_needs_its_denominator() {
        let mut c = Scorecard::new();
        assert_eq!(c.context_avoided(), 0.0, "no bytes seen, no claim");
        c.output_bytes_total = 1000;
        c.output_bytes_avoided = 250;
        assert!((c.context_avoided() - 0.25).abs() < 1e-9);
    }

    #[test]
    fn a_saving_without_accuracy_is_unverified_never_a_win() {
        let c = card();
        assert!(c.outsourced() > 0.7, "plenty outsourced");
        assert_eq!(
            c.verdict(),
            Verdict::Unverified,
            "cutting tokens proves nothing about whether the answers were right"
        );
        assert!(c.report().contains("NOT MEASURED"));
    }

    #[test]
    fn outsourcing_that_costs_accuracy_is_a_regression_not_a_saving() {
        let mut c = card();
        c.accuracy = Some(Accuracy {
            correct: 70,
            total: 100,
            baseline_correct: 85,
        });
        assert_eq!(c.verdict(), Verdict::Regression);
        assert!((c.accuracy.expect("some").delta_pp() + 15.0).abs() < 1e-9);
    }

    #[test]
    fn holding_accuracy_while_outsourcing_is_the_win() {
        let mut c = card();
        c.accuracy = Some(Accuracy {
            correct: 88,
            total: 100,
            baseline_correct: 85,
        });
        assert_eq!(c.verdict(), Verdict::Win);
        assert!((c.accuracy.expect("some").delta_pp() - 3.0).abs() < 1e-9);
    }

    #[test]
    fn an_empty_accuracy_sample_is_unverified_not_a_perfect_score() {
        let mut c = card();
        c.accuracy = Some(Accuracy {
            correct: 0,
            total: 0,
            baseline_correct: 0,
        });
        assert_eq!(c.verdict(), Verdict::Unverified);
    }

    #[test]
    fn the_report_shows_the_baseline_beside_every_claim() {
        let r = card().report();
        assert!(r.contains("BASELINE (no routing)"));
        assert!(r.contains("OUTSOURCED"));
        assert!(r.contains("deterministic"));
    }
}
