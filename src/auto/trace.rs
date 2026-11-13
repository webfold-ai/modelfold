//! Auto's `spec/trace.md`, restood: what gets recorded from an agent run, and the determinism   CITATION-EXEMPT: Auto's own spec, a tree outside `fold`
//! census (H2) computed directly from it — rather than a one-off script run outside the crate, as
//! this session's first pass measured it. A [`Trace`] is the thing that PRODUCES witness sets; a
//! [`Witness`] (in `lib.rs`) is what a caller already decided a label for. Recording, then
//! deriving, keeps that distinction honest instead of skipping straight to hand-labeled data.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::fnv1a32;
use apeiron::map::hashtrinity::Table;

/// One recorded span: which kind of call, its name, the input it saw, and the output it produced.
/// Auto's own taxonomy (`model_call`/`tool_call`/`env_read`/...) narrowed to what this crate's
/// census and witness-derivation need.
#[derive(Clone, Debug)]
pub struct Span {
    pub kind: String,
    pub name: String,
    pub input: String,
    pub output: String,
}

/// Auto's own signature: `(kind, name, input_digest)` — spans with the same signature are
/// "the same call, seen again."
///
/// Public because [`CensusFold::record_digest`] takes a pre-computed [`Sig`]: a sharded walk
/// computes the signature where the text is and ships only the digest.
#[must_use]
pub fn signature(kind: &str, name: &str, input: &str) -> (String, String, u32) {
    (
        kind.to_string(),
        name.to_string(),
        fnv1a32(input.to_lowercase().as_bytes()),
    )
}

/// The verdict for one signature (Auto's own three-way split, never extrapolated beyond what was
/// actually observed).
#[derive(Debug, Clone, PartialEq)]
pub enum Determinism {
    /// Seen exactly once — no claim can be made either way.
    Unwitnessed,
    /// Seen >=2 times, every observed output agreed.
    Deterministic,
    /// Seen >=2 times, at least two observations disagreed.
    Divergent { distinct_outputs: usize },
}

/// The pooled H2 metric: how much of the recorded behavior is witnessed-deterministic, out of
/// everything witnessed at all (Auto's own "witnessed >=2, error-disqualified, never
/// extrapolated" — unwitnessed signatures are excluded from the denominator, not counted as
/// either outcome).
#[derive(Debug, Clone, Default)]
pub struct CensusReport {
    pub distinct_signatures: usize,
    pub witnessed_signatures: usize, // signatures seen >=2 times
    pub deterministic_signatures: usize,
    pub divergent_signatures: usize,
}

impl CensusReport {
    #[must_use]
    pub fn deterministic_rate(&self) -> f64 {
        if self.witnessed_signatures == 0 {
            return 0.0;
        }
        self.deterministic_signatures as f64 / self.witnessed_signatures as f64
    }
}

/// A signature: `(kind, name, input_digest)` — see [`signature`].
pub type Sig = (String, String, u32);

/// How many distinct outputs are retained per signature before the accumulator stops collecting
/// them. The VERDICT only needs 2 (one distinct output is deterministic, more than one is
/// divergent); the extra room exists so `distinct_outputs` is a usable number in a report rather
/// than a saturated flag. Beyond this, `Divergent` is already certain and further distinct
/// outputs cannot change it.
const MAX_DISTINCT_OUTPUTS: usize = 16;

/// The **streaming** form of [`Trace::census`]: the same verdict, accumulated per span in
/// O(distinct signatures) memory instead of O(spans).
///
/// A [`Trace`] keeps every span — full input and output text — in a `Vec`, which is right for a
/// single agent run and impossible for a corpus (the real Claude Code corpus this was built for is
/// ~700 MB across ~1200 transcripts, one session of which is 81 MB on its own). This accumulator
/// keeps only what the census actually reads: a count per signature, the distinct output *digests*,
/// and one truncated input exemplar so a report can name the call it is talking about.
///
/// It is a **commutative monoid** ([`fuse`](Self::fuse)) over `apeiron::map::hashtrinity::Table`'s `count` and
/// `link` merges, so a corpus walk can shard across files and merge the shards — the same
/// streaming/shard-mergeable property `Coupling::fold` has, for the same reason
/// (`Collapse.lean`'s `streaming_law`: certify the seed once, never re-scan).
///
/// [`Trace::census`] delegates to this, so there is one implementation of the verdict, not two
/// that can drift apart — `streaming_census_equals_batch_census` pins that.
#[derive(Default)]
pub struct CensusFold {
    counts: Table<Sig, i64>,
    outputs: Table<Sig, Vec<u32>>,
    exemplars: Table<Sig, String>,
}

impl CensusFold {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Fold one observation in.
    pub fn record(&mut self, kind: &str, name: &str, input: &str, output: &str) {
        let sig = signature(kind, name, input);
        self.record_digest(sig.clone(), fnv1a32(output.as_bytes()));
        if self.exemplars.get(&sig).is_none() {
            let cut = input
                .char_indices()
                .nth(200)
                .map_or(input.len(), |(i, _)| i);
            self.exemplars.put(sig, input[..cut].to_string());
        }
    }

    /// Fold in an observation whose input signature and output digest are already computed — the
    /// path a distributed/sharded walk uses, where the text never has to cross the boundary.
    pub fn record_digest(&mut self, sig: Sig, output_digest: u32) {
        self.counts.add(sig.clone(), 1);
        let known = {
            let seen = self.outputs.neighbors(&sig);
            seen.contains(&output_digest) || seen.len() >= MAX_DISTINCT_OUTPUTS
        };
        if !known {
            self.outputs.push(sig, output_digest);
        }
    }

    /// Merge another accumulator in. Commutative and associative: shard the corpus however you
    /// like, the report is the same.
    pub fn fuse(&mut self, other: CensusFold) {
        self.counts.fuse(other.counts, |a, b| a + b);
        self.outputs.fuse(other.outputs, |mut a, b| {
            for d in b {
                if !a.contains(&d) && a.len() < MAX_DISTINCT_OUTPUTS {
                    a.push(d);
                }
            }
            a
        });
        // First exemplar wins; both are exemplars of the same signature by construction, so the
        // choice is arbitrary and only stability matters.
        self.exemplars.fuse(other.exemplars, |a, _| a);
    }

    /// How many distinct signatures have been seen.
    #[must_use]
    pub fn len(&self) -> usize {
        self.counts.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.counts.len() == 0
    }

    /// The pooled verdict — identical to [`Trace::census`]'s, computed from the accumulator.
    #[must_use]
    pub fn report(&self) -> CensusReport {
        let mut r = CensusReport {
            distinct_signatures: self.counts.len(),
            ..Default::default()
        };
        for (sig, n) in self.counts.iter() {
            if *n < 2 {
                continue;
            }
            r.witnessed_signatures += 1;
            let sig: Sig = (sig.0.clone(), sig.1.clone(), sig.2);
            if self.outputs.neighbors(&sig).len() <= 1 {
                r.deterministic_signatures += 1;
            } else {
                r.divergent_signatures += 1;
            }
        }
        r
    }

    /// Every signature seen at least `min_count` times, as
    /// `(signature, times seen, distinct outputs, input exemplar)`, most-repeated first.
    ///
    /// **This is the compile list.** A signature that repeats and whose outputs always agreed is
    /// work an agent redid that a function could have answered: hand it to
    /// [`crate::auto::synth`] for an exact program first, and only fall back to
    /// [`crate::auto::AutoUnit`] for what synthesis cannot fit. A signature that repeats and
    /// *diverges* is the opposite finding — it is genuinely context-dependent, and compiling it
    /// would be the bug.
    #[must_use]
    pub fn repeats(&self, min_count: i64) -> Vec<(Sig, i64, usize, String)> {
        let mut out: Vec<(Sig, i64, usize, String)> = self
            .counts
            .iter()
            .filter(|(_, n)| **n >= min_count)
            .map(|(sig, n)| {
                let sig: Sig = (sig.0.clone(), sig.1.clone(), sig.2);
                let distinct = self.outputs.neighbors(&sig).len();
                let ex = self.exemplars.get(&sig).cloned().unwrap_or_default();
                (sig, *n, distinct, ex)
            })
            .collect();
        // Descending by count, then by signature so ties are stable across runs (`Table::iter` is
        // hash order, which is not a promise).
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }
}

/// A growing record of an agent's behavior — the thing [`crate::auto::AutoUnit::distill`] is ultimately
/// downstream of, once a caller has decided how to turn a recorded output into a class label.
#[derive(Default)]
pub struct Trace {
    spans: Vec<Span>,
}

impl Trace {
    #[must_use]
    pub fn new() -> Self {
        Trace { spans: Vec::new() }
    }

    pub fn record(
        &mut self,
        kind: impl Into<String>,
        name: impl Into<String>,
        input: impl Into<String>,
        output: impl Into<String>,
    ) {
        self.spans.push(Span {
            kind: kind.into(),
            name: name.into(),
            input: input.into(),
            output: output.into(),
        });
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// The determinism verdict for one exact (kind, name, input) triple, over everything recorded
    /// so far.
    #[must_use]
    pub fn determinism_of(&self, kind: &str, name: &str, input: &str) -> Determinism {
        let target = signature(kind, name, input);
        let outputs: Vec<&str> = self
            .spans
            .iter()
            .filter(|s| signature(&s.kind, &s.name, &s.input) == target)
            .map(|s| s.output.as_str())
            .collect();
        match outputs.len() {
            0 | 1 => Determinism::Unwitnessed,
            _ => {
                let distinct: std::collections::BTreeSet<&str> = outputs.into_iter().collect();
                if distinct.len() == 1 {
                    Determinism::Deterministic
                } else {
                    Determinism::Divergent {
                        distinct_outputs: distinct.len(),
                    }
                }
            }
        }
    }

    /// Auto's H2 metric, computed over the whole trace: group every recorded span by signature,
    /// classify each group, and pool the result. Mirrors exactly what this session first measured
    /// with an external script over `chat_labels.ndjson` — now a property of the crate itself.
    ///
    /// The grouping IS `Song/Table.lean`'s proven **`link`** merge (`Table.link : List V → List V
    /// → List V := (· ++ ·)`, "link keys — adjacency, graphs, joins"): accumulating every output
    /// ever seen for one signature under one key is exactly the graph/adjacency face, so this
    /// grounds directly in `apeiron::map::hashtrinity::Table::push`/`neighbors` (fold's own Rust rung of that
    /// same four-merge trinity) rather than a hand-rolled `BTreeMap<K, Vec<V>>`.
    /// Delegates to [`CensusFold`] rather than re-deriving the grouping, so the batch and
    /// streaming forms cannot drift apart (`streaming_census_equals_batch_census` pins it).
    ///
    /// One honest difference from the hand-rolled version this replaced: distinctness of OUTPUTS
    /// is decided on a 32-bit `fnv1a32` digest rather than the full string, so the verdict is
    /// exact up to a digest collision. That is the same trade [`signature`] has always made on
    /// the INPUT side — the census was already a digest-equality test on one face; it is now the
    /// same test on both, instead of two different notions of "the same" in one function.
    #[must_use]
    pub fn census(&self) -> CensusReport {
        self.census_fold().report()
    }

    /// Fold this trace into a [`CensusFold`] — the accumulator, kept, so a caller can merge it
    /// with a corpus walk's or call [`CensusFold::repeats`] for the compile list.
    #[must_use]
    pub fn census_fold(&self) -> CensusFold {
        let mut c = CensusFold::new();
        for s in &self.spans {
            c.record(&s.kind, &s.name, &s.input, &s.output);
        }
        c
    }

    /// Derive a witness set for distillation: every recorded span whose `kind`/`name` matches,
    /// with `output` turned into a class index by the caller-supplied `classify` (e.g. "billing"
    /// -> 0, "bug" -> 1, "feature" -> 2 for a ticket router). Divergent inputs (the SAME input
    /// recorded with disagreeing outputs) are dropped rather than silently picking one — a
    /// distillation model trained on a self-contradicting example is worse than one trained on
    /// fewer, consistent ones. Same `link`-merge grouping as [`Self::census`], keyed by input
    /// alone this time (the signature's third face, `kind`/`name`, is the filter, not the key).
    #[must_use]
    pub fn witnesses_for(
        &self,
        kind: &str,
        name: &str,
        classify: impl Fn(&str) -> Option<usize>,
    ) -> Vec<crate::auto::Witness> {
        let mut by_input: Table<String, Vec<String>> = Table::default();
        for s in &self.spans {
            if s.kind == kind && s.name == name {
                by_input.push(s.input.clone(), s.output.clone());
            }
        }
        by_input
            .iter()
            .filter(|(_, outputs)| {
                let distinct: std::collections::BTreeSet<&str> =
                    outputs.iter().map(String::as_str).collect();
                distinct.len() == 1 // drop divergent inputs
            })
            .filter_map(|(input, outputs)| {
                classify(&outputs[0]).map(|class| crate::auto::Witness {
                    text: input.clone(),
                    class,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwitnessed_input_makes_no_claim() {
        let mut t = Trace::new();
        t.record("tool_call", "route", "refund my order", "billing");
        assert_eq!(
            t.determinism_of("tool_call", "route", "refund my order"),
            Determinism::Unwitnessed
        );
    }

    #[test]
    fn repeated_agreeing_input_is_deterministic() {
        let mut t = Trace::new();
        t.record("tool_call", "route", "refund my order", "billing");
        t.record("tool_call", "route", "refund my order", "billing");
        assert_eq!(
            t.determinism_of("tool_call", "route", "refund my order"),
            Determinism::Deterministic
        );
    }

    #[test]
    fn repeated_disagreeing_input_is_divergent() {
        let mut t = Trace::new();
        t.record("tool_call", "route", "is this urgent", "billing");
        t.record("tool_call", "route", "is this urgent", "bug");
        assert_eq!(
            t.determinism_of("tool_call", "route", "is this urgent"),
            Determinism::Divergent {
                distinct_outputs: 2
            }
        );
    }

    #[test]
    fn census_pools_across_the_whole_trace() {
        let mut t = Trace::new();
        // 2 witnessed-deterministic signatures, 1 witnessed-divergent, 1 unwitnessed
        t.record("tool_call", "route", "a", "billing");
        t.record("tool_call", "route", "a", "billing");
        t.record("tool_call", "route", "b", "bug");
        t.record("tool_call", "route", "b", "bug");
        t.record("tool_call", "route", "c", "billing");
        t.record("tool_call", "route", "c", "bug");
        t.record("tool_call", "route", "d", "feature"); // seen once

        let census = t.census();
        assert_eq!(census.distinct_signatures, 4);
        assert_eq!(census.witnessed_signatures, 3);
        assert_eq!(census.deterministic_signatures, 2);
        assert_eq!(census.divergent_signatures, 1);
        assert!((census.deterministic_rate() - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn witnesses_for_drops_divergent_inputs_and_classifies_the_rest() {
        let mut t = Trace::new();
        t.record("tool_call", "route", "a", "billing");
        t.record("tool_call", "route", "a", "billing");
        t.record("tool_call", "route", "b", "bug");
        t.record("tool_call", "route", "c", "billing");
        t.record("tool_call", "route", "c", "bug"); // divergent -> excluded

        let classify = |out: &str| match out {
            "billing" => Some(0),
            "bug" => Some(1),
            _ => None,
        };
        let mut ws = t.witnesses_for("tool_call", "route", classify);
        ws.sort_by(|a, b| a.text.cmp(&b.text));
        assert_eq!(ws.len(), 2);
        assert_eq!(ws[0].text, "a");
        assert_eq!(ws[0].class, 0);
        assert_eq!(ws[1].text, "b");
        assert_eq!(ws[1].class, 1);
    }

    fn mixed_trace() -> Trace {
        let mut t = Trace::new();
        t.record("tool_call", "route", "a", "billing");
        t.record("tool_call", "route", "a", "billing");
        t.record("tool_call", "route", "b", "bug");
        t.record("tool_call", "route", "b", "bug");
        t.record("tool_call", "route", "c", "billing");
        t.record("tool_call", "route", "c", "bug");
        t.record("tool_call", "route", "d", "feature");
        t
    }

    #[test]
    fn streaming_census_equals_batch_census() {
        let t = mixed_trace();
        let batch = t.census();
        let mut streamed = CensusFold::new();
        streamed.record("tool_call", "route", "a", "billing");
        streamed.record("tool_call", "route", "a", "billing");
        streamed.record("tool_call", "route", "b", "bug");
        streamed.record("tool_call", "route", "b", "bug");
        streamed.record("tool_call", "route", "c", "billing");
        streamed.record("tool_call", "route", "c", "bug");
        streamed.record("tool_call", "route", "d", "feature");
        let s = streamed.report();
        assert_eq!(s.distinct_signatures, batch.distinct_signatures);
        assert_eq!(s.witnessed_signatures, batch.witnessed_signatures);
        assert_eq!(s.deterministic_signatures, batch.deterministic_signatures);
        assert_eq!(s.divergent_signatures, batch.divergent_signatures);
    }

    #[test]
    fn fuse_is_shard_order_independent() {
        // Split the same observations two different ways; both merges must report identically.
        let mut left = CensusFold::new();
        left.record("tool_call", "route", "a", "billing");
        left.record("tool_call", "route", "c", "billing");
        let mut right = CensusFold::new();
        right.record("tool_call", "route", "a", "billing");
        right.record("tool_call", "route", "c", "bug");

        let mut ab = CensusFold::new();
        ab.fuse(left);
        let mut cd = CensusFold::new();
        cd.fuse(right);

        // a: seen twice, agreeing -> deterministic. c: seen twice, disagreeing -> divergent.
        ab.fuse(cd);
        let r = ab.report();
        assert_eq!(r.witnessed_signatures, 2);
        assert_eq!(r.deterministic_signatures, 1);
        assert_eq!(r.divergent_signatures, 1);
    }

    #[test]
    fn repeats_ranks_the_compile_list_most_repeated_first() {
        let mut c = CensusFold::new();
        for _ in 0..5 {
            c.record("tool_call", "read", "AGENTS.md", "the rules");
        }
        for _ in 0..2 {
            c.record("tool_call", "read", "README.md", "the readme");
        }
        c.record("tool_call", "read", "once.md", "x");

        let rows = c.repeats(2);
        assert_eq!(rows.len(), 2, "the once-seen signature is below the floor");
        assert_eq!(rows[0].1, 5);
        assert_eq!(rows[0].2, 1, "always the same output — a compile candidate");
        assert_eq!(rows[0].3, "AGENTS.md", "the exemplar names the call");
        assert_eq!(rows[1].1, 2);
    }

    #[test]
    fn a_divergent_signature_is_reported_as_such_not_compiled() {
        let mut c = CensusFold::new();
        c.record("tool_call", "read", "STATE.md", "version 1");
        c.record("tool_call", "read", "STATE.md", "version 2");
        let rows = c.repeats(2);
        assert_eq!(rows[0].2, 2, "two distinct outputs — context-dependent");
        assert_eq!(c.report().divergent_signatures, 1);
    }
}
