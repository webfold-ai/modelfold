//! `auto::flow` — the geometry *between* calls: what follows what.
//!
//! Every measurement before this one treated a tool call as an isolated event. That threw away
//! the dimension the whole "flatten agent behaviour" plan actually rests on. Agent work is not a
//! bag of calls; it is a **path**: `grep → Read → Edit → cargo test`. If the next action is
//! largely determined by the previous one or two, then a small model driving the loop is a
//! well-posed job. If it is not, no amount of per-call abstraction helps.
//!
//! ## The number that decides it
//!
//! [`FlowFold`] folds action n-grams within an episode and reports **conditional entropy**:
//!
//! - `H(next)` — the entropy of the next action with no context. The baseline.
//! - `H(next | prev)` — knowing the previous action.
//! - `H(next | prev₂)` — knowing the previous two.
//!
//! Reported as **perplexity** (`2^H`) because it reads directly: "the next action is effectively a
//! choice among N equally-likely options." Going from 40 to 6 means context does most of the work;
//! going from 40 to 38 means it does none. The baseline column is mandatory (`REG-1`) — a
//! conditional entropy quoted without its unconditional counterpart is not a measurement.
//!
//! ## Why entropy and not accuracy
//!
//! An accuracy number needs a model, and a model needs a hundred choices this module has no
//! business making. Entropy is a property of the **data**: it bounds every model that could ever
//! be fitted to it. If `H(next | prev₂)` is 2.5 bits, nothing predicts the next action better than
//! ~5.7 effective choices, and that is true before anyone writes a predictor. It is the located
//! boundary, measured up front rather than after a dozen failed fits.
//!
//! ## Episode boundaries are load-bearing
//!
//! Transitions are only counted *within* an episode. Chaining the last action of one task to the
//! first of the next would manufacture structure across a boundary where none exists — the human
//! spoke in between, which is precisely where the agent's context resets.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use apeiron::map::hashtrinity::Table;

/// The `n` in n-gram, as a conditioning depth.
pub const MAX_ORDER: usize = 2;

/// Action-sequence statistics, folded per episode.
///
/// Keys are the action signature strings the caller chooses (normally
/// `ActionSig::key(Level::Shape)`), so the same fold measures whatever granularity is handed to
/// it — the flow of tools, of typed actions, or of templates.
#[derive(Default)]
pub struct FlowFold {
    /// `next` → count.
    unigram: Table<String, i64>,
    /// `prev \u{1} next` → count.
    bigram: Table<String, i64>,
    /// `prev2 \u{1} prev \u{1} next` → count.
    trigram: Table<String, i64>,
    /// Context marginals, so a conditional does not need a second scan to find its denominator.
    ctx1: Table<String, i64>,
    ctx2: Table<String, i64>,
    /// How many episodes contributed, and how many transitions were counted.
    episodes: i64,
    transitions: i64,
    /// The first action of an episode — what the agent reaches for when a human speaks.
    openers: Table<String, i64>,
}

impl FlowFold {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Fold one episode's action sequence, in order.
    ///
    /// A single-action episode contributes an opener and a unigram but no transition — there is
    /// nothing to condition on, and counting it as one would bias the conditional toward the
    /// unconditional.
    pub fn record_episode(&mut self, actions: &[String]) {
        if actions.is_empty() {
            return;
        }
        self.episodes += 1;
        self.openers.add(actions[0].clone(), 1);
        for a in actions {
            self.unigram.add(a.clone(), 1);
        }
        for i in 1..actions.len() {
            self.transitions += 1;
            self.bigram
                .add(format!("{}\u{1}{}", actions[i - 1], actions[i]), 1);
            self.ctx1.add(actions[i - 1].clone(), 1);
            if i >= 2 {
                self.trigram.add(
                    format!(
                        "{}\u{1}{}\u{1}{}",
                        actions[i - 2],
                        actions[i - 1],
                        actions[i]
                    ),
                    1,
                );
                self.ctx2
                    .add(format!("{}\u{1}{}", actions[i - 2], actions[i - 1]), 1);
            }
        }
    }

    pub fn fuse(&mut self, other: FlowFold) {
        self.episodes += other.episodes;
        self.transitions += other.transitions;
        self.unigram.fuse(other.unigram, |a, b| a + b);
        self.bigram.fuse(other.bigram, |a, b| a + b);
        self.trigram.fuse(other.trigram, |a, b| a + b);
        self.ctx1.fuse(other.ctx1, |a, b| a + b);
        self.ctx2.fuse(other.ctx2, |a, b| a + b);
        self.openers.fuse(other.openers, |a, b| a + b);
    }

    #[must_use]
    pub fn episodes(&self) -> i64 {
        self.episodes
    }

    #[must_use]
    pub fn transitions(&self) -> i64 {
        self.transitions
    }

    #[must_use]
    pub fn distinct_actions(&self) -> usize {
        self.unigram.len()
    }

    /// `H(next)` in bits — the unconditional entropy of the action distribution.
    #[must_use]
    pub fn entropy(&self) -> f64 {
        let total: i64 = self.unigram.iter().map(|(_, n)| *n).sum();
        entropy_of(self.unigram.iter().map(|(_, n)| *n), total)
    }

    /// `H(next | prev)` in bits: the joint-weighted average over contexts.
    #[must_use]
    pub fn conditional_entropy_1(&self) -> f64 {
        conditional(&self.bigram, &self.ctx1, 1, self.transitions)
    }

    /// `H(next | prev₂, prev₁)` in bits.
    #[must_use]
    pub fn conditional_entropy_2(&self) -> f64 {
        let total: i64 = self.trigram.iter().map(|(_, n)| *n).sum();
        conditional(&self.trigram, &self.ctx2, 2, total)
    }

    /// The most likely successors of one action, `(next, count, p)`, descending.
    #[must_use]
    pub fn successors(&self, prev: &str, n: usize) -> Vec<(String, i64, f64)> {
        let prefix = format!("{prev}\u{1}");
        let denom = self.ctx1.count(&prev.to_string()).max(1);
        let mut rows: Vec<(String, i64, f64)> = self
            .bigram
            .iter()
            .filter(|(k, _)| k.starts_with(&prefix))
            .map(|(k, v)| (k[prefix.len()..].to_string(), *v, *v as f64 / denom as f64))
            .collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        rows.truncate(n);
        rows
    }

    /// The most common transitions overall, `(prev, next, count)`.
    #[must_use]
    pub fn top_transitions(&self, n: usize) -> Vec<(String, String, i64)> {
        let mut rows: Vec<(String, String, i64)> = self
            .bigram
            .iter()
            .filter_map(|(k, v)| {
                let mut parts = k.split('\u{1}');
                Some((parts.next()?.to_string(), parts.next()?.to_string(), *v))
            })
            .collect();
        rows.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        rows.truncate(n);
        rows
    }

    /// What an agent reaches for first when a human speaks, `(action, count)`.
    #[must_use]
    pub fn top_openers(&self, n: usize) -> Vec<(String, i64)> {
        let mut rows: Vec<(String, i64)> = self
            .openers
            .iter()
            .map(|(k, v)| (k.to_string(), *v))
            .collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        rows.truncate(n);
        rows
    }
}

/// Shannon entropy in bits of a count distribution.
fn entropy_of(counts: impl Iterator<Item = i64>, total: i64) -> f64 {
    if total <= 0 {
        return 0.0;
    }
    let t = total as f64;
    let mut h = 0.0;
    for n in counts {
        if n <= 0 {
            continue;
        }
        let p = n as f64 / t;
        h -= p * p.log2();
    }
    h
}

/// `H(next | context)` = `Σ_ctx p(ctx) · H(next | ctx)`, computed as
/// `-Σ p(ctx,next) · log2 p(next|ctx)` so it needs one pass over the joint table.
fn conditional(
    joint: &Table<String, i64>,
    ctx: &Table<String, i64>,
    ctx_parts: usize,
    total: i64,
) -> f64 {
    if total <= 0 {
        return 0.0;
    }
    let t = total as f64;
    let mut h = 0.0;
    for (k, n) in joint.iter() {
        // The context is everything before the final separator-delimited field.
        let parts: Vec<&str> = k.split('\u{1}').collect();
        if parts.len() != ctx_parts + 1 {
            continue;
        }
        let ctx_key = parts[..ctx_parts].join("\u{1}");
        let denom = ctx.count(&ctx_key);
        if denom <= 0 {
            continue;
        }
        let p_joint = *n as f64 / t;
        let p_cond = *n as f64 / denom as f64;
        h -= p_joint * p_cond.log2();
    }
    h
}

/// Perplexity: `2^H`. "Effectively a choice among this many equally likely actions."
#[must_use]
pub fn perplexity(entropy_bits: f64) -> f64 {
    2f64.powf(entropy_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn a_perfectly_predictable_loop_has_zero_conditional_entropy() {
        let mut f = FlowFold::new();
        for _ in 0..20 {
            f.record_episode(&seq(&["grep", "read", "edit", "test"]));
        }
        assert!(f.entropy() > 1.9, "four actions, roughly uniform: ~2 bits");
        assert!(
            f.conditional_entropy_1() < 1e-9,
            "each action determines the next exactly"
        );
        assert!((perplexity(f.conditional_entropy_1()) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_random_walk_gains_nothing_from_context() {
        // Every action follows every action equally often: conditioning cannot help.
        let mut f = FlowFold::new();
        let acts = ["a", "b", "c", "d"];
        for x in acts {
            for y in acts {
                f.record_episode(&seq(&[x, y]));
            }
        }
        let h = f.entropy();
        let hc = f.conditional_entropy_1();
        assert!((hc - h).abs() < 0.05, "H(next|prev) ≈ H(next): {hc} vs {h}");
    }

    #[test]
    fn transitions_never_cross_an_episode_boundary() {
        let mut f = FlowFold::new();
        f.record_episode(&seq(&["a", "b"]));
        f.record_episode(&seq(&["c", "d"]));
        assert_eq!(f.transitions(), 2, "a→b and c→d only, never b→c");
        assert!(f.successors("b", 5).is_empty());
    }

    #[test]
    fn a_single_action_episode_contributes_no_transition() {
        let mut f = FlowFold::new();
        f.record_episode(&seq(&["solo"]));
        assert_eq!(f.episodes(), 1);
        assert_eq!(f.transitions(), 0);
        assert_eq!(f.distinct_actions(), 1);
        assert_eq!(f.top_openers(1), vec![("solo".to_string(), 1)]);
    }

    #[test]
    fn an_empty_episode_is_ignored_entirely() {
        let mut f = FlowFold::new();
        f.record_episode(&[]);
        assert_eq!(f.episodes(), 0);
    }

    #[test]
    fn successors_report_the_conditional_distribution() {
        let mut f = FlowFold::new();
        for _ in 0..3 {
            f.record_episode(&seq(&["read", "edit"]));
        }
        f.record_episode(&seq(&["read", "test"]));
        let s = f.successors("read", 5);
        assert_eq!(s[0].0, "edit");
        assert_eq!(s[0].1, 3);
        assert!((s[0].2 - 0.75).abs() < 1e-9);
    }

    #[test]
    fn order_two_is_never_worse_than_order_one_on_structured_data() {
        // `a b c` and `a b d` — after `b` alone the next is uncertain; after `a b` it still is,
        // but after `x b` vs `a b` the deeper context separates them.
        let mut f = FlowFold::new();
        for _ in 0..10 {
            f.record_episode(&seq(&["a", "b", "c"]));
            f.record_episode(&seq(&["x", "b", "d"]));
        }
        // H(next|prev) averages over EVERY context, joint-weighted — not just the ambiguous one.
        // a→b and x→b are deterministic (0 bits) and carry half the mass; b→{c,d} is 1 bit and
        // carries the other half. So the average is 0.5, not ~1.0.
        let h1 = f.conditional_entropy_1();
        assert!(
            (h1 - 0.5).abs() < 1e-6,
            "half the transitions are ambiguous at order 1, got {h1}"
        );
        assert!(
            f.conditional_entropy_2() < 1e-9,
            "the pair (a,b) vs (x,b) resolves it"
        );
    }

    #[test]
    fn fuse_is_shard_order_independent() {
        let mut a = FlowFold::new();
        a.record_episode(&seq(&["r", "e"]));
        let mut b = FlowFold::new();
        b.record_episode(&seq(&["r", "e"]));
        a.fuse(b);
        assert_eq!(a.episodes(), 2);
        assert_eq!(a.transitions(), 2);
        assert!((a.conditional_entropy_1()).abs() < 1e-9);
    }
}
