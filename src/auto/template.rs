//! `auto::template` — the geometry *inside* an argument.
//!
//! ## The measurement this exists to correct
//!
//! `auto::action` abstracts a call to `(tool, params, shapes)` and finds 95% coverage. The
//! argument-provenance sweep then tested whether an argument's **whole value** appeared in prior
//! context, and reported shell commands as 97.5% novel. That number is an artefact of testing the
//! whole string.
//!
//! ```text
//! cd /home/ctown/projects/fold && cargo test -p modelfold --lib
//! ```
//!
//! As one string: never seen before, "novel". As structure: `cd <path> && cargo test -p <name>` —
//! a skeleton that recurs hundreds of times with two slots. Whole-value containment cannot see
//! that, so it reports the most templated argument in the corpus as the most novel one.
//!
//! Two independent readings of an argument, both folds over the same stream:
//!
//! 1. **[`skeleton`]** — the value's shape at token granularity: the first `k` tokens with
//!    path/number/url tokens replaced by slots. Sweeping `k` gives a coverage curve exactly like
//!    the action ladder, and the largest `k` that still repeats is the most specific template
//!    worth compiling.
//! 2. **[`token_provenance`]** — what fraction of a value's *tokens* appeared in prior context,
//!    rather than whether the whole value did. A command assembled entirely from paths and flags
//!    the agent had already seen is composable even though the assembled string is new.
//!
//! ## What a slot is, and why normalisation is conservative
//!
//! A token becomes a slot only when [`crate::auto::action::ArgShape`] classifies it as `Path`,
//! `Number`, or `Url` — the three kinds that are unambiguously *data*. Flags, subcommands and
//! literals stay literal. Normalising more aggressively (every long token → slot) would inflate
//! template coverage by erasing the distinctions that make one template different from another;
//! the point is to measure structure, not to manufacture it.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::action::ArgShape;
use apeiron::map::hashtrinity::Table;

/// The slot markers. Distinct strings so a template reads as a signature, not as prose.
const SLOT_PATH: &str = "<path>";
const SLOT_NUM: &str = "<num>";
const SLOT_URL: &str = "<url>";

/// Normalise one token: data becomes a slot, everything else stays itself (lowercased, so
/// `Cargo` and `cargo` are one template).
#[must_use]
pub fn normalize_token(tok: &str) -> String {
    // `classify` keys on the argument NAME for commands; here every token is a bare value, so
    // pass a neutral key and let the value decide.
    match ArgShape::classify("_", tok) {
        ArgShape::Path => SLOT_PATH.to_string(),
        ArgShape::Number => SLOT_NUM.to_string(),
        ArgShape::Url => SLOT_URL.to_string(),
        _ => tok.to_ascii_lowercase(),
    }
}

/// The value's skeleton at depth `k`: its first `k` whitespace-separated tokens, normalised.
///
/// `k` is a *specificity dial*, not a truncation for convenience. `k=1` is the verb alone
/// (`cargo`), `k=3` is `cargo test -p`, `k=6` is most of a real invocation. Values with fewer
/// than `k` tokens return all of them — a short command is its own complete skeleton, and padding
/// it would make it collide with unrelated ones.
#[must_use]
pub fn skeleton(value: &str, k: usize) -> String {
    value
        .split_whitespace()
        .take(k)
        .map(normalize_token)
        .collect::<Vec<_>>()
        .join(" ")
}

/// How many tokens a value has — the denominator a template coverage number needs to be honest
/// about how much of the value the skeleton actually pinned down.
#[must_use]
pub fn token_count(value: &str) -> usize {
    value.split_whitespace().count()
}

/// Token-level provenance: `(tokens found in context, tokens scored)`.
///
/// Tokens shorter than `min_len` are skipped — a 2-character token appearing somewhere in a
/// megabyte of prior output is a coincidence, and counting it would inflate the result. The
/// returned pair lets the caller pool across values without re-deriving a rate per value.
#[must_use]
pub fn token_provenance(value: &str, ctx: &str, min_len: usize) -> (usize, usize) {
    let mut found = 0;
    let mut scored = 0;
    for tok in value.split_whitespace() {
        if tok.chars().count() < min_len {
            continue;
        }
        scored += 1;
        if ctx.contains(tok) {
            found += 1;
        }
    }
    (found, scored)
}

/// A streaming fold over one argument population (all values of one `(action, param)`), counting
/// skeletons at every depth in `depths`.
///
/// Commutative and mergeable like every other fold here: shard the corpus, [`fuse`](Self::fuse)
/// the parts, read the same curve.
pub struct TemplateFold {
    depths: Vec<usize>,
    /// Key is `"<depth>\u{1}<skeleton>"` so one table carries every depth.
    counts: Table<String, i64>,
    total: i64,
}

impl TemplateFold {
    #[must_use]
    pub fn new(depths: &[usize]) -> Self {
        TemplateFold {
            depths: depths.to_vec(),
            counts: Table::new(),
            total: 0,
        }
    }

    pub fn record(&mut self, value: &str) {
        self.total += 1;
        for d in &self.depths {
            self.counts
                .add(format!("{d}\u{1}{}", skeleton(value, *d)), 1);
        }
    }

    pub fn fuse(&mut self, other: TemplateFold) {
        self.total += other.total;
        self.counts.fuse(other.counts, |a, b| a + b);
    }

    #[must_use]
    pub fn total(&self) -> i64 {
        self.total
    }

    /// `(distinct skeletons, % of values whose skeleton was seen ≥ `min`)` at one depth.
    #[must_use]
    pub fn coverage(&self, depth: usize, min: i64) -> (usize, f64) {
        let prefix = format!("{depth}\u{1}");
        let mut distinct = 0usize;
        let mut covered = 0i64;
        for (k, n) in self.counts.iter() {
            if !k.starts_with(&prefix) {
                continue;
            }
            distinct += 1;
            if *n >= min {
                covered += *n;
            }
        }
        (distinct, 100.0 * covered as f64 / self.total.max(1) as f64)
    }

    /// The most-repeated skeletons at one depth, `(skeleton, count)`, descending.
    #[must_use]
    pub fn top(&self, depth: usize, n: usize) -> Vec<(String, i64)> {
        let prefix = format!("{depth}\u{1}");
        let mut rows: Vec<(String, i64)> = self
            .counts
            .iter()
            .filter(|(k, _)| k.starts_with(&prefix))
            .map(|(k, v)| (k[prefix.len()..].to_string(), *v))
            .collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        rows.truncate(n);
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_with_a_varying_path_collapses_to_one_skeleton() {
        let a = skeleton("cargo test -p modelfold --lib", 3);
        let b = skeleton("cargo test -p webfold --lib", 3);
        assert_eq!(a, b);
        assert_eq!(a, "cargo test -p");
    }

    #[test]
    fn paths_numbers_and_urls_become_slots_but_flags_stay_literal() {
        assert_eq!(normalize_token("/home/ctown/x.rs"), SLOT_PATH);
        assert_eq!(normalize_token("4096"), SLOT_NUM);
        assert_eq!(normalize_token("https://x.dev/a"), SLOT_URL);
        assert_eq!(normalize_token("--release"), "--release");
        assert_eq!(normalize_token("Cargo"), "cargo", "case-folded");
    }

    #[test]
    fn the_same_invocation_over_different_files_is_one_template() {
        let a = skeleton("rg -n foo /home/ctown/a.rs", 4);
        let b = skeleton("rg -n foo /home/ctown/b.rs", 4);
        assert_eq!(a, b);
        assert_eq!(a, "rg -n foo <path>");
    }

    #[test]
    fn a_value_shorter_than_k_is_its_own_complete_skeleton() {
        assert_eq!(skeleton("ls", 5), "ls");
        assert_eq!(token_count("ls"), 1);
        // …and does not collide with a longer command sharing its head.
        assert_ne!(skeleton("ls", 5), skeleton("ls -la /tmp", 5));
    }

    #[test]
    fn deeper_k_is_never_more_covering_than_shallower_k() {
        let mut f = TemplateFold::new(&[1, 2, 3, 4]);
        for v in [
            "cargo test -p modelfold",
            "cargo test -p webfold",
            "cargo build --release",
            "cargo build --lib",
        ] {
            f.record(v);
        }
        let mut last = 101.0;
        for d in [1, 2, 3, 4] {
            let (_, c) = f.coverage(d, 2);
            assert!(c <= last + 1e-9, "coverage must be monotone in k (d={d})");
            last = c;
        }
        assert!(
            (f.coverage(1, 2).1 - 100.0).abs() < 1e-9,
            "all four are cargo"
        );
        assert_eq!(f.coverage(1, 2).0, 1, "one skeleton at k=1");
    }

    #[test]
    fn token_provenance_sees_composition_that_whole_value_containment_misses() {
        let ctx = "/home/ctown/projects/fold\ncargo test -p modelfold";
        let cmd = "cd /home/ctown/projects/fold && cargo test -p modelfold --lib";
        // The assembled string is genuinely new…
        assert!(!ctx.contains(cmd));
        // …but most of its tokens are not.
        let (found, scored) = token_provenance(cmd, ctx, 4);
        assert!(
            found * 2 > scored,
            "majority of scored tokens should be grounded, got {found}/{scored}"
        );
    }

    #[test]
    fn short_tokens_are_not_scored_so_coincidence_cannot_inflate_the_rate() {
        let (found, scored) = token_provenance("a b cd", "xxxxx", 4);
        assert_eq!((found, scored), (0, 0));
    }

    #[test]
    fn fuse_is_shard_order_independent() {
        let mut a = TemplateFold::new(&[2]);
        a.record("cargo test -p x");
        let mut b = TemplateFold::new(&[2]);
        b.record("cargo test -p y");
        a.fuse(b);
        assert_eq!(a.total(), 2);
        assert_eq!(a.coverage(2, 2), (1, 100.0));
        assert_eq!(a.top(2, 1), vec![("cargo test".to_string(), 2)]);
    }
}
