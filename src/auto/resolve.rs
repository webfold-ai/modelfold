//! `auto::resolve` — the path resolver (plan item **P2**).
//!
//! ## The measurement that made this the gating item
//!
//! Reading real `grep → Read` pairs out of the corpus, the path a `Read` used was **never** a
//! literal substring of the search output that produced it. Not because the agent invented it —
//! because it was *rebased and variable-expanded*:
//!
//! ```text
//! search:  find $S/src/vector -name '*.ts' | sed "s|$P/src/modules/||"
//! output:  vector/index.ts
//!          fulltext/drivers/index.ts
//! read:    /home/ctown/.../packages/search/src/fulltext/drivers/index.ts
//! ```
//!
//! The agent stripped a prefix to read the listing, then had to put it back. Whole-string
//! containment is blind to `~`, `$VAR`, a `cd`, and a `sed`-removed prefix, so it scored these as
//! novel. Allowing for rebasing, **87.8% of 3,154 real `Read` paths are recoverable** from prior
//! context — and every retrieval class the elimination budget marks subsumable needs a path to
//! fire on.
//!
//! ## What this module is
//!
//! A small deterministic shell-state machine: watch the commands the agent runs, learn `cd` and
//! `VAR=value`, and expand a token the way the shell would. Then, given a target path, say
//! **how** it could have been produced — [`Provenance`] — or that it could not.
//!
//! It is a *resolver*, not a *selector*. Knowing the path is reachable from a prior output is
//! necessary and not sufficient: a `grep` listing 300 files makes all 300 reachable, and picking
//! the right one is a different job (`auto::synth`'s). This module answers "is the target in the
//! reachable set, and by what transformation" — the question whose answer bounds that job.
//!
//! ## Deliberately not a filesystem
//!
//! Nothing here touches disk. It resolves *textually*, from what the transcript recorded, because
//! the corpus is historical: the files a 2026-02 session read may not exist now, and a resolver
//! that stats the filesystem would silently score today's tree instead of that session's.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use apeiron::map::hashtrinity::Table;

/// How a target path was reached from context. Ordered cheapest-first, which is also
/// most-certain-first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Provenance {
    /// The exact absolute path appeared verbatim.
    Literal,
    /// It appeared after `~` / `$VAR` expansion.
    Expanded { var: String },
    /// A relative path in context, joined to the session's current directory.
    Cwd { relative: String },
    /// A relative path in context, joined to a directory the agent had named.
    Rebased { base: String, relative: String },
    /// Only the final component matched — the weakest claim, kept separate so it is never
    /// counted as a resolution without saying so.
    Basename,
}

impl Provenance {
    /// Is this a full path reconstruction, as opposed to a bare basename match?
    #[must_use]
    pub fn is_full(&self) -> bool {
        !matches!(self, Provenance::Basename)
    }

    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Provenance::Literal => "literal",
            Provenance::Expanded { .. } => "expanded",
            Provenance::Cwd { .. } => "cwd-joined",
            Provenance::Rebased { .. } => "rebased",
            Provenance::Basename => "basename-only",
        }
    }
}

/// Collapse `.` and `..` and duplicate separators. Purely lexical — a `..` is removed with its
/// predecessor without asking the filesystem whether that predecessor was a symlink, which is the
/// same choice `path.normalize` makes in every language and is right here because there is no
/// filesystem to ask.
#[must_use]
pub fn normalize(path: &str) -> String {
    let absolute = path.starts_with('/');
    let mut out: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if !out.is_empty() && *out.last().expect("non-empty") != ".." {
                    out.pop();
                } else if !absolute {
                    out.push("..");
                }
            }
            p => out.push(p),
        }
    }
    let joined = out.join("/");
    if absolute {
        format!("/{joined}")
    } else {
        joined
    }
}

/// Join `base` and `rel` unless `rel` is already absolute.
#[must_use]
pub fn join(base: &str, rel: &str) -> String {
    if rel.starts_with('/') {
        return normalize(rel);
    }
    normalize(&format!("{}/{rel}", base.trim_end_matches('/')))
}

/// The shell state a session accumulates: home, current directory, and the variables the agent
/// assigned to itself.
#[derive(Clone, Debug)]
pub struct ShellState {
    home: String,
    cwd: String,
    vars: Table<String, String>,
    /// Absolute directories the agent has *named* — the bases a relative listing might be rooted
    /// at. A SET, not a list: the only question ever asked of it is membership, and asking that
    /// of a vector is what forced the caps this module used to carry.
    bases: Table<String, bool>,
}

impl ShellState {
    #[must_use]
    pub fn new(home: &str, cwd: &str) -> Self {
        ShellState {
            home: home.trim_end_matches('/').to_string(),
            cwd: normalize(cwd),
            vars: Table::new(),
            bases: Table::new(),
        }
    }

    #[must_use]
    pub fn cwd(&self) -> &str {
        &self.cwd
    }

    /// Is `dir` a directory this session named? The one question the base set is asked.
    #[must_use]
    pub fn is_base(&self, dir: &str) -> bool {
        self.bases.has(&dir.to_string())
    }

    /// Expand `~`, `$VAR` and `${VAR}` using what the session has assigned. Unknown variables are
    /// left as written — substituting an empty string would fabricate a path like `/src/x.rs`
    /// that the agent never referred to.
    #[must_use]
    pub fn expand(&self, tok: &str) -> String {
        let mut s = if tok == "~" {
            self.home.clone()
        } else if let Some(rest) = tok.strip_prefix("~/") {
            format!("{}/{rest}", self.home)
        } else {
            tok.to_string()
        };
        // Scan FORWARD with a cursor, never restarting. A shell substitutes a variable's value
        // literally and does not re-expand what it just inserted; restarting the scan at 0 (as an
        // earlier pass did) re-reads the substituted text, so a value containing `$` — including
        // the self-referential `V=$V/x` that real commands use to extend a path — expands without
        // termination. Measured: one 208 KB transcript in the corpus hung the whole run on this.
        let mut cursor = 0usize;
        while let Some(rel_i) = s[cursor..].find('$') {
            let i = cursor + rel_i;
            let after = &s[i + 1..];
            let (name, consumed) = if let Some(rest) = after.strip_prefix('{') {
                match rest.find('}') {
                    Some(j) => (&rest[..j], j + 3), // ${ + name + }
                    None => break,
                }
            } else {
                let end = after
                    .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .unwrap_or(after.len());
                if end == 0 {
                    cursor = i + 1; // a bare `$` — step over it
                    continue;
                }
                (&after[..end], end + 1)
            };
            let Some(val) = self.vars.get(&name.to_string()).cloned() else {
                cursor = i + 1; // unknown — leave it written, do not invent, keep scanning
                continue;
            };
            s.replace_range(i..i + consumed, &val);
            cursor = i + val.len();
        }
        s
    }

    /// Expand, then make absolute against the current directory, then normalize.
    #[must_use]
    pub fn absolutize(&self, tok: &str) -> String {
        let e = self.expand(tok);
        if e.starts_with('/') {
            normalize(&e)
        } else {
            join(&self.cwd, &e)
        }
    }

    fn remember_base(&mut self, dir: &str) {
        if dir.len() < 2 || !dir.starts_with('/') {
            return;
        }
        self.bases.mark(normalize(dir));
    }

    /// Learn from one command the agent ran: `VAR=value` assignments, `cd` targets, and any
    /// absolute directory it named (a rebase candidate).
    pub fn observe_command(&mut self, cmd: &str) {
        for seg in cmd
            .split("&&")
            .flat_map(|s| s.split(';'))
            .flat_map(|s| s.split('|'))
        {
            let toks: Vec<&str> = seg.split_whitespace().collect();
            let mut i = 0;
            while i < toks.len() {
                let t = toks[i];
                // `VAR=value` — an assignment, wherever it appears in the segment.
                if let Some(eq) = t.find('=') {
                    let (name, val) = (&t[..eq], &t[eq + 1..]);
                    if !name.is_empty()
                        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                        && !name.chars().next().is_some_and(|c| c.is_ascii_digit())
                    {
                        let expanded = self.expand(val.trim_matches(['"', '\'']));
                        if !expanded.is_empty() {
                            self.vars.put(name.to_string(), expanded.clone());
                            self.remember_base(&normalize(&expanded));
                        }
                        i += 1;
                        continue;
                    }
                }
                if t == "cd" {
                    if let Some(target) = toks.get(i + 1) {
                        let next = self.absolutize(target.trim_matches(['"', '\'']));
                        if next.starts_with('/') {
                            self.cwd = next.clone();
                            self.remember_base(&next);
                        }
                    }
                    i += 2;
                    continue;
                }
                // A directory named as an argument is a rebase base: the corpus pattern
                // `S=<root>; find $S/src ... | sed "s|$S/src/||"` roots its relative listing at
                // `$S/src`, which is an ARGUMENT, not the assignment and not a `cd`. Dropping
                // this source entirely made that case unresolvable.
                //
                // Only the directory form is taken (a token with a dot in its last component is
                // treated as a file and contributes its parent), and `sync_derived` caps how many
                // distinct bases are ever crossed — an earlier pass took every path and every
                // parent unbounded, and since each new base is crossed with every known relative,
                // a 200-transcript run did not finish in 500s.
                let e = self.expand(t.trim_matches(['"', '\'']));
                if e.starts_with('/') && e.len() > 1 {
                    let n = normalize(&e);
                    let last = n.rsplit('/').next().unwrap_or("");
                    if last.contains('.') {
                        if let Some((parent, _)) = n.rsplit_once('/') {
                            if parent.len() > 1 {
                                self.remember_base(parent);
                            }
                        }
                    } else {
                        self.remember_base(&n);
                    }
                }
                i += 1;
            }
        }
    }
}

/// Path-looking tokens in a blob of tool output, in first-seen order.
///
/// Deliberately permissive on shape and strict on noise: anything containing `/` and no
/// whitespace counts, but leading list markers, line-number prefixes (`12:`) and surrounding
/// punctuation are trimmed, because `rg -n` and `find` output is what this reads.
#[must_use]
pub fn paths_in(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    // Membership via a Table, not a linear scan of `out`. A single `find` result can carry tens
    // of thousands of path tokens, and the `out.iter().any(..)` dedup this replaced was O(n^2) —
    // measured: it alone kept a 150-transcript run from finishing in 400s.
    let mut seen: Table<String, bool> = Table::new();
    for raw in text.split(|c: char| c.is_whitespace()) {
        let mut t = raw.trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\'' | '(' | ')' | '[' | ']' | ',' | ';' | '`' | '*'
            )
        });
        // `rg -n` prefixes `path:line:` — keep the path half.
        if let Some((head, rest)) = t.split_once(':') {
            if rest.chars().next().is_some_and(|c| c.is_ascii_digit()) && head.contains('/') {
                t = head;
            }
        }
        let t = t.trim_end_matches(':');
        if t.len() < 3 || !t.contains('/') || t.contains("://") {
            continue;
        }
        if !seen.has(&t.to_string()) {
            seen.mark(t.to_string());
            out.push(t.to_string());
        }
    }
    out
}

/// Accumulates what a session has seen and answers: could this path have been produced?
///
/// **The lookup is the key, not a search.** An earlier pass kept `relatives` and `bases` as
/// `Vec<String>` and answered a query by scanning `relatives × bases`, then precomputed that
/// cross-product to make queries cheap, then capped the inputs to make the precompute cheap. All
/// three were compensating for the same mistake: using a vector where the question is membership.
///
/// `apeiron`'s faces answer it directly — `mark`/`has` for the relative and base sets — and
/// once membership is O(1) the cross-product is unnecessary. A target path is decomposed into its
/// own `(prefix, suffix)` splits and each is looked up: at most one hash probe per path component,
/// no precompute, no caps, and nothing to tune.
pub struct Resolver {
    state: ShellState,
    /// Absolute paths already emitted or named — the membership face.
    seen: Table<String, bool>,
    /// Relative path tokens harvested from outputs — the membership face.
    relatives: Table<String, bool>,
    /// Final components seen, as the last-resort face.
    basenames: Table<String, bool>,
}

impl Resolver {
    #[must_use]
    pub fn new(home: &str, cwd: &str) -> Self {
        Resolver {
            state: ShellState::new(home, cwd),
            seen: Table::new(),
            relatives: Table::new(),
            basenames: Table::new(),
        }
    }

    #[must_use]
    pub fn state(&self) -> &ShellState {
        &self.state
    }

    /// Reset for a new episode, keeping `home` — a human turn resets the agent's context, and
    /// carrying reachability across that boundary would manufacture provenance.
    pub fn reset_episode(&mut self, cwd: &str) {
        let home = self.state.home.clone();
        self.state = ShellState::new(&home, cwd);
        self.seen = Table::new();
        self.relatives = Table::new();
        self.basenames = Table::new();
    }

    fn note_path(&mut self, tok: &str) {
        let n = normalize(tok);
        if n.is_empty() {
            return;
        }
        if n.starts_with('/') {
            self.seen.mark(n.clone());
        } else {
            self.relatives.mark(n.clone());
        }
        if let Some(b) = n.rsplit('/').next() {
            if !b.is_empty() {
                self.basenames.mark(b.to_string());
            }
        }
    }

    /// Observe one tool call's arguments (a command teaches shell state; every argument is a
    /// potential path) and its output.
    pub fn observe(&mut self, _tool: &str, args: &[(String, String)], output: &str) {
        for (k, v) in args {
            if k == "command" {
                self.state.observe_command(v);
            }
            for p in paths_in(v) {
                let abs = self.state.expand(&p);
                self.note_path(&abs);
            }
        }
        for p in paths_in(output) {
            self.note_path(&p);
        }
    }

    /// Could `target` have been produced from what has been observed, and how?
    ///
    /// Walks the target's own component splits from longest-suffix to shortest, so the most
    /// specific reconstruction wins. At most one probe per component — no cross-product.
    #[must_use]
    pub fn provenance_of(&self, target: &str) -> Option<Provenance> {
        let t = self.state.absolutize(target);

        if self.seen.has(&t) {
            return Some(Provenance::Literal);
        }
        let expanded = self.state.expand(target);
        if expanded != target && self.seen.has(&normalize(&expanded)) {
            return Some(Provenance::Expanded {
                var: target.to_string(),
            });
        }

        let comps: Vec<&str> = t.split('/').filter(|s| !s.is_empty()).collect();
        let cwd = self.state.cwd();
        // Longest suffix first: `a/b/c.rs` is a stronger claim than `c.rs`.
        for split in 1..comps.len() {
            let suffix = comps[split..].join("/");
            if !self.relatives.has(&suffix) {
                continue;
            }
            let prefix = format!("/{}", comps[..split].join("/"));
            if prefix == cwd {
                return Some(Provenance::Cwd { relative: suffix });
            }
            if self.state.is_base(&prefix) {
                return Some(Provenance::Rebased {
                    base: prefix,
                    relative: suffix,
                });
            }
        }

        if let Some(b) = t.rsplit('/').next() {
            if self.basenames.has(&b.to_string()) {
                return Some(Provenance::Basename);
            }
        }
        None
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

    #[test]
    fn normalize_collapses_dots_and_duplicate_slashes() {
        assert_eq!(normalize("/a//b/./c"), "/a/b/c");
        assert_eq!(normalize("/a/b/../c"), "/a/c");
        assert_eq!(normalize("a/b/../../c"), "c");
        assert_eq!(normalize("/a/../.."), "/");
    }

    #[test]
    fn tilde_and_variables_expand_but_unknown_ones_are_left_alone() {
        let mut s = ShellState::new("/home/ctown", "/home/ctown");
        s.observe_command("P=~/projects/fold");
        assert_eq!(s.expand("~/x"), "/home/ctown/x");
        assert_eq!(
            s.expand("$P/src/lib.rs"),
            "/home/ctown/projects/fold/src/lib.rs"
        );
        assert_eq!(s.expand("${P}/a"), "/home/ctown/projects/fold/a");
        // Unknown var: left as written rather than substituted empty, which would fabricate
        // `/src/x.rs` — a path the agent never named.
        assert_eq!(s.expand("$NOPE/src/x.rs"), "$NOPE/src/x.rs");
    }

    #[test]
    fn a_self_referential_variable_terminates_instead_of_expanding_forever() {
        let mut s = ShellState::new("/home/ctown", "/home/ctown");
        // `V=$V/x` is a real shell idiom for extending a path. Re-scanning substituted text
        // makes it non-terminating; substituting literally does not.
        s.observe_command("V=/base");
        s.observe_command("V=$V/x");
        assert_eq!(s.expand("$V/y"), "/base/x/y");
        // A value that itself contains a literal `$` is inserted, not re-expanded.
        s.observe_command("D=/lit");
        s.observe_command("W=$D/$D");
        assert_eq!(s.expand("$W"), "/lit//lit");
    }

    #[test]
    fn an_unknown_variable_mid_string_does_not_stop_later_expansions() {
        let mut s = ShellState::new("/home/ctown", "/home/ctown");
        s.observe_command("K=/known");
        assert_eq!(s.expand("$NOPE/$K"), "$NOPE//known");
    }

    #[test]
    fn cd_moves_the_cwd_and_relatives_resolve_against_it() {
        let mut s = ShellState::new("/home/ctown", "/home/ctown");
        s.observe_command("cd /home/ctown/projects/fold && ls");
        assert_eq!(s.cwd(), "/home/ctown/projects/fold");
        assert_eq!(
            s.absolutize("modelfold/src/lib.rs"),
            "/home/ctown/projects/fold/modelfold/src/lib.rs"
        );
    }

    #[test]
    fn a_literal_absolute_path_seen_in_output_resolves_as_literal() {
        let mut r = Resolver::new("/home/ctown", "/home/ctown");
        r.observe("Bash", &args(&[("command", "ls /x")]), "/x/a.rs\n/x/b.rs\n");
        assert_eq!(r.provenance_of("/x/a.rs"), Some(Provenance::Literal));
    }

    #[test]
    fn the_real_corpus_pattern_resolves_by_rebasing() {
        // Exactly the shape read out of the transcripts: a base assigned to a var, a listing
        // emitted RELATIVE by `sed`, then an absolute Read.
        let mut r = Resolver::new("/home/ctown", "/home/ctown");
        r.observe(
            "Bash",
            &args(&[(
                "command",
                "S=/home/ctown/projects/search; find $S/src -type f | sed \"s|$S/src/||\"",
            )]),
            "vector/index.ts\nfulltext/drivers/index.ts\n",
        );
        let p = r.provenance_of("/home/ctown/projects/search/src/fulltext/drivers/index.ts");
        assert!(
            matches!(p, Some(Provenance::Rebased { .. })),
            "expected a rebase, got {p:?}"
        );
    }

    #[test]
    fn a_variable_written_path_resolves_after_expansion() {
        let mut r = Resolver::new("/home/ctown", "/home/ctown");
        r.observe(
            "Bash",
            &args(&[(
                "command",
                "B=/home/ctown/bedrock; wc -l $B/src/masquerade.rs",
            )]),
            "292\n",
        );
        assert!(r
            .provenance_of("/home/ctown/bedrock/src/masquerade.rs")
            .is_some_and(|p| p.is_full()));
    }

    #[test]
    fn an_unrelated_path_does_not_resolve() {
        let mut r = Resolver::new("/home/ctown", "/home/ctown");
        r.observe("Bash", &args(&[("command", "ls /x")]), "/x/a.rs\n");
        assert_eq!(r.provenance_of("/completely/elsewhere/zz.rs"), None);
    }

    #[test]
    fn a_basename_only_match_is_reported_as_such_and_never_as_a_resolution() {
        let mut r = Resolver::new("/home/ctown", "/home/ctown");
        r.observe(
            "Bash",
            &args(&[("command", "ls")]),
            "/somewhere/else/lib.rs\n",
        );
        let p = r.provenance_of("/a/different/tree/lib.rs");
        assert_eq!(p, Some(Provenance::Basename));
        assert!(!p.expect("some").is_full(), "a basename is not a path");
    }

    #[test]
    fn rg_line_prefixes_are_stripped_from_harvested_paths() {
        let found = paths_in("src/lib.rs:42:    pub fn x() {}\nsrc/other.rs:7: y");
        assert!(found.contains(&"src/lib.rs".to_string()));
        assert!(found.contains(&"src/other.rs".to_string()));
        assert!(!found.iter().any(|p| p.contains(":42")));
    }

    #[test]
    fn urls_are_not_harvested_as_paths() {
        assert!(paths_in("see https://example.dev/a/b for details").is_empty());
    }

    #[test]
    fn resetting_the_episode_drops_reachability_rather_than_carrying_it_over() {
        let mut r = Resolver::new("/home/ctown", "/home/ctown");
        r.observe("Bash", &args(&[("command", "ls /x")]), "/x/a.rs\n");
        assert!(r.provenance_of("/x/a.rs").is_some());
        r.reset_episode("/home/ctown");
        assert_eq!(
            r.provenance_of("/x/a.rs"),
            None,
            "a human turn resets context; carrying it would manufacture provenance"
        );
    }
}
