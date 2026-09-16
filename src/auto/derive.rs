//! `auto::derive` — reasoning that is arithmetic, answered as arithmetic.
//!
//! ## Where this came from
//!
//! Six agent-shaped decisions were put to the local LFM2.5-8B-A1B and its `reasoning_content` read.
//! Four of the six were spending their entire deliberation deriving something the codebase already
//! computes exactly:
//!
//! | task | reasoning tokens | what the model actually did |
//! |---|---:|---|
//! | path-join | **513** | `cd /home/u/proj` + listing `ast.rs` → `/home/u/proj/src/ast.rs` |
//! | cache-hit | **539** | "already read, nothing wrote since" → `no` |
//! | tool-select | 270 | schema + "show me the Cargo.toml" → `Read(file_path=…)` |
//! | line arithmetic | 127 | `1284 − (400−200+1)` = `1083` |
//! | next-tool | 387 | grep hit → the follow-up call |
//! | error recovery | 327 | genuinely inferential — **stays with the model** |
//!
//! 513 tokens for a `join(cwd, rel)` that [`crate::auto::resolve`] performs in microseconds. 539
//! for a boolean [`crate::auto::route`] already derives from observed writes. These are not hard
//! problems the model is solving; they are easy problems it is re-deriving in prose because nothing
//! answered them first.
//!
//! ## The contract
//!
//! Each solver returns `Option<Answer>`: `Some` when the answer follows **necessarily** from the
//! given facts, `None` otherwise. `None` is the common case and the safe one — it means the request
//! goes to a model, exactly as it does today.
//!
//! A solver that guesses is worse than no solver, because a wrong deterministic answer carries the
//! authority of a computation. So every one of these is a *total function of stated inputs*: no
//! heuristics on free text, no "probably means", no defaults filled in for missing facts.
//!
//! ## Where it sits
//!
//! Before the model, and before the switchyard:
//!
//! ```text
//! request → auto::route (Served / Argument) → auto::derive → auto::switchyard → model
//! ```
//!
//! A derived answer is [`crate::auto::scorecard::Rung::Served`]: no model ran, and unlike a cached
//! result it is *recomputable*, so it can be checked rather than trusted.
//!
//! ## What this is not
//!
//! Not a general reasoner and not a fallback. It covers four narrow shapes found by reading real
//! reasoning traces. Adding a fifth means finding a fifth in the traces first — the module is a
//! record of measured waste, not a wish list.

use crate::auto::resolve::{join, normalize};

/// A deterministically derived answer, with the work shown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    /// The answer itself.
    pub value: String,
    /// Which solver produced it — an unattributable answer is indistinguishable from a guess.
    pub by: &'static str,
    /// The derivation, so a reviewer can check it rather than trust it.
    pub because: String,
}

impl Answer {
    fn new(by: &'static str, value: impl Into<String>, because: impl Into<String>) -> Answer {
        Answer {
            value: value.into(),
            by: by.into(),
            because: because.into(),
        }
    }
}

/// Resolve a relative path against a known working directory.
///
/// Displaces the **513-token** path-join above. This is `join` + `normalize` from
/// [`crate::auto::resolve`]; it exists here only to name the reasoning shape it replaces.
///
/// `None` when the cwd is not absolute — without a root there is no unique answer, and inventing
/// one is precisely the failure mode a deterministic solver must not have.
#[must_use]
pub fn path_join(cwd: &str, relative: &str) -> Option<Answer> {
    if !cwd.starts_with('/') {
        return None;
    }
    if relative.is_empty() {
        return None;
    }
    let abs = join(cwd, relative);
    Some(Answer::new(
        "path-join",
        abs.clone(),
        format!("cwd `{}` + `{relative}` → `{abs}`", normalize(cwd)),
    ))
}

/// Lines remaining after reading an inclusive range.
///
/// Displaces the **127-token** arithmetic above, which the model got right —
/// `1284 − (400 − 200 + 1) = 1083` — after 127 tokens of showing its working.
///
/// `None` when the range is not a sub-range of the file: an out-of-range read is a caller bug, and
/// answering it with a plausible number hides it.
#[must_use]
pub fn lines_remaining(total: u64, read_from: u64, read_to: u64) -> Option<Answer> {
    if read_from == 0 || read_to < read_from || read_to > total {
        return None;
    }
    let read = read_to - read_from + 1;
    let remaining = total - read_to;
    Some(Answer::new(
        "lines-remaining",
        remaining.to_string(),
        format!(
            "{total} total, read {read_from}..={read_to} ({read} lines), {total} − {read_to} = {remaining} after the range"
        ),
    ))
}

/// Whether a path must be re-read.
///
/// Displaces the **539-token** cache decision above. It is a boolean function of two observed
/// facts and nothing else, which is why 539 tokens of deliberation produced no information the
/// caller did not already hold.
///
/// The asymmetry is deliberate and matches [`crate::auto::route`]'s measured finding: a *write*
/// forces a re-read, but the absence of an observed write only licenses skipping it when the
/// observer could actually have seen every writer. `saw_all_writers = false` yields
/// `Some("yes")` — re-read — because an unseen writer is the case that produced 4 wrong answers
/// out of 6 when the router tried to serve re-reads from cache.
#[must_use]
pub fn needs_reread(read_before: bool, wrote_since: bool, saw_all_writers: bool) -> Option<Answer> {
    if !read_before {
        return Some(Answer::new(
            "reread",
            "yes",
            "never read in this session".to_string(),
        ));
    }
    if wrote_since {
        return Some(Answer::new(
            "reread",
            "yes",
            "a write to this path was observed since the read".to_string(),
        ));
    }
    if !saw_all_writers {
        return Some(Answer::new(
            "reread",
            "yes",
            "a concurrent writer could not be observed, so absence of a write is not evidence"
                .to_string(),
        ));
    }
    Some(Answer::new(
        "reread",
        "no",
        "read this session, no write observed, and every writer was observable".to_string(),
    ))
}

/// Pick the tool for a request from a declared schema.
///
/// Displaces the **270-token** tool selection above. It is deliberately the weakest solver here
/// and answers only when the request names **exactly one** tool's trigger — the schema does the
/// discriminating, not a heuristic over the request text.
///
/// `tools` is `(name, triggers)`. Ambiguity returns `None`: two candidates means the schema does
/// not determine the answer, and a solver that broke the tie would be guessing.
#[must_use]
pub fn select_tool(request: &str, tools: &[(&'static str, &[&str])]) -> Option<Answer> {
    let lower = request.to_ascii_lowercase();
    let mut hits: Vec<&'static str> = Vec::new();
    for (name, triggers) in tools {
        if triggers
            .iter()
            .any(|t| lower.contains(&t.to_ascii_lowercase()))
        {
            if !hits.contains(name) {
                hits.push(name);
            }
        }
    }
    match hits.len() {
        1 => Some(Answer::new(
            "tool-select",
            hits[0],
            format!("exactly one declared tool matched `{request}`"),
        )),
        _ => None,
    }
}

/// A `head`/`tail`/`sed -n`/`wc -l`/`cat` request, parsed from a shell command.
///
/// The largest derivable class in the corpus: **5,231 calls, 12 MB of output** (10.2% of all tool
/// calls). Every one of them is arithmetic over text the session has usually already read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Slice {
    /// First `n` lines.
    Head(usize),
    /// Last `n` lines.
    Tail(usize),
    /// Inclusive 1-indexed range, `sed -n 'A,Bp'`.
    Range(usize, usize),
    /// Line count only.
    Count,
    /// The whole file.
    All,
}

/// Parse a slice request out of a shell command, returning `(slice, path)`.
///
/// Deliberately narrow. It recognises the exact forms the corpus contains and returns `None` for
/// anything else — a pipeline, a glob, a redirect, multiple files. Guessing at a command's intent
/// is how a "deterministic" layer starts producing confident nonsense, so anything with a `|`,
/// `>`, `*`, `$(` or `&&` is refused outright rather than partially understood.
#[must_use]
pub fn parse_slice(cmd: &str) -> Option<(Slice, String)> {
    let c = cmd.trim();
    if c.contains('|') || c.contains('>') || c.contains('*') || c.contains("$(") || c.contains("&&")
    {
        return None;
    }
    let toks: Vec<&str> = c.split_whitespace().collect();
    let verb = *toks.first()?;
    // The path is the last token, and must look like one rather than a flag.
    let path = toks.last()?;
    if path.starts_with('-') || *path == verb {
        return None;
    }
    let num_after = |flag: &str| -> Option<usize> {
        let i = toks.iter().position(|t| *t == flag)?;
        toks.get(i + 1)?.parse().ok()
    };
    match verb {
        "head" => {
            let n = num_after("-n").or_else(|| {
                // `head -20 file`
                toks.iter()
                    .find(|t| t.starts_with('-') && t[1..].chars().all(|c| c.is_ascii_digit()))
                    .and_then(|t| t[1..].parse().ok())
            });
            Some((Slice::Head(n.unwrap_or(10)), (*path).to_string()))
        }
        "tail" => {
            let n = num_after("-n").or_else(|| {
                toks.iter()
                    .find(|t| t.starts_with('-') && t[1..].chars().all(|c| c.is_ascii_digit()))
                    .and_then(|t| t[1..].parse().ok())
            });
            Some((Slice::Tail(n.unwrap_or(10)), (*path).to_string()))
        }
        "wc" if toks.iter().any(|t| *t == "-l") => Some((Slice::Count, (*path).to_string())),
        "cat" if toks.len() == 2 => Some((Slice::All, (*path).to_string())),
        "sed" => {
            // `sed -n '200,400p' file`
            let spec = toks.iter().find(|t| t.contains(',') && t.contains('p'))?;
            let spec = spec.trim_matches(|c| c == '\'' || c == '"');
            let spec = spec.strip_suffix('p')?;
            let (a, b) = spec.split_once(',')?;
            Some((
                Slice::Range(a.parse().ok()?, b.parse().ok()?),
                (*path).to_string(),
            ))
        }
        _ => None,
    }
}

/// Answer a slice request from text the session already holds.
///
/// **The safety condition is the whole design.** `fresh` must be true: the text was read this
/// session AND no write to that path was observed AND every writer was observable — the exact
/// predicate [`needs_reread`] computes. Serving a slice of stale text is the failure mode that
/// produced 4 wrong answers out of 6 when a cache tried to serve re-reads, and it is worse here
/// because the caller receives file *content* and has no way to tell it is old.
///
/// `None` whenever the text is not known-fresh, the range is out of bounds, or the command was not
/// one of the recognised forms.
#[must_use]
pub fn slice_of(cmd: &str, cached_text: Option<&str>, fresh: bool) -> Option<Answer> {
    let (slice, path) = parse_slice(cmd)?;
    if !fresh {
        return None;
    }
    let text = cached_text?;
    let lines: Vec<&str> = text.lines().collect();
    let n = lines.len();
    let (value, how) = match slice {
        Slice::Count => (n.to_string(), format!("{n} lines in the held text")),
        Slice::All => (text.to_string(), format!("whole file, {n} lines")),
        Slice::Head(k) => {
            let k = k.min(n);
            (lines[..k].join("\n"), format!("first {k} of {n} lines"))
        }
        Slice::Tail(k) => {
            let k = k.min(n);
            (lines[n - k..].join("\n"), format!("last {k} of {n} lines"))
        }
        Slice::Range(a, b) => {
            if a == 0 || b < a || b > n {
                return None;
            }
            (
                lines[a - 1..b].join("\n"),
                format!("lines {a}..={b} of {n}"),
            )
        }
    };
    Some(Answer::new(
        "file-slice",
        value,
        format!("`{cmd}` over held text for `{path}`: {how}"),
    ))
}

/// The working directory after a `cd`.
///
/// 163 calls in the corpus. [`crate::auto::resolve::ShellState`] already tracks this; nothing
/// exposed it as an answer. `None` for a relative `cd` with no known cwd, and for `cd -`, whose
/// answer depends on history this does not hold.
#[must_use]
pub fn cwd_after(current: &str, cd_target: &str) -> Option<Answer> {
    let t = cd_target.trim();
    if t.is_empty() || t == "-" {
        return None;
    }
    let next = if t.starts_with('/') {
        normalize(t)
    } else {
        if !current.starts_with('/') {
            return None;
        }
        join(current, t)
    };
    Some(Answer::new(
        "cwd-after",
        next.clone(),
        format!("`cd {t}` from `{current}` → `{next}`"),
    ))
}

/// Every reasoning shape this module covers, for reporting.
pub const SOLVERS: [&str; 6] = [
    "path-join",
    "lines-remaining",
    "reread",
    "tool-select",
    "file-slice",
    "cwd-after",
];

/// Reasoning tokens the local model spent on each shape, measured on
/// `LFM2.5-8B-A1B` at `temperature=0`. Used to report displaced cost, and labelled as what it is:
/// six observations, not a distribution.
pub const MEASURED_TOKENS: [(&str, u32); 4] = [
    ("path-join", 513),
    ("reread", 539),
    ("tool-select", 270),
    ("lines-remaining", 127),
];

/// Total reasoning tokens the four solvers displace, on the measured sample.
#[must_use]
pub fn displaced_tokens() -> u32 {
    MEASURED_TOKENS.iter().map(|(_, t)| t).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_join_answers_the_513_token_question_exactly() {
        // The probe's own case: `cd /home/u/proj`, listing showed `ast.rs` under `src/`.
        let a = path_join("/home/u/proj", "src/ast.rs").expect("cwd is absolute");
        assert_eq!(a.value, "/home/u/proj/src/ast.rs");
        assert_eq!(a.by, "path-join");
        assert!(
            a.because.contains("→"),
            "the derivation is shown, not asserted"
        );
    }

    #[test]
    fn path_join_normalises_rather_than_concatenating() {
        assert_eq!(
            path_join("/a/b/", "../c/./d.rs").expect("some").value,
            "/a/c/d.rs"
        );
    }

    #[test]
    fn a_relative_cwd_has_no_unique_answer_so_none_is_returned() {
        assert_eq!(path_join("proj", "src/x.rs"), None);
        assert_eq!(path_join("/a", ""), None);
    }

    #[test]
    fn line_arithmetic_states_which_question_it_answered() {
        // The probe asked "how many lines remain unread AFTER line 400?" on a 1284-line file with
        // 200..=400 read. This answers the literal question: 1284 − 400 = 884.
        //
        // The model answered 1083 after 127 reasoning tokens — 1284 − 201, i.e. every unread line
        // INCLUDING 1..199. Neither is a mistake; they answer different readings of an ambiguous
        // question, and 199 + 884 = 1083 reconciles them exactly.
        //
        // That is the deterministic solver's real advantage, and it is not speed: its
        // interpretation is FIXED AND STATED in `because`, so a disagreement is visible instead of
        // being buried in prose that sounds equally confident either way.
        let a = lines_remaining(1284, 200, 400).expect("in range");
        assert_eq!(a.value, "884");
        assert!(
            a.because.contains("after the range"),
            "the reading is stated: {}",
            a.because
        );
        assert_eq!(199 + 884, 1083, "the two readings reconcile");
    }

    #[test]
    fn an_out_of_range_read_is_refused_not_answered_plausibly() {
        assert_eq!(lines_remaining(100, 50, 200), None, "read past the end");
        assert_eq!(lines_remaining(100, 0, 10), None, "lines are 1-indexed");
        assert_eq!(lines_remaining(100, 60, 50), None, "inverted range");
    }

    #[test]
    fn reading_to_the_last_line_leaves_zero_remaining() {
        assert_eq!(lines_remaining(100, 1, 100).expect("some").value, "0");
    }

    #[test]
    fn a_write_forces_a_reread_even_when_everything_was_observable() {
        let a = needs_reread(true, true, true).expect("decidable");
        assert_eq!(a.value, "yes");
        assert!(a.because.contains("write"));
    }

    #[test]
    fn an_unobservable_writer_forces_a_reread_because_absence_is_not_evidence() {
        // This is the asymmetry that cost the router 4 wrong answers out of 6.
        let a = needs_reread(true, false, false).expect("decidable");
        assert_eq!(a.value, "yes");
        assert!(a.because.contains("not evidence"));
    }

    #[test]
    fn the_539_token_question_is_a_boolean() {
        // "already read, nothing wrote since" — the model's answer was `no`, after 539 tokens.
        let a = needs_reread(true, false, true).expect("decidable");
        assert_eq!(a.value, "no");
    }

    #[test]
    fn tool_selection_answers_only_when_the_schema_decides_it() {
        let tools: [(&str, &[&str]); 3] = [
            ("Read", &["show me", "read", "open"]),
            ("Grep", &["search for", "find occurrences"]),
            ("Bash", &["run", "execute"]),
        ];
        let a = select_tool("show me the Cargo.toml", &tools).expect("one match");
        assert_eq!(a.value, "Read");

        // Two triggers match → the schema does not determine it → no answer.
        assert_eq!(select_tool("show me and run the tests", &tools), None);
        // None match → no answer.
        assert_eq!(select_tool("what do you think about this", &tools), None);
    }

    #[test]
    fn every_answer_names_the_solver_that_produced_it() {
        let answers = [
            path_join("/a", "b").expect("some"),
            lines_remaining(10, 1, 2).expect("some"),
            needs_reread(true, true, true).expect("some"),
        ];
        for a in answers {
            assert!(SOLVERS.contains(&a.by), "unattributed answer: {}", a.by);
            assert!(!a.because.is_empty(), "no derivation shown");
        }
    }

    const SAMPLE: &str = "l1\nl2\nl3\nl4\nl5\nl6\nl7\nl8\nl9\nl10";

    #[test]
    fn the_recognised_slice_forms_parse() {
        assert_eq!(
            parse_slice("head -n 3 a.rs"),
            Some((Slice::Head(3), "a.rs".into()))
        );
        assert_eq!(
            parse_slice("head -20 a.rs"),
            Some((Slice::Head(20), "a.rs".into()))
        );
        assert_eq!(
            parse_slice("tail -n 2 a.rs"),
            Some((Slice::Tail(2), "a.rs".into()))
        );
        assert_eq!(
            parse_slice("wc -l a.rs"),
            Some((Slice::Count, "a.rs".into()))
        );
        assert_eq!(parse_slice("cat a.rs"), Some((Slice::All, "a.rs".into())));
        assert_eq!(
            parse_slice("sed -n '200,400p' a.rs"),
            Some((Slice::Range(200, 400), "a.rs".into()))
        );
        // head with no -n is 10 by POSIX default.
        assert_eq!(
            parse_slice("head a.rs"),
            Some((Slice::Head(10), "a.rs".into()))
        );
    }

    #[test]
    fn anything_compound_is_refused_rather_than_half_understood() {
        // Guessing at a command's intent is how a deterministic layer starts producing confident
        // nonsense.
        for cmd in [
            "head -n 5 a.rs | grep foo",
            "cat a.rs > b.rs",
            "head -n 5 *.rs",
            "cat $(ls) ",
            "cd /x && cat a.rs",
            "grep foo a.rs",
        ] {
            assert_eq!(parse_slice(cmd), None, "should refuse: {cmd}");
        }
    }

    #[test]
    fn a_slice_is_served_from_held_text_exactly() {
        let a = slice_of("head -n 3 a.rs", Some(SAMPLE), true).expect("fresh and parseable");
        assert_eq!(a.value, "l1\nl2\nl3");
        assert_eq!(a.by, "file-slice");

        assert_eq!(
            slice_of("tail -n 2 a.rs", Some(SAMPLE), true)
                .expect("some")
                .value,
            "l9\nl10"
        );
        assert_eq!(
            slice_of("sed -n '4,6p' a.rs", Some(SAMPLE), true)
                .expect("some")
                .value,
            "l4\nl5\nl6"
        );
        assert_eq!(
            slice_of("wc -l a.rs", Some(SAMPLE), true)
                .expect("some")
                .value,
            "10"
        );
    }

    #[test]
    fn stale_text_is_never_served_because_the_caller_cannot_tell() {
        // The whole safety condition. Content served from stale text looks identical to fresh
        // content, which makes it worse than a stale boolean.
        assert_eq!(slice_of("head -n 3 a.rs", Some(SAMPLE), false), None);
        assert_eq!(slice_of("head -n 3 a.rs", None, true), None, "no text held");
    }

    #[test]
    fn an_out_of_bounds_range_is_refused_not_clamped() {
        assert_eq!(slice_of("sed -n '5,99p' a.rs", Some(SAMPLE), true), None);
        assert_eq!(slice_of("sed -n '0,3p' a.rs", Some(SAMPLE), true), None);
    }

    #[test]
    fn asking_for_more_lines_than_exist_yields_the_whole_file() {
        // `head -n 999` on a 10-line file is not an error in POSIX and is not one here.
        assert_eq!(
            slice_of("head -n 999 a.rs", Some(SAMPLE), true)
                .expect("some")
                .value,
            SAMPLE
        );
    }

    #[test]
    fn cwd_after_cd_is_a_join_not_a_deliberation() {
        assert_eq!(cwd_after("/a/b", "../c").expect("some").value, "/a/c");
        assert_eq!(cwd_after("/a/b", "/x/y").expect("some").value, "/x/y");
        assert_eq!(cwd_after("/a/b", "sub").expect("some").value, "/a/b/sub");
    }

    #[test]
    fn cd_dash_depends_on_history_this_does_not_hold() {
        assert_eq!(cwd_after("/a/b", "-"), None);
        assert_eq!(cwd_after("relative", "sub"), None, "no absolute root");
    }

    #[test]
    fn the_displaced_cost_is_the_measured_sum_not_an_estimate() {
        assert_eq!(displaced_tokens(), 513 + 539 + 270 + 127);
        assert_eq!(displaced_tokens(), 1449);
    }
}
