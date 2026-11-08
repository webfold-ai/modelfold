//! `auto::action` — the **abstraction** step: from recorded calls to callable functions.
//!
//! ## The problem this fixes, measured
//!
//! The determinism census keys on `(tool, name, digest(exact input))`. On the real corpus that
//! gives **46,301 distinct signatures out of 48,736 calls** — a 2.4% repeat rate, which reads as
//! "almost nothing the agent does is repeatable." That conclusion is an artefact of the key.
//! `Read { file_path: "a.rs" }` and `Read { file_path: "b.rs" }` are not two behaviours; they are
//! one function, `read(path)`, called twice with different data.
//!
//! Compiling behaviour into functions therefore needs a signature that **separates the shape of a
//! call from its arguments**. That is all this module is: a ladder of abstraction levels, so the
//! repeat rate can be measured at each and the right rung picked from evidence rather than taste.
//!
//! | [`Level`] | Key | What it treats as "the same call" |
//! |---|---|---|
//! | [`Level::Exact`] | tool + every argument value | nothing but a byte-identical repeat |
//! | [`Level::Shape`] | tool + `(param, `[`ArgShape`]`)` | same function, same argument *kinds* |
//! | [`Level::Params`] | tool + parameter names | same function signature, any arguments |
//! | [`Level::Tool`] | tool | the coarsest possible — one action per tool |
//!
//! [`Level::Shape`] is the interesting rung: it is specific enough to be a real function
//! declaration ([`ActionSig::to_tool_def`] hands it straight to [`crate::arch::foldlm::tool`]) and
//! general enough that its instances are training data rather than one-offs.
//!
//! ## Why `Bash` needs the command head
//!
//! Without special handling, every `Bash` call has the one parameter `command: <text>` and the
//! whole tool collapses to a single action — true, useless, and the reason a naive abstraction
//! looks like it works while explaining nothing. `Bash`'s real verb is the **first word of the
//! command** (`cargo`, `git`, `grep`), so [`ArgShape::Command`] carries it. `cargo build` and
//! `cargo test` share an action; `cargo build` and `rm -rf` do not.
//!
//! ## What this is NOT
//!
//! It does not decide that an action *should* be compiled. A signature that repeats is a
//! candidate; whether its behaviour is deterministic is [`crate::auto::trace::CensusFold`]'s
//! verdict, and whether an exact program fits is [`crate::auto::synth`]'s. This module only
//! stops the argument space from hiding the repetition.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::arch::foldlm::tool::{ArgKind, ToolDef};

/// The kind of one argument value — the abstraction that collapses thousands of distinct paths
/// into one parameter.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ArgShape {
    Empty,
    Bool,
    Number,
    /// A URL.
    Url,
    /// A filesystem path.
    Path,
    /// A shell command, carrying its **first word** — the verb that gives the call its identity.
    Command(String),
    /// Free text short enough to be an identifier, a query, or a flag.
    ShortText,
    /// Free text long enough to be a document, a file body, or a patch.
    LongText,
}

/// Values at or below this length are [`ArgShape::ShortText`]; longer ones are
/// [`ArgShape::LongText`]. The split matters because a long value is almost always *content*
/// (a file body, a patch, a prompt) while a short one is almost always a *selector*.
const SHORT_TEXT_MAX: usize = 80;

impl ArgShape {
    /// Classify one `(key, value)` pair.
    ///
    /// The key is consulted, not just the value: `command` is the shell verb wherever it appears,
    /// and that is worth more than any guess made from the value's characters alone.
    #[must_use]
    pub fn classify(key: &str, value: &str) -> ArgShape {
        let v = value.trim();
        if v.is_empty() {
            return ArgShape::Empty;
        }
        if key == "command" {
            return ArgShape::Command(command_head(v));
        }
        if v == "true" || v == "false" {
            return ArgShape::Bool;
        }
        if !v.is_empty()
            && v.chars()
                .all(|c| c.is_ascii_digit() || c == '-' || c == '.')
        {
            return ArgShape::Number;
        }
        if v.starts_with("http://") || v.starts_with("https://") {
            return ArgShape::Url;
        }
        if looks_like_path(v) {
            return ArgShape::Path;
        }
        if v.chars().count() <= SHORT_TEXT_MAX {
            ArgShape::ShortText
        } else {
            ArgShape::LongText
        }
    }

    /// The name used in a signature key and in reports.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            ArgShape::Empty => "empty".into(),
            ArgShape::Bool => "bool".into(),
            ArgShape::Number => "num".into(),
            ArgShape::Url => "url".into(),
            ArgShape::Path => "path".into(),
            ArgShape::Command(head) => format!("cmd:{head}"),
            ArgShape::ShortText => "text".into(),
            ArgShape::LongText => "blob".into(),
        }
    }

    /// The `foldlm_tool` argument kind this shape declares as.
    #[must_use]
    pub fn arg_kind(&self) -> ArgKind {
        match self {
            ArgShape::Bool => ArgKind::Bool,
            ArgShape::Number => ArgKind::Number,
            _ => ArgKind::Text,
        }
    }
}

/// Commands that run *another* command. Their own name says nothing about what the call did, so
/// the head walks past them.
///
/// Measured cost of not doing this: `Bash(command:cmd:timeout)` ranked as the 9th most common
/// "action" in the corpus (1484 calls) — an action that means nothing, assembled from
/// `timeout 580 cargo check`, `timeout 20 ssh …` and every other wrapped invocation pooled under
/// the wrapper. `env`, `nohup` and `time` do the same at smaller scale.
const WRAPPERS: [&str; 10] = [
    "timeout", "env", "nohup", "time", "stdbuf", "nice", "ionice", "command", "exec", "builtin",
];

/// Is this token an argument *to a wrapper* rather than the wrapped command? Durations (`580`,
/// `2m`, `30s`) and flags (`-v`, `--preserve-status`) are; a bare word is the command.
fn wrapper_arg(tok: &str) -> bool {
    tok.starts_with('-')
        || tok.contains('=')
        || (!tok.is_empty()
            && tok
                .trim_end_matches(|c: char| c.is_ascii_alphabetic())
                .chars()
                .all(|c| c.is_ascii_digit())
            && tok.chars().next().is_some_and(|c| c.is_ascii_digit()))
}

/// The verb of ONE command segment: the first word, with any path prefix, `VAR=…` preamble and
/// wrapper (see [`WRAPPERS`]) stripped — so `/usr/bin/du`, `du`, `FOO=1 du` and
/// `timeout 30 du` all read as `du`.
#[must_use]
pub fn command_head(cmd: &str) -> String {
    let mut skipping_wrapper = false;
    // A wrapper flag can take its value as a SEPARATE token (`env -u HOME cargo`,
    // `timeout -k 5 30s rg`). Without consuming it, the flag's value is read as the command —
    // `env -u HOME cargo test` returned `home`. One token of lookahead fixes it.
    let mut eat_flag_value = false;
    for tok in cmd.split_whitespace() {
        // An environment assignment is `NAME=value` where **NAME** is a shell identifier. The
        // VALUE may be anything, including an absolute path.
        //
        // This guard used to also require the whole token to contain no `/`, which meant every
        // `VAR=<absolute path>` preamble fell through to the basename rule and leaked a path
        // segment in as the verb: `D=/home/ctown/projects/fold/castfold/data` produced the verb
        // `data`. Measured cost on the real corpus: 54.4% of tail shell commands (1,189 of 2,186)
        // had a mis-read verb, one fresh singleton action per project directory ever visited —
        // making this bug the single largest generator of the "irreducible" tail.
        if let Some((name, _)) = tok.split_once('=') {
            let ident = !name.is_empty()
                && !name.starts_with('-')
                && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                && !name.starts_with(|c: char| c.is_ascii_digit());
            if ident {
                continue;
            }
        }
        if skipping_wrapper && eat_flag_value {
            eat_flag_value = false;
            continue;
        }
        if skipping_wrapper && wrapper_arg(tok) {
            // A `-x` style flag with no inline `=` may own the next token.
            eat_flag_value = tok.starts_with('-') && !tok.contains('=');
            continue;
        }
        let base = tok.rsplit('/').next().unwrap_or(tok);
        let base = base.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-');
        if base.is_empty() {
            continue;
        }
        let base = base.to_ascii_lowercase();
        if WRAPPERS.contains(&base.as_str()) {
            skipping_wrapper = true;
            continue;
        }
        return base;
    }
    "?".to_string()
}

/// Every verb in a compound command, in order.
///
/// `cd <path> && cargo test` is the single most common command skeleton in this corpus (1729
/// occurrences). Reading only its first verb calls it *navigation*, which is true and useless —
/// the call built something. Splitting on `&&`, `||`, `;` and `|` recovers what actually ran.
/// Duplicate consecutive verbs are kept: `grep … | grep …` really is two greps.
#[must_use]
pub fn command_heads(cmd: &str) -> Vec<String> {
    let mut out = Vec::new();
    for seg in cmd
        .split("&&")
        .flat_map(|s| s.split("||"))
        .flat_map(|s| s.split(';'))
        .flat_map(|s| s.split('|'))
    {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        let h = command_head(seg);
        if h != "?" {
            out.push(h);
        }
    }
    if out.is_empty() {
        out.push("?".to_string());
    }
    out
}

/// A path-ish value: contains a separator, has no whitespace, and is not a URL.
fn looks_like_path(v: &str) -> bool {
    v.contains('/') && !v.contains(char::is_whitespace) && !v.contains("://")
}

/// How coarsely to treat two calls as "the same".
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// Tool name only.
    Tool,
    /// Tool + sorted parameter names.
    Params,
    /// Tool + sorted `(parameter, shape)` — the function declaration.
    Shape,
    /// Tool + every argument value — what the raw census keys on.
    Exact,
}

impl Level {
    /// Every level, coarsest first — for a coverage sweep.
    #[must_use]
    pub fn ladder() -> [Level; 4] {
        [Level::Tool, Level::Params, Level::Shape, Level::Exact]
    }

    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Level::Tool => "tool",
            Level::Params => "tool+params",
            Level::Shape => "tool+params+shapes",
            Level::Exact => "exact (raw census)",
        }
    }
}

/// One abstracted call: a tool and its typed parameters.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ActionSig {
    pub tool: String,
    /// Sorted by parameter name, so argument ORDER never splits one action into two.
    pub params: Vec<(String, ArgShape)>,
}

impl ActionSig {
    /// Abstract one recorded call. `args` is [`crate::auto::transcript::ToolSpan::args`].
    #[must_use]
    pub fn of(tool: &str, args: &[(String, String)]) -> ActionSig {
        let mut params: Vec<(String, ArgShape)> = args
            .iter()
            .map(|(k, v)| (k.clone(), ArgShape::classify(k, v)))
            .collect();
        params.sort();
        ActionSig {
            tool: tool.to_string(),
            params,
        }
    }

    /// The grouping key at one level. `Level::Exact` needs the argument VALUES, which this type
    /// deliberately does not carry — use [`key_at`] for that.
    #[must_use]
    pub fn key(&self, level: Level) -> String {
        match level {
            Level::Tool => self.tool.clone(),
            Level::Params => {
                let names: Vec<&str> = self.params.iter().map(|(k, _)| k.as_str()).collect();
                format!("{}({})", self.tool, names.join(","))
            }
            Level::Shape | Level::Exact => {
                let parts: Vec<String> = self
                    .params
                    .iter()
                    .map(|(k, s)| format!("{k}:{}", s.label()))
                    .collect();
                format!("{}({})", self.tool, parts.join(","))
            }
        }
    }

    /// A `foldlm_tool` declaration for this action — the bridge to the function-calling model.
    /// The tool NAME is the level-`Shape` key, so two shapes of one tool declare as two callable
    /// functions rather than colliding.
    #[must_use]
    pub fn to_tool_def(&self) -> ToolDef {
        let args: Vec<(&str, ArgKind)> = self
            .params
            .iter()
            .map(|(k, s)| (k.as_str(), s.arg_kind()))
            .collect();
        ToolDef::new(self.key(Level::Shape), args)
    }
}

/// The grouping key for one recorded call at any level, including [`Level::Exact`] (which needs
/// the values the [`ActionSig`] abstracts away).
#[must_use]
pub fn key_at(level: Level, tool: &str, args: &[(String, String)]) -> String {
    if level == Level::Exact {
        let mut pairs: Vec<String> = args.iter().map(|(k, v)| format!("{k}={v}")).collect();
        pairs.sort();
        return format!("{tool}({})", pairs.join("\u{1}"));
    }
    ActionSig::of(tool, args).key(level)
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
    fn two_reads_of_different_files_are_one_action_at_shape_level() {
        let a = key_at(Level::Shape, "Read", &args(&[("file_path", "/x/a.rs")]));
        let b = key_at(Level::Shape, "Read", &args(&[("file_path", "/x/b.rs")]));
        assert_eq!(a, b, "the abstraction's whole purpose");
        assert_eq!(a, "Read(file_path:path)");
        // …and remain two distinct calls at exact level.
        assert_ne!(
            key_at(Level::Exact, "Read", &args(&[("file_path", "/x/a.rs")])),
            key_at(Level::Exact, "Read", &args(&[("file_path", "/x/b.rs")]))
        );
    }

    #[test]
    fn bash_keeps_its_verb_so_the_tool_does_not_collapse_to_one_action() {
        let build = key_at(Level::Shape, "Bash", &args(&[("command", "cargo build")]));
        let test = key_at(
            Level::Shape,
            "Bash",
            &args(&[("command", "cargo test -p x")]),
        );
        let rm = key_at(Level::Shape, "Bash", &args(&[("command", "rm -rf /tmp/x")]));
        assert_eq!(build, test, "same verb, same action");
        assert_ne!(build, rm, "different verb, different action");
        assert_eq!(build, "Bash(command:cmd:cargo)");
    }

    #[test]
    fn the_command_head_strips_paths_and_env_preambles() {
        assert_eq!(command_head("/usr/bin/du -sh ."), "du");
        assert_eq!(command_head("CARGO_INCREMENTAL=0 cargo build"), "cargo");
        assert_eq!(command_head("FOO=1 BAR=2 /bin/ls -la"), "ls");
        assert_eq!(command_head("   "), "?");
    }

    #[test]
    fn an_assignment_whose_value_is_a_path_is_still_an_assignment() {
        // The real corpus shape. Before the fix these returned the last path segment.
        assert_eq!(
            command_head("D=/home/ctown/projects/fold/data; ls $D"),
            "ls"
        );
        assert_eq!(command_head("P=/a/b/meteroid cargo build"), "cargo");
        assert_eq!(
            command_heads("S=/x/y/saga-envelope; find $S -name '*.rs'"),
            vec!["find"]
        );
        // A token that merely CONTAINS `=` but is not an assignment stays a candidate verb.
        assert_eq!(command_head("./run=me --now"), "run=me");
    }

    #[test]
    fn a_wrapper_is_never_the_verb() {
        assert_eq!(command_head("timeout 580 cargo check"), "cargo");
        assert_eq!(command_head("timeout 20 ssh root@host ls"), "ssh");
        assert_eq!(command_head("timeout -k 5 30s rg foo"), "rg");
        assert_eq!(command_head("nohup python3 run.py"), "python3");
        assert_eq!(command_head("env -u HOME cargo test"), "cargo");
        // A wrapper with nothing after it still answers rather than panicking.
        assert_eq!(command_head("timeout"), "?");
    }

    #[test]
    fn a_compound_command_reports_every_verb_it_ran() {
        assert_eq!(
            command_heads("cd /home/x && cargo test -p y"),
            vec!["cd", "cargo"]
        );
        assert_eq!(
            command_heads("grep -rn foo . | head -20"),
            vec!["grep", "head"]
        );
        assert_eq!(
            command_heads("mkdir -p a; cd a && timeout 30 cargo build"),
            vec!["mkdir", "cd", "cargo"]
        );
        assert_eq!(command_heads("ls"), vec!["ls"]);
        assert_eq!(command_heads(""), vec!["?"]);
    }

    #[test]
    fn the_top_corpus_skeleton_is_no_longer_read_as_navigation() {
        // `cd <path> && …` is the single most common command shape in the real corpus. Its first
        // verb is `cd`; what it DID is the second.
        let heads = command_heads("cd /home/ctown/projects/fold && cargo test -p modelfold");
        assert!(heads.contains(&"cargo".to_string()));
    }

    #[test]
    fn argument_order_never_splits_one_action_in_two() {
        let a = key_at(
            Level::Shape,
            "Edit",
            &args(&[("file_path", "/a"), ("old_string", "x")]),
        );
        let b = key_at(
            Level::Shape,
            "Edit",
            &args(&[("old_string", "x"), ("file_path", "/a")]),
        );
        assert_eq!(a, b);
    }

    #[test]
    fn shapes_are_classified_from_the_value_and_the_key() {
        assert_eq!(ArgShape::classify("file_path", "/a/b.rs"), ArgShape::Path);
        assert_eq!(ArgShape::classify("url", "https://x.dev/a"), ArgShape::Url);
        assert_eq!(ArgShape::classify("limit", "200"), ArgShape::Number);
        assert_eq!(ArgShape::classify("all", "true"), ArgShape::Bool);
        assert_eq!(ArgShape::classify("q", ""), ArgShape::Empty);
        assert_eq!(
            ArgShape::classify("q", "find the thing"),
            ArgShape::ShortText
        );
        assert_eq!(
            ArgShape::classify("content", &"x".repeat(SHORT_TEXT_MAX + 1)),
            ArgShape::LongText
        );
    }

    #[test]
    fn a_url_is_not_mistaken_for_a_path_despite_its_slashes() {
        assert_eq!(ArgShape::classify("u", "https://a/b/c"), ArgShape::Url);
        assert!(!looks_like_path("https://a/b/c"));
    }

    #[test]
    fn the_ladder_is_monotone_coarse_to_fine_on_one_call() {
        let a = args(&[("file_path", "/x/a.rs")]);
        let keys: Vec<String> = Level::ladder()
            .iter()
            .map(|l| key_at(*l, "Read", &a))
            .collect();
        assert_eq!(keys[0], "Read");
        assert_eq!(keys[1], "Read(file_path)");
        assert_eq!(keys[2], "Read(file_path:path)");
        assert!(keys[3].contains("/x/a.rs"), "exact keeps the value");
    }

    #[test]
    fn an_action_declares_as_a_callable_function() {
        let sig = ActionSig::of("Read", &args(&[("file_path", "/x/a.rs"), ("limit", "200")]));
        let def = sig.to_tool_def();
        assert_eq!(def.name, "Read(file_path:path,limit:num)");
        assert_eq!(def.args.len(), 2);
        assert!(def
            .args
            .iter()
            .any(|a| a.name == "limit" && a.kind == ArgKind::Number));
        assert!(def
            .args
            .iter()
            .any(|a| a.name == "file_path" && a.kind == ArgKind::Text));
    }
}
