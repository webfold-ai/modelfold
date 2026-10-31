//! `auto::transcript` — real agent sessions (Claude Code / OpenCode JSONL transcripts) read as
//! [`Trace`] spans, so the autofold loop runs on **recorded behaviour** instead of hand-authored
//! witnesses.
//!
//! ## Why this module exists (checked, not assumed)
//!
//! `auto::trace` already owns the determinism census; `auto::synth` already owns exact-program
//! synthesis; [`crate::auto::AutoUnit`] already owns the guarded specialist; `auto::ratchet`
//! already owns the recompile loop. The ONE thing missing was the feedstock: nothing in this
//! workspace turned a real session transcript into `(kind, name, input, output)` spans.
//!
//! The nearest existing thing is `bedrock/src/bin/servefold/corpus.rs`, which reads the same
//! files — but it is `pub(crate)` inside a *binary*, and it **linearises to prose**
//! (`"[tool call Bash] command: …"` inside one flat `String`) because its consumer is a
//! tokenizer benchmark. A census needs the structure that rendering destroys: which tool, which
//! exact input, which exact output, did it error. So this is the structured read of the same
//! bytes, not a second copy of the prose one. Two facts were taken from that module rather than
//! rediscovered, and both are load-bearing:
//!
//! - hashtrinity's JSON parser is **byte-oriented** (each UTF-8 byte of a string becomes its own
//!   `char`, Latin-1 style), so strings must be re-decoded — see [`latin1`].
//! - a `tool_result` block carries only a `tool_use_id`; the tool NAME has to be carried forward
//!   from the matching `tool_use`, which arrives in an *earlier* message.
//!
//! ## The two on-disk shapes, both handled
//!
//! | Shape | Path | Line |
//! |---|---|---|
//! | **rich** | `~/.claude/projects/**/*.jsonl` | `{type, sessionId, message:{role, content:[block…]}, cwd, …}` |
//! | **flat** | `~/.claude/transcripts/*.jsonl` | `{type, timestamp, content}` — content is a bare string |
//!
//! Detection is per line (`message` present → rich, else `content` present → flat), never per
//! file, because a directory may hold both and a mis-detect silently drops a whole session.
//!
//! ## What a span becomes
//!
//! | Transcript block | span `kind` | span `name` | `input` | `output` |
//! |---|---|---|---|---|
//! | `tool_use` + its `tool_result` | `tool_call` | the tool name | rendered input object | the result text |
//! | `tool_use` with no result | `tool_call` | the tool name | rendered input object | *(empty, `resolved=false`)* |
//!
//! An **unresolved** tool call is not noise to be dropped — it is the structural trace of a
//! rejected permission prompt, an interrupt, or a crash, which is exactly the friction being
//! mined. It is emitted and counted separately ([`SessionStats::tools_unresolved`]).
//!
//! ## Streaming, not RAM-loading
//!
//! The corpus is ~700 MB across ~1200 files. [`read_session`] is a visitor: one line parsed at a
//! time, each [`Event`] handed to the caller and dropped. Only the pending-`tool_use` table
//! (small, bounded by in-flight calls) is retained. Do not add a "collect it all" convenience —
//! `Trace` holds every span in RAM by design, so use [`census_session`] (which folds into
//! [`crate::auto::trace::CensusFold`], O(distinct signatures) not O(spans)) for whole-corpus work
//! and reserve [`record_session`] for a single session you intend to distil from.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::trace::{CensusFold, Trace};
use hashtrinity::codec::syntax::{Atom, SyntaxTerm};
use hashtrinity::codec::{parse_surface, Surface};
use hashtrinity::Table;
use std::io::BufRead;

/// The span `kind` every tool call is recorded under, so `Trace::witnesses_for(TOOL_CALL, name, …)`
/// and Auto's own taxonomy agree on one string instead of two spellings of it.
pub const TOOL_CALL: &str = "tool_call";

/// The `name` given to a `tool_result` whose opening `tool_use` is not in this file.
///
/// This is common and it is not corruption: a session that was compacted or resumed carries
/// results whose calls live in the previous transcript. Naming them `«unmatched»` rather than
/// `tool` keeps them out of the per-tool histogram, where they would otherwise pool thousands of
/// unrelated calls under one invented tool name and read as the single most repeated behaviour in
/// the corpus. Measured on this workspace's own traces before the rename: the top "signature" in
/// the whole compile list was exactly this artefact.
pub const UNMATCHED_TOOL: &str = "«unmatched»";

/// hashtrinity's JSON parser is byte-oriented: each UTF-8 *byte* of a string arrives as its own
/// `char`. Recovering the bytes and re-decoding gives back the text that was actually said, rather
/// than mojibake that would then be mined as if it were a rare identifier. (The same fix
/// `servefold/corpus.rs` and the tokenizer's `tokenizer.json` read both apply — one finding, not
/// three.)
#[must_use]
pub fn latin1(s: &str) -> String {
    if s.chars().all(|c| (c as u32) < 256) {
        String::from_utf8(s.chars().map(|c| c as u8).collect()).unwrap_or_else(|_| s.to_string())
    } else {
        s.to_string()
    }
}

/// Field lookup on a parsed JSON object. `None` for a non-object or a missing key.
fn jf<'a>(t: &'a SyntaxTerm, k: &str) -> Option<&'a SyntaxTerm> {
    match t {
        SyntaxTerm::Bu(v) => v.iter().find(|(kk, _)| kk == k).map(|(_, x)| x),
        _ => None,
    }
}

/// A JSON string field, byte-repaired.
fn jstr(t: &SyntaxTerm) -> Option<String> {
    match t {
        SyntaxTerm::B(Atom::Str(s)) => Some(latin1(s)),
        _ => None,
    }
}

/// A JSON boolean field. Absent and `false` are the same answer to the caller's question.
fn jbool(t: &SyntaxTerm) -> bool {
    matches!(t, SyntaxTerm::B(Atom::Bool(true)))
}

/// Linearise a parsed JSON value into `key: value` text. Tool inputs are objects and they ARE the
/// signal (`{"command": "cargo test -p modelfold", …}`) — dropping them would delete the identity
/// of the call. Rendered as `key: value` rather than re-quoted JSON so that two calls differing
/// only in JSON key order still hash to the same input signature.
fn render_term(t: &SyntaxTerm, out: &mut String) {
    match t {
        SyntaxTerm::Nb | SyntaxTerm::Unknown => out.push_str("null"),
        SyntaxTerm::B(Atom::Bool(b)) => out.push_str(if *b { "true" } else { "false" }),
        SyntaxTerm::B(Atom::Num(n)) => out.push_str(n),
        SyntaxTerm::B(Atom::Str(s)) => out.push_str(&latin1(s)),
        SyntaxTerm::Bu(v) => {
            for (i, (k, x)) in v.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&latin1(k));
                out.push_str(": ");
                render_term(x, out);
            }
        }
        SyntaxTerm::Fourth(v) => {
            for (i, x) in v.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                render_term(x, out);
            }
        }
    }
}

/// One tool call with the result that came back for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolSpan {
    /// The tool name, carried forward from the `tool_use` block that opened it.
    pub name: String,
    /// The tool input, rendered `key: value` (see [`render_term`]).
    pub input: String,
    /// The input's top-level fields, kept **structured** as `(key, rendered value)`.
    ///
    /// `input` alone cannot be parsed back apart: a value may itself contain `, ` or `: `, so
    /// splitting the rendered string mis-parses exactly the argument-heavy calls that matter
    /// (a `Bash` command, an `Edit` body). Keeping the fields at ingest is what makes
    /// [`crate::auto::action`]'s abstraction — one function with parameters, rather than one
    /// signature per distinct argument value — possible at all.
    pub args: Vec<(String, String)>,
    /// The result text. Empty when `resolved` is false.
    pub output: String,
    /// Did a `tool_result` actually arrive? `false` = rejected permission, interrupt, or crash.
    pub resolved: bool,
    /// The transcript's own `is_error` flag on the result block.
    pub is_error: bool,
}

/// One event from a session, in transcript order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// A user turn. `synthetic` marks turns the *harness* wrote, not the human — see
    /// [`is_synthetic_user_text`]. A labeller that forgets this trains on compaction summaries.
    User { text: String, synthetic: bool },
    /// An assistant turn's visible text (`thinking` blocks are carried separately, not
    /// concatenated, because they are a different distribution).
    Assistant { text: String, thinking: String },
    /// A completed (or abandoned) tool call.
    Tool(ToolSpan),
}

/// What one session actually contained — reported, never silently dropped, so a low span count is
/// visibly a parse problem rather than invisibly a small session.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SessionStats {
    pub lines_read: usize,
    /// Lines hashtrinity's JSON parser rejected.
    pub lines_unparsed: usize,
    /// Lines that parsed but carry no conversation (`file-history-snapshot`, permission-mode, …).
    pub lines_skipped: usize,
    pub user_turns: usize,
    /// Of `user_turns`, how many were harness-authored rather than human.
    pub user_turns_synthetic: usize,
    pub assistant_turns: usize,
    pub tools: usize,
    /// Tool calls that never received a result.
    pub tools_unresolved: usize,
    /// Tool results carrying `is_error: true`.
    pub tools_errored: usize,
    /// `tool_result` blocks whose opening `tool_use` was not in this file — a compacted or resumed
    /// session, not corruption. See [`UNMATCHED_TOOL`].
    pub results_unmatched: usize,
}

impl SessionStats {
    /// Fold two sessions' stats — a commutative monoid, so a corpus walk can shard and merge.
    pub fn fuse(&mut self, o: &SessionStats) {
        self.lines_read += o.lines_read;
        self.lines_unparsed += o.lines_unparsed;
        self.lines_skipped += o.lines_skipped;
        self.user_turns += o.user_turns;
        self.user_turns_synthetic += o.user_turns_synthetic;
        self.assistant_turns += o.assistant_turns;
        self.tools += o.tools;
        self.tools_unresolved += o.tools_unresolved;
        self.tools_errored += o.tools_errored;
        self.results_unmatched += o.results_unmatched;
    }
}

/// Is this "user" text actually the human, or the harness wearing the user's role?
///
/// Claude Code injects several things into the user role: compaction summaries, system reminders,
/// slash-command envelopes, and local-command stdout. Every one of them is *machine* text. The
/// friction corpus at `~/projects/friction_events.ndjson` shows the cost of not making this cut —
/// its first event's "user correction" is a verbatim compaction summary, so the event is noise
/// dressed as a label. This is the structural fix, applied at ingest.
#[must_use]
pub fn is_synthetic_user_text(t: &str) -> bool {
    let s = t.trim_start();
    s.starts_with("This session is being continued from a previous conversation")
        || s.starts_with("Caveat: The messages below were generated by the user while running")
        || s.starts_with("<system-reminder>")
        || s.starts_with("<command-name>")
        || s.starts_with("<local-command-stdout>")
        || s.starts_with("<command-message>")
        || s.starts_with("[Request interrupted")
}

/// Strip `<system-reminder>…</system-reminder>` blocks from a turn that is otherwise real human
/// text. They are appended to genuine user messages, so dropping the whole turn would throw away
/// the human's words along with the injection.
#[must_use]
pub fn strip_system_reminders(t: &str) -> String {
    let mut out = String::with_capacity(t.len());
    let mut rest = t;
    while let Some(i) = rest.find("<system-reminder>") {
        out.push_str(&rest[..i]);
        rest = match rest[i..].find("</system-reminder>") {
            Some(j) => &rest[i + j + "</system-reminder>".len()..],
            // Unterminated: everything after the open tag is injection.
            None => "",
        };
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// Read one transcript, handing every [`Event`] to `visit` in transcript order.
///
/// Streaming: one line is parsed, visited, and dropped before the next is read. `max_bytes`
/// caps how much of a file is consumed (`u64::MAX` for all of it) — the largest session in this
/// corpus is 81 MB, so an unbounded whole-corpus pass wants a cap or a fold, not a `Vec`.
///
/// Unresolved tool calls are flushed after the last line, sorted by `(name, input)` so a re-run
/// visits them in the same order (`Table::iter` is hash order, which is not a promise).
pub fn read_session(path: &str, max_bytes: u64, mut visit: impl FnMut(Event)) -> SessionStats {
    let mut st = SessionStats::default();
    let Ok(f) = std::fs::File::open(path) else {
        return st;
    };
    // tool_use_id -> (tool name, rendered input). The result block carries only the id.
    let mut pending: Table<String, (String, String, Vec<(String, String)>)> = Table::new();
    let mut consumed: u64 = 0;

    for line in std::io::BufReader::new(f).lines() {
        let Ok(line) = line else { break };
        consumed += line.len() as u64 + 1;
        if line.is_empty() {
            continue;
        }
        st.lines_read += 1;
        let Ok(t) = parse_surface(Surface::Json, &line) else {
            st.lines_unparsed += 1;
            continue;
        };
        let ty = jf(&t, "type").and_then(jstr).unwrap_or_default();

        // ── flat shape: {type, timestamp, content} with `content` a bare string ──
        if jf(&t, "message").is_none() {
            let Some(text) = jf(&t, "content").and_then(jstr) else {
                st.lines_skipped += 1;
                continue;
            };
            emit_role_text(&ty, &text, false, &mut st, &mut visit);
            if consumed >= max_bytes {
                break;
            }
            continue;
        }

        // ── rich shape: {type, sessionId, message:{role, content}} ──
        if ty != "user" && ty != "assistant" {
            st.lines_skipped += 1; // mode / permission-mode / file-history-snapshot / …
            continue;
        }
        let is_meta = jf(&t, "isMeta").is_some_and(jbool);
        let msg = jf(&t, "message").expect("checked above");
        let role = jf(msg, "role").and_then(jstr).unwrap_or(ty);

        match jf(msg, "content") {
            Some(SyntaxTerm::B(Atom::Str(s))) => {
                emit_role_text(&role, &latin1(s), is_meta, &mut st, &mut visit);
            }
            Some(SyntaxTerm::Fourth(blocks)) => {
                let mut text = String::new();
                let mut thinking = String::new();
                for b in blocks {
                    match jf(b, "type").and_then(jstr).unwrap_or_default().as_str() {
                        "text" => {
                            text.push_str(&jf(b, "text").and_then(jstr).unwrap_or_default());
                            text.push('\n');
                        }
                        "thinking" => {
                            thinking
                                .push_str(&jf(b, "thinking").and_then(jstr).unwrap_or_default());
                            thinking.push('\n');
                        }
                        "tool_use" => {
                            let name = jf(b, "name")
                                .and_then(jstr)
                                .unwrap_or_else(|| "tool".into());
                            let mut input = String::new();
                            let mut args: Vec<(String, String)> = Vec::new();
                            if let Some(i) = jf(b, "input") {
                                render_term(i, &mut input);
                                if let SyntaxTerm::Bu(v) = i {
                                    for (k, val) in v {
                                        let mut rendered = String::new();
                                        render_term(val, &mut rendered);
                                        args.push((latin1(k), rendered));
                                    }
                                }
                            }
                            if let Some(id) = jf(b, "id").and_then(jstr) {
                                pending.put(id, (name, input, args));
                            }
                        }
                        "tool_result" => {
                            let id = jf(b, "tool_use_id").and_then(jstr).unwrap_or_default();
                            let matched = pending.remove(&id);
                            if matched.is_none() {
                                st.results_unmatched += 1;
                            }
                            let (name, input, args) = matched.unwrap_or_else(|| {
                                (UNMATCHED_TOOL.into(), String::new(), Vec::new())
                            });
                            let mut output = String::new();
                            match jf(b, "content") {
                                Some(SyntaxTerm::B(Atom::Str(s))) => output.push_str(&latin1(s)),
                                Some(c) => render_term(c, &mut output),
                                None => {}
                            }
                            let is_error = jf(b, "is_error").is_some_and(jbool);
                            st.tools += 1;
                            if is_error {
                                st.tools_errored += 1;
                            }
                            visit(Event::Tool(ToolSpan {
                                name,
                                input,
                                args,
                                output,
                                resolved: true,
                                is_error,
                            }));
                        }
                        // Images are not text and are not counted as a turn — they carry no
                        // signature a census can group on.
                        _ => {}
                    }
                }
                let text = text.trim();
                let thinking = thinking.trim();
                if !text.is_empty() || !thinking.is_empty() {
                    emit_turn(&role, text, thinking, is_meta, &mut st, &mut visit);
                }
            }
            _ => {
                st.lines_skipped += 1;
            }
        }
        if consumed >= max_bytes {
            break;
        }
    }

    // Flush tool calls whose result never arrived — the rejected/interrupted ones.
    let mut orphans: Vec<(String, String, Vec<(String, String)>)> =
        pending.iter().map(|(_, v)| v.clone()).collect();
    orphans.sort();
    for (name, input, args) in orphans {
        st.tools += 1;
        st.tools_unresolved += 1;
        visit(Event::Tool(ToolSpan {
            name,
            input,
            args,
            output: String::new(),
            resolved: false,
            is_error: false,
        }));
    }
    st
}

fn emit_role_text(
    role: &str,
    text: &str,
    is_meta: bool,
    st: &mut SessionStats,
    visit: &mut impl FnMut(Event),
) {
    emit_turn(role, text, "", is_meta, st, visit);
}

fn emit_turn(
    role: &str,
    text: &str,
    thinking: &str,
    is_meta: bool,
    st: &mut SessionStats,
    visit: &mut impl FnMut(Event),
) {
    if role == "assistant" {
        st.assistant_turns += 1;
        visit(Event::Assistant {
            text: text.to_string(),
            thinking: thinking.to_string(),
        });
        return;
    }
    let synthetic = is_meta || is_synthetic_user_text(text);
    let cleaned = strip_system_reminders(text);
    if cleaned.is_empty() && !synthetic {
        return; // a turn that was nothing but injection
    }
    st.user_turns += 1;
    if synthetic {
        st.user_turns_synthetic += 1;
    }
    visit(Event::User {
        text: cleaned,
        synthetic,
    });
}

/// Record one session's tool calls into a [`Trace`]. Use for a single session you intend to
/// distil from — a `Trace` keeps every span in RAM, so this does not scale to the corpus. For
/// whole-corpus work use [`census_session`].
pub fn record_session(path: &str, trace: &mut Trace) -> SessionStats {
    read_session(path, u64::MAX, |e| {
        if let Event::Tool(t) = e {
            trace.record(TOOL_CALL, t.name, t.input, t.output);
        }
    })
}

/// Fold one session's tool calls straight into a streaming [`CensusFold`] — O(distinct
/// signatures) memory rather than O(spans), which is what makes a whole-corpus pass possible.
pub fn census_session(path: &str, census: &mut CensusFold) -> SessionStats {
    read_session(path, u64::MAX, |e| {
        if let Event::Tool(t) = e {
            census.record(TOOL_CALL, &t.name, &t.input, &t.output);
        }
    })
}

/// Every `*.jsonl` under `root`, as `(project directory name, path, bytes)`, sorted — so a re-run
/// measures the same corpus in the same order.
#[must_use]
pub fn session_files(root: &str) -> Vec<(String, String, u64)> {
    fn walk(dir: &std::path::Path, proj: &str, out: &mut Vec<(String, String, u64)>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| proj.to_string());
                walk(&p, &name, out);
            } else if p.extension().is_some_and(|x| x == "jsonl") {
                let n = e.metadata().map(|m| m.len()).unwrap_or(0);
                out.push((proj.to_string(), p.to_string_lossy().into_owned(), n));
            }
        }
    }
    let mut out = Vec::new();
    let root_name = std::path::Path::new(root)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    walk(std::path::Path::new(root), &root_name, &mut out);
    out.sort();
    out
}

/// The two directories Claude Code writes transcripts to, in `$HOME`. Returned whether or not
/// they exist — the caller reports an empty walk as a finding, rather than this silently
/// pretending the corpus is small.
#[must_use]
pub fn default_roots() -> Vec<String> {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".into());
    vec![
        format!("{home}/.claude/projects"),
        format!("{home}/.claude/transcripts"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(name: &str, body: &str) -> String {
        let p = std::env::temp_dir().join(name);
        std::fs::write(&p, body).unwrap();
        p.to_string_lossy().into_owned()
    }

    fn collect(path: &str) -> (Vec<Event>, SessionStats) {
        let mut v = Vec::new();
        let st = read_session(path, u64::MAX, |e| v.push(e));
        (v, st)
    }

    #[test]
    fn rich_shape_pairs_tool_use_with_its_result() {
        let body = concat!(
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"ls"}}]}}"#,
            "\n",
            r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"a.rs"}]}}"#,
            "\n"
        );
        let (ev, st) = collect(&write("mf_agent_rich.jsonl", body));
        assert_eq!(st.tools, 1);
        assert_eq!(st.tools_unresolved, 0);
        assert_eq!(
            ev,
            vec![Event::Tool(ToolSpan {
                name: "Bash".into(),
                input: "command: ls".into(),
                args: vec![("command".into(), "ls".into())],
                output: "a.rs".into(),
                resolved: true,
                is_error: false,
            })]
        );
    }

    #[test]
    fn a_tool_call_with_no_result_is_emitted_as_unresolved_not_dropped() {
        let body = concat!(
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Edit","input":{"file_path":"x"}}]}}"#,
            "\n"
        );
        let (ev, st) = collect(&write("mf_agent_orphan.jsonl", body));
        assert_eq!(st.tools, 1);
        assert_eq!(st.tools_unresolved, 1);
        assert!(matches!(&ev[0], Event::Tool(t) if !t.resolved && t.name == "Edit"));
    }

    #[test]
    fn a_result_with_no_matching_call_is_named_unmatched_not_pooled_as_a_real_tool() {
        let body = concat!(
            r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"from-a-previous-transcript","content":"x"}]}}"#,
            "\n"
        );
        let (ev, st) = collect(&write("mf_agent_unmatched.jsonl", body));
        assert_eq!(st.results_unmatched, 1);
        assert!(matches!(&ev[0], Event::Tool(t) if t.name == UNMATCHED_TOOL));
    }

    #[test]
    fn is_error_is_carried_through() {
        let body = concat!(
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"false"}}]}}"#,
            "\n",
            r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"boom","is_error":true}]}}"#,
            "\n"
        );
        let (ev, st) = collect(&write("mf_agent_err.jsonl", body));
        assert_eq!(st.tools_errored, 1);
        assert!(matches!(&ev[0], Event::Tool(t) if t.is_error));
    }

    #[test]
    fn flat_shape_is_detected_per_line() {
        let body = concat!(
            r#"{"type":"user","timestamp":"2026-02-15T04:44:25.186Z","content":"do the thing"}"#,
            "\n",
            r#"{"type":"assistant","timestamp":"2026-02-15T04:44:30.000Z","content":"done"}"#,
            "\n"
        );
        let (ev, st) = collect(&write("mf_agent_flat.jsonl", body));
        assert_eq!(st.user_turns, 1);
        assert_eq!(st.assistant_turns, 1);
        assert_eq!(
            ev[0],
            Event::User {
                text: "do the thing".into(),
                synthetic: false
            }
        );
    }

    #[test]
    fn compaction_summaries_are_marked_synthetic_not_treated_as_human() {
        let body = concat!(
            r#"{"type":"user","message":{"role":"user","content":"This session is being continued from a previous conversation that ran out of context."}}"#,
            "\n"
        );
        let (ev, st) = collect(&write("mf_agent_synth.jsonl", body));
        assert_eq!(st.user_turns_synthetic, 1);
        assert!(matches!(&ev[0], Event::User { synthetic, .. } if *synthetic));
    }

    #[test]
    fn system_reminders_are_stripped_but_the_human_text_survives() {
        assert_eq!(
            strip_system_reminders("real ask\n<system-reminder>injected</system-reminder>\nmore"),
            "real ask\n\nmore"
        );
        // Unterminated open tag: everything after it is injection.
        assert_eq!(strip_system_reminders("keep<system-reminder>drop"), "keep");
    }

    #[test]
    fn a_turn_that_is_only_a_reminder_yields_no_event() {
        let body = concat!(
            r#"{"type":"user","message":{"role":"user","content":[{"type":"text","text":"<system-reminder>x</system-reminder>"}]}}"#,
            "\n"
        );
        let (ev, st) = collect(&write("mf_agent_only_reminder.jsonl", body));
        // `<system-reminder>` at the start also trips the synthetic check, so the turn is kept
        // and LABELLED rather than silently vanishing — the count must not be zero-by-accident.
        assert_eq!(st.user_turns, 1);
        assert_eq!(st.user_turns_synthetic, 1);
        assert!(matches!(&ev[0], Event::User { synthetic, .. } if *synthetic));
    }

    #[test]
    fn unparsable_and_non_conversation_lines_are_counted_not_hidden() {
        let body = concat!(
            "{not json\n",
            r#"{"type":"file-history-snapshot","messageId":"x"}"#,
            "\n"
        );
        let (_, st) = collect(&write("mf_agent_noise.jsonl", body));
        assert_eq!(st.lines_read, 2);
        assert_eq!(st.lines_unparsed, 1);
        assert_eq!(st.lines_skipped, 1);
    }

    #[test]
    fn recorded_spans_reach_the_census() {
        let body = concat!(
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"ls"}}]}}"#,
            "\n",
            r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"a.rs"}]}}"#,
            "\n",
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"t2","name":"Bash","input":{"command":"ls"}}]}}"#,
            "\n",
            r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t2","content":"a.rs"}]}}"#,
            "\n"
        );
        let p = write("mf_agent_census.jsonl", body);
        let mut trace = Trace::new();
        record_session(&p, &mut trace);
        assert_eq!(trace.len(), 2);
        let rep = trace.census();
        assert_eq!(rep.witnessed_signatures, 1);
        assert_eq!(rep.deterministic_signatures, 1);
    }
}
