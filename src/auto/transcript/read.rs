//! `auto::transcript::read` — the per-provider session readers (R1) and the
//! content-detecting dispatcher ([`read_any`]).
//!
//! Four on-disk shapes are recognised, each detected **by content, not by path alone** (the
//! module's own warning: a mis-detect silently drops a whole session). Every reader maps its
//! provider's event schema onto the same [`Event`] / [`ProvenanceEvent`] types and carries the
//! provider + stable session id into every event (R2).
//!
//! | Shape | Source | Session-id field |
//! |---|---|---|
//! | Claude rich/flat | `~/.claude/**.jsonl` | `sessionId` |
//! | Codex | `~/.codex/sessions/**.jsonl` | `session_meta.payload.session_id`, else filename stem |
//! | Pi | `~/.pi/agent/sessions/**.jsonl` | `session` header `id`, else filename stem |
//! | opencode | `~/.local/share/opencode/opencode.db` (SQLite) | `part.session_id` / `message.session_id` |
//!
//! ## Observed schemas (documented with date + version, per the task)
//!
//! Observed 2026-10-07 against the real corpora on this machine.
//!
//! **Codex** (`rollout-*.jsonl`): one JSON object per line with top-level `timestamp`,
//! `ordinal`, `type`, `payload`, `metadata`. `type` ∈ `session_meta`, `event_msg`,
//! `response_item`, `token_usage_record`, `turn_context`, `world_state`, `compacted`.
//! Conversation lives in `response_item`: `payload.type` = `message` (roles user/assistant/
//! developer; content blocks `input_text`/`output_text`), `reasoning`, `custom_tool_call`
//! (`name`, `input` JS-string, `call_id`), `custom_tool_call_output` (`call_id`, `output` =
//! list of `input_text`), and the raw `function_call`/`function_call_output` pair. Call↔result
//! pairing is by `call_id` (like Claude's `tool_use_id`). `event_msg`/`token_usage_record`/
//! `turn_context`/`world_state` are harness lines.
//!
//! **Pi** (`<ts>_<uuid>.jsonl` under a directory named for the cwd): one JSON object per line.
//! `type` = `session` (header: `id`, `version`, `cwd`), `message` (`message.role` ∈
//! system/user/assistant/toolResult; assistant content blocks = `thinking`/`text`/`toolCall`
//! with `id`,`name`,`arguments`; toolResult carries `toolCallId`,`toolName`,`isError`,
//! `content` = list of `text`), or harness `model_change`/`thinking_level_change`/`compaction`.
//!
//! **opencode** (SQLite, read-only): tables `session`(`id` = `ses_*`), `message`(`id`,
//! `session_id`, `data` JSON with `role` user/assistant), `part`(`id`, `message_id`,
//! `session_id`, `data` JSON). `part.data.type` ∈ `text`, `reasoning`, `tool`
//! (`callID`,`tool`,`state{status,input,output}`), `step-start`, `step-finish`, `patch`,
//! `file`, `compaction`, `agent`. The `tool` part fuses a call and its result in one row.
//! Provenance for a SQLite event covers the `data` JSON blob of the row that produced it.

use super::{
    emit_role_text, emit_turn, is_synthetic_user_text, jbool, jf, jstr, latin1, render_term,
    strip_system_reminders, AGENT_CLAUDE, AGENT_CODEX, AGENT_PI, Event, Provenance,
    ProvenanceEvent, SessionStats, ToolSpan, UNMATCHED_TOOL,
};
use hashtrinity::codec::syntax::{Atom, SyntaxTerm};
use hashtrinity::codec::{parse_surface, Surface};
use hashtrinity::crypto::sha256;
use hashtrinity::Table;
use std::io::BufRead;

/// `session_id` fallback for Codex/Pi when no in-band id was seen (the uuid is in the filename).
fn id_from_filename(path: &str) -> String {
    let stem = path.rsplit('/').next().unwrap_or(path);
    let stem = stem.strip_suffix(".jsonl").unwrap_or(stem);
    stem.rsplit('-').next().unwrap_or(stem).to_string()
}

/// Provenance for one source line / blob.
fn prov(agent: &'static str, session_id: &str, path: &str, start: u64, end: u64, bytes: &[u8]) -> Provenance {
    Provenance {
        agent,
        session_id: session_id.to_string(),
        source_path: path.to_string(),
        byte_start: start,
        byte_end: end,
        sha256_of_range: sha256(bytes),
    }
}

// ─── Claude ──────────────────────────────────────────────────────────────────
// The Claude reader reuses the exact line semantics of `read_session_p` (rich + flat), refactored
// into a struct so `read_any` can dispatch a mixed line to it alongside the other providers.

struct ClaudeReader {
    source: String,
    session_id: String,
    pending: Table<String, (String, String, Vec<(String, String)>)>,
}

impl ClaudeReader {
    fn new(path: &str) -> Self {
        Self {
            source: path.to_string(),
            session_id: String::new(),
            pending: Table::new(),
        }
    }

    fn line(
        &mut self,
        line: &str,
        start: u64,
        end: u64,
        st: &mut SessionStats,
        visit: &mut impl FnMut(ProvenanceEvent),
    ) {
        let path = self.source.clone();
        let snap = (st.user_turns, st.assistant_turns, st.tools);
        let mut opened = false;
        let Ok(t) = parse_surface(Surface::Json, line) else {
            st.lines_unparsed += 1;
            return;
        };
        let ty = jf(&t, "type").and_then(jstr).unwrap_or_default();
        if self.session_id.is_empty() {
            if let Some(s) = jf(&t, "sessionId").and_then(jstr) {
                self.session_id = s;
            }
        }
        let mk_prov = |sid: &str| prov(AGENT_CLAUDE, sid, &path, start, end, line.as_bytes());
        let sid = self.session_id.clone();

        // ── flat shape: {type, timestamp, content} with `content` a bare string ──
        if jf(&t, "message").is_none() {
            let Some(text) = jf(&t, "content").and_then(jstr) else {
                st.lines_skipped += 1;
                return;
            };
            let p = mk_prov(&sid);
            let mut inner = |event: Event| {
                visit(ProvenanceEvent {
                    provenance: p.clone(),
                    event,
                });
            };
            emit_role_text(&ty, &text, false, st, &mut inner);
            return;
        }

        // ── rich shape: {type, sessionId, message:{role, content}} ──
        if ty != "user" && ty != "assistant" {
            st.lines_skipped += 1; // mode / permission-mode / file-history-snapshot / …
            return;
        }
        let is_meta = jf(&t, "isMeta").is_some_and(jbool);
        let msg = jf(&t, "message").expect("checked above");
        let role = jf(msg, "role").and_then(jstr).unwrap_or(ty);

        match jf(msg, "content") {
            Some(SyntaxTerm::B(Atom::Str(s))) => {
                let p = mk_prov(&sid);
                let mut inner = |event: Event| {
                    visit(ProvenanceEvent {
                        provenance: p.clone(),
                        event,
                    });
                };
                emit_role_text(&role, &latin1(s), is_meta, st, &mut inner);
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
                            let name = jf(b, "name").and_then(jstr).unwrap_or_else(|| "tool".into());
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
                                self.pending.put(id, (name, input, args));
                                opened = true;
                            }
                        }
                        "tool_result" => {
                            let id = jf(b, "tool_use_id").and_then(jstr).unwrap_or_default();
                            let matched = self.pending.remove(&id);
                            if matched.is_none() {
                                st.results_unmatched += 1;
                            }
                            let (name, input, args) = matched
                                .unwrap_or_else(|| (UNMATCHED_TOOL.into(), String::new(), Vec::new()));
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
                            visit(ProvenanceEvent {
                                provenance: mk_prov(&sid),
                                event: Event::Tool(ToolSpan {
                                    name,
                                    input,
                                    args,
                                    output,
                                    resolved: true,
                                    is_error,
                                }),
                            });
                        }
                        _ => {}
                    }
                }
                let text = text.trim();
                let thinking = thinking.trim();
                if !text.is_empty() || !thinking.is_empty() {
                    let p = mk_prov(&sid);
                    let mut inner = |event: Event| {
                        visit(ProvenanceEvent {
                            provenance: p.clone(),
                            event,
                        });
                    };
                    emit_turn(&role, text, thinking, is_meta, st, &mut inner);
                }
            }
            _ => {
                st.lines_skipped += 1;
            }
        }
        // A line that only opened a tool call (stored to pending) and emitted nothing is not
        // dropped: it is counted in `lines_pending` so the per-line partition stays closed.
        let emitted =
            st.user_turns > snap.0 || st.assistant_turns > snap.1 || st.tools > snap.2;
        if !emitted && opened {
            st.lines_pending += 1;
        }
    }

    /// Flush tool calls whose result never arrived (rejected / interrupted / crashed).
    fn flush(&mut self, st: &mut SessionStats, visit: &mut impl FnMut(ProvenanceEvent)) {
        let mut orphans: Vec<(String, String, Vec<(String, String)>)> =
            self.pending.iter().map(|(_, v)| v.clone()).collect();
        orphans.sort();
        let sid = if self.session_id.is_empty() {
            id_from_filename(&self.source)
        } else {
            self.session_id.clone()
        };
        for (name, input, args) in orphans {
            st.tools += 1;
            st.tools_unresolved += 1;
            visit(ProvenanceEvent {
                provenance: Provenance {
                    agent: AGENT_CLAUDE,
                    session_id: sid.clone(),
                    source_path: self.source.clone(),
                    byte_start: 0,
                    byte_end: 0,
                    sha256_of_range: [0u8; 32],
                },
                event: Event::Tool(ToolSpan {
                    name,
                    input,
                    args,
                    output: String::new(),
                    resolved: false,
                    is_error: false,
                }),
            });
        }
    }
}

// ─── Codex ───────────────────────────────────────────────────────────────────

struct CodexReader {
    source: String,
    session_id: String,
    pending: Table<String, (String, String, Vec<(String, String)>)>,
}

impl CodexReader {
    fn new(path: &str) -> Self {
        Self {
            source: path.to_string(),
            session_id: String::new(),
            pending: Table::new(),
        }
    }

    fn line(
        &mut self,
        line: &str,
        start: u64,
        end: u64,
        st: &mut SessionStats,
        visit: &mut impl FnMut(ProvenanceEvent),
    ) {
        let path = self.source.clone();
        let snap = (st.user_turns, st.assistant_turns, st.tools);
        let mut opened = false;
        let Ok(t) = parse_surface(Surface::Json, line) else {
            st.lines_unparsed += 1;
            return;
        };
        let ty = jf(&t, "type").and_then(jstr).unwrap_or_default();
        let payload = jf(&t, "payload");
        let mk_prov =
            |sid: &str| prov(AGENT_CODEX, sid, &path, start, end, line.as_bytes());

        match ty.as_str() {
            // Harness / bookkeeping lines: recognised, counted, no conversation.
            "token_usage_record" | "turn_context" | "world_state" | "compacted" => {
                st.lines_harness += 1;
            }
            "session_meta" => {
                if let Some(s) = payload.and_then(|p| jf(p, "session_id")).and_then(jstr) {
                    self.session_id = s;
                }
                st.lines_harness += 1;
            }
            "event_msg" => {
                // All event_msg variants (task_started/item_completed/token_count/…) are harness.
                st.lines_harness += 1;
            }
            "response_item" => {
                let Some(p) = payload else {
                    st.lines_corrupt += 1;
                    return;
                };
                let pty = jf(p, "type").and_then(jstr).unwrap_or_default();
                let sid = self.session_id.clone();
                match pty.as_str() {
                    "message" => {
                        let role = jf(p, "role").and_then(jstr).unwrap_or_default();
                        let mut text = String::new();
                        if let Some(SyntaxTerm::Fourth(blocks)) = jf(p, "content") {
                            for b in blocks {
                                // input_text (user/developer) & output_text (assistant)
                                if let Some(s) = jf(b, "text").and_then(jstr) {
                                    text.push_str(&s);
                                    text.push('\n');
                                }
                            }
                        }
                        let p2 = mk_prov(&sid);
                        let mut inner = |event: Event| {
                            visit(ProvenanceEvent {
                                provenance: p2.clone(),
                                event,
                            });
                        };
                        emit_role_text(&role, text.trim(), false, st, &mut inner);
                    }
                    "reasoning" => {
                        // encrypted_content is not recoverable text; the model's reasoning is
                        // opaque by design. Counted as a turn so a session full of reasoning
                        // does not look empty, but carries no text.
                        st.lines_skipped += 1;
                    }
                    "custom_tool_call" | "function_call" => {
                        let name = jf(p, "name").and_then(jstr).unwrap_or_else(|| "tool".into());
                        // custom_tool_call carries `input` (a JS source string); function_call
                        // carries `arguments` (a JSON string). Either becomes the input text.
                        let input = jf(p, "input")
                            .and_then(jstr)
                            .or_else(|| jf(p, "arguments").and_then(jstr))
                            .unwrap_or_default();
                        let call_id = jf(p, "call_id").and_then(jstr).unwrap_or_default();
                        if !call_id.is_empty() {
                            self.pending.put(call_id, (name, input, Vec::new()));
                            opened = true;
                        }
                    }
                    "custom_tool_call_output" | "function_call_output" => {
                        let call_id = jf(p, "call_id").and_then(jstr).unwrap_or_default();
                        let matched = self.pending.remove(&call_id);
                        if matched.is_none() {
                            st.results_unmatched += 1;
                        }
                        let (name, input, args) = matched
                            .unwrap_or_else(|| (UNMATCHED_TOOL.into(), String::new(), Vec::new()));
                        // `output` is a list of {type, text} blocks (or a bare string).
                        let mut output = String::new();
                        match jf(p, "output") {
                            Some(SyntaxTerm::B(Atom::Str(s))) => output.push_str(&latin1(s)),
                            Some(SyntaxTerm::Fourth(blocks)) => {
                                for b in blocks {
                                    if let Some(s) = jf(b, "text").and_then(jstr) {
                                        output.push_str(&s);
                                    }
                                }
                            }
                            Some(c) => render_term(c, &mut output),
                            None => {}
                        }
                        let completed = jf(p, "status").and_then(jstr).is_none_or(|s| s == "completed");
                        let is_error = !completed;
                        st.tools += 1;
                        if is_error {
                            st.tools_errored += 1;
                        }
                        visit(ProvenanceEvent {
                            provenance: mk_prov(&sid),
                            event: Event::Tool(ToolSpan {
                                name,
                                input,
                                args,
                                output,
                                resolved: true,
                                is_error,
                            }),
                        });
                    }
                    _ => {
                        st.lines_unknown_kind += 1;
                    }
                }
            }
            _ => {
                st.lines_unknown_kind += 1;
            }
        }
        let emitted =
            st.user_turns > snap.0 || st.assistant_turns > snap.1 || st.tools > snap.2;
        if !emitted && opened {
            st.lines_pending += 1;
        }
    }

    fn flush(&mut self, st: &mut SessionStats, visit: &mut impl FnMut(ProvenanceEvent)) {
        let mut orphans: Vec<(String, String, Vec<(String, String)>)> =
            self.pending.iter().map(|(_, v)| v.clone()).collect();
        orphans.sort();
        let sid = if self.session_id.is_empty() {
            id_from_filename(&self.source)
        } else {
            self.session_id.clone()
        };
        for (name, input, args) in orphans {
            st.tools += 1;
            st.tools_unresolved += 1;
            visit(ProvenanceEvent {
                provenance: Provenance {
                    agent: AGENT_CODEX,
                    session_id: sid.clone(),
                    source_path: self.source.clone(),
                    byte_start: 0,
                    byte_end: 0,
                    sha256_of_range: [0u8; 32],
                },
                event: Event::Tool(ToolSpan {
                    name,
                    input,
                    args,
                    output: String::new(),
                    resolved: false,
                    is_error: false,
                }),
            });
        }
    }
}

// ─── Pi ──────────────────────────────────────────────────────────────────────

struct PiReader {
    source: String,
    session_id: String,
    pending: Table<String, (String, String)>, // toolCallId -> (name, input)
}

impl PiReader {
    fn new(path: &str) -> Self {
        Self {
            source: path.to_string(),
            session_id: String::new(),
            pending: Table::new(),
        }
    }

    fn line(
        &mut self,
        line: &str,
        start: u64,
        end: u64,
        st: &mut SessionStats,
        visit: &mut impl FnMut(ProvenanceEvent),
    ) {
        let path = self.source.clone();
        let snap = (st.user_turns, st.assistant_turns, st.tools);
        let mut opened = false;
        let Ok(t) = parse_surface(Surface::Json, line) else {
            st.lines_unparsed += 1;
            return;
        };
        let ty = jf(&t, "type").and_then(jstr).unwrap_or_default();
        let mk_prov = |sid: &str| prov(AGENT_PI, sid, &path, start, end, line.as_bytes());

        match ty.as_str() {
            "session" => {
                if let Some(s) = jf(&t, "id").and_then(jstr) {
                    self.session_id = s;
                }
                st.lines_harness += 1;
            }
            "model_change" | "thinking_level_change" | "compaction" => {
                st.lines_harness += 1;
            }
            "message" => {
                let Some(msg) = jf(&t, "message") else {
                    st.lines_corrupt += 1;
                    return;
                };
                let role = jf(msg, "role").and_then(jstr).unwrap_or_default();
                let sid = self.session_id.clone();
                match role.as_str() {
                    "user" => {
                        let text = text_blocks(jf(msg, "content"));
                        let synthetic = is_synthetic_user_text(&text);
                        let cleaned = strip_system_reminders(&text);
                        if cleaned.is_empty() && !synthetic {
                            return;
                        }
                        st.user_turns += 1;
                        if synthetic {
                            st.user_turns_synthetic += 1;
                        }
                        visit(ProvenanceEvent {
                            provenance: mk_prov(&sid),
                            event: Event::User {
                                text: cleaned,
                                synthetic,
                            },
                        });
                    }
                    "assistant" => {
                        let mut text = String::new();
                        let mut thinking = String::new();
                        if let Some(SyntaxTerm::Fourth(blocks)) = jf(msg, "content") {
                            for b in blocks {
                                match jf(b, "type").and_then(jstr).unwrap_or_default().as_str() {
                                    "text" => {
                                        text.push_str(&jf(b, "text").and_then(jstr).unwrap_or_default());
                                        text.push('\n');
                                    }
                                    "thinking" => {
                                        thinking.push_str(
                                            &jf(b, "thinking").and_then(jstr).unwrap_or_default(),
                                        );
                                        thinking.push('\n');
                                    }
                                    "toolCall" => {
                                        let name = jf(b, "name")
                                            .and_then(jstr)
                                            .unwrap_or_else(|| "tool".into());
                                        let mut input = String::new();
                                        if let Some(a) = jf(b, "arguments") {
                                            render_term(a, &mut input);
                                        }
                                        if let Some(id) = jf(b, "id").and_then(jstr) {
                                            self.pending.put(id, (name, input));
                                            opened = true;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        let text = text.trim();
                        let thinking = thinking.trim();
                        if !text.is_empty() || !thinking.is_empty() {
                            st.assistant_turns += 1;
                            visit(ProvenanceEvent {
                                provenance: mk_prov(&sid),
                                event: Event::Assistant {
                                    text: text.to_string(),
                                    thinking: thinking.to_string(),
                                },
                            });
                        }
                    }
                    "toolResult" => {
                        let call_id = jf(msg, "toolCallId").and_then(jstr).unwrap_or_default();
                        let matched = self.pending.remove(&call_id);
                        let (name, input) =
                            matched.unwrap_or_else(|| (UNMATCHED_TOOL.into(), String::new()));
                        let output = text_blocks(jf(msg, "content"));
                        let is_error = jf(msg, "isError").is_some_and(jbool);
                        st.tools += 1;
                        if is_error {
                            st.tools_errored += 1;
                        }
                        visit(ProvenanceEvent {
                            provenance: mk_prov(&sid),
                            event: Event::Tool(ToolSpan {
                                name,
                                input,
                                args: Vec::new(),
                                output,
                                resolved: true,
                                is_error,
                            }),
                        });
                    }
                    _ => {
                        // system (preamble/tools envelope) and any future role.
                        st.lines_skipped += 1;
                    }
                }
            }
            _ => {
                st.lines_unknown_kind += 1;
            }
        }
        let emitted =
            st.user_turns > snap.0 || st.assistant_turns > snap.1 || st.tools > snap.2;
        if !emitted && opened {
            st.lines_pending += 1;
        }
    }

    fn flush(&mut self, st: &mut SessionStats, visit: &mut impl FnMut(ProvenanceEvent)) {
        let mut orphans: Vec<(String, String)> = self.pending.iter().map(|(_, v)| v.clone()).collect();
        orphans.sort();
        let sid = if self.session_id.is_empty() {
            id_from_filename(&self.source)
        } else {
            self.session_id.clone()
        };
        for (name, input) in orphans {
            st.tools += 1;
            st.tools_unresolved += 1;
            visit(ProvenanceEvent {
                provenance: Provenance {
                    agent: AGENT_PI,
                    session_id: sid.clone(),
                    source_path: self.source.clone(),
                    byte_start: 0,
                    byte_end: 0,
                    sha256_of_range: [0u8; 32],
                },
                event: Event::Tool(ToolSpan {
                    name,
                    input,
                    args: Vec::new(),
                    output: String::new(),
                    resolved: false,
                    is_error: false,
                }),
            });
        }
    }
}

/// Concatenate the `text` of a `{type:"text",text:…}` block list (Pi user/toolResult content).
fn text_blocks(content: Option<&SyntaxTerm>) -> String {
    let mut out = String::new();
    if let Some(SyntaxTerm::Fourth(blocks)) = content {
        for b in blocks {
            if let Some(s) = jf(b, "text").and_then(jstr) {
                out.push_str(&s);
            }
        }
    } else if let Some(SyntaxTerm::B(Atom::Str(s))) = content {
        out.push_str(&latin1(s));
    }
    out
}

// ─── Read one provider (streaming, never loads a session into RAM — R6) ─────

/// Read a Claude transcript exactly as [`super::read_session_p`] does. Thin wrapper kept so the
/// per-provider entry points are symmetric.
pub fn read_claude(path: &str, max_bytes: u64, visit: impl FnMut(ProvenanceEvent)) -> SessionStats {
    read_jsonl(path, max_bytes, ShapeGuard::Claude, visit)
}

/// Read a Codex rollout (`~/.codex/sessions/**.jsonl`).
pub fn read_codex(path: &str, max_bytes: u64, visit: impl FnMut(ProvenanceEvent)) -> SessionStats {
    read_jsonl(path, max_bytes, ShapeGuard::Codex, visit)
}

/// Read a Pi session (`~/.pi/agent/sessions/**.jsonl`).
pub fn read_pi(path: &str, max_bytes: u64, visit: impl FnMut(ProvenanceEvent)) -> SessionStats {
    read_jsonl(path, max_bytes, ShapeGuard::Pi, visit)
}

enum ShapeGuard {
    Claude,
    Codex,
    Pi,
}

/// Shared streaming JSONL loop: per line, compute the byte range + sha, then hand the line to the
/// provider's reader. `guard` pins the provider for the single-provider entry points; [`read_any`]
/// uses content detection instead.
fn read_jsonl(
    path: &str,
    max_bytes: u64,
    guard: ShapeGuard,
    mut visit: impl FnMut(ProvenanceEvent),
) -> SessionStats {
    let mut st = SessionStats::default();
    let Ok(f) = std::fs::File::open(path) else {
        return st;
    };
    let mut claude = ClaudeReader::new(path);
    let mut codex = CodexReader::new(path);
    let mut pi = PiReader::new(path);
    let mut consumed: u64 = 0;

    for line in std::io::BufReader::new(f).lines() {
        let Ok(line) = line else { break };
        consumed += line.len() as u64 + 1;
        if line.is_empty() {
            continue;
        }
        st.lines_read += 1;
        let start = consumed - (line.len() as u64 + 1);
        let end = start + line.len() as u64;

        let snap = (st.user_turns, st.assistant_turns, st.tools);
        match guard {
            ShapeGuard::Claude => claude.line(&line, start, end, &mut st, &mut visit),
            ShapeGuard::Codex => codex.line(&line, start, end, &mut st, &mut visit),
            ShapeGuard::Pi => pi.line(&line, start, end, &mut st, &mut visit),
        }
        if st.user_turns > snap.0 || st.assistant_turns > snap.1 || st.tools > snap.2 {
            st.lines_emitted += 1; // this line produced >= 1 event
        }
        if consumed >= max_bytes {
            break;
        }
    }

    match guard {
        ShapeGuard::Claude => claude.flush(&mut st, &mut visit),
        ShapeGuard::Codex => codex.flush(&mut st, &mut visit),
        ShapeGuard::Pi => pi.flush(&mut st, &mut visit),
    }
    st
}

/// Read any JSONL transcript, **detecting the shape of each line by content** (never by path
/// alone), so one directory holding mixed providers parses every line with the right reader.
///
/// This is the import entry point (R1 + C2): a Codex line is routed to the Codex reader, a Pi
/// line to the Pi reader, and everything else to the Claude reader — all into one stats whose
/// [`SessionStats::reconcile`] must still balance.
pub fn read_any(path: &str, max_bytes: u64, mut visit: impl FnMut(ProvenanceEvent)) -> SessionStats {
    let mut st = SessionStats::default();
    let Ok(f) = std::fs::File::open(path) else {
        return st;
    };
    let mut claude = ClaudeReader::new(path);
    let mut codex = CodexReader::new(path);
    let mut pi = PiReader::new(path);
    let mut consumed: u64 = 0;

    for line in std::io::BufReader::new(f).lines() {
        let Ok(line) = line else { break };
        consumed += line.len() as u64 + 1;
        if line.is_empty() {
            continue;
        }
        st.lines_read += 1;
        let start = consumed - (line.len() as u64 + 1);
        let end = start + line.len() as u64;

        let snap = (st.user_turns, st.assistant_turns, st.tools);
        match super::Shape::auto_detect(&line) {
            super::Shape::Codex => codex.line(&line, start, end, &mut st, &mut visit),
            super::Shape::Pi => pi.line(&line, start, end, &mut st, &mut visit),
            // ClaudeRich / ClaudeFlat / OpencodeDb-from-a-line all land on the Claude reader.
            _ => claude.line(&line, start, end, &mut st, &mut visit),
        }
        if st.user_turns > snap.0 || st.assistant_turns > snap.1 || st.tools > snap.2 {
            st.lines_emitted += 1;
        }
        if consumed >= max_bytes {
            break;
        }
    }

    claude.flush(&mut st, &mut visit);
    codex.flush(&mut st, &mut visit);
    pi.flush(&mut st, &mut visit);
    st
}

// ─── opencode.db (SQLite, read-only) — R1 ────────────────────────────────────
// Gated on `session-readers` because it pulls in `rusqlite`. The DB belongs to a RUNNING
// opencode server: it is opened read-only (SQL `mode=ro`) and never written, never deleted.

/// A SQLite event carries byte offsets measured within the row's `data` JSON blob (the blob is
/// the citable range for a database source; see [`Provenance`]). `read_opencode_db` sets
/// `source_path` to the `sqlite:` URL of the DB.
#[cfg(feature = "session-readers")]
pub mod opencode {
    use super::*;

    /// Open the opencode DB strictly read-only. `immutable=0` still honours the WAL so we see a
    /// consistent snapshot, but the `mode=ro` URI forbids any write.
    fn open_ro(path: &str) -> Result<rusqlite::Connection, rusqlite::Error> {
        let url = format!("file:{}?mode=ro", path.trim_start_matches("sqlite:"));
        rusqlite::Connection::open_with_flags(
            &url,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_URI,
        )
    }

    /// Read one session's conversation from the opencode DB as a stream of [`ProvenanceEvent`]s.
    ///
    /// Conversation = the session's `message` rows (role user/assistant) in `(time_created, id)`
    /// order, with each message's `part` rows in `(time_created, id)` order. A `tool` part fuses
    /// call + result in one row and becomes one [`Event::Tool`]. `max_rows` bounds the pass so an
    /// 8.9 GB DB is never loaded into RAM (R6); `0` means unbounded.
    pub fn read_session(
        db_path: &str,
        session_id: &str,
        max_rows: u64,
        mut visit: impl FnMut(ProvenanceEvent),
    ) -> SessionStats {
        let mut st = SessionStats::default();
        let Ok(conn) = open_ro(db_path) else {
            return st;
        };
        let url = format!("sqlite:{db_path}");

        // message ids in conversation order
        let mut msg_ids: Vec<String> = Vec::new();
        {
            let mut stmt = match conn.prepare(
                "SELECT id FROM message WHERE session_id = ?1 ORDER BY time_created, id",
            ) {
                Ok(s) => s,
                Err(_) => return st,
            };
            let rows = stmt.query_map(rusqlite::params![session_id], |r| r.get::<_, String>(0));
            let Ok(rows) = rows else { return st };
            for r in rows.flatten() {
                msg_ids.push(r);
                if max_rows > 0 && msg_ids.len() as u64 >= max_rows {
                    break;
                }
            }
        }
        if msg_ids.is_empty() {
            return st;
        }

        // parts per message, in order
        let mut part_stmt = match conn.prepare(
            "SELECT data FROM part WHERE message_id = ?1 ORDER BY time_created, id",
        ) {
            Ok(s) => s,
            Err(_) => return st,
        };

        let mut pending: Table<String, (String, String)> = Table::new();
        for mid in &msg_ids {
            let Ok(part_rows) = part_stmt.query_map(rusqlite::params![mid], |r| r.get::<_, String>(0))
            else {
                continue;
            };
            // materialise this message's parts only (bounded per message, never the whole DB)
            let blobs: Vec<String> = part_rows.flatten().collect();
            // One input unit = one `part` row (the JSONL analogue of a line), so the per-line
            // reconciliation partition in `SessionStats::reconcile` applies unchanged.
            for blob in &blobs {
                st.lines_read += 1;
                let snap = (st.user_turns, st.assistant_turns, st.tools);
                let bytes = blob.as_bytes();
                let mk = || Provenance {
                    agent: crate::auto::transcript::AGENT_OPENCODE,
                    session_id: session_id.to_string(),
                    source_path: url.clone(),
                    byte_start: 0,
                    byte_end: bytes.len() as u64,
                    sha256_of_range: sha256(bytes),
                };
                let Ok(t) = parse_surface(Surface::Json, blob) else {
                    st.lines_unparsed += 1;
                    continue;
                };
                let pty = jf(&t, "type").and_then(jstr).unwrap_or_default();
                match pty.as_str() {
                    "text" => {
                        let text = jf(&t, "text").and_then(jstr).unwrap_or_default();
                        if text.starts_with("[SYSTEM REMINDER") {
                            st.lines_harness += 1;
                            continue;
                        }
                        let synthetic = is_synthetic_user_text(&text);
                        let cleaned = strip_system_reminders(&text);
                        if cleaned.is_empty() && !synthetic {
                            st.lines_skipped += 1; // nothing but injection
                            continue;
                        }
                        st.user_turns += 1;
                        if synthetic {
                            st.user_turns_synthetic += 1;
                        }
                        visit(ProvenanceEvent {
                            provenance: mk(),
                            event: Event::User {
                                text: cleaned,
                                synthetic,
                            },
                        });
                    }
                    "reasoning" => {
                        let text = jf(&t, "text").and_then(jstr).unwrap_or_default();
                        if !text.trim().is_empty() {
                            st.assistant_turns += 1;
                            visit(ProvenanceEvent {
                                provenance: mk(),
                                event: Event::Assistant {
                                    text: String::new(),
                                    thinking: text,
                                },
                            });
                        } else {
                            st.lines_skipped += 1;
                        }
                    }
                    "tool" => {
                        let name = jf(&t, "tool").and_then(jstr).unwrap_or_else(|| "tool".into());
                        let call_id =
                            jf(&t, "callID").and_then(jstr).unwrap_or_default();
                        let state = jf(&t, "state");
                        let (status, input, output) = match state {
                            Some(s) => (
                                jf(s, "status").and_then(jstr).unwrap_or_default(),
                                jf(s, "input"),
                                jf(s, "output").and_then(jstr).unwrap_or_default(),
                            ),
                            None => (String::new(), None, String::new()),
                        };
                        let mut input_txt = String::new();
                        if let Some(i) = input {
                            render_term(i, &mut input_txt);
                        }
                        let resolved = status == "completed" || status.is_empty();
                        let is_error = status == "error";
                        st.tools += 1;
                        if is_error {
                            st.tools_errored += 1;
                        }
                        visit(ProvenanceEvent {
                            provenance: mk(),
                            event: Event::Tool(ToolSpan {
                                name,
                                input: input_txt,
                                args: Vec::new(),
                                output,
                                resolved,
                                is_error,
                            }),
                        });
                        let _ = call_id; // fused call+result: nothing stays pending
                    }
                    "step-start" | "step-finish" | "patch" | "file" | "compaction" | "agent" => {
                        st.lines_harness += 1;
                    }
                    _ => {
                        st.lines_unknown_kind += 1;
                    }
                }
                if st.user_turns > snap.0 || st.assistant_turns > snap.1 || st.tools > snap.2 {
                    st.lines_emitted += 1;
                }
            }
        }
        let _ = &mut pending; // reserved for a future split-call shape; opencode fuses call+result
        st
    }

    /// Enumerate session ids present in the DB (newest first). A `limit` of `0` means all.
    pub fn session_ids(db_path: &str, limit: u64) -> Vec<String> {
        let Ok(conn) = open_ro(db_path) else {
            return Vec::new();
        };
        let sql = "SELECT id FROM session ORDER BY time_updated DESC";
        let mut stmt = match conn.prepare(sql) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        let rows = stmt.query_map([], |r| r.get::<_, String>(0));
        let Ok(rows) = rows else { return Vec::new() };
        let mut out = Vec::new();
        for r in rows.flatten() {
            out.push(r);
            if limit > 0 && out.len() as u64 >= limit {
                break;
            }
        }
        out
    }
}
