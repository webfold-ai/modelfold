//! `auto::episode` — the **episode**: one human ask, the agent's work, and what happened next.
//!
//! `auto::transcript` reads a transcript as a flat event stream and `auto::trace` groups tool calls by
//! signature. Both are single faces. The unit a *review* pipeline curates, a human tags, and a
//! synthetic corpus is derived from is neither of those — it is the episode:
//!
//! ```text
//! human ask ──► assistant turns + tool calls ──► reply ──► the next human turn
//! ```
//!
//! An episode is bounded by **human** user turns (`Event::User { synthetic: false }`). Harness
//! text — compaction summaries, system reminders, command envelopes — does not open one, because
//! an episode boundary is a moment a person decided something.
//!
//! ## Why the episode is the right object
//!
//! Every question worth asking about agent behaviour is a field on it, and they are all measured
//! from what the transcript actually recorded rather than inferred:
//!
//! | Question | Field |
//! |---|---|
//! | did the work fail? | [`Episode::n_errors`] — `is_error` on a tool result |
//! | was the agent blocked or interrupted? | [`Episode::n_unresolved`] — a call with no result |
//! | **did it redo its own work?** | [`Episode::n_repeat_calls`] — identical signature twice in ONE episode |
//! | how much work was it? | [`Episode::n_tools`], [`Episode::n_assistant`] |
//! | which capabilities did it reach for? | [`Episode::tools_used`] |
//! | what did the human say next? | [`Episode::next_ask`] |
//!
//! [`Episode::n_repeat_calls`] is the sharp one. The corpus-wide census answers "was this call
//! made again, ever"; within one episode the same signature twice is the agent re-deriving
//! something it already had, in the same breath — which is the failure this whole module exists
//! to make countable.
//!
//! ## Structural verdict vs. "a trace we like"
//!
//! [`Episode::structural`] returns only what the transcript proves: no errors, nothing rejected,
//! nothing redone, real work done. That is a **filter, not an endorsement**. Whether an episode is
//! one you would want to learn from is a human judgement, and it is deliberately NOT computed
//! here — it is a tag a reviewer applies (see `opsfold`'s dataset tags, where a tag edit is a new
//! revision and therefore an audit trail). Encoding "good" as a threshold in library code would be
//! exactly the fabricated label this crate refuses elsewhere.
//!
//! So the pipeline is: **structural filter narrows → a human tags what they like → the derived
//! corpus is built from the tagged set.** [`Episode::to_trajectory`] is the last step, and it
//! copies recorded calls verbatim; it never invents one.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::trace::signature;
use crate::auto::transcript::{read_session, Event, UNMATCHED_TOOL};
use apeiron::map::hashtrinity::Table;

/// One tool call as it appeared inside an episode, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpisodeCall {
    pub name: String,
    pub input: String,
    pub is_error: bool,
    pub resolved: bool,
}

/// One human ask and everything the agent did before the next human spoke.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Episode {
    /// The transcript this came from (file stem), so a sample is traceable to its source.
    pub session: String,
    /// Position within the session, 0-based.
    pub index: usize,
    /// The human's request that opened the episode.
    pub ask: String,
    /// The last assistant text in the episode — what the human actually read before replying.
    pub reply: String,
    /// The next human turn, empty if the episode ends the session. The correction signal lives
    /// here, but this module does not classify it — see the module doc.
    pub next_ask: String,
    /// Calls in order, as recorded.
    pub calls: Vec<EpisodeCall>,
    pub n_assistant: usize,
    pub n_errors: usize,
    pub n_unresolved: usize,
    /// Identical `(tool, input)` signatures made more than once **inside this episode** — counted
    /// as the number of calls beyond the first for each repeated signature.
    pub n_repeat_calls: usize,
    /// Distinct tool names used, sorted.
    pub tools_used: Vec<String>,
}

impl Episode {
    #[must_use]
    pub fn n_tools(&self) -> usize {
        self.calls.len()
    }

    /// Fraction of this episode's calls that errored. `0.0` for an episode with no calls — which
    /// is why [`Structural::did_work`] exists rather than reading a zero rate as success.
    #[must_use]
    pub fn error_rate(&self) -> f64 {
        if self.calls.is_empty() {
            return 0.0;
        }
        self.n_errors as f64 / self.calls.len() as f64
    }

    /// Fraction of this episode's calls that repeated a signature already made in it — the
    /// self-redundancy face.
    #[must_use]
    pub fn redundancy(&self) -> f64 {
        if self.calls.is_empty() {
            return 0.0;
        }
        self.n_repeat_calls as f64 / self.calls.len() as f64
    }

    /// What the transcript PROVES about this episode. Not an endorsement — see the module doc.
    #[must_use]
    pub fn structural(&self) -> Structural {
        Structural {
            clean: self.n_errors == 0,
            uninterrupted: self.n_unresolved == 0,
            non_redundant: self.n_repeat_calls == 0,
            did_work: !self.calls.is_empty(),
            answered: !self.reply.trim().is_empty(),
        }
    }

    /// Render this episode's calls as a `foldlm_tool` protocol trajectory: the ask, then each
    /// recorded call in `<CALL> name { … } <END>` form.
    ///
    /// Every call is copied from the transcript verbatim — no argument is synthesised, reordered,
    /// or filled in. The result is a **derived** corpus (a re-encoding of real recorded behaviour
    /// into the function-calling wire format), not synthetic data, and it should be described that
    /// way: its provenance is `session`/`index`.
    ///
    /// Errored and unresolved calls are omitted, because a trajectory corpus exists to teach the
    /// call that worked. `include_failed` keeps them when the caller wants the negative examples
    /// instead — an explicit choice, never a silent filter.
    #[must_use]
    pub fn to_trajectory(&self, include_failed: bool) -> String {
        let mut out = String::new();
        out.push_str("<ASK> ");
        out.push_str(self.ask.trim());
        out.push_str(" <END>\n");
        for c in &self.calls {
            if !include_failed && (c.is_error || !c.resolved) {
                continue;
            }
            out.push_str("<CALL> ");
            out.push_str(&c.name);
            out.push_str(" { ");
            out.push_str(c.input.trim());
            out.push_str(" } <END>\n");
        }
        out
    }
}

/// The transcript-proved facts about an episode. All five must hold for
/// [`Structural::passes`] — a filter to narrow what a human reviews, never a claim that the
/// episode was good.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Structural {
    /// No tool result carried `is_error`.
    pub clean: bool,
    /// No tool call went unanswered (no rejected permission, no interrupt).
    pub uninterrupted: bool,
    /// No signature was called twice within the episode.
    pub non_redundant: bool,
    /// At least one tool call — an episode that did nothing cannot demonstrate anything.
    pub did_work: bool,
    /// The assistant actually replied.
    pub answered: bool,
}

impl Structural {
    #[must_use]
    pub fn passes(&self) -> bool {
        self.clean && self.uninterrupted && self.non_redundant && self.did_work && self.answered
    }

    /// Why it did not pass, for a review UI that has to explain a rejection rather than just
    /// hide the sample.
    #[must_use]
    pub fn reasons(&self) -> Vec<&'static str> {
        let mut r = Vec::new();
        if !self.clean {
            r.push("errored");
        }
        if !self.uninterrupted {
            r.push("interrupted");
        }
        if !self.non_redundant {
            r.push("redundant");
        }
        if !self.did_work {
            r.push("no-work");
        }
        if !self.answered {
            r.push("no-reply");
        }
        r
    }
}

/// Split one transcript into episodes.
///
/// Streaming in, batched out: the events are consumed one at a time, but the episodes themselves
/// are returned as a `Vec` because a session is bounded (the largest in this corpus is 81 MB of
/// JSON producing a few hundred episodes). For a whole-corpus fold, call this per file and reduce
/// — do not concatenate the corpus first.
#[must_use]
pub fn episodes_of_session(path: &str) -> Vec<Episode> {
    let session = std::path::Path::new(path)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut out: Vec<Episode> = Vec::new();
    let mut cur: Option<Episode> = None;
    let mut seen: Table<(String, String, u32), i64> = Table::new();

    let close = |cur: &mut Option<Episode>, out: &mut Vec<Episode>, next_ask: &str| {
        if let Some(mut e) = cur.take() {
            e.next_ask = next_ask.to_string();
            let mut names: Vec<String> = e.calls.iter().map(|c| c.name.clone()).collect();
            names.sort();
            names.dedup();
            e.tools_used = names;
            out.push(e);
        }
    };

    read_session(path, u64::MAX, |ev| match ev {
        Event::User { text, synthetic } => {
            if synthetic {
                return; // harness text never opens or closes an episode
            }
            // A human who speaks AGAIN before the agent has done anything is still making the
            // same ask — the mid-turn follow-up, which is extremely common in these transcripts.
            // Treating each such turn as its own episode manufactures empty episodes: measured on
            // this corpus before the fix, 9661 of 13020 "episodes" had no work and 9146 had no
            // reply, purely from consecutive user turns. Append instead of opening.
            if let Some(e) = cur.as_mut() {
                if e.n_assistant == 0 && e.calls.is_empty() {
                    e.ask.push('\n');
                    e.ask.push_str(&text);
                    return;
                }
            }
            close(&mut cur, &mut out, &text);
            seen = Table::new();
            cur = Some(Episode {
                session: session.clone(),
                index: out.len(),
                ask: text,
                ..Default::default()
            });
        }
        Event::Assistant { text, .. } => {
            if let Some(e) = cur.as_mut() {
                e.n_assistant += 1;
                if !text.trim().is_empty() {
                    e.reply = text;
                }
            }
        }
        Event::Tool(t) => {
            if t.name == UNMATCHED_TOOL {
                return; // belongs to a previous transcript; not this episode's work
            }
            let Some(e) = cur.as_mut() else { return };
            let sig = signature("tool_call", &t.name, &t.input);
            if seen.count(&sig) > 0 {
                e.n_repeat_calls += 1;
            }
            seen.add(sig, 1);
            if t.is_error {
                e.n_errors += 1;
            }
            if !t.resolved {
                e.n_unresolved += 1;
            }
            e.calls.push(EpisodeCall {
                name: t.name,
                input: t.input,
                is_error: t.is_error,
                resolved: t.resolved,
            });
        }
    });
    close(&mut cur, &mut out, "");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(name: &str, body: &str) -> String {
        let p = std::env::temp_dir().join(name);
        std::fs::write(&p, body).unwrap();
        p.to_string_lossy().into_owned()
    }

    fn user(text: &str) -> String {
        format!(r#"{{"type":"user","message":{{"role":"user","content":"{text}"}}}}"#)
    }
    fn call(id: &str, name: &str, cmd: &str) -> String {
        format!(
            r#"{{"type":"assistant","message":{{"role":"assistant","content":[{{"type":"tool_use","id":"{id}","name":"{name}","input":{{"command":"{cmd}"}}}}]}}}}"#
        )
    }
    fn result(id: &str, out: &str, err: bool) -> String {
        format!(
            r#"{{"type":"user","message":{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"{id}","content":"{out}","is_error":{err}}}]}}}}"#
        )
    }
    fn say(text: &str) -> String {
        format!(
            r#"{{"type":"assistant","message":{{"role":"assistant","content":[{{"type":"text","text":"{text}"}}]}}}}"#
        )
    }

    #[test]
    fn a_human_turn_opens_an_episode_and_the_next_one_closes_it() {
        let body = [
            user("first ask"),
            call("t1", "Bash", "ls"),
            result("t1", "a.rs", false),
            say("done"),
            user("second ask"),
            call("t2", "Bash", "pwd"),
            result("t2", "/x", false),
            say("ok"),
        ]
        .join("\n");
        let eps = episodes_of_session(&write("mf_ep_basic.jsonl", &body));
        assert_eq!(eps.len(), 2);
        assert_eq!(eps[0].ask, "first ask");
        assert_eq!(eps[0].reply, "done");
        assert_eq!(eps[0].next_ask, "second ask", "the pushback signal is kept");
        assert_eq!(eps[0].n_tools(), 1);
        assert_eq!(eps[1].next_ask, "", "the last episode has no next turn");
    }

    #[test]
    fn consecutive_human_turns_are_one_ask_not_two_empty_episodes() {
        let body = [
            user("do the thing"),
            user("also this"),
            call("t1", "Bash", "ls"),
            result("t1", "a.rs", false),
            say("done"),
        ]
        .join("\n");
        let eps = episodes_of_session(&write("mf_ep_consecutive.jsonl", &body));
        assert_eq!(eps.len(), 1, "the follow-up joins the ask it interrupted");
        assert_eq!(eps[0].ask, "do the thing\nalso this");
        assert!(eps[0].structural().passes());
    }

    #[test]
    fn a_human_turn_after_real_work_still_opens_a_new_episode() {
        let body = [
            user("first"),
            call("t1", "Bash", "ls"),
            result("t1", "a.rs", false),
            say("done"),
            user("second"),
        ]
        .join("\n");
        let eps = episodes_of_session(&write("mf_ep_after_work.jsonl", &body));
        assert_eq!(eps.len(), 2, "work happened, so the boundary is real");
        assert_eq!(eps[0].next_ask, "second");
    }

    #[test]
    fn synthetic_user_text_does_not_open_an_episode() {
        let body = [
            user("real ask"),
            call("t1", "Bash", "ls"),
            result("t1", "a.rs", false),
            r#"{"type":"user","message":{"role":"user","content":"This session is being continued from a previous conversation that ran out of context."}}"#.to_string(),
            call("t2", "Bash", "pwd"),
            result("t2", "/x", false),
            say("done"),
        ]
        .join("\n");
        let eps = episodes_of_session(&write("mf_ep_synth.jsonl", &body));
        assert_eq!(eps.len(), 1, "the compaction summary is not a human turn");
        assert_eq!(eps[0].n_tools(), 2, "work either side of it is one episode");
    }

    #[test]
    fn the_same_call_twice_in_one_episode_is_counted_as_redundant() {
        let body = [
            user("ask"),
            call("t1", "Read", "AGENTS.md"),
            result("t1", "rules", false),
            call("t2", "Read", "AGENTS.md"),
            result("t2", "rules", false),
            say("done"),
        ]
        .join("\n");
        let eps = episodes_of_session(&write("mf_ep_redundant.jsonl", &body));
        assert_eq!(eps[0].n_repeat_calls, 1, "one call beyond the first");
        assert!((eps[0].redundancy() - 0.5).abs() < 1e-9);
        assert!(!eps[0].structural().non_redundant);
        assert!(!eps[0].structural().passes());
        assert_eq!(eps[0].structural().reasons(), vec!["redundant"]);
    }

    #[test]
    fn redundancy_counters_reset_between_episodes() {
        let body = [
            user("ask one"),
            call("t1", "Read", "AGENTS.md"),
            result("t1", "rules", false),
            say("a"),
            user("ask two"),
            call("t2", "Read", "AGENTS.md"),
            result("t2", "rules", false),
            say("b"),
        ]
        .join("\n");
        let eps = episodes_of_session(&write("mf_ep_reset.jsonl", &body));
        assert_eq!(eps.len(), 2);
        assert_eq!(
            eps[1].n_repeat_calls, 0,
            "re-reading a file in a LATER episode is not intra-episode redundancy"
        );
    }

    #[test]
    fn errors_and_interrupts_fail_the_structural_filter_with_named_reasons() {
        let body = [
            user("ask"),
            call("t1", "Bash", "false"),
            result("t1", "boom", true),
            call("t2", "Edit", "x"), // never resolved
            say("tried"),
        ]
        .join("\n");
        let eps = episodes_of_session(&write("mf_ep_bad.jsonl", &body));
        let s = eps[0].structural();
        assert!(!s.passes());
        assert_eq!(s.reasons(), vec!["errored", "interrupted"]);
        assert!((eps[0].error_rate() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn a_clean_episode_passes_the_structural_filter() {
        let body = [
            user("ask"),
            call("t1", "Bash", "ls"),
            result("t1", "a.rs", false),
            say("done"),
        ]
        .join("\n");
        let eps = episodes_of_session(&write("mf_ep_good.jsonl", &body));
        assert!(eps[0].structural().passes());
        assert!(eps[0].structural().reasons().is_empty());
    }

    #[test]
    fn an_episode_with_no_tool_calls_does_not_pass_as_clean_by_default() {
        let body = [user("just chatting"), say("sure")].join("\n");
        let eps = episodes_of_session(&write("mf_ep_nowork.jsonl", &body));
        assert!(!eps[0].structural().passes());
        assert_eq!(eps[0].structural().reasons(), vec!["no-work"]);
    }

    #[test]
    fn the_trajectory_copies_recorded_calls_and_drops_failed_ones_by_default() {
        let body = [
            user("build it"),
            call("t1", "Bash", "cargo build"),
            result("t1", "ok", false),
            call("t2", "Bash", "cargo bench"),
            result("t2", "boom", true),
            say("done"),
        ]
        .join("\n");
        let eps = episodes_of_session(&write("mf_ep_traj.jsonl", &body));
        let t = eps[0].to_trajectory(false);
        assert!(t.starts_with("<ASK> build it <END>"));
        assert!(t.contains("<CALL> Bash { command: cargo build } <END>"));
        assert!(!t.contains("cargo bench"), "failed calls are dropped");
        let with = eps[0].to_trajectory(true);
        assert!(with.contains("cargo bench"), "and kept when asked for");
    }
}
