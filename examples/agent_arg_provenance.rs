//! **The argument-provenance sweep**: can a tool call's arguments be *derived* from what the agent
//! already saw, or must they be invented?
//!
//! This is the number that decides how little LLM the loop actually needs, and it is the honest
//! companion to the action-coverage sweep. Coverage says 95% of calls belong to one of ~323
//! actions — i.e. **which function to call** is a small, learnable choice. It says nothing about
//! **what to pass it**, and the variety column shows arguments are nearly always novel
//! (`Read(file_path:path)`: 3848 calls, 2665 distinct paths).
//!
//! But "novel" is not the same as "invented". A path the agent reads usually came out of a `grep`
//! it just ran, or out of the human's own message. If an argument appears verbatim in prior
//! context, it can be produced by a **program over that context** (`auto::synth`'s job) rather
//! than by a language model. So this measures, per argument:
//!
//! | Provenance | Meaning |
//! |---|---|
//! | `ask` | appears in the human's request that opened the episode |
//! | `prior-output` | appears in a tool result the agent already received |
//! | `prior-input` | appears in an argument the agent already passed (a repeat/refinement) |
//! | `novel` | appears nowhere — genuinely authored on the spot |
//!
//! The `novel` share is the floor on how much real generation the loop needs. Everything else is,
//! in principle, a deterministic extraction.
//!
//! ## What this measurement is NOT
//!
//! Containment is **necessary, not sufficient**. That a path appears in a previous grep result
//! proves a program *could* select it; it does not prove a short program picks the RIGHT one out
//! of the hundreds also in that output. So read `derivable` as an upper bound on what synthesis
//! can reach, never as a claim that synthesis reaches it. The number that would settle it is
//! whether `auto::synth` actually fits a program per action — a separate run, on this output.
//!
//! ```bash
//! cargo run --release -p modelfold --example agent_arg_provenance
//! ```

use apeiron::map::hashtrinity::Table;
use modelfold::auto::action::{ActionSig, ArgShape, Level};
use modelfold::auto::transcript::{
    default_roots, read_session, session_files, Event, UNMATCHED_TOOL,
};
use std::time::Instant;

/// Values shorter than this are skipped: a 3-character argument appearing in a megabyte of prior
/// output is a coincidence, not a provenance, and counting it would inflate `derivable`.
const MIN_LEN: usize = 8;

/// Cap on the rolling context per episode. Prior outputs are the bulk of a transcript; holding all
/// of them for a 400-call episode is a RAM load. The cap makes the measurement CONSERVATIVE — a
/// truncated context can only ever fail to find a match, never invent one.
const CTX_CAP: usize = 4 * 1024 * 1024;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

#[derive(Default)]
struct Ctx {
    ask: String,
    outputs: String,
    inputs: String,
}

impl Ctx {
    fn reset(&mut self, ask: &str) {
        self.ask.clear();
        self.ask.push_str(ask);
        self.outputs.clear();
        self.inputs.clear();
    }
    fn push_output(&mut self, s: &str) {
        if self.outputs.len() < CTX_CAP {
            self.outputs.push_str(s);
            self.outputs.push('\n');
        }
    }
    fn push_input(&mut self, s: &str) {
        if self.inputs.len() < CTX_CAP {
            self.inputs.push_str(s);
            self.inputs.push('\n');
        }
    }
    /// Where this value came from, checked cheapest-first.
    fn provenance(&self, v: &str) -> &'static str {
        if self.ask.contains(v) {
            "ask"
        } else if self.inputs.contains(v) {
            "prior-input"
        } else if self.outputs.contains(v) {
            "prior-output"
        } else {
            "novel"
        }
    }
}

fn main() {
    let max_files = env_usize("PROV_MAX_FILES", usize::MAX);
    let top_n = env_usize("PROV_TOP", 18);

    let mut files: Vec<(String, String, u64)> = Vec::new();
    for root in default_roots() {
        files.extend(session_files(&root));
    }
    if files.is_empty() {
        println!("NO CORPUS FOUND under ~/.claude — a boundary, not a result.");
        return;
    }
    files.sort();
    if files.len() > max_files {
        files.truncate(max_files);
    }

    let mut by_prov: Table<String, i64> = Table::new();
    let mut by_shape: Table<String, i64> = Table::new(); // "<shape>|<prov>"
    let mut by_action: Table<String, i64> = Table::new(); // "<action>|<prov>"
    let mut action_calls: Table<String, i64> = Table::new();
    let mut total_args: i64 = 0;
    let mut skipped_short: i64 = 0;

    let t0 = Instant::now();
    for (_p, path, _b) in &files {
        let mut ctx = Ctx::default();
        read_session(path, u64::MAX, |e| match e {
            Event::User { text, synthetic } => {
                if !synthetic {
                    ctx.reset(&text);
                }
            }
            Event::Assistant { .. } => {}
            Event::Tool(t) => {
                if t.name == UNMATCHED_TOOL {
                    return;
                }
                let sig = ActionSig::of(&t.name, &t.args);
                let action = sig.key(Level::Shape);
                action_calls.add(action.clone(), 1);
                for ((k, v), (_, shape)) in t.args.iter().zip(sig.params.iter()) {
                    // `sig.params` is sorted and `t.args` is not, so pair by key rather than
                    // position — zipping them directly would mislabel shapes.
                    let shape = sig
                        .params
                        .iter()
                        .find(|(pk, _)| pk == k)
                        .map_or(shape, |(_, s)| s);
                    let v = v.trim();
                    if v.chars().count() < MIN_LEN {
                        skipped_short += 1;
                        continue;
                    }
                    total_args += 1;
                    let prov = ctx.provenance(v);
                    by_prov.add(prov.to_string(), 1);
                    by_shape.add(format!("{}|{prov}", shape.label()), 1);
                    by_action.add(format!("{action}|{prov}"), 1);
                }
                for (_, v) in &t.args {
                    ctx.push_input(v);
                }
                ctx.push_output(&t.output);
            }
        });
    }
    let elapsed = t0.elapsed();

    println!("═══ argument provenance ═══");
    println!("transcripts       {}", files.len());
    println!(
        "arguments scored  {total_args}  ({skipped_short} skipped as shorter than {MIN_LEN} chars)"
    );
    println!("in                {:.1}s\n", elapsed.as_secs_f64());

    let order = ["ask", "prior-output", "prior-input", "novel"];
    let mut derivable = 0i64;
    println!("{:<16} {:>10} {:>10}", "provenance", "count", "share");
    for p in order {
        let n = by_prov.count(&p.to_string());
        if p != "novel" {
            derivable += n;
        }
        println!(
            "{p:<16} {n:>10} {:>9.1}%",
            100.0 * n as f64 / total_args.max(1) as f64
        );
    }
    println!(
        "\nDERIVABLE (not novel)  {:.1}%   ← upper bound on what a program over context could supply",
        100.0 * derivable as f64 / total_args.max(1) as f64
    );
    println!(
        "NOVEL                  {:.1}%   ← the floor on real generation",
        100.0 * by_prov.count(&"novel".to_string()) as f64 / total_args.max(1) as f64
    );

    println!("\n═══ by argument shape ═══");
    println!(
        "{:<12} {:>9} {:>11} {:>11}",
        "shape", "args", "derivable", "novel"
    );
    for shape in [
        ArgShape::Path,
        ArgShape::Url,
        ArgShape::Number,
        ArgShape::Bool,
        ArgShape::ShortText,
        ArgShape::LongText,
    ] {
        let l = shape.label();
        let tot: i64 = order
            .iter()
            .map(|p| by_shape.count(&format!("{l}|{p}")))
            .sum();
        if tot == 0 {
            continue;
        }
        let nov = by_shape.count(&format!("{l}|novel"));
        println!(
            "{l:<12} {tot:>9} {:>10.1}% {:>10.1}%",
            100.0 * (tot - nov) as f64 / tot as f64,
            100.0 * nov as f64 / tot as f64
        );
    }
    // Commands are shape-tagged with their verb, so pool them separately.
    let cmd_tot: i64 = by_shape
        .iter()
        .filter(|(k, _)| k.starts_with("cmd:"))
        .map(|(_, n)| *n)
        .sum();
    let cmd_novel: i64 = by_shape
        .iter()
        .filter(|(k, _)| k.starts_with("cmd:") && k.ends_with("|novel"))
        .map(|(_, n)| *n)
        .sum();
    if cmd_tot > 0 {
        println!(
            "{:<12} {cmd_tot:>9} {:>10.1}% {:>10.1}%",
            "command",
            100.0 * (cmd_tot - cmd_novel) as f64 / cmd_tot as f64,
            100.0 * cmd_novel as f64 / cmd_tot as f64
        );
    }

    println!("\n═══ top {top_n} actions by call volume, with their novel-argument share ═══");
    let mut rows: Vec<(String, i64)> = action_calls
        .iter()
        .map(|(k, n)| (k.to_string(), *n))
        .collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    println!("{:>7} {:>9} {:>9}  {}", "calls", "args", "novel", "action");
    for (action, calls) in rows.iter().take(top_n) {
        let tot: i64 = order
            .iter()
            .map(|p| by_action.count(&format!("{action}|{p}")))
            .sum();
        if tot == 0 {
            continue;
        }
        let nov = by_action.count(&format!("{action}|novel"));
        println!(
            "{calls:>7} {tot:>9} {:>8.1}%  {action}",
            100.0 * nov as f64 / tot as f64
        );
    }

    println!(
        "\nCONTAINMENT IS NECESSARY, NOT SUFFICIENT: a value appearing in prior output proves a\n\
         program COULD select it, not that a short program selects the right one. Treat\n\
         'derivable' as the ceiling for `auto::synth`, never as a result it has achieved."
    );
}
