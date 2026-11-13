//! **The full geometry sweep** — the three readings that decide how much of an LLM's job in a
//! coding agent is actually removable.
//!
//! Prior sweeps measured one face each and each was a shadow:
//!
//! - `agent_action_coverage` — WHICH function to call. 95% covered by 323 actions. Real, but says
//!   nothing about arguments or order.
//! - `agent_arg_provenance` — whole-value containment. Reported shell commands 97.5% "novel",
//!   which is an artefact of comparing whole strings: `cd <path> && cargo test -p <name>` is a
//!   template, not an invention.
//!
//! This adds the two missing dimensions and re-reads the third honestly:
//!
//! 1. **Template geometry** (`auto::template`) — the skeleton *inside* an argument, swept over
//!    depth `k`. How much of the argument space is a recurring shape with slots?
//! 2. **Token provenance** — what share of an argument's TOKENS the agent had already seen, not
//!    whether the assembled string was seen.
//! 3. **Flow geometry** (`auto::flow`) — conditional entropy of the next action. This bounds every
//!    possible next-action predictor before one is written.
//!
//! Together they decompose one LLM call into three separable jobs — pick the action, fill the
//! slots, decide when to stop — and put a number on each.
//!
//! ```bash
//! cargo run --release -p modelfold --example agent_geometry
//! ```

use apeiron::map::hashtrinity::Table;
use modelfold::auto::action::{ActionSig, ArgShape, Level};
use modelfold::auto::flow::{perplexity, FlowFold};
use modelfold::auto::template::{skeleton, token_provenance, TemplateFold};
use modelfold::auto::transcript::{
    default_roots, read_session, session_files, Event, UNMATCHED_TOOL,
};
use std::time::Instant;

const DEPTHS: [usize; 6] = [1, 2, 3, 4, 6, 8];
const MIN_TOKEN_LEN: usize = 4;
const CTX_CAP: usize = 4 * 1024 * 1024;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn main() {
    let max_files = env_usize("GEO_MAX_FILES", usize::MAX);
    let top_n = env_usize("GEO_TOP", 14);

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

    let mut cmd_tpl = TemplateFold::new(&DEPTHS);
    let mut flow = FlowFold::new();
    // Token provenance pooled per shape label.
    let mut tok_found: Table<String, i64> = Table::new();
    let mut tok_scored: Table<String, i64> = Table::new();
    // Per-(action,param) value repetition — the "reading the same file again" face.
    let mut arg_values: Table<String, i64> = Table::new();
    let mut path_values: Table<String, i64> = Table::new();
    let mut total_calls: i64 = 0;

    let t0 = Instant::now();
    for (_p, path, _b) in &files {
        let mut ctx = String::new();
        let mut episode: Vec<String> = Vec::new();
        read_session(path, u64::MAX, |e| match e {
            Event::User { synthetic, text } => {
                if synthetic {
                    return;
                }
                flow.record_episode(&episode);
                episode.clear();
                ctx.clear();
                ctx.push_str(&text);
            }
            Event::Assistant { .. } => {}
            Event::Tool(t) => {
                if t.name == UNMATCHED_TOOL {
                    return;
                }
                total_calls += 1;
                let sig = ActionSig::of(&t.name, &t.args);
                let action = sig.key(Level::Shape);
                episode.push(action.clone());

                for (k, v) in &t.args {
                    let shape = ArgShape::classify(k, v);
                    let label = match &shape {
                        ArgShape::Command(_) => "command".to_string(),
                        s => s.label(),
                    };
                    let (f, s) = token_provenance(v, &ctx, MIN_TOKEN_LEN);
                    tok_found.add(label.clone(), f as i64);
                    tok_scored.add(label, s as i64);

                    if matches!(shape, ArgShape::Command(_)) {
                        cmd_tpl.record(v);
                    }
                    if matches!(shape, ArgShape::Path) {
                        path_values.add(v.clone(), 1);
                    }
                    arg_values.add(format!("{action}\u{1}{k}\u{1}{v}"), 1);
                }
                for (_, v) in &t.args {
                    if ctx.len() < CTX_CAP {
                        ctx.push_str(v);
                        ctx.push('\n');
                    }
                }
                if ctx.len() < CTX_CAP {
                    ctx.push_str(&t.output);
                    ctx.push('\n');
                }
            }
        });
        flow.record_episode(&episode);
    }
    let elapsed = t0.elapsed();

    println!("═══ corpus ═══");
    println!("transcripts   {}", files.len());
    println!("tool calls    {total_calls}");
    println!("episodes      {}", flow.episodes());
    println!("swept in      {:.1}s\n", elapsed.as_secs_f64());

    // ── 1. flow ───────────────────────────────────────────────────────────────────────────
    println!("═══ 1. FLOW — how predictable is the NEXT action? ═══");
    let h0 = flow.entropy();
    let h1 = flow.conditional_entropy_1();
    let h2 = flow.conditional_entropy_2();
    println!("distinct actions        {}", flow.distinct_actions());
    println!("transitions             {}", flow.transitions());
    println!(
        "H(next)        {h0:>6.3} bits   perplexity {:>8.1}   ← baseline, no context",
        perplexity(h0)
    );
    println!(
        "H(next|prev)   {h1:>6.3} bits   perplexity {:>8.1}   ← {:.0}% of the uncertainty removed",
        perplexity(h1),
        100.0 * (h0 - h1) / h0.max(1e-9)
    );
    println!(
        "H(next|prev2)  {h2:>6.3} bits   perplexity {:>8.1}   ← {:.0}% removed",
        perplexity(h2),
        100.0 * (h0 - h2) / h0.max(1e-9)
    );

    println!("\ntop {top_n} transitions (prev → next):");
    for (a, b, n) in flow.top_transitions(top_n) {
        println!("  {n:>5}  {a}  →  {b}");
    }
    println!("\nwhat the agent reaches for FIRST when a human speaks:");
    for (a, n) in flow.top_openers(8) {
        println!("  {n:>5}  {a}");
    }

    // ── 2. templates ──────────────────────────────────────────────────────────────────────
    println!("\n═══ 2. TEMPLATES — the geometry INSIDE a shell command ═══");
    println!("{} command arguments\n", cmd_tpl.total());
    println!(
        "{:>3} {:>10} {:>13} {:>13}",
        "k", "distinct", "%vals ≥2", "%vals ≥10"
    );
    for d in DEPTHS {
        let (distinct, c2) = cmd_tpl.coverage(d, 2);
        let (_, c10) = cmd_tpl.coverage(d, 10);
        println!("{d:>3} {distinct:>10} {c2:>12.1}% {c10:>12.1}%");
    }
    println!("\ntop {top_n} command skeletons at k=3:");
    for (s, n) in cmd_tpl.top(3, top_n) {
        println!("  {n:>5}  {s}");
    }

    // ── 3. token provenance ───────────────────────────────────────────────────────────────
    println!("\n═══ 3. TOKEN PROVENANCE — how much of an argument was already on screen? ═══");
    println!("(whole-value containment said commands were 97.5% novel; this asks per token)");
    println!("{:<12} {:>12} {:>12}", "shape", "tokens", "already seen");
    let mut labels: Vec<String> = tok_scored.iter().map(|(k, _)| k.to_string()).collect();
    labels.sort();
    let mut all_f = 0i64;
    let mut all_s = 0i64;
    for l in labels {
        let s = tok_scored.count(&l);
        let f = tok_found.count(&l);
        all_f += f;
        all_s += s;
        if s == 0 {
            continue;
        }
        println!("{l:<12} {s:>12} {:>11.1}%", 100.0 * f as f64 / s as f64);
    }
    println!(
        "{:<12} {all_s:>12} {:>11.1}%   ← pooled",
        "ALL",
        100.0 * all_f as f64 / all_s.max(1) as f64
    );

    // ── 4. the re-read face ───────────────────────────────────────────────────────────────
    println!("\n═══ 4. RE-READS — the same exact argument, seen again ═══");
    let mut repeated = 0i64;
    let mut total_pv = 0i64;
    for (_, n) in path_values.iter() {
        total_pv += *n;
        if *n >= 2 {
            repeated += *n;
        }
    }
    println!(
        "path arguments        {total_pv} over {} distinct paths",
        path_values.len()
    );
    println!(
        "in a path read ≥2x    {repeated}  ({:.1}% of all path arguments)",
        100.0 * repeated as f64 / total_pv.max(1) as f64
    );
    let mut hot: Vec<(String, i64)> = path_values
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
    hot.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    println!("\nhottest paths:");
    for (p, n) in hot.iter().take(10) {
        println!("  {n:>5}  {p}");
    }

    let mut arg_rep = 0i64;
    let mut arg_tot = 0i64;
    for (_, n) in arg_values.iter() {
        arg_tot += *n;
        if *n >= 2 {
            arg_rep += *n;
        }
    }
    println!(
        "\nexact (action,param,value) triples repeated ≥2x: {:.1}% of {arg_tot} arguments",
        100.0 * arg_rep as f64 / arg_tot.max(1) as f64
    );
    let _ = skeleton("", 1); // keep the import honest if the command branch never fires
}
