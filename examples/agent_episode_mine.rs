//! Episode-level mining: the faces of agent work, measured over the real transcript corpus.
//!
//! Where `agent_trace_mine` counts repeated *call signatures*, this counts **episodes** — one
//! human ask and everything the agent did before the human spoke again. That is the unit a
//! reviewer tags, a dataset samples, and a derived corpus is built from.
//!
//! Reports the distribution of every structural face, then applies the structural filter and
//! writes the passing episodes' trajectories to a file in `foldlm_tool` protocol form.
//!
//! **The output is DERIVED, not synthetic**: every call in it was copied verbatim from a
//! recorded transcript, with its `session`/`index` provenance. Nothing is invented. It is also
//! NOT yet "traces we like" — passing the structural filter only means the transcript recorded no
//! error, no interrupt and no self-repeat. The human tag is the next gate, applied in review.
//!
//! ```bash
//! cargo run --release -p modelfold --example agent_episode_mine
//! EP_OUT=/var/tmp/trajectories.txt EP_MAX_FILES=200 \
//!   cargo run --release -p modelfold --example agent_episode_mine
//! ```

use apeiron::map::hashtrinity::Table;
use modelfold::auto::episode::{episodes_of_session, Episode};
use modelfold::auto::transcript::{default_roots, session_files};
use std::io::Write;
use std::time::Instant;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

/// Histogram bucket for a count, so the distribution is legible without a plot.
fn bucket(n: usize) -> &'static str {
    match n {
        0 => "0",
        1 => "1",
        2..=3 => "2-3",
        4..=7 => "4-7",
        8..=15 => "8-15",
        16..=31 => "16-31",
        _ => "32+",
    }
}

fn main() {
    let max_files = env_usize("EP_MAX_FILES", usize::MAX);
    let out_path = std::env::var("EP_OUT").unwrap_or_else(|_| "/var/tmp/trajectories.txt".into());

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

    let t0 = Instant::now();
    let mut all: Vec<Episode> = Vec::new();
    for (_p, path, _b) in &files {
        all.extend(episodes_of_session(path));
    }
    let elapsed = t0.elapsed();

    if all.is_empty() {
        println!("0 episodes — a boundary, not a result.");
        return;
    }

    // ── the faces ─────────────────────────────────────────────────────────────────────────
    let n = all.len();
    let with_work = all.iter().filter(|e| e.n_tools() > 0).count();
    let errored = all.iter().filter(|e| e.n_errors > 0).count();
    let interrupted = all.iter().filter(|e| e.n_unresolved > 0).count();
    let redundant = all.iter().filter(|e| e.n_repeat_calls > 0).count();
    let followed = all.iter().filter(|e| !e.next_ask.trim().is_empty()).count();
    let passing: Vec<&Episode> = all.iter().filter(|e| e.structural().passes()).collect();

    println!("═══ episodes ═══");
    println!("transcripts            {}", files.len());
    println!(
        "episodes               {n}   ({:.1}s to extract)",
        elapsed.as_secs_f64()
    );
    println!(
        "with ≥1 tool call      {with_work}  ({:.1}%)",
        100.0 * with_work as f64 / n as f64
    );
    println!(
        "followed by a human    {followed}  ({:.1}%) — the rest end their session",
        100.0 * followed as f64 / n as f64
    );

    println!("\n═══ failure faces (share of episodes) ═══");
    for (label, count) in [
        ("errored (≥1 is_error)", errored),
        ("interrupted (≥1 unresolved)", interrupted),
        ("SELF-REDUNDANT (repeated its own call)", redundant),
    ] {
        println!(
            "  {label:<40} {count:>6}  {:.1}%",
            100.0 * count as f64 / n as f64
        );
    }

    println!("\n═══ distribution: tool calls per episode ═══");
    let mut hist: Table<String, i64> = Table::new();
    let mut rhist: Table<String, i64> = Table::new();
    for e in &all {
        hist.add(bucket(e.n_tools()).to_string(), 1);
        rhist.add(bucket(e.n_repeat_calls).to_string(), 1);
    }
    let order = ["0", "1", "2-3", "4-7", "8-15", "16-31", "32+"];
    for b in order {
        let c = hist.count(&b.to_string());
        let r = rhist.count(&b.to_string());
        println!("  {b:>6}  calls {c:>6}   repeats {r:>6}");
    }

    println!("\n═══ most-used tools across episodes ═══");
    let mut tool_eps: Table<String, i64> = Table::new();
    for e in &all {
        for t in &e.tools_used {
            tool_eps.add(t.clone(), 1);
        }
    }
    let mut tools: Vec<(String, i64)> = tool_eps.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    tools.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (name, c) in tools.iter().take(12) {
        println!("  {c:>6} episodes  {name}");
    }

    // ── the structural filter ─────────────────────────────────────────────────────────────
    println!("\n═══ structural filter (a candidate list, NOT an endorsement) ═══");
    println!(
        "passing                {}  ({:.1}% of episodes, {:.1}% of those that did work)",
        passing.len(),
        100.0 * passing.len() as f64 / n as f64,
        100.0 * passing.len() as f64 / with_work.max(1) as f64
    );
    let mut why: Table<String, i64> = Table::new();
    for e in &all {
        for r in e.structural().reasons() {
            why.add(r.to_string(), 1);
        }
    }
    let mut reasons: Vec<(String, i64)> = why.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    reasons.sort_by(|a, b| b.1.cmp(&a.1));
    println!("rejected because:");
    for (r, c) in reasons {
        println!("  {c:>6}  {r}");
    }

    // ── the derived corpus ────────────────────────────────────────────────────────────────
    let Ok(mut f) = std::fs::File::create(&out_path) else {
        println!("\ncould not write {out_path} — boundary, not result.");
        return;
    };
    let mut written = 0usize;
    let mut bytes = 0usize;
    for e in &passing {
        let t = e.to_trajectory(false);
        let rec = format!(
            "# provenance: session={} index={}\n{t}\n",
            e.session, e.index
        );
        if f.write_all(rec.as_bytes()).is_ok() {
            written += 1;
            bytes += rec.len();
        }
    }
    println!("\n═══ derived trajectory corpus ═══");
    println!(
        "wrote                  {written} trajectories, {:.2} MB",
        bytes as f64 / 1_048_576.0
    );
    println!("to                     {out_path}");
    println!("format                 foldlm_tool protocol (<ASK>/<CALL> name {{ args }} <END>)");
    println!("                       every call copied verbatim, provenance on each record.");
    println!(
        "\nNEXT GATE: these passed a STRUCTURAL filter only. 'a trace we like' is a human tag,"
    );
    println!("applied in review — publish these as an opsfold dataset and tag them there.");
}
