//! Mine the local Claude Code transcript corpus with `modelfold::auto`.
//!
//! Answers one question with a number instead of an impression: **how much of what the agents did
//! was the same call, made again — and did it come back the same each time?** A signature that
//! repeats with agreeing outputs is work a function could have answered; that set is the compile
//! list for `auto::synth` (exact program) and `auto::AutoUnit` (guarded specialist).
//!
//! REAL DATA — nothing here is synthetic. It reads whatever is on this machine at
//! `~/.claude/{projects,transcripts}` and reports the walk honestly (files that failed to parse
//! are counted, not hidden). If the corpus is absent the run says so rather than printing zeros.
//!
//! ```bash
//! cargo run --release -p modelfold --example agent_trace_mine
//! # knobs (all optional):
//! MINE_MAX_FILES=50 MINE_MAX_BYTES=8000000 MINE_TOP=40 \
//!   cargo run --release -p modelfold --example agent_trace_mine
//! ```

use apeiron::map::hashtrinity::Table;
use modelfold::auto::trace::CensusFold;
use modelfold::auto::transcript::{census_session, default_roots, session_files, SessionStats};
use std::time::Instant;

fn env_usize(k: &str, default: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let max_files = env_usize("MINE_MAX_FILES", usize::MAX);
    let top_n = env_usize("MINE_TOP", 25);
    let min_repeat = env_usize("MINE_MIN_REPEAT", 2) as i64;

    // ── walk ────────────────────────────────────────────────────────────────────────────────
    let mut files: Vec<(String, String, u64)> = Vec::new();
    for root in default_roots() {
        let found = session_files(&root);
        println!("root {root}: {} transcripts", found.len());
        files.extend(found);
    }
    if files.is_empty() {
        println!("\nNO CORPUS FOUND — nothing under ~/.claude/projects or ~/.claude/transcripts.");
        println!("This is a boundary, not a result. Point HOME at the machine holding the traces.");
        return;
    }
    files.sort();
    let all_bytes: u64 = files.iter().map(|f| f.2).sum();
    let all_files = files.len();
    if files.len() > max_files {
        files.truncate(max_files);
    }
    // Report the SELECTED corpus, not the whole one — a cap that still prints the full byte count
    // reads as "we processed all of it" when we did not.
    let total_bytes: u64 = files.iter().map(|f| f.2).sum();
    if files.len() < all_files {
        println!(
            "(MINE_MAX_FILES caps this run to {} of {all_files} transcripts, {:.1} of {:.1} MB)",
            files.len(),
            total_bytes as f64 / 1_048_576.0,
            all_bytes as f64 / 1_048_576.0
        );
    }
    println!(
        "corpus selected: {} transcripts, {:.1} MB\n",
        files.len(),
        total_bytes as f64 / 1_048_576.0
    );

    // ── fold ────────────────────────────────────────────────────────────────────────────────
    let t0 = Instant::now();
    let mut census = CensusFold::new();
    let mut totals = SessionStats::default();
    let mut per_tool: Table<String, i64> = Table::new();
    let mut read_bytes: u64 = 0;
    let mut empty_sessions = 0usize;

    for (i, (_proj, path, bytes)) in files.iter().enumerate() {
        let before = census.len();
        let st = census_session(path, &mut census);
        if st.lines_read == 0 {
            empty_sessions += 1;
        }
        totals.fuse(&st);
        read_bytes += bytes;
        let _ = before;
        if i % 100 == 0 && i > 0 {
            println!(
                "  … {i}/{} files, {} signatures, {:.0} MB/s",
                files.len(),
                census.len(),
                (read_bytes as f64 / 1_048_576.0) / t0.elapsed().as_secs_f64()
            );
        }
    }

    // Per-tool counts come from the compile list rather than a second pass over the corpus.
    let rows = census.repeats(1);
    for ((_, name, _), n, _, _) in &rows {
        per_tool.add(name.clone(), *n);
    }
    let elapsed = t0.elapsed();

    // ── report ──────────────────────────────────────────────────────────────────────────────
    let rep = census.report();
    println!("\n═══ walk ═══");
    println!("lines read           {}", totals.lines_read);
    println!(
        "lines unparsed       {}  ({:.2}%)",
        totals.lines_unparsed,
        100.0 * totals.lines_unparsed as f64 / totals.lines_read.max(1) as f64
    );
    println!("lines non-conversation {}", totals.lines_skipped);
    println!("sessions with 0 lines  {empty_sessions}");
    println!(
        "user turns           {}  ({} synthetic = harness-authored, {:.1}%)",
        totals.user_turns,
        totals.user_turns_synthetic,
        100.0 * totals.user_turns_synthetic as f64 / totals.user_turns.max(1) as f64
    );
    println!("assistant turns      {}", totals.assistant_turns);
    println!(
        "tool calls           {}  ({} unresolved, {} errored = {:.1}%, {} results unmatched)",
        totals.tools,
        totals.tools_unresolved,
        totals.tools_errored,
        100.0 * totals.tools_errored as f64 / totals.tools.max(1) as f64,
        totals.results_unmatched
    );

    println!("\n═══ determinism census (Auto H2) ═══");
    println!("distinct signatures  {}", rep.distinct_signatures);
    println!(
        "witnessed (seen ≥2)  {}  ({:.1}% of distinct)",
        rep.witnessed_signatures,
        100.0 * rep.witnessed_signatures as f64 / rep.distinct_signatures.max(1) as f64
    );
    println!("  deterministic      {}", rep.deterministic_signatures);
    println!("  divergent          {}", rep.divergent_signatures);
    println!(
        "deterministic rate   {:.3}   ← the fraction of REPEATED work that a function could answer",
        rep.deterministic_rate()
    );

    println!("\n═══ speed ═══");
    println!(
        "{:.1} MB in {:.1}s = {:.0} MB/s, {:.0} spans/s",
        read_bytes as f64 / 1_048_576.0,
        elapsed.as_secs_f64(),
        (read_bytes as f64 / 1_048_576.0) / elapsed.as_secs_f64(),
        totals.tools as f64 / elapsed.as_secs_f64()
    );

    println!("\n═══ repeat by tool (total calls across all signatures) ═══");
    let mut tools: Vec<(String, i64)> = per_tool.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    tools.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (name, n) in tools.iter().take(20) {
        println!("  {n:>8}  {name}");
    }

    println!("\n═══ the compile list: top {top_n} repeated signatures (≥{min_repeat}) ═══");
    println!("  seen  distinct  verdict        tool / input exemplar");
    let repeats = census.repeats(min_repeat);
    for ((_, name, _), n, distinct, exemplar) in repeats.iter().take(top_n) {
        let verdict = if *distinct <= 1 {
            "DETERMINISTIC"
        } else {
            "divergent    "
        };
        let ex: String = exemplar.chars().take(88).collect();
        let ex = ex.replace('\n', " ");
        println!("  {n:>4}  {distinct:>8}  {verdict}  {name}: {ex}");
    }
    println!(
        "\n{} signatures repeat ≥{min_repeat}× — DETERMINISTIC ones are candidates for \
         auto::synth (exact program) first, auto::AutoUnit (guarded specialist) for the residue.",
        repeats.len()
    );
}
