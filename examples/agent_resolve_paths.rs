//! **P2 verification**: does the path resolver actually reconstruct the paths agents read?
//!
//! The elimination budget marks 38.6% of calls (66.8% of context bytes) as subsumable by the code
//! graph and budgeted context selection. Every one of those needs a path to fire on. This measures
//! whether a deterministic resolver can supply it.
//!
//! For each real `Read(file_path)` in the corpus, the resolver has seen only what the agent had
//! seen at that moment — prior commands (which teach `cd` and `VAR=`) and prior tool output. It
//! then reports how the target could have been produced, or that it could not.
//!
//! Provenance is reported **separately per kind**, never pooled into one flattering number:
//! `basename-only` is not a resolution and is excluded from the headline.
//!
//! Held-out by construction: `RESOLVE_SKIP` drops the first N transcripts so the run can be
//! repeated on sessions not used while developing the resolver.
//!
//! ```bash
//! cargo run --release -p modelfold --example agent_resolve_paths
//! RESOLVE_SKIP=700 cargo run --release -p modelfold --example agent_resolve_paths
//! ```

use apeiron::map::hashtrinity::Table;
use modelfold::auto::resolve::Resolver;
use modelfold::auto::transcript::{
    default_roots, read_session, session_files, Event, UNMATCHED_TOOL,
};
use std::time::Instant;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn main() {
    let skip = env_usize("RESOLVE_SKIP", 0);
    let max_files = env_usize("RESOLVE_MAX_FILES", usize::MAX);
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/ctown".into());

    let mut files: Vec<(String, String, u64)> = Vec::new();
    for root in default_roots() {
        files.extend(session_files(&root));
    }
    if files.is_empty() {
        println!("NO CORPUS FOUND under ~/.claude — a boundary, not a result.");
        return;
    }
    files.sort();
    if skip < files.len() {
        files.drain(..skip);
    }
    if files.len() > max_files {
        files.truncate(max_files);
    }

    let mut by_prov: Table<String, i64> = Table::new();
    let mut total: i64 = 0;
    // Unresolved exemplars, so a failure is inspectable rather than a number.
    let mut misses: Vec<String> = Vec::new();

    let t0 = Instant::now();
    for (i, (_p, path, _b)) in files.iter().enumerate() {
        if i % 200 == 0 && i > 0 {
            println!(
                "  … {i}/{} transcripts, {total} reads, {:.0}s",
                files.len(),
                t0.elapsed().as_secs_f64()
            );
        }
        let mut r = Resolver::new(&home, &home);
        read_session(path, u64::MAX, |e| match e {
            Event::User { synthetic, .. } => {
                if !synthetic {
                    r.reset_episode(&home);
                }
            }
            Event::Assistant { .. } => {}
            Event::Tool(t) => {
                if t.name == UNMATCHED_TOOL {
                    return;
                }
                // Score BEFORE observing this call — the resolver must work from what the agent
                // had already seen, not from the call it is being asked to predict.
                if t.name == "Read" {
                    if let Some((_, target)) = t.args.iter().find(|(k, _)| k == "file_path") {
                        if !target.is_empty() {
                            total += 1;
                            let label = match r.provenance_of(target) {
                                Some(p) => p.label().to_string(),
                                None => {
                                    if misses.len() < 10 {
                                        misses.push(target.clone());
                                    }
                                    "UNRESOLVED".to_string()
                                }
                            };
                            by_prov.add(label, 1);
                        }
                    }
                }
                r.observe(&t.name, &t.args, &t.output);
            }
        });
    }
    let elapsed = t0.elapsed();

    println!("═══ P2 — path resolver on real Read calls ═══");
    println!("transcripts        {} (skipped {skip})", files.len());
    println!("Read(file_path)    {total}");
    println!("resolved in        {:.1}s\n", elapsed.as_secs_f64());

    let order = [
        "literal",
        "expanded",
        "cwd-joined",
        "rebased",
        "basename-only",
        "UNRESOLVED",
    ];
    println!("{:<16} {:>10} {:>9}", "provenance", "count", "share");
    let mut full = 0i64;
    for p in order {
        let n = by_prov.count(&p.to_string());
        if p != "basename-only" && p != "UNRESOLVED" {
            full += n;
        }
        println!(
            "{p:<16} {n:>10} {:>8.1}%",
            100.0 * n as f64 / total.max(1) as f64
        );
    }
    let base_only = by_prov.count(&"basename-only".to_string());
    let unres = by_prov.count(&"UNRESOLVED".to_string());

    println!(
        "\nFULLY RECONSTRUCTED   {full}  ({:.1}%)  ← a program emits the exact path",
        100.0 * full as f64 / total.max(1) as f64
    );
    println!(
        "basename only         {base_only}  ({:.1}%)  ← NOT a resolution; needs a search to disambiguate",
        100.0 * base_only as f64 / total.max(1) as f64
    );
    println!(
        "unresolved            {unres}  ({:.1}%)  ← the floor: the LLM (or a fresh search) supplies these",
        100.0 * unres as f64 / total.max(1) as f64
    );

    println!("\nP2 target was ≥80% fully reconstructed. Verdict: {}", {
        let pct = 100.0 * full as f64 / total.max(1) as f64;
        if pct >= 80.0 {
            format!("MET ({pct:.1}%)")
        } else {
            format!("NOT MET ({pct:.1}%) — reported as measured, not adjusted")
        }
    });

    if !misses.is_empty() {
        println!("\nunresolved exemplars (what the resolver could not produce):");
        for m in misses.iter().take(10) {
            println!("  {m}");
        }
    }
}
