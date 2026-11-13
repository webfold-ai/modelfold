//! **The coverage sweep**: what fraction of recorded agent work is repeatable — at each level of
//! argument abstraction?
//!
//! This is the number the whole "compile behaviour into functions" plan rests on. The raw census
//! keys on exact argument values and reports a 2.4% repeat rate, which would mean there is nothing
//! to compile. That is a property of the key, not the corpus: `Read {file_path: a}` and
//! `Read {file_path: b}` are one function called twice.
//!
//! So: sweep [`Level`] from coarsest to finest and report, at each, how much of the corpus lands
//! in a signature seen enough times to learn from. `≥2` says "seen again at all"; `≥10` says
//! "there is enough data here to fit something". The gap between those two columns is the honest
//! difference between a repeat and a trainable action.
//!
//! ```bash
//! cargo run --release -p modelfold --example agent_action_coverage
//! ```

use apeiron::map::hashtrinity::Table;
use modelfold::auto::action::{key_at, ActionSig, Level};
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

/// Calls covered by signatures seen at least `min` times, and how many such signatures exist.
fn coverage(counts: &Table<String, i64>, total: i64, min: i64) -> (usize, f64) {
    let mut sigs = 0usize;
    let mut covered = 0i64;
    for (_, n) in counts.iter() {
        if *n >= min {
            sigs += 1;
            covered += *n;
        }
    }
    (sigs, 100.0 * covered as f64 / total.max(1) as f64)
}

fn main() {
    let max_files = env_usize("COV_MAX_FILES", usize::MAX);
    let top_n = env_usize("COV_TOP", 25);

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

    // One table per level, filled in a single streaming pass.
    let mut tables: Vec<Table<String, i64>> = (0..4).map(|_| Table::new()).collect();
    // Distinct exact-argument values seen per Shape signature — how much argument VARIETY an
    // action has, which is what decides whether it is a lookup or a real function.
    let mut variety: Table<String, Vec<u32>> = Table::new();
    let mut total: i64 = 0;
    let mut errored: i64 = 0;

    let t0 = Instant::now();
    for (_p, path, _b) in &files {
        read_session(path, u64::MAX, |e| {
            let Event::Tool(t) = e else { return };
            if t.name == UNMATCHED_TOOL {
                return;
            }
            total += 1;
            if t.is_error {
                errored += 1;
            }
            for (i, level) in Level::ladder().iter().enumerate() {
                tables[i].add(key_at(*level, &t.name, &t.args), 1);
            }
            let shape = ActionSig::of(&t.name, &t.args).key(Level::Shape);
            let d = modelfold::fnv1a32(t.input.as_bytes());
            let known = {
                let seen = variety.neighbors(&shape);
                seen.contains(&d) || seen.len() >= 4096
            };
            if !known {
                variety.push(shape, d);
            }
        });
    }
    let elapsed = t0.elapsed();

    println!("═══ corpus ═══");
    println!("transcripts   {}", files.len());
    println!("tool calls    {total}  ({errored} errored)");
    println!("extracted in  {:.1}s\n", elapsed.as_secs_f64());

    println!("═══ THE COVERAGE SWEEP ═══");
    println!("How much of the corpus is repeatable, per abstraction level.\n");
    println!(
        "{:<22} {:>10} {:>14} {:>14} {:>14}",
        "level", "distinct", "% calls ≥2", "% calls ≥5", "% calls ≥10"
    );
    for (i, level) in Level::ladder().iter().enumerate() {
        let t = &tables[i];
        let (_, c2) = coverage(t, total, 2);
        let (_, c5) = coverage(t, total, 5);
        let (_, c10) = coverage(t, total, 10);
        println!(
            "{:<22} {:>10} {:>13.1}% {:>13.1}% {:>13.1}%",
            level.label(),
            t.len(),
            c2,
            c5,
            c10
        );
    }

    // ── the compile list at Shape level ───────────────────────────────────────────────────
    let shape_tbl = &tables[2];
    let mut rows: Vec<(String, i64, usize)> = shape_tbl
        .iter()
        .map(|(k, n)| {
            let key = k.to_string();
            let var = variety.neighbors(&key).len();
            (key, *n, var)
        })
        .collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    println!("\n═══ top {top_n} ACTIONS (Level::Shape) — each is one callable function ═══");
    println!("{:>8} {:>9}  {}", "calls", "distinct", "action signature");
    for (key, n, var) in rows.iter().take(top_n) {
        println!("{n:>8} {var:>9}  {key}");
    }

    let trainable: i64 = rows.iter().filter(|r| r.1 >= 10).map(|r| r.1).sum();
    println!(
        "\n{} of {} actions have ≥10 recorded calls, covering {:.1}% of all agent work.",
        rows.iter().filter(|r| r.1 >= 10).count(),
        rows.len(),
        100.0 * trainable as f64 / total.max(1) as f64
    );
    println!(
        "Those are the function declarations to hand to `foldlm_tool::ToolSchema`; the \n\
         'distinct' column is how much argument variety each one has to cover."
    );
}
