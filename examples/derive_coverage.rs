//! **How much of the corpus can be answered without a model at all?**
//!
//! `auto::derive` started from six probe tasks. This asks the bigger question against all 51k real
//! calls: for each behavioural class, is the answer a *function of facts already in hand*, and does
//! a solver exist for it yet?
//!
//! The output is a work list ordered by call volume — what covering more actually means, with the
//! number attached rather than an intention.
//!
//! ## The three verdicts
//!
//! - **`SOLVED`** — a solver exists today. Most live in `auto::derive`/`auto::resolve` and answer
//!   from state the session already holds. Two live in `syndesi::auto_index` and answer from the
//!   codegraph index, which carries a precondition the in-memory solvers do not: the index must
//!   have been built over the tree, and `fresh` asserted. They refuse rather than guess when it
//!   has not — see that module's admissibility rule.
//! - **`DERIVABLE`** — the answer follows from state we already track, but nothing computes it yet.
//!   This is the work list.
//! - **`MODEL`** — genuinely needs generation. Reported so the ceiling is visible: a stack that
//!   claims to remove more than this is claiming to remove authorship.
//!
//! A class is only `DERIVABLE` if the inputs are things the session *already observed*. "Could be
//! derived given an index we do not have" is not derivable, it is a different project, and calling
//! it derivable would inflate the ceiling.
//!
//! ```bash
//! cargo run --release -p modelfold --example derive_coverage
//! ```

use apeiron::map::hashtrinity::Table;
use modelfold::auto::action::command_heads;
use modelfold::auto::transcript::{
    default_roots, read_session, session_files, Event, UNMATCHED_TOOL,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Solved,
    Derivable,
    Model,
}

impl Verdict {
    fn tag(self) -> &'static str {
        match self {
            Verdict::Solved => "SOLVED   ",
            Verdict::Derivable => "DERIVABLE",
            Verdict::Model => "MODEL    ",
        }
    }
}

struct Class {
    name: &'static str,
    verdict: Verdict,
    /// What computes it, or what would have to.
    by: &'static str,
}

const CLASSES: &[Class] = &[
    Class { name: "path argument (Read/Edit/Write)", verdict: Verdict::Solved, by: "derive::path_join + auto::resolve — 74.3% of read paths reconstruct" },
    Class { name: "re-read decision",               verdict: Verdict::Solved, by: "derive::needs_reread — a boolean over observed writes" },
    Class { name: "tool discovery (repeat query)",  verdict: Verdict::Solved, by: "auto::route registry — measured 24/24 byte-exact" },
    Class { name: "cwd after cd",                   verdict: Verdict::Solved, by: "derive::cwd_after — a join, refuses `cd -` which depends on history it does not hold" },
    Class { name: "file slice (head/tail/sed -n)",  verdict: Verdict::Solved, by: "derive::slice_of — exact over held text, and REFUSES unless the text is known-fresh" },
    Class { name: "line arithmetic",                verdict: Verdict::Solved, by: "derive::lines_remaining" },
    Class { name: "tree listing (ls/find)",         verdict: Verdict::Solved, by: "syndesi::auto_index::tree_listing — exact vs `find` over SOURCE_EXT; REFUSES a pruned dir or unindexed extension rather than returning a short list" },
    Class { name: "symbol lookup (grep 'pub fn')",  verdict: Verdict::Solved, by: "syndesi::auto_index::symbol_lookup — sound vs `grep`; answers 'where defined', not 'where the text appears'" },
    Class { name: "free-text search",               verdict: Verdict::Model, by: "content not necessarily seen; a posting index covers only part" },
    Class { name: "build / test / verify",          verdict: Verdict::Model, by: "the verification step itself — must actually run" },
    Class { name: "authoring (edit/write bodies)",  verdict: Verdict::Model, by: "novel content — 88.4% of blob tokens are novel" },
    Class { name: "remote / ssh / infra",           verdict: Verdict::Model, by: "external state" },
];

fn classify(tool: &str, args: &[(String, String)], seen: &mut Table<String, i64>) -> usize {
    let idx_of = |n: &str| CLASSES.iter().position(|c| c.name == n).expect("declared");
    match tool {
        "Read" | "NotebookRead" => {
            let p = args
                .iter()
                .find(|(k, _)| k == "file_path")
                .map(|(_, v)| v.clone())
                .unwrap_or_default();
            if p.is_empty() {
                return idx_of("free-text search");
            }
            let n = seen.count(&p);
            seen.add(p, 1);
            if n > 0 {
                idx_of("re-read decision")
            } else {
                idx_of("path argument (Read/Edit/Write)")
            }
        }
        "Edit" | "Write" | "NotebookEdit" => idx_of("authoring (edit/write bodies)"),
        "ToolSearch" => idx_of("tool discovery (repeat query)"),
        "Glob" => idx_of("tree listing (ls/find)"),
        "Grep" => {
            let pat = args
                .iter()
                .find(|(k, _)| k == "pattern")
                .map(|(_, v)| v.as_str())
                .unwrap_or("");
            if pat.contains("pub fn") || pat.contains("fn ") || pat.contains("struct ") {
                idx_of("symbol lookup (grep 'pub fn')")
            } else {
                idx_of("free-text search")
            }
        }
        "Bash" => {
            let cmd = args
                .iter()
                .find(|(k, _)| k == "command")
                .map(|(_, v)| v.as_str())
                .unwrap_or("");
            let heads = command_heads(cmd);
            let symbolish =
                cmd.contains("pub fn") || cmd.contains("fn ") || cmd.contains("struct ");
            for want in [
                "cargo", "make", "npm", "bun", "pytest", "go", "uv", "python3", "python", "node",
            ] {
                if heads.iter().any(|h| h == want) {
                    return idx_of("build / test / verify");
                }
            }
            for want in [
                "ssh", "scp", "rsync", "curl", "wget", "kubectl", "docker", "git",
            ] {
                if heads.iter().any(|h| h == want) {
                    return idx_of("remote / ssh / infra");
                }
            }
            for want in ["grep", "rg", "ag", "ack"] {
                if heads.iter().any(|h| h == want) {
                    return if symbolish {
                        idx_of("symbol lookup (grep 'pub fn')")
                    } else {
                        idx_of("free-text search")
                    };
                }
            }
            for want in ["find", "ls", "tree", "fd"] {
                if heads.iter().any(|h| h == want) {
                    return idx_of("tree listing (ls/find)");
                }
            }
            for want in ["head", "tail", "sed", "wc", "cat", "nl"] {
                if heads.iter().any(|h| h == want) {
                    return idx_of("file slice (head/tail/sed -n)");
                }
            }
            for want in ["cd", "pwd", "pushd", "popd"] {
                if heads.iter().any(|h| h == want) {
                    return idx_of("cwd after cd");
                }
            }
            idx_of("free-text search")
        }
        _ => idx_of("free-text search"),
    }
}

fn main() {
    let mut files: Vec<(String, String, u64)> = Vec::new();
    for root in default_roots() {
        files.extend(session_files(&root));
    }
    if files.is_empty() {
        println!("NO CORPUS FOUND under ~/.claude — a boundary, not a result.");
        return;
    }
    files.sort();

    let mut calls = vec![0u64; CLASSES.len()];
    let mut bytes = vec![0u64; CLASSES.len()];
    let mut total = 0u64;

    for (_p, path, _b) in &files {
        let mut seen: Table<String, i64> = Table::new();
        read_session(path, u64::MAX, |e| {
            let Event::Tool(t) = e else { return };
            if t.name == UNMATCHED_TOOL {
                return;
            }
            total += 1;
            let i = classify(&t.name, &t.args, &mut seen);
            calls[i] += 1;
            bytes[i] += t.output.len() as u64;
        });
    }

    let total_bytes: u64 = bytes.iter().sum();
    let mut order: Vec<usize> = (0..CLASSES.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(calls[i]));

    println!("═══ what a derive layer can answer, by class ═══");
    println!(
        "{total} calls, {:.0} MB of tool output\n",
        total_bytes as f64 / 1_048_576.0
    );
    println!(
        "{:<9} {:>8} {:>7} {:>9} {:>7}  class",
        "verdict", "calls", "%", "MB", "%bytes"
    );
    for &i in &order {
        if calls[i] == 0 {
            continue;
        }
        println!(
            "{} {:>8} {:>6.1}% {:>9.1} {:>6.1}%  {}",
            CLASSES[i].verdict.tag(),
            calls[i],
            100.0 * calls[i] as f64 / total as f64,
            bytes[i] as f64 / 1_048_576.0,
            100.0 * bytes[i] as f64 / total_bytes.max(1) as f64,
            CLASSES[i].name
        );
    }

    let sum = |v: Verdict| -> (u64, u64) {
        (0..CLASSES.len())
            .filter(|&i| CLASSES[i].verdict == v)
            .fold((0, 0), |(c, b), i| (c + calls[i], b + bytes[i]))
    };
    let (sc, sb) = sum(Verdict::Solved);
    let (dc, db) = sum(Verdict::Derivable);
    let (mc, mb) = sum(Verdict::Model);

    println!("\n═══ the ceiling ═══");
    for (tag, c, b) in [
        ("SOLVED today ", sc, sb),
        ("DERIVABLE    ", dc, db),
        ("MODEL (floor)", mc, mb),
    ] {
        println!(
            "{tag} {c:>8} calls ({:>5.1}%)  {:>7.1} MB ({:>5.1}%)",
            100.0 * c as f64 / total as f64,
            b as f64 / 1_048_576.0,
            100.0 * b as f64 / total_bytes.max(1) as f64
        );
    }
    println!(
        "\nSOLVED + DERIVABLE = {:.1}% of calls — the ceiling on what can leave the model entirely.",
        100.0 * (sc + dc) as f64 / total as f64
    );

    println!("\n═══ the work list (DERIVABLE, by volume) ═══");
    let mut any = false;
    for &i in &order {
        if CLASSES[i].verdict == Verdict::Derivable && calls[i] > 0 {
            any = true;
            println!(
                "  {:>7} calls  {}\n            → {}",
                calls[i], CLASSES[i].name, CLASSES[i].by
            );
        }
    }
    if any {
        println!(
            "\nEach of those has the state it needs ALREADY TRACKED and no solver reading it. That is\n\
             what 'cover more' means concretely; anything not listed needs an index we do not have,\n\
             and calling it derivable would inflate the ceiling."
        );
    } else {
        println!(
            "  (empty — every class whose inputs we already hold now has a solver.)\n\n\
             This is the end of THIS ladder, not the end of the work. The remaining {:.1}% is\n\
             MODEL because covering it needs an index nobody has built, not because a solver is\n\
             missing; moving any of it would mean adding a new observation, and until then calling\n\
             it derivable would inflate the ceiling. The next lever is not another solver — it is\n\
             calibrating the guard so the MODEL share is served by a SMALL model instead of a\n\
             frontier one.",
            100.0 * mc as f64 / total as f64
        );
    }
}
