//! **The elimination budget**: which classes of recorded agent action does existing syndesi
//! machinery subsume, and how many real calls is that?
//!
//! Every prior sweep measured structure. This one attributes: each recorded call is assigned to a
//! behavioural class, and each class is marked with the mechanism that already answers it without
//! an LLM round-trip. The output is a budget, not a promise — it says how much of the *recorded*
//! workload sits in classes a deterministic mechanism covers, which is the ceiling on what
//! switching to that mechanism can remove.
//!
//! ## The mechanisms, all of which already exist
//!
//! | Mechanism | Where | Subsumes |
//! |---|---|---|
//! | code graph / symbol index | `syndesi::codegraph_ontology`, `space_store::index_tree` (`path ⇥ kind ⇥ symbol ⇥ line ⇥ hash`) | "where is X defined", "does X exist" |
//! | budgeted context selection | `syndesi::graphprov` — deterministic traversal, explicitly not a vector index | "read these files to understand Y" |
//! | tree index | `space_store` walk | `find` / `ls` / tree listing |
//! | content cache | any content-addressed store; re-reading an unchanged file | the 2nd..Nth read of one path |
//! | tool registry | `syndesi::mcp` | `ToolSearch` |
//!
//! ## What this deliberately does NOT claim
//!
//! A class being *subsumable* is not the same as it being *subsumed*. `grep "pub fn foo"` is
//! answerable from a symbol index; `grep "the user said"` across prose is not, and both are
//! `grep`. So the classifier splits on the pattern actually used, and anything it cannot place
//! lands in `other` rather than being credited. Read the result as: this much of the workload is
//! in classes with a known mechanism — not as: this much will disappear.
//!
//! ```bash
//! cargo run --release -p modelfold --example agent_elimination_budget
//! ```

use apeiron::map::hashtrinity::Table;
use modelfold::auto::action::{command_heads, ArgShape};
use modelfold::auto::transcript::{
    default_roots, read_session, session_files, Event, UNMATCHED_TOOL,
};

/// One behavioural class, and the mechanism that already answers it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Class {
    name: &'static str,
    mechanism: &'static str,
    /// Does a deterministic mechanism cover this class end to end?
    subsumed: bool,
}

const SYMBOL: Class = Class {
    name: "symbol lookup",
    mechanism: "codegraph_ontology (index_tree)",
    subsumed: true,
};
const TREE: Class = Class {
    name: "tree / dir listing",
    mechanism: "space_store tree walk",
    subsumed: true,
};
const REREAD: Class = Class {
    name: "re-read of a known path",
    mechanism: "content cache / lake",
    subsumed: true,
};
const FIRST_READ: Class = Class {
    name: "first read of a path",
    mechanism: "graphprov budgeted context",
    subsumed: true,
};
const SLICE: Class = Class {
    name: "file slice (head/tail/sed/wc)",
    mechanism: "indexed file store",
    subsumed: true,
};
const TOOLDISC: Class = Class {
    name: "tool discovery",
    mechanism: "syndesi::mcp registry",
    subsumed: true,
};
const NAV: Class = Class {
    name: "navigation (cd/pwd)",
    mechanism: "session cwd state",
    subsumed: true,
};
const TEXT_SEARCH: Class = Class {
    name: "free-text search",
    mechanism: "posting index (partial)",
    subsumed: false,
};
const BUILD: Class = Class {
    name: "build / test / verify",
    mechanism: "stays — this IS the verify step",
    subsumed: false,
};
const AUTHOR: Class = Class {
    name: "authoring (edit/write)",
    mechanism: "stays — novel content",
    subsumed: false,
};
const WEB: Class = Class {
    name: "web retrieval",
    mechanism: "webfold cache (partial)",
    subsumed: false,
};
const REMOTE: Class = Class {
    name: "remote / ssh / infra",
    mechanism: "stays",
    subsumed: false,
};
const OTHER: Class = Class {
    name: "other",
    mechanism: "unclassified — credited to nothing",
    subsumed: false,
};

/// Patterns that mean "find a definition" rather than "find some text".
fn is_symbol_query(cmd: &str) -> bool {
    let c = cmd.to_ascii_lowercase();
    [
        "pub fn",
        "pub struct",
        "pub enum",
        "pub trait",
        "pub mod",
        "pub const",
        "pub type",
        "fn ",
        "impl ",
        "struct ",
        "class ",
        "def ",
        "function ",
        "interface ",
        "^pub",
    ]
    .iter()
    .any(|p| c.contains(p))
}

fn classify(tool: &str, args: &[(String, String)], seen_paths: &mut Table<String, i64>) -> Class {
    match tool {
        "Read" | "NotebookRead" => {
            let path = args
                .iter()
                .find(|(k, _)| k == "file_path")
                .map(|(_, v)| v.clone())
                .unwrap_or_default();
            if path.is_empty() {
                return OTHER;
            }
            let n = seen_paths.count(&path);
            seen_paths.add(path, 1);
            if n > 0 {
                REREAD
            } else {
                FIRST_READ
            }
        }
        "Edit" | "Write" | "NotebookEdit" => AUTHOR,
        "ToolSearch" => TOOLDISC,
        "WebFetch" | "WebSearch" => WEB,
        "Glob" => TREE,
        "Grep" => {
            let pat = args
                .iter()
                .find(|(k, _)| k == "pattern")
                .map(|(_, v)| v.as_str())
                .unwrap_or("");
            if is_symbol_query(pat) {
                SYMBOL
            } else {
                TEXT_SEARCH
            }
        }
        "Bash" => {
            let cmd = args
                .iter()
                .find(|(k, _)| k == "command")
                .map(|(_, v)| v.as_str())
                .unwrap_or("");
            // A compound (`cd <path> && cargo test`) is classified by the most CONSEQUENTIAL verb
            // it ran, not the first. Priority order: doing beats looking, looking beats moving —
            // otherwise the 1729 `cd <path> && …` calls all read as navigation, which is true of
            // their first token and false of the call.
            let heads = command_heads(cmd);
            let cls = |h: &str| match h {
                "cargo" | "make" | "npm" | "bun" | "pytest" | "go" | "uv" | "tsc" | "bunx"
                | "cmake" | "rustc" | "python3" | "python" | "node" | "bash" | "sh" => Some(BUILD),
                "ssh" | "scp" | "rsync" | "curl" | "wget" | "kubectl" | "docker" | "systemctl"
                | "git" => Some(REMOTE),
                "grep" | "rg" | "ag" | "ack" => Some(if is_symbol_query(cmd) {
                    SYMBOL
                } else {
                    TEXT_SEARCH
                }),
                "find" | "ls" | "tree" | "fd" | "du" | "dust" | "stat" => Some(TREE),
                "cat" | "head" | "tail" | "sed" | "wc" | "nl" | "awk" | "jq" | "sort" | "uniq"
                | "cut" | "tr" => Some(SLICE),
                "cd" | "pwd" | "pushd" | "popd" | "echo" | "true" | "export" | "mkdir" => Some(NAV),
                _ => None,
            };
            // Highest-priority class present anywhere in the compound.
            for want in [BUILD, REMOTE, SYMBOL, TEXT_SEARCH, TREE, SLICE, NAV] {
                if heads.iter().filter_map(|h| cls(h)).any(|c| c == want) {
                    return want;
                }
            }
            OTHER
        }
        _ => OTHER,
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

    let mut counts: Table<String, i64> = Table::new();
    let mut total: i64 = 0;
    // Bytes of tool OUTPUT per class — the context-window cost, which is the real prize:
    // eliminating a call that returned 200 KB matters more than one that returned 40 bytes.
    let mut bytes: Table<String, i64> = Table::new();

    for (_p, path, _b) in &files {
        // Path-seen state is per session: a fresh session genuinely has not read the file yet.
        let mut seen_paths: Table<String, i64> = Table::new();
        read_session(path, u64::MAX, |e| {
            let Event::Tool(t) = e else { return };
            if t.name == UNMATCHED_TOOL {
                return;
            }
            total += 1;
            let c = classify(&t.name, &t.args, &mut seen_paths);
            counts.add(c.name.to_string(), 1);
            bytes.add(c.name.to_string(), t.output.len() as i64);
        });
    }

    let all = [
        SYMBOL,
        TREE,
        REREAD,
        FIRST_READ,
        SLICE,
        TOOLDISC,
        NAV,
        TEXT_SEARCH,
        BUILD,
        AUTHOR,
        WEB,
        REMOTE,
        OTHER,
    ];
    let total_bytes: i64 = bytes.iter().map(|(_, n)| *n).sum();

    println!("═══ ELIMINATION BUDGET ═══");
    println!(
        "{total} tool calls, {:.0} MB of tool output\n",
        total_bytes as f64 / 1_048_576.0
    );
    println!(
        "{:<28} {:>7} {:>8} {:>9} {:>8}  {}",
        "class", "calls", "%calls", "output MB", "%bytes", "mechanism"
    );

    let mut sub_calls = 0i64;
    let mut sub_bytes = 0i64;
    let mut rows: Vec<(Class, i64, i64)> = all
        .iter()
        .map(|c| {
            (
                *c,
                counts.count(&c.name.to_string()),
                bytes.count(&c.name.to_string()),
            )
        })
        .collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1));

    for (c, n, b) in &rows {
        if *n == 0 {
            continue;
        }
        if c.subsumed {
            sub_calls += n;
            sub_bytes += b;
        }
        println!(
            "{:<28} {n:>7} {:>7.1}% {:>9.1} {:>7.1}%  {}{}",
            c.name,
            100.0 * *n as f64 / total.max(1) as f64,
            *b as f64 / 1_048_576.0,
            100.0 * *b as f64 / total_bytes.max(1) as f64,
            if c.subsumed { "✓ " } else { "  " },
            c.mechanism
        );
    }

    println!(
        "\n✓ SUBSUMED BY EXISTING MECHANISMS   {sub_calls} calls ({:.1}%), {:.0} MB of context ({:.1}%)",
        100.0 * sub_calls as f64 / total.max(1) as f64,
        sub_bytes as f64 / 1_048_576.0,
        100.0 * sub_bytes as f64 / total_bytes.max(1) as f64
    );
    println!(
        "  remaining                         {} calls ({:.1}%)",
        total - sub_calls,
        100.0 * (total - sub_calls) as f64 / total.max(1) as f64
    );
    println!(
        "\nSUBSUMABLE ≠ SUBSUMED. This is the ceiling on what switching to those mechanisms can\n\
         remove from the recorded workload, not a claim that any of it is removed today."
    );

    // The shape argument, restated on this taxonomy: what fraction of retrieval-class calls
    // carried a path argument at all — i.e. how much of it the path resolver has to cover.
    let mut path_args = 0i64;
    let mut path_calls = 0i64;
    for (_p, path, _b) in files.iter().take(200) {
        read_session(path, u64::MAX, |e| {
            let Event::Tool(t) = e else { return };
            let has_path = t
                .args
                .iter()
                .any(|(k, v)| matches!(ArgShape::classify(k, v), ArgShape::Path));
            if has_path {
                path_calls += 1;
                path_args += t
                    .args
                    .iter()
                    .filter(|(k, v)| matches!(ArgShape::classify(k, v), ArgShape::Path))
                    .count() as i64;
            }
        });
    }
    println!(
        "\n(first 200 transcripts: {path_calls} calls carry {path_args} path arguments — the\n\
         surface a path resolver has to cover for any of the ✓ classes to actually fire.)"
    );
}
