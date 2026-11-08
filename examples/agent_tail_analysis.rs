//! **The last 5%** — the geometry of what the abstraction ladder does NOT compress.
//!
//! `agent_action_coverage` reports that 323 actions at [`Level::Shape`] cover 95.0% of every
//! recorded call. That number is real, and it is a statement about the HEAD. This example is the
//! complement: the calls whose action signature was seen **fewer than 10 times** — the exact set
//! the 95% excludes — measured against the head as its baseline on every column (`REG-1`).
//!
//! Three readings, one streaming pass each:
//!
//! 1. **Size** — how many calls, how many signatures, how many singletons.
//! 2. **Shape** — which tools, which error rate, which [`ArgShape`]s, where in an episode, and
//!    whether tail calls cluster in a few episodes or scatter (against the scatter null).
//! 3. **Flow** — [`FlowFold`] conditional entropy of the action AFTER a tail action vs after a
//!    head action. Dead end, branch point, or noise is a measurement, not an opinion.
//!
//! Plus the part numbers cannot do: **verbatim tail calls**, printed, for hand classification.
//!
//! ```bash
//! CARGO_INCREMENTAL=0 cargo run --release -j3 -p modelfold --example agent_tail_analysis
//! ```
//!
//! Env knobs: `TAIL_MAX_FILES` (cap transcripts), `TAIL_EX` (verbatim examples kept per tail
//! signature, default 2), `TAIL_GROUPS` (how many tail signature groups to print, default 260).

use hashtrinity::Table;
use modelfold::auto::action::{command_head, ActionSig, ArgShape, Level};
use modelfold::auto::flow::{perplexity, FlowFold};
use modelfold::auto::transcript::{
    default_roots, read_session, session_files, Event, UNMATCHED_TOOL,
};
use std::time::Instant;

/// The threshold that defines the head. `agent_action_coverage`'s "≥10 recorded calls" column is
/// the one that produced 95.0%, so the tail is its exact complement — not a new cut.
const HEAD_MIN: i64 = 10;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

/// Shannon entropy in bits of a count table.
fn entropy_tbl(t: &Table<String, i64>) -> f64 {
    let total: i64 = t.iter().map(|(_, n)| *n).sum();
    if total <= 0 {
        return 0.0;
    }
    let tt = total as f64;
    let mut h = 0.0;
    for (_, n) in t.iter() {
        if *n > 0 {
            let p = *n as f64 / tt;
            h -= p * p.log2();
        }
    }
    h
}

/// One line of a table, sorted descending by count.
fn ranked(t: &Table<String, i64>) -> Vec<(String, i64)> {
    let mut v: Vec<(String, i64)> = t.iter().map(|(k, n)| (k.to_string(), *n)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v
}

fn pct(n: i64, d: i64) -> f64 {
    100.0 * n as f64 / d.max(1) as f64
}

/// Single-line, length-capped rendering of a real argument string.
fn trunc(s: &str, n: usize) -> String {
    let flat: String = s
        .chars()
        .map(|c| {
            if c == '\n' || c == '\r' || c == '\t' {
                ' '
            } else {
                c
            }
        })
        .collect();
    let flat = flat.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= n {
        flat
    } else {
        let head: String = flat.chars().take(n).collect();
        format!("{head}…")
    }
}

/// Pool `Command(head)` into one bucket — the head is reported separately.
fn shape_label(s: &ArgShape) -> String {
    match s {
        ArgShape::Command(_) => "cmd".to_string(),
        other => other.label(),
    }
}

// ── the REPAIRED command head ────────────────────────────────────────────────────────────────
//
// Reading the verbatim tail showed the single largest tail generator is not novelty at all: it is
// [`command_head`] returning the wrong token. `M=/home/ctown/projects/meteroid rg -n …` heads as
// `meteroid`, `S=/home/ctown/projects/saga/crates/saga-envelope find …` heads as `saga-envelope`,
// `for d in …; do echo` heads as `for`, `P=$(pgrep -f x); [ -n "$P" ] && cat` heads as `-f`.
// `command_head`'s env-assignment guard requires the value to contain NO `/`, so every
// `VAR=<absolute path>` preamble — the workspace's dominant "orient in a repo" idiom — leaks its
// last path segment in as the verb, minting a fresh one-off action per project directory.
//
// This is a LOCAL repair, implemented here rather than in `auto::action` (that file is not this
// job's to edit), so the size of the artefact can be measured before anyone changes the library.
const SH_KEYWORDS: [&str; 18] = [
    "for", "while", "until", "do", "done", "if", "then", "elif", "else", "fi", "case", "esac",
    "in", "function", "select", "time", "coproc", "declare",
];
const WRAPPERS2: [&str; 12] = [
    "timeout", "env", "nohup", "time", "stdbuf", "nice", "ionice", "command", "exec", "builtin",
    "setsid", "disown",
];

fn is_assignment(tok: &str) -> bool {
    let Some(i) = tok.find('=') else { return false };
    if i == 0 {
        return false;
    }
    let name = &tok[..i];
    name.chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn base_of(tok: &str) -> String {
    let b = tok.rsplit('/').next().unwrap_or(tok);
    b.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
        .to_ascii_lowercase()
}

/// The RAW verb token of one segment, or `None` when the segment holds no command (a bare
/// `[ -f x ]` test, a `for … in …` header, a comment). `fallback` receives the command inside a
/// `X=$(cmd …)` substitution — used only if no segment anywhere holds a top-level command.
fn seg_head(seg: &str, fallback: &mut Option<String>) -> Option<String> {
    let mut depth: i32 = 0;
    let mut skipping_wrapper = false;
    let mut eat_flag_value = false;
    let mut skip_until_do = false;
    let mut first = true;
    for tok in seg.split_whitespace() {
        if first && tok.starts_with('#') {
            return None; // a comment line is not a command
        }
        first = false;
        let opens = tok.matches('(').count() as i32;
        let closes = tok.matches(')').count() as i32;
        if depth > 0 {
            depth += opens - closes;
            continue;
        }
        let bare = tok.trim_start_matches(['(', '{', '!']);
        if is_assignment(bare) {
            // `X=$(cmd …)` — the substituted command is a real verb, kept only as a fallback so a
            // following top-level command still wins.
            if let Some(i) = bare.find("$(") {
                if fallback.is_none() {
                    let raw = &bare[i + 2..];
                    if !base_of(raw).is_empty() {
                        *fallback = Some(raw.to_string());
                    }
                }
            }
            depth += opens - closes;
            continue;
        }
        depth += opens - closes;
        if eat_flag_value {
            eat_flag_value = false;
            continue;
        }
        if bare.contains('>')
            || bare.contains('<')
            || bare.starts_with('-')
            || bare.starts_with('$')
        {
            // MEASURED: eating a wrapper flag's separate value (`env -C <dir> bunx …`) makes the
            // lift WORSE, not better — corpus coverage 95.28% → 94.68%. `env -C <projectdir> …`
            // is used consistently enough per project that the directory basename is itself a
            // repeating action, while the verb it hides (`bunx`, `tsc`) scatters across arities.
            // Recorded rather than silently dropped: it is a real, counter-intuitive measurement.
            eat_flag_value = std::env::var("TAIL_EAT_FLAG_VALUE").is_ok()
                && skipping_wrapper
                && matches!(bare, "-u" | "-C" | "-k" | "-n" | "-c" | "--chdir");
            continue; // redirection, flag, or a bare variable expansion
        }
        let base = base_of(bare);
        if base.is_empty() {
            continue;
        }
        if SH_KEYWORDS.contains(&base.as_str()) {
            if base == "for" || base == "while" || base == "until" {
                skip_until_do = true;
            }
            if base == "do" {
                skip_until_do = false;
            }
            continue;
        }
        if skip_until_do {
            continue;
        }
        if WRAPPERS2.contains(&base.as_str()) {
            skipping_wrapper = true;
            continue;
        }
        if skipping_wrapper
            && (bare.contains('=')
                || bare
                    .trim_end_matches(|c: char| c.is_ascii_alphabetic())
                    .chars()
                    .all(|c| c.is_ascii_digit()))
        {
            continue;
        }
        return Some(bare.to_string());
    }
    None
}

/// The raw verb token of a whole command line.
fn repaired_raw(cmd: &str) -> String {
    let mut fallback: Option<String> = None;
    for seg in cmd
        .split('\n')
        .flat_map(|s| s.split("&&"))
        .flat_map(|s| s.split("||"))
        .flat_map(|s| s.split(';'))
        .flat_map(|s| s.split('|'))
    {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        if let Some(h) = seg_head(seg, &mut fallback) {
            return h;
        }
    }
    fallback.unwrap_or_else(|| "?".to_string())
}

/// [`command_head`] with the assignment/keyword/substitution leaks closed.
fn repaired_head(cmd: &str) -> String {
    let b = base_of(&repaired_raw(cmd));
    if b.is_empty() {
        "?".to_string()
    } else {
        b
    }
}

/// LIFT 2: a verb that is a path to a binary this workspace BUILT. `ltsf_bench`, `gift_eval`,
/// `food_ontology_demo`, `song`, `sang`, `opsfold` are not six behaviours — they are one,
/// "run the artefact I just compiled", and each mints its own singleton action under any
/// name-based head.
fn is_local_artefact(raw: &str) -> bool {
    if !raw.contains('/') {
        return false;
    }
    if raw.starts_with("/usr/") || raw.starts_with("/bin/") || raw.starts_with("/sbin/") {
        return false;
    }
    raw.contains("/target/")
        || raw.contains("/target-")
        || raw.contains("/.lake/build/")
        || raw.contains("/projects/")
        || raw.contains("/.cargo/")
        || raw.starts_with("./")
        || raw.starts_with("~/")
        || raw.contains("/.local/bin/")
}

/// The Level::Shape key with the command head repaired — the "better lift" being measured.
/// `artefact_slot` additionally applies LIFT 2.
fn repaired_key(tool: &str, args: &[(String, String)], artefact_slot: bool) -> String {
    let mut parts: Vec<String> = args
        .iter()
        .map(|(k, v)| {
            if k == "command" {
                let raw = repaired_raw(v);
                let h = if artefact_slot && is_local_artefact(&raw) {
                    "<localbin>".to_string()
                } else {
                    let b = base_of(&raw);
                    if b.is_empty() {
                        "?".to_string()
                    } else {
                        b
                    }
                };
                format!("{k}:cmd:{h}")
            } else {
                format!("{k}:{}", ArgShape::classify(k, v).label())
            }
        })
        .collect();
    parts.sort();
    format!("{tool}({})", parts.join(","))
}

// ── the hand-derived pattern taxonomy (part C) ───────────────────────────────────────────────
//
// These names come from READING the verbatim tail calls this example prints, not from a
// clustering algorithm. Rules are applied in priority order (first match wins); the order is
// itself a claim, and it is printed with the counts so it can be argued with.
fn pattern_of(tool: &str, input: &str) -> &'static str {
    if tool != "Bash" && tool != "Monitor" && tool != "mcp__syndesi__bash" {
        if tool == "Task" || tool == "Agent" {
            return "delegation-prose";
        }
        if tool == "StructuredOutput"
            || tool == "TaskCreate"
            || tool == "ReportFindings"
            || tool == "TaskUpdate"
            || tool == "TaskList"
            || tool == "Workflow"
            || tool == "ScheduleWakeup"
            || tool == "EndConversation"
        {
            return "harness-report-prose";
        }
        if tool.starts_with("mcp__") || tool == "DesignSync" || tool == "Skill" {
            return "rare-typed-tool";
        }
        if tool == "Write" || tool == "Edit" || tool == "MultiEdit" || tool == "NotebookEdit" {
            return "edit-rare-arity";
        }
        if tool == "WebFetch" || tool == "WebSearch" {
            return "external-lookup";
        }
        return "rare-tool-other";
    }
    let c = input;
    let lower = c.to_ascii_lowercase();
    let head = repaired_head(c);
    // 1. waiting on something that is already running
    if (lower.contains("until [") || lower.contains("while pgrep") || lower.contains("while true"))
        && lower.contains("sleep")
    {
        return "poll-until-ready";
    }
    // 2. process lifecycle: start a local daemon / kill one
    if lower.contains("nohup ")
        || lower.contains("disown")
        || lower.contains("setsid ")
        || head == "pkill"
        || head == "kill"
    {
        return "background-process-lifecycle";
    }
    // 3. authoring a file through the shell instead of Write
    if lower.contains("<<'")
        || lower.contains("<<\"")
        || lower.contains("<<eof")
        || lower.contains("<< '")
    {
        if lower.contains("python3 -")
            || lower.contains("python -")
            || head == "python3"
            || head == "python"
        {
            return "inline-script-edit";
        }
        return "heredoc-authoring";
    }
    if lower.contains("sed -i") || lower.contains("perl -0pi") || lower.contains("perl -pi") {
        return "inline-script-edit";
    }
    // 4. a remote box
    if head == "ssh"
        || head == "scp"
        || head == "rsync"
        || lower.contains("ssh -o")
        || lower.contains("ssh root@")
    {
        return "remote-orchestration";
    }
    // 5. the dominant idiom: bind a project root to a var, then batch-probe it
    if c.split_whitespace()
        .next()
        .is_some_and(|t| is_assignment(t) && t.contains('/'))
    {
        return "scoped-project-probe";
    }
    // 5b. run the binary this session just built
    if is_local_artefact(&repaired_raw(c)) {
        return "run-local-artefact";
    }
    // 6. build / test / typecheck
    if matches!(
        head.as_str(),
        "cargo"
            | "rustc"
            | "bun"
            | "bunx"
            | "npm"
            | "go"
            | "tsc"
            | "lake"
            | "uv"
            | "make"
            | "rustfmt"
    ) {
        return "build-invocation";
    }
    // 7. is the machine ok?
    if matches!(
        head.as_str(),
        "free"
            | "df"
            | "du"
            | "ps"
            | "procs"
            | "uptime"
            | "hostname"
            | "ip"
            | "journalctl"
            | "dmesg"
            | "pgrep"
            | "ss"
            | "netbird"
            | "systemctl"
            | "docker"
            | "date"
            | "stat"
            | "file"
            | "apt"
            | "apt-cache"
            | "which"
    ) {
        return "machine-state-forensics";
    }
    // 8. a read/search assembled on the spot
    if matches!(
        head.as_str(),
        "grep" | "rg" | "find" | "ls" | "cat" | "sed" | "awk" | "head" | "tail" | "wc" | "diff"
    ) {
        return "ad-hoc-read-pipeline";
    }
    if head == "git" || head == "gh" {
        return "vcs-rare-subcommand";
    }
    if head == "curl" || head == "wget" {
        return "http-probe";
    }
    "exotic-verb-oneliner"
}

fn main() {
    let max_files = env_usize("TAIL_MAX_FILES", usize::MAX);
    let per_sig = env_usize("TAIL_EX", 2);
    let groups = env_usize("TAIL_GROUPS", 260);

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

    // ══ PASS 1 — the Level::Shape census, so head/tail membership is known before pass 2 ══
    let t0 = Instant::now();
    let mut sig_counts: Table<String, i64> = Table::new();
    let mut rep_counts: Table<String, i64> = Table::new();
    let mut rep2_counts: Table<String, i64> = Table::new();
    let mut total_calls: i64 = 0;
    for (_p, path, _b) in &files {
        read_session(path, u64::MAX, |e| {
            let Event::Tool(t) = e else { return };
            if t.name == UNMATCHED_TOOL {
                return;
            }
            total_calls += 1;
            sig_counts.add(ActionSig::of(&t.name, &t.args).key(Level::Shape), 1);
            rep_counts.add(repaired_key(&t.name, &t.args, false), 1);
            rep2_counts.add(repaired_key(&t.name, &t.args, true), 1);
        });
    }
    let pass1 = t0.elapsed();

    let mut head_calls = 0i64;
    let mut tail_calls = 0i64;
    let mut head_sigs = 0usize;
    let mut tail_sigs = 0usize;
    let mut singleton_sigs = 0usize;
    let mut singleton_calls = 0i64;
    for (_, n) in sig_counts.iter() {
        if *n >= HEAD_MIN {
            head_sigs += 1;
            head_calls += *n;
        } else {
            tail_sigs += 1;
            tail_calls += *n;
            if *n == 1 {
                singleton_sigs += 1;
                singleton_calls += 1;
            }
        }
    }

    // ══ PASS 2 — measure the tail against the head, streaming again ══
    let t1 = Instant::now();
    // per-class tool / shape / command-head / pattern histograms
    let mut tool_head: Table<String, i64> = Table::new();
    let mut tool_tail: Table<String, i64> = Table::new();
    let mut shape_head: Table<String, i64> = Table::new();
    let mut shape_tail: Table<String, i64> = Table::new();
    let mut cmd_head_h: Table<String, i64> = Table::new();
    let mut cmd_head_t: Table<String, i64> = Table::new();
    let mut rcmd_h: Table<String, i64> = Table::new();
    let mut rcmd_t: Table<String, i64> = Table::new();
    let mut pat_tail: Table<String, i64> = Table::new();
    let mut pat_head: Table<String, i64> = Table::new();
    // errors / unresolved
    let (mut err_h, mut err_t) = (0i64, 0i64);
    let (mut unres_h, mut unres_t) = (0i64, 0i64);
    // flow
    let mut flow_all = FlowFold::new();
    let mut flow_after_tail = FlowFold::new();
    let mut flow_after_head = FlowFold::new();
    let mut next_after_tail: Table<String, i64> = Table::new();
    let mut next_after_head: Table<String, i64> = Table::new();
    // position in episode: [first, early, middle, late, last] per class
    let mut pos_h = [0i64; 5];
    let mut pos_t = [0i64; 5];
    let (mut solo_h, mut solo_t) = (0i64, 0i64);
    // clustering
    let mut episodes_total = 0i64;
    let mut episodes_with_tail = 0i64;
    let mut expected_eps_with_tail = 0f64; // the scatter null
    let mut tail_per_ep: Table<String, i64> = Table::new();
    let mut max_tail_in_ep = 0i64;
    // verbatim examples, capped per signature
    let mut examples: Table<String, Vec<String>> = Table::new();
    // verbatim examples per named pattern, and per verdict bucket
    let mut pat_examples: Table<String, Vec<String>> = Table::new();
    let mut verdict_tbl: Table<String, i64> = Table::new();
    let mut verdict_ex: Table<String, Vec<String>> = Table::new();
    // pattern × verdict, so each named pattern carries its own compressible split
    let mut pat_verdict: Table<String, i64> = Table::new();
    // the head-repair leak table: original leaked verb → repaired verb, on tail Bash calls
    let mut leak_tbl: Table<String, i64> = Table::new();
    // Head calls the repair pushes OUT of the covered set — the lift's own cost.
    let mut demoted: i64 = 0;

    let p_tail = tail_calls as f64 / total_calls.max(1) as f64;

    for (_p, path, _b) in &files {
        let mut episode: Vec<(String, bool)> = Vec::new();
        let close = |ep: &mut Vec<(String, bool)>,
                     episodes_total: &mut i64,
                     episodes_with_tail: &mut i64,
                     expected: &mut f64,
                     tail_per_ep: &mut Table<String, i64>,
                     max_tail: &mut i64,
                     flow_all: &mut FlowFold,
                     flow_t: &mut FlowFold,
                     flow_h: &mut FlowFold,
                     nxt_t: &mut Table<String, i64>,
                     nxt_h: &mut Table<String, i64>,
                     pos_h: &mut [i64; 5],
                     pos_t: &mut [i64; 5],
                     solo_h: &mut i64,
                     solo_t: &mut i64| {
            if ep.is_empty() {
                return;
            }
            *episodes_total += 1;
            let n = ep.len();
            let n_tail: i64 = ep.iter().filter(|(_, t)| *t).count() as i64;
            if n_tail > 0 {
                *episodes_with_tail += 1;
                tail_per_ep.add(format!("{n_tail}"), 1);
                if n_tail > *max_tail {
                    *max_tail = n_tail;
                }
            }
            // scatter null: P(this episode contains ≥1 tail call | tail calls placed at random)
            *expected += 1.0 - (1.0 - p_tail).powi(n as i32);

            // position buckets
            for (i, (_, is_tail)) in ep.iter().enumerate() {
                let bucket = if n == 1 {
                    if *is_tail {
                        *solo_t += 1;
                    } else {
                        *solo_h += 1;
                    }
                    continue;
                } else if i == 0 {
                    0
                } else if i + 1 == n {
                    4
                } else {
                    let f = i as f64 / (n - 1) as f64;
                    if f < 0.33 {
                        1
                    } else if f < 0.67 {
                        2
                    } else {
                        3
                    }
                };
                if *is_tail {
                    pos_t[bucket] += 1;
                } else {
                    pos_h[bucket] += 1;
                }
            }

            let seq: Vec<String> = ep.iter().map(|(a, _)| a.clone()).collect();
            flow_all.record_episode(&seq);
            for i in 1..n {
                let pair = vec![seq[i - 1].clone(), seq[i].clone()];
                if ep[i - 1].1 {
                    flow_t.record_episode(&pair);
                    nxt_t.add(seq[i].clone(), 1);
                } else {
                    flow_h.record_episode(&pair);
                    nxt_h.add(seq[i].clone(), 1);
                }
            }
            ep.clear();
        };

        read_session(path, u64::MAX, |e| match e {
            Event::User { synthetic, .. } => {
                if synthetic {
                    return;
                }
                close(
                    &mut episode,
                    &mut episodes_total,
                    &mut episodes_with_tail,
                    &mut expected_eps_with_tail,
                    &mut tail_per_ep,
                    &mut max_tail_in_ep,
                    &mut flow_all,
                    &mut flow_after_tail,
                    &mut flow_after_head,
                    &mut next_after_tail,
                    &mut next_after_head,
                    &mut pos_h,
                    &mut pos_t,
                    &mut solo_h,
                    &mut solo_t,
                );
            }
            Event::Assistant { .. } => {}
            Event::Tool(t) => {
                if t.name == UNMATCHED_TOOL {
                    return;
                }
                let sig = ActionSig::of(&t.name, &t.args).key(Level::Shape);
                let is_tail = sig_counts.count(&sig) < HEAD_MIN;
                episode.push((sig.clone(), is_tail));

                let (tool_tbl, shape_tbl, cmdh_tbl, pat_tbl) = if is_tail {
                    (
                        &mut tool_tail,
                        &mut shape_tail,
                        &mut cmd_head_t,
                        &mut pat_tail,
                    )
                } else {
                    (
                        &mut tool_head,
                        &mut shape_head,
                        &mut cmd_head_h,
                        &mut pat_head,
                    )
                };
                tool_tbl.add(t.name.clone(), 1);
                for (k, v) in &t.args {
                    let s = ArgShape::classify(k, v);
                    if let ArgShape::Command(h) = &s {
                        cmdh_tbl.add(h.clone(), 1);
                        let rv = repaired_head(v);
                        if is_tail {
                            rcmd_t.add(rv, 1);
                        } else {
                            rcmd_h.add(rv, 1);
                        }
                    }
                    shape_tbl.add(shape_label(&s), 1);
                }
                let cmd_txt = t
                    .args
                    .iter()
                    .find(|(k, _)| k == "command")
                    .map(|(_, v)| v.as_str())
                    .unwrap_or("");
                let pat = pattern_of(&t.name, cmd_txt);
                pat_tbl.add(pat.to_string(), 1);

                if !is_tail {
                    // counter-flow: a repair that splits a covered action is a cost, not a gain.
                    if rep2_counts.count(&repaired_key(&t.name, &t.args, true)) < HEAD_MIN {
                        demoted += 1;
                    }
                }
                if is_tail {
                    // ── the verdict: would a repaired head lift this call into the covered set? ──
                    let rk = repaired_key(&t.name, &t.args, true);
                    let rescued = rep2_counts.count(&rk) >= HEAD_MIN;
                    let prose = matches!(pat, "delegation-prose" | "harness-report-prose");
                    let verdict = if rescued {
                        "compressible: head-repair"
                    } else if t.name != "Bash" && !prose {
                        "compressible: typed-tool enumeration"
                    } else if prose {
                        "irreducible: bespoke natural language"
                    } else {
                        "irreducible: novel shell program"
                    };
                    verdict_tbl.add(verdict.to_string(), 1);
                    pat_verdict.add(format!("{pat}\u{1}{verdict}"), 1);
                    let rendered = trunc(&t.input, 200);
                    if verdict_ex.neighbors(&verdict.to_string()).len() < 4 {
                        verdict_ex.push(verdict.to_string(), rendered.clone());
                    }
                    if pat_examples.neighbors(&pat.to_string()).len() < 3 {
                        pat_examples.push(pat.to_string(), rendered);
                    }
                    if !cmd_txt.is_empty() {
                        let orig = command_head(cmd_txt);
                        let rep = repaired_head(cmd_txt);
                        if orig != rep {
                            leak_tbl.add(format!("{orig}  ⇒  {rep}"), 1);
                        }
                    }
                }

                if t.is_error {
                    if is_tail {
                        err_t += 1;
                    } else {
                        err_h += 1;
                    }
                }
                if !t.resolved {
                    if is_tail {
                        unres_t += 1;
                    } else {
                        unres_h += 1;
                    }
                }

                if is_tail && examples.neighbors(&sig).len() < per_sig {
                    examples.push(sig, trunc(&t.input, 230));
                }
            }
        });
        close(
            &mut episode,
            &mut episodes_total,
            &mut episodes_with_tail,
            &mut expected_eps_with_tail,
            &mut tail_per_ep,
            &mut max_tail_in_ep,
            &mut flow_all,
            &mut flow_after_tail,
            &mut flow_after_head,
            &mut next_after_tail,
            &mut next_after_head,
            &mut pos_h,
            &mut pos_t,
            &mut solo_h,
            &mut solo_t,
        );
    }
    let pass2 = t1.elapsed();

    // ══════════════════════════ REPORT ══════════════════════════
    println!("═══ corpus ═══");
    println!("transcripts    {}", files.len());
    println!("tool calls     {total_calls}");
    println!("episodes       {episodes_total}");
    println!(
        "swept in       {:.1}s (pass1) + {:.1}s (pass2)\n",
        pass1.as_secs_f64(),
        pass2.as_secs_f64()
    );

    println!("═══ A. THE TAIL, EXACTLY ═══");
    println!("Head = a Level::Shape signature seen ≥{HEAD_MIN} times (the set that made 95%).");
    println!(
        "{:<28} {:>12} {:>12} {:>10}",
        "", "signatures", "calls", "% of calls"
    );
    println!(
        "{:<28} {:>12} {:>12} {:>9.2}%",
        "HEAD (≥10)",
        head_sigs,
        head_calls,
        pct(head_calls, total_calls)
    );
    println!(
        "{:<28} {:>12} {:>12} {:>9.2}%",
        "TAIL (<10)  ← this job",
        tail_sigs,
        tail_calls,
        pct(tail_calls, total_calls)
    );
    println!(
        "{:<28} {:>12} {:>12} {:>9.2}%",
        "  of which singletons (=1)",
        singleton_sigs,
        singleton_calls,
        pct(singleton_calls, total_calls)
    );
    let mid_sigs = tail_sigs - singleton_sigs;
    println!(
        "{:<28} {:>12} {:>12} {:>9.2}%",
        "  of which 2..9",
        mid_sigs,
        tail_calls - singleton_calls,
        pct(tail_calls - singleton_calls, total_calls)
    );

    println!("\n═══ B1. WHICH TOOL — tail vs head ═══");
    println!(
        "{:<26} {:>9} {:>9} {:>9} {:>9} {:>8}",
        "tool", "tail n", "tail %", "head n", "head %", "lift"
    );
    let rows = ranked(&tool_tail);
    for (tool, n) in rows.iter().take(18) {
        let h = tool_head.count(tool);
        let tp = pct(*n, tail_calls);
        let hp = pct(h, head_calls);
        println!(
            "{:<26} {:>9} {:>8.2}% {:>9} {:>8.2}% {:>7.1}×",
            tool,
            n,
            tp,
            h,
            hp,
            if hp > 0.0 { tp / hp } else { f64::INFINITY }
        );
    }
    println!("(lift = tail share ÷ head share; >1 means the tool is over-represented in the tail)");

    println!("\n═══ B2. ERROR RATE — tail vs head ═══");
    println!("{:<26} {:>12} {:>12}", "", "tail", "head");
    println!(
        "{:<26} {:>11.2}% {:>11.2}%",
        "is_error",
        pct(err_t, tail_calls),
        pct(err_h, head_calls)
    );
    println!(
        "{:<26} {:>11.2}% {:>11.2}%",
        "unresolved (no result)",
        pct(unres_t, tail_calls),
        pct(unres_h, head_calls)
    );
    println!("raw: tail {err_t} errors / {unres_t} unresolved of {tail_calls}");
    println!("     head {err_h} errors / {unres_h} unresolved of {head_calls}");

    println!("\n═══ B3. ARGUMENT SHAPES — tail vs head ═══");
    let mut labels: Vec<String> = ranked(&shape_head).into_iter().map(|(k, _)| k).collect();
    for (k, _) in ranked(&shape_tail) {
        if !labels.contains(&k) {
            labels.push(k);
        }
    }
    let arg_t: i64 = shape_tail.iter().map(|(_, n)| *n).sum();
    let arg_h: i64 = shape_head.iter().map(|(_, n)| *n).sum();
    println!(
        "{:<14} {:>10} {:>9} {:>10} {:>9} {:>8}",
        "shape", "tail n", "tail %", "head n", "head %", "lift"
    );
    for l in &labels {
        let t = shape_tail.count(l);
        let h = shape_head.count(l);
        let tp = pct(t, arg_t);
        let hp = pct(h, arg_h);
        println!(
            "{:<14} {:>10} {:>8.2}% {:>10} {:>8.2}% {:>7.1}×",
            l,
            t,
            tp,
            h,
            hp,
            if hp > 0.0 { tp / hp } else { f64::INFINITY }
        );
    }
    println!(
        "arguments per call: tail {:.2}, head {:.2}",
        arg_t as f64 / tail_calls.max(1) as f64,
        arg_h as f64 / head_calls.max(1) as f64
    );

    println!("\n═══ B4. SHELL VERBS — tail vs head (top 16 tail verbs) ═══");
    let ct: i64 = cmd_head_t.iter().map(|(_, n)| *n).sum();
    let ch: i64 = cmd_head_h.iter().map(|(_, n)| *n).sum();
    println!(
        "{:<18} {:>9} {:>9} {:>9} {:>9}",
        "verb", "tail n", "tail %", "head n", "head %"
    );
    for (v, n) in ranked(&cmd_head_t).iter().take(16) {
        println!(
            "{:<18} {:>9} {:>8.2}% {:>9} {:>8.2}%",
            v,
            n,
            pct(*n, ct),
            cmd_head_h.count(v),
            pct(cmd_head_h.count(v), ch)
        );
    }
    println!(
        "distinct verbs: tail {} over {ct} commands, head {} over {ch} commands",
        cmd_head_t.len(),
        cmd_head_h.len()
    );
    // The same reading with the leak closed — this is the real shell VOCABULARY tail.
    let only_tail = rcmd_t.iter().filter(|(k, _)| rcmd_h.count(k) == 0).count();
    let only_tail_calls: i64 = rcmd_t
        .iter()
        .filter(|(k, _)| rcmd_h.count(k) == 0)
        .map(|(_, n)| *n)
        .sum();
    println!(
        "with the repaired head: tail {} distinct verbs, head {} — {} verbs ({only_tail_calls} calls) occur ONLY in the tail",
        rcmd_t.len(),
        rcmd_h.len(),
        only_tail
    );
    println!("top 14 tail-only verbs:");
    let mut ot: Vec<(String, i64)> = rcmd_t
        .iter()
        .filter(|(k, _)| rcmd_h.count(k) == 0)
        .map(|(k, n)| (k.to_string(), *n))
        .collect();
    ot.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let names: Vec<String> = ot
        .iter()
        .take(14)
        .map(|(k, n)| format!("{k}({n})"))
        .collect();
    println!("  {}", names.join("  "));

    println!("\n═══ B5. FLOW — is the tail a dead end, a branch point, or noise? ═══");
    let h0 = flow_all.entropy();
    println!(
        "corpus baseline   H(next) {h0:>6.3} bits  ppl {:>7.1}   ({} transitions, {} actions)",
        perplexity(h0),
        flow_all.transitions(),
        flow_all.distinct_actions()
    );
    let ht = flow_after_tail.conditional_entropy_1();
    let hh = flow_after_head.conditional_entropy_1();
    let h0t = entropy_tbl(&next_after_tail);
    let h0h = entropy_tbl(&next_after_head);
    println!(
        "{:<22} {:>12} {:>14} {:>14} {:>12}",
        "conditioning on…", "transitions", "H(next) uncond", "H(next|prev)", "ppl"
    );
    println!(
        "{:<22} {:>12} {:>13.3} {:>14.3} {:>11.1}",
        "prev is a HEAD action",
        flow_after_head.transitions(),
        h0h,
        hh,
        perplexity(hh)
    );
    println!(
        "{:<22} {:>12} {:>13.3} {:>14.3} {:>11.1}",
        "prev is a TAIL action",
        flow_after_tail.transitions(),
        h0t,
        ht,
        perplexity(ht)
    );
    // dead-end rate: how often a tail action is the LAST action of its episode
    let tail_last = pos_t[4] + solo_t;
    let head_last = pos_h[4] + solo_h;
    println!(
        "\ndead-end rate (action is the episode's last): tail {:.2}%  head {:.2}%",
        pct(tail_last, tail_calls),
        pct(head_last, head_calls)
    );
    println!("\nwhat FOLLOWS a tail action, top 10:");
    for (a, n) in ranked(&next_after_tail).iter().take(10) {
        println!(
            "  {:>6}  {:>5.1}%  {a}",
            n,
            pct(*n, flow_after_tail.transitions())
        );
    }
    println!("what FOLLOWS a head action, top 10 (baseline):");
    for (a, n) in ranked(&next_after_head).iter().take(10) {
        println!(
            "  {:>6}  {:>5.1}%  {a}",
            n,
            pct(*n, flow_after_head.transitions())
        );
    }

    println!("\n═══ B6. POSITION IN THE EPISODE — tail vs head ═══");
    let names = ["first", "early", "middle", "late", "last"];
    let sum_t: i64 = pos_t.iter().sum();
    let sum_h: i64 = pos_h.iter().sum();
    println!(
        "{:<10} {:>10} {:>9} {:>10} {:>9}",
        "bucket", "tail n", "tail %", "head n", "head %"
    );
    for i in 0..5 {
        println!(
            "{:<10} {:>10} {:>8.2}% {:>10} {:>8.2}%",
            names[i],
            pos_t[i],
            pct(pos_t[i], sum_t),
            pos_h[i],
            pct(pos_h[i], sum_h)
        );
    }
    println!(
        "single-call episodes: tail {solo_t} ({:.2}% of tail), head {solo_h} ({:.2}% of head)",
        pct(solo_t, tail_calls),
        pct(solo_h, head_calls)
    );

    println!("\n═══ B7. CLUSTERING — do tail calls pile up or scatter? ═══");
    println!(
        "episodes with ≥1 tail call   {episodes_with_tail} of {episodes_total} ({:.1}%)",
        pct(episodes_with_tail, episodes_total)
    );
    println!(
        "scatter NULL (same tail mass, placed at random): {:.0} episodes ({:.1}%)",
        expected_eps_with_tail,
        100.0 * expected_eps_with_tail / episodes_total.max(1) as f64
    );
    println!(
        "observed / null = {:.3}   (<1 = clustered, ≈1 = scattered)",
        episodes_with_tail as f64 / expected_eps_with_tail.max(1e-9)
    );
    println!("largest tail run in one episode: {max_tail_in_ep}");
    let mut buckets: Vec<(i64, i64)> = tail_per_ep
        .iter()
        .filter_map(|(k, v)| k.parse::<i64>().ok().map(|n| (n, *v)))
        .collect();
    buckets.sort();
    println!("tail calls per affected episode (n → episodes):");
    let mut line = String::new();
    for (n, e) in buckets.iter().take(14) {
        line.push_str(&format!("{n}→{e}  "));
    }
    println!("  {line}");

    println!("\n═══ C. PATTERN TAXONOMY (hand-derived, applied mechanically) ═══");
    println!(
        "{:<30} {:>10} {:>9} {:>10} {:>9} {:>8}",
        "pattern", "tail n", "tail %", "head n", "head %", "lift"
    );
    for (p, n) in ranked(&pat_tail) {
        let h = pat_head.count(&p);
        let tp = pct(n, tail_calls);
        let hp = pct(h, head_calls);
        println!(
            "{:<30} {:>10} {:>8.2}% {:>10} {:>8.2}% {:>7.1}×",
            p,
            n,
            tp,
            h,
            hp,
            if hp > 0.0 { tp / hp } else { f64::INFINITY }
        );
    }

    println!("\n═══ C1b. EACH PATTERN, WITH REAL TAIL TEXT ═══");
    for (p, n) in ranked(&pat_tail) {
        println!(
            "\n── {p}  [{n} tail calls, {:.2}% of the tail]",
            pct(n, tail_calls)
        );
        for ex in pat_examples.neighbors(&p) {
            println!("     {ex}");
        }
        // the per-pattern compressible split
        let mut vs: Vec<(String, i64)> = pat_verdict
            .iter()
            .filter(|(k, _)| k.starts_with(&format!("{p}\u{1}")))
            .map(|(k, v)| (k.split('\u{1}').nth(1).unwrap_or("?").to_string(), *v))
            .collect();
        vs.sort_by_key(|b| std::cmp::Reverse(b.1));
        let line: Vec<String> = vs.iter().map(|(v, n)| format!("{v}={n}")).collect();
        println!("     verdict: {}", line.join("  |  "));
    }

    println!("\n═══ D. THE VERDICT — compressible vs irreducible ═══");
    println!("The lift under test: repair `auto::action::command_head` so that");
    println!("  (a) `VAR=<value>` is skipped even when the value contains `/`,");
    println!("  (b) shell keywords (for/while/until/do/if/…) are never the verb,");
    println!("  (c) tokens inside `$( … )` are not read as top-level commands,");
    println!("  (d) a comment line, a redirection and a bare flag are never the verb.");
    println!("LIFT 2: a command whose verb is a path to a locally-BUILT binary");
    println!(
        "  (…/target/…, …/.lake/build/…, ./x) heads as one slot `<localbin>`, not as its name."
    );
    let cov = |t: &Table<String, i64>| -> (usize, i64) {
        let s = t.iter().filter(|(_, n)| **n >= HEAD_MIN).count();
        let c = t
            .iter()
            .filter(|(_, n)| **n >= HEAD_MIN)
            .map(|(_, n)| *n)
            .sum();
        (s, c)
    };
    let (h1s, h1c) = cov(&rep_counts);
    let (h2s, h2c) = cov(&rep2_counts);
    println!(
        "\n{:<34} {:>10} {:>12} {:>12} {:>12}",
        "keying", "distinct", "covered ≥10", "coverage", "residual tail"
    );
    println!(
        "{:<34} {:>10} {:>12} {:>11.2}% {:>11.2}%",
        "Level::Shape (today, the baseline)",
        sig_counts.len(),
        head_sigs,
        pct(head_calls, total_calls),
        pct(tail_calls, total_calls)
    );
    println!(
        "{:<34} {:>10} {:>12} {:>11.2}% {:>11.2}%",
        "+ LIFT 1 head repair",
        rep_counts.len(),
        h1s,
        pct(h1c, total_calls),
        pct(total_calls - h1c, total_calls)
    );
    println!(
        "{:<34} {:>10} {:>12} {:>11.2}% {:>11.2}%",
        "+ LIFT 1 + LIFT 2 <localbin>",
        rep2_counts.len(),
        h2s,
        pct(h2c, total_calls),
        pct(total_calls - h2c, total_calls)
    );
    println!("\nHONEST NET: the lift RESCUES tail calls but also SPLITS some covered actions.");
    println!("  head calls demoted out of the covered set by the lift: {demoted}");
    println!(
        "  net movement: {} calls, {:.2} percentage points of corpus coverage.\n",
        h2c - head_calls,
        pct(h2c, total_calls) - pct(head_calls, total_calls)
    );
    println!(
        "{:<40} {:>9} {:>10} {:>11}",
        "bucket", "calls", "% of tail", "% of corpus"
    );
    for (v, n) in ranked(&verdict_tbl) {
        println!(
            "{:<40} {:>9} {:>9.2}% {:>10.2}%",
            v,
            n,
            pct(n, tail_calls),
            pct(n, total_calls)
        );
    }
    for (v, _) in ranked(&verdict_tbl) {
        println!("\n  {v} — real examples:");
        for ex in verdict_ex.neighbors(&v) {
            println!("     {ex}");
        }
    }

    println!("\n═══ D2. THE LEAK ITSELF — top mis-read verbs in the tail (orig ⇒ repaired) ═══");
    for (k, n) in ranked(&leak_tbl).iter().take(24) {
        println!("  {n:>4}  {k}");
    }
    let leaked: i64 = leak_tbl.iter().map(|(_, n)| *n).sum();
    println!(
        "  {leaked} of {ct} tail shell commands ({:.1}%) had a mis-read verb.",
        pct(leaked, ct)
    );

    println!("\n═══ C2. VERBATIM TAIL CALLS — real text, for hand classification ═══");
    let mut tail_rows: Vec<(String, i64)> = sig_counts
        .iter()
        .filter(|(_, n)| **n < HEAD_MIN)
        .map(|(k, n)| (k.to_string(), *n))
        .collect();
    tail_rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    println!(
        "{} tail signatures; printing {}.\n",
        tail_rows.len(),
        groups.min(tail_rows.len())
    );
    for (sig, n) in tail_rows.iter().take(groups) {
        println!("── [{n}×] {sig}");
        for ex in examples.neighbors(sig) {
            println!("     {ex}");
        }
    }

    println!("\n═══ C3. A SPREAD OF SINGLETONS (count==1, evenly sampled) ═══");
    let singles: Vec<&(String, i64)> = tail_rows.iter().filter(|(_, n)| *n == 1).collect();
    let want = 60usize.min(singles.len());
    if want > 0 {
        let step = singles.len().checked_div(want).unwrap_or(0).max(1);
        for s in singles.iter().step_by(step).take(want) {
            println!("── {}", s.0);
            for ex in examples.neighbors(&s.0) {
                println!("     {ex}");
            }
        }
    }
}
