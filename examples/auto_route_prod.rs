//! **The production router, replayed against real transcripts** — how much of a coding agent's
//! routine workload can be answered without an LLM round-trip, and how often the answer is wrong.
//!
//! Everything upstream of `auto::route` measured *structure*. This measures *removal*, on the same
//! corpus the elimination budget used (`~/.claude/projects` + `~/.claude/transcripts`), and it
//! grades every served answer against what the transcript recorded the tool actually returned.
//!
//! ## The shape of the replay
//!
//! For each session, in transcript order, each tool call is **routed before it is observed** — the
//! router only ever sees what the agent had already seen at that moment. Then:
//!
//! | the router said | graded against |
//! |---|---|
//! | `Served` | the recorded tool output, **byte for byte**. Not equal ⇒ WRONG ANSWER. |
//! | `Argument` | the path the call actually used. The tool still runs, so this cannot fabricate. |
//! | `Deopt` | nothing — the real agent handles it, which is the baseline behaviour. |
//!
//! A served answer that differs from the recorded output is a silent lie in the agent's context.
//! It is counted and printed separately because it, not the served rate, is the number that
//! decides whether this ships.
//!
//! ## Two policies, side by side, on the identical stream
//!
//! Both `Invalidation` policies are routed on every call in one pass, so their numbers are on the
//! same held-out data and differ only in the mechanism:
//!
//! - **strict** — assume a write unless the call proves otherwise. Sound from the transcript alone.
//! - **named-writes** — only a call that names a path invalidates it. Not sound on the transcript
//!   alone; it is the transcript-side half of a `stat`-validated cache, and running it says how
//!   large the hole a `stat` would close actually is.
//!
//! ## The three columns
//!
//! - **quality** — served rate, and served *correctness* (exact-match vs WRONG), per mechanism.
//! - **speed** — µs per routed action, and total wall clock over the corpus.
//! - **baseline** — the identical corpus with the router removed: 0% served, 0 bytes avoided. Its
//!   wall clock is the parse-only cost, so the difference is the router's true overhead.
//!
//! ```bash
//! cargo run --release -p modelfold --example auto_route_prod
//! ROUTE_SKIP=700 cargo run --release -p modelfold --example auto_route_prod
//! ROUTE_MAX_FILES=50 cargo run --release -p modelfold --example auto_route_prod
//! ```

use hashtrinity::Table;
use modelfold::auto::resolve::normalize;
use modelfold::auto::route::{Answer, Invalidation, Router, RouterStats};
use modelfold::auto::transcript::{
    default_roots, read_session, session_files, Event, ToolSpan, UNMATCHED_TOOL,
};
use std::time::{Duration, Instant};

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

/// Everything the replay counts for one policy. One struct so the report cannot quote a number
/// that was never accumulated next to its denominator.
#[derive(Default)]
struct Tally {
    served: i64,
    served_correct: i64,
    served_wrong: i64,
    /// Served, but the real call never returned (rejected permission / interrupt) — there is no
    /// ground truth, so it is neither credited nor blamed.
    served_unverifiable: i64,
    /// Of `served_wrong`, how many where the real call came back as an error.
    served_wrong_real_errored: i64,
    bytes_avoided: i64,
    bytes_claimed: i64,

    arguments: i64,
    /// Of `arguments`, how many where the emitted value differs from the raw argument — i.e. the
    /// router did real work (expanded `~`/`$VAR`, or rebased a relative) rather than echoing.
    arguments_rewritten: i64,
    /// Of `arguments`, how many where the emitted value is NOT what the call actually used. The
    /// tool still runs, so this is a wasted hint rather than a lie — but it must be counted.
    arguments_mismatched: i64,

    deopted: i64,
}

/// One policy under test: its router, its numbers, and its exemplars.
struct Lane {
    name: &'static str,
    policy: Invalidation,
    /// Is the gated content-cache class enabled in this lane?
    content: bool,
    router: Router,
    tally: Tally,
    by_mech_served: Table<String, i64>,
    by_mech_wrong: Table<String, i64>,
    by_prov: Table<String, i64>,
    /// Paths this lane has seen as an ARGUMENT of an earlier call. An `Argument` answer whose path
    /// is in here is weaker than one whose path came only from tool OUTPUT: the first says "you
    /// already used this path", the second says "the discovery that found it need not be repeated".
    arg_paths: Table<String, bool>,
    arg_from_output_only: i64,
    arg_from_prior_argument: i64,
    wrong_examples: Vec<String>,
    route_time: Duration,
    peak_cached: usize,
    /// The router is rebuilt per session (a new session has genuinely read nothing), which throws
    /// its `RouterStats` away. They are folded in here first, so the diagnostics are the corpus's
    /// and not the last transcript's.
    sum: RouterStats,
}

impl Lane {
    fn new(name: &'static str, policy: Invalidation, content: bool, home: &str) -> Self {
        let mut router = Router::new(home, home);
        router.set_invalidation(policy);
        router.serve_content_cache(content);
        Lane {
            name,
            policy,
            content,
            router,
            tally: Tally::default(),
            by_mech_served: Table::new(),
            by_mech_wrong: Table::new(),
            by_prov: Table::new(),
            arg_paths: Table::new(),
            arg_from_output_only: 0,
            arg_from_prior_argument: 0,
            wrong_examples: Vec::new(),
            route_time: Duration::ZERO,
            peak_cached: 0,
            sum: RouterStats::default(),
        }
    }

    /// Fold the session's router stats into the corpus total before the router is replaced.
    fn bank(&mut self) {
        let s = self.router.stats();
        self.sum.invalidations += s.invalidations;
        self.sum.invalidations_wide += s.invalidations_wide;
        self.sum.blocked_by_writer += s.blocked_by_writer;
        self.sum.blocked_by_invalidation += s.blocked_by_invalidation;
        self.sum.cache_writes += s.cache_writes;
    }

    fn restart(&mut self, home: &str) {
        self.bank();
        self.router = Router::new(home, home);
        self.router.set_invalidation(self.policy);
        self.router.serve_content_cache(self.content);
    }

    fn step(&mut self, span: &ToolSpan) {
        let t1 = Instant::now();
        let answer = self.router.route(&span.name, &span.args);
        self.route_time += t1.elapsed();
        let t = &mut self.tally;

        match &answer {
            Answer::Served { value, by } => {
                t.served += 1;
                t.bytes_claimed += value.len() as i64;
                self.by_mech_served.add((*by).to_string(), 1);
                if !span.resolved {
                    t.served_unverifiable += 1;
                } else if *value == span.output {
                    t.served_correct += 1;
                    t.bytes_avoided += value.len() as i64;
                } else {
                    t.served_wrong += 1;
                    self.by_mech_wrong.add((*by).to_string(), 1);
                    if span.is_error {
                        t.served_wrong_real_errored += 1;
                    }
                    if self.wrong_examples.len() < 12 {
                        self.wrong_examples.push(describe_mismatch(
                            by,
                            &span.name,
                            &span.args,
                            value,
                            &span.output,
                        ));
                    }
                }
            }
            Answer::Argument {
                key,
                value,
                provenance,
            } => {
                t.arguments += 1;
                self.by_prov.add(provenance.label().to_string(), 1);
                let raw = span
                    .args
                    .iter()
                    .find(|(k, _)| k == key)
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default();
                if self.arg_paths.has(value) {
                    self.arg_from_prior_argument += 1;
                } else {
                    self.arg_from_output_only += 1;
                }
                if *value != raw {
                    t.arguments_rewritten += 1;
                    if normalize(&raw) != *value {
                        t.arguments_mismatched += 1;
                    }
                }
            }
            Answer::Deopt { .. } => t.deopted += 1,
        }

        self.router.observe(&span.name, &span.args, &span.output);
        for (k, v) in &span.args {
            if matches!(k.as_str(), "file_path" | "notebook_path" | "path") && !v.is_empty() {
                self.arg_paths.mark(normalize(v));
            }
        }
        self.peak_cached = self.peak_cached.max(self.router.cached());
    }
}

fn main() {
    let skip = env_usize("ROUTE_SKIP", 0);
    let max_files = env_usize("ROUTE_MAX_FILES", usize::MAX);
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

    // ── Pass A: both policies, routed on the identical event stream ────────────────────────────
    let mut lanes = vec![
        // The shipping configuration: every class whose measured correctness is 100%.
        Lane::new("DEFAULT (ships)", Invalidation::Strict, false, &home),
        // The two gated variants, run so the gate is a number rather than an opinion.
        Lane::new("+content strict", Invalidation::Strict, true, &home),
        Lane::new(
            "+content named-wr",
            Invalidation::NamedWritesOnly,
            true,
            &home,
        ),
    ];
    let mut calls = 0i64;
    let mut output_bytes = 0i64;
    let mut reread_calls = 0i64;
    let mut reread_no_output = 0i64;
    let mut read_calls = 0i64;
    let mut read_calls_no_output = 0i64;
    let mut read_calls_no_path = 0i64;
    let mut static_registry_would_serve = 0i64;
    let mut static_registry_would_be_right = 0i64;

    let t0 = Instant::now();
    for (i, (_proj, path, listed_bytes)) in files.iter().enumerate() {
        if i % 200 == 0 && i > 0 {
            println!(
                "  … {i}/{} transcripts, {calls} calls, {:.0}s",
                files.len(),
                t0.elapsed().as_secs_f64()
            );
        }
        for l in &mut lanes {
            l.restart(&home);
        }
        // The ceiling this is measured against: how many Reads repeat a path already read in the
        // session, regardless of what happened in between. `auto_elimination_budget` calls this
        // class REREAD and puts it at 7.9% of calls.
        let mut seen_paths: Table<String, i64> = Table::new();

        read_session(path, *listed_bytes, |e| match e {
            Event::User { synthetic, .. } => {
                if !synthetic {
                    for l in &mut lanes {
                        l.router.reset_episode(&home);
                    }
                }
            }
            Event::Assistant { .. } => {}
            Event::Tool(span) => {
                if span.name == UNMATCHED_TOOL {
                    return;
                }
                calls += 1;
                output_bytes += span.output.len() as i64;

                if span.name == "Read" {
                    read_calls += 1;
                    if span.output.is_empty() {
                        read_calls_no_output += 1;
                    }
                    match span.args.iter().find(|(k, _)| k == "file_path") {
                        Some((_, p)) if !p.is_empty() => {
                            if seen_paths.count(p) > 0 {
                                reread_calls += 1;
                                if span.output.is_empty() {
                                    reread_no_output += 1;
                                }
                            }
                            seen_paths.add(p.clone(), 1);
                        }
                        _ => read_calls_no_path += 1,
                    }
                }

                // The counterfactual for the class held behind `serve_static_registry`, evaluated
                // on the strict lane without ever enabling it.
                if span.name == "ToolSearch" && span.resolved {
                    let listing = lanes[0].router.registry_listing();
                    if !listing.is_empty() {
                        static_registry_would_serve += 1;
                        if listing == span.output {
                            static_registry_would_be_right += 1;
                        }
                    }
                }

                for l in &mut lanes {
                    l.step(&span);
                }
            }
        });
    }
    for l in &mut lanes {
        l.bank(); // the last session's router is still live; bank it before reporting.
    }
    let routed_wall = t0.elapsed();

    // ── Pass B: the baseline — the same corpus, no router in the loop at all ───────────────────
    let mut base_calls = 0i64;
    let mut base_bytes = 0i64;
    let b0 = Instant::now();
    for (_proj, path, listed_bytes) in &files {
        read_session(path, *listed_bytes, |e| {
            let Event::Tool(span) = e else { return };
            if span.name == UNMATCHED_TOOL {
                return;
            }
            base_calls += 1;
            base_bytes += span.output.len() as i64;
        });
    }
    let base_wall = b0.elapsed();

    // ── Report ─────────────────────────────────────────────────────────────────────────────────
    let mb = |b: i64| b as f64 / 1_048_576.0;
    let pct = |n: i64, d: i64| 100.0 * n as f64 / d.max(1) as f64;

    println!("\n═══ auto::route — PRODUCTION ROUTER on real transcripts ═══");
    println!(
        "corpus              {} transcripts (skipped {skip}), {calls} routed tool calls, {:.0} MB of tool output",
        files.len(),
        mb(output_bytes)
    );
    println!(
        "Read calls          {read_calls}  ({read_calls_no_output} recorded no output, {read_calls_no_path} carried no file_path)"
    );
    println!(
        "re-read ceiling     {reread_calls} calls ({:.2}% of all calls) repeat a path already read this session\n\
         {:>20}({reread_no_output} of them recorded no output, so nothing could have been cached for them)",
        pct(reread_calls, calls),
        ""
    );

    for l in &lanes {
        let t = &l.tally;
        println!(
            "\n── QUALITY · policy `{}` ───────────────────────────────────────",
            l.name
        );
        println!(
            "served              {:>8}  ({:.2}% of calls)",
            t.served,
            pct(t.served, calls)
        );
        println!(
            "  exact match       {:>8}  ({:.3}% of served — the correctness number)",
            t.served_correct,
            pct(t.served_correct, t.served)
        );
        println!(
            "  WRONG ANSWERS     {:>8}  ({:.3}% of served, {:.4}% of all calls)",
            t.served_wrong,
            pct(t.served_wrong, t.served),
            pct(t.served_wrong, calls)
        );
        println!(
            "    real call errored{:>7}   unverifiable {:>6}",
            t.served_wrong_real_errored, t.served_unverifiable
        );
        println!(
            "arguments           {:>8}  ({:.2}% of calls) — the TOOL STILL RUNS",
            t.arguments,
            pct(t.arguments, calls)
        );
        println!(
            "  rewritten         {:>8}   mismatched {:>8}",
            t.arguments_rewritten, t.arguments_mismatched
        );
        println!(
            "deopted             {:>8}  ({:.2}% of calls) — handed to the real agent",
            t.deopted,
            pct(t.deopted, calls)
        );
        println!(
            "invalidations       {:>8}  ({} wide — whole cache dropped)",
            l.sum.invalidations, l.sum.invalidations_wide
        );
        println!("read outputs cached {:>8}", l.sum.cache_writes);
        println!(
            "re-reads refused    {:>8} because an unseen writer exists (bytes were in hand)",
            l.sum.blocked_by_writer
        );
        println!(
            "                    {:>8} because the path was cached and then invalidated",
            l.sum.blocked_by_invalidation
        );

        println!("  served, per mechanism:");
        println!(
            "  {:<20} {:>9} {:>9} {:>10}",
            "mechanism", "served", "wrong", "wrong %"
        );
        let mut mechs: Vec<(String, i64)> = l
            .by_mech_served
            .iter()
            .map(|(k, v)| (k.to_string(), *v))
            .collect();
        mechs.sort_by_key(|b| std::cmp::Reverse(b.1));
        for (m, n) in &mechs {
            let w = l.by_mech_wrong.count(m);
            println!("  {m:<20} {n:>9} {w:>9} {:>9.3}%", pct(w, *n));
        }

        println!(
            "  argument source     {:>8} from tool OUTPUT only (a discovery that need not repeat)",
            l.arg_from_output_only
        );
        println!(
            "                      {:>8} from a path the agent had already passed as an argument",
            l.arg_from_prior_argument
        );
        println!("  argument provenance (full reconstructions only — a basename never qualifies):");
        let mut provs: Vec<(String, i64)> =
            l.by_prov.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        provs.sort_by_key(|b| std::cmp::Reverse(b.1));
        for (p, n) in &provs {
            println!(
                "    {p:<16} {n:>8}  {:>6.2}% of arguments",
                pct(*n, t.arguments)
            );
        }

        println!("  context bytes:");
        println!(
            "    bytes avoided (correct)    {:>9.1} MB   {:.2}% of {:.0} MB total tool output",
            mb(t.bytes_avoided),
            pct(t.bytes_avoided, output_bytes),
            mb(output_bytes)
        );
        println!(
            "    bytes claimed (all served) {:>9.1} MB   {:.2}%   (claimed − avoided = the lie budget)",
            mb(t.bytes_claimed),
            pct(t.bytes_claimed, output_bytes)
        );

        println!(
            "  re-read class       {} of {reread_calls} re-reads ({:.1}%) were refused because THIS path was\n\
             \x20                   named by an intervening write. Agents re-read a file because it\n\
             \x20                   changed, not because they forgot it.",
            l.sum.blocked_by_invalidation,
            100.0 * l.sum.blocked_by_invalidation as f64 / reread_calls.max(1) as f64
        );

        if !l.wrong_examples.is_empty() {
            println!("  WRONG-ANSWER EXEMPLARS (inspectable, not just a count):");
            for w in &l.wrong_examples {
                println!("    {w}");
            }
        }
    }

    println!("\n── SPEED ───────────────────────────────────────────────────────────────────");
    for l in &lanes {
        println!(
            "{:<16} routing only {:.3} s, {:.2} µs per routed action, peak cache {} signatures",
            l.name,
            l.route_time.as_secs_f64(),
            l.route_time.as_secs_f64() * 1e6 / calls.max(1) as f64,
            l.peak_cached
        );
    }
    println!(
        "routed pass wall    {:.1} s  (parse + observe + route, ALL lanes, {} transcripts)",
        routed_wall.as_secs_f64(),
        files.len()
    );

    println!("\n── BASELINE (router disabled: everything deopts) ───────────────────────────");
    println!(
        "calls               {base_calls}  — {}",
        if base_calls == calls {
            "identical corpus to the routed pass"
        } else {
            "MISMATCH — the two passes did not see the same corpus"
        }
    );
    println!("served              0  (0.00%)");
    println!("WRONG ANSWERS       0  (a router that never answers never lies)");
    println!("bytes avoided       0  (0.00% of {:.0} MB)", mb(base_bytes));
    println!(
        "baseline wall       {:.1} s  (parse only) → router overhead {:+.1} s ({:+.1}%, all lanes)",
        base_wall.as_secs_f64(),
        routed_wall.as_secs_f64() - base_wall.as_secs_f64(),
        100.0 * (routed_wall.as_secs_f64() - base_wall.as_secs_f64()) / base_wall.as_secs_f64()
    );

    println!("\n── LOCATED BOUNDARY: the static-registry class ─────────────────────────────");
    if static_registry_would_serve == 0 {
        println!("no ToolSearch calls in this corpus slice — class not exercised.");
    } else {
        println!(
            "a synthesized registry listing would have answered {static_registry_would_serve} ToolSearch calls and been\n\
             byte-correct on {static_registry_would_be_right} of them ({:.1}%). The real answer is a <functions> block of full\n\
             JSON schemas; a name list cannot reproduce it. The class therefore stays behind\n\
             Router::serve_static_registry(false). The repeat-query half ({} served) is the safe one.",
            pct(static_registry_would_be_right, static_registry_would_serve),
            lanes[0].by_mech_served.count(&"tool-registry".to_string()),
        );
    }

    println!("\n── VERDICT INPUT ───────────────────────────────────────────────────────────");
    println!(
        "{:<18} {:>9} {:>10} {:>8} {:>12} {:>12}",
        "configuration", "served %", "exact %", "WRONG", "bytes saved", "arguments %"
    );
    println!(
        "{:<18} {:>8.2}% {:>9.2}% {:>8} {:>11.2}% {:>11.2}%",
        "baseline (no router)", 0.0, 0.0, 0, 0.0, 0.0
    );
    for l in &lanes {
        let t = &l.tally;
        println!(
            "{:<18} {:>8.2}% {:>9.3}% {:>8} {:>11.2}% {:>11.2}%",
            l.name,
            pct(t.served, calls),
            pct(t.served_correct, t.served),
            t.served_wrong,
            pct(t.bytes_avoided, output_bytes),
            pct(t.arguments, calls)
        );
    }
    println!(
        "\n`served %` avoids the tool call outright; `arguments %` only removes the round-trip that\n\
         would have DISCOVERED the path — the tool still runs, so that column cannot contain a lie."
    );
}

/// Say *how* a served answer differed, so a failure is inspectable rather than a number.
fn describe_mismatch(
    by: &str,
    tool: &str,
    args: &[(String, String)],
    served: &str,
    recorded: &str,
) -> String {
    let path = args
        .iter()
        .find(|(k, _)| k == "file_path" || k == "notebook_path" || k == "query")
        .map(|(_, v)| v.clone())
        .unwrap_or_default();
    let short = if path.len() > 64 {
        format!("…{}", &path[path.len() - 61..])
    } else {
        path
    };
    let shape = if recorded.starts_with(served) {
        "recorded EXTENDS served (the file grew)"
    } else if served.starts_with(recorded) {
        "served EXTENDS recorded (the file shrank)"
    } else if recorded.contains("system-reminder") {
        "recorded carries a system-reminder"
    } else {
        "divergent"
    };
    format!(
        "[{by}] {tool} {short} — served {} B, recorded {} B ({shape})",
        served.len(),
        recorded.len()
    )
}
