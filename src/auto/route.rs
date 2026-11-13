//! `auto::route` — the production router: answer a routine action **deterministically**, or deopt.
//!
//! This is the surface that turns the measurements into removed LLM calls. Everything upstream of
//! it says the same thing: retrieval-class actions are 38.6% of calls and **66.8% of context
//! bytes**; the next action is a ~5-way choice given two of context; 74.3% of read paths
//! reconstruct from prior context. None of that removes a single call until something *serves* the
//! action instead of the model.
//!
//! ## The contract
//!
//! One question, three possible answers, and the third is not a failure:
//!
//! ```text
//! route(tool, args) -> Served { .. }   answered here; the agent never calls the tool
//!                    -> Argument { .. } the ARGUMENT is reconstructed; the tool still runs
//!                    -> Deopt  { .. }   not confident; the real agent/LLM handles it
//! ```
//!
//! **`Deopt` is the safe default and must stay cheap to reach.** A router that guesses is worse
//! than no router: a wrong `Read` answer is a silent lie in the agent's context, and the whole
//! point of `crate::auto::Guard` is that admission is a calibrated decision rather than a
//! confidence score. Route only what is *derivable*, never what is *likely*.
//!
//! ## What it may serve, and from what — with the measurement that set each default
//!
//! Replayed over the real corpus (1,409 transcripts, 50,616 tool calls, 132 MB of tool output;
//! `cargo run --release -p modelfold --example auto_route_prod`):
//!
//! | class | served from | measured | default |
//! |---|---|---|---|
//! | a path argument the agent has already seen | [`crate::auto::resolve::Resolver`] | **20.26% of all calls**, 0 fabrications possible — the tool still runs | **on** |
//! | tool discovery, same query twice | what the registry already answered | 24 served, **24 exact**, 0 wrong | **on** |
//! | re-read of a path already read | the content cache | 6 served, **4 wrong** — see [`Router::serve_content_cache`] | **off** |
//! | tool discovery, novel query | a synthesized registry listing | 318 servable, **0 exact** — see [`Router::serve_static_registry`] | **off** |
//!
//! Note row 1: resolving a *path* is not the same as serving a *file*. The router may supply the
//! argument and still let the tool run. That distinction is the difference between removing a
//! round-trip and fabricating a result, and on this corpus it is also the difference between the
//! class that is worth 20% of the workload and the class that is worth 0.01% of it.
//!
//! Row 3 is the surprise and it is worth stating plainly: **99.3% of re-reads follow a call that
//! names that very path as a write.** Agents re-read a file because it changed. A content cache is
//! answering a question they were not asking.
//!
//! ## "unchanged" is a derivation, not a hope
//!
//! The cache is only allowed to answer while the router can *derive* that nothing has touched the
//! file since it was read. That derivation is the whole safety argument, so it is made the
//! pessimistic way — the router assumes a write unless the call proves otherwise:
//!
//! | observed call | effect on the cache |
//! |---|---|
//! | `Read` / `NotebookRead` / `Grep` / `Glob` / `ToolSearch` / `WebSearch` / `WebFetch` / `TodoWrite` | nothing — these cannot write a file |
//! | `Edit` / `Write` / `MultiEdit` / `NotebookEdit` | **that path** is forgotten (the call names it) |
//! | `Bash`, every head in the read-only set, no redirect, no `sed -i`/`tee` | nothing |
//! | `Bash`, anything else (`git`, `cargo`, `mkdir`, an unknown head, `>`) | **the whole cache is dropped** |
//! | any other tool (`Task`, an MCP tool, a background shell) | **the whole cache is dropped** |
//!
//! A subagent or a background shell can edit any file without naming it, so those cannot be
//! narrowed and are not narrowed. The cost is served rate; the alternative is a wrong answer, and
//! a wrong answer is not a cheaper version of a right one.
//!
//! Dropping the cache is not enough for those two, because the unseen writer is still running
//! while the cache refills. Once `Task` / `Agent` / a background `Bash` has been observed, the
//! content cache **stops answering for the rest of the session** — see
//! [`starts_concurrent_writer`], whose granularity was set by a measured failure and not by taste.
//!
//! The content cache deliberately survives [`Router::reset_episode`] while the *resolver* does
//! not: a human taking a turn changes what the agent may claim to have **seen**, and changes
//! nothing about what a file **contains**.
//!
//! ## Ownership
//!
//! This file is owned by the production agent. It must not edit `auto/mod.rs` (the coordinator
//! registers it) or any other module. Its verification commands are:
//!
//! ```bash
//! cargo test -p modelfold --lib auto::route
//! cargo run --release -p modelfold --example auto_route_prod
//! ```

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::action::command_heads;
use crate::auto::resolve::{paths_in, Provenance, Resolver};
use apeiron::map::hashtrinity::Table;

/// How aggressively the content cache assumes a file was written.
///
/// Two policies, because the difference between them is a **measurement**, not a preference: the
/// example `auto_route_prod` runs both over the same corpus and reports each one's wrong-answer
/// rate. Weakening [`Invalidation::Strict`] without that number would be exactly the move the
/// anti-loop rule forbids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Invalidation {
    /// Assume a write unless the call proves otherwise. The only policy whose safety argument is
    /// complete **from the transcript alone**, and therefore the default and the one that ships.
    Strict,
    /// Only a call that NAMES a path invalidates it: `Edit`/`Write`/`MultiEdit`/`NotebookEdit`, and
    /// a `Bash` command whose text mentions the path. A subagent, a build script or a background
    /// shell can write a file this policy will still answer from cache — so it is **not** sound on
    /// the transcript alone.
    ///
    /// It is here because it is the transcript-side half of the mechanism a real deployment would
    /// use: this policy **plus a `stat`** (mtime+size, ~1 µs, against an LLM round-trip) closes
    /// exactly the hole it leaves. Running it measures how big that hole is instead of guessing.
    NamedWritesOnly,
}

/// What the router decided for one action.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    /// Answered without a tool call. `by` names the mechanism, so a served answer is always
    /// attributable — an unattributable answer is indistinguishable from a guess.
    Served { value: String, by: &'static str },
    /// The router supplies a reconstructed *argument*, but the tool still runs. Strictly weaker
    /// than `Served` and deliberately a separate variant: it removes a discovery round-trip
    /// without fabricating a result.
    Argument {
        key: String,
        value: String,
        provenance: Provenance,
    },
    /// Not confident. Fall through to the real agent — never a guess.
    Deopt { reason: String },
}

impl Answer {
    /// Did this answer avoid a tool call entirely?
    #[must_use]
    pub fn is_served(&self) -> bool {
        matches!(self, Answer::Served { .. })
    }

    #[must_use]
    pub fn is_deopt(&self) -> bool {
        matches!(self, Answer::Deopt { .. })
    }

    /// Did the router reconstruct an argument (leaving the tool to run)?
    #[must_use]
    pub fn is_argument(&self) -> bool {
        matches!(self, Answer::Argument { .. })
    }

    /// The mechanism that produced a [`Answer::Served`], for attribution. `None` otherwise.
    #[must_use]
    pub fn served_by(&self) -> Option<&'static str> {
        match self {
            Answer::Served { by, .. } => Some(by),
            _ => None,
        }
    }
}

/// The `by` tag of a re-read answered from the content cache.
pub const BY_CONTENT_CACHE: &str = "content-cache";
/// The `by` tag of a repeated tool-discovery query answered from what the registry already said.
pub const BY_TOOL_REGISTRY: &str = "tool-registry";
/// The `by` tag of a tool-discovery query answered from the *static* registry listing — the class
/// [`Router::serve_static_registry`] gates, off by default. See that method for the measurement.
pub const BY_STATIC_REGISTRY: &str = "static-registry";

/// What a routing session did — the numbers a production claim has to quote.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RouterStats {
    pub seen: usize,
    pub served: usize,
    pub arguments: usize,
    pub deopted: usize,
    /// Bytes of tool output NOT pulled into context because the call was served. This is the
    /// number that matters: calls are a third of the win, context is two thirds.
    pub bytes_avoided: usize,
    /// How many times a write (narrow or wide) forced the router to forget cached content. A
    /// router whose invalidation never fires is a router that is not checking.
    pub invalidations: usize,
    /// How many of those were the wide kind — the whole cache dropped because the call could not
    /// be narrowed to a path.
    pub invalidations_wide: usize,
    /// Re-reads that the cache *held the bytes for* and refused to answer, because an unseen
    /// writer (subagent / background shell) exists. The price of that guard, in calls.
    pub blocked_by_writer: usize,
    /// Re-reads of a path that HAD been cached and was invalidated before the re-read arrived. The
    /// price of the invalidation policy, in calls.
    pub blocked_by_invalidation: usize,
    /// How many read outputs were taken into the cache at all — the denominator every "the cache
    /// did not answer" number has to be read against.
    pub cache_writes: usize,
}

impl RouterStats {
    #[must_use]
    pub fn served_rate(&self) -> f64 {
        if self.seen == 0 {
            return 0.0;
        }
        self.served as f64 / self.seen as f64
    }

    /// Share of actions for which the router reconstructed an argument. Reported separately from
    /// [`Self::served_rate`] on purpose — these are different claims and pooling them would
    /// overstate the stronger one.
    #[must_use]
    pub fn argument_rate(&self) -> f64 {
        if self.seen == 0 {
            return 0.0;
        }
        self.arguments as f64 / self.seen as f64
    }
}

/// Argument keys whose value is a single path the router may reconstruct.
const PATH_KEYS: [&str; 3] = ["file_path", "notebook_path", "path"];

/// Argument keys that change what a `Read` returns, and therefore belong in its cache key. Reading
/// lines 200..300 of a file is not the same answer as reading the file.
const READ_SHAPE_KEYS: [&str; 3] = ["offset", "limit", "pages"];

/// Command heads that cannot modify a file. Everything absent from this list is treated as a
/// writer — `git` (checkout/stash), `cargo` (build artifacts, `fmt`), `mkdir`, and any head the
/// parser could not identify all land on the pessimistic side deliberately.
const READ_ONLY_HEADS: [&str; 47] = [
    "ls", "cat", "head", "tail", "wc", "grep", "rg", "ag", "ack", "find", "fd", "tree", "stat",
    "file", "pwd", "cd", "echo", "which", "whereis", "type", "du", "df", "nl", "cut", "sort",
    "uniq", "tr", "awk", "sed", "jq", "diff", "cmp", "comm", "basename", "dirname", "realpath",
    "readlink", "date", "env", "printenv", "column", "xxd", "od", "strings", "nproc", "uname",
    "true",
];

fn arg_of(args: &[(String, String)], key: &str) -> Option<String> {
    args.iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.clone())
        .filter(|v| !v.is_empty())
}

/// The production router.
pub struct Router {
    resolver: Resolver,
    /// Content already retrieved this session, keyed by the *read signature* (absolute path plus
    /// any offset/limit/pages that shaped the answer).
    cache: Table<String, String>,
    /// Absolute path → every cache key derived from it. The graph face, so forgetting one file is
    /// a `neighbors` lookup instead of a scan of the whole cache.
    variants: Table<String, Vec<String>>,
    /// Every absolute path this session ever cached content for — the membership face, kept so a
    /// cache MISS can be attributed ("we had it and dropped it") instead of merely counted.
    ever_cached: Table<String, bool>,
    /// A tool-discovery query → the registry answer it already produced, verbatim.
    tool_search: Table<String, String>,
    /// Tool names this session has evidence for — the static registry listing.
    registry: Table<String, bool>,
    /// Command heads that provably do not write. The membership face; a `Vec` here would make the
    /// per-call check a scan.
    read_only_heads: Table<String, bool>,
    /// Serve tool discovery from the static registry listing when the exact query has not been
    /// asked before. **Off by default** — see [`Router::serve_static_registry`].
    static_registry: bool,
    /// Serve a re-read from the content cache. **Off by default** — see
    /// [`Router::serve_content_cache`] for the measurement that put it there.
    serve_content: bool,
    policy: Invalidation,
    /// Has this session started a writer that will never show up as a tool call — a subagent or a
    /// background shell? Once true it stays true, and the content cache stops answering.
    concurrent_writer: bool,
    stats: RouterStats,
}

/// Does this call prove a writer exists that the transcript will never attribute a write to?
///
/// A subagent and a background shell both edit files on their own; nothing in the parent's stream
/// records it. Measured on the corpus: without this check the strict policy served two `Read`s of
/// a background task's `.output` file from a cache that was 87 bytes stale against 1690 recorded —
/// i.e. an 11% wrong-answer rate on an otherwise clean lane. The failure had no narrower cause
/// than "a writer exists that this router cannot see", so the check is at that granularity.
fn starts_concurrent_writer(tool: &str, args: &[(String, String)]) -> bool {
    if matches!(
        tool,
        "Task" | "Agent" | "BashOutput" | "KillShell" | "KillBash" | "TaskStop" | "SendMessage"
    ) {
        return true;
    }
    tool == "Bash" && arg_of(args, "run_in_background").is_some_and(|v| v == "true")
}

impl Router {
    #[must_use]
    pub fn new(home: &str, cwd: &str) -> Self {
        let mut read_only_heads: Table<String, bool> = Table::new();
        for h in READ_ONLY_HEADS {
            read_only_heads.mark(h.to_string());
        }
        Router {
            resolver: Resolver::new(home, cwd),
            cache: Table::new(),
            variants: Table::new(),
            ever_cached: Table::new(),
            tool_search: Table::new(),
            registry: Table::new(),
            read_only_heads,
            static_registry: false,
            serve_content: false,
            policy: Invalidation::Strict,
            concurrent_writer: false,
            stats: RouterStats::default(),
        }
    }

    /// Choose the invalidation policy. Defaults to [`Invalidation::Strict`]; anything else must be
    /// asked for explicitly and must be reported with its measured wrong-answer rate.
    pub fn set_invalidation(&mut self, policy: Invalidation) {
        self.policy = policy;
    }

    #[must_use]
    pub fn invalidation(&self) -> Invalidation {
        self.policy
    }

    /// Enable (or disable) answering a re-read from the content cache.
    ///
    /// Default **off**, and the default is a measurement. Replayed over 50,616 real tool calls
    /// with the strictest invalidation this module can derive from a transcript, the class served
    /// **6 calls and got 4 of them wrong** — every failure a file being *polled* (a background
    /// task's `.output`, a scratchpad a job appends to) whose writer never appears as a tool call
    /// in the transcript at all. Half wrong on 0.01% of the workload is not a trade, so the class
    /// ships off.
    ///
    /// The reason it is worth so little is the same measurement, from the other side: **99.3% of
    /// re-reads follow a call that names that very path as a write.** Agents re-read a file
    /// because it changed. A content cache is answering a question they were not asking.
    ///
    /// A deployment that can `stat` the file (mtime + size, ~1 µs against an LLM round-trip) has
    /// the evidence this router lacks and may turn it on; nothing that reasons from the transcript
    /// alone should.
    pub fn serve_content_cache(&mut self, on: bool) {
        self.serve_content = on;
    }

    /// Enable (or disable) serving a *novel* tool-discovery query from the static registry listing.
    ///
    /// Default **off**, and that default is a measurement, not caution: replayed against the real
    /// corpus, a synthesized listing is never byte-identical to what `ToolSearch` actually
    /// returned (the real answer is a `<functions>` block of full JSON schemas), so every such
    /// answer scores as a WRONG ANSWER. The class that *is* safe — the same query asked twice —
    /// is served unconditionally by [`BY_TOOL_REGISTRY`] and needs no flag.
    pub fn serve_static_registry(&mut self, on: bool) {
        self.static_registry = on;
    }

    /// Feed the router what the agent saw, so later actions can be answered from it.
    ///
    /// Invalidation runs **before** the resolver learns from this call, so a `cd` inside the
    /// command cannot re-point a path that is being forgotten.
    pub fn observe(&mut self, tool: &str, args: &[(String, String)], output: &str) {
        self.invalidate(tool, args);
        self.registry.mark(tool.to_string());
        self.resolver.observe(tool, args, output);

        if matches!(tool, "Read" | "NotebookRead") && !output.is_empty() {
            if let Some((base, key)) = self.read_signature(args) {
                self.ever_cached.mark(base.clone());
                self.variants.push(base, key.clone());
                self.cache.put(key, output.to_string());
                self.stats.cache_writes += 1;
            }
        }
        if tool == "ToolSearch" && !output.is_empty() {
            if let Some(q) = arg_of(args, "query") {
                self.tool_search.put(q, output.to_string());
            }
        }
    }

    /// A human turn resets the episode — reachability must not cross that boundary.
    ///
    /// The *content* cache survives: what a file contains does not change because a human spoke,
    /// and pretending otherwise would throw away a derivation that is still sound.
    pub fn reset_episode(&mut self, cwd: &str) {
        self.resolver.reset_episode(cwd);
    }

    /// Decide one action. Serves only what is derivable; everything else deopts.
    pub fn route(&mut self, tool: &str, args: &[(String, String)]) -> Answer {
        self.stats.seen += 1;
        let answer = self.decide(tool, args);
        match &answer {
            Answer::Served { value, .. } => {
                self.stats.served += 1;
                self.stats.bytes_avoided += value.len();
            }
            Answer::Argument { .. } => self.stats.arguments += 1,
            Answer::Deopt { .. } => self.stats.deopted += 1,
        }
        // Attribute a read the cache did NOT answer: did a guard hold bytes back, or was the
        // content simply never seen? A near-zero served rate is only a finding once it is one of
        // these two and not the other.
        if !answer.is_served() && matches!(tool, "Read" | "NotebookRead") {
            if let Some((base, key)) = self.read_signature(args) {
                if self.cache.get(&key).is_some() {
                    self.stats.blocked_by_writer += 1;
                } else if self.ever_cached.has(&base) {
                    self.stats.blocked_by_invalidation += 1;
                }
            }
        }
        answer
    }

    /// The decision itself, without the bookkeeping — `&self`, so it cannot smuggle state changes
    /// into what is supposed to be a pure read of what the session already established.
    fn decide(&self, tool: &str, args: &[(String, String)]) -> Answer {
        match tool {
            "Read" | "NotebookRead" => {
                let Some((_, key)) = self.read_signature(args) else {
                    return deopt("read without a path argument");
                };
                if !self.serve_content {
                    return self.argument_or_deopt(
                        args,
                        "content-cache class is off: measured 4 wrong of 6 served on real traces",
                    );
                }
                if self.concurrent_writer {
                    return self.argument_or_deopt(
                        args,
                        "a subagent or background shell can write unseen — content is not derivable",
                    );
                }
                if let Some(v) = self.cache.get(&key) {
                    return Answer::Served {
                        value: v.clone(),
                        by: BY_CONTENT_CACHE,
                    };
                }
                self.argument_or_deopt(args, "path not read (unchanged) this session")
            }
            "ToolSearch" => {
                if let Some(q) = arg_of(args, "query") {
                    if let Some(v) = self.tool_search.get(&q) {
                        return Answer::Served {
                            value: v.clone(),
                            by: BY_TOOL_REGISTRY,
                        };
                    }
                    if self.static_registry && self.registry.len() > 0 {
                        return Answer::Served {
                            value: self.registry_listing(),
                            by: BY_STATIC_REGISTRY,
                        };
                    }
                }
                deopt("tool discovery query not previously answered")
            }
            _ => self.argument_or_deopt(args, "class is not derivable — the tool must run"),
        }
    }

    /// The strictly weaker answer: reconstruct a *path argument* from prior context and let the
    /// tool run. Only a FULL provenance qualifies — a basename match is not a path, and
    /// [`Provenance::is_full`] is where that line is drawn.
    fn argument_or_deopt(&self, args: &[(String, String)], why: &str) -> Answer {
        for key in PATH_KEYS {
            let Some(raw) = arg_of(args, key) else {
                continue;
            };
            let Some(p) = self.resolver.provenance_of(&raw) else {
                continue;
            };
            if !p.is_full() {
                continue;
            }
            return Answer::Argument {
                key: key.to_string(),
                value: self.resolver.state().absolutize(&raw),
                provenance: p,
            };
        }
        deopt(why)
    }

    /// `(absolute path, cache key)` for a read-shaped call, or `None` if it names no path. The key
    /// carries offset/limit/pages so a windowed read never collides with a whole-file read.
    fn read_signature(&self, args: &[(String, String)]) -> Option<(String, String)> {
        let raw = arg_of(args, "file_path").or_else(|| arg_of(args, "notebook_path"))?;
        let base = self.resolver.state().absolutize(&raw);
        let mut key = base.clone();
        for k in READ_SHAPE_KEYS {
            if let Some(v) = arg_of(args, k) {
                key.push('\u{1}');
                key.push_str(k);
                key.push('=');
                key.push_str(&v);
            }
        }
        Some((base, key))
    }

    /// Drop everything derived from `path`, using the graph face rather than a cache scan.
    fn forget_path(&mut self, path: &str) {
        let key = path.to_string();
        let derived: Vec<String> = self.variants.neighbors(&key).to_vec();
        let mut dropped = 0usize;
        for k in derived {
            dropped += usize::from(self.cache.remove(&k).is_some());
        }
        dropped += usize::from(self.cache.remove(&key).is_some());
        self.variants.remove(&key);
        if dropped > 0 {
            self.stats.invalidations += 1;
        }
    }

    /// Drop the whole cache — the answer whenever the router cannot derive *which* file a call may
    /// have written.
    fn forget_all(&mut self) {
        if self.cache.len() > 0 {
            self.stats.invalidations += 1;
            self.stats.invalidations_wide += 1;
        }
        self.cache = Table::new();
        self.variants = Table::new();
    }

    /// Could this `Bash` command have written a file? Pessimistic by construction.
    fn bash_is_read_only(&self, cmd: &str) -> bool {
        if cmd.contains('>') || cmd.contains("sed -i") || cmd.contains("--in-place") {
            return false;
        }
        if cmd.contains("tee ") || cmd.contains("xargs") {
            return false;
        }
        command_heads(cmd)
            .iter()
            .all(|h| self.read_only_heads.has(h))
    }

    fn invalidate(&mut self, tool: &str, args: &[(String, String)]) {
        if starts_concurrent_writer(tool, args) {
            self.concurrent_writer = true;
            self.forget_all();
        }
        if self.policy == Invalidation::NamedWritesOnly {
            // Only what the call NAMES is forgotten. `Bash` contributes every path token in its
            // text — `paths_in` is the same harvester the resolver uses, so a command that
            // rewrites a file it names is caught, and one that does not name it is not.
            for k in ["file_path", "notebook_path"] {
                if let Some(raw) = arg_of(args, k) {
                    let abs = self.resolver.state().absolutize(&raw);
                    self.forget_path(&abs);
                }
            }
            if let Some(cmd) = arg_of(args, "command") {
                if !self.bash_is_read_only(&cmd) {
                    for p in paths_in(&cmd) {
                        let abs = self.resolver.state().absolutize(&p);
                        self.forget_path(&abs);
                    }
                }
            }
            return;
        }
        match tool {
            // Cannot write a file.
            "Read" | "NotebookRead" | "Grep" | "Glob" | "ToolSearch" | "WebSearch" | "WebFetch"
            | "TodoWrite" | "ExitPlanMode" | "Skill" => {}
            // Names the file it writes.
            "Edit" | "Write" | "MultiEdit" | "NotebookEdit" => {
                let mut narrowed = false;
                for k in ["file_path", "notebook_path"] {
                    if let Some(raw) = arg_of(args, k) {
                        let abs = self.resolver.state().absolutize(&raw);
                        self.forget_path(&abs);
                        narrowed = true;
                    }
                }
                if !narrowed {
                    self.forget_all();
                }
            }
            "Bash" => {
                let cmd = arg_of(args, "command").unwrap_or_default();
                let background = arg_of(args, "run_in_background").is_some_and(|v| v == "true");
                if background || !self.bash_is_read_only(&cmd) {
                    self.forget_all();
                }
            }
            // A subagent, an MCP tool, a background shell read — any of these can write a file
            // without naming it. Not narrowable, so not narrowed.
            _ => self.forget_all(),
        }
    }

    /// The static registry listing: every tool name this session has evidence for, sorted. Sorted
    /// so a re-run produces the same bytes — `Table::iter` is hash order, which is not a promise.
    #[must_use]
    pub fn registry_listing(&self) -> String {
        let mut names: Vec<String> = self.registry.iter().map(|(k, _)| k.to_string()).collect();
        names.sort();
        names.join("\n")
    }

    #[must_use]
    pub fn stats(&self) -> &RouterStats {
        &self.stats
    }

    #[must_use]
    pub fn resolver(&self) -> &Resolver {
        &self.resolver
    }

    /// How many read signatures are currently cached — the derivation surface, exposed so a test
    /// can assert that invalidation actually emptied it.
    #[must_use]
    pub fn cached(&self) -> usize {
        self.cache.len()
    }

    /// Has a subagent or background shell been started in this session? While true the content
    /// cache is silent, because "unchanged" stops being derivable.
    #[must_use]
    pub fn has_concurrent_writer(&self) -> bool {
        self.concurrent_writer
    }
}

fn deopt(reason: &str) -> Answer {
    Answer::Deopt {
        reason: reason.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    fn router() -> Router {
        Router::new("/home/x", "/home/x")
    }

    /// A router with the content-cache class explicitly enabled — the configuration those tests
    /// are about. It is not the default, and `the_content_cache_class_is_off_by_default` is why.
    fn caching_router() -> Router {
        let mut r = Router::new("/home/x", "/home/x");
        r.serve_content_cache(true);
        r
    }

    #[test]
    fn an_unseen_read_deopts_rather_than_guessing() {
        let mut r = router();
        let a = r.route("Read", &args(&[("file_path", "/home/x/a.rs")]));
        assert!(a.is_deopt(), "the safe default is deopt, never a guess");
        assert_eq!(r.stats().seen, 1);
        assert_eq!(r.stats().served, 0);
    }

    #[test]
    fn observing_a_read_populates_the_cache_for_a_later_reread() {
        let mut r = router();
        r.observe(
            "Read",
            &args(&[("file_path", "/home/x/a.rs")]),
            "fn main() {}",
        );
        assert_eq!(r.cached(), 1);
    }

    #[test]
    fn a_reread_of_an_unchanged_path_is_served_byte_identically() {
        let mut r = caching_router();
        r.observe(
            "Read",
            &args(&[("file_path", "/home/x/a.rs")]),
            "fn main() {}",
        );
        let a = r.route("Read", &args(&[("file_path", "/home/x/a.rs")]));
        assert_eq!(
            a,
            Answer::Served {
                value: "fn main() {}".into(),
                by: BY_CONTENT_CACHE
            }
        );
        assert_eq!(r.stats().served, 1);
        assert_eq!(r.stats().bytes_avoided, "fn main() {}".len());
    }

    #[test]
    fn a_relative_reread_of_the_same_file_still_hits_the_cache() {
        // The key is the absolutized path, so `a.rs` from `/home/x` is the same file as
        // `/home/x/a.rs` — and a `cd` elsewhere makes it a different one, which is correct.
        let mut r = caching_router();
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "body");
        assert!(r.route("Read", &args(&[("file_path", "a.rs")])).is_served());
    }

    #[test]
    fn a_windowed_read_is_not_served_from_the_whole_file_cache() {
        let mut r = caching_router();
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "all of it");
        let a = r.route(
            "Read",
            &args(&[
                ("file_path", "/home/x/a.rs"),
                ("offset", "200"),
                ("limit", "50"),
            ]),
        );
        assert!(
            !a.is_served(),
            "lines 200..250 are not the file; serving the file would be a wrong answer"
        );
    }

    #[test]
    fn an_edit_forgets_that_path_and_only_that_path() {
        let mut r = caching_router();
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "old");
        r.observe("Read", &args(&[("file_path", "/home/x/b.rs")]), "other");
        r.observe(
            "Edit",
            &args(&[("file_path", "/home/x/a.rs"), ("new_string", "new")]),
            "ok",
        );
        assert!(
            !r.route("Read", &args(&[("file_path", "/home/x/a.rs")]))
                .is_served(),
            "the edited file must not be served from a stale cache"
        );
        assert!(
            r.route("Read", &args(&[("file_path", "/home/x/b.rs")]))
                .is_served(),
            "an edit to a.rs says nothing about b.rs"
        );
    }

    #[test]
    fn a_write_invalidates_every_window_of_that_file_not_just_the_matching_one() {
        let mut r = router();
        r.observe(
            "Read",
            &args(&[
                ("file_path", "/home/x/a.rs"),
                ("offset", "1"),
                ("limit", "10"),
            ]),
            "head",
        );
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "whole");
        assert_eq!(r.cached(), 2);
        r.observe("Write", &args(&[("file_path", "/home/x/a.rs")]), "ok");
        assert_eq!(r.cached(), 0, "every derived window must go, not just one");
    }

    #[test]
    fn a_read_only_bash_command_does_not_invalidate() {
        let mut r = caching_router();
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "body");
        r.observe(
            "Bash",
            &args(&[("command", "ls -la /home/x && wc -l /home/x/a.rs")]),
            "42",
        );
        assert!(r
            .route("Read", &args(&[("file_path", "/home/x/a.rs")]))
            .is_served());
    }

    #[test]
    fn a_mutating_bash_command_drops_the_whole_cache() {
        for cmd in [
            "cargo build",
            "git checkout main",
            "echo hi > /home/x/a.rs",
            "sed -i s/a/b/ /home/x/a.rs",
            "mkdir -p /home/x/z",
            "somethingunknown --do-it",
        ] {
            let mut r = caching_router();
            r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "body");
            r.observe("Bash", &args(&[("command", cmd)]), "");
            assert!(
                !r.route("Read", &args(&[("file_path", "/home/x/a.rs")]))
                    .is_served(),
                "`{cmd}` may have written the file; the cache must not answer"
            );
        }
    }

    #[test]
    fn a_background_shell_drops_the_cache_even_when_the_command_reads() {
        let mut r = caching_router();
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "body");
        r.observe(
            "Bash",
            &args(&[
                ("command", "cat /home/x/a.rs"),
                ("run_in_background", "true"),
            ]),
            "",
        );
        assert!(!r
            .route("Read", &args(&[("file_path", "/home/x/a.rs")]))
            .is_served());
    }

    #[test]
    fn an_unknown_tool_invalidates_conservatively() {
        let mut r = caching_router();
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "body");
        r.observe(
            "Task",
            &args(&[("prompt", "go and fix everything")]),
            "done",
        );
        assert!(
            !r.route("Read", &args(&[("file_path", "/home/x/a.rs")]))
                .is_served(),
            "a subagent can write any file without naming it"
        );
        assert_eq!(r.stats().invalidations_wide, 1);
    }

    #[test]
    fn a_reconstructible_path_yields_an_argument_and_never_a_served_answer() {
        let mut r = router();
        r.observe(
            "Bash",
            &args(&[("command", "ls /home/x")]),
            "/home/x/new.rs\n",
        );
        let a = r.route("Read", &args(&[("file_path", "/home/x/new.rs")]));
        assert!(a.is_argument(), "got {a:?}");
        assert!(
            !a.is_served(),
            "the file was never read; serving it would fabricate content"
        );
        assert_eq!(r.stats().arguments, 1);
        assert_eq!(r.stats().bytes_avoided, 0);
    }

    #[test]
    fn a_basename_only_match_never_yields_an_argument() {
        let mut r = router();
        r.observe(
            "Bash",
            &args(&[("command", "ls")]),
            "/somewhere/else/lib.rs\n",
        );
        let a = r.route("Read", &args(&[("file_path", "/a/different/tree/lib.rs")]));
        assert!(a.is_deopt(), "a basename is not a path; got {a:?}");
    }

    #[test]
    fn a_repeated_tool_discovery_query_is_served_from_what_the_registry_already_said() {
        let mut r = router();
        r.observe(
            "ToolSearch",
            &args(&[("query", "select:Read")]),
            "<functions>…</functions>",
        );
        let a = r.route("ToolSearch", &args(&[("query", "select:Read")]));
        assert_eq!(a.served_by(), Some(BY_TOOL_REGISTRY));
    }

    #[test]
    fn a_novel_tool_discovery_query_deopts_because_the_static_registry_is_off_by_default() {
        let mut r = router();
        r.observe(
            "ToolSearch",
            &args(&[("query", "select:Read")]),
            "<functions>…</functions>",
        );
        let a = r.route("ToolSearch", &args(&[("query", "notebook jupyter")]));
        assert!(
            a.is_deopt(),
            "a synthesized listing is not the registry's answer; measured wrong on the corpus"
        );
        r.serve_static_registry(true);
        assert_eq!(
            r.route("ToolSearch", &args(&[("query", "notebook jupyter")]))
                .served_by(),
            Some(BY_STATIC_REGISTRY),
            "the class still exists behind the flag, so it can be measured rather than assumed"
        );
    }

    #[test]
    fn an_episode_reset_drops_reachability_but_keeps_content() {
        let mut r = caching_router();
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "body");
        r.observe(
            "Bash",
            &args(&[("command", "ls /home/x")]),
            "/home/x/new.rs\n",
        );
        r.reset_episode("/home/x");
        assert!(
            r.route("Read", &args(&[("file_path", "/home/x/a.rs")]))
                .is_served(),
            "a human turn does not change what a file contains"
        );
        assert!(
            r.route("Read", &args(&[("file_path", "/home/x/new.rs")]))
                .is_deopt(),
            "a human turn does change what the agent may claim to have seen"
        );
    }

    #[test]
    fn a_subagent_silences_the_content_cache_for_the_rest_of_the_session() {
        // The measured failure: a background task appends to its `.output` file, no tool call ever
        // names that write, and a cache that keeps answering serves 87 stale bytes against 1690.
        let mut r = caching_router();
        r.observe("Task", &args(&[("prompt", "go")]), "spawned");
        assert!(r.has_concurrent_writer());
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "body");
        assert!(
            !r.route("Read", &args(&[("file_path", "/home/x/a.rs")]))
                .is_served(),
            "once an unseen writer exists, no file is provably unchanged — not even a later one"
        );
        // The tool registry is not a file, so it is untouched by this.
        r.observe(
            "ToolSearch",
            &args(&[("query", "q")]),
            "<functions>x</functions>",
        );
        assert!(r.route("ToolSearch", &args(&[("query", "q")])).is_served());
    }

    #[test]
    fn a_background_shell_also_silences_it_permanently() {
        let mut r = caching_router();
        r.observe(
            "Bash",
            &args(&[("command", "cargo test"), ("run_in_background", "true")]),
            "",
        );
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "body");
        assert!(!r
            .route("Read", &args(&[("file_path", "/home/x/a.rs")]))
            .is_served());
    }

    #[test]
    fn the_content_cache_class_is_off_by_default_and_must_be_asked_for() {
        let mut r = router(); // the default configuration, not `caching_router`
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "body");
        assert!(
            !r.route("Read", &args(&[("file_path", "/home/x/a.rs")]))
                .is_served(),
            "measured 4 wrong of 6 served on 50,616 real calls — the class does not ship on"
        );
    }

    #[test]
    fn the_strict_policy_is_the_default_and_the_loose_one_must_be_asked_for() {
        assert_eq!(router().invalidation(), Invalidation::Strict);
    }

    #[test]
    fn named_writes_only_keeps_a_file_a_build_did_not_name_and_still_drops_one_it_did() {
        let mut r = caching_router();
        r.set_invalidation(Invalidation::NamedWritesOnly);
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "body");
        r.observe("Read", &args(&[("file_path", "/home/x/b.rs")]), "other");
        r.observe("Bash", &args(&[("command", "cargo build")]), "ok");
        assert!(
            r.route("Read", &args(&[("file_path", "/home/x/a.rs")]))
                .is_served(),
            "the loose policy exists precisely to keep this — and to be measured for it"
        );
        r.observe(
            "Bash",
            &args(&[("command", "cargo fmt /home/x/b.rs")]),
            "ok",
        );
        assert!(
            !r.route("Read", &args(&[("file_path", "/home/x/b.rs")]))
                .is_served(),
            "a command that names the file still invalidates it"
        );
    }

    #[test]
    fn served_rate_is_zero_not_nan_on_an_empty_run() {
        assert!((RouterStats::default().served_rate() - 0.0).abs() < f64::EPSILON);
        assert!((RouterStats::default().argument_rate() - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn bytes_avoided_counts_served_answers_only() {
        let mut r = caching_router();
        r.observe(
            "Read",
            &args(&[("file_path", "/home/x/a.rs")]),
            "0123456789",
        );
        r.route("Read", &args(&[("file_path", "/home/x/a.rs")])); // served, 10 bytes
        r.route("Grep", &args(&[("pattern", "fn")])); // deopt
        r.observe(
            "Bash",
            &args(&[("command", "ls /home/x")]),
            "/home/x/n.rs\n",
        );
        r.route("Read", &args(&[("file_path", "/home/x/n.rs")])); // argument, 0 bytes
        let s = r.stats();
        assert_eq!((s.seen, s.served, s.arguments, s.deopted), (3, 1, 1, 1));
        assert_eq!(s.bytes_avoided, 10);
    }

    #[test]
    fn an_empty_read_output_is_never_cached_and_so_never_served() {
        // A rejected / interrupted read recorded no content. The path is now reachable, so the
        // router may still reconstruct the ARGUMENT — but it must not claim to know the file.
        let mut r = router();
        r.observe("Read", &args(&[("file_path", "/home/x/a.rs")]), "");
        assert_eq!(r.cached(), 0);
        assert!(!r
            .route("Read", &args(&[("file_path", "/home/x/a.rs")]))
            .is_served());
    }
}
