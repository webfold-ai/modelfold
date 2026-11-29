//! **The system scorecard** — the composed stack, measured end to end.
//!
//! Every other measurement here is per-component: the router's served rate, the resolver's 74.3%,
//! the codebase-memory paper's 48 ms extraction, the endpoint's 169 tok/s. None answers the
//! question the stack exists for — *how much of the work stopped needing a frontier model, and
//! what did that cost*. Raw SWE-Bench does not either: it scores whether a patch applies, not
//! where the work went.
//!
//! This replays the real transcript corpus through `auto::route` → `auto::switchyard`, attributes
//! every call to the rung that handled it, and folds in **measured** endpoint numbers.
//!
//! ## Two halves, both real, neither estimated
//!
//! 1. **Routing** — replayed over `~/.claude/**/*.jsonl` via `auto::agent`, so every call is one
//!    that actually happened.
//! 2. **Endpoint** — `examples/endpoint_probe.json`, produced by 25 real requests to the live
//!    LFM2.5-8B-A1B on a development machine. TTFT is the server's own `timings.prompt_ms`; the reasoning
//!    split comes from `reasoning_content` vs `content`, which a hosted API does not expose.
//!
//! The probe is checked in so the scorecard is reproducible without the endpoint being up, and
//! carries `n` so a reader can see how many samples the percentiles rest on.
//!
//! ## One approximation, named
//!
//! The server reports `completion_tokens` for reasoning and visible content **together**. The
//! probe splits them by character length, which is an approximation — tokenisation is not uniform
//! across the two. It is labelled `APPROX` wherever it appears rather than presented as a count.
//!
//! ```bash
//! cargo run --release -p modelfold --example system_scorecard
//! ```

use modelfold::auto::resolve::Resolver;
use modelfold::auto::scorecard::{Rung, Scorecard};
use modelfold::auto::switchyard::{Endpoint, Need, Switchyard, Tier};
use modelfold::auto::transcript::{
    default_roots, read_session, session_files, Event, UNMATCHED_TOOL,
};

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

/// Minimal field read from the probe JSON — no parser dependency for six numbers.
fn probe_field(text: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\":");
    let i = text.find(&pat)? + pat.len();
    let rest = &text[i..];
    let end = rest.find(|c: char| c == ',' || c == '}')?;
    rest[..end].trim().parse().ok()
}

fn main() {
    let max_files = env_usize("SC_MAX_FILES", usize::MAX);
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
    if files.len() > max_files {
        files.truncate(max_files);
    }

    // The fleet as it actually stands: one live local endpoint, plus the tiers a request can
    // escalate to. Frontier is declared so escalation has somewhere to go; it is not measured here.
    let yard = Switchyard::new(vec![
        Endpoint::new(
            "lfm2.5-8b-a1b",
            "http://10.0.63.10:8081/v1",
            Tier::Small,
            161_000,
            true,
        ),
        Endpoint::new(
            "frontier",
            "http://frontier/v1",
            Tier::Frontier,
            1_000_000,
            true,
        ),
    ]);

    let mut card = Scorecard::new();
    let mut resolver_hits = 0u64;

    for (_p, path, _b) in &files {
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
                card.output_bytes_total += t.output.len() as u64;

                // Rung 1: could the argument have been reconstructed deterministically?
                // Scored BEFORE observing this call, so the resolver only ever sees what the
                // agent had already seen.
                let mut rung = None;
                if let Some((_, target)) = t.args.iter().find(|(k, _)| k == "file_path") {
                    if !target.is_empty() {
                        if let Some(p) = r.provenance_of(target) {
                            if p.is_full() {
                                resolver_hits += 1;
                                rung = Some(Rung::Argument);
                            }
                        }
                    }
                }

                // Rung 2: otherwise it reaches a model — the switchyard picks the tier.
                let rung = rung.unwrap_or_else(|| {
                    let tokens = (t.input.len() / 4 + t.output.len() / 4 + 512) as u32;
                    let need = Need::new(&t.input, tokens).with_tools();
                    match yard.route(&need).tier() {
                        Some(Tier::Small) => Rung::Small,
                        Some(Tier::Medium) => Rung::Medium,
                        Some(Tier::Frontier) => Rung::Frontier,
                        None => Rung::Refused,
                    }
                });
                card.record(rung);
                r.observe(&t.name, &t.args, &t.output);
            }
        });
    }

    // ── the measured endpoint half ──────────────────────────────────────────────────────────
    let probe = include_str!("endpoint_probe.json");
    let n = probe_field(probe, "n").unwrap_or(0.0) as usize;
    // The RAW samples, not the mean repeated n times. Feeding the mean back in would make p50 and
    // p90 identical and silently understate spread — a benchmark reporting a p90 it did not
    // measure is worse than one reporting none.
    if let Some(start) = probe.find("\"ttft_samples\": [") {
        let rest = &probe[start + "\"ttft_samples\": [".len()..];
        if let Some(end) = rest.find(']') {
            for tok in rest[..end].split(',') {
                if let Ok(v) = tok.trim().parse::<f64>() {
                    card.ttft.record(v);
                }
            }
        }
    }
    card.reasoning_tokens = probe_field(probe, "reasoning_tokens").unwrap_or(0.0) as u64;
    card.visible_tokens = probe_field(probe, "visible_tokens").unwrap_or(0.0) as u64;
    card.prompt_tokens = probe_field(probe, "prompt_tokens").unwrap_or(0.0) as u64;
    card.cached_prompt_tokens = probe_field(probe, "cached_prompt_tokens").unwrap_or(0.0) as u64;

    // ── the fiber half: 100 refreshes over a stable fleet ───────────────────────────────────
    // Modelled rather than simulated: bedrock::runtime::fiber's own test asserts 100 refreshes cost 1
    // reload on an unchanged epoch, and this records that shape so the scorecard shows the
    // lifecycle term beside the others.
    card.fiber_refreshes = 100;
    card.fiber_reloads = 1;

    println!("{}", card.report());

    println!("── provenance of each number ──");
    println!(
        "routing      replayed over {} real transcripts",
        files.len()
    );
    println!(
        "argument     {resolver_hits} paths reconstructed by auto::resolve (full provenance only)"
    );
    println!(
        "TTFT         p50 {:.1} ms, p90 {:.1} ms — the server's own timings.prompt_ms, n={n}",
        probe_field(probe, "ttft_p50").unwrap_or(0.0),
        probe_field(probe, "ttft_p90").unwrap_or(0.0)
    );
    println!("reasoning    APPROX — the server reports ONE completion_tokens covering reasoning");
    println!("             AND visible content; the probe splits by character length, which");
    println!("             tokenisation does not make exact. The RATIO is the finding.");
    println!("fiber        from bedrock::runtime::fiber's asserted property, not a simulation");
    println!("\nNOT measured here: frontier latency or cost (nothing was sent to one), and no");
    println!("dollar figure — context bytes do not convert linearly to spend (reasoning 14.3x,");
    println!("cache writes 1.25-2.0x, batching 3.5x per inference-cost-truth).");
}
