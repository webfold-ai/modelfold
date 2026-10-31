//! `qualify` — the trainer qualification suite (gate 2): the checks that must pass whenever a model, kernel,
//! optimiser or training/distributed code changes, BEFORE any real run.
//!
//! Two trainer families are qualified, and honestly differently:
//!   A. the gradient trainer `modelfold::arch::nullseed::core::NullSeed` (hand-written backward, AdamW,
//!      global-norm clip; what `examples/gradient_bytes.rs` drives): causal / shift, gradient check, overfit,
//!      accumulation weighting, parity, checkpoint-resume, serving round trip.
//!   B. the closed-form fold trainers (`FoldTrainer`, `CountLM`, `TokenCountLM`, `FoldLmArt`): no gradients
//!      exist, so none are invented; the properties that exist are tested instead (order-free merge, exact
//!      unfold, serialization round trip, merge-order equivalence under random partitions, kill-and-resume).
//!
//!   cargo run --release --example qualify -- all [--report FILE] [--parity-ref FILE]
//!   cargo run --release --example qualify -- causal | grad | overfit | accum | parity | resume | inject | serving | fold | samples
//!   cargo run --release --example qualify -- parity --dump FILE      # default-flags build writes the cross-build reference
//!
//! Every check prints `PASS`/`FAIL`/`NOT RUN` with the measured deviation and its tolerance and the process exits
//! nonzero if any check FAILs. `NOT RUN` is never a pass. `--report FILE` writes the JSON evidence file (commit,
//! toolchain, flags, every check with measured value, tolerance, verdict, seconds; top-level `all_passed` and
//! `qualification_version`). The tolerances are the constants at the top of each `qualify_parts/*.rs`, each with the
//! reason it is that number; docs/QUALIFICATION.md lists them with what each check catches and does not cover.

#![allow(dead_code)]

#[path = "qualify_parts/artifacts.rs"]
mod artifacts;
#[path = "qualify_parts/fold.rs"]
mod fold;
#[path = "qualify_parts/harness.rs"]
mod harness;
#[path = "qualify_parts/inject.rs"]
mod inject;
#[path = "qualify_parts/nullseed.rs"]
mod nullseed;
#[path = "qualify_parts/reference.rs"]
mod reference;
#[path = "qualify_parts/resume.rs"]
mod resume;
#[path = "qualify_parts/samples.rs"]
mod samples;
#[path = "qualify_parts/serving.rs"]
mod serving;

use harness::{report_json, Suite, Verdict};
use std::time::Instant;

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

/// The groups `all` runs, in order.
const GROUPS: [&str; 10] = [
    "causal", "grad", "overfit", "accum", "parity", "resume", "inject", "serving", "fold",
    "samples",
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("all");
    // the child halves of the injection and resume checks (they run in fresh processes)
    if cmd == "__case" && args.len() > 5 {
        inject::child(&args[2], &args[3], &args[4], &args[5]);
    }
    if cmd == "__resume_child" && args.len() > 3 {
        resume::child(&args[2], &args[3]);
    }
    if cmd == "parity" {
        if let Some(path) = arg::<String>(&args, "--dump") {
            nullseed::write_dump(&path).unwrap_or_else(|e| die(&format!("write {path}: {e}")));
            println!("qualify: wrote cross-build parity reference to {path}");
            return;
        }
    }
    let wanted: Vec<&str> = if cmd == "all" {
        GROUPS.to_vec()
    } else if GROUPS.contains(&cmd) {
        vec![cmd]
    } else {
        die(&format!(
            "unknown subcommand {cmd:?}; one of all, {}",
            GROUPS.join(", ")
        ))
    };
    let parity_ref: Option<String> = arg(&args, "--parity-ref");

    let t0 = Instant::now();
    let mut suite = Suite::default();
    for g in &wanted {
        println!("== {g}");
        match *g {
            "causal" => nullseed::causal(&mut suite),
            "grad" => nullseed::grad(&mut suite),
            "overfit" => nullseed::overfit(&mut suite),
            "accum" => nullseed::accum(&mut suite),
            "parity" => nullseed::parity(&mut suite, parity_ref.as_deref()),
            "resume" => resume::resume(&mut suite),
            "inject" => inject::inject(&mut suite),
            "serving" => serving::serving(&mut suite),
            "fold" => fold::fold(&mut suite),
            "samples" => samples::samples(&mut suite),
            _ => {}
        }
    }
    if cmd == "all" {
        println!("== distributed");
        suite.not_run("distributed", "multi_device_gradient_equivalence", "needs more than one accelerator and an all-reduce path; this host has neither, and the crate has no distributed trainer to exercise");
        suite.not_run(
            "distributed",
            "allreduce_determinism_and_sharded_optimizer_state",
            "same: no multi-device hardware here",
        );
    }
    let total = t0.elapsed().as_secs_f64();
    let (p, f, n) = (
        suite.count(Verdict::Pass),
        suite.count(Verdict::Fail),
        suite.count(Verdict::NotRun),
    );
    println!("qualify: {p} PASS, {f} FAIL, {n} NOT RUN in {total:.1}s");
    if let Some(path) = arg::<String>(&args, "--report") {
        let j = report_json(&suite, &args, total);
        std::fs::write(&path, serde_json::to_string_pretty(&j).unwrap())
            .unwrap_or_else(|e| die(&format!("write {path}: {e}")));
        println!("qualify: report written to {path}");
    }
    if f > 0 {
        std::process::exit(1);
    }
}

fn die(msg: &str) -> ! {
    eprintln!("qualify: {msg}");
    std::process::exit(2)
}
