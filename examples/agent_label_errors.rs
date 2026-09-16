//! The labelling machine on real traces: **will this tool call fail?**
//!
//! Demonstrates `modelfold::auto::label` end to end with no regex bank, no Python, and no invented
//! exemplars. The labels are **ground truth carried by the corpus itself** — a `tool_result` block
//! records `is_error`, so every one of the ~48 k tool calls in `~/.claude` is already labelled
//! success/failure by the transcript that recorded it. Nothing here decides what a failure "looks
//! like"; the transcript says.
//!
//! Why this task and not friction/correction classes first: it is the one taxonomy on this corpus
//! with labels nobody had to author. A friction rubric needs someone's judgement about what counts
//! as friction, and the existing attempt at that (`~/projects/friction.py`, a regex bank) left 66%
//! of its own events `UNCATEGORISED`. Prove the machine where the truth is free, then point the
//! *same* machine at a taxonomy whose seeds you supply — that is what [`Rubric::from_labelled`] is
//! for, and it is the only thing that changes.
//!
//! ## The two evaluations, and why both are needed
//!
//! The natural error rate is ~6%. That means:
//!
//! - **balanced eval** — equal errors and successes, so the majority baseline is 0.5 and the
//!   accuracy measures discrimination rather than the class prior.
//! - **natural eval** — the real 6%/94% mix the thing would actually meet in deployment, where the
//!   majority baseline is ~0.94 and a balanced-trained unit's over-prediction of `error` shows up.
//!
//! Reporting only the first flatters; reporting only the second hides whether the model learned
//! anything. Both carry their own baseline column (`REG-1`).
//!
//! **Held-out discipline**: the eval sets are carved off *before* any witness is selected, per
//! class, so no call the unit trained on can appear in either. An earlier pass of this example got
//! this wrong — it filled a fixed-size "unseen" buffer online, which (at a 6% error rate) filled
//! entirely with successes before enough errors had been seen, producing a 100%-`ok` eval set
//! whose baseline was 1.0 and whose accuracy number was meaningless. That failure is why the split
//! is now done explicitly, per class, up front.
//!
//! ```bash
//! cargo run --release -p modelfold --example agent_label_errors
//! LABEL_PER_CLASS=3000 LABEL_EVAL_PER_CLASS=500 \
//!   cargo run --release -p modelfold --example agent_label_errors
//! ```

use modelfold::auto::label::{Labelled, Labeller, Rubric};
use modelfold::auto::transcript::{
    default_roots, read_session, session_files, Event, UNMATCHED_TOOL,
};
use modelfold::auto::DistillConfig;
use std::time::Instant;

const OK: &str = "ok";
const ERR: &str = "error";

fn env_usize(k: &str, default: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// What the classifier actually sees: the tool and its input. Deliberately NOT the output — a
/// predictor that reads the result to decide whether the result was an error has learned nothing
/// and could never run before the call. This has to be decidable pre-flight.
fn call_text(name: &str, input: &str) -> String {
    let cut = input
        .char_indices()
        .nth(400)
        .map_or(input.len(), |(i, _)| i);
    format!("{name} {}", &input[..cut])
}

/// Score a labelled eval set on the subset the guard admitted, with the majority baseline for that
/// same subset. Returns `(admitted, correct, baseline, deopted)`.
fn score(lab: &Labeller, err_class: usize, eval: &[(String, bool)]) -> (usize, usize, f64, usize) {
    let mut admitted = 0usize;
    let mut correct = 0usize;
    let mut admitted_err = 0usize;
    let mut deopted = 0usize;
    for (text, is_err) in eval {
        match lab.label(text) {
            Labelled::Class { index, .. } => {
                admitted += 1;
                if *is_err {
                    admitted_err += 1;
                }
                if (index == err_class) == *is_err {
                    correct += 1;
                }
            }
            Labelled::Deopt => deopted += 1,
        }
    }
    let majority = admitted_err.max(admitted - admitted_err);
    (
        admitted,
        correct,
        majority as f64 / admitted.max(1) as f64,
        deopted,
    )
}

fn main() {
    let per_class = env_usize("LABEL_PER_CLASS", 2000);
    let eval_per_class = env_usize("LABEL_EVAL_PER_CLASS", 400);
    let max_files = env_usize("LABEL_MAX_FILES", usize::MAX);

    // ── harvest every ground-truth-labelled call, kept per class ──────────────────────────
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

    let t_harvest = Instant::now();
    let mut errs: Vec<String> = Vec::new();
    let mut oks: Vec<String> = Vec::new();
    let mut n_seen = 0usize;
    for (_p, path, _b) in &files {
        read_session(path, u64::MAX, |e| {
            let Event::Tool(t) = e else { return };
            if !t.resolved || t.name == UNMATCHED_TOOL {
                return; // no verdict was recorded for these
            }
            n_seen += 1;
            let text = call_text(&t.name, &t.input);
            if t.is_error {
                errs.push(text);
            } else if oks.len() < per_class + eval_per_class * 20 {
                // Successes are 16x more common than errors; keeping every one costs RAM for no
                // extra signal. The cap is generous enough to build both eval mixes.
                oks.push(text);
            }
        });
    }
    let harvest = t_harvest.elapsed();

    println!("═══ corpus ═══");
    println!("transcripts            {}", files.len());
    println!(
        "resolved tool calls    {n_seen}  ({} errored = {:.1}%)",
        errs.len(),
        100.0 * errs.len() as f64 / n_seen.max(1) as f64
    );
    println!("harvest                {:.1}s", harvest.as_secs_f64());

    if errs.len() < eval_per_class * 2 || oks.len() < eval_per_class * 2 {
        println!("\nNot enough labelled calls of both kinds — a boundary, not a result.");
        return;
    }

    // ── split FIRST, per class: eval is carved off before any witness is chosen ────────────
    let (err_eval, err_fit) = errs.split_at(eval_per_class);
    let (ok_eval, ok_fit) = oks.split_at(eval_per_class);

    let mut pairs: Vec<(String, String)> = Vec::new();
    for t in err_fit.iter().take(per_class) {
        pairs.push((ERR.to_string(), t.clone()));
    }
    for t in ok_fit.iter().take(per_class) {
        pairs.push((OK.to_string(), t.clone()));
    }
    let took_err = err_fit.len().min(per_class);
    let took_ok = ok_fit.len().min(per_class);
    println!(
        "\nBALANCED witness set: {took_err} error + {took_ok} ok (natural rate is {:.1}% error; \
         on that mix a majority baseline scores {:.3} and tells you nothing)",
        100.0 * errs.len() as f64 / n_seen.max(1) as f64,
        1.0 - (errs.len() as f64 / n_seen.max(1) as f64)
    );

    // Balanced eval: equal parts. Natural eval: the real ~6% mix, same size.
    let balanced: Vec<(String, bool)> = err_eval
        .iter()
        .map(|t| (t.clone(), true))
        .chain(ok_eval.iter().map(|t| (t.clone(), false)))
        .collect();
    let nat_err = (eval_per_class * 2 * 6) / 100;
    let natural: Vec<(String, bool)> = err_eval
        .iter()
        .take(nat_err)
        .map(|t| (t.clone(), true))
        .chain(
            ok_eval
                .iter()
                .take(eval_per_class * 2 - nat_err)
                .map(|t| (t.clone(), false)),
        )
        .collect();

    // ── compile ───────────────────────────────────────────────────────────────────────────
    let rubric = Rubric::from_labelled("tool-call-outcome", &pairs);
    let cfg = DistillConfig {
        holdout_frac: 0.2,
        min_holdout_accuracy: 0.0, // report honestly; do not gate this demo
        n_buckets: 256,
        n_rounds: 150,
        ..Default::default()
    };
    let t_distill = Instant::now();
    let lab = match rubric.compile(&cfg) {
        Ok(l) => l,
        Err(e) => {
            println!("\ndistill refused: {e:?} — an honest refusal, not a silently worse unit.");
            return;
        }
    };
    let distill_time = t_distill.elapsed();
    let err_class = lab
        .class_names()
        .iter()
        .position(|c| c == ERR)
        .unwrap_or(usize::MAX);

    println!("\n═══ internal holdout (a split of the witness set) ═══");
    let base = lab.baseline();
    let acc = lab.holdout_accuracy().unwrap_or(f64::NAN);
    println!("quality  (holdout acc) {acc:.4}   on n={}", base.holdout_n);
    println!("baseline (majority)    {:.4}   same split", base.rate);
    println!(
        "speed    (distil)      {:.1}s for {} witnesses",
        distill_time.as_secs_f64(),
        rubric.n_seeds()
    );

    // ── the two held-out evaluations ──────────────────────────────────────────────────────
    for (title, set) in [
        ("BALANCED (50/50)", &balanced),
        ("NATURAL (~6% error)", &natural),
    ] {
        let t = Instant::now();
        let (admitted, correct, baseline, deopted) = score(&lab, err_class, set);
        let dt = t.elapsed();
        let q = correct as f64 / admitted.max(1) as f64;
        println!("\n═══ held-out eval — {title}, n={} ═══", set.len());
        println!(
            "admitted               {admitted} ({:.1}%), deopted {deopted}",
            100.0 * admitted as f64 / set.len().max(1) as f64
        );
        println!("quality  (admitted)    {q:.4}  ({correct}/{admitted})");
        println!("baseline (majority)    {baseline:.4}  same admitted subset");
        println!(
            "verdict                {}",
            if q > baseline {
                format!("BEATS baseline by {:+.4}", q - baseline)
            } else {
                format!("DOES NOT beat baseline ({:+.4})", q - baseline)
            }
        );
        println!(
            "speed    (decide)      {:.0} µs/call",
            dt.as_secs_f64() * 1e6 / set.len().max(1) as f64
        );
    }

    // ── the deopt queue ───────────────────────────────────────────────────────────────────
    let refused: Vec<&String> = balanced
        .iter()
        .filter(|(t, _)| lab.label(t) == Labelled::Deopt)
        .map(|(t, _)| t)
        .take(8)
        .collect();
    println!("\n═══ the deopt queue — the oracle's work list, not a silent bucket ═══");
    for d in refused {
        let s: String = d.chars().take(100).collect();
        println!("  {}", s.replace('\n', " "));
    }
    println!(
        "\nRefusals are what `auto::ratchet::Ratchet` feeds to the real agent and folds back in; \
         the admit rate is the number a recompile is supposed to raise."
    );
}
