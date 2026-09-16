//! The Soup-inspired front door: one YAML file, one command.
//!
//! ```bash
//! cargo run -p modelfold --example pipeline_run -- path/to/pipeline.yaml
//! ```
//!
//! See `modelfold::pipeline`'s module doc for the schema — three mutually-exclusive modes
//! (`select:`/`tune:`/`train:`), all fed from a `class<TAB>text` corpus. Text classification only;
//! richer data shapes are real future work, not covered yet.

use modelfold::pipeline::{run, PipelineConfig};

fn main() {
    let path = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: pipeline_run <config.yaml>");
            std::process::exit(2);
        }
    };
    let yaml = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("reading {path}: {e}");
            std::process::exit(1);
        }
    };
    let cfg = match PipelineConfig::from_yaml(&yaml) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("parsing {path}: {e}");
            std::process::exit(1);
        }
    };
    let (_registry, report) = match run(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("pipeline refused: {e}");
            std::process::exit(1);
        }
    };

    println!("model `{}`", report.model_id);
    println!(
        "  docs in: {}  (near-dup pairs removed: {})",
        report.docs_in, report.near_dup_pairs_removed
    );
    println!("  witnesses trained on: {}", report.witnesses_trained_on);
    if let Some(tried) = report.candidates_tried {
        println!("  tuned: {tried} candidate config(s) tried, best kept");
    }
    if let Some(champion) = report.champion {
        println!("  select: champion = {champion} (auto/boost/sequence compared, best kept)");
    }
    match report.holdout_accuracy {
        Some(acc) => println!(
            "  holdout accuracy: {:.3}  vs baseline: {:.3} (n={}){}",
            acc,
            report.baseline.rate,
            report.baseline.holdout_n,
            if acc > report.baseline.rate {
                "  -- beats baseline"
            } else {
                "  -- DOES NOT beat baseline"
            }
        ),
        None => println!("  holdout accuracy: not measured (holdout_frac <= 0.0)"),
    }
    if let Some(r) = report.repeated {
        println!(
            "  repeated holdout: {} trial(s), {:.3} +/- {:.3} vs baseline {:.3}{}",
            r.trials,
            r.mean_accuracy,
            r.std_accuracy,
            r.mean_baseline,
            if r.beats_baseline_at_2sigma {
                "  -- beats baseline at 2-sigma"
            } else {
                "  -- does NOT clear baseline at 2-sigma (real, not hidden)"
            }
        );
    }
}
