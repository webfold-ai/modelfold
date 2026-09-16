//! The numeric-regression sibling of `pipeline_run`: one YAML file, one command.
//!
//! ```bash
//! cargo run -p modelfold --example pipeline_numeric_run -- path/to/pipeline_numeric.yaml
//! ```
//!
//! See `modelfold::pipeline_numeric`'s module doc for the schema — `train:`/`select:` (no `tune:`
//! — no numeric hyperparameter search exists yet), fed from named numeric feature rows plus one
//! continuous target.

use modelfold::pipeline_numeric::{run, NumericPipelineConfig};

fn main() {
    let path = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: pipeline_numeric_run <config.yaml>");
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
    let cfg = match NumericPipelineConfig::from_yaml(&yaml) {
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
    println!("  rows in: {}", report.docs_in);
    if let Some(champion) = report.champion {
        println!("  select: champion = {champion} (tabular/boost compared, lower RMSE kept)");
    }
    match report.rmse {
        Some(rmse) => println!(
            "  holdout RMSE: {:.3}  vs mean-baseline RMSE: {:.3} (n={}){}",
            rmse,
            report.baseline.rmse,
            report.baseline.holdout_n,
            if rmse <= report.baseline.rmse {
                "  -- beats baseline"
            } else {
                "  -- DOES NOT beat baseline"
            }
        ),
        None => println!("  holdout RMSE: not measured"),
    }
    if let Some(r) = report.repeated {
        // repeated_holdout's trial closure negates RMSE (lower-is-better -> higher-is-better) so
        // the shared statistic's own "beats baseline" sign convention holds; un-negate for display.
        println!(
            "  repeated holdout: {} trial(s), RMSE {:.3} +/- {:.3} vs baseline RMSE {:.3}{}",
            r.trials,
            -r.mean_accuracy,
            r.std_accuracy,
            -r.mean_baseline,
            if r.beats_baseline_at_2sigma {
                "  -- beats baseline at 2-sigma"
            } else {
                "  -- does NOT clear baseline at 2-sigma (real, not hidden)"
            }
        );
    }
}
