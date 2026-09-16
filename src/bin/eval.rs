//! fold-eval — the ONE YAML-driven evaluation harness binary.
//!
//! Usage: `cargo run --release -p modelfold --bin eval -- ./eval.yaml`
//!
//! Reads the YAML, parses it through `parse_surface(Surface::Yaml, …)`, dispatches
//! each `kind:` to the built-in scorer in `eval::benchmarks::dispatch`, prints a
//! one-line-per-benchmark table and a JSON report. No serde, no clap, no
//! `serde_yaml` — just the B face over hashtrinity.

use modelfold::eval::{report_json, report_table, EvalConfig};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let config_path = args.get(1).expect("usage: fold-eval <eval.yaml> [--json]");
    let want_json = args.iter().any(|a| a == "--json");

    let cfg = match EvalConfig::from_yaml_file(config_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("fold-eval: {e}");
            std::process::exit(1);
        }
    };

    println!(
        "fold-eval · {} benchmarks from {config_path}",
        cfg.benchmarks.len()
    );
    let mut results = Vec::new();
    for b in &cfg.benchmarks {
        match modelfold::eval::benchmarks::dispatch(b) {
            Ok(r) => {
                println!(
                    "  ✓ {:<24} {:<20} n={:<8} primary={:.4}",
                    r.name, r.kind, r.n, r.primary
                );
                if !r.extras.is_empty() {
                    let extras: Vec<String> = r
                        .extras
                        .iter()
                        .map(|(k, v)| format!("{k}={v:.4}"))
                        .collect();
                    println!("      extras: {}", extras.join("  "));
                }
                results.push(r);
            }
            Err(e) => {
                eprintln!("  ✗ {:<24} {:<20} error: {e}", b.name, b.kind);
                results.push(modelfold::eval::BenchResult {
                    name: b.name.clone(),
                    kind: b.kind.clone(),
                    n: 0,
                    primary: 0.0,
                    extras: vec![],
                    notes: vec![("error".into(), e.to_string())],
                });
            }
        }
    }

    println!();
    println!("{}", report_table(&cfg.model, &results));
    if want_json {
        println!("\n--- json ---\n{}", report_json(&cfg.model, &results));
    }
}
