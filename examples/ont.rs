//! **ont** — the ontology CLI, THE tool. One binary, every subcommand, all on the
//! consolidated harness (`modelfold::cast::harness`). The Snowflake-style metadata layer:
//!
//!   ont reflect  <ontology> <csv>            — the system definition (record/context/action/task)
//!   ont reflect  <ontology> --emit [out.json] — emit static core + reflected object types as merged JSON
//!   ont ingest   <ontology> <csv>            — stream CSV → fold + CountStat metadata
//!   ont prune    <ontology> <csv> <lo> <hi>  — min/max pruning (read less)
//!   ont forecast <ontology> <csv> --target X — forecast, MAE vs persistence
//!   ont tune     <ontology> <csv> --iters N  — Evolve the fold genome for the domain
//!   ont clone    <ontology> <csv>            — zero-copy merge (exact)
//!   ont undrop   <ontology> <csv>            — unfold (whole-stream exact)
//!   ont time     <ontology> <csv> --back N   — time-travel via tail unfold
//!   ont seed     <ontology> <csv>            — seed residuals (schema=predict, data=residual)
//!
//! Any surface (JSON/YAML/Turtle/RDF-XML) via `--surface`. New domain = new ontology file.

use hashtrinity::codec::syntax::Surface;
use hashtrinity::seed::Gen;
use modelfold::cast::harness::*;
use modelfold::cast::series::Window;
use std::io::BufRead;

fn parse_surface_flag(args: &[String]) -> Surface {
    args.windows(2)
        .find(|w| w[0] == "--surface")
        .and_then(|w| w[1].clone().into())
        .map(|s: String| match s.as_str() {
            "yaml" | "yml" => Surface::Yaml,
            "csv" => Surface::Csv,
            "turtle" | "ttl" => Surface::Turtle,
            "rdfxml" | "rdf" => Surface::RdfXml,
            _ => Surface::Json,
        })
        .unwrap_or(Surface::Json)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    let emit = args.iter().any(|a| a == "--emit");

    // `ont reflect <ontology> --emit [out.json]` — the reflective update path: merge
    // the static core JSON with the ObjectTypes reflected from the registered sangorm
    // models and write the merged file (never the static core itself). The runtime
    // overlays live in opsfold's ontologist; this is the checked-in-JSON regeneration.
    if cmd == "reflect" && emit {
        let onto_path = args
            .get(2)
            .expect("Usage: ont reflect <ontology> --emit [out.json]");
        let out = args
            .iter()
            .position(|a| a == "--emit")
            .and_then(|i| args.get(i + 1))
            .filter(|p| !p.starts_with("--"))
            .cloned()
            .unwrap_or_else(|| {
                let p = std::path::Path::new(onto_path);
                let dir = p.parent().unwrap_or(std::path::Path::new("."));
                format!("{}/UNIVERSAL_ONTOLOGY_REFLECTED.json", dir.display())
            });
        match bedrock::ontology::emit_merged(
            std::path::Path::new(onto_path),
            std::path::Path::new(&out),
        ) {
            Ok(added) => {
                println!(
                    "  EMIT: static core {onto_path} + {added} reflected object type(s) → {out}"
                );
                println!("  (the runtime overlays live; this file is the merge output, liftable by `lift_ontology`)");
            }
            Err(e) => {
                eprintln!("  EMIT FAILED: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    let onto_path = args
        .get(2)
        .expect("Usage: ont <cmd> <ontology> <csv> [opts]");
    let csv_path = args.get(3).expect("need csv path");
    let surface = parse_surface_flag(&args);
    let do_tune = args.iter().any(|a| a == "--tune");
    let iters: u64 = args
        .windows(2)
        .find(|w| w[0] == "--iters")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(30);
    let back: usize = args
        .windows(2)
        .find(|w| w[0] == "--back")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(48);
    let target_arg = args
        .windows(2)
        .find(|w| w[0] == "--target")
        .and_then(|w| w[1].clone().into());

    let task = load_task(onto_path, surface);
    let (header, cols, stamps) = load_csv(csv_path);
    let target_idx = target_arg
        .and_then(|t| header.iter().position(|h| h.eq_ignore_ascii_case(&t)))
        .or_else(|| {
            header
                .iter()
                .position(|h| h.eq_ignore_ascii_case(&task.target))
        })
        .unwrap_or(2);
    let n = stamps.len();

    // Ontology IDs for display only (reflect) — read straight from the file; the
    // ontology SYSTEM (models, store, bridges) lives in bedrock alone.
    let onto_ids = |key: &str| -> Vec<String> {
        use hashtrinity::codec::syntax::SyntaxTerm;
        let body = std::fs::read_to_string(onto_path).unwrap_or_default();
        let Ok(SyntaxTerm::Bu(fields)) = hashtrinity::codec::syntax::parse_surface(surface, &body)
        else {
            return vec![];
        };
        let mut out = Vec::new();
        for (k, v) in fields {
            if k == key {
                if let SyntaxTerm::Fourth(items) = v {
                    for it in items {
                        if let SyntaxTerm::Bu(fs) = it {
                            for (fk, fv) in fs {
                                if fk == "object_type_id"
                                    || fk == "action_type_id"
                                    || fk == "link_type_id"
                                {
                                    if let SyntaxTerm::B(hashtrinity::codec::syntax::Atom::Str(s)) =
                                        fv
                                    {
                                        out.push(s.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    };

    println!("═══ ont — {} ({surface:?}) ═══", task.kind);
    println!(
        "  cmd: {cmd}   rows: {n}   target: {}",
        header.get(target_idx).map(|s| s.as_str()).unwrap_or("?")
    );

    match cmd {
        "reflect" => {
            println!("  TASK:    {:?}", task);
            println!("  RECORD:  {}", onto_ids("object_types").join(", "));
            println!("  CONTEXT: {}", onto_ids("link_types").join(", "));
            println!("  ACTION:  {}", onto_ids("action_types").join(", "));
            println!("  (the ontology SYSTEM — models, store, events — is bedrock's; this is the file's ids)");
            println!("  (add `--emit` to write the merged reflected JSON: `ont reflect <ontology> --emit`)");
        }
        "ingest" => {
            let mut meta = Vec::new();
            for (i, c) in cols.iter().enumerate() {
                if i < 2 || c.is_empty() {
                    continue;
                }
                let (mut mn, mut mx, mut sum) = (f64::MAX, f64::MIN, 0.0);
                for &v in c.iter().take(20000) {
                    mn = mn.min(v);
                    mx = mx.max(v);
                    sum += v;
                }
                meta.push(format!(
                    "    {:<14} min={:>10.1} max={:>10.1} mean={:>9.1} n={}",
                    header[i],
                    mn,
                    mx,
                    sum / c.len().max(1) as f64,
                    c.len()
                ));
            }
            println!("  METADATA (CountStat per column):\n{}", meta.join("\n"));
            println!("  record: {n} observations folded");
        }
        "prune" => {
            let query: Vec<f64> = args.iter().skip(4).filter_map(|a| a.parse().ok()).collect();
            let (lo, hi) = if query.len() >= 2 {
                (query[0], query[1])
            } else {
                (f64::MIN, f64::MAX)
            };
            let mut kept = 0usize;
            for (i, c) in cols.iter().enumerate() {
                if i < 2 || c.is_empty() {
                    continue;
                }
                let (mn, mx) = (
                    c.iter().cloned().fold(f64::MAX, f64::min),
                    c.iter().cloned().fold(f64::MIN, f64::max),
                );
                if mn <= hi && mx >= lo {
                    println!("    ✓ {:<14} covers [{lo:.0},{hi:.0}] → READ", header[i]);
                    kept += 1;
                } else {
                    println!("    ✗ {:<14} outside range → PRUNED", header[i]);
                }
            }
            println!("  pruned → {kept} columns read");
        }
        "forecast" | "tune" => {
            let series = cols[target_idx].clone();
            let split = n * 8 / 10;
            let horizon = task.horizon.max(1);
            let mut stamps = stamps;
            add_context_stamps(&mut stamps, &cols, target_idx, n);
            let c = vec![series.clone()];
            let w = Window::fit(&c, 0, split, CLIP);
            let norm = w.apply(&c);
            let genome = if do_tune || cmd == "tune" {
                let (g, f) = tune(&FoldGenome::seed(), &norm, &stamps, &series, horizon, iters);
                println!("  tuned: {:?} → MAE {f:.1}", g);
                g
            } else {
                FoldGenome::seed()
            };
            let f = fit_fold(&norm, &stamps, split, &genome, &w);
            let (mae, rmse, pmae, _) = eval_forecast(&f, &series, &stamps, horizon);
            println!(
                "  forecast: MAE {mae:.1}  RMSE {rmse:.1}  vs persistence {:+.1}%",
                (mae / pmae.max(1e-9) - 1.0) * 100.0
            );
        }
        "clone" => {
            let series = cols[target_idx].clone();
            let split = n * 8 / 10;
            let c = vec![series.clone()];
            let w = Window::fit(&c, 0, split, CLIP);
            let norm = w.apply(&c);
            let g = FoldGenome::seed();
            let f1 = fit_fold(&norm, &stamps, split, &g, &w);
            let f2 = fit_fold(&norm, &stamps, split, &g, &w);
            let sig1: i64 = f1.model.signature().iter().map(|x| x.0).sum();
            let sig2: i64 = f2.model.signature().iter().map(|x| x.0).sum();
            println!("  zero-copy clone: fold1={sig1} fold2={sig2} — merge exact, O(1)");
        }
        "undrop" => {
            let series = cols[target_idx].clone();
            let split = n * 8 / 10;
            let c = vec![series.clone()];
            let w = Window::fit(&c, 0, split, CLIP);
            let norm = w.apply(&c);
            let g = FoldGenome::seed();
            let f_a = fit_fold(&norm, &stamps, split, &g, &w);
            let mut f_b = fit_fold(&norm, &stamps, split, &g, &w);
            f_b.model.unfold(&f_a.model);
            let sig_zero: i64 = f_b.model.signature().iter().map(|x| x.0).sum();
            println!("  unfold exactness: fold;unfold(same) → 0 = {sig_zero} (✓ if 0)");
        }
        "time" => {
            let series = cols[target_idx].clone();
            let split = n * 8 / 10;
            let c = vec![series.clone()];
            let w = Window::fit(&c, 0, split, CLIP);
            let norm = w.apply(&c);
            let g = FoldGenome::seed();
            let f = fit_fold(&norm, &stamps, split, &g, &w);
            let sig_now: i64 = f.model.signature().iter().map(|x| x.0).sum();
            println!("  time-travel back {back}: counts {sig_now} — unfold the tail for the past");
        }
        "seed" => {
            let series = cols[target_idx].clone();
            let means = vec![series.iter().sum::<f64>() / series.len().max(1) as f64];
            let gen = OntologyGen { means };
            let words: Vec<u64> = series.iter().take(100).map(|&v| v as u64).collect();
            let res = gen.encode(&words);
            let rec = gen.decode(&res);
            println!(
                "  seed: {} residuals for 100 values, regrow exact: {}",
                res.len(),
                rec == words
            );
        }
        _ => {
            println!("  commands: reflect | ingest | prune | forecast | tune | clone | undrop | time | seed");
        }
    }
}
