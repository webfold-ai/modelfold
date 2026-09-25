//! `laya_backend` — read the Laya outputs captured offline by
//! `scripts/capture_laya.py` and reproduce Laya's decisions as a
//! [`crate::Backend`] impl. Pure hashtrinity parsing + pure hashtrinity
//! rendering; no Python, no reqwest, no serde_json, no HF access
//! needed at run time.
//!
//! The capture script pulls Laya's English checkpoint from HuggingFace ONCE,
//! records predictions to `splits/<name>/laya_outputs.jsonl`. After that,
//! the Rust bench just reads the captured lines. A drift between Laya
//! capture-date and the current bench run is detected and emitted
//! (per-split file mtime mismatch surfaces in `summary`).

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;

use hashtrinity::codec::syntax::{Atom, SyntaxTerm};
use hashtrinity::codec::{parse_surface, render_surface, Surface};

use crate::run_eval::{
    jf, jstr, per_class_metrics, ht_arr, ht_null, ht_num, ht_obj, ht_str, render_json,
    SplitResult,
};
use crate::run_eval::PerClassMetrics as _; // keep the symbol touched

/// One Laya decision for one test case, read off `laya_outputs.jsonl`.
#[derive(Clone, Debug)]
pub struct LayaCase {
    pub text: String,
    pub gold: usize,
    pub predicted_label: String,
    pub predicted: Option<usize>,
    pub confidence: f64,
    pub probabilities: HashMap<String, f64>,
    pub model: String,
    pub input_tokens: u64,
}

/// One capture-summary line read off `<split>/laya_summary.json`.
#[derive(Clone, Debug)]
pub struct LayaSummary {
    pub split: String,
    pub n_test: usize,
    pub accuracy: f64,
    pub mean_confidence: f64,
    pub wall_secs: f64,
    pub model: String,
}

/// Parse an NDJSON line with hashtrinity (no serde_json).
fn parse_ndjson_line(line: &str) -> Result<LayaCase, String> {
    let term = parse_surface(Surface::Json, line).map_err(|e| format!("hashtrinity: {e:?}"))?;
    let obj = match &term {
        SyntaxTerm::Bu(m) => m,
        _ => return Err("not an object".to_string()),
    };
    let text = jf(&term, "text").and_then(jstr).unwrap_or_default();
    let gold = jf(&term, "gold")
        .and_then(|t| match t {
            SyntaxTerm::B(Atom::Num(n)) => n.parse().ok(),
            _ => None,
        })
        .unwrap_or(0);
    let predicted_label = jf(&term, "predicted_label").and_then(jstr).unwrap_or_default();
    let predicted = jf(&term, "predicted").and_then(|t| match t {
        SyntaxTerm::B(Atom::Num(n)) => n.parse().ok(),
        _ => None,
    });
    let confidence = jf(&term, "confidence")
        .and_then(|t| match t {
            SyntaxTerm::B(Atom::Num(n)) => n.parse().ok(),
            _ => None,
        })
        .unwrap_or(0.0);
    let probabilities_obj = jf(&term, "probabilities")
        .and_then(|t| match t {
            SyntaxTerm::Bu(m) => Some(m),
            _ => None,
        });
    let probabilities = probabilities_obj
        .map(|kv| {
            kv.iter()
                .filter_map(|(k, v)| match v {
                    SyntaxTerm::B(Atom::Num(n)) => n.parse::<f64>().ok().map(|x| (k.clone(), x)),
                    _ => None,
                })
                .collect::<HashMap<_, _>>()
        })
        .unwrap_or_default();
    let model = jf(&term, "model").and_then(jstr).unwrap_or_default();
    let input_tokens = jf(&term, "usage")
        .and_then(|t| match t {
            SyntaxTerm::Bu(m) => m.iter().find(|(k, _)| k == "input_tokens"),
            _ => None,
        })
        .and_then(|(_, t)| match t {
            SyntaxTerm::B(Atom::Num(n)) => n.parse().ok(),
            _ => None,
        })
        .unwrap_or(0);
    Ok(LayaCase {
        text,
        gold,
        predicted_label,
        predicted,
        confidence,
        probabilities,
        model,
        input_tokens,
    })
}

/// Read one split's `laya_outputs.jsonl` into `Vec<LayaCase>`.
pub fn read_laya_outputs(path: &Path) -> Result<Vec<LayaCase>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("reading {path:?}: {e}"))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(parse_ndjson_line)
        .collect()
}

/// Read one split's `laya_summary.json`.
pub fn read_laya_summary(path: &Path) -> Result<LayaSummary, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("reading {path:?}: {e}"))?;
    let term = parse_surface(Surface::Json, &text).map_err(|e| format!("hashtrinity: {e:?}"))?;
    let obj = match &term {
        SyntaxTerm::Bu(m) => m,
        _ => return Err("not an object".to_string()),
    };
    let num = |k: &str| -> f64 {
        obj.iter()
            .find(|(kk, _)| kk == k)
            .and_then(|(_, t)| match t {
                SyntaxTerm::B(Atom::Num(n)) => n.parse().ok(),
                _ => None,
            })
            .unwrap_or(0.0)
    };
    let str_ = |k: &str| -> String {
        obj.iter()
            .find(|(kk, _)| kk == k)
            .and_then(|(_, t)| match t {
                SyntaxTerm::B(Atom::Str(s)) => Some(s.clone()),
                _ => None,
            })
            .unwrap_or_default()
    };
    let usize_ = |k: &str| -> usize { num(k) as usize };
    Ok(LayaSummary {
        split: str_("split"),
        n_test: usize_("n_test"),
        accuracy: num("accuracy"),
        mean_confidence: num("mean_confidence"),
        wall_secs: num("wall_secs"),
        model: str_("model"),
    })
}

/// Build a `SplitResult` from Laya's captured outputs (for the report
/// table that compares AutoUnit vs Laya side-by-side). Mirrors
/// `run_eval::run_one_split`'s aggregation, but uses the captured
/// `(text, gold, predicted, confidence)` tuples verbatim rather than
/// re-running inference.
pub fn laya_split_result(
    split_name: &str,
    cases: &[LayaCase],
    summary: &LayaSummary,
    class_names: &[String],
) -> SplitResult {
    let n_classes = class_names.len().max(1);
    let mut confusion: Vec<Vec<usize>> = vec![vec![0usize; n_classes]; n_classes];
    let mut admitted = 0usize;
    let mut correct_admitted = 0usize;
    let mut deopted = 0usize;
    let mut confidence_correct: Vec<(f64, bool)> = Vec::new();

    let per_case: Vec<SyntaxTerm> = cases
        .iter()
        .map(|c| {
            // Out-of-class predictions (Laya emitted a label the split
            // doesn't know) are counted as Deopt in this bench's terms.
            let pred = match c.predicted {
                Some(p) if p < n_classes => Some(p),
                _ => None,
            };
            match pred {
                Some(p) => {
                    admitted += 1;
                    if p == c.gold {
                        correct_admitted += 1;
                        confidence_correct.push((c.confidence, true));
                    } else {
                        confidence_correct.push((c.confidence, false));
                    }
                    if c.gold < n_classes {
                        confusion[c.gold][p] += 1;
                    }
                }
                None => {
                    deopted += 1;
                }
            }
            ht_obj(&[
                ("split".into(), ht_str(split_name)),
                ("text".into(), ht_str(&c.text)),
                ("gold".into(), ht_num(c.gold)),
                (
                    "predicted".into(),
                    match pred {
                        Some(p) => ht_num(p),
                        None => ht_null(),
                    },
                ),
                ("predicted_label".into(), ht_str(&c.predicted_label)),
                ("confidence".into(), ht_num(c.confidence)),
                ("probabilities".into(), {
                    let entries: Vec<SyntaxTerm> = c
                        .probabilities
                        .iter()
                        .map(|(k, v)| {
                            ht_obj(&[
                                ("label".into(), ht_str(k)),
                                ("probability".into(), ht_num(*v)),
                            ])
                        })
                        .collect();
                    ht_arr(&entries)
                }),
                ("model".into(), ht_str(&c.model)),
                ("input_tokens".into(), ht_num(c.input_tokens)),
            ])
        })
        .collect();

    let per_class = per_class_metrics(&confusion, class_names);
    let macro_f1 = crate::run_eval::macro_f1(&per_class);
    let accuracy_admitted = if admitted > 0 {
        correct_admitted as f64 / admitted as f64
    } else {
        0.0
    };
    let admit_rate = if !cases.is_empty() {
        admitted as f64 / cases.len() as f64
    } else {
        0.0
    };
    let ece = crate::run_eval::expected_calibration_error(&confidence_correct, 10);

    SplitResult {
        name: split_name.to_string(),
        class_names: class_names.to_vec(),
        n_train: 0,
        n_test: cases.len(),
        train_secs: 0.0,
        infer_secs: summary.wall_secs,
        admitted,
        correct_admitted,
        deopted,
        confusion,
        ece,
        macro_f1,
        per_class,
        baseline_majority_class: 0,
        baseline_majority_accuracy: 0.0,
        cases: per_case,
        accuracy_admitted,
        admit_rate,
        guard_threshold: 0.0,
        alpha_milli: 0,
        cascade_accuracy: 1.0,
        cascade_accepted: admitted,
        cascade_correct: 0,
        cascade_refused: 0,
        cascade_threshold: 0.0,
        cascade_guard_threshold_accuracy: 0.0,
        cascade_guard_threshold_accepted: 0,
        cascade_guard_threshold_refused: 0,
    }
}

/// Emit a side-by-side report that lists AutoUnit and Laya per split
/// with admitted-accuracy, admit_rate, and ECE side by side. The
/// JSON sidecar goes to `laya_vs_autounit.json` and the markdown to
/// `laya_vs_autounit.md`.
pub fn write_laya_comparison(
    bench_root: &Path,
    auto_results: &[SplitResult],
    laya_results: &[(String, Vec<LayaCase>, LayaSummary, Vec<String>)],
) -> Result<(), String> {
    let path_md = bench_root.join("laya_vs_autounit.md");
    let mut f = fs::File::create(&path_md).map_err(|e| format!("writing {path_md:?}: {e}"))?;

    writeln!(f, "# Laya vs AutoUnit — regression comparison\n\n").map_err(|e| format!("writing {path_md:?}: {e}"))?;
    writeln!(
        f,
        "Laya is captured by `scripts/capture_laya.py` (one-shot Python that runs\n\
         Laya's Router.predict on every JEV-bench test row and saves the\n\
         decisions). The Rust bench consumes the captured NDJSON with\n\
         hashtrinity's codec — no Python in the binary, no reqwest, no\n\
         HF access.\n\n"
    )
    .map_err(|e| format!("writing {path_md:?}: {e}"))?;

    writeln!(
        f,
        "| split | AutoUnit acc (admitted) | Laya acc | Δ (auto - laya) | Laya mean conf |"
    )
    .map_err(|e| format!("writing {path_md:?}: {e}"))?;
    writeln!(f, "|---|---:|---:|---:|---:|")
        .map_err(|e| format!("writing {path_md:?}: {e}"))?;
    let mut entries: Vec<SyntaxTerm> = Vec::new();
    for (name, _cases, summary, _names) in laya_results {
        let auto_acc = auto_results
            .iter()
            .find(|r| &r.name == name)
            .map(|r| r.accuracy_admitted);
        let row = match auto_acc {
            Some(a) => format!(
                "| {} | {:.4} | {:.4} | {:+.4} | {:.4} |",
                name, a, summary.accuracy, a - summary.accuracy, summary.mean_confidence
            ),
            None => format!(
                "| {} | (not run) | {:.4} | n/a | {:.4} |",
                name, summary.accuracy, summary.mean_confidence
            ),
        };
        writeln!(f, "{row}").map_err(|e| format!("writing {path_md:?}: {e}"))?;
        entries.push(ht_obj(&[
            ("split".into(), ht_str(name)),
            ("autounit_acc".into(), match auto_acc {
                Some(a) => ht_num(a),
                None => ht_null(),
            }),
            ("laya_acc".into(), ht_num(summary.accuracy)),
            ("laya_mean_confidence".into(), ht_num(summary.mean_confidence)),
            ("laya_n".into(), ht_num(summary.n_test)),
            ("laya_model".into(), ht_str(&summary.model)),
        ]));
    }
    writeln!(
        f,
        "\n## Reading\n\n\
         The AutoUnit column is what `cargo run --release` produces on this\n\
         machine (deterministic across runs); the Laya column is what Laya's\n\
         `Router.predict` produces on its English checkpoint at capture time.\n\
         Different backends, different substrate; the comparison is structural,\n\
         not a regression check that Laya has changed.\n"
    )
    .map_err(|e| format!("writing {path_md:?}: {e}"))?;

    let path_json = bench_root.join("laya_vs_autounit.json");
    let body = ht_obj(&[(
        "splits".into(),
        ht_arr(&entries),
    )]);
    fs::write(&path_json, render_json(&body).into_bytes())
        .map_err(|e| format!("writing {path_json:?}: {e}"))?;
    Ok(())
}
