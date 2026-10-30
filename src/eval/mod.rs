//! `fold-eval` — the ONE YAML-driven evaluation harness.
//!
//! Replaces the per-benchmark example sprawl with a single binary driven by a YAML config:
//!
//! ```yaml
//! # eval.yaml
//! model:
//!   type: countlm
//!   corpus: ./corpus.txt
//!   vocab: 8192
//!   order: 6
//!
//! benchmarks:
//!   - name: arc-easy
//!     kind: lm_eval_mc
//!     path: ./data/arc_easy.tsv
//!     limit: 200
//!
//!   - name: induction
//!     kind: synthetic
//!     generator: induction
//!     n: 100
//!     k: 6
//!
//!   - name: twohop
//!     kind: synthetic
//!     generator: twohop
//!     n: 100
//!     k: 6
//! ```
//!
//! Run: `cargo run --release -p modelfold --bin eval -- ./eval.yaml`
//!
//! YAML parses through `parse_surface(Surface::Yaml, …)` — the same B-face the ontology
//! ingest uses. No serde, no clap, no `serde_yaml`. The config IS a `SyntaxTerm`.
//!
//! To add a new benchmark: add a `Kind` variant, implement the scoring, done. No
//! recompile of callers — they just list the new `kind:` in their YAML.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use hashtrinity::codec::syntax::{
    parse_surface, render_surface, Atom, Surface, SyntaxError, SyntaxTerm,
};
use std::fmt::Write;

pub mod benchmarks;

/// A single benchmark's configuration, walked out of the `SyntaxTerm` YAML tree.
#[derive(Clone, Debug)]
pub struct BenchConfig {
    pub name: String,
    pub kind: String,
    /// Free-form string parameters keyed by name. Each benchmark kind reads the ones it needs.
    pub params: Vec<(String, String)>,
}

/// The model under test. A new kind = a new variant.
#[derive(Clone, Debug)]
pub enum ModelConfig {
    /// A `CountLM` trained from a text corpus — byte-LM via the count/freeze/merge fold.
    CountLM {
        corpus: String,
        vocab: usize,
        order: usize,
    },
    /// A `TokenLM` (BPE) trained from a text corpus.
    TokenLM {
        corpus: String,
        vocab: usize,
        order: usize,
        merges: usize,
    },
    /// A served model directory (the `servefold` engine). Exists for downstream runs.
    Served { path: String },
    /// Synthetic — no model, the benchmark supplies its own scorer (e.g., 2-hop composition).
    None,
}

impl ModelConfig {
    pub fn from_term(term: &SyntaxTerm) -> Result<Self, EvalError> {
        let m = term_as_map(term)?;
        let ty = term_as_str(field(&m, "type")?)?.to_string();
        match ty.as_str() {
            "countlm" => Ok(ModelConfig::CountLM {
                corpus: term_as_str(field(&m, "corpus")?)?.to_string(),
                vocab: term_as_usize(field(&m, "vocab")?)?,
                order: term_as_usize(field(&m, "order")?)?,
            }),
            "tokenlm" => Ok(ModelConfig::TokenLM {
                corpus: term_as_str(field(&m, "corpus")?)?.to_string(),
                vocab: term_as_usize(field(&m, "vocab")?)?,
                order: term_as_usize(field(&m, "order")?)?,
                merges: term_as_usize(field(&m, "merges")?).unwrap_or(8000),
            }),
            "served" => Ok(ModelConfig::Served {
                path: term_as_str(field(&m, "path")?)?.to_string(),
            }),
            "none" => Ok(ModelConfig::None),
            _ => Err(EvalError::Config(format!("unknown model type: {ty}"))),
        }
    }
}

/// Top-level YAML config.
#[derive(Clone, Debug)]
pub struct EvalConfig {
    pub model: ModelConfig,
    pub benchmarks: Vec<BenchConfig>,
}

impl EvalConfig {
    /// Parse from a YAML file path.
    pub fn from_yaml_file(path: &str) -> Result<Self, EvalError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| EvalError::Io(format!("read {path}: {e}")))?;
        Self::from_yaml(&text)
    }

    /// Parse from a YAML string. YAML → `SyntaxTerm` (the B face) → walked into `EvalConfig`.
    pub fn from_yaml(text: &str) -> Result<Self, EvalError> {
        let term = parse_surface(Surface::Yaml, text)
            .map_err(|e: SyntaxError| EvalError::Parse(format!("{e:?}")))?;
        Self::from_term(&term)
    }

    /// Walk a `SyntaxTerm` into the structured config.
    pub fn from_term(term: &SyntaxTerm) -> Result<Self, EvalError> {
        let top = term_as_map(term)?;
        let model = ModelConfig::from_term(field(&top, "model")?)?;
        let benchmarks_term = field(&top, "benchmarks")?;
        let bench_list = match benchmarks_term {
            SyntaxTerm::Fourth(items) => items,
            other => {
                return Err(EvalError::Config(format!(
                    "benchmarks must be a list, got {other:?}"
                )))
            }
        };
        let mut benchmarks = Vec::new();
        for bt in bench_list {
            let m = term_as_map(bt)?;
            let name = term_as_str(field(&m, "name")?)?.to_string();
            let kind = term_as_str(field(&m, "kind")?)?.to_string();
            // Free-form params — everything else as string k/v.
            let mut params = Vec::new();
            for (k, v) in &m {
                if k == "name" || k == "kind" {
                    continue;
                }
                if let Ok(s) = term_as_str(v) {
                    params.push((k.clone(), s.to_string()));
                } else if let Ok(n) = term_as_usize(v) {
                    params.push((k.clone(), n.to_string()));
                } else if let Ok(b) = term_as_bool(v) {
                    params.push((k.clone(), b.to_string()));
                }
            }
            benchmarks.push(BenchConfig { name, kind, params });
        }
        Ok(EvalConfig { model, benchmarks })
    }
}

/// One benchmark's results, in a uniform shape — every kind reports the same fields.
#[derive(Clone, Debug, Default)]
pub struct BenchResult {
    pub name: String,
    pub kind: String,
    pub n: usize,
    /// The primary score (accuracy, bits/tok, or whatever the benchmark defines as primary).
    pub primary: f64,
    /// Optional secondary scores (acc_norm, per-condition splits, etc.).
    pub extras: Vec<(String, f64)>,
    /// Free-form notes (timing, dataset path, anything diagnostic).
    pub notes: Vec<(String, String)>,
}

impl BenchResult {
    /// Render as a `SyntaxTerm::Bu` for `render_surface(Surface::Json, …)`.
    pub fn to_term(&self) -> SyntaxTerm {
        let mut entries: Vec<(String, SyntaxTerm)> = vec![
            ("name".into(), SyntaxTerm::B(Atom::Str(self.name.clone()))),
            ("kind".into(), SyntaxTerm::B(Atom::Str(self.kind.clone()))),
            ("n".into(), SyntaxTerm::B(Atom::Num(self.n.to_string()))),
            (
                "primary".into(),
                SyntaxTerm::B(Atom::Num(self.primary.to_string())),
            ),
        ];
        if !self.extras.is_empty() {
            let extras: Vec<SyntaxTerm> = self
                .extras
                .iter()
                .map(|(k, v)| {
                    SyntaxTerm::Bu(vec![(k.clone(), SyntaxTerm::B(Atom::Num(v.to_string())))])
                })
                .collect();
            entries.push(("extras".into(), SyntaxTerm::Fourth(extras)));
        }
        if !self.notes.is_empty() {
            let notes: Vec<SyntaxTerm> = self
                .notes
                .iter()
                .map(|(k, v)| {
                    SyntaxTerm::Bu(vec![(k.clone(), SyntaxTerm::B(Atom::Str(v.clone())))])
                })
                .collect();
            entries.push(("notes".into(), SyntaxTerm::Fourth(notes)));
        }
        SyntaxTerm::Bu(entries)
    }
}

/// The runtime error type — every fallible path in the harness returns `EvalError`.
#[derive(Debug)]
pub enum EvalError {
    Io(String),
    Parse(String),
    Config(String),
    Bench(String),
    Model(String),
}

impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvalError::Io(s) => write!(f, "io: {s}"),
            EvalError::Parse(s) => write!(f, "parse: {s}"),
            EvalError::Config(s) => write!(f, "config: {s}"),
            EvalError::Bench(s) => write!(f, "bench: {s}"),
            EvalError::Model(s) => write!(f, "model: {s}"),
        }
    }
}

impl std::error::Error for EvalError {}

// ── term-walker helpers (the B face → Rust) ────────────────────────────────────

fn term_as_map(term: &SyntaxTerm) -> Result<Vec<(String, SyntaxTerm)>, EvalError> {
    match term {
        SyntaxTerm::Bu(entries) => Ok(entries.clone()),
        other => Err(EvalError::Parse(format!("expected map, got {other:?}"))),
    }
}

fn term_as_str(term: &SyntaxTerm) -> Result<&str, EvalError> {
    match term {
        SyntaxTerm::B(Atom::Str(s)) => Ok(s.as_str()),
        SyntaxTerm::B(Atom::Num(n)) => Ok(n.as_str()),
        other => Err(EvalError::Parse(format!("expected string, got {other:?}"))),
    }
}

fn term_as_usize(term: &SyntaxTerm) -> Result<usize, EvalError> {
    let s = term_as_str(term)?;
    s.parse::<usize>()
        .map_err(|e| EvalError::Parse(format!("expected usize, got {s:?}: {e}")))
}

fn term_as_bool(term: &SyntaxTerm) -> Result<bool, EvalError> {
    match term {
        SyntaxTerm::B(Atom::Bool(b)) => Ok(*b),
        SyntaxTerm::B(Atom::Str(s)) => match s.as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            other => Err(EvalError::Parse(format!("expected bool, got {other}"))),
        },
        other => Err(EvalError::Parse(format!("expected bool, got {other:?}"))),
    }
}

fn field<'a>(map: &'a [(String, SyntaxTerm)], key: &str) -> Result<&'a SyntaxTerm, EvalError> {
    for (k, v) in map {
        if k == key {
            return Ok(v);
        }
    }
    Err(EvalError::Config(format!("missing required field: {key}")))
}

// ── report rendering ───────────────────────────────────────────────────────────

/// Render the full report (model + every benchmark) as a JSON string via the B face.
pub fn report_json(model: &ModelConfig, results: &[BenchResult]) -> String {
    let mut benches = Vec::new();
    for r in results {
        benches.push(r.to_term());
    }
    let report = SyntaxTerm::Bu(vec![
        (
            "model".into(),
            SyntaxTerm::B(Atom::Str(format!("{model:?}"))),
        ),
        ("benchmarks".into(), SyntaxTerm::Fourth(benches)),
    ]);
    render_surface(&report, Surface::Json)
}

/// Render a one-line-per-benchmark summary for the terminal.
pub fn report_table(model: &ModelConfig, results: &[BenchResult]) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "fold-eval · model = {model:?}");
    let _ = writeln!(
        s,
        "{:<24} {:<20} {:>8} {:>12}",
        "benchmark", "kind", "n", "primary"
    );
    let _ = writeln!(s, "{}", "-".repeat(68));
    for r in results {
        let _ = writeln!(
            s,
            "{:<24} {:<20} {:>8} {:>12.4}",
            r.name, r.kind, r.n, r.primary
        );
    }
    s
}
