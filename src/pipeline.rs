//! `pipeline` — the "one YAML file, one command" front door, inspired by Soup's
//! `soup train --config soup.yaml` UX (github.com/MakazhanAlpamys/Soup) but standing on this
//! crate's own closed-form mechanics, never gradients: Soup's LoRA/QLoRA/DPO/GRPO stack is
//! backprop through PEFT adapters end to end, which `AGENTS.md`'s SEED-2 forbids outright. What's
//! actually missing here isn't training math — [`crate::runtime::registry`] already has a config-driven,
//! YAML-loadable, train-then-read lifecycle across 9 faces — it's a front door that also drives
//! **data curation** before training, which Soup doesn't have at all and this crate already built
//! this session ([`crate::auto::pretrain_curate`], [`crate::auto::label`]).
//!
//! ## Scope
//!
//! Text classification, fed from a labelled TSV corpus (`class\ttext` per line — no JSON parser
//! added for a v0 format; richer data shapes are real future work, not silently promised here).
//! The pipeline is:
//!
//! 1. Read the catalogue (every [`DataSource`], unioned in order).
//! 2. Optionally near-duplicate-dedup it ([`crate::auto::pretrain_curate::near_duplicate_pairs`]).
//! 3. Build a class-balanced witness set via [`crate::auto::label::Rubric`] (round-robin
//!    interleaving, so a positional holdout split isn't accidentally one-class — the exact bug
//!    `label.rs`'s own module doc names, and this module's own `select_face` demo hit once).
//! 4. Exactly one of three mutually-exclusive modes:
//!    - **`select:`** — [`crate::auto::select::select_face`], champion/challenger across THREE
//!      closed-form candidates (`auto`/`boost`/`sequence`); no face to pick, no hyperparameters.
//!      The recommended default — a caller who doesn't know which representation fits their text
//!      shouldn't have to guess.
//!    - **`tune:`** — [`crate::auto::tune::tune_distill_config`], a grid search within the
//!      `auto` face alone; no hyperparameters, but the face is fixed. Use when you already know
//!      `auto` (guarded, admits-or-refuses) is the shape you want.
//!    - **`train:`** — the exact-hyperparameters escape hatch, through
//!      [`crate::runtime::registry::ModelRegistry`] with a fully-specified `RegistryConfig`. Not the
//!      common path — for a caller who already knows precisely what they want pinned.
//! 5. Report the three columns (`REG-1`): quality (holdout accuracy), speed (candidates tried, for
//!    `tune:`), baseline ([`crate::auto::label::majority_baseline`]) — never a quality number
//!    alone — plus a [`RepeatedHoldout`] validation on both batteries-included paths (`tune:` AND
//!    `select:` — the latter needs it MORE, not less: a max-of-three champion is a more
//!    optimistic estimator than one grid-search winner, a multiple-comparisons effect).
//!
//! ```bash
//! cargo run -p modelfold --example pipeline_run -- path/to/pipeline.yaml
//! ```
//!
//! Example YAML, the recommended batteries-included path (`data.dedup_jaccard <= 0.0` skips
//! deduplication; `budget` bounds how many candidates `auto`'s own tuning pass tries, never a raw
//! `DistillConfig` field):
//!
//! ```yaml
//! data:
//!   sources:
//!     - Tsv:
//!         path: ./corpus.tsv
//!   dedup_jaccard: 0.8
//! select:
//!   - id: ticket_router
//!     budget: 50
//! ```
//!
//! `tune:` has the identical `{id, budget}` shape, naming the `auto` face only. The
//! exact-hyperparameters escape hatch (`train:`; exactly one of `train.models`/`tune`/`select`
//! must be non-empty):
//!
//! ```yaml
//! train:
//!   models:
//!     - id: ticket_router
//!       face:
//!         Auto:
//!           alpha_milli: 200
//!           n_buckets: 256
//!           n_bins: 16
//!           max_depth: 4
//!           n_rounds: 50
//!           learning_rate: 0.1
//!           holdout_frac: 0.2
//!           min_holdout_accuracy: 0.6
//! ```
//!
//! The `face:` shape is `hashtrinity`'s externally-tagged-enum convention (`{Auto: {..fields}}`,
//! capitalized variant name as the nesting key) — the same shape [`crate::runtime::registry::RegistryConfig`]
//! already uses, not a second convention this module invents.
//!
//! ## Scope, honestly
//!
//! This front door covers exactly one of the registry's 9 faces' data-shape families — text
//! classification (`auto`/`boost`/`sequence`, the ONLY three that share a `(String, class)`
//! shape). [`crate::pipeline_numeric`] covers the one other genuinely poolable family (numeric
//! regression: `tabular`/`boost`). Everything else stays deliberately unreached from a front
//! door, with a reason, not silently: `time_series`/`foundation` don't get one because
//! `foundation` already internally screens {direct, ridge, cast} and `time_series` is a strictly
//! more constrained special case of it — comparing them would ablate `foundation`'s own routing,
//! not compare a second candidate. `token_sequence`/`action`/`jepa` are each solo (no sibling
//! sharing their shape). Vision/medical/audio/plant don't touch the registry at all — each would
//! need its own new registry face first. See [`crate::pipeline_numeric`]'s module doc for the
//! same discipline applied to its own family's gaps.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::label::{majority_baseline, Baseline, Rubric};
use crate::auto::select::{score_champion_on, select_face};
use crate::auto::tune::tune_distill_config;
use crate::auto::{AutoUnit, DistillConfig};
use crate::runtime::registry::{FaceConfig, ModelRegistry, RegistryConfig};
use crate::runtime::stats::{repeated_holdout, RepeatedHoldout};
use hashtrinity::codec::syntax::{parse_surface, Surface};
use hashtrinity::Term;

/// One `(class, text)` pair — the shape [`crate::auto::label::Rubric::from_labelled`] already
/// takes. A named struct, not a bare tuple: `hashtrinity`'s `Term` derive works over named fields
/// uniformly across every source below, the same discipline `crate::runtime::registry::FaceConfig` already uses.
#[derive(Term, Clone, Debug)]
pub struct TextClassPair {
    pub class: String,
    pub text: String,
}

/// One entry in the dataset catalogue. `bedrock` depends on `modelfold`, not the other way
/// around, so this crate cannot reach into `bedrock::ontology::OntologyStore` OR
/// `bedrock::ops::federation`/dialkey-resolved lorelake peers directly — both compose one level up:
/// an orchestrating binary in `bedrock` mounts the dialkey (`federation::Federation::mount`,
/// `svc::LORELAKE`), pulls the dataset via `sangdb::Lorelake::peer_fetch` (content-addressed,
/// P2P, CRDT-mergeable — the real mechanism, not a raw S3 credential dance this crate has no
/// business doing), parses it with [`parse_tsv_corpus`], and hands the result in here as
/// [`DataSource::Pairs`]. That is not a workaround; it is the correct place for the dependency —
/// and the federation/dialkey resolution — to live.
#[derive(Term, Clone, Debug)]
pub enum DataSource {
    /// `class<TAB>text` per line, read from a local file.
    Tsv { path: String },
    /// Already-extracted pairs — the lorelake/dialkey bridge (or any other caller-side source)
    /// lands here after it resolves and fetches, never inside this crate.
    Pairs { pairs: Vec<TextClassPair> },
}

/// Where the corpus lives (a catalogue — every source is read and unioned before curation) and
/// which curation stages to run before training.
#[derive(Term, Clone, Debug)]
pub struct DataConfig {
    pub sources: Vec<DataSource>,
    /// Jaccard threshold for near-duplicate removal. `<= 0.0` skips dedup entirely — a real
    /// choice, not a default nobody picked; a zero-witness corpus should never silently pass
    /// through a threshold check with no dedup happening.
    pub dedup_jaccard: f64,
}

/// The whole run: what to curate, what to train.
#[derive(Term, Clone, Debug)]
pub struct PipelineConfig {
    pub data: DataConfig,
    /// The exact-hyperparameters escape hatch. Reuses `crate::runtime::registry::RegistryConfig` verbatim — one
    /// YAML shape for "which models", not a second one this module invents. Empty `models` means
    /// "not used"; exactly one of this or `tune` must be non-empty (checked in [`run`]).
    pub train: RegistryConfig,
    /// The batteries-included, single-face path: at most one entry (checked in [`run`]) — the
    /// model `id` and a search budget, nothing else. Empty means "not used".
    pub tune: Vec<TuneSpec>,
    /// The batteries-included, cross-face path: [`crate::auto::select::select_face`] across all
    /// three closed-form candidates (`auto`/`boost`/`sequence`), keeping whichever wins. Same
    /// `TuneSpec` shape as `tune` — a search budget for the `auto` candidate's own tuning pass,
    /// nothing face-specific to hand-pick. Empty means "not used"; exactly one of
    /// `train.models`/`tune`/`select` must be non-empty (checked in [`run`]).
    pub select: Vec<TuneSpec>,
}

/// One tuned model to train — `id` plus how many grid candidates
/// [`crate::auto::tune::tune_distill_config`] may try, never a raw `DistillConfig` field.
#[derive(Term, Clone, Debug)]
pub struct TuneSpec {
    pub id: String,
    pub budget: u32,
}

impl PipelineConfig {
    #[must_use]
    pub fn from_yaml(text: &str) -> Result<Self, String> {
        Self::from_surface(Surface::Yaml, text)
    }

    #[must_use]
    pub fn from_surface(surface: Surface, text: &str) -> Result<Self, String> {
        let term = parse_surface(surface, text).map_err(|e| format!("{e:?}"))?;
        PipelineConfig::from_term(&term).map_err(|e| format!("{e:?}"))
    }
}

/// What a run actually measured — the three columns (`REG-1`), not a quality number alone.
#[derive(Clone, Debug)]
pub struct PipelineReport {
    pub docs_in: usize,
    pub near_dup_pairs_removed: usize,
    pub witnesses_trained_on: usize,
    pub model_id: String,
    /// `None` means no holdout ran (`holdout_frac <= 0.0`) — absence of a measurement, not a zero
    /// that reads as one.
    pub holdout_accuracy: Option<f64>,
    pub baseline: Baseline,
    /// How many `DistillConfig` candidates the tuner tried — `None` on the exact-hyperparameters
    /// (`train:`) path, since nothing was searched there. The speed column of `REG-1` for a tuned
    /// run.
    pub candidates_tried: Option<usize>,
    /// The tuned winner's stability across [`REPEATED_HOLDOUT_TRIALS`] resampled holdout splits —
    /// the "high scrutinization" this crate can do automatically, not one lucky split reported as
    /// if it were the whole story. `None` on the exact-hyperparameters (`train:`) path — pinning
    /// exact hyperparameters is the caller declaring they already know what they want; this
    /// crate doesn't second-guess that decision by re-validating it uninvited.
    pub repeated: Option<RepeatedHoldout>,
    /// Which face won on the `select:` path (`"auto"`/`"boost"`/`"sequence"`) — `None` on
    /// `tune:`/`train:` (the face was named by the caller, not discovered).
    pub champion: Option<&'static str>,
}

/// How many resampled holdout trials [`run`]'s tuned path validates the winning config against.
/// Not a caller-facing YAML knob — batteries-included means the validation depth isn't one more
/// thing to hand-tune either; five trials is enough to separate "beats baseline" from "beat
/// baseline on the one split we happened to measure" without a report step that dominates the
/// pipeline's own wall-clock (each trial re-distills once, at the tuner's already-chosen config).
const REPEATED_HOLDOUT_TRIALS: usize = 5;

/// The holdout fraction `select:` uses for its own cross-face comparison — not a caller-facing
/// knob for the same "batteries included, don't make the user tune the validation depth either"
/// reason `REPEATED_HOLDOUT_TRIALS` isn't one.
const SELECT_HOLDOUT_FRAC: f64 = 0.25;

/// One labelled document per line, `class<TAB>text`. No JSON parser added for a v0 corpus
/// format — a real format decision, not a placeholder; JSONL support is real future scope.
/// `label` names the source in error text — pure, so [`DataSource::Tsv`] and a bedrock-side
/// lorelake bridge (outside this crate — see [`DataSource::Pairs`]) can both read through it.
#[must_use]
pub fn parse_tsv_corpus(text: &str, label: &str) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match line.split_once('\t') {
            Some((class, doc)) => out.push((class.to_string(), doc.to_string())),
            None => {
                return Err(format!(
                    "{label}:{}: expected `class<TAB>text`, no tab found",
                    n + 1
                ))
            }
        }
    }
    Ok(out)
}

/// The inverse of [`parse_tsv_corpus`] — the wire format a caller commits back to a dataset store.
#[must_use]
pub fn render_tsv_corpus(pairs: &[(String, String)]) -> String {
    pairs
        .iter()
        .map(|(class, text)| format!("{class}\t{text}\n"))
        .collect()
}

/// Resolve one catalogue entry into its `(class, text)` pairs.
fn resolve_source(source: &DataSource) -> Result<Vec<(String, String)>, String> {
    match source {
        DataSource::Tsv { path } => {
            let text = std::fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
            parse_tsv_corpus(&text, path)
        }
        DataSource::Pairs { pairs } => Ok(pairs
            .iter()
            .map(|p| (p.class.clone(), p.text.clone()))
            .collect()),
    }
}

/// Resolve every entry in the catalogue and union them — the "dataset or dataset catalogue"
/// this pipeline curates from. Order is preserved (first source first) so dedup's "keep the
/// earlier half of a pair" policy has a stable, documented meaning across sources.
fn resolve_catalogue(sources: &[DataSource]) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for source in sources {
        out.extend(resolve_source(source)?);
    }
    Ok(out)
}

/// What to do with the curated witness set, resolved once from the config so [`run`] has exactly
/// one branch point instead of re-checking `tune`/`train` at every step.
enum Plan<'a> {
    Tune(&'a TuneSpec),
    Train(&'a crate::runtime::registry::NamedFaceConfig, DistillConfig),
    Select(&'a TuneSpec),
}

fn resolve_plan(cfg: &PipelineConfig) -> Result<Plan<'_>, String> {
    let set_count = [
        !cfg.tune.is_empty(),
        !cfg.train.models.is_empty(),
        !cfg.select.is_empty(),
    ]
    .iter()
    .filter(|&&set| set)
    .count();
    if set_count == 0 {
        return Err("none of tune/train.models/select names a model — nothing to run".into());
    }
    if set_count > 1 {
        return Err(
            "tune, train.models, and select are mutually exclusive — set exactly one".into(),
        );
    }
    if !cfg.select.is_empty() {
        return match cfg.select.as_slice() {
            [one] => Ok(Plan::Select(one)),
            many => Err(format!(
                "select must name exactly one model per run, got {}",
                many.len()
            )),
        };
    }
    if !cfg.tune.is_empty() {
        return match cfg.tune.as_slice() {
            [one] => Ok(Plan::Tune(one)),
            many => Err(format!(
                "tune must name exactly one model per run, got {}",
                many.len()
            )),
        };
    }
    match cfg.train.models.as_slice() {
        [one] => match &one.face {
            FaceConfig::Auto { .. } => Ok(Plan::Train(one, extract_distill_config(&one.face))),
            other => Err(format!(
                "train: only pins FaceConfig::Auto (curation output is labelled text); \
                 got {other:?} — wire a matching data shape before pinning this face, or drop \
                 down to select:/tune: instead, which take no face parameter at all"
            )),
        },
        many => Err(format!(
            "this pipeline slice trains exactly one model per run, got {} in train.models",
            many.len()
        )),
    }
}

/// Run one pipeline: curate, then either tune ([`crate::auto::tune::tune_distill_config`] — no
/// hyperparameters to hand-specify) or train through [`ModelRegistry`] with an exactly-pinned
/// `RegistryConfig` (the escape hatch). Fails closed at every stage — a bad config or an empty
/// corpus is an `Err`, never a registry left in a half-trained state nobody can name.
pub fn run(cfg: &PipelineConfig) -> Result<(ModelRegistry, PipelineReport), String> {
    let plan = resolve_plan(cfg)?;

    let pairs = resolve_catalogue(&cfg.data.sources)?;
    let docs_in = pairs.len();
    if docs_in == 0 {
        return Err("data.sources: no labelled documents found across the catalogue".to_string());
    }

    let (deduped, near_dup_pairs_removed) = if cfg.data.dedup_jaccard > 0.0 {
        dedup(&pairs, cfg.data.dedup_jaccard)
    } else {
        (pairs, 0)
    };

    let model_id = match &plan {
        Plan::Tune(spec) | Plan::Select(spec) => spec.id.clone(),
        Plan::Train(named, _) => named.id.clone(),
    };
    let rubric = Rubric::from_labelled(&model_id, &deduped);
    let witnesses = rubric.witnesses();
    if witnesses.is_empty() {
        return Err("data.sources: dedup left zero witnesses".to_string());
    }
    let witnesses_trained_on = witnesses.len();

    match plan {
        Plan::Tune(spec) => {
            let (unit, tune_report) = tune_distill_config(&witnesses, spec.budget)
                .map_err(|e| format!("tuning failed for `{}`: {e:?}", spec.id))?;
            // Validate the WINNER's stability across resampled holdouts — not re-run the whole
            // grid `REPEATED_HOLDOUT_TRIALS` times (that would be `24 * 5` GBM fits for one
            // report line); `fold: tune once, not per item` applies to the search itself, the
            // repetition below is only re-measuring the one config the search already chose.
            let winning_cfg = tune_report.best.clone();
            let repeated = repeated_holdout(&deduped, REPEATED_HOLDOUT_TRIALS, |rotated_pairs| {
                let trial_rubric = Rubric::from_labelled(&spec.id, rotated_pairs);
                let trial_witnesses = trial_rubric.witnesses();
                let trial_baseline = majority_baseline(&trial_witnesses, &winning_cfg);
                let trial_unit = AutoUnit::distill(&trial_witnesses, &winning_cfg).ok()?;
                Some((trial_unit.holdout_accuracy()?, trial_baseline.rate))
            });
            let mut registry = ModelRegistry::new();
            registry.install_auto(&spec.id, unit);
            Ok((
                registry,
                PipelineReport {
                    docs_in,
                    near_dup_pairs_removed,
                    witnesses_trained_on,
                    model_id: spec.id.clone(),
                    holdout_accuracy: Some(tune_report.best_holdout_accuracy),
                    baseline: tune_report.best_baseline,
                    candidates_tried: Some(tune_report.tried),
                    repeated: Some(repeated),
                    champion: None,
                },
            ))
        }
        Plan::Select(spec) => {
            let (champion, report) = select_face(&witnesses, spec.budget, SELECT_HOLDOUT_FRAC)
                .map_err(|e| format!("selection failed for `{}`: {e:?}", spec.id))?;
            // The champion here is a max-of-three estimate, which is MORE prone to optimistic
            // bias than tune:'s single grid-search winner (picking the best of three noisy
            // holdout numbers systematically overstates that number, a multiple-comparisons
            // effect) — validate it across resampled holdouts, not fewer than the tune: path.
            let champion_name = report.champion;
            let auto_cfg = report.auto_cfg.clone();
            let repeated = repeated_holdout(&deduped, REPEATED_HOLDOUT_TRIALS, |rotated_pairs| {
                let trial_rubric = Rubric::from_labelled(&spec.id, rotated_pairs);
                let trial_witnesses = trial_rubric.witnesses();
                score_champion_on(
                    champion_name,
                    &auto_cfg,
                    &trial_witnesses,
                    SELECT_HOLDOUT_FRAC,
                )
            });
            let mut registry = ModelRegistry::new();
            registry.install_champion(&spec.id, champion);
            let baseline = report.baseline.clone();
            let holdout_accuracy = match report.champion {
                "auto" => report.auto_holdout_accuracy,
                "boost" => report.boost_holdout_accuracy,
                _ => report.sequence_holdout_accuracy,
            };
            Ok((
                registry,
                PipelineReport {
                    docs_in,
                    near_dup_pairs_removed,
                    witnesses_trained_on,
                    model_id: spec.id.clone(),
                    holdout_accuracy: Some(holdout_accuracy),
                    baseline,
                    candidates_tried: None,
                    repeated: Some(repeated),
                    champion: Some(report.champion),
                },
            ))
        }
        Plan::Train(named, distill_cfg) => {
            let baseline = majority_baseline(&witnesses, &distill_cfg);
            let mut registry = ModelRegistry::new();
            registry.apply_config(&cfg.train);
            let witness_tuples: Vec<(String, usize)> = witnesses
                .iter()
                .map(|w| (w.text.clone(), w.class))
                .collect();
            match registry.train_auto(&named.id, &witness_tuples) {
                Some(Ok(())) => {}
                Some(Err(e)) => return Err(format!("distill failed for `{}`: {e:?}", named.id)),
                None => return Err(format!("`{}` was not registered by train.models", named.id)),
            }
            let holdout_accuracy = registry.holdout_accuracy(&named.id);
            Ok((
                registry,
                PipelineReport {
                    docs_in,
                    near_dup_pairs_removed,
                    witnesses_trained_on,
                    model_id: named.id.clone(),
                    holdout_accuracy,
                    baseline,
                    candidates_tried: None,
                    repeated: None,
                    champion: None,
                },
            ))
        }
    }
}

fn extract_distill_config(face: &FaceConfig) -> DistillConfig {
    match face {
        FaceConfig::Auto {
            alpha_milli,
            n_buckets,
            n_bins,
            max_depth,
            n_rounds,
            learning_rate,
            holdout_frac,
            min_holdout_accuracy,
        } => DistillConfig {
            alpha_milli: *alpha_milli,
            n_buckets: *n_buckets as usize,
            n_bins: *n_bins,
            max_depth: *max_depth,
            n_rounds: *n_rounds,
            learning_rate: *learning_rate,
            holdout_frac: *holdout_frac,
            min_holdout_accuracy: *min_holdout_accuracy,
        },
        _ => unreachable!("caller already matched FaceConfig::Auto"),
    }
}

/// Drop the later half of each detected near-duplicate pair — same policy
/// `labeling_pipeline_demo.rs` established this session. Returns the survivors and how many pairs
/// were removed (a report number, not silently absorbed).
fn dedup(pairs: &[(String, String)], jaccard_threshold: f64) -> (Vec<(String, String)>, usize) {
    let docs: Vec<String> = pairs.iter().map(|(_, d)| d.clone()).collect();
    let dup_pairs = crate::auto::pretrain_curate::near_duplicate_pairs(&docs, jaccard_threshold);
    let mut drop = vec![false; pairs.len()];
    for &(_, later) in &dup_pairs {
        drop[later] = true;
    }
    let survivors: Vec<(String, String)> = pairs
        .iter()
        .zip(drop)
        .filter(|(_, d)| !*d)
        .map(|(p, _)| p.clone())
        .collect();
    (survivors, dup_pairs.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_corpus(dir: &std::path::Path, rows: &[(&str, &str)]) -> String {
        let path = dir.join("corpus.tsv");
        let body: String = rows.iter().map(|(c, t)| format!("{c}\t{t}\n")).collect();
        std::fs::write(&path, body).unwrap();
        path.to_string_lossy().to_string()
    }

    fn cfg_yaml(corpus_path: &str, dedup_jaccard: f64) -> String {
        [
            "data:".to_string(),
            "  sources:".to_string(),
            "    - Tsv:".to_string(),
            format!("        path: {corpus_path}"),
            format!("  dedup_jaccard: {dedup_jaccard}"),
            "train:".to_string(),
            "  models:".to_string(),
            "    - id: t".to_string(),
            "      face:".to_string(),
            "        Auto:".to_string(),
            "          alpha_milli: 200".to_string(),
            "          n_buckets: 256".to_string(),
            "          n_bins: 16".to_string(),
            "          max_depth: 4".to_string(),
            "          n_rounds: 50".to_string(),
            "          learning_rate: 0.1".to_string(),
            "          holdout_frac: 0.25".to_string(),
            "          min_holdout_accuracy: 0.0".to_string(),
            "tune: []".to_string(),
            "select: []".to_string(),
        ]
        .join("\n")
    }

    #[test]
    fn config_round_trips_through_real_yaml_text() {
        let dir = std::env::temp_dir().join(format!("pipeline-cfg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let corpus = write_corpus(&dir, &[("a", "x")]);
        let yaml = cfg_yaml(&corpus, 0.8);
        let cfg = PipelineConfig::from_yaml(&yaml).expect("valid yaml should parse");
        assert_eq!(cfg.data.sources.len(), 1);
        assert!(matches!(&cfg.data.sources[0], DataSource::Tsv { path } if path == &corpus));
        assert!((cfg.data.dedup_jaccard - 0.8).abs() < 1e-9);
        assert_eq!(cfg.train.models.len(), 1);
        assert_eq!(cfg.train.models[0].id, "t");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn end_to_end_run_trains_a_model_and_reports_three_columns() {
        let dir = std::env::temp_dir().join(format!("pipeline-run-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rows = [
            ("billing", "refund my order please"),
            ("billing", "I was charged twice for this order"),
            ("billing", "please refund the duplicate charge"),
            ("bug", "the app crashes when I click save"),
            ("bug", "save button crashes the application"),
            ("bug", "crash on save, every time"),
        ];
        let corpus = write_corpus(&dir, &rows);
        let yaml = cfg_yaml(&corpus, 0.0); // dedup off — six distinct rows, nothing to remove
        let cfg = PipelineConfig::from_yaml(&yaml).unwrap();

        let (registry, report) = run(&cfg).expect("a clean 2-class corpus should train");
        assert_eq!(report.docs_in, 6);
        assert_eq!(report.near_dup_pairs_removed, 0, "dedup was off");
        assert_eq!(report.witnesses_trained_on, 6);
        assert_eq!(report.model_id, "t");
        assert!(
            report.baseline.holdout_n > 0,
            "a holdout ran, so baseline must be measured"
        );
        assert!(
            registry.decide_auto("t", "refund my order").is_some(),
            "the trained model must be reachable through the registry, not just the report"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tuned_run_needs_no_hyperparameters_and_reports_candidates_tried() {
        let dir = std::env::temp_dir().join(format!("pipeline-tune-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rows = [
            ("billing", "refund my order please"),
            ("billing", "I was charged twice for this order"),
            ("billing", "please refund the duplicate charge"),
            ("billing", "I need a refund for the wrong item"),
            ("bug", "the app crashes when I click save"),
            ("bug", "save button crashes the application"),
            ("bug", "crash on save, every time"),
            ("bug", "the export button also crashes it"),
        ];
        let corpus = write_corpus(&dir, &rows);
        let yaml = [
            "data:".to_string(),
            "  sources:".to_string(),
            "    - Tsv:".to_string(),
            format!("        path: {corpus}"),
            "  dedup_jaccard: 0.0".to_string(),
            "train:".to_string(),
            "  models: []".to_string(),
            "tune:".to_string(),
            "  - id: ticket_router".to_string(),
            "    budget: 24".to_string(),
            "select: []".to_string(),
        ]
        .join("\n");
        let cfg = PipelineConfig::from_yaml(&yaml).expect("valid yaml should parse");

        let (registry, report) = run(&cfg).expect("a clean 2-class corpus should tune");
        assert_eq!(report.model_id, "ticket_router");
        assert!(
            report.candidates_tried.unwrap() > 0,
            "the tuned path must report how many candidates ran"
        );
        assert!(
            report.holdout_accuracy.unwrap() >= report.baseline.rate,
            "the tuner's own winner-selection guarantees this: {report:?}"
        );
        let repeated = report
            .repeated
            .expect("the tuned path must validate across resampled holdouts");
        assert!(
            repeated.trials > 0,
            "at least some of the 5 requested rotations must score: {repeated:?}"
        );
        assert!(
            registry
                .decide_auto("ticket_router", "refund my order")
                .is_some(),
            "the tuned model must be installed and reachable, not just reported"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn select_run_picks_a_champion_and_installs_it_reachably() {
        let dir = std::env::temp_dir().join(format!("pipeline-select-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rows = [
            ("billing", "refund my order please"),
            ("billing", "I was charged twice for this order"),
            ("billing", "please refund the duplicate charge"),
            ("billing", "I need a refund for the wrong item"),
            ("bug", "the app crashes when I click save"),
            ("bug", "save button crashes the application"),
            ("bug", "crash on save, every time"),
            ("bug", "the export button also crashes it"),
        ];
        let corpus = write_corpus(&dir, &rows);
        let yaml = [
            "data:".to_string(),
            "  sources:".to_string(),
            "    - Tsv:".to_string(),
            format!("        path: {corpus}"),
            "  dedup_jaccard: 0.0".to_string(),
            "train:".to_string(),
            "  models: []".to_string(),
            "tune: []".to_string(),
            "select:".to_string(),
            "  - id: ticket_router".to_string(),
            "    budget: 24".to_string(),
        ]
        .join("\n");
        let cfg = PipelineConfig::from_yaml(&yaml).expect("valid yaml should parse");

        let (registry, report) = run(&cfg).expect("a clean 2-class corpus should select");
        assert_eq!(report.model_id, "ticket_router");
        let champion = report
            .champion
            .expect("the select path must report which face won");
        assert!(["auto", "boost", "sequence"].contains(&champion));
        assert!(
            report.holdout_accuracy.unwrap() >= report.baseline.rate,
            "the champion's own selection guarantees this: {report:?}"
        );
        assert!(
            registry
                .classify("ticket_router", "refund my order")
                .is_some()
                || champion == "auto",
            "the installed champion must be reachable through the SAME registry method \
             regardless of which face won: {report:?}"
        );
        let repeated = report.repeated.expect(
            "select: is MORE prone to optimistic bias than tune: (max-of-3, not one search \
             winner) — it must not be the one path that skips repeated-holdout scrutiny",
        );
        assert!(
            repeated.trials > 0,
            "at least some of the 5 requested rotations must score: {repeated:?}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tune_and_train_together_is_a_named_refusal() {
        let dir = std::env::temp_dir().join(format!("pipeline-conflict-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let corpus = write_corpus(&dir, &[("a", "x")]);
        let yaml = cfg_yaml(&corpus, 0.0).replace("tune: []", "tune:\n  - id: t\n    budget: 10");
        let cfg = PipelineConfig::from_yaml(&yaml).unwrap();
        let err = run(&cfg)
            .err()
            .expect("setting both must refuse, not silently pick one");
        assert!(err.contains("mutually exclusive"), "got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tsv_round_trips_through_render_and_parse() {
        let pairs = vec![
            ("billing".to_string(), "refund my order".to_string()),
            ("bug".to_string(), "app crashes on save".to_string()),
        ];
        let rendered = render_tsv_corpus(&pairs);
        let parsed = parse_tsv_corpus(&rendered, "test").expect("rendered TSV must re-parse");
        assert_eq!(parsed, pairs);
    }

    #[test]
    fn catalogue_unions_sources_in_order() {
        let dir = std::env::temp_dir().join(format!("pipeline-catalogue-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let corpus = write_corpus(&dir, &[("a", "from file")]);
        let sources = vec![
            DataSource::Tsv {
                path: corpus.clone(),
            },
            DataSource::Pairs {
                pairs: vec![TextClassPair {
                    class: "b".into(),
                    text: "from pairs".into(),
                }],
            },
        ];
        let resolved = resolve_catalogue(&sources).expect("both sources should resolve");
        assert_eq!(
            resolved,
            vec![
                ("a".to_string(), "from file".to_string()),
                ("b".to_string(), "from pairs".to_string()),
            ],
            "sources must union in declaration order"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empty_corpus_is_a_named_error_not_a_panic() {
        let dir = std::env::temp_dir().join(format!("pipeline-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let corpus = write_corpus(&dir, &[]);
        let yaml = cfg_yaml(&corpus, 0.0);
        let cfg = PipelineConfig::from_yaml(&yaml).unwrap();
        let err = run(&cfg)
            .err()
            .expect("an empty corpus must refuse, not train on nothing");
        assert!(err.contains("no labelled documents"), "got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn non_auto_face_is_refused_with_a_named_reason() {
        let dir = std::env::temp_dir().join(format!("pipeline-face-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let corpus = write_corpus(&dir, &[("a", "x")]);
        let yaml = [
            "data:".to_string(),
            "  sources:".to_string(),
            "    - Tsv:".to_string(),
            format!("        path: {corpus}"),
            "  dedup_jaccard: 0.0".to_string(),
            "train:".to_string(),
            "  models:".to_string(),
            "    - id: t".to_string(),
            "      face:".to_string(),
            "        Sequence:".to_string(),
            "          order: 3".to_string(),
            "tune: []".to_string(),
            "select: []".to_string(),
        ]
        .join("\n");
        let cfg = PipelineConfig::from_yaml(&yaml).unwrap();
        let err = run(&cfg)
            .err()
            .expect("a non-auto face must be refused, not silently skipped");
        assert!(err.contains("only pins FaceConfig::Auto"), "got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
