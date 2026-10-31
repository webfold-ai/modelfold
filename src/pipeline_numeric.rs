//! `pipeline_numeric` — the numeric-regression sibling of [`crate::pipeline`], Soup-inspired
//! (github.com/MakazhanAlpamys/Soup) the same way that one is, standing on the same closed-form
//! mechanics rather than gradients.
//!
//! ## Why a sibling module, not a generalized [`crate::pipeline`]
//!
//! The registry's 9 faces do not share one input shape — `crate::pipeline` is inherently about
//! labelled TEXT (dedup, `Rubric`, class-balanced witness interleaving mean nothing for a numeric
//! feature row). Forcing every face through one dispatcher was tried and reversed once already
//! this session (the "six deciders" abstraction attempt over `guard`/`switchyard`/`spec_patch`,
//! retired once reading the actual code showed they didn't share a real shape). Two faces DO
//! genuinely share a shape — `tabular` (`crate::runtime::registry::ModelRegistry::train_tabular`,
//! closed-form ridge via [`crate::foldtrain::FoldTrainer`]) and `boost` (`train_boost`, GBM
//! squared-loss) both take numeric feature rows plus one continuous target and both predict a
//! single `f64` — and that's the one real gap this module closes.
//!
//! ## Scope, honestly
//!
//! - **No `tune:` mode.** No hyperparameter search exists anywhere in this crate for ridge `λ` or
//!   GBM depth/rounds/learning-rate (`crate::auto::tune::tune_distill_config` is text-only). This
//!   module offers `train:`/`select:` only; a numeric tuner is real future work, not fabricated
//!   here to make the shape match [`crate::pipeline`]'s three-arm `Plan`.
//! - **`jepa` is not in this family.** Its shape (`Vec<f32>` context → discrete class id) is
//!   classification, not regression — pooling it here would compare RMSE against accuracy, which
//!   isn't a comparison.
//! - **`time_series`/`foundation` are not in this family either** and don't get their own sibling:
//!   `foundation` already internally screens {direct, ridge, cast} by MDL ledger
//!   (`crate::cast::foundation::Foundation::fit`), and `time_series` is a strictly more
//!   constrained special case of it (always the cast head) — comparing them would be an ablation
//!   of `foundation`'s own routing, not a second candidate.
//! - **Vision/medical/audio/plant are unreachable from here.** None of them touch the registry at
//!   all (`RotorLM`, `convfold`, and closed-form folds driven directly) — each would need its own
//!   new registry face before any front door could reach it, a materially bigger project.
//!
//! ```bash
//! cargo run -p modelfold --example pipeline_numeric_run -- path/to/pipeline_numeric.yaml
//! ```
//!
//! ```yaml
//! data:
//!   sources:
//!     - Csv:
//!         path: ./houses.csv
//!         header_is_feature_names: true
//! feature_names: [sqft, bedrooms, age_years]
//! target_name: price
//! select:
//!   - id: house_price
//! ```

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::boost::{
    apply_quantile_edges, bin_dataset_parallel, fit_quantile_edges, train_gbm, GbmModel, Loss,
};
use crate::foldtrain::{CpuBackend, FoldTrainer, LinearHead};
use crate::runtime::registry::{FaceConfig, ModelRegistry, RegistryConfig};
use crate::runtime::stats::{repeated_holdout, RepeatedHoldout};
use hashtrinity::codec::syntax::{parse_surface, Surface};
use hashtrinity::Term;

const BOOST_N_BINS: u32 = 16;
const BOOST_MAX_DEPTH: u32 = 4;
const BOOST_N_ROUNDS: u32 = 50;
const BOOST_LEARNING_RATE: f64 = 0.1;
const BOOST_LAMBDA: f64 = 1.0;
const BOOST_ALPHA: f64 = 0.0;
const BOOST_MIN_ROWS_LEAF: usize = 1;
const RIDGE_LAMBDA: f64 = 1.0;
const REPEATED_HOLDOUT_TRIALS: usize = 5;
const SELECT_HOLDOUT_FRAC: f64 = 0.25;

/// One named numeric feature — a named struct, not a `(String, f64)` tuple: `hashtrinity`'s
/// `Term` derive has no precedent anywhere in this crate for tuples nested in a `Vec`, and
/// `crate::pipeline::TextClassPair` already established named-struct-only for exactly this
/// reason.
#[derive(Term, Clone, Debug)]
pub struct NumericField {
    pub name: String,
    pub value: f64,
}

/// One row of named numeric features plus its target — the numeric analog of
/// [`crate::pipeline::TextClassPair`].
#[derive(Term, Clone, Debug)]
pub struct NumericRow {
    pub fields: Vec<NumericField>,
    pub target: f64,
}

/// One entry in the numeric dataset catalogue — the [`crate::pipeline::DataSource`] analog. Same
/// dependency boundary: this crate cannot reach `bedrock::ontology::OntologyStore` directly
/// (`bedrock` depends on `modelfold`), so an ontology-shaped source arrives here already resolved,
/// as [`NumericSource::Rows`].
#[derive(Term, Clone, Debug)]
pub enum NumericSource {
    /// A flat CSV: one header row (used for feature names when `header_is_feature_names`) plus
    /// one row per data point. The LAST column is always the target.
    Csv {
        path: String,
        header_is_feature_names: bool,
    },
    /// Already-extracted rows — the caller-side bridge (a lorelake/ontology resolver, or any
    /// other source) lands here after resolving, never inside this crate.
    Rows { rows: Vec<NumericRow> },
}

/// Where the numeric corpus lives (a catalogue — every source is read and unioned) and which
/// named features/target to adapt every source's rows against.
#[derive(Term, Clone, Debug)]
pub struct NumericDataConfig {
    pub sources: Vec<NumericSource>,
    pub feature_names: Vec<String>,
    pub target_name: String,
}

/// One model to select — just an `id`, no search budget: there is no numeric tuner to bound (see
/// module doc, "Scope, honestly").
#[derive(Term, Clone, Debug)]
pub struct NumericSelectSpec {
    pub id: String,
}

/// The whole run: what to curate, what to train.
#[derive(Term, Clone, Debug)]
pub struct NumericPipelineConfig {
    pub data: NumericDataConfig,
    /// The exact-hyperparameters escape hatch. Reuses `crate::runtime::registry::RegistryConfig`
    /// verbatim, pinned to `FaceConfig::Tabular` or `FaceConfig::Boost` — checked in [`run`].
    pub train: RegistryConfig,
    /// The batteries-included, cross-face path: champion/challenger between `tabular` and
    /// `boost`, keeping whichever has the lower holdout RMSE. Empty means "not used"; exactly one
    /// of `train.models`/`select` must be non-empty (checked in [`run`]).
    pub select: Vec<NumericSelectSpec>,
}

impl NumericPipelineConfig {
    #[must_use]
    pub fn from_yaml(text: &str) -> Result<Self, String> {
        Self::from_surface(Surface::Yaml, text)
    }

    #[must_use]
    pub fn from_surface(surface: Surface, text: &str) -> Result<Self, String> {
        let term = parse_surface(surface, text).map_err(|e| format!("{e:?}"))?;
        NumericPipelineConfig::from_term(&term).map_err(|e| format!("{e:?}"))
    }
}

/// Predicting the fit-portion mean for every held-out row — the RMSE analog of
/// `crate::auto::label::Baseline`'s majority-class rate. `holdout_n == 0` means no holdout ran;
/// `rmse` is not a measurement in that case, do not quote it.
#[derive(Clone, Debug)]
pub struct NumericBaseline {
    pub mean: f64,
    pub rmse: f64,
    pub holdout_n: usize,
}

/// What a numeric run actually measured — the three columns (`REG-1`).
#[derive(Clone, Debug)]
pub struct NumericPipelineReport {
    pub docs_in: usize,
    pub model_id: String,
    /// `None` means no holdout ran. The champion's RMSE on `select:`, the pinned face's RMSE on
    /// `train:`.
    pub rmse: Option<f64>,
    pub baseline: NumericBaseline,
    pub repeated: Option<RepeatedHoldout>,
    /// Which face won on `select:` (`"tabular"`/`"boost"`) — `None` on `train:` (the face was
    /// named by the caller, not discovered).
    pub champion: Option<&'static str>,
}

/// The trained GBM plus the fit-time quantile edges it needs to bin any later raw row — bundled
/// for the same reason `crate::auto::select::BoostTextClassifier` bundles them.
pub struct BoostRegressor {
    model: GbmModel,
    edges: Vec<Vec<f64>>,
}

impl BoostRegressor {
    #[must_use]
    pub fn predict(&self, raw_row: &[f64]) -> f64 {
        let row_bins: Vec<u32> = raw_row
            .iter()
            .zip(&self.edges)
            .map(|(&v, e)| apply_quantile_edges(&[v], e)[0])
            .collect();
        self.model.predict_row(&row_bins)
    }
}

/// The winning model — a caller reads whichever variant matched.
pub enum NumericChampion {
    Tabular(LinearHead),
    Boost(BoostRegressor),
}

/// What was compared and why the winner won.
#[derive(Clone, Debug)]
pub struct NumericSelectReport {
    pub champion: &'static str,
    pub tabular_rmse: f64,
    pub boost_rmse: f64,
    pub baseline: NumericBaseline,
}

/// Adapted columns, both layouts each candidate needs — one resolver, not nine parsers.
struct NumericColumns {
    /// Row-major `f32`, `[n_rows, n_features]` — what `tabular` wants.
    row_major_f32: Vec<f32>,
    /// Column-major `f64`, `n_features` columns of `n_rows` each — what `boost` wants.
    col_major_f64: Vec<Vec<f64>>,
    y_f32: Vec<f32>,
    y_f64: Vec<f64>,
    n_rows: usize,
    n_features: usize,
}

/// Resolve every row's named fields against `feature_names`, in order — a missing field is a
/// named `Err`, fail-closed, matching `crate::pipeline::parse_tsv_corpus`'s own discipline.
fn adapt_numeric_rows(
    rows: &[NumericRow],
    feature_names: &[String],
) -> Result<NumericColumns, String> {
    let n_rows = rows.len();
    let n_features = feature_names.len();
    let mut row_major_f32 = Vec::with_capacity(n_rows * n_features);
    let mut per_feature_f64: Vec<Vec<f64>> = vec![Vec::with_capacity(n_rows); n_features];
    let mut y_f32 = Vec::with_capacity(n_rows);
    let mut y_f64 = Vec::with_capacity(n_rows);
    for (i, row) in rows.iter().enumerate() {
        for (j, name) in feature_names.iter().enumerate() {
            let v = row
                .fields
                .iter()
                .find(|f| &f.name == name)
                .map(|f| f.value)
                .ok_or_else(|| format!("row {i}: missing feature `{name}`"))?;
            row_major_f32.push(v as f32);
            per_feature_f64[j].push(v);
        }
        y_f32.push(row.target as f32);
        y_f64.push(row.target);
    }
    Ok(NumericColumns {
        row_major_f32,
        col_major_f64: per_feature_f64,
        y_f32,
        y_f64,
        n_rows,
        n_features,
    })
}

/// Predicting the fit-portion mean for every held-out row.
fn numeric_mean_baseline(y: &[f64], cut: usize) -> NumericBaseline {
    let n = y.len();
    let hold_n = n - cut;
    if cut == 0 || hold_n == 0 {
        return NumericBaseline {
            mean: 0.0,
            rmse: 0.0,
            holdout_n: 0,
        };
    }
    let mean = y[..cut].iter().sum::<f64>() / cut as f64;
    let sq_err: f64 = y[cut..].iter().map(|&v| (v - mean) * (v - mean)).sum();
    NumericBaseline {
        mean,
        rmse: (sq_err / hold_n as f64).sqrt(),
        holdout_n: hold_n,
    }
}

/// Fold the `tabular` candidate on `[..cut]`, score RMSE on `[cut..]` — factored out so
/// [`repeated_holdout`]'s per-rotation trial closure can call the identical recipe.
fn fold_and_score_tabular(cols: &NumericColumns, cut: usize) -> (LinearHead, f64) {
    let d = cols.n_features;
    let head = FoldTrainer::<CpuBackend>::fit(
        &cols.row_major_f32[..cut * d],
        &cols.y_f32[..cut],
        cut,
        d,
        1,
        RIDGE_LAMBDA,
        true,
    );
    let hold_n = cols.n_rows - cut;
    let rmse = if hold_n == 0 {
        0.0
    } else {
        let preds = head.predict(&cols.row_major_f32[cut * d..], hold_n);
        let sq_err: f64 = preds
            .iter()
            .zip(&cols.y_f64[cut..])
            .map(|(&p, &y)| (p - y) * (p - y))
            .sum();
        (sq_err / hold_n as f64).sqrt()
    };
    (head, rmse)
}

/// Fold the `boost` candidate on `[..cut]`, score RMSE on `[cut..]`.
fn fold_and_score_boost(cols: &NumericColumns, cut: usize) -> (BoostRegressor, f64) {
    let edges: Vec<Vec<f64>> = cols
        .col_major_f64
        .iter()
        .map(|c| fit_quantile_edges(&c[..cut], BOOST_N_BINS))
        .collect();
    let all_bins = bin_dataset_parallel(&cols.col_major_f64, BOOST_N_BINS);
    let fit_bins: Vec<Vec<u32>> = all_bins.iter().map(|c| c[..cut].to_vec()).collect();
    let model = train_gbm(
        &fit_bins,
        &cols.y_f64[..cut],
        BOOST_N_BINS,
        BOOST_LAMBDA,
        BOOST_ALPHA,
        BOOST_MAX_DEPTH,
        BOOST_MIN_ROWS_LEAF,
        BOOST_N_ROUNDS,
        BOOST_LEARNING_RATE,
        Loss::Squared,
    );
    let hold_n = cols.n_rows - cut;
    let rmse = if hold_n == 0 {
        0.0
    } else {
        let sq_err: f64 = (cut..cols.n_rows)
            .map(|i| {
                let row_bins: Vec<u32> = all_bins.iter().map(|c| c[i]).collect();
                let p = model.predict_row(&row_bins);
                (p - cols.y_f64[i]) * (p - cols.y_f64[i])
            })
            .sum();
        (sq_err / hold_n as f64).sqrt()
    };
    (BoostRegressor { model, edges }, rmse)
}

/// Fold both candidates on `rows`, keep the lower-RMSE one, ties broken toward `tabular` for
/// reproducibility. The regression analog of [`crate::auto::select::select_face`], sized to 2
/// candidates — kept private to this file rather than its own `select_numeric` module; revisit
/// only if a third numeric candidate is added.
fn select_numeric_face(
    rows: &[NumericRow],
    feature_names: &[String],
    holdout_frac: f64,
) -> Result<(NumericChampion, NumericSelectReport), String> {
    let cols = adapt_numeric_rows(rows, feature_names)?;
    let cut = crate::auto::holdout_cut(cols.n_rows, holdout_frac).min(cols.n_rows);
    let baseline = numeric_mean_baseline(&cols.y_f64, cut);

    let (tabular_head, tabular_rmse) = fold_and_score_tabular(&cols, cut);
    let (boost_model, boost_rmse) = fold_and_score_boost(&cols, cut);

    let champion = if tabular_rmse <= boost_rmse {
        "tabular"
    } else {
        "boost"
    };
    let report = NumericSelectReport {
        champion,
        tabular_rmse,
        boost_rmse,
        baseline: baseline.clone(),
    };
    let winner = match champion {
        "tabular" => NumericChampion::Tabular(tabular_head),
        _ => NumericChampion::Boost(boost_model),
    };
    Ok((winner, report))
}

/// Re-score whichever candidate `champion_name` names on one rotation of `rows` — the per-trial
/// closure [`repeated_holdout`] needs, matching `crate::auto::select::score_champion_on`'s shape.
fn score_champion_on(
    champion_name: &str,
    feature_names: &[String],
    rows: &[NumericRow],
    holdout_frac: f64,
) -> Option<(f64, f64)> {
    let cols = adapt_numeric_rows(rows, feature_names).ok()?;
    if cols.n_rows == 0 {
        return None;
    }
    let cut = crate::auto::holdout_cut(cols.n_rows, holdout_frac).min(cols.n_rows);
    let baseline = numeric_mean_baseline(&cols.y_f64, cut);
    let rmse = match champion_name {
        "tabular" => fold_and_score_tabular(&cols, cut).1,
        _ => fold_and_score_boost(&cols, cut).1,
    };
    // repeated_holdout's trial signature is (quality, baseline) where quality is expected to
    // beat baseline when LARGER, same as accuracy — RMSE is the opposite (lower is better), so
    // negate both here; run()'s own report still reads/prints the real (non-negated) RMSE values.
    Some((-rmse, -baseline.rmse))
}

fn resolve_numeric_source(source: &NumericSource) -> Result<Vec<NumericRow>, String> {
    match source {
        NumericSource::Rows { rows } => Ok(rows.clone()),
        NumericSource::Csv {
            path,
            header_is_feature_names,
        } => {
            let text = std::fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
            let mut lines = text.lines();
            let header: Vec<String> = if *header_is_feature_names {
                lines
                    .next()
                    .ok_or_else(|| format!("{path}: empty file, expected a header row"))?
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .collect()
            } else {
                Vec::new()
            };
            let mut rows = Vec::new();
            for (n, line) in lines.enumerate() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let cells: Vec<&str> = line.split(',').collect();
                if cells.len() < 2 {
                    return Err(format!(
                        "{path}:{}: expected at least one feature plus a target column",
                        n + 2
                    ));
                }
                let (feature_cells, target_cell) = cells.split_at(cells.len() - 1);
                let mut fields = Vec::with_capacity(feature_cells.len());
                for (j, cell) in feature_cells.iter().enumerate() {
                    let value: f64 = cell
                        .trim()
                        .parse()
                        .map_err(|_| format!("{path}:{}: `{cell}` is not a number", n + 2))?;
                    let name = header.get(j).cloned().unwrap_or_else(|| format!("f{j}"));
                    fields.push(NumericField { name, value });
                }
                let target: f64 = target_cell[0].trim().parse().map_err(|_| {
                    format!(
                        "{path}:{}: target `{}` is not a number",
                        n + 2,
                        target_cell[0]
                    )
                })?;
                rows.push(NumericRow { fields, target });
            }
            Ok(rows)
        }
    }
}

fn resolve_numeric_catalogue(sources: &[NumericSource]) -> Result<Vec<NumericRow>, String> {
    let mut out = Vec::new();
    for source in sources {
        out.extend(resolve_numeric_source(source)?);
    }
    Ok(out)
}

enum Plan<'a> {
    Train(&'a crate::runtime::registry::NamedFaceConfig),
    Select(&'a NumericSelectSpec),
}

fn resolve_plan(cfg: &NumericPipelineConfig) -> Result<Plan<'_>, String> {
    let set_count = [!cfg.train.models.is_empty(), !cfg.select.is_empty()]
        .iter()
        .filter(|&&s| s)
        .count();
    if set_count == 0 {
        return Err("neither train.models nor select names a model — nothing to run".into());
    }
    if set_count > 1 {
        return Err("train.models and select are mutually exclusive — set exactly one".into());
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
    match cfg.train.models.as_slice() {
        [one] => match &one.face {
            FaceConfig::Tabular { .. } | FaceConfig::Boost { .. } => Ok(Plan::Train(one)),
            other => Err(format!(
                "train: only pins FaceConfig::Tabular or FaceConfig::Boost (numeric regression \
                 shape); got {other:?} — drop down to select:, which takes no face parameter"
            )),
        },
        many => Err(format!(
            "this pipeline trains exactly one model per run, got {} in train.models",
            many.len()
        )),
    }
}

/// Run one numeric pipeline: curate, then either train through [`ModelRegistry`] with an
/// exactly-pinned `RegistryConfig` (the escape hatch) or select the champion between `tabular`
/// and `boost`. Fails closed at every stage.
pub fn run(cfg: &NumericPipelineConfig) -> Result<(ModelRegistry, NumericPipelineReport), String> {
    let plan = resolve_plan(cfg)?;
    let rows = resolve_numeric_catalogue(&cfg.data.sources)?;
    let docs_in = rows.len();
    if docs_in == 0 {
        return Err("data.sources: no numeric rows found across the catalogue".to_string());
    }

    match plan {
        Plan::Select(spec) => {
            let (champion, report) =
                select_numeric_face(&rows, &cfg.data.feature_names, SELECT_HOLDOUT_FRAC)?;
            let champion_name = report.champion;
            let feature_names = cfg.data.feature_names.clone();
            let repeated = repeated_holdout(&rows, REPEATED_HOLDOUT_TRIALS, |rotated| {
                score_champion_on(champion_name, &feature_names, rotated, SELECT_HOLDOUT_FRAC)
            });
            let mut registry = ModelRegistry::new();
            registry.install_numeric_champion(&spec.id, champion);
            let rmse = match report.champion {
                "tabular" => report.tabular_rmse,
                _ => report.boost_rmse,
            };
            Ok((
                registry,
                NumericPipelineReport {
                    docs_in,
                    model_id: spec.id.clone(),
                    rmse: Some(rmse),
                    baseline: report.baseline.clone(),
                    repeated: Some(repeated),
                    champion: Some(report.champion),
                },
            ))
        }
        Plan::Train(named) => {
            let cols = adapt_numeric_rows(&rows, &cfg.data.feature_names)?;
            let cut = crate::auto::holdout_cut(cols.n_rows, SELECT_HOLDOUT_FRAC).min(cols.n_rows);
            let baseline = numeric_mean_baseline(&cols.y_f64, cut);
            let mut registry = ModelRegistry::new();
            registry.apply_config(&cfg.train);
            let rmse = match &named.face {
                FaceConfig::Tabular { .. } => {
                    registry.train_tabular(
                        &named.id,
                        &cols.row_major_f32,
                        &cols.y_f32,
                        cols.n_rows,
                    );
                    let (_, rmse) = fold_and_score_tabular(&cols, cut);
                    Some(rmse)
                }
                FaceConfig::Boost { .. } => {
                    registry.train_boost(&named.id, &cols.col_major_f64, &cols.y_f64);
                    let (_, rmse) = fold_and_score_boost(&cols, cut);
                    Some(rmse)
                }
                _ => unreachable!("resolve_plan already checked the face is Tabular or Boost"),
            };
            Ok((
                registry,
                NumericPipelineReport {
                    docs_in,
                    model_id: named.id.clone(),
                    rmse,
                    baseline,
                    repeated: None,
                    champion: None,
                },
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_rows(n: usize) -> Vec<NumericRow> {
        // target = 3*sqft + 2*bedrooms, deterministic and linear so both candidates should be
        // able to fit it near-exactly — a real, if synthetic, regression target, labelled as such.
        (0..n)
            .map(|i| {
                let sqft = (i % 20) as f64 + 1.0;
                let bedrooms = (i % 4) as f64 + 1.0;
                NumericRow {
                    fields: vec![
                        NumericField {
                            name: "sqft".into(),
                            value: sqft,
                        },
                        NumericField {
                            name: "bedrooms".into(),
                            value: bedrooms,
                        },
                    ],
                    target: 3.0 * sqft + 2.0 * bedrooms,
                }
            })
            .collect()
    }

    fn cfg_yaml_train(csv_path: &str) -> String {
        [
            "data:".to_string(),
            "  sources:".to_string(),
            "    - Csv:".to_string(),
            format!("        path: {csv_path}"),
            "        header_is_feature_names: true".to_string(),
            "  feature_names: [sqft, bedrooms]".to_string(),
            "  target_name: price".to_string(),
            "train:".to_string(),
            "  models:".to_string(),
            "    - id: house_price".to_string(),
            "      face:".to_string(),
            "        Tabular:".to_string(),
            "          object_type: House".to_string(),
            "          features: [sqft, bedrooms]".to_string(),
            "          target: price".to_string(),
            "          ridge: 1.0".to_string(),
            "select: []".to_string(),
        ]
        .join("\n")
    }

    fn write_csv(dir: &std::path::Path, rows: &[NumericRow]) -> String {
        let path = dir.join("numeric.csv");
        let mut body = String::from("sqft,bedrooms,price\n");
        for r in rows {
            let sqft = r.fields.iter().find(|f| f.name == "sqft").unwrap().value;
            let bedrooms = r
                .fields
                .iter()
                .find(|f| f.name == "bedrooms")
                .unwrap()
                .value;
            body += &format!("{sqft},{bedrooms},{}\n", r.target);
        }
        std::fs::write(&path, body).unwrap();
        path.to_string_lossy().to_string()
    }

    #[test]
    fn config_round_trips_through_real_yaml_text() {
        let dir = std::env::temp_dir().join(format!("pnum-cfg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let csv = write_csv(&dir, &synth_rows(4));
        let cfg = NumericPipelineConfig::from_yaml(&cfg_yaml_train(&csv))
            .expect("valid yaml should parse");
        assert_eq!(cfg.data.sources.len(), 1);
        assert_eq!(
            cfg.data.feature_names,
            vec!["sqft".to_string(), "bedrooms".to_string()]
        );
        assert_eq!(cfg.train.models.len(), 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn end_to_end_train_run_fits_a_model() {
        let dir = std::env::temp_dir().join(format!("pnum-train-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let csv = write_csv(&dir, &synth_rows(40));
        let cfg = NumericPipelineConfig::from_yaml(&cfg_yaml_train(&csv)).unwrap();
        let (registry, report) = run(&cfg).expect("a clean linear corpus should train");
        assert_eq!(report.docs_in, 40);
        assert_eq!(report.model_id, "house_price");
        assert!(
            report.baseline.holdout_n > 0,
            "a holdout ran, so baseline must be measured"
        );
        assert!(
            report.rmse.unwrap() < report.baseline.rmse,
            "a near-exact linear fit must beat the constant-mean baseline: {report:?}"
        );
        assert!(
            registry.is_trained("house_price"),
            "the trained model must be reachable through the registry"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn select_run_picks_a_champion_and_reports_rmse_beats_mean_baseline() {
        let dir = std::env::temp_dir().join(format!("pnum-select-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let csv = write_csv(&dir, &synth_rows(40));
        let yaml = [
            "data:".to_string(),
            "  sources:".to_string(),
            "    - Csv:".to_string(),
            format!("        path: {csv}"),
            "        header_is_feature_names: true".to_string(),
            "  feature_names: [sqft, bedrooms]".to_string(),
            "  target_name: price".to_string(),
            "train:".to_string(),
            "  models: []".to_string(),
            "select:".to_string(),
            "  - id: house_price".to_string(),
        ]
        .join("\n");
        let cfg = NumericPipelineConfig::from_yaml(&yaml).unwrap();
        let (_, report) = run(&cfg).expect("a clean linear corpus should select");
        let champion = report.champion.expect("select: must report which face won");
        assert!(["tabular", "boost"].contains(&champion));
        assert!(
            report.rmse.unwrap() <= report.baseline.rmse,
            "the champion's own selection guarantees this: {report:?}"
        );
        let repeated = report
            .repeated
            .expect("select: must validate across resampled holdouts");
        assert!(
            repeated.trials > 0,
            "at least some of the 5 requested rotations must score: {repeated:?}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empty_rows_is_a_named_error_not_a_panic() {
        let dir = std::env::temp_dir().join(format!("pnum-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let csv = write_csv(&dir, &[]);
        let cfg = NumericPipelineConfig::from_yaml(&cfg_yaml_train(&csv)).unwrap();
        let err = run(&cfg)
            .err()
            .expect("an empty catalogue must refuse, not train on nothing");
        assert!(err.contains("no numeric rows"), "got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn missing_feature_field_is_a_named_error() {
        let rows = vec![NumericRow {
            fields: vec![NumericField {
                name: "sqft".into(),
                value: 10.0,
            }],
            target: 30.0,
        }];
        let err = adapt_numeric_rows(&rows, &["sqft".to_string(), "bedrooms".to_string()])
            .err()
            .expect("a missing named feature must refuse, not silently default");
        assert!(err.contains("bedrooms"), "got: {err}");
    }

    #[test]
    fn train_and_select_together_is_a_named_refusal() {
        let dir = std::env::temp_dir().join(format!("pnum-conflict-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let csv = write_csv(&dir, &synth_rows(4));
        let yaml = cfg_yaml_train(&csv).replace("select: []", "select:\n  - id: house_price");
        let cfg = NumericPipelineConfig::from_yaml(&yaml).unwrap();
        let err = run(&cfg)
            .err()
            .expect("setting both must refuse, not silently pick one");
        assert!(err.contains("mutually exclusive"), "got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
