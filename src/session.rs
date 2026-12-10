//! The SDK facade: one [`Session`] over the primitives, one [`Run`] handle over a [`RunSink`].
//!
//! This is the client API of the stack, not another implementation of it. Every call delegates:
//! a ridge fit is [`crate::foldtrain::FoldTrainer`], a count language model is
//! [`crate::countlm::CountLM`], and the session only decides *which* primitive the front door
//! asked for and *records* what it did.
//!
//! # The two front doors
//!
//! - **Hydra's composable config groups** ([`Config`]): a base document, named groups with
//!   options, and `group=option` / `a.b=value` overrides, composed in Rust. The composed result is
//!   the run's params, so it is what the fingerprint's `config_digest` covers.
//! - **Ludwig's declarative column → model** ([`Schema`]): a declarative document names the
//!   input columns and their types (text, image, tabular) and the output column; the facade
//!   chooses the model family from that, rather than the caller naming a trainer.
//!
//! # The sink
//!
//! `modelfold` sits below `iotadb` and may not depend on it, so the facade writes through the
//! [`RunSink`] trait that this crate defines. `iotadb::experiment` implements it over its
//! experiment record writer — the same adapter contract the experiment record uses for every
//! source format. [`MemorySink`] is the in-process implementation the tests use.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::countlm::CountLM;
use crate::foldtrain::{FoldTrainer, LinearHead, one_hot};

/// A sink failure.
pub type SinkError = Box<dyn std::error::Error + Send + Sync>;
/// The result of a sink call.
pub type SinkResult<T> = Result<T, SinkError>;

/// A run's id, as the sink assigns it.
pub type RunId = String;

/// The five-field identity of a run: the experiment record's fingerprint.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunKey {
    /// The suite (the config's `suite`, or the schema's output column).
    pub suite: String,
    /// The target (the output column).
    pub target: String,
    /// The model family.
    pub model_id: String,
    /// The digest of the composed configuration.
    pub config_digest: String,
    /// The digest of the dataset version.
    pub dataset_digest: String,
}

impl RunKey {
    /// The key from its five fields.
    #[must_use]
    pub fn new(
        suite: impl Into<String>,
        target: impl Into<String>,
        model_id: impl Into<String>,
        config_digest: impl Into<String>,
        dataset_digest: impl Into<String>,
    ) -> Self {
        RunKey {
            suite: suite.into(),
            target: target.into(),
            model_id: model_id.into(),
            config_digest: config_digest.into(),
            dataset_digest: dataset_digest.into(),
        }
    }

    /// The key's one-string form: the five fields, NUL-separated, FNV-1a hashed.
    #[must_use]
    pub fn digest(&self) -> String {
        let joined = format!("{}\0{}\0{}\0{}\0{}", self.suite, self.target, self.model_id, self.config_digest, self.dataset_digest);
        format!("{:08x}", crate::auto::guard::fnv1a32(joined.as_bytes()))
    }
}

/// How a run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunStatus {
    /// Still executing.
    Running,
    /// Ended normally.
    Finished,
    /// Ended with an error.
    Failed,
}

impl RunStatus {
    /// The status's stable name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            RunStatus::Running => "running",
            RunStatus::Finished => "finished",
            RunStatus::Failed => "failed",
        }
    }
}

/// Where a run's records go.
///
/// The contract is deliberately small: begin a run under a key, append params, metrics and
/// artifacts, finish it, and answer "did we already run this key?". `iotadb::experiment`
/// implements it over the durable experiment record; [`MemorySink`] implements it in process.
pub trait RunSink {
    /// Begin a run for `key` with its initial params and return its id.
    fn begin(&mut self, key: &RunKey, params: &BTreeMap<String, String>) -> SinkResult<RunId>;
    /// Append a parameter.
    fn log_param(&mut self, run: &str, key: &str, value: &str) -> SinkResult<()>;
    /// Append a metric value at a step.
    fn log_metric(&mut self, run: &str, key: &str, value: f64, step: u64) -> SinkResult<()>;
    /// Append an artifact and return its content address.
    fn log_artifact(&mut self, run: &str, role: &str, bytes: &[u8]) -> SinkResult<String>;
    /// Close the run.
    fn finish(&mut self, run: &str, status: RunStatus) -> SinkResult<()>;
    /// The runs already recorded under `key`.
    fn already_ran(&self, key: &RunKey) -> SinkResult<Vec<RunId>>;
}

// ── Hydra: composable config groups ────────────────────────────────────────

/// A Hydra-style composed configuration.
///
/// The base is a JSON object; a group is a name with named option documents; an override is
/// either `group=option` (replace that group's values) or `a.b=value` (set one key). Composition
/// flattens the base and every selected option to dotted keys, so the result is one flat
/// parameter map the record can digest.
#[derive(Clone, Debug, Default)]
pub struct Config {
    base: Map<String, Value>,
    groups: BTreeMap<String, Map<String, Value>>,
    overrides: Vec<String>,
}

impl Config {
    /// A base configuration from a JSON object.
    ///
    /// # Errors
    /// The document is not a JSON object.
    pub fn new(base: Value) -> Result<Self, ConfigError> {
        match base {
            Value::Object(base) => Ok(Config { base, groups: BTreeMap::new(), overrides: Vec::new() }),
            other => Err(ConfigError::Shape(format!("the base config must be an object, got {other}"))),
        }
    }

    /// Register a group and its named option documents.
    pub fn group(&mut self, name: &str, options: impl IntoIterator<Item = (String, Value)>) -> &mut Self {
        self.groups.insert(name.to_string(), options.into_iter().collect());
        self
    }

    /// Add an override: `group=option` or `dotted.key=value`.
    pub fn apply(&mut self, override_text: &str) -> &mut Self {
        self.overrides.push(override_text.to_string());
        self
    }

    /// Compose the base, the selected groups and the dot overrides into one flat map.
    ///
    /// # Errors
    /// An override names an unknown group or option, or is not `key=value`.
    pub fn compose(&self) -> Result<BTreeMap<String, Value>, ConfigError> {
        let mut out = BTreeMap::new();
        flatten("", &Value::Object(self.base.clone()), &mut out);
        for override_text in &self.overrides {
            let (lhs, rhs) = override_text
                .split_once('=')
                .ok_or_else(|| ConfigError::Override(format!("`{override_text}` is not key=value")))?;
            if let Some(options) = self.groups.get(lhs) {
                let option = options
                    .get(rhs)
                    .ok_or_else(|| ConfigError::UnknownOption(format!("group `{lhs}` has no option `{rhs}`")))?;
                flatten(lhs, option, &mut out);
            } else {
                out.insert(lhs.to_string(), parse_scalar(rhs));
            }
        }
        Ok(out)
    }

    /// One composed value.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<Value> {
        self.compose().ok()?.get(key).cloned()
    }
}

/// Flatten a JSON value into dotted keys.
fn flatten(prefix: &str, value: &Value, out: &mut BTreeMap<String, Value>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let path = if prefix.is_empty() { key.clone() } else { format!("{prefix}.{key}") };
                flatten(&path, child, out);
            }
        }
        other => {
            out.insert(prefix.to_string(), other.clone());
        }
    }
}

/// A command-line scalar: JSON when it parses, a string otherwise.
fn parse_scalar(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()))
}

/// Why a configuration did not compose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// The base document is not an object.
    Shape(String),
    /// An override is not `key=value`.
    Override(String),
    /// A group has no such option.
    UnknownOption(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Shape(m) | ConfigError::Override(m) | ConfigError::UnknownOption(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for ConfigError {}

// ── Ludwig: declarative columns ────────────────────────────────────────────

/// What a column holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnKind {
    /// Free text.
    Text,
    /// An image (a path or bytes).
    Image,
    /// Numeric/tabular features.
    Tabular,
}

impl ColumnKind {
    /// Parse Ludwig's `type` spelling.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "text" | "sequence" => Some(ColumnKind::Text),
            "image" => Some(ColumnKind::Image),
            "tabular" | "number" | "numerical" | "category" | "binary" => Some(ColumnKind::Tabular),
            _ => None,
        }
    }
}

/// One declared column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Column {
    /// The column's name.
    pub name: String,
    /// What it holds.
    pub kind: ColumnKind,
}

impl Column {
    /// A column.
    #[must_use]
    pub fn new(name: impl Into<String>, kind: ColumnKind) -> Self {
        Column { name: name.into(), kind }
    }
}

/// Ludwig's declarative column → model schema.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schema {
    /// The input columns.
    pub inputs: Vec<Column>,
    /// The column being predicted.
    pub output: Column,
}

impl Schema {
    /// A schema from its parts.
    #[must_use]
    pub fn new(inputs: Vec<Column>, output: Column) -> Self {
        Schema { inputs, output }
    }

    /// Read Ludwig's `{"input_features": [...], "output_feature": {...}}` document.
    ///
    /// # Errors
    /// A feature has no name, or its type is not text/image/tabular.
    pub fn from_declarative(doc: &Value) -> Result<Self, SchemaError> {
        let parse = |value: &Value| -> Result<Column, SchemaError> {
            let name = value
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| SchemaError::Shape("a feature has no `name`".to_string()))?;
            let type_text = value.get("type").and_then(Value::as_str).unwrap_or("");
            let kind = ColumnKind::parse(type_text)
                .ok_or_else(|| SchemaError::Shape(format!("column `{name}` has unsupported type `{type_text}`")))?;
            Ok(Column::new(name, kind))
        };
        let inputs = doc
            .get("input_features")
            .and_then(Value::as_array)
            .map(|items| items.iter().map(parse).collect::<Result<Vec<_>, _>>())
            .transpose()?
            .unwrap_or_default();
        let output = doc
            .get("output_feature")
            .ok_or_else(|| SchemaError::Shape("no `output_feature`".to_string()))
            .and_then(parse)?;
        Ok(Schema { inputs, output })
    }

    /// The model family the columns choose.
    ///
    /// A text or image input needs a sequence model ([`ModelFamily::CountLm`]); an all-tabular
    /// schema is a closed-form linear model ([`ModelFamily::Ridge`]).
    #[must_use]
    pub fn family(&self) -> ModelFamily {
        if self.inputs.iter().any(|c| matches!(c.kind, ColumnKind::Text | ColumnKind::Image)) {
            ModelFamily::CountLm
        } else {
            ModelFamily::Ridge
        }
    }
}

/// Why a schema did not parse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchemaError {
    /// A feature is malformed.
    Shape(String),
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SchemaError::Shape(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for SchemaError {}

/// The model family a schema selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelFamily {
    /// The closed-form ridge head ([`crate::foldtrain::FoldTrainer`]).
    Ridge,
    /// The count language model ([`crate::countlm::CountLM`]).
    CountLm,
}

impl ModelFamily {
    /// The family's stable name (the run key's model field).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ModelFamily::Ridge => "foldtrain.ridge",
            ModelFamily::CountLm => "countlm",
        }
    }
}

// ── the dataset version ────────────────────────────────────────────────────

/// One version of a dataset, as the facade consumes it.
#[derive(Clone, Debug, PartialEq)]
pub enum DatasetVersion {
    /// Row-major features and their labels.
    Tabular {
        /// The dataset's name.
        name: String,
        /// Its content digest.
        digest: String,
        /// Row-major feature rows.
        features: Vec<Vec<f32>>,
        /// One class label per row.
        labels: Vec<usize>,
    },
    /// A byte stream for the sequence models.
    Text {
        /// The dataset's name.
        name: String,
        /// Its content digest.
        digest: String,
        /// The bytes.
        bytes: Vec<u8>,
    },
}

impl DatasetVersion {
    /// A tabular version.
    #[must_use]
    pub fn tabular(name: impl Into<String>, digest: impl Into<String>, features: Vec<Vec<f32>>, labels: Vec<usize>) -> Self {
        DatasetVersion::Tabular { name: name.into(), digest: digest.into(), features, labels }
    }

    /// A text version.
    #[must_use]
    pub fn text(name: impl Into<String>, digest: impl Into<String>, bytes: Vec<u8>) -> Self {
        DatasetVersion::Text { name: name.into(), digest: digest.into(), bytes }
    }

    /// The version's name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            DatasetVersion::Tabular { name, .. } | DatasetVersion::Text { name, .. } => name,
        }
    }

    /// The version's digest.
    #[must_use]
    pub fn digest(&self) -> &str {
        match self {
            DatasetVersion::Tabular { digest, .. } | DatasetVersion::Text { digest, .. } => digest,
        }
    }
}

// ── the session ────────────────────────────────────────────────────────────

/// The SDK's front door: configuration, a schema, a dataset version, and a sink.
pub struct Session<S: RunSink> {
    sink: S,
    config: Config,
    schema: Option<Schema>,
    dataset: Option<DatasetVersion>,
    heads: BTreeMap<RunId, LinearHead>,
}

impl<S: RunSink> Session<S> {
    /// Open a session over a sink.
    #[must_use]
    pub fn open(sink: S) -> Self {
        Session { sink, config: Config::default(), schema: None, dataset: None, heads: BTreeMap::new() }
    }

    /// Set the composed configuration.
    pub fn config(&mut self, config: Config) -> &mut Self {
        self.config = config;
        self
    }

    /// Set the declarative schema.
    pub fn schema(&mut self, schema: Schema) -> &mut Self {
        self.schema = Some(schema);
        self
    }

    /// Set the dataset version.
    pub fn dataset_version(&mut self, dataset: DatasetVersion) -> &mut Self {
        self.dataset = Some(dataset);
        self
    }

    /// The sink.
    #[must_use]
    pub fn sink(&self) -> &S {
        &self.sink
    }

    /// The sink, mutably.
    pub fn sink_mut(&mut self) -> &mut S {
        &mut self.sink
    }

    /// The run key this session's configuration, schema and dataset produce.
    ///
    /// # Errors
    /// The schema or the dataset is missing, or the configuration does not compose.
    pub fn key(&self) -> Result<RunKey, SessionError> {
        let schema = self.schema.as_ref().ok_or(SessionError::MissingSchema)?;
        let dataset = self.dataset.as_ref().ok_or(SessionError::MissingDataset)?;
        let config = self.config.compose().map_err(SessionError::Config)?;
        let config_digest = digest_of(&config);
        let suite = config.get("suite").and_then(Value::as_str).unwrap_or(&schema.output.name).to_string();
        Ok(RunKey::new(suite, &schema.output.name, schema.family().as_str(), config_digest, dataset.digest()))
    }

    /// **Did we already run this?** The runs recorded under this session's key.
    ///
    /// # Errors
    /// The schema or dataset is missing, the config does not compose, or the sink fails.
    pub fn already_ran(&self) -> Result<Vec<RunId>, SessionError> {
        let key = self.key()?;
        self.sink.already_ran(&key).map_err(SessionError::Sink)
    }

    /// Train the family the schema selects, recording the run through the sink.
    ///
    /// # Errors
    /// A missing schema/dataset, a dataset that does not match the family, or a sink failure.
    pub fn train(&mut self) -> Result<TrainReport, SessionError> {
        let schema = self.schema.clone().ok_or(SessionError::MissingSchema)?;
        let dataset = self.dataset.clone().ok_or(SessionError::MissingDataset)?;
        let config = self.config.compose().map_err(SessionError::Config)?;
        let params: BTreeMap<String, String> = config.iter().map(|(k, v)| (k.clone(), scalar_text(v))).collect();
        let key = self.key()?;
        let run_id = self.sink.begin(&key, &params).map_err(SessionError::Sink)?;
        for (name, value) in &params {
            self.sink.log_param(&run_id, name, value).map_err(SessionError::Sink)?;
        }
        let (metric_name, metric_value) = match schema.family() {
            ModelFamily::Ridge => {
                let DatasetVersion::Tabular { features, labels, .. } = &dataset else {
                    return Err(SessionError::Shape("a tabular schema needs a tabular dataset".to_string()));
                };
                let rows = features.len();
                let in_features = features.first().map_or(0, Vec::len);
                if rows == 0 || in_features == 0 {
                    return Err(SessionError::Shape("the tabular dataset is empty".to_string()));
                }
                let classes = labels.iter().copied().max().map_or(1, |m| m + 1);
                let x: Vec<f32> = features.iter().flatten().copied().collect();
                let y = one_hot(labels, classes);
                let ridge = config.get("train.ridge").and_then(Value::as_f64).unwrap_or(1e-3);
                let head = FoldTrainer::fit(&x, &y, rows, in_features, classes, ridge, true);
                let predicted = head.argmax(&x, rows);
                let correct = predicted.iter().zip(labels).filter(|(p, l)| p == l).count();
                let accuracy = correct as f64 / rows as f64;
                self.sink.log_metric(&run_id, "train_accuracy", accuracy, 0).map_err(SessionError::Sink)?;
                self.heads.insert(run_id.clone(), head);
                ("train_accuracy".to_string(), accuracy)
            }
            ModelFamily::CountLm => {
                let DatasetVersion::Text { bytes, .. } = &dataset else {
                    return Err(SessionError::Shape("a text schema needs a text dataset".to_string()));
                };
                let order = config.get("train.order").and_then(Value::as_u64).unwrap_or(3) as usize;
                let mut lm = CountLM::new(order);
                lm.fold(bytes);
                let bits_per_byte = lm.reader().bits_per_byte(bytes);
                self.sink.log_metric(&run_id, "bits_per_byte", bits_per_byte, 0).map_err(SessionError::Sink)?;
                ("bits_per_byte".to_string(), bits_per_byte)
            }
        };
        self.sink.finish(&run_id, RunStatus::Finished).map_err(SessionError::Sink)?;
        Ok(TrainReport { run_id, key, metric_name, metric_value })
    }

    /// Evaluate a trained run on another dataset version, recording the metric on the same run.
    ///
    /// # Errors
    /// The run has no stored head (it was not a ridge run), the evaluation set has the wrong shape,
    /// or the sink fails.
    pub fn evaluate(&mut self, run: &str, evaluation: &DatasetVersion) -> Result<EvalReport, SessionError> {
        let head = self.heads.get(run).ok_or_else(|| SessionError::UnknownRun(run.to_string()))?;
        let DatasetVersion::Tabular { features, labels, .. } = evaluation else {
            return Err(SessionError::Shape("ridge evaluation needs a tabular dataset".to_string()));
        };
        let rows = features.len();
        let x: Vec<f32> = features.iter().flatten().copied().collect();
        let predicted = head.argmax(&x, rows);
        let correct = predicted.iter().zip(labels).filter(|(p, l)| p == l).count();
        let accuracy = correct as f64 / rows.max(1) as f64;
        self.sink.log_metric(run, "eval_accuracy", accuracy, 0).map_err(SessionError::Sink)?;
        Ok(EvalReport { run_id: run.to_string(), metric_name: "eval_accuracy".to_string(), metric_value: accuracy })
    }

    /// Attach an artifact to a run.
    ///
    /// # Errors
    /// The sink fails.
    pub fn artifact(&mut self, run: &str, role: &str, bytes: &[u8]) -> Result<String, SessionError> {
        self.sink.log_artifact(run, role, bytes).map_err(SessionError::Sink)
    }

    /// A handle that writes metric steps to `run`.
    pub fn run(&mut self, run: &str) -> Run<'_, S> {
        Run { session: self, id: run.to_string() }
    }
}

/// One training run's outcome.
pub struct TrainReport {
    /// The run id.
    pub run_id: RunId,
    /// The key it was recorded under.
    pub key: RunKey,
    /// The headline metric's name.
    pub metric_name: String,
    /// Its value.
    pub metric_value: f64,
}

/// One evaluation's outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalReport {
    /// The run evaluated.
    pub run_id: RunId,
    /// The metric's name.
    pub metric_name: String,
    /// Its value.
    pub metric_value: f64,
}

/// A handle writing metric steps to one run.
pub struct Run<'a, S: RunSink> {
    session: &'a mut Session<S>,
    id: RunId,
}

impl<S: RunSink> Run<'_, S> {
    /// The run id.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Append a metric at a step.
    ///
    /// # Errors
    /// The sink fails.
    pub fn log_metric(&mut self, name: &str, value: f64, step: u64) -> Result<(), SessionError> {
        self.session.sink.log_metric(&self.id, name, value, step).map_err(SessionError::Sink)
    }

    /// Append a parameter.
    ///
    /// # Errors
    /// The sink fails.
    pub fn log_param(&mut self, name: &str, value: &str) -> Result<(), SessionError> {
        self.session.sink.log_param(&self.id, name, value).map_err(SessionError::Sink)
    }

    /// Append an artifact.
    ///
    /// # Errors
    /// The sink fails.
    pub fn artifact(&mut self, role: &str, bytes: &[u8]) -> Result<String, SessionError> {
        self.session.sink.log_artifact(&self.id, role, bytes).map_err(SessionError::Sink)
    }

    /// Close the run.
    ///
    /// # Errors
    /// The sink fails.
    pub fn finish(self) -> Result<(), SessionError> {
        self.session.sink.finish(&self.id, RunStatus::Finished).map_err(SessionError::Sink)
    }
}

/// Why a session call failed.
#[derive(Debug)]
pub enum SessionError {
    /// No schema was set.
    MissingSchema,
    /// No dataset version was set.
    MissingDataset,
    /// The configuration did not compose.
    Config(ConfigError),
    /// The dataset does not fit the family.
    Shape(String),
    /// The run is not in this session's trained heads.
    UnknownRun(String),
    /// The sink failed.
    Sink(SinkError),
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SessionError::MissingSchema => f.write_str("no schema: call Session::schema first"),
            SessionError::MissingDataset => f.write_str("no dataset version: call Session::dataset_version first"),
            SessionError::Config(e) => write!(f, "config: {e}"),
            SessionError::Shape(m) => f.write_str(m),
            SessionError::UnknownRun(id) => write!(f, "run `{id}` has no trained head in this session"),
            SessionError::Sink(e) => write!(f, "sink: {e}"),
        }
    }
}

impl std::error::Error for SessionError {}

/// A configuration's digest: the composed pairs, sorted, NUL-separated, FNV-1a hashed.
fn digest_of(config: &BTreeMap<String, Value>) -> String {
    let mut buf = Vec::new();
    for (key, value) in config {
        buf.extend_from_slice(key.as_bytes());
        buf.push(b'=');
        buf.extend_from_slice(scalar_text(value).as_bytes());
        buf.push(0);
    }
    format!("{:08x}", crate::auto::guard::fnv1a32(&buf))
}

/// A JSON scalar as the string a parameter carries.
fn scalar_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

// ── the in-process sink ────────────────────────────────────────────────────

/// A run kept by [`MemorySink`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MemoryRun {
    /// The key it was begun under.
    pub key: RunKey,
    /// Its parameters.
    pub params: BTreeMap<String, String>,
    /// Its metric steps, in the order they were logged.
    pub metrics: Vec<(String, f64, u64)>,
    /// Its artifacts by role.
    pub artifacts: BTreeMap<String, Vec<u8>>,
    /// How it ended.
    pub status: Option<RunStatus>,
}

/// A [`RunSink`] that keeps runs in process memory: the test double, and the sink for a caller
/// with no store yet.
#[derive(Clone, Debug, Default)]
pub struct MemorySink {
    runs: BTreeMap<RunId, MemoryRun>,
    by_key: BTreeMap<String, Vec<RunId>>,
    seq: u64,
}

impl MemorySink {
    /// One run, by id.
    #[must_use]
    pub fn run(&self, id: &str) -> Option<&MemoryRun> {
        self.runs.get(id)
    }

    /// The run ids recorded under a key.
    #[must_use]
    pub fn ids_for(&self, key: &RunKey) -> Vec<RunId> {
        self.by_key.get(&key.digest()).cloned().unwrap_or_default()
    }
}

impl RunSink for MemorySink {
    fn begin(&mut self, key: &RunKey, params: &BTreeMap<String, String>) -> SinkResult<RunId> {
        self.seq += 1;
        let id = format!("mem-{:08x}", self.seq);
        self.by_key.entry(key.digest()).or_default().push(id.clone());
        self.runs.insert(id.clone(), MemoryRun { key: key.clone(), params: params.clone(), ..MemoryRun::default() });
        Ok(id)
    }

    fn log_param(&mut self, run: &str, key: &str, value: &str) -> SinkResult<()> {
        if let Some(record) = self.runs.get_mut(run) {
            record.params.insert(key.to_string(), value.to_string());
        }
        Ok(())
    }

    fn log_metric(&mut self, run: &str, key: &str, value: f64, step: u64) -> SinkResult<()> {
        if let Some(record) = self.runs.get_mut(run) {
            record.metrics.push((key.to_string(), value, step));
        }
        Ok(())
    }

    fn log_artifact(&mut self, run: &str, role: &str, bytes: &[u8]) -> SinkResult<String> {
        if let Some(record) = self.runs.get_mut(run) {
            record.artifacts.insert(role.to_string(), bytes.to_vec());
        }
        Ok(format!("{:08x}", crate::auto::guard::fnv1a32(bytes)))
    }

    fn finish(&mut self, run: &str, status: RunStatus) -> SinkResult<()> {
        if let Some(record) = self.runs.get_mut(run) {
            record.status = Some(status);
        }
        Ok(())
    }

    fn already_ran(&self, key: &RunKey) -> SinkResult<Vec<RunId>> {
        Ok(self.ids_for(key))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        let base = serde_json::json!({
            "suite": "modelfold",
            "train": { "ridge": 0.001, "order": 3 },
            "data": { "source": "base" }
        });
        let mut config = Config::new(base).unwrap();
        config.group(
            "data",
            [
                ("base".to_string(), serde_json::json!({ "source": "base", "split": "train" })),
                ("held".to_string(), serde_json::json!({ "source": "held", "split": "eval" })),
            ],
        );
        config
    }

    fn tabular_schema() -> Schema {
        Schema::new(vec![Column::new("x0", ColumnKind::Tabular), Column::new("x1", ColumnKind::Tabular)], Column::new("label", ColumnKind::Tabular))
    }

    fn tabular_dataset() -> DatasetVersion {
        // y = 1 when x0 + x1 > 0, else 0: linearly separable, so the ridge head must fit it.
        let features = vec![vec![1.0, 1.0], vec![1.0, 0.5], vec![-1.0, -1.0], vec![-1.0, -0.5], vec![2.0, 2.0], vec![-2.0, -2.0]];
        let labels = vec![1, 1, 0, 0, 1, 0];
        DatasetVersion::tabular("tiny", "sha256:dataset", features, labels)
    }

    #[test]
    fn hydra_groups_compose_a_base_with_named_overrides() {
        let mut config = config();
        config.apply("data=held").apply("train.ridge=0.5");
        let composed = config.compose().unwrap();
        assert_eq!(composed.get("data.source"), Some(&serde_json::json!("held")));
        assert_eq!(composed.get("data.split"), Some(&serde_json::json!("eval")));
        assert_eq!(composed.get("train.ridge"), Some(&serde_json::json!(0.5)));
        assert_eq!(composed.get("suite"), Some(&serde_json::json!("modelfold")));
        // An unknown group option is refused, not ignored.
        let mut bad = config.clone();
        bad.apply("data=nope");
        assert!(matches!(bad.compose(), Err(ConfigError::UnknownOption(_))));
    }

    #[test]
    fn ludwig_declarative_columns_choose_the_family() {
        let tabular = serde_json::json!({
            "input_features": [ { "name": "x", "type": "number" } ],
            "output_feature": { "name": "y", "type": "category" }
        });
        assert_eq!(Schema::from_declarative(&tabular).unwrap().family(), ModelFamily::Ridge);
        let text = serde_json::json!({
            "input_features": [ { "name": "prompt", "type": "text" } ],
            "output_feature": { "name": "reply", "type": "text" }
        });
        assert_eq!(Schema::from_declarative(&text).unwrap().family(), ModelFamily::CountLm);
        let bad = serde_json::json!({ "input_features": [ { "name": "x", "type": "quantum" } ], "output_feature": { "name": "y", "type": "category" } });
        assert!(matches!(Schema::from_declarative(&bad), Err(SchemaError::Shape(_))));
    }

    #[test]
    fn one_training_run_lands_as_a_record_and_already_ran_finds_it() {
        let mut session = Session::open(MemorySink::default());
        session.config(config()).schema(tabular_schema()).dataset_version(tabular_dataset());
        assert!(session.already_ran().unwrap().is_empty(), "nothing has run yet");

        let report = session.train().unwrap();
        assert_eq!(report.key.model_id, "foldtrain.ridge");
        assert_eq!(report.key.target, "label");
        assert_eq!(report.key.dataset_digest, "sha256:dataset");
        assert!(report.metric_value >= 0.99, "the ridge head fits a separable set: {}", report.metric_value);

        // The run is queryable: params (the composed config), the metric step, and the fingerprint key.
        let stored = session.sink().run(&report.run_id).unwrap();
        assert_eq!(stored.params.get("train.ridge").map(String::as_str), Some("0.001"));
        assert!(stored.metrics.iter().any(|(name, value, step)| name == "train_accuracy" && *value >= 0.99 && *step == 0));
        assert_eq!(stored.status, Some(RunStatus::Finished));

        // A second invocation with the same config and dataset finds it by the same key.
        let mut second = Session::open(MemorySink::default());
        second.config(config()).schema(tabular_schema()).dataset_version(tabular_dataset());
        let first_key = second.key().unwrap();
        second.sink_mut().begin(&first_key, &BTreeMap::new()).unwrap();
        assert_eq!(second.already_ran().unwrap().len(), 1, "already_ran finds the prior run on a second invocation");

        // The Run handle writes metric steps onto the same record.
        let mut run = session.run(&report.run_id);
        run.log_metric("epoch_accuracy", 0.75, 1).unwrap();
        run.log_param("note", "handle").unwrap();
        run.finish().unwrap();
        let stored = session.sink().run(&report.run_id).unwrap();
        assert!(stored.metrics.iter().any(|(name, value, step)| name == "epoch_accuracy" && *value == 0.75 && *step == 1));
    }

    #[test]
    fn a_text_schema_trains_the_count_language_model() {
        let mut session = Session::open(MemorySink::default());
        session.schema(Schema::new(vec![Column::new("text", ColumnKind::Text)], Column::new("next", ColumnKind::Text)));
        session.dataset_version(DatasetVersion::text("corpus", "sha256:corpus", b"the quick brown fox jumps over the lazy dog. ".repeat(8)));
        let report = session.train().unwrap();
        assert_eq!(report.metric_name, "bits_per_byte");
        assert!(report.metric_value.is_finite());
        assert_eq!(report.key.model_id, "countlm");
    }

    #[test]
    fn a_missing_front_door_is_named() {
        let mut session = Session::open(MemorySink::default());
        assert!(matches!(session.train(), Err(SessionError::MissingSchema)));
        session.schema(tabular_schema());
        assert!(matches!(session.train(), Err(SessionError::MissingDataset)));
    }
}
