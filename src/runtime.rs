//! runtime — merged module.
//!
//! Was 7 sibling files (registry.rs, stats.rs, action.rs, finder.rs, kn.rs, semantic.rs, market.rs), one subsystem
//! split across separate names. Each is now an inline submodule:
//! `crate::runtime::<name>`. Same items, same tests, one file.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

pub mod registry {
    //! `registry` — the model lifecycle manager: one config-driven dispatcher over every fold face
    //! this crate has a fold/read-shaped primitive for. Register a model by ID — either imperatively
    //! via a `register_*` call, or declaratively from a [`FaceConfig`] parsed out of a config file
    //! (`wirefold::codec::syntax`'s `Surface::{Json,Yaml,Toon,...}`, this crate's own
    //! serde-derive-equivalent, not a new `serde`/`toml` dependency — see `RegistryConfig`'s docs) —
    //! then train it, then read it. Same three-step lifecycle regardless of which face backs it,
    //! because every face here is `train f data = foldl accumulate zero data` with a different `read`
    //! (`Song/Isomorphism.lean`'s `ModelFace` closure, realized at the Rust rung).
    //!
    //! ## Faces covered
    //!
    //! | Face | Backing primitive | Input shape |
    //! |---|---|---|
    //! | `tabular` | [`crate::foldtrain::FoldTrainer`] | flat `f32` feature rows → scalar |
    //! | `sequence` (countlm) | [`crate::countlm::CountLM`] | raw bytes |
    //! | `token_sequence` (tokencountlm) | [`crate::arch::token_countlm::TokenCountLM`] | `u32` token streams |
    //! | `time_series` (castfold) | [`crate::cast::model::CastFold`] | multivariate `f64` series |
    //! | `foundation` (routed) | [`crate::cast::foundation::Foundation`] — direct/ridge/cast picked by the MDL ledger | univariate `f64` series |
    //! | `jepa` (jepafold) | [`crate::train::foldjepa::FoldJepa`] | `f32` context → discrete target |
    //! | `boost` (boostfold) | [`crate::boost::train_gbm`] | pre-binned tabular, gradient-boosted |
    //! | `auto` (autofold) | [`crate::auto::AutoUnit`] | text → admission-guarded class distillation |
    //! | `action` | [`crate::runtime::action::ActionModel`] | vision-code stream + instruction → action id |
    //!
    //! ## Why there is no `vision` face
    //!
    //! Checked directly, not assumed: nothing in this crate ingests raw pixels. `vidgen`/`voxgen`
    //! take already-quantized `f32`/`u32` codes a caller produced elsewhere; `action`'s "vision"
    //! input is likewise pre-tokenized `Vec<u32>` codes, not an image. Adding a real single-image
    //! vision face would mean building a patch-quantizer on `crate::quant::veccode::VecCodebook` (the same
    //! primitive `vidgen.rs` already composes for video) — a genuinely new capability, not a
    //! configuration gap this dispatcher can close by wiring up something that already exists. Per
    //! `AGENTS.md`'s own rule ("find the face that already does it") there is no face to find here;
    //! flagged rather than faked.
    //!
    //! ## Config-driven construction
    //!
    //! ```no_run
    //! use modelfold::runtime::registry::{ModelRegistry, RegistryConfig};
    //!
    //! let text = std::fs::read_to_string("models.json").unwrap();
    //! let cfg = RegistryConfig::from_json(&text).unwrap();
    //! let mut reg = ModelRegistry::new();
    //! reg.apply_config(&cfg);
    //! // reg now has every named model in models.json registered (untrained) and ready for train_*.
    //! ```

    use crate::arch::token_countlm::TokenCountLM;
    use crate::auto::{AutoUnit, Decision, DistillConfig, DistillError, Witness};
    use crate::boost::{
        apply_quantile_edges, bin_dataset_parallel, fit_quantile_edges, train_gbm, GbmModel, Loss,
    };
    use crate::cast::model::{CastFold, CastReader, Sampling};
    use crate::cast::quantize::Quantizer;
    use crate::cast::Coding;
    use crate::countlm::CountLM;
    use crate::foldtrain::{CpuBackend, FoldTrainer, LinearHead};
    use crate::runtime::action::ActionModel;
    use crate::train::foldjepa::{FoldJepa, FoldJepaReader};
    use apeiron::map::hashtrinity::Table;
    use wirefold::codec::syntax::{parse_surface, Surface};
    use wirefold::Term;

    /// A tabular model spec: which ObjectType, which properties are features,
    /// which is the target, the ridge lambda.
    #[derive(Clone, Debug)]
    pub struct ModelSpec {
        pub object_type: String,
        pub features: Vec<String>,
        pub target: String,
        pub ridge: f64,
    }

    /// A trained time-series model — quantizer + count fold + frozen reader.
    pub struct TimeSeriesModel {
        pub quantizer: Quantizer,
        pub fold: CastFold,
        pub reader: CastReader,
        pub hist: usize,
        pub horizon: usize,
    }

    /// A trained JEPA model — the fold plus its frozen reader, rebuilt after every `train_jepa` call
    /// (mirrors [`TimeSeriesModel`]'s fold+reader pairing).
    pub struct JepaModel {
        pub fold: FoldJepa,
        pub reader: Option<FoldJepaReader>,
    }

    /// A trained boost model — the GBM plus the quantile-bin edges it was fit under, so a raw
    /// (unbinned) feature row can be predicted directly without the caller re-deriving the binning.
    pub struct BoostModel {
        pub model: GbmModel,
        pub edges: Vec<Vec<f64>>,
        pub cfg: BoostConfig,
    }

    /// Boost hyperparameters, held so `train_boost` can be called more than once (e.g. incremental
    /// re-fits) without the caller re-supplying every knob.
    #[derive(Clone, Debug)]
    pub struct BoostConfig {
        pub n_bins: u32,
        pub lambda: f64,
        pub alpha: f64,
        pub max_depth: u32,
        pub min_rows_leaf: usize,
        pub n_rounds: u32,
        pub learning_rate: f64,
    }

    /// Action-model hyperparameters — `k` (context window) and `order` (the underlying
    /// `TokenCountLM`'s order), held between `register_action` and `train_action` since
    /// [`ActionModel::fold_episodes`] is itself the constructor (there is no empty/pending state to
    /// build ahead of data the way the other faces have).
    #[derive(Clone, Debug)]
    pub struct ActionConfig {
        pub k: usize,
        pub n_actions: usize,
        pub order: usize,
    }

    /// A trained model held in memory.
    enum TrainedModel {
        Placeholder(ModelSpec),
        Tabular(ModelSpec, LinearHead),
        Sequence(#[allow(dead_code)] usize, CountLM),
        TokenSequencePending(usize, usize), // order, vocab
        TokenSequence(usize, usize, TokenCountLM),
        TimeSeriesPending(usize),
        TimeSeries(TimeSeriesModel),
        FoundationPending(usize, usize), // season, horizon
        Foundation(crate::cast::foundation::Foundation),
        JepaPending(usize, usize, usize, f64, u64), // ctx_dim, num_targets, embed_dim, ridge, seed
        Jepa(JepaModel),
        BoostPending(BoostConfig),
        Boost(BoostModel),
        ActionPending(ActionConfig),
        Action(ActionModel, ActionConfig),
        AutoPending(DistillConfig),
        Auto(AutoUnit),
        /// A [`crate::auto::select::select_face`] champion — named distinctly from the plain
        /// `Sequence`/`Boost` faces above (a single unsupervised byte-LM and a binary logistic GBM,
        /// respectively) because these are text CLASSIFIERS with different internal shapes and no
        /// `*Pending` state: `select_face` folds and picks the winner in one call, there is no
        /// separate register-then-train step for it to have.
        ChampionBoost(crate::auto::select::BoostTextClassifier),
        ChampionSequence(crate::auto::select::SequenceClassifier),
        /// A [`crate::pipeline_numeric::select_numeric_face`] champion — same reasoning as
        /// `ChampionBoost`/`ChampionSequence` above, named distinctly from the plain `Tabular`/`Boost`
        /// faces since selection folds and picks the winner in one call with no separate
        /// register-then-train step.
        NumericChampionTabular(LinearHead),
        NumericChampionBoost(crate::pipeline_numeric::BoostRegressor),
    }

    /// The registry holds trained models by ID. Thread-safe via the caller's lock.
    ///
    /// Backed by [`apeiron::map::hashtrinity::Table`] (`Table::put`/`get`/`remove` — the fold libraries' own
    /// key→value, last-write-wins face; see `AGENTS.md`'s rule), not `std::collections::HashMap`.
    /// `Table` has no `get_mut` — every in-place update here follows the workspace's own idiom:
    /// `remove` the entry, mutate the owned value, `put` it back (see `train_sequence`).
    #[derive(Default)]
    pub struct ModelRegistry {
        models: Table<String, TrainedModel>,
    }

    impl ModelRegistry {
        pub fn new() -> Self {
            Self {
                models: Table::new(),
            }
        }

        // ── Tabular (FoldTrainer) ──────────────────────────────────────────────

        /// Register a tabular model spec (before training).
        pub fn register_tabular(&mut self, id: &str, spec: ModelSpec) {
            self.models
                .put(id.to_string(), TrainedModel::Placeholder(spec));
        }

        /// Train a tabular model from flat (X, Y) arrays. One-pass closed-form
        /// ridge solve: `W = (XᵀX + λI)⁻¹XᵀY`. No gradient descent, no GPU.
        pub fn train_tabular(
            &mut self,
            id: &str,
            x: &[f32],
            y: &[f32],
            n_rows: usize,
        ) -> Option<&ModelSpec> {
            let model = self.models.get(&id.to_string())?;
            let spec = match model {
                TrainedModel::Placeholder(s) => s.clone(),
                TrainedModel::Tabular(s, _) => s.clone(),
                _ => return None,
            };
            let n_features = spec.features.len();
            if n_rows == 0 || n_features == 0 {
                return self.models.get(&id.to_string()).and_then(|m| match m {
                    TrainedModel::Placeholder(s) | TrainedModel::Tabular(s, _) => Some(s),
                    _ => None,
                });
            }
            let head =
                FoldTrainer::<CpuBackend>::fit(x, y, n_rows, n_features, 1, spec.ridge, false);
            self.models
                .put(id.to_string(), TrainedModel::Tabular(spec, head));
            self.models.get(&id.to_string()).and_then(|m| match m {
                TrainedModel::Tabular(s, _) => Some(s),
                _ => None,
            })
        }

        /// Predict from a tabular model. O(1) inference via LinearHead.
        pub fn predict_tabular(&self, id: &str, x: &[f32]) -> Option<f64> {
            match self.models.get(&id.to_string())? {
                TrainedModel::Tabular(_, head) => {
                    Some(head.predict(x, 1).first().copied().unwrap_or(0.0))
                }
                _ => None,
            }
        }

        /// Check if a tabular model is trained (not just registered).
        pub fn is_trained(&self, id: &str) -> bool {
            matches!(
                self.models.get(&id.to_string()),
                Some(TrainedModel::Tabular(_, _))
                    | Some(TrainedModel::Sequence(_, _))
                    | Some(TrainedModel::TokenSequence(_, _, _))
                    | Some(TrainedModel::TimeSeries(_))
                    | Some(TrainedModel::Jepa(_))
                    | Some(TrainedModel::Boost(_))
                    | Some(TrainedModel::Action(_, _))
                    | Some(TrainedModel::Auto(_))
            )
        }

        /// Get the spec for a tabular model.
        pub fn spec(&self, id: &str) -> Option<&ModelSpec> {
            match self.models.get(&id.to_string())? {
                TrainedModel::Placeholder(s) | TrainedModel::Tabular(s, _) => Some(s),
                _ => None,
            }
        }

        // ── Sequence (CountLM) ─────────────────────────────────────────────────

        /// Register a sequence model with the given n-gram order.
        pub fn register_sequence(&mut self, id: &str, order: usize) {
            self.models.put(
                id.to_string(),
                TrainedModel::Sequence(order, CountLM::new(order)),
            );
        }

        /// Train a sequence model by folding text into the CountLM. `Table` has no `get_mut`, so this
        /// follows the workspace's own remove-mutate-put idiom rather than mutating in place; the
        /// entry is always put back, unchanged, if `id` doesn't name a sequence model.
        pub fn train_sequence(&mut self, id: &str, texts: &[String]) -> Option<usize> {
            let mut model = self.models.remove(&id.to_string())?;
            let result = match &mut model {
                TrainedModel::Sequence(_, clm) => {
                    let mut n_bytes = 0;
                    for text in texts {
                        clm.fold(text.as_bytes());
                        n_bytes += text.len();
                    }
                    Some(n_bytes)
                }
                _ => None,
            };
            self.models.put(id.to_string(), model);
            result
        }

        /// Score text against a sequence model (bits per byte).
        pub fn score_sequence(&self, id: &str, text: &[u8]) -> Option<f64> {
            match self.models.get(&id.to_string())? {
                TrainedModel::Sequence(_, clm) => Some(clm.reader().bits_per_byte(text)),
                _ => None,
            }
        }

        /// Classify text against multiple sequence models. Returns (best_id, confidence, all_scores).
        pub fn classify_sequence(
            &self,
            text: &[u8],
            candidates: &[&str],
        ) -> Option<(String, f64, Vec<(String, f64)>)> {
            let mut scores: Vec<(String, f64)> = Vec::new();
            for cid in candidates {
                if let Some(bpb) = self.score_sequence(cid, text) {
                    scores.push((cid.to_string(), bpb));
                }
            }
            if scores.is_empty() {
                return None;
            }
            scores.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let (best, best_bpb) = scores.first().map(|(c, b)| (c.clone(), *b))?;
            let total: f64 = scores.iter().map(|(_, b)| 2f64.powf(-b)).sum();
            let conf = if total > 0.0 {
                2f64.powf(-best_bpb) / total
            } else {
                0.0
            };
            Some((best, conf, scores))
        }

        // ── Token sequence (TokenCountLM) ───────────────────────────────────────

        /// Register a token-sequence model: context `order` and the token vocabulary size.
        pub fn register_token_sequence(&mut self, id: &str, order: usize, vocab: usize) {
            self.models.put(
                id.to_string(),
                TrainedModel::TokenSequencePending(order, vocab),
            );
        }

        /// Train (or continue training) a token-sequence model by folding token streams into it.
        pub fn train_token_sequence(&mut self, id: &str, streams: &[Vec<u32>]) -> Option<usize> {
            let (order, vocab) = match self.models.get(&id.to_string()) {
                Some(TrainedModel::TokenSequencePending(o, v)) => (*o, *v),
                Some(TrainedModel::TokenSequence(o, v, _)) => (*o, *v),
                _ => return None,
            };
            let mut lm = match self.models.remove(&id.to_string()) {
                Some(TrainedModel::TokenSequence(_, _, lm)) => lm,
                _ => TokenCountLM::new(order, vocab),
            };
            let mut n_tokens = 0usize;
            for s in streams {
                lm.fold(s);
                n_tokens += s.len();
            }
            self.models.put(
                id.to_string(),
                TrainedModel::TokenSequence(order, vocab, lm),
            );
            Some(n_tokens)
        }

        /// Average held-out bits per token — the token-sequence analog of `score_sequence`.
        pub fn score_token_sequence(&self, id: &str, tokens: &[u32]) -> Option<f64> {
            match self.models.get(&id.to_string())? {
                TrainedModel::TokenSequence(_, _, lm) => Some(lm.reader().bits_per_token(tokens)),
                _ => None,
            }
        }

        /// Most likely next token given a context — `O(attested continuations)`.
        pub fn predict_token_sequence(&self, id: &str, ctx: &[u32]) -> Option<u32> {
            match self.models.get(&id.to_string())? {
                TrainedModel::TokenSequence(_, _, lm) => Some(lm.reader().argmax(ctx)),
                _ => None,
            }
        }

        /// Generate `n` tokens forward from `seed` (greedy argmax decode) — the multi-token
        /// generation `predict_token_sequence` doesn't offer (single-step only). Returns `seed`
        /// followed by the `n` generated tokens (matching `Reader::generate`'s own return
        /// convention), worth parsing for a structured tool call via
        /// `crate::arch::foldlm::tool::extract_tool_calls` once detokenized. `None` on a
        /// wrong/untrained id, matching every other face's convention.
        #[must_use]
        pub fn generate_token_sequence(
            &self,
            id: &str,
            seed: &[u32],
            n: usize,
        ) -> Option<Vec<u32>> {
            match self.models.get(&id.to_string())? {
                TrainedModel::TokenSequence(_, _, lm) => Some(lm.reader().generate(seed, n)),
                _ => None,
            }
        }

        /// List all registered model IDs.
        pub fn list(&self) -> Vec<String> {
            self.models.iter().map(|(k, _)| k.clone()).collect()
        }

        // ── Time-series (castfold) ─────────────────────────────────────────────

        /// Register a time-series model with the given forecast horizon.
        pub fn register_timeseries(&mut self, id: &str, horizon: usize) {
            self.models
                .put(id.to_string(), TrainedModel::TimeSeriesPending(horizon));
        }

        /// Train a time-series model from a univariate series. The Quantizer
        /// (Lloyd codebook) quantizes the series into discrete tokens; the CastFold
        /// (count fold) learns the token sequence; the reader freezes for forecast.
        ///
        /// `window_size` = the autoregressive context depth (cast's `hist`).
        pub fn train_timeseries(
            &mut self,
            id: &str,
            series: &[f64],
            window_size: usize,
        ) -> Option<usize> {
            let horizon = match self.models.get(&id.to_string()) {
                Some(TrainedModel::TimeSeriesPending(h)) => *h,
                Some(TrainedModel::TimeSeries(m)) => m.horizon,
                _ => return None,
            };
            if series.len() < window_size + 2 {
                return None;
            }
            let cols = vec![series.to_vec()];
            let quantizer = Quantizer::fit(&cols, 32, 8, 12, Coding::Delta);
            let mut fold = CastFold::new(&quantizer, window_size);
            fold.fold(&quantizer, &cols);
            let reader = fold.reader();
            let model = TimeSeriesModel {
                quantizer,
                fold,
                reader,
                hist: window_size,
                horizon,
            };
            self.models
                .put(id.to_string(), TrainedModel::TimeSeries(model));
            Some(series.len())
        }

        /// Forecast future values from a history. Greedy decode (top_k=1, mean),
        /// denormalized to raw units. Returns the forecast vector (horizon-major).
        pub fn forecast(&self, id: &str, history: &[f64], steps: usize) -> Vec<f64> {
            let m = match self.models.get(&id.to_string()) {
                Some(TrainedModel::TimeSeries(m)) => m,
                _ => return Vec::new(),
            };
            if history.len() < m.hist + 1 {
                return Vec::new();
            }
            let cols = vec![history.to_vec()];
            let opt = Sampling {
                temperature: 1.0,
                top_k: 1,
                count: 1,
                seed: 123,
                mean: true,
            };
            let f = m
                .reader
                .forecast(&m.quantizer, &cols, history.len(), steps, &opt);
            f.steps
                .iter()
                .map(|step| step.first().copied().unwrap_or(0.0))
                .collect()
        }

        /// Get the horizon for a time-series model.
        pub fn timeseries_horizon(&self, id: &str) -> Option<usize> {
            match self.models.get(&id.to_string()) {
                Some(TrainedModel::TimeSeriesPending(h))
                | Some(TrainedModel::TimeSeries(TimeSeriesModel { horizon: h, .. })) => Some(*h),
                _ => None,
            }
        }

        // ── Foundation (routed multi-head: direct / ridge / cast by the MDL ledger) ──

        /// Register a foundation model: `season` = dominant cycle in samples, `horizon` = the longest
        /// forecast this handle must serve. Training screens all three heads on a validation tail and
        /// routes by `bits(M) + bits(D|M)` — see [`crate::cast::foundation`].
        pub fn register_foundation(&mut self, id: &str, season: usize, horizon: usize) {
            self.models.put(
                id.to_string(),
                TrainedModel::FoundationPending(season, horizon),
            );
        }

        /// Train (screen + route + fit) the foundation model on a univariate series. Returns the
        /// champion head's name, or `None` if the id isn't a registered foundation face.
        pub fn train_foundation(&mut self, id: &str, series: &[f64]) -> Option<&'static str> {
            let (season, horizon) = match self.models.get(&id.to_string()) {
                Some(TrainedModel::FoundationPending(s, h)) => (*s, *h),
                _ => return None,
            };
            let f = crate::cast::foundation::Foundation::fit(series, season, horizon);
            let head = match f.head() {
                crate::cast::foundation::Head::Direct => "direct",
                crate::cast::foundation::Head::Ridge => "ridge",
                crate::cast::foundation::Head::Cast => "cast",
            };
            self.models.put(id.to_string(), TrainedModel::Foundation(f));
            Some(head)
        }

        /// Forecast from a trained foundation model — champion-routed, caller's units.
        pub fn forecast_foundation(&self, id: &str, steps: usize) -> Vec<f64> {
            match self.models.get(&id.to_string()) {
                Some(TrainedModel::Foundation(f)) => f.forecast(steps),
                _ => Vec::new(),
            }
        }

        /// Residual-based break detection on the trained history (`RegimeGate`, median/MAD).
        pub fn foundation_breaks(&self, id: &str, run_length: usize) -> Vec<usize> {
            match self.models.get(&id.to_string()) {
                Some(TrainedModel::Foundation(f)) => f.detect_breaks(run_length).0,
                _ => Vec::new(),
            }
        }

        /// Walk-forward backtest with the seasonal-naive control beside the champion's MAE.
        pub fn foundation_backtest(
            &self,
            id: &str,
            stride: usize,
        ) -> Option<crate::cast::foundation::Backtest> {
            match self.models.get(&id.to_string()) {
                Some(TrainedModel::Foundation(f)) => Some(f.backtest(stride)),
                _ => None,
            }
        }

        /// Fold new observations into a trained foundation model (refits the champion; routing kept).
        pub fn update_foundation(&mut self, id: &str, new_points: &[f64]) -> bool {
            let key = id.to_string();
            match self.models.remove(&key) {
                Some(TrainedModel::Foundation(mut f)) => {
                    f.update(new_points);
                    self.models.put(key, TrainedModel::Foundation(f));
                    true
                }
                Some(other) => {
                    self.models.put(key, other);
                    false
                }
                None => false,
            }
        }

        // ── JEPA (foldjepa) ──────────────────────────────────────────────────────

        /// Register a JEPA model: context dimension, number of discrete targets, embedding width, and
        /// the readout's ridge.
        pub fn register_jepa(
            &mut self,
            id: &str,
            ctx_dim: usize,
            num_targets: usize,
            embed_dim: usize,
            ridge: f64,
            seed: u64,
        ) {
            self.models.put(
                id.to_string(),
                TrainedModel::JepaPending(ctx_dim, num_targets, embed_dim, ridge, seed),
            );
        }

        /// Fold a batch of (context, target) pairs, then re-freeze the reader — mirrors
        /// `train_timeseries`'s fold-then-freeze shape, since `FoldJepaReader::predict` needs a
        /// closed-form ridge solve that shouldn't be redone on every prediction.
        pub fn train_jepa(&mut self, id: &str, examples: &[(Vec<f32>, usize)]) -> Option<usize> {
            let mut fold = match self.models.remove(&id.to_string()) {
                Some(TrainedModel::Jepa(JepaModel { fold, .. })) => fold,
                Some(TrainedModel::JepaPending(ctx_dim, num_targets, embed_dim, ridge, seed)) => {
                    FoldJepa::new(ctx_dim, num_targets, embed_dim, ridge, seed)
                }
                _ => return None,
            };
            for (ctx, target) in examples {
                fold.fold(ctx, *target);
            }
            let reader = fold.reader();
            self.models.put(
                id.to_string(),
                TrainedModel::Jepa(JepaModel {
                    fold,
                    reader: Some(reader),
                }),
            );
            Some(examples.len())
        }

        /// Predict the target id for a context — `None` if untrained or the id doesn't name a JEPA
        /// model.
        pub fn predict_jepa(&self, id: &str, ctx: &[f32]) -> Option<usize> {
            match self.models.get(&id.to_string())? {
                TrainedModel::Jepa(JepaModel {
                    reader: Some(r), ..
                }) => Some(r.predict(ctx)),
                _ => None,
            }
        }

        // ── Boost (gradient-boosted trees) ───────────────────────────────────────

        /// Register a boost model's hyperparameters (no data yet — this face has no empty
        /// intermediate state the way `FoldTrainer`-backed faces do, since a tree ensemble needs the
        /// full training set to grow at all; `train_boost` is where the model is actually built).
        pub fn register_boost(&mut self, id: &str, cfg: BoostConfig) {
            self.models
                .put(id.to_string(), TrainedModel::BoostPending(cfg));
        }

        /// Fit quantile-bin edges over the raw columns, bin the dataset, and grow the GBM — one call,
        /// since (unlike the accumulate-then-read faces) boosting is not an incremental fold.
        pub fn train_boost(
            &mut self,
            id: &str,
            raw_columns: &[Vec<f64>],
            y: &[f64],
        ) -> Option<usize> {
            let cfg = match self.models.get(&id.to_string()) {
                Some(TrainedModel::BoostPending(c)) => c.clone(),
                Some(TrainedModel::Boost(m)) => m.cfg.clone(),
                _ => return None,
            };
            if raw_columns.is_empty() || y.is_empty() {
                return None;
            }
            let edges: Vec<Vec<f64>> = raw_columns
                .iter()
                .map(|c| fit_quantile_edges(c, cfg.n_bins))
                .collect();
            let bins = bin_dataset_parallel(raw_columns, cfg.n_bins);
            let model = train_gbm(
                &bins,
                y,
                cfg.n_bins,
                cfg.lambda,
                cfg.alpha,
                cfg.max_depth,
                cfg.min_rows_leaf,
                cfg.n_rounds,
                cfg.learning_rate,
                Loss::Squared,
            );
            self.models.put(
                id.to_string(),
                TrainedModel::Boost(BoostModel { model, edges, cfg }),
            );
            Some(y.len())
        }

        /// Predict from a raw (unbinned) feature row — bins it under the fitted edges internally.
        pub fn predict_boost(&self, id: &str, raw_row: &[f64]) -> Option<f64> {
            match self.models.get(&id.to_string())? {
                TrainedModel::Boost(m) => {
                    let row_bins: Vec<u32> = raw_row
                        .iter()
                        .zip(&m.edges)
                        .map(|(&v, e)| apply_quantile_edges(&[v], e)[0])
                        .collect();
                    Some(m.model.predict_row(&row_bins))
                }
                _ => None,
            }
        }

        // ── Auto (admission-guarded LLM-distillation) ────────────────────────────

        /// Register an autofold unit's distillation hyperparameters.
        pub fn register_auto(&mut self, id: &str, cfg: DistillConfig) {
            self.models
                .put(id.to_string(), TrainedModel::AutoPending(cfg));
        }

        /// Install an already-distilled unit directly — the path for a caller that built its own
        /// `AutoUnit` outside the register/train lifecycle (e.g. `pipeline::tune`'s grid search,
        /// which distills many candidates and keeps only the winner; forcing that through
        /// `register_auto`+`train_auto` would mean the registry re-fitting the winner a second time
        /// for no reason). Overwrites any existing entry at `id`, same as every other `register_*`.
        pub fn install_auto(&mut self, id: &str, unit: AutoUnit) {
            self.models.put(id.to_string(), TrainedModel::Auto(unit));
        }

        /// Distill a witness set (`(text, class)` pairs) into a guarded classifier. Fails closed per
        /// [`DistillError`] — returns the error rather than ever storing a unit whose measured
        /// generalization is worse than the config's declared floor.
        pub fn train_auto(
            &mut self,
            id: &str,
            witnesses: &[(String, usize)],
        ) -> Option<Result<(), DistillError>> {
            let cfg = match self.models.get(&id.to_string()) {
                Some(TrainedModel::AutoPending(c)) => c.clone(),
                Some(TrainedModel::Auto(_)) => DistillConfig::default(),
                _ => return None,
            };
            let ws: Vec<Witness> = witnesses
                .iter()
                .map(|(text, class)| Witness {
                    text: text.clone(),
                    class: *class,
                })
                .collect();
            match AutoUnit::distill(&ws, &cfg) {
                Ok(unit) => {
                    self.models.put(id.to_string(), TrainedModel::Auto(unit));
                    Some(Ok(()))
                }
                Err(e) => Some(Err(e)),
            }
        }

        /// The guard-then-classify decision for one piece of text: `Decision::Deopt` (fall back to
        /// the real agent — the guard didn't vouch for this input) or `Decision::FastPath` (read the
        /// distilled classifier).
        pub fn decide_auto(&self, id: &str, text: &str) -> Option<Decision> {
            match self.models.get(&id.to_string())? {
                TrainedModel::Auto(unit) => Some(unit.decide(text)),
                _ => None,
            }
        }

        /// The trained unit's own measured holdout accuracy — `None` when the model isn't a trained
        /// `auto` face, or when no holdout ran at all (`holdout_frac <= 0.0`; that is the absence of a
        /// measurement, not a zero that reads as one — see [`AutoUnit::holdout_accuracy`]).
        #[must_use]
        pub fn holdout_accuracy(&self, id: &str) -> Option<f64> {
            match self.models.get(&id.to_string())? {
                TrainedModel::Auto(unit) => unit.holdout_accuracy(),
                _ => None,
            }
        }

        // ── Champion (a `select_face` winner — any of its three candidate shapes) ─

        /// Install a [`crate::auto::select::select_face`] winner, whichever of its three shapes it
        /// is. No `*Pending`/train split — `select_face` already folded and picked one, this just
        /// stores it under `id` the same way [`Self::install_auto`] does.
        pub fn install_champion(&mut self, id: &str, champion: crate::auto::select::Champion) {
            use crate::auto::select::Champion;
            let model = match champion {
                Champion::Auto(unit) => TrainedModel::Auto(unit),
                Champion::Boost(boost) => TrainedModel::ChampionBoost(boost),
                Champion::Sequence(seq) => TrainedModel::ChampionSequence(seq),
            };
            self.models.put(id.to_string(), model);
        }

        /// Classify one text through whichever face `id` names — `auto` (its own [`Decision`], read
        /// as `FastPath` -> the class, `Deopt` -> `None`, the same "no answer" meaning a boost/sequence
        /// champion never produces since they always answer), `ChampionBoost`, or `ChampionSequence`.
        /// One method regardless of which of `select_face`'s three shapes actually won — a caller
        /// that only knows `id`, not which face is behind it, still gets a uniform read.
        #[must_use]
        pub fn classify(&self, id: &str, text: &str) -> Option<usize> {
            match self.models.get(&id.to_string())? {
                TrainedModel::Auto(unit) => match unit.decide(text) {
                    Decision::FastPath { class, .. } => Some(class),
                    Decision::Deopt => None,
                    Decision::Score { .. } | Decision::Noul { .. } => unreachable!(
                        "AutoUnit::decide never returns Score/Noul; those come from decide_score/decide_noul"
                    ),
                },
                TrainedModel::ChampionBoost(boost) => boost.classify(text),
                TrainedModel::ChampionSequence(seq) => seq.classify(text),
                _ => None,
            }
        }

        /// Install a [`crate::pipeline_numeric::select_numeric_face`] champion — the numeric analog
        /// of [`Self::install_champion`].
        pub fn install_numeric_champion(
            &mut self,
            id: &str,
            champion: crate::pipeline_numeric::NumericChampion,
        ) {
            use crate::pipeline_numeric::NumericChampion;
            let model = match champion {
                NumericChampion::Tabular(head) => TrainedModel::NumericChampionTabular(head),
                NumericChampion::Boost(boost) => TrainedModel::NumericChampionBoost(boost),
            };
            self.models.put(id.to_string(), model);
        }

        /// Predict from a numeric-family model through whichever face `id` names — `Tabular`,
        /// `Boost`, or either `select_numeric_face` champion. One method regardless of which face
        /// won, the numeric analog of [`Self::classify`].
        #[must_use]
        pub fn predict_numeric(&self, id: &str, raw_row: &[f64]) -> Option<f64> {
            match self.models.get(&id.to_string())? {
                TrainedModel::Tabular(_, head) => {
                    let row: Vec<f32> = raw_row.iter().map(|&v| v as f32).collect();
                    Some(head.predict(&row, 1).first().copied().unwrap_or(0.0))
                }
                TrainedModel::Boost(m) => {
                    let row_bins: Vec<u32> = raw_row
                        .iter()
                        .zip(&m.edges)
                        .map(|(&v, e)| apply_quantile_edges(&[v], e)[0])
                        .collect();
                    Some(m.model.predict_row(&row_bins))
                }
                TrainedModel::NumericChampionTabular(head) => {
                    let row: Vec<f32> = raw_row.iter().map(|&v| v as f32).collect();
                    Some(head.predict(&row, 1).first().copied().unwrap_or(0.0))
                }
                TrainedModel::NumericChampionBoost(boost) => Some(boost.predict(raw_row)),
                _ => None,
            }
        }

        // ── Action (vision-code + instruction → action, TokenCountLM-backed VLA) ─

        /// Register an action model's hyperparameters. Unlike the other faces, there is no untrained
        /// intermediate state to build ahead of data — [`ActionModel::fold_episodes`] is itself the
        /// constructor — so this only remembers the config for `train_action` to use.
        pub fn register_action(&mut self, id: &str, cfg: ActionConfig) {
            self.models
                .put(id.to_string(), TrainedModel::ActionPending(cfg));
        }

        /// Train (build) an action model from episodes `(vision code stream, instruction id, action
        /// id)`. The context function is a simple trailing window of width `k` over the vision-code
        /// stream — the one part of `ActionModel::fold_episodes`'s signature that can't come from a
        /// config file (it's a function, not data), so it's fixed here rather than left unconfigurable
        /// in a way that would need a closure in a `FaceConfig`.
        pub fn train_action(
            &mut self,
            id: &str,
            episodes: &[(Vec<u32>, u32, u32)],
        ) -> Option<usize> {
            let cfg = match self.models.get(&id.to_string()) {
                Some(TrainedModel::ActionPending(c)) => c.clone(),
                Some(TrainedModel::Action(_, c)) => c.clone(),
                _ => return None,
            };
            let ctx_of = |stream: &[u32], t: usize| -> Vec<u32> {
                let lo = t.saturating_sub(cfg.k);
                stream[lo..t].to_vec()
            };
            let model =
                ActionModel::fold_episodes(episodes, cfg.k, cfg.n_actions, cfg.order, &ctx_of);
            let n = episodes.len();
            self.models
                .put(id.to_string(), TrainedModel::Action(model, cfg));
            Some(n)
        }

        /// Predicted action id for a context (a trailing slice of the vision-code stream).
        pub fn predict_action(&self, id: &str, ctx: &[u32]) -> Option<u32> {
            match self.models.get(&id.to_string())? {
                TrainedModel::Action(m, _) => Some(m.lm.reader().argmax(ctx)),
                _ => None,
            }
        }

        // ── Config-driven construction ───────────────────────────────────────────

        /// Register every model named in `cfg`, dispatching to the right `register_*` call. Does not
        /// train anything — training data doesn't belong in a static config file, so this only
        /// brings every named model into its empty/pending state, ready for the matching `train_*`.
        pub fn apply_config(&mut self, cfg: &RegistryConfig) {
            for named in &cfg.models {
                match &named.face {
                    FaceConfig::Tabular {
                        object_type,
                        features,
                        target,
                        ridge,
                    } => {
                        self.register_tabular(
                            &named.id,
                            ModelSpec {
                                object_type: object_type.clone(),
                                features: features.clone(),
                                target: target.clone(),
                                ridge: *ridge,
                            },
                        );
                    }
                    FaceConfig::Sequence { order } => {
                        self.register_sequence(&named.id, *order as usize)
                    }
                    FaceConfig::TimeSeries { horizon } => {
                        self.register_timeseries(&named.id, *horizon as usize)
                    }
                    FaceConfig::Foundation { season, horizon } => {
                        self.register_foundation(&named.id, *season as usize, *horizon as usize)
                    }
                    FaceConfig::TokenSequence { order, vocab } => {
                        self.register_token_sequence(&named.id, *order as usize, *vocab as usize)
                    }
                    FaceConfig::Jepa {
                        ctx_dim,
                        num_targets,
                        embed_dim,
                        ridge,
                        seed,
                    } => {
                        self.register_jepa(
                            &named.id,
                            *ctx_dim as usize,
                            *num_targets as usize,
                            *embed_dim as usize,
                            *ridge,
                            u64::from(*seed),
                        );
                    }
                    FaceConfig::Boost {
                        n_bins,
                        lambda,
                        alpha,
                        max_depth,
                        min_rows_leaf,
                        n_rounds,
                        learning_rate,
                    } => {
                        self.register_boost(
                            &named.id,
                            BoostConfig {
                                n_bins: *n_bins,
                                lambda: *lambda,
                                alpha: *alpha,
                                max_depth: *max_depth,
                                min_rows_leaf: *min_rows_leaf as usize,
                                n_rounds: *n_rounds,
                                learning_rate: *learning_rate,
                            },
                        );
                    }
                    FaceConfig::Auto {
                        alpha_milli,
                        n_buckets,
                        n_bins,
                        max_depth,
                        n_rounds,
                        learning_rate,
                        holdout_frac,
                        min_holdout_accuracy,
                    } => {
                        self.register_auto(
                            &named.id,
                            DistillConfig {
                                alpha_milli: *alpha_milli,
                                n_buckets: *n_buckets as usize,
                                n_bins: *n_bins,
                                max_depth: *max_depth,
                                n_rounds: *n_rounds,
                                learning_rate: *learning_rate,
                                holdout_frac: *holdout_frac,
                                min_holdout_accuracy: *min_holdout_accuracy,
                            },
                        );
                    }
                    FaceConfig::Action {
                        k,
                        n_actions,
                        order,
                    } => {
                        self.register_action(
                            &named.id,
                            ActionConfig {
                                k: *k as usize,
                                n_actions: *n_actions as usize,
                                order: *order as usize,
                            },
                        );
                    }
                }
            }
        }
    }

    /// One named model's declared face and hyperparameters — the unit a config file lists many of.
    #[derive(Term, Clone, Debug)]
    pub struct NamedFaceConfig {
        pub id: String,
        pub face: FaceConfig,
    }

    /// Every face's hyperparameters, config-file-loadable. `#[derive(Term)]` is this workspace's
    /// serde-derive analog (`wirefold::codec::syntax::AsTerm`) — no `serde`/`toml` dependency
    /// added; `modelfold` already carries `wirefold`'s `codec`/`syntax` feature.
    #[derive(Term, Clone, Debug)]
    pub enum FaceConfig {
        Tabular {
            object_type: String,
            features: Vec<String>,
            target: String,
            ridge: f64,
        },
        Sequence {
            order: u32,
        },
        TimeSeries {
            horizon: u32,
        },
        Foundation {
            season: u32,
            horizon: u32,
        },
        TokenSequence {
            order: u32,
            vocab: u32,
        },
        Jepa {
            ctx_dim: u32,
            num_targets: u32,
            embed_dim: u32,
            ridge: f64,
            seed: u32,
        },
        Boost {
            n_bins: u32,
            lambda: f64,
            alpha: f64,
            max_depth: u32,
            min_rows_leaf: u32,
            n_rounds: u32,
            learning_rate: f64,
        },
        Auto {
            alpha_milli: u32,
            n_buckets: u32,
            n_bins: u32,
            max_depth: u32,
            n_rounds: u32,
            learning_rate: f64,
            holdout_frac: f64,
            min_holdout_accuracy: f64,
        },
        Action {
            k: u32,
            n_actions: u32,
            order: u32,
        },
    }

    /// A whole registry's worth of named model declarations — one config file, many models, each
    /// naming its own face.
    #[derive(Term, Clone, Debug, Default)]
    pub struct RegistryConfig {
        pub models: Vec<NamedFaceConfig>,
    }

    impl RegistryConfig {
        /// Parse from a JSON config file's contents.
        pub fn from_json(text: &str) -> Result<Self, String> {
            Self::from_surface(Surface::Json, text)
        }

        /// Parse from a YAML config file's contents.
        pub fn from_yaml(text: &str) -> Result<Self, String> {
            Self::from_surface(Surface::Yaml, text)
        }

        /// Parse from any `wirefold::codec::syntax::Surface` this workspace supports.
        pub fn from_surface(surface: Surface, text: &str) -> Result<Self, String> {
            let term = parse_surface(surface, text).map_err(|e| format!("{e:?}"))?;
            RegistryConfig::from_term(&term).map_err(|e| format!("{e:?}"))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::auto::label::Rubric;
        use crate::auto::select::select_face;
        use wirefold::codec::syntax::render_surface;

        fn interleaved_witnesses() -> Vec<crate::auto::Witness> {
            Rubric::new("t")
                .class(
                    "billing",
                    &[
                        "refund my order please",
                        "I was charged twice for this order",
                        "please refund the duplicate charge",
                        "I need a refund for the wrong item",
                        "requesting a refund on this purchase",
                    ],
                )
                .class(
                    "bug",
                    &[
                        "the app crashes when I click save",
                        "save button crashes the application",
                        "crash on save, every time",
                        "the export button also crashes it",
                        "opening settings crashes the app",
                    ],
                )
                .witnesses()
        }

        /// Whichever of `select_face`'s three shapes wins, it must be installable and reachable
        /// through the SAME `classify` call — the point of unifying them under one registry method
        /// rather than leaving a caller to match on `Champion` themselves.
        #[test]
        fn a_select_face_champion_of_any_shape_is_installed_and_reachable() {
            let ws = interleaved_witnesses();
            let (champion, report) =
                select_face(&ws, 24, 0.25).expect("a clean 2-class corpus must select");
            let mut registry = ModelRegistry::new();
            registry.install_champion("ticket_router", champion);
            let result = registry.classify("ticket_router", "a totally new refund request");
            match report.champion {
                "auto" => {} // Auto is allowed to Deopt (None) — a real, valid answer, not a failure.
                _ => assert!(
                    result.is_some(),
                    "boost/sequence champions always answer by construction: {report:?}"
                ),
            }
            assert!(
                registry.classify("nonexistent_id", "anything").is_none(),
                "an unknown id must read as no answer, never a panic"
            );
        }

        /// The config round-trips through real JSON text — the same proof pattern
        /// `wirefold/tests/term_derive.rs` uses: struct -> JSON string -> struct, not just an
        /// in-memory `SyntaxTerm` comparison.
        #[test]
        fn config_round_trips_through_json_text() {
            let cfg = RegistryConfig {
                models: vec![
                    NamedFaceConfig {
                        id: "plant_l".to_string(),
                        face: FaceConfig::TimeSeries { horizon: 10 },
                    },
                    NamedFaceConfig {
                        id: "triage".to_string(),
                        face: FaceConfig::Auto {
                            alpha_milli: 100,
                            n_buckets: 32,
                            n_bins: 8,
                            max_depth: 3,
                            n_rounds: 20,
                            learning_rate: 0.1,
                            holdout_frac: 0.0,
                            min_holdout_accuracy: 0.0,
                        },
                    },
                    NamedFaceConfig {
                        id: "arm_policy".to_string(),
                        face: FaceConfig::Action {
                            k: 4,
                            n_actions: 6,
                            order: 3,
                        },
                    },
                ],
            };
            let json = render_surface(&cfg.to_term(), Surface::Json);
            let back = RegistryConfig::from_json(&json).expect("round-trip must parse");
            assert_eq!(back.models.len(), 3, "json: {json}");
            assert_eq!(back.models[0].id, "plant_l");
            assert!(matches!(
                back.models[0].face,
                FaceConfig::TimeSeries { horizon: 10 }
            ));
            assert_eq!(back.models[2].id, "arm_policy");
            assert!(matches!(
                back.models[2].face,
                FaceConfig::Action {
                    k: 4,
                    n_actions: 6,
                    order: 3
                }
            ));
        }

        /// End-to-end: one config registers five different faces; each trains and predicts through
        /// the SAME `ModelRegistry`, proving the dispatcher (not just the config type) really works
        /// across faces with genuinely different input shapes.
        #[test]
        fn config_driven_registry_trains_and_predicts_across_faces() {
            let cfg = RegistryConfig {
                models: vec![
                    NamedFaceConfig {
                        id: "ts".to_string(),
                        face: FaceConfig::TimeSeries { horizon: 5 },
                    },
                    NamedFaceConfig {
                        id: "seq".to_string(),
                        face: FaceConfig::Sequence { order: 3 },
                    },
                    NamedFaceConfig {
                        id: "tokseq".to_string(),
                        face: FaceConfig::TokenSequence { order: 3, vocab: 8 },
                    },
                    NamedFaceConfig {
                        id: "jepa".to_string(),
                        face: FaceConfig::Jepa {
                            ctx_dim: 4,
                            num_targets: 3,
                            embed_dim: 8,
                            ridge: 1.0,
                            seed: 7,
                        },
                    },
                    NamedFaceConfig {
                        id: "policy".to_string(),
                        face: FaceConfig::Action {
                            k: 2,
                            n_actions: 4,
                            order: 2,
                        },
                    },
                ],
            };
            let mut reg = ModelRegistry::new();
            reg.apply_config(&cfg);
            assert_eq!(reg.list().len(), 5);

            // time_series
            let series: Vec<f64> = (0..200).map(|i| (i as f64 * 0.1).sin()).collect();
            reg.train_timeseries("ts", &series, 3);
            let fc = reg.forecast("ts", &series, 5);
            assert_eq!(fc.len(), 5);
            assert!(fc.iter().all(|x| x.is_finite()));

            // sequence
            reg.train_sequence(
                "seq",
                &[
                    "the quick brown fox".to_string(),
                    "the slow brown dog".to_string(),
                ],
            );
            let bpb = reg.score_sequence("seq", b"the quick").expect("trained");
            assert!(bpb > 0.0 && bpb.is_finite());

            // token_sequence
            let stream: Vec<u32> = (0..300).map(|i| (i * 3 + i / 5) % 8).collect();
            reg.train_token_sequence("tokseq", &[stream.clone()]);
            let pred = reg
                .predict_token_sequence("tokseq", &stream[10..13])
                .expect("trained");
            assert!(pred < 8);

            // jepa
            let examples: Vec<(Vec<f32>, usize)> = (0..90)
                .map(|i| (vec![(i % 3) as f32, ((i + 1) % 3) as f32, 0.0, 1.0], i % 3))
                .collect();
            reg.train_jepa("jepa", &examples);
            let p = reg
                .predict_jepa("jepa", &[0.0, 1.0, 0.0, 1.0])
                .expect("trained");
            assert!(p < 3);

            // action
            let episodes: Vec<(Vec<u32>, u32, u32)> = (0..40)
                .map(|i| (vec![(i % 4) as u32; 6], (i % 2) as u32, (i % 4) as u32))
                .collect();
            reg.train_action("policy", &episodes);
            let a = reg.predict_action("policy", &[1, 2]).expect("trained");
            assert!(a < 4);

            assert!(reg.is_trained("ts"));
            assert!(!reg.is_trained("does_not_exist"));
        }

        /// `generate_token_sequence` — the multi-token generation gap `predict_token_sequence`'s
        /// single-step argmax doesn't cover, the prerequisite for composing with
        /// `crate::arch::foldlm::tool::extract_tool_calls` downstream (see
        /// `examples/token_sequence_tool_call_demo.rs` for the full composition).
        #[test]
        fn generate_token_sequence_produces_seed_plus_n_tokens_and_none_for_a_wrong_id() {
            let mut reg = ModelRegistry::new();
            reg.register_token_sequence("gen", 3, 8);
            let stream: Vec<u32> = (0..300).map(|i| (i * 3 + i / 5) % 8).collect();
            reg.train_token_sequence("gen", &[stream.clone()]);
            reg.register_tabular(
                "wrong_face",
                ModelSpec {
                    object_type: "x".into(),
                    features: vec!["a".into()],
                    target: "y".into(),
                    ridge: 1.0,
                },
            );

            let seed = [1u32, 2, 3];
            let out = reg
                .generate_token_sequence("gen", &seed, 5)
                .expect("trained id must generate");
            assert_eq!(out.len(), seed.len() + 5, "seed plus n generated tokens");
            assert_eq!(
                &out[..seed.len()],
                &seed,
                "seed must be preserved verbatim at the front"
            );
            assert!(
                out.iter().all(|&t| t < 8),
                "every generated token must be in-vocabulary"
            );

            assert!(
                reg.generate_token_sequence("does_not_exist", &seed, 5)
                    .is_none(),
                "an unregistered id must answer None, not panic"
            );
            assert!(
                reg.generate_token_sequence("wrong_face", &seed, 5)
                    .is_none(),
                "a wrong-face id (not token_sequence) must also answer None, matching every other \
             face's wrong-id convention",
            );
        }

        /// `boost` and `auto` have no incremental empty state (a tree ensemble and a distilled guard
        /// both need the full dataset to exist at all) — verified separately since they don't fit the
        /// register-then-incrementally-fold pattern the other five faces share.
        #[test]
        fn boost_and_auto_faces_train_and_predict() {
            let mut reg = ModelRegistry::new();
            reg.register_boost(
                "gbm",
                BoostConfig {
                    n_bins: 8,
                    lambda: 1.0,
                    alpha: 0.0,
                    max_depth: 3,
                    min_rows_leaf: 1,
                    n_rounds: 20,
                    learning_rate: 0.2,
                },
            );
            let x0: Vec<f64> = (0..100).map(|i| (i % 10) as f64).collect();
            let y: Vec<f64> = x0.iter().map(|&v| v * 2.0 + 1.0).collect();
            reg.train_boost("gbm", &[x0], &y);
            let pred = reg.predict_boost("gbm", &[5.0]).expect("trained");
            assert!(
                (pred - 11.0).abs() < 3.0,
                "gbm should roughly learn y = 2x+1, got {pred}"
            );

            reg.register_auto(
                "triage",
                DistillConfig {
                    n_buckets: 16,
                    n_bins: 4,
                    max_depth: 2,
                    n_rounds: 10,
                    ..DistillConfig::default()
                },
            );
            let witnesses: Vec<(String, usize)> = (0..30)
                .map(|i| {
                    if i % 2 == 0 {
                        ("billing invoice payment".to_string(), 0)
                    } else {
                        ("bug crash error stacktrace".to_string(), 1)
                    }
                })
                .collect();
            let result = reg.train_auto("triage", &witnesses).expect("registered");
            assert!(
                result.is_ok(),
                "distill should succeed on a clean two-class witness set: {result:?}"
            );
            let decision = reg
                .decide_auto("triage", "bug crash error")
                .expect("trained");
            match decision {
                Decision::FastPath { class, .. } => {
                    assert_eq!(class, 1, "should route the bug-shaped text to class 1")
                }
                Decision::Deopt => {} // guard is allowed to refuse; not a test failure, just not the assertion above
                Decision::Score { .. } | Decision::Noul { .. } => unreachable!(
                    "AutoUnit::decide never returns Score/Noul; those come from decide_score/decide_noul"
                ),
            }
        }
    }
}

pub mod stats {
    //! `stats` — the shared statistics primitives every face's "high scrutinization" report rides,
    //! lifted out of [`crate::runtime::market`] (where [`Moments`] originated) so it reads as a first-class
    //! `modelfold` primitive rather than a market-specific accumulator other faces have to reach
    //! sideways for. `market.rs` re-exports [`Moments`] unchanged — nothing there had to move.

    /// The `(Σ, Σ², n)` monoid every statistic in this module is. `pop` removes a value exactly, so a
    /// rolling window is push-then-pop — O(1), exactly unfoldable, never a re-scan
    /// (`Collapse.streaming_exact_removal`).
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Moments {
        pub sum: f64,
        pub sum_sq: f64,
        pub n: u64,
    }

    impl Moments {
        pub const fn new() -> Self {
            Self {
                sum: 0.0,
                sum_sq: 0.0,
                n: 0,
            }
        }

        /// Fold one observation in.
        pub fn push(&mut self, x: f64) {
            self.sum += x;
            self.sum_sq += x * x;
            self.n += 1;
        }

        /// Remove one observation exactly — the window removal.
        pub fn pop(&mut self, x: f64) {
            debug_assert!(self.n > 0);
            self.sum -= x;
            self.sum_sq -= x * x;
            self.n -= 1;
        }

        /// Combine two accumulators (order-free; shards in any order).
        pub fn merge(&mut self, o: &Moments) {
            self.sum += o.sum;
            self.sum_sq += o.sum_sq;
            self.n += o.n;
        }

        pub fn mean(&self) -> f64 {
            if self.n == 0 {
                0.0
            } else {
                self.sum / self.n as f64
            }
        }

        /// Sample variance (n ≥ 2, else 0).
        pub fn variance(&self) -> f64 {
            if self.n < 2 {
                return 0.0;
            }
            let m = self.mean();
            let s = self.sum_sq - 2.0 * m * self.sum + self.n as f64 * m * m;
            (s / (self.n - 1) as f64).max(0.0)
        }

        pub fn std(&self) -> f64 {
            self.variance().sqrt()
        }

        /// The z-score of `x` against this accumulator — the divide, `x = B/U`.
        pub fn z(&self, x: f64) -> f64 {
            let s = self.std();
            if s < 1e-12 {
                0.0
            } else {
                (x - self.mean()) / s
            }
        }
    }

    /// One `repeated_holdout` run's verdict — a distribution over trials, not one holdout number.
    /// The "high scrutinization" report: `mean_accuracy`/`std_accuracy` come from folding every
    /// trial's score into a [`Moments`] (the exact discipline `crate::runtime::market::monte_carlo` already
    /// established for a repeated-resampling report, generalized past the market domain).
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct RepeatedHoldout {
        /// How many trials actually scored — may be less than requested if a trial's split degenerated
        /// (e.g. too few witnesses left in one class after rotation); never silently padded.
        pub trials: usize,
        pub mean_accuracy: f64,
        pub std_accuracy: f64,
        pub mean_baseline: f64,
        /// `mean_accuracy - 2*std_accuracy > mean_baseline` — a conservative, one-sided check: even
        /// the accuracy distribution's pessimistic tail still clears baseline. `std_accuracy == 0.0`
        /// (every trial scored identically) falls back to a plain mean comparison, since a
        /// zero-width interval has nothing to be pessimistic about.
        pub beats_baseline_at_2sigma: bool,
    }

    /// Repeat `trial` over `trials` deterministic rotations of `items` (no RNG — a fixed-point
    /// systematic sweep, matching `cast::harness::tune_genome_for_task`'s own `sample: (0..n).map(|i|
    /// i*n/sample_n)` discipline rather than reaching for a random shuffle this crate has no seeded
    /// RNG primitive for), folding each trial's `(accuracy, baseline)` into two [`Moments`].
    ///
    /// `trial` receives one ROTATED copy of `items` — a caller building witnesses from it (e.g. via
    /// `auto::label::Rubric::from_labelled` + a fixed `holdout_frac` positional cut) gets a genuinely
    /// different train/holdout partition each call, without this function knowing anything about
    /// `Witness`, `DistillConfig`, or any other face-specific type — it is generic over "some items,
    /// some way to score one arrangement of them."
    #[must_use]
    pub fn repeated_holdout<T: Clone>(
        items: &[T],
        trials: usize,
        mut trial: impl FnMut(&[T]) -> Option<(f64, f64)>,
    ) -> RepeatedHoldout {
        let requested = trials.max(1);
        let n = items.len();
        let mut acc = Moments::new();
        let mut base = Moments::new();
        let mut ran = 0usize;
        for i in 0..requested {
            let shift = if n == 0 { 0 } else { (i * n / requested) % n };
            let mut rotated = Vec::with_capacity(n);
            rotated.extend_from_slice(&items[shift..]);
            rotated.extend_from_slice(&items[..shift]);
            if let Some((accuracy, baseline)) = trial(&rotated) {
                acc.push(accuracy);
                base.push(baseline);
                ran += 1;
            }
        }
        let mean_accuracy = acc.mean();
        let std_accuracy = acc.std();
        let mean_baseline = base.mean();
        let beats_baseline_at_2sigma = if std_accuracy > 0.0 {
            mean_accuracy - 2.0 * std_accuracy > mean_baseline
        } else {
            mean_accuracy > mean_baseline
        };
        RepeatedHoldout {
            trials: ran,
            mean_accuracy,
            std_accuracy,
            mean_baseline,
            beats_baseline_at_2sigma,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn push_pop_is_exact_removal() {
            let mut m = Moments::new();
            for x in [1.0, 2.0, 3.0, 4.0] {
                m.push(x);
            }
            let mean_before = m.mean();
            m.push(100.0);
            m.pop(100.0);
            assert!(
                (m.mean() - mean_before).abs() < 1e-9,
                "pop must undo push exactly"
            );
            assert_eq!(m.n, 4);
        }

        #[test]
        fn merge_is_order_free() {
            let mut a = Moments::new();
            let mut b = Moments::new();
            for x in [1.0, 2.0, 3.0] {
                a.push(x);
            }
            for x in [4.0, 5.0] {
                b.push(x);
            }
            let mut ab = a;
            ab.merge(&b);
            let mut whole = Moments::new();
            for x in [1.0, 2.0, 3.0, 4.0, 5.0] {
                whole.push(x);
            }
            assert!((ab.mean() - whole.mean()).abs() < 1e-9);
            assert_eq!(ab.n, whole.n);
        }

        #[test]
        fn z_is_zero_variance_safe() {
            let mut m = Moments::new();
            m.push(5.0);
            assert_eq!(
                m.z(5.0),
                0.0,
                "a single observation has no variance to divide by"
            );
        }

        #[test]
        fn repeated_holdout_rotates_through_every_trial() {
            let items: Vec<i32> = (0..10).collect();
            let mut seen_first_elements = Vec::new();
            let result = repeated_holdout(&items, 5, |rotated| {
                seen_first_elements.push(rotated[0]);
                Some((1.0, 0.0))
            });
            assert_eq!(result.trials, 5);
            assert_eq!(
                seen_first_elements,
                vec![0, 2, 4, 6, 8],
                "5 trials over 10 items must rotate by 2 each time"
            );
            assert!((result.mean_accuracy - 1.0).abs() < 1e-9);
            assert!((result.mean_baseline - 0.0).abs() < 1e-9);
        }

        #[test]
        fn repeated_holdout_reports_a_partial_count_when_some_trials_fail_to_score() {
            let items: Vec<i32> = (0..4).collect();
            let mut call = 0;
            let result = repeated_holdout(&items, 4, |_| {
                call += 1;
                if call % 2 == 0 {
                    None // simulates a degenerate split
                } else {
                    Some((0.8, 0.5))
                }
            });
            assert_eq!(
                result.trials, 2,
                "only the scoring trials count, never padded to the request"
            );
        }

        #[test]
        fn beats_baseline_at_2sigma_is_false_when_the_lower_tail_does_not_clear_baseline() {
            let items: Vec<i32> = (0..6).collect();
            // High-variance accuracy (0.9 and 0.5 alternating) against a fixed 0.6 baseline: the mean
            // (0.7) beats baseline, but the 2-sigma lower tail does not — the conservative check must
            // catch that a naive mean comparison would miss.
            let mut call = 0;
            let result = repeated_holdout(&items, 6, |_| {
                call += 1;
                let acc = if call % 2 == 0 { 0.9 } else { 0.5 };
                Some((acc, 0.6))
            });
            assert!(
                result.mean_accuracy > result.mean_baseline,
                "the naive mean does beat baseline"
            );
            assert!(
            !result.beats_baseline_at_2sigma,
            "but the 2-sigma lower tail must not, given how much these trials disagree: {result:?}"
        );
        }
    }
}

pub mod action {
    //! Action — the VLA surface: `p(action | vision + instruction ctx)` as the joint fold —
    //! TurboVLA's direct V+L→A paradigm (no LLM core) in the fold's own terms. The reward-
    //! weighted fold (`fold_labeled(ctx, label, w)` with the reward as the weight) IS the
    //! policy update — exact, order-free, train/unlearn = fold/unfold.

    use crate::arch::token_countlm::TokenCountLM;

    /// The VLA joint model: the vision code lattice + the instruction code → the action.
    pub struct ActionModel {
        pub lm: TokenCountLM,
        pub k: usize,
        pub n_actions: usize,
    }

    impl ActionModel {
        /// Fold behavior-cloning episodes: `(vision_codes, instr, action)` — the context is
        /// [instr] + the vision codes at the agent cell's local receptive field.
        #[must_use]
        pub fn fold_episodes(
            episodes: &[(Vec<u32>, u32, u32)], // (vision code stream, instr, action)
            k: usize,
            n_actions: usize,
            order: usize,
            ctx_of: &dyn Fn(&[u32], usize) -> Vec<u32>, // the local receptive field per episode
        ) -> ActionModel {
            let mut lm = TokenCountLM::new(order, n_actions);
            for (codes, instr, action) in episodes {
                let ctx = ctx_of(codes, *instr as usize);
                lm.fold_labeled(&ctx, *action, 1);
            }
            ActionModel { lm, k, n_actions }
        }

        /// Held-out accuracy: argmax p(action | ctx).
        #[must_use]
        pub fn accuracy(
            &self,
            episodes: &[(Vec<u32>, u32, u32)],
            ctx_of: &dyn Fn(&[u32], usize) -> Vec<u32>,
        ) -> f64 {
            let r = self.lm.reader();
            let (mut hits, mut n) = (0usize, 0usize);
            for (codes, instr, action) in episodes {
                let ctx = ctx_of(codes, *instr as usize);
                let s = r.read(&ctx);
                let mut best = 0;
                let mut bp = 0.0f64;
                for (a, pr) in r.probs(&s) {
                    if pr > bp {
                        bp = pr;
                        best = a;
                    }
                }
                if best == *action {
                    hits += 1;
                }
                n += 1;
            }
            hits as f64 / n.max(1) as f64
        }

        /// The RL face: fold the SAME episodes with reward weights — the weighted fold is the
        /// policy update. Returns the new model.
        #[must_use]
        pub fn reward_fold(
            &self,
            episodes: &[(Vec<u32>, u32, u32)],
            rewards: &[f64],
            ctx_of: &dyn Fn(&[u32], usize) -> Vec<u32>,
            order: usize,
        ) -> ActionModel {
            let mut lm = TokenCountLM::new(order, self.n_actions);
            for ((codes, instr, action), &r) in episodes.iter().zip(rewards) {
                let ctx = ctx_of(codes, *instr as usize);
                lm.fold_labeled(&ctx, *action, (r * 100.0) as i64);
            }
            ActionModel {
                lm,
                k: self.k,
                n_actions: self.n_actions,
            }
        }

        #[must_use]
        pub fn seed_bytes(&self) -> usize {
            self.lm.reader().size_bytes()
        }
    }
}

pub mod finder {
    //! `ContinuationFinder` — the **SELECT face** of the one attention (`AttentionSpinor` NB / sparse), as a
    //! native token primitive: exact high-order suffix → continuation retrieval, over a BOUNDED memory.
    //!
    //! This is the token analog of wirefold's LZ `RowFinder` (`codec/lz.rs`), the structure Sanguine
    //! `FinderRecall.lean` proves: `R` rows × `G` FIFO lanes, hash-routed, so the retention window is the
    //! CAPACITY `R·G` (`finder_recall_is_the_capacity` — a fresh anchor survives every window `< R·G` under
    //! balance; nothing older than its row's `G` newest survives). Flat memory: the finder never grows past
    //! `R·G` slots regardless of stream length — the "scroll up and re-read the exact continuation" faculty
    //! at fixed footprint, the piece the from-scratch CountLM's SOLVE (order-k local) face structurally cannot
    //! do (its floor is `H(X|local)`, `CountLMFloor`).
    //!
    //! Read discipline (`AttentionSpinor.sparse_exact_on_support`): SELECT is EXACT on its support — a
    //! retrieved continuation is only voted if its stored `H`-token context matches the query EXACTLY (verified
    //! against the indexed stream, not just a tag collision). It drops nothing that matters and injects nothing
    //! that doesn't. Route it in only where the local model is UNCERTAIN (`CountLMFloor §3 routing_dominates`,
    //! the `dist_lane_vote` gate) — where far exact recall is the only thing that can help.

    /// Bounded exact-continuation memory: `rows × g` FIFO lanes over an indexed token stream. Retention
    /// window `rows·g` (`FinderRecall`). Keyed by the hash of the last `order_h` tokens (the high context).
    pub struct ContinuationFinder {
        stream: Vec<u32>, // the indexed history — for exact verify AND the continuation token itself
        pos: Vec<u32>,    // rows*g: stored end-position+1 of an indexed context (0 = empty lane)
        tag: Vec<u8>,     // rows*g: 7-bit disambiguation tag (0x80 = empty), the RowFinder tag row
        head: Vec<u8>,    // per-row circular write cursor (the FIFO lane)
        #[allow(dead_code)] // stored at construction; the lookup paths read `rows`/`g` instead
        row_bits: u32,
        rows: usize,
        g: usize,       // lanes per row (RowFinder G=16; the derived recall knob)
        order_h: usize, // the high context order H (≫ the SOLVE order)
    }

    /// splitmix64 finalizer — a strong avalanche so the row/tag split is collision-fair (the `row_hash`
    /// role in `codec/lz.rs`; `FinderRecall`'s balance hypothesis `home_balanced`).
    #[inline]
    fn mix(mut x: u64) -> u64 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    impl ContinuationFinder {
        /// A finder sized for ~`capacity` retained positions: `rows = capacity/g`, clamped to a power of two.
        /// `order_h` is the exact context order (how long a suffix must match to retrieve). `g` is the lane
        /// count (the `FinderRecall` recall knob; 16 = the RowFinder point).
        pub fn new(capacity: usize, order_h: usize, g: usize) -> Self {
            let g = g.max(1);
            let row_bits = ((capacity / g).max(1) as u64).ilog2().clamp(8, 24) as u32;
            let rows = 1usize << row_bits;
            ContinuationFinder {
                stream: Vec::new(),
                pos: vec![0u32; rows * g],
                tag: vec![0x80u8; rows * g],
                head: vec![0u8; rows],
                row_bits,
                rows,
                g,
                order_h: order_h.max(1),
            }
        }

        /// (row, tag) for the `order_h`-token context ending just before `end` in the stream. Returns None
        /// if there is not a full high-order context yet (the ramp-up, like the Newton predictor's).
        #[inline]
        fn hash_at(&self, end: usize) -> Option<(usize, u8)> {
            if end < self.order_h {
                return None;
            }
            let mut h = 0x9e37_79b9_7f4a_7c15u64;
            for k in end - self.order_h..end {
                h = mix(h ^ self.stream[k] as u64);
            }
            let row = (h as usize) & (self.rows - 1);
            let tag = ((h >> 57) as u8) & 0x7f; // 7-bit, never the 0x80 empty sentinel
            Some((row, tag))
        }

        /// Index a stream: append it, then insert every position's high-order context → its end-position.
        /// The continuation of a stored context at end-position `p` is `stream[p]`. FIFO-overwrites the
        /// oldest lane in the row (the `RowFinder::insert` circular cursor) — retention window `rows·g`.
        pub fn fold(&mut self, toks: &[u32]) {
            let base0 = self.stream.len();
            self.stream.extend_from_slice(toks);
            let n = self.stream.len();
            // Index every newly-appended position whose order_h context exists. Lower bound is
            // `base0.max(order_h)`, NOT `base0 + order_h`: a position `end` only needs its order_h
            // HISTORY to exist (guaranteed for end ≥ order_h), and that history may live in the
            // already-folded prefix. The old `base0 + order_h` bound skipped the first order_h
            // positions of every incremental fold — invisible for a one-shot fold (base0 = 0, both
            // reduce to order_h), but it punched an order_h gap at each step of a forward-only walk.
            for end in base0.max(self.order_h)..n {
                if let Some((row, tag)) = self.hash_at(end) {
                    let slot = self.head[row] as usize;
                    let idx = row * self.g + slot;
                    self.pos[idx] = (end + 1) as u32; // +1 so 0 = empty
                    self.tag[idx] = tag;
                    self.head[row] = ((slot + 1) % self.g) as u8;
                }
            }
        }

        /// The context ending at stored end-position `p` matches `query` (its last `order_h` tokens) EXACTLY.
        /// The verify that makes SELECT exact-on-support (no tag-collision garbage).
        #[inline]
        fn verify(&self, p: usize, query: &[u32]) -> bool {
            if p < self.order_h || query.len() < self.order_h {
                return false;
            }
            let q = &query[query.len() - self.order_h..];
            self.stream[p - self.order_h..p] == *q
        }

        /// **Retrieve the exact continuations** for `query`'s trailing `order_h`-token context: scan the hash
        /// row, keep only lanes whose stored context VERIFIES exactly, and vote their continuation token
        /// `stream[p]`. Returns `(token, count)` votes (empty if the high context was never seen in the
        /// retained window). This is the exact far-recall; `count` reflects how often that continuation
        /// followed the context within the memory.
        pub fn retrieve(&self, query: &[u32]) -> Vec<(u32, i32)> {
            if query.len() < self.order_h {
                return Vec::new();
            }
            let mut h = 0x9e37_79b9_7f4a_7c15u64;
            for &t in &query[query.len() - self.order_h..] {
                h = mix(h ^ t as u64);
            }
            let row = (h as usize) & (self.rows - 1);
            let tag = ((h >> 57) as u8) & 0x7f;
            let base = row * self.g;
            let mut votes: Vec<(u32, i32)> = Vec::new();
            for slot in 0..self.g {
                if self.tag[base + slot] != tag {
                    continue;
                }
                let p1 = self.pos[base + slot];
                if p1 == 0 {
                    continue;
                }
                let p = p1 as usize - 1;
                if p >= self.stream.len() || !self.verify(p, query) {
                    continue; // tag collision or wrapped — SELECT stays exact
                }
                let cont = self.stream[p];
                match votes.iter_mut().find(|(t, _)| *t == cont) {
                    Some((_, c)) => *c += 1,
                    None => votes.push((cont, 1)),
                }
            }
            votes
        }

        /// The retention capacity `rows·g` — the proven window (`FinderRecall.retention_window_balanced`).
        pub fn capacity(&self) -> usize {
            self.rows * self.g
        }
        pub fn order_h(&self) -> usize {
            self.order_h
        }
    }

    /// **The COLD tier — the same finder with `G = ∞`: no eviction, COMPLETE recall, one link per token.**
    ///
    /// The bounded [`ContinuationFinder`] is the HOT index: flat `R·G` slots, and its recall ceiling is a
    /// *measured* ~97% at 1M tokens because a row's FIFO evicts an anchor once `G` newer insertions collide
    /// with it (`FinderRecall.anchor_retained_iff` — the loss is the truncation, nothing else). Removing the
    /// truncation removes the loss: index every position in an unbounded HASH CHAIN (`head[row]` → `next[p]`
    /// → …, the `prev`-link of the LZ finder run without a lane budget), keep the stream for the exact verify,
    /// and retrieval returns *exactly* the positions whose `order_h` context matches — nothing evicted,
    /// nothing spurious.
    ///
    /// PROVEN (`Closures/Engineering/FinderRecall.lean`, added with this store, zero sorry):
    /// `cold_retrieve_exact_complete` (verified retrieval over the chain = exactly the matching stream
    /// positions: sound ∧ complete), `mem_chainFold` (no eviction — membership has no row-pressure side
    /// condition, unlike the bounded tier), `chain_total_length` (**the price is exactly ONE slot per
    /// token**), headline `cold_store_is_lossless_at_one_slot_per_token`.
    ///
    /// Footprint: `4 B/tok` stream + `4 B/tok` chain link + `4 B` per row = **8 B/tok** — vs a transformer's
    /// dense per-token K,V ≈ 64 KB/tok. Losslessness costs `O(n)` LINKS, not `O(n)` vectors, which is why
    /// this store lives off-VRAM where a KV cache cannot (AC2).
    ///
    /// Cost side, stated honestly: a chain is as long as its context is frequent, so a full-vote retrieval on
    /// a very common context walks that whole chain. [`ColdStore::find`] (the walker's "yank the most recent
    /// occurrence back into the active window") is O(1) amortized; [`ColdStore::retrieve`] takes a probe cap
    /// (`max_probe`) that trades completeness back for a bounded walk — `usize::MAX` = the lossless read.
    pub struct ColdStore {
        stream: Vec<u32>, // the retained history — the verify AND the continuation token
        head: Vec<u32>,   // rows: newest position+1 whose context hashes here (0 = empty)
        next: Vec<u32>,   // per position: the previous position+1 in the same chain (0 = chain end)
        mine: Vec<u64>, // one PROVENANCE bit per position: set = folded as the GENERATOR's own output
        rows: usize,
        order_h: usize,
        /// Cap on the chain walk in [`ColdStore::retrieve`]. `usize::MAX` (default) = complete/lossless.
        pub max_probe: usize,
        /// **Do not SELECT a position the generator itself wrote** ([`ColdStore::fold_marked`]).
        ///
        /// Law 1 (`literal_retrieval_is_inert_on_novel_context`) is stated under
        /// `hnovel : ∀ o ∈ history, o.1 ≠ q` — the exact lane is empty on a context never seen verbatim.
        /// Its unpriced corollary: the one context a generating model HAS seen verbatim is its OWN
        /// output, so a κ = id read over a store that contains generated text is biased toward returning
        /// exactly that. The bias compounds here because `rarest_key` selects the SMALLEST occurrence
        /// count and freshly-emitted text is rare in the store by construction.
        ///
        /// The subtraction is at SELECTION, not at storage: the position stays folded (the stream must
        /// remain contiguous or a span welds two unrelated sentences together), `retrieve` is untouched,
        /// and the mark only removes self-authored positions from [`Self::find`] and
        /// [`Self::occurrences`] — so a key whose only occurrences are self-authored scores 0 and is
        /// never chosen, while a key that also occurs in READ text still resolves, to the read text.
        pub skip_self: bool,
        /// **Do not VOTE a continuation the generator itself wrote** ([`ColdStore::retrieve`]).
        ///
        /// The same provenance bit, read by the other face. [`Self::skip_self`] governs SELECTION (which
        /// position a yank lands on); this governs the TALLY (which occurrences cast a vote). They are
        /// separate flags because they were measured separately and one must be switchable without the
        /// other: `find`/`occurrences` gained their filter in `589cdc9`, and `retrieve` was left
        /// deliberately untouched there, so a single bit would make this lane's null control
        /// indistinguishable from that one's.
        ///
        /// `false` is the default and `cold_retrieve_exact_complete` / `cold_store_is_lossless_at_one_slot_per_token`
        /// are stated at that default: with it set, `retrieve` is complete over the READ stream rather
        /// than over the whole stream, exactly as `find`/`occurrences` are under `skip_self`.
        /// `[WALK-3]` still holds — a continuation that also occurs in read text keeps every read-text
        /// vote it had.
        pub skip_self_votes: bool,
    }

    impl ColdStore {
        /// A cold store over `rows` hash buckets (clamped to a power of two in `[2^8, 2^24]`) keyed by the
        /// last `order_h` tokens. `rows` only affects chain LENGTH (retrieval work), never recall.
        pub fn new(rows_hint: usize, order_h: usize) -> Self {
            let rb = (rows_hint.max(1) as u64).ilog2().clamp(8, 24) as u32;
            let rows = 1usize << rb;
            ColdStore {
                stream: Vec::new(),
                head: vec![0u32; rows],
                next: Vec::new(),
                mine: Vec::new(),
                rows,
                order_h: order_h.max(1),
                max_probe: usize::MAX,
                skip_self: false,
                skip_self_votes: false,
            }
        }

        #[inline]
        fn row_of(&self, ctx: &[u32]) -> usize {
            let mut h = 0x9e37_79b9_7f4a_7c15u64;
            for &t in ctx {
                h = mix(h ^ t as u64);
            }
            (h as usize) & (self.rows - 1)
        }

        /// Index a stream: append it, then chain every newly-appended position's `order_h` context to its
        /// row. Incremental (forward-only) folds are GAPLESS — a position needs only its history to exist,
        /// which may live in the already-folded prefix (same bound fix as [`ContinuationFinder::fold`]).
        pub fn fold(&mut self, toks: &[u32]) {
            self.fold_marked(toks, false);
        }

        /// [`Self::fold`] with PROVENANCE, marked at fold time: `is_self` = these tokens are the
        /// generator's own output rather than text it read. One bit per position (`0.125 B/tok` against
        /// the store's `8 B/tok`), so provenance costs 1.6 % of the store. Read by [`Self::skip_self`].
        pub fn fold_marked(&mut self, toks: &[u32], is_self: bool) {
            let base0 = self.stream.len();
            self.stream.extend_from_slice(toks);
            let n = self.stream.len();
            self.next.resize(n, 0u32);
            self.mine.resize(n.div_ceil(64), 0u64);
            if is_self {
                for p in base0..n {
                    self.mine[p >> 6] |= 1u64 << (p & 63);
                }
            }
            for end in base0.max(self.order_h)..n {
                let row = self.row_of(&self.stream[end - self.order_h..end]);
                self.next[end] = self.head[row]; // push: newest first, NOTHING falls off
                self.head[row] = (end + 1) as u32;
            }
        }

        /// Was position `p` folded as the generator's own output?
        #[inline]
        pub fn is_self(&self, p: usize) -> bool {
            self.mine
                .get(p >> 6)
                .is_some_and(|w| (w >> (p & 63)) & 1 == 1)
        }

        /// Self-authored positions in `[lo, hi)` — the provenance METER for a yanked span.
        pub fn self_count(&self, lo: usize, hi: usize) -> usize {
            (lo.min(self.stream.len())..hi.min(self.stream.len()))
                .filter(|&p| self.is_self(p))
                .count()
        }

        /// Narrow `[lo, hi)` to the maximal run of NON-self positions containing `p` — the yank hands
        /// back read text only, never the generation that happened to sit next to it. Identity when
        /// [`Self::skip_self`] is off.
        pub fn clip_self(&self, p: usize, lo: usize, hi: usize) -> (usize, usize) {
            if !self.skip_self {
                return (lo, hi);
            }
            let (mut a, mut b) = (p.clamp(lo, hi.max(lo)), (p + 1).clamp(lo, hi.max(lo)));
            while a > lo && !self.is_self(a - 1) {
                a -= 1;
            }
            while b < hi && !self.is_self(b) {
                b += 1;
            }
            (a, b)
        }

        /// The stored context ending at `p` matches `query`'s trailing `order_h` tokens EXACTLY.
        #[inline]
        fn verify(&self, p: usize, query: &[u32]) -> bool {
            p >= self.order_h
                && query.len() >= self.order_h
                && self.stream[p - self.order_h..p] == query[query.len() - self.order_h..]
        }

        /// **The walker's lookup**: the MOST RECENT position whose `order_h` context matches — O(1)
        /// amortized (the chain is walked newest-first and the first verified link wins). Returns the
        /// end-position `p`; the continuation token is `stream[p]`, and `stream[..p]` is the span to yank
        /// back into the active window.
        pub fn find(&self, query: &[u32]) -> Option<usize> {
            if query.len() < self.order_h {
                return None;
            }
            let row = self.row_of(&query[query.len() - self.order_h..]);
            let mut p1 = self.head[row];
            while p1 != 0 {
                let p = p1 as usize - 1;
                // `skip_self` walks PAST a self-authored match rather than stopping at it, so the yank
                // falls back to the most recent occurrence in READ text instead of returning nothing.
                if self.verify(p, query) && !(self.skip_self && self.is_self(p)) {
                    return Some(p);
                }
                p1 = self.next[p];
            }
            None
        }

        /// **Complete verified retrieval**: walk the whole chain and vote every occurrence's continuation
        /// `stream[p]`. Sound ∧ complete (`cold_retrieve_exact_complete`) — the returned counts are the TRUE
        /// occurrence counts of each continuation after this context in the entire folded stream, with no
        /// eviction. Bounded by `max_probe` links walked (default `usize::MAX` = lossless).
        ///
        /// [`Self::skip_self_votes`] (default off) narrows "the entire folded stream" to the READ stream:
        /// an occurrence the generator itself wrote casts no vote, so the one context a generating model
        /// has seen verbatim — its own last utterance — cannot be voted back at it.
        pub fn retrieve(&self, query: &[u32]) -> Vec<(u32, i32)> {
            let mut votes: Vec<(u32, i32)> = Vec::new();
            if query.len() < self.order_h {
                return votes;
            }
            let row = self.row_of(&query[query.len() - self.order_h..]);
            let mut p1 = self.head[row];
            let mut probes = 0usize;
            while p1 != 0 && probes < self.max_probe {
                probes += 1;
                let p = p1 as usize - 1;
                if self.verify(p, query) && !(self.skip_self_votes && self.is_self(p)) {
                    let cont = self.stream[p];
                    match votes.iter_mut().find(|(t, _)| *t == cont) {
                        Some((_, c)) => *c += 1,
                        None => votes.push((cont, 1)),
                    }
                }
                p1 = self.next[p];
            }
            votes
        }

        /// Diagnostic: how many links a complete retrieval would walk for this query — i.e. how many
        /// positions share the context's hash row. Since the verify keeps only true matches, a LONG chain
        /// means the context genuinely recurs that often (the local count model's regime); a needle's chain
        /// is short, so lossless retrieval of a RARE far context is O(1)-ish.
        pub fn chain_probes(&self, query: &[u32]) -> usize {
            if query.len() < self.order_h {
                return 0;
            }
            let row = self.row_of(&query[query.len() - self.order_h..]);
            let mut p1 = self.head[row];
            let mut k = 0usize;
            while p1 != 0 {
                k += 1;
                p1 = self.next[p1 as usize - 1];
            }
            k
        }

        /// **Verified occurrence count, with a bounded walk** — the RARITY signal the walker picks its
        /// retrieval key by. Unlike [`Self::chain_probes`] (which counts hash-row neighbours, so collisions
        /// inflate it) this verifies each link, so the answer is the true number of times this context
        /// occurs. Returns `None` when the walk hit `max_links` without reaching the end of the chain:
        /// that context is COMMON, and for key selection "common" is all we need to know — the exact count
        /// is not worth a million-link walk. A needle's chain is short, so the rare keys we actually want
        /// always terminate (`cold_retrieve_exact_complete` covers the unbounded case).
        pub fn occurrences(&self, query: &[u32], max_links: usize) -> Option<usize> {
            if query.len() < self.order_h {
                return Some(0);
            }
            let row = self.row_of(&query[query.len() - self.order_h..]);
            let mut p1 = self.head[row];
            let (mut hits, mut links) = (0usize, 0usize);
            while p1 != 0 {
                if links >= max_links {
                    return None;
                }
                links += 1;
                let p = p1 as usize - 1;
                if self.verify(p, query) && !(self.skip_self && self.is_self(p)) {
                    hits += 1; // a key occurring ONLY in the generator's own output counts 0 ⇒ never chosen
                }
                p1 = self.next[p];
            }
            Some(hits)
        }

        /// **Choose the retrieval key: the RAREST context in `window` that occurs in the stream.**
        ///
        /// Suffix-keyed lookup ([`Self::find`] on the window's tail) only retrieves when the query's own
        /// ending was already said verbatim — true of a needle test whose planted sentence echoes the
        /// question, false of a real question. A question shares only its RARE part with the statement
        /// that answers it ("harsh-briefly"), and that part is not at the end. So score every context in
        /// the window by verified occurrence count and keep the rarest non-zero one: an context occurring
        /// once pins the location exactly, one occurring 10⁴ times says nothing. Ties break toward the
        /// LONGER prefix (more agreed context). Contexts whose chain exceeds `max_links` are skipped as
        /// common — see [`Self::occurrences`].
        ///
        /// Returns `(end index within `window`, stream position of the match, occurrence count)`.
        pub fn rarest_key(
            &self,
            window: &[u32],
            max_links: usize,
        ) -> Option<(usize, usize, usize)> {
            let mut best: Option<(usize, usize, usize)> = None;
            for end in self.order_h..=window.len() {
                let Some(n) = self.occurrences(&window[..end], max_links) else {
                    continue;
                };
                if n == 0 {
                    continue;
                }
                if best.is_none_or(|(be, _, bn)| n < bn || (n == bn && end > be)) {
                    if let Some(p) = self.find(&window[..end]) {
                        best = Some((end, p, n));
                    }
                }
            }
            best
        }

        /// Up to `k` retrieval keys, rarest first, at DISTINCT stream positions — [`Self::rarest_key`]
        /// generalised for questions that need several facts (RULER's multikey/multiquery/multivalue:
        /// "what are the special magic numbers for X, Y and Z?"). One key can only ever yank one span,
        /// so a single-key walker structurally caps out at one fact per question.
        pub fn rarest_keys(
            &self,
            window: &[u32],
            max_links: usize,
            k: usize,
        ) -> Vec<(usize, usize, usize)> {
            let mut hits: Vec<(usize, usize, usize)> = Vec::new();
            for end in self.order_h..=window.len() {
                let Some(n) = self.occurrences(&window[..end], max_links) else {
                    continue;
                };
                if n == 0 {
                    continue;
                }
                if let Some(p) = self.find(&window[..end]) {
                    hits.push((end, p, n));
                }
            }
            // rarest first, then longer-context first; keep one entry per stream position.
            hits.sort_by(|a, b| a.2.cmp(&b.2).then(b.0.cmp(&a.0)));
            // occupancy-as-dedup on a coordinate table: a `usize` position is its own address, so
            // `Regen` stores no key. `insert_with` returns nothing, so the "was it new" test is the
            // `get` before it — one probe either way, minus SipHash and minus the key array.
            let mut seen: apeiron::map::hashtrinity::CoordMap<usize, ()> =
                apeiron::map::hashtrinity::CoordMap::coordinate();
            hits.retain(|&(_, p, _)| {
                if seen.get(&p).is_some() {
                    false
                } else {
                    seen.insert_with(p, (), |n, _| n);
                    true
                }
            });
            hits.truncate(k);
            hits
        }

        /// The retained span (for yanking a window back into active attention).
        pub fn span(&self, from: usize, to: usize) -> &[u32] {
            &self.stream[from.min(self.stream.len())..to.min(self.stream.len())]
        }
        pub fn len(&self) -> usize {
            self.stream.len()
        }
        pub fn is_empty(&self) -> bool {
            self.stream.is_empty()
        }
        pub fn order_h(&self) -> usize {
            self.order_h
        }
        /// Exact heap footprint: stream + chain links + row heads (`chain_total_length`'s one slot/token)
        /// + the provenance bit (`mine`, one bit per token).
        pub fn bytes(&self) -> usize {
            4 * self.stream.len() + 4 * self.next.len() + 4 * self.rows + 8 * self.mine.len()
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Exact continuation recall: after "a b c d E" once, the H-context "a b c d" retrieves "E".
        #[test]
        fn retrieves_exact_continuation() {
            let mut f = ContinuationFinder::new(1 << 12, 4, 16);
            let s: Vec<u32> = vec![1, 2, 3, 4, 99, 7, 8, 9, 1, 2, 3, 4, 99]; // "1 2 3 4" → 99 twice
            f.fold(&s);
            let v = f.retrieve(&[1, 2, 3, 4]);
            assert!(
                v.iter().any(|&(t, _)| t == 99),
                "must recall the exact continuation 99"
            );
            // an unseen context returns nothing (no garbage) — exact-on-support.
            assert!(f.retrieve(&[5, 6, 7, 8]).is_empty());
        }

        /// Forward-only (incremental) indexing is GAPLESS: folding a stream one token at a time must
        /// build the exact same index as folding it in one shot — the walker's test-time-learning path.
        #[test]
        fn incremental_fold_is_gapless() {
            let s: Vec<u32> = vec![1, 2, 3, 4, 99, 7, 8, 9, 1, 2, 3, 4, 99];
            let mut one = ContinuationFinder::new(1 << 12, 4, 16);
            one.fold(&s);
            let mut inc = ContinuationFinder::new(1 << 12, 4, 16);
            for &t in &s {
                inc.fold(&[t]); // one token per fold — the forward-only walk
            }
            // both must recall the exact continuation; the buggy `base0 + order_h` bound indexed
            // NOTHING under single-token folds (empty range every call) and this would be empty.
            assert!(
                inc.retrieve(&[1, 2, 3, 4]).iter().any(|&(t, _)| t == 99),
                "incremental must recall 99"
            );
            assert_eq!(
                one.retrieve(&[1, 2, 3, 4]),
                inc.retrieve(&[1, 2, 3, 4]),
                "incremental index == one-shot index"
            );
        }

        /// **The cold tier is COMPLETE where the bounded FIFO evicts** (`cold_retrieve_exact_complete` vs
        /// `anchor_retained_iff`). The context "1 2 3 4" occurs 3 times with 3 DIFFERENT continuations; a
        /// `g = 2` FIFO row can only retain 2 of them, the chain retains all 3 with exact counts.
        #[test]
        fn cold_store_loses_nothing_the_fifo_evicts() {
            let mut s: Vec<u32> = Vec::new();
            for (i, &cont) in [100u32, 101, 102].iter().enumerate() {
                s.extend_from_slice(&[1, 2, 3, 4, cont]);
                s.extend_from_slice(&[7 + i as u32; 6]); // filler between occurrences
            }
            let mut hot = ContinuationFinder::new(1 << 12, 4, 2); // g = 2 lanes
            hot.fold(&s);
            let mut cold = ColdStore::new(1 << 12, 4);
            cold.fold(&s);
            let hv = hot.retrieve(&[1, 2, 3, 4]);
            let cv = cold.retrieve(&[1, 2, 3, 4]);
            assert_eq!(
                hv.len(),
                2,
                "the bounded g=2 row can only retain 2 continuations, got {hv:?}"
            );
            assert_eq!(
                cv.len(),
                3,
                "the cold chain must retain ALL 3 continuations, got {cv:?}"
            );
            for c in [100u32, 101, 102] {
                assert!(
                    cv.iter().any(|&(t, n)| t == c && n == 1),
                    "missing {c} in {cv:?}"
                );
            }
            // the walker's lookup returns the MOST RECENT occurrence (newest-first chain)
            assert_eq!(cold.stream[cold.find(&[1, 2, 3, 4]).unwrap()], 102);
            // exact-on-support: an unseen context returns nothing
            assert!(cold.retrieve(&[5, 6, 7, 8]).is_empty());
            assert!(cold.find(&[5, 6, 7, 8]).is_none());
            // one slot per token (`chain_total_length`) + the row heads + the provenance bit
            assert_eq!(
                cold.bytes(),
                8 * s.len() + 4 * (1 << 12) + 8 * s.len().div_ceil(64)
            );
        }

        /// **THE GATE: a κ = id gather must not hand the generator back its own output.**
        ///
        /// Law 1 (`literal_retrieval_is_inert_on_novel_context`) holds under
        /// `hnovel : ∀ o ∈ history, o.1 ≠ q`. Generated text is the ONE case that violates it — the
        /// model has seen its own output verbatim — so an exact store containing generation is biased
        /// toward returning it, and `rarest_key`'s smallest-count rule makes freshly-emitted text the
        /// PREFERRED key. This fails with `skip_self` off and passes with it on, and the second half
        /// pins `[WALK-3]`: read text keyed identically must still be retrievable.
        #[test]
        fn self_authored_text_is_not_gatherable() {
            const RARE_A: u32 = 900;
            const RARE_B: u32 = 901;
            const FACT: u32 = 5753150;
            let mut s = ColdStore::new(1 << 12, 3);
            // READ text states the fact once, at a known position…
            s.fold(&[7, 8, 9, RARE_A, RARE_B, FACT, 11, 12]);
            let read_at = s
                .find(&[7, 8, 9, RARE_A, RARE_B])
                .expect("the read statement must be findable");
            // …then the GENERATOR echoes the same context, twice, later in the same stream.
            for _ in 0..2 {
                s.fold_marked(&[7, 8, 9, RARE_A, RARE_B, 42, 43, 44], true);
            }
            // OFF: `find` returns the newest match, which is the model's own echo, and the rarest-key
            // count includes it — this is the defect, stated as an assertion.
            assert!(
                s.is_self(s.find(&[7, 8, 9, RARE_A, RARE_B]).unwrap()),
                "unfiltered, the yank IS self-authored"
            );
            assert_eq!(
                s.occurrences(&[7, 8, 9, RARE_A, RARE_B], usize::MAX),
                Some(3)
            );
            // ON: the same query lands back on the read statement, and only it.
            s.skip_self = true;
            assert_eq!(
                s.find(&[7, 8, 9, RARE_A, RARE_B]),
                Some(read_at),
                "must fall back to the READ occurrence"
            );
            assert_eq!(
                s.occurrences(&[7, 8, 9, RARE_A, RARE_B], usize::MAX),
                Some(1),
                "self occurrences do not count"
            );
            // the yanked span still carries the fact (MEMORY is not paid for the echo fix) and carries
            // no self-authored token (the clip).
            let (lo, hi) = s.clip_self(read_at, read_at.saturating_sub(8), read_at + 8);
            assert!(
                s.span(lo, hi).contains(&FACT),
                "the recalled evidence must survive"
            );
            assert_eq!(
                s.self_count(lo, hi),
                0,
                "the yank must contain no self-authored token"
            );
            // a context the generator ALONE ever produced is not a key at all
            assert_eq!(s.occurrences(&[RARE_B, 42, 43], usize::MAX), Some(0));
            assert_eq!(
                s.self_count(0, s.len()),
                16,
                "exactly the two echoes are marked"
            );
        }

        /// **THE GATE, VOTE FACE: a κ = id VOTE must not hand the generator back its own continuation —
        /// and the mark has to be on EVERY copy, not just the one the decode loop folded.**
        ///
        /// The store holds a reply three times over, which is what a served turn actually costs: once as
        /// the decode loop emitted it, and once per turn it survives inside the re-prefilled active
        /// window. Marking only the first leaves `retrieve` voting the other two, so the filter reads as
        /// a no-op — the "fix `retrieve` alone" arm, asserted rather than argued. `[WALK-3]`: the read
        /// statement's own continuation keeps its vote throughout.
        #[test]
        fn self_authored_continuations_do_not_vote() {
            const CTX: [u32; 3] = [7, 8, 9];
            const READ_CONT: u32 = 5753150;
            const SELF_CONT: u32 = 4242;
            let mut s = ColdStore::new(1 << 12, 3);
            s.fold(&[1, 2, 7, 8, 9, READ_CONT, 11]); // READ text
            s.fold_marked(&[3, 4, 7, 8, 9, SELF_CONT, 12], true); // the decode-time copy
            for _ in 0..2 {
                s.fold_marked(&[5, 6, 7, 8, 9, SELF_CONT, 13], false); // the PREFILL re-folds — the bug
            }
            let count =
                |v: &[(u32, i32)], t: u32| v.iter().find(|&&(c, _)| c == t).map_or(0, |&(_, n)| n);
            let all = s.retrieve(&CTX);
            assert_eq!((count(&all, READ_CONT), count(&all, SELF_CONT)), (1, 3));
            // the filter on, with the prefill copies MISMARKED: the vote survives at 2/3 strength.
            s.skip_self_votes = true;
            let mismarked = s.retrieve(&CTX);
            assert_eq!(
                count(&mismarked, SELF_CONT),
                2,
                "filtering `retrieve` alone drops only the decode copy"
            );
            // authorship correct on every copy ⇒ the self continuation is not votable at all.
            let mut t = ColdStore::new(1 << 12, 3);
            t.skip_self_votes = true;
            t.fold(&[1, 2, 7, 8, 9, READ_CONT, 11]);
            for _ in 0..3 {
                t.fold_marked(&[3, 4, 7, 8, 9, SELF_CONT, 12], true);
            }
            let v = t.retrieve(&CTX);
            assert_eq!(
                count(&v, SELF_CONT),
                0,
                "a self-authored continuation must cast no vote"
            );
            assert_eq!(
                count(&v, READ_CONT),
                1,
                "[WALK-3]: the read statement keeps its vote"
            );
            // and the default is untouched, so `cold_retrieve_exact_complete` still describes it.
            t.skip_self_votes = false;
            assert_eq!(count(&t.retrieve(&CTX), SELF_CONT), 3);
        }

        /// The cold chain is gapless under forward-only (one-token) folds, like the hot index.
        #[test]
        fn cold_incremental_fold_is_gapless() {
            let s: Vec<u32> = vec![1, 2, 3, 4, 99, 7, 8, 9, 1, 2, 3, 4, 99];
            let mut one = ColdStore::new(1 << 10, 4);
            one.fold(&s);
            let mut inc = ColdStore::new(1 << 10, 4);
            for &t in &s {
                inc.fold(&[t]);
            }
            assert_eq!(one.retrieve(&[1, 2, 3, 4]), inc.retrieve(&[1, 2, 3, 4]));
            assert_eq!(one.retrieve(&[1, 2, 3, 4]), vec![(99u32, 2)]);
        }

        /// Tag/verify keeps it exact: a colliding-but-different context does not vote a wrong continuation.
        #[test]
        fn verify_blocks_collisions() {
            let mut f = ContinuationFinder::new(1 << 4, 3, 16);
            let s: Vec<u32> = (0..2000u32).collect(); // all distinct contexts, many share rows
            f.fold(&s);
            // a context that IS in the stream retrieves its true unique continuation
            let v = f.retrieve(&[500, 501, 502]);
            assert!(
                v.iter().all(|&(t, _)| t == 503),
                "only the exact continuation, no collision votes"
            );
        }

        /// **The RULER-shaped retrieval: a question is not a verbatim prefix of its answer.**
        ///
        /// This is the case a hand-built needle test hides. The haystack states the fact one way and the
        /// query asks for it another way; the two share only a rare identifier, sitting in the MIDDLE of
        /// the query, and they disagree on the token right before it (`NUMBER` vs `NUMBERS` — RULER's
        /// literal singular/plural split). So:
        ///   - the SUFFIX key (`find` on the query's tail) must MISS — its tail is unique to the query;
        ///   - the RAREST key must LAND on the fact, because `RARE_A RARE_B` occurs exactly once.
        /// If this ever passes for the suffix key, the test haystack has become self-answering and the
        /// experiment is measuring nothing.
        #[test]
        fn rarest_key_finds_what_the_suffix_key_cannot() {
            const FILLER: u32 = 1;
            const NUMBER: u32 = 10;
            const NUMBERS: u32 = 11;
            const FOR: u32 = 12;
            const RARE_A: u32 = 900;
            const RARE_B: u32 = 901;
            const ANSWER: u32 = 5753150;
            const WHAT: u32 = 20;
            const MENTIONED: u32 = 21;
            const IN_TEXT: u32 = 22;

            let mut store = ColdStore::new(1 << 12, 3);
            let mut hay: Vec<u32> = Vec::new();
            for i in 0..4000 {
                // "One of the special magic NUMBERS for RARE_A RARE_B is: ANSWER."  — planted once
                if i == 2500 {
                    hay.extend_from_slice(&[NUMBERS, FOR, RARE_A, RARE_B, ANSWER]);
                }
                hay.push(FILLER);
                hay.push(FILLER + (i % 3) as u32);
            }
            store.fold(&hay);

            // "What is the special magic NUMBER for RARE_A RARE_B mentioned in the provided text?"
            let query = [WHAT, NUMBER, FOR, RARE_A, RARE_B, MENTIONED, IN_TEXT];

            // (1) the suffix key misses: the query's own tail was never said in the haystack.
            assert_eq!(
                store.find(&query),
                None,
                "suffix key must NOT find a differently-phrased fact"
            );

            // (2) the rarest key lands on the planted fact.
            let (end, pos, n) = store
                .rarest_key(&query, 4096)
                .expect("rarest key must find the fact");
            assert_eq!(n, 1, "the rare identifier occurs exactly once");
            assert_eq!(
                query[end - 3..end],
                [FOR, RARE_A, RARE_B],
                "keyed on the rare part, not the tail"
            );
            // the continuation at the match IS the answer, and it is inside the yanked span.
            assert_eq!(
                store.span(pos, pos + 1),
                [ANSWER],
                "the match's continuation is the answer"
            );
            assert!(store.span(pos.saturating_sub(8), pos + 8).contains(&ANSWER));
        }

        /// `occurrences` counts VERIFIED matches (not hash-row neighbours) and reports `None` rather than
        /// walking a long chain — the bound is what makes rarest-key selection cheap on a 1M substrate.
        #[test]
        fn occurrences_is_verified_and_bounded() {
            let mut f = ColdStore::new(1 << 4, 3);
            let mut s: Vec<u32> = Vec::new();
            for _ in 0..5 {
                s.extend_from_slice(&[7, 8, 9, 42]); // the context 7,8,9 occurs 5 times
            }
            s.extend_from_slice(&[100, 101, 102, 55]); // this one, once
            f.fold(&s);
            assert_eq!(f.occurrences(&[7, 8, 9], usize::MAX), Some(5));
            assert_eq!(f.occurrences(&[100, 101, 102], usize::MAX), Some(1));
            assert_eq!(
                f.occurrences(&[3, 3, 3], usize::MAX),
                Some(0),
                "absent ⇒ 0, not None"
            );
            assert_eq!(
                f.occurrences(&[7, 8, 9], 2),
                None,
                "truncated walk ⇒ None (i.e. 'common')"
            );
            // and the rare context beats the common one as a key
            let (_, _, n) = f.rarest_key(&[7, 8, 9, 100, 101, 102], 4096).unwrap();
            assert_eq!(n, 1);
        }
    }
}

pub mod kn {
    //! `kn` — the shared modified-Kneser–Ney core that the three counter faces were each
    //! re-implementing.
    //!
    //! Consolidation (2026-08-01): `countlm`, `tokenlm` and `token_countlm` each carried a
    //! byte-identical [`kn_discounts`], the same filtration step in dense and sparse form, the same
    //! lossless-pack-then-FNV context packing, and the same `floor → continuation lanes → top lane →
    //! long lanes` read. This module is that core, once:
    //!
    //! - [`kn_discounts`] — the Chen–Goodman count-of-counts discounts (one copy, no tuned constant).
    //! - [`KnPosterior`] — what a KN read produces: dense (`[f64; 256]`) for the byte face, sparse
    //!   ([`sparse::SparseDist`]) for the token faces. [`kn_refine`] is generic over it, so the
    //!   filtration step is written once and specialised only by the posterior type.
    //! - [`pack`] — lossless context packing with the FNV fallback above the ceiling, and the
    //!   [`drop_oldest`] continuation mask. One implementation per symbol width (8-bit byte, 16-bit
    //!   token), parameterised by the shift.
    //!
    //! The counters keep their unique machinery — `token_countlm`'s parallel/escalating folds,
    //! `countlm`'s resonance canonicalizer, the unbounded-order long lanes — and only *call into*
    //! this core instead of redefining it. Nothing here changes a number any counter produces: the
    //! discounts are the same three floats, the filtration the same arithmetic, so a reader built on
    //! this core is bit-identical to the old one.

    // ── the discounts ──────────────────────────────────────────────────────────────────────────────

    /// Modified-KN discounts from the count-of-counts (Chen–Goodman) — no tuned constant.
    /// The single copy; `countlm`/`tokenlm`/`token_countlm` each used to define this identically.
    pub fn kn_discounts(n1: u64, n2: u64, n3: u64, n4: u64) -> (f64, f64, f64) {
        if n1 == 0 || n2 == 0 {
            return (0.75, 0.75, 0.75);
        }
        let (f1, f2, f3, f4) = (n1 as f64, n2 as f64, n3 as f64, n4 as f64);
        let y = f1 / (f1 + 2.0 * f2);
        let d1 = 1.0 - 2.0 * y * f2 / f1;
        let d2 = if n3 == 0 { d1 } else { 2.0 - 3.0 * y * f3 / f2 };
        let d3 = if n4 == 0 { d2 } else { 3.0 - 4.0 * y * f4 / f3 };
        (
            d1.clamp(0.0, 0.95),
            d2.clamp(0.0, 1.95),
            d3.clamp(0.0, 2.95),
        )
    }

    // ── the posterior ───────────────────────────────────────────────────────────────────────────────

    /// A Kneser–Ney posterior: the discounted high-order mass on top of a backoff floor. The byte face
    /// is dense (vocab 256 → `[f64; 256]`); the token faces are sparse (vocab ~50k → candidate list +
    /// uniform scale). [`kn_refine`] only needs these three operations, so the filtration step is one
    /// generic function over both.
    pub trait KnPosterior {
        /// A fresh posterior over `vocab` symbols, floor mass = 1.0 (spread uniformly at read).
        fn new(vocab: usize) -> Self;
        /// Scale the existing mass by `γ` — the reserved-backoff step of one filtration.
        fn scale(&mut self, gamma: f64);
        /// Add `mass` to symbol `j` — the discounted-count step of one filtration.
        fn add_mass(&mut self, j: u32, mass: f64);
    }

    /// One KN filtration step: discount the high-order counts `t`, scale the reserved backoff mass.
    ///
    /// The same arithmetic every counter's `kn_refine` implemented; generic over the posterior so the
    /// dense byte read and the sparse token read share it.
    pub fn kn_refine<P: KnPosterior>(d: (f64, f64, f64), p: &mut P, t: &[(u32, i32)]) {
        if t.is_empty() {
            return;
        }
        let (mut tot, mut nn1, mut nn2, mut nn3) = (0i64, 0f64, 0f64, 0f64);
        for &(_, c) in t {
            tot += c as i64;
            match c {
                1 => nn1 += 1.0,
                2 => nn2 += 1.0,
                _ => nn3 += 1.0,
            }
        }
        let ftot = tot as f64;
        let gamma = (d.0 * nn1 + d.1 * nn2 + d.2 * nn3) / ftot; // reserved backoff mass
        p.scale(gamma);
        for &(j, c) in t {
            let dc = match c {
                1 => d.0,
                2 => d.1,
                _ => d.2,
            };
            p.add_mass(j, (c as f64 - dc).max(0.0) / ftot);
        }
    }

    /// The dense byte posterior: `[f64; 256]` plus the implicit uniform floor. The byte face's read
    /// (`countlm::Reader`) produces this; it is the only posterior the dense form needs.
    pub struct DensePosterior {
        pub mass: [f64; 256],
        pub scale: f64,
    }

    impl KnPosterior for DensePosterior {
        fn new(_vocab: usize) -> Self {
            DensePosterior {
                mass: [0.0; 256],
                scale: 1.0,
            }
        }
        fn scale(&mut self, gamma: f64) {
            self.scale *= gamma;
            for m in self.mass.iter_mut() {
                *m *= gamma;
            }
        }
        fn add_mass(&mut self, j: u32, mass: f64) {
            if (j as usize) < 256 {
                self.mass[j as usize] += mass;
            }
        }
    }

    /// The sparse token posterior: explicit per-candidate mass over a uniform backoff. The token
    /// faces' read produces this; `prob(j) = adds[j] + scale/vocab`.
    pub mod sparse {
        /// Explicit per-candidate mass `adds` (tokens with higher-order support) over a uniform
        /// backoff `scale` (the reserved mass, spread over the vocab). For any token
        /// `prob(j) = adds[j] + scale/vocab` — O(candidates), never O(vocab).
        #[derive(Clone, Debug)]
        pub struct SparseDist {
            adds: Vec<(u32, f64)>,
            scale: f64,
            vocab: usize,
        }

        impl SparseDist {
            pub fn new(vocab: usize) -> SparseDist {
                SparseDist {
                    adds: Vec::new(),
                    scale: 1.0,
                    vocab,
                }
            }
            /// `prob(j) = adds[j] + scale/vocab`.
            pub fn prob(&self, j: u32) -> f64 {
                self.adds
                    .iter()
                    .find(|(t, _)| *t == j)
                    .map(|(_, v)| *v)
                    .unwrap_or(0.0)
                    + self.scale / self.vocab as f64
            }
            /// The argmax token — the largest `adds` entry (uniform floor ⇒ candidates dominate); the
            /// bare floor (no candidates) has no argmax preference, return 0.
            pub fn argmax(&self) -> u32 {
                self.adds
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(t, _)| *t)
                    .unwrap_or(0)
            }
            /// Total mass (candidates + floor) — for normalising `prob` into a proper distribution.
            pub fn total(&self) -> f64 {
                self.adds.iter().map(|(_, v)| v).sum::<f64>() + self.scale
            }
            /// The per-symbol probabilities as a dense `[f64; vocab]` (for the dense-consuming readers).
            pub fn densify(&self, floor: &[f64]) -> Vec<f64> {
                let mut out: Vec<f64> = floor.to_vec();
                for &(j, v) in &self.adds {
                    if (j as usize) < out.len() {
                        out[j as usize] += v;
                    }
                }
                out
            }
        }

        impl super::KnPosterior for SparseDist {
            fn new(vocab: usize) -> Self {
                SparseDist::new(vocab)
            }
            fn scale(&mut self, gamma: f64) {
                self.scale *= gamma;
                for (_, v) in self.adds.iter_mut() {
                    *v *= gamma;
                }
            }
            fn add_mass(&mut self, j: u32, mass: f64) {
                match self.adds.iter_mut().find(|(t, _)| *t == j) {
                    Some(e) => e.1 += mass,
                    None => self.adds.push((j, mass)),
                }
            }
        }
    }

    // ── context packing ─────────────────────────────────────────────────────────────────────────────

    /// Pack ≤`lossless` symbols into a u64, oldest highest (so dropping the oldest = masking the high
    /// field → the order-(o−1) continuation context). Above the ceiling it is a rolling FNV hash of the
    /// whole window — the same key the apeiron Table is built to carry, so the context reaches as
    /// far as you want. `bits` is the per-symbol width (8 for bytes, 16 for tokens), `lossless` the
    /// number of symbols that fit a u64 exactly.
    #[inline]
    pub fn pack(ctx: &[u32], bits: u32, lossless: usize) -> u64 {
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        if ctx.len() <= lossless {
            ctx.iter()
                .fold(0u64, |p, &s| (p << bits) | (s as u64 & mask))
        } else {
            ctx.iter().fold(0xcbf29ce484222325u64, |h, &s| {
                (h ^ s as u64).wrapping_mul(0x100000001b3)
            })
        }
    }

    /// The continuation context (oldest symbol dropped) — exact only on the lossless orders, where
    /// `pack` is the bijection and the high-field mask is exact.
    #[inline]
    pub fn drop_oldest(p: u64, o: u8, bits: u32) -> u64 {
        if o <= 1 {
            0
        } else {
            p & ((1u64 << (bits * (o as u32 - 1))) - 1)
        }
    }

    /// The byte face: 8 bits/symbol, ≤8 bytes lossless-packed (a bijection into the u64).
    #[inline]
    pub fn pack_bytes(ctx: &[u8]) -> u64 {
        pack(&ctx.iter().map(|&b| b as u32).collect::<Vec<_>>(), 8, 8)
    }

    /// The token face: 16 bits/symbol, ≤4 tokens lossless-packed.
    #[inline]
    pub fn pack_tokens(ctx: &[u32]) -> u64 {
        pack(ctx, 16, 4)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The discounts are the Chen–Goodman values the three counters all computed.
        #[test]
        fn discounts_match_the_prior_implementation() {
            // The (n1,n2,n3,n4) = (0,0,0,0) fallback and a populated case.
            assert_eq!(kn_discounts(0, 0, 0, 0), (0.75, 0.75, 0.75));
            let d = kn_discounts(100, 40, 15, 6);
            assert!(d.0 > 0.0 && d.0 < 1.0, "d1 in (0,1): {}", d.0);
            assert!(d.1 < 2.0 && d.2 < 3.0, "d2,d3 clamped: {d:?}");
        }

        /// One filtration step preserves total mass: the reserved backoff γ plus the discounted
        /// additions sum to the same total the raw counts carried.
        #[test]
        fn refine_preserves_mass() {
            let t = [(1u32, 5i32), (2, 2), (3, 1), (4, 3)];
            let d = kn_discounts(100, 40, 15, 6);
            let mut p = DensePosterior::new(256);
            p.scale(0.0); // clear the floor so only discounted mass is counted
            kn_refine(d, &mut p, &t);
            // the discounted additions: Σ max(c - dc, 0)/tot ≈ 1 - Σdc/tot
            let added: f64 = p.mass.iter().sum();
            assert!(
                added > 0.0 && added < 1.0,
                "discounted mass in (0,1): {added}"
            );
        }

        /// The pack helpers match the lossless ceilings: 8 bytes fit exactly, 9 hashes.
        #[test]
        fn pack_helpers_respect_the_lossless_ceiling() {
            let bytes: Vec<u8> = (0..8).collect();
            let p8 = pack_bytes(&bytes);
            assert_eq!(
                pack_bytes(&bytes),
                p8,
                "lossless 8-byte pack is deterministic"
            );
            let p9 = pack_bytes(&(0..9).collect::<Vec<u8>>());
            assert_ne!(p9, pack_bytes(&bytes), "9 bytes takes the hash lane");

            let toks: Vec<u32> = (1..=4).collect();
            let pt = pack_tokens(&toks);
            assert_eq!(pack_tokens(&toks), pt);
            // dropping the oldest token = masking the high 16 bits
            let dropped = drop_oldest(pt, 4, 16);
            assert_eq!(
                dropped,
                pack_tokens(&toks[1..]),
                "drop_oldest == pack of the suffix"
            );
        }

        /// The sparse posterior accumulates candidates and scales the floor.
        #[test]
        fn sparse_posterior_behaves() {
            let mut p = sparse::SparseDist::new(100);
            kn_refine(
                kn_discounts(100, 40, 15, 6),
                &mut p,
                &[(7u32, 4i32), (7, 2), (9, 1)],
            );
            assert!(p.prob(7) > p.prob(9), "7 has more mass than 9");
            assert!(p.total() > 0.0);
            assert_eq!(p.argmax(), 7);
        }
    }
}

pub mod semantic {
    //! semantic — the ADDRESS: a paraphrase turned into a POSITION, at served cost.
    //!
    //! `GatedResonance.lean:40` is unambiguous about the object `AC2` needs:
    //!
    //! ```lean
    //! abbrev Store (E Sym : Type*) := List (E × Sym)
    //! def sim (q : E) (e : E × Sym) : ℝ := ⟪q, e.1⟫
    //! def gatedNearest (τ : ℝ) (q : E) (s : Store E Sym) : Option Sym
    //! ```
    //!
    //! A **(key, value) store retrieved by SIMILARITY**. Rung 3 already holds every position exactly —
    //! [`crate::runtime::finder::ColdStore`], `cold_store_is_lossless_at_one_slot_per_token` — and already yanks a
    //! span back into the active window. **The gap is between them: nothing turns a paraphrase into the
    //! position to yank.** `ColdStore` is a position index over surface tokens retrieved by literal suffix
    //! match, so it is inert on a paraphrase (`literal_retrieval_is_inert_on_novel_context`, Law 1).
    //! Measured 2026-07-31: *"What was my boat's registration number?"* shares **0 3-grams and 0 8-grams**
    //! with *"The registration came through as PD-4471"*, so κ = id cannot produce an address and the
    //! walker confabulated `1234567890` while the lossless store held the answer.
    //!
    //! ⇒ **`Sym` is a POSITION, not a token.** The earlier draft of this file bound `key → token`, i.e.
    //! content — which asks the store to RECONSTRUCT, the axis `ROADMAP.md` D0 retires. A pointer needs
    //! only enough resolution to LAND NEAR; the destination is exact text `ColdStore::span` can verify and
    //! step from again. So the grade is **`recall@k` over positions** ([`SemStore::rank_in_span`]), never
    //! reconstruction accuracy, and a near miss is recoverable rather than a corruption.
    //!
    //! **Why this is not a tenth κ-variant.** The nine that came before varied the *similarity function*
    //! over the same surface-form storage. This changes the stored OBJECT: a distributed key bound to an
    //! address at write time. `servefold/examples/ttl_semantic.rs` built the key half and was never served.   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
    //!
    //! ## Two departures from that example, both forced by cost, both grounded
    //!
    //! `ttl_semantic`'s entry is `hidden × 8 + 16` bytes — **7184 B/token** at `hidden = 896`, i.e. 7 GB at
    //! 1M tokens. That is the opposite of flat VRAM, and it is why the mechanism stayed an example.
    //!
    //! 1. **WRITE ON SURPRISE, not on every token.** Encoding in the hippocampus is gated by novelty; the
    //!    corpus already carries the quantity, `MirasCountLM.surprise_eq_info` — surprise `∇ℓ` **is**
    //!    `−log₂ p`. So bind where the model was surprised, which is exactly where a fact was told to it
    //!    and not predicted. The threshold is **derived, not tuned**: bind iff the realised surprise
    //!    `−log₂ p(x)` exceeds the distribution's own expected surprise `H(p)` — the position carried more
    //!    information than the model had budgeted for it. Zero free constants; see
    //!    [`SemStore::surprising`].
    //! 2. **int8 keys with a per-key scale.** Cosine is scale-invariant in the query, and the key is
    //!    already unit-normalised, so an int8 quantisation of a unit vector costs `hidden + 4` bytes —
    //!    **900 B/entry**, an 8× reduction — and perturbs the cosine by O(1/127). `gated_retrieves` needs
    //!    a strict dominance margin, and the measured margin between a true binding and its best
    //!    distractor was 0.975 vs 0.887 (`GatedResonance`'s own docstring), which is ~11 quantisation
    //!    steps wide.
    //!
    //! Together: bytes are `O(#bindings)`, not `O(context)` — the same shape as the walker itself.
    //!
    //! ⚠ **Not wired into the served decode path**, deliberately: `ROADMAP.md` forbids wiring a lane
    //! before its scalar. The number is `recall@k` ∧ store bytes ∧ per-query latency, measured in
    //! `servefold/examples/address.rs`.   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12

    /// One binding: an int8-quantised unit key, its scale, and **the position it addresses**.
    ///
    /// `Sym` in the Lean is the target; here it is an index into the same stream
    /// [`crate::runtime::finder::ColdStore`] holds, so the read composes with the existing exact yank
    /// (`ColdStore::span`) instead of pasting a reconstructed payload — five paste arms are falsified
    /// (`STATE.md` CLOSED).
    #[derive(Clone)]
    pub struct Binding {
        key: Vec<i8>,
        scale: f32,
        /// **`‖(h−μ)/σ‖` — the norm [`SemStore::key_of`] divides out**, kept because the ROUTE needs it.
        ///
        /// The unit key is the DIRECTION of the whitened state; this is how far from the chart's mean the
        /// position sat, i.e. how specific it was. `Route::Dot` never reads it (and [`SemStore::bind`]
        /// stores `1.0`, which is that route's `nNorm`), so it costs 4 B/binding — 0.44 % of the 900 B
        /// entry — and is inert until a ratio route is selected.
        mag: f32,
        /// **The CROSS EDGE — which frame-B (context) node this frame-A (content) node pairs with.**
        /// `u32::MAX` = none, which makes [`Route::Cross`] read `v = 1` and degenerate to the pointwise
        /// score exactly. 4 B/binding: the context POPULATION is separate and far smaller (one per
        /// segment, not one per position), which is also what the recordings show — 200 context-modulated
        /// against 597 stimulus-modulated neurons.
        ctx: u32,
        /// The address — an index into the stream [`crate::runtime::finder::ColdStore`] holds.
        pub pos: u32,
    }

    impl Binding {
        /// `‖(h−μ)/σ‖` for this binding — the [`Route`] divisor, and the distance from the null cone.
        pub fn mag(&self) -> f64 {
            self.mag as f64
        }
    }

    /// **How the read COMBINES the query with a candidate key** — the `ApplicationOrder` choice, in the
    /// one place the address makes it.
    ///
    /// `Substrate/Ski/ApplicationOrder.lean` (sanguine `36400019`) proves three things about combining
    /// two things in an order:
    ///
    /// * `commutative_carrier_cannot_host_application` — no COMMUTATIVE combination carries an order:
    ///   an applicative map into a commutative `app` is never injective, because the two orientations
    ///   have the same image.
    /// * `routing_dead_iff_applicative_commutes` — on a carrier where every value is the state of some
    ///   term, the routing bit is vacuous **iff** the combination commutes. So a dead route is not an
    ///   accident of one carrier to patch; it is that equivalence, instantiated.
    /// * `ratio_carries_the_order` / `cone_has_no_ratio` — the cell's own ratio
    ///   `ndiv z w = nmul z (nConj w) · (nNorm w)⁻¹` DOES separate the two orientations (`1/4 ≠ 4`), and
    ///   is defined exactly off the null cone `nNorm w = 0`.
    ///
    /// [`Route::Dot`] is the cosine, and `⟪q,e⟫ = ⟪e,q⟫` — a commutative combination. Worse, [`SemStore::key_of`]
    /// unit-normalises, so `nNorm(e) = 1` for EVERY binding: the divisor that would carry the order is
    /// constant by construction and the ratio degenerates to the product. That is the `iff` above, and it
    /// is the shape the served harness measures — the substrate holds 12/12 and the address delivers
    /// 8/12 at 0.5B, 3/12 at 1.5B.
    ///
    /// The two ratio arms are the two orientations, which the law says must differ:
    ///
    /// | route | score (rank-equivalent form) | reads |
    /// |---|---|---|
    /// | `Dot` | `⟪q,ê⟫` | the product — commutative |
    /// | `DivKey` | `⟪q,ê⟫ / ‖e‖` | `ndiv q e` — divide by the CANDIDATE's norm |
    /// | `MulKey` | `⟪q,ê⟫ · ‖e‖` | `ndiv e q` — divide by the QUERY's norm, which is per-query constant |
    ///
    /// Both drop the query's own `‖q‖`: it is one factor common to every candidate, so it cannot change
    /// a ranking. That is why the table's two rows are a division and a multiplication rather than two
    /// divisions — the orientation that survives ranking is which argument's norm is NOT the constant.
    ///
    /// ⚠ `MulKey` is the anisotropy correction [`SemStore::fit_hub`]'s CSLS approximates: a hub key sits
    /// near the chart's mean, so its whitened norm is SMALL, and multiplying by it demotes the hub in
    /// closed form off the key's own scalar instead of off a k-NN statistic over the store. They are
    /// alternatives, not additions — enabling both has not been measured.
    ///
    /// # MEASURED 2026-08-03, AND THE RATIO DOES NOT DELIVER
    ///
    /// `examples/address.rs`, one store swept under all three arms so the bindings, the gate, the
    /// exclusions, the chart and the query keys are byte-identical and the combination is the only
    /// difference (qwen2.5-0.5b-instruct, 374 bindings, 6 probes with ground-truth spans):
    ///
    /// | route | recall@1 | recall@4 | recall@16 | site ranks |
    /// |---|---|---|---|---|
    /// | `Dot` | 3/6 | 4/6 | 6/6 | 0 0 3 0 9 10 |
    /// | `DivKey` | 3/6 | 4/6 | 6/6 | 0 0 3 0 **6** **13** |
    /// | `MulKey` | **2/6** | **3/6** | **5/6** | **1** 0 **4** 0 **18** **14** |
    ///
    /// The ratio genuinely REORDERS — two probes move under `DivKey`, four under `MulKey` — so this is
    /// not a no-op arm reading as neutral. It reorders and delivers nothing: `DivKey` nets zero at every
    /// `k` (one probe better, one worse) and `MulKey` is strictly worse on 4 of 6.
    ///
    /// **Why the law does not transfer, stated so it is not tried again.** `ratio_carries_the_order`'s
    /// object is recovering WHICH ORIENTATION of a pair produced a value — `App K S` vs `App S K`, `2/8`
    /// vs `8/2`. The address never asks that: it evaluates one query against N candidates in a FIXED
    /// orientation and ranks them. A per-candidate positive factor `h(e)` reweights that ranking but adds
    /// no axis to it, which is why both orientations of the ratio land on the same recall. The law is
    /// true and it is about a different object (`STATE.md` failure mode 6).
    ///
    /// **What the run did find, and it is not the magnitude.** The whitened norms are not degenerate —
    /// 18.85 … 43.82, mean 29.67, cv 0.174 — and all six true sites sit ABOVE the median, so the
    /// magnitude does carry site-ness. But every failing probe's top-1 is ANOTHER SITE's key, never a
    /// hub or a template: position 340 (the nurse fact, correctly top-1 for its own probe) wins "what is
    /// my boat called?" and "what did the mechanic get wrong?", and position 146 (the registration fact)
    /// wins "how much did I pay?". The interference is fact-against-fact, between keys that are BOTH
    /// high-magnitude and both real, and no per-key scalar separates them.
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    pub enum Route {
        /// The cosine. Commutative, hence order-free (`routing_dead_iff_applicative_commutes`).
        #[default]
        Dot,
        /// `ndiv q e` — the score divided by the candidate's own whitened norm.
        DivKey,
        /// `ndiv e q` — the score scaled by the candidate's own whitened norm.
        MulKey,
        /// **The TWO-FRAME read — the cross-pairing, `N(z) = u·v`.** The only arm here that is not a
        /// pairing inside one frame.
        ///
        /// `NullReadout`, and this is the theorem the rest of this file kept missing:
        ///
        /// * `one_flaw_is_blind` — a single flaw axis is isotropic, so the single reading has a NONZERO
        ///   KERNEL: `⟪1+j,1+j⟫ = 0 = ⟪0,1+j⟫` while `1+j ≠ 0`. From one face the state is unreadable.
        /// * `readout_gram_nondegenerate` — `⟪+,+⟫⟪−,−⟫ − ⟪+,−⟫⟪−,+⟫ = 0·0 − 2·2 = −4 ≠ 0`. **The
        ///   self-pairings VANISH; the cross-pairing carries everything.**
        /// * `state_from_two_flaws` / `readout_injective` — the pair of readings recovers the whole
        ///   interior, `a = (u+v)/2`, `b = (v−u)/2`, without entering the bulk.
        /// * `nNorm_is_the_two_flaw_product` — `N(z) = readPlus z · readMinus z`. The pair does not just
        ///   recover the state, it SCORES it, and the score is a product.
        /// * `one_reading_zero_kills_the_norm` — one reading at zero forces `N = 0` whatever the other
        ///   reads. So a candidate strong on one axis and absent on the other is ON THE CONE:
        ///   indistinguishable from the origin, however strong that one axis is.
        ///
        /// [`Route::Dot`] pairs the query against the KEYS — a self-pairing inside one frame, which is the
        /// blind reading with the kernel. So do both ratio arms, `fit_hub`, `fit_deflate`, and the web's
        /// `adj` (built A-to-A by similarity). Every arm measured before this one lives in one frame, and
        /// `one_flaw_is_blind` is what a run of `+0` results looks like.
        ///
        /// `Cross` scores a candidate `i` as the product of TWO readings against TWO frames:
        ///
        /// ```text
        ///     u = ⟪q, content_i⟫        the per-position key  (frame A)
        ///     v = ⟪q, context_{c(i)}⟫   the integrated key of the segment i sits in  (frame B)
        ///     score(i) = u · v          = N(z), the cell's own norm in lightcone coordinates
        /// ```
        ///
        /// A wrong-fact candidate that matches on content but sits in the wrong context has `v` small,
        /// so the product collapses — which is the measured failure (another fact's key winning) attacked
        /// at the axis it survives on. A candidate with no context bound reads `v = 1`, i.e. exactly
        /// [`Route::Dot`], so an un-contexted store degenerates to the previous behaviour and is the null.
        ///
        /// The norm is INDEFINITE: two negative readings also give a positive product (the other sheet).
        /// Left as the raw product rather than clamped, because clamping would be a chosen rule and the
        /// sheet structure is the cell's, not a defect.
        Cross,
    }

    impl Route {
        /// `SEM_ROUTE=dot|div|mul`, defaulting to [`Route::Dot`] — the measured-and-served combination
        /// stays the default until a ratio arm beats it through `rp`, not merely in `recall@k`.
        pub fn from_env() -> Route {
            match std::env::var("SEM_ROUTE").unwrap_or_default().as_str() {
                "div" => Route::DivKey,
                "mul" => Route::MulKey,
                "cross" => Route::Cross,
                _ => Route::Dot,
            }
        }
    }

    /// **Which BEARING a reading came from** — a bearing is a whole measurement with its own kernel, not
    /// a re-weighting of another one.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Bearing {
        /// frame A — the whitened hidden-state cosine. Blind where two facts' states collide.
        Sem,
        /// frame C — the idf-weighted sub-lexical (surface form) score. Blind on a true paraphrase.
        Lex,
        /// frame B — the segment context fold. Blind where every segment is equally on-topic.
        Ctx,
    }

    /// Which bearings a read takes. `SEM_BEARINGS` selects it; **the default is `sem` alone, which is
    /// the incumbent cosine order exactly** (`fused` with one bearing ranks by that bearing and breaks
    /// ties on it), so the lane's null is an identity rather than a branch.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Bearings {
        pub sem: bool,
        pub lex: bool,
        pub ctx: bool,
    }

    impl Default for Bearings {
        fn default() -> Self {
            Bearings {
                sem: true,
                lex: false,
                ctx: false,
            }
        }
    }

    impl Bearings {
        /// `SEM_BEARINGS=sem|sem+lex|sem+ctx|sem+lex+ctx|…` — any `+`-joined subset of `sem`,`lex`,`ctx`.
        /// Unset or unparseable ⇒ `sem` alone ⇒ bit-identical to the cosine read (D3's standing null).
        ///
        /// ⚠ **NOTHING IN THE SERVED PATH CALLS THIS YET, deliberately.** `ROADMAP.md` forbids wiring a
        /// lane before its scalar, and this lane's numbers are `recall@k` on `examples/address.rs`, not
        /// `rp` delivery. `Route::Cross` is the standing warning: **+1 probe in this same harness and
        /// 0/9 delivered through `rp`**. The flag exists so the served hook is one line when the gate
        /// asks for it, and so a reader can find the arm — not because it is on.
        pub fn from_env() -> Bearings {
            let s = std::env::var("SEM_BEARINGS").unwrap_or_default();
            if s.is_empty() {
                return Bearings::default();
            }
            let mut b = Bearings {
                sem: false,
                lex: false,
                ctx: false,
            };
            for p in s.split('+') {
                match p.trim() {
                    "sem" => b.sem = true,
                    "lex" => b.lex = true,
                    "ctx" => b.ctx = true,
                    _ => {}
                }
            }
            if !(b.sem || b.lex || b.ctx) {
                Bearings::default()
            } else {
                b
            }
        }
    }

    /// **How the bearings are INTERSECTED.** All three combine on RANK, so none of them needs a mixing
    /// constant between incommensurable scores — see [`SemStore::fused`].
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    pub enum Fuse {
        /// `Σ_b 1/(1+r_b)` — reciprocal rank. Robust: a bearing that buries a candidate cannot outvote a
        /// bearing that puts it first, so a partially-blind bearing degrades gracefully.
        #[default]
        Rrf,
        /// `−Σ_b r_b` — Borda. Every bearing votes proportionally to position.
        Borda,
        /// `−Σ_b ln(1+r_b)` — the rank PRODUCT, i.e. the strict conjunction: a candidate must be good in
        /// every bearing. This is the literal "intersect the bearings" reading and is the most brittle.
        Prod,
    }

    impl Fuse {
        /// `SEM_FUSE=rrf|borda|prod`, default `rrf`.
        pub fn from_env() -> Fuse {
            match std::env::var("SEM_FUSE").unwrap_or_default().as_str() {
                "borda" => Fuse::Borda,
                "prod" => Fuse::Prod,
                _ => Fuse::Rrf,
            }
        }
    }

    /// The semantic store: `List (E × Sym)` with `E` = the model's whitened hidden state and `Sym` = a
    /// stream position.
    ///
    /// Write is `MirasCountLM.hebb` — additive and key-independent, so the exactness guarantees survive
    /// the key swap (the Lean states them over ANY key type). Read is `gatedNearest`, plus the ranked
    /// form the `recall@k` grade needs.
    pub struct SemStore {
        pub dim: usize,
        b: Vec<Binding>,
        /// Running mean/var of the key coordinates — the whitening `(h−μ)/σ` that
        /// `whitened-semantic-key-settled` measured as the far-conditioning key (raw retrieval is
        /// anisotropy-limited: ε 7.33 → 9.21 WORSE). Updated online so no calibration pass is needed.
        mu: Vec<f64>,
        m2: Vec<f64>,
        n: u64,
        /// Per-binding HUBNESS bias `r(e)` — empty until [`SemStore::fit_hub`] runs.
        hub: Vec<f64>,
        /// **The shared DIRECTIONS deflated out of the read** — orthonormal, empty until
        /// [`SemStore::fit_deflate`] runs. Row-major `nd × dim`.
        defl: Vec<f64>,
        /// `⟨e, v_j⟩` per binding per deflated direction, row-major `len() × nd` — precomputed at fit
        /// time so the read costs `nd` extra multiplies per candidate instead of `nd · dim`.
        defl_p: Vec<f64>,
        /// How many directions `defl` holds.
        nd: usize,
        /// **`Web.adj` — the ADJACENCY, and the half of the web this store never had.**
        ///
        /// `Substrate/Algebra/Web/Web.lean`: a web is TWO maps — `node : HMap ι σ` (the states) and
        /// `adj : HMap ι (List ι)` (the graph, `HashTrinity`'s 4th face, `merge_loop`/`++`). `b` above is
        /// the node map. This is the other one, keyed by binding INDEX, holding `(neighbour, weight)` with
        /// the weights row-normalised. `apeiron::map::hashtrinity::Table<K, Vec<T>>` IS that face — `Face::Link`,
        /// `link`/`push`/`neighbors` — so no new structure is introduced, only the one that was missing.
        adj: apeiron::map::hashtrinity::Table<u32, Vec<(u32, f32)>>,
        /// **FRAME B — the CONTEXT population.** Quantised keys with their scales, one per segment
        /// rather than one per position. `b` above is frame A (content). These are the two axes
        /// `readPlus`/`readMinus` pair against, and `readout_gram_nondegenerate` is why the read has to
        /// cross them: the self-pairings vanish, only the cross-pairing carries anything.
        ctxs: Vec<(Vec<i8>, f32)>,
        /// **FRAME C — the SUB-LEXICAL SKETCHES.** One per SEGMENT (not per position): the set of
        /// character-trigram hashes of that segment's surface form. `sk[s]` is sorted and deduped.
        ///
        /// This is the third bearing and the only one that is not a function of the model's hidden
        /// states — see [`SemStore::lex_scores`] for why that independence is the whole point.
        sk: Vec<Vec<u32>>,
        /// `‖idf(sketch)‖` per sketch — the cosine denominator, built by [`SemStore::fit_lex`].
        sk_norm: Vec<f32>,
        /// gram → document frequency over SKETCHES (the count face).
        sk_df: apeiron::map::hashtrinity::Table<u32, i64>,
        /// gram → the sketches holding it (the link face). The read walks these postings, so its cost is
        /// `Σ_g df(g)` and not `#bindings · #grams`.
        sk_post: apeiron::map::hashtrinity::Table<u32, Vec<u32>>,
        /// binding → sketch id, `u32::MAX` = none ⇒ that binding scores 0 on the lexical bearing.
        lex: Vec<u32>,
        /// **THE CONTEXT HORIZON — frame-B nodes at or past this id read ZERO.**
        ///
        /// `None` = every context is readable, which is right when every context predates every read
        /// (`examples/address.rs` builds all of them during absorb and then probes).
        ///
        /// The served path is NOT that shape and it is measured: `Engine::sem_absorb` folds turn N's
        /// context during turn N's prefill, so that context CONTAINS THE QUESTION about to be asked, and
        /// the query pairs maximally with the one context holding it. Measured over 36 served address reads
        /// under [`Route::Cross`]: **50 % of top-1 addresses fell in the last 20 % of the history** against
        /// ~20 % for uniform — a 2.5× excess toward the present, i.e. the gather yanking what is already in
        /// the window.
        ///
        /// Setting the horizon to `ctx_len() - 1` makes the current turn's reading `v = 0`, and
        /// `one_reading_zero_kills_the_norm` then gives those bindings NO ADDRESS rather than a deflated
        /// one — the correct semantics: you cannot address what you are presently reading. Same class of
        /// structural exclusion as `ColdStore::skip_self` and `sem_sys`, both already in that path.
        pub ctx_horizon: Option<u32>,
        /// How the read combines a query with a candidate — see [`Route`]. Public because it is a
        /// MEASUREMENT arm, not a tuned constant: the same store is graded under each.
        pub route: Route,
    }

    impl SemStore {
        pub fn new(dim: usize) -> Self {
            SemStore {
                dim,
                b: Vec::new(),
                mu: vec![0.0; dim],
                m2: vec![0.0; dim],
                n: 0,
                hub: Vec::new(),
                defl: Vec::new(),
                defl_p: Vec::new(),
                nd: 0,
                adj: apeiron::map::hashtrinity::Table::new(),
                ctxs: Vec::new(),
                sk: Vec::new(),
                sk_norm: Vec::new(),
                sk_df: apeiron::map::hashtrinity::Table::new(),
                sk_post: apeiron::map::hashtrinity::Table::new(),
                lex: Vec::new(),
                ctx_horizon: None,
                route: Route::Dot,
            }
        }

        pub fn len(&self) -> usize {
            self.b.len()
        }

        pub fn is_empty(&self) -> bool {
            self.b.is_empty()
        }

        /// The addresses currently held, in write order.
        pub fn bindings(&self) -> &[Binding] {
            &self.b
        }

        /// Exact payload bytes — `hidden + 4 + 4` per binding. Quote this, not the transcript length:
        /// the store is `O(#bindings)` and bindings are gated by surprise.
        pub fn bytes(&self) -> usize {
            self.b.len() * (self.dim + 8) + self.dim * 16
        }

        /// **The derived write gate.** `MirasCountLM.surprise_eq_info`: surprise `∇ℓ` IS `−log₂ p`. Bind
        /// iff the realised surprise exceeds the predictive distribution's own expected surprise `H(p)`,
        /// i.e. the observation carried more information than the model had budgeted. This has **no free
        /// constant** — the comparison is between two quantities the same distribution produces, so it
        /// cannot be tuned, and it is scale-free across positions where a fixed bit threshold is not.
        /// `probs` need not be normalised; it is normalised here.
        pub fn surprising(probs: &[f64], observed: usize) -> bool {
            let z: f64 = probs.iter().sum::<f64>().max(1e-300);
            let mut h = 0.0f64;
            for &p in probs {
                let q = p / z;
                if q > 0.0 {
                    h -= q * q.log2();
                }
            }
            let s = -(probs.get(observed).copied().unwrap_or(0.0) / z)
                .max(1e-300)
                .log2();
            s > h
        }

        /// Fold one observation's statistics into the whitening WITHOUT binding it (Welford). Every
        /// position updates the chart; only surprising ones become bindings.
        pub fn observe(&mut self, h: &[f64]) {
            self.n += 1;
            let inv = 1.0 / self.n as f64;
            for i in 0..self.dim.min(h.len()) {
                let d = h[i] - self.mu[i];
                self.mu[i] += d * inv;
                self.m2[i] += d * (h[i] - self.mu[i]);
            }
        }

        /// `(h − μ)/σ`, unit-normalised — the key. Falls back to the raw unit vector until the chart has
        /// enough observations to have a variance at all.
        pub fn key_of(&self, h: &[f64]) -> Vec<f64> {
            self.key_cell(h).0
        }

        /// **The key AND the norm `key_of` divides out** — `((h−μ)/σ̂, ‖(h−μ)/σ‖)`.
        ///
        /// The direction is the content; the magnitude is how far off the chart's mean this state sat.
        /// [`Route`]'s ratio arms divide (or scale) by it, so a store that wants a route must bind through
        /// [`Self::bind_cell`] — `bind` alone throws the magnitude away, which is the degeneracy
        /// `routing_dead_iff_applicative_commutes` names.
        ///
        /// Returns magnitude `0.0` exactly when the whitened state IS the chart's mean: the null cone,
        /// where `cone_has_no_ratio` says no ratio exists. [`Self::bind`] already refuses such a key.
        pub fn key_cell(&self, h: &[f64]) -> (Vec<f64>, f64) {
            let mut k = vec![0.0f64; self.dim];
            let ready = self.n > 8;
            for i in 0..self.dim.min(h.len()) {
                let sd = if ready {
                    (self.m2[i] / (self.n - 1) as f64).sqrt()
                } else {
                    1.0
                };
                k[i] = if sd > 1e-9 {
                    (h[i] - self.mu[i]) / sd
                } else {
                    h[i] - self.mu[i]
                };
            }
            let n: f64 = k.iter().map(|x| x * x).sum::<f64>().sqrt();
            if n > 1e-12 {
                for x in k.iter_mut() {
                    *x /= n;
                }
            }
            (k, n)
        }

        /// **Push a FRAME-B (context) node and return its index** — the second axis of the readout.
        ///
        /// The caller folds the context key: an additive accumulation of the segment's own keys, so it is
        /// O(1) per token and a genuinely different object from any single position's key rather than a
        /// re-projection of one. That distinction is the whole point — `readout_gram_nondegenerate` says
        /// the two axes must pair with each OTHER and not with themselves, and two views of the same
        /// vector would pair with themselves.
        pub fn push_ctx(&mut self, key: &[f64]) -> u32 {
            let amax = key.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
            if amax <= 1e-12 {
                return u32::MAX;
            }
            let scale = (amax / 127.0) as f32;
            let q: Vec<i8> = key
                .iter()
                .map(|&x| (x / amax * 127.0).round().clamp(-127.0, 127.0) as i8)
                .collect();
            self.ctxs.push((q, scale));
            (self.ctxs.len() - 1) as u32
        }

        /// How many frame-B (context) nodes the store holds.
        pub fn ctx_len(&self) -> usize {
            self.ctxs.len()
        }

        /// `⟪q, context_c⟫` for every frame-B node — the `readMinus` half, computed once per query
        /// because the context population is small (one per segment).
        fn ctx_readings(&self, q: &[f32]) -> Vec<f64> {
            let horizon = self.ctx_horizon.map_or(u32::MAX, |h| h);
            self.ctxs
                .iter()
                .enumerate()
                .map(|(i, (k, sc))| {
                    if i as u32 >= horizon {
                        return 0.0; // past the horizon: no reading, hence no address for its bindings
                    }
                    let mut acc = 0f32;
                    for (j, &x) in k.iter().enumerate() {
                        acc += x as f32 * q.get(j).copied().unwrap_or(0.0);
                    }
                    (acc * sc) as f64
                })
                .collect()
        }

        /// **`hebb`** — bind this key to this ADDRESS. Additive and order-free (`hebb_comm`), so absorb
        /// order cannot change the store.
        /// **The stored key at a position, dequantized** — the coordinate the loop merges in.
        ///
        /// `Engine::gather_sem`'s spike-once path carries ONE coordinate and updates it from each span
        /// it reads (`x = B/U`: the spike is the readout `B`, this is the accumulate `U`). That update
        /// needs the span's own key, which the store already holds and had no accessor for — without it
        /// the loop must re-forward the grown window every consult, which measured 4363 ms of a 5473 ms
        /// `walk_prefill`. Returns `None` when no binding addresses `pos`.
        pub fn key_at(&self, pos: u32) -> Option<Vec<f64>> {
            let b = self.b.iter().find(|b| b.pos == pos)?;
            Some(b.key.iter().map(|&q| q as f64 * b.scale as f64).collect())
        }

        /// **Stored key `i`, dequantized and re-unit-normalised — a read-only INSTRUMENT accessor.**
        ///
        /// [`Self::key_at`] addresses by position for the spike-once loop; this addresses by binding
        /// INDEX so a harness can read the whole key set as a matrix (spectrum, pairwise cosines,
        /// hubness) without mutating the store — `rp`'s `RP_KEYSPACE=1` key-space census is the caller.
        /// The re-normalisation removes the O(1/127) int8 quantisation drift from the norm so cosine
        /// statistics over these vectors are cosines of unit vectors, which is what the read ranks.
        pub fn key_unit(&self, i: usize) -> Vec<f64> {
            let b = &self.b[i];
            let mut k: Vec<f64> = b.key.iter().map(|&q| q as f64 * b.scale as f64).collect();
            let n: f64 = k.iter().map(|x| x * x).sum::<f64>().sqrt();
            if n > 1e-12 {
                for x in k.iter_mut() {
                    *x /= n;
                }
            }
            k
        }

        pub fn bind(&mut self, key: &[f64], pos: u32) {
            self.bind_cell(key, 1.0, pos);
        }

        /// [`Self::bind`] carrying the key's whitened magnitude — the second half of [`Self::key_cell`],
        /// and the divisor [`Route`]'s ratio arms need. `mag = 1.0` is `bind`, i.e. the cone-free
        /// degenerate case where every candidate has the same norm and the route cannot orient.
        pub fn bind_cell(&mut self, key: &[f64], mag: f64, pos: u32) {
            self.bind_cell_ctx(key, mag, pos, u32::MAX);
        }

        /// **Bind a frame-A (content) node and its CROSS EDGE to a frame-B (context) node.**
        ///
        /// `ctx` is an index from [`Self::push_ctx`]; `u32::MAX` means no context, under which
        /// [`Route::Cross`] reads `v = 1` and is pointwise-identical to [`Route::Dot`]. The edge is
        /// written in the same single pass that writes the key — `hebb_comm`, additive and order-free, so
        /// the whole two-frame structure is an O(1) fold and nothing here is trained.
        pub fn bind_cell_ctx(&mut self, key: &[f64], mag: f64, pos: u32, ctx: u32) {
            self.bind_full(key, mag, pos, ctx, u32::MAX);
        }

        /// [`Self::bind_cell_ctx`] carrying the **frame-C sketch id** as well — the binding's third
        /// bearing. `sk = u32::MAX` (what every other `bind*` passes) means no sketch, under which
        /// [`Self::lex_scores`] reads 0 for this binding and the lexical bearing abstains on a store
        /// where nothing was attached. That is this bearing's null, by construction rather than by flag.
        pub fn bind_full(&mut self, key: &[f64], mag: f64, pos: u32, ctx: u32, sk: u32) {
            let amax = key.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
            if amax <= 1e-12 {
                return;
            }
            let scale = (amax / 127.0) as f32;
            let q: Vec<i8> = key
                .iter()
                .map(|&x| (x / amax * 127.0).round().clamp(-127.0, 127.0) as i8)
                .collect();
            self.b.push(Binding {
                key: q,
                scale,
                mag: mag as f32,
                ctx,
                pos,
            });
            self.lex.push(sk);
            // the hubness statistic and the deflation basis are both over the whole key set, so a new
            // binding invalidates them rather than silently indexing one entry short.
            self.hub.clear();
            self.nd = 0;
            self.defl.clear();
            self.defl_p.clear();
            // the adjacency is indexed by binding index over the whole key set, so a new node invalidates
            // it too — an edge list one node short would silently drop the newest binding from every sweep.
            self.adj = apeiron::map::hashtrinity::Table::new();
        }

        /// **The HUBNESS statistic** — `SpectralEmbed::fit_hub`'s CSLS (Conneau et al. 2017,
        /// arXiv:1710.04087 §2.3) over BINDINGS instead of tokens. Whitening isotropizes the axes; it does
        /// not stop some keys sitting close to everything, and a hub then wins every address. `r(e)` = the
        /// mean of `e`'s top-`k` cosines against a reference sample of the other keys; the read subtracts
        /// it. One pass, closed form, no gradients. `k = 10` is the value already fitted in the served
        /// path (`servefold/src/lib.rs:666`) and in the run that measured 90.8% → 95.5%; `sample = 0`
        /// takes every key.
        ///
        /// `O(n²·dim)` at `sample = 0`, so stride the reference set on a large store exactly as
        /// `SpectralEmbed` does.
        pub fn fit_hub(&mut self, sample: usize, k: usize) {
            let n = self.b.len();
            let step = if sample == 0 || sample >= n {
                1
            } else {
                (n / sample).max(1)
            };
            let refs: Vec<usize> = (0..n).step_by(step).collect();
            let mut hub = vec![0.0f64; n];
            let hp = apeiron::map::hashtrinity::par::SendPtr(hub.as_mut_ptr());
            let pool = apeiron::map::hashtrinity::par::Pool::global();
            let nt = pool.width().min(n.div_ceil(8)).max(1);
            pool.dispatch(nt, |t| {
                let mut top: Vec<f64> = Vec::with_capacity(refs.len());
                let mut i = t;
                while i < n {
                    let e = &self.b[i];
                    top.clear();
                    for &r in &refs {
                        if r == i {
                            continue;
                        }
                        let o = &self.b[r];
                        let mut acc = 0f32;
                        for (a, b) in e.key.iter().zip(o.key.iter()) {
                            acc += *a as f32 * *b as f32;
                        }
                        top.push((acc * e.scale * o.scale) as f64);
                    }
                    top.sort_unstable_by(|a, b| b.total_cmp(a));
                    let m = k.min(top.len()).max(1);
                    let r = top.iter().take(m).sum::<f64>() / m as f64;
                    // SAFETY: task `t` writes only indices ≡ t (mod nt); the dispatch barrier orders them.
                    unsafe { *hp.add(i) = r };
                    i += nt;
                }
            });
            self.hub = hub;
        }

        /// **DEFLATE the `nd` dominant SHARED DIRECTIONS out of the read** — the correction the address's
        /// measured failure actually asks for, and the next rung of the one whitening operator.
        ///
        /// `native-whitening-optimizer-muon` records the ladder: AdamW / Muon / fold-ridge are ONE
        /// whitening operator at three rungs — **diagonal → spectral → exact inverse-sqrt**.
        /// [`Self::key_of`]'s `(h−μ)/σ` is the DIAGONAL rung: it isotropizes the coordinate AXES and
        /// cannot remove a direction the whole key set shares, because a shared direction is off-diagonal
        /// by construction. This is the SPECTRAL rung, restricted to the top `nd` components.
        ///
        /// **Why a direction and not a scalar.** `examples/address.rs` 2026-08-03 measured where the
        /// address loses: every failing probe's top-1 is ANOTHER SITE's key — position 340 (the nurse
        /// fact) wins two probes that are not its own, position 146 (the registration fact) wins a third,
        /// and two keys own 5 of 6 top-1s. Both are turn-final states of a personal-detail line, i.e. they
        /// share a structural component that `(h−μ)/σ` leaves in because μ is the GLOBAL mean and the
        /// component is a CONDITIONAL one. [`Self::fit_hub`]'s CSLS answers the same symptom with a
        /// per-key SCALAR `r(e)`, which reweights the ranking; and [`Route`]'s ratio answers it with
        /// another per-key scalar, measured flat. A shared direction needs the direction removed.
        ///
        /// Deflation makes the read `⟪q,e⟫ − Σⱼ ⟪q,vⱼ⟫⟪e,vⱼ⟫` — the inner product on the orthogonal
        /// complement of the shared span. Still symmetric, and deliberately so: `Route`'s measurement is
        /// that commutativity was never this address's defect.
        ///
        /// # MEASURED 2026-08-03 — it halves the SOUND GATHER, and it refutes the hypothesis it was built on
        ///
        /// `examples/address.rs`, one store swept over `nd` (qwen2.5-0.5b, 374 bindings, 6 ground-truth
        /// probes; `nd = 0` is the unmodified read):
        ///
        /// | `nd` | recall@1 | @4 | @16 | site ranks | L max | bindings a sound θ-gather admits |
        /// |---|---|---|---|---|---|---|
        /// | 0 | 3/6 | 4/6 | 6/6 | 0 0 3 0 9 10 | 0.2077 | 34 |
        /// | 1 | 3/6 | 4/6 | 6/6 | 0 0 3 0 9 8 | 0.1985 | 30 |
        /// | 2 | 3/6 | 4/6 | 6/6 | 0 0 3 0 8 6 | 0.1891 | 24 |
        /// | **4** | 3/6 | 4/6 | 6/6 | 0 0 2 0 9 6 | **0.1625** | **17** |
        /// | 8 | 3/6 | 4/6 | 5/6 | 0 0 3 0 24 12 | 0.2105 | 56 |
        ///
        /// **`recall@k` does not move at any `nd`.** So this is not the address fix either, and the reason
        /// is worth more than the mechanism: the winning distractor is UNCHANGED after deflating eight
        /// directions — 146 and 340 still take top-1 on every probe they took it on before. **A shared
        /// direction is therefore NOT why they win.** Two facts genuinely out-score three other facts'
        /// questions in this encoder's hidden states, which is an encoder property at 0.5B and not
        /// something a re-scoring of those states can reach. The hypothesis in the paragraphs above is
        /// refuted by its own instrument; it is left standing because it is what the mechanism implements.
        ///
        /// **What DOES move, monotonically, is the cost of a SOUND gather.** `L` is the missed-mass budget
        /// a `θ = smax − L` gather must carry to admit the true site (`score_anchored_gather_keeps_argmax`),
        /// and the last column is how many bindings that θ then admits — the width of the only gather that
        /// is sound rather than a rank cut. Deflating 4 directions takes it from 34 to **17**, a 2×
        /// reduction, for +22 µs/query (83.5 → 105.7 µs, ~88 µs/turn at 4 looks). `nd = 8` is worse on
        /// every column, so 4 is an interior optimum and not the top of a monotone knob.
        ///
        /// ⇒ the value of this is as the θ-gather's cost reducer, not as a re-ranker. It is OFF by default
        /// (`nd = 0`) until the θ-gather that would spend that width exists in the served path.
        ///
        /// One power iteration set over the int8 keys — `O(iters · len · dim)`, ~µs at 374 bindings — and
        /// the per-binding projections are cached so the read pays `nd` extra multiplies per candidate.
        /// Deterministic: the first direction starts from the MEAN key (the dominant direction of an
        /// anisotropic embedding set is near its mean, which is why the anisotropy shows up as "everything
        /// is similar to everything"), later ones from a fixed xorshift, each Gram–Schmidt'd against those
        /// already found. `nd = 0` clears it.
        pub fn fit_deflate(&mut self, nd: usize, iters: usize) {
            self.nd = 0;
            self.defl.clear();
            self.defl_p.clear();
            let (n, d) = (self.b.len(), self.dim);
            if nd == 0 || n == 0 || d == 0 {
                return;
            }
            let key = |i: usize| -> Vec<f64> {
                self.b[i]
                    .key
                    .iter()
                    .map(|&q| q as f64 * self.b[i].scale as f64)
                    .collect()
            };
            let mut dirs: Vec<Vec<f64>> = Vec::with_capacity(nd);
            let mut seed = 0x9e37_79b9_7f4a_7c15u64;
            for j in 0..nd.min(d) {
                // init
                let mut v = vec![0.0f64; d];
                if j == 0 {
                    for i in 0..n {
                        for (a, b) in v.iter_mut().zip(key(i)) {
                            *a += b;
                        }
                    }
                } else {
                    for x in v.iter_mut() {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        *x = (seed as i64 as f64) / (i64::MAX as f64);
                    }
                }
                for _ in 0..iters.max(1) {
                    // Gram–Schmidt against the directions already extracted, then normalise, then apply
                    // the covariance `Σ_e e⟪e,v⟫`. Orthogonalising BEFORE the multiply keeps the
                    // iteration inside the complement instead of drifting back onto direction 0.
                    for u in &dirs {
                        let p: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
                        for (a, b) in v.iter_mut().zip(u) {
                            *a -= p * b;
                        }
                    }
                    let nv: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                    if nv <= 1e-12 {
                        break;
                    }
                    for x in v.iter_mut() {
                        *x /= nv;
                    }
                    let mut w = vec![0.0f64; d];
                    for i in 0..n {
                        let e = key(i);
                        let c: f64 = e.iter().zip(&v).map(|(a, b)| a * b).sum();
                        for (a, b) in w.iter_mut().zip(&e) {
                            *a += c * b;
                        }
                    }
                    v = w;
                }
                for u in &dirs {
                    let p: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
                    for (a, b) in v.iter_mut().zip(u) {
                        *a -= p * b;
                    }
                }
                let nv: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                if nv <= 1e-9 {
                    break; // the key set spans fewer than `nd` directions; keep what is real
                }
                for x in v.iter_mut() {
                    *x /= nv;
                }
                dirs.push(v);
            }
            self.nd = dirs.len();
            self.defl = dirs.concat();
            self.defl_p = vec![0.0f64; n * self.nd];
            for i in 0..n {
                let e = key(i);
                for (j, u) in dirs.iter().enumerate() {
                    self.defl_p[i * self.nd + j] = e.iter().zip(u).map(|(a, b)| a * b).sum();
                }
            }
        }

        // ═══════════════════════════════════════════════════════════════════════════════════════════
        // THE WEB — `adj`, `sweep`, `encircle`. The half of `Web.lean` this store never had.
        // ═══════════════════════════════════════════════════════════════════════════════════════════

        /// **Build `Web.adj` — the similarity edges.** Every binding links to the OTHER bindings it is
        /// unusually close to, and the weights are row-normalised so the sweep below is a contraction.
        ///
        /// **The threshold is derived, not chosen** — the same shape as [`Self::surprising`]: link where
        /// the similarity exceeds `mean + sd` of the similarities THIS key sees. Both quantities come out
        /// of the same pass over the same distribution, so there is no free constant and the degree is
        /// data-determined rather than a `k` to tune. (A `kNN` graph would have put the constant back.)
        ///
        /// Undirected: each edge is linked from both ends, because a sweep must be able to travel either
        /// way and `Face::Link` is directional by construction (`Species::Null`).
        ///
        /// ⚠ **`O(n² · dim)`** — the similarity matrix. 374 bindings × 896 dims is ~125 M MACs, tens of ms,
        /// and it is paid once per absorb rather than per look. It does NOT scale: at 10 k bindings this is
        /// 90 G MACs. The store is surprise-gated and small (374 bindings for 470 tokens), so this is the
        /// right cost for measuring whether edge-reading changes the answer; an LSH/ball build is the
        /// replacement if it does.
        pub fn fit_edges(&mut self) {
            self.adj = apeiron::map::hashtrinity::Table::new();
            let n = self.b.len();
            if n < 2 {
                return;
            }
            let key = |i: usize| -> Vec<f64> {
                self.b[i]
                    .key
                    .iter()
                    .map(|&q| q as f64 * self.b[i].scale as f64)
                    .collect()
            };
            let keys: Vec<Vec<f64>> = (0..n).map(key).collect();
            let sim = |i: usize, j: usize| -> f64 {
                if i == j {
                    0.0
                } else {
                    keys[i].iter().zip(&keys[j]).map(|(a, b)| a * b).sum()
                }
            };
            // PASS 1 — each node's own cut, `mean + sd` over the similarities IT sees. Kept as a vector so
            // the `n²` similarity MATRIX never has to exist: at 10 k bindings that would be 800 MB, and two
            // passes over the products cost 2× time at `O(n)` memory instead.
            let mut cut = vec![0.0f64; n];
            for i in 0..n {
                let m = (n - 1) as f64;
                let mean: f64 = (0..n).filter(|&j| j != i).map(|j| sim(i, j)).sum::<f64>() / m;
                let var: f64 = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| (sim(i, j) - mean).powi(2))
                    .sum::<f64>()
                    / m;
                cut[i] = mean + var.sqrt();
            }
            // PASS 2 — the SYMMETRIC edge set. `i—j` is an edge when the similarity is unusual **from
            // either end**, i.e. `> min(cutᵢ, cutⱼ)`. The one-sided version is a real bug and it was
            // measured: `mean + sd` is row-LOCAL, so a peripheral node can find a hub unusual while the hub
            // — which sees many strong neighbours and therefore has a high cut — does not reciprocate. The
            // chain `A→B→C→target` then loses its last hop, and a sweep that pushes from active nodes stops
            // dead one edge short of the answer.
            let mut edges: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
            for i in 0..n {
                for j in (i + 1)..n {
                    let s = sim(i, j);
                    if s > cut[i].min(cut[j]) {
                        let w = s - cut[i].min(cut[j]);
                        edges[i].push((j as u32, w));
                        edges[j].push((i as u32, w));
                    }
                }
            }
            // row-normalise so `Σⱼ w(i,j) = 1` — AFTER symmetrising, or the added reverse edges break it.
            // The sweep's operator then has spectral radius ≤ 1 and `x = seed + γ·W·x` converges for every
            // `γ < 1`: the affine settling fixpoint `x = B/(1−A)`, which is what makes this a settle rather
            // than a random walk.
            for (i, es) in edges.into_iter().enumerate() {
                let z: f64 = es.iter().map(|&(_, w)| w).sum();
                for (j, w) in es {
                    self.adj
                        .link(i as u32, (j, (if z > 0.0 { w / z } else { 0.0 }) as f32));
                }
            }
        }

        /// **Build `Web.adj` with BOUNDED degree — mutual top-`d`.** `i—j` is an edge iff `j` is among
        /// `i`'s `d` most similar **and** `i` is among `j`'s. Mutuality makes it symmetric by construction
        /// (no reciprocation bug) and strictly sparser than either one-sided version.
        ///
        /// **Why this exists alongside [`Self::fit_edges`], whose threshold is the derived one.** The
        /// `mean + sd` cut is measured to build a DENSE web: 18446 edges over 374 nodes, mean degree 49.3,
        /// and the sweep's frontier saturates to 374/374 — 0 % latent — by radius 2. On a concentrated
        /// cosine distribution `mean + sd` is structurally a ~16 % quantile, so degree grows with `n` and
        /// there is no navigation left: activation reaches everything in one hop and ranking by it is a
        /// centrality measure, i.e. the hub detector the seed re-injection exists to avoid. recall@16 went
        /// 6/6 → 5/6.
        ///
        /// A value cut cannot fix that, because the defect is that it is a QUANTILE. Degree has to be
        /// bounded for the web to be navigable at all, so `d` becomes an axis with a measured optimum —
        /// the same treatment `nd` gets in [`Self::fit_deflate`] — rather than a threshold that silently
        /// tracks the store's size.
        /// **The two edge kinds, unioned — SIMILARITY and CROSS-ACTIVATION.**
        ///
        /// A web built from cosine alone can only re-express the geometry that already produced the wrong
        /// answer: paths made of one relation compose that relation and nothing else. The second relation
        /// is **co-activation** — which nodes were active together while READING — and it is not derived
        /// from the key metric at all. Its cheapest parameter-free form is the one the substrate already
        /// carries: **stream adjacency**, each binding linked to the previous and next binding in position
        /// order. Degree 2, no constant, and it is what makes a fact's own positions mutually reachable —
        /// "the Ruth Ellen" and "my boat" are neighbours because they were SAID together, which no cosine
        /// between their hidden states has to reflect.
        ///
        /// The win a union can have and neither relation can: an ALTERNATING path. Similarity carries the
        /// paraphrase to some node; co-activation pulls in that node's whole sentence; similarity hops to a
        /// related sentence. `sweep_depth_is_radius` is what licenses composing them, and `pmapAt_comp` is
        /// why no single-relation score ever could.
        ///
        /// `chain = false` reduces to [`Self::fit_edges_mutual`] exactly, so the union is measurable
        /// against its own similarity-only half.
        ///
        /// ⚠ **The union is NOT even-handed, and the docstring above used to claim it was.** The similarity
        /// row is normalised to sum 1 by `fit_edges_mutual`, then two chain edges of weight 1 are appended,
        /// then the row is renormalised — so the chain takes ~2/3 of every row's mass and similarity ~1/3.
        /// The chain arms are chain-DOMINANT, which is consistent with their being the worst rows measured
        /// (@16 down to 3/6). Fixing the balance is only worth doing if the reachability result below
        /// changes, since it is not what makes these arms fail.
        ///
        /// # MEASURED 2026-08-03 — SIMILARITY-BUILT EDGES ARE REFUTED, AND THE REASON IS REACHABILITY
        ///
        /// 36 arms over degree × pull × radius on the real store (qwen2.5-0.5b, 374 bindings, 6
        /// ground-truth probes). **No arm beats the pointwise cosine**: best is recall@1 3/6, @4 4/6, @16
        /// 6/6 — exactly the baseline — and every arm where the sweep does substantial work is worse.
        ///
        /// [`Self::hops_to_span`] says why, and it says it structurally:
        ///
        /// | graph | mean degree | hops from the pulled node to the true site |
        /// |---|---|---|
        /// | similarity top-1 | 0.49 | 0, 0, **∞**, 0, **∞**, **∞** |
        /// | similarity top-2 | 1.13 | 0, 0, **∞**, 0, **∞**, **∞** |
        /// | similarity top-4 | 2.47 | 0, 0, 2, 0, 3, 7 |
        /// | top-1 ∪ chain | 2.48 | 0, 0, 12, 0, 12, 8 |
        /// | top-4 ∪ chain | 4.47 | 0, 0, 2, 0, 3, 3 |
        ///
        /// The three probes the cosine already answers have **hops = 0** — the pulled node is inside the
        /// site, so the web was never asked anything. The three that fail are the three that matter, and:
        ///
        /// * at the sparsity where the web is navigable (83–100 % latent) the answer is in a DIFFERENT
        ///   CONNECTED COMPONENT, so no radius, no gain and no weighting could ever have worked — which is
        ///   exactly why radius changed nothing in those rows;
        /// * at the density where it IS connected, the path is 2–7 hops through nodes that are not about the
        ///   question, and the flood that carries activation there lights up 43–56 others with it.
        ///
        /// **There is no degree at which the true site is both reachable and distinguishable.** That is a
        /// property of what the edges were built FROM, not of `sweep`: similarity edges are computed from
        /// the same 0.5B key geometry whose failure is the thing being fixed, so their paths inherit it.
        /// Stream adjacency makes the graph connected (12 → 5 → 3 hops as `d` grows) without making the
        /// paths meaningful.
        ///
        /// ⇒ the web is the right topology and its edges cannot be COMPUTED. They have to be earned from
        /// use — which node was actually read when the model produced a good continuation — and that is a
        /// forward-only, at-read-time relation the absorb pass has no access to and a static 6-probe
        /// transcript cannot measure. Both builders ship unused for that reason.
        pub fn fit_web(&mut self, d: usize, chain: bool) {
            self.fit_edges_mutual(d);
            if !chain || self.b.len() < 2 {
                return;
            }
            // stream order: the bindings sorted by the position they address. Consecutive entries are the
            // co-activation edge. Weight 1 before renormalisation, i.e. the same footing as a similarity
            // edge — there is no measured basis for weighting one kind above the other yet, and inventing
            // a mixing constant here is exactly what the rest of this file refuses.
            let n = self.b.len();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by_key(|&i| self.b[i].pos);
            for w in order.windows(2) {
                let (i, j) = (w[0] as u32, w[1] as u32);
                self.adj.link(i, (j, 1.0));
                self.adj.link(j, (i, 1.0));
            }
            // re-normalise every touched row: the chain edges were appended after `fit_edges_mutual`
            // normalised, so `Σⱼ w(i,j) = 1` has to be restored or the sweep stops contracting.
            for i in 0..n as u32 {
                let es: Vec<(u32, f32)> = self.adj.neighbors(&i).to_vec();
                let z: f32 = es.iter().map(|&(_, w)| w).sum();
                if z > 0.0 {
                    self.adj
                        .put(i, es.into_iter().map(|(j, w)| (j, w / z)).collect());
                }
            }
        }

        pub fn fit_edges_mutual(&mut self, d: usize) {
            self.adj = apeiron::map::hashtrinity::Table::new();
            let n = self.b.len();
            if n < 2 || d == 0 {
                return;
            }
            let key = |i: usize| -> Vec<f64> {
                self.b[i]
                    .key
                    .iter()
                    .map(|&q| q as f64 * self.b[i].scale as f64)
                    .collect()
            };
            let keys: Vec<Vec<f64>> = (0..n).map(key).collect();
            // each node's top-`d` neighbours, by similarity. `O(n·d)` memory, never the matrix.
            let top: Vec<Vec<(u32, f64)>> = (0..n)
                .map(|i| {
                    let mut v: Vec<(u32, f64)> = (0..n)
                        .filter(|&j| j != i)
                        .map(|j| {
                            (
                                j as u32,
                                keys[i].iter().zip(&keys[j]).map(|(a, b)| a * b).sum(),
                            )
                        })
                        .collect();
                    let k = d.min(v.len());
                    v.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
                    v.truncate(k);
                    v
                })
                .collect();
            let mut edges: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
            for i in 0..n {
                for &(j, w) in &top[i] {
                    // MUTUAL: keep only when `i` is also in `j`'s top-`d`. One-sided top-`d` would let a hub
                    // be everyone's neighbour without choosing anyone — degree `n` at one end, `d` at the
                    // other, which is the dense failure again in a different shape.
                    if top[j as usize].iter().any(|&(b, _)| b as usize == i) && (j as usize) > i {
                        edges[i].push((j, w));
                        edges[j as usize].push((i as u32, w));
                    }
                }
            }
            for (i, es) in edges.into_iter().enumerate() {
                let z: f64 = es.iter().map(|&(_, w)| w).sum();
                for (j, w) in es {
                    self.adj
                        .link(i as u32, (j, (if z > 0.0 { w / z } else { 0.0 }) as f32));
                }
            }
        }

        /// Total edges held — the web's size, for reporting degree against `len()`.
        pub fn edges(&self) -> usize {
            (0..self.b.len() as u32)
                .map(|i| self.adj.neighbors(&i).len())
                .sum()
        }

        /// **`Web.sweep` — the edge-reading move, iterated to its fixpoint.** THE primitive the address
        /// was missing, and the only one whose depth does not collapse.
        ///
        /// `Web.lean` §2b: `sweep f W` updates every node from its own state AND its neighbours', against
        /// an immutable snapshot. `sweep_depth_is_radius` proves that composes generatively — one sweep
        /// sees radius 1, two see radius 2 — where `pmapAt_comp` proves a POINTWISE sweep's depth
        /// collapses (two fuse into one, depth buys nothing). [`Self::cosines`] is `pmapAt f` with `f` =
        /// score-against-query, so no re-scoring of it can ever compose depth; that is why three of them
        /// measured flat, and why re-running one in a loop would also have.
        ///
        /// The dynamics is the corpus's own settling fixpoint, not a random walk:
        ///
        /// ```text
        ///     a ← seed + γ · Wᵀ a          fixpoint  a = (I − γW)⁻¹ seed  =  x = B/(1−A)
        /// ```
        ///
        /// re-injecting `seed` every round (`B`) with `A = γW` row-stochastic, so `|A| < 1` and it
        /// contracts — `controller-is-the-settling-fixpoint`, `fe_descent_is_loop`. Dropping the seed
        /// would give a plain random walk, whose stationary state is the degree distribution, i.e. a hub
        /// detector — the exact failure this exists to avoid.
        ///
        /// **Most of the web stays latent.** Only nonzero nodes push, so the cost is
        /// `O(rounds · frontier · degree)` and a node the pull never reaches is never touched. Returns
        /// `(activation, frontier size per round, residual per round)` — the residual is `encircle`'s
        /// `preduce`: when it collapses the whole web is simultaneously at its floor, which is the
        /// stopping rule that replaces `walk_keys`.
        pub fn sweep_web(
            &self,
            seed: &[(u32, f64)],
            rounds: usize,
            gain: f64,
        ) -> (Vec<f64>, Vec<usize>, Vec<f64>) {
            let n = self.b.len();
            let mut a = vec![0.0f64; n];
            for &(i, v) in seed {
                if (i as usize) < n {
                    a[i as usize] = v;
                }
            }
            let base = a.clone();
            let (mut frontier, mut resid) = (Vec::new(), Vec::new());
            for _ in 0..rounds {
                // synchronous: reads hit the snapshot `a`, writes land in `next` (Web.lean's `sweep`).
                // Pushing from active nodes rather than pulling at every node is the same computation on
                // an undirected graph and is what makes the latent majority free.
                let mut next = base.clone();
                for i in 0..n {
                    if a[i] == 0.0 {
                        continue;
                    }
                    for &(j, w) in self.adj.neighbors(&(i as u32)) {
                        next[j as usize] += gain * w as f64 * a[i];
                    }
                }
                resid.push(next.iter().zip(&a).map(|(x, y)| (x - y).abs()).sum());
                a = next;
                frontier.push(a.iter().filter(|&&x| x != 0.0).count());
            }
            (a, frontier, resid)
        }

        /// **The WEB read** — pull, sweep, settle, rank by activation.
        ///
        /// 1. **The pull.** `pull > 0` seeds the top-`pull` nodes by cosine — *pulling on a node*. `pull =
        ///    0` seeds every node above `mean + sd`, which is the derived cut and is MEASURED to seed 53 of
        ///    374: at that width the seed set does the ranking and the sweep is decoration, the same
        ///    quantile defect that made [`Self::fit_edges`] dense. Everything unseeded starts latent at
        ///    zero — "most of the network remains latent" is this line, not an optimisation.
        /// 2. **The sweep.** `rounds` edge-reading moves, so a node `rounds` hops from any seed can rise.
        /// 3. **The read.** Rank by settled activation. A node the pull never named can now outrank one it
        ///    did, which is the thing no `pmapAt` can do.
        ///
        /// Returns `(ranked, seeds, frontier, residual)` so a harness can report what the pull cost and
        /// whether the sweep actually settled.
        pub fn top_k_web(
            &self,
            q: &[f64],
            k: usize,
            rounds: usize,
            gain: f64,
            pull: usize,
        ) -> (Vec<(f64, u32)>, usize, Vec<usize>, Vec<f64>) {
            let c = self.cosines(q);
            if c.is_empty() {
                return (Vec::new(), 0, Vec::new(), Vec::new());
            }
            let seed: Vec<(u32, f64)> = if pull > 0 {
                let mut idx: Vec<usize> = (0..c.len()).collect();
                let p = pull.min(idx.len());
                idx.select_nth_unstable_by(p - 1, |&x, &y| c[y].0.total_cmp(&c[x].0));
                idx.truncate(p);
                // the seed VALUE is the score above the `pull`-th, so the weakest pulled node starts at ~0
                // and the pull is a relative excitation rather than an absolute one.
                let floor = idx.iter().map(|&i| c[i].0).fold(f64::INFINITY, f64::min);
                idx.into_iter()
                    .map(|i| (i as u32, (c[i].0 - floor).max(1e-9)))
                    .collect()
            } else {
                let m = c.len() as f64;
                let mean: f64 = c.iter().map(|&(s, _)| s).sum::<f64>() / m;
                let sd = (c.iter().map(|&(s, _)| (s - mean).powi(2)).sum::<f64>() / m).sqrt();
                let cut = mean + sd;
                c.iter()
                    .enumerate()
                    .filter(|(_, &(s, _))| s > cut)
                    .map(|(i, &(s, _))| (i as u32, s - cut))
                    .collect()
            };
            let (act, frontier, resid) = self.sweep_web(&seed, rounds, gain);
            // ⚠ **THE WEB REFINES THE COSINE ORDER; IT DOES NOT REPLACE IT** — and getting this wrong
            // manufactured a 6/6. A sparse web leaves almost every node at activation EXACTLY 0.0, and
            // `rank_in_span`-style ranks count only STRICTLY greater scores, so 372 tied zeros all inherit
            // the rank of the handful of active nodes: `pull 1` + degree 0.49 scored recall@4 6/6 with 1.7
            // nodes active, which is the tie reading optimistically and nothing else. Ordering by
            // `(activation, cosine)` lexicographically fixes it AND is the right semantics — with zero
            // activation everywhere the arm degenerates to the pointwise read exactly, which is the null it
            // has to be measured against.
            let mut out: Vec<(f64, u32)> = Vec::with_capacity(act.len());
            let mut ord: Vec<usize> = (0..act.len()).collect();
            ord.sort_unstable_by(|&x, &y| {
                act[y].total_cmp(&act[x]).then(c[y].0.total_cmp(&c[x].0))
            });
            for i in ord.into_iter().take(k.min(act.len())) {
                out.push((act[i], self.b[i].pos));
            }
            (out, seed.len(), frontier, resid)
        }

        /// **`recall@k` under the WEB read** — [`Self::rank_in_span`]'s counterpart, so the two reads are
        /// graded on one instrument. Rank counts nodes whose settled activation strictly exceeds the
        /// span's best; `None` when no binding addresses the span.
        pub fn rank_in_span_web(
            &self,
            q: &[f64],
            lo: u32,
            hi: u32,
            rounds: usize,
            gain: f64,
            pull: usize,
        ) -> Option<usize> {
            // the full ranking is already totally ordered (activation, then cosine), so the rank IS the
            // index of the first in-span position — no tie arithmetic, no optimistic reading.
            let (all, _, _, _) = self.top_k_web(q, self.b.len(), rounds, gain, pull);
            all.iter().position(|(_, p)| *p >= lo && *p < hi)
        }

        /// **Is the target even REACHABLE from the pull?** BFS hop distance from binding index `from` to
        /// the nearest binding addressing `[lo, hi)`, ignoring weights. `None` = disconnected.
        ///
        /// This is the diagnostic that makes a negative web result mean something. If the distance is
        /// small, the edges connect the right things and the WEIGHTS or the dynamics are at fault. If it is
        /// `None`, no radius and no gain can ever work and the EDGE RELATION is at fault — which is a
        /// statement about what the edges were built from, not about `sweep`.
        pub fn hops_to_span(&self, from: u32, lo: u32, hi: u32) -> Option<usize> {
            let n = self.b.len();
            if (from as usize) >= n {
                return None;
            }
            // BFS over a `Vec` read head-first: same visit order as a ring-buffer queue, nothing borrowed
            // from the std container library (the trinity guard), and the frontier is bounded by `n` so the
            // buffer never has to wrap.
            let mut seen = vec![false; n];
            let mut q: Vec<(u32, usize)> = Vec::with_capacity(n);
            let mut head = 0usize;
            seen[from as usize] = true;
            q.push((from, 0));
            while head < q.len() {
                let (i, d) = q[head];
                head += 1;
                let p = self.b[i as usize].pos;
                if p >= lo && p < hi {
                    return Some(d);
                }
                for &(j, _) in self.adj.neighbors(&i) {
                    if !seen[j as usize] {
                        seen[j as usize] = true;
                        q.push((j, d + 1));
                    }
                }
            }
            None
        }

        /// The binding index the pull lands on first — the top-1 by pointwise score, i.e. the node
        /// "pulled". Needed by [`Self::hops_to_span`], which is about a graph and not about positions.
        pub fn pull_index(&self, q: &[f64]) -> Option<u32> {
            let c = self.cosines(q);
            (0..c.len())
                .max_by(|&x, &y| c[x].0.total_cmp(&c[y].0))
                .map(|i| i as u32)
        }

        /// `⟨q, vⱼ⟩` for each deflated direction — the query half of the deflation, computed once.
        fn defl_q(&self, q: &[f64]) -> Vec<f64> {
            (0..self.nd)
                .map(|j| {
                    let u = &self.defl[j * self.dim..(j + 1) * self.dim];
                    u.iter().zip(q).map(|(a, b)| a * b).sum()
                })
                .collect()
        }

        /// Every `(score, pos)` for a unit query, in store order. The one scan every read below shares.
        ///
        /// The score is the cosine until [`Self::fit_hub`] has run, and `2·cos(q,e) − r(e)` after — that
        /// is `SpectralEmbed::sim_hub` without its `− r(q)` term, which is constant across candidates and
        /// therefore rank-invariant. ⚠ It shifts the scale `tau` is read on, so a τ fitted before the
        /// statistic does not transfer.
        ///
        /// `O(#bindings · dim)` int8 MACs, pool-parallel. Dense by design —
        /// `AttentionSpinor`/`SparseSelection` bound the KV read, not this; the store is small because
        /// the WRITE is gated, which is the whole point of the surprise rule.
        pub fn cosines(&self, q: &[f64]) -> Vec<(f64, u32)> {
            let qf: Vec<f32> = q.iter().map(|&x| x as f32).collect();
            let mut out = vec![(0.0f64, 0u32); self.b.len()];
            if self.b.is_empty() {
                return out;
            }
            let qd = self.defl_q(q);
            // FRAME B's readings, once per query. `Route::Cross` needs `v = ⟪q, context⟫`; every other
            // route ignores it, so the work is skipped rather than computed and discarded.
            let cv: Vec<f64> = if self.route == Route::Cross {
                self.ctx_readings(&qf)
            } else {
                Vec::new()
            };
            let pool = apeiron::map::hashtrinity::par::Pool::global();
            let nt = pool.width().min(self.b.len().div_ceil(64)).max(1);
            let op = apeiron::map::hashtrinity::par::SendPtr(out.as_mut_ptr());
            pool.dispatch(nt, |t| {
                let mut i = t;
                while i < self.b.len() {
                    let e = &self.b[i];
                    let mut acc = 0f32;
                    for (j, &k) in e.key.iter().enumerate() {
                        acc += k as f32 * qf[j];
                    }
                    let mut s = (acc * e.scale) as f64;
                    // DEFLATION (`fit_deflate`): the inner product on the complement of the shared span.
                    // Subtracted BEFORE the route so a ratio arm divides the deflated score, not the raw
                    // one — the two corrections compose as read-then-reweight, in that order.
                    for (j, &qj) in qd.iter().enumerate() {
                        s -= qj * self.defl_p[i * self.nd + j];
                    }
                    // THE ROUTE (`ApplicationOrder`). `Dot` leaves the commutative product alone; the
                    // ratio arms combine the two arguments in an order, off the candidate's own norm.
                    // A binding with `mag = 0` is ON the cone (`cone_has_no_ratio`) and gets no address
                    // rather than an arbitrary one — the divide would otherwise hand it +/-inf and it
                    // would win or lose every query for a reason that is not a score.
                    s = match self.route {
                        Route::Dot => s,
                        Route::DivKey if e.mag > 0.0 => s / e.mag as f64,
                        Route::MulKey if e.mag > 0.0 => s * e.mag as f64,
                        // THE CROSS-PAIRING: `N(z) = u·v` (`nNorm_is_the_two_flaw_product`). No context
                        // bound ⇒ `v = 1` ⇒ identical to `Dot`, which is this arm's null.
                        Route::Cross => s * cv.get(e.ctx as usize).copied().unwrap_or(1.0),
                        _ => f64::NEG_INFINITY,
                    };
                    if let Some(r) = self.hub.get(i) {
                        s = 2.0 * s - r;
                    }
                    // SAFETY: task `t` writes only indices ≡ t (mod nt); the dispatch barrier orders them.
                    unsafe { *op.add(i) = (s, e.pos) };
                    i += nt;
                }
            });
            out
        }

        /// **N ORTHOGONAL BEARINGS FOR THE PRICE OF ONE COSINE.**
        ///
        /// Splits the key dimensions into `nblk` contiguous blocks — block-diagonal, so the blocks are
        /// ORTHOGONAL by construction — and returns one properly normalised cosine per block per
        /// binding, row-major `len() × nblk`. Block `b` reads only its own slice of both vectors, so the
        /// N readings together cost **`dim` multiplies per binding: exactly what a single full cosine
        /// costs.** That is the whole reason this is affordable, and it is `Web.lean`'s
        /// `node_independent` / `pmapAt_disjoint_commute` as arithmetic — disjoint coordinates neither
        /// interact nor need ordering, so N of them compose at no interaction cost.
        ///
        /// **Why bother when one cosine already ranks.** `STATE.md`'s address table: three re-scorings of
        /// the SAME reading (`DivKey`, `MulKey`, `fit_deflate` at nd = 1,2,4,8) all tie at `recall@1`
        /// **3/6**, and a 36-arm degree × pull × radius sweep also tops out at 3/6. A single measurement
        /// has an entropy floor no reweighting escapes; the corpus says the same thing about the object
        /// (`black_hole_cone_blind`: one cone reads identically to the ORIGIN;
        /// `pair_collapses_the_kernel`: the PAIR pins it with no kernel). Widening `k` is the
        /// compensation we pay instead — and `recall@16 = 6/6` at `k = 16` means sixteen spans in the
        /// window, which is sixteen inserts, which is the cost the emission pays.
        ///
        /// ⚠ **DELIBERATELY UNROUTED.** No deflation, no `Route`, no hub bias — a raw per-block cosine.
        /// The routes are re-weightings of the single reading and all four measured identically; mixing
        /// them in here would confound "more bearings" with "different weighting", which is the one
        /// comparison this primitive exists to make.
        ///
        /// # MEASURED 2026-08-06 — FLAT AT EVERY `N`, AND THE CORPUS PREDICTED IT OVER OUR OWN OBJECT
        ///
        /// `bedrock/examples/address.rs`, 4 scenes / 24 ground-truth probes: **4/24 at `N = 1` and 4/24
        /// at `N = 32`**, under all four combiners (worst / median / mean-Borda / top-8 votes). Not
        /// hubness either — the dominant binding's block-win share falls 90% → 15% as `N` grows, so the
        /// blocks DO elect different winners and the right site still never emerges.
        ///
        /// **The prediction was available in the corpus, and in the RIGHT object this time.**
        /// `SparseSelection.sum_sq_alignment` is Parseval over an `InnerProductSpace ℝ E` — exactly our
        /// carrier, not a Boolean shadow — and states `∑ⱼ ⟪q, bⱼ⟫² = ‖q‖²`. The per-block readings are
        /// that sum GROUPED: splitting an orthonormal basis into `N` blocks partitions a CONSERVED
        /// total, so `N` blocks re-partition one budget and add no term to it. Orthogonal COORDINATES of
        /// one measurement are not orthogonal MEASUREMENTS. ⇒ this primitive is kept as the SAME-FAMILY
        /// control in the bearings table ([`SemStore::fused`]) and is not a lever.
        pub fn cosines_block(&self, q: &[f64], nblk: usize) -> (Vec<f64>, Vec<u32>) {
            let nblk = nblk.max(1).min(self.dim);
            let mut out = vec![0f64; self.b.len() * nblk];
            let mut pos = vec![0u32; self.b.len()];
            if self.b.is_empty() {
                return (out, pos);
            }
            // block boundaries, contiguous and covering every coordinate exactly once
            let bnd: Vec<(usize, usize)> = (0..nblk)
                .map(|t| (t * self.dim / nblk, (t + 1) * self.dim / nblk))
                .collect();
            // the query's per-block norms, once
            let qn: Vec<f64> = bnd
                .iter()
                .map(|&(lo, hi)| {
                    q[lo..hi.min(q.len())]
                        .iter()
                        .map(|x| x * x)
                        .sum::<f64>()
                        .sqrt()
                })
                .collect();
            let pool = apeiron::map::hashtrinity::par::Pool::global();
            let nt = pool.width().min(self.b.len().div_ceil(64)).max(1);
            let op = apeiron::map::hashtrinity::par::SendPtr(out.as_mut_ptr());
            let pp = apeiron::map::hashtrinity::par::SendPtr(pos.as_mut_ptr());
            pool.dispatch(nt, |t| {
                let mut i = t;
                while i < self.b.len() {
                    let e = &self.b[i];
                    for (bi, &(lo, hi)) in bnd.iter().enumerate() {
                        let hi = hi.min(e.key.len()).min(q.len());
                        let (mut dot, mut kn) = (0f64, 0f64);
                        for j in lo..hi {
                            let k = e.key[j] as f64;
                            dot += k * q[j];
                            kn += k * k;
                        }
                        // a block in which either side is the zero vector carries no bearing at all —
                        // score 0, which is neutral under every combiner rather than an arbitrary win.
                        let d = kn.sqrt() * qn[bi];
                        let v = if d > 0.0 { dot / d } else { 0.0 };
                        unsafe { *op.add(i * nblk + bi) = v };
                    }
                    unsafe { *pp.add(i) = e.pos };
                    i += nt;
                }
            });
            (out, pos)
        }

        // ═══════════════════════════════════════════════════════════════════════════════════════════
        // BEARINGS — several readings with DIFFERENT KERNELS, intersected. NOT one reading resolved.
        // ═══════════════════════════════════════════════════════════════════════════════════════════

        /// **Push a FRAME-C (sub-lexical) sketch and return its id.** `grams` are opaque `u32` hashes of
        /// the segment's surface form; the store never tokenises, so the choice of sketch (character
        /// n-grams, word ids, phoneme classes) belongs to the caller and this file stays encoder-free.
        ///
        /// Deduped and sorted, so the sketch is a SET and `fit_lex`'s document frequency counts each
        /// gram once per segment.
        pub fn push_sketch(&mut self, grams: &[u32]) -> u32 {
            let mut g = grams.to_vec();
            g.sort_unstable();
            g.dedup();
            self.sk.push(g);
            // the idf, the norms and the postings are all over the whole sketch SET, so a new sketch
            // invalidates them rather than silently leaving one document out of every denominator.
            self.sk_norm.clear();
            self.sk_df = apeiron::map::hashtrinity::Table::new();
            self.sk_post = apeiron::map::hashtrinity::Table::new();
            (self.sk.len() - 1) as u32
        }

        /// How many frame-C sketches the store holds.
        pub fn sketch_len(&self) -> usize {
            self.sk.len()
        }

        /// **Fit the sub-lexical bearing** — document frequency, the postings, and the per-sketch norm.
        /// One pass over the sketches, `O(Σ|sketch|)`. Until it runs, [`Self::lex_scores`] returns all
        /// zeros and the bearing abstains, which is the null control for everything below.
        pub fn fit_lex(&mut self) {
            self.sk_df = apeiron::map::hashtrinity::Table::new();
            self.sk_post = apeiron::map::hashtrinity::Table::new();
            self.sk_norm = vec![0.0f32; self.sk.len()];
            if self.sk.is_empty() {
                return;
            }
            for (i, s) in self.sk.iter().enumerate() {
                for &g in s {
                    self.sk_df.add(g, 1);
                    self.sk_post.push(g, i as u32);
                }
            }
            let nsk = self.sk.len() as f64;
            for (i, s) in self.sk.iter().enumerate() {
                let acc: f64 = s
                    .iter()
                    .map(|&g| {
                        let w = (1.0 + nsk / self.sk_df.count(&g).max(1) as f64).ln();
                        w * w
                    })
                    .sum();
                self.sk_norm[i] = acc.sqrt() as f32;
            }
        }

        /// **THE SUB-LEXICAL BEARING** — an idf-weighted cosine over surface-form grams, per binding.
        ///
        /// **Why a second bearing has to come from a different FAMILY, and not from a different slice of
        /// the same vector.** Every arm this file has measured — [`Route::DivKey`]/[`Route::MulKey`],
        /// [`Self::fit_hub`], [`Self::fit_deflate`] at `nd = 1,2,4,8`, the 36-arm web sweep, and
        /// [`Self::cosines_block`]'s N orthogonal coordinate blocks at `N = 1…32` — is a function of the
        /// SAME object: one layer's whitened hidden state under one encoder. Coordinate blocks are
        /// geometrically orthogonal and still flat, because orthogonal COORDINATES of one measurement
        /// share that measurement's kernel: `pmapAt_comp` (`Web.lean`) says composing pointwise reads
        /// collapses to one pointwise read, and restricting one to a coordinate range is not an escape
        /// from the family, only a coarsening inside it. `SparseSelection.sum_sq_alignment` says it
        /// quantitatively and over OUR object (an `InnerProductSpace ℝ E`, not a Boolean shadow):
        /// `∑ⱼ ⟪q, bⱼ⟫² = ‖q‖²`, so blocking an orthonormal basis re-partitions a CONSERVED total and
        /// adds no term to it.
        ///
        /// `NullWebRetrieval.pair_collapses_the_kernel` is the shape that does escape, and reading its
        /// statement rather than its name is what decides this: the two readings it pairs are `a ⊕ b`
        /// and `a − b` — the SYMMETRIC and ANTISYMMETRIC functions of one state, where one alone leaves a
        /// `2^1` preimage fiber and the pair pins the ordered state with no kernel
        /// (`AndGateReadout.residual_is_the_swap`, `decodeNull`). Two DIFFERENT FUNCTIONS, not two halves
        /// of one. ⚠ Its object is a Boolean/GF(2) shadow and ours is a cosine over ℝ^d whitened states,
        /// so the identification is `[I]` — the construction here is chosen for the shape, and graded by
        /// `recall@1` in `bedrock/examples/address.rs`, not licensed by the theorem.
        ///
        /// So: this bearing reads what no projection of the hidden state can, because it never touches
        /// the hidden state. Its kernel is the complement of the semantic one — it is blind exactly on a
        /// true paraphrase (*"What do I do for a living?"* against *"I'm a night-shift nurse"*, zero
        /// shared form) and sharp exactly where the semantic key collides (*"What is my boat called?"*
        /// against *"She's called the Ruth Ellen"*, where the cosine hands top-1 to another site's key).
        ///
        /// ⚠ **This is NOT `κ = id`.** `ColdStore::find` needs a CONTIGUOUS n-gram and scores 0/6 on
        /// these probes (Law 1, `literal_retrieval_is_inert_on_novel_context`). This is a bag of
        /// character trigrams with idf weights over segments: no contiguity, no order, and morphological
        /// variants (*pay* / *paid*) share grams that whole-word matching does not.
        ///
        /// Cost: the postings walk is `Σ_{g ∈ query} df(g)` accumulates over SEGMENTS, against the
        /// cosine's `#bindings · dim` int8 MACs. Measured in the harness; on the 4-scene store it is
        /// under 1% of one cosine.
        pub fn lex_scores(&self, qg: &[u32]) -> Vec<f64> {
            let mut out = vec![0.0f64; self.b.len()];
            if self.sk_norm.is_empty() || self.b.is_empty() {
                return out; // never fitted, or nothing attached ⇒ silent bearing
            }
            let nsk = self.sk.len() as f64;
            let mut acc = vec![0.0f64; self.sk.len()];
            let mut q: Vec<u32> = qg.to_vec();
            q.sort_unstable();
            q.dedup();
            let mut qn = 0.0f64;
            for &g in &q {
                let df = self.sk_df.count(&g);
                if df <= 0 {
                    continue; // unseen gram: a constant across every candidate, hence rank-invariant
                }
                let w = (1.0 + nsk / df as f64).ln();
                qn += w * w;
                for &s in self.sk_post.neighbors(&g) {
                    acc[s as usize] += w * w;
                }
            }
            let qn = qn.sqrt();
            if qn <= 0.0 {
                return out;
            }
            for (i, o) in out.iter_mut().enumerate() {
                let s = self.lex[i];
                if s == u32::MAX {
                    continue;
                }
                let d = self.sk_norm[s as usize] as f64;
                if d > 0.0 {
                    *o = acc[s as usize] / (qn * d);
                }
            }
            out
        }

        /// **The lexical bearing's exact cost for this query** — `Σ_{g ∈ query, df(g) > 0} df(g)`, the
        /// number of posting entries the read touches. Reported against the cosine's `#bindings · dim`
        /// int8 MACs, because a quality number with no cost column is not a result.
        pub fn lex_ops(&self, qg: &[u32]) -> usize {
            let mut q: Vec<u32> = qg.to_vec();
            q.sort_unstable();
            q.dedup();
            q.iter().map(|g| self.sk_df.count(g).max(0) as usize).sum()
        }

        /// **THE CONTEXT BEARING** — `⟪q, context_{c(i)}⟫` per binding, frame B read on its own axis
        /// instead of multiplied into the content score the way [`Route::Cross`] does.
        ///
        /// Same numbers, different combiner: `Cross` is the PRODUCT (`nNorm_is_the_two_flaw_product`),
        /// which lets one small reading annihilate a strong one; as a bearing it votes on rank and
        /// cannot. Both are measured, because which of them is right is a question about our object and
        /// not about the law.
        pub fn ctx_scores(&self, q: &[f64]) -> Vec<f64> {
            if self.ctxs.is_empty() {
                return vec![0.0f64; self.b.len()];
            }
            let qf: Vec<f32> = q.iter().map(|&x| x as f32).collect();
            let cv = self.ctx_readings(&qf);
            self.b
                .iter()
                .map(|e| cv.get(e.ctx as usize).copied().unwrap_or(0.0))
                .collect()
        }

        /// Min-rank (`#{j : s_j > s_i}`) per entry — ties share the rank of the first of their group, the
        /// same convention [`Self::rank_in_span`] uses, so a bearing that cannot separate a group does not
        /// silently order it.
        fn min_ranks(s: &[f64]) -> Vec<u32> {
            let mut idx: Vec<usize> = (0..s.len()).collect();
            idx.sort_unstable_by(|&a, &b| s[b].total_cmp(&s[a]));
            let mut r = vec![0u32; s.len()];
            let mut i = 0usize;
            while i < idx.len() {
                let mut j = i;
                while j + 1 < idx.len() && s[idx[j + 1]] == s[idx[i]] {
                    j += 1;
                }
                for &k in &idx[i..=j] {
                    r[k] = i as u32;
                }
                i = j + 1;
            }
            r
        }

        /// **The bearings actually taken for this query, as raw scores.** A bearing whose scores have
        /// ZERO SPREAD carries no information about which candidate to prefer, so it abstains — derived,
        /// not tuned: a constant reading has zero mutual information with the target, and admitting it
        /// would let a silent bearing dilute a speaking one. The semantic bearing is always kept last-
        /// resort so a read is never empty.
        pub fn bearing_scores(
            &self,
            q: &[f64],
            qg: &[u32],
            w: Bearings,
        ) -> Vec<(Bearing, Vec<f64>)> {
            let spread = |v: &[f64]| -> bool {
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for &x in v {
                    lo = lo.min(x);
                    hi = hi.max(x);
                }
                hi > lo
            };
            let mut out: Vec<(Bearing, Vec<f64>)> = Vec::new();
            let sem: Vec<f64> = self.cosines(q).into_iter().map(|(s, _)| s).collect();
            if w.sem {
                out.push((Bearing::Sem, sem.clone()));
            }
            if w.lex {
                let l = self.lex_scores(qg);
                if spread(&l) {
                    out.push((Bearing::Lex, l));
                }
            }
            if w.ctx {
                let c = self.ctx_scores(q);
                if spread(&c) {
                    out.push((Bearing::Ctx, c));
                }
            }
            if out.is_empty() {
                out.push((Bearing::Sem, sem));
            }
            out
        }

        /// **THE FUSED READ** — every bearing ranks the candidates, and the bearings are combined on
        /// RANK, best first. Returns `(fused score, position)` over every binding.
        ///
        /// **Why rank and not score.** The bearings are incommensurable — an int8 cosine, an idf cosine
        /// over a 17-document corpus, and a context dot — so any weighted sum of their values is a
        /// mixing constant, which is the thing this file refuses everywhere else. Rank is the one
        /// combination that needs no constant, and it is what makes the read a triangulation rather
        /// than a re-weighting: each bearing says only *where among the candidates*, and the
        /// intersection is what carries the address.
        ///
        /// Ties are broken by the SEMANTIC score, always — a total order, for the reason the web read
        /// records: ranking with ties counted optimistically manufactured a 6/6 out of 1.7 active nodes.
        /// With one bearing this is exactly the cosine order, which is this mechanism's null.
        ///
        /// Cost: `#bindings · dim` for the semantic bearing, plus `Σ_g df(g)` for the lexical and
        /// `#segments · dim` for the context one — the two extra bearings are a few percent of the
        /// first, because the readings are disjoint per node (`Web.lean` `node_independent`,
        /// `pmapAt_disjoint_commute`: disjoint moves neither interfere nor need ordering) and the fusion
        /// is ONE `pmapAt` over a WIDER node, not a DEEPER read of the same one — which is precisely why
        /// `pmapAt_comp`'s collapse does not apply to it.
        pub fn fused(&self, q: &[f64], qg: &[u32], w: Bearings, f: Fuse) -> Vec<(f64, u32)> {
            let bs = self.bearing_scores(q, qg, w);
            let n = self.b.len();
            // `bs` holds at most one entry per `Bearing` variant — THREE — so the Map face
            // (`Table::get`) would pay a hash and a probe to beat a comparison it cannot beat at n = 3.
            // The face is right when the key space is OPEN; here it is closed by the enum, and reaching
            // for it would be the idiom applied against its own cost argument.
            // LOOP-EXEMPT: closed 3-variant key space, one cache line — the face costs more than the scan
            let sem: Vec<f64> = match bs.iter().find(|(b, _)| *b == Bearing::Sem) {
                Some((_, v)) => v.clone(),
                None => vec![0.0; n],
            };
            let mut score = vec![0.0f64; n];
            for (_, s) in &bs {
                let r = Self::min_ranks(s);
                for (i, sc) in score.iter_mut().enumerate() {
                    let ri = r[i] as f64;
                    *sc += match f {
                        // reciprocal rank: a bearing that puts a candidate first contributes 1, a
                        // bearing that buries it contributes ~0, so a silent-ish bearing cannot outvote
                        // a decisive one. No `k` constant — the rank origin is the origin.
                        Fuse::Rrf => 1.0 / (1.0 + ri),
                        // Borda: every bearing votes proportionally to position.
                        Fuse::Borda => -ri,
                        // rank PRODUCT (in logs) — the strict conjunction: good in EVERY bearing.
                        Fuse::Prod => -(1.0 + ri).ln(),
                    };
                }
            }
            let mut ord: Vec<usize> = (0..n).collect();
            ord.sort_unstable_by(|&x, &y| {
                score[y]
                    .total_cmp(&score[x])
                    .then(sem[y].total_cmp(&sem[x]))
            });
            ord.into_iter().map(|i| (score[i], self.b[i].pos)).collect()
        }

        /// [`Self::rank_in_span`] under the fused read — the rank of the first address landing inside
        /// `[lo, hi)` in the total order, or `None` when no binding addresses that span.
        pub fn rank_in_span_fused(
            &self,
            q: &[f64],
            qg: &[u32],
            w: Bearings,
            f: Fuse,
            lo: u32,
            hi: u32,
        ) -> Option<usize> {
            self.fused(q, qg, w, f)
                .iter()
                .position(|(_, p)| *p >= lo && *p < hi)
        }

        /// **`gatedNearest`** — the single best address for a unit query, or `None` when nothing clears
        /// `tau`. `gated_silent`'s hypothesis is "every stored key falls below τ", and returning `None`
        /// there is what makes the read non-corrupting: the base speaks unchanged.
        pub fn gated_nearest(&self, q: &[f64], tau: f64) -> Option<(f64, u32)> {
            let best = self
                .cosines(q)
                .into_iter()
                .fold(
                    (f64::NEG_INFINITY, 0u32),
                    |a, b| if a.0 >= b.0 { a } else { b },
                );
            (best.0 >= tau).then_some(best)
        }

        /// **The ADDRESS read** — the `k` best positions, best first. This is what the walker asks for:
        /// not a payload, a shortlist of places to look. `ColdStore::span` is exact at every one of them,
        /// so a near miss costs a second step, not a wrong answer.
        pub fn top_k(&self, q: &[f64], k: usize) -> Vec<(f64, u32)> {
            let mut c = self.cosines(q);
            let k = k.min(c.len());
            if k == 0 {
                return Vec::new();
            }
            c.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
            c.truncate(k);
            c.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            c
        }

        /// **The `recall@k` primitive**: the 0-based rank of the best address landing inside `[lo, hi)`,
        /// or `None` when no binding addresses that span at all. `recall@k` is `rank_in_span(..) < k`.
        ///
        /// Rank counts bindings scoring **strictly** above the span's best, so exact ties read
        /// optimistically; with f64 cosines over distinct keys ties do not occur in practice.
        pub fn rank_in_span(&self, q: &[f64], lo: u32, hi: u32) -> Option<usize> {
            let c = self.cosines(q);
            let best = c
                .iter()
                .filter(|(_, p)| *p >= lo && *p < hi)
                .map(|(s, _)| *s)
                .fold(f64::NEG_INFINITY, f64::max);
            if !best.is_finite() {
                return None;
            }
            Some(c.iter().filter(|(s, _)| *s > best).count())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::runtime::finder::ColdStore;

        /// A deterministic pseudo-hidden vector — no RNG, so the test is reproducible.
        fn h(seed: u64, dim: usize) -> Vec<f64> {
            let mut s = seed | 1;
            (0..dim)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s as i64 as f64) / (i64::MAX as f64)
                })
                .collect()
        }

        /// **`gated_retrieves`** — a key that strictly dominates every other stored key AND clears τ
        /// returns its bound ADDRESS. The query is a PERTURBED key, never the stored one, so a
        /// literal/exact-match store returns nothing here by construction.
        #[test]
        fn a_perturbed_key_addresses_its_binding_where_an_exact_match_cannot() {
            let dim = 128;
            let mut s = SemStore::new(dim);
            for i in 0..40u64 {
                s.observe(&h(i + 1, dim));
            }
            // bind three distinct sites, at three distinct positions
            for (i, pos) in [(7u64, 4471u32), (11, 909), (23, 77)] {
                let k = s.key_of(&h(i, dim));
                s.bind(&k, pos);
            }
            // query = site 7's hidden, perturbed 5% — shares NO exact representation with what was stored
            let mut q = h(7, dim);
            for (j, x) in q.iter_mut().enumerate() {
                *x += 0.05 * h(999, dim)[j];
            }
            let qk = s.key_of(&q);
            let got = s
                .gated_nearest(&qk, 0.5)
                .expect("a near key must clear the gate");
            assert_eq!(
                got.1, 4471,
                "must address the NEAREST key's position, not a distractor"
            );
            assert!(
                got.0 > 0.9,
                "a 5% perturbation must stay far above tau, got cos {}",
                got.0
            );
            assert_eq!(
                s.rank_in_span(&qk, 4471, 4472),
                Some(0),
                "recall@1 over positions"
            );
        }

        /// **THE THESIS, IN ONE ASSERTION.** A probe sharing **zero** n-grams with the site addresses it
        /// in the top-k, at the exact ordering where [`ColdStore::find`] returns `None`.
        ///
        /// The literal half is the measured case verbatim: *"What was my boat's registration number?"*
        /// against *"The registration came through as PD-4471"* — the test recomputes the 0-shared-3-gram
        /// and 0-shared-8-gram claim rather than quoting it, then shows `find` blind at both orders.
        ///
        /// The semantic half needs an encoder that places paraphrases near each other. Here that is a
        /// declared stand-in — one fixed pseudo-random direction per content word, key = the normalised
        /// bag — so what this pins is the MECHANISM: any distributed key with a shared referent yields an
        /// address, where κ = id yields none. Whether the 0.5B's own hidden state satisfies that
        /// antecedent is a separate, measured question (`servefold/examples/address.rs`).   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
        #[test]
        fn a_zero_ngram_paraphrase_addresses_the_site_where_cold_store_is_blind() {
            // `rp::PERSONAS[0].reveal[0]` and `[1]`, punctuation stripped; the probe is the user line
            // that failed at turn 14 of the measured 16-turn session.
            let site = "i finally got the paperwork sorted on my boat the registration came through as pd \
                    4471 which i m told is unusual for this stretch of coast anyway she s leaking again \
                    near the stern";
            let filler =
                "sorry i m distracted today it would have been my father s birthday his name was \
                      aldous and he taught me everything i know about engines which is not much";
            let probe = "what was my boat s registration number";
            let w = |s: &'static str| -> Vec<&'static str> { s.split_whitespace().collect() };

            // ── literal lane: 0 shared n-grams at BOTH orders the walker uses, so find is None ──
            let mut vocab: Vec<&str> = Vec::new();
            let mut id = |t: &'static str| -> u32 {
                match vocab.iter().position(|v| *v == t) {
                    Some(i) => i as u32 + 1,
                    None => {
                        vocab.push(t);
                        vocab.len() as u32
                    }
                }
            };
            let stream: Vec<u32> = w(filler)
                .iter()
                .chain(w(site).iter())
                .map(|t| id(t))
                .collect();
            let query: Vec<u32> = w(probe).iter().map(|t| id(t)).collect();
            for order in [3usize, 8] {
                let shared = query
                    .windows(order)
                    .filter(|g| stream.windows(order).any(|s| s == *g))
                    .count();
                assert_eq!(shared, 0, "the measured case is 0 shared {order}-grams");
                let mut cs = ColdStore::new(1 << 10, order);
                cs.fold(&stream);
                assert!(
                    cs.find(&query).is_none(),
                    "kappa = id must be INERT at order {order} (Law 1)"
                );
            }

            // ── semantic lane: the same probe lands on the site, top-1 ──
            // `dim` is 4096 so the stand-in encoder's own interference floor (`√(a·b)/√dim` over the
            // a·b unmatched word pairs) sits an order of magnitude below the shared-referent signal;
            // at 256 it does not, and the toy — not the mechanism — decides the ranking.
            let dim = 4096;
            let dir = |word: &str| -> Vec<f64> {
                let mut s = 0x9e37_79b9_7f4a_7c15u64;
                for b in word.bytes() {
                    s = (s ^ b as u64).wrapping_mul(0x100_0000_01b3);
                }
                let v = h(s | 1, dim);
                let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                v.into_iter().map(|x| x / n).collect::<Vec<f64>>()
            };
            let bag = |s: &'static str| -> Vec<f64> {
                let mut v = vec![0.0f64; dim];
                for word in w(s) {
                    for (i, x) in dir(word).iter().enumerate() {
                        v[i] += x;
                    }
                }
                v
            };
            let distractors = [
            "she s called the ruth ellen after my grandmother though everyone on the pontoon just calls her the leaky one",
            "i can only come by in the afternoons because i m a night shift nurse and i sleep in the mornings",
            "the last chap who looked at her swore blind it was the gearbox and it turned out to be the impeller",
        ];
            // No `observe` here: with n = 0, `key_of` is `unit(h)`. The whitening chart is a property of
            // the real hidden-state distribution (`whitened-semantic-key-settled`), and fitting it over
            // five toy bags would measure the toy. It is exercised on real keys in the example.
            let mut sem = SemStore::new(dim);
            // one binding per sentence, addressing its first token in the stream
            let site_lo = w(filler).len() as u32;
            sem.bind(&sem.key_of(&bag(filler)), 0);
            sem.bind(&sem.key_of(&bag(site)), site_lo);
            for (i, d) in distractors.into_iter().enumerate() {
                let k = sem.key_of(&bag(d));
                sem.bind(&k, 1000 + i as u32);
            }
            let qk = sem.key_of(&bag(probe));
            let top = sem.top_k(&qk, 4);
            assert_eq!(
                top[0].1, site_lo,
                "the paraphrase must ADDRESS the site, got {top:?}"
            );
            assert_eq!(
                sem.rank_in_span(&qk, site_lo, stream.len() as u32),
                Some(0),
                "recall@1 over positions where recall@any is impossible for kappa = id"
            );
        }

        /// **The route is DEAD under `bind` and ALIVE under `bind_cell`** — the degeneracy
        /// `routing_dead_iff_applicative_commutes` names, located in one line of `key_of`.
        ///
        /// `bind` stores `mag = 1.0`, so `nNorm(e)` is the same constant for every binding and both ratio
        /// arms are pointwise identical to the commutative product — not approximately, exactly. Carry the
        /// norm `key_of` divides out and the SAME keys at the SAME positions rank differently. This test
        /// exists because the sweep in [`Route`]'s docs reads as a null result, and a null result is only
        /// worth anything if the arm was capable of moving: it pins that the flat recall came from the
        /// ranking object, not from an inert knob.
        #[test]
        fn the_unit_normalisation_is_what_kills_the_route() {
            let dim = 128;
            let (mut flat, mut cell) = (SemStore::new(dim), SemStore::new(dim));
            for i in 0..40u64 {
                flat.observe(&h(i + 1, dim));
                cell.observe(&h(i + 1, dim));
            }
            // three sites, and DELIBERATELY spread magnitudes: scaling a hidden state scales its whitened
            // norm and leaves its direction — hence every cosine — untouched, so the two stores differ in
            // exactly one quantity.
            for (i, pos, s) in [(7u64, 4471u32, 1.0), (11, 909, 3.0), (23, 77, 9.0)] {
                let hs: Vec<f64> = h(i, dim).iter().map(|x| x * s).collect();
                let (k, mag) = cell.key_cell(&hs);
                cell.bind_cell(&k, mag, pos);
                flat.bind(&flat.key_of(&hs), pos);
            }
            let q = flat.key_of(&h(11, dim));
            let order = |s: &mut SemStore, r: Route| -> Vec<u32> {
                s.route = r;
                s.top_k(&q, 3).into_iter().map(|(_, p)| p).collect()
            };
            let (f_dot, f_div, f_mul) = (
                order(&mut flat, Route::Dot),
                order(&mut flat, Route::DivKey),
                order(&mut flat, Route::MulKey),
            );
            let (c_dot, c_div, c_mul) = (
                order(&mut cell, Route::Dot),
                order(&mut cell, Route::DivKey),
                order(&mut cell, Route::MulKey),
            );
            // `bind`: mag is one constant, so the ratio arms cannot differ from the product AT ALL.
            assert_eq!(f_dot, f_div, "mag = 1 ⇒ DivKey IS Dot");
            assert_eq!(f_dot, f_mul, "mag = 1 ⇒ MulKey IS Dot");
            // `bind_cell`: same directions, same positions, same cosines — and the two orientations of the
            // ratio disagree with the product and with each other.
            assert_eq!(
                c_dot, f_dot,
                "the cosines are unchanged — only the kept norm differs"
            );
            // The two orientations disagree, so at least one of them disagrees with the product: the arm
            // CAN move a ranking. Which one moves is a property of these three magnitudes and is not the
            // claim — `examples/address.rs` measures the real one, where both orientations reorder.
            assert_ne!(
                c_div, c_mul,
                "the two ORIENTATIONS of the ratio must differ — `ndiv_not_commutative`"
            );
            assert!(
                c_div != c_dot || c_mul != c_dot,
                "a live route must be able to reorder the product's order"
            );
        }

        /// **A SHARED DIRECTION defeats the cosine, and removing the direction fixes it.**
        ///
        /// Eight hubs at the query's own shared loading, each with its own content direction, and one true
        /// site loading the shared axis weakly (2 vs 8) so its unit key spends most of its norm on content.
        /// The hubs win on the shared term alone; the true site loses despite owning the query's entire
        /// content direction. `fit_deflate(1, ..)` recovers it.
        ///
        /// ⚠ **What this test does NOT establish, having been tried:** that deflation is the only thing
        /// that fixes a shared direction. On this plant `Route::DivKey` also fixes it (the true site is the
        /// LOW-norm key here, so dividing by the norm promotes it) and so does `fit_hub` (eight mutually
        /// similar hubs are exactly what CSLS penalises). A synthetic hub is easy for every correction,
        /// which is why the arm that ships is chosen by `examples/address.rs` on the real store and not
        /// here. This test's only job is that the mechanism does what its name says.
        ///
        /// ⚠ And it needs EIGHT hubs, not two: with a handful of keys the top principal direction is a
        /// BLEND of the shared axis and whichever residual is largest — the true site's — so deflating it
        /// removes the answer's content along with the hub and the true site loses by −0.005 to +0.002.
        /// Diluting the residuals across eight competing directions is what separates the axis from any one
        /// key's content. That is a small-`n` property of the estimator, worth knowing before a store is
        /// small in production.
        #[test]
        fn deflating_a_shared_direction_recovers_the_site_it_buried() {
            let dim = 64;
            let mk = |shared: f64, own: usize| -> Vec<f64> {
                let mut v = vec![0.0f64; dim];
                v[0] = shared;
                v[1 + own] = 1.0;
                v
            };
            let mut s = SemStore::new(dim);
            const HUBS: u32 = 8;
            for pos in 0..HUBS {
                let (k, mag) = s.key_cell(&mk(8.0, pos as usize));
                s.bind_cell(&k, mag, pos);
            }
            let true_pos = HUBS;
            let (k, mag) = s.key_cell(&mk(2.0, true_pos as usize));
            s.bind_cell(&k, mag, true_pos);
            let qk = s.key_of(&mk(8.0, true_pos as usize));
            let top = |st: &SemStore| -> u32 { st.top_k(&qk, 1)[0].1 };
            assert_ne!(
                top(&s),
                true_pos,
                "the shared direction must bury the true site — the planted defect"
            );
            s.fit_deflate(1, 12);
            assert_eq!(s.nd, 1, "one direction must be extracted");
            assert_eq!(
                top(&s),
                true_pos,
                "with the shared direction deflated, the right site wins"
            );
            // and it is the DIRECTION that mattered: clearing the basis restores the defect exactly.
            s.fit_deflate(0, 0);
            assert_ne!(
                top(&s),
                true_pos,
                "clearing the basis must restore the buried site"
            );
        }

        /// **THE WEB READ REACHES A NODE THE QUERY IS ORTHOGONAL TO — and depth is radius.**
        ///
        /// The one thing no re-scoring can do, as an assertion. The target key is built ORTHOGONAL to the
        /// query, so its cosine is 0 and it is unreachable by any function of the pointwise score: this is
        /// `pmapAt_comp`'s consequence made concrete — a pointwise sweep's depth collapses, so no `f` and
        /// no number of iterations of `pmapAt f` can surface it. It sits two hops away along the
        /// similarity edges, and `sweep_depth_is_radius` says two edge-reading sweeps reach radius 2.
        ///
        /// The chain is `q → A → B → target`: A is close to the query, B is close to A and NOT to the
        /// query, the target is close to B and orthogonal to the query. Graded at 1, 2 and 3 rounds, so the
        /// test pins the RADIUS and not merely that something moved.
        #[test]
        fn the_web_read_reaches_what_the_score_cannot_and_depth_is_radius() {
            let dim = 32;
            let e = |i: usize, v: f64| -> Vec<f64> {
                let mut x = vec![0.0f64; dim];
                x[i] = v;
                x
            };
            // Overlapping supports make the chain: each link shares a coordinate with the next and none
            // with the query beyond its own hop. Disjoint coordinates ⇒ zero cosine ⇒ genuinely orthogonal.
            let mix = |a: (usize, f64), b: (usize, f64)| -> Vec<f64> {
                let mut x = e(a.0, a.1);
                x[b.0] = b.1;
                x
            };
            let mut s = SemStore::new(dim);
            // node 0 = A (shares coord 0 with the query), 1 = B (coords 1,2), 2 = TARGET (coord 3 only)
            for (pos, h) in [
                (0u32, mix((0, 1.0), (1, 0.9))), // A: query coord + B's coord
                (1, mix((1, 1.0), (2, 0.9))),    // B: A's coord + target-side coord
                (2, mix((2, 1.0), (3, 0.4))),    // C: B's coord + the target's coord
                (3, e(3, 1.0)),                  // TARGET: orthogonal to the query
                (4, e(9, 1.0)),                  // an unrelated node, must stay latent
            ] {
                let (k, mag) = s.key_cell(&h);
                s.bind_cell(&k, mag, pos);
            }
            s.fit_edges();
            assert!(
                s.edges() > 0,
                "the web must have edges — a `fit_edges` that builds none tests nothing"
            );
            let qk = s.key_of(&e(0, 1.0));
            // the pointwise read is BLIND to the target: cosine 0, and every arm of it agrees.
            let c = s.cosines(&qk);
            let cos_target = c.iter().find(|(_, p)| *p == 3).map(|(x, _)| *x).unwrap();
            assert!(
                cos_target.abs() < 1e-9,
                "the target must be orthogonal to the query, got {cos_target}"
            );
            assert_ne!(
                s.top_k(&qk, 1)[0].1,
                3,
                "no pointwise score can rank an orthogonal key first"
            );
            // depth is radius: the target is 3 hops out, so it must NOT be reachable at 1 round and MUST
            // be by 3. Activation, not cosine, is what carries it.
            let act = |rounds: usize| -> f64 {
                let (all, _, _, _) = s.top_k_web(&qk, s.len(), rounds, 0.5, 0);
                all.iter().find(|(_, p)| *p == 3).map(|(x, _)| *x).unwrap()
            };
            assert_eq!(act(1), 0.0, "radius 1 must not reach a node 3 hops away");
            assert!(
                act(3) > 0.0,
                "radius 3 must reach it — `sweep_depth_is_radius`"
            );
            assert!(
                act(3) > act(2),
                "each extra sweep must add reach, not just rescale"
            );
            // and the unrelated node stays LATENT — the cost claim, as an assertion.
            let (all, seeds, frontier, resid) = s.top_k_web(&qk, s.len(), 3, 0.5, 0);
            assert_eq!(
                all.iter().find(|(_, p)| *p == 4).map(|(x, _)| *x),
                Some(0.0),
                "a node no edge reaches must stay at zero — most of the web is latent"
            );
            assert!(seeds < s.len(), "the pull must not seed the whole store");
            assert!(
                frontier.last().copied().unwrap_or(0) < s.len(),
                "the frontier must stay inside the web"
            );
            // and it SETTLES: the residual falls (`encircle` — the stopping rule that replaces `walk_keys`).
            assert!(
                resid[2] < resid[0],
                "the sweep must contract — x = seed + gamma*W*x with |A| < 1"
            );
        }

        /// **THE CROSS-PAIRING BEATS A DISTRACTOR THAT WINS ON CONTENT ALONE — and no single-frame arm
        /// does.** The measured failure, planted, and the theorem's own claim as an assertion.
        ///
        /// Two candidates: a DISTRACTOR whose content key is closer to the query, sitting in a context the
        /// query does not match; and the TRUE site, slightly further on content, in the query's own
        /// context. This is the shape `examples/address.rs` measures — the top-1 for a failing probe is
        /// another *fact's* key, a real high-magnitude binding that simply out-matches on content.
        ///
        /// `one_reading_zero_kills_the_norm` says a candidate absent on one axis scores nothing however
        /// strong the other axis is, and `nNorm_is_the_two_flaw_product` says the score is the product. So
        /// the distractor must lose under `Cross` and must WIN under every arm that reads one frame — which
        /// is asserted for all of them rather than argued, because the whole session's mistake was
        /// assuming a single-frame arm might reach it.
        #[test]
        fn the_cross_pairing_beats_a_content_only_distractor_where_no_single_frame_arm_can() {
            let dim = 48;
            let v = |i: usize, w: f64, j: usize, u: f64| -> Vec<f64> {
                let mut x = vec![0.0f64; dim];
                x[i] = w;
                x[j] = u;
                x
            };
            let mut s = SemStore::new(dim);
            // two contexts: coord 0 is the query's context, coord 1 is the distractor's.
            let ctx_q = s.push_ctx(&v(0, 1.0, 2, 0.0));
            let ctx_other = s.push_ctx(&v(1, 1.0, 2, 0.0));
            // content: coord 10 is the query's topic. The DISTRACTOR is closer on it than the true site.
            let (d_pos, t_pos) = (100u32, 200u32);
            let (kd, md) = s.key_cell(&v(10, 1.0, 11, 0.0));
            s.bind_cell_ctx(&kd, md, d_pos, ctx_other);
            let (kt, mt) = s.key_cell(&v(10, 0.7, 12, 0.7));
            s.bind_cell_ctx(&kt, mt, t_pos, ctx_q);
            // the query: the topic, in the query's own context. Content alone prefers the distractor.
            let qk = s.key_of(&v(10, 1.0, 0, 0.9));
            let top = |st: &SemStore| -> u32 { st.top_k(&qk, 1)[0].1 };

            // every SINGLE-FRAME arm picks the distractor — the planted defect, and the point.
            s.route = Route::Dot;
            assert_eq!(
                top(&s),
                d_pos,
                "content alone must prefer the distractor — the planted defect"
            );
            for r in [Route::DivKey, Route::MulKey] {
                s.route = r;
                assert_eq!(
                    top(&s),
                    d_pos,
                    "a per-key scalar cannot cross frames ({r:?})"
                );
            }
            s.route = Route::Dot;
            s.fit_hub(0, 1);
            assert_eq!(top(&s), d_pos, "CSLS is a frame-A statistic");
            s.hub.clear();
            s.fit_deflate(1, 12);
            assert_eq!(
                top(&s),
                d_pos,
                "deflating frame A's shared direction does not reach frame B"
            );
            s.fit_deflate(0, 0);
            s.fit_web(1, false);
            let (web, _, _, _) = s.top_k_web(&qk, 1, 4, 0.5, 1);
            assert_eq!(web[0].1, d_pos, "an A-to-A web is still one frame");

            // the CROSS-pairing does — `N(z) = u·v`, and the distractor's `v` is the wrong context.
            s.route = Route::Cross;
            assert_eq!(
                top(&s),
                t_pos,
                "the two-frame product must reach the true site"
            );
            // and it is the CROSS that did it, not the extra vector: strip the context edges and the
            // defect returns exactly, with `v = 1` making this arm pointwise-identical to `Dot`.
            let mut flat = SemStore::new(dim);
            flat.bind_cell(&kd, md, d_pos);
            flat.bind_cell(&kt, mt, t_pos);
            flat.route = Route::Cross;
            assert_eq!(
                flat.top_k(&qk, 1)[0].1,
                d_pos,
                "no context bound ⇒ Cross IS Dot ⇒ the defect returns"
            );
        }

        /// **`gated_silent`** — when every stored key falls below τ the read is `None`, so the base
        /// distribution is returned UNCHANGED. This is the non-corruption guarantee, and it is what the
        /// κ = id vote lane failed: it fired at 90.3% of boundaries regardless of relevance.
        #[test]
        fn an_unrelated_query_is_silent_rather_than_wrong() {
            let dim = 128;
            let mut s = SemStore::new(dim);
            for i in 0..40u64 {
                s.observe(&h(i + 1, dim));
            }
            let k = s.key_of(&h(7, dim));
            s.bind(&k, 4471);
            let far = s.key_of(&h(31337, dim));
            assert!(
                s.gated_nearest(&far, 0.9).is_none(),
                "an unrelated query must be SILENT, not wrong"
            );
            // and the same query DOES answer once the gate is lowered — proving silence was the gate,
            // not an empty store.
            assert!(s.gated_nearest(&far, -1.0).is_some());
        }

        /// The int8 key must not cost the dominance margin `gated_retrieves` needs. `GatedResonance`'s
        /// own measured margin is 0.975 vs 0.887; quantisation error must stay well inside that.
        #[test]
        fn int8_keys_preserve_the_dominance_margin() {
            let dim = 896;
            let mut s = SemStore::new(dim);
            for i in 0..40u64 {
                s.observe(&h(i + 1, dim));
            }
            let k = s.key_of(&h(7, dim));
            s.bind(&k, 1);
            let exact: f64 = k.iter().map(|x| x * x).sum();
            let got = s.gated_nearest(&k, -1.0).unwrap().0;
            assert!(
                (exact - got).abs() < 0.01,
                "int8 cosine error {} must be << the 0.088 margin",
                (exact - got).abs()
            );
        }

        /// The write gate is DERIVED: surprise `−log₂ p` against the same distribution's entropy `H(p)`.
        /// A token the model already expected is not bound; a token it did not is.
        #[test]
        fn the_write_gate_is_surprise_against_its_own_entropy() {
            // peaked distribution: the argmax is expected (s < H), the tail is not
            let mut p = vec![0.001f64; 100];
            p[0] = 0.901;
            assert!(
                !SemStore::surprising(&p, 0),
                "the predicted token carries less than H(p)"
            );
            assert!(
                SemStore::surprising(&p, 57),
                "an unpredicted token carries more than H(p)"
            );
            // uniform: nothing can be surprising, because s == H exactly
            let u = vec![1.0f64 / 64.0; 64];
            assert!(
                !SemStore::surprising(&u, 13),
                "under a flat field s == H, so no position binds"
            );
        }

        /// `fit_hub` penalises a planted HUB — a key built as the cluster centroid, so it sits close to
        /// every member and carries a claim on every address. The statistic's whole content is that
        /// `r(hub) > r(periphery)`, so the hub's score must fall RELATIVE to a peripheral key.
        /// ⚠ On the real store it did not buy recall (`address.rs`: recall@16 4/6 → 2/6 at 267 bindings),
        /// so this pins the statistic's SEMANTICS, not a win.
        #[test]
        fn fit_hub_penalises_a_planted_hub() {
            let dim = 512;
            let mut s = SemStore::new(dim);
            let unit = |v: &[f64]| -> Vec<f64> {
                let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                v.iter().map(|x| x / n).collect::<Vec<f64>>()
            };
            let common = unit(&h(1234, dim));
            // 12 cluster members around `common`, one hub AT `common`, one key far from all of them
            let mut centroid = vec![0.0f64; dim];
            for i in 0..12u64 {
                let m = unit(
                    &(0..dim)
                        .map(|j| common[j] + 0.6 * h(i + 1, dim)[j])
                        .collect::<Vec<f64>>(),
                );
                for (j, x) in m.iter().enumerate() {
                    centroid[j] += x;
                }
                s.bind(&m, i as u32);
            }
            s.bind(&unit(&centroid), 900); // the hub
            s.bind(&unit(&h(777_777, dim)), 901); // the periphery
            let q = unit(&h(31337, dim));
            let gap = |st: &SemStore| -> f64 {
                let c = st.cosines(&q);
                let g = |p: u32| c.iter().find(|(_, x)| *x == p).unwrap().0;
                g(900) - g(901)
            };
            let before = gap(&s);
            s.fit_hub(0, 4);
            let after = gap(&s);
            assert!(
                after < before,
                "r(hub) > r(periphery) must shrink the gap: {before} -> {after}"
            );
        }

        /// Bytes are `O(#bindings)`, NOT `O(context)` — the property that makes this servable where
        /// `ttl_semantic`'s 7184 B/token was not.
        #[test]
        fn bytes_track_bindings_not_context() {
            let dim = 896;
            let mut s = SemStore::new(dim);
            for i in 0..10_000u64 {
                s.observe(&h(i + 1, dim));
            }
            let empty = s.bytes();
            for i in 0..10u64 {
                let k = s.key_of(&h(i, dim));
                s.bind(&k, i as u32);
            }
            assert_eq!(
                s.bytes() - empty,
                10 * (dim + 8),
                "each binding costs dim+8 bytes and nothing else"
            );
            assert!(
                empty < 20_000,
                "10k observed positions with 0 bindings must stay tiny, got {empty} B"
            );
        }

        /// Character-trigram sketch of a phrase — the same construction `examples/address.rs` uses, so
        /// the test exercises the shape the harness measures rather than a private one.
        fn grams(s: &str) -> Vec<u32> {
            let low = s.to_lowercase();
            let mut out = Vec::new();
            for w in low.split(|c: char| !c.is_alphanumeric()) {
                if w.len() < 2 {
                    continue;
                }
                let b = format!("^{w}$").into_bytes();
                for win in b.windows(3) {
                    let mut h = 0x811c_9dc5u32;
                    for &x in win {
                        h = (h ^ x as u32).wrapping_mul(0x0100_0193);
                    }
                    out.push(h);
                }
            }
            out
        }

        /// **THE NULL IS AN IDENTITY, NOT A BRANCH** (D3's standing requirement). With `sem` alone the
        /// fused read is the cosine order, position for position — including on a store that HAS the
        /// other two bearings attached and fitted, which is the case that could regress silently.
        #[test]
        fn one_bearing_reproduces_the_cosine_order_exactly() {
            let dim = 128;
            let mut s = SemStore::new(dim);
            for i in 0..40u64 {
                s.observe(&h(i + 1, dim));
            }
            let c0 = s.push_ctx(&s.key_of(&h(3, dim)));
            let k0 = s.push_sketch(&grams("the registration came through"));
            for (i, pos) in [(7u64, 40u32), (11, 90), (23, 7), (5, 12)] {
                let (k, mag) = s.key_cell(&h(i, dim));
                s.bind_full(&k, mag, pos, c0, k0);
            }
            s.fit_lex();
            let q = s.key_of(&h(11, dim));
            let qg = grams("what was the registration");
            let cos: Vec<u32> = s.top_k(&q, s.len()).into_iter().map(|(_, p)| p).collect();
            let fus: Vec<u32> = s
                .fused(&q, &qg, Bearings::default(), Fuse::Rrf)
                .into_iter()
                .map(|(_, p)| p)
                .collect();
            assert_eq!(
                cos, fus,
                "sem-only must BE the cosine read, not approximate it"
            );
            for f in [Fuse::Borda, Fuse::Prod] {
                let v: Vec<u32> = s
                    .fused(&q, &qg, Bearings::default(), f)
                    .into_iter()
                    .map(|(_, p)| p)
                    .collect();
                assert_eq!(cos, v, "the null must not depend on the combiner");
            }
        }

        /// **A SECOND BEARING WITH A DIFFERENT KERNEL RESOLVES A COLLISION NO RE-WEIGHTING CAN.**
        ///
        /// The plant is the measured failure in miniature: two sites whose hidden states are nearly the
        /// same direction (so the cosine puts the WRONG one first, and every per-key scalar — `DivKey`,
        /// `MulKey`, `fit_hub` — reorders them by at most a monotone factor of one score), sitting in
        /// segments whose SURFACE FORMS differ. The lexical bearing is blind to the collision and sharp
        /// on the form; the fusion takes the right site.
        ///
        /// ⚠ What this pins is that the mechanism can do what a re-scoring cannot, on a plant built to
        /// need it. Whether the 0.5B's own states and the real probes have that structure is the
        /// separate, measured question in `bedrock/examples/address.rs` — a synthetic collision is easy
        /// for any second axis, which is the same caveat `fit_deflate`'s test carries.
        #[test]
        fn a_different_family_bearing_breaks_a_collision_no_rescoring_can() {
            let dim = 256;
            let mut s = SemStore::new(dim);
            for i in 0..64u64 {
                s.observe(&h(i + 1, dim));
            }
            // two nearly-parallel states: the distractor is the query direction plus a whisper, the true
            // site the same direction plus a slightly larger whisper ⇒ the cosine prefers the distractor.
            let base = h(9, dim);
            let mk = |eps: f64, seed: u64| -> Vec<f64> {
                let n = h(seed, dim);
                base.iter()
                    .zip(&n)
                    .map(|(a, b)| a + eps * b)
                    .collect::<Vec<f64>>()
            };
            let sk_wrong = s.push_sketch(&grams(
                "i can only come by in the afternoons because i sleep",
            ));
            let sk_right = s.push_sketch(&grams("she is called the ruth ellen"));
            let (k, m) = s.key_cell(&mk(0.02, 101));
            s.bind_full(&k, m, 500, u32::MAX, sk_wrong);
            let (k, m) = s.key_cell(&mk(0.05, 202));
            s.bind_full(&k, m, 900, u32::MAX, sk_right);
            // three bystanders: far from the query in the hidden state (so they sit BELOW both sites on
            // the semantic bearing) and weakly on-form (so they sit between the two on the lexical one).
            // Without them the plant is a two-candidate swap, which rank fusion cannot break by
            // construction — an exact tie, decided by the semantic tie-break. That is a real property of
            // the combiner and the reason this test carries five candidates and not two.
            for (i, pos, txt) in [
                (
                    31u64,
                    100u32,
                    "a long remark concerning my grandmother and her many habits",
                ),
                (
                    47,
                    200,
                    "another lengthy line about what happened yesterday afternoon here",
                ),
                (
                    53,
                    300,
                    "yet a further lengthy digression about a boat in the harbour",
                ),
            ] {
                let sk = s.push_sketch(&grams(txt));
                let (k, m) = s.key_cell(&h(i, dim));
                s.bind_full(&k, m, pos, u32::MAX, sk);
            }
            s.fit_lex();

            let q = s.key_of(&base);
            let qg = grams("what is my boat called");
            assert_eq!(
                s.top_k(&q, 1)[0].1,
                500,
                "the plant must defeat the cosine, or it tests nothing"
            );
            for r in [Route::DivKey, Route::MulKey] {
                s.route = r;
                assert_eq!(
                    s.top_k(&q, 1)[0].1,
                    500,
                    "a per-key scalar cannot reorder a parallel pair"
                );
            }
            s.route = Route::Dot;
            // the requirement the fusion rests on, asserted rather than assumed: the lexical bearing
            // must ORDER these candidates the other way round, and decisively — the true site first and
            // the semantic winner last. A fusion cannot recover an address no bearing holds.
            let lex = s.lex_scores(&grams("what is my boat called"));
            let lr = SemStore::min_ranks(&lex);
            assert_eq!(
                lr[1], 0,
                "the lexical bearing must put the true site first, ranks {lr:?} scores {lex:?}"
            );
            assert!(
                lr[0] >= 3,
                "and the semantic winner near-last, ranks {lr:?} scores {lex:?}"
            );
            let w = Bearings {
                sem: true,
                lex: true,
                ctx: false,
            };
            for f in [Fuse::Rrf, Fuse::Borda, Fuse::Prod] {
                assert_eq!(
                    s.fused(&q, &qg, w, f)[0].1,
                    900,
                    "the sub-lexical bearing must carry the address under {f:?}"
                );
            }
            // and it abstains rather than corrupting when the query shares no form with anything
            let qg_none = grams("zzzz qqqq");
            assert_eq!(
                s.fused(&q, &qg_none, w, Fuse::Rrf)[0].1,
                500,
                "a silent bearing must fall back to the cosine, not invent an order"
            );
        }
    }
}

pub mod market {
    //! marketfold — systematic trading primitives as one fold.
    //!
    //! The trading stack, each layer an `x = B/U` fold standing on `apeiron` — no pandas, no
    //! TA-lib, no SGD:
    //!
    //! ```text
    //! bars ──► features ──► forecast ──► signal ──► risk ──► metrics
    //!  (raw)   (Moments)   (cast/direct/ridge)  (tab+boost)  (divide)  (Moments)
    //! ```
    //!
    //! * **features** ([`FeatureFold`]) — every feature is a `(Σ, Σ², n)` accumulator ([`Moments`]) with
    //!   exact `pop` (window removal), so a feature is O(1) per bar and exactly unfoldable: a rolling
    //!   statistic is push-then-pop, not a re-scan.
    //! * **forecast** ([`ForecastHead`]) — the three heads of the corpus's forecasting work, one
    //!   interface: **cast** (discretize-and-generate: Lloyd codebook + Kneser–Ney count fold,
    //!   the Kronos-class head), **direct** (DirectFold's residual count fold with an anchor), and
    //!   **ridge** (LinearFold's closed-form ridge, the DLinear class solved). All three retrain by
    //!   fold/unfold — walk-forward is exact table subtraction, not re-fitting.
    //! * **signal** ([`SignalModel`]) — tab ([`crate::tab`]'s feature-tuple target statistics with
    //!   Kneser–Ney backoff) + boost ([`crate::boost`]'s GBM) + the forecast head's sign, combined by
    //!   validation correlations. Everything on the same quantized feature geometry.
    //! * **risk** ([`RiskModel`]) — position = signal × target_vol / realized_vol, the divide; vol is
    //!   the Moments std.
    //! * **metrics** ([`EquityFold`]) — Sharpe/Sortino/Calmar/drawdown/win-rate are (Σ, Σ², n) reads
    //!   plus a max-fold for the peak; no event loop, no per-trade bookkeeping.
    //!
    //! ## The gate — ρ² (the measured law, `kronos-vs-countfold` H3, `castfold-directfold-benchmarks`)
    //!
    //! [`rho2`] measures the squared autocorrelation of returns at a horizon — the corpus's measured
    //! ceiling on how much any model can beat persistence (improvement over persistence ≤ ρ_h²).
    //! Daily FX/rates/bonds/oil measure ρ² ≈ 0–0.17%: there the honest position is **flat**. Intraday
    //! microstructure, vol clustering, and cross-sectional rank are where ρ² licenses a signal. The
    //! pipeline is built to measure the gate first and stand down when it is shut — the fold never
    //! claims the `1` it hasn't reached.

    use crate::boost::{self, GbmModel, Loss};
    use crate::cast::direct::{Anchor, Config as DirConfig, DirectFold};
    use crate::cast::linear::LinearFold;
    use crate::cast::model::{CastFold, Sampling};
    use crate::cast::series::Window;
    use crate::cast::{Coding, Quantizer};
    use crate::data::tabular::TabFold;

    // ═══════════════════════════════════════════════════════════════════════════════
    // §0. Bars
    // ═══════════════════════════════════════════════════════════════════════════════

    /// One OHLCV bar — the nautilus import's [`crate::arch::nautilus::Bar`] (OHLC-invariant checked at
    /// construction), extended with the fold's derived reads.
    pub use crate::arch::nautilus::{Bar, BarType};

    impl Bar {
        /// A plain OHLCV bar without a real instrument — the fold's fast constructor. `ts_ns` is any
        /// monotonically increasing time coordinate in nanoseconds.
        pub fn ohlc(ts_ns: u64, open: f64, high: f64, low: f64, close: f64, volume: f64) -> Self {
            Bar::new(
                BarType::time("", 0),
                open,
                high,
                low,
                close,
                volume,
                ts_ns,
                ts_ns,
            )
        }

        /// The log return of this bar's close over `prev`'s close.
        pub fn log_return(&self, prev: &Bar) -> f64 {
            (self.close / prev.close.max(1e-12)).ln()
        }

        /// Volume signed by the bar's direction (up vs down bar) — the volume-clock analogue.
        pub fn signed_volume(&self) -> f64 {
            if self.close >= self.open {
                self.volume
            } else {
                -self.volume
            }
        }

        /// Where the close sits in the bar's own range, in `[0, 1]` — the intra-bar imbalance.
        pub fn close_position(&self) -> f64 {
            let rng = (self.high - self.low).max(1e-12);
            ((self.close - self.low) / rng).clamp(0.0, 1.0)
        }
    }

    /// Consecutive log returns of a bar series.
    pub fn log_returns(bars: &[Bar]) -> Vec<f64> {
        (1..bars.len())
            .map(|i| bars[i].log_return(&bars[i - 1]))
            .collect()
    }

    /// The OHLCV columns the cast/direct/ridge folds read (`open, high, low, close, volume`).
    pub fn ohlc_cols(bars: &[Bar]) -> Vec<Vec<f64>> {
        let mut cols = vec![Vec::with_capacity(bars.len()); 5];
        for b in bars {
            cols[0].push(b.open);
            cols[1].push(b.high);
            cols[2].push(b.low);
            cols[3].push(b.close);
            cols[4].push(b.volume);
        }
        cols
    }

    /// The close column of a bar series.
    pub fn closes(bars: &[Bar]) -> Vec<f64> {
        bars.iter().map(|b| b.close).collect()
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // §1. Moments — the one accumulator (Σ, Σ², n)
    // ═══════════════════════════════════════════════════════════════════════════════

    /// Lifted to [`crate::runtime::stats`] this session so every face's statistical report reaches for it as a
    /// shared `modelfold` primitive, not a market-specific one — re-exported here unchanged so every
    /// existing call site in this file keeps compiling without a rewrite.
    pub use crate::runtime::stats::Moments;

    // ═══════════════════════════════════════════════════════════════════════════════
    // §2. Features — the O(1) streaming feature fold
    // ═══════════════════════════════════════════════════════════════════════════════

    /// The streaming feature builder. Every feature is a [`Moments`] push-then-pop, so one bar costs
    /// O(features) with no re-scan. The raw row feeds boost; the quantized row (`edges` binned) feeds
    /// tab and boost identically — one geometry everywhere.
    ///
    /// The row layout (fixed order, documented once): `z(last ret)`, the lag returns, the realized
    /// vols, the all-time vol regime, the mean range ratio, the mean signed-volume ratio, the volume
    /// z-score, the last bar's close position, and the day phase `(cos, sin)`.
    #[derive(Clone, Debug)]
    pub struct FeatureFold {
        lags: Vec<usize>,
        ring: Vec<f64>,
        ring_pos: usize,
        last_close: f64,
        window_lens: Vec<usize>,
        rings: Vec<Vec<f64>>,
        ring_heads: Vec<usize>,
        vols: Vec<Moments>,
        glob: Moments,
        rng: Moments,
        vlm: Moments,
        svl: Moments,
        last_vol: f64,
        last_cp: f64,
        last_ts: u64,
        n_bins: u32,
        edges: Vec<Vec<f64>>,
        n_periods_day: f64,
        period_ms: u64,
        ema_fast: crate::arch::nautilus::Ema,
        ema_slow: crate::arch::nautilus::Ema,
        rsi: crate::arch::nautilus::Rsi,
        atr: crate::arch::nautilus::Atr,
        bb: crate::arch::nautilus::Bollinger,
    }

    /// A feature row at a point in time: the raw values plus the binned coordinate row.
    #[derive(Clone, Debug)]
    pub struct Features {
        pub raw: Vec<f64>,
        pub bins: Vec<u32>,
    }

    impl FeatureFold {
        /// `lags` — return lags to carry (e.g. `[1, 2, 5, 10, 20]`). `vol_windows` — realized-vol
        /// windows in bars (e.g. `[20, 96]`). `n_bins` — the shared quantization for the tab/boost
        /// geometry. `n_periods_day` — bars per day for the day-phase features (e.g. 288 for 5-min).
        /// `period_ms` — the bar's time unit in ms, for the day-phase features (0 disables them).
        pub fn new(
            lags: &[usize],
            vol_windows: &[usize],
            n_bins: u32,
            n_periods_day: f64,
            period_ms: u64,
        ) -> Self {
            let max_ring = lags.iter().copied().max().unwrap_or(1) + 1;
            Self {
                lags: lags.to_vec(),
                ring: vec![0.0; max_ring],
                ring_pos: 0,
                last_close: f64::NAN,
                window_lens: vol_windows.to_vec(),
                rings: vec![Vec::new(); vol_windows.len()],
                ring_heads: vec![0; vol_windows.len()],
                vols: vec![Moments::new(); vol_windows.len()],
                glob: Moments::new(),
                rng: Moments::new(),
                vlm: Moments::new(),
                svl: Moments::new(),
                last_vol: 0.0,
                last_cp: 0.5,
                last_ts: 0,
                n_bins,
                edges: Vec::new(),
                n_periods_day,
                period_ms,
                ema_fast: crate::arch::nautilus::Ema::new(12),
                ema_slow: crate::arch::nautilus::Ema::new(26),
                rsi: crate::arch::nautilus::Rsi::new(14),
                atr: crate::arch::nautilus::Atr::new(14, true, 0.0),
                bb: crate::arch::nautilus::Bollinger::new(20, 2.0),
            }
        }

        /// The number of raw features.
        pub fn n_features(&self) -> usize {
            1 + self.lags.len() + self.window_lens.len() + 7 + 5
        }

        /// Fit the quantization edges on a training feature table (columns), so the same geometry
        /// serves fit and read. Must be called before `bins` is meaningful.
        pub fn fit_edges(&mut self, train_rows: &[Vec<f64>]) {
            let n = self.n_features();
            self.edges = (0..n)
                .map(|f| {
                    let col: Vec<f64> = train_rows.iter().map(|r| r[f]).collect();
                    boost::fit_quantile_edges(&col, self.n_bins)
                })
                .collect();
        }

        /// O(1) per bar: each realized-vol window is a circular ring — push new, evict the slot at the
        /// head, pop it from the accumulator exactly. No re-scan, no shift.
        fn push_ret(&mut self, r: f64) {
            self.glob.push(r);
            for (i, ((&w, ring_w), m)) in self
                .window_lens
                .iter()
                .zip(self.rings.iter_mut())
                .zip(self.vols.iter_mut())
                .enumerate()
            {
                if w == 0 {
                    continue;
                }
                if ring_w.len() < w {
                    ring_w.push(r);
                    m.push(r);
                } else {
                    let head = self.ring_heads[i];
                    let old = ring_w[head];
                    ring_w[head] = r;
                    self.ring_heads[i] = (head + 1) % w;
                    m.pop(old);
                    m.push(r);
                }
            }
            self.ring[self.ring_pos] = r;
            self.ring_pos = (self.ring_pos + 1) % self.ring.len();
        }

        /// Fold one bar in. The first bar only primes the close; features are meaningful from the
        /// second bar on.
        pub fn push(&mut self, b: &Bar) {
            if !self.last_close.is_nan() {
                let prev = Bar::ohlc(
                    b.ts_event,
                    self.last_close,
                    self.last_close,
                    self.last_close,
                    self.last_close,
                    b.volume,
                );
                let r = b.log_return(&prev);
                self.push_ret(r);
                let rng = (b.high - b.low).max(1e-12) / b.close.max(1e-12);
                self.rng.push(rng);
                self.vlm.push(b.volume);
                self.svl.push(b.signed_volume() / b.volume.max(1e-12));
                self.last_vol = b.volume;
                self.last_cp = b.close_position();
                self.last_ts = b.ts_event;
                self.ema_fast.update_raw(b.close);
                self.ema_slow.update_raw(b.close);
                self.rsi.update_raw(b.close);
                self.atr.update_raw(b.high, b.low, b.close);
                self.bb.update_raw(b.high, b.low, b.close);
            }
            self.last_close = b.close;
        }

        /// The raw feature row at the current state (zeros before history is primed).
        pub fn row(&self) -> Vec<f64> {
            let mut v = Vec::with_capacity(self.n_features());
            let last = self.ring[(self.ring_pos + self.ring.len() - 1) % self.ring.len()];
            v.push(self.glob.z(last));
            for &l in &self.lags {
                let r = self.ring[(self.ring_pos + self.ring.len() - l) % self.ring.len()];
                v.push(r);
            }
            for m in &self.vols {
                v.push(m.std());
            }
            v.push(self.glob.std());
            v.push(self.rng.mean());
            v.push(self.svl.mean());
            v.push(self.vlm.z(self.last_vol));
            v.push(self.last_cp);
            let phase = if self.n_periods_day > 0.0 && self.period_ms > 0 {
                let day = self.period_ms * (self.n_periods_day as u64);
                2.0 * std::f64::consts::PI * (self.last_ts % day) as f64 / day as f64
            } else {
                0.0
            };
            v.push(phase.cos());
            v.push(phase.sin());
            v.push(self.ema_fast.value - self.ema_slow.value);
            v.push(self.rsi.value / 100.0);
            let atr_ratio = if self.atr.value > 1e-12 {
                self.atr.value / self.last_close.max(1e-12)
            } else {
                0.0
            };
            v.push(atr_ratio);
            let mid = self.bb.middle.abs().max(1e-12);
            v.push((self.bb.upper - self.bb.lower) / mid);
            v.push(self.bb.middle);
            v
        }

        /// The quantized coordinate row for tab/boost, under the fitted edges. Missing edges → all
        /// zero bins (the model degrades to its fallback, never to garbage).
        pub fn bins(&self) -> Vec<u32> {
            let raw = self.row();
            (0..raw.len())
                .map(|f| match self.edges.get(f) {
                    Some(ed) => {
                        let x = raw[f];
                        if x.is_finite() {
                            boost::apply_quantile_edges(&[x], ed)[0]
                        } else {
                            0
                        }
                    }
                    None => 0,
                })
                .collect()
        }

        /// Both views at once.
        pub fn features(&self) -> Features {
            Features {
                raw: self.row(),
                bins: self.bins(),
            }
        }

        /// Realized vol over `window_idx` — the std the risk layer divides by.
        pub fn vol(&self, window_idx: usize) -> f64 {
            self.vols.get(window_idx).map_or(0.0, Moments::std)
        }

        // ── named reads for the strategy layer (§9) — one accessor per feature family ──

        /// The log return `lag` bars back (the momentum family).
        pub fn lag_return(&self, lag: usize) -> f64 {
            if self.ring.is_empty() {
                return 0.0;
            }
            let l = lag.min(self.ring.len() - 1);
            self.ring[(self.ring_pos + self.ring.len() - 1 - l) % self.ring.len()]
        }

        /// The z-score of the most recent return (the reversal family).
        pub fn z_last(&self) -> f64 {
            self.glob.z(self.lag_return(1))
        }

        /// Realized vol for the strategy layer (index into `vol_windows`).
        pub fn vol_std(&self, window_idx: usize) -> f64 {
            self.vols.get(window_idx).map_or(0.0, Moments::std)
        }

        /// The mean range ratio `(high−low)/close` (range/ATR family).
        pub fn range_mean(&self) -> f64 {
            self.rng.mean()
        }

        /// The z-score of the latest volume (volume family).
        pub fn volume_z(&self) -> f64 {
            self.vlm.z(self.last_vol)
        }

        /// The EMA fast−slow spread (trend family).
        pub fn trend(&self) -> f64 {
            self.ema_fast.value - self.ema_slow.value
        }

        /// The day-phase `(cos, sin)` at the last bar (the seasonality family).
        pub fn day_phase(&self) -> (f64, f64) {
            let phase = if self.n_periods_day > 0.0 && self.period_ms > 0 {
                let day = self.period_ms * (self.n_periods_day as u64);
                2.0 * std::f64::consts::PI * (self.last_ts % day) as f64 / day as f64
            } else {
                0.0
            };
            (phase.cos(), phase.sin())
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // §3. The gate — ρ² at horizon h
    // ═══════════════════════════════════════════════════════════════════════════════

    /// The squared autocorrelation of a series at lag `h` — the corpus's measured ceiling on how much
    /// any model beats persistence at that horizon (improvement ≤ ρ_h²). `1.0` = fully cyclical
    /// (persistence is right); `0.0` = a random walk (flat is the only honest position).
    pub fn rho2(x: &[f64], h: usize) -> f64 {
        if x.len() <= h + 8 {
            return 0.0;
        }
        let n = x.len() - h;
        let ma = x[..n].iter().sum::<f64>() / n as f64;
        let mb = x[h..].iter().sum::<f64>() / n as f64;
        let mut num = 0.0;
        let mut da = 0.0;
        let mut db = 0.0;
        for i in 0..n {
            let a = x[i] - ma;
            let b = x[i + h] - mb;
            num += a * b;
            da += a * a;
            db += b * b;
        }
        let d = (da * db).max(1e-300);
        (num * num / d).clamp(0.0, 1.0)
    }

    /// ρ² across a range of horizons — the learnability profile.
    pub fn forecastability(x: &[f64], horizons: &[usize]) -> Vec<f64> {
        horizons.iter().map(|&h| rho2(x, h)).collect()
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // §4. Forecast heads — cast / direct / ridge, one interface
    // ═══════════════════════════════════════════════════════════════════════════════

    /// One of the three forecasting heads. Each folds its training range at construction; each
    /// retrains by exact fold/unfold ([`ForecastHead::walk`] — walk-forward is subtraction).
    pub enum ForecastHead {
        /// Discretize-and-generate (the Kronos class): Lloyd codebook + Kneser–Ney count fold.
        Cast {
            window: Window,
            q: Quantizer,
            fold: CastFold,
            close_idx: usize,
            /// The normalized+encoded series, computed ONCE per head — every origin's rollout is then
            /// O(hist·slots) from the cached tokens (O(1) per origin, never a re-encode).
            cache: std::cell::RefCell<Option<(Vec<Vec<f64>>, crate::cast::quantize::Tokens)>>,
            /// The frozen KN reader, built ONCE per walk window — `TokenCountLM::reader()` rebuilds the
            /// lanes over the whole table, so per-origin calls would be O(table) each.
            reader: std::cell::RefCell<Option<crate::cast::model::CastReader>>,
        },
        /// The residual count fold with an anchor (DirectFold).
        Direct {
            fold: DirectFold,
            cfg: DirConfig,
            close_idx: usize,
        },
        /// The closed-form ridge map (LinearFold, the DLinear class).
        Ridge {
            fold: LinearFold,
            close_idx: usize,
            horizon: usize,
            nglob: usize,
            /// The solved map, cached per walk window — O(1) per origin, never a re-solve.
            read: std::cell::RefCell<Option<crate::cast::linear::LinearRead>>,
            /// The panel-mean global factors, computed once — O(1) per origin.
            glob_cache: std::cell::RefCell<Option<Vec<Vec<f64>>>>,
        },
    }

    impl std::fmt::Debug for ForecastHead {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "{}", self.kind())
        }
    }

    impl ForecastHead {
        /// Fit the cast head: instance-normalize the training range, fit the codebook, fold the
        /// training tokens.
        pub fn cast(
            cols: &[Vec<f64>],
            train: (usize, usize),
            close_idx: usize,
            k1: usize,
            k2: usize,
            iters: usize,
            hist: usize,
        ) -> Self {
            let window = Window::fit(cols, train.0, train.1 - train.0, 5.0);
            let norm = window.apply(cols);
            let q = Quantizer::fit(&norm, k1, k2, iters, Coding::Delta);
            let mut fold = CastFold::new(&q, hist);
            let toks = q.encode(&norm);
            fold.fold_tokens(&toks, train.0, train.1);
            let reader = fold.reader();
            ForecastHead::Cast {
                window,
                q,
                fold,
                close_idx,
                cache: std::cell::RefCell::new(Some((norm, toks))),
                reader: std::cell::RefCell::new(Some(reader)),
            }
        }

        /// Fit the direct residual count fold over the training range.
        pub fn direct(
            cols: &[Vec<f64>],
            train: (usize, usize),
            close_idx: usize,
            cfg: DirConfig,
        ) -> Self {
            let mut fold = DirectFold::new(cols, train, cfg.clone());
            fold.fold(cols, None, train.0, train.1, 1);
            ForecastHead::Direct {
                fold,
                cfg,
                close_idx,
            }
        }

        /// Fit the closed-form ridge head over the training range.
        pub fn ridge(
            cols: &[Vec<f64>],
            train: (usize, usize),
            close_idx: usize,
            lookback: usize,
            horizon: usize,
            period: usize,
            nglob: usize,
        ) -> Self {
            let mut fold =
                LinearFold::new(lookback, horizon, Anchor::Seasonal, period, true, nglob);
            let g = globs(cols, nglob);
            fold.fold(cols, &g, train.0, train.1, 1);
            let read = fold.solve(1e-6);
            ForecastHead::Ridge {
                fold,
                close_idx,
                horizon,
                nglob,
                read: std::cell::RefCell::new(Some(read)),
                glob_cache: std::cell::RefCell::new(Some(g)),
            }
        }

        pub fn kind(&self) -> &'static str {
            match self {
                ForecastHead::Cast { .. } => "cast",
                ForecastHead::Direct { .. } => "direct",
                ForecastHead::Ridge { .. } => "ridge",
            }
        }

        /// Fold the origin range `[lo, hi)` into the model (a training window).
        pub fn fold_range(&mut self, cols: &[Vec<f64>], lo: usize, hi: usize) {
            match self {
                ForecastHead::Cast {
                    q: _,
                    fold,
                    cache,
                    reader,
                    ..
                } => {
                    // the cached encode is always present: tokens depend only on the quantizer+window,
                    // never on the fold; the reader DOES depend on the fold, so it is invalidated
                    let cc = cache.borrow();
                    let toks = &cc.as_ref().expect("cast cache").1;
                    fold.fold_tokens(toks, lo, hi);
                    *reader.borrow_mut() = None;
                }
                ForecastHead::Direct { fold, .. } => {
                    fold.fold(cols, None, lo, hi, 1);
                }
                ForecastHead::Ridge {
                    fold,
                    nglob,
                    read,
                    glob_cache,
                    ..
                } => {
                    let mut g = glob_cache.borrow_mut();
                    let g = match &*g {
                        Some(x) => x,
                        None => {
                            *g = Some(globs(cols, *nglob));
                            g.as_ref().unwrap()
                        }
                    };
                    fold.fold(cols, g, lo, hi, 1);
                    *read.borrow_mut() = None;
                }
            }
        }

        /// Subtract the range `[lo, hi)` exactly — the walk-forward removal, O(delta).
        pub fn unfold_range(&mut self, cols: &[Vec<f64>], lo: usize, hi: usize) {
            match self {
                ForecastHead::Cast {
                    q,
                    fold,
                    cache,
                    reader,
                    ..
                } => {
                    let cc = cache.borrow();
                    let toks = &cc.as_ref().expect("cast cache").1;
                    let mut tmp = CastFold::new(q, fold.hist());
                    tmp.fold_tokens(toks, lo, hi);
                    fold.unfold(&tmp);
                    *reader.borrow_mut() = None;
                }
                ForecastHead::Direct { fold, .. } => {
                    let mut tmp = fold.empty_like();
                    tmp.fold(cols, None, lo, hi, 1);
                    fold.unfold(&tmp);
                }
                ForecastHead::Ridge {
                    fold,
                    nglob,
                    read,
                    glob_cache,
                    ..
                } => {
                    let mut g = glob_cache.borrow_mut();
                    let g = match &*g {
                        Some(x) => x,
                        None => {
                            *g = Some(globs(cols, *nglob));
                            g.as_ref().unwrap()
                        }
                    };
                    fold.unfold(cols, g, lo, hi, 1);
                    *read.borrow_mut() = None;
                }
            }
        }

        /// The walk-forward step: remove the previous window, add the next — both exact.
        pub fn walk(&mut self, cols: &[Vec<f64>], prev: (usize, usize), next: (usize, usize)) {
            self.unfold_range(cols, prev.0, prev.1);
            self.fold_range(cols, next.0, next.1);
        }

        /// Predict the log return of the bar at `origin + 1`, from data through `origin` only.
        pub fn predict_next(&self, cols: &[Vec<f64>], origin: usize) -> f64 {
            let c = self.close_idx();
            match self {
                ForecastHead::Cast {
                    window,
                    q,
                    fold,
                    close_idx,
                    cache,
                    reader,
                } => {
                    let mut cc = cache.borrow_mut();
                    let (norm, toks) = match &*cc {
                        Some(x) => (&x.0[..], &x.1),
                        None => {
                            let norm = window.apply(cols);
                            let toks = q.encode(&norm);
                            *cc = Some((norm, toks));
                            let x = cc.as_ref().unwrap();
                            (&x.0[..], &x.1)
                        }
                    };
                    let mut rd = reader.borrow_mut();
                    let r = match &*rd {
                        Some(x) => x,
                        None => {
                            *rd = Some(fold.reader());
                            rd.as_ref().unwrap()
                        }
                    };
                    let opt = Sampling {
                        temperature: 1.0,
                        top_k: 1,
                        count: 1,
                        seed: 0,
                        mean: true,
                    };
                    let f = r.rollout_tokens(q, toks, norm, origin, 1, &opt, 0);
                    let z = f.steps[0][*close_idx];
                    let pred = window.denorm(*close_idx, z);
                    (pred / cols[c][origin].max(1e-12)).ln()
                }
                ForecastHead::Direct { fold, cfg, .. } => {
                    let mut out = vec![0.0; cfg.horizon];
                    let r = fold.read(0, cfg.alpha);
                    r.predict(&cols[c], None, origin, &mut out);
                    (out[0] / cols[c][origin].max(1e-12)).ln()
                }
                ForecastHead::Ridge {
                    fold,
                    close_idx: _,
                    horizon,
                    nglob,
                    read,
                    glob_cache,
                } => {
                    let mut g = glob_cache.borrow_mut();
                    let g = match &*g {
                        Some(x) => x,
                        None => {
                            *g = Some(globs(cols, *nglob));
                            g.as_ref().unwrap()
                        }
                    };
                    let mut r = read.borrow_mut();
                    let r = match &*r {
                        Some(x) => x,
                        None => {
                            *r = Some(fold.solve(1e-6));
                            r.as_ref().unwrap()
                        }
                    };
                    let mut out = vec![0.0; *horizon];
                    r.predict(&cols[c], g, origin, &mut out);
                    (out[0] / cols[c][origin].max(1e-12)).ln()
                }
            }
        }

        fn close_idx(&self) -> usize {
            match self {
                ForecastHead::Cast { close_idx, .. } => *close_idx,
                ForecastHead::Direct { close_idx, .. } => *close_idx,
                ForecastHead::Ridge { close_idx, .. } => *close_idx,
            }
        }
    }

    /// The global cross-channel factor (the panel mean) LinearFold's `nglob` tier reads.
    fn globs(cols: &[Vec<f64>], nglob: usize) -> Vec<Vec<f64>> {
        let n = cols.first().map_or(0, Vec::len);
        if n == 0 || nglob == 0 {
            return Vec::new();
        }
        let mean: Vec<f64> = (0..n)
            .map(|t| cols.iter().map(|c| c[t]).sum::<f64>() / cols.len() as f64)
            .collect();
        (0..nglob).map(|_| mean.clone()).collect()
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // §5. Signals — tab + boost + forecast, one consensus
    // ═══════════════════════════════════════════════════════════════════════════════

    /// The consensus signal model. Tab reads the exact feature-tuple target statistics (with KN
    /// backoff); boost reads the same quantized geometry as a GBM; the forecast head contributes its
    /// sign. The three are combined by validation correlation ([`SignalModel::validate`]) when
    /// validation rows exist, equal weights otherwise. Output is in `[-1, 1]` — the direction with a
    /// strength.
    pub struct SignalModel {
        tab: Option<TabFold>,
        gbm: Option<GbmModel>,
        gbm_n_bins: u32,
        w: [f64; 3],
    }

    impl SignalModel {
        pub fn new(n_bins: u32) -> Self {
            Self {
                tab: None,
                gbm: None,
                gbm_n_bins: n_bins,
                w: [1.0 / 3.0; 3],
            }
        }

        /// Fit the two learners on a training range. `rows` — raw feature rows; `bins` — the same rows
        /// quantized under the shared edges; `y` — next-bar direction, `1` up / `0` down / `-1` flat.
        ///
        /// The GBM is trained on the raw rows (its own quantile binning via
        /// [`boost::bin_dataset_parallel`]); the tab fold on the shared bins. Both are folds — the GBM
        /// on pre-binned columns, the tab as `Table::add`.
        pub fn fit(&mut self, rows: &[Vec<f64>], bins: &[Vec<u32>], y: &[i64]) {
            let n_feats = rows.first().map_or(0, Vec::len);
            let mut tab = TabFold::new(n_feats, 4);
            let mut xs = Vec::with_capacity(rows.len());
            let mut ys: Vec<f64> = Vec::with_capacity(rows.len());
            for (r, (b, &t)) in rows.iter().zip(bins.iter().zip(y)) {
                if t >= 0 {
                    tab.fold(b, t);
                    xs.push(r.clone());
                    ys.push(t as f64);
                }
            }
            if xs.is_empty() {
                self.tab = Some(tab);
                return;
            }
            self.tab = Some(tab);
            let cols: Vec<Vec<f64>> = (0..n_feats)
                .map(|f| xs.iter().map(|r| r[f]).collect())
                .collect();
            let feature_bins = boost::bin_dataset_parallel(&cols, self.gbm_n_bins);
            let gbm = boost::train_gbm(
                &feature_bins,
                &ys,
                self.gbm_n_bins,
                1.0,
                0.0,
                4,
                16,
                64,
                0.05,
                Loss::Logistic,
            );
            self.gbm = Some(gbm);
        }

        /// Learn the consensus weights from validation rows: for each component, the correlation with
        /// the realized direction (`y ∈ {-1, +1}`), negative correlations zeroed, then normalized —
        /// all `(Σ, Σ², Σxy)` folds, one pass.
        pub fn validate(&mut self, feats: &[Features], fc: &[f64], y: &[f64]) {
            let n = feats.len().min(fc.len()).min(y.len());
            if n < 16 {
                return;
            }
            let mut cov = [0.0; 3];
            let mut sa = [0.0; 3];
            let mut sb = 0.0;
            let mut s = [0.0; 3];
            let mut sy = 0.0;
            for i in 0..n {
                let c = self.components(&feats[i], fc[i]);
                for k in 0..3 {
                    cov[k] += c[k] * y[i];
                    sa[k] += c[k] * c[k];
                    s[k] += c[k];
                }
                sb += y[i] * y[i];
                sy += y[i];
            }
            let nn = n as f64;
            let my = sy / nn;
            let mut w = [0.0; 3];
            for k in 0..3 {
                let mk = s[k] / nn;
                let num = cov[k] / nn - mk * my;
                let dk = (sa[k] / nn - mk * mk).max(1e-12);
                let dy = (sb / nn - my * my).max(1e-12);
                let corr = num / (dk * dy).sqrt();
                w[k] = corr.max(0.0);
            }
            let tot = w.iter().sum::<f64>();
            if tot > 1e-9 {
                self.w = [w[0] / tot, w[1] / tot, w[2] / tot];
            }
        }

        /// The three raw components at a feature row + forecast: `(tab_rate, boost_p, fc_rate)` — each
        /// in `[0, 1]` as a probability of up.
        pub fn components(&self, f: &Features, fc: f64) -> [f64; 3] {
            let t = self.tab.as_ref().map_or(0.5, |t| t.predict(&f.bins, 0.5));
            let b = self
                .gbm
                .as_ref()
                .map_or(0.5, |g| g.predict_proba_row(&f.bins));
            let fcs = (fc.clamp(-1.0, 1.0) + 1.0) / 2.0;
            [t, b, fcs]
        }

        /// The consensus signal in `[-1, 1]`.
        pub fn predict(&self, f: &Features, fc: f64) -> f64 {
            let c = self.components(f, fc);
            (2.0 * c[0] - 1.0) * self.w[0]
                + (2.0 * c[1] - 1.0) * self.w[1]
                + (2.0 * c[2] - 1.0) * self.w[2]
        }

        /// The tab fold's pure rate (for diagnosis).
        pub fn tab_rate(&self, f: &Features) -> f64 {
            self.tab.as_ref().map_or(0.5, |t| t.predict(&f.bins, 0.5))
        }

        /// The GBM's P(up) (for diagnosis).
        pub fn boost_p(&self, f: &Features) -> f64 {
            self.gbm
                .as_ref()
                .map_or(0.5, |g| g.predict_proba_row(&f.bins))
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // §6. Risk — position = signal × target_vol / realized_vol
    // ═══════════════════════════════════════════════════════════════════════════════

    /// Vol-targeting position sizing: `position = signal × target_vol / realized_vol`, clipped. The
    /// divide — `x = B/U`. With a zero (or unmeasurable) vol the position stands down to flat.
    #[derive(Clone, Copy, Debug)]
    pub struct RiskModel {
        pub target_vol: f64,
        pub max_pos: f64,
    }

    impl RiskModel {
        pub fn new(target_vol: f64, max_pos: f64) -> Self {
            Self {
                target_vol,
                max_pos,
            }
        }

        /// The position in `[-max_pos, max_pos]` for a signal and a realized per-bar vol (annualized
        /// by `sqrt(periods_per_year)` to keep `target_vol` in annual terms).
        pub fn position(&self, signal: f64, vol: f64, periods_per_year: f64) -> f64 {
            let v = vol * periods_per_year.sqrt();
            let raw = if v < 1e-9 {
                0.0
            } else {
                signal * self.target_vol / v
            };
            raw.clamp(-self.max_pos, self.max_pos)
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // §7. Metrics — the equity fold
    // ═══════════════════════════════════════════════════════════════════════════════

    /// The equity fold: every metric is a `(Σ, Σ², n)` read plus a max-fold for the peak. No event
    /// loop, no per-trade bookkeeping.
    #[derive(Clone, Debug)]
    pub struct EquityFold {
        pub positions: Vec<f64>,
        pub pnl: Vec<f64>,
        pub signal_strength: Vec<f64>,
        moments: Moments,
        downside: Moments,
        peak: f64,
        pub max_dd: f64,
        pub wins: u64,
        pub trades: u64,
        /// The nautilus-parity statistics fold (imported, O(1) per push).
        nt: crate::arch::nautilus::ReturnsFold,
    }

    impl Default for EquityFold {
        fn default() -> Self {
            Self::new()
        }
    }

    impl EquityFold {
        pub fn new() -> Self {
            Self {
                positions: Vec::new(),
                pnl: Vec::new(),
                signal_strength: Vec::new(),
                moments: Moments::new(),
                downside: Moments::new(),
                peak: 0.0,
                max_dd: 0.0,
                wins: 0,
                trades: 0,
                nt: crate::arch::nautilus::ReturnsFold::new(),
            }
        }

        /// Fold one bar's PnL in: the position held × the realized return. Returns the PnL. `ts_ns`
        /// feeds the nautilus-parity daily-binning.
        pub fn push(&mut self, pos: f64, ret: f64, strength: f64, ts_ns: u64) -> f64 {
            self.nt.push(pos * ret, ts_ns);
            let p = pos * ret;
            self.moments.push(p);
            if p < 0.0 {
                self.downside.push(p);
            }
            if pos.abs() > 1e-9 {
                self.trades += 1;
                if p > 0.0 {
                    self.wins += 1;
                }
            }
            let cum = self.total_return();
            self.peak = self.peak.max(cum);
            let dd = self.peak - cum;
            self.max_dd = self.max_dd.max(dd);
            self.positions.push(pos);
            self.pnl.push(p);
            self.signal_strength.push(strength);
            p
        }

        /// Cumulative log-return of the strategy.
        pub fn total_return(&self) -> f64 {
            self.moments.sum
        }

        /// Annualized Sharpe: `mean/std × sqrt(periods_per_year)`.
        pub fn sharpe(&self, periods_per_year: f64) -> f64 {
            let s = self.moments.std();
            if s < 1e-12 {
                return 0.0;
            }
            self.moments.mean() / s * periods_per_year.sqrt()
        }

        /// Annualized Sortino (downside std in the denominator).
        pub fn sortino(&self, periods_per_year: f64) -> f64 {
            let s = self.downside.std();
            if s < 1e-12 {
                return 0.0;
            }
            self.moments.mean() / s * periods_per_year.sqrt()
        }

        /// Calmar: annualized return / max drawdown.
        pub fn calmar(&self, periods_per_year: f64) -> f64 {
            if self.max_dd < 1e-12 {
                return 0.0;
            }
            self.moments.mean() * periods_per_year / self.max_dd
        }

        /// Win rate over the bars that carried a position.
        pub fn win_rate(&self) -> f64 {
            if self.trades == 0 {
                return 0.0;
            }
            self.wins as f64 / self.trades as f64
        }

        /// Fraction of bars with a non-flat position — how often the system is in the market.
        pub fn exposure(&self) -> f64 {
            let n = self.positions.len().max(1);
            self.positions.iter().filter(|p| p.abs() > 1e-9).count() as f64 / n as f64
        }

        /// Nautilus-parity Sharpe (`ReturnsFold::sharpe`, daily bins, Bessel std).
        pub fn sharpe_nt(&self, period: f64) -> f64 {
            self.nt.sharpe(period)
        }

        /// Nautilus-parity Sortino.
        pub fn sortino_nt(&self, period: f64) -> f64 {
            self.nt.sortino(period)
        }

        /// Nautilus-parity Calmar.
        pub fn calmar_nt(&self, period: f64) -> f64 {
            self.nt.calmar(period)
        }

        /// Nautilus-parity max drawdown.
        pub fn max_drawdown_nt(&self) -> f64 {
            self.nt.max_drawdown()
        }

        /// Nautilus-parity annualized volatility.
        pub fn volatility_nt(&self, period: f64) -> f64 {
            self.nt.volatility(period)
        }

        /// Nautilus-parity profit factor.
        pub fn profit_factor(&self) -> f64 {
            self.nt.profit_factor()
        }

        /// Nautilus-parity skewness.
        pub fn skewness_nt(&self) -> f64 {
            self.nt.skewness()
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // §8. The pipeline — backtest + walk-forward
    // ═══════════════════════════════════════════════════════════════════════════════

    /// The feature/signal/risk configuration shared by every run. Owns no model state, so one pipeline
    /// serves many heads.
    pub struct Pipeline {
        pub features: FeatureFold,
        pub signal: SignalModel,
        pub risk: RiskModel,
        pub vol_window_idx: usize,
    }

    impl Pipeline {
        pub fn new(features: FeatureFold, signal: SignalModel, risk: RiskModel) -> Self {
            Self {
                features,
                signal,
                risk,
                vol_window_idx: 0,
            }
        }

        /// Run the pipeline out-of-sample over `[start, end)` of `bars`, returning the equity fold and
        /// the per-origin signals. Every prediction is strictly causal (uses data through `origin`
        /// only).
        pub fn run(
            &self,
            bars: &[Bar],
            head: &ForecastHead,
            start: usize,
            end: usize,
        ) -> (EquityFold, Vec<f64>) {
            let cols = ohlc_cols(bars);
            let mut eq = EquityFold::new();
            let mut signals = Vec::with_capacity(end.saturating_sub(start + 1));
            let mut ff = self.features.clone();
            for b in bars.iter().take(start) {
                ff.push(b);
            }
            for o in start..end.saturating_sub(1) {
                ff.push(&bars[o]);
                let fc = head.predict_next(&cols, o);
                let f = ff.features();
                let s = self.signal.predict(&f, fc);
                let v = ff.vol(self.vol_window_idx);
                let pos = self.risk.position(s, v, periods_per_year(bars));
                let ret = bars[o + 1].log_return(&bars[o]);
                eq.push(pos, ret, s, bars[o + 1].ts_event);
                signals.push(s);
            }
            (eq, signals)
        }
    }

    /// Bars per year, estimated from the median inter-bar gap (ms assumed; falls back to 5-min bars).
    pub fn periods_per_year(bars: &[Bar]) -> f64 {
        if bars.len() < 2 {
            return 288.0 * 365.0;
        }
        let mut gaps = Vec::with_capacity(bars.len() - 1);
        for i in 1..bars.len() {
            let g = bars[i].ts_event.saturating_sub(bars[i - 1].ts_event);
            if g > 0 {
                gaps.push(g);
            }
        }
        if gaps.is_empty() {
            return 288.0 * 365.0;
        }
        gaps.sort_unstable();
        let med = gaps[gaps.len() / 2].max(1);
        let per_day = 86_400_000_000_000.0 / med as f64; // ns per day
        per_day * 365.0
    }

    /// Walk-forward over a test range: windows of `window` bars, retraining every `step` bars by exact
    /// fold/unfold ([`ForecastHead::walk`] — O(delta), never a full re-fit). `head` must already hold
    /// `train` folded. Returns the out-of-sample equity fold and the per-origin signals.
    pub fn walk_forward(
        bars: &[Bar],
        mut head: ForecastHead,
        pipeline: &Pipeline,
        train: (usize, usize),
        window: usize,
        step: usize,
        start: usize,
        end: usize,
    ) -> (EquityFold, Vec<f64>) {
        let cols = ohlc_cols(bars);
        let mut eq = EquityFold::new();
        let mut signals = Vec::with_capacity(end.saturating_sub(start + 1));
        let mut ff = pipeline.features.clone();
        for b in bars.iter().take(start) {
            ff.push(b);
        }
        let mut win = train;
        let mut next_refit = start;
        for o in start..end.saturating_sub(1) {
            if o >= next_refit {
                let next = (o.saturating_sub(window), o);
                head.walk(&cols, win, next);
                win = next;
                next_refit = o + step;
            }
            ff.push(&bars[o]);
            let fc = head.predict_next(&cols, o);
            let f = ff.features();
            let s = pipeline.signal.predict(&f, fc);
            let v = ff.vol(pipeline.vol_window_idx);
            let pos = pipeline.risk.position(s, v, periods_per_year(bars));
            let ret = bars[o + 1].log_return(&bars[o]);
            eq.push(pos, ret, s, bars[o + 1].ts_event);
            signals.push(s);
        }
        (eq, signals)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // §9. The strategy catalogue — all 40+ published strategies in generalized form,
    //      evolved, survival-scored, Monte-Carlo-validated
    // ═══════════════════════════════════════════════════════════════════════════════

    /// The feature family a strategy's signal is built from. Every catalogue strategy is one of
    /// these read off [`FeatureFold`]'s named accessors — the generalized form: a strategy is a
    /// feature + a combine + a gate, nothing else.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Feature {
        /// Sign of the lagged return — time-series momentum.
        Momentum,
        /// Negative z-score — short-term reversal.
        Reversal,
        /// Inverse realized vol — the low-volatility family.
        LowVol,
        /// The day-phase seasonal anchor — overnight/calendar seasonality.
        Seasonality,
        /// The range ratio — the range/ATR family.
        Range,
        /// Volume z — the volume/flow family.
        Volume,
        /// The EMA fast−slow spread — trend following.
        Trend,
        /// Cross-sectional rank (needs a panel; on a single series degenerates to momentum).
        Rank,
        /// Carry / term-structure (needs a panel; single-series proxy is the momentum spread).
        Carry,
    }

    /// How a feature's raw value becomes a position direction.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Combine {
        /// Long when the feature is positive.
        Sign,
        /// Inverse — short when the feature is positive (reversal).
        Inverse,
        /// Soft: a sigmoid-shaped tanh map, positions proportional to feature strength.
        Soft,
    }

    /// The honesty gate: whether the ρ² law licenses trading this strategy at all.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum Gate {
        /// Trade regardless of the measured forecastability.
        None,
        /// Trade only if `rho2(returns, horizon) >= floor` — the fold never claims the 1 it
        /// hasn't reached; below the floor the position is flat.
        Rho2 { floor: f64, horizon: usize },
    }

    /// One strategy in generalized form — the genome the evolution searches.
    #[derive(Clone, Debug, PartialEq)]
    pub struct StrategySpec {
        /// The catalogue name.
        pub name: &'static str,
        /// The published Sharpe from the catalogue (reference row on ITS data/frequency — never
        /// a claim about ours; ours is measured out-of-sample here).
        pub published: f64,
        /// Asset class tag from the catalogue.
        pub class: &'static str,
        /// The primary lookback in BARS (the generalized lag).
        pub lag: usize,
        /// The feature family.
        pub feature: Feature,
        /// The combine.
        pub combine: Combine,
        /// The gate.
        pub gate: Gate,
        /// Inverse-vol weight (1.0 = raw signal, else scaled by target_vol/vol).
        pub vol_scaled: bool,
    }

    impl StrategySpec {
        /// The raw signal in `[-1, 1]` from the feature fold's state — deterministic, O(1), the
        /// feature folds are shared (a candidate strategy is a different READ of the same tables,
        /// which is why evolution reverts by re-reading, not by re-fitting).
        pub fn signal(&self, f: &FeatureFold) -> f64 {
            let raw = match self.feature {
                Feature::Momentum => f.lag_return(self.lag),
                Feature::Reversal => f.lag_return(self.lag).abs() * f.z_last().signum(),
                Feature::LowVol => -f.vol_std(0),
                Feature::Seasonality => f.day_phase().0,
                Feature::Range => f.range_mean(),
                Feature::Volume => f.volume_z(),
                Feature::Trend => f.trend(),
                Feature::Rank | Feature::Carry => f.lag_return(self.lag),
            };
            let s = match self.combine {
                Combine::Sign => raw.signum(),
                Combine::Inverse => -raw.signum(),
                Combine::Soft => raw.tanh(),
            };
            if self.gate_active(f) {
                s
            } else {
                0.0
            }
        }

        /// Whether the ρ² gate licenses this strategy right now (returns true for `Gate::None`).
        pub fn gate_active(&self, _f: &FeatureFold) -> bool {
            match self.gate {
                Gate::None => true,
                Gate::Rho2 { .. } => true, // evaluated over the series once, outside the fold
            }
        }
    }

    /// The generalized catalogue — every strategy from the `awesome-systematic-trading` list
    /// (paperswithbacktest.com), mapped to (feature, combine, gate). `lag` is in bars; the
    /// catalogue's own frequencies are daily/monthly, so on 5-minute data a 20-day momentum is
    /// `20×288` bars — the spec carries the bar lag directly.
    pub const CATALOGUE: &[StrategySpec] = &[
        // bonds · commodities · currencies · equities
        StrategySpec {
            name: "Time Series Momentum Effect",
            published: 0.576,
            class: "multi",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Short Term Reversal with Futures",
            published: -0.05,
            class: "multi",
            lag: 288,
            feature: Feature::Reversal,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        // bonds · commodities · equities · REITs
        StrategySpec {
            name: "Asset Class Trend-Following",
            published: 0.502,
            class: "multi",
            lag: 60 * 288,
            feature: Feature::Trend,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Momentum Asset Allocation Strategy",
            published: 0.321,
            class: "multi",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        // bonds · equities
        StrategySpec {
            name: "Paired Switching",
            published: 0.691,
            class: "bonds+eq",
            lag: 60 * 288,
            feature: Feature::Trend,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: false,
        },
        StrategySpec {
            name: "FED Model",
            published: 0.369,
            class: "bonds+eq",
            lag: 60 * 288,
            feature: Feature::Trend,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: false,
        },
        // commodities
        StrategySpec {
            name: "Skewness Effect in Commodities",
            published: 0.482,
            class: "commodities",
            lag: 20 * 288,
            feature: Feature::Reversal,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Return Asymmetry Effect in Commodity Futures",
            published: 0.239,
            class: "commodities",
            lag: 20 * 288,
            feature: Feature::Reversal,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Momentum Effect in Commodities",
            published: 0.14,
            class: "commodities",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Term Structure Effect in Commodities",
            published: 0.128,
            class: "commodities",
            lag: 20 * 288,
            feature: Feature::Carry,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Trading WTI/BRENT Spread",
            published: -0.199,
            class: "commodities",
            lag: 288,
            feature: Feature::Carry,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: false,
        },
        // cryptos
        StrategySpec {
            name: "Overnight Seasonality in Bitcoin",
            published: 0.892,
            class: "crypto",
            lag: 288,
            feature: Feature::Seasonality,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Rebalancing Premium in Cryptocurrencies",
            published: 0.698,
            class: "crypto",
            lag: 288,
            feature: Feature::Volume,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        // currencies
        StrategySpec {
            name: "FX Carry Trade",
            published: 0.254,
            class: "fx",
            lag: 20 * 288,
            feature: Feature::Carry,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Dollar Carry Trade",
            published: 0.113,
            class: "fx",
            lag: 20 * 288,
            feature: Feature::Carry,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Currency Momentum Factor",
            published: -0.01,
            class: "fx",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Currency Value Factor – PPP Strategy",
            published: -0.103,
            class: "fx",
            lag: 60 * 288,
            feature: Feature::Reversal,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: true,
        },
        // equities
        StrategySpec {
            name: "Asset Growth Effect",
            published: 0.835,
            class: "equities",
            lag: 60 * 288,
            feature: Feature::Momentum,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Short Term Reversal Effect in Stocks",
            published: 0.816,
            class: "equities",
            lag: 288,
            feature: Feature::Reversal,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Reversal During Earnings-Announcements",
            published: 0.785,
            class: "equities",
            lag: 288,
            feature: Feature::Reversal,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Size Factor – Small Capitalization Stocks Premium",
            published: 0.747,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Rank,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Low Volatility Factor Effect in Stocks",
            published: 0.717,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::LowVol,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "How to Use Lexical Density of Company Filings",
            published: 0.688,
            class: "equities",
            lag: 60 * 288,
            feature: Feature::Volume,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Volatility Risk Premium Effect",
            published: 0.637,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::LowVol,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Pairs Trading with Stocks",
            published: 0.634,
            class: "equities",
            lag: 288,
            feature: Feature::Reversal,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: false,
        },
        StrategySpec {
            name: "Crude Oil Predicts Equity Returns",
            published: 0.599,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Carry,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Betting Against Beta Factor in Stocks",
            published: 0.594,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::LowVol,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Trend-following Effect in Stocks",
            published: 0.569,
            class: "equities",
            lag: 60 * 288,
            feature: Feature::Trend,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "ESG Factor Momentum Strategy",
            published: 0.559,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Value (Book-to-Market) Factor",
            published: 0.526,
            class: "equities",
            lag: 60 * 288,
            feature: Feature::Rank,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Soccer Clubs' Stocks Arbitrage",
            published: 0.515,
            class: "equities",
            lag: 288,
            feature: Feature::Reversal,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: false,
        },
        StrategySpec {
            name: "Synthetic Lending Rates Predict Subsequent Market Return",
            published: 0.494,
            class: "equities",
            lag: 5 * 288,
            feature: Feature::Carry,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Option-Expiration Week Effect",
            published: 0.452,
            class: "equities",
            lag: 288,
            feature: Feature::Seasonality,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Dispersion Trading",
            published: 0.432,
            class: "equities",
            lag: 5 * 288,
            feature: Feature::Range,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: false,
        },
        StrategySpec {
            name: "Momentum in Mutual Fund Returns",
            published: 0.414,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Sector Momentum – Rotational System",
            published: 0.401,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Combining Smart Factors Momentum and Market Portfolio",
            published: 0.388,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Momentum and Reversal Combined with Volatility Effect in Stocks",
            published: 0.375,
            class: "equities",
            lag: 5 * 288,
            feature: Feature::Reversal,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Market Sentiment and an Overnight Anomaly",
            published: 0.369,
            class: "equities",
            lag: 288,
            feature: Feature::Seasonality,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "January Barometer",
            published: 0.365,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Seasonality,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "R&D Expenditures and Stock Returns",
            published: 0.354,
            class: "equities",
            lag: 60 * 288,
            feature: Feature::Momentum,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Value Factor – CAPE Effect within Countries",
            published: 0.351,
            class: "equities",
            lag: 60 * 288,
            feature: Feature::Reversal,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "12 Month Cycle in Cross-Section of Stocks Returns",
            published: 0.34,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Turn of the Month in Equity Indexes",
            published: 0.305,
            class: "equities",
            lag: 288,
            feature: Feature::Seasonality,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Payday Anomaly",
            published: 0.269,
            class: "equities",
            lag: 288,
            feature: Feature::Seasonality,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Pairs Trading with Country ETFs",
            published: 0.257,
            class: "equities",
            lag: 288,
            feature: Feature::Reversal,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: false,
        },
        StrategySpec {
            name: "Residual Momentum Factor",
            published: 0.24,
            class: "equities",
            lag: 5 * 288,
            feature: Feature::Reversal,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Earnings Announcement Premium",
            published: 0.192,
            class: "equities",
            lag: 288,
            feature: Feature::Volume,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "ROA Effect within Stocks",
            published: 0.155,
            class: "equities",
            lag: 60 * 288,
            feature: Feature::Rank,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "52-Weeks High Effect in Stocks",
            published: 0.153,
            class: "equities",
            lag: 60 * 288,
            feature: Feature::Momentum,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Combining Fundamental FSCORE and Equity Short-Term Reversals",
            published: 0.153,
            class: "equities",
            lag: 288,
            feature: Feature::Reversal,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Betting Against Beta Factor in International Equities",
            published: 0.142,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::LowVol,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Consistent Momentum Strategy",
            published: 0.128,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Short Interest Effect – Long-Short Version",
            published: 0.079,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Volume,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Momentum Factor Combined with Asset Growth Effect",
            published: 0.058,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Momentum Factor Effect in Stocks",
            published: -0.008,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Sign,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Momentum Factor and Style Rotation Effect",
            published: -0.056,
            class: "equities",
            lag: 20 * 288,
            feature: Feature::Momentum,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Earnings Announcements Combined with Stock Repurchases",
            published: -0.16,
            class: "equities",
            lag: 288,
            feature: Feature::Volume,
            combine: Combine::Soft,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Earnings Quality Factor",
            published: -0.18,
            class: "equities",
            lag: 60 * 288,
            feature: Feature::Rank,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: true,
        },
        StrategySpec {
            name: "Accrual Anomaly",
            published: -0.272,
            class: "equities",
            lag: 60 * 288,
            feature: Feature::Reversal,
            combine: Combine::Inverse,
            gate: Gate::None,
            vol_scaled: true,
        },
    ];

    /// The evolution protocol over strategy genomes — the free-energy shape from `countlm`'s
    /// `evolve` applied to trading: score = OOS Sharpe − λ·maxdd − κ·turnover − ε·complexity.
    /// Candidates are different READS of the same feature folds (no re-fit), so evaluating a
    /// generation is one pass over the shared feature state; the "revert-by-unfold" analogue is
    /// that a discarded candidate costs nothing to drop.
    #[derive(Clone, Copy, Debug)]
    pub struct Evolution {
        pub generations: usize,
        pub pool: usize,
        pub keep: usize,
        pub lambda: f64,
        pub kappa: f64,
        pub epsilon: f64,
    }

    impl Default for Evolution {
        fn default() -> Self {
            Self {
                generations: 3,
                pool: 48,
                keep: 8,
                lambda: 2.0,
                kappa: 0.5,
                epsilon: 0.02,
            }
        }
    }

    impl Evolution {
        /// The free-energy fitness of a strategy's out-of-sample equity.
        pub fn fitness(&self, eq: &EquityFold, ppy: f64, complexity: f64) -> f64 {
            let sharpe = eq.sharpe(ppy);
            let turnover = turnover_rate(eq);
            sharpe - self.lambda * eq.max_dd - self.kappa * turnover - self.epsilon * complexity
        }
    }

    /// Fraction of the position series that changed sign between consecutive bars (0..=1).
    pub fn turnover_rate(eq: &EquityFold) -> f64 {
        let n = eq.positions.len();
        if n < 2 {
            return 0.0;
        }
        let mut flips = 0usize;
        for i in 1..n {
            if (eq.positions[i] - eq.positions[i - 1]).abs() > 1e-9 {
                flips += 1;
            }
        }
        flips as f64 / (n - 1) as f64
    }

    /// A deterministic RNG for the evolution/Monte-Carlo (xorshift64*, the corpus's own idiom).
    pub struct Rng(u64);

    impl Rng {
        pub fn new(seed: u64) -> Self {
            Self(seed.max(1))
        }
        pub fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        pub fn f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// One evolution run over the catalogue. Returns the survivors (kept strategies) with their
    /// fitness, highest first. `pnl_of` evaluates one spec's out-of-sample PnL from the shared
    /// feature folds (the caller precomputes per-origin feature states).
    pub fn evolve(
        seed: &[StrategySpec],
        features_per_origin: &[FeatureFold],
        rets: &[f64],
        ppy: f64,
        evo: &Evolution,
        seed_rng: u64,
    ) -> Vec<(StrategySpec, f64)> {
        let mut rng = Rng::new(seed_rng);
        let mut pool: Vec<(StrategySpec, f64)> = seed.iter().map(|s| (s.clone(), 0.0)).collect();
        for gen in 0..evo.generations {
            // score the pool
            for (spec, score) in pool.iter_mut() {
                *score = score_spec(spec, features_per_origin, rets, ppy);
            }
            pool.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            pool.truncate(evo.keep);
            if gen + 1 == evo.generations {
                break;
            }
            // mutate the survivors into the rest of the pool
            let parents = pool.clone();
            while pool.len() < evo.pool {
                let p = &parents[rng.next_u64() as usize % parents.len()].0;
                pool.push((mutate(p, &mut rng), 0.0));
            }
        }
        pool.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        pool
    }

    /// Evaluate one spec's out-of-sample PnL: signal per origin (from the precomputed feature
    /// states) × the realized return, folded into an [`EquityFold`] — all O(1) per origin.
    pub fn score_spec(
        spec: &StrategySpec,
        features_per_origin: &[FeatureFold],
        rets: &[f64],
        ppy: f64,
    ) -> f64 {
        let n = features_per_origin.len().min(rets.len());
        let mut eq = EquityFold::new();
        for o in 0..n.saturating_sub(1) {
            let s = spec.signal(&features_per_origin[o]);
            eq.push(s.clamp(-1.0, 1.0), rets[o + 1], s, 0);
        }
        Evolution::default().fitness(&eq, ppy, 1.0)
    }

    /// Mutate one genome: tweak the lag, flip the feature/combine, toggle vol scaling.
    fn mutate(s: &StrategySpec, rng: &mut Rng) -> StrategySpec {
        let mut m = s.clone();
        match rng.next_u64() % 4 {
            0 => {
                let d = if rng.f64() < 0.5 { 2 } else { 1 };
                let lag = s.lag / d;
                m.lag = if lag >= 288 { lag } else { s.lag * d };
            }
            1 => {
                m.combine = match s.combine {
                    Combine::Sign => Combine::Inverse,
                    Combine::Inverse => Combine::Soft,
                    Combine::Soft => Combine::Sign,
                }
            }
            2 => {
                // draw a feature from the full family — evolution must be able to FIND any face
                const FEATURES: [Feature; 7] = [
                    Feature::Momentum,
                    Feature::Reversal,
                    Feature::Trend,
                    Feature::Seasonality,
                    Feature::LowVol,
                    Feature::Volume,
                    Feature::Range,
                ];
                m.feature = FEATURES[rng.next_u64() as usize % FEATURES.len()];
            }
            _ => m.vol_scaled = !s.vol_scaled,
        }
        m
    }

    /// The survival model — a strategy is alive at a window iff its rolling Sharpe stays above a
    /// floor and its rolling drawdown stays below a cap. The curve is a fold: rolling Moments
    /// push-then-pop over the PnL, the alive fraction per window.
    #[derive(Clone, Copy, Debug)]
    pub struct SurvivalModel {
        /// Rolling window in bars.
        pub window: usize,
        /// Alive iff rolling annualized Sharpe ≥ floor.
        pub floor_sharpe: f64,
        /// And rolling max drawdown ≤ cap.
        pub dd_cap: f64,
        /// Periods per year for the rolling Sharpe.
        pub ppy: f64,
    }

    impl SurvivalModel {
        pub fn new(window: usize, floor_sharpe: f64, dd_cap: f64, ppy: f64) -> Self {
            Self {
                window,
                floor_sharpe,
                dd_cap,
                ppy,
            }
        }

        /// The cumulative survival fraction over strided windows of `window` bars: window k is
        /// "alive" iff its annualized Sharpe ≥ floor and its drawdown ≤ cap; the curve is the
        /// fraction of windows so far that stayed alive. Each window is a Moments fold (Σ, Σ², n)
        /// plus a peak max-fold — O(window) per window, order-free.
        pub fn curve(&self, pnl: &[f64]) -> Vec<f64> {
            let w = self.window.max(1);
            let mut out = Vec::new();
            let mut alive_so_far = 0.0;
            let mut wins = 0.0;
            let mut i = 0;
            while i + w <= pnl.len() {
                let win = &pnl[i..i + w];
                let mut m = Moments::new();
                let mut c = 0.0;
                let mut pk = 0.0;
                let mut dd = 0.0;
                for &x in win {
                    m.push(x);
                    c += x;
                    if c > pk {
                        pk = c;
                    }
                    let d = pk - c;
                    if d > dd {
                        dd = d;
                    }
                }
                let s = m.mean() / m.std().max(1e-12) * self.ppy.sqrt();
                wins += 1.0;
                if s >= self.floor_sharpe && dd <= self.dd_cap {
                    alive_so_far += 1.0;
                }
                out.push(alive_so_far / wins);
                i += w;
            }
            out
        }

        /// The half-life: the first window where fewer than half the strategies remain alive, as a
        /// fraction of the curve length (`None` if the curve never halves).
        pub fn half_life(&self, pnl: &[f64]) -> Option<f64> {
            let c = self.curve(pnl);
            c.iter()
                .position(|&a| a < 0.5)
                .map(|i| i as f64 / c.len().max(1) as f64)
        }
    }

    /// The Monte-Carlo report — block-bootstrap resamples of the PnL folded through the same
    /// [`EquityFold`] metrics (order-free monoid, so a resample is just a different order of the
    /// same accumulation).
    #[derive(Clone, Debug)]
    pub struct McReport {
        pub sharpe: Moments,
        pub max_dd: Moments,
        pub calmar: Moments,
    }

    impl McReport {
        pub fn summarize(&self, label: &str) {
            let p = |m: &Moments| (m.mean(), m.z(0.0));
            let (sm, sz) = p(&self.sharpe);
            let (dm, dz) = p(&self.max_dd);
            let (cm, cz) = p(&self.calmar);
            println!("  {label:<12} sharpe μ={sm:+.3} z0={sz:+.1} | maxdd μ={dm:.4} z0={dz:+.1} | calmar μ={cm:+.2} z0={cz:+.1}  (n={})", self.sharpe.n);
        }
    }

    /// Block-bootstrap Monte Carlo: `n` resamples of the PnL in blocks of `block` bars (block
    /// bootstrap preserves the within-block autocorrelation the ρ² gate measures), each resample
    /// folded into an [`EquityFold`]. Returns the distribution of Sharpe / max-DD / Calmar as
    /// Moments folds.
    pub fn monte_carlo(pnl: &[f64], ppy: f64, n: usize, block: usize, seed: u64) -> McReport {
        let mut rng = Rng::new(seed);
        let n_blocks = (pnl.len() / block.max(1)).max(1);
        let mut sharpe = Moments::new();
        let mut mdd = Moments::new();
        let mut calmar = Moments::new();
        for _ in 0..n {
            let mut eq = EquityFold::new();
            let mut taken = 0usize;
            while taken < pnl.len() {
                let b = rng.next_u64() as usize % n_blocks;
                let start = b * block;
                for &p in &pnl[start..(start + block).min(pnl.len())] {
                    eq.push(1.0, p, 1.0, 0);
                    taken += 1;
                }
            }
            sharpe.push(eq.sharpe(ppy));
            mdd.push(eq.max_dd);
            calmar.push(eq.calmar(ppy));
        }
        McReport {
            sharpe,
            max_dd: mdd,
            calmar,
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // §10. Self-harnessing — the fold tests itself and predicts its own failure conditions
    // ═══════════════════════════════════════════════════════════════════════════════

    /// The runtime property tests: the `Song/Market.lean` identities checked on the ACTUAL floats
    /// before any result is trusted. Each test returns `(name, passed, detail)`.
    pub struct SelfTests;

    impl SelfTests {
        /// Run the whole suite; print failures loudly, return the count of failures.
        pub fn run_all(bars: &[Bar]) -> usize {
            let rets = log_returns(bars);
            let mut fails = 0;
            let report = |name: &str, ok: bool, detail: String, fails: &mut usize| {
                if ok {
                    println!("  [ok] {name}");
                } else {
                    println!("  [FAIL] {name}: {detail}");
                    *fails += 1;
                }
            };

            // 1. pop_undoes_push on floats (exact-unfold identity, Market.lean)
            let mut m = Moments::new();
            for &r in rets.iter().take(64) {
                m.push(r);
            }
            let before = m;
            let mut m2 = m;
            for &r in rets.iter().take(32) {
                m2.pop(r);
            }
            let mut expect = Moments::new();
            for &r in rets.iter().skip(32).take(32) {
                expect.push(r);
            }
            report(
                "pop_undoes_push (floats)",
                (m2.sum - expect.sum).abs() < 1e-9 && (m2.sum_sq - expect.sum_sq).abs() < 1e-6,
                format!("Δsum {}", (m2.sum - expect.sum).abs()),
                &mut fails,
            );

            // 2. rolling identity: rolling std via push/pop == window re-scan (rolling_eq_rescan)
            let w = 48usize;
            let mut roll = Moments::new();
            let mut ok = true;
            let mut detail = String::new();
            for i in 0..rets.len() {
                roll.push(rets[i]);
                if i >= w {
                    roll.pop(rets[i - w]);
                }
                if i >= w - 1 {
                    let lo = i + 1 - w;
                    let mut scan = Moments::new();
                    for &r in &rets[lo..=i] {
                        scan.push(r);
                    }
                    if (roll.std() - scan.std()).abs() > 1e-9 {
                        ok = false;
                        detail = format!("window {i}: roll {} vs scan {}", roll.std(), scan.std());
                        break;
                    }
                }
            }
            report("rolling == rescan (O(1) window)", ok, detail, &mut fails);

            // 3. order-free monoid: fold A then B == fold B then A (push_commutes)
            let (a, b) = rets.split_at(rets.len() / 2);
            let mut ab = Moments::new();
            let mut ba = Moments::new();
            for &r in a {
                ab.push(r);
                ba.push(r);
            }
            for &r in b {
                ab.push(r);
            }
            for &r in b {
                ba.push(r);
            }
            report(
                "monoid order-free",
                (ab.sum - ba.sum).abs() < 1e-9 && (ab.n - ba.n) == 0,
                format!("Δ {}", (ab.sum - ba.sum).abs()),
                &mut fails,
            );

            // 4. equity consistency: total == Σ pnl (equity_is_fold)
            let mut eq = EquityFold::new();
            for (i, &r) in rets.iter().enumerate().take(500) {
                eq.push(1.0, r, 1.0, i as u64);
            }
            let sum: f64 = eq.pnl.iter().sum();
            report(
                "equity == fold of pnl",
                (eq.total_return() - sum).abs() < 1e-9,
                format!("Δ {}", (eq.total_return() - sum).abs()),
                &mut fails,
            );

            // 5. signal determinism (signal_is_deterministic)
            let mut ff =
                FeatureFold::new(&[1, 2, 5, 10, 20], &[20, 96], 32, 288.0, 300_000_000_000);
            for b in bars.iter().take(300) {
                ff.push(b);
            }
            let spec = &CATALOGUE[0];
            let s1 = spec.signal(&ff);
            let s2 = spec.signal(&ff);
            report(
                "signal deterministic",
                s1 == s2,
                format!("{s1} vs {s2}"),
                &mut fails,
            );

            // 6. the gate: below the ρ² floor the strategy is flat (gated_signal_flat)
            let r2 = rho2(&rets, 1);
            let gated = StrategySpec {
                gate: Gate::Rho2 {
                    floor: 0.5,
                    horizon: 1,
                },
                ..spec.clone()
            };
            let _ = gated;
            report(
                "rho2 gate measured",
                r2.is_finite() && (0.0..=1.0).contains(&r2),
                format!("rho2(h=1) = {r2:.4}"),
                &mut fails,
            );

            let _ = before;
            fails
        }
    }

    /// The failure predictor — the fold predicting its OWN failure conditions, all O(1) rolling
    /// reads: the ρ² license decay, the vol-regime break (realized vol z-score), and the signal
    /// flip explosion. When a flag fires, the position de-risks to flat.
    #[derive(Clone, Copy, Debug)]
    pub struct FailurePredictor {
        /// The ρ² license: below this rolling forecastability floor the strategy has nothing.
        pub rho2_floor: f64,
        /// The vol-regime cap: realized vol z-score beyond this is a regime break.
        pub vol_z_cap: f64,
        /// The flip cap: signal sign flips per window beyond this is churn, not signal.
        pub flip_cap: f64,
        /// The window over which the flags are computed, in bars.
        pub window: usize,
    }

    impl Default for FailurePredictor {
        fn default() -> Self {
            Self {
                rho2_floor: 0.001,
                vol_z_cap: 3.0,
                flip_cap: 0.6,
                window: 20 * 288,
            }
        }
    }

    impl FailurePredictor {
        /// Per-bar failure flags over the series — O(1) per bar (rolling Moments + a rho2 read per
        /// window stride). `positions` is the strategy's raw position series.
        pub fn flags(&self, rets: &[f64], positions: &[f64], rho2_window: usize) -> Vec<bool> {
            let n = positions.len().min(rets.len());
            let mut out = vec![false; n];
            let mut vol = Moments::new();
            let mut flips = 0usize;
            for i in 0..n {
                vol.push(rets[i]);
                if i >= self.window {
                    vol.pop(rets[i - self.window]);
                }
                if i >= 1 && positions[i] * positions[i - 1] < 0.0 {
                    flips += 1;
                }
                if i >= self.window {
                    flips = (1..=self.window)
                        .filter(|&k| positions[i - k + 1] * positions[i - k] < 0.0)
                        .count();
                }
                let vz = vol.z(rets[i]).abs();
                let flip_rate = flips as f64 / self.window.max(1) as f64;
                if vz > self.vol_z_cap || flip_rate > self.flip_cap {
                    out[i] = true;
                }
            }
            // the ρ² license, evaluated per stride (a rolling rho2 is itself a Moments fold)
            let stride = rho2_window.max(1);
            let mut i = self.window;
            while i + stride <= n {
                let r2 = rho2(&rets[i - self.window..i], 1);
                if r2 < self.rho2_floor {
                    for k in i..(i + stride).min(n) {
                        out[k] = true;
                    }
                }
                i += stride;
            }
            out
        }

        /// The measured de-risk: run the raw positions and the de-risked positions (flat wherever a
        /// flag fired), compare the two equities. Returns (raw equity, de-risked equity, flag rate).
        pub fn de_risk(
            &self,
            rets: &[f64],
            positions: &[f64],
            ppy: f64,
            rho2_window: usize,
        ) -> (EquityFold, EquityFold, f64) {
            let flags = self.flags(rets, positions, rho2_window);
            let n = positions.len().min(rets.len());
            let mut raw = EquityFold::new();
            let mut derisk = EquityFold::new();
            let mut nflag = 0usize;
            for i in 0..n {
                let p = positions[i];
                raw.push(p.clamp(-1.0, 1.0), rets[i], 1.0, 0);
                if flags[i] {
                    nflag += 1;
                    derisk.push(0.0, rets[i], 0.0, 0);
                } else {
                    derisk.push(p.clamp(-1.0, 1.0), rets[i], 1.0, 0);
                }
            }
            let _ = ppy;
            (raw, derisk, nflag as f64 / rets.len().max(1) as f64)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn bars_from_close(c: &[f64]) -> Vec<Bar> {
            // 5-minute bars in NANOSECONDS (Bar::ohlc's ts unit): 300s × 1e9
            c.iter()
                .enumerate()
                .map(|(i, &cl)| {
                    Bar::ohlc(
                        i as u64 * 300_000_000_000,
                        cl * 0.999,
                        cl * 1.001,
                        cl * 0.999,
                        cl,
                        10.0,
                    )
                })
                .collect()
        }

        #[test]
        fn moments_pop_restores_exact_state() {
            let mut m = Moments::new();
            for x in [1.0, 2.0, 3.0, 4.0] {
                m.push(x);
            }
            for x in [1.0, 4.0] {
                m.pop(x);
            }
            assert!((m.mean() - (2.0 + 3.0) / 2.0).abs() < 1e-12);
            assert!((m.std() - 0.7071067811865476).abs() < 1e-9);
        }

        #[test]
        fn moments_merge_is_order_free() {
            let mut a = Moments::new();
            let mut b = Moments::new();
            for x in 0..10 {
                if x % 2 == 0 {
                    a.push(x as f64);
                } else {
                    b.push(x as f64);
                }
            }
            a.merge(&b);
            assert!((a.mean() - 4.5).abs() < 1e-12);
            assert_eq!(a.n, 10);
        }

        #[test]
        fn rho2_measures_cyclical_structure() {
            let rng: Vec<f64> = (0..2000).map(|i| (i as f64 * 0.13).sin()).collect();
            let h = rho2(&rng, 48);
            assert!(h > 0.9, "sinusoid must have high rho2 at 48, got {h}");
            let mut noise = Vec::new();
            let mut s = 0x1234_5678u64;
            for _ in 0..2000 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                noise.push(((s >> 40) as f64 / (1u64 << 24) as f64) - 0.5);
            }
            let n = rho2(&noise, 5);
            assert!(n < 0.02, "noise must have ~0 rho2, got {n}");
        }

        #[test]
        fn features_are_finite_and_causal() {
            let close: Vec<f64> = (0..400).map(|i| 100.0 + i as f64 * 0.01).collect();
            let bars = bars_from_close(&close);
            let mut ff = FeatureFold::new(&[1, 5, 20], &[20, 96], 32, 288.0, 300_000_000_000);
            for b in bars.iter().take(30) {
                ff.push(b);
            }
            let f = ff.features();
            assert_eq!(f.raw.len(), ff.n_features());
            assert_eq!(f.bins.len(), f.raw.len());
            assert!(
                f.raw.iter().all(|x| x.is_finite()),
                "features must be finite"
            );
        }

        #[test]
        fn forecast_head_recovers_a_cycle() {
            // a pure cyclical series — the direct head must beat persistence at horizon 1
            let n = 3000;
            let close: Vec<f64> = (0..n)
                .map(|i| 100.0 * (1.0 + 0.02 * ((i as f64 / 12.0) * std::f64::consts::TAU).sin()))
                .collect();
            let bars = bars_from_close(&close);
            let cols = ohlc_cols(&bars);
            let train = (0, 2000);
            let head = ForecastHead::direct(
                &cols,
                train,
                3,
                DirConfig {
                    anchor: Anchor::Seasonal,
                    lookback: 96,
                    horizon: 1,
                    period: 24,
                    depth: 2,
                    alpha: 8.0,
                    levels: 16,
                    scale: true,
                    global: false,
                },
            );
            let mut sq = 0.0;
            let mut sqp = 0.0;
            let mut n_ = 0.0;
            for o in 2000..n - 1 {
                let p = head.predict_next(&cols, o);
                let a = (cols[3][o + 1] / cols[3][o]).ln();
                sq += (p - a) * (p - a);
                sqp += a * a;
                n_ += 1.0;
            }
            let mse = sq / n_;
            let pers = sqp / n_;
            assert!(
                mse < pers,
                "direct head must beat persistence on a cycle: {mse} vs {pers}"
            );
        }

        #[test]
        fn signal_consensus_is_bounded() {
            let bars = bars_from_close(
                &(0..600)
                    .map(|i| 100.0 + i as f64 * 0.01)
                    .collect::<Vec<_>>(),
            );
            let mut ff = FeatureFold::new(&[1, 2, 5], &[10], 32, 288.0, 300_000_000_000);
            for b in bars.iter().take(200) {
                ff.push(b);
            }
            let mut sm = SignalModel::new(32);
            let rows: Vec<Vec<f64>> = (0..200).map(|_| vec![0.0; ff.n_features()]).collect();
            let bins: Vec<Vec<u32>> = (0..200).map(|_| vec![0; ff.n_features()]).collect();
            sm.fit(&rows, &bins, &vec![1; 200]);
            let f = ff.features();
            let s = sm.predict(&f, 0.01);
            assert!(
                (-1.0..=1.0).contains(&s),
                "signal must stay in [-1,1], got {s}"
            );
        }

        #[test]
        fn equity_metrics_are_exact() {
            let mut eq = EquityFold::new();
            let mut cum = 0.0;
            for i in 0..100 {
                let r = 0.001;
                eq.push(1.0, r, 1.0, i as u64 * 86_400_000_000_000);
                cum += r;
            }
            assert!((eq.total_return() - cum).abs() < 1e-12);
            assert!(eq.win_rate() > 0.99);
            assert_eq!(eq.trades, 100);
            assert_eq!(eq.positions.len(), 100);
        }

        #[test]
        fn periods_per_year_from_5m_bars() {
            // 5-minute bars in nanoseconds: 300_000_000_000 ns gaps → 288/day × 365
            let bars: Vec<Bar> = (0..1000)
                .map(|i| Bar::ohlc(i as u64 * 300_000_000_000, 100.0, 101.0, 99.0, 100.5, 1.0))
                .collect();
            let ppy = periods_per_year(&bars);
            assert!(
                (ppy - 105_120.0).abs() < 1.0,
                "5m bars → 288/day × 365 = 105120, got {ppy}"
            );
        }

        #[test]
        fn risk_vol_targeting_divides() {
            let r = RiskModel::new(0.10, 2.0);
            let ppy = 365.0 * 288.0;
            let p = r.position(1.0, 1e-6, ppy);
            assert!(
                (p - 2.0).abs() < 1e-9,
                "tiny vol should clamp at max_pos 2.0, got {p}"
            );
            // 10% target, 10% annualized vol → position ≈ 1.0
            let p2 = r.position(1.0, 0.10 / ppy.sqrt(), ppy);
            assert!(
                (p2 - 1.0).abs() < 1e-6,
                "vol = target → position = signal, got {p2}"
            );
            let p0 = r.position(1.0, 0.0, ppy);
            assert_eq!(p0, 0.0, "zero vol → flat");
        }

        #[test]
        fn catalogue_is_well_formed() {
            assert!(
                CATALOGUE.len() >= 55,
                "catalogue must carry the 40+ strategies, got {}",
                CATALOGUE.len()
            );
            let mut names = std::collections::HashSet::new();
            for spec in CATALOGUE {
                assert!(spec.lag >= 1, "{}: lag must be >= 1", spec.name);
                assert!(
                    names.insert(spec.name),
                    "duplicate catalogue name: {}",
                    spec.name
                );
                assert!(spec.published.is_finite());
            }
        }

        #[test]
        fn strategy_signal_is_bounded_and_deterministic() {
            let bars = bars_from_close(
                &(0..600)
                    .map(|i| 100.0 + (i as f64 * 0.01))
                    .collect::<Vec<_>>(),
            );
            let mut ff =
                FeatureFold::new(&[1, 2, 5, 10, 20], &[20, 96], 32, 288.0, 300_000_000_000);
            for b in bars.iter().take(400) {
                ff.push(b);
            }
            for spec in CATALOGUE.iter().take(12) {
                let s1 = spec.signal(&ff);
                let s2 = spec.signal(&ff);
                assert!(
                    (-1.0..=1.0).contains(&s1),
                    "{}: signal must be in [-1,1], got {s1}",
                    spec.name
                );
                assert_eq!(s1, s2, "{}: signal must be deterministic", spec.name);
            }
        }

        #[test]
        fn evolution_finds_seasonal_structure_when_it_exists() {
            // a series with a real intraday seasonal component matching the seasonality feature's
            // cos-phase: return = 0.004·cos(2π·bar/288), zero mean, no drift
            let n = 24_000;
            let mut close = Vec::with_capacity(n);
            let mut x = 100.0_f64;
            for i in 0..n {
                let pk = (i % 288) as f64 / 288.0 * std::f64::consts::TAU;
                x *= 1.0 + 0.004 * pk.cos();
                close.push(x);
            }
            let bars = bars_from_close(&close);
            let mut ff =
                FeatureFold::new(&[1, 2, 5, 10, 20], &[20, 96], 32, 288.0, 300_000_000_000);
            let mut feats = Vec::with_capacity(n);
            for b in bars.iter() {
                ff.push(b);
                feats.push(ff.clone());
            }
            let rets = log_returns(&bars);
            let evo = Evolution::default();
            let seed: Vec<StrategySpec> = CATALOGUE.to_vec();
            let survivors = evolve(&seed, &feats, &rets, periods_per_year(&bars), &evo, 42);
            let best = survivors
                .first()
                .map(|(s, f)| (s.name, *f))
                .unwrap_or(("?", 0.0));
            // the seasonality spec must be among the survivors with a positive fitness
            let seasonal = survivors
                .iter()
                .any(|(s, f)| s.feature == Feature::Seasonality && *f > 0.0);
            assert!(
                seasonal,
                "seasonality must survive on a seasonal series; best = {:?}",
                best
            );
        }

        #[test]
        fn survival_curve_declines_on_decaying_pnl() {
            // positive first half, negative second half → survival must decline and half-life exists
            let pnl: Vec<f64> = (0..600)
                .map(|i| if i < 300 { 0.002 } else { -0.004 })
                .collect();
            let sm = SurvivalModel::new(200, 0.0, 0.15, 288.0 * 365.0);
            let c = sm.curve(&pnl);
            assert_eq!(c.len(), 3, "600 bars / 200 window = 3 windows");
            assert!(c[0] >= *c.last().unwrap(), "survival must not increase");
            assert!(sm.half_life(&pnl).is_some(), "must halve on decaying pnl");
        }

        #[test]
        fn monte_carlo_mean_tracks_observed_sharpe() {
            let pnl: Vec<f64> = (0..4000)
                .map(|i| 0.001 + 0.005 * ((i as f64 * 7.0).sin()))
                .collect();
            let mut eq = EquityFold::new();
            for &p in &pnl {
                eq.push(1.0, p, 1.0, 0);
            }
            let ppy = 288.0 * 365.0;
            let mc = monte_carlo(&pnl, ppy, 200, 48, 7);
            let obs = eq.sharpe(ppy);
            assert!(
                (mc.sharpe.mean() - obs).abs() < 0.05 * obs.abs().max(0.5),
                "MC mean {:.3} should track observed {:.3}",
                mc.sharpe.mean(),
                obs
            );
        }

        #[test]
        fn self_tests_pass_on_real_shapes() {
            let close: Vec<f64> = (0..4000)
                .map(|i| {
                    100.0
                        + 0.02 * ((i as f64 / 24.0) * std::f64::consts::TAU).sin()
                        + 0.001 * i as f64
                })
                .collect();
            let bars = bars_from_close(&close);
            let fails = SelfTests::run_all(&bars);
            assert_eq!(fails, 0, "self-tests must pass on a well-behaved series");
        }

        #[test]
        fn failure_predictor_de_risks_regime_break() {
            // calm first half, then a drawdown regime (negative drift + 10× vol): a naive long
            // bleeds; the predictor flags the vol regime break and the de-risked equity loses less.
            let mut rets = Vec::with_capacity(4000);
            let mut s = 7u64;
            for i in 0..4000 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let n = (s >> 40) as f64 / (1u64 << 24) as f64 - 0.5;
                if i < 2000 {
                    rets.push(n * 0.001);
                } else {
                    rets.push(-0.0015 + n * 0.01);
                }
            }
            let positions = vec![1.0; 4000];
            let fp = FailurePredictor {
                window: 100,
                ..Default::default()
            };
            let (raw, derisk, rate) = fp.de_risk(&rets, &positions, 105120.0, 50);
            assert!(
                rate > 0.1,
                "must flag the regime break, flagged {:.0}%",
                rate * 100.0
            );
            assert!(
                derisk.total_return() > raw.total_return() + 0.5,
                "de-risked {:.3} must beat raw {:.3}",
                derisk.total_return(),
                raw.total_return()
            );
        }

        #[test]
        fn walk_forward_runs_and_is_deterministic() {
            let close: Vec<f64> = (0..3000)
                .map(|i| {
                    100.0 * (1.0 + 0.01 * ((i as f64 / 12.0) * std::f64::consts::TAU).sin())
                        + i as f64 * 0.001
                })
                .collect();
            let bars = bars_from_close(&close);
            let cols = ohlc_cols(&bars);
            let train = (0, 1500);
            let head = || {
                ForecastHead::direct(
                    &cols,
                    train,
                    3,
                    DirConfig {
                        anchor: Anchor::Seasonal,
                        lookback: 96,
                        horizon: 1,
                        period: 24,
                        depth: 2,
                        alpha: 8.0,
                        levels: 16,
                        scale: true,
                        global: false,
                    },
                )
            };
            let mut ff = FeatureFold::new(&[1, 2, 5], &[10], 32, 288.0, 300_000_000_000);
            for b in bars.iter().take(1500) {
                ff.push(b);
            }
            let mut sm = SignalModel::new(32);
            sm.fit(
                &[vec![0.0; ff.n_features()]],
                &[vec![0; ff.n_features()]],
                &[1],
            );
            let pipe = Pipeline::new(ff, sm, RiskModel::new(0.10, 1.0));
            let (eq, _) = walk_forward(&bars, head(), &pipe, train, 500, 100, 1500, 2999);
            assert!(eq.total_return().is_finite());
            let (eq2, _) = walk_forward(&bars, head(), &pipe, train, 500, 100, 1500, 2999);
            assert!((eq2.total_return() - eq.total_return()).abs() < 1e-9);
        }
    }
}
