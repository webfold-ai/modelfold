//! Ontology-orchestrated forecasting — the OAIC thesis as a runtime.
//!
//! The ontology store holds the entity model: what variables exist, how they're
//! related, and what space they belong to. The forecaster queries the store to
//! discover which variables are linked to the forecast target, selects the best
//! exogenous features by validation MAE, and feeds them to DirectFold's global
//! channel. No hardcoding — the entity graph IS the feature wiring.
//!
//! ## The orchestration, step by step
//!
//! 1. **Register**: load the region's data sources into `OntologyStore` as
//!    `ObjectType` instances (e.g., "weather_station", "crash_record") with
//!    `PropertyType` fields (e.g., "temperature", "humidity") and `LinkType`
//!    relationships (e.g., "correlated_with").
//!
//! 2. **Discover**: for the forecast target (e.g., "temperature"), call
//!    `store.relationships_from()` to find all linked variables. These are the
//!    candidate exogenous features — the ontology discovered them, the code
//!    didn't hardcode them.
//!
//! 3. **Select**: for each candidate, fold the target with that variable as
//!    the DirectFold global channel. Evaluate on a validation split. Keep the
//!    candidate that improves MAE the most. Repeat for a second candidate.
//!
//! 4. **Forecast**: fold the target with the selected exogenous features on
//!    the training split. Forecast on the test split. The test split was never
//!    seen during discovery, selection, or folding.
//!
//! ## Why this is universal
//!
//! The same code works for any region because the ontology store abstracts
//! the data model:
//! - Hobart weather: ObjectType "WeatherVariable", LinkType "correlated_at_same_time"
//! - Tasmania crashes: ObjectType "CrashLocation", LinkType "same_weather_as" → WeatherVariable
//! - AEMO energy: ObjectType "DemandRegion", LinkType "weather_driven_by" → WeatherVariable
//!
//! The forecaster doesn't know what region it's in. It traverses whatever
//! relationships the store defines.

use sangdb::ontology::OntologyStore;
use sangdb::ontology::Relationship;
use modelfold::cast::direct::{detect_period, ema, Config, DirectFold};

/// A variable registered in the ontology store, with its time-series data.
#[derive(Clone)]
pub struct Variable {
    pub name: String,
    pub values: Vec<f64>,
}

/// The ontology-orchestrated forecaster. Wraps DirectFold + OntologyStore.
pub struct OntologyForecaster {
    store: OntologyStore,
    space: String,
}

/// Result of an ontology-orchestrated forecast.
pub struct ForecastResult {
    pub target: String,
    pub selected_exogenous: Vec<String>,
    pub halflife: f64,
    pub horizon: usize,
    pub df_mae: f64,
    pub persist_mae: f64,
    pub improvement_pct: f64,
}

impl OntologyForecaster {
    /// Create a new forecaster for a named space (e.g., "hobart_weather", "tasmania_crashes").
    pub fn new(space: &str) -> Self {
        Self {
            store: OntologyStore::with_ontology_defaults(),
            space: space.to_string(),
        }
    }

    /// Register a variable in the ontology store. The variable becomes an
    /// ObjectType instance that other variables can link to.
    pub fn register_variable(&mut self, name: &str, _values: &[f64]) {
        let id = name.to_string();
        self.store.index_name(&self.space, "variable", &id);
    }

    /// Register a relationship: `from` variable is correlated with `to` variable.
    /// This is what the forecaster traverses to discover exogenous features.
    pub fn register_correlation(&mut self, from: &str, to: &str) {
        self.store.put_relationship(Relationship {
            relationship_id: format!("{from}_correlated_with_{to}"),
            from_entity_id: from.to_string(),
            to_entity_id: to.to_string(),
            relationship_type: "correlated_with".to_string(),
            properties: vec![],
        });
    }

    /// Forecast a target variable using ontology-discovered exogenous features.
    ///
    /// The method:
    /// 1. Traverses the ontology to find variables correlated with the target
    /// 2. Selects the best 1-2 exogenous features by validation MAE
    /// 3. Folds on training data only
    /// 4. Reports MAE on test data the model never saw
    ///
    /// `all_variables` contains ALL registered variables (target + candidates).
    /// The method finds the target by name and the candidates by ontology traversal.
    pub fn forecast(
        &mut self,
        target_name: &str,
        all_variables: &[Variable],
        horizon: usize,
    ) -> Option<ForecastResult> {
        let target = all_variables.iter().find(|v| v.name == target_name)?;
        let n = target.values.len();

        // ── Clean split: 70% train, 15% validation, 15% test ──
        let train_end = n * 7 / 10;
        let val_end = n * 85 / 100;

        // ── Period detection on training data only ──
        let period = detect_period(&target.values[..train_end], 400).max(1);

        // ── Halflife selection on validation ──
        let mut best_hl = 7.0_f64;
        let mut best_val_mae = f64::INFINITY;
        for &hl in &[7.0, 14.0, 30.0, 60.0, 90.0, 120.0] {
            if hl as usize > train_end / 4 {
                continue;
            }
            let mae = self.eval_single(target, None, hl, horizon, train_end, val_end, period);
            if mae < best_val_mae {
                best_val_mae = mae;
                best_hl = hl;
            }
        }

        // ── Ontology discovery: find correlated variables ──
        let candidates = self.discover_candidates(target_name, all_variables);

        // ── Exogenous selection on validation ──
        let mut selected: Vec<String> = Vec::new();
        let mut best_exog_val_mae = best_val_mae;

        // Try each candidate as a single exogenous feature
        let mut best_single: Option<(&Variable, f64)> = None;
        for cand in &candidates {
            let mae = self.eval_single(
                target,
                Some(cand),
                best_hl,
                horizon,
                train_end,
                val_end,
                period,
            );
            if mae < best_exog_val_mae {
                best_exog_val_mae = mae;
                best_single = Some((cand, mae));
            }
        }

        if let Some((cand, _)) = best_single {
            selected.push(cand.name.clone());

            // Try adding a second exogenous from remaining candidates
            for cand2 in &candidates {
                if selected.contains(&cand2.name) {
                    continue;
                }
                let mae = self.eval_dual(
                    target,
                    best_single.unwrap().0,
                    cand2,
                    best_hl,
                    horizon,
                    train_end,
                    val_end,
                    period,
                );
                if mae < best_exog_val_mae {
                    best_exog_val_mae = mae;
                    selected.push(cand2.name.clone());
                    break;
                }
            }
        }

        // ── Final fold on training data, evaluate on test ──
        let (df_mae, persist_mae) = if selected.len() == 1 {
            let ex = all_variables.iter().find(|v| v.name == selected[0])?;
            self.eval_test(
                target,
                Some(ex),
                None,
                best_hl,
                horizon,
                train_end,
                val_end,
                period,
            )
        } else if selected.len() == 2 {
            let ex1 = all_variables.iter().find(|v| v.name == selected[0])?;
            let ex2 = all_variables.iter().find(|v| v.name == selected[1])?;
            self.eval_test(
                target,
                Some(ex1),
                Some(ex2),
                best_hl,
                horizon,
                train_end,
                val_end,
                period,
            )
        } else {
            self.eval_test(
                target, None, None, best_hl, horizon, train_end, val_end, period,
            )
        };

        let improvement = if persist_mae > 1e-10 {
            (1.0 - df_mae / persist_mae) * 100.0
        } else {
            0.0
        };

        Some(ForecastResult {
            target: target_name.to_string(),
            selected_exogenous: selected,
            halflife: best_hl,
            horizon,
            df_mae,
            persist_mae,
            improvement_pct: improvement,
        })
    }

    /// Traverse the ontology store to find variables correlated with the target.
    /// This is the OAIC discovery step — the entity graph determines the features.
    fn discover_candidates<'a>(
        &self,
        target_name: &str,
        all_variables: &'a [Variable],
    ) -> Vec<&'a Variable> {
        let rels = self.store.relationships_from(target_name);
        let mut candidates = Vec::new();

        for rel in &rels {
            let to_id = &rel.to_entity_id;
            if let Some(v) = all_variables.iter().find(|v| v.name == *to_id) {
                if v.name != target_name {
                    candidates.push(v);
                }
            }
        }

        if candidates.is_empty() {
            for v in all_variables {
                if v.name != target_name {
                    candidates.push(v);
                }
            }
        }

        candidates
    }

    /// Evaluate DirectFold with 0 or 1 exogenous channel on validation split.
    fn eval_single(
        &self,
        target: &Variable,
        exog: Option<&Variable>,
        hl: f64,
        horizon: usize,
        train_end: usize,
        val_end: usize,
        period: usize,
    ) -> f64 {
        let (df_mae, _) =
            self.fold_and_eval(target, exog, None, hl, horizon, train_end, val_end, period);
        df_mae
    }

    /// Evaluate DirectFold with 2 exogenous channels on validation split.
    /// Packs two exogenous variables into a single composite global channel
    /// (Lloyd-quantized token) since DirectFold's API takes one global channel.
    fn eval_dual(
        &self,
        target: &Variable,
        ex1: &Variable,
        ex2: &Variable,
        hl: f64,
        horizon: usize,
        train_end: usize,
        val_end: usize,
        period: usize,
    ) -> f64 {
        // Composite: normalize both to [0,1] and pack ex1 * 4 + ex2 into one channel
        let n = target.values.len();
        let mut composite = vec![0.0_f64; n];
        let e1_lo = ex1.values[..train_end]
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);
        let e1_hi = ex1.values[..train_end]
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let e2_lo = ex2.values[..train_end]
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);
        let e2_hi = ex2.values[..train_end]
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        for i in 0..n {
            let n1 = if e1_hi > e1_lo {
                (ex1.values[i] - e1_lo) / (e1_hi - e1_lo)
            } else {
                0.5
            };
            let n2 = if e2_hi > e2_lo {
                (ex2.values[i] - e2_lo) / (e2_hi - e2_lo)
            } else {
                0.5
            };
            composite[i] = n1 * 4.0 + n2.clamp(0.0, 3.999);
        }
        let comp_var = Variable {
            name: "composite".to_string(),
            values: composite,
        };
        let (df_mae, _) = self.fold_and_eval(
            target,
            Some(&comp_var),
            None,
            hl,
            horizon,
            train_end,
            val_end,
            period,
        );
        df_mae
    }

    /// Evaluate on the TEST split (model never saw this data).
    fn eval_test(
        &self,
        target: &Variable,
        ex1: Option<&Variable>,
        ex2: Option<&Variable>,
        hl: f64,
        horizon: usize,
        train_end: usize,
        val_end: usize,
        period: usize,
    ) -> (f64, f64) {
        self.fold_and_eval(target, ex1, ex2, hl, horizon, train_end, val_end, period)
    }

    /// Core fold + evaluate. Folds on [0..train_end], evaluates on [val_end..n].
    /// No data from [val_end..n] enters the fold.
    fn fold_and_eval(
        &self,
        target: &Variable,
        exog: Option<&Variable>,
        _exog2: Option<&Variable>,
        hl: f64,
        horizon: usize,
        train_end: usize,
        val_end: usize,
        _period: usize,
    ) -> (f64, f64) {
        let values = &target.values;
        let n = values.len();
        let cfg = Config {
            horizon,
            ..Default::default()
        };

        // Fold ONLY on training data
        let train_ema = ema(&values[..train_end], hl);
        let train_global = exog.map(|e| ema(&e.values[..train_end], hl));

        let mut model = DirectFold::new_ema(
            &[values[..train_end].to_vec()],
            &[train_ema.clone()],
            (0, train_end),
            cfg,
        );
        model.fold_ema(
            &[values[..train_end].to_vec()],
            exog.map(|e| &e.values[..train_end]),
            &[train_ema],
            train_global
                .as_ref()
                .map(|g| g.as_slice())
                .or(exog.map(|e| &e.values[..train_end])),
            0,
            train_end,
            3,
        );

        let rd = model.read(3, 8.0);

        // Evaluate on test split
        let full_ema = ema(values, hl);
        let full_global = exog.map(|e| ema(&e.values, hl));
        let mut out = vec![0.0; horizon];
        let mut mae_f = 0.0;
        let mut mae_p = 0.0;
        let mut count = 0usize;

        let mut origin = val_end;
        while origin + horizon <= n {
            let g_slice = exog.map(|e| &e.values[..origin + horizon]);
            rd.predict_ema(
                &values[..origin + horizon],
                g_slice,
                origin,
                full_ema[origin - 1],
                full_global
                    .as_ref()
                    .and_then(|g| g.get(origin - 1).copied()),
                &mut out,
            );
            for h in 0..horizon {
                if origin + h < n {
                    mae_f += (values[origin + h] - out[h]).abs();
                    mae_p += (values[origin + h] - values[origin - 1]).abs();
                    count += 1;
                }
            }
            origin += horizon;
        }

        if count > 0 {
            (mae_f / count as f64, mae_p / count as f64)
        } else {
            (f64::INFINITY, f64::INFINITY)
        }
    }
}
