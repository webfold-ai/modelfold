//! plant::surface — the ENTIRE surface of the manufacturing foundation model.
//!
//! ProcessFM (Ren et al., *Engineering* 52, 2025) defines six core capabilities of a process
//! industry foundation model. The fold's isomorphism (song/Song/Isomorphism.lean) proves all six
//! are faces of ONE tally — the same `Table` accumulated by `train` and read through different
//! operations. This module composes them:
//!
//! | ProcessFM capability | fold face | read operation | evidence |
//! |---|---|---|---|
//! | mechanism cognition | [`crate::train::cca::Cca`] | canonical correlations sensor↔failure | which sensors drive which failure modes |
//! | knowledge Q&A | [`crate::data::corpus::Mixture`] | KN backoff over technical text | "what action for condition X?" |
//! | simulation & generation | [`super::sensor::synthesize`] | sample-then-decode | synthetic sensor series (TSTR) |
//! | process control | [`crate::cast::model::CastReader::anomaly_scores`] | per-window NLL | flag_anomaly → schedule_maintenance |
//! | optimization & decision-making | [`crate::train::evolve::Evolver`] | free energy F = bits(M)+bits(D\|M) | best (k1,k2,hist) for a plant |
//! | scientific discovery | CCA + evolve | discovered feature combos | new relationships tested by the evolver |
//!
//! All six read the same tally differently. The [`PlantSurface`] struct holds the shared state;
//! each capability is a method on it.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::cast::model::CastFold;
use crate::cast::quantize::Quantizer;
use crate::cast::series::Window;
use crate::data::corpus::Mixture;
use crate::plant::sensor;
use crate::train::cca::Cca;

/// The full surface: one composition holding every capability's state.
pub struct PlantSurface {
    /// Mechanism cognition + scientific discovery: sensor↔failure canonical correlations.
    pub cca: Cca,
    /// Knowledge Q&A: technical-document count model (one tally, KN read).
    pub docs: Mixture,
    /// Process control + simulation: the sensor model (tokenizer + count fold).
    pub q: Quantizer,
    pub model: CastFold,
    pub window: Window,
    /// History length shared by the sensor model.
    pub hist: usize,
}

impl PlantSurface {
    /// Build the surface from a sensor corpus: fit tokenizer, fold the model,
    /// and prepare the CCA for mechanism cognition.
    #[must_use]
    pub fn new(
        q: Quantizer,
        window: Window,
        hist: usize,
        model: CastFold,
        docs_order: usize,
    ) -> PlantSurface {
        let n_sensors = q.dims();
        PlantSurface {
            cca: Cca::new(n_sensors, 5), // 5 failure modes: TWF HDF PWF OSF RNF
            docs: Mixture::new(docs_order),
            q,
            model,
            window,
            hist,
        }
    }

    // ──────────────────────────────────────────────────────────────
    // 1. MECHANISM COGNITION — which sensors drive which failure modes
    // ──────────────────────────────────────────────────────────────

    /// Fold one row's sensor vector against a one-hot failure-mode label into the CCA.
    /// After folding, [`Cca::canonical_correlations`] reveals which sensor axes carry
    /// which failure signal — the mechanism the data itself exposes, no physics assumed.
    pub fn observe(&mut self, sensors: &[f32], failure_mode: usize) {
        self.cca.fold_onehot(sensors, failure_mode);
    }

    // ──────────────────────────────────────────────────────────────
    // 2. KNOWLEDGE Q&A — the maintenance document count model
    // ──────────────────────────────────────────────────────────────

    /// Ingest one technical document (spec, work order, maintenance log) for a domain.
    /// The same `crate::data::corpus::Mixture` that federates plants folds text per domain.
    pub fn ingest_doc(&mut self, domain: &str, doc: &[u8]) {
        self.docs.fold_domain(domain, &[doc], 1);
    }

    /// Answer a query against the merged document model — the KN backoff read of the
    /// same tally the sensor model folds. Returns bits-per-byte (lower = more likely).
    #[must_use]
    pub fn ask(&self, query: &[u8]) -> f64 {
        let merged = self.docs.build();
        merged.reader().bits_per_byte(query)
    }

    // ──────────────────────────────────────────────────────────────
    // 3. SIMULATION & GENERATION — synthetic sensor series
    // ──────────────────────────────────────────────────────────────

    /// Generate `steps` synthetic sensor rows from a seed context, denormalized.
    /// This is the DataGreenhouse analogue: rare failure scenarios synthesized
    /// from the tokenizer's reverse codebook (Kronos's +22% fidelity mechanism).
    #[must_use]
    pub fn synthesize(
        &self,
        seed_context: &[Vec<f64>],
        steps: usize,
        opt: &crate::cast::model::Sampling,
    ) -> Vec<Vec<f64>> {
        let upto = seed_context.first().map_or(self.hist + 1, Vec::len);
        sensor::synthesize(
            &self.model.reader(),
            &self.q,
            &self.window,
            seed_context,
            upto,
            steps,
            opt,
        )
    }

    // ──────────────────────────────────────────────────────────────
    // 4. PROCESS CONTROL — per-window anomaly flags, threshold FOUND not set
    // ──────────────────────────────────────────────────────────────

    /// Per-window anomaly score (mean NLL) over a normalized series. High = unexpected
    /// = process deviation. This drives the flag_anomaly / schedule_maintenance actions.
    #[must_use]
    pub fn health(&self, norm_cols: &[Vec<f64>]) -> Vec<f64> {
        self.model.reader().anomaly_scores(&self.q, norm_cols, &[])
    }

    /// The best anomaly threshold on **validation** labels — found by sweeping z over the
    /// validation scores and keeping the z with max F1. The mechanism finds its own value:
    /// no hand-set 3σ. Returns (threshold, z, F1).
    ///
    /// `norm_valid` is the validation series, `valid_labels` the ground-truth failure flags
    /// aligned to `norm_valid[hist..]`.
    #[must_use]
    pub fn calibrate_threshold(
        &self,
        norm_valid: &[Vec<f64>],
        valid_labels: &[bool],
        z_lo: f64,
        z_hi: f64,
    ) -> (f64, f64, f64) {
        let scores = self.health(norm_valid);
        let n = scores.len();
        let labels = &valid_labels[..n.min(valid_labels.len())];
        let mu = scores.iter().sum::<f64>() / n.max(1) as f64;
        let var = scores.iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / n.max(1) as f64;
        let sd = var.sqrt();

        let mut best = (f64::INFINITY, 0.0f64, 0.0f64);
        let steps = 100usize;
        for i in 0..=steps {
            let z = z_lo + (z_hi - z_lo) * i as f64 / steps as f64;
            let t = mu + z * sd;
            let tp = (0..n).filter(|&j| labels[j] && scores[j] > t).count();
            let fp = (0..n).filter(|&j| !labels[j] && scores[j] > t).count();
            let fn_ = (0..n).filter(|&j| labels[j] && scores[j] <= t).count();
            let prec = tp as f64 / (tp + fp).max(1) as f64;
            let rec = tp as f64 / (tp + fn_).max(1) as f64;
            let f1 = if prec + rec > 0.0 {
                2.0 * prec * rec / (prec + rec)
            } else {
                0.0
            };
            if f1 > best.2 {
                best = (t, z, f1);
            }
        }
        best
    }

    // ──────────────────────────────────────────────────────────────
    // 5. OPTIMIZATION & DECISION-MAKING — the genome tunes itself
    // ──────────────────────────────────────────────────────────────

    /// Evolve the model genome (`FoldGenome`: k1/k2/order_cap/hist/coding/context) on the
    /// validation metric. The mechanism finds its own values — `harness::tune` runs the
    /// mutate-keep loop (the Evolve.lean `fit_mono`/`ok_invariant` loop, Rust face).
    /// Returns the best genome and its scored MAE.
    #[must_use]
    pub fn tune(
        seed: &crate::cast::harness::FoldGenome,
        norm: &[Vec<f64>],
        stamps: &[Vec<u32>],
        series: &[f64],
        horizon: usize,
        iters: u64,
    ) -> (crate::cast::harness::FoldGenome, f64) {
        crate::cast::harness::tune(seed, norm, stamps, series, horizon, iters)
    }

    // ──────────────────────────────────────────────────────────────
    // 6. SCIENTIFIC DISCOVERY — the mechanism the data exposes
    // ──────────────────────────────────────────────────────────────

    /// The discovered mechanism: canonical correlations between the sensor view and the
    /// failure-mode view, each provably in `[0,1]` (true CCA). A correlation near 1 means
    /// the sensor panel and that failure mode share a latent axis — the sensor set that
    /// "carries" the failure signal. This is the data-exposed mechanism: no physics
    /// assumed, the tally's own geometry revealed.
    ///
    /// Returns the canonical correlations, largest first.
    #[must_use]
    pub fn discovered_mechanisms(&self) -> Vec<f64> {
        let enc = self
            .cca
            .encoder(self.cca.dims().0, self.cca.dims().1, 40, 1e-8);
        enc.correlations().to_vec()
    }
}
