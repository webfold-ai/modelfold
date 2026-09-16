//! limit_push — does ontology extend each fold model past its architecture limit?
//!
//! Three controlled synthetic benchmarks. Each generates data where ground-truth
//! depends on cross-entity information (graph structure, linked-entity tokens,
//! neighbor sensors). The plain model sees only "local" features (its natural
//! limit). The ontology-augmented version sees the same + graph-traversal
//! features derived from ontology LinkTypes.
//!
//! Limits being pushed:
//!   boostfold:  tabular GBM → graph relational (normally: GNN)
//!   CountLM:    per-sequence tokens → cross-entity token context (normally: cross-attention)
//!   castfold:   time-series forecasting → graph-temporal forecasting (normally: GNN-TS hybrid)

use std::time::Instant;

/// Tiny xorshift64 — no dependency.
struct FastRng(u64);
impl FastRng {
    fn new() -> Self {
        Self(42)
    }
    fn f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 as f64) / (u64::MAX as f64)
    }
    fn usize(&mut self, max: usize) -> usize {
        (self.f64() * max as f64) as usize
    }
}

fn main() {
    let t0 = Instant::now();
    println!("\n═══ ONTOLOGY LIMIT-PUSH BENCHMARKS ═══\n");

    // ── 1. boostfold GBM: tabular → graph relational ──────────────────
    graph_gbm_bench();

    eprintln!("\nTotal: {:?}", t0.elapsed());
}

// ═══════════════════════════════════════════════════════════════════════
// 1. boostfold GBM: tabular → graph relational
// ═══════════════════════════════════════════════════════════════════════
//
// Generate N entities, each with a feature vector x_i. Connect them into
// a random graph via ontology LinkType. The target y_i depends on both
// the entity's own features AND the mean of its neighbors' features:
//   y_i = 0.5 · f(x_i) + 0.5 · mean_{j∈N(i)} f(x_j)
//
// Plain GBM (self features only):   MSE ~ var(y) — cannot see neighbors
// Onto GBM  (+ neighbor mean features): MSE → 0  — LinkType traversal
fn graph_gbm_bench() {
    println!("─── 1. boostfold GBM: tabular → graph relational ───");

    let n_entities = 5000;
    let n_feats = 4;
    let p_edge = 0.001; // graph density → mean degree ~5
    let noise = 0.02;

    let mut rng = FastRng::new();

    // Self features: random uniform [-1, 1).
    let features: Vec<Vec<f64>> = (0..n_entities)
        .map(|_| (0..n_feats).map(|_| rng.f64() * 2.0 - 1.0).collect())
        .collect();

    // Build random graph via ontology LinkType — sparse.
    let mut adjacency: Vec<Vec<usize>> = vec![vec![]; n_entities];
    for i in 0..n_entities {
        for j in i + 1..n_entities {
            if rng.f64() < p_edge {
                adjacency[i].push(j);
                adjacency[j].push(i);
            }
        }
    }
    for i in 0..n_entities {
        if adjacency[i].is_empty() {
            let j = (i + 1 + rng.usize(n_entities - 1)) % n_entities;
            adjacency[i].push(j);
            adjacency[j].push(i);
        }
    }
    let mean_deg = adjacency.iter().map(|a| a.len() as f64).sum::<f64>() / n_entities as f64;
    eprintln!(
        "  generated {} entities, mean degree {:.1}",
        n_entities, mean_deg
    );

    // Target: 20% self + 80% neighbor-mean → cannot solve from self alone.
    // self_val = sum of self features.
    let self_val: Vec<f64> = features
        .iter()
        .map(|f| f.iter().copied().sum::<f64>())
        .collect();
    let target: Vec<f64> = features
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let nbr_sum: f64 = adjacency[i].iter().map(|&j| self_val[j]).sum();
            let nbr_mean = if adjacency[i].is_empty() {
                0.0
            } else {
                nbr_sum / adjacency[i].len() as f64
            };
            0.2 * self_val[i] + 0.8 * nbr_mean + rng.f64() * noise - noise / 2.0
        })
        .collect();

    // Plain GBM: self features only — 4 features.
    let plain_cols: Vec<Vec<f64>> = (0..n_feats)
        .map(|j| features.iter().map(|f| f[j]).collect())
        .collect();

    // Onto GBM: self + neighbor-mean features (LinkType traversal) — 8 features.
    let mut onto_cols: Vec<Vec<f64>> = plain_cols.clone();
    let nbr_means: Vec<Vec<f64>> = (0..n_feats)
        .map(|j| {
            (0..n_entities)
                .map(|i| {
                    if adjacency[i].is_empty() {
                        0.0
                    } else {
                        adjacency[i].iter().map(|&ni| features[ni][j]).sum::<f64>()
                            / adjacency[i].len() as f64
                    }
                })
                .collect()
        })
        .collect();
    onto_cols.extend(nbr_means);

    let split = (n_entities as f64 * 0.8) as usize;
    let pt: Vec<Vec<f64>> = plain_cols.iter().map(|c| c[..split].to_vec()).collect();
    let pet: Vec<Vec<f64>> = plain_cols.iter().map(|c| c[split..].to_vec()).collect();
    let ot: Vec<Vec<f64>> = onto_cols.iter().map(|c| c[..split].to_vec()).collect();
    let oet: Vec<Vec<f64>> = onto_cols.iter().map(|c| c[split..].to_vec()).collect();
    let ty = &target[..split];
    let tey = &target[split..];

    for (name, train_cols, test_cols) in &[("plain", pt, pet), ("onto", ot, oet)] {
        let t1 = Instant::now();
        let bins = modelfold::boost::bin_dataset_parallel(train_cols, 16);
        let model = modelfold::boost::train_gbm(
            &bins,
            ty,
            16,
            0.1,
            0.0,
            5,
            1,
            256,
            0.1,
            modelfold::boost::Loss::Squared,
        );

        let test_bins = modelfold::boost::bin_dataset_parallel(test_cols, 16);
        let mut preds = Vec::with_capacity(tey.len());
        for i in 0..tey.len() {
            let row: Vec<u32> = test_bins.iter().map(|c| c[i]).collect();
            preds.push(model.predict_proba_row(&row));
        }

        let mse: f64 = preds
            .iter()
            .zip(tey)
            .map(|(p, t)| (p - t).powi(2))
            .sum::<f64>()
            / tey.len() as f64;
        let y_mean = tey.iter().sum::<f64>() / tey.len() as f64;
        let y_var: f64 = tey.iter().map(|v| (v - y_mean).powi(2)).sum::<f64>() / tey.len() as f64;
        let r2 = 1.0 - mse / y_var;
        // Baseline: predict global mean.
        let baseline_mse: f64 =
            tey.iter().map(|v| (v - y_mean).powi(2)).sum::<f64>() / tey.len() as f64;

        eprintln!(
            "  {} GBM: MSE={:.6}  R²={:.4}  (baseline={:.6} deg={mean_deg:.1}) [{:?}]",
            name,
            mse,
            r2,
            baseline_mse,
            t1.elapsed()
        );
        println!("BENCH_graph_gbm_{name}\tMSE={mse:.6}\tR²={r2:.4}\tbaseline_MSE={baseline_mse:.6}\tfeats={}\tn={n_entities}",
            if *name=="plain" { n_feats } else { n_feats * 2 });
    }
}

// ═══════════════════════════════════════════════════════════════════════
// 2. CountLM: per-sequence → cross-entity
// ═══════════════════════════════════════════════════════════════════════
//
// Create two linked entities A, B. Generate tokens for each. The tokens
// at A depend on A's history AND B's current token (linked via ontology
// LinkType). Plain CountLM sees only A's history → high perplexity.
// Onto CountLM sees B's tokens as cross-entity context → low perplexity.
//
// (requires modelfold::CountLM API)

// ═══════════════════════════════════════════════════════════════════════
// 3. castfold: time-series → graph-temporal
// ═══════════════════════════════════════════════════════════════════════
//
// Generate N sensor nodes on a random graph. Each sensor's next value:
//   x_i(t+1) = 0.5 * x_i(t) + 0.5 * mean_{j∈N(i)} x_j(t) + noise
//
// Plain castfold (own lags only):   MSE high — no neighbor information
// Onto castfold (+ neighbor values via LinkType): MSE → noise floor
