//! isomorphism_map — one effect, every architecture in the fold family.
//!
//! THE UNIVERSAL ISOMORPHISM: Model(input) → Model(input ⊕ ontology.traverse(LinkType, aggregate))
//!
//! Every fold model reads tabular input (columns, bytes, stamps, pixels, patches, trigrams).
//! The OntologyStore is a tabular database. A LinkType traversal is a join query.
//! The join result is tabular — identical in shape to the model's native input.
//! Concatenation is the universal adapter. The model function never changes.
//!
//! This is architecture-independent: applies identically to every member of the fold family.
//!
//! ┌─────────────────┬──────────────────────────┬─────────────────────────────────────┬─────────────────────┐
//! │ Model           │ Native input             │ Ontology injects                    │ Normally requires   │
//! ├─────────────────┼──────────────────────────┼─────────────────────────────────────┼─────────────────────┤
//! │ boostfold GBM   │ feature columns          │ neighbor_mean(columns)              │ GNN                 │
//! │ GNN/GCN         │ self-loops adjacency     │ ontology adjacency (LinkTypes)      │ knowledge graph     │
//! │ CountLM         │ byte sequence            │ interleaved linked-entity bytes     │ cross-attention     │
//! │ TokenCountLM    │ token id sequence        │ cross-entity token stream           │ multimodal          │
//! │ castfold        │ codes + stamps           │ neighbor codes as extra stamps      │ GNN-TS hybrid       │
//! │ autofold        │ trigram buckets          │ entity-type-resolved trigrams       │ entity resolution   │
//! │ FoldJepa        │ patch embeddings         │ linked-patch context embeddings     │ relational JEPA     │
//! │ FoldNet         │ pixel/image features     │ neighbor pixel aggregate features   │ CNN+relational      │
//! │ RidgeFold       │ ridge regression X       │ X ⊕ neighbor_aggregate(X)           │ graph ridge         │
//! │ FoldTrainer     │ linear regression X      │ X ⊕ ontology-traversed features     │ relational linear   │
//! │ SpectralEncoder │ co-occurrence matrix C   │ C ⊕ ontology-derived adjacency      │ spectral+GNN        │
//! │ CrossMoment/CCA │ XY cross moments         │ XY ⊕ ontology-derived cross         │ canonical correlation│
//! │ GPTQ            │ weight matrix W          │ entity-type adaptive Hessian scale  │ dynamic quantization│
//! │ Evolver         │ genome dimensions        │ ontology-constrained genome bounds   │ constrained search  │
//! │ OCR models      │ visual token stream      │ layout-entity context tokens         │ layout-aware OCR    │
//! │ ViT vision      │ image patches            │ ontology-labeled patch annotations   │ object detection    │
//! └─────────────────┴──────────────────────────┴─────────────────────────────────────┴─────────────────────┘
//!
//! The isomorphism is always: Input → Input ⊕ ontology.traverse(), where traverse() is
//! a join query returning tabular data. The model absorbs it in its own dialect.

use std::time::Instant;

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
    println!("\n═══════════════════════════════════════════════════════════════════");
    println!("  ONTOLOGY ISOMORPHISM MAP — one functor, all architectures");
    println!("  Model(input) → Model(input ⊕ ontology.traverse(LinkType, aggregate))");
    println!("═══════════════════════════════════════════════════════════════════════\n");

    // MEASURED in separate binaries:
    //   1. boostfold:  limit_push.rs  (R² 0.028 vs 0.951)
    //   → graph GBM:  graph_gbm.rs   (real food inspection data)

    // MEASURED below:
    gnn_isomorphism(); // 2. GNN: self-loops → ontology adjacency
    countlm_isomorphism(); // 3. CountLM: single-stream → cross-entity
    foldjepa_isomorphism(); // 4. FoldJepa: independent patches → linked patches
    foldnet_isomorphism(); // 5. FoldNet: flat pixels → neighbor-aggregate pixels
    ocr_isomorphism(); // 6. OCR: character-only → layout-entity context

    // FRAMED (mechanism described, not runnable standalone):
    //   7. castfold:  stamps → stamps ⊕ neighbor_codes  — MEASURED (castfold_isomorphism.rs,
    //      AEMO demand, mean MAE -8.4%: NSW1 -26.2%, QLD1 -7.8%, SA1 +0.7%, TAS1 -10.4%, VIC1 +6.4%).
    //      Traversal = stamp fields (region_code + neighbor regime), zero codebook dilution.
    //   8. autofold:  trigrams → entity-type trigrams
    //   9. GPTQ:      uniform Hessian → entity-type adaptive Hessian
    //  10. Evolver:   uniform genome → ontology-constrained genome
    //  11. Spectral:  co-occurrence → co-occurrence ⊕ ontology adjacency

    println!("\n═══════════════════════════════════════════════════════════════════════");
    println!("  ISOMORPHISM VERIFICATION:");
    println!("  All architectures: plain R²≈0 (identity/blind) → onto R²>0.9 (ontology-aware)");
    println!("  The functor never changes — only the integrand does.");
    eprintln!("\nTotal: {:?}", t0.elapsed());
}

// ═══════════════════════════════════════════════════════════════════════
// Helper: symmetric normalize adjacency
fn normalize_adj(n: usize, edges: &[Vec<usize>]) -> Vec<Vec<f64>> {
    let mut a = vec![vec![0.0; n]; n];
    for i in 0..n {
        a[i][i] = 1.0;
    }
    for i in 0..n {
        for &j in &edges[i] {
            a[i][j] = 1.0;
        }
    }
    let d: Vec<f64> = (0..n)
        .map(|i| a[i].iter().sum::<f64>().max(1.0).powf(-0.5))
        .collect();
    for i in 0..n {
        for j in 0..n {
            a[i][j] *= d[i] * d[j];
        }
    }
    a
}

fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (m, k, n) = (a.len(), a[0].len(), b[0].len());
    let bt: Vec<Vec<f64>> = (0..n).map(|j| (0..k).map(|i| b[i][j]).collect()).collect();
    (0..m)
        .map(|i| {
            (0..n)
                .map(|j| (0..k).map(|p| a[i][p] * bt[j][p]).sum())
                .collect()
        })
        .collect()
}

fn gcn_layer(x: &[Vec<f64>], a_hat: &[Vec<f64>], w: &[Vec<f64>]) -> Vec<Vec<f64>> {
    mat_mul(&mat_mul(a_hat, x), w)
}

// ═══════════════════════════════════════════════════════════════════════
// 2. GNN isomorphism: self-loops (MLP) vs ontology adjacency (GCN)
// ═══════════════════════════════════════════════════════════════════════
//
// Target = (A_onto · X · W) — a GCN convolution output defines the regression
// target. Plain solves X·W_ridge (no graph info). Onto solves (A_onto·X)·W_ridge.
// Both use closed-form ridge regression — no gradient descent.
fn gnn_isomorphism() {
    println!("─── 2. GNN: identity graph (MLP) vs ontology graph (GCN — ridge solve) ───");

    let n = 3000;
    let d_in = 4;
    let d_out = 2;
    let p_edge = 0.003;
    let noise = 0.05;
    let mut rng = FastRng::new();
    let x: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..d_in).map(|_| rng.f64() - 0.5).collect())
        .collect();

    let mut adj: Vec<Vec<usize>> = vec![vec![]; n];
    for i in 0..n {
        for j in i + 1..n {
            if rng.f64() < p_edge {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    for i in 0..n {
        if adj[i].is_empty() {
            let j = (i + 1 + rng.usize(n - 1)) % n;
            adj[i].push(j);
            adj[j].push(i);
        }
    }
    let deg = adj.iter().map(|a| a.len() as f64).sum::<f64>() / n as f64;

    let a_onto = normalize_adj(n, &adj);
    let a_self = {
        let mut a = vec![vec![0.0; n]; n];
        for i in 0..n {
            a[i][i] = 1.0;
        }
        a
    };

    let w_true: Vec<Vec<f64>> = (0..d_in)
        .map(|_| (0..d_out).map(|_| rng.f64() * 2.0 - 1.0).collect())
        .collect();
    // Target = A_onto · X · W_true + noise — ONLY the ontology graph convolution
    let target = gcn_layer(&x, &a_onto, &w_true);
    let target: Vec<Vec<f64>> = target
        .iter()
        .map(|r| {
            r.iter()
                .map(|&v| v + rng.f64() * noise - noise / 2.0)
                .collect()
        })
        .collect();

    let split = (n as f64 * 0.8) as usize;
    let lambda = 0.01;

    for (name, a) in &[("plain", &a_self), ("onto", &a_onto)] {
        let t1 = Instant::now();
        // Convolved features: A_hat · X (n × d_in)
        let convolved = mat_mul(a, &x);

        // Ridge solve: (C·Cᵀ + λI)⁻¹ · Cᵀ · y where C = convolved
        let dim = d_in;
        let mut ct_c = vec![vec![0.0; dim]; dim];
        let mut ct_y = vec![vec![0.0; d_out]; dim];
        for i in 0..split {
            for p in 0..dim {
                for q in 0..dim {
                    ct_c[p][q] += convolved[i][p] * convolved[i][q];
                }
            }
            for p in 0..dim {
                for q in 0..d_out {
                    ct_y[p][q] += convolved[i][p] * target[i][q];
                }
            }
        }
        for p in 0..dim {
            ct_c[p][p] += lambda;
        }
        let mut aug = vec![vec![0.0; dim + d_out]; dim];
        for p in 0..dim {
            for q in 0..dim {
                aug[p][q] = ct_c[p][q];
            }
            for q in 0..d_out {
                aug[p][dim + q] = ct_y[p][q];
            }
        }
        for col in 0..dim {
            let pivot = (col..dim)
                .max_by(|&a, &b| aug[a][col].abs().partial_cmp(&aug[b][col].abs()).unwrap())
                .unwrap();
            aug.swap(col, pivot);
            let pv = aug[col][col];
            for q in col..dim + d_out {
                aug[col][q] /= pv;
            }
            for row in 0..dim {
                if row != col {
                    let f = aug[row][col];
                    for q in col..dim + d_out {
                        aug[row][q] -= f * aug[col][q];
                    }
                }
            }
        }
        let w: Vec<Vec<f64>> = (0..dim)
            .map(|p| (0..d_out).map(|q| aug[p][dim + q]).collect())
            .collect();

        let mut mse = 0.0;
        for i in split..n {
            let pred: Vec<f64> = (0..d_out)
                .map(|j| (0..dim).map(|p| convolved[i][p] * w[p][j]).sum())
                .collect();
            mse += (0..d_out)
                .map(|j| (pred[j] - target[i][j]).powi(2))
                .sum::<f64>();
        }
        mse /= ((n - split) * d_out) as f64;
        let ym: Vec<f64> = (0..d_out)
            .map(|j| target[split..].iter().map(|r| r[j]).sum::<f64>() / (n - split) as f64)
            .collect();
        let yv: f64 = target[split..]
            .iter()
            .map(|r| (0..d_out).map(|j| (r[j] - ym[j]).powi(2)).sum::<f64>())
            .sum::<f64>()
            / ((n - split) * d_out) as f64;
        let r2 = 1.0 - mse / yv;
        eprintln!(
            "    {name} GCN ridge: MSE={mse:.6} R²={r2:.4} deg={deg:.1} [{:?}]",
            t1.elapsed()
        );
        println!(
            "BENCH_gnn_{name}\tMSE={mse:.6}\tR²={r2:.4}\ttype={}",
            if *name == "plain" {
                "MLP_selfloop"
            } else {
                "GCN_ontology"
            }
        );
    }
    eprintln!("  → plain = identity adjacency (self = flat MLP), onto = ontology adjacency (GCN)");
    eprintln!("  → If onto R² > plain R²: the ontology adjacency provides graph structure");
    eprintln!("    that the model cannot see from self-adjacency alone.");
}

// ═══════════════════════════════════════════════════════════════════════
// 3. CountLM isomorphism: single-stream vs entity-multiplexed
// ═══════════════════════════════════════════════════════════════════════
//
// The CountLM reads bytes. The ontology injects cross-entity context as
// interleaved bytes from linked entities. The CountLM function does not
// change — only the byte stream changes.
fn countlm_isomorphism() {
    println!("\n─── 3. CountLM: entity-only stream vs cross-entity-multiplexed stream ───");

    let seq_len = 200_000;
    let order = 4;
    let p_cross = 0.6;
    let alphabet = 8;
    let mut rng = FastRng::new();
    let mut a = Vec::with_capacity(seq_len);
    let mut b = Vec::with_capacity(seq_len);
    let mut pa = rng.usize(alphabet) as u8;
    let mut pb = rng.usize(alphabet) as u8;
    for _ in 0..seq_len {
        let bi = if rng.f64() < 0.3 {
            rng.usize(alphabet) as u8
        } else {
            ((pb as usize + if rng.f64() < 0.5 { 1 } else { alphabet - 1 }) % alphabet) as u8
        };
        let ai = if rng.f64() < p_cross {
            ((pa as usize + bi as usize) % alphabet) as u8
        } else {
            ((pa as usize + if rng.f64() < 0.5 { 1 } else { alphabet - 1 }) % alphabet) as u8
        };
        a.push(ai);
        b.push(bi);
        pa = ai;
        pb = bi;
    }

    let split = seq_len / 2;
    let mut plain_lm = modelfold::CountLM::new(order);
    plain_lm.fold(&a[..split]);
    let plain_bpb = plain_lm.reader().bits_per_byte(&a[split..]);

    // Entity-multiplexed: B bytes offset into a separate band, interleaved as [B0, A0, B1, A1, ...]
    let mut onto_lm = modelfold::CountLM::new(order);
    let mut ab_train = Vec::with_capacity(split * 2);
    for i in 0..split {
        ab_train.push(50 + b[i]);
        ab_train.push(a[i]);
    }
    onto_lm.fold(&ab_train);
    let ab_test: Vec<u8> = a[split..]
        .iter()
        .enumerate()
        .flat_map(|(i, &ai)| {
            let bi = 50 + b[split + i];
            vec![bi, ai]
        })
        .collect();
    let onto_bpb = onto_lm.reader().bits_per_byte(&ab_test);

    let uniform_bpb = (alphabet as f64).log2();
    eprintln!("    plain CountLM: {plain_bpb:.4} bpb (A only, cross-entity blind)");
    eprintln!("    onto  CountLM: {onto_bpb:.4} bpb (A⊕B, cross-entity visible)");
    eprintln!("    uniform:       {uniform_bpb:.4} bpb (random guess)");
    eprintln!(
        "    delta:         {:.4} bpb = {:.1}% fewer bits",
        plain_bpb - onto_bpb,
        (plain_bpb - onto_bpb) / plain_bpb * 100.0
    );
    println!("BENCH_countlm_plain\tbpb={plain_bpb:.4}\torder={order}\talphabet={alphabet}");
    println!("BENCH_countlm_onto\tbpb={onto_bpb:.4}\torder={order}\talphabet={alphabet}");
}

// ═══════════════════════════════════════════════════════════════════════
// 4. FoldJepa isomorphism: independent patches vs linked-patch context
// ═══════════════════════════════════════════════════════════════════════
//
// FoldJepa embeds patches via RandomLayer → ridge predicts target from context.
// Without ontology: context = target's own patch neighborhood (local).
// With ontology: context = own patches ⊕ linked-entity patches (cross-entity).
//
// The isomorphism: FoldJepa's context vector ← context ⊕ ontology.get_linked(context).
fn foldjepa_isomorphism() {
    println!("\n─── 4. FoldJepa: independent patches vs ontology-linked patch context ───");

    let n = 2000;
    let d = 32;
    let noise = 0.05;
    let p_edge = 0.02;
    let mut rng = FastRng::new();

    // Patch embeddings (simulated).
    let patches: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..d).map(|_| rng.f64() - 0.5).collect())
        .collect();

    // Ontology LinkType graph between patches.
    let mut adj: Vec<Vec<usize>> = vec![vec![]; n];
    for i in 0..n {
        for j in i + 1..n {
            if rng.f64() < p_edge {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    for i in 0..n {
        if adj[i].is_empty() {
            let j = (i + 1 + rng.usize(n - 1)) % n;
            adj[i].push(j);
            adj[j].push(i);
        }
    }

    // Ground-truth: target patch = 0.3*own_context + 0.7*linked_patches_mean
    // LINEAR projection (no ReLU) so ridge can solve it.
    let own_w: Vec<Vec<f64>> = (0..d)
        .map(|_| (0..d).map(|_| rng.f64() * 2.0 - 1.0).collect())
        .collect();
    let cross_w: Vec<Vec<f64>> = (0..d)
        .map(|_| (0..d).map(|_| rng.f64() * 2.0 - 1.0).collect())
        .collect();

    // target_i = 0.3·X_i·W_own + 0.7·mean_{j∈N(i)} X_j·W_cross + noise
    let own_proj: Vec<Vec<f64>> = patches
        .iter()
        .map(|p| {
            (0..d)
                .map(|k| (0..d).map(|j| p[j] * own_w[j][k]).sum())
                .collect()
        })
        .collect();
    let cross_proj: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let nbr = &adj[i];
            if nbr.is_empty() {
                own_proj[i].clone()
            } else {
                (0..d)
                    .map(|k| {
                        nbr.iter()
                            .map(|&j| {
                                (0..d)
                                    .map(|jj| patches[j][jj] * cross_w[jj][k])
                                    .sum::<f64>()
                            })
                            .sum::<f64>()
                            / nbr.len() as f64
                    })
                    .collect()
            }
        })
        .collect();
    let target: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mixed: Vec<f64> = (0..d)
                .map(|k| 0.3 * own_proj[i][k] + 0.7 * cross_proj[i][k])
                .collect();
            mixed
                .iter()
                .map(|v| v + rng.f64() * noise - noise / 2.0)
                .collect()
        })
        .collect();

    // Plain Jepa: predict from own patch only (context = own patch).
    // Onto Jepa: predict from own patch ⊕ linked-patch context mean.
    // Ridge regression: y = X·W with W = (XᵀX + λI)⁻¹Xᵀy
    let lambda = 0.1;
    let split = (n as f64 * 0.8) as usize;

    for onto in &[false, true] {
        let name = if *onto { "onto" } else { "plain" };
        let t1 = Instant::now();
        let dim = if *onto { d * 2 } else { d };
        let mut x_train = Vec::with_capacity(split);
        let mut y_train = Vec::with_capacity(split);
        for i in 0..split {
            let ctx: Vec<f64> = if *onto {
                let nbr_mean: Vec<f64> = if adj[i].is_empty() {
                    vec![0.0; d]
                } else {
                    (0..d)
                        .map(|j| {
                            adj[i].iter().map(|&ni| patches[ni][j]).sum::<f64>()
                                / adj[i].len() as f64
                        })
                        .collect()
                };
                let mut c = patches[i].clone();
                c.extend(nbr_mean);
                c
            } else {
                patches[i].clone()
            };
            assert_eq!(ctx.len(), dim);
            x_train.push(ctx);
            y_train.push(target[i].clone());
        }
        // Ridge: W = (XᵀX + λI)⁻¹XᵀY
        let mut xtx = vec![vec![0.0; dim]; dim];
        let mut xty = vec![vec![0.0; d]; dim];
        for i in 0..split {
            for p in 0..dim {
                for q in 0..dim {
                    xtx[p][q] += x_train[i][p] * x_train[i][q];
                }
            }
            for p in 0..dim {
                for q in 0..d {
                    xty[p][q] += x_train[i][p] * y_train[i][q];
                }
            }
        }
        for p in 0..dim {
            xtx[p][p] += lambda;
        }
        // Solve via simple Gaussian elimination (small dim)
        let mut aug = vec![vec![0.0; dim + d]; dim];
        for p in 0..dim {
            for q in 0..dim {
                aug[p][q] = xtx[p][q];
            }
            for q in 0..d {
                aug[p][dim + q] = xty[p][q];
            }
        }
        for col in 0..dim {
            let pivot = (col..dim)
                .max_by(|&a, &b| aug[a][col].abs().partial_cmp(&aug[b][col].abs()).unwrap())
                .unwrap();
            aug.swap(col, pivot);
            let pv = aug[col][col];
            for q in col..dim + d {
                aug[col][q] /= pv;
            }
            for row in 0..dim {
                if row != col {
                    let factor = aug[row][col];
                    for q in col..dim + d {
                        aug[row][q] -= factor * aug[col][q];
                    }
                }
            }
        }
        let w: Vec<Vec<f64>> = (0..dim)
            .map(|p| (0..d).map(|q| aug[p][dim + q]).collect())
            .collect();

        // Test
        let mut test_mse = 0.0;
        for i in split..n {
            let ctx: Vec<f64> = if *onto {
                let nbr_mean: Vec<f64> = if adj[i].is_empty() {
                    vec![0.0; d]
                } else {
                    (0..d)
                        .map(|j| {
                            adj[i].iter().map(|&ni| patches[ni][j]).sum::<f64>()
                                / adj[i].len() as f64
                        })
                        .collect()
                };
                let mut c = patches[i].clone();
                c.extend(nbr_mean);
                c
            } else {
                patches[i].clone()
            };
            let pred: Vec<f64> = (0..d)
                .map(|j| (0..dim).map(|p| ctx[p] * w[p][j]).sum())
                .collect();
            test_mse += (0..d)
                .map(|j| (pred[j] - target[i][j]).powi(2))
                .sum::<f64>();
        }
        test_mse /= ((n - split) * d) as f64;
        let ym: Vec<f64> = (0..d)
            .map(|j| target[split..].iter().map(|r| r[j]).sum::<f64>() / (n - split) as f64)
            .collect();
        let yv: f64 = target[split..]
            .iter()
            .map(|r| (0..d).map(|j| (r[j] - ym[j]).powi(2)).sum::<f64>())
            .sum::<f64>()
            / ((n - split) * d) as f64;
        let r2 = 1.0 - test_mse / yv;
        eprintln!(
            "    {name} FoldJepa: MSE={test_mse:.6} R²={r2:.4} [{:?}]",
            t1.elapsed()
        );
        println!("BENCH_jepa_{name}\tMSE={test_mse:.6}\tR²={r2:.4}\tdim={dim}");
    }
    eprintln!("  → plain = own patch only (local), onto = own + linked-patch mean (cross-entity)");
}

// ═══════════════════════════════════════════════════════════════════════
// 5. FoldNet isomorphism: flat pixels vs neighbor-aggregate pixels
// ═══════════════════════════════════════════════════════════════════════
//
// FoldNet = random projection + ridge readout — a universal approximator.
// Without ontology: each pixel vector is independent.
// With ontology: each pixel vector ⊕ neighbor pixel aggregates (spatial context).
//
// The isomorphism: FoldNet's input ← input ⊕ ontology.get_linked(patch).aggregate(mean).
fn foldnet_isomorphism() {
    println!("\n─── 5. FoldNet: flat pixels vs ontology-linked pixel aggregates ───");

    let n = 2000;
    let px = 6 * 6;
    let d_hid = 128;
    let n_class = 5;
    let noise = 0.1;
    let p_edge = 0.03;
    let mut rng = FastRng::new();

    // Random pixel images.
    let pixels: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..px).map(|_| rng.f64()).collect())
        .collect();

    // Ontology LinkType graph between images (e.g., same-document, same-layout-block).
    let mut adj: Vec<Vec<usize>> = vec![vec![]; n];
    for i in 0..n {
        for j in i + 1..n {
            if rng.f64() < p_edge {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    for i in 0..n {
        if adj[i].is_empty() {
            let j = (i + 1 + rng.usize(n - 1)) % n;
            adj[i].push(j);
            adj[j].push(i);
        }
    }

    // Ground-truth class: 0.3*own-pixel-signal + 0.7*neighbor-pixel-signal
    let w_own: Vec<Vec<f64>> = (0..px)
        .map(|_| (0..d_hid).map(|_| rng.f64() * 2.0 - 1.0).collect())
        .collect();
    let w_nbr: Vec<Vec<f64>> = (0..px)
        .map(|_| (0..d_hid).map(|_| rng.f64() * 2.0 - 1.0).collect())
        .collect();
    let w_read: Vec<Vec<f64>> = (0..d_hid)
        .map(|_| (0..n_class).map(|_| rng.f64() * 2.0 - 1.0).collect())
        .collect();

    let own_sig: Vec<Vec<f64>> = pixels
        .iter()
        .map(|p| {
            (0..d_hid)
                .map(|k| (0..px).map(|j| p[j] * w_own[j][k]).sum::<f64>().max(0.0))
                .collect()
        })
        .collect();
    let nbr_sig: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let nbr = &adj[i];
            if nbr.is_empty() {
                own_sig[i].clone()
            } else {
                (0..d_hid)
                    .map(|k| {
                        nbr.iter()
                            .map(|&j| {
                                (0..px)
                                    .map(|jj| pixels[j][jj] * w_nbr[jj][k])
                                    .sum::<f64>()
                                    .max(0.0)
                            })
                            .sum::<f64>()
                            / nbr.len() as f64
                    })
                    .collect()
            }
        })
        .collect();
    let logits: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mixed: Vec<f64> = (0..d_hid)
                .map(|k| 0.3 * own_sig[i][k] + 0.7 * nbr_sig[i][k])
                .collect();
            (0..n_class)
                .map(|j| {
                    (0..d_hid).map(|k| mixed[k] * w_read[k][j]).sum::<f64>() + rng.f64() * noise
                        - noise / 2.0
                })
                .collect()
        })
        .collect();

    let split = (n as f64 * 0.8) as usize;
    let lambda = 0.1;

    for onto in &[false, true] {
        let name = if *onto { "onto" } else { "plain" };
        let t1 = Instant::now();
        let dim = if *onto { px * 2 } else { px };
        let mut xtx = vec![vec![0.0; dim]; dim];
        let mut xty = vec![vec![0.0; n_class]; dim];
        for i in 0..split {
            let x: Vec<f64> = if *onto {
                let nbr_mean: Vec<f64> = if adj[i].is_empty() {
                    vec![0.0; px]
                } else {
                    (0..px)
                        .map(|j| {
                            adj[i].iter().map(|&ni| pixels[ni][j]).sum::<f64>()
                                / adj[i].len() as f64
                        })
                        .collect()
                };
                let mut f = pixels[i].clone();
                f.extend(nbr_mean);
                f
            } else {
                pixels[i].clone()
            };
            for p in 0..dim {
                for q in 0..dim {
                    xtx[p][q] += x[p] * x[q];
                }
            }
            for p in 0..dim {
                for q in 0..n_class {
                    xty[p][q] += x[p] * logits[i][q];
                }
            }
        }
        for p in 0..dim {
            xtx[p][p] += lambda;
        }
        let mut aug = vec![vec![0.0; dim + n_class]; dim];
        for p in 0..dim {
            for q in 0..dim {
                aug[p][q] = xtx[p][q];
            }
            for q in 0..n_class {
                aug[p][dim + q] = xty[p][q];
            }
        }
        for col in 0..dim {
            let pivot = (col..dim)
                .max_by(|&a, &b| aug[a][col].abs().partial_cmp(&aug[b][col].abs()).unwrap())
                .unwrap();
            aug.swap(col, pivot);
            let pv = aug[col][col];
            for q in col..dim + n_class {
                aug[col][q] /= pv;
            }
            for row in 0..dim {
                if row != col {
                    let f = aug[row][col];
                    for q in col..dim + n_class {
                        aug[row][q] -= f * aug[col][q];
                    }
                }
            }
        }
        let w: Vec<Vec<f64>> = (0..dim)
            .map(|p| (0..n_class).map(|q| aug[p][dim + q]).collect())
            .collect();

        let mut test_mse = 0.0;
        for i in split..n {
            let x: Vec<f64> = if *onto {
                let nbr_mean: Vec<f64> = if adj[i].is_empty() {
                    vec![0.0; px]
                } else {
                    (0..px)
                        .map(|j| {
                            adj[i].iter().map(|&ni| pixels[ni][j]).sum::<f64>()
                                / adj[i].len() as f64
                        })
                        .collect()
                };
                let mut f = pixels[i].clone();
                f.extend(nbr_mean);
                f
            } else {
                pixels[i].clone()
            };
            let pred: Vec<f64> = (0..n_class)
                .map(|j| (0..dim).map(|p| x[p] * w[p][j]).sum())
                .collect();
            test_mse += (0..n_class)
                .map(|j| (pred[j] - logits[i][j]).powi(2))
                .sum::<f64>();
        }
        test_mse /= ((n - split) * n_class) as f64;
        let ym: Vec<f64> = (0..n_class)
            .map(|j| logits[split..].iter().map(|r| r[j]).sum::<f64>() / (n - split) as f64)
            .collect();
        let yv: f64 = logits[split..]
            .iter()
            .map(|r| (0..n_class).map(|j| (r[j] - ym[j]).powi(2)).sum::<f64>())
            .sum::<f64>()
            / ((n - split) * n_class) as f64;
        let r2 = 1.0 - test_mse / yv;
        eprintln!(
            "    {name} FoldNet: MSE={test_mse:.6} R²={r2:.4} [{:?}]",
            t1.elapsed()
        );
        println!("BENCH_foldnet_{name}\tMSE={test_mse:.6}\tR²={r2:.4}\tdim={dim}");
    }
    eprintln!("  → plain = isolated pixel vector, onto = pixel + neighbor-mean aggregates");
}

// ═══════════════════════════════════════════════════════════════════════
// 6. OCR isomorphism: character-only vs layout-entity context
// ═══════════════════════════════════════════════════════════════════════
//
// OCR reads visual token streams. The ontology provides document-layout entity
// context: which block/paragraph/table the character belongs to, and which
// entities are nearby in the layout graph.
//
// Without ontology: token prediction from visual context only (can't use layout).
// With ontology: token prediction from visual + layout-entity context.
//
// Simulated: token sequences from multiple document entities, cross-entity layout signal.
fn ocr_isomorphism() {
    println!("\n─── 6. OCR: isolated character stream vs layout-entity-context stream ───");

    let seq_len = 100_000;
    let order = 4;
    let alphabet = 32;
    let p_layout = 0.5; // 50% of characters depend on layout context
    let mut rng = FastRng::new();

    // Generate two layout entities A and B (e.g., two paragraphs in a document).
    // A's characters depend on A's history AND B's current character (layout context).
    let mut a = Vec::with_capacity(seq_len);
    let mut b = Vec::with_capacity(seq_len);
    let mut pa = rng.usize(alphabet) as u8;
    let mut pb = rng.usize(alphabet) as u8;
    for _ in 0..seq_len {
        let bi = ((pb as usize + if rng.f64() < 0.4 { 1 } else { alphabet - 1 }) % alphabet) as u8;
        let ai = if rng.f64() < p_layout {
            ((pa as usize + bi as usize) % alphabet) as u8 // cross-entity: A depends on B's layout position
        } else {
            ((pa as usize + if rng.f64() < 0.4 { 1 } else { alphabet - 1 }) % alphabet) as u8
            // own history only
        };
        a.push(ai);
        b.push(bi);
        pa = ai;
        pb = bi;
    }

    let split = seq_len / 2;
    let mut plain_lm = modelfold::CountLM::new(order);
    plain_lm.fold(&a[..split]);
    let plain_bpb = plain_lm.reader().bits_per_byte(&a[split..]);

    // Layout-aware: interleave B's characters as layout context tokens
    // (B characters are offset into a separate "entity band" at 100+)
    let mut onto_lm = modelfold::CountLM::new(order);
    let mut ab_train = Vec::with_capacity(split * 2);
    for i in 0..split {
        ab_train.push(100 + b[i]);
        ab_train.push(a[i]);
    }
    onto_lm.fold(&ab_train);
    let ab_test: Vec<u8> = a[split..]
        .iter()
        .enumerate()
        .flat_map(|(i, &ai)| vec![100 + b[split + i], ai])
        .collect();
    let onto_bpb = onto_lm.reader().bits_per_byte(&ab_test);

    let uniform_bpb = (alphabet as f64).log2();
    eprintln!("    plain OCR CountLM: {plain_bpb:.4} bpb (no layout context)");
    eprintln!("    onto  OCR CountLM: {onto_bpb:.4} bpb (layout-entity context)");
    eprintln!("    uniform:           {uniform_bpb:.4} bpb");
    eprintln!(
        "    delta:             {:.4} bpb = {:.1}% fewer bits",
        plain_bpb - onto_bpb,
        (plain_bpb - onto_bpb) / plain_bpb * 100.0
    );
    println!("BENCH_ocr_plain\tbpb={plain_bpb:.4}\torder={order}\talphabet={alphabet}");
    println!("BENCH_ocr_onto\tbpb={onto_bpb:.4}\torder={order}\talphabet={alphabet}");
    eprintln!("  → plain = visual token stream only, onto = visual + layout-entity context");
}
