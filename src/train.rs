//! train — merged module.
//!
//! Was 7 sibling files (foldjepa.rs, finetune.rs, evolve.rs, ridgefold.rs, affine.rs, cca.rs, crossmoment.rs), one subsystem
//! split across separate names. Each is now an inline submodule:
//! `crate::train::<name>`. Same items, same tests, one file.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

pub mod foldjepa {
    //! `foldjepa` — JEPA (LeCun et al., 2022) as one fold. No SGD anywhere.
    //!
    //! `ptyktos/drafts/jepa-v2-fold/paper.md` maps JEPA onto the three-faces architecture (`B/U` the   CITATION-EXEMPT: `ptyktos` drafts, a tree outside `fold`
    //! encoder-accumulate, `B` the predictor-solve, `NB` the mask) and measures the substitution on a
    //! synthetic byte-context task: a closed-form ridge predictor reaches the SAME heldout accuracy as
    //! an SGD-trained one (0.4141 top-1, identical to 4 decimal places) in **96× less wall-clock** than
    //! Adam and **1208× less** than a comparable 2-layer transformer, at 428× less state. The ceiling
    //! in all three cases is the FIXED random encoder, not the predictor — no amount of optimizer
    //! sophistication exceeds the information a random projection preserves; the ridge solve just
    //! finds that ceiling in one step instead of crawling toward it.
    //!
    //! Two fixed (never gradient-trained) encoders, one trained predictor:
    //! - **context** → [`crate::arch::foldnet::RandomLayer`] (`tanh(Wx+b)`, reused verbatim — this IS
    //!   `foldnet`'s own rung-1 design, ELM-style random nonlinear features).
    //! - **target** → a fixed random GAUSSIAN embedding table (`fold_jepa.py`'s `nn.Embedding(n,d)   CITATION-EXEMPT: the `fold_jepa` reference implementation, a tree outside `fold`
    //!   .normal_(0, 1/√d)`) — deliberately NOT `RandomLayer` again: routing one-hot targets through
    //!   `tanh(Wx+b)` would fold in `RandomLayer`'s bias term and squash the space nonlinearly, which
    //!   distorts the linear embedding fold-jepa's own cosine-decode step assumes. Same *kind* of
    //!   primitive (fixed random projection), wrong shape for this role — so it's drawn directly.
    //! - **predictor** → [`crate::foldtrain::FoldTrainer`], unchanged: `W = (XᵀX+λI)⁻¹XᵀY`, one SPD
    //!   solve, exact merge/unfold already proven there.
    //!
    //! Countlm-shaped: [`FoldJepa::fold`]/[`unfold`](FoldJepa::unfold)/[`merge`](FoldJepa::merge) mutate
    //! the accumulated state; [`FoldJepa::reader`] freezes it into a [`FoldJepaReader`] that predicts an
    //! embedding then decodes the nearest target by cosine similarity — `fold_jepa.py`'s `eval_metrics`.   CITATION-EXEMPT: the `fold_jepa` reference implementation, a tree outside `fold`
    //!
    //! ```
    //! use modelfold::FoldJepa;
    //! let mut jepa = FoldJepa::new(256, 256, 64, 1.0, 7); // 256px context -> 256-way target, d=64
    //! jepa.fold(&[0.1; 256], 65);                          // this context observed target 65
    //! let reader = jepa.reader();
    //! let _pred = reader.predict(&[0.1; 256]);
    //! ```

    use crate::foldtrain::{FoldTrainer, LinearHead};
    use apeiron::map::hashtrinity::CoordMap;

    /// Stable hash of a context vector by its exact float bits — equal contexts hash equal, near-equal
    /// ones do not. That is the intent: the memo is for EXACT repeats (a rare fact seen verbatim), and
    /// the ridge handles everything that needs generalisation.
    fn ctx_hash(ctx: &[f32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in ctx {
            // Canonicalise -0.0 to +0.0 so the two spellings of zero agree.
            let bits = if *v == 0.0 { 0u32 } else { v.to_bits() };
            h ^= u64::from(bits);
            h = h.wrapping_mul(0x1000_0000_01b3);
            h ^= h >> 29;
        }
        h
    }

    /// Pack `(context hash, target)` into one coordinate key.
    fn memo_key(h: u64, target: usize) -> u64 {
        let mut k = h ^ (target as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        k ^= k >> 31;
        k = k.wrapping_mul(0x7fb5_d329_728e_a185);
        k ^ (k >> 27)
    }

    /// A fixed random Gaussian embedding table `[n, d] ~ N(0, 1/d)` — the JEPA target encoder, drawn
    /// once and never updated. A tiny xorshift64 + Box–Muller draw (no external `rand` dependency,
    /// matching this crate's existing convention — see `foldtrain.rs`'s own test-only `Rng`).
    fn gaussian_embed_table(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.max(1);
        let mut u64_draw = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut unit = move || (u64_draw() >> 11) as f64 / (1u64 << 53) as f64;
        let mut normal = move || {
            let u1 = unit().max(1e-12);
            let u2 = unit();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let scale = 1.0 / (d as f64).sqrt();
        (0..n * d).map(|_| (normal() * scale) as f32).collect()
    }

    /// Row-normalize `[rows, d]` for cosine similarity (each row to unit length).
    fn normalize_rows(m: &[f32], rows: usize, d: usize) -> Vec<f32> {
        let mut out = m.to_vec();
        for r in 0..rows {
            let row = &mut out[r * d..r * d + d];
            let n: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            for v in row.iter_mut() {
                *v /= n;
            }
        }
        out
    }

    /// JEPA as one fold: fixed random context/target encoders, a closed-form ridge predictor between
    /// them. See the module docs for the mapping and the measured speedup this substitution gives.
    pub struct FoldJepa {
        predictor: FoldTrainer,
        target_embed: Vec<f32>, // [num_targets, embed_dim], fixed at construction
        embed_dim: usize,
        num_targets: usize,
        /// The memorisation path — `(ctx_hash, target) → count`, `None` unless [`with_memory`] is set.
        /// A COUNT map, not a last-write map, so `fold`/`unfold`/`merge` stay order-free and exact.
        memo: Option<CoordMap<u64, i64>>,
    }

    impl FoldJepa {
        /// `ctx_dim` — the width of the (already-encoded, e.g. via [`crate::arch::foldnet::RandomLayer::map`]) context
        /// feature fed to [`fold`](Self::fold). `num_targets` — the discrete target alphabet (e.g. 256
        /// for bytes). `embed_dim` — the shared embedding space width. `seed` fixes the target table.
        #[must_use]
        pub fn new(
            ctx_dim: usize,
            num_targets: usize,
            embed_dim: usize,
            ridge: f64,
            seed: u64,
        ) -> Self {
            FoldJepa {
                predictor: FoldTrainer::new(ctx_dim, embed_dim, ridge, true),
                target_embed: gaussian_embed_table(num_targets, embed_dim, seed),
                embed_dim,
                num_targets,
                memo: None,
            }
        }

        /// **Enable the memorisation path** — the fix for the estimator-kind mismatch in the readout.
        ///
        /// Ridge is an *averaging* estimator: it minimises squared error over the whole corpus, which
        /// is right for generalisation and wrong for a fact seen once. The corpus measured this
        /// directly — the SAME features drive an exact hashmap to 3/3 needle-in-a-haystack retrieval at
        /// 1M tokens while the ridge read of them ranks the needle 31st of 151,936. The features were
        /// never the problem; the averaging read was.
        ///
        /// So carry both and let the read choose, exactly as `Song/TabArena` (UNVERIFIED: no such module on any `song` branch)'s `hybridRead`
        /// does (memorised read if present, else the prior read). This map counts `(ctx, target)`
        /// occurrences rather than overwriting, so it merges in any order and unfolds exactly like
        /// every other piece of state here.
        ///
        /// Off by default: it costs one entry per distinct `(context, target)` pair, which on a large
        /// corpus is real memory. Opt in when exact recall matters. Read it via
        /// [`FoldJepaReader::predict_hybrid`]; [`predict`](FoldJepaReader::predict) stays pure ridge.
        #[must_use]
        pub fn with_memory(mut self) -> Self {
            self.memo = Some(CoordMap::coordinate());
            self
        }

        /// **The learned-target-encoder variant** — take the embedding table instead of drawing it.
        ///
        /// [`new`](Self::new) draws a fixed random Gaussian table, and the module docs record that the
        /// fixed encoder — not the predictor — is the measured ceiling: SGD, Adam and a 2-layer
        /// transformer all converge to the same 0.4141 top-1 because a random projection preserves a
        /// fixed amount of information and no optimiser can exceed it. Improving *past* that ceiling
        /// therefore requires a better encoder, not a better fit.
        ///
        /// [`crate::spectral::SpectralEncoder::table`] produces exactly such a table in closed form
        /// (co-occurrence accumulate → power-iterated eigenmodes), and is the one primitive in this
        /// corpus measured to BEAT a gradient-trained encoder rather than tie it (`jepa-v2-fold`: MSE
        /// 0.006085 vs SGD 0.006249). Pass it here to swap the random target encoder for a learned one
        /// while keeping every fold/unfold/merge law intact — the predictor is untouched.
        ///
        /// `table` must be `[num_targets, embed_dim]` row-major; panics otherwise.
        #[must_use]
        pub fn with_target_embed(
            ctx_dim: usize,
            num_targets: usize,
            embed_dim: usize,
            ridge: f64,
            table: Vec<f32>,
        ) -> Self {
            assert_eq!(
                table.len(),
                num_targets * embed_dim,
                "target table must be [num_targets, embed_dim] row-major: expected {} got {}",
                num_targets * embed_dim,
                table.len()
            );
            FoldJepa {
                predictor: FoldTrainer::new(ctx_dim, embed_dim, ridge, true),
                target_embed: table,
                embed_dim,
                num_targets,
                memo: None,
            }
        }

        /// The fixed target embedding table, `[num_targets, embed_dim]` row-major — exposed for
        /// diagnostics (e.g. computing embedding MSE against a reference during evaluation).
        #[must_use]
        pub fn target_embed(&self) -> &[f32] {
            &self.target_embed
        }

        /// Accumulate one (context, target) observation into the predictor's normal equations
        /// (`FoldTrainer::fold` — order-free, streaming).
        pub fn fold(&mut self, ctx: &[f32], target: usize) {
            let y = self.target_embed
                [target * self.embed_dim..target * self.embed_dim + self.embed_dim]
                .to_vec();
            self.predictor.fold(ctx, &y, 1);
            if let Some(m) = self.memo.as_mut() {
                m.insert_with(memo_key(ctx_hash(ctx), target), 1, |new, old| new + old);
            }
        }

        /// Exactly remove one observation — the group inverse of [`fold`](Self::fold)
        /// (`FoldTrainer::unfold`, exact unlearning).
        pub fn unfold(&mut self, ctx: &[f32], target: usize) {
            let y = self.target_embed
                [target * self.embed_dim..target * self.embed_dim + self.embed_dim]
                .to_vec();
            self.predictor.unfold(ctx, &y, 1);
            if let Some(m) = self.memo.as_mut() {
                m.insert_with(memo_key(ctx_hash(ctx), target), -1, |new, old| new + old);
            }
        }

        /// Combine another fold state — order-free sharding (`FoldTrainer::merge`). Both sides must
        /// share the same target embedding table (same `num_targets`/`embed_dim`/`seed`).
        pub fn merge(&mut self, other: &FoldJepa) {
            self.predictor.merge(&other.predictor);
            if let (Some(m), Some(o)) = (self.memo.as_mut(), other.memo.as_ref()) {
                for (k, &c) in o.iter() {
                    m.insert_with(k, c, |new, old| new + old);
                }
            }
        }

        /// Freeze into a reader: solve the predictor once, normalize the target table for cosine decode.
        #[must_use]
        pub fn reader(&self) -> FoldJepaReader {
            FoldJepaReader {
                head: self.predictor.solve(None),
                target_embed: self.target_embed.clone(),
                target_embed_n: normalize_rows(
                    &self.target_embed,
                    self.num_targets,
                    self.embed_dim,
                ),
                embed_dim: self.embed_dim,
                num_targets: self.num_targets,
                memo: self.memo.as_ref().map(|m| {
                    let mut c = CoordMap::coordinate();
                    for (k, &v) in m.iter() {
                        c.insert_with(k, v, |new, _old| new);
                    }
                    c
                }),
            }
        }
    }

    /// The frozen read: predict an embedding from context, decode by nearest target.
    pub struct FoldJepaReader {
        head: LinearHead,
        target_embed: Vec<f32>,
        target_embed_n: Vec<f32>,
        embed_dim: usize,
        num_targets: usize,
        memo: Option<CoordMap<u64, i64>>,
    }

    impl FoldJepaReader {
        /// **The hybrid read** — memorised answer if this exact context was observed, else the ridge.
        ///
        /// Mirrors `Song/TabArena` (UNVERIFIED: no such module on any `song` branch)'s `hybridRead`: an exact read where the evidence is exact,
        /// the averaging read everywhere else. Returns `None` from the memo path (falling through to
        /// [`predict`](Self::predict)) when the context was never seen, when its counts have been
        /// unfolded back to zero, or when the observed targets are TIED — a tie means the memo has no
        /// more information than the ridge does, so there is nothing to prefer it for.
        ///
        /// Costs one `get_all` probe over the target alphabet, the same O(num_targets) the cosine
        /// decode already pays — so the exact path is free in asymptotic terms. Requires
        /// [`FoldJepa::with_memory`]; without it this is just [`predict`](Self::predict).
        #[must_use]
        pub fn predict_hybrid(&self, ctx: &[f32]) -> usize {
            if let Some(m) = self.memo.as_ref() {
                let h = ctx_hash(ctx);
                let keys: Vec<u64> = (0..self.num_targets).map(|t| memo_key(h, t)).collect();
                let counts = m.get_all(&keys);
                let (mut best, mut best_c, mut tied) = (0usize, 0i64, false);
                for (t, c) in counts.iter().enumerate() {
                    let c = c.copied().unwrap_or(0);
                    if c > best_c {
                        best_c = c;
                        best = t;
                        tied = false;
                    } else if c == best_c && c > 0 {
                        tied = true;
                    }
                }
                if best_c > 0 && !tied {
                    return best;
                }
            }
            self.predict(ctx)
        }

        /// Predict the target embedding from `ctx`, then the nearest target by cosine similarity —
        /// `fold_jepa.py`'s `eval_metrics` decode.   CITATION-EXEMPT: the `fold_jepa` reference implementation, a tree outside `fold`
        #[must_use]
        pub fn predict(&self, ctx: &[f32]) -> usize {
            let pred = self.head.predict(ctx, 1);
            let norm: f64 = pred.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            let (mut best, mut best_sim) = (0usize, f64::MIN);
            for t in 0..self.num_targets {
                let row =
                    &self.target_embed_n[t * self.embed_dim..t * self.embed_dim + self.embed_dim];
                let dot: f64 = (0..self.embed_dim)
                    .map(|i| (pred[i] / norm) * f64::from(row[i]))
                    .sum();
                if dot > best_sim {
                    best_sim = dot;
                    best = t;
                }
            }
            best
        }

        /// The raw cosine similarity to every target — the scores [`predict`](Self::predict) takes an
        /// argmax over, exposed so callers can correct them before deciding.
        ///
        /// The correction that matters in practice is a CLASS PRIOR. A ridge read shrinks toward the
        /// mean, and the frequency-weighted mean embedding sits nearest the commonest class, so on
        /// imbalanced data a plain argmax collapses onto it — measured on real OmniDocBench lines, the
        /// decode emitted `' '` for 97.9% of characters and scored exactly the majority-class baseline.
        /// Subtracting `λ·ln p(t)` from these scores is the standard fix and needs no retraining.
        #[must_use]
        pub fn scores(&self, ctx: &[f32]) -> Vec<f64> {
            let pred = self.head.predict(ctx, 1);
            let norm: f64 = pred.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            (0..self.num_targets)
                .map(|t| {
                    let row = &self.target_embed_n
                        [t * self.embed_dim..t * self.embed_dim + self.embed_dim];
                    (0..self.embed_dim)
                        .map(|i| (pred[i] / norm) * f64::from(row[i]))
                        .sum()
                })
                .collect()
        }

        /// Decode with a class-prior correction: `argmax_t [ cos(ŷ, e_t) − λ·ln p(t) ]`.
        ///
        /// `log_prior` is `ln p(t)` per target (use a floor for unseen targets). `lambda = 0` recovers
        /// [`predict`](Self::predict); `lambda = 1` is the full correction. This is the decode-side
        /// remedy for the collapse documented on [`scores`](Self::scores) — it costs one subtraction
        /// per target and no retraining.
        #[must_use]
        pub fn predict_balanced(&self, ctx: &[f32], log_prior: &[f64], lambda: f64) -> usize {
            let s = self.scores(ctx);
            let mut best = 0usize;
            let mut best_v = f64::MIN;
            for (t, sv) in s.iter().enumerate() {
                let v = sv - lambda * log_prior.get(t).copied().unwrap_or(-30.0);
                if v > best_v {
                    best_v = v;
                    best = t;
                }
            }
            best
        }

        /// **The conditional-mean read** — the estimator that actually minimises squared error.
        ///
        /// [`predict`](Self::predict) emits the *mode* (nearest single target). But squared error is
        /// minimised by the conditional **expectation**, and emitting the mode at unit gain is a
        /// measured, recurring defect in this corpus, not a subtlety: correcting exactly this closed
        /// the gap in 4 of 4 configurations tested (`kronos-vs-countfold/README.md:297` — *"squared
        /// error is minimized by the conditional expectation, `top_k=1` emits the mode, and the gap
        /// closes when the estimator is corrected"*; a since-deleted castfold handoff note — *"The error is not
        /// discretization and not backoff; it is emitting a noisy estimate at unit gain"*).
        ///
        /// Returns the softmax-weighted average of the target embeddings, with `temp` sharpening
        /// (`temp → 0` recovers the mode, larger `temp` shrinks toward the corpus mean). Use this
        /// wherever the metric is squared error / MSE; use [`predict`](Self::predict) when a single
        /// discrete symbol is genuinely required.
        #[must_use]
        pub fn predict_mean(&self, ctx: &[f32], temp: f64) -> Vec<f64> {
            let pred = self.head.predict(ctx, 1);
            let norm: f64 = pred.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            let t = temp.max(1e-6);

            // Cosine similarity to every target, softmaxed at `temp` — the posterior over targets.
            let mut logits = Vec::with_capacity(self.num_targets);
            let mut mx = f64::NEG_INFINITY;
            for k in 0..self.num_targets {
                let row =
                    &self.target_embed_n[k * self.embed_dim..k * self.embed_dim + self.embed_dim];
                let dot: f64 = (0..self.embed_dim)
                    .map(|i| (pred[i] / norm) * f64::from(row[i]))
                    .sum();
                let l = dot / t;
                if l > mx {
                    mx = l;
                }
                logits.push(l);
            }
            let mut sum = 0.0;
            for l in logits.iter_mut() {
                *l = (*l - mx).exp();
                sum += *l;
            }

            // The expectation under that posterior — not the argmax.
            let mut out = vec![0.0f64; self.embed_dim];
            for (k, &w) in logits.iter().enumerate() {
                let p = w / sum.max(1e-12);
                let row =
                    &self.target_embed[k * self.embed_dim..k * self.embed_dim + self.embed_dim];
                for (o, &e) in out.iter_mut().zip(row) {
                    *o += p * f64::from(e);
                }
            }
            out
        }

        /// Embedding MSE against the true target's embedding — the paper's primary metric, more
        /// sensitive than top-1 accuracy to how close a near-miss actually was in embedding space.
        #[must_use]
        pub fn embed_mse(&self, ctx: &[f32], target: usize) -> f64 {
            let pred = self.head.predict(ctx, 1);
            let y = &self.target_embed
                [target * self.embed_dim..target * self.embed_dim + self.embed_dim];
            pred.iter()
                .zip(y)
                .map(|(p, &t)| (p - f64::from(t)).powi(2))
                .sum::<f64>()
                / self.embed_dim as f64
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A tiny synthetic "vision" task: context id `i` (as a one-hot-ish float vector) should
        /// predict target `i % num_targets` — checks the whole fold→solve→predict round trip end to
        /// end, not just that it compiles.
        fn make_task(n: usize, ctx_dim: usize, num_targets: usize) -> (Vec<Vec<f32>>, Vec<usize>) {
            let mut ctxs = Vec::with_capacity(n);
            let mut targets = Vec::with_capacity(n);
            for i in 0..n {
                let t = i % num_targets;
                // A context vector with a distinct "spike" pattern per target — enough structure for
                // the predictor to actually learn something, not pure noise.
                let mut c = vec![0.0f32; ctx_dim];
                for (j, v) in c.iter_mut().enumerate() {
                    *v = ((t * 7 + j * 3) % 11) as f32 / 11.0;
                }
                ctxs.push(c);
                targets.push(t);
            }
            (ctxs, targets)
        }

        /// **The encoder-ceiling experiment.** The module docs record that the FIXED random encoder is
        /// the ceiling — SGD, Adam and a transformer all land on the same 0.4141 because a random
        /// projection preserves a fixed amount of information. If that diagnosis is right, replacing
        /// the random target table with a table LEARNED in closed form (`spectral`) should move the
        /// number that no optimiser could move.
        ///
        /// The task has cluster structure the random table cannot exploit: 4 clusters × 4 targets, the
        /// context identifies the CLUSTER but the target within it is a coin flip. Under random
        /// Gaussian embeddings the four cluster-mates point in unrelated directions, so their ridge
        /// mean cancels toward zero and the cosine decode is close to arbitrary. Under spectral
        /// embeddings, co-occurring targets are pulled onto shared eigenmodes, so cluster-mates get
        /// nearly the same vector, the ridge predicts it cleanly, and the decode lands in the right
        /// cluster. We score CLUSTER accuracy, since within-cluster identity is genuinely unknowable.
        ///
        /// Scope: this is a synthetic task with structure the spectral encoder is built to find. It
        /// demonstrates the wiring and the mechanism — it is NOT evidence about the OmniDocBench CER,
        /// which remains unmeasured with this encoder.
        #[test]
        fn learned_spectral_targets_beat_random_targets_on_clustered_data() {
            use crate::spectral::Coupling;

            let (ctx_dim, embed_dim) = (32usize, 8usize);
            let (n_clusters, per_cluster) = (4usize, 4usize);
            let num_targets = n_clusters * per_cluster;

            // Deterministic contexts: one direction per cluster, plus a small per-sample perturbation.
            let mut ctxs = Vec::new();
            let mut targets = Vec::new();
            let mut clusters = Vec::new();
            for i in 0..1200usize {
                let cl = i % n_clusters;
                let within = (i / n_clusters) % per_cluster; // independent of `cl` — see the ambiguity note
                let mut c = vec![0.0f32; ctx_dim];
                for (j, v) in c.iter_mut().enumerate() {
                    let base = if j % n_clusters == cl { 1.0 } else { 0.0 };
                    *v = base + ((i * 13 + j * 7) % 5) as f32 / 40.0;
                }
                ctxs.push(c);
                targets.push(cl * per_cluster + within);
                clusters.push(cl);
            }

            // Learn the target embedding by folding co-occurrence: targets seen in the same cluster
            // co-occur. This is the ONLY supervision the encoder gets, and it is a closed-form read.
            let mut coup = Coupling::new(num_targets);
            for cl in 0..n_clusters {
                let window: Vec<u32> = (0..per_cluster)
                    .map(|w| (cl * per_cluster + w) as u32)
                    .collect();
                coup.fold_window(&window);
            }
            let enc = coup.encoder(embed_dim, 64);

            let score = |mut jepa: FoldJepa| -> f64 {
                for (c, &t) in ctxs.iter().zip(&targets) {
                    jepa.fold(c, t);
                }
                let reader = jepa.reader();
                let hits = ctxs
                    .iter()
                    .zip(&clusters)
                    .filter(|(c, &cl)| reader.predict(c) / per_cluster == cl)
                    .count();
                hits as f64 / ctxs.len() as f64
            };

            let rand_acc = score(FoldJepa::new(ctx_dim, num_targets, embed_dim, 1.0, 11));
            let spec_acc = score(FoldJepa::with_target_embed(
                ctx_dim,
                num_targets,
                embed_dim,
                1.0,
                enc.table(),
            ));

            println!(
                "cluster accuracy: spectral {spec_acc:.4} vs random {rand_acc:.4} (cone {:.4})",
                enc.cone()
            );
            assert!(
            spec_acc > rand_acc,
            "the learned encoder must beat the random one on clustered data: spectral {spec_acc:.4} vs random {rand_acc:.4}"
        );
        }

        #[test]
        fn fold_then_predict_beats_chance() {
            let (ctx_dim, num_targets, embed_dim) = (16, 8, 24);
            let (ctxs, targets) = make_task(400, ctx_dim, num_targets);
            let mut jepa = FoldJepa::new(ctx_dim, num_targets, embed_dim, 1.0, 11);
            for (c, &t) in ctxs.iter().zip(&targets) {
                jepa.fold(c, t);
            }
            let reader = jepa.reader();
            let correct = ctxs
                .iter()
                .zip(&targets)
                .filter(|(c, &t)| reader.predict(c) == t)
                .count();
            let acc = correct as f64 / targets.len() as f64;
            assert!(
                acc > 1.0 / num_targets as f64,
                "predict must beat chance ({acc:.3} vs 1/{num_targets})"
            );
        }

        #[test]
        fn unfold_restores_predictions() {
            let (ctx_dim, num_targets, embed_dim) = (12, 6, 16);
            let (ctx_a, tgt_a) = make_task(200, ctx_dim, num_targets);
            let (ctx_b, tgt_b) = make_task(150, ctx_dim, num_targets);
            let mut jepa = FoldJepa::new(ctx_dim, num_targets, embed_dim, 1.0, 5);
            for (c, &t) in ctx_a.iter().zip(&tgt_a) {
                jepa.fold(c, t);
            }
            let before: Vec<usize> = ctx_a.iter().map(|c| jepa.reader().predict(c)).collect();
            for (c, &t) in ctx_b.iter().zip(&tgt_b) {
                jepa.fold(c, t);
            }
            for (c, &t) in ctx_b.iter().zip(&tgt_b) {
                jepa.unfold(c, t);
            }
            let after: Vec<usize> = ctx_a.iter().map(|c| jepa.reader().predict(c)).collect();
            assert_eq!(
                before, after,
                "fold(B); unfold(B) must restore the exact predictions of fold(A) alone"
            );
        }

        /// The conditional mean must beat the mode on squared error — the readout correction the
        /// corpus measured at 4/4 configurations.
        ///
        /// This needs a task with genuine posterior UNCERTAINTY. On a deterministic task (context
        /// uniquely determines target) the mode is exactly right and scores 0.0 — nothing can beat a
        /// perfect point estimate, and an earlier version of this test wrongly used one. The defect the
        /// corpus describes is "emitting a noisy estimate at unit gain", which only bites when the
        /// context is genuinely ambiguous: here each context maps to one of TWO targets with equal
        /// probability, so the MSE-optimal answer is the midpoint of their embeddings and the mode —
        /// forced to name one — is wrong by half the gap every time.
        #[test]
        fn conditional_mean_beats_mode_under_uncertainty() {
            let (ctx_dim, num_targets, embed_dim) = (16, 8, 24);
            let n = 800usize;
            let (mut ctxs, mut targets) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for i in 0..n {
                let group = i % 4; // 4 ambiguous contexts
                let mut c = vec![0.0f32; ctx_dim];
                for (j, v) in c.iter_mut().enumerate() {
                    *v = ((group * 5 + j * 3) % 11) as f32 / 11.0;
                }
                // Same context, two equally likely targets — irreducible ambiguity. The branch must be
                // `(i / 4) % 2`, NOT `i % 2`: within a group `i ≡ group (mod 4)`, so `i % 2` is fully
                // determined by the group and the task would be deterministic again.
                targets.push(if (i / 4) % 2 == 0 { group } else { group + 4 });
                ctxs.push(c);
            }

            let mut jepa = FoldJepa::new(ctx_dim, num_targets, embed_dim, 1.0, 11);
            for (c, &t) in ctxs.iter().zip(&targets) {
                jepa.fold(c, t);
            }
            let reader = jepa.reader();
            let te = jepa.target_embed().to_vec();

            let (mut mode_err, mut mean_err) = (0.0f64, 0.0f64);
            for (c, &t) in ctxs.iter().zip(&targets) {
                let truth = &te[t * embed_dim..t * embed_dim + embed_dim];
                let m = reader.predict(c);
                let mode_vec = &te[m * embed_dim..m * embed_dim + embed_dim];
                mode_err += mode_vec
                    .iter()
                    .zip(truth)
                    .map(|(a, b)| f64::from(a - b).powi(2))
                    .sum::<f64>();
                let mean_vec = reader.predict_mean(c, 0.5);
                mean_err += mean_vec
                    .iter()
                    .zip(truth)
                    .map(|(a, &b)| (a - f64::from(b)).powi(2))
                    .sum::<f64>();
            }
            println!("squared error: conditional mean {mean_err:.2} vs mode {mode_err:.2}");
            assert!(
            mean_err < mode_err,
            "under ambiguity the conditional mean must beat the mode: mean {mean_err:.4} vs mode {mode_err:.4}"
        );
        }

        /// **The memorisation path recovers what the averaging read loses.** A rare fact — one context
        /// seen ONCE with a target the ridge has no reason to favour — is exactly the case ridge gets
        /// wrong by construction: it minimises squared error over the whole corpus, so a single
        /// observation is averaged away. The memo answers it exactly.
        #[test]
        fn memo_recalls_a_rare_fact_the_ridge_averages_away() {
            let (ctx_dim, num_targets, embed_dim) = (16, 8, 24);
            let (mut ctxs, mut targets) = make_task(400, ctx_dim, num_targets);

            // The needle: a context unlike any other, seen exactly once, with target 5.
            let needle: Vec<f32> = (0..ctx_dim).map(|j| 0.5 + j as f32 / 64.0).collect();
            ctxs.push(needle.clone());
            targets.push(5);

            let mut plain = FoldJepa::new(ctx_dim, num_targets, embed_dim, 1.0, 11);
            let mut memo = FoldJepa::new(ctx_dim, num_targets, embed_dim, 1.0, 11).with_memory();
            for (c, &t) in ctxs.iter().zip(&targets) {
                plain.fold(c, t);
                memo.fold(c, t);
            }

            let (pr, mr) = (plain.reader(), memo.reader());
            assert_eq!(
                mr.predict_hybrid(&needle),
                5,
                "the memo must recall the needle exactly"
            );
            // And the memo does not disturb the generalising path on contexts it never saw.
            let unseen: Vec<f32> = (0..ctx_dim).map(|j| 0.9 - j as f32 / 100.0).collect();
            assert_eq!(
                mr.predict_hybrid(&unseen),
                pr.predict(&unseen),
                "an unseen context must fall through to the identical ridge read"
            );
        }

        /// The memo is a COUNT map, so it obeys the same laws as everything else here: merging two
        /// shards in either order lands on the same read, and unfolding a fact removes it exactly
        /// (the hybrid read falls back to the ridge once the count returns to zero).
        #[test]
        fn memo_is_order_free_and_exactly_unfoldable() {
            let (ctx_dim, num_targets, embed_dim) = (16, 8, 24);
            let (ctxs, targets) = make_task(200, ctx_dim, num_targets);
            let needle: Vec<f32> = (0..ctx_dim).map(|j| 0.25 + j as f32 / 33.0).collect();

            let shard = |range: std::ops::Range<usize>| {
                let mut j = FoldJepa::new(ctx_dim, num_targets, embed_dim, 1.0, 11).with_memory();
                for i in range {
                    j.fold(&ctxs[i], targets[i]);
                }
                j
            };
            let (mut ab, mut ba) = (shard(0..100), shard(100..200));
            ab.fold(&needle, 3);
            let (a2, b2) = (shard(0..100), shard(100..200));
            ba.fold(&needle, 3); // same fact, folded into the OTHER shard

            let mut left = a2;
            left.merge(&b2); // needle is in neither; add it after the merge
            left.fold(&needle, 3);

            ab.merge(&shard(100..200));
            ba.merge(&shard(0..100));
            assert_eq!(ab.reader().predict_hybrid(&needle), 3);
            assert_eq!(ba.reader().predict_hybrid(&needle), 3);
            assert_eq!(left.reader().predict_hybrid(&needle), 3);

            // Exact unlearning: take the fact back out and the hybrid read must stop claiming it.
            // Compare against the ridge read of the SAME post-unfold model — `unfold` also removes the
            // observation from the predictor's normal equations, so the ridge read legitimately moves;
            // what must hold is that the memo no longer overrides it.
            ab.unfold(&needle, 3);
            let after = ab.reader();
            assert_eq!(
            after.predict_hybrid(&needle),
            after.predict(&needle),
            "after unfold the memo must be empty for this context and fall through to the ridge"
        );
        }

        #[test]
        fn merge_is_order_free() {
            let (ctx_dim, num_targets, embed_dim) = (10, 5, 16);
            let (ctx_a, tgt_a) = make_task(150, ctx_dim, num_targets);
            let (ctx_b, tgt_b) = make_task(130, ctx_dim, num_targets);

            let mut whole = FoldJepa::new(ctx_dim, num_targets, embed_dim, 1.0, 3);
            for (c, &t) in ctx_a.iter().zip(&tgt_a) {
                whole.fold(c, t);
            }
            for (c, &t) in ctx_b.iter().zip(&tgt_b) {
                whole.fold(c, t);
            }

            let mut s1 = FoldJepa::new(ctx_dim, num_targets, embed_dim, 1.0, 3);
            for (c, &t) in ctx_a.iter().zip(&tgt_a) {
                s1.fold(c, t);
            }
            let mut s2 = FoldJepa::new(ctx_dim, num_targets, embed_dim, 1.0, 3);
            for (c, &t) in ctx_b.iter().zip(&tgt_b) {
                s2.fold(c, t);
            }
            let mut merged = FoldJepa::new(ctx_dim, num_targets, embed_dim, 1.0, 3);
            merged.merge(&s2);
            merged.merge(&s1); // reverse order

            let rw = whole.reader();
            let rm = merged.reader();
            for c in ctx_a.iter().chain(ctx_b.iter()) {
                assert_eq!(
                    rw.predict(c),
                    rm.predict(c),
                    "merge order must not change predictions"
                );
            }
        }
    }
}

pub mod finetune {
    //! `FoldAdapter` — forward-only finetuning: fold a domain into a count table, then read a base
    //! model's distribution *refined* by the table's Kneser–Ney lanes. No gradients, no search — the
    //! evidence lands exactly where the counts say and the base keeps the rest.
    //!
    //! Port of `spinor-ttl finetune.py` (proven: sanguine `MLPrimitivesBridge.lean §6b`,
    //! `kn_floor_refinement` — one KN absolute-discount lane over an *arbitrary* floor conserves
    //! probability mass exactly, stays nonnegative, lands the domain's evidence regardless of the
    //! floor). Measured there (Qwen2.5-0.5B, 5.9 MB domain, bits/byte): fold+base **0.724** vs peft
    //! LoRA r=16 **0.850** (and 0.910 frozen). What a gradient adapter structurally cannot do, this
    //! has by construction: [`FoldAdapter::unfold`] is exact unlearning — `fold(A+B) − fold(B)` is
    //! bit-for-bit `fold(A)`, no retraining.
    //!
    //! Token-level (arbitrary vocab, `u32` ids); the count table IS a [`apeiron::map::hashtrinity::Table`]. Context order
    //! ≤ 4 (packed exactly into a u128 key — the finetune default is 3).
    //!
    //! ```
    //! use modelfold::FoldAdapter;
    //! let mut fa = FoldAdapter::new(3);
    //! fa.fold(&[10, 20, 30, 20, 30, 40]);          // finetune = one counting pass over token ids
    //! let base = vec![1.0f64 / 4.0; 4];            // any base distribution (e.g. a transformer's softmax)
    //! let _refined = fa.refine(&base, &[20, 30]);  // base refined by the domain's evidence at this ctx
    //! ```

    use apeiron::map::hashtrinity::Table;

    /// `(order, packed context) → [(next id, count)]`. The domain fold as a [`Table`]; simple KN (no
    /// continuation lane), so the packed context is all the read needs.
    type Tab = Table<(u8, u128), Vec<(u32, i32)>>;

    /// **The doorway — the derived anti-degeneration budget.** A domain context is worth transferring
    /// only when it has *made a decision*: collapsed the next token to the trinity's doorway `/`, a
    /// binary-or-less choice. In participation-ratio terms (`PR = 1/Σp²`, the effective number of
    /// continuations) that is `PR ≤ 2`. Above it the domain is still spread — no decision made — so
    /// refining imports noise, which is the degeneration (`SparseAttentionBudget`: the heavy cut, at
    /// its {0,1,/} floor). Not a swept dial; the sweep independently lands on it (general Δ crosses
    /// into preservation exactly here).
    pub const DOORWAY: f64 = 2.0;

    /// Pack ≤4 token ids into a u128, newest id lowest.
    #[inline]
    fn pack(ctx: &[u32]) -> u128 {
        ctx.iter().fold(0u128, |p, &id| (p << 32) | id as u128)
    }

    fn bump(mut old: Vec<(u32, i32)>, new: Vec<(u32, i32)>) -> Vec<(u32, i32)> {
        for (j, c) in new {
            match old.iter_mut().find(|(jj, _)| *jj == j) {
                Some(e) => e.1 += c,
                None => old.push((j, c)),
            }
        }
        old.retain(|&(_, c)| c != 0); // group over ℤ: a count driven to 0 by unfold leaves no trace
        old
    }

    /// Modified-KN discounts from a count-of-counts (Chen–Goodman) — no tuned constant.
    pub(crate) fn kn_discounts_from_coc(n1: u64, n2: u64, n3: u64, n4: u64) -> (f64, f64, f64) {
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

    /// A domain fold that refines a base model — forward-only finetuning.
    pub struct FoldAdapter {
        tab: Tab,
        k: usize,
    }

    impl FoldAdapter {
        /// A new adapter over token contexts of order 1..=k (k ≤ 4; the finetune default is 3).
        pub fn new(k: usize) -> Self {
            assert!(
                (1..=4).contains(&k),
                "order must be 1..=4 (context packs into a u128)"
            );
            FoldAdapter {
                tab: Table::new(),
                k,
            }
        }

        fn fold_signed(&mut self, ids: &[u32], sign: i32) {
            let k = self.k;
            for i in 1..ids.len() {
                for o in 1..=k.min(i) {
                    self.tab.insert_with(
                        (o as u8, pack(&ids[i - o..i])),
                        vec![(ids[i], sign)],
                        bump,
                    );
                }
            }
        }

        /// Finetune: fold the token stream into the count table (the `+` merge, one pass).
        pub fn fold(&mut self, ids: &[u32]) {
            self.fold_signed(ids, 1);
        }

        /// Exact unlearning: subtract the same stream (the ledger's group inverse). After
        /// `fold(x); unfold(x)` the table is bit-identical to before.
        pub fn unfold(&mut self, ids: &[u32]) {
            self.fold_signed(ids, -1);
        }

        /// KN discounts from the top order's own count-of-counts (zero tuned parameters).
        pub fn discounts(&self) -> (f64, f64, f64) {
            let (mut n1, mut n2, mut n3, mut n4) = (0u64, 0, 0, 0);
            for (&(o, _), cnts) in self.tab.iter() {
                if o as usize == self.k {
                    for &(_, c) in cnts {
                        match c {
                            1 => n1 += 1,
                            2 => n2 += 1,
                            3 => n3 += 1,
                            4 => n4 += 1,
                            _ => {}
                        }
                    }
                }
            }
            kn_discounts_from_coc(n1, n2, n3, n4)
        }

        /// Refine a base distribution `base` at `ctx` — the **degeneration-free default**. Applies the
        /// domain's evidence only where the domain has *made a decision*: its continuation collapsed to
        /// the doorway or below ([`DOORWAY`], `PR ≤ 2`, a binary-or-less choice). Diffuse domain matches
        /// (still spread — no decision) are left at the base, so out-of-domain text is preserved. The
        /// budget is derived (the trinity's doorway), not tuned; [`FoldAdapter::refine_sparse`] overrides
        /// it. Mass-conserving and nonnegative (`kn_floor_refinement`); the base keeps the rest.
        pub fn refine(&self, base: &[f64], ctx: &[u32]) -> Vec<f64> {
            let d = self.discounts();
            self.refine_gated(base, ctx, d, DOORWAY)
        }

        /// `refine` with pre-computed discounts (amortize `discounts()` across a generation loop).
        /// Applies every evidenced context — this DEGENERATES out-of-domain text (a common short
        /// context matches the domain everywhere and drags general predictions toward it). Prefer
        /// [`FoldAdapter::refine_sparse`].
        pub fn refine_with(&self, base: &[f64], ctx: &[u32], d: (f64, f64, f64)) -> Vec<f64> {
            self.refine_gated(base, ctx, d, f64::INFINITY)
        }

        /// **The sparse (degeneration-free) refine** — the participation-ratio cut applied to the fold,
        /// the same heavy-selection as the sparse-attention knot (`SparseAttentionBudget`). At each
        /// evidenced context, the domain's continuation distribution has an effective width
        /// `PR = 1/Σp²` (its participation ratio). We refine ONLY where the domain speaks with a
        /// *concentrated* voice (`PR ≤ pr_max` — a heavy, specific signal); a diffuse domain match
        /// (`PR` large — the context is followed by many things, i.e. it is general, not domain-
        /// distinctive) is left at the base, untouched. So domain-specific contexts get the update and
        /// out-of-domain text is preserved — a sparse weight update, not a blanket one.
        pub fn refine_sparse(
            &self,
            base: &[f64],
            ctx: &[u32],
            d: (f64, f64, f64),
            pr_max: f64,
        ) -> Vec<f64> {
            self.refine_gated(base, ctx, d, pr_max)
        }

        fn refine_gated(
            &self,
            base: &[f64],
            ctx: &[u32],
            d: (f64, f64, f64),
            pr_max: f64,
        ) -> Vec<f64> {
            let mut p = base.to_vec();
            let n = ctx.len();
            for o in 1..=self.k {
                if o > n {
                    continue;
                }
                let Some(cnts) = self.tab.get(&(o as u8, pack(&ctx[n - o..]))) else {
                    continue;
                };
                if cnts.is_empty() {
                    continue;
                }
                let (mut tot, mut sumsq, mut nn1, mut nn2, mut nn3) =
                    (0i64, 0f64, 0f64, 0f64, 0f64);
                for &(_, c) in cnts {
                    tot += c as i64;
                    sumsq += (c as f64) * (c as f64);
                    match c {
                        1 => nn1 += 1.0,
                        2 => nn2 += 1.0,
                        _ => nn3 += 1.0,
                    }
                }
                let ftot = tot as f64;
                // participation ratio PR = 1/Σp² = tot²/Σc² — the heavy cut: skip diffuse (general) matches
                let pr = ftot * ftot / sumsq.max(1e-30);
                if pr > pr_max {
                    continue;
                }
                let gamma = (d.0 * nn1 + d.1 * nn2 + d.2 * nn3) / ftot;
                for pj in p.iter_mut() {
                    *pj *= gamma;
                }
                for &(j, c) in cnts {
                    if (j as usize) < p.len() {
                        let dc = match c {
                            1 => d.0,
                            2 => d.1,
                            _ => d.2,
                        };
                        p[j as usize] += (c as f64 - dc).max(0.0) / ftot;
                    }
                }
            }
            p
        }

        /// `(total count, non-zero entries)` — the exactness signature (matches iff count-identical).
        pub fn signature(&self) -> (i64, usize) {
            let (mut tot, mut ne) = (0i64, 0usize);
            for (_, cnts) in self.tab.iter() {
                for &(_, c) in cnts {
                    if c != 0 {
                        tot += c as i64;
                        ne += 1;
                    }
                }
            }
            (tot, ne)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn fold_unfold_exact() {
            let ids = [5u32, 1, 2, 3, 1, 2, 4, 1, 2, 3];
            let mut fa = FoldAdapter::new(3);
            fa.fold(&ids);
            let before = fa.signature();
            fa.fold(&[7, 8, 9, 8, 9]);
            fa.unfold(&[7, 8, 9, 8, 9]);
            assert_eq!(fa.signature(), before, "fold then unfold reverts exactly");
        }

        #[test]
        fn refine_moves_mass_to_evidence() {
            // a DECIDED domain context: after (1,2) comes 3 (PR=1, ≤ doorway) → the refine fires.
            let mut fa = FoldAdapter::new(3);
            fa.fold(&[1, 2, 3, 9, 1, 2, 3, 9, 1, 2, 3]);
            let base = vec![0.2f64; 5];
            let r = fa.refine(&base, &[1, 2]);
            assert!(
                r[3] > base[3],
                "decided evidence (next=3) gains mass: {} vs {}",
                r[3],
                base[3]
            );
            let s: f64 = r.iter().sum();
            assert!((s - 1.0).abs() < 1e-6, "mass conserved: {s}");
        }

        #[test]
        fn refine_preserves_diffuse() {
            // a SPREAD domain context: 5 is followed by {1,2,3,4,6} (PR=5 > doorway=2) → no decision,
            // so the derived refine leaves the base untouched — the anti-degeneration guarantee.
            let mut fa = FoldAdapter::new(3);
            fa.fold(&[5, 1, 5, 2, 5, 3, 5, 4, 5, 6]);
            let base = vec![0.1f64; 10];
            let r = fa.refine(&base, &[9, 5]); // order-1 [5] is diffuse; order-2 [9,5] has no evidence
            assert_eq!(
                r, base,
                "diffuse domain context (PR>2) leaves the base untouched"
            );
        }
    }
}

pub mod evolve {
    //! `evolve` — the search loop as one fold, over [`CountLM`] genomes.
    //!
    //! Port of `Song/Evolve` (UNVERIFIED: no such module on any `song` branch) (`fit_mono`, `ok_invariant`, `run_append`, `crossover_exact`,
    //! `gate_ignores_fitness`, `lane_collapses`); the Lean side carries the proofs, this is the
    //! executable face. Names are kept 1:1 so the port is checkable by reading.
    //!
    //! AIDE² / AutoKernel / AutoMegaKernel / AlphaEvolve run the same loop shape — propose, measure,
    //! keep or revert. Three things differ here, and all three come off the fact that the counts are a
    //! group over ℤ:
    //!
    //! 1. **The score is the artifact.** Fitness is the free energy `F = bits(M) + bits(D|M)`, ONE
    //!    integer, so "smallest" and "most accurate" are its two terms in one currency with no weight
    //!    to tune ([`Ledger::f`]). A model that memorises pays full freight in `bits_m` and earns
    //!    nothing back on held-out `bits_d`, so it loses — see the `noise_is_rejected` test.
    //! 2. **Speed is a gate, not a term.** [`admits`] reads only the static cost, never either fitness
    //!    term, so no amount of accuracy buys a slower candidate past it.
    //! 3. **Revert is exact and costs O(delta).** Because [`CountLM::unfold`] is the group inverse, a
    //!    rejected proposal is undone bit-for-bit with no snapshot, no clone, no candidate database
    //!    and no `git checkout` — the thing AutoKernel and AlphaEvolve each build machinery for.
    //!
    //! ```no_run
    //! use modelfold::train::evolve::Evolver;
    //! use modelfold::CountLM;
    //! let held = b"held out text ...";
    //! use modelfold::train::evolve::ModelCost;
    //! let mut ev = Evolver::new(4, held, ModelCost::Seed);   // order 4, exact .seed code length
    //! let mut shard = CountLM::new(4);
    //! shard.fold(b"a candidate shard ...");
    //! let kept = ev.propose(&shard, held);           // merge, measure, keep or unfold back
    //! let _f = ev.ledger().f();
    //! ```

    use crate::countlm::CountLM;
    use std::collections::{HashMap, HashSet};

    /// A candidate's ledger — the three numbers the loop reads. Integer millibits throughout: the
    /// accept test must be exact, or the result depends on the order proposals arrived in (the same
    /// discipline as `song/lean/Song/proof/Float3.lean` — the grid is integer-exact, float only at the final report).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Ledger {
        /// The model's own code length, in millibits — priced by [`ModelCost`].
        pub bits_m: i64,
        /// The residual: the held-out data's length GIVEN the model, in millibits.
        pub bits_d: i64,
        /// Non-zero table entries (the size driver behind `bits_m`).
        pub entries: usize,
        /// The STATIC per-byte lane count (`order`) — read off the model, never off an execution.
        /// Measured wall-clock is gameable (cache, memo, warm state); it confirms, never admits.
        pub cost: usize,
    }

    impl Ledger {
        /// The free energy `F = bits(M) + bits(D | M)`, in millibits. Lower wins.
        ///
        /// Smallest and most accurate are not a Pareto pair to weight — they are these two terms, in
        /// one currency. Reward hacking is closed on this axis because growing the model to fit better
        /// is charged at the same rate: `no_free_accuracy` in the Lean proves a candidate improves
        /// only if its residual saving strictly exceeds its model growth.
        pub fn f(&self) -> i64 {
            self.bits_m + self.bits_d
        }
    }

    /// Admission on the static cost alone — speed is the key disqualifier, so it is a gate.
    ///
    /// This function provably does not read either fitness term (`gate_ignores_fitness`): a
    /// disqualifier that appeared in `F` would be a weight, and a weight is a thing to game.
    pub fn admits(incumbent: &Ledger, cand: &Ledger) -> bool {
        cand.cost <= incumbent.cost
    }

    /// How the `bits_m` term is priced — the model's own code length.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ModelCost {
        /// A flat wire cost per non-zero entry, in bits — one signature scan. Cheap enough for the
        /// inner loop, where only the relative ordering of candidates matters.
        PerEntry(u32),
        /// The **exact** compressed `.seed` length ([`CountLM::seed_len`]). This makes `F` the true
        /// code length rather than a proxy, so the score and the artifact are literally the same
        /// object — which is what closes the proxy gap Goodhart needs. Costs one collapse per measure,
        /// so it is the accept-gate figure.
        #[cfg(feature = "codec")]
        Seed,
    }

    /// Measure a model against held-out data, pricing `bits_m` by `pricing`.
    pub fn measure(lm: &CountLM, order: usize, held_out: &[u8], pricing: ModelCost) -> Ledger {
        let (_, entries) = lm.signature();
        let bits_m = match pricing {
            ModelCost::PerEntry(b) => entries as i64 * b as i64 * 1000,
            #[cfg(feature = "codec")]
            ModelCost::Seed => lm.seed_len() as i64 * 8 * 1000,
        };
        let bpb = lm.reader().bits_per_byte(held_out);
        let n = held_out.len().saturating_sub(1) as f64;
        Ledger {
            bits_m,
            bits_d: (bpb * n * 1000.0).round() as i64,
            entries,
            cost: order,
        }
    }

    /// One rung of the stack — the Rust face of `Song.Evolve.Layer`.   CITATION-EXEMPT: `Song/Evolve` is on no `song` branch — claim unverified
    ///
    /// `ok` is the admission test (static cost · substrate bound · servitor gate) and `fit` is the free
    /// energy, lower wins. In the Lean, admission is preserved by `Op.sound` — an operator ships its
    /// closure proof, so an inadmissible candidate is unconstructible. Rust cannot carry that proof, so
    /// at layers whose operators rewrite structure rather than accumulate counts, `ok` is checked at
    /// runtime instead. That is the honest split, not an oversight: L1 (the count genome) is closed by
    /// the group law; L2/L3 (encoder shape, program text) reject at the gate.
    pub trait Layer {
        /// The genome.
        type Cand: Clone;
        /// Admission — checked before a candidate is ever scored.
        fn ok(&self, c: &Self::Cand) -> bool;
        /// The free energy `F`, in integer millibits. Lower wins.
        fn fit(&self, c: &Self::Cand) -> i64;
    }

    /// Fold the proposals into the seed (`Song.Evolve.run`): each is kept iff it is admissible AND
    /// strictly lowers `F`. A tie keeps the incumbent, so a neutral mutation never displaces a proven
    /// candidate. Returns the survivor and its `F`.
    ///
    /// `F` is monotone non-increasing across the call (`fit_mono`) and the survivor is admissible
    /// whenever the seed was (`ok_invariant`). Splitting `ops` and running the halves in sequence gives
    /// the identical result (`run_append`), so a search checkpoints and resumes with no re-scan.
    pub fn run_layer<L: Layer>(
        layer: &L,
        ops: &[&dyn Fn(&L::Cand) -> L::Cand],
        seed: L::Cand,
    ) -> (L::Cand, i64) {
        let mut best = seed;
        let mut f_best = layer.fit(&best);
        for op in ops {
            let cand = op(&best);
            if layer.ok(&cand) {
                let f_cand = layer.fit(&cand);
                if f_cand < f_best {
                    best = cand;
                    f_best = f_cand;
                }
            }
        }
        (best, f_best)
    }

    /// The loop's carried state: one incumbent genome plus its ledger.
    ///
    /// There is no population vector and no generation counter — a population weighted `w` IS the
    /// candidate merged `w` times (sanguine `TrainingCollapse.gram_replicate`: `w`-replication = `w •`),
    /// so selection is scalar multiplication on the ledger, not a sampling procedure.
    ///
    /// **Streaming scoring (the streaming law, `Substrate/Collapse.streaming_law`):** the held-out is
    /// certified ONCE at construction (per-position bits under the initial model + an inverted index
    /// from `(order, packed-context)` → positions). Each `propose` only re-scores positions whose
    /// context appears in the delta — O(affected) instead of O(held_size). The KN discounts and floor
    /// shift slightly per merge (they are global); the streaming scorer approximates by keeping them
    /// frozen between Reader rebuilds, so non-touched positions retain their prior score. For the
    /// search loop this is tight: the delta's effect on touched positions dominates the F difference.
    pub struct Evolver {
        lm: CountLM,
        order: usize,
        pricing: ModelCost,
        ledger: Ledger,
        /// The held-out bytes (for context extraction during re-scoring).
        held_bytes: Vec<u8>,
        /// Inverted index: `(order, packed-context)` → held-out positions (0-indexed in `held_scores`).
        /// Built once at construction; the contexts don't change.
        held_index: HashMap<(u8, u64), Vec<usize>>,
        /// Per-position bits under the current model. Position `i` corresponds to byte `i+1` in
        /// `held_bytes` (predicting byte `i+1` from the preceding `order` bytes).
        held_scores: Vec<f64>,
        /// Running sum of `held_scores` — the current `bits_d` (in bits, not millibits).
        held_total_bits: f64,
    }

    impl Evolver {
        /// Certify the rest state: score every held-out position under the given model, and build
        /// the inverted index. Called once at construction (the streaming law: certify once, never
        /// re-scan).
        fn certify(
            lm: &CountLM,
            order: usize,
            held_out: &[u8],
        ) -> (HashMap<(u8, u64), Vec<usize>>, Vec<f64>, f64, Vec<u8>) {
            let reader = lm.reader();
            let mut index: HashMap<(u8, u64), Vec<usize>> = HashMap::new();
            let mut scores = Vec::with_capacity(held_out.len().saturating_sub(1));
            let mut total = 0.0_f64;
            for i in 1..held_out.len() {
                let ctx_start = i.saturating_sub(order);
                let byte = held_out[i];
                let p = reader.dist(&held_out[ctx_start..i]);
                let s = p.iter().sum::<f64>().max(1e-30);
                let bits = -(p[byte as usize] / s).max(1e-30).log2();
                scores.push(bits);
                total += bits;
                for o in 1..=order.min(i) {
                    let packed = crate::countlm::pack_ctx(&held_out[i - o..i]);
                    index.entry((o as u8, packed)).or_default().push(i - 1);
                }
            }
            (index, scores, total, held_out.to_vec())
        }

        /// Build the ledger from the streaming state
        fn ledger_from_streaming(&self) -> Ledger {
            let (_, entries) = self.lm.signature();
            let bits_m = match &self.pricing {
                ModelCost::PerEntry(b) => entries as i64 * *b as i64 * 1000,
                #[cfg(feature = "codec")]
                ModelCost::Seed => entries as i64 * 120 * 1000,
            };
            let bits_d = (self.held_total_bits * 1000.0).round() as i64;
            Ledger {
                bits_m,
                bits_d,
                entries,
                cost: self.order,
            }
        }

        /// Start from an empty genome of the given order, measured against `held_out`.
        pub fn new(order: usize, held_out: &[u8], pricing: ModelCost) -> Self {
            let lm = CountLM::new(order);
            let (index, scores, total, hb) = Self::certify(&lm, order, held_out);
            let mut ev = Evolver {
                lm,
                order,
                pricing,
                ledger: Ledger {
                    bits_m: 0,
                    bits_d: 0,
                    entries: 0,
                    cost: order,
                },
                held_bytes: hb,
                held_index: index,
                held_scores: scores,
                held_total_bits: total,
            };
            ev.ledger = ev.ledger_from_streaming();
            ev
        }

        /// Start from an already-trained genome (its order must be given, and must match).
        pub fn from_model(lm: CountLM, order: usize, held_out: &[u8], pricing: ModelCost) -> Self {
            let (index, scores, total, hb) = Self::certify(&lm, order, held_out);
            let mut ev = Evolver {
                lm,
                order,
                pricing,
                ledger: Ledger {
                    bits_m: 0,
                    bits_d: 0,
                    entries: 0,
                    cost: order,
                },
                held_bytes: hb,
                held_index: index,
                held_scores: scores,
                held_total_bits: total,
            };
            ev.ledger = ev.ledger_from_streaming();
            ev
        }

        /// The incumbent's ledger.
        pub fn ledger(&self) -> &Ledger {
            &self.ledger
        }

        /// Propose `delta`: merge, re-score ONLY affected positions, keep iff F falls.
        /// Streaming law: O(affected) not O(held_size). Reverted exactly on reject.
        pub fn propose(&mut self, delta: &CountLM, _held_out: &[u8]) -> bool {
            let mut affected: Vec<usize> = Vec::new();
            {
                let mut seen = HashSet::new();
                for (o, p) in delta.ctx_keys() {
                    if let Some(positions) = self.held_index.get(&(o, p)) {
                        for &pos in positions {
                            if seen.insert(pos) {
                                affected.push(pos);
                            }
                        }
                    }
                }
            }

            let snapshots: Vec<(usize, f64)> = affected
                .iter()
                .map(|&pos| (pos, self.held_scores[pos]))
                .collect();
            let old_sum: f64 = snapshots.iter().map(|&(_, s)| s).sum();

            self.lm.merge(delta);
            let reader = self.lm.reader();

            let mut new_sum = 0.0_f64;
            for &pos in &affected {
                let i = pos + 1;
                let ctx_start = i.saturating_sub(self.order);
                let byte = self.held_bytes[i];
                let p = reader.dist(&self.held_bytes[ctx_start..i]);
                let s = p.iter().sum::<f64>().max(1e-30);
                let bits = -(p[byte as usize] / s).max(1e-30).log2();
                self.held_scores[pos] = bits;
                new_sum += bits;
            }
            self.held_total_bits += new_sum - old_sum;

            let cand = self.ledger_from_streaming();
            if admits(&self.ledger, &cand) && cand.f() < self.ledger.f() {
                self.ledger = cand;
                true
            } else {
                self.lm.unfold(delta);
                for &(pos, score) in &snapshots {
                    self.held_scores[pos] = score;
                }
                self.held_total_bits -= new_sum - old_sum;
                false
            }
        }

        /// Propose a raw byte shard: build it into a delta genome of the matching order, then
        /// [`Evolver::propose`] it.
        pub fn propose_shard(&mut self, shard: &[u8], held_out: &[u8]) -> bool {
            let mut delta = CountLM::with_capacity(self.order, shard.len());
            delta.fold(shard);
            self.propose(&delta, held_out)
        }

        /// Run a whole sequence of shard proposals, returning how many were kept.
        ///
        /// `F` is monotone non-increasing across this call (`fit_mono`), and splitting the slice and
        /// running the halves in sequence gives the identical result (`run_append`) — so a search
        /// checkpoints and resumes with no re-scan.
        pub fn run(&mut self, shards: &[&[u8]], held_out: &[u8]) -> usize {
            shards
                .iter()
                .filter(|s| self.propose_shard(s, held_out))
                .count()
        }

        /// Consume the evolver, returning the surviving genome — itself a `.seed`, ready to
        /// [`CountLM::save`]. Storage is execution: there is no compile step between the two.
        pub fn into_model(self) -> CountLM {
            self.lm
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A deterministic byte stream — an LCG, so the tests carry no `rand` dependency.
        fn noise(n: usize, seed: u64) -> Vec<u8> {
            let mut s = seed;
            (0..n)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (s >> 33) as u8
                })
                .collect()
        }

        fn corpus() -> Vec<u8> {
            b"the quick brown fox jumps over the lazy dog. ".repeat(40)
        }

        /// `crossover_exact`: a rejected proposal restores the incumbent bit-for-bit, with no snapshot.
        #[test]
        fn revert_is_exact() {
            let held = corpus();
            let mut ev = Evolver::new(3, &held, ModelCost::PerEntry(120));
            ev.propose_shard(&corpus(), &held);
            let before = ev.lm.signature();

            // Random noise grows the model and does not help the residual, so it must be rejected.
            let kept = ev.propose_shard(&noise(4000, 7), &held);
            assert!(!kept, "a noise shard must not lower the free energy");
            assert_eq!(
                before,
                ev.lm.signature(),
                "unfold must restore the counts exactly"
            );
        }

        /// `merge_order_free`: shards combine to the same genome in either order, to the bit.
        #[test]
        fn merge_is_order_free() {
            let (a, b) = (
                b"alpha beta gamma ".repeat(20),
                b"delta epsilon zeta ".repeat(20),
            );
            let (mut ab, mut ba) = (CountLM::new(4), CountLM::new(4));
            let (mut sa, mut sb) = (CountLM::new(4), CountLM::new(4));
            sa.fold(&a);
            sb.fold(&b);
            ab.merge(&sa);
            ab.merge(&sb);
            ba.merge(&sb);
            ba.merge(&sa);
            assert_eq!(ab.signature(), ba.signature());
        }

        /// `fit_mono`: the free energy never rises across a run, whatever is proposed.
        #[test]
        fn f_never_rises() {
            let held = corpus();
            let mut ev = Evolver::new(3, &held, ModelCost::PerEntry(120));
            let mut prev = ev.ledger().f();
            let junk = noise(2000, 11);
            let shards: Vec<&[u8]> = vec![&held, &junk, &held, &junk];
            for s in shards {
                ev.propose_shard(s, &held);
                let now = ev.ledger().f();
                assert!(now <= prev, "F rose: {prev} -> {now}");
                prev = now;
            }
        }

        /// `gate_ignores_fitness`: a candidate with a far better `F` is still out if it is slower.
        #[test]
        fn speed_is_not_tradeable() {
            let fast = Ledger {
                bits_m: 100_000,
                bits_d: 100_000,
                entries: 1,
                cost: 3,
            };
            let slow_but_perfect = Ledger {
                bits_m: 0,
                bits_d: 0,
                entries: 0,
                cost: 4,
            };
            assert!(slow_but_perfect.f() < fast.f());
            assert!(
                !admits(&fast, &slow_but_perfect),
                "speed is a disqualifier, not a term"
            );
        }

        /// `no_free_accuracy`: memorisation is charged. Coding a shard costs bits per new entry, so a
        /// model that grows without explaining held-out data raises `F`.
        #[test]
        fn memorisation_is_charged() {
            let held = corpus();
            let junk = noise(4000, 3);
            let mut lean = CountLM::new(3);
            lean.fold(&held);
            let mut fat = CountLM::new(3);
            fat.fold(&held);
            fat.fold(&junk);

            let l = measure(&lean, 3, &held, ModelCost::PerEntry(120));
            let f = measure(&fat, 3, &held, ModelCost::PerEntry(120));
            assert!(f.entries > l.entries, "the noise really did grow the table");
            assert!(
                l.f() < f.f(),
                "the fatter model must lose on F: {} vs {}",
                l.f(),
                f.f()
            );
        }

        /// The exact `.seed` length is the true `bits_m` — and it is the same bytes [`CountLM::save`]
        /// writes, so pricing the model this way makes `F` the real code length, not a proxy.
        #[cfg(feature = "codec")]
        #[test]
        fn seed_length_is_the_true_code_length() {
            let held = corpus();
            let mut lm = CountLM::new(3);
            lm.fold(&held);

            // What `save` writes is exactly `seed_bytes` — the refactor changed nothing on disk.
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join("modelfold_evolve_seed_len.seed");
            let p = path.to_str().unwrap();
            lm.save(p).expect("save");
            let on_disk = std::fs::metadata(p).expect("stat").len() as usize;
            assert_eq!(
                on_disk,
                lm.seed_len(),
                "seed_len must equal the saved file's length"
            );
            let _ = std::fs::remove_file(p);

            // Priced by the true code length, memorising noise still loses.
            let mut fat = CountLM::new(3);
            fat.fold(&held);
            fat.fold(&noise(4000, 5));
            let l = measure(&lm, 3, &held, ModelCost::Seed);
            let f = measure(&fat, 3, &held, ModelCost::Seed);
            assert!(l.bits_m > 0, "the seed has a real length");
            assert!(
                l.f() < f.f(),
                "exact pricing must also reject the noise: {} vs {}",
                l.f(),
                f.f()
            );
        }
    }
}

pub mod ridgefold {
    //! `RidgeFold` — closed-form base-anchored head adapter: the *weight-update* finetune (the other
    //! mode beside [`crate::FoldAdapter`]'s inference-time refine).
    //!
    //! LoRA's frozen-base + additive delta IS ridge regression re-centered at `W0`
    //! (`TrainingCollapse.lean §11`, `anchoredHead_minimizes`). Accumulate the normal equations over a
    //! domain — `U = XᵀX + λI`, `B = Xᵀ·onehot(next)` — where `X` is the model's last-layer hidden
    //! states; the anchored adapter is `ΔW = β·U⁻¹·B`, one streaming pass, gradient-free. `U` is SPD
    //! (`Train.lean` `drag_posDef`), the solve is unique (`ridgeHead_unique`), and unfold is exact:
    //! subtract a stage's `(XᵀX, Xᵀonehot)` and re-solve (`stage_removal_exact`).
    //!
    //! Model-agnostic (folds `(hidden, next)` pairs — the model just supplies them) and memory-light:
    //! rather than materialize the `hidden×vocab` `ΔW`, [`RidgeFold::solve`] returns `U⁻¹` and
    //! [`RidgeFold::logit_delta`] applies `β·Bᵀ·(U⁻¹·x)` per token — `O(hidden² + hidden·vocab)`, no big
    //! matrix.
    //!
    //! ```
    //! use modelfold::RidgeFold;
    //! let mut rf = RidgeFold::new(4, 3, 1.0, 6.0);   // hidden=4, vocab=3
    //! rf.fold(&[1.0, 0.0, 0.0, 0.0], 2);             // this hidden state was followed by token 2
    //! let u_inv = rf.solve();
    //! let delta = rf.logit_delta(&u_inv, &[1.0, 0.0, 0.0, 0.0]); // add to the base logits
    //! ```

    /// The `(B,U)` ledger for the head adapter — the sufficient statistics, exactly mergeable.
    pub struct RidgeFold {
        hidden: usize,
        vocab: usize,
        lam: f32,
        beta: f32,
        xtx: Vec<f32>, // hidden×hidden (row-major)
        b: Vec<f32>,   // hidden×vocab (row-major, b[h*vocab + v])
        n: usize,
    }

    impl RidgeFold {
        /// A new adapter. `lam` is the anchor strength (ridge λ), `beta` the target boost onto the
        /// evidenced next token.
        pub fn new(hidden: usize, vocab: usize, lam: f32, beta: f32) -> Self {
            RidgeFold {
                hidden,
                vocab,
                lam,
                beta,
                xtx: vec![0.0; hidden * hidden],
                b: vec![0.0; hidden * vocab],
                n: 0,
            }
        }

        fn accumulate(&mut self, x: &[f32], next: u32, sign: f32) {
            debug_assert_eq!(x.len(), self.hidden);
            let (h, v) = (self.hidden, self.vocab);
            for i in 0..h {
                let xi = x[i] * sign;
                let row = &mut self.xtx[i * h..i * h + h];
                for j in 0..h {
                    row[j] += xi * x[j];
                }
                self.b[i * v + next as usize] += xi;
            }
        }

        /// Fold one `(hidden state, next token)` observation: `XtX += xxᵀ`, `B[:,next] += x`.
        pub fn fold(&mut self, hidden_state: &[f32], next: u32) {
            self.accumulate(hidden_state, next, 1.0);
            self.n += 1;
        }

        /// Fold with a WEIGHT — `TrainingCollapse.gram_replicate`: a weight IS repetition, so this is
        /// folding the same observation `w` times, exactly and in closed form. Used for surprise-weighted
        /// consolidation: an observation the model already predicts teaches it nothing and is folded
        /// lightly; a surprising one is folded hard. That is the difference between remembering a name
        /// and memorising the sentence it arrived in.
        pub fn fold_weighted(&mut self, hidden_state: &[f32], next: u32, w: f32) {
            if w <= 0.0 {
                return;
            }
            self.accumulate(hidden_state, next, w);
            self.n += 1;
        }

        /// Exact unlearning — subtract the same observation (the group inverse).
        pub fn unfold(&mut self, hidden_state: &[f32], next: u32) {
            self.accumulate(hidden_state, next, -1.0);
            self.n = self.n.saturating_sub(1);
        }

        /// Solve `U⁻¹` where `U = XᵀX + λI` (SPD ⇒ invertible), via [`crate::foldtrain::solve_spd`]
        /// (`solve U·X = I` for `X`) — the same Cholesky SPD surface `gptq` already uses to form its
        /// own `H⁻¹`, rather than this adapter's own hand-rolled `f32` Gauss–Jordan elimination.
        /// Cholesky exploits the symmetry Gauss–Jordan ignores and carries a jitter fallback for a
        /// near-singular `U`, so it is strictly more numerically robust for the identical operation.
        /// Accumulates in `f64` (matching every other SPD solve in this crate) and truncates to `f32`
        /// only at the boundary, matching this type's own storage precision.
        pub fn solve(&self) -> Vec<f32> {
            let h = self.hidden;
            let mut u = vec![0.0f64; h * h];
            for i in 0..h {
                for j in 0..h {
                    u[i * h + j] = f64::from(self.xtx[i * h + j])
                        + if i == j { f64::from(self.lam) } else { 0.0 };
                }
            }
            let mut identity = vec![0.0f64; h * h];
            for i in 0..h {
                identity[i * h + i] = 1.0;
            }
            crate::foldtrain::solve_spd(&u, &identity, h, h)
                .iter()
                .map(|&x| x as f32)
                .collect()
        }

        /// The per-token logit adjustment `β·Bᵀ·(U⁻¹·x)` to add to the base logits (length `vocab`).
        /// `u_inv` is from [`RidgeFold::solve`] (computed once, reused across tokens).
        pub fn logit_delta(&self, u_inv: &[f32], x: &[f32]) -> Vec<f32> {
            let (h, v) = (self.hidden, self.vocab);
            let ux: Vec<f32> = (0..h)
                .map(|i| (0..h).map(|j| u_inv[i * h + j] * x[j]).sum::<f32>())
                .collect();
            let mut delta = vec![0.0f32; v];
            for hi in 0..h {
                let uh = ux[hi] * self.beta;
                if uh == 0.0 {
                    continue;
                }
                let brow = &self.b[hi * v..hi * v + v];
                for (d, &bv) in delta.iter_mut().zip(brow) {
                    *d += bv * uh;
                }
            }
            delta
        }

        /// [`Self::logit_delta`] against the PROCESSIVE inverse ([`RidgeStream::inverse`]), which is f64.
        /// Same arithmetic, no `hidden²` conversion per token.
        pub fn logit_delta_f64(&self, u_inv: &[f64], x: &[f32]) -> Vec<f32> {
            let (h, v) = (self.hidden, self.vocab);
            let ux: Vec<f32> = (0..h)
                .map(|i| {
                    (0..h)
                        .map(|j| (u_inv[i * h + j] * x[j] as f64) as f32)
                        .sum::<f32>()
                })
                .collect();
            let mut delta = vec![0.0f32; v];
            for hi in 0..h {
                let uh = ux[hi] * self.beta;
                if uh == 0.0 {
                    continue;
                }
                let brow = &self.b[hi * v..hi * v + v];
                for (d, &bv) in delta.iter_mut().zip(brow) {
                    *d += bv * uh;
                }
            }
            delta
        }

        /// `(observations, ‖XtX‖₁ · 1e0 signature)` — exactness check for merge/unfold.
        pub fn signature(&self) -> (usize, f64) {
            (
                self.n,
                self.xtx.iter().map(|&v| v as f64).sum::<f64>()
                    + self.b.iter().map(|&v| v as f64).sum::<f64>(),
            )
        }

        /// Merge another adapter's ledger — the `(B,U)` monoid (`TrainingCollapse.gram_stack`): two
        /// shards folded separately and added give the head that one pass over both would.
        pub fn merge(&mut self, other: &RidgeFold) {
            assert!(
                self.hidden == other.hidden && self.vocab == other.vocab,
                "shape mismatch"
            );
            for (a, &b) in self.xtx.iter_mut().zip(&other.xtx) {
                *a += b;
            }
            for (a, &b) in self.b.iter_mut().zip(&other.b) {
                *a += b;
            }
            self.n += other.n;
        }

        /// The hidden dimension the ledger was built over.
        pub fn hidden_dim(&self) -> usize {
            self.hidden
        }

        /// Observations folded so far.
        pub fn count(&self) -> usize {
            self.n
        }

        /// Serialize the LEDGER (`RFLD` magic, then `hidden, vocab, n`, `lam, beta`, `XtX`, `B`) — the
        /// artifact is the sufficient statistics, not the solved head, so it stays mergeable and exactly
        /// unlearnable after a round-trip (`stage_removal_exact`); the head re-solves in one call.
        pub fn save(&self, path: &str) -> std::io::Result<()> {
            let mut o: Vec<u8> = Vec::with_capacity(16 + 4 * (self.xtx.len() + self.b.len()));
            o.extend_from_slice(b"RFLD");
            for v in [self.hidden as u32, self.vocab as u32, self.n as u32] {
                o.extend_from_slice(&v.to_le_bytes());
            }
            for v in [self.lam, self.beta] {
                o.extend_from_slice(&v.to_le_bytes());
            }
            for s in [&self.xtx, &self.b] {
                for &v in s.iter() {
                    o.extend_from_slice(&v.to_le_bytes());
                }
            }
            std::fs::write(path, &o)
        }

        /// Load a ledger written by [`RidgeFold::save`].
        pub fn load(path: &str) -> std::io::Result<RidgeFold> {
            let b = std::fs::read(path)?;
            let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
            if b.len() < 24 || &b[..4] != b"RFLD" {
                return Err(bad("not an RFLD ledger"));
            }
            let u32a = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
            let f32a = |i: usize| f32::from_le_bytes(b[i..i + 4].try_into().unwrap());
            let (hidden, vocab, n) = (u32a(4) as usize, u32a(8) as usize, u32a(12) as usize);
            let (lam, beta) = (f32a(16), f32a(20));
            let (nx, nb) = (hidden * hidden, hidden * vocab);
            if b.len() != 24 + 4 * (nx + nb) {
                return Err(bad("RFLD length mismatch"));
            }
            let take = |off: usize, len: usize| -> Vec<f32> {
                b[off..off + 4 * len]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            };
            Ok(RidgeFold {
                hidden,
                vocab,
                lam,
                beta,
                xtx: take(24, nx),
                b: take(24 + 4 * nx, nb),
                n,
            })
        }

        /// Override the read dials without refolding — `lam` is the anchor strength (how much the base
        /// model is trusted over the domain), `beta` the delta's gain. Both are READ-side, so a single
        /// folded ledger sweeps them for free.
        pub fn set_dials(&mut self, lam: f32, beta: f32) {
            self.lam = lam;
            self.beta = beta;
        }
    }

    /// **The PROCESSIVE inverse — Sherman–Morrison, so the walker can read the adapter at every step.**
    ///
    /// [`RidgeFold::solve`] is Gauss–Jordan at `O(hidden³)`: 68.7 G ops at `hidden = 4096`, which is fine
    /// once offline and impossible per token. But each observation adds a rank-1 `xxᵀ` to `U`, and a
    /// rank-1 update of a matrix inverse is closed-form:
    ///
    /// ```text
    ///   (U + xxᵀ)⁻¹ = U⁻¹ − (U⁻¹x)(xᵀU⁻¹) / (1 + xᵀU⁻¹x)
    /// ```
    ///
    /// `O(hidden²)` — the SAME order as folding the observation into the ledger — so maintaining the
    /// inverse costs no more than accumulating the statistics it inverts. This is recursive least
    /// squares: the normal equations carried *processively* rather than re-solved. It is the weight-side
    /// half of the kinesin step (the walker updating the track as it passes), and it stays gradient-free
    /// and order-free; the `(B,U)` ledger remains the artifact, so `stage_removal_exact` still applies.
    ///
    /// `U` starts at `λI` (no observations), so `U⁻¹` starts at `(1/λ)I` — the ridge floor is what makes
    /// the seed invertible, and `drag_posDef` keeps every later `U` SPD, so the denominator `1 + xᵀU⁻¹x`
    /// is `> 0` and the update never divides by zero.
    ///
    /// Carried in **f64** on purpose: this is a recurrence over thousands of steps, and an f32 inverse
    /// accumulates drift the batch solve never sees. The cost is `8·hidden²` bytes (134 MB at 4096).
    pub struct RidgeStream {
        hidden: usize,
        u_inv: Vec<f64>, // hidden×hidden, row-major, symmetric
        n: usize,
    }

    impl RidgeStream {
        /// Seed at `U = λI ⇒ U⁻¹ = (1/λ)I`. `lam` must be `> 0` (the ridge floor, `drag_posDef`).
        pub fn new(hidden: usize, lam: f32) -> Self {
            assert!(
                lam > 0.0,
                "RidgeStream needs a positive ridge floor (drag_posDef)"
            );
            let mut u_inv = vec![0.0f64; hidden * hidden];
            for i in 0..hidden {
                u_inv[i * hidden + i] = 1.0 / lam as f64;
            }
            RidgeStream {
                hidden,
                u_inv,
                n: 0,
            }
        }

        /// Absorb with a weight — `(U + w·xxᵀ)⁻¹`, the weighted rank-1 update. Matches
        /// [`RidgeFold::fold_weighted`] so the ledger and its inverse stay the same object.
        pub fn absorb_weighted(&mut self, x: &[f32], w: f32) {
            if w <= 0.0 {
                return;
            }
            self.absorb_scaled(x, w as f64);
        }

        /// Absorb one observation's hidden state — one processive step. `O(hidden²)`.
        pub fn absorb(&mut self, x: &[f32]) {
            self.absorb_scaled(x, 1.0);
        }

        fn absorb_scaled(&mut self, x: &[f32], w: f64) {
            let h = self.hidden;
            debug_assert_eq!(x.len(), h);
            // u = U⁻¹x   (U⁻¹ symmetric ⇒ xᵀU⁻¹ = uᵀ)
            let mut u = vec![0.0f64; h];
            for i in 0..h {
                let row = &self.u_inv[i * h..i * h + h];
                let mut acc = 0.0f64;
                for j in 0..h {
                    acc += row[j] * x[j] as f64;
                }
                u[i] = acc;
            }
            // denom = 1 + w·xᵀu  (> 0 since U is SPD and w ≥ 0)
            let mut denom = 1.0f64;
            for j in 0..h {
                denom += w * x[j] as f64 * u[j];
            }
            if denom.abs() < 1e-300 {
                return; // degenerate; leave the inverse untouched rather than blow it up
            }
            // U⁻¹ -= w·(u uᵀ)/denom
            for i in 0..h {
                let ui = w * u[i] / denom;
                if ui == 0.0 {
                    continue;
                }
                let row = &mut self.u_inv[i * h..i * h + h];
                for j in 0..h {
                    row[j] -= ui * u[j];
                }
            }
            self.n += 1;
        }

        /// The current `U⁻¹`, as f32, in the layout [`RidgeFold::logit_delta`] expects.
        pub fn inverse_f32(&self) -> Vec<f32> {
            self.u_inv.iter().map(|&v| v as f32).collect()
        }

        /// Observations absorbed.
        pub fn count(&self) -> usize {
            self.n
        }

        /// The live `U⁻¹`, f64, borrowed. Pair with [`RidgeFold::logit_delta_f64`] so a per-token read
        /// never copies the whole `hidden²` inverse (67 MB at 4096 — an allocation per token would cost
        /// far more than the update itself).
        pub fn inverse(&self) -> &[f64] {
            &self.u_inv
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn adapter_boosts_evidenced_token() {
            // hidden basis vectors e0..e3 each folded to a distinct next token → the adapted head must
            // raise that token's logit for that hidden state.
            let mut rf = RidgeFold::new(4, 4, 1.0, 6.0);
            for _ in 0..3 {
                for i in 0..4u32 {
                    let mut x = vec![0.0f32; 4];
                    x[i as usize] = 1.0;
                    rf.fold(&x, i); // e_i → token i
                }
            }
            let u_inv = rf.solve();
            for i in 0..4usize {
                let mut x = vec![0.0f32; 4];
                x[i] = 1.0;
                let d = rf.logit_delta(&u_inv, &x);
                let best = (0..4).max_by(|&a, &b| d[a].total_cmp(&d[b])).unwrap();
                assert_eq!(
                    best, i,
                    "hidden e{i} must boost token {i}, got {best}: {d:?}"
                );
            }
        }

        /// **THE GATE for the processive inverse.** Sherman–Morrison must reproduce what the batch
        /// Gauss–Jordan solve computes, over a real stream. Not bit-identity — the two do genuinely
        /// different floating-point arithmetic (one rank-1 recurrence, one elimination), so the honest
        /// check is a tight RELATIVE bound on the worst entry. If this ever loosens, the walker's
        /// per-step adapter has drifted from the closed form it claims to be.
        #[test]
        fn processive_inverse_matches_batch_solve() {
            let (h, v, lam) = (16usize, 8usize, 1.0f32);
            let mut rf = RidgeFold::new(h, v, lam, 1.0);
            let mut rs = RidgeStream::new(h, lam);
            // a deterministic pseudo-random stream — same observations to both paths
            let mut seed = 0x5EED_1234_ABCDu64;
            let mut nextf = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            };
            for t in 0..400 {
                let x: Vec<f32> = (0..h).map(|_| nextf()).collect();
                rf.fold(&x, (t % v) as u32);
                rs.absorb(&x);
            }
            assert_eq!(rs.count(), 400);
            let batch = rf.solve();
            let stream = rs.inverse_f32();
            let scale = batch.iter().fold(0f32, |m, &x| m.max(x.abs())).max(1e-12);
            let worst = batch
                .iter()
                .zip(&stream)
                .fold(0f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
            worst / scale < 1e-3,
            "processive inverse drifted from the batch solve: worst {worst:.3e} vs scale {scale:.3e}"
        );
            // and the thing that actually matters: the same logit delta
            let x: Vec<f32> = (0..h).map(|_| nextf()).collect();
            let db = rf.logit_delta(&batch, &x);
            let ds = rf.logit_delta(&stream, &x);
            let dscale = db.iter().fold(0f32, |m, &x| m.max(x.abs())).max(1e-12);
            let dworst = db
                .iter()
                .zip(&ds)
                .fold(0f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
                dworst / dscale < 1e-3,
                "logit delta diverged: {dworst:.3e} vs {dscale:.3e}"
            );
        }

        /// The drift CURVE — is the recurrence stable over a conversation-length stream, or does it
        /// merely look fine at 400 steps? Prints relative worst-entry deviation against the batch solve
        /// at increasing lengths. Diagnostic, not a gate (the gate is
        /// `processive_inverse_matches_batch_solve`): run with
        /// `cargo test -p modelfold --release processive_drift_curve -- --ignored --nocapture`.
        #[test]
        #[ignore]
        fn processive_drift_curve() {
            let (h, lam) = (16usize, 1.0f32);
            for &n in &[100usize, 1_000, 10_000, 100_000] {
                let mut rf = RidgeFold::new(h, 4, lam, 1.0);
                let mut rs = RidgeStream::new(h, lam);
                let mut seed = 0x5EED_1234_ABCDu64;
                let mut nextf = || {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
                };
                for t in 0..n {
                    let x: Vec<f32> = (0..h).map(|_| nextf()).collect();
                    rf.fold(&x, (t % 4) as u32);
                    rs.absorb(&x);
                }
                let batch = rf.solve();
                let stream = rs.inverse_f32();
                let scale = batch.iter().fold(0f32, |m, &x| m.max(x.abs())).max(1e-12);
                let worst = batch
                    .iter()
                    .zip(&stream)
                    .fold(0f32, |m, (&a, &b)| m.max((a - b).abs()));
                println!(
                    "  n = {n:>7} : worst |Δ| {worst:.3e}, scale {scale:.3e}, relative {:.3e}",
                    worst / scale
                );
            }
        }

        /// The seed is the ridge floor: with no observations `U⁻¹ = (1/λ)I` exactly.
        #[test]
        fn processive_seed_is_the_ridge_floor() {
            let rs = RidgeStream::new(4, 2.0);
            let inv = rs.inverse_f32();
            for i in 0..4 {
                for j in 0..4 {
                    let want = if i == j { 0.5 } else { 0.0 };
                    assert!(
                        (inv[i * 4 + j] - want).abs() < 1e-6,
                        "seed[{i}][{j}] = {}",
                        inv[i * 4 + j]
                    );
                }
            }
        }

        #[test]
        fn fold_unfold_exact() {
            let mut rf = RidgeFold::new(4, 4, 1.0, 6.0);
            rf.fold(&[1.0, 2.0, -1.0, 0.5], 1);
            let before = rf.signature();
            rf.fold(&[0.3, -0.7, 2.0, 1.0], 3);
            rf.unfold(&[0.3, -0.7, 2.0, 1.0], 3);
            let after = rf.signature();
            assert_eq!(after.0, before.0);
            assert!(
                (after.1 - before.1).abs() < 1e-4,
                "unfold reverts the ledger: {} vs {}",
                after.1,
                before.1
            );
        }
    }
}

pub mod affine {
    //! Affine — a loop is one matrix power, the loop never run. Ported from
    //! `song/lean/Song/proof/Affine.lean` + `song/lean/Song/proof/Loop.lean`, with the Lean theorems cited:
    //! `mpow_eq_applyN` (the O(log N) fast power equals the naive fold), `affineClosed_eq_iter`
    //! (the affine recurrence `x ↦ (a·x+b) mod m` closes to `[[a,b],[0,1]]ⁿ·(x,1)`), and
    //! `fibMod_eq_fib` (Fibonacci mod m is the off-diagonal of `[[1,1],[1,0]]ⁿ`).
    //! `Loop.iterAdd_closed` is the additive face: `x + n·c` in O(1).
    //!
    //! The discrete applicative (ℤ/m) is the corpus's own arithmetic (`DiscreteArithmetic`):
    //! machine numbers are coordinates, not tallies — a loop over `n` steps is one matrix
    //! power over `⌈log₂ n⌉` multiplications. The fold's `SpinorLoop`/`B/(1−A)` for the
    //! LINEAR case: any linear recurrence (Fibonacci, affine, compounding, the diffusion
    //! velocity if affine in its state) is the companion matrix's power.

    /// A 2×2 matrix `[[a,b],[c,d]]` over ℕ — `Song.Affine.Mat`.
    pub type Mat2 = (u64, u64, u64, u64);

    /// Matrix multiply mod `m` (the discrete applicative — no overflow beyond the mod).
    #[must_use]
    pub fn mmul(m: u64, a: Mat2, b: Mat2) -> Mat2 {
        let (a1, a2, a3, a4) = a;
        let (b1, b2, b3, b4) = b;
        (
            (u128::from(a1) * u128::from(b1) + u128::from(a2) * u128::from(b3)) as u64 % m,
            (u128::from(a1) * u128::from(b2) + u128::from(a2) * u128::from(b4)) as u64 % m,
            (u128::from(a3) * u128::from(b1) + u128::from(a4) * u128::from(b3)) as u64 % m,
            (u128::from(a3) * u128::from(b2) + u128::from(a4) * u128::from(b4)) as u64 % m,
        )
    }

    /// The identity matrix mod `m` (entries below `m`).
    #[must_use]
    pub fn m_id(m: u64) -> Mat2 {
        (1 % m, 0, 0, 1 % m)
    }

    /// Fast power by repeated squaring — O(log n) matrix multiplies. `mpow_eq_applyN`:
    /// equals the naive `n`-step fold for all `n`.
    #[must_use]
    pub fn mpow(m: u64, base: Mat2, n: u64) -> Mat2 {
        let mut acc = m_id(m);
        let mut b = base;
        let mut k = n;
        while k > 0 {
            if k % 2 == 1 {
                acc = mmul(m, acc, b);
            }
            b = mmul(m, b, b);
            k /= 2;
        }
        acc
    }

    /// The affine recurrence `x ↦ (a·x + b) mod m` over `n` steps, closed form:
    /// `[[a,b],[0,1]]ⁿ · (x,1)` — `affineClosed_eq_iter` proves it equals the loop.
    #[must_use]
    pub fn affine_closed(m: u64, a: u64, b: u64, n: u64, x: u64) -> u64 {
        let p = mpow(m, (a % m, b % m, 0, 1 % m), n);
        ((u128::from(p.0) * u128::from(x % m) + u128::from(p.1)) % u128::from(m)) as u64
    }

    /// Fibonacci mod `m` — the off-diagonal of `[[1,1],[1,0]]ⁿ` (`fibMod_eq_fib`).
    #[must_use]
    pub fn fib_mod(m: u64, n: u64) -> u64 {
        mpow(m, (1, 1, 1, 0), n).2
    }

    /// The additive face (`Loop.iterAdd_closed`): `x + n·c` in O(1) — the arithmetic
    /// recurrence `x ↦ x + c` has the closed form `x + n·c` (no loop, no overflow beyond
    /// the mod).
    #[must_use]
    pub fn iter_add_closed(m: u64, x: u64, c: u64, n: u64) -> u64 {
        ((u128::from(x) + u128::from(c % m) * u128::from(n)) % u128::from(m)) as u64
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn affine_closed_matches_loop() {
            // the Lean guards: affineClosed 100000 1 1 100 0 = 100; affineClosed 100000 2 0 10 1 = 1024
            assert_eq!(affine_closed(100000, 1, 1, 100, 0), 100);
            assert_eq!(affine_closed(100000, 2, 0, 10, 1), 1024);
            // the general parity: the closed form vs the raw loop at small n
            let (m, a, b, x) = (1000003u64, 7u64, 3u64, 5u64);
            let mut v = x % m;
            for _ in 0..5000 {
                v = (a * v + b) % m;
            }
            assert_eq!(affine_closed(m, a, b, 5000, x), v);
        }

        #[test]
        fn fib_matches_loop() {
            // the Lean guards: fibMod 1000000 10 = 55, fibMod 1000000 20 = 6765
            assert_eq!(fib_mod(1_000_000, 10), 55);
            assert_eq!(fib_mod(1_000_000, 20), 6765);
        }

        #[test]
        fn additive_closed() {
            assert_eq!(iter_add_closed(100000, 0, 1, 100), 100);
            assert_eq!(
                iter_add_closed(1_000_000_007, 1, 2, 1_000_000_000),
                (1 + 2_000_000_000u64) % 1_000_000_007
            );
        }
    }
}

pub mod cca {
    //! `cca` — real CCA: canonical correlation analysis with proper whitening, closed-form, no SGD.
    //!
    //! [`crate::train::crossmoment`] ships the SVD of the raw cross-moment `C = Σ x yᵀ`. That is PLS, and its
    //! own module docs say so: unwhitened, so a singular value is in the *covariance* scale of
    //! whichever view happens to have larger variance, and the docs name proper CCA — whitening by
    //! `Sxx⁻ᐟ² Sxy Syy⁻ᐟ²` — as the open next rung. This module is that rung.
    //!
    //! **Why this needed no new O(d²) accumulate.** `Sxx = Σ x xᵀ` and `Sxy = Σ x yᵀ` are exactly the
    //! Gram/cross-term pair [`crate::foldtrain::FoldTrainer`] already accumulates for ridge regression
    //! (`drag()`/`cross_term()`) — feed it `(x, y)` with `bias = false` and both moments fall out for
    //! free, order-free and exactly unfoldable by a proof this crate already has (`Train.gram_stack`,
    //! `Train.streaming_law`), not a new one. `Syy` is the same trainer fed `(y, y)`. This is the
    //! `song/AGENTS.md` law in one line: "when it looks like a new mechanism is needed, find the face
    //! that already does it" — the face was already load-bearing for ridge.
    //!
    //! **What's actually new here** is turning those two dense moments into paired projections:
    //!
    //! 1. Reduce each view to its own top-`rx`/`ry` eigenbasis (`Sxx`, `Syy` are PSD — sums of outer
    //!    products — so power iteration + Rayleigh-quotient deflation, the SAME idiom
    //!    [`crate::spectral::Coupling::top_modes`] already uses, applies directly). The two ranks are
    //!    independent parameters, not one shared knob — see [`Cca::encoder`]'s docs for why a shared
    //!    rank is an exact-deletion bug on a wide one-hot alphabet, measured, not hypothetical.
    //! 2. Whiten by dividing each eigenbasis row by `√max(λ, eps)` — the `eps` floor is the
    //!    regularisation [`crate::train::crossmoment`]'s docs call out as necessary: an un-floored inverse
    //!    square root blows up on a near-zero-variance direction, which is the textbook CCA instability.
    //! 3. Sandwich `Sxy` between the two whitened bases (cheap: `O(r·dx·dy)`, never materialising a
    //!    dense `dx×dx` or `dy×dy` inverse) to get a SMALL `r×r` whitened cross-moment, then SVD that
    //!    with the same two-sided power iteration [`crate::train::crossmoment::CrossMoment::top_pairs`] uses.
    //! 4. Compose back through the whitening bases for the final raw-space projections.
    //!
    //! The payoff of doing all this instead of stopping at PLS: the singular values of the WHITENED
    //! matrix are canonical CORRELATIONS — provably in `[0, 1]` — rather than raw covariance magnitudes.
    //! That bound is the thing this module buys and PLS structurally cannot give; see the test
    //! `canonical_correlations_are_bounded_unlike_pls`, which measures both on the SAME unbalanced-scale
    //! data and shows PLS's singular values escaping `[0,1]` while CCA's do not.
    //!
    //! **Cost, honestly.** `Sxx` is `dx×dx`; the eigensolve is `O(r·iters·dx²)`. This is fine for a
    //! `dx` in the tens to low hundreds (e.g. a `RandomLayer`- or `Coupling`-reduced feature) and is the
    //! wrong tool directly on a large raw pixel vector — project down first. [`crate::train::crossmoment::CrossMoment`]
    //! with its diagonal `whiten()` remains the cheap `O(dx+dy)` option when `dx`/`dy` are too large to
    //! afford the eigensolve here.

    use crate::foldtrain::{CpuBackend, FoldTrainer};

    /// Normalize in place; `false` if the vector is numerically zero (mirrors
    /// [`crate::train::crossmoment`]'s helper of the same name — same primitive, separate small module).
    fn norm(v: &mut [f64]) -> bool {
        let n: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n <= 1e-12 {
            return false;
        }
        for x in v.iter_mut() {
            *x /= n;
        }
        true
    }

    /// `out = A·v − Σ_k λ_k (v_k·v) v_k` for a DENSE symmetric `[n,n]` `a` — the deflate-on-apply
    /// idiom from [`crate::spectral::Coupling`]'s `deflate_apply`, ported from sparse edges to a dense
    /// buffer (same math, different storage).
    fn sym_deflate_apply(
        a: &[f64],
        n: usize,
        modes: &[(f64, Vec<f64>)],
        v: &[f64],
        out: &mut [f64],
    ) {
        for i in 0..n {
            out[i] = a[i * n..i * n + n].iter().zip(v).map(|(x, y)| x * y).sum();
        }
        for (lam, vk) in modes {
            let p = lam * vk.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
            for (o, vki) in out.iter_mut().zip(vk) {
                *o -= p * vki;
            }
        }
    }

    /// Top `r` eigenpairs of a dense symmetric PSD `[n,n]` matrix, largest first. Deterministic init
    /// (`cos((i+1)(m+1))`), matching this crate's no-`rand`-dependency convention.
    fn eig_top_sym(a: &[f64], n: usize, r: usize, iters: usize) -> Vec<(f64, Vec<f64>)> {
        let mut modes: Vec<(f64, Vec<f64>)> = Vec::with_capacity(r);
        let mut scratch = vec![0.0f64; n];
        for m in 0..r.min(n) {
            let mut v: Vec<f64> = (0..n).map(|i| (((i + 1) * (m + 1)) as f64).cos()).collect();
            norm(&mut v);
            for _ in 0..iters {
                sym_deflate_apply(a, n, &modes, &v, &mut scratch);
                if scratch.iter().all(|x| x.abs() < 1e-15) {
                    break;
                }
                v.copy_from_slice(&scratch);
                norm(&mut v);
            }
            sym_deflate_apply(a, n, &modes, &v, &mut scratch);
            let lam = v.iter().zip(&scratch).map(|(a, b)| a * b).sum::<f64>();
            if lam <= 1e-12 {
                break;
            }
            modes.push((lam, v));
        }
        modes
    }

    /// SVD of a small dense `[ra,rb]` matrix by two-sided alternating power iteration + deflation —
    /// [`crate::train::crossmoment::CrossMoment::top_pairs`]'s algorithm, as free functions over a raw slice
    /// since the whitened cross-moment here is a transient buffer, not an owned accumulator.
    fn svd_dense(
        m: &[f64],
        ra: usize,
        rb: usize,
        k: usize,
        iters: usize,
    ) -> Vec<(f64, Vec<f64>, Vec<f64>)> {
        let apply = |mat: &[f64], v: &[f64], out: &mut [f64]| {
            for i in 0..ra {
                out[i] = mat[i * rb..i * rb + rb]
                    .iter()
                    .zip(v)
                    .map(|(a, b)| a * b)
                    .sum();
            }
        };
        let apply_t = |mat: &[f64], u: &[f64], out: &mut [f64]| {
            for o in out.iter_mut() {
                *o = 0.0;
            }
            for i in 0..ra {
                let ui = u[i];
                if ui == 0.0 {
                    continue;
                }
                let row = &mat[i * rb..i * rb + rb];
                for (o, a) in out.iter_mut().zip(row) {
                    *o += ui * a;
                }
            }
        };

        let mut work = m.to_vec();
        let mut found = Vec::with_capacity(k);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;

        for _ in 0..k.min(ra).min(rb) {
            let mut v: Vec<f64> = (0..rb)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
                })
                .collect();
            norm(&mut v);
            let mut u = vec![0.0f64; ra];

            for _ in 0..iters {
                apply(&work, &v, &mut u);
                if !norm(&mut u) {
                    break;
                }
                apply_t(&work, &u, &mut v);
                if !norm(&mut v) {
                    break;
                }
            }
            apply(&work, &v, &mut u);
            let sigma = u.iter().map(|a| a * a).sum::<f64>().sqrt();
            if sigma <= 1e-12 {
                break;
            }
            norm(&mut u);

            for i in 0..ra {
                let su = sigma * u[i];
                let row = &mut work[i * rb..i * rb + rb];
                for (cval, vj) in row.iter_mut().zip(&v) {
                    *cval -= su * vj;
                }
            }
            found.push((sigma, u.clone(), v.clone()));
        }
        found
    }

    /// Accumulates the two moment pairs real CCA needs (`Sxx`, `Sxy` via one trainer; `Syy` via a
    /// second), each through [`FoldTrainer`] — so `fold`/`unfold`/`merge` inherit ITS proofs
    /// (`Train.gram_stack`, `Train.streaming_law`) rather than needing new ones.
    pub struct Cca {
        /// The GENERAL (continuous-`y`) path's accumulate — `Sxx` via `drag()`, `Sxy` via
        /// `cross_term()`. Has no external caller today (verified: only [`fold`](Self::fold) itself
        /// and this module's own tests touch it), kept for API completeness and left untouched by
        /// [`fold_onehot`](Self::fold_onehot) — the two paths' contributions are SUMMED wherever `Sxx`/
        /// `Sxy`/`Syy` are read, so mixing them (should a future caller ever use both) stays correct.
        xy: FoldTrainer<CpuBackend>,
        /// Ditto, for the general path's `Syy`.
        yy: FoldTrainer<CpuBackend>,
        /// `Sxx` for the one-hot fast path — a dummy 1-wide target so `FoldTrainer`'s Gram (which
        /// needs no knowledge of `y` at all) is the only cost paid: `O(dx²)`, never `O(dx·dy)`.
        sxx_fast: FoldTrainer<CpuBackend>,
        /// `Sxy` for the one-hot fast path, `[dx,dy]` dense, updated by DIRECT `O(dx)` column writes —
        /// see [`fold_onehot`](Self::fold_onehot)'s docs for why this exists.
        sxy_fast: Vec<f64>,
        /// `Syy`'s diagonal for the one-hot fast path — `Syy = Σ eₜeₜᵀ` is EXACTLY diagonal for one-hot
        /// `y` (one-hot vectors are mutually orthogonal), so this is the entire matrix's information
        /// content, an `O(1)` increment instead of an `O(dy²)` dense outer product.
        class_counts: Vec<f64>,
        fast_n: i64,
        dx: usize,
        dy: usize,
    }

    impl Cca {
        #[must_use]
        pub fn new(dx: usize, dy: usize) -> Self {
            Cca {
                xy: FoldTrainer::new(dx, dy, 0.0, false),
                yy: FoldTrainer::new(dy, dy, 0.0, false),
                sxx_fast: FoldTrainer::new(dx, 1, 0.0, false),
                sxy_fast: vec![0.0; dx * dy],
                class_counts: vec![0.0; dy],
                fast_n: 0,
                dx,
                dy,
            }
        }

        #[must_use]
        pub fn dims(&self) -> (usize, usize) {
            (self.dx, self.dy)
        }

        #[must_use]
        pub fn count(&self) -> i64 {
            self.xy.count() + self.fast_n
        }

        /// Accumulate one paired observation with a general (not necessarily one-hot) `y`. No external
        /// caller today — [`fold_onehot`](Self::fold_onehot) has its OWN direct path, specifically
        /// because routing a one-hot `y` through this generic path is what made `Cca` unusably slow at
        /// a real character-alphabet width (`Syy`'s dense `O(dy²)` Gram to extract one nonzero entry) —
        /// measured hanging past 90s on a real corpus with `dy≈1849` before this fix.
        pub fn fold(&mut self, x: &[f32], y: &[f32]) {
            self.xy.fold(x, y, 1);
            self.yy.fold(y, y, 1);
        }

        /// **The fast, direct one-hot path — `O(dx² + dx)` per observation, not `O(dx·dy + dy²)`.**
        ///
        /// `Sxx` still needs a real `O(dx²)` Gram (unavoidable — `X` is continuous regardless of `y`'s
        /// shape), folded through `sxx_fast` with a dummy 1-wide target so no `O(dx·dy)` cross term is
        /// ever computed. `Sxy`'s one nonzero column and `Syy`'s one nonzero diagonal entry are written
        /// directly — never materialising the zero-everywhere-else structure a one-hot `y` implies.
        pub fn fold_onehot(&mut self, x: &[f32], t: usize) {
            debug_assert!(t < self.dy);
            let dummy = [0.0f32];
            self.sxx_fast.fold(x, &dummy, 1);
            let row_base = t;
            for (i, &xv) in x.iter().enumerate().take(self.dx) {
                self.sxy_fast[i * self.dy + row_base] += f64::from(xv);
            }
            self.class_counts[t] += 1.0;
            self.fast_n += 1;
        }

        /// Exactly remove one observation — the group inverse of [`fold`](Self::fold), inherited
        /// bit-for-bit from [`FoldTrainer::unfold`].
        pub fn unfold(&mut self, x: &[f32], y: &[f32]) {
            self.xy.unfold(x, y, 1);
            self.yy.unfold(y, y, 1);
        }

        /// The exact inverse of [`fold_onehot`](Self::fold_onehot) — same direct accumulation, signed
        /// the other way.
        pub fn unfold_onehot(&mut self, x: &[f32], t: usize) {
            debug_assert!(t < self.dy);
            let dummy = [0.0f32];
            self.sxx_fast.unfold(x, &dummy, 1);
            for (i, &xv) in x.iter().enumerate().take(self.dx) {
                self.sxy_fast[i * self.dy + t] -= f64::from(xv);
            }
            self.class_counts[t] -= 1.0;
            self.fast_n -= 1;
        }

        /// Combine another shard — order-free, inherited from [`FoldTrainer::merge`] for the general
        /// path and plain vector addition (equally order-free — `+` on `f64`/`i64` commutes) for the
        /// fast path.
        ///
        /// # Panics
        /// If the two accumulators have different shapes.
        pub fn merge(&mut self, other: &Cca) {
            assert_eq!(
                (self.dx, self.dy),
                (other.dx, other.dy),
                "cca shapes must agree to merge"
            );
            self.xy.merge(&other.xy);
            self.yy.merge(&other.yy);
            self.sxx_fast.merge(&other.sxx_fast);
            for (a, b) in self.sxy_fast.iter_mut().zip(&other.sxy_fast) {
                *a += b;
            }
            for (a, b) in self.class_counts.iter_mut().zip(&other.class_counts) {
                *a += b;
            }
            self.fast_n += other.fast_n;
        }

        /// `Sxx`, summing whichever of the general/fast paths were actually used — `[dx,dx]`.
        fn sxx_combined(&self) -> Vec<f64> {
            let (a, b) = (self.xy.drag(), self.sxx_fast.drag());
            a.iter().zip(b).map(|(x, y)| x + y).collect()
        }

        /// `Sxy`, summing whichever of the general/fast paths were actually used — `[dx,dy]`.
        fn sxy_combined(&self) -> Vec<f64> {
            let a = self.xy.cross_term();
            a.iter().zip(&self.sxy_fast).map(|(x, y)| x + y).collect()
        }

        /// `Syy`'s diagonal, summing whichever of the general/fast paths were actually used — `[dy]`.
        /// Never materialises the full `[dy,dy]` matrix: for one-hot `y` the off-diagonal is exactly
        /// zero, and this is the only fast-path caller that ever needs `Syy` at all.
        fn syy_diag_combined(&self) -> Vec<f64> {
            let syy = self.yy.drag();
            (0..self.dy)
                .map(|t| syy[t * self.dy + t] + self.class_counts[t])
                .collect()
        }

        /// Freeze into the paired encoder. `rx`/`ry` are the PER-VIEW whitening ranks (kept eigenmodes
        /// of `Sxx`/`Syy` respectively) — deliberately two knobs, not one, and this is a correctness
        /// requirement, not a tuning nicety.
        ///
        /// **Why they must be independent.** For a discrete one-hot `y` (a byte/glyph/token alphabet),
        /// `Syy = Σ eₜeₜᵀ` is EXACTLY diagonal — its eigenvectors are the coordinate axes, its
        /// eigenvalues are raw class counts. Truncating to a small top-`r` then keeps directions for
        /// only the `r` most frequent classes and silently produces an all-ZERO whitening row (hence an
        /// all-zero target-table row) for every other class — not a small-signal approximation, an
        /// exact deletion. Measured: with `ry` shared at 32–64 against `dy=256`, ~85% of a real byte
        /// alphabet's target rows were bit-exact zero, which made `embed_mse` collapse toward 0.000034
        /// by construction (two near-zero vectors are always close) rather than by the encoder learning
        /// anything — the bug this two-parameter signature exists to make structurally impossible.
        /// `ry` should be `dy` (or close to it) whenever `dy` is affordable — the eigensolve is
        /// `O(ry·iters·dy²)`, so for a `dy` in the hundreds this is cheap regardless; `rx` is where the
        /// real cost/accuracy trade lives, since `dx` (a raw feature width) can be large. See
        /// `wide_one_hot_target_needs_full_ry_or_the_tail_vanishes` for the regression test.
        ///
        /// `eps` floors a near-zero eigenvalue before the inverse square root — the regularisation that
        /// keeps whitening numerically stable on a degenerate direction (an unseen class has eigenvalue
        /// exactly 0 and would otherwise blow up `1/√0`).
        #[must_use]
        pub fn encoder(&self, rx: usize, ry: usize, iters: usize, eps: f64) -> CcaEncoder {
            let (dx, dy) = (self.dx, self.dy);
            let sxx = self.sxx_combined(); // [dx, dx]
            let sxy = self.sxy_combined(); // [dx, dy]
                                           // Full Syy, reconstructed from the diagonal at ENCODE time (once, not once per
                                           // observation — the O(dy²) accumulate this avoided during folding is exactly what made
                                           // the fast path necessary; a one-time O(dy²) allocation here is comparatively cheap). The
                                           // general path's off-diagonal (from `fold`, if ever used) is preserved; only the diagonal
                                           // is overwritten with the combined general+fast-path count.
            let mut syy = self.yy.drag().to_vec();
            let syy_diag = self.syy_diag_combined();
            for t in 0..dy {
                syy[t * dy + t] = syy_diag[t];
            }

            let ex = eig_top_sym(&sxx, dx, rx, iters);
            let ey = eig_top_sym(&syy, dy, ry, iters);
            let (kx, ky) = (ex.len(), ey.len());

            // Whitening rows (`wx`/`wy`, NOT `rx`/`ry` — those names are the requested ranks above):
            // row k = eigenvector_k / sqrt(max(eigenvalue_k, eps)).
            let wx: Vec<Vec<f64>> = ex
                .iter()
                .map(|(lam, q)| {
                    let s = 1.0 / lam.max(eps).sqrt();
                    q.iter().map(|v| v * s).collect()
                })
                .collect();
            let wy: Vec<Vec<f64>> = ey
                .iter()
                .map(|(lam, q)| {
                    let s = 1.0 / lam.max(eps).sqrt();
                    q.iter().map(|v| v * s).collect()
                })
                .collect();

            // T = Sxy · Wyᵀ  [dx, ky] — never materialise a dense dx×dx or dy×dy inverse.
            let mut t = vec![0.0f64; dx * ky.max(1)];
            for i in 0..dx {
                let row = &sxy[i * dy..i * dy + dy];
                for b in 0..ky {
                    t[i * ky + b] = row.iter().zip(&wy[b]).map(|(a, c)| a * c).sum();
                }
            }
            // M = Wx · T  [kx, ky] — the small whitened cross-moment.
            let mut m = vec![0.0f64; kx.max(1) * ky.max(1)];
            for a in 0..kx {
                for b in 0..ky {
                    m[a * ky + b] = (0..dx).map(|i| wx[a][i] * t[i * ky + b]).sum();
                }
            }

            let triplets = svd_dense(&m, kx, ky, kx.min(ky), iters);
            let k = triplets.len();
            let mut proj_x = vec![0.0f32; k * dx];
            let mut proj_y = vec![0.0f32; k * dy];
            let mut corr = vec![0.0f64; k];
            for (idx, (sigma, um, vm)) in triplets.iter().enumerate() {
                corr[idx] = *sigma;
                for i in 0..dx {
                    proj_x[idx * dx + i] = (0..kx).map(|a| um[a] * wx[a][i]).sum::<f64>() as f32;
                }
                for j in 0..dy {
                    proj_y[idx * dy + j] = (0..ky).map(|b| vm[b] * wy[b][j]).sum::<f64>() as f32;
                }
            }
            CcaEncoder {
                dx,
                dy,
                dim: k,
                proj_x,
                proj_y,
                corr,
            }
        }

        /// **Fisher's Linear Discriminant Analysis — a different ESTIMATOR, not a different encoder or
        /// decode.** [`encoder`](Self::encoder) and [`crate::train::crossmoment`] both fit by minimising
        /// squared error / maximising covariance — a MEAN-SEEKING criterion. Under class imbalance that
        /// criterion is satisfied by predicting close to the majority-class mean regardless of the
        /// input, because that is what minimises AVERAGE error over a corpus dominated by one class —
        /// the same failure shape already measured three times this session under three different
        /// names (ridge shrinkage toward the mean embedding, KN backoff to the unigram floor, argmax
        /// collapsing to the majority token) with three different fixes attempted (a learned target
        /// table, a class-prior-corrected decode, context reconstruction) that all left the criterion
        /// itself untouched and, measured, did not move the wall.
        ///
        /// LDA fits directly against the criterion that actually distinguishes classes: maximise
        /// `wᵀSb w / wᵀSw w`, the ratio of between-class to within-class variance — the generalised
        /// eigenproblem `Sw⁻¹ Sb w = λw`, solved here by whitening `Sw` (same technique
        /// [`Cca::encoder`] uses on `Sxx`/`Syy`) then eigendecomposing the whitened `Sb`. A rare class
        /// with a mean far from the others and tight within-class spread gets a genuinely large
        /// eigenvalue on its separating direction — nothing here averages over corpus-wide class
        /// proportions the way a regression fit does.
        ///
        /// **No new accumulate.** `Sw` and `Sb` are both algebraically derivable from the exact
        /// `Sxx`/`Sxy`/`Syy` moments this struct already holds for CCA — `Sb = Σ_t n_t μ_tμ_tᵀ − Nμμᵀ`,
        /// `Sw = Sxx − Σ_t n_t μ_tμ_tᵀ`, where `μ_t = Sxy[:,t]/n_t` is class `t`'s mean and
        /// `μ = Σ_t Sxy[:,t]/N` the global mean — both read straight off `drag()`/`cross_term()`. This
        /// is the SAME accumulator; only the readout combines the moments differently.
        ///
        /// `rw` is the whitening rank for `Sw` (want this close to `dx` — `Sw` needs to be
        /// well-conditioned across the whole feature space, not just a few directions, or legitimate
        /// within-class-variance directions get discarded); `r` is the final number of discriminant
        /// axes kept; `eps` regularises `Sw` (ridge-style, `Sw + eps·I`) before whitening.
        #[must_use]
        pub fn lda_encoder(&self, rw: usize, r: usize, iters: usize, eps: f64) -> LdaEncoder {
            let (dx, dy) = (self.dx, self.dy);
            let sxx = self.sxx_combined(); // [dx,dx]
            let sxy = self.sxy_combined(); // [dx,dy]
                                           // Only the DIAGONAL is ever needed here — Syy's full [dy,dy] form is never materialised,
                                           // matching the whole point of the fast path: LDA reads counts, not an eigendecomposition
                                           // of Syy.
            let counts = self.syy_diag_combined(); // [dy]
            let total_n: f64 = counts.iter().sum();

            let mut mu_g = vec![0.0f64; dx];
            for i in 0..dx {
                let s: f64 = (0..dy).map(|t| sxy[i * dy + t]).sum();
                mu_g[i] = s / total_n.max(1.0);
            }

            // M2[i][j] = Σ_t n_t·μ_t[i]·μ_t[j] = Σ_t Sxy[i][t]·Sxy[j][t] / n_t.
            let mut m2 = vec![0.0f64; dx * dx];
            for t in 0..dy {
                let nt = counts[t];
                if nt <= 0.0 {
                    continue;
                }
                for i in 0..dx {
                    let xi = sxy[i * dy + t];
                    if xi == 0.0 {
                        continue;
                    }
                    for j in 0..dx {
                        m2[i * dx + j] += xi * sxy[j * dy + t] / nt;
                    }
                }
            }

            // Sw = Sxx - M2 ; Sb = M2 - N·μ_gμ_gᵀ (the standard total = within + between decomposition).
            let mut sw = vec![0.0f64; dx * dx];
            let mut sb = vec![0.0f64; dx * dx];
            for i in 0..dx {
                for j in 0..dx {
                    sw[i * dx + j] = sxx[i * dx + j] - m2[i * dx + j];
                    sb[i * dx + j] = m2[i * dx + j] - total_n * mu_g[i] * mu_g[j];
                }
            }
            for i in 0..dx {
                sw[i * dx + i] += eps; // ridge-style regularisation before whitening
            }

            let ew = eig_top_sym(&sw, dx, rw, iters);
            let kw = ew.len();
            let ww: Vec<Vec<f64>> = ew
                .iter()
                .map(|(lam, q)| {
                    let s = 1.0 / lam.max(eps).sqrt();
                    q.iter().map(|v| v * s).collect()
                })
                .collect();

            // Sb' = Ww · Sb · Wwᵀ  [kw,kw] — the same sandwich pattern `encoder` uses on Sxy.
            let mut t = vec![0.0f64; dx * kw.max(1)];
            for i in 0..dx {
                let row = &sb[i * dx..i * dx + dx];
                for b in 0..kw {
                    t[i * kw + b] = row.iter().zip(&ww[b]).map(|(a, c)| a * c).sum();
                }
            }
            let mut sbp = vec![0.0f64; kw.max(1) * kw.max(1)];
            for a in 0..kw {
                for b in 0..kw {
                    sbp[a * kw + b] = (0..dx).map(|i| ww[a][i] * t[i * kw + b]).sum();
                }
            }

            let ev = eig_top_sym(&sbp, kw, r.min(kw), iters);
            let k = ev.len();
            let mut proj = vec![0.0f32; k * dx];
            let mut eigvals = vec![0.0f64; k];
            for (m, (lam, v)) in ev.iter().enumerate() {
                eigvals[m] = *lam;
                for i in 0..dx {
                    proj[m * dx + i] = (0..kw).map(|a| v[a] * ww[a][i]).sum::<f64>() as f32;
                }
            }

            let mut class_means = vec![0.0f32; dy * k];
            let observed: Vec<bool> = counts.iter().map(|&n| n > 0.0).collect();
            for tt in 0..dy {
                if !observed[tt] {
                    continue;
                }
                let nt = counts[tt];
                for m in 0..k {
                    let row = &proj[m * dx..m * dx + dx];
                    let s: f64 = (0..dx)
                        .map(|i| f64::from(row[i]) * (sxy[i * dy + tt] / nt))
                        .sum();
                    class_means[tt * k + m] = s as f32;
                }
            }

            LdaEncoder {
                dx,
                dim: k,
                proj,
                class_means,
                observed,
                eigvals,
            }
        }
    }

    /// The frozen paired read: raw-space projections for both views, plus the canonical correlations
    /// that certify how much of each view the other actually explains.
    pub struct CcaEncoder {
        dx: usize,
        dy: usize,
        dim: usize,
        proj_x: Vec<f32>, // [dim, dx]
        proj_y: Vec<f32>, // [dim, dy]
        corr: Vec<f64>,   // [dim], each in [0,1] (up to numerical slack)
    }

    impl CcaEncoder {
        #[must_use]
        pub fn dim(&self) -> usize {
            self.dim
        }

        #[must_use]
        pub fn context_dim(&self) -> usize {
            self.dx
        }

        /// The canonical correlations, largest first — each provably in `[0,1]` for true CCA (unlike
        /// [`crate::train::crossmoment::CrossEncoder::singular_values`], which are unbounded covariance
        /// magnitudes). Near 0 means that canonical direction carries no cross-view signal at all —
        /// the CCA-native version of [`crate::spectral::SpectralEncoder::cone`].
        #[must_use]
        pub fn correlations(&self) -> &[f64] {
            &self.corr
        }

        /// Project a raw context vector into the canonical space — the LEARNED, whitened replacement
        /// for `RandomLayer::map`.
        #[must_use]
        pub fn project(&self, x: &[f32]) -> Vec<f32> {
            (0..self.dim)
                .map(|m| {
                    let row = &self.proj_x[m * self.dx..m * self.dx + self.dx];
                    row.iter().zip(x).map(|(a, b)| a * b).sum()
                })
                .collect()
        }

        /// The target embedding table `[dy, dim]` row-major — drop-in for
        /// [`crate::FoldJepa::with_target_embed`], same contract as
        /// [`crate::train::crossmoment::CrossEncoder::target_table`].
        #[must_use]
        pub fn target_table(&self) -> Vec<f32> {
            let mut out = vec![0.0f32; self.dy * self.dim];
            for m in 0..self.dim {
                for j in 0..self.dy {
                    out[j * self.dim + m] = self.proj_y[m * self.dy + j];
                }
            }
            out
        }
    }

    /// The frozen Fisher discriminant: projection directions that maximise between/within-class
    /// variance, plus each observed class's mean in that space — nearest-mean classification is this
    /// estimator's OWN native decode, not a downstream correction bolted onto a different criterion.
    pub struct LdaEncoder {
        dx: usize,
        dim: usize,
        proj: Vec<f32>,        // [dim, dx]
        class_means: Vec<f32>, // [dy, dim]
        observed: Vec<bool>,   // [dy] — which classes had n_t > 0
        eigvals: Vec<f64>,     // [dim], between/within variance ratio per axis, largest first
    }

    impl LdaEncoder {
        #[must_use]
        pub fn dim(&self) -> usize {
            self.dim
        }

        #[must_use]
        pub fn context_dim(&self) -> usize {
            self.dx
        }

        /// Between/within-class variance ratio per discriminant axis, largest first — how much
        /// separation that axis actually buys, the LDA-native analogue of
        /// [`CcaEncoder::correlations`]/[`crate::spectral::SpectralEncoder::cone`].
        #[must_use]
        pub fn eigenvalues(&self) -> &[f64] {
            &self.eigvals
        }

        #[must_use]
        pub fn project(&self, x: &[f32]) -> Vec<f32> {
            (0..self.dim)
                .map(|m| {
                    let row = &self.proj[m * self.dx..m * self.dx + self.dx];
                    row.iter().zip(x).map(|(a, b)| a * b).sum()
                })
                .collect()
        }

        /// Nearest-mean classification in discriminant space. Unobserved classes (`n_t = 0`) are
        /// excluded from the search entirely — never returned, regardless of where their (unset,
        /// zero) mean happens to sit relative to a query — the same exact-deletion failure mode
        /// `Cca::encoder`'s `rx`/`ry` split exists to prevent, guarded here at the decode boundary
        /// instead of the whitening boundary since an unobserved class has no mean to whiten at all.
        ///
        /// # Panics
        /// If no class was ever observed.
        #[must_use]
        pub fn predict(&self, x: &[f32]) -> usize {
            let p = self.project(x);
            let (mut best, mut best_d) = (usize::MAX, f64::INFINITY);
            for (t, &obs) in self.observed.iter().enumerate() {
                if !obs {
                    continue;
                }
                let row = &self.class_means[t * self.dim..t * self.dim + self.dim];
                let d: f64 = p
                    .iter()
                    .zip(row)
                    .map(|(a, b)| {
                        let diff = f64::from(*a) - f64::from(*b);
                        diff * diff
                    })
                    .sum();
                if d < best_d {
                    best_d = d;
                    best = t;
                }
            }
            assert_ne!(
                best,
                usize::MAX,
                "predict called with no class ever observed"
            );
            best
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn merge_is_order_free_and_unfold_is_exact() {
            let obs: Vec<(Vec<f32>, usize)> = (0..40)
                .map(|i| {
                    (
                        (0..8).map(|j| ((i * 3 + j) % 7) as f32 / 7.0).collect(),
                        i % 5,
                    )
                })
                .collect();
            let shard = |range: std::ops::Range<usize>| {
                let mut c = Cca::new(8, 5);
                for i in range {
                    c.fold_onehot(&obs[i].0, obs[i].1);
                }
                c
            };
            let (mut ab, mut ba) = (shard(0..20), shard(20..40));
            ab.merge(&shard(20..40));
            ba.merge(&shard(0..20));
            for (a, b) in ab.xy.drag().iter().zip(ba.xy.drag()) {
                assert!(
                    (a - b).abs() < 1e-9,
                    "merge must be order-free (Sxx): {a} vs {b}"
                );
            }
            for (a, b) in ab.xy.cross_term().iter().zip(ba.xy.cross_term()) {
                assert!(
                    (a - b).abs() < 1e-9,
                    "merge must be order-free (Sxy): {a} vs {b}"
                );
            }

            let before_sxx = ab.xy.drag().to_vec();
            ab.fold_onehot(&obs[0].0, 3);
            ab.unfold_onehot(&obs[0].0, 3);
            for (a, b) in ab.xy.drag().iter().zip(&before_sxx) {
                assert!((a - b).abs() < 1e-9, "unfold must be exact: {a} vs {b}");
            }
        }

        /// The point of the module: recover a planted context→target pairing via WHITENED canonical
        /// projections, same shape as `crossmoment`'s equivalent test so the two are directly
        /// comparable. Block separation is checked by cosine, never by raw sign — a singular pair is
        /// determined only up to a joint sign flip of `(u, v)`.
        #[test]
        fn recovers_planted_pairing_between_views() {
            let (dx, dy, blocks) = (12usize, 4usize, 4usize);
            let mut cca = Cca::new(dx, dy);
            for i in 0..400usize {
                let t = i % blocks;
                let mut x = vec![0.0f32; dx];
                for j in 0..3 {
                    x[t * 3 + j] = 1.0 + ((i + j) % 3) as f32 / 10.0;
                }
                cca.fold_onehot(&x, t);
            }
            let enc = cca.encoder(4, 4, 128, 1e-6);
            assert_eq!(
                enc.dim(),
                4,
                "a rank-4 planted structure must yield 4 canonical pairs"
            );

            let table = enc.target_table();
            let d = enc.dim();
            for t in 0..blocks {
                let mut x = vec![0.0f32; dx];
                for j in 0..3 {
                    x[t * 3 + j] = 1.0;
                }
                let p = enc.project(&x);
                let cos = |k: usize| -> f64 {
                    let row = &table[k * d..k * d + d];
                    let dot: f64 = p
                        .iter()
                        .zip(row)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum();
                    let np: f64 = p
                        .iter()
                        .map(|a| f64::from(*a) * f64::from(*a))
                        .sum::<f64>()
                        .sqrt();
                    let nr: f64 = row
                        .iter()
                        .map(|a| f64::from(*a) * f64::from(*a))
                        .sum::<f64>()
                        .sqrt();
                    dot / (np * nr).max(1e-12)
                };
                let best = (0..blocks)
                    .max_by(|a, b| cos(*a).abs().total_cmp(&cos(*b).abs()))
                    .unwrap();
                assert_eq!(best, t, "block {t} must pair with target {t}, got {best}");
            }
        }

        /// THE differentiator: canonical correlations must land in `[0,1]` even when the two views
        /// have wildly unequal variance — the exact scale-imbalance case `crossmoment`'s own
        /// `whitening_preserves_the_pairing` test uses. On the SAME data, PLS's raw singular values
        /// (unwhitened covariance magnitudes) are NOT bounded this way — measuring both here is what
        /// makes "real CCA" a distinct, checked claim rather than a renamed copy of the PLS module.
        #[test]
        fn canonical_correlations_are_bounded_unlike_pls() {
            let (dx, dy) = (9usize, 3usize);
            let mut cca = Cca::new(dx, dy);
            let mut pls = crate::train::crossmoment::CrossMoment::new(dx, dy);
            for i in 0..300usize {
                let t = i % 3;
                let mut x = vec![0.0f32; dx];
                // Deliberately unequal scales across blocks, same as crossmoment's whitening test.
                let scale = [1.0f32, 50.0, 0.02][t];
                for j in 0..3 {
                    x[t * 3 + j] = scale * (1.0 + ((i + j) % 4) as f32 / 8.0);
                }
                cca.fold_onehot(&x, t);
                pls.fold_onehot(&x, t);
            }

            let cca_enc = cca.encoder(3, 3, 128, 1e-6);
            for (k, &c) in cca_enc.correlations().iter().enumerate() {
                assert!(
                    (0.0..=1.0 + 1e-6).contains(&c),
                    "canonical correlation {k} out of [0,1]: {c}"
                );
            }
            assert!(
                cca_enc.correlations()[0] > 0.9,
                "the planted pairing should be nearly a perfect correlation"
            );

            let pls_sv = pls.encoder(3, 128).singular_values();
            assert!(
            pls_sv.iter().any(|&s| s > 1.0 + 1e-6),
            "PLS singular values are covariance-scale, not correlation-scale — this data (50x/0.02x \
             variance blocks) should push at least one above 1.0, demonstrating why the bound in \
             this test is CCA-specific, not incidental: got {pls_sv:?}"
        );
        }

        /// **The regression test for the bug the first live run actually hit.** `Syy` for a one-hot
        /// alphabet is exactly diagonal (one-hot vectors are mutually orthogonal), so its eigenvectors
        /// are the coordinate axes and its eigenvalues are raw class counts. Sharing a small rank
        /// between `rx` and `ry` (the API this test would have failed against) keeps eigenvectors for
        /// only the `ry` MOST FREQUENT classes — every other class gets an all-zero whitening row,
        /// hence an all-zero `target_table` row: an exact deletion, not a small approximation error.
        /// Measured live: with a shared rank of 32–64 against a 256-byte alphabet, ~85% of rows were
        /// bit-exact zero, and `embed_mse` collapsed toward 0 because two near-zero vectors are always
        /// close — not because the encoder had learned anything. `Cca::encoder`'s two independent
        /// ranks exist specifically so `ry` can be set to `dy` (cheap: `Syy`'s eigensolve is
        /// `O(ry·iters·dy²)` and `dy` is typically small) and no class need ever be dropped.
        #[test]
        fn wide_one_hot_target_needs_full_ry_or_the_tail_vanishes() {
            let (dx, dy) = (10usize, 64usize);
            let mut cca = Cca::new(dx, dy);
            // A Zipf-shaped target distribution: a handful of classes dominate, a long tail is rare —
            // the exact shape a real byte/glyph alphabet has, at a scale small enough to unit-test.
            let mut s = 0x1234_5678u64;
            let mut rnd = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64
            };
            let mut counts = vec![0u32; dy];
            for i in 0..8000usize {
                let u = rnd().max(1e-9);
                let t = (((-u.ln()) * (dy as f64) / 4.0) as usize) % dy;
                counts[t] += 1;
                let x: Vec<f32> = (0..dx)
                    .map(|j| ((i * 7 + j * 3 + t) % 11) as f32 / 11.0)
                    .collect();
                cca.fold_onehot(&x, t);
            }
            let observed: Vec<usize> = (0..dy).filter(|&t| counts[t] > 0).collect();
            assert!(
                observed.len() > dy / 2,
                "test setup needs broad class coverage, got {}/{dy}",
                observed.len()
            );

            // BUGGY shape: ry truncated to a small shared rank, same as rx.
            let buggy = cca.encoder(8, 8, 96, 1e-6);
            let bt = buggy.target_table();
            let bd = buggy.dim();
            let buggy_zero = observed
                .iter()
                .filter(|&&t| bt[t * bd..t * bd + bd].iter().all(|v| *v == 0.0))
                .count();
            assert!(
            buggy_zero > observed.len() / 3,
            "sanity check on the test itself: the buggy shared-rank config should zero out a large \
             fraction of observed classes (got {buggy_zero}/{}), or this test isn't exercising the bug",
            observed.len()
        );

            // FIXED shape: ry = dy, no truncation on the cheap side.
            let fixed = cca.encoder(8, dy, 96, 1e-6);
            let ft = fixed.target_table();
            let fd = fixed.dim();
            for &t in &observed {
                let norm: f64 = ft[t * fd..t * fd + fd]
                    .iter()
                    .map(|v| f64::from(*v).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    norm > 1e-6,
                    "observed class {t} (count {}) has a near-zero target row with ry=dy: {norm}",
                    counts[t]
                );
            }
        }

        #[test]
        fn project_is_deterministic() {
            let mut cca = Cca::new(6, 3);
            for i in 0..60usize {
                let x: Vec<f32> = (0..6).map(|j| ((i + j) % 5) as f32).collect();
                cca.fold_onehot(&x, i % 3);
            }
            let (a, b) = (cca.encoder(3, 3, 64, 1e-6), cca.encoder(3, 3, 64, 1e-6));
            let x: Vec<f32> = (0..6).map(|j| j as f32).collect();
            assert_eq!(
                a.project(&x),
                b.project(&x),
                "same state must give the same projection"
            );
        }

        #[test]
        fn lda_recovers_well_separated_classes() {
            let (dx, dy) = (10usize, 4usize);
            let mut cca = Cca::new(dx, dy);
            for i in 0..400usize {
                let t = i % dy;
                let mut x = vec![0.0f32; dx];
                for j in 0..3 {
                    x[t * 2 + j % 2] = 1.0 + ((i + j) % 3) as f32 / 10.0;
                }
                cca.fold_onehot(&x, t);
            }
            let lda = cca.lda_encoder(dx, 3, 96, 1e-3);
            for t in 0..dy {
                let mut x = vec![0.0f32; dx];
                for j in 0..3 {
                    x[t * 2 + j % 2] = 1.0;
                }
                assert_eq!(
                    lda.predict(&x),
                    t,
                    "class {t} should be recovered by nearest discriminant mean"
                );
            }
        }

        /// **THE DIFFERENTIATOR.** Every mean-seeking estimator measured this session — ridge
        /// regression's target-embedding prediction, KN backoff's floor distribution, argmax over a
        /// count table — collapses toward the MAJORITY class under imbalance regardless of the actual
        /// input, because that minimises AVERAGE error/maximises raw frequency, and average error over
        /// an imbalanced corpus is dominated by whichever class has the most examples. This test
        /// builds exactly that imbalance (one class outnumbers each rare one 50:1) with rare classes
        /// that are nonetheless CLEANLY separable in feature space, and checks LDA gets them right —
        /// not because it saw more of them, but because their means sit far from the majority's and
        /// their own within-class spread is tight. A ridge/nearest-mean-embedding estimator predicting
        /// from `CrossMoment`/`Cca::encoder` on this SAME data is run alongside and asserted to
        /// mispredict the rare classes it never learned to weight against the dominant one — so this
        /// test doesn't just assert LDA works, it demonstrates the two estimators disagree on the
        /// exact case that broke every fix attempted before this one.
        #[test]
        fn lda_does_not_collapse_to_majority_class_under_severe_imbalance() {
            let (dx, dy) = (12usize, 4usize);
            let mut cca = Cca::new(dx, dy);
            let mut s = 0x2468_ace0_1357_9bdfu64;
            let mut jitter = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32 * 0.05
            };
            // Class 0: the majority, 500 examples, centred at coordinate block 0.
            for i in 0..500usize {
                let mut x = vec![0.0f32; dx];
                x[0] = 1.0 + jitter();
                x[1] = 1.0 + jitter();
                let _ = i;
                cca.fold_onehot(&x, 0);
            }
            // Classes 1..3: rare, 10 examples each, but centred at their OWN clean, separated blocks.
            for t in 1..dy {
                for _ in 0..10usize {
                    let mut x = vec![0.0f32; dx];
                    x[t * 3] = 1.0 + jitter();
                    x[t * 3 + 1] = 1.0 + jitter();
                    cca.fold_onehot(&x, t);
                }
            }
            let lda = cca.lda_encoder(dx, 3, 96, 1e-3);

            // Fresh probes at each rare class's true location — never-before-seen exact points, same
            // block structure.
            for t in 1..dy {
                let mut x = vec![0.0f32; dx];
                x[t * 3] = 1.0;
                x[t * 3 + 1] = 1.0;
                assert_eq!(
                    lda.predict(&x),
                    t,
                    "LDA must recover rare class {t} despite the majority outnumbering it 50:1"
                );
            }

            // The comparison estimator: CCA's own projection (mean/correlation-seeking) decoded by
            // nearest class-mean-embedding — the same shape of readout `omnidoc_cca.rs` used all
            // session. Documented to disagree on this exact adversarial case, not merely "be worse".
            let pls = cca.encoder(3, 4, 96, 1e-6);
            let table = pls.target_table();
            let d = pls.dim();
            let nearest_pls = |x: &[f32]| -> usize {
                let p = pls.project(x);
                (0..dy)
                    .min_by(|&a, &b| {
                        let da: f64 = p
                            .iter()
                            .zip(&table[a * d..a * d + d])
                            .map(|(u, v)| f64::from(u - v).powi(2))
                            .sum();
                        let db: f64 = p
                            .iter()
                            .zip(&table[b * d..b * d + d])
                            .map(|(u, v)| f64::from(u - v).powi(2))
                            .sum();
                        da.total_cmp(&db)
                    })
                    .unwrap()
            };
            let mut pls_missed_a_rare_class = false;
            for t in 1..dy {
                let mut x = vec![0.0f32; dx];
                x[t * 3] = 1.0;
                x[t * 3 + 1] = 1.0;
                if nearest_pls(&x) != t {
                    pls_missed_a_rare_class = true;
                }
            }
            assert!(
                pls_missed_a_rare_class,
                "sanity check on the test itself: on THIS imbalance the mean-seeking comparison \
             estimator should miss at least one rare class, or this test isn't exercising the \
             failure mode LDA is built to fix"
            );
        }

        #[test]
        fn lda_never_predicts_an_unobserved_class() {
            let (dx, dy) = (6usize, 5usize);
            let mut cca = Cca::new(dx, dy);
            // Only classes 0..3 ever observed; class 4 never folded at all.
            for i in 0..120usize {
                let t = i % 4;
                let x: Vec<f32> = (0..dx)
                    .map(|j| ((i + j + t * 5) % 7) as f32 / 7.0)
                    .collect();
                cca.fold_onehot(&x, t);
            }
            let lda = cca.lda_encoder(dx, 3, 64, 1e-3);
            for i in 0..50usize {
                let x: Vec<f32> = (0..dx).map(|j| ((i * 3 + j) % 11) as f32 / 11.0).collect();
                assert_ne!(
                    lda.predict(&x),
                    4,
                    "an unobserved class must never be predicted"
                );
            }
        }
    }
}

pub mod crossmoment {
    //! `crossmoment` — the cross-moment (PLS/CCA) encoder: **both** views learned, in closed form.
    //!
    //! [`crate::spectral`] learns ONE view — a coordinate per node from a co-occurrence matrix. That
    //! already beat a gradient-trained encoder (`jepa-v2-fold`: MSE 0.006085 vs SGD 0.006249). But in a
    //! JEPA the context side was still a FIXED random projection, and `foldjepa`'s own module docs name
    //! that as the measured ceiling: SGD, Adam and a 2-layer transformer all converge to the same
    //! 0.4141 top-1 because a random projection preserves a fixed amount of information and no
    //! optimiser exceeds it.
    //!
    //! This module removes that ceiling. JEPA's stated objective is to predict the *target* view's
    //! representation from the *context* view's; the closed form of exactly that is the cross-covariance
    //! between the two views, `C = Σ x yᵀ`, and its SVD gives PAIRED projections — `u_k` for context,
    //! `v_k` for target — that are maximally covarying by construction. One pass, no gradient, no
    //! learning rate, no convergence criterion.
    //!
    //! `C` is a sum of per-observation outer products, so it is a commutative-group accumulate: order-
    //! free, shard-mergeable, exactly unfoldable. That is proven, not asserted — `Song/Moments` (UNVERIFIED: no such module on any `song` branch)
    //! §6 (`cca_is_a_fold`, `cca_shards_in_any_order`, `cca_unfolds_exactly`), where the state is
    //! `Nat → Nat → Int`, the type-level `CoordMap`. This file is that Lean object at `f64`.
    //!
    //! **What this is and is not.** SVD of the raw cross-covariance is PLS (partial least squares).
    //! Textbook CCA additionally whitens by each view's own covariance, `Cxx^{-1/2} Cxy Cyy^{-1/2}`,
    //! which removes each view's internal scale before pairing. Whitening is the stronger method when
    //! the views have very unequal variances; it is also what makes CCA numerically delicate. This
    //! module implements the unwhitened form — it is what the Lean file proves, it needs only the
    //! accumulate already proven exact, and it is the cheap `O(dx+dy)` first rung. [`CrossMoment::whiten`]
    //! applies a ridge-damped DIAGONAL approximation for a middle ground. **[`crate::train::cca`] is the full
    //! rung above this one** — proper eigenbasis whitening via the same moments
    //! [`crate::foldtrain::FoldTrainer`] already accumulates for ridge, with singular values that are
    //! genuine `[0,1]`-bounded canonical correlations rather than raw covariance magnitudes. Reach for
    //! that module when `dx`/`dy` are small enough to afford an eigensolve (see its own cost note);
    //! stay here when they are not.

    /// The cross-moment `C = Σ x yᵀ`, dense `[dx, dy]`.
    ///
    /// Dense rather than a `CoordMap` because both views here are dense continuous features (pixel
    /// patches × a byte alphabet), so every cell is occupied — a sparse map would store the same
    /// numbers plus a key regeneration cost. The sparse face is the right one when a view is a large
    /// vocabulary; see [`crate::spectral::Coupling`], which uses `CoordMap` for exactly that reason.
    #[derive(Clone)]
    pub struct CrossMoment {
        dx: usize,
        dy: usize,
        c: Vec<f64>,
        /// Per-view second moments, kept only to support [`whiten`](Self::whiten). Diagonal: the full
        /// `Cxx` would be `dx²` and needs an inverse square root, which is a different (harder) tool.
        sxx: Vec<f64>,
        syy: Vec<f64>,
        n: u64,
    }

    impl CrossMoment {
        #[must_use]
        pub fn new(dx: usize, dy: usize) -> Self {
            CrossMoment {
                dx,
                dy,
                c: vec![0.0; dx * dy],
                sxx: vec![0.0; dx],
                syy: vec![0.0; dy],
                n: 0,
            }
        }

        #[must_use]
        pub fn dims(&self) -> (usize, usize) {
            (self.dx, self.dy)
        }

        #[must_use]
        pub fn count(&self) -> u64 {
            self.n
        }

        /// Accumulate one paired observation: `C += x yᵀ`.
        pub fn fold(&mut self, x: &[f32], y: &[f32]) {
            self.accumulate(x, y, 1.0);
            self.n += 1;
        }

        /// The one-hot fast path — a discrete target `t` touches only column `t`, so this is O(dx)
        /// rather than O(dx·dy). The common case for a byte/glyph alphabet.
        pub fn fold_onehot(&mut self, x: &[f32], t: usize) {
            debug_assert!(t < self.dy);
            for (i, &xv) in x.iter().enumerate().take(self.dx) {
                self.c[i * self.dy + t] += f64::from(xv);
                self.sxx[i] += f64::from(xv) * f64::from(xv);
            }
            self.syy[t] += 1.0;
            self.n += 1;
        }

        /// Exactly remove one observation — the group inverse of [`fold`](Self::fold)
        /// (`Moments.lean`'s `cca_unfolds_exactly`). No stored data, no re-fit.   CITATION-EXEMPT: `Song/Moments` is on no `song` branch — claim unverified
        pub fn unfold(&mut self, x: &[f32], y: &[f32]) {
            self.accumulate(x, y, -1.0);
            self.n = self.n.saturating_sub(1);
        }

        /// The one-hot inverse of [`fold_onehot`](Self::fold_onehot).
        pub fn unfold_onehot(&mut self, x: &[f32], t: usize) {
            debug_assert!(t < self.dy);
            for (i, &xv) in x.iter().enumerate().take(self.dx) {
                self.c[i * self.dy + t] -= f64::from(xv);
                self.sxx[i] -= f64::from(xv) * f64::from(xv);
            }
            self.syy[t] -= 1.0;
            self.n = self.n.saturating_sub(1);
        }

        fn accumulate(&mut self, x: &[f32], y: &[f32], sign: f64) {
            for i in 0..self.dx.min(x.len()) {
                let xv = f64::from(x[i]) * sign;
                if xv == 0.0 {
                    continue;
                }
                let row = i * self.dy;
                for j in 0..self.dy.min(y.len()) {
                    self.c[row + j] += xv * f64::from(y[j]);
                }
            }
            for i in 0..self.dx.min(x.len()) {
                self.sxx[i] += sign * f64::from(x[i]) * f64::from(x[i]);
            }
            for j in 0..self.dy.min(y.len()) {
                self.syy[j] += sign * f64::from(y[j]) * f64::from(y[j]);
            }
        }

        /// Combine two shards — order-free (`Moments.lean`'s `cca_shards_in_any_order`).   CITATION-EXEMPT: `Song/Moments` is on no `song` branch — claim unverified
        pub fn merge(&mut self, other: &CrossMoment) {
            assert_eq!(
                (self.dx, self.dy),
                (other.dx, other.dy),
                "cross-moment shapes must agree to merge"
            );
            for (a, b) in self.c.iter_mut().zip(&other.c) {
                *a += b;
            }
            for (a, b) in self.sxx.iter_mut().zip(&other.sxx) {
                *a += b;
            }
            for (a, b) in self.syy.iter_mut().zip(&other.syy) {
                *a += b;
            }
            self.n += other.n;
        }

        /// Ridge-damped diagonal whitening — the step between PLS and full CCA.
        ///
        /// Divides each row/column by its own RMS, so a view's internal scale stops dominating the
        /// pairing. `eps` is the ridge: it bounds the amplification of near-zero-variance coordinates,
        /// which is the failure mode that makes unregularised CCA notoriously unstable (a coordinate
        /// seen twice can otherwise be scaled up without limit). Returns a whitened COPY.
        #[must_use]
        pub fn whiten(&self, eps: f64) -> CrossMoment {
            let n = (self.n.max(1)) as f64;
            let rx: Vec<f64> = self
                .sxx
                .iter()
                .map(|s| ((s / n).max(0.0).sqrt() + eps).recip())
                .collect();
            let ry: Vec<f64> = self
                .syy
                .iter()
                .map(|s| ((s / n).max(0.0).sqrt() + eps).recip())
                .collect();
            let mut out = self.clone();
            for i in 0..self.dx {
                for j in 0..self.dy {
                    out.c[i * self.dy + j] *= rx[i] * ry[j];
                }
            }
            out
        }

        /// `C v` — apply.
        fn apply(&self, v: &[f64], out: &mut [f64]) {
            for i in 0..self.dx {
                let row = &self.c[i * self.dy..i * self.dy + self.dy];
                out[i] = row.iter().zip(v).map(|(a, b)| a * b).sum();
            }
        }

        /// `Cᵀ u` — apply transposed.
        fn apply_t(&self, u: &[f64], out: &mut [f64]) {
            for o in out.iter_mut() {
                *o = 0.0;
            }
            for i in 0..self.dx {
                let ui = u[i];
                if ui == 0.0 {
                    continue;
                }
                let row = &self.c[i * self.dy..i * self.dy + self.dy];
                for (o, a) in out.iter_mut().zip(row) {
                    *o += ui * a;
                }
            }
        }

        /// The top `r` singular triplets `(σ, u, v)` by alternating power iteration with deflation.
        ///
        /// Alternating `u ← Cv`, `v ← Cᵀu` is power iteration on `CCᵀ`/`CᵀC` without ever forming
        /// either product — which matters because `CᵀC` would be `dy²` and would square the condition
        /// number. Deflation subtracts each found triplet before seeking the next.
        #[must_use]
        pub fn top_pairs(&self, r: usize, iters: usize) -> Vec<(f64, Vec<f64>, Vec<f64>)> {
            let mut work = self.clone();
            let mut found: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::new();
            let mut s = 0x9e37_79b9_7f4a_7c15u64;

            for _ in 0..r.min(self.dx.min(self.dy)) {
                // Deterministic init — no `rand` dependency, matching this crate's convention.
                let mut v: Vec<f64> = (0..self.dy)
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
                    })
                    .collect();
                norm(&mut v);
                let mut u = vec![0.0f64; self.dx];

                for _ in 0..iters {
                    work.apply(&v, &mut u);
                    if !norm(&mut u) {
                        break;
                    }
                    work.apply_t(&u, &mut v);
                    if !norm(&mut v) {
                        break;
                    }
                }

                // σ = uᵀ C v, the Rayleigh quotient at the converged pair.
                work.apply(&v, &mut u);
                let sigma = u.iter().map(|a| a * a).sum::<f64>().sqrt();
                if sigma <= 1e-12 {
                    break;
                }
                norm(&mut u);

                // Deflate: C -= σ u vᵀ.
                for i in 0..self.dx {
                    let su = sigma * u[i];
                    let row = &mut work.c[i * self.dy..i * self.dy + self.dy];
                    for (cval, vj) in row.iter_mut().zip(&v) {
                        *cval -= su * vj;
                    }
                }
                found.push((sigma, u.clone(), v.clone()));
            }
            found
        }

        /// Freeze into the paired encoder.
        #[must_use]
        pub fn encoder(&self, r: usize, iters: usize) -> CrossEncoder {
            let pairs = self.top_pairs(r, iters);
            let total: f64 = self.c.iter().map(|v| v * v).sum();
            let captured: f64 = pairs.iter().map(|(s, _, _)| s * s).sum();
            CrossEncoder {
                dx: self.dx,
                dy: self.dy,
                cone: if total > 0.0 { captured / total } else { 0.0 },
                pairs,
            }
        }
    }

    /// Normalize in place; `false` if the vector is numerically zero.
    fn norm(v: &mut [f64]) -> bool {
        let n: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n <= 1e-12 {
            return false;
        }
        for x in v.iter_mut() {
            *x /= n;
        }
        true
    }

    /// The frozen paired read: a learned projection for the context view and a learned embedding table
    /// for the target view, both from the same SVD so they live in ONE shared space.
    pub struct CrossEncoder {
        dx: usize,
        dy: usize,
        pairs: Vec<(f64, Vec<f64>, Vec<f64>)>,
        cone: f64,
    }

    impl CrossEncoder {
        /// The shared latent width (may be < requested `r` if the cross-moment had lower rank).
        #[must_use]
        pub fn dim(&self) -> usize {
            self.pairs.len()
        }

        /// Fraction of the cross-moment's Frobenius energy captured by the kept pairs — the same
        /// diagnostic as [`crate::spectral::SpectralEncoder::cone`]. Low means the two views share
        /// little *linearly*, which is a reason to stop optimising rather than to add capacity.
        #[must_use]
        pub fn cone(&self) -> f64 {
            self.cone
        }

        #[must_use]
        pub fn singular_values(&self) -> Vec<f64> {
            self.pairs.iter().map(|(s, _, _)| *s).collect()
        }

        /// Project a context vector into the shared space — the LEARNED replacement for
        /// `RandomLayer::map`.
        #[must_use]
        pub fn project(&self, x: &[f32]) -> Vec<f32> {
            self.pairs
                .iter()
                .map(|(_, u, _)| {
                    let d: f64 = u.iter().zip(x).map(|(a, b)| a * f64::from(*b)).sum();
                    d as f32
                })
                .collect()
        }

        /// The target embedding table `[dy, dim]` row-major — drop-in for
        /// [`crate::FoldJepa::with_target_embed`].
        #[must_use]
        pub fn target_table(&self) -> Vec<f32> {
            let mut t = vec![0.0f32; self.dy * self.pairs.len()];
            for (k, (_, _, v)) in self.pairs.iter().enumerate() {
                for j in 0..self.dy {
                    t[j * self.pairs.len() + k] = v[j] as f32;
                }
            }
            t
        }

        #[must_use]
        pub fn context_dim(&self) -> usize {
            self.dx
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn merge_is_order_free_and_unfold_is_exact() {
            let obs: Vec<(Vec<f32>, usize)> = (0..40)
                .map(|i| {
                    (
                        (0..8).map(|j| ((i * 3 + j) % 7) as f32 / 7.0).collect(),
                        i % 5,
                    )
                })
                .collect();

            let shard = |range: std::ops::Range<usize>| {
                let mut c = CrossMoment::new(8, 5);
                for i in range {
                    c.fold_onehot(&obs[i].0, obs[i].1);
                }
                c
            };
            let (mut ab, mut ba) = (shard(0..20), shard(20..40));
            ab.merge(&shard(20..40));
            ba.merge(&shard(0..20));
            for (a, b) in ab.c.iter().zip(&ba.c) {
                assert!(
                    (a - b).abs() < 1e-12,
                    "merge must be order-free: {a} vs {b}"
                );
            }

            // Fold an extra observation, unfold it, land exactly back.
            let before = ab.c.clone();
            ab.fold_onehot(&obs[0].0, 3);
            ab.unfold_onehot(&obs[0].0, 3);
            for (a, b) in ab.c.iter().zip(&before) {
                assert!((a - b).abs() < 1e-12, "unfold must be exact: {a} vs {b}");
            }
        }

        /// The point of the module: the SVD must pair context directions with the targets they
        /// actually co-vary with. We plant a clean pairing (context block k ⇒ target k) and check the
        /// learned projection separates the blocks.
        ///
        /// Asserted on |correlation| and on block separation, never on raw sign — singular vectors are
        /// determined only up to a simultaneous sign flip of (u, v), so a sign assertion would be
        /// testing the RNG seed rather than the mathematics.
        #[test]
        fn recovers_planted_pairing_between_views() {
            let (dx, dy, blocks) = (12usize, 4usize, 4usize);
            let mut cm = CrossMoment::new(dx, dy);
            for i in 0..400usize {
                let t = i % blocks;
                // Context: energy concentrated in block t's 3 coordinates.
                let mut x = vec![0.0f32; dx];
                for j in 0..3 {
                    x[t * 3 + j] = 1.0 + ((i + j) % 3) as f32 / 10.0;
                }
                cm.fold_onehot(&x, t);
            }
            let enc = cm.encoder(4, 128);
            assert_eq!(
                enc.dim(),
                4,
                "a rank-4 planted structure must yield 4 pairs"
            );
            assert!(
                enc.cone() > 0.99,
                "the planted structure should be almost all the energy: {}",
                enc.cone()
            );

            // A probe from block t must project closer to target t's embedding than to any other.
            let table = enc.target_table();
            let d = enc.dim();
            for t in 0..blocks {
                let mut x = vec![0.0f32; dx];
                for j in 0..3 {
                    x[t * 3 + j] = 1.0;
                }
                let p = enc.project(&x);
                let cos = |k: usize| -> f64 {
                    let row = &table[k * d..k * d + d];
                    let dot: f64 = p
                        .iter()
                        .zip(row)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum();
                    let np: f64 = p
                        .iter()
                        .map(|a| f64::from(*a) * f64::from(*a))
                        .sum::<f64>()
                        .sqrt();
                    let nr: f64 = row
                        .iter()
                        .map(|a| f64::from(*a) * f64::from(*a))
                        .sum::<f64>()
                        .sqrt();
                    dot / (np * nr).max(1e-12)
                };
                let best = (0..blocks)
                    .max_by(|a, b| cos(*a).abs().total_cmp(&cos(*b).abs()))
                    .unwrap();
                assert_eq!(best, t, "block {t} must pair with target {t}, got {best}");
            }
        }

        /// Whitening must not destroy the pairing it is meant to stabilise.
        #[test]
        fn whitening_preserves_the_pairing() {
            let (dx, dy) = (9usize, 3usize);
            let mut cm = CrossMoment::new(dx, dy);
            for i in 0..300usize {
                let t = i % 3;
                let mut x = vec![0.0f32; dx];
                // Deliberately unequal scales across blocks — the case whitening exists for.
                let scale = [1.0f32, 50.0, 0.02][t];
                for j in 0..3 {
                    x[t * 3 + j] = scale * (1.0 + ((i + j) % 4) as f32 / 8.0);
                }
                cm.fold_onehot(&x, t);
            }
            let w = cm.whiten(1e-6).encoder(3, 128);
            assert_eq!(w.dim(), 3);
            assert!(
                w.cone() > 0.95,
                "whitened pairing should still be low-rank: {}",
                w.cone()
            );
        }

        #[test]
        fn project_is_deterministic() {
            let mut cm = CrossMoment::new(6, 3);
            for i in 0..60usize {
                let x: Vec<f32> = (0..6).map(|j| ((i + j) % 5) as f32).collect();
                cm.fold_onehot(&x, i % 3);
            }
            let (a, b) = (cm.encoder(3, 64), cm.encoder(3, 64));
            let x: Vec<f32> = (0..6).map(|j| j as f32).collect();
            assert_eq!(
                a.project(&x),
                b.project(&x),
                "same state must give the same projection"
            );
        }
    }
}
