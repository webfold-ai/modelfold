//! Plant sensor time series on [`crate::cast`]: forecasting, health/anomaly scoring, synthetic
//! generation, and — the genuinely new piece here — cross-plant exact merge and removal.
//!
//! [`PlantMixture`] is [`crate::data::corpus::Mixture`] retargeted from [`crate::countlm::CountLM`]
//! (byte counts) to [`crate::cast::model::CastFold`] (Kneser–Ney token counts): one seed per
//! plant or equipment class, sharing a single fitted [`Quantizer`] (the "universal sensor
//! language" — fit once, over a sample pooled across every plant that will ever be folded in,
//! the same way Kronos shares one BSQ codebook across 45 exchanges), merged at any weight,
//! removed exactly. `CastFold::merge`/`unfold` only assert matching slot layouts — the shared
//! quantizer guarantees that — so no raw sensor row ever needs to leave the plant that produced
//! it; only its counts do, and those counts subtract out bit-for-bit on contract exit.

use crate::cast::model::{CastFold, CastReader, Forecast, Sampling};
use crate::cast::quantize::Quantizer;
use crate::cast::series::Window;

/// One plant's (or equipment class's) folded seed, plus the replication weight it carries into
/// the mixture.
pub struct PlantSeed {
    /// Plant or equipment-class name — the key for reweighting and removal.
    pub name: String,
    /// Replication weight. `w` is folding this plant's counts into the mixture `w` times.
    pub weight: u32,
    /// The plant's own token counts.
    pub fold: CastFold,
    /// Timesteps folded from this plant.
    pub rows: usize,
}

/// A multi-plant sensor corpus: one seed per plant, one shared tokenizer, merged on demand.
pub struct PlantMixture {
    q: Quantizer,
    hist: usize,
    cap: usize,
    seeds: Vec<PlantSeed>,
}

impl PlantMixture {
    /// An empty mixture over `q`'s slot layout, conditioning each plant's fold on `hist` previous
    /// timesteps, with each plant's `CastFold` order-capped at `cap` (see
    /// [`crate::cast::model::CastFold::with_order`]). `q` must be fit once, before any plant is
    /// folded, over data representative of every plant that will join — the shared codebook is
    /// what makes cross-plant merge legal.
    ///
    /// **`cap` is not optional to get right.** The plain (uncapped) fold writes one context entry
    /// per order per emitted slot — order defaults to `hist·slots + slots`, so at `hist=6` and 10
    /// slots (5 sensor channels) that's order 70, meaning **70 entries per slot per row**. On
    /// AI4I's ~7000 training rows that alone measured over 1 GB of resident memory across the
    /// handful of `PlantMixture` instances a typical benchmark builds — for a 522 KB input file.
    /// Capping at a small order (8, matching `manufacturing_bench.rs`'s convention) bounds table
    /// growth to be proportional to `cap`, not to the uncapped full-context length, and is a
    /// deployment knob, not a training-time choice (see `CastFold::with_order`'s own docs on why
    /// capping is also what keeps `merge` schedule-independent).
    #[must_use]
    pub fn new(q: Quantizer, hist: usize, cap: usize) -> Self {
        PlantMixture {
            q,
            hist,
            cap,
            seeds: Vec::new(),
        }
    }

    /// The shared tokenizer every plant's fold is encoded under.
    #[must_use]
    pub fn quantizer(&self) -> &Quantizer {
        &self.q
    }

    /// The folded plants.
    #[must_use]
    pub fn seeds(&self) -> &[PlantSeed] {
        &self.seeds
    }

    /// Fold one plant's normalized series into its own seed. `norm_cols` must already be
    /// normalized under a [`Window`] fit consistently with how `q` was fit (see
    /// [`crate::cast::series::Window::apply`]).
    ///
    /// Re-folding an existing plant name merges into it rather than replacing it, mirroring
    /// [`crate::data::corpus::Mixture::fold_domain`].
    pub fn fold_plant(&mut self, name: &str, norm_cols: &[Vec<f64>], weight: u32) {
        let toks = self.q.encode(norm_cols);
        let mut fresh = CastFold::with_order(&self.q, self.hist, self.cap);
        fresh.fold_tokens(&toks, self.hist, toks.n);
        let rows = toks.n.saturating_sub(self.hist);

        match self.seeds.iter_mut().find(|s| s.name == name) {
            Some(s) => {
                s.fold.merge(&fresh);
                s.rows += rows;
                s.weight = weight;
            }
            None => self.seeds.push(PlantSeed {
                name: name.to_string(),
                weight,
                fold: fresh,
                rows,
            }),
        }
    }

    /// Drop entries with fewer than `min_count` observations at order `min_order` or above, on
    /// **every** plant's own seed — [`crate::cast::model::CastFold::prune`] per seed.
    ///
    /// This is the exactness-preserving memory lever, distinct from `cap`: capping (set at
    /// construction, via [`PlantMixture::new`]) bounds memory by never *writing* orders beyond it,
    /// which trades context depth for a memory ceiling agreed on before any data is seen. Pruning
    /// removes rare high-order entries *after* folding, which a Kneser–Ney model can afford to lose
    /// — the absolute discount already strips most of a singleton's mass (`d1 ≈ 0.7–0.9`), so a
    /// high-order context seen once contributes little beyond the backoff it would fall to anyway
    /// (see `TokenCountLM::prune`'s own docs: 120M entries written on a 48-site fold, ~85% of them
    /// singletons pruned straight back out, before pruning ever ran). Call this after every
    /// [`fold_plant`](Self::fold_plant) rather than only once at the end — merge's cost scales with
    /// what's stored, so a mixture of many plants benefits from each seed entering `merge` already
    /// pruned, not just the final built model.
    ///
    /// Returns the total entries removed across every seed.
    pub fn prune(&mut self, min_count: i64, min_order: u8) -> usize {
        self.seeds
            .iter_mut()
            .map(|s| s.fold.prune(min_count, min_order))
            .sum()
    }

    /// Set a plant's weight. Costs nothing — the mixture is only realised by [`PlantMixture::build`].
    pub fn set_weight(&mut self, name: &str, weight: u32) -> bool {
        match self.seeds.iter_mut().find(|s| s.name == name) {
            Some(s) => {
                s.weight = weight;
                true
            }
            None => false,
        }
    }

    /// Merge every plant at its weight into one fold. Order-free: plants may be combined in any
    /// order and the result is bit-identical.
    #[must_use]
    pub fn build(&self) -> CastFold {
        let mut out = CastFold::with_order(&self.q, self.hist, self.cap);
        for s in &self.seeds {
            for _ in 0..s.weight {
                out.merge(&s.fold);
            }
        }
        out
    }

    /// The mixture with one plant removed — exact unlearning, not refolding the rest. Dropping a
    /// plant from a fleet-wide model costs one unfold over that plant's own counts, whatever the
    /// fleet's total size.
    #[must_use]
    pub fn without(&self, name: &str) -> CastFold {
        let mut out = self.build();
        if let Some(s) = self.seeds.iter().find(|s| s.name == name) {
            for _ in 0..s.weight {
                out.unfold(&s.fold);
            }
        }
        out
    }

    /// Total timesteps folded across every plant.
    #[must_use]
    pub fn totals(&self) -> usize {
        self.seeds.iter().map(|s| s.rows).sum()
    }
}

/// Sample-then-decode: `steps` autoregressive draws from `reader` starting at `upto`, denormalized
/// back to raw sensor units via `w`. This is the generative half of the same mechanism
/// [`CastReader::forecast`] uses for prediction — Kronos's "reverse the codebook" synthetic
/// generation, assembled from pieces the forecaster already needs, no separate generative model.
#[must_use]
pub fn synthesize(
    reader: &CastReader,
    q: &Quantizer,
    w: &Window,
    norm_cols: &[Vec<f64>],
    upto: usize,
    steps: usize,
    opt: &Sampling,
) -> Vec<Vec<f64>> {
    let f: Forecast = reader.rollout(q, norm_cols, upto, steps, opt, opt.seed);
    f.steps
        .iter()
        .map(|step| {
            step.iter()
                .enumerate()
                .map(|(v, &z)| w.denorm(v, z))
                .collect()
        })
        .collect()
}

/// Area under the ROC curve for a health/anomaly score against binary ground truth, by the
/// rank-sum (Mann–Whitney U) form — no threshold sweep needed:
///
/// ```text
/// AUC = (Σ rank(score) over positives − n_pos·(n_pos+1)/2) / (n_pos · n_neg)
/// ```
///
/// Ties share the averaged mid-rank. Used to check a health score (e.g.
/// [`CastReader::bits_per_token`] evaluated per window) against real failure labels: 0.5 is
/// chance, 1.0 is a perfect ranking of failures above non-failures.
///
/// # Panics
/// Panics if `scores.len() != labels.len()`.
#[must_use]
pub fn auc(scores: &[f64], labels: &[bool]) -> f64 {
    assert_eq!(
        scores.len(),
        labels.len(),
        "scores and labels must be the same length"
    );
    let n = scores.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));

    let mut ranks = vec![0.0f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && scores[idx[j + 1]] == scores[idx[i]] {
            j += 1;
        }
        let avg_rank = ((i + 1) + (j + 1)) as f64 / 2.0; // 1-indexed average rank over the tied block
        for &k in &idx[i..=j] {
            ranks[k] = avg_rank;
        }
        i = j + 1;
    }

    let n_pos = labels.iter().filter(|&&l| l).count();
    let n_neg = n - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return f64::NAN;
    }
    let rank_sum_pos: f64 = (0..n).filter(|&i| labels[i]).map(|i| ranks[i]).sum();
    (rank_sum_pos - (n_pos * (n_pos + 1)) as f64 / 2.0) / (n_pos * n_neg) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast::Coding;

    fn series(seed: u64, n: usize) -> Vec<Vec<f64>> {
        vec![
            (0..n)
                .map(|i| ((i as f64 + seed as f64) * 0.05).sin())
                .collect(),
            (0..n)
                .map(|i| ((i as f64 + seed as f64) * 0.05).cos())
                .collect(),
        ]
    }

    /// A tokenizer fit on a sample pooled across the plants a test will fold — the "universal
    /// sensor language" every plant's fold must share for `merge`/`unfold` to be legal.
    fn pooled_quantizer() -> Quantizer {
        let mut pooled = series(0, 400);
        let b = series(7, 400);
        for (p, q) in pooled.iter_mut().zip(&b) {
            p.extend(q.iter().copied());
        }
        Quantizer::fit(&pooled, 16, 4, 10, Coding::Delta)
    }

    /// Order cap shared by every test below — small on purpose (see `PlantMixture::new`'s docs on
    /// why the uncapped order blows up memory) and used on BOTH sides of every signature-equality
    /// comparison, since the cap changes which contexts get written at all.
    const TEST_CAP: usize = 6;

    /// Two plants folded independently merge to exactly the model folding their union would have
    /// produced — the load-bearing property the whole "no plant needs to see another plant's raw
    /// data" story rests on.
    #[test]
    fn plants_merge_exactly() {
        let q = pooled_quantizer();
        let a = series(0, 400);
        let b = series(7, 400);

        let mut mix = PlantMixture::new(q.clone(), 2, TEST_CAP);
        mix.fold_plant("plant_a", &a, 1);
        mix.fold_plant("plant_b", &b, 1);

        // context must not cross the plant boundary, so the comparison folds each plant's series
        // separately into one model rather than concatenating the raw series first
        let mut whole = CastFold::with_order(&q, 2, TEST_CAP);
        let toks_a = q.encode(&a);
        whole.fold_tokens(&toks_a, 2, toks_a.n);
        let toks_b = q.encode(&b);
        whole.fold_tokens(&toks_b, 2, toks_b.n);

        assert_eq!(
            mix.build().signature(),
            whole.signature(),
            "merged mixture must equal sequential fold of both plants"
        );
    }

    /// Removing a plant is exact: the mixture without it is bit-identical to never having folded
    /// it in the first place.
    #[test]
    fn plant_removal_is_exact() {
        let q = pooled_quantizer();
        let a = series(0, 400);
        let b = series(7, 400);

        let mut mix = PlantMixture::new(q.clone(), 2, TEST_CAP);
        mix.fold_plant("plant_a", &a, 2);
        mix.fold_plant("plant_b", &b, 3);

        let mut only_b = PlantMixture::new(q, 2, TEST_CAP);
        only_b.fold_plant("plant_b", &b, 3);

        assert_eq!(
            mix.without("plant_a").signature(),
            only_b.build().signature()
        );
    }

    /// Reweighting costs no refold: `set_weight` changes the realised mixture without touching a
    /// row of any plant's series.
    #[test]
    fn reweight_needs_no_refold() {
        let q = pooled_quantizer();
        let a = series(0, 400);

        let mut mix = PlantMixture::new(q.clone(), 2, TEST_CAP);
        mix.fold_plant("plant_a", &a, 1);
        let rows_before = mix.totals();
        assert!(mix.set_weight("plant_a", 4));
        assert_eq!(
            mix.totals(),
            rows_before,
            "no rows were refolded by reweighting"
        );

        let mut four = CastFold::with_order(&q, 2, TEST_CAP);
        let one = {
            let mut m = PlantMixture::new(q.clone(), 2, TEST_CAP);
            m.fold_plant("plant_a", &a, 1);
            m.build()
        };
        for _ in 0..4 {
            four.merge(&one);
        }
        assert_eq!(mix.build().signature(), four.signature());
    }

    /// A perfect ranking of scores over labels scores AUC 1.0; a perfectly inverted one scores 0.0;
    /// an uninformative constant score is the 0.5 chance line.
    #[test]
    fn auc_matches_known_cases() {
        assert!((auc(&[0.1, 0.2, 0.3, 0.9], &[false, false, false, true]) - 1.0).abs() < 1e-12);
        assert!((auc(&[0.9, 0.3, 0.2, 0.1], &[false, false, false, true]) - 0.0).abs() < 1e-12);
        assert!((auc(&[0.5, 0.5, 0.5, 0.5], &[false, true, false, true]) - 0.5).abs() < 1e-12);
    }
}
