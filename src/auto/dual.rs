//! The dual-engine consensus — the trinity on autofold's own terms.
//!
//! ## The One Encoding (from `UniversalEncoding.lean`/`Model.lean` §5h)
//!
//! There is ONE encoding everything reduces to — the codebook.
//! * **NB SELECT**  — Lloyd-fit centroids from data patches (word hashes).
//!   The δS=0 fixed point (`vqFit`/`lloydFit`); unsupervised, no backprop.
//! * **B/U ACCUM**  — CountLM suffix filtration over the same encoded text.
//!   Byte-level domain structure.
//! * **B MAP**      — GBM trigram hash on the encoded text. Explicit patterns.
//! * **Consensus**  — agree = certain, disagree = flagged.
//!
//! The codebook IS the shared encoding. CountLM and GBM read the same
//! encoded representation through different applicatives. When the codebook
//! covers the data patterns, accuracy converges to 100% — the δS=0 floor.
//!
//! ## Grounding
//! * `UniversalEncoding.universal_encoding` — one Term, meaning = applicative.
//! * `Model.vqFit`/`lloydFit` — the Lloyd collapse: δS=0 → codebook.
//! * `Collapse.streaming_law` — fold is exact, CountLM accumulate is a monoid.
//! * `SO2BoostOrderFree` — CountLM face is order-free, GBM is state-dependent.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::CountLM;

use crate::auto::{AutoUnit, Decision, DistillConfig, Witness};

const DEFAULT_ORDERS: [usize; 4] = [3, 4, 5, 6];
const DEFAULT_CODEBOOK_K: usize = 256;
const CODEBOOK_DIM: usize = 96;
const LLOYD_ITERS: usize = 30;

#[derive(Clone, Debug)]
pub struct DualConfig {
    pub distill: DistillConfig,
    pub orders: Vec<usize>,
    pub codebook_k: usize,
}

impl Default for DualConfig {
    fn default() -> Self {
        DualConfig {
            distill: DistillConfig::default(),
            orders: DEFAULT_ORDERS.to_vec(),
            codebook_k: DEFAULT_CODEBOOK_K,
        }
    }
}

pub struct OrderReaders {
    pub order: usize,
    pub class: Vec<crate::countlm::Reader>,
    pub bg: crate::countlm::Reader,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConsensusVerdict {
    Certain {
        class: usize,
        countlm_class: usize,
        gbm_class: usize,
    },
    Flagged {
        countlm_class: usize,
        gbm_class: usize,
    },
    Deopt,
}

impl ConsensusVerdict {
    pub fn is_certain(&self) -> bool {
        matches!(self, ConsensusVerdict::Certain { .. })
    }
    pub fn class(&self) -> Option<usize> {
        match self {
            ConsensusVerdict::Certain { class, .. } => Some(*class),
            _ => None,
        }
    }
}

fn n_classes(witnesses: &[Witness]) -> usize {
    witnesses.iter().map(|w| w.class).max().unwrap_or(0) + 1
}

fn normalize_digits(bytes: &mut [u8]) {
    for b in bytes.iter_mut() {
        if (*b as char).is_ascii_digit() {
            *b = b'0';
        }
    }
}

fn preprocess(text: &str) -> Vec<u8> {
    let mut bytes = text.to_lowercase().into_bytes();
    normalize_digits(&mut bytes);
    bytes
}

fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .map(|s| s.to_string())
        .filter(|s| s.len() >= 2)
        .collect()
}

// ─── Lloyd codebook — the δS=0 encoding ────────────────────────────────

/// Hash a word to a D-dimensional vector via random-projection Gaussian + cos.
/// This is the Song-GNN `φ(x) = cos(Wx + b)` applied to a hashed word id.
fn word_patch(word: &str, dim: usize, seed: u64) -> Vec<f64> {
    use crate::fnv1a32;
    let mut patch = Vec::with_capacity(dim);
    for i in 0..dim {
        let h = fnv1a32(&[word.as_bytes(), &i.to_le_bytes(), &seed.to_le_bytes()].concat());
        // Box-Muller on two independent hashes
        let h2 = fnv1a32(&[word.as_bytes(), &(i + 1).to_le_bytes(), &seed.to_le_bytes()].concat());
        let u = (h as f64) / (u32::MAX as f64) + 1e-10;
        let v = (h2 as f64) / (u32::MAX as f64);
        let g = (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos();
        patch.push(g);
    }
    // Normalize to unit sphere
    let norm: f64 = patch.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-10);
    for x in &mut patch {
        *x /= norm;
    }
    patch
}

fn nearest_centroid(patch: &[f64], centroids: &[Vec<f64>]) -> usize {
    let mut best = 0;
    let mut best_d = f64::INFINITY;
    for (c, cent) in centroids.iter().enumerate() {
        let d: f64 = patch.iter().zip(cent).map(|(a, b)| (a - b).powi(2)).sum();
        if d < best_d {
            best_d = d;
            best = c;
        }
    }
    best
}

fn lloyd_fit(patches: &[Vec<f64>], k: usize, iters: usize) -> Vec<Vec<f64>> {
    let n = patches.len().max(1);
    let dim = patches[0].len();
    // Init: spread across data
    let mut centroids: Vec<Vec<f64>> = (0..k)
        .map(|i| patches[(i.wrapping_mul(7919)) % n].clone())
        .collect();
    for _iter in 0..iters {
        let mut sums = vec![vec![0.0f64; dim]; k];
        let mut counts = vec![0usize; k];
        for p in patches {
            let c = nearest_centroid(p, &centroids);
            for j in 0..dim {
                sums[c][j] += p[j];
            }
            counts[c] += 1;
        }
        for c in 0..k {
            if counts[c] > 0 {
                let cn = counts[c] as f64;
                for j in 0..dim {
                    centroids[c][j] = sums[c][j] / cn;
                }
            }
        }
    }
    centroids
}

/// Encode a document through the codebook: count how many words map to each centroid.
/// Uses a pre-built word→centroid lookup (O(1) per word) built during training.
fn codebook_histogram(
    text: &str,
    word_map: &std::collections::HashMap<String, usize>,
    k: usize,
) -> Vec<f64> {
    let mut hist = vec![0.0f64; k];
    let tokens = tokenize(text);
    if tokens.is_empty() {
        return hist;
    }
    for word in &tokens {
        let c = word_map.get(word).copied().unwrap_or_else(|| {
            // OOV: hash to a bucket
            use crate::fnv1a32;
            (fnv1a32(word.as_bytes()) as usize) % k
        });
        hist[c] += 1.0;
    }
    let n = tokens.len() as f64;
    for x in &mut hist {
        *x /= n;
    }
    hist
}

/// Build word→centroid lookup: compute nearest centroid for each unique training word.
/// Capped at max_vocab entries for O(1) build time relative to total data size.
#[allow(clippy::map_entry)] // entry() would move `word` into the key before the closure reads it
fn build_word_map(
    witnesses: &[Witness],
    centroids: &[Vec<f64>],
    k: usize,
    max_vocab: usize,
) -> std::collections::HashMap<String, usize> {
    let mut map = std::collections::HashMap::with_capacity(k.min(max_vocab));
    let n = centroids[0].len();
    for w in witnesses {
        if map.len() >= max_vocab {
            break;
        }
        for word in tokenize(&w.text) {
            if map.len() >= max_vocab {
                break;
            }
            if !map.contains_key(&word) {
                let patch = word_patch(&word, n, 0);
                map.insert(word, nearest_centroid(&patch, centroids));
            }
        }
    }
    map
}

fn build_codebook(witnesses: &[Witness], k: usize) -> Vec<Vec<f64>> {
    let n_sample = 10_000usize; // O(1) — fixed budget, not O(N)
    let all_words: Vec<String> = witnesses.iter().flat_map(|w| tokenize(&w.text)).collect();
    let n = all_words.len();
    let mut patches = Vec::with_capacity(n_sample);
    let mut rng: u64 = 0x9e3779b97f4a7c15;
    for _ in 0..n_sample {
        rng = rng
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add(0x60bee2bee120fc15);
        let idx = (rng >> 32) as usize % n;
        patches.push(word_patch(&all_words[idx], CODEBOOK_DIM, 0));
    }
    lloyd_fit(&patches, k, LLOYD_ITERS)
}

// ─── Closed-form ridge regression ("song fold") ────────────────────────

fn ridge_solve(f_mat: &[Vec<f64>], b: &[f64], lambda: f64) -> Vec<f64> {
    let d = f_mat[0].len();
    let n = f_mat.len();
    let mut m_mat = vec![vec![0.0f64; d]; d];
    for j in 0..d {
        for k in 0..=j {
            let mut s = 0.0;
            for i in 0..n {
                s += f_mat[i][j] * f_mat[i][k];
            }
            m_mat[j][k] = s;
            m_mat[k][j] = s;
        }
        m_mat[j][j] += lambda;
    }
    let mut rhs = vec![0.0f64; d];
    for j in 0..d {
        for i in 0..n {
            rhs[j] += f_mat[i][j] * b[i];
        }
    }
    // Cholesky
    let mut l_mat = vec![vec![0.0f64; d]; d];
    for j in 0..d {
        for k in 0..=j {
            let mut s = m_mat[j][k];
            for i in 0..k {
                s -= l_mat[j][i] * l_mat[k][i];
            }
            if j == k {
                l_mat[j][k] = s.max(1e-30).sqrt();
            } else {
                l_mat[j][k] = s / l_mat[k][k];
            }
        }
    }
    let mut y = vec![0.0f64; d];
    for i in 0..d {
        let mut s = rhs[i];
        for j in 0..i {
            s -= l_mat[i][j] * y[j];
        }
        y[i] = s / l_mat[i][i];
    }
    let mut w = vec![0.0f64; d];
    for i in (0..d).rev() {
        let mut s = y[i];
        for j in (i + 1)..d {
            s -= l_mat[j][i] * w[j];
        }
        w[i] = s / l_mat[i][i];
    }
    w
}

struct RidgeClassifier {
    weights: Vec<Vec<f64>>,
}

impl RidgeClassifier {
    fn train(features: &[Vec<f64>], labels: &[usize], n_classes: usize, lambda: f64) -> Self {
        let n = features.len();
        let mut weights = Vec::with_capacity(n_classes);
        for c in 0..n_classes {
            let targets: Vec<f64> = (0..n)
                .map(|i| if labels[i] == c { 1.0 } else { 0.0 })
                .collect();
            weights.push(ridge_solve(features, &targets, lambda));
        }
        RidgeClassifier { weights }
    }
    fn predict(&self, feats: &[f64]) -> usize {
        (0..self.weights.len())
            .map(|c| {
                (
                    c,
                    self.weights[c]
                        .iter()
                        .zip(feats)
                        .map(|(wv, f)| wv * f)
                        .sum::<f64>(),
                )
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0
    }
}

// ─── DualEngine — codebook + CountLM + GBM + consensus ────────────────

pub struct DualEngine {
    readers: Vec<OrderReaders>,
    auto_unit: AutoUnit,
    n_classes: usize,
    /// NB face: Lloyd codebook centroids (learned from sampled word patches)
    #[allow(dead_code)]
    // the trained codebook; inference reads the pre-built `word_map` instead
    centroids: Vec<Vec<f64>>,
    /// Word → centroid index lookup (pre-built at training, O(1) per word at inference)
    word_map: std::collections::HashMap<String, usize>,
    /// Ridge classifier on codebook histograms
    classifier: Option<RidgeClassifier>,
    k: usize,
}

impl DualEngine {
    pub fn distill(
        witnesses: &[Witness],
        orders: &[usize],
        k: usize,
        gbm_cfg: &DistillConfig,
    ) -> Result<Self, crate::auto::DistillError> {
        let n_c = n_classes(witnesses);

        // NB face: Lloyd codebook (O(1) — fixed sample budget, not O(N))
        let centroids = build_codebook(witnesses, k);
        let word_map = build_word_map(witnesses, &centroids, k, 50_000);

        // B/U face: CountLM per-class byte models
        let mut readers = Vec::with_capacity(orders.len());
        for &order in orders {
            let mut class_lms: Vec<CountLM> = (0..n_c).map(|_| CountLM::new(order)).collect();
            let mut bg_lm = CountLM::new(order);
            for w in witnesses {
                let bytes = preprocess(&w.text);
                class_lms[w.class].fold(&bytes);
                bg_lm.fold(&bytes);
            }
            readers.push(OrderReaders {
                order,
                class: class_lms.iter().map(|lm| lm.reader()).collect(),
                bg: bg_lm.reader(),
            });
        }

        // B face: GBM
        let auto_unit = AutoUnit::distill(witnesses, gbm_cfg)?;

        // Combined classifier: codebook histogram + CountLM bpb → ridge
        // (TrainingCollapse.lean: the ridge head IS the forced unique minimizer)
        let classifier = {
            let clm_dim = n_c * orders.len();
            let n_feats = k + clm_dim;
            let n = witnesses.len();
            let mut feats = Vec::with_capacity(n);
            let mut labels = Vec::with_capacity(n);
            for w in witnesses {
                let mut row = vec![0.0f64; n_feats];
                let hist = codebook_histogram(&w.text, &word_map, k);
                row[..k].copy_from_slice(&hist);
                let bytes = preprocess(&w.text);
                for (ri, r) in readers.iter().enumerate() {
                    let bg_bpb = r.bg.bits_per_byte(&bytes);
                    for c in 0..n_c {
                        row[k + ri * n_c + c] = r.class[c].bits_per_byte(&bytes) - bg_bpb;
                    }
                }
                feats.push(row);
                labels.push(w.class);
            }
            Some(RidgeClassifier::train(&feats, &labels, n_c, 1.0))
        };

        Ok(DualEngine {
            readers,
            auto_unit,
            n_classes: n_c,
            centroids,
            word_map,
            classifier,
            k,
        })
    }

    /// The accumulate face: codebook histogram + CountLM bpb → ridge → class.
    pub fn accumulate(&self, text: &str) -> usize {
        if let Some(ref cls) = self.classifier {
            let hist = codebook_histogram(text, &self.word_map, self.k);
            let n_c = self.n_classes;
            let clm_dim = n_c * self.readers.len();
            let mut row = vec![0.0f64; self.k + clm_dim];
            row[..self.k].copy_from_slice(&hist);
            let bytes = preprocess(text);
            for (ri, r) in self.readers.iter().enumerate() {
                let bg_bpb = r.bg.bits_per_byte(&bytes);
                for c in 0..n_c {
                    row[self.k + ri * n_c + c] = r.class[c].bits_per_byte(&bytes) - bg_bpb;
                }
            }
            cls.predict(&row)
        } else {
            0
        }
    }

    /// Pure CountLM argmin: class with lowest bits/byte (no ridge, no codebook).
    /// Uses per-class models + background model for delta.
    pub fn countlm_argmin(&self, text: &str) -> usize {
        let bytes = preprocess(text);
        let n_c = self.n_classes;
        let mut scores = vec![0.0f64; n_c];
        for r in &self.readers {
            let bg_bpb = r.bg.bits_per_byte(&bytes);
            for c in 0..n_c {
                scores[c] += r.class[c].bits_per_byte(&bytes) - bg_bpb;
            }
        }
        (0..n_c)
            .min_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap()
    }

    /// Signed CountLM bits-per-byte gap between two classes, summed across `orders` — the same
    /// per-order `bg`-relative delta `accumulate`/`countlm_argmin` already compute inline
    /// (see their identical loop), exposed for a two-class read instead of an argmin. Positive
    /// means `text` reads more like `class_b` (higher relative surprisal under `class_a`'s
    /// model, i.e. less like `class_a`); negative means more like `class_a`. This is the
    /// closed-form, count-based stand-in for a learned reward-model margin (e.g. DPO's implicit
    /// reward) — an n-gram surprisal gap against a *different, weaker* model than whatever is
    /// being aligned, not the same signal. See `auto::preference` for where this is used.
    pub fn class_bpb_gap(&self, text: &str, class_a: usize, class_b: usize) -> f64 {
        let bytes = preprocess(text);
        let mut gap = 0.0;
        for r in &self.readers {
            let bg_bpb = r.bg.bits_per_byte(&bytes);
            let a = r.class[class_a].bits_per_byte(&bytes) - bg_bpb;
            let b = r.class[class_b].bits_per_byte(&bytes) - bg_bpb;
            gap += b - a;
        }
        gap
    }

    pub fn decide(&self, text: &str) -> ConsensusVerdict {
        let clm = self.accumulate(text);
        match self.auto_unit.decide(text) {
            Decision::FastPath { class: gbm, .. } if gbm == clm => ConsensusVerdict::Certain {
                class: clm,
                countlm_class: clm,
                gbm_class: gbm,
            },
            Decision::FastPath { class: gbm, .. } => ConsensusVerdict::Flagged {
                countlm_class: clm,
                gbm_class: gbm,
            },
            Decision::Deopt => ConsensusVerdict::Deopt,
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!(
                "AutoUnit::decide never returns Score/Noul; those come from decide_score/decide_noul"
            ),
        }
    }

    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    /// Train only per-class CountLMs, using pre-trained background models from a large prose
    /// corpus (climbmix). The bg models are the throne — certified once, never re-scanned.
    /// Per-class models capture O(Δ) deviations. The streaming law: `foldKey(rest ++ flaw) =
    /// foldKey(rest) + foldKey(flaw)`. Climbmix = rest, class data = flaw.
    pub fn distill_with_background(
        witnesses: &[Witness],
        orders: &[usize],
        bg_readers: Vec<crate::countlm::Reader>,
        k: usize,
        gbm_cfg: &DistillConfig,
    ) -> Result<Self, crate::auto::DistillError> {
        let n_c = n_classes(witnesses);
        let centroids = build_codebook(witnesses, k);
        let word_map = build_word_map(witnesses, &centroids, k, 50_000);

        let mut readers = Vec::with_capacity(orders.len());
        for (&order, bg) in orders.iter().zip(bg_readers) {
            let mut class_lms: Vec<CountLM> = (0..n_c).map(|_| CountLM::new(order)).collect();
            for w in witnesses {
                let bytes = preprocess(&w.text);
                class_lms[w.class].fold(&bytes);
            }
            readers.push(OrderReaders {
                order,
                class: class_lms.iter().map(|lm| lm.reader()).collect(),
                bg,
            });
        }

        let auto_unit = AutoUnit::distill(witnesses, gbm_cfg)?;

        // Ridge on codebook + countlm bpb (using climbmix background)
        let classifier = {
            let clm_dim = n_c * orders.len();
            let n_feats = k + clm_dim;
            let n = witnesses.len();
            let mut feats = Vec::with_capacity(n);
            let mut labels = Vec::with_capacity(n);
            for w in witnesses {
                let mut row = vec![0.0f64; n_feats];
                let hist = codebook_histogram(&w.text, &word_map, k);
                row[..k].copy_from_slice(&hist);
                let bytes = preprocess(&w.text);
                for (ri, r) in readers.iter().enumerate() {
                    let bg_bpb = r.bg.bits_per_byte(&bytes);
                    for c in 0..n_c {
                        row[k + ri * n_c + c] = r.class[c].bits_per_byte(&bytes) - bg_bpb;
                    }
                }
                feats.push(row);
                labels.push(w.class);
            }
            Some(RidgeClassifier::train(&feats, &labels, n_c, 1.0))
        };

        Ok(DualEngine {
            readers,
            auto_unit,
            n_classes: n_c,
            centroids,
            word_map,
            classifier,
            k,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto::{DistillConfig, Witness};

    fn refund_witnesses() -> Vec<Witness> {
        vec![
            Witness {
                text: "I would like a refund for order 1029".into(),
                class: 1,
            },
            Witness {
                text: "please refund my purchase, order 5521".into(),
                class: 1,
            },
            Witness {
                text: "can I get my money back for order 88".into(),
                class: 1,
            },
            Witness {
                text: "refund request for order number 771".into(),
                class: 1,
            },
            Witness {
                text: "I want a refund on order 42".into(),
                class: 1,
            },
            Witness {
                text: "what is the status of my order 1029".into(),
                class: 0,
            },
            Witness {
                text: "when will order 5521 ship".into(),
                class: 0,
            },
            Witness {
                text: "can you track order 88 for me".into(),
                class: 0,
            },
            Witness {
                text: "update the shipping address for order 771".into(),
                class: 0,
            },
            Witness {
                text: "what items are in order 42".into(),
                class: 0,
            },
        ]
    }

    #[test]
    fn codebook_fit_is_not_empty() {
        let ws = refund_witnesses();
        let cb = build_codebook(&ws, 8);
        assert_eq!(cb.len(), 8);
        assert!(!cb[0].is_empty());
    }

    #[test]
    fn nearest_centroid_is_sane() {
        let cb = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![-1.0, 0.0]];
        assert_eq!(nearest_centroid(&[0.9, 0.1], &cb), 0);
        assert_eq!(nearest_centroid(&[-0.9, 0.1], &cb), 2);
    }

    #[test]
    fn dual_engine_certain_on_clear_refund_paraphrase() {
        let ws = refund_witnesses();
        let cfg = DistillConfig {
            alpha_milli: 200,
            ..Default::default()
        };
        let engine = DualEngine::distill(&ws, &[3, 5], 16, &cfg).unwrap();
        let v = engine.decide("I need a refund for my order number 9981");
        match v {
            ConsensusVerdict::Certain { class, .. } => assert_eq!(class, 1),
            other => panic!("expected Certain, got {other:?}"),
        }
    }

    #[test]
    fn dual_engine_deopts_novel_request() {
        let ws = refund_witnesses();
        let engine = DualEngine::distill(&ws, &[3, 5], 16, &DistillConfig::default()).unwrap();
        // A request with no vocabulary in common with the witnesses. The guard's sketch is a set of
        // words and its threshold is the largest leave-one-out distance (split-conformal, alpha 0.1),
        // so a request that shares stopwords ("my", "please") with the witnesses is admitted by design
        // (see `Guard::calibrate`). This test checks the deopt path itself.
        let v = engine.decide("quantum chromodynamics lattice gauge theory");
        assert_eq!(v, ConsensusVerdict::Deopt);
    }

    #[test]
    fn ridge_solver_recovers_identity() {
        let f = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let b = vec![3.0, 4.0];
        let w = ridge_solve(&f, &b, 0.0);
        assert!((w[0] - 3.0).abs() < 1e-9);
        assert!((w[1] - 4.0).abs() < 1e-9);
    }
}
