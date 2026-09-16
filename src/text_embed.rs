//! text_embed — fold-native text embedding. FACE-2-legal fixed lift, no trained encoder and no
//! external embedding-model API call.
//!
//! Same mechanism already named for images in `arch.rs`'s `FoldJepa` doc ("embeds patches via
//! `RandomLayer` → ridge predicts target from context"), applied to text instead of pixel
//! patches: a hash-trick word-unigram count vector (the "input adapter" `arch.rs`'s multimodal
//! design already calls for — modality-specific projection into a shared feature space) run
//! through [`RandomLayer`]'s fixed random projection.
//!
//! **Word-level, not byte/char n-grams — reusing `auto::guard`'s already-measured choice, not a
//! fresh guess.** [`crate::fnv1a32`] and [`crate::auto::guard::words`] (lowercase,
//! split-on-non-alphanumeric, drop empties) already exist for exactly this granularity question,
//! and `guard.rs`'s own doc records the measurement: word-unigram Jaccard distance on a real
//! paraphrase pair ("What's the weather in Berlin right now?" vs. "What's the current weather for
//! Berlin?") was 0.500, versus 0.60–0.667 for char-trigrams or word-bigrams — filler words
//! dominate the trigram/bigram mass and swamp the shared content words. That measurement was for
//! the Jaccard-sketch case, not this dense-count-vector case, and has not been re-run here; it is
//! inherited as the more likely granularity for natural-language task/context text (this module's
//! actual input), not re-derived. Reusing `fnv1a32`/`words` also means a hashed word here and a
//! hashed word in `Guard`'s admission sketch collide identically — one hash convention, not two.
//!
//! This is the reservoir/ELM baseline this codebase's own `AGENTS.md` (`REG-4`) already treats as
//! the thing a trained architecture must beat to justify existing — it is not a new architecture
//! being proposed, it is the establishment baseline applied to a new input type (text instead of
//! numeric/image data). A trained encoder on top of this is legal only as a named second lift
//! (`FACE-2`) — not built here; nothing in this module has a gradient.

use crate::auto::guard::words;
use crate::fnv1a32;
use crate::RandomLayer;

/// Hash-trick bucket count — fixed regardless of vocabulary size or input length.
const BUCKETS: usize = 4096;

/// Word-unigram hash-trick counts, `[BUCKETS]`. Same tokenization and hash as `auto::guard::Sketch`
/// (see module doc) — collisions across distinct words are the accepted cost of a fixed-width
/// representation with no vocabulary.
fn word_counts(text: &str) -> Vec<f32> {
    let mut counts = vec![0f32; BUCKETS];
    for w in words(text) {
        let bucket = (fnv1a32(w.as_bytes()) as usize) % BUCKETS;
        counts[bucket] += 1.0;
    }
    counts
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Cosine similarity of two already-L2-normalized vectors — a plain dot product.
#[must_use]
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A fixed, seeded text → vector embedder. Deterministic: the same `(seed, out_dim)` pair always
/// produces the same [`RandomLayer`] basis, so embeddings computed in different processes (e.g.
/// different worker-bee spawns) are directly comparable without sharing any trained state.
pub struct TextEmbedder {
    layer: RandomLayer,
}

impl TextEmbedder {
    /// `out_dim`: embedding width. `seed`: fixes the random basis — use the SAME seed everywhere
    /// two embeddings need to be compared.
    #[must_use]
    pub fn new(out_dim: usize, seed: u64) -> Self {
        TextEmbedder {
            layer: RandomLayer::new(BUCKETS, out_dim, seed),
        }
    }

    /// Embed `text` into a fixed `out_dim`, L2-normalized vector.
    ///
    /// **Deliberately bypasses [`RandomLayer::map`]'s bias + `tanh`** — measured, not assumed:
    /// a typical short sentence has ~10 nonzero entries out of `BUCKETS = 4096`, so `x·Wᵀ`'s
    /// magnitude (~10 terms × small weight) lands well under the bias's `U(−2,2)` range, and
    /// `tanh(x·Wᵀ + b)` collapses toward `tanh(b)` for nearly every unit regardless of content —
    /// confirmed directly: an early version of this function scored an unrelated pair
    /// ("network isolation" vs. "quarterly revenue") at cosine 0.9990 against 0.9994 for a truly
    /// related pair, a gap too small to rank on at any real corpus size. `RandomLayer`'s bias is
    /// right for its designed regime (dense, roughly unit-scale ELM inputs — see its own doc);
    /// this input is sparse count data, a different regime. The fix reuses [`RandomLayer::weights`]
    /// (the SAME deterministic random matrix — exposed by that method for exactly this kind of
    /// direct use) as a plain linear (Johnson–Lindenstrauss-style) random projection with no bias
    /// and no nonlinearity, which preserves a sparse vector's relative structure instead of
    /// swamping it. Also faster: `O(nonzero × out_dim)` instead of `map`'s dense
    /// `O(BUCKETS × out_dim)`.
    #[must_use]
    pub fn embed(&self, text: &str) -> Vec<f32> {
        let counts = word_counts(text);
        // log1p — a handful of highly repeated words (stopwords surviving `words()`'s coarse
        // split) would otherwise dominate the projection. Same reasoning TF-IDF's log-TF encodes.
        let in_dim = self.layer.in_dim();
        let out_dim = self.layer.out_dim();
        let w = self.layer.weights(); // [out_dim, in_dim], row-major
        let mut v = vec![0f32; out_dim];
        for (i, &c) in counts.iter().enumerate() {
            if c <= 0.0 {
                continue;
            }
            let logged = (1.0 + c).ln();
            for j in 0..out_dim {
                v[j] += logged * w[j * in_dim + i];
            }
        }
        l2_normalize(&mut v);
        v
    }

    /// Embedding width.
    #[must_use]
    pub fn out_dim(&self) -> usize {
        self.layer.out_dim()
    }
}

/// Nearest-neighbor top-k over pre-computed `(id, vector)` pairs — brute-force cosine, correct at
/// the scale a single worker-bee fleet's shared context operates at (hundreds to low thousands of
/// entries, not a corpus needing an ANN index).
#[must_use]
pub fn top_k<'a, T>(query: &[f32], entries: &'a [(T, Vec<f32>)], k: usize) -> Vec<(&'a T, f32)> {
    let mut scored: Vec<(&T, f32)> = entries
        .iter()
        .map(|(id, v)| (id, cosine(query, v)))
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(k);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_for_same_seed() {
        let a = TextEmbedder::new(64, 7);
        let b = TextEmbedder::new(64, 7);
        assert_eq!(a.embed("hello world"), b.embed("hello world"));
    }

    #[test]
    fn similar_text_scores_higher_than_dissimilar() {
        let e = TextEmbedder::new(64, 7);
        let base = e.embed("fix the sandbox network isolation for worker bees");
        let near = e.embed("fix the sandbox network isolation for worker bee containers");
        let far = e.embed("quarterly revenue projections for the marketing team");
        assert!(cosine(&base, &near) > cosine(&base, &far));
    }

    #[test]
    fn embedding_is_unit_norm() {
        let e = TextEmbedder::new(32, 1);
        let v = e.embed("some arbitrary text to embed");
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "norm was {norm}");
    }

    #[test]
    fn top_k_ranks_the_closer_entry_first() {
        let e = TextEmbedder::new(64, 3);
        let entries = vec![
            ("far".to_string(), e.embed("baking sourdough bread at home")),
            (
                "near".to_string(),
                e.embed("fix the sandbox network isolation bug"),
            ),
        ];
        let q = e.embed("network isolation for the sandbox is broken");
        let ranked = top_k(&q, &entries, 2);
        assert_eq!(ranked[0].0, "near");
    }
}
