//! Pretraining-stage data curation — closed-form, count-based equivalents of the mainstream
//! rule-filter -> dedup -> quality-classifier funnel, built on existing primitives per this
//! module's own design note (see the design agent's report this session produced): no new
//! trained classifier, no gradient path (`AGENTS.md` SEED-2/FACE-2).
//!
//! Three pieces, each mapped onto one existing primitive:
//! 1. **Near-duplicate detection** ([`min_hash_buckets`]/[`near_duplicate_pairs`]) — a single-band
//!    LSH-style bucketing over [`super::guard::Sketch`]'s existing word-hash fingerprint, NOT full
//!    multi-permutation MinHash-LSH (this workspace has no MinHash primitive: confirmed via
//!    `scripts/find-primitive.sh minhash`, zero hits workspace-wide). One band, one hash function
//!    — cheaper and weaker than the real thing, named as such rather than oversold.
//! 2. **Cross-source agreement** ([`content_multiplicity`]) — content independently kept by
//!    multiple sources is a free, model-free quality signal (the deep-research finding this
//!    session verified from MixMinMatch, arXiv 2512.18834): count exact-duplicate content hashes
//!    across sources via [`apeiron::map::hashtrinity::FoldExt::count_by`]; multiplicity IS the score, no model.
//! 3. **"Quality classifier" replacement** ([`background_relative_bpb`]) — a document's CountLM
//!    bits-per-byte delta against a clean-corpus background model is the closed-form analog of
//!    "filter by perplexity under a reference LM" — the standard technique, done with counts.
//! 4. **Joint quality/redundancy/diversity** ([`diverse_sample`]) — the CuraWeb finding this
//!    session's research verified: single-objective (top-score-only) filtering narrows
//!    distribution and loses long-tail knowledge. [`Coupling::top_modes`]/`cone_fraction` over a
//!    document-similarity graph give the corpus's dominant topic axes as a closed-form spectral
//!    lift (no gradients — `spectral.rs` is `AGENTS.md`'s own worked example of a *learned*
//!    closed-form lift); sampling stratified across the first mode's coordinate instead of by
//!    raw score keeps long-tail documents a top-score cutoff would have dropped entirely.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use apeiron::map::hashtrinity::{FoldExt, Table};

use super::guard::{jaccard_distance, Sketch};
use crate::countlm::Reader;
use crate::spectral::Coupling;

/// Bucket document indices by their sketch's single minimum word-hash — a one-band, cheap
/// approximation of MinHash-LSH. Documents sharing their rarest/lowest-hashing shingle are LIKELY
/// near-duplicates; this only narrows an O(n²) all-pairs comparison down to same-bucket pairs; it
/// does not itself confirm near-duplication (see [`near_duplicate_pairs`], which does).
#[must_use]
pub fn min_hash_buckets(docs: &[String]) -> Table<u32, Vec<usize>> {
    (0..docs.len())
        .filter_map(|i| {
            Sketch::of(&docs[i])
                .hashes()
                .iter()
                .min()
                .copied()
                .map(|h| (h, i))
        })
        .group_by(|pair| pair)
}

/// Near-duplicate document PAIRS (by index into `docs`) — bucket via [`min_hash_buckets`], then
/// confirm with exact Jaccard distance (`super::guard::jaccard_distance`) within each bucket only.
/// `jaccard_threshold` is a similarity floor (e.g. `0.8`): pairs at or above it are reported.
/// A caller drops one side of each reported pair; this function doesn't choose which.
#[must_use]
pub fn near_duplicate_pairs(docs: &[String], jaccard_threshold: f64) -> Vec<(usize, usize)> {
    let sketches: Vec<Sketch> = docs.iter().map(|d| Sketch::of(d)).collect();
    let buckets = min_hash_buckets(docs);
    let mut pairs = Vec::new();
    for (_bucket_hash, indices) in buckets.iter() {
        for a in 0..indices.len() {
            for b in (a + 1)..indices.len() {
                let (i, j) = (indices[a], indices[b]);
                if 1.0 - jaccard_distance(&sketches[i], &sketches[j]) >= jaccard_threshold {
                    pairs.push((i, j));
                }
            }
        }
    }
    pairs
}

/// One document as seen from one crawl source, for cross-source agreement scoring.
pub struct SourcedDoc {
    pub content_hash: u64,
    pub source: String,
}

/// How many independent sources kept the same exact content, keyed by `content_hash` — the free,
/// model-free quality signal: multiplicity IS the score. A caller computes `content_hash` however
/// it likes (this function doesn't hash text itself — a caller may want a coarser or finer
/// granularity than any one choice here would fix).
#[must_use]
pub fn content_multiplicity(docs: &[SourcedDoc]) -> Table<u64, i64> {
    docs.iter().count_by(|d| d.content_hash)
}

/// The closed-form substitute for "filter by perplexity under a reference LM": a document's
/// CountLM bits-per-byte under `background` — a model already folded over a large, presumed-clean
/// reference corpus. Lower is more like the reference (keep); higher is more surprising relative
/// to it (candidate for dropping, or for the informative tail depending on the curation goal —
/// this function scores, it does not decide a threshold).
#[must_use]
pub fn background_relative_bpb(text: &str, background: &Reader) -> f64 {
    background.bits_per_byte(text.as_bytes())
}

/// Count of word-hashes two sketches share — the raw intersection [`jaccard_distance`] divides
/// away, needed here as an edge weight rather than a ratio. Same sorted-merge shape as
/// `guard::jaccard_distance`, reading intersection directly instead of `1 - inter/union`.
fn shared_hash_count(a: &Sketch, b: &Sketch) -> f64 {
    let (xs, ys) = (a.hashes(), b.hashes());
    let (mut i, mut j, mut shared) = (0usize, 0usize, 0u32);
    while i < xs.len() && j < ys.len() {
        match xs[i].cmp(&ys[j]) {
            std::cmp::Ordering::Equal => {
                shared += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    f64::from(shared)
}

/// A document-similarity [`Coupling`]: edge weight between two documents is how many word-hashes
/// their [`Sketch`]es share. O(n²) all-pairs — the honest baseline before any bucketed
/// approximation (this workspace's own discipline: measure the exact primitive once before
/// approximating). At real corpus scale, bucket via [`min_hash_buckets`] first and build one
/// `Coupling` per bucket rather than one over the whole corpus.
#[must_use]
pub fn doc_similarity_coupling(docs: &[String]) -> Coupling {
    let sketches: Vec<Sketch> = docs.iter().map(|d| Sketch::of(d)).collect();
    let mut coupling = Coupling::new(docs.len());
    for i in 0..docs.len() {
        for j in (i + 1)..docs.len() {
            let shared = shared_hash_count(&sketches[i], &sketches[j]);
            if shared > 0.0 {
                coupling.fold(i as u32, j as u32, shared);
            }
        }
    }
    coupling
}

/// A diversity-stratified sample: `indices` into the original `docs`, chosen by sorting on the
/// first spectral mode's coordinate and taking `keep_n` evenly spaced positions — not the
/// top-`keep_n`-by-score documents a naive filter would keep. `cone_fraction` is
/// [`crate::spectral::SpectralEncoder::cone`], carried through rather than dropped: per
/// `AGENTS.md` REG-3, a low cone fraction is itself the finding — little topical structure for
/// `r` modes to capture — and a caller should read it before trusting the stratification.
pub struct DiverseSample {
    pub indices: Vec<usize>,
    pub cone_fraction: f64,
}

/// Build [`doc_similarity_coupling`], take its top-`r` spectral modes, and sample `keep_n`
/// documents stratified across the first mode's coordinate. `r`/`iters` are
/// [`Coupling::top_modes`]'s own parameters (mode count, power-iteration steps).
#[must_use]
pub fn diverse_sample(docs: &[String], r: usize, iters: usize, keep_n: usize) -> DiverseSample {
    let coupling = doc_similarity_coupling(docs);
    let encoder = coupling.encoder(r, iters);
    let n = docs.len();
    let keep_n = keep_n.min(n);
    if keep_n == 0 || encoder.dim() == 0 {
        return DiverseSample {
            indices: (0..keep_n).collect(),
            cone_fraction: encoder.cone(),
        };
    }
    let mut coords: Vec<(usize, f32)> = (0..n)
        .map(|i| (i, encoder.embed(i).first().copied().unwrap_or(0.0)))
        .collect();
    coords.sort_by(|a, b| a.1.total_cmp(&b.1));
    let indices = (0..keep_n).map(|k| coords[(k * n) / keep_n].0).collect();
    DiverseSample {
        indices,
        cone_fraction: encoder.cone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CountLM;

    fn two_topic_corpus() -> Vec<String> {
        vec![
            "recipe for baking sourdough bread with a wild yeast starter".to_string(),
            "how to knead sourdough dough and score bread before baking".to_string(),
            "a guide to fermenting sourdough starter and baking crusty bread".to_string(),
            "tips for shaping sourdough loaves before the final bake".to_string(),
            "the orbital mechanics of satellites around a planet".to_string(),
            "how astronomers calculate the orbital period of exoplanets".to_string(),
            "a survey of telescope observations of distant orbiting bodies".to_string(),
            "measuring the orbital eccentricity of comets in the solar system".to_string(),
        ]
    }

    #[test]
    fn doc_similarity_coupling_links_same_topic_not_cross_topic() {
        let docs = two_topic_corpus();
        let coupling = doc_similarity_coupling(&docs);
        // within-topic pair (both bread docs) should share more hashes than a cross-topic pair.
        let sketches: Vec<Sketch> = docs.iter().map(|d| Sketch::of(d)).collect();
        let within = shared_hash_count(&sketches[0], &sketches[1]);
        let cross = shared_hash_count(&sketches[0], &sketches[4]);
        assert!(
            within > cross,
            "same-topic docs should share more word-hashes than cross-topic ones"
        );
        assert!(!coupling.is_empty());
    }

    #[test]
    fn diverse_sample_covers_both_topics_not_just_one() {
        let docs = two_topic_corpus();
        let sample = diverse_sample(&docs, 2, 30, 2);
        assert_eq!(sample.indices.len(), 2);
        let has_bread = sample.indices.iter().any(|&i| i < 4);
        let has_astronomy = sample.indices.iter().any(|&i| i >= 4);
        assert!(
            has_bread && has_astronomy,
            "a diversity-stratified sample of 2 from 2 clear topic clusters should cover both, got {:?}",
            sample.indices
        );
        assert!(
            sample.cone_fraction > 0.0,
            "two structured clusters should show nonzero cone fraction"
        );
    }

    #[test]
    fn near_duplicate_pairs_finds_the_paraphrase_not_the_unrelated_doc() {
        let docs = vec![
            "The quick brown fox jumps over the lazy dog near the river bank".to_string(),
            "The quick brown fox jumps over the lazy dog by the river bank".to_string(),
            "Quarterly revenue increased by twelve percent across all regions this year"
                .to_string(),
        ];
        let pairs = near_duplicate_pairs(&docs, 0.8);
        assert_eq!(
            pairs,
            vec![(0, 1)],
            "only the near-identical pair should be reported"
        );
    }

    #[test]
    fn near_duplicate_pairs_empty_on_all_distinct_docs() {
        let docs = vec![
            "Alpha document about gardening techniques and soil composition".to_string(),
            "Beta document about maritime shipping routes across the Pacific".to_string(),
            "Gamma document about medieval architecture in northern Europe".to_string(),
        ];
        assert!(near_duplicate_pairs(&docs, 0.8).is_empty());
    }

    #[test]
    fn content_multiplicity_counts_sources_per_hash() {
        let docs = vec![
            SourcedDoc {
                content_hash: 1,
                source: "crawl-a".into(),
            },
            SourcedDoc {
                content_hash: 1,
                source: "crawl-b".into(),
            },
            SourcedDoc {
                content_hash: 2,
                source: "crawl-a".into(),
            },
        ];
        let table = content_multiplicity(&docs);
        assert_eq!(table.get(&1).copied().unwrap_or(0), 2);
        assert_eq!(table.get(&2).copied().unwrap_or(0), 1);
    }

    #[test]
    fn background_relative_bpb_is_lower_for_in_distribution_text() {
        let mut bg = CountLM::new(3);
        for _ in 0..20 {
            bg.fold(b"the quick brown fox jumps over the lazy dog");
        }
        let reader = bg.reader();
        let in_dist = background_relative_bpb("the quick brown fox", &reader);
        let out_dist = background_relative_bpb("xqzv jklm wprt qxyz", &reader);
        assert!(
            in_dist < out_dist,
            "in-distribution text should score lower bpb than gibberish"
        );
    }
}
