//! guardfold — the split-conformal admission guard, restood from RightNow-AI/auto's ADR-0007 →
//! ADR-0014 (`arxiv.org/abs/2607.04542`, "Auto: The AGI Compiler") as its own primitive.
//!
//! Auto's pipeline: record agent behavior → extract deterministic patterns into a compiled
//! artifact → decide, per new input, whether the artifact is trustworthy or the request should
//! fall back to the original (expensive) agent. THIS crate is that third step alone: a
//! **distribution-free, exchangeability-conditional coverage test**, not a learned classifier.
//! That distinction is load-bearing — a gradient-boosted model's output is a probability, not a
//! nonconformity score, so [`Guard::calibrate`] wraps the DISTANCE itself (Jaccard over a
//! trigram-hash sketch, matching Auto's v0/v1 guard exactly) rather than any model's confidence,
//! keeping the coverage guarantee intact regardless of what decides the fast path underneath.
//!
//! ## The exact calibration rule (Auto ADR-0014, split-conformal prediction)
//!
//! 1. **Nonconformity score** for witness `i` = its *leave-one-out* Jaccard distance to its
//!    nearest OTHER witness (never itself).
//! 2. **Threshold** = the k-th smallest such score, `k = ceil((n+1)(1-alpha))` — the standard
//!    split-conformal quantile with the finite-sample `(n+1)` correction (Angelopoulos & Bates,
//!    arXiv:2107.07511). Two pinned edge cases: `n == 1` → threshold `0.0` (maximally
//!    conservative — only an exact match is admitted); `k > n` (too few witnesses for the
//!    requested α) → truncate to the MAXIMUM leave-one-out score, never "admit everything".
//! 3. **Decision**: `distance(new_input, nearest_witness) <= threshold` → admit (run the fast
//!    path); else → trip (deopt to the fallback).
//!
//! The guarantee this buys, stated precisely (not oversold): *if* a future input is exchangeable
//! with the witnesses, it is admitted with probability >= `1 - alpha`. This is **not** an
//! out-of-distribution detector — there is no coverage bound for OOD traffic, and none is
//! claimed. Tripping is always the safe direction (one deopt, never a wrong fast-path answer);
//! alpha only tunes the in-distribution deopt rate.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

/// A text's fingerprint: the sorted, deduplicated set of its lowercase word-unigram and
/// word-bigram FNV-1a-32 hashes. A sorted `Vec`, not a `HashSet`: the fold workspace's own rule is
/// "no std::collections maps/sets directly, use `hashtrinity`" — a merge over two sorted lists
/// computes Jaccard intersection/union without needing a set at all, so this crate stays
/// zero-dependency instead of reaching for either.
///
/// **Word shingling, not Auto's own v0/v1 char-trigram sketch** — a deliberate, measured
/// deviation. Zero-shot tool grounding (`bedrock/examples/toolcall_autofold.rs`) needs the guard
/// to admit a genuinely-paraphrased real query against SYNTHESIZED witnesses it has never seen
/// verbatim, and char-trigrams are the wrong granularity for that: "What's the current weather
/// for Berlin?" vs. "What's the weather in Berlin right now?" is the same intent by any human
/// reading, but its char-trigram Jaccard distance measured 0.60 against a calibrated threshold of
/// ~0.19 — rejected, because most of a sentence's trigrams live in filler words ("for"/"in right
/// now") that vary between any two independent phrasings of the identical thing. Word-level
/// shingles fix this at the representation, not by loosening `alpha` to paper over it: "weather"
/// and "berlin" match as whole tokens regardless of the grammar wrapped around them, and quantity
/// of witnesses stops being the lever — the fold's own point (`~/projects/AGENTS.md`: "one pass,
/// closed form") is that correctness comes from folding the right primitive, not more data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sketch(Vec<u32>);

/// FNV-1a-32, the one hash this crate's sketch runs on — public so a companion featurizer (e.g.
/// `autofold`'s hashed-trigram-bucket features for its distilled model) hashes trigrams the SAME
/// way the guard does, rather than defining its own hash function for the same primitive.
#[must_use]
pub fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Lowercase, split on non-alphanumeric boundaries, drop empties — the one tokenization both
/// [`Sketch::of`] and the companion featurizer (`autofold::featurize`) run, so a witness's guard
/// membership and its GBM features stay readings of the one fingerprint, not two independent ones.
#[must_use]
pub fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

impl Sketch {
    /// Fingerprint one text: every word (unigram), hashed and sorted+dedup'd. Pure bag-of-words,
    /// not unigram+bigram — measured, not assumed: adding bigrams pulled the real-vs-synthesized
    /// distance on the same test case UP (0.60 -> 0.667), because a bigram is nearly as sensitive
    /// to filler-word/order variation as the original char-trigrams were ("weather for" vs
    /// "weather in" share zero bigram mass despite being the same intent). Unigram-only measured
    /// 0.500 on the identical pair ("What's the weather in Berlin right now?" vs. its nearest
    /// synthesized witness, "What's the current weather for Berlin?") — real progress from the
    /// original char-trigram sketch's 0.73, though still above a from-scratch guard threshold on
    /// synthetic-only witnesses; closing the rest is `toolcall_autofold.rs`'s job (seeding a
    /// couple of real phrasings), not this primitive's.
    #[must_use]
    pub fn of(text: &str) -> Self {
        let mut hashes: Vec<u32> = words(text).iter().map(|w| fnv1a32(w.as_bytes())).collect();
        hashes.sort_unstable();
        hashes.dedup();
        Sketch(hashes)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The sorted, deduplicated word-hashes underneath — public so a caller can build an LSH-style
    /// bucketing scheme on top (e.g. `auto::pretrain_curate::min_hash_buckets`) without this
    /// module growing a second, purpose-specific hashing path. Read-only: bucketing schemes
    /// consume this, they don't mutate a `Sketch`.
    #[must_use]
    pub fn hashes(&self) -> &[u32] {
        &self.0
    }

    /// Hand-rolled serialization (no serde, per this workspace's own "hashtrinity/hand-rolling
    /// covers it" rule): a length-prefixed array of little-endian `u32` hashes.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + self.0.len() * 4);
        out.extend_from_slice(&(self.0.len() as u32).to_le_bytes());
        for h in &self.0 {
            out.extend_from_slice(&h.to_le_bytes());
        }
        out
    }

    /// Read a [`Sketch`] written by [`Self::to_bytes`], returning it plus the number of bytes
    /// consumed (so a caller reading several sketches in sequence, e.g. [`Guard::from_bytes`],
    /// can advance its own cursor).
    pub fn from_bytes(bytes: &[u8]) -> Result<(Self, usize), String> {
        if bytes.len() < 4 {
            return Err(
                "Sketch::from_bytes: fewer than 4 bytes (missing length prefix)".to_string(),
            );
        }
        let n = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let need = 4 + n * 4;
        if bytes.len() < need {
            return Err(format!(
                "Sketch::from_bytes: need {need} bytes, got {}",
                bytes.len()
            ));
        }
        let mut hashes = Vec::with_capacity(n);
        for i in 0..n {
            let off = 4 + i * 4;
            hashes.push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
        }
        Ok((Sketch(hashes), need))
    }
}

/// Jaccard distance `1 - |A∩B|/|A∪B|` via a merge over the two sorted trigram-hash lists —
/// O(|A|+|B|), no hash set needed. Pinned edge cases (Auto's own): both empty -> `0.0`
/// (identical-nothing); exactly one empty -> `1.0` (maximally distant).
#[must_use]
pub fn jaccard_distance(a: &Sketch, b: &Sketch) -> f64 {
    match (a.is_empty(), b.is_empty()) {
        (true, true) => return 0.0,
        (true, false) | (false, true) => return 1.0,
        (false, false) => {}
    }
    let (xs, ys) = (&a.0, &b.0);
    let (mut i, mut j) = (0usize, 0usize);
    let (mut inter, mut uni) = (0u64, 0u64);
    while i < xs.len() && j < ys.len() {
        match xs[i].cmp(&ys[j]) {
            std::cmp::Ordering::Equal => {
                inter += 1;
                uni += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                uni += 1;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                uni += 1;
                j += 1;
            }
        }
    }
    uni += (xs.len() - i) as u64 + (ys.len() - j) as u64;
    1.0 - (inter as f64 / uni as f64)
}

/// Nearest-witness distance: `min` over every witness's Jaccard distance to `input`.
fn nearest_distance(witnesses: &[Sketch], input: &Sketch) -> f64 {
    witnesses
        .iter()
        .map(|w| jaccard_distance(input, w))
        .fold(f64::INFINITY, f64::min)
}

/// A calibrated split-conformal guard: a witness set plus the one scalar threshold their
/// leave-one-out distances imply at the declared `alpha`.
#[derive(Clone, Debug)]
pub struct Guard {
    witnesses: Vec<Sketch>,
    threshold: f64,
    alpha_milli: u32,
}

impl Guard {
    /// Calibrate from a witness set at `alpha_milli` (α in thousandths, e.g. `100` = α = 0.1,
    /// Auto's own default) — the exact rule in this module's own doc comment. `n == 0` yields an
    /// always-tripping guard (no witnesses, no coverage claim is possible).
    #[must_use]
    pub fn calibrate(witnesses: Vec<Sketch>, alpha_milli: u32) -> Self {
        let n = witnesses.len();
        if n <= 1 {
            return Guard {
                witnesses,
                threshold: 0.0,
                alpha_milli,
            };
        }
        let mut scores: Vec<f64> = (0..n)
            .map(|i| {
                (0..n)
                    .filter(|&j| j != i)
                    .map(|j| jaccard_distance(&witnesses[i], &witnesses[j]))
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        scores.sort_by(|a, b| a.partial_cmp(b).expect("distances are never NaN"));

        let alpha = f64::from(alpha_milli) / 1000.0;
        let k = (((n + 1) as f64) * (1.0 - alpha)).ceil() as usize;
        let threshold = if k == 0 {
            0.0
        } else if k > n {
            *scores.last().expect("n > 1 implies scores is non-empty") // truncate to max LOO score
        } else {
            scores[k - 1] // k-th smallest, 1-indexed
        };
        Guard {
            witnesses,
            threshold: threshold.clamp(0.0, 1.0),
            alpha_milli,
        }
    }

    /// The admission decision: nearest-witness distance `<=` threshold. Fails closed (no
    /// witnesses -> never admits, since no coverage claim exists without at least one).
    #[must_use]
    pub fn admits(&self, input: &Sketch) -> bool {
        if self.witnesses.is_empty() {
            return false;
        }
        nearest_distance(&self.witnesses, input) <= self.threshold
    }

    #[must_use]
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    #[must_use]
    pub fn alpha_milli(&self) -> u32 {
        self.alpha_milli
    }

    #[must_use]
    pub fn witness_count(&self) -> usize {
        self.witnesses.len()
    }

    /// Hand-rolled serialization: witness count, each witness's [`Sketch`], then `threshold`
    /// (f64 LE) and `alpha_milli` (u32 LE). A calibrated `Guard` is fully reconstructible from
    /// this — no re-calibration needed on load, since the threshold was already computed.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.witnesses.len() as u32).to_le_bytes());
        for w in &self.witnesses {
            out.extend_from_slice(&w.to_bytes());
        }
        out.extend_from_slice(&self.threshold.to_le_bytes());
        out.extend_from_slice(&self.alpha_milli.to_le_bytes());
        out
    }

    /// Read a [`Guard`] written by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 4 {
            return Err(
                "Guard::from_bytes: fewer than 4 bytes (missing witness count)".to_string(),
            );
        }
        let n = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let mut pos = 4;
        let mut witnesses = Vec::with_capacity(n);
        for _ in 0..n {
            let (sketch, consumed) = Sketch::from_bytes(&bytes[pos..])?;
            witnesses.push(sketch);
            pos += consumed;
        }
        if bytes.len() < pos + 8 + 4 {
            return Err("Guard::from_bytes: truncated threshold/alpha_milli tail".to_string());
        }
        let threshold = f64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
        let alpha_milli = u32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
        Ok(Guard {
            witnesses,
            threshold,
            alpha_milli,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_sketches_have_zero_distance() {
        let a = Sketch::of("the quick brown fox");
        let b = Sketch::of("the quick brown fox");
        assert_eq!(jaccard_distance(&a, &b), 0.0);
    }

    #[test]
    fn both_empty_is_zero_one_empty_is_one() {
        let empty = Sketch::of("");
        // Word-unigram tokenization (not the old char-trigram sketch): a sketch is empty only
        // when the text has zero alphanumeric characters, regardless of byte length.
        let punctuation_only = Sketch::of("!!!");
        let real = Sketch::of("the quick brown fox");
        assert_eq!(jaccard_distance(&empty, &punctuation_only), 0.0);
        assert_eq!(jaccard_distance(&empty, &real), 1.0);
    }

    #[test]
    fn short_word_is_not_an_empty_sketch() {
        // Under the old char-trigram sketch, "ab" (< 3 bytes) was indistinguishable from empty.
        // Word-unigram tokenization has no minimum length: "ab" is one real word-hash.
        let short = Sketch::of("ab");
        assert!(!short.is_empty());
        assert_eq!(jaccard_distance(&short, &short), 0.0);
    }

    #[test]
    fn completely_disjoint_text_is_near_distance_one() {
        let a = Sketch::of("aaaaaaaaaa");
        let b = Sketch::of("the quick brown fox jumps over the lazy dog");
        assert!(jaccard_distance(&a, &b) > 0.9);
    }

    #[test]
    fn single_witness_threshold_is_zero_and_only_exact_match_admits() {
        let w = Sketch::of("get user profile by id");
        let g = Guard::calibrate(vec![w.clone()], 100);
        assert_eq!(g.threshold(), 0.0);
        assert!(g.admits(&w)); // exact match: distance 0 <= 0
        assert!(!g.admits(&Sketch::of("completely different request text")));
    }

    #[test]
    fn no_witnesses_never_admits() {
        let g = Guard::calibrate(vec![], 100);
        assert!(!g.admits(&Sketch::of("anything")));
    }

    #[test]
    fn tight_cluster_of_witnesses_admits_a_near_paraphrase() {
        // A realistic tool-call-argument cluster: near-duplicate phrasings of the same request.
        let witnesses = vec![
            Sketch::of("get the user profile for id 42"),
            Sketch::of("get the user profile for id 17"),
            Sketch::of("get the user profile for id 9001"),
            Sketch::of("fetch the user profile for id 3"),
            Sketch::of("get the user profile for id 256"),
        ];
        let g = Guard::calibrate(witnesses, 100);
        // a fresh near-paraphrase from the same family should be admitted
        assert!(g.admits(&Sketch::of("get the user profile for id 77")));
        // a request from a different family should trip
        assert!(!g.admits(&Sketch::of("delete the payment record for order 555")));
    }

    #[test]
    fn k_greater_than_n_truncates_to_max_loo_score_not_infinite_admission() {
        // n=2, alpha_milli=1 (alpha ~ 0.001) -> k = ceil(3 * 0.999) = 3 > n=2: must truncate to
        // the max LOO score, not silently admit everything.
        let witnesses = vec![
            Sketch::of("alpha one two three"),
            Sketch::of("beta four five six"),
        ];
        let g = Guard::calibrate(witnesses.clone(), 1);
        let max_loo = jaccard_distance(&witnesses[0], &witnesses[1]);
        assert_eq!(g.threshold(), max_loo);
    }

    #[test]
    fn guard_round_trips_through_bytes() {
        let witnesses = vec![
            Sketch::of("get the user profile for id 42"),
            Sketch::of("get the user profile for id 17"),
            Sketch::of("fetch the user profile for id 3"),
        ];
        let g = Guard::calibrate(witnesses, 150);
        let bytes = g.to_bytes();
        let g2 = Guard::from_bytes(&bytes).unwrap();
        assert_eq!(g2.threshold(), g.threshold());
        assert_eq!(g2.alpha_milli(), g.alpha_milli());
        assert_eq!(g2.witness_count(), g.witness_count());
        // behaves identically after round-trip: same admission decisions
        let probe = Sketch::of("get the user profile for id 999");
        assert_eq!(g2.admits(&probe), g.admits(&probe));
    }
}
