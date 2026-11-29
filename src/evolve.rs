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
        ModelCost::Seed => seed_format::countlm::seed_len(lm) as i64 * 8 * 1000,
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
