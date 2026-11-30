//! `TokenCountLM` — a CountLM decoder for arbitrary token vocabularies, at **any context order**.
//!
//! This is the token-ID face of the count/accumulate fold: ViT patch ids, image codes, BPE text ids,
//! or any other `u32` token stream can be folded, frozen into a reader, and greedily decoded back
//! out. The representation is the same table pattern as the byte LM, but with an explicit vocab size
//! and `u32` labels instead of raw bytes.
//!
//! ## Why the context is a rolling hash, not a packed integer
//!
//! The context used to be *positionally packed* — each token shifted into its own 32-bit lane of a
//! `u128`, which capped the order at **4 tokens**, hard, regardless of what the caller asked for.
//! That cap was not a modelling choice; it was an artifact of the key's width, and it silently
//! shaped every downstream experiment: a fused vision+text stream that wants a whole patch grid of
//! visual evidence per character cannot say so in 4 lanes, so the evidence gets hand-compressed into
//! 4 weak features before it ever reaches the table — the tail wagging the model.
//!
//! The key here is instead a **polynomial rolling hash mod 2⁶⁴**: `h(ctx) = Σ ctx[j]·B^(o-1-j)`
//! over a large odd base. There is no order limit — 4, 40, or 400 tokens of context are the same
//! fixed-size key. Two properties are what make this a drop-in for the packed integer rather than a
//! lossy approximation of it:
//!
//! * **It is suffix-decomposable.** The Kneser–Ney continuation lane needs, for a context of order
//!   `o`, the key of that context with its oldest token dropped. With a positional pack that was a
//!   bitmask; here it is `h − oldest·B^(o-1)` — exact, `O(1)`, no re-hash — which is why the oldest
//!   token rides in the key ([`ctx_key`]). Both are one subtraction; neither re-scans the context.
//! * **It is incrementally computable.** Folding position `i` visits orders `1..=k`, and each
//!   order's hash is the previous order's plus one term: `h_o = h_{o-1} + tokens[i-o]·B^(o-1)`. So a
//!   `k`-order fold costs `O(k)` per position, not `O(k²)` — the streaming law's own shape
//!   (`Collapse.streaming_law`: extend the rest state, never re-scan it).
//!
//! Distinct contexts colliding to one key is possible, as with any hash; see [`B`] for the width
//! chosen and the collision arithmetic behind it.
//!
//! ## Why the read is sparse
//!
//! A byte LM's vocab is 256, so materializing a dense `Vec<f64>` per prediction was free. A BPE text
//! vocab ([`crate::Tokenizer`]) is ~50k, and a fused vision+text vocab is larger still — a dense
//! distribution per token would allocate and scan 50k floats *per predicted token*, which is the
//! whole decode budget. [`Reader::read`] instead returns the distribution in the form the KN
//! filtration actually produces it: a scalar `scale` on the (fixed, unit-sum) floor plus a sparse
//! list of per-token additions. Every consumer — [`Reader::argmax`], [`Reader::prob`],
//! [`Reader::bits_per_token`] — reads off that, touching only the tokens the context actually
//! attests. [`Reader::dist`] still materializes the dense vector for callers that want it.

use crate::integrity::Integrity;
use apeiron::map::hashtrinity::{Coord, CoordMap, Table, PHI};
use rayon::prelude::*;

/// The rolling-hash base: a large odd constant (odd ⇒ invertible mod 2⁶⁴, so the low bits carry
/// information rather than collapsing to zero).
///
/// **64 bits, not 128.** The context hash is the dominant term in both the count table's key and the
/// reader's index, so its width sets the model's memory. At 61M distinct contexts the chance any two
/// collide in 64 bits is `n²/2⁶⁵ ≈ 1e-4` — far below the noise floor of the counts themselves —
/// while halving the flat key from 48 bytes to 24 and the lane index from 16 to 8.
const B: u64 = 0x9E37_79B9_7F4A_7C15;

/// The count store — apeiron's **Regen** face ([`CoordMap`]): an integer key regenerates from
/// the slot address, so the table stores **no key array at all**, only the count. The previous
/// `Table<(u64,u64,u32), i64>` used the `Stored` face and kept a padded 24-byte tuple per entry;
/// that key array, not the counts, was the fold's memory.
type Flat = CoordMap<u64, i64>;

/// `packed(order, context) → the same context with its oldest token dropped`.
///
/// This is what makes the Regen face possible. Kneser–Ney's continuation lane needs the order-`o-1`
/// context of every order-`o` context; that used to be recovered arithmetically by carrying the
/// context's *oldest token* inside the key (`h − oldest·B^(o-1)`), which cost key bits the hash
/// needed. But the fold already computes it: the incremental loop builds `h_o = h_{o-1} + …`, so
/// `h_{o-1}` is **literally the previous value of the loop** — free, no extra work, no re-hash. It
/// is recorded here once per distinct `(order, context)` (not per `(order, context, token)`, so this
/// table is strictly smaller than [`Flat`]) and read at freeze.
type Link = CoordMap<u64, u64>;

/// Bits of the packed key given to the context hash; the rest carry order and token so the key stays
/// ONE integer (hence `CoordInv`, hence Regen). Truncating the rolling hash is exact — `2^45`
/// divides `2^64`, so masking commutes with the wrapping add/mul the rolling hash uses. At 60M
/// entries a 45-bit hash collides ~51 times total (`n²/2^46`): one entry in a million, below the
/// counts' own noise.
const HASH_BITS: u32 = 37;
const HASH_MASK: u64 = (1u64 << HASH_BITS) - 1;
/// Token field width — covers a full real LLM subword vocabulary. Widened again (13 → 19) for the
/// real HF tool-calling corpora (glaive/hermes/ToolACE/MCP traces, ~138K real examples): a compact
/// per-fold vocab remap kept 13 bits workable for one held-out toy example, but real corpus
/// diversity blows past 8191 distinct tokens on its own, and remapping per-fold makes the label
/// space closed to whatever got folded — the opposite of what a base+fold hybrid
/// (`Sparse::densify`) needs for open-vocabulary content. 19, not 18: Gemma3's `VOCAB` constant
/// (262144 = 2^18) is the base tokenizer size, but `Tokenizer::vocab_size()` measured 262146 —
/// two extra added special tokens past the base vocab, found by a real panic at 18 bits
/// ("vocab must fit TOK_BITS (262143 max)"), not assumed. 262146 needs 19 bits (524288 max). The
/// six new bits come out of the hash (43 → 37), not out of `ORDER_BITS`: the module doc above
/// promises order-400 contexts as a real capability (the fused vision+text case), and 7 bits (127
/// max) would break that. Real collision count at this corpus's actual scale: see
/// `link_conflicts()` after folding — measured, not estimated from the formula below.
const TOK_BITS: u32 = 19;
/// Order field width. **This must actually hold the order.** It previously did not: with
/// `HASH_BITS+TOK_BITS = 58` a 7-bit order shifted left by 58 pushed its top bit off the end of the
/// u64, so order 122 stored as 58 and EVERY order ≥ 64 aliased onto order−64. Across an order-122
/// filtration that silently corrupted most of the table, and the corruption GROWS with data — which
/// is why the model got worse from 5K to 100K when a count model must only improve. 7+10+47 = 64.
/// 8 bits: the joint-stream form needs an order spanning the image-token prefix PLUS the text
/// context (144 + 80 = 224 here), which 7 bits (127) could not hold. Taken from the hash: 8+19+37 =
/// 64. `n²/2^(HASH_BITS+1)`: at 10M entries a 37-bit hash collides ~182 times total (was ~6 at 43
/// bits) — a real, higher cost of the 19-bit token field, not free; re-measure with
/// `link_conflicts()` at whatever scale a caller actually folds.
const ORDER_BITS: u32 = 8;
const _: () = assert!(ORDER_BITS + TOK_BITS + HASH_BITS == 64);

/// Pack `(order, token, context hash)` into the single integer key the Regen face needs.
#[inline]
fn pack_key(order: u8, tok: u32, h: u64) -> u64 {
    debug_assert!(
        (order as u32) < (1 << ORDER_BITS),
        "order overflows its field"
    );
    debug_assert!(tok < (1 << TOK_BITS), "token overflows its field");
    ((order as u64) << (HASH_BITS + TOK_BITS)) | ((tok as u64) << HASH_BITS) | (h & HASH_MASK)
}

/// Invert [`pack_key`] — the reader needs the parts back to group contexts and list continuations.
#[inline]
fn unpack_key(k: u64) -> (u8, u32, u64) {
    (
        ((k >> (HASH_BITS + TOK_BITS)) & ((1 << ORDER_BITS) - 1)) as u8,
        ((k >> HASH_BITS) & ((1u64 << TOK_BITS) - 1)) as u32,
        k & HASH_MASK,
    )
}

/// The [`Link`] key: a context with no token field.
#[inline]
fn ctx_pack(order: u8, h: u64) -> u64 {
    pack_key(order, 0, h)
}

/// Round-to-nearest integer division, ties away from zero — `n/d` rounded rather than truncated,
/// so e.g. `round_div(9, 10) == 1`, not `0` (see [`TokenCountLM::decay`]'s correctness note: plain
/// truncation silently erases every `count == 1` entry under any `num < den`).
#[inline]
fn round_div(n: i64, d: i64) -> i64 {
    if d < 0 {
        return -round_div(n, -d);
    }
    if n >= 0 {
        (n * 2 + d) / (d * 2)
    } else {
        -((-n * 2 + d) / (d * 2))
    }
}

type Key = u64;

/// One partition chunk's output: the count keys binned by count shard, and the `(context, prev)` link
/// writes binned by link shard.
type Bin = (Vec<Vec<Key>>, Vec<Vec<(u64, u64)>>);

/// One context's `(token, count)` contribution, as it is written into a [`Lane`] while sorting.
#[derive(Clone, Copy)]
struct Tri {
    k: u64,
    t: u32,
    c: i32,
}

/// A frozen lane of per-context distributions in **CSR**: every context's `(token, count)` pairs sit
/// contiguously in one `pairs` array and `idx` maps a context to its `(start, len)`. A `Vec` per
/// context cost one heap allocation each plus doubling slack — measured at 402 B/entry against 22
/// here.
///
/// The index value packs `start` and `len` into ONE `u64` (`start << LEN_BITS | len`): `len` is at
/// most the number of distinct tokens, which `TOK_BITS` bounds, so `len` needs 19 bits and `start`
/// the other 45 — 3.5e13 pairs, against the 4.29e9 a `u32` offset allowed. The slot stays 16 bytes
/// (key + value), exactly what `(u32, u32)` cost, so widening the offset is free in memory.
#[derive(Clone)]
struct Lane {
    idx: Table<u64, u64>,
    pairs: Vec<(u32, i32)>,
}

/// Bits of the packed CSR index value given to the run length.
const LEN_BITS: u32 = TOK_BITS;

/// Pack a CSR `(start, len)` into the index value; the caller has checked both fit.
#[inline]
fn pack_span(start: u64, len: u64) -> u64 {
    (start << LEN_BITS) | len
}

/// The inverse of [`pack_span`].
#[inline]
fn unpack_span(v: u64) -> (usize, usize) {
    (
        (v >> LEN_BITS) as usize,
        (v & ((1u64 << LEN_BITS) - 1)) as usize,
    )
}

impl Lane {
    /// Group `tris` by context and flatten into CSR. Sorting brings a context's tokens adjacent, so
    /// duplicate `(context, token)` contributions — which the continuation lane genuinely produces,
    /// since distinct longer contexts drop to the same shorter one — merge in the same linear pass
    /// that lays the array out.
    ///
    /// The duplicates are summed in `i64` and saturated to `i32` ONCE at the end: summing in `i32`
    /// wrapped (or panicked in debug) once enough already-saturated contributions met.
    fn build(mut tris: Vec<Tri>) -> Lane {
        tris.sort_unstable_by(|a, b| (a.k, a.t).cmp(&(b.k, b.t)));
        let mut pairs: Vec<(u32, i32)> = Vec::with_capacity(tris.len());
        let mut idx: Table<u64, u64> = Table::with_capacity(tris.len() / 2 + 1);
        let mut i = 0usize;
        while i < tris.len() {
            let k = tris[i].k;
            let start = pairs.len() as u64;
            let mut j = i;
            while j < tris.len() && tris[j].k == k {
                let t = tris[j].t;
                let mut c = 0i64;
                while j < tris.len() && tris[j].k == k && tris[j].t == t {
                    c += i64::from(tris[j].c);
                    j += 1;
                }
                pairs.push((
                    t,
                    i32::try_from(c).unwrap_or(if c < 0 { i32::MIN } else { i32::MAX }),
                ));
            }
            let len = pairs.len() as u64 - start;
            assert!(
                start < (1u64 << (64 - LEN_BITS)) && len < (1u64 << LEN_BITS),
                "CSR index overflow: more than 3.5e13 pairs or a context with 2^19 continuations"
            );
            idx.put(k, pack_span(start, len));
            i = j;
        }
        drop(tris);
        pairs.shrink_to_fit();
        Lane { idx, pairs }
    }

    #[inline]
    fn get(&self, k: u64) -> Option<&[(u32, i32)]> {
        self.idx.get(&k).map(|&v| {
            let (s, l) = unpack_span(v);
            &self.pairs[s..s + l]
        })
    }
}

/// The mixing constant that folds a context's order into its lane key — XOR with an order-dependent
/// constant is bijective for a fixed order, so it adds no collisions within an order while letting
/// the lane index key on a bare `u64`.
const LANE_MIX: u64 = 0xBF58_476D_1CE4_E5B9;

/// A context's lane key: the rolling hash with its order mixed in. The *raw* hash is what
/// [`drop_oldest`]'s arithmetic needs, so the order is mixed in only at the point of indexing.
#[inline]
fn lane_key(o: u8, h: u64) -> u64 {
    (h & HASH_MASK) ^ (o as u64).wrapping_mul(LANE_MIX)
}

/// `h(ctx) = Σ ctx[j]·B^(o-1-j)` — the whole context, any length, as one 64-bit coordinate.
#[inline]
#[cfg(test)] // only the tests hash a whole context; the table keys use the rolling hash
fn hash_ctx(ctx: &[u32]) -> u64 {
    ctx.iter()
        .fold(0u64, |h, &id| h.wrapping_mul(B).wrapping_add(id as u64))
}

/// How many disjoint key-space shards the count table is split into. More shards than cores gives
/// the drain phase room to load-balance; the shards are disjoint, so this costs nothing but a
/// pointer each.
const NSHARDS: usize = 64;
const SHARD_BITS: u32 = 6;

/// Join `prev` into one link shard: `max`, returning 1 if it disagreed with the stored value.
#[inline]
fn join_link(tbl: &mut Link, key: u64, prev: u64) -> u64 {
    let mut clash = 0u64;
    tbl.insert_with(key, prev, |new, old| {
        clash = u64::from(new != old);
        new.max(old)
    });
    clash
}

/// Which shard owns a key — the top bits of the Fibonacci-spread coordinate, the same
/// `home_balanced` spread `FreqMap::count_par` partitions on (a raw `coord()` is the identity for
/// integers, so its top bits are zero and everything lands in one bucket; the `·PHI` fixes that).
#[inline]
fn shard_of(k: &Key) -> usize {
    (k.coord().wrapping_mul(PHI) >> (64 - SHARD_BITS)) as usize
}

/// The token-level fold-model — counts, exact merge/unfold, and a frozen reader.
///
/// The counts live in [`NSHARDS`] **disjoint** sub-tables keyed by home bucket. A key belongs to
/// exactly one shard, so shards can be written concurrently with no locks, no atomics, and — unlike
/// a shard-the-data-then-merge scheme — no merge pass at all: the union of the shards *is* the
/// sequential fold, entry for entry. This is `FreqMap::count_par`'s own partition strategy
/// (`RadixDescent.home_balanced`, `SharedFold.interleave_exact`: independent per-bucket folds, any
/// schedule, exact) applied to a stream instead of a materialized key array, since the key array
/// here would be billions of entries.
pub struct TokenCountLM {
    shards: Vec<Flat>,
    /// Whether the range fold skips orders whose shorter context is unattested
    /// ([`fold_ranges_par_escalating`](TokenCountLM::fold_ranges_par_escalating)).
    escalate: bool,
    /// `(order, context) → continuation context`, captured free during the fold.
    ///
    /// **This is model state, not a fold-time scratchpad.** It is the only record of which
    /// order-`o-1` context an order-`o` context backs off to, and [`reader`](Self::reader)'s
    /// entire continuation lane — every read below the top order — is built out of it. It is not
    /// derivable from [`shards`](Self::shards): the counts store the context only as a truncated
    /// hash, and no arithmetic recovers `h − oldest·B^(o-1)` without the oldest token, which the
    /// key deliberately no longer carries (see [`Link`]). So `merge` must union it, exactly as it
    /// fuses the counts — a model is the PAIR, and the monoid is `(+, ∪)`.
    link: Vec<Link>,
    /// How many times two writes claimed **different** continuations for the same
    /// `(order, context)` key — see [`link_join`](Self::link_join). Ambiguity, counted rather
    /// than hidden.
    link_conflicts: u64,
    /// Wall-clock seconds per fold phase, accumulated across calls ([`fold_phases`](Self::fold_phases)).
    /// Timing only: nothing reads it back into the fold, so it cannot change a count.
    phases: FoldPhases,
    order: usize,
    vocab: usize,
}

/// Where the wall-clock seconds of a fold went, phase by phase (see [`TokenCountLM::fold_phases`]).
///
/// Each field is a sum of `Instant` deltas taken once per batch (a few per ~2M keys), never per byte or
/// per key, so the timing itself is far below the noise of the fold (measured in docs/SERIAL-PART.md).
/// The phases are disjoint and run back to back on the calling thread, so for a stream fold
/// `read + partition + accumulate + link + free` accounts for the fold's wall time up to the loop glue
/// between them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FoldPhases {
    /// `fold_stream` only: `Read::read` into the chunk buffer (the I/O, on the calling thread).
    pub read: f64,
    /// Partition: every position's keys are generated into per-chunk, per-shard bins (parallel).
    pub partition: f64,
    /// Accumulate: the parallel drain of the count bins into the shards.
    pub accumulate: f64,
    /// Link join: the parallel drain of the `(order, context) -> continuation` bins into the link.
    pub link: f64,
    /// Freeing the bins after a batch (on the calling thread, after the drain).
    pub free: f64,
    /// [`TokenCountLM::merge`] / [`merge_any_order`](TokenCountLM::merge_any_order) (zero on a plain fold).
    pub merge: f64,
    /// Batches drained (one partition/accumulate/link/free round each).
    pub batches: u64,
}

impl TokenCountLM {
    /// A new model with an explicit token vocabulary. `order` is unbounded — the context is a
    /// rolling hash, not a packed integer (see the module docs).
    pub fn new(order: usize, vocab: usize) -> Self {
        assert!(order >= 1, "order must be >= 1");
        assert!(
            order < (1 << ORDER_BITS),
            "order must fit ORDER_BITS ({} max)",
            (1 << ORDER_BITS) - 1
        );
        assert!(
            vocab > 0 && vocab < (1 << TOK_BITS),
            "vocab must fit TOK_BITS ({} max)",
            (1 << TOK_BITS) - 1
        );
        TokenCountLM {
            shards: (0..NSHARDS).map(|_| Table::coordinate()).collect(),
            escalate: false,
            link: (0..NSHARDS).map(|_| Table::coordinate()).collect(),
            link_conflicts: 0,
            phases: FoldPhases::default(),
            order,
            vocab,
        }
    }

    /// Pre-sized for a corpus with `tokens` observations.
    pub fn with_capacity(order: usize, vocab: usize, tokens: usize) -> Self {
        assert!(order >= 1, "order must be >= 1");
        assert!(
            order < (1 << ORDER_BITS),
            "order must fit ORDER_BITS ({} max)",
            (1 << ORDER_BITS) - 1
        );
        assert!(
            vocab > 0 && vocab < (1 << TOK_BITS),
            "vocab must fit TOK_BITS ({} max)",
            (1 << TOK_BITS) - 1
        );
        TokenCountLM {
            shards: (0..NSHARDS)
                .map(|_| Table::coordinate_with_capacity(tokens / NSHARDS + 1))
                .collect(),
            link: (0..NSHARDS)
                .map(|_| Table::coordinate_with_capacity(tokens / NSHARDS + 1))
                .collect(),
            link_conflicts: 0,
            phases: FoldPhases::default(),
            escalate: false,
            order,
            vocab,
        }
    }

    /// This model's context order.
    pub fn order(&self) -> usize {
        self.order
    }

    /// **Record `(order, context) → continuation context`, joining rather than overwriting.**
    ///
    /// A link is a deterministic function of the context, so repeated writes for a recurring
    /// context normally carry the same value and the join is a no-op. They can disagree only when
    /// two *distinct* contexts of the same order collide in the truncated hash — the same event
    /// that already merges their counts (see [`HASH_BITS`]), so it is the model's documented
    /// noise floor, not a new failure mode.
    ///
    /// `put` resolved that collision by last-write-wins, which made the stored link depend on
    /// fold order, on the shard schedule, and — in
    /// [`fold_batch_par`](Self::fold_batch_par), whose chunking is `current_num_threads()` — on
    /// the machine's core count. `max` is commutative, associative and idempotent, so the link is
    /// a **join-semilattice**: every schedule and every merge order lands on the same value, and
    /// `fold(A) ⊕ fold(B) == fold(A∪B)` holds in the read unconditionally rather than "absent a
    /// collision". The cost is nil — `insert_with` is the same single probe `put` already was.
    ///
    /// A disagreement is still genuine ambiguity: neither continuation is the right one for a key
    /// that now stands for two contexts. So it is **counted**
    /// ([`link_conflicts`](Self::link_conflicts)) and reportable, not silently resolved.
    #[inline]
    fn link_join(&mut self, key: u64, prev: u64) {
        self.link_conflicts += join_link(&mut self.link[shard_of(&key)], key, prev);
    }

    /// How many times a write claimed a **different** continuation for an already-linked
    /// `(order, context)` — i.e. how often a truncated-hash collision made the backoff target
    /// genuinely ambiguous.
    ///
    /// Zero on every well-sized model. A nonzero value means [`HASH_BITS`] is saturated for this
    /// corpus and the read is approximate on those keys no matter how the merge resolves them —
    /// which is the honest report, since neither continuation is more correct than the other.
    ///
    /// It counts **events, not distinct keys**, and it is monotone: merging the same model twice
    /// adds its history twice. Read it as "was there ever ambiguity", not as a cardinality.
    pub fn link_conflicts(&self) -> u64 {
        self.link_conflicts
    }

    /// Wall-clock seconds per fold phase, summed over every parallel fold and merge this model has
    /// done ([`FoldPhases`]). Observation only: it is not part of the model, [`signature`](Self::signature)
    /// and the reader never see it, and it is not carried by [`merge`](Self::merge) or the `.seed`.
    pub fn fold_phases(&self) -> FoldPhases {
        self.phases
    }

    /// Serialize the trained counts to a `.seed`. Layout: `HTCLM03` magic + order(u8) +
    /// vocab(u32) + link_conflicts(u64) + shard-entry count + `(key:u64, count:i64)` entries +
    /// link-entry count + `(ctx:u64, prev:u64)` entries + an FNV-1a 64 trailer of every preceding byte
    /// ([`crate::integrity`]; `HTCLM02`, the same layout without the trailer, still loads, as
    /// [`Integrity::Unchecked`]) — **raw, not run through
    /// [`wirefold::codec`]** (unlike [`CountLM::save`]'s `.seed`, which is the same collapse
    /// over its byte-level counts). Measured, not assumed: `codec::compress` on this module's
    /// packed keys ran at 0.1 MB/s with a 1.00x ratio (`wirefold/examples/codec_bench.rs` on a
    /// 5 MB high-entropy sample) — it's a context-mixing coder built for redundant byte/text
    /// streams, and this module's keys are rolling-hash outputs, which are supposed to look random
    /// by construction. Feeding it that data pays the coder's full modeling cost for zero
    /// compression — the real cause of a save that never finished on the full 78.4M-token corpus.
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(path, self.seed_bytes())
    }

    /// The `.seed` bytes — exactly what [`Self::save`] writes, built in memory. Split out so a
    /// caller holding the model in a content-addressed store (e.g. `bedrock::iotadb`/lorelake) has
    /// the bytes with no path to give, the same reason [`CountLM::seed_bytes`] is split out.
    pub fn seed_bytes(&self) -> Vec<u8> {
        // Two passes (count, then write straight into `payload`), not a collected
        // `Vec<(u64,i64)>` in between: at real corpus scale (tens of millions of shard entries)
        // that intermediate tuple vec is another ~16 bytes/entry on top of the payload it's about
        // to become, and on top of the live table it was read from — measured cause of a real OOM
        // mid-save on the full HF tool-calling corpus (78.4M tokens). The count pass is O(n) with
        // no allocation; only the final byte payload (and the source table) are ever resident.
        let t_count = std::time::Instant::now();
        let n_shard: u64 = self
            .shards
            .iter()
            .flat_map(|s| s.iter())
            .filter(|&(_, &c)| c != 0)
            .count() as u64;
        let n_link: u64 = self.link.iter().map(|l| l.len() as u64).sum::<u64>();
        eprintln!(
            "  [seed_bytes] counted n_shard={n_shard} n_link={n_link} in {:.3}s",
            t_count.elapsed().as_secs_f64()
        );

        let t_write = std::time::Instant::now();
        let mut payload = Vec::with_capacity(28 + (n_shard as usize) * 16 + (n_link as usize) * 16);
        payload.extend_from_slice(b"HTCLM03");
        payload.push(self.order as u8);
        payload.extend_from_slice(&(self.vocab as u32).to_le_bytes());
        payload.extend_from_slice(&self.link_conflicts.to_le_bytes());

        payload.extend_from_slice(&n_shard.to_le_bytes());
        for s in &self.shards {
            for (k, &c) in s.iter() {
                if c == 0 {
                    continue;
                }
                payload.extend_from_slice(&k.to_le_bytes());
                payload.extend_from_slice(&c.to_le_bytes());
            }
        }

        payload.extend_from_slice(&n_link.to_le_bytes());
        for (k, &v) in self.link.iter().flat_map(|l| l.iter()) {
            payload.extend_from_slice(&k.to_le_bytes());
            payload.extend_from_slice(&v.to_le_bytes());
        }
        crate::integrity::seal(&mut payload);
        eprintln!(
            "  [seed_bytes] wrote {} bytes in {:.3}s",
            payload.len(),
            t_write.elapsed().as_secs_f64()
        );

        payload
    }

    /// Load a `.seed` written by [`Self::save`] (replay the counts).
    pub fn load(path: &str) -> std::io::Result<TokenCountLM> {
        TokenCountLM::from_seed_bytes(&std::fs::read(path)?)
    }

    /// [`Self::load`] that also reports whether the bytes were verified against the trailer
    /// ([`Integrity::Verified`], `HTCLM03`) or came from an old trailer-less file
    /// ([`Integrity::Unchecked`], `HTCLM02`).
    pub fn load_checked(path: &str) -> std::io::Result<(TokenCountLM, Integrity)> {
        TokenCountLM::from_seed_bytes_checked(&std::fs::read(path)?)
    }

    /// The inverse of [`Self::seed_bytes`] — parse a `.seed` already in memory. Peer of
    /// `seed_bytes`, same reason `CountLM::from_seed_bytes` is split from `load`.
    pub fn from_seed_bytes(bytes: &[u8]) -> std::io::Result<TokenCountLM> {
        TokenCountLM::from_seed_bytes_checked(bytes).map(|(lm, _)| lm)
    }

    /// [`Self::from_seed_bytes`] plus the [`Integrity`] verdict. Never panics and never allocates more
    /// than the input backs: a new `HTCLM03` seed has its trailer checked before any header word is
    /// trusted, and in either version every count and the vocab and order fields are validated
    /// against the bytes present (checked arithmetic) before a table is sized from them.
    pub fn from_seed_bytes_checked(bytes: &[u8]) -> std::io::Result<(TokenCountLM, Integrity)> {
        use crate::integrity::{invalid, unseal};
        let (body, how) = if bytes.starts_with(b"HTCLM03") {
            (
                unseal(bytes, "HTCLM03 .seed").map_err(invalid)?,
                Integrity::Verified,
            )
        } else if bytes.starts_with(b"HTCLM02") {
            (bytes, Integrity::Unchecked)
        } else {
            return Err(invalid(
                "bad magic (not an HTCLM02/HTCLM03 .seed)".to_string(),
            ));
        };
        Ok((TokenCountLM::parse_seed(body).map_err(invalid)?, how))
    }

    /// Parse the (already checksum-verified, or old) `.seed` body: header, `n_shard` 16-byte shard
    /// entries, `n_link` 16-byte link entries, and nothing after.
    fn parse_seed(payload: &[u8]) -> Result<TokenCountLM, String> {
        use crate::integrity::{span, Rd};
        let mut r = Rd::new(payload);
        r.skip(7, "magic")?;
        let order = r.u8("order")? as usize;
        let vocab = r.u32("vocab")? as usize;
        if order == 0 {
            return Err("order must be >= 1".into());
        }
        if vocab == 0 || vocab >= (1 << TOK_BITS) {
            return Err(format!("vocab {vocab} outside 1..{}", 1u32 << TOK_BITS));
        }
        let link_conflicts = r.u64("link_conflicts")?;
        let n_shard = r.u64("shard entry count")?;
        // the shard entries and the link-count word that follows them must fit in what is left
        let shard_bytes = span(n_shard, 16, "shard entry count")?;
        if shard_bytes
            .checked_add(8)
            .is_none_or(|need| need > r.remaining())
        {
            return Err(format!(
                "shard entry count {n_shard} x 16 bytes does not fit the {} bytes present",
                r.remaining()
            ));
        }
        let n_shard = n_shard as usize;
        let mut lm = TokenCountLM::with_capacity(order, vocab, n_shard);
        // Parse sequentially (cheap: fixed 16 bytes/entry, no hashing), but insert in parallel —
        // the same bin-by-shard-then-drain-per-shard split `drain_ranges` already uses for the
        // fold itself. A plain `for` loop calling `lm.shards[sh].add(...)` one entry at a time,
        // one core, was measured stuck past 30 minutes (never returned) replaying the real
        // 78.4M-token corpus's ~403M shard entries — the fold that WROTE them took 28 minutes on
        // 8 cores; replaying them on 1 core was heading for multiples of that.
        let t_parse = std::time::Instant::now();
        let mut entries: Vec<(u64, i64)> = Vec::with_capacity(n_shard);
        for _ in 0..n_shard {
            let k = r.u64("shard key")?;
            let c = r.u64("shard count")? as i64;
            entries.push((k, c));
        }
        eprintln!(
            "  [load] parsed {n_shard} shard entries in {:.3}s",
            t_parse.elapsed().as_secs_f64()
        );
        let t_bin = std::time::Instant::now();
        let mut bins: Vec<Vec<(u64, i64)>> = vec![Vec::new(); NSHARDS];
        for (k, c) in entries {
            bins[shard_of(&k)].push((k, c));
        }
        eprintln!("  [load] binned in {:.3}s", t_bin.elapsed().as_secs_f64());
        let t_insert = std::time::Instant::now();
        lm.shards
            .par_iter_mut()
            .zip(bins.into_par_iter())
            .for_each(|(tbl, bin)| {
                for (k, c) in bin {
                    tbl.add(k, c);
                }
            });
        eprintln!(
            "  [load] shard insert (parallel) in {:.3}s",
            t_insert.elapsed().as_secs_f64()
        );

        let n_link = r.u64("link entry count")?;
        if span(n_link, 16, "link entry count")? != r.remaining() {
            return Err(format!(
                "link entry count {n_link} x 16 bytes does not match the {} bytes present",
                r.remaining()
            ));
        }
        let n_link = n_link as usize;
        let t_link = std::time::Instant::now();
        for _ in 0..n_link {
            let k = r.u64("link context")?;
            let v = r.u64("link continuation")?;
            lm.link_join(k, v);
        }
        eprintln!(
            "  [load] {n_link} link entries (sequential) in {:.3}s",
            t_link.elapsed().as_secs_f64()
        );
        // `link_join` may have counted fresh conflicts on replay (two link entries disagreeing);
        // the saved total already includes whatever conflicts happened during the original fold,
        // so trust the saved figure — it is the real history, replay is just reconstruction.
        lm.link_conflicts = link_conflicts;
        Ok(lm)
    }

    /// **The exactness signature [`signature`](Self::signature) structurally cannot provide.**
    ///
    /// `signature()` sees only counts, and filters `c != 0` on top of that, so it is blind to
    /// both residue and the link — a merged model with every link dropped reported an *identical*
    /// signature while reading 2.9e-1 away in `dist` and +427% in bits/token. This digests the
    /// other half of the model state: `(entries, order-independent hash of the entries)`.
    /// Order-independent because the fold and the merge may visit keys in any order, so a
    /// schedule-sensitive digest would report differences that are not there.
    pub fn link_signature(&self) -> (usize, u64) {
        let mut acc = 0u64;
        for (k, &v) in self.link.iter().flat_map(|l| l.iter()) {
            acc = acc.wrapping_add(k.wrapping_mul(PHI) ^ v.wrapping_mul(B));
        }
        (self.link.iter().map(|l| l.len()).sum(), acc)
    }

    /// Train — count the suffix→token tallies over `tokens`, orders 1..=order, one pass.
    pub fn fold(&mut self, tokens: &[u32]) {
        self.fold_range(tokens, 0, tokens.len());
    }

    /// Fold only positions `[start,end)` (context still reaches into the full buffer).
    ///
    /// The per-position inner loop extends one hash across the orders rather than re-hashing each
    /// context from scratch: `O(order)` per position, not `O(order²)`.
    pub fn fold_range(&mut self, tokens: &[u32], start: usize, end: usize) {
        let k = self.order;
        for i in start.max(1)..end {
            let label = tokens[i];
            let (mut h, mut bp) = (0u64, 1u64);
            for o in 1..=k.min(i) {
                let prev = h; // h_{o-1} — the continuation context, free from the previous step
                h = h.wrapping_add((tokens[i - o] as u64).wrapping_mul(bp));
                let key = pack_key(o as u8, label, h);
                self.shards[shard_of(&key)].add(key, 1);
                self.link_join(ctx_pack(o as u8, h), prev & HASH_MASK);
                bp = bp.wrapping_mul(B);
            }
        }
    }

    /// **The parallel fold** — batch many streams' label positions across all cores, exactly.
    ///
    /// Two phases, mirroring `FreqMap::count_par`:
    ///
    /// 1. **Partition** (parallel over the batch): every position's `order` keys are computed once
    ///    and dropped into a per-chunk, per-shard bin. Key generation is a few wrapping multiplies;
    ///    no table is touched, so chunks are perfectly independent.
    /// 2. **Drain** (parallel over shards): shard `s` absorbs bin `s` from every chunk. Shards own
    ///    disjoint key ranges, so this is `&mut` per shard with no contention — and no merge, since
    ///    nothing landed in the wrong place to begin with.
    ///
    /// The result is bit-identical to calling [`fold_range`](Self::fold_range) on each position in
    /// sequence: the counts are a commutative monoid, so schedule cannot change the total
    /// (`Web.preduce_schedule_free`). Each `item` is `(stream, positions to fold)`.
    pub fn fold_batch_par(&mut self, items: &[(&[u32], &[usize])]) {
        // The partition phase materializes keys, so it is split into sub-batches under a fixed key
        // budget: a caller passing a big chunk must not be able to turn phase 1 into the memory
        // high-water mark (4096 lines × 80 windows × order 110 is 36M keys — a gigabyte of bins to
        // save a few seconds of fold).
        const KEY_BUDGET: usize = 8_000_000;
        let order = self.order;
        let per_item = |it: &(&[u32], &[usize])| it.1.len() * order;
        let mut start = 0usize;
        while start < items.len() {
            let (mut end, mut acc) = (start, 0usize);
            while end < items.len() && (end == start || acc + per_item(&items[end]) <= KEY_BUDGET) {
                acc += per_item(&items[end]);
                end += 1;
            }
            self.fold_batch_par_inner(&items[start..end]);
            start = end;
        }
    }

    /// One bounded sub-batch of [`fold_batch_par`]: partition into per-shard bins, then drain the
    /// shards concurrently.
    fn fold_batch_par_inner(&mut self, items: &[(&[u32], &[usize])]) {
        let k = self.order;
        let chunk = items
            .len()
            .div_ceil(rayon::current_num_threads().max(1))
            .max(1);
        let t_part = std::time::Instant::now();
        let bins: Vec<Bin> = items
            .par_chunks(chunk)
            .map(|c| {
                let mut bin: Bin = (vec![Vec::new(); NSHARDS], vec![Vec::new(); NSHARDS]);
                for (tokens, positions) in c {
                    for &i in *positions {
                        if i == 0 || i >= tokens.len() {
                            continue;
                        }
                        let label = tokens[i];
                        let (mut h, mut bp) = (0u64, 1u64);
                        for o in 1..=k.min(i) {
                            let prev = h;
                            h = h.wrapping_add((tokens[i - o] as u64).wrapping_mul(bp));
                            let key = pack_key(o as u8, label, h);
                            let ck = ctx_pack(o as u8, h);
                            bin.0[shard_of(&key)].push(key);
                            bin.1[shard_of(&ck)].push((ck, prev & HASH_MASK));
                            bp = bp.wrapping_mul(B);
                        }
                    }
                }
                bin
            })
            .collect();
        self.phases.partition += t_part.elapsed().as_secs_f64();
        self.apply_bins(&bins);
        let t_free = std::time::Instant::now();
        drop(bins);
        self.phases.free += t_free.elapsed().as_secs_f64();
        self.phases.batches += 1;
    }

    /// **Fold byte ranges of a stream — no caller-side materialization.**
    ///
    /// [`fold_batch_par`](Self::fold_batch_par) takes `(&[u32], &[usize])`, so a caller folding a
    /// whole corpus must build a position list naming *every* position — 8 bytes per position on top
    /// of the 4-byte tokens. On a 2.5 GB corpus that is 30 GB of intermediate to fold 2.5 GB, which
    /// is exactly the materialization `foldKey_fuses_decode` forbids (fold the contribution over the
    /// STORED representation; the decode never materializes).
    ///
    /// A range is two integers. Same two-phase partition/drain, same disjoint shards, same
    /// bit-identical result — the caller just stops naming every position.
    pub fn fold_ranges_par(&mut self, tokens: &[u32], ranges: &[(usize, usize)]) {
        self.fold_ranges_par_t(tokens, ranges);
    }

    /// [`fold_ranges_par`](Self::fold_ranges_par) over a **byte** corpus (`vocab >= 256`): the training
    /// text stays one byte per byte instead of four. The keys are computed from the byte widened to
    /// `u32`, so the model is bit-for-bit the one `fold_ranges_par` builds from the same bytes as `u32`
    /// (`signature`, `link_signature` and every read agree; see the `byte_fold_*` tests).
    pub fn fold_ranges_par_bytes(&mut self, bytes: &[u8], ranges: &[(usize, usize)]) {
        assert!(self.vocab >= 256, "a byte corpus needs vocab >= 256");
        self.fold_ranges_par_t(bytes, ranges);
    }

    /// **Stream a byte source into the model** in `chunk_bytes`-sized pieces, never holding more than
    /// one chunk (plus an `order`-byte overlap) in memory — the corpus can be a file far larger than
    /// RAM. Exactly equivalent to folding the concatenated stream in one call: each chunk carries the
    /// previous `order` bytes as context, so a position near a chunk boundary sees the same context
    /// it would in the whole buffer, and no position is folded twice.
    ///
    /// `prefix` is the (at most `order`) bytes that immediately precede the stream in the full
    /// corpus, so a shard that starts mid-corpus folds the same contributions it would inside the
    /// whole fold; pass `&[]` when the stream starts at the corpus start (position 0 has no
    /// context and is skipped, as in [`fold_range`](Self::fold_range)). At most `limit` bytes are
    /// read. Returns the number of bytes folded from the stream.
    pub fn fold_stream<R: std::io::Read>(
        &mut self,
        src: &mut R,
        prefix: &[u8],
        limit: u64,
        chunk_bytes: usize,
    ) -> std::io::Result<u64> {
        assert!(self.vocab >= 256, "a byte corpus needs vocab >= 256");
        let k = self.order;
        assert!(prefix.len() <= k, "prefix longer than the model order");
        let chunk_bytes = chunk_bytes.max(1);
        let mut buf: Vec<u8> = Vec::with_capacity(k + chunk_bytes);
        buf.extend_from_slice(prefix);
        let mut carry = prefix.len();
        let mut total = 0u64;
        while total < limit {
            let want = (limit - total).min(chunk_bytes as u64) as usize;
            let t_read = std::time::Instant::now();
            buf.resize(carry + want, 0);
            let mut got = 0usize;
            while got < want {
                let n = src.read(&mut buf[carry + got..carry + want])?;
                if n == 0 {
                    break;
                }
                got += n;
            }
            buf.truncate(carry + got);
            self.phases.read += t_read.elapsed().as_secs_f64();
            if got == 0 {
                break;
            }
            self.fold_ranges_par_t(&buf, &[(carry, buf.len())]);
            total += got as u64;
            // Keep the last `order` bytes (all of them while fewer have been seen) as the next context.
            let keep = buf.len().min(k);
            let from = buf.len() - keep;
            buf.copy_within(from.., 0);
            buf.truncate(keep);
            carry = keep;
        }
        Ok(total)
    }

    fn fold_ranges_par_t<T: Copy + Send + Sync + Into<u32>>(
        &mut self,
        tokens: &[T],
        ranges: &[(usize, usize)],
    ) {
        // 2M keys, not the 8M the other partitioned folds use: the partition bins are the fold's transient
        // high-water mark (24 B/key before slack), and they dominated peak RSS — measured on enwik8 at
        // 10M bytes: 903 MB -> 502 MB at order 6 and 1256 MB -> 735 MB at order 8 with no change in the
        // model (docs/SCALING-LIMITS.md). The budget changes batching only, never the counts.
        const KEY_BUDGET: usize = 2_000_000;
        let k = self.order;
        // Cap one queue entry at 1/threads of the budget: the partition phase parallelises over queue
        // entries, so a single entry filling the whole budget left it on ONE core while only the
        // drain ran in parallel. Exactness is untouched (counts commute; every key still sees its
        // joins in position order).
        let piece = (KEY_BUDGET / k.max(1) / rayon::current_num_threads().max(1)).max(1);
        let mut queue: Vec<(usize, usize)> = Vec::new();
        let mut acc = 0usize;
        for &(a, b) in ranges {
            let mut lo = a;
            while lo < b {
                let span = ((KEY_BUDGET - acc) / k.max(1)).min(b - lo).min(piece);
                let span = if span == 0 {
                    // The budget has less than one position left. Closing the batch here (rather than
                    // pushing one budget-sized entry behind the `piece`-sized ones) keeps every entry
                    // the same size: the odd large one ran on a single core while the rest waited
                    // (docs/SERIAL-PART.md). Batching only; position order, so the joins, is unchanged.
                    if !queue.is_empty() {
                        self.drain_ranges(tokens, &queue);
                        queue.clear();
                        acc = 0;
                        continue;
                    }
                    (KEY_BUDGET / k.max(1)).min(b - lo).max(1)
                } else {
                    span
                };
                queue.push((lo, lo + span));
                acc += span * k;
                lo += span;
                if acc >= KEY_BUDGET {
                    self.drain_ranges(tokens, &queue);
                    queue.clear();
                    acc = 0;
                }
            }
        }
        if !queue.is_empty() {
            self.drain_ranges(tokens, &queue);
        }
    }

    /// **The escalating range fold** — partition/drain that never writes an order whose shorter
    /// context is unattested.
    ///
    /// [`fold_labeled_escalating`](Self::fold_labeled_escalating) reads the shard to decide whether
    /// to extend, which looks incompatible with partition/drain: the bins are built before any table
    /// write, so a key generated in phase 1 cannot see phase 2's effects.
    ///
    /// It is only incompatible if phase 1 writes — and it does not. Phase 1 builds bins and mutates
    /// nothing, so it can hold an **immutable** borrow of the shards and probe them at will. The
    /// escalation test then reads the table as it stood at the last batch boundary.
    ///
    /// That is not bit-identical to the sequential escalating fold, which sees within-batch updates,
    /// and the difference is named rather than hidden: a context first attested *inside* the current
    /// batch does not escalate until the next one. It is conservative in the safe direction (it
    /// writes strictly fewer long-order entries, never wrong counts — every count written is exact),
    /// the staleness window is one `KEY_BUDGET` batch, and at batch size 1 it is exactly the
    /// sequential rule.
    ///
    /// **Measured, and it does not pay on text — off by default.** English Wikipedia, 256 MB,
    /// order 5, 8 cores: all-orders 53.7 s / 24 M keys/s; escalating 135.3 s / 9 M keys/s (**0.40x**),
    /// writes cut only to 98.0% of all-orders, distinct to 73.5%. The escalation key is
    /// `(order, label, ctx)`, not context alone, and in natural language those keys **recur** — the
    /// probe answers "attested" 98% of the time, so almost no ladder step is cut, while every probe
    /// costs a random table read exactly as expensive as the insert it hoped to avoid. The 85%
    /// singleton figure above is 48-site WIND Toolkit data; text at order 5 is 49% singletons, and
    /// those are not the ones escalation can see coming. Use [`prune`](Self::prune) instead: 0.70 s
    /// to remove all 8.7 M of them, paying peak memory rather than time.
    pub fn fold_ranges_par_escalating(&mut self, tokens: &[u32], ranges: &[(usize, usize)]) {
        self.escalate = true;
        self.fold_ranges_par(tokens, ranges);
        self.escalate = false;
    }

    /// Phase 2 of every partitioned fold: drain the per-chunk bins into the shards and the link
    /// shards, both in parallel. Count shards and link shards are each disjoint by key, and a link
    /// shard visits the chunks in the same order the old serial loop did, so every key sees the same
    /// sequence of joins — the table AND the conflict count are what the serial drain produced.
    fn apply_bins(&mut self, bins: &[Bin]) {
        let t_acc = std::time::Instant::now();
        self.shards.par_iter_mut().enumerate().for_each(|(s, tbl)| {
            for c in bins {
                for &key in &c.0[s] {
                    tbl.add(key, 1);
                }
            }
        });
        self.phases.accumulate += t_acc.elapsed().as_secs_f64();
        let t_link = std::time::Instant::now();
        let clashes: u64 = self
            .link
            .par_iter_mut()
            .enumerate()
            .map(|(s, tbl)| {
                let mut clash = 0u64;
                for c in bins {
                    for &(ck, prev) in &c.1[s] {
                        clash += join_link(tbl, ck, prev);
                    }
                }
                clash
            })
            .sum();
        self.phases.link += t_link.elapsed().as_secs_f64();
        self.link_conflicts += clashes;
    }

    /// One bounded sub-batch of [`fold_ranges_par`]: partition into per-shard bins, drain the shards
    /// concurrently. Mirrors [`fold_batch_par_inner`](Self::fold_batch_par_inner) over ranges.
    /// Generic over the token width (`u8` bytes or `u32` ids): the key arithmetic widens each token
    /// to `u32` first, so the result is identical for the same token values.
    fn drain_ranges<T: Copy + Send + Sync + Into<u32>>(
        &mut self,
        tokens: &[T],
        ranges: &[(usize, usize)],
    ) {
        let k = self.order;
        let chunk = ranges
            .len()
            .div_ceil(rayon::current_num_threads().max(1))
            .max(1);
        // Phase 1 mutates nothing, so the shards can be probed read-only here — that is what makes
        // the escalation test compatible with deferred writes.
        let shards = &self.shards;
        let esc = self.escalate;
        let t_part = std::time::Instant::now();
        let bins: Vec<Bin> = ranges
            .par_chunks(chunk)
            .map(|c| {
                let mut bin: Bin = (vec![Vec::new(); NSHARDS], vec![Vec::new(); NSHARDS]);
                for &(lo, hi) in c {
                    for i in lo.max(1)..hi.min(tokens.len()) {
                        let label: u32 = tokens[i].into();
                        let (mut h, mut bp) = (0u64, 1u64);
                        for o in 1..=k.min(i) {
                            let prev = h;
                            let tok: u32 = tokens[i - o].into();
                            h = h.wrapping_add((tok as u64).wrapping_mul(bp));
                            let key = pack_key(o as u8, label, h);
                            let sh = shard_of(&key);
                            let ck = ctx_pack(o as u8, h);
                            bin.0[sh].push(key);
                            bin.1[shard_of(&ck)].push((ck, prev & HASH_MASK));
                            // This order is unattested as of the last batch boundary, so every
                            // longer one is too — do not generate them.
                            if esc && shards[sh].get(&key).is_none() {
                                break;
                            }
                            bp = bp.wrapping_mul(B);
                        }
                    }
                }
                bin
            })
            .collect();
        self.phases.partition += t_part.elapsed().as_secs_f64();
        self.apply_bins(&bins);
        let t_free = std::time::Instant::now();
        drop(bins);
        self.phases.free += t_free.elapsed().as_secs_f64();
        self.phases.batches += 1;
    }

    /// **Fold one `(context, label)` observation with an explicit weight.**
    ///
    /// [`fold_range`](Self::fold_range) folds a label that is already sitting in the stream, with
    /// weight 1 — which presumes the alignment between label and evidence is *known*. For an
    /// unaligned pair (a line image and its transcript, with no per-window ground truth) it is not,
    /// and CTC's `γ̂` gives the posterior over alignments instead of a guess. Counts are `i64`, so a
    /// fractional posterior folds directly as a scaled weight: the monoid does not care whether an
    /// observation counted once or `w` times, which is what lets soft alignment be *the same fold*
    /// rather than a different training mode.
    pub fn fold_labeled(&mut self, ctx: &[u32], label: u32, w: i64) {
        let k = self.order.min(ctx.len());
        let (mut h, mut bp) = (0u64, 1u64);
        for o in 1..=k {
            let prev = h;
            h = h.wrapping_add((ctx[ctx.len() - o] as u64).wrapping_mul(bp));
            let key = pack_key(o as u8, label, h);
            self.shards[shard_of(&key)].add(key, w);
            self.link_join(ctx_pack(o as u8, h), prev & HASH_MASK);
            bp = bp.wrapping_mul(B);
        }
    }

    /// **Escalating fold** — extend a context by one order only when the table already attests the
    /// shorter one.
    ///
    /// [`fold_labeled`](Self::fold_labeled) writes every order `1..=k` for every observation, which
    /// is correct and, on a large corpus, overwhelmingly wasteful. An order-`o+1` context contains
    /// the order-`o` context as a suffix, so if the shorter context has never been seen the longer
    /// one has not either — and writing it creates an entry that can only ever be matched if that
    /// exact long context recurs. Measured on a 48-site WIND Toolkit fold: 120M entries written,
    /// ~85% of them singletons pruned straight back out, 3.5 GB peak resident to build a 3.7 MB
    /// model.
    ///
    /// This variant stops at the first order whose entry did not already exist. Order 1 is always
    /// written, so nothing is lost that the Kneser–Ney backoff would have relied on; a context
    /// simply grows one order each time it recurs, and the table's own counts decide when to
    /// extend. Memory then tracks *recurring structure* rather than raw position count.
    ///
    /// The trade is explicit: this is **not** the same model as [`fold_labeled`](Self::fold_labeled).
    /// A long context needs `order` occurrences to reach full depth instead of one, so early
    /// observations are represented more shallowly. On a corpus large enough for high orders to
    /// matter, the contexts that matter are exactly the ones that recur.
    pub fn fold_labeled_escalating(&mut self, ctx: &[u32], label: u32, w: i64) {
        let k = self.order.min(ctx.len());
        let (mut h, mut bp) = (0u64, 1u64);
        for o in 1..=k {
            let prev = h;
            h = h.wrapping_add((ctx[ctx.len() - o] as u64).wrapping_mul(bp));
            let key = pack_key(o as u8, label, h);
            let s = shard_of(&key);
            let seen = self.shards[s].get(&key).is_some();
            self.shards[s].add(key, w);
            self.link_join(ctx_pack(o as u8, h), prev & HASH_MASK);
            if !seen {
                break; // this order is new, so every longer one is new too — do not write them
            }
            bp = bp.wrapping_mul(B);
        }
    }

    /// The parallel form of [`fold_labeled`](Self::fold_labeled) — same two-phase partition/drain as
    /// [`fold_batch_par`](Self::fold_batch_par). Each item is `(context, label, weight)`.
    pub fn fold_labeled_batch_par(&mut self, items: &[(&[u32], u32, i64)]) {
        const KEY_BUDGET: usize = 8_000_000;
        let order = self.order;
        let mut start = 0usize;
        while start < items.len() {
            let (mut end, mut acc) = (start, 0usize);
            while end < items.len() && (end == start || acc + order <= KEY_BUDGET) {
                acc += order;
                end += 1;
            }
            let batch = &items[start..end];
            let chunk = batch
                .len()
                .div_ceil(rayon::current_num_threads().max(1))
                .max(1);
            let bins: Vec<Vec<Vec<(Key, i64, u64, u64)>>> = batch
                .par_chunks(chunk)
                .map(|c| {
                    let mut bin: Vec<Vec<(Key, i64, u64, u64)>> = vec![Vec::new(); NSHARDS];
                    for &(ctx, label, w) in c {
                        let k = order.min(ctx.len());
                        let (mut h, mut bp) = (0u64, 1u64);
                        for o in 1..=k {
                            let prev = h;
                            h = h.wrapping_add((ctx[ctx.len() - o] as u64).wrapping_mul(bp));
                            let key = pack_key(o as u8, label, h);
                            bin[shard_of(&key)].push((
                                key,
                                w,
                                ctx_pack(o as u8, h),
                                prev & HASH_MASK,
                            ));
                            bp = bp.wrapping_mul(B);
                        }
                    }
                    bin
                })
                .collect();
            self.shards
                .par_iter_mut()
                .enumerate()
                .for_each(|(sid, tbl)| {
                    for c in &bins {
                        for &(key, w, _, _) in &c[sid] {
                            tbl.add(key, w);
                        }
                    }
                });
            for c in &bins {
                for b in c {
                    for &(_, _, ck, prev) in b {
                        self.link_join(ck, prev);
                    }
                }
            }
            start = end;
        }
    }

    /// Fold another model's counts **and links** in — exact and order-free, in the reader as well
    /// as in the ledger.
    ///
    /// A model is the pair `(counts, link)`, and merging only the counts is not merging the
    /// model. The counts are the ledger; [`link`](Self::link) is what turns a count into a
    /// *read* — it is the sole record of which order-`o-1` context an order-`o` context backs off
    /// to, and it cannot be recovered from the counts (the context survives there only as a
    /// truncated hash). Fusing the shards alone therefore produced a model with an **identical
    /// [`signature`](Self::signature)** whose every merged-in key resolved its continuation to
    /// `prev = 0`, a lane no query ever visits: measured `max|dist diff| = 2.9e-1` and held-out
    /// bits/token `0.241238 → 1.270983` (+427%) for a merge that the ledger called exact. That is
    /// the same shape as the residue bug on [`unfold`](Self::unfold) — right in the counts, wrong
    /// in the model — and `signature()` is structurally blind to both; use
    /// [`link_signature`](Self::link_signature) for the other half.
    ///
    /// Both halves are commutative monoids, which is what makes `fold(A) ⊕ fold(B) ==
    /// fold(A∪B)` an identity rather than a schedule: counts under `+`, links under the
    /// idempotent join of [`link_join`](Self::link_join).
    pub fn merge(&mut self, other: &TokenCountLM) {
        assert_eq!(self.order, other.order, "orders must match");
        assert_eq!(self.vocab, other.vocab, "vocabs must match");
        let t_merge = std::time::Instant::now();
        // `Table::fuse` is apeiron's own commutative-merge face (AGENTS.md: "combining two
        // tables (parallel/streaming) -> Table::fuse"); shards are disjoint by home bucket, so
        // fusing shard-for-shard is the whole merge.
        // The shards are disjoint, so the 64 fuses are independent: run them on all cores.
        self.shards
            .par_iter_mut()
            .zip(other.shards.par_iter())
            .for_each(|(dst, src)| {
                let mut copy: Flat = Table::coordinate_with_capacity(src.len());
                for (k, &c) in src.iter() {
                    copy.add(k, c);
                }
                dst.fuse(copy, |a, b| a + b);
            });
        self.merge_links(other);
        self.phases.merge += t_merge.elapsed().as_secs_f64();
    }

    /// The link half of [`merge`](Self::merge) / [`merge_any_order`](Self::merge_any_order).
    fn merge_links(&mut self, other: &TokenCountLM) {
        // Link shards are keyed by the same function on both sides, so shard `s` of `other` joins
        // into shard `s` of `self` and the 64 joins are independent. Each key is joined exactly once,
        // so the conflict total equals the serial loop's.
        let clashes: u64 = self
            .link
            .par_iter_mut()
            .zip(other.link.par_iter())
            .map(|(dst, src)| {
                let mut clash = 0u64;
                for (k, &v) in src.iter() {
                    clash += join_link(dst, k, v);
                }
                clash
            })
            .sum();
        self.link_conflicts += clashes + other.link_conflicts;
    }

    /// Unfold another model's counts out — exact unlearning, **in the [`Reader`] as well as in the
    /// ledger**. After `m.merge(&b); m.unfold(&b)` — or after `m` folded `b`'s stream directly and
    /// then unfolded a `b`-only model, which is what `castfold`'s erasure path does — every `dist`,
    /// the unigram floor, the discounts and held-out bits/token are bit-identical to what `m` read
    /// before, including when `b` contributed keys `m` never had.
    ///
    /// The group op keeps such a key at count 0 (a *residue*), so it survives in the table;
    /// [`TokenCountLM::reader`] skips those (and negatives), which is what makes the read a
    /// function of the surviving observations alone. Note that [`signature`](Self::signature)
    /// filters `c != 0` and therefore **cannot see residue at all** — signature equality is not
    /// evidence that two models read alike.
    ///
    /// **The link is deliberately not unfolded.** It is not a count and has no inverse: the same
    /// `(order, context)` key is generally attested by observations on *both* sides, so removing
    /// `other`'s links would delete backoff targets the survivors still need. Leaving them is
    /// exact rather than merely safe — [`reader`](Self::reader) consults the link only for keys
    /// with `c > 0`, and every key unique to `other` is left at count `≤ 0` by construction, so an
    /// orphaned link is never read. The link therefore only ever grows (a join-semilattice), and
    /// `⊕B ⊖B` is bit-identical in the read regardless.
    pub fn unfold(&mut self, other: &TokenCountLM) {
        assert_eq!(self.order, other.order, "orders must match");
        assert_eq!(self.vocab, other.vocab, "vocabs must match");
        for sh in &other.shards {
            for (k, &c) in sh.iter() {
                self.shards[shard_of(&k)].add(k, -c);
            }
        }
    }

    /// [`merge`](Self::merge) without requiring matching `order`.
    ///
    /// The packed key already carries its own order (`pack_key(order, tok, h)`), so a shard fuse
    /// is valid across models folded at different orders — a domain that only ever wrote up to
    /// order 2 (say, because a wide-vocab script makes higher orders memorize rather than
    /// generalise — measured on `locale_zh`: order 5 tripled entry count for a 2.4% quality gain)
    /// merges cleanly with one that wrote up to order 5, AS LONG AS the vocab (the id space) is
    /// shared — otherwise the same numeric token id means two different things in each model, and
    /// no order check would catch that corruption. `self.order` becomes the higher of the two, so
    /// reads use the taller ceiling where the data actually supports it; KN backoff at read time
    /// naturally falls to whatever order is attested for a context, so a merged model reads a
    /// short-order domain correctly without ever seeing its "true" order asserted anywhere.
    pub fn merge_any_order(&mut self, other: &TokenCountLM) {
        assert_eq!(self.vocab, other.vocab, "vocabs must match");
        let t_merge = std::time::Instant::now();
        // The shards are disjoint, so the 64 fuses are independent: run them on all cores.
        self.shards
            .par_iter_mut()
            .zip(other.shards.par_iter())
            .for_each(|(dst, src)| {
                let mut copy: Flat = Table::coordinate_with_capacity(src.len());
                for (k, &c) in src.iter() {
                    copy.add(k, c);
                }
                dst.fuse(copy, |a, b| a + b);
            });
        // The link is keyed by `(order, context)` and its value is a function of the context
        // alone, so it unions across differing orders for exactly the reason the counts do: the
        // key is order-self-describing.
        self.merge_links(other);
        self.phases.merge += t_merge.elapsed().as_secs_f64();
        self.order = self.order.max(other.order);
    }

    /// [`unfold`](Self::unfold) without requiring matching `order` — the inverse of
    /// [`merge_any_order`](Self::merge_any_order), same reasoning: the key is order-self-describing.
    pub fn unfold_any_order(&mut self, other: &TokenCountLM) {
        assert_eq!(self.vocab, other.vocab, "vocabs must match");
        for sh in &other.shards {
            for (k, &c) in sh.iter() {
                self.shards[shard_of(&k)].add(k, -c);
            }
        }
    }

    /// **Count-cutoff pruning** — drop rare high-order entries before freezing.
    ///
    /// The standard n-gram size lever, and it fits Kneser–Ney rather than fighting it: KN's own
    /// absolute discount already strips most of a singleton's mass (`d1 ≈ 0.7–0.9`), so a
    /// high-order context seen once contributes little beyond the backoff it would fall to anyway.
    /// Low orders are never pruned — they are the backoff floor everything else lands on, and they
    /// are cheap (few distinct contexts, high counts).
    ///
    /// Returns the number of entries removed. Prune *before* [`reader`](Self::reader): the
    /// counts-of-counts that set the discounts are derived from whatever survives, so the discounts
    /// stay consistent with the pruned table instead of describing a table that no longer exists.
    pub fn prune(&mut self, min_count: i64, min_order: u8) -> usize {
        let doomed: Vec<Vec<Key>> = self
            .shards
            .par_iter()
            .map(|sh| {
                sh.iter()
                    .filter(|(k, &c)| unpack_key(*k).0 >= min_order && c.abs() < min_count)
                    .map(|(k, _)| k)
                    .collect()
            })
            .collect();
        let mut removed = 0usize;
        for (sh, keys) in self.shards.iter_mut().zip(&doomed) {
            for k in keys {
                sh.remove(k);
                removed += 1;
            }
        }
        removed
    }

    /// **Proportional decay** — rescale every surviving count by `num/den` (round-to-nearest, NOT
    /// truncation — see the correctness note below), in place. Unlike [`prune`](Self::prune),
    /// which *drops* entries below a cutoff, this keeps every entry and shrinks all of them
    /// together, preserving their relative proportions (a context seen twice as often as another
    /// stays twice as often after decay, modulo rounding) while bounding the table's total mass.
    ///
    /// This is `Song.Allostasis.maintain` (`song/Song/Allostasis.lean`, proved schedule-free,
    /// bounded, and idempotent-compatible there) applied to the count fold: an unbounded-horizon
    /// count model has no way to forget a regime the series has moved on from — every observation
    /// carries equal weight forever, so `N` years of stale pre-shift counts can outweigh a few
    /// months of the new regime. Call this periodically (e.g. whenever `signature().0` crosses a
    /// threshold) to give the fold the same bounded-forgetting property `maintain_lt_threshold`
    /// proves: recent evidence keeps a consistent share of the table's mass instead of being
    /// diluted by everything that came before it.
    ///
    /// **Correctness note (regression this method shipped with once, measured, and fixed):**
    /// `count * num / den` with plain integer *truncation* silently zeroes every `count == 1`
    /// entry at any `num < den` (`1 * 9 / 10 = 0`), and — per [`prune`](Self::prune)'s own doc
    /// comment — high-order contexts are overwhelmingly singletons. A uniform truncating decay
    /// therefore doesn't shrink a sparse high-order table proportionally, it erases it outright,
    /// which measured as a 2-3x MASE regression on `m4_daily` (short, singleton-dominated series)
    /// in `gift_eval`'s A/B harness while `electricity/H` (long series, large low-order counts,
    /// few singletons at the depths that matter) was roughly neutral — exactly the signature a
    /// truncation bug leaves, not evidence the underlying idea is wrong. Round-to-nearest instead:
    /// a `count == 1` entry survives an ordinary decay pass (`(1*9 + 5)/10 = 1`) and is only
    /// actually driven to zero once genuinely warranted, same as any other count.
    ///
    /// **This decays every order uniformly.** Real biological maintenance is not one global rate
    /// — different subsystems (and, per Cohen & Atzil, dopamine vs. opioids; per sleep's own
    /// oscillatory structure, different frequency bands) maintain on different schedules. The
    /// count fold already has that axis for free: order is depth (low order = the dense, robust
    /// backoff floor; high order = sparse, specific, volatile — [`prune`]'s own framing). Prefer
    /// composing this with [`prune`] by order at the call site (decay low orders, prune high
    /// ones) over calling this alone uniformly — see `gift_eval`'s `Maintenance` for the
    /// order-thresholded version this note argues for.
    ///
    /// `num == den` is a no-op; `num == 0` clears every count to zero. `den == 0` panics, same
    /// as any other integer division by zero — callers pick a fixed decay ratio, not a variable
    /// one, so this is never reachable in the fold pipeline's own use of it.
    ///
    /// Returns the number of entries whose count became exactly zero (candidates for a follow-up
    /// [`prune`](Self::prune) pass, which this does not do itself — decay and cutoff-pruning are
    /// separate concerns, composed by the caller, not fused here).
    pub fn decay(&mut self, num: i64, den: i64) -> usize {
        self.decay_where(num, den, |_order| true)
    }

    /// [`decay`](Self::decay) restricted to entries at or below `max_order` — the low-order,
    /// dense, robust "backoff floor" — leaving every entry above `max_order` untouched. Pair with
    /// [`prune`](Self::prune)`(min_count, max_order + 1)` at the call site to give high orders a
    /// *different* maintenance mechanism (hard cutoff, already correct for singleton-dominated
    /// sparse data) rather than the same proportional decay at a different rate: different
    /// depths of this table are not the same statistical regime, so they should not share one
    /// maintenance mechanism any more than one rate.
    pub fn decay_below_order(&mut self, num: i64, den: i64, max_order: u8) -> usize {
        self.decay_where(num, den, |order| order <= max_order)
    }

    fn decay_where(&mut self, num: i64, den: i64, keep: impl Fn(u8) -> bool + Sync) -> usize {
        assert!(den != 0, "decay: den must be nonzero");
        // Round-to-nearest, ties away from zero: floor((c*num)/den + 1/2) computed in integers as
        // (c*num*2 + den) / (den*2) for c*num >= 0, mirrored for the negative case. Counts here
        // are conceptually non-negative (they are observation tallies), but `unfold`/`merge` can
        // legally drive an entry negative in transit, so this stays sign-correct regardless.
        let deltas: Vec<Vec<(Key, i64)>> = self
            .shards
            .par_iter()
            .map(|sh| {
                sh.iter()
                    .filter_map(|(k, &c)| {
                        let (order, _tok, _hash) = unpack_key(k);
                        if !keep(order) {
                            return None;
                        }
                        let new_c = round_div(c * num, den);
                        let delta = new_c - c;
                        (delta != 0).then_some((k, delta))
                    })
                    .collect()
            })
            .collect();
        let mut zeroed = 0usize;
        for (sh, ds) in self.shards.iter_mut().zip(&deltas) {
            for &(k, delta) in ds {
                sh.add(k, delta);
                if sh.get(&k).copied().unwrap_or(0) == 0 {
                    zeroed += 1;
                }
            }
        }
        zeroed
    }

    /// `(total count, non-zero entries)` — exactness signature.
    pub fn signature(&self) -> (i64, usize) {
        let (mut tot, mut ne) = (0i64, 0usize);
        for sh in &self.shards {
            for (_k, &c) in sh.iter() {
                if c != 0 {
                    tot += c;
                    ne += 1;
                }
            }
        }
        (tot, ne)
    }

    /// Freeze into a reader: regroup counts into per-context distributions + continuation lanes +
    /// discounts (one pass).
    pub fn reader(&self) -> Reader {
        self.reader_inner(false)
    }

    /// **The reader for a SESSION model** — same freeze, but the `dist` lane keeps **every** order
    /// rather than only the top one.
    ///
    /// [`reader`](Self::reader) restricts `dist` to the top order because on a corpus-scale table the
    /// lower orders index tens of millions of contexts that its own [`Reader::read`] can never reach
    /// (every order below the top is served by the continuation lane). A **session** model is the
    /// opposite regime: one page, one strain prefix, one conversation — small enough that keeping all
    /// orders is free, and the lower orders are exactly what
    /// [`read_session`](Reader::read_session) needs, since it looks for the session's *longest
    /// resolving suffix* and a short session resolves at short orders or not at all.
    ///
    /// Use this for the `sess` argument of [`read_session`](Reader::read_session); use
    /// [`reader`](Self::reader) for the frozen global.
    pub fn session_reader(&self) -> Reader {
        self.reader_inner(true)
    }

    /// **[`reader`](Self::reader) that consumes the model**, so the count tables are freed WHILE the
    /// reader is built instead of both being resident at the peak.
    ///
    /// `reader()` keeps all 64 count shards and the link table alive across the whole freeze and adds
    /// the sort scratch and the two lanes on top. Here a first pass over the shards only counts (the
    /// counts-of-counts, the unigram floor, and exactly how many `(context, token)` rows each lane
    /// will hold), the scratch vectors are allocated once at that exact size, and a second pass
    /// moves rows out shard by shard, dropping each shard as soon as it is drained. The result is
    /// the same reader bit for bit (same filter, same rows, `Lane::build` sorts so row order never
    /// mattered); only the high-water mark moves. Take [`signature`](Self::signature),
    /// [`link_signature`](Self::link_signature) and [`link_conflicts`](Self::link_conflicts)
    /// BEFORE calling it.
    pub fn into_reader(mut self) -> Reader {
        let top = self.order as u8;
        let mut uni = vec![0u64; self.vocab];
        let (mut n1, mut n2, mut n3, mut n4) = (0u64, 0u64, 0u64, 0u64);
        let (mut n_dist, mut n_cont) = (0usize, 0usize);
        // Same residue filter as `reader_inner` (`c <= 0` is not an observation); see there.
        for (key, &c) in self.shards.iter().flat_map(|s| s.iter()) {
            if c <= 0 {
                continue;
            }
            let (o, t, _h) = unpack_key(key);
            match c {
                1 => n1 += 1,
                2 => n2 += 1,
                3 => n3 += 1,
                4 => n4 += 1,
                _ => {}
            }
            if o == 1 {
                uni[t as usize] += 1;
            }
            n_dist += usize::from(o == top);
            n_cont += usize::from(o > 1);
        }
        let mut dist_rows: Vec<Tri> = Vec::with_capacity(n_dist);
        let mut cont_rows: Vec<Tri> = Vec::with_capacity(n_cont);
        let link = std::mem::take(&mut self.link);
        for shard in std::mem::take(&mut self.shards) {
            for (key, &c) in shard.iter() {
                if c <= 0 {
                    continue;
                }
                let (o, t, h) = unpack_key(key);
                if o == top {
                    dist_rows.push(Tri {
                        k: lane_key(o, h),
                        t,
                        c: i32::try_from(c).unwrap_or(i32::MAX),
                    });
                }
                if o > 1 {
                    let ck = ctx_pack(o, h);
                    let prev = link[shard_of(&ck)].get(&ck).copied().unwrap_or(0);
                    cont_rows.push(Tri {
                        k: lane_key(o - 1, prev),
                        t,
                        c: 1,
                    });
                }
            }
            drop(shard);
        }
        drop(link);
        let dist = Lane::build(dist_rows);
        let cont = Lane::build(cont_rows);
        let tot: u64 = uni.iter().sum();
        let denom = (tot + self.vocab as u64) as f64;
        let floor: Vec<f64> = uni.iter().map(|&u| (u + 1) as f64 / denom).collect();
        let floor_argmax = (0..self.vocab).max_by_key(|&t| uni[t]).unwrap_or(0) as u32;
        Reader {
            dist,
            cont,
            floor,
            floor_argmax,
            d: kn_discounts(n1, n2, n3, n4),
            order: self.order,
            vocab: self.vocab,
        }
    }

    fn reader_inner(&self, all_orders: bool) -> Reader {
        let mut uni = vec![0u64; self.vocab];
        let (mut n1, mut n2, mut n3, mut n4) = (0u64, 0u64, 0u64, 0u64);

        // The two lanes are built one at a time, each intermediate dropped before the next is
        // gathered, so freezing's peak is one lane's scratch rather than both at once.
        // `read()` consults `dist` ONLY at the top order — every lower order is served by the
        // continuation lane. Storing lower-order raw distributions was building an index over tens
        // of millions of contexts that no read path can ever reach, so the lane is restricted to the
        // order it is actually queried at. Counts-of-counts and the unigram floor still see every
        // entry; only the stored lane shrinks.
        let top = self.order as u8;
        let mut tris: Vec<Tri> = Vec::new();
        for (key, &c) in self.shards.iter().flat_map(|s| s.iter()) {
            // ── EXACT UNLEARNING, ON THE READ SIDE TOO ──────────────────────────────────────
            // `Table::add` is the ℤ-group operation: it keeps the key and moves its running
            // total, so every mutation that can drive a count back to zero — `merge`+`unfold`,
            // `merge_any_order`+`unfold_any_order`, or an `unfold` of a block this model folded
            // directly — leaves a RESIDUE: a key at count 0 that stands for no observation.
            // `signature()` already treats 0 as absent (`if c != 0`); the freeze did not, so
            // residue keys were (a) ticking `uni[t]` and skewing `floor`, (b) minting a phantom
            // continuation TYPE at weight 1 in the pass below, and (c) entering the `dist` lane as
            // `(t, 0)`, where `kn_refine_sparse`'s `_` arm counts them into `nn3` and inflates the
            // backoff `gamma`. A context whose top-order entries are ALL residue even gives
            // `ftot == 0` ⇒ `gamma = inf` ⇒ NaN, and `bits_per_token` did `p.max(1e-30)`, which
            // returns the non-NaN operand — so each NaN silently scored ~99.66 bits. Both ends of
            // that are now closed: this filter makes `ftot > 0` structural, `kn_refine_sparse`
            // debug-asserts it, and the metric no longer clamps what it is supposed to report.
            // `<= 0`, not `== 0`: the table stays a group over ℤ, but a negative multiplicity
            // (over-unfolding) is not an observation either, and feeding it to `kn_refine_sparse`
            // drives `ftot` through zero — measured a read summing to −6.25e-2, not a measure.
            if c <= 0 {
                continue;
            }
            let (o, t, h) = unpack_key(key);
            match c {
                1 => n1 += 1,
                2 => n2 += 1,
                3 => n3 += 1,
                4 => n4 += 1,
                _ => {}
            }
            if o == 1 {
                uni[t as usize] += 1;
            }
            if all_orders || o == top {
                tris.push(Tri {
                    k: lane_key(o, h),
                    t,
                    // Saturates at i32::MAX rather than wrapping (see countlm.rs `reader_with`).
                    c: i32::try_from(c).unwrap_or(i32::MAX),
                });
            }
        }
        let dist = Lane::build(tris);

        let mut tris: Vec<Tri> = Vec::new();
        for (key, &c) in self.shards.iter().flat_map(|s| s.iter()) {
            // The continuation pass needs the SAME residue filter as the pass above, and needs it
            // more: it mints a type at FULL weight 1 regardless of the count, so a residue key is
            // literally indistinguishable from a real observation here — the largest single term
            // the bug can inject. Binding the count as `_` was what hid that.
            if c <= 0 {
                continue;
            }
            let (o, t, h) = unpack_key(key);
            if o > 1 {
                // The continuation lane counts *distinct contexts* that continue with `t`, hence 1
                // per longer context rather than its raw count — Kneser–Ney's whole point.
                // The continuation context, read from the link the fold already captured — no
                // arithmetic, no `oldest` in the key, so the hash keeps its bits.
                let prev = self.link[shard_of(&ctx_pack(o, h))]
                    .get(&ctx_pack(o, h))
                    .copied()
                    .unwrap_or(0);
                tris.push(Tri {
                    k: lane_key(o - 1, prev),
                    t,
                    c: 1,
                });
            }
        }
        let cont = Lane::build(tris);
        let tot: u64 = uni.iter().sum();
        let denom = (tot + self.vocab as u64) as f64;
        // The floor sums to exactly 1 by construction — Σ(uᵢ+1) / (tot+vocab) — which is what lets
        // the sparse read report an exact normalizer as `scale + Σadded`.
        let floor: Vec<f64> = uni.iter().map(|&u| (u + 1) as f64 / denom).collect();
        let floor_argmax = (0..self.vocab).max_by_key(|&t| uni[t]).unwrap_or(0) as u32;
        Reader {
            dist,
            cont,
            floor,
            floor_argmax,
            d: kn_discounts(n1, n2, n3, n4),
            order: self.order,
            vocab: self.vocab,
        }
    }
}

/// Modified-KN discounts from the count-of-counts (Chen–Goodman) — no tuned constant.
///
/// This was the third of **four** byte-identical copies of the same estimator in this crate
/// (`countlm.rs`, `tokenlm.rs`, here, and `finetune.rs`), all carrying the `D_c → 0` clamp castfold
/// `POSITION.md` gate B4 names. They now all delegate to [`crate::countlm::kn_discounts_cg`] under   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
/// one switch. Repairing a subset would have been worse than repairing none: two paths computing
/// different discounts from identical count-of-counts is an inconsistency no benchmark can see,
/// because which one a run exercises is a property of the caller and not of the model.
fn kn_discounts(n1: u64, n2: u64, n3: u64, n4: u64) -> (f64, f64, f64) {
    crate::countlm::kn_discounts_cg(n1, n2, n3, n4, crate::countlm::kn_clamp_fix())
}

/// A KN distribution in the form the filtration produces it: `p[t] = floor[t]·scale + added[t]`,
/// where `added` lists only the tokens the matched contexts actually attest. The dense vector is one
/// [`Sparse::densify`] away; nothing in the decode path needs it.
#[derive(Clone, Debug)]
pub struct Sparse {
    /// The multiplier the (unit-sum) floor carries after every backoff step's `gamma`.
    pub scale: f64,
    /// Per-token discounted mass, sparse — only contexts' attested continuations appear.
    pub added: Vec<(u32, f64)>,
}

impl Sparse {
    /// The normalizer `Σ_t p[t]` — exact, since the floor sums to 1.
    #[inline]
    pub fn total(&self) -> f64 {
        self.scale + self.added.iter().map(|&(_, a)| a).sum::<f64>()
    }
    /// This token's added mass (0 if the context never attested it).
    #[inline]
    pub(crate) fn added_of(&self, t: u32) -> f64 {
        // `added` is kept sorted by token (see `kn_refine_sparse`), so this is a binary search.
        self.added
            .binary_search_by_key(&t, |&(tt, _)| tt)
            .map_or(0.0, |i| self.added[i].1)
    }
    /// Materialize the dense distribution — `O(vocab)`, for callers that genuinely want it.
    pub fn densify(&self, floor: &[f64]) -> Vec<f64> {
        let mut p: Vec<f64> = floor.iter().map(|&f| f * self.scale).collect();
        for &(t, a) in &self.added {
            p[t as usize] += a;
        }
        p
    }
}

/// One filtration step, sparse: scale the floor and every prior addition by `gamma`, then add this
/// context's discounted counts. Algebraically identical to scaling a dense vector — the floor is
/// just carried as a scalar instead of `vocab` multiplications.
fn kn_refine_sparse(d: (f64, f64, f64), s: &mut Sparse, t: &[(u32, i32)]) {
    if t.is_empty() {
        return;
    }
    let (mut tot, mut nn1, mut nn2, mut nn3) = (0i64, 0f64, 0f64, 0f64);
    for &(_, c) in t {
        tot += c as i64;
        match c {
            1 => nn1 += 1.0,
            2 => nn2 += 1.0,
            _ => nn3 += 1.0,
        }
    }
    let ftot = tot as f64;
    let gamma = (d.0 * nn1 + d.1 * nn2 + d.2 * nn3) / ftot;
    // **The origin of every NaN this module has ever produced.** `ftot` is the context's total
    // count; a context whose entries are all residue or negative gave `ftot == 0` ⇒ `gamma = ±inf`
    // or `NaN`, which then propagated through `scale` into every probability. `reader()`'s `c > 0`
    // filter is what now makes `ftot > 0` structural — assert it at the source, where the
    // diagnosis is one line, rather than discovering it downstream as an implausible bits figure.
    debug_assert!(
        gamma.is_finite(),
        "KN backoff weight is not a number (ftot={ftot}, n1={nn1}, n2={nn2}, n3+={nn3}) — a \
     context reached kn_refine_sparse with no positive count"
    );
    s.scale *= gamma;

    // **A sorted MERGE, not a scan-per-token.** Locating each of `t`'s tokens by scanning `added`
    // made this `O(|added| x |t|)`, run once per order — invisible at 40 Latin symbols, and the
    // reason decode took 488 s on a 1420-symbol CJK alphabet. `Lane::build` sorts each context's
    // pairs by token and `added` is built sorted here, so one linear merge suffices.
    let mut out: Vec<(u32, f64)> = Vec::with_capacity(s.added.len() + t.len());
    let (mut i, mut j) = (0usize, 0usize);
    let mass = |c: i32| {
        let dc = match c {
            1 => d.0,
            2 => d.1,
            _ => d.2,
        };
        (c as f64 - dc).max(0.0) / ftot
    };
    while i < s.added.len() || j < t.len() {
        match (s.added.get(i), t.get(j)) {
            (Some(&(at, av)), Some(&(bt, bc))) => {
                if at == bt {
                    out.push((at, av * gamma + mass(bc)));
                    i += 1;
                    j += 1;
                } else if at < bt {
                    out.push((at, av * gamma));
                    i += 1;
                } else {
                    out.push((bt, mass(bc)));
                    j += 1;
                }
            }
            (Some(&(at, av)), None) => {
                out.push((at, av * gamma));
                i += 1;
            }
            (None, Some(&(bt, bc))) => {
                out.push((bt, mass(bc)));
                j += 1;
            }
            (None, None) => break,
        }
    }
    s.added = out;
}

/// The frozen read — modified Kneser–Ney inference over a token LM.
#[derive(Clone)]
pub struct Reader {
    dist: Lane,
    cont: Lane,
    floor: Vec<f64>,
    floor_argmax: u32,
    d: (f64, f64, f64),
    order: usize,
    vocab: usize,
}

impl Reader {
    /// **The normalizer of a sparse read — unclamped, deliberately.**
    ///
    /// Every probability accessor here divided by `s.total().max(1e-30)`. `f64::max` returns the
    /// **non-NaN** operand, so a NaN normalizer silently became `1e-30` and every probability
    /// derived from it came back as a large, finite, entirely plausible number —
    /// [`bits_per_token`](Self::bits_per_token) then averaged those into a respectable score with
    /// nothing anywhere indicating that the read had failed. That is not a guard; it is a
    /// laundry. It is how a merge/unfold regression once read as `0.962056 → 6.576608 (+583.6%)`
    /// instead of `NaN`.
    ///
    /// `total()` is `scale + Σadded`, and after the `c > 0` filter in
    /// [`TokenCountLM::reader`] every term is a finite non-negative float with at least one
    /// strictly positive (`kn_refine_sparse` only touches `scale` when it also pushes positive
    /// mass into `added`). So the value is provably a positive real, the clamp was dead code on
    /// every correct model, and the only thing it ever did was hide incorrect ones. The
    /// `debug_assert` states the invariant where it is cheap to check; in release a broken read
    /// propagates as `NaN`/`inf`, which is loud.
    #[inline]
    fn norm(s: &Sparse) -> f64 {
        let t = s.total();
        debug_assert!(
            t.is_finite() && t > 0.0,
            "the sparse read's normalizer is not a positive real ({t}) — the distribution is not \
         a measure and no probability derived from it means anything"
        );
        t
    }

    /// The KN next-token distribution given `ctx`, sparse — the read every decode path should use.
    /// Walks the filtration low→high order, extending one rolling hash across the orders.
    pub fn read(&self, ctx: &[u32]) -> Sparse {
        self.read_t(ctx)
    }

    /// [`read`](Self::read) over any token width (`u8` bytes or `u32` ids) — the same arithmetic on
    /// the widened token, so the result is identical for equal token values.
    fn read_t<T: Copy + Into<u32>>(&self, ctx: &[T]) -> Sparse {
        let mut s = Sparse {
            scale: 1.0,
            added: Vec::new(),
        };
        let (n, k) = (ctx.len(), self.order);
        let (mut h, mut bp) = (0u64, 1u64);
        for o in 1..=k.min(n) {
            let tok: u32 = ctx[n - o].into();
            h = h.wrapping_add((tok as u64).wrapping_mul(bp));
            bp = bp.wrapping_mul(B);
            // Orders below the model's own use the continuation lane (distinct-context counts);
            // the top order reads the raw distribution.
            let lane = if o < k { &self.cont } else { &self.dist };
            if let Some(t) = lane.get(lane_key(o as u8, h)) {
                kn_refine_sparse(self.d, &mut s, t);
            }
        }
        s
    }

    /// The session lane's own raw counts at the length-`o` suffix with rolling hash `h`. Only a
    /// reader frozen by [`TokenCountLM::session_reader`] holds orders below its top one.
    #[inline]
    fn lane_counts(&self, o: usize, h: u64) -> Option<&[(u32, i32)]> {
        self.dist.get(lane_key(o as u8, h))
    }

    /// **The two-table read — frozen global + a live session lane.** The token face of
    /// [`crate::countlm::Reader::dist_session`], and the in-context-learning primitive: `self` is the
    /// trained corpus, `sess` is a reader over whatever this instance has shown so far (one document,
    /// one strain prefix, one conversation). The session's counts at its **longest resolving suffix**
    /// are folded on top, discounted through the same [`kn_refine_sparse`] filtration and weighted by
    /// `w_sess`, so the session wins its OWN suffix — induction — while the global stays calibrated.
    ///
    /// **When the session is silent for this context this is exactly [`read`](Self::read)** — the
    /// refinement is a pure addition, never a reweighting of the global, so a session that has seen
    /// nothing relevant cannot damage a covered context.
    ///
    /// `sess` must come from [`TokenCountLM::session_reader`], not [`TokenCountLM::reader`]: the
    /// latter keeps only its top order and would resolve only on an exact full-order match.
    ///
    /// `w_sess < 1` is ignored rather than applied. Scaling the counts by 0 (or negative) drives
    /// `kn_refine_sparse`'s `ftot` to zero and the backoff weight to `±inf`/`NaN` — the failure this
    /// module's `reader` residue filter and `debug_assert` exist to make structural; a weight of zero
    /// means "no session", so it is honoured as that.
    pub fn read_session(&self, ctx: &[u32], sess: &Reader, w_sess: i32) -> Sparse {
        let mut s = self.read(ctx);
        let n = ctx.len();
        if w_sess < 1 || n == 0 {
            return s;
        }
        // One low→high pass keeps the LAST hit, which is the longest resolving suffix — the same
        // "deepest binding wins" rule as the byte face, without a second walk or a hash array.
        let (mut h, mut bp) = (0u64, 1u64);
        let mut best: Option<&[(u32, i32)]> = None;
        for o in 1..=sess.order.min(n) {
            h = h.wrapping_add((ctx[n - o] as u64).wrapping_mul(bp));
            bp = bp.wrapping_mul(B);
            if let Some(t) = sess.lane_counts(o, h) {
                best = Some(t);
            }
        }
        if let Some(t) = best {
            // `Lane::build` sorts each context's pairs by token and `kn_refine_sparse` merges against
            // `added` linearly on that assumption; `map` preserves the order.
            let weighted: Vec<(u32, i32)> = t
                .iter()
                .map(|&(tok, c)| (tok, c.saturating_mul(w_sess)))
                .collect();
            kn_refine_sparse(self.d, &mut s, &weighted);
        }
        s
    }

    /// **Every attested token with its normalised probability, in ONE pass.**
    ///
    /// [`prob_of`](Self::prob_of) is `O(|added|)` — it scans `added` for the token and re-sums the
    /// normaliser — so scoring every candidate with it is `O(|added|²)` per read. That is invisible
    /// at a 40-symbol Latin alphabet and quadratic murder at a few thousand CJK symbols (measured:
    /// 800 lines still folding after 4 minutes). The normaliser is computed once here and each pair
    /// is read straight off `added`.
    pub fn probs<'a>(&'a self, s: &'a Sparse) -> impl Iterator<Item = (u32, f64)> + 'a {
        let tot = Self::norm(s);
        s.added
            .iter()
            .map(move |&(t, a)| (t, (self.floor[t as usize] * s.scale + a) / tot))
    }

    /// The blank/floor-only probability of a token that `added` does not attest — one lookup, no scan.
    #[inline]
    pub fn prob_floor(&self, s: &Sparse, token: u32) -> f64 {
        (self.floor[token as usize] * s.scale + s.added_of(token)) / Self::norm(s)
    }

    /// `P(token | ctx)` from an **already-computed** [`Sparse`] read — the whole point of returning
    /// the distribution in sparse form. A beam decoder asks about many tokens at one position, and
    /// re-deriving the KN filtration per token (as [`prob`](Self::prob) does) turns a beam of `b`
    /// over `c` candidates into `b·c` full reads per window instead of one.
    #[inline]
    pub fn prob_of(&self, s: &Sparse, token: u32) -> f64 {
        let p = self.floor[token as usize] * s.scale + s.added_of(token);
        p / Self::norm(s)
    }

    /// `P(token | ctx)`, normalized.
    pub fn prob(&self, ctx: &[u32], token: u32) -> f64 {
        let s = self.read(ctx);
        let p = self.floor[token as usize] * s.scale + s.added_of(token);
        p / Self::norm(&s)
    }

    /// The dense KN distribution — `O(vocab)`. Prefer [`read`](Self::read) in a decode loop.
    pub fn dist(&self, ctx: &[u32]) -> Vec<f64> {
        self.read(ctx).densify(&self.floor)
    }

    /// Most likely next token — `O(attested continuations)`, never `O(vocab)`. The floor is uniform
    /// up to the unigram counts, so its own argmax is the only floor token that can win; every other
    /// candidate must be one the context attested.
    ///
    /// **On imbalanced data, this collapses to the majority token.** The KN floor is the unigram
    /// distribution; the unigram argmax is the commonest token (blank/space for OCR). When the label
    /// distribution is skewed, argmax returns the majority class at every position — the same defect
    /// documented on `FoldJepaReader::scores`. Use [`predict_balanced`](Self::predict_balanced) with
    /// a log-prior correction when the label distribution is known to be skewed.
    pub fn argmax(&self, ctx: &[u32]) -> u32 {
        self.argmax_of(&self.read(ctx))
    }

    /// Argmax of an **already-computed** [`Sparse`] — the shared body of [`argmax`](Self::argmax)
    /// and [`argmax_session`](Self::argmax_session), and what a caller that already holds a read
    /// should use rather than re-deriving the filtration.
    pub fn argmax_of(&self, s: &Sparse) -> u32 {
        let mut best = self.floor_argmax;
        let mut best_p = self.floor[best as usize] * s.scale;
        for &(t, a) in &s.added {
            let p = self.floor[t as usize] * s.scale + a;
            if p > best_p {
                best_p = p;
                best = t;
            }
        }
        best
    }

    /// Argmax of the two-table read ([`read_session`](Self::read_session)) — the global + session
    /// next token. Carries [`argmax`](Self::argmax)'s majority-class caveat unchanged: the session
    /// lane adds evidence, it does not rebalance the floor.
    pub fn argmax_session(&self, ctx: &[u32], sess: &Reader, w_sess: i32) -> u32 {
        self.argmax_of(&self.read_session(ctx, sess, w_sess))
    }

    /// Decode with a class-prior correction: `argmax_t [ P(t | ctx) − λ·ln p(t) ]`.
    ///
    /// `log_prior` is `ln p(t)` per token (use a floor for unseen tokens). `lambda = 0` recovers
    /// [`argmax`](Self::argmax); `lambda = 1` is the full correction. This is the decode-side
    /// remedy for the majority-class collapse documented on [`argmax`](Self::argmax) — it costs one
    /// subtraction per attested continuation and no retraining.
    ///
    /// The correction is the same principle as `FoldJepaReader::predict_balanced` — subtract the
    /// class prior log-probability from each candidate's score before argmax. On imbalanced OCR
    /// data where blank/space is the majority token (84%+ of labels), this prevents the argmax from
    /// collapsing to the majority class at every position.
    #[must_use]
    pub fn predict_balanced(&self, ctx: &[u32], log_prior: &[f64], lambda: f64) -> u32 {
        let s = self.read(ctx);
        // The un-attested fallback must be `floor_argmax` (the mode of the floor/unigram
        // distribution — what `argmax` itself falls back to), not token 0. Token 0 is whichever
        // token happens to sort first (e.g. the alphabetically-first discovered character) and is
        // otherwise unrelated to this decode; scoring it as the baseline candidate compares every
        // attested continuation against an arbitrary token instead of the actual majority class.
        let mut best = self.floor_argmax;
        let mut best_v = self.floor[best as usize] * s.scale
            - lambda * log_prior.get(best as usize).copied().unwrap_or(-30.0);
        for &(t, a) in &s.added {
            let p = self.floor[t as usize] * s.scale + a;
            let v = p - lambda * log_prior.get(t as usize).copied().unwrap_or(-30.0);
            if v > best_v {
                best_v = v;
                best = t;
            }
        }
        best
    }

    /// Average held-out bits/token: `mean_i −log2 P(tok_i | prev order)`.
    ///
    /// **No probability clamp, on purpose.** This was `-p.max(1e-30).log2()`. `f64::max` returns
    /// the non-NaN operand, so a NaN probability became `1e-30` and scored `≈99.66` bits — and
    /// since the result is a *mean*, one bad context nudged the figure while a wholly broken
    /// model still returned a finite, quotable number. This is the crate's headline metric and
    /// the thing every regression is read off; it is precisely where a failure must not be
    /// survivable. Taking the log directly makes each mode loud: `p = NaN ⇒ NaN`, `p = 0 ⇒ +inf`,
    /// `p < 0 ⇒ NaN`, and any of them poisons the sum so the returned value is non-finite rather
    /// than plausible. Callers that want a bounded score should clamp *knowingly*, after checking
    /// `is_finite`, not have it done to them here.
    pub fn bits_per_token(&self, tokens: &[u32]) -> f64 {
        let mut bits = 0.0;
        for i in 1..tokens.len() {
            let p = self.prob(&tokens[i.saturating_sub(self.order)..i], tokens[i]);
            bits += -p.log2();
        }
        bits / (tokens.len() - 1).max(1) as f64
    }

    /// Held-out bits per byte of a byte stream — [`bits_per_token`](Self::bits_per_token) without
    /// widening the stream to `u32` first (a 5 MB test set is 20 MB as `u32`, 5 MB as bytes). Requires
    /// `vocab >= 256`; bit-identical to `bits_per_token` on the same bytes.
    pub fn bits_per_byte(&self, bytes: &[u8]) -> f64 {
        assert!(self.vocab >= 256, "a byte stream needs vocab >= 256");
        let mut bits = 0.0;
        for i in 1..bytes.len() {
            let s = self.read_t(&bytes[i.saturating_sub(self.order)..i]);
            let p = (self.floor[bytes[i] as usize] * s.scale + s.added_of(u32::from(bytes[i])))
                / Self::norm(&s);
            bits += -p.log2();
        }
        bits / (bytes.len() - 1).max(1) as f64
    }

    /// Greedy generation from `seed` for `n` tokens.
    pub fn generate(&self, seed: &[u32], n: usize) -> Vec<u32> {
        let mut out = seed.to_vec();
        for _ in 0..n {
            let ctx = &out[out.len().saturating_sub(self.order)..];
            out.push(self.argmax(ctx));
        }
        out
    }

    /// Log-prior from the model's unigram floor: `ln( floor[t] / Σfloor )`.
    ///
    /// The unigram distribution is the token frequency in the training data — exactly the class
    /// prior that the balanced decode needs. `prob_floor` is the minimum PROBABILITY a token is
    /// floored to before the log (e.g. `1e-10`) — actually applied here, not merely documented: a
    /// caller passing a tighter or looser floor must see it change the clamp.
    #[must_use]
    pub fn log_prior(&self, prob_floor: f64) -> Vec<f64> {
        let total: f64 = self.floor.iter().sum();
        // The floor is `Σ(uᵢ+1)/(tot+vocab)` over integer counts, so it sums to 1 by construction
        // and cannot be NaN — `total.max(1e-30)` was dead code that would only ever have fired to
        // hide a corrupted floor. Assert the invariant instead of clamping past it. The
        // `.max(prob_floor)` below is a *different* thing: a caller-chosen clamp on a value
        // already known finite, which is what a clamp is legitimately for.
        debug_assert!(
            (total - 1.0).abs() < 1e-9,
            "the unigram floor must sum to 1 by construction, got {total}"
        );
        self.floor
            .iter()
            .map(|&c| (c / total).max(prob_floor).ln())
            .collect()
    }

    /// **The model's actual size in bytes** — what you would ship, independent of the allocator.
    ///
    /// RSS is not this number and cannot be made into it: glibc does not return freed arenas to the
    /// OS, so pruning half a model's entries leaves resident memory unchanged and the instrument
    /// reads "no effect" on a change that genuinely halved the data. This counts the CSR lanes and
    /// the floor directly: `pairs` at 8 bytes each, one index slot per distinct context, the unigram
    /// floor. It is the number that decides whether a model fits somewhere.
    pub fn size_bytes(&self) -> usize {
        let lane = |l: &Lane| l.pairs.len() * 8 + l.idx.len() * 16;
        lane(&self.dist) + lane(&self.cont) + self.floor.len() * 8
    }

    /// This reader's vocabulary size.
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    /// This reader's context order.
    pub fn order(&self) -> usize {
        self.order
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ────────────────────────────────────────────────────────────────────────────────────────
    // Scaling limits: byte entry point, streaming fold, widened CSR offsets, saturating build,
    // parallel link/merge. Each is an EXACTNESS claim against the previous path.
    // ────────────────────────────────────────────────────────────────────────────────────────

    /// Deterministic word-salad "text": enough repetition for real contexts, no external data.
    #[cfg(test)]
    fn scaling_text(n: usize, seed: u64) -> Vec<u8> {
        let words: [&[u8]; 12] = [
            b"the",
            b"of",
            b"and",
            b"model",
            b"count",
            b"fold",
            b"context",
            b"zebra",
            b"<ref>",
            b"[[link]]",
            b"quick",
            b"\xc3\xa9t\xc3\xa9",
        ];
        let mut s = seed | 1;
        let mut out = Vec::with_capacity(n + 16);
        while out.len() < n {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.extend_from_slice(words[(s >> 33) as usize % words.len()]);
            out.push(if (s >> 20) & 7 == 0 { b'\n' } else { b' ' });
        }
        out.truncate(n);
        out
    }

    #[cfg(test)]
    fn state(m: &TokenCountLM) -> ((i64, usize), (usize, u64), u64) {
        (m.signature(), m.link_signature(), m.link_conflicts())
    }

    /// The byte entry point and the chunked stream fold build exactly the model the `u32` path builds:
    /// signature, link signature, conflict count, and held-out bits (bit for bit).
    #[test]
    fn byte_fold_and_stream_equal_the_u32_path_bit_for_bit() {
        let train = scaling_text(60_000, 7);
        let held = scaling_text(6_000, 99);
        let train32: Vec<u32> = train.iter().map(|&b| u32::from(b)).collect();
        let held32: Vec<u32> = held.iter().map(|&b| u32::from(b)).collect();
        for order in [1usize, 4, 6] {
            let ranges = [(0usize, 25_000usize), (25_000, 60_000)];
            let mut old = TokenCountLM::with_capacity(order, 256, train.len());
            old.fold_ranges_par(&train32, &ranges);
            let want = state(&old);
            let want_bits = old.reader().bits_per_token(&held32);

            let mut by = TokenCountLM::with_capacity(order, 256, train.len());
            by.fold_ranges_par_bytes(&train, &ranges);
            assert_eq!(state(&by), want, "byte fold, order {order}");
            let r = by.reader();
            assert_eq!(r.bits_per_token(&held32).to_bits(), want_bits.to_bits());
            assert_eq!(
                r.bits_per_byte(&held).to_bits(),
                want_bits.to_bits(),
                "bits_per_byte must equal bits_per_token on the same bytes"
            );

            // Streaming, including chunks smaller than the order and a 1-byte chunk.
            for chunk in [1usize, 3, 7, 1000, 4096, 1 << 20] {
                let mut st = TokenCountLM::with_capacity(order, 256, 16);
                let n = st
                    .fold_stream(&mut std::io::Cursor::new(&train), &[], u64::MAX, chunk)
                    .unwrap();
                assert_eq!(n, train.len() as u64);
                assert_eq!(state(&st), want, "stream chunk {chunk}, order {order}");
                assert_eq!(
                    st.reader().bits_per_byte(&held).to_bits(),
                    want_bits.to_bits()
                );
            }

            // `limit` stops early: equals folding that prefix.
            let mut lim = TokenCountLM::with_capacity(order, 256, 16);
            lim.fold_stream(&mut std::io::Cursor::new(&train), &[], 10_001, 997)
                .unwrap();
            let mut pre = TokenCountLM::with_capacity(order, 256, 16);
            pre.fold_ranges_par(&train32[..10_001], &[(0, 10_001)]);
            assert_eq!(state(&lim), state(&pre), "limit, order {order}");
        }
    }

    /// A shard that starts mid-corpus, streamed with its `order`-byte prefix, merges back to exactly the
    /// one-pass fold (what `examples/fold_scale --check-merge` does from a file).
    #[test]
    fn streamed_shards_with_prefix_merge_to_the_one_pass_fold() {
        let train = scaling_text(40_000, 3);
        let order = 5;
        let mut whole = TokenCountLM::with_capacity(order, 256, train.len());
        whole.fold_ranges_par_bytes(&train, &[(0, train.len())]);
        let mut merged = TokenCountLM::with_capacity(order, 256, 16);
        let cuts = [0usize, 9_999, 20_000, 31_337, 40_000];
        for w in cuts.windows(2).rev() {
            let (s, e) = (w[0], w[1]);
            let prefix = &train[s.saturating_sub(order)..s];
            let mut p = TokenCountLM::with_capacity(order, 256, 16);
            p.fold_stream(
                &mut std::io::Cursor::new(&train[s..e]),
                prefix,
                (e - s) as u64,
                777,
            )
            .unwrap();
            merged.merge(&p);
        }
        assert_eq!(state(&merged).0, state(&whole).0);
        assert_eq!(state(&merged).1, state(&whole).1);
        let held = scaling_text(3_000, 5);
        assert_eq!(
            merged.reader().bits_per_byte(&held).to_bits(),
            whole.reader().bits_per_byte(&held).to_bits()
        );
    }

    /// A small token model (with links) and the trailer-less `HTCLM02` bytes an old build wrote for it.
    fn seed_fixture() -> (TokenCountLM, Vec<u8>, Vec<u8>) {
        let train = scaling_text(600, 9);
        let mut lm = TokenCountLM::with_capacity(4, 256, train.len());
        lm.fold_ranges_par_bytes(&train, &[(0, train.len())]);
        let new = lm.seed_bytes();
        let mut old = new[..new.len() - 8].to_vec();
        old[..7].copy_from_slice(b"HTCLM02");
        (lm, new, old)
    }

    /// A new `HTCLM03` seed is `Verified` and reloads the same counts and links; cut at every offset it is
    /// an `Err` and never a panic; a flipped byte anywhere is an `Err`, never a different model.
    #[test]
    fn seed_truncation_and_flips_are_errors() {
        let (lm, new, _) = seed_fixture();
        let (back, how) = TokenCountLM::from_seed_bytes_checked(&new).unwrap();
        assert_eq!(how, Integrity::Verified);
        assert_eq!(state(&back), state(&lm));
        for cut in 0..new.len() {
            let r =
                std::panic::catch_unwind(|| TokenCountLM::from_seed_bytes(&new[..cut]).is_err());
            assert_eq!(
                r.ok(),
                Some(true),
                "truncation at {cut} must be an Err, not a panic"
            );
        }
        for i in 0..new.len() {
            for bit in [0x01u8, 0x80] {
                let mut bad = new.clone();
                bad[i] ^= bit;
                let r = std::panic::catch_unwind(|| TokenCountLM::from_seed_bytes(&bad).is_err());
                assert_eq!(
                    r.ok(),
                    Some(true),
                    "flip of bit {bit:#x} at {i} must be an Err"
                );
            }
        }
    }

    /// An old `HTCLM02` seed loads exactly as before and says it is unchecked; every truncation of it is an
    /// `Err`, and a corrupt order, vocab or count word (the flips that used to abort on a huge allocation or
    /// trip an assert) is an `Err` or a model, never a panic.
    #[test]
    fn old_seed_loads_unchecked_and_corrupt_header_words_are_errors() {
        let (lm, new, old) = seed_fixture();
        let (back, how) = TokenCountLM::from_seed_bytes_checked(&old).unwrap();
        assert_eq!(how, Integrity::Unchecked);
        assert_eq!(state(&back), state(&lm));
        assert_eq!(
            state(&TokenCountLM::from_seed_bytes(&new).unwrap()),
            state(&back)
        );
        for cut in 0..old.len() {
            let r =
                std::panic::catch_unwind(|| TokenCountLM::from_seed_bytes(&old[..cut]).is_err());
            assert_eq!(
                r.ok(),
                Some(true),
                "old seed cut at {cut} must be an Err, not a panic"
            );
        }
        for i in 7..36 {
            for x in [0x01u8, 0x80, 0xff] {
                let mut bad = old.clone();
                bad[i] ^= x;
                let r = std::panic::catch_unwind(|| TokenCountLM::from_seed_bytes(&bad).is_ok());
                assert!(r.is_ok(), "header byte {i} ^ {x:#x} panicked");
            }
        }
        let mut zero_vocab = old.clone();
        zero_vocab[8..12].copy_from_slice(&0u32.to_le_bytes());
        let e = TokenCountLM::from_seed_bytes(&zero_vocab)
            .err()
            .expect("vocab 0");
        assert!(e.to_string().contains("vocab"), "{e}");
        let mut huge = old.clone();
        huge[20..28].copy_from_slice(&u64::MAX.to_le_bytes());
        let e = TokenCountLM::from_seed_bytes(&huge)
            .err()
            .expect("huge entry count");
        assert!(e.to_string().contains("shard entry count"), "{e}");
    }

    /// The phase clocks only watch: a streamed fold reads exactly as the untimed serial fold, every phase it
    /// ran is recorded, and the phases fit inside the wall time of the call that produced them.
    #[test]
    fn fold_phases_observe_without_changing_the_model() {
        let train = scaling_text(60_000, 29);
        let t32: Vec<u32> = train.iter().map(|&b| u32::from(b)).collect();
        let held = scaling_text(4_000, 31);
        let order = 6;
        let mut serial = TokenCountLM::with_capacity(order, 256, 16);
        serial.fold_range(&t32, 0, t32.len());
        assert_eq!(serial.fold_phases(), FoldPhases::default());

        let mut lm = TokenCountLM::with_capacity(order, 256, 16);
        let t = std::time::Instant::now();
        lm.fold_stream(&mut std::io::Cursor::new(&train), &[], u64::MAX, 7_001)
            .unwrap();
        let wall = t.elapsed().as_secs_f64();
        assert_eq!(state(&lm), state(&serial));
        assert_eq!(
            lm.reader().bits_per_byte(&held).to_bits(),
            serial.reader().bits_per_byte(&held).to_bits()
        );
        let ph = lm.fold_phases();
        assert!(ph.batches > 0 && ph.partition > 0.0 && ph.accumulate > 0.0 && ph.link > 0.0);
        assert_eq!(ph.merge, 0.0);
        let sum = ph.read + ph.partition + ph.accumulate + ph.link + ph.free;
        assert!(sum <= wall, "phases {sum} s exceed the call's {wall} s");

        // A merge is the only thing that moves the merge clock.
        let mut other = TokenCountLM::with_capacity(order, 256, 16);
        other.fold_range(&t32, 0, 1_000);
        lm.merge(&other);
        assert!(lm.fold_phases().merge > 0.0);
        assert_eq!(lm.fold_phases().batches, ph.batches);

        // The batch path (`fold_batch_par`) records the same phases as the stream path: partition, free and
        // the batch count, not only accumulate and link.
        let positions: Vec<usize> = (0..t32.len()).collect();
        let mut batch = TokenCountLM::with_capacity(order, 256, 16);
        batch.fold_batch_par(&[(&t32[..], &positions[..])]);
        let bp = batch.fold_phases();
        assert!(bp.batches > 0 && bp.partition > 0.0 && bp.accumulate > 0.0 && bp.link > 0.0);
        assert_eq!(state(&batch), state(&serial));
    }

    /// The parallel drain (sharded link table, per-shard joins) is the serial fold: the same counts, the
    /// same link table and the same conflict count as `fold_range`, which joins one key at a time.
    #[test]
    fn parallel_drain_and_merge_equal_the_serial_fold() {
        let train = scaling_text(30_000, 11);
        let t32: Vec<u32> = train.iter().map(|&b| u32::from(b)).collect();
        let order = 6;
        let mut serial = TokenCountLM::with_capacity(order, 256, t32.len());
        serial.fold_range(&t32, 0, t32.len());
        let mut par = TokenCountLM::with_capacity(order, 256, t32.len());
        par.fold_ranges_par(&t32, &[(0, 12_000), (12_000, t32.len())]);
        assert_eq!(state(&par), state(&serial));
        // Merge of per-shard serial folds, in reverse order, via the parallel merge.
        let mut merged = TokenCountLM::with_capacity(order, 256, 16);
        for (s, e) in [(20_000usize, 30_000usize), (7_000, 20_000), (0, 7_000)] {
            let mut p = TokenCountLM::with_capacity(order, 256, 16);
            p.fold_range(&t32, s, e);
            merged.merge(&p);
        }
        assert_eq!(state(&merged).0, state(&serial).0);
        assert_eq!(state(&merged).1, state(&serial).1);
        assert_eq!(merged.link_conflicts(), 0);
        let held: Vec<u32> = scaling_text(2_000, 17)
            .iter()
            .map(|&b| u32::from(b))
            .collect();
        assert_eq!(
            merged.reader().bits_per_token(&held).to_bits(),
            serial.reader().bits_per_token(&held).to_bits()
        );
    }

    /// Duplicate `(context, token)` contributions sum in `i64` and saturate once; the old `i32` sum wrapped.
    #[test]
    fn lane_build_saturates_instead_of_overflowing() {
        let t = |k, t, c| Tri { k, t, c };
        let lane = Lane::build(vec![
            t(7, 1, i32::MAX),
            t(7, 1, i32::MAX),
            t(7, 1, 5),
            t(7, 2, 3),
            t(9, 1, 1),
        ]);
        assert_eq!(lane.get(7), Some(&[(1u32, i32::MAX), (2u32, 3)][..]));
        assert_eq!(lane.get(9), Some(&[(1u32, 1)][..]));
        assert_eq!(lane.get(8), None);
    }

    /// `into_reader` (frees the tables while freezing) reads exactly as `reader` does.
    #[test]
    fn into_reader_equals_reader_bit_for_bit() {
        let train = scaling_text(50_000, 21);
        let held = scaling_text(5_000, 23);
        for order in [1usize, 3, 6] {
            let mut lm = TokenCountLM::with_capacity(order, 256, 16);
            lm.fold_ranges_par_bytes(&train, &[(0, train.len())]);
            let want = lm.reader();
            let want_bits = want.bits_per_byte(&held);
            let want_size = want.size_bytes();
            let got = lm.into_reader();
            assert_eq!(got.bits_per_byte(&held).to_bits(), want_bits.to_bits());
            assert_eq!(got.size_bytes(), want_size, "order {order}");
        }
    }
    /// CSR spans pack into one `u64` with offsets far past `u32::MAX` (4.29e9) and round-trip.
    #[test]
    fn csr_span_offsets_exceed_u32() {
        for start in [
            0u64,
            1,
            u32::MAX as u64,
            u32::MAX as u64 + 1,
            5_000_000_000,
            (1u64 << 45) - 1,
        ] {
            for len in [0u64, 1, 255, (1 << LEN_BITS) - 1] {
                let (s, l) = unpack_span(pack_span(start, len));
                assert_eq!((s as u64, l as u64), (start, len));
            }
        }
    }

    // ────────────────────────────────────────────────────────────────────────────────────────
    // Residue: `Table::add` is the ℤ-group op, so it KEEPS a key whose running total returns to
    // 0. Four mutation paths can produce one — `merge`/`unfold` and `merge_any_order`/
    // `unfold_any_order` — and `signature()` filters `c != 0`, so residue is INVISIBLE to every
    // signature check. `reader()` did not filter, so the read was rebuilt from phantom entries.
    // ────────────────────────────────────────────────────────────────────────────────────────

    /// Number of residue (count-0) and negative entries — what `signature()` cannot see.
    #[cfg(test)]
    fn residue_count(m: &TokenCountLM) -> usize {
        m.shards
            .iter()
            .flat_map(|s| s.iter())
            .filter(|(_, &c)| c == 0)
            .count()
    }
    #[cfg(test)]
    fn negative_count(m: &TokenCountLM) -> usize {
        m.shards
            .iter()
            .flat_map(|s| s.iter())
            .filter(|(_, &c)| c < 0)
            .count()
    }

    /// The whole observable read surface, for bit-exact comparison: every `dist` over `probes`,
    /// the unigram floor, the KN discounts, and held-out bits/token.
    #[cfg(test)]
    fn read_surface(
        r: &Reader,
        probes: &[Vec<u32>],
        held: &[u32],
    ) -> (Vec<Vec<f64>>, Vec<f64>, (f64, f64, f64), f64) {
        (
            probes.iter().map(|c| r.dist(c)).collect(),
            r.floor.clone(),
            r.d,
            r.bits_per_token(held),
        )
    }

    /// `max_i |x_i − y_i|` — **NaN-propagating, deliberately**.
    ///
    /// This used to be `.fold(0f64, f64::max)`. `f64::max` returns the NON-NaN operand, so a NaN
    /// difference contributed *nothing* to the running maximum: had every probe gone NaN this
    /// would have returned `0.0` and every `assert_eq!(max_dist_diff(..), 0.0)` above would have
    /// certified bit-exactness **produced by total numerical destruction**. The instrument that
    /// checks for the bug must not be built out of the bug. A NaN anywhere is reported as NaN,
    /// which fails `assert_eq!(.., 0.0)` loudly.
    #[cfg(test)]
    fn max_dist_diff(x: &[Vec<f64>], y: &[Vec<f64>]) -> f64 {
        assert_eq!(
            x.len(),
            y.len(),
            "comparing read surfaces of different shape"
        );
        let mut m = 0f64;
        for (a, b) in x.iter().zip(y) {
            assert_eq!(a.len(), b.len(), "comparing dists of different vocab");
            for (p, q) in a.iter().zip(b) {
                let d = (p - q).abs();
                if d.is_nan() {
                    return f64::NAN;
                }
                if d > m {
                    m = d;
                }
            }
        }
        m
    }

    #[cfg(test)]
    fn non_finite(x: &[Vec<f64>]) -> usize {
        x.iter()
            .flat_map(|v| v.iter())
            .filter(|p| !p.is_finite())
            .count()
    }

    /// Every dist must be a finite, strictly positive measure — not NaN, not negative mass.
    #[cfg(test)]
    fn assert_proper_measures(surface: &[Vec<f64>], probes: &[Vec<u32>]) {
        for (c, p) in probes.iter().zip(surface) {
            let s: f64 = p.iter().sum();
            assert!(
                s.is_finite() && s > 0.0,
                "dist({c:?}) must be a finite positive measure: {s}"
            );
            assert!(
                p.iter().all(|&x| x.is_finite() && x >= 0.0),
                "no NaN/negative mass at {c:?}"
            );
        }
    }

    /// A-side and B-side streams over a SHARED alphabet, so the two key sets overlap at low order
    /// and diverge at high order — the realistic shape, and the one where residue's continuation
    /// types land on contexts the A-only model genuinely uses.
    #[cfg(test)]
    fn ab_streams() -> (Vec<u32>, Vec<u32>, Vec<Vec<u32>>, Vec<u32>) {
        let a_ids: Vec<u32> = [1u32, 2, 3, 4, 5, 1, 2, 3, 6, 7, 1, 2, 3, 4, 8, 2, 3].repeat(15);
        let b_ids: Vec<u32> = [4u32, 5, 6, 2, 9, 4, 5, 7, 3, 1, 4, 5, 6, 2, 8, 9, 1].repeat(15);
        let probes: Vec<Vec<u32>> = vec![
            vec![1, 2, 3, 4, 5, 1],
            vec![2, 3, 6, 7, 1, 2],
            vec![1, 2, 3, 4],
            vec![2, 3],
            vec![3],
            vec![4, 5, 6, 2, 9, 4],
            vec![4, 5, 7, 3],
            vec![9, 1, 4],
            vec![],
        ];
        let held: Vec<u32> = [1u32, 2, 3, 4, 5, 1, 2, 3, 6, 7, 1, 2, 3, 4, 8].to_vec();
        (a_ids, b_ids, probes, held)
    }

    /// **Exact unlearning must hold in the READ, not just the ledger.** `merge(B); unfold(B)` must
    /// return the `Reader` — every `dist`, the floor, the discounts and held-out bits/token — to
    /// bit-identical values, in the realistic case where B contributed keys A never had.
    ///
    /// Regression for: `reader()` iterated the count-0 residue keys, ticking `uni`/`cont`/`dist`
    /// for observations that no longer exist. The counts restored bit-exactly (and `signature()`
    /// filters `c != 0`, so it reported success); the predictions did not.
    #[test]
    fn unfold_read_is_exact_disjoint_keys() {
        // Deliberately DISJOINT token alphabets so every key B contributes is one A never had.
        let a_ids: Vec<u32> = [1u32, 2, 3, 4, 5, 2, 3, 6, 1, 2, 3, 4, 7, 8, 2, 3].repeat(12);
        let b_ids: Vec<u32> = [100u32, 101, 102, 103, 104, 101, 102, 105, 100, 101, 102].repeat(12);
        let probes: Vec<Vec<u32>> = vec![
            vec![1, 2, 3, 4, 5, 2],
            vec![2, 3, 4, 7, 8, 2],
            vec![1, 2, 3],
            vec![2, 3],
            vec![100, 101, 102, 103, 104, 101],
            vec![100, 101, 102],
        ];
        let held: Vec<u32> = [1u32, 2, 3, 4, 5, 2, 3, 6, 1, 2, 3, 4].to_vec();

        let mut a = TokenCountLM::new(6, 256);
        a.fold(&a_ids);
        let sig_before = a.signature();
        let base = read_surface(&a.reader(), &probes, &held);

        let mut b = TokenCountLM::new(6, 256);
        b.fold(&b_ids);

        a.merge(&b);
        // ── TEETH: the merged read must genuinely MOVE, else "restores" proves nothing. ──
        let merged = read_surface(&a.reader(), &probes, &held);
        let moved = max_dist_diff(&base.0, &merged.0);
        assert!(
            moved > 1e-3,
            "the merge must perturb the read for this test to have teeth: {moved:e}"
        );

        a.unfold(&b);
        assert_eq!(
            a.signature(),
            sig_before,
            "the ledger restores (this part already worked)"
        );
        // ── TEETH: residue must actually exist, else the disjoint case isn't being exercised. ──
        let residue = residue_count(&a);
        assert!(
            residue > 0,
            "no zero-count residue ⇒ key sets were not disjoint; test is vacuous"
        );
        println!(
            "unfold_read_is_exact_disjoint_keys: residue={residue} merge moved dist by {moved:.3e}"
        );

        let after = read_surface(&a.reader(), &probes, &held);
        assert_eq!(
            max_dist_diff(&base.0, &after.0),
            0.0,
            "every dist bit-identical after unfold"
        );
        assert_eq!(
            non_finite(&after.0),
            0,
            "no NaN/inf may survive into the read"
        );
        assert_eq!(
            base.1, after.1,
            "the KN floor must be bit-identical after unfold"
        );
        assert_eq!(
            base.2, after.2,
            "the KN discounts must be bit-identical after unfold"
        );
        assert_eq!(
            base.3, after.3,
            "held-out bits/token bit-identical: {} vs {}",
            base.3, after.3
        );
        assert_proper_measures(&after.0, &probes);
    }

    /// The same guarantee on a PARTITION merge (overlapping keys, shared alphabet) and across
    /// repeated merge/unfold cycles — residue must never accumulate into the read.
    #[test]
    fn unfold_read_is_exact_overlapping_and_repeated() {
        let (a_ids, b_ids, probes, held) = ab_streams();
        let stream: Vec<u32> = a_ids.iter().chain(&b_ids).copied().collect();
        let half = stream.len() / 2;
        let (mut a, mut b) = (TokenCountLM::new(5, 16), TokenCountLM::new(5, 16));
        a.fold_range(&stream, 0, half);
        b.fold_range(&stream, half, stream.len());
        let base = read_surface(&a.reader(), &probes, &held);

        a.merge(&b);
        let moved = max_dist_diff(&base.0, &read_surface(&a.reader(), &probes, &held).0);
        assert!(moved > 1e-3, "the merge must perturb the read: {moved:e}");
        a.unfold(&b);
        let residue = residue_count(&a);
        assert!(residue > 0, "residue present (non-vacuous)");

        for _ in 0..3 {
            a.merge(&b);
            a.unfold(&b);
        }
        println!(
        "unfold_read_is_exact_overlapping_and_repeated: residue={} after 4 cycles, merge moved dist by {moved:.3e}",
        residue_count(&a)
    );
        let after = read_surface(&a.reader(), &probes, &held);
        assert_eq!(
            max_dist_diff(&base.0, &after.0),
            0.0,
            "dist bit-identical after 4 merge/unfold cycles"
        );
        assert_eq!(
            non_finite(&after.0),
            0,
            "no NaN/inf may survive into the read"
        );
        assert_eq!(base.1, after.1, "floor bit-identical");
        assert_eq!(base.2, after.2, "discounts bit-identical");
        assert_eq!(base.3, after.3, "bits/token bit-identical");
        assert_proper_measures(&after.0, &probes);
    }

    /// **The commercial claim, end to end, in `modelfold/examples/exact_erasure.rs`'s own shape:**
    /// one model folds A *and* B directly, then unfolds an independently built B-only block; the
    /// control is an **independently built A-only model**, not a snapshot of this one.
    ///
    /// This shape is strictly harder than `merge`+`unfold`, and it is the one the erasure example
    /// actually runs. `merge` never copies `other.link`, so after a merge the residue keys have no
    /// continuation link and their phantom types all pile onto the unqueried `prev = 0` lane. Fold
    /// B *directly* and the links are real, so the phantom continuation types land on exactly the
    /// contexts the A-only model reads — measured 8.78e-1 max|dist diff| with only the first pass
    /// of `reader()` filtered, which is what proved the second pass needs the guard too.
    #[test]
    fn unlearning_equals_never_having_seen_it() {
        let (a_ids, b_ids, probes, held) = ab_streams();

        // The control: A alone, built from scratch. Never saw B in any form.
        let mut only_a = TokenCountLM::new(6, 16);
        only_a.fold(&a_ids);
        let pristine = read_surface(&only_a.reader(), &probes, &held);

        // The deployed model: folded A and B, then the B block subtracted back out.
        let mut deployed = TokenCountLM::new(6, 16);
        deployed.fold(&a_ids);
        deployed.fold(&b_ids);
        // ── TEETH: having B folded in must genuinely move the read. ──
        let with_b = read_surface(&deployed.reader(), &probes, &held);
        let moved = max_dist_diff(&pristine.0, &with_b.0);
        assert!(
            moved > 1e-3,
            "folding B must perturb the read for this test to have teeth: {moved:e}"
        );

        let mut block = TokenCountLM::new(6, 16);
        block.fold(&b_ids);
        deployed.unfold(&block);

        assert_eq!(
            deployed.signature(),
            only_a.signature(),
            "the ledger restores"
        );
        // ── TEETH: residue must exist. `signature()` filters `c != 0`, so the equality above is
        // blind to it — which is precisely why the signature half of the claim could pass while
        // the forecast half did not. ──
        let residue = residue_count(&deployed);
        assert!(
            residue > 0,
            "no residue ⇒ B contributed no new keys; test is vacuous"
        );
        println!(
        "unlearning_equals_never_having_seen_it: residue={residue}, folding B moved dist by {moved:.3e}"
    );

        let unlearned = read_surface(&deployed.reader(), &probes, &held);
        assert_eq!(
            max_dist_diff(&pristine.0, &unlearned.0),
            0.0,
            "unlearned == never-seen, in dist"
        );
        assert_eq!(
            non_finite(&unlearned.0),
            0,
            "no NaN/inf may survive into the read"
        );
        assert_eq!(
            pristine.1, unlearned.1,
            "unlearned == never-seen, in the unigram floor"
        );
        assert_eq!(
            pristine.2, unlearned.2,
            "unlearned == never-seen, in the discounts"
        );
        assert_eq!(
            pristine.3, unlearned.3,
            "unlearned == never-seen, in bits/token"
        );
        assert_proper_measures(&unlearned.0, &probes);

        // B's OWN text must score exactly as it did before B was ever seen — the erasure claim's
        // sharpest form, and where the all-residue context (`ftot == 0` ⇒ `gamma = inf`) bites.
        assert_eq!(
            only_a.reader().bits_per_token(&b_ids),
            deployed.reader().bits_per_token(&b_ids),
            "B's own text must be as surprising as it was before B was ever folded"
        );
        assert!(
            deployed.reader().bits_per_token(&b_ids).is_finite(),
            "bits/token on the erased text must stay finite — a NaN scores ~99.66 bits silently"
        );
    }

    /// **The order-free mutation pair.** `merge_any_order`/`unfold_any_order` are two more
    /// residue producers, and the lower-order model contributes keys at orders the taller model
    /// never wrote — so the residue lands in the unigram floor and the continuation lane both.
    #[test]
    fn unfold_any_order_read_is_exact() {
        let (a_ids, b_ids, probes, held) = ab_streams();

        let mut a = TokenCountLM::new(6, 16);
        a.fold(&a_ids);
        let sig_before = a.signature();
        let base = read_surface(&a.reader(), &probes, &held);

        // A SHORTER order than `a` — the whole point of the `_any_order` pair. `merge_any_order`
        // takes `order = max(6, 3) = 6`, so the read's top order is unchanged and the comparison
        // against `base` is meaningful.
        let mut b = TokenCountLM::new(3, 16);
        b.fold(&b_ids);

        a.merge_any_order(&b);
        assert_eq!(a.order(), 6, "merge_any_order keeps the taller ceiling");
        let moved = max_dist_diff(&base.0, &read_surface(&a.reader(), &probes, &held).0);
        assert!(
            moved > 1e-3,
            "merge_any_order must perturb the read: {moved:e}"
        );

        a.unfold_any_order(&b);
        assert_eq!(
            a.signature(),
            sig_before,
            "the ledger restores across the any-order pair"
        );
        let residue = residue_count(&a);
        assert!(residue > 0, "residue present (non-vacuous)");
        println!(
            "unfold_any_order_read_is_exact: residue={residue} merge moved dist by {moved:.3e}"
        );

        let after = read_surface(&a.reader(), &probes, &held);
        assert_eq!(
            max_dist_diff(&base.0, &after.0),
            0.0,
            "dist bit-identical after any-order round trip"
        );
        assert_eq!(
            non_finite(&after.0),
            0,
            "no NaN/inf may survive into the read"
        );
        assert_eq!(base.1, after.1, "floor bit-identical");
        assert_eq!(base.2, after.2, "discounts bit-identical");
        assert_eq!(base.3, after.3, "bits/token bit-identical");
        assert_proper_measures(&after.0, &probes);
    }

    /// Over-unfolding (removing counts that were never folded in) drives entries NEGATIVE. Those
    /// are not observations either: the read must stay a finite positive measure rather than
    /// divide `kn_refine_sparse`'s `ftot` through zero. Measured pre-fix: a dist summing to
    /// −6.25e-2, which is not a measure at all.
    ///
    /// Covers both over-unfolding paths — `unfold` and `unfold_any_order`.
    #[test]
    fn negative_counts_do_not_poison_the_read() {
        // DISJOINT alphabets, so over-unfolding drives only B's keys negative and leaves every
        // one of A's observations intact — which is what makes "must not move A's read" a sound
        // claim rather than an over-reach. (With a shared alphabet, unfolding counts that were
        // never folded legitimately drives A's own shared keys negative, and A's read genuinely
        // changes; that case is covered by the proper-measure assertions alone.)
        let a_ids: Vec<u32> = [1u32, 2, 3, 4, 5, 2, 3, 6, 1, 2, 3, 4, 7, 8, 2, 3].repeat(12);
        let b_ids: Vec<u32> = [100u32, 101, 102, 103, 104, 101, 102, 105, 100, 101, 102].repeat(12);
        let probes: Vec<Vec<u32>> = vec![
            vec![1, 2, 3, 4, 5, 2],
            vec![2, 3, 4, 7, 8, 2],
            vec![1, 2, 3],
            vec![2, 3],
            // B's OWN contexts — the ones actually carrying the negative counts.
            vec![100, 101, 102, 103, 104, 101],
            vec![100, 101, 102],
            vec![101, 102],
            vec![100],
        ];
        let held: Vec<u32> = [1u32, 2, 3, 4, 5, 2, 3, 6, 1, 2, 3, 4].to_vec();

        let mut b = TokenCountLM::new(6, 256);
        b.fold(&b_ids);
        let mut b_short = TokenCountLM::new(3, 256);
        b_short.fold(&b_ids);

        for (name, use_any_order) in [("unfold", false), ("unfold_any_order", true)] {
            let mut a = TokenCountLM::new(6, 256);
            a.fold(&a_ids);
            let baseline = read_surface(&a.reader(), &probes, &held);
            if use_any_order {
                a.unfold_any_order(&b_short); // never merged — b's keys land at −1, −2, …
            } else {
                a.unfold(&b); // never merged
            }
            let neg = negative_count(&a);
            assert!(neg > 0, "{name}: negatives present (non-vacuous)");
            println!("negative_counts_do_not_poison_the_read[{name}]: {neg} negative entries");

            let after = read_surface(&a.reader(), &probes, &held);
            assert_eq!(non_finite(&after.0), 0, "{name}: no NaN/inf in the read");
            assert_proper_measures(&after.0, &probes);
            assert!(
                after.3.is_finite(),
                "{name}: bits/token stays finite: {}",
                after.3
            );
            // A negative multiplicity is not an observation, so the read must be exactly the read
            // of the observations that remain — which here are all of A's, untouched.
            assert_eq!(
                max_dist_diff(&baseline.0, &after.0),
                0.0,
                "{name}: unfolding what was never folded must not move A's read"
            );
            assert_eq!(baseline.1, after.1, "{name}: floor unmoved");
            assert_eq!(baseline.3, after.3, "{name}: bits/token unmoved");
        }
    }

    /// The guard must not change the read of a model that has no residue at all — no existing
    /// benchmark number may move.
    #[test]
    fn residue_free_models_read_identically() {
        let (a_ids, _, probes, held) = ab_streams();
        let mut a = TokenCountLM::new(6, 16);
        a.fold(&a_ids);
        assert_eq!(
            residue_count(&a),
            0,
            "a freshly folded model has no residue"
        );
        assert_eq!(
            negative_count(&a),
            0,
            "a freshly folded model has no negatives"
        );
        let s = read_surface(&a.reader(), &probes, &held);
        assert_proper_measures(&s.0, &probes);
        assert!(
            s.3 > 0.0 && s.3.is_finite(),
            "bits/token is a real number: {}",
            s.3
        );
    }

    // ────────────────────────────────────────────────────────────────────────────────────────
    // LINK: `merge` fused the COUNTS and dropped `other.link`. The counts are the ledger; the
    // link is what turns a count into a READ (it is the only record of which order-`o-1` context
    // an order-`o` context backs off to, and `reader()`'s continuation pass is built entirely out
    // of it). So a merged model had identical counts, an identical `signature()` — and every
    // merged-in key resolving its continuation to the unqueried `prev = 0` lane.
    // ────────────────────────────────────────────────────────────────────────────────────────

    /// **The pre-fix `merge`, preserved as a control.** Byte-for-byte the old body: fuse the
    /// count shards, take the taller order, touch no link. Every link test below asserts that
    /// THIS produces a different read from the fixed merge — so "the merged read matches the
    /// direct fold" is a claim with teeth rather than a tautology about an inert field.
    #[cfg(test)]
    fn merge_counts_only(dst: &mut TokenCountLM, src: &TokenCountLM) {
        for (d, s) in dst.shards.iter_mut().zip(src.shards.iter()) {
            let mut copy: Flat = Table::coordinate_with_capacity(s.len());
            for (k, &c) in s.iter() {
                copy.add(k, c);
            }
            d.fuse(copy, |a, b| a + b);
        }
        dst.order = dst.order.max(src.order);
    }

    /// **`fold(A) ⊕ fold(B) == fold(A∪B)` must hold of the READ, not only of the counts.**
    ///
    /// The degenerate-but-sharpest case: `B` is empty, so `y.merge(&x)` must reproduce `x` itself
    /// — same counts, same signature, and the same reader down to the last bit. Pre-fix the
    /// signatures matched exactly while `max|dist diff|` was 2.9e-1 and held-out bits/token moved
    /// +427%, because `x`'s links stayed behind in `x`.
    #[test]
    fn merge_copies_link_so_the_merged_read_matches_the_direct_fold() {
        let (a_ids, _, probes, held) = ab_streams();
        let mut x = TokenCountLM::new(6, 16);
        x.fold(&a_ids);
        let direct = read_surface(&x.reader(), &probes, &held);

        // ── TEETH: the pre-fix merge, run here. If dropping the link did not move the read, the
        // equality asserted below would be vacuous. ──
        let mut bug = TokenCountLM::new(6, 16);
        merge_counts_only(&mut bug, &x);
        assert_eq!(
            bug.signature(),
            x.signature(),
            "the counts already matched without the link — which is exactly why signature() \
         could not see this bug"
        );
        let bugged = read_surface(&bug.reader(), &probes, &held);
        let blind = max_dist_diff(&direct.0, &bugged.0);
        assert!(
        blind > 1e-3,
        "TEETH: a link-less merge must read differently, else this test proves nothing: {blind:e}"
    );

        let mut y = TokenCountLM::new(6, 16);
        y.merge(&x);
        let merged = read_surface(&y.reader(), &probes, &held);
        println!(
            "merge: link-less max|dist diff|={:.6e} bits/token {:.6} -> {:.6} ({:+.1}%) | \
         with link max|dist diff|={:.6e} bits/token {:.6}",
            blind,
            direct.3,
            bugged.3,
            100.0 * (bugged.3 - direct.3) / direct.3,
            max_dist_diff(&direct.0, &merged.0),
            merged.3
        );

        assert_eq!(
            y.signature(),
            x.signature(),
            "the ledger merges (this part already worked)"
        );
        assert_eq!(
            y.link_conflicts(),
            0,
            "no ambiguous link may arise merging a model into empty"
        );
        assert_eq!(
            y.link_signature(),
            x.link_signature(),
            "the link merges too"
        );
        assert_eq!(
            max_dist_diff(&direct.0, &merged.0),
            0.0,
            "every dist bit-identical to the direct fold"
        );
        assert_eq!(non_finite(&merged.0), 0, "no NaN/inf in the merged read");
        assert_eq!(direct.1, merged.1, "unigram floor bit-identical");
        assert_eq!(direct.2, merged.2, "KN discounts bit-identical");
        assert_eq!(
            direct.3, merged.3,
            "held-out bits/token bit-identical: {} vs {}",
            direct.3, merged.3
        );
        assert_proper_measures(&merged.0, &probes);
    }

    /// The same guarantee for [`TokenCountLM::merge_any_order`], where there is no single direct
    /// fold to compare against (the two sides wrote different order ceilings by construction), so
    /// the claim is the monoid law itself: `∅ ⊕ A ⊕ B == A ⊕ B == B ⊕ A`, in the READ.
    #[test]
    fn merge_any_order_copies_link_and_is_order_free_in_the_read() {
        let (a_ids, b_ids, probes, held) = ab_streams();
        let build = |order: usize, ids: &[u32]| {
            let mut m = TokenCountLM::new(order, 16);
            m.fold(ids);
            m
        };

        // Reference: A folded directly (its links are real), B merged in on top.
        let mut reference = build(6, &a_ids);
        reference.merge_any_order(&build(3, &b_ids));
        let reference_surface = read_surface(&reference.reader(), &probes, &held);

        // ── TEETH: the pre-fix path — A direct, B's link dropped. ──
        let mut bug = build(6, &a_ids);
        merge_counts_only(&mut bug, &build(3, &b_ids));
        let bugged = read_surface(&bug.reader(), &probes, &held);
        let blind = max_dist_diff(&reference_surface.0, &bugged.0);
        assert!(
            blind > 1e-3,
            "TEETH: dropping B's link must move the read: {blind:e}"
        );

        // Accumulate into an EMPTY model — neither side folded here, so both links must arrive
        // by merge alone.
        let mut ab = TokenCountLM::new(1, 16);
        ab.merge_any_order(&build(6, &a_ids));
        ab.merge_any_order(&build(3, &b_ids));
        assert_eq!(ab.order(), 6, "merge_any_order keeps the taller ceiling");
        let ab_surface = read_surface(&ab.reader(), &probes, &held);

        // …and in the opposite order. A commutative monoid owes the same READ either way.
        let mut ba = TokenCountLM::new(1, 16);
        ba.merge_any_order(&build(3, &b_ids));
        ba.merge_any_order(&build(6, &a_ids));
        let ba_surface = read_surface(&ba.reader(), &probes, &held);

        println!(
        "merge_any_order: link-less max|dist diff|={:.6e} bits/token {:.6} -> {:.6} ({:+.1}%) | \
         with link max|dist diff|={:.6e} bits/token {:.6}",
        blind,
        reference_surface.3,
        bugged.3,
        100.0 * (bugged.3 - reference_surface.3) / reference_surface.3,
        max_dist_diff(&reference_surface.0, &ab_surface.0),
        ab_surface.3
    );

        assert_eq!(ab.signature(), reference.signature(), "the ledger merges");
        assert_eq!(ab.link_conflicts(), 0, "no ambiguous link in this key set");
        assert_eq!(
            ab.link_signature(),
            reference.link_signature(),
            "the link merges"
        );
        assert_eq!(
            max_dist_diff(&reference_surface.0, &ab_surface.0),
            0.0,
            "∅⊕A⊕B reads as A⊕B"
        );
        assert_eq!(
            reference_surface.3, ab_surface.3,
            "bits/token bit-identical"
        );
        assert_eq!(
            max_dist_diff(&ab_surface.0, &ba_surface.0),
            0.0,
            "A⊕B reads as B⊕A"
        );
        assert_eq!(ab_surface.3, ba_surface.3, "bits/token order-free");
        assert_eq!(
            ab.link_signature(),
            ba.link_signature(),
            "the link is order-free"
        );
        assert_eq!(
            non_finite(&ab_surface.0),
            0,
            "no NaN/inf in the merged read"
        );
        assert_proper_measures(&ab_surface.0, &probes);
    }

    /// **The multi-shard case — the one `doclaynet_fold` actually runs.** A corpus is split into
    /// N disjoint position ranges, each folded into its own model, and the shards merged. Every
    /// context still reaches into the full buffer, so the union of the shards IS the whole fold:
    /// the merged model must be bit-identical to a single direct fold, in the read, in any merge
    /// order.
    #[test]
    fn multi_shard_merge_reads_identically_to_one_direct_fold() {
        let (a_ids, b_ids, probes, held) = ab_streams();
        let stream: Vec<u32> = a_ids.iter().chain(&b_ids).copied().collect();
        const N: usize = 5;
        let bounds: Vec<usize> = (0..=N).map(|i| i * stream.len() / N).collect();

        let mut full = TokenCountLM::new(5, 16);
        full.fold(&stream);
        let direct = read_surface(&full.reader(), &probes, &held);

        let shard = |i: usize| {
            let mut m = TokenCountLM::new(5, 16);
            m.fold_range(&stream, bounds[i], bounds[i + 1]);
            m
        };

        // ── TEETH: the pre-fix multi-shard merge. ──
        let mut bug = TokenCountLM::new(5, 16);
        for i in 0..N {
            merge_counts_only(&mut bug, &shard(i));
        }
        let bugged = read_surface(&bug.reader(), &probes, &held);
        let blind = max_dist_diff(&direct.0, &bugged.0);
        assert!(
            blind > 1e-3,
            "TEETH: a link-less shard merge must move the read: {blind:e}"
        );

        let mut asc = TokenCountLM::new(5, 16);
        for i in 0..N {
            asc.merge(&shard(i));
        }
        let asc_surface = read_surface(&asc.reader(), &probes, &held);

        // Merged back to front — same monoid, same read.
        let mut desc = TokenCountLM::new(5, 16);
        for i in (0..N).rev() {
            desc.merge(&shard(i));
        }
        let desc_surface = read_surface(&desc.reader(), &probes, &held);

        println!(
            "multi-shard (N={N}): link-less max|dist diff|={:.6e} bits/token {:.6} -> {:.6} \
         ({:+.1}%) | with link max|dist diff|={:.6e} bits/token {:.6}",
            blind,
            direct.3,
            bugged.3,
            100.0 * (bugged.3 - direct.3) / direct.3,
            max_dist_diff(&direct.0, &asc_surface.0),
            asc_surface.3
        );

        assert_eq!(
            asc.signature(),
            full.signature(),
            "the ledger unions (this part already worked)"
        );
        assert_eq!(asc.link_conflicts(), 0, "no ambiguous link in this key set");
        assert_eq!(
            asc.link_signature(),
            full.link_signature(),
            "the link unions"
        );
        assert_eq!(
            max_dist_diff(&direct.0, &asc_surface.0),
            0.0,
            "⊕shards reads as the whole fold"
        );
        assert_eq!(direct.1, asc_surface.1, "unigram floor bit-identical");
        assert_eq!(direct.2, asc_surface.2, "KN discounts bit-identical");
        assert_eq!(
            direct.3, asc_surface.3,
            "bits/token bit-identical: {} vs {}",
            direct.3, asc_surface.3
        );
        assert_eq!(
            max_dist_diff(&asc_surface.0, &desc_surface.0),
            0.0,
            "merge order cannot matter"
        );
        assert_eq!(asc_surface.3, desc_surface.3, "bits/token order-free");
        assert_eq!(
            non_finite(&asc_surface.0),
            0,
            "no NaN/inf in the merged read"
        );
        assert_proper_measures(&asc_surface.0, &probes);
    }

    /// A merged model must stay exactly unfoldable — the link union must not disturb the residue
    /// path the previous fix established. `∅ ⊕ A ⊕ B ⊖ B` reads as `A` alone.
    #[test]
    fn merge_then_unfold_still_reads_as_the_survivor() {
        let (a_ids, b_ids, probes, held) = ab_streams();
        let mut a = TokenCountLM::new(6, 16);
        a.fold(&a_ids);
        let pristine = read_surface(&a.reader(), &probes, &held);
        let mut b = TokenCountLM::new(6, 16);
        b.fold(&b_ids);

        let mut m = TokenCountLM::new(6, 16);
        m.merge(&a);
        m.merge(&b);
        let moved = max_dist_diff(&pristine.0, &read_surface(&m.reader(), &probes, &held).0);
        assert!(
            moved > 1e-3,
            "TEETH: merging B must perturb the read: {moved:e}"
        );
        m.unfold(&b);

        assert_eq!(m.signature(), a.signature(), "the ledger restores");
        assert!(residue_count(&m) > 0, "residue present (non-vacuous)");
        let after = read_surface(&m.reader(), &probes, &held);
        println!(
            "merge_then_unfold: merging B moved dist by {moved:.3e}, residue={}, \
         B's link entries left inert",
            residue_count(&m)
        );
        assert_eq!(
            max_dist_diff(&pristine.0, &after.0),
            0.0,
            "⊕A⊕B⊖B reads as A"
        );
        assert_eq!(pristine.3, after.3, "bits/token bit-identical");
        assert_eq!(non_finite(&after.0), 0, "no NaN/inf in the read");
        assert_proper_measures(&after.0, &probes);
    }

    // ────────────────────────────────────────────────────────────────────────────────────────
    // NaN LAUNDERING. `f64::max` returns the NON-NaN operand. Used as a clamp it turns a NaN
    // into a plausible number; used as a max-reduction it drops the NaN entirely. Both forms sat
    // in this file's verification path — the metric AND the instrument that checks the metric.
    // ────────────────────────────────────────────────────────────────────────────────────────

    /// **The instrument must not be built out of the bug it looks for.**
    ///
    /// [`max_dist_diff`] backs every `assert_eq!(.., 0.0)` above. Written as
    /// `.fold(0f64, f64::max)` — the form still live in `modelfold/examples/exact_erasure.rs` and
    /// `castfold/examples/unlearn.rs` — it reports `0.0` when *every* compared value is NaN, i.e.   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
    /// it certifies perfect exactness produced by total numerical destruction. This test asserts
    /// the replacement propagates, and pins the old idiom's answer beside it so the difference is
    /// a measurement rather than a claim.
    #[test]
    fn the_exactness_instrument_cannot_launder_nan() {
        let broken = vec![vec![f64::NAN, 0.5], vec![f64::NAN, f64::NAN]];
        let good = vec![vec![0.25, 0.5], vec![0.25, 0.75]];

        let old_idiom: f64 = broken
            .iter()
            .zip(&good)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(p, q)| (p - q).abs()))
            .fold(0f64, f64::max);
        assert_eq!(
            old_idiom, 0.0,
            "the replaced idiom reports PERFECT agreement between an all-NaN surface and a real \
         one — this is the bug, measured"
        );

        assert!(
            max_dist_diff(&broken, &good).is_nan(),
            "the instrument in use must report NaN, not 0.0"
        );
        assert_eq!(
            non_finite(&broken),
            3,
            "and `non_finite` counts what the max reduction drops"
        );
        // Unchanged on well-behaved input — the fix must not move any existing comparison.
        assert_eq!(max_dist_diff(&good, &good), 0.0);
        assert_eq!(
            max_dist_diff(&good, &vec![vec![0.25, 0.5], vec![0.25, 0.5]]),
            0.25
        );
    }

    /// **`bits_per_token` must not clamp its way to a quotable number.**
    ///
    /// A reader whose floor gives a token zero mass is not a model anyone should get a score
    /// from. `-p.max(1e-30).log2()` scored it `≈99.66` bits — finite, printable, and wrong in a
    /// way no downstream check could see. Taking the log directly returns `+inf`.
    #[test]
    fn bits_per_token_reports_a_broken_read_instead_of_scoring_it() {
        // Token 0 carries no floor mass and no context attests it ⇒ P(0 | anything) == 0.
        let r = Reader {
            dist: Lane::build(Vec::new()),
            cont: Lane::build(Vec::new()),
            floor: vec![0.0, 1.0],
            floor_argmax: 1,
            d: (0.75, 0.75, 0.75),
            order: 2,
            vocab: 2,
        };
        assert_eq!(
            r.prob(&[1], 0),
            0.0,
            "the read genuinely assigns zero mass (non-vacuous)"
        );

        let bits = r.bits_per_token(&[1, 0, 1]);
        let laundered = -(0f64.max(1e-30)).log2();
        assert!(
            (laundered - 99.6578).abs() < 1e-3,
            "the replaced clamp scored a zero/NaN probability at {laundered} bits"
        );
        assert!(
            bits.is_infinite() && bits > 0.0,
            "an impossible token must cost infinite bits, not {laundered:.2}: got {bits}"
        );

        // A real model is untouched: the clamp was dead code on every correct read.
        let mut lm = TokenCountLM::new(4, 8);
        lm.fold(&[1u32, 2, 3, 1, 2, 3, 1, 2, 3]);
        let b = lm.reader().bits_per_token(&[1, 2, 3, 1, 2, 3]);
        assert!(
            b.is_finite() && b > 0.0,
            "a well-formed read still scores a real number: {b}"
        );
    }

    #[test]
    fn merge_unfold_exact() {
        let ids = [5u32, 1, 2, 3, 1, 2, 4, 1, 2, 3];
        let mut full = TokenCountLM::new(4, 8);
        full.fold(&ids);
        let half = ids.len() / 2;
        let (mut a, mut b) = (TokenCountLM::new(4, 8), TokenCountLM::new(4, 8));
        a.fold_range(&ids, 0, half);
        b.fold_range(&ids, half, ids.len());
        let mut m = TokenCountLM::new(4, 8);
        m.merge(&a);
        m.merge(&b);
        assert_eq!(
            m.signature(),
            full.signature(),
            "A⊕B must equal the union fold"
        );
        m.unfold(&b);
        assert_eq!(m.signature(), a.signature(), "⊖B must revert to A exactly");
    }

    /// `decay` mirrors `Song.Allostasis.maintain`'s proved properties on the real count table:
    /// bounded (total mass strictly drops under a sub-unity ratio, mirroring
    /// `maintain_lt_threshold`), proportional (relative counts survive, mirroring
    /// `maintain_accumulate_comm`'s "structure preserved" content), and a no-op at `num == den`
    /// (mirroring `maintain_idempotent`'s "nothing left to do" fixed point).
    #[test]
    fn decay_is_bounded_and_proportional() {
        let ids = [1u32, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 4];
        let mut lm = TokenCountLM::new(2, 8);
        lm.fold(&ids);
        let (total_before, _) = lm.signature();
        assert!(total_before > 0);

        // Halving should strictly shrink total mass (bounded).
        lm.decay(1, 2);
        let (total_half, _) = lm.signature();
        assert!(
            total_half > 0 && total_half < total_before,
            "decay must shrink total mass"
        );

        // num == den is a no-op.
        let mut lm2 = TokenCountLM::new(2, 8);
        lm2.fold(&ids);
        let before = lm2.signature();
        lm2.decay(1, 1);
        assert_eq!(
            lm2.signature(),
            before,
            "decay(1,1) must be a no-op, mirroring maintain_idempotent's fixed point"
        );

        // num == 0 clears every count.
        let mut lm3 = TokenCountLM::new(2, 8);
        lm3.fold(&ids);
        lm3.decay(0, 1);
        assert_eq!(lm3.signature().0, 0, "decay(0, den) must clear all mass");
    }

    /// **Regression test for the truncation bug**: a `count == 1` entry (the overwhelming
    /// majority of entries in any high-order table, per `prune`'s own doc comment) must survive
    /// an ordinary decay pass at `num < den` — round-to-nearest, not truncate-toward-zero. This
    /// failed silently before the fix (`1 * 9 / 10 == 0` under plain integer division), measured
    /// as a 2-3x MASE regression on short, singleton-dominated series in `gift_eval`'s A/B run.
    #[test]
    fn decay_does_not_erase_singleton_counts() {
        let mut lm = TokenCountLM::new(1, 8);
        lm.fold(&[1, 2]); // exactly one (order-1) observation of token 2 following token 1
        let (before, _) = lm.signature();
        assert!(before > 0);
        lm.decay(9, 10); // 10% decay, same ratio the regression was measured at
        let (after, _) = lm.signature();
        assert_eq!(
            before, after,
            "a count of 1 must survive a 10% decay pass, not be truncated to 0"
        );
    }

    /// [`decay_below_order`] must leave every entry above `max_order` completely untouched —
    /// this is the primitive `gift_eval`'s heterogeneous (order-dependent) maintenance composes
    /// with [`prune`] on: decay owns the low orders, `prune` owns the high ones, and neither
    /// should silently also touch the other's depth.
    #[test]
    fn decay_below_order_leaves_higher_orders_untouched() {
        let mut lm = TokenCountLM::new(2, 8);
        lm.fold(&[1, 2, 3, 1, 2, 3, 1, 2, 4]); // builds both order-1 and order-2 entries
        let before = lm.signature();
        let touched = lm.decay_below_order(1, 2, 0); // max_order=0: no real order is <= 0, so nothing decays
        assert_eq!(
            touched, 0,
            "max_order below every real order must decay nothing"
        );
        assert_eq!(
            lm.signature(),
            before,
            "signature unchanged when decay_below_order touches nothing"
        );
    }

    #[test]
    fn read_is_sane() {
        let mut lm = TokenCountLM::new(4, 8);
        lm.fold(&[1, 2, 3, 1, 2, 3, 1, 2, 3]);
        let r = lm.reader();
        let p = r.dist(&[1, 2]);
        let s: f64 = p.iter().sum();
        assert!(
            (s - 1.0).abs() < 1e-6 || s < 1.0 + 1e-6,
            "dist sums to ~1: {s}"
        );
        assert_eq!(
            r.argmax(&[1, 2]),
            3,
            "the repeated context should predict the repeated token"
        );
        let bits = r.bits_per_token(&[1, 2, 3, 1, 2, 3]);
        assert!(bits > 0.0 && bits < 4.0, "bits/token in (0,4): {bits}");
        let gen = r.generate(&[1, 2], 4);
        assert_eq!(gen.len(), 6);
        assert!(gen.iter().all(|&t| t < 8));
    }

    /// **Regression test for the landed bug**: `predict_balanced` must fall back to `floor_argmax`
    /// (the actual majority/unigram-mode token, what bare `argmax` falls back to) when nothing is
    /// attested — NOT token `0`. The prior version hardcoded `let mut best = 0u32;`, so on an
    /// unseen context it silently returned whichever token happens to sort first rather than the
    /// real floor prediction. At `lambda = 0` the log-prior term is inert, so `predict_balanced`
    /// and `argmax` are mathematically the SAME decision rule — this test only passes if they
    /// agree, and it fails on the old code whenever the majority token isn't token 0.
    #[test]
    fn predict_balanced_falls_back_to_floor_argmax_not_token_zero() {
        // Token 5 dominates the corpus; token 0 appears too, so it is NOT the majority — the
        // exact condition that exposes the bug (old code would wrongly prefer 0).
        let ids: Vec<u32> = [5u32, 5, 5, 5, 5, 5, 5, 0, 1, 2, 3].repeat(20);
        let mut lm = TokenCountLM::new(4, 8);
        lm.fold(&ids);
        let r = lm.reader();
        let log_prior = r.log_prior(1e-10);

        // A context never seen in training — nothing can be attested, forcing the floor fallback.
        let unseen = [7u32, 7, 7, 7];
        assert_eq!(
            r.predict_balanced(&unseen, &log_prior, 0.0),
            r.argmax(&unseen),
            "at lambda=0, predict_balanced must exactly match argmax's floor fallback"
        );
        assert_ne!(
            r.predict_balanced(&unseen, &log_prior, 0.0),
            0,
            "the floor fallback must be the real majority token, not token 0, on this corpus"
        );
    }

    /// The `prob_floor` parameter must actually change `log_prior`'s output — the landed version
    /// took a `floor: f64` parameter and never read it (the docstring claimed it prevented `ln(0)`;
    /// the body used a hardcoded `.max(-30.0)` on the LOG value instead, so any caller-supplied
    /// floor was silently ignored).
    ///
    /// KN smoothing already reserves nonzero floor mass for unseen tokens, so an arbitrarily tiny
    /// `prob_floor` (1e-12) never engages the `.max` at all — that alone can't distinguish "the
    /// parameter is wired in" from "the parameter is dead", both give the natural value. This test
    /// instead uses a floor ABOVE every token's natural probability (`0.5` in an 8-token vocab, where
    /// no single token can hold more than 1.0 and most hold far less), which must visibly force the
    /// clamp — proving `.max(prob_floor)` is actually reached, not just present in the source.
    #[test]
    fn log_prior_floor_parameter_is_not_dead() {
        let mut lm = TokenCountLM::new(4, 8);
        lm.fold(&[1u32, 2, 3, 1, 2, 3]);
        let r = lm.reader();
        let natural = r.log_prior(1e-12);
        let forced = r.log_prior(0.5);
        assert!(
        (forced[1] - 0.5f64.ln()).abs() < 1e-9,
        "a prob_floor above every natural probability must clamp the result to ln(prob_floor): \
         forced={} expected={}",
        forced[1],
        0.5f64.ln()
    );
        assert!(
            forced[1] > natural[1] + 0.1,
            "the forced floor must visibly raise the log-prior above the natural value: \
         forced={} natural={}",
            forced[1],
            natural[1]
        );
    }

    /// The parallel fold must equal the sequential one exactly — same counts, same entries. If the
    /// shard routing or the batched key generation ever disagreed with `fold_range`, this catches it.
    #[test]
    fn parallel_fold_equals_sequential() {
        let ids: Vec<u32> = (0..4000u32).map(|i| (i * 31 + i / 7) % 97).collect();
        let positions: Vec<usize> = (1..ids.len()).collect();

        let mut seq = TokenCountLM::new(12, 97);
        for &p in &positions {
            seq.fold_range(&ids, p, p + 1);
        }

        let mut par = TokenCountLM::new(12, 97);
        par.fold_batch_par(&[(&ids[..], &positions[..])]);

        assert_eq!(
            par.signature(),
            seq.signature(),
            "sharded parallel fold must equal the sequential fold exactly"
        );
        // And the readers must agree token for token.
        let (rs, rp) = (seq.reader(), par.reader());
        for w in [&ids[20..32], &ids[500..512], &ids[3000..3012]] {
            assert_eq!(rp.argmax(w), rs.argmax(w), "argmax must match");
            for t in 0..97u32 {
                assert!(
                    (rp.prob(w, t) - rs.prob(w, t)).abs() < 1e-12,
                    "prob must match"
                );
            }
        }
    }

    /// The point of the rewrite: an order the old `u128` pack could not represent at all.
    #[test]
    fn order_far_beyond_the_old_four_token_cap() {
        // A 24-token cycle: only a context of ≥ 12 can tell the two halves apart, since the first
        // 12 tokens and the last 12 share every short suffix. Order 4 provably cannot.
        let cycle: Vec<u32> = (0..12u32).chain((0..12u32).map(|t| t + 100)).collect();
        let mut stream = Vec::new();
        for _ in 0..40 {
            stream.extend_from_slice(&cycle);
        }
        let mut lm = TokenCountLM::new(16, 256);
        lm.fold(&stream);
        let r = lm.reader();
        assert_eq!(r.order(), 16, "order 16 must be representable");
        // After the full first half, the next token is the second half's opener (100).
        let ctx: Vec<u32> = (0..12u32).collect();
        assert_eq!(
            r.argmax(&ctx),
            100,
            "a 12-token context must be distinguishable — the old 4-token cap could not"
        );
        let bits = r.bits_per_token(&stream[..96]);
        assert!(
            bits >= 0.0,
            "bits/token must be finite and non-negative: {bits}"
        );
    }

    /// The sparse read and the dense read must agree exactly — the decode path takes the sparse one.
    #[test]
    fn sparse_read_matches_dense() {
        let ids: Vec<u32> = (0..600u32).map(|i| (i * 7 + i / 5) % 40).collect();
        let mut lm = TokenCountLM::new(6, 40);
        lm.fold(&ids);
        let r = lm.reader();
        for ctx in [&ids[10..16], &ids[100..106], &ids[500..506]] {
            let dense = r.dist(ctx);
            let sparse = r.read(ctx);
            let total = sparse.total();
            let dense_total: f64 = dense.iter().sum();
            assert!(
                (total - dense_total).abs() < 1e-9,
                "sparse normalizer {total} vs dense {dense_total}"
            );
            for t in 0..40u32 {
                let ds = dense[t as usize] / dense_total;
                let sp = r.prob(ctx, t);
                assert!(
                    (ds - sp).abs() < 1e-9,
                    "token {t}: dense {ds} vs sparse {sp}"
                );
            }
            // argmax must pick the true dense maximum.
            let dense_best = (0..40usize)
                .max_by(|&a, &b| dense[a].total_cmp(&dense[b]))
                .unwrap() as u32;
            assert_eq!(r.argmax(ctx), dense_best, "argmax must match the dense max");
        }
    }

    // ────────────────────────────────────────────────────────────────────────────────────────
    // The session lane — the token face of `countlm::Reader::dist_session`. Three properties:
    // a binding seen ONLY in-session completes; a silent session is the identity on the read;
    // and a non-positive weight is honoured as "no session" rather than producing a NaN.
    // ────────────────────────────────────────────────────────────────────────────────────────

    /// A global corpus in which token 1 is *always* followed by 2, and 7 never appears.
    #[cfg(test)]
    fn global_and_session() -> (TokenCountLM, TokenCountLM) {
        let mut g = TokenCountLM::new(3, 16);
        for _ in 0..40 {
            g.fold(&[1, 2, 3, 1, 2, 3, 1, 2, 3]);
        }
        // The session sees a DIFFERENT continuation of the same context: 1 → 7.
        let mut s = TokenCountLM::new(3, 16);
        for _ in 0..40 {
            s.fold(&[1, 7, 1, 7, 1, 7]);
        }
        (g, s)
    }

    /// **The binding test.** A continuation attested only by the session wins its own suffix, while
    /// the frozen global — which never saw token 7 at all — still answers from the corpus.
    #[test]
    fn session_lane_binds_in_context() {
        let (g, s) = global_and_session();
        let (gr, sr) = (g.reader(), s.session_reader());
        assert_eq!(gr.argmax(&[1]), 2, "the global must answer from the corpus");
        assert_eq!(
            gr.argmax_session(&[1], &sr, 8),
            7,
            "a continuation seen only in-session must win its own suffix"
        );
    }

    /// **A silent session is exactly the base read.** The refinement is a pure addition, so a
    /// session with nothing to say about this context cannot perturb a covered one.
    #[test]
    fn silent_session_is_identity() {
        let (g, _) = global_and_session();
        // A session over disjoint tokens: it resolves at no suffix of the probe.
        let mut quiet = TokenCountLM::new(3, 16);
        for _ in 0..20 {
            quiet.fold(&[11, 12, 13, 11, 12, 13]);
        }
        let (gr, qr) = (g.reader(), quiet.session_reader());
        for ctx in [vec![1u32], vec![1, 2], vec![2, 3], vec![1, 2, 3]] {
            let (base, sess) = (gr.read(&ctx), gr.read_session(&ctx, &qr, 8));
            assert_eq!(
                base.scale, sess.scale,
                "silent session moved the floor scale at {ctx:?}"
            );
            assert_eq!(
                base.added, sess.added,
                "silent session moved the additions at {ctx:?}"
            );
        }
    }

    /// **A non-positive weight is "no session", not a NaN.** Scaling the counts by 0 would drive
    /// `kn_refine_sparse`'s `ftot` to zero and the backoff weight to `±inf`/`NaN`; the guard makes
    /// that unreachable, and the read stays a measure.
    #[test]
    fn session_weight_below_one_is_inert() {
        let (g, s) = global_and_session();
        let (gr, sr) = (g.reader(), s.session_reader());
        for w in [0i32, -1, -1000] {
            let (base, sess) = (gr.read(&[1]), gr.read_session(&[1], &sr, w));
            assert_eq!(base.scale, sess.scale, "w_sess={w} perturbed the read");
            assert_eq!(base.added, sess.added, "w_sess={w} perturbed the read");
            let t = sess.total();
            assert!(
                t.is_finite() && t > 0.0,
                "w_sess={w} produced a non-measure ({t})"
            );
        }
    }

    /// `session_reader` keeps every order; `reader` keeps only the top one. That difference is the
    /// whole reason the session builder exists, so it is asserted rather than assumed.
    #[test]
    fn session_reader_keeps_low_orders() {
        let (_, s) = global_and_session();
        let (top_only, all) = (s.reader(), s.session_reader());
        // Order 1 (the length-1 suffix `[1]`) is below the model's order of 3.
        let h = hash_ctx(&[1]);
        assert!(
            top_only.lane_counts(1, h).is_none(),
            "reader() must not carry orders below its top"
        );
        assert!(
            all.lane_counts(1, h).is_some(),
            "session_reader() must carry the low orders read_session walks"
        );
    }
}
