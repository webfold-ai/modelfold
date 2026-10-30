//! `CountLM` — the fold-model: a byte language model whose entire state IS a [`hashtrinity::Table`].
//!
//! The Table's CPU face is a hashmap; its GPU face (`crate::gpu`) is quantized compute; this is its
//! **learning** face. Training is the count/accumulate merge over the suffix filtration (one pass,
//! `+`, no SGD, no backprop); the read is modified Kneser–Ney with continuation counts (KNx), whose
//! discounts are read off the table's own count-of-counts (zero tuned parameters). Because the
//! counts form a group over ℤ, [`CountLM::merge`] is exact and order-free and [`CountLM::unfold`] is
//! exact unlearning — the thing a gradient-trained model cannot do.
//!
//! Port of `sanguine proof/Runtime/Model.lean` (the `(B,U)` ledger); the KNx read at 18 MB beats a
//! 1.71M-param torch Transformer on bits/byte, top-1, and train speed (`MODEL_MEASUREMENTS.md §1`).
//!
//! Two responsibilities, two types (SOLID): [`CountLM`] is the mutable fold state (accumulate /
//! merge / unfold); [`Reader`] is the frozen read (the KN inference), built once by
//! [`CountLM::reader`]. `order` is the only knob (KISS).
//!
//! ```no_run
//! use modelfold::CountLM;
//! let mut lm = CountLM::new(8);
//! lm.fold(b"the quick brown fox ...");   // train = the Table's accumulate merge
//! let r = lm.reader();                    // freeze → the Kneser-Ney read
//! let _bpb = r.bits_per_byte(b"held out text");
//! let _next = r.generate(b"the ", 32);    // the spinor loop, O(order)/byte
//! ```

#[cfg(feature = "codec")]
use crate::integrity::Integrity;
use hashtrinity::Table;

/// The flat count state: `(order, packed-context, byte) → occurrence count`. The suffix filtration
/// as one Table; the fold is [`Table::add`] on the `Copy` key (foldhash, no `String`, no per-token
/// allocation — the primitive used as the fast counter).
type Flat = Table<(u8, u64, u16), i64>;

/// Pack ≤8 context bytes into a u64, oldest byte highest (so dropping the oldest = masking the high
/// byte → the order-(o−1) continuation context).
///
/// **Order is NOT bounded by 8.** For a context of ≤8 bytes the pack is LOSSLESS (a bijection
/// into the u64 — exact, zero collisions, and `drop_oldest` masks the high byte for the KN
/// continuation trick). Above 8 it is a rolling FNV hash of the whole window — the same key the
/// hashtrinity Table is built to carry, so the context reaches as far as you want (chunk to
/// tokens and each unit is a word; the "8" was only ever the lossless-pack ceiling, not the
/// architecture). Low orders stay lossless (where collisions would hurt); the long lanes are
/// exact-match-or-back-off (a seen long context fires, else the KN base carries it).
#[inline]
fn pack(ctx: &[u8]) -> u64 {
    if ctx.len() <= 8 {
        ctx.iter().fold(0u64, |p, &b| (p << 8) | b as u64) // lossless bijection
    } else {
        ctx.iter().fold(0xcbf29ce484222325u64, |h, &b| {
            (h ^ b as u64).wrapping_mul(0x100000001b3)
        })
    }
}

/// Expose `pack` for the streaming scorer in `evolve` (builds the held-out context index).
#[inline]
pub(crate) fn pack_ctx(ctx: &[u8]) -> u64 {
    pack(ctx)
}

/// The identity canonicalizer — `g = id`, recovering the literal `pack`.
pub const CANON_IDENTITY: [u8; 256] = {
    let mut c = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        c[i] = i as u8;
        i += 1;
    }
    c
};

/// **The resonance-canonicalized pack** (`UniversalResonance.resonance_canon_absorbed`): key on
/// `pack(g(ctx))`, `g` the canonicalizer `[u8;256]` mapping surface bytes to PIVOT nodes. The
/// theorem `adapt resonanceAlgebra (cs.map g) = adapt (resonanceAlgebra.precompose g) cs` says `g`
/// is *absorbed* into the fold — no extra pass, same O(N·k) time, and ≤ space (many-to-one `g` can
/// only MERGE distinct contexts, never split ⇒ fewer keys). This is the soft-match a transformer's
/// attention does: similar-but-not-identical contexts (`silver/argenti/白銀 → one node`) resolve
/// together, so a NOVEL literal context hits a SEEN canonical one. `g = CANON_IDENTITY` ⇒ `pack`.
#[inline]
fn pack_canon(ctx: &[u8], g: &[u8; 256]) -> u64 {
    if ctx.len() <= 8 {
        ctx.iter()
            .fold(0u64, |p, &b| (p << 8) | g[b as usize] as u64)
    } else {
        ctx.iter().fold(0xcbf29ce484222325u64, |h, &b| {
            (h ^ g[b as usize] as u64).wrapping_mul(0x100000001b3)
        })
    }
}
/// The continuation context (oldest byte dropped) — only used for the KN lanes at order ≤ 8,
/// where `pack` is the lossless bijection and the high-byte mask is exact.
#[inline]
fn drop_oldest(p: u64, o: u8) -> u64 {
    if o <= 1 {
        0
    } else {
        p & ((1u64 << (8 * (o as u32 - 1))) - 1)
    }
}
/// The KN continuation machinery is exact only on the lossless-pack orders (≤ 8); the long
/// lanes above it back off to these.
const KN_MAX: usize = 8;

/// Merge the single `(byte, count)` of `new` into `old` (the sparse per-context accumulate).
fn bump(mut old: Vec<(u16, i32)>, new: Vec<(u16, i32)>) -> Vec<(u16, i32)> {
    for (b, c) in new {
        match old.iter_mut().find(|(bb, _)| *bb == b) {
            Some(e) => e.1 += c,
            None => old.push((b, c)),
        }
    }
    old
}

/// A frozen lane of per-context distributions in **CSR**: every context's `(byte, count)` pairs sit
/// contiguously in one `pairs` array (sorted by byte) and `idx` maps `(order, packed-context)` to a
/// packed `(start, len)`. This replaces `Table<(u8,u64), Vec<(u16,i32)>>`, which paid one heap
/// allocation per context plus doubling slack and a 24-byte `Vec` header per slot.
///
/// The index value is `start << 9 | len` in one `u64` (`len <= 256` needs 9 bits), so offsets are 55
/// bits — no `u32` pair-count ceiling.
#[derive(Clone)]
struct Lane {
    idx: Table<(u8, u64), u64>,
    pairs: Vec<(u16, i32)>,
}

/// One `(order, context, byte, count)` contribution while a [`Lane`] is being sorted into CSR.
#[derive(Clone, Copy)]
struct Tri {
    p: u64,
    c: i32,
    b: u16,
    o: u8,
}

const LANE_LEN_BITS: u32 = 9;

impl Lane {
    /// A lane holding nothing (tests build deliberately gutted readers with it).
    #[cfg(test)]
    fn empty() -> Lane {
        Lane {
            idx: Table::new(),
            pairs: Vec::new(),
        }
    }

    /// Group `tris` by `(order, context)`, merge duplicate `(context, byte)` contributions (the
    /// continuation lane produces them: distinct longer contexts drop to one shorter one) summing in
    /// `i64` and saturating to `i32` once, and flatten. `tris` is consumed and freed before returning.
    fn build(mut tris: Vec<Tri>) -> Lane {
        tris.sort_unstable_by(|a, b| (a.o, a.p, a.b).cmp(&(b.o, b.p, b.b)));
        let mut pairs: Vec<(u16, i32)> = Vec::with_capacity(tris.len());
        let mut idx: Table<(u8, u64), u64> = Table::with_capacity(tris.len() / 2 + 1);
        let mut i = 0usize;
        while i < tris.len() {
            let (o, p) = (tris[i].o, tris[i].p);
            let start = pairs.len() as u64;
            let mut j = i;
            while j < tris.len() && tris[j].o == o && tris[j].p == p {
                let b = tris[j].b;
                let mut c = 0i64;
                while j < tris.len() && tris[j].o == o && tris[j].p == p && tris[j].b == b {
                    c += i64::from(tris[j].c);
                    j += 1;
                }
                pairs.push((
                    b,
                    i32::try_from(c).unwrap_or(if c < 0 { i32::MIN } else { i32::MAX }),
                ));
            }
            let len = pairs.len() as u64 - start;
            idx.put((o, p), (start << LANE_LEN_BITS) | len);
            i = j;
        }
        drop(tris);
        pairs.shrink_to_fit();
        Lane { idx, pairs }
    }

    #[inline]
    fn get(&self, k: &(u8, u64)) -> Option<&[(u16, i32)]> {
        self.idx.get(k).map(|&v| {
            let (s, l) = (
                (v >> LANE_LEN_BITS) as usize,
                (v & ((1u64 << LANE_LEN_BITS) - 1)) as usize,
            );
            &self.pairs[s..s + l]
        })
    }

    fn size_bytes(&self) -> usize {
        self.pairs.len() * std::mem::size_of::<(u16, i32)>()
            + self.idx.len() * (std::mem::size_of::<(u8, u64)>() + 8)
    }
}

/// **The merge as a commutative monoid** — this is the bound `bedrock::runtime::cluster::Cluster::preduce`
/// requires (`M: Sum`), so a distributed fold is `pmap_at(fold shard)` then `preduce(merge)` with
/// nothing new to write. Schedule-freedom is proven on both sides and they are the same fact:
/// `Web.preduce_schedule_free` (the aggregate does not depend on which order nodes respond) is
/// `Song.Evolve.merge_order_free` (the counts are a ℤ-group) read at the cluster.   CITATION-EXEMPT: `Song/Evolve` is on no `song` branch — claim unverified
///
/// The order is taken from the first model; merging mismatched orders panics, as it does in
/// [`CountLM::merge`]. An empty sum is the identity — an empty model at the tested default order 8,
/// which merges into any order-8 accumulation and is the only case where the order is a guess.
impl std::iter::Sum for CountLM {
    fn sum<I: Iterator<Item = CountLM>>(iter: I) -> CountLM {
        let mut it = iter;
        match it.next() {
            Some(mut acc) => {
                for m in it {
                    acc.merge(&m);
                }
                acc
            }
            None => CountLM::new(8),
        }
    }
}

/// The fold-model's mutable training state — the counts, exactly mergeable and unfoldable.
///
/// `Clone` is what lets a `CountLM` be a cluster node state: `bedrock::runtime::cluster::Cluster` requires
/// `S: Clone + Send` for `pmap_at`, and `preduce` maps `&S → M` to sum. The clone is a Table copy,
/// paid once per node per sweep — cheap next to the fold it carries.
#[derive(Clone)]
pub struct CountLM {
    flat: Flat,
    order: usize,
    canon: [u8; 256], // the resonance canonicalizer `g` (identity ⇒ literal counter)
}

impl CountLM {
    /// A new model of the given context order (n-gram length; 8 is the tested default).
    pub fn new(order: usize) -> Self {
        Self::with_canon(order, CANON_IDENTITY)
    }

    /// Pre-sized for a corpus of `bytes` bytes, so the fold never pauses to grow/rehash.
    pub fn with_capacity(order: usize, bytes: usize) -> Self {
        assert!(
            (1..=64).contains(&order),
            "order 1..=64 (≤8 lossless-packed, above 8 hashed)"
        );
        CountLM {
            flat: Table::with_capacity(bytes),
            order,
            canon: CANON_IDENTITY,
        }
    }

    /// A counter that keys on the resonance-canonicalized context `pack(g(ctx))`
    /// (`UniversalResonance.resonance_canon_absorbed`): `g` maps surface bytes to pivot nodes so
    /// non-identical contexts that share a pivot resolve together (the soft-match). `g` is
    /// absorbed — same fold, ≤ space. Derive `g` with [`resonance_canon`].
    pub fn with_canon(order: usize, canon: [u8; 256]) -> Self {
        assert!(
            (1..=64).contains(&order),
            "order 1..=64 (≤8 lossless-packed, above 8 hashed)"
        );
        CountLM {
            flat: Table::new(),
            order,
            canon,
        }
    }

    /// Train — count the suffix→byte tallies over `bytes`, orders 1..=order, one pass. The Table's
    /// `+` merge; O(order) per byte, no allocation in the hot loop.
    pub fn fold(&mut self, bytes: &[u8]) {
        self.fold_range(bytes, 0, bytes.len());
    }

    /// Fold only positions `[start,end)` (context still reaches into the full buffer) — a true
    /// partition of the observation set, for exact-merge composition across shards.
    pub fn fold_range(&mut self, bytes: &[u8], start: usize, end: usize) {
        let k = self.order;
        for i in start.max(1)..end {
            let label = bytes[i] as u16; // the LABEL stays literal — we predict the actual byte
            for o in 1..=k.min(i) {
                self.flat.add(
                    (o as u8, pack_canon(&bytes[i - o..i], &self.canon), label),
                    1,
                );
            }
        }
    }

    /// Fold another model's counts in — exact and order-free (`A.merge(B)` == folding the union).
    /// The group over ℤ: shards trained independently combine bit-for-bit.
    pub fn merge(&mut self, other: &CountLM) {
        assert_eq!(self.order, other.order, "orders must match");
        assert!(
            self.canon == other.canon,
            "canonicalizers must match: the same packed key names different contexts under different `g`, so the sum would corrupt the counts"
        );
        for (&k, &c) in other.flat.iter() {
            self.flat.add(k, c);
        }
    }

    /// Unfold another model's counts out — exact unlearning (the group inverse). After
    /// `m.merge(&b); m.unfold(&b)`, `m`'s counts are bit-identical to before the merge, **and so
    /// is the [`Reader`] it freezes to** — every `dist`, the KN floor, the discounts and held-out
    /// bits/byte, including when `b` contributed keys `m` never had. The group op keeps such a key
    /// at count 0 (a *residue*); [`CountLM::reader`] skips those, so the read is a function of the
    /// surviving observations alone. `signature` and `save` already read 0 as absent.
    pub fn unfold(&mut self, other: &CountLM) {
        assert_eq!(self.order, other.order, "orders must match");
        assert!(
            self.canon == other.canon,
            "canonicalizers must match: the same packed key names different contexts under different `g`, so the subtraction would corrupt the counts"
        );
        for (&k, &c) in other.flat.iter() {
            self.flat.add(k, -c);
        }
    }

    /// The context order this model folds at (merge requires matching orders).
    pub fn order(&self) -> usize {
        self.order
    }

    /// `(total count, non-zero entries)` — two models are count-identical iff their signatures
    /// match (the fold is deterministic and order-free).
    pub fn signature(&self) -> (i64, usize) {
        let (mut tot, mut ne) = (0i64, 0usize);
        for (_, &c) in self.flat.iter() {
            if c != 0 {
                tot += c;
                ne += 1;
            }
        }
        (tot, ne)
    }

    /// The `(order, packed-context)` keys in this model — used by the streaming scorer in
    /// [`crate::train::evolve`] to find held-out positions whose scores change when this model is
    /// merged as a delta.
    pub(crate) fn ctx_keys(&self) -> impl Iterator<Item = (u8, u64)> + '_ {
        self.flat.iter().map(|(&(o, p, _b), _)| (o, p))
    }

    /// Serialize the trained counts to the `.seed` **collapse** — the `x=B/U` operation
    /// (`theory/SEED_SPEC.md`: one primitive, three faces — this is the *lossless* face, the exact
    /// residual entropy-coded; quantization is the *lossy* face of the same collapse). The counts
    /// (as integer columns) go through [`hashtrinity::codec`]'s context-mixing coder, so the `.seed` is
    /// compressed, not a raw dump. Requires the `codec` feature (the collapse itself). Layout:
    /// `HTCLM01` magic + order + `(order, packed-ctx, byte, count)` entries, then `codec::compress`.
    #[cfg(feature = "codec")]
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(path, self.seed_bytes())
    }

    /// The `.seed` bytes — exactly what [`CountLM::save`] writes, built in memory and never
    /// touching the disk. Split out so the model's own code length is measurable in a search loop.
    /// Layout: `HTCK2` magic, the codec stream of the payload (see [`CountLM::save`]), then an FNV-1a 64
    /// trailer of every preceding byte ([`crate::integrity`]); [`CountLM::from_seed_bytes`] verifies it
    /// before it decompresses anything. Files written before the trailer existed are the bare codec stream
    /// and still load, reported as [`Integrity::Unchecked`].
    #[cfg(feature = "codec")]
    pub fn seed_bytes(&self) -> Vec<u8> {
        let mut out = SEED_MAGIC.to_vec();
        out.extend_from_slice(&hashtrinity::codec::compress(&self.seed_payload()));
        crate::integrity::seal(&mut out);
        out
    }

    /// The uncompressed `HTCLM01` payload that both the stored `.seed` and [`CountLM::seed_len`] are built from.
    #[cfg(feature = "codec")]
    fn seed_payload(&self) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(b"HTCLM01");
        payload.push(self.order as u8);
        let entries: Vec<(u8, u64, u16, i64)> = self
            .flat
            .iter()
            .map(|(&(o, p, b), &c)| (o, p, b, c))
            .filter(|&(_, _, _, c)| c != 0)
            .collect();
        payload.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for (o, p, b, c) in entries {
            payload.push(o);
            payload.extend_from_slice(&p.to_le_bytes());
            payload.extend_from_slice(&b.to_le_bytes());
            payload.extend_from_slice(&c.to_le_bytes());
        }
        payload
    }

    /// The model's **true code length**: the compressed `.seed` size in bytes. This is the exact
    /// `bits(M)` term of the free energy (`crate::train::evolve`) — the collapse measuring itself, rather
    /// than a per-entry stand-in. Costs one collapse per call, so it is the accept-gate figure, not
    /// the inner-loop one.
    #[cfg(feature = "codec")]
    pub fn seed_len(&self) -> usize {
        // magic + codec stream + trailer: the length of the file `save` writes (`train::evolve` prices on it)
        SEED_MAGIC.len() + hashtrinity::codec::compress(&self.seed_payload()).len() + 8
    }

    /// Load a `.seed` written by [`CountLM::save`] (decompress the collapse, replay the counts).
    #[cfg(feature = "codec")]
    pub fn load(path: &str) -> std::io::Result<CountLM> {
        CountLM::from_seed_bytes(&std::fs::read(path)?)
    }

    /// [`CountLM::load`] that also reports whether the bytes were verified against a trailer
    /// ([`Integrity::Verified`]) or came from an old file that has none ([`Integrity::Unchecked`]).
    #[cfg(feature = "codec")]
    pub fn load_checked(path: &str) -> std::io::Result<(CountLM, Integrity)> {
        CountLM::from_seed_bytes_checked(&std::fs::read(path)?)
    }

    /// The inverse of [`CountLM::seed_bytes`] — parse a `.seed` already in memory.
    ///
    /// The peer of `seed_bytes` and split out for the same reason: a seed that can only be read
    /// back through the filesystem cannot be a *stored artifact* anywhere else. A caller holding
    /// the model in a content-addressed store (`bedrock::sangdb`) or receiving one over a wire
    /// has the bytes and no path to give.
    #[cfg(feature = "codec")]
    pub fn from_seed_bytes(bytes: &[u8]) -> std::io::Result<CountLM> {
        CountLM::from_seed_bytes_checked(bytes).map(|(lm, _)| lm)
    }

    /// [`CountLM::from_seed_bytes`] plus the [`Integrity`] verdict. Never panics and never allocates more
    /// than the input backs, whatever the input: a new-format (`HTCK2`) seed has its trailer checked BEFORE
    /// the codec runs, so a damaged one is an `Err` and the decoder never sees it. An old seed (the bare codec
    /// stream) cannot be verified; its declared length is bounded, a decoder panic is caught and reported, and
    /// the payload's entry count is checked against the bytes present before anything is sized from it.
    /// The codec's own inner allocations on a damaged OLD stream are not bounded here (they live in
    /// `hashtrinity`), which is the reason new seeds carry the trailer.
    #[cfg(feature = "codec")]
    pub fn from_seed_bytes_checked(bytes: &[u8]) -> std::io::Result<(CountLM, Integrity)> {
        use crate::integrity::{invalid, unseal};
        let (payload, how) = if bytes.starts_with(SEED_MAGIC) {
            let body = unseal(bytes, "HTCK2 .seed").map_err(invalid)?;
            (decode_seed(&body[SEED_MAGIC.len()..])?, Integrity::Verified)
        } else {
            (decode_seed(bytes)?, Integrity::Unchecked)
        };
        Ok((parse_seed_payload(&payload).map_err(invalid)?, how))
    }

    /// [`CountLM::reader`] that consumes the model: the count table is dropped BEFORE the two lanes are
    /// sorted into CSR, so the sort scratch and the lanes never coexist with it. Both row sets are
    /// gathered in one pass (after a counting pass sizes them exactly), then `flat` is freed. The reader
    /// is the same one `reader()` returns — same filter, same rows, `Lane::build` sorts — only the
    /// high-water mark moves.
    pub fn into_reader(self) -> Reader {
        self.into_reader_with(kn_clamp_fix())
    }

    /// [`CountLM::into_reader`] with the discount repair chosen explicitly (see [`CountLM::reader_with`]).
    pub fn into_reader_with(self, fix: bool) -> Reader {
        let mut uni = [0u64; 256];
        let (mut n1, mut n2, mut n3, mut n4) = (0u64, 0u64, 0u64, 0u64);
        let (mut n_dist, mut n_cont) = (0usize, 0usize);
        // Same residue filter as `reader_with` (`c <= 0` is not an observation); see there.
        for (&(o, _p, b), &c) in self.flat.iter() {
            if c <= 0 {
                continue;
            }
            match c {
                1 => n1 += 1,
                2 => n2 += 1,
                3 => n3 += 1,
                4 => n4 += 1,
                _ => {}
            }
            if o == 1 {
                uni[b as usize] += 1;
            }
            n_dist += 1;
            n_cont += usize::from(o > 1 && (o as usize) <= KN_MAX);
        }
        let mut dist_rows: Vec<Tri> = Vec::with_capacity(n_dist);
        let mut cont_rows: Vec<Tri> = Vec::with_capacity(n_cont);
        for (&(o, p, b), &c) in self.flat.iter() {
            if c <= 0 {
                continue;
            }
            dist_rows.push(Tri {
                p,
                c: i32::try_from(c).unwrap_or(i32::MAX),
                b,
                o,
            });
            if o > 1 && (o as usize) <= KN_MAX {
                cont_rows.push(Tri {
                    p: drop_oldest(p, o),
                    c: 1,
                    b,
                    o: o - 1,
                });
            }
        }
        let (order, canon) = (self.order, self.canon);
        drop(self);
        let dist = Lane::build(dist_rows);
        let cont = Lane::build(cont_rows);
        let tot: u64 = uni.iter().sum();
        let denom = (tot + 256) as f64;
        let floor = std::array::from_fn(|j| (uni[j] + 1) as f64 / denom);
        Reader {
            dist,
            cont,
            floor,
            d: kn_discounts_cg(n1, n2, n3, n4, fix),
            order,
            canon,
        }
    }

    /// Freeze into a [`Reader`]: regroup the counts into per-context distributions + the KN
    /// continuation lanes + discounts (one pass). Reading is separated from training (SOLID).
    pub fn reader(&self) -> Reader {
        self.reader_with(kn_clamp_fix())
    }

    /// The **count-of-counts** `[N₁, N₂, N₃, N₄]` this model's freeze would estimate its discounts
    /// from — the number of distinct `(order, context, byte)` keys held at exactly that count.
    ///
    /// Same residue filter as [`CountLM::reader`] (`c <= 0` is not an observation), so this is the
    /// input [`kn_discounts_cg`] actually receives. Exposed to make the Chen–Goodman validity
    /// condition measurable on a real corpus rather than assumed; it reads nothing else.
    #[must_use]
    pub fn count_of_counts(&self) -> [u64; 4] {
        let mut n = [0u64; 4];
        for &c in self.flat.values() {
            match c {
                1 => n[0] += 1,
                2 => n[1] += 1,
                3 => n[2] += 1,
                4 => n[3] += 1,
                _ => {}
            }
        }
        n
    }

    /// [`CountLM::reader`] with the discount repair chosen explicitly rather than from the
    /// environment — the within-process A/B control.
    ///
    /// `reader_with(false)` is the shipped default and is bit-identical to the pre-flag build;
    /// `reader_with(true)` applies [`kn_discounts_cg`]'s lower-order fallback. Both freezes read
    /// the same counts, so a difference between them is the discount and nothing else.
    pub fn reader_with(&self, fix: bool) -> Reader {
        let mut uni = [0u64; 256];
        let (mut n1, mut n2, mut n3, mut n4) = (0u64, 0u64, 0u64, 0u64);
        // The two lanes are built one at a time, each intermediate freed before the next is gathered, so
        // freezing's peak is one lane's scratch rather than both. Counts-of-counts and the unigram
        // floor see every entry.
        let mut tris: Vec<Tri> = Vec::new();
        for (&(o, p, b), &c) in self.flat.iter() {
            // ── EXACT UNLEARNING, ON THE READ SIDE TOO ──────────────────────────────────────
            // `Table::add` is the ℤ-group operation: it keeps the key and moves its running
            // total, so `merge(B); unfold(B)` leaves a RESIDUE — every key B contributed that
            // `self` did not already have survives at count 0. `signature`/`save` already treat
            // 0 as absent (and `crate::train::finetune::bump` retains on `c != 0` for the same reason); the
            // freeze did not, so residue keys were (a) ticking `uni[b]` and skewing `floor`,
            // (b) minting a phantom `cont` continuation TYPE at weight 1, and (c) entering
            // `dist` as `(b, 0)`, where `kn_refine`'s `_` arm counts them into `nn3` and
            // inflates the backoff `gamma` (an all-residue context even gave `ftot == 0`).
            // Result: counts restored bit-exactly but predictions did not. Skipping them here —
            // the single choke point every lane is built through — makes the read a function of
            // the OBSERVED multiset alone, so unfold is exact in the distribution, not just the
            // ledger. `<= 0` rather than `== 0`: the table stays a group over ℤ, but a negative
            // multiplicity (unfolding more than was ever folded) is not an observation, and
            // feeding it to `kn_refine` drives `ftot` through zero into NaN probabilities.
            if c <= 0 {
                continue;
            }
            match c {
                1 => n1 += 1,
                2 => n2 += 1,
                3 => n3 += 1,
                4 => n4 += 1,
                _ => {}
            }
            // Saturates at i32::MAX rather than wrapping: a count past 2^31 must not turn negative
            // (a negative value is read as "not an observation" everywhere else in this freeze).
            tris.push(Tri {
                p,
                c: i32::try_from(c).unwrap_or(i32::MAX),
                b,
                o,
            });
            if o == 1 {
                uni[b as usize] += 1;
            }
        }
        let dist = Lane::build(tris);
        // Continuation counts are exact only where `pack` is the lossless bijection; above KN_MAX the
        // key is hashed and `drop_oldest` is meaningless, so those orders live as raw long lanes
        // (in `dist`, backing off to the KN base). Each longer context contributes weight 1.
        let mut tris: Vec<Tri> = Vec::new();
        for (&(o, p, b), &c) in self.flat.iter() {
            if c > 0 && o > 1 && (o as usize) <= KN_MAX {
                tris.push(Tri {
                    p: drop_oldest(p, o),
                    c: 1,
                    b,
                    o: o - 1,
                });
            }
        }
        let cont = Lane::build(tris);
        let tot: u64 = uni.iter().sum();
        let denom = (tot + 256) as f64;
        let floor = std::array::from_fn(|j| (uni[j] + 1) as f64 / denom);
        Reader {
            dist,
            cont,
            floor,
            d: kn_discounts_cg(n1, n2, n3, n4, fix),
            order: self.order,
            canon: self.canon,
        }
    }
}

/// Modified-KN discounts from the count-of-counts (Chen–Goodman) — no tuned constant.
///
/// Delegates to [`kn_discounts_cg`] under the process-wide `CASTFOLD_KN_CLAMP_FIX` switch, which
/// is **off** by default. See that function for the derivation and for what the switch changes.
fn kn_discounts(n1: u64, n2: u64, n3: u64, n4: u64) -> (f64, f64, f64) {
    kn_discounts_cg(n1, n2, n3, n4, kn_clamp_fix())
}

/// `CASTFOLD_KN_CLAMP_FIX=1` ⇒ the lower-order discount fallback of [`kn_discounts_cg`].
///
/// Read once per process. Default **off**: with the variable unset or set to anything other than
/// `1`, every `Reader` this crate produces is bit-identical to the pre-flag build.
pub fn kn_clamp_fix() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CASTFOLD_KN_CLAMP_FIX").is_ok_and(|v| v.trim() == "1"))
}

/// **The Chen–Goodman modified-Kneser–Ney discounts, and the repair for the case their derivation
/// does not cover.** Pure: no environment, no state, so both arms are testable side by side.
///
/// # The derivation being implemented
///
/// Chen & Goodman (1998, §3.3) estimate one discount per count bucket `c ∈ {1, 2, 3+}` from the
/// corpus's own count-of-counts `n₁ … n₄`, by matching the Good–Turing discount:
///
/// ```text
///   Y   = n₁ / (n₁ + 2n₂)
///   D_c = c − (c+1) · Y · n_{c+1} / n_c            for c = 1, 2, 3
/// ```
///
/// `D_c` is *how much is subtracted from a count of `c`*, and the backoff weight a lane reserves is
/// `γ = (D₁·N₁ + D₂·N₂ + D₃·N₃₊) / total` — the discounted mass, handed to the coarser lane. So the
/// admissible range is forced by what the quantity means, on both sides:
///
/// * `D_c < c`, or the discounted count `c − D_c` goes negative and the lane emits negative
///   probability. This is what the existing upper clamps (`0.95`, `1.95`, `2.95`) enforce.
/// * `D_c > 0`, or the bucket contributes **nothing** to `γ`. `D_c = 0` is not a small discount; it
///   is the assertion that counts of size `c` are not over-estimated at all, i.e. the maximum-
///   likelihood estimate is exactly right. For a finite sample that is never true, and it is
///   degenerate rather than conservative: a lane whose entries are *all* count `≥ 3` has
///   `N₁ = N₂ = 0`, so `D₃ = 0` gives `γ = 0` and the lane is read as unsmoothed MLE with **no
///   backoff mass at all**. That is castfold `POSITION.md` gate B4.   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
///
/// # When the estimate leaves the admissible range
///
/// `D_c ≤ 0 ⟺ n_{c+1}/n_c ≥ c / ((c+1)·Y)`, i.e. exactly when the count-of-counts stops decreasing
/// fast enough. Chen & Goodman assume a Zipfian `n₁ > n₂ > n₃ > n₄` and do not treat the violation;
/// on a short or a heavily-repeated corpus it happens. Two facts pin down where:
///
/// * **`D₁` can never be invalid.** Substituting `Y`: `D₁ = 1 − 2·[n₁/(n₁+2n₂)]·n₂/n₁ =
///   1 − 2n₂/(n₁+2n₂) = n₁/(n₁+2n₂) = Y`, and `Y ∈ (0,1)` strictly whenever `n₁ > 0` and `n₂ > 0`,
///   which the guard above already requires. `D₁` is `Y` identically; its lower clamp is dead code
///   and its upper clamp binds only for `n₁ > 38·n₂`.
/// * So only `D₂` and `D₃` can go out of range, and only through `n₃/n₂` and `n₄/n₃`.
///
/// # The repair, and why this one
///
/// An out-of-range estimate is not a small discount that needs clamping toward zero — it is an
/// estimate the derivation does not license, carrying no usable information about its bucket. The
/// derivation-consistent answer is therefore **the same one this function already makes when the
/// bucket has no data at all**: fall back to the next lower order, whose estimate rests on the
/// better-populated `n_c` and is still a valid discount. The code already reads
/// `d2 = if n3 == 0 { d1 }` and `d3 = if n4 == 0 { d2 }`; the defect is that the fallback fires on
/// "no evidence" but not on "evidence the model cannot use". Extending one predicate from
/// `n_{c+1} == 0` to `n_{c+1} == 0 || D_c ∉ (0, c)` is the whole fix.
///
/// This is also what the standard tooling does under the same failure. KenLM (Heafield et al.
/// 2013) raises `BadDiscountException` when the estimated discounts leave `[0, c]` and substitutes
/// fixed fallbacks (`--discount_fallback`, default `0.5 1.0 1.5`) rather than zeroing them; SRILM's
/// `kndiscount` refuses to estimate at all. Nobody clamps to zero, because zero is the one value in
/// the range that destroys `γ`. Falling back to the lower order is strictly better motivated here
/// than KenLM's constants, because it is derived from this corpus rather than chosen for corpora in
/// general, and because it is already the rule this function applies one line above.
///
/// `D₁` is valid identically, so the chain always terminates on a strictly positive discount and
/// `γ > 0` is guaranteed on **every** populated lane — which is the property B4 asks for.
///
/// # What the fix does not change
///
/// The `n1 == 0 || n2 == 0` path returns the hardcoded `(0.75, 0.75, 0.75)` under both arms. That
/// is the path a clean synthetic corpus takes, so the analytic `Π γ` reference test in
/// `castfold/tests/emit_test.rs` is untouched by the flag, in both value and derivation.   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
#[must_use]
pub fn kn_discounts_cg(n1: u64, n2: u64, n3: u64, n4: u64, fix: bool) -> (f64, f64, f64) {
    if n1 == 0 || n2 == 0 {
        return (0.75, 0.75, 0.75);
    }
    let (f1, f2, f3, f4) = (n1 as f64, n2 as f64, n3 as f64, n4 as f64);
    let y = f1 / (f1 + 2.0 * f2);
    let d1 = 1.0 - 2.0 * y * f2 / f1;
    let d2 = if n3 == 0 { d1 } else { 2.0 - 3.0 * y * f3 / f2 };
    let d3 = if n4 == 0 { d2 } else { 3.0 - 4.0 * y * f4 / f3 };
    if !fix {
        return (
            d1.clamp(0.0, 0.95),
            d2.clamp(0.0, 1.95),
            d3.clamp(0.0, 2.95),
        );
    }
    // `D_c ∈ (0, c)` or the estimate is not a discount. The two violations are not symmetric and
    // are not repaired the same way:
    //  * `D_c >= c` over-discounts — the estimate points in a licensed direction and only overshoots
    //    the boundary, so the nearest admissible value (`c - 0.05`) is the right projection. That is
    //    the existing upper clamp, kept verbatim.
    //  * `D_c <= 0` is not a discount at all. Projecting it to the boundary IS the defect, because
    //    the boundary is the value that annihilates `γ`. Fall back to the lower order instead, which
    //    is exactly the `n_{c+1} == 0` rule above. `d1 == Y ∈ (0,1)` always, so this terminates.
    let d1 = d1.clamp(0.0, 0.95);
    let d2 = if d2 > 0.0 { d2.min(1.95) } else { d1 };
    let d3 = if d3 > 0.0 { d3.min(2.95) } else { d2 };
    (d1, d2, d3)
}

/// One filtration step (NB face): discounted high-order counts + reserved backoff mass onto `p`.
fn kn_refine(d: (f64, f64, f64), p: &mut [f64; 256], t: &[(u16, i32)]) {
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
    for pj in p.iter_mut() {
        *pj *= gamma;
    }
    for &(j, c) in t {
        if (j as usize) < 256 {
            let dc = match c {
                1 => d.0,
                2 => d.1,
                _ => d.2,
            };
            p[j as usize] += (c as f64 - dc).max(0.0) / ftot;
        }
    }
}

/// **Floor a probability for the log WITHOUT laundering a NaN into a number.**
///
/// `x.max(f)` is not "the larger of x and f" when `x` is NaN: `f64::max` is specified to return
/// the *other* operand, so `NaN.max(1e-30) == 1e-30`. The clamp exists to floor a genuine zero
/// before `log2`, but it also swallowed the one value that had to be reported — a NaN read scored
/// `-log2(1e-30) ≈ 99.66` bits per byte in complete silence (the mechanism `f8a1709` measured as
/// `0.962056 -> 6.576608` "with nothing indicating a NaN had occurred"). The instrument was
/// hiding the fault it existed to detect.
///
/// So: a zero is floored, a NaN stays a NaN and propagates out through [`Reader::bits_per_byte`]
/// to the caller, where `is_finite()` sees it. The `c <= 0` guard in [`CountLM::reader`] is what
/// stops a NaN arising in the first place; this is the second line, so a NaN from any *other*
/// source (a hand-built [`Reader`], a future lane) cannot score itself as a merely-bad model.
#[inline]
fn floor_keep_nan(x: f64, floor: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else {
        x.max(floor)
    }
}

/// The frozen read — modified Kneser–Ney inference over a [`CountLM`]'s counts.
#[derive(Clone)]
pub struct Reader {
    dist: Lane,
    cont: Lane,
    floor: [f64; 256],
    d: (f64, f64, f64),
    order: usize,
    canon: [u8; 256], // the resonance canonicalizer `g` — the read canonicalizes the query context
}

impl Reader {
    /// The reader's in-memory table size in bytes, independent of the allocator (the same definition
    /// as `TokenCountLM`'s `Reader::size_bytes`): the `(count)` payload actually held, one index slot
    /// per distinct context (key + packed `start/len`) and the unigram floor. (The pre-CSR layout was a
    /// `Vec` per context and counted each Vec capacity plus a 24-byte header, without malloc block
    /// overhead.)
    pub fn size_bytes(&self) -> usize {
        self.dist.size_bytes() + self.cont.size_bytes() + std::mem::size_of_val(&self.floor)
    }

    /// The frozen discounts `(D₁, D₂, D₃)` this read applies — see [`kn_discounts_cg`].
    ///
    /// `D₃ == 0.0` is the B4 collapse: a lane whose entries are all count `≥ 3` then reserves no
    /// backoff mass at all. Exposed so that condition is observable without re-deriving it.
    #[must_use]
    pub fn discounts(&self) -> (f64, f64, f64) {
        self.d
    }

    /// The KNx next-byte distribution given `ctx` (the trailing bytes): floor → refine up the
    /// continuation lanes (orders 1..order−1) → the raw top-order lane. Sums to ~1.
    pub fn dist(&self, ctx: &[u8]) -> [f64; 256] {
        let mut p = self.floor;
        let (n, k) = (ctx.len(), self.order);
        // ── the exact KN base: continuation lanes 1..kn then the raw kn-order lane (lossless) ──
        let kn = k.min(KN_MAX);
        for o in 1..kn {
            if o <= n {
                if let Some(t) = self
                    .cont
                    .get(&(o as u8, pack_canon(&ctx[n - o..], &self.canon)))
                {
                    kn_refine(self.d, &mut p, t);
                }
            }
        }
        if kn <= n {
            if let Some(t) = self
                .dist
                .get(&(kn as u8, pack_canon(&ctx[n - kn..], &self.canon)))
            {
                kn_refine(self.d, &mut p, t);
            }
        }
        // ── the long lanes: hashed contexts above KN_MAX, deepest resolving suffix wins
        //    (the same induction shape as the session lane — a seen long context completes) ──
        for o in (KN_MAX + 1..=k).rev() {
            if o <= n {
                if let Some(t) = self
                    .dist
                    .get(&(o as u8, pack_canon(&ctx[n - o..], &self.canon)))
                {
                    kn_refine(self.d, &mut p, t);
                    break;
                }
            }
        }
        p
    }

    /// The raw top-lane counts at context `suffix` of length `o` — the session ledger's own
    /// counts at a resolving suffix (the `sess.getD "{o}:…"` of `Model.lean`'s `sessionLane`).
    fn lane_counts(&self, o: usize, suffix: &[u8]) -> Option<&[(u16, i32)]> {
        self.dist.get(&(o as u8, pack_canon(suffix, &self.canon)))
    }

    /// **The two-table read — global KNx + the session lane (`Model.lean` `genDistKN`).** The
    /// in-context-learning primitive: `self` is the frozen GLOBAL (the trained corpus), `sess` is
    /// a live reader over the running conversation. The session's counts at its longest resolving
    /// suffix are folded on top (discounted, `kn_refine`, weighted by `w_sess`) so the session
    /// wins its OWN suffix — induction — while the global stays calibrated. When the session is
    /// silent for this context, this is exactly [`Reader::dist`]. This is what lets Sang copy a
    /// fact you just told it (the binding test: a name seen only in-session completes).
    pub fn dist_session(&self, ctx: &[u8], sess: &Reader, w_sess: i32) -> [f64; 256] {
        let mut p = self.dist(ctx);
        let (n, k) = (ctx.len(), self.order.max(sess.order));
        for o in (1..=k).rev() {
            if o <= n {
                if let Some(t) = sess.lane_counts(o, &ctx[n - o..]) {
                    let weighted: Vec<(u16, i32)> = t
                        .iter()
                        .map(|&(b, c)| (b, c.saturating_mul(w_sess)))
                        .collect();
                    kn_refine(self.d, &mut p, &weighted);
                    break; // the longest resolving suffix only (induction: deepest binding wins)
                }
            }
        }
        p
    }

    /// The most likely next byte (argmax of [`Reader::dist`]).
    pub fn argmax(&self, ctx: &[u8]) -> u8 {
        let p = self.dist(ctx);
        (0..256).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0) as u8
    }

    /// Argmax of the two-table read ([`Reader::dist_session`]) — the global + session next byte.
    pub fn argmax_session(&self, ctx: &[u8], sess: &Reader, w_sess: i32) -> u8 {
        let p = self.dist_session(ctx, sess, w_sess);
        (0..256).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0) as u8
    }

    /// Average held-out bits/byte (lower = better): `mean_i −log2 P(byte_i | prev order)`.
    ///
    /// **NaN in ⇒ NaN out.** Both clamps go through [`floor_keep_nan`] rather than `f64::max`,
    /// which returns its non-NaN operand and so turned a NaN read into a silent ~99.66 bits.
    /// A non-finite result here means the read is broken, not merely bad; check `is_finite()`.
    pub fn bits_per_byte(&self, bytes: &[u8]) -> f64 {
        let mut bits = 0.0;
        for i in 1..bytes.len() {
            let p = self.dist(&bytes[i.saturating_sub(self.order)..i]);
            let s: f64 = floor_keep_nan(p.iter().sum::<f64>(), 1e-30);
            bits += -floor_keep_nan(p[bytes[i] as usize] / s, 1e-30).log2();
        }
        bits / (bytes.len() - 1).max(1) as f64
    }

    /// `P(byte | ctx)`, normalized and floored exactly as [`Reader::bits_per_byte`] does (a NaN read stays NaN).
    /// Read-only: the per-byte probability behind `bits_per_byte`, for dumps that mix models offline.
    pub fn p_true(&self, ctx: &[u8], byte: u8) -> f64 {
        let p = self.dist(ctx);
        let s: f64 = floor_keep_nan(p.iter().sum::<f64>(), 1e-30);
        floor_keep_nan(p[byte as usize] / s, 1e-30)
    }

    /// The probability of the TRUE byte at every position `bytes[1..]` (the positions
    /// [`Reader::bits_per_byte`] scores, each with at most `order` bytes of context from `bytes` itself, never from
    /// before `bytes[0]`): entry `i - 1` is `P(bytes[i] | bytes[i-order..i])`, so `-mean(log2)` of the result is
    /// `bits_per_byte(bytes)` up to the order of summation.
    pub fn p_true_all(&self, bytes: &[u8]) -> Vec<f64> {
        (1..bytes.len())
            .map(|i| self.p_true(&bytes[i.saturating_sub(self.order)..i], bytes[i]))
            .collect()
    }

    /// Greedy generation from `seed` for `n` bytes — the spinor loop, O(order) per byte, no KV.
    pub fn generate(&self, seed: &[u8], n: usize) -> Vec<u8> {
        let mut out = seed.to_vec();
        for _ in 0..n {
            let ctx = &out[out.len().saturating_sub(self.order)..];
            out.push(self.argmax(ctx));
        }
        out
    }

    /// **[`Reader::dist`] + the RESONANCE LANE** (`ResonanceRecall.lean`): the literal KN backoff base,
    /// then the fuzzy far-match lane — a non-verbatim window sharing the query's resonance code `κ` adds
    /// its continuation counts (`fuzzy_recall`), content-addressed and O(1) (`content_addressed`). With an
    /// empty/absent bucket this is exactly `dist` — the `κ`-lane is a pure addition, recovering only the
    /// far dependencies the literal suffix lanes structurally miss (`resonance_recall`). `w_res` weights
    /// the lane (like the session weight); the lane reads its OWN window, not `self.order`, so the query
    /// context passed here should be at least `lane.w` bytes.
    pub fn dist_resonance(
        &self,
        ctx: &[u8],
        lane: &ResonanceLane,
        w_res: i32,
        pr_max: f64,
    ) -> [f64; 256] {
        let mut p = self.dist(ctx);
        if let Some(t) = lane.counts(ctx) {
            // DOORWAY gate (`FoldAdapter::refine_sparse`): fold the lane only where its bucket has made a
            // DECISION — participation ratio `PR = (Σc)²/Σc² ≤ pr_max` (a concentrated far-match, the clean
            // `fuzzy_recall`). A DIFFUSE bucket (a generic window resonating with everything) is
            // false-collision noise that hurts the common case — skip it. This keeps the rare far-fact
            // (peaked toward its needle) while leaving generic prediction to the calibrated literal lanes.
            let (mut tot, mut sumsq) = (0i64, 0f64);
            for &(_, c) in &t {
                tot += c as i64;
                sumsq += (c as f64) * (c as f64);
            }
            let pr = (tot as f64) * (tot as f64) / sumsq.max(1e-30);
            if pr <= pr_max {
                let weighted: Vec<(u16, i32)> = t
                    .iter()
                    .map(|&(b, c)| (b, c.saturating_mul(w_res)))
                    .collect();
                kn_refine(self.d, &mut p, &weighted);
            }
        }
        p
    }

    /// Held-out bits/byte of the resonance-augmented read (compare to [`Reader::bits_per_byte`]). The
    /// context reaches back `max(order, lane.w)` so both the literal suffix lanes and the resonance
    /// window see enough history. NaN propagates — see [`floor_keep_nan`].
    pub fn bits_per_byte_resonance(
        &self,
        bytes: &[u8],
        lane: &ResonanceLane,
        w_res: i32,
        pr_max: f64,
    ) -> f64 {
        let reach = self.order.max(lane.w);
        let mut bits = 0.0;
        for i in 1..bytes.len() {
            let p = self.dist_resonance(&bytes[i.saturating_sub(reach)..i], lane, w_res, pr_max);
            let s: f64 = floor_keep_nan(p.iter().sum::<f64>(), 1e-30);
            bits += -floor_keep_nan(p[bytes[i] as usize] / s, 1e-30).log2();
        }
        bits / (bytes.len() - 1).max(1) as f64
    }
}

/// **κ(window) — the resonance code**, a SimHash sign-code of the window's byte-bigram bag: a param-free
/// content embedding where SIMILAR windows collide to the SAME code (they *resonate*), so a query context
/// recalls the continuation of a non-identical-but-resonant observed context (`ResonanceRecall.fuzzy_recall`).
/// The `r_bits` random projections are HASH-derived (splitmix over `(r, bigram)`) — no stored params — and
/// robust to small surface perturbations. This is `UniversalResonance`'s absorbed byte-`g` lifted to the
/// whole window. `r_bits ≤ 64` (the code packs one `u64`).
pub fn resonance_code(window: &[u8], r_bits: u32) -> u64 {
    // bag-of-BYTES majority SimHash (song's `countlm_simhash` κ): bit r = MAJORITY over the window's
    // bytes of `(byte·φ >> r) & 1` (φ = the golden multiplier). Corruption-tolerant — substituting a
    // few bytes only shifts a per-bit majority near its threshold, so distinct-but-similar windows share
    // the code — where a bigram bag flips ~2 bits per byte change (brittle). Permutation-invariant.
    let n = window.len() as u64;
    let mut code = 0u64;
    for r in 0..r_bits {
        let mut cnt = 0u64;
        for &b in window {
            let h = (b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            cnt += (h >> r) & 1;
        }
        if 2 * cnt > n {
            code |= 1u64 << r;
        }
    }
    code
}

/// The **resonance lane** (`ResonanceRecall.Store`): a counter keyed by the window's resonance code `κ`
/// instead of its literal bytes — `code → [(next-byte, count)]`. [`ResonanceLane::fold`] is `add` (bump
/// the bucket of `κ(window)`); [`ResonanceLane::counts`] is `recall` (one content-addressed `get`). Folded
/// into a [`Reader`]'s KN backoff by [`Reader::dist_resonance`], it recovers the non-verbatim far
/// dependency the literal suffix lanes structurally miss (`resonance_recall`), at O(1) and
/// haystack-independent (`content_addressed`) — the sparse "KV cache" that does NOT grow with context.
pub struct ResonanceLane {
    tab: Table<u64, Vec<(u16, i32)>>,
    /// The window width (bytes of context the resonance code summarises).
    pub w: usize,
    /// The resonance code width in bits (`≤ 64`).
    pub r: u32,
    /// LSH bands: the `r`-bit code is split into `bands` sub-codes; a window is stored under EACH, and a
    /// query matches if ANY sub-code matches (`bands = 1` is the plain exact-code lane). Banding buys
    /// substitution/Hamming TOLERANCE — a corrupted query still matches in the bands whose bits survived
    /// — at the cost of precision (more false matches per band; watch the negative control).
    pub bands: u32,
}

impl ResonanceLane {
    /// A lane over `w`-byte windows with an `r`-bit code split into `bands` LSH bands (`r % bands == 0`).
    pub fn new(w: usize, r: u32, bands: u32) -> Self {
        assert!((2..=64).contains(&r), "resonance code is 2..=64 bits");
        assert!(w >= 2, "window needs ≥2 bytes");
        assert!(bands >= 1 && r % bands == 0, "bands must divide r");
        ResonanceLane {
            tab: Table::new(),
            w,
            r,
            bands,
        }
    }

    /// The `bands` band-keys of a code: band `b` = its `r/bands`-bit slice, tagged by `b` (so bands live
    /// in disjoint key regions). Matching ANY one is the Hamming-tolerant recall.
    fn band_keys(&self, code: u64) -> impl Iterator<Item = u64> + '_ {
        let bpb = self.r / self.bands;
        let mask = (1u64 << bpb) - 1;
        (0..self.bands as u64).map(move |b| (b << 56) | ((code >> (b * bpb as u64)) & mask))
    }

    /// `add` (train): bump EACH band-bucket of the window's code with the observed next byte.
    pub fn fold(&mut self, bytes: &[u8]) {
        for i in self.w..bytes.len() {
            let code = resonance_code(&bytes[i - self.w..i], self.r);
            let label = bytes[i] as u16;
            for bk in self.band_keys(code).collect::<Vec<_>>() {
                self.tab.insert_with(bk, vec![(label, 1)], bump);
            }
        }
    }

    /// `recall` (read): merge the continuation counts across all bands that the query's window matches —
    /// the Hamming-tolerant `get`. `None` if `ctx` is shorter than the window or no band matches.
    pub fn counts(&self, ctx: &[u8]) -> Option<Vec<(u16, i32)>> {
        if ctx.len() < self.w {
            return None;
        }
        let code = resonance_code(&ctx[ctx.len() - self.w..], self.r);
        let mut merged: Vec<(u16, i32)> = Vec::new();
        for bk in self.band_keys(code).collect::<Vec<_>>() {
            if let Some(t) = self.tab.get(&bk) {
                for &(b, c) in t {
                    match merged.iter_mut().find(|(bb, _)| *bb == b) {
                        Some(e) => e.1 += c,
                        None => merged.push((b, c)),
                    }
                }
            }
        }
        (!merged.is_empty()).then_some(merged)
    }

    /// `(distinct band-buckets, total observations)` — the lane's footprint.
    pub fn signature(&self) -> (usize, i64) {
        let mut buckets = 0usize;
        let mut tot = 0i64;
        for (_, v) in self.tab.iter() {
            buckets += 1;
            for &(_, c) in v {
                tot += c as i64;
            }
        }
        (buckets, tot)
    }
}

/// **Derive the resonance canonicalizer `g` from the corpus (`analyze patterns`, at depth 1).**
/// The resonance signal: two bytes are "the same pivot" when they RECUR in the same role — here,
/// when their next-byte continuation profiles are similar (distributional resonance, the depth-1
/// `mass`-weighted tally). Fold the order-1 successor histogram per byte, then agglomerate the 256
/// bytes into `k` pivots by cosine of their (log-count) profiles. `g[b]` = b's pivot id. This is
/// the `g` of `resonance_canon_absorbed`: keyed on `pack(g(ctx))`, non-identical contexts sharing
/// pivots resolve together. O(N) tally + O(256²·k) clustering — one-time, then absorbed into the fold.
pub fn resonance_canon(corpus: &[u8], k: usize) -> [u8; 256] {
    let k = k.clamp(1, 256);
    // depth-1 successor profile per byte (the resonance histogram).
    let mut prof = vec![[0f32; 256]; 256];
    for w in corpus.windows(2) {
        prof[w[0] as usize][w[1] as usize] += 1.0;
    }
    // L2-normalized log profiles (log damps the Zipf head so the ROLE, not raw frequency, drives it).
    let mut vecs = vec![[0f32; 256]; 256];
    for b in 0..256 {
        let mut norm = 0f32;
        for j in 0..256 {
            let v = (prof[b][j] + 1.0).ln();
            vecs[b][j] = v;
            norm += v * v;
        }
        let inv = if norm > 0.0 { 1.0 / norm.sqrt() } else { 0.0 };
        for j in 0..256 {
            vecs[b][j] *= inv;
        }
    }
    // total occurrences per byte (for frequency-weighted seeding — cluster the bytes that MATTER,
    // not rare outliers, else the common bytes all tie into one pivot).
    let freq: Vec<f32> = (0..256)
        .map(|b| {
            prof[b].iter().sum::<f32>() + corpus.iter().filter(|&&x| x as usize == b).count() as f32
        })
        .collect();
    let dot = |a: &[f32; 256], b: &[f32; 256]| -> f32 { (0..256).map(|j| a[j] * b[j]).sum() };
    // k-means over the normalized profiles: seed centroids at the k MOST FREQUENT distinct-profile
    // bytes, then Lloyd-iterate (cosine assign → mean recentre). Frequency seeding keeps the seeds
    // representative so every byte has a genuine nearest pivot (no degenerate single-cluster collapse).
    let mut order: Vec<usize> = (0..256).collect();
    order.sort_unstable_by(|&a, &b| freq[b].total_cmp(&freq[a]));
    let mut cent: Vec<[f32; 256]> = order.iter().take(k).map(|&b| vecs[b]).collect();
    let mut g = [0u8; 256];
    for _ in 0..12 {
        for b in 0..256 {
            let p = (0..cent.len())
                .max_by(|&x, &y| dot(&vecs[b], &cent[x]).total_cmp(&dot(&vecs[b], &cent[y])))
                .unwrap_or(0);
            g[b] = p as u8;
        }
        let mut sum = vec![[0f32; 256]; cent.len()];
        let mut cnt = vec![0f32; cent.len()];
        for b in 0..256 {
            let p = g[b] as usize;
            let w = freq[b].max(1.0); // frequency-weighted centroid — common bytes anchor the pivot
            for j in 0..256 {
                sum[p][j] += vecs[b][j] * w;
            }
            cnt[p] += w;
        }
        for p in 0..cent.len() {
            if cnt[p] > 0.0 {
                let mut norm = 0f32;
                for j in 0..256 {
                    let v = sum[p][j] / cnt[p];
                    cent[p][j] = v;
                    norm += v * v;
                }
                let inv = if norm > 0.0 { 1.0 / norm.sqrt() } else { 0.0 };
                for j in 0..256 {
                    cent[p][j] *= inv;
                }
            }
        }
    }
    g
}

/// Magic of the sealed `.seed`: `HTCK2`, then the codec stream, then the FNV-1a 64 trailer. An old bare codec
/// stream opens with its face tag (0, 1 or 2), never `H` = 0x48, so a new file is never mistaken for an old one.
#[cfg(feature = "codec")]
const SEED_MAGIC: &[u8] = b"HTCK2";

/// The decompressed length a codec stream declares, read off its header WITHOUT decoding it: the stream is
/// `[face tag][body]`, a `lz`/`hybrid` body (tags 1, 2) opens with its length as an LEB128 varint, and a `cm`
/// body (tag 0) is `[chunk count][chunk lengths][chunks]` with each chunk opening with its own length. `None`
/// for anything else, so a codec whose framing changes fails closed (the old-seed tests catch that at once).
#[cfg(feature = "codec")]
fn declared_len(stream: &[u8]) -> Option<u64> {
    fn varint(b: &[u8], p: &mut usize) -> Option<u64> {
        let mut v = 0u64;
        for i in 0..10 {
            let x = *b.get(*p)?;
            *p += 1;
            v |= u64::from(x & 0x7f) << (7 * i);
            if x & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }
    let (&face, body) = stream.split_first()?;
    let mut p = 0usize;
    match face {
        1 | 2 => varint(body, &mut p),
        0 => {
            let nch = varint(body, &mut p)?;
            if nch == 0 || nch > 4096 {
                return None;
            }
            let lens = (0..nch)
                .map(|_| varint(body, &mut p))
                .collect::<Option<Vec<u64>>>()?;
            let mut total = 0u64;
            for l in lens {
                let end = p.checked_add(usize::try_from(l).ok()?)?;
                let mut q = 0usize;
                total = total.checked_add(varint(body.get(p..end)?, &mut q)?)?;
                p = end;
            }
            Some(total)
        }
        _ => None,
    }
}

/// Run the codec on `stream`, bounding what it may allocate and turning a decoder panic into an `Err`. The
/// decompressed length the stream declares ([`declared_len`]) is checked first and refused when implausible
/// (below one header, or beyond 256x the compressed size plus 64 KiB of slack).
#[cfg(feature = "codec")]
fn decode_seed(stream: &[u8]) -> std::io::Result<Vec<u8>> {
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    let cap = (stream.len() as u64)
        .saturating_mul(256)
        .saturating_add(1 << 16);
    match declared_len(stream) {
        Some(n) if (16..=cap).contains(&n) => {}
        _ => {
            return Err(bad(
                "bad .seed: implausible declared length (not a codec stream)",
            ))
        }
    }
    std::panic::catch_unwind(|| hashtrinity::codec::decompress(stream))
        .map_err(|_| bad("bad .seed: the codec stream is corrupt"))
}

/// Parse a decompressed `HTCLM01` payload: magic, `order` (1..=64), the entry count, then exactly
/// `count` x 19-byte `(order, packed-ctx, byte, count)` entries. The count is checked against the bytes
/// present BEFORE the table is sized from it, and every entry's order and byte label are range-checked.
#[cfg(feature = "codec")]
fn parse_seed_payload(payload: &[u8]) -> Result<CountLM, String> {
    use crate::integrity::{span, Rd};
    let mut r = Rd::new(payload);
    if r.take(7, "magic")? != b"HTCLM01" {
        return Err("bad magic (not a HTCLM01 .seed)".into());
    }
    let order = r.u8("order")? as usize;
    if !(1..=64).contains(&order) {
        return Err(format!("order {order} outside 1..=64"));
    }
    let count = r.u64("entry count")?;
    if span(count, 19, "entry count")? != r.remaining() {
        return Err(format!(
            "entry count {count} x 19 bytes does not match the {} payload bytes present",
            r.remaining()
        ));
    }
    let n = count as usize;
    let mut lm = CountLM::with_capacity(order, n);
    for _ in 0..n {
        let o = r.u8("entry order")?;
        let p = r.u64("entry context")?;
        let b = u16::from_le_bytes(r.take(2, "entry byte")?.try_into().unwrap());
        let c = i64::from_le_bytes(r.take(8, "entry count")?.try_into().unwrap());
        if o == 0 || usize::from(o) > order || b > 255 {
            return Err(format!(
                "entry (order {o}, byte {b}) outside the model's order {order} / byte range"
            ));
        }
        lm.flat.add((o, p, b), c);
    }
    Ok(lm)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The group over ℤ: two shards merge to the union exactly, and unfold reverts exactly.
    #[test]
    fn merge_unfold_exact() {
        let text = b"abracadabra the cat sat on the mat, the cat sat; abracadabra again";
        let mut full = CountLM::new(4);
        full.fold(text);
        let half = text.len() / 2;
        let (mut a, mut b) = (CountLM::new(4), CountLM::new(4));
        a.fold_range(text, 0, half);
        b.fold_range(text, half, text.len());
        let mut m = CountLM::new(4);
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

    /// Matching non-identity canonicalizers merge and unfold exactly, as the identity case does.
    #[test]
    fn merge_unfold_exact_with_matching_canon() {
        let mut g = CANON_IDENTITY;
        g[b'a' as usize] = b'b';
        let (mut a, mut b) = (CountLM::with_canon(4, g), CountLM::with_canon(4, g));
        a.fold(b"abracadabra the cat sat");
        b.fold(b"the cat sat on the mat");
        let before = a.signature();
        a.merge(&b);
        a.unfold(&b);
        assert_eq!(a.signature(), before, "⊕B⊖B must revert to A exactly");
    }

    /// Merging a resonance-canonicalized model with an identity-canon one must panic: the same
    /// packed key names different contexts under the two `g`s, so the sum would be silently corrupt.
    #[test]
    #[should_panic(expected = "canonicalizers must match")]
    fn merge_rejects_mismatched_canon() {
        let mut g = CANON_IDENTITY;
        g[b'a' as usize] = b'b';
        let mut a = CountLM::with_canon(4, g);
        a.fold(b"abracadabra");
        let mut b = CountLM::new(4);
        b.fold(b"abracadabra");
        a.merge(&b);
    }

    /// Unfolding across canonicalizers must panic for the same reason `merge` does.
    #[test]
    #[should_panic(expected = "canonicalizers must match")]
    fn unfold_rejects_mismatched_canon() {
        let mut g = CANON_IDENTITY;
        g[b'a' as usize] = b'b';
        let mut a = CountLM::with_canon(4, g);
        a.fold(b"abracadabra");
        let mut b = CountLM::new(4);
        b.fold(b"abracadabra");
        a.unfold(&b);
    }

    /// `into_reader` (drops the table before the lanes are sorted) reads exactly as `reader` does.
    #[test]
    fn into_reader_equals_reader_bit_for_bit() {
        let text = b"the quick brown fox jumps over the lazy dog; the quick brown fox naps. \
                     the lazy dog barks at the quick brown fox again and again.";
        for order in [1usize, 3, 6, 10] {
            let mut lm = CountLM::new(order);
            lm.fold(text);
            lm.fold(&text[7..]);
            let want = lm.reader();
            let ctxs: Vec<&[u8]> = vec![b"th", b"the q", b"fox ", b"zzz", b"", b"quick brow"];
            let want_d: Vec<[f64; 256]> = ctxs.iter().map(|c| want.dist(c)).collect();
            let want_b = want.bits_per_byte(text);
            let want_size = want.size_bytes();
            let got = lm.into_reader();
            for (c, w) in ctxs.iter().zip(&want_d) {
                let g = got.dist(c);
                assert!(g.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            assert_eq!(got.bits_per_byte(text).to_bits(), want_b.to_bits());
            assert_eq!(got.size_bytes(), want_size);
        }
    }

    /// A count past i32::MAX saturates in the frozen read instead of wrapping to a negative.
    #[test]
    fn reader_saturates_counts_past_i32() {
        let mut lm = CountLM::new(1);
        lm.flat.add((1, 0, b'x' as u16), i32::MAX as i64 + 5);
        let r = lm.reader();
        assert_eq!(
            r.dist.get(&(1u8, 0u64)),
            Some(&[(b'x' as u16, i32::MAX)][..]),
            "an over-range count must clamp to i32::MAX"
        );
    }

    /// The `.seed` collapse round-trips losslessly and compresses (the lossless face of `x=B/U`).
    #[cfg(feature = "codec")]
    #[test]
    fn seed_roundtrip() {
        let mut lm = CountLM::new(4);
        for _ in 0..40 {
            lm.fold(b"the cat sat on the mat, the cat sat again and again; ");
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("httest_countlm_{}.seed", std::process::id()));
        let p = path.to_str().unwrap();
        lm.save(p).unwrap();
        let loaded = CountLM::load(p).unwrap();
        assert_eq!(
            loaded.signature(),
            lm.signature(),
            "load(save(m)) is identical"
        );
        // the .seed is the collapse, not a raw dump: it is smaller than the raw 19-bytes/entry form.
        let raw = 16 + lm.flat.iter().filter(|(_, &c)| c != 0).count() * 19;
        let sealed = std::fs::metadata(p).unwrap().len() as usize;
        assert!(
            sealed < raw,
            "the .seed collapses ({sealed} B) below the raw dump ({raw} B)"
        );
        std::fs::remove_file(p).ok();
    }

    /// A spread of query contexts of every length the lanes care about (short → past `KN_MAX`),
    /// hitting A-only, B-only and shared suffixes.
    #[cfg(test)]
    fn probe_contexts() -> Vec<&'static [u8]> {
        vec![
            b"t",
            b"e ",
            b"the ",
            b"the c",
            b"n the ",
            b" the ca",
            b"on the ca",
            b"sat on the ",
            b"a ro",
            b"is a rose",
            b" mat, the ",
            b"naps.",
            b"ZZQQ ",
            b"quix",
            b"zebras ",
            b"xylophone",
            b"\x00\x01",
            b"",
        ]
    }

    /// Every `dist` over `probe_contexts`, plus the floor, the discounts and held-out bits/byte —
    /// the whole observable read surface, for bit-exact comparison.
    #[cfg(test)]
    fn read_surface(
        r: &Reader,
        held: &[u8],
    ) -> (Vec<[f64; 256]>, [f64; 256], (f64, f64, f64), f64) {
        (
            probe_contexts().iter().map(|c| r.dist(c)).collect(),
            r.floor,
            r.d,
            r.bits_per_byte(held),
        )
    }

    /// The max absolute difference between two read surfaces — the helper every
    /// `assert_eq!(max_dist_diff(..), 0.0)` exactness claim in this file is built on.
    ///
    /// **NaN-PROPAGATING, deliberately.** The obvious `.fold(0f64, f64::max)` is wrong here and
    /// wrong in the worst possible direction: `f64::max` returns its non-NaN operand, so folding a
    /// surface whose every entry is NaN yields `0.0` — the instrument certifying exactness would
    /// have reported "bit-identical" for a read that was entirely NaN, which is precisely the
    /// failure `f8a1709` found downstream in `bits_per_byte`. Once NaN enters, it stays: `m.max(v)`
    /// would *drop* an accumulated NaN on the next finite element, so both operands are tested.
    /// `assert_eq!(NaN, 0.0)` fails, which is the point. Pinned by
    /// [`the_old_max_idiom_launders_an_all_nan_surface_to_zero`].
    #[cfg(test)]
    fn max_dist_diff(x: &[[f64; 256]], y: &[[f64; 256]]) -> f64 {
        x.iter()
            .zip(y)
            .flat_map(|(a, b)| (0..256).map(move |j| (a[j] - b[j]).abs()))
            .fold(0f64, |m, v| {
                if m.is_nan() || v.is_nan() {
                    f64::NAN
                } else {
                    m.max(v)
                }
            })
    }

    /// **Exact unlearning must hold in the READ, not just the ledger.** `merge(B); unfold(B)` must
    /// return the `Reader` — every `dist`, the floor, the discounts and held-out bits/byte — to
    /// bit-identical values, in the realistic case where B contributed keys A never had.
    ///
    /// Regression for: `Table::add` is the ℤ-group op, so it KEEPS a key whose running total
    /// returns to 0. `reader()` iterated those residue keys, ticking `uni`/`cont`/`dist` for
    /// observations that no longer exist. Counts restored bit-exactly; predictions did not.
    #[test]
    fn unfold_read_is_exact_disjoint_keys() {
        let a_text = b"the cat sat on the mat, the cat sat on the mat again and again. \
                       a rose is a rose is a rose; the cat naps on the mat.";
        // deliberately DISJOINT: no byte-6-gram (nor most shorter n-grams) is shared with a_text.
        let b_text = b"ZZQQ xylophone quixotic zebras jockey; ZZQQ vexing wharf glyphs. \
                       quixotic zebras vex ZZQQ.";
        let held = b"the cat sat on the mat and a rose is a rose; the cat naps.";

        let mut a = CountLM::new(6);
        a.fold(a_text);
        let sig_before = a.signature();
        let base = read_surface(&a.reader(), held);

        let mut b = CountLM::new(6);
        b.fold(b_text);

        a.merge(&b);
        // ── TEETH: the merged read must genuinely MOVE, else "restores" proves nothing. ──
        let merged = read_surface(&a.reader(), held);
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
        // ── TEETH: the residue must actually exist, else the disjoint case isn't being exercised. ──
        let residue = a.flat.iter().filter(|(_, &c)| c == 0).count();
        let live = a.flat.iter().filter(|(_, &c)| c != 0).count();
        assert!(
            residue > 0,
            "no zero-count residue ⇒ the key sets were not disjoint; test is vacuous"
        );
        println!("unfold_read_is_exact_disjoint_keys: residue={residue} live={live} merge moved dist by {moved:.3e}");

        let after = read_surface(&a.reader(), held);
        assert_eq!(
            max_dist_diff(&base.0, &after.0),
            0.0,
            "every dist must be bit-identical after unfold"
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
            "held-out bits/byte must be bit-identical: {} vs {}",
            base.3, after.3
        );
        // and the dists are real distributions, not a degenerate all-floor read.
        for (c, p) in probe_contexts().iter().zip(&after.0) {
            let s: f64 = p.iter().sum();
            assert!(
                s.is_finite() && s > 0.0,
                "dist({c:?}) must be a finite positive measure: {s}"
            );
        }
    }

    /// The same guarantee on a PARTITION merge (overlapping keys) and across repeated
    /// merge/unfold cycles — the residue must never accumulate into the read.
    #[test]
    fn unfold_read_is_exact_overlapping_and_repeated() {
        let text = b"abracadabra the cat sat on the mat, the cat sat; abracadabra again and \
                     the cat sat on the mat once more.";
        let held = b"the cat sat on the mat; abracadabra.";
        let half = text.len() / 2;
        let (mut a, mut b) = (CountLM::new(5), CountLM::new(5));
        a.fold_range(text, 0, half);
        b.fold_range(text, half, text.len());
        let base = read_surface(&a.reader(), held);
        for _ in 0..3 {
            a.merge(&b);
            a.unfold(&b);
        }
        let after = read_surface(&a.reader(), held);
        assert_eq!(
            max_dist_diff(&base.0, &after.0),
            0.0,
            "dist bit-identical after 3 merge/unfold cycles"
        );
        assert_eq!(base.1, after.1, "floor bit-identical");
        assert_eq!(base.2, after.2, "discounts bit-identical");
        assert_eq!(base.3, after.3, "bits/byte bit-identical");
    }

    /// **The commercial claim, end to end:** `fold(A+B)` then `unfold(B)` is the model you would
    /// have had from `fold(A)` alone — in the predictions, not only the counts. Here A and B are
    /// disjoint contributors and the comparison is against an independently built A-only model.
    #[test]
    fn unlearning_equals_never_having_seen_it() {
        let a_text = b"the quick brown fox jumps over the lazy dog; the quick brown fox naps.";
        let b_text = b"WXYZ 9871 WXYZ 9871 kvetching jazzy sphinx WXYZ; sphinx of black quartz.";
        let held = b"the quick brown fox jumps over the lazy dog.";

        let mut only_a = CountLM::new(7);
        only_a.fold(a_text);
        let pristine = read_surface(&only_a.reader(), held);

        let (mut both, mut b) = (CountLM::new(7), CountLM::new(7));
        both.fold(a_text);
        b.fold(b_text);
        both.merge(&b);
        both.unfold(&b);
        assert!(
            both.flat.iter().filter(|(_, &c)| c == 0).count() > 0,
            "residue present (non-vacuous)"
        );

        let unlearned = read_surface(&both.reader(), held);
        assert_eq!(
            max_dist_diff(&pristine.0, &unlearned.0),
            0.0,
            "unlearned == never-seen, in dist"
        );
        assert_eq!(
            pristine.3, unlearned.3,
            "unlearned == never-seen, in bits/byte"
        );
        // B's own contexts must read exactly as they did before B was ever seen (pure backoff).
        let b_ctx = b"WXYZ 98";
        assert_eq!(
            only_a.reader().dist(b_ctx),
            both.reader().dist(b_ctx),
            "B's contexts fully forgotten"
        );
    }

    /// Over-unfolding (removing counts that were never folded in) drives entries NEGATIVE. Those
    /// are not observations either: the read must stay a finite positive measure rather than
    /// divide `kn_refine`'s `ftot` through zero into NaN.
    #[test]
    fn negative_counts_do_not_poison_the_read() {
        let mut a = CountLM::new(4);
        a.fold(b"the cat sat on the mat, the cat sat again.");
        let mut b = CountLM::new(4);
        b.fold(b"QJXV zzz QJXV zzz QJXV.");
        a.unfold(&b); // never merged — b's keys land at −1, −2, …
        assert!(
            a.flat.iter().filter(|(_, &c)| c < 0).count() > 0,
            "negatives present (non-vacuous)"
        );
        let r = a.reader();
        // probe B's OWN contexts too — those are the ones carrying the negative counts.
        let mut ctxs = probe_contexts();
        ctxs.extend_from_slice(&[b"QJXV", b"QJX", b" zzz", b"zzz ", b"JXV ", b"QJXV zz"]);
        for c in ctxs {
            let p = r.dist(c);
            let s: f64 = p.iter().sum();
            assert!(
                s.is_finite() && s > 0.0,
                "dist({c:?}) finite and positive: {s}"
            );
            assert!(
                p.iter().all(|&x| x.is_finite() && x >= 0.0),
                "no NaN/negative mass at {c:?}"
            );
        }
        assert!(
            r.bits_per_byte(b"the cat sat on the mat").is_finite(),
            "bits/byte stays finite"
        );
    }
    /// `preduce` over a cluster of per-shard models equals the sequential merge, in any order —
    /// the `Sum` impl IS the commutative monoid `Web.preduce_schedule_free` requires.
    #[test]
    fn sum_is_the_merge_monoid() {
        let mk = |s: &[u8]| {
            let mut m = CountLM::new(4);
            m.fold(s);
            m
        };
        let (a, b, c) = (
            b"alpha beta ".repeat(9),
            b"gamma delta ".repeat(9),
            b"epsilon zeta ".repeat(9),
        );

        let fwd: CountLM = vec![mk(&a), mk(&b), mk(&c)].into_iter().sum();
        let rev: CountLM = vec![mk(&c), mk(&b), mk(&a)].into_iter().sum();
        assert_eq!(
            fwd.signature(),
            rev.signature(),
            "schedule-free: node order cannot matter"
        );

        let mut seq = CountLM::new(4);
        seq.merge(&mk(&a));
        seq.merge(&mk(&b));
        seq.merge(&mk(&c));
        assert_eq!(
            fwd.signature(),
            seq.signature(),
            "preduce == the sequential merge"
        );

        let empty: CountLM = Vec::<CountLM>::new().into_iter().sum();
        assert_eq!(empty.signature(), (0, 0), "the empty sum is the identity");
    }

    /// The read is a proper distribution and beats uniform on text it has seen.
    #[test]
    fn read_is_sane() {
        let mut lm = CountLM::new(4);
        lm.fold(b"the cat sat on the mat. the cat sat on the mat. the cat sat.");
        let r = lm.reader();
        let p = r.dist(b"the ");
        let s: f64 = p.iter().sum();
        assert!(
            (s - 1.0).abs() < 1e-6 || s < 1.0 + 1e-6,
            "dist sums to ~1: {s}"
        );
        let bpb = r.bits_per_byte(b"the cat sat on the mat");
        assert!(bpb > 0.0 && bpb < 8.0, "bits/byte in (0,8): {bpb}");
    }

    // ══════════════════════════════════════════════════════════════════════════════════════════
    // NaN LAUNDERING — the instruments, not the model.
    //
    // `f64::max` is specified to return its NON-NaN operand. Every "clamp to a floor" in this
    // file was written as `x.max(f)`, which means every one of them silently converted the one
    // value that had to be reported into an ordinary-looking number. Two instruments were built
    // out of it: `bits_per_byte`'s double clamp (a NaN read scores ~99.66 bits, indistinguishable
    // from a merely terrible model) and `max_dist_diff`'s `fold(0.0, f64::max)` (an all-NaN
    // difference surface reduces to 0.0 — "bit-identical"). The second is the serious one: it
    // backs every exactness assertion here, so the certificate of correctness was itself the bug.
    // ══════════════════════════════════════════════════════════════════════════════════════════

    /// **Pin the hazard so it cannot silently return.** These assertions document what the OLD
    /// idiom does, and they must keep passing — `f64::max`'s NaN behaviour is not going to change,
    /// so the only defence is that anyone reintroducing the idiom is looking at this test.
    #[test]
    fn the_old_max_idiom_launders_an_all_nan_surface_to_zero() {
        // ── the primitive ──
        assert_eq!(
            f64::NAN.max(1e-30),
            1e-30,
            "PINNED: f64::max returns the non-NaN operand"
        );
        assert_eq!(
            1e-30f64.max(f64::NAN),
            1e-30,
            "PINNED: and it is symmetric — order is no defence"
        );
        let laundered_bits = -f64::NAN.max(1e-30).log2();
        assert!(
            (laundered_bits - 99.657).abs() < 0.01,
            "PINNED: a NaN probability scored {laundered_bits} bits"
        );

        // ── the exactness instrument: an ENTIRELY NaN read surface, certified as identical ──
        let all_nan = vec![[f64::NAN; 256]; 4];
        let zeros = vec![[0f64; 256]; 4];
        let old = |x: &[[f64; 256]], y: &[[f64; 256]]| -> f64 {
            x.iter()
                .zip(y)
                .flat_map(|(a, b)| (0..256).map(move |j| (a[j] - b[j]).abs()))
                .fold(0f64, f64::max)
        };
        assert_eq!(
            old(&all_nan, &zeros),
            0.0,
            "PINNED: the old idiom certifies an all-NaN read as bit-exact"
        );
        // and a SINGLE NaN among finite entries is diluted away just as completely.
        let mut one_nan = vec![[0f64; 256]; 4];
        one_nan[2][77] = f64::NAN;
        assert_eq!(
            old(&one_nan, &zeros),
            0.0,
            "PINNED: one NaN among 1024 finite entries also reads 0.0"
        );

        // ── the replacements must NOT ──
        assert!(
            max_dist_diff(&all_nan, &zeros).is_nan(),
            "max_dist_diff propagates an all-NaN surface"
        );
        assert!(
            max_dist_diff(&one_nan, &zeros).is_nan(),
            "and a single NaN is not diluted by the finite rest"
        );
        // the NaN must survive the REST of the fold — a naive `m.max(v)` drops it on the next finite v.
        let mut nan_first = vec![[0f64; 256]; 4];
        nan_first[0][0] = f64::NAN;
        nan_first[3][255] = 0.5;
        assert!(
            max_dist_diff(&nan_first, &zeros).is_nan(),
            "an early NaN is not dropped by later finite entries"
        );
        // and it stays a working max on finite input, or the exactness tests would be vacuous.
        let mut finite = vec![[0f64; 256]; 4];
        finite[1][9] = 0.25;
        assert_eq!(
            max_dist_diff(&finite, &zeros),
            0.25,
            "still the plain max on finite surfaces"
        );
        assert_eq!(
            max_dist_diff(&zeros, &zeros),
            0.0,
            "and still 0.0 on genuinely identical surfaces"
        );

        // ── the probability clamp ──
        assert!(
            floor_keep_nan(f64::NAN, 1e-30).is_nan(),
            "floor_keep_nan keeps a NaN"
        );
        assert_eq!(
            floor_keep_nan(0.0, 1e-30),
            1e-30,
            "and still floors a genuine zero (why the clamp exists)"
        );
        assert_eq!(
            floor_keep_nan(0.5, 1e-30),
            0.5,
            "and passes an ordinary probability through"
        );
    }

    /// **End to end: a NaN read must report as NaN bits/byte, not as ~99.66.** Built by handing
    /// `Reader` a NaN floor directly — `reader()`'s `c <= 0` guard makes this unreachable from the
    /// counts today, which is exactly why the second line has to be tested on its own.
    #[test]
    fn a_nan_read_reports_nan_bits_per_byte_rather_than_99_66() {
        let nan_reader = Reader {
            dist: Lane::empty(),
            cont: Lane::empty(),
            floor: [f64::NAN; 256],
            d: (0.75, 0.75, 0.75),
            order: 4,
            canon: CANON_IDENTITY,
        };
        let bpb = nan_reader.bits_per_byte(b"the cat sat on the mat");
        assert!(
            bpb.is_nan(),
            "a NaN read must surface as NaN, got {bpb} (the old clamp gave ~99.657)"
        );
        assert!(
            !bpb.is_finite(),
            "and must fail an is_finite() check by any caller"
        );

        // the same for the resonance path, which carried a verbatim copy of the clamp.
        let lane = ResonanceLane::new(4, 8, 1);
        let bpb_res = nan_reader.bits_per_byte_resonance(b"the cat sat on the mat", &lane, 1, 1e9);
        assert!(
            bpb_res.is_nan(),
            "bits_per_byte_resonance must propagate too, got {bpb_res}"
        );

        // TEETH: a healthy reader through the same code path is finite and sane, so the assertions
        // above are detecting the NaN and not just a permanently-broken helper.
        let mut lm = CountLM::new(4);
        lm.fold(b"the cat sat on the mat. the cat sat on the mat. the cat sat.");
        let good = lm.reader().bits_per_byte(b"the cat sat on the mat");
        assert!(
            good.is_finite() && good > 0.0 && good < 8.0,
            "healthy read still scores normally: {good}"
        );
    }

    // ══════════════════════════════════════════════════════════════════════════════════════════
    // MERGE CARRIES THE WHOLE MODEL — the `link` question, asked of this file.
    //
    // `token_countlm.rs` keeps `link: (order, ctx_hash) -> h_{o-1}` as model state, because its
    // context key is a TRUNCATED ROLLING HASH: recovering the order-(o−1) context needs
    // `h − oldest·B^(o-1)`, and the key deliberately does not carry `oldest`. Its `merge` fused
    // only the counts, so every merged-in key's continuation lane collapsed onto `prev = 0`.
    //
    // `CountLM` has no such state and cannot: for `o <= KN_MAX` its `pack` is a LOSSLESS byte-shift
    // bijection, so the oldest byte is literally the high byte of the key and `drop_oldest` is an
    // exact mask — the continuation context is RECOMPUTED from the key inside `reader()`, never
    // stored. Above `KN_MAX` the pack is hashed and no `cont` entry is built at all, so the hashed
    // orders never need the inverse. `Reader` is therefore a pure function of `flat`, `merge` is
    // `i64` addition (commutative, associative, exact), and `fold(A) ⊕ fold(B) == fold(A∪B)` holds
    // in the READ for the same reason it holds in the ledger. The tests below are the measurement
    // that this reasoning is not merely plausible.
    // ══════════════════════════════════════════════════════════════════════════════════════════

    /// Every context of every length `1..=order` occurring anywhere in either corpus — the
    /// exhaustive probe set, so the continuation lane is queried at every key it could hold.
    #[cfg(test)]
    fn every_context(texts: &[&[u8]], order: usize) -> Vec<Vec<u8>> {
        let mut v: Vec<Vec<u8>> = Vec::new();
        for t in texts {
            for i in 1..t.len() {
                for o in 1..=order.min(i) {
                    v.push(t[i - o..i].to_vec());
                }
            }
        }
        v.sort();
        v.dedup();
        v
    }

    #[cfg(test)]
    fn surface(r: &Reader, ctxs: &[Vec<u8>]) -> Vec<[f64; 256]> {
        ctxs.iter().map(|c| r.dist(c)).collect()
    }

    /// **The merged read equals the direct fold, exhaustively.** Two independently trained,
    /// deliberately disjoint models merged, versus one model that folded both corpora — compared
    /// at every context either corpus contains, at four orders spanning the lossless/hashed
    /// boundary (`KN_MAX = 8`).
    ///
    /// This is the countlm-side answer to the `token_countlm.rs` `link` bug: there is nothing for
    /// `merge` to drop, because the continuation context is recomputed from the key rather than
    /// stored. The teeth below make that a measurement rather than an assumption.
    #[test]
    fn merge_reproduces_the_direct_fold_read_exhaustively() {
        let t1: &[u8] = b"the cat sat on the mat, the cat sat on the mat again. a rose is a rose. \
                          the cat naps on the mat while a rose is a rose is a rose.";
        let t2: &[u8] = b"ZZQQ xylophone quixotic zebras jockey; ZZQQ vexing wharf glyphs. \
                          quixotic zebras vex ZZQQ, the wharf glyphs vex quixotic zebras.";
        let held = b"the cat sat on the mat; quixotic zebras vex ZZQQ and a rose is a rose.";

        for &order in &[4usize, 6, 8, 10] {
            let ctxs = every_context(&[t1, t2], order);
            assert!(
                ctxs.len() > 300,
                "probe set must be substantial: {}",
                ctxs.len()
            );

            // fold(A ∪ B) — one model, both corpora.
            let mut direct = CountLM::new(order);
            direct.fold(t1);
            direct.fold(t2);
            let rd = direct.reader();
            let sd = surface(&rd, &ctxs);
            let bd = rd.bits_per_byte(held);

            // fold(A) ⊕ fold(B) — two models trained apart, merged.
            let (mut a, mut b) = (CountLM::new(order), CountLM::new(order));
            a.fold(t1);
            b.fold(t2);

            // ── TEETH 1: the continuation lane is load-bearing. Blank it and the read moves by
            //    ~1e-1 — the same magnitude the token twin measured (2.911603e-1) when its `merge`
            //    dropped `link`. So a merge that failed to carry it could not hide.
            let gutted = Reader {
                cont: Lane::empty(),
                ..rd.clone()
            };
            let lane_worth = max_dist_diff(&sd, &surface(&gutted, &ctxs));
            let gutted_bpb = gutted.bits_per_byte(held);
            assert!(
                lane_worth > 1e-2,
                "TEETH: losing the continuation lane must move the read, else this test is blind: {lane_worth:e}"
            );

            // ── TEETH 2: B genuinely contributes. If merging B were a no-op, "merged == direct"
            //    would be trivially true.
            let b_only_moved = max_dist_diff(&surface(&a.reader(), &ctxs), &sd);
            assert!(
                b_only_moved > 1e-3,
                "TEETH: B must move the read off A-only: {b_only_moved:e}"
            );

            let mut m = CountLM::new(order);
            m.merge(&a);
            m.merge(&b);
            assert_eq!(
                m.signature(),
                direct.signature(),
                "the ledger merges (the part that always worked)"
            );
            let rm = m.reader();
            let merged_diff = max_dist_diff(&sd, &surface(&rm, &ctxs));
            let bm = rm.bits_per_byte(held);

            // fold(A) then merge(B) on top — the incremental-training shape.
            let mut inc = CountLM::new(order);
            inc.fold(t1);
            inc.merge(&b);
            let ri = inc.reader();
            let inc_diff = max_dist_diff(&sd, &surface(&ri, &ctxs));

            // merging a lone model into an EMPTY one must reproduce that model exactly.
            let mut solo = CountLM::new(order);
            solo.merge(&b);
            let rb = b.reader();
            let solo_diff = max_dist_diff(&surface(&rb, &ctxs), &surface(&solo.reader(), &ctxs));

            println!(
                "order={order} probes={} | merge max|dist diff|={merged_diff:.6e} bits/byte {bd:.6} -> {bm:.6} \
                 | incremental={inc_diff:.6e} | into-empty={solo_diff:.6e} \
                 | (lane blanked: {lane_worth:.6e}, bits/byte {gutted_bpb:.6})",
                ctxs.len()
            );

            assert_eq!(
                merged_diff, 0.0,
                "fold(A)⊕fold(B) must read identically to fold(A∪B)"
            );
            assert_eq!(bd, bm, "held-out bits/byte identical: {bd} vs {bm}");
            assert_eq!(rd.floor, rm.floor, "the KN floor is carried by the merge");
            assert_eq!(rd.d, rm.d, "the KN discounts are carried by the merge");
            assert_eq!(
                inc_diff, 0.0,
                "fold(A) then merge(B) reads identically to fold(A∪B)"
            );
            assert_eq!(
                bd,
                ri.bits_per_byte(held),
                "incremental bits/byte identical"
            );
            assert_eq!(
                solo_diff, 0.0,
                "merge into empty reproduces the model exactly"
            );
            assert_eq!(
                rb.bits_per_byte(held),
                solo.reader().bits_per_byte(held),
                "into-empty bits/byte identical"
            );

            // the read is a real measure everywhere, not a degenerate all-floor surface.
            for (c, p) in ctxs.iter().zip(&sd) {
                let s: f64 = p.iter().sum();
                assert!(
                    s.is_finite() && s > 0.0,
                    "dist({c:?}) must be a finite positive measure: {s}"
                );
            }
        }
    }

    /// **The merged read does not depend on merge order or on how many shards there were.** The
    /// token twin's `link` was written last-write-wins, which made the stored value a function of
    /// the fold schedule and — via `current_num_threads()` chunking — of the machine's core count.
    /// `CountLM` has no schedule-sensitive state to have that problem, and this pins it: a
    /// partition into 1, 2, 3, 5 and 7 shards, merged ascending and descending, must all land on
    /// the byte-identical read of the unpartitioned fold.
    #[test]
    fn the_merged_read_is_order_free_and_shard_count_free() {
        let text: Vec<u8> = "the cat sat on the mat, abracadabra; a rose is a rose is a rose. \
                             quixotic zebras vex the xylophone player, the cat naps on the mat. "
            .repeat(24)
            .into_bytes();
        let held = b"the cat sat on the mat and a rose is a rose; quixotic zebras nap.";

        for &order in &[4usize, 8, 12] {
            let ctxs = every_context(&[&text], order);
            let mut full = CountLM::new(order);
            full.fold(&text);
            let rf = full.reader();
            let sf = surface(&rf, &ctxs);
            let bf = rf.bits_per_byte(held);

            for &n in &[1usize, 2, 3, 5, 7] {
                let shards: Vec<CountLM> = (0..n)
                    .map(|s| {
                        let mut sh = CountLM::new(order);
                        sh.fold_range(&text, s * text.len() / n, (s + 1) * text.len() / n);
                        sh
                    })
                    .collect();

                // ── TEETH: each shard alone must read differently from the whole, or "the shards
                //    reassemble" is a statement about nothing. (n == 1 is the identity case.)
                if n > 1 {
                    let partial = max_dist_diff(&sf, &surface(&shards[0].reader(), &ctxs));
                    assert!(
                        partial > 1e-3,
                        "TEETH: shard 0 of {n} must be genuinely partial: {partial:e}"
                    );
                }

                let mut asc = CountLM::new(order);
                for sh in &shards {
                    asc.merge(sh);
                }
                let mut desc = CountLM::new(order);
                for sh in shards.iter().rev() {
                    desc.merge(sh);
                }
                let (ra, rr) = (asc.reader(), desc.reader());
                let (da, dr) = (
                    max_dist_diff(&sf, &surface(&ra, &ctxs)),
                    max_dist_diff(&sf, &surface(&rr, &ctxs)),
                );
                println!(
                    "order={order} shards={n} probes={} | ascending={da:.6e} descending={dr:.6e} \
                     | bits/byte {bf:.6} / {:.6} / {:.6}",
                    ctxs.len(),
                    ra.bits_per_byte(held),
                    rr.bits_per_byte(held)
                );
                assert_eq!(
                    asc.signature(),
                    full.signature(),
                    "{n} shards: the ledger reassembles"
                );
                assert_eq!(
                    da, 0.0,
                    "{n} shards merged ascending must read as the whole fold"
                );
                assert_eq!(
                    dr, 0.0,
                    "{n} shards merged descending must read as the whole fold"
                );
                assert_eq!(
                    max_dist_diff(&surface(&ra, &ctxs), &surface(&rr, &ctxs)),
                    0.0,
                    "merge order is free"
                );
                assert_eq!(
                    bf,
                    ra.bits_per_byte(held),
                    "{n} shards ascending: bits/byte identical"
                );
                assert_eq!(
                    bf,
                    rr.bits_per_byte(held),
                    "{n} shards descending: bits/byte identical"
                );
            }
        }
    }

    /// **`signature()` is not an exactness certificate for the READ, and never was.** It digests
    /// `(total, non-zero entries)` of the counts only. In `token_countlm.rs` a merge that dropped
    /// the entire `link` half of the model reported an *identical* signature while reading
    /// 2.9e-1 away in `dist` and +427% in bits/token — it structurally could not see the fault.
    ///
    /// `CountLM` currently has no state outside `flat`, so signature-equality does imply
    /// read-equality *today*. That is a property of the present design, not of the check, and this
    /// test records the difference: a matched signature is compatible with a moved read even
    /// within the counts alone. Anyone adding auxiliary read state to `CountLM` must add a
    /// digest for it (the twin's `link_signature`) rather than trusting this one.
    #[test]
    fn signature_matching_does_not_certify_the_read() {
        // Same total, same live-entry count, different read: signature is not injective.
        let (mut x, mut y) = (CountLM::new(1), CountLM::new(1));
        x.flat.add((1, pack(b"a"), b'x' as u16), 3);
        x.flat.add((1, pack(b"a"), b'y' as u16), 5);
        y.flat.add((1, pack(b"a"), b'x' as u16), 5);
        y.flat.add((1, pack(b"a"), b'y' as u16), 3);
        assert_eq!(
            x.signature(),
            y.signature(),
            "identical signatures — the check is satisfied"
        );
        let (px, py) = (x.reader().dist(b"a"), y.reader().dist(b"a"));
        let moved = max_dist_diff(&[px], &[py]);
        assert!(
            moved > 1e-3,
            "yet the read differs by {moved:e} — signature() certified nothing"
        );
        assert!(
            px[b'x' as usize] < px[b'y' as usize],
            "x prefers 'y' (count 5)"
        );
        assert!(
            py[b'x' as usize] > py[b'y' as usize],
            "y prefers 'x' (count 5) — opposite argmax"
        );

        // And the positive half: for CountLM as it stands, `Reader` IS a pure function of `flat`,
        // so an equal ledger does give an equal read. This is what makes the merge tests above
        // come out at exactly 0.0, and it is the invariant a future `link`-like field would break.
        let t: &[u8] = b"the cat sat on the mat; a rose is a rose. quixotic zebras vex ZZQQ.";
        let (mut p, mut q) = (CountLM::new(6), CountLM::new(6));
        p.fold(t);
        q.merge(&p);
        assert_eq!(p.signature(), q.signature(), "same ledger");
        let ctxs = every_context(&[t], 6);
        assert_eq!(
            max_dist_diff(&surface(&p.reader(), &ctxs), &surface(&q.reader(), &ctxs)),
            0.0,
            "same read"
        );
    }

    /// `p_true_all` is the probability behind `bits_per_byte`: its `-mean(log2)` agrees, every entry is in (0, 1],
    /// and for a fixed context the true-byte probability sums to 1 over the 256 bytes.
    #[test]
    fn p_true_matches_bits_per_byte_and_normalizes() {
        let train: &[u8] =
            b"the cat sat on the mat; a rose is a rose. the cat sat again, and the mat stayed.";
        let held: &[u8] = b"the rose sat on a mat; quixotic zebras.";
        for order in [3usize, 6] {
            let mut lm = CountLM::new(order);
            lm.fold(train);
            let r = lm.reader();
            let p = r.p_true_all(held);
            assert_eq!(p.len(), held.len() - 1);
            assert!(
                p.iter().all(|&x| x > 0.0 && x <= 1.0),
                "p_true must be in (0, 1]"
            );
            let bits = -p.iter().map(|x| x.log2()).sum::<f64>() / p.len() as f64;
            assert!(
                (bits - r.bits_per_byte(held)).abs() < 1e-12,
                "{bits} vs {}",
                r.bits_per_byte(held)
            );
            let ctx = &held[..order];
            let total: f64 = (0..=255u8).map(|b| r.p_true(ctx, b)).sum();
            assert!((total - 1.0).abs() < 1e-9, "sums to {total}");
        }
    }

    /// A small trained byte model for the `.seed` hardening tests.
    #[cfg(feature = "codec")]
    fn seed_model() -> CountLM {
        let mut m = CountLM::new(3);
        m.fold(b"abracadabra the cat sat on the mat, the cat sat; abracadabra again");
        m
    }

    /// Whether two models hold identical counts (the group inverse cancels every key).
    #[cfg(feature = "codec")]
    fn same_counts(a: &CountLM, b: &CountLM) -> bool {
        let mut d = a.clone();
        d.unfold(b);
        d.signature() == (0, 0) && a.signature() == b.signature() && a.order() == b.order()
    }

    /// A new `.seed` round-trips as `Verified`; cut at every offset it is an `Err` and never a panic; and a
    /// flipped byte anywhere in it (magic, codec stream or trailer) is an `Err`, never a different model.
    #[cfg(feature = "codec")]
    #[test]
    fn seed_truncation_and_flips_are_errors() {
        let m = seed_model();
        let b = m.seed_bytes();
        assert!(b.starts_with(SEED_MAGIC));
        let (back, how) = CountLM::from_seed_bytes_checked(&b).unwrap();
        assert_eq!(how, Integrity::Verified);
        assert!(same_counts(&m, &back));
        for cut in 0..b.len() {
            let r = std::panic::catch_unwind(|| CountLM::from_seed_bytes(&b[..cut]).is_err());
            assert_eq!(
                r.ok(),
                Some(true),
                "truncation at {cut} must be an Err, not a panic"
            );
        }
        for i in 0..b.len() {
            for bit in [0x01u8, 0x80] {
                let mut bad = b.clone();
                bad[i] ^= bit;
                let r = std::panic::catch_unwind(|| CountLM::from_seed_bytes(&bad).is_err());
                assert_eq!(
                    r.ok(),
                    Some(true),
                    "flip of bit {bit:#x} at {i} must be an Err"
                );
            }
        }
    }

    /// An old `.seed` (the bare codec stream, no trailer) loads exactly as before and says it is unchecked;
    /// cut at every offset it never panics (a cut that leaves a decodable stream is an `Err` on the payload
    /// length, or loads a model, but it cannot panic or over-allocate).
    #[cfg(feature = "codec")]
    #[test]
    fn old_seed_loads_unchecked_and_truncation_never_panics() {
        let m = seed_model();
        let old = hashtrinity::codec::compress(&m.seed_payload());
        let (back, how) = CountLM::from_seed_bytes_checked(&old).unwrap();
        assert_eq!(how, Integrity::Unchecked);
        assert!(same_counts(&m, &back));
        for cut in 0..old.len() {
            let r = std::panic::catch_unwind(|| CountLM::from_seed_bytes(&old[..cut]).is_ok());
            assert!(r.is_ok(), "old seed cut at {cut} panicked");
        }
        assert!(CountLM::from_seed_bytes(&[0xff; 12]).is_err());
        assert!(CountLM::from_seed_bytes(&[]).is_err());
    }

    /// The payload parser refuses what the bytes cannot back: an entry count far beyond the data (which used
    /// to size a table from it), an out-of-range order, and an out-of-range entry, in a sealed seed that
    /// passes the checksum.
    #[cfg(feature = "codec")]
    #[test]
    fn seed_payload_counts_and_ranges_are_validated() {
        let seal = |payload: &[u8]| {
            let mut out = SEED_MAGIC.to_vec();
            out.extend_from_slice(&hashtrinity::codec::compress(payload));
            crate::integrity::seal(&mut out);
            out
        };
        let mut p = seed_model().seed_payload();
        assert!(CountLM::from_seed_bytes(&seal(&p)).is_ok());
        let mut huge = p.clone();
        huge[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        let e = CountLM::from_seed_bytes(&seal(&huge))
            .err()
            .expect("a huge entry count");
        assert!(e.to_string().contains("entry count"), "{e}");
        let mut order0 = p.clone();
        order0[7] = 0;
        assert!(CountLM::from_seed_bytes(&seal(&order0)).is_err());
        order0[7] = 200;
        assert!(CountLM::from_seed_bytes(&seal(&order0)).is_err());
        p[16] = 0; // first entry's order byte
        assert!(CountLM::from_seed_bytes(&seal(&p)).is_err());
    }
}
