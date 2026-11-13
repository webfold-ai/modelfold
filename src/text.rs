//! text — merged module.
//!
//! Was 3 sibling files (bpe.rs, tokenizer.rs, ctc.rs), one subsystem
//! split across separate names. Each is now an inline submodule:
//! `crate::text::<name>`. Same items, same tests, one file.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

pub mod bpe {
    //! BPE / MDL tokenizer — the description-basis merge fold (`Tokenization.lean`).
    //!
    //! A tokenizer is a canonicalizing transform on the description basis (`KolmogorovClosure`): greedily
    //! merge the adjacent pair whose merge lowers the description length most. `Tokenization.desc_change_of_merge`
    //! gives the exact criterion — `occ · gain − dictBits` — and BPE's classic "most frequent pair" is its
    //! `gain ≈ const` approximation (merge count = `occ`). This trainer merges by frequency (the tractable
    //! surrogate) over character symbols, tracking the pair→word inverted index for O(touched) updates, and
    //! reports the two things the derivation predicts diverge across scripts: FERTILITY (chars/token) and the
    //! bits/char a bigram model over the tokens achieves. Char-level (not byte-level) so fertility is directly
    //! chars/token and the UTF-8 byte tax is reported separately (it is the encoding layer, not the linguistic).
    //!
    //! **Every keyed accumulator here is a `apeiron` fold.** An adjacent pair `(a,b)` packs into one
    //! `u64` coordinate ([`pk`], injective on `u32×u32`), so the pair counts, the pair→word inverted index
    //! and the encode-time merge ranks are all `CoordMap` — the key regenerates from the slot and is never
    //! stored, and the read is an exact coordinate compare instead of `SipHash13` over 8 bytes. Gated and
    //! measured by `examples/bpe_trinity_ab.rs`, which runs the pre-conversion implementation beside this   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
    //! one in one process: the token stream is bit-identical on 466 065 tokens of real text, encode is
    //! ~1.2×, train ~1.0×. That harness also found something the std version was hiding: `Merge::Pmi`'s
    //! score is not monotone in the count, so its merge list depended on the order the words are visited —
    //! which the old std map drew from a per-instance `RandomState`, making the old Pmi tokenizer
    //! irreproducible against itself in the same process.
    //!
    //! **`[ORDER-FREE]` — and first-seen ids only FROZE that, they did not fix it.** Word ids in first-seen
    //! order made the trainer reproducible run-to-run while leaving the result a function of the corpus's
    //! ENUMERATION rather than of its word multiset. `examples/order_gate.rs` shows the difference: replay
    //! the same word multiset under 16 permutations and, before the two changes below, `Frequency` produced
    //! 16/16 different token streams and `Pmi` 15/16. Two changes make the trainer a function of the
    //! multiset — codepoint-ordered base ids (the heap's `(score, (a,b))` tie-break now runs on a key the
    //! data carries, not on an enumeration artefact) and one round-final heap push per touched pair (see
    //! the `touched` set) — after which the same gate reads 0/16 and 0/16. The deferred push also made
    //! training **4.9× faster** (enwik8 4 MB, 8192 vocab: 1.82 s → 0.37 s), because the intermediate-count
    //! pushes it removes were pure heap traffic.

    // The merge PRIORITY QUEUE is not a keyed fold: it is ordered by score and pops a max, it is never
    // addressed by key, and it deliberately holds STALE duplicates that the lazy recompute-at-pop discards.
    // A `Table` is a key→value fold with no order; forcing this into one would mean re-scoring every pair
    // every merge (O(pairs) instead of O(edges·log)). The keyed halves of this file — the pair counts, the
    // inverted index, the merge ranks, the char ids, the per-merge dedup — ARE folds, and are `apeiron`.
    use std::collections::BinaryHeap; // LOOP-EXEMPT: the merge priority queue — ordered, not keyed (above)

    use apeiron::map::hashtrinity::{Coord, CoordMap, Table};

    /// **The pair coordinate.** An adjacent symbol pair `(a, b)` packs into one `u64` as `(a << 32) | b` —
    /// INJECTIVE by construction on `u32 × u32`, so the pair *is* its own 64-bit address. That makes every
    /// pair-keyed table here a [`CoordMap`] (`Regen`): the key is regenerated from the slot it sits in and
    /// **never stored**, and the read is an exact coordinate compare — no `SipHash13`, no key array.
    #[inline]
    fn pk(a: u32, b: u32) -> u64 {
        ((a as u64) << 32) | b as u64
    }

    /// The inverse of [`pk`] — recovers `(a, b)` from the packed coordinate (used when iterating a
    /// pair-keyed table, whose keys the `Regen` store regenerates rather than holds).
    #[inline]
    fn unpk(k: u64) -> (u32, u32) {
        ((k >> 32) as u32, k as u32)
    }

    /// A pretokenized word, used as a table key. A `Vec<u32>` is neither an integer nor a byte slice, so it
    /// has no `Coord`; the sequence gets the SAME fold `apeiron` uses for tuples — `c ← c·PHI ⊕ xᵢ`
    /// (`impl Coord for (A,B,C)`) — extended from a fixed arity to a sequence. The fold has no inverse, so
    /// keys are STORED (`Table`, not `CoordMap`) and every read is `get_exact`, which compares the stored
    /// key; the one write path additionally asserts that no two distinct words share a coordinate.
    #[derive(PartialEq, Eq)]
    struct WordKey(Vec<u32>);

    impl Coord for WordKey {
        #[inline]
        fn coord(&self) -> u64 {
            self.0.iter().fold(0u64, |c, &x| {
                c.wrapping_mul(apeiron::map::hashtrinity::PHI) ^ x as u64
            })
        }
    }

    /// How to pick the next merge. `Frequency` is classic BPE (the `gain ≈ const` surrogate — fast, lazy
    /// heap). `Pmi` merges the pair of maximum MDL gain `occ · pmi` (`Tokenization.gain_eq_pmi`: the
    /// per-occurrence gain IS the pointwise mutual information `log₂(occ·N / (fₐ·f_b))`) — the co-occurrence
    /// structure `SpectralFold.couplingFromPairs` accumulates, so the tokenizer and the spectral embedding
    /// are driven by the same fold. Corrects frequency's over-merging of frequent-but-uninformative pairs.
    #[derive(Clone, Copy, PartialEq)]
    pub enum Merge {
        Frequency,
        Pmi,
    }

    /// A trained BPE tokenizer: the ordered merge list + the symbol table (id → its character string).
    pub struct Bpe {
        /// `sym[id]` = the string of characters this symbol expands to (a token's content).
        pub sym: Vec<Vec<char>>,
        /// The learned merges in order: `(a, b) → new id`. Applied greedily, they re-segment any text.
        pub merges: Vec<((u32, u32), u32)>,
        /// id of the first base character (base symbols are `0..base`).
        pub base: u32,
        /// `pk(a,b) → new id`, the encode-time rank lookup. Pair-keyed ⇒ `CoordMap`: no key stored.
        merge_rank: CoordMap<u64, u32>,
        /// `char as u32 → base id`. A codepoint is already its own address (`impl Coord for char`), and it
        /// round-trips, so this is a `CoordMap` too — the key array is gone.
        char_id: CoordMap<u32, u32>,
    }

    /// A word: its symbol sequence and corpus frequency (BPE operates on the unique-word multiset).
    struct Word {
        syms: Vec<u32>,
        freq: i64,
    }

    impl Bpe {
        /// Train BPE by frequency (classic) — see [`Bpe::train_with`].
        pub fn train(text: &str, n_merges: usize, max_chunk: usize) -> Bpe {
            Bpe::train_with(text, n_merges, max_chunk, Merge::Frequency)
        }

        /// **Train BPE to `n_merges` merges** over `text`, char-level, selecting each merge by `crit`.
        /// Pretokenizes on whitespace (and caps runaway runs at `max_chunk` so scripts without spaces stay
        /// tractable), then greedily merges — by frequency (lazy heap) or by MDL gain `occ·pmi` (co-occurrence
        /// scan) — delta-updating an inverted pair→word index. `Pmi` tracks per-symbol totals + the token
        /// count `N` so the gain `occ · log₂(occ·N/(fₐ·f_b))` is exact against the CURRENT distribution.
        pub fn train_with(text: &str, n_merges: usize, max_chunk: usize, crit: Merge) -> Bpe {
            // **Base char ids are CODEPOINT-ORDERED, not first-seen** (`[ORDER-FREE]`). The merge heap is
            // keyed `(score, (a, b))`, so equal-scoring pairs are separated by their symbol IDS — and while
            // that is a total order (the heap pop is deterministic), a first-seen id is a function of the
            // ENUMERATION, not of the corpus: permute the words of the same text and every id is renamed,
            // so the tie falls the other way and the learned merge list — hence the segmentation, not just
            // the numbering — changes. Measured before this change, on the same word multiset shuffled 16
            // ways: `Frequency` 16/16 and `Pmi` 15/16 produced a DIFFERENT token stream. The codepoint is a
            // key the data already carries, so ordering by it makes the base ids a function of the character
            // set; every merged id is then minted in merge order, so the whole vocabulary follows by
            // induction. One extra pass over `text` and a sort of the (tiny) charset.
            let mut chars: Vec<char> = Vec::new();
            {
                let mut seen: CoordMap<u32, ()> = CoordMap::coordinate();
                let note = |c: char, chars: &mut Vec<char>, seen: &mut CoordMap<u32, ()>| {
                    if seen.get(&(c as u32)).is_none() {
                        seen.put(c as u32, ());
                        chars.push(c);
                    }
                };
                note(MARKER, &mut chars, &mut seen); // the word-boundary marker always exists
                for c in text.chars() {
                    if !c.is_whitespace() {
                        note(c, &mut chars, &mut seen);
                    }
                }
            }
            chars.sort_unstable();
            let mut char_id: CoordMap<u32, u32> = CoordMap::coordinate();
            let mut sym: Vec<Vec<char>> = Vec::with_capacity(chars.len());
            for (i, &c) in chars.iter().enumerate() {
                char_id.put(c as u32, i as u32);
                sym.push(vec![c]);
            }
            // a pure lookup now — every base char was minted above.
            let id_of = |c: char, _sym: &mut Vec<Vec<char>>, m: &mut CoordMap<u32, u32>| -> u32 {
                m.get(&(c as u32)).copied().unwrap_or(0)
            };
            // the word-boundary marker (SentencePiece `▁`): prepended to each word so boundaries survive the
            // flat token stream — detokenize replaces it with a space.
            let marker = id_of(MARKER, &mut sym, &mut char_id);
            // Pretokenize into the unique-word multiset. The fold is `insert_with(word, 1, +)` — the count
            // face over word keys — but the merge loop needs a STABLE small integer per word (the inverted
            // index stores word ids), so the one fold is split into its two carriers: `widx` holds
            // word → id (the map face) and `words[id].freq` holds the count. Same multiset, and the ids are
            // now first-seen order rather than a hash order, i.e. deterministic across runs.
            let mut widx: Table<WordKey, usize> = Table::new();
            let mut words: Vec<Word> = Vec::new();
            let mut cur: Vec<u32> = Vec::new();
            let push_word =
                |cur: &mut Vec<u32>, widx: &mut Table<WordKey, usize>, words: &mut Vec<Word>| {
                    if cur.is_empty() {
                        return;
                    }
                    let k = WordKey(std::mem::take(cur));
                    // `get_exact` compares the stored key, so a hit is the SAME word, never a coordinate alias.
                    if let Some(&i) = widx.get_exact(&k) {
                        words[i].freq += 1;
                        return;
                    }
                    // A miss under `get_exact` that is a HIT under the coordinate-only `get` is a fold collision
                    // (two distinct words at one address) — the one failure the stored-key encoding cannot fix.
                    // Assert it at load time rather than silently merging two words' statistics.
                    assert!(
                        widx.get(&k).is_none(),
                        "WordKey coordinate collision: two distinct words share an address"
                    );
                    let i = words.len();
                    words.push(Word {
                        syms: k.0.clone(),
                        freq: 1,
                    });
                    widx.put(k, i);
                };
            for c in text.chars() {
                if c.is_whitespace() {
                    push_word(&mut cur, &mut widx, &mut words);
                } else {
                    if cur.is_empty() {
                        cur.push(marker); // start each word with the boundary marker
                    }
                    let sid = id_of(c, &mut sym, &mut char_id);
                    cur.push(sid);
                    if cur.len() >= max_chunk {
                        push_word(&mut cur, &mut widx, &mut words);
                    }
                }
            }
            push_word(&mut cur, &mut widx, &mut words);
            drop(widx); // the word→id map has done its job; the merge loop addresses words by id
            let base = sym.len() as u32;

            // initial pair counts + inverted index (pair → the word ids containing it). Both are pair-keyed
            // folds: `counts` is `insert_with(pk, freq, +)` (the count face, `add`) and `where_` is
            // `insert_with(pk, [wi], append)` (the graph face, `push`) — one packed coordinate, no key stored.
            let mut counts: CoordMap<u64, i64> = CoordMap::coordinate();
            let mut where_: CoordMap<u64, Vec<usize>> = CoordMap::coordinate();
            for (wi, w) in words.iter().enumerate() {
                for p in w.syms.windows(2) {
                    let key = pk(p[0], p[1]);
                    counts.add(key, w.freq);
                    where_.push(key, wi);
                }
            }
            // per-symbol totals + the token count N (the marginals the PMI criterion needs).
            let mut sym_count: Vec<i64> = vec![0; sym.len()];
            let mut total_n: i64 = 0;
            for w in &words {
                for &s in &w.syms {
                    sym_count[s as usize] += w.freq;
                }
                total_n += w.syms.len() as i64 * w.freq;
            }
            // one i64-priority heap for BOTH criteria: count for Frequency, scaled occ·pmi for Pmi. The lazy
            // recompute-at-pop (below) makes PMI as fast as frequency BPE — O(edges·log) not O(pairs) per merge.
            let mut heap: BinaryHeap<(i64, (u32, u32))> = counts // LOOP-EXEMPT: the priority queue (see the `use`)
                .iter()
                .map(|(k, &c)| {
                    let (x, y) = unpk(k); // `Regen`: the key is regenerated from the slot, not stored
                    (score_of(crit, c, x, y, &sym_count, total_n), (x, y))
                })
                .collect();

            let mut merges: Vec<((u32, u32), u32)> = Vec::new();
            let mut merge_rank: CoordMap<u64, u32> = CoordMap::coordinate();

            for _ in 0..n_merges {
                // lazy pop: recompute the pair's CURRENT priority (its count/marginals may have shifted since
                // it was pushed); if it dropped, re-push at the true value and retry — so we never merge a pair
                // below its recomputed priority. Exact for Frequency: a pair's LAST write in a round carries
                // the round-final count, so the heap always holds that pair's true priority, and every stale
                // entry is either repaired here or discarded by the `c <= 0` test — the merge list does not
                // depend on the order words are visited. Near-exact for Pmi: `occ·pmi` is not monotone in
                // `occ`, so a stale-low entry can outrank its own true score and the order DOES leak in
                // (~0.04 % of tokens; see the module doc). Word ids are first-seen, so it is at least fixed.
                let pair = loop {
                    let Some((stored, p)) = heap.pop() else {
                        break None;
                    };
                    let c = counts.count(&pk(p.0, p.1)); // total read: an absent pair reads as the identity 0
                    if c <= 0 {
                        continue;
                    }
                    let cur = score_of(crit, c, p.0, p.1, &sym_count, total_n);
                    if cur < stored {
                        heap.push((cur, p));
                        continue;
                    }
                    break Some(p);
                };
                let Some(pair) = pair else { break };
                let pair_k = pk(pair.0, pair.1);
                let occ = counts.count(&pair_k);
                let new_id = sym.len() as u32;
                let mut content = sym[pair.0 as usize].clone();
                content.extend_from_slice(&sym[pair.1 as usize]);
                sym.push(content);
                // maintain per-symbol totals: the merge removes `occ` of each part, adds `occ` of the new sym.
                sym_count[pair.0 as usize] -= occ;
                sym_count[pair.1 as usize] -= occ;
                sym_count.push(occ);
                total_n -= occ;
                merge_rank.put(pair_k, new_id);
                merges.push((pair, new_id));

                // apply the merge only in the words that contain it (the inverted index).
                let wis = where_.remove(&pair_k).unwrap_or_default();
                // the dedup: `CoordMap<usize, ()>` occupancy — a word id is its own address, so this set
                // stores NO key and no value, just the coordinate line. Small and rebuilt per merge: the
                // shape where the coordinate table is furthest ahead of a `SipHash13` std set (TRINITY-PLAN
                // §1 measured 3.71x at n=16 with many constructions, against 1.50x for one big build).
                let mut seen: CoordMap<usize, ()> = CoordMap::coordinate();
                // **The touched set — one heap push per pair per merge, at the ROUND-FINAL count**
                // (`[ORDER-FREE]`). Pushing inside `adj` published a pair's INTERMEDIATE count once per
                // word that touched it, so the pushed scores were a function of the order `wis` visits the
                // words. For `Frequency` that is harmless (the last push of the round carries the final
                // count and the lazy pop repairs every lower one). For `Pmi` it is not: `occ·pmi` is not
                // monotone in `occ`, so an intermediate-count entry can score ABOVE the pair's true score,
                // and the pop only repairs entries that are too HIGH relative to *their own* pair — a
                // stale-high entry is accepted, and which stale entries exist depends on the word order.
                // Deferring the push to the end of the round makes the heap's contents a function of the
                // word MULTISET. Cost is one `CoordMap<u64,()>` per merge and strictly FEWER pushes.
                let mut touched: CoordMap<u64, ()> = CoordMap::coordinate();
                for wi in wis {
                    if seen.get(&wi).is_some() {
                        continue;
                    }
                    seen.put(wi, ());
                    let w = &mut words[wi];
                    let f = w.freq;
                    let mut i = 0;
                    let mut out: Vec<u32> = Vec::with_capacity(w.syms.len());
                    let s = &w.syms;
                    while i < s.len() {
                        if i + 1 < s.len() && s[i] == pair.0 && s[i + 1] == pair.1 {
                            // update neighbour pair counts: (prev,a)->(prev,new), (b,next)->(new,next).
                            if let Some(&prev) = out.last() {
                                adj(&mut counts, &mut touched, (prev, pair.0), -f);
                                adj(&mut counts, &mut touched, (prev, new_id), f);
                                where_.push(pk(prev, new_id), wi);
                            }
                            if i + 2 < s.len() {
                                let next = s[i + 2];
                                adj(&mut counts, &mut touched, (pair.1, next), -f);
                                adj(&mut counts, &mut touched, (new_id, next), f);
                                where_.push(pk(new_id, next), wi);
                            }
                            out.push(new_id);
                            i += 2;
                        } else {
                            out.push(s[i]);
                            i += 1;
                        }
                    }
                    w.syms = out;
                }
                counts.remove(&pair_k);
                // the deferred publish: each touched pair enters the heap ONCE, at its round-final count.
                // Iteration order of `touched` is irrelevant — the priority queue is a multiset under a total
                // order on `(i64, (u32, u32))`, so its pop sequence is a function of what went in, not of
                // when. (This is `Web.preduceAt_schedule_free` applied to the push: the accumulator is
                // order-free, so the schedule is free.)
                for (k, _) in touched.iter() {
                    let c = counts.count(&k);
                    if c > 0 {
                        let (x, y) = unpk(k);
                        heap.push((score_of(crit, c, x, y, &sym_count, total_n), (x, y)));
                    }
                }
            }
            Bpe {
                sym,
                merges,
                base,
                merge_rank,
                char_id,
            }
        }

        /// Re-segment a word (character-symbol sequence) by greedily applying the learned merges in rank
        /// order — the standard BPE encode. Returns the token-id sequence.
        fn encode_word(&self, chars: &[char]) -> Vec<u32> {
            // start from base char ids, marker first (each word begins with the boundary marker, as trained).
            let mut ids: Vec<u32> = Vec::with_capacity(chars.len() + 1);
            if let Some(&m) = self.char_id.get(&(MARKER as u32)) {
                ids.push(m);
            }
            for &c in chars {
                if let Some(&id) = self.char_id.get(&(c as u32)) {
                    ids.push(id);
                }
            }
            // repeatedly apply the lowest-rank applicable merge.
            loop {
                let mut best: Option<(u32, usize)> = None; // (merge new_id via rank, position)
                for i in 0..ids.len().saturating_sub(1) {
                    // the hot read: one packed coordinate per adjacent pair, no key compare, no SipHash.
                    if let Some(&nid) = self.merge_rank.get(&pk(ids[i], ids[i + 1])) {
                        if best.map_or(true, |(b, _)| nid < b) {
                            best = Some((nid, i));
                        }
                    }
                }
                let Some((nid, pos)) = best else { break };
                ids[pos] = nid;
                ids.remove(pos + 1);
            }
            ids
        }

        /// Tokenize a whole text into token ids (pretokenize the same way, then encode each word).
        pub fn encode(&self, text: &str) -> Vec<u32> {
            let mut out = Vec::new();
            let mut cur: Vec<char> = Vec::new();
            for c in text.chars() {
                if c.is_whitespace() {
                    if !cur.is_empty() {
                        out.extend(self.encode_word(&cur));
                        cur.clear();
                    }
                } else {
                    cur.push(c);
                }
            }
            if !cur.is_empty() {
                out.extend(self.encode_word(&cur));
            }
            out
        }

        /// Vocab size (base chars + merges).
        pub fn vocab(&self) -> usize {
            self.sym.len()
        }

        /// The number of characters a token expands to (its content length) — for the bits/char accounting.
        pub fn tok_chars(&self, id: u32) -> usize {
            self.sym[id as usize].len()
        }

        /// The character string a token expands to (`detok` at one token — `Tokenization.detok` = concatenation).
        pub fn tok_str(&self, id: u32) -> String {
            self.sym[id as usize].iter().collect()
        }

        /// **Detokenize (Piece 2)** — a token stream back to text: concatenate the pieces
        /// (`Tokenization.compose_lossless`) and turn each word-boundary marker `▁` back into a space. The
        /// inverse of [`Bpe::encode`], word boundaries restored from the markers the tokens carry.
        pub fn decode(&self, ids: &[u32]) -> String {
            let mut out = String::new();
            for &id in ids {
                out.push_str(&self.tok_str(id));
            }
            out.replace(MARKER, " ").trim_start().to_string()
        }
    }

    /// The word-boundary marker (SentencePiece `▁`, U+2581) — prepended to each word so the flat token stream
    /// keeps word boundaries; [`Bpe::decode`] turns it back into a space.
    const MARKER: char = '\u{2581}';

    /// Adjust a pair count and push its (criterion-scored) priority onto the lazy heap. The adjustment is
    /// the count fold `insert_with(pk, d, +)` — `d < 0` is the exact UNLEARN of an occurrence, subtraction
    /// in ℤ, the same monoid.
    ///
    /// The heap push needs the RESULTING total, and there is no `get_mut` to read it back from — so the
    /// merge closure itself yields it: `f` runs only on a hit, and an absent key reads as the identity `0`,
    /// so seeding `v = d` covers the miss exactly. **One probe**, where reading it back with a second `get`
    /// (or std's `entry` + a re-read) would be two. The total must be exact, not an estimate: the lazy pop
    /// only repairs priorities that are too HIGH, so an under-stated push would demote the pair for good.
    fn adj(
        counts: &mut CoordMap<u64, i64>,
        touched: &mut CoordMap<u64, ()>,
        key: (u32, u32),
        d: i64,
    ) {
        let k = pk(key.0, key.1);
        counts.insert_with(k, d, |new, old| new + old);
        touched.insert_with(k, (), |n, _| n);
    }

    /// The heap priority of a pair `(x,y)` with count `cnt`: the raw count for `Frequency`, or the MDL gain
    /// `occ·pmi = cnt·log₂(cnt·N/(fx·fy))` (`Tokenization.gain_eq_pmi`) as a scaled i64 fixed-point for `Pmi`.
    /// PMI is computed against the CURRENT marginals `sym_count`/`total_n` (tracked incrementally per merge).
    fn score_of(crit: Merge, cnt: i64, x: u32, y: u32, sym_count: &[i64], total_n: i64) -> i64 {
        match crit {
            Merge::Frequency => cnt,
            Merge::Pmi => {
                let fx = sym_count[x as usize].max(1) as f64;
                let fy = sym_count[y as usize].max(1) as f64;
                let pmi = (cnt as f64 * total_n.max(1) as f64 / (fx * fy)).log2();
                (cnt as f64 * pmi * 256.0).clamp(i64::MIN as f64, i64::MAX as f64) as i64
            }
        }
    }
}

pub mod ctc {
    //! CTC forward–backward — soft alignment `γ̂`, dep-free, log-space.
    //!
    //! **Vendored** from `peregrine-unsloth/platonic/src/ctc.rs` (itself ported dep-free from   CITATION-EXEMPT: `peregrine-unsloth`, a tree outside `fold`
    //! `vocalize-rs::ctc`), unchanged but for these docs: it has no dependencies, and `platonic` lives
    //! outside this workspace, so copying the small self-contained module is the same call already made
    //! for `Song/Foundation.lean` in `apeiron/proof`. One CTC, shared.
    //!
    //! What this is *for* here: a count model has no gradient, so [`ctc_loss`]'s `grad_logits` is not
    //! the point — [`ctc_targets`] is. It returns the per-frame occupancy `γ̂[t][k] = P(label k at frame
    //! t | the whole transcript)`, marginalized over **every** alignment by the α/β DP in `O(T·L)`. That
    //! is the exact quantity a hand-rolled alignment (uniform character pitch, a hand-picked band) only
    //! guesses at, and it is why the alignment is *marginalized, not searched*: a beam explores a subset
    //! of alignments exponentially to approximate what this computes in closed form.

    // ═══════════════════════════════════════════════════════════════════════════
    // CTC forward–backward — the STT `targets` (soft alignment γ̂), dep-free, log-space
    // ═══════════════════════════════════════════════════════════════════════════
    //
    // `-log p(target|input)` + its analytical gradient `d(loss)/d(logits)` via the α/β DP. The DP is
    // itself the proven decode collapse (UNIVERSAL_COLLAPSE: the alignment is picked/marginalized, not
    // searched). The per-frame occupancy
    //
    //     γ̂[t][k] = softmax(logits)[t][k] − grad[t][k]
    //
    // is the SOFT-ALIGNMENT TARGET the STT head is fit to: the CTC gradient is `softmax − γ̂`, so its
    // critical point (grad = 0 ⇔ `softmax = γ̂`) is exactly the G4 collapse `U·dB = B·dU`. Ported dep-free
    // from `vocalize-rs::ctc` (one CTC, shared; f64 to match Tensor).
    //
    // HONEST: γ̂ depends on the current logits — the head↔γ̂ fixed point is the recognition-training detail.
    // This module supplies γ̂ for a given head (the collapse); it does NOT assert a one-shot solve.

    /// CTC blank symbol index.
    pub const BLANK: usize = 0;

    /// Loss and gradient for one (logits, target) pair.
    pub struct CtcOutput {
        /// `-log p(target | input)`.
        pub loss: f64,
        /// `d(loss)/d(logit)`, shape `T x V`.
        pub grad_logits: Vec<Vec<f64>>,
    }

    fn logaddexp(a: f64, b: f64) -> f64 {
        if a == f64::NEG_INFINITY {
            return b;
        }
        if b == f64::NEG_INFINITY {
            return a;
        }
        let m = a.max(b);
        m + ((a - m).exp() + (b - m).exp()).ln()
    }

    fn log_softmax_rows(logits: &[Vec<f64>]) -> Vec<Vec<f64>> {
        logits
            .iter()
            .map(|row| {
                let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let lse = m + row.iter().map(|&x| (x - m).exp()).sum::<f64>().ln();
                row.iter().map(|&x| x - lse).collect()
            })
            .collect()
    }

    /// CTC loss `-log p(target | input)` and gradient w.r.t. the logits. `logits`: `T x V` (un-normalized);
    /// `target`: label ids in `1..V` (no blanks).
    pub fn ctc_loss(logits: &[Vec<f64>], target: &[usize]) -> CtcOutput {
        let t_len = logits.len();
        assert!(t_len > 0, "empty logits");
        let v = logits[0].len();
        let u = target.len();
        assert!(u > 0, "empty target");
        assert!(
            target.iter().all(|&l| l != BLANK && l < v),
            "bad target label"
        );

        let lp = log_softmax_rows(logits);
        let s_len = 2 * u + 1;
        let lab = |s: usize| -> usize {
            if s % 2 == 0 {
                BLANK
            } else {
                target[s / 2]
            }
        };
        let neg = f64::NEG_INFINITY;

        // forward α
        let mut alpha = vec![vec![neg; s_len]; t_len];
        alpha[0][0] = lp[0][BLANK];
        if s_len > 1 {
            alpha[0][1] = lp[0][lab(1)];
        }
        for t in 1..t_len {
            for s in 0..s_len {
                let mut a = alpha[t - 1][s];
                if s >= 1 {
                    a = logaddexp(a, alpha[t - 1][s - 1]);
                }
                if s >= 2 && lab(s) != BLANK && lab(s) != lab(s - 2) {
                    a = logaddexp(a, alpha[t - 1][s - 2]);
                }
                alpha[t][s] = a + lp[t][lab(s)];
            }
        }
        let log_p = logaddexp(
            alpha[t_len - 1][s_len - 1],
            if s_len >= 2 {
                alpha[t_len - 1][s_len - 2]
            } else {
                neg
            },
        );

        // backward β
        let mut beta = vec![vec![neg; s_len]; t_len];
        beta[t_len - 1][s_len - 1] = lp[t_len - 1][BLANK];
        if s_len >= 2 {
            beta[t_len - 1][s_len - 2] = lp[t_len - 1][lab(s_len - 2)];
        }
        for t in (0..t_len - 1).rev() {
            for s in 0..s_len {
                let mut b = beta[t + 1][s];
                if s + 1 < s_len {
                    b = logaddexp(b, beta[t + 1][s + 1]);
                }
                if s + 2 < s_len && lab(s) != BLANK && lab(s) != lab(s + 2) {
                    b = logaddexp(b, beta[t + 1][s + 2]);
                }
                beta[t][s] = b + lp[t][lab(s)];
            }
        }

        // grad = softmax − occupancy
        let mut grad = vec![vec![0.0f64; v]; t_len];
        for t in 0..t_len {
            let mut occ = vec![neg; v];
            for s in 0..s_len {
                let k = lab(s);
                occ[k] = logaddexp(occ[k], alpha[t][s] + beta[t][s] - lp[t][k]);
            }
            for k in 0..v {
                let softmax_k = lp[t][k].exp();
                let occ_k = if occ[k] == neg {
                    0.0
                } else {
                    (occ[k] - log_p).exp()
                };
                grad[t][k] = softmax_k - occ_k;
            }
        }

        CtcOutput {
            loss: -log_p,
            grad_logits: grad,
        }
    }

    /// The CTC soft-alignment occupancy `γ̂[t][k] = softmax(logits)[t][k] − grad[t][k]` — the per-frame
    /// char-posterior TARGET the STT head is fit to (its critical point is `softmax = γ̂`, the G4 collapse).
    pub fn ctc_targets(logits: &[Vec<f64>], target: &[usize]) -> Vec<Vec<f64>> {
        let out = ctc_loss(logits, target);
        logits
            .iter()
            .zip(out.grad_logits.iter())
            .map(|(row, g)| {
                let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let lse = m + row.iter().map(|&x| (x - m).exp()).sum::<f64>().ln();
                row.iter()
                    .zip(g.iter())
                    .map(|(&x, &gk)| (x - lse).exp() - gk)
                    .collect()
            })
            .collect()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn fixture() -> (Vec<Vec<f64>>, [usize; 2]) {
            (
                vec![
                    vec![0.1, 0.5, 0.2],
                    vec![0.3, 0.2, 0.6],
                    vec![0.2, 0.7, 0.1],
                    vec![0.4, 0.1, 0.5],
                ],
                [1, 2],
            )
        }

        #[test]
        fn loss_finite_and_grad_sums_to_zero() {
            let (logits, tgt) = fixture();
            let out = ctc_loss(&logits, &tgt);
            assert!(out.loss.is_finite() && out.loss > 0.0);
            for row in &out.grad_logits {
                assert!(
                    row.iter().sum::<f64>().abs() < 1e-9,
                    "grad row must sum to 0"
                );
            }
        }

        #[test]
        fn gradient_matches_finite_differences() {
            let logits = vec![
                vec![0.10, 0.50, 0.20, -0.3],
                vec![0.30, 0.20, 0.60, 0.1],
                vec![0.20, 0.70, 0.10, 0.0],
                vec![0.40, 0.10, 0.50, 0.2],
                vec![-0.1, 0.30, 0.20, 0.4],
            ];
            let target = [1usize, 3, 2];
            let out = ctc_loss(&logits, &target);
            let eps = 1e-4;
            let mut max_err = 0.0f64;
            for t in 0..logits.len() {
                for k in 0..logits[0].len() {
                    let mut lp = logits.clone();
                    let mut lm = logits.clone();
                    lp[t][k] += eps;
                    lm[t][k] -= eps;
                    let num =
                        (ctc_loss(&lp, &target).loss - ctc_loss(&lm, &target).loss) / (2.0 * eps);
                    max_err = max_err.max((num - out.grad_logits[t][k]).abs());
                }
            }
            assert!(max_err < 1e-3, "analytical grad vs finite-diff: {max_err}");
        }

        /// γ̂ is a per-frame distribution (sums to 1) — it's the soft-alignment target for the head.
        #[test]
        fn gamma_targets_are_distributions() {
            let (logits, tgt) = fixture();
            let g = ctc_targets(&logits, &tgt);
            for row in &g {
                let s: f64 = row.iter().sum();
                assert!((s - 1.0).abs() < 1e-9, "γ̂ frame should sum to 1, got {s}");
                assert!(row.iter().all(|&p| p > -1e-9), "γ̂ should be non-negative");
            }
        }
    }
}
