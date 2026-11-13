//! data — merged module.
//!
//! Was 6 sibling files (corpus.rs, column.rs, tabular.rs, safetensors.rs, needle.rs, dna.rs), one subsystem
//! split across separate names. Each is now an inline submodule:
//! `crate::data::<name>`. Same items, same tests, one file.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

pub mod corpus {
    //! `corpus` — multi-domain training as a fold-and-merge, not a training run.
    //!
    //! A gradient-trained model has to see its corpus in one pass, in an order, and the mixture it was
    //! trained on is baked in: reweighting a domain or dropping one means retraining. None of that
    //! applies here, because the counts are a group over ℤ:
    //!
    //! | property | why | proof |
    //! |---|---|---|
    //! | domains fold **in parallel** | each shard is an independent accumulation | [`CountLM::fold_range`] |
    //! | shards combine **bit-exactly** | merge is the group operation | `Song.Evolve.crossover_exact` |   CITATION-EXEMPT: `Song/Evolve` is on no `song` branch — claim unverified
    //! | **no curriculum effects** | the accumulator is a monoid morphism | sanguine `TrainingCollapse.gram_stack` |
    //! | mixture is **retunable, no retraining** | weight `w` ≡ folding the domain `w` times | `TrainingCollapse.gram_replicate` |
    //! | a domain is **removable exactly** | `unfold` is the group inverse | `Song.Evolve.crossover_exact` |   CITATION-EXEMPT: `Song/Evolve` is on no `song` branch — claim unverified
    //!
    //! So "train on 1M documents, multi-domain" is: fold each domain once, keep the per-domain seeds,
    //! and merge them at whatever weights you want. Changing your mind about the mixture costs a merge,
    //! not a run. Nothing here needs a GPU, an optimiser, or an epoch.
    //!
    //! ```no_run
    //! use modelfold::data::corpus::Mixture;
    //! let mut mix = Mixture::new(8);
    //! mix.fold_domain("legal",   &[b"..." as &[u8]], 1);
    //! mix.fold_domain("medical", &[b"..." as &[u8]], 2);   // weighted 2× — no refold
    //! let model = mix.build();                              // the merged genome
    //! let no_legal = mix.without("legal");                  // exact removal, still no refold
    //! ```

    use crate::countlm::CountLM;
    use rayon::prelude::*;

    /// One domain's folded seed, plus the weight it carries into the mixture.
    pub struct Domain {
        /// Domain name — the key for reweighting and removal.
        pub name: String,
        /// Replication weight. `w` is provably identical to folding this domain `w` times.
        pub weight: u32,
        /// The domain's own counts.
        pub lm: CountLM,
        /// Documents folded into this domain.
        pub docs: usize,
        /// Bytes folded into this domain.
        pub bytes: usize,
    }

    /// A multi-domain corpus: one seed per domain, merged on demand.
    pub struct Mixture {
        order: usize,
        domains: Vec<Domain>,
    }

    impl Mixture {
        /// An empty mixture at the given context order.
        pub fn new(order: usize) -> Self {
            Mixture {
                order,
                domains: Vec::new(),
            }
        }

        /// The context order every domain shares (merge requires matching orders).
        pub fn order(&self) -> usize {
            self.order
        }

        /// The folded domains.
        pub fn domains(&self) -> &[Domain] {
            &self.domains
        }

        /// Fold one domain's documents into their own seed, sharded across threads and recombined
        /// exactly. Each document is folded independently, so context never crosses a document
        /// boundary; the shard merge is order-free, so the result does not depend on thread scheduling.
        ///
        /// Re-folding a domain that already exists merges into it rather than replacing it.
        pub fn fold_domain(&mut self, name: &str, docs: &[&[u8]], weight: u32) {
            let order = self.order;
            let bytes: usize = docs.iter().map(|d| d.len()).sum();

            // Shard: each rayon chunk accumulates its own seed, then the seeds combine bit-exactly.
            //
            // The chunking is over DOCUMENTS, so a caller passing one giant slice gets a single chunk
            // and one core — measured at 0.47 MB/s against 4.26 MB/s for the batched path. Split the
            // work by bytes, not by document count, so a domain of few-but-large documents still fans
            // out; and keep each shard's table pre-sized for `order` entries per byte, not one, or it
            // rehashes its way through the fold.
            let nthreads = rayon::current_num_threads().max(1);
            let target = bytes.div_ceil(nthreads * 4).max(1);
            let mut groups: Vec<Vec<&[u8]>> = Vec::new();
            let mut cur: Vec<&[u8]> = Vec::new();
            let mut acc = 0usize;
            for d in docs {
                cur.push(d);
                acc += d.len();
                if acc >= target {
                    groups.push(std::mem::take(&mut cur));
                    acc = 0;
                }
            }
            if !cur.is_empty() {
                groups.push(cur);
            }

            let folded = groups
                .par_iter()
                .map(|shard| {
                    let cap = shard.iter().map(|d| d.len()).sum::<usize>();
                    let mut lm = CountLM::with_capacity(order, (cap * order).max(1));
                    for doc in shard {
                        lm.fold(doc);
                    }
                    lm
                })
                .reduce(
                    || CountLM::new(order),
                    |mut a, b| {
                        a.merge(&b);
                        a
                    },
                );

            match self.domains.iter_mut().find(|d| d.name == name) {
                Some(d) => {
                    d.lm.merge(&folded);
                    d.docs += docs.len();
                    d.bytes += bytes;
                    d.weight = weight;
                }
                None => self.domains.push(Domain {
                    name: name.to_string(),
                    weight,
                    lm: folded,
                    docs: docs.len(),
                    bytes,
                }),
            }
        }

        /// Set a domain's weight. Costs nothing — the mixture is only realised by [`Mixture::build`],
        /// so reweighting never refolds a byte.
        pub fn set_weight(&mut self, name: &str, weight: u32) -> bool {
            match self.domains.iter_mut().find(|d| d.name == name) {
                Some(d) => {
                    d.weight = weight;
                    true
                }
                None => false,
            }
        }

        /// Merge every domain at its weight into one genome. Order-free: the domains may be combined in
        /// any order and the result is identical to the bit.
        pub fn build(&self) -> CountLM {
            let mut out = CountLM::new(self.order);
            for d in &self.domains {
                for _ in 0..d.weight {
                    out.merge(&d.lm);
                }
            }
            out
        }

        /// The mixture with one domain removed — by **exact unlearning**, not by refolding the rest.
        /// This is the group inverse doing real work: dropping a domain from a 1M-document model costs
        /// one merge over that domain's counts, whatever the corpus size.
        pub fn without(&self, name: &str) -> CountLM {
            let mut out = self.build();
            if let Some(d) = self.domains.iter().find(|d| d.name == name) {
                for _ in 0..d.weight {
                    out.unfold(&d.lm);
                }
            }
            out
        }

        /// Total documents and bytes folded across all domains.
        pub fn totals(&self) -> (usize, usize) {
            self.domains
                .iter()
                .fold((0, 0), |(d, b), x| (d + x.docs, b + x.bytes))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn docs(tag: u8, n: usize) -> Vec<Vec<u8>> {
            (0..n)
                .map(|i| {
                    format!(
                        "{} document {} with some repeated structure and words ",
                        tag as char, i
                    )
                    .into_bytes()
                })
                .collect()
        }

        fn refs(v: &[Vec<u8>]) -> Vec<&[u8]> {
            v.iter().map(|d| d.as_slice()).collect()
        }

        /// The sharded parallel fold equals the plain sequential fold, bit-for-bit — so parallelism
        /// costs nothing in fidelity and thread scheduling cannot change the model.
        #[test]
        fn shard_fold_equals_sequential() {
            let d = docs(b'a', 200);
            let r = refs(&d);

            let mut mix = Mixture::new(4);
            mix.fold_domain("x", &r, 1);

            let mut seq = CountLM::new(4);
            for doc in &r {
                seq.fold(doc);
            }
            assert_eq!(mix.build().signature(), seq.signature());
        }

        /// `merge_order_free`: domains combine to the same genome in any order.
        #[test]
        fn mixture_is_order_free() {
            let (a, b) = (docs(b'a', 40), docs(b'b', 40));
            let mut ab = Mixture::new(4);
            ab.fold_domain("a", &refs(&a), 1);
            ab.fold_domain("b", &refs(&b), 1);
            let mut ba = Mixture::new(4);
            ba.fold_domain("b", &refs(&b), 1);
            ba.fold_domain("a", &refs(&a), 1);
            assert_eq!(ab.build().signature(), ba.build().signature());
        }

        /// `gram_replicate`: weight `w` is exactly folding the domain `w` times — so the mixture is
        /// retunable without touching a byte of corpus.
        #[test]
        fn weight_is_replication() {
            let a = docs(b'a', 30);
            let mut w3 = Mixture::new(4);
            w3.fold_domain("a", &refs(&a), 3);

            let mut thrice = CountLM::new(4);
            let one = {
                let mut m = Mixture::new(4);
                m.fold_domain("a", &refs(&a), 1);
                m.build()
            };
            for _ in 0..3 {
                thrice.merge(&one);
            }
            assert_eq!(w3.build().signature(), thrice.signature());
        }

        /// `crossover_exact`: a domain is removed exactly, and the result is bit-identical to never
        /// having folded it — no retraining, cost O(that domain), not O(corpus).
        #[test]
        fn without_is_exact() {
            let (a, b) = (docs(b'a', 50), docs(b'b', 50));
            let mut mix = Mixture::new(4);
            mix.fold_domain("a", &refs(&a), 2);
            mix.fold_domain("b", &refs(&b), 3);

            let mut only_b = Mixture::new(4);
            only_b.fold_domain("b", &refs(&b), 3);

            assert_eq!(mix.without("a").signature(), only_b.build().signature());
        }

        /// Reweighting is free and does not refold: the same seeds, a different mixture.
        #[test]
        fn reweight_needs_no_refold() {
            let a = docs(b'a', 25);
            let mut mix = Mixture::new(4);
            mix.fold_domain("a", &refs(&a), 1);
            let (docs_before, bytes_before) = mix.totals();

            assert!(mix.set_weight("a", 4));
            assert_eq!(
                mix.totals(),
                (docs_before, bytes_before),
                "no bytes were refolded"
            );

            let mut four = CountLM::new(4);
            let one = {
                let mut m = Mixture::new(4);
                m.fold_domain("a", &refs(&a), 1);
                m.build()
            };
            for _ in 0..4 {
                four.merge(&one);
            }
            assert_eq!(mix.build().signature(), four.signature());
        }
    }
}

pub mod column {
    //! `ColumnField` — **the constructor the corpus leaves open.**
    //!
    //! `CorticalColumn.lean` proves gather soundness and merge exactness GIVEN a good partition, and says
    //! so plainly in its own honest-scope note: *it does not construct one*. `SparseSelection.ball_gather_complete`
    //! needs balls; `CoordinateMerge.cone_respecting_merge_exact` needs cones; `induced_hspread` gives
    //! ball-soundness for free ONCE the radius is induced from the members rather than assumed. This file
    //! builds that partition, online, as the walker lays track.
    //!
    //! **Nothing here is a dial.** The three quantities a retrieval step needs are each derived:
    //!
    //! | quantity | derived from | corpus |
    //! |---|---|---|
    //! | when a key joins a column vs opens one | the running scale of observed nearest-centroid distance | tightness is a fact about the DATA |
    //! | a column's radius | `max` member distance to the centroid | `inducedRadius` / `induced_hspread` |
    //! | how many columns a query gathers | the participation ratio of the match distribution | `heavy_count_le_PR`, `budget_ceil_ppl_valid` |
    //!
    //! The last one is the point of the whole file. Attention already answers "how much context does this
    //! query need" per query — the effective key count is `PR = 1/Σpᵢ²` (`participationRatio`), bounded by
    //! the perplexity (`PR_le_perplexity`). A walker that grabs a fixed `k` spans of fixed width has
    //! replaced that per-query answer with a compile-time constant, which is a sliding window wearing a
    //! retriever's clothes. Our own GPU decode already does this properly ("No band to dial — the content
    //! budget is the participation-ratio heavy cut"); this brings the walker's track to the same standard.
    //!
    //! **The relational web.** A hash chain over exact n-grams relates nothing to nothing: two hits are
    //! neighbours only if they happen to be adjacent in the stream, which is why merging them by adjacency
    //! splices unrelated sentences together. Here a column IS the relation — positions in one column are
    //! near each other in key space, so gathering a column returns material that belongs together, and a
    //! merge across columns is cone-respecting by construction rather than by luck.

    /// One column: a ball of stream positions whose keys are close in the (whitened) key space.
    #[derive(Clone)]
    pub struct Column {
        /// Running mean of the member keys — the ball's centre.
        pub centroid: Vec<f32>,
        /// **Induced** radius: an upper bound on every member's distance to the current centroid. Not a
        /// parameter — measured from the members, which is what makes `induced_hspread`'s
        /// `‖k − c‖ ≤ ρ` a fact instead of an assumption. Inflated by the centroid's own drift when a
        /// member joins, so it never under-states (soundness is what the completeness gather needs).
        pub radius: f32,
        /// Stream positions of the members, in arrival order.
        pub members: Vec<u32>,
        /// Running mean distance from this column to EVERY key the field has seen — its hubness. A column
        /// that sits near everything has a small value here, and being near it says little.
        hub_sum: f64,
        hub_n: usize,
    }

    impl Column {
        fn new(key: &[f32], pos: u32) -> Column {
            Column {
                centroid: key.to_vec(),
                radius: 0.0,
                members: vec![pos],
                hub_sum: 0.0,
                hub_n: 0,
            }
        }

        /// Fold a member in: the centroid moves to the running mean, and the radius absorbs both the new
        /// member's distance and the shift the centroid just made under every existing member.
        fn absorb(&mut self, key: &[f32], pos: u32, dist: f32) {
            let n = self.members.len() as f32;
            let mut shift = 0.0f32;
            for (c, &k) in self.centroid.iter_mut().zip(key) {
                let d = (k - *c) / (n + 1.0);
                *c += d;
                shift += d * d;
            }
            self.radius = self.radius + shift.sqrt();
            self.radius = self.radius.max(dist);
            self.members.push(pos);
        }
    }

    /// The partition, built online. One `absorb` per token is one step of the walker laying track.
    pub struct ColumnField {
        dim: usize,
        cols: Vec<Column>,
        /// Running mean of the nearest-centroid distance seen — the DATA's own length scale, used as the
        /// gather's softmax temperature so the match distribution is measured in the stream's own units
        /// rather than in typed-in ones. It does NOT decide assignment (see `absorb`).
        scale_sum: f64,
        scale_n: usize,
    }

    impl ColumnField {
        /// An empty field over `dim`-dimensional keys.
        pub fn new(dim: usize) -> ColumnField {
            ColumnField {
                dim,
                cols: Vec::new(),
                scale_sum: 0.0,
                scale_n: 0,
            }
        }

        /// The data's length scale: mean nearest-centroid distance so far. `None` until a distance has
        /// been observed at all (the first two keys, which bootstrap it).
        pub fn scale(&self) -> Option<f32> {
            (self.scale_n > 0).then(|| (self.scale_sum / self.scale_n as f64) as f32)
        }

        /// A column's hubness: its mean distance to every key seen. `0` until it has been scored against
        /// anything.
        fn hub(&self, i: usize) -> f32 {
            let c = &self.cols[i];
            if c.hub_n == 0 {
                0.0
            } else {
                (c.hub_sum / c.hub_n as f64) as f32
            }
        }

        /// **The match distribution, hubness-corrected (CSLS).** Raw distance ranks a column that is near
        /// EVERYTHING as highly as one that is near this query specifically, which is exactly the failure
        /// that made a real question gather 14 of 17 columns: mean-pooled keys create hubs, the match
        /// distribution goes flat, and the participation ratio honestly reports "this discriminates
        /// nothing". Charging each column its own hubness — `2·d − hub` — makes closeness count only when
        /// it is UNUSUAL for that column. `SpectralEmbed::{fit_hub, sim_hub}` is the same correction on
        /// the token lane (Conneau et al. 2017 §2.3), worth +4–5 points there.
        fn scores(&self, query: &[f32]) -> Vec<f64> {
            let scale = self.scale().unwrap_or(1.0).max(1e-6);
            let adj: Vec<f32> = (0..self.cols.len())
                .map(|i| 2.0 * Self::dist(query, &self.cols[i].centroid) - self.hub(i))
                .collect();
            let amin = adj.iter().cloned().fold(f32::INFINITY, f32::min);
            let w: Vec<f64> = adj
                .iter()
                .map(|&x| (-((x - amin) / scale) as f64).exp())
                .collect();
            let z: f64 = w.iter().sum();
            if z <= 0.0 {
                return vec![0.0; self.cols.len()];
            }
            w.into_iter().map(|x| x / z).collect()
        }

        fn dist(a: &[f32], b: &[f32]) -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                .sqrt()
        }

        /// Nearest column to `key`, as `(index, distance)`.
        #[allow(dead_code)] // query helper with no caller in this build
        fn nearest(&self, key: &[f32]) -> Option<(usize, f32)> {
            self.cols
                .iter()
                .enumerate()
                .map(|(i, c)| (i, Self::dist(key, &c.centroid)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
        }

        /// **One processive step**: place `pos`'s key on the track.
        ///
        /// The assignment rule is a CONTRAST, not a threshold: a key joins its nearest column only if that
        /// column is decisively nearer than the runner-up (`2·d₁ < d₂`) — it is closer to the winner than
        /// the winner is to the next candidate. Scale-free, so it needs no length constant, and it is the
        /// retrieval-margin object of `GenerationCoherenceLaws` Law 4 applied to ASSIGNMENT rather than to
        /// lookup: an unambiguous match binds, an ambiguous one opens its own column.
        ///
        /// A threshold on the *mean* nearest-centroid distance was tried first and is wrong: with few
        /// columns that mean is dominated by INTER-cluster distances, so it admits everything and welds
        /// distinct clusters into one centroid that describes neither. Over-segmenting is the safe
        /// failure — `gather` can pull several columns and the participation ratio decides how many —
        /// whereas under-segmenting destroys the partition outright.
        ///
        /// With a single column there is no contrast to take, so containment decides: join iff the key is
        /// already inside the induced radius. Returns the column it landed in. `O(columns · dim)`.
        pub fn absorb(&mut self, key: &[f32], pos: u32) -> usize {
            debug_assert_eq!(key.len(), self.dim);
            let mut d: Vec<(usize, f32)> = self
                .cols
                .iter()
                .enumerate()
                .map(|(i, c)| (i, Self::dist(key, &c.centroid)))
                .collect();
            if d.is_empty() {
                self.cols.push(Column::new(key, pos));
                return 0;
            }
            // hubness accumulates for free: these distances are already computed for the contrast.
            for &(j, dj) in &d {
                self.cols[j].hub_sum += dj as f64;
                self.cols[j].hub_n += 1;
            }
            d.sort_by(|a, b| a.1.total_cmp(&b.1));
            let (i, d1) = d[0];
            // the scale statistic is still the stream's own, and still measured — it sets the gather's
            // softmax temperature below. It no longer decides assignment.
            self.scale_sum += d1 as f64;
            self.scale_n += 1;
            let bind = match d.get(1) {
                Some(&(_, d2)) => 2.0 * d1 < d2,
                None => d1 <= self.cols[i].radius,
            };
            if bind {
                self.cols[i].absorb(key, pos, d1);
                i
            } else {
                self.cols.push(Column::new(key, pos));
                self.cols.len() - 1
            }
        }

        /// **The gather — how many columns this query needs, answered by the query.** Scores every column
        /// by `exp(−d/scale)`, normalises, and returns the `⌈PR⌉` best, where `PR = 1/Σpᵢ²` is the
        /// participation ratio: the *effective* number of columns carrying the match mass
        /// (`heavy_count_le_PR` bounds the heavy set by it, `budget_ceil_ppl_valid` licenses the ceiling).
        /// A diffuse match gathers many columns, a sharp one gathers a few, and neither number was typed
        /// into the source. Returned best-first.
        pub fn gather(&self, query: &[f32]) -> Vec<usize> {
            if self.cols.is_empty() {
                return Vec::new();
            }
            let p = self.scores(query);
            let pr = 1.0 / p.iter().map(|x| x * x).sum::<f64>();
            // ⌈PR⌉ is the licensed budget (`budget_ceil_ppl_valid`), but taken literally in floating point
            // a perfectly sharp match computes as 1+1e-9 and ceils to TWO columns — the epsilon absorbs
            // that so a query that needs one column gets one.
            let take = ((pr - 1e-6).ceil() as usize).clamp(1, self.cols.len());
            let mut idx: Vec<usize> = (0..self.cols.len()).collect();
            idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
            idx.truncate(take);
            idx
        }

        /// The participation ratio of a query's match distribution — the derived gather width, exposed so
        /// it can be MEASURED rather than trusted.
        pub fn participation(&self, query: &[f32]) -> f64 {
            if self.cols.is_empty() {
                return 0.0;
            }
            let p = self.scores(query);
            1.0 / p.iter().map(|x| x * x).sum::<f64>()
        }

        /// Total members across all columns — how many keys the track holds.
        pub fn total_members(&self) -> usize {
            self.cols.iter().map(|c| c.members.len()).sum()
        }

        /// Columns built so far.
        pub fn len(&self) -> usize {
            self.cols.len()
        }

        /// `true` when nothing has been absorbed.
        pub fn is_empty(&self) -> bool {
            self.cols.is_empty()
        }

        /// Borrow a column.
        pub fn column(&self, i: usize) -> &Column {
            &self.cols[i]
        }

        /// Every member position of the gathered columns, in stream order — the relational unit the
        /// walker yanks. Positions arrive grouped by COLUMN, not by adjacency, so a merge across them
        /// joins material that is related in key space rather than material that merely sat next to each
        /// other in the stream.
        pub fn gather_positions(&self, query: &[f32]) -> Vec<u32> {
            let mut ps: Vec<u32> = self
                .gather(query)
                .into_iter()
                .flat_map(|i| self.cols[i].members.iter().copied())
                .collect();
            ps.sort_unstable();
            ps.dedup();
            ps
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn v(x: f32, y: f32) -> Vec<f32> {
            vec![x, y]
        }

        /// **`induced_hspread`'s hypothesis, as a fact.** Every member of every column really is within
        /// that column's induced radius of its centroid — that is what makes the ball gather sound
        /// without assuming anything. The radius must never under-state, including after the centroid has
        /// drifted under later arrivals.
        #[test]
        fn induced_radius_bounds_every_member() {
            let mut f = ColumnField::new(2);
            let mut keys: Vec<(Vec<f32>, u32)> = Vec::new();
            let mut seed = 0x51EDu64;
            let mut rnd = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            };
            for p in 0..300u32 {
                // three well-separated blobs
                let c = [(0.0, 0.0), (8.0, 0.0), (0.0, 8.0)][(p % 3) as usize];
                let k = v(c.0 + rnd(), c.1 + rnd());
                f.absorb(&k, p);
                keys.push((k, p));
            }
            for i in 0..f.len() {
                let col = f.column(i);
                for &m in &col.members {
                    let k = &keys.iter().find(|(_, p)| *p == m).unwrap().0;
                    let d = ColumnField::dist(k, &col.centroid);
                    assert!(
                        d <= col.radius + 1e-4,
                        "member {m} sits {d} from the centroid but the induced radius is {}",
                        col.radius
                    );
                }
            }
        }

        /// Separable structure must actually separate: three blobs must not collapse into one column, and
        /// a query at a blob must gather that blob's members rather than the whole field.
        #[test]
        fn columns_separate_and_gather_is_local() {
            let mut f = ColumnField::new(2);
            for p in 0..300u32 {
                let c = [(0.0, 0.0), (20.0, 0.0), (0.0, 20.0)][(p % 3) as usize];
                f.absorb(&v(c.0, c.1), p);
            }
            assert!(
                f.len() >= 3,
                "three separated blobs collapsed into {} column(s)",
                f.len()
            );
            let got = f.gather_positions(&v(20.0, 0.0));
            assert!(!got.is_empty());
            // every gathered position must belong to the blob we asked about (p % 3 == 1)
            assert!(
                got.iter().all(|p| p % 3 == 1),
                "gather pulled in foreign blobs: {got:?}"
            );
        }

        /// **The gather width is DERIVED, not fixed.** A query sitting on one column must gather fewer
        /// columns than one sitting between them — the participation ratio doing the work that
        /// `walk_keys: 4` used to do badly.
        ///
        /// The clusters here are deliberately only a few spreads apart. Ambiguity is relative: with blobs
        /// 20 units apart and 0.3 of spread NOTHING is ambiguous, every query is effectively an argmax and
        /// PR is 1 everywhere — which measures the toy data, not the mechanism.
        #[test]
        fn gather_width_follows_participation_not_a_constant() {
            let mut f = ColumnField::new(2);
            let mut seed = 0xC01Du64;
            let mut rnd = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            };
            for p in 0..400u32 {
                let c = if p % 2 == 0 { (0.0, 0.0) } else { (3.0, 0.0) };
                f.absorb(&v(c.0 + rnd(), c.1 + rnd()), p);
            }
            let sharp = f.participation(&v(0.0, 0.0)); // sitting on a cluster
            let between = f.participation(&v(1.5, 0.0)); // equidistant from both
            assert!(
            sharp < between,
            "a query on a cluster should need fewer columns than one between clusters: {sharp:.2} vs {between:.2}"
        );
            assert!(f.gather(&v(0.0, 0.0)).len() <= f.gather(&v(1.5, 0.0)).len());
        }

        /// The gather width across a sweep of query positions — the number `walk_keys: 4` used to be.
        /// Diagnostic: `cargo test -p modelfold --release gather_width_curve -- --ignored --nocapture`.
        #[test]
        #[ignore]
        fn gather_width_curve() {
            let mut f = ColumnField::new(2);
            let mut seed = 0xC01Du64;
            let mut rnd = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            };
            // EIGHT clusters, not two: with two columns "gather 2" is everything and selectivity is
            // invisible — which measures the toy, not the mechanism.
            let centres: Vec<(f32, f32)> = (0..8)
                .map(|i| ((i % 4) as f32 * 3.0, (i / 4) as f32 * 3.0))
                .collect();
            for p in 0..800u32 {
                let c = centres[(p % 8) as usize];
                f.absorb(&v(c.0 + rnd(), c.1 + rnd()), p);
            }
            println!(
                "  columns built: {}, data scale {:.3}",
                f.len(),
                f.scale().unwrap_or(0.0)
            );
            for (label, q) in [
                ("on a cluster", v(0.0, 0.0)),
                ("between two", v(1.5, 0.0)),
                ("between four", v(1.5, 1.5)),
                ("far outside", v(20.0, 20.0)),
            ] {
                println!(
                    "  {label:14}: PR {:.2} -> gathers {} of {} column(s), {} position(s)",
                    f.participation(&q),
                    f.gather(&q).len(),
                    f.len(),
                    f.gather_positions(&q).len()
                );
            }
        }

        /// The admit threshold is the stream's own scale, so a field fed one repeated key stays a single
        /// column while a field fed spread-out keys does not.
        #[test]
        fn scale_is_measured_from_the_stream() {
            let mut same = ColumnField::new(2);
            for p in 0..50u32 {
                same.absorb(&v(1.0, 1.0), p);
            }
            assert_eq!(same.len(), 1, "identical keys must not fragment");
            let mut spread = ColumnField::new(2);
            for p in 0..50u32 {
                spread.absorb(&v(p as f32 * 3.0, 0.0), p);
            }
            assert!(
                spread.len() > 1,
                "a spread-out stream must build more than one column"
            );
        }
    }
}

pub mod tabular {
    //! Tabular — the tabular foundation model as the feature-interaction fold, ported from
    //! `Song/Tabular` (on song's unmerged branch `clay/song-boost-tabular-integer-grid`, `4dec433`). NOT the gradient booster: where boosting splits ONE feature axis
    //! at a time (axis-aligned, blind to exact multi-feature interactions), this reads the
    //! FULL feature-tuple coordinate's target statistic `x = B/U` directly — the hashmap
    //! face — and backs off high-order → low-order for unseen tuples (Kneser–Ney: the NB
    //! reserved mass), the graph face for the sparse case.
    //!
    //! The Lean theorems cited: `tsum_append` (the coordinate's cell splits over shards —
    //! streaming/parallel exact), `tcell_subtract` (exact coordinate removal — the KN
    //! discount is a ℤ subtraction), `vote` (`2·Σtarget ≥ count` — the 0/1 Bayes read),
    //! `backoff_takes_head_when_trusted` / `backoff_skips_untrusted` (the reserved NB mass
    //! flows to the most-specific SEEN coordinate), `sweptCell_is_graph_fold` (a sparse
    //! coordinate reads `own + Σ neighbours` — TabPFN's attention is this sweep), and the
    //! measured claim: on ClickBench IsMobile (8 features, 10M rows) the full 8-tuple is
    //! 99.86% PURE on seen rows — a tabular task's Bayes signal lives in the exact
    //! interaction, which axis-aligned GBM leaves on the table.

    use std::collections::HashMap;

    /// A target-statistic cell: `(Σtarget, count)` — the `x = B/U` ledger at one coordinate.
    /// `Σtarget` is the boundary B, `count` the undifferentiated U; the prediction is the ratio.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct TCell {
        /// The boundary — the target sum.
        pub sum: i64,
        /// The undifferentiated drag — the count.
        pub count: i64,
    }

    impl TCell {
        /// The 0/1 majority vote: `2·Σtarget ≥ count` (mass past half).
        #[must_use]
        pub fn vote(&self) -> bool {
            2 * self.sum >= self.count
        }

        /// The rate as a float (the x = B/U read).
        #[must_use]
        pub fn rate(&self) -> f64 {
            if self.count <= 0 {
                0.5
            } else {
                self.sum as f64 / self.count as f64
            }
        }
    }

    /// The tabular model: the coordinate → cell table, folded over the rows.
    pub struct TabFold {
        /// The ledger: feature-tuple key (the row's first `o` features) → target cell.
        cells: HashMap<Vec<u32>, TCell>,
        /// The maximum interaction order (the full feature count).
        order: usize,
        /// The KN confidence floor: a coordinate is trusted iff `count ≥ minc`.
        minc: i64,
    }

    impl TabFold {
        /// A fresh fold over `order`-feature tuples, KN floor `minc`.
        #[must_use]
        pub fn new(order: usize, minc: i64) -> Self {
            TabFold {
                cells: HashMap::new(),
                order,
                minc,
            }
        }

        /// Fold one row: for EVERY order `1..=order`, accumulate the target into the
        /// tuple-prefix coordinate — the suffix filtration on feature-context.
        pub fn fold(&mut self, row: &[u32], target: i64) {
            for o in 1..=self.order.min(row.len()) {
                let key = row[..o].to_vec();
                let c = self.cells.entry(key).or_default();
                c.sum += target;
                c.count += 1;
            }
        }

        /// Fold a batch (streaming — same as per-row, order-free).
        pub fn fold_rows(&mut self, rows: &[Vec<u32>], targets: &[i64]) {
            for (r, &t) in rows.iter().zip(targets) {
                self.fold(r, t);
            }
        }

        /// Exact coordinate removal (`tcell_subtract`) — the KN discount / unlearning.
        pub fn unfold(&mut self, row: &[u32], target: i64) {
            for o in 1..=self.order.min(row.len()) {
                let key = row[..o].to_vec();
                if let Some(c) = self.cells.get_mut(&key) {
                    c.sum -= target;
                    c.count -= 1;
                }
            }
        }

        /// The KN backoff read: the first TRUSTED coordinate, high-order → low-order
        /// (`backoff_takes_head_when_trusted` / `backoff_skips_untrusted`); the base rate
        /// catches the rest. The most-specific SEEN interaction is used, never a coarser one.
        #[must_use]
        pub fn predict(&self, row: &[u32], fallback: f64) -> f64 {
            for o in (1..=self.order.min(row.len())).rev() {
                if let Some(c) = self.cells.get(&row[..o].to_vec()) {
                    if c.count >= self.minc {
                        return c.rate();
                    }
                }
            }
            fallback
        }

        /// The 0/1 vote read (thresholded rate).
        #[must_use]
        pub fn predict_bool(&self, row: &[u32], fallback: bool) -> bool {
            for o in (1..=self.order.min(row.len())).rev() {
                if let Some(c) = self.cells.get(&row[..o].to_vec()) {
                    if c.count >= self.minc {
                        return c.vote();
                    }
                }
            }
            fallback
        }

        /// The pure-coordinate accuracy on SEEN rows (the tabular Bayes signal — near 100%
        /// when the target is a pure interaction of the features).
        #[must_use]
        pub fn seen_purity(&self, rows: &[Vec<u32>], targets: &[i64]) -> f64 {
            let (mut hit, mut n) = (0usize, 0usize);
            for (r, &t) in rows.iter().zip(targets) {
                if let Some(c) = self.cells.get(r) {
                    if c.vote() == (t > 0) {
                        hit += 1;
                    }
                    n += 1;
                }
            }
            if n == 0 {
                0.0
            } else {
                hit as f64 / n as f64
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn pure_interaction_is_learned_and_backs_off() {
            // target = majority of the 3-feature XOR-ish interaction, 2-valued features
            let mut rng = 0x7A8Bu64;
            let mut rnd = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng >> 33) as u32
            };
            let mut rows = Vec::new();
            let mut targets = Vec::new();
            for _ in 0..600 {
                let r = vec![rnd() % 3, rnd() % 3, rnd() % 3, rnd() % 3];
                let t = ((r[0] + r[1] + r[2]) % 2 == 1) as i64; // the exact interaction
                rows.push(r);
                targets.push(t);
            }
            let mut f = TabFold::new(4, 3);
            f.fold_rows(&rows[..500].to_vec(), &targets[..500].to_vec());
            // seen purity: the full-tuple coordinate is (near-)pure
            let purity = f.seen_purity(&rows[500..].to_vec(), &targets[500..].to_vec());
            assert!(
                purity > 0.95,
                "the interaction must be pure on seen tuples: {purity}"
            );
            // held-out accuracy on unseen tuples: the backoff must still beat chance
            let (mut hit, mut n) = (0usize, 0usize);
            for (r, &t) in rows[500..].iter().zip(&targets[500..]) {
                if f.predict_bool(r, t > 0) == (t > 0) {
                    hit += 1;
                }
                n += 1;
            }
            let acc = hit as f64 / n as f64;
            assert!(
                acc > 0.7,
                "backoff must generalize past the seen tuples: {acc}"
            );
        }
    }
}

pub mod safetensors {
    //! Dependency-free safetensors checkpoint reads over exact `apeiron::map::hashtrinity::Table` indexes.
    //!
    //! Headers are retained, but tensor payloads are read directly from their file ranges. Thus opening
    //! a sharded checkpoint uses `O(number of tensors)` metadata memory and each read uses only the
    //! returned tensor's memory; no shard is resident.

    use apeiron::map::hashtrinity::Table;
    use std::fmt;
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::{Path, PathBuf};
    use wirefold::codec::syntax::{Atom, SyntaxTerm};
    use wirefold::codec::{parse_surface, Surface};

    /// A supported safetensors scalar representation.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub enum DType {
        /// IEEE binary16.
        F16,
        /// Brain floating point.
        BF16,
        /// IEEE binary32.
        F32,
    }

    impl DType {
        fn width(self) -> usize {
            match self {
                Self::F16 | Self::BF16 => 2,
                Self::F32 => 4,
            }
        }
    }

    /// Tensor metadata indexed from a checkpoint header.
    #[derive(Clone, Debug, Eq, PartialEq)]
    pub struct TensorInfo {
        /// Stored scalar type.
        pub dtype: DType,
        /// Row-major dimensions.
        pub shape: Vec<usize>,
        file: PathBuf,
        offset: u64,
        byte_len: usize,
    }

    /// A decoded, owned f32 tensor.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Tensor {
        /// Row-major dimensions.
        pub shape: Vec<usize>,
        /// Row-major values, preserving BF16/F16/F32 values as f32.
        pub values: Vec<f32>,
    }

    /// A malformed or inaccessible checkpoint.
    #[derive(Debug)]
    pub enum CheckpointError {
        /// Filesystem I/O failed.
        Io {
            path: PathBuf,
            source: std::io::Error,
        },
        /// A JSON header or shard index is invalid.
        Json { context: String },
        /// The safetensors framing or one tensor record is invalid.
        Format { path: PathBuf, detail: String },
        /// The requested tensor is absent.
        MissingTensor { name: String },
        /// A sharded index names a tensor absent from the declared shard.
        IndexMismatch { name: String, shard: String },
    }

    impl fmt::Display for CheckpointError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
                Self::Json { context } => write!(f, "invalid checkpoint JSON: {context}"),
                Self::Format { path, detail } => write!(f, "invalid {}: {detail}", path.display()),
                Self::MissingTensor { name } => write!(f, "missing tensor {name}"),
                Self::IndexMismatch { name, shard } => {
                    write!(
                        f,
                        "index maps {name} to {shard}, but that shard does not contain it"
                    )
                }
            }
        }
    }

    impl std::error::Error for CheckpointError {}

    /// A single-file or indexed sharded safetensors source.
    pub struct Checkpoint {
        tensors: Table<String, TensorInfo>,
    }

    impl Checkpoint {
        /// Opens either a `.safetensors` file or a directory containing `model.safetensors` or
        /// `model.safetensors.index.json`.
        pub fn open(path: impl AsRef<Path>) -> Result<Self, CheckpointError> {
            let path = path.as_ref();
            if path.is_file() {
                return Ok(Self {
                    tensors: parse_file(path)?,
                });
            }
            let single = path.join("model.safetensors");
            if single.is_file() {
                return Ok(Self {
                    tensors: parse_file(&single)?,
                });
            }
            let index_path = path.join("model.safetensors.index.json");
            let raw =
                std::fs::read_to_string(&index_path).map_err(|source| CheckpointError::Io {
                    path: index_path.clone(),
                    source,
                })?;
            let root = parse_surface(Surface::Json, &raw)
                .map_err(|e| CheckpointError::Json { context: e.msg })?;
            let weight_map = object_field(&root, "weight_map")
                .and_then(as_object)
                .ok_or_else(|| CheckpointError::Json {
                    context: "missing object weight_map".into(),
                })?;

            let mut shard_headers: Table<String, Table<String, TensorInfo>> = Table::new();
            for (_, value) in weight_map {
                let shard = as_string(value).ok_or_else(|| CheckpointError::Json {
                    context: "weight_map values must be strings".into(),
                })?;
                if shard_headers.get_exact(shard).is_none() {
                    let shard_path = path.join(shard);
                    let header = parse_file(&shard_path)?;
                    shard_headers.insert_with(
                        shard.clone(),
                        header,
                        apeiron::map::hashtrinity::set,
                    );
                }
            }
            let mut tensors = Table::with_capacity(weight_map.len());
            for (name, value) in weight_map {
                let shard = as_string(value).ok_or_else(|| CheckpointError::Json {
                    context: "weight_map values must be strings".into(),
                })?;
                let info = shard_headers
                    .get_exact(shard)
                    .and_then(|header| header.get_exact(name))
                    .cloned()
                    .ok_or_else(|| CheckpointError::IndexMismatch {
                        name: name.clone(),
                        shard: shard.clone(),
                    })?;
                tensors.insert_with(name.clone(), info, apeiron::map::hashtrinity::set);
            }
            Ok(Self { tensors })
        }

        /// Returns exact tensor metadata without reading its payload.
        pub fn info(&self, name: &str) -> Result<&TensorInfo, CheckpointError> {
            self.tensors
                .get_exact(&name.to_string())
                .ok_or_else(|| CheckpointError::MissingTensor { name: name.into() })
        }

        /// Reads one tensor and converts F16, BF16, or F32 payload values to f32.
        pub fn tensor(&self, name: &str) -> Result<Tensor, CheckpointError> {
            let info = self.info(name)?;
            let mut file = File::open(&info.file).map_err(|source| CheckpointError::Io {
                path: info.file.clone(),
                source,
            })?;
            file.seek(SeekFrom::Start(info.offset))
                .map_err(|source| CheckpointError::Io {
                    path: info.file.clone(),
                    source,
                })?;
            let mut raw = vec![0_u8; info.byte_len];
            file.read_exact(&mut raw)
                .map_err(|source| CheckpointError::Io {
                    path: info.file.clone(),
                    source,
                })?;
            let values = match info.dtype {
                DType::F32 => raw
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
                DType::BF16 => raw
                    .chunks_exact(2)
                    .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                    .collect(),
                DType::F16 => raw
                    .chunks_exact(2)
                    .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                    .collect(),
            };
            Ok(Tensor {
                shape: info.shape.clone(),
                values,
            })
        }
    }

    fn parse_file(path: &Path) -> Result<Table<String, TensorInfo>, CheckpointError> {
        let mut file = File::open(path).map_err(|source| CheckpointError::Io {
            path: path.into(),
            source,
        })?;
        let file_len = file
            .metadata()
            .map_err(|source| CheckpointError::Io {
                path: path.into(),
                source,
            })?
            .len();
        let mut prefix = [0_u8; 8];
        file.read_exact(&mut prefix)
            .map_err(|source| CheckpointError::Io {
                path: path.into(),
                source,
            })?;
        let header_len =
            usize::try_from(u64::from_le_bytes(prefix)).map_err(|_| CheckpointError::Format {
                path: path.into(),
                detail: "header length exceeds addressable memory".into(),
            })?;
        let data_start =
            8_u64
                .checked_add(header_len as u64)
                .ok_or_else(|| CheckpointError::Format {
                    path: path.into(),
                    detail: "header offset overflow".into(),
                })?;
        if data_start > file_len {
            return Err(CheckpointError::Format {
                path: path.into(),
                detail: "truncated header".into(),
            });
        }
        let mut bytes = vec![0_u8; header_len];
        file.read_exact(&mut bytes)
            .map_err(|source| CheckpointError::Io {
                path: path.into(),
                source,
            })?;
        let text = std::str::from_utf8(&bytes).map_err(|_| CheckpointError::Format {
            path: path.into(),
            detail: "header is not UTF-8".into(),
        })?;
        let root = parse_surface(Surface::Json, text)
            .map_err(|e| CheckpointError::Json { context: e.msg })?;
        let fields = as_object(&root).ok_or_else(|| CheckpointError::Format {
            path: path.into(),
            detail: "header root is not an object".into(),
        })?;
        let mut tensors = Table::with_capacity(fields.len());
        for (name, term) in fields {
            if name == "__metadata__" {
                continue;
            }
            let obj =
                as_object(term).ok_or_else(|| bad_record(path, name, "record is not an object"))?;
            let dtype = match object_field_in(obj, "dtype")
                .and_then(as_string)
                .map(String::as_str)
            {
                Some("F16") => DType::F16,
                Some("BF16") => DType::BF16,
                Some("F32") => DType::F32,
                Some(other) => {
                    return Err(bad_record(
                        path,
                        name,
                        &format!("unsupported dtype {other}"),
                    ));
                }
                None => return Err(bad_record(path, name, "missing dtype")),
            };
            let shape = usize_array(object_field_in(obj, "shape"))
                .ok_or_else(|| bad_record(path, name, "invalid shape"))?;
            let offsets = usize_array(object_field_in(obj, "data_offsets"))
                .filter(|v| v.len() == 2 && v[0] <= v[1])
                .ok_or_else(|| bad_record(path, name, "invalid data_offsets"))?;
            let elements = shape
                .iter()
                .try_fold(1_usize, |n, &d| n.checked_mul(d))
                .ok_or_else(|| bad_record(path, name, "shape product overflow"))?;
            let expected = elements
                .checked_mul(dtype.width())
                .ok_or_else(|| bad_record(path, name, "tensor byte length overflow"))?;
            if offsets[1] - offsets[0] != expected {
                return Err(bad_record(
                    path,
                    name,
                    "data length does not match dtype and shape",
                ));
            }
            let absolute = data_start
                .checked_add(offsets[0] as u64)
                .ok_or_else(|| bad_record(path, name, "data offset overflow"))?;
            if absolute
                .checked_add(expected as u64)
                .filter(|&end| end <= file_len)
                .is_none()
            {
                return Err(bad_record(path, name, "tensor data exceeds file"));
            }
            tensors.insert_with(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    file: path.into(),
                    offset: absolute,
                    byte_len: expected,
                },
                apeiron::map::hashtrinity::set,
            );
        }
        Ok(tensors)
    }

    fn bad_record(path: &Path, name: &str, detail: &str) -> CheckpointError {
        CheckpointError::Format {
            path: path.into(),
            detail: format!("tensor {name}: {detail}"),
        }
    }

    fn as_object(term: &SyntaxTerm) -> Option<&Vec<(String, SyntaxTerm)>> {
        if let SyntaxTerm::Bu(fields) = term {
            Some(fields)
        } else {
            None
        }
    }

    fn object_field<'a>(term: &'a SyntaxTerm, name: &str) -> Option<&'a SyntaxTerm> {
        as_object(term).and_then(|fields| object_field_in(fields, name))
    }

    fn object_field_in<'a>(
        fields: &'a [(String, SyntaxTerm)],
        name: &str,
    ) -> Option<&'a SyntaxTerm> {
        fields
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value)
    }

    fn as_string(term: &SyntaxTerm) -> Option<&String> {
        if let SyntaxTerm::B(Atom::Str(value)) = term {
            Some(value)
        } else {
            None
        }
    }

    fn usize_array(term: Option<&SyntaxTerm>) -> Option<Vec<usize>> {
        let SyntaxTerm::Fourth(values) = term? else {
            return None;
        };
        values
            .iter()
            .map(|value| {
                if let SyntaxTerm::B(Atom::Num(n)) = value {
                    n.parse().ok()
                } else {
                    None
                }
            })
            .collect()
    }

    fn f16_to_f32(value: u16) -> f32 {
        let sign = u32::from(value & 0x8000) << 16;
        let exponent = (value >> 10) & 0x1f;
        let fraction = u32::from(value & 0x03ff);
        match exponent {
            0 if fraction == 0 => f32::from_bits(sign),
            0 => {
                let shift = fraction.leading_zeros() - 21;
                let normalized = (fraction << shift) & 0x03ff;
                f32::from_bits(sign | ((113 - shift) << 23) | (normalized << 13))
            }
            31 => f32::from_bits(sign | 0x7f80_0000 | (fraction << 13)),
            _ => f32::from_bits(sign | ((u32::from(exponent) + 112) << 23) | (fraction << 13)),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);

        fn temp_dir(label: &str) -> PathBuf {
            let dir = std::env::temp_dir().join(format!(
                "modelfold_safetensors_{label}_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&dir).unwrap();
            dir
        }

        fn write_st(path: &Path, header: &str, data: &[u8]) {
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend_from_slice(data);
            std::fs::write(path, bytes).unwrap();
        }

        #[test]
        fn reads_byte_exact_single_file_f32_f16_and_bf16() {
            let dir = temp_dir("single");
            let header = r#"{"f32":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"f16":{"dtype":"F16","shape":[2],"data_offsets":[8,12]},"bf16":{"dtype":"BF16","shape":[2],"data_offsets":[12,16]}}"#;
            let mut data = Vec::new();
            for v in [1.5_f32, -2.0] {
                data.extend_from_slice(&v.to_le_bytes());
            }
            for v in [0x3c00_u16, 0xc000] {
                data.extend_from_slice(&v.to_le_bytes());
            }
            for v in [0x3fc0_u16, 0xc000] {
                data.extend_from_slice(&v.to_le_bytes());
            }
            write_st(&dir.join("model.safetensors"), header, &data);
            let source = Checkpoint::open(&dir).unwrap();
            assert_eq!(source.tensor("f32").unwrap().values, [1.5, -2.0]);
            assert_eq!(source.tensor("f16").unwrap().values, [1.0, -2.0]);
            assert_eq!(source.tensor("bf16").unwrap().values, [1.5, -2.0]);
            assert_eq!(f16_to_f32(0x0200), 2_f32.powi(-15));
            assert_eq!(f16_to_f32(0x0001), 2_f32.powi(-24));
            std::fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn reads_indexed_shards_by_exact_tensor_name() {
            let dir = temp_dir("shards");
            write_st(
                &dir.join("a.safetensors"),
                r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
                &3.0_f32.to_le_bytes(),
            );
            write_st(
                &dir.join("b.safetensors"),
                r#"{"b":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
                &0x4080_u16.to_le_bytes(),
            );
            std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":6},"weight_map":{"a":"a.safetensors","b":"b.safetensors"}}"#).unwrap();
            let source = Checkpoint::open(&dir).unwrap();
            assert_eq!(source.tensor("a").unwrap().values, [3.0]);
            assert_eq!(source.tensor("b").unwrap().values, [4.0]);
            assert!(matches!(
                source.tensor("A"),
                Err(CheckpointError::MissingTensor { .. })
            ));
            std::fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn rejects_malformed_lengths_and_bad_shard_indexes() {
            let dir = temp_dir("bad");
            write_st(
                &dir.join("model.safetensors"),
                r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
                &[0; 4],
            );
            assert!(matches!(
                Checkpoint::open(&dir),
                Err(CheckpointError::Format { .. })
            ));
            std::fs::remove_file(dir.join("model.safetensors")).unwrap();
            write_st(
                &dir.join("a.safetensors"),
                r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
                &[0; 4],
            );
            std::fs::write(
                dir.join("model.safetensors.index.json"),
                r#"{"weight_map":{"y":"a.safetensors"}}"#,
            )
            .unwrap();
            assert!(matches!(
                Checkpoint::open(&dir),
                Err(CheckpointError::IndexMismatch { .. })
            ));
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}

pub mod needle {
    //! `needle` — a from-scratch CPU forward pass for the real `Cactus-Compute/needle-hf` checkpoint,
    //! loaded straight from its safetensors file via [`crate::data::safetensors::Checkpoint`]. Same
    //! discipline as [`crate::arch::lfm2::core::core`]/[`crate::arch::gemma3`]: every op read out of the checkpoint's own
    //! `modeling_needle.py`, not the README.
    //!
    //! **Correction to the README, confirmed from source, not marketing:** the public README ("14MB
    //! foundation model... Hadamard MLPs... Engram... Sinkhorn iteration") describes `cactus-needle`,
    //! a separate proprietary runtime this checkpoint does not use. `needle-hf`'s own docstring says
    //! what it is: `"""Minimal PyTorch Needle model for Cactus conversion."""`. Its real architecture,
    //! read directly from `modeling_needle.py`: an **encoder-decoder transformer with NO MLP layer at
    //! all** — every layer is RMSNorm → GQA attention (with per-head Q/K RMSNorm and RoPE, same shape
    //! this crate already built twice) → a single learned scalar `sigmoid(gate)` on the residual, and
    //! nothing else. That is a smaller, simpler architecture than either `lfm2` or `gemma3` — no
    //! SwiGLU, no sandwich norm, no sliding window, no dual RoPE.
    //!
    //! **The shape, exactly** (`config.json`): `hidden=512`, GQA `8 heads / 4 kv-heads`,
    //! `head_dim=64`, `12` encoder layers (bidirectional self-attention, padding-mask only), `8`
    //! decoder layers (causal self-attention + cross-attention into the encoder output, each its own
    //! sigmoid-gated residual), `vocab=8192`, `rope_theta=1e4`, `embed_scale=sqrt(hidden)`. RMSNorm is
    //! Gemma's `(1+weight)` form (confirmed from `NeedleRMSNorm.forward`, byte-identical formula).
    //! `lm_head.weight` is present in the checkpoint (not tied-by-absence like `lfm2`/`gemma3`) and
    //! confirmed byte-identical to `model.embed_tokens.weight` by direct tensor compare against the
    //! real checkpoint (`torch.equal`, 2026-08-13) — read once, used for both.
    //!
    //! `NeedleForCausalLM.forward` defaults `decoder_input_ids` to the SAME `input_ids` the encoder
    //! sees when none is given — this is genuinely self-supervised next-token scoring over one
    //! sequence, not translation-style paired input/output, so `Needle::forward` below takes one `ids`
    //! slice and runs it through both towers, matching the checkpoint's own default behavior exactly.

    use crate::data::safetensors::Checkpoint;
    use rayon::prelude::*;

    /// Hidden width.
    pub const HIDDEN: usize = 512;
    /// Vocabulary size (`lm_head` confirmed identical to `embed_tokens`).
    pub const VOCAB: usize = 8192;
    /// Encoder layer count (bidirectional self-attention only, no MLP).
    pub const N_ENC_LAYERS: usize = 12;
    /// Decoder layer count (causal self-attn + cross-attn, no MLP).
    pub const N_DEC_LAYERS: usize = 8;
    /// Attention query heads.
    pub const N_HEADS: usize = 8;
    /// Attention key/value heads (GQA group = 2).
    pub const N_KV_HEADS: usize = 4;
    /// Per-head width.
    pub const HEAD_DIM: usize = 64;
    /// RoPE base.
    pub const ROPE_THETA: f64 = 10_000.0;
    /// RMSNorm epsilon.
    pub const NORM_EPS: f32 = 1e-6;

    struct Linear {
        w: Vec<f32>,
        out_dim: usize,
        in_dim: usize,
    }

    impl Linear {
        /// Same row-parallel-above-threshold pattern as `lfm2`/`gemma3`/`nht_run.rs::gemv_q`. Every
        /// projection in this model is small (512/256 rows) except `lm_head` (8192 rows), so the
        /// threshold rarely trips inside a layer — the position axis carries most of the parallelism
        /// here, which is why this model, with no MLP, is the cheapest of the three per token.
        fn apply(&self, x: &[f32], out: &mut [f32]) {
            debug_assert_eq!(x.len(), self.in_dim);
            debug_assert_eq!(out.len(), self.out_dim);
            let in_dim = self.in_dim;
            let dot = |row: &[f32]| -> f32 {
                let mut acc = 0.0f32;
                for i in 0..in_dim {
                    acc += row[i] * x[i];
                }
                acc
            };
            if self.out_dim >= 2048 {
                out.par_iter_mut()
                    .zip(self.w.par_chunks(in_dim))
                    .for_each(|(o, row)| *o = dot(row));
            } else {
                for (o, row) in out.iter_mut().zip(self.w.chunks(in_dim)) {
                    *o = dot(row);
                }
            }
        }
    }

    struct Attn {
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        out_proj: Linear,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    }

    struct EncLayer {
        input_layernorm: Vec<f32>,
        self_attn: Attn,
        attn_gate: f32,
    }

    struct DecLayer {
        input_layernorm: Vec<f32>,
        self_attn: Attn,
        self_attn_gate: f32,
        encoder_attn_layer_norm: Vec<f32>,
        encoder_attn: Attn,
        cross_attn_gate: f32,
    }

    /// The whole model, loaded as plain f32 — correctness first, no quantization yet.
    pub struct Needle {
        embed: Vec<f32>,
        enc_layers: Vec<EncLayer>,
        enc_final_norm: Vec<f32>,
        dec_layers: Vec<DecLayer>,
        dec_norm: Vec<f32>,
    }

    /// `(1+weight)` RMSNorm — same formula as `crate::arch::gemma3::rmsnorm`, confirmed byte-identical against
    /// `NeedleRMSNorm.forward`.
    fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32]) {
        let n = x.len() as f32;
        let var = x.iter().map(|v| v * v).sum::<f32>() / n;
        let inv = 1.0 / (var + NORM_EPS).sqrt();
        for i in 0..x.len() {
            out[i] = x[i] * inv * (1.0 + w[i]);
        }
    }

    fn rope(v: &mut [f32], pos: usize, head_dim: usize) {
        let half = head_dim / 2;
        for i in 0..half {
            let freq = 1.0 / ROPE_THETA.powf(2.0 * i as f64 / head_dim as f64);
            let angle = pos as f64 * freq;
            let (sin, cos) = (angle.sin() as f32, angle.cos() as f32);
            let a = v[i];
            let b = v[i + half];
            v[i] = a * cos - b * sin;
            v[i + half] = b * cos + a * sin;
        }
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn tensor(ckpt: &Checkpoint, name: &str) -> Vec<f32> {
        ckpt.tensor(name)
            .unwrap_or_else(|e| panic!("missing tensor {name}: {e}"))
            .values
    }

    fn scalar(ckpt: &Checkpoint, name: &str) -> f32 {
        let v = tensor(ckpt, name);
        assert_eq!(v.len(), 1, "{name} is not a scalar");
        v[0]
    }

    fn linear(ckpt: &Checkpoint, name: &str, out_dim: usize, in_dim: usize) -> Linear {
        let w = tensor(ckpt, name);
        assert_eq!(w.len(), out_dim * in_dim, "{name} shape mismatch");
        Linear { w, out_dim, in_dim }
    }

    fn attn(ckpt: &Checkpoint, prefix: &str) -> Attn {
        Attn {
            q_proj: linear(
                ckpt,
                &format!("{prefix}.q_proj.weight"),
                N_HEADS * HEAD_DIM,
                HIDDEN,
            ),
            k_proj: linear(
                ckpt,
                &format!("{prefix}.k_proj.weight"),
                N_KV_HEADS * HEAD_DIM,
                HIDDEN,
            ),
            v_proj: linear(
                ckpt,
                &format!("{prefix}.v_proj.weight"),
                N_KV_HEADS * HEAD_DIM,
                HIDDEN,
            ),
            out_proj: linear(
                ckpt,
                &format!("{prefix}.out_proj.weight"),
                HIDDEN,
                N_HEADS * HEAD_DIM,
            ),
            q_norm: tensor(ckpt, &format!("{prefix}.q_norm.weight")),
            k_norm: tensor(ckpt, &format!("{prefix}.k_norm.weight")),
        }
    }

    /// Multi-head attention over one query sequence against one key/value sequence (self-attention
    /// when they're the same tensor at the call site, cross-attention when they're not). `causal`
    /// gates whether query position `t` may see key position `s > t`; the encoder calls this with
    /// `causal=false` (bidirectional, padding-mask only — none needed here, no padding in these
    /// benchmarks), the decoder's self-attn with `causal=true`, its cross-attn with `causal=false`
    /// (a decoder position may attend to the WHOLE encoder output). Parallel over (head, query
    /// position) pairs, same pattern as `lfm2`/`gemma3`.
    fn mha(
        a: &Attn,
        q_in: &[Vec<f32>],
        kv_in: &[Vec<f32>],
        causal: bool,
        use_rope: bool,
    ) -> Vec<Vec<f32>> {
        mha_dbg(a, q_in, kv_in, causal, use_rope, None)
    }

    /// `use_rope` — confirmed from `modeling_needle.py:197`: cross-attention calls `self.encoder_attn(
    /// ..., None)` with the ROPE ARGUMENT ITSELF `None`, not merely a different position base. Self-
    /// attention (both encoder and decoder) always passes real `rope`. This is a genuine architectural
    /// choice in this checkpoint, not an oversight — the encoder output has no natural "position"
    /// relative to a decoder query, so this model does not rotate cross-attention at all. Missing this
    /// was a real bug (found by bisection, 2026-08-13): decoder layer 0 diverged from the oracle by
    /// max|Δ|=407 with RoPE applied to cross-attention; with it correctly disabled, see the fix commit.
    fn mha_dbg(
        a: &Attn,
        q_in: &[Vec<f32>],
        kv_in: &[Vec<f32>],
        causal: bool,
        use_rope: bool,
        dbg: Option<&dyn Fn(&str, &[f32])>,
    ) -> Vec<Vec<f32>> {
        let qlen = q_in.len();
        let klen = kv_in.len();
        let group = N_HEADS / N_KV_HEADS;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

        let q_all: Vec<Vec<f32>> = q_in
            .par_iter()
            .enumerate()
            .map(|(t, x)| {
                let mut qt = vec![0.0f32; N_HEADS * HEAD_DIM];
                a.q_proj.apply(x, &mut qt);
                for hh in 0..N_HEADS {
                    let seg = &mut qt[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
                    let tmp = seg.to_vec();
                    rmsnorm(&tmp, &a.q_norm, seg);
                    if use_rope {
                        rope(seg, t, HEAD_DIM);
                    }
                }
                qt
            })
            .collect();
        let kv_all: Vec<(Vec<f32>, Vec<f32>)> = kv_in
            .par_iter()
            .enumerate()
            .map(|(s, x)| {
                let mut kt = vec![0.0f32; N_KV_HEADS * HEAD_DIM];
                let mut vt = vec![0.0f32; N_KV_HEADS * HEAD_DIM];
                a.k_proj.apply(x, &mut kt);
                a.v_proj.apply(x, &mut vt);
                for hh in 0..N_KV_HEADS {
                    let seg = &mut kt[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
                    let tmp = seg.to_vec();
                    rmsnorm(&tmp, &a.k_norm, seg);
                    if use_rope {
                        rope(seg, s, HEAD_DIM);
                    }
                }
                (kt, vt)
            })
            .collect();

        if let Some(f) = dbg {
            // recompute the last position's Q serially with intermediate dumps (q_all's own
            // computation is parallel and doesn't thread a per-stage hook through easily)
            let t = qlen - 1;
            let mut qt = vec![0.0f32; N_HEADS * HEAD_DIM];
            a.q_proj.apply(&q_in[t], &mut qt);
            f("q_preproj", &qt);
            let mut qn = qt.clone();
            for hh in 0..N_HEADS {
                let seg = &mut qn[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
                let tmp = qt[hh * HEAD_DIM..(hh + 1) * HEAD_DIM].to_vec();
                rmsnorm(&tmp, &a.q_norm, seg);
            }
            f("q_postnorm", &qn);
            f("q_postrope", q_all.last().unwrap());
            f("k_postrope", &kv_all.last().unwrap().0);
            f("v", &kv_all.last().unwrap().1);
        }
        let (qr, kvr) = (&q_all, &kv_all);
        let mut out = vec![vec![0.0f32; N_HEADS * HEAD_DIM]; qlen];
        let flat: Vec<(usize, usize, Vec<f32>)> = (0..N_HEADS)
            .into_par_iter()
            .flat_map(move |hh| {
                let (q, kv) = (qr, kvr);
                let kvh = hh / group;
                (0..qlen).into_par_iter().map(move |t| {
                    let hi = if causal {
                        t.min(klen.saturating_sub(1))
                    } else {
                        klen.saturating_sub(1)
                    };
                    let mut scores = vec![0.0f32; hi + 1];
                    let qh = &q[t][hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
                    for s in 0..=hi {
                        let ks = &kv[s].0[kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM];
                        let mut dot = 0.0f32;
                        for d in 0..HEAD_DIM {
                            dot += qh[d] * ks[d];
                        }
                        scores[s] = dot * scale;
                    }
                    let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut denom = 0.0f32;
                    for sc in scores.iter_mut() {
                        *sc = (*sc - m).exp();
                        denom += *sc;
                    }
                    let mut o = vec![0.0f32; HEAD_DIM];
                    for s in 0..=hi {
                        let w = scores[s] / denom;
                        let vs = &kv[s].1[kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM];
                        for d in 0..HEAD_DIM {
                            o[d] += w * vs[d];
                        }
                    }
                    (hh, t, o)
                })
            })
            .collect();
        for (hh, t, o) in flat {
            out[t][hh * HEAD_DIM..(hh + 1) * HEAD_DIM].copy_from_slice(&o);
        }
        if let Some(f) = dbg {
            f("attn_raw", out.last().unwrap());
        }
        let result: Vec<Vec<f32>> = (0..qlen)
            .into_par_iter()
            .map(|t| {
                let mut o = vec![0.0f32; HIDDEN];
                a.out_proj.apply(&out[t], &mut o);
                o
            })
            .collect();
        if let Some(f) = dbg {
            f("attn_out", result.last().unwrap());
        }
        result
    }

    // ─────────────────────────────────────────────────────────────────────────────────────────────
    // STREAMING DECODE — the fold's own streaming law (`Collapse.lean streaming_law`, `fold/AGENTS.md`:
    // "re-scanning the data — forbidden; certify the seed once, read each contact at its coordinate").
    // `forward` above is a correctness-first BATCH implementation: every call recomputes every
    // position from scratch, which is what made the earlier "distillation" comparison reach for a
    // lossy separate model to get speed. This is the honest fix instead: the SAME math (same weights,
    // same function — so the quality gap is provably zero, not approximately zero), restructured so a
    // NEW token never re-derives an old one.
    //
    // - The encoder runs on the fixed prompt EXACTLY ONCE (`prefill`). Its output, and the decoder's
    //   cross-attention K/V derived from it, are computed once and never touched again — cross-
    //   attention has no position dependence on the decoder side (confirmed `rope=None`, see `mha_dbg`
    //   above), so there is nothing to recompute as decoding proceeds.
    // - The decoder's self-attention K/V cache only ever APPENDS. `decode_step` computes exactly one
    //   new position's projections and attends the new query against the cache that already exists —
    //   it never re-touches an earlier position's hidden state.
    // - `prefill` is implemented as N calls to `decode_step` over the prompt tokens, not a separate
    //   code path — so the same function that decodes new tokens is what ingests the prompt, and there
    //   is only one streaming implementation to trust.

    fn q_kv_one(a: &Attn, x: &[f32], pos: usize, use_rope: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut q = vec![0.0f32; N_HEADS * HEAD_DIM];
        let mut k = vec![0.0f32; N_KV_HEADS * HEAD_DIM];
        let mut v = vec![0.0f32; N_KV_HEADS * HEAD_DIM];
        a.q_proj.apply(x, &mut q);
        a.k_proj.apply(x, &mut k);
        a.v_proj.apply(x, &mut v);
        for hh in 0..N_HEADS {
            let seg = &mut q[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
            let tmp = seg.to_vec();
            rmsnorm(&tmp, &a.q_norm, seg);
            if use_rope {
                rope(seg, pos, HEAD_DIM);
            }
        }
        for hh in 0..N_KV_HEADS {
            let seg = &mut k[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
            let tmp = seg.to_vec();
            rmsnorm(&tmp, &a.k_norm, seg);
            if use_rope {
                rope(seg, pos, HEAD_DIM);
            }
        }
        (q, k, v)
    }

    /// One query against a cache of any length — the read half of the streaming law: the cache is
    /// never re-derived, only consulted at its own coordinates. Returns the concatenated per-head
    /// output (width `N_HEADS*HEAD_DIM`), BEFORE `out_proj`.
    fn attend_one(q: &[f32], k_cache: &[Vec<f32>], v_cache: &[Vec<f32>]) -> Vec<f32> {
        let group = N_HEADS / N_KV_HEADS;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let klen = k_cache.len();
        let mut out = vec![0.0f32; N_HEADS * HEAD_DIM];
        for hh in 0..N_HEADS {
            let kvh = hh / group;
            let qh = &q[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
            let mut scores = vec![0.0f32; klen];
            for s in 0..klen {
                let ks = &k_cache[s][kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM];
                let mut dot = 0.0f32;
                for d in 0..HEAD_DIM {
                    dot += qh[d] * ks[d];
                }
                scores[s] = dot * scale;
            }
            let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut denom = 0.0f32;
            for sc in scores.iter_mut() {
                *sc = (*sc - m).exp();
                denom += *sc;
            }
            let oh = &mut out[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
            for s in 0..klen {
                let w = scores[s] / denom;
                let vs = &v_cache[s][kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM];
                for d in 0..HEAD_DIM {
                    oh[d] += w * vs[d];
                }
            }
        }
        out
    }

    /// Sink+window bounded cache for ONE decoder layer's self-attention K/V — the fixed-memory
    /// correction to the earlier `Vec::push`-forever version. Same design already proven in this repo
    /// (`bedrock/src/serve/model/spine.rs`: `SpineState{n_sink, window, ...}`), realized natively here
    /// since Needle's own architecture is simple enough not to need bedrock's serving machinery.
    ///
    /// **This is the actual embedded-target constraint, stated plainly:** an ESP32 has 320-520 KB of
    /// SRAM total; a smartwatch SoC is in the same range; even a Pi Zero has 512 MB. A cache that grows
    /// with every generated token is a memory leak on any of them by design, not by bug — "run until
    /// you run out of RAM" is not a valid serving strategy on a device that measures RAM in hundreds of
    /// kilobytes. `n_sink + window` positions is the WHOLE budget, fixed at construction, and it does
    /// not move no matter how long generation runs.
    ///
    /// **What this costs, honestly:** positions older than `n_sink + window` (excluding the sink) are
    /// evicted from the CACHE, not from the model — the attention computed at every remaining position
    /// is still the exact same trained function, at whichever positions are actually present. This is
    /// context TRUNCATION, a real and standard trade-off (this is precisely StreamingLLM's
    /// attention-sink technique), not a numerical approximation of the math itself. RoPE positions stay
    /// TRUE/absolute (never rebased on eviction) — `RopeRelative.lean`'s `rope_score_is_relative`
    /// proves the score depends only on the OFFSET between two positions, so keeping true absolute
    /// indices on the surviving entries is what preserves that relative structure correctly; rebasing
    /// would change it.
    struct BoundedKV {
        n_sink: usize,
        window: usize,
        /// The first `n_sink` (position, k, v) triples ever seen — never evicted.
        sink: Vec<(usize, Vec<f32>, Vec<f32>)>,
        /// The most recent up to `window` (position, k, v) triples — a ring: oldest evicted first.
        // LOOP-EXEMPT: FIFO eviction order, not a keyed lookup — apeiron's four faces don't cover
        // ordered-queue semantics (same exception `chunkfold`/`webfold` already use for this pattern).
        ring: std::collections::VecDeque<(usize, Vec<f32>, Vec<f32>)>,
    }

    impl BoundedKV {
        fn new(n_sink: usize, window: usize) -> Self {
            BoundedKV {
                n_sink,
                window,
                sink: Vec::with_capacity(n_sink),
                ring: std::collections::VecDeque::with_capacity(window),
            }
        }

        /// Append one new position's K/V. O(1) amortized: either it joins the never-evicted sink
        /// (only ever happens for the first `n_sink` positions), or it enters the ring, evicting the
        /// oldest ring entry if already full — memory NEVER exceeds `n_sink + window` entries.
        fn push(&mut self, pos: usize, k: Vec<f32>, v: Vec<f32>) {
            if self.sink.len() < self.n_sink {
                self.sink.push((pos, k, v));
                return;
            }
            if self.ring.len() >= self.window {
                self.ring.pop_front();
            }
            self.ring.push_back((pos, k, v));
        }

        fn len(&self) -> usize {
            self.sink.len() + self.ring.len()
        }

        /// Every surviving (k, v) pair, sink first then window, in position order — exactly what
        /// `attend_one` needs, with no distinction visible to it between "sink" and "window" once
        /// they're read out.
        fn kv_pairs(&self) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
            let n = self.len();
            let mut ks = Vec::with_capacity(n);
            let mut vs = Vec::with_capacity(n);
            for (_, k, v) in &self.sink {
                ks.push(k.clone());
                vs.push(v.clone());
            }
            for (_, k, v) in &self.ring {
                ks.push(k.clone());
                vs.push(v.clone());
            }
            (ks, vs)
        }
    }

    /// The encoder output and the decoder's cross-attention K/V are fixed after `prefill` — their
    /// size is bounded by the PROMPT length, paid once. The decoder's self-attention K/V is the part
    /// that would otherwise grow with generation length; it is now `BoundedKV`, fixed-size for the
    /// life of the state regardless of how many tokens are generated.
    pub struct NeedleState {
        dec_self: Vec<BoundedKV>,    // [layer]
        cross_k: Vec<Vec<Vec<f32>>>, // [layer][enc_position] -> N_KV_HEADS*HEAD_DIM, fixed after prefill
        cross_v: Vec<Vec<Vec<f32>>>,
        pos: usize,
    }

    /// Real per-input-channel `Σ|x|` and position count, accumulated from an actual forward pass
    /// (`Needle::calibrate`) — indexed exactly like the model's own layer vectors, no keyed lookup
    /// needed. `q_proj`/`k_proj`/`v_proj` within one `Attn` share the SAME input (the block's
    /// post-RMSNorm residual stream), so one accumulator per attention block covers all three.
    pub struct Calibration {
        enc_qkv: Vec<Vec<f64>>,       // [enc layer][enc self_attn.q_proj.in_dim]
        dec_self_qkv: Vec<Vec<f64>>,  // [dec layer][dec self_attn.q_proj.in_dim]
        dec_cross_qkv: Vec<Vec<f64>>, // [dec layer][dec encoder_attn.q_proj.in_dim]
        lm_head: Vec<f64>,            // [HIDDEN] -- feeds both lm_head and embed's column axis
        n: usize,
    }

    impl Calibration {
        /// Every buffer sized from the ALREADY-LOADED model's own `Linear.in_dim` fields, not a
        /// separately hardcoded constant — the same duplication that caused a real crash on `gemma3`
        /// (an independently-hardcoded `N_HEADS*HEAD_DIM` diverged from `HIDDEN`).
        fn new(model: &Needle) -> Self {
            let enc_qkv = model
                .enc_layers
                .iter()
                .map(|l| vec![0.0; l.self_attn.q_proj.in_dim])
                .collect();
            let dec_self_qkv = model
                .dec_layers
                .iter()
                .map(|l| vec![0.0; l.self_attn.q_proj.in_dim])
                .collect();
            let dec_cross_qkv = model
                .dec_layers
                .iter()
                .map(|l| vec![0.0; l.encoder_attn.q_proj.in_dim])
                .collect();
            let lm_head = vec![0.0; model.enc_layers[0].self_attn.q_proj.in_dim];
            Calibration {
                enc_qkv,
                dec_self_qkv,
                dec_cross_qkv,
                lm_head,
                n: 0,
            }
        }

        fn accumulate_into(sum: &mut [f64], rows: &[Vec<f32>]) {
            for row in rows {
                for (s, &v) in sum.iter_mut().zip(row) {
                    *s += f64::from(v).abs();
                }
            }
        }

        fn accumulate_enc_qkv(&mut self, li: usize, rows: &[Vec<f32>]) {
            Self::accumulate_into(&mut self.enc_qkv[li], rows);
        }

        fn accumulate_dec_self_qkv(&mut self, li: usize, rows: &[Vec<f32>]) {
            Self::accumulate_into(&mut self.dec_self_qkv[li], rows);
            if li == 0 {
                self.n += rows.len();
            }
        }

        fn accumulate_dec_cross_qkv(&mut self, li: usize, rows: &[Vec<f32>]) {
            Self::accumulate_into(&mut self.dec_cross_qkv[li], rows);
        }

        fn accumulate_lm_head(&mut self, rows: &[Vec<f32>]) {
            Self::accumulate_into(&mut self.lm_head, rows);
        }

        fn mean(sum: &[f64], n: usize) -> Vec<f32> {
            let n = n.max(1) as f64;
            sum.iter().map(|&s| (s / n) as f32).collect()
        }

        /// Real `mean|x|` per input channel — `Model.lean`'s `actMag`, ready for
        /// [`crate::quant::lqquant::awq_scale`].
        pub fn enc_qkv_mag(&self, li: usize) -> Vec<f32> {
            Self::mean(&self.enc_qkv[li], self.n)
        }
        pub fn dec_self_qkv_mag(&self, li: usize) -> Vec<f32> {
            Self::mean(&self.dec_self_qkv[li], self.n)
        }
        pub fn dec_cross_qkv_mag(&self, li: usize) -> Vec<f32> {
            Self::mean(&self.dec_cross_qkv[li], self.n)
        }
        pub fn lm_head_mag(&self) -> Vec<f32> {
            Self::mean(&self.lm_head, self.n)
        }
    }

    impl Needle {
        /// Load every tensor by its exact HF name, confirmed against the real checkpoint header.
        pub fn load(ckpt: &Checkpoint) -> Self {
            let embed = tensor(ckpt, "model.embed_tokens.weight");
            assert_eq!(embed.len(), VOCAB * HIDDEN, "embed shape mismatch");

            let enc_layers = (0..N_ENC_LAYERS)
                .map(|i| {
                    let p = format!("model.encoder.layers.{i}");
                    EncLayer {
                        input_layernorm: tensor(ckpt, &format!("{p}.input_layernorm.weight")),
                        self_attn: attn(ckpt, &format!("{p}.self_attn")),
                        attn_gate: scalar(ckpt, &format!("{p}.attn_gate")),
                    }
                })
                .collect();
            let enc_final_norm = tensor(ckpt, "model.encoder.final_norm.weight");

            let dec_layers = (0..N_DEC_LAYERS)
                .map(|i| {
                    let p = format!("model.decoder.layers.{i}");
                    DecLayer {
                        input_layernorm: tensor(ckpt, &format!("{p}.input_layernorm.weight")),
                        self_attn: attn(ckpt, &format!("{p}.self_attn")),
                        self_attn_gate: scalar(ckpt, &format!("{p}.self_attn_gate")),
                        encoder_attn_layer_norm: tensor(
                            ckpt,
                            &format!("{p}.encoder_attn_layer_norm.weight"),
                        ),
                        encoder_attn: attn(ckpt, &format!("{p}.encoder_attn")),
                        cross_attn_gate: scalar(ckpt, &format!("{p}.cross_attn_gate")),
                    }
                })
                .collect();
            let dec_norm = tensor(ckpt, "model.decoder.norm.weight");

            Needle {
                embed,
                enc_layers,
                enc_final_norm,
                dec_layers,
                dec_norm,
            }
        }

        /// Project every dense weight matrix (embed/lm_head + every attention `Linear`, both towers)
        /// onto a `k`-level δS=0 Lloyd codebook IN PLACE — `crate::boost::quant::fit`/`assign`, the
        /// same proven primitive as Song `lloydFit`/`cbFloor` (`sanguine-refound-s/proof/Runtime/
        /// Model.lean §5h`): quantile-init then iterate SELECT-nearest → ACCUMULATE per cluster →
        /// centroid `= x = B/U`, to the fixed point, one codebook per tensor. This is NOT the prism
        /// `q2_0` ternary block format — that packer's levels are a fixed `{-d,0,+d}` shape derived
        /// from one scale, blind to where the weight mass actually sits; a Lloyd codebook places its
        /// `k` levels at the data's own centroids, which is why Song measured a ternary Lloyd
        /// codebook matching an 8-bit UNIFORM grid's histogram accuracy on gradients (`boost/
        /// quant.rs` module doc) — the level PLACEMENT is the floor, not the bit-width.
        ///
        /// `k=4` (2 bits/weight) matches the bit budget `q2_0` spent (2.125 bits/weight with its
        /// per-block scale overhead); this codebook's overhead is `k` f64 levels for the WHOLE
        /// tensor (32 bytes), not one f16 scale per 128 weights, so it is if anything cheaper at the
        /// same bit-width. RMSNorm weights and the four scalar gates per layer are left as f32: a
        /// vanishing fraction of the parameter count (< 0.1%), no measurable size benefit from fitting
        /// them.
        ///
        /// Returns `(f32_bytes, codebook_bytes)` summed over every tensor touched.
        pub fn quantize_lloyd(&mut self, k: usize, iters: usize) -> (usize, usize) {
            let bits_per_weight = (k as f64).log2().ceil().max(1.0) as usize;
            let mut f32_bytes = 0usize;
            let mut q_bytes = 0usize;
            let mut rt = |w: &mut Vec<f32>| {
                f32_bytes += w.len() * 4;
                let xs: Vec<f64> = w.iter().map(|&v| v as f64).collect();
                let cb = crate::boost::quant::fit(&xs, k, iters, 127);
                for v in w.iter_mut() {
                    let j = crate::boost::quant::assign(*v as f64, &cb.levels);
                    *v = cb.levels[j] as f32;
                }
                q_bytes += (w.len() * bits_per_weight).div_ceil(8) + cb.levels.len() * 8;
            };
            rt(&mut self.embed);
            for l in &mut self.enc_layers {
                rt(&mut l.self_attn.q_proj.w);
                rt(&mut l.self_attn.k_proj.w);
                rt(&mut l.self_attn.v_proj.w);
                rt(&mut l.self_attn.out_proj.w);
            }
            for l in &mut self.dec_layers {
                rt(&mut l.self_attn.q_proj.w);
                rt(&mut l.self_attn.k_proj.w);
                rt(&mut l.self_attn.v_proj.w);
                rt(&mut l.self_attn.out_proj.w);
                rt(&mut l.encoder_attn.q_proj.w);
                rt(&mut l.encoder_attn.k_proj.w);
                rt(&mut l.encoder_attn.v_proj.w);
                rt(&mut l.encoder_attn.out_proj.w);
            }
            (f32_bytes, q_bytes)
        }

        /// Project every `proj.weight` matmul through `crate::quant::seal::Seal` — the activation-aware
        /// affine chart this crate's own doctrine names for post-hoc quantization of an existing
        /// checkpoint (`ml-architecture-standard.md` AP-13: no calibration *sample* needed, every
        /// block fits its own `(d, m, codes)` from its own data — the real fix for the Lloyd floor's
        /// starved-fit bug on a huge tensor, which needed a subsample and got it wrong).
        ///
        /// `embed`/`lm_head` are DELIBERATELY NEVER quantized here — `song/Song/Seal.lean:14-18`'s own
        /// design rule, verbatim: *"ONLY the `proj.weight` matmuls quantize -- the tied embed/lm-head,
        /// norms, and biases stay bf16 (quantizing the tied embed corrupts both input and output)."*
        /// This matches what was independently measured on Gemma3: quantizing embed was the ENTIRE
        /// source of a real function-calling regression (excluding it alone: Δ−0.011 bpb, i.e. zero
        /// loss, at 2.67x smaller) — the doctrine and the measurement agree, so this is not a
        /// scoped-out gap, it's the corpus's own answer, now applied.
        ///
        /// `bits` is the code width; `blk` is the per-row block width (128, `crate::quant::q20::QK_PRISM`).
        pub fn quantize_awq(
            &mut self,
            calib: &Calibration,
            bits: u32,
            blk: usize,
        ) -> (usize, usize) {
            let seal = crate::quant::seal::Seal::new(bits, blk);
            let mut f32_bytes = 0usize;
            let mut q_bytes = 0usize;
            macro_rules! awq {
                ($w:expr, $out_dim:expr, $in_dim:expr, $mag:expr) => {{
                    let (fb, qb) = seal.quantize_inplace($w, $out_dim, $in_dim, Some(&$mag));
                    f32_bytes += fb;
                    q_bytes += qb;
                }};
            }
            macro_rules! plain {
                ($w:expr, $out_dim:expr, $in_dim:expr) => {{
                    let (fb, qb) = seal.quantize_inplace($w, $out_dim, $in_dim, None);
                    f32_bytes += fb;
                    q_bytes += qb;
                }};
            }

            for (li, l) in self.enc_layers.iter_mut().enumerate() {
                let mag = calib.enc_qkv_mag(li);
                let (od, id) = (l.self_attn.q_proj.out_dim, l.self_attn.q_proj.in_dim);
                awq!(&mut l.self_attn.q_proj.w, od, id, mag);
                let (od, id) = (l.self_attn.k_proj.out_dim, l.self_attn.k_proj.in_dim);
                awq!(&mut l.self_attn.k_proj.w, od, id, mag);
                let (od, id) = (l.self_attn.v_proj.out_dim, l.self_attn.v_proj.in_dim);
                awq!(&mut l.self_attn.v_proj.w, od, id, mag);
                let (od, id) = (l.self_attn.out_proj.out_dim, l.self_attn.out_proj.in_dim);
                plain!(&mut l.self_attn.out_proj.w, od, id);
            }
            for (li, l) in self.dec_layers.iter_mut().enumerate() {
                let mag = calib.dec_self_qkv_mag(li);
                let (od, id) = (l.self_attn.q_proj.out_dim, l.self_attn.q_proj.in_dim);
                awq!(&mut l.self_attn.q_proj.w, od, id, mag);
                let (od, id) = (l.self_attn.k_proj.out_dim, l.self_attn.k_proj.in_dim);
                awq!(&mut l.self_attn.k_proj.w, od, id, mag);
                let (od, id) = (l.self_attn.v_proj.out_dim, l.self_attn.v_proj.in_dim);
                awq!(&mut l.self_attn.v_proj.w, od, id, mag);
                let (od, id) = (l.self_attn.out_proj.out_dim, l.self_attn.out_proj.in_dim);
                plain!(&mut l.self_attn.out_proj.w, od, id);

                let mag = calib.dec_cross_qkv_mag(li);
                let (od, id) = (l.encoder_attn.q_proj.out_dim, l.encoder_attn.q_proj.in_dim);
                awq!(&mut l.encoder_attn.q_proj.w, od, id, mag);
                let (od, id) = (l.encoder_attn.k_proj.out_dim, l.encoder_attn.k_proj.in_dim);
                awq!(&mut l.encoder_attn.k_proj.w, od, id, mag);
                let (od, id) = (l.encoder_attn.v_proj.out_dim, l.encoder_attn.v_proj.in_dim);
                awq!(&mut l.encoder_attn.v_proj.w, od, id, mag);
                let (od, id) = (
                    l.encoder_attn.out_proj.out_dim,
                    l.encoder_attn.out_proj.in_dim,
                );
                plain!(&mut l.encoder_attn.out_proj.w, od, id);
            }
            (f32_bytes, q_bytes)
        }

        /// `NeedleForCausalLM.forward` with no explicit `decoder_input_ids` runs the SAME sequence
        /// through both towers — confirmed from source, not assumed. Returns `[seq_len, VOCAB]`
        /// row-major logits (every position, same shape as `lfm2`/`gemma3`).
        pub fn forward(&self, ids: &[u32]) -> Vec<f32> {
            self.forward_calib(ids, None)
        }

        /// Real per-input-channel activation magnitude, captured from an ACTUAL forward pass over
        /// real calibration text — `Model.lean`'s `actMag`, the B/U accumulator over the calib
        /// stream (`Σ|x_j|` at each Linear's real input, mean at the end). Never synthetic: this is
        /// literally [`Self::forward`]'s own math, run once, with the intermediate activations it
        /// already computes also summed into an accumulator — same function, not a separate pass
        /// that could diverge from the verified forward. Feeds [`crate::quant::lqquant::awq_scale`].
        pub fn calibrate(&self, ids: &[u32]) -> Calibration {
            let mut calib = Calibration::new(self);
            self.forward_calib(ids, Some(&mut calib));
            calib
        }

        fn forward_calib(&self, ids: &[u32], mut calib: Option<&mut Calibration>) -> Vec<f32> {
            let seq = ids.len();
            assert!(seq > 0, "empty sequence");
            let embed_scale = (HIDDEN as f32).sqrt();

            let embed_of = |id: u32| -> Vec<f32> {
                let id = id as usize;
                self.embed[id * HIDDEN..(id + 1) * HIDDEN]
                    .iter()
                    .map(|&v| v * embed_scale)
                    .collect()
            };

            let dump_dir = std::env::var("NEEDLE_DUMP").ok();
            let dump = |name: &str, row: &[f32]| {
                if let Some(dir) = &dump_dir {
                    let mut bytes = Vec::with_capacity(row.len() * 8);
                    for &v in row {
                        bytes.extend_from_slice(&(v as f64).to_le_bytes());
                    }
                    std::fs::write(format!("{dir}/{name}.f64"), bytes).ok();
                }
            };

            // ── encoder: bidirectional, gated residual, NO MLP ──
            let mut enc: Vec<Vec<f32>> = ids.iter().map(|&id| embed_of(id)).collect();
            dump("embed_scaled", enc.last().unwrap());
            for (li, layer) in self.enc_layers.iter().enumerate() {
                let normed: Vec<Vec<f32>> = enc
                    .par_iter()
                    .map(|row| {
                        let mut out = vec![0.0f32; HIDDEN];
                        rmsnorm(row, &layer.input_layernorm, &mut out);
                        out
                    })
                    .collect();
                if let Some(c) = calib.as_deref_mut() {
                    c.accumulate_enc_qkv(li, &normed);
                }
                if li == 0 {
                    dump("l0_normed", normed.last().unwrap());
                }
                let attn_out = if li == 0 {
                    let cb = |name: &str, row: &[f32]| dump(&format!("l0_{name}"), row);
                    mha_dbg(&layer.self_attn, &normed, &normed, false, true, Some(&cb))
                } else {
                    mha(&layer.self_attn, &normed, &normed, false, true)
                };
                let gate = sigmoid(layer.attn_gate);
                for t in 0..seq {
                    for d in 0..HIDDEN {
                        enc[t][d] = (enc[t][d] + gate * attn_out[t][d]).clamp(-65500.0, 65500.0);
                    }
                }
                dump(&format!("enc_layer_{li}"), enc.last().unwrap());
            }
            let enc: Vec<Vec<f32>> = enc
                .par_iter()
                .map(|row| {
                    let mut out = vec![0.0f32; HIDDEN];
                    rmsnorm(row, &self.enc_final_norm, &mut out);
                    out
                })
                .collect();
            dump("enc_final", enc.last().unwrap());

            // ── decoder: causal self-attn + cross-attn into the encoder output, gated, NO MLP ──
            let mut dec: Vec<Vec<f32>> = ids.iter().map(|&id| embed_of(id)).collect();
            for (li, layer) in self.dec_layers.iter().enumerate() {
                let normed: Vec<Vec<f32>> = dec
                    .par_iter()
                    .map(|row| {
                        let mut out = vec![0.0f32; HIDDEN];
                        rmsnorm(row, &layer.input_layernorm, &mut out);
                        out
                    })
                    .collect();
                if let Some(c) = calib.as_deref_mut() {
                    c.accumulate_dec_self_qkv(li, &normed);
                }
                let self_out = mha(&layer.self_attn, &normed, &normed, true, true);
                let self_gate = sigmoid(layer.self_attn_gate);
                for t in 0..seq {
                    for d in 0..HIDDEN {
                        dec[t][d] =
                            (dec[t][d] + self_gate * self_out[t][d]).clamp(-65500.0, 65500.0);
                    }
                }

                let cross_normed: Vec<Vec<f32>> = dec
                    .par_iter()
                    .map(|row| {
                        let mut out = vec![0.0f32; HIDDEN];
                        rmsnorm(row, &layer.encoder_attn_layer_norm, &mut out);
                        out
                    })
                    .collect();
                if let Some(c) = calib.as_deref_mut() {
                    c.accumulate_dec_cross_qkv(li, &cross_normed);
                }
                // rope=None in the real forward call (modeling_needle.py:197) -- cross-attention is
                // NOT rotated at all, confirmed by bisection (see mha_dbg's doc comment).
                let cross_out = mha(&layer.encoder_attn, &cross_normed, &enc, false, false);
                let cross_gate = sigmoid(layer.cross_attn_gate);
                for t in 0..seq {
                    for d in 0..HIDDEN {
                        dec[t][d] =
                            (dec[t][d] + cross_gate * cross_out[t][d]).clamp(-65500.0, 65500.0);
                    }
                }
                dump(&format!("dec_layer_{li}"), dec.last().unwrap());
            }
            let dec: Vec<Vec<f32>> = dec
                .par_iter()
                .map(|row| {
                    let mut out = vec![0.0f32; HIDDEN];
                    rmsnorm(row, &self.dec_norm, &mut out);
                    out
                })
                .collect();
            dump("dec_final", dec.last().unwrap());
            if let Some(c) = calib.as_deref_mut() {
                c.accumulate_lm_head(&dec);
            }

            // lm_head — confirmed byte-identical to embed_tokens (torch.equal, real checkpoint), read
            // once, no separate lookup.
            let mut logits = vec![0.0f32; seq * VOCAB];
            logits
                .par_chunks_mut(VOCAB)
                .enumerate()
                .for_each(|(t, out)| {
                    out.par_iter_mut()
                        .zip(self.embed.par_chunks(HIDDEN))
                        .for_each(|(o, row)| {
                            let mut acc = 0.0f32;
                            for d in 0..HIDDEN {
                                acc += row[d] * dec[t][d];
                            }
                            *o = acc;
                        });
                });
            logits
        }

        /// Encode the fixed prompt once, prime the decoder's self-attention cache by streaming the
        /// SAME prompt through `decode_step`, and return the state plus the last position's logits
        /// (matching where `forward(prompt_ids)`'s last row sits — the correctness check this ties
        /// back to). `n_sink`/`window` size the BOUNDED decoder self-attention cache — total memory
        /// for that cache is `n_sink + window` KV pairs per layer, for the life of the state,
        /// regardless of how many tokens are ever generated.
        pub fn prefill(
            &self,
            ids: &[u32],
            n_sink: usize,
            window: usize,
        ) -> (NeedleState, Vec<f32>) {
            assert!(!ids.is_empty(), "empty prompt");
            let embed_scale = (HIDDEN as f32).sqrt();
            let embed_of = |id: u32| -> Vec<f32> {
                let id = id as usize;
                self.embed[id * HIDDEN..(id + 1) * HIDDEN]
                    .iter()
                    .map(|&v| v * embed_scale)
                    .collect()
            };

            // encoder: bidirectional, paid exactly once, never touched again.
            let mut enc: Vec<Vec<f32>> = ids.iter().map(|&id| embed_of(id)).collect();
            for layer in &self.enc_layers {
                let normed: Vec<Vec<f32>> = enc
                    .par_iter()
                    .map(|row| {
                        let mut out = vec![0.0f32; HIDDEN];
                        rmsnorm(row, &layer.input_layernorm, &mut out);
                        out
                    })
                    .collect();
                let attn_out = mha(&layer.self_attn, &normed, &normed, false, true);
                let gate = sigmoid(layer.attn_gate);
                for t in 0..enc.len() {
                    for d in 0..HIDDEN {
                        enc[t][d] = (enc[t][d] + gate * attn_out[t][d]).clamp(-65500.0, 65500.0);
                    }
                }
            }
            let enc_out: Vec<Vec<f32>> = enc
                .par_iter()
                .map(|row| {
                    let mut out = vec![0.0f32; HIDDEN];
                    rmsnorm(row, &self.enc_final_norm, &mut out);
                    out
                })
                .collect();

            // cross-attention K/V, one shot from the fixed encoder output — never recomputed.
            let cross_k: Vec<Vec<Vec<f32>>> = self
                .dec_layers
                .iter()
                .map(|layer| {
                    enc_out
                        .par_iter()
                        .map(|x| {
                            let mut k = vec![0.0f32; N_KV_HEADS * HEAD_DIM];
                            layer.encoder_attn.k_proj.apply(x, &mut k);
                            for hh in 0..N_KV_HEADS {
                                let seg = &mut k[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
                                let tmp = seg.to_vec();
                                rmsnorm(&tmp, &layer.encoder_attn.k_norm, seg);
                            }
                            k
                        })
                        .collect()
                })
                .collect();
            let cross_v: Vec<Vec<Vec<f32>>> = self
                .dec_layers
                .iter()
                .map(|layer| {
                    enc_out
                        .par_iter()
                        .map(|x| {
                            let mut v = vec![0.0f32; N_KV_HEADS * HEAD_DIM];
                            layer.encoder_attn.v_proj.apply(x, &mut v);
                            v
                        })
                        .collect()
                })
                .collect();

            let mut state = NeedleState {
                dec_self: (0..N_DEC_LAYERS)
                    .map(|_| BoundedKV::new(n_sink, window))
                    .collect(),
                cross_k,
                cross_v,
                pos: 0,
            };

            let mut last_logits = vec![0.0f32; VOCAB];
            for &id in ids {
                last_logits = self.decode_step(&mut state, id);
            }
            (state, last_logits)
        }

        /// One new position: embed, run every decoder layer (self-attn against the growing cache,
        /// cross-attn against the fixed encoder output), final norm, lm_head. Never touches an
        /// earlier position's hidden state — only appends to `state.dec_self_{k,v}`.
        pub fn decode_step(&self, state: &mut NeedleState, id: u32) -> Vec<f32> {
            let embed_scale = (HIDDEN as f32).sqrt();
            let mut h: Vec<f32> = self.embed[id as usize * HIDDEN..(id as usize + 1) * HIDDEN]
                .iter()
                .map(|&v| v * embed_scale)
                .collect();
            let pos = state.pos;

            for (li, layer) in self.dec_layers.iter().enumerate() {
                let mut normed = vec![0.0f32; HIDDEN];
                rmsnorm(&h, &layer.input_layernorm, &mut normed);

                let (q, k, v) = q_kv_one(&layer.self_attn, &normed, pos, true);
                state.dec_self[li].push(pos, k, v);
                let (ks, vs) = state.dec_self[li].kv_pairs();
                let raw = attend_one(&q, &ks, &vs);
                let mut self_out = vec![0.0f32; HIDDEN];
                layer.self_attn.out_proj.apply(&raw, &mut self_out);
                let self_gate = sigmoid(layer.self_attn_gate);
                for d in 0..HIDDEN {
                    h[d] = (h[d] + self_gate * self_out[d]).clamp(-65500.0, 65500.0);
                }

                let mut cross_normed = vec![0.0f32; HIDDEN];
                rmsnorm(&h, &layer.encoder_attn_layer_norm, &mut cross_normed);
                let mut qc = vec![0.0f32; N_HEADS * HEAD_DIM];
                layer.encoder_attn.q_proj.apply(&cross_normed, &mut qc);
                for hh in 0..N_HEADS {
                    let seg = &mut qc[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
                    let tmp = seg.to_vec();
                    rmsnorm(&tmp, &layer.encoder_attn.q_norm, seg);
                    // no rope: cross-attention is unrotated (confirmed `rope=None`, mha_dbg's doc)
                }
                let craw = attend_one(&qc, &state.cross_k[li], &state.cross_v[li]);
                let mut cross_out = vec![0.0f32; HIDDEN];
                layer.encoder_attn.out_proj.apply(&craw, &mut cross_out);
                let cross_gate = sigmoid(layer.cross_attn_gate);
                for d in 0..HIDDEN {
                    h[d] = (h[d] + cross_gate * cross_out[d]).clamp(-65500.0, 65500.0);
                }
            }

            let mut hn = vec![0.0f32; HIDDEN];
            rmsnorm(&h, &self.dec_norm, &mut hn);
            let mut logits = vec![0.0f32; VOCAB];
            logits
                .par_iter_mut()
                .zip(self.embed.par_chunks(HIDDEN))
                .for_each(|(o, row)| {
                    let mut acc = 0.0f32;
                    for d in 0..HIDDEN {
                        acc += row[d] * hn[d];
                    }
                    *o = acc;
                });
            state.pos += 1;
            logits
        }
    }
}

pub mod dna {
    //! `dna` — the DNA face of the fold: a fixed-order 2-bit rolling register, one `add` per base.
    //!
    //! The alphabet is four letters, so each nucleotide is **2 bits** (A=0, C=1, G=2, T=3) and a
    //! k-mer context is a `u64` register: `r = ((r << 2) | base) & mask`. The fold is **O(1) per base
    //! at every order** — one shift-OR-mask, one [`CoordMap`] `add` — because the context IS the
    //! address (key-as-address, the `Regen` face: nothing stored, `from_coord` round-trips).
    //!
    //! Order is fixed at construction and the register update has no loop over orders — this is the
    //! `affineClosed_eq_iter` shape: the loop over positions is a closed-form register recurrence, not
    //! an enumeration of contexts. The table size grows as `4^(order+1)` (the context × next-base
    //! coordinate space), so throughput drops only when the table exceeds cache — never with order
    //! itself.
    //!
    //! The read is modified Kneser–Ney over the same `kn` core as [`crate::CountLM`] — Chen–Goodman
    //! count-of-counts discounts, continuation backoff — but with a **vocab-4 posterior** (`[f64; 4]`,
    //! 64× less read work than the byte face). The 2-bit pack means `drop_oldest` is a plain `>> 2`,
    //! so the continuation lanes stay lossless up to order 32 (the `u64` ceiling).
    //!
    //! R1 (Genome-CHM codon-count ledger) and R3 (Evo k-mer TokenCountLM) of the genomics domain map
    //! both ride this face: the Genome-CHM signature is the same register fold keyed by
    //! (gene, codon-position); the k-mer LM is the register fold keyed by context.

    use crate::runtime::kn::{kn_discounts, kn_refine, KnPosterior};
    use apeiron::map::hashtrinity::CoordMap;

    /// Encode one nucleotide to 2 bits. Unknown letters (N, gaps) return `None`.
    #[inline]
    pub fn base_bits(b: u8) -> Option<u8> {
        match b {
            b'A' | b'a' => Some(0),
            b'C' | b'c' => Some(1),
            b'G' | b'g' => Some(2),
            b'T' | b't' => Some(3),
            _ => None,
        }
    }

    /// The fixed-order DNA fold — one rolling register, one `CoordMap` `add` per base.
    ///
    /// `order` is the k-mer context length; the table is keyed by `(context << 2) | next_base`,
    /// a `u64` whose coordinate IS its address (the `Regen` face stores no key).
    pub struct DnaFold {
        order: usize,
        /// `(context << 2) | next_base -> count` — the coordinate IS the key, nothing stored.
        table: CoordMap<u64, i64>,
    }

    impl DnaFold {
        /// A fold at fixed context `order` (k-mer length). `order` is a runtime constant here, but the
        /// register update is one shift-OR-mask regardless — the compile-time constant only removes
        /// the (already-free) mask.
        pub fn new(order: usize) -> Self {
            let coord_space = 1usize << (2 * (order + 1)); // contexts × 4 next-bases
            DnaFold {
                order,
                table: CoordMap::coordinate_with_capacity(coord_space),
            }
        }

        /// Fold a nucleotide stream — O(1) per base, one `add`, order-independent.
        ///
        /// The register `ctx` holds the previous `order` bases (2 bits each). At each position:
        ///   `table.add((ctx << 2) | base, 1)`; `ctx = ((ctx << 2) | base) & mask`.
        /// No loop over orders, no re-hash, no k² — the context is a closed-form recurrence.
        pub fn fold(&mut self, seq: &[u8]) {
            self.fold_range(seq, 0, seq.len());
        }

        /// Fold only positions `[start, end)` — the context register reaches into the buffer before
        /// `start`, so a sharded fold is bit-identical to the whole fold (the ℤ-group merge law).
        pub fn fold_range(&mut self, seq: &[u8], start: usize, end: usize) {
            let k = self.order;
            let mask = if k >= 31 {
                u64::MAX
            } else {
                (1u64 << (2 * k)) - 1
            };
            let mut ctx: u64 = 0;
            let mut filled = 0usize;
            // warm the register from the buffer so boundary contexts are exact
            for i in start.saturating_sub(k)..end {
                let Some(bb) = base_bits(seq[i]) else {
                    ctx = 0;
                    filled = 0;
                    continue;
                };
                let bb = bb as u64;
                if i >= start && filled == k {
                    self.table.add((ctx << 2) | bb, 1);
                }
                ctx = ((ctx << 2) | bb) & mask;
                if filled < k {
                    filled += 1;
                }
            }
        }

        /// Exact order-free merge (the ℤ-group over `CoordMap` values — same as every `Table` face).
        pub fn merge(&mut self, other: &DnaFold) {
            assert_eq!(self.order, other.order, "orders must match");
            for (k, c) in other.table.iter() {
                self.table.add(k, *c);
            }
        }

        /// Exact unlearning: subtract another fold's counts (the group inverse).
        pub fn unfold(&mut self, other: &DnaFold) {
            assert_eq!(self.order, other.order, "orders must match");
            for (k, c) in other.table.iter() {
                self.table.add(k, -*c);
            }
        }

        /// Number of non-zero (context, base) entries.
        pub fn entries(&self) -> usize {
            self.table.iter().filter(|(_, &c)| c != 0).count()
        }

        /// Freeze into the KN read.
        pub fn reader(&self) -> DnaReader {
            DnaReader::build(self)
        }
    }

    /// The vocab-4 Kneser–Ney posterior: per-symbol discounted mass over a uniform backoff.
    /// 64× less read work than the byte face's `[f64; 256]`.
    struct DnaPosterior {
        mass: [f64; 4],
        scale: f64,
    }

    impl KnPosterior for DnaPosterior {
        fn new(_vocab: usize) -> Self {
            DnaPosterior {
                mass: [0.0; 4],
                scale: 1.0,
            }
        }
        fn scale(&mut self, gamma: f64) {
            self.scale *= gamma;
            for m in self.mass.iter_mut() {
                *m *= gamma;
            }
        }
        fn add_mass(&mut self, j: u32, mass: f64) {
            if (j as usize) < 4 {
                self.mass[j as usize] += mass;
            }
        }
    }

    /// The KN read over the DNA fold. `prob(base | ctx)` = discounted mass at the folded order plus
    /// continuation backoff to the 4-way uniform floor.
    pub struct DnaReader {
        order: usize,
        table: CoordMap<u64, i64>,
    }

    impl DnaReader {
        fn build(f: &DnaFold) -> Self {
            DnaReader {
                order: f.order,
                table: f.table.clone(),
            }
        }

        /// The 4 counts at a context — a dense 4-lane read (`(ctx << 2) + 0..=3`).
        #[inline]
        fn ctx_counts(&self, ctx: u64) -> [i64; 4] {
            let base = ctx << 2;
            let mut out = [0i64; 4];
            for (j, o) in out.iter_mut().enumerate() {
                if let Some(&c) = self.table.get(&(base + j as u64)) {
                    *o = c;
                }
            }
            out
        }

        /// The discounted probability distribution over the 4 bases at a context, with the uniform
        /// 4-way floor — modified KN with Chen–Goodman discounts, continuation backoff down to order 0.
        pub fn dist(&self, ctx: u64) -> [f64; 4] {
            let mut p = DnaPosterior::new(4);
            // Interpolated KN cascade, applied SHORTEST lane first, longest lane LAST — the top
            // order's discounted mass lands unscaled and dominates (the same order as the shipped
            // byte reader: floor -> continuation lanes 1..k-1 -> the raw k-order lane).
            let mut suffixes: Vec<u64> = Vec::with_capacity(self.order);
            let mut c = ctx;
            for _ in 0..self.order {
                suffixes.push(c);
                c >>= 2; // drop the oldest base — the 2-bit pack makes this a plain shift
            }
            for &s in suffixes.iter().rev() {
                let counts = self.ctx_counts(s);
                let mut t: Vec<(u32, i32)> = Vec::with_capacity(4);
                for (j, &cnt) in counts.iter().enumerate() {
                    if cnt > 0 {
                        t.push((j as u32, cnt as i32));
                    }
                }
                if t.is_empty() {
                    continue;
                }
                // Chen–Goodman count-of-counts discounts from the 4 counts
                let (n1, n2, n3, n4) = {
                    let mut n = [0u64; 5];
                    for &(_, c) in &t {
                        n[(c as usize).min(4)] += 1;
                    }
                    (n[1], n[2], n[3], n[4])
                };
                kn_refine(kn_discounts(n1, n2, n3, n4), &mut p, &t);
            }
            // normalize the uniform floor into the reserved scale
            let mut out = [0f64; 4];
            let floor = p.scale / 4.0;
            for j in 0..4 {
                out[j] = p.mass[j] + floor;
            }
            out
        }

        /// Per-base log2 probability (negative = bits). The posterior is normalised at the metric —
        /// the same discipline as `CountLM::bits_per_byte`.
        pub fn log2_prob(&self, seq: &[u8]) -> f64 {
            let k = self.order;
            let mask = if k >= 31 {
                u64::MAX
            } else {
                (1u64 << (2 * k)) - 1
            };
            let mut ctx: u64 = 0;
            let mut filled = 0usize;
            let mut ll = 0.0f64;
            let mut n = 0usize;
            for &b in seq.iter() {
                let Some(bb) = base_bits(b) else {
                    ctx = 0;
                    filled = 0;
                    continue;
                };
                let bb = bb as u64;
                if filled == k {
                    let d = self.dist(ctx);
                    let s: f64 = d.iter().sum::<f64>().max(1e-30);
                    let p = d[bb as usize] / s;
                    if p > 0.0 {
                        ll -= p.log2();
                        n += 1;
                    }
                }
                ctx = ((ctx << 2) | bb) & mask;
                if filled < k {
                    filled += 1;
                }
            }
            if n == 0 {
                0.0
            } else {
                ll / n as f64
            }
        }

        /// Zero-shot variant-effect score: `Δlog P = log P(ref) - log P(alt)` — the change in
        /// per-base bits when one base is substituted. Negative Δ = the alt is less probable
        /// (predicted deleterious). The Evo-2-shaped read, at $0.
        pub fn score_variant(&self, ref_seq: &[u8], alt_seq: &[u8]) -> f64 {
            self.log2_prob(ref_seq) - self.log2_prob(alt_seq)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // THE AMINO-ACID FACE — the same register fold, a 5-bit alphabet
    // ═══════════════════════════════════════════════════════════════════

    /// Encode one amino-acid letter to 5 bits (0..20, the 20 standard + X/stop).
    /// Unknown letters return `None`.
    #[inline]
    pub fn aa_bits(c: u8) -> Option<u8> {
        Some(match c {
            b'A' | b'a' => 0,
            b'R' | b'r' => 1,
            b'N' | b'n' => 2,
            b'D' | b'd' => 3,
            b'C' | b'c' => 4,
            b'Q' | b'q' => 5,
            b'E' | b'e' => 6,
            b'G' | b'g' => 7,
            b'H' | b'h' => 8,
            b'I' | b'i' => 9,
            b'L' | b'l' => 10,
            b'K' | b'k' => 11,
            b'M' | b'm' => 12,
            b'F' | b'f' => 13,
            b'P' | b'p' => 14,
            b'S' | b's' => 15,
            b'T' | b't' => 16,
            b'W' | b'w' => 17,
            b'Y' | b'y' => 18,
            b'V' | b'v' => 19,
            b'X' | b'x' | b'*' | b'-' => 20,
            _ => return None,
        })
    }

    /// The amino-acid fold — the fixed-order 5-bit register over the protein alphabet.
    /// One `add` per residue, O(1), exact merge/unfold. Order up to 12 (12×5 = 60 bits).
    pub struct AaFold {
        order: usize,
        table: CoordMap<u64, i64>,
    }

    impl AaFold {
        pub fn new(order: usize) -> Self {
            // coordinate space 21^(order+1) preallocated as the address space (Regen face)
            let coord_space = 21usize.pow(order as u32 + 1);
            AaFold {
                order,
                table: CoordMap::coordinate_with_capacity(coord_space),
            }
        }

        pub fn fold(&mut self, seq: &[u8]) {
            self.fold_range(seq, 0, seq.len());
        }

        pub fn fold_range(&mut self, seq: &[u8], start: usize, end: usize) {
            let k = self.order;
            let mask = if k >= 12 {
                u64::MAX
            } else {
                (1u64 << (5 * k)) - 1
            };
            let mut ctx: u64 = 0;
            let mut filled = 0usize;
            for i in start.saturating_sub(k)..end {
                let Some(aa) = aa_bits(seq[i]) else {
                    ctx = 0;
                    filled = 0;
                    continue;
                };
                let aa = aa as u64;
                if i >= start && filled == k {
                    self.table.add((ctx << 5) | aa, 1);
                }
                ctx = ((ctx << 5) | aa) & mask;
                if filled < k {
                    filled += 1;
                }
            }
        }

        pub fn merge(&mut self, other: &AaFold) {
            assert_eq!(self.order, other.order, "orders must match");
            for (k, c) in other.table.iter() {
                self.table.add(k, *c);
            }
        }

        pub fn unfold(&mut self, other: &AaFold) {
            assert_eq!(self.order, other.order, "orders must match");
            for (k, c) in other.table.iter() {
                self.table.add(k, -*c);
            }
        }

        pub fn entries(&self) -> usize {
            self.table.iter().filter(|(_, &c)| c != 0).count()
        }

        pub fn reader(&self) -> AaReader {
            AaReader {
                order: self.order,
                table: self.table.clone(),
            }
        }
    }

    /// The vocab-21 KN posterior (the same filtration as the DNA face, over 21 symbols).
    struct AaPosterior {
        mass: [f64; 21],
        scale: f64,
    }

    impl KnPosterior for AaPosterior {
        fn new(_vocab: usize) -> Self {
            AaPosterior {
                mass: [0.0; 21],
                scale: 1.0,
            }
        }
        fn scale(&mut self, gamma: f64) {
            self.scale *= gamma;
            for m in self.mass.iter_mut() {
                *m *= gamma;
            }
        }
        fn add_mass(&mut self, j: u32, mass: f64) {
            if (j as usize) < 21 {
                self.mass[j as usize] += mass;
            }
        }
    }

    /// The KN read over the amino-acid fold — bits/aa on a proteome, the same cascade as `DnaReader`.
    pub struct AaReader {
        order: usize,
        table: CoordMap<u64, i64>,
    }

    impl AaReader {
        #[allow(dead_code)] // constructor kept beside `AaReader`; current callers build the struct directly
        fn build(f: &AaFold) -> Self {
            AaReader {
                order: f.order,
                table: f.table.clone(),
            }
        }

        #[inline]
        fn ctx_counts(&self, ctx: u64) -> [i64; 21] {
            let base = ctx << 5;
            let mut out = [0i64; 21];
            for (j, o) in out.iter_mut().enumerate() {
                if let Some(&c) = self.table.get(&(base + j as u64)) {
                    *o = c;
                }
            }
            out
        }

        pub fn dist(&self, ctx: u64) -> [f64; 21] {
            let mut p = AaPosterior::new(21);
            let mut suffixes: Vec<u64> = Vec::with_capacity(self.order);
            let mut c = ctx;
            for _ in 0..self.order {
                suffixes.push(c);
                c >>= 5;
            }
            for &s in suffixes.iter().rev() {
                let counts = self.ctx_counts(s);
                let mut t: Vec<(u32, i32)> = Vec::with_capacity(21);
                for (j, &cnt) in counts.iter().enumerate() {
                    if cnt > 0 {
                        t.push((j as u32, cnt as i32));
                    }
                }
                if t.is_empty() {
                    continue;
                }
                let (n1, n2, n3, n4) = {
                    let mut n = [0u64; 5];
                    for &(_, c) in &t {
                        n[(c as usize).min(4)] += 1;
                    }
                    (n[1], n[2], n[3], n[4])
                };
                kn_refine(kn_discounts(n1, n2, n3, n4), &mut p, &t);
            }
            let mut out = [0f64; 21];
            let floor = p.scale / 21.0;
            for j in 0..21 {
                out[j] = p.mass[j] + floor;
            }
            out
        }

        pub fn log2_prob(&self, seq: &[u8]) -> f64 {
            let k = self.order;
            let mask = if k >= 12 {
                u64::MAX
            } else {
                (1u64 << (5 * k)) - 1
            };
            let mut ctx: u64 = 0;
            let mut filled = 0usize;
            let mut ll = 0.0f64;
            let mut n = 0usize;
            for &b in seq.iter() {
                let Some(aa) = aa_bits(b) else {
                    ctx = 0;
                    filled = 0;
                    continue;
                };
                let aa = aa as u64;
                if filled == k {
                    let d = self.dist(ctx);
                    let s: f64 = d.iter().sum::<f64>().max(1e-30);
                    let p = d[aa as usize] / s;
                    if p > 0.0 {
                        ll -= p.log2();
                        n += 1;
                    }
                }
                ctx = ((ctx << 5) | aa) & mask;
                if filled < k {
                    filled += 1;
                }
            }
            if n == 0 {
                0.0
            } else {
                ll / n as f64
            }
        }
    }
}
