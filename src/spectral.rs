//! `spectral` — the spectral coupling encoder: a representation LEARNED from data, closed-form.
//!
//! Rust port of `sanguine proof/Runtime/SpectralFold.lean` (`couplingFromPairs` → `specTopModes` →
//! `specEmbed`), the one primitive in the corpus that has beaten a gradient-trained encoder:
//!
//! ```text
//! spectral r=64   heldout MSE 0.006085
//! random  r=64                0.006217
//! Torch-JEPA SGD              0.006249   <- closed-form beats gradient-trained
//! spectral r=4    acc 0.4141  vs random r=4 acc 0.0015 (below chance) -- 1000x
//! ```
//!
//! **Why this module exists.** A corpus-wide review found the dominant plateau (9 of 13 ML drafts)
//! is a *representation* ceiling: the fold solves the readout exactly but every architecture fed it
//! a FIXED feature map — random projections, Fourier bases, spline bumps, hand-thresholded ink
//! quantiles. Eleven attempts to learn the lift by stacking more folds over a fixed one all lost
//! (−4.9, −11.6, −12.0, −20 accuracy points, …): *"holding the lift fixed and optimizing the read
//! harder moved every number DOWN. The bottleneck is the lift, not the read"*
//! (`graph-closedform-vs-gnn/NOTES.md:43`).
//!
//! This is the exception. It does not stack reads over a fixed lift — it **fits the lift itself**
//! from the data's own co-occurrence geometry, in one pass, no gradients:
//!
//! 1. **[`Coupling`] — the B/U accumulator.** Sparse symmetric co-occurrence `C[a][b]`, built by
//!    streaming `(a, b, w)` pairs. A commutative monoid like every other fold here, so `merge` and
//!    `unfold` come free and exact.
//! 2. **[`Coupling::top_modes`] — the spinor collapse.** Power-iterate `cover ∘ deflate` to each
//!    dominant eigenmode. `cover` is `x = B/U` at the vector (normalise); the boost is the sparse
//!    fold over the accumulator's own nonzeros — O(edges) per iteration, never a dense `N²` scan.
//! 3. **[`SpectralEncoder::embed`] — the read.** A node's coordinate in each mode. That vector IS
//!    the learned feature; feed it wherever a fixed random projection went before.
//!
//! **And [`Coupling::cone_fraction`] is the diagnostic that says whether to bother.** `Σλ_k² / ‖C‖²_F`
//! — the share of the coupling's total structure the top `r` modes capture. `cone ≈ 1` means a
//! dominant cone (a few modes carry everything). `cone` small means a flat spectrum — noise, no
//! learnable structure at this order, and no encoder will help. The same review found a whole
//! plateau category (castfold/windfm) where the team measured that *no* model, fold or arbitrarily
//! large transformer, had headroom — an oracle floor 2–4 orders of magnitude below every model's
//! error. Read the cone BEFORE optimising anything; it is cheap and it can tell you to stop.
//!
//! ```
//! use modelfold::spectral::Coupling;
//! let mut c = Coupling::new(256);
//! c.fold(0, 1, 1.0);              // byte 0 co-occurred with byte 1
//! c.fold(1, 2, 1.0);
//! let enc = c.encoder(4, 80);     // top-4 modes, 80 power iterations
//! let _feat = enc.embed(1);       // node 1's coordinate in each mode
//! ```

use apeiron::map::hashtrinity::CoordMap;

/// Pack an undirected edge `(a, b)` into one u64 coordinate, canonical (`a <= b`) so both
/// directions land on the same slot and the accumulate dedups.
#[inline]
fn edge_key(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    ((lo as u64) << 32) | hi as u64
}

#[inline]
fn edge_unpack(k: u64) -> (u32, u32) {
    ((k >> 32) as u32, (k & 0xFFFF_FFFF) as u32)
}

/// The **B/U accumulator**: a sparse symmetric coupling `C[a][b]` over `n` nodes, streamed from
/// `(a, b, weight)` pairs. Stored canonically (one entry per undirected edge) and applied
/// symmetrically, which reproduces `SpectralFold.lean`'s `couplingFromPairs` exactly — including
/// its double-bump on the diagonal, where a self-pair `(a, a, w)` bumps row `a` twice to `2w`.
pub struct Coupling {
    n: usize,
    edges: CoordMap<u64, f64>,
}

impl Coupling {
    /// An empty coupling over `n` nodes (e.g. 256 for a byte alphabet).
    #[must_use]
    pub fn new(n: usize) -> Self {
        Coupling {
            n,
            edges: CoordMap::coordinate(),
        }
    }

    /// Node count.
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.n
    }

    /// Number of distinct undirected edges accumulated.
    #[must_use]
    pub fn len(&self) -> usize {
        self.edges.len()
    }

    /// Whether no edge has been folded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.edges.len() == 0
    }

    /// Accumulate one co-occurrence — the cell's `+`. Out-of-range nodes are dropped, matching the
    /// Lean's `if a < n && b < n` guard.
    pub fn fold(&mut self, a: u32, b: u32, w: f64) {
        if (a as usize) < self.n && (b as usize) < self.n {
            self.edges
                .insert_with(edge_key(a, b), w, |new, old| new + old);
        }
    }

    /// Exactly remove one co-occurrence — the group inverse of [`fold`](Self::fold).
    pub fn unfold(&mut self, a: u32, b: u32, w: f64) {
        self.fold(a, b, -w);
    }

    /// Combine another coupling — order-free (matrix addition is commutative).
    ///
    /// # Panics
    /// If the two couplings span different node counts.
    pub fn merge(&mut self, other: &Coupling) {
        assert_eq!(self.n, other.n, "merge: node-count mismatch");
        for (k, &w) in other.edges.iter() {
            self.edges.insert_with(k, w, |new, old| new + old);
        }
    }

    /// Fold every pair within a window — the standard co-occurrence build (`spectral_jepa.py`'s   CITATION-EXEMPT: the `spectral_jepa` reference implementation, a tree outside `fold`
    /// `build_coupling`): every unordered pair of distinct positions contributes weight 1.
    pub fn fold_window(&mut self, window: &[u32]) {
        for i in 0..window.len() {
            for j in (i + 1)..window.len() {
                self.fold(window[i], window[j], 1.0);
            }
        }
    }

    /// Freeze to a flat edge list for iteration — the fold→reader split used throughout this crate.
    fn entries(&self) -> Vec<(u32, u32, f64)> {
        self.edges
            .iter()
            .filter(|(_, &w)| w != 0.0)
            .map(|(k, &w)| {
                let (a, b) = edge_unpack(k);
                (a, b, w)
            })
            .collect()
    }

    /// `‖C‖²_F = Σ_ij C[i][j]²` — the coupling's total spectral mass, read straight off the sparse
    /// entries in O(edges). Counts both stored directions, so an off-diagonal edge contributes
    /// `2w²` and a diagonal (double-bumped to `2w`) contributes `(2w)²`.
    #[must_use]
    pub fn frob2(&self) -> f64 {
        self.entries()
            .iter()
            .map(|&(a, b, w)| if a == b { 4.0 * w * w } else { 2.0 * w * w })
            .sum()
    }

    /// **The spinor collapse — top-`r` eigenmodes by power iteration with deflation.**
    ///
    /// For each mode: start from a deterministic mode-varied seed (no ambient randomness —
    /// reproducible), iterate `cover ∘ deflate` to the dominant fixed point of the residual
    /// operator, then read the eigenvalue off by the Rayleigh quotient. Each iteration is one
    /// sparse fold over the accumulator's own nonzeros: O(edges), never a dense `N²` scan.
    ///
    /// Returns `(λ_k, v_k)` per mode, in descending dominance order.
    #[must_use]
    pub fn top_modes(&self, r: usize, iters: usize) -> Vec<(f64, Vec<f64>)> {
        let ent = self.entries();
        let n = self.n;
        let mut modes: Vec<(f64, Vec<f64>)> = Vec::with_capacity(r);
        let mut scratch = vec![0.0f64; n];

        for m in 0..r {
            // `cos((i+1)(m+1))` — the Lean's `specInit`, deterministic and mode-varied.
            let mut v: Vec<f64> = (0..n).map(|i| (((i + 1) * (m + 1)) as f64).cos()).collect();
            cover(&mut v);
            for _ in 0..iters {
                deflate_apply(&ent, n, &modes, &v, &mut scratch);
                v.copy_from_slice(&scratch);
                cover(&mut v);
            }
            deflate_apply(&ent, n, &modes, &v, &mut scratch);
            let lam = v.iter().zip(&scratch).map(|(a, b)| a * b).sum::<f64>();
            modes.push((lam, v));
        }
        modes
    }

    /// **The cone fraction — the `r` meter, and the reason to run this before optimising.**
    ///
    /// `Σ_k λ_k² / ‖C‖²_F`: the share of the coupling's structure the top `r` modes capture.
    /// `≈ 1` means a dominant cone — a few modes carry everything, so a small `r` suffices and
    /// there IS learnable structure. Small means a flat spectrum: noise, nothing for an encoder to
    /// find at this coupling order. The residual `1 − cone` is what no rank-`r` encoder can reach.
    #[must_use]
    pub fn cone_fraction(&self, modes: &[(f64, Vec<f64>)]) -> f64 {
        let total = self.frob2();
        if total < 1e-12 {
            return 0.0;
        }
        modes.iter().map(|(l, _)| l * l).sum::<f64>() / total
    }

    // Two properties from the ontology world-modeling review (bedrock::ontology) name this pair
    // as a future input and deliberately stop there — named so they aren't rediscovered as
    // "missing" later, not built because neither has a caller yet:
    //   - saliency/attention triage: each mode's own `λ_k` (returned by `top_modes`, read before
    //     `cone_fraction` sums it away) is a legitimate structural-centrality signal for ranking
    //     objects a human should look at first — but real triage also wants recency/anomaly/
    //     attention-history, which nothing here computes, and no caller ranks anything today.
    //   - resolution/granularity elasticity: clustering an UNAUTHORED entity graph at several `r`
    //     values (via repeated `top_modes(r, _)` + `cone_fraction`) is a real fit for graphs with
    //     no authored hierarchy. `bedrock::ontology::geopolity` already covers the authored case
    //     (administrative regions, org structure); build this only once an unauthored-graph
    //     caller actually appears.

    /// Build a [`SpectralEncoder`] over the top `r` modes.
    #[must_use]
    pub fn encoder(&self, r: usize, iters: usize) -> SpectralEncoder {
        let modes = self.top_modes(r, iters);
        let cone = self.cone_fraction(&modes);
        SpectralEncoder {
            n: self.n,
            modes,
            cone,
        }
    }
}

/// Normalise in place — `cover`, `x = B/U` at the vector.
fn cover(v: &mut [f64]) {
    let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if nrm >= 1e-12 {
        for x in v.iter_mut() {
            *x /= nrm;
        }
    }
}

/// `C·v` with the already-found modes projected out (deflation), so the next power iteration lands
/// on the next eigenmode. The apply is symmetric from canonical storage: edge `(a,b,c)` sends
/// `c·v[b]` to `a` and `c·v[a]` to `b` — which for `a == b` accumulates `2c·v[a]`, exactly the
/// Lean's double-bumped diagonal.
fn deflate_apply(
    ent: &[(u32, u32, f64)],
    n: usize,
    modes: &[(f64, Vec<f64>)],
    v: &[f64],
    out: &mut [f64],
) {
    out[..n].fill(0.0);
    for &(a, b, c) in ent {
        out[a as usize] += c * v[b as usize];
        out[b as usize] += c * v[a as usize];
    }
    for (lam, vk) in modes {
        let p = lam * vk.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
        for i in 0..n {
            out[i] -= p * vk[i];
        }
    }
}

/// The learned feature map: a node's coordinate in each spectral mode.
pub struct SpectralEncoder {
    n: usize,
    modes: Vec<(f64, Vec<f64>)>,
    cone: f64,
}

impl SpectralEncoder {
    /// Embedding width (the number of modes kept).
    #[must_use]
    pub fn dim(&self) -> usize {
        self.modes.len()
    }

    /// The cone fraction measured when this encoder was built — see [`Coupling::cone_fraction`].
    /// Low means there was little structure to encode; treat a downstream plateau accordingly.
    #[must_use]
    pub fn cone(&self) -> f64 {
        self.cone
    }

    /// The eigenvalues, descending.
    #[must_use]
    pub fn eigenvalues(&self) -> Vec<f64> {
        self.modes.iter().map(|(l, _)| *l).collect()
    }

    /// **The encoder read** — node `i`'s coordinate in every mode.
    #[must_use]
    pub fn embed(&self, i: usize) -> Vec<f32> {
        if i >= self.n {
            return vec![0.0; self.modes.len()];
        }
        self.modes.iter().map(|(_, v)| v[i] as f32).collect()
    }

    /// Mean-pooled embedding of a window — the standard context feature.
    #[must_use]
    pub fn embed_window(&self, window: &[u32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.modes.len()];
        if window.is_empty() {
            return out;
        }
        for &t in window {
            let e = self.embed(t as usize);
            for (o, v) in out.iter_mut().zip(&e) {
                *o += v;
            }
        }
        let k = window.len() as f32;
        for o in out.iter_mut() {
            *o /= k;
        }
        out
    }

    /// The full embedding table `[n, dim]`, row-major — for callers that want it materialised.
    #[must_use]
    pub fn table(&self) -> Vec<f32> {
        let mut t = Vec::with_capacity(self.n * self.modes.len());
        for i in 0..self.n {
            t.extend_from_slice(&self.embed(i));
        }
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_is_order_free_and_unfold_is_exact() {
        let mut a = Coupling::new(16);
        a.fold_window(&[1, 2, 3]);
        let base: Vec<f64> = a.top_modes(3, 40).iter().map(|(l, _)| *l).collect();

        let mut b = Coupling::new(16);
        b.fold_window(&[4, 5, 6]);

        // merge order cannot matter
        let mut ab = Coupling::new(16);
        ab.fold_window(&[1, 2, 3]);
        ab.merge(&b);
        let mut ba = Coupling::new(16);
        ba.fold_window(&[4, 5, 6]);
        ba.merge(&a);
        let e_ab: Vec<f64> = ab.top_modes(3, 40).iter().map(|(l, _)| *l).collect();
        let e_ba: Vec<f64> = ba.top_modes(3, 40).iter().map(|(l, _)| *l).collect();
        for (x, y) in e_ab.iter().zip(&e_ba) {
            assert!((x - y).abs() < 1e-9, "merge not order-free: {x} vs {y}");
        }

        // unfold restores the pre-merge spectrum
        let mut back = Coupling::new(16);
        back.fold_window(&[1, 2, 3]);
        back.merge(&b);
        for i in 0..3usize {
            for j in (i + 1)..3usize {
                back.unfold([4u32, 5, 6][i], [4u32, 5, 6][j], 1.0);
            }
        }
        let e_back: Vec<f64> = back.top_modes(3, 40).iter().map(|(l, _)| *l).collect();
        for (x, y) in e_back.iter().zip(&base) {
            assert!((x - y).abs() < 1e-9, "unfold not exact: {x} vs {y}");
        }
    }

    #[test]
    fn recovers_planted_block_structure() {
        // Two disjoint communities {0,1,2} and {5,6,7}, plus isolated nodes 3,4. The encoder must
        // read this off the geometry — that is the whole claim over a random projection.
        //
        // For DISCONNECTED components the top eigenvalue is degenerate (here 20, 20) and its
        // eigenvectors LOCALISE to one component each rather than taking opposite signs across a
        // single vector (the Fiedler-vector intuition applies to a *connected* graph, not this).
        // So the correct assertions are: identical within a block, distinct across blocks, and
        // exactly zero on a node with no edges.
        let mut c = Coupling::new(8);
        for _ in 0..10 {
            c.fold_window(&[0, 1, 2]);
            c.fold_window(&[5, 6, 7]);
        }
        let enc = c.encoder(2, 200);
        let dist = |i: usize, j: usize| -> f64 {
            enc.embed(i)
                .iter()
                .zip(enc.embed(j))
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum::<f64>()
                .sqrt()
        };

        // Structurally equivalent nodes get the same coordinate.
        assert!(
            dist(0, 1) < 1e-6 && dist(1, 2) < 1e-6,
            "within block A must be identical"
        );
        assert!(
            dist(5, 6) < 1e-6 && dist(6, 7) < 1e-6,
            "within block B must be identical"
        );
        // Different communities get different coordinates.
        assert!(dist(0, 5) > 0.5, "blocks must separate, got {}", dist(0, 5));
        // A node with no co-occurrence carries no coordinate.
        for iso in [3usize, 4] {
            assert!(
                enc.embed(iso).iter().all(|&v| v == 0.0),
                "isolated node {iso} must embed to zero"
            );
        }
        // The degenerate pair is the two blocks' equal dominant eigenvalues.
        let e = enc.eigenvalues();
        assert!(
            (e[0] - e[1]).abs() < 1e-6,
            "two identical blocks give a degenerate top pair: {e:?}"
        );
    }

    #[test]
    fn cone_fraction_reports_rank_one_vs_flat() {
        // A single dominant clique -> rank-1-ish, cone near 1: there IS structure, few modes hold it.
        let mut dominant = Coupling::new(32);
        for _ in 0..50 {
            dominant.fold_window(&[0, 1, 2, 3]);
        }
        let cone_dom = dominant.cone_fraction(&dominant.top_modes(4, 120));

        // Many disjoint equal-weight edges -> flat spectrum, top-4 captures little.
        let mut flat = Coupling::new(32);
        for i in (0..30).step_by(2) {
            flat.fold(i, i + 1, 1.0);
        }
        let cone_flat = flat.cone_fraction(&flat.top_modes(4, 120));

        assert!(
            cone_dom > 0.9,
            "dominant cone should be near 1, got {cone_dom}"
        );
        assert!(
            cone_flat < cone_dom,
            "flat spectrum {cone_flat} must read below dominant {cone_dom}"
        );
    }

    #[test]
    fn embed_is_deterministic() {
        let mut c = Coupling::new(16);
        c.fold_window(&[1, 2, 3, 4]);
        let a = c.encoder(3, 60);
        let b = c.encoder(3, 60);
        for i in 0..16 {
            assert_eq!(
                a.embed(i),
                b.embed(i),
                "encoder must be reproducible at node {i}"
            );
        }
    }
}
