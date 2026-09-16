//! `convfold` — a convolutional encoder trained by folding: O(1) per patch, flat RAM, streaming,
//! arbitrary slice count.
//!
//! ## Why this exists
//!
//! The routed-moment lift ([`crate::medical::knee::fold_slice`]) is saturated. Measured
//! 2026-08-16 on the full RSNA corpus: a transferred basis from MRNet, a basis from RSNA's own
//! spectrum, and five random bases all land inside one null band (+0.0017 ± 0.0026); and raising
//! the pixel resolution 32 → 224 makes the score *worse* (0.6993 → 0.6942) while costing 47× the
//! lift time. Two independent probes, one boundary: four moments over a 3×3 grid describe **how
//! much bright stuff is where**, which is what effusion and osteoarthritis are (Medial OA 0.807)
//! and is not what a torn cruciate is (ACL 0.683, below band).
//!
//! A tear is a **discontinuity in a thin dark band at roughly constant regional brightness**. No
//! statistic of the intensity *histogram* of a region can see it, at any resolution, because the
//! histogram is invariant to every rearrangement of the pixels inside the region — including the
//! one that breaks the ligament. That invariance is the wall, and it is structural, not empirical.
//!
//! ## What this is
//!
//! The smallest thing that is not invariant to rearrangement: a learned-basis **patch** encoder.
//!
//! ```text
//!   slice (hw × hw u8)
//!     → PATCH × PATCH tiles                      structure lives inside a tile
//!     → per-tile standardisation                 removes brightness; keeps SHAPE
//!     → tanh(W·z + b), W fixed random, shared    the nonlinear feature map
//!     → monoid pool into (plane × region)        Σ, Σ², count — commutative, order-free
//!     → mean / rms / occupancy per unit          the study's row
//!     → closed-form ridge readout                FoldTrainer, one Cholesky
//! ```
//!
//! **Per-tile standardisation is the whole point.** `z = (tile − mean) / sd` throws away the
//! tile's brightness and keeps only its shape, so the encoder is forced to be an edge/texture
//! detector and is *complementary* to the moment lift rather than a slower copy of it. The two
//! concatenate: moments say where the bright stuff is, `convfold` says what shape it has.
//!
//! **`W` is random and never trained.** That is the ELM/random-features principle already in
//! [`crate::arch::foldnet::RandomLayer`], and it is what keeps this inside `SEED-2`: there is no
//! gradient anywhere. The fold trains the *readout*, in one pass, exactly.
//!
//! ## The four properties, and why each holds
//!
//! * **O(1) per patch** — a patch costs `dim × PATCH²` multiply-adds and one monoid `add`. No
//!   term depends on how many patches came before, on the slice count, or on the corpus size.
//! * **Flat RAM** — the per-study accumulator is `routes × (2·dim + 1)` floats and is allocated
//!   once. A study with 500 slices and a study with 12 use the *same* bytes. Pixels are read
//!   through the mmap and never materialised.
//! * **Streaming** — [`Pool`] is a commutative monoid, so slices may arrive in any order, split
//!   across any number of threads or machines, and merge with [`Pool::merge`]. Downstream,
//!   [`crate::foldtrain::FoldTrainer::merge`] is the same law one level up, so the *whole model*
//!   is one associative reduction over the corpus.
//! * **Arbitrary context length** — "context" here is the slice stack. Nothing in the encoder is
//!   indexed by position-in-stack or bounded by a window; a 12-slice study and a 5,000-slice study
//!   produce the same-width row. [`Pool::add_slice`] is the only entry point and it takes one
//!   slice at a time.
//!
//! These are asserted, not asserted-in-prose: see `pool_is_a_commutative_monoid`,
//! `ram_is_flat_in_slice_count` and `arbitrary_slice_count_yields_one_width` in the tests.

use crate::arch::foldnet::RandomLayer;

/// Tile edge length. 8×8 at 224² gives a 28×28 tile grid — fine enough that a cruciate band spans
/// a few tiles rather than vanishing inside one, coarse enough that the encode stays ~10¹² MACs.
pub const PATCH: usize = 8;

/// Pixels per tile.
pub const PATCH_PX: usize = PATCH * PATCH;

/// Below this per-tile standard deviation (in raw 8-bit counts) a tile is flat — air outside the
/// knee, or a saturated interior — and carries no shape. Skipped rather than standardised, because
/// dividing by ~0 turns sensor noise into a full-amplitude fake edge and floods the pool with it.
pub const FLAT_SD: f32 = 3.0;

/// Features emitted per (route, unit): the pooled mean and the pooled rms.
pub const FEATS_PER_UNIT: usize = 2;

/// A cheap bounded odd nonlinearity, within **0.0235** of `tanh` (max error at `x ≈ ±1.57`).
///
/// The encode evaluates this ~2×10¹⁰ times, where libm `tanh` is the single largest cost in the
/// whole model. `x(27 + x²) / (27 + 9x²)` is the standard Padé form; at `|x| = 3` it equals `±1`
/// exactly, so clamping there is continuous rather than a visible kink.
///
/// The 0.024 gap is not an error budget being spent — a random-feature map needs a nonlinearity
/// that is *fixed, bounded and odd*, not one that is specifically `tanh`. This is a slightly
/// different function and therefore a slightly different (equally valid) random basis. It is
/// pinned by test so it cannot drift silently between runs, which is the property that actually
/// matters: the same seed must give the same basis forever.
#[inline(always)]
#[must_use]
pub fn fast_tanh(x: f32) -> f32 {
    let x = x.clamp(-3.0, 3.0);
    let x2 = x * x;
    x * (27.0 + x2) / (27.0 + 9.0 * x2)
}

/// The route space: `plane × region`, with region a `grid × grid` split plus one whole-slice cell.
///
/// Contrast (`Fluid_Sensitive × Fat_Suppression`) is deliberately **not** an axis here, unlike
/// [`crate::medical::knee::Routes`]. This encoder is fed standardised tiles, from which brightness
/// — and therefore most of what distinguishes T1 from STIR — has already been divided out, so a
/// contrast split would quadruple the width to separate rows that the standardisation has already
/// made comparable. The moment lift keeps the contrast axis; this one keeps the shape axis. That
/// division of labour is why they concatenate instead of overlapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvRoutes {
    /// Spatial grid per slice (`grid × grid` cells, plus one whole-slice cell).
    pub grid: usize,
    /// Buckets along the slice stack. `1` collapses the axis.
    ///
    /// WHY IT IS AN AXIS AT ALL. On sagittal acquisitions position-in-stack **is** the
    /// medial↔lateral axis, which is precisely the distinction between Medial and Lateral
    /// Meniscus and between Medial and Lateral OA — four of the twelve targets. Pooling the whole
    /// stack into one address makes those four pairs literally unaddressable, so the ridge is
    /// asked to separate them from features that cannot distinguish them. It multiplies the width
    /// by `zbuckets`, so it is opt-in: raise capacity where there is a reason, not by default
    /// (`REG-3`).
    pub zbuckets: usize,
}

impl Default for ConvRoutes {
    /// `3×3` grid + whole, stack collapsed ⇒ 30 routes.
    fn default() -> Self {
        ConvRoutes {
            grid: 3,
            zbuckets: 1,
        }
    }
}

impl ConvRoutes {
    /// `3×3` grid + whole, 3 stack buckets ⇒ 90 routes. The profile that can address medial vs
    /// lateral.
    #[must_use]
    pub fn with_z(zbuckets: usize) -> Self {
        assert!(zbuckets >= 1, "zbuckets must be at least 1");
        ConvRoutes { grid: 3, zbuckets }
    }

    /// Regions per (plane, z) cell: the grid plus the whole-slice cell.
    #[must_use]
    pub fn regions(&self) -> usize {
        self.grid * self.grid + 1
    }

    /// Total addressable routes.
    #[must_use]
    pub fn len(&self) -> usize {
        3 * self.zbuckets * self.regions()
    }

    /// Whether the route space is empty (never, for a valid profile; present for clippy).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The address of one route.
    ///
    /// # Panics
    /// If any index is outside its axis. An out-of-range route is a wiring bug, and a silent clamp
    /// would pool two anatomies into one address.
    #[must_use]
    pub fn id(&self, plane: usize, z: usize, region: usize) -> usize {
        assert!(plane < 3, "plane {plane} out of range");
        assert!(z < self.zbuckets, "z-bucket {z} out of range");
        assert!(region < self.regions(), "region {region} out of range");
        (plane * self.zbuckets + z) * self.regions() + region
    }
}

/// The per-study accumulator: `Σa`, `Σa²` and a count per route.
///
/// Every field is additive, so `merge` is commutative and associative up to float rounding. That
/// is the whole streaming story — this type is the monoid, and everything above it (thread shards,
/// slice order, machine boundaries) is just where the `merge` happens to be called.
#[derive(Clone, Debug, PartialEq)]
pub struct Pool {
    routes: ConvRoutes,
    dim: usize,
    /// Tiles folded into each route, `[routes]`.
    n: Vec<f32>,
    /// `Σ activation`, `[routes × dim]`.
    sum: Vec<f32>,
    /// `Σ activation²`, `[routes × dim]`.
    sumsq: Vec<f32>,
}

impl Pool {
    /// The identity: zero tiles everywhere. Merging this with anything is a no-op, which is what
    /// makes an empty shard free rather than a special case.
    #[must_use]
    pub fn identity(routes: ConvRoutes, dim: usize) -> Self {
        let r = routes.len();
        Pool {
            routes,
            dim,
            n: vec![0.0; r],
            sum: vec![0.0; r * dim],
            sumsq: vec![0.0; r * dim],
        }
    }

    /// Feature width of the row this pool flattens to.
    #[must_use]
    pub fn width(&self) -> usize {
        self.routes.len() * (self.dim * FEATS_PER_UNIT + 1)
    }

    /// Fold another pool in. The monoid merge.
    ///
    /// # Panics
    /// If the two pools have different shapes — merging mismatched route spaces would sum
    /// unrelated addresses and produce a plausible, wrong row.
    pub fn merge(&mut self, other: &Pool) {
        assert_eq!(
            self.routes, other.routes,
            "route spaces must match to merge"
        );
        assert_eq!(self.dim, other.dim, "feature widths must match to merge");
        for (a, b) in self.n.iter_mut().zip(&other.n) {
            *a += b;
        }
        for (a, b) in self.sum.iter_mut().zip(&other.sum) {
            *a += b;
        }
        for (a, b) in self.sumsq.iter_mut().zip(&other.sumsq) {
            *a += b;
        }
    }

    /// Flatten to the design-matrix row: per route, `ln1p(tiles)` then `mean` and `rms` per unit.
    ///
    /// The counts are compressed with `ln1p` and the activations are emitted as *averages*, so a
    /// route's features do not depend on how many tiles happened to land in it. That is what makes
    /// a 12-slice study and a 500-slice study comparable rows — the arbitrary-context property,
    /// expressed in the readout rather than assumed.
    #[must_use]
    pub fn features(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.width());
        for r in 0..self.routes.len() {
            let n = self.n[r];
            out.push(f64::from(n).ln_1p());
            if n == 0.0 {
                // An absent route reads as the identity, never as NaN.
                out.extend(std::iter::repeat(0.0).take(self.dim * FEATS_PER_UNIT));
                continue;
            }
            let inv = 1.0 / f64::from(n);
            let base = r * self.dim;
            for d in 0..self.dim {
                out.push(f64::from(self.sum[base + d]) * inv);
            }
            for d in 0..self.dim {
                out.push((f64::from(self.sumsq[base + d]) * inv).sqrt());
            }
        }
        out
    }
}

/// The encoder: a fixed random patch basis plus the route space it pools into.
pub struct ConvFold {
    layer: RandomLayer,
    routes: ConvRoutes,
    dim: usize,
}

impl ConvFold {
    /// A new encoder with `dim` random tile features, deterministic from `seed`.
    #[must_use]
    pub fn new(dim: usize, routes: ConvRoutes, seed: u64) -> Self {
        ConvFold {
            layer: RandomLayer::new(PATCH_PX, dim, seed),
            routes,
            dim,
        }
    }

    /// Number of random tile features.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The route space.
    #[must_use]
    pub fn routes(&self) -> ConvRoutes {
        self.routes
    }

    /// Design-matrix width of one study.
    #[must_use]
    pub fn width(&self) -> usize {
        self.routes.len() * (self.dim * FEATS_PER_UNIT + 1)
    }

    /// A fresh accumulator for one study.
    #[must_use]
    pub fn pool(&self) -> Pool {
        Pool::identity(self.routes, self.dim)
    }

    /// Fold one slice into `pool`. `px` is `hw × hw` row-major u8, `plane` is 0/1/2, `z` is the
    /// slice's bucket along the stack (clamped to the profile, so a cache built with more buckets
    /// than this encoder uses still folds).
    ///
    /// This is the O(1)-per-patch inner loop: no allocation, no branch on the accumulator, and no
    /// dependence on anything but this tile. Tiles that run off the edge when `hw` is not a
    /// multiple of [`PATCH`] are dropped rather than zero-padded — a padded tile is a fabricated
    /// edge, and this encoder's entire job is to detect edges.
    ///
    /// # Panics
    /// If `px.len() != hw * hw`, or `plane >= 3`.
    pub fn add_slice(&self, pool: &mut Pool, px: &[u8], hw: usize, plane: usize, z: usize) {
        assert_eq!(px.len(), hw * hw, "slice is not hw × hw");
        let g = self.routes.grid;
        let z = z.min(self.routes.zbuckets - 1);
        let whole = self.routes.id(plane, z, g * g);
        let (w, b) = (self.layer.weights(), self.layer.biases());
        let tiles = hw / PATCH;
        let mut tile = [0.0f32; PATCH_PX];
        for ty in 0..tiles {
            for tx in 0..tiles {
                // Gather the tile and its first two moments in one pass.
                let (mut s, mut ss) = (0.0f32, 0.0f32);
                for r in 0..PATCH {
                    let row = (ty * PATCH + r) * hw + tx * PATCH;
                    for c in 0..PATCH {
                        let v = f32::from(px[row + c]);
                        tile[r * PATCH + c] = v;
                        s += v;
                        ss += v * v;
                    }
                }
                let inv = 1.0 / PATCH_PX as f32;
                let mean = s * inv;
                let var = (ss * inv - mean * mean).max(0.0);
                let sd = var.sqrt();
                if sd < FLAT_SD {
                    continue; // flat tile: air or saturation, no shape to read
                }
                let isd = 1.0 / sd;
                for v in &mut tile {
                    *v = (*v - mean) * isd;
                }

                // Which spatial cell this tile's centre falls in.
                let cy = ty * PATCH + PATCH / 2;
                let cx = tx * PATCH + PATCH / 2;
                let region = ((cy * g) / hw) * g + (cx * g) / hw;
                let cell = self.routes.id(plane, z, region);

                let (cb, wb) = (cell * self.dim, whole * self.dim);
                for d in 0..self.dim {
                    let wr = &w[d * PATCH_PX..d * PATCH_PX + PATCH_PX];
                    let mut acc = b[d];
                    for k in 0..PATCH_PX {
                        acc += wr[k] * tile[k];
                    }
                    let a = fast_tanh(acc);
                    let a2 = a * a;
                    pool.sum[cb + d] += a;
                    pool.sumsq[cb + d] += a2;
                    pool.sum[wb + d] += a;
                    pool.sumsq[wb + d] += a2;
                }
                pool.n[cell] += 1.0;
                pool.n[whole] += 1.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_slice(hw: usize, seed: u8) -> Vec<u8> {
        // A real edge, not a gradient: half dark, half bright, with texture on both sides so the
        // per-tile sd clears FLAT_SD and tiles are actually kept.
        (0..hw * hw)
            .map(|i| {
                let (y, x) = (i / hw, i % hw);
                let base = if x < hw / 2 { 40u8 } else { 200u8 };
                base.wrapping_add(((y * 13 + x * 7 + seed as usize) % 37) as u8)
            })
            .collect()
    }

    #[test]
    fn pool_is_a_commutative_monoid() {
        let cf = ConvFold::new(8, ConvRoutes::default(), 7);
        let (a, b) = (toy_slice(32, 1), toy_slice(32, 2));

        let mut ab = cf.pool();
        cf.add_slice(&mut ab, &a, 32, 0, 0);
        cf.add_slice(&mut ab, &b, 32, 1, 0);

        let mut ba = cf.pool();
        cf.add_slice(&mut ba, &b, 32, 1, 0);
        cf.add_slice(&mut ba, &a, 32, 0, 0);
        assert_eq!(ab, ba, "slice order must not change the pool");

        // Sharded: fold each slice alone, then merge. This is the streaming law — if it does not
        // hold, the encoder cannot be split across threads or machines.
        let mut sa = cf.pool();
        cf.add_slice(&mut sa, &a, 32, 0, 0);
        let mut sb = cf.pool();
        cf.add_slice(&mut sb, &b, 32, 1, 0);
        sa.merge(&sb);
        assert_eq!(sa, ab, "shard-then-merge must equal fold-in-place");

        // Identity.
        let mut id = ab.clone();
        id.merge(&cf.pool());
        assert_eq!(id, ab, "merging the identity must be a no-op");
    }

    #[test]
    fn ram_is_flat_in_slice_count() {
        let cf = ConvFold::new(16, ConvRoutes::default(), 11);
        let s = toy_slice(32, 3);
        let mut few = cf.pool();
        let mut many = cf.pool();
        for _ in 0..2 {
            cf.add_slice(&mut few, &s, 32, 0, 0);
        }
        for _ in 0..500 {
            cf.add_slice(&mut many, &s, 32, 0, 0);
        }
        // The claim is bytes, so measure bytes: the accumulator is allocated once and never grows.
        let bytes = |p: &Pool| p.n.len() * 4 + p.sum.len() * 4 + p.sumsq.len() * 4;
        assert_eq!(
            bytes(&few),
            bytes(&many),
            "250x the slices must cost the same RAM"
        );
        assert_eq!(few.features().len(), many.features().len());
    }

    #[test]
    fn arbitrary_slice_count_yields_one_width() {
        let cf = ConvFold::new(8, ConvRoutes::default(), 5);
        let s = toy_slice(32, 4);
        for count in [0usize, 1, 7, 133] {
            let mut p = cf.pool();
            for k in 0..count {
                cf.add_slice(&mut p, &s, 32, k % 3, 0);
            }
            let f = p.features();
            assert_eq!(
                f.len(),
                cf.width(),
                "{count} slices must still give one row width"
            );
            assert!(
                f.iter().all(|v| v.is_finite()),
                "{count} slices produced a non-finite feature"
            );
        }
    }

    #[test]
    fn standardisation_makes_the_encoder_blind_to_brightness_and_gain() {
        // The design claim: the same shape at a different exposure must encode the SAME. This is
        // what makes convfold complementary to the moment lift rather than a slow copy of it.
        //
        // The transform must be LOSSLESS in u8 or the test measures quantisation, not invariance:
        // an earlier version used `60 + v/2`, whose integer division throws away a bit of every
        // pixel and halves the tile sd, so the 0.126 drift it reported was rounding noise
        // amplified by 1/sd — not a failure of the encoder. Here the base is confined to [20, 60]
        // and the transform is `2v + 40`: exactly representable, no clipping, gain AND offset.
        let cf = ConvFold::new(12, ConvRoutes::default(), 13);
        let hw = 32;
        let base: Vec<u8> = (0..hw * hw)
            .map(|i| {
                let (y, x) = (i / hw, i % hw);
                let edge = if x < hw / 2 { 0u8 } else { 24u8 };
                20 + edge + ((y * 13 + x * 7) % 16) as u8
            })
            .collect();
        let scaled: Vec<u8> = base.iter().map(|&v| 2 * v + 40).collect();

        let mut pa = cf.pool();
        cf.add_slice(&mut pa, &base, hw, 0, 0);
        let mut pb = cf.pool();
        cf.add_slice(&mut pb, &scaled, hw, 0, 0);
        assert!(
            pa.n.iter().any(|&n| n > 0.0),
            "the fixture must actually keep some tiles"
        );

        let (fa, fb) = pa
            .features()
            .into_iter()
            .zip(pb.features())
            .fold((0.0f64, 0.0f64), |(worst, mag), (x, y)| {
                (worst.max((x - y).abs()), mag.max(x.abs()))
            });
        assert!(
            fb > 0.1,
            "features must not be ~zero — the invariance would pass vacuously"
        );
        assert!(
            fa < 1e-4,
            "an exact affine intensity change moved a feature by {fa} (mag {fb})"
        );
    }

    #[test]
    fn flat_tiles_are_skipped_not_amplified() {
        let cf = ConvFold::new(8, ConvRoutes::default(), 3);
        let air = vec![7u8; 32 * 32]; // constant: sd 0
        let mut p = cf.pool();
        cf.add_slice(&mut p, &air, 32, 0, 0);
        assert!(
            p.n.iter().all(|&n| n == 0.0),
            "a constant slice must contribute no tiles"
        );
        assert!(
            p.features().iter().all(|v| *v == 0.0),
            "and must read as the identity"
        );
    }

    #[test]
    fn fast_tanh_tracks_libm_and_saturates() {
        let mut worst = 0.0f32;
        let mut x = -6.0f32;
        while x <= 6.0 {
            worst = worst.max((fast_tanh(x) - x.tanh()).abs());
            x += 0.01;
        }
        // Pinned at the measured maximum (0.0235 at x ≈ ±1.57), not at a hopeful round number:
        // this test exists to catch the basis silently changing, so the bound must be tight.
        assert!(worst < 0.024, "fast_tanh drifts from tanh by {worst}");
        assert!(
            worst > 0.02,
            "fast_tanh got MORE accurate — the basis changed; re-pin the bound"
        );
        assert_eq!(fast_tanh(50.0), 1.0);
        assert_eq!(fast_tanh(-50.0), -1.0);
    }
}
