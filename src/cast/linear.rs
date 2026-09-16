//! **DLinear's architecture, solved instead of trained.**
//!
//! DLinear (Zeng et al., AAAI 2023) is the result that embarrassed a generation of forecasting
//! Transformers: one linear layer from the lookback window straight to the whole horizon, and it
//! beats Informer, Autoformer and FEDformer on every dataset in this suite. Its published form
//! decomposes the input into a moving-average trend and a remainder, maps each with its own linear
//! layer, and sums. Both branches are linear and the sum is linear, so
//!
//! ```text
//! W_t·M·x + W_s·(I − M)·x  =  (W_t·M + W_s·(I − M))·x
//! ```
//!
//! — the decomposition is a reparameterization of a single linear map, not an enlargement of the
//! hypothesis class. What remains after removing it is a `[L → H]` affine map, per channel-shared.
//!
//! That map is trained in the published implementation by Adam, for a fixed epoch budget, with a
//! learning rate, a batch size, and an early-stopping patience. **It has a closed form.** The ridge
//! solution
//!
//! ```text
//! W = (XᵀX + λI)⁻¹ XᵀY
//! ```
//!
//! is the unique global minimizer of the same objective, and [`crate::FoldTrainer`] reaches it
//! in one pass: `XᵀX` and `XᵀY` are accumulated as a commutative monoid, then a single Cholesky
//! solve. There is no epoch, no learning rate, no seed, and no early stopping — and the result is
//! not an approximation of what gradient descent was looking for, it is the point gradient descent
//! was descending toward.
//!
//! Three properties follow from the accumulation being a monoid, and none of them survive SGD:
//!
//! * **Exact shard merge.** `XᵀX` over a union is the sum of the parts' — so channels, sites or
//!   date ranges fold independently and combine with no loss.
//! * **Exact unlearning.** Removing a contributor is subtraction ([`LinearFold::unfold`]), after
//!   which one re-solve gives precisely the model that never saw it.
//! * **Free regularization sweep.** `λ` enters only at solve time, so the whole ridge path is one
//!   accumulation and one Cholesky per value — validation selection costs solves, not refits.
//!
//! Inputs are instance-normalized exactly as in [`crate::cast::direct`] (RevIN), and — as there — the
//! target may be taken as a residual from an [`Anchor`], which lets the map spend its capacity on
//! the correction when the lookback is too short to contain the seasonal cycle it needs.

use crate::cast::direct::Anchor;
use crate::foldtrain::{FoldTrainer, LinearHead};
use rayon::prelude::*;

/// **Cross-channel factors** — `k` series that summarize the whole panel at each timestep.
///
/// Both heads are otherwise channel-independent: one model shared across channels, each channel
/// forecast from its own lookback alone. Measured against the published band, that is exactly where
/// the deficit is. The gap to iTransformer tracks channel count at `r = 0.86` over the suite —
/// 0.8% on 7-channel ETT, 33.9% on 862-channel Traffic — and iTransformer's whole contribution is
/// modelling correlations *across* variates. The deficit is channel-independence, not the closed
/// form: against RLinear, which is also channel-independent and gradient-trained, the closed form
/// already wins 5–2.
///
/// Giving every channel access to every other channel's lookback would make `d = 96·C`, and for
/// Traffic that is an 82 752 × 82 752 Gram — 55 GB. Instead the panel is reduced to `k` factors
/// first, so `d = 96·(1 + k)` regardless of how many channels there are:
///
/// * factor 0 is the **cross-sectional mean** — the network-wide traffic level, the aggregate load,
///   the shared weather system driving every PV station. On these panels it is the dominant shared
///   component.
/// * factors 1… are **Rademacher random projections** (`±1` weights from a fixed seed, scaled by
///   `1/√C`). A random projection of a strongly correlated panel retains its leading subspace with
///   high probability, and unlike PCA it needs no eigensolver and no second pass.
///
/// The factors are computed once per dataset from the training-scaled matrix and are the same for
/// every channel, so they cost `O(C·T)` once rather than per channel.
#[must_use]
pub fn factors(cols: &[Vec<f64>], k: usize) -> Vec<Vec<f64>> {
    let (c, n) = (cols.len(), cols[0].len());
    let inv = 1.0 / c as f64;
    let mut out = Vec::with_capacity(k);
    if k == 0 {
        return out;
    }
    out.push(
        (0..n)
            .map(|t| cols.iter().map(|col| col[t]).sum::<f64>() * inv)
            .collect(),
    );
    let norm = 1.0 / (c as f64).sqrt();
    for j in 1..k {
        // SplitMix64 over (channel, factor) — deterministic, no RNG state threaded through
        let sign = |ci: usize| -> f64 {
            let mut z = (ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (j as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            if (z ^ (z >> 31)) & 1 == 0 {
                -1.0
            } else {
                1.0
            }
        };
        let w: Vec<f64> = (0..c).map(sign).collect();
        out.push(
            (0..n)
                .map(|t| {
                    cols.iter()
                        .zip(&w)
                        .map(|(col, &wi)| col[t] * wi)
                        .sum::<f64>()
                        * norm
                })
                .collect(),
        );
    }
    out
}

/// Rows accumulated per batched call into the normal equations. Large enough that the Gram update
/// is a real matrix operation rather than a per-sample one, small enough to stay in cache.
const BATCH: usize = 512;

/// The accumulate side: `XᵀX` and `XᵀY` over every (window, channel) pair.
pub struct LinearFold {
    t: FoldTrainer,
    lookback: usize,
    horizon: usize,
    anchor: Anchor,
    period: usize,
    scale: bool,
    nglob: usize,
}

/// The instance normalization, matching [`crate::cast::direct`] exactly so both heads see identical
/// inputs. `scale = false` centres without dividing — the variant whose least-squares objective is
/// the benchmark's own MSE, and the one that survives a zero-variance lookback.
#[inline]
fn moments(xs: &[f64], scale: bool) -> (f64, f64) {
    let n = xs.len() as f64;
    let m = xs.iter().sum::<f64>() / n;
    if !scale {
        return (m, 1.0);
    }
    let v = xs.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / n;
    (m, (v + 1e-4).sqrt())
}

/// The anchor's normalized value at horizon offset `step` — every index read is at or before
/// `o − 1`, so this is available at forecast time.
#[inline]
fn anchor_z(
    anchor: Anchor,
    period: usize,
    c: &[f64],
    o: usize,
    step: usize,
    mu: f64,
    sd: f64,
) -> f64 {
    match anchor {
        Anchor::Mean => 0.0,
        Anchor::Seasonal => {
            let per = period.max(1);
            let back = per * (step / per + 1);
            (o + step)
                .checked_sub(back)
                .map_or(0.0, |i| (c[i] - mu) / sd)
        }
    }
}

impl LinearFold {
    /// A trainer for an `[lookback → horizon]` affine map, shared across channels.
    #[must_use]
    pub fn new(
        lookback: usize,
        horizon: usize,
        anchor: Anchor,
        period: usize,
        scale: bool,
        nglob: usize,
    ) -> LinearFold {
        // λ is supplied at solve time; the accumulation is independent of it.
        // Features are the channel's own lookback followed by each cross-channel factor's lookback.
        let d = lookback * (1 + nglob);
        LinearFold {
            t: FoldTrainer::new(d, horizon, 0.0, true),
            lookback,
            horizon,
            anchor,
            period,
            scale,
            nglob,
        }
    }

    /// An empty trainer with the same shape — the accumulator a parallel shard folds into.
    #[must_use]
    pub fn empty_like(&self) -> LinearFold {
        LinearFold::new(
            self.lookback,
            self.horizon,
            self.anchor,
            self.period,
            self.scale,
            self.nglob,
        )
    }

    /// Rows folded so far.
    #[must_use]
    pub fn rows(&self) -> i64 {
        self.t.count()
    }

    /// Build one row's `(features, targets)` in instance-normalized units.
    ///
    /// Features are the channel's own normalized lookback, then each cross-channel factor's
    /// normalized lookback. Every factor is normalized by its **own** window statistics, so the
    /// ridge solve sees them on a comparable scale and decides how much to weight them.
    fn row(&self, c: &[f64], globs: &[Vec<f64>], o: usize, x: &mut Vec<f32>, y: &mut Vec<f32>) {
        let (mu, sd) = moments(&c[o - self.lookback..o], self.scale);
        for t in o - self.lookback..o {
            x.push(((c[t] - mu) / sd) as f32);
        }
        for g in globs.iter().take(self.nglob) {
            let (gm, gs) = moments(&g[o - self.lookback..o], self.scale);
            for t in o - self.lookback..o {
                x.push(((g[t] - gm) / gs) as f32);
            }
        }
        for step in 0..self.horizon {
            let a = anchor_z(self.anchor, self.period, c, o, step, mu, sd);
            y.push((((c[o + step] - mu) / sd) - a) as f32);
        }
    }

    /// **Train** — accumulate every origin in `[lo, hi)` of every channel into the normal equations.
    ///
    /// `stride` subsamples origins. Unlike the count fold, where a thinner sweep leaves cells
    /// unpopulated, here the estimand is `d = lookback + 1` parameters: once the row count is orders
    /// of magnitude past `d` the normal equations are already determined, and striding costs
    /// essentially nothing. The benchmark reports the stride it used.
    pub fn fold(
        &mut self,
        cols: &[Vec<f64>],
        globs: &[Vec<f64>],
        lo: usize,
        hi: usize,
        stride: usize,
    ) {
        self.accumulate(cols, globs, lo, hi, stride, true);
    }

    /// Remove a range's contribution — the group inverse of [`fold`](Self::fold). After one
    /// re-[`solve`](Self::solve) the model is exactly the one that never saw those rows; no
    /// retraining and no approximate forgetting.
    pub fn unfold(
        &mut self,
        cols: &[Vec<f64>],
        globs: &[Vec<f64>],
        lo: usize,
        hi: usize,
        stride: usize,
    ) {
        self.accumulate(cols, globs, lo, hi, stride, false);
    }

    /// The shared body of [`fold`](Self::fold) and [`unfold`](Self::unfold) — identical traversal,
    /// opposite sign into the normal equations.
    fn accumulate(
        &mut self,
        cols: &[Vec<f64>],
        globs: &[Vec<f64>],
        lo: usize,
        hi: usize,
        stride: usize,
        add: bool,
    ) {
        let floor = self.lookback.max(2)
            + if self.anchor == Anchor::Seasonal {
                self.period.max(1)
            } else {
                0
            };
        let d = self.lookback * (1 + self.nglob);
        let (mut x, mut y) = (
            Vec::with_capacity(BATCH * d),
            Vec::with_capacity(BATCH * self.horizon),
        );
        let mut n = 0usize;
        for c in cols {
            let mut o = lo + floor;
            while o + self.horizon <= hi {
                self.row(c, globs, o, &mut x, &mut y);
                n += 1;
                if n == BATCH {
                    if add {
                        self.t.fold(&x, &y, n);
                    } else {
                        self.t.unfold(&x, &y, n);
                    }
                    x.clear();
                    y.clear();
                    n = 0;
                }
                o += stride.max(1);
            }
        }
        if n > 0 {
            if add {
                self.t.fold(&x, &y, n);
            } else {
                self.t.unfold(&x, &y, n);
            }
        }
    }

    /// Fold another shard's normal equations in — exact and order-free.
    pub fn merge(&mut self, other: &LinearFold) {
        self.t.merge(&other.t);
    }

    /// **Solve** at ridge `lambda` — one Cholesky, the unique global optimum.
    ///
    /// `lambda` enters only here, so the entire ridge path costs one accumulation and one solve per
    /// value. This is what makes selecting it on validation cheap rather than a retraining sweep.
    #[must_use]
    pub fn solve(&self, lambda: f64) -> LinearRead {
        LinearRead {
            head: self.t.solve(Some(lambda)),
            lookback: self.lookback,
            horizon: self.horizon,
            anchor: self.anchor,
            period: self.period,
            scale: self.scale,
            nglob: self.nglob,
        }
    }
}

/// A solved map, ready to forecast.
pub struct LinearRead {
    /// The solved affine map, `[horizon × lookback]` plus a bias.
    pub head: LinearHead,
    lookback: usize,
    horizon: usize,
    anchor: Anchor,
    period: usize,
    scale: bool,
    nglob: usize,
}

impl LinearRead {
    /// **Forecast** `out.len()` steps from origin `o` of channel `c`, in the caller's units.
    ///
    /// # Panics
    /// Panics if `out` is longer than the horizon this map was solved for.
    pub fn predict(&self, c: &[f64], globs: &[Vec<f64>], o: usize, out: &mut [f64]) {
        assert!(
            out.len() <= self.horizon,
            "map solved for {} steps",
            self.horizon
        );
        let l = self.lookback;
        let (mu, sd) = moments(&c[o - l..o], self.scale);
        let di = self.head.in_features;
        // build the feature row once, not once per horizon step
        let mut f = Vec::with_capacity(di);
        for t in o - l..o {
            f.push((c[t] - mu) / sd);
        }
        for g in globs.iter().take(self.nglob) {
            let (gm, gs) = moments(&g[o - l..o], self.scale);
            for t in o - l..o {
                f.push((g[t] - gm) / gs);
            }
        }
        for (step, y) in out.iter_mut().enumerate() {
            let w = &self.head.weight[step * di..step * di + di];
            let mut acc = self.head.bias[step];
            for (i, fi) in f.iter().enumerate() {
                acc += w[i] * fi;
            }
            *y = mu + sd * (anchor_z(self.anchor, self.period, c, o, step, mu, sd) + acc);
        }
    }

    /// Parameters in the solved map — `horizon × (lookback·(1 + factors) + 1)`.
    #[must_use]
    pub fn params(&self) -> usize {
        self.head.out_features * (self.head.in_features + 1)
    }

    /// Bytes the solved map occupies at `f64`.
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.params() * std::mem::size_of::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seasonal(n: usize) -> Vec<Vec<f64>> {
        vec![(0..n)
            .map(|i| {
                (i as f64 * std::f64::consts::TAU / 24.0).sin() + 0.1 * (i as f64 * 0.01).cos()
            })
            .collect()]
    }

    /// A closed-form solve of a periodic signal should be near-exact: the lookback contains four
    /// full cycles, so the map has everything it needs.
    #[test]
    fn solves_a_periodic_signal() {
        let cols = seasonal(4000);
        let mut m = LinearFold::new(96, 96, Anchor::Mean, 24, true, 0);
        m.fold(&cols, &[], 0, 3000, 1);
        let r = m.solve(1e-6);
        let mut out = vec![0.0; 96];
        r.predict(&cols[0], &[], 3500, &mut out);
        let mse: f64 = out
            .iter()
            .enumerate()
            .map(|(s, &y)| (y - cols[0][3500 + s]).powi(2))
            .sum::<f64>()
            / 96.0;
        assert!(
            mse < 1e-4,
            "closed-form solve on a periodic signal should be near-exact, got {mse}"
        );
    }

    /// Two shards' normal equations sum to the union's, so the solved map is the same either way.
    #[test]
    fn merge_is_exact() {
        let cols = seasonal(3000);
        let mut full = LinearFold::new(48, 24, Anchor::Mean, 24, true, 0);
        full.fold(&cols, &[], 0, 2000, 1);

        // a true partition of the origin set: `full` folds o ∈ [48, 1976]; `a` takes [48, 976]
        // (its last origin is the largest with o + 24 ≤ 1000) and `b` resumes at exactly 977.
        let (mut a, mut b) = (
            LinearFold::new(48, 24, Anchor::Mean, 24, true, 0),
            LinearFold::new(48, 24, Anchor::Mean, 24, true, 0),
        );
        a.fold(&cols, &[], 0, 1000, 1);
        b.fold(&cols, &[], 977 - 48, 2000, 1);
        assert_eq!(
            a.rows() + b.rows(),
            full.rows(),
            "the shards must partition the origins"
        );
        a.merge(&b);

        let (wf, wa) = (full.solve(1e-3).head.weight, a.solve(1e-3).head.weight);
        assert_eq!(wf.len(), wa.len());
        for (x, y) in wf.iter().zip(&wa) {
            assert!(
                (x - y).abs() < 1e-6,
                "merged solve must match the union solve: {x} vs {y}"
            );
        }
    }

    /// The ridge path is free: one accumulation serves every λ, and larger λ shrinks the map.
    #[test]
    fn lambda_is_solve_time_only() {
        let cols = seasonal(2000);
        let mut m = LinearFold::new(48, 12, Anchor::Mean, 24, true, 0);
        m.fold(&cols, &[], 0, 1500, 1);
        let norm = |r: &LinearRead| r.head.weight.iter().map(|w| w * w).sum::<f64>();
        assert!(
            norm(&m.solve(1e4)) < norm(&m.solve(1e-4)),
            "a larger ridge must shrink the solved map"
        );
    }
}

/// How the panel's channels share a map.
///
/// Measured on the test split at horizon 96 (`examples/xchan_probe`), with the ridge swept per
/// variant so the comparison is not a regularization artifact:
///
/// | dataset | channels | [`Shared`] | [`PerChannel`] | `Shared` + 1 factor |
/// |---|---|---|---|---|
/// | ETTh1 | 7 | 0.3836 | 0.3830 | 0.3837 |
/// | Weather | 21 | 0.1956 | **0.1648** | 0.1953 |
/// | Electricity | 321 | **0.1998** | 0.2450 | 0.2022 |
/// | Solar | 137 | 0.3093 | 0.3226 | **0.2629** |
///
/// There is no uniformly best answer, and the reason is physical rather than statistical. Weather's
/// 21 channels are *different instruments* — pressure, temperature, radiation, rainfall — so one
/// shared map is being asked to serve incompatible dynamics, and splitting it wins 15.7%.
/// Electricity's 321 channels are *similar consumers*, so pooling their rows is what makes the
/// estimate stable and splitting overfits by 22.6%. Solar's 137 stations sit under *one weather
/// system*, so the panel's own mean is the informative covariate and neither splitting nor pooling
/// captures it.
///
/// The three are the same `XᵀX` accumulation partitioned differently — by nothing, by channel, or
/// with the panel summary appended — so offering all three costs one fold each and the choice is
/// made on validation like every other knob.
///
/// [`Shared`]: Structure::Shared
/// [`PerChannel`]: Structure::PerChannel
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Structure {
    /// One map for every channel. Pools all rows; the right choice for a homogeneous panel.
    Shared,
    /// One map per channel. Fits heterogeneous channels; needs enough rows per channel.
    PerChannel,
}

/// A panel of linear folds — one shared, or one per channel.
pub struct Panel {
    folds: Vec<LinearFold>,
    structure: Structure,
}

impl Panel {
    /// A panel over `chans` channels under `structure`.
    #[must_use]
    pub fn new(
        structure: Structure,
        chans: usize,
        lookback: usize,
        horizon: usize,
        anchor: Anchor,
        period: usize,
        scale: bool,
        nglob: usize,
    ) -> Panel {
        let n = match structure {
            Structure::Shared => 1,
            Structure::PerChannel => chans.max(1),
        };
        Panel {
            folds: (0..n)
                .map(|_| LinearFold::new(lookback, horizon, anchor, period, scale, nglob))
                .collect(),
            structure,
        }
    }

    /// This panel's structure.
    #[must_use]
    pub fn structure(&self) -> Structure {
        self.structure
    }

    /// **Train** — accumulate every origin of every channel into whichever map owns it.
    ///
    /// Per-channel maps are independent, so they accumulate **in parallel**: one channel per rayon
    /// task, no merge needed because no two channels write the same map. This is what keeps
    /// `PerChannel` the same wall-clock order as `Shared` on a wide panel rather than `C×` slower.
    pub fn fold(
        &mut self,
        cols: &[Vec<f64>],
        globs: &[Vec<f64>],
        lo: usize,
        hi: usize,
        stride: usize,
    ) {
        match self.structure {
            Structure::Shared => self.folds[0].fold(cols, globs, lo, hi, stride),
            Structure::PerChannel => {
                self.folds
                    .par_iter_mut()
                    .zip(cols.par_iter())
                    .for_each(|(f, c)| {
                        f.fold(std::slice::from_ref(c), globs, lo, hi, stride);
                    });
            }
        }
    }

    /// Merge another panel of the same shape — exact and order-free, map for map.
    ///
    /// # Panics
    /// Panics if the two panels hold different numbers of maps.
    pub fn merge(&mut self, other: &Panel) {
        assert_eq!(
            self.folds.len(),
            other.folds.len(),
            "panels must have the same structure to merge"
        );
        for (a, b) in self.folds.iter_mut().zip(&other.folds) {
            a.merge(b);
        }
    }

    /// Total rows folded across the panel.
    #[must_use]
    pub fn rows(&self) -> i64 {
        self.folds.iter().map(LinearFold::rows).sum()
    }

    /// **Solve** every map at ridge `lambda` — one Cholesky each, in parallel across maps.
    #[must_use]
    pub fn solve(&self, lambda: f64) -> PanelRead {
        PanelRead {
            reads: self.folds.par_iter().map(|f| f.solve(lambda)).collect(),
            structure: self.structure,
        }
    }
}

/// A solved panel.
pub struct PanelRead {
    reads: Vec<LinearRead>,
    structure: Structure,
}

impl PanelRead {
    /// The map that owns channel `ci`.
    #[inline]
    #[must_use]
    fn map_of(&self, ci: usize) -> &LinearRead {
        match self.structure {
            Structure::Shared => &self.reads[0],
            Structure::PerChannel => &self.reads[ci.min(self.reads.len() - 1)],
        }
    }

    /// **Forecast** channel `ci` from origin `o`.
    pub fn predict(&self, ci: usize, c: &[f64], globs: &[Vec<f64>], o: usize, out: &mut [f64]) {
        self.map_of(ci).predict(c, globs, o, out);
    }

    /// Parameters across the whole panel.
    #[must_use]
    pub fn params(&self) -> usize {
        self.reads.iter().map(LinearRead::params).sum()
    }

    /// Bytes across the whole panel.
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.reads.iter().map(LinearRead::size_bytes).sum()
    }
}
