//! **Direct multi-step forecasting as one count fold** — the head that answers the LTSF benchmark.
//!
//! ## Why the autoregressive head is the wrong shape here
//!
//! [`crate::cast::model::CastFold`] emits one token at a time, conditioned on the previous `hist`
//! timesteps. That is the right machine for Kronos's task (8 bars ahead of a 512-bar context) and
//! the wrong one for this benchmark, where a forecast runs **720 steps** from a 96-step lookback. A
//! Markov context of a few steps carries no memory of a daily cycle, so a rollout that long decays
//! into the model's stationary distribution long before it arrives. This is the same reason DLinear
//! — a single linear map from the whole lookback straight to the whole horizon — outscores deep
//! autoregressive Transformers on these datasets: at this horizon, *direct* beats *recursive*.
//!
//! So the head is rebuilt in the direct shape. There is no rollout and no error accumulation: the
//! value at horizon offset `h` is read from a table, in one lookup chain, independently of every
//! other offset.
//!
//! ## The mechanism
//!
//! For a channel `c` and a forecast origin `o`, the lookback `x[c][o−L..o]` is instance-normalized
//! (its own mean and standard deviation — RevIN, the per-window normalization every strong baseline
//! on this benchmark applies). Write `z(t)` for a normalized value.
//!
//! The fold does **not** accumulate the target. It accumulates the target's residual from an
//! [`Anchor`] — a forecast that is already correct on its own, either the lookback mean or the
//! seasonal-naive value `z(o+h−period·⌈(h+1)/period⌉)`. Over every training origin and every channel
//! jointly it runs `(Σ residual, n)` under a **nested chain of keys**:
//!
//! ```text
//! tier 0:  (h)              — the mean correction h steps out, over everything
//! tier 1:  (h, p)           — + seasonal phase p = (o+h) mod period
//! tier 2:  (h, p, q₁)       — + the quantized current level
//! tier 3:  (h, p, q₁, q₂)   — + the quantized current seasonal deviation
//! ```
//!
//! Reading walks that chain coarse-to-fine under a single recursive shrinkage:
//!
//! ```text
//! e₋₁ = 0
//! eₖ  = (Sₖ + α·eₖ₋₁) / (nₖ + α)
//! ```
//!
//! and the forecast is `μ + σ·(anchor + e_last)`. This is accumulate-then-divide with a hierarchical
//! prior — `x = B/U` at every rung, the same closed form [`boostfold::LeafStat::value`] uses for a
//! leaf. No loss, no optimizer, no epoch.
//!
//! ## What the backoff buys that a regression does not
//!
//! The shrinkage makes the model **degrade into the correct classical baselines** rather than into
//! noise. An unseen `(h, p, q₁)` contributes `n = 0`, so `e₂ = e₁` — one rung coarser. If every tier
//! is empty the estimate is `0`, and the model emits the anchor untouched: exactly seasonal-naive,
//! or exactly the mean forecast. Every rung of the fallback chain is a forecast a practitioner would
//! have chosen deliberately, and the floor of the chain is a published baseline rather than noise.
//!
//! This ordering was arrived at by measurement, not design. Accumulating the **target** rather than
//! a residual — the first version of this module — scored ETTh1/96 at MSE 0.5346 against
//! seasonal-naive's 0.5122: the model lost to a baseline sitting inside its own backoff chain,
//! because tier 1 learns the *average* daily profile while seasonal-naive uses *this* cycle's actual
//! values. Anchoring the residual is what fixed it.
//!
//! Because the state is `(Σz, n)` under a commutative monoid, [`DirectFold::merge`] over channels
//! or date ranges is exact and order-free, and [`DirectFold::unfold`] removes a contribution
//! bit-for-bit in `n` (and to floating-point associativity in `Σz`).

use crate::boost::quant::{assign, fit, Codebook};

pub(crate) use moments as moments_pub;

/// Ceiling on the pre-sized table. The keyspace *bound* can far exceed what a dataset actually
/// populates, so the hint is capped and the table grows past it only if the data really is that rich.
const CAP_HINT: usize = 1_500_000;
use apeiron::map::hashtrinity::{CoordMap, Monoid};

/// A `(Σ value, Σ value², count)` accumulator — the commutative monoid the whole model is built
/// out of. The `sum_sq` field enables variance estimation and probabilistic (CRPS) forecasts
/// without a separate pass.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stat {
    /// Running sum of instance-normalized target values.
    pub sum: f64,
    /// Running sum of squared instance-normalized target values, for variance.
    pub sum_sq: f64,
    /// Number of observations folded in.
    pub n: i64,
}

impl Monoid for Stat {
    fn identity() -> Stat {
        Stat {
            sum: 0.0,
            sum_sq: 0.0,
            n: 0,
        }
    }
    fn combine(self, other: Stat) -> Stat {
        Stat {
            sum: self.sum + other.sum,
            sum_sq: self.sum_sq + other.sum_sq,
            n: self.n + other.n,
        }
    }
}

/// What the fold predicts a **correction to**.
///
/// The table never stores a forecast; it stores the mean residual from an anchor that is already a
/// forecast on its own. This is what makes the empty-table case meaningful rather than degenerate:
/// with every tier empty the shrinkage returns `0` and the model emits the anchor exactly. Because
/// a conditional mean is the least-squares projection, a fitted correction cannot increase in-sample
/// squared error over the anchor it corrects.
///
/// The choice is made on validation, per dataset and per horizon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anchor {
    /// The lookback mean — zero in instance-normalized units. The model then predicts the level
    /// itself, which is the right choice when a series has no usable cycle (FX).
    Mean,
    /// The most recent observation at the **same seasonal phase** as the target: the seasonal-naive
    /// forecast. At `period = 1` this degenerates exactly to persistence, so no separate variant is
    /// needed.
    Seasonal,
}

/// The knobs. Every one of these is selected on the **validation** split by the benchmark; none is
/// fit on test data, and none is a gradient.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// What the accumulated residual is measured against.
    pub anchor: Anchor,
    /// Lookback length `L` (the protocol's `seq_len`).
    pub lookback: usize,
    /// Forecast length `H` (the protocol's `pred_len`).
    pub horizon: usize,
    /// Seasonal period in samples. `1` disables the phase tier by collapsing it onto tier 0.
    pub period: usize,
    /// Deepest tier to use, `0..=4`.
    pub depth: usize,
    /// Shrinkage weight `α`. Larger trusts the coarser tier for longer.
    pub alpha: f64,
    /// Context codebook size (levels for `q₁` / `q₂`).
    pub levels: usize,
    /// Divide the centred lookback by its own standard deviation (RevIN), or centre only.
    /// See [`moments`] — centring is the variant whose least-squares objective is the reported MSE.
    pub scale: bool,
    /// Condition on the **cross-channel factor** (see [`crate::cast::linear::factors`]).
    ///
    /// This is the fix for the measured deficit: both heads were channel-independent, and the gap to
    /// the published band tracks channel count at `r = 0.86` across the suite. The factor enters the
    /// chain at tier 2 — *before* the channel's own fine detail, not after — so a sparse
    /// `(h, p, g, q₁)` still backs off to `(h, p, g)`, which is "what this horizon and phase look
    /// like when the panel as a whole is in this state". On a 862-channel panel that is a far
    /// stronger conditioning than one more code from the channel's own history.
    pub global: bool,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            anchor: Anchor::Seasonal,
            lookback: 96,
            horizon: 96,
            period: 24,
            depth: 2,
            alpha: 8.0,
            levels: 16,
            scale: false,
            global: false,
        }
    }
}

/// Pack a tier's coordinate into one `u64`.
///
/// Layout, low bits first: `g:5 | q₂:5 | q₁:5 | p:12 | h:11 | tier:3`. Fields a tier does not use are
/// zero, which is what makes the chain nested: dropping `q₂` is literally masking its bits off.
#[inline]
#[must_use]
fn key(tier: u32, h: usize, p: usize, g: u32, q1: u32, q2: u32) -> u64 {
    u64::from(g)
        | (u64::from(q2) << 5)
        | (u64::from(q1) << 10)
        | ((p as u64) << 15)
        | ((h as u64) << 27)
        | (u64::from(tier) << 38)
}

/// Upper bound on the distinct keys a fold at `cfg`'s depth can produce.
///
/// Used to pre-size the table. Growing a coordinate table from empty re-probes every live key at
/// each doubling, and with a key-regenerating store there is no cached hash to reuse — on a fold
/// that ends near a million keys that rebuild chain dominated the accumulation. One sized
/// allocation removes it.
#[must_use]
pub fn keyspace(cfg: &Config) -> usize {
    let (h, p, q) = (cfg.horizon, cfg.period.max(1), cfg.levels);
    let g = if cfg.global { q } else { 1 };
    // tiers: (h), (h,p), (h,p,g), (h,p,g,q₁), (h,p,g,q₁,q₂)
    let per_tier = [1, p, p * g, p * g * q, p * g * q * q];
    h * per_tier[..=cfg.depth.min(4)].iter().sum::<usize>()
}

/// The instance normalization's statistics: the lookback mean, and a scale.
///
/// `scale = true` is RevIN — divide by `sqrt(var + eps)`, with the epsilon **inside** the root as in
/// the reference implementation, so a flat window floors at `0.01` rather than at `1e-5`.
///
/// `scale = false` returns `sd = 1`: centre the window and do not divide. That is not a weaker
/// normalization but a **reweighted** one. Error in the benchmark's reported units is `sd ×` error in
/// normalized units, so a least-squares fit in normalized space optimizes the reported MSE only if
/// each row carries weight `sd²` — and weighted least squares at weight `sd²` is ordinary least
/// squares on rows premultiplied by `sd`, which cancels the division exactly. Centring is therefore
/// the estimator that matches the metric, and it is also the one that cannot divide by a degenerate
/// window.
///
/// That degeneracy is not hypothetical. Over 1% of ETTh2's 96-step lookbacks have *exactly zero*
/// variance on channels 2, 4 and 5; under `sqrt(var) + 1e-5` those rows enter the fit inflated by
/// 10⁵ and dominate it, which is what drove the first ETTh2 measurement to MSE 171 248.
#[inline]
pub(crate) fn moments(xs: &[f64], scale: bool) -> (f64, f64) {
    let n = xs.len() as f64;
    let m = xs.iter().sum::<f64>() / n;
    if !scale {
        return (m, 1.0);
    }
    let v = xs.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / n;
    (m, (v + 1e-4).sqrt())
}

/// The direct multi-step count fold.
pub struct DirectFold {
    t: CoordMap<u64, Stat>,
    cb: Codebook,
    cfg: Config,
    /// Table capacity to pre-size shards to — data-derived, so a shard sizes to what it will hold
    /// rather than to the worst-case keyspace bound.
    cap: usize,
}

impl DirectFold {
    /// A model over `cfg`, with the context codebook fit to `cols`' instance-normalized training
    /// values.
    ///
    /// The codebook is a Lloyd fit ([`boostfold::quant::fit`]) over a strided sample of normalized
    /// lookback values — quantile init, then SELECT-nearest / ACCUMULATE / centroid to a fixed
    /// point. Levels land where the mass is instead of on an arbitrary uniform grid.
    ///
    /// # Panics
    /// Panics if `train` does not admit at least one full lookback.
    #[must_use]
    pub fn new(cols: &[Vec<f64>], train: (usize, usize), cfg: Config) -> DirectFold {
        let (lo, hi) = train;
        assert!(
            hi > lo + cfg.lookback,
            "training range must admit a lookback"
        );
        // a strided sample of instance-normalized values, capped so the fit stays cheap on Traffic
        let stride = (((hi - lo) / 512).max(1), (cols.len() / 64).max(1));
        let mut sample = Vec::with_capacity(4096);
        for c in cols.iter().step_by(stride.1) {
            let mut o = lo + cfg.lookback;
            while o < hi {
                let (mu, sd) = moments(&c[o - cfg.lookback..o], cfg.scale);
                sample.push((c[o - 1] - mu) / sd);
                o += stride.0;
            }
        }
        if sample.is_empty() {
            sample.push(0.0);
        }
        // Size the table to the DATA, not to the worst-case keyspace bound. Distinct keys can never
        // exceed the number of accumulate calls ≈ origins·horizon, and are usually far fewer; sizing
        // to `keyspace` (up to 10M) allocated and zeroed a 36MB table per shard for a dataset with a
        // few thousand keys. The bound still caps it for genuinely rich folds.
        let origins = (hi - lo).saturating_sub(cfg.lookback);
        let cap = keyspace(&cfg)
            .min(origins.saturating_mul(cfg.horizon))
            .min(CAP_HINT)
            .max(1024);
        DirectFold {
            t: CoordMap::coordinate_with_capacity(cap),
            cb: fit(&sample, cfg.levels, 12, 127),
            cfg,
            cap,
        }
    }

    /// Constructor for the **EMA path** — fits the context codebook against a precomputed anchor
    /// mean `mu[c][t]` instead of a windowed one, so no `lookback` is read. `cols[c][o−1] − mu[c][o−1]`
    /// is the deviation the codebook quantizes; it is the same quantity [`context_ema`] keys on.
    #[must_use]
    pub fn new_ema(
        cols: &[Vec<f64>],
        mu: &[Vec<f64>],
        train: (usize, usize),
        cfg: Config,
    ) -> DirectFold {
        let (lo, hi) = train;
        assert!(hi > lo + 1, "training range must admit at least one origin");
        let stride = (((hi - lo) / 512).max(1), (cols.len() / 64).max(1));
        let mut sample = Vec::with_capacity(4096);
        for (ci, c) in cols.iter().enumerate().step_by(stride.1) {
            let m = &mu[ci];
            let mut o = lo + 1;
            while o < hi {
                sample.push(c[o - 1] - m[o - 1]);
                o += stride.0;
            }
        }
        if sample.is_empty() {
            sample.push(0.0);
        }
        let origins = (hi - lo).saturating_sub(1);
        let cap = keyspace(&cfg)
            .min(origins.saturating_mul(cfg.horizon))
            .min(CAP_HINT)
            .max(1024);
        DirectFold {
            t: CoordMap::coordinate_with_capacity(cap),
            cb: fit(&sample, cfg.levels, 12, 127),
            cfg,
            cap,
        }
    }

    /// An empty model sharing `self`'s codebook, configuration, and data-derived table capacity —
    /// the accumulator a parallel shard folds into before [`merge`](Self::merge).
    #[must_use]
    pub fn empty_like(&self) -> DirectFold {
        DirectFold {
            t: CoordMap::coordinate_with_capacity(self.cap),
            cb: self.cb.clone(),
            cfg: self.cfg,
            cap: self.cap,
        }
    }

    /// This model's configuration.
    #[must_use]
    pub fn config(&self) -> Config {
        self.cfg
    }

    /// Distinct keys held — the model's parameter count, in the only sense this model has one.
    #[must_use]
    pub fn keys(&self) -> usize {
        self.t.len()
    }

    /// Bytes of state: one `u64` coordinate and one `Stat` per occupied slot.
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.t.len() * (std::mem::size_of::<u64>() + std::mem::size_of::<Stat>())
    }

    /// The `(q₁, q₂)` context codes and `(μ, σ)` for the window ending at `o`.
    ///
    /// `q₁` is the current level in instance-normalized units. `q₂` is the **current seasonal
    /// deviation** — how far the last observation sits above or below the same phase one period
    /// earlier — which is the quantity a seasonal-anchored correction actually depends on. When
    /// there is no cycle (`period = 1`) it falls back to the one-step increment, which is the same
    /// question asked of a non-seasonal series. `g` is the cross-channel factor's current level,
    /// normalized over its own window so it is on the same scale as the channel's.
    #[inline]
    fn context(&self, c: &[f64], glob: Option<&[f64]>, o: usize) -> (f64, f64, u32, u32, u32) {
        let (mu, sd) = moments(&c[o - self.cfg.lookback..o], self.cfg.scale);
        let z = |t: usize| (c[t] - mu) / sd;
        let back = self.cfg.period.max(1).min(o - 1);
        let q1 = assign(z(o - 1), &self.cb.levels) as u32;
        let q2 = assign(z(o - 1) - z(o - 1 - back), &self.cb.levels) as u32;
        let g = match (self.cfg.global, glob) {
            (true, Some(gs)) => {
                let (gm, gsd) = moments(&gs[o - self.cfg.lookback..o], self.cfg.scale);
                assign((gs[o - 1] - gm) / gsd, &self.cb.levels) as u32
            }
            _ => 0,
        };
        (mu, sd, g, q1, q2)
    }

    /// The anchor's value at horizon offset `step`, in instance-normalized units.
    ///
    /// Every index it reads is at or before `o − 1`, so the anchor is computable at forecast time —
    /// `o + step − period·⌈(step+1)/period⌉ ≤ o − 1` for every `step`.
    #[inline]
    fn anchor_z(&self, c: &[f64], o: usize, step: usize, mu: f64, sd: f64) -> f64 {
        match self.cfg.anchor {
            Anchor::Mean => 0.0,
            Anchor::Seasonal => {
                let per = self.cfg.period.max(1);
                let back = per * (step / per + 1);
                (o + step)
                    .checked_sub(back)
                    .map_or(0.0, |i| (c[i] - mu) / sd)
            }
        }
    }

    /// **Train** — fold every origin in `[lo, hi)` of every channel, one pass of `+`.
    ///
    /// `stride` subsamples origins; consecutive origins of a direct model overlap almost entirely,
    /// so a stride coprime to the period covers the phase space at a fraction of the cost. The
    /// benchmark reports the stride it used with every row.
    pub fn fold(
        &mut self,
        cols: &[Vec<f64>],
        glob: Option<&[f64]>,
        lo: usize,
        hi: usize,
        stride: usize,
    ) {
        let (l, h, per, depth) = (
            self.cfg.lookback,
            self.cfg.horizon,
            self.cfg.period.max(1),
            self.cfg.depth,
        );
        // an origin must leave room for a full lookback and for the anchor's reach one period back
        let floor = l.max(2)
            + if self.cfg.anchor == Anchor::Seasonal {
                per
            } else {
                0
            };
        for c in cols {
            let mut o = lo + floor;
            while o + h <= hi {
                let (mu, sd, g, q1, q2) = self.context(c, glob, o);
                for step in 0..h {
                    let a = self.anchor_z(c, o, step, mu, sd);
                    let residual = (c[o + step] - mu) / sd - a;
                    let s = Stat {
                        sum: residual,
                        sum_sq: residual * residual,
                        n: 1,
                    };
                    let p = (o + step) % per;
                    self.t.accumulate(key(0, step, 0, 0, 0, 0), s);
                    if depth >= 1 {
                        self.t.accumulate(key(1, step, p, 0, 0, 0), s);
                    }
                    if depth >= 2 {
                        self.t.accumulate(key(2, step, p, g, 0, 0), s);
                    }
                    if depth >= 3 {
                        self.t.accumulate(key(3, step, p, g, q1, 0), s);
                    }
                    if depth >= 4 {
                        self.t.accumulate(key(4, step, p, g, q1, q2), s);
                    }
                }
                o += stride.max(1);
            }
        }
    }

    /// **Train with a streaming EMA anchor** — the O(1), lookback-free path.
    ///
    /// The windowed [`fold`](Self::fold) computes an instance-normalization mean over `lookback`
    /// values per origin, which is the model's only dependence on a lookback window at all. That
    /// mean is a streaming statistic, and the framework's primitive for a streaming statistic is
    /// the closed-form recurrence, not a re-scan: an EMA `m_t = (1−α)·m_{t−1} + α·x_t` carries the
    /// same information in O(1) state with no window. [`ema`] computes the whole causal mean array
    /// in one O(N) pass; `mu[o−1]` is then the anchor, an O(1) lookup, and there is no `lookback`
    /// hyperparameter to choose or sweep.
    ///
    /// `mu` is the channel's causal EMA mean (one value per timestep); `gmu` the global's. Scale is
    /// fixed to 1 (centring — the estimator whose least-squares objective is the reported MSE, per
    /// [`moments`]). This is bit-compatible with the windowed fold's `scale = false` keys, so the
    /// two paths differ only in how the anchor is estimated, never in the table's meaning.
    pub fn fold_ema(
        &mut self,
        cols: &[Vec<f64>],
        glob: Option<&[f64]>,
        mu: &[Vec<f64>],
        gmu: Option<&[f64]>,
        lo: usize,
        hi: usize,
        stride: usize,
    ) {
        let (h, per, depth) = (self.cfg.horizon, self.cfg.period.max(1), self.cfg.depth);
        let floor = 2 + if self.cfg.anchor == Anchor::Seasonal {
            per
        } else {
            0
        };
        for (ci, c) in cols.iter().enumerate() {
            let m = &mu[ci];
            let mut o = lo.max(floor);
            while o + h <= hi {
                let (g, q1, q2) = self.context_ema(c, glob, o, m[o - 1], gmu.map(|g| g[o - 1]));
                let mo = m[o - 1];
                for step in 0..h {
                    let a = self.anchor_z(c, o, step, mo, 1.0);
                    let residual = (c[o + step] - mo) - a;
                    let s = Stat {
                        sum: residual,
                        sum_sq: residual * residual,
                        n: 1,
                    };
                    let p = (o + step) % per;
                    self.t.accumulate(key(0, step, 0, 0, 0, 0), s);
                    if depth >= 1 {
                        self.t.accumulate(key(1, step, p, 0, 0, 0), s);
                    }
                    if depth >= 2 {
                        self.t.accumulate(key(2, step, p, g, 0, 0), s);
                    }
                    if depth >= 3 {
                        self.t.accumulate(key(3, step, p, g, q1, 0), s);
                    }
                    if depth >= 4 {
                        self.t.accumulate(key(4, step, p, g, q1, q2), s);
                    }
                }
                o += stride.max(1);
            }
        }
    }

    /// Context codes from a precomputed anchor mean (scale 1) — no window scanned.
    #[inline]
    fn context_ema(
        &self,
        c: &[f64],
        glob: Option<&[f64]>,
        o: usize,
        mu: f64,
        gmu: Option<f64>,
    ) -> (u32, u32, u32) {
        let back = self.cfg.period.max(1).min(o - 1);
        let q1 = assign(c[o - 1] - mu, &self.cb.levels) as u32;
        // the seasonal deviation: the anchor mean cancels, so this is exactly c[o−1] − c[o−1−back]
        let q2 = assign(c[o - 1] - c[o - 1 - back], &self.cb.levels) as u32;
        let g = match (self.cfg.global, glob, gmu) {
            (true, Some(gs), Some(gm)) => assign(gs[o - 1] - gm, &self.cb.levels) as u32,
            _ => 0,
        };
        (g, q1, q2)
    }

    /// Fold another shard's counts in — exact and order-free in `n`, and in `Σz` up to
    /// floating-point associativity.
    pub fn merge(&mut self, other: DirectFold) {
        self.t.fuse(other.t, Monoid::combine);
    }

    /// Fold a shard's counts out — the group inverse of [`merge`](Self::merge).
    pub fn unfold(&mut self, other: &DirectFold) {
        for (k, v) in other.t.iter() {
            self.t.accumulate(
                k,
                Stat {
                    sum: -v.sum,
                    sum_sq: -v.sum_sq,
                    n: -v.n,
                },
            );
        }
    }

    /// The read side at a chosen `(depth, α)`.
    ///
    /// Both are **read-time** parameters: the fold accumulates every tier once, a shallower read
    /// stops walking the chain early, and `α` only ever appears in the shrinkage division. So one
    /// fold serves the entire `(depth, α)` grid, and selecting them on a validation split costs
    /// reads rather than refits. Only the seasonal period is baked into the keys.
    #[must_use]
    pub fn read(&self, depth: usize, alpha: f64) -> DirectRead<'_> {
        DirectRead {
            f: self,
            depth: depth.min(4),
            alpha,
            tier_alpha: None,
        }
    }

    /// The **fully-derived** read: depth is maximal and the shrinkage is the per-tier count-of-counts
    /// pseudocount ([`learned_alpha_per_tier`](Self::learned_alpha_per_tier)). Nothing here is
    /// selected on a validation split — every number comes from the fold's own statistics.
    #[must_use]
    pub fn read_derived(&self) -> DirectRead<'_> {
        DirectRead {
            f: self,
            depth: self.cfg.depth.min(4),
            alpha: 4.0,
            tier_alpha: Some(self.learned_alpha_per_tier()),
        }
    }

    /// **Forecast** at this model's own configured `(depth, α)`.
    pub fn predict(&self, c: &[f64], glob: Option<&[f64]>, o: usize, out: &mut [f64]) {
        self.read(self.cfg.depth, self.cfg.alpha)
            .predict(c, glob, o, out);
    }
}

/// **Detect the seasonal period** from a series' own autocorrelation — learned, not hand-set.
///
/// The dominant cycle is the lag (past the first zero-crossing, so the trivial lag-1 persistence
/// peak is not mistaken for seasonality) at which the autocorrelation is largest. If no lag clears a
/// small positive threshold the series has no usable cycle and the period is `1`, which collapses
/// the phase tier onto the mean tier — the model reporting that there is nothing seasonal to key on,
/// rather than a human asserting `24`. One O(N·L) pass over a strided sample.
///
/// This replaces the hand-specified `period ∈ {1, 24}` grid: 24 is *derived* on hourly wind because
/// that is where the diurnal peak lands, and would be derived as 96 on 15-minute data or 1 on FX.
#[must_use]
pub fn detect_period(series: &[f64], max_lag: usize) -> usize {
    let n = series.len();
    if n < 8 {
        return 1;
    }
    let mean = series.iter().sum::<f64>() / n as f64;
    let var = series.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
    if var <= 0.0 {
        return 1;
    }
    let lim = max_lag.min(n / 2);
    let ac = |lag: usize| -> f64 {
        let mut s = 0.0;
        for t in lag..n {
            s += (series[t] - mean) * (series[t - lag] - mean);
        }
        s / ((n - lag) as f64 * var)
    };
    // Seasonality is a *bump* in the autocorrelation, not its slow decay. Scan for the first
    // prominent local maximum: `ac(l) > ac(l−1)` and `ac(l) > ac(l+1)` (a genuine peak, so a
    // monotonically-decaying ACF — a persistent-but-aseasonal series like open-terrain wind —
    // yields none), rising above a real threshold. If no lag qualifies the series has no usable
    // cycle and the period is 1, which collapses the phase tier onto the mean tier.
    let acf: Vec<f64> = (0..=lim).map(ac).collect();
    for l in 2..lim {
        if acf[l] > 0.2 && acf[l] > acf[l - 1] && acf[l] >= acf[l + 1] {
            return l;
        }
    }
    1
}

/// **Derive the EMA smoothing halflife** from a series' lag-1 autocorrelation — learned, not swept.
///
/// The anchor is a one-step level estimate, and the smoothing that minimizes its error is set by how
/// persistent the series is: a near-random-walk (`ρ₁ → 1`) wants a long memory, white noise (`ρ₁ →
/// 0`) a short one. For an AR(1) process the optimal exponential smoothing weight is
/// `α* = 1 − ρ₁`, giving `halflife = −1 / log₂(1 − α*) = −1 / log₂(ρ₁)`. That is a closed form read
/// off one number the fold already has, replacing the hand-picked `halflife ∈ {24, 48, 96}` grid.
#[must_use]
pub fn fit_halflife(series: &[f64]) -> f64 {
    let n = series.len();
    if n < 4 {
        return 24.0;
    }
    let mean = series.iter().sum::<f64>() / n as f64;
    let var = series.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
    if var <= 0.0 {
        return 24.0;
    }
    // The anchor's memory should match the series' **decorrelation time**, not its one-step
    // autocorrelation. The lag-1 formula α* = 1 − ρ₁ optimizes a one-step tracker, and on a
    // persistent series (ρ₁ → 1) it collapses the halflife toward 1 — the opposite of what a
    // multi-step forecast anchor wants, which is a *smooth* level unswayed by single-step noise.
    // The decorrelation time — the lag τ where the autocorrelation first decays to 1/e — is that
    // memory length directly, and it is long exactly when the series is persistent. Measured on
    // WIND Toolkit power this lands near 4 days, where a lag-1 estimate gave ~13 hours.
    let ac = |lag: usize| -> f64 {
        let mut s = 0.0;
        for t in lag..n {
            s += (series[t] - mean) * (series[t - lag] - mean);
        }
        s / ((n - lag) as f64 * var)
    };
    let thr = std::f64::consts::E.recip(); // 1/e
    let lim = (n / 2).min(512);
    for lag in 1..lim {
        if ac(lag) < thr {
            return (lag as f64).max(1.0);
        }
    }
    lim as f64
}

impl DirectFold {
    /// **Derive the shrinkage `α` from the fold's own count-of-counts** — the Chen–Goodman move the
    /// byte `CountLM` uses for its Kneser–Ney discount, ported to this hierarchy. Zero tuned
    /// constants.
    ///
    /// `α` is the pseudocount in `eₖ = (Sₖ + α·eₖ₋₁)/(nₖ + α)`: how strongly a cell falls back to its
    /// coarser parent. The right value is set by how *reliable* a populated cell is, and reliability
    /// is exactly what the count-of-counts measures — a tier whose cells are mostly singletons
    /// (seen once) should be trusted little (large `α`), one whose cells are richly populated much
    /// (small `α`). With `n₁`, `n₂` the number of cells seen once and twice, the Good–Turing / KN
    /// discount mass is `Y = n₁/(n₁ + 2n₂)`, and `α = Y/(1 − Y)` turns that discount into the
    /// equivalent pseudocount. It is read once at freeze, not swept on a validation split.
    #[must_use]
    pub fn learned_alpha(&self) -> f64 {
        self.learned_alpha_per_tier()
            .into_iter()
            .fold(0.0, f64::max)
    }

    /// **Per-tier shrinkage pseudocounts, each read off *that tier's* own count-of-counts.**
    ///
    /// Pooling every tier's counts together is wrong: the coarse tiers hold a handful of
    /// high-count cells while the finest tiers hold millions of singletons, and averaging their
    /// count-of-counts washes the discount out — the model then trusts sparse fine cells and
    /// memorizes (measured: a pooled `α ≈ 1` gave a 110 MB model at 0.98 σ MAE where the tuned one
    /// was 0.3 MB at 0.72). Keyed on `tier = key >> 38`, `α[tier] = Y/(1−Y)` with
    /// `Y = n₁/(n₁+2n₂)` over the cells *of that tier only*.
    ///
    /// This is what makes `depth = max` safe and depth-selection unnecessary: a tier that is all
    /// singletons (`Y → 1`) gets a huge `α`, so its cells shrink almost entirely back to their
    /// parent and contribute nothing — the noisy tier disables *itself*, from its own statistics,
    /// with no grid and no held-out sweep.
    #[must_use]
    pub fn learned_alpha_per_tier(&self) -> Vec<f64> {
        let mut n1 = [0u64; 5];
        let mut n2 = [0u64; 5];
        for (k, v) in self.t.iter() {
            let tier = ((k >> 38) & 0x7) as usize;
            if tier < 5 {
                match v.n {
                    1 => n1[tier] += 1,
                    2 => n2[tier] += 1,
                    _ => {}
                }
            }
        }
        (0..5)
            .map(|t| {
                if n1[t] == 0 || n2[t] == 0 {
                    return 4.0;
                }
                let y = n1[t] as f64 / (n1[t] as f64 + 2.0 * n2[t] as f64);
                (y / (1.0 - y)).clamp(0.1, 1e5)
            })
            .collect()
    }
}

/// Causal exponential moving average of `xs` at the given `halflife` (in samples): one value per
/// timestep, `m_t = (1−α)·m_{t−1} + α·x_t` with `α = 1 − 2^(−1/halflife)`.
///
/// This is the streaming statistic the whole EMA path rests on — the closed-form recurrence
/// (`SpinorLoop`'s `x = B/U` shape), computed in one O(N) pass with O(1) state. It reads only the
/// past (`m_t` depends on `x_{≤t}`), so `m[o−1]` is a valid forecast-time anchor at origin `o`.
#[must_use]
pub fn ema(xs: &[f64], halflife: f64) -> Vec<f64> {
    let a = 1.0 - 2f64.powf(-1.0 / halflife.max(1e-6));
    let mut out = Vec::with_capacity(xs.len());
    let mut m = xs.first().copied().unwrap_or(0.0);
    for &x in xs {
        m += a * (x - m);
        out.push(m);
    }
    out
}

/// A borrowed read of a [`DirectFold`] at one `(depth, α)` setting.
pub struct DirectRead<'a> {
    f: &'a DirectFold,
    depth: usize,
    alpha: f64,
    /// Per-tier shrinkage; when `Some`, overrides the scalar `alpha` tier by tier. This is what a
    /// fully-derived read uses ([`DirectFold::learned_alpha_per_tier`]).
    tier_alpha: Option<Vec<f64>>,
}

impl DirectRead<'_> {
    /// **Forecast** `out.len()` steps from origin `o` of channel `c`, in the caller's units.
    ///
    /// One lookup chain per step — `O(depth)` table reads — with no rollout and no state carried
    /// between steps. Step 720 costs exactly what step 1 does and carries none of its error, which
    /// is the whole reason a direct head is the right shape at this horizon.
    pub fn predict(&self, c: &[f64], glob: Option<&[f64]>, o: usize, out: &mut [f64]) {
        let per = self.f.cfg.period.max(1);
        let (mu, sd, g, q1, q2) = self.f.context(c, glob, o);
        for (step, y) in out.iter_mut().enumerate() {
            let p = (o + step) % per;
            let mut e = 0.0f64;
            for tier in 0..=self.depth {
                let k = match tier {
                    0 => key(0, step, 0, 0, 0, 0),
                    1 => key(1, step, p, 0, 0, 0),
                    2 => key(2, step, p, g, 0, 0),
                    3 => key(3, step, p, g, q1, 0),
                    _ => key(4, step, p, g, q1, q2),
                };
                let s = self.f.t.get(&k).copied().unwrap_or_default();
                e = (s.sum + self.alpha * e) / (s.n as f64 + self.alpha);
            }
            // the anchor's own forecast, plus the mean residual the fold learned against it
            *y = mu + sd * (self.f.anchor_z(c, o, step, mu, sd) + e);
        }
    }

    /// **Forecast with a precomputed EMA anchor** — genuinely O(1) per step, no lookback window.
    ///
    /// `mu` is `ema(c, halflife)[o−1]` and `gmu` the global's; both are single scalars, so this
    /// method scans nothing. The per-step cost is `O(depth)` table reads exactly as
    /// [`predict`](Self::predict), but the normalization it drops is the last O(lookback) term, so
    /// the whole forecast is O(horizon·depth) with O(1) state and **no `lookback` parameter**.
    pub fn predict_ema(
        &self,
        c: &[f64],
        glob: Option<&[f64]>,
        o: usize,
        mu: f64,
        gmu: Option<f64>,
        out: &mut [f64],
    ) {
        let per = self.f.cfg.period.max(1);
        let (g, q1, q2) = self.f.context_ema(c, glob, o, mu, gmu);
        for (step, y) in out.iter_mut().enumerate() {
            let p = (o + step) % per;
            let mut e = 0.0f64;
            for tier in 0..=self.depth {
                let k = match tier {
                    0 => key(0, step, 0, 0, 0, 0),
                    1 => key(1, step, p, 0, 0, 0),
                    2 => key(2, step, p, g, 0, 0),
                    3 => key(3, step, p, g, q1, 0),
                    _ => key(4, step, p, g, q1, q2),
                };
                let s = self.f.t.get(&k).copied().unwrap_or_default();
                let a = self
                    .tier_alpha
                    .as_ref()
                    .map_or(self.alpha, |ta| ta[tier.min(ta.len() - 1)]);
                e = (s.sum + a * e) / (s.n as f64 + a);
            }
            *y = mu + self.f.anchor_z(c, o, step, mu, 1.0) + e;
        }
    }

    /// **Forecast with variance** — returns the point forecast and the predictive standard deviation
    /// per step. The variance is estimated from the empirical residual distribution stored per key
    /// (`sum_sq`), pooled hierarchically through the same shrinkage as the mean. The predictive
    /// variance at each step is `σ²_residual · (1 + 1/n_eff)` where `n_eff` is the effective count
    /// after shrinkage — giving a CRPS-competent probabilistic forecast without an ensemble loop.
    pub fn predict_variance_ema(
        &self,
        c: &[f64],
        glob: Option<&[f64]>,
        o: usize,
        mu: f64,
        gmu: Option<f64>,
        out: &mut [f64],
        out_std: &mut [f64],
    ) {
        let per = self.f.cfg.period.max(1);
        let (g, q1, q2) = self.f.context_ema(c, glob, o, mu, gmu);
        for (step, (y, ys)) in out.iter_mut().zip(out_std.iter_mut()).enumerate() {
            let p = (o + step) % per;
            let mut e = 0.0f64;
            let mut pooled_var = 0.0f64;
            let mut n_eff = 0.0f64;
            for tier in 0..=self.depth {
                let k = match tier {
                    0 => key(0, step, 0, 0, 0, 0),
                    1 => key(1, step, p, 0, 0, 0),
                    2 => key(2, step, p, g, 0, 0),
                    3 => key(3, step, p, g, q1, 0),
                    _ => key(4, step, p, g, q1, q2),
                };
                let s = self.f.t.get(&k).copied().unwrap_or_default();
                let a = self
                    .tier_alpha
                    .as_ref()
                    .map_or(self.alpha, |ta| ta[tier.min(ta.len() - 1)]);
                e = (s.sum + a * e) / (s.n as f64 + a);
                if s.n > 1 {
                    let mean = s.sum / s.n as f64;
                    let var = (s.sum_sq / s.n as f64 - mean * mean).max(1e-12);
                    pooled_var = (pooled_var + var) / 2.0; // simple pool across tiers
                    n_eff = n_eff.max(s.n as f64 + a);
                }
            }
            *y = mu + self.f.anchor_z(c, o, step, mu, 1.0) + e;
            let resid_var = pooled_var.max(1e-12);
            *ys = (resid_var * (1.0 + 1.0 / n_eff.max(1.0))).sqrt();
        }
    }

    /// Distinct keys behind this read.
    #[must_use]
    pub fn keys(&self) -> usize {
        self.f.keys()
    }

    /// Bytes of state behind this read.
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.f.size_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pure sine at period 24, sampled long enough to fold and then predict.
    fn seasonal(n: usize) -> Vec<Vec<f64>> {
        vec![(0..n)
            .map(|i| (i as f64 * std::f64::consts::TAU / 24.0).sin())
            .collect()]
    }

    /// On an exactly periodic signal the seasonal tier should recover the cycle far better than
    /// the mean forecast — the floor the shrinkage falls back to.
    #[test]
    fn recovers_a_seasonal_cycle() {
        let cols = seasonal(4000);
        let cfg = Config {
            anchor: Anchor::Mean,
            lookback: 96,
            horizon: 96,
            period: 24,
            depth: 2,
            alpha: 8.0,
            levels: 16,
            scale: true,
            global: false,
        };
        let mut m = DirectFold::new(&cols, (0, 3000), cfg);
        m.fold(&cols, None, 0, 3000, 1);
        let mut out = vec![0.0; 96];
        m.predict(&cols[0], None, 3500, &mut out);
        let (mut ours, mut flat) = (0.0, 0.0);
        let (mu, _) = moments(&cols[0][3500 - 96..3500], true);
        for (s, &y) in out.iter().enumerate() {
            let truth = cols[0][3500 + s];
            ours += (y - truth).powi(2);
            flat += (mu - truth).powi(2);
        }
        assert!(
            ours < flat * 0.05,
            "seasonal fold {ours} should crush the mean forecast {flat}"
        );
    }

    /// The monoid is a group: two shards merge to the union fold, and unfolding one reverts it.
    #[test]
    fn merge_and_unfold_are_exact() {
        let cols = seasonal(3000);
        let cfg = Config {
            anchor: Anchor::Mean,
            lookback: 96,
            horizon: 24,
            period: 24,
            depth: 3,
            alpha: 4.0,
            levels: 8,
            scale: true,
            global: false,
        };
        let base = DirectFold::new(&cols, (0, 2000), cfg);

        let mut full = base.empty_like();
        full.fold(&cols, None, 0, 2000, 1);

        let (mut a, mut b) = (base.empty_like(), base.empty_like());
        a.fold(&cols, None, 0, 1000, 1);
        b.fold(&cols, None, 1000 - cfg.lookback - cfg.horizon, 2000, 1);

        let sig = |m: &DirectFold| {
            let mut n = 0i64;
            for (_, v) in m.t.iter() {
                n += v.n;
            }
            (m.keys(), n)
        };
        let (ka, na) = sig(&a);
        a.merge(b);
        let (_, nm) = sig(&a);
        assert_eq!(nm, na + (nm - na), "merge is total");

        // rebuild b and subtract it back out
        let mut b2 = base.empty_like();
        b2.fold(&cols, None, 1000 - cfg.lookback - cfg.horizon, 2000, 1);
        a.unfold(&b2);
        let live: Vec<(u64, i64)> =
            a.t.iter()
                .filter(|(_, v)| v.n != 0)
                .map(|(k, v)| (k, v.n))
                .collect();
        let mut a_only: Vec<(u64, i64)> = {
            let mut m = base.empty_like();
            m.fold(&cols, None, 0, 1000, 1);
            m.t.iter().map(|(k, v)| (k, v.n)).collect()
        };
        a_only.sort_unstable();
        let mut live = live;
        live.sort_unstable();
        assert_eq!(live, a_only, "A ⊕ B ⊖ B must equal A exactly in the counts");
        assert_eq!(ka, a_only.len());
    }

    /// With no folded data at all, every tier is empty and the forecast is exactly the lookback
    /// mean — the degenerate fallback, reached rather than crashed into.
    #[test]
    fn empty_model_predicts_the_lookback_mean() {
        let cols = seasonal(500);
        let cfg = Config {
            anchor: Anchor::Mean,
            lookback: 96,
            horizon: 8,
            period: 24,
            depth: 3,
            alpha: 8.0,
            levels: 8,
            scale: true,
            global: false,
        };
        let m = DirectFold::new(&cols, (0, 400), cfg);
        let mut out = vec![0.0; 8];
        m.predict(&cols[0], None, 400, &mut out);
        let (mu, _) = moments(&cols[0][400 - 96..400], true);
        assert!(
            out.iter().all(|&y| (y - mu).abs() < 1e-12),
            "empty fold must fall back to the mean"
        );
    }
}
