//! **The direct head rebuilt on the real count LM** — [`crate::TokenCountLM`], read by modified
//! Kneser–Ney, in place of [`crate::cast::direct`]'s hand-rolled shrinkage.
//!
//! ## What was wrong with the hand-rolled version
//!
//! [`crate::cast::direct::DirectFold`] accumulates `(Σ residual, n)` per key and walks a fixed four-tier
//! chain under one shrinkage constant `α`:
//!
//! ```text
//! eₖ = (Sₖ + α·eₖ₋₁) / (nₖ + α)
//! ```
//!
//! That is a serviceable hierarchical mean, and it is also a worse version of something this
//! workspace already has. Three specific deficits, each of which `TokenCountLM` fixes:
//!
//! 1. **`α` is a constant, chosen on validation.** Kneser–Ney's absolute discounting sets the
//!    backoff weight from the data — from the counts-of-counts `n₁ … n₄` — per context, so a context
//!    seen 400 times is trusted more than one seen twice without anyone tuning a number.
//! 2. **A mean throws away the distribution.** Storing only `(Σ, n)` cannot express "this context
//!    usually means a small rise, but 10% of the time a large fall". Storing the distribution and
//!    emitting `Σ_c P(c)·level(c)` gives the same MSE-optimal point estimate *and* keeps the shape,
//!    so the same fold also answers quantile and CRPS queries.
//! 3. **The tier chain is hard-coded at four.** Kneser–Ney backs off along whatever context it is
//!    given, so adding a feature is appending a token rather than writing a tier.
//!
//! Deficit 3 is what makes this module the fix for the *accuracy* problem rather than a tidy-up.
//! The measured deficit against the published band is cross-channel information — the gap to
//! iTransformer tracks channel count at `r = 0.86` — and adding that to the hand-rolled version
//! means a fifth tier and a re-derived `α`. Here it is one more token.
//!
//! ## The context, and why its order is load-bearing
//!
//! `TokenCountLM::fold_labeled` builds keys from the context's **suffix**, so backoff drops tokens
//! from the *left*. The rightmost token survives longest, and the ordering is therefore a ranking of
//! what must never be dropped:
//!
//! ```text
//!   [ global , deviation , level , phase , horizon ]
//!     dropped 1st                        dropped last
//! ```
//!
//! which unrolls into exactly the chain a forecaster would design by hand:
//!
//! | context retained | what it is |
//! |---|---|
//! | global, deviation, level, phase, horizon | the full conditional |
//! | deviation, level, phase, horizon | drop the panel; keep this channel's own state |
//! | level, phase, horizon | drop the momentum term |
//! | phase, horizon | the seasonal profile at this horizon — climatology-by-phase |
//! | horizon | the mean correction `h` steps out |
//! | — | the unigram residual distribution |
//!
//! As in [`crate::cast::direct`], the label is not the value but the **residual from an
//! [`Anchor`]**, so an empty table emits the anchor exactly and every rung of the chain is a
//! forecast someone would have chosen deliberately.

use crate::boost::quant::{assign, fit, Codebook};
use crate::cast::direct::{moments_pub as moments, Anchor};
use crate::TokenCountLM;

/// Disjoint token ranges, so a phase of 7 and a horizon of 7 are different symbols.
const B_HORIZON: u32 = 0;
const B_PHASE: u32 = 1 << 10; // horizons < 1024
const B_LEVEL: u32 = B_PHASE + (1 << 12); // periods < 4096
const B_DEV: u32 = B_LEVEL + 64;
const B_GLOB: u32 = B_DEV + 64;

/// Widest context: global, deviation, level, phase, horizon.
const MAX_ORDER: usize = 5;

/// Observations required per top-order key before that context token is worth keeping.
///
/// This is the fix for the first KN attempt, which was **worse** than the hand-rolled shrinkage it
/// replaced (ETTh1/96: 0.5099 against 0.4937) at seven times the size. The cause was not the
/// residual quantization — a 32-level Lloyd codebook on a near-Gaussian residual has a distortion
/// floor far below the forecast error. It was capacity: the order-5 context produced **10.3 M keys
/// for 5.7 M observations**, so almost every top-order context was seen once or twice, and
/// Kneser–Ney's absolute discount (`D ≈ 0.5…0.9`) barely shrinks a count of one. The estimate at the
/// top order was a single observation's code, and the read trusted it.
///
/// A fixed `α` shrinkage hid this by shrinking hard regardless; KN's discount is data-derived and
/// correctly declines to shrink a *frequent* context — but the contexts here were not frequent, they
/// were unique. The lever an n-gram model has for that is its **order**, so the order is now chosen
/// from the data volume rather than fixed: context tokens are dropped from the left (global first,
/// then deviation, then level) until the top order has at least `OBS_PER_KEY` observations per key.
const OBS_PER_KEY: f64 = 12.0;

/// Configuration for [`KnFold`].
#[derive(Clone, Copy, Debug)]
pub struct KnConfig {
    /// What the residual is measured against.
    pub anchor: Anchor,
    /// Lookback length.
    pub lookback: usize,
    /// Forecast length.
    pub horizon: usize,
    /// Seasonal period in samples.
    pub period: usize,
    /// Residual codebook size — the label vocabulary.
    pub vocab: usize,
    /// Context codebook size for the level / deviation / global codes.
    pub levels: usize,
    /// Divide the centred lookback by its standard deviation (RevIN), or centre only.
    pub scale: bool,
    /// Condition on the cross-channel factor. `false` reproduces a channel-independent model.
    pub use_global: bool,
}

impl Default for KnConfig {
    fn default() -> KnConfig {
        KnConfig {
            anchor: Anchor::Seasonal,
            lookback: 96,
            horizon: 96,
            period: 24,
            vocab: 32,
            levels: 16,
            scale: false,
            use_global: true,
        }
    }
}

/// The direct count fold over [`TokenCountLM`].
pub struct KnFold {
    lm: TokenCountLM,
    /// Residual codebook — the label alphabet, and the levels the read takes an expectation over.
    res: Codebook,
    ctx: Codebook,
    cfg: KnConfig,
    /// Context width actually used, `2..=5`. Chosen from the data volume; see [`OBS_PER_KEY`].
    order: usize,
}

/// The widest context the data can support: how many tokens can be kept before the top order has
/// fewer than [`OBS_PER_KEY`] observations per key.
///
/// `(phase, horizon)` are always kept — they are the two the chain must never drop. Each further
/// token multiplies the key space by the context codebook size.
#[must_use]
fn afford(cfg: &KnConfig, observations: f64) -> usize {
    let base = (cfg.horizon * cfg.period.max(1)) as f64;
    let mut order = 2; // phase, horizon
    let mut keys = base;
    let extra = if cfg.use_global { 3 } else { 2 }; // level, deviation, and maybe global
    for _ in 0..extra {
        let next = keys * cfg.levels as f64;
        if observations / next < OBS_PER_KEY {
            break;
        }
        keys = next;
        order += 1;
    }
    order
}

impl KnFold {
    /// Fit both codebooks on the training range and return an empty model over them.
    ///
    /// # Panics
    /// Panics if the training range does not admit a full lookback.
    #[must_use]
    pub fn new(
        cols: &[Vec<f64>],
        glob: Option<&[f64]>,
        train: (usize, usize),
        cfg: KnConfig,
    ) -> KnFold {
        let (lo, hi) = train;
        assert!(
            hi > lo + cfg.lookback + cfg.horizon,
            "training range must admit a window"
        );
        let floor = cfg.lookback.max(2)
            + if cfg.anchor == Anchor::Seasonal {
                cfg.period.max(1)
            } else {
                0
            };
        // strided sample of context values and of residuals, capped so the fit stays cheap
        let cstride = ((hi - lo) / 256).max(1);
        let chstride = (cols.len() / 48).max(1);
        let (mut ctxs, mut ress) = (Vec::with_capacity(8192), Vec::with_capacity(8192));
        for c in cols.iter().step_by(chstride) {
            let mut o = lo + floor;
            while o + cfg.horizon <= hi {
                let (mu, sd) = moments(&c[o - cfg.lookback..o], cfg.scale);
                ctxs.push((c[o - 1] - mu) / sd);
                for step in [0usize, cfg.horizon / 2, cfg.horizon - 1] {
                    ress.push(
                        (c[o + step] - mu) / sd
                            - anchor_z(cfg.anchor, cfg.period, c, o, step, mu, sd),
                    );
                }
                o += cstride;
            }
        }
        if let Some(g) = glob {
            let mut o = lo + floor;
            while o + cfg.horizon <= hi {
                let (gm, gs) = moments(&g[o - cfg.lookback..o], cfg.scale);
                ctxs.push((g[o - 1] - gm) / gs);
                o += cstride;
            }
        }
        if ctxs.is_empty() {
            ctxs.push(0.0);
        }
        if ress.is_empty() {
            ress.push(0.0);
        }
        // observations this fold will see: origins x channels x horizon
        let origins = ((hi - lo).saturating_sub(floor + cfg.horizon)) as f64;
        let order = afford(&cfg, origins * cols.len() as f64 * cfg.horizon as f64);
        KnFold {
            lm: TokenCountLM::new(order, cfg.vocab),
            res: fit(&ress, cfg.vocab, 12, 127),
            ctx: fit(&ctxs, cfg.levels, 12, 127),
            cfg,
            order,
        }
    }

    /// Context width chosen for this fold.
    #[must_use]
    pub fn order(&self) -> usize {
        self.order
    }

    /// An empty model sharing this one's codebooks — the accumulator a parallel shard folds into.
    #[must_use]
    pub fn empty_like(&self) -> KnFold {
        KnFold {
            lm: TokenCountLM::new(self.order, self.cfg.vocab),
            res: self.res.clone(),
            ctx: self.ctx.clone(),
            cfg: self.cfg,
            order: self.order,
        }
    }

    /// Build the context for one `(channel, origin, step)`, in the fixed drop order.
    #[inline]
    fn context(
        &self,
        c: &[f64],
        glob: Option<&[f64]>,
        o: usize,
        step: usize,
        mu: f64,
        sd: f64,
        buf: &mut [u32; MAX_ORDER],
    ) -> usize {
        let z = |t: usize| (c[t] - mu) / sd;
        let back = self.cfg.period.max(1).min(o - 1);
        let mut full = [0u32; MAX_ORDER];
        full[0] = B_GLOB
            + match (self.cfg.use_global, glob) {
                (true, Some(gs)) => {
                    let (gm, gsd) = moments(&gs[o - self.cfg.lookback..o], self.cfg.scale);
                    assign((gs[o - 1] - gm) / gsd, &self.ctx.levels) as u32
                }
                _ => 0,
            };
        full[1] = B_DEV + assign(z(o - 1) - z(o - 1 - back), &self.ctx.levels) as u32;
        full[2] = B_LEVEL + assign(z(o - 1), &self.ctx.levels) as u32;
        full[3] = B_PHASE + ((o + step) % self.cfg.period.max(1)) as u32;
        full[4] = B_HORIZON + step as u32;
        // keep the rightmost `order` tokens — the ones the chain must not drop
        let k = self.order;
        buf[..k].copy_from_slice(&full[MAX_ORDER - k..]);
        k
    }

    /// **Train** — one pass of `+` over every origin in `[lo, hi)` of every channel.
    pub fn fold(
        &mut self,
        cols: &[Vec<f64>],
        glob: Option<&[f64]>,
        lo: usize,
        hi: usize,
        stride: usize,
    ) {
        let cfg = self.cfg;
        let floor = cfg.lookback.max(2)
            + if cfg.anchor == Anchor::Seasonal {
                cfg.period.max(1)
            } else {
                0
            };
        let mut ctx = [0u32; MAX_ORDER];
        for c in cols {
            let mut o = lo + floor;
            while o + cfg.horizon <= hi {
                let (mu, sd) = moments(&c[o - cfg.lookback..o], cfg.scale);
                for step in 0..cfg.horizon {
                    let r = (c[o + step] - mu) / sd
                        - anchor_z(cfg.anchor, cfg.period, c, o, step, mu, sd);
                    let label = assign(r, &self.res.levels) as u32;
                    let k = self.context(c, glob, o, step, mu, sd, &mut ctx);
                    self.lm.fold_labeled(&ctx[..k], label, 1);
                }
                o += stride.max(1);
            }
        }
    }

    /// Fold another shard's counts in — exact and order-free.
    pub fn merge(&mut self, other: &KnFold) {
        self.lm.merge(&other.lm);
    }

    /// Fold another shard's counts out — the group inverse.
    pub fn unfold(&mut self, other: &KnFold) {
        self.lm.unfold(&other.lm);
    }

    /// `(total count, distinct entries)` — the model's signature.
    #[must_use]
    pub fn signature(&self) -> (i64, usize) {
        self.lm.signature()
    }

    /// Freeze into the Kneser–Ney read.
    #[must_use]
    pub fn reader(&self) -> KnRead<'_> {
        KnRead {
            f: self,
            r: self.lm.reader(),
        }
    }
}

/// The frozen Kneser–Ney read.
pub struct KnRead<'a> {
    f: &'a KnFold,
    r: crate::arch::token_countlm::Reader,
}

impl KnRead<'_> {
    /// Bytes of state.
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.r.size_bytes()
    }

    /// **Forecast** `out.len()` steps from origin `o` of channel `c`.
    ///
    /// Each step emits `Σ_c P(c)·level(c)` under the Kneser–Ney distribution — the conditional
    /// expectation, which is the MSE-optimal point estimate, rather than the mode a `top_k = 1`
    /// draw would give. The distribution is renormalized because the KN read sums to ≈1 rather than
    /// exactly 1.
    pub fn predict(&self, c: &[f64], glob: Option<&[f64]>, o: usize, out: &mut [f64]) {
        let cfg = self.f.cfg;
        let (mu, sd) = moments(&c[o - cfg.lookback..o], cfg.scale);
        let mut ctx = [0u32; MAX_ORDER];
        for (step, y) in out.iter_mut().enumerate() {
            let k = self.f.context(c, glob, o, step, mu, sd, &mut ctx);
            let p = self.r.dist(&ctx[..k]);
            let tot: f64 = p.iter().sum::<f64>().max(1e-300);
            let e: f64 = p
                .iter()
                .enumerate()
                .map(|(j, &pj)| pj * self.f.res.levels[j])
                .sum::<f64>()
                / tot;
            *y = mu + sd * (anchor_z(cfg.anchor, cfg.period, c, o, step, mu, sd) + e);
        }
    }
}

/// The anchor's normalized value at horizon offset `step`; every index read is at or before `o − 1`.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn seasonal(n: usize) -> Vec<Vec<f64>> {
        vec![(0..n)
            .map(|i| (i as f64 * std::f64::consts::TAU / 24.0).sin())
            .collect()]
    }

    /// On an exactly periodic signal the Kneser-Ney read should recover the cycle far better than
    /// the mean forecast its chain bottoms out at.
    #[test]
    fn recovers_a_seasonal_cycle() {
        let cols = seasonal(4000);
        let cfg = KnConfig {
            anchor: Anchor::Mean,
            horizon: 96,
            period: 24,
            use_global: false,
            ..KnConfig::default()
        };
        let mut m = KnFold::new(&cols, None, (0, 3000), cfg);
        m.fold(&cols, None, 0, 3000, 1);
        let r = m.reader();
        let mut out = vec![0.0; 96];
        r.predict(&cols[0], None, 3500, &mut out);
        let (mu, _) = moments(&cols[0][3500 - 96..3500], cfg.scale);
        let (mut ours, mut flat) = (0.0, 0.0);
        for (s, &y) in out.iter().enumerate() {
            let t = cols[0][3500 + s];
            ours += (y - t).powi(2);
            flat += (mu - t).powi(2);
        }
        assert!(
            ours < flat * 0.2,
            "KN fold {ours} should beat the mean forecast {flat}"
        );
    }

    /// The counts are a group: two shards merge to the union fold, and unfolding one reverts it.
    #[test]
    fn merge_and_unfold_are_exact() {
        let cols = seasonal(3000);
        let cfg = KnConfig {
            anchor: Anchor::Mean,
            horizon: 24,
            period: 24,
            use_global: false,
            ..KnConfig::default()
        };
        let base = KnFold::new(&cols, None, (0, 2000), cfg);

        let mut a = base.empty_like();
        a.fold(&cols, None, 0, 1000, 1);
        let sig_a = a.signature();

        let mut b = base.empty_like();
        b.fold(&cols, None, 900, 2000, 1);
        a.merge(&b);
        assert_ne!(a.signature(), sig_a, "merge must actually add counts");
        a.unfold(&b);
        assert_eq!(
            a.signature().0,
            sig_a.0,
            "A ⊕ B ⊖ B must restore A's total exactly"
        );
    }
}
