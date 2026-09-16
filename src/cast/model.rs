//! The autoregressive stage — a slot-factorized count fold in place of the decoder-only
//! Transformer.
//!
//! ## The factorization
//!
//! Kronos emits a bar as two conditioned tokens: `decode_s1` produces the coarse token from the
//! context, then `decode_s2` produces the refinement *conditioned on the coarse token just drawn*.
//! That is the chain rule applied twice. This module applies it all the way down, over `2·D` slots
//! — the `D` coarse codes, then the `D` residual codes:
//!
//! ```text
//! P(bar_t | history) = Π_s  P( code_s(t) | code_0..code_{s−1}(t), history )
//! ```
//!
//! Each factor is one [`TokenCountLM`]. The context handed to slot `s` is the previous `hist`
//! timesteps' complete slots followed by *this* timestep's already-emitted slots, so the
//! Kneser–Ney filtration's own ordering does exactly the right thing: order 1 is the nearest
//! sibling code in the same bar, and longer orders reach back through the bar and into history.
//! When a full context has never been seen, the model does not fail — it backs off along that
//! chain, ending at the unigram floor. Cross-variable coupling that Kronos's joint BSQ code carries
//! inside one token is carried here by the conditioning order instead.
//!
//! Slot codes are offset into disjoint ranges before entering a context ([`CastFold::tok`]) so a
//! token is self-describing: code 3 of `low` and code 3 of `volume` are different symbols.
//!
//! ## What training is
//!
//! One pass of `+`. [`CastFold::fold`] walks the series once and calls
//! [`TokenCountLM::fold_labeled`] per slot; there is no loss, no optimizer, and no epoch. Two
//! consequences are structural rather than incidental:
//!
//! * [`CastFold::merge`] is exact and order-free — two sites, exchanges, or date ranges folded
//!   independently combine into precisely the model that folding their union would have produced.
//! * [`CastFold::unfold`] is exact removal — a venue that must be withdrawn is *subtracted*, and
//!   the remaining counts are bit-identical to never having folded it. Gradient-trained weights
//!   have no such inverse; unlearning there is retraining.

use crate::cast::quantize::{Quantizer, Tokens};
use crate::TokenCountLM;

/// Width reserved per calendar field in the covariate token range — wider than any field's
/// cardinality (`month ≤ 12`, `day ≤ 31`, `hour ≤ 23`, `minute ≤ 59`, `weekday ≤ 6`).
const STAMP_STRIDE: u32 = 64;

/// How a forecast draws each slot's code.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    /// Softmax-style temperature applied to the Kneser–Ney probabilities. `1.0` leaves them alone.
    pub temperature: f64,
    /// Restrict the draw to the `top_k` most probable codes. `1` is greedy — the setting Kronos's
    /// own regression test pins (`top_k=1, T=1.0, sample_count=1`).
    pub top_k: usize,
    /// Number of independent rollouts to average, mirroring `sample_count` and the reference
    /// implementation's `preds = np.mean(preds, axis=1)`.
    pub count: usize,
    /// RNG seed, so every reported number is reproducible.
    pub seed: u64,
    /// Emit each slot's **conditional mean** `Σ_c P(c)·level(c)` instead of the level of the drawn
    /// code.
    ///
    /// This is a statistics correction, not a tuning knob. `top_k=1` emits the distribution's
    /// *mode*, and the reference implementations sample — both are right for a generative task and
    /// both are wrong when the metric is squared error, whose minimizer is the conditional
    /// **expectation**. The token stream still advances on a drawn code, because the context is
    /// discrete and must stay so; only the emitted value is the expectation. Since the two stages
    /// compose additively (`level₁ + level₂`), the expectation distributes over them exactly.
    pub mean: bool,
}

impl Default for Sampling {
    /// Greedy, single rollout — the deterministic setting.
    fn default() -> Self {
        Sampling {
            temperature: 1.0,
            top_k: 1,
            count: 1,
            seed: 123,
            mean: false,
        }
    }
}

/// A forecast in normalized units: `steps[h][v]`.
pub struct Forecast {
    /// The horizon-major forecast matrix.
    pub steps: Vec<Vec<f64>>,
}

/// A per-**horizon**, per-variable scalar **gain** on the model's own predicted increment, fit in
/// closed form against the task actually being scored.
///
/// ## Why a forecaster needs this
///
/// A no-change forecast — persistence — is the special case `gain = 0`. Any autoregressive model
/// that emits an increment is therefore competing against its own `gain = 0` degenerate case, and
/// it loses whenever its predictions carry more variance than signal. Measured on 5-minute equity
/// bars, the uncalibrated model does exactly that: mean MSE 0.008340 against persistence's
/// 0.006254 over 123 windows, despite the tokenizer's oracle floor sitting at 0.000013. The error
/// is not discretization and not backoff; it is emitting a noisy estimate at unit gain.
///
/// ## Why it must be fit per horizon, on rollouts
///
/// The first version of this fit measured **one-step teacher-forced** skill — context always the
/// truth — and applied the resulting scalar at every step of a rollout. That made forecasts
/// measurably *worse* (mean MSE 0.011516 against the uncalibrated 0.010057 over 123 windows),
/// because one-step skill overstates the skill available once the context contains the model's own
/// output, so the gain came out too high and amplified noise instead of shrinking it.
///
/// The fit here is therefore against the quantity actually scored: the **cumulative increment from
/// the forecast anchor to horizon `h`**, measured on real rollouts over the training window. For
/// each origin `o`, horizon step `h` and variable `v`, with anchor `x[o−1]`:
///
/// ```text
/// p = forecast_h[v] − x[o−1]          (what the model said would happen by step h)
/// a = x[o+h][v]    − x[o−1]           (what did)
/// gain[h][v] = Σ a·p / Σ p²
/// ```
///
/// This is accumulate-then-divide — `x = B/U` at `d = e = 1`, the same closed form
/// [`boostfold::LeafStat::value`] uses for a leaf. No optimizer, no held-out split, no tuned
/// hyper-parameter; one number per (horizon, variable), fit from rollouts the model produces
/// itself.
///
/// Three consequences make this the right shape rather than a patch:
///
/// * **Persistence is the `gain = 0` special case, so it becomes a floor rather than a rival.**
///   Least squares through the origin guarantees `Σ(a − g·p)² ≤ Σ a²` in sample, and `Σ a²` is
///   exactly persistence's error. A model with no signal fits `gain ≈ 0` and reproduces persistence.
/// * **Skill decay is measured, not assumed.** `gain[h]` falls as `h` grows exactly insofar as the
///   model's long-horizon predictions stop carrying signal, which is a property of the series
///   rather than a schedule anyone chose.
/// * **It is a readable diagnostic.** `gain[h][v]` is the fraction of the emitted increment the
///   data supports. Near zero means the model found nothing at that horizon, and says so.
#[derive(Clone, Debug)]
pub struct Calib {
    /// `gain[h][v]` — the gain on the cumulative increment to horizon step `h` for variable `v`.
    pub gain: Vec<Vec<f64>>,
}

impl Calib {
    /// The identity calibration — emit the model's raw prediction (`gain = 1` everywhere).
    #[must_use]
    pub fn identity(horizon: usize, dims: usize) -> Calib {
        Calib {
            gain: vec![vec![1.0; dims]; horizon],
        }
    }

    /// Apply the gains to a raw forecast in place, shrinking each step's cumulative increment
    /// toward the anchor (the last observed value).
    pub fn apply(&self, f: &mut Forecast, anchor: &[f64]) {
        for (h, step) in f.steps.iter_mut().enumerate() {
            let g = &self.gain[h.min(self.gain.len() - 1)];
            for (v, x) in step.iter_mut().enumerate() {
                *x = anchor[v] + g[v] * (*x - anchor[v]);
            }
        }
    }

    /// Mean gain at each horizon across variables — the one-line summary of measured skill decay.
    #[must_use]
    pub fn mean_gain(&self) -> Vec<f64> {
        self.gain
            .iter()
            .map(|g| g.iter().sum::<f64>() / g.len() as f64)
            .collect()
    }
}

/// The count-fold autoregressive head: one [`TokenCountLM`] per emission slot.
pub struct CastFold {
    lms: Vec<TokenCountLM>,
    slots: usize,
    dims: usize,
    hist: usize,
    radix: u32,
}

impl CastFold {
    /// A model over `q`'s slot layout, conditioning on `hist` previous timesteps.
    ///
    /// The Kneser–Ney order is set to the full context length (`hist·slots + slots`), so every
    /// available token is reachable; shorter effective contexts are found by the backoff itself
    /// rather than fixed in advance.
    #[must_use]
    pub fn new(q: &Quantizer, hist: usize) -> CastFold {
        let order = hist * q.slots() + q.slots();
        CastFold::with_order(q, hist, order)
    }

    /// A model with an explicit **order cap**.
    ///
    /// Order is the memory knob: the plain fold writes one entry per order per emitted slot, so
    /// halving the cap halves the table. Capping is schedule-independent — every observation writes
    /// orders `1..=cap` regardless of what any other thread has done — which is what keeps
    /// [`merge`](Self::merge) exact. The escalating fold
    /// ([`fold_stamped_escalating`](Self::fold_stamped_escalating)) also bounds memory but decides
    /// depth from live table state, so it is **not** order-free and its merged result depends on the
    /// shard schedule; measured on 48 sites, sequential folding reached 27.8M counts where a 16-way
    /// parallel fold plus merge reached 19.6M. Prefer the cap when exactness matters.
    #[must_use]
    pub fn with_order(q: &Quantizer, hist: usize, cap: usize) -> CastFold {
        let (slots, dims) = (q.slots(), q.dims());
        let radix = q.k1.max(q.k2) as u32;
        let order = cap.max(1);
        let lms = (0..slots)
            .map(|s| TokenCountLM::new(order, q.slot_vocab(s)))
            .collect();
        CastFold {
            lms,
            slots,
            dims,
            hist,
            radix,
        }
    }

    /// **Batched, order-free fold** with calendar covariates — the corpus-scale training path.
    ///
    /// Two costs dominated the per-row path and both are removed here:
    ///
    /// * every observation called [`TokenCountLM::fold_labeled`] individually, so the table was hit
    ///   one key at a time on one thread. This builds every `(context, label)` pair for the whole
    ///   series first, then hands each slot's batch to
    ///   [`TokenCountLM::fold_labeled_batch_par`], whose two-phase partition/drain spreads the keys
    ///   across cores and lands bit-identical results for any schedule;
    /// * contexts were rebuilt into a fresh `Vec` per slot per row. They are written here into one
    ///   reused arena and referenced as slices, so the hot loop allocates nothing.
    pub fn fold_stamped_par(&mut self, q: &Quantizer, cols: &[Vec<f64>], stamps: &[Vec<u32>]) {
        let toks = q.encode(cols);
        let (slots, hist) = (self.slots, self.hist);
        let nstamp = stamps.first().map_or(0, Vec::len);
        let base = hist * slots + nstamp;

        // one arena for every context of every slot of every row; slot s's context is the shared
        // prefix plus s already-emitted codes, so contexts are laid out per row and sliced per slot
        let rows: Vec<usize> = (hist.max(1)..toks.n).collect();
        let per_row = base + slots;
        let mut arena: Vec<u32> = Vec::with_capacity(rows.len() * per_row);
        for &t in &rows {
            for p in t - hist..t {
                for (s, &c) in toks.step(p).iter().enumerate() {
                    arena.push(self.tok(s, c));
                }
            }
            if let Some(f) = stamps.get(t) {
                for (i, &v) in f.iter().enumerate() {
                    arena.push(self.stamp_tok(i, v));
                }
            }
            let step = toks.step(t);
            for s in 0..slots {
                arena.push(self.tok(s, step[s]));
            }
        }

        let mut items: Vec<(&[u32], u32, i64)> = Vec::with_capacity(rows.len());
        for s in 0..slots {
            items.clear();
            for (r, &t) in rows.iter().enumerate() {
                let start = r * per_row;
                items.push((&arena[start..start + base + s], toks.step(t)[s], 1));
            }
            self.lms[s].fold_labeled_batch_par(&items);
        }
    }

    /// A slot's code as a self-describing context token: slot-major, so distinct slots never share
    /// a symbol.
    #[inline]
    #[must_use]
    pub fn tok(&self, slot: usize, code: u32) -> u32 {
        slot as u32 * self.radix + code
    }

    /// A **known-covariate** token — a calendar field of the timestamp being forecast.
    ///
    /// `WindFMPredictor.predict` computes `[minute, hour, weekday, day, month]` for the context
    /// *and for the forecast horizon* (`y_stamp`), and conditions every generated step on the
    /// concatenation. The model therefore knows the wall-clock time of the bar it is emitting,
    /// which on wind power — a series with a hard diurnal and seasonal cycle — is the dominant
    /// covariate. Nothing about that requires a Transformer: a known covariate is one more
    /// coordinate in the table's key.
    ///
    /// Offset past every slot token so calendar fields never alias a code.
    #[inline]
    #[must_use]
    pub fn stamp_tok(&self, field: usize, value: u32) -> u32 {
        (self.slots as u32 + 1) * self.radix + field as u32 * STAMP_STRIDE + value
    }

    /// Timesteps of history this model conditions on.
    #[must_use]
    pub fn hist(&self) -> usize {
        self.hist
    }

    /// **Train** — fold the whole token stream, one pass, `+`.
    pub fn fold(&mut self, q: &Quantizer, cols: &[Vec<f64>]) {
        let toks = q.encode(cols);
        self.fold_tokens(&toks, self.hist, toks.n);
    }

    /// Train with **known calendar covariates** — `stamps[t]` are the calendar fields of timestep
    /// `t`, the same `[minute, hour, weekday, day, month]` vector `WindFMPredictor` builds.
    pub fn fold_stamped(&mut self, q: &Quantizer, cols: &[Vec<f64>], stamps: &[Vec<u32>]) {
        let toks = q.encode(cols);
        self.fold_tokens_stamped(&toks, stamps, self.hist, toks.n);
    }

    /// Build the context for timestep `t`: history slots, then the target's calendar fields, then
    /// this timestep's already-emitted slots.
    ///
    /// The order is load-bearing. Kneser-Ney backs off by *dropping the oldest* tokens, so what
    /// sits nearest the label survives longest: same-bar siblings first, then the calendar fields,
    /// and distant history is shed first. Putting the stamp late means a context never seen before
    /// still backs off to "this hour of day, given the last few codes" rather than to the unigram
    /// floor.
    fn build_ctx(&self, ctx: &mut Vec<u32>, toks: &Tokens, stamps: &[Vec<u32>], t: usize) {
        ctx.clear();
        for p in t - self.hist..t {
            for (s, &c) in toks.step(p).iter().enumerate() {
                ctx.push(self.tok(s, c));
            }
        }
        if let Some(fields) = stamps.get(t) {
            for (i, &v) in fields.iter().enumerate() {
                ctx.push(self.stamp_tok(i, v));
            }
        }
    }

    /// [`fold_tokens`](Self::fold_tokens) with calendar covariates.
    pub fn fold_tokens_stamped(
        &mut self,
        toks: &Tokens,
        stamps: &[Vec<u32>],
        start: usize,
        end: usize,
    ) {
        self.fold_tokens_inner(toks, stamps, start, end, false);
    }

    /// Fold with calendar covariates in **escalating** mode — a context is extended by one order
    /// only when the table already attests the shorter one
    /// ([`TokenCountLM::fold_labeled_escalating`]).
    ///
    /// This is the corpus-scale path. Writing every order for every row costs memory proportional
    /// to rows × slots × order, almost all of it singletons that pruning immediately discards;
    /// escalating makes it proportional to recurring structure instead.
    pub fn fold_stamped_escalating(
        &mut self,
        q: &Quantizer,
        cols: &[Vec<f64>],
        stamps: &[Vec<u32>],
    ) {
        let toks = q.encode(cols);
        self.fold_tokens_inner(&toks, stamps, self.hist, toks.n, true);
    }

    fn fold_tokens_inner(
        &mut self,
        toks: &Tokens,
        stamps: &[Vec<u32>],
        start: usize,
        end: usize,
        escalate: bool,
    ) {
        let mut ctx: Vec<u32> = Vec::with_capacity((self.hist + 2) * self.slots);
        for t in start.max(self.hist)..end {
            self.build_ctx(&mut ctx, toks, stamps, t);
            let step = toks.step(t);
            for s in 0..self.slots {
                if escalate {
                    self.lms[s].fold_labeled_escalating(&ctx, step[s], 1);
                } else {
                    self.lms[s].fold_labeled(&ctx, step[s], 1);
                }
                ctx.push(self.tok(s, step[s]));
            }
        }
    }

    /// Fold only timesteps `[start, end)` of an already-encoded stream — a true partition of the
    /// observation set, which is what makes [`CastFold::merge`] a composition rather than an
    /// approximation.
    pub fn fold_tokens(&mut self, toks: &Tokens, start: usize, end: usize) {
        let mut ctx: Vec<u32> = Vec::with_capacity((self.hist + 1) * self.slots);
        for t in start.max(self.hist)..end {
            ctx.clear();
            for p in t - self.hist..t {
                let step = toks.step(p);
                for (s, &c) in step.iter().enumerate() {
                    ctx.push(self.tok(s, c));
                }
            }
            let step = toks.step(t);
            for s in 0..self.slots {
                self.lms[s].fold_labeled(&ctx, step[s], 1);
                ctx.push(self.tok(s, step[s]));
            }
        }
    }

    /// Fold another model's counts in — **exact and order-free**. `A.merge(B)` is bit-for-bit what
    /// folding the union of their observations would have produced, for any order of merging.
    ///
    /// # Panics
    /// Panics if the two models have different slot layouts.
    pub fn merge(&mut self, other: &CastFold) {
        assert_eq!(self.slots, other.slots, "slot layouts must match to merge");
        for (a, b) in self.lms.iter_mut().zip(&other.lms) {
            a.merge(b);
        }
    }

    /// Fold another model's counts out — **exact unlearning**, the group inverse of
    /// [`CastFold::merge`].
    ///
    /// # Panics
    /// Panics if the two models have different slot layouts.
    pub fn unfold(&mut self, other: &CastFold) {
        assert_eq!(self.slots, other.slots, "slot layouts must match to unfold");
        for (a, b) in self.lms.iter_mut().zip(&other.lms) {
            a.unfold(b);
        }
    }

    /// **Fit [`Calib`] by exact leave-one-out cross-validation**, using the group inverse.
    ///
    /// ## Why the obvious fit is wrong
    ///
    /// A count model at this context width memorizes: with `hist·slots + slots` tokens of context
    /// almost every context is unique, so the table returns the exact continuation it was folded
    /// on. Measured over 60 training origins, the in-sample rollout scores 0.015459 against
    /// persistence's 0.476063 — thirty times better, and entirely spurious. A gain fit on those
    /// predictions concludes the model *under*-predicts and returns `gain ≈ 1.19`, which amplifies
    /// noise out of sample; the calibrated sweep was measurably worse than the uncalibrated one
    /// (0.011251 against 0.010057) for exactly this reason.
    ///
    /// Calibrating a model's output requires **out-of-fold** predictions. For a gradient-trained
    /// forecaster that means K-fold retraining.
    ///
    /// ## What the group buys
    ///
    /// The counts form a group over ℤ, so a window's own contribution can be *subtracted*: fold the
    /// window `[o, o+horizon)` into a scratch model, [`unfold`](Self::unfold) it from `self`, roll
    /// out — the model now provably has not seen the window it is predicting — then
    /// [`merge`](Self::merge) it back, restoring `self` bit-for-bit. That is exact leave-one-out
    /// cross-validation at the cost of one subtraction and one addition per fold, with no
    /// retraining anywhere.
    ///
    /// This is the property that makes calibration work, and it is the one a backpropagated network
    /// does not have.
    #[must_use]
    /// ## Why a plain leave-one-out is still not enough
    ///
    /// Removing only `[o, o+horizon)` leaves the gain unchanged to four decimals (1.1914 against
    /// the in-sample 1.1915), because neighbouring folds overlap: a window starting 8 bars earlier
    /// covers almost all of this one's outcome, and its counts still encode the continuation. This
    /// is the standard failure of naive cross-validation on overlapping-label series, and the
    /// standard remedy is to **purge** a band around each fold. `embargo` is that band, removed on
    /// both sides.
    #[must_use]
    pub fn calibrate_loo(
        &mut self,
        q: &Quantizer,
        cols: &[Vec<f64>],
        start: usize,
        end: usize,
        horizon: usize,
        stride: usize,
        embargo: usize,
        opt: &Sampling,
    ) -> Calib {
        let toks = q.encode(cols);
        let mut num = vec![vec![0.0f64; self.dims]; horizon];
        let mut den = vec![vec![0.0f64; self.dims]; horizon];
        let mut o = start.max(self.hist + 1);
        while o + horizon <= end {
            let lo = o.saturating_sub(embargo).max(self.hist);
            let hi = (o + horizon + embargo).min(toks.n);
            let mut held = CastFold::new(q, self.hist);
            held.fold_tokens(&toks, lo, hi);
            self.unfold(&held);
            let f = self.reader().rollout(q, cols, o, horizon, opt, opt.seed);
            self.merge(&held);
            for h in 0..horizon {
                for v in 0..self.dims {
                    let anchor = cols[v][o - 1];
                    let p = f.steps[h][v] - anchor;
                    let a = cols[v][o + h] - anchor;
                    num[h][v] += a * p;
                    den[h][v] += p * p;
                }
            }
            o += stride.max(1);
        }
        Calib {
            gain: (0..horizon)
                .map(|h| {
                    (0..self.dims)
                        .map(|v| {
                            if den[h][v] > 1e-300 {
                                num[h][v] / den[h][v]
                            } else {
                                0.0
                            }
                        })
                        .collect()
                })
                .collect(),
        }
    }

    /// Drop entries with fewer than `min_count` observations at order `min_order` or above,
    /// returning how many were removed.
    ///
    /// At a multi-site corpus the high-order contexts are overwhelmingly singletons — seen once,
    /// never to be matched again — and they dominate memory while contributing nothing a shorter
    /// context does not already carry through the backoff. Pruning them is lossy, unlike
    /// [`unfold`](Self::unfold), and is the one operation here that does not preserve the exact
    /// merge; it is a deployment knob, applied after folding, not part of training.
    pub fn prune(&mut self, min_count: i64, min_order: u8) -> usize {
        self.lms
            .iter_mut()
            .map(|l| l.prune(min_count, min_order))
            .sum()
    }

    /// Depth-heterogeneous maintenance across every slot — the count-fold's realization of
    /// `Song.Allostasis.maintain` (`song/Song/Allostasis.lean`: proved schedule-free, bounded,
    /// idempotent-compatible), composed from **two different mechanisms at two different depths**
    /// rather than one uniform rate everywhere:
    ///
    /// * orders `<= max_decay_order` — the dense, robust backoff floor, analogous to slow,
    ///   large-scale consolidated structure — get [`TokenCountLM::decay_below_order`]:
    ///   proportional rescaling, nothing removed, just shrunk.
    /// * orders `> max_decay_order` — sparse, singleton-dominated, specific-context entries,
    ///   analogous to fast, local, easily-stale traces — get [`TokenCountLM::prune`] instead: a
    ///   hard count-cutoff, the mechanism already correct for that regime (see `prune`'s own doc
    ///   comment on why proportional shrinkage is the wrong tool on singleton-heavy data).
    ///
    /// Measured reason this is two mechanisms and not one rate at two speeds: a uniform
    /// proportional decay applied to a singleton-dominated high-order table doesn't shrink it, it
    /// erases it (a 2-3x MASE regression on short series in `gift_eval`'s A/B harness, traced to
    /// exactly this). Different depths of this table are different statistical regimes; they get
    /// different maintenance, not the same maintenance at a different dial position — the same
    /// point Cohen & Atzil make about dopamine and opioids being two distinct mechanisms rather
    /// than one reward signal at two speeds, and the point behind the brain maintaining different
    /// subsystems at different oscillatory bands rather than one global rate.
    ///
    /// Call periodically (e.g. between chunks of a long fold, whenever [`signature`](Self::signature)'s
    /// total mass crosses a threshold) — safe to call on a schedule the caller does not have to
    /// coordinate (`maintain_idempotent`'s content: calling it redundantly is never a fresh error
    /// source).
    pub fn maintain(&mut self, num: i64, den: i64, max_decay_order: u8, prune_min_count: i64) {
        for l in &mut self.lms {
            l.decay_below_order(num, den, max_decay_order);
            l.prune(prune_min_count, max_decay_order + 1);
        }
    }

    /// Per-slot `(total count, non-zero entries)` — two models are count-identical iff their
    /// signatures match.
    #[must_use]
    pub fn signature(&self) -> Vec<(i64, usize)> {
        self.lms.iter().map(TokenCountLM::signature).collect()
    }

    /// The model's shipped size in bytes, summed over slots.
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.lms.iter().map(|l| l.reader().size_bytes()).sum()
    }

    /// Freeze into the read side — the Kneser–Ney inference, built once.
    #[must_use]
    pub fn reader(&self) -> CastReader {
        CastReader {
            readers: self.lms.iter().map(TokenCountLM::reader).collect(),
            slots: self.slots,
            dims: self.dims,
            hist: self.hist,
            radix: self.radix,
        }
    }
}

/// The frozen read: one Kneser–Ney reader per slot, plus the autoregressive rollout.
pub struct CastReader {
    readers: Vec<crate::arch::token_countlm::Reader>,
    slots: usize,
    dims: usize,
    hist: usize,
    radix: u32,
}

impl CastReader {
    /// A slot's code as a self-describing context token — mirrors [`CastFold::tok`](CastFold::tok) exactly.
    #[inline]
    #[must_use]
    pub fn tok(&self, slot: usize, code: u32) -> u32 {
        slot as u32 * self.radix + code
    }

    /// The read side's copy of [`CastFold::stamp_tok`] — must agree exactly or a folded covariate
    /// and a read covariate are different symbols.
    #[inline]
    #[must_use]
    pub fn stamp_tok(&self, field: usize, value: u32) -> u32 {
        (self.slots as u32 + 1) * self.radix + field as u32 * STAMP_STRIDE + value
    }

    /// History length — timesteps of context the model conditions on.
    #[must_use]
    pub fn hist(&self) -> usize {
        self.hist
    }

    /// Number of dimensions (variables).
    #[must_use]
    pub fn dims(&self) -> usize {
        self.dims
    }

    /// Number of token slots per timestep (`2 * dims`).
    #[must_use]
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Bytes the frozen model occupies.
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.readers
            .iter()
            .map(crate::arch::token_countlm::Reader::size_bytes)
            .sum()
    }

    /// Per-slot KN reader — the discrete distribution read at one emission slot.
    /// Needed for custom scoring paths (anomaly NLL, per-variable perplexity, beam
    /// decode with external constraints) that the standard [`forecast`](Self::forecast)
    /// path does not cover.
    #[must_use]
    pub fn slot_reader(&self, s: usize) -> &crate::arch::token_countlm::Reader {
        &self.readers[s]
    }

    /// **Per-window anomaly score** — mean negative log-probability of observed tokens
    /// under the KN head, one score per timestep `t ≥ hist`.
    ///
    /// A high score means "these tokenized sensor/bars don't look like anything the
    /// model saw in training" — the universal anomaly signal for any discrete-token
    /// autoregressive model over time series. Used by predictive maintenance,
    /// surveillance, fault detection, etc.
    ///
    /// Cost: `O(slots · order)` per timestep — one probability read per slot, no beam.
    ///
    /// Returns `n - hist` scores aligned to `cols[hist..]`.
    #[must_use]
    pub fn anomaly_scores(
        &self,
        q: &Quantizer,
        cols: &[Vec<f64>],
        stamps: &[Vec<u32>],
    ) -> Vec<f64> {
        let toks = q.encode(cols);
        let (n, slots) = (toks.n, q.slots());
        let mut ctx = Vec::with_capacity((self.hist + 2) * slots);
        let mut out = Vec::with_capacity(n.saturating_sub(self.hist));

        for t in self.hist..n {
            ctx.clear();
            for p in t - self.hist..t {
                for (s, &c) in toks.step(p).iter().enumerate() {
                    ctx.push(self.tok(s, c));
                }
            }
            if let Some(fields) = stamps.get(t) {
                for (i, &v) in fields.iter().enumerate() {
                    ctx.push(self.stamp_tok(i, v));
                }
            }
            let step = toks.step(t);
            let mut sum_nll = 0.0f64;
            for (s, &code) in step.iter().enumerate() {
                let p = self.readers[s].prob(&ctx, code);
                sum_nll -= p.max(1e-300).ln();
                ctx.push(self.tok(s, code));
            }
            out.push(sum_nll / slots as f64);
        }
        out
    }

    /// **Fit [`Calib`] on real rollouts** over `[start, end)` at the given `stride`.
    ///
    /// For every origin the window admits, roll the model forward `horizon` steps exactly as
    /// inference will, and accumulate `Σ a·p` and `Σ p²` per (horizon, variable) for the cumulative
    /// increment from the anchor. Both sums are order-free accumulates; the divide is the fit.
    ///
    /// Cost is one rollout per origin, so `stride` trades fit precision against fit time. It uses
    /// only data strictly before each origin's forecast window plus that window's own outcome, all
    /// of which lies inside the training range the caller passed.
    #[must_use]
    pub fn calibrate(
        &self,
        q: &Quantizer,
        cols: &[Vec<f64>],
        start: usize,
        end: usize,
        horizon: usize,
        stride: usize,
        opt: &Sampling,
    ) -> Calib {
        let mut num = vec![vec![0.0f64; self.dims]; horizon];
        let mut den = vec![vec![0.0f64; self.dims]; horizon];
        let lo = start.max(self.hist + 1);
        let mut o = lo;
        while o + horizon <= end {
            let f = self.rollout(q, cols, o, horizon, opt, opt.seed);
            for h in 0..horizon {
                for v in 0..self.dims {
                    let anchor = cols[v][o - 1];
                    let p = f.steps[h][v] - anchor;
                    let a = cols[v][o + h] - anchor;
                    num[h][v] += a * p;
                    den[h][v] += p * p;
                }
            }
            o += stride.max(1);
        }
        Calib {
            gain: (0..horizon)
                .map(|h| {
                    (0..self.dims)
                        .map(|v| {
                            if den[h][v] > 1e-300 {
                                num[h][v] / den[h][v]
                            } else {
                                0.0
                            }
                        })
                        .collect()
                })
                .collect(),
        }
    }

    /// One autoregressive rollout of `horizon` steps from the observed prefix `cols[..upto]`,
    /// in normalized units.
    ///
    /// `O(slots · order)` per step and no KV cache: the context is a fixed-width rolling hash, so
    /// step 500 of a rollout costs exactly what step 1 did.
    ///
    /// # Panics
    /// Panics if `upto` does not leave `hist` timesteps of context.
    #[must_use]
    pub fn rollout(
        &self,
        q: &Quantizer,
        cols: &[Vec<f64>],
        upto: usize,
        horizon: usize,
        opt: &Sampling,
        seed: u64,
    ) -> Forecast {
        let toks = q.encode(cols);
        self.rollout_tokens(q, &toks, cols, upto, horizon, opt, seed)
    }

    /// [`Self::rollout`] over an already-encoded series — the O(1)-per-origin path. A caller that
    /// rolls many origins from one series (walk-forward) encodes once and reads the tokens here;
    /// `cols` is only ever indexed at `upto - 1` inside the rollout (the Delta-reconstruction
    /// anchor), never scanned.
    ///
    /// # Panics
    /// Panics if `upto` does not leave `hist` timesteps of context.
    #[must_use]
    pub fn rollout_tokens(
        &self,
        q: &Quantizer,
        toks: &Tokens,
        cols: &[Vec<f64>],
        upto: usize,
        horizon: usize,
        opt: &Sampling,
        seed: u64,
    ) -> Forecast {
        assert!(
            upto > self.hist,
            "need {} timesteps of context, got {upto}",
            self.hist
        );
        let mut rng = Rng(seed ^ 0x9E37_79B9_7F4A_7C15);

        // the rolling window of the last `hist` timesteps' complete slots
        let mut window: Vec<u32> = Vec::with_capacity(self.hist * self.slots);
        for p in upto - self.hist..upto {
            let step = toks.step(p);
            for (s, &c) in step.iter().enumerate() {
                window.push(self.tok(s, c));
            }
        }

        let mut prev: Vec<f64> = (0..self.dims).map(|v| cols[v][upto - 1]).collect();
        let mut out = vec![0.0; self.dims];
        let mut step_codes = vec![0u32; self.slots];
        let mut steps = Vec::with_capacity(horizon);

        let mut slot_val = vec![0.0f64; self.slots];
        for _ in 0..horizon {
            let mut ctx = window.clone();
            for s in 0..self.slots {
                let p = self.readers[s].dist(&ctx);
                let code = draw(&p, opt, &mut rng);
                step_codes[s] = code;
                if opt.mean {
                    // the MSE-optimal point estimate: Σ_c P(c)·level(c), renormalized because the
                    // Kneser-Ney read sums to ~1 rather than exactly 1
                    let tot: f64 = p.iter().sum::<f64>().max(1e-300);
                    slot_val[s] = p
                        .iter()
                        .enumerate()
                        .map(|(j, &pj)| pj * q.slot_level(s, j as u32))
                        .sum::<f64>()
                        / tot;
                }
                ctx.push(self.tok(s, code));
            }
            for v in 0..self.dims {
                let x = if opt.mean {
                    slot_val[v] + slot_val[self.dims + v]
                } else {
                    q.decode_value(v, step_codes[v], step_codes[self.dims + v])
                };
                out[v] = match q.coding {
                    crate::cast::Coding::Delta => prev[v] + x,
                    crate::cast::Coding::Level => x,
                };
            }
            steps.push(out.clone());
            prev.copy_from_slice(&out);
            // slide the window forward by one timestep
            window.drain(..self.slots);
            for (s, &c) in step_codes.iter().enumerate() {
                window.push(self.tok(s, c));
            }
        }
        Forecast { steps }
    }

    /// [`rollout`](Self::rollout) with **known calendar covariates** for the forecast horizon.
    ///
    /// `stamps` must cover `[0, upto + horizon)`: the future entries are exactly WindFM's
    /// `y_stamp`, the timestamps of the bars being predicted, which are known in advance for any
    /// real forecast.
    ///
    /// # Panics
    /// Panics if `upto` does not leave `hist` timesteps of context.
    #[must_use]
    pub fn rollout_stamped(
        &self,
        q: &Quantizer,
        cols: &[Vec<f64>],
        stamps: &[Vec<u32>],
        upto: usize,
        horizon: usize,
        opt: &Sampling,
        seed: u64,
    ) -> Forecast {
        assert!(
            upto > self.hist,
            "need {} timesteps of context, got {upto}",
            self.hist
        );
        let toks = q.encode(cols);
        let mut rng = Rng(seed ^ 0x9E37_79B9_7F4A_7C15);

        let mut window: Vec<u32> = Vec::with_capacity(self.hist * self.slots);
        for p in upto - self.hist..upto {
            for (s, &c) in toks.step(p).iter().enumerate() {
                window.push(self.tok(s, c));
            }
        }
        let mut prev: Vec<f64> = (0..self.dims).map(|v| cols[v][upto - 1]).collect();
        let mut out = vec![0.0; self.dims];
        let mut step_codes = vec![0u32; self.slots];
        let mut slot_val = vec![0.0f64; self.slots];
        let mut steps = Vec::with_capacity(horizon);

        for h in 0..horizon {
            let mut ctx = window.clone();
            if let Some(fields) = stamps.get(upto + h) {
                for (i, &v) in fields.iter().enumerate() {
                    ctx.push(self.stamp_tok(i, v));
                }
            }
            for s in 0..self.slots {
                let p = self.readers[s].dist(&ctx);
                let code = draw(&p, opt, &mut rng);
                step_codes[s] = code;
                if opt.mean {
                    let tot: f64 = p.iter().sum::<f64>().max(1e-300);
                    slot_val[s] = p
                        .iter()
                        .enumerate()
                        .map(|(j, &pj)| pj * q.slot_level(s, j as u32))
                        .sum::<f64>()
                        / tot;
                }
                ctx.push(self.tok(s, code));
            }
            for v in 0..self.dims {
                let x = if opt.mean {
                    slot_val[v] + slot_val[self.dims + v]
                } else {
                    q.decode_value(v, step_codes[v], step_codes[self.dims + v])
                };
                out[v] = match q.coding {
                    crate::cast::Coding::Delta => prev[v] + x,
                    crate::cast::Coding::Level => x,
                };
            }
            steps.push(out.clone());
            prev.copy_from_slice(&out);
            window.drain(..self.slots);
            for (s, &c) in step_codes.iter().enumerate() {
                window.push(self.tok(s, c));
            }
        }
        Forecast { steps }
    }

    /// `opt.count` independent rollouts of [`rollout_stamped`](Self::rollout_stamped), averaged.
    #[must_use]
    pub fn forecast_stamped(
        &self,
        q: &Quantizer,
        cols: &[Vec<f64>],
        stamps: &[Vec<u32>],
        upto: usize,
        horizon: usize,
        opt: &Sampling,
    ) -> Forecast {
        let n = opt.count.max(1);
        let mut acc = vec![vec![0.0f64; self.dims]; horizon];
        for i in 0..n {
            let f = self.rollout_stamped(
                q,
                cols,
                stamps,
                upto,
                horizon,
                opt,
                opt.seed.wrapping_add(i as u64),
            );
            for (a, s) in acc.iter_mut().zip(&f.steps) {
                for (x, y) in a.iter_mut().zip(s) {
                    *x += *y;
                }
            }
        }
        for a in &mut acc {
            for x in a.iter_mut() {
                *x /= n as f64;
            }
        }
        Forecast { steps: acc }
    }

    /// The un-averaged stamped ensemble — what CRPS needs.
    #[must_use]
    pub fn ensemble_stamped(
        &self,
        q: &Quantizer,
        cols: &[Vec<f64>],
        stamps: &[Vec<u32>],
        upto: usize,
        horizon: usize,
        opt: &Sampling,
    ) -> Vec<Forecast> {
        (0..opt.count.max(1))
            .map(|i| {
                self.rollout_stamped(
                    q,
                    cols,
                    stamps,
                    upto,
                    horizon,
                    opt,
                    opt.seed.wrapping_add(i as u64),
                )
            })
            .collect()
    }

    /// `opt.count` independent rollouts, averaged — the reference implementation's `sample_count`
    /// path (`preds = np.mean(preds, axis=1)`).
    #[must_use]
    pub fn forecast(
        &self,
        q: &Quantizer,
        cols: &[Vec<f64>],
        upto: usize,
        horizon: usize,
        opt: &Sampling,
    ) -> Forecast {
        let n = opt.count.max(1);
        let mut acc = vec![vec![0.0f64; self.dims]; horizon];
        for i in 0..n {
            let f = self.rollout(q, cols, upto, horizon, opt, opt.seed.wrapping_add(i as u64));
            for (a, s) in acc.iter_mut().zip(&f.steps) {
                for (x, y) in a.iter_mut().zip(s) {
                    *x += *y;
                }
            }
        }
        for a in &mut acc {
            for x in a.iter_mut() {
                *x /= n as f64;
            }
        }
        Forecast { steps: acc }
    }

    /// The full ensemble, un-averaged — what a probabilistic forecast (quantiles, CRPS) needs.
    #[must_use]
    pub fn ensemble(
        &self,
        q: &Quantizer,
        cols: &[Vec<f64>],
        upto: usize,
        horizon: usize,
        opt: &Sampling,
    ) -> Vec<Forecast> {
        (0..opt.count.max(1))
            .map(|i| self.rollout(q, cols, upto, horizon, opt, opt.seed.wrapping_add(i as u64)))
            .collect()
    }

    /// Average held-out bits per emitted token over `[start, end)` — the model's own likelihood
    /// score, summed across slots and normalized by slot count.
    #[must_use]
    pub fn bits_per_token(
        &self,
        q: &Quantizer,
        cols: &[Vec<f64>],
        start: usize,
        end: usize,
    ) -> f64 {
        let toks = q.encode(cols);
        let mut bits = 0.0;
        let mut n = 0usize;
        let mut ctx: Vec<u32> = Vec::with_capacity((self.hist + 1) * self.slots);
        for t in start.max(self.hist)..end {
            ctx.clear();
            for p in t - self.hist..t {
                let step = toks.step(p);
                for (s, &c) in step.iter().enumerate() {
                    ctx.push(self.tok(s, c));
                }
            }
            let step = toks.step(t);
            for s in 0..self.slots {
                bits += -self.readers[s].prob(&ctx, step[s]).max(1e-30).log2();
                n += 1;
                ctx.push(self.tok(s, step[s]));
            }
        }
        bits / n.max(1) as f64
    }
}

/// Draw a code from a Kneser–Ney distribution under `opt`.
fn draw(p: &[f64], opt: &Sampling, rng: &mut Rng) -> u32 {
    if opt.top_k == 1 {
        // greedy: the argmax, matching `top_k=1` in the reference sampler
        let mut bj = 0usize;
        for (j, &x) in p.iter().enumerate() {
            if x > p[bj] {
                bj = j;
            }
        }
        return bj as u32;
    }
    // rank by probability, keep top_k, re-weight by temperature, then sample
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_unstable_by(|&a, &b| p[b].total_cmp(&p[a]));
    let k = opt.top_k.min(idx.len());
    let inv_t = 1.0 / opt.temperature.max(1e-6);
    let w: Vec<f64> = idx[..k]
        .iter()
        .map(|&j| p[j].max(1e-300).powf(inv_t))
        .collect();
    let tot: f64 = w.iter().sum();
    let mut u = rng.f64() * tot;
    for (i, &wi) in w.iter().enumerate() {
        u -= wi;
        if u <= 0.0 {
            return idx[i] as u32;
        }
    }
    idx[k - 1] as u32
}

/// SplitMix64 — a seeded generator, so every sampled number in the papers is reproducible without
/// pulling a dependency in for four lines of arithmetic.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast::Coding;

    fn series(n: usize) -> Vec<Vec<f64>> {
        vec![
            (0..n).map(|i| (i as f64 * 0.05).sin()).collect(),
            (0..n).map(|i| (i as f64 * 0.05).cos()).collect(),
        ]
    }

    /// The group over ℤ: two disjoint shards merge to exactly the union fold, and unfold reverts it
    /// exactly. This is the property a gradient-trained forecaster cannot offer.
    #[test]
    fn merge_and_unfold_are_exact() {
        let cols = series(600);
        let q = Quantizer::fit(&cols, 16, 4, 10, Coding::Delta);
        let toks = q.encode(&cols);

        let mut full = CastFold::new(&q, 2);
        full.fold_tokens(&toks, 2, toks.n);

        let half = toks.n / 2;
        let (mut a, mut b) = (CastFold::new(&q, 2), CastFold::new(&q, 2));
        a.fold_tokens(&toks, 2, half);
        b.fold_tokens(&toks, half, toks.n);

        let mut m = CastFold::new(&q, 2);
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

    /// **The corpus-scale guarantee**: sites folded independently and merged land exactly the model
    /// a single sequential fold produces, for any sharding.
    ///
    /// This is what `windcast` relies on to fold 48 sites across 16 cores, and it is what the
    /// escalating fold silently broke — see [`escalating_fold_is_not_order_free`].
    #[test]
    fn sharded_fold_merges_exactly() {
        let cols = series(900);
        let stamps: Vec<Vec<u32>> = (0..900)
            .map(|t| vec![(t % 12) as u32, (t % 24) as u32])
            .collect();
        let q = Quantizer::fit(&cols, 16, 4, 10, Coding::Delta);

        let mut whole = CastFold::with_order(&q, 2, 6);
        whole.fold_stamped(&q, &cols, &stamps);

        // three disjoint "sites", each folded from scratch, then merged in an arbitrary order
        let mut shards: Vec<CastFold> = Vec::new();
        for c in 0..3 {
            let (lo, hi) = (c * 300, (c + 1) * 300);
            let part: Vec<Vec<f64>> = cols.iter().map(|v| v[lo..hi].to_vec()).collect();
            let mut m = CastFold::with_order(&q, 2, 6);
            m.fold_stamped(&q, &part, &stamps[lo..hi]);
            shards.push(m);
        }
        let mut a = CastFold::with_order(&q, 2, 6);
        let mut b = CastFold::with_order(&q, 2, 6);
        for (i, s) in shards.iter().enumerate() {
            a.merge(s);
            b.merge(&shards[2 - i]); // reverse order: the merge must not care
        }
        assert_eq!(a.signature(), b.signature(), "merge must be order-free");

        // The union of the three parts is not the whole series (contexts do not cross the cuts),
        // so compare against the same three parts folded sequentially into ONE model.
        let mut seq = CastFold::with_order(&q, 2, 6);
        for c in 0..3 {
            let (lo, hi) = (c * 300, (c + 1) * 300);
            let part: Vec<Vec<f64>> = cols.iter().map(|v| v[lo..hi].to_vec()).collect();
            seq.fold_stamped(&q, &part, &stamps[lo..hi]);
        }
        assert_eq!(
            a.signature(),
            seq.signature(),
            "sharded+merged must equal sequential, bit-for-bit"
        );
        let _ = whole;
    }

    /// The escalating fold is **not** order-free, and this pins that fact so nobody relies on it.
    ///
    /// It decides whether to extend a context by reading the table's current state, so a shard that
    /// starts empty reaches shallower orders than one folding into a populated table. Measured on
    /// 48 WIND Toolkit sites: 27.8M counts sequential against 19.6M sharded. Use
    /// [`CastFold::with_order`] when exactness matters.
    #[test]
    fn escalating_fold_is_not_order_free() {
        let cols = series(900);
        let stamps: Vec<Vec<u32>> = (0..900)
            .map(|t| vec![(t % 12) as u32, (t % 24) as u32])
            .collect();
        let q = Quantizer::fit(&cols, 16, 4, 10, Coding::Delta);

        let mut seq = CastFold::with_order(&q, 2, 6);
        let mut merged = CastFold::with_order(&q, 2, 6);
        for c in 0..3 {
            let (lo, hi) = (c * 300, (c + 1) * 300);
            let part: Vec<Vec<f64>> = cols.iter().map(|v| v[lo..hi].to_vec()).collect();
            seq.fold_stamped_escalating(&q, &part, &stamps[lo..hi]);
            let mut shard = CastFold::with_order(&q, 2, 6);
            shard.fold_stamped_escalating(&q, &part, &stamps[lo..hi]);
            merged.merge(&shard);
        }
        let (st, mt): (i64, i64) = (
            seq.signature().iter().map(|x| x.0).sum(),
            merged.signature().iter().map(|x| x.0).sum(),
        );
        assert!(
            st > mt,
            "sequential escalation reaches deeper than sharded: {st} vs {mt}"
        );
    }

    /// A rollout produces the requested horizon and stays finite — the sanity floor.
    #[test]
    fn rollout_is_well_formed() {
        let cols = series(800);
        let q = Quantizer::fit(&cols, 24, 6, 10, Coding::Delta);
        let mut m = CastFold::new(&q, 3);
        m.fold(&q, &cols);
        let r = m.reader();
        let f = r.rollout(&q, &cols, 700, 24, &Sampling::default(), 7);
        assert_eq!(f.steps.len(), 24);
        assert!(
            f.steps.iter().flatten().all(|x| x.is_finite()),
            "forecast must be finite"
        );
    }

    /// On a deterministic periodic signal the fold should beat persistence outright — if it cannot
    /// do that, the mechanism is not learning the dynamics at all.
    #[test]
    fn beats_persistence_on_a_periodic_signal() {
        let cols = series(2000);
        let q = Quantizer::fit(&cols, 32, 8, 12, Coding::Delta);
        let mut m = CastFold::new(&q, 3);
        m.fold(&q, &cols);
        let r = m.reader();
        let (upto, h) = (1900, 20);
        let f = r.rollout(&q, &cols, upto, h, &Sampling::default(), 1);
        let mut ours = 0.0;
        let mut persist = 0.0;
        for step in 0..h {
            for v in 0..cols.len() {
                let truth = cols[v][upto + step];
                ours += (f.steps[step][v] - truth).powi(2);
                persist += (cols[v][upto - 1] - truth).powi(2);
            }
        }
        assert!(
            ours < persist,
            "fold {ours} should beat persistence {persist} on a periodic signal"
        );
    }
}
