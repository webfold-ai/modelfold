//! The count face: one ladder level's `(sum, cnt, hist)` columns over the identity
//! address, the method-of-moments `alpha` estimator read off them, and the two probe
//! records. Cut verbatim from the pre-split `phasefold` monolith (`be30a64`).

// Nothing in this file's CODE names a sibling, but its doc comments link to `Read::BuAdditive`,
// `DirectFold::serial_rho_probe` and `CoordMap`, and an intra-doc link resolves in the scope of
// the module it is written in. The glob is what keeps those links resolving where they did.
#[allow(unused_imports)]
use super::*;
use apeiron::map::hashtrinity::Dense;

/// A per-code histogram, plus the `(sum, count)` control, over a flat coordinate-addressed cell
/// array. No hashing: every key is an index, so two runs on the same bytes produce the same table
/// in the same order.
///
/// `hist[i * k + c]` is how many training rows of cell `i` carried code `c`. Being non-negative
/// integers, the histogram is a commutative monoid under `+` with exact subtraction wherever the
/// result stays non-negative — which is what makes [`Table::merge`] and [`Table::unlearn`]
/// bit-exact. The corpus law behind that sentence is named in the section below; it was carried
/// here as prose for the whole of this module's life.
///
/// # Which face of the basis this is — [`Dense`], the identity address function
///
/// This is **not** an exception to apeiron; it is one of its faces. The crate's own header says
/// *"the key is its own address when it can be"*, and `[global, deviation, phase, horizon]` is
/// already linearised to a `usize` before it ever reaches a cell — so the address function here is
/// the **identity**, apeiron's best case, not a case it handles badly. Each column is a
/// [`apeiron::map::hashtrinity::Dense`]: the merge (`+`), the identity an absent cell reads as (`0`), the
/// whole-table monoid merge ([`Dense::fuse`]) and its group inverse ([`Dense::unfuse`]) all come
/// from the proven implementation. No algebra is written in this file.
///
/// That is the point, and it is a correctness point rather than a performance one. [`Table::merge`]
/// and [`Table::unlearn`] *are* the crate's two commercial claims — exactly mergeable, exactly
/// unfoldable — and a hand-written `checked_sub` loop per call site is exactly how a group inverse
/// silently stops being one. `Dense::try_unfuse` also refuses **before** writing, so a rejected
/// unfold cannot leave a half-subtracted table behind, which the hand-rolled loop did.
///
/// # The law those two claims stand on — named, because this module never named it
///
/// * **Proved (riding):** the monoid-and-group law itself is `Substrate/Collapse.lean`'s
///   `streaming_law` — `streaming_exact` (`foldKey c (rest ++ flaw) = foldKey c rest + foldKey c
///   flaw`, the merge) and `streaming_order_free` (any permutation lands the same key), both at
///   `[AddCommMonoid κ]`, plus `streaming_exact_removal` (`foldKey c (rest ++ flaw) − foldKey c
///   flaw = foldKey c rest`, the unlearn), which needs `[AddCommGroup κ]`. Its count-table instance
///   is `MirasCountLM.hebb_comm` / `forget_hebb` / `hebb_forget` over `K → ℤ`, and the accumulator
///   FACE is `HashTrinityCore.merge_BU` (`ℕ, +`, with `count_two`). ⚠ `fusion_is_commutative_monoid`
///   is the nearest explicit monoid-law statement but its object is `fuse` on `ℝ × ℝ`, not this
///   table — `streaming_law` is the one to read.
///   [`Dense::fuse`]/[`Dense::unfuse`] are that algebra, not a re-derivation of it.
/// * **Interpreted (bridge):** that `cnt`/`hist`'s `u32` cells ARE the theorem's `AddCommGroup`.
///   ℕ is a monoid with only PARTIAL subtraction, so `streaming_exact_removal` transports only where
///   the difference stays in the carrier; [`Table::unlearn`] is exactly that side condition made
///   explicit — `Dense::try_unfuse` checks the whole column and refuses rather than clamping.
/// * **Asserted (not proved):** the same law on `sum: Dense<f64>`. f64 `+` is commutative but NOT
///   associative, so `streaming_order_free` does not transport to it. What the code has instead is
///   the weaker, true statement already in [`Table::merge`]'s own doc: the merge is ELEMENTWISE, so
///   no *regrouping* of summands occurs and a fixed pair of tables merges bit-identically — which
///   is not order-freedom over arbitrary fold orders.
///
/// # Why this face and not [`apeiron::map::hashtrinity::CoordMap`] — measured, not assumed
///
/// The obvious objection to the flat array is that `[global, deviation, phase, horizon]` is a
/// cross-product and cross-products are supposed to be mostly empty, so this looks like tens of
/// megabytes per model spent on cells nothing ever touches. **It was measured across all 49
/// exported `.cfseries` configs, and the objection is false exactly where it would have to be
/// true.** `L0` fill on the configs that dominate the benchmark's wall clock:
/// `LOOP_SEATTLE/5T` **90.3%**, `electricity/15T` **72.3%**, `solar/10T` **46.3%**. `L1` is
/// 100.0% on 24 of the 30 published configs and `L2`/`L3` are 100.0% on essentially all of them.
/// The genuinely sparse configs are `car_parts_with_missing` (3.9%), `hospital` (12.2%) and
/// `bizitobs_*` (~30%) — which are drawn from the twenty configs that cost **2.1 s combined**.
/// Fill is anti-correlated with cost: the tables that are big enough to be worth compressing are
/// the ones that are full, because a long history visits nearly every `(global, deviation,
/// phase)` triple and then fills all `H` horizons of each.
///
/// The allocation is not on the hot path either. Allocating and zeroing `L0 + L1` — 77.4 MB on
/// `LOOP_SEATTLE/5T` — is **2.25 ms against a 530 ms `fit`, 0.42%** (`solar/10T` 0.72%,
/// `electricity/15T` 0.65%). `fit` is 5.0 M `(l, h)` rows × 4 levels ≈ 20 M scattered
/// accumulations, and *that* is the 99.6%. A keyed table would make every one of those 20 M
/// increments a probe instead of an index and would cost, not save.
///
/// The footprint arithmetic agrees. `apeiron::map::hashtrinity::CoordMap` is `coords: Box<[u64]>` plus
/// `vals: Box<[MaybeUninit<V>]>` — **8 bytes of coordinate per slot on top of the value**, in a
/// power-of-two array that needs slack. At 90.3% fill, holding `L0`'s 399 K live cells needs
/// ~1.05 M slots against 442 K dense cells: 2.4× more slots, each 8 bytes heavier. On the
/// per-code axis, where the real sparsity is (`hist` is 20.3% non-zero on `LOOP_SEATTLE/5T` and
/// 91% of the bytes), break-even against a 4-byte dense `u32` sits near 25% non-zero once the
/// 12-byte slot and the load factor are paid — so 20.3% is a ~1.1× saving on the config that is
/// half the benchmark, bought by turning `codes()`'s contiguous `&[u32]` slice into `k` probes on
/// the forecast read path. `solar/10T` at 6.8% would win ~2.2×, and it is 5% of the runtime.
///
/// So the flat array stays — as `Dense`, which is the flat array *named as a face of the basis*
/// rather than re-derived here. This note exists so the next reader does not re-derive the
/// `CoordMap` objection from the shape of the key and act on it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Table {
    /// The `Σy` control column. B/U at the identity address; the f64 additions round, and the
    /// merge is elementwise so no *regrouping* of summands can occur (see [`apeiron::map::hashtrinity::dense`]).
    pub(crate) sum: Dense<f64>,
    /// The `n` control column — the count face proper, exact.
    pub(crate) cnt: Dense<u32>,
    /// The per-code histogram, cell `i`'s alphabet occupying the span `[i·k, (i+1)·k)`. Exact.
    pub(crate) hist: Dense<u32>,
    k: usize,
}

impl Table {
    pub(crate) fn new(n: usize, k: usize) -> Table {
        Table {
            sum: Dense::zeros(n),
            cnt: Dense::zeros(n),
            hist: Dense::zeros(n * k),
            k,
        }
    }
    #[inline]
    pub(crate) fn add(&mut self, i: usize, y: f64, c: usize) {
        self.sum.add(i, y);
        self.cnt.add(i, 1);
        self.hist.add(i * self.k + c, 1);
    }
    #[inline]
    pub(crate) fn get(&self, i: usize) -> (f64, u32) {
        (self.sum.get(i), self.cnt.get(i))
    }
    /// Cell `i`'s categorical, as raw counts — the contiguous-range GET, one slice rather than `k`
    /// probes, which is the read only the identity-address face can give.
    #[inline]
    pub(crate) fn codes(&self, i: usize) -> &[u32] {
        self.hist.span(i * self.k, (i + 1) * self.k)
    }
    pub(crate) fn occupied(&self) -> usize {
        self.cnt.iter().filter(|&&c| c > 0).count()
    }
    /// Cell `i`'s **distinct-continuation count** `D = #{c : hist[i·k + c] > 0}` — the NB/dedup
    /// count over the same span [`Table::codes`] returns. This is the statistic Witten–Bell's
    /// interpolation weight is made of, and it is already stored: `hist` is the per-code
    /// histogram, and "how many codes are non-zero" is the idempotent (`∨`) face read off the
    /// B/U face's own table. Nothing had to be added to the fold to make [`Read::BuAdditive`]
    /// zero-parameter.
    #[inline]
    pub(crate) fn distinct(&self, i: usize) -> u32 {
        self.codes(i).iter().filter(|&&c| c > 0).count() as u32
    }
    /// `self ← self + other`, the count fold's monoid merge. Exact on `cnt` and `hist`; f64-rounded
    /// on `sum`. Order-free by construction — [`Dense::fuse`] is elementwise.
    pub(crate) fn merge(&mut self, o: &Table) {
        assert_eq!(self.k, o.k, "Table::merge: different alphabet sizes");
        assert_eq!(
            self.cnt.len(),
            o.cnt.len(),
            "Table::merge: different cell counts"
        );
        self.sum.fuse(&o.sum);
        self.cnt.fuse(&o.cnt);
        self.hist.fuse(&o.hist);
    }
    /// `self ← self − other`, the count fold's group inverse. Exact on `cnt` and `hist`; f64-rounded
    /// on `sum`.
    ///
    /// # Panics
    /// If any count would go negative — that is a caller removing something that was never folded
    /// in, and silently clamping it would fabricate a table. [`Dense::try_unfuse`] checks the whole
    /// column before writing any of it, so a refused unlearn leaves the table untouched.
    pub(crate) fn unlearn(&mut self, o: &Table) {
        assert_eq!(self.k, o.k, "Table::unlearn: different alphabet sizes");
        assert_eq!(
            self.cnt.len(),
            o.cnt.len(),
            "Table::unlearn: different cell counts"
        );
        let cell = self.cnt.try_unfuse(&o.cnt);
        let code = if cell.is_ok() {
            self.hist.try_unfuse(&o.hist)
        } else {
            Ok(())
        };
        assert!(
            cell.is_ok(),
            "Table::unlearn: cell count would go negative — nothing to remove (cell {})",
            cell.unwrap_err()
        );
        assert!(
            code.is_ok(),
            "Table::unlearn: code count would go negative — nothing to remove (slot {})",
            code.unwrap_err()
        );
        self.sum.unfuse(&o.sum);
    }
}

/// `α_l = σ̂²/τ̂_l²` for one level — the whole of [`Read::SignalRatio`], and the only arithmetic in
/// this module that asks *whether a level's key says anything* rather than *how much data it has*.
///
/// One-way random-effects method of moments over the level's occupied cells, with the folded rows
/// `N = pcnt`, their sum `psum` and their sum of squares `psq`:
///
/// ```text
///   B     = Σ_i sum_i²/n_i                    the between-cell sum of squares, uncentred
///   SSW   = Σ y² − B                          within cells      (N − K dof)
///   SSB   = B − (Σ y)²/N                      between cells     (K − 1 dof)
///   σ̂²    = SSW/(N − K)                       residual mean square
///   n₀    = (N − Σ n_i²/N)/(K − 1)            ANOVA effective cell size
///   τ̂²    = (SSB/(K − 1) − σ̂²)/n₀             the variance component
/// ```
///
/// **No free parameter appears above.** Every symbol is a count or a moment of the folded targets,
/// and the estimator is the standard one; the only decision is the edge of the parameter space.
///
/// Returns `∞` — meaning "skip this level, it knows nothing" — in exactly the cases where the
/// question has no answer or the answer is the null:
///  * no rows folded, or fewer than two occupied cells: there is no between-cell scatter to read;
///  * `N ≤ K`: one observation per cell on average, so `σ̂²` has no degrees of freedom and *no*
///    amount of scatter could be distinguished from noise. Trusting the cells here is precisely
///    the failure this read exists to stop, so the conservative branch is the correct one;
///  * `τ̂² ≤ 0`: the cells scatter no further apart than sampling noise alone predicts. **This is
///    the null, reached exactly, with no threshold.**
///
/// `σ̂² = 0` with `τ̂² > 0` returns `0.0`, i.e. `w = 1`: a level whose cells are internally exact
/// and mutually distinct is the noiseless positive control and is trusted outright.
///
/// # What "the null, reached exactly, with no threshold" is worth
///
/// * **Proved (native):** the NO-THRESHOLD half, by reading [`moment_alpha`]: the only comparisons
///   are `k < 2`, `pcnt <= k` and `!(tau2 > 0.0)` — a boundary of the parameter space and two
///   degrees-of-freedom conditions. No constant is compared against, so there is no cut to tune and
///   none to drift. Nothing pins this but the function body, which is short enough to be read —
///   there is no test asserting it, and a constant added later would break the claim silently.
/// * **Asserted (not proved):** that `τ̂² ≤ 0` IS "the null" — i.e. that a non-positive
///   method-of-moments variance component means the level's key carries no signal, and that
///   returning `∞` (weight 0) is therefore the correct action rather than merely the conservative
///   one. That is the standard reading of a one-way random-effects decomposition and it is not a
///   theorem in any of the four corpora: `HashTrinityCore`'s `blup_is_countWeight` /
///   `optimal_weight_is_countWeight` are the nearest law and both carry `hτ : 0 < τ2`, so they say
///   nothing at the edge this branch exists for. **Do not read that gap as a defect** — the
///   conservative branch is chosen deliberately (see the `N ≤ K` bullet); it is unproved, not wrong.
///
/// Reads `sum` and `cnt` only. The code histogram is never touched, so the emission under this
/// read is invariant to `n_codes` — the property commit `e9e6687` records `Read::BuAdditive`
/// breaking, and the reason that read was refused.
pub(crate) fn level_alpha(t: &Table, psq: f64, psum: f64, pcnt: u64) -> f64 {
    let mut b = 0.0f64; // Σ_i sum_i²/n_i
    let mut sn2 = 0.0f64; // Σ_i n_i²
    let mut k = 0u64;
    for i in 0..t.cnt.len() {
        let c = t.cnt.get(i);
        if c == 0 {
            continue;
        }
        let cf = f64::from(c);
        let s = t.sum.get(i);
        b += s * s / cf;
        sn2 += cf * cf;
        k += 1;
    }
    moment_alpha(b, sn2, k, psq, psum, pcnt)
}

/// The method-of-moments core of [`level_alpha`], taken on the three sufficient statistics of an
/// arbitrary grouping: `b = Σ_i sum_i²/n_i`, `sn2 = Σ_i n_i²`, `k` occupied groups.
///
/// Shared verbatim with [`relevance_order`], so the per-axis score and the per-level `α` are the
/// same estimator and cannot drift apart.
pub(crate) fn moment_alpha(b: f64, sn2: f64, k: u64, psq: f64, psum: f64, pcnt: u64) -> f64 {
    let nn = pcnt as f64;
    if k < 2 || pcnt <= k {
        return f64::INFINITY;
    }
    let kf = k as f64;
    // Both are sums of squares and are non-negative in exact arithmetic; the clamp is against f64
    // cancellation on a level whose cells are all but identical, not a tuning choice.
    let ssw = (psq - b).max(0.0);
    let ssb = (b - psum * psum / nn).max(0.0);
    let sigma2 = ssw / (nn - kf);
    let n0 = (nn - sn2 / nn) / (kf - 1.0);
    let tau2 = (ssb / (kf - 1.0) - sigma2) / n0;
    if !(tau2 > 0.0) || !tau2.is_finite() {
        return f64::INFINITY;
    }
    sigma2 / tau2
}

/// What [`DirectFold::clustered_icc_probe`] measured, `[L0, L1, L2, L3]`. L0 has no children, so
/// its entries are the identity. See this module's CLUSTERED `n_eff` pre-registration.
#[derive(Debug, Clone, Copy, PartialEq)]
#[doc(hidden)]
pub struct ClusterIcc {
    /// The CHILD level's intra-class correlation `1/(1+α_child)`. `0` is the null: the child level
    /// explains nothing, so there is no clustering to discount.
    pub rho: [f64; 4],
    /// Mass-weighted mean number of OCCUPIED child cells per occupied parent cell.
    pub c_bar: [f64; 4],
    /// Mass-weighted `n_eff/n` — the realised deflation.
    pub phi: [f64; 4],
    /// The asymptotic weight ceiling `1/(1 + αρ/C̄)`. **Clause C1's number.**
    pub ceil: [f64; 4],
}

/// What [`DirectFold::serial_rho_probe`] measured: the within-cell serial correlation of one
/// series' L0 cells and the effective-sample-size deflations it implies. See this module's `n_eff`
/// pre-registration; `phi_k1` is the registered rule and `phi_ar1` the generous bound.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[doc(hidden)]
pub struct SerialRho {
    /// Pooled mass-weighted within-cell lag-1 autocorrelation, in cell order.
    pub rho: f64,
    /// `n_eff/n` under the general summed form truncated at `K = 1`. **The registered rule.**
    pub phi_k1: f64,
    /// `n_eff/n` under the AR(1) closed form `(1−ρ)/(1+ρ)`. The generous bound.
    pub phi_ar1: f64,
    /// Mean occupancy of the cells that carried a readable pair.
    pub n_bar: f64,
    /// How many L0 cells carried a readable pair.
    pub cells: u64,
    /// Quartiles of the PER-CELL `ρ̂`, clause K1b's escape hatch.
    pub rho_q25: f64,
    /// Median of the per-cell `ρ̂`.
    pub rho_med: f64,
    /// Upper quartile of the per-cell `ρ̂`.
    pub rho_q75: f64,
}
