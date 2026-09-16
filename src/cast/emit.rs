//! `emit` — conditional-mean emission over a [`modelfold::countlm::Reader`] distribution.
//!
//! # Why this module exists
//!
//! The original castfold reimplemented its own count table with **no backoff**. On a context it
//! had seen once it emitted that one observation as if it were certain, and on a context it had
//! never seen it emitted whatever its unsmoothed cell happened to hold. The measured consequence
//! (`research/drafts/kronos-vs-countfold/claims.md`, K9–K11) was that it lost to a naive   CITATION-EXEMPT: Clay's `research/` drafts, a tree outside `fold`
//! persistence baseline on 65–76% of windows.
//!
//! The rebuild does not fix this with a patch. It fixes it by *not owning the counting*:
//! [`modelfold::countlm::Reader::dist`] is a modified Kneser–Ney read whose discounts come from
//! the table's own count-of-counts, so a sparse context is already shrunk toward the model's
//! unconditional distribution before this module sees it. Everything here is a **linear
//! functional of that distribution**. If the distribution says "I don't know", the conditional
//! mean says "the unconditional mean" — structurally, with no threshold and no tuned constant.
//!
//! This module therefore contains no counting, no smoothing, and no state.
//!
//! # The two emissions
//!
//! * [`conditional_mean`] — `Σ_c P(c)·level(c)`, the L2-optimal point emission.
//! * [`mode`] — `level(argmax_c P(c))`, the L0-optimal one, kept for comparison.
//!
//! They differ whenever the distribution is not a point mass, and they differ *most* exactly
//! where the original failed: the mode of a backed-off distribution is still a single concrete
//! level (an extreme), while its mean is the unconditional mean (a shrug).
//!
//! To *see* when that is happening, use [`emission_backoff_mass`] — the exact weight the emission
//! places on the unconditional mean. [`Shrinkage`] carries the wider 256-code picture; read its
//! caveat before thresholding on [`Shrinkage::backoff_mass`] instead.
//!
//! # The CountLM integration contract (verified against `modelfold/src/countlm.rs`)
//!
//! Wave 2 wires the pipeline; these are the facts it may rely on, each read out of the source.
//!
//! **Construction / training**
//! * `CountLM::new(order)` — `order` is asserted into `1..=64`. Contexts of `order <= 8` are
//!   packed **losslessly** (`pack` is a bijection into a `u64`); above 8 the pack is an FNV hash
//!   of the window, so long lanes are exact-match-or-back-off.
//! * `CountLM::with_capacity(order, bytes)` — presized; note it uses `CANON_IDENTITY`.
//! * `CountLM::with_canon(order, canon)` — `[u8; 256]` byte canonicaliser folded into the key.
//!   Not used by castfold: our symbols are quantiser codes, and merging two codes would merge two
//!   distinct reconstruction levels.
//! * `fold(&mut self, bytes)` / `fold_range(&mut self, bytes, start, end)` — one pass, counts
//!   every order `1..=order`. **`fold_range` starts at `max(start, 1)`**: the byte at index 0 is
//!   never a label, so an `n`-byte buffer contributes `n-1` observations, not `n`.
//! * `merge(&mut self, &CountLM)` / `unfold(&mut self, &CountLM)` — integer add / subtract over
//!   the shared key space. Both assert equal `order`.
//!
//! **Reading**
//! * `reader(&self) -> Reader` — one regrouping pass; the `Reader` is a frozen snapshot and does
//!   **not** borrow the `CountLM`, so the model may be mutated afterwards without invalidating it.
//! * `Reader::dist(&self, ctx) -> [f64; 256]` — `ctx` is the *trailing* context. It sums to 1.0
//!   to floating-point tolerance (each `kn_refine` scales the running vector by `γ` and adds back
//!   exactly `1-γ`), and **every entry is strictly positive** (the floor is `(uni[j]+1)/(tot+256)`,
//!   so no code ever has zero probability). Both facts are load-bearing here: the first makes
//!   [`conditional_mean`] a true expectation, the second makes [`Shrinkage`] well-defined.
//! * **`ctx` length changes which lane fires, and this is the sharpest footgun in the API.**
//!   With `k = min(order, 8)`: contexts of length `< k` only reach the *continuation* lanes
//!   (`cont`, which count distinct preceding contexts — Kneser–Ney continuation counts, not
//!   occurrence counts), while the raw occurrence lane at order `k` fires only when
//!   `ctx.len() >= k`. **Always pass at least `order` bytes** or you are reading a different
//!   statistic than you think. `dist(&[])` fires no lane at all and returns the floor exactly —
//!   which is what [`unconditional`] exploits.
//! * `Reader::argmax(&self, ctx) -> u8` — argmax over all 256 codes, ties resolved to the
//!   **highest** code (`(0..256).max_by(total_cmp)` returns the last maximal element).
//!   [`mode`] matches this tie rule deliberately.
//! * `Reader::bits_per_byte(&self, bytes) -> f64` — mean `-log2 P`, renormalised per step,
//!   skipping index 0.
//! * `signature(&self) -> (i64, usize)` — `(total count, non-zero entries)`; entries at exactly
//!   zero are filtered out of *both* components.
//!
//! **Two measured facts wave 2 must know about** — one a live caveat, one a retraction of a caveat
//! this module used to state. Both are pinned in `tests/emit_test.rs`.   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
//!
//! *1. The discounts can collapse to zero on well-populated lanes — `POSITION.md` gate B4, and it   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
//! is now repairable behind a flag.* `kn_discounts` implements Chen–Goodman, whose estimate
//! `D_c = c - (c+1)·Y·N_{c+1}/N_c` is only a discount while it stays inside `(0, c)`. When it does
//! not, the shipped build clamps it to `0.0`, and a lane whose entries all have count `>= 3` then
//! gets `γ = 0` — no backoff at all, an unsmoothed maximum-likelihood read. Measured on a synthetic
//! corpus with `N1=56094 N2=2229 N3=678 N4=1002`: raw `d3 = -2.476`, clamped to `0`, and
//! `backoff_mass` at a populated context is exactly `0.0`.
//!
//! **Three corrections to the way this was previously written here, all measured on real
//! GIFT-Eval histories** (`examples/bench_codes.rs`, 197 series sampled across the 30 published   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
//! configs):
//!
//! * *The trigger is not `N4 > N3`.* `D_3 <= 0 ⟺ N4/N3 >= 3/(4Y)`, and `Y` runs to `0.997` on this
//!   crate's data, so `N4 > ¾·N3` is already enough. Three of the collapses measured have
//!   `N4 == N3` exactly (`M_DENSE/D` `5019,7,1,1`; `SZ_TAXI/H` `4997,16,4,4`; `hospital`
//!   `511,7,1,1`) — a *decreasing* count-of-counts, just not decreasing fast enough. "Not
//!   decreasing" understates the condition.
//! * *It is not only `d3`.* `d2` collapses by the same rule at `N3/N2 >= 2/(3Y)`, measured on
//!   `covid_deaths` (`101,7,16,14` → `d2 = -4.02`) and `restaurant` (`142,8,9,22`), where **both**
//!   `d2` and `d3` clamp to zero and only `d1` survives.
//! * *It is real, not a fixture artefact, and it is rare.* 10 of 197 sampled series collapse,
//!   spread over 6 of the 30 configs.
//!
//! `CASTFOLD_KN_CLAMP_FIX=1` (default **off**) replaces the lower clamp with the lower-order
//! fallback the same function already applies when a bucket has no data at all — the derivation,
//! the admissible range, why zero specifically is the wrong repair, and what KenLM and SRILM do
//! instead are in [`modelfold::countlm::kn_discounts_cg`]'s docstring. `D_1 = Y ∈ (0,1)`
//! identically, so the fallback chain always terminates strictly positive and `γ > 0` is guaranteed
//! on **every** populated lane. Measured under the flag: 0 of 197 series collapse, and the largest
//! emission move the repair produces is `0.456` in MASE units. `CountLM::reader_with(bool)` builds
//! either arm from one set of counts, which is how that A/B was run inside one process.
//!
//! **The flag does not reach a single published castfold number, and this is the part worth
//! stating loudly.** `POSITION.md` argues *"Fix B4 and C4/C5 likely move together"*. C4's three   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
//! catastrophic configs are [`crate::cast::phasefold::DirectFold`] numbers, and `phasefold` imports no
//! `modelfold`, owns no `CountLM`, and computes no discount — its backoff is `w = n/(n+α)` with a
//! fixed `α`. `kn_discounts` reaches only this module (via [`crate::cast::ngram::CastFold`]) and
//! [`crate::cast::knfold`]. So B4 → C4/C5 is structurally false, and repairing B4 changes nothing on the
//! 30-config benchmark by construction rather than by accident.
//!
//! With the flag **off** — the default, and what every committed number is measured under — the old
//! advice still stands verbatim: the collapse is survivable, a *sparse* lane contains count-1
//! entries so its `γ >= d1·N1/tot > 0` and it stays smoothed (measured `0.86` on a seen-once
//! context in the same model), and sparse contexts are the ones the original castfold got wrong.
//! Do not assume `backoff_mass > 0` on a populated context, and do not read `backoff_mass == 0` as
//! a bug.
//!
//! *2. `merge` then `unfold` restores the `Reader` exactly — as of the `reader()` residue fix.*
//! `Table::add` is the ℤ-group operation, so it keeps a key whose running total has returned to
//! zero: `merge(B); unfold(B)` leaves a **residue**, one zero-count entry for every key `B`
//! contributed that the model did not already have. `reader()` now skips those (`if c <= 0 {
//! continue; }`), so the freeze is a function of the observed multiset alone and **unlearning is
//! exact in the counts *and* in the read** — every `dist`, the Kneser–Ney floor, and held-out
//! bits/byte come back bit-identical, not merely close. Measured in
//! `tests/emit_test.rs::merge_then_unfold_restores_the_reader_exactly`: the merge moves the probe
//! distributions by `8.677e-1`, the floor by `1.411e-2` and held-out bits/byte from `1.588447` to
//! `1.899854`; after the unfold all three diffs are exactly `0.0`, with 78 residue keys sitting in
//! the table at count `0`. This retracts the previous advice in this module ("rebuild
//! the `CountLM` rather than unfolding it"), which was written against the pre-fix behaviour and is
//! no longer true.
//!
//! Two caveats survive the fix. `signature()` filters on `c != 0` while `reader()` filters on
//! `c <= 0`, so after an *over*-unfold (subtracting more than was ever folded, which yields
//! negative counts) the two disagree: the signature moves while the read does not. And
//! `signature()`'s own docstring — "two models are count-identical iff their signatures match" —
//! therefore no longer implies read-identity in the presence of negative counts. `castfold` itself
//! never calls `merge`/`unfold`, so neither can affect a castfold number.

use crate::countlm::Reader;

/// The floor / unconditional distribution of a [`Reader`]: `dist` with an empty context.
///
/// This is exact, not an approximation. `Reader::dist` initialises its running vector to the
/// unigram floor and then refines it once per lane that resolves; with `ctx.len() == 0` every
/// lane guard (`o <= n`, `kn <= n`) fails, so the floor is returned untouched. It is the
/// Kneser–Ney *continuation* unigram — `(distinct-contexts-preceding-j + 1) / (total + 256)` —
/// i.e. the model's honest "I know nothing about where I am" answer.
#[must_use]
pub fn unconditional(reader: &Reader) -> [f64; 256] {
    reader.dist(&[])
}

/// The valid mass of `dist` over the quantiser's alphabet — `Σ_{c < levels.len()} P(c)`.
///
/// Clamped to `levels.len() <= 256`.
#[must_use]
pub fn alphabet_mass(dist: &[f64; 256], levels: &[f64]) -> f64 {
    dist[..levels.len().min(256)].iter().sum()
}

/// **The emission.** `E[level | ctx] = Σ_c P(c)·level(c)`, renormalised over the quantiser's
/// alphabet.
///
/// This is the L2-optimal point forecast under `dist`, and the whole reason the module exists: it
/// is a *linear* functional of the distribution, so whatever shrinkage Kneser–Ney applied to the
/// distribution is inherited by the emitted number with no further machinery. A context backed off
/// all the way to the floor emits [`unconditional`]'s mean, not a confident level.
///
/// # Handling `levels.len() < 256`
///
/// The quantiser produces `K <= 256` reconstruction levels, so codes `>= K` **decode to nothing**
/// — they are outside the alphabet, not merely improbable. `dist` nevertheless assigns them
/// strictly positive mass, because the Kneser–Ney floor gives every one of the 256 bytes at least
/// `1/(total+256)`. With `K = 64` and a short series that leaked mass is not negligible.
///
/// This function **renormalises over the valid prefix**, returning `E[level | code < K]`, rather
/// than dropping the mass and returning an unnormalised dot product. Justification: dropping it
/// silently biases every emission toward zero by a factor of the alphabet mass — a systematic
/// shrink toward level 0, which for delta-coded series means a systematic bias toward "no change",
/// and that is exactly the baseline we are trying to honestly beat. Conditioning on the alphabet
/// is the only choice that leaves the emission an expectation of something.
///
/// # Degenerate inputs
///
/// * `levels` empty → `0.0`.
/// * valid mass `<= 0` (unreachable through a real `Reader`, whose floor is strictly positive, but
///   reachable if a caller synthesises a `dist`) → the unweighted arithmetic mean of `levels`,
///   the maximally agnostic emission. Never `NaN`: a `NaN` here would silently poison a downstream
///   MSE/MASE aggregate.
#[must_use]
pub fn conditional_mean(dist: &[f64; 256], levels: &[f64]) -> f64 {
    let k = levels.len().min(256);
    if k == 0 {
        return 0.0;
    }
    let mut mass = 0.0;
    let mut acc = 0.0;
    for c in 0..k {
        mass += dist[c];
        acc += dist[c] * levels[c];
    }
    if mass > 0.0 {
        acc / mass
    } else {
        levels[..k].iter().sum::<f64>() / k as f64
    }
}

/// `Var[level | ctx]` over the same renormalised alphabet — the spread of the emission.
///
/// **This is not a backoff diagnostic, and it was measured not to be one.** The intuition that an
/// ignorant context produces a wider distribution is false whenever the *confident* conditional is
/// bimodal at the ends of the level range. Measured counterexample (`tests/emit_test.rs`): a   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
/// well-determined context with `P(level 0) = 0.7, P(level 3) = 0.3` has variance `1.89`
/// (`std 1.3746`), while the fully backed-off floor over the same four levels has `std 1.2183` —
/// the *confident* emission is the wider one. Use [`Shrinkage::backoff_mass`] or
/// [`emission_backoff_mass`] to detect backoff; use this only when you genuinely want the spread,
/// e.g. to widen a prediction interval. Returns `0.0` for degenerate inputs.
#[must_use]
pub fn conditional_variance(dist: &[f64; 256], levels: &[f64]) -> f64 {
    let k = levels.len().min(256);
    if k == 0 {
        return 0.0;
    }
    let mu = conditional_mean(dist, levels);
    let mut mass = 0.0;
    let mut acc = 0.0;
    for c in 0..k {
        mass += dist[c];
        acc += dist[c] * (levels[c] - mu) * (levels[c] - mu);
    }
    if mass > 0.0 {
        acc / mass
    } else {
        0.0
    }
}

/// The argmax code within the quantiser's alphabet.
///
/// Ties resolve to the **highest** code, matching `Reader::argmax` (`max_by` returns the last
/// maximal element). Returns `0` for an empty alphabet.
#[must_use]
pub fn mode_code(dist: &[f64; 256], levels: &[f64]) -> usize {
    let k = levels.len().min(256);
    if k == 0 {
        return 0;
    }
    (0..k)
        .max_by(|&a, &b| dist[a].total_cmp(&dist[b]))
        .unwrap_or(0)
}

/// The mode emission — `level(argmax_c P(c))`, the L0-optimal point forecast.
///
/// Kept for comparison, not for use. Its failure mode is the one this rebuild exists to avoid:
/// the mode of a fully backed-off distribution is still a *concrete level*, so a model that knows
/// nothing emits a specific confident number. The mean of the same distribution emits the
/// unconditional mean. Restricted to the valid alphabet for the reasons in [`conditional_mean`];
/// unlike the mean it needs no renormalisation, since scaling does not move an argmax.
#[must_use]
pub fn mode(dist: &[f64; 256], levels: &[f64]) -> f64 {
    let k = levels.len().min(256);
    if k == 0 {
        return 0.0;
    }
    levels[mode_code(dist, levels)]
}

/// How much of an emitted distribution is backoff rather than evidence.
///
/// See [`shrinkage`] for the derivation and what is deliberately *not* reported.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shrinkage {
    /// **The backoff mass `G ∈ (0, 1]`** — the fraction of the emitted distribution that is the
    /// untouched unconditional floor.
    ///
    /// `G = 1.0` means no lane resolved: the model has never seen this context at any order and
    /// `dist(ctx)` is bit-identical to [`unconditional`]. This is the model saying *I don't know*,
    /// and it is exactly the state in which the original castfold emitted a confident value.
    /// `G` near `0` means the observed counts dominate and the emission is evidence-driven.
    ///
    /// It is not a heuristic. Every `kn_refine` step multiplies the running vector by its `γ` and
    /// then adds non-negative mass only on codes the lane observed, so after all lanes
    /// `P(c) = G·floor(c) + added(c)` with `G = Π γ` and `added(c) >= 0`. Hence
    /// `G = min_c P(c)/floor(c)`, attained exactly at every code no lane observed.
    ///
    /// **Caveat, measured.** This is a statement about the full 256-code space, not about the
    /// emission. The emission conditions on the quantiser's `K` codes, and a large `G` whose
    /// surviving floor mass lies mostly *outside* the alphabet shrinks the emission far less than
    /// `G` suggests — measured `G = 0.9025` against an actual emission weight of `0.089`. Use
    /// [`emission_backoff_mass`] to threshold the emission.
    pub backoff_mass: f64,
    /// Whether [`Shrinkage::backoff_mass`] is exact rather than an upper bound.
    ///
    /// `min_c P(c)/floor(c) >= G` always, with equality iff at least one code received no lane
    /// mass. Since the alphabet is 256 codes and a quantiser uses far fewer, this is `true` in
    /// every realistic case; it is `false` only if every one of the 256 codes was observed in some
    /// resolving lane, in which case the reported value overstates the backoff.
    pub exact: bool,
    /// How many of the 256 codes received mass from a resolving lane — the width of the evidence.
    ///
    /// `0` means total backoff. A small number on a large corpus means a sharp, well-determined
    /// context.
    pub lane_support: usize,
    /// The effective support of the emitted distribution, `1 / Σ_c P(c)²` (inverse Simpson /
    /// participation ratio), in codes. Ranges over `[1, 256]`: `1` is a point mass, `256` is
    /// uniform.
    ///
    /// **This is not a sample size.** See the note on [`shrinkage`].
    pub effective_support: f64,
    /// `max_c P(c)` — the confidence the mode emission would be acting on.
    pub top_mass: f64,
}

/// The shrinkage diagnostic: given an emitted distribution and the model's floor, report how much
/// of the emission is backoff.
///
/// # What is recoverable, and what is not
///
/// The honest limitation first: **`dist` alone cannot reveal the backoff mass, and nothing
/// available can reveal an effective sample size.**
///
/// * *Not recoverable, at all.* The number of observations behind a context. `Reader::dist`
///   returns a normalised probability vector; the raw counts, the per-lane totals and the
///   discounts `d` are all private to `modelfold` and are not exposed by any public method. A
///   context seen 3 times and a context seen 3000 times can produce the same vector shape. There
///   is no honest statistical effective sample size to be had here, and this module does not
///   invent a proxy for one. Getting it would require a `modelfold` change (exposing the resolving
///   lane's total, or `γ` per step) — a real API request for a later wave, not something to fake.
/// * *Recoverable exactly, given the floor.* The total backoff mass `G = Π γ`. `dist` alone is
///   insufficient — but `dist` **plus** `dist(&[])` is sufficient, and the second is one free call
///   on the same `Reader`. The derivation is in [`Shrinkage::backoff_mass`]; it depends only on
///   `kn_refine` being (scale by `γ`, then add non-negative mass on observed codes) and on the
///   floor being strictly positive, both of which hold in the current source.
///
/// So the diagnostic reported here is `G` — a genuine, derived quantity — plus two shape
/// statistics of the emitted vector, and *not* an effective sample size.
///
/// `floor` must be that reader's own [`unconditional`]; passing another model's floor is
/// meaningless.
#[must_use]
pub fn shrinkage(dist: &[f64; 256], floor: &[f64; 256]) -> Shrinkage {
    let mut g = f64::INFINITY;
    let mut sumsq = 0.0;
    let mut top = 0.0f64;
    for c in 0..256 {
        if floor[c] > 0.0 {
            let r = dist[c] / floor[c];
            if r < g {
                g = r;
            }
        }
        sumsq += dist[c] * dist[c];
        top = top.max(dist[c]);
    }
    if !g.is_finite() {
        g = 1.0;
    }
    // A code carries "lane support" when it holds strictly more than the backoff share. The
    // tolerance is relative and generous: the minimum is itself computed in floating point, and
    // codes that attain it reach it through a different multiplication order than those that
    // do not.
    let tol = 1.0 + 1e-9;
    let mut support = 0usize;
    for c in 0..256 {
        if floor[c] > 0.0 && dist[c] / floor[c] > g * tol {
            support += 1;
        }
    }
    Shrinkage {
        backoff_mass: g.min(1.0),
        exact: support < 256,
        lane_support: support,
        effective_support: if sumsq > 0.0 { 1.0 / sumsq } else { 256.0 },
        top_mass: top,
    }
}

/// **The emission-relevant backoff mass** — the weight [`conditional_mean`] actually places on the
/// unconditional mean, in `[0, 1]`.
///
/// [`Shrinkage::backoff_mass`] (`G`) is a statement about the full 256-code space. The emission is
/// not: it conditions on the quantiser's `K` codes. Those are different numbers, and the gap is
/// large enough to mislead — measured, a context seen exactly once had `G = 0.9025` while its
/// emission sat `0.03` from its single observation, because only ~7% of the surviving floor mass
/// lay inside the alphabet while 100% of the lane's mass did.
///
/// The exact algebra. With `P(c) = G·floor(c) + added(c)`, `added >= 0`, write
/// `F = Σ_{c<K} floor(c)`, `A = Σ_{c<K} added(c)`, `M = Σ_{c<K} P(c) = G·F + A`. Then
///
/// ```text
/// E[level | code < K] = w · E_floor + (1 - w) · E_added,     w = G·F / M
/// ```
///
/// so `w = backoff_mass · alphabet_mass(floor) / alphabet_mass(dist)` is *exactly* the coefficient
/// on the unconditional mean. This is the number to threshold on, and the one to report when
/// asking "is the model predicting or shrugging **about the value we are about to emit**".
///
/// `w == 1.0` iff no lane contributed inside the alphabet. When the corpus folded into the
/// `CountLM` is a pure stream of quantiser codes — the real castfold pipeline — `F` is close to 1
/// and `w ≈ G`; the two diverge only when the byte space is much larger than the alphabet.
#[must_use]
pub fn emission_backoff_mass(dist: &[f64; 256], floor: &[f64; 256], levels: &[f64]) -> f64 {
    let k = levels.len().min(256);
    if k == 0 {
        return 1.0;
    }
    let g = shrinkage(dist, floor).backoff_mass;
    let m = alphabet_mass(dist, levels);
    if m <= 0.0 {
        return 1.0;
    }
    (g * alphabet_mass(floor, levels) / m).clamp(0.0, 1.0)
}

/// [`shrinkage`] for a context, fetching both the distribution and the floor from the reader.
///
/// Two `dist` calls; the floor call resolves no lane. If you are emitting over a whole window,
/// hoist [`unconditional`] out of the loop and call [`shrinkage`] directly.
#[must_use]
pub fn shrinkage_at(reader: &Reader, ctx: &[u8]) -> Shrinkage {
    shrinkage(&reader.dist(ctx), &unconditional(reader))
}

/// One emission with its diagnostics attached — the entry point wave 2 should call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Emission {
    /// [`conditional_mean`] — the value to emit.
    pub value: f64,
    /// [`mode`] — the value the L0 emission would have produced, for comparison.
    pub mode: f64,
    /// The standard deviation of the emitted distribution over the alphabet. **Not** a backoff
    /// signal — see [`conditional_variance`].
    pub std: f64,
    /// [`emission_backoff_mass`] — the weight [`Emission::value`] places on the unconditional
    /// mean. **This is the number to threshold on**; `Shrinkage::backoff_mass` is the wider
    /// 256-code quantity and can be much larger.
    pub emission_backoff: f64,
    /// The distribution-level backoff diagnostic ([`shrinkage`]).
    pub shrinkage: Shrinkage,
}

/// Emit at `ctx`, with diagnostics.
///
/// Pass **at least `reader`'s order** bytes of trailing context; see the module-level contract
/// note on lane selection.
#[must_use]
pub fn emit(reader: &Reader, ctx: &[u8], levels: &[f64]) -> Emission {
    let d = reader.dist(ctx);
    let f = unconditional(reader);
    Emission {
        value: conditional_mean(&d, levels),
        mode: mode(&d, levels),
        std: conditional_variance(&d, levels).sqrt(),
        emission_backoff: emission_backoff_mass(&d, &f, levels),
        shrinkage: shrinkage(&d, &f),
    }
}
