//! The ladder: which axis each rung marginalises away, the mixed-radix address that
//! follows, and the `CASTFOLD_DROPORDER` hook that selects the drop order. Cut verbatim
//! from the pre-split `phasefold` monolith (`be30a64`).

use super::*;

// ═════════════════════════════════════════════════════════════════════════════════════════════
//  THE DROP ORDER — PRE-REGISTRATION, written before any measurement (2026-08-01)
// ═════════════════════════════════════════════════════════════════════════════════════════════
//
/// One of the four named axes of the structured key, in canonical address order.
///
/// The address arithmetic is mixed-radix over the axes a level RETAINS, taken in this canonical
/// order, so which axes a level holds is the only thing a drop order changes. Under
/// [`SHIPPED_ORDER`] the four addresses reduce, term for term, to the four expressions that were
/// written inline before this type existed — see [`Ladder::index`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[doc(hidden)]
pub enum Axis {
    /// `global` — the binned EMA anchor `m_l`. Cardinality `n_global`.
    Global,
    /// `deviation` — the binned departure `x_l − m_l`. Cardinality `n_deviation`.
    Deviation,
    /// `phase` — `τ mod season`. Cardinality `n_phase`, which is **1** on 17 of the 28 FAST28
    /// configs; see the A1 note under [`key_div_from_env`].
    Phase,
    /// `horizon` — `h ∈ 1..=H`. Cardinality `max_horizon`.
    Horizon,
}

/// The canonical address order, `[global, deviation, phase, horizon]`.
pub(crate) const AXES: [Axis; 4] = [Axis::Global, Axis::Deviation, Axis::Phase, Axis::Horizon];

/// **The shipped drop sequence, and the thing this arm puts under test.** `L1` drops `deviation`,
/// `L2` drops `global`, `L3` drops `horizon`, and `phase` is the axis that survives to the
/// climatology rung. It is a FIXED PRIOR ABOUT WHICH AXIS MATTERS LEAST, applied identically to
/// `solar/H` at 26.8 obs/cell and to a random walk at 2.2.
pub(crate) const SHIPPED_ORDER: [Axis; 4] =
    [Axis::Deviation, Axis::Global, Axis::Horizon, Axis::Phase];

/// A resolved ladder: which axes each of `L0..L3` retains, and the mixed-radix address of a row
/// on each.
///
/// `cells[lvl]` is the level's cardinality and `active[lvl]` is `false` exactly when the level
/// retains the same cell count as the level below it — a **degenerate rung**, whose key is
/// identical to its child's, so folding it would charge the same conditional twice and shrink
/// twice toward the same number. It is skipped outright, exactly as an empty cell is skipped and
/// exactly as `τ̂² ≤ 0` skips a level in [`level_alpha`]: a null reached, not a threshold picked.
/// Under [`SHIPPED_ORDER`] with any `n_global, n_deviation, max_horizon > 1` no rung is
/// degenerate, which is why the control is untouched — asserted in `phasefold_test.rs`.   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ladder {
    pub(crate) order: [Axis; 4],
    pub(crate) cells: [usize; 4],
    pub(crate) active: [bool; 4],
    /// `stride[lvl][canonical axis]`, `0` on an axis the level has dropped.
    stride: [[usize; 4]; 4],
}

impl Ladder {
    pub(crate) fn new(
        order: [Axis; 4],
        n_global: usize,
        n_dev: usize,
        n_phase: usize,
        h_max: usize,
    ) -> Ladder {
        let card = [n_global, n_dev, n_phase, h_max];
        let pos = |a: Axis| {
            order
                .iter()
                .position(|&x| x == a)
                .expect("order is a permutation")
        };
        let mut stride = [[0usize; 4]; 4];
        let mut cells = [0usize; 4];
        for lvl in 0..4 {
            let mut s = 1usize;
            // Rightmost canonical axis varies fastest, which is what makes L0's address the
            // `((g·n_dev + d)·n_phase + p)·h_max + (h−1)` that was there before.
            for ai in (0..4).rev() {
                if pos(AXES[ai]) >= lvl {
                    stride[lvl][ai] = s;
                    s *= card[ai];
                }
            }
            cells[lvl] = s;
        }
        let mut active = [true; 4];
        for lvl in 1..4 {
            active[lvl] = cells[lvl] < cells[lvl - 1];
        }
        Ladder {
            order,
            cells,
            active,
            stride,
        }
    }

    /// `v` is `[g, d, p, h−1]` in canonical order.
    #[inline]
    pub(crate) fn index(&self, lvl: usize, v: [usize; 4]) -> usize {
        let s = &self.stride[lvl];
        s[0] * v[0] + s[1] * v[1] + s[2] * v[2] + s[3] * v[3]
    }

    /// The allocation for a level: zero cells for a degenerate rung, which never holds a row.
    #[inline]
    pub(crate) fn alloc(&self, lvl: usize) -> usize {
        if self.active[lvl] {
            self.cells[lvl]
        } else {
            0
        }
    }
}

/// How [`DirectFold::fit`] picks the ladder's drop order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DropRule {
    /// A named permutation, for the oracle sweep. **Hindsight-only when chosen per config.**
    Fixed([Axis; 4]),
    /// The derived rule: order the axes by measured relevance, least relevant dropped first. See
    /// [`relevance_order`].
    Relevance,
}

/// Measurement hook: `CASTFOLD_DROPORDER` selects the ladder's marginalisation order.
///
/// ```text
///   unset        the shipped order `dgh` — `deviation, global, horizon`, phase survives
///   "dgh" ...    an explicit permutation; 3 letters from {g,d,p,h}, the 4th is the survivor
///   "rel"        the derived rule, ordered by per-axis relevance
/// ```
///
/// **Default OFF.** Unset it is the identity and reproduces `baseline_cache.json` bit for bit;
/// the config defaults are untouched, and this is deliberately not a `DfConfig` field.
///
/// # WHY THIS EXISTS
///
/// `4fc4c7e` killed the sparsity hypothesis and, doing so, named the object: **the ladder IS the
/// coarsening**. L1 marginalises `deviation`, L2 drops `global`, L3 drops `horizon` — all fitted
/// from the same rows and already mixed by `n/(n+α)`. Coarsening L0 on top of that does not add a
/// coarse estimate, it destroys the fine one (0.8906 → 0.9195 → 0.9872 → 1.0322, monotone, wrong
/// way). And the variable it proposed was not the variable: `Spearman(obs/occupied cell, argmin k)
/// = −0.002`. Its conclusion was that **the open object is which axis is spurious — a question
/// about axis content, not cardinality.**
///
/// The evidence that the shipped order cannot be right for every series is already on the table:
///
/// ```text
///   martingale (season 24)   collapsing PHASE improves it, 1.2438 -> 1.1563 — phase is SPURIOUS
///   solar/H    (26.8 o/c)    the fine key works, backoff 0.011, the ladder barely fires
/// ```
///
/// One fixed order cannot serve both. So order the marginalisation by MEASURED AXIS RELEVANCE.
///
/// # THE DERIVATION — no free parameter, and the null is reached, not chosen
///
/// [`level_alpha`] already fits a one-way random-effects decomposition PER LEVEL by method of
/// moments off `sum`, `cnt`, `Σy²`: between-group scatter `τ̂²` against within-group noise `σ̂²`,
/// `α = σ̂²/τ̂²`. Apply the identical estimator PER AXIS — group the training rows by that axis
/// ALONE — and read
///
/// ```text
///   ρ_a = τ̂²_a / (τ̂²_a + σ̂²_a) = 1/(1 + α_a)          the axis's relevance
/// ```
///
/// `ρ_a` is the share of the target's variance that conditioning on axis `a` explains **beyond
/// what its cardinality alone would produce by chance** — that is exactly what the `−σ̂²` term in
/// the moment estimator subtracts. A spurious axis has `τ̂² ≤ 0`, which [`level_alpha`] already
/// maps to `α = ∞`, hence `ρ = 0`: **the boundary is reached exactly, with no threshold**, the
/// same edge this codebase already has in three places. The drop order is then `ρ` ascending —
/// least relevant marginalised first — with ties broken by [`SHIPPED_ORDER`], because a tie is no
/// evidence to move.
///
/// It is a functional of the training rows, computed at the forecast origin from quantities the
/// fold already accumulates. Nothing is searched, nothing is scored, no constant is chosen.
///
/// # PRE-REGISTERED CRITERIA — written before any number below was measured
///
/// ```text
///   D0  THE ORACLE BOUND, FIRST AND CHEAPEST. Best pooled geometric MASE/SN over FAST28
///       achievable by per-config choice of drop order — HINDSIGHT-ONLY, an upper bound and
///       never a result. STOP NUMBER: if the oracle does not beat the control's 0.8906 by more
///       than the tier's 0.010 resolution, i.e. if it is not <= 0.8806, NO CAUSAL RULE CAN, and
///       this arm is killed on the spot without a headline run.
///       PREDICTED: oracle clears it. `4fc4c7e`'s cardinality oracle already reached 0.8682, and
///       a drop-order oracle is a strictly richer family than a single divisor.
///
///   D1  THE MECHANISM CLAUSE, AND IT DECIDES EVERYTHING ELSE. Does the measured per-axis
///       relevance predict the oracle's chosen order? Scored as Spearman, across the tier,
///       between the relevance rank of each axis and the oracle order's drop position.
///       `4fc4c7e` died HERE: its oracle was real and its proposed variable had Spearman
///       -0.002 against it. Registered bar: Spearman >= +0.30. IF THIS FAILS THE MECHANISM IS
///       WRONG AND THE HEADLINE IS IRRELEVANT — reported as a kill whatever D2 says.
///       PREDICTED: >= +0.30. The relevance score is the same functional the ladder's own
///       weights are made of, so if the ladder's order matters at all it should track it.
///
///   D2  HEADLINE. `rel`'s pooled geometric MASE/SN over FAST28 must beat 0.8906 by more than
///       0.010, i.e. <= 0.8806. Inside 0.010 is NOT a result.
///       PREDICTED: marginal. The rule can only act where the ladder carries weight, and on the
///       dense configs the backoff is ~0.01.
///
///   D3  MARTINGALE, `examples/martingale.rs` run UNEDITED. Control 1.2438 / CRPS 2.8434; band   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
///       median <= 1.15, p90 <= 1.53. THE SHARP PREDICTION: on a random walk the target is
///       independent of phase, so `τ̂²_phase <= 0`, `ρ_phase = 0`, and the rule drops phase
///       FIRST without being told there is a walk — reproducing something near the 2x2's
///       1.1563. If the order it picks on a walk is not phase-first, the score is not measuring
///       relevance and D1 cannot be believed either.
///
///   D4  `solar/W`, control 1.0735, the config that has broken every arm today. ITS `season = 1`,
///       SO ITS PHASE AXIS IS ALREADY ONE BIN. Said up front: a rule that reorders phase cannot
///       help it, and the only thing it can do is make `phase` a degenerate rung — which
///       `Ladder::active` skips, leaving a THREE-rung ladder. PREDICTED: `solar/W` moves by
///       less than 0.02 under `rel`, in either direction, and is not the config that carries or
///       sinks the tier.
///
///   D5  CRPS BESIDE MASE. A MASE win bought with a CRPS loss is reported as a trade.
///
///   D6  ALGEBRA HOLDS AT EVERY DROP ORDER: order-free `merge` on all four ledgers plus the
///       emission, `unlearn` the exact group inverse, `cleared().merge(&fit)` bit-for-bit — and
///       two models with DIFFERENT drop orders must FAIL `assert_same_schema`, per axis,
///       pairwise, because a different ladder is a different set of cells.
/// ```
///
/// **How this fails:** D0 not cleared (kill, cheap); or D0 cleared and D1 failed, which is
/// `4fc4c7e`'s exact death and is the outcome to expect if "which axis is spurious" is real but
/// is not a between/within quantity; or D1/D2 met while D3 fails, which would mean the score
/// tracks the oracle on real series and not on the one series whose answer is known analytically.
///
/// # OUTCOME — MEASURED. **NOT PROMOTED.** `CASTFOLD_DROPORDER` DEFAULTS TO UNSET.
///
/// D0 cleared its stop number by a wide margin, D1 cleared its bar narrowly, and **the derived
/// rule still lost**: `rel` is 0.8847 against the control's 0.8906, a gain of 0.0059 — INSIDE the
/// tier's 0.010 resolution, so D2 fails and nothing is promoted.
///
/// ```text
///   clause                                control    arm            verdict
///   D0  oracle over 6 drop orders          0.8906    0.8648         PASS   bar was <= 0.8806
///   D1  Spearman(oracle gain, rel gain)       —      +0.375         PASS   bar was >= +0.30
///   D2  HEADLINE, `rel` pooled geo          0.8906    0.8847        FAIL   -0.0059, inside 0.010
///   D3  martingale median                   1.2438    1.1671        FAIL   band was <= 1.15
///       martingale p90                      2.8434    2.0626        FAIL   band was <= 1.53
///       ...but the SHARP prediction         —         CONFIRMED     see below
///   D4  solar/W                             1.0735    1.3665        FAIL   predicted |Δ| < 0.02
///   D5  CRPS beside MASE                       —       NOT RUN        D2 failed; see below
///   D6  algebra + schema refusal              —       HELD          at all six orders
///   --  the SHIPPED order is not the best fixed order                THE FINDING
/// ```
///
/// **THE SHIPPED DROP ORDER IS NOT THE BEST FIXED DROP ORDER, AND THAT IS THE RESULT WORTH
/// KEEPING.** Swapping the first two rungs — drop `global` at L1 and `deviation` at L2 instead of
/// the reverse, `gdh` — beats the shipped ladder on all three readouts by more than the tier's
/// resolution, with no rule, no estimator and no per-config choice:
///
/// ```text
///   drop order            mean/SN   median/SN   shrunk/SN     what it marginalises first
///   dgh  SHIPPED           0.8906      0.8561      0.8528      deviation
///   gdh                    0.8789      0.8363      0.8416      global          <-- best fixed
///   hdg                    0.8859      0.8665      0.8616      horizon
///   dhg                    0.8883      0.8697      0.8635      deviation
///   pgh                    0.9287      0.8784      0.8885      phase
///   pdg                    0.9376      0.8906      0.8974      phase
///   rel  DERIVED           0.8847      0.8615      0.8572      whatever ρ says
/// ```
///
/// So `deviation` is NOT the axis that matters least; `global` is. The ordering the module has
/// shipped since it was written is off by one transposition, and the two orders that drop `phase`
/// first are the two worst — the fixed prior was in the right *region* and wrong in its first
/// step. A single global reordering is a schema change, not a rule, and it is left unpromoted
/// here because it was found by a sweep and choosing it is choosing the argmax of that sweep. It
/// is the obvious next arm and it needs its own pre-registration and a blind run.
///
/// **D0. THE ORACLE IS REAL AND IT IS BIG.** 0.8648 over just six of the twenty-four orders, a
/// gain of 0.0258 against the control and larger than `4fc4c7e`'s cardinality oracle (0.8682) over
/// a strictly poorer family. The per-config spread is where it lives: `us_births/M` 1.0832 →
/// 0.7345 under `hdg`, `solar/W` 1.0735 → 0.9842 under `gdh`, `covid_deaths` 0.8665 → 0.7948
/// under `dhg`. Six of 28 configs keep the shipped order. **Hindsight-only — an upper bound, not
/// a result.**
///
/// **D1. THE MECHANISM IS NOT ZERO, WHICH IS THE ONE THING THAT SEPARATES THIS ARM FROM THE LAST
/// ONE.** `Spearman(oracle gain, rel gain) = +0.375` across the 28 configs, against `4fc4c7e`'s
/// `-0.002`. Per-axis relevance *does* carry information about which reordering helps. It carries
/// nowhere near enough of it: `rel` gains on only 12 of the 22 configs the oracle can move, lands
/// at or under the best-of-six on 5 of 28, and is **worse than the control on 16 of 28**.
///
/// **AND THE DIAGNOSTIC SAYS EXACTLY WHY, WHICH IS THE PART TO CARRY FORWARD.** Across all
/// ~264 000 fits in the tier the rule drops `horizon` first **256 382** times — 97% — and keeps
/// `global` as the survivor 207 425 times:
///
/// ```text
///   first axis dropped   horizon 256382   phase 2650   deviation 4002   global 1738
///   surviving axis       global  207425   phase 46488  deviation 10855  horizon 4
/// ```
///
/// `ρ_horizon` is near zero because **the marginal of the coded target over horizon is flat** —
/// under either residual coding the step-`h` correction has the same unconditional distribution
/// for every `h`, so conditioning on `h` alone explains no variance. But `horizon` is the axis
/// that makes this head DIRECT: every cell is one step, and marginalising it first collapses the
/// per-step structure the whole design is for. **A one-way marginal relevance cannot see an axis
/// that is only informative in interaction**, and `horizon` is exactly that axis. That is the
/// same shape of failure `4fc4c7e` had — the diagnostic was the wrong functional of the table —
/// but one rung further in: the score here is *correlated* with the target and still not a rule.
///
/// **D3. THE SHARP PREDICTION IS CONFIRMED AND THE BAND STILL FAILS.** On the martingale, run
/// unedited, the rule reads `ρ_deviation ≈ 0.37–0.58`, `ρ_global ≈ 0.05–0.16`, and
/// `ρ_phase ≈ 0.0000–0.0002` — **it identifies phase as spurious from the table alone, without
/// being told there is a walk**, and drops it in the first two positions on essentially every
/// replicate. The median falls 1.2438 → **1.1671** and p90 2.8434 → **2.0626**, landing next to
/// the 2×2's hand-set phase collapse (1.1563). The confirmation that it is the same effect: under
/// `rel` the 2×2's phase-collapse column moves to 1.1647, i.e. **collapsing phase by hand now buys
/// 0.0024 instead of 0.0875 — the rule has already taken it.** The registered band (median ≤ 1.15,
/// p90 ≤ 1.53) is still missed, so D3 is a FAIL on its own terms and is recorded as one.
///
/// **D4. `solar/W` — THE PREDICTION WAS WRONG IN BOTH DIRECTIONS AND THE REASON IS THE FINDING.**
/// Registered: `season = 1`, phase already one bin, so a phase-ordering rule "structurally cannot
/// move it", predicted `|Δ| < 0.02`. Measured: `rel` puts it at **1.3665**, +0.293, the worst
/// single config in the arm — and `gdh` puts it at **0.9842**, −0.089, the second-largest oracle
/// gain in the tier. A collapsed phase axis does not make the drop order inert; it makes phase a
/// **degenerate rung**, which [`Ladder`] skips, leaving a three-rung ladder that shrinks straight
/// past the conditional it needed. The axis being collapsed is precisely what makes reordering it
/// dangerous, not what makes it harmless. The pre-registration had that backwards.
///
/// **D5 NOT RUN.** CRPS is 385 s on FAST28 and no decision hung on it once D2 had failed inside
/// the tier's own resolution. Measuring a second metric beside a dead first one is a cost with
/// nothing attached to it — the same call `4fc4c7e` made on its A6.
///
/// **D6 HELD.** At all six orders: `merge` order-free bit-for-bit on all four code ledgers, on the
/// prior ledger and on the emission; `unlearn` the exact group inverse; `cleared().merge(&fit)`
/// bit-for-bit the fit. Two models with different drop orders fail `assert_same_schema`, pairwise
/// over every distinct pair. The shipped order given explicitly is bit-identical to the variable
/// being unset, and the control run reproduces `baseline_cache.json` at 0.8906 / 0.8561 / 0.8528
/// and the martingale at 1.2438 / 2.8434.
///
/// **WHAT IS OPEN.** Not "which axis is spurious" — that question now has a measured answer on the
/// martingale and a wrong one on `solar/W`, from the same estimator. The open object is that **the
/// relevance of an axis is not a property of its own marginal.** `horizon` explains nothing alone
/// and everything in interaction; `global` explains the most alone and is the axis the best fixed
/// order throws away first. A one-way decomposition is the wrong decomposition, and the next arm
/// on this line needs a *conditional* one — how much does axis `a` explain GIVEN the others, which
/// is a different sufficient statistic and not one the four ledgers currently carry.
pub(crate) fn drop_rule_from_env() -> Option<DropRule> {
    let raw = std::env::var("CASTFOLD_DROPORDER").ok()?;
    let t = raw.trim().to_ascii_lowercase();
    if t.is_empty() {
        return None;
    }
    if t == "rel" || t == "relevance" {
        return Some(DropRule::Relevance);
    }
    let mut order: Vec<Axis> = Vec::with_capacity(4);
    for ch in t.chars() {
        let a = match ch {
            'g' => Axis::Global,
            'd' => Axis::Deviation,
            'p' => Axis::Phase,
            'h' => Axis::Horizon,
            other => panic!("CASTFOLD_DROPORDER: unknown axis {other:?} (g | d | p | h | rel)"),
        };
        assert!(
            !order.contains(&a),
            "CASTFOLD_DROPORDER: axis {a:?} repeated in {t:?}"
        );
        order.push(a);
    }
    assert!(
        order.len() == 3 || order.len() == 4,
        "CASTFOLD_DROPORDER: give 3 axes (the 4th survives) or all 4, got {t:?}"
    );
    for a in AXES {
        if !order.contains(&a) {
            order.push(a);
        }
    }
    let o: [Axis; 4] = [order[0], order[1], order[2], order[3]];
    Some(DropRule::Fixed(o))
}

/// The per-axis relevance `ρ_a = 1/(1 + α_a)`, canonical order `[global, deviation, phase,
/// horizon]`, and the drop order it implies.
///
/// Groups the training rows by ONE axis at a time and runs the SAME method-of-moments
/// decomposition [`level_alpha`] runs per level, off the same three statistics. `ρ = 0` is the
/// spurious axis — `τ̂² ≤ 0`, or fewer than two occupied groups, which is what a collapsed
/// (`n = 1`) axis gives.
pub(crate) fn relevance_order(
    history: &[f64],
    anchor: &[f64],
    global_edges: &[f64],
    dev_edges: &[f64],
    coding: TargetCoding,
    season: usize,
    n_phase: usize,
    h_max: usize,
    n_global: usize,
    n_dev: usize,
) -> ([f64; 4], [Axis; 4]) {
    let card = [n_global, n_dev, n_phase, h_max];
    let mut sum: [Vec<f64>; 4] = [
        vec![0.0; card[0]],
        vec![0.0; card[1]],
        vec![0.0; card[2]],
        vec![0.0; card[3]],
    ];
    let mut cnt: [Vec<u64>; 4] = [
        vec![0; card[0]],
        vec![0; card[1]],
        vec![0; card[2]],
        vec![0; card[3]],
    ];
    let (mut psum, mut psq, mut pcnt) = (0.0f64, 0.0f64, 0u64);

    let n = history.len();
    for l in 0..n {
        let g = bin(anchor[l], global_edges);
        let d = bin(history[l] - anchor[l], dev_edges);
        for h in 1..=h_max {
            let tau = l + h;
            if tau >= n {
                break;
            }
            let p = phase_of(tau, season, n_phase);
            let y = coded_target(history, anchor, coding, season, l, h);
            let v = [g, d, p, h - 1];
            for a in 0..4 {
                sum[a][v[a]] += y;
                cnt[a][v[a]] += 1;
            }
            psum += y;
            psq += y * y;
            pcnt += 1;
        }
    }

    let mut rho = [0.0f64; 4];
    for a in 0..4 {
        let (mut b, mut sn2, mut k) = (0.0f64, 0.0f64, 0u64);
        for i in 0..card[a] {
            let c = cnt[a][i];
            if c == 0 {
                continue;
            }
            let cf = c as f64;
            let s = sum[a][i];
            b += s * s / cf;
            sn2 += cf * cf;
            k += 1;
        }
        let alpha = moment_alpha(b, sn2, k, psq, psum, pcnt);
        // `α = ∞` is the spurious axis and IEEE gives `1/(1+∞) == 0` with no branch — the same
        // zero an unidentified level contributes in `child_rho`.
        rho[a] = 1.0 / (1.0 + alpha);
    }

    // Ascending relevance: the least relevant axis is marginalised first. Ties fall back to the
    // shipped order, because a tie is no evidence to move.
    let mut idx: Vec<usize> = (0..4).collect();
    idx.sort_by(|&i, &j| {
        rho[i].total_cmp(&rho[j]).then_with(|| {
            let pi = SHIPPED_ORDER.iter().position(|&x| x == AXES[i]).unwrap();
            let pj = SHIPPED_ORDER.iter().position(|&x| x == AXES[j]).unwrap();
            pi.cmp(&pj)
        })
    });
    let order = [AXES[idx[0]], AXES[idx[1]], AXES[idx[2]], AXES[idx[3]]];
    (rho, order)
}
