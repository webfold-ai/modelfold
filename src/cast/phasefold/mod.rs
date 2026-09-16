//! `directfold` — a **structured-key** direct forecaster: `[global, deviation, phase, horizon]`.
//!
//! # Where this module's law is named, and where it is only asserted
//!
//! For most of its life this module carried ~6k lines of doc comment naming **no** Lean
//! declaration, so `check-citations` passed over it vacuously — a green gate that had not looked.
//! Three of its claims are proof-shaped, and each now carries a warrant where it is made:
//!
//! * the **merge-and-unlearn** monoid-and-group law behind [`Table::merge`]/[`Table::unlearn`] —
//!   **Proved (riding)** on `Substrate/Collapse.streaming_law`, `MirasCountLM.hebb_comm` /
//!   `forget_hebb` and `HashTrinityCore.merge_BU` / `fusion_is_commutative_monoid`, with the ℕ
//!   partial-subtraction and f64 caveats stated. See [`Table`]'s doc.
//! * [`level_alpha`]'s *"the null, reached exactly, with no threshold"* — the no-threshold half is
//!   checkable in the function body; the reading of `τ̂² ≤ 0` as *"this level says nothing"* is
//!   **Asserted (not proved)**. See [`level_alpha`]'s doc.
//! * the quantile anchor-shift identity `Q_q(a + R) = a + Q_q(R)` — **Asserted (not proved)**;
//!   `prior-art.sh quantile` finds one `def` and zero theorems in the four corpora. See
//!   [`DirectFold::forecast_dist`]'s body.
//!
//! Everything else below is engineering prose and MEASUREMENT, deliberately uncited: this module is
//! on `data/audit/UNCITED_CLAIMS.txt` and the entry is a ratcheted debt, not a defect to paper over.
//!
//! **Provenance of the harnesses named below.** `martingale`, `bench_quantile`, `bench_read`,
//! `bench_directfold`, `bench_anchor`, `phasefold_test`, `directfold_test`, and the evidence
//! documents `BENCHFAST` / `POSITION` were castfold's, and the 25→12 crate consolidation
//! (`d84bda3`) dropped every one of them while keeping this prose. The tables below are the record
//! those runs produced; **none of them is re-runnable from this tree.** They are named without a
//! path for that reason — a path would send a reader to a file that is not there.
//!
//! # Why this module exists
//!
//! [`crate::cast::ngram::CastFold`] keys its count table on the last `order` quantiser symbols. On
//! GIFT-Eval's hourly datasets that key does not resolve: `model.rs` measures **>99% of order-8
//! contexts unique** in a real-valued series, so the Kneser–Ney read backs off to the
//! unconditional prior 65–80% of the time and the resulting MASE (2.93 / 1.75 / 3.69) loses to
//! seasonal-naive (0.92 / 1.47 / 0.93) on all three datasets. The implementation is fine — on an
//! exactly-periodic control the same code beats persistence 96x with backoff 0.001 — the *key* is
//! wrong for this data.
//!
//! This module tests one hypothesis: **a structured key resolves where an n-gram does not.**
//! Instead of "the last 8 symbols", the context is four named quantities:
//!
//! ```text
//!   global     the EMA anchor level m_l, binned          — where in its own range the series is
//!   deviation  x_l − m_l, binned                         — how far the last point is off its norm
//!   phase      target index mod season                   — hour-of-day; THE TERM THE N-GRAM LACKS
//!   horizon    h ∈ 1..=H                                 — how far ahead; one cell per step
//! ```
//!
//! The fold accumulates a **per-code histogram** of the target per key in one pass, and the
//! forecast is any functional of that distribution. There is no autoregressive rollout — step `h`
//! reads its own cell — hence *Direct*.
//!
//! # What a cell holds, and which functional you read off it
//!
//! A cell used to hold `(sum, count)` and emit `sum / count` — the conditional **mean**. That is
//! the minimiser of *squared* error. GIFT-Eval scores MASE, whose numerator is mean **absolute**
//! error, and absolute error is minimised by the conditional **median**. Emitting a mean against an
//! L1 metric is emitting the minimiser of the wrong loss, so the cell now keeps the whole
//! categorical over [`CodeBook`] levels and the functional is chosen at read time:
//!
//! ```text
//!   DfDist::mean()       Σ over the ladder of exact cell means — BIT-IDENTICAL to the old emission
//!   DfDist::dist_mean()  Σ P(c)·level(c) — the same functional read off the histogram
//!   DfDist::median()     quantile 0.5 — the L1-optimal point estimate
//!   DfDist::quantiles()  any set of quantiles, which is what makes CRPS computable at all
//! ```
//!
//! The `(sum, count)` accumulator is retained beside the histogram *purely* so `mean()` remains the
//! control it was: exact, unquantised, and reproducing every committed number to the last bit. The
//! histogram is the object; the scalar pair is a control. `dist_mean()` sits between them and is
//! the instrument that tells a quantisation effect apart from an L1/L2 effect.
//!
//! Whether the median actually wins is a measurement, not a corollary — the blend down the backoff
//! ladder mixes *distributions*, and the median of a mixture is not the mixture of the medians.
//!
//! ## MEASURED — all 30 GIFT-Eval configs, every series, every window
//!
//! `bench_quantile`, criterion pre-registered in its header *before* the run.
//! **PASSED** on all three sub-criteria. The two columns are two readouts of the **same fitted
//! model** on the same window; nothing else differs.
//!
//! ```text
//!   emission                geo-mean MASE÷SN   skill   arith-mean MASE   beats SN   window win
//!   mean       (control)              0.8892   11.1%            2.5990      22/30        38.2%
//!   median                            0.8572   14.3%            2.5253      24/30        44.9%
//!   dist-mean  (instrument)           0.8890   11.1%            2.6011      22/30        38.3%
//! ```
//!
//! The median wins on **19 of 30** configs. `dist-mean` answers the obvious objection: it is the
//! *mean*, read off the histogram instead of off the exact `(sum, count)` pair, so it carries the
//! codebook quantisation and nothing else — and it scores `0.8890` against the exact mean's
//! `0.8892`. **Quantisation is worth 0.0002; changing the functional is worth 0.032.** The gap is
//! the L1/L2 argument, not the alphabet.
//!
//! It replicates under the other coding, which was neither required nor part of the criterion:
//! `Level` scores `0.9707` at the mean and `0.9214` at the median.
//!
//! ### Where it loses, because that is also the result
//!
//! 11 of 30 configs prefer the mean: `solar/{H,D,W}`, `electricity/{15T,W}`, `M_DENSE/D`,
//! `hospital`, `saugeenday/M`, `us_births/W`, `kdd_cup_2018_with_missing/{D,H}`. Every loss is
//! small — the worst `median ÷ mean` ratio is `1.092` (`saugeenday/M`, 7 windows) against the best
//! win's `0.670` — so the aggregate is not one config carrying it either way.
//!
//! **`solar` is the clearest case and it is the whole solar family**, which is what makes it a
//! mechanism rather than noise: the series is *exactly zero* for roughly half of every day, so the
//! blended distribution piles mass on the floor code and its median sits **on** the floor, while
//! the conditional mean is still lifted by the daytime tail. Where the conditional distribution has
//! an atom, the median is the wrong estimate of a quantity you are then scored on continuously.
//! That failure mode was named in the pre-registration as the way the hypothesis could fail, and it
//! is **not** tuned around: no interpolation, codebook or ladder change was tried to rescue it.
//!
//! # The read is a merge too — PRE-REGISTRATION, written before the run (2026-08-01)
//!
//! `THE_HASHMAP_PATH.md` §"the read is a merge too" says the blend down the backoff ladder is
//! itself a choice of merge on the *same* table, that the named faces are B/U-additive
//! (Witten–Bell) and NB-subtractive (Kneser–Ney), and — MEASURED, on byte LMs — that **WB wins
//! top-1 while KN calibrates the tail**. This module has only ever had one read. [`Read`] adds the
//! B/U face as a sibling: `w = n/(n+D)` with `D` the cell's distinct-continuation count, read off
//! `Table::hist`, ignoring `shrinkage_alpha`. Nothing about the fold changes; both reads run off
//! one fitted table via [`DirectFold::set_read`].
//!
//! The transfer under test is *directional*, and the motivating defect is specific: this head's
//! CRPS is near the field (0.6620 ÷ SN) while its MASE is not (0.8892), and W1-C's medians
//! (0.8572 / 0.8536) were refused only because they lose the `solar` family. A dense conditional
//! whose median loses to its own mean, at correct spread, is a **misplaced median** — a read-side
//! defect, which is why a read-side change is the instrument.
//!
//! ```text
//!   W1  WB's pooled geometric MASE÷SN over FAST28 < NB's, by MORE than the tier's stated
//!       resolution (0.010, BENCHFAST.md §4). Inside 0.010 is NOT a result.
//!   W2  THE SOLAR CLAUSE. WB must not lose the solar family: geometric MASE÷SN over the solar
//!       configs in the tier must not exceed NB's. This clause has blocked every readout
//!       promotion so far and it is not weakened for this one.
//!   W3  CRPS IS SCORED BESIDE MASE, and a MASE win bought with a CRPS loss is reported as a
//!       trade, never as a win. GIFT-Eval ranks on both.
//!   W4  The NB arm must reproduce `baseline_cache.json` per config, bit for bit. If it does not,
//!       the harness is not the published one and nothing in the table counts.
//! ```
//!
//! **How this fails:** W1 not met (the read is not where the MASE gap lives), or met while W2 or
//! W3 fails (WB buys the aggregate with the solar family or with calibration — which is exactly
//! the trade the theory predicts, and is a finding, not a promotion). A FAST28 win does **not**
//! promote a default: `b63575c` (LinearFold) passed a re-read criterion on its own evidence and
//! then failed blind at 1.4140 against 0.9477. See OUTCOME below.
//!
//! ## OUTCOME — `bench_read`, FAST28, both reads off one fitted table
//!
//! ```text
//!   read  readout          geo MASE÷SN   Δ vs NB   solar family (4)   |  geo CRPS÷SN
//!   NB    mean                  0.8906         —             1.0393   |       0.6703
//!   NB    median                0.8561         —             1.0702   |       0.6703
//!   NB    shrunk-median         0.8528         —             1.0463   |       0.6703
//!   WB    mean                  0.8953    +0.0047             1.0911   |       0.6862
//!   WB    median                0.8787    +0.0226             1.1400   |       0.6862
//!   WB    shrunk-median         0.8644    +0.0116             1.1044   |       0.6862
//! ```
//!
//! **W1 FAILED. The B/U read is worse on MASE at every readout**, and on the two readouts where
//! the move clears the tier's 0.010 resolution (`median` +0.0226, `shrunk-median` +0.0116) it
//! clears it in the *wrong* sign. The interesting cell — WB + median, where the theory says the
//! B/U face should place the point estimate better — is the **worst** regression of the six.
//!
//! **W2 FAILED too, and by more than the aggregate:** the solar family goes 1.0393 → 1.0911 at the
//! mean and 1.0702 → 1.1400 at the median. **W3 FAILED:** CRPS÷SN goes 0.6703 → 0.6862, +2.4%.
//! So this is **not** the predicted trade. The trade the theory names — WB buys the point read
//! with the tail — would have been a real finding; what is measured is a read that is *dominated
//! on both axes*, which leaves nothing to weigh. **W4 held:** the NB arm reproduces
//! `scripts/baseline_cache.json` on all 28 configs — `sn_mase`, `phase_mase`, `alt_mase.median`,
//! `alt_mase.shrunk_median` and the scored-window counts all agree to < 5e-5, and the three pooled
//! NB numbers are `BENCHFAST` §3's published FAST28 predictions (0.8906 / 0.8561 / 0.8528) to
//! four decimals.
//!
//! ### Why, and it is legible in one column
//!
//! The harness reports `D`, the mean distinct-continuation count of the primary cell, over a 32-code
//! alphabet. Pooled it is **9.45**, and it splits the result cleanly:
//!
//! ```text
//!   config          D      NB mean   WB mean     what D is doing
//!   solar/W       0.97      1.0734    1.3005     D ≈ 1: WB trusts a one-code cell that NB shrinks
//!   SZ_TAXI/15T   1.00      0.7834    0.8180     backoff 0.899 -> 0.686 — the shrinkage removed
//!   electricity/D 17.8      0.9261    0.9236     D large: WB discounts a cell NB believes
//!   solar/H       7.34      1.0975    1.0974     mid-D: indistinguishable
//! ```
//!
//! Witten–Bell weights *novelty*: `D` large means "this context keeps producing codes it has not
//! produced before", which in an open discrete vocabulary is evidence of unseen mass. Here the
//! vocabulary is **closed at 32 by construction** and the target is continuous, so a large `D` is
//! not novelty — it is **resolution**, the signature of a well-populated cell whose empirical
//! categorical is actually informative. WB therefore discounts hardest exactly where the primary
//! cell is most trustworthy, and least where `D = 1` and the cell has seen one code a few times,
//! which is precisely the degenerate cell the fixed floor `α = 8` exists to suppress. The pooled
//! backoff moves 0.4438 → 0.4103: **WB takes MORE from the primary cell on average**, and the extra
//! confidence is spent on the sparse cells. `solar/W` (1.6 obs per occupied cell, `D` = 0.97) is the
//! extreme and it costs +0.23 MASE and +38% CRPS on its own.
//!
//! So the theory's measurement is not contradicted — it is **not transferable**. `THE_HASHMAP_PATH`
//! measured WB against KN on a byte LM: open vocabulary, 256 symbols, where a type count *is* a
//! novelty count. On a quantised continuous target the same statistic means the opposite thing, and
//! reading it as an absence-floor inverts the shrinkage. The read really is a free choice of merge;
//! **which merge is right is a property of the alphabet, not of the table.**
//!
//! ### The α-removal, scored on its own — and why it does not land either
//!
//! Reported separately from the MASE question, because it is a separate question. The default read
//! carries a hand-set `shrinkage_alpha = 8.0`, and `THE_HASHMAP_PATH`'s claim about the read is
//! precisely that both named faces are **zero-parameter**. [`Read::BuAdditive`] does remove that
//! constant — asserted, not asserted-about, in
//! `the_witten_bell_read_is_zero_parameter`: α swept over four orders of magnitude leaves the WB
//! emission bit-identical while moving the NB control. So the *price* of deleting the magic number
//! is now measured: **+0.0047 MASE at the mean, +0.0226 at the median, +2.4% CRPS.**
//!
//! But the parameter is not actually removed, only **moved**, and that is the finding:
//!
//! ```text
//!   n_codes                8      16      32      64     128
//!   mean primary-cell D  1.67    2.21    3.65    6.19    9.75
//! ```
//!
//! `D` is bounded by the alphabet and grows with it, so `n/(n+D)` makes the *point* emission a
//! function of `n_codes`. Under the default read it is not: the weight `n/(n+α)` is a function of
//! the counts alone, and the `mean` readout is bit-identical across every alphabet size (asserted
//! here; measured elsewhere over 529 544 window comparisons). `n_codes` was a resolution knob for
//! the quantile readouts and free of the point estimate; under WB it becomes load-bearing on both.
//! `the_witten_bell_read_is_not_alphabet_invariant` is the demonstration, with the NB arm as its
//! positive control.
//!
//! **A zero-parameter weight computed from a hand-set alphabet size is not zero-parameter.** WB
//! trades an explicit constant for an implicit one, and the implicit one is worse: `α = 8` is
//! visible in `DfConfig::default` and is swept in `bench_directfold`, whereas
//! `n_codes = 32` was fixed on grounds that had nothing to do with shrinkage and would now be
//! silently setting it. This is why the α-removal is not banked as an independent win.
//!
//! ### It does not repair the median, which was the specific hypothesis
//!
//! The motivating conjecture was that a fixed α shrinks every cell on the same schedule regardless
//! of how much *distinct* evidence it holds, and that this is how you get correct spread with a
//! misplaced centre — good CRPS, bad MASE, median losing to mean. That conjecture predicts WB
//! should help the median most. It is **falsified in the sharpest available form: WB + median is
//! the worst of the six cells** (+0.0226, against +0.0047 at the mean), and WB widens rather than
//! closes the median-vs-mean gap on the solar family (1.0768 → 1.1400 against the mean's
//! 1.0911). Whatever misplaces the median here, evidence-adaptive shrinkage is not it. The open
//! move named in `DfConfig::default`'s comment — a backoff-gated readout — is untouched by this
//! result and remains untried.
//!
//! Nothing was promoted, no default moved, and no rescue was attempted (no `D`-cap, no
//! `min(D, α)`, no interpolation between the faces) — the criterion was pre-registered and it
//! failed, and tuning past it would make the pre-registration decorative. The full 30 was **not**
//! run: FAST28 shows the move only in the losing direction on all six cells, and BENCHFAST §7 says
//! the tier is for killing candidates. [`Read::BuAdditive`] stays reachable and tested because a
//! negative result you can re-run is worth more than one you have to take on trust.
//!
//! # The algebra survives
//!
//! A per-code histogram is a vector of non-negative integers, so it is a commutative monoid under
//! `+` (and a group on the sub-semigroup where the subtraction stays non-negative). [`DirectFold`]
//! therefore still has the two properties this workspace sells, now on a strictly richer object:
//! [`DirectFold::merge`] is exact and order-free, and [`DirectFold::unlearn`] removes a shard
//! **bit for bit** rather than fine-tuning it away. Both are asserted, not asserted-about, in this
//! module's own tests and in `phasefold_test`.
//!
//! The retained `sum: f64` is the one part that is *not* an exact group: f64 addition is not
//! associative, so `(a + b) − b == a` fails in general. That is a property of the control, not of
//! the distribution, and it is stated rather than hidden — see
//! [`DirectFold::unlearn`].
//!
//! The key structure is transcribed from this project's own
//! `research/drafts/castfold-directfold-benchmarks/paper.md` §2.1 (CITATION-EXEMPT: `research/` is
//! Clay's drafts tree, outside `fold`) and from `ontology_results`, a castfold document dropped by
//! `d84bda3`, which describe the original DirectFold head as `[global, deviation, phase, horizon]` with
//! "EMA anchoring". Two deliberate departures from that text are documented at [`DfConfig`] and
//! [`DirectFold::fit`]; both are stated as departures rather than folded in silently.
//!
//! # Cell budget — the load-bearing number
//!
//! The whole hypothesis is a counting argument, so the count is stated up front. Primary cells are
//! `n_global × n_deviation × n_phase × H`. For `solar/H` at the default config that is
//! `8 × 4 × 24 × 48 = 36 864`, against `(N_train − 1) × H ≈ 7 799 × 48 ≈ 374 000` training
//! observations — **~10 observations per primary cell**, and ~40 per cell at the first backoff
//! level. Compare the n-gram: `256^8` reachable keys against 7 800 observations, which is why it
//! backs off. The budget, not the arithmetic, is the difference between the two heads.
//!
//! # Backoff, and why it is explicit here
//!
//! `CastFold` gets its shrinkage for free from `modelfold::countlm::Reader`'s modified Kneser–Ney.
//! This module owns no `CountLM`, so the same principle is implemented explicitly as a
//! count-confidence blend down a ladder of strictly coarser keys:
//!
//! ```text
//!   L0  [global, deviation, phase, horizon]     the primary cell
//!   L1  [global,            phase, horizon]     drop deviation
//!   L2  [                   phase, horizon]     drop global
//!   L3  [                   phase         ]     the phase marginal — the climatology
//!   L4  series mean                             the unconditional prior
//! ```
//!
//! Read coarse-to-fine, each level blends toward what the coarser levels already said:
//!
//! ```text
//!   est ← w · cell_mean + (1 − w) · est,        w = n / (n + α)
//! ```
//!
//! with `α = shrinkage_alpha`. A cell with no observations is skipped entirely (`w = 0`), so a
//! sparse cell cannot emit confidently — the same structural property that makes the Kneser–Ney
//! head safe. [`DfStep::backoff`] reports `1 − w₀`, the weight *not* taken from the primary cell,
//! which is the direct analogue of `crate::cast::emit::emission_backoff_mass`.
//!
//! Note `L3` is keyed on the phase of the **target** index, not the origin. `[phase(target), h]`
//! and `[phase(origin), h]` are the same partition, but only the former degrades into a useful
//! backoff when `h` is dropped: "the mean value at this hour of day". That choice is what makes
//! the ladder monotone in usefulness as well as in coarseness.
//!
//! # Target coding — what the forecast degrades *to* when the cell is empty
//!
//! The backoff ladder above controls *how much* of the answer comes from the primary cell. It does
//! not control *what the answer is* when nothing comes from it. That is [`TargetCoding`], and the
//! two questions were conflated until they were measured apart:
//!
//! ```text
//!   Level             cells hold  x[τ]                → empty ladder emits the series mean
//!   AnchorResidual    cells hold  x[τ] − m_l          → empty ladder emits the EMA level
//!   SeasonalResidual  cells hold  x[τ] − s(l, h)      → empty ladder emits SEASONAL-NAIVE
//!   Conditional       one of the above, chosen per fit from the TRAINING history alone
//! ```
//!
//! `Level` is the historical default and it is the one that cannot fail safe: the unconditional
//! mean of the training targets is not a forecast of anything on a series whose level has moved.
//! Measured consequence — `covid_deaths`, MASE **96.12** against seasonal-naive's **46.91**, losing
//! **230 of 230** windows. `SeasonalResidual` makes the degenerate case the baseline the metric is
//! divided by, so a config cannot lose to the baseline by a factor unless the table actively
//! pushes it there. See [`TargetCoding::SeasonalResidual`] for the full argument and
//! `bench_anchor` for the 30-config measurement of whether it works.
//!
//! Neither fixed choice is universally right, and the counterexample is measured rather than
//! hypothetical: on intermittent monthly counts (`car_parts_with_missing` 92 % empty primary cells,
//! `hospital` 90 %) anchoring on *any* recent observation is a downgrade — there the unconditional
//! mean genuinely is the best available forecast, and `Level`'s prior already emits it. So "an
//! empty cell should fall back to the anchor" is not universally safer than "fall back to the
//! mean"; it is safer exactly **when the series has moved**. [`TargetCoding::Conditional`] makes
//! that a decision instead of a doctrine, and decides it from training data only.
//!
//! # Leakage
//!
//! [`DirectFold::fit`] sees `history` and nothing else; [`DirectFold::forecast`] sees `context`
//! and nothing else. Every quantity in the key is causal at the forecast origin: the EMA is a
//! one-sided recursion, the bin edges come from the training history, and the phase comes from an
//! index. There is no rollout, so there is not even a path by which a later step could influence
//! an earlier one. The primary test is
//! `directfold_test::forecast_is_identical_when_the_target_is_destroyed`, which carries
//! its own positive control and is written to the standard of the same test in `model_test`.
//!
//! **One hard requirement the type system cannot express:** `phase` is derived from the index
//! within the slice you pass, so the `history` given to `fit` and the `context` given to
//! `forecast` must start at the **same** point of the same series. In the standard usage
//! (`fit(w.context, ..)` then `forecast(w.context, ..)`) they are the same slice. A constant
//! offset shared by both is harmless — it only relabels the phase bins — but two *different*
//! offsets silently misalign the seasonal key.
//!
//! # Measured behaviour — read this before quoting a number
//!
//! GIFT-Eval hourly datasets, first 10 series by index, **every** test window, MASE at the
//! dataset's own seasonality — the same series, windows and metric as
//! `model_test.rs::benchmark_real_datasets`, so the two heads are line-for-line comparable.
//! Config is [`DfConfig::default`] with `max_horizon = prediction_length`, and nothing else was
//! chosen after seeing a number (`directfold_test::benchmark_real_datasets`, `--release`):
//!
//! ```text
//!   dataset          n_win  DirectFold  n-gram head  persistence  seasonal-naive  wins/sn
//!   solar/H            190      0.9354       2.9295       2.0284          0.9231    47.4%
//!   LOOP_SEATTLE/H     190      1.2411       1.7539       1.7565          1.4691    57.4%
//!   electricity/H      200      0.8508       3.6878       2.0321          0.9263    56.5%
//! ```
//!
//! **The structured key is 3.1x / 1.4x / 4.3x better than the order-8 n-gram key on the same
//! data.** Against seasonal-naive it wins on `LOOP_SEATTLE/H` (−15.5%) and `electricity/H`
//! (−8.2%) and **loses on `solar/H` by 1.3%** (0.9354 vs 0.9231). Two wins and one narrow loss,
//! not three wins; the loss is stated because it is the result.
//!
//! The diagnostics that condemned the n-gram head:
//!
//! ```text
//!   dataset          backoff  prior weight  primary cell empty   |  n-gram backoff
//!   solar/H           0.1920        0.0000              0.00%    |            0.80
//!   LOOP_SEATTLE/H    0.2375        0.0000              0.53%    |            0.65
//!   electricity/H     0.1158        0.0000              0.00%    |            0.78
//! ```
//!
//! The primary cell is populated on essentially every query, so 76–88% of every emitted value
//! comes from the full four-part key, and **no measurable weight ever reaches the unconditional
//! prior**. That is the cell-budget argument holding: `36 864` primary cells is a table a
//! 7 800-point history can fill, and `256^8` is not.
//!
//! And the ablation that isolates the cause — delete the `phase` axis (`n_phase = 1`), change
//! nothing else:
//!
//! ```text
//!   dataset          full key  phase deleted   cost
//!   solar/H            0.9354          2.3420  2.50x
//!   LOOP_SEATTLE/H     1.2411          1.4646  1.18x
//!   electricity/H      0.8508          1.5711  1.85x
//! ```
//!
//! Phase-deleted `solar/H` scores 2.342, next to the n-gram head's 2.930 on the same windows. A
//! key with no phase term lands in the n-gram's neighbourhood; adding the phase term is what moves
//! it. That is the hypothesis this module was built to test, and it survives on two of three
//! datasets.
//!
//! # Honesty
//!
//! [`DfConfig::default`] is the configuration documented in the project's own paper
//! (`n_global = 8`, `n_deviation = 4`, `α = 8`), fixed before anything here was measured, and the
//! numbers above are its numbers. It is **not** the best config in the sweep: on `solar/H`,
//! `halflife 120` scores 0.8838 and would have beaten seasonal-naive. That number is not the
//! result, because it was found by looking at the test set. The full one-axis-at-a-time sweep —
//! every config tried, including the ones that lost, with a held-out validation column beside the
//! test column — is `bench_directfold`. Its uncomfortable finding is that on
//! `solar/H` validation-based selection picks `halflife 720` (val 0.4233), which scores **1.0387**
//! on test, i.e. worse than the untuned default and worse than seasonal-naive. Selection helps on
//! the other two datasets and hurts on that one. Treat any tuned figure accordingly.
//!
//! # PRE-REGISTRATION — [`Read::SignalRatio`], the read that can reach the null
//!
//! *Written and committed before any number under this read was measured. Not moved afterwards.*
//!
//! ## The defect this is aimed at, as `martingale` measured it
//!
//! On a pure driftless random walk — a series where persistence *is* the conditional mean and no
//! forecaster can do better in expectation — `DirectFold` at `DfConfig::default()` scores a median
//! `MASE(DirectFold)/MASE(persistence)` of **1.2438** over 64 seeded replicates, IQR 0.93–1.81,
//! p90 **2.84**, worst replicate 7.54×. The pre-registered C5 band is 1.00 ± 0.15 with p90 ≤ 1.53,
//! so the default read fails its own falsification control by a wide margin. White noise around a
//! constant is fine (1.028) and the noiseless period-24 positive control fires at 41,840×, so the
//! harness is sound and the failure is specific to the structureless case.
//!
//! The mechanism is **not** the one [`DfStep::backoff`] reports. On the martingale
//! `backoff = 0.800` — weight does leave the primary cell — but `prior_weight = 0.000069`. L0 is
//! 94.7% full at 2.7 observations per occupied cell and fires on 89.8% of steps holding 2.2
//! observations, so the count rule hands it `2.2/(2.2 + 8) = 0.216` and passes the remaining 0.784
//! to L1, L2, L3 — every one of which is *also* populated, and on a structureless series is the
//! same noise at a coarser grain. The doubt is routed sideways, never down. Gate B2's healthy
//! `backoff = 1.000` looks worse on that column and is in fact correct, because there the ladder is
//! **empty** and the unconditional mean is genuinely emitted. **`backoff` says the weight left the
//! primary cell; it does not say where it went. `prior_weight` is the diagnostic and no gate
//! reported it.** The λ sweep over `x[t] = periodic(t) + λ·W[t]` is the sharpest form of this:
//! `prior_weight ≤ 1e-4` at *every* rung from λ = 0 to λ = 100, i.e. at twenty times the signal
//! amplitude the model still assigns essentially zero weight to "I know nothing", while `backoff`
//! climbs monotonically 0.193 → 0.822. The ladder senses the degradation and misroutes it.
//!
//! ## The derivation. `n/(n+α)` is the right *form* with an unestimated constant
//!
//! `w = n/(n + α)`, `α = 8.0`, measures **how much data a cell has**. It cannot measure **whether
//! that data says anything**: two cells holding 2.2 observations are trusted identically whether
//! their contents are tightly concentrated around a distinctive mean or are indistinguishable from
//! the series at large. That is the entire gap, and it is not repaired by tuning α, because no
//! single α can be right for a level that is informative on one series and pure noise on another.
//!
//! The fix is not a new functional form. Put the ladder's own assumption in writing — cell `i` at
//! level `l` holds `n_i` draws of mean `μ_i`, the `μ_i` scatter about the coarser estimate with
//! variance `τ_l²`, and each draw carries observation noise `σ²`:
//!
//! ```text
//!   x̄_i | μ_i  ~  N(μ_i, σ²/n_i)          μ_i ~ N(μ₀, τ_l²)
//!   posterior mean = w_i·x̄_i + (1 − w_i)·μ₀,     w_i = τ_l² / (τ_l² + σ²/n_i)
//!                                                    = n_i / (n_i + σ²/τ_l²)
//! ```
//!
//! **The incumbent rule is that rule with `α` left unestimated.** `α` is not free: it is the
//! level's noise-to-signal ratio `σ²/τ_l²`, and it is a *functional of the table*. So this read
//! does not add a constant beside `α = 8.0` — it **deletes** it, and puts the quantity `α` was
//! standing in for in its place.
//!
//! Both moments are read off the columns `Table` already carries. Over the occupied cells of
//! level `l`, with `N` folded rows in total and `K_l` occupied cells:
//!
//! ```text
//!   SSW_l = Σ_all y²  −  Σ_i sum_i²/n_i                 within-cell  (needs one extra scalar, Σy²)
//!   SSB_l = Σ_i sum_i²/n_i  −  (Σ_all y)²/N             between-cell (exact from sum, cnt)
//!   σ̂²    = SSW_l / (N − K_l)                           the residual mean square
//!   n₀    = (N − Σ_i n_i²/N) / (K_l − 1)                the ANOVA effective cell size
//!   τ̂_l²  = (SSB_l/(K_l − 1) − σ̂²) / n₀                 the one-way random-effects MoM estimate
//!   α_l   = σ̂² / τ̂_l²,      w = n / (n + α_l)
//! ```
//!
//! This is textbook one-way random-effects method-of-moments. **It has no free parameter**: every
//! symbol is a count or a sum of the folded targets. The only choice in it is the boundary of the
//! parameter space — `τ̂_l² ≤ 0` means the between-cell scatter at this level is no larger than
//! sampling noise alone predicts, i.e. **the level's key explains nothing**, and the estimate of
//! the variance component is then zero. `α_l = ∞`, `w = n/(n + ∞) = 0`, and the level is skipped
//! exactly as an empty cell is skipped. That is the null-reaching property, and it is structural
//! rather than tuned: **when no level knows anything, every `w` is zero, `prior_weight = ∏(1 − w)`
//! is 1, and the ladder emits the prior.** Note the ladder already *terminates* in the
//! unconditional — [`DirectFold::blend`] seeds `est` with `prior_coded()` — so no rung had to be
//! added. The prior was always rung 4; what was missing was a weight rule under which any mass
//! could ever arrive there.
//!
//! ## Why this is not Witten–Bell wearing a different hat
//!
//! [`Read::BuAdditive`] (`w = n/(n+D)`, `D` the distinct-code count) was implemented, measured, and
//! **refused** — worse on both axes (MASE 0.8953 against 0.8906, CRPS +2.4%) — and commit
//! `e9e6687` records why: over a **closed** 32-code alphabet on a continuous target, a large `D` is
//! *resolution*, not novelty, so WB discounts hardest exactly where the cell is most trustworthy.
//! Worse, it made the point emission a function of `n_codes`, which is a resolution knob for the
//! quantile readouts and was fixed on grounds having nothing to do with shrinkage: *a zero-
//! parameter weight computed from a hand-set alphabet size is not zero-parameter.*
//!
//! `SignalRatio` answers both objections at once, and the second by construction. `σ̂²`, `τ̂_l²` and
//! `α_l` are computed from `Σy`, `Σy²` and `n` on the **raw coded targets**, never from the code
//! histogram, so the [`Readout::Mean`] emission under this read is **bit-invariant to `n_codes`**
//! exactly as it is under [`Read::NbSubtractive`] — the invariance
//! `the_witten_bell_read_is_not_alphabet_invariant` asserts WB breaks. And it is a second-moment
//! statement about a continuous quantity, which is what the target is, rather than a type count
//! over an alphabet, which the target is not.
//!
//! The price is stated: one extra scalar accumulator, `DirectFold::psq = Σy²`, folded alongside
//! `psum` and `pcnt`. It is a sum over rows, so it merges with `+` and unlearns with `−` exactly as
//! `psum` does, with the same f64 caveat and no new one. `α_l` itself is **derived state, not
//! fitted state**: it is recomputed from the tables at every point that can change them (`fit`,
//! `fold_more`, `merge`, `unlearn`, `set_read`), so two merge orders that land on the same table
//! land on the same `α_l`, and `unlearn` restores the read as well as the counts. The read stays a
//! read — a merge on the counts, in `THE_HASHMAP_PATH`'s sense — and the algebraic gates are
//! untouched.
//!
//! ## THE PRE-REGISTERED CRITERION — three clauses, and two of them exist to catch a cheat
//!
//! > **`SignalRatio` is promotable iff ALL THREE hold.**
//! >
//! > 1. **The martingale clause.** Over the 64 replicates of `martingale`, run
//! >    unchanged and on its own seeds (`seed(salt, r) = 0x5eed0000c5f01d0d ^ salt ^
//! >    (r · 0x9e3779b97f4a7c15)`, salt 1), the median `MASE/persistence` ratio lies within
//! >    **0.15** of 1.0 and does not exceed **1.15**, and the p90 does not exceed **1.53**. This is
//! >    `martingale`'s own pre-registration, unmoved, so the comparison against 1.2438 is exact.
//! > 2. **The no-regression clause.** Pooled geometric MASE ÷ seasonal-naive on **FAST28** must not
//! >    get worse than the flag-off arm. **A read that ties the martingale by always emitting the
//! >    prior passes clause 1 and destroys clause 2**, and that is the whole reason this clause is
//! >    here: reaching the null is only a fix if the model still declines to reach it when it does
//! >    know something.
//! > 3. **The C4 clause.** `us_births/M` (1.0832), `solar/W` (1.0735) and `solar/H` (1.0975) are
//! >    predicted to **improve**, because `POSITION` asserts C4 and C5 are one defect and the
//! >    diagnosis above says why they would be: all three sit in the high-backoff set, and the
//! >    claim is that their backoff is likewise landing in coarser conditionals rather than in the
//! >    prior. **Prediction, stated before measurement: all three improve, `us_births/M` most,
//! >    because it is the sparsest (Gate 3′ records ≤2 observations per cell and >20% empty at
//! >    test) and therefore the config whose L0 τ̂² is least distinguishable from noise.** If the
//! >    martingale ties and C4 does not move, C4 and C5 are **not** the same defect, and that
//! >    finding is worth more than the fix.
//!
//! `prior_weight` is reported beside every number, on both arms. It is the column that separates
//! B2's healthy `backoff = 1.000` from the martingale's fatal `backoff = 0.800`, and the reason
//! this defect survived a gate that was already looking at the backoff column.
//!
//! ## OUTCOME — measured 2026-08-01. **All three clauses FAIL. Not promoted.**
//!
//! The mechanism is repaired and the criterion is not met, and those are two different sentences.
//!
//! ```text
//!   martingale (64 seeds)      NbSubtractive     SignalRatio      band
//!   median ratio                    1.2438           1.1760       ≤ 1.15   FAIL
//!   p90                             2.8434           2.3415       ≤ 1.53   FAIL
//!   worst replicate                 7.5415           6.3683
//!   prior_weight (median)         0.000069         0.148050                × 2150
//!   backoff (median)                0.8000           0.4360
//! ```
//!
//! **The diagnosis was right and the repair is only ~28% of the excess.** `prior_weight` moved by
//! three orders of magnitude, which is the quantity the derivation targets, and the martingale
//! excess fell from 0.2438 to 0.1760 — 28% of it. The λ sweep is where the mechanism is cleanest,
//! because it is the arm the incumbent read failed flat:
//!
//! ```text
//!   λ            0      0.1      1.0      3.0       10       30      100
//!   prior_w NB   0.0000 0.0000  0.0000   0.0001   0.0001   0.0001   0.0001    flat — the defect
//!   prior_w SR   0.0000 0.0000  0.0000   0.0000   0.0007   0.0235   0.1218    monotone in λ
//!   backoff NB   0.1928 0.4105  0.4706   0.5824   0.8000   0.8000   0.8222
//!   backoff SR   0.0000 0.0002  0.0200   0.1344   0.4458   0.4709   0.5656
//! ```
//!
//! Under `NbSubtractive` the model assigns ≤ 1e-4 to "I know nothing" at *every* noise level, and
//! backs off 19.3% even on the **noiseless** positive control. Under `SignalRatio` it backs off
//! **0.0000** on the noiseless control — the key is exact there and the estimator says so — and its
//! prior weight is monotone in the noise it is actually shown. That is the ladder sensing
//! degradation and routing it *down* instead of sideways, which is the whole object of the fix.
//!
//! It is not enough, and `martingale`'s own 2×2 says why it could not have been. The remaining
//! excess is not misrouted weight, it is the **anchor and the phase key**. `walk hl=1` goes
//! 1.0797 → **1.0262** under `SignalRatio` (inside the band, IQR 0.965–1.170): once the anchor is
//! not lagging 35 samples behind a random walk, this read ties the martingale outright. With
//! `halflife = 24` the prior it now correctly reaches *is a bad forecast on a random walk*, so
//! reaching it buys only part of the gap. **A read cannot repair a coding.** `walk phase=1` is
//! 1.1563 → 1.1842, marginally worse: with 58 observations per cell the count rule was already
//! nearly right and the estimated α is slightly less conservative than 8.0.
//!
//! ```text
//!   FAST28, geometric mean MASE÷SN     NbSubtractive   SignalRatio
//!   mean                                     0.8906        0.8926   +0.0020  worse
//!   median                                   0.8561        0.8743   +0.0182  worse
//!   shrunk-median                            0.8528        0.8633   +0.0105  worse
//! ```
//!
//! Clause 2 fails on the mean by 0.0020 — inside `BENCHFAST`'s stated 0.010 resolution, so the
//! honest statement is *not distinguishable from flat* rather than *worse* — and fails clearly on
//! both quantile readouts, which are outside it. The clause said "must not get worse". It is not
//! better. **It is not the cheat the clause was written to catch**: a read that always emitted the
//! prior would have shown a `level-mean`-like collapse and 0.9348 is the level column, not the mean
//! column. The model still declines to reach the null where it knows something — 21/28 configs
//! still beat seasonal-naive, and the positive control still fires.
//!
//! ## Clause 3 is the result worth keeping. **C4 and C5 are NOT one defect.**
//!
//! ```text
//!   config          backoff  empty  obs/cell    NB      SR     Δ
//!   us_births/M       0.605  0.500       1.4  1.0832  0.8495  −0.2337   repaired outright
//!   solar/H           0.011  0.003      26.8  1.0975  1.0987  +0.0012   flat
//!   solar/W           0.683  0.226       1.6  1.0735  1.3089  +0.2354   materially worse
//! ```
//!
//! The pre-registration predicted all three improve and named `us_births/M` as the one that would
//! improve most, *because it is the sparsest*. **That prediction is confirmed on the direction, the
//! ranking and the mechanism, and falsified on the scope.** `us_births/M` is the martingale's
//! defect exactly — 1.4 observations per cell, half the test queries hitting an empty primary,
//! backoff 0.605 landing nowhere — and estimating α from the table repairs it from a 8.3% loss to a
//! **15.1% win**, the single largest per-config move this read produces. `solar/H` does not move at
//! all, and its diagnostics say why it could not: backoff 0.011, 26.8 observations per occupied
//! cell, 0.3% empty. There is no misrouted weight there to recover; whatever `solar/H` is losing to
//! seasonal-naive, it is losing inside a dense, genuinely conditional cell, which is the same
//! conclusion `bench_quantile`'s OUTCOME II reached from the readout side. **`solar/W` gets
//! materially worse** and it is the informative failure: 1.6 observations per occupied cell and
//! only 137 scored windows, so `τ̂²` is estimated from almost nothing, and where the incumbent's
//! fixed α = 8 is *wrong but stable*, an estimated α is *unbiased but high-variance*. Estimating a
//! variance component off a table that thin buys noise, not calibration.
//!
//! So the C4 tail is at least **two** defects wearing one backoff column, and `POSITION`'s
//! "C4 and C5 are the same defect seen twice" is true of `us_births/M` and false of the solar
//! family. That is worth more than the fix, and it is what this measurement was pre-registered to
//! be able to say.
//!
//! **Default is [`Read::NbSubtractive`] and does not move here.** Clearing three clauses on
//! FAST28 and a 3-second control buys a blind adjudication on the 19 multivariate configs, nothing
//! more: `b63575c` passed a criterion re-read on its own evidence and then failed blind at 1.4140
//! against 0.9477.
//!
//! # PRE-REGISTRATION — the anchor selector already exists, and the four-cell grid is the point
//!
//! *Committed BEFORE any number in this grid was measured. No default moves.*
//!
//! **The finding that arrives before the measurement: there is nothing to add.** The brief was to
//! add a `DfConfig` anchor selector with an `Ema { halflife }` arm (the current behaviour) and a
//! `SeasonalNaive` arm, so that the model's null becomes the metric's own denominator. That
//! selector is [`DfConfig::target`], it has had exactly those two arms since the coding was
//! introduced, and the `SeasonalNaive` arm is [`TargetCoding::SeasonalResidual`] — cells accumulate
//! `x[τ] − s(l, h)` and the emission is `s(l, h) + cell_mean`, with `s` the gluonts-exact
//! seasonal-naive index, asserted against the independently written
//! [`crate::cast::gluonts::seasonal_naive`] in this crate's own tests. Its doc comment already states the
//! structural claim the brief restates: *"If the table contributes zero correction … the emitted
//! forecast **is** seasonal-naive, so the score **is** seasonal-naive's score."* Adding a second
//! enum for it would be a duplicate axis, and a duplicate axis is a way to measure the same thing
//! twice and call the second one new. **The only change to `src/` here is one measurement hook,
//! `CASTFOLD_TARGET`, the exact sibling of `CASTFOLD_READ` and absent in every committed run**, so
//! that harnesses which must run *unchanged* (`martingale`, `bench_quantile`)
//! can be run under a non-default coding without being forked. Flag unset, `DfConfig::default()` is
//! bit-identical to what it was and `impl Default`'s literal body is untouched.
//!
//! **What is genuinely unmeasured is the CROSS.** `SeasonalResidual` was measured once, on the full
//! 30, under the default read, in `bench_anchor` — 17/30 beats SN, median ratio 0.9795,
//! worst 1.30x, against `AnchorResidual`'s 22/30 and 0.8901 — and it lost. It has **never** been
//! measured under [`Read::SignalRatio`], and the two were designed against different halves of the
//! same defect: `SignalRatio` makes the ladder *reach* the prior (`prior_weight` 0.000069 →
//! 0.148050 on the martingale, ×2150), `SeasonalResidual` makes the prior it reaches *worth
//! reaching*. So the deliverable is the 2×2, on FAST28, at that tier's stated 0.010 resolution:
//!
//! ```text
//!                    Ema(season)          SeasonalNaive
//!   NbSubtractive    0.8906 (control)     ?
//!   SignalRatio      0.8926               ?
//! ```
//!
//! ## THE CRITERION, four clauses, each with the prediction written beside it
//!
//! ```text
//!   K1  HEADLINE.   SeasonalNaive x SignalRatio pooled geometric MASE/SN on FAST28 must beat the
//!                   control's 0.8906 by MORE than 0.010.
//!                   PREDICTED: FAIL, ~0.96-1.00. `bench_anchor` already measured this coding's
//!                   fallback repair against its cell cost on the full 30 and the cell cost won by
//!                   0.09 MASE/SN. A read cannot repair a coding — but neither can a coding repair
//!                   a cell, and `SignalRatio` moves weight, not what the weight is spent on.
//!   K2  C4, THE STRUCTURAL CLAIM. The COUNT of FAST28 configs scoring worse than 1.0 must FALL
//!                   relative to the Ema x NbSubtractive control.
//!                   PREDICTED: FAIL — it RISES. The floor-of-1.0 argument is true only of the
//!                   degenerate emission, and the degenerate emission is not what is scored.
//!                   MASE/SN is a ratio of MEANS OVER WINDOWS, and every window in which a
//!                   populated cell pushes the forecast off the tile is a window in which the floor
//!                   does not apply. The full-30 evidence is already on this side: `AnchorResidual`
//!                   loses to SN on 8/30, `SeasonalResidual` on 13/30. What SHOULD improve is the
//!                   TAIL — worst ratio, and configs over 1.5x — because that is the quantity the
//!                   floor actually bounds. If the count falls, the structural argument survives
//!                   and I am wrong.
//!   K3  SOLAR.      `solar/W` has vetoed every promotion in this file's history — 1.397x pooling,
//!                   1.0463 shrunk-median, 1.3089 SignalRatio. Named explicitly, both directions.
//!                   PREDICTED: `solar/W` IMPROVES and `solar/H` gets WORSE, and they must split
//!                   for the same reason they split under `SignalRatio`. `solar/W` is 1.6 obs per
//!                   occupied cell, 22.6% empty primaries, backoff 0.683 — the fallback FIRES, so a
//!                   better fallback is worth something there. `solar/H` is 26.8 obs/cell, 0.3%
//!                   empty, backoff 0.011 — the fallback never fires, so the coding change is pure
//!                   cell cost with no fallback benefit to pay for it. `bench_anchor` split the
//!                   full 30 on exactly this axis (>=20% empty: 3/8 under `Level`, 5/8 under
//!                   `AnchorResidual`; <2% empty: 17/21) and named `solar/H` in the dense group.
//!   K4  MARTINGALE. `martingale`, unchanged, its own 64 seeds. Median ratio must not
//!                   exceed the incumbent's 1.2438.
//!                   PREDICTED: FAIL, and this is where the brief's premise is wrong. The brief
//!                   argues seasonal-naive "degenerates toward persistence" on a random walk; that
//!                   is true at `m = 1` and `martingale` runs `SEASON = 24`, so `s(l, h)` is
//!                   `x[l+1-24+(h-1) mod 24]` — a SINGLE observation 24 steps stale, variance 24σ²
//!                   about the last value. The incumbent EMA at halflife 24 lags ~35 samples but is
//!                   an AVERAGE, so it carries a fraction of that variance. Replacing a smoothed
//!                   lagging anchor with a raw lagging one on a driftless walk should make the walk
//!                   arm WORSE, not better. The arm that would falsify me is `walk hl=1`, which
//!                   already ties at 1.0262 under `SignalRatio` — under this coding `ema_halflife`
//!                   is not on the anchor path at all, so if that arm stays near 1.0 the anchor was
//!                   never the binding constraint and the phase key is.
//! ```
//!
//! ## OUTCOME — all four clauses FAIL, every prediction held, and the grid is the finding
//!
//! *Measured after the criterion above was committed (`ce0a68c`), on FAST28, `bench_quantile`,
//! `mean` emission, geometric mean of per-config MASE/SN. Nothing re-tuned, no cell added.*
//!
//! ```text
//!                     Ema(season)                    SeasonalNaive
//!   NbSubtractive     0.8906  (control)              0.9659
//!   SignalRatio       0.8926                         0.9570
//!
//!   scaled CRPS (geo) 0.4587 / 0.4701                0.5156 / 0.5156
//!   configs > 1.0        8/28  /  7/28                  12/28  /  13/28
//!   martingale median 1.2438 / 1.1760                1.2664 / 1.2217
//! ```
//!
//! **VALIDITY holds.** The control cell reproduces `scripts/baseline_cache.json` per config and
//! pools to 0.8906 / 0.8561 / 0.8528 exactly, so the instrument is the published one.
//!
//! **K1 FAIL, by six times the tier's resolution.** 0.9570 against 0.8906 is +0.0664 where the
//! clause allowed −0.010. The seasonal-naive anchor costs 7.5% of MASE and it costs it broadly —
//! worse on 24 of 28 configs, not on a tail. `SignalRatio` does help *within* the new coding
//! (0.9659 → 0.9570, better on 17 of 28), which is the composition the brief predicted, but it
//! recovers 13% of a hole the anchor dug and the two effects do not add.
//!
//! **K2 FAIL, and this is the structural result.** The count of configs scoring worse than 1.0
//! **rises**, 8 → 12 under `NbSubtractive` and 7 → 13 under `SignalRatio`. Making the model's null
//! the metric's denominator does **not** make C4 satisfiable by construction, and the reason is
//! that the floor is a statement about the *degenerate* emission while MASE/SN is a ratio of means
//! over windows. The floor is real where it applies — **worst ratio 1.1778 → 1.2964 and 0 of 28
//! configs over 1.5x in every cell of the grid** — but the tail was already bounded under the EMA
//! anchor, so the property being bought was one this head already had, at the price of the median.
//!
//! **K3 FAIL on the prediction, and the miss is informative.** `solar/W` was predicted to improve
//! because its fallback fires (backoff 0.895, 22.6% empty, 1.6 obs/cell). It gets **worse**:
//! 1.0735 → 1.2644 (NB) and 1.3089 → 1.3605 (SR). `solar/H` was predicted to get worse and does,
//! 1.0975 → 1.1127. Both move the same way, so the split that `SignalRatio` produced across the
//! solar family does not reproduce here, and "the fallback fires, so a better fallback helps" is
//! wrong: at `solar/W` the season is 1 (`W-FRI`, flagged in the report), so the seasonal-naive
//! anchor **is** persistence on a series whose scored window count is 137 — the anchor injects the
//! last observation's noise into every step with no averaging to damp it.
//!
//! **K4 FAIL under `NbSubtractive`, 1.2438 → 1.2664.** Under `SignalRatio` it is 1.2217, nominally
//! inside the clause but worse than the 1.1760 the same read reaches on the EMA anchor, so nothing
//! here is an improvement on the incumbent pair. The falsifier named in advance fired the other
//! way and is the sharpest line in the run: `walk hl=1`, which ties at **1.0262** under
//! `Ema x SignalRatio`, goes to **1.3299 / 1.3225** under the seasonal anchor — because
//! `ema_halflife` is not on the anchor path under this coding, so that arm no longer removes the
//! lag, it only re-bins the key. The 1.0262 tie was bought by the EMA at halflife 1, i.e. by
//! *persistence as the anchor*. On a driftless walk the optimal null is the last observation and
//! `martingale` runs `SEASON = 24`, so the seasonal tile is a single observation 24 steps stale.
//! **The anchor is the binding constraint on C5 and the brief was right about that; it is the wrong
//! anchor that was proposed.**
//!
//! **THE COUNTER-ARGUMENT SHOWED UP, AND THE COMPARISON THAT SHOWS IT IS EXACT.** The risk stated
//! in the brief — residuals against a noisy tile carry the last season's noise, so every cell is
//! less informative — is measurable here without confounding, because **the key does not depend on
//! the coding**. `(global, deviation)` is binned off the EMA and `(phase, horizon)` off the index,
//! so `backoff`, `empty primary` and `obs/occupied cell` are **identical to every printed digit on
//! 28 of 28 configs** across the anchor change. The cells are the same cells, populated the same
//! way, weighted the same way; only their *contents* differ. They emit a worse forecast on 24 of 28
//! configs and a worse distribution on 26 of 28, scaled CRPS 0.4587 → 0.5156 (+12.4%). And the
//! fingerprint is in the `separation` column — mean |median − mean| per window, a skewness proxy on
//! the coded distribution — which **falls on 24 of 28** (`solar/H` 0.3304 → 0.1451, `us_births/M`
//! 0.3371 → 0.2020, `car_parts_with_missing` 0.3596 → 0.1889). The coded target became more
//! symmetric and more noise-like, which is what differencing against a single raw observation
//! rather than a smoothed level does to it. That is the counter-argument, measured, and it is the
//! whole 0.066.
//!
//! **NO DEFAULT MOVES.** `TargetCoding::AnchorResidual` and `Read::NbSubtractive` stand.
//!
//! **FAILURE IS THE RESULT.** Nothing is re-tuned after a score is read, no fifth cell is added,
//! and no default moves whatever the grid says. If K1 clears, the honest next step is a blind
//! adjudication on the 19 multivariate configs and not a promotion — `b63575c` passed a criterion
//! re-read on its own evidence and then failed blind at 1.4140 against 0.9477. The control cell
//! must reproduce `scripts/baseline_cache.json` per config and pool to 0.8906 / 0.8561 / 0.8528; if
//! it does not, the instrument is not the published one and every cell in the grid is void.
//!
//! # PRE-REGISTRATION — [`HalflifeRule::LocalLevel`], the last fixed constant on the anchor path
//!
//! **Written 2026-08-01, before any number below this block's OUTCOME line was measured.**
//!
//! ## The constant, and why it is the one left
//!
//! `18dec6f` deleted `α = 8.0` by observing that `w = n/(n+α)` is the *correct form with the
//! constant left unestimated*: the one-way random-effects posterior weight is `n/(n + σ²/τ_l²)`, so
//! `α` is a **functional of the table**, and [`level_alpha`] estimates it per level by method of
//! moments. `69e48dc` then measured the seasonal-naive anchor, lost 0.9659 to 0.8906, and named
//! the remaining constant in its own diagnosis: the anchor is an EMA whose halflife is **hard-set
//! to one seasonal period**, and the grid says the anchor's *variance*, not its bias, is what the
//! cells cannot correct. `15c3e3d`'s 2×2 on bit-identical series says the same thing from the other
//! side — on a driftless walk, halflife 24 scores 1.2438 and halflife 1 scores 1.0797.
//!
//! **A fixed halflife cannot be right on both, and the series itself says which regime it is in.**
//!
//! ## The derivation — a local-level state-space model, seasonally identified
//!
//! Take the same decomposition `18dec6f` uses across cells and apply it **along the time axis**.
//! The anchor's job is to track a slowly-moving level while the *phase* key carries the seasonal
//! shape, so the generating model the anchor is the filter for is
//!
//! ```text
//!   y_t = μ_t + s_{t mod S} + ε_t        ε_t ~ (0, σ_ε²)   white, un-trackable
//!   μ_t = μ_{t−1} + η_t                  η_t ~ (0, σ_η²)   the level's own innovations
//! ```
//!
//! **1. The optimal gain is a closed form in the variance ratio.** For the local-level model the
//! steady-state Kalman filter *is* simple exponential smoothing, and its gain solves a quadratic.
//! With `P` the steady-state prior variance of `μ` and `p = P/σ_ε²`, the update is
//! `a = P/(P + σ_ε²) = p/(p+1)` and the next prior is `P′ = a·σ_ε² + σ_η²`, i.e. `p = a + q` with
//! `q = σ_η²/σ_ε²`. Substituting gives `a² + a·q − q = 0`, so
//!
//! ```text
//!   a = (√(q² + 4q) − q) / 2,            halflife = −ln 2 / ln(1 − a)
//! ```
//!
//! `q → ∞` (no observation noise) gives `a → 1`: the anchor **is** the last observation, halflife
//! 0. `q → 0` (a level that never moves) gives `a → 0`: the anchor never updates. Both limits are
//! reached exactly, with no threshold, exactly as `τ̂² ≤ 0` is in [`level_alpha`].
//!
//! **2. `q` is identified by method of moments, from the seasonal difference.** `Δ_S y_t =
//! y_t − y_{t−S}` annihilates `s_{t mod S}` and leaves `(μ_t − μ_{t−S}) + ε_t − ε_{t−S}`. The level
//! increment over `S` disjoint steps has variance `S·σ_η²`; the two `ε` terms contribute `2σ_ε²`;
//! and at lag `S` the only shared term is `ε_{t−S}`, which enters the two differences with opposite
//! signs. So, writing `γ_0` and `γ_S` for the autocovariances of `Δ_S y` at lags 0 and `S`,
//!
//! ```text
//!   γ_0 = S·σ_η² + 2σ_ε²                 γ_S = −σ_ε²
//!   ⇒  σ̂_ε² = −γ_S            σ̂_η² = (γ_0 + 2γ_S)/S            q̂ = σ̂_η²/σ̂_ε²
//! ```
//!
//! **No free parameter appears.** `S` is the dataset's own declared season — the same integer that
//! already sets the `phase` modulus and the same integer the old rule used as the halflife
//! outright — and everything else is a moment of the history. At `S = 1` this is the textbook
//! ARIMA(0,1,1) identification, which is what makes it the right object for `solar/W`.
//!
//! **3. The two boundaries and the one clamp.** `γ_S ≥ 0` means the MoM residual-noise variance is
//! non-positive: no white component is identified, `q̂ = ∞`, `a = 1`, the anchor is persistence.
//! That is the null in the martingale direction and it is reached exactly. `γ_0 + 2γ_S ≤ 0` means
//! no level motion is identified, `q̂ = 0`, `a → 0`; there the halflife is clamped at the **history
//! length**, because an EMA whose halflife exceeds its own history cannot be distinguished from one
//! that never updates, and the history length is a property of the table rather than a chosen
//! number. When `Δ_S y` cannot be formed at all or is constant, the rule returns `None` and the
//! halflife falls back to the shipped `season`, exactly as an unidentified level in [`level_alpha`]
//! falls back to `prior_weight = 1`.
//!
//! **Why estimated and not chosen.** Every quantity above is a count or a moment of `history`. If
//! any number in this block had been picked because it scored well, the experiment would be the
//! per-series halflife search this module's own type docs refuse ([`DfConfig`] item 2) — the
//! machinery this crate exists to correct. The test of the estimator is therefore **not** the
//! scoreboard, it is clause H5: does it pick ~0 on a random walk and ~`S` on a strongly seasonal
//! series, *before* anyone looks at MASE.
//!
//! ## The criteria, and a prediction for each
//!
//! ```text
//!   H1  HEADLINE.   LocalLevel's pooled geometric MASE÷SN over FAST28 must beat the control's
//!                   0.8906 by MORE than the tier's stated resolution (0.010, BENCHFAST.md §4).
//!                   Inside 0.010 is NOT a result.
//!   H2  MARTINGALE. `martingale`, run UNCHANGED (64 seeded replicates), median ratio
//!                   must not be worse than the control's 1.2438, and the band is median <= 1.15
//!                   and p90 <= 1.53. Nothing measured all day has entered that band except the
//!                   arm that hard-set halflife to 1.
//!   H3  SOLAR.      `solar/W` has vetoed every promotion this project has attempted. The solar
//!                   family's geometric MASE÷SN must not exceed the control's.
//!   H4  CRPS.       Scored beside MASE. A MASE win bought with a CRPS loss is reported as a trade,
//!                   never as a win — GIFT-Eval ranks on both, and the seasonal anchor cost +12.4%
//!                   CRPS while LOSING MASE.
//!   H5  SANITY.     The estimated halflife's DISTRIBUTION over the 28 configs decides whether the
//!                   estimator does what the derivation says. It must be short where the series is
//!                   walk-like and long where it is strongly seasonal.
//! ```
//!
//! **PREDICTIONS, stated before the run.**
//!
//! * **H1 — predicted MARGINAL, and more likely to fail than to pass.** The FAST28 aggregate is
//!   dominated by configs whose backoff is low and whose cells are dense; there the anchor is
//!   already close enough that re-timing it moves the third digit. The place a shorter halflife
//!   pays is the walk-like tail, and the tail is 1/28 of a geometric mean each.
//! * **H2 — predicted PASS, and this is the clause the change is FOR.** `martingale` runs
//!   `SEASON = 24` on a driftless walk with no observation noise, so `γ_S` is zero in expectation,
//!   the estimator hits its `q̂ = ∞` boundary, and the anchor becomes persistence — which is the
//!   conditional mean of the generator exactly. Predicted median at or below the 1.0797 the
//!   hard-set halflife 1 scored, because halflife 1 still lags and halflife 0 does not.
//! * **H3 — predicted the one place a real gain is available, and it is a genuine prediction
//!   rather than a hope.** `solar/W` is `W-FRI` with **season 1**, so the shipped rule sets its
//!   halflife to 1 already and `SeasonalResidual` degenerated to persistence there. At `S = 1` the
//!   estimator is the ARIMA(0,1,1) identification on the raw differences of a 52-point-a-year
//!   series, and weekly solar is a noisy observation of a slowly-turning seasonal level — the one
//!   shape for which the MoM says `q̂` is SMALL and the halflife should be LONGER than 1. So
//!   `solar/W` is predicted to IMPROVE on 1.0735, and it is the first arm today with a mechanism
//!   for it. `solar/H` and `solar/10T` (backoff 0.185, 26.8 obs/cell) are predicted to move very
//!   little in either direction: their cells are dense conditionals and the anchor is not their
//!   binding constraint. The family clause therefore turns on `solar/W`.
//! * **H4 — predicted NEUTRAL-to-better.** Unlike the seasonal anchor, this change does not make
//!   the coded target more symmetric by differencing against a noisier quantity; it re-times a
//!   smoother. If CRPS degrades materially while MASE improves, the honest reading is that the
//!   anchor got noisier and the point estimate absorbed it, and that is a trade.
//! * **H5 — predicted BIMODAL.** Near-zero halflife on the walk regime and on any config whose
//!   seasonally-differenced increments show no white component; halflife of order `S` or longer on
//!   `electricity/H`, `M_DENSE/H` and the other strongly seasonal hourly configs. **If it is not
//!   bimodal — if it collapses to ~0 everywhere — the estimator is identifying the seasonal
//!   derivative as level motion and the derivation is wrong, whatever H1 says.**
//!
//! **How this fails.** H5 fails (the estimator is not estimating what the derivation says it is),
//! or H1 fails (the anchor's timing is not where the remaining MASE gap lives), or H1 passes while
//! H3 or H4 fails (the aggregate was bought from the solar family or from calibration).
//!
//! **NO DEFAULT MOVES ON THIS EVIDENCE.** The rule is reachable only through the `CASTFOLD_HALFLIFE`
//! measurement hook — the exact sibling of `CASTFOLD_READ` and `CASTFOLD_TARGET`, absent in every
//! committed run and the identity when unset — so every committed number stays reproducible. It is
//! deliberately **not** a [`DfConfig`] field: adding one would move the default-impl body that
//! `scripts/make_baseline_cache.py` parses out of this file, marking `baseline_cache.json` stale and
//! destroying the control this experiment is measured against. The field is added at the same time
//! the cache is rewritten, i.e. only if a full-30 blind adjudication promotes the rule.
//!
//! ## OUTCOME — H1 FAILED, H3 FAILED, H4 FAILED, H2 PASSED BY THE WIDEST MARGIN MEASURED ALL DAY
//!
//! FAST28, `bench_quantile`, `mean` emission, geometric mean of per-config `MASE ÷ seasonal-naive`.
//! Both arms are the same harness on the same window set; the only difference is
//! `CASTFOLD_HALFLIFE`.
//!
//! ```text
//!                              Season (control)   LocalLevel
//!   geo MASE/SN, mean                   0.8906       0.9056      H1 FAIL, +0.0150
//!   geo MASE/SN, median                 0.8561       0.8612
//!   geo MASE/SN, shrunk-median          0.8528       0.8645
//!   scaled CRPS (geo)                   0.4587       0.4659      H4 FAIL, +1.56%, worse 17/28
//!   solar family (4 configs)            1.0393       1.0547      H3 FAIL
//!   configs > 1.0                         8/28         6/28
//!   worst config                        1.1778       1.2860
//!   martingale median (64 seeds)        1.2438       1.0335      H2 PASS
//!   martingale p90                           —       1.4006      inside 1.53
//! ```
//!
//! **VALIDITY.** The control arm reproduces `scripts/baseline_cache.json` per config on **28 of
//! 28** and pools to 0.8906 / 0.8561 / 0.8528 exactly, so the instrument is the published one.
//! `cargo test -p castfold` green, 229 tests across eight targets, 0 failed.
//!
//! **H1 FAIL, by 1.5x the tier's resolution and in the direction the prediction named.** 0.9056
//! against 0.8906. It is not a tail: 17 of 28 configs get worse, 11 better, and the worst config
//! rises 1.1778 -> 1.2860. The *count* of configs worse than naive falls (8 -> 6) while the
//! aggregate rises, which is the same shape `69e48dc` found — a shorter anchor trims the extreme
//! rows and charges the median for it.
//!
//! **H2 PASS, and it is the result.** 1.2438 -> **1.0335**, p90 1.4006, both inside the
//! pre-registered band, on `martingale` run unedited. It beats the hard-set
//! `ema_halflife = Some(1.0)` arm (1.0797) measured on the same seeded series in the same run, and
//! it beats the `phase`-collapsed-and-unlagged arm (1.0277) only narrowly while collapsing
//! nothing. **The estimator reaches a better martingale null than any constant tried, without
//! being told there is a martingale.** That is the derivation working exactly as stated.
//!
//! **H3 FAIL, and the prediction was RIGHT about `solar/W` and WRONG about the family.** `solar/W`
//! (season 1, backoff 0.922, 1.6 obs/cell) IMPROVES 1.0735 -> 1.0516 and its CRPS improves
//! 0.5209 -> 0.5111 — the first arm today with a mechanism for that config and the first to move it
//! the right way. `solar/D` improves 0.8907 -> 0.8885. But `solar/H` (1.0975 -> 1.1277) and
//! `solar/10T` (1.1117 -> 1.1745) get worse, and they were predicted to *move very little* because
//! their cells are dense conditionals. They are the configs whose estimated halflife falls furthest
//! below their season (4.1 against 24, 10.7 against 144), so the anchor was re-timed hardest
//! exactly where the prediction said it would not matter. The family goes 1.0393 -> 1.0547 and the
//! clause fails.
//!
//! **H4 FAIL as a trade, and it is a trade in the losing direction.** Scaled CRPS 0.4587 -> 0.4659,
//! worse on 17 of 28. A change that loses MASE *and* CRPS is not a trade at all.
//!
//! **H5 IS THE DIAGNOSIS, AND IT REFUTES THE PREDICTION.** The predicted distribution was bimodal —
//! ~0 on walk-like series, ~`S` on strongly seasonal ones. Measured over every export (median over
//! that config's series, `CASTFOLD_HALFLIFE_PROBE=1`), it is neither: it is **systematically
//! shorter than the season, everywhere**, and shortest precisely where the series is most
//! seasonal.
//!
//! ```text
//!   season 24:  LOOP_SEATTLE/H 2.02   M_DENSE/H 1.69   ett2/H 2.11   ett1/H 3.19
//!               solar/H 4.08          SZ_TAXI/H 5.02   bitbrains_fast_storage/H 6.32
//!   season 144: solar/10T 10.68       season 288: LOOP_SEATTLE/5T 9.51
//!   season 1:   solar/W 0.91   solar/D 0.68   LOOP_SEATTLE/D 0.21   M_DENSE/D 0.30
//!   the q=inf boundary (halflife 0, anchor = last observation): covid_deaths 0.68 of its series,
//!               us_births/{D,M} and saugeenday/D all of them, ett2/D all of them
//! ```
//!
//! **The mechanism is named, and it is a defect of the model rather than of the arithmetic.**
//! `Δ_S y` annihilates a *fixed* seasonal pattern. Real seasonal shape is not fixed: its amplitude
//! and timing wander, and every bit of that wander lands in `σ̂_η²`, where the estimator reads it as
//! LEVEL MOTION and shortens the anchor to chase it. The `phase` key is what is supposed to carry
//! seasonal shape, and the estimator has no term for "the phase key will explain this" — so on a
//! strongly seasonal config it hands the anchor work the key was already doing. That is why
//! `solar/H` and `solar/10T`, the two configs with the densest conditional cells, are hurt most.
//! **The halflife is now estimated rather than chosen, and the estimate is of the wrong quantity.**
//! The object the derivation actually needs is the noise-to-signal ratio of the level against
//! *everything the key cannot explain*, which is a residual of the fitted table — the same
//! recursion `18dec6f` has on the cell axis — and not a moment of the raw series.
//!
//! **NO DEFAULT MOVES.** `ema_halflife: None` still means one seasonal period; `HalflifeRule::Season`
//! is the shipped rule and every committed number reproduces bit for bit. `CASTFOLD_HALFLIFE` is
//! absent in every committed run.
//!
//! # `HalflifeRule::KeyResidual` — pre-registration, written before any number was measured
//!
//! `11e2a4f`'s own diagnosis names this object: the halflife must be estimated from **the residual
//! the key cannot explain**, not from a moment of the raw series. This is that estimator.
//!
//! **THE DERIVATION.** The model is unchanged: `y_t = μ_t + s_t + ε_t`, `μ_t = μ_{t−1} + η_t`, and
//! the steady-state gain still solves `a² + aq − q = 0` with `q = σ_η²/σ_ε²`. Only the way `s_t` is
//! removed changes. `11e2a4f` removed it with `Δ_S`, which annihilates `s_t` **only if `s_t` is
//! fixed**; everything by which the real seasonal shape wanders was left in the difference and read
//! as level motion. Here `s_t` is removed by the model's own key instead. Let `ŝ_t` be the key's
//! estimate of the seasonal component and `z_t = y_t − ŝ_t`. Then `z_t = μ_t + (s_t − ŝ_t) + ε_t`
//! is a **pure local level**, no seasonal term left to annihilate, so the seasonal difference is no
//! longer needed and the identification collapses to the textbook ARIMA(0,1,1) one on `Δz`:
//!
//! ```text
//!   Δz_t = η_t + ε_t − ε_{t−1}        γ_0 = σ_η² + 2σ_ε²        γ_1 = −σ_ε²
//!   σ̂_ε² = −γ_1        σ̂_η² = γ_0 + 2γ_1        q̂ = σ̂_η²/σ̂_ε²
//! ```
//!
//! which is *literally* `local_level_halflife(z, 1)` — the same function, at the season-1 case it
//! already had, because deseasonalising by the key is what makes `S = 1` correct. Not one new
//! constant appears, and the wander that used to inflate `σ̂_η²` is now charged to whichever of
//! `ŝ` or `ε` actually carries it.
//!
//! **WHICH RESIDUAL, AND WHY THAT ONE.** `ŝ_t` is the leave-one-out mean of the anchor deviation
//! `y_t − anchor_t` over the key cell `(global bin of anchor_t, phase of t)`, backing off to the
//! phase marginal and then to zero, the same ladder the tables use. Three choices, each with a
//! reason and each falsifiable:
//!  * **The deviation, not the raw level.** `dev` is what the cells actually code once the anchor
//!    is subtracted, so its phase profile is the key's seasonal shape and nothing else.
//!  * **`global × phase`, NOT `global × deviation × phase`.** The `deviation` axis is the anchor's
//!    own tracking error. Conditioning on it would let `ŝ` absorb the level motion we are trying to
//!    measure, and the estimator would then report "the level never moves" on every config — the
//!    degenerate fixed point. `global × phase` is the largest sub-key that is a function of the
//!    LEVEL REGIME and the PHASE only, which is exactly the seasonal amplitude/timing wander that
//!    `Δ_S` could not annihilate. **The one-step prediction residual is the wrong object** for the
//!    same reason: an innovation is white by construction, and identifying `q` off white noise
//!    returns "no level motion" whatever the truth is.
//!  * **Leave-one-out.** A cell mean that includes its own row explains itself, which would deflate
//!    `σ̂_ε²` hardest exactly where cells are sparse. `(Σ − x)/(n − 1)` costs nothing and removes it.
//!
//! **THE FIXED POINT, AND HOW MANY TURNS OF IT.** `ŝ` depends on the anchor, the anchor depends on
//! the halflife, the halflife is estimated from `ŝ` — an EM-shaped map `h ↦ T(h)`. It is started at
//! `h⁰ = season`, the incumbent, so the **first** iterate is taken at exactly the control's anchor.
//! The map is then applied a **fixed two times**, decided here and not adjustable: a fixed small
//! count is auditable and a tolerance tuned until the score moves is not. Two rather than one
//! because one turn is evaluated only at the incumbent's anchor and cannot show whether the map
//! moves the estimate anywhere stable; two is the smallest number that can. The trajectory to eight
//! turns is printed by the probe so oscillation is visible whether or not it is acted on.
//!
//! **CRITERIA, EACH WITH A PREDICTION.**
//!  * **K1 — headline.** Pooled geometric MASE÷SN on FAST28 beats `0.8906` by more than the tier's
//!    0.010 resolution. *Predicted: fails or ties.* `11e2a4f` lost 0.0150 by re-timing the anchor on
//!    exactly the configs that did not want it re-timed; repairing that recovers ground rather than
//!    winning new ground, and the incumbent constant is not obviously beatable on the pool.
//!  * **K2 — martingale.** `martingale`, unedited, 64 seeds: median ≤ 1.15 and p90 ≤
//!    1.53. *Predicted: passes.* On a walk the phase cells hold noise, the leave-one-out profile is
//!    ≈ 0, `z ≈ y`, and the estimator reduces to the S=1 local-level rule that reached 1.0335.
//!  * **K3 — solar.** Family, and `solar/W`, `solar/H`, `solar/10T` individually. *Predicted:
//!    `solar/W` keeps `11e2a4f`'s 1.0516 (season 1: one phase, so the key removes nothing and the
//!    rule is unchanged there), and `solar/H`/`solar/10T` recover toward their `Season` numbers
//!    1.0975 / 1.1117.* This is the clause the task exists for.
//!  * **K4 — CRPS beside MASE.** Scaled CRPS must not be worse than the control's 0.4587.
//!    *Predicted: recovers most of `11e2a4f`'s +1.56%.*
//!  * **K5 — THE DISTRIBUTION, and it is the clause that decides whether the mechanism is
//!    understood.** The estimated halflife must **INVERT** relative to `11e2a4f`'s probe: **LONG
//!    where the key is strong, SHORT where it is weak.** Numerically: `solar/H` up from 4.08 toward
//!    24, `solar/10T` up from 10.7 toward 144, `M_DENSE/H` and `LOOP_SEATTLE/H` up from 1.69/2.02;
//!    `solar/W` (0.91), `solar/D` (0.68), `LOOP_SEATTLE/D` (0.21) and the structureless configs
//!    (`us_births`, `saugeenday/D`, `ett2/D` at 0) all stay short. **If the distribution does not
//!    invert, the mechanism is not what `11e2a4f` said it was and the headline is irrelevant.**
//!
//! **MEASURED — K5 IS REFUTED AND THE SWEEP WAS NOT RUN.** The distribution does not invert. It
//! moves the SAME way `11e2a4f`'s did, harder, all the way onto the boundary, and hardest exactly
//! where the key is strongest. `CASTFOLD_HALFLIFE_PROBE=1`, median over each config's series,
//! `local` = `11e2a4f`'s rule, `t2` = the two turns this rule takes:
//!
//! ```text
//!   config              season   local     t2     predicted t2
//!   solar/H                 24   4.084  0.000     up toward 24
//!   solar/10T              144  10.677  0.000     up toward 144
//!   M_DENSE/H               24   1.692  0.000     up
//!   LOOP_SEATTLE/H          24   2.016  0.000     up
//!   ett1/H                  24   3.185  0.000     up
//!   LOOP_SEATTLE/5T        288   9.505  0.557     up
//!   solar/W                  1   0.905  0.905     unchanged  ✓ (S=1: the rules coincide)
//!   solar/D                  1   0.683  0.683     unchanged  ✓
//!   LOOP_SEATTLE/D           1   0.205  0.205     unchanged  ✓
//! ```
//!
//! Every season-1 config is bit-identical to `LocalLevel`, which is right and is the only part of
//! the prediction that held: at `S = 1` there is one phase, the key removes nothing, and the two
//! rules are the same estimator. **Every seasonal config collapses to halflife 0** — the anchor
//! becomes the last observation on 82% of `LOOP_SEATTLE/H`'s series, 90% of `M_DENSE/H`'s and 100%
//! of `solar/H`'s and `solar/10T`'s. K1, K3 and K4 were not measured: an arm that sets the anchor
//! to the last observation on every dense seasonal config is `15c3e3d`'s `halflife = 1` with extra
//! steps, and spending 500 s of sweep on it would buy a number, not a fact.
//!
//! **WHY, AND IT IS STRUCTURAL.** Deseasonalising by the key replaces `Δ_S` with `Δ_1`, and `Δ_1`
//! has no protection against a seasonal term at all. `σ̂_ε² = −γ_1(Δz)`, and a residual sinusoid of
//! amplitude `A` contributes `+A²cos(2π/S)/2` to `γ_1` — POSITIVE. So `σ̂_ε² ≤ 0` and the estimator
//! lands on the martingale boundary unless `ŝ` removes the seasonal to well inside `σ_ε`. On the
//! synthetic case in `phasefold_test` that is 0.7% of the seasonal swing; a cell mean over
//! ~15 rows whose amplitude drifts within the cell misses by ~4%. **The estimator does not degrade
//! gracefully as `ŝ` gets worse — it falls off a cliff, and the cliff is on the side that makes a
//! seasonal config look like a martingale.** `Δ_S`'s whole value was being *unable* to be wrong in
//! that direction: it annihilates the seasonal exactly, at the cost of charging the wander to
//! `σ̂_η²`. Trading an exact annihilation with a known bias for an approximate one with an unbounded
//! discontinuity is a bad trade, and it is a bad trade independently of how `ŝ` is built.
//!
//! Two things were learned that survive. **The iterates converge, and fast** — `t2 ≈ t3 ≈ t4 ≈ t8`
//! on every config in the probe, no oscillation anywhere — so the fixed point exists and two turns
//! reach it; the chicken-and-egg is not what defeats this. And **the level-regime centring is
//! mandatory**: without it `ŝ` carries `E[μ − anchor | regime]`, a piecewise-constant function of
//! the level, and subtracting it removes the level motion being measured. That is recorded in the
//! code because the next attempt will otherwise rediscover it.
//!
//! # `HalflifeRule::KeyResidualSeasonal` — registered above, then run. K5 FAILS AGAIN, SOFTLY.
//!
//! The repair registered at the bottom of this block was implemented and measured: same `ŝ`, same
//! two turns, `Δ_S` of the key residual instead of `Δ_1` of it. **Every criterion K5 named as a
//! mechanism check was met except the one that decides it.** The boundary collapse is gone, the
//! `S = 1` reduction is exact, the iterates converge — and the distribution still does not invert.
//!
//! ```text
//!   config                season   local      d1       s2   s2/local
//!   solar/H                   24   4.084   0.000    4.402      1.08     predicted: toward 24
//!   solar/10T                144  10.677   0.000   11.061      1.04     predicted: toward 144
//!   M_DENSE/H                 24   1.692   0.000    1.895      1.12
//!   LOOP_SEATTLE/H            24   2.016   0.000    2.302      1.14
//!   LOOP_SEATTLE/5T          288   9.505   0.557   10.166      1.07
//!   SZ_TAXI/H                 24   5.021   0.795    6.167      1.23
//!   bitbrains_fast_storage/H  24   6.321   0.727    7.430      1.18
//!   ett1/H                    24   3.185   0.000    3.312      1.04
//!   solar/W                    1   0.905   0.905    0.905      1.00     ✓ exact, all three rules
//!   solar/D                    1   0.683   0.683    0.683      1.00     ✓
//!   LOOP_SEATTLE/D             1   0.205   0.205    0.205      1.00     ✓
//! ```
//!
//! **WHAT THE REPAIR DID FIX, AND IT IS EXACTLY WHAT WAS ARGUED.** `s_zero` is 0.000 on every
//! seasonal config: not one series lands on the martingale boundary, against 100% of `solar/H` and
//! `solar/10T` under `Δ_1`. `Δ_S` is unable to be wrong in that direction and it wasn't. Every
//! season-1 config is bit-identical across all three rules, confirming the `S = 1` reduction is a
//! reduction and not an approximation — `solar/W`, the config that has vetoed every promotion this
//! project has attempted and the one arm today that moved it the right way, is untouched at 0.905.
//! The iterates converge monotonically from above and settle by the second turn (`s2 ≈ s3 ≈ s4 ≈
//! s8` everywhere, no oscillation), so the pre-registered count of two is right for the second time.
//! The martingale, run UNEDITED under `CASTFOLD_HALFLIFE=keys`, **PASSES**: median 1.0433, p90
//! 1.4006, against the band ≤ 1.15 / ≤ 1.53 and the control's 1.2438. It is 0.0098 behind
//! `11e2a4f`'s 1.0335 and comfortably inside.
//!
//! **AND IT IS STILL NOT THE PREDICTED DISTRIBUTION, WHICH IS THE POINT.** K5 demanded `solar/H`
//! move *toward 24* and `solar/10T` *toward 144*. They move to 4.40 and 11.06 — which is where
//! `LocalLevel` already was. Across every seasonal config the effect is a uniform **+4% to +23%**,
//! median about +10%. The halflife remains, in `11e2a4f`'s own words, *systematically shorter than
//! the season everywhere, and shortest where the series is most seasonal*: `M_DENSE/H` 1.9 and
//! `LOOP_SEATTLE/H` 2.3 against a season of 24. K1, K3 and K4 were not run. A rule that is a +10%
//! perturbation of an arm that scored 0.9056 against the control's 0.8906 cannot reach 0.8806, and
//! FAST28's resolution is 0.010; the sweep would buy a number already implied.
//!
//! **THE FINDING, AND IT IS WORTH MORE THAN THE SCORE WOULD HAVE BEEN.** Seasonal wander is real,
//! is what the key can absorb, and is worth about **10%** of the anchor's timescale — not the 6x
//! (`solar/H`) or 13x (`solar/10T`) that `11e2a4f`'s H5 diagnosis required. That diagnosis is
//! therefore **directionally right and quantitatively refuted**: charging *all* of the
//! key-explainable wander to the key, which is the most this mechanism can ever do, closes a tenth
//! of the gap it was invoked to explain. Whatever makes the estimated halflife short on dense
//! seasonal configs, it is not that the phase key's work is being handed to the anchor. Two
//! estimators built on that premise have now failed, one on the boundary and one on the magnitude,
//! and the premise is what they have in common.
//!
//! **AND THE CORRECTION CHANGES SIGN.** On the exported configs `Δ_S`-on-residual is uniformly
//! LONGER than `LocalLevel`; on the synthetic in `phasefold_test`, where the truth is a
//! halflife of about 17, it is SHORTER — 8.18 against 11.69. Subtracting `ŝ` does not only remove
//! wander, it injects the cell mean's own estimation noise, and that noise is shared between `t`
//! and `t+S` (same phase, often the same level regime) — precisely the lag the moment condition
//! reads. So the correction's sign depends on the sampling density of the cells. A mechanism that
//! cannot hold its sign is not the mechanism that explains a 6x discrepancy, and this is the second
//! independent reason to stop.
//!
//! **STOP HERE.** No third variant of this. The next object is not a better way to remove the
//! seasonal before the moment conditions: the moment conditions themselves assume the level is the
//! only thing moving, and on these configs something else is. `n_eff` remains the registered next
//! object and is untouched by all of this.
//!
//! **WHAT THE `Δ_1` ATTEMPT REGISTERED, AND WHICH IS NOW RUN.** The object `11e2a4f` named is still
//! right — the noise-to-signal ratio of the level against what the key cannot explain — but it must
//! be reached **without giving up the seasonal difference**. `Δ_S` of the KEY RESIDUAL, not `Δ_1` of
//! it, keeps both properties: the seasonal is annihilated exactly *and* the wander has already been
//! charged to `ŝ`. That is one line's difference from what is here. It was registered here, and the
//! block above is what it measured.
//!
//! # PRE-REGISTRATION — `n_eff`, the effective sample size, and why the SERIAL half is refuted on
//! # the algebra before it is measured
//!
//! Every weight in this crate is a function of the raw count `n`: `w = n/(n+α)`. `18dec6f` showed
//! `α` is not free — it is the level's noise-to-signal ratio `σ̂²/τ̂_l²` — and shipped that behind
//! [`Read::SignalRatio`]. **`n` was never questioned.** A cell's `n` observations are not
//! independent draws: at L0 the key is `[global, deviation, phase, horizon]`, so every observation
//! in one cell shares a phase and a horizon and they are separated by **at least one season** in
//! target time. They are a subsample of one autocorrelated series and the count rule has treated
//! them as independent in every number this project has published.
//!
//! The classical repairs are two, and they are **not** the same object:
//!
//! ```text
//!   SERIAL     n_eff = n · (1−ρ)/(1+ρ)                       AR(1)-like, ρ the lag-1 correlation
//!              n_eff = n / (1 + 2Σ_k (1−k/n) ρ_k)            the general summed form
//!   CLUSTERED  n_eff = n / (1 + (n−1) ρ_ICC)                 exchangeable / compound symmetry
//! ```
//!
//! ## The derivation, stated before measuring: the serial form is an `α`-RESCALE and nothing else
//!
//! Both serial forms are **linear in `n`** — the deflation factor `φ` does not depend on `n`. So
//!
//! ```text
//!   w = n_eff/(n_eff + α) = nφ/(nφ + α) = n/(n + α/φ)
//! ```
//!
//! **A serial `n_eff` with a per-level `ρ` is exactly [`Read::SignalRatio`] with `α` multiplied by
//! `1/φ`.** It is a reparametrisation, not a new mechanism. It still saturates at `w → 1` as
//! `n → ∞`, which is the property `aefbc59`/`fb9413b` identified as the cause of the pooling
//! failure — *"estimating α changes which finite number sits in the denominator; it does not change
//! that `n` dominates it."* The serial deflation changes which finite number sits in the
//! denominator. **It is the same class of move, and `18dec6f` already measured that class:** on the
//! martingale it moved backoff 0.8000 → 0.4360 and `prior_weight` by ×2150, and on FAST28 it moved
//! the headline 0.8906 → 0.8926 — one fifth of the tier's 0.010 resolution, in the wrong direction.
//!
//! The **clustered** form is a different object and the distinction is the whole point:
//! `n_eff = n/(1 + (n−1)ρ)` is **bounded above by `1/ρ`**, so `w → (1/ρ)/((1/ρ) + α) = 1/(1 + αρ)`
//! **and does not saturate at 1**. That is the weight the pooling diagnosis asked for. It is
//! reached from the *same* between/within decomposition [`level_alpha`] already computes, read on
//! the series axis: `ρ_ICC = τ̂²/(τ̂² + σ̂²) = 1/(1 + α_l)`.
//!
//! ## What `ρ` is here, and how it is estimated from the table
//!
//! **Choice, stated before measuring: the general summed form truncated at `K = 1`, with the AR(1)
//! closed form reported beside it as the GENEROUS bound.** Reason: the within-cell sequence is not
//! AR(1) in cell-time — it is the `S`-subsampled residual of an EMA-filtered process — so the AR(1)
//! covariance structure is assumed, not derived. With ~15 observations per occupied cell only `ρ_1`
//! in cell-time is estimable at all, and at `K = 1` the general form is
//! `n_eff = n/(1 + 2ρ_1(1 − 1/n))`. The AR(1) form deflates HARDER at the same `ρ` (at `ρ = 0.3`:
//! `φ = 0.54` against `0.65`), so quoting it too means a kill measured under it is a kill under the
//! most favourable arithmetic available.
//!
//! `ρ` is estimated from the fold itself, per L0 cell, in fold order — which for a fixed
//! `(phase, horizon)` is increasing target time. Per cell the probe accumulates `n_i`, `Σy`, `Σy²`
//! and the lag product `L_i = Σ y_t y_{t−1}` over the `n_i − 1` adjacent pairs, and reports
//! `ρ̂_i = (L_i − (n_i−1)m_i²)/(Σy² − n_i m_i²)`. Pooled, mass-weighted, `ρ̂ = Σnum / Σden`.
//!
//! **And this is the second half of the refutation, also on the algebra.** `Σ y_t y_{t−1}` is a sum
//! over **adjacent pairs of rows**, not over rows. `psum`, `psq`, `pcnt` merge with `+` and unlearn
//! with `−` because they are row sums; adjacency is *destroyed* by an arbitrary merge, so two
//! models fitted on complementary halves of one series lose exactly the straddling pair in every
//! cell and land on a different `ρ̂` from one model fitted on the whole. A per-cell serial `ρ`
//! therefore **cannot be made bit-exact under merge**, and the standing gate requires bit-exact.
//! The only serial `ρ` that survives the merge algebra is one estimated per level or globally — and
//! a per-level `ρ` is precisely the case the paragraph above proves is an `α`-rescale. **The serial
//! deflation is either a reparametrisation or it is not mergeable. There is no third arm.**
//!
//! ## THE MAGNITUDE BAR, set before measuring
//!
//! Solo-path mean backoff is 0.3539. Under `α = 8` that is a mass-weighted `n̄ ≈ 14.6`. Deflating by
//! `φ` moves mean backoff to `8/(14.6φ + 8)`:
//!
//! ```text
//!   φ = 1.00  →  backoff 0.354   (the incumbent)
//!   φ = 0.70  →  backoff 0.439    a 1.43x α-rescale — inside the range 18dec6f measured
//!   φ = 0.50  →  backoff 0.523
//!   φ = 0.33  →  backoff 0.624    a 3x α-rescale — the edge of that range
//!   φ = 0.15  →  backoff 0.785
//! ```
//!
//! > **K1 THE MAGNITUDE PROBE, first and cheapest, and it decides everything else.** The mass-
//! > weighted `n_eff/n` over the FAST configs must be **`φ ≤ 0.33` (`ρ ≥ 0.50`)** under the
//! > registered `K = 1` rule for the serial arm to be outside the `α`-range `18dec6f` already
//! > measured to be worth 0.0020. **If `φ > 0.70` (`ρ < 0.18`) the mechanism supplies a <1.43x
//! > `α`-rescale, is strictly inside a family already measured to be worth a fifth of resolution,
//! > and is KILLED WITHOUT A SWEEP.** Between 0.33 and 0.70 the sweep is run.
//! >
//! > *Predicted: FAILS, and by a lot.* Two structural reasons, both registered here. (i) The target
//! > under [`TargetCoding::AnchorResidual`] is `y_τ − m_l`, the residual of an EMA whose halflife is
//! > **one season**, sampled within a cell at lag **one season**. The anchor is a high-pass filter
//! > at exactly the cell's own sampling frequency: the component that would create within-cell
//! > serial correlation is the component the anchor was built to remove. (ii) An EMA residual is a
//! > differencing-like operator and carries NEGATIVE lag-1 correlation on a random-walk-plus-noise.
//! > So on the dense seasonal configs `ρ ≤ 0` is predicted — `φ ≥ 1`, an INFLATION — and the
//! > mechanism runs backwards where it was invoked.
//! >
//! > **K1b, the escape hatch, measured in the same pass.** If `ρ` varies enough ACROSS cells the
//! > deflation is not a pure `α`-rescale even though it is linear in `n`. Registered threshold:
//! > interquartile range of the per-cell `ρ̂` ≥ 0.25. *Predicted: the spread is large but it is
//! > sampling noise on `n_i ≈ 15`, not signal — `sd(ρ̂) ≈ 1/√n ≈ 0.26` under the null — so the
//! > spread cannot be distinguished from noise and cannot be spent.* This is the same null
//! > [`level_alpha`] reaches with `τ̂² ≤ 0`.
//!
//! > **K2 HEADLINE.** Pooled geometric MASE÷SN on FAST28 must beat **0.8906** by more than 0.010.
//! > *Predicted: not reached, and not run if K1 fails.*
//!
//! > **K3 MARTINGALE.** `martingale` UNEDITED. Control 1.2438; band median ≤ 1.15,
//! > p90 ≤ 1.53. *Predicted: PASSES if run — deflating `n` moves weight off noisy cells toward the
//! > prior, which is the direction that helped `11e2a4f` (1.0335) and `3f07c9a` (1.0433). This
//! > clause is not the binding one and passing it would not be evidence for the mechanism.*
//!
//! > **K4 THE C4 CONFIGS, and the mechanism predicts them specifically.** `us_births/M` 1.0832,
//! > `solar/W` 1.0735, `solar/H` 1.0975. *Predicted, and this is the SHARP one:* **`season = 1`
//! > configs deflate MOST and dense seasonal configs deflate LEAST or inflate.** At `S = 1` there
//! > is one phase, so a cell's observations are CONSECUTIVE in time and `ρ` is the raw lag-1
//! > autocorrelation of the anchor residual — the largest `ρ` anywhere in the benchmark. `solar/W`
//! > and `us_births/M` are both `S = 1`; `solar/H` is `S = 24`. So the mechanism is predicted to
//! > reach **two of the three C4 configs and to miss the third by construction**. If instead
//! > `solar/H` deflates as hard as `solar/W`, the phase-lag account of `ρ` is wrong and the
//! > measurement means something other than what it is being read as.
//!
//! > **K5 CRPS BESIDE MASE.** Reported on every config, both arms. Several arms have bought one and
//! > lost the other.
//!
//! **Gate.** Default OFF, reachable only through an env value, never a `DfConfig` field — the
//! baseline cache locates the defaults by a literal string search over the `Default` body and a doc
//! comment naming that string earlier in the file marks the cache stale. `n_eff` is derived state
//! and would be recomputed at fit/merge/unlearn beside `alpha`, never carried across a merge.
//! Unlike the halflife it does **not** feed the schema — it changes weights, not
//! `global_edges`/`dev_edges` — so two models differing only in `n_eff` are predicted to MERGE
//! rather than be refused, and that is verified rather than assumed.
//!
//! ## K1 FAILED. THE SERIAL DEFLATION DOES NOT EXIST AT THE REQUIRED MAGNITUDE, AND ON HALF THE
//! ## BENCHMARK IT RUNS BACKWARDS. NO SWEEP WAS RUN.
//!
//! `CASTFOLD_NEFF_PROBE=1`, [`DirectFold::serial_rho_probe`] over all 42 readable exports, cells
//! mass-weighted within each config and configs weighted by cell count.
//!
//! ```text
//!                        registered bar          measured        verdict
//!   phi_k1  median       ≤ 0.33 to matter          0.8940         FAIL  — a 1.12x α-rescale
//!   phi_ar1 median       (generous bound)          0.8774         FAIL  — a 1.14x α-rescale
//!   phi_k1  ≤ 0.33                                  0 of 38       FAIL
//!   phi_ar1 ≤ 0.33       generous bound             3 of 38       FAIL
//!   phi     > 0.70       registered KILL line      29 of 38       KILL
//!   phi     > 1.00       INFLATES — backwards      18 of 38
//!   rho     median                                  0.0450
//!   rho     q25 / q75                       −0.1899 / 0.2018
//! ```
//!
//! **The kill line was crossed by 29 of 38 configs and the median sits at 0.89 against a 0.33 bar.**
//! The registered arithmetic then reads directly: at `φ = 0.89` mean solo backoff moves 0.3539 →
//! 0.3767. `18dec6f` moved backoff by 0.36 ABSOLUTE on the martingale and bought 0.0020 on FAST28.
//! This moves it by 0.023 and is the same class of move. **K2, K3, K4 and K5 were not run.** A sweep
//! here would buy a number the probe already implies, which is the call `11e2a4f` and `3f07c9a`
//! both made and the reason each of them cost an hour instead of a day.
//!
//! **THE PREDICTED SIGN WAS RIGHT AND THE PREDICTED CAUSE WAS WRONG, WHICH IS THE FINDING.** The
//! registration predicted `ρ ≤ 0` on dense seasonal configs — the anchor is a high-pass filter at
//! the cell's own sampling frequency — and predicted `S = 1` configs would deflate MOST, because at
//! one phase a cell's members are consecutive in time. **Both halves are refuted by the same
//! column.** `ρ` is not sorted by season at all. It is sorted by `n̄`, the cell occupancy:
//!
//! ```text
//!   every config with ρ̂ < 0 has n̄ < 6.  No config with n̄ > 8 has ρ̂ < −0.09.
//!   SZ_TAXI/H     n̄ 3.43  ρ̂ −0.223     −1/(n̄−1) = −0.412
//!   solar/W       n̄ 3.17  ρ̂ −0.190     −1/(n̄−1) = −0.461
//!   us_births/M   n̄ 3.07  ρ̂ −0.102     −1/(n̄−1) = −0.483
//!   electricity/H n̄ 72.1  ρ̂ +0.271     −1/(n̄−1) = −0.014
//! ```
//!
//! **That is the small-sample bias of the sample autocorrelation, `E[ρ̂₁] ≈ −1/(n−1)`, and not a
//! property of the series.** On a cell holding three observations the lag-1 correlation is
//! mechanically negative whatever the data does, and half this benchmark's configs hold three
//! observations per occupied cell. Bias-corrected, `ρ` is modestly POSITIVE roughly everywhere,
//! about +0.05 to +0.4, giving `φ_ar1 ≈ 0.43…0.90` — which still does not reach the bar, and now
//! fails it without the excuse of a sign error.
//!
//! **This is a second, independent refutation, and it is the more important one.** The quantity the
//! serial mechanism needs is estimated on `n_i ≈ 3` samples. Its standard error under the null is
//! `≈ 1/√n̄ ≈ 0.57` and its bias is `≈ −0.48`. **A deflation whose estimator's bias is larger than
//! the effect it is looking for cannot be spent**, and that is true independently of what `ρ` is.
//! K1b's escape hatch dies on the same fact: the per-cell `ρ̂` interquartile range clears the
//! registered 0.25 on nearly every config (`solar/H` −0.112/+0.821), but at `n̄ ≈ 3–30` that spread
//! is exactly what sampling noise alone produces. It is the null [`level_alpha`] reaches at
//! `τ̂² ≤ 0`, reached again on a different axis.
//!
//! **K4, THE C4 CONFIGS, ANSWERED AND AGAINST THE MECHANISM.** `solar/H` (S=24) `φ_k1 = 0.867`,
//! `solar/W` (S=1) `1.405`, `us_births/M` (S=12) `1.160`. **Two of the three INFLATE.** The
//! mechanism was invoked because "a cell whose `n` is inflated by autocorrelation is over-trusted,
//! and over-trust where the cell is noise is exactly the C4 failure" — and on two of the three C4
//! configs the estimated `n_eff` says the cell is UNDER-trusted and should be trusted MORE. Those
//! two are `n̄ ≈ 3.1`, so the sign is the bias artefact above rather than a finding about the data;
//! but a mechanism that cannot be read on the configs it was invoked to explain, because its
//! estimator is degenerate exactly where those configs live, is not the explanation of C4. **The
//! C4 tail is sparse cells. Every estimator this project has tried to point at it has been defeated
//! by the sparsity rather than by the question.**
//!
//! **AND THE MERGE ALGEBRA REFUSES IT ANYWAY, WHICH WAS SETTLED AS A COUNT AND NOT AN ARGUMENT.**
//! `tests/phasefold_test.rs::the_lag_product_is_a_pair_sum_and_therefore_does_not_merge` asserts
//! it. The pair count in a shard is `N − K`, so two shards contribute `N − (K₁ + K₂)` pairs against
//! the whole series' `N − K`, and `K₁ + K₂ > K` whenever any cell is occupied in both — which is
//! nearly every cell. **A per-cell serial `ρ` is not bit-exact under merge and no accumulator can
//! make it so, because the missing pair's two rows are in different shards.** The merge itself is
//! still permitted and order-free — `n_eff` changes weights, not `global_edges`/`dev_edges`, so the
//! predicted answer to "do two models differing only in `n_eff` merge" is YES, verified in the same
//! test — but the *value* it lands on is not the value a single fold would produce.
//!
//! **WHAT SURVIVES, AND IT IS THE HALF THAT WAS ALWAYS THE POOLING UNLOCK.** The serial arm is dead
//! twice over: as a per-level rule it is algebraically an `α`-rescale of 1.12x, and as a per-cell
//! rule it is not mergeable. **The CLUSTERED arm is untouched by everything above and is now the
//! registered next object.** It is a different algebraic species and that is the entire point:
//! `n_eff = n/(1 + (n−1)ρ_ICC)` is **bounded by `1/ρ`**, so `w → 1/(1 + αρ)` and **does not
//! saturate at 1** — which is precisely what `aefbc59`/`fb9413b` demanded of a fix for pooling and
//! what no serial form can supply. It needs no lag product and no new pair statistic: `ρ_ICC` is
//! `τ̂²/(τ̂² + σ̂²) = 1/(1 + α_l)`, read off the between/within decomposition [`level_alpha`] already
//! computes from `sum`, `cnt` and `psq` — all row sums, all bit-exact under merge and unlearn. Read
//! on the SERIES axis rather than the level axis it is the clustered deflation for pooling; read on
//! the level axis as it already stands it is a one-line change to [`DirectFold::lambda`] with no
//! new state at all. **Nothing in this commit's refutation touches it, and it should be measured
//! against the pooling arm's +31.9%, not against the solo headline.**
//!
//! # PRE-REGISTRATION — the CLUSTERED `n_eff`, and the correction to what was registered above
//!
//! ## THE LEVEL-AXIS FORM REGISTERED ABOVE IS SELF-REFERENTIAL AND MUST NOT BE MEASURED
//!
//! The block above proposed `n_eff = n/(1 + (n−1)ρ_ICC)` with `ρ_ICC = 1/(1 + α_l)` read on the
//! **level** axis, on the grounds that it is bounded by `1/ρ` and therefore does not saturate.
//! **That is a derivation error and it is retracted here before it is measured.** The
//! non-saturation is real; it is bought by charging the same variance component twice.
//!
//! [`level_alpha`] fits the one-way random-effects model `y_ij = μ + a_i + e_ij`, `var(a) = τ²`,
//! `var(e) = σ²`, `α = σ²/τ²`. The posterior mean of `a_i` given the cell's `n` observations has
//! precision `1/τ² + n/σ²`, so the weight on the cell mean is
//!
//! ```text
//!   (n/σ²) / (1/τ² + n/σ²)  =  n / (n + σ²/τ²)  =  n / (n + α)
//! ```
//!
//! **`w = n/(n+α)` IS the BLUP, exactly, for every `n` and every `α`.** It is already the optimal
//! weight *under precisely the compound-symmetry structure `ρ_ICC` describes* — because the
//! within-cell exchangeable correlation `τ²/(τ²+σ²)` is **generated by `a_i`**, and `a_i` is the
//! estimand, not a nuisance. Deflating `n` by it discounts the signal as though it were noise.
//! Verified numerically at `α ∈ {0.5, 8, 50}`, `n ∈ {1, 3, 15, 100, 10⁴}`: `n/(n+α)` reproduces the
//! BLUP to every digit, and the deflated weight converges to `(1+α)/(1+2α)` — `9/17 = 0.529` at
//! `α = 8`, against the BLUP's 0.9992 at `n = 10⁴`. **The "ceiling" is a pure function of `α` with
//! no data in it: it is a hand-set cap wearing an estimator's clothes**, which is the objection
//! `e9e6687` raised to the Witten–Bell `D` and the reason that read was refused.
//!
//! So the wall is not a defect of the weight. On the level axis `w → 1` as `n → ∞` **because that
//! is correct**: given unboundedly many independent draws of one cell, the cell mean *is* known.
//!
//! ## THE CORRECT CLUSTERED FORM IS ON THE NESTING, AND IT IS AVAILABLE ON THE SOLO PATH
//!
//! The clustered deflation needs a grouping that is a **nuisance** rather than the estimand. The
//! brief names the series axis, and on the pooled path that is right — but on the **solo path
//! `m = 1`** and `n/(1+(n−1)·1) = 1` collapses every cell to one observation. The series-axis form
//! has no solo expression at all.
//!
//! It does have one, and the ladder already contains it. **The coarse rungs are clustered samples
//! and their clusters are the finer cells:**
//!
//! ```text
//!   L1 [g,p,h]  holds rows from up to n_deviation = 4  L0 cells
//!   L2 [p,h]    holds rows from up to n_global    = 8  L1 cells
//!   L3 [p]      holds rows from up to max_horizon = 48 L2 cells
//! ```
//!
//! When the ladder backs off to L2, it wants the precision of the L2 cell mean as an estimate of
//! the L2 cell's true mean. The L1 sub-effects inside it are **not** what L2 is estimating — L2
//! estimates the marginal over the L1 population — so they are a finite-sample nuisance and they
//! inflate that mean's variance exactly as clustering does:
//!
//! ```text
//!   n_eff(l, i) = n_i / (1 + (m̄_i − 1) ρ_{l−1}),   m̄_i = n_i / C_i,  C_i = occupied children
//!   ρ_{l−1}     = 1/(1 + α_{l−1}),                  α_{l−1} = level_alpha(child table)
//! ```
//!
//! This is **not** self-referential: `ρ` comes from the CHILD level's decomposition and `α` from
//! the parent's, so no variance component is charged twice. It needs no new state — [`level_alpha`]
//! already reads `sum`, `cnt` and `psq`, all row sums, all bit-exact under merge and unlearn, and
//! `C_i` is a count of occupied children, also a row-derived quantity. `α_{l−1} = ∞` (the child
//! level explains nothing) gives `ρ = 0` and no deflation at all — **the null reached exactly, with
//! no threshold**, the same edge [`level_alpha`] already has.
//!
//! Substituting `m̄ = n/C` and letting `n → ∞` at fixed `C`:
//!
//! ```text
//!   w = n / (n(1 + αρ/C) + α(1 − ρ))   →   CEILING = 1/(1 + αρ/C)
//! ```
//!
//! **The ceiling is a function of `ρ` and `C`, both read from the table.** That is the property no
//! serial form and no level-axis form can supply.
//!
//! **L0 has no children, so `n_eff = n` at L0 and [`DfStep::backoff`] — which reports `1 − w₀` — is
//! bit-identical.** This arm cannot move the backoff column at all. It discounts only where the
//! backed-off mass LANDS. That is a sharp and unusual signature and it is the clause to check.
//!
//! ## THE BAR, set before measuring
//!
//! > **C1 THE CEILING PROBE, first and cheapest.** Per config and per rung, report `ρ_{l−1}`, `C̄`,
//! > the mass-weighted `n_eff/n`, and the ceiling `1/(1 + αρ/C̄)` at the shipped `α = 8`.
//! > **Registered bar: median ceiling ≤ 0.90 on at least the L1 and L2 rungs, AND a mass-weighted
//! > mean weight change ≥ 0.05 absolute on the ladder. If the ceiling is > 0.97 everywhere it is
//! > the same wall in new clothes and the arm is KILLED WITHOUT A SWEEP.**
//! >
//! > *Predicted: the cap bites at L1 and vanishes at L3, monotonically in `C`.* At `α = 8`,
//! > `ρ₀ ≈ 1/9`, `C₁ ≤ 4`: `αρ/C = 0.22`, ceiling `0.82` — material. At L3, `C ≤ 48`:
//! > `αρ/C ≈ 0.019`, ceiling `0.98` — nothing. So the arm is predicted to PASS C1 at L1, fail it at
//! > L3, and the whole effect is predicted to live on configs whose ladder actually fires.
//!
//! > **C2 SOLO HEADLINE**, against 0.8906 on FAST28, 0.010 resolution. *Predicted: within
//! > resolution, and this is a prediction against the arm.* `backoff` is bit-identical by
//! > construction, so the only configs that can move are those where the backed-off mass is large
//! > AND lands on a rung with few occupied children.
//!
//! > **C3 THE C4 CONFIGS, per config, before measuring.** `solar/H` backoff 0.011, 26.8 obs/cell —
//! > the ladder never fires, so **`solar/H` is predicted to move by < 0.002, essentially not at
//! > all**, and if it moves a lot the estimator is not doing what the derivation says. `solar/W`
//! > backoff 0.683–0.895, 1.6 obs/cell, 22.6% empty primaries — the ladder fires hardest here, so
//! > **`solar/W` is predicted to move MOST of the three**, direction unknown because discounting a
//! > coarse rung pushes weight further down the ladder toward the prior. `us_births/M` at 3.07
//! > obs/cell sits between them. *This is the clause that distinguishes the mechanism from a
//! > perturbation, and it is stated before the numbers.*
//!
//! > **C4 MARTINGALE**, `martingale` UNEDITED, control 1.2438, band median ≤ 1.15 and
//! > p90 ≤ 1.53. *Predicted: PASSES — on a walk the coarse rungs hold noise and this arm discounts
//! > coarse rungs, which is the direction that helped `11e2a4f` and `3f07c9a`.*
//!
//! > **C5 CRPS beside MASE, and the algebraic gates.** `merge` order-free, `unlearn` the exact group
//! > inverse, `fit(ctx).cleared().merge(&fit(ctx))` bit-for-bit. *Predicted: EXACT, unlike the
//! > serial arm — `C_i` and `ρ` are both functions of the merged `cnt`/`sum`/`psq` and of nothing
//! > else, so they are recomputed from the merged tables rather than carried. VERIFIED, NOT
//! > INFERRED, because the serial arm's non-mergeability was also "obvious" until it was counted.*
//!
//! > **C6 THE SMALL-SAMPLE BIAS, named in advance.** The serial arm died on `E[ρ̂₁] ≈ −1/(n−1)` at
//! > `n̄ ≈ 3`. `ρ_ICC` is a variance-component ratio, not a lag, so its bias is different in kind:
//! > `τ̂²` is a DIFFERENCE of mean squares and is unbiased for `τ²` in exact arithmetic, but it is
//! > **truncated at zero**, so `E[max(τ̂²,0)] > τ²` and `ρ̂_ICC` is biased UPWARD wherever the level
//! > is near the null — i.e. deflation is over-estimated exactly where the cells are least
//! > informative. *This is the opposite sign to the serial arm's bias and it cannot be corrected
//! > without a threshold, which is the thing this module refuses to add.* The honest statement is
//! > that it BOUNDS the arm: a measured deflation is an upper bound on the true one.
//!
//! ## C1 PASSED — THE FIRST `n_eff` ARM TO CLEAR ITS OWN BAR, AND THE FIRST WEIGHT IN THIS MODULE
//! ## WHOSE CEILING IS A FUNCTION OF THE TABLE RATHER THAN OF `n`
//!
//! `CASTFOLD_ICC_PROBE=1`, [`DirectFold::clustered_icc_probe`], 42 configs (FAST28 membership plus
//! the two dropped for cost), per-series then averaged, at the shipped `α = 8`.
//!
//! ```text
//!   rung   C̄ range      ceiling median   q25 / q75      ≤ 0.90    realised φ = n_eff/n
//!   L1     1.07 – 4.00     0.5357      0.3688 / 0.6532   42/42          0.2576
//!   L2     2.47 – 8.00     0.7862      0.6728 / 0.8401   41/42          0.1194
//!   L3    44.65 – 48.00    0.9903      0.9628 / 1.0000    3/42          —
//! ```
//!
//! **The registered bar was median ceiling ≤ 0.90 on L1 and L2 and a mean weight change ≥ 0.05.
//! Measured 0.5357 and 0.7862, with realised deflations of 3.9× and 8.4×.** Against the serial
//! arm's 1.12× on the same data. The kill line (> 0.97 everywhere) is not approached at L1 or L2.
//!
//! **AND THE SHAPE PREDICTION HELD EXACTLY, ON EVERY CONFIG.** The header predicted the cap bites
//! at L1, vanishes at L3, monotonically in `C`, because the ceiling is `1/(1 + αρ/C̄)` and
//! `C̄ ≤ 4, 8, 48` by the key's own arity. Measured: `ceil₁ ≤ ceil₂ ≤ ceil₃` on **42 of 42
//! configs**, with L3 at 0.99 — dead, as predicted, because a phase marginal averages 48 horizons
//! and 48 clusters is no clustering. Nothing was fitted to produce that ordering; it is the arity
//! of `[global, deviation, phase, horizon]` showing up in the weights.
//!
//! **C5 PASSED AND IT IS THE CONTRAST THAT MATTERS.**
//! `the_clustered_icc_is_a_row_sum_and_therefore_does_merge` asserts what the serial arm could not:
//! `C̄` is **bit-exact** and merge-order-free (it is a function of the `u32` count face alone, so no
//! f64 caveat touches it), shard-merge equals the sequential fold, and `unlearn` restores it
//! exactly. `ρ`, `φ` and the ceiling ride on `sum`/`psq` and inherit the f64 rounding caveat `psum`
//! already carries — the same one, and no new one. **The serial arm lost `K₁+K₂−K` pairs per merge
//! and no accumulator could repair it; the clustered arm loses nothing, because a count of occupied
//! children is a function of rows and a lag product is not.** Verified, not inferred. The test also
//! asserts `φ₀ = 1` and `ρ₀ = 0`: L0 has no children, so [`DfStep::backoff`] is bit-identical and
//! this arm cannot move the backoff column at all.
//!
//! **THE TENSION, FOUND IN THE PROBE AND STATED BEFORE THE SWEEP RATHER THAN AFTER IT.** The
//! deflation is **anti-correlated with where the ladder actually fires**, `corr(C̄₁, φ₁) = −0.604`,
//! and the mechanism says why: deflation needs `m̄ = n/C ≫ 1`, so it requires cells with MANY rows
//! per child.
//!
//! ```text
//!   config                   C̄₁    φ₁       what it is
//!   electricity/H          2.85  0.0186   dense, backoff tiny — 54x deflation, ladder never fires
//!   solar/H                1.75  0.0435   dense, backoff 0.011 — 23x deflation, ladder never fires
//!   solar/W                3.05  0.7344   sparse, backoff 0.683–0.895 — the ladder FIRES, no deflation
//!   us_births/M            1.81  0.8197   sparse — the ladder fires, almost no deflation
//!   car_parts_with_missing 1.07  0.9801   m̄ ≈ 1: one row per child, no clustering to discount
//!   hospital               1.20  0.9882   same
//! ```
//!
//! **So the arm deflates hardest exactly where the discount cannot be spent, and vanishes exactly
//! where the backed-off mass goes.** At 1.6 obs per occupied cell a cell has one row per child,
//! `m̄ → 1`, and `n_eff → n` **identically** — the estimator is not wrong there, it is *degenerate*,
//! and it is degenerate on the sparse configs for the third time today. This does not refute C1,
//! which is a statement about the ceiling and is met; it is the reason C2 may still come back flat
//! with C1 passed, and it predicts C3 in advance: **`solar/H` is predicted to barely move despite a
//! 23× deflation (backoff 0.011 — the discount lands on a rung that carries no weight), and
//! `solar/W`, where the ladder fires hardest, is predicted to barely move because `φ₁ = 0.73`.**
//! If either moves a lot, the estimator is not doing what this derivation says.
//!
//! **NOT RUN, AND REGISTERED RATHER THAN GUESSED: C2 (FAST28 headline vs 0.8906), C3 (the C4
//! configs), C4 (the martingale), C6's CRPS column.** The read itself is not implemented — only the
//! probe is — and the budget was spent establishing that the ceiling and the merge algebra both
//! clear their bars before writing a weight that depends on them. The implementation is a
//! `Read::Clustered` variant reached from `CASTFOLD_READ`, exactly as [`Read::SignalRatio`] is, with
//! a per-level occupied-child count cached beside `alpha` and recomputed in `refresh_alpha` — which
//! is already called from `fold_more`, `merge`, `unlearn` and `set_read`, so the derived-state rule
//! is satisfied by construction and no `Default` body is touched.
//!
//! **THE `n_eff` LINE IS NOT CLOSED.** Serial: dead twice — a reparametrisation per level, and
//! non-mergeable per cell. Level-axis clustered: dead on the derivation — it is the BLUP already,
//! and deflating it charges the estimand as noise. **Nesting-axis clustered: LIVE, C1 and C5 both
//! passed, C2/C3/C4 outstanding, and the named risk is that the deflation is largest where the
//! ladder is silent.**
//!
//! # PRE-REGISTRATION — `Read::Clustered`, the per-config prediction BEFORE the sweep
//!
//! The tension above is carried forward as the registration rather than kept as a caveat. The arm
//! can only act where the ladder carries weight **and** the deflation is real, so the predicted
//! effect is the product of the two, computed from the C1 probe and `baseline_cache.json`'s own
//! `backoff` column with nothing from a sweep in it:
//!
//! ```text
//!   n̄₁ = C̄₁ · m̄₁,  m̄₁ = 1 + (1/φ₁ − 1)/ρ₀        L1 occupancy, recovered from the probe
//!   Δw = n̄₁/(n̄₁+8) − n̄₁φ₁/(n̄₁φ₁+8)               the weight this arm removes from L1
//!   EFFECT ≡ backoff · Δw                          how much of it the ladder can actually spend
//! ```
//!
//! ```text
//!   config                        backoff    C̄₁     φ₁     n̄₁   w_old  w_new    Δw   EFFECT
//!   covid_deaths                    0.578  1.93  0.196   13.9  0.634  0.254  0.380   0.2198
//!   electricity/W                   0.688  3.97  0.298   22.4  0.737  0.455  0.282   0.1937
//!   saugeenday/M                    0.885  2.78  0.445    8.6  0.519  0.324  0.195   0.1722
//!   LOOP_SEATTLE/D                  0.424  3.83  0.177   40.4  0.835  0.472  0.363   0.1539
//!   solar/10T                       0.214  1.80  0.043   49.0  0.860  0.207  0.653   0.1397
//!   solar/H                         0.185  1.75  0.044   48.8  0.859  0.210  0.649   0.1202
//!   LOOP_SEATTLE/H                  0.278  3.39  0.136   43.2  0.844  0.424  0.420   0.1168
//!   hierarchical_sales/W            0.523  3.86  0.371   28.1  0.778  0.566  0.212   0.1111
//!   solar/D                         0.516  3.94  0.329   42.5  0.842  0.637  0.205   0.1059
//!   kdd_cup_2018_with_missing/D     0.381  4.00  0.229   53.4  0.870  0.604  0.265   0.1011
//!   restaurant                      0.457  3.78  0.387   22.6  0.739  0.522  0.216   0.0989
//!   electricity/H                   0.145  2.85  0.019  176.4  0.957  0.291  0.666   0.0965
//!   M_DENSE/D                       0.243  3.90  0.110   83.6  0.913  0.534  0.379   0.0920
//!   M_DENSE/H                       0.135  2.86  0.042   90.8  0.919  0.323  0.596   0.0804
//!   solar/W                         0.895  3.05  0.734    4.7  0.372  0.303  0.069   0.0616
//!   us_births/W                     0.205  4.00  0.123  127.3  0.941  0.661  0.280   0.0574
//!   electricity/D                   0.220  3.98  0.150  156.0  0.951  0.746  0.206   0.0453
//!   temperature_rain_with_missing   0.198  3.65  0.212   85.6  0.915  0.694  0.220   0.0436
//!   SZ_TAXI/H                       0.889  2.40  0.850    4.3  0.350  0.313  0.036   0.0321
//!   us_births/M                     0.900  1.81  0.820    2.6  0.248  0.213  0.035   0.0317
//!   saugeenday/W                    0.062  3.75  0.022  421.6  0.981  0.531  0.450   0.0279
//!   SZ_TAXI/15T                     0.899  2.51  0.893    4.4  0.355  0.329  0.025   0.0228
//!   us_births/D                     0.032  4.00  0.010  914.2  0.991  0.536  0.456   0.0146
//!   saugeenday/D                    0.010  4.00  0.005 2974.7  0.997  0.668  0.330   0.0033
//!   car_parts_with_missing          0.991  1.07  0.980    1.2  0.135  0.133  0.002   0.0023
//!   hospital                        0.989  1.20  0.988    1.3  0.136  0.134  0.001   0.0014
//! ```
//!
//! **THE SET WHERE THIS ARM CAN ACT IS NOT EMPTY, SO C2 IS NOT KILLED ON THE PROBE.** EFFECT median
//! 0.0943, max 0.2198, twelve configs at ≥ 0.10 and four below 0.02. That is the difference from
//! the serial arm, which was killed here because its whole distribution sat inside the noise.
//!
//! > **C2 HEADLINE, and the prediction is AGAINST the arm.** FAST28 pooled geometric MASE÷SN must
//! > beat **0.8906** by more than 0.010; controls 0.8561 median / 0.8528 shrunk-median.
//! > *Predicted: MISSES, landing 0.89–0.91, i.e. flat-to-slightly-worse.* The reason is in the
//! > table's own ordering. The twelve configs that can move are the DENSE ones, and on a dense
//! > config the coarse rungs are not noise: L1 is `[global, phase, horizon]`, the same phase and the
//! > same horizon as L0 with only the deviation axis marginalised away, so discounting it pushes
//! > weight toward the prior and away from a conditional that was informative. The arm removes
//! > weight from rungs that deserve it, on exactly the configs where it has leverage.
//!
//! > **C3 THE C4 CONFIGS, predicted individually and this is the sharp clause.** `us_births/M`
//! > 1.0832, `solar/W` 1.0735, `solar/H` 1.0975. *Predicted:* `us_births/M` EFFECT 0.0317 and
//! > `solar/W` EFFECT 0.0616 — rank 20 and 15 of 26 — so **both move by less than 0.01 and neither
//! > is repaired.** `solar/H` EFFECT 0.1202, rank 6, so **`solar/H` DOES move** — correcting the
//! > previous block, which read its backoff as 0.011 from a stale line; `baseline_cache.json` says
//! > 0.185, and 0.185 with `Δw = 0.649` is real leverage. Direction predicted WORSE, for C2's
//! > reason. **So the arm is predicted to move the one C4 config whose cells are dense and to leave
//! > the two sparse ones alone — the exact inverse of what the C4 tail needs.**
//!
//! > **C4 MARTINGALE**, `martingale` UNEDITED, control 1.2438, band median ≤ 1.15 and
//! > p90 ≤ 1.53. *Predicted: PASSES and IMPROVES.* On a random walk every rung holds noise, so
//! > discounting the coarse rungs and pushing weight to the prior is the correct move — the same
//! > direction that put `11e2a4f` at 1.0335 and `3f07c9a` at 1.0433. **This clause passing is NOT
//! > evidence for the arm**; it is what any weight that moves mass toward the prior will do, and
//! > `18dec6f` already showed the martingale and the headline come apart.
//!
//! > **C5 ALGEBRAIC GATES**, re-asserted under the new read: `merge` order-free, `unlearn` the exact
//! > group inverse, `fit(ctx).cleared().merge(&fit(ctx))` bit-for-bit, and `backoff` bit-identical
//! > to the control because `φ₀ = 1`. *Predicted: all hold*, already established for the statistic
//! > and now required of the read.
//!
//! > **C6 THE BIAS, CARRIED INTO THE RESULT AND NOT LEFT IN THE PROBE.** `τ̂²` is truncated at zero,
//! > so `E[max(τ̂²,0)] > τ²` and `ρ̂_ICC` is biased UPWARD near the null. **Every deflation above is
//! > therefore an UPPER BOUND on the true one.** If the arm wins, the bias is working in its favour
//! > and the win is overstated; if it loses at the upper bound, it loses at the true value too. That
//! > asymmetry is why a loss here is conclusive and a win here would not be.
//!
//! **Gate: `Read::Clustered`, reached only from `CASTFOLD_READ`, exactly as [`Read::SignalRatio`]
//! is. No `DfConfig` default moves and the `Default` body is not touched.** Expected runtime:
//! martingale ~3 s, FAST28 ~141 s.
//!
//! ## C2 AND C4 BOTH FAILED. THE `n_eff` LINE IS CLOSED, WITH THREE DISTINCT REFUTATIONS.
//!
//! ```text
//!   clause                          control          Read::Clustered     verdict
//!   C2 FAST28 geo mean MASE÷SN       0.8906              0.8922           FAIL  +0.0016
//!      median÷SN                     0.8561              0.8715           FAIL  +0.0154
//!      shrunk-median÷SN              0.8528              0.8615           FAIL  +0.0087
//!   C4 martingale median             1.2438              1.1743           FAIL  band ≤ 1.15
//!      martingale p90                2.8434              2.3391           FAIL  band ≤ 1.53
//! ```
//!
//! **C2 FAILED EXACTLY AS PREDICTED AND FOR THE PREDICTED REASON.** The registration said *"MISSES,
//! landing 0.89–0.91, flat-to-slightly-worse"* because the twelve configs with leverage are the
//! DENSE ones, where L1 is `[global, phase, horizon]` — the same phase and horizon as L0 with only
//! the deviation axis marginalised away — so discounting it moves weight off a conditional that was
//! informative. Measured 0.8922. **All three pooling statistics move the wrong way**, and the two
//! robust ones move further than the mean, which is the signature of a change that hurts the middle
//! of the distribution rather than a tail.
//!
//! **C3, AND THE PREDICTION WAS HALF RIGHT IN THE HALF THAT MATTERS LEAST.**
//!
//! ```text
//!   config        EFFECT  rank   control   clustered    predicted            outcome
//!   solar/H       0.1202    6     1.0975     1.0987     "DOES move"          UNMOVED +0.0012
//!   solar/W       0.0616   15     1.0735     1.2950     "moves < 0.01"       WORSE  +0.2215
//!   us_births/M   0.0317   20     1.0832     level-mean 2.7663 → 1.4346      IMPROVED
//! ```
//!
//! **The EFFECT proxy inverted on two of three.** `solar/H`, ranked 6th for leverage, did not move
//! at all; `solar/W`, ranked 15th, moved by 0.22 and is the single worst regression in the run.
//! `backoff · Δw` predicts how much weight the arm RELOCATES, and it does not predict whether
//! relocating it helps — on `solar/W` the ladder fires into cells holding 1.6 observations, and
//! pushing that mass one rung coarser makes it worse, not safer. **The proxy measures the size of
//! the intervention and the score measures its sign, and this run shows they are uncorrelated.**
//! That is worth more than the score: it retires `backoff · Δw` as a screening statistic for any
//! future weight change in this module.
//!
//! **C4 IMPROVED AND STILL FAILED, WHICH IS THE CLEANEST READING AVAILABLE.** 1.2438 → 1.1743
//! against a band of 1.15, p90 2.8434 → 2.3391 against 1.53. The direction is right — discounting
//! coarse rungs on a walk does push mass toward the prior, and `prior_weight` went 0.000069 →
//! 0.154513 — but it lands short of where `11e2a4f` (1.0335) and `3f07c9a` (1.0433) already sit.
//! **The registration said passing this clause would not be evidence for the arm; failing it while
//! also failing C2 removes the last reading under which the arm is alive.**
//!
//! **C5 PASSED, AND IT IS THE ONE THING HERE WORTH KEEPING.**
//! `the_clustered_read_merges_and_leaves_l0_bit_identical_to_signal_ratio` asserts under the READ
//! what was previously asserted only for the statistic: `merge` is order-free **bit-for-bit**,
//! `cleared().merge(&m)` is bit-for-bit `m`, and `backoff` is **bit-identical to
//! [`Read::SignalRatio`]** on every step — the martingale reports 0.4360 under both, confirming
//! `φ₀ = 1` exactly. `unlearn` restores the read to the f64 tolerance `psum`/`psq` already carry and
//! no further, because `a + b − b` is not bit-exact in f64; `backoff` IS bit-exact across it, since
//! L0's weight rides on the `u32` count face and the child counts are REBUILT rather than carried.
//! The derived-state discipline held.
//!
//! **C6, CARRIED INTO THE VERDICT AND NOT LEFT IN THE PROBE.** `τ̂²` is truncated at zero, so
//! `E[max(τ̂²,0)] > τ²` and every `ρ̂_ICC` above is biased UPWARD: **the deflations measured are an
//! upper bound on the true ones.** The arm therefore lost at its own most favourable setting. A win
//! here would have been overstated; a loss here is conclusive, and that asymmetry was registered
//! before the sweep precisely so this sentence could be written without re-reading the criterion.
//!
//! **THE `n_eff` LINE IS CLOSED. THREE REFUTATIONS, THREE DISTINCT REASONS, NONE OF THEM A SCORE.**
//!
//!  1. **Serial, per level — a REPARAMETRISATION.** `w = nφ/(nφ+α) = n/(n + α/φ)`. It is
//!     [`Read::SignalRatio`] with `α` rescaled, it still saturates at `w → 1`, and the measured
//!     `φ = 0.89` makes it a 1.12× rescale inside a family already known to be worth 0.0020.
//!  2. **Serial, per cell — NOT MERGEABLE.** A lag product is a sum over adjacent PAIRS, `N − K` of
//!     them; two shards give `N − (K₁+K₂)` and no accumulator repairs it, because the missing
//!     pair's two rows are in different shards.
//!  3. **Clustered, level axis — ALREADY THE BLUP.** `n/(n+α)` is the exact posterior weight under
//!     precisely the compound symmetry `ρ_ICC` describes, so deflating by it charges the estimand
//!     as noise; the "ceiling" `(1+α)/(1+2α)` is a hand-set cap with no data in it.
//!  4. **Clustered, nesting axis — MEASURED AND LOST.** C1 and C5 passed, C2 and C4 failed, and C3
//!     showed the leverage proxy does not predict the sign.
//!
//! **NO DEFAULT MOVES.** [`Read::NbSubtractive`] and [`TargetCoding::AnchorResidual`] stand.
//! `Read::Clustered` stays reachable only through `CASTFOLD_READ`, kept because C1's ceiling table
//! and C5's merge proof are reusable and because the next reader should be able to re-run the loss
//! rather than re-derive it. **The open object is no longer the weight. Three independent attacks
//! on `n` and one on `α` have now failed on the same tail, and every one of them was defeated by
//! cells holding ~3 observations — the sparsity is the object, not the count rule that reads it.**

mod codebook;
mod config;
mod fold;
mod grid;
mod halflife;
mod key;
mod ladder;
mod step;
mod table;

// ---------------------------------------------------------------------------------------------
// The public surface, unchanged by the split of this file into `phasefold/`.
//
// Every path a caller could name before the split -- `cast::phasefold::DirectFold`,
// `::DfConfig`, `::Read`, ... -- still resolves here.
// ---------------------------------------------------------------------------------------------

pub use codebook::CodeBook;
pub use config::{Binning, DfConfig, FallbackAudit, Read, Readout, TargetCoding, FIXED_CODINGS};
pub use fold::{DirectFold, Occupancy};
pub use halflife::{key_residual_halflife, HalflifeRule};
pub use ladder::Axis;
pub use step::{DfDist, DfStep};
pub use table::{ClusterIcc, SerialRho};

// The internal names, re-exported into this module so that one `use super::*;` in each submodule
// reproduces exactly the name set the single file had. That is what keeps every intra-doc link in
// the block above -- [`level_alpha`], [`key_div_from_env`], [`Ladder`] -- resolving where it did,
// and it is why nothing below is a redesign: the modules are cuts, not new boundaries.
pub(crate) use config::{fallback_trial, resolve_n_phase};
// Named by a doc link and by no line of code: `Axis::Phase`'s A1 note points at
// `key_div_from_env`, and `HalflifeRule`'s hook doc points at its two siblings.
#[allow(unused_imports)]
pub(crate) use config::{key_div_from_env, read_from_env, target_from_env};
pub(crate) use grid::{
    bin, bits_eq, edges, mean_sd, univ_edges, univ_levels, universal_axis_edges, universal_grid,
};
pub(crate) use halflife::halflife_rule;
#[allow(unused_imports)]
pub(crate) use halflife::local_level_halflife;
pub(crate) use key::{coded_sample, coded_target, phase_of, snaive_index};
pub(crate) use ladder::{
    drop_rule_from_env, relevance_order, DropRule, Ladder, AXES, SHIPPED_ORDER,
};
pub(crate) use table::{level_alpha, moment_alpha, Table};
