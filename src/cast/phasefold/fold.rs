//! The fitted model: four nested count tables, the fold that fills them, the
//! merge/unlearn group they live in, and the read that walks them. Cut verbatim from
//! the pre-split `phasefold` monolith (`be30a64`).

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use super::*;
use hashtrinity::Dense;
use std::fmt;

// ---------------------------------------------------------------------------------------------
// The fitted model
// ---------------------------------------------------------------------------------------------

/// A fitted DirectFold: four nested count tables, the bin edges that address them, and the config
/// that built all of it.
///
/// [`DirectFold::forecast`] takes `&self` and mutates nothing.
#[derive(Debug, Clone)]
pub struct DirectFold {
    cfg: DfConfig,
    /// The coding actually in force: `cfg.target` with [`TargetCoding::Conditional`] already
    /// resolved. Every read of the target coding after `fit` goes through this field, so the
    /// conditional path cannot diverge from the fixed one it selected.
    coding: TargetCoding,
    /// The decision record — `Some` exactly when `cfg.target == TargetCoding::Conditional`.
    audit: Option<FallbackAudit>,
    /// Effective phase count (`cfg.n_phase` or the season passed to `fit`).
    n_phase: usize,
    /// The seasonal period `fit` was told about, needed to fold phases when `n_phase` coarsens.
    season: usize,
    /// EMA smoothing factor `a` in `m_l = (1−a)·m_{l−1} + a·x_l`.
    ema_a: f64,
    /// The halflife `ema_a` was computed from, in samples, kept for diagnostics only — `ema_a` is
    /// the quantity every arithmetic path reads, and the schema check is on `ema_a`.
    ///
    /// **Derived at fit time from the history and the season** whenever [`DfConfig::ema_halflife`]
    /// is `None` and [`HalflifeRule::LocalLevel`] is in force; equal to `season` under the shipped
    /// rule. Frozen thereafter: [`DirectFold::fold_more`] folds into a frozen schema and does not
    /// re-estimate it, exactly as it does not re-fit the bin edges.
    halflife: f64,
    /// Interior cut points of the `global` axis; `n_global − 1` of them.
    global_edges: Vec<f64>,
    /// Interior cut points of the `deviation` axis; `n_deviation − 1` of them.
    dev_edges: Vec<f64>,
    /// The frozen alphabet every cell histogram is indexed by.
    codes: CodeBook,
    /// Whether the three grids above are the **universal** ones (`CASTFOLD_UNIVERSAL=1`) rather
    /// than this series' own empirical quantiles. Part of the schema: two models may only merge
    /// if they agree, and under the universal grid the *materialised* edges are allowed to differ
    /// because they are the same shared grid seen through two different local scales.
    univ: bool,
    /// **Which axis each rung marginalises away, and the address arithmetic that follows.** Frozen
    /// at `fit`: [`DirectFold::fold_more`] folds into it and does not re-derive it, exactly as it
    /// does not re-fit the bin edges. Part of the schema — see [`DirectFold::assert_same_schema`].
    lad: Ladder,
    /// Per-axis relevance `ρ_a` in canonical order, the statistic `lad.order` was derived from.
    /// All zero unless the derived rule was in force; diagnostics only, nothing reads it.
    axis_rho: [f64; 4],
    l0: Table,
    l1: Table,
    l2: Table,
    l3: Table,
    /// The `L4` unconditional histogram: every folded row's code, once. Equal, cell for cell, to
    /// the column sums of `l3.hist`, and carried separately so a merge is one operation per field.
    ///
    /// The same Count face as [`Table`]'s columns — a `Dense` keyed by code, so its merge and its
    /// group inverse come from [`Dense::fuse`]/[`Dense::unfuse`] rather than from a loop here. The
    /// law those two stand on (and the ℕ side condition on the inverse) is named in [`Table`]'s doc.
    phist: Dense<u64>,
    /// The `L4` unconditional `(sum, count)` control.
    psum: f64,
    pcnt: u64,
    /// `Σ y²` over every folded row — the second moment of the coded targets, the one scalar
    /// [`Read::SignalRatio`] needs that `(sum, cnt, hist)` does not already give. Folded
    /// unconditionally (it is one fused multiply-add per row) so that [`DirectFold::set_read`] can
    /// flip the read on a model that is already fitted, which is what makes the two reads a
    /// comparison of reads rather than of models. Merges with `+` and unlearns with `−`, with the
    /// same f64 caveat as `psum` and no new one.
    psq: f64,
    /// **Derived state, not fitted state.** `alpha[l]` is `σ̂²/τ̂_l²` for level `l`, recomputed by
    /// [`DirectFold::refresh_alpha`] from the tables at every point that can change them. Only
    /// [`Read::SignalRatio`] reads it; under every other read it stays `[f64::INFINITY; 4]` and is
    /// never consulted, so the default arm is bit-identical to every number already committed and
    /// pays not one extra pass over a table.
    alpha: [f64; 4],
    /// **Derived state, not fitted state.** `kids[l][i]` is the number of OCCUPIED child cells of
    /// cell `i` on level `l`, recomputed beside [`DirectFold::alpha`] by
    /// [`DirectFold::refresh_alpha`]. Only [`Read::Clustered`] reads it; under every other read the
    /// vectors stay EMPTY and are never consulted, so the default arm allocates nothing and is
    /// bit-identical to every number already committed. `kids[0]` is always empty — L0 has no
    /// children. A count of occupied children is a function of the `u32` count face alone, so it is
    /// bit-exact under merge and unlearn; see `the_clustered_icc_is_a_row_sum_and_therefore_does_merge`.
    kids: [Vec<u32>; 4],
    /// What the `L4` mean degrades to when not one `(l, h)` row was foldable. Fixed at fit time.
    prior_empty: f64,
}

impl DirectFold {
    /// Fold `history` into the four tables.
    ///
    /// `freq_season` is the dominant cycle in samples — pass
    /// [`crate::cast::gluonts::season_for_freq`] of the dataset's own frequency (24 for `H`). It is the
    /// modulus of the `phase` axis, and it is the default EMA halflife.
    ///
    /// `history` is the **only** data this model will ever see, and it must contain nothing at or
    /// after the forecast origin. One pass, `O(len · max_horizon)`.
    ///
    /// # Panics
    /// If `cfg` is invalid, if `history` holds a non-finite value (rejected rather than imputed —
    /// the crate has no mandate to invent an imputation policy), or if `history` is empty.
    #[must_use]
    pub fn fit(history: &[f64], freq_season: usize, cfg: DfConfig) -> Self {
        cfg.validate();
        assert!(
            history.iter().all(|v| v.is_finite()),
            "DirectFold::fit: history must be all-finite (no NaN/inf) — impute before fitting"
        );
        assert!(!history.is_empty(), "DirectFold::fit: empty history");

        let season = freq_season.max(1);
        // More phase bins than there are phases would leave every extra bin empty, so `Some(p)`
        // is capped at the season. `None` means "one bin per phase". `CASTFOLD_KEYDIV` divides
        // whatever that resolves to; unset it is the identity. See [`resolve_n_phase`].
        let n_phase = resolve_n_phase(&cfg, season);
        // The anchor's timescale. `Some(hl)` is the caller's, and is untouched by the rule.
        // `None` used to mean, unconditionally, "one seasonal period" — the last fixed constant on
        // the shipping path. It now means "whatever [`HalflifeRule`] says", and the shipped rule
        // is still `Season`, bit for bit. See this module's `HalflifeRule::LocalLevel`
        // pre-registration.
        let halflife = match cfg.ema_halflife {
            Some(hl) => hl,
            None => halflife_rule().resolve_for(history, season, &cfg),
        }
        .max(f64::MIN_POSITIVE);
        let ema_a = 1.0 - 0.5f64.powf(1.0 / halflife);

        let n = history.len();
        let h_max = cfg.max_horizon;

        // ── the two causal context statistics ────────────────────────────────────────────────
        let mut anchor = Vec::with_capacity(n);
        let mut m = history[0];
        for &x in history {
            m += ema_a * (x - m);
            anchor.push(m);
        }
        let dev: Vec<f64> = history.iter().zip(&anchor).map(|(x, m)| x - m).collect();

        // ── the coding, resolved once, from `history` and nothing else ───────────────────────
        let (coding, audit) = match cfg.target {
            TargetCoding::Conditional => {
                let a = fallback_trial(history, &anchor, season, h_max);
                (a.chosen, Some(a))
            }
            fixed => (fixed, None),
        };

        // The schema is either this series' own order statistics (control) or the shared
        // universal grid mapped through this series' two moments (`CASTFOLD_UNIVERSAL=1`).
        // Only the latter can be equal across two different series, which is what `merge`
        // requires and what Gate 5 found to be missing. See `modelfold/UNIVERSAL.md`.
        let univ = cfg.universal || universal_grid();
        let (global_edges, dev_edges) = if univ {
            (
                universal_axis_edges(&anchor, cfg.n_global),
                universal_axis_edges(&dev, cfg.n_deviation),
            )
        } else {
            (
                edges(&anchor, cfg.n_global, cfg.binning),
                edges(&dev, cfg.n_deviation, cfg.binning),
            )
        };

        // ── the code alphabet, fit on a strided sample of the same rows the fold will see ─────
        //
        // Fitting the cuts needs the coded targets *before* the fold can assign them, and
        // materialising all `O(n · H)` of them costs 40 MB and a sort on the largest configs. A
        // deterministic stride over ORIGINS — every `stride`-th `l`, all of its horizons — is
        // `O(sample)` instead, covers every horizon evenly, and reads exactly the same causal
        // quantities the fold reads. It is a sample of the training rows, so it is still a function
        // of `history` alone.
        let sample = coded_sample(history, &anchor, coding, season, h_max);
        let codes = if univ {
            CodeBook::universal(&sample, cfg.n_codes)
        } else {
            CodeBook::fit(&sample, cfg.n_codes)
        };
        let k = codes.len();

        let cells0 = cfg.n_primary_cells(n_phase);
        assert!(
            cells0 <= 1 << 26,
            "DfConfig: {cells0} primary cells ({} x {} x {n_phase} x {}) is an addressing mistake",
            cfg.n_global,
            cfg.n_deviation,
            cfg.max_horizon
        );
        assert!(
            cells0.saturating_mul(k) <= 1 << 28,
            "DfConfig: {cells0} primary cells x {k} codes is an addressing mistake"
        );

        // A history too short to fold a single `(l, h)` row has no prior to estimate. Under
        // `Level` the safest available number is the last observation; under either residual
        // coding it is **zero**, because zero is the correction that leaves the anchor untouched.
        // (`history[n - 1]` would be a level added to an anchor — a fabricated number, and the one
        // place the residual path could still emit something arbitrarily far from the series.)
        let prior_empty = match coding {
            TargetCoding::Level => history[n - 1],
            TargetCoding::AnchorResidual | TargetCoding::SeasonalResidual => 0.0,
            TargetCoding::Conditional => {
                unreachable!("Conditional is resolved to a fixed coding before the fold")
            }
        };

        // ── the ladder's drop order, from the training rows and nothing else ─────────────────
        //
        // Causal: `anchor`, `dev_edges`, `global_edges` and `coded_target` are all functions of
        // `history`, which is everything strictly before the forecast origin. Unset, this is
        // `SHIPPED_ORDER` and every address below is the expression that was written inline
        // before `Ladder` existed.
        let (axis_rho, order) = match drop_rule_from_env() {
            None => ([0.0; 4], SHIPPED_ORDER),
            Some(DropRule::Fixed(o)) => ([0.0; 4], o),
            Some(DropRule::Relevance) => relevance_order(
                history,
                &anchor,
                &global_edges,
                &dev_edges,
                coding,
                season,
                n_phase,
                h_max,
                cfg.n_global,
                cfg.n_deviation,
            ),
        };
        let lad = Ladder::new(order, cfg.n_global, cfg.n_deviation, n_phase, h_max);
        debug_assert_eq!(lad.cells[0], cells0);
        // D1's read-out. One line per fit on stderr, and only under the derived rule, which is
        // never a shipped path. `axis_rho` carries the same numbers for a programmatic caller.
        if matches!(drop_rule_from_env(), Some(DropRule::Relevance)) {
            eprintln!(
                "AXISREL season={season} n_phase={n_phase} rho_g={:.6} rho_d={:.6} \
                 rho_p={:.6} rho_h={:.6} order={:?}",
                axis_rho[0], axis_rho[1], axis_rho[2], axis_rho[3], order
            );
        }

        let mut m = DirectFold {
            cfg,
            coding,
            audit,
            n_phase,
            season,
            ema_a,
            halflife,
            global_edges,
            dev_edges,
            codes,
            univ,
            lad,
            axis_rho,
            l0: Table::new(lad.alloc(0), k),
            l1: Table::new(lad.alloc(1), k),
            l2: Table::new(lad.alloc(2), k),
            l3: Table::new(lad.alloc(3), k),
            phist: Dense::zeros(k),
            psum: 0.0,
            pcnt: 0,
            psq: 0.0,
            alpha: [f64::INFINITY; 4],
            kids: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            prior_empty,
        };
        m.fold_more(history);
        m
    }

    /// [`DirectFold::fit`] with the ladder's drop order given explicitly, bypassing
    /// `CASTFOLD_DROPORDER`.
    ///
    /// Env vars are process-global and the test harness is threaded, so this is how the drop
    /// order's *mechanism* is tested — the same route the `CASTFOLD_KEYDIV` schema test takes
    /// through `DfConfig`. `order` must be a permutation of the four axes; `SHIPPED_ORDER` is
    /// bit-identical to [`DirectFold::fit`] with the variable unset.
    #[doc(hidden)]
    #[must_use]
    pub fn fit_with_drop_order(
        history: &[f64],
        freq_season: usize,
        cfg: DfConfig,
        order: [Axis; 4],
    ) -> Self {
        let mut m = DirectFold::fit(history, freq_season, cfg);
        for a in AXES {
            assert!(
                order.contains(&a),
                "fit_with_drop_order: {a:?} missing from {order:?}"
            );
        }
        if order == m.lad.order {
            return m;
        }
        let lad = Ladder::new(
            order,
            m.cfg.n_global,
            m.cfg.n_deviation,
            m.n_phase,
            m.cfg.max_horizon,
        );
        let k = m.codes.len();
        m.lad = lad;
        m.l0 = Table::new(lad.alloc(0), k);
        m.l1 = Table::new(lad.alloc(1), k);
        m.l2 = Table::new(lad.alloc(2), k);
        m.l3 = Table::new(lad.alloc(3), k);
        m.phist = Dense::zeros(k);
        m.psum = 0.0;
        m.pcnt = 0;
        m.psq = 0.0;
        m.fold_more(history);
        m
    }

    /// The ladder's drop order, coarsening sequence first: `order[j]` is the axis `L(j+1)`
    /// marginalises away, and `order[3]` is the axis that survives to the climatology rung.
    #[doc(hidden)]
    #[must_use]
    pub fn drop_order(&self) -> [Axis; 4] {
        self.lad.order
    }

    /// **D1's instrument.** Per-axis relevance `ρ_a = 1/(1 + α_a)` in canonical order
    /// `[global, deviation, phase, horizon]` — the same method-of-moments decomposition
    /// [`level_alpha`] runs per level, run per axis. All zero unless `CASTFOLD_DROPORDER=rel`
    /// derived this model's order; recomputing it is a pass over the training rows and this
    /// method does not do it.
    #[doc(hidden)]
    #[must_use]
    pub fn axis_relevance(&self) -> [f64; 4] {
        self.axis_rho
    }

    /// Which rungs hold rows. `false` is a **degenerate rung** — its key equals its child's, so
    /// it would charge the same conditional twice; see [`Ladder`].
    #[doc(hidden)]
    #[must_use]
    pub fn active_levels(&self) -> [bool; 4] {
        self.lad.active
    }

    /// **Clause C1's instrument. Not a fit — a probe.** For each coarse rung `L1..L3`, reads the
    /// child level's intra-class correlation `ρ = 1/(1+α_child)` and the mean occupied-child count
    /// `C̄`, and reports the clustered deflation `n_eff/n` and the ceiling `1/(1 + αρ/C̄)` those
    /// imply. Reads only `sum`, `cnt` and `psq` — no new state, nothing carried across a merge.
    ///
    /// See this module's CLUSTERED `n_eff` pre-registration. `[L0, L1, L2, L3]` throughout, with
    /// L0's entries the identity (`ρ = 0`, `φ = 1`) because L0 has no children.
    #[doc(hidden)]
    #[must_use]
    pub fn clustered_icc_probe(&self) -> ClusterIcc {
        let (psq, psum, pcnt) = (self.psq, self.psum, self.pcnt);
        let alpha = [
            level_alpha(&self.l0, psq, psum, pcnt),
            level_alpha(&self.l1, psq, psum, pcnt),
            level_alpha(&self.l2, psq, psum, pcnt),
            level_alpha(&self.l3, psq, psum, pcnt),
        ];
        let a = self.cfg.shrinkage_alpha;
        let (n_phase, h_max, n_dev, n_glob) = (
            self.n_phase,
            self.cfg.max_horizon,
            self.cfg.n_deviation,
            self.cfg.n_global,
        );

        let mut out = ClusterIcc {
            rho: [0.0; 4],
            c_bar: [0.0; 4],
            phi: [1.0; 4],
            ceil: [1.0; 4],
        };
        for lvl in 1..4usize {
            // `ρ = 1/(1+α_child)`; an unidentified child level (`α = ∞`) gives ρ = 0 and no
            // deflation — the null reached exactly, the same edge `level_alpha` already has.
            let rho = if alpha[lvl - 1].is_finite() {
                1.0 / (1.0 + alpha[lvl - 1])
            } else {
                0.0
            };
            let (parent, child) = match lvl {
                1 => (&self.l1, &self.l0),
                2 => (&self.l2, &self.l1),
                _ => (&self.l3, &self.l2),
            };
            // Mass-weighted over the parent's rows: the deflation that matters is the one the
            // occupied, populated cells actually see.
            let (mut wsum, mut wphi, mut wc) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..parent.cnt.len() {
                let nj = parent.cnt.get(j);
                if nj == 0 {
                    continue;
                }
                // Occupied children of parent cell `j`, by the same index arithmetic the fold uses.
                let c = match lvl {
                    1 => {
                        let (q, hh) = (j / h_max, j % h_max);
                        let (g, p) = (q / n_phase, q % n_phase);
                        (0..n_dev)
                            .filter(|d| {
                                child.cnt.get(((g * n_dev + d) * n_phase + p) * h_max + hh) > 0
                            })
                            .count()
                    }
                    2 => {
                        let (p, hh) = (j / h_max, j % h_max);
                        (0..n_glob)
                            .filter(|g| child.cnt.get((g * n_phase + p) * h_max + hh) > 0)
                            .count()
                    }
                    _ => (0..h_max)
                        .filter(|hh| child.cnt.get(j * h_max + hh) > 0)
                        .count(),
                };
                if c == 0 {
                    continue;
                }
                let (nf, cf) = (f64::from(nj), c as f64);
                let mbar = nf / cf;
                let neff = nf / (1.0 + (mbar - 1.0) * rho);
                wsum += nf;
                wphi += nf * (neff / nf);
                wc += nf * cf;
            }
            if wsum == 0.0 {
                continue;
            }
            let cbar = wc / wsum;
            out.rho[lvl] = rho;
            out.c_bar[lvl] = cbar;
            out.phi[lvl] = wphi / wsum;
            out.ceil[lvl] = 1.0 / (1.0 + a * rho / cbar);
        }
        out
    }

    /// **Clause K1's instrument. Not a fit — a probe.** Re-runs the fold loop over `history`
    /// without touching any table, accumulating per L0 cell the count `n_i`, `Σy`, `Σy²` and the
    /// adjacent-pair lag product `L_i = Σ y_t y_{t−1}` in fold order (which for a fixed
    /// `(phase, horizon)` is increasing target time), and returns the within-cell lag-1
    /// autocorrelation and the effective-sample-size deflations it implies.
    ///
    /// See this module's `n_eff` pre-registration. This exists to answer one question before any
    /// sweep is run: **how much does `n` actually deflate?** It is deliberately a read-only probe
    /// and no weight in this crate consults it — the same reasoning that kept `Δ_S` behind a probe.
    #[doc(hidden)]
    #[must_use]
    pub fn serial_rho_probe(&self, history: &[f64]) -> SerialRho {
        let n = history.len();
        let h_max = self.cfg.max_horizon;
        let (season, n_phase, n_dev) = (self.season, self.n_phase, self.cfg.n_deviation);
        let coding = self.coding;

        let mut anchor = Vec::with_capacity(n);
        let mut m = history[0];
        for &x in history {
            m += self.ema_a * (x - m);
            anchor.push(m);
        }

        let ncell = self.l0.cnt.len();
        // Per-cell row sums (`cn`, `cs`, `cq`) and the adjacent-pair lag product `cl`, with `last`
        // holding the previous member of each cell so the pair can be formed at fold time.
        let mut cn = vec![0u32; ncell];
        let mut cs = vec![0f64; ncell];
        let mut cq = vec![0f64; ncell];
        let mut cl = vec![0f64; ncell];
        let mut last = vec![0f64; ncell];

        for l in 0..n {
            let g = bin(anchor[l], &self.global_edges);
            let d = bin(history[l] - anchor[l], &self.dev_edges);
            let base0 = ((g * n_dev + d) * n_phase) * h_max;
            for h in 1..=h_max {
                let tau = l + h;
                if tau >= n {
                    break;
                }
                let p = phase_of(tau, season, n_phase);
                let y = coded_target(history, &anchor, coding, season, l, h);
                let i = base0 + p * h_max + (h - 1);
                if cn[i] > 0 {
                    cl[i] += last[i] * y;
                }
                cn[i] += 1;
                cs[i] += y;
                cq[i] += y * y;
                last[i] = y;
            }
        }

        // Pooled, mass-weighted: Σ over cells of the centred lag product, over Σ of the centred
        // sum of squares. Cells with `n_i < 3` carry no pair worth reading and are skipped.
        let (mut num, mut den, mut rows, mut cells) = (0.0f64, 0.0f64, 0u64, 0u64);
        let mut per_cell: Vec<f64> = Vec::new();
        for i in 0..ncell {
            let ni = cn[i];
            if ni < 3 {
                continue;
            }
            let nf = f64::from(ni);
            let mean = cs[i] / nf;
            let dn = cq[i] - nf * mean * mean;
            if !matches!(dn.partial_cmp(&0.0), Some(std::cmp::Ordering::Greater)) {
                continue;
            }
            let nu = cl[i] - (nf - 1.0) * mean * mean;
            num += nu;
            den += dn;
            rows += u64::from(ni);
            cells += 1;
            per_cell.push((nu / dn).clamp(-1.0, 1.0));
        }
        if cells == 0 {
            return SerialRho::default();
        }
        let rho = (num / den).clamp(-1.0, 1.0);
        let nbar = rows as f64 / cells as f64;
        per_cell.sort_by(f64::total_cmp);
        let q = |f: f64| per_cell[((per_cell.len() - 1) as f64 * f) as usize];
        SerialRho {
            rho,
            // The registered rule: the general summed form truncated at K = 1.
            phi_k1: 1.0 / (1.0 + 2.0 * rho * (1.0 - 1.0 / nbar)).max(1e-12),
            // The generous bound: the AR(1) closed form, which deflates harder at the same rho.
            phi_ar1: ((1.0 - rho) / (1.0 + rho)).max(0.0),
            n_bar: nbar,
            cells,
            rho_q25: q(0.25),
            rho_med: q(0.50),
            rho_q75: q(0.75),
        }
    }

    /// Fold another stretch of series into this model's **frozen** schema — the same bin edges,
    /// the same code alphabet, the same EMA factor — without refitting any of them.
    ///
    /// This is the shard operation: `fit` is `cleared().fold_more(h)` with the schema derived from
    /// `h`, and folding two shards separately then [`DirectFold::merge`]-ing them lands on exactly
    /// the same tables as folding them one after the other into the same model. Refitting the
    /// schema per shard would break that, which is why nothing here touches it.
    ///
    /// The EMA is restarted at `history[0]`, so `history` is treated as its own series: pass a
    /// different series or a disjoint stretch, not a continuation you want the anchor carried
    /// across.
    ///
    /// # Panics
    /// If `history` is empty or holds a non-finite value.
    pub fn fold_more(&mut self, history: &[f64]) {
        assert!(
            history.iter().all(|v| v.is_finite()),
            "DirectFold::fold_more: history must be all-finite (no NaN/inf)"
        );
        assert!(!history.is_empty(), "DirectFold::fold_more: empty history");

        let n = history.len();
        let h_max = self.cfg.max_horizon;
        let (season, n_phase) = (self.season, self.n_phase);
        let coding = self.coding;
        // The frozen ladder, read out before the borrow below. `Ladder` is `Copy`.
        let lad = self.lad;

        let mut anchor = Vec::with_capacity(n);
        let mut m = history[0];
        for &x in history {
            m += self.ema_a * (x - m);
            anchor.push(m);
        }

        // Destructured so the four tables, the alphabet and the prior are disjoint borrows in the
        // hot loop; this is a borrow-checker convenience, not a change of arithmetic.
        let DirectFold {
            codes,
            global_edges,
            dev_edges,
            l0,
            l1,
            l2,
            l3,
            phist,
            psum,
            pcnt,
            psq,
            ..
        } = self;

        // ── the fold ─────────────────────────────────────────────────────────────────────────
        //
        // `l` is the last observed index; `τ = l + h` is the target. Every quantity in the key is
        // read at `l`, every target at `τ > l`. Causality is a property of these two lines.
        for l in 0..n {
            let g = bin(anchor[l], global_edges);
            let d = bin(history[l] - anchor[l], dev_edges);
            for h in 1..=h_max {
                let tau = l + h;
                if tau >= n {
                    break;
                }
                let p = phase_of(tau, season, n_phase);
                let y = coded_target(history, &anchor, coding, season, l, h);
                let c = codes.code(y);
                let v = [g, d, p, h - 1];
                // A degenerate rung holds no rows at all — its key is its child's, so a row on it
                // would be the same conditional counted twice. `blend` then skips it on `n = 0`,
                // the same skip an empty cell already gets.
                l0.add(lad.index(0, v), y, c);
                if lad.active[1] {
                    l1.add(lad.index(1, v), y, c);
                }
                if lad.active[2] {
                    l2.add(lad.index(2, v), y, c);
                }
                if lad.active[3] {
                    l3.add(lad.index(3, v), y, c);
                }
                phist.add(c, 1);
                *psum += y;
                *psq += y * y;
                *pcnt += 1;
            }
        }
        self.refresh_alpha();
    }

    /// A model with this model's **frozen schema** and empty tables — the identity of the monoid
    /// [`DirectFold::merge`] operates in.
    #[must_use]
    pub fn cleared(&self) -> DirectFold {
        let k = self.codes.len();
        DirectFold {
            cfg: self.cfg,
            coding: self.coding,
            audit: self.audit,
            n_phase: self.n_phase,
            season: self.season,
            ema_a: self.ema_a,
            halflife: self.halflife,
            global_edges: self.global_edges.clone(),
            dev_edges: self.dev_edges.clone(),
            codes: self.codes.clone(),
            univ: self.univ,
            lad: self.lad,
            axis_rho: self.axis_rho,
            l0: Table::new(self.l0.cnt.len(), k),
            l1: Table::new(self.l1.cnt.len(), k),
            l2: Table::new(self.l2.cnt.len(), k),
            l3: Table::new(self.l3.cnt.len(), k),
            phist: Dense::zeros(k),
            psum: 0.0,
            pcnt: 0,
            psq: 0.0,
            // The identity of the merge monoid knows nothing at every level, which is exactly what
            // `alpha = ∞` says. `cleared().merge(&m)` then refreshes to `m`'s own alphas.
            alpha: [f64::INFINITY; 4],
            kids: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            prior_empty: self.prior_empty,
        }
    }

    /// `self ← self + other`. Commutative, associative, with [`DirectFold::cleared`] as identity.
    ///
    /// **Exact and bit-for-bit on every count**: the per-code histograms, the cell counts and the
    /// prior histogram are non-negative integers, and integer `+` is exactly associative and
    /// commutative. Merging shards in any order lands on the same table, bit for bit.
    ///
    /// The `sum: f64` control is added too, and *that* field is not an exact group — f64 addition
    /// is not associative, so two merge orders can differ in the last ulp of a cell mean. The
    /// distribution does not.
    ///
    /// # Panics
    /// If the two models do not share a schema (config, coding, edges, alphabet, season, EMA).
    /// Merging models fit with different bin edges would add counts addressed by different keys,
    /// which is not a sum of anything.
    pub fn merge(&mut self, other: &DirectFold) {
        self.assert_same_schema(other, "merge");
        self.l0.merge(&other.l0);
        self.l1.merge(&other.l1);
        self.l2.merge(&other.l2);
        self.l3.merge(&other.l3);
        self.phist.fuse(&other.phist);
        self.psum += other.psum;
        self.psq += other.psq;
        self.pcnt += other.pcnt;
        self.refresh_alpha();
    }

    /// `self ← self − other`: remove a shard that was folded in, **bit for bit**.
    ///
    /// Every count comes back to exactly what it was before the shard was added, because integer
    /// subtraction inverts integer addition exactly. This is the "exactly unfoldable" property the
    /// crate sells, now over the whole distribution rather than over a mean.
    ///
    /// The `sum: f64` control is *not* exactly invertible — `(a + b) − b == a` fails in f64
    /// whenever the addition rounded — so a mean read after an unlearn can differ from the mean
    /// before the merge in the last ulp. Stated, not hidden: it is a property of the retained
    /// scalar control, and the histogram the quantiles are read from has no such defect.
    ///
    /// # Panics
    /// If the schemas differ, or if any count would go negative.
    pub fn unlearn(&mut self, other: &DirectFold) {
        self.assert_same_schema(other, "unlearn");
        self.l0.unlearn(&other.l0);
        self.l1.unlearn(&other.l1);
        self.l2.unlearn(&other.l2);
        self.l3.unlearn(&other.l3);
        assert!(
            self.phist.try_unfuse(&other.phist).is_ok(),
            "DirectFold::unlearn: prior count would go negative"
        );
        self.psum -= other.psum;
        self.psq -= other.psq;
        self.pcnt = self
            .pcnt
            .checked_sub(other.pcnt)
            .expect("DirectFold::unlearn: prior row count would go negative");
        self.refresh_alpha();
    }

    fn assert_same_schema(&self, o: &DirectFold, op: &str) {
        assert!(self.cfg == o.cfg, "DirectFold::{op}: different configs");
        assert!(
            self.coding == o.coding,
            "DirectFold::{op}: different codings in force"
        );
        assert!(
            self.n_phase == o.n_phase,
            "DirectFold::{op}: different phase counts"
        );
        // A different drop order is a DIFFERENT LADDER, hence a different set of cells at L1..L3:
        // merging across it would add counts addressed by different keys and silently produce a
        // table that is neither. Refused per axis, pairwise — see D6.
        assert!(
            self.lad.order == o.lad.order,
            "DirectFold::{op}: different drop orders {:?} vs {:?} — the ladders marginalise \
             different axes, so L1..L3 are addressed by different keys",
            self.lad.order,
            o.lad.order
        );
        assert!(
            self.season == o.season,
            "DirectFold::{op}: different seasons"
        );
        assert!(
            self.ema_a.to_bits() == o.ema_a.to_bits(),
            "DirectFold::{op}: different EMA factors"
        );
        assert!(
            self.univ == o.univ,
            "DirectFold::{op}: one model is on the universal grid and the other is not"
        );
        if self.univ {
            // The shared grid IS the schema; the materialised cuts are that grid seen through
            // each series' own two moments, so requiring them to be bit-equal would be requiring
            // the two series to have the same mean and variance — which is the condition that
            // made a corpus prior inexpressible. What must agree is the *cardinality* of every
            // axis, because that is what the cell addresses are computed from.
            assert!(
                self.global_edges.len() == o.global_edges.len()
                    && self.dev_edges.len() == o.dev_edges.len()
                    && self.codes.len() == o.codes.len(),
                "DirectFold::{op}: different universal-grid cardinalities — the two tables are \
                 addressed by different keys"
            );
        } else {
            assert!(
                bits_eq(&self.global_edges, &o.global_edges)
                    && bits_eq(&self.dev_edges, &o.dev_edges)
                    && bits_eq(&self.codes.edges, &o.codes.edges)
                    && bits_eq(&self.codes.levels, &o.codes.levels),
                "DirectFold::{op}: different schema — the two tables are addressed by different keys"
            );
        }
    }

    /// Predict `horizon` steps from `context`. Each step is an independent cell read — there is
    /// no rollout, so `forecast(ctx, h)[..j] == forecast(ctx, j)` holds *by construction*.
    ///
    /// `context` is everything strictly before the forecast origin and must start at the same
    /// series index as the `history` passed to [`DirectFold::fit`] — see the module docs.
    ///
    /// **Which functional this emits is [`DfConfig::readout`]**, not a hard-coded choice. Under
    /// the default [`Readout::Mean`] it is bit-for-bit `forecast_steps(..).value`, the emission
    /// this crate has always made; under the other settings it is the corresponding readout of
    /// [`DirectFold::forecast_dist`]. All of them stay reachable at every setting.
    ///
    /// # Panics
    /// If `context` is empty or holds a non-finite value, or if `horizon > cfg.max_horizon`
    /// (the table has no cell for it; extrapolating off the last horizon cell would be a
    /// fabricated prediction).
    #[must_use]
    pub fn forecast(&self, context: &[f64], horizon: usize) -> Vec<f64> {
        match self.cfg.readout {
            // No histogram is needed, so none is blended: the scalar ladder, untouched.
            Readout::Mean => self
                .forecast_steps(context, horizon)
                .into_iter()
                .map(|s| s.value)
                .collect(),
            Readout::Median => self.forecast_median(context, horizon),
            Readout::ShrunkMedian => self.forecast_shrunk_median(context, horizon),
        }
    }

    /// The scalar `(sum, count)` ladder with per-step diagnostics — **always the mean**, whatever
    /// [`DfConfig::readout`] says, because `DfStep::value == anchor + coded` is the identity the
    /// fail-safe claim is checked through and it is about that ladder.
    ///
    /// Bit-for-bit the same numbers this returned before the cells held histograms: `value` comes
    /// from the `(sum, count)` control down the same ladder with the same weights.
    #[must_use]
    pub fn forecast_steps(&self, context: &[f64], horizon: usize) -> Vec<DfStep> {
        self.walk(context, horizon, false)
            .into_iter()
            .map(|d| d.step)
            .collect()
    }

    /// Predict `horizon` steps as **conditional distributions** rather than points.
    ///
    /// Each [`DfDist`] carries the blended categorical over [`CodeBook`] levels, the anchor, and
    /// the scalar-control step, so every functional — mean, median, any quantile set, and hence
    /// CRPS — is a read off one object. This is the emission surface; `forecast` and
    /// `forecast_steps` are the mean projection of it.
    ///
    /// # Panics
    /// Same as [`DirectFold::forecast_steps`].
    #[must_use]
    pub fn forecast_dist(&self, context: &[f64], horizon: usize) -> Vec<DfDist<'_>> {
        self.walk(context, horizon, true)
    }

    /// [`DirectFold::forecast`], read at the **median** instead of the mean — the L1-optimal point
    /// estimate, which is the functional MASE actually asks for.
    #[must_use]
    pub fn forecast_median(&self, context: &[f64], horizon: usize) -> Vec<f64> {
        self.forecast_dist(context, horizon)
            .iter()
            .map(DfDist::median)
            .collect()
    }

    /// [`DirectFold::forecast`], read at the **shrunk median** — see [`DfDist::shrunk_median`] for
    /// what that is and why it is not [`DirectFold::forecast_median`].
    #[must_use]
    pub fn forecast_shrunk_median(&self, context: &[f64], horizon: usize) -> Vec<f64> {
        self.forecast_dist(context, horizon)
            .iter()
            .map(DfDist::shrunk_median)
            .collect()
    }

    /// Per-step quantiles at the requested levels: `out[h - 1][j]` is quantile `qs[j]` of step `h`.
    #[must_use]
    pub fn forecast_quantiles(&self, context: &[f64], horizon: usize, qs: &[f64]) -> Vec<Vec<f64>> {
        self.forecast_dist(context, horizon)
            .iter()
            .map(|d| d.quantiles(qs))
            .collect()
    }

    /// The one forecast implementation. `want_dist` decides whether the categorical is blended as
    /// well as the scalar control; the scalar path is identical either way.
    fn walk(&self, context: &[f64], horizon: usize, want_dist: bool) -> Vec<DfDist<'_>> {
        assert!(
            context.iter().all(|v| v.is_finite()),
            "DirectFold::forecast: context must be all-finite (no NaN/inf)"
        );
        assert!(!context.is_empty(), "DirectFold::forecast: empty context");
        assert!(
            horizon <= self.cfg.max_horizon,
            "DirectFold::forecast: horizon {horizon} exceeds max_horizon {} — the table holds no \
             cell for it; refit with a larger max_horizon",
            self.cfg.max_horizon
        );

        // The EMA is a one-sided recursion, so replaying it over `context` reproduces exactly the
        // value `fit` would have held at this index had `history == context`.
        let mut m = context[0];
        for &x in context {
            m += self.ema_a * (x - m);
        }
        let l = context.len() - 1;
        let g = bin(m, &self.global_edges);
        let d = bin(context[l] - m, &self.dev_edges);

        let _h_max = self.cfg.max_horizon;
        let lad = &self.lad;

        let mut out = Vec::with_capacity(horizon);
        for h in 1..=horizon {
            let tau = l + h;
            let p = phase_of(tau, self.season, self.n_phase);
            let v = [g, d, p, h - 1];
            let idx = [
                lad.index(0, v),
                lad.index(1, v),
                lad.index(2, v),
                lad.index(3, v),
            ];
            // A degenerate rung is not addressable — it holds no rows and its table is empty, so
            // it reads as the empty cell it is and `blend` skips it.
            let cells = [
                self.l0.get(idx[0]),
                if lad.active[1] {
                    self.l1.get(idx[1])
                } else {
                    (0.0, 0)
                },
                if lad.active[2] {
                    self.l2.get(idx[2])
                } else {
                    (0.0, 0)
                },
                if lad.active[3] {
                    self.l3.get(idx[3])
                } else {
                    (0.0, 0)
                },
            ];
            let (coded, backoff, prior_weight, level_used) = self.blend(&idx, &cells);
            // Every anchor is a function of `context` alone — `m` is the one-sided EMA replayed
            // over it, `context[snaive_index(l, h, ..)]` is a point of it at an index `<= l`.
            //
            // The cell distribution is over CODED values, so the distribution of the emission is
            // that distribution SHIFTED by the anchor. Shifting is monotone, so every quantile
            // shifts with it: `Q_q(anchor + R) == anchor + Q_q(R)`. That identity is why the
            // anchor may be added after the quantile is taken.
            //
            // ASSERTED (NOT PROVED). Shift-equivariance of the quantile function is textbook and
            // this code's tests exercise it, but no theorem for it exists in any of the four
            // corpora: `prior-art.sh quantile` returns one declaration, `Runtime/ModelSeed.lean`'s
            // `def quantileLevels`, and zero theorems. Do not upgrade this to a citation without
            // proving it at rung 1 — the object would be the codebook's DISCRETE quantile
            // (`DfDist::quantiles` over an integer histogram), where the ties and the `≥` convention
            // are the whole content, not the continuous statement.
            let anchor = match self.coding {
                TargetCoding::Level => 0.0,
                TargetCoding::AnchorResidual => m,
                TargetCoding::SeasonalResidual => context[snaive_index(l, h, self.season)],
                TargetCoding::Conditional => {
                    unreachable!("Conditional is resolved to a fixed coding at fit time")
                }
            };
            let value = anchor + coded;
            let step = DfStep {
                value,
                coded,
                anchor,
                horizon: h,
                phase: p,
                primary_count: cells[0].1,
                backoff,
                prior_weight,
                level_used,
            };
            let p_of_c = if want_dist {
                self.blend_dist(&idx, &cells)
            } else {
                None
            };
            // The ladder's own components, coarse to fine, with the weights `blend` uses. An
            // empty cell gets weight 0 and is skipped, exactly as `blend` skips it.
            let mut comp = [(0.0f64, 0.0f64, &[][..]); 4];
            if p_of_c.is_some() {
                for (slot, lvl) in (0..4).rev().enumerate() {
                    let n = cells[lvl].1;
                    if n == 0 {
                        continue;
                    }
                    let nf = f64::from(n);
                    let table = match lvl {
                        0 => &self.l0,
                        1 => &self.l1,
                        2 => &self.l2,
                        _ => &self.l3,
                    };
                    comp[slot] = (self.lambda(lvl, idx[lvl], n), nf, table.codes(idx[lvl]));
                }
            }
            out.push(DfDist {
                step,
                levels: self.codes.levels(),
                p: p_of_c,
                prior_coded: self.prior_coded(),
                comp,
                prior_hist: self.phist.as_slice(),
                prior_n: self.pcnt as f64,
            });
        }
        out
    }

    /// Coarse-to-fine count-confidence blend down `[L3, L2, L1, L0]` onto the series mean.
    ///
    /// Returns `(estimate, 1 − w₀, prior weight, finest non-empty level)`. An empty cell is
    /// skipped outright (`w = 0`), so it contributes nothing rather than contributing noise.
    fn blend(&self, idx: &[usize; 4], cells: &[(f64, u32); 4]) -> (f64, f64, f64, u8) {
        let mut est = self.prior_coded();
        let mut prior_weight = 1.0f64;
        let mut w0 = 0.0f64;
        let mut level_used = 4u8;
        for lvl in (0..4).rev() {
            let (s, c) = cells[lvl];
            if c == 0 {
                continue;
            }
            let cf = c as f64;
            let w = self.lambda(lvl, idx[lvl], c);
            est = w * (s / cf) + (1.0 - w) * est;
            prior_weight *= 1.0 - w;
            level_used = lvl as u8;
            if lvl == 0 {
                w0 = w;
            }
        }
        (est, 1.0 - w0, prior_weight, level_used)
    }

    /// The ladder's interpolation weight for the cell at `idx` on level `lvl`, holding `n > 0`
    /// observations. **The one place the two [`Read`] faces differ.**
    ///
    /// ```text
    ///   NbSubtractive   n / (n + α)   α = shrinkage_alpha
    ///   BuAdditive      n / (n + D)   D = that cell's distinct-continuation count
    /// ```
    ///
    /// Under [`Read::NbSubtractive`] this is `cf / (cf + alpha)` with `cf = n as f64`, exactly the
    /// expression that was written inline before the second face existed, so the default arm is
    /// bit-identical to every number already committed.
    #[inline]
    fn lambda(&self, lvl: usize, i: usize, n: u32) -> f64 {
        let mut nf = n as f64;
        let floor = match self.cfg.read {
            Read::NbSubtractive => self.cfg.shrinkage_alpha,
            // The one read that changes `n` rather than the floor. `kids[0]` is empty, so L0 is
            // untouched and `backoff` is bit-identical to the default read.
            Read::Clustered => {
                if let Some(&c) = self.kids[lvl].get(i) {
                    let rho = self.child_rho(lvl);
                    if c > 0 && rho > 0.0 {
                        let mbar = nf / f64::from(c);
                        nf /= 1.0 + (mbar - 1.0) * rho;
                    }
                }
                self.alpha[lvl]
            }
            // `alpha[lvl] == ∞` is the level that explains nothing, and IEEE gives `n/(n+∞) == 0`
            // for finite `n` with no branch — the same zero an empty cell contributes, so the
            // weight passes to the coarser rung and, if every rung is like this, to the prior.
            Read::SignalRatio => self.alpha[lvl],
            Read::BuAdditive => {
                let t = match lvl {
                    0 => &self.l0,
                    1 => &self.l1,
                    2 => &self.l2,
                    _ => &self.l3,
                };
                f64::from(t.distinct(i))
            }
        };
        nf / (nf + floor)
    }

    /// Swap the read on an **already fitted** table. The read is a merge on the same counts, so
    /// this changes no cell and refits nothing — which is what makes the two-read comparison free
    /// and makes it a comparison of reads rather than of models.
    pub fn set_read(&mut self, read: Read) {
        self.cfg.read = read;
        self.refresh_alpha();
    }

    /// Recompute `alpha[l] = σ̂²/τ̂_l²` for all four levels from the tables as they now stand.
    ///
    /// A no-op under any read but [`Read::SignalRatio`], so the default arm pays nothing and stays
    /// bit-identical. Called from every entry point that can change a count — `fold_more` (hence
    /// `fit`), `merge`, `unlearn`, `set_read` — which is what makes `alpha` **derived** state: two
    /// merge orders landing on the same table land on the same `alpha`, and an `unlearn` restores
    /// the read along with the counts. Nothing here is carried across a merge, so nothing here can
    /// make the merge order-dependent.
    fn refresh_alpha(&mut self) {
        if self.cfg.read != Read::SignalRatio && self.cfg.read != Read::Clustered {
            self.alpha = [f64::INFINITY; 4];
            self.kids = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            return;
        }
        let (psq, psum, pcnt) = (self.psq, self.psum, self.pcnt);
        self.alpha = [
            level_alpha(&self.l0, psq, psum, pcnt),
            level_alpha(&self.l1, psq, psum, pcnt),
            level_alpha(&self.l2, psq, psum, pcnt),
            level_alpha(&self.l3, psq, psum, pcnt),
        ];
        if self.cfg.read == Read::Clustered {
            self.refresh_kids();
        }
    }

    /// `ρ_{l−1} = 1/(1 + α_{l−1})`, the CHILD level's intra-class correlation. `0` at L0 (no
    /// children) and `0` wherever the child level is unidentified (`α = ∞`) — the null reached
    /// exactly, with no threshold, the same edge [`level_alpha`] already has, and carrying the same
    /// warrant: the absence of a tunable cut is checkable here, the reading of that edge as *"the
    /// child level explains nothing"* is asserted, not proved (see [`level_alpha`]).
    #[inline]
    fn child_rho(&self, lvl: usize) -> f64 {
        if lvl == 0 || !self.alpha[lvl - 1].is_finite() {
            0.0
        } else {
            1.0 / (1.0 + self.alpha[lvl - 1])
        }
    }

    /// Recompute `kids[l][i]`, the occupied-child count of every cell on the coarse rungs, by the
    /// same index arithmetic `fold_more` uses. Reads the `u32` count face only, so it is exact and
    /// merge-order-free; it is **derived** state, rebuilt from the tables rather than carried.
    fn refresh_kids(&mut self) {
        let (n_phase, h_max, n_dev, n_glob) = (
            self.n_phase,
            self.cfg.max_horizon,
            self.cfg.n_deviation,
            self.cfg.n_global,
        );
        self.kids[0] = Vec::new();
        for lvl in 1..4usize {
            let (parent_len, child) = match lvl {
                1 => (self.l1.cnt.len(), &self.l0),
                2 => (self.l2.cnt.len(), &self.l1),
                _ => (self.l3.cnt.len(), &self.l2),
            };
            let mut v = vec![0u32; parent_len];
            for (j, slot) in v.iter_mut().enumerate() {
                let c = match lvl {
                    1 => {
                        let (q, hh) = (j / h_max, j % h_max);
                        let (g, p) = (q / n_phase, q % n_phase);
                        (0..n_dev)
                            .filter(|d| {
                                child.cnt.get(((g * n_dev + d) * n_phase + p) * h_max + hh) > 0
                            })
                            .count()
                    }
                    2 => {
                        let (p, hh) = (j / h_max, j % h_max);
                        (0..n_glob)
                            .filter(|g| child.cnt.get((g * n_phase + p) * h_max + hh) > 0)
                            .count()
                    }
                    _ => (0..h_max)
                        .filter(|hh| child.cnt.get(j * h_max + hh) > 0)
                        .count(),
                };
                *slot = c as u32;
            }
            self.kids[lvl] = v;
        }
    }

    /// The per-level noise-to-signal ratios [`Read::SignalRatio`] shrinks by, `[L0, L1, L2, L3]`.
    /// `∞` is "this level's key explains nothing beyond sampling noise" — the null. `[∞; 4]` under
    /// any other read, where the array is not consulted.
    #[must_use]
    pub fn signal_alpha(&self) -> [f64; 4] {
        self.alpha
    }

    /// Which read this model will be read with.
    #[must_use]
    pub fn read(&self) -> Read {
        self.cfg.read
    }

    /// The EMA anchor's halflife in samples, as [`DirectFold::fit`] resolved it — the caller's
    /// [`DfConfig::ema_halflife`] when set, otherwise whatever [`HalflifeRule`] assigned. `0.0`
    /// means the anchor is the last observation exactly.
    ///
    /// This is the diagnostic clause H5 of the `LocalLevel` pre-registration is settled on.
    #[must_use]
    pub fn ema_halflife(&self) -> f64 {
        self.halflife
    }

    /// The EMA smoothing factor `a` in `m_l = (1−a)·m_{l−1} + a·x_l`. The quantity every arithmetic
    /// path actually reads, and the one [`DirectFold::merge`] checks schemas on.
    #[must_use]
    pub fn ema_factor(&self) -> f64 {
        self.ema_a
    }

    /// The same ladder, the same weights, applied to **distributions** instead of to means.
    ///
    /// ```text
    ///   P ← w · P(cell) + (1 − w) · P,      w = n / (n + α)
    /// ```
    ///
    /// The blend is a convex combination of probability vectors, so the result is a probability
    /// vector, and because the map `P ↦ Σ P(c)·level(c)` is linear the mean of this blend equals
    /// the blend of the (quantised) cell means. **No other functional commutes like that**: the
    /// median of a mixture is not the mixture of the medians, which is precisely why keeping the
    /// distribution through the ladder is not the same as collapsing at each level.
    ///
    /// `None` when the model folded no row at all — there is no distribution, and every readout
    /// falls through to the scalar prior, exactly as [`DirectFold::blend`] does.
    fn blend_dist(&self, idx: &[usize; 4], cells: &[(f64, u32); 4]) -> Option<Vec<f64>> {
        if self.pcnt == 0 {
            return None;
        }
        let k = self.codes.len();
        let inv = 1.0 / self.pcnt as f64;
        let mut p: Vec<f64> = self.phist.iter().map(|&c| c as f64 * inv).collect();
        let tables = [&self.l0, &self.l1, &self.l2, &self.l3];
        for lvl in (0..4).rev() {
            let c = cells[lvl].1;
            if c == 0 {
                continue;
            }
            let cf = c as f64;
            let w = self.lambda(lvl, idx[lvl], c);
            let hist = tables[lvl].codes(idx[lvl]);
            let scale = w / cf;
            let keep = 1.0 - w;
            for j in 0..k {
                p[j] = f64::from(hist[j]) * scale + keep * p[j];
            }
        }
        Some(p)
    }

    /// The `L4` unconditional mean in coded space, or the fit-time fallback when no row was
    /// foldable. Bit-identical to the `prior` field this replaces.
    #[inline]
    fn prior_coded(&self) -> f64 {
        if self.pcnt > 0 {
            self.psum / self.pcnt as f64
        } else {
            self.prior_empty
        }
    }

    /// The frozen code alphabet the cell histograms are indexed by.
    #[inline]
    #[must_use]
    pub fn codebook(&self) -> &CodeBook {
        &self.codes
    }

    /// The raw per-code ledger of ladder level `k ∈ 0..4`, `cells · n_codes` counts, cell-major.
    ///
    /// Exposed so the monoid law can be *asserted from outside* rather than asserted about: a
    /// merge and an unlearn must leave this array bit-for-bit identical, and a caller that cannot
    /// see the array cannot check that.
    ///
    /// # Panics
    /// If `level >= 4`.
    #[must_use]
    pub fn code_ledger(&self, level: usize) -> &[u32] {
        match level {
            0 => self.l0.hist.as_slice(),
            1 => self.l1.hist.as_slice(),
            2 => self.l2.hist.as_slice(),
            3 => self.l3.hist.as_slice(),
            _ => panic!("DirectFold::code_ledger: level {level} — the ladder has levels 0..4"),
        }
    }

    /// The `L4` unconditional ledger: how many folded rows carried each code.
    #[inline]
    #[must_use]
    pub fn prior_ledger(&self) -> &[u64] {
        self.phist.as_slice()
    }

    /// The config this model was fit with — the coding *requested*, which may be
    /// [`TargetCoding::Conditional`]. For the coding in force, use [`DirectFold::coding`].
    #[inline]
    #[must_use]
    pub fn config(&self) -> DfConfig {
        self.cfg
    }

    /// The coding actually in force. Equals `config().target` for the three fixed codings, and is
    /// the resolved choice under [`TargetCoding::Conditional`] — never `Conditional` itself.
    #[inline]
    #[must_use]
    pub fn coding(&self) -> TargetCoding {
        self.coding
    }

    /// The [`TargetCoding::Conditional`] decision record: the three fallbacks' training errors and
    /// the row count they were computed on. `None` under a fixed coding, because no choice was
    /// made. Every field is a function of the fit history alone.
    #[inline]
    #[must_use]
    pub fn fallback_audit(&self) -> Option<FallbackAudit> {
        self.audit
    }

    /// Occupancy of every ladder level, for the cell-budget argument. Report this next to any
    /// error number: a table whose primary level is 3% occupied is a climatology in disguise.
    #[must_use]
    pub fn occupancy(&self) -> Occupancy {
        Occupancy {
            n_train_obs: self.pcnt,
            n_phase: self.n_phase,
            cells: [
                self.l0.cnt.len(),
                self.l1.cnt.len(),
                self.l2.cnt.len(),
                self.l3.cnt.len(),
            ],
            occupied: [
                self.l0.occupied(),
                self.l1.occupied(),
                self.l2.occupied(),
                self.l3.occupied(),
            ],
        }
    }

    /// The unconditional (`L4`) mean, in coded space.
    #[inline]
    #[must_use]
    pub fn prior(&self) -> f64 {
        self.prior_coded()
    }

    /// Rows folded so far — `Σ` over origins of the horizons that had a target.
    #[inline]
    #[must_use]
    pub fn n_train_obs(&self) -> u64 {
        self.pcnt
    }

    /// Effective phase count — `cfg.n_phase` if set, else the season passed to [`DirectFold::fit`].
    #[inline]
    #[must_use]
    pub fn n_phase(&self) -> usize {
        self.n_phase
    }
}

/// How full the four tables are. `cells[k]` / `occupied[k]` are level `Lk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Occupancy {
    pub n_train_obs: u64,
    pub n_phase: usize,
    pub cells: [usize; 4],
    pub occupied: [usize; 4],
}

impl Occupancy {
    /// Fraction of level-`k` cells that hold at least one observation.
    #[must_use]
    pub fn fill(&self, level: usize) -> f64 {
        if self.cells[level] == 0 {
            0.0
        } else {
            self.occupied[level] as f64 / self.cells[level] as f64
        }
    }
    /// Mean observations per *occupied* level-`k` cell.
    #[must_use]
    pub fn per_occupied(&self, level: usize) -> f64 {
        if self.occupied[level] == 0 {
            0.0
        } else {
            self.n_train_obs as f64 / self.occupied[level] as f64
        }
    }
}

impl fmt::Display for Occupancy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} obs, {} phases;", self.n_train_obs, self.n_phase)?;
        for k in 0..4 {
            write!(
                f,
                " L{k} {}/{} ({:.1}% full, {:.1}/cell)",
                self.occupied[k],
                self.cells[k],
                100.0 * self.fill(k),
                self.per_occupied(k)
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `value == anchor + coded`, exactly, under every coding — the identity the fail-safe claim
    /// rests on. Under `Level` the anchor is `0.0`, which makes the three codings comparable.
    #[test]
    fn value_is_anchor_plus_coded_under_every_coding() {
        let xs: Vec<f64> = (0..600)
            .map(|i| ((i % 24) as f64 * 0.7).sin() * 5.0 + 20.0 + i as f64 * 0.01)
            .collect();
        for target in [
            TargetCoding::Level,
            TargetCoding::AnchorResidual,
            TargetCoding::SeasonalResidual,
            TargetCoding::Conditional,
        ] {
            let cfg = DfConfig {
                target,
                ..DfConfig::default()
            };
            let m = DirectFold::fit(&xs, 24, cfg);
            assert_ne!(
                m.coding(),
                TargetCoding::Conditional,
                "the coding in force is always fixed"
            );
            for s in m.forecast_steps(&xs, 48) {
                assert_eq!(
                    s.value.to_bits(),
                    (s.anchor + s.coded).to_bits(),
                    "{target:?}"
                );
            }
            if m.coding() == TargetCoding::Level {
                assert!(m.forecast_steps(&xs, 48).iter().all(|s| s.anchor == 0.0));
            }
        }
    }

    /// The conditional rule is *equivalent to the coding it selects* — not merely similar. If the
    /// two ever diverged, every column of `bench_anchor.rs` that reads the conditional variant   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
    /// would be measuring something the fixed codings are not.
    #[test]
    fn conditional_is_bit_identical_to_the_coding_it_chooses() {
        let cases: Vec<Vec<f64>> = vec![
            // a clean cycle: no drift
            (0..600)
                .map(|i| ((i % 24) as f64 * 0.7).sin() * 5.0 + 20.0)
                .collect(),
            // a monotone trend: the series has moved and keeps moving
            (0..600).map(|i| 100.0 + 2.0 * i as f64).collect(),
            // intermittent counts: mostly zeros, no level movement
            (0..600)
                .map(|i| if i % 13 == 0 { 4.0 } else { 0.0 })
                .collect(),
        ];
        for xs in &cases {
            let cond = DirectFold::fit(
                xs,
                24,
                DfConfig {
                    target: TargetCoding::Conditional,
                    ..DfConfig::default()
                },
            );
            let picked = cond.coding();
            let fixed = DirectFold::fit(
                xs,
                24,
                DfConfig {
                    target: picked,
                    ..DfConfig::default()
                },
            );
            let a: Vec<u64> = cond.forecast(xs, 48).iter().map(|v| v.to_bits()).collect();
            let b: Vec<u64> = fixed.forecast(xs, 48).iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                a, b,
                "conditional picked {picked:?} but did not behave as it"
            );
            let audit = cond
                .fallback_audit()
                .expect("conditional records its decision");
            assert!(audit.rows > 0);
            let k = FIXED_CODINGS.iter().position(|c| *c == picked).unwrap();
            assert!(
                FIXED_CODINGS
                    .iter()
                    .enumerate()
                    .all(|(j, _)| audit.mae[k] <= audit.mae[j]),
                "the chosen coding is not the argmin: {audit:?}"
            );
            println!(
                "conditional: {picked:?} from mae {:?} on {} rows",
                audit.mae, audit.rows
            );
        }
        let pick = |xs: &Vec<f64>| {
            DirectFold::fit(
                xs,
                24,
                DfConfig {
                    target: TargetCoding::Conditional,
                    ..DfConfig::default()
                },
            )
            .coding()
        };
        assert_ne!(
            pick(&cases[1]),
            pick(&cases[2]),
            "the rule returns the same coding on a moving series and on intermittent counts — it \
             is not discriminating, so it is not a rule"
        );
        assert_eq!(
            pick(&cases[2]),
            TargetCoding::Level,
            "intermittent counts have not moved"
        );
    }

    /// A fixed coding records no decision, and the conditional path never leaves `Conditional` in
    /// force. Both halves of the invariant the `unreachable!()` arms rest on.
    #[test]
    fn a_fixed_coding_records_no_decision() {
        let xs: Vec<f64> = (0..200).map(|i| (i as f64 * 0.3).sin() + 5.0).collect();
        for target in FIXED_CODINGS {
            let m = DirectFold::fit(
                &xs,
                24,
                DfConfig {
                    target,
                    ..DfConfig::default()
                },
            );
            assert_eq!(m.coding(), target);
            assert!(
                m.fallback_audit().is_none(),
                "{target:?} made no choice to record"
            );
        }
    }

    // ── the histogram, and the algebra it has to keep ────────────────────────────────────────

    fn bits(xs: &[f64]) -> Vec<u64> {
        xs.iter().map(|v| v.to_bits()).collect()
    }

    fn tbl(m: &DirectFold, lvl: usize) -> &Table {
        match lvl {
            0 => &m.l0,
            1 => &m.l1,
            2 => &m.l2,
            _ => &m.l3,
        }
    }

    /// Integer-valued shards, so the retained `sum: f64` control is *also* exactly reversible and
    /// the test can assert the strongest form of the claim on every field at once. The histogram's
    /// exactness does not depend on this; the scalar control's does, which is the point.
    fn integer_shards() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let a: Vec<f64> = (0..400).map(|i| ((i * 7) % 23) as f64).collect();
        let b: Vec<f64> = (0..350).map(|i| ((i * 13) % 19) as f64 + 3.0).collect();
        let c: Vec<f64> = (0..300).map(|i| ((i * 5) % 31) as f64 - 8.0).collect();
        (a, b, c)
    }

    /// The load-bearing property, asserted rather than asserted about: per-code histograms are a
    /// commutative monoid under `+`, so shards merge in **any order** to the same bytes, and a
    /// merged shard can be removed **bit for bit**.
    #[test]
    fn the_per_code_histogram_merges_and_unlearns_bit_exactly() {
        let (xa, xb, xc) = integer_shards();
        for target in FIXED_CODINGS {
            let cfg = DfConfig {
                target,
                max_horizon: 12,
                ..DfConfig::default()
            };
            let base = DirectFold::fit(&xa, 12, cfg);

            let mut a = base.cleared();
            a.fold_more(&xa);
            let mut b = base.cleared();
            b.fold_more(&xb);
            let mut c = base.cleared();
            c.fold_more(&xc);

            // identity
            let mut id = a.clone();
            id.merge(&base.cleared());
            for lvl in 0..4 {
                assert_eq!(
                    id.code_ledger(lvl),
                    a.code_ledger(lvl),
                    "{target:?}: identity, L{lvl}"
                );
            }

            // commutativity and associativity, on the ledger
            let mut abc = a.clone();
            abc.merge(&b);
            abc.merge(&c);
            let mut cba = c.clone();
            cba.merge(&b);
            cba.merge(&a);
            let mut bc = b.clone();
            bc.merge(&c);
            let mut a_bc = a.clone();
            a_bc.merge(&bc);
            for lvl in 0..4 {
                assert_eq!(
                    abc.code_ledger(lvl),
                    cba.code_ledger(lvl),
                    "{target:?}: commute L{lvl}"
                );
                assert_eq!(
                    abc.code_ledger(lvl),
                    a_bc.code_ledger(lvl),
                    "{target:?}: associate L{lvl}"
                );
            }
            assert_eq!(
                abc.prior_ledger(),
                cba.prior_ledger(),
                "{target:?}: prior ledger commutes"
            );
            assert_eq!(abc.pcnt, cba.pcnt);

            // a merge is the same table as folding both shards into one model
            let mut both = base.cleared();
            both.fold_more(&xa);
            both.fold_more(&xb);
            let mut ab = a.clone();
            ab.merge(&b);
            for lvl in 0..4 {
                assert_eq!(
                    ab.code_ledger(lvl),
                    both.code_ledger(lvl),
                    "{target:?}: merge is not the fold, L{lvl}"
                );
                assert_eq!(
                    tbl(&ab, lvl).cnt,
                    tbl(&both, lvl).cnt,
                    "{target:?}: cell counts differ L{lvl}"
                );
            }

            // Exact unlearning: remove `b` and land back on `a`, **bit for bit**, on every count.
            let mut back = ab.clone();
            back.unlearn(&b);
            for lvl in 0..4 {
                assert_eq!(
                    back.code_ledger(lvl),
                    a.code_ledger(lvl),
                    "{target:?}: unlearn L{lvl}"
                );
                assert_eq!(
                    tbl(&back, lvl).cnt,
                    tbl(&a, lvl).cnt,
                    "{target:?}: unlearn counts L{lvl}"
                );
            }
            assert_eq!(
                back.prior_ledger(),
                a.prior_ledger(),
                "{target:?}: unlearn prior ledger"
            );
            assert_eq!(back.pcnt, a.pcnt);

            // The `sum: f64` control is a different story, and the difference is the point.
            //
            // Under `Level` the shards are integer-valued, every addition was exact, and the
            // subtraction inverts it bit for bit. Under either RESIDUAL coding the accumulated
            // value is `x[τ] − anchor`, the anchor is a non-terminating EMA, the additions rounded,
            // and `(a + b) − b == a` is simply false in f64. The histogram has no such defect
            // because it is integers. That is not a caveat bolted on to a claim — it is the reason
            // the distribution is the object and the scalar pair is only a control.
            for lvl in 0..4 {
                let (s0, s1) = (tbl(&a, lvl).sum.as_slice(), tbl(&back, lvl).sum.as_slice());
                if target == TargetCoding::Level {
                    assert_eq!(bits(s1), bits(s0), "{target:?}: unlearn sums L{lvl}");
                } else {
                    let worst = s0
                        .iter()
                        .zip(s1)
                        .map(|(x, y)| (x - y).abs() / x.abs().max(1.0))
                        .fold(0.0f64, f64::max);
                    assert!(
                        worst < 1e-12,
                        "{target:?}: unlearn sums L{lvl} drifted by {worst}"
                    );
                }
            }

            // And the property has to survive to the EMISSION or it is a property of a data
            // structure nobody reads. The median and every quantile are functions of the integer
            // ledger and the frozen alphabet alone, so they come back bit-identical under every
            // coding — including the ones where the mean does not.
            let qs = [0.1, 0.5, 0.9];
            assert_eq!(
                bits(&back.forecast_median(&xa, 12)),
                bits(&a.forecast_median(&xa, 12)),
                "{target:?}: median emission after unlearn"
            );
            // The shrunk median reads the SAME integers through the ladder's own weights, so it
            // is under exactly the same obligation and it is asserted separately rather than
            // assumed to follow from the mixture median's.
            assert_eq!(
                bits(&back.forecast_shrunk_median(&xa, 12)),
                bits(&a.forecast_shrunk_median(&xa, 12)),
                "{target:?}: shrunk-median emission after unlearn"
            );
            let qa: Vec<f64> = a
                .forecast_quantiles(&xa, 12, &qs)
                .into_iter()
                .flatten()
                .collect();
            let qb: Vec<f64> = back
                .forecast_quantiles(&xa, 12, &qs)
                .into_iter()
                .flatten()
                .collect();
            assert_eq!(
                bits(&qa),
                bits(&qb),
                "{target:?}: quantile emission after unlearn"
            );
            if target == TargetCoding::Level {
                assert_eq!(
                    bits(&back.forecast(&xa, 12)),
                    bits(&a.forecast(&xa, 12)),
                    "{target:?}: mean emission after unlearn"
                );
            }
        }
    }

    /// Removing something that was never folded in is a caller error, not a clamp.
    #[test]
    #[should_panic(expected = "would go negative")]
    fn unlearning_what_was_never_folded_panics() {
        let (xa, xb, _) = integer_shards();
        let base = DirectFold::fit(
            &xa,
            12,
            DfConfig {
                max_horizon: 12,
                ..DfConfig::default()
            },
        );
        let mut a = base.cleared();
        a.fold_more(&xa);
        let mut b = base.cleared();
        b.fold_more(&xb);
        // `a` never absorbed `b`.
        a.unlearn(&b);
    }

    /// Tables addressed by different cuts are not summable, and saying so loudly is the whole
    /// safety of the merge.
    #[test]
    #[should_panic(expected = "different schema")]
    fn merging_across_schemas_panics() {
        let xa: Vec<f64> = (0..400).map(|i| (i as f64 * 0.31).sin()).collect();
        let xb: Vec<f64> = (0..400).map(|i| (i as f64 * 0.11).cos() * 40.0).collect();
        let cfg = DfConfig {
            max_horizon: 12,
            ..DfConfig::default()
        };
        let mut a = DirectFold::fit(&xa, 12, cfg);
        let b = DirectFold::fit(&xb, 12, cfg);
        a.merge(&b);
    }

    /// **Gate A5 of `modelfold/UNIVERSAL.md`, and the whole point of the universal grid.**
    ///
    /// The two series below have different means, different scales and different shapes. Under the
    /// shipped schema their cuts are their own order statistics and a merge is refused — that is
    /// `merging_across_schemas_panics` directly above, and it is correct. Under the universal grid
    /// the cuts are one shared grid seen through each series' two moments, so the merge is
    /// *expressible*, which is the precondition Gate 5 found to be missing for a corpus prior.
    ///
    /// This asserts expressibility and the monoid, not accuracy. Whether such a merge *helps* is
    /// Gate B and is not claimed here.
    #[test]
    fn the_universal_grid_makes_a_cross_series_merge_expressible() {
        let xa: Vec<f64> = (0..400).map(|i| (i as f64 * 0.31).sin()).collect();
        let xb: Vec<f64> = (0..400)
            .map(|i| (i as f64 * 0.11).cos() * 40.0 + 1000.0)
            .collect();
        let cfg = DfConfig {
            max_horizon: 12,
            universal: true,
            ..DfConfig::default()
        };

        let mut a = DirectFold::fit(&xa, 12, cfg);
        let b = DirectFold::fit(&xb, 12, cfg);
        assert!(
            !bits_eq(&a.global_edges, &b.global_edges),
            "the two series must have genuinely different materialised cuts, or this proves nothing"
        );

        // Expressible: the merge is accepted where the control refuses it.
        let before = a.pcnt;
        a.merge(&b);
        assert_eq!(a.pcnt, before + b.pcnt, "merge must add the donor's mass");

        // And it is still a group: unlearning the donor restores the table bit-for-bit.
        let mut c = DirectFold::fit(&xa, 12, cfg);
        let mut d = c.clone();
        d.merge(&b);
        d.unlearn(&b);
        assert_eq!(d.pcnt, c.pcnt);
        assert_eq!(
            d.psum.to_bits(),
            c.psum.to_bits(),
            "unlearn must restore the sum bit-exactly"
        );
        c.refresh_alpha();
        assert!(
            d.l0.codes(0) == c.l0.codes(0),
            "unlearn must restore the L0 histogram cell for cell"
        );
    }

    /// The universal grid must stay refused against the shipped one — a model on a shared grid and
    /// a model on its own order statistics are addressed by different keys whatever the numbers say.
    ///
    /// The refusal arrives through the *config* clause rather than the grid clause, because
    /// `universal` is part of [`DfConfig`]. That is the stronger of the two guards: it fires
    /// before a single edge is compared. The `univ` field check behind it covers the env-var
    /// route, where the flag is not in the config at all.
    #[test]
    #[should_panic(expected = "different configs")]
    fn a_universal_model_will_not_merge_with_a_fitted_one() {
        let xs: Vec<f64> = (0..400).map(|i| (i as f64 * 0.31).sin()).collect();
        let mut a = DirectFold::fit(
            &xs,
            12,
            DfConfig {
                max_horizon: 12,
                universal: true,
                ..DfConfig::default()
            },
        );
        let b = DirectFold::fit(
            &xs,
            12,
            DfConfig {
                max_horizon: 12,
                ..DfConfig::default()
            },
        );
        a.merge(&b);
    }

    /// `forecast` is exactly `forecast_dist().mean()` — the scalar path is one projection of the
    /// distributional one, not a second implementation that could drift from it.
    #[test]
    fn the_mean_readout_is_the_scalar_emission_bit_for_bit() {
        let xs: Vec<f64> = (0..900)
            .map(|i| ((i % 24) as f64 * 0.7).sin() * 5.0 + 20.0 + i as f64 * 0.003)
            .collect();
        for target in [
            TargetCoding::Level,
            TargetCoding::AnchorResidual,
            TargetCoding::SeasonalResidual,
            TargetCoding::Conditional,
        ] {
            // `Readout::Mean` is asked for explicitly: this test is *about* the mean readout, so
            // it must not silently start testing a different one if the default moves.
            let cfg = DfConfig {
                target,
                readout: Readout::Mean,
                ..DfConfig::default()
            };
            let m = DirectFold::fit(&xs, 24, cfg);
            let point = m.forecast(&xs, 48);
            let dist = m.forecast_dist(&xs, 48);
            assert_eq!(
                bits(&point),
                bits(&dist.iter().map(DfDist::mean).collect::<Vec<_>>()),
                "{target:?}"
            );
        }
    }

    /// Every folded row is counted exactly once in the prior ledger, and the `L3` ledger's column
    /// sums are that same vector — the two are the same object read at two coarsenesses.
    #[test]
    fn the_prior_ledger_is_the_column_sum_of_the_phase_ledger() {
        let xs: Vec<f64> = (0..700)
            .map(|i| ((i % 24) as f64 * 0.7).sin() * 5.0 + 20.0)
            .collect();
        let m = DirectFold::fit(&xs, 24, DfConfig::default());
        let k = m.codebook().len();
        let mut col = vec![0u64; k];
        for (j, &c) in m.code_ledger(3).iter().enumerate() {
            col[j % k] += u64::from(c);
        }
        assert_eq!(col, m.prior_ledger());
        assert_eq!(col.iter().sum::<u64>(), m.n_train_obs());
    }

    #[test]
    #[should_panic(expected = "exceeds max_horizon")]
    fn horizon_beyond_the_table_is_refused_not_extrapolated() {
        let xs: Vec<f64> = (0..200).map(|i| (i as f64 * 0.3).sin()).collect();
        let m = DirectFold::fit(
            &xs,
            24,
            DfConfig {
                max_horizon: 8,
                ..DfConfig::default()
            },
        );
        let _ = m.forecast(&xs, 9);
    }
}
