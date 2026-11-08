//! `cast::foundation` — the production surface: hand it a series, it routes to the right fold
//! primitive and serves forecast / uncertainty / anomaly / backtest / incremental update from one
//! handle. Nothing in here is a new model: it is the session's measured selection discipline
//! (screen candidates on a validation tail, pick by the MDL ledger `bits(M) + bits(D|M)` —
//! `crate::train::evolve::admits`'s rule) wrapped around the heads that already exist:
//!
//! * [`DirectFold`] (`phasefold`) — structured-key direct read, native distributions.
//! * [`LinearFold`] — DLinear's class solved as ridge; O(1) incremental update, exact unfold.
//! * [`CastFold`] — discretize-and-generate; NLL anomaly scores.
//!
//! Selection is by the ledger, not raw validation MAE — the measured reason (`gift_eval_select`,
//! 2026-08-05): a many-knob head can win a small validation sample by memorizing it; charging
//! `bits(M)` at `crate::train::evolve::ModelCost::PerEntry` pricing is the fold's own Occam gate against that.
//! Anomaly detection is residual-based via [`RegimeGate`] (median/MAD, per-run calibrated), so it
//! works identically under every champion. Backtest is strided walk-forward with the naive
//! baseline beside every number — the standing rule ("no number leaves without a naive baseline").

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::cast::direct::Anchor;
use crate::cast::linear::{LinearFold, LinearRead};
use crate::cast::model::{CastFold, Sampling};
use crate::cast::moments::MomentAccum;
use crate::cast::phasefold::{DfConfig, DirectFold};
use crate::cast::quantize::Quantizer;
use crate::cast::regime::RegimeGate;
use crate::cast::series::Window;
use crate::cast::Coding;

/// Flat wire cost per non-zero model entry, in bits — `crate::train::evolve::ModelCost::PerEntry`'s pricing.
const PER_ENTRY_BITS: f64 = 120.0;
/// Shared clip for the cast head's window normalization.
const CLIP: f64 = 5.0;

/// Which fold primitive the ledger picked for this series.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    /// `phasefold::DirectFold` at its shipped default config.
    Direct,
    /// `LinearFold` ridge at the λ the validation solve-sweep picked.
    Ridge,
    /// `CastFold` at the seed genome.
    Cast,
}

impl std::fmt::Display for Head {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Head::Direct => write!(f, "direct"),
            Head::Ridge => write!(f, "ridge"),
            Head::Cast => write!(f, "cast"),
        }
    }
}

/// One candidate's screening evidence — the MDL ledger and its parts, kept for the report.
#[derive(Clone, Copy, Debug)]
pub struct HeadEvidence {
    pub head: Head,
    /// Validation MAE on the held-out tail (informational; selection is by `bits`).
    pub mae: f64,
    /// `bits(M) + bits(D|M)` — the selection criterion.
    pub bits: f64,
}

/// The routing/serving handle. One per series.
pub struct Foundation {
    head: Head,
    evidence: Vec<HeadEvidence>,
    horizon: usize,
    season: usize,
    mu: f64,
    sd: f64,
    /// z-scored full history the champion was fit on (kept for refit-on-update and anomaly).
    z: Vec<f64>,
    direct: Option<DirectFold>,
    ridge: Option<(LinearFold, LinearRead, usize, f64)>, // (fold, solved, lookback, lambda)
    cast: Option<(Quantizer, CastFold, Window, usize)>,  // (tokenizer, fold, window, hist)
}

/// Gaussian code length of residuals: `n/2 · log₂(2πe·σ²)`, σ² clamped.
fn residual_bits(sse: f64, n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let var = (sse / n as f64).max(1e-12);
    0.5 * n as f64 * (2.0 * std::f64::consts::PI * std::f64::consts::E * var).log2()
}

fn mae_sse(pred: &[f64], truth: &[f64]) -> (f64, f64, usize) {
    let mut mae = 0.0;
    let mut sse = 0.0;
    let mut n = 0usize;
    for (&p, &t) in pred.iter().zip(truth) {
        if !t.is_finite() {
            continue;
        }
        let e = p - t;
        mae += e.abs();
        sse += e * e;
        n += 1;
    }
    if n == 0 {
        (f64::MAX, 0.0, 0)
    } else {
        (mae / n as f64, sse, n)
    }
}

impl Foundation {
    /// Fit on `history`, routing among the three heads by the ledger. `season` is the dominant
    /// cycle in samples (`gluonts::season_for_freq` of the series' frequency); `horizon` the
    /// longest forecast this handle must serve.
    ///
    /// The screen: the last `horizon` points are held out as validation; every candidate fits on
    /// the prefix, forecasts the tail, and is charged `bits(M) + bits(D|M)`. The champion refits
    /// on the FULL history. Series shorter than `2·horizon + season` skip the screen and take
    /// [`Head::Direct`] at default — the fail-safe head (its empty-ladder emission is the anchor).
    #[must_use]
    pub fn fit(history: &[f64], season: usize, horizon: usize) -> Foundation {
        let season = season.max(1);
        let horizon = horizon.max(1);
        let m = MomentAccum::fold(history);
        let (mu, sd) = (m.mean(), m.std().max(1e-9));
        let z: Vec<f64> = history
            .iter()
            .map(|x| if x.is_finite() { (x - mu) / sd } else { 0.0 })
            .collect();
        let n = z.len();

        let mut evidence = Vec::new();
        let mut head = Head::Direct;
        let mut ridge_lambda = 1.0;
        let lookback = season
            .clamp(8, 512)
            .min(n.saturating_sub(horizon + 2).max(8));

        if n >= 2 * horizon + season {
            let split = n - horizon;
            let (train, tail) = (&z[..split], &z[split..]);

            // Direct at default.
            let cfg = DfConfig {
                max_horizon: horizon,
                ..DfConfig::default()
            };
            let d = DirectFold::fit(train, season, cfg);
            let d_pred = d.forecast(train, horizon);
            let (d_mae, d_sse, d_n) = mae_sse(&d_pred, tail);
            let d_bits = d.occupancy().occupied.iter().sum::<usize>() as f64 * PER_ENTRY_BITS
                + residual_bits(d_sse, d_n);
            evidence.push(HeadEvidence {
                head: Head::Direct,
                mae: d_mae,
                bits: d_bits,
            });

            // Ridge: fold once, solve at every λ (the O(1)-per-λ path).
            if split > lookback + season {
                let mut lf = LinearFold::new(lookback, horizon, Anchor::Seasonal, season, false, 0);
                lf.fold(&[train.to_vec()], &[], 0, split, 1);
                let mut best = (f64::MAX, 1.0, f64::MAX);
                for &lambda in &[0.1, 1.0, 10.0, 100.0, 1000.0] {
                    let read = lf.solve(lambda);
                    let mut out = vec![0.0f64; horizon];
                    read.predict(train, &[], split, &mut out);
                    let (mae, sse, nn) = mae_sse(&out, tail);
                    let bits = read.params() as f64 * PER_ENTRY_BITS + residual_bits(sse, nn);
                    if bits < best.2 {
                        best = (mae, lambda, bits);
                    }
                }
                evidence.push(HeadEvidence {
                    head: Head::Ridge,
                    mae: best.0,
                    bits: best.2,
                });
                ridge_lambda = best.1;
            }

            // Cast at the seed genome (hist clamped to the series).
            let hist = 168usize.clamp(1, split.saturating_sub(2).max(1));
            if split > hist + 1 {
                let w = Window::fit(&[train.to_vec()], 0, split, CLIP);
                let norm = w.apply(&[train.to_vec()]);
                let q = Quantizer::fit(&norm, 32, 8, 8, Coding::Level);
                let mut cf = CastFold::with_order(&q, hist, 8);
                cf.fold(&q, &norm);
                let reader = cf.reader();
                let opt = Sampling {
                    temperature: 1.0,
                    top_k: 1,
                    count: 1,
                    seed: 7,
                    mean: true,
                };
                let tail_ctx: Vec<f64> = norm[0][split - (hist + 1).min(split)..].to_vec();
                let f = reader.forecast(
                    &q,
                    std::slice::from_ref(&tail_ctx),
                    tail_ctx.len(),
                    horizon,
                    &opt,
                );
                let pred: Vec<f64> = (0..horizon).map(|h| w.denorm(0, f.steps[h][0])).collect();
                let (mae, sse, nn) = mae_sse(&pred, tail);
                let bits =
                    (reader.size_bytes() / 8) as f64 * PER_ENTRY_BITS + residual_bits(sse, nn);
                evidence.push(HeadEvidence {
                    head: Head::Cast,
                    mae,
                    bits,
                });
            }

            head = evidence
                .iter()
                .min_by(|a, b| {
                    a.bits
                        .partial_cmp(&b.bits)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map_or(Head::Direct, |e| e.head);
        }

        // Refit the champion on the FULL history.
        let mut out = Foundation {
            head,
            evidence,
            horizon,
            season,
            mu,
            sd,
            z,
            direct: None,
            ridge: None,
            cast: None,
        };
        out.refit(ridge_lambda, lookback);
        out
    }

    fn refit(&mut self, ridge_lambda: f64, lookback: usize) {
        let n = self.z.len();
        match self.head {
            Head::Direct => {
                let cfg = DfConfig {
                    max_horizon: self.horizon,
                    ..DfConfig::default()
                };
                self.direct = Some(DirectFold::fit(&self.z, self.season, cfg));
            }
            Head::Ridge => {
                let mut lf = LinearFold::new(
                    lookback,
                    self.horizon,
                    Anchor::Seasonal,
                    self.season,
                    false,
                    0,
                );
                lf.fold(std::slice::from_ref(&self.z), &[], 0, n, 1);
                let read = lf.solve(ridge_lambda);
                self.ridge = Some((lf, read, lookback, ridge_lambda));
            }
            Head::Cast => {
                let hist = 168usize.clamp(1, n.saturating_sub(2).max(1));
                let w = Window::fit(std::slice::from_ref(&self.z), 0, n, CLIP);
                let norm = w.apply(std::slice::from_ref(&self.z));
                let q = Quantizer::fit(&norm, 32, 8, 8, Coding::Level);
                let mut cf = CastFold::with_order(&q, hist, 8);
                cf.fold(&q, &norm);
                self.cast = Some((q, cf, w, hist));
            }
        }
    }

    /// The champion the ledger picked.
    #[must_use]
    pub fn head(&self) -> Head {
        self.head
    }

    /// Every candidate's screening evidence — the audit trail for the routing decision.
    #[must_use]
    pub fn evidence(&self) -> &[HeadEvidence] {
        &self.evidence
    }

    /// Point forecast, `horizon` steps from the end of the fitted history, in the caller's units.
    ///
    /// # Panics
    /// Panics if `horizon` exceeds the horizon this handle was fit for.
    #[must_use]
    pub fn forecast(&self, horizon: usize) -> Vec<f64> {
        assert!(
            horizon <= self.horizon,
            "fit for horizon {}, asked {horizon}",
            self.horizon
        );
        let z_pred: Vec<f64> = match self.head {
            Head::Direct => self
                .direct
                .as_ref()
                .expect("fitted")
                .forecast(&self.z, horizon),
            Head::Ridge => {
                let (_, read, _, _) = self.ridge.as_ref().expect("fitted");
                let mut out = vec![0.0f64; horizon];
                read.predict(&self.z, &[], self.z.len(), &mut out);
                out
            }
            Head::Cast => {
                let (q, cf, w, hist) = self.cast.as_ref().expect("fitted");
                let reader = cf.reader();
                let norm = w.apply(std::slice::from_ref(&self.z));
                let tail_len = (*hist + 1).min(norm[0].len());
                let tail: Vec<f64> = norm[0][norm[0].len() - tail_len..].to_vec();
                let opt = Sampling {
                    temperature: 1.0,
                    top_k: 1,
                    count: 1,
                    seed: 7,
                    mean: true,
                };
                let f = reader.forecast(q, &[tail], tail_len, horizon, &opt);
                (0..horizon).map(|h| w.denorm(0, f.steps[h][0])).collect()
            }
        };
        z_pred.iter().map(|zp| self.mu + self.sd * zp).collect()
    }

    /// Forecast quantiles at the requested levels, in the caller's units. Native under
    /// [`Head::Direct`] (the cell histogram); under the point heads the interval is Gaussian from
    /// the screening residual σ — an honest approximation, labeled by the head in the report, not
    /// a fabricated ensemble.
    #[must_use]
    pub fn forecast_quantiles(&self, horizon: usize, qs: &[f64]) -> Vec<Vec<f64>> {
        assert!(
            horizon <= self.horizon,
            "fit for horizon {}, asked {horizon}",
            self.horizon
        );
        if self.head == Head::Direct {
            let d = self.direct.as_ref().expect("fitted");
            return d
                .forecast_quantiles(&self.z, horizon, qs)
                .into_iter()
                .map(|row| row.into_iter().map(|zq| self.mu + self.sd * zq).collect())
                .collect();
        }
        // Point heads: Gaussian band around the point forecast at the screen's residual scale.
        let point = self.forecast(horizon);
        let sigma = self
            .evidence
            .iter()
            .find(|e| e.head == self.head)
            .map_or(self.sd * 0.5, |e| e.mae * 1.2533); // σ ≈ MAE·√(π/2) under Gaussian residuals
        point
            .iter()
            .map(|&p| qs.iter().map(|&q| p + sigma * probit(q)).collect())
            .collect()
    }

    /// Residual-based anomaly detection over the fitted history: one-step-ahead walk-forward
    /// residual magnitudes, gated by [`RegimeGate`] (median/MAD, per-run calibrated). Returns the
    /// sustained-break onset indices (indexes into the history) and the fitted gate for live
    /// per-step confidence. Head-agnostic by construction — every champion produces residuals.
    #[must_use]
    pub fn detect_breaks(&self, run_length: usize) -> (Vec<usize>, RegimeGate) {
        let n = self.z.len();
        let start = (self.season * 2).min(n.saturating_sub(8)).max(1);
        let mut scores = Vec::with_capacity(n - start);
        for t in start..n {
            let pred = match self.head {
                Head::Direct => self
                    .direct
                    .as_ref()
                    .expect("fitted")
                    .forecast(&self.z[..t], 1)[0],
                Head::Ridge => {
                    let (_, read, lookback, _) = self.ridge.as_ref().expect("fitted");
                    if t < *lookback {
                        self.z[t - 1]
                    } else {
                        let mut out = vec![0.0f64; 1];
                        read.predict(&self.z, &[], t, &mut out);
                        out[0]
                    }
                }
                // Cast's one-step rollout per origin is O(hist) each; persistence residual is the
                // stand-in so break detection stays O(n) under this head too.
                Head::Cast => self.z[t - 1],
            };
            scores.push((self.z[t] - pred).abs());
        }
        let (breaks, gate) = crate::cast::regime::detect_anomalies(&scores, None, run_length);
        (breaks.into_iter().map(|b| b + start).collect(), gate)
    }

    /// Strided walk-forward backtest over the fitted history: MAE of the champion vs the
    /// seasonal-naive baseline on the same origins — no number without its naive control.
    #[must_use]
    pub fn backtest(&self, stride: usize) -> Backtest {
        let n = self.z.len();
        let h = self.horizon;
        let start = (self.season * 2).max(8).min(n.saturating_sub(h + 1));
        let mut mae = 0.0;
        let mut naive = 0.0;
        let mut wins = 0u32;
        let mut count = 0u32;
        let mut o = start;
        while o + h <= n {
            let pred = match self.head {
                Head::Direct => self
                    .direct
                    .as_ref()
                    .expect("fitted")
                    .forecast(&self.z[..o], h),
                Head::Ridge => {
                    let (_, read, _, _) = self.ridge.as_ref().expect("fitted");
                    let mut out = vec![0.0f64; h];
                    read.predict(&self.z, &[], o, &mut out);
                    out
                }
                Head::Cast => {
                    let (q, cf, w, hist) = self.cast.as_ref().expect("fitted");
                    let reader = cf.reader();
                    let norm = w.apply(std::slice::from_ref(&self.z));
                    let tail_len = (*hist + 1).min(o);
                    let tail: Vec<f64> = norm[0][o - tail_len..o].to_vec();
                    let opt = Sampling {
                        temperature: 1.0,
                        top_k: 1,
                        count: 1,
                        seed: 7,
                        mean: true,
                    };
                    let f = reader.forecast(q, &[tail], tail_len, h, &opt);
                    (0..h).map(|hh| w.denorm(0, f.steps[hh][0])).collect()
                }
            };
            let (m, _, _) = mae_sse(&pred, &self.z[o..o + h]);
            let naive_pred: Vec<f64> = (0..h)
                .map(|hh| {
                    let back = self.season * ((hh / self.season) + 1);
                    (o + hh)
                        .checked_sub(back)
                        .map_or(self.z[o - 1], |i| self.z[i])
                })
                .collect();
            let (nm, _, _) = mae_sse(&naive_pred, &self.z[o..o + h]);
            if m.is_finite() && nm.is_finite() {
                mae += m;
                naive += nm;
                wins += u32::from(m < nm);
                count += 1;
            }
            o += stride.max(1);
        }
        Backtest {
            head: self.head,
            windows: count,
            mae: if count == 0 {
                f64::NAN
            } else {
                self.sd * mae / f64::from(count)
            },
            naive_mae: if count == 0 {
                f64::NAN
            } else {
                self.sd * naive / f64::from(count)
            },
            win_rate: if count == 0 {
                f64::NAN
            } else {
                f64::from(wins) / f64::from(count)
            },
        }
    }

    /// Append new observations and refit the champion on the grown history. The routing decision
    /// is kept (re-screening is the caller's choice via a fresh [`Foundation::fit`]); the refit
    /// itself is one fold pass — no gradient step anywhere.
    pub fn update(&mut self, new_points: &[f64]) {
        let (lambda, lookback) = self
            .ridge
            .as_ref()
            .map_or((1.0, self.season.clamp(8, 512)), |(_, _, lb, la)| {
                (*la, *lb)
            });
        for &x in new_points {
            self.z.push(if x.is_finite() {
                (x - self.mu) / self.sd
            } else {
                0.0
            });
        }
        self.refit(lambda, lookback);
    }
}

/// Walk-forward backtest summary — the champion's MAE with the seasonal-naive control beside it.
#[derive(Clone, Copy, Debug)]
pub struct Backtest {
    pub head: Head,
    pub windows: u32,
    pub mae: f64,
    pub naive_mae: f64,
    /// Fraction of windows where the champion beat seasonal-naive.
    pub win_rate: f64,
}

/// Acklam's rational approximation to the standard normal quantile — good to ~1e-9, plenty for a
/// forecast band. Pure arithmetic, no tables.
fn probit(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    const A: [f64; 6] = [
        -39.696830,
        220.946098,
        -275.928510,
        138.357751,
        -30.664798,
        2.506628,
    ];
    const B: [f64; 5] = [-54.476098, 161.585836, -155.698979, 66.801311, -13.280681];
    const C: [f64; 6] = [
        -0.007784894002,
        -0.32239645,
        -2.400758,
        -2.549732,
        4.374664,
        2.938163,
    ];
    const D: [f64; 4] = [0.007784695709, 0.32246712, 2.445134, 3.754408];
    let (pl, ph) = (0.02425, 1.0 - 0.02425);
    if p < pl {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= ph {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seasonal_series(n: usize, season: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let phase = (i % season) as f64 / season as f64;
                10.0 + 5.0 * (phase * std::f64::consts::TAU).sin() + 0.01 * i as f64
            })
            .collect()
    }

    #[test]
    fn fit_routes_and_forecasts_finite_values() {
        let xs = seasonal_series(600, 24);
        let f = Foundation::fit(&xs, 24, 24);
        assert!(!f.evidence().is_empty(), "screen ran");
        let pred = f.forecast(24);
        assert_eq!(pred.len(), 24);
        assert!(pred.iter().all(|p| p.is_finite()));
        // A clean seasonal series must forecast near the seasonal continuation, far from zero.
        assert!(pred.iter().all(|&p| p > 0.0 && p < 40.0), "{pred:?}");
    }

    #[test]
    fn quantiles_bracket_the_point_forecast() {
        let xs = seasonal_series(600, 24);
        let f = Foundation::fit(&xs, 24, 12);
        let point = f.forecast(12);
        let qs = f.forecast_quantiles(12, &[0.1, 0.5, 0.9]);
        for (h, row) in qs.iter().enumerate() {
            assert!(
                row[0] <= row[1] && row[1] <= row[2],
                "quantiles ordered at h={h}"
            );
            assert!(
                (row[1] - point[h]).abs() < 1.0,
                "median near point at h={h}"
            );
        }
    }

    #[test]
    fn detect_breaks_flags_an_injected_level_shift() {
        let mut xs = seasonal_series(600, 24);
        for x in xs.iter_mut().skip(400) {
            *x += 25.0; // a hard regime break at t=400
        }
        let f = Foundation::fit(&xs, 24, 12);
        let (breaks, _gate) = f.detect_breaks(3);
        assert!(
            breaks.iter().any(|&b| (390..=420).contains(&b)),
            "level shift at 400 must be flagged, got {breaks:?}"
        );
    }

    #[test]
    fn backtest_reports_the_naive_control_beside_the_champion() {
        let xs = seasonal_series(800, 24);
        let f = Foundation::fit(&xs, 24, 24);
        let bt = f.backtest(24);
        assert!(bt.windows > 5);
        assert!(bt.mae.is_finite() && bt.naive_mae.is_finite());
    }

    #[test]
    fn update_folds_new_points_and_still_forecasts() {
        let xs = seasonal_series(500, 24);
        let mut f = Foundation::fit(&xs[..400], 24, 12);
        f.update(&xs[400..]);
        let pred = f.forecast(12);
        assert!(pred.iter().all(|p| p.is_finite()));
    }
}
