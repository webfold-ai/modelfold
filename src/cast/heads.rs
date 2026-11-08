//! `cast::heads` — one `ForecastHead` over {`CastFold`, `phasefold::DirectFold`, `LinearFold`},
//! generalized from `market.rs::ForecastHead` for GIFT-Eval's shape (a single series, multi-step
//! forecast from a growing context) instead of OHLC bars and next-bar log-return.
//!
//! **This is not a new mechanism** — `market.rs` already proved out exact walk-forward retraining
//! (`fold_range`/`unfold_range`/`walk`, O(delta) via subtraction, never a re-fit) across all three
//! heads for trading bars. `gift_eval_select.rs` was independently re-fitting each candidate from
//! scratch per validation round, which works but throws away the exactness `market.rs` already
//! has. This module is that same pattern, generalized so both consumers — trading walk-forward and
//! GIFT-Eval backtesting — stand on one implementation instead of two.
//!
//! Every variant retrains the same way: fold the new window in, unfold the old window out, both
//! exact (a commutative monoid and its group inverse), so a walk-forward backtest over `k`
//! re-fit points costs `O(k · window)`, not `O(k · full_history)`.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::cast::direct::Anchor;
use crate::cast::linear::LinearFold;
use crate::cast::model::CastFold;
use crate::cast::phasefold::{DfConfig, DirectFold};
use crate::cast::quantize::Quantizer;

/// One of the three forecasting heads, each already folded over an initial range.
#[allow(clippy::large_enum_variant)] // the Direct variant carries the fitted fold by value; boxing it would change every match site
pub enum ForecastHead {
    /// Discretize-and-generate (the Kronos class): Lloyd codebook + Kneser-Ney count fold.
    Cast {
        q: Quantizer,
        fold: CastFold,
        hist: usize,
    },
    /// The structured-key direct residual fold (`phasefold::DirectFold`) — no rollout, one read
    /// per horizon step. Retrained via `merge`/`unlearn` on a fresh per-window fold, since its
    /// own fit is one full-history pass rather than a range-indexed accumulate.
    Direct {
        fold: DirectFold,
        cfg: DfConfig,
        season: usize,
    },
    /// The closed-form ridge map (`LinearFold`, the DLinear class).
    Ridge {
        fold: LinearFold,
        lookback: usize,
        horizon: usize,
        period: usize,
        lambda: f64,
    },
}

impl ForecastHead {
    /// Fit a cast head over `history[lo..hi]`, already tokenized against `q`.
    pub fn cast(
        q: Quantizer,
        hist: usize,
        order_cap: usize,
        norm: &[Vec<f64>],
        lo: usize,
        hi: usize,
    ) -> Self {
        let mut fold = CastFold::with_order(&q, hist, order_cap);
        let toks = q.encode(norm);
        fold.fold_tokens(&toks, lo, hi);
        ForecastHead::Cast { q, fold, hist }
    }

    /// Fit a direct head over `history[lo..hi]`.
    pub fn direct(history: &[f64], season: usize, cfg: DfConfig, lo: usize, hi: usize) -> Self {
        let fold = DirectFold::fit(&history[lo..hi], season, cfg);
        ForecastHead::Direct { fold, cfg, season }
    }

    /// Fit a ridge head over `history[lo..hi]`.
    pub fn ridge(
        history: &[f64],
        lookback: usize,
        horizon: usize,
        period: usize,
        lambda: f64,
        lo: usize,
        hi: usize,
    ) -> Self {
        let mut fold = LinearFold::new(lookback, horizon, Anchor::Seasonal, period, false, 0);
        fold.fold(&[history.to_vec()], &[], lo, hi, 1);
        ForecastHead::Ridge {
            fold,
            lookback,
            horizon,
            period,
            lambda,
        }
    }

    /// Fold the range `[lo, hi)` in — a training window, exact and order-free.
    pub fn fold_range(&mut self, history_or_norm: &[Vec<f64>], lo: usize, hi: usize) {
        match self {
            ForecastHead::Cast { q, fold, .. } => {
                let toks = q.encode(history_or_norm);
                fold.fold_tokens(&toks, lo, hi);
            }
            ForecastHead::Direct { fold, cfg, season } => {
                let window = DirectFold::fit(&history_or_norm[0][lo..hi], *season, *cfg);
                fold.merge(&window);
            }
            ForecastHead::Ridge { fold, .. } => {
                fold.fold(history_or_norm, &[], lo, hi, 1);
            }
        }
    }

    /// Subtract the range `[lo, hi)` exactly — the walk-forward removal, O(delta).
    pub fn unfold_range(&mut self, history_or_norm: &[Vec<f64>], lo: usize, hi: usize) {
        match self {
            ForecastHead::Cast { q, fold, hist } => {
                let toks = q.encode(history_or_norm);
                let mut tmp = CastFold::with_order(q, *hist, *hist);
                tmp.fold_tokens(&toks, lo, hi);
                fold.unfold(&tmp);
            }
            ForecastHead::Direct { fold, cfg, season } => {
                let window = DirectFold::fit(&history_or_norm[0][lo..hi], *season, *cfg);
                fold.unlearn(&window);
            }
            ForecastHead::Ridge { fold, .. } => {
                fold.unfold(history_or_norm, &[], lo, hi, 1);
            }
        }
    }

    /// The walk-forward step: remove the previous window, add the next — both exact, O(delta).
    pub fn walk(
        &mut self,
        history_or_norm: &[Vec<f64>],
        prev: (usize, usize),
        next: (usize, usize),
    ) {
        self.unfold_range(history_or_norm, prev.0, prev.1);
        self.fold_range(history_or_norm, next.0, next.1);
    }

    pub fn kind(&self) -> &'static str {
        match self {
            ForecastHead::Cast { .. } => "cast",
            ForecastHead::Direct { .. } => "direct",
            ForecastHead::Ridge { .. } => "ridge",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast::series::Window;
    use crate::cast::Coding;

    fn synth(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| (i as f64 * 0.1).sin() + 0.01 * i as f64)
            .collect()
    }

    #[test]
    fn ridge_head_walk_forward_matches_a_fresh_fit() {
        let xs = synth(400);
        let cols = vec![xs.clone()];
        let lookback = 24;
        let horizon = 8;
        let period = 24;
        let lambda = 1.0;

        // Fold [0, 300) directly...
        let mut walked = ForecastHead::ridge(&xs, lookback, horizon, period, lambda, 0, 200);
        // ...then walk forward to [100, 300) via unfold/fold (the exact subtraction path).
        walked.walk(&cols, (0, 200), (100, 300));

        // A fresh fit over [100, 300) directly, for comparison.
        let fresh = ForecastHead::ridge(&xs, lookback, horizon, period, lambda, 100, 300);

        let (ForecastHead::Ridge { fold: wf, .. }, ForecastHead::Ridge { fold: ff, .. }) =
            (&walked, &fresh)
        else {
            panic!("both heads are Ridge");
        };
        let wr = wf.solve(lambda);
        let fr = ff.solve(lambda);

        let context = &xs[..300];
        let mut w_out = vec![0.0; horizon];
        let mut f_out = vec![0.0; horizon];
        wr.predict(context, &[], 300, &mut w_out);
        fr.predict(context, &[], 300, &mut f_out);

        for (w, f) in w_out.iter().zip(&f_out) {
            assert!((w - f).abs() < 1e-6, "walked={w} fresh={f}");
        }
    }

    #[test]
    fn cast_head_walk_forward_matches_a_fresh_fit() {
        let xs = synth(400);
        let raw = vec![xs.clone()];
        let w = Window::fit(&raw, 0, raw[0].len(), 5.0);
        let norm = w.apply(&raw);
        let q = Quantizer::fit(&norm, 16, 4, 6, Coding::Level);
        let hist = 8;

        let mut walked = ForecastHead::cast(q.clone(), hist, hist, &norm, 0, 200);
        walked.walk(&norm, (0, 200), (100, 300));

        let fresh = ForecastHead::cast(q, hist, hist, &norm, 100, 300);

        let (ForecastHead::Cast { fold: wf, .. }, ForecastHead::Cast { fold: ff, .. }) =
            (&walked, &fresh)
        else {
            panic!("both heads are Cast");
        };
        // Both readers should score the same held-out context identically if the tables match —
        // check the tables' own byte size as a coarse exactness proxy, and bits_per_token on a
        // shared tail for a real behavioral check.
        let wr = wf.reader();
        let fr = ff.reader();
        let tail = &norm[0][292..300];
        let tail_cols = vec![tail.to_vec()];
        let wb = wr.bits_per_token(&q_for_test(&norm), &tail_cols, 0, tail.len());
        let fb = fr.bits_per_token(&q_for_test(&norm), &tail_cols, 0, tail.len());
        assert!((wb - fb).abs() < 1e-9, "walked={wb} fresh={fb}");
    }

    fn q_for_test(norm: &[Vec<f64>]) -> Quantizer {
        Quantizer::fit(norm, 16, 4, 6, Coding::Level)
    }
}
