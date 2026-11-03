//! Shared lag-feature design for the standalone tabular GIFT-Eval forecasters
//! (`bin/gift_eval_tabular.rs`, `bin/gift_eval_pooled.rs`).
//!
//! **Per-window instance normalisation.** Every feature row is expressed relative to the context
//! window it was cut from: lags are `(x - level) / scale` where `level` is the mean of the last
//! season and `scale` the standard deviation of the last few seasons. The target is the residual to
//! the seasonal-naive value in the same units. A first version normalised with whole-training-period
//! statistics instead; on non-stationary series the test windows then fall outside the range the
//! trees were fit on, a tree cannot extrapolate, and it lands on an extreme leaf (measured on
//! `hospital/M/short`: mean GBM prediction −0.46 on test against a true mean residual of −0.05, while
//! the hold-out looked fine). Per-window normalisation is what TimesFM's instance norm and
//! `cast::model`'s per-window z-score do for the same reason.
//!
//! Everything here is a pure function of the context handed in, so a row built at training time and
//! a row built at test time are the same computation.

// Documentation backlog: new module, kept small; public items are documented.
use crate::cast::moments::MomentAccum;

/// Number of horizon buckets used for residual quantiles.
pub const H_BUCKETS: usize = 4;
/// Residual quantile levels: 2.5%, 10%..90%, 97.5%. Index 5 is the median.
pub const RES_LEVELS: [f64; 11] = [0.025, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.975];
/// Non-lag features: horizon fraction, phase, seasonal-naive (relative), scale ratio, trend.
pub const EXTRA: usize = 5;

/// Lags used for a series of the given season.
#[must_use]
pub fn lags_for(season: usize) -> usize {
    season.clamp(16, 96)
}

/// Feature width for `lags` lags.
#[must_use]
pub fn n_features(lags: usize) -> usize {
    lags + EXTRA
}

/// Population standard deviation floored away from zero.
#[must_use]
pub fn std_floor(xs: &[f64]) -> f64 {
    MomentAccum::fold(xs).std().max(1e-9)
}

/// What a feature row was normalised by, needed to map a predicted residual back to the data scale.
#[derive(Clone, Copy, Debug)]
pub struct RowInfo {
    /// Multiply a predicted (relative) residual by this to get data units.
    pub scale: f64,
    /// Seasonal-naive value for this step, in data units.
    pub sn: f64,
}

/// Seasonal-naive value for 1-based step `h`: the last complete season tiled forward.
#[must_use]
pub fn sn_raw(x: &[f64], h: usize, season: usize) -> f64 {
    let n = x.len();
    if season > 1 && n >= season {
        x[n - season + ((h - 1) % season)]
    } else {
        x[n - 1]
    }
}

/// Append the feature row for forecast origin `x.len()` and 1-based step `h` to `out`.
///
/// `sd_g` is the series' training-period standard deviation; it only floors the window scale and
/// supplies the (bounded) scale-ratio feature, never the level.
pub fn features(
    x: &[f64],
    h: usize,
    h_max: usize,
    season: usize,
    lags: usize,
    sd_g: f64,
    out: &mut Vec<f32>,
) -> RowInfo {
    let n = x.len();
    let w = season.max(8).min(n);
    let level: f64 = x[n - w..].iter().sum::<f64>() / w as f64;
    let sc_len = (4 * season.max(8)).max(lags).min(n);
    let scale = std_floor(&x[n - sc_len..]).max(0.02 * sd_g).max(1e-9);
    for k in 0..lags {
        let idx = (n + k).saturating_sub(lags).min(n - 1);
        out.push(((x[idx] - level) / scale) as f32);
    }
    out.push(h as f32 / h_max as f32);
    let tau = n + h - 1;
    out.push((tau % season.max(1)) as f32 / season.max(1) as f32);
    let sn = sn_raw(x, h, season);
    out.push(((sn - level) / scale) as f32);
    out.push((scale / sd_g.max(1e-9)).min(20.0) as f32);
    let trend = if n >= 2 * w {
        let prev: f64 = x[n - 2 * w..n - w].iter().sum::<f64>() / w as f64;
        (level - prev) / scale
    } else {
        0.0
    };
    out.push(trend.clamp(-10.0, 10.0) as f32);
    RowInfo { scale, sn }
}

/// Linear-interpolated quantile of an ascending slice.
#[must_use]
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// Horizon bucket of 1-based step `h`.
#[must_use]
pub fn h_bucket(h: usize, h_max: usize) -> usize {
    ((h - 1) * H_BUCKETS / h_max.max(1)).min(H_BUCKETS - 1)
}

/// Rows of training data per series, adaptive to the number of series in the task.
#[must_use]
pub fn row_budget(n_series: usize) -> usize {
    (4_000_000 / n_series.max(1)).clamp(600, 12_000)
}

/// Median-centred residual quantiles `[bucket][RES_LEVELS]` from per-bucket residual lists; a bucket
/// with fewer than 4 residuals borrows the pooled residuals. Centring on the median makes the 0.5
/// quantile equal the point forecast, so the leaderboard's `MASE[0.5]` scores the point forecast.
#[must_use]
pub fn centred_quantiles(mut buckets: Vec<Vec<f64>>) -> [[f64; 11]; H_BUCKETS] {
    let pooled: Vec<f64> = buckets.iter().flatten().copied().collect();
    let mut out = [[0.0f64; 11]; H_BUCKETS];
    for b in 0..H_BUCKETS {
        let mut v = std::mem::take(&mut buckets[b]);
        if v.len() < 4 {
            v = pooled.clone();
            if v.is_empty() {
                v = vec![0.0];
            }
        }
        v.sort_by(|a, c| a.partial_cmp(c).unwrap_or(std::cmp::Ordering::Equal));
        let med = quantile_sorted(&v, 0.5);
        for (k, &q) in RES_LEVELS.iter().enumerate() {
            out[b][k] = quantile_sorted(&v, q) - med;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_are_level_invariant() {
        let a: Vec<f64> = (0..200)
            .map(|i| (i as f64 * 0.3).sin() * 5.0 + 20.0)
            .collect();
        let b: Vec<f64> = a.iter().map(|v| v + 1000.0).collect();
        let (mut fa, mut fb) = (Vec::new(), Vec::new());
        let ia = features(&a, 3, 24, 12, 16, 3.0, &mut fa);
        let ib = features(&b, 3, 24, 12, 16, 3.0, &mut fb);
        // every relative feature is unchanged by a pure level shift
        for (u, v) in fa.iter().zip(&fb) {
            assert!((u - v).abs() < 1e-3, "{u} vs {v}");
        }
        assert!((ia.scale - ib.scale).abs() < 1e-9);
        assert!((ib.sn - ia.sn - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn centred_quantiles_have_zero_median() {
        let q = centred_quantiles(vec![vec![1.0, 2.0, 3.0, 4.0, 5.0]; H_BUCKETS]);
        for b in 0..H_BUCKETS {
            assert!(q[b][5].abs() < 1e-12);
        }
    }

    #[test]
    fn sn_tiles_the_last_season() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(sn_raw(&x, 1, 3), 4.0);
        assert_eq!(sn_raw(&x, 4, 3), 4.0);
        assert_eq!(sn_raw(&x, 2, 1), 6.0);
    }
}
