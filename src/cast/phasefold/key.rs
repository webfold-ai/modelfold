//! The key's two derived axes and the coded target the cells accumulate: phase, the
//! seasonal-naive index, and the strided sample the alphabet is fit from. Cut verbatim
//! from the pre-split `phasefold` monolith (`be30a64`).

use super::*;

/// Phase of target index `tau`: `tau mod season`, folded down to `n_phase` buckets.
///
/// With `n_phase == season` (the default) this is the identity `tau mod season` — hour-of-day for
/// hourly data. Coarsening is a contiguous fold, so adjacent phases stay adjacent.
#[inline]
pub(crate) fn phase_of(tau: usize, season: usize, n_phase: usize) -> usize {
    let s = season.max(1);
    let r = tau % s;
    if n_phase >= s {
        r
    } else {
        (r * n_phase / s).min(n_phase - 1)
    }
}

/// Index of the seasonal-naive anchor for horizon `h ≥ 1` from last observed index `l`.
///
/// The last complete season of `context = series[..=l]` tiled forward:
/// `T − m + (h − 1) mod m` with `T = l + 1`, which is exactly
/// [`crate::cast::gluonts::seasonal_naive`]'s `history[start + k % m]`. gluonts' fallback
/// (`ts_stats.py`: `if seasonality > time_length: seasonality = 1`) is reproduced, so a context   CITATION-EXEMPT: the gluonts Python package, a tree outside `fold`
/// shorter than one season anchors on persistence rather than reading off the front of the array.
///
/// The result is always in `0..=l` — **strictly before the target `l + h`** — which is why this is
/// usable inside the fold as well as at forecast time.
#[inline]
pub(crate) fn snaive_index(l: usize, h: usize, season: usize) -> usize {
    debug_assert!(h >= 1, "snaive_index: horizon is 1-based");
    let t = l + 1;
    let m = if season == 0 || season > t { 1 } else { season };
    t - m + (h - 1) % m
}

/// The coded target of row `(l, h)`: what the cell at that key accumulates.
///
/// One definition, read by both the fold and the codebook sample, so the alphabet cannot drift from
/// the values it is meant to code. Every quantity is at an index `<= l` except the target itself at
/// `τ = l + h > l`, so this is causal at `l`.
#[inline]
pub(crate) fn coded_target(
    history: &[f64],
    anchor: &[f64],
    coding: TargetCoding,
    season: usize,
    l: usize,
    h: usize,
) -> f64 {
    let tau = l + h;
    match coding {
        TargetCoding::Level => history[tau],
        TargetCoding::AnchorResidual => history[tau] - anchor[l],
        // `snaive_index(l, h, ..) <= l < tau`: the anchor is read from the same context a forecast
        // at origin `l` would have, never from the target.
        TargetCoding::SeasonalResidual => history[tau] - history[snaive_index(l, h, season)],
        TargetCoding::Conditional => {
            unreachable!("Conditional is resolved to a fixed coding before the fold")
        }
    }
}

/// The coded targets of a **strided sample of origins** — every `stride`-th `l`, all of its
/// horizons — capped at [`CODE_SAMPLE_MAX`] rows.
///
/// Why a sample: fitting the code alphabet needs the coded values before the fold can assign them,
/// and materialising all `O(n · H)` of them is 40 MB and a sort of five million doubles on the
/// largest configs, per fitted model. Striding over origins is `O(sample)`, is deterministic (no
/// RNG, so two runs on the same bytes give the same alphabet), and covers every horizon evenly
/// because each sampled origin contributes its whole horizon fan.
///
/// `l = 0` is always sampled, so a history with any foldable row yields a non-empty sample.
pub(crate) fn coded_sample(
    history: &[f64],
    anchor: &[f64],
    coding: TargetCoding,
    season: usize,
    h_max: usize,
) -> Vec<f64> {
    let n = history.len();
    let want_origins = (CODE_SAMPLE_MAX / h_max.max(1)).max(1);
    let stride = (n / want_origins).max(1);
    let mut out = Vec::with_capacity(want_origins * h_max.min(n));
    let mut l = 0usize;
    while l < n {
        for h in 1..=h_max {
            if l + h >= n {
                break;
            }
            out.push(coded_target(history, anchor, coding, season, l, h));
        }
        l += stride;
    }
    out
}

/// Cap on the number of rows the code alphabet is fit from. `2^16` sorts in about a millisecond
/// and estimates 32 equal-mass cut points to well under the width of a code; the cap exists to
/// bound the per-model cost, not to select anything.
const CODE_SAMPLE_MAX: usize = 1 << 16;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_folds_contiguously() {
        assert_eq!(
            (0..24).map(|t| phase_of(t, 24, 24)).collect::<Vec<_>>(),
            (0..24).collect::<Vec<_>>()
        );
        assert_eq!(phase_of(25, 24, 1), 0, "collapsed axis");
        // 24 hours folded to 4 buckets: six hours each.
        let folded: Vec<usize> = (0..24).map(|t| phase_of(t, 24, 4)).collect();
        assert_eq!(
            folded,
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3]
        );
    }

    /// The anchor of [`TargetCoding::SeasonalResidual`] must be the *same* forecast the metric
    /// normalises by, not a lookalike. `metrics::seasonal_naive` is an independently written port
    /// of gluonts' tiling; this asserts index-for-index agreement over a wide grid, including the
    /// `season > context length` fallback and horizons past one season.
    #[test]
    fn the_seasonal_anchor_is_metrics_seasonal_naive() {
        let series: Vec<f64> = (0..200).map(|i| (i as f64) * 1.7 - 3.0).collect();
        for season in [1usize, 2, 7, 12, 24, 96, 500] {
            for t in [1usize, 2, 5, 11, 24, 25, 96, 200] {
                let ctx = &series[..t];
                let l = t - 1;
                let want = crate::cast::gluonts::seasonal_naive(ctx, 60, season);
                for h in 1..=60 {
                    let i = snaive_index(l, h, season);
                    assert!(
                        i <= l,
                        "season {season}, T {t}, h {h}: anchor index {i} is not causal"
                    );
                    assert_eq!(
                        ctx[i], want[h - 1],
                        "season {season}, T {t}, h {h}: anchor disagrees with metrics::seasonal_naive"
                    );
                }
            }
        }
    }
}
