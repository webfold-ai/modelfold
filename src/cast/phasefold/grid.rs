//! Binning: the cut points of an axis, the universal standard-normal grid behind
//! `CASTFOLD_UNIVERSAL`, and the bit-exact schema comparison. Cut verbatim from
//! the pre-split `phasefold` monolith (`be30a64`).

use super::*;

// ---------------------------------------------------------------------------------------------
// Binning
// ---------------------------------------------------------------------------------------------

/// Bit-for-bit equality of two float slices — used for schema checks, where "equal enough" is not
/// a safe answer: two tables addressed by even slightly different cuts are not summable.
pub(crate) fn bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The `k − 1` interior cut points of a `k`-bin axis over `vals`.
///
/// Returns empty for `k <= 1` (one bin, no cuts) or an empty input. Quantile cuts are order
/// statistics of the training values; uniform cuts are equal-width over `[min, max]`. Both are
/// computed from the training history alone, so both are causal.
/// Whether the schema is the **universal grid** rather than this series' own empirical quantiles.
///
/// `CASTFOLD_UNIVERSAL=1`, default off. See `modelfold/UNIVERSAL.md` for the pre-registration. The
/// point is not accuracy: it is that two models fitted on *different series* share a schema, which
/// is the precondition for a corpus prior being expressible as a `+` at all.
pub(crate) fn universal_grid() -> bool {
    std::env::var("CASTFOLD_UNIVERSAL")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// The standard normal density `φ`.
#[inline]
fn norm_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// `Φ⁻¹`, the standard normal quantile — Acklam's rational approximation, `|ε| < 1.15e-9`.
///
/// That is four orders of magnitude below the width of any bin this grid produces at the
/// alphabet sizes in force, so the approximation is not a modelling choice.
fn norm_ppf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.024_25;
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        return (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    }
    if p > 1.0 - P_LOW {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        return -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    }
    let q = p - 0.5;
    let r = q * q;
    (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
        / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
}

/// The `k − 1` interior cuts of the standard normal's equiprobable `k`-bin grid.
pub(crate) fn univ_edges(k: usize) -> Vec<f64> {
    (1..k).map(|i| norm_ppf(i as f64 / k as f64)).collect()
}

/// `E[Z | Z ∈ bin i]` on that same grid, in closed form: `k · (φ(z_i) − φ(z_{i+1}))`, with
/// `z_0 = −∞` and `z_k = +∞` so the outer bins carry the tails exactly.
pub(crate) fn univ_levels(k: usize) -> Vec<f64> {
    let cuts = univ_edges(k);
    let kf = k as f64;
    (0..k)
        .map(|i| {
            let lo = if i == 0 { 0.0 } else { norm_pdf(cuts[i - 1]) };
            let hi = if i == k - 1 { 0.0 } else { norm_pdf(cuts[i]) };
            kf * (lo - hi)
        })
        .collect()
}

/// Mean and population standard deviation, with a positive floor on the scale.
///
/// A constant stretch of history has `σ = 0`, which would collapse every cut onto the mean and
/// make `bin` return the same code for everything. The floor keeps the grid materialisable; the
/// degenerate case is then one occupied code, which is what a constant series deserves.
pub(crate) fn mean_sd(v: &[f64]) -> (f64, f64) {
    if v.is_empty() {
        return (0.0, 1.0);
    }
    let n = v.len() as f64;
    let mu = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / n;
    (mu, var.sqrt().max(f64::MIN_POSITIVE))
}

/// The universal grid materialised through one series' own `(centre, scale)`.
///
/// Every existing call site still bins in raw units — what changes is *where the cuts come from*.
/// Under the control they are this series' order statistics and cannot coincide with another
/// series'; here they are a shared grid mapped through two local moments, so they can.
pub(crate) fn universal_axis_edges(vals: &[f64], k: usize) -> Vec<f64> {
    if k <= 1 || vals.is_empty() {
        return Vec::new();
    }
    let (mu, sd) = mean_sd(vals);
    univ_edges(k).into_iter().map(|z| mu + sd * z).collect()
}

pub(crate) fn edges(vals: &[f64], k: usize, binning: Binning) -> Vec<f64> {
    if k <= 1 || vals.is_empty() {
        return Vec::new();
    }
    match binning {
        Binning::Quantile => {
            let mut s = vals.to_vec();
            s.sort_by(f64::total_cmp);
            (1..k)
                .map(|i| {
                    let idx = (i * s.len() / k).min(s.len() - 1);
                    s[idx]
                })
                .collect()
        }
        Binning::Uniform => {
            let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (1..k)
                .map(|i| lo + (hi - lo) * (i as f64) / (k as f64))
                .collect()
        }
    }
}

/// Bin index of `x` given interior cut points: the number of cuts `<= x`, clamped into
/// `0..=edges.len()`. Ties go to the upper bin, consistently at fit and forecast time.
#[inline]
pub(crate) fn bin(x: f64, edges: &[f64]) -> usize {
    edges.partition_point(|&e| x >= e)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_are_the_count_of_cuts_at_or_below_x() {
        let e = vec![1.0, 2.0, 3.0];
        assert_eq!(bin(0.5, &e), 0);
        assert_eq!(bin(1.0, &e), 1, "ties go up");
        assert_eq!(bin(2.5, &e), 2);
        assert_eq!(bin(99.0, &e), 3, "never exceeds edges.len()");
        assert_eq!(bin(0.0, &[]), 0, "one bin, no cuts");
    }

    #[test]
    fn quantile_edges_split_the_mass_evenly() {
        let v: Vec<f64> = (0..1000).map(|i| i as f64).collect();
        let e = edges(&v, 4, Binning::Quantile);
        assert_eq!(e, vec![250.0, 500.0, 750.0]);
        let counts = v.iter().fold([0usize; 4], |mut c, &x| {
            c[bin(x, &e)] += 1;
            c
        });
        assert_eq!(counts, [250, 250, 250, 250]);
    }

    #[test]
    fn uniform_edges_split_the_range_evenly() {
        let v = vec![0.0, 10.0];
        assert_eq!(edges(&v, 5, Binning::Uniform), vec![2.0, 4.0, 6.0, 8.0]);
    }
}
