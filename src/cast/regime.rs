//! The **NB face** — the regime-break / anomaly gate on a series' per-window NLL.
//!
//! One of the three faces of the count cell (`NeuralPrimitives.model_is_three_faces`): the **NB /
//! Non-Being** face is the flaw — the structural break, the regime shift (COVID onset, a decay ramp,
//! a curtailment). The B/U forecast fold extrapolates a break because no face gates it; this module
//! turns [`crate::cast::model::CastReader::anomaly_scores`] into a per-step confidence + break flag,
//! calibrated **per run** (the BATADAL/TEP fix: a train-μ+3σ threshold does not transfer across runs
//! of the same process — `bench/prodops_te.txt`, `bench/water_batadal.txt`).
//!
//! ## Why median/MAD, not mean/std
//!
//! A break hiding in the train slice (the first COVID wave folded into "normal", a half-run of
//! curtailment) inflates the mean and — quadratically — the std, so `μ + 3σ` drifts *above* the
//! break and never fires. The median and MAD are blind to up to 50% contamination: the threshold
//! is set by the in-regime mass, not the tail. This is the per-run calibration the count cell was
//! missing; the score stream itself comes from
//! [`CastReader::anomaly_scores`](crate::cast::model::CastReader::anomaly_scores), the max-F1
//! z-sweep mirrors
//! [`PlantSurface::calibrate_threshold`](crate::plant::surface::PlantSurface::calibrate_threshold)
//! — same statistic, here on a 1-D score stream.

#![allow(missing_docs)]

/// The consistency constant that makes the MAD a consistent estimator of σ under a Gaussian
/// (Φ⁻¹(0.75) = 1.4826…). Multiply the raw MAD by this to get a σ-comparable scale.
const MAD_TO_SIGMA: f64 = 1.4826;

/// The robust regime-break gate over a per-window score stream (NLL, energy, any 1-D anomaly
/// score).
///
/// Calibrated **per run** from a slice of in-regime scores: `center` is their median, `spread`
/// their MAD scaled to σ. A score above `threshold = center + k·spread` is out of regime. The
/// `breaks` filter then demands *sustained* exceedance, killing isolated spikes that the raw
/// threshold would flag (the TEP/BATADAL 100%-FPR failure mode of a per-step threshold).
///
/// All fields are public so callers (the `plantfold` forecast gate, the anomaly reporter) can
/// inspect and serialise the calibration.
#[derive(Clone, Debug)]
pub struct RegimeGate {
    /// Robust location of the train scores — the median, blind to ≤50% contamination.
    pub center: f64,
    /// Robust scale — the MAD of the train scores scaled to σ (`MAD · 1.4826`).
    pub spread: f64,
    /// `center + k · spread` (k = 3 by default), or the max-F1 threshold if labels were given.
    pub threshold: f64,
    /// The multiplier on `spread` that produced `threshold`.
    pub k: f64,
}

impl RegimeGate {
    /// Fit the gate robustly: `center` = median of `train_scores`, `spread` = `MAD · 1.4826`,
    /// `threshold = center + 3·spread`. Median/MAD — not mean/std — so a break folded into the
    /// train slice cannot inflate the threshold past itself.
    #[must_use]
    pub fn fit(train_scores: &[f64]) -> RegimeGate {
        Self::fit_with_labels(train_scores, &[], 0.0, 0.0)
    }

    /// Fit with a max-F1 z-sweep over labels, mirroring
    /// [`PlantSurface::calibrate_threshold`](crate::plant::surface::PlantSurface::calibrate_threshold).
    ///
    /// `center`/`spread` are still the robust median/MAD of `train_scores`; the sweep only chooses
    /// `k` (and thus `threshold`) by maximising F1 of `score > center + z·spread` against `labels`
    /// (label `true` = a break/anomaly), stepping `z` through `[z_lo, z_hi]` in increments of 0.1.
    /// With no labels (`z_lo == z_hi`, e.g. the `0.0..=0.0` default `fit` passes) the sweep visits
    /// only `z = k_default = 3.0`'s band is skipped and the `k = 3` robust threshold is returned
    /// directly — `fit` is exactly this path.
    ///
    /// Returns the gate with `k` set to the best z and `threshold` to the best F1 threshold.
    #[must_use]
    pub fn fit_with_labels(
        train_scores: &[f64],
        labels: &[bool],
        z_lo: f64,
        z_hi: f64,
    ) -> RegimeGate {
        let center = median(train_scores);
        let spread = median(
            &train_scores
                .iter()
                .map(|&x| (x - center).abs())
                .collect::<Vec<_>>(),
        ) * MAD_TO_SIGMA;
        const K_DEFAULT: f64 = 3.0;

        // No label band (fit, or caller passed z_lo == z_hi with no labels) → the robust 3σ gate.
        if labels.is_empty() || z_hi <= z_lo {
            let threshold = center + K_DEFAULT * spread;
            return RegimeGate {
                center,
                spread,
                threshold,
                k: K_DEFAULT,
            };
        }

        // Max-F1 z-sweep. `center`/`spread` are fixed (robust); only z (and thus the threshold)
        // varies. We score against the label-aligned prefix; `>` keeps it consistent with the
        // reference implementation in `plant::surface`.
        let n = train_scores.len().min(labels.len());
        let scores = &train_scores[..n];
        let labs = &labels[..n];
        let mut best_thresh = center + K_DEFAULT * spread;
        let mut best_z = K_DEFAULT;
        let mut best_f1 = -1.0;
        let mut z = z_lo;
        while z <= z_hi + 1e-12 {
            let t = center + z * spread;
            let (mut tp, mut fp, mut fn_) = (0usize, 0usize, 0usize);
            for j in 0..n {
                let flagged = scores[j] > t;
                match (flagged, labs[j]) {
                    (true, true) => tp += 1,
                    (true, false) => fp += 1,
                    (false, true) => fn_ += 1,
                    (false, false) => {}
                }
            }
            let prec = tp as f64 / (tp + fp).max(1) as f64;
            let rec = tp as f64 / (tp + fn_).max(1) as f64;
            let f1 = if prec + rec > 0.0 {
                2.0 * prec * rec / (prec + rec)
            } else {
                0.0
            };
            if f1 > best_f1 {
                best_f1 = f1;
                best_z = z;
                best_thresh = t;
            }
            z += 0.1;
        }
        RegimeGate {
            center,
            spread,
            threshold: best_thresh,
            k: best_z,
        }
    }

    /// EWMA-smoothed in-regime confidence over `recent_scores`, in `[0, 1]`: `1.0` = sitting at the
    /// calibrated center, `0.0` = at or past the threshold.
    ///
    /// Smoothing uses the standard EWMA with span `len`:
    /// `α = 2 / (len + 1)` (the `pandas.ewm(span=len).mean()` convention), seeded at the first
    /// sample — so the half-life scales with the window the caller supplies rather than a fixed
    /// decay. The smoothed level is then linearly mapped:
    ///
    /// ```text
    ///   conf = clamp(1 − max(0, ewma − center) / (threshold − center), 0, 1)
    /// ```
    ///
    /// A degenerate gate (`threshold == center`, e.g. a perfectly flat train slice where MAD = 0)
    /// collapses to a step: `1.0` at/below center, `0.0` above it.
    #[must_use]
    pub fn confidence(&self, recent_scores: &[f64]) -> f64 {
        if recent_scores.is_empty() {
            return 1.0;
        }
        let alpha = 2.0 / (recent_scores.len() as f64 + 1.0);
        let mut ewma = recent_scores[0];
        for &x in &recent_scores[1..] {
            ewma = alpha * x + (1.0 - alpha) * ewma;
        }
        let denom = self.threshold - self.center;
        if denom.abs() <= 1e-12 {
            return if ewma <= self.center { 1.0 } else { 0.0 };
        }
        let excess = (ewma - self.center).max(0.0);
        (1.0 - excess / denom).clamp(0.0, 1.0)
    }

    /// Sustained-exceedance break onset indices: the **start** of every maximal run of `scores[t] >
    /// threshold` whose length is at least `run_length`. Reporting the *onset* (not every
    /// qualifying step) is what makes this a regime-break detector rather than a per-step alarm —
    /// a single isolated spike forms a run of length 1 and is filtered out, while a genuine level
    /// shift (the COVID step, the BDI crash) sustains and its first index is returned.
    ///
    /// `run_length` is taken from the caller (the plantfold gate picks it from the process's
    /// minimum-fault-duration); `run_length == 0` degenerates to flagging every exceedance.
    #[must_use]
    pub fn breaks(&self, scores: &[f64], run_length: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut run_start: Option<usize> = None;
        let flush = |start: Option<usize>, end: usize, out: &mut Vec<usize>| {
            if let Some(s) = start {
                if end - s >= run_length {
                    out.push(s);
                }
            }
        };
        for (t, &x) in scores.iter().enumerate() {
            if x > self.threshold {
                if run_start.is_none() {
                    run_start = Some(t);
                }
            } else {
                flush(run_start, t, &mut out);
                run_start = None;
            }
        }
        flush(run_start, scores.len(), &mut out);
        out
    }
}

/// One-call anomaly detection: fit the gate (optionally with labels), flag sustained breaks.
///
/// Consolidates the `fit` / `fit_with_labels` / `breaks` triplet that every anomaly example
/// (`manufacturing_bench`, `plantfold_bench`, `prodops_te`, `water_batadal`, `hdd_bench`) repeats
/// by hand — compute [`CastReader::anomaly_scores`](crate::cast::model::CastReader::anomaly_scores),
/// calibrate a [`RegimeGate`], then demand sustained exceedance.
///
/// # Parameters
/// - `scores`: the per-window NLL stream (from
///   [`CastReader::anomaly_scores`](crate::cast::model::CastReader::anomaly_scores)).
/// - `labels`: if `Some` and non-empty, calibrate the threshold via the max-F1 z-sweep
///   (`fit_with_labels(scores, labels, 0.0, 6.0)`); else use the robust median/MAD fit (`fit`).
/// - `run_length`: the sustained-exceedance count required to flag a break (filters isolated
///   spikes). `run_length == 0` is coerced to `1` — every exceedance is flagged.
///
/// # Returns
/// `(break_indices, gate)` — the onset indices of sustained breaks, and the fitted gate (so the
/// caller can query [`RegimeGate::confidence`] for per-step trust).
///
/// # Edge cases
/// - `scores.is_empty()` → `(Vec::new(), RegimeGate::fit(&[0.0]))`: a degenerate point gate
///   (`center = spread = threshold = 0`, `k = 3`) that flags nothing and never panics. The empty
///   check fires before the label branch, so `labels` is irrelevant on an empty stream.
/// - `run_length == 0` → coerced to `1` (a run of length 0 is impossible — `breaks` only opens a
///   run on an actual exceedance — so `0` and `1` are equivalent here; the coercion pins the
///   documented contract rather than relying on that internal invariant).
#[must_use]
pub fn detect_anomalies(
    scores: &[f64],
    labels: Option<&[bool]>,
    run_length: usize,
) -> (Vec<usize>, RegimeGate) {
    // Degenerate input: no stream to fit. Hand back a harmless point gate so callers can
    // dereference the gate without special-casing `None`.
    if scores.is_empty() {
        return (Vec::new(), RegimeGate::fit(&[0.0]));
    }
    // `run_length == 0` would mean "flag everything" under a loose reading; coerce to 1 so it
    // means "flag every exceedance" (the spikes-only path).
    let rl = run_length.max(1);
    let gate = match labels {
        Some(l) if !l.is_empty() => RegimeGate::fit_with_labels(scores, l, 0.0, 6.0),
        _ => RegimeGate::fit(scores),
    };
    let breaks = gate.breaks(scores, rl);
    (breaks, gate)
}

/// Median of a slice — sort a copy, take the middle (average of the two middle values for an
/// even-length slice). Empty → `0.0`. Robust to ≤50% contamination, which is the whole point: this
/// is the location estimate a mean cannot provide when the train slice itself contains a break.
fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n & 1 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) * 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLAT: f64 = 0.5;

    fn flat(n: usize) -> Vec<f64> {
        vec![FLAT; n]
    }

    /// Test 1 — a flat stream: the gate collapses to a point (MAD = 0), confidence is full and
    /// nothing breaks.
    #[test]
    fn flat_stream_is_full_confidence_no_breaks() {
        let scores = flat(200);
        let gate = RegimeGate::fit(&scores);
        assert!(
            (gate.center - FLAT).abs() < 1e-12,
            "center should be the flat level"
        );
        assert!(gate.spread.abs() < 1e-12, "MAD of a constant stream is 0");
        assert!(
            (gate.threshold - FLAT).abs() < 1e-12,
            "threshold collapses to center when spread=0"
        );

        let conf = gate.confidence(&scores[scores.len() - 20..]);
        assert!(
            conf > 0.999,
            "flat recent window ⇒ confidence ≈ 1.0, got {conf}"
        );

        assert!(
            gate.breaks(&scores, 3).is_empty(),
            "nothing exceeds the flat threshold"
        );
    }

    /// Test 2 — a step jump: confidence over the post-jump window collapses to ~0, and the
    /// sustained-exceedance onset lands on the jump index.
    #[test]
    fn step_jump_breaks_at_onset() {
        let mut scores = flat(100);
        scores.resize(200, 3.0);

        // Calibrate on the in-regime (pre-jump) slice only: median/MAD = 0.5/0 ⇒ threshold = 0.5,
        // so the jump to 3.0 is cleanly out of regime.
        let gate = RegimeGate::fit(&scores[..100]);

        let post = &scores[100..];
        let conf = gate.confidence(post);
        assert!(
            conf < 1e-6,
            "post-jump EWMA is past the threshold ⇒ confidence ≈ 0, got {conf}"
        );

        let b = gate.breaks(&scores, 3);
        assert_eq!(
            b,
            vec![100],
            "sustained run starts exactly at the jump index"
        );
    }

    /// Test 3 — a single isolated spike: not sustained, so it produces no break; confidence blips
    /// on the spike window but a later clean window recovers to ~1.0.
    #[test]
    fn isolated_spike_is_not_sustained() {
        let mut scores = flat(200);
        scores[150] = 3.0; // one isolated spike
        let gate = RegimeGate::fit(&scores[..100]);

        assert!(
            gate.breaks(&scores, 3).is_empty(),
            "a 1-step spike is shorter than run_length=3"
        );

        // Window that contains the spike ⇒ confidence drops (the EWMA catches it).
        let with_spike = &scores[145..155];
        let conf_spike = gate.confidence(with_spike);
        assert!(
            conf_spike < 0.2,
            "spike inside the window must pull confidence down, got {conf_spike}"
        );

        // A later clean window ⇒ confidence recovers to ~1.0 (EWMA forgets the spike).
        let clean = &scores[180..200];
        let conf_clean = gate.confidence(clean);
        assert!(
            conf_clean > 0.999,
            "clean window after the spike recovers, got {conf_clean}"
        );
    }

    /// Test 4 — labelled calibration recovers a threshold that separates the two regimes, with
    /// F1 ≈ 1.0.
    #[test]
    fn labelled_fit_recovers_jump_threshold() {
        let mut scores = flat(100);
        scores.resize(200, 3.0);
        let labels: Vec<bool> = (0..200).map(|i| i >= 100).collect();

        let gate = RegimeGate::fit_with_labels(&scores, &labels, 0.0, 8.0);
        assert!(
            gate.threshold > FLAT && gate.threshold < 3.0,
            "threshold must sit in the gap between the two regimes, got {}",
            gate.threshold
        );
        // Perfect separation is achievable here (gap is wide), so the sweep should find F1 = 1.0.
        // Re-derive F1 at the chosen threshold to confirm.
        let (mut tp, mut fp, mut fn_) = (0usize, 0usize, 0usize);
        for (i, &x) in scores.iter().enumerate() {
            match (x > gate.threshold, labels[i]) {
                (true, true) => tp += 1,
                (true, false) => fp += 1,
                (false, true) => fn_ += 1,
                (false, false) => {}
            }
        }
        let prec = tp as f64 / (tp + fp).max(1) as f64;
        let rec = tp as f64 / (tp + fn_).max(1) as f64;
        let f1 = if prec + rec > 0.0 {
            2.0 * prec * rec / (prec + rec)
        } else {
            0.0
        };
        assert!(
            f1 > 0.99,
            "labelled fit should achieve F1 ≈ 1.0, got {f1} at threshold {}",
            gate.threshold
        );
    }

    /// Sanity — robustness of the calibration: contaminating 40% of the train slice with the break
    /// level still yields a threshold below the break (median/MAD survives), where mean+3σ would
    /// not. This is the per-run-transfer failure mode the module exists to fix.
    #[test]
    fn median_mad_survives_train_contamination() {
        // 60 in-regime at 0.5, 40 contaminated at 3.0 — a break folded into "training".
        let mut contaminated = flat(60);
        contaminated.resize(100, 3.0);
        let gate = RegimeGate::fit(&contaminated);
        // Median is still 0.5 (60% mass in-regime); threshold stays well under the break level.
        assert!(
            (gate.center - FLAT).abs() < 1e-12,
            "median resists ≤50% contamination"
        );
        assert!(
            gate.threshold < 3.0,
            "threshold must stay below the break level even with 40% contamination, got {}",
            gate.threshold
        );
    }
}

#[cfg(test)]
mod detect_tests {
    use super::*;

    const FLAT: f64 = 0.5;
    const JUMP: f64 = 3.0;

    /// New test 1 — flat stream, no labels: the gate collapses (MAD = 0 ⇒ threshold = level),
    /// nothing exceeds it, so no breaks fire.
    ///
    /// Note on the `>=`: a perfectly flat stream makes `threshold == center == level` *exactly*
    /// (the degenerate collapse documented on [`RegimeGate::confidence`]); `>` is unachievable
    /// here, so the honest bound is "threshold not below the level".
    #[test]
    fn detect_flat_no_labels_no_breaks() {
        let scores = vec![FLAT; 200];
        let (breaks, gate) = detect_anomalies(&scores, None, 3);
        assert!(breaks.is_empty(), "flat stream ⇒ no breaks, got {breaks:?}");
        assert!(
            gate.threshold >= FLAT,
            "threshold must not sit below the flat level, got {}",
            gate.threshold
        );
    }

    /// New test 2 — step jump, no labels: a break fires at the jump onset.
    ///
    /// The post-jump region is kept shorter than the in-regime region (80 vs 100) so the in-regime
    /// mass is the majority. At an *exact* 50/50 split median/MAD break down — the median lands
    /// between the two regimes and the threshold rises above both — which is precisely the
    /// per-run-calibration failure mode this module exists to avoid; keeping the in-regime as the
    /// majority is how `fit` survives contamination (see `median_mad_survives_train_contamination`).
    #[test]
    fn detect_step_jump_no_labels_breaks_at_onset() {
        let mut scores = vec![FLAT; 100];
        scores.resize(180, JUMP);
        let (breaks, gate) = detect_anomalies(&scores, None, 3);
        assert_eq!(breaks, vec![100], "sustained run starts at the jump index");
        assert!(
            gate.threshold < JUMP,
            "robust threshold stays below the jump level, got {}",
            gate.threshold
        );
    }

    /// New test 3 — labelled calibration: labels mark the post-jump region, the max-F1 sweep lands
    /// a threshold in the gap between the two regimes, and the break still fires at the onset.
    #[test]
    fn detect_step_jump_with_labels_breaks_at_onset() {
        let mut scores = vec![FLAT; 100];
        scores.resize(200, JUMP);
        let labels: Vec<bool> = (0..200).map(|i| i >= 100).collect();

        let (breaks, gate) = detect_anomalies(&scores, Some(&labels), 3);
        assert_eq!(breaks, vec![100], "labelled fit still flags the jump onset");
        assert!(
            gate.threshold > FLAT && gate.threshold < JUMP,
            "threshold must sit in the gap between regimes, got {}",
            gate.threshold
        );
    }

    /// New test 4 — empty stream: no panic, empty breaks, and a degenerate point gate
    /// (`fit(&[0.0])` ⇒ `center = spread = threshold = 0`). The empty check fires before the
    /// label branch, so non-empty `labels` must not change the outcome.
    #[test]
    fn detect_empty_scores_no_panic() {
        let (breaks, gate) = detect_anomalies(&[], None, 3);
        assert!(breaks.is_empty());
        assert!(
            gate.center.abs() < 1e-12 && gate.spread.abs() < 1e-12 && gate.threshold.abs() < 1e-12,
            "degenerate gate from fit(&[0.0]): center/spread/threshold all 0, got {gate:?}"
        );

        let (breaks_labelled, _) = detect_anomalies(&[], Some(&[true, false, true]), 3);
        assert!(
            breaks_labelled.is_empty(),
            "empty check preempts the label branch"
        );
    }

    /// New test 5 — `run_length == 0` is coerced to 1, so a single isolated spike (a run of
    /// length 1) is flagged. A genuine `run_length == 2` keeps the same spike filtered, showing
    /// the coercion lands exactly at the "flag every exceedance" point.
    #[test]
    fn detect_run_length_zero_flags_single_spike() {
        let mut scores = vec![FLAT; 100];
        scores[50] = JUMP;

        let (breaks_zero, _) = detect_anomalies(&scores, None, 0);
        assert_eq!(
            breaks_zero,
            vec![50],
            "run_length=0 ⇒ 1, so a 1-step spike is flagged"
        );

        let (breaks_two, _) = detect_anomalies(&scores, None, 2);
        assert!(
            breaks_two.is_empty(),
            "run_length=2 filters the isolated spike"
        );
    }
}
