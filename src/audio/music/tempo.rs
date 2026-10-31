//! Tempo / beat estimation from the onset stream.
//!
//! The thesis (`docs/MUSIC-AI.md` §3.4): beats are a degenerate onset
//! detection at the bar/measure scale. A `Coupling` over inter-onset
//! intervals concentrates mass on the dominant period; the period's
//! reciprocal is the tempo in BPM.
//!
//! No spectral flux, no comb filter, no autocorrelation FFT — just a
//! sparse symmetric co-occurrence matrix over the inter-onset interval
//! alphabet, with `top_modes(1)` returning the dominant eigenmode. The
//! same shape `spectral::Coupling` already executes for chord
//! templates and Markov stationary heads.

use crate::audio::music::onset::Onset;
use crate::spectral::Coupling;

/// Configuration for the tempo estimator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TempoConfig {
    /// Minimum inter-onset interval to consider (in seconds). Filters out
    /// noise-floor onsets that would collapse the histogram.
    pub min_interval_s: f64,
    /// Maximum inter-onset interval (in seconds). Anything longer than
    /// this is treated as a silence gap and dropped.
    pub max_interval_s: f64,
    /// Number of power-iteration steps on the interval coupling.
    pub iterations: usize,
    /// The discretisation bin width (in seconds). Onsets are quantised
    /// to the nearest bin before being folded into the coupling.
    pub bin_s: f64,
}

impl Default for TempoConfig {
    fn default() -> Self {
        Self {
            min_interval_s: 0.15, // 400 BPM ceiling
            max_interval_s: 1.5,  // 40 BPM floor
            iterations: 120,
            bin_s: 0.01,
        }
    }
}

/// Estimated tempo (BPM + confidence).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BpmEstimate {
    /// Beats per minute.
    pub bpm: f32,
    /// Confidence in `[0, 1]` — the dominant eigenmode's share of the
    /// interval coupling's Frobenius norm (`cone_fraction(r=1)`).
    pub confidence: f32,
}

/// Why tempo estimation failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TempoError {
    /// Not enough onsets to estimate a tempo.
    TooFewOnsets,
}

/// Estimates the tempo from a sequence of onsets.
///
/// The intervals `IOI_n = onset[t_n] - onset[t_{n-1}]` are quantised to
/// `config.bin_s` and folded into a [`Coupling`]. The dominant
/// eigenmode (the eigenvector with the largest eigenvalue) is the most
/// common interval; BPM = `60 / interval`.
pub fn estimate_tempo(onsets: &[Onset], config: TempoConfig) -> Result<BpmEstimate, TempoError> {
    if onsets.len() < 4 {
        return Err(TempoError::TooFewOnsets);
    }
    // Bin width in the coupling: 1 / bin_s bins per second.
    let bins_per_s = (1.0 / config.bin_s).round() as usize;
    let min_bin = (config.min_interval_s * bins_per_s as f64).round() as usize;
    let max_bin = (config.max_interval_s * bins_per_s as f64).round() as usize;
    if max_bin <= min_bin {
        return Err(TempoError::TooFewOnsets);
    }
    let n_bins = max_bin - min_bin + 1;
    let mut coupling = Coupling::new(n_bins);

    // Fold each (interval) into a self-loop on its bin node. The dominant
    // eigenmode of a coupling with self-loops concentrates on the node(s)
    // that receive the most weight — the most common inter-onset interval.
    for w in onsets.windows(2) {
        let ioi = w[1].time_seconds - w[0].time_seconds;
        if ioi < config.min_interval_s || ioi > config.max_interval_s {
            continue;
        }
        let bin = ((ioi * bins_per_s as f64).round() as usize).saturating_sub(min_bin);
        let bin = bin.min(n_bins - 1);
        coupling.fold(bin as u32, bin as u32, 1.0);
    }
    let modes = coupling.top_modes(1, config.iterations);
    if modes.is_empty() {
        return Err(TempoError::TooFewOnsets);
    }
    let (lambda, v) = &modes[0];
    // The dominant bin is the argmax of |v|.
    let mut best_bin = 0usize;
    let mut best_val = v[0].abs();
    for (i, &x) in v.iter().enumerate() {
        if x.abs() > best_val {
            best_val = x.abs();
            best_bin = i;
        }
    }
    let interval_s = (best_bin + min_bin) as f64 * config.bin_s;
    let bpm = (60.0 / interval_s) as f32;
    // Confidence: dominant eigenvalue / Frobenius norm.
    let modes_for_cone = vec![(*lambda, v.clone())];
    let cone = coupling.cone_fraction(&modes_for_cone);
    Ok(BpmEstimate {
        bpm,
        confidence: cone as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_onsets(bpm: f32, count: usize, _sr: f32) -> Vec<Onset> {
        let interval = 60.0 / bpm as f64;
        (0..count)
            .map(|i| Onset {
                time_seconds: i as f64 * interval,
                strength: 1.0,
            })
            .collect()
    }

    #[test]
    fn estimates_a_canonical_120_bpm() {
        let onsets = synthetic_onsets(120.0, 32, 16_000.0);
        let t = estimate_tempo(&onsets, TempoConfig::default()).expect("tempo runs");
        // 120 BPM → interval 0.5 s. Bin width 0.01 s → bin 50. Allow ±2 BPM
        // for the discretisation error.
        assert!(
            (t.bpm - 120.0).abs() < 2.0,
            "expected ~120 BPM, got {}",
            t.bpm
        );
        assert!(t.confidence > 0.0);
    }

    #[test]
    fn estimates_a_slow_60_bpm() {
        let onsets = synthetic_onsets(60.0, 16, 16_000.0);
        let t = estimate_tempo(&onsets, TempoConfig::default()).expect("tempo runs");
        assert!(
            (t.bpm - 60.0).abs() < 2.0,
            "expected ~60 BPM, got {}",
            t.bpm
        );
    }

    #[test]
    fn rejects_too_few_onsets() {
        let onsets = vec![Onset {
            time_seconds: 0.0,
            strength: 1.0,
        }];
        let err = estimate_tempo(&onsets, TempoConfig::default()).unwrap_err();
        assert_eq!(err, TempoError::TooFewOnsets);
    }
}
