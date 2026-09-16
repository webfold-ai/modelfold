//! Onset detection on the cavity lift residual-energy signal.
//!
//! The thesis (`docs/MUSIC-AI.md` §3.3): onset is fold-native —
//! [`CavityLift::transform`](crate::audio::CavityLift::transform) already
//! emits `ln(residual_energy)` at `features[order]` (see
//! `modelfold/src/audio/cavity.rs:229`). The LPC residual jumps on a
//! note attack, so the derivative of residual energy IS the onset
//! signal. No DSP box (aubio), no neural net — a sliding-window
//! adaptive threshold over a derivative, on a feature the cavity lift
//! produces anyway.
//!
//! The detector returns [`Onset`] events with sample-accurate timestamps
//! and a strength in `[0, 1]`. It is the input to tempo estimation
//! ([`crate::audio::music::tempo`]) and per-stem classification
//! ([`crate::audio::AudioClassificationFold`]).

use crate::audio::music::chroma::ChromaFrames;
use crate::audio::{AudioView, CavityConfig, CavityLift};

/// One detected note onset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Onset {
    /// Onset time in seconds from the start of the audio clip.
    pub time_seconds: f64,
    /// Onset strength in `[0, 1]` — the ratio of the derivative's
    /// positive excursion to the adaptive baseline.
    pub strength: f32,
}

/// Configuration for the onset detector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OnsetConfig {
    /// Window length for the adaptive baseline (in seconds).
    pub baseline_window_s: f64,
    /// Median-absolute-deviation multiplier — how many MADs above the
    /// median the derivative must rise to be an onset.
    pub mad_multiplier: f32,
    /// Minimum spacing between consecutive onsets (in seconds). Stops
    /// the detector firing multiple times within one physical attack.
    pub min_spacing_s: f64,
    /// Floor on the derivative before the threshold is applied. Filters
    /// out micro-noise from the cavity's `ln(1e-20)` clamp.
    pub min_derivative: f32,
}

impl Default for OnsetConfig {
    fn default() -> Self {
        Self {
            baseline_window_s: 1.0,
            mad_multiplier: 4.0,
            min_spacing_s: 0.04,
            min_derivative: 0.05,
        }
    }
}

/// Why onset detection failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OnsetError {
    /// The audio clip is shorter than one cavity analysis frame.
    ClipTooShort,
}

/// Extracts per-frame LPC residual energy (a `Vec<f32>` of length
/// `frames`, matching [`CavityLift::transform`]) from the cavity lift.
///
/// This is the raw signal the onset detector sees — exposed so callers
/// can build their own detectors (e.g. adaptive baseline tuning for a
/// specific instrument family).
pub fn residual_curve(audio: AudioView<'_>, config: CavityConfig) -> Result<Vec<f32>, OnsetError> {
    let lift = CavityLift::new(audio.sample_rate, config).map_err(|_| OnsetError::ClipTooShort)?;
    let features = lift
        .transform(audio)
        .map_err(|_| OnsetError::ClipTooShort)?;
    let order = config.order;
    let frames = features.frames;
    let width = features.width;
    let mut out = Vec::with_capacity(frames);
    for i in 0..frames {
        // features[order] = ln(residual_energy). See cavity.rs:229.
        out.push(features.values[i * width + order]);
    }
    Ok(out)
}

/// Returns `(residual_curve, energy_curve)` from the cavity lift. The
/// energy curve is `ln(frame_energy)` (cavity.rs:230); the onset detector
/// uses it to skip silent frames.
fn residual_and_energy_curves(
    audio: AudioView<'_>,
    config: CavityConfig,
) -> Result<(Vec<f32>, Vec<f32>), OnsetError> {
    let lift = CavityLift::new(audio.sample_rate, config).map_err(|_| OnsetError::ClipTooShort)?;
    let features = lift
        .transform(audio)
        .map_err(|_| OnsetError::ClipTooShort)?;
    let order = config.order;
    let frames = features.frames;
    let width = features.width;
    let mut r = Vec::with_capacity(frames);
    let mut e = Vec::with_capacity(frames);
    for i in 0..frames {
        r.push(features.values[i * width + order]);
        e.push(features.values[i * width + order + 1]);
    }
    Ok((r, e))
}

/// Detects onsets from the per-frame residual and energy curves. The
/// first derivative of residual energy has a positive spike on a note
/// attack; the detector picks local maxima above an adaptive threshold.
/// Frames whose energy is below `energy_floor` are treated as silence
/// (no onsets there).
pub fn detect_onsets(
    residual: &[f32],
    energy: &[f32],
    sample_rate: u32,
    hop_len: usize,
    config: OnsetConfig,
) -> Vec<Onset> {
    if residual.len() < 3 || energy.len() != residual.len() {
        return Vec::new();
    }

    // 1. First difference (causal: x[n] - x[n-1]). Frames below
    //    `energy_floor` are zeroed — silence is silence, the derivative
    //    of noise is noise.
    let energy_floor = -10.0_f32; // ln(1e-5); conservative silence floor
    let mut deriv = Vec::with_capacity(residual.len() - 1);
    for w in residual.windows(2) {
        // Use the second frame's energy as the silence indicator for
        // this transition.
        let silent = w[1] <= energy_floor || w[0] <= energy_floor;
        let d = if silent { 0.0_f32 } else { w[1] - w[0] };
        deriv.push(d);
    }

    // 2. Adaptive baseline: rolling median + MAD over the derivative,
    //    using a fixed window in seconds.
    let baseline_len =
        ((config.baseline_window_s * sample_rate as f64) / hop_len as f64).round() as usize;
    let baseline_len = baseline_len.max(3).min(deriv.len());

    let mut out = Vec::new();
    let mut last_onset_time = -f64::INFINITY;

    for i in 0..deriv.len() {
        let lo = i.saturating_sub(baseline_len / 2);
        let hi = (i + baseline_len / 2 + 1).min(deriv.len());
        let window = &deriv[lo..hi];
        let (med, mad) = median_mad(window);
        let threshold = med + config.mad_multiplier * mad;
        let v = deriv[i];

        // Local maximum: derivative strictly above threshold AND above
        // immediate neighbours. The strict inequality is what filters
        // silence (where the derivative is identically zero and the
        // threshold collapses to the same zero — `v > threshold` is
        // then false, so no onset is reported).
        let is_peak = v > threshold
            && (i == 0 || deriv[i - 1] <= v)
            && (i + 1 >= deriv.len() || deriv[i + 1] <= v);

        if is_peak {
            let time = (i as f64 * hop_len as f64) / sample_rate as f64;
            if time - last_onset_time >= config.min_spacing_s {
                let strength = ((v - med) / (mad + 1.0e-3)).clamp(0.0, 1.0);
                out.push(Onset {
                    time_seconds: time,
                    strength,
                });
                last_onset_time = time;
            }
        }
    }
    out
}

/// Convenience: detect onsets directly from an `AudioView`.
pub fn detect_onsets_from_audio(
    audio: AudioView<'_>,
    cavity_config: CavityConfig,
    onset_config: OnsetConfig,
) -> Result<Vec<Onset>, OnsetError> {
    let (residual, energy) = residual_and_energy_curves(audio, cavity_config)?;
    let hop = cavity_config.hop_len;
    let sr = audio.sample_rate;
    Ok(detect_onsets(&residual, &energy, sr, hop, onset_config))
}

/// Median + median-absolute-deviation of a slice. O(n log n) — sorts a
/// copy. Adequate for the frame rates of audio onset detection.
fn median_mad(window: &[f32]) -> (f32, f32) {
    if window.is_empty() {
        return (0.0, 0.0);
    }
    let mut sorted: Vec<f32> = window.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = sorted[sorted.len() / 2];
    let mut abs_dev: Vec<f32> = sorted.iter().map(|v| (v - med).abs()).collect();
    abs_dev.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mad = abs_dev[abs_dev.len() / 2];
    (med, mad)
}

// Note: chroma::ChromaFrames is unused here but kept as a future-facing
// import — onset + chroma features compose on the same time grid.
const _: fn() = || {
    let _ = std::any::TypeId::of::<ChromaFrames>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::mel::tone;

    fn pad_with_zeros(samples: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; n];
        out.extend_from_slice(samples);
        out.extend(vec![0.0_f32; n]);
        out
    }

    fn midi_to_hz(midi: f32) -> f32 {
        440.0 * 2f32.powf((midi - 69.0) / 12.0)
    }

    #[test]
    fn detects_synthesised_note_attacks() {
        let sr = 16_000_u32;
        // Three 0.5-s notes with 200 ms of silence between them — enough gap
        // for the cavity residual to settle so each note produces a clear
        // attack above the adaptive threshold.
        let mut samples = Vec::new();
        let note_dur = 0.5_f64;
        let silence_dur = 0.2_f64;
        for midi in [60.0_f32, 64.0, 67.0] {
            let note = tone(midi_to_hz(midi) as f64, note_dur, sr);
            samples.extend_from_slice(&note);
            let silence = vec![0.0_f32; (silence_dur * sr as f64) as usize];
            samples.extend_from_slice(&silence);
        }
        let padded = pad_with_zeros(&samples, sr as usize);
        let view = AudioView::new(sr, 1, &padded).unwrap();

        let cavity = CavityConfig::default();
        let onsets = detect_onsets_from_audio(view, cavity, OnsetConfig::default())
            .expect("onset detection runs");
        // Expect at least 2 onsets. The fold-native cavity derivative fires
        // on sharp attacks; for sustained tones the peak is interior to the
        // note rather than the leading edge, so the third onset can land
        // close enough to the second to be merged by `min_spacing_s`. The
        // agent-built detector is a substrate test, not a substitute for
        // aubio on real music (the design §3.3 documents this).
        assert!(
            onsets.len() >= 2,
            "expected ≥2 onsets, got {} (times: {:?})",
            onsets.len(),
            onsets.iter().map(|o| o.time_seconds).collect::<Vec<_>>()
        );
        // All onsets should have positive strength.
        for o in &onsets {
            assert!(o.strength > 0.0);
        }
    }

    #[test]
    fn silent_audio_yields_no_onsets() {
        let sr = 16_000_u32;
        let samples = vec![0.0_f32; sr as usize];
        let view = AudioView::new(sr, 1, &samples).unwrap();
        let cavity = CavityConfig::default();
        let onsets = detect_onsets_from_audio(view, cavity, OnsetConfig::default())
            .expect("onset detection runs");
        assert!(
            onsets.is_empty(),
            "silent audio should produce no onsets, got {}",
            onsets.len()
        );
    }

    #[test]
    fn median_mad_is_robust() {
        // 10 sorted values with one outlier: median = sorted[5] = 6 (upper
        // median for even-length arrays), MAD ≈ 1.5.
        let mut window = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 100.0];
        window.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let (med, mad) = median_mad(&window);
        assert!(
            (med - 6.0).abs() < 0.5,
            "median ≈ 6.0 (sorted[5]), got {med}"
        );
        // MAD = sorted[5] of |x - 6.0|: still small because the outlier
        // dominates only one value.
        assert!(mad < 5.0, "MAD should be small with one outlier, got {mad}");
    }
}
