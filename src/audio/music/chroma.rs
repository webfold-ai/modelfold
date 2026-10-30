//! Chroma — the 12-bin pitch-class lift from a short-time audio frame.
//!
//! A chroma vector `c ∈ R^12` is the distribution of spectral energy across
//! the 12 pitch classes within one analysis frame. It is the standard front
//! end for chord recognition and key estimation and the alpha lift for the
//! [`super::coupling_chord`] eigenproblem.
//!
//! The lift is a fixed type choice (FACE-2): the 12-bin pitch-class fold is
//! the geometry of equal-tempered tuning, not a learned mapping. The
//! Hann-window + magnitude spectrum is also deterministic; the readout is
//! what carries the music-specific structure (see [`super::coupling_chord`],
//! the eigenproblem that learns chord templates from co-occurrence).
//!
//! The path is causal frame-by-frame: each frame depends only on the
//! preceding `frame_len` samples. A streaming chord recogniser on top of
//! this is the live-path primitive the design names.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::audio::AudioView;

/// Reference pitch for the pitch-class fold (Hz). Standard A4.
pub const A4_HZ: f64 = 440.0;

/// Configuration for the chroma front-end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChromaConfig {
    /// Source sample rate (Hz).
    pub sample_rate: u32,
    /// Analysis frame length in samples. Should be a power of two for the
    /// FFT; 2048 at 16 kHz gives ~46 Hz / bin, fine for chord-grade chroma.
    pub frame_len: usize,
    /// Distance between adjacent frame starts in samples.
    pub hop_len: usize,
    /// Small floor added before `log2` to keep silent bins out of `NaN`.
    pub mag_floor: f64,
}

impl Default for ChromaConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            frame_len: 2048,
            hop_len: 1024,
            mag_floor: 1.0e-6,
        }
    }
}

impl ChromaConfig {
    /// Number of FFT bins (one-sided spectrum).
    #[must_use]
    pub fn n_bins(self) -> usize {
        self.frame_len / 2 + 1
    }

    /// Centre frequency of FFT bin `k` (Hz).
    #[inline]
    #[must_use]
    pub fn bin_frequency(self, k: usize) -> f64 {
        k as f64 * self.sample_rate as f64 / self.frame_len as f64
    }

    /// Pitch class of FFT bin `k`, in `0..12` (C=0, C#=1, …, B=11).
    /// Bins at or below `mag_floor` are skipped by the caller.
    #[inline]
    #[must_use]
    pub fn bin_pitch_class(self, k: usize) -> usize {
        let f = self.bin_frequency(k);
        // MIDI pitch relative to A4 (MIDI 69). Round to nearest semitone.
        let midi = 69.0 + 12.0 * (f / A4_HZ).log2();
        let semis = midi.round() as i32;
        // Reduce to 0..12.
        (semis.rem_euclid(12)) as usize
    }

    /// Validates geometry.
    pub fn validate(self) -> Result<(), ChromaError> {
        if self.sample_rate == 0 {
            return Err(ChromaError::ZeroSampleRate);
        }
        if self.frame_len == 0 || self.hop_len == 0 {
            return Err(ChromaError::ZeroGeometry);
        }
        if !self.frame_len.is_power_of_two() {
            return Err(ChromaError::FrameLenNotPowerOfTwo);
        }
        if !self.mag_floor.is_finite() || self.mag_floor <= 0.0 {
            return Err(ChromaError::InvalidFloor);
        }
        Ok(())
    }
}

/// Why chroma extraction failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChromaError {
    /// `sample_rate == 0`.
    ZeroSampleRate,
    /// `frame_len == 0` or `hop_len == 0`.
    ZeroGeometry,
    /// `frame_len` is not a power of two.
    FrameLenNotPowerOfTwo,
    /// `mag_floor` is non-finite or non-positive.
    InvalidFloor,
    /// Source sample rate disagrees with the config.
    SampleRateMismatch { expected: u32, actual: u32 },
    /// The audio is shorter than one analysis frame.
    AudioTooShort,
}

/// One 12-bin pitch-class distribution. L1-normalised when produced by
/// [`chroma_frame`] (so the simplex form makes the chroma a probability
/// over pitch classes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChromaVector {
    /// L1-normalised magnitudes per pitch class, in C-major order
    /// (C=0, C#=1, D=2, …, B=11).
    pub values: [f32; 12],
}

impl ChromaVector {
    /// Zero vector — useful as a fold accumulator seed.
    #[must_use]
    pub const fn zero() -> Self {
        Self { values: [0.0; 12] }
    }

    /// Pitch class with maximum mass.
    #[must_use]
    pub fn argmax(&self) -> usize {
        let mut best = 0usize;
        let mut best_val = self.values[0];
        for (i, &v) in self.values.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best = i;
            }
        }
        best
    }

    /// Sum of all bins.
    #[must_use]
    pub fn sum(&self) -> f32 {
        self.values.iter().sum()
    }

    /// Project onto a 12-element chord template and return the dot product.
    /// This is the per-frame chord-score read used by [`super::coupling_chord`].
    #[must_use]
    pub fn dot_template(&self, template: &[f32; 12]) -> f32 {
        let mut acc = 0.0_f32;
        for i in 0..12 {
            acc += self.values[i] * template[i];
        }
        acc
    }
}

/// One chroma vector per analysis frame.
#[derive(Clone, Debug, PartialEq)]
pub struct ChromaFrames {
    /// Number of frames.
    pub frames: usize,
    /// Row-major `frames × 12` values, L1-normalised per frame.
    pub values: Vec<f32>,
}

impl ChromaFrames {
    /// Iterate one frame at a time.
    pub fn rows(&self) -> impl Iterator<Item = &[f32]> + '_ {
        self.values.chunks_exact(12)
    }

    /// Number of frames.
    #[must_use]
    pub fn len(&self) -> usize {
        self.frames
    }

    /// True if no frames have been extracted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames == 0
    }

    /// Mean chroma vector over a frame range. Used as the long-window key
    /// estimate (Krumhansl-Schmuckler via eigenproblem on the mean).
    #[must_use]
    pub fn mean_window(&self, start: usize, end: usize) -> [f32; 12] {
        let mut out = [0.0_f32; 12];
        let (lo, hi) = (start.min(self.frames), end.min(self.frames));
        if lo >= hi {
            return out;
        }
        let count = (hi - lo) as f32;
        for r in lo..hi {
            for i in 0..12 {
                out[i] += self.values[r * 12 + i];
            }
        }
        for v in &mut out {
            *v /= count;
        }
        out
    }

    /// The complete mean chroma vector over all frames.
    #[must_use]
    pub fn overall_mean(&self) -> [f32; 12] {
        self.mean_window(0, self.frames)
    }
}

/// Computes one chroma vector for the frame that starts at sample `start`.
/// Causal: the frame is `[start, start + frame_len)`.
///
/// Use [`chroma_frames`] to extract a complete frame sequence from an audio
/// clip; this lower-level entry is exposed for the streaming/live path.
pub fn chroma_frame(
    audio: AudioView<'_>,
    start: usize,
    config: ChromaConfig,
) -> Result<ChromaVector, ChromaError> {
    config.validate()?;
    if audio.sample_rate != config.sample_rate {
        return Err(ChromaError::SampleRateMismatch {
            expected: config.sample_rate,
            actual: audio.sample_rate,
        });
    }
    if start + config.frame_len > audio.frames() {
        return Err(ChromaError::AudioTooShort);
    }

    let channels = usize::from(audio.channels);
    let n = config.frame_len;
    let mut re = vec![0.0_f64; n];
    let mut im = vec![0.0_f64; n];
    let denom = (n - 1) as f64;
    for i in 0..n {
        let mono = audio.samples[(start + i) * channels..(start + i) * channels + channels]
            .iter()
            .copied()
            .map(f64::from)
            .sum::<f64>()
            / channels as f64;
        let window = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / denom).cos();
        re[i] = mono * window;
    }

    crate::media::mel::fft(&mut re, &mut im);

    let mut acc = [0.0_f64; 12];
    let floor = config.mag_floor;
    for k in 1..config.n_bins() {
        let mag = (re[k] * re[k] + im[k] * im[k]).max(floor).sqrt();
        let f = config.bin_frequency(k);
        // Skip DC and very-low bins that fall below A0 (MIDI 21 ≈ 27.5 Hz).
        if f < 25.0 {
            continue;
        }
        let midi = 69.0 + 12.0 * (f / A4_HZ).log2();
        let semis = midi.round() as i32;
        // Out of audible MIDI range (0..128) — clip to nearest class.
        let pc = semis.rem_euclid(12) as usize;
        acc[pc] += mag;
    }

    // L1 normalise to a probability over pitch classes. Silent frames stay at
    // the zero vector; the caller decides whether to skip them.
    let total: f64 = acc.iter().sum();
    let mut out = [0.0_f32; 12];
    if total > floor {
        for i in 0..12 {
            out[i] = (acc[i] / total) as f32;
        }
    }
    Ok(ChromaVector { values: out })
}

/// Extracts a complete row-major chroma sequence from an audio clip.
pub fn chroma_frames(
    audio: AudioView<'_>,
    config: ChromaConfig,
) -> Result<ChromaFrames, ChromaError> {
    config.validate()?;
    if audio.frames() < config.frame_len {
        return Err(ChromaError::AudioTooShort);
    }
    let frames = 1 + (audio.frames() - config.frame_len) / config.hop_len;
    let mut values = Vec::with_capacity(frames * 12);
    for i in 0..frames {
        let cv = chroma_frame(audio, i * config.hop_len, config)?;
        values.extend_from_slice(&cv.values);
    }
    Ok(ChromaFrames { frames, values })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::mel::tone;

    /// C-major triad: 60 (C4), 64 (E4), 67 (G4) at 16 kHz.
    fn triad(root_midi: u8, audio_len_samples: usize) -> Vec<f32> {
        let sr = 16_000_u32;
        let intervals = [0.0, 4.0, 7.0];
        let mut out = vec![0.0_f32; audio_len_samples];
        for interval in intervals {
            let midi = root_midi as f32 + interval;
            let f = A4_HZ as f32 * 2f32.powf((midi - 69.0) / 12.0);
            let note = tone(f as f64, audio_len_samples as f64 / sr as f64, sr);
            for (s, n) in out.iter_mut().zip(note) {
                *s += n / 3.0;
            }
        }
        out
    }

    #[test]
    fn chroma_picks_root_class_of_a_triad() {
        let sr = 16_000_u32;
        let samples = triad(60, sr as usize); // C-major triad
        let audio = AudioView::new(sr, 1, &samples).unwrap();
        let cfg = ChromaConfig::default();
        let frames = chroma_frames(audio, cfg).unwrap();
        assert!(frames.frames > 0);
        let mean = frames.overall_mean();
        // The three chord tones (C, E, G) must dominate the chroma; the
        // exact argmax depends on tiny windowing asymmetries for equal-
        // amplitude synthetic sines, so we assert on the top-3 set.
        let mut sorted: Vec<(usize, f32)> = mean.iter().copied().enumerate().collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top3: std::collections::BTreeSet<usize> =
            sorted.iter().take(3).map(|(i, _)| *i).collect();
        assert!(
            top3.contains(&0) && top3.contains(&4) && top3.contains(&7),
            "C-major triad top-3 must be {{C, E, G}}, got {:?}",
            top3
        );
        // Off-key bins are negligible.
        let noise: f32 = mean
            .iter()
            .enumerate()
            .filter(|(i, _)| !top3.contains(i))
            .map(|(_, v)| *v)
            .sum();
        assert!(
            noise < 0.15,
            "off-key mass must be small (< 0.15), got {noise}"
        );
    }

    #[test]
    fn chroma_shifts_with_root() {
        let sr = 16_000_u32;
        let f_major = triad(65, sr as usize); // F-major (F, A, C)
        let audio = AudioView::new(sr, 1, &f_major).unwrap();
        let cfg = ChromaConfig::default();
        let frames = chroma_frames(audio, cfg).unwrap();
        let mean = frames.overall_mean();
        let mut sorted: Vec<(usize, f32)> = mean.iter().copied().enumerate().collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top3: std::collections::BTreeSet<usize> =
            sorted.iter().take(3).map(|(i, _)| *i).collect();
        assert!(
            top3.contains(&5) && top3.contains(&9) && top3.contains(&0),
            "F-major triad top-3 must be {{F, A, C}}, got {:?}",
            top3
        );
    }
}
