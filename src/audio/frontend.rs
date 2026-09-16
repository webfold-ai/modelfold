//! Exact, profile-driven log-mel analysis for acoustic checkpoints.
//!
//! A mel frontend is part of model identity. Frame length, FFT padding, mel law, fractional filter
//! edges, area normalization, log guard, and CMVN cannot be exchanged without changing the input
//! distribution learned by a checkpoint.

use super::{AudioView, FeatureFrames};
use crate::media::mel::fft;

/// Frequency-to-mel mapping and filter normalization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MelScale {
    /// HTK's `2595 * log10(1 + hz / 700)` with peak-normalized triangles.
    Htk,
    /// Librosa/NeMo Slaney mapping with fractional edges and area-normalized triangles.
    Slaney,
}

/// Feature normalization applied after log compression.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MelNormalization {
    /// Preserve log energies exactly.
    None,
    /// Normalize every mel channel over the complete utterance.
    Utterance {
        /// Variance stabilizer added before the square root.
        epsilon: f32,
    },
}

/// Complete log-mel model profile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MelConfig {
    /// Required source rate.
    pub sample_rate: u32,
    /// Windowed samples in each frame.
    pub frame_len: usize,
    /// Samples between adjacent frame starts.
    pub hop_len: usize,
    /// Zero-padded radix-2 FFT length.
    pub n_fft: usize,
    /// Number of mel filters.
    pub n_mels: usize,
    /// Lowest filter edge in Hz.
    pub f_min: f32,
    /// Highest filter edge in Hz.
    pub f_max: f32,
    /// Mel law and filter normalization.
    pub scale: MelScale,
    /// Positive value added to power before natural log.
    pub log_guard: f32,
    /// Post-log normalization.
    pub normalization: MelNormalization,
}

impl MelConfig {
    /// NeMo FastConformer/Parakeet profile at 16 kHz.
    #[must_use]
    pub fn parakeet(n_mels: usize) -> Self {
        Self {
            sample_rate: 16_000,
            frame_len: 400,
            hop_len: 160,
            n_fft: 512,
            n_mels,
            f_min: 0.0,
            f_max: 8_000.0,
            scale: MelScale::Slaney,
            log_guard: 5.960_464_5e-8,
            normalization: MelNormalization::Utterance { epsilon: 1.0e-5 },
        }
    }

    /// Causal NeMo spectral geometry without utterance-level normalization.
    #[must_use]
    pub fn streaming_parakeet(n_mels: usize) -> Self {
        Self {
            normalization: MelNormalization::None,
            ..Self::parakeet(n_mels)
        }
    }

    /// Validates all model-defining geometry.
    pub fn validate(self) -> Result<(), MelError> {
        if self.sample_rate == 0 || self.frame_len < 2 || self.hop_len == 0 || self.n_mels == 0 {
            return Err(MelError::ZeroGeometry);
        }
        if !self.n_fft.is_power_of_two() || self.frame_len > self.n_fft {
            return Err(MelError::InvalidFft);
        }
        if !self.f_min.is_finite()
            || !self.f_max.is_finite()
            || self.f_min < 0.0
            || self.f_max <= self.f_min
            || self.f_max > self.sample_rate as f32 / 2.0
        {
            return Err(MelError::InvalidFrequencyRange);
        }
        if !self.log_guard.is_finite() || self.log_guard <= 0.0 {
            return Err(MelError::InvalidLogGuard);
        }
        if let MelNormalization::Utterance { epsilon } = self.normalization {
            if !epsilon.is_finite() || epsilon <= 0.0 {
                return Err(MelError::InvalidNormalization);
            }
        }
        Ok(())
    }
}

/// Why model-profile log-mel analysis failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MelError {
    /// Rate, frame, hop, or band count was zero.
    ZeroGeometry,
    /// FFT length was not a power of two or was shorter than the window.
    InvalidFft,
    /// Filter limits were not finite, ordered, and within Nyquist.
    InvalidFrequencyRange,
    /// Log guard was not finite and positive.
    InvalidLogGuard,
    /// Normalization epsilon was not finite and positive.
    InvalidNormalization,
    /// Input sample rate does not match the checkpoint profile.
    SampleRateMismatch {
        /// Required profile rate.
        expected: u32,
        /// Supplied audio rate.
        actual: u32,
    },
    /// Input was shorter than one analysis frame.
    AudioTooShort,
    /// Utterance CMVN depends on future frames and cannot be applied incrementally.
    NonCausalNormalization,
}

/// Precomputed exact filterbank and analysis window for one checkpoint profile.
#[derive(Clone, Debug)]
pub struct MelFrontend {
    config: MelConfig,
    window: Vec<f64>,
    filters: Vec<f64>,
}

impl MelFrontend {
    /// Builds and validates one model profile.
    pub fn new(config: MelConfig) -> Result<Self, MelError> {
        config.validate()?;
        let window = (0..config.frame_len)
            .map(|index| {
                0.5 - 0.5
                    * (2.0 * std::f64::consts::PI * index as f64 / (config.frame_len - 1) as f64)
                        .cos()
            })
            .collect();
        let filters = build_filters(config);
        Ok(Self {
            config,
            window,
            filters,
        })
    }

    /// Immutable model profile.
    #[must_use]
    pub fn config(&self) -> MelConfig {
        self.config
    }

    /// Extracts complete row-major log-mel features and applies profile normalization.
    pub fn extract(&self, audio: AudioView<'_>) -> Result<FeatureFrames, MelError> {
        self.check_audio(audio)?;
        let frames = 1 + (audio.frames() - self.config.frame_len) / self.config.hop_len;
        let mut values = Vec::with_capacity(frames * self.config.n_mels);
        let mut scratch = Scratch::new(self.config.n_fft);
        for frame in 0..frames {
            self.analyze_frame(
                audio,
                frame * self.config.hop_len,
                &mut scratch,
                &mut values,
            );
        }
        normalize(&mut values, frames, self.config);
        Ok(FeatureFrames {
            frames,
            width: self.config.n_mels,
            values,
        })
    }

    /// Starts bounded chunked analysis. Utterance CMVN is rejected because it requires future
    /// frames; use a causal/global-normalized checkpoint profile instead.
    pub fn streaming(&self, channels: u16) -> Result<StreamingMel, MelError> {
        if matches!(
            self.config.normalization,
            MelNormalization::Utterance { .. }
        ) {
            return Err(MelError::NonCausalNormalization);
        }
        if channels == 0 {
            return Err(MelError::ZeroGeometry);
        }
        Ok(StreamingMel {
            frontend: self.clone(),
            channels,
            pending: Vec::with_capacity(self.config.frame_len),
            scratch: Scratch::new(self.config.n_fft),
        })
    }

    fn check_audio(&self, audio: AudioView<'_>) -> Result<(), MelError> {
        if audio.sample_rate != self.config.sample_rate {
            return Err(MelError::SampleRateMismatch {
                expected: self.config.sample_rate,
                actual: audio.sample_rate,
            });
        }
        if audio.frames() < self.config.frame_len {
            return Err(MelError::AudioTooShort);
        }
        Ok(())
    }

    fn analyze_frame(
        &self,
        audio: AudioView<'_>,
        start: usize,
        scratch: &mut Scratch,
        output: &mut Vec<f32>,
    ) {
        let channels = usize::from(audio.channels);
        scratch.re.fill(0.0);
        scratch.im.fill(0.0);
        for index in 0..self.config.frame_len {
            let offset = (start + index) * channels;
            let mono = audio.samples[offset..offset + channels]
                .iter()
                .map(|&sample| f64::from(sample))
                .sum::<f64>()
                / channels as f64;
            scratch.re[index] = mono * self.window[index];
        }
        fft(&mut scratch.re, &mut scratch.im);
        append_mels(self.config, &self.filters, &scratch.re, &scratch.im, output);
    }
}

#[derive(Clone, Debug)]
struct Scratch {
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Scratch {
    fn new(n_fft: usize) -> Self {
        Self {
            re: vec![0.0; n_fft],
            im: vec![0.0; n_fft],
        }
    }
}

/// Bounded-state chunked log-mel analysis.
pub struct StreamingMel {
    frontend: MelFrontend,
    channels: u16,
    pending: Vec<f32>,
    scratch: Scratch,
}

impl StreamingMel {
    /// Consumes one validated chunk and returns only newly complete frames.
    /// Retained state is always shorter than one analysis frame.
    pub fn push(&mut self, audio: AudioView<'_>) -> Result<FeatureFrames, MelError> {
        if audio.sample_rate != self.frontend.config.sample_rate {
            return Err(MelError::SampleRateMismatch {
                expected: self.frontend.config.sample_rate,
                actual: audio.sample_rate,
            });
        }
        if audio.channels != self.channels {
            return Err(MelError::ZeroGeometry);
        }
        let channels = usize::from(self.channels);
        let config = self.frontend.config;
        let maximum_frames = (self.pending.len() + audio.frames()) / config.hop_len + 1;
        let mut values = Vec::with_capacity(maximum_frames * config.n_mels);
        let mut frames = 0;
        for row in audio.samples.chunks_exact(channels) {
            self.pending
                .push(row.iter().copied().sum::<f32>() / channels as f32);
            if self.pending.len() == config.frame_len {
                let mono = AudioView {
                    sample_rate: config.sample_rate,
                    channels: 1,
                    samples: &self.pending,
                };
                self.frontend
                    .analyze_frame(mono, 0, &mut self.scratch, &mut values);
                self.pending.drain(..config.hop_len);
                frames += 1;
            }
        }
        debug_assert!(self.pending.len() < config.frame_len);
        Ok(FeatureFrames {
            frames,
            width: config.n_mels,
            values,
        })
    }

    /// Number of mono samples retained for the next overlapping frame.
    #[must_use]
    pub fn retained_samples(&self) -> usize {
        self.pending.len()
    }

    /// Drops retained overlap and resets the stream.
    pub fn reset(&mut self) {
        self.pending.clear();
    }
}

fn append_mels(config: MelConfig, filters: &[f64], re: &[f64], im: &[f64], output: &mut Vec<f32>) {
    let bins = config.n_fft / 2 + 1;
    for mel in 0..config.n_mels {
        let mut power = 0.0;
        for bin in 0..bins {
            power += filters[mel * bins + bin] * (re[bin] * re[bin] + im[bin] * im[bin]);
        }
        output.push((power + f64::from(config.log_guard)).ln() as f32);
    }
}

fn normalize(values: &mut [f32], frames: usize, config: MelConfig) {
    let MelNormalization::Utterance { epsilon } = config.normalization else {
        return;
    };
    for mel in 0..config.n_mels {
        let mean = (0..frames)
            .map(|frame| values[frame * config.n_mels + mel])
            .sum::<f32>()
            / frames as f32;
        let variance = (0..frames)
            .map(|frame| {
                let delta = values[frame * config.n_mels + mel] - mean;
                delta * delta
            })
            .sum::<f32>()
            / frames as f32;
        let inverse_std = (variance + epsilon).sqrt().recip();
        for frame in 0..frames {
            let value = &mut values[frame * config.n_mels + mel];
            *value = (*value - mean) * inverse_std;
        }
    }
}

fn build_filters(config: MelConfig) -> Vec<f64> {
    let bins = config.n_fft / 2 + 1;
    let to_mel = |frequency: f64| match config.scale {
        MelScale::Htk => 2595.0 * (1.0 + frequency / 700.0).log10(),
        MelScale::Slaney => hz_to_slaney(frequency),
    };
    let from_mel = |mel: f64| match config.scale {
        MelScale::Htk => 700.0 * (10_f64.powf(mel / 2595.0) - 1.0),
        MelScale::Slaney => slaney_to_hz(mel),
    };
    let low = to_mel(f64::from(config.f_min));
    let high = to_mel(f64::from(config.f_max));
    let points: Vec<f64> = (0..config.n_mels + 2)
        .map(|index| from_mel(low + (high - low) * index as f64 / (config.n_mels + 1) as f64))
        .collect();
    let mut filters = vec![0.0; config.n_mels * bins];
    for mel in 0..config.n_mels {
        let (left, center, right) = (points[mel], points[mel + 1], points[mel + 2]);
        let normalization = match config.scale {
            MelScale::Htk => 1.0,
            MelScale::Slaney => 2.0 / (right - left),
        };
        for bin in 0..bins {
            let frequency = bin as f64 * config.sample_rate as f64 / config.n_fft as f64;
            let lower = (frequency - left) / (center - left);
            let upper = (right - frequency) / (right - center);
            filters[mel * bins + bin] = lower.min(upper).max(0.0) * normalization;
        }
    }
    filters
}

fn hz_to_slaney(frequency: f64) -> f64 {
    let linear_step = 200.0 / 3.0;
    if frequency < 1_000.0 {
        frequency / linear_step
    } else {
        15.0 + (frequency / 1_000.0).ln() / ((6.4_f64).ln() / 27.0)
    }
}

fn slaney_to_hz(mel: f64) -> f64 {
    let linear_step = 200.0 / 3.0;
    if mel < 15.0 {
        mel * linear_step
    } else {
        1_000.0 * ((mel - 15.0) * ((6.4_f64).ln() / 27.0)).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::{MelConfig, MelError, MelFrontend};
    use crate::audio::AudioView;
    use crate::media::mel::tone;

    #[test]
    fn parakeet_profile_applies_per_band_utterance_cmvn() {
        let pcm = tone(440.0, 0.3, 16_000);
        let frontend = MelFrontend::new(MelConfig::parakeet(80)).unwrap();
        let features = frontend
            .extract(AudioView::new(16_000, 1, &pcm).unwrap())
            .unwrap();
        for mel in 0..features.width {
            let mean = (0..features.frames)
                .map(|frame| features.values[frame * features.width + mel])
                .sum::<f32>()
                / features.frames as f32;
            assert!(mean.abs() < 2.0e-3, "mel {mel} mean {mean}");
        }
        assert!(features.values.iter().all(|value| value.is_finite()));
        assert_eq!(
            frontend.streaming(1).err(),
            Some(MelError::NonCausalNormalization)
        );
    }

    #[test]
    fn bounded_stream_matches_batch_across_irregular_chunks() {
        let pcm = tone(997.0, 0.5, 16_000);
        let frontend = MelFrontend::new(MelConfig::streaming_parakeet(80)).unwrap();
        let batch = frontend
            .extract(AudioView::new(16_000, 1, &pcm).unwrap())
            .unwrap();
        let mut stream = frontend.streaming(1).unwrap();
        let mut streamed = Vec::new();
        let mut offset = 0;
        for size in [73, 511, 29, 1_003, 257, 2_111, 89] {
            if offset == pcm.len() {
                break;
            }
            let end = (offset + size).min(pcm.len());
            let chunk = AudioView::new(16_000, 1, &pcm[offset..end]).unwrap();
            streamed.extend(stream.push(chunk).unwrap().values);
            offset = end;
        }
        if offset < pcm.len() {
            streamed.extend(
                stream
                    .push(AudioView::new(16_000, 1, &pcm[offset..]).unwrap())
                    .unwrap()
                    .values,
            );
        }
        assert_eq!(streamed, batch.values);
        assert!(stream.retained_samples() < frontend.config().frame_len);
    }

    #[test]
    fn fractional_slaney_bank_keeps_128_bands_alive() {
        let pcm = tone(1_000.0, 0.2, 16_000);
        let frontend = MelFrontend::new(MelConfig::streaming_parakeet(128)).unwrap();
        let features = frontend
            .extract(AudioView::new(16_000, 1, &pcm).unwrap())
            .unwrap();
        for mel in 0..128 {
            assert!(
                (0..features.frames)
                    .any(|frame| features.values[frame * 128 + mel]
                        > frontend.config().log_guard.ln()),
                "dead mel filter {mel}"
            );
        }
    }
}
