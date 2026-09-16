//! LPC source/filter features for fixed-state audio folds.

use super::AudioView;

/// Configuration for the all-pole cavity lift.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CavityConfig {
    /// Analysis frame length in samples.
    pub frame_len: usize,
    /// Distance between adjacent frame starts in samples.
    pub hop_len: usize,
    /// Number of linear-prediction coefficients.
    pub order: usize,
    /// Positive diagonal regularizer for silent or nearly singular frames.
    pub ridge: f64,
}

impl Default for CavityConfig {
    fn default() -> Self {
        Self {
            frame_len: 400,
            hop_len: 160,
            order: 12,
            ridge: 1.0e-6,
        }
    }
}

impl CavityConfig {
    /// Number of values produced per analysis frame: coefficients, log residual energy, and log
    /// frame energy.
    #[must_use]
    pub fn width(self) -> usize {
        self.order + 2
    }

    /// Validates frame geometry and numerical regularization.
    pub fn validate(self) -> Result<(), CavityError> {
        if self.frame_len == 0 || self.hop_len == 0 {
            return Err(CavityError::ZeroGeometry);
        }
        if self.order == 0 || self.order >= self.frame_len {
            return Err(CavityError::InvalidOrder);
        }
        if !self.ridge.is_finite() || self.ridge <= 0.0 {
            return Err(CavityError::InvalidRidge);
        }
        Ok(())
    }
}

/// Why cavity feature extraction failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CavityError {
    /// Frame and hop lengths must both be nonzero.
    ZeroGeometry,
    /// LPC order must be in `1..frame_len`.
    InvalidOrder,
    /// Ridge must be finite and positive.
    InvalidRidge,
    /// The clip rate differs from the lift's declared rate.
    SampleRateMismatch {
        /// Rate required by the lift.
        expected: u32,
        /// Rate supplied by the clip.
        actual: u32,
    },
    /// The clip is shorter than one analysis frame.
    AudioTooShort,
}

/// Row-major fixed-width feature frames.
#[derive(Clone, Debug, PartialEq)]
pub struct FeatureFrames {
    /// Number of temporal rows.
    pub frames: usize,
    /// Number of values per row.
    pub width: usize,
    /// Row-major feature values.
    pub values: Vec<f32>,
}

impl FeatureFrames {
    /// Pools an arbitrary number of rows to per-feature mean and standard deviation.
    /// The output width is `2 * self.width` and is independent of clip duration.
    #[must_use]
    pub fn mean_std(&self) -> Vec<f32> {
        let mut pooled = vec![0.0_f32; self.width * 2];
        if self.frames == 0 {
            return pooled;
        }
        for row in self.values.chunks_exact(self.width) {
            for (index, &value) in row.iter().enumerate() {
                pooled[index] += value;
            }
        }
        for value in &mut pooled[..self.width] {
            *value /= self.frames as f32;
        }
        for row in self.values.chunks_exact(self.width) {
            for (index, &value) in row.iter().enumerate() {
                let delta = value - pooled[index];
                pooled[self.width + index] += delta * delta;
            }
        }
        for value in &mut pooled[self.width..] {
            *value = (*value / self.frames as f32).sqrt();
        }
        pooled
    }
}

/// A deterministic fixed-geometry LPC frontend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CavityLift {
    sample_rate: u32,
    config: CavityConfig,
}

impl CavityLift {
    /// Creates a lift for one sample rate.
    pub fn new(sample_rate: u32, config: CavityConfig) -> Result<Self, CavityError> {
        config.validate()?;
        if sample_rate == 0 {
            return Err(CavityError::SampleRateMismatch {
                expected: 1,
                actual: 0,
            });
        }
        Ok(Self {
            sample_rate,
            config,
        })
    }

    /// Declared source sample rate.
    #[must_use]
    pub fn sample_rate(self) -> u32 {
        self.sample_rate
    }

    /// Analysis configuration.
    #[must_use]
    pub fn config(self) -> CavityConfig {
        self.config
    }

    /// Fixed pooled output width used by fold-trained clip readers.
    #[must_use]
    pub fn pooled_width(self) -> usize {
        self.config.width() * 2
    }

    /// Extracts LPC coefficients plus log residual and frame energies.
    ///
    /// Work is `O(frames * frame_len * order)` and memory is the returned feature matrix plus one
    /// reusable frame buffer. Use [`pool`](Self::pool) for bounded fold ingestion.
    pub fn transform(self, audio: AudioView<'_>) -> Result<FeatureFrames, CavityError> {
        let frames = self.frame_count(audio)?;
        let width = self.config.width();
        let mut values = Vec::with_capacity(frames * width);
        self.for_each_frame(audio, frames, |frame| values.extend_from_slice(frame));
        Ok(FeatureFrames {
            frames,
            width,
            values,
        })
    }

    /// Pools frames online to per-feature mean and standard deviation.
    ///
    /// Auxiliary memory is `O(frame_len + feature_width)`, independent of clip duration.
    pub fn pool(self, audio: AudioView<'_>) -> Result<Vec<f32>, CavityError> {
        let frames = self.frame_count(audio)?;
        let width = self.config.width();
        let mut mean = vec![0.0_f64; width];
        let mut m2 = vec![0.0_f64; width];
        let mut count = 0_u64;
        self.for_each_frame(audio, frames, |frame| {
            count += 1;
            for (index, &value) in frame.iter().enumerate() {
                let value = f64::from(value);
                let delta = value - mean[index];
                mean[index] += delta / count as f64;
                m2[index] += delta * (value - mean[index]);
            }
        });
        let mut pooled = Vec::with_capacity(width * 2);
        pooled.extend(mean.iter().map(|&value| value as f32));
        pooled.extend(m2.iter().map(|&value| (value / count as f64).sqrt() as f32));
        Ok(pooled)
    }

    fn frame_count(self, audio: AudioView<'_>) -> Result<usize, CavityError> {
        if audio.sample_rate != self.sample_rate {
            return Err(CavityError::SampleRateMismatch {
                expected: self.sample_rate,
                actual: audio.sample_rate,
            });
        }
        if audio.frames() < self.config.frame_len {
            return Err(CavityError::AudioTooShort);
        }
        Ok(1 + (audio.frames() - self.config.frame_len) / self.config.hop_len)
    }

    fn for_each_frame(self, audio: AudioView<'_>, frames: usize, mut consume: impl FnMut(&[f32])) {
        let channels = usize::from(audio.channels);
        let denominator = (self.config.frame_len - 1) as f64;
        let mut windowed = vec![0.0_f64; self.config.frame_len];
        let mut features = vec![0.0_f32; self.config.width()];
        for frame_index in 0..frames {
            let start = frame_index * self.config.hop_len;
            for (index, value) in windowed.iter_mut().enumerate() {
                let sample_start = (start + index) * channels;
                let mono = audio.samples[sample_start..sample_start + channels]
                    .iter()
                    .copied()
                    .sum::<f32>()
                    / channels as f32;
                let window =
                    0.5 - 0.5 * (2.0 * std::f64::consts::PI * index as f64 / denominator).cos();
                *value = f64::from(mono) * window;
            }
            let (coefficients, residual, energy) = lpc(&windowed, self.config);
            for (feature, coefficient) in features.iter_mut().zip(coefficients) {
                *feature = coefficient as f32;
            }
            features[self.config.order] = residual.max(1.0e-20).ln() as f32;
            features[self.config.order + 1] = energy.max(1.0e-20).ln() as f32;
            consume(&features);
        }
    }
}

fn lpc(frame: &[f64], config: CavityConfig) -> (Vec<f64>, f64, f64) {
    let mut autocorrelation = vec![0.0_f64; config.order + 1];
    for lag in 0..=config.order {
        autocorrelation[lag] = frame[lag..]
            .iter()
            .zip(&frame[..frame.len() - lag])
            .map(|(&right, &left)| right * left)
            .sum();
    }
    let energy = autocorrelation[0] / frame.len() as f64;
    autocorrelation[0] += config.ridge * (autocorrelation[0].abs() + 1.0);

    let mut coefficients = vec![0.0_f64; config.order];
    let mut error = autocorrelation[0];
    for order in 0..config.order {
        let mut numerator = autocorrelation[order + 1];
        for index in 0..order {
            numerator -= coefficients[index] * autocorrelation[order - index];
        }
        let reflection = (numerator / error.max(1.0e-20)).clamp(-0.999_999, 0.999_999);
        let previous = coefficients.clone();
        coefficients[order] = reflection;
        for index in 0..order {
            coefficients[index] = previous[index] - reflection * previous[order - index - 1];
        }
        error *= 1.0 - reflection * reflection;
    }
    (coefficients, error / frame.len() as f64, energy)
}

#[cfg(test)]
mod tests {
    use super::{CavityConfig, CavityLift};
    use crate::audio::AudioView;
    use crate::media::mel::tone;

    #[test]
    fn cavity_features_are_fixed_width_and_finite() {
        let pcm = tone(440.0, 0.2, 16_000);
        let audio = AudioView::new(16_000, 1, &pcm).unwrap();
        let lift = CavityLift::new(16_000, CavityConfig::default()).unwrap();
        let features = lift.transform(audio).unwrap();
        assert_eq!(features.width, 14);
        assert_eq!(features.values.len(), features.frames * features.width);
        assert!(features.values.iter().all(|value| value.is_finite()));
        assert_eq!(features.mean_std().len(), lift.pooled_width());
        let pooled = lift.pool(audio).unwrap();
        for (streamed, materialized) in pooled.iter().zip(features.mean_std()) {
            assert!((streamed - materialized).abs() < 1.0e-5);
        }
    }

    #[test]
    fn cavity_distinguishes_different_resonances() {
        let low = tone(220.0, 0.2, 16_000);
        let high = tone(1_760.0, 0.2, 16_000);
        let lift = CavityLift::new(16_000, CavityConfig::default()).unwrap();
        let low = lift
            .transform(AudioView::new(16_000, 1, &low).unwrap())
            .unwrap()
            .mean_std();
        let high = lift
            .transform(AudioView::new(16_000, 1, &high).unwrap())
            .unwrap()
            .mean_std();
        let distance: f32 = low.iter().zip(high).map(|(a, b)| (a - b).abs()).sum();
        assert!(distance > 0.1, "different resonances collapsed: {distance}");
    }
}
