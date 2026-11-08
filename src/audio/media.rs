//! Typed PCM media and temporal geometry.

/// A validated borrowed view of interleaved, normalized PCM samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioView<'a> {
    /// Samples per second for each channel.
    pub sample_rate: u32,
    /// Number of interleaved channels in each sample frame.
    pub channels: u16,
    /// Interleaved PCM samples. Values need not be clipped, but must be finite.
    pub samples: &'a [f32],
}

impl<'a> AudioView<'a> {
    /// Constructs and validates an interleaved PCM view.
    pub fn new(
        sample_rate: u32,
        channels: u16,
        samples: &'a [f32],
    ) -> Result<Self, AudioViewError> {
        let audio = Self {
            sample_rate,
            channels,
            samples,
        };
        audio.validate()?;
        Ok(audio)
    }

    /// Validates rate, channel layout, sample count, and numeric values.
    pub fn validate(&self) -> Result<(), AudioViewError> {
        if self.sample_rate == 0 {
            return Err(AudioViewError::ZeroSampleRate);
        }
        if self.channels == 0 {
            return Err(AudioViewError::ZeroChannels);
        }
        if self.samples.is_empty() {
            return Err(AudioViewError::EmptyAudio);
        }
        if !self
            .samples
            .len()
            .is_multiple_of(usize::from(self.channels))
        {
            return Err(AudioViewError::IncompleteFrame {
                samples: self.samples.len(),
                channels: self.channels,
            });
        }
        if self.samples.iter().any(|sample| !sample.is_finite()) {
            return Err(AudioViewError::NonFiniteSample);
        }
        Ok(())
    }

    /// Number of multi-channel sample frames.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels)
    }

    /// Duration in seconds.
    #[must_use]
    pub fn duration_seconds(&self) -> f64 {
        self.frames() as f64 / f64::from(self.sample_rate)
    }

    /// Downmixes all channels by arithmetic mean.
    #[must_use]
    pub fn mono(&self) -> Vec<f32> {
        let channels = usize::from(self.channels);
        self.samples
            .chunks_exact(channels)
            .map(|frame| frame.iter().copied().sum::<f32>() / channels as f32)
            .collect()
    }
}

/// Why a borrowed PCM view is invalid.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AudioViewError {
    /// Sample rate must be nonzero.
    ZeroSampleRate,
    /// At least one channel is required.
    ZeroChannels,
    /// At least one complete sample frame is required.
    EmptyAudio,
    /// Interleaved storage does not contain a whole number of channel frames.
    IncompleteFrame {
        /// Supplied scalar sample count.
        samples: usize,
        /// Declared channel count.
        channels: u16,
    },
    /// At least one PCM value is NaN or infinite.
    NonFiniteSample,
}

/// Owned interleaved PCM returned by synthesis, enhancement, or separation.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioBuffer {
    /// Samples per second for each channel.
    pub sample_rate: u32,
    /// Number of interleaved channels.
    pub channels: u16,
    /// Interleaved finite PCM values.
    pub samples: Vec<f32>,
}

impl AudioBuffer {
    /// Borrows this buffer through the validated model boundary.
    pub fn view(&self) -> Result<AudioView<'_>, AudioViewError> {
        AudioView::new(self.sample_rate, self.channels, &self.samples)
    }
}

/// Half-open temporal interval measured in sample frames at a declared rate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TimeSpan {
    /// First included sample frame.
    pub start: u64,
    /// First excluded sample frame.
    pub end: u64,
    /// Rate used by `start` and `end`.
    pub sample_rate: u32,
}

impl TimeSpan {
    /// Duration in seconds, or zero for an invalid/reversed interval.
    #[must_use]
    pub fn duration_seconds(self) -> f64 {
        self.end.saturating_sub(self.start) as f64 / f64::from(self.sample_rate.max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::{AudioView, AudioViewError};

    #[test]
    fn validates_interleaved_pcm_and_downmixes() {
        let audio = AudioView::new(16_000, 2, &[1.0, -1.0, 0.5, 0.25]).unwrap();
        assert_eq!(audio.frames(), 2);
        assert_eq!(audio.mono(), [0.0, 0.375]);
        assert_eq!(audio.duration_seconds(), 2.0 / 16_000.0);
    }

    #[test]
    fn rejects_malformed_or_nonfinite_pcm() {
        assert_eq!(
            AudioView::new(16_000, 2, &[0.0]),
            Err(AudioViewError::IncompleteFrame {
                samples: 1,
                channels: 2,
            })
        );
        assert_eq!(
            AudioView::new(16_000, 1, &[f32::NAN]),
            Err(AudioViewError::NonFiniteSample)
        );
    }
}
