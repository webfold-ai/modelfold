//! Fold-trained clip classification and fixed-width embeddings.

use super::model::{AudioClass, AudioClassifier, AudioEmbedder, AudioEmbedding};
use super::{AudioView, CavityError, CavityLift};
use crate::foldtrain::{one_hot, FoldTrainer, LinearHead};

/// Failure from a fold-native audio reader.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AudioFoldError {
    /// Feature extraction failed.
    Features(CavityError),
    /// Class index exceeded the configured class count.
    InvalidClass,
}

impl From<CavityError> for AudioFoldError {
    fn from(error: CavityError) -> Self {
        Self::Features(error)
    }
}

/// Streaming, mergeable normal-equation state for whole-clip audio classification.
pub struct AudioClassificationFold {
    lift: CavityLift,
    classes: usize,
    trainer: FoldTrainer,
}

impl AudioClassificationFold {
    /// Creates an empty classifier fold with bounded state in the number of training clips.
    #[must_use]
    pub fn new(lift: CavityLift, classes: usize, ridge: f64) -> Self {
        assert!(
            classes > 1,
            "audio classification needs at least two classes"
        );
        Self {
            lift,
            classes,
            trainer: FoldTrainer::new(lift.pooled_width(), classes, ridge, true),
        }
    }

    /// Number of clips currently folded into the state.
    #[must_use]
    pub fn count(&self) -> i64 {
        self.trainer.count()
    }

    /// Adds one labelled clip to the order-free fold.
    pub fn fold(&mut self, audio: AudioView<'_>, class: usize) -> Result<(), AudioFoldError> {
        self.accumulate(audio, class, false)
    }

    /// Exactly removes one previously folded clip, up to floating-point roundoff.
    pub fn unfold(&mut self, audio: AudioView<'_>, class: usize) -> Result<(), AudioFoldError> {
        self.accumulate(audio, class, true)
    }

    fn accumulate(
        &mut self,
        audio: AudioView<'_>,
        class: usize,
        remove: bool,
    ) -> Result<(), AudioFoldError> {
        if class >= self.classes {
            return Err(AudioFoldError::InvalidClass);
        }
        let features = self.lift.pool(audio)?;
        let target = one_hot(&[class], self.classes);
        if remove {
            self.trainer.unfold(&features, &target, 1);
        } else {
            self.trainer.fold(&features, &target, 1);
        }
        Ok(())
    }

    /// Adds another independently accumulated shard.
    pub fn merge(&mut self, other: &Self) {
        assert_eq!(self.lift, other.lift, "audio lift mismatch");
        assert_eq!(self.classes, other.classes, "audio class-count mismatch");
        self.trainer.merge(&other.trainer);
    }

    /// Solves the unique ridge readout and freezes a reader.
    #[must_use]
    pub fn reader(&self) -> AudioClassificationReader {
        AudioClassificationReader {
            lift: self.lift,
            head: self.trainer.solve(None),
        }
    }
}

/// Frozen cavity embedding and ridge classification reader.
pub struct AudioClassificationReader {
    lift: CavityLift,
    head: LinearHead,
}

impl AudioClassificationReader {
    fn features(&self, audio: AudioView<'_>) -> Result<Vec<f32>, AudioFoldError> {
        Ok(self.lift.pool(audio)?)
    }

    /// Returns raw class scores in configured class order.
    pub fn scores(&self, audio: AudioView<'_>) -> Result<Vec<f32>, AudioFoldError> {
        Ok(self
            .head
            .predict(&self.features(audio)?, 1)
            .into_iter()
            .map(|score| score as f32)
            .collect())
    }
}

impl AudioClassifier for AudioClassificationReader {
    type Error = AudioFoldError;

    fn classify(&self, audio: AudioView<'_>) -> Result<Vec<AudioClass>, Self::Error> {
        let scores = self.scores(audio)?;
        let (index, &score) = scores
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .expect("classifier has at least two classes");
        Ok(vec![AudioClass {
            index,
            label: None,
            score,
            span: None,
        }])
    }
}

impl AudioEmbedder for AudioClassificationReader {
    type Error = AudioFoldError;

    fn embed(&self, audio: AudioView<'_>) -> Result<AudioEmbedding, Self::Error> {
        let mut values = self.features(audio)?;
        let norm = values
            .iter()
            .map(|&value| f64::from(value) * f64::from(value))
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            for value in &mut values {
                *value = (f64::from(*value) / norm) as f32;
            }
        }
        Ok(AudioEmbedding { span: None, values })
    }
}

#[cfg(test)]
mod tests {
    use super::AudioClassificationFold;
    use crate::audio::model::{AudioClassifier, AudioEmbedder};
    use crate::audio::{AudioView, CavityConfig, CavityLift};
    use crate::media::mel::tone;

    fn clip(frequency: f64, phase_frequency: f64) -> Vec<f32> {
        let mut audio = tone(frequency, 0.2, 16_000);
        let phase = tone(phase_frequency, 0.2, 16_000);
        for (sample, overtone) in audio.iter_mut().zip(phase) {
            *sample += 0.15 * overtone;
        }
        audio
    }

    #[test]
    fn fold_classifies_separated_synthetic_resonances() {
        let lift = CavityLift::new(16_000, CavityConfig::default()).unwrap();
        let mut fold = AudioClassificationFold::new(lift, 2, 1.0e-3);
        let low_a = clip(210.0, 420.0);
        let low_b = clip(250.0, 500.0);
        let high_a = clip(1_500.0, 3_000.0);
        let high_b = clip(1_800.0, 3_600.0);
        fold.fold(AudioView::new(16_000, 1, &low_a).unwrap(), 0)
            .unwrap();
        fold.fold(AudioView::new(16_000, 1, &low_b).unwrap(), 0)
            .unwrap();
        fold.fold(AudioView::new(16_000, 1, &high_a).unwrap(), 1)
            .unwrap();
        fold.fold(AudioView::new(16_000, 1, &high_b).unwrap(), 1)
            .unwrap();
        let reader = fold.reader();
        let low = clip(230.0, 460.0);
        let high = clip(1_650.0, 3_300.0);
        assert_eq!(
            reader
                .classify(AudioView::new(16_000, 1, &low).unwrap())
                .unwrap()[0]
                .index,
            0
        );
        assert_eq!(
            reader
                .classify(AudioView::new(16_000, 1, &high).unwrap())
                .unwrap()[0]
                .index,
            1
        );
        let embedding = reader
            .embed(AudioView::new(16_000, 1, &low).unwrap())
            .unwrap();
        let norm = embedding
            .values
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn fold_unfold_restores_count_and_shards_merge() {
        let lift = CavityLift::new(16_000, CavityConfig::default()).unwrap();
        let audio = clip(440.0, 880.0);
        let view = AudioView::new(16_000, 1, &audio).unwrap();
        let mut left = AudioClassificationFold::new(lift, 2, 1.0e-3);
        let mut right = AudioClassificationFold::new(lift, 2, 1.0e-3);
        left.fold(view, 0).unwrap();
        left.unfold(view, 0).unwrap();
        assert_eq!(left.count(), 0);
        right.fold(view, 1).unwrap();
        left.merge(&right);
        assert_eq!(left.count(), 1);
    }
}
