//! Audio models on the fold substrate.
//!
//! The module separates three concerns:
//! - [`AudioView`] is the canonical borrowed PCM boundary. Codecs and microphones live outside
//!   `modelfold` and provide interleaved `f32` samples here.
//! - [`CavityLift`] turns arbitrary-length waveforms into fixed-width source/filter features.
//! - [`AudioClassificationFold`] accumulates those features into the same closed-form,
//!   shard-mergeable, exactly unfoldable normal equations used by other model domains.
//!
//! TTS, ASR, captioning, enhancement, and separation are task contracts in [`model`]. A trait is
//! not a claim that a production-quality model ships in this module; implementations must report
//! their own quality and complexity. PCM traversal and waveform generation are necessarily linear
//! in the number of input or output samples. The fold state is bounded in dataset length once the
//! feature width and class count are fixed.

pub mod asr_tool;
pub mod aubio_bridge;
pub mod cavity;
pub mod classify;
pub mod diarize;
pub mod frontend;
pub mod media;
pub mod model;
pub mod music;
pub mod whisper;

pub use asr_tool::{AsrError, FrameRead, LexiconAsr};
pub use cavity::{CavityConfig, CavityError, CavityLift, FeatureFrames};
pub use classify::{AudioClassificationFold, AudioClassificationReader, AudioFoldError};
pub use diarize::{diarize, DiarizeConfig, DiarizeError, SpeakerTurn};
pub use frontend::{MelConfig, MelError, MelFrontend, MelNormalization, MelScale, StreamingMel};
pub use media::{AudioBuffer, AudioView, AudioViewError, TimeSpan};
pub use model::{
    AudioCaption, AudioCaptioner, AudioClass, AudioClassifier, AudioEmbedder, AudioEmbedding,
    AudioEnhancer, AudioStem, SourceSeparator, SpeechRecognizer, SpeechSynthesizer, Transcript,
    TranscriptSegment,
};
pub use whisper::{FoldAsrError, FoldAsrRecognizer, WhisperError, WhisperRecognizer};

/// Existing legacy log-mel frontend, available through the audio domain without breaking its
/// original `modelfold::media::mel` path.
pub use crate::media::mel;
/// Existing CTC alignment primitives, available through the audio domain without breaking their
/// original `modelfold::text::ctc` path.
pub use crate::text::ctc;

/// Collapses frame-level CTC token predictions, removing blanks and adjacent repeats.
///
/// This operation is `O(frames)` and allocates at most one token per frame.
#[must_use]
pub fn ctc_greedy_collapse(tokens: &[usize], blank: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut previous = blank;
    for &token in tokens {
        if token != blank && token != previous {
            out.push(token);
        }
        previous = token;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::ctc_greedy_collapse;

    #[test]
    fn ctc_collapse_preserves_repeats_separated_by_blank() {
        assert_eq!(ctc_greedy_collapse(&[0, 2, 2, 0, 2, 3, 3, 0], 0), [2, 2, 3]);
    }
}
