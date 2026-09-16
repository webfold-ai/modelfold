//! Model-neutral audio task interfaces.

use super::{AudioBuffer, AudioView, TimeSpan};

/// One ASR segment aligned to source audio.
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptSegment {
    /// Recognized text.
    pub text: String,
    /// Optional source alignment.
    pub span: Option<TimeSpan>,
    /// Optional model confidence.
    pub score: Option<f32>,
}

/// Speech recognition result.
#[derive(Clone, Debug, PartialEq)]
pub struct Transcript {
    /// Complete normalized transcript.
    pub text: String,
    /// Ordered word, phrase, or utterance segments.
    pub segments: Vec<TranscriptSegment>,
}

/// Natural-language description of non-speech or mixed audio.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioCaption {
    /// Generated or retrieved description.
    pub text: String,
    /// Optional described interval.
    pub span: Option<TimeSpan>,
    /// Optional model confidence.
    pub score: Option<f32>,
}

/// One semantic class prediction.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioClass {
    /// Backend-defined class index.
    pub index: usize,
    /// Optional human-readable class name.
    pub label: Option<String>,
    /// Raw score or calibrated probability, as documented by the implementation.
    pub score: f32,
    /// Optional event interval; `None` denotes the whole clip.
    pub span: Option<TimeSpan>,
}

/// Comparable representation of an audio clip or interval.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioEmbedding {
    /// Source interval, or `None` for the whole clip.
    pub span: Option<TimeSpan>,
    /// Dense feature values.
    pub values: Vec<f32>,
}

/// One separated source.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioStem {
    /// Backend-defined source name such as `voice`, `drums`, or `speaker_0`.
    pub label: String,
    /// Reconstructed PCM for this source.
    pub audio: AudioBuffer,
}

/// Converts text to PCM. Generation cost is at least linear in output samples.
pub trait SpeechSynthesizer {
    /// Backend-specific failure type.
    type Error;

    /// Synthesizes speech, optionally conditioned by a speaker reference.
    fn synthesize(
        &self,
        text: &str,
        speaker: Option<AudioView<'_>>,
    ) -> Result<AudioBuffer, Self::Error>;
}

/// Converts speech audio to text.
pub trait SpeechRecognizer {
    /// Backend-specific failure type.
    type Error;

    /// Recognizes one audio clip.
    fn recognize(&self, audio: AudioView<'_>) -> Result<Transcript, Self::Error>;
}

/// Describes arbitrary acoustic content rather than transcribing words.
pub trait AudioCaptioner {
    /// Backend-specific failure type.
    type Error;

    /// Captions one audio clip.
    fn caption(&self, audio: AudioView<'_>) -> Result<Vec<AudioCaption>, Self::Error>;
}

/// Predicts semantic events, scenes, speakers, or other audio labels.
pub trait AudioClassifier {
    /// Backend-specific failure type.
    type Error;

    /// Classifies one audio clip.
    fn classify(&self, audio: AudioView<'_>) -> Result<Vec<AudioClass>, Self::Error>;
}

/// Produces comparable fixed-width representations.
pub trait AudioEmbedder {
    /// Backend-specific failure type.
    type Error;

    /// Embeds one audio clip.
    fn embed(&self, audio: AudioView<'_>) -> Result<AudioEmbedding, Self::Error>;
}

/// Removes noise, echo, reverberation, or other unwanted acoustic components.
pub trait AudioEnhancer {
    /// Backend-specific failure type.
    type Error;

    /// Enhances one audio clip while preserving its declared media geometry.
    fn enhance(&self, audio: AudioView<'_>) -> Result<AudioBuffer, Self::Error>;
}

/// Separates a mixture into named or anonymous source waveforms.
pub trait SourceSeparator {
    /// Backend-specific failure type.
    type Error;

    /// Separates one audio mixture.
    fn separate(&self, audio: AudioView<'_>) -> Result<Vec<AudioStem>, Self::Error>;
}
