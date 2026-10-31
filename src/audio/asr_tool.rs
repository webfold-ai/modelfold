//! `asr_tool` — the fold-native ASR recognizer tool.
//!
//! Wires the existing [`MelFrontend`] (Parakeet profile) and CTC greedy collapse
//! ([`super::ctc_greedy_collapse`]) behind the [`SpeechRecognizer`] trait, so an agent
//! can call `asr.transcribe(audio)` and get a `Transcript` back. The character read is
//! pluggable: anything mapping a mel frame to a vocab index can sit on the front.
//!
//! At v0 the read is a closure the caller supplies. A real fold-trained ridge read
//! would replace that closure with one trained on `(frame, char)` pairs through
//! [`crate::foldtrain`] — same closed-form one-pass shape, no backprop.
//!
//! ```ignore
//! use modelfold::audio::{asr_tool::LexiconAsr, frontend::MelConfig, model::AudioView};
//!
//! let asr = LexiconAsr::new_parakeet(
//!     16_000, 80,
//!     "abcdefghijklmnopqrstuvwxyz ".chars().collect(),
//!     |frame| {
//!         // energy peak → char; a real fold reads via ridge
//!         let mut best = 0usize;
//!         let mut best_v = f32::NEG_INFINITY;
//!         for (i, &v) in frame.iter().enumerate() {
//!             if v > best_v { best_v = v; best = i.min(asr.vocab_len() - 1); }
//!         }
//!         best
//!     },
//! );
//! let transcript = asr.recognize(audio)?;
//! ```
//!
//! ## Why a closure and not a fold-trained head at v0
//!
//! The fold-native character head needs `(mel_frame, char)` pairs — those require a
//! labelled ASR corpus, and the AsrFold example ([`examples/asr_fold.rs`]) measures
//! this exact pipeline on real LibriSpeech. v0 ships the recognizer shape so the
//! agent surface compiles; v1 wires the head the AsrFold example already measures.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use super::ctc_greedy_collapse;
use super::frontend::{MelConfig, MelFrontend};
use super::media::{AudioBuffer, AudioView, AudioViewError, TimeSpan};
use super::model::{SpeechRecognizer, Transcript, TranscriptSegment};

/// Mel-frame → vocab-index reader. Anything mapping a single mel frame (already
/// pooled to a fixed-width row) to a vocab id can sit on this seat.
pub type FrameRead = Box<dyn Fn(&[f32]) -> usize + Send + Sync>;

#[derive(Debug)]
pub enum AsrError {
    Audio(AudioViewError),
    Mel(String),
}

impl std::fmt::Display for AsrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AsrError::Audio(e) => write!(f, "audio view error: {e:?}"),
            AsrError::Mel(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for AsrError {}

impl From<AudioViewError> for AsrError {
    fn from(e: AudioViewError) -> Self {
        AsrError::Audio(e)
    }
}

/// Lexicon-based ASR: mel frontend + closure read + CTC collapse. Fold-native,
/// closed-form, no backprop. The read closure is the only place a real fold-trained
/// ridge head would slot in.
pub struct LexiconAsr {
    frontend: MelFrontend,
    pub vocab: Vec<char>,
    pub blank: usize,
    pub read: FrameRead,
}

impl LexiconAsr {
    /// Construct a Parakeet-profile recognizer with a custom frame read.
    ///
    /// The Parakeet profile is locked to 16 kHz (`MelConfig::parakeet`'s contract).
    /// For a non-Parakeet profile, call [`Self::new`] with a custom `MelConfig`.
    pub fn new_parakeet<F>(n_mels: usize, vocab: Vec<char>, read: F) -> Result<Self, AsrError>
    where
        F: Fn(&[f32]) -> usize + Send + Sync + 'static,
    {
        let cfg = MelConfig::parakeet(n_mels);
        cfg.validate()
            .map_err(|e| AsrError::Mel(format!("{e:?}")))?;
        let frontend = MelFrontend::new(cfg).map_err(|e| AsrError::Mel(format!("{e:?}")))?;
        Ok(Self {
            frontend,
            vocab,
            blank: 0,
            read: Box::new(read),
        })
    }

    /// Total vocab size, including the blank.
    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    /// Number of mel bins per frame.
    pub fn n_mels(&self) -> usize {
        self.frontend.config().n_mels
    }

    /// Run the frontend over `audio` and return one mel frame per hop. Used both by
    /// `recognize` and by the demo so the same frames feed diarization.
    pub fn mel_frames(&self, audio: AudioView<'_>) -> Result<Vec<Vec<f32>>, AsrError> {
        let mono = audio.mono();
        let owned = AudioBuffer {
            channels: 1,
            sample_rate: audio.sample_rate,
            samples: mono,
        };
        let view = owned.view()?;
        let frames = self
            .frontend
            .extract(view)
            .map_err(|e| AsrError::Mel(format!("{e:?}")))?;
        Ok(frames
            .values
            .chunks_exact(frames.width)
            .map(|row| row.to_vec())
            .collect())
    }

    /// Greedy CTC decode: per-frame argmax via the closure, blanks and repeats collapsed.
    pub fn greedy_decode(&self, frames: &[Vec<f32>]) -> Vec<usize> {
        let mut ids = Vec::with_capacity(frames.len());
        for frame in frames {
            ids.push((self.read)(frame));
        }
        ctc_greedy_collapse(&ids, self.blank)
    }

    /// Decode frames and turn the resulting vocab ids back into text. One segment per
    /// contiguous run of non-blank frames; the simplest possible segmentation.
    pub fn frames_to_transcript(&self, frames: &[Vec<f32>], hop_seconds: f32) -> Transcript {
        let ids = self.greedy_decode(frames);
        let mut text = String::new();
        for &i in &ids {
            if i != self.blank && i < self.vocab.len() {
                text.push(self.vocab[i]);
            }
        }
        // One segment for the whole clip. A real aligner would split on silence; v0 is the
        // shape, not the alignment — diarization supplies the speaker turns.
        let span = if frames.is_empty() {
            None
        } else {
            let sample_rate = self.frontend.config().sample_rate;
            let end =
                (hop_seconds as f64 * frames.len() as f64 * sample_rate as f64).round() as u64;
            Some(TimeSpan {
                start: 0,
                end,
                sample_rate,
            })
        };
        Transcript {
            text: text.clone(),
            segments: vec![TranscriptSegment {
                text,
                span,
                score: None,
            }],
        }
    }
}

impl SpeechRecognizer for LexiconAsr {
    type Error = AsrError;

    fn recognize(&self, audio: AudioView<'_>) -> Result<Transcript, AsrError> {
        let frames = self.mel_frames(audio)?;
        let hop_seconds =
            self.frontend.config().hop_len as f32 / self.frontend.config().sample_rate as f32;
        Ok(self.frames_to_transcript(&frames, hop_seconds))
    }
}

#[cfg(test)]
mod tests {
    // SYNTHETIC (VERF-6): wiring checks with closure-stub reads on synthetic tones, not WER
    // results. The fold-trained ridge head (v1) is the rung that earns a real-data WER gate.
    use super::*;
    use crate::audio::media::AudioBuffer;

    fn silence(duration_s: f32, sr: u32) -> AudioBuffer {
        let n = (duration_s * sr as f32) as usize;
        AudioBuffer {
            channels: 1,
            sample_rate: sr,
            samples: vec![0.0; n],
        }
    }

    fn tone(duration_s: f32, sr: u32, freq: f32, amp: f32) -> AudioBuffer {
        let n = (duration_s * sr as f32) as usize;
        let samples = (0..n)
            .map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / sr as f32).sin())
            .collect();
        AudioBuffer {
            channels: 1,
            sample_rate: sr,
            samples,
        }
    }

    fn vocab() -> Vec<char> {
        " abcdefghijklmnopqrstuvwxyz".chars().collect()
    }

    fn closed_vocab_asr() -> LexiconAsr {
        // A "closed-vocabulary" closure: every mel frame becomes blank. This is the
        // cleanest unit-test fixture: blank frames collapse to an empty transcript,
        // and the recognizer shape is exercised end-to-end.
        LexiconAsr::new_parakeet(80, vocab(), |_| 0).unwrap()
    }

    #[test]
    fn recognizer_runs_on_silence() {
        let asr = closed_vocab_asr();
        let buf = silence(0.5, 16_000);
        let view = buf.view().unwrap();
        let transcript = asr.recognize(view).unwrap();
        // All-blank frames collapse to no text, but the segment survives.
        assert_eq!(transcript.text, "");
        assert_eq!(transcript.segments.len(), 1);
    }

    #[test]
    fn recognizer_emits_char_when_read_picks_one() {
        // Force the read to emit the 'a' token (id=1) for every frame.
        let asr = LexiconAsr::new_parakeet(80, vocab(), |_| 1).unwrap();
        let buf = tone(0.5, 16_000, 440.0, 0.2);
        let view = buf.view().unwrap();
        let transcript = asr.recognize(view).unwrap();
        // One 'a' after CTC collapse (repeats dropped, blank is 0 not 1).
        assert_eq!(transcript.text, "a");
    }

    #[test]
    fn greedy_decode_collapses_repeats_separated_by_blank() {
        // The read closure reports which vocab index is most active in each frame.
        let vocab: Vec<char> = " abc".chars().collect(); // blank=0, 'a'=1, 'b'=2
        let asr = LexiconAsr::new_parakeet(80, vocab, |frame| {
            // Map the highest-energy bin to a vocab index. Bins 1, 2, 3 are
            // sized to each call below.
            let argmax = frame
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0);
            argmax.min(2)
        })
        .unwrap();
        let n = asr.n_mels();
        let mut frames = Vec::new();
        // 3 'a' frames (argmax=1), 1 blank (argmax=0), 2 'b' frames (argmax=2),
        // 1 blank (argmax=0), 1 'a' frame (argmax=1).
        for &argmax in &[1usize, 1, 1, 0, 2, 2, 0, 1] {
            let mut f = vec![0.0f32; n];
            f[argmax.min(n - 1)] = 1.0;
            frames.push(f);
        }
        let ids = asr.greedy_decode(&frames);
        assert_eq!(ids, vec![1, 2, 1]);
    }

    #[test]
    fn ctc_collapses_all_blank_to_empty() {
        let vocab: Vec<char> = " abc".chars().collect();
        let asr = LexiconAsr::new_parakeet(80, vocab, |_| 0).unwrap();
        let n = asr.n_mels();
        let frames: Vec<Vec<f32>> = (0..20).map(|_| vec![0.0; n]).collect();
        let ids = asr.greedy_decode(&frames);
        assert!(ids.is_empty());
    }
}
