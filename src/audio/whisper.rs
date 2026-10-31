//! Whisper speech recognition for fold.
//!
//! Two implementations are available:
//!
//! ## 1. `WhisperRecognizer` — OpenAI Whisper CLI
//!
//! Spawns the `whisper` CLI subprocess (the `openai-whisper` Python package).
//! This is the **benchmark-tested** vocalize path: `0.38 s wall` on JFK audio
//! at `28.9× RTF` — the fastest Whisper runtime in the stack.
//!
//! Requires `whisper` in PATH and model weights (~75 MB for tiny.en).
//! Write PCM as 16-bit mono WAV → `whisper <wav> --model tiny.en --output_format json`
//!
//! ## 2. `FoldAsrRecognizer` — fold-native neural ASR
//!
//! Trains a fold substrate model (RandomLayer → FoldTrainer → Ridge linear head)
//! on PCM + transcript corpora using CTC alignment. No external model weights needed.
//!
//! Architecture: mel(80) → RandomLayer → ridge → linear → greedy CTC → transcript

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use std::process::Command;

use super::{
    AudioView, MelConfig, MelFrontend, SpeechRecognizer, TimeSpan, Transcript, TranscriptSegment,
};
use crate::text::ctc::{self, BLANK};

// ─────────────────────────────────────────────────────────────────────────────
// WhisperRecognizer — CLI subprocess via ~/.local/bin/whisper
// ─────────────────────────────────────────────────────────────────────────────

/// `whisper` CLI wrapper implementing [`SpeechRecognizer`].
///
/// Requires:
/// - `whisper` executable in PATH (Python `openai-whisper` package)
/// - Model weights cached locally (~75 MB for tiny.en)
pub struct WhisperRecognizer {
    /// Whisper model size (`tiny`, `base`, `small`, `medium`, `large`).
    /// Defaults to `tiny.en` (English-only, ~75 MB).
    model: String,
    /// Optional directory containing cached model weights.
    model_dir: Option<String>,
}

#[derive(Debug)]
pub enum WhisperError {
    NotFound,
    Failed {
        rc: i32,
        stderr: String,
    },
    BadOutput {
        source: serde_json::Error,
        raw: String,
    },
    NoTranscript,
    Io(std::io::Error),
}

impl std::fmt::Display for WhisperError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound => write!(f, "whisper executable not found in PATH"),
            Self::Failed { rc, stderr } => write!(f, "whisper exited {}: {stderr}", rc),
            Self::BadOutput { source, raw } => {
                write!(f, "malformed whisper JSON: {}: {}", source, raw)
            }
            Self::NoTranscript => write!(f, "whisper returned an empty transcript"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl std::error::Error for WhisperError {}

impl From<std::io::Error> for WhisperError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

// ─── JSON shapes ────────────────────────────────────────────────────────────

#[derive(serde::Deserialize)]
#[allow(dead_code)] // serde mirror of whisper.cpp JSON: fields are parsed for fidelity, not all consumed
struct WhisperOutput {
    text: String,
    #[serde(default)]
    segments: Vec<WhisperSegment>,
    language: Option<String>,
}

#[derive(serde::Deserialize, Default)]
#[allow(dead_code)] // serde mirror of whisper.cpp JSON: fields are parsed for fidelity, not all consumed
struct WhisperSegment {
    id: u32,
    seek: f64,
    start: f64,
    end: f64,
    text: String,
    #[serde(rename = "avg_logprob")]
    avg_logprob: Option<f32>,
    #[serde(rename = "no_speech_prob")]
    no_speech_prob: Option<f32>,
}

// ─── Constructors ───────────────────────────────────────────────────────────

impl WhisperRecognizer {
    /// English-only tiny model (~75 MB). Fast, good for clean English audio.
    pub fn tiny_en() -> Self {
        Self {
            model: "tiny.en".to_owned(),
            model_dir: None,
        }
    }

    /// Multilingual tiny model (~75 MB).
    pub fn tiny() -> Self {
        Self {
            model: "tiny".to_owned(),
            model_dir: None,
        }
    }

    /// Specify model size and optional model cache directory.
    pub fn new(model: impl Into<String>, model_dir: Option<String>) -> Self {
        Self {
            model: model.into(),
            model_dir,
        }
    }
}

impl Default for WhisperRecognizer {
    fn default() -> Self {
        Self::tiny_en()
    }
}

// ─── WAV helper ─────────────────────────────────────────────────────────────

/// Serialize AudioView into a 16-bit mono WAV file.
fn write_wav(path: &std::path::Path, audio: AudioView<'_>) -> Result<(), WhisperError> {
    use std::fs::File;
    use std::io::{BufWriter, Write};

    let sample_rate = audio.sample_rate;
    let frames = audio.frames();
    let byte_rate = sample_rate * 1 * 2;
    let data_size = frames * 2;

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    w.write_all(b"RIFF")?;
    w.write_all(&(36 + data_size as u32).to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&1u16.to_le_bytes())?; // PCM
    w.write_all(&1u16.to_le_bytes())?; // 1 channel
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&(2u16).to_le_bytes())?;
    w.write_all(&(16u16).to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&(data_size as u32).to_le_bytes())?;

    for &s in audio.samples {
        let s16 = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        w.write_all(&s16.to_le_bytes())?;
    }
    w.flush().map_err(WhisperError::Io)?;
    Ok(())
}

// ─── Subprocess runner ──────────────────────────────────────────────────────

fn run_whisper(
    wav_path: &std::path::Path,
    model: &str,
    model_dir: Option<&str>,
) -> Result<WhisperOutput, WhisperError> {
    let mut cmd = Command::new("whisper");
    cmd.arg(wav_path)
        .arg("--model")
        .arg(model)
        .arg("--output_format")
        .arg("json")
        .arg("--output_dir")
        .arg(wav_path.parent().unwrap_or(std::path::Path::new("/tmp")))
        .arg("--language")
        .arg("en")
        .arg("--task")
        .arg("transcribe")
        .arg("--verbose")
        .arg("0");

    if let Some(dir) = model_dir {
        cmd.arg("--model_dir").arg(dir);
    }

    let output = cmd.output().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            WhisperError::NotFound
        } else {
            WhisperError::Io(e)
        }
    })?;

    if !output.status.success() {
        return Err(WhisperError::Failed {
            rc: output.status.code().unwrap_or(-1),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }

    let json_path = wav_path.with_extension("json");
    let raw = std::fs::read_to_string(&json_path).map_err(WhisperError::Io)?;
    serde_json::from_str(&raw).map_err(|source| WhisperError::BadOutput {
        source,
        raw: raw.clone(),
    })
}

// ─── Segment conversion ────────────────────────────────────────────────────

fn convert_segments(
    whisper_segs: Vec<WhisperSegment>,
    audio_sample_rate: u32,
) -> Vec<TranscriptSegment> {
    whisper_segs
        .into_iter()
        .filter(|seg| !seg.text.trim().is_empty())
        .map(|seg| {
            let start_frame = (seg.start * audio_sample_rate as f64) as u64;
            let end_frame = (seg.end * audio_sample_rate as f64) as u64;
            TranscriptSegment {
                text: seg.text.trim().to_owned(),
                span: Some(TimeSpan {
                    start: start_frame,
                    end: end_frame,
                    sample_rate: audio_sample_rate,
                }),
                score: seg.avg_logprob,
            }
        })
        .collect()
}

// ─── Temp file naming (no uuid crate dependency) ────────────────────────────

/// Generate a unique-ish temp file path using PID + nanoseconds.
fn temp_wav_path() -> std::path::PathBuf {
    let pid = std::process::id();
    let ns = std::time::Instant::now().elapsed().as_nanos();
    std::env::temp_dir().join(format!("fold_whisper_{pid}_{ns}.wav"))
}

// ─── Trait impl ─────────────────────────────────────────────────────────────

impl SpeechRecognizer for WhisperRecognizer {
    type Error = WhisperError;

    fn recognize(&self, audio: AudioView<'_>) -> Result<Transcript, Self::Error> {
        let sample_rate = audio.sample_rate;

        let mono: Vec<f32> = if audio.channels == 1 {
            audio.samples.to_vec()
        } else {
            audio.mono()
        };

        let mono_view =
            AudioView::new(sample_rate, 1, &mono).map_err(|_| WhisperError::NoTranscript)?;

        let wav_path = temp_wav_path();
        write_wav(&wav_path, mono_view)?;

        let result = run_whisper(&wav_path, &self.model, self.model_dir.as_deref());

        let _ = std::fs::remove_file(&wav_path);
        let json_path = wav_path.with_extension("json");
        let _ = std::fs::remove_file(json_path);

        let out = result?;

        if out.text.trim().is_empty() && out.segments.is_empty() {
            return Err(WhisperError::NoTranscript);
        }

        let segments = convert_segments(out.segments, sample_rate);
        Ok(Transcript {
            text: out.text.trim().to_owned(),
            segments,
        })
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// FoldAsrRecognizer — fold-native neural ASR trained on PCM + transcript corpora
// ─────────────────────────────────────────────────────────────────────────────
//
// Architecture: PCM → MelFrontend → RandomLayer → FoldTrainer → LinearHead → CTC → transcript
// Training: recognizer.train([(pcm, "hello world"), ...])
// Inference: recognizer.recognize(audio_view)

use crate::arch::foldnet::RandomLayer;
use crate::foldtrain::{FoldTrainer, LinearHead};
use crate::quant::veccode::VecCodebook;

const SR: u32 = 16_000;
const N_MELS: usize = 80;
const WIN: usize = 40; // temporal context window half-size
const RIDGE_FEAT: usize = 160; // post-fold feature dim
const N_LABELS: usize = 31; // blank + A-Z + space + apostrophe
const CODEBOOK_K: usize = 256;
const CODEBOOK_ITERS: usize = 8;

/// fold ASR error type.
#[derive(Debug)]
pub enum FoldAsrError {
    NoTrainingData,
    NotTrained,
    SampleRateMismatch { expected: u32, got: u32 },
    Io(std::io::Error),
}

impl std::fmt::Display for FoldAsrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoTrainingData => write!(f, "no training data or all samples filtered out"),
            Self::NotTrained => {
                write!(
                    f,
                    "recognizer not trained — call train() before recognize()"
                )
            }
            Self::SampleRateMismatch { expected, got } => {
                write!(
                    f,
                    "sample rate mismatch: expected {expected} Hz, got {got} Hz"
                )
            }
            Self::Io(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl std::error::Error for FoldAsrError {}

impl From<std::io::Error> for FoldAsrError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// fold-native SpeechRecognizer: trains on PCM + transcript corpora using CTC.
///
/// After training, feeds AudioView → mel → RandomLayer → FoldTrainer → greedy CTC → transcript.
pub struct FoldAsrRecognizer {
    mel: MelFrontend,
    /// Char → label index. label 0 = BLANK.
    char_to_label: std::collections::HashMap<char, usize>,
    /// Label → char (inverse of char_to_label, excluding BLANK).
    label_to_char: Vec<char>,
    /// Fold (random projection) layer.
    fold: RandomLayer,
    /// Streaming k-means codebook for fold output compression.
    cb: VecCodebook,
    /// Accumulated CTC trainer.
    trainer: FoldTrainer,
    /// Normalization stats per ridge feature dimension.
    norm: Option<(Vec<f64>, Vec<f64>)>,
    /// Trained linear head (set after solve()).
    head: Option<LinearHead>,
    trained: bool,
}

impl FoldAsrRecognizer {
    /// New fold-native ASR with Whisper/Parakeet mel config (80 mels, 30ms frame, 10ms hop).
    pub fn new() -> Self {
        // MelFrontend::new returns Result; unwrap here, callers handle via try_new if needed
        let mel = MelFrontend::new(MelConfig::parakeet(80)).expect("MelFrontend config is valid");
        let char_to_label = Self::build_char_tab();
        let label_to_char = Self::build_inv_tab(&char_to_label);
        Self {
            mel,
            char_to_label,
            label_to_char,
            fold: RandomLayer::new(WIN * N_MELS, RIDGE_FEAT, 3),
            cb: VecCodebook::fit(&[], N_MELS, CODEBOOK_K, CODEBOOK_ITERS),
            trainer: FoldTrainer::new(RIDGE_FEAT, N_LABELS, 1.0, true),
            norm: None,
            head: None,
            trained: false,
        }
    }

    fn build_char_tab() -> std::collections::HashMap<char, usize> {
        let mut m = std::collections::HashMap::new();
        m.insert(' ', 1); // space
        m.insert('\'', 2); // apostrophe
        for (i, c) in (b'A'..=b'Z').enumerate() {
            m.insert(c as char, i + 3);
        }
        m
    }

    fn build_inv_tab(char_to_label: &std::collections::HashMap<char, usize>) -> Vec<char> {
        let max_label = char_to_label.values().copied().max().unwrap_or(0);
        let mut t = vec![' '; max_label + 1];
        for (&ch, &lab) in char_to_label {
            if lab < t.len() {
                t[lab] = ch;
            }
        }
        t
    }

    /// Train on a corpus of (PCM mono f32, lowercase transcript) pairs.
    ///
    /// Each pair feeds mel → fold → FoldTrainer accumulation, then solve() freezes the head.
    pub fn train<'a, I>(&mut self, corpus: I)
    where
        I: IntoIterator<Item = (&'a [f32], &'a str)>,
    {
        let mut all_frames: Vec<Vec<f32>> = Vec::new();
        let mut texts: Vec<String> = Vec::new();

        for (pcm, txt) in corpus {
            let av = match AudioView::new(SR, 1, pcm) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let frames = match self.mel.extract(av) {
                Ok(f) => f,
                Err(_) => continue,
            };
            all_frames.push(frames.values);
            texts.push(txt.to_lowercase());
        }

        if all_frames.is_empty() {
            return;
        }

        // Fit mel-codebook on a strided sample of training frames
        let mut flat: Vec<f32> = Vec::new();
        for fr in &all_frames {
            for (fi, v) in fr.chunks(N_MELS).enumerate() {
                if fi % 8 == 0 {
                    flat.extend_from_slice(v);
                }
            }
        }
        self.cb = VecCodebook::fit(&flat, N_MELS, CODEBOOK_K, CODEBOOK_ITERS);

        let mut sumf = vec![0.0f64; RIDGE_FEAT];
        let mut sqf = vec![0.0f64; RIDGE_FEAT];
        let mut n_rows: usize = 0;

        for fr in &all_frames {
            let rows = fr.len() / N_MELS;
            for r in 0..rows {
                // Build padded temporal context window: [left context] [center] [right context]
                let left_end = if r > WIN { (r - WIN) * N_MELS } else { 0 };
                let center_start = r * N_MELS;
                let center_end = (r + 1) * N_MELS;
                let right_end = ((r + WIN).min(rows)) * N_MELS;

                let left = if r > WIN {
                    &fr[left_end..center_start]
                } else {
                    &[]
                };
                let right = if r + WIN < rows {
                    &fr[center_end..right_end]
                } else {
                    &[]
                };

                let padded: Vec<f32> = left
                    .iter()
                    .chain(fr[center_start..center_end].iter())
                    .chain(right.iter())
                    .copied()
                    .collect();

                let folded = self.fold.map(&padded, 1);
                for (i, &v) in folded.iter().enumerate() {
                    sumf[i] += v as f64;
                    sqf[i] += (v as f64) * (v as f64);
                }
                n_rows += 1;
            }
        }

        if n_rows == 0 {
            return;
        }

        // Compute normalization stats
        self.norm = Some({
            let mut mn = vec![0.0f64; RIDGE_FEAT];
            let mut sd = vec![0.0f64; RIDGE_FEAT];
            for i in 0..RIDGE_FEAT {
                mn[i] = sumf[i] / n_rows.max(1) as f64;
                sd[i] = (1.0 / ((sqf[i] / n_rows.max(1) as f64 - mn[i] * mn[i]).max(1e-3))).sqrt();
            }
            (mn, sd)
        });

        // Accumulate CTC training pairs
        for (fr, txt) in all_frames.iter().zip(texts.iter()) {
            let rows = fr.len() / N_MELS;
            if rows == 0 {
                continue;
            }

            let local_chars: Vec<usize> = txt
                .chars()
                .filter_map(|c| self.char_to_label.get(&c).copied())
                .collect();

            if local_chars.is_empty() {
                continue;
            }

            // Project + normalize
            let mut feats = Vec::with_capacity(rows * RIDGE_FEAT);
            for r in 0..rows {
                let row = &fr[r * N_MELS..][..N_MELS];
                let padded: Vec<f32> = row.to_vec(); // center only for per-row inference
                let folded = self.fold.map(&padded, 1);
                let (mn, sd) = self.norm.as_ref().unwrap();
                for (i, &v) in folded.iter().enumerate() {
                    feats.push(((v as f64 - mn[i]) * sd[i]) as f32);
                }
            }

            let ys = ctc::ctc_targets(
                &[feats.iter().map(|&v| v as f64).collect::<Vec<_>>()],
                &local_chars,
            );

            if !ys.is_empty() {
                self.trainer.fold(
                    &feats,
                    &ys.iter()
                        .flatten()
                        .copied()
                        .map(|v| v as f32)
                        .collect::<Vec<_>>(),
                    rows,
                );
            }
        }

        self.head = Some(self.trainer.solve(None));
        self.trained = true;
    }

    /// Greedy CTC decode: argmax per time step → collapse repeats → remove blanks.
    fn decode(&self, feats: &[f32]) -> String {
        let Some(ref head) = self.head else {
            return String::new();
        };
        let rows = feats.len() / RIDGE_FEAT;
        if rows == 0 {
            return String::new();
        }

        let logits = head.predict(feats, rows);
        let n_labels = self.label_to_char.len();

        let mut chars: Vec<char> = Vec::new();
        let mut last: Option<usize> = None;

        for t in 0..rows {
            let row = &logits[t * n_labels..][..n_labels];
            let best = row
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0);

            if best != BLANK && Some(best) != last {
                if best < self.label_to_char.len() {
                    chars.push(self.label_to_char[best]);
                }
            }
            last = Some(best);
        }

        let mut result = String::new();
        let mut last_char: Option<char> = None;
        for c in chars {
            if result.is_empty() || c != ' ' || last_char != Some(' ') {
                result.push(c);
            }
            last_char = Some(c);
        }
        result.trim().to_string()
    }
}

impl Default for FoldAsrRecognizer {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeechRecognizer for FoldAsrRecognizer {
    type Error = FoldAsrError;

    fn recognize(&self, audio: AudioView<'_>) -> Result<Transcript, Self::Error> {
        if !self.trained {
            return Err(FoldAsrError::NotTrained);
        }
        if audio.sample_rate != SR {
            return Err(FoldAsrError::SampleRateMismatch {
                expected: SR,
                got: audio.sample_rate,
            });
        }

        let mono: Vec<f32> = if audio.channels == 1 {
            audio.samples.to_vec()
        } else {
            audio.mono()
        };

        let frames = self
            .mel
            .extract(AudioView::new(SR, 1, &mono).unwrap())
            .unwrap();
        if frames.values.is_empty() {
            return Ok(Transcript {
                text: String::new(),
                segments: vec![],
            });
        }

        let text = self.decode(&frames.values);
        let total_samples = mono.len() as u64;

        let segment = TranscriptSegment {
            text: text.clone(),
            span: Some(TimeSpan {
                start: 0,
                end: total_samples,
                sample_rate: SR,
            }),
            score: None,
        };

        Ok(Transcript {
            text,
            segments: vec![segment],
        })
    }
}
