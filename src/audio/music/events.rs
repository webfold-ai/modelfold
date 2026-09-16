//! Platform-neutral event schema for the music-AI WebSocket service.
//!
//! One JSON shape per emitted event; the PWA, DAW, and phone clients all
//! consume it. The schema follows the survey's "Bottom line" recommendation
//! (`/home/ctown/Downloads/what music ai (local self host open source) exist.md`).
//!
//! `serde` is gated behind a feature so the schema stays optional for
//! callers that only need the Rust types. The event serialisation itself is
//! implemented in this module; downstream crates wire it to WebSocket /
//! WebRTC transports.

use serde::{Deserialize, Serialize};

/// Source of a recognised note — what front end produced it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoteSource {
    /// MIDI input event from a controller or DAW.
    Midi,
    /// Onset + pitch from a polyphonic audio-to-MIDI model (e.g. Basic Pitch).
    AudioPoly,
    /// Onset + pitch from a monophonic audio front end (e.g. aubio wrap).
    AudioMono,
    /// Reconstructed note from an audio stem (after Demucs separation).
    Stem,
}

/// One recognised note event.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoteEvent {
    /// MIDI note number (0..128; C4 = 60).
    pub pitch: u8,
    /// Note-on velocity in `[0, 1]`.
    pub velocity: f32,
    /// Onset time in seconds from the start of the stream.
    pub onset_seconds: f64,
    /// Optional offset time in seconds (open notes if `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_seconds: Option<f64>,
    /// Recognition confidence in `[0, 1]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// What produced this event.
    pub source: NoteSource,
}

/// One next-chord prediction — a candidate chord with its probability mass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NextChordCandidate {
    /// Root pitch class (0..12, C = 0).
    pub root: u8,
    /// Chord quality — major/minor/etc. Encoded as the standard short
    /// suffix (e.g. `""` for major, `"m"` for minor, `"7"` for dominant 7).
    pub quality: String,
    /// Estimated probability in `[0, 1]`. Sums across the candidate list
    /// need not equal 1 — the list is a ranked top-K, not a full
    /// distribution.
    pub probability: f32,
}

/// The current chord at this event, with the dominant root + quality.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChordCandidate {
    /// Root pitch class (0..12, C = 0).
    pub root: u8,
    /// Quality suffix (empty for major).
    pub quality: String,
    /// Confidence in `[0, 1]` from the closed-form chord read.
    pub confidence: f32,
}

/// Long-window key / scale estimate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KeyEstimate {
    /// Tonic pitch class (0..12).
    pub tonic: u8,
    /// `"major"` or `"minor"` (the two scales the closed-form path
    /// discriminates between without extension).
    pub scale: String,
    /// Confidence in `[0, 1]`.
    pub confidence: f32,
}

/// Steady-state tempo estimate (BPM) from the onset-interval coupling.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TempoEstimate {
    /// Beats per minute.
    pub bpm: f32,
    /// Confidence in `[0, 1]` from the onset-interval eigenproblem.
    pub confidence: f32,
}

/// One event published over WebSocket. The schema is the cross-platform
/// contract; clients may display, route to MIDI/OSC, or archive it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MusicEvent {
    /// Stream-relative timestamp in seconds.
    pub timestamp: f64,
    /// Optional beat position (1-indexed) at this event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beat: Option<f64>,
    /// Recognised note events at this timestamp.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<NoteEvent>,
    /// The current chord at this timestamp, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_chord: Option<ChordCandidate>,
    /// The current key estimate at this timestamp, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<KeyEstimate>,
    /// Ranked list of next-chord candidates.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next_chord_candidates: Vec<NextChordCandidate>,
    /// Tempo estimate at this timestamp, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tempo: Option<TempoEstimate>,
}
