//! Music-domain folds on the modelfold substrate.
//!
//! The module composes the existing audio primitives
//! ([`crate::audio::MelFrontend`], [`crate::spectral::Coupling`],
//! [`crate::audio::CavityLift`], [`crate::countlm::CountLM`]) into the four
//! operations the survey names:
//!
//! 1. **Recognise** — current chord, key, onset, beat. See [`chroma`] (the
//!    pitch-class lift) and [`coupling_chord`] (the eigenproblem that learns
//!    chord templates from data).
//! 2. **Predict** — next chord, next note. See [`crate::countlm`] over a
//!    `(chord_token, beat, key_token)` bigram ledger; KN backoff read.
//! 3. **Transcribe** — audio to MIDI/MusicXML/tab/lyrics. The poly-instrument
//!    case delegates to a small ONNX stem recogniser; per-stem classification
//!    reuses [`crate::audio::AudioClassificationFold`].
//! 4. **Emit** — the platform-neutral event schema in [`events`] that the
//!    WebSocket service publishes to clients (PWA, DAW, phone).
//!
//! Everything in this module is a closed-form read over a fold
//! ([`crate::foldtrain`], [`crate::spectral::Coupling`],
//! [`crate::countlm::CountLM`]); no backprop, no pretrained encoders, no
//! gradient-trained readout.

pub mod chroma;
pub mod coupling_chord;
pub mod dtw;
pub mod events;
pub mod musicxml;
pub mod next_chord;
pub mod onset;
pub mod tempo;

pub use chroma::{ChromaConfig, ChromaError, ChromaVector};
pub use coupling_chord::{
    best_template, chord_coupling, chord_template, chord_templates, ChordCouplingConfig,
    ChordCouplingError, ChordTemplate,
};
pub use dtw::{dtw_align, DtwAlignment, DtwConfig, DtwError, DtwResult};
pub use events::{
    ChordCandidate, KeyEstimate, MusicEvent, NextChordCandidate, NoteEvent, TempoEstimate,
};
pub use musicxml::{emit_musicxml, MusicXmlConfig, MusicXmlError, XmlNote};
pub use next_chord::{
    chord_label, chord_token, chord_unpack, NextChord, NextChordConfig, QUALITIES, ROOTS, VOCAB,
};
pub use onset::{
    detect_onsets, detect_onsets_from_audio, residual_curve, Onset, OnsetConfig, OnsetError,
};
pub use tempo::{estimate_tempo, BpmEstimate, TempoConfig, TempoError};
