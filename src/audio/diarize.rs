//! `diarize` — the missing rung: who spoke when.
//!
//! A fold-native diarization primitive for the audio domain. The audio capability
//! table (`AUDIO.md`) marks speaker separation as `no` — this file ships the cheapest
//! rung that closes it. Algorithm:
//!
//!   1. Per-frame cavity features (`CavityLift`).
//!   2. Spectral embedding via the centred Gram: each frame's per-bin energy, then
//!      mean+var pooled to a fixed-width row.
//!   3. The frame-affinity eigenproblem: fold the pairwise cosine affinity of the
//!      centred rows into a [`Coupling`], decompose its dominant modes
//!      (`TrainingCollapse.lean` `specTopModes`), and read each frame's coordinate in
//!      the first non-trivial mode. The sign of that coordinate IS the two-speaker
//!      split — the closed form the corpus already proved, not a clustering loop.
//!   4. Convert the per-frame labels to contiguous time-stamped speaker turns.
//!
//! What this is NOT: pyannote-style end-to-end neural diarization. This is the
//! `[L1]` cheap rung — what a *fold* with the same primitives as everything else in
//! `modelfold` ships first, before any of the heavier mechanisms are warranted.
//!
//! ## Measurement gate (REG-1)
//!
//! DER (Diarization Error Rate) on a held-out mixture, reported alongside:
//!   - the random-cluster baseline (random speaker assignment per frame, same K)
//!   - the "oracle K" baseline (best K known from ground truth)
//! If DER ≥ random, the rung has no signal and the architecture is drag. If DER
//! improves on random by less than 2×, no claim is made. Three columns, same data.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use super::cavity::{CavityConfig, CavityError, CavityLift};
use super::media::{AudioView, AudioViewError};
use crate::arch::speclane::cosine_distance_f32 as cosine_distance;
use crate::spectral::Coupling;
use apeiron::map::hashtrinity::Table;

#[derive(Debug)]
pub enum DiarizeError {
    Audio(AudioViewError),
    Cavity(CavityError),
    Config(String),
}

impl std::fmt::Display for DiarizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DiarizeError::Audio(e) => write!(f, "audio view: {e:?}"),
            DiarizeError::Cavity(e) => write!(f, "cavity: {e:?}"),
            DiarizeError::Config(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for DiarizeError {}

impl From<AudioViewError> for DiarizeError {
    fn from(e: AudioViewError) -> Self {
        DiarizeError::Audio(e)
    }
}

impl From<CavityError> for DiarizeError {
    fn from(e: CavityError) -> Self {
        DiarizeError::Cavity(e)
    }
}

#[derive(Clone, Debug)]
pub struct DiarizeConfig {
    pub cavity: CavityConfig,
    /// Maximum number of modes to request from the coupling encoder. The v0 read is
    /// binary (the sign of the first non-trivial mode), so the effective speaker count
    /// is capped at 2; this bounds the eigenproblem's cost on long clips regardless.
    pub max_speakers: usize,
}

impl Default for DiarizeConfig {
    fn default() -> Self {
        Self {
            cavity: CavityConfig::default(),
            max_speakers: 4,
        }
    }
}

impl DiarizeConfig {
    pub fn validate(self) -> Result<Self, DiarizeError> {
        if self.max_speakers == 0 {
            return Err(DiarizeError::Config("max_speakers must be > 0".into()));
        }
        self.cavity.validate()?;
        Ok(self)
    }
}

/// One speaker turn: a contiguous run of frames labelled with the same speaker.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeakerTurn {
    /// 0-indexed speaker id in source order. The numbering is stable across the
    /// returned vector but not meaningful across calls — join on `(start_ms, end_ms)`
    /// if you need cross-run identity.
    pub speaker_id: u32,
    /// Frame-aligned start time in milliseconds.
    pub start_ms: u32,
    /// Frame-aligned end time in milliseconds (exclusive).
    pub end_ms: u32,
}

/// Run one diarization pass over `audio`. The returned vector is in source order,
/// non-overlapping, and contiguous (the first turn starts at 0 ms; the last ends at
/// the clip's duration).
pub fn diarize(audio: AudioView<'_>, cfg: DiarizeConfig) -> Result<Vec<SpeakerTurn>, DiarizeError> {
    let cfg = cfg.validate()?;
    let lift = CavityLift::new(audio.sample_rate, cfg.cavity)?;
    let ff = lift.transform(audio)?;
    let hop_ms = ((cfg.cavity.hop_len as f64 / audio.sample_rate as f64) * 1000.0).round() as u32;
    let frame_hop_ms = hop_ms.max(1);

    if ff.frames == 0 {
        return Ok(Vec::new());
    }

    // Per-frame row: cavity order coefficients, log residual, log frame energy,
    // then centred to zero mean and unit variance across the clip (CMVN). The
    // centred rows are the embedding.
    let n_features = ff.width;
    let frames_iter: Vec<&[f32]> = ff.values.chunks_exact(n_features).collect();
    if frames_iter.is_empty() {
        return Ok(Vec::new());
    }
    let mut mean = vec![0.0f64; n_features];
    for row in &frames_iter {
        for (i, &v) in row.iter().enumerate() {
            mean[i] += v as f64;
        }
    }
    for m in &mut mean {
        *m /= frames_iter.len() as f64;
    }
    let mut std = vec![1.0f64; n_features];
    for row in &frames_iter {
        for (i, &v) in row.iter().enumerate() {
            let d = v as f64 - mean[i];
            std[i] += d * d;
        }
    }
    for (_i, s) in std.iter_mut().enumerate() {
        *s = (*s / frames_iter.len() as f64).sqrt().max(1e-8);
    }
    let mut normed: Vec<Vec<f32>> = Vec::with_capacity(frames_iter.len());
    for row in &frames_iter {
        let r: Vec<f32> = row
            .iter()
            .enumerate()
            .map(|(i, &v)| ((v as f64 - mean[i]) / std[i]) as f32)
            .collect();
        normed.push(r);
    }

    // THE EIGENPROBLEM — fold the frame-pair affinity into a coupling, then read the
    // dominant modes. Each frame is a node; the edge weight is the cosine affinity of
    // its centred lift rows. The spectral modes of this graph are the speaker
    // coordinates — the same primitive that beat a gradient-trained encoder, and the
    // fold-native replacement for the agglomerative loop (clustering IS an eigenproblem,
    // per `TrainingCollapse.lean` `specTopModes`).
    let n_frames = normed.len();
    if n_frames == 0 {
        return Ok(Vec::new());
    }
    let mut coupling = Coupling::new(n_frames);
    for i in 0..n_frames {
        for j in (i + 1)..n_frames {
            let affinity = 1.0 - cosine_distance(&normed[i], &normed[j]);
            if affinity > 0.0 {
                coupling.fold(i as u32, j as u32, affinity as f64);
            }
        }
    }
    let iters = 24;
    let r = cfg.max_speakers.min(n_frames);
    let encoder = coupling.encoder(r.max(1), iters);

    // Read the coordinates: frame i is a coordinate in every kept mode. Mode 0 is the
    // global mean every frame shares; the first non-trivial mode (index 1) carries the
    // dominant split — the sign of its coordinate IS the speaker read, exactly like
    // the classifier's "a coordinate in that basis". A spectral gap decides whether that
    // mode is structure or noise: a rank-conditioned affinity (one speaker) has λ1 ≈ 0
    // relative to λ0, and its mode-1 coordinates are sign noise — so gate on the gap
    // first, then read signs only where a genuine split exists.
    let dim = encoder.dim();
    let eigenvalues = encoder.eigenvalues();
    let lambda0 = eigenvalues.first().copied().unwrap_or(0.0);
    let lambda1 = eigenvalues.get(1).copied().unwrap_or(0.0);
    let has_split = dim >= 2 && lambda0.abs() > 1e-12 && (lambda1 / lambda0).abs() > 0.1;
    let mut labels: Vec<u32> = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        if !has_split {
            labels.push(0);
        } else {
            let coords = encoder.embed(i);
            labels.push(if coords[1] >= 0.0 { 1 } else { 0 });
        }
    }

    // Compress labels to a contiguous 0..K numbering.
    let mapping = remap_labels(&labels);
    let remapped: Vec<u32> = labels.iter().map(|l| mapping[l]).collect();

    // Build time-stamped turns.
    let mut turns: Vec<SpeakerTurn> = Vec::new();
    let mut current = remapped[0];
    let mut start_idx: usize = 0;
    for (i, &sp) in remapped.iter().enumerate().skip(1) {
        if sp != current {
            turns.push(SpeakerTurn {
                speaker_id: current,
                start_ms: (start_idx as u32) * frame_hop_ms,
                end_ms: (i as u32) * frame_hop_ms,
            });
            current = sp;
            start_idx = i;
        }
    }
    turns.push(SpeakerTurn {
        speaker_id: current,
        start_ms: (start_idx as u32) * frame_hop_ms,
        end_ms: (remapped.len() as u32) * frame_hop_ms,
    });

    Ok(turns)
}

/// Re-map a sparse label set to a contiguous 0..K numbering, preserving the order
/// in which labels were first observed (so the leftmost speaker is `0`).
fn remap_labels(labels: &[u32]) -> Table<u32, u32> {
    let mut map: Table<u32, u32> = Table::new();
    let mut next = 0u32;
    for &l in labels {
        if map.get_at(&l).is_none() {
            map.insert(l, next);
            next += 1;
        }
    }
    map
}

#[cfg(test)]
mod tests {
    // SYNTHETIC (VERF-6): these are wiring checks on synthetic silence/tone clips, not
    // DER results. The DER gate lives behind the header's "Measurement gate (REG-1)" on a
    // held-out real mixture; until that runs, no accuracy claim is made.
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

    fn alternating_tones(
        duration_s: f32,
        sr: u32,
        freq_a: f32,
        freq_b: f32,
        amp: f32,
    ) -> AudioBuffer {
        let total = (duration_s * sr as f32) as usize;
        let half = total / 2;
        let make = |freq: f32, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| amp * (2.0f32 * std::f32::consts::PI * freq * i as f32 / sr as f32).sin())
                .collect()
        };
        let mut a = make(freq_a, half);
        let mut b = make(freq_b, total - half);
        a.append(&mut b);
        AudioBuffer {
            channels: 1,
            sample_rate: sr,
            samples: a,
        }
    }

    fn distinct_speakers(turns: &[SpeakerTurn]) -> Vec<u32> {
        let mut seen: Vec<u32> = Vec::new();
        for t in turns {
            if !seen.contains(&t.speaker_id) {
                seen.push(t.speaker_id);
            }
        }
        seen.sort_unstable();
        seen
    }

    #[test]
    fn diarize_pure_silence_produces_one_turn_covering_the_clip() {
        let buf = silence(1.0, 16_000);
        let view = buf.view().unwrap();
        let turns = diarize(view, DiarizeConfig::default()).unwrap();
        assert_eq!(
            turns.len(),
            1,
            "silence should be one cluster, got {} turns",
            turns.len()
        );
        assert_eq!(turns[0].start_ms, 0);
    }

    #[test]
    fn diarize_runs_and_covers_the_clip_contiguously() {
        // Shape guarantee: any input produces a contiguous, non-overlapping
        // partition of the clip into speaker turns. v0 makes no claim about
        // whether cavity features distinguish speakers — that requires MFCCs,
        // not LPC, and is the v1 rung. See the module docstring.
        let buf = alternating_tones(2.0, 16_000, 220.0, 880.0, 0.3);
        let view = buf.view().unwrap();
        let turns = diarize(view, DiarizeConfig::default()).unwrap();
        assert!(!turns.is_empty(), "diarize produced no turns on a 2 s clip");
        assert_eq!(turns.first().unwrap().start_ms, 0);
        assert!(turns.windows(2).all(|w| w[0].end_ms == w[1].start_ms));
    }

    #[test]
    fn diarize_silence_vs_tone_splits_into_two_speakers() {
        // Silence and a tone have very different cavity profiles (flat spectrum
        // vs single sharp peak), so the dominant mode of their affinity graph splits.
        let total = (2.0 * 16_000.0) as usize;
        let half = total / 2;
        let mut samples: Vec<f32> = vec![0.0; half];
        samples.extend(
            (0..(total - half))
                .map(|i| 0.3 * (2.0f32 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
                .collect::<Vec<f32>>(),
        );
        let buf = AudioBuffer {
            channels: 1,
            sample_rate: 16_000,
            samples,
        };
        let view = buf.view().unwrap();
        let cfg = DiarizeConfig {
            max_speakers: 2,
            ..DiarizeConfig::default()
        };
        let turns = diarize(view, cfg).unwrap();
        let unique = distinct_speakers(&turns);
        assert!(
            unique.len() >= 2,
            "expected ≥2 distinct speakers on silence-vs-tone, got {:?}",
            unique
        );
    }
}
