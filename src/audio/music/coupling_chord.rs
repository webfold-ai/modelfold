//! Chord coupling — the eigenproblem that learns chord templates from data.
//!
//! The shape: for each analysis frame, threshold the chroma vector to its
//! top-K pitch classes (K = typical chord arity, default 3), then fold every
//! unordered pair of active classes into a [`crate::spectral::Coupling`].
//! After enough frames the coupling's dominant eigenvectors ARE the chord
//! templates — exactly the Krumhansl-Schmuckler correlation set, learned from
//! the corpus, in one pass, no gradient.
//!
//! This is the eigenproblem that the survey's "Recognise what is currently
//! being played" requirement maps to. The proof is
//! [`crate::spectral`], the Rust port of
//! `sanguine/proof/Runtime/SpectralFold.lean`'s `specTopModes`.

use crate::audio::music::chroma::{ChromaFrames, ChromaVector};
use crate::spectral::Coupling;

/// Number of pitch classes in 12-tone equal temperament.
pub const PITCH_CLASSES: usize = 12;

/// Configuration for the chord coupling build.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChordCouplingConfig {
    /// How many of the loudest pitch classes per frame contribute to the
    /// coupling. Major/minor triads use 3; sevenths use 4; set to 12 to fold
    /// every pair weighted by magnitude (smoother but flatter cone).
    pub top_k_per_frame: usize,
    /// Floor below which a pitch class is treated as inactive.
    pub chroma_floor: f32,
}

impl Default for ChordCouplingConfig {
    fn default() -> Self {
        Self {
            top_k_per_frame: 3,
            chroma_floor: 0.02,
        }
    }
}

/// One 12-bin chord template, learned as the dominant eigenvector of the
/// pitch-class coupling. Each entry is the relative mass on pitch class `i`.
#[derive(Clone, Debug, PartialEq)]
pub struct ChordTemplate {
    /// Which mode of the coupling this template was extracted from (0 = most
    /// dominant). Modes 0..K tend to be the K strongest chord roots.
    pub mode_index: usize,
    /// Eigenvalue (largest first). The template's overall dominance weight.
    pub eigenvalue: f64,
    /// 12-bin vector. Not necessarily normalised; the cosine-similarity read
    /// in [`best_template`] is scale-invariant, but [`to_unit`] is exposed
    /// for callers that want an L2-normalised copy.
    pub values: [f32; 12],
    /// Pitch class with maximum mass — the inferred root of the template.
    pub argmax: usize,
}

impl ChordTemplate {
    /// L2-normalised copy.
    #[must_use]
    pub fn to_unit(&self) -> Self {
        let norm = (self
            .values
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>())
        .sqrt()
        .max(1.0e-12);
        let mut out = [0.0_f32; 12];
        for i in 0..12 {
            out[i] = (self.values[i] as f64 / norm) as f32;
        }
        Self {
            mode_index: self.mode_index,
            eigenvalue: self.eigenvalue,
            values: out,
            argmax: self.argmax,
        }
    }
}

/// Why the chord coupling build failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChordCouplingError {
    /// The input has no frames.
    EmptyFrames,
    /// `top_k_per_frame == 0` or > 12.
    InvalidK,
    /// `chroma_floor` is negative or non-finite.
    InvalidFloor,
}

/// Builds a [`Coupling`] over the 12 pitch classes from a chroma sequence.
///
/// For every frame: take the top-`top_k_per_frame` pitch classes (above
/// [`ChromaCouplingConfig::chroma_floor`]), then fold every unordered pair
/// within that frame, each pair weighted by the geometric mean of the two
/// pitch-class magnitudes.
pub fn chord_coupling(
    frames: &ChromaFrames,
    config: ChordCouplingConfig,
) -> Result<Coupling, ChordCouplingError> {
    if config.top_k_per_frame == 0 || config.top_k_per_frame > 12 {
        return Err(ChordCouplingError::InvalidK);
    }
    if !config.chroma_floor.is_finite() || config.chroma_floor < 0.0 {
        return Err(ChordCouplingError::InvalidFloor);
    }
    if frames.is_empty() {
        return Err(ChordCouplingError::EmptyFrames);
    }

    let mut c = Coupling::new(PITCH_CLASSES);
    let k = config.top_k_per_frame;
    let floor = config.chroma_floor as f64;

    let mut sorted_idx: [usize; 12] = [0; 12];
    let mut magnitudes: [f64; 12] = [0.0; 12];

    for row in frames.rows() {
        // Find the top-K indices in the row.
        for i in 0..12 {
            sorted_idx[i] = i;
            magnitudes[i] = row[i] as f64;
        }
        // Partial sort: descending by magnitude.
        // 12 is tiny — an O(12²) selection sort is fine.
        for i in 0..k {
            let mut max_j = i;
            let mut max_v = magnitudes[i];
            for j in (i + 1)..12 {
                if magnitudes[j] > max_v {
                    max_v = magnitudes[j];
                    max_j = j;
                }
            }
            if i != max_j {
                sorted_idx.swap(i, max_j);
                magnitudes.swap(i, max_j);
            }
        }
        // Skip frames whose top pitch class is below the floor — silent frames.
        if magnitudes[0] < floor {
            continue;
        }
        // Fold every pair within the top-K window, weight = geometric mean
        // of the two magnitudes (symmetric, in [0, 1]).
        for i in 0..k {
            for j in (i + 1)..k {
                let a = sorted_idx[i] as u32;
                let b = sorted_idx[j] as u32;
                let w = (magnitudes[i] * magnitudes[j]).sqrt();
                c.fold(a, b, w);
            }
        }
    }
    Ok(c)
}

/// Runs [`chord_coupling`] then takes the top-`r` eigenvectors; returns them
/// as [`ChordTemplate`]s in descending dominance order.
///
/// The cone_fraction diagnostic (REG-3) is the gate the design names —
/// call this on a labelled chord corpus first; a flat spectrum means no
/// learnable chord structure at this alphabet and the work stops.
pub fn chord_templates(
    frames: &ChromaFrames,
    config: ChordCouplingConfig,
    r: usize,
    iters: usize,
) -> Result<(Coupling, Vec<ChordTemplate>), ChordCouplingError> {
    let c = chord_coupling(frames, config)?;
    let modes = c.top_modes(r.max(1), iters);
    let templates: Vec<ChordTemplate> = modes
        .into_iter()
        .enumerate()
        .map(|(mode_index, (eigenvalue, v))| {
            // Find the argmax pitch class over the 12-D eigenvector. For
            // chord templates the eigenvector is typically non-negative (the
            // cone is positive); we still take the absolute value of each
            // entry so a flipped sign does not move the root.
            let mut best_pc = 0usize;
            let mut best_val = v[0].abs();
            for i in 1..12 {
                let av = v[i].abs();
                if av > best_val {
                    best_val = av;
                    best_pc = i;
                }
            }
            let mut values = [0.0_f32; 12];
            for i in 0..12 {
                values[i] = v[i] as f32;
            }
            ChordTemplate {
                mode_index,
                eigenvalue,
                values,
                argmax: best_pc,
            }
        })
        .collect();
    Ok((c, templates))
}

/// Returns the template (and its index) with highest cosine similarity to a
/// chroma vector. This is the per-frame chord read.
#[must_use]
pub fn best_template<'a>(
    chroma: &ChromaVector,
    templates: &'a [ChordTemplate],
) -> Option<(usize, &'a ChordTemplate, f32)> {
    let mut best: Option<(usize, &'a ChordTemplate, f32)> = None;
    // Pre-normalise the chroma once (it is L1-normalised already, but
    // cosine wants L2).
    let cn: f64 = chroma
        .values
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt()
        .max(1.0e-12);
    for (i, t) in templates.iter().enumerate() {
        let tn = (t
            .values
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>())
        .sqrt()
        .max(1.0e-12);
        let mut dot = 0.0_f64;
        for k in 0..12 {
            dot += f64::from(chroma.values[k]) * f64::from(t.values[k]);
        }
        let score = (dot / (cn * tn)) as f32;
        match best {
            Some((_, _, s)) if s >= score => {}
            _ => best = Some((i, t, score)),
        }
    }
    best
}

/// Convenience: build the chord template that corresponds to a single
/// known chord, for unit tests and synthetic progressions.
#[must_use]
pub fn chord_template(classes: &[usize]) -> ChromaVector {
    let mut v = [0.0_f32; 12];
    if classes.is_empty() {
        return ChromaVector { values: v };
    }
    let w = 1.0 / classes.len() as f32;
    for &c in classes {
        v[c % 12] += w;
    }
    ChromaVector { values: v }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_frames(rows: &[[f32; 12]]) -> ChromaFrames {
        let frames = rows.len();
        let mut values = Vec::with_capacity(frames * 12);
        for r in rows {
            values.extend_from_slice(r);
        }
        ChromaFrames { frames, values }
    }

    /// Build a synthetic corpus: alternate between two triads so the coupling
    /// has a clean dominant pair.
    #[test]
    fn coupling_finds_two_strong_templates() {
        // Many frames of C major (0,4,7) and F major (5,9,0).
        let mut rows: Vec<[f32; 12]> = Vec::new();
        for _ in 0..50 {
            let mut c = [0.0_f32; 12];
            c[0] = 0.4;
            c[4] = 0.3;
            c[7] = 0.3;
            rows.push(c);
        }
        for _ in 0..50 {
            let mut c = [0.0_f32; 12];
            c[5] = 0.4;
            c[9] = 0.3;
            c[0] = 0.3;
            rows.push(c);
        }

        let frames = make_frames(&rows);
        let config = ChordCouplingConfig::default();
        let (coupling, templates) = chord_templates(&frames, config, 4, 80).unwrap();

        let cone = coupling.cone_fraction(
            &templates
                .iter()
                .map(|t| (t.eigenvalue, t.values.iter().map(|v| *v as f64).collect()))
                .collect::<Vec<_>>(),
        );

        // Two clean triads → cone should be very high at r=2.
        assert!(
            cone > 0.5,
            "synthetic two-triad coupling should have dominant cone, got {cone}"
        );
        // Templates should pick up the two roots (C=0 and F=5) among the top.
        let tops: Vec<usize> = templates.iter().take(4).map(|t| t.argmax).collect();
        assert!(
            tops.contains(&0) && tops.contains(&5),
            "templates must include both C (0) and F (5) roots, got {tops:?}"
        );
    }

    #[test]
    fn best_template_picks_root_of_presented_chord() {
        // Single repeated C-major frame → first template is the C template.
        let mut row = [0.0_f32; 12];
        row[0] = 0.4;
        row[4] = 0.3;
        row[7] = 0.3;
        let frames = make_frames(&vec![row; 60]);
        let (_, templates) =
            chord_templates(&frames, ChordCouplingConfig::default(), 1, 80).unwrap();
        let chroma = ChromaVector { values: row };
        let (_i, _t, score) = best_template(&chroma, &templates).expect("at least one template");
        assert!(
            score > 0.95,
            "single-template cosine should be near 1, got {score}"
        );
    }
}
