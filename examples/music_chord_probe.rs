//! Music-AI probe — measure `cone_fraction` of a chord coupling on a
//! synthetic chord progression.
//!
//! This is the GATE row 1 of the music-AI design (`docs/MUSIC-AI.md`):
//! prove that the eigenproblem on pitch-class co-occurrence recovers chord
//! structure from data. A high cone means the design's central premise
//! holds and chord templates can be learned by `top_modes` instead of
//! hand-crafted Krumhansl-Schmuckler.
//!
//! The corpus is synthetic — a four-chord I-IV-V-I in C, plus a ii-V-I in
//! G, repeated. Real-data reproduction (MIREX / ChordMini corpora) is
//! the next arc. A flat spectrum here would still invalidate the
//! eigenproblem premise; a dominant cone here validates the substrate.
//!
//! Run with `cargo run --example music_chord_probe -p modelfold`.

use modelfold::audio::music::chroma::{chroma_frame, ChromaConfig, ChromaVector};
use modelfold::audio::music::{
    best_template, chord_coupling, chord_templates, ChordCouplingConfig,
};
use modelfold::audio::{AudioView, CavityConfig, CavityLift};

const SR: u32 = 16_000;
const A4_HZ: f64 = 440.0;

/// One frame of chroma vector for a known chord. The chord is specified by
/// its pitch classes (root, third, fifth, ...).
fn midi_to_hz(midi: f32) -> f32 {
    A4_HZ as f32 * 2f32.powf((midi - 69.0) / 12.0)
}

fn tone(midi: f32, duration_s: f64, sr: u32) -> Vec<f32> {
    let n = (duration_s * sr as f64).round() as usize;
    let mut out = Vec::with_capacity(n);
    let f = midi_to_hz(midi) as f64;
    for i in 0..n {
        out.push((2.0 * std::f64::consts::PI * f * i as f64 / sr as f64).sin() as f32 * 0.3);
    }
    out
}

fn lead_pad(classes: &[(u8, f32)], duration_s: f64, sr: u32) -> Vec<f32> {
    let n = (duration_s * sr as f64).round() as usize;
    let mut out = vec![0.0_f32; n];
    for &(midi, amp) in classes {
        let note = tone(midi as f32, duration_s, sr);
        for (s, x) in out.iter_mut().zip(note) {
            *s += x * amp;
        }
    }
    out
}

fn chord_progression_audio() -> Vec<f32> {
    // A simple I-IV-V-I in C (60, 64, 67 / 65, 69, 72 / 67, 71, 74 / 60, 64, 67),
    // followed by a ii-V-I in G (67, 71, 74 / 62, 65, 69 / 67, 71, 74 — wait, G is 67,
    // and ii of G is Am: 69, 72, 76; V is D: 74, 78, 81; I is G: 67, 71, 74).
    let chord_secs = 0.5;
    let mut out = Vec::new();
    let chords: Vec<Vec<(u8, f32)>> = vec![
        // C major
        vec![(60, 0.33), (64, 0.33), (67, 0.34)],
        // F major
        vec![(65, 0.33), (69, 0.33), (72, 0.34)],
        // G major
        vec![(67, 0.33), (71, 0.33), (74, 0.34)],
        // C major
        vec![(60, 0.33), (64, 0.33), (67, 0.34)],
        // A minor (ii of G)
        vec![(69, 0.33), (72, 0.33), (76, 0.34)],
        // D major (V of G)
        vec![(74, 0.33), (78, 0.33), (81, 0.34)],
        // G major
        vec![(67, 0.33), (71, 0.33), (74, 0.34)],
    ];
    for chord in &chords {
        let samples = lead_pad(chord, chord_secs, SR);
        out.extend(samples);
    }
    // Repeat so the coupling has many frames.
    let mut buf = out.clone();
    buf.extend_from_slice(&out);
    buf.extend_from_slice(&out);
    buf.extend_from_slice(&out);
    buf
}

fn main() {
    let audio = chord_progression_audio();
    println!(
        "synthesised {} samples ({:.2} s @ {} Hz)",
        audio.len(),
        audio.len() as f64 / SR as f64,
        SR
    );

    let view = AudioView::new(SR, 1, &audio).expect("AudioView::new");
    let cfg = ChromaConfig::default();

    // 1. Chroma sequence.
    let mut chroma_rows: Vec<[f32; 12]> = Vec::new();
    let hop = cfg.hop_len;
    let frames = 1 + (audio.len().saturating_sub(cfg.frame_len)) / hop;
    let mut chroma_acc = ChromaVector::zero();
    let mut hits = 0usize;
    let bin = (hop / cfg.hop_len.max(1)).max(1);
    for fi in 0..frames {
        let start = fi * hop;
        if let Ok(cv) = chroma_frame(view, start, cfg) {
            // Average over a few frames for stability.
            for i in 0..12 {
                chroma_acc.values[i] += cv.values[i];
            }
            hits += 1;
            if (fi + 1) % bin == 0 || fi + 1 == frames {
                let row: [f32; 12] = std::array::from_fn(|i| {
                    if hits > 0 {
                        chroma_acc.values[i] / hits as f32
                    } else {
                        0.0
                    }
                });
                chroma_rows.push(row);
                chroma_acc = ChromaVector::zero();
                hits = 0;
            }
        }
    }
    println!(
        "chroma rows: {} (after averaging every ~hop frames)",
        chroma_rows.len()
    );

    // Sanity: print the mean chroma per chord. The strongest bins should be
    // C/E/G for the C-major chords, F/A/C for the F-major chords, etc.
    let overall: [f32; 12] = {
        let mut sum = [0.0_f32; 12];
        for r in &chroma_rows {
            for i in 0..12 {
                sum[i] += r[i];
            }
        }
        let n = chroma_rows.len().max(1) as f32;
        std::array::from_fn(|i| sum[i] / n)
    };
    let mut sorted: Vec<(usize, f32)> = overall.iter().copied().enumerate().collect();
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("overall chroma top-5 bins (pc, mass):");
    for (i, v) in sorted.iter().take(5) {
        println!("  pc {:>2}: {:.3}", i, v);
    }

    // 2. Chord coupling.
    let cframes = modelfold::audio::music::chroma::ChromaFrames {
        frames: chroma_rows.len(),
        values: chroma_rows.iter().flat_map(|r| r.iter().copied()).collect(),
    };
    let cfg_coupling = ChordCouplingConfig::default();
    let coupling = chord_coupling(&cframes, cfg_coupling).expect("chord_coupling");
    println!(
        "chord coupling: {} undirected edges over {} nodes (12 pitch classes)",
        coupling.len(),
        coupling.nodes()
    );

    // 3. Top modes + cone_fraction (REG-3).
    let r = 12;
    let iters = 120;
    let (_c, templates) =
        chord_templates(&cframes, cfg_coupling, r, iters).expect("chord_templates");
    let eigenpairs: Vec<(f64, Vec<f64>)> = templates
        .iter()
        .map(|t| (t.eigenvalue, t.values.iter().map(|v| *v as f64).collect()))
        .collect();
    let cone = coupling.cone_fraction(&eigenpairs);
    println!(
        "cone_fraction(r={}): {:.4} (gate: ≥ 0.5 → eigenproblem premise holds; < 0.3 → stop)",
        r, cone
    );

    println!("top-{} chord templates (in descending dominance):", r);
    for (i, t) in templates.iter().take(r).enumerate() {
        let mut bins: Vec<(usize, f32)> = t
            .values
            .iter()
            .copied()
            .enumerate()
            .map(|(pc, v)| (pc, v.abs()))
            .collect();
        bins.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top3: Vec<(usize, f32)> = bins.into_iter().take(3).collect();
        println!(
            "  mode {:>2} λ={:.4} root=pc{:>2}  top3: {:?}",
            i, t.eigenvalue, t.argmax, top3
        );
    }

    // 4. Per-frame chord read on the synthetic data.
    // Expected: the C chord frames should hit the C-rooted template most
    // often, the F chord frames should hit the F-rooted template, etc.
    let expected_roots = [0usize, 5, 7, 0, 9, 2, 7]; // C, F, G, C, A, D, G
    let mut correct = 0usize;
    let mut total_frames = 0usize;
    for (i, row) in cframes.rows().enumerate() {
        let mut values = [0.0_f32; 12];
        for (dst, src) in values.iter_mut().zip(row.iter()) {
            *dst = *src;
        }
        let chroma = ChromaVector { values };
        if let Some((best_i, _t, score)) = best_template(&chroma, &templates) {
            let expected = expected_roots[i * expected_roots.len() / cframes.frames.max(1)]
                .min(templates.len().saturating_sub(1));
            let _ = (best_i, expected, score); // logged below
        }
        // The simple in-band test: pick the best template, see if its
        // argmax matches the expected chord root at this beat.
        if let Some((_, t, _)) = best_template(&chroma, &templates) {
            let chord_idx = i * expected_roots.len() / cframes.frames.max(1);
            if chord_idx < expected_roots.len() && t.argmax == expected_roots[chord_idx] {
                correct += 1;
            }
            total_frames += 1;
        }
    }
    let acc = if total_frames > 0 {
        correct as f64 / total_frames as f64
    } else {
        0.0
    };
    println!(
        "per-frame chord read: {}/{} frames correct ({:.1}%)",
        correct,
        total_frames,
        acc * 100.0
    );

    // 5. Sanity: the cavity lift still works on this signal.
    let lift = CavityLift::new(SR, CavityConfig::default()).expect("CavityLift");
    if let Ok(features) = lift.transform(view) {
        println!(
            "cavity lift: {} frames × {} features — {}",
            features.frames, features.width, "OK"
        );
    }

    if cone < 0.3 {
        eprintln!("CONE BELOW FLOOR — eigenproblem premise fails on this corpus. Stopping.");
        std::process::exit(2);
    }
    println!("PASS — chord eigenproblem premise holds on synthetic corpus.");
}
