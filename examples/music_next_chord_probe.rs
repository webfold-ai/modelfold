//! Music-AI probe — measure next-chord top-1 accuracy of the
//! countlm + Markov stationary predictor on a synthetic Markov-coherent
//! chord progression.
//!
//! This is the GATE row 2 of the music-AI design (`docs/MUSIC-AI.md`):
//! prove that the closed-form predictor beats the random baseline by
//! enough to be useful as a live chord-suggestion engine. The corpus is
//! synthetic but Markov-coherent (each chord drawn from a fixed
//! transition matrix); the held-out partition is a different sample from
//! the same chain. Random baseline is 1/24 ≈ 4.2%.
//!
//! Run with `cargo run --example music_next_chord_probe -p modelfold`.

use modelfold::audio::music::{chord_label, chord_token, NextChord, NextChordConfig, VOCAB};

/// One Markov chain over the 24 chord vocabulary, with two clearly
/// dominant rules: ii → V → I in C, and I → IV → I. The progression is
/// sampled (with the long tail of other chords included to keep the
/// spectrum from collapsing) so the held-out partition has the same
/// statistics but no overlap with the training set.
fn sample_chain(rng_state: &mut u64, n: usize) -> Vec<u8> {
    // Chord tokens (key of C major + its relative minor for colour).
    let c = chord_token(0, false);
    let f = chord_token(5, false);
    let g = chord_token(7, false);
    let am = chord_token(9, true);
    let dm = chord_token(2, true);
    let em = chord_token(4, true);

    // Linear-congruential PRNG (the probe uses this for determinism; the
    // substrate is what we are measuring, not the random source).
    fn next(rng_state: &mut u64) -> u64 {
        *rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *rng_state >> 33
    }

    let mut out = Vec::with_capacity(n);
    let mut prev = c;
    for _ in 0..n {
        // Build the transition distribution from `prev`:
        //   ii-V-I in C (Am → Dm → G → C) and I-IV-I (C → F → C) are the
        //   dominant patterns; everything else gets small mass so the
        //   coupling has a non-flat spectrum.
        let p_dominant = match prev {
            t if t == am => dm as f64, // Am almost always goes to Dm
            t if t == dm => g as f64,  // Dm → G is the V
            t if t == g => 0.85,       // G → C 85%, Em 15%
            t if t == c => 0.7,        // C → F 70%, G 30%
            t if t == f => 0.9,        // F → C 90%, G 10%
            t if t == em => 0.5,
            _ => 0.0,
        };
        let r = (next(rng_state) as f64) / (u32::MAX as f64);
        let next_chord = if r < p_dominant * 0.5 {
            // primary outgoing edge: pick the canonical target by context
            match prev {
                t if t == am => dm,
                t if t == dm => g,
                t if t == g => c,
                t if t == c => f,
                t if t == f => c,
                t if t == em => c,
                _ => prev,
            }
        } else {
            // soft tail: any of the other 23 chord tokens
            let r2 = (next(rng_state) as usize) % VOCAB;
            r2 as u8
        };
        out.push(next_chord);
        prev = next_chord;
    }
    out
}

fn main() {
    // Two disjoint samples from the same chain.
    let mut rng_a = 0x1234_5678_9abc_def0u64;
    let mut rng_b = 0x0fed_cba9_8765_4321u64;
    let train_prog = sample_chain(&mut rng_a, 4_000);
    let test_prog = sample_chain(&mut rng_b, 1_000);

    // A short sanity check on the training set: show the chord distribution.
    let mut counts = [0u32; VOCAB];
    for &t in &train_prog {
        if (t as usize) < VOCAB {
            counts[t as usize] += 1;
        }
    }
    let mut sorted: Vec<(usize, u32)> = counts.iter().copied().enumerate().collect();
    sorted.sort_by_key(|b| std::cmp::Reverse(b.1));
    println!("training corpus: {} chords, top-5:", train_prog.len());
    for (i, c) in sorted.iter().take(5) {
        println!("  {} ({}): {}", chord_label(*i as u8), i, c);
    }

    let mut model = NextChord::new(NextChordConfig::default());
    model.fold(&train_prog);

    let cone = model.cone_fraction();
    println!(
        "coupling cone_fraction (r=1 over {} nodes): {:.4}",
        VOCAB, cone
    );

    // Held-out top-1 accuracy. For each chord in the test set, predict the
    // NEXT chord given the previous context. The first chord has no
    // context (empty), so we skip it.
    let mut top1_correct = 0usize;
    let mut top3_correct = 0usize;
    let mut n_pred = 0usize;
    for window in test_prog.windows(2) {
        let prev = window[0];
        let truth = window[1];
        if (prev as usize) >= VOCAB || (truth as usize) >= VOCAB {
            continue;
        }
        let pred = model.predict(&[prev], 3);
        if let Some((top, _)) = pred.first() {
            if *top == truth {
                top1_correct += 1;
            }
        }
        if pred.iter().any(|(t, _)| *t == truth) {
            top3_correct += 1;
        }
        n_pred += 1;
    }
    let top1 = if n_pred > 0 {
        top1_correct as f64 / n_pred as f64
    } else {
        0.0
    };
    let top3 = if n_pred > 0 {
        top3_correct as f64 / n_pred as f64
    } else {
        0.0
    };
    let random = 1.0 / VOCAB as f64;
    println!(
        "next-chord held-out: top-1 {:.1}% ({} / {}) — random baseline {:.1}%, lift {:.2}×",
        top1 * 100.0,
        top1_correct,
        n_pred,
        random * 100.0,
        top1 / random
    );
    println!(
        "next-chord held-out: top-3 {:.1}% ({} / {}) — random baseline {:.1}%, lift {:.2}×",
        top3 * 100.0,
        top3_correct,
        n_pred,
        (3.0 / VOCAB as f64) * 100.0,
        top3 / (3.0 / VOCAB as f64)
    );

    // Per-context inspection: show the top-3 predictions from the dominant
    // contexts in the chain.
    println!("\npredictions from canonical contexts:");
    for &(label, prev) in &[
        ("C →", chord_token(0, false)),
        ("F →", chord_token(5, false)),
        ("G →", chord_token(7, false)),
        ("Am →", chord_token(9, true)),
        ("Dm →", chord_token(2, true)),
    ] {
        let pred = model.predict(&[prev], 5);
        let line: Vec<String> = pred
            .iter()
            .map(|(t, p)| format!("{}({:.2})", chord_label(*t), p))
            .collect();
        println!("  {} {}", label, line.join("  "));
    }

    if top1 < 0.30 {
        eprintln!(
            "GATE FAIL: top-1 {:.1}% below 30% — countlm + stationary does not beat the synthetic-coherent baseline",
            top1 * 100.0
        );
        std::process::exit(2);
    }
    println!("\nPASS — next-chord top-1 above the 30% gate on synthetic corpus.");
}
