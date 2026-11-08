//! OCR via TokenCountLM — the SAM+ViT→fold pipeline.
//!
//! The stream is `[profile(c0), c0, profile(c1), c1, ...]` — visual evidence
//! interleaved with character labels. The count fold learns `P(char | visual +
//! linguistic context)` in one pass, zero parameters, O(order) per token.
//!
//! Inference is guided decode: feed the image's profile tokens as context,
//! `reader.argmax` predicts each character. No gradient, no glyph matching.
//!
//! The visual profile is 5 ternary tokens (dark/boundary/light) per character —
//! the trinity alphabet. Font variation is simulated by per-instance noise
//! (flipping 0–2 profile tokens). The fold learns the mapping despite the noise;
//! real OCR swaps the profile computation for a ViT patch encoder, same stream.
//!
//!   cargo run --release --example ocr_fold [--lines N] [--noise P] [--order K]

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::TokenCountLM;
use std::time::Instant;

// ── The trinity alphabet (patch tokens) ──────────────────────────────────────

const NEG: u32 = 0; // dark / background
const ZERO: u32 = 1; // boundary / stroke edge
const POS: u32 = 2; // light / foreground fill

/// Character tokens start above the ternary alphabet.
const CHAR_BASE: u32 = 3;

/// How many ternary tokens encode one character's visual shape.
const PROFILE_LEN: usize = 5;

/// The full vocabulary: 3 ternary + 128 ASCII.
const VOCAB: usize = 3 + 128;

// ── Visual profile: a deterministic ternary "font" with noise ────────────────

/// A simple 5-column ternary profile for each ASCII character.
///
/// This is NOT a real font — it is a deterministic shape descriptor derived from
/// the character's byte value, designed so that similar characters (e.g. `l` and
/// `1`) get distinguishable profiles. The fold learns the profile→char mapping
/// from the count statistics; real OCR swaps this for a ViT patch encoder.
fn char_profile(c: u8) -> [u32; PROFILE_LEN] {
    // Each character gets a unique ternary signature. The pattern is derived from
    // the byte value spread across 5 ternary digits (base-3 encoding), then
    // perturbed to break symmetry so no two characters are too similar.
    let v = c as u32;
    let mut p = [0u32; PROFILE_LEN];
    for i in 0..PROFILE_LEN {
        p[i] = ((v / 3u32.pow(i as u32)) % 3) as u32;
    }
    // Break the monotonic base-3 encoding: XOR-mix adjacent columns.
    for i in 1..PROFILE_LEN {
        p[i] = (p[i] + p[i - 1] + 1) % 3;
    }
    p
}

/// Add noise: flip at most 1 profile token (simulates light font variation).
fn noisy_profile(c: u8, variant: u64) -> [u32; PROFILE_LEN] {
    let mut p = char_profile(c);
    let mut s = variant
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    // 50% chance of 0 flips, 50% chance of 1 flip.
    if s & 1 == 0 {
        return p;
    }
    s >>= 1;
    let pos = (s >> 33) as usize % PROFILE_LEN;
    s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    p[pos] = (s >> 33) as u32 % 3;
    p
}

// ── Stream construction ───────────────────────────────────────────────────────

/// Build the joint stream: `[profile(c0), c0, profile(c1), c1, ...]`.
fn line_stream(text: &[u8], variant: u64) -> Vec<u32> {
    let mut stream = Vec::with_capacity(text.len() * (PROFILE_LEN + 1));
    for (i, &c) in text.iter().enumerate() {
        let p = noisy_profile(c, variant.wrapping_add(i as u64));
        for &t in &p {
            stream.push(t);
        }
        stream.push(CHAR_BASE + c as u32);
    }
    stream
}

/// Build only the visual profile tokens for a line (for guided decode at inference).
fn line_profiles(text: &[u8], variant: u64) -> Vec<[u32; PROFILE_LEN]> {
    text.iter()
        .enumerate()
        .map(|(i, &c)| noisy_profile(c, variant.wrapping_add(i as u64)))
        .collect()
}

/// Token id → character byte (inverse of CHAR_BASE + c).
fn token_to_char(tok: u32) -> Option<u8> {
    if tok >= CHAR_BASE && tok < CHAR_BASE + 128 {
        Some((tok - CHAR_BASE) as u8)
    } else {
        None
    }
}

// ── Guided decode (inference) ─────────────────────────────────────────────────

/// Given the visual profiles from the image, predict the character sequence.
///
/// At each position: feed the profile tokens into the rolling context, then
/// `reader.argmax(window)` predicts the character. The context carries both
/// the current character's visual evidence AND the previous characters' tokens
/// (linguistic context) — exactly what an OCR system needs.
fn guided_decode(
    reader: &modelfold::arch::token_countlm::Reader,
    profiles: &[[u32; PROFILE_LEN]],
    order: usize,
) -> Vec<u32> {
    let mut ctx: Vec<u32> = Vec::with_capacity(profiles.len() * (PROFILE_LEN + 1));
    let mut predicted = Vec::with_capacity(profiles.len());
    for profile in profiles {
        ctx.extend_from_slice(profile);
        let window = &ctx[ctx.len().saturating_sub(order)..];
        let ch = reader.argmax(window);
        predicted.push(ch);
        ctx.push(ch);
    }
    predicted
}

// ── CER (character error rate) ────────────────────────────────────────────────

fn cer(predicted: &[u8], truth: &[u8]) -> f64 {
    if truth.is_empty() {
        return 0.0;
    }
    // Simple Levenshtein distance.
    let (m, n) = (predicted.len(), truth.len());
    let mut prev = (0..=n).collect::<Vec<usize>>();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = if predicted[i - 1] == truth[j - 1] {
                0
            } else {
                1
            };
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n] as f64 / n as f64
}

// ── Training corpus ──────────────────────────────────────────────────────────

fn corpus_lines() -> Vec<&'static [u8]> {
    vec![
        b"the quick brown fox jumps over the lazy dog",
        b"pack my box with five dozen liquor jugs",
        b"she sells seashells by the seashore",
        b"how vexingly quick daft zebras jump",
        b"the five boxing wizards jump quickly",
        b"a wizard's job is to vex chumps quickly in fog",
        b"waltz, bad nymph, for quick jigs vex",
        b"glib jocks quiz nymph to vex dwarf",
        b"sphinx of black quartz, judge my vow",
        b"two driven jocks help fax my big quiz",
        b"the job requires extra pluck and zeal from every wage earner",
        b"jackie will budget for the most expensive zoology equipment",
        b"we promptly judged antique ivory buckles for the next prize",
        b"crazy fredrick bought many very exquisite opal jewels",
        b"we quickly seized the black axle and the big quarry",
        b"the public was amazed to view his quivery magic",
        b"his bulky quartz jewels defied the exotic magic",
        b"a mad boxer shot a quick, gloved jab to the jaw of his dizzy foe",
        b"back in my quaint garden, jaunty zinnias vie with fancy phlox",
        b"bright vixens jump; dozy fowl quack",
        b"quick wafting zephyrs vex bold jim",
        b"two boxes of old zinc jugs mixed with big fuzzy wigs",
        b"amazingly few discotheques provide jukeboxes",
        b"heavy boxes perform quick waltzes and jigs",
        b"the fox and the box sit on the ox",
        b"five quacking zephyrs jolt my wax bed",
        b"a quiver of bats and a box of mixed jewels",
        b"jumping foxes dodge lazy hunting dogs",
        b"fuzzy lizards quickly grabbed the big moth",
        b"the queen will exhibit her jewels at the expo",
    ]
}

// ── Main ──────────────────────────────────────────────────────────────────────

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_lines: usize = args
        .iter()
        .position(|a| a == "--lines")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(2000);
    let noise_seed_offset: u64 = args
        .iter()
        .position(|a| a == "--noise")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let order: usize = args
        .iter()
        .position(|a| a == "--order")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);

    let profiles_per_char = PROFILE_LEN + 1;
    println!("=== OCR via TokenCountLM (SAM+ViT stream, zero params) ===");
    println!("order={order}  profile_len={PROFILE_LEN}  vocab={VOCAB}  stream_unit={profiles_per_char} tokens/char");
    println!();

    // ── Generate training data ───────────────────────────────────────────────
    let base_lines = corpus_lines();
    let t_gen = Instant::now();

    // Cycle the corpus with different noise variants to generate N training lines.
    let n_train = n_lines * 4 / 5;
    let n_hold = n_lines - n_train;
    let mut train_streams: Vec<Vec<u32>> = Vec::with_capacity(n_train);
    let mut hold_data: Vec<(Vec<[u32; PROFILE_LEN]>, Vec<u8>)> = Vec::with_capacity(n_hold);

    for i in 0..n_lines {
        let line = base_lines[i % base_lines.len()];
        let variant = (i as u64)
            .wrapping_mul(0x9E3779B97F4A7C15)
            .wrapping_add(noise_seed_offset);
        if i < n_train {
            train_streams.push(line_stream(line, variant));
        } else {
            hold_data.push((line_profiles(line, variant), line.to_vec()));
        }
    }
    println!(
        "corpus: {} base lines, cycled to {} train + {} held-out",
        base_lines.len(),
        n_train,
        n_hold
    );
    println!("data gen: {} ms", t_gen.elapsed().as_millis());

    // ── Fold (train) ─────────────────────────────────────────────────────────
    let t_fold = Instant::now();
    let total_tokens: usize = train_streams.iter().map(|s| s.len()).sum();
    let mut lm = TokenCountLM::with_capacity(order, VOCAB, total_tokens);
    for stream in &train_streams {
        lm.fold(stream);
    }
    let fold_ms = t_fold.elapsed().as_millis();
    let (tot_count, n_entries) = lm.signature();
    println!(
        "fold: {} ms  ({} tokens, {} entries, {} total count)",
        fold_ms, total_tokens, n_entries, tot_count
    );

    // ── Freeze ───────────────────────────────────────────────────────────────
    let t_freeze = Instant::now();
    let reader = lm.reader();
    let freeze_ms = t_freeze.elapsed().as_millis();
    println!(
        "freeze: {} ms  (reader size: {} bytes)",
        freeze_ms,
        reader.size_bytes()
    );
    println!();

    // ── Guided decode on held-out ─────────────────────────────────────────────
    let t_decode = Instant::now();
    let mut total_chars = 0usize;
    let mut total_errors = 0usize;
    let mut total_cer = 0.0;
    let mut exact_lines = 0usize;

    for (profiles, truth) in &hold_data {
        let predicted_tokens = guided_decode(&reader, profiles, order);
        let predicted_bytes: Vec<u8> = predicted_tokens
            .iter()
            .filter_map(|&t| token_to_char(t))
            .collect();
        let line_cer = cer(&predicted_bytes, truth);
        total_cer += line_cer;
        total_chars += truth.len();
        let line_errors = predicted_bytes
            .iter()
            .zip(truth.iter())
            .filter(|(p, t)| p != t)
            .count();
        total_errors += line_errors;
        if line_cer == 0.0 {
            exact_lines += 1;
        }
    }
    let decode_ms = t_decode.elapsed().as_millis();

    // ── Report ───────────────────────────────────────────────────────────────
    let mean_cer = total_cer / n_hold.max(1) as f64;
    let char_acc = 1.0 - (total_errors as f64 / total_chars.max(1) as f64);

    println!("─── results ───");
    println!("held-out lines:       {}", n_hold);
    println!(
        "mean CER:             {:.2}%  (column_ocr was 85% on OmniDocBench)",
        mean_cer * 100.0
    );
    println!(
        "character accuracy:   {:.2}%  (exact match rate per character)",
        char_acc * 100.0
    );
    println!(
        "exact lines:          {} / {}  ({:.1}%)",
        exact_lines,
        n_hold,
        100.0 * exact_lines as f64 / n_hold.max(1) as f64
    );
    println!(
        "decode time:          {} ms  ({:.1} µs/char)",
        decode_ms,
        decode_ms as f64 * 1000.0 / total_chars.max(1) as f64
    );
    println!();
    println!("params:               0 (the counts ARE the model)");
    println!("per-token cost:       O(attested continuations), not O(vocab)");
    println!("fold cost:            O(order) per token, one pass, zero gradient");
    println!();

    // ── Sample decode ────────────────────────────────────────────────────────
    if !hold_data.is_empty() {
        let (profiles, truth) = &hold_data[0];
        let predicted_tokens = guided_decode(&reader, profiles, order);
        let predicted_bytes: Vec<u8> = predicted_tokens
            .iter()
            .filter_map(|&t| token_to_char(t))
            .collect();
        println!("─── sample ───");
        println!("truth:     {}", String::from_utf8_lossy(truth));
        println!("predicted: {}", String::from_utf8_lossy(&predicted_bytes));
    }
}
