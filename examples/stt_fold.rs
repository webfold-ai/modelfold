//! STTFold — the audio modality's first rung: mel → mel-code stream → the joint fold
//! `p(word | audio ctx)` — speech recognition as the fold, on a synthetic phonetic
//! alphabet (8 tone-pattern "words" — the honest first measurement before real speech
//! data). The mel frontend (`modelfold::media::mel`) is the missing primitive between
//! transcode's decoders and the fold's models; the suffix filtration rides the TIME
//! axis (the utterance's trailing mel codes as the context).
//!
//!   cargo run --release --example stt_fold [--words N] [--k K] [--ctx K]

use modelfold::arch::token_countlm::TokenCountLM;
use modelfold::media::mel::{mel_frames, tone};
use modelfold::quant::veccode::VecCodebook;
use std::time::Instant;

fn rnd(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}
fn unit(s: &mut u64) -> f32 {
    (rnd(s) >> 40) as f32 / 16_777_216.0
}

const SR: u32 = 16_000;
const N_WORDS: usize = 8;

/// A "word": a pattern of 2–3 tones (freq, dur) — the synthetic phonetic alphabet.
fn gen_utterance(seed: u64) -> (Vec<f32>, u32) {
    let mut s = seed.max(1);
    let word = (rnd(&mut s) % N_WORDS as u64) as u32;
    // each word's tone pattern: freq base + the word's digits + a rhythm
    let base = 220.0 + word as f64 * 110.0;
    let n_tones = 2 + (rnd(&mut s) % 2) as usize;
    let mut pcm: Vec<f32> = Vec::new();
    for t in 0..n_tones {
        let freq = base * (1.0 + 0.12 * t as f64 + (unit(&mut s) as f64 * 0.1 - 0.05));
        let dur = 0.18 + 0.06 * ((word + t as u32) % 3) as f64;
        pcm.extend(tone(freq, dur, SR));
        pcm.extend(tone(0.0, 0.05, SR)); // the inter-tone gap (silence)
    }
    (pcm, word)
}

fn rss_kb() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest
                .trim()
                .split_whitespace()
                .next()
                .and_then(|n| n.parse().ok())
                .unwrap_or(0);
        }
    }
    0
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut n_utts = 2000usize;
    let mut k = 128usize;
    let mut ctx = 96usize;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--words" => n_utts = args.next().and_then(|v| v.parse().ok()).unwrap_or(n_utts),
            "--k" => k = args.next().and_then(|v| v.parse().ok()).unwrap_or(k),
            "--ctx" => ctx = args.next().and_then(|v| v.parse().ok()).unwrap_or(ctx),
            _ => {}
        }
    }
    let n_tr = n_utts * 8 / 10;
    let t0 = Instant::now();

    // the mel frontend over the corpus → the mel-code alphabet
    let (n_fft, hop, n_mels) = (512usize, 160usize, 40usize);
    let mut flat: Vec<f32> = Vec::new();
    let mut frames_of = Vec::new();
    for i in 0..n_tr {
        let (pcm, _) = gen_utterance(0xA10D + i as u64 * 0x9E37);
        let fr = mel_frames(&pcm, SR, n_fft, hop, n_mels);
        frames_of.push(fr.clone());
        for (fi, v) in fr.chunks(n_mels).enumerate() {
            if fi % 8 == 0 {
                flat.extend_from_slice(v);
            }
        }
    }
    let cb = VecCodebook::fit(&flat, n_mels, k, 6);
    let codes_of = |fr: &[f32]| -> Vec<u32> { fr.chunks(n_mels).map(|v| cb.assign(v)).collect() };
    println!("──────────────────────────────────────────────────────");
    println!("STTFold — the audio rung: mel → mel-codes → p(word | audio ctx)");
    println!("  {n_tr} train + {} eval utterances × {N_WORDS} words | K={k} mel-codes | ctx {ctx} frames", n_utts - n_tr);

    // the temporal LM: bits/frame held-out (the audio structure the fold captures)
    let mut lm_frames = TokenCountLM::new(4, k);
    for i in 0..n_tr {
        let codes = codes_of(&frames_of[i]);
        for f in 3..codes.len() {
            lm_frames.fold_labeled(&codes[f - 3..f], codes[f], 1);
        }
    }
    let r_fr = lm_frames.reader();
    let (mut bits, mut n) = (0.0f64, 0usize);
    for i in n_tr..n_utts {
        let (pcm, _) = gen_utterance(0xA10D + i as u64 * 0x9E37);
        let codes = codes_of(&mel_frames(&pcm, SR, n_fft, hop, n_mels));
        for f in 3..codes.len() {
            bits += -r_fr.prob(&codes[f - 3..f], codes[f]).max(1e-9).log2();
            n += 1;
        }
    }
    println!("  temporal LM: {:.3} bits/frame held-out (uniform {:.1}) — the audio's own structure folds",
        bits / n as f64, (k as f64).log2());

    // the ASR joint fold: the TRANSITION evidence — adjacent code triples (the tone
    // sequence); the utterance is the MERGED log-evidence over its windows (the
    // two-memory read — the suffix filtration needs repetition, the utterance
    // aggregate needs the merge).
    let mut lm_word = TokenCountLM::new(3, N_WORDS);
    for i in 0..n_tr {
        let (pcm, word) = gen_utterance(0xA10D + i as u64 * 0x9E37);
        let codes = codes_of(&mel_frames(&pcm, SR, n_fft, hop, n_mels));
        let start = codes
            .iter()
            .position(|&c| c != codes[0])
            .unwrap_or(0)
            .min(codes.len().saturating_sub(1));
        for w in codes[start..].windows(3) {
            lm_word.fold_labeled(&w, word, 1);
        }
    }
    let t_fold = t0.elapsed();
    let r_word = lm_word.reader();
    let (mut hits, mut n2) = (0usize, 0usize);
    for i in n_tr..n_utts {
        let (pcm, word) = gen_utterance(0xA10D + i as u64 * 0x9E37);
        let codes = codes_of(&mel_frames(&pcm, SR, n_fft, hop, n_mels));
        let start = codes
            .iter()
            .position(|&c| c != codes[0])
            .unwrap_or(0)
            .min(codes.len().saturating_sub(1));
        // the utterance's posterior: argmax Σ log p(word | adjacent code triple)
        let mut scores = vec![0.0f64; N_WORDS];
        for w in codes[start..].windows(3) {
            if w[0] == w[1] && w[1] == w[2] && w[0] == 0 {
                continue; // pure-silence triples carry no word evidence
            }
            let s = r_word.read(w);
            for (ww, pr) in r_word.probs(&s) {
                scores[ww as usize] += pr.max(1e-12).ln();
            }
        }
        let best = (0..N_WORDS)
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap() as u32;
        if best == word {
            hits += 1;
        }
        n2 += 1;
    }
    let acc = hits as f64 / n2 as f64;
    println!(
        "  ASR (p(word | mel-code ctx)): {:.1}% held-out word accuracy (chance {:.0}%)",
        100.0 * acc,
        100.0 / N_WORDS as f64
    );
    println!(
        "  fold {:.2} s | seed {:.1} KB | RSS {} KB",
        t_fold.as_secs_f64(),
        r_word.size_bytes() as f64 / 1024.0,
        rss_kb()
    );
    println!("──────────────────────────────────────────────────────");
}
