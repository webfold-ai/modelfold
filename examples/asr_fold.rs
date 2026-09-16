//! ASRFold — the real-speech rung: LibriSpeech FLAC → transcode decode → mel → mel-codes
//! → the joint fold `p(char | audio evidence)`. The same pipeline as `stt_fold` (the
//! synthetic phonetic alphabet) run on REAL speech: 73 held-out LibriSpeech utterances.
//!
//! The alignment-free read: each window's mel-code triple folds the utterance's
//! transcript CHARACTERS as labels; the utterance's posterior is the merged log-evidence
//! (the aggregate over the stream). Measured: the temporal acoustic LM's bits/frame, and
//! the acoustic character map's coverage (the transcript's chars vs the top predicted).
//!
//!   cargo run --release --example asr_fold [--dir ~/models/librispeech] [--k K]

use modelfold::arch::token_countlm::TokenCountLM;
use modelfold::media::mel::mel_frames;
use modelfold::quant::veccode::VecCodebook;
use std::time::Instant;

const SR: u32 = 16_000;
const N_FFT: usize = 512;
const HOP: usize = 160;
const N_MELS: usize = 80;
const WIN: usize = 5; // the acoustic window: 50 ms of context per decision

/// The character alphabet: lowercase + space + the apostrophe (the LibriSpeech surface).
fn char_vocab() -> Vec<char> {
    let mut v: Vec<char> = ('a'..='z').collect();
    v.push(' ');
    v.push('\'');
    v
}

fn char_code(c: char) -> u32 {
    match c {
        'a'..='z' => c as u32 - 'a' as u32,
        ' ' => 26,
        '\'' => 27,
        _ => 26,
    }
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
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "~/models/librispeech".to_string());
    let dir = dir.replace('~', &std::env::var("HOME").unwrap_or_default());
    let k: usize = std::env::var("K")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let n_tr = 2200usize;
    let t0 = Instant::now();

    // decode the corpus: flac → pcm → mel frames
    let mut frames: Vec<Vec<f32>> = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    for i in 0..2703 {
        let path = format!("{dir}/audio/{i}.flac");
        let data = std::fs::read(&path).expect("flac");
        let (samples, sr, _, _) = transcode::flac::decode(&data).expect("decode");
        if sr != SR {
            continue;
        }
        let pcm: Vec<f32> = samples.iter().map(|&s| s as f32 / 32768.0).collect();
        frames.push(mel_frames(&pcm, SR, N_FFT, HOP, N_MELS));
        texts.push(std::fs::read_to_string(format!("{dir}/txt/{i}.txt")).expect("txt"));
    }
    let n = frames.len();
    println!("──────────────────────────────────────────────────────");
    println!("ASRFold — real speech (LibriSpeech): FLAC → mel → the fold");
    println!(
        "  {n} utterances @ 16 kHz | {n_tr} train + {} eval | K={k} mel-codes",
        n - n_tr
    );

    // the mel-code alphabet over the training frames
    let mut flat: Vec<f32> = Vec::new();
    for fr in frames.iter().take(n_tr) {
        for (fi, v) in fr.chunks(N_MELS).enumerate() {
            if fi % 8 == 0 {
                flat.extend_from_slice(v);
            }
        }
    }
    let cb = VecCodebook::fit(&flat, N_MELS, k, 6);
    let codes_of = |fr: &[f32]| -> Vec<u32> { fr.chunks(N_MELS).map(|v| cb.assign(v)).collect() };

    // the temporal acoustic LM: bits/frame held-out (real speech's own structure)
    let mut lm_ac = TokenCountLM::new(4, k);
    for fr in frames.iter().take(n_tr) {
        let codes = codes_of(fr);
        for w in codes.windows(4) {
            lm_ac.fold_labeled(&w[..3], w[3], 1);
        }
    }
    let r_ac = lm_ac.reader();
    let (mut bits, mut nf) = (0.0f64, 0usize);
    for fr in frames.iter().skip(n_tr) {
        let codes = codes_of(fr);
        for w in codes.windows(4) {
            bits += -r_ac.prob(&w[..3], w[3]).max(1e-9).log2();
            nf += 1;
        }
    }
    println!(
        "  acoustic LM: {:.3} bits/frame held-out (uniform {:.1})",
        bits / nf as f64,
        (k as f64).log2()
    );

    let vocab = char_vocab();
    let n_labels = vocab.len() + 1; // blank + chars
                                    // ── the RIDGE acoustic head: RandomLayer lift over the CONTINUOUS mel window
                                    //    (no codebook loss) + the closed-form ridge regressing the CTC occupancy γ̂ —
                                    //    the CTC fixed point `softmax = γ̂` (ctc.rs's G4 collapse). ──
    let lift = modelfold::arch::foldnet::RandomLayer::new(WIN * N_MELS, 512, 3);
    let mut trainer = modelfold::foldtrain::FoldTrainer::new(512, n_labels, 1e-3, true);
    let mut sumf = vec![0.0f64; 512];
    let mut sqf = vec![0.0f64; 512];
    let mut n_rows = 0usize;
    let mut batch: Vec<f32> = Vec::new();
    let mut ys: Vec<f32> = Vec::new();
    let mut flush = |lift: &modelfold::arch::foldnet::RandomLayer,
                     trainer: &mut modelfold::foldtrain::FoldTrainer,
                     batch: &mut Vec<f32>,
                     ys: &mut Vec<f32>,
                     sumf: &mut Vec<f64>,
                     sqf: &mut Vec<f64>,
                     n_rows: &mut usize| {
        if batch.is_empty() {
            return;
        }
        let rows = batch.len() / (WIN * N_MELS);
        let feats = lift.map(batch, rows);
        for r in 0..rows {
            for i in 0..512 {
                let v = feats[r * 512 + i] as f64;
                sumf[i] += v;
                sqf[i] += v * v;
            }
        }
        trainer.fold(&feats, ys, rows);
        *n_rows += rows;
        batch.clear();
        ys.clear();
    };
    // seed: the uniform-pitch one-hot occupancy
    for (i, fr) in frames.iter().enumerate().take(n_tr) {
        let chars: Vec<usize> = texts[i]
            .chars()
            .filter(|&c| char_code(c) < 28)
            .map(|c| char_code(c) as usize + 1)
            .collect();
        if chars.is_empty() || fr.len() / N_MELS < WIN {
            continue;
        }
        let n_frames = fr.len() / N_MELS;
        for t in 0..n_frames.saturating_sub(WIN - 1) {
            let win: Vec<f32> = fr[t * N_MELS..(t + WIN) * N_MELS].to_vec();
            let c =
                chars[(t * chars.len() / n_frames.saturating_sub(WIN - 1)).min(chars.len() - 1)];
            batch.extend_from_slice(&win);
            let mut y = vec![0.0f32; n_labels];
            y[c] = 1.0;
            ys.extend_from_slice(&y);
        }
        if batch.len() > 200_000 {
            flush(
                &lift,
                &mut trainer,
                &mut batch,
                &mut ys,
                &mut sumf,
                &mut sqf,
                &mut n_rows,
            );
        }
    }
    flush(
        &lift,
        &mut trainer,
        &mut batch,
        &mut ys,
        &mut sumf,
        &mut sqf,
        &mut n_rows,
    );
    let norm: (Vec<f64>, Vec<f64>) = (
        (0..512).map(|i| sumf[i] / n_rows.max(1) as f64).collect(),
        (0..512)
            .map(|i| {
                let m = sumf[i] / n_rows.max(1) as f64;
                1.0 / ((sqf[i] / n_rows.max(1) as f64 - m * m).max(1e-3)).sqrt()
            })
            .collect(),
    );
    let mut head = trainer.solve(None);
    // the EM: predict → ctc γ̂ → re-fold weighted → iterate
    for it in 0..4 {
        let mut trainer2 = modelfold::foldtrain::FoldTrainer::new(512, n_labels, 1e-3, true);
        let mut n2 = 0usize;
        for (i, fr) in frames.iter().enumerate().take(n_tr) {
            let chars: Vec<usize> = texts[i]
                .chars()
                .filter(|&c| char_code(c) < 28)
                .map(|c| char_code(c) as usize + 1)
                .collect();
            if chars.is_empty() || fr.len() / N_MELS < WIN {
                continue;
            }
            let n_frames = fr.len() / N_MELS;
            let mut logits: Vec<Vec<f64>> = Vec::new();
            let mut wins: Vec<Vec<f32>> = Vec::new();
            for t in 0..n_frames.saturating_sub(WIN - 1) {
                let win: Vec<f32> = fr[t * N_MELS..(t + WIN) * N_MELS].to_vec();
                let mut feats = lift.map(&win, 1);
                for i in 0..512 {
                    feats[i] = ((feats[i] as f64 - norm.0[i]) * norm.1[i]) as f32;
                }
                let lg = head.predict(&feats, 1);
                logits.push(lg);
                wins.push(win);
            }
            if logits.len() < 2 {
                continue;
            }
            let gamma = modelfold::text::ctc::ctc_targets(&logits, &chars);
            for (t, win) in wins.iter().enumerate() {
                batch.extend_from_slice(win);
                for k in 0..n_labels {
                    ys.push(gamma[t][k] as f32);
                }
                n2 += 1;
                if batch.len() > 200_000 {
                    let rows = batch.len() / (WIN * N_MELS);
                    let feats = lift.map(&batch, rows);
                    trainer2.fold(&feats, &ys, rows);
                    batch.clear();
                    ys.clear();
                }
            }
        }
        if !batch.is_empty() {
            let rows = batch.len() / (WIN * N_MELS);
            let feats = lift.map(&batch, rows);
            trainer2.fold(&feats, &ys, rows);
            batch.clear();
            ys.clear();
        }
        head = trainer2.solve(None);
        println!("  ridge CTC iter {it}: {n2} windows folded against γ̂");
    }
    // ── the CTC fold: the head↔γ̂ fixed point. Seed = the alignment-free bag, then:
    //    align (ctc_targets → per-frame occupancy γ̂) → re-fold (window → label) WEIGHTED
    //    by γ̂ → iterate. Greedy decode collapses repeats and strips blanks. ──
    const BLANK: usize = 0;
    let vocab = char_vocab();
    let n_labels = vocab.len() + 1; // blank + chars
    let n2_max = n - n_tr;
    // greedy decode: argmax per frame → collapse repeats → strip blanks → the transcript
    let mut decoded: Vec<String> = Vec::new();
    for (i, fr) in frames.iter().enumerate().skip(n_tr) {
        let codes = codes_of(fr);
        let mut out: Vec<char> = Vec::new();
        let mut prev: usize = n_labels;
        for t in 0..fr.len() / N_MELS - WIN + 1 {
            let win: Vec<f32> = fr[t * N_MELS..(t + WIN) * N_MELS].to_vec();
            let mut feats = lift.map(&win, 1);
            for i in 0..512 {
                feats[i] = ((feats[i] as f64 - norm.0[i]) * norm.1[i]) as f32;
            }
            let lg = head.predict(&feats, 1);
            let mx = lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = lg.iter().map(|&v| (v - mx).exp()).sum();
            let probs: Vec<f64> = lg.iter().map(|&v| (v - mx).exp() / z).collect();
            let mut best = BLANK;
            let mut bp = 0.0f64;
            for (c, &pr) in probs.iter().enumerate() {
                if pr > bp {
                    bp = pr;
                    best = c;
                }
            }
            if best == BLANK || best == prev {
                continue; // collapse repeats + blanks
            }
            prev = best;
            if best - 1 < vocab.len() {
                out.push(vocab[best - 1]);
            }
        }
        decoded.push(out.into_iter().collect());
    }

    // char accuracy: the Levenshtein edit distance — the standard CER
    fn lev(a: &[char], b: &[char]) -> usize {
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        for (i, &ca) in a.iter().enumerate() {
            let mut cur = vec![i + 1; b.len() + 1];
            for (j, &cb) in b.iter().enumerate() {
                cur[j + 1] = (cur[j] + 1)
                    .min(prev[j + 1] + 1)
                    .min(prev[j] + usize::from(ca != cb));
            }
            prev = cur;
        }
        prev[b.len()]
    }
    let (mut dist, mut ref_len) = (0usize, 0usize);
    for (i, _) in frames.iter().enumerate().skip(n_tr) {
        let a: Vec<char> = texts[i].chars().filter(|&c| char_code(c) < 28).collect();
        let b: Vec<char> = decoded[i - n_tr].chars().collect();
        dist += lev(&a, &b);
        ref_len += a.len();
    }
    println!(
        "  greedy decode: {:.1}% char accuracy (1 − CER, Levenshtein) on {} held-out utterances",
        100.0 * (ref_len.saturating_sub(dist)) as f64 / ref_len.max(1) as f64,
        n2_max
    );
    for (i, fr) in frames.iter().enumerate().skip(n_tr).take(3) {
        let _ = fr;
        println!("    ref:  {}", texts[i].trim());
        println!("    dec:  {}", decoded[i - n_tr]);
    }
    let seed_kb = head.weight.len() as f64 * 8.0 / 1024.0;
    println!(
        "  fold {:.1} s | ridge head {seed_kb:.0} KB | RSS {} KB",
        t0.elapsed().as_secs_f64(),
        rss_kb()
    );
    println!("──────────────────────────────────────────────────────");
}
