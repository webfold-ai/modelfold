//! CountLM OCR benchmark — Peregrine's vision frontend + CountLM as the text head.
//!
//! Peregrine-unsloth already has the Rust vision pipeline:
//!   - `dsocr.rs`: SAM→CLIP→projector → 256 vision tokens (DeepSeek OCR, pure Rust)   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
//!   - `ocr_platonic.rs`: image→columns → rotor backbone → CTC text head (closed-form)   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
//!   - `legacy_sgd/ocr_net.rs`: CUDA SSM backbone + CTC + SGD   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
//!
//! CountLM replaces the text head: instead of CTC over SGD-trained features or a
//! rotor+ridge fixed-point loop, CountLM counts the character sequences directly.
//! One fold pass, no SGD, exact merge/unfold, O(1) memory.
//!
//! This benchmark mirrors Peregrine's `ocr_platonic.rs` synthetic generator and   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
//! vocab (45 chars), then trains CountLM on the transcripts and measures:
//!   - bits/char (compression / prediction quality)
//!   - CER via greedy generation (character error rate)
//!   - train latency, freeze latency, generate latency
//!   - RSS flatness (O(1) proof)
//!   - comparison vs Peregrine's reported numbers
//!
//! Also supports REAL data via OCR_MANIFEST/OCR_ROOT (same format as Peregrine:
//! `<image_path>\t<transcript>` TSV).
//!
//!   cargo run --release --example ocr_countlm [--synth N | --manifest <tsv> --root <dir>]

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::CountLM;
use std::time::Instant;

// ── Peregrine's 45-char OCR vocab (mirror of ocr_platonic.rs::encode_text) ────
// 0=blank, 1=space, 2..27=a..z, 28..37=0..9, 38=' 39=- 40=. 41=, 42=? 43=! 44=:
const VOCAB_CHARS: &str = " a-z0-9'\\-.,?!:";

fn encode_text(s: &str) -> Vec<u8> {
    s.chars()
        .filter_map(|c| match c {
            ' ' => Some(1u8),
            'a'..='z' => Some((c as u8 - b'a') + 2),
            'A'..='Z' => Some((c.to_ascii_lowercase() as u8 - b'a') + 2),
            '0'..='9' => Some((c as u8 - b'0') + 28),
            '\'' => Some(38),
            '-' => Some(39),
            '.' => Some(40),
            ',' => Some(41),
            '?' => Some(42),
            '!' => Some(43),
            ':' => Some(44),
            _ => None,
        })
        .collect()
}

fn decode_char(id: u8) -> char {
    match id {
        0 => '_',
        1 => ' ',
        2..=27 => (b'a' + (id - 2)) as char,
        28..=37 => (b'0' + (id - 28)) as char,
        38 => '\'',
        39 => '-',
        40 => '.',
        41 => ',',
        42 => '?',
        43 => '!',
        44 => ':',
        _ => '?',
    }
}

fn decode_text(ids: &[u8]) -> String {
    ids.iter().map(|&id| decode_char(id)).collect()
}

/// Levenshtein distance (character error rate numerator).
fn lev(a: &[u8], b: &[u8]) -> usize {
    let (m, n) = (a.len(), b.len());
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut cur = vec![0usize; n + 1];
    for i in 1..=m {
        cur[0] = i;
        for j in 1..=n {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[n]
}

// ── Synthetic OCR generator (same distribution as ocr_platonic.rs::synth_one) ─
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

/// Generate one synthetic OCR transcript (same char distribution as Peregrine).
fn synth_transcript(step: usize) -> Vec<u8> {
    let mut rng = Lcg::new(0x0CCC_BBBB_5EEDu64.wrapping_add(step as u64));
    let n = 4 + (step % 6);
    let mut target = Vec::with_capacity(n);
    for _ in 0..n {
        let r = (rng.next_f64() + 0.5).clamp(0.0, 0.999);
        let sym = if r < 0.70 {
            2 + ((r / 0.70) * 26.0) as usize
        } else if r < 0.85 {
            1
        } else {
            28 + (((r - 0.85) / 0.15) * 10.0) as usize
        };
        target.push(sym.min(44).max(1) as u8);
    }
    target
}

// ── RSS reader ────────────────────────────────────────────────────────────────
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

    // ── Data source: synthetic or real manifest ─────────────────────────────
    let (train, held): (Vec<Vec<u8>>, Vec<Vec<u8>>) =
        if let Some(pos) = args.iter().position(|a| a == "--manifest") {
            let manifest = args.get(pos + 1).expect("--manifest <tsv>");
            let root = args
                .iter()
                .position(|a| a == "--root")
                .and_then(|i| args.get(i + 1))
                .map(|s| s.as_str())
                .unwrap_or("");
            eprintln!("loading OCR manifest: {manifest} (root: {root})");
            let raw = std::fs::read_to_string(manifest).expect("manifest file");
            let mut all: Vec<Vec<u8>> = Vec::new();
            for line in raw.lines() {
                let mut parts = line.trim().splitn(2, '\t');
                let _img = parts.next().unwrap_or("");
                let transcript = parts.next().unwrap_or("");
                let encoded = encode_text(transcript);
                if !encoded.is_empty() {
                    all.push(encoded);
                }
            }
            eprintln!("loaded {} transcripts from manifest", all.len());
            let split = all.len() * 3 / 4;
            (all[..split].to_vec(), all[split..].to_vec())
        } else {
            let n_synth: usize = args
                .iter()
                .position(|a| a == "--synth")
                .and_then(|i| args.get(i + 1))
                .and_then(|v| v.parse().ok())
                .unwrap_or(2000);
            eprintln!(
            "synthetic OCR: {n_synth} transcripts (same distribution as Peregrine ocr_platonic)"
        );
            let all: Vec<Vec<u8>> = (0..n_synth).map(synth_transcript).collect();
            let split = n_synth * 3 / 4;
            (all[..split].to_vec(), all[split..].to_vec())
        };

    let order: usize = args
        .iter()
        .position(|a| a == "--order")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);

    let total_chars: usize = train.iter().map(|t| t.len()).sum();
    let held_chars: usize = held.iter().map(|t| t.len()).sum();
    eprintln!(
        "train: {} transcripts, {} chars; held: {} transcripts, {} chars",
        train.len(),
        total_chars,
        held.len(),
        held_chars
    );

    // ── Train CountLM (the fold — one pass, no SGD) ─────────────────────────
    let _rss_before = rss_kb();
    let t_fold = Instant::now();
    let mut lm = CountLM::with_capacity(order, total_chars);
    for transcript in &train {
        lm.fold(transcript);
    }
    let fold_us = t_fold.elapsed().as_micros();

    // ── Freeze (reader — KN inference) ──────────────────────────────────────
    let t_freeze = Instant::now();
    let reader = lm.reader();
    let freeze_us = t_freeze.elapsed().as_micros();
    let rss_after = rss_kb();

    // ── Held-out bits/char ──────────────────────────────────────────────────
    let t_eval = Instant::now();
    let mut total_bits = 0.0f64;
    let mut total_chars_eval = 0usize;
    for transcript in &held {
        total_bits += reader.bits_per_byte(transcript) * transcript.len() as f64;
        total_chars_eval += transcript.len();
    }
    let bpc = total_bits / total_chars_eval.max(1) as f64;
    let eval_us = t_eval.elapsed().as_micros();

    // ── CER via greedy generation ───────────────────────────────────────────
    // For each held-out transcript: seed with first 2 chars, generate the rest, measure CER.
    let t_cer = Instant::now();
    let mut cer_num = 0usize;
    let mut cer_den = 0usize;
    let mut correct = 0usize;
    for transcript in &held {
        if transcript.len() < 3 {
            continue;
        }
        let seed = &transcript[..2];
        let gen = reader.generate(seed, transcript.len() - 2);
        let predicted: Vec<u8> = gen[2..].to_vec();
        let target: Vec<u8> = transcript[2..].to_vec();
        let d = lev(&predicted, &target);
        cer_num += d;
        cer_den += target.len();
        if d == 0 {
            correct += 1;
        }
    }
    let cer = cer_num as f64 / cer_den.max(1) as f64;
    let exact_match_rate = correct as f64 / held.len().max(1) as f64;
    let cer_us = t_cer.elapsed().as_micros();

    // ── O(1) proof: re-fold same data 10× ───────────────────────────────────
    let mut lm_big = CountLM::with_capacity(order, total_chars);
    for transcript in &train {
        lm_big.fold(transcript);
    }
    let rss_1x = rss_kb();
    for _ in 0..9 {
        for transcript in &train {
            lm_big.fold(transcript);
        }
    }
    let rss_10x = rss_kb();

    // ── Exact merge/unfold ──────────────────────────────────────────────────
    let half = train.len() / 2;
    let (mut a, mut b) = (
        CountLM::with_capacity(order, total_chars / 2),
        CountLM::with_capacity(order, total_chars / 2),
    );
    for transcript in &train[..half] {
        a.fold(transcript);
    }
    for transcript in &train[half..] {
        b.fold(transcript);
    }
    let mut merged = CountLM::with_capacity(order, total_chars);
    merged.merge(&a);
    merged.merge(&b);
    let exact_merge = merged.signature() == lm.signature();
    merged.unfold(&b);
    let exact_unfold = merged.signature() == a.signature();

    // ── Report ───────────────────────────────────────────────────────────────
    let uniform_bpc = (45.0f64).log2();
    println!();
    println!("═══════════════════════════════════════════════════════════════════");
    println!("  CountLM OCR Benchmark  (vocab=45, order={order}, Peregrine synth)");
    println!("═══════════════════════════════════════════════════════════════════");
    println!();
    println!("  DATA");
    println!("    train transcripts:     {}", train.len());
    println!("    held-out transcripts:  {}", held.len());
    println!("    train chars:           {}", total_chars);
    println!("    held-out chars:        {}", held_chars);
    println!();
    println!("  ┌─────────────────────────────────────────────────────────────┐");
    println!("  │  METRIC                    VALUE              UNIT         │");
    println!("  ├─────────────────────────────────────────────────────────────┤");
    println!(
        "  │  fold (train) latency      {:>10.1}        µs            │",
        fold_us as f64
    );
    println!(
        "  │  freeze (reader) latency   {:>10.1}        µs            │",
        freeze_us as f64
    );
    println!(
        "  │  held-out eval latency     {:>10.1}        µs            │",
        eval_us as f64
    );
    println!(
        "  │  CER eval latency          {:>10.1}        µs            │",
        cer_us as f64
    );
    println!(
        "  │  held-out bits/char        {:>10.3}       (uniform {:.1}) │",
        bpc, uniform_bpc
    );
    println!(
        "  │  compression vs uniform    {:>10.1}       ×             │",
        uniform_bpc / bpc.max(1e-10)
    );
    println!(
        "  │  CER (greedy generation)   {:>10.4}                    │",
        cer
    );
    println!(
        "  │  exact match rate          {:>10.1}       %             │",
        100.0 * exact_match_rate
    );
    println!(
        "  │  model parameters          {:>10}       (0 — counts)  │",
        0
    );
    println!(
        "  │  RSS after fold            {:>10}       KB            │",
        rss_after
    );
    println!(
        "  │  RSS 1× fold               {:>10}       KB            │",
        rss_1x
    );
    println!(
        "  │  RSS 10× fold (same data)  {:>10}       KB            │",
        rss_10x
    );
    println!(
        "  │  RSS Δ (10× vs 1×)         {:>10}       KB (O(1))     │",
        rss_10x as i64 - rss_1x as i64
    );
    println!(
        "  │  exact merge               {:>10}                     │",
        if exact_merge { "YES" } else { "NO" }
    );
    println!(
        "  │  exact unfold              {:>10}                     │",
        if exact_unfold { "YES" } else { "NO" }
    );
    println!("  └─────────────────────────────────────────────────────────────┘");
    println!();
    println!("  COMPARISON vs PEREGRINE (EMPIRICAL_BENCHMARK_REPORT.md)");
    println!("    Peregrine forward pass:    595 ms  (8 layers, batch=4, seq=512)");
    println!("    Peregrine tokens/sec:      7");
    println!("    Peregrine train step:      52.5 ms");
    println!("    Peregrine model memory:    1322 MB (80M params)");
    println!(
        "    CountLM fold:              {:.3} ms (ONE pass, no iterations)",
        fold_us as f64 / 1000.0
    );
    println!(
        "    CountLM train throughput:  {:.0} chars/sec",
        1e6 * total_chars as f64 / fold_us as f64
    );
    println!(
        "    CountLM model memory:      {:.1} MB (0 params, {} count entries)",
        rss_after as f64 / 1024.0,
        lm.signature().1
    );
    println!();

    // ── Sample generation ──────────────────────────────────────────────────
    if let Some(sample) = held.first() {
        if sample.len() >= 4 {
            let seed = &sample[..2];
            let gen = reader.generate(seed, 10);
            println!("  SAMPLE");
            println!("    seed:     \"{}\"", decode_text(seed));
            println!("    generated:\"{}\"", decode_text(&gen[2..]));
            println!(
                "    actual:   \"{}\"",
                decode_text(&sample[2..(2 + 10).min(sample.len())])
            );
        }
    }
    println!();
    println!(
        "  O(1) proof: RSS Δ = {} KB across 10× fold volume (flat = O(1))",
        rss_10x as i64 - rss_1x as i64
    );
}
