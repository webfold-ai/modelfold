//! `lfm3_check` — the checks that stand in for a parity run of `modelfold::arch::lfm3::core::Lfm3`
//! (`LiquidAI/LFM3-1.7B`) on a box with no `transformers`. None of them is a comparison with the reference
//! implementation; see `docs/LFM3.md` for what each one does and does not show.
//!
//! ```text
//! lfm3_check verify <model_dir> <text_file>              full vs incremental, finiteness over 2048 tokens, bits/byte
//! lfm3_check gen    <model_dir> "<user message>" [n]     greedy ChatML generation
//! lfm3_check tok    <model_dir> <file> [<file> ...]      tokenizer round trip and bytes per token
//! lfm3_check ignore-merges <model_dir> <file> [...]      does encode agree with the tokenizer.json `ignore_merges` flag
//! ```

use modelfold::arch::lfm3::core::{Lfm3, BOS, EOS, IM_START, VOCAB};
use modelfold::data::safetensors::Checkpoint;
use std::time::Instant;

#[path = "lfm3_common/mod.rs"]
mod lfm3_common;
use lfm3_common::LfmTok;

fn load(dir: &str) -> (Lfm3, LfmTok) {
    let t0 = Instant::now();
    let ckpt = Checkpoint::open(dir).unwrap_or_else(|e| panic!("open {dir}: {e}"));
    let model = Lfm3::load(&ckpt);
    let tok = LfmTok::load(dir);
    println!(
        "loaded model ({:.2} GB resident) + tokenizer in {:.1}s",
        model.weight_bytes() as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    (model, tok)
}

/// `[BOS] + encode(text)`: `encode` is raw BPE and does not read the post-processor, so the bos goes on here.
fn encode(tok: &LfmTok, text: &str) -> Vec<u32> {
    let mut ids = vec![BOS];
    ids.extend(tok.encode(text));
    ids
}

fn text_of(path: &str, max_bytes: usize) -> String {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut end = raw.len().min(max_bytes);
    while std::str::from_utf8(&raw[..end]).is_err() {
        end -= 1;
    }
    String::from_utf8(raw[..end].to_vec()).unwrap()
}

fn nll_bits(row: &[f32], target: usize) -> f64 {
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = row.iter().map(|&v| ((v as f64) - m).exp()).sum();
    -(((row[target] as f64) - m) - z.ln()) / std::f64::consts::LN_2
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str).unwrap_or("") {
        "verify" => verify(&args[2], &args[3]),
        "gen" => {
            let (model, tok) = load(&args[2]);
            let n: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(80);
            // the chat template: bos, then `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`, and
            // (enable_thinking defaults to true) a `<think>` opener
            let prompt_text = format!(
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>",
                args[3]
            );
            let mut ids = vec![BOS];
            ids.extend(tok.encode(&prompt_text));
            assert_eq!(
                ids[1], IM_START,
                "the template did not tokenize to <|im_start|>"
            );
            println!("prompt ids: {ids:?}");
            let t0 = Instant::now();
            let out = model.generate_greedy(&ids, n);
            let dt = t0.elapsed().as_secs_f64();
            let text = tok.decode(&out);
            println!(
                "{} tokens in {dt:.1}s (prefill {} + decode), ended with eos: {}",
                out.len(),
                ids.len(),
                out.last() == Some(&EOS)
            );
            println!("--- generated ---\n{text}\n-----------------");
        }
        "tok" => tok_report(&args[2], &args[3..]),
        "ignore-merges" => ignore_merges_report(&args[2], &args[3..]),
        _ => {
            eprintln!("usage: lfm3_check verify|gen|tok ...");
            std::process::exit(1);
        }
    }
}

fn verify(dir: &str, text_path: &str) {
    let (model, tok) = load(dir);
    let text = text_of(text_path, 40_000);
    let ids = encode(&tok, &text);
    println!(
        "text: {} bytes -> {} tokens (with bos)",
        text.len(),
        ids.len()
    );
    assert!(ids.len() > 2200, "need >2200 tokens, have {}", ids.len());
    let h = model.cfg().hidden;

    // (a) full-sequence path vs incremental paths on the first 384 tokens
    let n = 384;
    let t0 = Instant::now();
    let full_h = model.forward_full_hidden(&ids[..n]);
    println!("full path, {n} tokens: {:.1}s", t0.elapsed().as_secs_f64());
    let t1 = Instant::now();
    let mut st = model.new_state();
    let inc_h = model.forward_hidden(&mut st, &ids[..n]);
    println!(
        "incremental path in chunks of 256, {n} tokens: {:.1}s",
        t1.elapsed().as_secs_f64()
    );
    let dmax = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    };
    let amax = full_h.iter().map(|v| v.abs()).fold(0f32, f32::max);
    println!(
        "final hidden, chunked-incremental vs full: max|d| {:.3e} (max|h| {:.2}), all {} rows",
        dmax(&full_h, &inc_h),
        amax,
        n
    );
    // token by token for the first 64 positions (GEMV path, one-row states)
    let mut st2 = model.new_state();
    let t2 = Instant::now();
    let mut worst = 0f32;
    let mut worst_logit = 0f32;
    let mut argmax_agree = 0;
    for (i, &id) in ids[..64].iter().enumerate() {
        let lg = model.step(&mut st2, id);
        let row_full = model.logits_of(&full_h[i * h..(i + 1) * h], 1);
        worst = worst.max(dmax(&lg, &row_full));
        worst_logit = worst_logit.max(row_full.iter().map(|v| v.abs()).fold(0f32, f32::max));
        if modelfold::arch::lfm3::core::argmax(&lg)
            == modelfold::arch::lfm3::core::argmax(&row_full)
        {
            argmax_agree += 1;
        }
    }
    println!(
        "token-by-token decode vs full path, first 64 positions: max|dlogit| {worst:.3e} (max|logit| {worst_logit:.1}), argmax agrees {argmax_agree}/64, {:.2}s/token",
        t2.elapsed().as_secs_f64() / 64.0
    );

    // (b) 2048 tokens through the incremental path: finite hidden rows and finite logits at sampled rows
    let t3 = Instant::now();
    let mut st3 = model.new_state();
    let hid = model.forward_hidden(&mut st3, &ids[..2048]);
    println!(
        "2048 tokens incremental: {:.1}s ({:.3}s/token)",
        t3.elapsed().as_secs_f64(),
        t3.elapsed().as_secs_f64() / 2048.0
    );
    let finite_h = hid.iter().all(|v| v.is_finite());
    let mut finite_l = true;
    let mut bits = 0f64;
    let mut count = 0usize;
    let rows: Vec<usize> = (0..2047).collect();
    model.for_each_logits(&hid[..2047 * h], rows.len(), |r, row| {
        finite_l &= row.iter().all(|v| v.is_finite());
        bits += nll_bits(row, ids[r + 1] as usize);
        count += 1;
    });
    println!(
        "finite hidden rows: {finite_h}, finite logits (all 2047 rows): {finite_l}, max|h| {:.1}",
        hid.iter().map(|v| v.abs()).fold(0f32, f32::max)
    );
    let _ = VOCAB;
    // bytes of the scored span: decode of tokens 1..2048
    let span_bytes = tok.decode(&ids[1..2048]).len();
    println!(
        "teacher-forced over the first 2047 targets (one 2048-token context, no stride): {:.4} bits/token, {:.4} bits/byte ({} bytes)",
        bits / count as f64,
        bits / span_bytes as f64,
        span_bytes
    );
    let sha = apeiron::map::hashtrinity::crypto::to_hex(
        &apeiron::map::hashtrinity::crypto::sha256(text.as_bytes()),
    );
    println!("text sha256 {sha}");
}

fn tok_report(dir: &str, files: &[String]) {
    let tok = LfmTok::load(dir);
    println!("vocab_size() = {}", tok.tok.vocab_size());
    for f in files {
        let raw = std::fs::read(f).unwrap_or_else(|e| panic!("read {f}: {e}"));
        let text = match std::str::from_utf8(&raw) {
            Ok(s) => s.to_string(),
            Err(e) => {
                println!(
                    "{f}: NOT valid UTF-8 at byte {} (error_len {:?}); using the valid prefix",
                    e.valid_up_to(),
                    e.error_len()
                );
                String::from_utf8_lossy(&raw[..e.valid_up_to()]).into_owned()
            }
        };
        let t0 = Instant::now();
        let merged = tok.encode_merges(&text);
        let dt_merged = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let ids = tok.encode(&text);
        let dt = t1.elapsed().as_secs_f64();
        let ok_merged = tok.decode(&merged) == text;
        let back = tok.decode(&ids);
        let ok = back == text;
        let max_id = ids.iter().copied().max().unwrap_or(0);
        println!(
            "{f}: {} bytes; Tokenizer::encode (merges only): {} tokens, round trip {} ({dt_merged:.1}s); with ignore_merges: {} tokens = {:.3} bytes/token, round trip {}, max id {max_id} ({dt:.1}s)",
            text.len(),
            merged.len(),
            if ok_merged { "EXACT" } else { "MISMATCH" },
            ids.len(),
            text.len() as f64 / ids.len() as f64,
            if ok { "EXACT" } else { "MISMATCH" }
        );
        if !ok {
            let at = back
                .bytes()
                .zip(text.bytes())
                .position(|(a, b)| a != b)
                .unwrap_or(back.len().min(text.len()));
            println!(
                "  first differing byte {at} (decoded {} bytes vs {})",
                back.len(),
                text.len()
            );
        }
    }
}

/// The `tokenizer.json` of LFM3 declares `ignore_merges: true` (a pre-token that is itself a vocabulary entry is
/// emitted whole, without merging). `Tokenizer::encode` does not read that flag and always merges. Where the two
/// differ the token stream differs from the reference tokenizer's. For every pre-token of each file that IS a
/// vocabulary entry, check that `Tokenizer::encode` returns exactly that one token, and count where it does not.
fn ignore_merges_report(dir: &str, files: &[String]) {
    let tok = LfmTok::load(dir);
    for f in files {
        let raw = std::fs::read(f).unwrap_or_else(|e| panic!("read {f}: {e}"));
        let text = String::from_utf8_lossy(&raw).into_owned();
        let mut words: Vec<String> = tok
            .tok
            .bench_words(&text)
            .into_iter()
            .map(|syms| syms.concat())
            .collect();
        let total = words.len();
        words.sort();
        // (word, occurrences)
        let mut distinct: Vec<(String, usize)> = Vec::new();
        for w in words {
            match distinct.last_mut() {
                Some((l, c)) if *l == w => *c += 1,
                _ => distinct.push((w, 1)),
            }
        }
        let (mut in_vocab, mut bad, mut bad_occ) = (0usize, 0usize, 0usize);
        let mut examples = Vec::new();
        for (w, c) in &distinct {
            if let Some(id) = tok.whole(w) {
                in_vocab += 1;
                let enc = tok.encode_merges(&tok.decode_symbols(w));
                if enc != [id] {
                    bad += 1;
                    bad_occ += c;
                    if examples.len() < 5 {
                        examples.push(format!(
                            "{:?}: merges give {enc:?}, whole-token id {id}",
                            tok.decode_symbols(w)
                        ));
                    }
                }
            }
        }
        println!(
            "{f}: {total} pre-tokens, {} distinct, {in_vocab} distinct in vocab; merges-only differs from ignore_merges on {bad} distinct ({bad_occ} occurrences = {:.4}% of pre-tokens) {}",
            distinct.len(),
            100.0 * bad_occ as f64 / total as f64,
            examples.join("; ")
        );
    }
}
