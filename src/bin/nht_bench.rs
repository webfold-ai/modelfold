//! nht_bench — load a `.nht` seed, run decode, measure tok/s.
//!
//!   cargo run --release -p modelfold --bin nht_bench -- <model.nht> <prompt> [n_tokens]
//!
//! Prints the generated text and tok/s. Sanity-only: no chat template, greedy argmax after a
//! fixed warm-up prompt.

use modelfold::arch::nht::core;
use modelfold::arch::nht::run::{argmax, NhtEngine};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: nht_bench <model.nht> <prompt> [n_tokens]");
        std::process::exit(2);
    }
    let path = &args[1];
    let prompt = &args[2];
    let n_tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(64);

    let t0 = Instant::now();
    let model = modelfold::arch::nht::core::load(path).expect("load model");
    let vocab = model.cfg.vocab;
    if let Ok(_) = std::env::var("NHT_VERIFY") {
        eprintln!(
            "cfg: layers={} hidden={} vocab={}",
            model.cfg.n_layers, model.cfg.hidden, model.cfg.vocab
        );
        if let Some(m0) = &model.layers[0].mamba {
            let mut row0 = vec![0f32; model.cfg.hidden];
            m0.in_proj.row(0, &mut row0);
            eprintln!(
                "in_proj: mode {:?} stride {} rows {} cols {} first4 {:?}",
                m0.in_proj.mode,
                m0.in_proj.stride,
                m0.in_proj.rows,
                m0.in_proj.cols,
                &row0[..4]
            );
        }
    }
    eprintln!(
        "loaded {:.1} GB in {:.1} s",
        model.lm_head.byte_len() as f64 * 1e-9,
        t0.elapsed().as_secs_f64()
    );

    let mut eng = NhtEngine::new(model);

    // tokenize prompt with BPE
    let tok_path = std::env::var("NHT_TOKENIZER").unwrap_or_else(|_| "tokenizer.json".into());
    let tok = modelfold::Tokenizer::from_file(&tok_path);
    let ids = tok.encode(prompt);
    eprintln!(
        "prompt: {} tokens {:?}",
        ids.len(),
        &ids[..ids.len().min(12)]
    );

    let mut logits = vec![0f32; vocab];
    // prefill via decode (correctness-first; parallel prefill is a later optimization)
    let mut gen = vec![];
    let start = Instant::now();
    for &t in &ids {
        eng.step(t as u32, &mut logits);
    }
    // optional: dump the last-token logits for parity comparison against the HF reference
    if let Ok(dump_path) = std::env::var("NHT_DUMP_LOGITS") {
        let mut data: Vec<u8> = Vec::with_capacity(logits.len() * 4);
        for v in &logits {
            data.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&dump_path, data).expect("write logits dump");
        eprintln!("dumped {dump_path} ({} f32)", logits.len());
    }
    let mut next = argmax(&logits);
    for _ in 0..n_tokens {
        gen.push(next);
        eng.step(next, &mut logits);
        next = argmax(&logits);
    }
    let dt = start.elapsed();
    let tps = (ids.len() + n_tokens) as f64 / dt.as_secs_f64();
    eprintln!(
        "decode: {:.2} tok/s ({:.1} ms/tok, {} toks in {:.2}s)",
        tps,
        dt.as_secs_f64() * 1000.0 / n_tokens as f64,
        ids.len() + n_tokens,
        dt.as_secs_f64()
    );

    let mut full: Vec<usize> = ids;
    full.extend(gen.iter().map(|&g| g as usize));
    let text = tok.decode(&full);
    println!("{}", text);
}
