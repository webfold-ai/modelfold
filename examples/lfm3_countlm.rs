//! `lfm3_countlm` — a token-level `TokenCountLM` on LFM3's own tokenizer, scored on exactly the tokens
//! `lfm3_score` scored, so a token-level comparison and mixing with `LiquidAI/LFM3-1.7B` are exact (same token
//! stream, same positions, no byte/token mismatch).
//!
//! ```text
//! lfm3_countlm <model_dir> <ladder_slice_dir> <lfm3_dump_prefix> <out_prefix> [--rungs 1000000,8000000] [--orders 2,3,4,5]
//! ```
//!
//! `lfm3_dump_prefix` is the `--out_prefix` given to `lfm3_score` (reads `PREFIX.f32.json` for the span geometry and
//! `PREFIX.ids.u32` for the token stream `[bos] + encode(span)`). For every `train_<rung>.bin` of the slice the train
//! bytes are tokenized with LFM3's tokenizer, folded into a `TokenCountLM` of every requested token order
//! (the context is the last `order` tokens), and the span's tokens are scored: `p_true` per token goes to
//! `OUT_PREFIX.r<rung>.o<order>.f32` with the same sidecar contract (unit `token`), ready for
//! `eval_report LFM3.f32 COUNT.f32`. Prints token perplexity, bits/token and bits/byte (over the span's raw UTF-8
//! bytes), state size, fold seconds and read tokens per second.

use modelfold::arch::lfm3::core::VOCAB;
use modelfold::tokenizer::Tokenizer;
use modelfold::TokenCountLM;
use std::time::Instant;

#[path = "eval_common/mod.rs"]
mod eval_common;

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

fn list(args: &[String], name: &str, default: &str) -> Vec<usize> {
    arg::<String>(args, name)
        .unwrap_or_else(|| default.to_string())
        .split(',')
        .map(|s| s.trim().parse().expect("number list"))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: lfm3_countlm <model_dir> <ladder_slice_dir> <lfm3_dump_prefix> <out_prefix> [--rungs a,b] [--orders 2,3,4,5]");
        std::process::exit(2);
    }
    let (dir, slice, lfm, out) = (&args[1], &args[2], &args[3], &args[4]);
    let rungs = list(&args, "--rungs", "1000000,8000000");
    let orders = list(&args, "--orders", "2,3,4,5");

    let side: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{lfm}.f32.json")).expect("lfm3 sidecar"),
    )
    .expect("sidecar json");
    let raw = std::fs::read(format!("{lfm}.ids.u32")).expect("ids");
    let ids: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let count = side["count"].as_u64().unwrap() as usize;
    let span_bytes = side["scored_bytes"].as_u64().unwrap() as f64;
    assert!(count <= ids.len() - 1);
    let lfm_p = eval_common::read_ptrue(&format!("{lfm}.f32")).expect("lfm3 dump");
    let lfm_bits: f64 = lfm_p.iter().map(|&x| -f64::from(x).log2()).sum();
    println!(
        "span: {} scored tokens, {} bytes; LFM3: {:.4} bits/token (perplexity {:.2}), {:.4} bits/byte",
        count,
        span_bytes,
        lfm_bits / count as f64,
        (lfm_bits / count as f64).exp2(),
        lfm_bits / span_bytes
    );

    let tok = Tokenizer::from_file(&format!("{dir}/tokenizer.json"));
    println!(
        "tokenizer vocab_size() = {}, model VOCAB = {VOCAB}",
        tok.vocab_size()
    );
    assert!(tok.vocab_size() <= VOCAB);

    for &rung in &rungs {
        let path = format!("{slice}/train_{rung}.bin");
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let (text, lossy) = match String::from_utf8(bytes) {
            Ok(s) => (s, false),
            Err(e) => (String::from_utf8_lossy(e.as_bytes()).into_owned(), true),
        };
        let t0 = Instant::now();
        let train: Vec<u32> = tok.encode(&text).into_iter().map(|i| i as u32).collect();
        println!(
            "\nrung {rung}: {} bytes{} -> {} tokens ({:.3} bytes/token) in {:.1}s",
            text.len(),
            if lossy {
                " (invalid UTF-8 replaced by U+FFFD for tokenizing)"
            } else {
                ""
            },
            train.len(),
            text.len() as f64 / train.len() as f64,
            t0.elapsed().as_secs_f64()
        );
        for &order in &orders {
            let t1 = Instant::now();
            let mut lm = TokenCountLM::with_capacity(order, VOCAB, train.len());
            lm.fold(&train);
            let fold_s = t1.elapsed().as_secs_f64();
            let reader = lm.reader();
            let t2 = Instant::now();
            let mut p = Vec::with_capacity(count);
            for t in 1..=count {
                let ctx = &ids[t.saturating_sub(order)..t];
                let q = reader.prob(ctx, ids[t]);
                p.push((q as f32).clamp(f32::MIN_POSITIVE, 1.0));
            }
            let read_s = t2.elapsed().as_secs_f64();
            let bits: f64 = p.iter().map(|&x| -f64::from(x).log2()).sum();
            println!(
                "  order {order}: {:.4} bits/token (perplexity {:.1}), {:.4} bits/byte; state {:.1} MB, fold {fold_s:.1}s, read {:.0} tok/s",
                bits / count as f64,
                (bits / count as f64).exp2(),
                bits / span_bytes,
                reader.size_bytes() as f64 / 1e6,
                count as f64 / read_s.max(1e-9)
            );
            let dump = format!("{out}.r{rung}.o{order}.f32");
            let sc = eval_common::Sidecar {
                unit: "token",
                model: format!("TokenCountLM order {order}, LFM3 tokenizer, train {path} ({rung} bytes, {} tokens)", train.len()),
                flags: args[1..].join(" "),
                data_path: side["data_path"].as_str().unwrap().to_string(),
                data_sha256: side["data_sha256"].as_str().unwrap().to_string(),
                data_len: side["data_len"].as_u64().unwrap(),
                train_start: 0,
                train_end: rung as u64,
                eval_start: side["eval_start"].as_u64().unwrap(),
                eval_len: side["eval_len"].as_u64().unwrap(),
                first_scored: side["first_scored"].as_u64().unwrap(),
                last_scored: side["last_scored"].as_u64().unwrap(),
                count: count as u64,
                eval_mode: "full-context".to_string(),
                block: 0,
                stride: 0,
                context_bytes: 0,
                seed: 0,
                dump_sha256: String::new(),
                extra: format!(
                    "\"span_sha256\":{},\"scored_bytes\":{span_bytes},\"order_tokens\":{order},\"train_tokens\":{},\"state_bytes\":{},\
                     \"fold_seconds\":{fold_s},\"read_seconds\":{read_s},\"bits\":{bits}",
                    eval_common::json_str(side["span_sha256"].as_str().unwrap()),
                    train.len(),
                    reader.size_bytes()
                ),
            };
            eval_common::write_dump(&dump, &p, sc).expect("write dump");
        }
    }
}
