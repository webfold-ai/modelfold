//! `lfm2_bench` — parity check + held-out bits/byte for the modelfold-native LFM2 forward
//! (`modelfold::arch::lfm2::core`), against a real `LiquidAI/LFM2.5-230M` safetensors checkpoint.
//!
//! Two modes:
//!
//! ```text
//! cargo run -p modelfold --release --example lfm2_bench -- parity <model_dir> <ids_file> <oracle_logits_f64>
//! cargo run -p modelfold --release --example lfm2_bench -- bpb <model_dir> <text_file>
//! ```
//!
//! `parity` reproduces `song`'s own gate discipline (`fold parity qwen/gpt2/smol = MATCH`,
//! `max|Δlogit| ~3e-5`): load the same ids a real `transformers.AutoModelForCausalLM` forward
//! saw, run this crate's `Lfm2::forward`, and report `max|Δlogit|` against the oracle's dumped
//! last-token logits. `bpb` runs the REG-1 quality column on real text with no oracle needed —
//! held-out bits/byte, teacher-forced, self-contained.

use modelfold::arch::lfm2::core::{Lfm2, VOCAB};
use modelfold::data::safetensors::Checkpoint;
use modelfold::tokenizer::Tokenizer;
use std::time::Instant;

fn read_ids(path: &str) -> Vec<u32> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {path}: {e}"))
        .split_whitespace()
        .map(|s| s.parse().unwrap_or_else(|e| panic!("bad id {s:?}: {e}")))
        .collect()
}

fn read_logits_f64(path: &str) -> Vec<f64> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert_eq!(raw.len() % 8, 0, "{path} is not a whole number of f64s");
    raw.chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("");
    match mode {
        "parity" => {
            let model_dir = &args[2];
            let ids_path = &args[3];
            let oracle_path = &args[4];

            let started = Instant::now();
            let ckpt =
                Checkpoint::open(model_dir).unwrap_or_else(|e| panic!("open {model_dir}: {e}"));
            let model = Lfm2::load(&ckpt);
            println!(
                "loaded {model_dir} in {:.2}s",
                started.elapsed().as_secs_f64()
            );

            let ids = read_ids(ids_path);
            println!("ids: {ids:?}");
            let t0 = Instant::now();
            let logits = model.forward(&ids);
            let dt = t0.elapsed().as_secs_f64();
            let seq = ids.len();
            let last = &logits[(seq - 1) * VOCAB..seq * VOCAB];

            let oracle = read_logits_f64(oracle_path);
            assert_eq!(oracle.len(), VOCAB, "oracle logit count != VOCAB");

            let mut max_abs_diff = 0.0f64;
            let mut argmax_ours = 0usize;
            let mut argmax_oracle = 0usize;
            let mut best_ours = f64::NEG_INFINITY;
            let mut best_oracle = f64::NEG_INFINITY;
            for v in 0..VOCAB {
                let ov = last[v] as f64;
                let d = (ov - oracle[v]).abs();
                if d > max_abs_diff {
                    max_abs_diff = d;
                }
                if ov > best_ours {
                    best_ours = ov;
                    argmax_ours = v;
                }
                if oracle[v] > best_oracle {
                    best_oracle = oracle[v];
                    argmax_oracle = v;
                }
            }

            println!(
                "forward: {:.3}s ({:.1} tok/s prefill, seq={seq})",
                dt,
                seq as f64 / dt
            );
            println!("argmax ours={argmax_ours} (logit {best_ours:.4})  oracle={argmax_oracle} (logit {best_oracle:.4})");
            println!("max|Δlogit| = {max_abs_diff:.6e}");
            if argmax_ours == argmax_oracle && max_abs_diff < 1e-2 {
                println!("PARITY: MATCH");
            } else {
                println!("PARITY: MISMATCH — not a result until this is fixed");
                std::process::exit(1);
            }
        }
        "bpb" => {
            let model_dir = &args[2];
            let text_path = &args[3];

            let started = Instant::now();
            let ckpt =
                Checkpoint::open(model_dir).unwrap_or_else(|e| panic!("open {model_dir}: {e}"));
            let model = Lfm2::load(&ckpt);
            let tok = Tokenizer::from_file(&format!("{model_dir}/tokenizer.json"));
            println!(
                "loaded model+tokenizer in {:.2}s",
                started.elapsed().as_secs_f64()
            );

            let raw = std::fs::read(text_path).unwrap_or_else(|e| panic!("read {text_path}: {e}"));
            let text = String::from_utf8_lossy(&raw);
            // `modelfold::tokenizer::encode` is raw BPE only -- it does not read the
            // `TemplateProcessing` post-processor stage that inserts BOS (see the gap noted at
            // the top of tokenizer.rs, confirmed against this exact checkpoint). LFM2's template
            // wraps every `single` encode in a leading `<|startoftext|>` = bos_token_id (1, per
            // `config.json`). Add it here, at the harness boundary, rather than inside encode().
            const BOS: u32 = 1;
            let mut ids: Vec<u32> = vec![BOS];
            ids.extend(tok.encode(&text).into_iter().map(|i| i as u32));
            let n_bytes = raw.len();

            let t0 = Instant::now();
            let logits = model.forward(&ids);
            let dt = t0.elapsed().as_secs_f64();

            // teacher-forced cross-entropy at every position against the next token
            let mut nats = 0.0f64;
            for t in 0..ids.len() - 1 {
                let row = &logits[t * VOCAB..(t + 1) * VOCAB];
                let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let mut z = 0.0f64;
                for &v in row {
                    z += ((v as f64) - m).exp();
                }
                let target = ids[t + 1] as usize;
                let logp = (row[target] as f64 - m) - z.ln();
                nats += -logp;
            }
            let bits = nats / std::f64::consts::LN_2;

            println!(
                "tokens={} bytes={n_bytes} bits={bits:.4} bits/byte={:.6}",
                ids.len(),
                bits / n_bytes as f64
            );
            println!(
                "forward: {:.3}s ({:.1} tok/s, seq={})",
                dt,
                ids.len() as f64 / dt,
                ids.len()
            );
        }
        "quantize-awq" => {
            let model_dir = &args[2];
            let calib_text_path = &args[3];
            let eval_text_path = &args[4];
            let bits: u32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4);
            let blk: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(128);

            const BOS: u32 = 1;
            let encode = |tok: &Tokenizer, path: &str| -> (Vec<u32>, usize) {
                let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
                let text = String::from_utf8_lossy(&raw);
                let mut ids: Vec<u32> = vec![BOS];
                ids.extend(tok.encode(&text).into_iter().map(|i| i as u32));
                (ids, raw.len())
            };
            let bpb_of = |logits: &[f32], ids: &[u32], n_bytes: usize| -> f64 {
                let mut nats = 0.0f64;
                for t in 0..ids.len() - 1 {
                    let row = &logits[t * VOCAB..(t + 1) * VOCAB];
                    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let mut z = 0.0f64;
                    for &v in row {
                        z += ((v as f64) - m).exp();
                    }
                    let target = ids[t + 1] as usize;
                    let logp = (row[target] as f64 - m) - z.ln();
                    nats += -logp;
                }
                nats / std::f64::consts::LN_2 / n_bytes as f64
            };

            let ckpt =
                Checkpoint::open(model_dir).unwrap_or_else(|e| panic!("open {model_dir}: {e}"));
            let mut model = Lfm2::load(&ckpt);
            let tok = Tokenizer::from_file(&format!("{model_dir}/tokenizer.json"));

            let (calib_ids, _) = encode(&tok, calib_text_path);
            let (eval_ids, eval_bytes) = encode(&tok, eval_text_path);

            let logits_f32 = model.forward(&eval_ids);
            let bpb_f32 = bpb_of(&logits_f32, &eval_ids, eval_bytes);

            let calib = model.calibrate(&calib_ids);
            let (f32_bytes, q_bytes) = model.quantize_awq(&calib, bits, blk);

            let logits_q = model.forward(&eval_ids);
            let bpb_q = bpb_of(&logits_q, &eval_ids, eval_bytes);

            println!("=== LFM2.5-230M: crate::quant::seal::Seal (activation-aware affine chart), bits={bits} blk={blk}, embed left f32 ===");
            println!(
                "calibration: {} real tokens ({calib_text_path})",
                calib_ids.len()
            );
            println!(
                "size:  f32 {} bytes ({:.1} MB)   floored {} bytes ({:.1} MB)   ratio {:.2}x smaller",
                f32_bytes, f32_bytes as f64 / 1e6,
                q_bytes, q_bytes as f64 / 1e6,
                f32_bytes as f64 / q_bytes as f64
            );
            println!(
                "quality (held-out bits/byte, {eval_bytes} bytes, {eval_text_path}): f32 {bpb_f32:.6}   floored {bpb_q:.6}   Δ {:+.6}",
                bpb_q - bpb_f32
            );
        }
        _ => {
            eprintln!("usage: lfm2_bench parity <model_dir> <ids_file> <oracle_logits_f64>");
            eprintln!("       lfm2_bench bpb <model_dir> <text_file>");
            eprintln!("       lfm2_bench quantize-awq <model_dir> <calib_text_file> <eval_text_file> [bits] [blk]");
            std::process::exit(1);
        }
    }
}
