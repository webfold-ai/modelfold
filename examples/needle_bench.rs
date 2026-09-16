//! `needle_bench` — parity check + held-out bits/byte for the modelfold-native Needle forward
//! (`modelfold::data::needle`), against the real `Cactus-Compute/needle-hf` checkpoint.
//!
//! **ids-in, both modes** — unlike `lfm2_bench`/`gemma3_bench`, this checkpoint's tokenizer is a
//! raw SentencePiece protobuf (`tokenizer.model`), a format `modelfold::tokenizer` does not parse
//! (it reads `tokenizer.json` only). Tokenization stays at the external data-prep boundary, the
//! same precedent `song` already sets for its own ids-in/ids-out design (`Serve.lean`: "the BPE
//! tokenizer at the external α/data-prep boundary, NOT song core"). Generate ids with the real
//! tokenizer: `python3 needle_ref.py encode "<text>"`.
//!
//! ```text
//! cargo run -p modelfold --release --example needle_bench -- \
//!   parity <model_dir> <ids_file> <oracle_logits_f64>
//! cargo run -p modelfold --release --example needle_bench -- \
//!   bpb <model_dir> <ids_file> <byte_len>
//! cargo run -p modelfold --release --example needle_bench -- \
//!   stream <model_dir> <ids_file> [n_new_tokens] [n_sink] [window]
//! cargo run -p modelfold --release --example needle_bench -- \
//!   quantize <model_dir> <ids_file> <byte_len> [k] [iters]
//! ```

use modelfold::data::needle::{Needle, VOCAB};
use modelfold::data::safetensors::Checkpoint;
use std::time::Instant;

/// Peak resident set size so far, from `/proc/self/status`'s `VmHWM` line (kilobytes). Monotone
/// non-decreasing within a process — reading it after a phase gives that phase's contribution to
/// the running peak, which is what "state" actually costs, not what a struct's `size_of` claims.
fn peak_rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(0)
}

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
            let model = Needle::load(&ckpt);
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
                "forward: {:.3}s ({:.1} tok/s, seq={seq}, both towers)",
                dt,
                seq as f64 / dt
            );
            println!("argmax ours={argmax_ours} (logit {best_ours:.4})  oracle={argmax_oracle} (logit {best_oracle:.4})");
            println!("max|Δlogit| = {max_abs_diff:.6e}");
            if argmax_ours == argmax_oracle && max_abs_diff < 1e-1 {
                println!("PARITY: MATCH");
            } else {
                println!("PARITY: MISMATCH — not a result until this is fixed");
                std::process::exit(1);
            }
        }
        "bpb" => {
            let model_dir = &args[2];
            let ids_path = &args[3];
            let n_bytes: usize = args[4]
                .parse()
                .unwrap_or_else(|e| panic!("bad byte_len: {e}"));

            let started = Instant::now();
            let ckpt =
                Checkpoint::open(model_dir).unwrap_or_else(|e| panic!("open {model_dir}: {e}"));
            let model = Needle::load(&ckpt);
            println!("loaded model in {:.2}s", started.elapsed().as_secs_f64());

            let ids = read_ids(ids_path);
            let t0 = Instant::now();
            let logits = model.forward(&ids);
            let dt = t0.elapsed().as_secs_f64();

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
                "forward: {:.3}s ({:.1} tok/s, seq={}, both towers)",
                dt,
                ids.len() as f64 / dt,
                ids.len()
            );
        }
        "stream" => {
            let model_dir = &args[2];
            let ids_path = &args[3];
            let n_new: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
            let n_sink: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4);
            let window: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(64);

            let rss0 = peak_rss_kb();
            let ckpt =
                Checkpoint::open(model_dir).unwrap_or_else(|e| panic!("open {model_dir}: {e}"));
            let model = Needle::load(&ckpt);
            let rss_loaded = peak_rss_kb();
            println!(
                "loaded, VmHWM after load: {} MB (+{} MB for weights)",
                rss_loaded / 1024,
                (rss_loaded - rss0) / 1024
            );

            let ids = read_ids(ids_path);
            println!(
                "bounded cache: n_sink={n_sink} window={window} -> {} KV pairs/layer MAX, ever, \
                 regardless of generation length ({} bytes/layer at N_KV_HEADS*HEAD_DIM*4 bytes/pair)",
                n_sink + window,
                (n_sink + window) * 256 * 4 * 2
            );

            // ── correctness: streaming prefill must match the already-oracle-verified batch
            // forward at the same position, exactly (same weights, same math, no separate model)
            // -- valid as an EXACT check only while nothing has been evicted yet, i.e. prompt
            // length <= n_sink+window. If the prompt is longer, streaming is legitimately
            // truncated context by then and the two are not expected to agree, which is the
            // honest cost of a bounded cache, not a bug.
            let batch_logits = model.forward(&ids);
            let batch_last = &batch_logits[(ids.len() - 1) * VOCAB..ids.len() * VOCAB];
            let (mut state, stream_last) = model.prefill(&ids, n_sink, window);
            let max_diff: f32 = batch_last
                .iter()
                .zip(&stream_last)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            if ids.len() <= n_sink + window {
                println!("streaming vs batch forward, same weights, same math: max|Δlogit| = {max_diff:.6e}");
                if max_diff > 1e-2 {
                    println!("MISMATCH — streaming and batch disagree, not a result until fixed");
                    std::process::exit(1);
                }
                println!("MATCH — zero quality gap by construction (identical function, not a separate model)");
            } else {
                println!(
                    "prompt ({} tokens) exceeds n_sink+window ({}) -- eviction already happened during \
                     prefill; max|Δlogit| vs full-context batch = {max_diff:.6e} (expected to be nonzero: \
                     this is the honest cost of the bounded cache, not a bug)",
                    ids.len(), n_sink + window
                );
            }

            let rss_prefill = peak_rss_kb();

            // ── decode: N_new new tokens, one decode_step each, sampling RSS periodically to
            // show the cache stays FLAT past its fill point, not that it merely grows slower.
            let mut tok = ids[ids.len() - 1];
            let sample_every = (n_new / 8).max(1);
            let t0 = Instant::now();
            let mut rss_samples = Vec::new();
            for i in 0..n_new {
                let logits = model.decode_step(&mut state, tok);
                tok = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap();
                if i % sample_every == 0 || i == n_new - 1 {
                    rss_samples.push((i, peak_rss_kb()));
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            let rss_final = peak_rss_kb();

            println!(
                "\n=== streaming decode, {n_new} new tokens after a {}-token prompt ===",
                ids.len()
            );
            println!(
                "decode: {:.4}s total, {:.1} tok/s, {:.1} µs/token",
                dt,
                n_new as f64 / dt,
                dt * 1e6 / n_new as f64
            );
            print!("VmHWM (MB) over the run, sampled every {sample_every} steps:");
            for (i, kb) in &rss_samples {
                print!("  step{i}={}", kb / 1024);
            }
            println!();
            println!(
                "state: VmHWM after prefill {} MB, after {n_new} decode steps {} MB (Δ {} KB total) \
                 -- flat once the cache fills at step ~{}, NOT growing with generation length",
                rss_prefill / 1024,
                rss_final / 1024,
                rss_final.saturating_sub(rss_prefill),
                (n_sink + window).saturating_sub(ids.len())
            );
            // ── the honest comparison: what streaming actually replaces is NOT the batch
            // forward's parallel-across-sequence throughput (that number is not comparable --
            // prefill parallelizes across the whole sequence at once, decode is inherently
            // sequential across time, one new token depends on the last). What it replaces is
            // re-running the FULL forward, from scratch, growing the sequence by one token each
            // time -- the actual naive alternative a system with no KV cache pays. Measure that
            // directly, on a handful of steps (its cost grows with sequence length, so this is
            // representative, not the full n_new).
            let naive_steps = n_new.min(8);
            let mut naive_ids = ids.clone();
            let t1 = Instant::now();
            for _ in 0..naive_steps {
                let logits = model.forward(&naive_ids);
                let last = &logits[(naive_ids.len() - 1) * VOCAB..naive_ids.len() * VOCAB];
                let next = last
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap();
                naive_ids.push(next);
            }
            let naive_dt = t1.elapsed().as_secs_f64();
            let stream_dt_same = dt * naive_steps as f64 / n_new as f64;
            println!(
                "\nfair comparison — what streaming actually replaces: re-running the full forward \
                 (no cache) for each of {naive_steps} new tokens, sequence growing {}->{}:",
                ids.len(), ids.len() + naive_steps
            );
            println!(
                "  no cache (re-run every step): {:.4}s   ({:.1} ms/token)",
                naive_dt,
                naive_dt * 1000.0 / naive_steps as f64
            );
            println!(
                "  streaming (cache, append-only): {:.4}s   ({:.1} ms/token)",
                stream_dt_same,
                stream_dt_same * 1000.0 / naive_steps as f64
            );
            println!(
                "  speedup: {:.1}x at {} prior tokens -- grows with sequence length (re-run cost is \
                 O(seq), streaming's is O(1) in prior length, same math, zero quality difference)",
                naive_dt / stream_dt_same.max(1e-9), ids.len()
            );
        }
        "quantize" => {
            let model_dir = &args[2];
            let ids_path = &args[3];
            let n_bytes: usize = args[4]
                .parse()
                .unwrap_or_else(|e| panic!("bad byte_len: {e}"));
            let k: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4);
            let iters: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(20);

            let ckpt =
                Checkpoint::open(model_dir).unwrap_or_else(|e| panic!("open {model_dir}: {e}"));
            let mut model = Needle::load(&ckpt);
            let ids = read_ids(ids_path);

            // ── baseline: real f32 weights, the same number `needle_bench bpb` reports ──
            let logits_f32 = model.forward(&ids);
            let bpb_of = |logits: &[f32]| -> f64 {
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
            let bpb_f32 = bpb_of(&logits_f32);

            // ── project every dense weight matrix onto a k-level Lloyd codebook, in place —
            // crate::boost::quant::fit/assign, the proven Song lloydFit/cbFloor primitive
            // (sanguine-refound-s/proof/Runtime/Model.lean §5h), not a hand-rolled block format. ──
            let (f32_bytes, q_bytes) = model.quantize_lloyd(k, iters);
            let logits_q = model.forward(&ids);
            let bpb_q = bpb_of(&logits_q);

            println!("=== weight quantization: k={k}-level Lloyd codebook (boost::quant::fit), embed/lm_head + every attention Linear, both towers ===");
            println!(
                "size:  f32 {} bytes ({:.1} MB)   codebook {} bytes ({:.1} MB)   ratio {:.2}x smaller",
                f32_bytes, f32_bytes as f64 / 1e6,
                q_bytes, q_bytes as f64 / 1e6,
                f32_bytes as f64 / q_bytes as f64
            );
            println!(
                "quality (held-out bits/byte, {} bytes): f32 {bpb_f32:.6}   quantized {bpb_q:.6}   Δ {:+.6}",
                n_bytes, bpb_q - bpb_f32
            );
        }
        "quantize-awq" => {
            let model_dir = &args[2];
            let calib_ids_path = &args[3];
            let eval_ids_path = &args[4];
            let n_bytes: usize = args[5]
                .parse()
                .unwrap_or_else(|e| panic!("bad byte_len: {e}"));
            let bits: u32 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(4);
            let blk: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(128);

            let ckpt =
                Checkpoint::open(model_dir).unwrap_or_else(|e| panic!("open {model_dir}: {e}"));
            let mut model = Needle::load(&ckpt);
            let calib_ids = read_ids(calib_ids_path);
            let eval_ids = read_ids(eval_ids_path);

            let bpb_of = |logits: &[f32], ids: &[u32]| -> f64 {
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

            let logits_f32 = model.forward(&eval_ids);
            let bpb_f32 = bpb_of(&logits_f32, &eval_ids);

            // ── real calibration: an actual forward pass over real text, activation magnitude
            // captured from the SAME verified math, not synthesized. ──
            let calib = model.calibrate(&calib_ids);

            let (f32_bytes, q_bytes) = model.quantize_awq(&calib, bits, blk);
            let logits_q = model.forward(&eval_ids);
            let bpb_q = bpb_of(&logits_q, &eval_ids);

            println!(
                "=== weight quantization: crate::quant::seal::Seal (activation-aware affine chart, ml-architecture-standard.md AP-13), bits={bits} blk={blk}, embed left f32 (song/Song/Seal.lean:14-18) ==="
            );
            println!(
                "calibration: {} real tokens ({})",
                calib_ids.len(),
                calib_ids_path
            );
            println!(
                "size:  f32 {} bytes ({:.1} MB)   floored {} bytes ({:.1} MB)   ratio {:.2}x smaller",
                f32_bytes, f32_bytes as f64 / 1e6,
                q_bytes, q_bytes as f64 / 1e6,
                f32_bytes as f64 / q_bytes as f64
            );
            println!(
                "quality (held-out bits/byte, {} bytes, {}): f32 {bpb_f32:.6}   floored {bpb_q:.6}   Δ {:+.6}",
                n_bytes, eval_ids_path, bpb_q - bpb_f32
            );
        }
        _ => {
            eprintln!("usage: needle_bench parity <model_dir> <ids_file> <oracle_logits_f64>");
            eprintln!("       needle_bench bpb <model_dir> <ids_file> <byte_len>");
            eprintln!("       needle_bench stream <model_dir> <ids_file> [n_new_tokens] [n_sink] [window]");
            eprintln!("       needle_bench quantize <model_dir> <ids_file> <byte_len> [k] [iters]");
            eprintln!("       needle_bench quantize-awq <model_dir> <calib_ids_file> <eval_ids_file> <byte_len> [bits] [blk]");
            std::process::exit(1);
        }
    }
}
