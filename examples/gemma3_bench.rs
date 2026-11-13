//! `gemma3_bench` — parity check + held-out bits/byte for the modelfold-native Gemma3 forward
//! (`modelfold::arch::gemma3`), against a real Gemma3-270M safetensors checkpoint. Same shape as
//! `lfm2_bench.rs`; see that file for the discipline this follows.
//!
//! ```text
//! cargo run -p modelfold --release --example gemma3_bench -- \
//!   parity <model_dir> <ids_file> <oracle_logits_f64>
//! cargo run -p modelfold --release --example gemma3_bench -- \
//!   bpb <model_dir> <text_file>
//! ```

use modelfold::arch::gemma3::{Gemma3, VOCAB};
use modelfold::data::safetensors::Checkpoint;
use modelfold::tokenizer::Tokenizer;
use modelfold::TokenCountLM;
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
            let model = Gemma3::load(&ckpt);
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
            if argmax_ours == argmax_oracle && max_abs_diff < 1e-1 {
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
            let model = Gemma3::load(&ckpt);
            let tok = Tokenizer::from_file(&format!("{model_dir}/tokenizer.json"));
            println!(
                "loaded model+tokenizer in {:.2}s",
                started.elapsed().as_secs_f64()
            );

            let raw = std::fs::read(text_path).unwrap_or_else(|e| panic!("read {text_path}: {e}"));
            let text = String::from_utf8_lossy(&raw);
            // Gemma's post-processor prepends BOS (id 2) — same real gap as lfm2's, see
            // `modelfold::tokenizer`'s module doc. Added at the harness boundary.
            const BOS: u32 = 2;
            let mut ids: Vec<u32> = vec![BOS];
            ids.extend(tok.encode(&text).into_iter().map(|i| i as u32));
            let n_bytes = raw.len();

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

            const BOS: u32 = 2;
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

            use std::io::Write;
            macro_rules! step {
                ($($a:tt)*) => {{ println!($($a)*); std::io::stdout().flush().ok(); }};
            }

            let t0 = Instant::now();
            let ckpt =
                Checkpoint::open(model_dir).unwrap_or_else(|e| panic!("open {model_dir}: {e}"));
            let mut model = Gemma3::load(&ckpt);
            let tok = Tokenizer::from_file(&format!("{model_dir}/tokenizer.json"));
            step!(
                "[1/6] loaded model+tokenizer in {:.2}s",
                t0.elapsed().as_secs_f64()
            );

            let (calib_ids, _) = encode(&tok, calib_text_path);
            let (eval_ids, eval_bytes) = encode(&tok, eval_text_path);
            step!(
                "[2/6] encoded: {} calib tokens, {} eval tokens",
                calib_ids.len(),
                eval_ids.len()
            );

            let t1 = Instant::now();
            let logits_f32 = model.forward(&eval_ids);
            let bpb_f32 = bpb_of(&logits_f32, &eval_ids, eval_bytes);
            step!(
                "[3/6] baseline f32 bpb {bpb_f32:.6} ({:.1}s)",
                t1.elapsed().as_secs_f64()
            );

            let t2 = Instant::now();
            let calib = model.calibrate(&calib_ids);
            step!(
                "[4/6] calibrated on {} real tokens ({:.1}s)",
                calib_ids.len(),
                t2.elapsed().as_secs_f64()
            );

            let t3 = Instant::now();
            let (f32_bytes, q_bytes) = model.quantize_awq(&calib, bits, blk);
            step!("[5/6] quantized ({:.1}s)", t3.elapsed().as_secs_f64());

            let t4 = Instant::now();
            let logits_q = model.forward(&eval_ids);
            let bpb_q = bpb_of(&logits_q, &eval_ids, eval_bytes);
            step!(
                "[6/6] quantized bpb {bpb_q:.6} ({:.1}s)",
                t4.elapsed().as_secs_f64()
            );

            println!("=== FunctionGemma-270M: crate::quant::seal::Seal (activation-aware affine chart), bits={bits} blk={blk}, embed left f32 ===");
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
        "toolcall" => {
            // Real function-calling smoke test: does the model still emit a valid tool call
            // after quantization? Prompt ids come from the REAL tokenizer's own
            // apply_chat_template (`gemma3_ref.py toolcall_prompt`), same discipline as every
            // other real-oracle check in this crate -- not a hand-approximated template.
            let model_dir = &args[2];
            let prompt_ids_path = &args[3];
            let calib_ids_path = &args[4];
            let n_new: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(40);
            let bits: u32 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(4);

            let ckpt =
                Checkpoint::open(model_dir).unwrap_or_else(|e| panic!("open {model_dir}: {e}"));
            let mut model = Gemma3::load(&ckpt);
            let tok = Tokenizer::from_file(&format!("{model_dir}/tokenizer.json"));
            let prompt_ids = read_ids(prompt_ids_path);

            let greedy_decode = |model: &Gemma3, prompt: &[u32], n_new: usize| -> Vec<u32> {
                let mut ids = prompt.to_vec();
                for _ in 0..n_new {
                    let logits = model.forward(&ids);
                    let last = &logits[(ids.len() - 1) * VOCAB..ids.len() * VOCAB];
                    let next = last
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i as u32)
                        .unwrap();
                    ids.push(next);
                }
                ids[prompt.len()..].to_vec()
            };

            let t0 = Instant::now();
            let f32_completion = greedy_decode(&model, &prompt_ids, n_new);
            println!(
                "f32 completion ({:.2}s): {:?}",
                t0.elapsed().as_secs_f64(),
                tok.decode(
                    f32_completion
                        .iter()
                        .map(|&i| i as usize)
                        .collect::<Vec<_>>()
                        .as_slice()
                )
            );

            // Real, domain-matched calibration: the exact real token ids from several real
            // (prompt, model-generated tool-call) rounds through the SAME template -- the actual
            // deployment distribution, not generic prose. `song/AGENTS.md`: quantized token
            // mismatch alone isn't the gate; but calibrating off-distribution is a real,
            // correctable methodology error, not an inherent cost of quantization.
            let calib_ids = read_ids(calib_ids_path);
            let calib = model.calibrate(&calib_ids);
            model.quantize_awq(&calib, bits, 128);

            let t1 = Instant::now();
            let q_completion = greedy_decode(&model, &prompt_ids, n_new);
            println!(
                "quantized (bits={bits}, embed left f32) completion ({:.2}s): {:?}",
                t1.elapsed().as_secs_f64(),
                tok.decode(
                    q_completion
                        .iter()
                        .map(|&i| i as usize)
                        .collect::<Vec<_>>()
                        .as_slice()
                )
            );

            println!(
                "token-level match: {}/{n_new}",
                f32_completion
                    .iter()
                    .zip(&q_completion)
                    .filter(|(a, b)| a == b)
                    .count()
            );
        }
        "toolcall-fold" => {
            // The structural fix, not another quantizer tweak: the quantized dense transformer is
            // fundamentally a LOSSY approximation of an SGD-trained model -- no amount of careful
            // quantization makes it EXACT. Perfect recall for the tool-call's structural tokens
            // (function name, argument keys, control-token syntax) comes from an exact count fold
            // instead. FIRST ATTEMPT at this used `FoldAdapter`, which caps context at order<=4
            // because its key is a raw token ids PACKED into a u128 -- an ARBITRARY limit of that
            // one implementation, not a real constraint (`token_countlm.rs`'s own module doc:
            // "the context is a rolling hash, not a packed integer... There is no order limit").
            // That attempt failed to fire (never matched) because 3-4 tokens of context is not
            // enough to disambiguate "inside get_weather's argument list" from anything else.
            // `TokenCountLM` at a real order (32, comfortably covering the whole
            // "call:get_weather{" prefix) fixes this at the same O(1) lookup cost.
            let model_dir = &args[2];
            let prompt_ids_path = &args[3];
            let calib_ids_path = &args[4];
            let rounds_path = &args[5];
            let n_new: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(20);
            let bits: u32 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(4);

            let ckpt =
                Checkpoint::open(model_dir).unwrap_or_else(|e| panic!("open {model_dir}: {e}"));
            let mut model = Gemma3::load(&ckpt);
            let tok = Tokenizer::from_file(&format!("{model_dir}/tokenizer.json"));
            let prompt_ids = read_ids(prompt_ids_path);

            let calib_ids = read_ids(calib_ids_path);
            let calib = model.calibrate(&calib_ids);
            model.quantize_awq(&calib, bits, 128);
            println!("quantized (bits={bits}, embed left f32)");

            // Real, exact fold: each real (prompt+completion) round folded SEPARATELY (not
            // concatenated -- that would fold spurious cross-round context), order 32 -- deep
            // enough to see the whole structural prefix, still O(1) per lookup regardless. One
            // pass, no gradient; `unfold(&round)` on any one of these would remove it bit-exactly.
            //
            // `TokenCountLM`'s LABEL side (not context -- context is the uncapped rolling hash)
            // is still packed into 13 bits (`vocab must fit TOK_BITS`), and Gemma3's real
            // VOCAB=262144 blows past that -- a real, different limit from `FoldAdapter`'s, on the
            // output side. Same fix as `lfm2_distill.rs` used earlier this session: a compact id
            // for exactly the tokens that actually appear in these real transcripts (a few hundred
            // at most), both context and label remapped through the SAME table so the rolling hash
            // still lines up between fold time and read time.
            let rounds_text = std::fs::read_to_string(rounds_path)
                .unwrap_or_else(|e| panic!("read {rounds_path}: {e}"));
            let mut compact: apeiron::map::hashtrinity::Table<u32, u32> =
                apeiron::map::hashtrinity::Table::new();
            let mut compact_rev: Vec<u32> = Vec::new();
            let to_compact = |real: u32,
                              compact: &mut apeiron::map::hashtrinity::Table<u32, u32>,
                              rev: &mut Vec<u32>|
             -> u32 {
                if let Some(&c) = compact.get(&real) {
                    return c;
                }
                let c = rev.len() as u32;
                compact.insert_with(real, c, |new, _old| new);
                rev.push(real);
                c
            };
            let rounds: Vec<Vec<u32>> = rounds_text
                .lines()
                .map(|l| l.split_whitespace().map(|s| s.parse().unwrap()).collect())
                .filter(|r: &Vec<u32>| !r.is_empty())
                .collect();
            let compact_rounds: Vec<Vec<u32>> = rounds
                .iter()
                .map(|r| {
                    r.iter()
                        .map(|&t| to_compact(t, &mut compact, &mut compact_rev))
                        .collect()
                })
                .collect();
            const ORDER: usize = 32;
            let mut lm = TokenCountLM::new(ORDER, compact_rev.len().max(1));
            for r in &compact_rounds {
                lm.fold(r);
            }
            println!(
                "folded {} real transcripts, order {ORDER} (rolling hash, no u128 cap), {} distinct real tokens (compact label id, no 8191 cap), one pass, no gradient",
                compact_rounds.len(), compact_rev.len()
            );
            let reader = lm.reader();
            let real_to_compact = |real_ids: &[u32]| -> Vec<u32> {
                real_ids
                    .iter()
                    .map(|&t| compact.get(&t).copied().unwrap_or(u32::MAX))
                    .collect()
            };

            // Decode: read the exact fold at the FULL real context each step (mapped through the
            // same compact table). A concentrated attested continuation (few candidates, most of
            // the mass) wins outright -- the domain has decided. A diffuse or empty read falls
            // back to the quantized model's own argmax, unmodified -- no degeneration on free text.
            let mut ids = prompt_ids.clone();
            for _ in 0..n_new {
                let ctx_compact = real_to_compact(&ids);
                let s = reader.read(&ctx_compact);
                let fold_pick = if s.added.len() == 1 && s.added[0].1 > 0.3 * s.total() {
                    Some(s.added[0].0)
                } else if !s.added.is_empty() {
                    s.added
                        .iter()
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .filter(|&&(_, a)| a > 0.5 * s.total())
                        .map(|&(t, _)| t)
                } else {
                    None
                };
                let next = match fold_pick {
                    Some(c) => compact_rev[c as usize],
                    None => {
                        let logits = model.forward(&ids);
                        let last = &logits[(ids.len() - 1) * VOCAB..ids.len() * VOCAB];
                        last.iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .map(|(i, _)| i as u32)
                            .unwrap()
                    }
                };
                ids.push(next);
            }
            let completion = &ids[prompt_ids.len()..];
            println!(
                "quantized + fold-refined completion: {:?}",
                tok.decode(
                    completion
                        .iter()
                        .map(|&i| i as usize)
                        .collect::<Vec<_>>()
                        .as_slice()
                )
            );
        }
        "ifstruct-fold" => {
            // The structural fix applied to a REAL benchmark (IFStruct, Liquid4All), and the
            // speed point taken seriously, and taken all the way: PURE fold, no transformer
            // anywhere in this path. Fold ONE real, hand-verified valid example (prompt +
            // schema-correct completion) into TokenCountLM at real order; generate for a
            // (possibly different) real query prompt, reading the fold at every step. When the
            // fold has decided (concentrated) evidence, emit it -- O(1), the same rolling-hash-
            // probe cost measured flat at 0.008ms across a 10MB haystack. When the fold has NO
            // evidence at a position, that is not a cue to ask a slower oracle -- it means
            // generation has reached the boundary of what was ever folded in, which IS the stop
            // condition. (A transformer fallback here was the wrong move on its own terms: it's
            // also why an earlier run leaked unrelated content past the end of a valid, complete
            // JSON object -- the empty-evidence position was correctly telling the code "you're
            // done," and the code answered a different question instead.) No model is loaded at
            // all for this mode -- there is nothing here for it to do.
            let query_prompt_ids_path = &args[2];
            let round_ids_path = &args[3];
            let n_new: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2000);
            let out_path = args.get(5).map(String::as_str);
            let tok_dir = args.get(6).map(String::as_str);

            let query_ids = read_ids(query_prompt_ids_path);
            // One real round per LINE, folded separately -- concatenating them would fold
            // spurious cross-round context (the end of round N looks like it precedes the start
            // of round N+1, which never really happened).
            let rounds_text = std::fs::read_to_string(round_ids_path)
                .unwrap_or_else(|e| panic!("read {round_ids_path}: {e}"));
            let rounds: Vec<Vec<u32>> = rounds_text
                .lines()
                .map(|l| l.split_whitespace().map(|s| s.parse().unwrap()).collect())
                .filter(|r: &Vec<u32>| !r.is_empty())
                .collect();
            let mut compact: apeiron::map::hashtrinity::Table<u32, u32> =
                apeiron::map::hashtrinity::Table::new();
            let mut compact_rev: Vec<u32> = Vec::new();
            let to_compact = |real: u32,
                              compact: &mut apeiron::map::hashtrinity::Table<u32, u32>,
                              rev: &mut Vec<u32>|
             -> u32 {
                if let Some(&c) = compact.get(&real) {
                    return c;
                }
                let c = rev.len() as u32;
                compact.insert_with(real, c, |new, _old| new);
                rev.push(real);
                c
            };
            let compact_rounds: Vec<Vec<u32>> = rounds
                .iter()
                .map(|r| {
                    r.iter()
                        .map(|&t| to_compact(t, &mut compact, &mut compact_rev))
                        .collect()
                })
                .collect();
            const ORDER: usize = 64; // deep enough to cover the whole JSON nesting skeleton
            let mut lm = TokenCountLM::new(ORDER, compact_rev.len().max(1));
            for r in &compact_rounds {
                lm.fold(r);
            }
            eprintln!(
                "folded {} real example rounds ({} total tokens, order {ORDER}), {} distinct real tokens, one pass each, no gradient",
                compact_rounds.len(), rounds.iter().map(Vec::len).sum::<usize>(), compact_rev.len()
            );
            let reader = lm.reader();
            let real_to_compact = |real_ids: &[u32]| -> Vec<u32> {
                real_ids
                    .iter()
                    .map(|&t| compact.get(&t).copied().unwrap_or(u32::MAX))
                    .collect()
            };

            let mut ids = query_ids.clone();
            let mut fold_served = 0usize;
            let t_all = Instant::now();
            let mut stop_reason = "n_new exhausted";
            for _ in 0..n_new {
                let ctx_compact = real_to_compact(&ids);
                let s = reader.read(&ctx_compact);
                let fold_pick = if s.added.len() == 1 && s.added[0].1 > 0.3 * s.total() {
                    Some(s.added[0].0)
                } else if !s.added.is_empty() {
                    s.added
                        .iter()
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .filter(|&&(_, a)| a > 0.5 * s.total())
                        .map(|&(t, _)| t)
                } else {
                    None
                };
                let Some(c) = fold_pick else {
                    // No evidence at this context -- not "ask something else," this IS the stop
                    // condition: generation has reached the edge of what was ever folded in.
                    stop_reason = "fold evidence exhausted (no transformer fallback)";
                    break;
                };
                fold_served += 1;
                let next = compact_rev[c as usize];
                ids.push(next);
                // real stop ids, read from this checkpoint's own generation_config.json
                // (eos_token_id: [1, 1, 50, 106]), not guessed.
                if [1u32, 50, 106].contains(&next) {
                    stop_reason = "real eos token";
                    break;
                }
            }
            let total_dt = t_all.elapsed();
            let completion = &ids[query_ids.len()..];
            let text = match tok_dir {
                Some(dir) => {
                    let tok = Tokenizer::from_file(&format!("{dir}/tokenizer.json"));
                    tok.decode(
                        completion
                            .iter()
                            .map(|&i| i as usize)
                            .collect::<Vec<_>>()
                            .as_slice(),
                    )
                }
                None => completion
                    .iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(" "),
            };
            eprintln!(
                "\n{fold_served} tokens, ALL fold-served, 0 transformer calls, stopped on: {stop_reason} \
                 ({:.4}s total, {:.4}ms/tok avg)",
                total_dt.as_secs_f64(),
                if fold_served > 0 { total_dt.as_secs_f64() * 1000.0 / fold_served as f64 } else { 0.0 }
            );
            if let Some(p) = out_path {
                std::fs::write(p, &text).unwrap_or_else(|e| panic!("write {p}: {e}"));
                eprintln!("wrote completion -> {p}");
            } else {
                println!("{text}");
            }
        }
        "hybrid-fold" => {
            // The real synthesis, not either extreme this session already tried: `toolcall`'s
            // greedy_decode calls the real model EVERY step (~28s/token, no KV-cache -- fine for
            // a smoke test, not for a benchmark run); `ifstruct-fold` calls it NEVER, so a 6-shot
            // toy fold could only ever replay memorized structure. This mode is fold-FIRST: read
            // the real, persisted 138K-example fold (`toolcorpus_fold.rs --seed`), and only pay
            // for a real forward pass on the steps where the fold has no decisive evidence --
            // which a corpus this size should make rare, not the common case. `Sparse::densify`
            // is what makes the fallback safe rather than a guess: it layers the fold's KN
            // evidence over the model's own real softmax, so an empty/diffuse fold read degrades
            // EXACTLY to the model's own prediction, never something invented.
            let model_dir = &args[2];
            let seed_path = &args[3];
            let calib_ids_path = &args[4];
            let prompt_ids_path = &args[5];
            let n_new: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(60);
            let bits: u32 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(4);

            let t_load = Instant::now();
            let lm =
                TokenCountLM::load(seed_path).unwrap_or_else(|e| panic!("load {seed_path}: {e}"));
            eprintln!(
                "loaded real fold: order {}, link_conflicts {}, {:.2}s",
                lm.order(),
                lm.link_conflicts(),
                t_load.elapsed().as_secs_f64()
            );
            let reader = lm.reader();

            let ckpt =
                Checkpoint::open(model_dir).unwrap_or_else(|e| panic!("open {model_dir}: {e}"));
            let mut model = Gemma3::load(&ckpt);
            let tok = Tokenizer::from_file(&format!("{model_dir}/tokenizer.json"));
            let calib_ids = read_ids(calib_ids_path);
            let calib = model.calibrate(&calib_ids);
            model.quantize_awq(&calib, bits, 128);

            let prompt_ids = read_ids(prompt_ids_path);
            let mut ids = prompt_ids.clone();
            let (mut fold_served, mut model_served) = (0usize, 0usize);
            let t_all = Instant::now();
            let mut stop_reason = "n_new exhausted";
            for _ in 0..n_new {
                let s = reader.read(&ids);
                let decisive = if s.added.len() == 1 && s.added[0].1 > 0.3 * s.total() {
                    Some(s.added[0].0)
                } else if !s.added.is_empty() {
                    s.added
                        .iter()
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .filter(|&&(_, a)| a > 0.5 * s.total())
                        .map(|&(t, _)| t)
                } else {
                    None
                };
                let next = if let Some(c) = decisive {
                    fold_served += 1;
                    c
                } else {
                    model_served += 1;
                    let logits = model.forward(&ids);
                    let last = &logits[(ids.len() - 1) * VOCAB..ids.len() * VOCAB];
                    let max = last.iter().cloned().fold(f32::MIN, f32::max);
                    let exp: Vec<f64> = last.iter().map(|&x| ((x - max) as f64).exp()).collect();
                    let sum: f64 = exp.iter().sum();
                    let floor: Vec<f64> = exp.iter().map(|&e| e / sum).collect();
                    let dense = s.densify(&floor);
                    dense
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i as u32)
                        .unwrap()
                };
                ids.push(next);
                if [1u32, 50, 106].contains(&next) {
                    stop_reason = "real eos token";
                    break;
                }
            }
            let total_dt = t_all.elapsed();
            let completion = &ids[prompt_ids.len()..];
            eprintln!(
                "\n{} tokens: {fold_served} fold-served (O(1)), {model_served} model-served (real forward), stopped on: {stop_reason} ({:.3}s total)",
                completion.len(),
                total_dt.as_secs_f64()
            );
            println!(
                "{}",
                tok.decode(
                    completion
                        .iter()
                        .map(|&i| i as usize)
                        .collect::<Vec<_>>()
                        .as_slice()
                )
            );
        }
        _ => {
            eprintln!("usage: gemma3_bench parity <model_dir> <ids_file> <oracle_logits_f64>");
            eprintln!("       gemma3_bench bpb <model_dir> <text_file>");
            eprintln!("       gemma3_bench quantize-awq <model_dir> <calib_text_file> <eval_text_file> [bits] [blk]");
            eprintln!("       gemma3_bench toolcall <model_dir> <prompt_ids_file> <calib_text_file> [n_new] [bits]");
            eprintln!("       gemma3_bench toolcall-fold <model_dir> <prompt_ids_file> <calib_ids_file> <rounds_ids_file> [n_new] [bits]");
            eprintln!("       gemma3_bench ifstruct-fold <query_prompt_ids_file> <round_ids_file> [n_new] [out_path] [tokenizer_dir]");
            eprintln!("       gemma3_bench hybrid-fold <model_dir> <seed_path> <calib_ids_file> <prompt_ids_file> [n_new] [bits]");
            std::process::exit(1);
        }
    }
}
