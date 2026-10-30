//! `lfm3_distill` — the fold, not the replay (`examples/lfm2_distill.rs`), with `LiquidAI/LFM3-1.7B` as the teacher.
//! `modelfold::arch::lfm3::core::Lfm3` runs ONCE over `--tokens` tokens of training text; its predicted distribution at
//! every position (top-`k` of it, scaled to integer weights) is folded into a `TokenCountLM` through `fold_labeled`:
//! one pass, no gradient. The student shares the teacher's tokenizer, so it is scored on exactly the tokens
//! `lfm3_score` scored, and a plain count fold of the same training tokens (one-hot next token) is scored next to it.
//!
//! ```text
//! lfm3_distill <model_dir> <train_text> <lfm3_dump_prefix> <out_prefix> [--tokens 20000] [--orders 2,3,4] [--top-k 16]
//! ```
//!
//! `lfm3_dump_prefix` is the `lfm3_score` output prefix of the held-out span (its `.f32.json` and `.ids.u32`). Prints
//! the teacher's, the distilled student's and the plain fold's bits per byte on that span, state sizes, the teacher
//! forward time over the training tokens and the students' read speed, and writes token `p_true` dumps for
//! `eval_report`.

use modelfold::arch::lfm3::core::{Lfm3, BOS, VOCAB};
use modelfold::data::safetensors::Checkpoint;
use modelfold::TokenCountLM;
use std::time::Instant;

#[path = "eval_common/mod.rs"]
mod eval_common;

#[path = "lfm3_common/mod.rs"]
mod lfm3_common;
use lfm3_common::LfmTok;

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

/// The `k` largest logits as `(token, logit)`, largest first.
fn top_k(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in row.iter().enumerate() {
        if best.len() == k && v <= best[k - 1].1 {
            continue;
        }
        let at = best.partition_point(|&(_, b)| b >= v);
        best.insert(at, (i as u32, v));
        best.truncate(k);
    }
    best
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: lfm3_distill <model_dir> <train_text> <lfm3_dump_prefix> <out_prefix> [--tokens N] [--orders a,b] [--top-k K]");
        std::process::exit(2);
    }
    let (dir, train_path, lfm, out) = (&args[1], &args[2], &args[3], &args[4]);
    let n_tok: usize = arg(&args, "--tokens").unwrap_or(20_000);
    let kk: usize = arg(&args, "--top-k").unwrap_or(16);
    let orders: Vec<usize> = arg::<String>(&args, "--orders")
        .unwrap_or_else(|| "2,3,4".to_string())
        .split(',')
        .map(|s| s.trim().parse().expect("orders"))
        .collect();

    let side: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{lfm}.f32.json")).expect("sidecar"))
            .expect("json");
    let raw = std::fs::read(format!("{lfm}.ids.u32")).expect("ids");
    let ids: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let count = side["count"].as_u64().unwrap() as usize;
    let span_bytes = side["scored_bytes"].as_u64().unwrap() as f64;
    let teacher_p = eval_common::read_ptrue(&format!("{lfm}.f32")).expect("teacher dump");
    let teacher_bits: f64 = teacher_p.iter().map(|&x| -f64::from(x).log2()).sum();
    println!(
        "held-out span: {count} tokens, {span_bytes} bytes; teacher (strided scoring from lfm3_score): {:.4} bits/byte",
        teacher_bits / span_bytes
    );

    let t0 = Instant::now();
    let ckpt = Checkpoint::open(dir).unwrap_or_else(|e| panic!("open {dir}: {e}"));
    let model = Lfm3::load(&ckpt);
    let tok = LfmTok::load(dir);
    println!("loaded in {:.1}s", t0.elapsed().as_secs_f64());

    // the training tokens: the first `n_tok` tokens of the text, bos first
    let bytes = std::fs::read(train_path).unwrap_or_else(|e| panic!("read {train_path}: {e}"));
    let take = bytes.len().min(n_tok * 8);
    let text = String::from_utf8_lossy(&bytes[..take]).into_owned();
    let mut train = vec![BOS];
    train.extend(tok.encode(&text));
    train.truncate(n_tok + 1);
    assert_eq!(
        train.len(),
        n_tok + 1,
        "train text too short for {n_tok} tokens"
    );
    println!("train: {} tokens from {train_path}", train.len() - 1);

    // ── THE TEACHER RUNS ONCE over the training tokens: one stateful pass, so position t has all earlier tokens
    // as context. Its top-k softmax at each position becomes weighted (context, label) observations.
    const SCALE: f64 = 100_000.0;
    let rows = train.len() - 1;
    let mut obs: Vec<Vec<(u32, i64)>> = Vec::with_capacity(rows);
    let t1 = Instant::now();
    let mut st = model.new_state();
    let mut done = 0;
    while done < rows {
        let end = (done + 512).min(rows);
        let hid = model.forward_hidden(&mut st, &train[done..end]);
        model.for_each_logits(&hid, end - done, |_, row| {
            let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let z: f64 = row.iter().map(|&v| ((v as f64) - m).exp()).sum();
            let tk = top_k(row, kk);
            obs.push(
                tk.iter()
                    .map(|&(t, l)| (t, ((((l as f64) - m).exp() / z) * SCALE).round() as i64))
                    .filter(|&(_, w)| w > 0)
                    .collect(),
            );
        });
        done = end;
        println!(
            "  teacher {done}/{rows} tokens, {:.0}s",
            t1.elapsed().as_secs_f64()
        );
    }
    let teach_s = t1.elapsed().as_secs_f64();
    println!(
        "teacher forward over {rows} training tokens: {teach_s:.1}s ({:.3}s/token); the only time the weights run here",
        teach_s / rows as f64
    );

    // keep the teacher's folded observations so `lfm3_spec` can build the same student without a second teacher
    // pass: little-endian u32 rows, then per row u32 n and n * (u32 token, i64 weight); the training tokens go first
    {
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(&(rows as u32).to_le_bytes());
        for &t in &train {
            b.extend_from_slice(&t.to_le_bytes());
        }
        for row in &obs {
            b.extend_from_slice(&(row.len() as u32).to_le_bytes());
            for &(t, w) in row {
                b.extend_from_slice(&t.to_le_bytes());
                b.extend_from_slice(&w.to_le_bytes());
            }
        }
        std::fs::write(format!("{out}.obs.bin"), b).expect("write obs");
    }

    for &order in &orders {
        for distilled in [true, false] {
            let name = if distilled { "distilled" } else { "plain" };
            let t2 = Instant::now();
            let mut lm =
                TokenCountLM::with_capacity(order, VOCAB, rows * if distilled { kk } else { 1 });
            if distilled {
                for t in 0..rows {
                    let ctx = &train[(t + 1).saturating_sub(order)..=t];
                    for &(label, w) in &obs[t] {
                        lm.fold_labeled(ctx, label, w);
                    }
                }
            } else {
                lm.fold(&train[1..]);
            }
            let fold_s = t2.elapsed().as_secs_f64();
            let reader = lm.reader();
            let t3 = Instant::now();
            let mut p = Vec::with_capacity(count);
            for t in 1..=count {
                let ctx = &ids[t.saturating_sub(order)..t];
                p.push((reader.prob(ctx, ids[t]) as f32).clamp(f32::MIN_POSITIVE, 1.0));
            }
            let read_s = t3.elapsed().as_secs_f64();
            let bits: f64 = p.iter().map(|&x| -f64::from(x).log2()).sum();
            println!(
                "order {order} {name:>9}: {:.4} bits/byte ({:.4} bits/token), state {:.2} MB, fold {fold_s:.2}s, read {:.0} tok/s (teacher: {:.4} bits/byte, {:.2} tok/s forward)",
                bits / span_bytes,
                bits / count as f64,
                reader.size_bytes() as f64 / 1e6,
                count as f64 / read_s.max(1e-9),
                teacher_bits / span_bytes,
                rows as f64 / teach_s
            );
            let sc = eval_common::Sidecar {
                unit: "token",
                model: format!(
                    "TokenCountLM order {order} {name} (LFM3 teacher top-{kk}, {rows} tokens of {train_path})"
                ),
                flags: args[1..].join(" "),
                data_path: side["data_path"].as_str().unwrap().to_string(),
                data_sha256: side["data_sha256"].as_str().unwrap().to_string(),
                data_len: side["data_len"].as_u64().unwrap(),
                train_start: 0,
                train_end: take as u64,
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
                    "\"span_sha256\":{},\"scored_bytes\":{span_bytes},\"state_bytes\":{},\"fold_seconds\":{fold_s},\"read_seconds\":{read_s},\"teacher_forward_seconds\":{teach_s}",
                    eval_common::json_str(side["span_sha256"].as_str().unwrap()),
                    reader.size_bytes()
                ),
            };
            eval_common::write_dump(&format!("{out}.o{order}.{name}.f32"), &p, sc).expect("dump");
        }
    }
}
