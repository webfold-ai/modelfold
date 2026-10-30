//! `lfm3_score` — reference scoring of `LiquidAI/LFM3-1.7B` (`modelfold::arch::lfm3::core::Lfm3`): teacher-forced
//! bits per byte on a FIXED byte window of a held-out file, a sliding window of `--ctx` tokens with stride `--stride`
//! (each token scored once, by the first window that can reach it), and a per-token `p_true` dump with the sidecar of
//! `examples/eval_common` (unit `token`).
//!
//! ```text
//! lfm3_score <model_dir> <heldout_file> <out_prefix> [--start 0] [--bytes 100000] [--ctx 2048] [--stride 1024]
//!            [--max-windows N]
//! ```
//!
//! The span is `[start, start + bytes)` of `heldout_file`, snapped inward to UTF-8 character boundaries (the tokenizer
//! takes text); its offsets and sha256 are printed and written to the sidecar. The token stream is `[<|startoftext|>]
//! + encode(span)`: every token of the span is a target, the first one with only the bos as context. bits/byte is the
//! sum of the token NLLs in bits over the raw UTF-8 byte count of the span.
//!
//! LFM3's own training data may contain these corpora (Wikipedia/enwik8, GitHub code): the number is a reference
//! ceiling, not a clean held-out comparison.

use modelfold::arch::lfm3::core::{Lfm3, BOS};
use modelfold::data::safetensors::Checkpoint;
use modelfold::tokenizer::Tokenizer;
use std::time::Instant;

#[path = "eval_common/mod.rs"]
mod eval_common;

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: lfm3_score <model_dir> <heldout_file> <out_prefix> [--start N] [--bytes N] [--ctx N] [--stride N] [--max-windows N]");
        std::process::exit(2);
    }
    let (dir, data_path, out) = (&args[1], &args[2], &args[3]);
    let start: u64 = arg(&args, "--start").unwrap_or(0);
    let want: usize = arg(&args, "--bytes").unwrap_or(100_000);
    let ctx: usize = arg(&args, "--ctx").unwrap_or(2048);
    let stride: usize = arg(&args, "--stride").unwrap_or(1024);
    let max_windows: usize = arg(&args, "--max-windows").unwrap_or(usize::MAX);

    // the span, snapped to character boundaries
    let raw = eval_common::read_span(data_path, start, want)
        .unwrap_or_else(|e| panic!("read {data_path}: {e}"));
    let mut a = 0;
    while a < raw.len() && (raw[a] & 0xC0) == 0x80 {
        a += 1; // skip continuation bytes at the front
    }
    let mut b = raw.len();
    loop {
        match std::str::from_utf8(&raw[a..b]) {
            Ok(_) => break,
            Err(e) if e.error_len().is_none() => b = a + e.valid_up_to(), // an incomplete char at the end
            Err(e) => panic!(
                "{data_path}: invalid UTF-8 inside the span at byte {}",
                start + (a + e.valid_up_to()) as u64
            ),
        }
    }
    let span = &raw[a..b];
    let text = std::str::from_utf8(span).unwrap();
    let (span_start, span_end) = (start + a as u64, start + b as u64);
    let dg = eval_common::file_digests(data_path, (0, 0), (span_start, span_end)).expect("digest");
    println!(
        "span: {data_path} bytes [{span_start}, {span_end}) = {} bytes, span sha256 {}, file sha256 {} ({} bytes)",
        span.len(),
        dg.eval,
        dg.file,
        dg.file_len
    );

    let t_load = Instant::now();
    let ckpt = Checkpoint::open(dir).unwrap_or_else(|e| panic!("open {dir}: {e}"));
    let model = Lfm3::load(&ckpt);
    let tok = Tokenizer::from_file(&format!("{dir}/tokenizer.json"));
    println!("loaded in {:.1}s", t_load.elapsed().as_secs_f64());

    let mut ids = vec![BOS];
    ids.extend(tok.encode(text).into_iter().map(|i| i as u32));
    let rt = tok.decode(&ids[1..].iter().map(|&i| i as usize).collect::<Vec<_>>());
    assert_eq!(rt, text, "tokenizer round trip failed on the scored span");
    println!(
        "{} tokens (+bos), {:.3} bytes/token, round trip exact",
        ids.len() - 1,
        span.len() as f64 / (ids.len() - 1) as f64
    );

    let plan = eval_common::strided_plan(ids.len(), ctx, stride).unwrap_or_else(|| {
        // shorter than one window: a single window over everything
        vec![eval_common::Win {
            start: 0,
            first_r: 0,
        }]
    });
    let single = ids.len() < ctx + 1;
    let n_win = plan.len().min(max_windows);
    println!(
        "plan: {} windows of {ctx} tokens, stride {stride} (running {n_win})",
        plan.len()
    );

    let mut p: Vec<f32> = Vec::with_capacity(ids.len() - 1);
    let mut fwd_tokens = 0usize;
    let t_run = Instant::now();
    for (wi, w) in plan.iter().take(n_win).enumerate() {
        let tw = Instant::now();
        let end = if single { ids.len() } else { w.start + ctx + 1 };
        let win = &ids[w.start..end];
        let scored = model.score_window(win, w.first_r);
        fwd_tokens += win.len() - 1;
        p.extend_from_slice(&scored);
        println!(
            "window {wi}/{}: start {} scored {} in {:.1}s ({:.3}s per forwarded token), elapsed {:.0}s",
            plan.len(),
            w.start,
            scored.len(),
            tw.elapsed().as_secs_f64(),
            tw.elapsed().as_secs_f64() / (win.len() - 1) as f64,
            t_run.elapsed().as_secs_f64()
        );
    }
    let dt = t_run.elapsed().as_secs_f64();
    let n_scored = p.len();
    let bits: f64 = p.iter().map(|&x| -f64::from(x).log2()).sum();
    // bytes covered by the scored tokens (all of the span when every window ran)
    let scored_bytes = tok
        .decode(
            &ids[1..=n_scored]
                .iter()
                .map(|&i| i as usize)
                .collect::<Vec<_>>(),
        )
        .len();
    println!(
        "scored {n_scored} tokens covering {scored_bytes} of {} bytes: {:.4} bits/token, {:.4} bits/byte",
        span.len(),
        bits / n_scored as f64,
        bits / scored_bytes as f64
    );
    println!(
        "time {dt:.0}s: {:.3}s per scored token, {:.3}s per forwarded token ({fwd_tokens} forwarded)",
        dt / n_scored as f64,
        dt / fwd_tokens as f64
    );

    let side = eval_common::Sidecar {
        unit: "token",
        model: "LiquidAI/LFM3-1.7B@ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7 (modelfold arch::lfm3, CPU, bf16 weights, f32 activations)".to_string(),
        flags: args[1..].join(" "),
        data_path: data_path.clone(),
        data_sha256: dg.file.clone(),
        data_len: dg.file_len,
        train_start: 0,
        train_end: 0,
        eval_start: span_start,
        eval_len: span.len() as u64,
        first_scored: 1,
        last_scored: n_scored as u64,
        count: n_scored as u64,
        eval_mode: "strided".to_string(),
        block: ctx,
        stride,
        context_bytes: 0,
        seed: 0,
        dump_sha256: String::new(),
        extra: format!(
            "\"span_start\":{span_start},\"span_end\":{span_end},\"span_bytes\":{},\"span_sha256\":{},\"scored_bytes\":{scored_bytes},\
             \"tokenizer\":\"LFM3 tokenizer.json sha256 7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701\",\
             \"stream\":\"[bos] + encode(span), target i is stream[i] for i in 1..=count\",\"bits\":{bits},\"seconds\":{dt},\
             \"forwarded_tokens\":{fwd_tokens},\"windows_run\":{n_win}",
            span.len(),
            eval_common::json_str(&dg.eval)
        ),
    };
    eval_common::write_dump(&format!("{out}.f32"), &p, side).expect("write dump");
    let id_bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    std::fs::write(format!("{out}.ids.u32"), id_bytes).expect("write ids");
    println!("wrote {out}.f32 (+ .json sidecar) and {out}.ids.u32");
}
