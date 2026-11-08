//! `lfm3_spec` — a speculative-decoding probe: a `TokenCountLM` as DRAFTER for `LiquidAI/LFM3-1.7B` as TARGET, with
//! exact speculative sampling (`modelfold::arch::lfm3::core::speculative_accept`: draft `k` tokens, verify them in one
//! target pass, accept/reject so the output distribution equals the target's). The acceptance rule is tested for
//! losslessness in `src/arch/lfm3.rs` (`speculative_acceptance_is_lossless`); this example measures a count-table
//! drafter only. It does not implement or claim any result of FlashMap (arXiv 2610.24365), which conditions a flow-map
//! block drafter on the target's hidden states.
//!
//! ```text
//! lfm3_spec <model_dir> <train_text> <lfm3_dump_prefix> [--order 4] [--ks 4,8] [--new 64] [--prompt 128]
//!           [--train-bytes 8000000] [--obs FILE.obs.bin] [--seed 1]
//! ```
//!
//! The prompt is the first `--prompt` tokens of the held-out span of `lfm3_dump_prefix`; `--new` tokens are sampled
//! at temperature 1 from the target, once autoregressively (the baseline: one target pass per token) and once per
//! `k` and drafter. Prints mean accepted draft tokens per verification, tokens emitted per verification, seconds per
//! generated token and the end-to-end speedup over the baseline. Each configuration is one run on a shared box
//! (measured, n=1): the speedup carries that noise, and sampled continuations differ between runs by design (the
//! sample is random; only its distribution is the target's).

use modelfold::arch::lfm3::core::{sample_from, softmax_f64, speculative_accept, Lfm3, BOS};
use modelfold::data::safetensors::Checkpoint;
use modelfold::TokenCountLM;
use std::time::Instant;

#[path = "lfm3_common/mod.rs"]
mod lfm3_common;
use lfm3_common::LfmTok;

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: lfm3_spec <model_dir> <train_text> <lfm3_dump_prefix> [--order N] [--ks a,b] [--new N] [--prompt N] [--train-bytes N] [--obs FILE] [--seed N]");
        std::process::exit(2);
    }
    let (dir, train_path, lfm) = (&args[1], &args[2], &args[3]);
    let order: usize = arg(&args, "--order").unwrap_or(4);
    let ks: Vec<usize> = arg::<String>(&args, "--ks")
        .unwrap_or_else(|| "4,8".to_string())
        .split(',')
        .map(|s| s.trim().parse().expect("ks"))
        .collect();
    let n_new: usize = arg(&args, "--new").unwrap_or(64);
    let n_prompt: usize = arg(&args, "--prompt").unwrap_or(128);
    let train_bytes: usize = arg(&args, "--train-bytes").unwrap_or(8_000_000);
    let seed: u64 = arg(&args, "--seed").unwrap_or(1);
    let obs_path: Option<String> = arg(&args, "--obs");

    let raw = std::fs::read(format!("{lfm}.ids.u32")).expect("ids");
    let ids: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let prompt: Vec<u32> = ids[..=n_prompt].to_vec();
    assert_eq!(prompt[0], BOS);

    let t0 = Instant::now();
    let ckpt = Checkpoint::open(dir).unwrap_or_else(|e| panic!("open {dir}: {e}"));
    let model = Lfm3::load(&ckpt);
    let tok = LfmTok::load(dir);
    println!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let vocab = model.cfg().vocab;
    let (h, kd) = (
        model.cfg().hidden,
        model.cfg().kv_heads * model.cfg().head_dim,
    );

    // drafters: plain count fold of the ladder train bytes, and (when the observations of `lfm3_distill` are given)
    // the distilled student
    let bytes = std::fs::read(train_path).unwrap_or_else(|e| panic!("read {train_path}: {e}"));
    let text = String::from_utf8_lossy(&bytes[..bytes.len().min(train_bytes)]).into_owned();
    let train: Vec<u32> = tok.encode(&text);
    let mut plain = TokenCountLM::with_capacity(order, vocab, train.len());
    plain.fold(&train);
    let plain = plain.reader();
    println!(
        "plain drafter: order {order}, {} train tokens, {:.1} MB",
        train.len(),
        plain.size_bytes() as f64 / 1e6
    );
    let distilled = obs_path.as_ref().map(|p| {
        let b = std::fs::read(p).unwrap_or_else(|e| panic!("read {p}: {e}"));
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let rows = u32_at(0) as usize;
        let mut o = 4;
        let toks: Vec<u32> = (0..=rows).map(|i| u32_at(o + 4 * i)).collect();
        o += 4 * (rows + 1);
        let mut lm = TokenCountLM::new(order, vocab);
        for t in 0..rows {
            let n = u32_at(o) as usize;
            o += 4;
            let ctx = &toks[(t + 1).saturating_sub(order)..=t];
            for _ in 0..n {
                let label = u32_at(o);
                let w = i64::from_le_bytes(b[o + 4..o + 12].try_into().unwrap());
                o += 12;
                lm.fold_labeled(ctx, label, w);
            }
        }
        let r = lm.reader();
        println!(
            "distilled drafter: order {order}, {rows} teacher tokens, {:.2} MB",
            r.size_bytes() as f64 / 1e6
        );
        r
    });

    // ── baseline: one target pass per token, sampled at temperature 1
    let mut rng = Rng(seed);
    let t1 = Instant::now();
    let mut st = model.new_state();
    let mut logits = model.prefill(&mut st, &prompt);
    let prefill_s = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let mut base_out = Vec::new();
    for _ in 0..n_new {
        let x = sample_from(&softmax_f64(&logits), rng.uniform());
        base_out.push(x);
        logits = model.step(&mut st, x);
    }
    let base_s = t2.elapsed().as_secs_f64();
    let base_tps = base_s / n_new as f64;
    println!(
        "\nbaseline: prefill {} tokens {prefill_s:.1}s; {n_new} sampled tokens in {base_s:.1}s = {base_tps:.3}s/token (one target pass each)",
        prompt.len()
    );
    println!(
        "  sample: {:?}",
        tok.decode(&base_out).chars().take(120).collect::<String>()
    );

    // ── speculative rounds
    let drafters: Vec<(&str, &modelfold::arch::token_countlm::Reader)> = {
        let mut v = vec![("plain", &plain)];
        if let Some(d) = distilled.as_ref() {
            v.push(("distilled", d));
        }
        v
    };
    for &k in &ks {
        for (name, drafter) in &drafters {
            let mut rng = Rng(seed ^ 0x5eed);
            let mut uni = || rng.uniform();
            let mut st = model.new_state_slack(k);
            // feed all of the prompt but its last token; that one is the pending token of the first round
            let _ = model.forward_hidden(&mut st, &prompt[..prompt.len() - 1]);
            let mut committed: Vec<u32> = prompt.clone();
            let mut out: Vec<u32> = Vec::new();
            let (mut rounds, mut accepted_total) = (0usize, 0usize);
            let (mut t_draft, mut t_verify) = (0f64, 0f64);
            let t3 = Instant::now();
            while out.len() < n_new {
                // draft k tokens from the drafter, each from its own distribution q_i
                let td = Instant::now();
                let mut draft: Vec<u32> = Vec::with_capacity(k);
                let mut q: Vec<Vec<f64>> = Vec::with_capacity(k);
                let mut pre = committed.clone();
                for _ in 0..k {
                    let ctx = &pre[pre.len().saturating_sub(order)..];
                    let d = drafter.dist(ctx);
                    let x = sample_from(&d, uni());
                    q.push(d);
                    draft.push(x);
                    pre.push(x);
                }
                t_draft += td.elapsed().as_secs_f64();
                // verify: one target pass over [pending, d_1 .. d_k]; row i of the output is the target's
                // distribution after the prefix up to and including input i
                let tv = Instant::now();
                let mut block = vec![*committed.last().unwrap()];
                block.extend_from_slice(&draft);
                let hid = model.forward_hidden(&mut st, &block);
                let lg = model.logits_of(&hid, block.len());
                let p: Vec<Vec<f64>> = (0..block.len())
                    .map(|i| softmax_f64(&lg[i * vocab..(i + 1) * vocab]))
                    .collect();
                t_verify += tv.elapsed().as_secs_f64();
                let (acc, extra) = speculative_accept(&p, &q, &draft, &mut uni);
                // the target consumed k + 1 inputs; keep the pending token and the accepted drafts only
                st.rewind(k - acc, h, kd);
                committed.extend_from_slice(&draft[..acc]);
                committed.push(extra);
                out.extend_from_slice(&draft[..acc]);
                out.push(extra);
                accepted_total += acc;
                rounds += 1;
            }
            let dt = t3.elapsed().as_secs_f64();
            let emitted = out.len();
            println!(
                "k {k} {name:>9}: {rounds} verifications, mean accepted {:.2} of {k}, tokens per verification {:.2}; {:.3}s/token (draft {:.3}s + verify {:.3}s per round) -> speedup {:.2}x over baseline {base_tps:.3}s/token",
                accepted_total as f64 / rounds as f64,
                emitted as f64 / rounds as f64,
                dt / emitted as f64,
                t_draft / rounds as f64,
                t_verify / rounds as f64,
                base_tps / (dt / emitted as f64)
            );
            println!(
                "  sample: {:?}",
                tok.decode(&out).chars().take(120).collect::<String>()
            );
        }
    }
}
