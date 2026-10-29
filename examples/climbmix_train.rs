//! Token-level countlm on REAL data (climbmix, GPT-2 tokens): bits/token + generation.
//! Proves the token face is coherent at scale where the 40-pair byte toy was derp.
//!   cargo run --release -p modelfold --example climbmix_train -- [order] [train_M] [ids...]
//!       [--tokens FILE] [--dump-nll FILE] [--tokenizer tokenizer.json]
//! (the two positionals come first; flags after them. `--tokens` defaults to the original path.)
//!
//! The score is bits per TOKEN, and token perplexity (`2^bits`) depends on the tokenizer: it is not comparable across
//! tokenizers, and not with a byte model's bits per byte. This example has no per-token byte counts of its own, so
//! bits per RAW SOURCE byte is reported only when `--tokenizer FILE` (the HuggingFace `tokenizer.json` that made the
//! ids) is given: the scored target tokens are decoded together and the bits are divided by the byte length of that
//! text. Without it the run says the figure is unavailable; nothing is estimated.
//! `--dump-nll FILE` writes `P(true token)` of every scored token (little-endian f32, unit `token` in `FILE.json`).
use modelfold::{TokenLM, TokenReader, Tokenizer};
use std::time::Instant;

#[path = "eval_common/mod.rs"]
mod eval_common;

fn flag<T: std::str::FromStr>(name: &str) -> Option<T> {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1))
        .and_then(|v| v.parse().ok())
}

fn main() {
    let order: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let train_m: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(40);
    let tokens_path: String = flag("--tokens")
        .unwrap_or_else(|| "/home/socol/models/data/climbmix/tokens_u16.bin".to_string());
    let dump: Option<String> = flag("--dump-nll");
    let tokenizer: Option<String> = flag("--tokenizer");
    let raw = std::fs::read(&tokens_path).unwrap();
    let toks: Vec<u32> = raw
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]) as u32)
        .collect();
    let ntrain = (train_m * 1_000_000).min(toks.len() * 9 / 10);
    let (train, val) = (
        &toks[..ntrain],
        &toks[ntrain..(ntrain + 200_000).min(toks.len())],
    );
    println!(
        "climbmix: {} tokens total | train {}M | val {} | order {order}",
        toks.len() / 1_000_000,
        ntrain / 1_000_000,
        val.len()
    );

    // pre-size for the distinct-n-gram count: diverse text at order-k makes ~order×ntrain slots
    // in the worst case (most high-order n-grams unique). Over-provision so the fold never rehashes.
    let t = Instant::now();
    let mut m = TokenLM::with_capacity(order, 50257, ntrain * order);
    m.fold(train);
    let fit = t.elapsed().as_secs_f64();
    let (tot, ne) = m.signature();
    println!(
        "fold {fit:.1}s | {} counts, {} distinct n-grams ({:.0} MB table)",
        tot,
        ne,
        ne as f64 * 18.0 / 1e6
    );
    let t2 = Instant::now();
    let r = m.reader();
    println!("reader {:.1}s", t2.elapsed().as_secs_f64());

    let t3 = Instant::now();
    let scored_val = &val[..val.len().min(20_000)];
    let bits = r.bits_per_token(scored_val);
    println!("bits eval {:.1}s", t3.elapsed().as_secs_f64());
    println!("val: {bits:.4} bits/token  (GPT-2 tokens; lower = better; ~4-5 = decent small LM)");

    // Token perplexity and the byte-normalized figure. Targets are scored_val[1..] (token 0 has no context).
    let scored = scored_val.len().saturating_sub(1);
    let ppl = bits.exp2();
    println!(
        "val: perplexity {ppl:.2} over {scored} scored tokens. Token perplexity is tokenizer dependent: it is not comparable across tokenizers or with a byte model."
    );
    let decoded_bytes: Option<usize> = tokenizer.as_ref().map(|p| {
        let tk = Tokenizer::from_file(p);
        let ids: Vec<usize> = scored_val[1..].iter().map(|&x| x as usize).collect();
        tk.decode(&ids).len()
    });
    let bpb = decoded_bytes.map(|b| bits * scored as f64 / b as f64);
    match (decoded_bytes, bpb) {
        (Some(b), Some(x)) => println!(
            "val: {x:.4} bits per raw source byte ({scored} target tokens decode to {b} bytes with --tokenizer; decode of the span as a whole)"
        ),
        _ => println!(
            "val: bits per raw source byte unavailable: this example has no per-token byte counts (give --tokenizer FILE); not estimated"
        ),
    }

    if let Some(d) = &dump {
        // P(true token) of every scored target, through the same read bits_per_token makes
        let p: Vec<f64> = (1..scored_val.len())
            .map(|i| {
                let dist = r.dist(&scored_val[i.saturating_sub(order)..i]);
                TokenReader::prob_norm(&dist, scored_val[i])
            })
            .collect();
        let again = -p.iter().map(|x| x.log2()).sum::<f64>() / scored.max(1) as f64;
        assert!(
            (again - bits).abs() < 1e-9,
            "dump {again} vs bits_per_token {bits}"
        );
        let p32: Vec<f32> = p.iter().map(|&x| x as f32).collect();
        // positions are token indices into the token file (two bytes per token on disk)
        let dg = eval_common::file_digests(
            &tokens_path,
            (0, 2 * ntrain as u64),
            (2 * ntrain as u64, 2 * (ntrain + scored_val.len()) as u64),
        )
        .unwrap();
        let side = eval_common::Sidecar {
            unit: "token",
            model: format!("TokenLM order {order} (token context)"),
            flags: std::env::args().skip(1).collect::<Vec<_>>().join(" "),
            data_path: tokens_path.clone(),
            data_sha256: dg.file,
            data_len: dg.file_len,
            train_start: 0,
            train_end: ntrain as u64,
            eval_start: ntrain as u64,
            eval_len: scored_val.len() as u64,
            first_scored: ntrain as u64 + 1,
            last_scored: (ntrain + scored_val.len() - 1) as u64,
            count: scored as u64,
            eval_mode: "full-context".to_string(),
            block: 0,
            stride: 0,
            context_bytes: order,
            seed: 0,
            dump_sha256: String::new(),
            extra: format!(
                "\"positions_are\":\"token indices\",\"tokenizer_dependent\":true,\"tokenizer\":{},\"decoded_bytes\":{},\
                 \"bits_per_token\":{bits},\"perplexity\":{ppl},\"bits_per_raw_byte\":{}",
                tokenizer.as_deref().map_or("null".to_string(), eval_common::json_str),
                decoded_bytes.map_or("null".to_string(), |b| b.to_string()),
                bpb.map_or("null".to_string(), |x| x.to_string())
            ),
        };
        eval_common::write_dump(d, &p32, side).unwrap();
        println!("val: wrote {scored} p_true entries to {d} (+ {d}.json)");
    }
    println!(
        "PTYK_METRICS {{\"model\":\"token_lm\",\"bits_per_token\":{bits},\"perplexity\":{ppl},\"scored_tokens\":{scored},\"order\":{order},\
         \"train_tokens\":{ntrain},\"tokenizer_dependent\":true,\"decoded_bytes\":{},\"bits_per_raw_byte\":{}}}",
        decoded_bytes.map_or("null".to_string(), |b| b.to_string()),
        bpb.map_or("null".to_string(), |x| x.to_string())
    );

    // generate token ids from a seed (decode printed by the python companion; ids here).
    let seed = &train[10_000..10_006];
    let gen = r.generate(seed, 40);
    println!("\nseed ids: {:?}", &gen[..6]);
    println!("gen  ids: {:?}", &gen[6..]);
}
