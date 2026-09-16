//! Token-level countlm on REAL data (climbmix, GPT-2 tokens): bits/token + generation.
//! Proves the token face is coherent at scale where the 40-pair byte toy was derp.
//!   cargo run --release -p modelfold --example climbmix_train -- [order] [train_M] [ids...]
use modelfold::TokenLM;
use std::time::Instant;

fn main() {
    let order: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let train_m: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(40);
    let raw = std::fs::read("/home/socol/models/data/climbmix/tokens_u16.bin").unwrap();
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
    let bits = r.bits_per_token(&val[..val.len().min(20_000)]);
    println!("bits eval {:.1}s", t3.elapsed().as_secs_f64());
    println!("val: {bits:.4} bits/token  (GPT-2 tokens; lower = better; ~4-5 = decent small LM)");

    // generate token ids from a seed (decode printed by the python companion; ids here).
    let seed = &train[10_000..10_006];
    let gen = r.generate(seed, 40);
    println!("\nseed ids: {:?}", &gen[..6]);
    println!("gen  ids: {:?}", &gen[6..]);
}
