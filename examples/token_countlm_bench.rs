//! Benchmark harness for [`modelfold::TokenCountLM`].
//!
//! Inputs are `u32` token-id files (`.ids`, little-endian) so this can be pointed at patch-token
//! streams, image-code streams, or any other multimodal tokenizer output.

use modelfold::TokenCountLM;

fn read_ids(path: &str) -> Vec<u32> {
    std::fs::read(path)
        .expect("ids file")
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (train_p, held_p) = match (args.get(1), args.get(2)) {
        (Some(a), Some(b)) => (a.clone(), b.clone()),
        _ => {
            eprintln!("usage: token_countlm_bench <train.ids> <heldout.ids> [--order K]");
            std::process::exit(2)
        }
    };
    let order = args
        .iter()
        .position(|a| a == "--order")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(4usize);

    let train = read_ids(&train_p);
    let held = read_ids(&held_p);
    let vocab = train.iter().chain(&held).copied().max().unwrap_or(0) as usize + 1;
    println!(
        "train {} tokens, heldout {} tokens, order {order}, vocab {vocab}",
        train.len(),
        held.len()
    );

    let t0 = std::time::Instant::now();
    let mut lm = TokenCountLM::with_capacity(order, vocab, train.len());
    lm.fold(&train);
    let fold_ms = t0.elapsed().as_millis();

    let t1 = std::time::Instant::now();
    let r = lm.reader();
    let freeze_ms = t1.elapsed().as_millis();

    let tokens_per_sec = train.len() as f64 / (fold_ms.max(1) as f64 / 1e3);
    println!("fold {fold_ms} ms ({tokens_per_sec:.1} tok/s) + freeze {freeze_ms} ms");
    println!("held-out bits/token = {:.3}", r.bits_per_token(&held));

    let half = train.len() / 2;
    let (mut a, mut b) = (
        TokenCountLM::with_capacity(order, vocab, half),
        TokenCountLM::with_capacity(order, vocab, train.len() - half),
    );
    a.fold_range(&train, 0, half);
    b.fold_range(&train, half, train.len());
    let mut merged = TokenCountLM::with_capacity(order, vocab, train.len());
    merged.merge(&a);
    merged.merge(&b);
    println!("exact merge: {}", merged.signature() == lm.signature());
    merged.unfold(&b);
    println!("exact unfold: {}", merged.signature() == a.signature());

    let ctx_len = order.min(held.len().saturating_sub(1)).max(1);
    let ctx = &held[..ctx_len];
    println!("ctx {:?} -> argmax {}", ctx, r.argmax(ctx));
    println!("generate {:?}", r.generate(ctx, 8));
}
