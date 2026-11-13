//! Driver for [`modelfold::CountLM`] — the fold-model (a byte-LM whose state is a `Table`).
//! Trains by the count/accumulate merge, reads by Kneser–Ney, demonstrates the exact merge/unfold
//! (the group over ℤ). See `src/countlm.rs` for the API.
//!
//!   cargo run --release --example countlm -- <train.txt> <heldout.txt> [--order 8]

use modelfold::CountLM;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (train_p, held_p) = match (args.get(1), args.get(2)) {
        (Some(a), Some(b)) => (a.clone(), b.clone()),
        _ => {
            eprintln!("usage: countlm <train.txt> <heldout.txt> [--order K]");
            std::process::exit(2)
        }
    };
    let k = args
        .iter()
        .position(|a| a == "--order")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(8usize);

    let train = std::fs::read(&train_p).expect("train");
    let held = std::fs::read(&held_p).expect("heldout");
    println!(
        "train {} B, heldout {} B, order {k} — state = apeiron::map::hashtrinity::Table",
        train.len(),
        held.len()
    );

    let t0 = std::time::Instant::now();
    let mut lm = CountLM::with_capacity(k, train.len());
    lm.fold(&train);
    let fold_ms = t0.elapsed().as_millis();
    let t1 = std::time::Instant::now();
    let r = lm.reader();
    let prep_ms = t1.elapsed().as_millis();
    let mbps = train.len() as f64 / 1e6 / (fold_ms as f64 / 1e3);
    println!("fold {fold_ms} ms ({mbps:.1} MB/s) + freeze {prep_ms} ms");

    println!(
        "KNx held-out bits/byte = {:.3}  (uniform 8.0; zero-free-parameter modified Kneser–Ney)",
        r.bits_per_byte(&held)
    );

    // the group over ℤ: exact order-free merge + exact unfold (unlearning) on the live model
    let half = train.len() / 2;
    let (mut a, mut b) = (
        CountLM::with_capacity(k, half),
        CountLM::with_capacity(k, half),
    );
    a.fold_range(&train, 0, half);
    b.fold_range(&train, half, train.len());
    let mut merged = CountLM::with_capacity(k, train.len());
    merged.merge(&a);
    merged.merge(&b); // A ⊕ B, in either order
    let exact_merge = merged.signature() == lm.signature();
    merged.unfold(&b); // ⊖ B
    let exact_unfold = merged.signature() == a.signature();
    println!(
        "exact merge (A⊕B == union): {}; exact unfold (⊖B == A): {}  [group over ℤ, order-free, unlearning]",
        if exact_merge { "YES" } else { "NO" },
        if exact_unfold { "YES" } else { "NO" }
    );
}
