//! DNA fold bench — `DnaFold` (fixed-order 2-bit rolling register) on a genome.
//!
//! Folds a FASTA/raw-nucleotide file through `modelfold::DnaFold` at a fixed order, reports
//! throughput and bits/base on a held-out split, and verifies exact merge/unfold.
//!
//!   cargo run --release --example dna_fold -- <train> <held> [--order 12]
use modelfold::DnaFold;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (train_p, held_p) = match (args.get(1), args.get(2)) {
        (Some(a), Some(b)) => (a.clone(), b.clone()),
        _ => {
            eprintln!("usage: dna_fold <train.bin> <held.bin> [--order 12]");
            std::process::exit(2);
        }
    };
    let order = args
        .iter()
        .position(|a| a == "--order")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(12usize);

    let train = std::fs::read(&train_p).expect("train");
    let held = std::fs::read(&held_p).expect("heldout");
    println!(
        "train {} B, heldout {} B, order {}",
        train.len(),
        held.len(),
        order
    );

    let t0 = Instant::now();
    let mut lm = DnaFold::new(order);
    lm.fold(&train);
    let fold_ms = t0.elapsed().as_millis();
    let mbps = train.len() as f64 / 1e6 / (fold_ms as f64 / 1e3);
    println!(
        "fold {fold_ms} ms ({mbps:.1} MB/s, {} entries)",
        lm.entries()
    );

    let r = lm.reader();
    let t1 = Instant::now();
    let bpb = r.log2_prob(&held);
    let read_ms = t1.elapsed().as_millis();
    println!("KN read {read_ms} ms — bits/base = {bpb:.3} (uniform 4-letter = 2.0)");

    // exact merge/unfold over sharded folds (context reaches across the boundary via fold_range)
    let half = train.len() / 2;
    let (mut a, mut b) = (DnaFold::new(order), DnaFold::new(order));
    a.fold_range(&train, 0, half);
    b.fold_range(&train, half, train.len());
    let mut merged = DnaFold::new(order);
    merged.merge(&a);
    merged.merge(&b);
    let exact_merge = merged.entries() == lm.entries();
    merged.unfold(&b);
    let exact_unfold = merged.entries() == a.entries();
    println!("exact merge: {exact_merge}; exact unfold: {exact_unfold} [group over ℤ]");
}
