//! The honest comparison this session owed: CountLM (HashTrinity-backed suffix counting — genuine
//! O(1) amortized hash GET per lookup, no dense matrix, no Wq/Wk/Wv, no gradient of any kind) on the
//! EXACT SAME real tinyshakespeare 90/10 split the RotorLM experiments used. RotorLM's carry does an
//! O(hd²) dense matvec every step; this is the framework's actual already-measured O(1) mechanism for
//! this job (`sang model tabulate`'s C4 result: counting beats a 1.71M-param torch GPT).
//!
//!   cargo run --release -p modelfold --example countlm_shakespeare_check
//!   env: NS_DATA (default tinyshakespeare)

use modelfold::CountLM;
use std::time::Instant;

fn main() {
    let path = std::env::var("NS_DATA")
        .unwrap_or_else(|_| "/home/socol/models/data/tinyshakespeare.txt".into());
    let text = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    // SAME split convention as rotor_charlm.rs / rotor_capacity_sweep.rs: 90/10 by position.
    let split = text.len() * 9 / 10;
    let (train, held) = (&text[..split], &text[split..]);
    println!(
        "CountLM (HashTrinity suffix counting) on {path}: {} train / {} held bytes\n",
        train.len(),
        held.len()
    );
    println!(
        "  {:>6} | {:>10} | {:>8} | {:>10}",
        "order", "bits/byte", "fold s", "distinct"
    );

    let mut best = (0usize, f64::INFINITY);
    for &order in &[2usize, 4, 6, 8, 12, 16] {
        let t0 = Instant::now();
        let mut m = CountLM::with_capacity(order, train.len());
        m.fold(train);
        let fold_s = t0.elapsed().as_secs_f64();
        let bits = m.reader().bits_per_byte(held);
        let (_, ne) = m.signature();
        if bits < best.1 {
            best = (order, bits);
        }
        println!("  {order:>6} | {bits:>10.4} | {fold_s:>8.2} | {ne:>10}");
    }
    println!("\n  BEST: order {} @ {:.4} bits/byte -- one fold (O(order) per byte), one hash table, no matrix.", best.0, best.1);
    println!("  Compare: RotorLM's best FOLD (random coupling + ridge readout, d=512) measured 5.8060 bits/char");
    println!("  on this same split. RotorLM's BPTT (gradient-trained coupling+readout, d=32) measured 3.3965.");
}
