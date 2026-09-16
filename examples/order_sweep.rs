//! Does the C4 order-8 KNx optimum reproduce on ClimbMix, or does it want larger/variable order?
//! Byte KNx, SEPARATE held-out region (different docs), 500k held-out positions for stability.
//!   cargo run --release -p modelfold --example order_sweep -- [train_MB]
use modelfold::CountLM;
use std::time::Instant;

fn main() {
    let train_mb: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let train = std::fs::read("/home/socol/models/data/climbmix/train.bytes").unwrap();
    let ho = std::fs::read("/home/socol/models/data/climbmix/heldout.bytes").unwrap();
    let train = &train[..(train_mb * 1_000_000).min(train.len())];
    let val = &ho[..500_000.min(ho.len())];
    println!(
        "ClimbMix byte KNx: train {} MB, held-out {} KB (SEPARATE region)\n",
        train.len() / 1_000_000,
        val.len() / 1000
    );
    println!(
        "  {:>5} | {:>10} | {:>7} | {:>12}",
        "order", "bits/byte", "fit s", "distinct"
    );
    let mut best = (0usize, f64::INFINITY);
    for &order in &[4usize, 6, 8, 10, 12, 16, 20, 24] {
        let t = Instant::now();
        let mut m = CountLM::with_capacity(order, train.len());
        m.fold(train);
        let fit = t.elapsed().as_secs_f64();
        let bits = m.reader().bits_per_byte(val);
        let (_, ne) = m.signature();
        if bits < best.1 {
            best = (order, bits);
        }
        let tag = if order == 8 { " <-C4-best" } else { "" };
        println!("  {order:>5} | {bits:>10.4} | {fit:>7.1} | {ne:>12}{tag}");
    }
    println!(
        "\n  BEST on ClimbMix: order {} @ {:.4} bits/byte",
        best.0, best.1
    );
    println!("  NOTE: orders >8 are KNx-8 + hashed exact long-lanes (a VARIABLE-order model), not pure order-N KNx.");
}
