//! Practical test #1 — the transformer eval, applied to countlm. HellaSwag (4-way common-sense
//! continuation) scored EXACTLY as lm-eval scores a transformer: for each ending, the model's
//! log-likelihood of the continuation; pick the most likely. Byte KNx trained on ClimbMix.
//!   cargo run --release -p modelfold --example hellaswag -- [order] [train_MB]
use modelfold::CountLM;
use std::time::Instant;

fn main() {
    let order: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let train_mb: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let train = std::fs::read("/home/socol/models/data/climbmix/train.bytes").unwrap();
    let train = &train[..(train_mb * 1_000_000).min(train.len())];
    let t = Instant::now();
    let mut m = CountLM::with_capacity(order, train.len());
    m.fold(train);
    let r = m.reader();
    println!(
        "countlm order-{order}, {train_mb}MB ClimbMix, fit {:.1}s",
        t.elapsed().as_secs_f64()
    );

    // sum bits of the continuation (" " + ending) given the ctx — the lm-eval log-likelihood.
    let cont_bits = |ctx: &str, ending: &str| -> (f64, usize) {
        let full = format!("{ctx} {ending}");
        let b = full.as_bytes();
        let start = ctx.len() + 1; // score from the ending's first byte
        let (mut bits, mut n) = (0.0, 0usize);
        for i in start.max(1)..b.len() {
            let p = r.dist(&b[i.saturating_sub(order)..i]);
            let s: f64 = p.iter().sum::<f64>().max(1e-30);
            bits += -(p[b[i] as usize] as f64 / s).max(1e-12).log2();
            n += 1;
        }
        (bits, n)
    };

    let data = std::fs::read_to_string("/home/socol/models/data/hellaswag_val.tsv").unwrap();
    let (mut acc, mut acc_norm, mut total) = (0usize, 0usize, 0usize);
    for line in data.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() != 6 {
            continue;
        }
        let (ctx, label) = (f[0], f[5].parse::<usize>().unwrap_or(0));
        let scored: Vec<(f64, f64)> = (1..5)
            .map(|i| {
                let (bits, n) = cont_bits(ctx, f[i]);
                (bits, bits / n.max(1) as f64) // (raw, length-normalized)
            })
            .collect();
        let pick = |key: fn(&(f64, f64)) -> f64| {
            (0..4)
                .min_by(|&a, &b| key(&scored[a]).total_cmp(&key(&scored[b])))
                .unwrap()
        };
        if pick(|s| s.0) == label {
            acc += 1;
        }
        if pick(|s| s.1) == label {
            acc_norm += 1;
        }
        total += 1;
    }
    let pct = |x: usize| 100.0 * x as f64 / total as f64;
    println!("\nHellaSwag ({total} items):");
    println!("  acc      {:.1}%   (raw log-likelihood)", pct(acc));
    println!(
        "  acc_norm {:.1}%   (length-normalized — the reported metric)",
        pct(acc_norm)
    );
    println!("\n  reference: random 25.0% · GPT-2-small ~31% · pythia-70m ~27% · pythia-160m ~30%");
}
