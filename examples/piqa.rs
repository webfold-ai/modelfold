//! Practical test #2 — PIQA (2-way physical common sense), discriminative at small scale (random
//! 50%, small transformers 55-62%). countlm scores each solution's likelihood given the goal, picks
//! the more likely — the lm-eval methodology. If countlm ≈ a small transformer here, that's a real
//! replacement data point.
//!   cargo run --release -p modelfold --example piqa -- [order] [train_MB]
use modelfold::CountLM;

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
    let mut m = CountLM::with_capacity(order, train.len());
    m.fold(train);
    let r = m.reader();

    let cont_bits = |ctx: &str, sol: &str| -> f64 {
        let full = format!("{ctx} {sol}");
        let b = full.as_bytes();
        let start = ctx.len() + 1;
        let (mut bits, mut n) = (0.0, 0usize);
        for i in start.max(1)..b.len() {
            let p = r.dist(&b[i.saturating_sub(order)..i]);
            let s: f64 = p.iter().sum::<f64>().max(1e-30);
            bits += -(p[b[i] as usize] as f64 / s).max(1e-12).log2();
            n += 1;
        }
        bits / n.max(1) as f64 // length-normalized
    };

    let data = std::fs::read_to_string("/home/socol/models/data/piqa_val.tsv").unwrap();
    let (mut acc, mut total) = (0usize, 0usize);
    for line in data.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() != 4 {
            continue;
        }
        let label: usize = f[3].parse().unwrap_or(0);
        let (b1, b2) = (cont_bits(f[0], f[1]), cont_bits(f[0], f[2]));
        let pick = if b1 <= b2 { 0 } else { 1 };
        if pick == label {
            acc += 1;
        }
        total += 1;
    }
    println!(
        "PIQA countlm order-{order} ({train_mb}MB): acc_norm {:.1}%  ({total} items)",
        100.0 * acc as f64 / total as f64
    );
    println!("  reference: random 50.0% · GPT-2-small ~62% · pythia-160m ~59% · pythia-70m ~57%");
}
