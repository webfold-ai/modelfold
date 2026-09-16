//! THE decisive experiment: does coherence emerge as countlm scales, or does bits/byte drop while
//! generation stays incoherent (the context-integration wall)? Byte KNx order-8, ClimbMix, at
//! increasing data — bits/byte on a FIXED held-out + a generation sample at each scale.
//!   cargo run --release -p modelfold --example scaling
use modelfold::CountLM;
use std::time::Instant;

fn main() {
    let order = 8usize;
    let train = std::fs::read("/home/socol/models/data/climbmix/train_big.bytes").unwrap();
    let val = std::fs::read("/home/socol/models/data/climbmix/heldout.bytes").unwrap();
    let val = &val[..500_000.min(val.len())];
    println!("countlm order-{order} scaling on ClimbMix (fixed 500KB held-out):\n");
    let mut st = 0xDEADBEEFu64;
    let mut rng = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 11) as f64 / (1u64 << 53) as f64
    };
    for &mb in &[10usize, 30, 90, 180] {
        let n = (mb * 1_000_000).min(train.len());
        if n < 1_000_000 {
            break;
        }
        let t = Instant::now();
        let mut m = CountLM::with_capacity(order, n);
        m.fold(&train[..n]);
        let r = m.reader();
        let bits = r.bits_per_byte(val);
        // one sampled generation (temp ~0.8) from a fixed prompt.
        let mut out = b"The main reason".to_vec();
        for _ in 0..200 {
            let p = r.dist(&out[out.len().saturating_sub(order)..]);
            let s: f64 = p.iter().sum();
            let target = rng() * s;
            let (mut c, mut nb) = (0.0, 32u8);
            for (b, &pv) in p.iter().enumerate() {
                c += pv;
                if c >= target {
                    nb = b as u8;
                    break;
                }
            }
            out.push(nb);
        }
        println!(
            "── {mb} MB │ {bits:.4} bits/byte │ fit {:.0}s",
            t.elapsed().as_secs_f64()
        );
        println!("   gen: {:?}\n", String::from_utf8_lossy(&out));
    }
    println!("(coherence regime ~1.2-1.5 bits/byte; watch whether the GEN text stays on-language/topic as bits drop.)");
}
