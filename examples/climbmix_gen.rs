//! What does ~1.96 bits/byte LOOK like? Train byte KNx on ClimbMix, SAMPLE generation (greedy
//! sputters — SpinorRecall's settled fixed point), show it. The qualitative test of "smart".
use modelfold::CountLM;
fn main() {
    let order: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let train = std::fs::read("/home/socol/models/data/climbmix/train.bytes").unwrap();
    let train = &train[..24_000_000.min(train.len())];
    let mut m = CountLM::with_capacity(order, train.len());
    m.fold(train);
    let r = m.reader();
    // simple xorshift categorical sampler over the KNx dist (temperature 0.7).
    let mut st = 0x1234_5678_9abc_def0u64;
    let mut rng = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 11) as f64 / (1u64 << 53) as f64
    };
    for prompt in [
        "The main character",
        "In this study we",
        "Question: what is",
        "The economy of",
    ] {
        let mut out = prompt.as_bytes().to_vec();
        for _ in 0..280 {
            let ctx = &out[out.len().saturating_sub(order)..];
            let p = r.dist(ctx);
            let s: f64 = p.iter().sum();
            // temperature 0.75 categorical
            let mut cum = 0.0;
            let target = rng() * s;
            let mut nb = 32u8;
            for (b, &pv) in p.iter().enumerate() {
                cum += pv;
                if cum >= target {
                    nb = b as u8;
                    break;
                }
            }
            out.push(nb);
        }
        println!("[order {order}] {:?}\n", String::from_utf8_lossy(&out));
    }
}
