//! Quickstart: the training fold in one screen.
//!
//! Fit a ridge head in closed form, then show the two exactness properties the crate is built on:
//! shards fold to the same head as the whole (order-free merge), and `unfold` removes a batch
//! exactly.
//!
//! `cargo run --release --example quickstart`

use modelfold::FoldTrainer;

/// Deterministic xorshift64 so the example needs no dependency and prints the same numbers every run.
struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

/// `n` rows of `di` features and a target that is a planted linear map of them.
fn planted(rng: &mut Rng, n: usize, di: usize, out: usize, w: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let x: Vec<f32> = (0..n * di).map(|_| rng.unit()).collect();
    let mut y = vec![0.0f32; n * out];
    for r in 0..n {
        for o in 0..out {
            y[r * out + o] = (0..di).map(|i| x[r * di + i] * w[i * out + o]).sum();
        }
    }
    (x, y)
}

fn max_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max)
}

fn main() {
    let (di, out) = (8, 2);
    let mut rng = Rng(7);
    let w: Vec<f32> = (0..di * out).map(|_| rng.unit()).collect();
    let (xa, ya) = planted(&mut rng, 500, di, out, &w);
    let (xb, yb) = planted(&mut rng, 300, di, out, &w);

    // One fold over everything.
    let mut whole = FoldTrainer::new(di, out, 1e-6, false);
    whole.fold(&xa, &ya, 500);
    whole.fold(&xb, &yb, 300);
    let head = whole.solve(None);
    // `LinearHead::weight` is row-major `[out, in]`; the planted map `w` is `[in, out]`.
    let planted_f64: Vec<f64> = (0..out * di)
        .map(|k| f64::from(w[(k % di) * out + k / di]))
        .collect();
    println!("recovers the planted map: max gap {:.2e}", max_gap(&head.weight, &planted_f64));

    // Two shards folded separately, then merged: the same head.
    let mut a = FoldTrainer::new(di, out, 1e-6, false);
    a.fold(&xa, &ya, 500);
    let mut b = FoldTrainer::new(di, out, 1e-6, false);
    b.fold(&xb, &yb, 300);
    let mut merged = FoldTrainer::new(di, out, 1e-6, false);
    merged.merge(&a);
    merged.merge(&b);
    println!("merge == whole: max gap {:.2e}", max_gap(&merged.solve(None).weight, &head.weight));

    // Unfold shard b: back to the head of shard a alone.
    whole.unfold(&xb, &yb, 300);
    println!("unfold(b) == a alone: max gap {:.2e}", max_gap(&whole.solve(None).weight, &a.solve(None).weight));
}
