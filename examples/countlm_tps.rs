//! countlm CPU generation throughput — the spinor loop (argmax Table lookup, O(order)/byte, no matmul).
use modelfold::CountLM;
use std::time::Instant;
fn main() {
    let train = std::fs::read("hashtrinity/prose8.txt").expect("train");
    let mut lm = CountLM::with_capacity(8, train.len());
    lm.fold(&train);
    let seed = b"The ";
    let r = lm.reader();
    r.generate(seed, 64); // warm
    let n = 100_000;
    let t = Instant::now();
    let out = r.generate(seed, n);
    let dt = t.elapsed().as_secs_f64();
    println!(
        "countlm generate: {} bytes in {:.3}s = {:.0} tok/s (bytes), CPU, no matmul",
        out.len(),
        dt,
        n as f64 / dt
    );
}
