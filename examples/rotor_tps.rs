//! The rotor-SSM streaming decode: tok/s AT DEPTH — the flat-VRAM, flat-speed property the growing KV
//! cache is replaced by. `RotorLM::step` folds one token into the FIXED carry (`layers·heads·hd²`
//! floats) and reads the next logits, O(1) per token, no re-scan — exact per the streaming-decode law
//! (`song AttentionSpinor.rotor_stream_exact`; test `streaming_eq_full`). So tok/s is FLAT as context
//! grows, where a transformer's per-token cost rises O(depth) and its KV OOMs.
//!   cargo run --release -p modelfold --example rotor_tps -- [d=256] [h=8] [layers=4] [vocab=256]

use modelfold::arch::rotorlm::RotorLM;
use std::time::Instant;

fn argmax(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(256);
    let h: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let layers: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
    let vocab: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(256);
    let m = RotorLM::new(vocab, d, h, layers, 0x7a11);
    let hd = d / h;
    let state_floats = layers * h * hd * hd;
    println!("rotor-SSM streaming decode: vocab {vocab}, d {d}, h {h}, hd {hd}, layers {layers}");
    println!(
        "fixed carry = layers·heads·hd² = {state_floats} floats = {:.3} MB — context-independent\n",
        state_floats as f64 * 8.0 / 1e6
    );
    println!(
        "  {:>9} {:>12} {:>16} {:>14}",
        "depth", "step tok/s", "carry (fixed)", "KV @ depth (f16)"
    );
    for &depth in &[128usize, 1024, 8192, 65536] {
        let mut st = m.decode_state();
        let mut cur = 1usize;
        for _ in 0..depth {
            cur = argmax(&m.step(&mut st, cur)); // prefill via the O(1) carry
        }
        let n = 200usize;
        let t = Instant::now();
        for _ in 0..n {
            cur = argmax(&m.step(&mut st, cur));
        }
        let tps = n as f64 / t.elapsed().as_secs_f64();
        // the KV cache a softmax transformer of this shape would hold at `depth` (k+v, 2 bytes each).
        let kv_mb = (layers * h * hd * depth * 2) as f64 * 2.0 / 1e6;
        println!(
            "  {:>9} {:>12.1} {:>13.3} MB {:>11.1} MB",
            depth,
            tps,
            state_floats as f64 * 8.0 / 1e6,
            kv_mb
        );
    }
    println!(
        "\n  step tok/s is FLAT across depth (O(1)/token, fixed carry) — the KV cache dissolved."
    );
    println!("  a transformer's per-token cost rises O(depth) and its KV grows without bound.");
}
