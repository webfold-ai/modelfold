//! A standalone quantized GEMM on the sovereign GPU runtime — the primitive proving itself
//! outside the decode harness. `y = W·x` with W in the q4 chart (8 nibble codes per u32 + a
//! per-32-block `(d, lo)` scale), one `gpu.run`, verified against [`gemv_ref`] on the dequantized
//! weights (the deviation is the carrier's rounding, not the kernel's — the chart fold is exact).
//!
//! This is the `Gpu` runtime end to end: `upload → pipeline → bind → run/time`, the device-side
//! parallel of a CPU `Table` insert/get. The kernel is `simt::gemv_bytes` (the GEMM family, the
//! carrier the dial); the runtime never sees the model.
//!
//!   cargo run --release --features gpu --example gemm           # 1024×2048
//!   cargo run --release --features gpu --example gemm -- 9728 896   # any (m % 8, k % 32) shape
//!
//! (Throughput benchmarking lives in `examples/simt_gemv.rs` / `scripts/bench_gemm.sh` — the
//! protocol-clean gemv duel vs cuBLAS. This example is the legible correctness proof.)

use modelfold::gpu::*;
use modelfold::simt::{gemv_bytes, gemv_ref, Carrier};

/// Pack column-major `wv` (m×k) into the q4 chart: u32 code words (8 nibbles each), interleaved
/// `(d, lo)` per (block, row), and the dequantized `w' = d·q + lo` the reference runs on. Blocks
/// of 32 along k. (Packing is host model prep, not a runtime primitive — inlined for the demo,
/// mirrors `examples/simt_gemv.rs::prepare`.)
fn pack_q4(wv: &[f32], m: usize, k: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    const PACK: usize = 8; // nibbles per u32 word
    const LEVELS: f32 = 15.0; // Q4 code max
    let blocks = k / 32;
    let mut codes = vec![0u32; m * k / PACK];
    let mut dm = vec![0f32; 2 * m * blocks];
    let mut wprime = vec![0f32; m * k];
    for r in 0..m {
        for b in 0..blocks {
            let vals: Vec<f32> = (0..32).map(|j| wv[(b * 32 + j) * m + r]).collect();
            let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let d = if hi > lo { (hi - lo) / LEVELS } else { 1.0 };
            dm[2 * (b * m + r)] = d;
            dm[2 * (b * m + r) + 1] = lo;
            for (j, &v) in vals.iter().enumerate() {
                let q = (((v - lo) / d).round() as i64).clamp(0, LEVELS as i64) as u32;
                let kk = b * 32 + j;
                codes[kk * (m / PACK) + r / PACK] |= q << ((r % PACK) as u32 * 4);
                wprime[kk * m + r] = d * q as f32 + lo;
            }
        }
    }
    (codes, dm, wprime)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // default = the correctness demo shape; `gemm -- M K` benches one shape.
    let m: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let k: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    assert!(
        m % 8 == 0 && k % 32 == 0,
        "q4 needs m % 8 == 0 and k % 32 == 0"
    );
    let local = 256u32;

    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(msg) => {
            println!("SKIP: {msg}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());

    // deterministic pseudo-random inputs (xorshift — a demo, no rand dep)
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut rng = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / 16_777_216.0 - 0.5 // ~U(-0.5, 0.5)
    };
    let wv: Vec<f32> = (0..m * k).map(|_| rng()).collect();
    let xv: Vec<f32> = (0..k).map(|_| rng()).collect();

    let (codes, dm, wprime) = pack_q4(&wv, m, k);
    let blocks = k / 32;
    let xs: Vec<f32> = (0..blocks)
        .map(|b| (0..32).map(|j| xv[b * 32 + j]).sum())
        .collect();

    // the primitive: upload → pipeline → bind → run. y = W·x in the q4 chart, one dispatch.
    let w = gpu.upload(&codes);
    let x = gpu.upload(&xv);
    let d = gpu.upload(&dm);
    let sx = gpu.upload(&xs);
    let (y, y_ptr) = gpu.host_buffer(m * 4);
    let pipe = gpu.pipeline(&gemv_bytes(m as u32, k as u32, local, 1, Carrier::Q4), 5);
    let ds = gpu.bind(&pipe, &[&w, &x, &y, &d, &sx]);
    let us = gpu.time(&[Dispatch {
        pipe,
        dset: ds,
        groups: ((m as u32).div_ceil(local), 1),
    }]);

    // truth: the same fold on the dequantized weights (the rounding the GPU folded), simt.rs:1374
    let truth = gemv_ref(&wprime, &xv, m, k);
    let got: &[f32] = unsafe { std::slice::from_raw_parts(y_ptr.cast::<f32>(), m) };
    let (mut max_abs, mut max_rel) = (0f64, 0f64);
    for r in 0..m {
        let (t, g) = (truth[r] as f64, got[r] as f64);
        max_abs = max_abs.max((g - t).abs());
        max_rel = max_rel.max((g - t).abs() / t.abs().max(1.0));
    }
    println!("q4 gemv {m}x{k}: {us:.1} µs gpu-active  max_abs={max_abs:.2e}  max_rel={max_rel:.2e} vs gemv_ref");
    assert!(
        max_abs < 5e-3,
        "q4 gemv deviates from the dequantized reference (max_abs={max_abs:.2e})"
    );
    println!("OK — the quantized GEMM primitive matches simt::gemv_ref");
}
