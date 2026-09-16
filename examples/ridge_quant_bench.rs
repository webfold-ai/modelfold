//! `ridge_quant_bench` — does a genuinely FOLD-native model (closed-form ridge, `FoldTrainer`,
//! zero backprop/SGD anywhere) tolerate the SAME `lqquant` floor better than an externally
//! SGD-trained checkpoint (`needle_bench quantize-awq`'s Needle result)?
//!
//! Real text in, real text held out (`AGENTS.md`, an 80/20 contiguous split — no synthetic
//! patterns). Context = the previous `W` raw bytes (normalized `[0,1]`), target = the next byte
//! (256-way one-hot). `FoldTrainer::fit` folds every (context, target) pair from the training
//! split in ONE closed-form SPD solve (`W = (XᵀX+λI)⁻¹XᵀY`) — no gradient, no optimizer, matching
//! `foldjepa.rs`'s own "no SGD anywhere" design, just with `FoldTrainer` used directly instead of
//! through `FoldJepa`'s embedding-decode wrapper, so the solved `LinearHead.weight` and the
//! trainer's own `drag()` (the EXACT `XᵀX` Gram matrix over every real training row, not a small
//! noisy sample) are both in hand to quantize.
//!
//! The point of the comparison: `Needle::calibrate` had to run a SEPARATE, small (23-token) real
//! forward pass to estimate per-channel activation magnitude, because Needle's weights carry no
//! such statistic — they were solved by an external SGD process this repo never ran. A
//! `FoldTrainer`-solved head's calibration Gram is EXACT and already computed as a byproduct of
//! the SAME closed-form solve that produced the weights — `drag()`'s diagonal IS `Σx²` over every
//! real row folded in, not an estimate.
//!
//! ```text
//! cargo run -p modelfold --release --example ridge_quant_bench -- <text_file> [window] [k] [iters]
//! ```

use modelfold::{lqquant, CpuBackend, FoldTrainer, GramBackend};
use std::time::Instant;

const OUT: usize = 256; // one byte, one-hot

fn build_pairs(bytes: &[u8], window: usize) -> (Vec<f32>, Vec<f32>, usize) {
    let rows = bytes.len().saturating_sub(window);
    let mut x = vec![0.0f32; rows * window];
    let mut y = vec![0.0f32; rows * OUT];
    for r in 0..rows {
        for w in 0..window {
            x[r * window + w] = f32::from(bytes[r + w]) / 255.0;
        }
        y[r * OUT + bytes[r + window] as usize] = 1.0;
    }
    (x, y, rows)
}

/// Softmax cross-entropy bits/byte from the ridge's raw regression outputs used as logits —
/// the same metric shape as `needle_bench bpb`, for a direct comparison.
fn bpb(
    weight: &[f64],
    bias: &[f64],
    in_dim: usize,
    x: &[f32],
    y_idx: &[usize],
    rows: usize,
) -> f64 {
    let mut nats = 0.0f64;
    for r in 0..rows {
        let xrow = &x[r * in_dim..(r + 1) * in_dim];
        let mut logits = vec![0.0f64; OUT];
        for o in 0..OUT {
            let wrow = &weight[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias[o];
            for i in 0..in_dim {
                acc += wrow[i] * f64::from(xrow[i]);
            }
            logits[o] = acc;
        }
        let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = logits.iter().map(|&v| (v - m).exp()).sum();
        let logp = (logits[y_idx[r]] - m) - z.ln();
        nats += -logp;
    }
    nats / std::f64::consts::LN_2 / rows as f64
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text_path = &args[1];
    let window: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let k: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(16);
    let iters: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(12);

    let raw = std::fs::read(text_path).unwrap_or_else(|e| panic!("read {text_path}: {e}"));
    let split = raw.len() * 8 / 10;
    let (train, eval) = raw.split_at(split);
    println!(
        "real text: {} bytes train, {} bytes held out ({text_path}, contiguous 80/20 split)",
        train.len(),
        eval.len()
    );

    let (xt, yt, rows_t) = build_pairs(train, window);
    let (xe, _ye, rows_e) = build_pairs(eval, window);
    let ye_idx: Vec<usize> = eval[window..].iter().map(|&b| b as usize).collect();

    // ── the fold: one closed-form SPD solve, zero gradient, zero optimizer ──
    let t0 = Instant::now();
    let mut trainer: FoldTrainer<CpuBackend> = FoldTrainer::new(window, OUT, 1.0, true);
    trainer.fold(&xt, &yt, rows_t);
    let head = trainer.solve(None);
    println!(
        "fold: {:.3}s, {} real training rows, one SPD solve (no backprop, no SGD)",
        t0.elapsed().as_secs_f64(),
        rows_t
    );

    let bpb_f64 = bpb(&head.weight, &head.bias, window, &xe, &ye_idx, rows_e);
    println!("baseline (f64 solved weights): bits/byte {bpb_f64:.6}  (on {rows_e} held-out real byte-context predictions)");

    // ── the EXACT calibration signal: drag()'s diagonal IS Σx² over every real training row,
    // a byproduct of the solve itself, not a separate estimate. ──
    let drag = trainer.drag();
    let aug = window + 1; // +1 for the bias column drag() also carries
    let act_mag: Vec<f32> = (0..window)
        .map(|i| ((drag[i * aug + i] / rows_t as f64).sqrt()) as f32)
        .collect();
    println!(
        "calibration: EXACT Gram diagonal over all {rows_t} real training rows (not a sample)"
    );

    let weight_f32: Vec<f32> = head.weight.iter().map(|&v| v as f32).collect();
    let bits_per_weight = (k as f64).log2().ceil().max(1.0) as usize;

    for (label, quantized) in [
        ("plain (no activation awareness)", {
            let mut w = weight_f32.clone();
            let sample = crate::quant::lqquant::normalized_fit_sample(&w, window, w.len());
            let levels = crate::quant::lqquant::lloyd_fit_anchored(&sample, k, iters);
            w = crate::quant::lqquant::cb_floor(&levels, window, &w);
            w
        }),
        ("activation-aware (exact Gram calibration)", {
            let mut w = weight_f32.clone();
            let s = crate::quant::lqquant::awq_scale(1.0, &act_mag);
            let mut scaled = vec![0.0f32; w.len()];
            for o in 0..OUT {
                for i in 0..window {
                    scaled[o * window + i] = w[o * window + i] * s[i];
                }
            }
            let sample =
                crate::quant::lqquant::normalized_fit_sample(&scaled, window, scaled.len());
            let levels = crate::quant::lqquant::lloyd_fit_anchored(&sample, k, iters);
            w = crate::quant::lqquant::awq_floor(&levels, window, OUT, window, &s, &w);
            w
        }),
    ] {
        let weight_q: Vec<f64> = quantized.iter().map(|&v| f64::from(v)).collect();
        let bpb_q = bpb(&weight_q, &head.bias, window, &xe, &ye_idx, rows_e);
        let q_bytes = (weight_q.len() * bits_per_weight).div_ceil(8) + k * 4;
        let f64_bytes = head.weight.len() * 8;
        println!(
            "{label}: k={k} bits/byte {bpb_q:.6}  Δ {:+.6}  size {f64_bytes}B -> {q_bytes}B ({:.2}x smaller)",
            bpb_q - bpb_f64,
            f64_bytes as f64 / q_bytes as f64
        );
    }
}
