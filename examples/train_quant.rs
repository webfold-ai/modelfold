//! Arbitrary-precision training on the fold — the discrete-ML end (Clay's PII-classifier case).
//!
//! Train a classifier head by the closed-form training FOLD (`foldtrain`: accumulate the drag
//! `U = XᵀX` and cross `C = XᵀY`, solve `W = (U+λI)⁻¹C` — order-free, reversible, single-pass, NO
//! SGD/epochs/learning-rate), then quantize the trained weights to ANY precision (fp16 / 4-bit GPTQ /
//! 3-trit ternary) using the trainer's OWN drag as the calibration Gram. The precision is a dial on
//! one trained model; the same machinery that trains it quantizes it.
//!
//! Also demonstrates the two structural properties that make this scale to one node: the fold is
//! ORDER-FREE + shardable (train two shards, merge → identical weights to f64 round-off) and REVERSIBLE
//! (unfold a shard → identical to never having trained on it, to f64 round-off). Fixed-size `U`/`C` state, no
//! optimizer moments, no backward graph — the cost is `O(N·d²)` accumulate + one `O(d³)` solve.
//!
//!   cargo run --release --example train_quant
//!
//! CPU-only; pure `hashtrinity::{foldtrain, gptq}`.

use modelfold::foldtrain::{
    fit_logistic, one_hot, CpuBackend, FoldTrainer, GramBackend, LinearHead,
};
use modelfold::quant::gptq::{gptq_affine, gptq_ternary, output_error};

/// Deterministic xorshift in [−0.5, 0.5).
fn rng(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 40) as f32 / 16_777_216.0 - 0.5
}

/// The `k` class centroids in `d` dims (±1.2 per dim) — FIXED, shared by train and test.
fn centroids(k: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..k * d)
        .map(|_| if rng(&mut s) > 0.0 { 1.2 } else { -1.2 })
        .collect()
}

/// A `k`-class dataset over the given `centroids`: samples are centroid + noise (the classes are the
/// same across splits; only the noise draw differs). Returns `(X [n, d] row-major, labels, n)`.
fn dataset(
    cent: &[f32],
    k: usize,
    d: usize,
    per_class: usize,
    seed: u64,
) -> (Vec<f32>, Vec<usize>, usize) {
    let mut s = seed;
    let n = k * per_class;
    let mut x = vec![0f32; n * d];
    let mut y = vec![0usize; n];
    for r in 0..n {
        let c = r % k;
        y[r] = c;
        for j in 0..d {
            x[r * d + j] = cent[c * d + j] + 7.0 * rng(&mut s);
        }
    }
    (x, y, n)
}

/// Fraction of `x` rows whose argmax class matches `y`.
fn accuracy(head: &LinearHead, x: &[f32], y: &[usize], n: usize) -> f64 {
    let pred = head.argmax(x, n);
    pred.iter().zip(y).filter(|(a, b)| a == b).count() as f64 / n as f64
}

/// f32 → nearest f16 → f32 (the fp16 rung of the dial).
fn f16_round(v: f32) -> f32 {
    let b = v.to_bits();
    let (s, e, m) = ((b >> 16) & 0x8000, ((b >> 23) & 0xff) as i32, b & 0x7f_ffff);
    if e == 0xff {
        return v;
    }
    let e16 = e - 112;
    let h: u16 = if e16 >= 31 {
        (s | 0x7c00) as u16
    } else if e16 <= 0 {
        s as u16
    } else {
        let rem = m & 0x1fff;
        let up = u32::from(rem > 0x1000 || (rem == 0x1000 && (m >> 13) & 1 == 1));
        (s | ((e16 as u32) << 10) | (m >> 13)) as u16 + up as u16
    };
    // back to f32
    let (hs, he, hm) = (
        (u32::from(h) >> 15) & 1,
        (u32::from(h) >> 10) & 0x1f,
        u32::from(h) & 0x3ff,
    );
    if he == 0 {
        let val = hm as f32 * (-24f32).exp2();
        if hs == 1 {
            -val
        } else {
            val
        }
    } else if he == 0x1f {
        v
    } else {
        f32::from_bits((hs << 31) | ((he + 112) << 23) | (hm << 13))
    }
}

/// Requantize a trained head's weights to `variant`, keeping the (tiny) bias in fp. `gram` is the
/// feature drag `XᵀX` — the trainer already accumulated it; here it doubles as the quant Gram.
fn requantize(head: &LinearHead, gram: &[f64], variant: &str) -> LinearHead {
    let (out, d) = (head.out_features, head.in_features);
    let w32: Vec<f32> = head.weight.iter().map(|&v| v as f32).collect();
    let wq: Vec<f32> = match variant {
        "fp16" => w32.iter().map(|&v| f16_round(v)).collect(),
        "q4" => gptq_affine(&w32, out, d, gram, 15, 32).wq,
        "tern3" => gptq_ternary(&w32, out, d, gram, 3, 32).wq,
        _ => unreachable!(),
    };
    LinearHead {
        in_features: d,
        out_features: out,
        weight: wq.iter().map(|&v| f64::from(v)).collect(),
        bias: head.bias.clone(),
    }
}

fn main() {
    let (k, d, ridge) = (4usize, 64usize, 1.0);
    let cent = centroids(k, d, 0x0C0F_FEE0);
    let (xtr, ytr, ntr) = dataset(&cent, k, d, 500, 0x1234_5678);
    let (xte, yte, nte) = dataset(&cent, k, d, 200, 0xBEEF_CAFE);

    // ── train: the closed-form logistic fold (Newton/IRLS over the drag), single pass ──
    let head = fit_logistic(&xtr, &one_hot(&ytr, k), ntr, d, k, 25, 1e-2, true);
    let base = accuracy(&head, &xte, &yte, nte);

    // the trainer's drag IS the quant Gram — recompute the feature XᵀX (bias-free) once.
    let xf: Vec<f64> = xtr.iter().map(|&v| f64::from(v)).collect();
    let mut gram = vec![0f64; d * d];
    CpuBackend.gram(&xf, ntr, d, &mut gram, 1.0);

    println!(
        "trained a {k}-class head on {ntr} rows × {d} feats by the closed-form fold (no SGD)."
    );
    println!(
        "\nprecision as a dial on the ONE trained model (accuracy holds; the weight distortion"
    );
    println!(
        "the classifier feels grows — fp16 ≪ q4 < tern3 — yet the aggregate decision is robust):"
    );
    let w32: Vec<f32> = head.weight.iter().map(|&v| v as f32).collect();
    println!(
        "  fp32 (trained)   acc {:>5.1}%   distortion  0.0e0",
        100.0 * base
    );
    for v in ["fp16", "q4", "tern3"] {
        let q = requantize(&head, &gram, v);
        let acc = accuracy(&q, &xte, &yte, nte);
        let wq: Vec<f32> = q.weight.iter().map(|&x| x as f32).collect();
        let dist = output_error(&w32, &wq, k, d, &gram); // the function distortion the head feels
        println!(
            "  {v:<16} acc {:>5.1}%   distortion {dist:.1e}",
            100.0 * acc
        );
    }

    // ── the fold's structural properties (the single-node-scale enablers) ──
    let yoh = one_hot(&ytr, k);
    let fit_all = {
        let mut t = FoldTrainer::new(d, k, ridge, true);
        t.fold(&xtr, &yoh, ntr);
        t.solve(None)
    };
    // ORDER-FREE + SHARDABLE: split, train each shard, merge — bit-identical to training the whole.
    let half = ntr / 2;
    let mut ta = FoldTrainer::new(d, k, ridge, true);
    let mut tb = FoldTrainer::new(d, k, ridge, true);
    ta.fold(&xtr[..half * d], &yoh[..half * k], half);
    tb.fold(&xtr[half * d..], &yoh[half * k..], ntr - half);
    ta.merge(&tb);
    let fit_merge = ta.solve(None);
    let merge_dev = fit_all
        .weight
        .iter()
        .zip(&fit_merge.weight)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);

    // REVERSIBLE: fold everything, unfold shard B — bit-identical to training on shard A alone.
    let mut ta_only = FoldTrainer::new(d, k, ridge, true);
    ta_only.fold(&xtr[..half * d], &yoh[..half * k], half);
    let fit_a = ta_only.solve(None);
    let mut tu = FoldTrainer::new(d, k, ridge, true);
    tu.fold(&xtr, &yoh, ntr);
    tu.unfold(&xtr[half * d..], &yoh[half * k..], ntr - half);
    let fit_unfold = tu.solve(None);
    let unfold_dev = fit_a
        .weight
        .iter()
        .zip(&fit_unfold.weight)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);

    println!("\nfold structural properties (what a gradient optimizer cannot offer; exact in ℝ, f64 round-off shown):");
    println!("  order-free + shardable   merge(A,B) vs train(A∪B)   max|Δw| = {merge_dev:.1e}");
    println!("  exact unlearning         unfold(B) vs train(A)      max|Δw| = {unfold_dev:.1e}");
}
