//! The three rungs of fold-training, with numbers: deep (nonlinear), streaming/sharded, multimodal,
//! at arbitrary precision. All closed-form (no SGD), CPU-only.
//!
//!   cargo run --release --example foldnet_demo

use modelfold::arch::foldnet::FoldNet;
use modelfold::foldtrain::one_hot;

fn rng(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 40) as f32 / 16_777_216.0 - 0.5
}

/// XOR-quadrant task (not linearly separable).
fn xor(n: usize, seed: u64) -> (Vec<f32>, Vec<usize>) {
    let mut s = seed;
    let mut x = vec![0f32; n * 2];
    let mut y = vec![0usize; n];
    for r in 0..n {
        let (a, b) = (rng(&mut s) * 2.0, rng(&mut s) * 2.0);
        x[r * 2] = a;
        x[r * 2 + 1] = b;
        y[r] = usize::from((a > 0.0) ^ (b > 0.0));
    }
    (x, y)
}

fn acc(net: &FoldNet, x: &[f32], y: &[usize], n: usize, m: usize) -> f64 {
    net.predict(x, n, m)
        .iter()
        .zip(y)
        .filter(|(a, b)| a == b)
        .count() as f64
        / n as f64
}

fn main() {
    let (xtr, ytr) = xor(4000, 1);
    let (xte, yte) = xor(1000, 2);
    let ytr_oh = one_hot(&ytr, 2);

    println!("== rung 1: DEEP — a nonlinear task, trained closed-form by the fold ==");
    let mut lin = FoldNet::new(&[2], 2, &[], 2, 1.0, 7);
    lin.fold(&xtr, &ytr_oh, 4000, 0);
    lin.solve();
    let mut deep = FoldNet::new(&[2], 512, &[512], 2, 1.0, 7);
    deep.fold(&xtr, &ytr_oh, 4000, 0);
    deep.solve();
    println!(
        "  linear fold (no hidden)  XOR acc {:>5.1}%   (chance — a hyperplane can't)",
        100.0 * acc(&lin, &xte, &yte, 1000, 0)
    );
    println!(
        "  deep fold-net            XOR acc {:>5.1}%   (random nonlinear features + ridge readout)",
        100.0 * acc(&deep, &xte, &yte, 1000, 0)
    );

    println!(
        "\n== rung 2: STREAMING + SHARDED — bounded state, order-free (no full-data residency) =="
    );
    let mut whole = FoldNet::new(&[2], 256, &[256], 2, 1.0, 3);
    whole.fold(&xtr, &ytr_oh, 4000, 0);
    whole.solve();
    let mut streamed = FoldNet::new(&[2], 256, &[256], 2, 1.0, 3);
    for b in 0..40 {
        streamed.fold(
            &xtr[b * 100 * 2..(b + 1) * 100 * 2],
            &ytr_oh[b * 100 * 2..(b + 1) * 100 * 2],
            100,
            0,
        );
    }
    streamed.solve();
    let mut sa = FoldNet::new(&[2], 256, &[256], 2, 1.0, 3);
    let mut sb = FoldNet::new(&[2], 256, &[256], 2, 1.0, 3);
    sa.fold(&xtr[..2000 * 2], &ytr_oh[..2000 * 2], 2000, 0);
    sb.fold(&xtr[2000 * 2..], &ytr_oh[2000 * 2..], 2000, 0);
    sa.merge(&sb);
    sa.solve();
    let w = whole.predict(&xte, 1000, 0);
    let matches = |o: &FoldNet| {
        o.predict(&xte, 1000, 0)
            .iter()
            .zip(&w)
            .filter(|(a, b)| a == b)
            .count()
    };
    println!(
        "  40 streamed batches vs one whole fold:  predictions identical on {}/1000",
        matches(&streamed)
    );
    println!(
        "  2 shards merged vs one whole fold:      predictions identical on {}/1000",
        matches(&sa)
    );
    println!("  (training memory is O(feat²) — a fixed drag/cross, independent of the 4000 rows)");

    println!("\n== rung 3: MULTIMODAL — two input widths, ONE shared fold-trained head ==");
    let mut s = 99u64;
    let x1: Vec<f32> = (0..4000 * 5)
        .map(|i| (ytr[i / 5] as f32 * 2.0 - 1.0) * 0.8 + rng(&mut s) * 0.5)
        .collect();
    let mut mm = FoldNet::new(&[2, 5], 256, &[256], 2, 1.0, 4);
    mm.fold(&xtr, &ytr_oh, 4000, 0); // modality 0 (2-d)
    mm.fold(&x1, &ytr_oh, 4000, 1); // modality 1 (5-d) — same head
    mm.solve();
    println!(
        "  modality 0 (2-d XOR)   acc {:>5.1}%   through the shared head",
        100.0 * acc(&mm, &xte, &yte, 1000, 0)
    );

    println!(
        "\n== arbitrary precision — serve the deep fold-net small (dial on ONE trained model) =="
    );
    println!(
        "  fp32   XOR acc {:>5.1}%",
        100.0 * acc(&deep, &xte, &yte, 1000, 0)
    );
    for v in ["fp16", "q4", "tern3"] {
        let mut q = FoldNet::new(&[2], 512, &[512], 2, 1.0, 7);
        q.fold(&xtr, &ytr_oh, 4000, 0);
        q.solve();
        q.quantize_head(v);
        println!(
            "  {v:<6} XOR acc {:>5.1}%",
            100.0 * acc(&q, &xte, &yte, 1000, 0)
        );
    }
}
