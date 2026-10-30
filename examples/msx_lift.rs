//! MSX step 2-4: the patch lift + closed-form ridge + three columns.
//!
//! The lift: VecCodebook over image PATCHES — near-duplicate patches collapse
//! onto shared codes (the counter's mechanism). Per slice, the 16x16 patch
//! grid -> one code per patch. The study's design = its patch-code histogram
//! (the lifted feature vector).
//!
//! The read: FoldTrainer closed-form ridge (one SPD solve) over the lifted
//! design. Sweep K (the resolution dial), report three columns per K:
//! macro AUC | wall-clock | 0.5822 baseline (same split).
//!
//!   cargo run -p modelfold --release --example msx_lift -- --data=<feats_dir>

// Matrices and projections keep their mathematical names (X, P) so the code reads like the derivation.
#![allow(non_snake_case)]

use modelfold::medical::msx::{load_labels, read_slices, HW, PLANES};
use modelfold::{FoldTrainer, VecCodebook};
use std::time::Instant;

fn auc(scores: &[f64], labels: &[u8]) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let y: Vec<u8> = order.iter().map(|&i| labels[i]).collect();
    let pos = labels.iter().filter(|&&l| l == 1).count() as f64;
    let neg = labels.len() as f64 - pos;
    if pos == 0.0 || neg == 0.0 {
        return 0.5;
    }
    let mut sum = 0.0f64;
    for (rank, &l) in y.iter().enumerate() {
        if l == 1 {
            sum += rank as f64 + 1.0;
        }
    }
    (sum - pos * (pos + 1.0) / 2.0) / (pos * neg)
}

/// per-slice patches: 16x16 grid, each patch = a 16-d descriptor (4x4 sub-blocks
/// of 4x4 pixel means). The lift: near-duplicate blocks collapse onto shared
/// codes; 16-d keeps the fit 16x cheaper than raw 256-d blocks.
fn slice_patches(px: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(256 * 16);
    let patch = HW / 16;
    for gy in 0..16 {
        for gx in 0..16 {
            for sy in 0..4 {
                for sx in 0..4 {
                    let mut acc = 0u64;
                    for y in 0..(patch / 4) {
                        let row = (gy * patch + sy * (patch / 4) + y) * HW
                            + gx * patch
                            + sx * (patch / 4);
                        for x in 0..(patch / 4) {
                            acc += u64::from(px[row + x]);
                        }
                    }
                    out.push(acc as f32 / ((patch / 4) * (patch / 4)) as f32);
                }
            }
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = args
        .iter()
        .position(|a| a == "--data")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| {
            args.iter()
                .position(|a| a.starts_with("--data="))
                .and_then(|i| args[i].strip_prefix("--data=").map(String::from))
                .expect("--data=<dir>")
        });
    let train_labels = load_labels(&format!("{data}/msx_train.bin"));
    let validation_labels = load_labels(&format!("{data}/msx_val.bin"));
    let train_slices = read_slices(&format!("{data}/slices_train.bin"));
    let validation_slices = read_slices(&format!("{data}/slices_val.bin"));
    let n_train = train_labels.len();
    let n_val = validation_labels.len();
    let pos = train_labels.iter().filter(|&&l| l == 1).count();
    println!(
        "msx_lift: {n_train} train / {n_val} val ({:.1}% pos)",
        100.0 * pos as f64 / n_train as f64
    );

    // K sweep — the resolution dial
    for &k in &[64usize, 256, 1024] {
        let started = Instant::now();
        // fit the codebook on a SAMPLE of train patches (the lift is anchored
        // once; the codebook shape is corpus-typical after ~1M patches)
        let mut flat: Vec<f32> = Vec::new();
        'outer: for s in &train_slices {
            for p in 0..PLANES {
                let sl = s[p].len() / (HW * HW);
                for kk in 0..sl {
                    let patches = slice_patches(&s[p][kk * HW * HW..(kk + 1) * HW * HW]);
                    for pv in patches.chunks(256).take(8) {
                        flat.extend_from_slice(pv);
                        if flat.len() >= 16 * 1_000_000 {
                            break 'outer;
                        }
                    }
                }
            }
        }
        println!(
            "  K={k}: codebook fit on {} sampled patches",
            flat.len() / 16
        );
        let cb = VecCodebook::fit(&flat, 16, k, 12);
        let t_lift = started.elapsed().as_secs_f64();

        // the design: per-study patch-code histogram (the lifted feature vector)
        let mut Xtr = vec![0.0f32; n_train * k];
        let mut Xva = vec![0.0f32; n_val * k];
        let mut idx = 0usize;
        for (si, s) in train_slices.iter().enumerate() {
            for p in 0..PLANES {
                let sl = s[p].len() / (HW * HW);
                for kk in 0..sl {
                    let patches = slice_patches(&s[p][kk * HW * HW..(kk + 1) * HW * HW]);
                    for pv in patches.chunks(16) {
                        let code = cb.assign(pv);
                        Xtr[si * k + code as usize] += 1.0;
                    }
                    idx += 1;
                }
            }
        }
        for (si, s) in validation_slices.iter().enumerate() {
            for p in 0..PLANES {
                let sl = s[p].len() / (HW * HW);
                for kk in 0..sl {
                    let patches = slice_patches(&s[p][kk * HW * HW..(kk + 1) * HW * HW]);
                    for pv in patches.chunks(16) {
                        let code = cb.assign(pv);
                        Xva[si * k + code as usize] += 1.0;
                    }
                }
            }
        }
        let _ = idx;

        // z-score on train
        for j in 0..k {
            let m: f64 = (0..n_train).map(|i| Xtr[i * k + j] as f64).sum::<f64>() / n_train as f64;
            let s = ((0..n_train)
                .map(|i| {
                    let dd = Xtr[i * k + j] as f64 - m;
                    dd * dd
                })
                .sum::<f64>()
                / n_train as f64)
                .sqrt()
                .max(1e-8);
            for i in 0..n_train {
                Xtr[i * k + j] = ((Xtr[i * k + j] as f64 - m) / s) as f32;
            }
            for i in 0..n_val {
                Xva[i * k + j] = ((Xva[i * k + j] as f64 - m) / s) as f32;
            }
        }
        let t_design = started.elapsed().as_secs_f64();

        // the read: one closed-form ridge, one SPD solve
        let mut ytr = vec![0.0f32; n_train * 2];
        for i in 0..n_train {
            ytr[i * 2 + train_labels[i] as usize] = 1.0;
        }
        let mut ft = FoldTrainer::new(k, 2, 100.0, true);
        ft.fold(&Xtr, &ytr, n_train);
        let head = ft.solve(None);
        let logits = head.predict(&Xva, n_val);
        let scores: Vec<f64> = logits.chunks_exact(2).map(|row| row[1] as f64).collect();
        let val_auc = auc(&scores, &validation_labels);
        let total = started.elapsed().as_secs_f64();

        // THREE COLUMNS: macro AUC | wall-clock | 0.5822 baseline
        println!("K={k:>4} | val AUC {val_auc:.4} | {total:.1}s (lift {t_lift:.1}s + design {t_design:.1}s) | baseline 0.5822");
    }
}
