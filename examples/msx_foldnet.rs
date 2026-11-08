//! MSX as the full fold — learned encoder + accurate read + O(1), all three.
//!
//! FoldNet IS the fold's learned encoder: per-modality RandomLayer adapters
//! (one per plane) -> shared hidden nonlinear stack -> FoldTrainer readout.
//! All closed-form: one pass (B,U) accumulate, one ridge solve (x = B/U),
//! no gradient, flat state, shard-mergeable.
//!
//! Learn:  hidden stack + readout solve the label-directed mapping.
//! Accurate: continuous random features, 3-plane modalities, depth.
//! Fast:    O(1) per slice, flat d x d ledger, one solve.
//!
//! Read: per-slice continuous score, max-pool across slices (MRNet shape).
//!
//!   cargo run -p modelfold --release --example msx_foldnet -- --data=<feats_dir>

// Matrices and projections keep their mathematical names (X, P) so the code reads like the derivation.
#![allow(non_snake_case)]

use modelfold::medical::msx::{load_labels, read_slices, HW, PLANES};
use modelfold::FoldNet;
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
    let started = Instant::now();
    let train_labels = load_labels(&format!("{data}/msx_train.bin"));
    let validation_labels = load_labels(&format!("{data}/msx_val.bin"));
    let train_slices = read_slices(&format!("{data}/slices_train.bin"));
    let validation_slices = read_slices(&format!("{data}/slices_val.bin"));
    let n_train = train_labels.len();
    let n_val = validation_labels.len();
    let pos = train_labels.iter().filter(|&&l| l == 1).count();
    println!(
        "msx_foldnet: {n_train} train / {n_val} val ({:.1}% pos)",
        100.0 * pos as f64 / n_train as f64
    );

    // the full learned encoder: 3 plane modalities -> shared -> hidden stack -> 2-class head
    let pixel_d = 256; // the 16x16 patch grid (continuous)
    let shared = 512usize;
    let hidden = [1024usize, 2048usize];
    let out = 2usize;
    let net = FoldNet::new(
        &[pixel_d, pixel_d, pixel_d],
        shared,
        &hidden,
        out,
        100.0,
        42,
    );
    println!("FoldNet: 3 plane modalities {pixel_d}-d patch grid -> {shared} -> {hidden:?} -> {out} classes, ridge head");

    // THE FOLD: per-slice expand through the learned hidden stack, then per-study
    // mean+max pool the hidden features, then fold the POOLED study vector into
    // the head. The deep stack learns; the study pooling regularizes (the same
    // pooling that made the aligned read work).
    let feat_d = net.feat_dim();
    println!("hidden stack feature dim: {feat_d}");
    let t0 = Instant::now();
    let mut Xtr = vec![0.0f64; n_train * 2 * PLANES * feat_d];
    for (si, s) in train_slices.iter().enumerate() {
        let mut mean = vec![0.0f64; PLANES * feat_d];
        let mut max = vec![f64::NEG_INFINITY; PLANES * feat_d];
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            if sl == 0 {
                continue;
            }
            let mut x = vec![0.0f32; sl * pixel_d];
            for kk in 0..sl {
                let px = &s[p][kk * HW * HW..(kk + 1) * HW * HW];
                let patch = HW / 16;
                for gy in 0..16 {
                    for gx in 0..16 {
                        let mut acc = 0u64;
                        for y in 0..patch {
                            let row = (gy * patch + y) * HW + gx * patch;
                            for x in 0..patch {
                                acc += u64::from(px[row + x]);
                            }
                        }
                        x[kk * pixel_d + gy * 16 + gx] = acc as f32 / (patch * patch) as f32;
                    }
                }
            }
            let feats = net.expand(&x, sl, p);
            for kk in 0..sl {
                for j in 0..feat_d {
                    let v = f64::from(feats[kk * feat_d + j]);
                    mean[p * feat_d + j] += v;
                    if v > max[p * feat_d + j] {
                        max[p * feat_d + j] = v;
                    }
                }
            }
            for j in 0..feat_d {
                mean[p * feat_d + j] /= sl as f64;
            }
        }
        for j in 0..(PLANES * feat_d) {
            Xtr[si * 2 * PLANES * feat_d + j] = mean[j];
            Xtr[si * 2 * PLANES * feat_d + PLANES * feat_d + j] = max[j];
        }
    }
    println!(
        "fold: {n_train} studies pooled from hidden stack, one pass, {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    // the head: one closed-form ridge over the pooled study features
    let head_dim = 2 * PLANES * feat_d;
    let mut u = vec![0.0f64; head_dim * head_dim];
    let mut b = vec![0.0f64; head_dim];
    for si in 0..n_train {
        let y = train_labels[si] as f64;
        for i in 0..head_dim {
            b[i] += Xtr[si * head_dim + i] * y;
            for j in 0..head_dim {
                u[i * head_dim + j] += Xtr[si * head_dim + i] * Xtr[si * head_dim + j];
            }
        }
    }
    for i in 0..head_dim {
        u[i * head_dim + i] += 100.0;
    }
    let t1 = Instant::now();
    let mut w = vec![0.0f64; head_dim];
    for _ in 0..200 {
        let mut r = b.clone();
        for a in 0..head_dim {
            for c in 0..head_dim {
                r[a] -= u[a * head_dim + c] * w[c];
            }
        }
        let mut wnew = w.clone();
        for a in 0..head_dim {
            let dd = u[a * head_dim + a].max(1e-12);
            wnew[a] += r[a] / dd;
        }
        let delta: f64 = wnew.iter().zip(&w).map(|(a, b)| (a - b).abs()).sum();
        w = wnew;
        if delta < 1e-10 {
            break;
        }
    }
    println!("solve: x = B/U in {:.1}s", t1.elapsed().as_secs_f64());

    // READ: expand through the hidden stack, per-study mean+max pool, head W dot.
    fn study_score(
        s: &Vec<Vec<u8>>,
        net: &FoldNet,
        pixel_d: usize,
        feat_d: usize,
        w: &[f64],
    ) -> f64 {
        let mut mean = vec![0.0f64; PLANES * feat_d];
        let mut max = vec![f64::NEG_INFINITY; PLANES * feat_d];
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            if sl == 0 {
                continue;
            }
            let mut x = vec![0.0f32; sl * pixel_d];
            for kk in 0..sl {
                let px = &s[p][kk * HW * HW..(kk + 1) * HW * HW];
                let patch = HW / 16;
                for gy in 0..16 {
                    for gx in 0..16 {
                        let mut acc = 0u64;
                        for y in 0..patch {
                            let row = (gy * patch + y) * HW + gx * patch;
                            for x in 0..patch {
                                acc += u64::from(px[row + x]);
                            }
                        }
                        x[kk * pixel_d + gy * 16 + gx] = acc as f32 / (patch * patch) as f32;
                    }
                }
            }
            let feats = net.expand(&x, sl, p);
            for kk in 0..sl {
                for j in 0..feat_d {
                    let v = f64::from(feats[kk * feat_d + j]);
                    mean[p * feat_d + j] += v;
                    if v > max[p * feat_d + j] {
                        max[p * feat_d + j] = v;
                    }
                }
            }
            for j in 0..feat_d {
                mean[p * feat_d + j] /= sl as f64;
            }
        }
        let mut logit = 0.0f64;
        for j in 0..(PLANES * feat_d) {
            logit += mean[j] * w[j] + max[j] * w[PLANES * feat_d + j];
        }
        logit
    }
    let t2 = Instant::now();
    let mut tr_scores = Vec::with_capacity(n_train);
    for s in &train_slices {
        tr_scores.push(study_score(s, &net, pixel_d, feat_d, &w));
    }
    let mut va_scores = Vec::with_capacity(n_val);
    for s in &validation_slices {
        va_scores.push(study_score(s, &net, pixel_d, feat_d, &w));
    }
    println!(
        "read: pooled study scores, {:.1}s",
        t2.elapsed().as_secs_f64()
    );
    println!(
        "read: max-pool per-slice continuous scores, {:.1}s",
        t2.elapsed().as_secs_f64()
    );

    println!("\nCONTROL prevalence constant: AUC 0.5000 (by construction)");
    println!(
        "  FoldNet x = B/U max-pool:  train AUC {:.4}  val AUC {:.4}   (MRNet incumbent 0.965)",
        auc(&tr_scores, &train_labels),
        auc(&va_scores, &validation_labels)
    );
    println!(
        "best: val AUC {:.4} vs MRNet 0.965  (total {:.1}s)",
        auc(&va_scores, &validation_labels),
        started.elapsed().as_secs_f64()
    );
}
