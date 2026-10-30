//! MSX via the MRNet shape at O(1) — spatial per-slice discriminator, max-pool.
//!
//! MRNet = per-slice CNN (fine-tuned to SEE the tear) -> element-wise MAX pool
//! -> FC+sigmoid. The missing signal: 263-d hand features are intensity stats;
//! they cannot see the tear's SPATIAL pattern (dark ACL band absent in the notch).
//!
//! The O(1) fold version:
//!   1. per slice: the 16x16 patch grid (spatial order preserved) -> seeded
//!      RandomLayer (256->512-d) — the seeded spatial encoder
//!   2. per-slice label-subspace eigenmodes of the drag (the C6 mechanism)
//!   3. per-slice log-odds via closed-form ridge
//!   4. MRNet's max-pool backprop at O(1): fixed-point argmax-slice assignment
//!      (the fold's "gradient = fold + solve"), repeated to a fixed point
//!   5. study score = max over slices of per-slice log-odds
//!
//! Flat state, O(1) per slice, no gradient, no KV.
//!
//!   cargo run -p modelfold --release --example msx_mrnet_ledger -- --data=<feats_dir>

// Matrices and projections keep their mathematical names (X, P) so the code reads like the derivation.
#![allow(non_snake_case)]

use modelfold::medical::msx::{load_labels, read_slices, HW, PLANES};
use modelfold::RandomLayer;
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

/// per-slice spatial encoding: 16x16 patch grid (spatial order preserved) ->
/// seeded RandomLayer -> feature vector
fn slice_spatial(px: &[u8], layer: &RandomLayer, _d: usize) -> Vec<f32> {
    let mut grid = [0.0f32; 256];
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
            grid[gy * 16 + gx] = acc as f32 / (patch * patch) as f32;
        }
    }
    layer.map(&grid, 1)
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
        "msx_mrnet_ledger: {n_train} train / {n_val} val ({:.1}% pos)",
        100.0 * pos as f64 / n_train as f64
    );

    // the seeded spatial encoder: 16x16 patch grid -> 512-d random features
    let d = 512usize;
    let layer = RandomLayer::new(256, d, 42);

    // 1: encode all train slices; fit the per-slice drag; power-iterate the
    //    label-subspace eigenmodes (the C6 mechanism at per-slice resolution)
    let t0 = Instant::now();
    let mut feats: Vec<f64> = Vec::new();
    for s in &train_slices {
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            for kk in 0..sl {
                let f = slice_spatial(&s[p][kk * HW * HW..(kk + 1) * HW * HW], &layer, d);
                feats.extend(f.iter().map(|&x| x as f64));
            }
        }
    }
    let n_sl = feats.len() / d;
    println!(
        "per-slice spatial features: {n_sl} slices x {d}-d in {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    // z-score on train slices
    let mut means = vec![0.0f64; d];
    let mut stds = vec![0.0f64; d];
    for j in 0..d {
        let m: f64 = (0..n_sl).map(|i| feats[i * d + j]).sum::<f64>() / n_sl as f64;
        let s = ((0..n_sl)
            .map(|i| {
                let dd = feats[i * d + j] - m;
                dd * dd
            })
            .sum::<f64>()
            / n_sl as f64)
            .sqrt()
            .max(1e-8);
        means[j] = m;
        stds[j] = s;
        for i in 0..n_sl {
            feats[i * d + j] = (feats[i * d + j] - m) / s;
        }
    }

    // 2: the drag X^T X + l I over per-slice features; top-32 eigenmodes
    let n_modes = 32usize;
    let mut drag = vec![0.0f64; d * d];
    for i in 0..d {
        drag[i * d + i] = 1000.0;
        for j in 0..d {
            for k in 0..n_sl {
                drag[i * d + j] += feats[k * d + i] * feats[k * d + j];
            }
        }
    }
    let t1 = Instant::now();
    let mut modes: Vec<Vec<f64>> = Vec::with_capacity(n_modes);
    let mut matrix = drag.clone();
    for _ in 0..n_modes {
        let mut vector = vec![1.0f64; d];
        let mut prev = f64::INFINITY;
        let mut stable = 0usize;
        for _ in 0..200 {
            let mut scratch = vec![0.0f64; d];
            for i in 0..d {
                for j in 0..d {
                    scratch[i] += matrix[i * d + j] * vector[j];
                }
            }
            let norm = (scratch.iter().map(|x| x * x).sum::<f64>())
                .sqrt()
                .max(1e-12);
            for x in scratch.iter_mut() {
                *x /= norm;
            }
            let eigenvalue = vector.iter().zip(&scratch).map(|(a, b)| a * b).sum::<f64>();
            let relative = ((eigenvalue - prev) / eigenvalue.abs().max(1e-12)).abs();
            prev = eigenvalue;
            vector = scratch;
            if relative < 1e-8 {
                stable += 1;
                if stable > 2 {
                    break;
                }
            } else {
                stable = 0;
            }
        }
        let eigenvalue = vector
            .iter()
            .zip(&matrix[..d])
            .map(|(a, b)| a * b)
            .sum::<f64>();
        for i in 0..d {
            for j in 0..d {
                matrix[i * d + j] -= eigenvalue * vector[i] * vector[j];
            }
        }
        modes.push(vector);
    }
    println!(
        "per-slice drag eigenmodes: {n_modes} in {:.1}s",
        t1.elapsed().as_secs_f64()
    );

    // project every slice onto the modes; per-slice labels = study labels (pass 1)
    let mut Ptr: Vec<f64> = Vec::new();
    let mut ptr_labels: Vec<u8> = Vec::new();
    let mut study_offsets: Vec<(usize, usize)> = Vec::with_capacity(n_train);
    let mut off = 0usize;
    for (si, s) in train_slices.iter().enumerate() {
        let start = off;
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            for kk in 0..sl {
                let f = slice_spatial(&s[p][kk * HW * HW..(kk + 1) * HW * HW], &layer, d);
                let mut v = vec![0.0f64; n_modes];
                for m in 0..n_modes {
                    let mut acc = 0.0f64;
                    for j in 0..d {
                        acc += ((f[j] as f64 - means[j]) / stds[j]) * modes[m][j];
                    }
                    v[m] = acc;
                }
                Ptr.extend(v);
                ptr_labels.push(train_labels[si]);
                off += 1;
            }
        }
        study_offsets.push((start, off));
    }

    fn fit_ridge(ptr: &[f64], labels: &[u8], n_modes: usize) -> Vec<f64> {
        let n = labels.len();
        let mut gram = vec![0.0f64; n_modes * n_modes];
        let mut cross = vec![0.0f64; n_modes];
        for i in 0..n {
            for a in 0..n_modes {
                cross[a] += ptr[i * n_modes + a] * f64::from(labels[i]);
                for b in 0..n_modes {
                    gram[a * n_modes + b] += ptr[i * n_modes + a] * ptr[i * n_modes + b];
                }
            }
        }
        for a in 0..n_modes {
            gram[a * n_modes + a] += 100.0;
        }
        let mut w = vec![0.0f64; n_modes];
        for _ in 0..100 {
            let mut r = cross.clone();
            for a in 0..n_modes {
                for b in 0..n_modes {
                    r[a] -= gram[a * n_modes + b] * w[b];
                }
            }
            let mut wnew = w.clone();
            for a in 0..n_modes {
                let dd = gram[a * n_modes + a].max(1e-12);
                wnew[a] += r[a] / dd;
            }
            let delta: f64 = wnew.iter().zip(&w).map(|(a, b)| (a - b).abs()).sum();
            w = wnew;
            if delta < 1e-10 {
                break;
            }
        }
        w
    }

    // 3+4: fixed-point max-pool assignment (MRNet's backprop at O(1))
    let mut w = fit_ridge(&Ptr, &ptr_labels, n_modes);
    for _round in 0..3 {
        let mut new_labels = ptr_labels.clone();
        for (si, &(lo, hi)) in study_offsets.iter().enumerate() {
            if train_labels[si] == 0 {
                continue;
            }
            let mut best = f64::NEG_INFINITY;
            let mut best_i = lo;
            for i in lo..hi {
                let logit: f64 = (0..n_modes).map(|m| Ptr[i * n_modes + m] * w[m]).sum();
                if logit > best {
                    best = logit;
                    best_i = i;
                }
            }
            for i in lo..hi {
                new_labels[i] = if i == best_i { 1 } else { 0 };
            }
        }
        w = fit_ridge(&Ptr, &new_labels, n_modes);
    }
    println!("fixed-point max-pool assignment: 3 rounds (gradient = fold + solve)");

    // 5: study score = max over slices of per-slice log-odds
    fn study_max(
        s: &Vec<Vec<u8>>,
        layer: &RandomLayer,
        d: usize,
        modes: &[Vec<f64>],
        means: &[f64],
        stds: &[f64],
        w: &[f64],
        n_modes: usize,
    ) -> f64 {
        let mut best = f64::NEG_INFINITY;
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            for kk in 0..sl {
                let f = slice_spatial(&s[p][kk * HW * HW..(kk + 1) * HW * HW], layer, d);
                let mut logit = 0.0f64;
                for m in 0..n_modes {
                    let mut acc = 0.0f64;
                    for j in 0..d {
                        acc += ((f[j] as f64 - means[j]) / stds[j]) * modes[m][j];
                    }
                    logit += acc * w[m];
                }
                if logit > best {
                    best = logit;
                }
            }
        }
        best
    }
    let mut va_max = Vec::with_capacity(n_val);
    for s in &validation_slices {
        va_max.push(study_max(s, &layer, d, &modes, &means, &stds, &w, n_modes));
    }

    println!("\nCONTROL prevalence constant: AUC 0.5000 (by construction)");
    println!("  MRNet-shape: spatial per-slice spectral log-odds, MAX-pool:  AUC {:.4}   (MRNet incumbent 0.965)", auc(&va_max, &validation_labels));
    println!(
        "best: AUC {:.4} vs MRNet 0.965  (total {:.1}s)",
        auc(&va_max, &validation_labels),
        started.elapsed().as_secs_f64()
    );
}
