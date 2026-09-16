//! MSX via the label-directed read — CCA/LDA instead of the unsupervised drag eigenmodes.
//!
//! The A/B against `msx_vision_carry`: IDENTICAL lift (the same seeded `RotorLM` carry, the same
//! 16x16 patch tokenization, the same mean+max pooling, the same train-only z-score), and the ONLY
//! difference is step 3 — the read.
//!
//! `msx_vision_carry` power-iterates the drag `X^T X + lambda I`. That is the eigenproblem of the
//! features' OWN second moment: it finds the directions of maximum variance in X, and nothing in it
//! refers to the label. Its cone can be excellent while its AUC is not, because a dominant cone of
//! X says the features have structure, not that the structure is the label's.
//!
//! `crate::train::cca::Cca` solves the eigenproblem of the WHITENED CROSS-MOMENT
//! `Sxx^-1/2 Sxy Syy^-1/2` — the directions of maximum CORRELATION between X and Y. Same closed
//! form, same one pass, same monoid, no gradient. Per `cca.rs`'s own header this needs no new
//! accumulate: `Sxx = sum x x^T` and `Sxy = sum x y^T` are exactly the Gram/cross-term pair
//! `FoldTrainer` already builds for ridge (`drag()`/`cross_term()`), order-free and unfoldable
//! under `Train.gram_stack` / `Train.streaming_law`. The singular values that come out are
//! canonical correlations, provably in [0, 1].
//!
//! Two reads are measured here:
//!   - `Cca::encoder(rx, ry)` — canonical directions. With a binary one-hot target `ry = 2`, so at
//!     most 2 canonical directions exist (one is the constant); low capacity BY CONSTRUCTION, but
//!     the direction is the label's rather than an arbitrary variance axis.
//!   - `Cca::lda_encoder(rw, r)` — the within-class-whitened discriminant, the 2-class limit of the
//!     same machinery.
//!
//! Baseline to beat: `msx_vision_carry` 0.8571 (which its own line 181 shows is computed over
//! near-degenerate modes — it dots the eigenvector against the matrix's first row instead of taking
//! a Rayleigh quotient, so its 32 modes are one direction repeated).
//!
//!   cargo run -p modelfold --release --example msx_cca -- --data=<dir>

use modelfold::arch::rotorlm::RotorLM;
use modelfold::medical::msx::{load_labels, read_slices, HW, PLANES};
use modelfold::train::cca::Cca;
use modelfold::FoldTrainer;
use rayon::prelude::*;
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

/// The lift, copied verbatim from `msx_vision_carry` so the A/B isolates the read.
fn study_states(rotor: &RotorLM, s: &[Vec<u8>], d: usize) -> Vec<f64> {
    let mut mean = vec![0.0f64; d * PLANES];
    let mut max = vec![f64::NEG_INFINITY; d * PLANES];
    let mut cnt = vec![0usize; PLANES];
    let patch = HW / 16;
    for p in 0..PLANES {
        let sl = s[p].len() / (HW * HW);
        for k in 0..sl {
            let px = &s[p][k * HW * HW..(k + 1) * HW * HW];
            if px.len() != HW * HW {
                continue;
            }
            let mut st = rotor.decode_state();
            let mut sv = vec![0.0f64; d];
            let mut patch_tokens = [0usize; 256];
            for gy in 0..16 {
                for gx in 0..16 {
                    let mut acc = 0u64;
                    for y in 0..patch {
                        let row = (gy * patch + y) * HW + gx * patch;
                        for x in 0..patch {
                            acc += u64::from(px[row + x]);
                        }
                    }
                    patch_tokens[gy * 16 + gx] = ((acc / (patch * patch) as u64) as usize).min(255);
                }
            }
            for &t in patch_tokens.iter() {
                sv = rotor.step(&mut st, t);
            }
            for j in 0..d {
                mean[p * d + j] += sv[j];
                if sv[j] > max[p * d + j] {
                    max[p * d + j] = sv[j];
                }
            }
            cnt[p] += 1;
        }
        if cnt[p] > 0 {
            for j in 0..d {
                mean[p * d + j] /= cnt[p] as f64;
            }
        } else {
            // See the same block in msx_vision_carry.rs: `max` seeded to NEG_INFINITY and never
            // repaired for an empty plane is where the NaN entered. Copying that function verbatim
            // to isolate the read is what carried the bug in here too, which is why every CCA row
            // reported rho=[NaN, NaN] and an identical AUC at every rx and every lambda.
            for j in 0..d {
                max[p * d + j] = 0.0;
            }
        }
    }
    let mut out = mean;
    out.extend(max);
    for v in out.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    out
}

/// Ridge over an already-projected design; returns the best (AUC, lambda) over the sweep and
/// whether the AUC moved at all across it (a number that does not move across four orders of
/// magnitude of regularisation usually means collinear columns, not robustness).
fn ridge_sweep(
    ptr: &[f32],
    pva: &[f32],
    k: usize,
    ytr: &[f32],
    n_train: usize,
    n_val: usize,
    val_labels: &[u8],
) -> (f64, f64, bool) {
    let mut best = (f64::NEG_INFINITY, 0.0f64);
    let mut seen: Vec<f64> = Vec::new();
    for lam in [1.0, 10.0, 100.0, 1000.0, 10000.0] {
        let mut ft = FoldTrainer::new(k, 2, lam, true);
        ft.fold(ptr, ytr, n_train);
        let w = ft.solve(None);
        let logits = w.predict(pva, n_val);
        let scores: Vec<f64> = logits.chunks_exact(2).map(|row| row[1] as f64).collect();
        let a = auc(&scores, val_labels);
        seen.push(a);
        if a > best.0 {
            best = (a, lam);
        }
    }
    let flat = seen.iter().all(|a| (a - seen[0]).abs() < 1e-9);
    (best.0, best.1, flat)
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
        "msx_cca: {n_train} train / {n_val} val ({:.1}% pos)",
        100.0 * pos as f64 / n_train as f64
    );

    let rotor = RotorLM::new(256, 64, 8, 2, 42);
    let d = rotor.v_sz;
    let dim = 2 * d * PLANES;
    println!("rotor state dim per slice: {d} floats (fixed, no KV, no gradient); study dim {dim}");

    // Per-study independent — parallel over studies (see msx_vision_carry.rs).
    let t0 = Instant::now();
    let mut xtr = vec![0.0f64; n_train * dim];
    xtr.par_chunks_mut(dim)
        .zip(train_slices.par_iter())
        .for_each(|(row, s)| row.copy_from_slice(&study_states(&rotor, s, d)));
    let mut xva = vec![0.0f64; n_val * dim];
    xva.par_chunks_mut(dim)
        .zip(validation_slices.par_iter())
        .for_each(|(row, s)| row.copy_from_slice(&study_states(&rotor, s, d)));
    println!(
        "folded {n_train} train + {n_val} val studies in {:.1}s (O(1)/pixel, fixed state, {} threads)",
        t0.elapsed().as_secs_f64(),
        rayon::current_num_threads()
    );

    // train-only z-score, identical to msx_vision_carry
    let mut xtr_z = vec![0.0f32; n_train * dim];
    let mut xva_z = vec![0.0f32; n_val * dim];
    for j in 0..dim {
        let m: f64 = (0..n_train).map(|i| xtr[i * dim + j]).sum::<f64>() / n_train as f64;
        let s = ((0..n_train)
            .map(|i| {
                let dd = xtr[i * dim + j] - m;
                dd * dd
            })
            .sum::<f64>()
            / n_train as f64)
            .sqrt()
            .max(1e-8);
        for i in 0..n_train {
            xtr_z[i * dim + j] = ((xtr[i * dim + j] - m) / s) as f32;
        }
        for i in 0..n_val {
            xva_z[i * dim + j] = ((xva[i * dim + j] - m) / s) as f32;
        }
    }

    // THE READ: one label-directed accumulate. Sxx, Sxy, Syy fall out of the same fold.
    let t1 = Instant::now();
    let mut cca = Cca::new(dim, 2);
    for i in 0..n_train {
        cca.fold_onehot(&xtr_z[i * dim..(i + 1) * dim], train_labels[i] as usize);
    }
    println!(
        "CCA fold: {n_train} studies, one pass, {:.1}s (Sxx/Sxy/Syy = the ridge Gram + cross-term)",
        t1.elapsed().as_secs_f64()
    );

    let mut ytr = vec![0.0f32; n_train * 2];
    for i in 0..n_train {
        ytr[i * 2 + train_labels[i] as usize] = 1.0;
    }

    println!("\nCONTROL prevalence constant: AUC 0.5000 (by construction)");
    println!("BASELINE msx_vision_carry (unsupervised drag modes): val AUC 0.8571");

    // rx MUST satisfy rx <= rank(Sxx) <= n_train. `Cca::new` builds its trainers with ridge 0.0,
    // so Sxx is the bare X^T X: with n_train=45 and dx=1536, 1491 of 1536 eigenvalues are exactly
    // zero. `eig_top_sym`'s stopping rule is the ABSOLUTE `lam <= 1e-12`, but on z-scored data the
    // post-deflation roundoff floor is ~1e-10, so pure-roundoff directions get accepted as modes
    // and then amplified by 1/sqrt(max(lam, eps)) = 1000. The rx=64 and rx=128 arms of the previous
    // sweep were past the rank by construction and could not have been meaningful even with finite
    // input. Capped below n_train.
    for rx in [4usize, 8, 16, 32] {
        let t = Instant::now();
        let enc = cca.encoder(rx, 2, 200, 1e-6);
        let k = enc.dim();
        if k == 0 {
            println!("  CCA rx={rx:>3}: no canonical directions survived the eps floor");
            continue;
        }
        let mut ptr = vec![0.0f32; n_train * k];
        let mut pva = vec![0.0f32; n_val * k];
        for i in 0..n_train {
            let p = enc.project(&xtr_z[i * dim..(i + 1) * dim]);
            ptr[i * k..(i + 1) * k].copy_from_slice(&p);
        }
        for i in 0..n_val {
            let p = enc.project(&xva_z[i * dim..(i + 1) * dim]);
            pva[i * k..(i + 1) * k].copy_from_slice(&p);
        }
        let (a, lam, flat) = ridge_sweep(&ptr, &pva, k, &ytr, n_train, n_val, &validation_labels);
        let corr: Vec<String> = enc
            .correlations()
            .iter()
            .map(|c| format!("{c:.4}"))
            .collect();
        println!(
            "  CCA rx={rx:>3} k={k}: val AUC {a:.4} at lambda={lam:<8} rho=[{}]{} ({:.1}s)",
            corr.join(", "),
            if flat { "  [flat across lambda]" } else { "" },
            t.elapsed().as_secs_f64()
        );
    }

    for rw in [8usize, 16, 32, 64, 128] {
        let t = Instant::now();
        let enc = cca.lda_encoder(rw, 2, 200, 1e-6);
        let k = enc.dim();
        if k == 0 {
            println!("  LDA rw={rw:>3}: no discriminant directions survived the eps floor");
            continue;
        }
        let mut ptr = vec![0.0f32; n_train * k];
        let mut pva = vec![0.0f32; n_val * k];
        for i in 0..n_train {
            let p = enc.project(&xtr_z[i * dim..(i + 1) * dim]);
            ptr[i * k..(i + 1) * k].copy_from_slice(&p);
        }
        for i in 0..n_val {
            let p = enc.project(&xva_z[i * dim..(i + 1) * dim]);
            pva[i * k..(i + 1) * k].copy_from_slice(&p);
        }
        let (a, lam, flat) = ridge_sweep(&ptr, &pva, k, &ytr, n_train, n_val, &validation_labels);
        let ev: Vec<String> = enc
            .eigenvalues()
            .iter()
            .map(|c| format!("{c:.4}"))
            .collect();
        println!(
            "  LDA rw={rw:>3} k={k}: val AUC {a:.4} at lambda={lam:<8} eig=[{}]{} ({:.1}s)",
            ev.join(", "),
            if flat { "  [flat across lambda]" } else { "" },
            t.elapsed().as_secs_f64()
        );
    }

    println!(
        "\nNOTE: n_val = {n_val} studies = {} positive-negative pairs, so AUC is quantised to \
         {:.4}. Any gap smaller than a few of those steps is not a ranking.",
        pos_pairs(&validation_labels),
        1.0 / pos_pairs(&validation_labels) as f64
    );
    println!("total {:.1}s", started.elapsed().as_secs_f64());
}

fn pos_pairs(labels: &[u8]) -> usize {
    let p = labels.iter().filter(|&&l| l == 1).count();
    p * (labels.len() - p)
}
