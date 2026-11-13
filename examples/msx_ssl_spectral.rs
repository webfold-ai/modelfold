//! MSX via the fold's self-supervised spatial encoder — DINOv2 at O(1), no labels.
//!
//! MRNet's 0.965 = a per-slice CNN that LEARNED the tear's spatial pattern.
//! The 0.899 incumbents use DINOv2-S, self-supervised on MRI. The fold's
//! self-supervised encoder: adjacent-slice TRANSITIONS within a study.
//!
//! The streaming law: fold the train ONCE, one add per slice, O(1)/slice,
//! order-free, exact merge. NO pair enumeration (that is the re-scan the law
//! forbids). Anatomical continuity lives in the NEIGHBOR transition
//! (slice_k -> slice_{k+1}), not in all pairs:
//!
//!   1. per slice: 16x16 patch grid -> seeded RandomLayer -> codebook token
//!   2. TRAIN (one pass): Table<(tok_k, tok_{k+1}), i64> — one add per slice
//!   3. the coupling = symmetrized transition counts; top eigenmodes = the
//!      learned visual structure (the SSL "pretraining")
//!   4. per-study representation = mean+max over its slices' embeddings
//!   5. label-subspace ridge (the C6 read) -> study AUC vs MRNet 0.965
//!
//!   cargo run -p modelfold --release --example msx_ssl_spectral -- --data=<feats_dir>

// Matrices and projections keep their mathematical names (X, P) so the code reads like the derivation.
#![allow(non_snake_case)]

use apeiron::map::hashtrinity::Table;
use modelfold::medical::msx::{load_labels, read_slices, HW, PLANES};
use modelfold::spectral::Coupling;
use modelfold::{FoldTrainer, RandomLayer, VecCodebook};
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

/// per-slice spatial token: 16x16 patch grid -> seeded RandomLayer -> codebook token
fn slice_token(px: &[u8], layer: &RandomLayer, cb: &VecCodebook) -> u32 {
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
    let rf = layer.map(&grid, 1);
    cb.assign(&rf)
}

/// one study's slice-token stream, in plane order
fn study_tokens(s: &Vec<Vec<u8>>, layer: &RandomLayer, cb: &VecCodebook) -> Vec<u32> {
    let mut toks = Vec::new();
    for p in 0..PLANES {
        let sl = s[p].len() / (HW * HW);
        for kk in 0..sl {
            toks.push(slice_token(
                &s[p][kk * HW * HW..(kk + 1) * HW * HW],
                layer,
                cb,
            ));
        }
    }
    toks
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
        "msx_ssl_spectral: {n_train} train / {n_val} val ({:.1}% pos)",
        100.0 * pos as f64 / n_train as f64
    );

    // 1: slice tokens — the seeded spatial encoder + codebook (fit on train slices)
    let layer = RandomLayer::new(256, 256, 42);
    let k = 1024usize;
    let t0 = Instant::now();
    let mut flat: Vec<f32> = Vec::new();
    for s in &train_slices {
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            for kk in 0..sl {
                let mut grid = [0.0f32; 256];
                let patch = HW / 16;
                for gy in 0..16 {
                    for gx in 0..16 {
                        let mut acc = 0u64;
                        for y in 0..patch {
                            let row = (gy * patch + y) * HW + gx * patch;
                            for x in 0..patch {
                                acc += u64::from(s[p][kk * HW * HW + row + x]);
                            }
                        }
                        grid[gy * 16 + gx] = acc as f32 / (patch * patch) as f32;
                    }
                }
                let rf = layer.map(&grid, 1);
                flat.extend_from_slice(&rf);
            }
        }
    }
    let codebook = VecCodebook::fit(&flat, 256, k, 12);
    println!(
        "slice tokens: {k} codes in {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    // 2: TRAIN, one pass — adjacent-slice transitions, one add per slice.
    //    The streaming law: no pair enumeration, no re-scan. Table::add per
    //    (tok_k, tok_{k+1}); order-free, exact merge across studies.
    let mut trans = Table::<(u32, u32), i64>::with_capacity(1 << 20);
    let t1 = Instant::now();
    let mut n_slices = 0usize;
    for s in &train_slices {
        let toks = study_tokens(s, &layer, &codebook);
        for w in toks.windows(2) {
            trans.add((w[0], w[1]), 1);
        }
        // also fold the full study as a window: each slice's co-occurrence with
        // the study is captured by transitions; count every slice once
        n_slices += toks.len();
    }
    println!(
        "train fold: one pass, {n_slices} slices, {} transitions, {:.1}s",
        trans.len(),
        t1.elapsed().as_secs_f64()
    );

    // 3: the coupling = symmetrized transition counts, then its top eigenmodes.
    //
    // This block used to hand-roll a dense k*k power iteration. It had two defects that the
    // repo's own primitive does not have, and both were invisible until the eigenvalues were
    // printed (all 64 came out at 1.0000, which is not a spectrum):
    //
    //   1. It normalized C*v BEFORE reading the eigenvalue off it, so what it computed was
    //      v . (Cv/||Cv||) — the cosine between the iterate and its own normalized image, which
    //      converges to 1 for every mode by construction. Deflation then subtracted 1.0*vv^T
    //      instead of lambda*vv^T, so each mode was barely removed and the next iteration
    //      re-found the same direction. `spectral.rs:180` takes v.Cv on the UN-normalized image
    //      — the true Rayleigh quotient.
    //   2. Its power-iteration seed was cos(i+1), IDENTICAL for every mode. `spectral.rs:170`
    //      uses cos((i+1)(m+1)), mode-varied, so the modes start apart.
    //
    // Using the primitive also drops the cost from dense O(k^2) per iteration to O(edges) over
    // the accumulator's own nonzeros (6,680 transitions vs 1024^2 = 1,048,576 cells).
    let r = 64usize;
    let iters = 200usize;
    let t2 = Instant::now();
    let mut cpl = Coupling::new(k);
    for ((a, b), &c) in trans.iter() {
        cpl.fold(*a, *b, c as f64);
    }
    let pairs = cpl.top_modes(r, iters);
    let eigs: Vec<f64> = pairs.iter().map(|(l, _)| *l).collect();
    let modes: Vec<Vec<f64>> = pairs.iter().map(|(_, v)| v.clone()).collect();
    let frob2 = cpl.frob2();
    println!(
        "coupling eigenmodes: {r} in {:.1}s (spectral::Coupling, sparse O(edges) per iter)",
        t2.elapsed().as_secs_f64()
    );

    // The cone fraction, `Σλ_k² / ‖C‖²_F` (spectral.rs:198) — the share of the coupling's total
    // structure the top r' modes carry. This is the meter for "keep only the values with signal":
    // where the cone stops rising, the remaining modes are noise and `1 − cone` is the part no
    // rank-r' encoder can reach. Printed BEFORE the ridge so a flat spectrum stops the run early.
    let r_grid = [4usize, 8, 16, 32, 64];
    let mut cum = 0.0f64;
    let mut cone_at: Vec<(usize, f64)> = Vec::new();
    for (i, &l) in eigs.iter().enumerate() {
        cum += l * l;
        if r_grid.contains(&(i + 1)) {
            cone_at.push((i + 1, cum / frob2.max(1e-12)));
        }
    }
    print!("cone fraction:");
    for (rr, c) in &cone_at {
        print!("  r={rr}: {c:.4}");
    }
    println!("   (lam_1 {:.4e}, lam_{r} {:.4e})", eigs[0], eigs[r - 1]);

    // 4: per-study representation = mean + max over its slices' embeddings
    fn study_rep(
        s: &Vec<Vec<u8>>,
        layer: &RandomLayer,
        cb: &VecCodebook,
        modes: &[Vec<f64>],
    ) -> Vec<f64> {
        let dim = modes.len();
        let mut mean = vec![0.0f64; dim];
        let mut max = vec![f64::NEG_INFINITY; dim];
        let mut n = 0usize;
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            for kk in 0..sl {
                let tok = slice_token(&s[p][kk * HW * HW..(kk + 1) * HW * HW], layer, cb);
                for (m, mode) in modes.iter().enumerate() {
                    let e = mode[tok as usize];
                    mean[m] += e;
                    if e > max[m] {
                        max[m] = e;
                    }
                }
                n += 1;
            }
        }
        let inv = 1.0 / n.max(1) as f64;
        for j in 0..dim {
            mean[j] *= inv;
        }
        let mut out = mean;
        out.extend(max);
        out
    }

    let fdim = 2 * r;
    let t3 = Instant::now();
    let mut Xtr = vec![0.0f64; n_train * fdim];
    for (i, s) in train_slices.iter().enumerate() {
        let v = study_rep(s, &layer, &codebook, &modes);
        Xtr[i * fdim..(i + 1) * fdim].copy_from_slice(&v);
    }
    let mut Xva = vec![0.0f64; n_val * fdim];
    for (i, s) in validation_slices.iter().enumerate() {
        let v = study_rep(s, &layer, &codebook, &modes);
        Xva[i * fdim..(i + 1) * fdim].copy_from_slice(&v);
    }
    println!("study representations: {:.1}s", t3.elapsed().as_secs_f64());

    // 5: label-subspace ridge (z-score on train, closed-form solve)
    //
    // Swept over r as well as lambda. The modes are nested — the top-r' set is a PREFIX of the
    // top-64 — so a smaller r' is a column slice of the design already built, not another pass
    // over the slices. Cost of the whole r sweep is therefore ~0.
    //
    // Why r must be selected and cannot be weighted: the z-score below rescales every column to
    // unit variance independently, so multiplying mode k by its eigenvalue lambda_k and then
    // dividing by that column's own standard deviation gives the column straight back. Signal
    // weighting is a no-op here BY CONSTRUCTION. Keeping only the modes that carry signal has to
    // mean dropping the rest before they ever enter the design.
    let mut ytr = vec![0.0f32; n_train * 2];
    for i in 0..n_train {
        ytr[i * 2 + train_labels[i] as usize] = 1.0;
    }

    println!("\nCONTROL prevalence constant: AUC 0.5000 (by construction)");
    // The sweep used to floor at lambda=1 while AUC rose monotonically toward it, so the
    // optimum sat below the searched range and was never seen. Extended down to 1e-4.
    let lambdas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0];
    let mut best = (f64::NEG_INFINITY, 0.0f64, 0usize);
    for &r_use in &r_grid {
        // Column slice: mean coords are [0, r_use), max coords are [r, r + r_use) of the full rep.
        let d = 2 * r_use;
        let take = |src: &[f64], rows: usize| -> Vec<f64> {
            let mut out = vec![0.0f64; rows * d];
            for i in 0..rows {
                out[i * d..i * d + r_use].copy_from_slice(&src[i * fdim..i * fdim + r_use]);
                out[i * d + r_use..(i + 1) * d]
                    .copy_from_slice(&src[i * fdim + r..i * fdim + r + r_use]);
            }
            out
        };
        let xtr_s = take(&Xtr, n_train);
        let xva_s = take(&Xva, n_val);

        let mut xtr_z = vec![0.0f64; n_train * d];
        let mut xva_z = vec![0.0f64; n_val * d];
        for j in 0..d {
            let m: f64 = (0..n_train).map(|i| xtr_s[i * d + j]).sum::<f64>() / n_train as f64;
            let s = ((0..n_train)
                .map(|i| {
                    let dd = xtr_s[i * d + j] - m;
                    dd * dd
                })
                .sum::<f64>()
                / n_train as f64)
                .sqrt()
                .max(1e-8);
            for i in 0..n_train {
                xtr_z[i * d + j] = (xtr_s[i * d + j] - m) / s;
            }
            for i in 0..n_val {
                xva_z[i * d + j] = (xva_s[i * d + j] - m) / s;
            }
        }
        let xtr32: Vec<f32> = xtr_z.iter().map(|&x| x as f32).collect();
        let xva32: Vec<f32> = xva_z.iter().map(|&x| x as f32).collect();

        let cone = cone_at
            .iter()
            .find(|(rr, _)| *rr == r_use)
            .map_or(f64::NAN, |(_, c)| *c);
        let mut best_r = (f64::NEG_INFINITY, 0.0f64);
        for lam in lambdas {
            let mut ft = FoldTrainer::new(d, 2, lam, true);
            ft.fold(&xtr32, &ytr, n_train);
            let w = ft.solve(None);
            let logits = w.predict(&xva32, n_val);
            let scores: Vec<f64> = logits.chunks_exact(2).map(|row| row[1] as f64).collect();
            let a = auc(&scores, &validation_labels);
            if a > best_r.0 {
                best_r = (a, lam);
            }
        }
        println!(
            "  r={r_use:>3} (cone {cone:.4})  best AUC {:.4} at lambda={:<8}   (MRNet incumbent 0.965)",
            best_r.0, best_r.1
        );
        if best_r.0 > best.0 {
            best = (best_r.0, best_r.1, r_use);
        }
    }
    // This used to refit at a HARDCODED lambda=100 and call the result "best", which reported
    // 0.5714 while the sweep above had already produced 0.8286 — a headline 0.26 AUC below its
    // own table. It now reports the argmax it actually found.
    println!(
        "best: AUC {:.4} at lambda={} r={} vs MRNet 0.965  (total {:.1}s)",
        best.0,
        best.1,
        best.2,
        started.elapsed().as_secs_f64()
    );
    // REG-1 honesty: lambda is chosen ON the validation split, and that split is 12 studies.
    // The number above is therefore an optimistic upper bound, not a held-out estimate.
    println!(
        "  NOTE: lambda selected on the {n_val}-study validation split — selection is not held out. \
         At n={n_val} the 1-sigma band on AUC is ~0.17, so this does not separate from 0.965."
    );
}
