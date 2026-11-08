//! MSX via the Carry — the flat O(1) streaming fold over the whole study volume.
//!
//! The same mechanism measured on DNA (`crate::arch::foldlm::Carry`: fixed H·dk·V state, O(1)
//! per token, no KV cache, infinite context, unmoving memory) applied to knee-MRI:
//!
//!   1. per slice -> 10 hand features (`modelfold::medical::msx::slice_features`)
//!   2. Lloyd codebook over slice features -> ONE token id per slice
//!   3. Carry scan over each study's slice-token stream (the whole volume, flat
//!      state, no KV) -> per-study terminal read
//!   4. closed-form ridge on the read -> study-level AUC
//!
//! No attention budgets. No per-budget sweep. No stack. One model.
//!
//!   cargo run -p modelfold --release --example msx_carry -- --data=<feats_dir>

// Matrices and projections keep their mathematical names (X, P) so the code reads like the derivation.
#![allow(non_snake_case)]

use modelfold::arch::foldlm::core::Carry;
use modelfold::medical::msx::{load_labels, read_slices, slice_features, FEAT_D, HW, PLANES};
use modelfold::{FoldTrainer, RandomLayer, VecCodebook};
use std::time::Instant;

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
        "msx_carry: {n_train} train / {n_val} val ({:.1}% pos)",
        100.0 * pos as f64 / n_train as f64
    );

    // 1+2: per-slice features -> seeded random encoder -> Lloyd codebook (fit on TRAIN only) -> token
    fn encode_study(s: &[Vec<u8>], layer: &RandomLayer, cb: &VecCodebook, out: &mut Vec<u32>) {
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            for si in 0..sl {
                let mut f = [0f32; FEAT_D];
                slice_features(&s[p][si * HW * HW..(si + 1) * HW * HW], &mut f);
                let rf = layer.map(&f, 1);
                out.push(cb.assign(&rf));
            }
        }
    }
    let t0 = Instant::now();
    let mut flat_train: Vec<[f32; FEAT_D]> = Vec::new();
    let mut train_counts = vec![0usize; n_train];
    for (si, s) in train_slices.iter().enumerate() {
        let mut n = 0usize;
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            for kk in 0..sl {
                let mut f = [0f32; FEAT_D];
                slice_features(&s[p][kk * HW * HW..(kk + 1) * HW * HW], &mut f);
                flat_train.push(f);
                n += 1;
            }
        }
        train_counts[si] = n;
    }
    let k = 256usize;
    // the seeded encoder: RandomLayer (263-d hand features -> 256-d random features),
    // then the codebook over the random-feature space -> one slice token per slice
    let layer = RandomLayer::new(FEAT_D, 256, 42);
    let flat_f32: Vec<f32> = flat_train.iter().flatten().copied().collect();
    let rand_feats = layer.map(&flat_f32, flat_train.len());
    let codebook = VecCodebook::fit(&rand_feats, 256, k, 12);
    println!(
        "seeded encoder + codebook: {k} slice tokens from {} slices, {:.1}s",
        flat_train.len(),
        t0.elapsed().as_secs_f64()
    );
    let mut train_toks: Vec<Vec<u32>> = Vec::with_capacity(n_train);
    for s in &train_slices {
        let mut t = Vec::new();
        encode_study(s, &layer, &codebook, &mut t);
        train_toks.push(t);
    }
    let mut val_toks: Vec<Vec<u32>> = Vec::with_capacity(n_val);
    for s in &validation_slices {
        let mut t = Vec::new();
        encode_study(s, &layer, &codebook, &mut t);
        val_toks.push(t);
    }

    // 3: the Carry — one fixed-state scan per study over its slice-token stream.
    //    State = H heads x dk x V floats. Independent of volume length. No KV.
    let v = k;
    let de = 64usize;
    let dk = 64usize;
    let gammas = vec![0.9f32, 0.98, 0.995];
    let carry = Carry::new(v, de, dk, gammas, 0.9, 1.6, 7);
    let heads = carry.read_dim() / v;

    fn study_read(carry: &Carry, toks: &[u32], v: usize, heads: usize) -> Vec<f32> {
        // scan the study; the LAST emit is the terminal read (the whole-volume state)
        let mut last = vec![0f32; heads * v];
        let ids: Vec<usize> = toks.iter().map(|&t| t as usize).collect();
        carry.scan(&ids, |_, read| last.copy_from_slice(read));
        last
    }

    // terminal read -> features: mean-pool over heads (the read is [heads, v] per position)
    fn pool(read: &[f32], heads: usize, v: usize) -> Vec<f32> {
        let mut out = vec![0f32; v];
        for h in 0..heads {
            for j in 0..v {
                out[j] += read[h * v + j];
            }
        }
        let inv = 1.0 / heads as f32;
        for x in out.iter_mut() {
            *x *= inv;
        }
        out
    }

    let mut Xtr = vec![0f32; n_train * v];
    let t1 = Instant::now();
    for (i, toks) in train_toks.iter().enumerate() {
        let r = study_read(&carry, toks, v, heads);
        let p = pool(&r, heads, v);
        Xtr[i * v..(i + 1) * v].copy_from_slice(&p);
    }
    let mut Xva = vec![0f32; n_val * v];
    for (i, toks) in val_toks.iter().enumerate() {
        let r = study_read(&carry, toks, v, heads);
        let p = pool(&r, heads, v);
        Xva[i * v..(i + 1) * v].copy_from_slice(&p);
    }
    println!(
        "carry scan: {:.1}s (flat H·dk·V = {} floats/study, no KV)",
        t1.elapsed().as_secs_f64(),
        heads * dk * v
    );

    // 4: closed-form ridge on the pooled terminal reads, z-scored on TRAIN only
    fn zscore_split(tr: &mut [f32], n_tr: usize, va: &mut [f32], d: usize) {
        for j in 0..d {
            let mut m = 0.0f64;
            for i in 0..n_tr {
                m += tr[i * d + j] as f64;
            }
            m /= n_tr as f64;
            let mut s = 0.0f64;
            for i in 0..n_tr {
                let dd = tr[i * d + j] as f64 - m;
                s += dd * dd;
            }
            s = (s / n_tr as f64).sqrt().max(1e-8);
            for i in 0..n_tr {
                tr[i * d + j] = ((tr[i * d + j] as f64 - m) / s) as f32;
            }
            for i in 0..va.len() / d {
                va[i * d + j] = ((va[i * d + j] as f64 - m) / s) as f32;
            }
        }
    }
    let mut ytr = vec![0f32; n_train * 2];
    for i in 0..n_train {
        ytr[i * 2 + train_labels[i] as usize] = 1.0;
    }
    zscore_split(&mut Xtr, n_train, &mut Xva, v);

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

    println!("\nCONTROL prevalence constant: AUC 0.5000 (by construction)");
    for lam in [1.0, 10.0, 100.0, 1000.0, 10000.0] {
        let mut ft = FoldTrainer::new(v, 2, lam, true);
        ft.fold(&Xtr, &ytr, n_train);
        let w = ft.solve(None);
        let logits = w.predict(&Xva, n_val);
        let scores: Vec<f64> = logits.chunks_exact(2).map(|row| row[1] as f64).collect();
        println!(
            "  Carry+ridge lambda={lam:>8.0}  AUC {:.4}   (MRNet ACL incumbent 0.965)",
            auc(&scores, &validation_labels)
        );
    }
    let mut ft = FoldTrainer::new(v, 2, 100.0, true);
    ft.fold(&Xtr, &ytr, n_train);
    let w = ft.solve(None);
    let logits = w.predict(&Xva, n_val);
    let scores: Vec<f64> = logits.chunks_exact(2).map(|row| row[1] as f64).collect();
    let best = auc(&scores, &validation_labels);
    println!(
        "best: AUC {best:.4} vs MRNet 0.965  (total {:.1}s)",
        started.elapsed().as_secs_f64()
    );
}
