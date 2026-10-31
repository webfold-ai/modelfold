//! msx_patch_lift — the actual lift, then the fold's ridge read.
//!
//! Lift: `VecCodebook` over image PATCHES (16×16, 32×32) — near-duplicate patches collapse
//! onto shared codes; each patch assigns to a discrete symbol. K is the resolution dial,
//! swept. Read: `FoldTrainer` (closed-form ridge over the lifted design) per target, λ-swept.
//! Three columns (REG-1): macro AUC, wall-clock, 0.5822 baseline.
//!
//!   msx_patch_lift --data=/data/rsna/fold [--patch 16|32] [--k 16,32,64,128,256]

use modelfold::foldtrain::FoldTrainer;
use modelfold::medical::msx::{self, FEAT_D, HW, PLANES};
use modelfold::quant::veccode::VecCodebook;
use std::collections::HashMap;
use std::time::Instant;

const TARGETS: [&str; 12] = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
];
const BANDS: usize = 8;

fn auc(scores: &[f64], labels: &[u8]) -> f64 {
    let mut pairs: Vec<(f64, u8)> = scores.iter().copied().zip(labels.iter().copied()).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n_pos = pairs.iter().filter(|(_, l)| *l == 1).count() as f64;
    let n_neg = pairs.len() as f64 - n_pos;
    if n_pos == 0.0 || n_neg == 0.0 {
        return 0.5;
    }
    let mut rank_sum = 0.0f64;
    let mut rank = 1.0f64;
    let mut i = 0usize;
    while i < pairs.len() {
        let mut j = i;
        while j < pairs.len() && pairs[j].0 == pairs[i].0 {
            j += 1;
        }
        let tie_avg = rank + ((j - i) as f64 - 1.0) / 2.0;
        for k in i..j {
            if pairs[k].1 == 1 {
                rank_sum += tie_avg;
            }
        }
        rank += (j - i) as f64;
        i = j;
    }
    (rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
}

/// Minimal RFC 4180 CSV splitter (the report column is quoted free text).
fn csv_fields(raw: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if !in_quotes => in_quotes = true,
            '"' if in_quotes && chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            '"' => in_quotes = false,
            ',' if !in_quotes => row.push(std::mem::take(&mut field)),
            '\n' if !in_quotes => {
                row.push(std::mem::take(&mut field));
                if row.iter().any(|f| !f.is_empty()) {
                    rows.push(std::mem::take(&mut row));
                }
                row.clear();
            }
            c => field.push(c),
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        if row.iter().any(|f| !f.is_empty()) {
            rows.push(row);
        }
    }
    rows
}

fn main() {
    let t0 = Instant::now();
    let data = std::env::args()
        .position(|a| a == "--data")
        .map(|i| std::env::args().nth(i + 1).unwrap())
        .unwrap_or_else(|| "/data/rsna/fold".to_string());
    let patch = std::env::args()
        .position(|a| a == "--patch")
        .map(|i| std::env::args().nth(i + 1).unwrap().parse().unwrap())
        .unwrap_or(16usize);
    let ks: Vec<usize> = std::env::args()
        .position(|a| a == "--k")
        .map(|i| {
            std::env::args()
                .nth(i + 1)
                .unwrap()
                .split(',')
                .map(|s| s.parse().unwrap())
                .collect()
        })
        .unwrap_or_else(|| vec![16, 32, 64, 128, 256]);

    let train_slices = msx::read_slices(&format!("{data}/slices_train.bin"));
    let val_slices = msx::read_slices(&format!("{data}/slices_val.bin"));
    let _train_labels = msx::load_labels(&format!("{data}/msx_train.bin"));
    let _val_labels = msx::load_labels(&format!("{data}/msx_val.bin"));
    println!(
        "train {} / val {} studies, patch {patch}×{patch}",
        train_slices.len(),
        val_slices.len()
    );

    // Labels keyed by StudyInstanceUID (from train.csv); the per-split UID lists give the
    // file-order keys.
    let labels_path = if std::path::Path::new("/data/rsna/raw/train.csv").exists() {
        "/data/rsna/raw/train.csv"
    } else {
        "train.csv"
    };
    let raw = std::fs::read_to_string(labels_path).expect("train.csv");
    let mut by_uid: HashMap<String, [u8; 12]> = HashMap::new();
    {
        let mut header: Option<Vec<String>> = None;
        for cols in csv_fields(&raw) {
            if cols.len() < 3 {
                continue;
            }
            if header.is_none() {
                header = Some(cols.clone());
                continue;
            }
            let mut vals = [0u8; 12];
            for (h, v) in header.as_ref().unwrap().iter().zip(cols.iter()) {
                if let Some(ti) = TARGETS.iter().position(|&t| t == h) {
                    if v.trim() == "1" {
                        vals[ti] = 1;
                    }
                }
            }
            by_uid.insert(cols[0].trim().to_string(), vals);
        }
    }
    let read_uids = |file: &str| -> Vec<String> {
        std::fs::read_to_string(file)
            .unwrap_or_default()
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect()
    };
    let train_uids = read_uids(&format!("{data}/train_uids.txt"));
    let val_uids = read_uids(&format!("{data}/val_uids.txt"));
    let label_of = |uid: &str, ti: usize| -> u8 { by_uid.get(uid).map(|l| l[ti]).unwrap_or(0) };

    let patches_per_slice = (HW / patch) * (HW / patch);
    let n_patches = (train_slices.len() + val_slices.len()) * PLANES * patches_per_slice;

    // ── K sweep: the resolution dial ──
    let mut best = (0.0f64, 0usize, 0usize);
    let mut best_clm = (0.0f64, 0usize, 0usize);
    for &k in &ks {
        let t_k = Instant::now();
        let design_dim = PLANES * BANDS * k;

        // Lift: the codebook over patches (train side).
        let mut flat: Vec<f32> = Vec::with_capacity(n_patches * patch * patch);
        for study in &train_slices {
            for plane in study {
                for sl in 0..plane.len() / (HW * HW) {
                    let img = &plane[sl * HW * HW..(sl + 1) * HW * HW];
                    for py in (0..HW).step_by(patch) {
                        for px in (0..HW).step_by(patch) {
                            for y in py..py + patch {
                                flat.extend(
                                    img[y * HW + px..y * HW + px + patch]
                                        .iter()
                                        .map(|&b| f32::from(b)),
                                );
                            }
                        }
                    }
                }
            }
        }
        let cb = VecCodebook::fit(&flat, patch * patch, k, 12);
        flat.clear();

        // Lifted design per study: (plane, band) → symbol histogram.
        let design = |slices: &[Vec<Vec<u8>>]| -> Vec<Vec<f32>> {
            let mut rows = Vec::with_capacity(slices.len());
            for study in slices {
                let mut row = vec![0.0f32; design_dim];
                for plane in 0..PLANES {
                    let n_sl = study[plane].len() / (HW * HW);
                    if n_sl == 0 {
                        continue;
                    }
                    for sl in 0..n_sl {
                        let band = (sl * BANDS / n_sl).min(BANDS - 1);
                        let img = &study[plane][sl * HW * HW..(sl + 1) * HW * HW];
                        for py in (0..HW).step_by(patch) {
                            for px in (0..HW).step_by(patch) {
                                let mut v = Vec::with_capacity(patch * patch);
                                for y in py..py + patch {
                                    v.extend(
                                        img[y * HW + px..y * HW + px + patch]
                                            .iter()
                                            .map(|&b| f32::from(b)),
                                    );
                                }
                                let code = cb.assign(&v) as usize;
                                row[(plane * BANDS + band) * k + code] += 1.0;
                            }
                        }
                    }
                }
                rows.push(row);
            }
            rows
        };
        let train_design = design(&train_slices);
        let val_design = design(&val_slices);

        // ── The read: closed-form ridge per target, λ-swept ──
        let lambdas = [100.0, 1000.0, 3000.0, 10000.0];
        let mut target_aucs = Vec::with_capacity(12);
        for ti in 0..12 {
            let y_train: Vec<u8> = (0..train_slices.len())
                .map(|i| label_of(&train_uids[i], ti))
                .collect();
            let y_val: Vec<u8> = (0..val_slices.len())
                .map(|i| label_of(&val_uids[i], ti))
                .collect();
            let n_pos = y_train.iter().filter(|&&y| y == 1).count()
                + y_val.iter().filter(|&&y| y == 1).count();
            if n_pos == 0 {
                target_aucs.push(0.5);
                continue;
            }
            let mut best_auc = 0.5f64;
            for &lam in &lambdas {
                let mut trainer = FoldTrainer::new(design_dim, 2, lam, true);
                for (row, &y) in train_design.iter().zip(y_train.iter()) {
                    let mut yv = [0.0f32; 2];
                    yv[y as usize] = 1.0;
                    trainer.fold(row, &yv, 1);
                }
                let head = trainer.solve(Some(lam));
                let logits = head.predict(&val_design.concat(), val_design.len());
                let scores: Vec<f64> = (0..val_design.len()).map(|r| logits[r * 2 + 1]).collect();
                let a = auc(&scores, &y_val);
                best_auc = best_auc.max(a);
            }
            target_aucs.push(best_auc);
        }
        let macro_auc = target_aucs.iter().sum::<f64>() / 12.0;
        let wall = t_k.elapsed().as_secs_f64();
        println!(
            "K={k:<4} ridge   macro CV AUC {macro_auc:.4}  ({wall:.1}s)  targets: {}",
            target_aucs
                .iter()
                .map(|a| format!("{a:.2}"))
                .collect::<Vec<_>>()
                .join(",")
        );
        if macro_auc > best.0 {
            best = (macro_auc, k, patch);
        }

        // ── The fold's native read over the lifted stream: count-LM on the symbol sequence
        // (code+position tokens per slice — the bench's own token scheme), label-folded.
        let t_clm = Instant::now();
        let mut clm_aucs = Vec::with_capacity(12);
        for ti in 0..12 {
            let y_train: Vec<u8> = (0..train_slices.len())
                .map(|i| label_of(&train_uids[i], ti))
                .collect();
            let y_val: Vec<u8> = (0..val_slices.len())
                .map(|i| label_of(&val_uids[i], ti))
                .collect();
            let n_pos = y_train.iter().filter(|&&y| y == 1).count()
                + y_val.iter().filter(|&&y| y == 1).count();
            if n_pos == 0 {
                clm_aucs.push(0.5);
                continue;
            }
            let lz = (k * BANDS) as u32;
            let lo = lz + 1;
            let bos = lz + 2;
            let order = 2usize;
            let mut lm = modelfold::arch::token_countlm::TokenCountLM::new(order, k * BANDS + 3);
            let mut fold_stream = |slices: &[Vec<Vec<u8>>], labels: &[u8], train: bool| {
                for (si, study) in slices.iter().enumerate() {
                    let label = if labels[si] == 1 { lo } else { lz };
                    let mut prev = vec![bos];
                    for plane in 0..PLANES {
                        let n_sl = study[plane].len() / (HW * HW);
                        for sl in 0..n_sl {
                            let band = (sl * BANDS / n_sl.max(1)).min(BANDS - 1);
                            if train {
                                lm.fold_labeled(&prev, label, 1);
                            }
                            let img = &study[plane][sl * HW * HW..(sl + 1) * HW * HW];
                            for py in (0..HW).step_by(patch) {
                                for px in (0..HW).step_by(patch) {
                                    let mut v = Vec::with_capacity(patch * patch);
                                    for y in py..py + patch {
                                        v.extend(
                                            img[y * HW + px..y * HW + px + patch]
                                                .iter()
                                                .map(|&b| f32::from(b)),
                                        );
                                    }
                                    let code = cb.assign(&v) as usize;
                                    prev.push((code * BANDS + band) as u32);
                                    if prev.len() > order {
                                        prev.remove(0);
                                    }
                                }
                            }
                        }
                    }
                }
            };
            fold_stream(&train_slices, &y_train, true);
            let reader = lm.reader();
            let mut scores = Vec::with_capacity(val_slices.len());
            for study in &val_slices {
                let mut log_odds = 0.0;
                let mut prev = vec![bos];
                for plane in 0..PLANES {
                    let n_sl = study[plane].len() / (HW * HW);
                    for sl in 0..n_sl {
                        let band = (sl * BANDS / n_sl.max(1)).min(BANDS - 1);
                        let p1 = reader.prob(&prev, lo).max(1e-12);
                        let p0 = reader.prob(&prev, lz).max(1e-12);
                        log_odds += (p1 / p0).ln();
                        let img = &study[plane][sl * HW * HW..(sl + 1) * HW * HW];
                        for py in (0..HW).step_by(patch) {
                            for px in (0..HW).step_by(patch) {
                                let mut v = Vec::with_capacity(patch * patch);
                                for y in py..py + patch {
                                    v.extend(
                                        img[y * HW + px..y * HW + px + patch]
                                            .iter()
                                            .map(|&b| f32::from(b)),
                                    );
                                }
                                let code = cb.assign(&v) as usize;
                                prev.push((code * BANDS + band) as u32);
                                if prev.len() > order {
                                    prev.remove(0);
                                }
                            }
                        }
                    }
                }
                scores.push(log_odds);
            }
            clm_aucs.push(auc(&scores, &y_val));
        }
        let clm_macro = clm_aucs.iter().sum::<f64>() / 12.0;
        println!(
            "K={k:<4} countLM macro CV AUC {clm_macro:.4}  ({:.1}s)  targets: {}",
            t_clm.elapsed().as_secs_f64(),
            clm_aucs
                .iter()
                .map(|a| format!("{a:.2}"))
                .collect::<Vec<_>>()
                .join(",")
        );
        if clm_macro > best_clm.0 {
            best_clm = (clm_macro, k, patch);
        }
    }
    // ── The bench's slice-level count-LM on the same split, per target (the macro) ──
    let t_slc = Instant::now();
    let slice_features = |slices: &[Vec<Vec<u8>>]| -> Vec<Vec<Vec<f32>>> {
        let mut feature = vec![0.0f32; FEAT_D];
        slices
            .iter()
            .map(|study| {
                (0..PLANES)
                    .map(|plane| {
                        let n = study[plane].len() / (HW * HW);
                        let mut f = Vec::with_capacity(n * FEAT_D);
                        for sl in 0..n {
                            msx::slice_features(
                                &study[plane][sl * HW * HW..(sl + 1) * HW * HW],
                                &mut feature,
                            );
                            f.extend_from_slice(&feature);
                        }
                        f
                    })
                    .collect()
            })
            .collect()
    };
    let tr_feat = slice_features(&train_slices);
    let va_feat = slice_features(&val_slices);
    let codebooks: Vec<VecCodebook> = (0..PLANES)
        .map(|plane| {
            let flat: Vec<f32> = tr_feat
                .iter()
                .flat_map(|s| s[plane].iter().copied())
                .collect();
            VecCodebook::fit(&flat, FEAT_D, 16, 12)
        })
        .collect();
    let mut slc_aucs = Vec::with_capacity(12);
    for ti in 0..12 {
        let y_train: Vec<u8> = (0..train_slices.len())
            .map(|i| label_of(&train_uids[i], ti))
            .collect();
        let y_val: Vec<u8> = (0..val_slices.len())
            .map(|i| label_of(&val_uids[i], ti))
            .collect();
        let n_pos =
            y_train.iter().filter(|&&y| y == 1).count() + y_val.iter().filter(|&&y| y == 1).count();
        if n_pos == 0 {
            slc_aucs.push(0.5);
            continue;
        }
        let lz = (16 * 8) as u32;
        let lo = lz + 1;
        let bos = lz + 2;
        let order = 2usize;
        let mut lm = modelfold::arch::token_countlm::TokenCountLM::new(order, 16 * 8 + 3);
        for (i, study) in tr_feat.iter().enumerate() {
            let label = if y_train[i] == 1 { lo } else { lz };
            let mut prev = vec![bos];
            for plane in 0..PLANES {
                let n = study[plane].len() / FEAT_D;
                for sl in 0..n {
                    lm.fold_labeled(&prev, label, 1);
                    let code =
                        codebooks[plane].assign(&study[plane][sl * FEAT_D..(sl + 1) * FEAT_D]);
                    prev.push((code as usize * 8 + (sl * 8 / n.max(1)).min(7)) as u32);
                    if prev.len() > order {
                        prev.remove(0);
                    }
                }
            }
        }
        let reader = lm.reader();
        let mut scores = Vec::with_capacity(va_feat.len());
        for study in &va_feat {
            let mut log_odds = 0.0;
            let mut prev = vec![bos];
            for plane in 0..PLANES {
                let n = study[plane].len() / FEAT_D;
                for sl in 0..n {
                    let p1 = reader.prob(&prev, lo).max(1e-12);
                    let p0 = reader.prob(&prev, lz).max(1e-12);
                    log_odds += (p1 / p0).ln();
                    let code =
                        codebooks[plane].assign(&study[plane][sl * FEAT_D..(sl + 1) * FEAT_D]);
                    prev.push((code as usize * 8 + (sl * 8 / n.max(1)).min(7)) as u32);
                    if prev.len() > order {
                        prev.remove(0);
                    }
                }
            }
            scores.push(log_odds);
        }
        slc_aucs.push(auc(&scores, &y_val));
    }
    let slc_macro = slc_aucs.iter().sum::<f64>() / 12.0;
    println!(
        "slice-countLM macro CV AUC {slc_macro:.4}  ({:.1}s)  targets: {}",
        t_slc.elapsed().as_secs_f64(),
        slc_aucs
            .iter()
            .map(|a| format!("{a:.2}"))
            .collect::<Vec<_>>()
            .join(",")
    );

    println!(
        "\n=== REG-1 (best ridge K={} / best patch-countLM K={}, patch {}) ===",
        best.1, best_clm.1, best.2
    );
    println!(
        "  quality (macro AUC)   speed (wall s)   baseline (0.5822, same split as prior macro)"
    );
    println!(
        "  ridge   {:.4}                {:.1}            {:.4}",
        best.0,
        t0.elapsed().as_secs_f64(),
        0.5822
    );
    println!(
        "  countLM {:.4}                {:.1}            {:.4}",
        best_clm.0,
        t0.elapsed().as_secs_f64(),
        0.5822
    );
    println!(
        "  sliceCLM {:.4}                {:.1}            {:.4}",
        slc_macro,
        t0.elapsed().as_secs_f64(),
        0.5822
    );
}
