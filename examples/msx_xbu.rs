//! MSX as x = B/U with MULTI-SCALE LLOYD SUBSPACES.
//!
//! The seed is NOT one fixed grid. It is a pyramid of Lloyd codebooks at
//! scales {1,2,4,8,16,32}: every region (any size, any position) resampled to
//! each scale's grid -> that scale's code -> one-hot. The per-scale codes
//! concatenate into ONE fixed-d feature vector f.
//!
//! Fold: every sub-slice at every scale contributes ONE rank-1 update to the
//! flat (B,U) ledger: U = Σ f f^T + λI, B = Σ f y. O(1) memory, O(1) per
//! sub-slice, independent of image size, slice count, or detail.
//!
//! Read: per-sub-slice logit W·f, max-pool across all scales (the MRNet shape
//! generalized to the multi-scale pyramid). One pass + one solve, no gradient.

use modelfold::medical::msx::{load_labels, read_slices, HW, PLANES};
use modelfold::VecCodebook;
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

const SCALES: [usize; 6] = [1, 2, 4, 8, 16, 32];
const K_PER_SCALE: [usize; 6] = [8, 16, 32, 64, 128, 256];

/// resample ANY region to a g x g grid (mean of each sub-block)
fn region_grid(
    px: &[u8],
    plane_w: usize,
    y0: usize,
    x0: usize,
    h: usize,
    w: usize,
    g: usize,
) -> Vec<f32> {
    let mut grid = vec![0.0f32; g * g];
    for gy in 0..g {
        for gx in 0..g {
            let ys = y0 + gy * h / g;
            let ye = y0 + (gy + 1) * h / g;
            let xs = x0 + gx * w / g;
            let xe = x0 + (gx + 1) * w / g;
            let (mut acc, mut cnt) = (0u64, 0u64);
            let mut yy = ys;
            while yy < ye {
                let mut xx = xs;
                while xx < xe {
                    acc += u64::from(px[yy * plane_w + xx]);
                    cnt += 1;
                    xx += 1;
                }
                yy += 1;
            }
            grid[gy * g + gx] = acc as f32 / cnt.max(1) as f32;
        }
    }
    grid
}

/// the multi-scale seed: concatenated one-hot codes across the Lloyd pyramid
fn region_rep(
    px: &[u8],
    plane_w: usize,
    y0: usize,
    x0: usize,
    h: usize,
    w: usize,
    codebooks: &[VecCodebook],
    d: usize,
    offsets: &[usize],
) -> Vec<f32> {
    let mut f = vec![0.0f32; d];
    for (si, &g) in SCALES.iter().enumerate() {
        let grid = region_grid(px, plane_w, y0, x0, h, w, g);
        let code = codebooks[si].assign(&grid);
        f[offsets[si] + code as usize] = 1.0;
    }
    f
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
        "msx_xbu multi-scale Lloyd: {n_train} train / {n_val} val ({:.1}% pos)",
        100.0 * pos as f64 / n_train as f64
    );

    // total feature dim = Σ K_per_scale
    let mut offsets = vec![0usize; SCALES.len()];
    let mut d = 0usize;
    for si in 0..SCALES.len() {
        offsets[si] = d;
        d += K_PER_SCALE[si];
    }
    println!("feature dim: {d} (Lloyd pyramid, one-hot codes across scales {SCALES:?})");

    // fit one Lloyd codebook per scale on FULL-PLANE train grids (the seed)
    let t0 = Instant::now();
    let mut codebooks: Vec<VecCodebook> = Vec::new();
    for (si, &g) in SCALES.iter().enumerate() {
        let mut flat: Vec<f32> = Vec::new();
        let mut n_region = 0usize;
        for s in &train_slices {
            for p in 0..PLANES {
                let sl = s[p].len() / (HW * HW);
                for kk in 0..sl {
                    let px = &s[p][kk * HW * HW..(kk + 1) * HW * HW];
                    flat.extend(region_grid(px, HW, 0, 0, HW, HW, g));
                    n_region += 1;
                }
            }
        }
        let cb = VecCodebook::fit(&flat, g * g, K_PER_SCALE[si], 12);
        codebooks.push(cb);
        println!(
            "  scale {g}x{g}: {n_region} regions -> {} codes",
            K_PER_SCALE[si]
        );
    }
    println!("codebook fit: {:.1}s", t0.elapsed().as_secs_f64());

    // THE FOLD: one pass, one rank-1 update per (sub-slice, scale) pair, flat ledger
    let t1 = Instant::now();
    let mut u = vec![0.0f64; d * d];
    let mut b = vec![0.0f64; d];
    let mut n_sub = 0usize;
    for (si, s) in train_slices.iter().enumerate() {
        let y = train_labels[si] as f64;
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            for kk in 0..sl {
                let px = &s[p][kk * HW * HW..(kk + 1) * HW * HW];
                // sub-slices: full, halves, quarters
                let regions = [
                    (0, 0, HW, HW),
                    (0, 0, HW / 2, HW),
                    (HW / 2, 0, HW / 2, HW),
                    (0, 0, HW / 2, HW / 2),
                    (0, HW / 2, HW / 2, HW / 2),
                    (HW / 2, 0, HW / 2, HW / 2),
                    (HW / 2, HW / 2, HW / 2, HW / 2),
                ];
                for &(y0, x0, h, w) in regions.iter() {
                    let f = region_rep(px, HW, y0, x0, h, w, &codebooks, d, &offsets);
                    for i in 0..d {
                        let fi = f[i] as f64;
                        b[i] += fi * y;
                        for j in 0..d {
                            u[i * d + j] += fi * f[j] as f64;
                        }
                    }
                    n_sub += 1;
                }
            }
        }
    }
    for i in 0..d {
        u[i * d + i] += 1000.0;
    }
    println!(
        "fold: {n_sub} (sub-slice x scale) updates, one pass, {:.1}s (flat {d}x{d} ledger)",
        t1.elapsed().as_secs_f64()
    );

    // x = B/U: Gauss-Seidel solve
    let t2 = Instant::now();
    let mut w = vec![0.0f64; d];
    for _ in 0..200 {
        let mut r = b.clone();
        for a in 0..d {
            for c in 0..d {
                r[a] -= u[a * d + c] * w[c];
            }
        }
        let mut wnew = w.clone();
        for a in 0..d {
            let dd = u[a * d + a].max(1e-12);
            wnew[a] += r[a] / dd;
        }
        let delta: f64 = wnew.iter().zip(&w).map(|(a, b)| (a - b).abs()).sum();
        w = wnew;
        if delta < 1e-10 {
            break;
        }
    }
    println!("solve: x = B/U in {:.1}s", t2.elapsed().as_secs_f64());

    // READ: per-(sub-slice, scale) logit W·f, max-pool over all scales and slices
    fn study_score(
        s: &Vec<Vec<u8>>,
        codebooks: &[VecCodebook],
        d: usize,
        offsets: &[usize],
        w: &[f64],
    ) -> f64 {
        let mut best = f64::NEG_INFINITY;
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            for kk in 0..sl {
                let px = &s[p][kk * HW * HW..(kk + 1) * HW * HW];
                let regions = [
                    (0, 0, HW, HW),
                    (0, 0, HW / 2, HW),
                    (HW / 2, 0, HW / 2, HW),
                    (0, 0, HW / 2, HW / 2),
                    (0, HW / 2, HW / 2, HW / 2),
                    (HW / 2, 0, HW / 2, HW / 2),
                    (HW / 2, HW / 2, HW / 2, HW / 2),
                ];
                for &(y0, x0, h, wd) in regions.iter() {
                    let f = region_rep(px, HW, y0, x0, h, wd, codebooks, d, offsets);
                    let logit: f64 = f.iter().zip(w).map(|(a, b)| *a as f64 * b).sum();
                    if logit > best {
                        best = logit;
                    }
                }
            }
        }
        best
    }
    let t3 = Instant::now();
    let mut tr_scores = Vec::with_capacity(n_train);
    for s in &train_slices {
        tr_scores.push(study_score(s, &codebooks, d, &offsets, &w));
    }
    let mut va_scores = Vec::with_capacity(n_val);
    for s in &validation_slices {
        va_scores.push(study_score(s, &codebooks, d, &offsets, &w));
    }
    println!(
        "read: max-pool over all scales, {:.1}s",
        t3.elapsed().as_secs_f64()
    );

    println!("\nCONTROL prevalence constant: AUC 0.5000 (by construction)");
    println!("  x = B/U multi-scale Lloyd max-pool:  train AUC {:.4}  val AUC {:.4}   (MRNet incumbent 0.965)",
        auc(&tr_scores, &train_labels), auc(&va_scores, &validation_labels));
    println!(
        "best: val AUC {:.4} vs MRNet 0.965  (total {:.1}s)",
        auc(&va_scores, &validation_labels),
        started.elapsed().as_secs_f64()
    );
}
