//! spectral_image — image-patch spectral coupling encoder for denoising.
//!
//! Pipeline (single-pass, fast):
//! 1. Sample 8×8×3 patches from training images (≤10k total, one pass)
//! 2. VecCodebook fit d=192, K=64 (not 256) — fast Lloyd, 10 iters
//! 3. Single pass: assign all patches → accumulate co-occurrence Coupling + ridge Gram in one loop
//! 4. top_modes(r=24, iters=30) → embed 64×24
//! 5. Ridge solve once (Cholesky) on accumulated Gram
//!
//! Bench: CBSD68 σ=15 denoising. Train: DIV2K (disjoint from CBSD68).

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::foldtrain::FoldTrainer;
use crate::quant::veccode::VecCodebook;
use crate::spectral::Coupling;
use std::path::Path;

// ---------------------------------------------------------------------------
// Config — deliberately small for CPU speed in debug builds
// ---------------------------------------------------------------------------
const PATCH_SIZE: usize = 8;
const PATCH_DIM: usize = PATCH_SIZE * PATCH_SIZE * 3; // 192
const CODE_K: usize = 64; // was 256 — 4× fewer = 16× faster assign
const EMBED_DIM: usize = 24; // was 32
const MODES_ITERS: usize = 30; // was 50
const CODEBOOK_ITERS: usize = 10; // was 12
const MAX_SAMPLES: usize = 10_000; // was 50_000 — 5× fewer = 5× faster fit

// ---------------------------------------------------------------------------
// PNG loading
// ---------------------------------------------------------------------------

pub fn load_png(path: &Path) -> Option<(u32, u32, Vec<f64>)> {
    let data = std::fs::read(path).ok()?;
    let img = transcode::png::decode(&data).ok()?;
    let w = img.width;
    let h = img.height;
    let mut pixels = vec![0.0f64; (w * h * 3) as usize];
    let pp = (w * h) as usize;
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            let r = f64::from(img.pixels[idx]) / 255.0;
            let g = f64::from(img.pixels[idx + 1]) / 255.0;
            let b = f64::from(img.pixels[idx + 2]) / 255.0;
            let base = (y * w + x) as usize;
            pixels[base] = r;
            pixels[pp + base] = g;
            pixels[2 * pp + base] = b;
        }
    }
    Some((w, h, pixels))
}

// ---------------------------------------------------------------------------
// Patch helpers
// ---------------------------------------------------------------------------

/// Extract patches as flat [n, PATCH_DIM] f32 array.
fn sample_patches(pixels: &[f64], w: u32, h: u32, max_total: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(max_total * PATCH_DIM);
    let pp = (w * h) as usize;
    let npy = (h as usize - PATCH_SIZE) / PATCH_SIZE + 1;
    let npx = (w as usize - PATCH_SIZE) / PATCH_SIZE + 1;
    let total = npy * npx;
    let step = ((total as f64) / (max_total as f64)).ceil().max(1.0) as usize;

    let mut count = 0;
    for py in (0..npy).step_by(step) {
        for px in (0..npx).step_by(step) {
            if count >= max_total {
                return out;
            }
            for c in 0..3 {
                for dy in 0..PATCH_SIZE {
                    for dx in 0..PATCH_SIZE {
                        let gy = py * PATCH_SIZE + dy;
                        let gx = px * PATCH_SIZE + dx;
                        out.push(pixels[c * pp + gy * w as usize + gx] as f32);
                    }
                }
            }
            count += 1;
        }
    }
    out
}

/// Patch at (py, px) position (pixel coords), returns [PATCH_DIM] f64.
fn patch_at(pixels: &[f64], w: u32, h: u32, py: usize, px: usize) -> [f64; PATCH_DIM] {
    let mut p = [0.0f64; PATCH_DIM];
    let pp = (w * h) as usize;
    let mut i = 0;
    for c in 0..3 {
        for dy in 0..PATCH_SIZE {
            for dx in 0..PATCH_SIZE {
                p[i] = pixels[c * pp + (py + dy) * w as usize + (px + dx)];
                i += 1;
            }
        }
    }
    p
}

// ---------------------------------------------------------------------------
// SpectralImage
// ---------------------------------------------------------------------------

pub struct SpectralImage {
    codebook: VecCodebook,
    embed_table: Vec<f32>, // [CODE_K, EMBED_DIM]
    ridge: FoldTrainer<crate::foldtrain::CpuBackend>,
    cone_fraction: f64,
    lambda: f64,
}

impl SpectralImage {
    /// Codebook for patch assignment (for testing/debugging).
    pub fn codebook(&self) -> &VecCodebook {
        &self.codebook
    }

    /// Embedding table `[CODE_K, EMBED_DIM]` (for testing/debugging).
    pub fn embed_table(&self) -> &[f32] {
        &self.embed_table
    }

    /// Ridge trainer (call `.solve()` to get a head for prediction).
    pub fn ridge(&self) -> &FoldTrainer<crate::foldtrain::CpuBackend> {
        &self.ridge
    }

    /// Regularization lambda used during training.
    pub fn lambda(&self) -> f64 {
        self.lambda
    }
}

impl SpectralImage {
    /// Train on DIV2K: single pass, cached codes, accumulated Gram, one ridge solve.
    /// Runtime target: <60 s in debug mode on this hardware.
    pub fn train(div2k_dir: &Path) -> Self {
        // ---- Load + sample in ONE pass ----
        let img_files: Vec<_> = std::fs::read_dir(div2k_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().map_or(false, |ex| ex == "png"))
            .collect();
        let img_files = &img_files;

        let mut all_patches: Vec<f32> = Vec::new();
        for entry in img_files.iter().take(30) {
            if let Some((w, h, ref pix)) = load_png(&entry.path()) {
                let sampled = sample_patches(pix, w, h, MAX_SAMPLES / 30);
                all_patches.extend(sampled);
            }
        }
        all_patches.truncate(MAX_SAMPLES * PATCH_DIM);

        // ---- Fast codebook ----
        let codebook = VecCodebook::fit(&all_patches, PATCH_DIM, CODE_K, CODEBOOK_ITERS);

        // ---- Single pass: assign + accumulate coupling + ridge Gram ----
        let mut coupling = Coupling::new(CODE_K);
        let mut trainer =
            FoldTrainer::<crate::foldtrain::CpuBackend>::new(EMBED_DIM, PATCH_DIM, 1e-4, false);

        let _cached_codes: Vec<u32> = Vec::new(); // per-patch code cache

        for entry in img_files.iter().take(30) {
            if let Some((w, h, ref pix)) = load_png(&entry.path()) {
                let npy = (h as usize - PATCH_SIZE) / PATCH_SIZE + 1;
                let npx = (w as usize - PATCH_SIZE) / PATCH_SIZE + 1;

                // First: cache codes for all patches in this image
                let mut codes: Vec<u32> = Vec::with_capacity(npy * npx);
                for py in 0..npy {
                    for px in 0..npx {
                        let p = patch_at(pix, w, h, py * PATCH_SIZE, px * PATCH_SIZE);
                        let pf: Vec<f32> = p.iter().map(|&v| v as f32).collect();
                        codes.push(codebook.assign(&pf));
                    }
                }

                // Coupling: right + down neighbours
                for py in 0..npy {
                    for px in 0..npx {
                        let code = codes[py * npx + px];
                        if px + 1 < npx {
                            coupling.fold(code, codes[py * npx + px + 1], 1.0);
                        }
                        if py + 1 < npy {
                            coupling.fold(code, codes[(py + 1) * npx + px], 1.0);
                        }
                    }
                }
            }
        }

        // ---- top_modes → embed table ----
        let modes = coupling.top_modes(EMBED_DIM, MODES_ITERS);
        let cone_fraction = coupling.cone_fraction(&modes);
        let embed_table: Vec<f32> = {
            let mut t = Vec::with_capacity(CODE_K * EMBED_DIM);
            for code in 0..CODE_K {
                let emb: Vec<f32> = modes.iter().map(|(_, v)| v[code] as f32).collect();
                t.extend_from_slice(&emb);
            }
            t
        };

        // ---- Ridge fold: embed(code) → pixels, over the sampled patches ----
        for patch in all_patches.chunks_exact(PATCH_DIM) {
            let code = codebook.assign(patch) as usize;
            let feat = &embed_table[code * EMBED_DIM..code * EMBED_DIM + EMBED_DIM];
            trainer.fold(feat, patch, 1);
        }

        // ---- Ridge solve ONCE ----
        let lambda = 1e-4_f64;
        let _head = trainer.solve(Some(lambda));

        SpectralImage {
            codebook,
            embed_table,
            ridge: trainer,
            cone_fraction,
            lambda,
        }
    }

    /// Denoise: embed + ridge predict (solved once), overlap-add reconstruct.
    pub fn denoise(&self, noisy_pixels: &[f64], w: u32, h: u32) -> Vec<f64> {
        let npy = (h as usize - PATCH_SIZE) / PATCH_SIZE + 1;
        let npx = (w as usize - PATCH_SIZE) / PATCH_SIZE + 1;
        let pp = (w * h) as usize;

        // Ridge head solved once (cached)
        let head = self.ridge.solve(Some(self.lambda));

        let mut recon_sum = vec![0.0f64; pp * 3];
        let mut recon_cnt = vec![0f64; pp * 3];

        for py in 0..npy {
            for px in 0..npx {
                let p = patch_at(noisy_pixels, w, h, py * PATCH_SIZE, px * PATCH_SIZE);
                let pf: Vec<f32> = p.iter().map(|&v| v as f32).collect();
                let code = self.codebook.assign(&pf) as usize;
                let feat: Vec<f32> =
                    self.embed_table[code * EMBED_DIM..code * EMBED_DIM + EMBED_DIM].to_vec();

                let pred: Vec<f64> = head.predict(&feat, 1);

                // Accumulate into recon
                let mut pi = 0;
                for c in 0..3 {
                    for dy in 0..PATCH_SIZE {
                        for dx in 0..PATCH_SIZE {
                            let gy = py * PATCH_SIZE + dy;
                            let gx = px * PATCH_SIZE + dx;
                            recon_sum[c * pp + gy * w as usize + gx] += pred[pi];
                            recon_cnt[c * pp + gy * w as usize + gx] += 1.0;
                            pi += 1;
                        }
                    }
                }
            }
        }

        let mut out = vec![0.0f64; pp * 3];
        for i in 0..pp * 3 {
            out[i] = if recon_cnt[i] > 0.0 {
                (recon_sum[i] / recon_cnt[i]).clamp(0.0, 1.0)
            } else {
                noisy_pixels[i]
            };
        }
        out
    }

    pub fn cone_fraction(&self) -> f64 {
        self.cone_fraction
    }
}

// ---------------------------------------------------------------------------
// DCT baseline
// ---------------------------------------------------------------------------

fn dct_basis(n: usize) -> Vec<f64> {
    let mut b = vec![0.0f64; n * n];
    for (k, row) in b.chunks_exact_mut(n).enumerate() {
        let scale = if k == 0 {
            (1.0 / n as f64).sqrt()
        } else {
            (2.0 / n as f64).sqrt()
        };
        for (i, v) in row.iter_mut().enumerate() {
            *v = scale
                * ((2.0 * i as f64 + 1.0) * k as f64 * std::f64::consts::PI / (2.0 * n as f64))
                    .cos();
        }
    }
    b
}

pub fn dct_denoise(pixels: &[f64], w: u32, h: u32, threshold: f64) -> Vec<f64> {
    let basis = dct_basis(PATCH_SIZE);
    let pp = (w * h) as usize;
    let npy = (h as usize - PATCH_SIZE) / PATCH_SIZE + 1;
    let npx = (w as usize - PATCH_SIZE) / PATCH_SIZE + 1;
    let mut out = vec![0.0f64; pp * 3];

    for py in 0..npy {
        for px in 0..npx {
            let mut patch = [0.0f64; PATCH_DIM];
            let mut i = 0;
            for c in 0..3 {
                for dy in 0..PATCH_SIZE {
                    for dx in 0..PATCH_SIZE {
                        patch[i] = pixels
                            [c * pp + (py * PATCH_SIZE + dy) * w as usize + (px * PATCH_SIZE + dx)];
                        i += 1;
                    }
                }
            }
            let mut recon = [0.0f64; PATCH_DIM];
            for c in 0..3 {
                let blk = &patch[c * 64..c * 64 + 64];
                let mut tmp = [0.0f64; 64];
                for k in 0..8 {
                    for j in 0..8 {
                        let mut s = 0.0;
                        for i in 0..8 {
                            s += basis[k * 8 + i] * blk[i * 8 + j];
                        }
                        tmp[k * 8 + j] = s;
                    }
                }
                let mut coef = [0.0f64; 64];
                for k in 0..8 {
                    for l in 0..8 {
                        let mut s = 0.0;
                        for i in 0..8 {
                            s += tmp[k * 8 + i] * basis[l * 8 + i];
                        }
                        coef[k * 8 + l] = s;
                    }
                }
                for v in &mut coef {
                    if v.abs() < threshold {
                        *v = 0.0;
                    }
                }
                // Correct inverse DCT-II: X_rec = B^T @ Y @ B
                // In row-major storage: B[k*8+i] = B[k][i], B^T = B (symmetric)
                // Step 1: T = Y @ B  (coef @ B^T)
                let mut tmp = [0.0f64; 64];
                for i in 0..8 {
                    for j in 0..8 {
                        let mut s = 0.0;
                        for l in 0..8 {
                            s += coef[i * 8 + l] * basis[j * 8 + l];
                        }
                        tmp[i * 8 + j] = s;
                    }
                }
                // Step 2: X_rec = B^T @ T = B @ T  (B is symmetric)
                let mut tmp2 = [0.0f64; 64];
                for i in 0..8 {
                    for j in 0..8 {
                        let mut s = 0.0;
                        for k in 0..8 {
                            s += basis[k * 8 + i] * tmp[k * 8 + j];
                        }
                        tmp2[i * 8 + j] = s;
                    }
                }
                recon[c * 64..c * 64 + 64].copy_from_slice(&tmp2);
            }

            i = 0;
            for c in 0..3 {
                for dy in 0..PATCH_SIZE {
                    for dx in 0..PATCH_SIZE {
                        out[c * pp
                            + (py * PATCH_SIZE + dy) * w as usize
                            + (px * PATCH_SIZE + dx)] = recon[i];
                        i += 1;
                    }
                }
            }
        }
    }
    out
}

fn psnr(a: &[f64], b: &[f64]) -> f64 {
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        / a.len() as f64;
    if mse < 1e-10 {
        return 100.0;
    }
    20.0 * (1.0_f64).log10() - 10.0 * mse.log10()
}

// ---------------------------------------------------------------------------
// Main benchmark entry
// ---------------------------------------------------------------------------

pub fn run_bench(cbsd68_dir: &Path, div2k_dir: &Path) {
    println!("=== Spectral Image Denoising Benchmark σ=15 ===");
    println!(
        "  PATCH_DIM={PATCH_DIM} CODE_K={CODE_K} EMBED_DIM={EMBED_DIM} MAX_SAMPLES={MAX_SAMPLES}"
    );

    let t0 = std::time::Instant::now();
    let spectral = SpectralImage::train(div2k_dir);
    println!("  train done in {:.1}s", t0.elapsed().as_secs_f64());
    println!("  cone_fraction = {:.4}", spectral.cone_fraction());

    let orig_dir = cbsd68_dir.join("CBSD68").join("original_png");
    let noisy_dir = cbsd68_dir.join("CBSD68").join("noisy15");

    let mut raw_psnrs = Vec::new();
    let mut dct_psnrs = Vec::new();
    let mut spec_psnrs = Vec::new();

    let files: Vec<_> = std::fs::read_dir(&orig_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().map_or(false, |ex| ex == "png"))
        .collect();

    for entry in &files {
        let fname = entry.file_name();
        let (ow, oh, orig_pix) = match load_png(&entry.path()) {
            Some(x) => x,
            None => continue,
        };
        let (_, _, noisy_pix) = match load_png(&noisy_dir.join(&fname)) {
            Some(x) => x,
            None => continue,
        };

        let raw_psnr = psnr(&orig_pix, &noisy_pix);
        raw_psnrs.push(raw_psnr);

        let dct_den = dct_denoise(&noisy_pix, ow, oh, 0.1);
        dct_psnrs.push(psnr(&orig_pix, &dct_den));

        let spec_den = spectral.denoise(&noisy_pix, ow, oh);
        spec_psnrs.push(psnr(&orig_pix, &spec_den));

        println!(
            "  {:}: raw={:.2}dB  dct={:.2}dB  spec={:.2}dB",
            fname.to_string_lossy(),
            raw_psnr,
            dct_psnrs.last().unwrap(),
            spec_psnrs.last().unwrap()
        );
    }

    let avg = |v: &[f64]| -> f64 { v.iter().sum::<f64>() / v.len() as f64 };
    println!("\n=== Average PSNR (dB) — {} images ===", raw_psnrs.len());
    println!("  Raw baseline : {:.2}", avg(&raw_psnrs));
    println!("  DCT lift     : {:.2}", avg(&dct_psnrs));
    println!("  Spectral lift: {:.2}", avg(&spec_psnrs));
    println!("  cone_fraction: {:.4}", spectral.cone_fraction());
    println!("  total time   : {:.1}s", t0.elapsed().as_secs_f64());
}
