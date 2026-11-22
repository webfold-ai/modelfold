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
    let (npy, npx) = patch_grid(w, h);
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

/// The patch grid of an image: the patches that fit entirely inside it.
///
/// An image smaller than one patch has no patch at all (`(0, 0)`), not a partial one: a patch
/// that reached past the edge would read outside the buffer.
fn patch_grid(w: u32, h: u32) -> (usize, usize) {
    let h = h as usize;
    let w = w as usize;
    let npy = if h < PATCH_SIZE {
        0
    } else {
        (h - PATCH_SIZE) / PATCH_SIZE + 1
    };
    let npx = if w < PATCH_SIZE {
        0
    } else {
        (w - PATCH_SIZE) / PATCH_SIZE + 1
    };
    (npy, npx)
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

/// A decoded image: width, height, and planar RGB in `[0.0, 1.0]` (R plane, then G, then B).
///
/// The planar layout is the one `load_png` produces and the one the patch reader expects, so a
/// decoded byte buffer and a decoded file are the same value.
pub type RgbImage = (u32, u32, Vec<f64>);

/// Decode PNG bytes into planar RGB. `None` when the bytes are not a PNG this decoder reads.
///
/// The limit is the decoder's own: a malformed or hostile PNG is refused, never partially read.
#[must_use]
pub fn decode_png_bytes(data: &[u8]) -> Option<RgbImage> {
    let img = transcode::png::decode(data).ok()?;
    let w = img.width;
    let h = img.height;
    let mut pixels = vec![0.0_f64; (w as usize * h as usize) * 3];
    let pp = w as usize * h as usize;
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) as usize) * 4;
            if idx + 2 >= img.pixels.len() {
                return None;
            }
            let base = (y as usize * w as usize) + x as usize;
            pixels[base] = f64::from(img.pixels[idx]) / 255.0;
            pixels[pp + base] = f64::from(img.pixels[idx + 1]) / 255.0;
            pixels[2 * pp + base] = f64::from(img.pixels[idx + 2]) / 255.0;
        }
    }
    Some((w, h, pixels))
}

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

    /// The number of coordinates one image embeds into.
    #[must_use]
    pub fn embed_dim(&self) -> usize {
        EMBED_DIM
    }

    /// The patch size the codebook was fitted on.
    #[must_use]
    pub fn patch_size(&self) -> usize {
        PATCH_SIZE
    }

    /// Fit the lift on a set of decoded images: one pass, no gradient.
    ///
    /// The codebook is a Lloyd fit over the sampled patches, the coupling folds the neighbour
    /// relations between the assigned codes, and the embedding table is the leading coupling
    /// modes - the same three moves [`SpectralImage::train`] uses on a directory, with the
    /// images handed in directly. `max_patches_per_image` bounds the patch sample per image,
    /// so the caller controls the cost of the fit.
    ///
    /// This is the entry point a decision workload needs: the lift is fitted on the corpus it
    /// will read, not on a dataset shipped with the crate.
    #[must_use]
    pub fn fit_from_images(images: &[RgbImage], max_patches_per_image: usize) -> Self {
        let mut all_patches: Vec<f32> = Vec::new();
        for (w, h, pix) in images {
            all_patches.extend(sample_patches(pix, *w, *h, max_patches_per_image));
        }
        all_patches.truncate(MAX_SAMPLES * PATCH_DIM);
        if all_patches.is_empty() {
            // No image to learn from: an empty codebook would panic the Lloyd fit, so the lift
            // is refused by returning a degenerate one whose embed is the zero vector.
            return SpectralImage {
                codebook: VecCodebook::fit(&[0.0_f32; PATCH_DIM], PATCH_DIM, 1, 1),
                embed_table: vec![0.0_f32; EMBED_DIM],
                ridge: FoldTrainer::<crate::foldtrain::CpuBackend>::new(
                    EMBED_DIM, PATCH_DIM, 1e-4, false,
                ),
                cone_fraction: 0.0,
                lambda: 1e-4,
            };
        }

        let codebook = VecCodebook::fit(&all_patches, PATCH_DIM, CODE_K, CODEBOOK_ITERS);

        let mut coupling = Coupling::new(CODE_K);
        for (w, h, pix) in images {
            let (npy, npx) = patch_grid(*w, *h);
            let mut codes: Vec<u32> = Vec::with_capacity(npy * npx);
            for py in 0..npy {
                for px in 0..npx {
                    let p = patch_at(pix, *w, *h, py * PATCH_SIZE, px * PATCH_SIZE);
                    let pf: Vec<f32> = p.iter().map(|&v| v as f32).collect();
                    codes.push(codebook.assign(&pf));
                }
            }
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

        let modes = coupling.top_modes(EMBED_DIM, MODES_ITERS);
        let cone_fraction = coupling.cone_fraction(&modes);
        let mut embed_table: Vec<f32> = Vec::with_capacity(CODE_K * EMBED_DIM);
        for code in 0..CODE_K {
            let emb: Vec<f32> = modes.iter().map(|(_, v)| v[code] as f32).collect();
            embed_table.extend_from_slice(&emb);
        }

        let mut trainer =
            FoldTrainer::<crate::foldtrain::CpuBackend>::new(EMBED_DIM, PATCH_DIM, 1e-4, false);
        for patch in all_patches.chunks_exact(PATCH_DIM) {
            let code = codebook.assign(patch) as usize;
            let feat = &embed_table[code * EMBED_DIM..code * EMBED_DIM + EMBED_DIM];
            trainer.fold(feat, patch, 1);
        }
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

    /// Embed one image into the lift's coordinates.
    ///
    /// Each patch is assigned to the codebook, and the assigned codes' mode vectors are
    /// averaged. The result is one fixed-length vector per image - the read of a decision
    /// workload, and the reason the lift can join a text basis in the same Gram.
    ///
    /// An image smaller than one patch has no patch to read; the zero vector is returned rather
    /// than a panic, so a caller sees a zero coordinate block instead of a crash.
    #[must_use]
    pub fn embed_image(&self, pixels: &[f64], w: u32, h: u32) -> Vec<f32> {
        let (npy, npx) = patch_grid(w, h);
        let mut acc = vec![0.0_f32; EMBED_DIM];
        let mut count = 0.0_f32;
        for py in 0..npy {
            for px in 0..npx {
                let p = patch_at(pixels, w, h, py * PATCH_SIZE, px * PATCH_SIZE);
                let pf: Vec<f32> = p.iter().map(|&v| v as f32).collect();
                let code = self.codebook.assign(&pf) as usize;
                let row = &self.embed_table[code * EMBED_DIM..code * EMBED_DIM + EMBED_DIM];
                for (slot, value) in acc.iter_mut().zip(row.iter()) {
                    *slot += *value;
                }
                count += 1.0;
            }
        }
        if count > 0.0 {
            for v in &mut acc {
                *v /= count;
            }
        }
        acc
    }

    /// The code assigned to every patch of an image, in raster order.
    #[must_use]
    pub fn patch_codes(&self, pixels: &[f64], w: u32, h: u32) -> Vec<u32> {
        let (npy, npx) = patch_grid(w, h);
        let mut codes = Vec::with_capacity(npy * npx);
        for py in 0..npy {
            for px in 0..npx {
                let p = patch_at(pixels, w, h, py * PATCH_SIZE, px * PATCH_SIZE);
                let pf: Vec<f32> = p.iter().map(|&v| v as f32).collect();
                codes.push(self.codebook.assign(&pf));
            }
        }
        codes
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

#[cfg(test)]
mod lift_tests {
    use super::{decode_png_bytes, RgbImage, SpectralImage, EMBED_DIM, PATCH_SIZE};

    /// A solid-colour image, planar RGB, `w * h` pixels per plane.
    fn solid(w: u32, h: u32, rgb: [f64; 3]) -> RgbImage {
        let px = (w as usize) * (h as usize);
        let mut pixels = vec![0.0_f64; px * 3];
        for i in 0..px {
            pixels[i] = rgb[0];
            pixels[px + i] = rgb[1];
            pixels[2 * px + i] = rgb[2];
        }
        (w, h, pixels)
    }

    fn corpus() -> Vec<RgbImage> {
        vec![
            solid(32, 32, [1.0, 0.0, 0.0]),
            solid(32, 32, [0.0, 1.0, 0.0]),
            solid(32, 32, [0.0, 0.0, 1.0]),
            solid(32, 32, [0.5, 0.5, 0.5]),
        ]
    }

    fn distance(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) - f64::from(*y))
            .map(|d| d * d)
            .sum::<f64>()
            .sqrt()
    }

    /// The lift reads the image: two different images do not land on the same vector.
    #[test]
    fn different_images_embed_differently() {
        let lift = SpectralImage::fit_from_images(&corpus(), 64);
        let red = lift.embed_image(&corpus()[0].2, 32, 32);
        let blue = lift.embed_image(&corpus()[2].2, 32, 32);
        assert_eq!(red.len(), EMBED_DIM);
        assert!(
            distance(&red, &blue) > 1e-6,
            "red and blue embedded to the same vector"
        );
    }

    /// The same image embeds to the same vector: the lift is a function, not a sample.
    #[test]
    fn the_same_image_embeds_identically() {
        let lift = SpectralImage::fit_from_images(&corpus(), 64);
        let (w, h, pix) = &corpus()[1];
        let a = lift.embed_image(pix, *w, *h);
        let b = lift.embed_image(pix, *w, *h);
        assert_eq!(a, b);
    }

    /// An image smaller than one patch has no patch to read: the zero vector, not a panic.
    #[test]
    fn an_image_below_one_patch_embeds_to_zero() {
        let lift = SpectralImage::fit_from_images(&corpus(), 64);
        let (w, h, pix) = solid(4, 4, [1.0, 1.0, 1.0]);
        let e = lift.embed_image(&pix, w, h);
        assert_eq!(e.len(), EMBED_DIM);
        assert!(e.iter().all(|v| *v == 0.0), "{e:?}");
    }

    /// The lift is fitted on the corpus it reads, and the codes it assigns are the codebook's.
    #[test]
    fn the_codebook_is_fitted_on_the_given_corpus() {
        let lift = SpectralImage::fit_from_images(&corpus(), 64);
        let (w, h, pix) = &corpus()[0];
        let codes = lift.patch_codes(pix, *w, *h);
        assert!(!codes.is_empty());
        assert!(codes.iter().all(|c| (*c as usize) < lift.codebook().k()));
        assert_eq!(lift.patch_size(), PATCH_SIZE);
    }

    /// A lift fitted on nothing is refused with a zero embed, not a panic.
    #[test]
    fn an_empty_corpus_is_refused_with_a_zero_embed() {
        let lift = SpectralImage::fit_from_images(&[], 64);
        let (w, h, pix) = solid(32, 32, [1.0, 0.0, 0.0]);
        assert!(lift.embed_image(&pix, w, h).iter().all(|v| *v == 0.0));
        assert_eq!(lift.cone_fraction(), 0.0);
    }

    // ---- a minimal PNG writer, so the decoder is tested against real bytes ----

    fn crc32(data: &[u8]) -> u32 {
        let mut table = [0_u32; 256];
        for (i, entry) in table.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            *entry = c;
        }
        let mut c = 0xFFFF_FFFF_u32;
        for b in data {
            c = table[((c ^ u32::from(*b)) & 0xFF) as usize] ^ (c >> 8);
        }
        c ^ 0xFFFF_FFFF
    }

    fn adler32(data: &[u8]) -> u32 {
        let mut a = 1_u32;
        let mut b = 0_u32;
        for byte in data {
            a = (a + u32::from(*byte)) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    /// A zlib stream of stored (uncompressed) deflate blocks.
    fn zlib_stored(raw: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        let mut i = 0;
        while i < raw.len() {
            let take = (raw.len() - i).min(65535);
            let last = if i + take >= raw.len() { 1_u8 } else { 0_u8 };
            out.push(last);
            out.extend_from_slice(&(take as u16).to_le_bytes());
            out.extend_from_slice(&(!(take as u16)).to_le_bytes());
            out.extend_from_slice(&raw[i..i + take]);
            i += take;
        }
        out.extend_from_slice(&adler32(raw).to_be_bytes());
        out
    }

    fn png_chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        let mut crc_input = kind.to_vec();
        crc_input.extend_from_slice(body);
        out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
        out
    }

    /// A `w * h` RGB PNG of one colour.
    fn solid_png(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let mut raw = Vec::with_capacity((h as usize) * (1 + 3 * w as usize));
        for _ in 0..h {
            raw.extend_from_slice(&[0_u8]); // filter: none
            for _ in 0..w {
                raw.extend_from_slice(&rgb);
            }
        }
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit, truecolour
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&png_chunk(b"IDAT", &zlib_stored(&raw)));
        png.extend_from_slice(&png_chunk(b"IEND", &[]));
        png
    }

    /// A real PNG decodes to planar RGB in `[0, 1]`.
    #[test]
    fn a_png_decodes_to_planar_rgb() {
        let png = solid_png(4, 3, [255, 0, 0]);
        let (w, h, pixels) = decode_png_bytes(&png).expect("decodes");
        assert_eq!((w, h), (4, 3));
        let px = (w * h) as usize;
        assert_eq!(pixels.len(), px * 3);
        assert!((pixels[0] - 1.0).abs() < 1e-9, "{}", pixels[0]);
        assert!(pixels[px].abs() < 1e-9, "{}", pixels[px]);
        assert!(pixels[2 * px].abs() < 1e-9, "{}", pixels[2 * px]);
    }

    /// Bytes that are not a PNG are refused, not partially read.
    #[test]
    fn a_non_png_is_refused() {
        assert!(decode_png_bytes(b"not a png at all").is_none());
        assert!(decode_png_bytes(&[]).is_none());
    }
}
