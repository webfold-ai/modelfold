//! Minimal ridge identity test: train ridge (identity map) and verify reconstruction.
//! Runs entirely in-process without depending on pub(crate) functions.

use std::path::PathBuf;

// Replicate key constants
const PATCH_DIM: usize = 8 * 8 * 3; // 192
const EMBED_DIM: usize = 24;

fn main() {
    let cbsd68 = PathBuf::from("/home/hermes/projects/research-repo/bench-data/denoise/CBSD68");
    let orig_path = cbsd68.join("CBSD68/original_png/0001.png");
    let noisy_path = cbsd68.join("CBSD68/noisy15/0001.png");

    let (ow, oh, orig_pix) = modelfold::spectral_image::load_png(&orig_path).unwrap();
    let (_, _, noisy_pix) = modelfold::spectral_image::load_png(&noisy_path).unwrap();

    eprintln!("Image {}x{}, {} pixels", ow, oh, orig_pix.len());

    // Take ONE patch from center
    let py0 = (oh as usize / 2) & !7; // align to 8
    let px0 = (ow as usize / 2) & !7;
    let patch: Vec<f32> = {
        let mut p = Vec::with_capacity(PATCH_DIM);
        for c in 0..3 {
            for dy in 0..8 {
                for dx in 0..8 {
                    let gy = py0 + dy;
                    let gx = px0 + dx;
                    let val: f64 = orig_pix[c * (ow * oh) as usize + gy * ow as usize + gx];
                    p.push(val as f32);
                }
            }
        }
        p
    };

    eprintln!(
        "Patch mean: {:.4}",
        patch.iter().map(|&v| v as f64).sum::<f64>() / PATCH_DIM as f64
    );
    eprintln!(
        "Patch range: [{:.4}, {:.4}]",
        patch
            .iter()
            .map(|&v| v as f64)
            .fold(f64::INFINITY, |a, b| a.min(b)),
        patch
            .iter()
            .map(|&v| v as f64)
            .fold(-f64::INFINITY, |a, b| a.max(b))
    );

    // Train ridge: identity map (embed_dim → patch_dim) where embed = patch
    let mut trainer =
        modelfold::FoldTrainer::<modelfold::CpuBackend>::new(EMBED_DIM, PATCH_DIM, 1e-4, false);

    // Create 100 synthetic "embeddings" that are just the patch pixels (identity mapping)
    // This tests: if embed = patch, does ridge learn identity?
    let n_train = 100;
    let mut trainer_for_id =
        modelfold::FoldTrainer::<modelfold::CpuBackend>::new(PATCH_DIM, PATCH_DIM, 1e-4, false);
    for i in 0..n_train {
        // Each sample: x = patch + tiny noise, y = patch (clean target)
        let x: Vec<f32> = patch
            .iter()
            .map(|&v| {
                let noise = ((i as f32 * 17.3).sin() * 0.01);
                v + noise
            })
            .collect();
        trainer_for_id.fold(&x, &patch, 1);
    }
    let head_id = trainer_for_id.solve(Some(1e-4));

    // Predict with identity
    let pred_id: Vec<f64> = head_id.predict(&patch, 1);
    let mse_id: f64 = patch
        .iter()
        .zip(pred_id.iter())
        .map(|(x, y)| (f64::from(*x) - y).powi(2))
        .sum::<f64>()
        / PATCH_DIM as f64;
    eprintln!(
        "\nIdentity ridge (PATCH_DIM→PATCH_DIM, {} samples): MSE = {:.8}",
        n_train, mse_id
    );

    // Now: real test — embed = spectral embedding, does ridge learn patch reconstruction?
    // We need the full SpectralImage pipeline for this
    let div2k = PathBuf::from("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let spectral = modelfold::spectral_image::SpectralImage::train(&div2k);

    // Get the embedding for the patch's code
    let codebook = spectral.codebook();
    let code = codebook.assign(&patch) as usize;

    // Get embedding
    let embed: Vec<f32> = spectral
        .embed_table()
        .get(code * EMBED_DIM..code * EMBED_DIM + EMBED_DIM)
        .unwrap()
        .to_vec();

    eprintln!(
        "\nPatch code = {}, embed norms = {:.4}",
        code,
        embed
            .iter()
            .map(|&v| (v as f64).powi(2))
            .sum::<f64>()
            .sqrt()
    );

    // Predict patch from embedding
    let head = spectral.ridge().solve(Some(spectral.lambda()));
    let pred: Vec<f64> = head.predict(&embed, 1);

    let mse: f64 = patch
        .iter()
        .zip(pred.iter())
        .map(|(x, y)| (f64::from(*x) - y).powi(2))
        .sum::<f64>()
        / PATCH_DIM as f64;
    eprintln!("Ridge prediction MSE = {:.8}", mse);

    let patch_mean: f64 = patch.iter().map(|&v| f64::from(v)).sum::<f64>() / PATCH_DIM as f64;
    let pred_mean: f64 = pred.iter().sum::<f64>() / PATCH_DIM as f64;
    eprintln!(
        "Patch mean = {:.4}, pred mean = {:.4}",
        patch_mean, pred_mean
    );

    // What does ridge head learn if we give it the embedding as both x and y?
    eprintln!("\n--- Testing ridge with embed→embed (self-supervised on spectral embeddings) ---");
    let mut trainer_embed =
        modelfold::FoldTrainer::<modelfold::CpuBackend>::new(EMBED_DIM, EMBED_DIM, 1e-4, false);
    for i in 0..200 {
        let noise = ((i as f32 * 17.3).sin() * 0.05) as f32;
        let noisy_embed: Vec<f32> = embed.iter().map(|&v| v + noise).collect();
        trainer_embed.fold(&noisy_embed, &embed, 1);
    }
    let head_embed = trainer_embed.solve(Some(1e-4));
    let recon_embed: Vec<f64> = head_embed.predict(&embed, 1);
    let mse_embed: f64 = embed
        .iter()
        .zip(recon_embed.iter())
        .map(|(x, y)| (f64::from(*x) - y).powi(2))
        .sum::<f64>()
        / EMBED_DIM as f64;
    eprintln!("embed→embed ridge MSE = {:.8}", mse_embed);
}
