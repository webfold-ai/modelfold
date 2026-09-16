//! Verify ridge prediction for code 34 (most-used in test).
use modelfold::spectral_image::{load_png, SpectralImage};
use std::path::Path;

fn main() {
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let cbsd68 = Path::new("/home/hermes/projects/research-repo/bench-data/denoise/CBSD68");

    let spectral = SpectralImage::train(div2k);
    let head = spectral.ridge().solve(Some(spectral.lambda()));

    // Check code 34: most used in test (train_count=8)
    let code = 34;
    let train_count = spectral.code_counts()[code];
    let is_sparse = train_count < 50;
    println!(
        "Code {}: train_count={}, is_sparse={}",
        code, train_count, is_sparse
    );

    // Ridge prediction
    let feat: Vec<f32> = spectral.embed_table()[code * 24..code * 24 + 24].to_vec();
    let pred: Vec<f64> = head.predict(&feat, 1);
    let pred_mean = pred.iter().sum::<f64>() / 192.0;
    println!("Ridge pred: mean={:.4}, first5={:.4}", pred_mean, pred_mean); // wrong print
    println!("Ridge pred[0..5]: {:?}", &pred[..5]);

    // Mean patch
    let cmp = &spectral.code_mean_patches()[code];
    let cmp_mean = cmp.iter().sum::<f64>() / 192.0;
    println!(
        "code_mean_patch: mean={:.4}, first5={:.4}",
        cmp_mean,
        cmp.iter().take(5).sum::<f64>() / 5.0
    );

    // Also check: what are the train patches' actual means?
    println!("\nTrain code counts (first 10 codes):");
    for c in 0..10 {
        println!(
            "  code {:2}: count={:3} embed_mean={:.4}",
            c,
            spectral.code_counts()[c],
            spectral.embed_table()[c * 24..c * 24 + 24]
                .iter()
                .map(|x| *x as f64)
                .sum::<f64>()
                / 24.0
        );
    }

    // Now: what does the actual denoise function compute for a patch from image 0001?
    // Replicate the test loop for the first patch
    let (_, _, noisy) = load_png(&cbsd68.join("CBSD68/noisy15/0001.png")).unwrap();
    let (w, h, _) = load_png(&cbsd68.join("CBSD68/original_png/0001.png")).unwrap();
    let pp = (w * h) as usize;

    // Extract first patch
    let mut p = [0.0f64; 192];
    let mut i = 0;
    for c in 0..3 {
        for dy in 0..8 {
            for dx in 0..8 {
                p[i] = noisy[c * pp + dy * w as usize + dx];
                i += 1;
            }
        }
    }
    let pf: Vec<f32> = p.iter().map(|&v| v as f32).collect();
    let assigned_code = spectral.codebook.assign(&pf) as usize;
    println!("\nFirst patch assigned code: {}", assigned_code);

    // What prediction does this code give?
    let assigned_feat: Vec<f32> =
        spectral.embed_table()[assigned_code * 24..assigned_code * 24 + 24].to_vec();
    let assigned_pred: Vec<f64> = head.predict(&assigned_feat, 1);
    println!(
        "Assigned pred mean: {:.4}",
        assigned_pred.iter().sum::<f64>() / 192.0
    );

    // What does the actual denoise return?
    let denoised = spectral.denoise(&noisy, w, h);
    println!("Denoised[0] (first R pixel): {:.4}", denoised[0]);
    println!("Denoised[pp] (first G pixel): {:.4}", denoised[pp]);
    println!("Denoised[2*pp] (first B pixel): {:.4}", denoised[2 * pp]);
}
