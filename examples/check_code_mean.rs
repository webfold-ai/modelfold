//! Check code_mean_patch values for the most-used test codes.
use modelfold::spectral_image::SpectralImage;
use std::path::Path;

fn main() {
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let spectral = SpectralImage::train(div2k);

    let check_codes = [34, 44, 16, 37, 14, 9, 43, 17, 13, 53, 0, 1, 2, 31, 63];
    println!("code: count, mean_patch_mean, mean_patch_std, max_abs");
    for &c in &check_codes {
        let cmp = &spectral.code_mean_patches()[c];
        if cmp.is_empty() {
            println!(
                "code {:2}: EMPTY (train_count={})",
                c,
                spectral.code_counts()[c]
            );
        } else {
            let mean = cmp.iter().sum::<f64>() / cmp.len() as f64;
            let variance: f64 =
                cmp.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / cmp.len() as f64;
            let std = variance.sqrt();
            let max_abs = cmp.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            println!(
                "code {:2}: count={:3} patch_mean={:.4} patch_std={:.4} max_abs={:.4}",
                c,
                spectral.code_counts()[c],
                mean,
                std,
                max_abs
            );
        }
    }
}
