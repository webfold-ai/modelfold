//! Diagnostic: trace spectral_image denoiser pixel values end-to-end.

use std::path::PathBuf;

fn main() {
    let cbsd68 = PathBuf::from("/home/hermes/projects/research-repo/bench-data/denoise/CBSD68");
    let div2k = PathBuf::from("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");

    // Train spectral
    let t0 = std::time::Instant::now();
    let spectral = modelfold::spectral_image::SpectralImage::train(&div2k);
    eprintln!("Train time: {:.1}s", t0.elapsed().as_secs_f64());
    eprintln!("cone_fraction = {:.4}", spectral.cone_fraction());

    // Load ONE image
    let orig_path = cbsd68.join("CBSD68/original_png/0001.png");
    let noisy_path = cbsd68.join("CBSD68/noisy15/0001.png");

    let (ow, nh, orig_pix) = {
        let (w, h, px) = modelfold::spectral_image::load_png(&orig_path).unwrap();
        (w, h, px)
    };
    let (_, _, noisy_pix) = modelfold::spectral_image::load_png(&noisy_path).unwrap();

    eprintln!("ow={}, nh={}, orig_pix.len={}", ow, nh, orig_pix.len());
    eprintln!(
        "orig range: [{:.4}, {:.4}]",
        orig_pix.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
        orig_pix.iter().fold(-f64::INFINITY, |a, &b| a.max(b))
    );
    eprintln!(
        "noisy range: [{:.4}, {:.4}]",
        noisy_pix.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
        noisy_pix.iter().fold(-f64::INFINITY, |a, &b| a.max(b))
    );

    // Run DCT denoise
    let dct_den = modelfold::spectral_image::dct_denoise(&noisy_pix, ow, nh, 0.1);
    eprintln!(
        "dct_den range: [{:.4}, {:.4}]",
        dct_den.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
        dct_den.iter().fold(-f64::INFINITY, |a, &b| a.max(b))
    );

    // Run spectral denoise
    let spec_den = spectral.denoise(&noisy_pix, ow, nh);
    eprintln!(
        "spec_den range: [{:.4}, {:.4}]",
        spec_den.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
        spec_den.iter().fold(-f64::INFINITY, |a, &b| a.max(b))
    );

    // Also: run spectral on the ORIGINAL (clean) image
    // If the model is well-trained, spec(clean) should ≈ clean
    let spec_of_orig = spectral.denoise(&orig_pix, ow, nh);
    eprintln!(
        "spec_of_orig range: [{:.4}, {:.4}]",
        spec_of_orig.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
        spec_of_orig.iter().fold(-f64::INFINITY, |a, &b| a.max(b))
    );

    // MSE helper
    let mse = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            / a.len() as f64
    };

    eprintln!(
        "orig vs noisy MSE = {:.6}  PSNR = {:.2}",
        mse(&orig_pix, &noisy_pix),
        psnr(&orig_pix, &noisy_pix)
    );
    eprintln!(
        "orig vs dct MSE = {:.6}  PSNR = {:.2}",
        mse(&orig_pix, &dct_den),
        psnr(&orig_pix, &dct_den)
    );
    eprintln!(
        "orig vs spec MSE = {:.6}  PSNR = {:.2}",
        mse(&orig_pix, &spec_den),
        psnr(&orig_pix, &spec_den)
    );
    eprintln!(
        "orig vs spec_of_orig MSE = {:.6}  PSNR = {:.2}",
        mse(&orig_pix, &spec_of_orig),
        psnr(&orig_pix, &spec_of_orig)
    );
}

fn psnr(a: &[f64], b: &[f64]) -> f64 {
    let mse = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        / a.len() as f64;
    if mse < 1e-10 {
        return 100.0;
    }
    10.0 * (1.0_f64).log10() - 10.0 * mse.log10()
}
