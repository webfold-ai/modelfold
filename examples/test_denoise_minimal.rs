//! Minimal test: denoise a single image, print pixel stats.
use modelfold::spectral_image::{load_png, SpectralImage};
use std::path::Path;

fn psnr(a: &[f64], b: &[f64]) -> f64 {
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        / a.len() as f64;
    if mse == 0.0 {
        999.0
    } else {
        20.0 * 1.0_f64.log10() - 10.0 * mse.log10()
    }
}

fn main() {
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let cbsd68 = Path::new("/home/hermes/projects/research-repo/bench-data/denoise/CBSD68");

    let spectral = SpectralImage::train(div2k);

    // Image 0001.png
    let orig_path = cbsd68.join("CBSD68/original_png/0001.png");
    let noisy_path = cbsd68.join("CBSD68/noisy15/0001.png");

    let (w, h, orig) = load_png(&orig_path).unwrap();
    let (_, _, noisy) = load_png(&noisy_path).unwrap();
    let _pp = (w * h) as usize;

    let denoised = spectral.denoise(&noisy, w, h);

    let raw_psnr = psnr(&orig, &noisy);
    let spec_psnr = psnr(&orig, &denoised);

    // Stats on denoised output
    let d_min = denoised.iter().cloned().fold(f64::INFINITY, f64::min);
    let d_max = denoised.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let d_mean = denoised.iter().sum::<f64>() / denoised.len() as f64;

    // Stats on original
    let o_min = orig.iter().cloned().fold(f64::INFINITY, f64::min);
    let o_max = orig.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let o_mean = orig.iter().sum::<f64>() / orig.len() as f64;

    println!(
        "orig:  min={:.4} max={:.4} mean={:.4}",
        o_min, o_max, o_mean
    );
    println!(
        "noisy: min={:.4} max={:.4}",
        noisy.iter().cloned().fold(f64::INFINITY, f64::min),
        noisy.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    );
    println!(
        "deno:  min={:.4} max={:.4} mean={:.4}",
        d_min, d_max, d_mean
    );
    println!(
        "{}: raw={:.2}dB  spec={:.2}dB",
        "0001.png", raw_psnr, spec_psnr
    );

    // Check first 10 pixels
    println!("\nFirst 10 orig vs noisy vs denoised:");
    for i in 0..10 {
        println!(
            "  i={}: orig={:.4} noisy={:.4} deno={:.4}",
            i, orig[i], noisy[i], denoised[i]
        );
    }
}
