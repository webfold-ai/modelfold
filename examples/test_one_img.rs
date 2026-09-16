use std::path::Path;

fn main() {
    let cbsd68 =
        std::path::PathBuf::from("/home/hermes/projects/research-repo/bench-data/denoise/CBSD68");
    let div2k_path =
        std::path::PathBuf::from("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");

    let t0 = std::time::Instant::now();
    let spectral = modelfold::spectral_image::SpectralImage::train(Path::new(&div2k_path));
    println!("train done in {:.1}s", t0.elapsed().as_secs_f64());
    println!("cone_fraction = {:.4}", spectral.cone_fraction());

    let orig_dir = cbsd68.join("CBSD68").join("original_png");
    let noisy_dir = cbsd68.join("CBSD68").join("noisy15");

    // Load first image
    let entry = std::fs::read_dir(&orig_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().map_or(false, |ex| ex == "png"))
        .next()
        .unwrap();
    let fname = entry.file_name();

    let (ow, oh, orig_pix) = modelfold::spectral_image::load_png(&entry.path()).unwrap();
    let (_, _, noisy_pix) = modelfold::spectral_image::load_png(&noisy_dir.join(&fname)).unwrap();

    println!("Image: {} ({}x{})", fname.to_string_lossy(), ow, oh);
    println!(
        "orig_pix len={}, range=[{:.3},{:.3}]",
        orig_pix.len(),
        orig_pix.iter().cloned().fold(1e9, f64::min),
        orig_pix.iter().cloned().fold(-1e9, f64::max)
    );
    println!(
        "noisy_pix len={}, range=[{:.3},{:.3}]",
        noisy_pix.len(),
        noisy_pix.iter().cloned().fold(1e9, f64::min),
        noisy_pix.iter().cloned().fold(-1e9, f64::max)
    );
    println!(
        "orig[:10]: {:.3}",
        orig_pix
            .iter()
            .take(10)
            .fold(String::new(), |s, v| s + &format!("{:.3} ", v))
    );
    println!(
        "noisy[:10]: {:.3}",
        noisy_pix
            .iter()
            .take(10)
            .fold(String::new(), |s, v| s + &format!("{:.3} ", v))
    );

    let psnr_noisy = modelfold::spectral_image::psnr(&orig_pix, &noisy_pix);
    let dct_denoised = modelfold::spectral_image::dct_denoise(&noisy_pix, ow, oh, 0.1);
    let psnr_dct = modelfold::spectral_image::psnr(&orig_pix, &dct_denoised);
    let spec_denoised = spectral.denoise(&noisy_pix, ow, oh);
    let psnr_spec = modelfold::spectral_image::psnr(&orig_pix, &spec_denoised);

    println!(
        "PSNR(noisy)={:.2}dB PSNR(dct)={:.2}dB PSNR(spec)={:.2}dB",
        psnr_noisy, psnr_dct, psnr_spec
    );
    println!(
        "dct range=[{:.3},{:.3}]",
        dct_denoised.iter().cloned().fold(1e9, f64::min),
        dct_denoised.iter().cloned().fold(-1e9, f64::max)
    );
    println!(
        "spec range=[{:.3},{:.3}]",
        spec_denoised.iter().cloned().fold(1e9, f64::min),
        spec_denoised.iter().cloned().fold(-1e9, f64::max)
    );
}
