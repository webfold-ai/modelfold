// Inspect specific bad and good images
use modelfold::spectral_image::SpectralImage;
use std::path::Path;

fn main() {
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let cbsd68 = Path::new("/home/hermes/projects/research-repo/bench-data/denoise/CBSD68");

    let spectral = SpectralImage::train(div2k);

    let cases = [
        ("0032.png", "spec=4.70 worst"),
        ("0053.png", "spec=5.43 bad"),
        ("0039.png", "spec=20.89 best"),
        ("0061.png", "spec=20.99 second best"),
    ];

    for (fname, note) in cases {
        let noisy_path = cbsd68.join("CBSD68/noisy15").join(fname);
        let orig_path = cbsd68.join("CBSD68/original_png").join(fname);

        let (ow, oh, orig) = modelfold::spectral_image::load_png(&orig_path).unwrap();
        let (_, _, noisy) = modelfold::spectral_image::load_png(&noisy_path).unwrap();
        let denoised = spectral.denoise(&noisy, ow, oh);

        let raw_psnr = modelfold::spectral_image::psnr(&orig, &noisy);
        let spec_psnr = modelfold::spectral_image::psnr(&orig, &denoised);
        let dct = modelfold::spectral_image::dct_denoise(&noisy, ow, oh, 0.1);
        let dct_psnr = modelfold::spectral_image::psnr(&orig, &dct);

        // Stats on denoised
        let dn_mean = denoised.iter().sum::<f64>() / denoised.len() as f64;
        let dn_std = (denoised.iter().map(|v| (v - dn_mean).powi(2)).sum::<f64>()
            / denoised.len() as f64)
            .sqrt();
        let dn_max = denoised.iter().cloned().fold(0.0f64, f64::max);
        let dn_min = denoised.iter().cloned().fold(0.0f64, f64::min);

        // Stats on original
        let orig_mean = orig.iter().sum::<f64>() / orig.len() as f64;
        let orig_std =
            (orig.iter().map(|v| (v - orig_mean).powi(2)).sum::<f64>() / orig.len() as f64).sqrt();

        println!("\n{} ({})", fname, note);
        println!(
            "  raw={:.2}dB  dct={:.2}dB  spec={:.2}dB",
            raw_psnr, dct_psnr, spec_psnr
        );
        println!("  orig: mean={:.4}, std={:.4}", orig_mean, orig_std);
        println!(
            "  spec:  mean={:.4}, std={:.4}, min={:.4}, max={:.4}",
            dn_mean, dn_std, dn_min, dn_max
        );

        // Check a few patch predictions for worst case
        if fname == "0032.png" {
            let head = spectral.ridge().solve(Some(spectral.lambda()));
            for code in [0u32, 5, 10, 20] {
                let start = code as usize * 24;
                let feat: Vec<f32> = spectral.embed_table()[start..start + 24].to_vec();
                let pred: Vec<f64> = head.predict(&feat, 1);
                println!(
                    "  code {}: mean={:.4}, max_abs={:.4}",
                    code,
                    pred.iter().sum::<f64>() / pred.len() as f64,
                    pred.iter().map(|v| v.abs()).fold(0.0f64, f64::max)
                );
            }
        }
    }
}
