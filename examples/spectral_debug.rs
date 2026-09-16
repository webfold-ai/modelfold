// Debug spectral_image ridge predictions
use modelfold::spectral_image::SpectralImage;
use std::path::Path;

fn main() {
    // Correct paths
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let cbsd68 = Path::new("/home/hermes/projects/research-repo/bench-data/denoise/CBSD68");

    let spectral = SpectralImage::train(div2k);

    let head = spectral.ridge().solve(Some(spectral.lambda()));
    println!(
        "ridge: in_features={}, out_features={}",
        head.in_features, head.out_features
    );
    let wmax = head.weight.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    println!("head weight max abs: {:.6}", wmax);
    println!("head bias[:5]: {:?}", &head.bias[..5]);

    // Check per-code mean patches
    let means = spectral.code_mean_patches();
    let non_empty: Vec<(usize, f64)> = means
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.is_empty())
        .map(|(i, p)| (i, p.iter().map(|v| v.abs()).fold(0.0f64, f64::max)))
        .collect();
    println!(
        "
non-empty code_mean_patches: {}/{}",
        non_empty.len(),
        means.len()
    );
    if !non_empty.is_empty() {
        println!("first 5 non-empty code means absmax: {:?}", &non_empty[..5]);
    }

    // Check predictions for a few codes
    let embed = spectral.embed_table();
    for code in [0u32, 10, 30, 50, 100] {
        let start = code as usize * 24;
        if start + 24 <= embed.len() {
            let feat: Vec<f32> = embed[start..start + 24].to_vec();
            let pred: Vec<f64> = head.predict(&feat, 1);
            let pred_max = pred.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            let pred_mean = pred.iter().sum::<f64>() / pred.len() as f64;
            println!(
                "code={}: pred mean={:.6}, max_abs={:.6}",
                code, pred_mean, pred_max
            );
        }
    }

    // Check what spectral.denoise produces for one image
    let noisy_path = cbsd68.join("CBSD68/noisy15/0001.png");
    let (w, h, noisy) = modelfold::spectral_image::load_png(&noisy_path).unwrap();
    let denoised = spectral.denoise(&noisy, w, h);

    let mse = noisy
        .iter()
        .zip(denoised.iter())
        .map(|(n, d)| (n - d).powi(2))
        .sum::<f64>()
        / noisy.len() as f64;
    println!(
        "
0001.png: noisy vs denoised MSE = {:.6}",
        mse
    );
}
