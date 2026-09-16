// Inspect ridge head weight norms and embed table scales
use modelfold::spectral_image::SpectralImage;
use std::path::Path;

fn main() {
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let spectral = SpectralImage::train(div2k);

    let head = spectral.ridge().solve(Some(spectral.lambda()));

    // Weight shape: [out_features * in_features] = [192 * 24]
    let out_features = 192;
    let in_features = 24;
    let wmax = head.weight.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let wmin = head
        .weight
        .iter()
        .map(|v| v.abs())
        .fold(f64::INFINITY, f64::min);
    let wnorm = (head.weight.iter().map(|v| v * v).sum::<f64>()).sqrt();
    let wmean = head.weight.iter().sum::<f64>() / head.weight.len() as f64;

    println!("Weight matrix [{} x {}]:", out_features, in_features);
    println!(
        "  wmax={:.6}, wmin={:.6}, wnorm={:.6}, wmean={:.6}",
        wmax, wmin, wnorm, wmean
    );

    // Per-output-row norms
    let mut row_norms = vec![0.0f64; out_features];
    for o in 0..out_features {
        let mut rnorm = 0.0f64;
        for i in 0..in_features {
            let w = head.weight[o * in_features + i];
            rnorm += w * w;
        }
        row_norms[o] = rnorm.sqrt();
    }
    let max_row_norm = row_norms.iter().cloned().fold(0.0f64, f64::max);
    let min_row_norm = row_norms.iter().cloned().fold(f64::INFINITY, f64::min);
    let avg_row_norm = row_norms.iter().sum::<f64>() / out_features as f64;
    println!(
        "\nPer-row norms: max={:.6}, min={:.6}, avg={:.6}",
        max_row_norm, min_row_norm, avg_row_norm
    );

    // Embed table scales
    let embed_max = spectral
        .embed_table()
        .iter()
        .map(|v| v.abs() as f64)
        .fold(0.0f64, f64::max);
    let embed_min = spectral
        .embed_table()
        .iter()
        .map(|v| v.abs() as f64)
        .fold(f64::INFINITY, f64::min);
    let embed_norm = (spectral
        .embed_table()
        .iter()
        .map(|v| (*v as f64).powi(2))
        .sum::<f64>())
    .sqrt();
    let embed_mean = spectral
        .embed_table()
        .iter()
        .map(|v| *v as f64)
        .sum::<f64>()
        / spectral.embed_table().len() as f64;
    println!("\nEmbed table [{} x {}]:", 64, 24);
    println!(
        "  embed_max={:.6}, embed_min={:.6}, embed_norm={:.6}, embed_mean={:.6}",
        embed_max, embed_min, embed_norm, embed_mean
    );

    // Bias
    println!("\nBias[0..5]: {:?}", &head.bias[..5.min(head.bias.len())]);
    println!(
        "Bias stats: max={:.6}, min={:.6}",
        head.bias.iter().cloned().fold(0.0f64, f64::max),
        head.bias.iter().cloned().fold(f64::INFINITY, f64::min)
    );

    // Predict with a simple feature: all zeros
    let zero_feat: Vec<f32> = vec![0.0f32; 24];
    let zero_pred = head.predict(&zero_feat, 1);
    println!("\nZero feature prediction:");
    println!(
        "  mean={:.6}, max_abs={:.6}",
        zero_pred.iter().sum::<f64>() / zero_pred.len() as f64,
        zero_pred.iter().map(|v| v.abs()).fold(0.0f64, f64::max)
    );

    // Predict with embed table row 0
    let feat0: Vec<f32> = spectral.embed_table()[0..24].to_vec();
    let pred0 = head.predict(&feat0, 1);
    let pnorm = (pred0.iter().map(|v| v.powi(2)).sum::<f64>()).sqrt();
    println!("\nEmbed row 0 feature prediction:");
    println!(
        "  norm={:.6}, mean={:.6}, max_abs={:.6}",
        pnorm,
        pred0.iter().sum::<f64>() / pred0.len() as f64,
        pred0.iter().map(|v| v.abs()).fold(0.0f64, f64::max)
    );

    // Sample code_mean_patches
    let cmp = &spectral.code_mean_patches();
    if !cmp.is_empty() {
        let cmp0_norm = (cmp[0].iter().map(|v| v.powi(2)).sum::<f64>()).sqrt();
        let cmp0_mean = cmp[0].iter().sum::<f64>() / cmp[0].len() as f64;
        println!(
            "\ncode_mean_patch[0]: norm={:.6}, mean={:.6}",
            cmp0_norm, cmp0_mean
        );
    }
}
