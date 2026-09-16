// Check codebook centroids for bright codes 61, 62, 60
use modelfold::spectral_image::SpectralImage;
use std::path::Path;

fn main() {
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let spectral = SpectralImage::train(div2k);

    let cb = &spectral.codebook;
    let dim = 192;

    // Get centroids for codes 61, 62, 60, 0, 3
    for code in [61, 62, 60, 0, 3] {
        // embed_table is [CODE_K, EMBED_DIM]=[64, 24]=1536 total
        let start = code * 24;
        let centroid = &spectral.embed_table()[start..start + 24];
        let cnorm = (centroid.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()).sqrt();
        let cmean = centroid.iter().map(|v| *v as f64).sum::<f64>() / 24.0;
        let cabsmax = centroid
            .iter()
            .map(|v| v.abs() as f64)
            .fold(0.0f64, f64::max);
        println!(
            "Code {:2}: norm={:.4}, mean={:.6}, absmax={:.6}",
            code, cnorm, cmean, cabsmax
        );
    }

    // Now check the ridge head output for these codes
    let head = spectral.ridge().solve(Some(spectral.lambda()));
    let out_features = 192;
    let in_features = 24;

    for code in [61, 62, 60, 0, 3] {
        let feat: Vec<f32> = spectral.embed_table()[code * 24..code * 24 + 24].to_vec();
        let pred = head.predict(&feat, 1);
        let pnorm = (pred.iter().map(|v| v.powi(2)).sum::<f64>()).sqrt();
        let pmean = pred.iter().sum::<f64>() / 192.0;
        let pmax = pred.iter().cloned().fold(0.0f64, f64::max);
        let pmin = pred.iter().cloned().fold(f64::INFINITY, f64::min);
        println!(
            "  pred: norm={:.4}, mean={:.6}, min={:.6}, max={:.6}",
            pnorm, pmean, pmin, pmax
        );

        // Also check what a ZERO feature gives for the same output rows
        let zero_feat: Vec<f32> = vec![0.0f32; 24];
        let zero_pred = head.predict(&zero_feat, 1);
        let zero_mean = zero_pred.iter().sum::<f64>() / 192.0;
        println!("  zero_feat pred: mean={:.6}", zero_mean);
    }

    // Check the weight rows for output indices near 0 (R channel first pixel)
    // Row 0: weight[0..24], Row 64: weight[64*24..64*24+24] (G channel), Row 128: (B)
    for out_row in [0, 64, 128] {
        let mut wnorm = 0.0f64;
        let mut wsum = 0.0f64;
        for i in 0..in_features {
            let w = head.weight[out_row * in_features + i];
            wnorm += w * w;
            wsum += w;
        }
        println!(
            "Output row {:3}: |w|={:.4}, sum_w={:.4}",
            out_row,
            wnorm.sqrt(),
            wsum
        );
    }
}
