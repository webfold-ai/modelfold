//! Investigate specific bad codes: why does code 43 (236 patches, pred=0.171, orig=0.399) fail?
use modelfold::spectral_image::{load_png, SpectralImage};
use std::path::Path;

fn main() {
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let cbsd68 = Path::new("/home/hermes/projects/research-repo/bench-data/denoise/CBSD68");

    let spectral = SpectralImage::train(div2k);
    let head = spectral.ridge().solve(Some(spectral.lambda()));

    // Check code 43 in training data
    println!("=== Code 43 analysis ===");
    let embed_43 = &spectral.embed_table()[43 * 24..44 * 24];
    let embed_norm = (embed_43.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()).sqrt();
    let embed_mean = embed_43.iter().map(|v| *v as f64).sum::<f64>() / 24.0;
    println!(
        "Code 43 embed: norm={:.4}, mean={:.6}",
        embed_norm, embed_mean
    );
    println!("Code 43 count: {}", spectral.code_counts()[43]);

    // Check code 18 too
    println!("\n=== Code 18 analysis ===");
    let embed_18 = &spectral.embed_table()[18 * 24..19 * 24];
    let embed_norm18 = (embed_18.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()).sqrt();
    let embed_mean18 = embed_18.iter().map(|v| *v as f64).sum::<f64>() / 24.0;
    println!(
        "Code 18 embed: norm={:.4}, mean={:.6}",
        embed_norm18, embed_mean18
    );
    println!("Code 18 count: {}", spectral.code_counts()[18]);

    // Code 61 (good bright code)
    println!("\n=== Code 61 analysis ===");
    let embed_61 = &spectral.embed_table()[61 * 24..62 * 24];
    let embed_norm61 = (embed_61.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()).sqrt();
    let embed_mean61 = embed_61.iter().map(|v| *v as f64).sum::<f64>() / 24.0;
    println!(
        "Code 61 embed: norm={:.4}, mean={:.6}",
        embed_norm61, embed_mean61
    );
    println!("Code 61 count: {}", spectral.code_counts()[61]);

    // Ridge prediction for each
    for code in [43, 18, 61] {
        let feat: Vec<f32> = spectral.embed_table()[code * 24..code * 24 + 24].to_vec();
        let pred = head.predict(&feat, 1);
        let pnorm = (pred.iter().map(|v| v.powi(2)).sum::<f64>()).sqrt();
        let pmean = pred.iter().sum::<f64>() / 192.0;
        let pmax = pred.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let pmin = pred.iter().cloned().fold(f64::INFINITY, f64::min);
        println!(
            "\nCode {} ridge pred: norm={:.4}, mean={:.6}, min={:.6}, max={:.6}",
            code, pnorm, pmean, pmin, pmax
        );
    }

    // Now check what the TEST image (0061.png) code 43 patches look like
    let fname = "0061.png";
    let orig_path = cbsd68.join("CBSD68/original_png").join(fname);
    let noisy_path = cbsd68.join("CBSD68/noisy15").join(fname);
    let (w, h, orig) = load_png(&orig_path).unwrap();
    let (_, _, noisy) = load_png(&noisy_path).unwrap();
    let pp = (w * h) as usize;

    let npy = (h as usize - 8) / 8 + 1;
    let npx = (w as usize - 8) / 8 + 1;

    let mut code43_patches: Vec<Vec<f64>> = vec![];
    let mut code43_orig_means: Vec<f64> = vec![];
    for py in 0..npy {
        for px in 0..npx {
            let mut patch_pix = vec![];
            for c in 0..3 {
                for dy in 0..8 {
                    for dx in 0..8 {
                        let gy = py * 8 + dy;
                        let gx = px * 8 + dx;
                        patch_pix.push(noisy[c * pp + gy * w as usize + gx]);
                    }
                }
            }
            let pf: Vec<f32> = patch_pix.iter().map(|&v| v as f32).collect();
            let code = spectral.codebook.assign(&pf) as usize;
            if code == 43 {
                let orig_patch_mean: f64 = {
                    let mut om = 0.0;
                    for c in 0..3 {
                        for dy in 0..8 {
                            for dx in 0..8 {
                                let gy = py * 8 + dy;
                                let gx = px * 8 + dx;
                                om += orig[c * pp + gy * w as usize + gx];
                            }
                        }
                    }
                    om / 192.0
                };
                code43_patches.push(patch_pix);
                code43_orig_means.push(orig_patch_mean);
            }
        }
    }
    println!("\nCode 43 in {}: {} patches", fname, code43_patches.len());
    if !code43_orig_means.is_empty() {
        let avg_orig = code43_orig_means.iter().sum::<f64>() / code43_orig_means.len() as f64;
        let min_orig = code43_orig_means
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);
        let max_orig = code43_orig_means
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        println!(
            "  orig_mean: avg={:.3}, min={:.3}, max={:.3}",
            avg_orig, min_orig, max_orig
        );
    }

    // Compare with the code_mean_patch for code 43
    let cmp = &spectral.code_mean_patches()[43];
    if !cmp.is_empty() {
        let cmp_mean = cmp.iter().sum::<f64>() / cmp.len() as f64;
        println!("  code_mean_patch[43] mean: {:.3}", cmp_mean);
    }
}
