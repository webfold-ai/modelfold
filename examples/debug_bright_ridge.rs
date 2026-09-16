// Verify embed_scale fix: check code 61 ridge behavior
use modelfold::spectral_image::SpectralImage;
use std::path::Path;

fn main() {
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let spectral = SpectralImage::train(div2k);

    let head = spectral.ridge().solve(Some(spectral.lambda()));
    let in_features = 24;
    let out_features = 192;

    // Load one image and get code 61 patches to compute true count
    let img = modelfold::spectral_image::load_png(&Path::new(
        "/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K/0001.png",
    ));
    let (w, h, pix) = img.unwrap();
    println!("Image 0001: {}x{}", w, h);

    // Extract patches using SpectralImage's own patch extraction
    // Use overlapping patches at stride 8 to match training
    let npy = (h as usize - 8) / 8 + 1;
    let npx = (w as usize - 8) / 8 + 1;
    let mut code61_count = 0;
    let mut code61_pixels = vec![];
    for py in 0..npy {
        for px in 0..npx {
            let mut patch = vec![0.0f32; 192];
            for dy in 0..8 {
                for dx in 0..8 {
                    let gy = py * 8 + dy;
                    let gx = px * 8 + dx;
                    if gy < h as usize && gx < w as usize {
                        let pi = (gy * w as usize + gx) * 3;
                        for c in 0..3 {
                            patch[64 * c + dy * 8 + dx] = pix[pi + c] as f32;
                        }
                    }
                }
            }
            let code = spectral.codebook.assign(&patch) as usize;
            if code == 61 {
                code61_count += 1;
                code61_pixels.extend(patch.iter().map(|&v| v as f64));
            }
        }
    }
    println!("Code 61 patches in 0001: {}", code61_count);
    if !code61_pixels.is_empty() {
        let mean = code61_pixels.iter().sum::<f64>() / code61_pixels.len() as f64;
        println!("  pixel mean: {:.6}", mean);
    }

    // Check embed_scale implied by count
    // We need to know the true count for code 61 - use from trace_worst
    // From trace_worst: code 61 had 582 examples in training
    let count61 = 582;
    let scale61 = (count61 as f32).sqrt();
    println!(
        "\nEmbed scale for code 61: sqrt({}) = {:.4}",
        count61, scale61
    );

    // Raw embed for code 61
    let raw_61: f64 = (0..24)
        .map(|i| {
            let v = spectral.embed_table()[61 * 24 + i];
            (v as f64).powi(2)
        })
        .sum::<f64>()
        .sqrt();
    println!("Raw embed norm: {:.6}", raw_61);
    println!("Scaled embed norm: {:.6}", raw_61 * scale61 as f64);

    // Compute ridge prediction manually
    let feat_61: Vec<f32> = (0..24)
        .map(|i| spectral.embed_table()[61 * 24 + i] * scale61)
        .collect();

    let mut y61 = vec![0.0f64; out_features];
    for j in 0..out_features {
        for i in 0..in_features {
            y61[j] += head.weight[j * in_features + i] * feat_61[i] as f64;
        }
    }
    let y61_norm = y61.iter().map(|v| v.powi(2)).sum::<f64>().sqrt();
    let y61_mean = y61.iter().sum::<f64>() / out_features as f64;
    println!(
        "\nRidge pred (manual, scaled embed): norm={:.4}, mean={:.6}",
        y61_norm, y61_mean
    );

    // Per channel means
    let rmean = y61[0..64].iter().sum::<f64>() / 64.0;
    let gmean = y61[64..128].iter().sum::<f64>() / 64.0;
    let bmean = y61[128..192].iter().sum::<f64>() / 64.0;
    println!(
        "  per-channel: R={:.6}, G={:.6}, B={:.6}",
        rmean, gmean, bmean
    );

    // What about unscaled (original buggy case)?
    let feat_61_raw: Vec<f32> = (0..24)
        .map(|i| spectral.embed_table()[61 * 24 + i])
        .collect();
    let mut y61_raw = vec![0.0f64; out_features];
    for j in 0..out_features {
        for i in 0..in_features {
            y61_raw[j] += head.weight[j * in_features + i] * feat_61_raw[i] as f64;
        }
    }
    let y61_raw_mean = y61_raw.iter().sum::<f64>() / out_features as f64;
    println!(
        "\nRidge pred (manual, RAW embed - no scale): mean={:.6}",
        y61_raw_mean
    );

    // Compare with code 3 (normal code that works)
    let count3 = 1022;
    let scale3 = (count3 as f32).sqrt();
    let feat_3: Vec<f32> = (0..24)
        .map(|i| spectral.embed_table()[3 * 24 + i] * scale3)
        .collect();
    let mut y3 = vec![0.0f64; out_features];
    for j in 0..out_features {
        for i in 0..in_features {
            y3[j] += head.weight[j * in_features + i] * feat_3[i] as f64;
        }
    }
    let y3_norm = y3.iter().map(|v| v.powi(2)).sum::<f64>().sqrt();
    let y3_mean = y3.iter().sum::<f64>() / out_features as f64;
    println!(
        "\nCode 3 ridge pred: norm={:.4}, mean={:.6} (orig_mean was 0.0507)",
        y3_norm, y3_mean
    );

    // Check code_mean_patch[61] vs what ridge predicts
    let cmp61 = &spectral.code_mean_patches()[61];
    if !cmp61.is_empty() {
        let cmp61_norm = cmp61.iter().map(|v| v.powi(2)).sum::<f64>().sqrt();
        let cmp61_mean = cmp61.iter().sum::<f64>() / 192.0;
        println!(
            "\ncode_mean_patch[61]: norm={:.4}, mean={:.6}",
            cmp61_norm, cmp61_mean
        );
    }

    // WHAT IS ACTUALLY HAPPENING: The ridge is trained on fold(X*scale, Y)
    // W_learned minimizes ||W @ (x*scale) - y||^2
    // At inference: y' = W_learned @ (x*scale)  -- same form, should be equivalent!
    // But numerical: W elements scale as 1/scale, so W @ (x*scale) has both scaled W and scaled x
    // The real question is whether FoldTrainer's ridge actually produces the correct solution

    // Let's verify with a simple test: train a tiny ridge to see if it learns identity
    println!("\n--- VERIFICATION: does the ridge regression produce the right solution? ---");
    // Use code 61: W @ (e61 * scale) should predict patches that look like code61 patches
    // But we know e61 is near-zero. The ridge learns W such that W @ (e61 * scale) ≈ Y
    // e61 * scale has norm = 0.0121 * 24.1 = 0.29
    // Y (code61 patches) have norm ≈ 1.59
    // The ridge weights W must compensate: W elements ≈ 1.59/0.29 = 5.5x larger
}
