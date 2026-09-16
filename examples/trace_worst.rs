// Trace the worst-case image pixel-by-pixel to find where it goes wrong
use modelfold::spectral_image::SpectralImage;
use std::path::Path;

fn main() {
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let cbsd68 = Path::new("/home/hermes/projects/research-repo/bench-data/denoise/CBSD68");

    let spectral = SpectralImage::train(div2k);

    let fname = "0032.png"; // worst case
    let (w, h, orig) =
        modelfold::spectral_image::load_png(&cbsd68.join("CBSD68/original_png").join(fname))
            .unwrap();
    let (_, _, noisy) =
        modelfold::spectral_image::load_png(&cbsd68.join("CBSD68/noisy15").join(fname)).unwrap();
    let denoised = spectral.denoise(&noisy, w, h);

    let pp = (w * h) as usize;

    // Find worst pixels: biggest gap between denoised and original
    let mut worst = vec![];
    for i in 0..pp {
        let orig_val = orig[i];
        let dn_val = denoised[i];
        let err = (orig_val - dn_val).abs();
        worst.push((i, orig_val, dn_val, err));
    }
    worst.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap());

    println!("Top 10 worst pixels (by |orig - denoised|):");
    println!("  idx   orig    deno    noisy   err");
    for (i, o, d, e) in worst[..10].iter() {
        let py = i / w as usize;
        let px = i % w as usize;
        println!(
            "  {:4} ({:3},{:3}): orig={:.4} dn={:.4} noisy={:.4} err={:.4}",
            i, py, px, o, d, noisy[*i], e
        );
    }

    // Find worst patch: which patch position causes most damage?
    // Patch size 8, stride 8
    let npy = (h as usize - 8) / 8 + 1;
    let npx = (w as usize - 8) / 8 + 1;

    let mut patch_errors = vec![];
    for py in 0..npy {
        for px in 0..npx {
            let mut patch_orig_sum = 0.0;
            let mut patch_dn_sum = 0.0;
            let mut count = 0;
            for dy in 0..8 {
                for dx in 0..8 {
                    let gy = py * 8 + dy;
                    let gx = px * 8 + dx;
                    if gy < h as usize && gx < w as usize {
                        let idx = gy * w as usize + gx;
                        patch_orig_sum += orig[idx];
                        patch_dn_sum += denoised[idx];
                        count += 1;
                    }
                }
            }
            let orig_mean = patch_orig_sum / count as f64;
            let dn_mean = patch_dn_sum / count as f64;
            let err = (orig_mean - dn_mean).abs();
            patch_errors.push((py, px, orig_mean, dn_mean, err));
        }
    }
    patch_errors.sort_by(|a, b| b.4.partial_cmp(&a.4).unwrap());

    println!("\nTop 10 worst patches (by mean error):");
    for (py, px, o, d, e) in patch_errors[..10].iter() {
        println!(
            "  patch ({:2},{:2}): orig_mean={:.4} dn_mean={:.4} err={:.4}",
            py, px, o, d, e
        );
    }

    // Show code distribution across patches
    let head = spectral.ridge().solve(Some(spectral.lambda()));
    let mut code_counts = vec![0usize; 64];
    let mut code_errors: Vec<(usize, f64, f64)> = vec![]; // (code, orig_mean, pred_mean)
    for code in 0..64 {
        code_errors.push((code, 0.0, 0.0));
    }
    let mut patch_idx = 0;
    for py in 0..npy {
        for px in 0..npx {
            // Extract patch
            let mut patch_pixels = vec![];
            for dy in 0..8 {
                for dx in 0..8 {
                    let gy = py * 8 + dy;
                    let gx = px * 8 + dx;
                    if gy < h as usize && gx < w as usize {
                        patch_pixels.push(noisy[gy * w as usize + gx]);
                    }
                }
            }
            // Get code
            let pf: Vec<f32> = patch_pixels.iter().map(|&v| v as f32).collect();
            let code = spectral.codebook.assign(&pf) as usize;
            code_counts[code] += 1;

            // Get prediction
            let feat: Vec<f32> = spectral.embed_table()[code * 24..code * 24 + 24].to_vec();
            let pred = head.predict(&feat, 1);
            let pred_mean = pred.iter().sum::<f64>() / 192.0;
            let orig_patch_mean = patch_pixels.iter().sum::<f64>() / patch_pixels.len() as f64;

            code_errors[code].1 += orig_patch_mean;
            code_errors[code].2 += pred_mean;
            patch_idx += 1;
        }
    }

    // Show most common codes and their prediction behavior
    let mut code_stats: Vec<(usize, usize, f64, f64)> = vec![];
    for code in 0..64 {
        let cnt = code_counts[code];
        if cnt > 0 {
            let orig_avg = code_errors[code].1 / cnt as f64;
            let pred_avg = code_errors[code].2 / cnt as f64;
            code_stats.push((code, cnt, orig_avg, pred_avg));
        }
    }
    code_stats.sort_by(|a, b| b.1.cmp(&a.1));

    println!("\nMost common codes and their avg orig/pred means:");
    for (code, cnt, orig_avg, pred_avg) in code_stats[..10].iter() {
        println!(
            "  code {:2}: count={:4}, orig_mean={:.4}, pred_mean={:.4}, ratio={:.3}",
            code,
            cnt,
            orig_avg,
            pred_avg,
            pred_avg / orig_avg
        );
    }
}
