// Minimal reproduction: single patch extract → fold → reconstruct → verify position
use modelfold::spectral_image::SpectralImage;
use std::path::Path;

fn main() {
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let cbsd68 = Path::new("/home/hermes/projects/research-repo/bench-data/denoise/CBSD68");

    let spectral = SpectralImage::train(div2k);

    // Load one image
    let fname = "0032.png";
    let orig_path = cbsd68.join("CBSD68/original_png").join(fname);
    let noisy_path = cbsd68.join("CBSD68/noisy15").join(fname);
    let (w, h, orig) = modelfold::spectral_image::load_png(&orig_path).unwrap();
    let (_, _, noisy) = modelfold::spectral_image::load_png(&noisy_path).unwrap();

    let npy = (h as usize - 8) / 8 + 1;
    let npx = (w as usize - 8) / 8 + 1;
    let pp = (w * h) as usize;

    // Test patch at (py=0, px=0)
    let py0 = 0;
    let px0 = 0;
    let global_y = py0 * 8;
    let global_x = px0 * 8;

    // Extract patch manually from original at position (0,0)
    let mut manual_patch = [0.0f64; 192];
    let mut pi = 0;
    for c in 0..3 {
        for dy in 0..8 {
            for dx in 0..8 {
                let gy = global_y + dy;
                let gx = global_x + dx;
                manual_patch[pi] = orig[c * pp + gy as usize * w as usize + gx as usize];
                pi += 1;
            }
        }
    }
    println!(
        "Original pixel at (0,0): R={:.4}, G={:.4}, B={:.4}",
        orig[0],
        orig[pp],
        orig[2 * pp]
    );

    // Run through spectral denoise for patch position (0,0)
    let head = spectral.ridge().solve(Some(spectral.lambda()));
    let mut recon_sum = vec![0.0f64; pp * 3];
    let mut recon_cnt = vec![0f64; pp * 3];

    let pf: Vec<f32> = manual_patch.iter().map(|&v| v as f32).collect();
    let code = spectral.codebook.assign(&pf) as usize;
    let feat: Vec<f32> = spectral.embed_table()[code * 24..code * 24 + 24].to_vec();
    let pred: Vec<f64> = head.predict(&feat, 1);

    println!("\nPatch (0,0) code={}", code);
    let pred0 = pred[0];
    println!("  pred[:5]: {:?}", &pred[..5]);
    println!("  orig_patch[:5]: {:?}", &manual_patch[..5]);

    // Accumulate only this one patch
    pi = 0;
    for c in 0..3 {
        for dy in 0..8 {
            for dx in 0..8 {
                let gy = py0 * 8 + dy;
                let gx = px0 * 8 + dx;
                recon_sum[c * pp + gy as usize * w as usize + gx as usize] += pred[pi];
                recon_cnt[c * pp + gy as usize * w as usize + gx as usize] += 1.0;
                pi += 1;
            }
        }
    }

    // Check reconstructed value at (0,0)
    let recon_r = recon_sum[0] / recon_cnt[0];
    let recon_g = recon_sum[pp] / recon_cnt[pp];
    let recon_b = recon_sum[2 * pp] / recon_cnt[pp];

    println!("\nAfter single-patch reconstruct at (0,0):");
    println!("  recon R={:.4} (orig={:.4})", recon_r, orig[0]);
    println!("  recon G={:.4} (orig={:.4})", recon_g, orig[pp]);
    println!("  recon B={:.4} (orig={:.4})", recon_b, orig[2 * pp]);

    // Now compare: if we denoise the whole image, what value do we get at (0,0)?
    let denoised = spectral.denoise(&noisy, w, h);
    let dn_r = denoised[0];
    let dn_g = denoised[pp];
    let dn_b = denoised[2 * pp];
    println!("\nFull denoise at (0,0):");
    println!(
        "  denoised R={:.4} (noisy={:.4}, orig={:.4})",
        dn_r, noisy[0], orig[0]
    );
    println!(
        "  denoised G={:.4} (noisy={:.4}, orig={:.4})",
        dn_g, noisy[pp], orig[pp]
    );
    println!(
        "  denoised B={:.4} (noisy={:.4}, orig={:.4})",
        dn_b,
        noisy[2 * pp],
        orig[2 * pp]
    );

    // Check: how many patches contribute to pixel (0,0)?
    // In an 8x8 sliding patch with stride 8, only the patch starting at (0,0) touches (0,0)
    // So recon at (0,0) = pred[0] from the patch at (0,0)
    // If the channel order in pred is different, pred[0] might not be the R channel at (0,0)

    // The channel order in patch_at: for c in 0..3, for dy in 0..8, for dx in 0..8
    // So pred[0] = the R channel at (dy=0, dx=0) = pixel (0,0) R
    // pred[1] = R at (0,1), ..., pred[7] = R at (0,7), pred[8] = R at (1,0), ...
    // pred[64] = G at (0,0), pred[128] = B at (0,0)
    println!("\npred[0] (should be R at 0,0): {:.6}", pred[0]);
    println!("pred[64] (should be G at 0,0): {:.6}", pred[64]);
    println!("pred[128] (should be B at 0,0): {:.6}", pred[128]);
}
