//! Quick trace of denoise: track first 5 patches' codes and predictions.
use modelfold::spectral_image::{load_png, SpectralImage};
use std::path::Path;

fn main() {
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let cbsd68 = Path::new("/home/hermes/projects/research-repo/bench-data/denoise/CBSD68");

    let spectral = SpectralImage::train(div2k);
    let head = spectral.ridge().solve(Some(spectral.lambda()));

    let orig_path = cbsd68.join("CBSD68/original_png/0001.png");
    let noisy_path = cbsd68.join("CBSD68/noisy15/0001.png");
    let (w, h, orig) = load_png(&orig_path).unwrap();
    let (_, _, noisy) = load_png(&noisy_path).unwrap();

    // Manual denoise loop, trace first few patches
    let npy = (h as usize - 8) / 8 + 1;
    let npx = (w as usize - 8) / 8 + 1;
    let pp = (w * h) as usize;

    // Count code usage
    let mut code_usage = vec![0usize; 64];
    let mut sparse_cnt = 0usize;

    for py in 0..npy {
        for px in 0..npx {
            let mut p = [0.0f64; 192];
            let mut i = 0;
            for c in 0..3 {
                for dy in 0..8 {
                    for dx in 0..8 {
                        let gy = py * 8 + dy;
                        let gx = px * 8 + dx;
                        p[i] = noisy[c * pp + gy * w as usize + gx];
                        i += 1;
                    }
                }
            }
            let pf: Vec<f32> = p.iter().map(|&v| v as f32).collect();
            let code = spectral.codebook.assign(&pf) as usize;
            code_usage[code] += 1;

            let is_sparse = spectral.code_counts()[code] < 50;
            if is_sparse {
                sparse_cnt += 1;
            }

            if py == 0 && px < 5 {
                let pred_mean = if is_sparse {
                    let cmp = &spectral.code_mean_patches()[code];
                    cmp.iter().sum::<f64>() / 192.0
                } else {
                    let feat: Vec<f32> = spectral.embed_table()[code * 24..code * 24 + 24].to_vec();
                    let pred = head.predict(&feat, 1);
                    pred.iter().sum::<f64>() / 192.0
                };
                let patch_orig_mean = p.iter().sum::<f64>() / 192.0;
                println!("py={} px={}: code={:2} sparse={} orig_mean={:.4} pred_mean={:.4} train_count={}",
                    py, px, code, is_sparse, patch_orig_mean, pred_mean, spectral.code_counts()[code]);
            }
        }
    }

    // Show top 10 most used codes
    let mut codes: Vec<(usize, usize)> = code_usage
        .iter()
        .enumerate()
        .map(|(i, &c)| (i, c))
        .collect();
    codes.sort_by(|a, b| b.1.cmp(&a.1));
    println!("\nTop codes: code: count, train_count");
    for (c, cnt) in codes.iter().take(10) {
        println!(
            "  code {:2}: test_cnt={:4} train_cnt={}",
            c,
            cnt,
            spectral.code_counts()[*c]
        );
    }
    println!(
        "\nTotal patches: {}, sparse (train<50): {}",
        npy * npx,
        sparse_cnt
    );
}
