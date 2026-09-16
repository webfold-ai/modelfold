//! Direct pixel trace: check recon_sum/cnt for specific pixels.
use modelfold::spectral_image::{load_png, SpectralImage};
use std::path::Path;

fn main() {
    let div2k = Path::new("/home/hermes/projects/research-repo/bench-data/sr/DIV2K/DIV2K");
    let cbsd68 = Path::new("/home/hermes/projects/research-repo/bench-data/denoise/CBSD68");

    let spectral = SpectralImage::train(div2k);

    let (_, _, noisy) = load_png(&cbsd68.join("CBSD68/noisy15/0001.png")).unwrap();
    let (w, h, _) = load_png(&cbsd68.join("CBSD68/original_png/0001.png")).unwrap();
    let pp = (w * h) as usize;

    let npy = (h as usize - 8) / 8 + 1;
    let npx = (w as usize - 8) / 8 + 1;

    let head = spectral.ridge().solve(Some(spectral.lambda()));

    let mut recon_sum = vec![0.0f64; pp * 3];
    let mut recon_cnt = vec![0f64; pp * 3];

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

            let pred: Vec<f64> = if spectral.code_counts()[code] < 50 {
                spectral.code_mean_patches()[code].clone()
            } else {
                let feat: Vec<f32> = spectral.embed_table()[code * 24..code * 24 + 24].to_vec();
                head.predict(&feat, 1)
            };

            // Accumulate
            let mut pi = 0;
            for c in 0..3 {
                for dy in 0..8 {
                    for dx in 0..8 {
                        let gy = py * 8 + dy;
                        let gx = px * 8 + dx;
                        recon_sum[c * pp + gy * w as usize + gx] += pred[pi];
                        recon_cnt[c * pp + gy * w as usize + gx] += 1.0;
                        pi += 1;
                    }
                }
            }
        }
    }

    // Check specific pixels
    let check_pixels = [
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (100, 200),
        (160, 240),
    ];
    println!("pixel (y,x): recon_cnt, recon_sum, avg, noisy");
    for (cy, cx) in check_pixels {
        for c in 0..3 {
            let idx = c * pp + cy * w as usize + cx;
            let cnt = recon_cnt[idx];
            let sum = recon_sum[idx];
            let avg = if cnt > 0.0 { sum / cnt } else { 0.0 };
            let noisy_val = noisy[idx];
            println!(
                "  c={} ({:3},{:3}): cnt={:.0} sum={:.4} avg={:.4} noisy={:.4}",
                c, cy, cx, cnt, sum, avg, noisy_val
            );
        }
    }

    // Global stats
    let non_zero = recon_cnt.iter().filter(|&&x| x > 0.0).count();
    println!("\nPixels with cnt>0: {}/{}", non_zero, pp * 3);
}
