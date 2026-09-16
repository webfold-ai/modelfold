//! ImGenFold — image generation as the fold over the image's own code stream.
//!
//! The same one operation as the rest of the corpus: the model is a seed + a fold.
//! An image is quantized to a stream of its OWN units (veccode alphabet, K the dial),
//! the count model folds the 2D code lattice (the suffix filtration on the grid), and
//! generation is the fold over input through the seed: at each grid cell the reader
//! gives `p(code | ctx)` and the next code is read off it — O(1) per cell, no dense
//! scan. Decode = dequantize the code grid to pixels.
//!
//! This is the base rung for the generation mountain:
//!   - image gen  = the 2D context fold (this example);
//!   - video gen  = the same fold with TEMPORAL context (previous frames' codes ride in
//!     the context — the suffix filtration has no order limit);
//!   - world/robotics vision-action = the JOINT fold `p(action | vision ctx)`
//!     (`fold_labeled` with action codes as labels — the mechanism measured on DIS5K
//!     masks in `matte_fold`); the robot inverse: fold (observation, action) jointly,
//!     read the action distribution given the observation;
//!   - diffusion = one more label stream in the same fold: `p(clean | noisy, t)`.
//!
//!   cargo run --release --example imgen_fold --corpus ~/models/dis5k [--k K] [--order K]
//!                                           [--gen N] [--seed <code>] [--out <png>]

use modelfold::arch::token_countlm::TokenCountLM;
use modelfold::quant::veccode::VecCodebook;
use std::time::Instant;

fn rnd(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// Patch vector: the patch avg-pooled to 4×4×3 = 48 dims.
fn patch_vec(img: &[u8], w: usize, p: usize, px: usize, py: usize) -> Vec<f32> {
    let mut v = vec![0f32; 48];
    let step = p / 4;
    for cy in 0..4 {
        for cx in 0..4 {
            let mut acc = [0f64; 3];
            let mut n = 0f64;
            for dy in 0..step {
                for dx in 0..step {
                    let x = px * p + cx * step + dx;
                    let y = py * p + cy * step + dy;
                    if x >= w || y >= w {
                        continue;
                    }
                    let i = (y * w + x) * 4;
                    acc[0] += img[i] as f64;
                    acc[1] += img[i + 1] as f64;
                    acc[2] += img[i + 2] as f64;
                    n += 1.0;
                }
            }
            for c in 0..3 {
                v[(cy * 4 + cx) * 3 + c] = (acc[c] / n.max(1.0)) as f32 / 255.0;
            }
        }
    }
    v
}

/// Bilinear downscale of a jpg/png to `size`×`size`.
fn load_scaled(path: &str, size: usize) -> Vec<u8> {
    let data = std::fs::read(path).expect("read image");
    let img = transcode::jpeg::decode(&data)
        .or_else(|_| transcode::png::decode(&data))
        .expect("decode jpg/png");
    let (w, h) = (img.width as usize, img.height as usize);
    let mut small = vec![0u8; size * size * 4];
    for y in 0..size {
        for x in 0..size {
            let fx = x as f32 * w as f32 / size as f32 - 0.5;
            let fy = y as f32 * h as f32 / size as f32 - 0.5;
            let (x0, y0) = (fx.floor().max(0.0) as usize, fy.floor().max(0.0) as usize);
            let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
            let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
            let j = (y * size + x) * 4;
            for c in 0..3 {
                let p00 = img.pixels[(y0 * w + x0) * 4 + c] as f32;
                let p10 = img.pixels[(y0 * w + x1) * 4 + c] as f32;
                let p01 = img.pixels[(y1 * w + x0) * 4 + c] as f32;
                let p11 = img.pixels[(y1 * w + x1) * 4 + c] as f32;
                let a = p00 * (1.0 - tx) + p10 * tx;
                let b = p01 * (1.0 - tx) + p11 * tx;
                small[j + c] = (a * (1.0 - ty) + b * ty) as u8;
            }
            small[j + 3] = 255;
        }
    }
    small
}

/// Encode one image into its code stream.
fn patch_codes(img: &[u8], w: usize, p: usize, cb: &VecCodebook) -> (Vec<u32>, usize) {
    let g = w / p;
    let n = g * g;
    let mut flat = Vec::with_capacity(n * 48);
    for py in 0..g {
        for px in 0..g {
            flat.extend(patch_vec(img, w, p, px, py));
        }
    }
    let codes: Vec<u32> = (0..n)
        .map(|i| cb.assign(&flat[i * 48..(i + 1) * 48]))
        .collect();
    (codes, g)
}

/// The 2D causal context for cell (px, py): `ctx` tokens in order (left, up, up-left,
/// left-2, up-2, up-left-2) — the suffix filtration on the lattice.
fn ctx_at(codes: &[u32], g: usize, px: usize, py: usize, k: u32, out: &mut [u32; 6]) {
    let c = |dx: i64, dy: i64| -> u32 {
        let (x, y) = (px as i64 + dx, py as i64 + dy);
        if x < 0 || y < 0 || x >= g as i64 || y >= g as i64 {
            u32::MAX % k
        } else {
            codes[y as usize * g + x as usize]
        }
    };
    out[0] = c(-1, 0);
    out[1] = c(0, -1);
    out[2] = c(-1, -1);
    out[3] = c(-2, 0);
    out[4] = c(0, -2);
    out[5] = c(-2, -1);
}

fn rss_kb() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest
                .trim()
                .split_whitespace()
                .next()
                .and_then(|n| n.parse().ok())
                .unwrap_or(0);
        }
    }
    0
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut corpus = String::new();
    let mut size = 512usize;
    let mut k = 128usize;
    let mut n_gen = 4usize;
    let mut seed_path = String::new();
    let mut out = "gen_out.png".to_string();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--corpus" => corpus = args.next().unwrap_or_default(),
            "--size" => size = args.next().and_then(|v| v.parse().ok()).unwrap_or(size),
            "--k" => k = args.next().and_then(|v| v.parse().ok()).unwrap_or(k),
            "--gen" => n_gen = args.next().and_then(|v| v.parse().ok()).unwrap_or(n_gen),
            "--seed" => seed_path = args.next().unwrap_or_default(),
            "--out" => out = args.next().unwrap_or_default(),
            _ => {}
        }
    }
    assert!(
        !corpus.is_empty(),
        "--corpus <dir> required (dir/img/*.jpg)"
    );

    let p = 4usize;
    let g = size / p;
    let t0 = Instant::now();

    // the alphabet — the corpus's own units
    let img_dir = format!("{corpus}/img");
    let mut paths: Vec<String> = std::fs::read_dir(&img_dir)
        .expect("corpus dir")
        .map(|e| e.unwrap().path().to_string_lossy().into_owned())
        .filter(|p| p.ends_with(".jpg") || p.ends_with(".png"))
        .collect();
    paths.sort();
    let n_imgs = paths.len();
    // hold out the last 10% for the bits/token eval
    let n_train = n_imgs * 9 / 10;
    println!("──────────────────────────────────────────────────────");
    println!("ImGenFold — image generation as the fold (K={k}, 2D ctx order 6, {size}²)");
    println!(
        "  corpus {n_imgs} images: {n_train} fold + {} eval",
        n_imgs - n_train
    );

    let mut flat: Vec<f32> = Vec::new();
    for tp in paths.iter().take(n_train) {
        let img = load_scaled(tp, size);
        for py in 0..g {
            for px in 0..g {
                if (py * g + px) % 8 == 0 {
                    flat.extend(patch_vec(&img, size, p, px, py));
                }
            }
        }
    }
    let cb = VecCodebook::fit(&flat, 48, k, 6);
    println!(
        "  alphabet: K={} on {} patch vectors",
        cb.k(),
        flat.len() / 48
    );

    // the fold — one seed over the corpus's code streams
    let mut lm = TokenCountLM::new(6, k);
    for tp in paths.iter().take(n_train) {
        let img = load_scaled(tp, size);
        let (codes, _) = patch_codes(&img, size, p, &cb);
        for py in 0..g {
            for px in 0..g {
                let mut ctx = [0u32; 6];
                ctx_at(&codes, g, px, py, k as u32, &mut ctx);
                lm.fold_labeled(&ctx, codes[py * g + px], 1);
            }
        }
    }
    let t_fold = t0.elapsed();
    let reader = lm.reader();
    println!("  fold done in {:.1} s", t_fold.as_secs_f64());

    // bits/token on the held-out (teacher-forced — the quality metric)
    let (mut bits, mut n) = (0.0f64, 0usize);
    for tp in paths.iter().skip(n_train) {
        let img = load_scaled(tp, size);
        let (codes, _) = patch_codes(&img, size, p, &cb);
        for py in 0..g {
            for px in 0..g {
                let mut ctx = [0u32; 6];
                ctx_at(&codes, g, px, py, k as u32, &mut ctx);
                let pr = reader.prob(&ctx, codes[py * g + px]).max(1e-9);
                bits += -pr.log2();
                n += 1;
            }
        }
    }
    println!(
        "  held-out: {:.3} bits/code  ({:.3} bits/pixel) — the model's compression rate",
        bits / n as f64,
        bits / n as f64 / 48.0
    );

    // generation: decode N images from seeds through the seed
    let mut seed = 0x5EED_u64;
    for i in 0..n_gen {
        let seed_codes: Vec<u32> = if !seed_path.is_empty() && i == 0 {
            let img = load_scaled(&seed_path, size);
            let (codes, _) = patch_codes(&img, size, p, &cb);
            codes[0..g].to_vec() // the first row as the seed
        } else {
            (0..g).map(|_| (rnd(&mut seed) % k as u64) as u32).collect()
        };
        let t1 = Instant::now();
        let mut codes = seed_codes;
        for py in 1..g {
            for px in 0..g {
                let mut ctx = [0u32; 6];
                ctx_at(&codes, g, px, py, k as u32, &mut ctx);
                let s = reader.read(&ctx);
                // greedy: the most probable code
                let mut best = 0u32;
                let mut bp = 0.0f64;
                for (t, pr) in reader.probs(&s) {
                    if pr > bp {
                        bp = pr;
                        best = t;
                    }
                }
                codes.push(best);
            }
        }
        let t_gen = t1.elapsed();
        // decode: codes → pixels via the codebook centroids
        let mut img = vec![0u8; size * size * 4];
        for py in 0..g {
            for px in 0..g {
                let code = codes[py * g + px];
                let c = cb.centroid(code);
                for cy in 0..4 {
                    for cx in 0..4 {
                        for cc in 0..3 {
                            let v = (c[(cy * 4 + cx) * 3 + cc].clamp(0.0, 1.0) * 255.0) as u8;
                            for dy in 0..(p / 4) {
                                for dx in 0..(p / 4) {
                                    let (x, y) =
                                        (px * p + cx * (p / 4) + dx, py * p + cy * (p / 4) + dy);
                                    img[(y * size + x) * 4 + cc] = v;
                                }
                            }
                        }
                    }
                }
            }
        }
        for px in img.chunks_mut(4) {
            px[3] = 255;
        }
        let png = transcode::png::encode(size as u32, size as u32, &img, true).expect("encode");
        let fname = format!("{out}.{i}.png");
        std::fs::write(&fname, png).expect("write");
        let mean: f64 =
            img.iter().step_by(4).map(|&v| v as f64).sum::<f64>() / (size * size) as f64;
        let var: f64 = img
            .iter()
            .step_by(4)
            .map(|&v| (v as f64 - mean).powi(2))
            .sum::<f64>()
            / (size * size) as f64;
        println!(
            "  gen {i}: {} × {} in {:.1} ms — mean {:.0} var {:.0} → {}",
            size,
            size,
            t_gen.as_secs_f64() * 1e3,
            mean,
            var.sqrt(),
            fname
        );
    }
    println!(
        "  RSS {} KB | fold {:.1} s | seed ≈ {:.1} MB",
        rss_kb(),
        t_fold.as_secs_f64(),
        reader.size_bytes() as f64 / 1e6
    );
    println!("──────────────────────────────────────────────────────");
}
