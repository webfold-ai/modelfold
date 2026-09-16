//! FlowFold — the O(1) diffusion expression: denoising as a fold-trained velocity field.
//!
//! The whole generation mountain is ONE expression: the fold over code streams. This is
//! the missing piece the modality rest needs — the FLOW. Rectified flow learns a velocity
//! field `v(x, s)` such that the trajectory from noise to data is (near-)straight — the
//! straight line IS the closed form, so the denoising loop collapses to O(1) steps.
//!
//! The fold-native flow:
//!   - the velocity field is `v(x, s) = Ridge(Lift([x; s]))` — a RandomLayer lift + the
//!     closed-form ridge head (`foldtrain`), trained by ONE fold over rectified-flow
//!     pairs (x_s = (1-s)·x0 + s·x1, target v = x1 − x0) — no gradients, order-free;
//!   - inference: from a noisy state at `s`, Euler steps of the learned field — the
//!     measurement is HOW MANY steps match the straight line (1 step = the closed form);
//!   - the carriers: the velocity head re-served through `gptq` (q4 / tern3), quality
//!     re-measured.
//!
//! The trajectory is on the image's own patch-code space (48-dim patch vectors of the
//! codebook alphabet) — the same units `imgen_fold` folds. The measured rung: denoising
//! steps vs PSNR on held-out DIS5K images (the steps-collapse), and the carrier
//! degradation. Text-conditioning = the same joint fold with the text-code stream in the
//! context (the next rung).
//!
//!   cargo run --release --example flow_fold --corpus ~/models/dis5k [--imgs N] [--lift D]
//!                                           [--steps K] [--ridge L]

use modelfold::arch::foldnet::RandomLayer;
use modelfold::foldtrain::{FoldTrainer, LinearHead};
use modelfold::quant::gptq;
use std::time::Instant;

fn rnd(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}
fn gauss(s: &mut u64) -> f32 {
    // Box–Muller from the corpus xorshift
    let u1 = ((rnd(s) >> 40) as f32 / 16_777_216.0).max(1e-9);
    let u2 = (rnd(s) >> 40) as f32 / 16_777_216.0;
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

const DIM: usize = 48; // the patch vector dim (4×4×3)

fn patch_vec(img: &[u8], w: usize, p: usize, px: usize, py: usize) -> Vec<f32> {
    let mut v = vec![0f32; DIM];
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

/// The velocity field: v(x, s) = Ridge(Lift([x; s])), ridge-trained by the fold.
struct Flow {
    lift: RandomLayer,
    norm: (Vec<f64>, Vec<f64>),
    head: LinearHead,
    in_dim: usize,
}

impl Flow {
    fn vel(&self, x: &[f32], s: f32, out: &mut [f32]) {
        let d = self.in_dim;
        let mut xs = vec![0f32; d];
        xs[..DIM].copy_from_slice(x);
        xs[DIM] = s;
        let mut feats = self.lift.map(&xs, 1);
        for i in 0..feats.len() {
            feats[i] = ((feats[i] as f64 - self.norm.0[i]) * self.norm.1[i]) as f32;
        }
        let v = self.head.predict(&feats, 1);
        out.copy_from_slice(&v[..DIM].iter().map(|&z| z as f32).collect::<Vec<_>>());
    }
}

/// One Euler step of the flow from s to s−dt (denoising direction: toward data).
fn euler_step(f: &Flow, x: &mut [f32], s: f32, dt: f32) {
    let mut v = vec![0f32; DIM];
    f.vel(x, s, &mut v);
    for i in 0..DIM {
        x[i] += v[i] * dt;
    }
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
    let mut n_imgs = 240usize;
    let mut lift_dim = 160usize;
    let mut ridge = 0.01f64;
    let mut steps = [1usize, 2, 4, 8, 16];
    while let Some(a) = args.next() {
        match a.as_str() {
            "--corpus" => corpus = args.next().unwrap_or_default(),
            "--size" => size = args.next().and_then(|v| v.parse().ok()).unwrap_or(size),
            "--imgs" => n_imgs = args.next().and_then(|v| v.parse().ok()).unwrap_or(n_imgs),
            "--lift" => lift_dim = args.next().and_then(|v| v.parse().ok()).unwrap_or(lift_dim),
            "--ridge" => ridge = args.next().and_then(|v| v.parse().ok()).unwrap_or(ridge),
            _ => {}
        }
    }
    assert!(!corpus.is_empty(), "--corpus <dir> required");

    let p = 4usize;
    let g = size / p;
    let n_patches = g * g;
    let t0 = Instant::now();

    let img_dir = format!("{corpus}/img");
    let mut paths: Vec<String> = std::fs::read_dir(&img_dir)
        .expect("corpus dir")
        .map(|e| e.unwrap().path().to_string_lossy().into_owned())
        .filter(|p| p.ends_with(".jpg") || p.ends_with(".png"))
        .collect();
    paths.sort();
    let n_tr = n_imgs.min(paths.len() * 9 / 10);
    let n_ev = n_imgs.saturating_sub(n_tr).min(paths.len() - n_tr);
    println!("──────────────────────────────────────────────────────");
    println!("FlowFold — the O(1) diffusion expression (rectified flow as the fold)");
    println!("  velocity = Ridge(Lift([x; s]))  lift {lift_dim}  ridge {ridge}");
    println!("  corpus: {n_tr} fold + {n_ev} eval images @ {size}² ({n_patches} patches)");

    let in_dim = DIM + 1;
    let mut rs = 0xF101_u64;
    let mut seed0 = 0xDEC0DEu64;

    // ── the fold: rectified-flow pairs. For each row: x0 ~ N(0,1), x1 = a data patch,
    //    s ~ U(0,1), x_s = (1−s)·x0 + s·x1, target v = x1 − x0.
    let mut lift = RandomLayer::new(in_dim, lift_dim, 7);
    let mut sums = vec![0f64; lift_dim];
    let mut sumsq = vec![0f64; lift_dim];
    let mut trainer = FoldTrainer::new(lift_dim, DIM, ridge, true);
    let mut nrows = 0usize;
    let mut batch = Vec::new();
    let mut targets = Vec::new();
    let mut flush = |lift: &RandomLayer,
                     trainer: &mut FoldTrainer,
                     sums: &mut Vec<f64>,
                     sumsq: &mut Vec<f64>,
                     batch: &mut Vec<f32>,
                     targets: &mut Vec<f32>,
                     nrows: &mut usize| {
        if batch.is_empty() {
            return;
        }
        let rows = batch.len() / in_dim;
        let mut feats = lift.map(batch, rows);
        for r in 0..rows {
            for i in 0..lift_dim {
                let v = feats[r * lift_dim + i] as f64;
                sums[i] += v;
                sumsq[i] += v * v;
            }
        }
        trainer.fold(&feats, targets, rows);
        *nrows += rows;
        batch.clear();
        targets.clear();
    };
    for (i, tp) in paths.iter().enumerate().take(n_tr) {
        let img = load_scaled(tp, size);
        for py in 0..g {
            for px in 0..g {
                if (py * g + px) % 2 != 0 {
                    continue; // subsample: half the patches per image
                }
                let x1 = patch_vec(&img, size, p, px, py);
                let s = (rnd(&mut rs) >> 40) as f32 / 16_777_216.0;
                let mut x0 = vec![0f32; DIM];
                for d in 0..DIM {
                    x0[d] = gauss(&mut seed0);
                }
                let mut row = vec![0f32; in_dim];
                for d in 0..DIM {
                    row[d] = (1.0 - s) * x0[d] + s * x1[d];
                }
                row[DIM] = s;
                batch.extend_from_slice(&row);
                for d in 0..DIM {
                    targets.push(x1[d] - x0[d]); // v = x1 − x0, the same pair
                }
                if batch.len() >= 1_000_000 / 2 {
                    flush(
                        &lift,
                        &mut trainer,
                        &mut sums,
                        &mut sumsq,
                        &mut batch,
                        &mut targets,
                        &mut nrows,
                    );
                }
            }
        }
        if i % 50 == 49 {
            println!("    fold: {}/{} images ({nrows} rows)", i + 1, n_tr);
        }
    }
    flush(
        &lift,
        &mut trainer,
        &mut sums,
        &mut sumsq,
        &mut batch,
        &mut targets,
        &mut nrows,
    );
    let norm = (
        (0..lift_dim)
            .map(|i| sums[i] / nrows as f64)
            .collect::<Vec<_>>(),
        (0..lift_dim)
            .map(|i| {
                let m = sums[i] / nrows as f64;
                let v = (sumsq[i] / nrows as f64 - m * m).max(1e-3);
                1.0 / v.sqrt()
            })
            .collect::<Vec<_>>(),
    );
    let head = trainer.solve(None);
    let mut flow = Flow {
        lift,
        norm,
        head,
        in_dim,
    };
    println!(
        "  fold done in {:.1} s — velocity head: {} floats ≈ {:.1} KB",
        t0.elapsed().as_secs_f64(),
        flow.head.weight.len() + flow.head.bias.len(),
        ((flow.head.weight.len() + flow.head.bias.len()) * 8) as f64 / 1024.0
    );

    // ── the steps-collapse: denoise held-out images from noise level σ, measure PSNR
    //    vs the clean patches at 1/2/4/8/16 Euler steps.
    let noise_s = 0.75f32; // start at s = 0.75 (mid-noise) — the practical case
    let (mut best_psnr, mut best_steps) = (0.0f64, 0usize);
    println!("  denoise from s = {noise_s}: steps → PSNR (higher = better)");
    for &nst in &steps {
        let (mut psnr_sum, mut n) = (0.0f64, 0usize);
        for tp in paths.iter().skip(n_tr).take(n_ev) {
            let img = load_scaled(tp, size);
            let mut total_mse = 0.0f64;
            let mut cnt = 0.0f64;
            for py in 0..g {
                for px in 0..g {
                    if (py * g + px) % 2 != 0 {
                        continue;
                    }
                    let x1 = patch_vec(&img, size, p, px, py);
                    let mut x = vec![0f32; DIM];
                    for d in 0..DIM {
                        x[d] = noise_s * x1[d] + (1.0 - noise_s) * gauss(&mut seed0);
                        // noisy state
                    }
                    let dt = (1.0 - noise_s) / nst as f32;
                    let mut s = noise_s;
                    for _ in 0..nst {
                        euler_step(&flow, &mut x, s, dt);
                        s += dt;
                    }
                    for d in 0..DIM {
                        let e = x[d] as f64 - x1[d] as f64;
                        total_mse += e * e;
                    }
                    cnt += 1.0;
                }
            }
            let mse = total_mse / cnt;
            psnr_sum += if mse < 1e-12 {
                99.0
            } else {
                10.0 * (1.0 / mse).log10()
            };
            n += 1;
        }
        let psnr = psnr_sum / n as f64;
        if psnr > best_psnr {
            best_psnr = psnr;
            best_steps = nst;
        }
        println!("    {nst:2} steps: PSNR {psnr:.2} dB");
    }
    println!("  steps-collapse: {best_steps} steps = the best ({best_psnr:.2} dB) — the straight line vs the walk");

    // ── the carriers: q4 + tern3 of the velocity head, quality re-measured
    let gram = {
        let d = trainer.aug_dim();
        let u = trainer.drag();
        let f = lift_dim;
        let mut g = vec![0f64; f * f];
        for i in 0..f {
            for j in 0..f {
                g[i * f + j] = u[i * d + j];
            }
        }
        g
    };
    let w32: Vec<f32> = flow.head.weight.iter().map(|&v| v as f32).collect();
    for (name, wq) in [
        (
            "q4",
            crate::quant::gptq::gptq_affine(&w32, DIM, lift_dim, &gram, 15, 32).wq,
        ),
        (
            "tern3",
            crate::quant::gptq::gptq_ternary(&w32, DIM, lift_dim, &gram, 3, 32).wq,
        ),
    ] {
        let qhead = LinearHead {
            in_features: lift_dim,
            out_features: DIM,
            weight: wq.iter().map(|&v| v as f64).collect(),
            bias: flow.head.bias.clone(),
        };
        // The carrier swaps only the HEAD; the lift and the norm are the same objects. `RandomLayer`
        // is not `Clone` (it is a fixed random projection, owned once), so the quantized flow is the
        // same `Flow` with its head replaced and put back — not a second copy of the lift.
        let f64_head = std::mem::replace(&mut flow.head, qhead);
        let (mut psnr_sum, mut n) = (0.0f64, 0usize);
        for tp in paths.iter().skip(n_tr).take(n_ev) {
            let img = load_scaled(tp, size);
            let mut total_mse = 0.0f64;
            let mut cnt = 0.0f64;
            for py in 0..g {
                for px in 0..g {
                    if (py * g + px) % 2 != 0 {
                        continue;
                    }
                    let x1 = patch_vec(&img, size, p, px, py);
                    let mut x = vec![0f32; DIM];
                    for d in 0..DIM {
                        x[d] = noise_s * x1[d] + (1.0 - noise_s) * gauss(&mut seed0);
                    }
                    let dt = (1.0 - noise_s) / best_steps as f32;
                    let mut s = noise_s;
                    for _ in 0..best_steps {
                        euler_step(&flow, &mut x, s, dt);
                        s += dt;
                    }
                    for d in 0..DIM {
                        let e = x[d] as f64 - x1[d] as f64;
                        total_mse += e * e;
                    }
                    cnt += 1.0;
                }
            }
            let mse = total_mse / cnt;
            psnr_sum += if mse < 1e-12 {
                99.0
            } else {
                10.0 * (1.0 / mse).log10()
            };
            n += 1;
        }
        println!(
            "  carrier {name:6}: PSNR {:.2} dB at {best_steps} steps",
            psnr_sum / n as f64
        );
        flow.head = f64_head; // restore the f64 head for the next carrier
    }
    println!(
        "  RSS {} KB | total {:.1} s",
        rss_kb(),
        t0.elapsed().as_secs_f64()
    );
    println!("──────────────────────────────────────────────────────");
}
