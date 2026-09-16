//! Surfaces — the modality surfaces measured in ONE run, on the fold primitives:
//! video (vidgen), 3D/O-Voxel (voxgen), VLA/action (action). Each surface is the same
//! lattice-fold with a different context geometry + label stream.
//!
//!   cargo run --release --example surfaces

use modelfold::media::vidgen::VidGen;
use modelfold::media::voxgen::VoxGen;
use modelfold::runtime::action::ActionModel;
use std::time::Instant;

fn rnd(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}
fn unit(s: &mut u64) -> f32 {
    (rnd(s) >> 40) as f32 / 16_777_216.0
}

// ── VIDEO: drifting-shape frames, 128², patch 4 (dim 27 = 3×3×3) ──────────────
fn gen_video(seed: u64, size: usize, frames: usize, dim: usize) -> Vec<Vec<f32>> {
    let mut s = seed.max(1);
    let mut blobs = Vec::new();
    for _ in 0..2 + (rnd(&mut s) % 3) as usize {
        blobs.push((
            unit(&mut s) * size as f32,
            unit(&mut s) * size as f32,
            (unit(&mut s) - 0.5) * 1.4,
            (unit(&mut s) - 0.5) * 1.4,
            0.08 + unit(&mut s) * 0.14,
            unit(&mut s) * 200.0 + 30.0,
        ));
    }
    let bg = (40.0 + unit(&mut s) * 120.0, 40.0 + unit(&mut s) * 120.0);
    let mut out = Vec::new();
    for _ in 0..frames {
        let mut img = vec![0u8; size * size * 3];
        for y in 0..size {
            for x in 0..size {
                let i = (y * size + x) * 3;
                let n = (unit(&mut s) - 0.5) * 14.0;
                img[i] = (bg.0 + n).clamp(0.0, 255.0) as u8;
                img[i + 1] = (bg.1 + n).clamp(0.0, 255.0) as u8;
                img[i + 2] = ((bg.0 + bg.1) * 0.5 + n).clamp(0.0, 255.0) as u8;
            }
        }
        for b in blobs.iter_mut() {
            b.0 += b.2;
            b.1 += b.3;
            if b.0 < 0.0 || b.0 > size as f32 {
                b.2 = -b.2;
            }
            if b.1 < 0.0 || b.1 > size as f32 {
                b.3 = -b.3;
            }
            let r = b.4 * size as f32;
            for y in 0..size {
                for x in 0..size {
                    let d =
                        (((x as f32 - b.0).powi(2) + (y as f32 - b.1).powi(2)).sqrt()) / r.max(1.0);
                    if d < 1.0 {
                        let k = (1.0 - d) * 0.85;
                        let i = (y * size + x) * 3;
                        img[i] = (img[i] as f32 * (1.0 - k) + b.5 * k) as u8;
                        img[i + 1] = (img[i + 1] as f32 * (1.0 - k) + (b.5 * 0.4) * k) as u8;
                    }
                }
            }
        }
        // to patch vectors (dim = 3×3×3)
        let g = size / 4;
        let p = 4;
        let mut fr = Vec::with_capacity(g * g * dim);
        for py in 0..g {
            for px in 0..g {
                for cy in 0..3 {
                    for cx in 0..3 {
                        for c in 0..3 {
                            let x = px * p + cx;
                            let y = py * p + cy;
                            fr.push(img[(y * size + x) * 3 + c] as f32 / 255.0);
                        }
                    }
                }
            }
        }
        out.push(fr);
    }
    out
}

// ── 3D: procedural shapes on a 12³ lattice, 4 SDF levels ──────────────────────
fn gen_shape(seed: u64, g: usize) -> Vec<u32> {
    let mut s = seed.max(1);
    let kind = rnd(&mut s) % 3;
    let (cx, cy, cz) = (
        unit(&mut s) * g as f32,
        unit(&mut s) * g as f32,
        unit(&mut s) * g as f32,
    );
    let r = (2.0 + unit(&mut s) * (g as f32 * 0.3)).max(1.5);
    let mut out = vec![0u32; g * g * g];
    for z in 0..g {
        for y in 0..g {
            for x in 0..g {
                let (fx, fy, fz) = (x as f32, y as f32, z as f32);
                let d: f32 = match kind {
                    0 => ((fx - cx).powi(2) + (fy - cy).powi(2) + (fz - cz).powi(2)).sqrt() - r,
                    1 => {
                        let (ex, ey, ez) = (
                            ((fx - cx).abs() - r * 0.8).max(0.0),
                            ((fy - cy).abs() - r * 0.8).max(0.0),
                            ((fz - cz).abs() - r * 0.8).max(0.0),
                        );
                        (ex * ex + ey * ey + ez * ez).sqrt()
                    }
                    _ => {
                        let r0 = r * 0.9;
                        let xy = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt();
                        ((xy - r0).powi(2) + (fz - cz).powi(2)).sqrt() - r * 0.35
                    }
                };
                out[(z * g + y) * g + x] = if d < -1.5 {
                    3
                } else if d < -0.4 {
                    2
                } else if d < 0.6 {
                    1
                } else {
                    0
                };
            }
        }
    }
    out
}

// ── ACTION: the grid task (8×8, 5 actions) ────────────────────────────────────
fn gen_episode(seed: u64) -> (Vec<u32>, u32, u32) {
    let mut s = seed.max(1);
    let n_blocks = 2 + (rnd(&mut s) % 4) as usize;
    let mut blocks = Vec::new();
    for _ in 0..n_blocks {
        blocks.push((rnd(&mut s) % 8, rnd(&mut s) % 8, rnd(&mut s) % 4));
    }
    let target_i = (rnd(&mut s) % blocks.len() as u64) as usize;
    let (tx, ty, color) = blocks[target_i];
    let color = color as u32;
    let (mut ax, mut ay) = (rnd(&mut s) % 8, rnd(&mut s) % 8);
    while blocks.iter().any(|&(x, y, _)| x == ax && y == ay) {
        ax = rnd(&mut s) % 8;
        ay = rnd(&mut s) % 8;
    }
    let action = if ax < tx {
        2
    } else if ax > tx {
        3
    } else if ay < ty {
        0
    } else if ay > ty {
        1
    } else {
        4
    };
    // the vision stream: the agent's local 3×3 cell codes (27-dim → 1 code each) — here
    // just the (ax, ay, color) as a compact code stream (the lattice is the grid)
    let mut codes = vec![ax as u32, ay as u32];
    for &(x, y, c) in &blocks {
        codes.push(x as u32 * 8 + y as u32 + c as u32 * 64);
    }
    (codes, color, action)
}

fn main() {
    let t0 = Instant::now();
    println!("──────────────────────────────────────────────────────");
    println!("SURFACES — the modality lattice-folds, measured in one run");

    // ── VIDEO ──
    let dim = 27;
    let n_tr = 40usize;
    let mut vids: Vec<Vec<Vec<f32>>> = Vec::new();
    for i in 0..50 {
        vids.push(gen_video(0xABCD + i as u64 * 0x9E37, 128, 14, dim));
    }
    let train: Vec<Vec<f32>> = vids
        .iter()
        .take(n_tr)
        .flat_map(|v| v.iter().cloned())
        .collect();
    let vg = VidGen::fold_corpus(&train, dim, 64, 4);
    let eval: Vec<Vec<f32>> = vids
        .iter()
        .skip(n_tr)
        .flat_map(|v| v.iter().cloned())
        .collect();
    let (bs, bt) = vg.bits(&eval, dim);
    println!("  VIDEO   (vidgen): spatial {bs:.3} | temporal {bt:.3} bits/code — the temporal stream wins {:.3} ({:.0}% of the spatial entropy)",
        bs - bt, 100.0 * (bs - bt) / bs.max(1e-9));
    println!(
        "          seed {:.0} KB | fold {:.2} s",
        vg.seed_bytes() as f64 / 1024.0,
        t0.elapsed().as_secs_f64()
    );

    // ── 3D / O-VOXEL ──
    let g = 12usize;
    let n_sh = 300usize;
    let shapes: Vec<Vec<u32>> = (0..n_sh)
        .map(|i| gen_shape(0x3D3D + i as u64 * 0x9E37, g))
        .collect();
    let vx = VoxGen::fold_corpus(&shapes[..n_sh * 8 / 10].to_vec(), g, 4);
    let bv = vx.bits_voxel(&shapes[n_sh * 8 / 10..].to_vec());
    println!("  VOXEL   (voxgen): {bv:.3} bits/voxel vs {:.0} uniform — {:.0}% of the shape's geometry folds",
        (4f64).log2(), 100.0 * (1.0 - bv / (4f64).log2()));
    let mid = g / 2;
    let seed_z: Vec<u32> = (0..g * g)
        .map(|i| shapes[0][(mid * g + i / g) * g + i % g])
        .collect();
    let roll = vx.roll_out(&seed_z);
    let occ = |v: &[u32]| v.iter().filter(|&&l| l >= 2).count() as f64 / v.len() as f64;
    println!(
        "          roll-out occupancy {:.0}% vs true {:.0}% | seed {:.0} KB",
        100.0 * occ(&roll),
        100.0 * occ(&shapes[0]),
        vx.seed_bytes() as f64 / 1024.0
    );

    // ── ACTION / VLA ──
    let n_ep = 400usize;
    let eps: Vec<(Vec<u32>, u32, u32)> = (0..n_ep)
        .map(|i| gen_episode(0xBEEF + i as u64 * 0x9E37))
        .collect();
    let ctx = |codes: &[u32], instr: usize| -> Vec<u32> {
        let mut v = vec![instr as u32];
        v.extend_from_slice(&codes[..codes.len().min(4)]);
        v
    };
    let am = ActionModel::fold_episodes(&eps[..n_ep * 8 / 10].to_vec(), 64, 5, 5, &ctx);
    let acc = am.accuracy(&eps[n_ep * 8 / 10..].to_vec(), &ctx);
    println!(
        "  ACTION  (action): {:.1}% held-out action accuracy (chance 20%) | seed {:.0} KB",
        100.0 * acc,
        am.seed_bytes() as f64 / 1024.0
    );
    let rewards: Vec<f64> = eps
        .iter()
        .map(|(_, _, a)| if *a != 4 { 1.0 } else { 0.2 })
        .collect();
    let am_rl = am.reward_fold(
        &eps[..n_ep * 8 / 10].to_vec(),
        &rewards[..n_ep * 8 / 10].to_vec(),
        &ctx,
        5,
    );
    let acc_rl = am_rl.accuracy(&eps[n_ep * 8 / 10..].to_vec(), &ctx);
    println!("          reward-weighted fold (the RL face): {:.1}% — the weighted merge IS the policy update",
        100.0 * acc_rl);
    println!("──────────────────────────────────────────────────────");
}
