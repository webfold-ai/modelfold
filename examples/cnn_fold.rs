//! **CNN by FoldNet** — random nonlinear features (tanh(W·x + b)) + closed-form ridge
//! readout. Each 6×6 character patch → 36 raw pixels → 256-d random projection →
//! ridge head (256→256). ALL 16 patches share weights through the SAME FoldNet
//! (one modality adapter, one hidden stack, one head). No gradient, solve once.
//!
//!   cargo run -p modelfold --release --example cnn_fold [--lines N] [--hid H] [--lam L]

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::FoldNet;
use std::time::Instant;

const VOCAB: usize = 256;
const CROP: usize = 24;

// ── Font loading ──────────────────────────────────────────────────────────────

fn font_paths() -> Vec<&'static str> {
    let candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoMono-Regular.ttf",
        "/usr/share/fonts/truetype/hack/Hack-Regular.ttf",
    ];
    candidates
        .iter()
        .filter(|p| std::path::Path::new(p).exists())
        .copied()
        .collect()
}

// ── Patch extraction ──────────────────────────────────────────────────────────

/// Render one character, return the full 24×24 crop flattened to 576 pixels.
/// This gives the model the COMPLETE character layout, not isolated patches.
fn char_pixels(font: &fontdue::Font, c: char, px: f32) -> Vec<f32> {
    let (m, cov) = font.rasterize(c, px);
    let half = (CROP as f32 / 2.0) as i32;
    let ox = half - (m.xmin + m.width as i32 / 2);
    let oy = half - (m.ymin + m.height as i32 / 2);

    let mut buf = vec![1.0f32; CROP * CROP];
    for y in 0..m.height {
        for x in 0..m.width {
            let gx = ox + x as i32;
            let gy = oy + y as i32;
            if gx >= 0 && (gx as usize) < CROP && gy >= 0 && (gy as usize) < CROP {
                let i = (gy as usize) * CROP + (gx as usize);
                let ink = 1.0 - cov[y * m.width + x] as f32 / 255.0;
                if ink < buf[i] {
                    buf[i] = ink;
                }
            }
        }
    }
    buf
}

/// Render a line of text: returns flat vec of [char0_576, char1_576, ...].
fn line_pixels(font: &fontdue::Font, text: &[u8], px: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(text.len() * CROP * CROP);
    for &c in text {
        out.extend_from_slice(&char_pixels(font, c as char, px));
    }
    out
}

// ── Random corpus ─────────────────────────────────────────────────────────────

fn random_line(seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut rng = move || -> u64 {
        s = s.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    };
    let pools: &[&[u8]] = &[
        b"etaoinshrdlucmfwypvbgkjqxz",
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        b"0123456789",
        b" ",
        b".,;:!?-'\"",
    ];
    let pool_weights = [60, 10, 10, 15, 5];
    let total_w: u64 = pool_weights.iter().sum();
    let line_len = 32 + (rng() % 33) as usize;
    let mut line = Vec::with_capacity(line_len);
    for _ in 0..line_len {
        let mut r = rng() % total_w;
        let mut pool = 0;
        while r >= pool_weights[pool] as u64 {
            r -= pool_weights[pool] as u64;
            pool += 1;
        }
        let p = pools[pool];
        line.push(p[(rng() as usize) % p.len()]);
    }
    line
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^= x >> 27;
    x.wrapping_mul(0x94D049BB133111EB)
}

// ── CER ───────────────────────────────────────────────────────────────────────

fn cer(predicted: &[u8], truth: &[u8]) -> f64 {
    if truth.is_empty() {
        return 0.0;
    }
    let (m, n) = (predicted.len(), truth.len());
    let mut prev = (0..=n).collect::<Vec<usize>>();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = if predicted[i - 1] == truth[j - 1] {
                0
            } else {
                1
            };
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n] as f64 / n as f64
}

// ── Main ──────────────────────────────────────────────────────────────────────

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_lines: usize = args
        .iter()
        .position(|a| a == "--lines")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(1000);
    let hidden: usize = args
        .iter()
        .position(|a| a == "--hid")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let lam: f64 = args
        .iter()
        .position(|a| a == "--lam")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);

    let paths = font_paths();
    assert!(paths.len() >= 3, "need ≥3 fonts; found {}", paths.len());
    let fonts: Vec<fontdue::Font> = paths
        .iter()
        .map(|p| {
            let data = std::fs::read(p).unwrap_or_else(|e| panic!("read {p}: {e}"));
            fontdue::Font::from_bytes(data, fontdue::FontSettings::default())
                .unwrap_or_else(|e| panic!("fontdue parse {p}: {e}"))
        })
        .collect();

    println!("═══ CNN by FoldNet (random features + ridge solve) ═══");
    println!("fonts:     {}", paths.join(", "));
    println!(
        "input:     {CROP}×{CROP} = {} px/char  hidden={hidden}  λ={lam}",
        CROP * CROP
    );
    println!("training:  one fold pass + one O(hidden³) solve — no gradient");
    println!();

    let n_train = n_lines * 4 / 5;
    let _n_hold = n_lines - n_train;

    // Build FoldNet: one modality (576-d full char crop), random hidden stack, ridge head
    let indim = CROP * CROP;
    let mut net = FoldNet::new(&[indim], hidden, &[hidden], VOCAB, lam, 42);

    // ── Accumulate ────────────────────────────────────────────────────────────
    let t_accum = Instant::now();
    let mut hold_data: Vec<(Vec<f32>, u8)> = Vec::new();

    for i in 0..n_lines {
        let line = random_line(i as u64);
        let h = mix(i as u64);
        let font_idx = (i % fonts.len()) as usize;
        let px = 18.0 + ((h >> 33) % 7) as f32;

        if i < n_train {
            // Fold each character as ONE 576-vec (full 24×24 crop)
            for &c in &line {
                let px_vec = char_pixels(&fonts[font_idx], c as char, px);
                let mut yoh = vec![0.0f32; VOCAB];
                yoh[c as usize] = 1.0;
                net.fold(&px_vec, &yoh, 1, 0);
            }
        } else {
            let hold_font_idx = ((font_idx + fonts.len() / 3) % fonts.len()) as usize;
            let hold_px = 18.0 + ((mix(h) >> 33) % 7) as f32;
            for &c in &line {
                let px_vec = char_pixels(&fonts[hold_font_idx], c as char, hold_px);
                hold_data.push((px_vec, c));
            }
        }
    }
    println!(
        "fold:    {} chars  [{} ms]",
        n_train,
        t_accum.elapsed().as_millis()
    );

    // ── Solve ─────────────────────────────────────────────────────────────────
    let t_solve = Instant::now();
    net.solve();
    println!("solve:   {} ms", t_solve.elapsed().as_millis());
    println!();

    // ── Evaluate per-character ───────────────────────────────────────────────
    let t_eval = Instant::now();
    let mut correct = 0usize;
    let mut total = 0usize;

    for (pixels, truth) in &hold_data {
        let pred = net.predict(pixels, 1, 0);
        if pred[0] as u8 == *truth {
            correct += 1;
        }
        total += 1;
    }
    let eval_ms = t_eval.elapsed().as_millis();
    let acc = correct as f64 / total.max(1) as f64;

    println!("─── results ───");
    println!("held-out chars:    {total}");
    println!("character accuracy: {:.2}%", acc * 100.0);
    println!(
        "eval time:         {eval_ms} ms  ({:.1} µs/char)",
        eval_ms as f64 * 1000.0 / total.max(1) as f64
    );
    println!(
        "parameters:        random features (frozen) + {} ridge weights",
        VOCAB * hidden
    );
    println!();

    // ── Line-level CER (skip for simplicity — per-char accuracy is cleaner) ──
}
