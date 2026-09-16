//! The coupling (γ,θ) as a STRUCTURALLY DERIVED schedule (formula on head index, RoPE/HiPPO-style
//! octave spacing — zero fitting, zero search) + the closed-form ridge fold for the readout (zero
//! BPTT, zero dispersion). ONE operation throughout: `step_hidden` streamed once, accumulating the
//! Gram/boundary; the coupling never touched by gradient anything. Tests whether "every variable
//! finds itself" (derive θ,γ by formula, not fit-by-iteration) beats the random-coupling FOLD
//! plateau (`rotor_capacity_sweep.rs` measured ~5.83-5.87 bits/char, flat past d≈64) — honest
//! comparison against `rotor_charlm.rs`'s BPTT number (3.3965), no matter which way it comes out.
//!
//!   cargo run --release -p modelfold --example rotor_rope_fold -- [d=32] [fold_chars=200000]
//!   env: NS_DATA (default tinyshakespeare)

use modelfold::rotorlm::RotorLM;
use std::f64::consts::PI;
use std::time::Instant;

const LN2: f64 = std::f64::consts::LN_2;

fn solve_spd(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut l = vec![0f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut s = a[i * d + j];
            for k in 0..j {
                s -= l[i * d + k] * l[j * d + k];
            }
            l[i * d + j] = if i == j {
                s.max(1e-12).sqrt()
            } else {
                s / l[j * d + j]
            };
        }
    }
    let mut y = vec![0f64; d];
    for i in 0..d {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * d + k] * y[k];
        }
        y[i] = s / l[i * d + i];
    }
    let mut x = vec![0f64; d];
    for i in (0..d).rev() {
        let mut s = y[i];
        for k in i + 1..d {
            s -= l[k * d + i] * x[k];
        }
        x[i] = s / l[i * d + i];
    }
    x
}

/// The structural (not fit) coupling schedule: octave-spaced angular velocity + matched retention,
/// same spirit as RoPE's geometric frequency schedule / HiPPO's fixed multi-timescale decay bank.
/// head 0: fast rotation, short memory. head H-1: slow rotation, long memory.
fn structural_coupling(h: usize, hh: usize) -> (f64, f64) {
    let theta = (PI / 2.0) / 2f64.powi(hh as i32);
    let gate = 1.0 - 1.0 / 2f64.powi((hh + 1) as i32);
    let _ = h;
    (theta, gate)
}

fn fold_fit(
    v: usize,
    d: usize,
    h: usize,
    layers: usize,
    seed: u64,
    fold_ids: &[usize],
    derive_coupling: bool,
) -> RotorLM {
    let mut m = RotorLM::new(v, d, h, layers, seed);
    if derive_coupling {
        for l in 0..layers {
            for hh in 0..h {
                let (theta, gate) = structural_coupling(h, hh);
                m.set_head_coupling(l, hh, theta, gate);
            }
        }
    }
    let uoff = m.unembed_offset();
    let (mut g, mut b) = (vec![0f64; d * d], vec![0f64; v * d]);
    let mut st = m.decode_state();
    let mut hv = m.step_hidden(&mut st, fold_ids[0]);
    for t in 0..fold_ids.len() - 1 {
        let y = fold_ids[t + 1];
        for i in 0..d {
            for j in 0..d {
                g[i * d + j] += hv[i] * hv[j];
            }
            b[y * d + i] += hv[i];
        }
        hv = m.step_hidden(&mut st, fold_ids[t + 1]);
    }
    let lam = 1e-2;
    for i in 0..d {
        g[i * d + i] += lam;
    }
    for c in 0..v {
        let u_c = solve_spd(&g, &b[c * d..(c + 1) * d], d);
        for j in 0..d {
            m.p[uoff + c * d + j] = u_c[j];
        }
    }
    m
}

fn bits_per_char(m: &RotorLM, windows: &[Vec<usize>]) -> f64 {
    let mut nats = 0.0;
    let mut n = 0usize;
    for w in windows {
        nats += m.loss(w);
        n += w.len() - 1;
    }
    nats / n as f64 / LN2
}

fn main() {
    let d: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let fold_chars: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000);

    let path = std::env::var("NS_DATA")
        .unwrap_or_else(|_| "/home/socol/models/data/tinyshakespeare.txt".into());
    let text = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut seen = [false; 256];
    for &b in &text {
        seen[b as usize] = true;
    }
    let chars: Vec<u8> = (0..256).filter(|&i| seen[i]).map(|i| i as u8).collect();
    let mut stoi = [0usize; 256];
    for (i, &c) in chars.iter().enumerate() {
        stoi[c as usize] = i;
    }
    let ids: Vec<usize> = text.iter().map(|&b| stoi[b as usize]).collect();
    let v = chars.len();
    let split = ids.len() * 9 / 10;
    let (train, held) = (&ids[..split], &ids[split..]);
    let seq = 48usize;
    let n_eval = 64usize;
    let eval_windows: Vec<Vec<usize>> = (0..n_eval)
        .map(|i| held[i * seq..(i * seq + seq).min(held.len())].to_vec())
        .filter(|w| w.len() > 2)
        .collect();
    let fold_ids = &train[..fold_chars.min(train.len())];

    let (h, layers, seed) = (4usize, 2usize, 0x5eedu64);
    println!("rotor coupling: STRUCTURALLY DERIVED (θ,γ by formula on head index) vs RANDOM, readout by closed-form ridge fold either way — zero BPTT.");
    println!(
        "vocab {v}, fold over {} train chars, {} held-out windows, d={d}\n",
        fold_ids.len(),
        eval_windows.len()
    );
    for hh in 0..h {
        let (th, ga) = structural_coupling(h, hh);
        println!("  head {hh}: theta={th:.4} rad/step, gate(retention)={ga:.4}");
    }
    println!();

    let t0 = Instant::now();
    let m_rand = fold_fit(v, d, h, layers, seed, fold_ids, false);
    let bits_rand = bits_per_char(&m_rand, &eval_windows);
    println!(
        "  RANDOM coupling + ridge readout:      held {bits_rand:.4} bits/char ({:.1}s)",
        t0.elapsed().as_secs_f64()
    );

    let t1 = Instant::now();
    let m_struct = fold_fit(v, d, h, layers, seed, fold_ids, true);
    let bits_struct = bits_per_char(&m_struct, &eval_windows);
    println!(
        "  DERIVED coupling + ridge readout:      held {bits_struct:.4} bits/char ({:.1}s)",
        t1.elapsed().as_secs_f64()
    );

    println!("\n  reference (from rotor_charlm.rs, same data/split): BPTT (gradient-fit coupling+readout) reached 3.3965 bits/char.");
    println!(
        "  {}",
        if bits_struct < bits_rand {
            "structurally-derived coupling helps over random -- real, but report the remaining gap to BPTT honestly, not close it in prose."
        } else {
            "structurally-derived coupling did NOT beat random here -- an honest miss, not a win to dress up."
        }
    );
}
