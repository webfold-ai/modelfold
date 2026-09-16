//! THE CRUX: train the rotor recurrence FORWARD-ONLY by the dispersion orbit (no backprop), and
//! measure it against the exact BPTT baseline on the SAME associative-recall task, from the SAME
//! init. Gap #1 of the rotor-SSM audit: rotorlm.rs is trained by backprop-through-scan; the theory
//! (Paper 1 Descent II; `QuantumClassicalIsomorphism.antithetic_recovers_gradient`) says the gradient
//! is recoverable FORWARD-ONLY from the rotor orbit. This is `experiments/dispersion/dispersion.py`'s
//! antithetic random-direction estimator ported to the rotor: g ≈ mean_i (L(p+εu_i)−L(p−εu_i))/(2ε)·u_i,
//! u_i ∈ {−1,+1}^P (the K=2 tier, +1/−1 orbit — the smallest read that sees the gradient). Only
//! `loss()` is called; `grad()` (BPTT) is used ONLY for the baseline arm.
//!
//!   cargo run --release -p modelfold --example rotor_disp -- [nbind=4] [bptt_steps=1500] [disp_steps=1500] [ndir=24] [batch=8]

use modelfold::arch::rotorlm::RotorLM;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn n(&mut self, m: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % m
    }
    fn sign(&mut self) -> f64 {
        if self.n(2) == 0 {
            -1.0
        } else {
            1.0
        }
    }
}

const NKEY: usize = 6;
const NVAL: usize = 6;
const V: usize = NKEY + NVAL;

fn seq(n: usize, rng: &mut Rng) -> (Vec<usize>, usize, usize) {
    let mut keys: Vec<usize> = (0..NKEY).collect();
    for i in (1..NKEY).rev() {
        keys.swap(i, rng.n(i + 1));
    }
    let keys = &keys[..n];
    let vals: Vec<usize> = (0..n).map(|_| NKEY + rng.n(NVAL)).collect();
    let mut t = Vec::new();
    for i in 0..n {
        t.push(keys[i]);
        t.push(vals[i]);
    }
    let qi = rng.n(n);
    t.push(keys[qi]);
    let qpos = t.len() - 1;
    t.push(vals[qi]);
    (t, qpos, qi)
}

fn argmax(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|x, y| x.1.total_cmp(y.1))
        .unwrap()
        .0
}

/// Recall accuracy, bucketed by how far back the queried binding sits (0=near, 2=FAR).
fn eval(m: &RotorLM, nbind: usize, rng: &mut Rng) -> (f64, [f64; 3], [usize; 3]) {
    let (mut ok, mut n) = (0.0, 0usize);
    let (mut bok, mut bn) = ([0.0; 3], [0usize; 3]);
    for _ in 0..400 {
        let (t, qpos, qi) = seq(nbind, rng);
        let pred = argmax(&m.predict_at(&t, qpos));
        let hit = if pred == t[qpos + 1] { 1.0 } else { 0.0 };
        ok += hit;
        n += 1;
        let b = (qi * 3 / nbind).min(2);
        bok[b] += hit;
        bn[b] += 1;
    }
    (ok / n as f64, bok, bn)
}

/// Adam step in place given a gradient.
#[allow(clippy::too_many_arguments)]
fn adam(p: &mut [f64], g: &[f64], mt: &mut [f64], vt: &mut [f64], step: i32, lr: f64) {
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let (bt, bv) = (b1.powi(step), b2.powi(step));
    for i in 0..p.len() {
        mt[i] = b1 * mt[i] + (1.0 - b1) * g[i];
        vt[i] = b2 * vt[i] + (1.0 - b2) * g[i] * g[i];
        p[i] -= lr * (mt[i] / (1.0 - bt)) / ((vt[i] / (1.0 - bv)).sqrt() + eps);
    }
}

/// Mean loss over a fixed minibatch of sequences (forward-only).
fn batch_loss(m: &RotorLM, batch: &[Vec<usize>]) -> f64 {
    batch.iter().map(|t| m.loss(t)).sum::<f64>() / batch.len() as f64
}

/// The FORWARD-ONLY dispersion gradient: antithetic ±1 orbit, `ndir` directions, over a fixed batch.
/// Returns (gradient estimate, forward-pass count). Only `loss()` is used.
fn dispersion_grad(
    m: &mut RotorLM,
    batch: &[Vec<usize>],
    ndir: usize,
    eps: f64,
    rng: &mut Rng,
) -> (Vec<f64>, usize) {
    let np = m.n_params();
    let mut g = vec![0f64; np];
    let mut u = vec![0f64; np];
    let mut fwd = 0usize;
    for _ in 0..ndir {
        for x in u.iter_mut() {
            *x = rng.sign();
        }
        for i in 0..np {
            m.p[i] += eps * u[i];
        }
        let lp = batch_loss(m, batch);
        for i in 0..np {
            m.p[i] -= 2.0 * eps * u[i];
        }
        let lm = batch_loss(m, batch);
        for i in 0..np {
            m.p[i] += eps * u[i]; // restore
        }
        fwd += 2 * batch.len();
        let coeff = (lp - lm) / (2.0 * eps);
        for i in 0..np {
            g[i] += coeff * u[i];
        }
    }
    for x in g.iter_mut() {
        *x /= ndir as f64;
    }
    (g, fwd)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nbind: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(4);
    let bptt_steps: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(1500);
    let disp_steps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(1500);
    let ndir: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(24);
    let batch: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(8);
    let seed = 0x51a7u64;

    println!(
        "rotor recall: {nbind} bindings, vocab {V}, state=layers·heads·hd² (fixed). chance {:.0}%.",
        100.0 / NVAL as f64
    );
    println!("SAME init (seed {seed:#x}); BPTT vs forward-only dispersion (ndir={ndir}, batch={batch}).\n");

    // ── BPTT baseline (the reference) ──
    {
        let mut m = RotorLM::new(V, 48, 4, 2, seed);
        let np = m.n_params();
        let (mut mt, mut vt) = (vec![0f64; np], vec![0f64; np]);
        let mut rng = Rng(0x1234);
        let t0 = Instant::now();
        for step in 1..=bptt_steps {
            let (t, _, _) = seq(nbind, &mut rng);
            let (_, g) = m.grad(&t);
            adam(&mut m.p, &g, &mut mt, &mut vt, step as i32, 3e-3);
            if step % 500 == 0 || step == bptt_steps {
                let (acc, bok, bn) = eval(&m, nbind, &mut rng);
                let d = |b: usize| {
                    if bn[b] > 0 {
                        100.0 * bok[b] / bn[b] as f64
                    } else {
                        0.0
                    }
                };
                println!(
                    "  BPTT  step {step:>5}  recall {:.0}%   near {:.0}% mid {:.0}% FAR {:.0}%",
                    acc * 100.0,
                    d(0),
                    d(1),
                    d(2)
                );
            }
        }
        println!(
            "  BPTT  done in {:.1}s ({} params)\n",
            t0.elapsed().as_secs_f64(),
            np
        );
    }

    // ── FORWARD-ONLY dispersion (the crux) ──
    {
        let mut m = RotorLM::new(V, 48, 4, 2, seed); // identical init
        let np = m.n_params();
        let (mut mt, mut vt) = (vec![0f64; np], vec![0f64; np]);
        let mut rng = Rng(0x1234); // identical data stream
        let (eps, lr) = (1e-3f64, 3e-3f64);
        let (t0, mut fwd_total) = (Instant::now(), 0usize);
        for step in 1..=disp_steps {
            let bt: Vec<Vec<usize>> = (0..batch).map(|_| seq(nbind, &mut rng).0).collect();
            let (g, fwd) = dispersion_grad(&mut m, &bt, ndir, eps, &mut rng);
            fwd_total += fwd;
            adam(&mut m.p, &g, &mut mt, &mut vt, step as i32, lr);
            if step % 250 == 0 || step == disp_steps {
                let (acc, bok, bn) = eval(&m, nbind, &mut rng);
                let d = |b: usize| {
                    if bn[b] > 0 {
                        100.0 * bok[b] / bn[b] as f64
                    } else {
                        0.0
                    }
                };
                println!("  DISP  step {step:>5}  recall {:.0}%   near {:.0}% mid {:.0}% FAR {:.0}%  ({} fwd)", acc * 100.0, d(0), d(1), d(2), fwd_total);
            }
        }
        println!(
            "  DISP  done in {:.1}s, {fwd_total} forward passes ({np} params, ndir {ndir})",
            t0.elapsed().as_secs_f64()
        );
    }
    println!("\n  crux: does forward-only dispersion reach BPTT recall? variance ∝ params is the known wall.");
}
