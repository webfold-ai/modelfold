//! The rotor as the SHORT-TERM WORKSPACE, on its ACTUAL job: char-level sequential coherence
//! (bits/char on real text), NOT needle recall (that is long-term memory's job — a separate sparse
//! store). Here the SO(2) rotation HELPS: it encodes sequential/positional structure, which is what a
//! working-memory carry is for. We compare forward-only DISPERSION training (the {−1,+1} antithetic
//! orbit, only `loss()`) against the exact BPTT baseline, from the SAME init — the honest crux for the
//! rotor on the task it is built for.
//!
//!   cargo run --release -p modelfold --example rotor_charlm -- [d=32] [seq=48] [bptt_steps=3000] [disp_steps=800] [ndir=24] [batch=4]
//!   env: NS_DATA (default tinyshakespeare)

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

const LN2: f64 = std::f64::consts::LN_2;

fn adam(p: &mut [f64], g: &[f64], mt: &mut [f64], vt: &mut [f64], step: i32, lr: f64) {
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let (bt, bv) = (b1.powi(step), b2.powi(step));
    for i in 0..p.len() {
        mt[i] = b1 * mt[i] + (1.0 - b1) * g[i];
        vt[i] = b2 * vt[i] + (1.0 - b2) * g[i] * g[i];
        p[i] -= lr * (mt[i] / (1.0 - bt)) / ((vt[i] / (1.0 - bv)).sqrt() + eps);
    }
}

/// Held-out bits/char over fixed windows (teacher-forced, forward-only).
fn bits_per_char(m: &RotorLM, windows: &[Vec<usize>]) -> f64 {
    let mut nats = 0.0;
    let mut n = 0usize;
    for w in windows {
        nats += m.loss(w);
        n += w.len() - 1;
    }
    nats / n as f64 / LN2
}

/// Forward-only dispersion gradient: antithetic ±1 orbit, `ndir` dirs over a fixed batch. Only `loss()`.
fn dispersion_grad(
    m: &mut RotorLM,
    batch: &[Vec<usize>],
    ndir: usize,
    eps: f64,
    rng: &mut Rng,
) -> Vec<f64> {
    let np = m.n_params();
    let mut g = vec![0f64; np];
    let mut u = vec![0f64; np];
    let bl = |m: &RotorLM| batch.iter().map(|t| m.loss(t)).sum::<f64>() / batch.len() as f64;
    for _ in 0..ndir {
        for x in u.iter_mut() {
            *x = rng.sign();
        }
        for i in 0..np {
            m.p[i] += eps * u[i];
        }
        let lp = bl(m);
        for i in 0..np {
            m.p[i] -= 2.0 * eps * u[i];
        }
        let lm = bl(m);
        for i in 0..np {
            m.p[i] += eps * u[i];
        }
        let coeff = (lp - lm) / (2.0 * eps);
        for i in 0..np {
            g[i] += coeff * u[i];
        }
    }
    for x in g.iter_mut() {
        *x /= ndir as f64;
    }
    g
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(32);
    let seq: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(48);
    let bptt_steps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(3000);
    let disp_steps: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(800);
    let ndir: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(24);
    let batch: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(4);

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
    // fixed held-out eval windows.
    let n_eval = 64usize;
    let eval_windows: Vec<Vec<usize>> = (0..n_eval)
        .map(|i| held[i * seq..(i * seq + seq).min(held.len())].to_vec())
        .filter(|w| w.len() > 2)
        .collect();

    let layers: usize = a.get(7).and_then(|s| s.parse().ok()).unwrap_or(2);
    let seed = 0x5eedu64;
    let h = 4;
    let mk = || RotorLM::new(v, d, h, layers, seed);
    let np = mk().n_params();
    println!(
        "rotor char-LM (STM/workspace): vocab {v}, d {d}, h {h}, L 2, seq {seq} | {np} params"
    );
    println!(
        "data {path}: {} train / {} held chars | SAME init (seed {seed:#x})\n",
        train.len(),
        held.len()
    );
    let base = bits_per_char(&mk(), &eval_windows);
    println!("  init (untrained) held bits/char: {base:.4}\n");

    let mut rng = Rng(0xc0ffee);
    let win = |rng: &mut Rng| -> Vec<usize> {
        let s = rng.n(train.len() - seq - 1);
        train[s..s + seq].to_vec()
    };

    // ── BPTT baseline ──
    {
        let mut m = mk();
        let (mut mt, mut vt) = (vec![0f64; np], vec![0f64; np]);
        let t0 = Instant::now();
        for step in 1..=bptt_steps {
            let t = win(&mut rng);
            let (_, g) = m.grad(&t);
            adam(&mut m.p, &g, &mut mt, &mut vt, step as i32, 3e-3);
            if step % 500 == 0 || step == bptt_steps {
                println!(
                    "  BPTT  step {step:>5}  held {:.4} bits/char",
                    bits_per_char(&m, &eval_windows)
                );
            }
        }
        let fp = bits_per_char(&m, &eval_windows);
        println!(
            "  BPTT  done in {:.1}s | fp held {fp:.4} bits/char",
            t0.elapsed().as_secs_f64()
        );
        // ── coherence: streaming generation (temperature-sampled via the O(1) carry) ──
        {
            let mut rg = Rng(0x9e3779b9);
            let seed_b = b"The ";
            let mut st = m.decode_state();
            let mut cur = stoi[seed_b[0] as usize];
            let mut lg = m.step(&mut st, cur);
            for &b in &seed_b[1..] {
                cur = stoi[b as usize];
                lg = m.step(&mut st, cur);
            }
            let mut out: Vec<u8> = seed_b.to_vec();
            let temp = 0.7f64;
            for _ in 0..220 {
                // temperature softmax sample
                let mx = lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = lg.iter().map(|&l| ((l - mx) / temp).exp()).collect();
                let z: f64 = ex.iter().sum();
                let r = (rg.n(1_000_000) as f64 / 1e6) * z;
                let (mut acc, mut nxt) = (0.0, 0usize);
                for (i, &e) in ex.iter().enumerate() {
                    acc += e;
                    if r <= acc {
                        nxt = i;
                        break;
                    }
                }
                out.push(chars[nxt]);
                lg = m.step(&mut st, nxt);
            }
            println!("  sample (T=0.7): {:?}", String::from_utf8_lossy(&out));
        }
        // ── #2 TERNARY (TernaryDP4A): quantize the projections to {-1,0,+1}·scale; rotor + emb stay fp ──
        if bptt_steps > 0 {
            let tq = m.ternarize(32);
            let tb = bits_per_char(&tq, &eval_windows);
            // confirm streaming decode stays EXACT on the ternary weights (rotor_stream_exact holds).
            let probe: Vec<usize> = (0..24).map(|i| (i * 7) % v).collect();
            let mut stt = tq.decode_state();
            let mut max_dev = 0.0f64;
            for t in 0..probe.len() - 1 {
                let lg = tq.step(&mut stt, probe[t]);
                let full = tq.predict_at(&probe, t);
                let mx = lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = lg.iter().map(|&l| (l - mx).exp()).sum();
                for (a, b) in lg.iter().map(|&l| (l - mx).exp() / z).zip(&full) {
                    max_dev = max_dev.max((a - b).abs());
                }
            }
            println!("  TERN-naive (weight-MSE) held {tb:.4} bits/char | Δ {:+.4} vs fp | streaming exact dev {max_dev:.1e}", tb - fp);
            // the RIGHT distortion: GPTQ error-feedback on the projections' input Grams (function-aware).
            let calib: Vec<usize> = train[..seq * 64].to_vec();
            let gq = m.ternarize_gptq(&calib, 32);
            let gb = bits_per_char(&gq, &eval_windows);
            println!("  TERN-gptq  (‖X(W−Ŵ)‖²) held {gb:.4} bits/char | Δ {:+.4} vs fp  ← the right distortion", gb - fp);
        }
        println!();
    }

    // ── forward-only dispersion ──
    {
        let mut m = mk(); // identical init
        let (mut mt, mut vt) = (vec![0f64; np], vec![0f64; np]);
        let t0 = Instant::now();
        for step in 1..=disp_steps {
            let bt: Vec<Vec<usize>> = (0..batch).map(|_| win(&mut rng)).collect();
            let g = dispersion_grad(&mut m, &bt, ndir, 1e-3, &mut rng);
            adam(&mut m.p, &g, &mut mt, &mut vt, step as i32, 3e-3);
            if step % 100 == 0 || step == disp_steps {
                println!(
                    "  DISP  step {step:>5}  held {:.4} bits/char  ({} fwd)",
                    bits_per_char(&m, &eval_windows),
                    step * ndir * 2 * batch
                );
            }
        }
        println!(
            "  DISP  done in {:.1}s ({ndir} dirs, batch {batch})",
            t0.elapsed().as_secs_f64()
        );
    }
    println!("\n  crux: does forward-only dispersion track BPTT on the rotor's OWN job (sequential bits/char)?");
    println!("  lower = better; init is the floor. This is the workspace metric, not recall (that is LTM).");
}
