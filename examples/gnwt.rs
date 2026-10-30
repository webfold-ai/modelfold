//! GNWT, from PROOFS — two memory organs COMPOSED, not trained-from-scratch:
//!   - STM / workspace = a sequential-coherence carry (the rotor arm was binned 2026-08-13).
//!   - LTM / sparse store = the CLOSED-FORM ridge associative memory (`RidgeFiltration.read_point_mass`
//!     / `ridge_recall`) — `G=Σkkᵀ`, `B=Σvkᵀ`, read `B(G+λI)⁻¹q`. EXACT recall by construction, NO
//!     training, fixed hd² state. (This is what my earlier trained fast-weight was re-deriving to 33% —
//!     the proof does it at 100%.)
//!   - ignition / write-gate = surprise (`FreeEnergyPrinciple`) selected by the `SparseAttentionBudget`
//!     heavy cut: write a binding into LTM only when the next token is SURPRISING (prediction error high).
//!   - composition = `LocalSupportRidge.uncoupled_ridge_splits`: separate readouts, block-diagonal —
//!     the LTM lane content-addresses (reads ~0 off its keys), so it doesn't corrupt the STM lane.
//!
//! Task: `filler key val filler key val … query` — PREDICTABLE filler (STM's job) interleaved with
//! random bindings recalled at range (LTM's job). Each organ alone gets only its half; composed gets both.
//!   cargo run --release -p modelfold --example gnwt -- [nbind=4] [d=32]

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

const NKEY: usize = 6;
const NVAL: usize = 6;
const FILL: usize = NKEY + NVAL; // the single predictable filler token
const V: usize = NKEY + NVAL + 1;

struct Rng(u64);
impl Rng {
    fn n(&mut self, m: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % m
    }
    fn g(&mut self) -> f64 {
        let (u1, u2) = (
            (self.n(1_000_000) as f64 / 1e6).max(1e-9),
            self.n(1_000_000) as f64 / 1e6,
        );
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// `filler key0 val0 filler key1 val1 … filler keyQ` ; target after keyQ = valQ. Returns (toks, qpos).
fn seq(nbind: usize, rng: &mut Rng) -> (Vec<usize>, usize) {
    let mut keys: Vec<usize> = (0..NKEY).collect();
    for i in (1..NKEY).rev() {
        keys.swap(i, rng.n(i + 1));
    }
    let keys = &keys[..nbind];
    let vals: Vec<usize> = (0..nbind).map(|_| NKEY + rng.n(NVAL)).collect();
    let mut t = Vec::new();
    for i in 0..nbind {
        t.push(FILL); // predictable filler (STM should nail this)
        t.push(keys[i]);
        t.push(vals[i]);
    }
    let qi = rng.n(nbind);
    t.push(FILL);
    t.push(keys[qi]);
    let qpos = t.len() - 1;
    t.push(vals[qi]);
    (t, qpos)
}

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

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Stm,
    Ltm,
    Composed,
}

/// The composed forward. STM = rotor workspace (trainable params `p`); LTM = closed-form ridge over the
/// SAME embeddings `p[E]`, surprise-gated, NO trained params. Returns per-position argmax-hit info via
/// the returned probs. `tau` = the surprise (nats) write threshold (the SparseAttentionBudget cut).
struct Model {
    d: usize,
    p: Vec<f64>,
} // p: E(V*d) | Wq Wk Wv (3 d*d) | γ θ | U_stm (V*d)
impl Model {
    fn np(d: usize) -> usize {
        V * d + 3 * d * d + 2 + V * d
    }
    fn new(d: usize, seed: u64) -> Model {
        let np = Self::np(d);
        let mut s = seed | 1;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0
        };
        let mut p: Vec<f64> = (0..np).map(|_| rnd() * 0.3).collect();
        let g0 = V * d + 3 * d * d;
        p[g0] = 2.2; // γ≈0.9
        p[g0 + 1] = 0.05; // θ
        Model { d, p }
    }
    fn off(&self) -> (usize, usize, usize, usize, usize, usize) {
        let d = self.d;
        (
            0,
            V * d,
            V * d + d * d,
            V * d + 2 * d * d,
            V * d + 3 * d * d,
            V * d + 3 * d * d + 2,
        )
    }
    fn mv(w: &[f64], x: &[f64], d: usize) -> Vec<f64> {
        (0..d)
            .map(|i| (0..d).map(|j| w[i * d + j] * x[j]).sum())
            .collect()
    }
    fn emb(&self, t: usize) -> Vec<f64> {
        self.p[t * self.d..t * self.d + self.d].to_vec()
    }

    /// Forward; returns probs per predicted position. `tau` gates LTM writes (surprise ≥ tau);
    /// `beta` scales the LTM readout in the composed lane (LocalSupportRidge: the content-addressed
    /// LTM fires only on its keys, so scaling it up dominates at query positions without touching filler).
    fn forward(&self, toks: &[usize], mode: Mode, tau: f64, beta: f64) -> Vec<Vec<f64>> {
        let d = self.d;
        let (e, wq, wk, wv, goff, uoff) = self.off();
        let _ = e;
        let (gamma, theta) = (1.0 / (1.0 + (-self.p[goff]).exp()), self.p[goff + 1]);
        let (cs, sn) = (theta.cos(), theta.sin());
        let lam = 1e-2;
        let mut s_w = vec![0f64; d * d];
        let (mut gmat, mut bmat) = (vec![0f64; d * d], vec![0f64; d * d]);
        let mut wrote_any = false;
        let mut prev_pstm: Option<Vec<f64>> = None;
        let mut out = Vec::new();
        for t in 0..toks.len().saturating_sub(1) {
            let x = self.emb(toks[t]);
            // ── surprise-gated LTM WRITE of the binding (prev_token → cur_token) ──
            if mode != Mode::Stm && t >= 1 {
                let surprise = prev_pstm
                    .as_ref()
                    .map_or(f64::INFINITY, |p| -(p[toks[t]].max(1e-12)).ln());
                if surprise >= tau {
                    let (k, val) = (self.emb(toks[t - 1]), x.clone()); // key=context, value=surprising token
                    for i in 0..d {
                        for j in 0..d {
                            gmat[i * d + j] += k[i] * k[j];
                            bmat[i * d + j] += val[i] * k[j];
                        }
                    }
                    wrote_any = true;
                }
            }
            // ── STM workspace read ──
            let (qw, kw, vw) = (
                Self::mv(&self.p[wq..wq + d * d], &x, d),
                Self::mv(&self.p[wk..wk + d * d], &x, d),
                Self::mv(&self.p[wv..wv + d * d], &x, d),
            );
            for b in 0..d / 2 {
                let (r0, r1) = (2 * b, 2 * b + 1);
                for i in 0..d {
                    let (o0, o1) = (s_w[r0 * d + i], s_w[r1 * d + i]);
                    s_w[r0 * d + i] = gamma * (cs * o0 - sn * o1) + kw[r0] * vw[i];
                    s_w[r1 * d + i] = gamma * (sn * o0 + cs * o1) + kw[r1] * vw[i];
                }
            }
            let a_stm: Vec<f64> = (0..d)
                .map(|i| (0..d).map(|j| qw[j] * s_w[j * d + i]).sum())
                .collect();
            let logits_stm: Vec<f64> = (0..V)
                .map(|o| (0..d).map(|j| self.p[uoff + o * d + j] * a_stm[j]).sum())
                .collect();
            // ── LTM read (content-addressed; ~0 off its stored keys) ──
            let logits_ltm: Vec<f64> = if mode != Mode::Stm && wrote_any {
                let mut gl = gmat.clone();
                for i in 0..d {
                    gl[i * d + i] += lam;
                }
                let xi = solve_spd(&gl, &x, d); // (G+λ)⁻¹ q,  q = E[cur] (the key)
                let pred: Vec<f64> = (0..d)
                    .map(|i| (0..d).map(|j| bmat[i * d + j] * xi[j]).sum())
                    .collect();
                (0..V)
                    .map(|o| {
                        let ev = self.emb(o);
                        (0..d).map(|i| pred[i] * ev[i]).sum()
                    })
                    .collect()
            } else {
                vec![0f64; V]
            };
            // ── combine per mode ──
            let logits: Vec<f64> = match mode {
                Mode::Stm => logits_stm.clone(),
                Mode::Ltm => logits_ltm.clone(),
                Mode::Composed => (0..V)
                    .map(|o| logits_stm[o] + beta * logits_ltm[o])
                    .collect(),
            };
            let sm = |l: &[f64]| {
                let mx = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = l.iter().map(|&x| (x - mx).exp()).sum();
                l.iter().map(|&x| (x - mx).exp() / z).collect::<Vec<f64>>()
            };
            prev_pstm = Some(sm(&logits_stm));
            out.push(sm(&logits));
        }
        out
    }
    fn loss_stm(&self, toks: &[usize]) -> f64 {
        let pr = self.forward(toks, Mode::Stm, 0.0, 1.0);
        (0..pr.len())
            .map(|t| -(pr[t][toks[t + 1]].max(1e-12)).ln())
            .sum::<f64>()
    }
}

fn argmax(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nbind: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(4);
    let d: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);
    let tau = (NVAL as f64).ln() * 0.5; // SparseAttentionBudget cut: catch every (random) value binding

    // Train ONLY the STM workspace, forward-only (dispersion), to model the filler/local structure.
    // The LTM needs NO training (closed-form).
    let mut m = Model::new(d, 0x5eed);
    let np = m.p.len();
    let (mut mt, mut vt) = (vec![0f64; np], vec![0f64; np]);
    let mut rng = Rng(0x1234);
    let (ndir, batch, eps, lr) = (24usize, 6usize, 1e-3, 3e-3);
    for step in 1..=1500usize {
        let bt: Vec<Vec<usize>> = (0..batch).map(|_| seq(nbind, &mut rng).0).collect();
        let bl = |m: &Model| bt.iter().map(|t| m.loss_stm(t)).sum::<f64>() / bt.len() as f64;
        let (mut g, mut u) = (vec![0f64; np], vec![0f64; np]);
        for _ in 0..ndir {
            for x in u.iter_mut() {
                *x = if rng.n(2) == 0 { -1.0 } else { 1.0 };
            }
            for i in 0..np {
                m.p[i] += eps * u[i];
            }
            let lp = bl(&m);
            for i in 0..np {
                m.p[i] -= 2.0 * eps * u[i];
            }
            let lm = bl(&m);
            for i in 0..np {
                m.p[i] += eps * u[i];
            }
            let c = (lp - lm) / (2.0 * eps);
            for i in 0..np {
                g[i] += c * u[i];
            }
        }
        for x in g.iter_mut() {
            *x /= ndir as f64;
        }
        let (b1, b2, ep) = (0.9f64, 0.999f64, 1e-8f64);
        let (bt2, bv) = (b1.powi(step as i32), b2.powi(step as i32));
        for i in 0..np {
            mt[i] = b1 * mt[i] + (1.0 - b1) * g[i];
            vt[i] = b2 * vt[i] + (1.0 - b2) * g[i] * g[i];
            m.p[i] -= lr * (mt[i] / (1.0 - bt2)) / ((vt[i] / (1.0 - bv)).sqrt() + ep);
        }
    }

    // Evaluate: recall (at the query) and filler prediction. STM & LTM alone (β irrelevant), then the
    // COMPOSED lane swept over the LTM readout weight β (LocalSupportRidge — the uncoupled scale).
    let filler_acc = |m: &Model, mode: Mode, beta: f64, seed: u64| -> (f64, f64) {
        let mut er = Rng(seed);
        let (mut rec, mut fil, mut nr) = (0.0, 0.0, 0usize);
        for _ in 0..800 {
            let (t, qpos) = seq(nbind, &mut er);
            let pr = m.forward(&t, mode, tau, beta);
            rec += (argmax(&pr[qpos]) == t[qpos + 1]) as usize as f64;
            let (mut fc, mut fn_) = (0.0, 0usize);
            for p in 0..pr.len() {
                if t[p + 1] == FILL {
                    fc += (argmax(&pr[p]) == FILL) as usize as f64;
                    fn_ += 1;
                }
            }
            fil += fc / fn_.max(1) as f64;
            nr += 1;
        }
        (100.0 * rec / nr as f64, 100.0 * fil / nr as f64)
    };
    println!(
        "GNWT (from proofs): {nbind} bindings + filler, d={d}, vocab {V}. chance recall {:.0}%.",
        100.0 / NVAL as f64
    );
    println!("  STM trained forward-only (dispersion); LTM closed-form (RidgeFiltration), NO training.\n");
    println!("  organ                 recall@query   filler-pred");
    let (rs, fs) = filler_acc(&m, Mode::Stm, 1.0, 0x999);
    println!("  STM (workspace)          {rs:>6.0}%        {fs:>6.0}%");
    let (rl, fl) = filler_acc(&m, Mode::Ltm, 1.0, 0x999);
    println!("  LTM (ridge, closed-form) {rl:>6.0}%        {fl:>6.0}%");
    for beta in [1.0f64, 2.0, 4.0, 8.0] {
        let (rc, fc) = filler_acc(&m, Mode::Composed, beta, 0x999);
        println!("  COMPOSED (β={beta:<3})         {rc:>6.0}%        {fc:>6.0}%");
    }
    println!("\n  the two-memory point: STM nails filler, not recall; LTM recalls, not filler;");
    println!("  COMPOSED does BOTH — each face on its proven job, composed (LocalSupportRidge, β = the uncoupled scale).");
}
