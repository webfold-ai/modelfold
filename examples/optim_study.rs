//! Optimizer study at small CPU scale (see docs/OPTIMIZER-STUDY.md).
//!
//! Self-contained: f32 dense kernels, Newton-Schulz copied from `arch::nullseed::core::newton_schulz`
//! (not public at the crate root), a Dion-style low-rank power-iteration orthonormalizer written from
//! microsoft/dion `dion/dion_simple.py` + `dion/dion.py`, and a Gram-preconditioned optimizer after
//! `fold_optimizer.py`. No std collections; results are plain Vecs.
//!
//!   cargo run --release --example optim_study -- part1            # lstsq benchmark (parts 1+2), markdown on stdout
//!   cargo run --release --example optim_study -- part3 <enwik8> [budget_secs] [train_slice_bytes]
//!
//! Part 1 is untimed and parallel over (config, seed). Part 3 is single-threaded and wall-clock
//! budgeted; run it under `flock` so only one measurement runs at a time.
#![allow(missing_docs)]
// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use rayon::prelude::*;
use std::time::Instant;

// ---------------------------------------------------------------- rng
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03);
        for _ in 0..4 {
            r.next();
        }
        r
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn unif(&mut self) -> f32 {
        ((self.next() >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.unif();
        let u2 = self.unif();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn shuffle(&mut self, v: &mut [usize]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

// ---------------------------------------------------------------- kernels (row-major f32)
/// c(m×n) = a(m×k)·b(k×n)
fn mm_nn(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let crow = &mut c[i * n..(i + 1) * n];
        crow.fill(0.0);
        for j in 0..k {
            let aij = a[i * k + j];
            let brow = &b[j * n..(j + 1) * n];
            for (o, &bv) in crow.iter_mut().zip(brow) {
                *o += aij * bv;
            }
        }
    }
}
fn transpose(a: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut o = vec![0f32; r * c];
    for i in 0..r {
        for j in 0..c {
            o[j * r + i] = a[i * c + j];
        }
    }
    o
}
/// c(m×n) = a(m×k)·b(n×k)ᵀ
fn mm_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    let bt = transpose(b, n, k);
    mm_nn(a, &bt, c, m, k, n);
}
/// c(m×n) = a(k×m)ᵀ·b(k×n)
fn mm_tn(a: &[f32], b: &[f32], c: &mut [f32], k: usize, m: usize, n: usize) {
    c[..m * n].fill(0.0);
    for kk in 0..k {
        let brow = &b[kk * n..(kk + 1) * n];
        for i in 0..m {
            let aki = a[kk * m + i];
            let crow = &mut c[i * n..(i + 1) * n];
            for (o, &bv) in crow.iter_mut().zip(brow) {
                *o += aki * bv;
            }
        }
    }
}
fn fro(a: &[f32]) -> f32 {
    a.iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt() as f32
}

/// Newton-Schulz orthogonalization: verbatim algorithm of `arch::nullseed::core::newton_schulz`
/// (5 steps, quintic 3.4445 / -4.7750 / 2.0315, Frobenius pre-scale, smaller-dimension Gram).
fn newton_schulz(b: &[f32], m: usize, n: usize) -> Vec<f32> {
    const STEPS: usize = 5;
    const A: f32 = 3.4445;
    const B: f32 = -4.7750;
    const C: f32 = 2.0315;
    let f = b.iter().map(|&v| v * v).sum::<f32>().sqrt() + 1e-7;
    let tr = m > n;
    let (r, cc) = if tr { (n, m) } else { (m, n) };
    let mut x = if tr { transpose(b, m, n) } else { b.to_vec() };
    for v in x.iter_mut() {
        *v /= f;
    }
    let mut gram = vec![0f32; r * r];
    let mut poly = vec![0f32; r * r];
    let mut bx = vec![0f32; r * cc];
    for _ in 0..STEPS {
        mm_nt(&x, &x, &mut gram, r, cc, r);
        mm_nn(&gram, &gram, &mut poly, r, r, r);
        for i in 0..r * r {
            poly[i] = B * gram[i] + C * poly[i];
        }
        mm_nn(&poly, &x, &mut bx, r, r, cc);
        for i in 0..r * cc {
            x[i] = A * x[i] + bx[i];
        }
    }
    if tr {
        transpose(&x, r, cc)
    } else {
        x
    }
}

/// Thin Householder QR: returns Q (m×r, orthonormal columns), m >= r. f64 internally.
fn qr_q(p: &[f32], m: usize, r: usize) -> Vec<f32> {
    debug_assert!(m >= r);
    let mut a: Vec<f64> = p.iter().map(|&v| v as f64).collect();
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(r);
    for j in 0..r {
        let mut v: Vec<f64> = (j..m).map(|i| a[i * r + j]).collect();
        let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm < 1e-300 {
            vs.push(vec![0.0; m - j]);
            continue;
        }
        let alpha = if v[0] >= 0.0 { -nrm } else { nrm };
        v[0] -= alpha;
        let vn = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if vn < 1e-300 {
            vs.push(vec![0.0; m - j]);
            continue;
        }
        for x in v.iter_mut() {
            *x /= vn;
        }
        for c in j..r {
            let mut d = 0.0;
            for i in j..m {
                d += v[i - j] * a[i * r + c];
            }
            for i in j..m {
                a[i * r + c] -= 2.0 * v[i - j] * d;
            }
        }
        vs.push(v);
    }
    let mut q = vec![0f64; m * r];
    for i in 0..r {
        q[i * r + i] = 1.0;
    }
    for j in (0..r).rev() {
        let v = &vs[j];
        for c in 0..r {
            let mut d = 0.0;
            for i in j..m {
                d += v[i - j] * q[i * r + c];
            }
            for i in j..m {
                q[i * r + c] -= 2.0 * v[i - j] * d;
            }
        }
    }
    q.into_iter().map(|x| x as f32).collect()
}

/// Cholesky factor (lower) of symmetric PD `a` (n×n, f64); None if not PD.
fn chol(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 1e-300 {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    Some(l)
}
/// Solve (L Lᵀ) X = B, B is n×nrhs row-major (f64), in place.
fn chol_solve(l: &[f64], n: usize, b: &mut [f64], nrhs: usize) {
    for i in 0..n {
        for k in 0..i {
            let f = l[i * n + k];
            for c in 0..nrhs {
                b[i * nrhs + c] -= f * b[k * nrhs + c];
            }
        }
        let d = l[i * n + i];
        for c in 0..nrhs {
            b[i * nrhs + c] /= d;
        }
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            let f = l[k * n + i];
            for c in 0..nrhs {
                b[i * nrhs + c] -= f * b[k * nrhs + c];
            }
        }
        let d = l[i * n + i];
        for c in 0..nrhs {
            b[i * nrhs + c] /= d;
        }
    }
}

// ---------------------------------------------------------------- shared optimizer pieces
struct AdamW {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}
impl AdamW {
    fn new(n: usize) -> Self {
        AdamW {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }
    fn step(&mut self, p: &mut [f32], g: &[f32], lr: f32, wd: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        self.t += 1;
        let c1 = 1.0 - B1.powi(self.t);
        let c2 = 1.0 - B2.powi(self.t);
        for i in 0..p.len() {
            self.m[i] = B1 * self.m[i] + (1.0 - B1) * g[i];
            self.v[i] = B2 * self.v[i] + (1.0 - B2) * g[i] * g[i];
            let mh = self.m[i] / c1;
            let vh = self.v[i] / c2;
            p[i] = p[i] * (1.0 - lr * wd) - lr * mh / (vh.sqrt() + 1e-8);
        }
    }
}

/// Muon step (as `fn muon` in arch.rs): B <- 0.95 B + g; O = NS(B); p -= lr*0.2*sqrt(max(m,n))*O.
struct MuonState {
    b: Vec<f32>,
}
impl MuonState {
    fn new(n: usize) -> Self {
        MuonState { b: vec![0.0; n] }
    }
    fn step(&mut self, p: &mut [f32], g: &[f32], rows: usize, cols: usize, lr: f32) {
        for (bm, &gi) in self.b.iter_mut().zip(g) {
            *bm = 0.95 * *bm + gi;
        }
        let o = newton_schulz(&self.b, rows, cols);
        let s = lr * 0.2 * (rows.max(cols) as f32).sqrt();
        for (pi, &oi) in p.iter_mut().zip(&o) {
            *pi -= s * oi;
        }
    }
}

/// Dion-style step, transcribed from microsoft/dion `dion_simple.py::dion_update` (verified against
/// `dion.py::dion_update_ddp`): momentum M += G; P = M Q; P = qr(P); R = Mᵀ P; M -= (1-mu) P Rᵀ
/// (error feedback); Q = column-normalize(R); X *= 1 - lr*wd; X -= lr*sqrt(fan_out/fan_in) * P Qᵀ.
/// X is fan_out×fan_in, M same, Q is fan_in×r (randn init), r = ceil(frac * min(m,n)).
struct DionState {
    m: Vec<f32>,
    q: Vec<f32>,
    r: usize,
}
impl DionState {
    fn new(rows: usize, cols: usize, frac: f32, rng: &mut Rng) -> Self {
        let r = (((frac * rows.min(cols) as f32).ceil()) as usize).clamp(1, rows.min(cols));
        let q = (0..cols * r).map(|_| rng.normal()).collect();
        DionState {
            m: vec![0.0; rows * cols],
            q,
            r,
        }
    }
    fn step(
        &mut self,
        x: &mut [f32],
        g: &[f32],
        rows: usize,
        cols: usize,
        lr: f32,
        mu: f32,
        wd: f32,
    ) {
        let r = self.r;
        for (mm, &gi) in self.m.iter_mut().zip(g) {
            *mm += gi;
        }
        if self.m.iter().all(|&v| v == 0.0) {
            return;
        }
        let mut pm = vec![0f32; rows * r];
        mm_nn(&self.m, &self.q, &mut pm, rows, cols, r); // P = M Q
        let p = qr_q(&pm, rows, r);
        let mut rr = vec![0f32; cols * r];
        mm_tn(&self.m, &p, &mut rr, rows, cols, r); // R = Mᵀ P  (cols×r)
        let mut prt = vec![0f32; rows * cols];
        mm_nt(&p, &rr, &mut prt, rows, r, cols); // P Rᵀ
        for (mm, &v) in self.m.iter_mut().zip(&prt) {
            *mm -= (1.0 - mu) * v;
        }
        // Q <- column-normalize(R)
        let mut qn = vec![0f32; cols * r];
        for j in 0..r {
            let mut s = 0f64;
            for i in 0..cols {
                s += (rr[i * r + j] as f64).powi(2);
            }
            let den = s.sqrt() as f32 + 1e-8;
            for i in 0..cols {
                qn[i * r + j] = rr[i * r + j] / den;
            }
        }
        let mut upd = vec![0f32; rows * cols];
        mm_nt(&p, &qn, &mut upd, rows, r, cols); // P Qᵀ
        let s = lr * ((rows as f32) / (cols as f32)).sqrt();
        for (xi, &u) in x.iter_mut().zip(&upd) {
            *xi = *xi * (1.0 - lr * wd) - s * u;
        }
        self.q = qn;
    }
}

// ================================================================ PART 1: lstsq benchmark
const D: usize = 64;

#[derive(Clone, Copy, Debug)]
enum Opt {
    Sgd,
    SgdM,
    AdamW,
    Muon,
    Dion(f32),
    /// Gram-preconditioned. left: solve (G+λI)^-1 g (as in the .py) vs g (G+λI)^-1.
    /// norm: Gram = bias-corrected EMA of XᵀX/B; else raw EMA of XᵀX (no correction, no /B), as in the .py.
    Fold {
        left: bool,
        norm: bool,
        clip: bool,
        warm: bool,
    },
}
fn opt_name(o: Opt) -> String {
    match o {
        Opt::Sgd => "SGD".into(),
        Opt::SgdM => "SGD+mom0.9".into(),
        Opt::AdamW => "AdamW".into(),
        Opt::Muon => "Muon(NS)".into(),
        Opt::Dion(f) => format!("Dion r={}", f),
        Opt::Fold {
            left,
            norm,
            clip,
            warm,
        } => format!(
            "Gram[{}{}{}{}]",
            if left { "L" } else { "R" },
            if norm { ",norm" } else { ",raw" },
            if clip { ",clip" } else { ",noclip" },
            if warm { ",warm" } else { ",cold" }
        ),
    }
}

struct Task {
    x: Vec<f32>, // n×D
    y: Vec<f32>, // n×D
    n: usize,
    xt: Vec<f32>,
    yt: Vec<f32>,
    nt: usize,
    w0: Vec<f32>, // init weights D×D (out×in)
}
fn make_task(n: usize, seed: u64, aniso: bool) -> Task {
    let mut rng = Rng::new(1000 + seed);
    let ws: Vec<f32> = (0..D * D)
        .map(|_| rng.normal() / (D as f32).sqrt())
        .collect();
    let nt = 4096;
    let gen = |rng: &mut Rng, n: usize| {
        let x: Vec<f32> = (0..n * D)
            .map(|k| {
                rng.normal()
                    * if aniso {
                        10f32.powf(-1.5 * (k % D) as f32 / (D - 1) as f32)
                    } else {
                        1.0
                    }
            })
            .collect();
        let mut y = vec![0f32; n * D];
        mm_nt(&x, &ws, &mut y, n, D, D);
        for v in y.iter_mut() {
            *v += 0.1 * rng.normal();
        }
        (x, y)
    };
    let (x, y) = gen(&mut rng, n);
    let (xt, yt) = gen(&mut rng, nt);
    let sd = (2.0 / (2 * D) as f32).sqrt(); // xavier normal
    let w0 = (0..D * D).map(|_| rng.normal() * sd).collect();
    Task {
        x,
        y,
        n,
        xt,
        yt,
        nt,
        w0,
    }
}
fn mse(w: &[f32], x: &[f32], y: &[f32], n: usize) -> f64 {
    let mut p = vec![0f32; n * D];
    mm_nt(x, w, &mut p, n, D, D);
    let mut s = 0f64;
    for i in 0..n * D {
        let d = (p[i] - y[i]) as f64;
        s += d * d;
    }
    s / (n * D) as f64
}

struct RunOut {
    train: Vec<f64>, // [init, after epoch 0, ...]
    test: f64,
}

fn run_lstsq(
    t: &Task,
    opt: Opt,
    lr0: f32,
    lam: f32,
    epochs: usize,
    seed: u64,
    decay: bool,
) -> RunOut {
    let total_steps = epochs * t.n.div_ceil(32);
    let mut step_i = 0usize;
    let mut lr: f32; // set at the head of every step below
    const BS: usize = 32;
    const BETA: f64 = 0.999;
    let mut w = t.w0.clone();
    let _rng = Rng::new(77 + seed);
    let mut order: Vec<usize> = (0..t.n).collect();
    let mut ad = AdamW::new(D * D);
    let mut mu = MuonState::new(D * D);
    let mut dion = match opt {
        Opt::Dion(f) => Some(DionState::new(D, D, f, &mut Rng::new(5 + seed))),
        _ => None,
    };
    let mut buf = vec![0f32; D * D];
    // Gram state
    let mut gm = vec![0f64; D * D];
    let mut gn_count = 0i32;
    let mut diverged = false;
    let mut train = vec![mse(&w, &t.x, &t.y, t.n)];
    let batches_of = |order: &Vec<usize>| -> Vec<(usize, usize)> {
        let mut v = vec![];
        let mut s = 0;
        while s < order.len() {
            v.push((s, (s + BS).min(order.len())));
            s += BS;
        }
        v
    };
    let gather = |idx: &[usize]| -> (Vec<f32>, Vec<f32>) {
        let mut xb = Vec::with_capacity(idx.len() * D);
        let mut yb = Vec::with_capacity(idx.len() * D);
        for &i in idx {
            xb.extend_from_slice(&t.x[i * D..(i + 1) * D]);
            yb.extend_from_slice(&t.y[i * D..(i + 1) * D]);
        }
        (xb, yb)
    };
    let gram_update = |gm: &mut Vec<f64>, cnt: &mut i32, xb: &[f32], b: usize, norm: bool| {
        let mut xtx = vec![0f32; D * D];
        mm_tn(xb, xb, &mut xtx, b, D, D);
        let s = if norm { 1.0 / b as f64 } else { 1.0 };
        for i in 0..D * D {
            gm[i] = BETA * gm[i] + (1.0 - BETA) * xtx[i] as f64 * s;
        }
        *cnt += 1;
    };
    let mut warmed = false;
    for ep in 0..epochs {
        let mut r2 = Rng::new(9000 + seed * 131 + ep as u64);
        r2.shuffle(&mut order);
        let bl = batches_of(&order);
        if let Opt::Fold {
            norm, warm: true, ..
        } = opt
        {
            if !warmed {
                // forward-only pass over epoch-0 batches fills the Gram before any update
                for &(s, e) in &bl {
                    let (xb, _) = gather(&order[s..e]);
                    gram_update(&mut gm, &mut gn_count, &xb, e - s, norm);
                }
                warmed = true;
            }
        }
        for &(s, e) in &bl {
            if diverged {
                break;
            }
            lr = if decay {
                lr0 * (1.0 - step_i as f32 / total_steps as f32)
            } else {
                lr0
            };
            step_i += 1;
            let b = e - s;
            let (xb, yb) = gather(&order[s..e]);
            // forward + grad of mean-over-elements squared error
            let mut pred = vec![0f32; b * D];
            mm_nt(&xb, &w, &mut pred, b, D, D);
            for i in 0..b * D {
                pred[i] = 2.0 * (pred[i] - yb[i]) / (b * D) as f32;
            }
            let mut g = vec![0f32; D * D];
            mm_tn(&pred, &xb, &mut g, b, D, D); // (out×in)
            match opt {
                Opt::Sgd => {
                    for i in 0..D * D {
                        w[i] -= lr * g[i];
                    }
                }
                Opt::SgdM => {
                    for i in 0..D * D {
                        buf[i] = 0.9 * buf[i] + g[i];
                        w[i] -= lr * buf[i];
                    }
                }
                Opt::AdamW => ad.step(&mut w, &g, lr, 0.01),
                Opt::Muon => mu.step(&mut w, &g, D, D, lr),
                Opt::Dion(_) => dion.as_mut().unwrap().step(&mut w, &g, D, D, lr, 0.95, 0.0),
                Opt::Fold {
                    left,
                    norm,
                    clip,
                    warm: _,
                } => {
                    gram_update(&mut gm, &mut gn_count, &xb, b, norm);
                    let gnorm = fro(&g);
                    if gn_count > 5 {
                        let corr = if norm { 1.0 - BETA.powi(gn_count) } else { 1.0 };
                        let mut a: Vec<f64> = gm.iter().map(|&v| v / corr).collect();
                        for i in 0..D {
                            a[i * D + i] += lam as f64;
                        }
                        let l = chol(&a, D).expect("Gram+lambda I must be PD");
                        let mut delta: Vec<f64>;
                        if left {
                            delta = g.iter().map(|&v| v as f64).collect();
                            chol_solve(&l, D, &mut delta, D);
                        } else {
                            let gt = transpose(&g, D, D);
                            let mut sol: Vec<f64> = gt.iter().map(|&v| v as f64).collect();
                            chol_solve(&l, D, &mut sol, D);
                            delta = vec![0f64; D * D];
                            for i in 0..D {
                                for j in 0..D {
                                    delta[j * D + i] = sol[i * D + j];
                                }
                            }
                        }
                        let dn = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
                        let mut sc = 1.0f64;
                        if clip && dn > 0.0 {
                            sc = (10.0 * gnorm as f64 / dn).min(1.0);
                        }
                        for i in 0..D * D {
                            w[i] -= (lr as f64 * sc * delta[i]) as f32;
                        }
                    } else {
                        for i in 0..D * D {
                            w[i] -= lr * 0.01 * g[i] / (gnorm + 1e-8);
                        }
                    }
                }
            }
            if w.iter().any(|v| !v.is_finite()) {
                diverged = true;
            }
        }
        let tr = if diverged {
            f64::NAN
        } else {
            mse(&w, &t.x, &t.y, t.n)
        };
        let tr = if tr.is_finite() && tr < 1e6 {
            tr
        } else {
            f64::NAN
        };
        if tr.is_nan() {
            diverged = true;
        }
        train.push(tr);
    }
    let test = if diverged {
        f64::NAN
    } else {
        mse(&w, &t.xt, &t.yt, t.nt)
    };
    RunOut { train, test }
}

fn ridge_ref(t: &Task, lam: f64) -> (f64, f64) {
    let mut xtx = vec![0f32; D * D];
    mm_tn(&t.x, &t.x, &mut xtx, t.n, D, D);
    let mut xty = vec![0f32; D * D];
    mm_tn(&t.x, &t.y, &mut xty, t.n, D, D); // in×out
    let mut a: Vec<f64> = xtx.iter().map(|&v| v as f64).collect();
    for i in 0..D {
        a[i * D + i] += lam;
    }
    let l = chol(&a, D).unwrap();
    let mut sol: Vec<f64> = xty.iter().map(|&v| v as f64).collect(); // in×out = Wᵀ
    chol_solve(&l, D, &mut sol, D);
    let mut w = vec![0f32; D * D];
    for i in 0..D {
        for j in 0..D {
            w[j * D + i] = sol[i * D + j] as f32;
        }
    }
    (mse(&w, &t.x, &t.y, t.n), mse(&w, &t.xt, &t.yt, t.nt))
}

fn mean_std(v: &[f64]) -> (f64, f64) {
    if v.iter().any(|x| !x.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let s = (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt();
    (m, s)
}
fn fmt_ms(m: f64, s: f64) -> String {
    if m.is_nan() {
        "div".into()
    } else {
        format!("{:.4}±{:.4}", m, s)
    }
}
fn fmt_g(m: f64) -> String {
    if m.is_nan() {
        "div".into()
    } else {
        format!("{:.3}", m)
    }
}

struct Cfg {
    opt: Opt,
    lam: f32,
    lr: f32,
}
struct CfgRes {
    cfg: Cfg,
    train: Vec<(f64, f64)>, // per epoch (incl init) mean/std over seeds
    test: (f64, f64),
}

fn part1(decay: bool, which: &str) {
    let seeds = 5u64;
    let lrs: Vec<f32> = (0..13).map(|i| 10f32.powf(-3.0 + 0.5 * i as f32)).collect();
    let lams = [1e-3f32, 1e-1, 1.0];
    let mut opts: Vec<(Opt, bool)> = vec![
        (Opt::Sgd, false),
        (Opt::SgdM, false),
        (Opt::AdamW, false),
        (Opt::Muon, false),
        (Opt::Dion(1.0), false),
        (Opt::Dion(0.5), false),
        (Opt::Dion(0.25), false),
    ];
    for &(left, norm, clip, warm) in &[
        (true, false, true, false),
        (false, false, true, false),
        (false, true, true, false),
        (false, true, false, false),
        (false, true, true, true),
        (false, true, false, true),
    ] {
        opts.push((
            Opt::Fold {
                left,
                norm,
                clip,
                warm,
            },
            true,
        ));
    }
    let all_regimes: [(&str, usize, usize, bool, char); 5] = [
        ("A: n=200 (original regime)", 200, 10, false, 'A'),
        ("B: n=2000 (full-rank Gram)", 2000, 10, false, 'B'),
        ("C: n=2000, 30 epochs", 2000, 30, false, 'C'),
        (
            "D: n=2000 anisotropic inputs (cov cond 1e3), 30 epochs",
            2000,
            30,
            true,
            'D',
        ),
        (
            "E: n=200 anisotropic inputs (cov cond 1e3), 10 epochs",
            200,
            10,
            true,
            'E',
        ),
    ];
    println!("# part1 raw output (lr decay: {}): ", decay);
    println!(
        "# lstsq {}x{}, batch 32, {} seeds, lr grid 10^-3..10^3 half-decades, lambda grid {:?}\n",
        D, D, seeds, lams
    );
    for (rname, n, epochs, aniso, tag) in all_regimes {
        if !which.contains(tag) {
            continue;
        }
        let tasks: Vec<Task> = (0..seeds).map(|s| make_task(n, s, aniso)).collect();
        println!("\n## Regime {} ({} epochs)\n", rname, epochs);
        // reference
        println!("Reference closed-form ridge/OLS (mean±std over seeds; noise floor 0.0100):\n");
        println!("| lambda (on XᵀX) | train MSE | held-out MSE |\n|---|---|---|");
        for &l in &[1e-6f64, 1e-3, 1e-1, 1.0, 10.0, 100.0] {
            let rs: Vec<(f64, f64)> = tasks.iter().map(|t| ridge_ref(t, l)).collect();
            let a = mean_std(&rs.iter().map(|r| r.0).collect::<Vec<_>>());
            let b = mean_std(&rs.iter().map(|r| r.1).collect::<Vec<_>>());
            println!("| {} | {} | {} |", l, fmt_ms(a.0, a.1), fmt_ms(b.0, b.1));
        }
        let init: Vec<f64> = tasks.iter().map(|t| mse(&t.w0, &t.x, &t.y, t.n)).collect();
        let ii = mean_std(&init);
        println!("\nInit train MSE: {}\n", fmt_ms(ii.0, ii.1));
        // configs
        let mut cfgs: Vec<Cfg> = vec![];
        for &(o, uses_lam) in &opts {
            if uses_lam {
                for &l in &lams {
                    for &lr in &lrs {
                        cfgs.push(Cfg { opt: o, lam: l, lr });
                    }
                }
            } else {
                for &lr in &lrs {
                    cfgs.push(Cfg {
                        opt: o,
                        lam: 0.0,
                        lr,
                    });
                }
            }
        }
        let t0 = Instant::now();
        let results: Vec<CfgRes> = cfgs
            .into_par_iter()
            .map(|cfg| {
                let outs: Vec<RunOut> = tasks
                    .iter()
                    .enumerate()
                    .map(|(s, t)| run_lstsq(t, cfg.opt, cfg.lr, cfg.lam, epochs, s as u64, decay))
                    .collect();
                let train = (0..=epochs)
                    .map(|e| mean_std(&outs.iter().map(|o| o.train[e]).collect::<Vec<_>>()))
                    .collect();
                let test = mean_std(&outs.iter().map(|o| o.test).collect::<Vec<_>>());
                CfgRes { cfg, train, test }
            })
            .collect();
        eprintln!(
            "regime {} done in {:.1}s",
            rname,
            t0.elapsed().as_secs_f64()
        );
        // best-of-sweep per optimizer(+lambda-grid collapsed): select by mean final-epoch train MSE
        let mut shown: Vec<usize> = vec![0, 1, 2, 3, 5, 9, 19, 29];
        shown.retain(|&e| e < epochs);
        shown.push(epochs - 1);
        shown.dedup();
        println!("\n### Best of sweep (selected by mean train MSE after final epoch; epoch k = after k+1 passes)\n");
        print!("| optimizer | best lr | best λ |");
        for &e in &shown {
            print!(" ep{} |", e);
        }
        println!(" held-out |");
        print!("|---|---|---|");
        for _ in &shown {
            print!("---|");
        }
        println!("---|");
        for &(o, _) in &opts {
            let mut best: Option<&CfgRes> = None;
            for r in results.iter().filter(|r| {
                std::mem::discriminant(&r.cfg.opt) == std::mem::discriminant(&o)
                    && opt_name(r.cfg.opt) == opt_name(o)
            }) {
                let f = r.train[epochs].0;
                if f.is_nan() {
                    continue;
                }
                if best.is_none_or(|b| f < b.train[epochs].0) {
                    best = Some(r);
                }
            }
            match best {
                None => println!("| {} | all diverged | | |", opt_name(o)),
                Some(b) => {
                    print!(
                        "| {} | {:.3} | {} |",
                        opt_name(o),
                        b.cfg.lr,
                        if b.cfg.lam > 0.0 {
                            format!("{}", b.cfg.lam)
                        } else {
                            "-".into()
                        }
                    );
                    for &e in &shown {
                        print!(" {} |", fmt_ms(b.train[e + 1].0, b.train[e + 1].1));
                    }
                    println!(" {} |", fmt_ms(b.test.0, b.test.1));
                }
            }
        }
        println!("\n### Whole sweep: mean train MSE after final epoch (div = nonfinite or >1e6); columns are lr\n");
        print!("| optimizer (λ) |");
        for &lr in &lrs {
            print!(" {:.0e} |", lr);
        }
        println!();
        print!("|---|");
        for _ in &lrs {
            print!("---|");
        }
        println!();
        for &(o, uses_lam) in &opts {
            let ls: Vec<f32> = if uses_lam { lams.to_vec() } else { vec![0.0] };
            for &l in &ls {
                print!(
                    "| {}{} |",
                    opt_name(o),
                    if uses_lam {
                        format!(" λ={}", l)
                    } else {
                        "".into()
                    }
                );
                for &lr in &lrs {
                    let r = results
                        .iter()
                        .find(|r| {
                            opt_name(r.cfg.opt) == opt_name(o) && r.cfg.lam == l && r.cfg.lr == lr
                        })
                        .unwrap();
                    print!(" {} |", fmt_g(r.train[epochs].0));
                }
                println!();
            }
        }
    }
}

// ================================================================ PART 3: byte-MLP
const CTX: usize = 8;
const E: usize = 16;
const DIN: usize = CTX * E;
const H: usize = 128;
const V: usize = 256;
const BATCH: usize = 256;

struct Mlp {
    emb: Vec<f32>, // V×E
    w1: Vec<f32>,  // H×DIN
    b1: Vec<f32>,
    w2: Vec<f32>, // H×H
    b2: Vec<f32>,
    wo: Vec<f32>, // V×H
    bo: Vec<f32>,
    scale: f32, // logit scale (ridge head calibration; 1 otherwise)
}
impl Mlp {
    fn new(rng: &mut Rng) -> Self {
        let n = |rng: &mut Rng, k: usize, sd: f32| -> Vec<f32> {
            (0..k).map(|_| rng.normal() * sd).collect()
        };
        Mlp {
            emb: n(rng, V * E, 0.5),
            w1: n(rng, H * DIN, (2.0 / DIN as f32).sqrt()),
            b1: vec![0.0; H],
            w2: n(rng, H * H, (2.0 / H as f32).sqrt()),
            b2: vec![0.0; H],
            wo: n(rng, V * H, 0.02),
            bo: vec![0.0; V],
            scale: 1.0,
        }
    }
    /// features after the second hidden layer for a batch of context windows (b×CTX bytes).
    fn hidden(
        &self,
        ctx: &[u8],
        b: usize,
        x: &mut Vec<f32>,
        z1: &mut Vec<f32>,
        h1: &mut Vec<f32>,
        h2: &mut Vec<f32>,
    ) {
        x.resize(b * DIN, 0.0);
        for i in 0..b {
            for c in 0..CTX {
                let t = ctx[i * CTX + c] as usize;
                x[i * DIN + c * E..i * DIN + (c + 1) * E]
                    .copy_from_slice(&self.emb[t * E..(t + 1) * E]);
            }
        }
        z1.resize(b * H, 0.0);
        mm_nt(x, &self.w1, z1, b, DIN, H);
        h1.resize(b * H, 0.0);
        for i in 0..b {
            for j in 0..H {
                h1[i * H + j] = (z1[i * H + j] + self.b1[j]).max(0.0);
            }
        }
        h2.resize(b * H, 0.0);
        mm_nt(h1, &self.w2, h2, b, H, H);
        for i in 0..b {
            for j in 0..H {
                h2[i * H + j] = (h2[i * H + j] + self.b2[j]).max(0.0);
            }
        }
    }
    fn logits(&self, h2: &[f32], b: usize, out: &mut Vec<f32>) {
        out.resize(b * V, 0.0);
        mm_nt(h2, &self.wo, out, b, H, V);
        for i in 0..b {
            for j in 0..V {
                out[i * V + j] = self.scale * (out[i * V + j] + self.bo[j]);
            }
        }
    }
}
/// mean cross-entropy in nats; optionally writes d(loss)/d(logits) (already /b) into `grad`.
fn softmax_ce(logits: &[f32], tgt: &[u8], b: usize, grad: Option<&mut Vec<f32>>) -> f64 {
    let mut loss = 0f64;
    let mut gbuf = grad;
    if let Some(g) = gbuf.as_deref_mut() {
        g.resize(b * V, 0.0);
    }
    for i in 0..b {
        let row = &logits[i * V..(i + 1) * V];
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0f64;
        for &v in row {
            s += ((v - mx) as f64).exp();
        }
        let lse = mx as f64 + s.ln();
        loss += lse - row[tgt[i] as usize] as f64;
        if let Some(g) = gbuf.as_deref_mut() {
            for j in 0..V {
                g[i * V + j] = (((row[j] as f64 - lse).exp()) as f32) / b as f32;
            }
            g[i * V + tgt[i] as usize] -= 1.0 / b as f32;
        }
    }
    loss / b as f64
}

fn windows(data: &[u8], pos: &[usize]) -> (Vec<u8>, Vec<u8>) {
    let mut c = Vec::with_capacity(pos.len() * CTX);
    let mut t = Vec::with_capacity(pos.len());
    for &p in pos {
        c.extend_from_slice(&data[p - CTX..p]);
        t.push(data[p]);
    }
    (c, t)
}
/// held-out bits per byte over positions [lo, hi) stepping by `stride`.
fn eval_bpb(m: &Mlp, data: &[u8], lo: usize, hi: usize, max_n: usize) -> f64 {
    let stride = ((hi - lo) / max_n).max(1);
    let pos: Vec<usize> = (lo..hi).step_by(stride).collect();
    let (mut x, mut z1, mut h1, mut h2, mut lg) = (vec![], vec![], vec![], vec![], vec![]);
    let mut tot = 0f64;
    let mut cnt = 0usize;
    for ch in pos.chunks(1024) {
        let (c, t) = windows(data, ch);
        m.hidden(&c, ch.len(), &mut x, &mut z1, &mut h1, &mut h2);
        m.logits(&h2, ch.len(), &mut lg);
        tot += softmax_ce(&lg, &t, ch.len(), None) * ch.len() as f64;
        cnt += ch.len();
    }
    tot / cnt as f64 / std::f64::consts::LN_2
}

/// closed-form ridge head: regress one-hot next byte on [h2, 1] over `s` random train positions,
/// then calibrate the softmax logit scale on a fresh sample. Returns (resolve seconds not measured here).
fn ridge_resolve(
    m: &mut Mlp,
    data: &[u8],
    lo: usize,
    hi: usize,
    s: usize,
    lam_rel: f64,
    rng: &mut Rng,
) {
    let d = H + 1;
    let mut gram = vec![0f64; d * d];
    let mut xty = vec![0f64; d * V];
    let (mut x, mut z1, mut h1, mut h2) = (vec![], vec![], vec![], vec![]);
    let mut done = 0;
    while done < s {
        let b = 1024.min(s - done);
        let pos: Vec<usize> = (0..b).map(|_| lo + rng.below(hi - lo)).collect();
        let (c, t) = windows(data, &pos);
        m.hidden(&c, b, &mut x, &mut z1, &mut h1, &mut h2);
        let mut f = vec![0f32; b * d];
        for i in 0..b {
            f[i * d..i * d + H].copy_from_slice(&h2[i * H..(i + 1) * H]);
            f[i * d + H] = 1.0;
        }
        let mut gg = vec![0f32; d * d];
        mm_tn(&f, &f, &mut gg, b, d, d);
        for i in 0..d * d {
            gram[i] += gg[i] as f64;
        }
        for i in 0..b {
            let tt = t[i] as usize;
            for j in 0..d {
                xty[j * V + tt] += f[i * d + j] as f64;
            }
        }
        done += b;
    }
    let tr: f64 = (0..d).map(|i| gram[i * d + i]).sum::<f64>() / d as f64;
    for i in 0..d {
        gram[i * d + i] += lam_rel * tr;
    }
    let l = chol(&gram, d).expect("ridge gram PD");
    chol_solve(&l, d, &mut xty, V); // d×V
    for v in 0..V {
        for j in 0..H {
            m.wo[v * H + j] = xty[j * V + v] as f32;
        }
        m.bo[v] = xty[H * V + v] as f32;
    }
    // calibrate scale on fresh 4096 samples
    let cal = 4096;
    let pos: Vec<usize> = (0..cal).map(|_| lo + rng.below(hi - lo)).collect();
    let (c, t) = windows(data, &pos);
    m.hidden(&c, cal, &mut x, &mut z1, &mut h1, &mut h2);
    let mut best = (f64::INFINITY, 1.0f32);
    let mut lg = vec![];
    for &sc in &[
        2.0f32, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0,
    ] {
        m.scale = sc;
        m.logits(&h2, cal, &mut lg);
        let l = softmax_ce(&lg, &t, cal, None);
        if l < best.0 {
            best = (l, sc);
        }
    }
    m.scale = best.1;
}

#[derive(Clone, Copy, Debug)]
enum Hidden {
    AdamW,
    Muon,
    Dion(f32),
}
#[derive(Clone, Copy, Debug)]
enum Head {
    Adam,
    Ridge(usize), // re-solve every K steps
}
#[derive(Clone, Copy, Debug)]
struct Arm {
    hidden: Hidden,
    head: Head,
    lr_hidden: f32,
    lr_adam: f32,
}
fn arm_name(a: &Arm) -> String {
    let h = match a.hidden {
        Hidden::AdamW => "AdamW".to_string(),
        Hidden::Muon => "Muon".to_string(),
        Hidden::Dion(f) => format!("Dion(r={})", f),
    };
    let hd = match a.head {
        Head::Adam => "AdamW head".to_string(),
        Head::Ridge(k) => format!("ridge head K={}", k),
    };
    format!("{} hidden + {}", h, hd)
}

struct TrainOut {
    model: Mlp,
    bpb: f64,
    steps: usize,
    secs: f64,
    resolves: usize,
    resolve_secs: f64,
    final_train_ce: f64,
}

#[allow(clippy::too_many_arguments)]
fn train_mlp(
    arm: Arm,
    seed: u64,
    budget: f64,
    data: &[u8],
    ntrain: usize,
    eval_lo: usize,
    eval_hi: usize,
    eval_n: usize,
) -> TrainOut {
    let mut rng = Rng::new(31 + seed);
    let mut m = Mlp::new(&mut rng);
    let (mut a_emb, mut a_b1, mut a_b2, mut a_bo, mut a_wo) = (
        AdamW::new(V * E),
        AdamW::new(H),
        AdamW::new(H),
        AdamW::new(V),
        AdamW::new(V * H),
    );
    let (mut a_w1, mut a_w2) = (AdamW::new(H * DIN), AdamW::new(H * H));
    let (mut mu1, mut mu2) = (MuonState::new(H * DIN), MuonState::new(H * H));
    let mut drng = Rng::new(900 + seed);
    let (mut d1, mut d2) = (
        DionState::new(H, DIN, 0.5, &mut drng),
        DionState::new(H, H, 0.5, &mut drng),
    );
    if let Hidden::Dion(f) = arm.hidden {
        d1 = DionState::new(H, DIN, f, &mut drng);
        d2 = DionState::new(H, H, f, &mut drng);
    }
    let ridge_s = 8192;
    let mut resolves = 0usize;
    let mut resolve_secs = 0f64;
    let mut last_resolve = 0f64;
    let (mut x, mut z1, mut h1, mut h2, mut lg) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut dlg, mut gwo, mut gbo) = (vec![], vec![0f32; V * H], vec![0f32; V]);
    let mut dh2 = vec![0f32; BATCH * H];
    let (mut gw2, mut gb2) = (vec![0f32; H * H], vec![0f32; H]);
    let mut dh1 = vec![0f32; BATCH * H];
    let (mut gw1, mut gb1) = (vec![0f32; H * DIN], vec![0f32; H]);
    let mut dx = vec![0f32; BATCH * DIN];
    let mut gemb = vec![0f32; V * E];
    let mut loss_ema = 0f64;
    let t0 = Instant::now();
    let mut step = 0usize;
    if let Head::Ridge(_) = arm.head {
        let t = Instant::now();
        ridge_resolve(&mut m, data, CTX, ntrain, ridge_s, 1e-2, &mut rng);
        last_resolve = t.elapsed().as_secs_f64();
        resolve_secs += last_resolve;
        resolves += 1;
    }
    loop {
        let el = t0.elapsed().as_secs_f64();
        let reserve = if let Head::Ridge(_) = arm.head {
            last_resolve
        } else {
            0.0
        };
        if el + reserve >= budget {
            break;
        }
        let frac = el / budget;
        let sched = (step as f32 / 100.0).min(1.0) * (1.0 - 0.9 * frac as f32);
        let pos: Vec<usize> = (0..BATCH).map(|_| CTX + rng.below(ntrain - CTX)).collect();
        let (c, t) = windows(data, &pos);
        m.hidden(&c, BATCH, &mut x, &mut z1, &mut h1, &mut h2);
        m.logits(&h2, BATCH, &mut lg);
        let loss = softmax_ce(&lg, &t, BATCH, Some(&mut dlg));
        loss_ema = if step == 0 {
            loss
        } else {
            0.98 * loss_ema + 0.02 * loss
        };
        // backward. logits = scale*(h2 woᵀ + bo)
        if m.scale != 1.0 {
            for v in dlg.iter_mut() {
                *v *= m.scale;
            }
        }
        let head_trains = matches!(arm.head, Head::Adam);
        if head_trains {
            mm_tn(&dlg, &h2, &mut gwo, BATCH, V, H);
            gbo.fill(0.0);
            for i in 0..BATCH {
                for j in 0..V {
                    gbo[j] += dlg[i * V + j];
                }
            }
        }
        mm_nn(&dlg, &m.wo, &mut dh2, BATCH, V, H);
        for i in 0..BATCH * H {
            if h2[i] <= 0.0 {
                dh2[i] = 0.0;
            }
        }
        mm_tn(&dh2, &h1, &mut gw2, BATCH, H, H);
        gb2.fill(0.0);
        for i in 0..BATCH {
            for j in 0..H {
                gb2[j] += dh2[i * H + j];
            }
        }
        mm_nn(&dh2, &m.w2, &mut dh1, BATCH, H, H);
        for i in 0..BATCH * H {
            if h1[i] <= 0.0 {
                dh1[i] = 0.0;
            }
        }
        mm_tn(&dh1, &x, &mut gw1, BATCH, H, DIN);
        gb1.fill(0.0);
        for i in 0..BATCH {
            for j in 0..H {
                gb1[j] += dh1[i * H + j];
            }
        }
        mm_nn(&dh1, &m.w1, &mut dx, BATCH, H, DIN);
        gemb.fill(0.0);
        for i in 0..BATCH {
            for cc in 0..CTX {
                let tk = c[i * CTX + cc] as usize;
                for e in 0..E {
                    gemb[tk * E + e] += dx[i * DIN + cc * E + e];
                }
            }
        }
        // updates
        let la = arm.lr_adam * sched;
        let lh = arm.lr_hidden * sched;
        a_emb.step(&mut m.emb, &gemb, la, 0.0);
        a_b1.step(&mut m.b1, &gb1, la, 0.0);
        a_b2.step(&mut m.b2, &gb2, la, 0.0);
        if head_trains {
            a_wo.step(&mut m.wo, &gwo, la, 0.0);
            a_bo.step(&mut m.bo, &gbo, la, 0.0);
        }
        match arm.hidden {
            Hidden::AdamW => {
                // plain AdamW lr for hidden is the same lr as the rest
                a_w1.step(&mut m.w1, &gw1, lh, 0.0);
                a_w2.step(&mut m.w2, &gw2, lh, 0.0);
            }
            Hidden::Muon => {
                mu1.step(&mut m.w1, &gw1, H, DIN, lh);
                mu2.step(&mut m.w2, &gw2, H, H, lh);
            }
            Hidden::Dion(_) => {
                d1.step(&mut m.w1, &gw1, H, DIN, lh, 0.95, 0.0);
                d2.step(&mut m.w2, &gw2, H, H, lh, 0.95, 0.0);
            }
        }
        step += 1;
        if let Head::Ridge(k) = arm.head {
            if step.is_multiple_of(k) {
                let t = Instant::now();
                ridge_resolve(&mut m, data, CTX, ntrain, ridge_s, 1e-2, &mut rng);
                last_resolve = t.elapsed().as_secs_f64();
                resolve_secs += last_resolve;
                resolves += 1;
            }
        }
    }
    if let Head::Ridge(k) = arm.head {
        if !step.is_multiple_of(k) {
            let t = Instant::now();
            ridge_resolve(&mut m, data, CTX, ntrain, ridge_s, 1e-2, &mut rng);
            resolve_secs += t.elapsed().as_secs_f64();
            resolves += 1;
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let bpb = eval_bpb(&m, data, eval_lo, eval_hi, eval_n);
    TrainOut {
        model: m,
        bpb,
        steps: step,
        secs,
        resolves,
        resolve_secs,
        final_train_ce: loss_ema / std::f64::consts::LN_2,
    }
}

fn vmhwm_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find(|l| l.starts_with("VmHWM")).map(|l| {
                l.split_whitespace()
                    .nth(1)
                    .unwrap_or("0")
                    .parse()
                    .unwrap_or(0)
            })
        })
        .unwrap_or(0)
}

fn part3(path: &str, budget: f64, slice: usize) {
    let mut data = std::fs::read(path).expect("read enwik8");
    data.truncate(slice);
    let n = data.len();
    let ntrain_full = n * 9 / 10;
    let tune_train = ntrain_full * 9 / 10; // tuning: train on first 90% of train, validate on the rest
    let eval_n_val = 50_000;
    let eval_n_test = 200_000;
    // unigram reference
    let mut cnt = [1f64; V];
    for &b in &data[..ntrain_full] {
        cnt[b as usize] += 1.0;
    }
    let tot: f64 = cnt.iter().sum();
    let mut uni = 0f64;
    for &b in &data[ntrain_full..] {
        uni -= (cnt[b as usize] / tot).log2();
    }
    println!(
        "# part3 raw output: bytes={} train={} test={} budget={}s/run, B={}, H={}, ctx={}, E={}",
        n,
        ntrain_full,
        n - ntrain_full,
        budget,
        BATCH,
        H,
        CTX,
        E
    );
    println!(
        "unigram (train counts) held-out bpb = {:.4}",
        uni / (n - ntrain_full) as f64
    );
    println!(
        "machine: 4 vCPU; this process is single-threaded; loadavg at start: {}",
        std::fs::read_to_string("/proc/loadavg")
            .unwrap_or_default()
            .trim()
    );
    let tune = |arm: Arm| -> f64 {
        let o = train_mlp(
            arm,
            0,
            budget,
            &data,
            tune_train,
            tune_train,
            ntrain_full,
            eval_n_val,
        );
        println!("TUNE {:<34} lr_h={:<7} lr_a={:<7} val_bpb={:.4} steps={} secs={:.1} resolves={} resolve_secs={:.1}", arm_name(&arm), arm.lr_hidden, arm.lr_adam, o.bpb, o.steps, o.secs, o.resolves, o.resolve_secs);
        o.bpb
    };
    let best_of = |arms: &[Arm]| -> Arm {
        let mut best = (f64::INFINITY, arms[0]);
        for &a in arms {
            let b = tune(a);
            if b.is_finite() && b < best.0 {
                best = (b, a);
            }
        }
        println!(
            "BEST {} lr_h={} lr_a={} val_bpb={:.4}",
            arm_name(&best.1),
            best.1.lr_hidden,
            best.1.lr_adam,
            best.0
        );
        best.1
    };
    // (i) AdamW end to end
    let adam_lrs = [1e-3f32, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2];
    let arms_a: Vec<Arm> = adam_lrs
        .iter()
        .map(|&l| Arm {
            hidden: Hidden::AdamW,
            head: Head::Adam,
            lr_hidden: l,
            lr_adam: l,
        })
        .collect();
    let best_a = best_of(&arms_a);
    let la = best_a.lr_adam; // AdamW part of every other arm uses the best AdamW lr
                             // (ii) Muon + AdamW head
    let muon_lrs = [0.005f32, 0.01, 0.02, 0.04, 0.08];
    let arms_b: Vec<Arm> = muon_lrs
        .iter()
        .map(|&l| Arm {
            hidden: Hidden::Muon,
            head: Head::Adam,
            lr_hidden: l,
            lr_adam: la,
        })
        .collect();
    let best_b = best_of(&arms_b);
    // (iii) Muon + ridge head: lr sweep at K=100, then K sweep at the best lr
    let arms_c: Vec<Arm> = muon_lrs
        .iter()
        .map(|&l| Arm {
            hidden: Hidden::Muon,
            head: Head::Ridge(100),
            lr_hidden: l,
            lr_adam: la,
        })
        .collect();
    let best_c100 = best_of(&arms_c);
    let mut cands_c = vec![best_c100];
    for &k in &[25usize, 400] {
        cands_c.push(Arm {
            head: Head::Ridge(k),
            ..best_c100
        });
    }
    let best_c = best_of(&[cands_c[1], cands_c[2], cands_c[0]].map(|a| a));
    let kstar = match best_c.head {
        Head::Ridge(k) => k,
        _ => 100,
    };
    // (iv) Dion(0.5) hidden + ridge head at K*, and control with AdamW head
    let dion_lrs = [0.01f32, 0.02, 0.04, 0.08, 0.16];
    let arms_d: Vec<Arm> = dion_lrs
        .iter()
        .map(|&l| Arm {
            hidden: Hidden::Dion(0.5),
            head: Head::Ridge(kstar),
            lr_hidden: l,
            lr_adam: la,
        })
        .collect();
    let best_d = best_of(&arms_d);
    let arms_e: Vec<Arm> = dion_lrs
        .iter()
        .map(|&l| Arm {
            hidden: Hidden::Dion(0.5),
            head: Head::Adam,
            lr_hidden: l,
            lr_adam: la,
        })
        .collect();
    let best_e = best_of(&arms_e);
    // finals: 3 seeds, train on full train range, evaluate on the held-out test range
    let mut finals: Vec<Arm> = vec![best_a, best_b, best_e, best_d];
    for &k in &[25usize, 100, 400] {
        finals.push(Arm {
            head: Head::Ridge(k),
            ..best_c
        });
    }
    println!(
        "\nFINAL (3 seeds, test bpb, same wall-clock budget {}s)",
        budget
    );
    for a in finals {
        let mut v = vec![];
        let mut steps = vec![];
        let mut rs = vec![];
        let mut secs = vec![];
        let mut rsec = vec![];
        for seed in 0..3u64 {
            let o = train_mlp(
                a,
                seed,
                budget,
                &data,
                ntrain_full,
                ntrain_full,
                n,
                eval_n_test,
            );
            println!("FINALRUN {:<34} lr_h={} lr_a={} seed={} test_bpb={:.4} train_ce_bpb(ema)={:.4} steps={} secs={:.1} resolves={} resolve_secs={:.1}", arm_name(&a), a.lr_hidden, a.lr_adam, seed, o.bpb, o.final_train_ce, o.steps, o.secs, o.resolves, o.resolve_secs);
            v.push(o.bpb);
            steps.push(o.steps as f64);
            rs.push(o.resolves as f64);
            secs.push(o.secs);
            rsec.push(o.resolve_secs);
        }
        let (m, s) = mean_std(&v);
        println!("FINALSUM {:<34} lr_h={} lr_a={} test_bpb={:.4}±{:.4} steps={:.0} secs={:.1} resolves={:.0} resolve_secs={:.1}", arm_name(&a), a.lr_hidden, a.lr_adam, m, s, mean_std(&steps).0, mean_std(&secs).0, mean_std(&rs).0, mean_std(&rsec).0);
    }
    println!("peak RSS VmHWM = {} kB", vmhwm_kb());
}

/// Diagnostic: how good is a closed-form ridge head on features learned with a gradient-trained head?
fn part3diag(path: &str, budget: f64, slice: usize, lr_h: f32, lr_a: f32) {
    let mut data = std::fs::read(path).expect("read enwik8");
    data.truncate(slice);
    let n = data.len();
    let ntr = n * 9 / 10;
    for (name, hidden) in [("AdamW", Hidden::AdamW), ("Muon", Hidden::Muon)] {
        let arm = Arm {
            hidden,
            head: Head::Adam,
            lr_hidden: if matches!(hidden, Hidden::AdamW) {
                lr_a
            } else {
                lr_h
            },
            lr_adam: lr_a,
        };
        let o = train_mlp(arm, 0, budget, &data, ntr, ntr, n, 200_000);
        let mut m = o.model;
        println!(
            "DIAG {} hidden + AdamW head: test_bpb={:.4} steps={}",
            name, o.bpb, o.steps
        );
        let (wo, bo, sc) = (m.wo.clone(), m.bo.clone(), m.scale);
        for &(s, lam) in &[
            (8192usize, 1e-2f64),
            (65536, 1e-2),
            (65536, 1e-4),
            (65536, 1.0),
        ] {
            let mut rng = Rng::new(5);
            ridge_resolve(&mut m, &data, CTX, ntr, s, lam, &mut rng);
            let b = eval_bpb(&m, &data, ntr, n, 200_000);
            println!("DIAG {} features + post-hoc ridge head S={} lam_rel={}: test_bpb={:.4} chosen_logit_scale={}", name, s, lam, b, m.scale);
            m.wo = wo.clone();
            m.bo = bo.clone();
            m.scale = sc;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("part1") => part1(false, args.get(2).map(|s| s.as_str()).unwrap_or("ABC")),
        Some("part1decay") => part1(true, args.get(2).map(|s| s.as_str()).unwrap_or("ABC")),
        Some("part3") => {
            let path = args.get(2).expect("path to enwik8");
            let budget: f64 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(45.0);
            let slice: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(2_000_000);
            part3(path, budget, slice)
        }
        Some("selftest") => selftest(),
        Some("part3diag") => {
            let path = args.get(2).expect("path to enwik8");
            let budget: f64 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(45.0);
            let lr_h: f32 = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(0.02);
            let lr_a: f32 = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(0.008);
            part3diag(path, budget, 2_000_000, lr_h, lr_a)
        }
        _ => {
            eprintln!("usage: optim_study part1 | part3 <enwik8> [budget_secs] [slice] | selftest")
        }
    }
}

fn selftest() {
    let mut rng = Rng::new(1);
    // QR orthonormality
    let (m, r) = (20, 7);
    let p: Vec<f32> = (0..m * r).map(|_| rng.normal()).collect();
    let q = qr_q(&p, m, r);
    let mut g = vec![0f32; r * r];
    mm_tn(&q, &q, &mut g, m, r, r);
    let mut err = 0f32;
    for i in 0..r {
        for j in 0..r {
            err = err.max((g[i * r + j] - if i == j { 1.0 } else { 0.0 }).abs());
        }
    }
    println!("QR max |QtQ-I| = {:e}", err);
    // NS: singular values near 1 => O Oᵀ ≈ I
    let b: Vec<f32> = (0..64 * 64).map(|_| rng.normal()).collect();
    let o = newton_schulz(&b, 64, 64);
    let mut oo = vec![0f32; 64 * 64];
    mm_nt(&o, &o, &mut oo, 64, 64, 64);
    let mut dmax = 0f32;
    let mut dmin = 9f32;
    for i in 0..64 {
        dmax = dmax.max(oo[i * 64 + i]);
        dmin = dmin.min(oo[i * 64 + i]);
    }
    println!("NS diag(OOt) in [{:.3},{:.3}]", dmin, dmax);
    // Dion r=1.0 applied repeatedly to a fixed matrix: update should approach polar-like (all sv ~ 1)
    let mut st = DionState::new(32, 32, 1.0, &mut rng);
    let gmat: Vec<f32> = (0..32 * 32).map(|_| rng.normal()).collect();
    let mut x = vec![0f32; 32 * 32];
    for _ in 0..30 {
        st.step(&mut x, &gmat, 32, 32, 0.0, 0.95, 0.0);
    }
    println!(
        "Dion state ok, |Q cols| ~ 1: {:.3}",
        (0..32).map(|i| st.q[i * 32] * st.q[i * 32]).sum::<f32>()
    );
    // chol solve
    let a = vec![4.0f64, 1.0, 1.0, 3.0];
    let l = chol(&a, 2).unwrap();
    let mut bb = vec![1.0f64, 2.0];
    chol_solve(&l, 2, &mut bb, 1);
    println!(
        "chol solve (expect 0.0909, 0.6364): {:.4} {:.4}",
        bb[0], bb[1]
    );
}
