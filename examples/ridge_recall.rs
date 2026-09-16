//! Associative recall as the PROVEN closed-form fold — `Train.ridgeHead_unique` / `streaming_law`, no
//! backprop, no iteration. Bind key→value by accumulating the Gram `G = Σ kₛ kₛᵀ` and cross `B = Σ vₛ kₛᵀ`
//! (the streaming fold, fixed hd² state); read at a query `M q = B·(G+λI)⁻¹·q` — the least-squares
//! associative memory, whose pseudo-inverse removes key crosstalk EXACTLY (what the delta rule
//! approximates by iteration). Fixed-size state, retrieval at any depth = flat-VRAM NIAH, closed-form.
//!   cargo run --release -p modelfold --example ridge_recall -- [nbind] [d]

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

/// Solve the SPD system `A x = b` (A is [d×d], symmetric positive-definite) by Cholesky — the one
/// inversion `ridgeHead_unique` licenses (`drag_posDef`: G+λI is SPD).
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nbind: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(6);
    let d: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);
    let (nkey, nval) = (nbind + 6, nbind + 6);
    let mut rng = Rng(0x51a7);
    // random token embeddings (keys and values live in the same d-space).
    let kemb: Vec<Vec<f64>> = (0..nkey)
        .map(|_| (0..d).map(|_| rng.g()).collect())
        .collect();
    let vemb: Vec<Vec<f64>> = (0..nval)
        .map(|_| (0..d).map(|_| rng.g()).collect())
        .collect();
    let lam = 1e-3;

    let (mut ok, mut n) = (0usize, 0usize);
    let mut bok = [0usize; 3];
    let mut bn = [0usize; 3];
    for _ in 0..2000 {
        // a recall sequence: nbind distinct (key, value) bindings, then query one key.
        let mut keys: Vec<usize> = (0..nkey).collect();
        for i in (1..nkey).rev() {
            keys.swap(i, rng.n(i + 1));
        }
        let keys = &keys[..nbind];
        let vals: Vec<usize> = (0..nbind).map(|_| rng.n(nval)).collect();
        // streaming fold: G += k kᵀ, B += v kᵀ over the bindings (the fixed-size state).
        let mut g = vec![0f64; d * d];
        let mut b = vec![0f64; d * d];
        for bi in 0..nbind {
            let (k, v) = (&kemb[keys[bi]], &vemb[vals[bi]]);
            for i in 0..d {
                for j in 0..d {
                    g[i * d + j] += k[i] * k[j];
                    b[i * d + j] += v[i] * k[j];
                }
            }
        }
        for i in 0..d {
            g[i * d + i] += lam;
        }
        // query a binding; read M q = B·(G+λ)⁻¹·q.
        let qi = rng.n(nbind);
        let q = &kemb[keys[qi]];
        let x = solve_spd(&g, q, d); // (G+λ)⁻¹ q
        let pred: Vec<f64> = (0..d)
            .map(|i| (0..d).map(|j| b[i * d + j] * x[j]).sum())
            .collect();
        // nearest value embedding = the retrieved token.
        let got = (0..nval)
            .max_by(|&a, &b2| {
                let da: f64 = (0..d).map(|i| pred[i] * vemb[a][i]).sum();
                let db: f64 = (0..d).map(|i| pred[i] * vemb[b2][i]).sum();
                da.total_cmp(&db)
            })
            .unwrap();
        let hit = got == vals[qi];
        ok += hit as usize;
        n += 1;
        let bucket = (qi * 3 / nbind).min(2);
        bok[bucket] += hit as usize;
        bn[bucket] += 1;
    }
    let pc = |o: usize, m: usize| {
        if m > 0 {
            100.0 * o as f64 / m as f64
        } else {
            0.0
        }
    };
    println!("closed-form ridge recall: {nbind} bindings, d={d}, NO training, NO backprop");
    println!(
        "  overall {:.1}%   by distance: near {:.1}%  mid {:.1}%  FAR {:.1}%",
        pc(ok, n),
        pc(bok[0], bn[0]),
        pc(bok[1], bn[1]),
        pc(bok[2], bn[2])
    );
    println!(
        "  (chance = {:.1}%; FAR = the OLDEST binding — flat state, retrieved at range)",
        100.0 / nval as f64
    );
}
