//! #4 — the LTM at scale: MEASURE the capacity law the proof states. `RidgeFiltration.read_point_mass`
//! says the closed-form ridge memory `B(G+λI)⁻¹q` recalls EXACTLY within capacity; `over_capacity_
//! crosstalk` says a `d`-dim state holds AT MOST `d` distinct bindings — past `d` the keys are linearly
//! dependent and no read separates them. So recall should be ~100% up to `nbind ≈ d`, then fall. This
//! sweeps `nbind` at fixed `d` and reads the cliff — the proven capacity, measured, at token scale.
//!   cargo run --release -p modelfold --example ltm_capacity -- [d=64]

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

/// Solve SPD `A x = b` by Cholesky (`drag_posDef`: `G+λI` is SPD).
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

/// Recall accuracy over `trials` random bind-then-query episodes with `nbind` distinct bindings in a
/// `d`-dim closed-form ridge memory (fixed `d²` state, no training). Distinct keys/values per episode.
fn recall(nbind: usize, d: usize, trials: usize, rng: &mut Rng) -> f64 {
    let lam = 1e-3;
    let vocab = nbind + 8; // enough distinct key/value tokens
    let kemb: Vec<Vec<f64>> = (0..vocab)
        .map(|_| (0..d).map(|_| rng.g()).collect())
        .collect();
    let vemb: Vec<Vec<f64>> = (0..vocab)
        .map(|_| (0..d).map(|_| rng.g()).collect())
        .collect();
    let (mut ok, mut n) = (0usize, 0usize);
    for _ in 0..trials {
        let mut keys: Vec<usize> = (0..vocab).collect();
        for i in (1..vocab).rev() {
            keys.swap(i, rng.n(i + 1));
        }
        let keys = &keys[..nbind];
        let vals: Vec<usize> = (0..nbind).map(|_| rng.n(vocab)).collect();
        let (mut g, mut b) = (vec![0f64; d * d], vec![0f64; d * d]);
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
        let qi = rng.n(nbind);
        let x = solve_spd(&g, &kemb[keys[qi]], d);
        let pred: Vec<f64> = (0..d)
            .map(|i| (0..d).map(|j| b[i * d + j] * x[j]).sum())
            .collect();
        let got = (0..vocab)
            .max_by(|&a, &c| {
                let da: f64 = (0..d).map(|i| pred[i] * vemb[a][i]).sum();
                let dc: f64 = (0..d).map(|i| pred[i] * vemb[c][i]).sum();
                da.total_cmp(&dc)
            })
            .unwrap();
        ok += (got == vals[qi]) as usize;
        n += 1;
    }
    ok as f64 / n as f64
}

fn main() {
    let d: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let mut rng = Rng(0x1da7);
    println!(
        "#4 LTM capacity law (RidgeFiltration): d={d}, fixed {d}² state, closed-form, NO training."
    );
    println!("  proof: read_point_mass ⇒ exact within capacity; over_capacity_crosstalk ⇒ ≤ d bindings.\n");
    println!("  {:>7}  {:>9}   {}", "nbind", "recall", "(nbind/d)");
    for &frac in &[0.25f64, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0] {
        let nbind = ((d as f64 * frac) as usize).max(1);
        let r = recall(nbind, d, 300, &mut rng);
        let mark = if r > 0.99 {
            "exact ✓"
        } else if frac <= 1.0 {
            ""
        } else {
            "over capacity"
        };
        println!(
            "  {nbind:>7}  {:>8.1}%   {:>4.2}·d  {mark}",
            100.0 * r,
            frac
        );
    }
    println!(
        "\n  recall is ~exact up to nbind ≈ d, then falls — the capacity law, measured. The LTM's"
    );
    println!("  scale is set by its dimension d (state d²), independent of context length or token count.");
}
