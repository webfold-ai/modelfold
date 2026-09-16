//! Train the NATIVE ridge-memory student on associative recall — projections trained by backprop, the
//! ridge memory (exact closed-form recall) as the fixed-state attention. If recall emerges (FAR bindings
//! retrieved), the flat-state student works: NIAH structural, projections learned.
//!   cargo run --release -p modelfold --example ridge_train -- [nbind] [steps]

use modelfold::arch::ridgelm::RidgeLM;

struct Rng(u64);
impl Rng {
    fn n(&mut self, m: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % m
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nbind: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(6);
    let steps: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(3000);

    let mut m = RidgeLM::new(V, 32, 4, 1.0, 0x51a7);
    let np = m.n_params();
    let (mut mt, mut vt) = (vec![0f64; np], vec![0f64; np]);
    let (b1, b2, eps, lr) = (0.9f64, 0.999f64, 1e-8f64, 3e-3f64);
    let mut rng = Rng(0x1234);
    let argmax = |v: &[f64]| {
        v.iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0
    };

    let eval = |m: &RidgeLM, rng: &mut Rng| -> (f64, [f64; 3], [usize; 3]) {
        let (mut ok, mut n) = (0.0, 0usize);
        let (mut bok, mut bn) = ([0.0; 3], [0usize; 3]);
        for _ in 0..300 {
            let (t, qpos, qi) = seq(nbind, rng);
            let pred = argmax(&m.predict_at(&t, qpos));
            let hit = if pred == t[qpos + 1] { 1.0 } else { 0.0 };
            ok += hit;
            n += 1;
            let bucket = (qi * 3 / nbind).min(2);
            bok[bucket] += hit;
            bn[bucket] += 1;
        }
        (ok / n as f64, bok, bn)
    };

    println!("native ridge-memory student: {nbind} bindings, fixed G,B state, projections TRAINED");
    for step in 1..=steps {
        let (t, _, _) = seq(nbind, &mut rng);
        let (_, g) = m.grad(&t);
        let (bt, bv) = (b1.powi(step as i32), b2.powi(step as i32));
        for i in 0..np {
            mt[i] = b1 * mt[i] + (1.0 - b1) * g[i];
            vt[i] = b2 * vt[i] + (1.0 - b2) * g[i] * g[i];
            m.p[i] -= lr * (mt[i] / (1.0 - bt)) / ((vt[i] / (1.0 - bv)).sqrt() + eps);
        }
        if step % 500 == 0 || step == steps {
            let (acc, bok, bn) = eval(&m, &mut rng);
            let d = |b: usize| {
                if bn[b] > 0 {
                    100.0 * bok[b] / bn[b] as f64
                } else {
                    0.0
                }
            };
            println!(
                "  step {step:>5}  recall {:.0}%   near {:.0}%  mid {:.0}%  FAR {:.0}%",
                acc * 100.0,
                d(0),
                d(1),
                d(2)
            );
        }
    }
    println!(
        "  (chance {:.0}%; FAR = oldest binding, retrieved from the fixed state = flat NIAH)",
        100.0 / NVAL as f64
    );
}
