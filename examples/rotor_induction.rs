//! Does the trained rotor recurrence RETRIEVE at distance with a FIXED state? — the flat-NIAH proof.
//! Associative recall: a sequence of `key value key value …` bindings then a query key; the model must
//! emit the bound value. The bindings are in-context (per sequence), so retrieval must come from the
//! O(1) rotor carry, not memorized weights. If accuracy stays high as the queried binding sits FURTHER
//! back, the fixed-state recurrence retrieves at range — NIAH with flat VRAM.
//!   cargo run --release -p modelfold --example rotor_induction -- [nbind] [steps]

use modelfold::arch::rotorlm::RotorLM;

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
const V: usize = NKEY + NVAL; // 0..NKEY = keys, NKEY..V = values

/// One recall sequence: `k0 v0 k1 v1 … k(n-1) v(n-1) q` where q = key `qi`; target after q = `v_qi`.
/// Returns (tokens incl. the target appended, the query-position index, the binding index queried).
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
    t.push(keys[qi]); // the query
    let qpos = t.len() - 1; // predict the value AFTER this position
    t.push(vals[qi]); // the target
    (t, qpos, qi)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nbind: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(6);
    let steps: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(4000);

    let mut m = RotorLM::new(V, 48, 4, 2, 0x51a7);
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
    // eval: accuracy of the queried value, bucketed by how far back the binding sits.
    let eval = |m: &RotorLM, rng: &mut Rng| -> (f64, [f64; 3], [usize; 3]) {
        let (mut ok, mut n) = (0.0, 0usize);
        let mut bok = [0.0; 3];
        let mut bn = [0usize; 3];
        for _ in 0..400 {
            let (t, qpos, qi) = seq(nbind, rng);
            // run the forward to the query position, read the prediction.
            let mut logit = vec![0f64; V];
            // replay: RotorLM has no incremental API here, so score via a fresh forward each token is
            // O(n); cheap at this scale. Use grad's forward by calling loss-less: reuse a tiny helper.
            logit = m.predict_at(&t, qpos);
            let pred = argmax(&logit);
            let hit = if pred == t[qpos + 1] { 1.0 } else { 0.0 };
            ok += hit;
            n += 1;
            let bucket = (qi * 3 / nbind).min(2); // 0 = nearest binding, 2 = furthest back
            bok[bucket] += hit;
            bn[bucket] += 1;
        }
        (ok / n as f64, bok, bn)
    };

    println!("associative recall: {nbind} bindings, vocab {V}, state = layers·heads·hd² (fixed)");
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
            println!("  step {step:>5}  recall {:.0}%   by distance: near {:.0}%  mid {:.0}%  FAR {:.0}%", acc * 100.0, d(0), d(1), d(2));
        }
    }
    println!(
        "  (chance = {:.0}%; FAR staying high = fixed-state retrieval at range)",
        100.0 / NVAL as f64
    );
}
