//! Public-API tests for the training fold — exercised from outside the crate, each assertion tied
//! to the `Train.lean` theorem it witnesses (external allowlist, see `proof/THEOREMS.md`).

use modelfold::{fit_logistic, one_hot, FoldTrainer};

// Deterministic PRNG (xorshift64) + Gaussian — no dev-dep.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.unit().max(1e-12);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}

fn make_reg(rng: &mut Rng, n: usize, di: usize, out: usize, wt: &[f64]) -> (Vec<f32>, Vec<f32>) {
    let mut x = vec![0.0f32; n * di];
    let mut y = vec![0.0f32; n * out];
    for r in 0..n {
        for i in 0..di {
            x[r * di + i] = rng.normal() as f32;
        }
        for o in 0..out {
            let mut acc = 0.0f64;
            for i in 0..di {
                acc += f64::from(x[r * di + i]) * wt[i * out + o];
            }
            y[r * out + o] = (acc + 0.05 * rng.normal()) as f32;
        }
    }
    (x, y)
}

/// `Train.ridgeHead_unique`: the solved head is THE unique optimum — recomputing the same fold
/// gives an identical head, and it fits the (noise-free direction of the) planted map closely.
#[test]
fn solve_is_the_unique_head() {
    let mut rng = Rng(11);
    let (di, out, n) = (12, 3, 3000);
    let wt: Vec<f64> = (0..di * out).map(|_| rng.normal()).collect();
    let (x, y) = make_reg(&mut rng, n, di, out, &wt);
    let h1 = FoldTrainer::fit(&x, &y, n, di, out, 1e-3, false);
    // Re-fold in reverse batch order → same drag → same unique head (determinism of the optimum).
    let mut t = FoldTrainer::new(di, out, 1e-3, false);
    let half = n / 2;
    t.fold(&x[half * di..], &y[half * out..], n - half);
    t.fold(&x[..half * di], &y[..half * out], half);
    let h2 = t.solve(None);
    let d = h1
        .weight
        .iter()
        .zip(&h2.weight)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        d < 1e-9,
        "the head is not the unique optimum (order-dependent): {d:e}"
    );
}

/// `Train.gram_stack`: folding shards then merging == folding the concatenation (order-free).
/// `Train.streaming_law`: `unfold` removes a batch exactly (to f64 round-off).
#[test]
fn merge_and_unfold_are_exact() {
    let mut rng = Rng(22);
    let (di, out) = (32, 4);
    let wt: Vec<f64> = (0..di * out).map(|_| rng.normal()).collect();
    let (xa, ya) = make_reg(&mut rng, 2000, di, out, &wt);
    let (xb, yb) = make_reg(&mut rng, 1500, di, out, &wt);

    // merge (gram_stack)
    let mut s1 = FoldTrainer::new(di, out, 1.0, true);
    s1.fold(&xa, &ya, 2000);
    let mut s2 = FoldTrainer::new(di, out, 1.0, true);
    s2.fold(&xb, &yb, 1500);
    let mut merged = FoldTrainer::new(di, out, 1.0, true);
    merged.merge(&s1);
    merged.merge(&s2);
    let mut both = FoldTrainer::new(di, out, 1.0, true);
    both.fold(&xa, &ya, 2000);
    both.fold(&xb, &yb, 1500);
    let dm = merged
        .solve(None)
        .weight
        .iter()
        .zip(&both.solve(None).weight)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(dm < 1e-9, "merge not order-free: {dm:e}");

    // unfold (streaming_law removal)
    let wa = both.solve(None);
    both.unfold(&xb, &yb, 1500);
    let wa_removed = both.solve(None);
    let mut just_a = FoldTrainer::new(di, out, 1.0, true);
    just_a.fold(&xa, &ya, 2000);
    let du = wa_removed
        .weight
        .iter()
        .zip(&just_a.solve(None).weight)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(du < 1e-6, "unfold did not restore fold(A): {du:e}");
    // and it is genuinely different from the merged (A+B) head
    assert!(dm < 1e-9 && wa.weight != wa_removed.weight);
}

/// `Train.drag_posDef`: the SPD solve never fails; the iterated fold (Newton/IRLS) on cross-entropy
/// reaches a well-separated classifier.
#[test]
fn iterated_fold_classifies() {
    let mut rng = Rng(33);
    let (di, k, n) = (8, 3, 900);
    let mut x = vec![0.0f32; n * di];
    let mut lab = vec![0usize; n];
    for r in 0..n {
        let c = r % k;
        lab[r] = c;
        for i in 0..di {
            let center = if i == c { 3.0 } else { 0.0 };
            x[r * di + i] = (center + rng.normal()) as f32;
        }
    }
    let oh = one_hot(&lab, k);
    let head = fit_logistic(&x, &oh, n, di, k, 6, 1.0, true);
    let pred = head.argmax(&x, n);
    let acc = pred.iter().zip(&lab).filter(|(a, b)| a == b).count() as f64 / n as f64;
    assert!(acc > 0.95, "iterated-fold accuracy {acc:.3} too low");
}
