//! **Exact unlearning on a benchmark dataset**, measured rather than asserted.
//!
//! Both heads accumulate under a commutative monoid whose count component is a group, so a
//! contributor can be *subtracted* rather than trained away. This example demonstrates that on real
//! ETTh1 rows, end to end, at the level a deployment would care about: not "the weights are close"
//! but "the forecasts are identical".
//!
//! The scenario is the one that makes the property worth having. A model has been fit over a
//! training range. A block of that range then has to be withdrawn — a customer exercises erasure, a
//! sensor is found to have been miscalibrated, a venue's data licence lapses. For a gradient-trained
//! forecaster the only sound answer is to retrain without it. Here:
//!
//! ```text
//! A = fold(all)                       the deployed model
//! B = fold(all) ⊖ fold(block)         the same model with the block subtracted out
//! C = fold(all \ block)               retraining from scratch without the block
//! ```
//!
//! and the claim is `B = C` — subtraction lands exactly where retraining does. The run prints the
//! maximum absolute difference between their solved weight matrices and between their forecasts, and
//! it prints `A`'s difference from both so the reader can see the block actually mattered.
//!
//! Run with `cargo run --release --example unlearn`.

use modelfold::cast::direct::Anchor;
use modelfold::cast::linear::LinearFold;
use modelfold::cast::ltsf::{Scaler, Spec};

const HORIZON: usize = 96;

/// Largest absolute elementwise difference between two equal-length slices.
fn maxdiff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    let spec = Spec::find("ETTh1").expect("ETTh1 in SUITE");
    let raw = spec.load(&dir).expect("run bench/fetch.sh first");
    let b = spec.borders(raw[0].len());
    let cols = Scaler::fit(&raw, b[0].1).apply(&raw);
    let (lo, hi) = b[0];
    let l = spec.seq_len;

    // `fold(cols, x, y, 1)` folds the forecast origins `o ∈ [x + lookback, y − horizon]`. Working in
    // origin space rather than row space is what makes B and C exact complements rather than
    // approximately-aligned — off by even one origin and the comparison below measures nothing.
    let (o0, o1) = (lo + l, hi - HORIZON);
    let (ob0, ob1) = (o0 + (o1 - o0) / 2, o0 + 3 * (o1 - o0) / 4); // a quarter, from the middle
    let rows_of = |x: usize, y: usize| (x - l, y + HORIZON); // origin range -> fold's row arguments

    println!("# Exact unlearning — ETTh1, train origins [{o0}, {o1}], withdrawing [{ob0}, {ob1}]");
    println!(
        "# horizon {HORIZON}, lookback {l}, {} channels\n",
        cols.len()
    );

    // A — the deployed model, folded over every training origin.
    let mut a = LinearFold::new(l, HORIZON, Anchor::Mean, 24, false, 0);
    a.fold(&cols, &[], lo, hi, 1);

    // B — A with the block subtracted back out. The accumulation is never rebuilt; one re-solve.
    let mut b_fold = LinearFold::new(l, HORIZON, Anchor::Mean, 24, false, 0);
    b_fold.fold(&cols, &[], lo, hi, 1);
    let (ulo, uhi) = rows_of(ob0, ob1);
    b_fold.unfold(&cols, &[], ulo, uhi, 1);

    // C — the control: accumulate the complement directly, i.e. retrain without the block.
    let mut c = LinearFold::new(l, HORIZON, Anchor::Mean, 24, false, 0);
    let (c1lo, c1hi) = rows_of(o0, ob0 - 1);
    let (c2lo, c2hi) = rows_of(ob1 + 1, o1);
    c.fold(&cols, &[], c1lo, c1hi, 1);
    c.fold(&cols, &[], c2lo, c2hi, 1);

    println!(
        "rows folded:  A = {}   B = {}   C = {}",
        a.rows(),
        b_fold.rows(),
        c.rows()
    );
    assert_eq!(
        b_fold.rows(),
        c.rows(),
        "B and C must cover the same origins or the comparison is vacuous"
    );

    let lam = 1.0;
    let (ra, rb, rc) = (a.solve(lam), b_fold.solve(lam), c.solve(lam));

    println!(
        "\n## Solved weights (max |Δ| over {} entries)",
        ra.head.weight.len()
    );
    println!("| pair | max abs difference | meaning |");
    println!("|---|---|---|");
    println!(
        "| B vs C | {:.3e} | **subtraction vs retraining** — the claim |",
        maxdiff(&rb.head.weight, &rc.head.weight)
    );
    println!(
        "| A vs C | {:.3e} | with the block vs without — the block's actual effect |",
        maxdiff(&ra.head.weight, &rc.head.weight)
    );

    // Forecasts on the test split: the level a deployment actually observes.
    let (tlo, thi) = b[2];
    let origins: Vec<usize> = (0..(thi - tlo).saturating_sub(l + HORIZON))
        .step_by(37)
        .map(|i| tlo + i + l)
        .collect();
    let (mut bc, mut ac) = (0.0f64, 0.0f64);
    let (mut pa, mut pb, mut pc) = (vec![0.0; HORIZON], vec![0.0; HORIZON], vec![0.0; HORIZON]);
    for &o in &origins {
        for col in &cols {
            ra.predict(col, &[], o, &mut pa);
            rb.predict(col, &[], o, &mut pb);
            rc.predict(col, &[], o, &mut pc);
            bc = bc.max(maxdiff(&pb, &pc));
            ac = ac.max(maxdiff(&pa, &pc));
        }
    }
    println!(
        "\n## Forecasts on the test split ({} origins x {} channels x {HORIZON} steps)",
        origins.len(),
        cols.len()
    );
    println!("| pair | max abs difference |");
    println!("|---|---|");
    println!("| B vs C | {bc:.3e} |");
    println!("| A vs C | {ac:.3e} |");

    println!(
        "\n# Verdict: subtraction reproduces retraining to {bc:.1e} in forecast units, while the block\n\
         # itself moves forecasts by {ac:.1e} — {:.1e}x larger. The residual is f64 round-off in the\n\
         # normal equations, not an approximation to the removal.",
        if bc > 0.0 { ac / bc } else { f64::INFINITY }
    );
}
