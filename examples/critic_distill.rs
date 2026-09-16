//! Distilling oci-agent's Critic verdict rule — a closed-form classifier
//! ([`modelfold::foldtrain::fit_logistic`], Newton/IRLS, not SGD) recovering the EXACT
//! deterministic three-tier decision rule oci-agent's own team already hand-wrote.
//!
//! SCOPE: this is the concrete, measured half of the autofold-vs-oci-agent's-Critic architecture
//! comparison. Per this session's own research pass (reading `oci_agent/critic.py` and
//! `evals/smoketest/judge.py` directly): the real agent loop's `Critic` class ALWAYS calls an LLM
//! (`chat(...)`, every invocation) — but the decision rule it is asked to apply is fully
//! deterministic and independently reimplemented, LLM-free, in `judge.py::judge_deterministic()`:
//!
//! ```text
//! balance_fail = smd is not None and smd >= 0.2
//! overlap_warn = ov  is not None and ov  >  0.10
//! placebo_warn = pp  is not None and pp  <  0.05
//! if balance_fail:                satisfaction = "not_satisfactory"
//! elif overlap_warn or placebo_warn: satisfaction = "satisfactory_with_caveats"
//! else:                            satisfaction = "fully_satisfactory"
//! ```
//!
//! This reframes autofold's actual pitch here, honestly: NOT "approximate an opaque LLM
//! judgment" — the ground truth is already a hand-specified, 3-feature, 2-threshold monotone rule
//! their own benchmark harness ships. The question is whether a closed-form classifier can
//! losslessly (or near-losslessly) compile it — a differential-replay check
//! (`autofold-vs-auto/PAPER.md`'s own H1: "repeated traces contain a stable compilable core,
//! replay accuracy"), not an approximation quality question.
//!
//! REFERENCE: `oci_agent/critic.py`, `evals/smoketest/judge.py` (`Netflix-Skunkworks/oci-agent`,
//! read via `gh api` this session). The synthetic diagnostic distributions below are NOT read from
//! oci-agent (they don't publish a diagnostic-value dataset) — REFERENCE: NONE for the sampling
//! distribution, inventing a reasonable coverage of the three threshold boundaries.

use modelfold::foldtrain::{fit_logistic, one_hot};

struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn unit(&mut self) -> f64 {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// oci-agent's OWN deterministic rule (`evals/smoketest/judge.py::judge_deterministic`), ported
/// verbatim as the ground-truth label function. 0=not_satisfactory, 1=satisfactory_with_caveats,
/// 2=fully_satisfactory (matching `judge.py`'s severity ordering).
fn judge_deterministic(smd: f64, overlap_frac: f64, placebo_p: f64) -> usize {
    let balance_fail = smd >= 0.2;
    let overlap_warn = overlap_frac > 0.10;
    let placebo_warn = placebo_p < 0.05;
    if balance_fail {
        0
    } else if overlap_warn || placebo_warn {
        1
    } else {
        2
    }
}

fn main() {
    const N: usize = 6000;
    const TRAIN_FRAC: f64 = 0.7;
    let mut rng = Rng(0x5EC0_5DAB_C317_1C4E);

    // Diagnostic triples, oversampled near the three decision boundaries (0.2, 0.10, 0.05) so the
    // classification task actually exercises the boundary rather than the easy interior.
    let mut smd = vec![0.0; N];
    let mut overlap = vec![0.0; N];
    let mut placebo = vec![0.0; N];
    let mut label = vec![0usize; N];
    for i in 0..N {
        smd[i] = rng.unit() * 0.5; // U(0, 0.5), boundary at 0.2
        overlap[i] = rng.unit() * 0.3; // U(0, 0.3), boundary at 0.10
        placebo[i] = rng.unit(); // U(0, 1), boundary at 0.05
        label[i] = judge_deterministic(smd[i], overlap[i], placebo[i]);
    }

    let n_train = (N as f64 * TRAIN_FRAC) as usize;
    let (train_idx, test_idx): (Vec<usize>, Vec<usize>) = (0..N).partition(|&i| i < n_train);

    let build_x = |idx: &[usize]| -> Vec<f32> {
        idx.iter()
            .flat_map(|&i| [smd[i] as f32, overlap[i] as f32, placebo[i] as f32])
            .collect()
    };
    let x_train = build_x(&train_idx);
    let x_test = build_x(&test_idx);
    let y_train_labels: Vec<usize> = train_idx.iter().map(|&i| label[i]).collect();
    let y_train = one_hot(&y_train_labels, 3);

    let start = std::time::Instant::now();
    let head = fit_logistic(&x_train, &y_train, train_idx.len(), 3, 3, 25, 1.0, true);
    let train_elapsed = start.elapsed();

    let preds = head.argmax(&x_test, test_idx.len());
    let mut correct = 0usize;
    let mut confusion = [[0usize; 3]; 3]; // [true][predicted]
    for (j, &i) in test_idx.iter().enumerate() {
        let truth = label[i];
        let pred = preds[j];
        confusion[truth][pred] += 1;
        if truth == pred {
            correct += 1;
        }
    }
    let accuracy = correct as f64 / test_idx.len() as f64;

    // Boundary-adjacent subset: within 0.02/0.01/0.01 of a threshold — the genuinely hard cases,
    // reported separately since interior accuracy alone would overstate how tight the compile is.
    let near_boundary: Vec<usize> = test_idx
        .iter()
        .filter(|&&i| {
            (smd[i] - 0.2).abs() < 0.02
                || (overlap[i] - 0.10).abs() < 0.01
                || (placebo[i] - 0.05).abs() < 0.01
        })
        .copied()
        .collect();
    let near_boundary_correct = near_boundary
        .iter()
        .filter(|&&i| {
            let j = test_idx.iter().position(|&t| t == i).unwrap();
            preds[j] == label[i]
        })
        .count();

    println!("# Distilling oci-agent's Critic verdict rule — FoldTrainer::fit_logistic (Newton/IRLS) vs the known judge_deterministic rule");
    println!("# {N} synthetic diagnostic triples ({} train, {} test), 3 features (smd, overlap_frac, placebo_p), 3 classes\n", train_idx.len(), test_idx.len());
    println!(
        "Training time: {:.4}s (25 Newton/IRLS iterations, no SGD)\n",
        train_elapsed.as_secs_f64()
    );
    println!("## Result — held-out exact-match accuracy against the KNOWN deterministic rule\n");
    println!("| metric | value |");
    println!("|---|---|");
    println!(
        "| overall accuracy | {:.2}% ({correct}/{}) |",
        accuracy * 100.0,
        test_idx.len()
    );
    println!(
        "| near-boundary accuracy (within 0.01-0.02 of any threshold) | {:.2}% ({near_boundary_correct}/{}) |",
        100.0 * near_boundary_correct as f64 / near_boundary.len().max(1) as f64,
        near_boundary.len()
    );
    println!("\nConfusion matrix (rows=true, cols=predicted; 0=not_satisfactory, 1=caveats, 2=fully_satisfactory):");
    println!("|  | pred 0 | pred 1 | pred 2 |");
    println!("|---|---|---|---|");
    for (t, row) in confusion.iter().enumerate() {
        println!("| true {t} | {} | {} | {} |", row[0], row[1], row[2]);
    }

    println!(
        "\nCaveat stated plainly: this is a differential-replay check against a KNOWN closed-form"
    );
    println!(
        "rule (oci-agent's own judge_deterministic), not a distillation of the real LLM Critic's"
    );
    println!(
        "actual behavior — whether the LLM Critic agrees with judge_deterministic in practice is"
    );
    println!("an open empirical question (oci-agent's own judge.py --judge-mode both was built to");
    println!(
        "answer it; not run here, no access to their live pipeline). This also does not build"
    );
    println!(
        "the conformal Guard/Ratchet promotion-gate wrapper autofold's real architecture uses —"
    );
    println!(
        "only the distillation half (fit_logistic recovering the boundary), not the admission-"
    );
    println!("control half. A linear decision boundary is also the right function class here BY");
    println!(
        "CONSTRUCTION (judge_deterministic's own rule is a union of axis-aligned halfspaces on"
    );
    println!("the 3 raw features) — this is not evidence a linear classifier would recover an");
    println!("arbitrary nonlinear rule equally well.");
}
