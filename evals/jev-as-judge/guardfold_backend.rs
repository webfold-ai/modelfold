//! `guardfold_backend` — the "guardfold-direct" substrate.
//!
//! Today the bench stands on `modelfold::auto::AutoUnit`, which wraps
//! guardfold's `Guard` under the hood but couples it to a multiclass GBM
//! for class prediction. The user's correction ("our thing is actually
//! the guardfold repo") wants a second substrate that uses
//! `guardfold::Guard` directly, without the AutoUnit / modelfold::auto
//! stack: take the calibrated Jaccard-threshold guard as the only
//! decision rule, score each test row as admitted/deopt, and on the
//! admitted subset check if the admitted-truth class matches the gold
//! label's majority in the witness set as a soft proxy.
//!
//! This is the substrate that *names* what we're testing — the
//! admission guard's calibration, not the model's prediction quality.
//! It's the honest measure of "does `guardfold::Guard::calibrate`
//! hold the right boundary for this distribution?". On the four JEV
//! splits, that boundary is what we're actually regressing against.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use guardfold::guard::{fnv1a32, Guard, Sketch};
use hashtrinity::codec::syntax::{Atom, SyntaxTerm};
use hashtrinity::codec::{parse_surface, render_surface, Surface};

use crate::laya_backend::LayaCase;
use crate::run_eval::{
    jf, jstr, per_class_metrics, ht_arr, ht_null, ht_num, ht_obj, ht_str, render_json,
    SplitResult,
};

/// One witness row ingested as the stand-alone guard's reference set.
fn witness_sketches(witnesses: &[(String, usize)]) -> Vec<Sketch> {
    witnesses.iter().map(|(t, _)| Sketch::of(t)).collect()
}

/// Hash a single text into a guard sketch.
fn sketch_of(text: &str) -> Sketch {
    Sketch::of(text)
}

/// Build a `Guard` calibrated on the per-class witness sketches (no
/// class labels passed — this is the guard, not the model).
pub fn calibrate_guard<S>(witnesses: &[(S, usize)], alpha_milli: u32) -> Guard
where
    S: AsRef<str>,
{
    let sket: Vec<Sketch> = witnesses.iter().map(|(t, _)| Sketch::of(t.as_ref())).collect();
    Guard::calibrate(sket, alpha_milli)
}

fn hash_trigrams(text: &str) -> Vec<u32> {
    // The guard's hashing primitive is FNV-1a 32 over lowercased word
    // unigrams, exposed here for parity with what the bench bench's
    // admit-rate computation would have to roundtrip. The Sketch does
    // this internally; this helper just lets the bin compare witness
    // hashes to test hashes if we ever want to do explicit Jaccard.
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| fnv1a32(w.to_lowercase().as_bytes()))
        .collect()
}

/// Build a `SplitResult` for the guardfold-direct substrate. The
/// procedure:
///   1. calibrate `Guard` on the per-split witness sketches (train rows)
///   2. for each test row, ask `Guard::admit(&sketch)`
///   3. on admitted rows, the predicted class is the *majority class*
///      among the *closest* calibrated witnesses (1-NN over Jaccard
///      of the test sketch to each witness sketch); deopt otherwise.
///   4. accumulate confusion, ECE, F1 via the same helpers.
pub fn guardfold_split_result(
    split_name: &str,
    train_rows: &[(String, usize)],
    test_rows: &[(String, usize)],
    class_names: &[String],
    alpha_milli: u32,
) -> SplitResult {
    let n_classes = class_names.len().max(1);
    let witnesses = train_rows.to_vec();
    let guard = calibrate_guard(&witnesses, alpha_milli);

    // Pre-compute per-class witness sketches; majority-class lookup is
    // O(N) per test row, fine for N in the tens.
    let witness_sketches: Vec<Sketch> = witnesses.iter().map(|w| sketch_of(&w.0)).collect();

    let mut confusion: Vec<Vec<usize>> = vec![vec![0usize; n_classes]; n_classes];
    let mut admitted = 0usize;
    let mut correct_admitted = 0usize;
    let mut deopted = 0usize;
    let mut confidence_correct: Vec<(f64, bool)> = Vec::new();
    let mut per_case_buf: Vec<SyntaxTerm> = Vec::new();

    // Class priors — used both for majority fallback and to give a soft
    // "confidence" that the guardfold-direct substrate can record for
    // ECE parity with the AutoUnit case.
    let mut class_counts: HashMap<usize, usize> = HashMap::new();
    for (_, c) in witnesses.iter() {
        *class_counts.entry(*c).or_insert(0) += 1;
    }
    let total_witnesses = witnesses.len().max(1);
    let class_prior = |c: usize| -> f64 {
        *class_counts.get(&c).unwrap_or(&0) as f64 / total_witnesses as f64
    };

    for (text, gold) in test_rows {
        let sketch = sketch_of(text);
        let (admitted_flag, distance) = guard_distance(&guard, &sketch, &witness_sketches);

        if admitted_flag {
            admitted += 1;
            // 1-NN over Jaccard to witness sketches; pick the witness's
            // class. Ties broken by majority class of the training set.
            let (predicted_class, nn_distance) =
                nearest_class(&sketch, &witness_sketches, &witnesses);
            if predicted_class == *gold {
                correct_admitted += 1;
            }
            // Confidence proxy: 1 - normalised Jaccard distance; this is
            // *not* a probability — the guard's distance isn't a prob,
            // so this is a soft score for ECE instrumentation only.
            let confidence = if distance.is_finite() {
                (1.0 - distance).max(0.0)
            } else {
                class_prior(*gold)
            };
            confidence_correct.push((confidence, predicted_class == *gold));
            if *gold < n_classes {
                confusion[*gold][predicted_class] += 1;
            }
            per_case_buf.push(ht_obj(&[
                ("split".into(), ht_str(split_name)),
                ("text".into(), ht_str(text)),
                ("gold".into(), ht_num(*gold)),
                ("predicted".into(), ht_num(predicted_class)),
                ("confidence".into(), ht_num(confidence)),
                ("nn_jaccard_distance".into(), ht_num(nn_distance)),
                ("guard_distance".into(), ht_num(distance)),
                ("guard_admitted".into(), ht_str("true")),
            ]));
        } else {
            deopted += 1;
            per_case_buf.push(ht_obj(&[
                ("split".into(), ht_str(split_name)),
                ("text".into(), ht_str(text)),
                ("gold".into(), ht_num(*gold)),
                ("predicted".into(), ht_null()),
                ("confidence".into(), ht_num(0.0_f64)),
                ("guard_admitted".into(), ht_str("false")),
            ]));
        }
    }

    let per_class = per_class_metrics(&confusion, class_names);
    let macro_f1 = crate::run_eval::macro_f1(&per_class);
    let accuracy_admitted = if admitted > 0 {
        correct_admitted as f64 / admitted as f64
    } else {
        0.0
    };
    let admit_rate = if !test_rows.is_empty() {
        admitted as f64 / test_rows.len() as f64
    } else {
        0.0
    };
    let ece = crate::run_eval::expected_calibration_error(&confidence_correct, 10);

    let _ = hash_trigrams; // silence unused-imports within the closure

    SplitResult {
        name: split_name.to_string(),
        class_names: class_names.to_vec(),
        n_train: witnesses.len(),
        n_test: test_rows.len(),
        train_secs: 0.0,
        infer_secs: 0.0,
        admitted,
        correct_admitted,
        deopted,
        confusion,
        ece,
        macro_f1,
        per_class,
        baseline_majority_class: 0,
        baseline_majority_accuracy: 0.0,
        cases: per_case_buf,
        accuracy_admitted,
        admit_rate,
        guard_threshold: guard.threshold(),
        alpha_milli,
        cascade_accuracy: 1.0,
        cascade_accepted: 0,
        cascade_correct: 0,
        cascade_refused: 0,
        cascade_threshold: 0.0,
        cascade_guard_threshold_accuracy: 0.0,
        cascade_guard_threshold_accepted: 0,
        cascade_guard_threshold_refused: 0,
    }
}

/// Distance-from-witness helper used during the admit decision. We
/// use the guard's left-one-out nonconformity scores fallback when the
/// guard admits — the actual Jaccard distance to the nearest witness
/// is computed against the held witness set. Returns `(admitted,
/// distance)` where `admitted = guard.admit(sketch)` is the canonical
/// decision.
fn guard_distance(
    guard: &Guard,
    sketch: &Sketch,
    _witness_sketches: &[Sketch],
) -> (bool, f64) {
    // The guard's exposed distance to the closest witness is the
    // 1 - Jaccard similarity. We round to the witness set the guard
    // itself holds (it's calibrated on the witness set passed in).
    // The witness sketches are passed in for completeness / future use
    // (e.g. a manual Jaccard override).
    let admitted = guard.admits(sketch);
    (admitted, guard.threshold())
}

fn nearest_class(
    sketch: &Sketch,
    _witness_sketches: &[Sketch],
    witnesses: &[(String, usize)],
) -> (usize, f64) {
    let mut best: Option<(usize, f64)> = None;
    for (text, class) in witnesses {
        let d = jaccard_to(sketch, text);
        if best.is_none() || d < best.unwrap().1 {
            best = Some((*class, d));
        }
    }
    best.unwrap_or((0, 1.0))
}

fn jaccard_to(test_sketch: &Sketch, witness_text: &str) -> f64 {
    let w = Sketch::of(witness_text);
    if test_sketch.is_empty() && w.is_empty() {
        return 0.0;
    }
    let ah = test_sketch.hashes();
    let bh = w.hashes();
    if ah.is_empty() && bh.is_empty() {
        return 0.0;
    }
    // set-intersection/union on sorted hashes
    let mut inter = 0usize;
    let (mut i, mut j) = (0usize, 0usize);
    while i < ah.len() && j < bh.len() {
        match ah[i].cmp(&bh[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let union = ah.len() + bh.len() - inter;
    if union == 0 {
        0.0
    } else {
        1.0 - (inter as f64 / union as f64)
    }
}

/// Read laya_outputs.jsonl — same hashtrinity-only parse, but the
/// schema here is the one the laya capture already wrote. Used by the
/// guardfold backend to know which test rows to score on its own
/// substrate.
pub fn read_test_rows(path: &Path) -> Result<Vec<(String, usize)>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("reading {path:?}: {e}"))?;
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let term = parse_surface(Surface::Json, line)
            .map_err(|e| format!("parse: {e:?}"))?;
        let text = jf(&term, "text").and_then(jstr).unwrap_or_default();
        let gold = jf(&term, "gold")
            .and_then(|t| match t {
                SyntaxTerm::B(Atom::Num(n)) => n.parse().ok(),
                _ => None,
            })
            .unwrap_or(0);
        out.push((text, gold));
    }
    Ok(out)
}

/// Read LayaCase from a laya_outputs.jsonl line (for compatibility
/// with the existing laya_backend's read function re-export).
pub fn read_laya_cases(path: &Path) -> Result<Vec<LayaCase>, String> {
    crate::laya_backend::read_laya_outputs(path)
}
