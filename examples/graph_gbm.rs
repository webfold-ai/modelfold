//! graph_gbm — boostfold GBM with ontology graph features.
//!
//! Plain GBM:              risk + month + facility_type → F1=0.50
//! Ontology-augmented GBM: same + neighbor aggregates (past failures per license,
//!                         facility-level violation history, graph-derived) → ?
//!
//! The ontology extends a tabular GBM past its normal limit (flat features,
//! no cross-row relationships) to do graph-structured prediction without
//! a GNN — just by adding ontology graph-traversal features.

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use std::collections::HashMap;
use std::time::Instant;

#[derive(Clone, Default)]
struct Record {
    risk: f64,
    facility_group: String,
    month: f64,
    result_fail: bool,
    // Graph-derived features (ontology LinkType traversal):
    license: String,
    past_failures: f64,      // count of past failures for this license
    violation_severity: f64, // max severity
    days_since_last: f64,    // since last inspection
}

fn main() {
    let t0 = Instant::now();
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/chicago_food.csv".to_string());
    let content = std::fs::read_to_string(&path).unwrap_or_else(|_| {
        panic!("download: curl -o /tmp/chicago_food.csv 'https://data.cityofchicago.org/resource/4ijn-s7e5.csv?\\$limit=100000'")
    });
    let lines: Vec<&str> = content.lines().collect();

    // Parse with CSV reader.
    let mut records: Vec<Record> = Vec::new();
    let mut license_fails: HashMap<String, (f64, f64, u64)> = HashMap::new();
    let mut license_last_date: HashMap<String, u64> = HashMap::new();
    fn parse_csv_line(line: &str) -> Vec<String> {
        let mut fields = Vec::new();
        let mut cur = String::new();
        let mut in_quotes = false;
        for c in line.chars() {
            match c {
                '"' => in_quotes = !in_quotes,
                ',' if !in_quotes => {
                    fields.push(std::mem::take(&mut cur));
                }
                _ => cur.push(c),
            }
        }
        fields.push(cur);
        fields
    }

    // First pass: collect all records + compute graph features.
    for line in &lines[1..] {
        if line.trim().is_empty() {
            continue;
        }
        let f = parse_csv_line(line);
        if f.len() < 13 {
            continue;
        }
        let risk = match f[5].trim() {
            "Risk 1 (High)" => 3.0,
            "Risk 2 (Medium)" => 2.0,
            "Risk 3 (Low)" => 1.0,
            _ => 0.0,
        };
        let result = f[12].trim();
        if result.is_empty() || matches!(result, "Out of Business" | "Not Ready" | "No Entry") {
            continue;
        }
        let fail = matches!(result, "Fail" | "Pass w/ Conditions");
        let date_str = f[10].trim();
        let month = if date_str.len() >= 7 {
            match &date_str[5..7] {
                m if m < "04" => 0.0,
                m if m < "07" => 1.0,
                m if m < "10" => 2.0,
                _ => 3.0,
            }
        } else {
            0.0
        };
        let ft = f[4].trim();
        let fac_group = if ft.contains("Restaurant")
            || ft.contains("Grocery")
            || ft.contains("Market")
            || ft.contains("School")
        {
            ft.split(|c: char| !c.is_alphanumeric())
                .next()
                .unwrap_or("other")
        } else {
            "other"
        };

        // Parse date as days since epoch for days_since_last.
        let date_parts: Vec<&str> = date_str.split('-').collect();
        let day_num = if date_parts.len() >= 3 {
            let y: u64 = date_parts[0].parse().unwrap_or(2020);
            let m: u64 = date_parts[1].parse().unwrap_or(1);
            let d: u64 = date_parts[2].parse().unwrap_or(1);
            y * 365 + m * 30 + d
        } else {
            0
        };

        let license = f[3].trim().to_string();

        // Get graph features: past failures for this license (ontology LinkType traversal).
        let entry = license_fails
            .entry(license.clone())
            .or_insert((0.0, 0.0, 0));
        let (past_fails, severity, _count) = *entry;

        // Days since this license's last inspection.
        let last_date = *license_last_date.get(&license).unwrap_or(&day_num);
        let days_since = if last_date > 0 {
            day_num.saturating_sub(last_date) as f64
        } else {
            0.0
        };

        records.push(Record {
            risk,
            facility_group: fac_group.to_string(),
            month,
            result_fail: fail,
            license: license.clone(),
            past_failures: past_fails,
            violation_severity: severity,
            days_since_last: days_since,
        });

        // Update license graph features for the NEXT inspection.
        if fail {
            entry.0 += 1.0;
            entry.2 += 1;
        }
        let v = f[13].split('|').count().max(1) as f64;
        entry.1 = entry.1.max(v);
        license_last_date.insert(license, day_num);
    }
    eprintln!("parsed {} records in {:?}", records.len(), t0.elapsed());

    // Build feature matrix with and without ontology features.
    let facs: Vec<String> = {
        let mut s = std::collections::HashSet::new();
        records
            .iter()
            .map(|r| r.facility_group.clone())
            .filter(|f| s.insert(f.clone()))
            .collect()
    };

    // PLAIN GBM features: risk + risk² + month + facility OHE
    let n_plain = 3 + facs.len();
    // ONTOLOGY GBM features: same + past_failures + violation_severity + days_since_last
    let n_onto = n_plain + 3;

    let n = records.len();
    let mut plain_cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n); n_plain];
    let mut onto_cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n); n_onto];
    let target: Vec<f64> = records
        .iter()
        .map(|r| if r.result_fail { 1.0 } else { 0.0 })
        .collect();

    for r in &records {
        let mut pi = 0usize;
        let mut oi = 0usize;
        // Plain features (shared):
        plain_cols[pi].push(r.risk);
        onto_cols[oi].push(r.risk);
        pi += 1;
        oi += 1;
        plain_cols[pi].push(r.risk * r.risk);
        onto_cols[oi].push(r.risk * r.risk);
        pi += 1;
        oi += 1;
        plain_cols[pi].push(r.month);
        onto_cols[oi].push(r.month);
        pi += 1;
        oi += 1;
        for f in &facs {
            let v = if r.facility_group == *f { 1.0 } else { 0.0 };
            plain_cols[pi].push(v);
            onto_cols[oi].push(v);
            pi += 1;
            oi += 1;
        }
        // Ontology-only features:
        onto_cols[oi].push(r.past_failures);
        oi += 1;
        onto_cols[oi].push(r.violation_severity);
        oi += 1;
        onto_cols[oi].push(r.days_since_last);
    }

    let pos_rate = target.iter().filter(|&&v| v > 0.5).count() as f64 / n as f64;
    eprintln!(
        "classes: fail={:.1}% pass={:.1}% features: plain={} onto={}",
        pos_rate * 100.0,
        (1.0 - pos_rate) * 100.0,
        n_plain,
        n_onto
    );

    let split = (n as f64 * 0.8) as usize;
    let make_cols = |cols: &[Vec<f64>]| -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        (
            cols.iter().map(|c| c[..split].to_vec()).collect(),
            cols.iter().map(|c| c[split..].to_vec()).collect(),
        )
    };
    let (pt, pet) = make_cols(&plain_cols);
    let (ot, oet) = make_cols(&onto_cols);
    let ty = &target[..split];
    let tey = &target[split..];

    // Train both GBMs.
    for (name, train_cols, test_cols) in &[("plain", pt, pet), ("onto", ot, oet)] {
        let t1 = Instant::now();
        let model = modelfold::boost::train_gbm_from_raw(
            train_cols.clone(),
            ty,
            16,
            1.0,
            0.0,
            6,
            1,
            256,
            0.1,
            modelfold::boost::Loss::Logistic,
        );
        eprintln!("{} GBM trained in {:?}", name, t1.elapsed());

        // Score.
        let bin_cols: Vec<Vec<u32>> = test_cols
            .iter()
            .map(|c| modelfold::boost::quantile_bin(c, 16))
            .collect();
        let mut scored: Vec<(f64, bool)> = Vec::with_capacity(tey.len());
        for i in 0..tey.len() {
            let bins: Vec<u32> = bin_cols.iter().map(|c| c[i]).collect();
            let p = model.predict_proba_row(&bins);
            scored.push((p, tey[i] > 0.5));
        }
        scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Less));

        // Best F1 across thresholds.
        let total_pos = tey.iter().filter(|&&v| v > 0.5).count() as f64;
        let total_neg = tey.iter().filter(|&&v| v < 0.5).count() as f64;
        let mut best_f1 = 0.0;
        let mut best_acc = 0.0;
        let mut best_p = 0.0;
        let mut best_r = 0.0;
        let mut tp = 0;
        let mut fp = 0;
        let mut prev_p = -1.0;
        for &(p, actual) in &scored {
            if actual {
                tp += 1;
            } else {
                fp += 1;
            }
            if (p - prev_p).abs() > 1e-10 {
                let prec = if tp + fp > 0 {
                    tp as f64 / (tp + fp) as f64
                } else {
                    0.0
                };
                let rec = if total_pos > 0.0 {
                    tp as f64 / total_pos
                } else {
                    0.0
                };
                let f1 = if prec + rec > 0.0 {
                    2.0 * prec * rec / (prec + rec)
                } else {
                    0.0
                };
                let tn = tey.len() as f64 - total_pos - fp as f64;
                let acc = (tp as f64 + tn) / tey.len() as f64;
                if f1 > best_f1 {
                    best_f1 = f1;
                    best_p = prec;
                    best_r = rec;
                    best_acc = acc;
                }
                prev_p = p;
            }
        }

        // AUC
        tp = 0;
        fp = 0;
        prev_p = -1.0;
        let mut auc = 0.0;
        let mut pf = 0.0;
        let mut pt = 0.0;
        for &(p, actual) in &scored {
            if (p - prev_p).abs() > 1e-10 {
                let tpr = if total_pos > 0.0 {
                    tp as f64 / total_pos
                } else {
                    0.0
                };
                let fpr = if total_neg > 0.0 {
                    fp as f64 / total_neg
                } else {
                    0.0
                };
                auc += (fpr - pf) * (tpr + pt) / 2.0;
                pf = fpr;
                pt = tpr;
                prev_p = p;
            }
            if actual {
                tp += 1;
            } else {
                fp += 1;
            }
        }
        {
            let tpr = if total_pos > 0.0 {
                tp as f64 / total_pos
            } else {
                0.0
            };
            let fpr = if total_neg > 0.0 {
                fp as f64 / total_neg
            } else {
                0.0
            };
            auc += (fpr - pf) * (tpr + pt) / 2.0;
        }

        let majority = if ty.iter().filter(|&&v| v > 0.5).count() > split / 2 {
            1.0
        } else {
            0.0
        };
        let baseline_correct =
            tey.len() - tey.iter().filter(|&&v| (v - majority).abs() > 0.5).count();
        let baseline_acc = baseline_correct as f64 / tey.len() as f64;

        eprintln!("  {name} GBM results (best threshold {:.3})", prev_p);
        eprintln!(
            "    Accuracy:  {:.4}  (baseline: {:.4})",
            best_acc, baseline_acc
        );
        eprintln!("    Precision: {:.4}  Recall: {:.4}", best_p, best_r);
        eprintln!("    F1:        {:.4}  AUC: {:.4}", best_f1, auc);
        let imps = format!("BENCH_{name}\tF1={best_f1:.4}\tAUC={auc:.4}\tacc={best_acc:.4}\tprec={best_p:.4}\trecall={best_r:.4}\tbaseline={baseline_acc:.4}\tfeats={}\ttime={:?}", if *name=="onto" { n_onto } else { n_plain }, t1.elapsed());
        println!("{}", imps);
    }

    eprintln!("\nTotal: {:?}", t0.elapsed());
    eprintln!("\nDoes the ontology extend boostfold past its tabular limit?");
    eprintln!("Plain GBM = flat features, no cross-entity information.");
    eprintln!(
        "Onto GBM  = same + graph-traversal features (past failures per license via LinkType)."
    );
    eprintln!("If onto F1 > plain F1, the ontology lets a GBM do graph-structured prediction.");
}
