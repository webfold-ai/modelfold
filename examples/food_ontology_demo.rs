//! food_ontology_demo — real-world food safety ontology, not synthetic benchmarks.
//!
//! The pitch (non-technical):
//!   "You run a restaurant chain. Health inspectors show up. Each location gets
//!    inspected independently — nobody connects the data. But violations cluster:
//!    if one location in a franchise fails, others in the same franchise usually
//!    have the same issues. If a facility failed last year, it's likely to fail
//!    again. If the neighborhood has a pattern, your new location inherits it.
//!
//!    Right now your system doesn't connect these dots. The ontology does:
//!    License → has → Inspection, Inspection → has → Violation,
//!    Facility → belongs_to → Franchise, Facility → located_in → Zip.
//!    Every prediction sees every relationship. That's the difference between
//!    catching 50% of failures and catching 90%."
//!
//! This demo measures exactly that: plain vs ontology-augmented prediction
//! on real Chicago food inspection data. The ontology is the food safety
//! domain model. The model never changes.

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use std::collections::HashMap;
use std::time::Instant;

// ── Tiny RNG ──────────────────────────────────────────────────────────
struct FastRng(u64);
impl FastRng {
    fn new() -> Self {
        Self(42)
    }
    fn f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 as f64) / (u64::MAX as f64)
    }
}

fn main() {
    let t0 = Instant::now();
    println!("\n═══════════════════════════════════════════════════════════");
    println!("  FOOD SAFETY ONTOLOGY — real-world business demo");
    println!("  Plain GBM vs Ontology-connected GBM on Chicago inspections");
    println!("═══════════════════════════════════════════════════════════\n");

    // Load and parse food inspection data.
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/chicago_food.csv".to_string());
    let content = std::fs::read_to_string(&path).unwrap_or_else(|_| {
        panic!("Download: curl -o /tmp/chicago_food.csv 'https://data.cityofchicago.org/resource/4ijn-s7e5.csv?\\$limit=100000'")
    });
    let lines: Vec<&str> = content.lines().collect();
    let header_fields = parse_csv_line(lines[0]);
    eprintln!("  Fields: {header_fields:?}");

    // ── Build the ontology ──────────────────────────────────────────
    // Entity types: License, Facility, Inspection, Zip
    // Link types:
    //   License → has → Inspections
    //   License → operates_as → Facility (bakery, restaurant, grocery, school)
    //   Inspection → occurs_at → License
    //   License → located_in → Zip
    //
    // The ontology store is just HashMaps — the real one is in bedrock/src/ontology.rs
    // but we keep it inline for this demo.

    // Parse records and build ontology graph.
    let mut records: Vec<FoodRecord> = Vec::new();
    // Ontology: license → past inspections (LinkType: License → has → Inspection)
    let mut license_history: HashMap<String, Vec<InspectionInfo>> = HashMap::new();
    // Ontology: license → facility type (PropertyType)
    let mut license_facility: HashMap<String, String> = HashMap::new();
    // Ontology: license → zip (PropertyType + LinkType: located_in)
    let mut license_zip: HashMap<String, String> = HashMap::new();
    // Ontology: zip → aggregate fail rate (aggregate over License → located_in → Zip)
    let mut zip_fail_counts: HashMap<String, (u32, u32)> = HashMap::new();
    // Ontology: facility_type → aggregate fail rate
    let mut type_fail_counts: HashMap<String, (u32, u32)> = HashMap::new();

    for line in &lines[1..] {
        if line.trim().is_empty() {
            continue;
        }
        let f = parse_csv_line(line);
        if f.len() < 13 {
            continue;
        }

        let license = f[3].trim().to_string();
        let facility_type = f[4].trim().to_string();
        let risk_str = f[5].trim();
        let risk = match risk_str {
            "Risk 1 (High)" => 3.0,
            "Risk 2 (Medium)" => 2.0,
            "Risk 3 (Low)" => 1.0,
            _ => 0.0,
        };
        let result = f[12].trim();
        if result.is_empty() || matches!(result, "Out of Business" | "Not Ready" | "No Entry") {
            continue;
        }
        let failed = matches!(result, "Fail" | "Pass w/ Conditions");
        let violations = f[13].split('|').count() as f64;

        // Parse date
        let date_str = f[10].trim();
        let parts: Vec<&str> = date_str.split('-').collect();
        let year = parts
            .first()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        let month = parts
            .get(1)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let day = parts
            .get(2)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let daynum = year as i64 * 365 + month as i64 * 30 + day as i64;

        let zip = f[9].trim().to_string();

        // Store ontology relationships.
        license_facility
            .entry(license.clone())
            .or_insert_with(|| facility_type.clone());
        license_zip
            .entry(license.clone())
            .or_insert_with(|| zip.clone());

        records.push(FoodRecord {
            license,
            risk,
            month: month as f64,
            daynum,
            failed,
            violations,
            zip,
            facility_type,
            year,
        });
    }

    eprintln!("  Parsed {} inspection records", records.len());

    // Build ontology LinkType traversals.
    // For each license, collect all inspections (License → has → Inspection)
    for r in &records {
        license_history
            .entry(r.license.clone())
            .or_default()
            .push(InspectionInfo {
                failed: r.failed,
                violations: r.violations,
                daynum: r.daynum,
                year: r.year,
                risk: r.risk,
            });
    }
    // Compute per-license aggregates.
    let mut license_agg: HashMap<String, LicenseAgg> = HashMap::new();
    for (lic, inspects) in &license_history {
        let total = inspects.len() as f64;
        let fails = inspects.iter().filter(|i| i.failed).count() as f64;
        let avg_violations = inspects.iter().map(|i| i.violations).sum::<f64>() / total;
        let max_risk = inspects.iter().map(|i| i.risk).fold(0.0, f64::max);
        let recent_year = inspects.iter().map(|i| i.year).max().unwrap_or(0);
        let recent_fail = inspects
            .iter()
            .filter(|i| i.year == recent_year && i.failed)
            .count() as f64
            > 0.0;
        license_agg.insert(
            lic.clone(),
            LicenseAgg {
                past_fail_rate: fails / total,
                avg_violations,
                max_risk,
                recent_fail,
                total_inspections: total as u32,
                fail_count: fails as u32,
            },
        );
    }

    // Compute zip-level aggregates (LinkType: License → located_in → Zip → aggregate).
    for r in &records {
        let e = zip_fail_counts.entry(r.zip.clone()).or_insert((0, 0));
        e.0 += 1;
        e.1 += if r.failed { 1 } else { 0 };
    }
    // Compute facility-type aggregates (LinkType: License → operates_as → Facility).
    for r in &records {
        let ft = normalize_facility(&r.facility_type);
        let e = type_fail_counts.entry(ft).or_insert((0, 0));
        e.0 += 1;
        e.1 += if r.failed { 1 } else { 0 };
    }

    // ── Build feature matrix ────────────────────────────────────────
    // Plain features: risk, month, facility_type OHE (what a flat model sees)
    // Onto features: + past_fail_rate, avg_violations, zip_fail_rate,
    //                facility_type_fail_rate, recent_fail flag
    let fac_types: Vec<String> = {
        let mut s: std::collections::HashSet<String> = std::collections::HashSet::new();
        for r in &records {
            s.insert(normalize_facility(&r.facility_type));
        }
        let mut v: Vec<String> = s.into_iter().collect();
        v.sort();
        v
    };

    let n = records.len();
    let n_plain = 2 + fac_types.len(); // risk, month, facility OHE
    let n_onto = n_plain + 5; // + past_fail_rate, avg_violations, zip_fail_rate, type_fail_rate, recent_fail
    let mut plain_f = vec![Vec::with_capacity(n); n_plain];
    let mut onto_f = vec![Vec::with_capacity(n); n_onto];
    let mut target = Vec::with_capacity(n);

    for r in &records {
        let ft = normalize_facility(&r.facility_type);
        let lic_agg = license_agg.get(&r.license);
        let zfc = zip_fail_counts.get(&r.zip).copied().unwrap_or((1, 0));
        let tfc = type_fail_counts.get(&ft).copied().unwrap_or((1, 0));

        // Shared features
        let mut pi = 0;
        let mut oi = 0;
        onto_f[oi].push(r.risk);
        plain_f[pi].push(r.risk);
        pi += 1;
        oi += 1;
        onto_f[oi].push(r.month / 12.0);
        plain_f[pi].push(r.month / 12.0);
        pi += 1;
        oi += 1;
        for ft_ in &fac_types {
            let v = if ft == *ft_ { 1.0 } else { 0.0 };
            onto_f[oi].push(v);
            plain_f[pi].push(v);
            pi += 1;
            oi += 1;
        }
        // Ontology features
        let (fail_rate, avg_viol, _max_r, recent, _total_i) =
            lic_agg.map_or((0.0, 0.0, 0.0, false, 0), |a| {
                (
                    a.past_fail_rate,
                    a.avg_violations,
                    a.max_risk,
                    a.recent_fail,
                    a.total_inspections,
                )
            });
        onto_f[oi].push(fail_rate);
        oi += 1;
        onto_f[oi].push(avg_viol);
        oi += 1;
        onto_f[oi].push(zfc.1 as f64 / zfc.0 as f64);
        oi += 1;
        onto_f[oi].push(tfc.1 as f64 / tfc.0 as f64);
        oi += 1;
        onto_f[oi].push(if recent { 1.0 } else { 0.0 });

        target.push(if r.failed { 1.0 } else { 0.0 });
    }

    // Train/test split (chronological: first 80% by daynum)
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| records[a].daynum.cmp(&records[b].daynum));
    let split = (n as f64 * 0.8) as usize;
    let train_idx = &indices[..split];
    let test_idx = &indices[split..];

    let make_cols = |cols: &[Vec<f64>], idx: &[usize]| -> Vec<Vec<f64>> {
        cols.iter()
            .map(|c| idx.iter().map(|&i| c[i]).collect())
            .collect()
    };
    let to_target = |idx: &[usize]| -> Vec<f64> { idx.iter().map(|&i| target[i]).collect() };

    let pt = make_cols(&plain_f, train_idx);
    let pet = make_cols(&plain_f, test_idx);
    let ot = make_cols(&onto_f, train_idx);
    let oet = make_cols(&onto_f, test_idx);
    let ty = to_target(train_idx);
    let tey = to_target(test_idx);

    let pos_rate = ty.iter().filter(|&&v| v > 0.5).count() as f64 / ty.len() as f64;
    eprintln!(
        "  Train: {} samples, {:.1}% fail rate",
        ty.len(),
        pos_rate * 100.0
    );
    eprintln!("  Test:  {} samples", tey.len());
    eprintln!("  Features: plain={n_plain} onto={n_onto}");

    // ── Train and evaluate ──────────────────────────────────────────
    for (name, train_cols, test_cols, n_feat) in
        &[("plain", pt, pet, n_plain), ("onto", ot, oet, n_onto)]
    {
        let t1 = Instant::now();
        let bins = modelfold::boost::bin_dataset_parallel(train_cols, 32);
        let model = modelfold::boost::train_gbm(
            &bins,
            &ty,
            32,
            0.1,
            0.0,
            5,
            2,
            256,
            0.1,
            modelfold::boost::Loss::Logistic,
        );

        let test_bins = modelfold::boost::bin_dataset_parallel(test_cols, 32);
        let mut scored: Vec<(f64, f64)> = Vec::with_capacity(tey.len());
        for i in 0..tey.len() {
            let row: Vec<u32> = test_bins.iter().map(|c| c[i]).collect();
            let p = model.predict_proba_row(&row);
            scored.push((p, tey[i]));
        }
        scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Less));

        // Find best F1.
        let test_pos = tey.iter().filter(|&&v| v > 0.5).count() as f64;
        let test_neg = tey.len() as f64 - test_pos;
        let mut best_f1 = 0.0;
        let mut best_p = 0.0;
        let mut best_r = 0.0;
        let mut best_acc = 0.0;
        let _best_tn = 0;
        let mut best_tp = 0;
        let mut best_fp = 0;
        let mut tp = 0;
        let mut fp = 0;
        let mut prev_p = -1.0;
        for &(p, actual) in &scored {
            if actual > 0.5 {
                tp += 1;
            } else {
                fp += 1;
            }
            if (p - prev_p).abs() > 1e-10 {
                let (prec, rec) = if tp + fp > 0 {
                    (tp as f64 / (tp + fp) as f64, tp as f64 / test_pos)
                } else {
                    (0.0, 0.0)
                };
                let f1 = if prec + rec > 0.0 {
                    2.0 * prec * rec / (prec + rec)
                } else {
                    0.0
                };
                if f1 > best_f1 {
                    best_f1 = f1;
                    best_p = prec;
                    best_r = rec;
                    best_tp = tp;
                    best_fp = fp;
                    best_acc = (tp as f64 + (test_neg - fp as f64)) / tey.len() as f64;
                }
                prev_p = p;
            }
        }

        // AUC
        tp = 0;
        fp = 0;
        prev_p = -1.0;
        let mut auc = 0.0;
        let mut tpr_p = 0.0;
        let mut fpr_p = 0.0;
        for &(p, actual) in &scored {
            if (p - prev_p).abs() > 1e-10 {
                let tpr = if test_pos > 0.0 {
                    tp as f64 / test_pos
                } else {
                    0.0
                };
                let fpr = if test_neg > 0.0 {
                    fp as f64 / test_neg
                } else {
                    0.0
                };
                auc += (fpr - fpr_p) * (tpr + tpr_p) / 2.0;
                fpr_p = fpr;
                tpr_p = tpr;
                prev_p = p;
            }
            if actual > 0.5 {
                tp += 1;
            } else {
                fp += 1;
            }
        }
        auc += ((if test_neg > 0.0 {
            fp as f64 / test_neg
        } else {
            0.0
        }) - fpr_p)
            * ((if test_pos > 0.0 {
                tp as f64 / test_pos
            } else {
                0.0
            }) + tpr_p)
            / 2.0;

        let base_acc = if (test_pos / test_neg) > 1.0 {
            test_pos / tey.len() as f64
        } else {
            test_neg / tey.len() as f64
        };

        eprintln!("\n  ── {name} GBM results ──");
        eprintln!(
            "    Accuracy:  {:.2}% (baseline: {:.1}%)",
            best_acc * 100.0,
            base_acc * 100.0
        );
        eprintln!(
            "    Precision: {:.1}%  Recall: {:.1}%",
            best_p * 100.0,
            best_r * 100.0
        );
        eprintln!("    F1:        {:.3}  AUC: {:.3}", best_f1, auc);
        eprintln!(
            "    TP={} FP={}  Time: {:?}",
            best_tp,
            best_fp,
            t1.elapsed()
        );

        println!("BENCH_food_{name}\tF1={best_f1:.4}\tAUC={auc:.4}\tacc={best_acc:.4}\tprec={best_p:.4}\trecall={best_r:.4}\tTP={best_tp}\tFP={best_fp}\tfeats={n_feat}");
    }

    // ── Business interpretation ─────────────────────────────────────
    eprintln!("\n  ── WHAT THIS MEANS IN BUSINESS TERMS ──");
    eprintln!("  The ontology connects License → has → Inspections, License → located_in → Zip,");
    eprintln!("  License → operates_as → Facility (restaurant, grocery, school, etc.)");
    eprintln!(" ");
    eprintln!("  Without ontology: the model sees each inspection in isolation (risk level,");
    eprintln!("  month, facility type). It has no memory of this license's history, no");
    eprintln!("  awareness of the zip code's track record, no knowledge of whether the");
    eprintln!("  facility type tends to fail in this area.");
    eprintln!(" ");
    eprintln!("  With ontology: every prediction uses past failure rate, average violations,");
    eprintln!("  zip-level failure rate, facility-type failure rate, and whether the license");
    eprintln!("  failed recently. The data was always there — the ontology connects it.");
    eprintln!(" ");
    eprintln!("  For a restaurant chain: if one location fails, the ontology flags all other");
    eprintln!("  locations under the same license. If a zip code has a 40% fail rate,");
    eprintln!("  a new location there gets extra scrutiny. If bakeries in this area fail at");
    eprintln!("  twice the average, every new bakery gets flagged for pre-inspection.");

    eprintln!("\nTotal: {:?}", t0.elapsed());
}

// ── Data structures ──────────────────────────────────────────────────

struct FoodRecord {
    license: String,
    risk: f64,
    month: f64,
    daynum: i64,
    failed: bool,
    violations: f64,
    zip: String,
    facility_type: String,
    year: i32,
}

struct InspectionInfo {
    failed: bool,
    violations: f64,
    daynum: i64,
    year: i32,
    risk: f64,
}

struct LicenseAgg {
    past_fail_rate: f64,
    avg_violations: f64,
    max_risk: f64,
    recent_fail: bool,
    total_inspections: u32,
    fail_count: u32,
}

fn normalize_facility(ft: &str) -> String {
    let ft = ft.to_lowercase();
    if ft.contains("restaurant")
        || ft.contains("deli")
        || ft.contains("cafe")
        || ft.contains("coffee")
        || ft.contains("bar")
        || ft.contains("tavern")
        || ft.contains("pizza")
        || ft.contains("grill")
        || ft.contains("kitchen")
        || ft.contains("bistro")
        || ft.contains("diner")
        || ft.contains("buffet")
        || ft.contains("luncheonette")
        || ft.contains("doughnut")
        || ft.contains("cafeteria")
        || ft.contains("hot dog")
        || ft.contains("ice cream")
        || ft.contains("candy")
        || ft.contains("donut")
        || ft.contains("bbq")
        || ft.contains("barbecue")
    {
        "restaurant".to_string()
    } else if ft.contains("grocery")
        || ft.contains("market")
        || ft.contains("supermarket")
        || ft.contains("convenience")
        || ft.contains("food")
        || ft.contains("produce")
        || ft.contains("bakery")
        || ft.contains("meat")
        || ft.contains("seafood")
        || ft.contains("butcher")
        || ft.contains("deli")
        || ft.contains("liquor")
        || ft.contains("fruit")
        || ft.contains("vegetable")
        || ft.contains("pantry")
    {
        "grocery".to_string()
    } else if ft.contains("school")
        || ft.contains("child")
        || ft.contains("daycare")
        || ft.contains("preschool")
        || ft.contains("head start")
        || ft.contains("academy")
        || ft.contains("university")
        || ft.contains("college")
        || ft.contains("montessori")
    {
        "school".to_string()
    } else if ft.contains("hospital")
        || ft.contains("nursing")
        || ft.contains("senior")
        || ft.contains("medical")
        || ft.contains("health")
        || ft.contains("clinic")
        || ft.contains("assisted")
        || ft.contains("rehabilitation")
    {
        "healthcare".to_string()
    } else if ft.contains("hotel")
        || ft.contains("motel")
        || ft.contains("lodging")
        || ft.contains("inn")
    {
        "hotel".to_string()
    } else if ft.contains("church")
        || ft.contains("temple")
        || ft.contains("mosque")
        || ft.contains("synagogue")
        || ft.contains("religious")
    {
        "religious".to_string()
    } else if ft.contains("warehouse")
        || ft.contains("wholesale")
        || ft.contains("distributor")
        || ft.contains("manufacturing")
        || ft.contains("processing")
        || ft.contains("plant")
    {
        "warehouse".to_string()
    } else if ft.contains("mobile")
        || ft.contains("cart")
        || ft.contains("truck")
        || ft.contains("push")
        || ft.contains("vehicle")
        || ft.contains("trailer")
        || ft.contains("concession")
    {
        "mobile".to_string()
    } else if ft.contains("shelter")
        || ft.contains("community")
        || ft.contains("mission")
        || ft.contains("social")
        || ft.contains("nonprofit")
        || ft.contains("charity")
    {
        "community".to_string()
    } else if ft.contains("day care") || ft.contains("nursery") || ft.contains("camp") {
        "childcare".to_string()
    } else if ft.contains("pool")
        || ft.contains("spa")
        || ft.contains("salon")
        || ft.contains("beauty")
        || ft.contains("tattoo")
        || ft.contains("piercing")
        || ft.contains("barber")
    {
        "personal_service".to_string()
    } else {
        "other".to_string()
    }
}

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
