//! **rsna_full_pipeline** — the end-to-end RSNA knee runner: reports → four-state
//! extractor → 4,349-study supervision → masked ridge → text score → vision
//! (metadata-spectral) score → blend → grouped (site-wise) CV.
//!
//! This is the connection the candidate table never had: every candidate in the
//! old benchmark trained on ~45–58 labeled studies. The research's headline is
//! that the competition is decided by turning 4,349 reports into labels
//! (text labeler 0.791 > first vision model 0.674, RESEARCH §2.2). This runner
//! folds the extractor's four-state labels into the ridge as the TRAINING signal
//! (Uncertain/Blank masked, never treated as 0 — knee_mri.rs pattern), scores the
//! text channel separately for AUC, blends text+vision, and validates under
//! leave-one-site-out CV (the 45/12 split is void: +0.136 grouped-vs-random gap).
//!
//! Runs TODAY on a synthetic corpus (seeded, deterministic) to prove the wiring;
//! the real-data command is documented below and prints the honest number the
//! moment the data lands. Every synthetic number is labeled SYNTHETIC — a
//! synthetic number is a pipeline test, never a result (VERF-6).
//!
//! Real data (rsna_convert outputs + Kaggle CSVs):
//!   cargo run -p modelfold --example rsna_full_pipeline \
//!     -- --data=/data/rsna/fold --csv=/data/rsna/raw/train.csv \
//!        --sites=/data/rsna/raw/sites.csv
//! Synthetic (default, zero external data):
//!   cargo run -p modelfold --example rsna_full_pipeline

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::medical::msx;
use modelfold::medical::report::{extract, State};
use modelfold::spectral::Coupling;
use modelfold::{FoldTrainer, RandomLayer, VecCodebook};
use std::time::Instant;

const GRID: usize = 16; // patch grid per slice
const K: usize = 256; // codebook codes
const R_MODES: usize = 32; // spectral modes kept
const ITERS: usize = 60; // power iterations per mode
const BLEND_A: f64 = 0.5; // blend weight on the TEXT score (pre-registered, no selection)

/// The 12 targets, in competition order (must match medical::report::LABELS).
const TARGETS: [&str; 12] = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
];

/// Pre-registered per-label AUC bands (RSNA-KNEE-PLAN.md §4). A number outside
/// its band is a finding, not a failure.
const BANDS: [(&str, f64, f64); 12] = [
    ("ACL", 0.80, 0.90),
    ("MCL", 0.78, 0.90),
    ("Medial Meniscus", 0.80, 0.90),
    ("Lateral Meniscus", 0.65, 0.80),
    ("Medial OA", 0.60, 0.75),
    ("Lateral OA", 0.60, 0.75),
    ("PF OA", 0.60, 0.75),
    ("Effusion", 0.70, 0.85),
    ("Synovitis", 0.55, 0.70),
    ("Baker's", 0.85, 0.95),
    ("Contusion", 0.70, 0.85),
    ("Fracture", 0.65, 0.80),
];

// ── data model ────────────────────────────────────────────────────────

struct Study {
    site: usize,
    gold: [u8; 12],
    report: String,
    /// (plane, slice_idx) → slice pixels (square, hw×hw).
    slices: Vec<(usize, Vec<u8>)>,
    hw: usize,
}

/// Masked labels from the extractor: Some(1)/Some(0) for Positive/Negative,
/// None for Uncertain/Blank (masked rows never leak into the ridge).
fn extract_labels(report: &str) -> [Option<u8>; 12] {
    let res = extract(report);
    let mut out = [None; 12];
    for r in res {
        out[r.label as usize] = match r.state {
            State::Positive => Some(1),
            State::Negative => Some(0),
            State::Uncertain | State::Blank => None,
        };
    }
    out
}

/// Text score per (study, label) for AUC and the blend: Positive → 1.0,
/// Negative → 0.0, Uncertain/Blank → 0.5 (no information ranks at the prior).
fn text_score(report: &str) -> [f64; 12] {
    let res = extract(report);
    let mut out = [0.5; 12];
    for r in res {
        out[r.label as usize] = match r.state {
            State::Positive => 1.0,
            State::Negative => 0.0,
            State::Uncertain | State::Blank => 0.5,
        };
    }
    out
}

// ── slice tokenizer (copy of the msx_ssl_spectral helper, hw-generic) ──

fn slice_token(px: &[u8], hw: usize, layer: &RandomLayer, cb: &VecCodebook) -> u32 {
    let patch = hw / GRID;
    let mut grid = [0.0f32; GRID * GRID];
    for gy in 0..GRID {
        for gx in 0..GRID {
            let mut acc = 0u64;
            for y in 0..patch {
                let row = (gy * patch + y) * hw + gx * patch;
                for x in 0..patch {
                    acc += u64::from(px[row + x]);
                }
            }
            grid[gy * GRID + gx] = acc as f32 / (patch * patch) as f32;
        }
    }
    let rf = layer.map(&grid, 1);
    cb.assign(&rf)
}

// ── AUC (Mann–Whitney) ────────────────────────────────────────────────

fn auc(scores: &[f64], labels: &[u8]) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let pos = labels.iter().filter(|&&l| l == 1).count() as f64;
    let neg = labels.len() as f64 - pos;
    if pos == 0.0 || neg == 0.0 {
        return f64::NAN;
    }
    let mut sum = 0.0f64;
    let mut rank = 1.0f64;
    for &i in &order {
        if labels[i] == 1 {
            sum += rank;
        }
        rank += 1.0;
    }
    (sum - pos * (pos + 1.0) / 2.0) / (pos * neg)
}

// ── synthetic corpus (deterministic, seeded LCG — no rand crate) ──────

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Per-label base prevalence, roughly the RSNA imbalance shape (Baker's high,
/// Lateral OA low).
const PREV: [f64; 12] = [
    0.18, 0.12, 0.22, 0.13, 0.20, 0.07, 0.14, 0.25, 0.12, 0.30, 0.16, 0.08,
];

fn gen_synthetic(n_studies: usize, n_sites: usize) -> Vec<Study> {
    let mut rng = Lcg(20260813);
    let hw = 32;
    let mut out = Vec::with_capacity(n_studies);
    for i in 0..n_studies {
        let site = (rng.below(n_sites as u64)) as usize;
        // Per-site label bias (the grouped-CV hazard).
        let site_bias = rng.below(5);
        let mut gold = [0u8; 12];
        let mut pos: Vec<usize> = Vec::new();
        for l in 0..12 {
            let p = PREV[l] * (1.0 + 0.4 * ((site_bias + l as u64) % 3) as f64 / 2.0);
            if (rng.next() % 10000) < (p * 10000.0) as u64 {
                gold[l] = 1;
                pos.push(l);
            }
        }
        // Template-303-style English report: positives named, negatives
        // pre-written. Function words are natural ("is intact", "No …"),
        // so detect_lang reads En.
        let mut report = String::new();
        report.push_str("MENISCI:\n");
        report.push_str(if gold[2] == 1 {
            "Medial meniscus tear."
        } else {
            "Medial meniscus is intact."
        });
        report.push(' ');
        report.push_str(if gold[3] == 1 {
            "Lateral meniscus tear."
        } else {
            "Lateral meniscus is intact."
        });
        report.push_str("\nLIGAMENTS:\n");
        report.push_str(if gold[0] == 1 {
            "Complete ACL tear."
        } else {
            "ACL is intact."
        });
        report.push(' ');
        report.push_str(if gold[1] == 1 {
            "MCL tear."
        } else {
            "MCL is intact."
        });
        report.push_str("\nEXTENSOR MECHANISM:\nExtensor mechanism is intact.\nFLUID:\n");
        report.push_str(if gold[7] == 1 {
            "Joint effusion."
        } else {
            "No joint effusion."
        });
        report.push(' ');
        report.push_str(if gold[9] == 1 {
            "Baker's cyst."
        } else {
            "No Baker's cyst."
        });
        if gold[8] == 1 {
            report.push_str(" Synovitis.");
        }
        report.push_str("\nOSSEOUS/ARTICULAR:\n");
        if gold[10] == 1 {
            report.push_str("Bone contusion.");
        } else {
            report.push_str("No contusion.");
        }
        report.push(' ');
        if gold[11] == 1 {
            report.push_str("Fracture.");
        } else {
            report.push_str("No fracture.");
        }
        if gold[4] == 1 {
            report.push_str(" Medial compartment cartilage loss.");
        }
        if gold[5] == 1 {
            report.push_str(" Lateral compartment cartilage loss.");
        }
        if gold[6] == 1 {
            report.push_str(" Patellofemoral cartilage loss.");
        }
        report.push_str("\nIMPRESSION:\n");
        if pos.is_empty() {
            report.push_str("Normal MRI of the right knee.");
        } else {
            report.push_str("Findings as described above.");
        }

        // Slices: 12 per study, 4 per plane, hw×hw. Content = noise + a
        // planted per-positive-label marker patch (so the vision side has a
        // recoverable signal) + per-site texture (so grouped CV is a real test).
        let mut slices: Vec<(usize, Vec<u8>)> = Vec::new();
        for plane in 0..3usize {
            for _ in 0..4 {
                let mut px = vec![0u8; hw * hw];
                let tex = (site * 7 + plane * 3) as u8;
                for p in px.iter_mut() {
                    *p = tex.wrapping_add((rng.below(9)) as u8);
                }
                // one marker patch per positive label (label index → patch row)
                for &l in &pos {
                    let row0 = (l % 8) * 4;
                    let col0 = ((l / 8) * 4) % hw;
                    for y in row0..(row0 + 3).min(hw) {
                        for x in col0..(col0 + 3).min(hw) {
                            px[y * hw + x] = 200u8.wrapping_add((plane * 17 + l) as u8);
                        }
                    }
                }
                slices.push((plane, px));
            }
        }
        let _ = i;
        out.push(Study {
            site,
            gold,
            report,
            slices,
            hw,
        });
    }
    out
}

// ── real-data ingest (rsna_convert + Kaggle CSVs) ─────────────────────

/// Minimal CSV field splitter with quoted-field handling (Report is free text).
fn parse_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_q = false;
    let mut it = line.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '"' => {
                if in_q && it.peek() == Some(&'"') {
                    cur.push('"');
                    it.next();
                } else {
                    in_q = !in_q;
                }
            }
            ',' if !in_q => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

/// Load real studies from train.csv (+ sites.csv) and msx slices. The label
/// columns are the 12 finding names; missing cells = masked. Study order in
/// slices_train.bin must match train.csv order (documented in rsna_convert).
fn load_real(data_dir: &str, csv_path: &str, sites_path: &str) -> Vec<Study> {
    let body = std::fs::read_to_string(csv_path).expect("train.csv");
    let mut lines = body.lines();
    let header = parse_csv_line(lines.next().expect("header"));
    let col = |name: &str| header.iter().position(|h| h == name);
    let i_uid = col("study_id").expect("study_id column");
    let i_rep = col("Report").expect("Report column");
    let mut i_label = [0usize; 12];
    for (k, name) in TARGETS.iter().enumerate() {
        i_label[k] = col(name).unwrap_or_else(|| panic!("label column {name}"));
    }

    let mut sites: Vec<(String, usize)> = Vec::new();
    if let Ok(sb) = std::fs::read_to_string(sites_path) {
        for (si, line) in sb.lines().skip(1).enumerate() {
            let f = parse_csv_line(line);
            if f.len() >= 2 {
                sites.push((f[0].clone(), si));
            }
        }
    }

    let slices = msx::read_slices(&format!("{data_dir}/slices_train.bin"));
    let hw = msx::HW;

    let mut out = Vec::new();
    for (row, line) in lines.enumerate() {
        let f = parse_csv_line(line);
        if f.len() <= i_uid.max(i_rep) {
            continue;
        }
        let uid = f[i_uid].clone();
        let report = f[i_rep].clone();
        let mut gold = [0u8; 12];
        for k in 0..12 {
            if let Some(v) = f.get(i_label[k]) {
                if let Ok(x) = v.trim().parse::<u8>() {
                    gold[k] = x;
                }
            }
        }
        let site = sites
            .iter()
            .find(|(s, _)| *s == uid)
            .map(|(_, i)| *i)
            .unwrap_or(usize::MAX);
        let mut s_slices: Vec<(usize, Vec<u8>)> = Vec::new();
        if let Some(st) = slices.get(row) {
            for (p, plane_px) in st.iter().enumerate() {
                let sl = plane_px.len() / (hw * hw);
                for kk in 0..sl {
                    s_slices.push((p, plane_px[kk * hw * hw..(kk + 1) * hw * hw].to_vec()));
                }
            }
        }
        out.push(Study {
            site,
            gold,
            report,
            slices: s_slices,
            hw,
        });
    }
    out
}

// ── metadata atoms ────────────────────────────────────────────────────

/// Encode (site, plane, fluid_sens, fat_supp, scanner, field) into one atom id.
/// The slice-level metadata multi-hot (plan §5.2): the router prior — which
/// series answers which label (§4b).
/// Encode (site, plane, fluid_sens, fat_supp, scanner, field) into one atom id
/// (the slice-level metadata multi-hot, plan §5.2).
fn atom_id(site: usize, plane: usize, fluid: u8, fatsup: u8, scanner: u8, field: u8) -> u32 {
    (((((site * 3 + plane) * 2 + fluid as usize) * 2 + fatsup as usize) * 4 + scanner as usize) * 3
        + field as usize) as u32
}

/// Fold the metadata coupling: per slice, (token, atom) edges; per study,
/// (atom, atom) edges within its series block. One pass, no pair enumeration
/// over slices (streaming law). Returns (coupling, cone at r).
fn fold_metadata_coupling(
    studies: &[Study],
    layer: &RandomLayer,
    cb: &VecCodebook,
) -> (Coupling, f64) {
    let n_atoms = atom_id(64, 3, 1, 1, 4, 3) as usize; // generous bound
    let mut c = Coupling::new(K + n_atoms);
    for st in studies {
        let mut atoms: Vec<u32> = Vec::new();
        for (plane, px) in &st.slices {
            let tok = slice_token(px, st.hw, layer, cb);
            // synthetic metadata per slice: plane, fluid-sensitive fat-sat
            // (planes 1,2 are FS-fluid in the real corpus), site, scanner,
            // field strength
            let fluid = if *plane == 0 { 0 } else { 1 };
            let fatsup = if *plane == 0 { 0 } else { 1 };
            let scanner = (st.site % 4) as u8;
            let field = 3u8;
            let a = atom_id(st.site, *plane, fluid, fatsup, scanner, field);
            c.fold(tok, a, 1.0);
            atoms.push(a);
        }
        // the series metadata block: atoms co-occurring within the study
        for i in 0..atoms.len() {
            for j in (i + 1)..atoms.len() {
                c.fold(atoms[i], atoms[j], 1.0);
            }
        }
    }
    let modes = c.top_modes(R_MODES, ITERS);
    let cone = c.cone_fraction(&modes);
    (c, cone)
}

// ── the pipeline ──────────────────────────────────────────────────────

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let (studies, synthetic) = match arg("--data") {
        Some(d) => {
            let csv = arg("--csv").unwrap_or_else(|| format!("{d}/train.csv"));
            let sites = arg("--sites").unwrap_or_else(|| format!("{d}/sites.csv"));
            (load_real(&d, &csv, &sites), false)
        }
        None => (gen_synthetic(120, 6), true),
    };
    let tag = if synthetic { "SYNTHETIC" } else { "REAL" };
    let t0 = Instant::now();

    println!(
        "# rsna_full_pipeline [{tag}] — {n} studies, {sites} sites",
        n = studies.len(),
        sites = studies.iter().map(|s| s.site).max().map_or(0, |m| m + 1)
    );
    println!("# pre-registered bands: RSNA-KNEE-PLAN.md §4; every AUC is site-grouped (LOSO)");

    // 1. extractor → masked labels + text scores (one pass over reports)
    let masked: Vec<[Option<u8>; 12]> = studies.iter().map(|s| extract_labels(&s.report)).collect();
    let text: Vec<[f64; 12]> = studies.iter().map(|s| text_score(&s.report)).collect();
    let labelable: Vec<usize> = (0..12)
        .map(|k| masked.iter().filter(|m| m[k].is_some()).count())
        .collect();
    println!("# extractor: labelable fraction per label (4,349-report supervision meter):");
    for k in 0..12 {
        println!(
            "  {:<16} {:>3}/{:>3}",
            TARGETS[k],
            labelable[k],
            studies.len()
        );
    }

    // 2. vision: codebook + metadata-spectral coupling (REG-3 cone printed first)
    let layer = RandomLayer::new(GRID * GRID, GRID * GRID, 42);
    let t_cb = Instant::now();
    let mut flat: Vec<f32> = Vec::new();
    for st in &studies {
        for (_, px) in &st.slices {
            let patch = st.hw / GRID;
            let mut grid = [0.0f32; GRID * GRID];
            for gy in 0..GRID {
                for gx in 0..GRID {
                    let mut acc = 0u64;
                    for y in 0..patch {
                        let row = (gy * patch + y) * st.hw + gx * patch;
                        for x in 0..patch {
                            acc += u64::from(px[row + x]);
                        }
                    }
                    grid[gy * GRID + gx] = acc as f32 / (patch * patch) as f32;
                }
            }
            flat.extend_from_slice(&layer.map(&grid, 1));
        }
    }
    let cb = VecCodebook::fit(&flat, GRID * GRID, K, 12);
    println!("# codebook: K={K} in {:.1}s", t_cb.elapsed().as_secs_f64());

    let (coupling, cone) = fold_metadata_coupling(&studies, &layer, &cb);
    println!(
        "# REG-3 cone (metadata coupling, r={R_MODES}): {cone:.4}  \
         (gate: >=1.5x the transition-only cone; flat => stop and report)"
    );

    // 3. study representations: mean+max over slice embeddings
    let modes = coupling.top_modes(R_MODES, ITERS);
    let enc = coupling.encoder(R_MODES, ITERS);
    let fdim = 2 * R_MODES;
    let mut feats = vec![0.0f64; studies.len() * fdim];
    for (i, st) in studies.iter().enumerate() {
        let mut mean = vec![0.0f64; R_MODES];
        let mut max = vec![f64::NEG_INFINITY; R_MODES];
        let mut n = 0usize;
        for (_, px) in &st.slices {
            let tok = slice_token(px, st.hw, &layer, &cb) as usize;
            let e = enc.embed(tok);
            for (m, v) in e.iter().enumerate() {
                mean[m] += f64::from(*v);
                if f64::from(*v) > max[m] {
                    max[m] = f64::from(*v);
                }
            }
            n += 1;
        }
        let inv = 1.0 / n.max(1) as f64;
        for m in 0..R_MODES {
            mean[m] *= inv;
        }
        for m in 0..R_MODES {
            feats[i * fdim + m] = mean[m];
            feats[i * fdim + R_MODES + m] = max[m];
        }
    }
    let _ = &modes;
    println!(
        "# spectral: {R_MODES} modes, {fdim} dims/study in {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    // 4. grouped CV: leave-one-site-out, masked ridge per label, text+blend
    let n_sites = studies.iter().map(|s| s.site).max().map_or(0, |m| m + 1);
    let mut macro_auc = [0.0f64; 3]; // vision, text, blend
    let mut macro_n = 0usize;
    println!("\n| label | vision | text | blend | band | n_pos/n |");
    for k in 0..12 {
        let idx: Vec<usize> = (0..studies.len())
            .filter(|&i| masked[i][k].is_some())
            .collect();
        let pos = idx.iter().filter(|&&i| masked[i][k] == Some(1)).count();
        if idx.len() < 2 || pos < 1 || idx.len() - pos < 1 {
            println!(
                "| {:<16} | - | - | - | - | {pos}/{} |",
                TARGETS[k],
                idx.len()
            );
            continue;
        }
        let mut v_vis: Vec<f64> = Vec::new();
        let mut v_txt: Vec<f64> = Vec::new();
        let mut v_blend: Vec<f64> = Vec::new();
        let mut v_lab: Vec<u8> = Vec::new();

        for held in 0..n_sites {
            let tr_rows: Vec<usize> = idx
                .iter()
                .copied()
                .filter(|&i| studies[i].site != held)
                .collect();
            let te_rows: Vec<usize> = idx
                .iter()
                .copied()
                .filter(|&i| studies[i].site == held)
                .collect();
            if tr_rows.len() < 2 || te_rows.is_empty() {
                continue;
            }
            // z-score on train-fold labeled rows only
            let mut mean = vec![0.0f64; fdim];
            let mut var = vec![0.0f64; fdim];
            for &i in &tr_rows {
                for f in 0..fdim {
                    mean[f] += feats[i * fdim + f] / tr_rows.len() as f64;
                }
            }
            for &i in &tr_rows {
                for f in 0..fdim {
                    var[f] += (feats[i * fdim + f] - mean[f]).powi(2) / tr_rows.len() as f64;
                }
            }
            let nrm = |row: &[f64]| -> Vec<f64> {
                let mut o = vec![0.0f64; fdim];
                for f in 0..fdim {
                    o[f] = (row[f] - mean[f]) / (var[f].sqrt() + 1e-6);
                }
                o
            };
            let mut x: Vec<f32> = Vec::new();
            let mut y: Vec<f32> = Vec::new();
            for &i in &tr_rows {
                x.extend(
                    nrm(&feats[i * fdim..(i + 1) * fdim])
                        .iter()
                        .map(|v| *v as f32),
                );
                y.push(masked[i][k].unwrap() as f32);
            }
            let mut ft = FoldTrainer::new(fdim, 1, 1.0, true);
            ft.fold(&x, &y, tr_rows.len());
            let head = ft.solve(None);
            for &i in &te_rows {
                let row: Vec<f32> = nrm(&feats[i * fdim..(i + 1) * fdim])
                    .iter()
                    .map(|v| *v as f32)
                    .collect();
                v_vis.push(head.predict(&row, 1)[0]);
                v_txt.push(text[i][k]);
                v_blend.push(BLEND_A * text[i][k] + (1.0 - BLEND_A) * head.predict(&row, 1)[0]);
                v_lab.push(masked[i][k].unwrap());
            }
        }
        let (a_vis, a_txt, a_blend) = (
            auc(&v_vis, &v_lab),
            auc(&v_txt, &v_lab),
            auc(&v_blend, &v_lab),
        );
        let (lo, hi) = (BANDS[k].1, BANDS[k].2);
        let band = if a_blend < lo {
            "BELOW-BAND"
        } else if a_blend > hi {
            "ABOVE-BAND"
        } else {
            "IN-BAND"
        };
        println!(
            "| {:<16} | {:.4} | {:.4} | {:.4} | {band:<10} | {pos}/{:<3} |",
            TARGETS[k],
            a_vis,
            a_txt,
            a_blend,
            idx.len()
        );
        if !a_vis.is_nan() {
            macro_auc[0] += a_vis;
        }
        if !a_txt.is_nan() {
            macro_auc[1] += a_txt;
        }
        if !a_blend.is_nan() {
            macro_auc[2] += a_blend;
        }
        macro_n += 1;
    }
    if macro_n > 0 {
        println!(
            "\nmacro-AUC [{tag}]: vision {:.4} | text {:.4} | blend {:.4}  ({macro_n} labels)",
            macro_auc[0] / macro_n as f64,
            macro_auc[1] / macro_n as f64,
            macro_auc[2] / macro_n as f64
        );
    }
    println!(
        "\n# grouped (site-wise) CV — the 45/12 split is void (research §2.1: +0.136 grouped-vs-random)."
    );
    println!(
        "# 58-gold caveat: ±0.10–0.23 CI at n=58; nothing within ±0.23 of its band edge separates."
    );
    println!("# total: {:.1}s", t0.elapsed().as_secs_f64());
    if synthetic {
        println!("# SYNTHETIC — pipeline wiring test only. Real: --data=<fold> --csv=train.csv --sites=sites.csv");
    }
}
