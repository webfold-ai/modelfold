//! **knee_mri** — RSNA Knee Abnormality Detection, metadata + label modeling.
//!
//! The RSNA Knee MRI competition: ~4,407 knee MRI studies, 12 binary abnormality targets
//! (`ACL`, `MCL`, medial/lateral meniscus, medial/lateral OA, PF OA, effusion, synovitis,
//! Baker's, contusion, fracture), expert labels for only 58 studies, free-text radiology
//! reports (Spanish/English) for every study, and a per-series anatomy table
//! (`train_series.csv`: study → series → sagittal/coronal/axial plane). Evaluation is
//! **macro-AUC over the 12 classes**, on an extremely imbalanced label distribution
//! (Lateral OA ≈ 0.7% positive … Baker's ≈ 32%).
//!
//! This example models the **metadata + labels, not pixels** (DICOM decoding is a GPU/vision
//! task — the pixel corpus sits at `train_series/<Study>/<Series>/<SOP>.dcm` and is never
//! touched here). It:
//!
//! 1. parses `train.csv` (study-level labels + report text) and `train_series.csv`
//!    (series-level anatomical planes), with minimal quoted-field handling for the free-text
//!    `Report` column;
//! 2. builds per-study count features — `n_series`, `n_sagittal`, `n_coronal`, `n_axial`,
//!    `report_len`, `report_word_count` — the fold's count-modeling input;
//! 3. runs the **supervised** path: for each of the 12 targets, a closed-form ridge
//!    (`modelfold::FoldTrainer` / `LinearHead`) over the per-study features, evaluated
//!    leave-one-out on the expert-labeled rows only (NaN labels are *masked*, never treated
//!    as 0) — macro-AUC is the reported metric;
//! 4. runs the **unsupervised** anomaly path: a `cast::CastFold` over the per-plane
//!    series-count signals + the report word count as the anomaly signal, and reports the
//!    anomaly-vs-report-length correlation — the *weak-label extraction hypothesis* check
//!    ("the report text carries the label": studies whose report length deviates from the
//!    imaging-protocol-typical pattern are the ones whose labels should be extractable);
//! 5. builds the study→series ontology — a `apeiron::map::hashtrinity::Table<(String, String), i64>`
//!    edge store (study, series) plus a study → `Vec<plane>` adjacency — and prints the
//!    graph summary: studies with all three planes, studies missing planes, and the
//!    per-plane series distribution.
//!
//! The data lives on Kaggle, not in this repo: if `train.csv` is absent the example prints
//! a clear message and exits 0 — this is a data-driven demo, not a test.
//!
//!   cargo run -p modelfold --release --example knee_mri -- [data_dir]
//!   (default data_dir: `<manifest>/data/knee_mri`)

#![forbid(unsafe_code)]

use apeiron::map::hashtrinity::{FoldExt, Table};
use modelfold::cast::{model::CastFold, quantize::Quantizer, series::Window, Coding};
use modelfold::{FoldTrainer, LinearHead};
use std::fs;

/// The 12 binary targets, in competition order.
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

/// Per-study feature count: `n_series n_sagittal n_coronal n_axial report_len report_word_count`.
const N_FEAT: usize = 6;

/// The three anatomical planes of `train_series.csv`.
const PLANES: [&str; 3] = ["sagittal", "coronal", "axial"];

/// One row of `train.csv`.
struct Study {
    uid: String,
    report: String,
    /// `Some(0.0/1.0)` for expert-labeled targets, `None` for masked (NaN) labels.
    targets: [Option<f64>; 12],
}

fn main() {
    let data_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| format!("{}/data/knee_mri", env!("CARGO_MANIFEST_DIR")));
    let train_path = format!("{data_dir}/train.csv");
    let series_path = format!("{data_dir}/train_series.csv");

    println!("# knee_mri — RSNA Knee Abnormality Detection (metadata + label modeling)");
    let Ok(csv) = fs::read_to_string(&train_path) else {
        println!("# train.csv not found at {train_path} — the competition data lives on Kaggle");
        println!("# (RSNA Knee MRI 2024: train.csv + train_series.csv + the DICOM tree). Pass the data dir as an argument.");
        println!("# exiting 0 — data-driven demo, not a test");
        std::process::exit(0);
    };
    let Ok(scsv) = fs::read_to_string(&series_path) else {
        println!(
            "# train_series.csv not found at {series_path} — the competition data lives on Kaggle"
        );
        println!("# exiting 0 — data-driven demo, not a test");
        std::process::exit(0);
    };

    // ── Parse train.csv: study-level labels + free-text reports ─────────────────────────────
    let lines: Vec<&str> = csv.lines().collect();
    let header = parse_csv_line(lines[0]);
    let uid_i = header
        .iter()
        .position(|h| h.eq_ignore_ascii_case("StudyInstanceUID"))
        .unwrap_or(0);
    let report_i = header
        .iter()
        .position(|h| h.eq_ignore_ascii_case("Report"))
        .unwrap_or(1);
    let tgt_i: [usize; 12] = std::array::from_fn(|k| {
        header
            .iter()
            .position(|h| h.eq_ignore_ascii_case(TARGETS[k]))
            .unwrap_or(2 + k)
    });

    let mut studies: Vec<Study> = Vec::new();
    for line in lines[1..].iter() {
        if line.trim().is_empty() {
            continue;
        }
        let f = parse_csv_line(line);
        if f.len() <= report_i {
            continue;
        }
        let uid = f[uid_i].trim().to_string();
        if uid.is_empty() {
            continue;
        }
        let mut targets = [None; 12];
        for (k, &i) in tgt_i.iter().enumerate() {
            if i < f.len() {
                let t = f[i].trim();
                if !t.is_empty() {
                    // empty cell = NaN = masked label; a non-empty cell must parse as 0/1
                    targets[k] = t.parse::<f64>().ok();
                }
            }
        }
        studies.push(Study {
            uid,
            report: f[report_i].clone(),
            targets,
        });
    }
    let n_studies = studies.len();
    let n_reports = studies.iter().filter(|s| !s.report.is_empty()).count();
    let n_labeled = studies
        .iter()
        .filter(|s| s.targets.iter().any(|t| t.is_some()))
        .count();

    // ── Parse train_series.csv: study → series → anatomical plane ───────────────────────────
    let slines: Vec<&str> = scsv.lines().collect();
    let sh = parse_csv_line(slines[0]);
    let suid = sh
        .iter()
        .position(|h| h.eq_ignore_ascii_case("StudyInstanceUID"))
        .unwrap_or(0);
    let ssid = sh
        .iter()
        .position(|h| h.eq_ignore_ascii_case("SeriesInstanceUID"))
        .unwrap_or(1);
    let splane = sh
        .iter()
        .position(|h| h.eq_ignore_ascii_case("Anatomical_Plane"))
        .unwrap_or(2);

    let mut series_rows: Vec<(String, String, String)> = Vec::new();
    for line in slines[1..].iter() {
        if line.trim().is_empty() {
            continue;
        }
        let f = parse_csv_line(line);
        if f.len() <= splane {
            continue;
        }
        let uid = f[suid].trim().to_string();
        if uid.is_empty() {
            continue;
        }
        series_rows.push((
            uid,
            f[ssid].trim().to_string(),
            f[splane].trim().to_lowercase(),
        ));
    }

    // ── The ontology: a apeiron edge store for Study→Series ─────────────────────────────
    // (study, series) → edge count (each series is one edge); Study → Vec<plane> adjacency.
    let edges: Table<(String, String), i64> = series_rows
        .iter()
        .cloned()
        .map(|(s, se, _)| (s, se))
        .count_by(|k| k);
    let plane_counts: Table<(String, String), i64> = series_rows
        .iter()
        .cloned()
        .map(|(s, _, p)| (s, p))
        .count_by(|k| k);
    let series_by_study: Table<String, i64> = series_rows
        .iter()
        .map(|(s, _, _)| s.clone())
        .count_by(|s| s);
    let planes_by_study: Table<String, Vec<String>> = series_rows
        .iter()
        .map(|(s, _, p)| (s.clone(), p.clone()))
        .group_by(|k| k);
    let n_series = edges.len();

    // ── Per-study features (the count-modeling input) ───────────────────────────────────────
    let mut feats: Vec<[f64; N_FEAT]> = Vec::with_capacity(n_studies);
    let mut sag_col = Vec::with_capacity(n_studies);
    let mut cor_col = Vec::with_capacity(n_studies);
    let mut ax_col = Vec::with_capacity(n_studies);
    let mut words_col = Vec::with_capacity(n_studies);
    let mut rlen_col = Vec::with_capacity(n_studies);
    for s in &studies {
        let n_series = series_by_study.count(&s.uid) as f64;
        let n_sag = plane_counts.count(&(s.uid.clone(), PLANES[0].to_string())) as f64;
        let n_cor = plane_counts.count(&(s.uid.clone(), PLANES[1].to_string())) as f64;
        let n_ax = plane_counts.count(&(s.uid.clone(), PLANES[2].to_string())) as f64;
        let rlen = s.report.chars().count() as f64;
        let words = s.report.split_whitespace().count() as f64;
        feats.push([n_series, n_sag, n_cor, n_ax, rlen, words]);
        sag_col.push(n_sag);
        cor_col.push(n_cor);
        ax_col.push(n_ax);
        words_col.push(words);
        rlen_col.push(rlen);
    }

    // ── Header + class balance ──────────────────────────────────────────────────────────────
    println!(
        "# studies={n_studies} series={n_series} reports={n_reports} ({n_labeled} expert-labeled)"
    );
    println!(
        "# per-study features: n_series n_sagittal n_coronal n_axial report_len report_word_count"
    );
    println!("# class balance (positives / {n_studies} studies):");
    for (k, name) in TARGETS.iter().enumerate() {
        let pos = studies.iter().filter(|s| s.targets[k] == Some(1.0)).count();
        let lbl = studies.iter().filter(|s| s.targets[k].is_some()).count();
        println!(
            "#   {name:<16} {pos:>3} ({:>5.1}%)  [labeled={lbl}]",
            pos as f64 / n_studies.max(1) as f64 * 100.0
        );
    }

    // ── Supervised: FoldTrainer ridge per target, leave-one-out on labeled rows ─────────────
    println!("# supervised (FoldTrainer ridge, 12 binary targets, LOO on expert-labeled rows):");
    println!("| target | AUC | n_labeled | n_pos |");
    let mut macro_sum = 0.0;
    let mut macro_n = 0usize;
    for (k, name) in TARGETS.iter().enumerate() {
        let idx: Vec<usize> = (0..n_studies)
            .filter(|&i| studies[i].targets[k].is_some())
            .collect();
        let pos = idx
            .iter()
            .filter(|&&i| studies[i].targets[k] == Some(1.0))
            .count();
        if idx.len() < 2 || pos < 1 || idx.len() - pos < 1 {
            println!("| {name:<16} | - | {} | {pos} |", idx.len());
            continue;
        }
        // z-score fit on the labeled rows of this class only (masked rows never leak in)
        let mut mean = [0.0f64; N_FEAT];
        let mut var = [0.0f64; N_FEAT];
        for &i in &idx {
            for f in 0..N_FEAT {
                mean[f] += feats[i][f] / idx.len() as f64;
            }
        }
        for &i in &idx {
            for f in 0..N_FEAT {
                var[f] += (feats[i][f] - mean[f]).powi(2) / idx.len() as f64;
            }
        }
        let nrm = |row: &[f64; N_FEAT]| -> [f64; N_FEAT] {
            let mut out = [0.0f64; N_FEAT];
            for f in 0..N_FEAT {
                out[f] = (row[f] - mean[f]) / (var[f].sqrt() + 1e-6);
            }
            out
        };
        // LOOP-EXEMPT: leave-one-out ridge — one closed-form fit per held-out labeled row
        let mut scored: Vec<(f64, f64)> = Vec::with_capacity(idx.len());
        for &ho in &idx {
            let mut tr = FoldTrainer::new(N_FEAT, 1, 1.0, true);
            let mut x: Vec<f32> = Vec::new();
            let mut y: Vec<f32> = Vec::new();
            for &i in &idx {
                if i == ho {
                    continue;
                }
                x.extend_from_slice(&nrm(&feats[i]).map(|v| v as f32));
                y.push(studies[i].targets[k].unwrap() as f32);
            }
            tr.fold(&x, &y, idx.len() - 1);
            let head: LinearHead = tr.solve(None);
            let p = head.predict(&nrm(&feats[ho]).map(|v| v as f32), 1)[0];
            scored.push((p, studies[ho].targets[k].unwrap()));
        }
        let a = auc(&scored);
        macro_sum += a;
        macro_n += 1;
        println!("| {name:<16} | {a:.3} | {} | {pos} |", idx.len());
    }
    println!(
        "| {:<16} | {:.3} | | |",
        "macro-AUC",
        macro_sum / macro_n.max(1) as f64
    );

    // ── Unsupervised: CastFold anomaly on per-plane series counts + report word count ───────
    println!("# unsupervised (CastFold anomaly on per-study counts, KN heads, hist=1):");
    println!("| signal | corr-with-report-len |");
    let corr_planes = anomaly_corr(
        &[sag_col.clone(), cor_col.clone(), ax_col.clone()],
        &rlen_col,
    );
    let corr_words = anomaly_corr(&[sag_col, cor_col, ax_col, words_col.clone()], &rlen_col);
    let fmt = |c: f64| {
        if c.is_finite() {
            format!("{c:+.3}")
        } else {
            "-".to_string()
        }
    };
    println!(
        "| per-plane counts (sagittal/coronal/axial) | {} |",
        fmt(corr_planes)
    );
    println!(
        "| per-plane counts + report word count | {} |",
        fmt(corr_words)
    );
    println!(
        "| report_len vs report_word_count (direct) | {} |",
        fmt(pearson(&rlen_col, &words_col))
    );

    // ── Ontology graph summary ──────────────────────────────────────────────────────────────
    let mut with_all = 0usize;
    let mut with_none = 0usize;
    let mut per_plane_series = [0i64; 3];
    let mut per_plane_studies = [0i64; 3];
    for (study, planes) in planes_by_study.iter() {
        // LOOP-EXEMPT: distinct-plane membership over a Vec of 3 fixed labels (not a map)
        let mut has = [false; 3];
        for (i, p) in PLANES.iter().enumerate() {
            if planes.iter().any(|q| q == p) {
                has[i] = true;
                per_plane_studies[i] += 1;
            }
            per_plane_series[i] += planes.iter().filter(|q| *q == p).count() as i64;
        }
        let k = has.iter().filter(|&&b| b).count();
        if k == 3 {
            with_all += 1;
        }
        if k == 0 {
            with_none += 1;
        }
        let _ = study;
    }
    let missing = n_studies - with_all; // includes studies absent from the series table
    println!("# ontology graph: studies-with-3-planes={with_all} ({:.1}%) | studies-missing-planes={missing} (0-plane: {with_none}) | avg series/study={:.2} | per-plane series: sagittal={} coronal={} axial={}",
        with_all as f64 / n_studies.max(1) as f64 * 100.0,
        n_series as f64 / n_studies.max(1) as f64,
        per_plane_series[0], per_plane_series[1], per_plane_series[2]);
}

/// The weak-label check: train a [`CastFold`] over `cols` (per-study signals, file order) and
/// correlate the resulting per-study anomaly scores (mean per-token NLL) with report length.
/// `hist=1`, so anomaly[i] aligns to study `i+1`.
fn anomaly_corr(cols: &[Vec<f64>], rlens: &[f64]) -> f64 {
    let n = cols[0].len();
    if n < 2 {
        return f64::NAN;
    }
    let w = Window::fit(cols, 0, n, 5.0);
    let norm = w.apply(cols);
    let q = Quantizer::fit(&norm, 16, 4, 10, Coding::Delta);
    let mut m = CastFold::new(&q, 1);
    m.fold(&q, &norm);
    let anomaly = m.reader().anomaly_scores(&q, &norm, &[]);
    pearson(&anomaly, &rlens[1..])
}

/// Pearson correlation between two equal-length slices.
fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return f64::NAN;
    }
    let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        sa += a[i];
        sb += b[i];
        saa += a[i] * a[i];
        sbb += b[i] * b[i];
        sab += a[i] * b[i];
    }
    let n = n as f64;
    let cov = sab - sa * sb / n;
    let va = saa - sa * sa / n;
    let vb = sbb - sb * sb / n;
    cov / (va * vb).sqrt().max(1e-12)
}

/// Rank-based (Mann–Whitney) AUC over `(score, label)` pairs; NaN if either class is empty.
fn auc(scored: &[(f64, f64)]) -> f64 {
    let n_pos = scored.iter().filter(|(_, y)| *y > 0.5).count();
    let n_neg = scored.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return f64::NAN;
    }
    // LOOP-EXEMPT: pairwise Mann-Whitney over small labeled sets (no map/set involved)
    let mut s = 0.0;
    for &(p, py) in scored {
        if py <= 0.5 {
            continue;
        }
        for &(q, qy) in scored {
            if qy > 0.5 {
                continue;
            }
            s += if p > q {
                1.0
            } else if p == q {
                0.5
            } else {
                0.0
            };
        }
    }
    s / (n_pos as f64 * n_neg as f64)
}

/// Minimal CSV field splitter with quoted-field handling — the `Report` column is free text
/// that may contain commas and quotes, so a naive `split(',')` would break. Handles `""` as a
/// literal quote inside a quoted field.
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
