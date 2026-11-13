//! `rsna_reservoir` — the `REG-4` baseline on the **real** RSNA corpus, with no pixels.
//!
//! WHY THIS RUNS FIRST. The 2026-08-14 full-corpus run cost 4,103.8 s of ranged GETs into a
//! 246.8 GiB ZIP object and produced macro 0.6082 — and its 810.4 MiB feature bank is **gone**
//! (verified absent on both 10.0.63.10 and .12 on 2026-08-15; nothing over 100 MB written on
//! either host since Aug 13). So the incumbent number cannot currently be re-derived without
//! paying the 4,103 s again.
//!
//! But the baseline it must be judged against needs **no pixels at all**. `train_series.csv`
//! (24,371 series) and `train.csv` (4,407 reports) are 9 MB together. A participant measured
//! series composition alone at **0.5954 macro AUC** under random folds, and the full DICOM header
//! set at 0.6516 random / 0.5981 scanner-grouped (Kaggle discussion 733517). If our pixel pipeline
//! does not clear those, `REG-4` says it is drag — and that verdict is available today, for the
//! cost of parsing two CSVs.
//!
//! Labels come from `medical::report::extract` (rules-first, four-state). `Uncertain` and `Blank`
//! are **masked**, never projected to 0 — over-negating the low-prevalence labels is the failure
//! mode that manufactures a good-looking AUC out of nothing.
//!
//! WHAT THIS IS NOT. Site ids are not in `train_series.csv`, so site-grouped CV is unavailable
//! here; only the random-fold arm is reported, which is the optimistic one. That is a located
//! boundary (`VERF-6`), not an oversight — the grouping key lives in the DICOM headers
//! (Manufacturer / ManufacturerModelName / SoftwareVersions / ImagingFrequency / ReceiveCoilName)
//! and arrives with the cache builder.
//!
//! ## Run
//! ```text
//! cargo run -p modelfold --release --example rsna_reservoir -- \
//!   --train=<dir>/train.csv --series=<dir>/train_series.csv
//! ```

use std::time::Instant;

use apeiron::map::hashtrinity::Table;
use modelfold::foldtrain::FoldTrainer;
use modelfold::medical::knee::{
    cv_auc, series_composition_features, CvAuc, SeriesMeta, RESERVOIR_WIDTH,
};
use modelfold::medical::report::{extract, State};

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

const REF_SERIES_COMPOSITION_RANDOM: f64 = 0.5954;
const REF_DICOM_HEADERS_RANDOM: f64 = 0.6516;
const REF_DICOM_HEADERS_GROUPED: f64 = 0.5981;
const OUR_INCUMBENT: f64 = 0.6082;

const RIDGE: f64 = 1.0;

// ── RFC-4180 CSV ──────────────────────────────────────────────────────────────────────────────

/// Split RFC-4180 CSV into records of fields.
///
/// Hand-rolled because the report column contains commas, embedded newlines AND doubled quotes —
/// a `split(',')` over this file silently mis-columns every row with a comma in the report, which
/// is most of them. (That is exactly the bug that produced a bogus "4368 gold rows" count during
/// this investigation; the real figure is 58.)
fn parse_csv(src: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut it = src.chars().peekable();
    while let Some(c) = it.next() {
        if quoted {
            if c == '"' {
                if it.peek() == Some(&'"') {
                    cur.push('"');
                    it.next();
                } else {
                    quoted = false;
                }
            } else {
                cur.push(c);
            }
        } else {
            match c {
                '"' => quoted = true,
                ',' => row.push(std::mem::take(&mut cur)),
                '\n' => {
                    if cur.ends_with('\r') {
                        cur.pop();
                    }
                    row.push(std::mem::take(&mut cur));
                    rows.push(std::mem::take(&mut row));
                }
                _ => cur.push(c),
            }
        }
    }
    if !cur.is_empty() || !row.is_empty() {
        row.push(cur);
        rows.push(row);
    }
    rows
}

// ── folds ─────────────────────────────────────────────────────────────────────────────────────

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

fn random_folds(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut idx: Vec<usize> = (0..n).collect();
    let mut rng = Lcg(20260815);
    for i in (1..n).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        idx.swap(i, j);
    }
    let mut out = vec![Vec::new(); k];
    for (pos, &i) in idx.iter().enumerate() {
        out[pos % k].push(i);
    }
    out
}

/// One Gram, twelve outputs — the design matrix is shared across labels, so folding a separate
/// trainer per label rebuilds the same XᵀX twelve times.
fn score(x: &[f64], width: usize, labels: &[[i8; 12]], folds: &[Vec<usize>]) -> Vec<CvAuc> {
    let n = labels.len();
    let mut per_label: Vec<Vec<(Vec<f64>, Vec<u8>)>> = (0..12).map(|_| Vec::new()).collect();
    for held in folds {
        let in_test: Vec<bool> = {
            let mut m = vec![false; n];
            for &i in held {
                m[i] = true;
            }
            m
        };
        let tr: Vec<usize> = (0..n).filter(|&i| !in_test[i]).collect();
        if tr.len() < 2 || held.is_empty() {
            continue;
        }
        let mut mean = vec![0.0f64; width];
        let mut sd = vec![0.0f64; width];
        for &i in &tr {
            for f in 0..width {
                mean[f] += x[i * width + f];
            }
        }
        for m in &mut mean {
            *m /= tr.len() as f64;
        }
        for &i in &tr {
            for f in 0..width {
                let d = x[i * width + f] - mean[f];
                sd[f] += d * d;
            }
        }
        for v in &mut sd {
            *v = (*v / tr.len() as f64).sqrt() + 1e-9;
        }
        let row = |i: usize| -> Vec<f32> {
            (0..width)
                .map(|f| ((x[i * width + f] - mean[f]) / sd[f]) as f32)
                .collect()
        };
        // Masked entries impute to the training-fold base rate: neutral in the centred cross
        // moment, so the row informs XᵀX without pushing that label either way. Never scored.
        let mut base = [0.0f32; 12];
        for (k, b) in base.iter_mut().enumerate() {
            let obs: Vec<f32> = tr
                .iter()
                .filter(|&&i| labels[i][k] >= 0)
                .map(|&i| f32::from(labels[i][k]))
                .collect();
            *b = if obs.is_empty() {
                0.5
            } else {
                obs.iter().sum::<f32>() / obs.len() as f32
            };
        }
        let mut xs: Vec<f32> = Vec::with_capacity(tr.len() * width);
        let mut ys: Vec<f32> = Vec::with_capacity(tr.len() * 12);
        for &i in &tr {
            xs.extend_from_slice(&row(i));
            for k in 0..12 {
                ys.push(if labels[i][k] >= 0 {
                    f32::from(labels[i][k])
                } else {
                    base[k]
                });
            }
        }
        let mut ft = FoldTrainer::new(width, 12, RIDGE, true);
        ft.fold(&xs, &ys, tr.len());
        let head = ft.solve(None);
        let mut scored: Vec<(Vec<f64>, Vec<u8>)> =
            (0..12).map(|_| (Vec::new(), Vec::new())).collect();
        for &i in held {
            let p = head.predict(&row(i), 1);
            for k in 0..12 {
                if labels[i][k] >= 0 {
                    scored[k].0.push(p[k]);
                    scored[k].1.push(labels[i][k] as u8);
                }
            }
        }
        for (k, s) in scored.into_iter().enumerate() {
            let tp = tr.iter().filter(|&&i| labels[i][k] == 1).count();
            let tn = tr.iter().filter(|&&i| labels[i][k] == 0).count();
            if tp > 0 && tn > 0 && !s.1.is_empty() {
                per_label[k].push(s);
            }
        }
    }
    per_label.iter().map(|f| cv_auc(f)).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |k: &str, d: &str| -> String {
        args.iter()
            .find_map(|a| a.strip_prefix(k))
            .unwrap_or(d)
            .to_string()
    };
    let train_path = arg("--train=", "train.csv");
    let series_path = arg("--series=", "train_series.csv");
    let k: usize = arg("--folds=", "5").parse().unwrap_or(5);

    // ── labels from the reports ──
    let t0 = Instant::now();
    let train_src =
        std::fs::read_to_string(&train_path).unwrap_or_else(|e| panic!("read {train_path}: {e}"));
    let train_rows = parse_csv(&train_src);
    let hdr = &train_rows[0];
    let uid_c = hdr
        .iter()
        .position(|h| h == "StudyInstanceUID")
        .expect("StudyInstanceUID column");
    let rep_c = hdr
        .iter()
        .position(|h| h == "Report")
        .expect("Report column");
    let gold_c: Vec<usize> = TARGETS
        .iter()
        .map(|t| hdr.iter().position(|h| h == t).expect("target column"))
        .collect();

    let mut uids: Vec<String> = Vec::new();
    let mut labels: Vec<[i8; 12]> = Vec::new();
    let mut gold_rows = 0usize;
    let mut state_counts = [[0usize; 4]; 12]; // pos, neg, uncertain, blank
    for r in train_rows.iter().skip(1) {
        if r.len() <= rep_c {
            continue;
        }
        let mut lab = [-1i8; 12];
        // The 58 expert-labelled studies are held out entirely: they are the validation set, and
        // the plan is explicit that they never enter training (`RSNA-KNEE-PLAN.md` §1.5).
        let has_gold = gold_c
            .iter()
            .any(|&c| r.get(c).is_some_and(|v| !v.is_empty()));
        if has_gold {
            gold_rows += 1;
        }
        for lr in extract(&r[rep_c]) {
            let k = lr.label as usize;
            if k >= 12 {
                continue;
            }
            let slot = match lr.state {
                State::Positive => 0,
                State::Negative => 1,
                State::Uncertain => 2,
                State::Blank => 3,
            };
            state_counts[k][slot] += 1;
            lab[k] = match lr.state {
                State::Positive => 1,
                State::Negative => 0,
                // Uncertain / Blank stay masked. Projecting them to 0 is what manufactures
                // positives-vs-nothing on the rarest labels.
                _ => -1,
            };
        }
        uids.push(r[uid_c].clone());
        labels.push(lab);
    }
    let label_s = t0.elapsed().as_secs_f64();

    // ── series composition ──
    let t1 = Instant::now();
    let series_src =
        std::fs::read_to_string(&series_path).unwrap_or_else(|e| panic!("read {series_path}: {e}"));
    let srows = parse_csv(&series_src);
    let sh = &srows[0];
    let (sc_uid, sc_fl, sc_fs, sc_pl) = (
        sh.iter()
            .position(|h| h == "StudyInstanceUID")
            .expect("uid"),
        sh.iter()
            .position(|h| h == "Fluid_Sensitive")
            .expect("fluid"),
        sh.iter()
            .position(|h| h == "Fat_Suppression")
            .expect("fatsup"),
        sh.iter()
            .position(|h| h == "Anatomical_Plane")
            .expect("plane"),
    );
    // Study uid → row index, via the trinity's map face rather than a hand-rolled entry() loop.
    let mut index: Table<String, i64> = Table::with_capacity(uids.len());
    for (i, u) in uids.iter().enumerate() {
        index.put(u.clone(), i as i64);
    }
    let mut per_study: Vec<Vec<SeriesMeta>> = vec![Vec::new(); uids.len()];
    let mut unmatched = 0usize;
    for r in srows.iter().skip(1) {
        if r.len() <= sc_pl {
            continue;
        }
        let Some(&i) = index.get(&r[sc_uid]) else {
            unmatched += 1;
            continue;
        };
        let plane = match r[sc_pl].as_str() {
            "Sagittal" => 0,
            "Coronal" => 1,
            _ => 2,
        };
        per_study[i as usize].push(SeriesMeta {
            fluid: r[sc_fl] == "1",
            fatsup: r[sc_fs] == "1",
            plane,
            // Slice counts are not in this CSV; the composition face is the count of series per
            // (contrast, plane) cell, which is what the 0.5954 reference measured.
            slices: 1,
        });
    }
    let mut x = Vec::with_capacity(uids.len() * RESERVOIR_WIDTH);
    for s in &per_study {
        x.extend_from_slice(&series_composition_features(s));
    }
    let series_s = t1.elapsed().as_secs_f64();

    println!("# rsna_reservoir — REG-4 baseline on the real corpus, zero pixels\n");
    println!(
        "studies {} · series {} (unmatched {unmatched}) · expert-labelled rows {gold_rows}\n\
         label extraction {label_s:.2}s · series composition {series_s:.2}s · {} dims",
        uids.len(),
        srows.len() - 1,
        RESERVOIR_WIDTH
    );

    println!("\n## Report extractor four-state distribution (the labelable fraction)\n");
    println!("| label | positive | negative | uncertain | blank | labelable |");
    println!("|---|---:|---:|---:|---:|---:|");
    for k in 0..12 {
        let c = state_counts[k];
        let tot: usize = c.iter().sum();
        let usable = c[0] + c[1];
        println!(
            "| {:<16} | {} | {} | {} | {} | {:.1}% |",
            TARGETS[k],
            c[0],
            c[1],
            c[2],
            c[3],
            if tot == 0 {
                0.0
            } else {
                100.0 * usable as f64 / tot as f64
            }
        );
    }

    let t2 = Instant::now();
    let folds = random_folds(uids.len(), k);
    let res = score(&x, RESERVOIR_WIDTH, &labels, &folds);
    let fit_s = t2.elapsed().as_secs_f64();

    println!("\n## Reservoir CV ({k}-fold random; site ids unavailable — see module header)\n");
    println!("| label | per-fold | pooled rank | pooled raw | folds | n scored |");
    println!("|---|---:|---:|---:|---:|---:|");
    for (k2, c) in res.iter().enumerate() {
        println!(
            "| {:<16} | {:.4} | {:.4} | {:.4} | {} | {} |",
            TARGETS[k2], c.per_fold_mean, c.pooled_rank, c.pooled_raw, c.folds_used, c.n
        );
    }
    let macro_of = |pick: fn(&CvAuc) -> f64| {
        let v: Vec<f64> = res.iter().map(pick).filter(|q| !q.is_nan()).collect();
        if v.is_empty() {
            f64::NAN
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };
    let m_fold = macro_of(|c| c.per_fold_mean);
    println!(
        "\n**macro: per-fold {:.4} · pooled-rank {:.4} · pooled-raw {:.4}** — fit {fit_s:.2}s",
        m_fold,
        macro_of(|c| c.pooled_rank),
        macro_of(|c| c.pooled_raw)
    );

    println!("\n## Three columns (REG-1), report-derived label scale\n");
    println!("| arm | macro AUC | speed | scheme |");
    println!("|---|---:|---|---|");
    println!(
        "| **ours: series composition, no pixels** | **{m_fold:.4}** | {:.1}s total | random {k}-fold |",
        label_s + series_s + fit_s
    );
    println!(
        "| ref: series composition (733517) | {REF_SERIES_COMPOSITION_RANDOM:.4} | — | random |"
    );
    println!("| ref: DICOM headers (733517) | {REF_DICOM_HEADERS_RANDOM:.4} | — | random |");
    println!(
        "| ref: DICOM headers (733517) | {REF_DICOM_HEADERS_GROUPED:.4} | — | scanner-grouped |"
    );
    println!("| our pixel pipeline 2026-08-14 | {OUR_INCUMBENT:.4} | 5134.7s | site-grouped, pooled-raw |");
    println!(
        "\nREG-4 verdict: the pixel pipeline must clear the reservoir on the SAME scheme.\n\
         Ours is random-fold, so it is the optimistic arm and the incumbent 0.6082 is the\n\
         pessimistic one — they are not yet directly comparable, and saying so is the result."
    );
}
