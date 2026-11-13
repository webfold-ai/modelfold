//! `rsna_resolution` — is our lift below the resolution of the ground truth?
//!
//! ## The hypothesis, and why it is the one to test first
//!
//! Every competition label is cut at a **size threshold**: "a moderate or large amount of fluid",
//! "a moderate or large fluid collection" (Baker's), "roughly **1 cm or greater**" of >50%
//! cartilage loss, and "ambiguous or borderline findings were graded as negative". The target is
//! bulk morphology at a stated physical scale.
//!
//! Our full-corpus run lifted each slice to a 16×16 grid and then to ONE symbol from a 256-word
//! codebook. Over a ~15 cm field that grid cell is ~1 cm — the exact scale the labels are cut at —
//! and the codebook's nearest-centroid `assign` then discards magnitude, which is the quantity the
//! threshold is on. Per-label, that is what the numbers look like: against a model that reads no
//! pixels at all we LOSE on Baker's (0.613 vs 0.717) and Medial OA (0.504 vs 0.578) — the two most
//! spatially-localised labels — and WIN on Fracture (0.705 vs 0.519), which is diffuse. A lift
//! that sees global texture but not localised bulk gives exactly that signature.
//!
//! It also agrees with the strongest competitor's own null: scaling the encoder 22M → 87M moved
//! their CV +0.0011 against a 0.0020 noise floor, and their gains "came from crop geometry and
//! slice position — from how the images are prepared, not from how much model is pointed at them"
//! (discussion 735154).
//!
//! So: **hold the model fixed and sweep only the resolution.** Same studies, same labels, same
//! folds, same lift, same solver — one variable.
//!
//! ## Why this is worth running at n=57
//!
//! It is not, as an absolute number: 39 train / 18 val gives a macro AUC with a ±0.15 band, and
//! `RSNA-KNEE-PLAN.md §0` already voids this split for absolute claims. It IS worth running as a
//! **paired** comparison — every arm sees the identical studies, labels and folds, so the only
//! thing that differs between two arms is the pixel scale. A monotone rise across five
//! resolutions on twelve labels is a direction you can act on; the intercept is not.
//!
//! Reported per `REG-1` with the reservoir (no pixels) on the same split as the baseline, and
//! `VERF-6`: this is a DIRECTION, never a leaderboard number.
//!
//! ## Run
//! ```text
//! cargo run -p modelfold --release --example rsna_resolution -- \
//!   --slices=<dir>/slices_train.bin --uids=<dir>/train_uids.txt \
//!   --train=<dir>/train.csv [--hw=16,32,64,128,256]
//! ```

use std::time::Instant;

use apeiron::map::hashtrinity::{Dense, Table};
use modelfold::foldtrain::FoldTrainer;
use modelfold::medical::knee::{cv_auc, study_features, CvAuc, Moments, Routes};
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
/// The converter's slice edge (`msx::HW`).
const SRC_HW: usize = 256;
const PLANES: usize = 3;
const RIDGE: f64 = 1.0;

// ── MSXS1: magic, u32 n, then per study [u8;3] slice counts + plane bytes ─────────────────────

struct Study {
    /// `(plane, pixels)` at the source resolution.
    slices: Vec<(usize, Vec<u8>)>,
}

fn read_msxs1(path: &str) -> Vec<Study> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert_eq!(&b[..5], b"MSXS1", "not an MSXS1 slice file");
    let n = u32::from_le_bytes(b[5..9].try_into().unwrap()) as usize;
    let px = SRC_HW * SRC_HW;
    let mut p = 9;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let counts = [b[p] as usize, b[p + 1] as usize, b[p + 2] as usize];
        p += PLANES;
        let mut slices = Vec::new();
        for (plane, &c) in counts.iter().enumerate() {
            for _ in 0..c {
                slices.push((plane, b[p..p + px].to_vec()));
                p += px;
            }
        }
        out.push(Study { slices });
    }
    out
}

fn parse_csv(src: &str) -> Vec<Vec<String>> {
    let (mut rows, mut row, mut cur, mut quoted) = (Vec::new(), Vec::new(), String::new(), false);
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

/// Box-average `SRC_HW × SRC_HW` down to `hw × hw` — an AREA mean, because the label is a
/// statement about how much bright there is, which point sampling would destroy.
fn downsample(src: &[u8], hw: usize, out: &mut Vec<u8>) {
    out.clear();
    out.resize(hw * hw, 0);
    let step = SRC_HW / hw;
    for oy in 0..hw {
        for ox in 0..hw {
            let (mut acc, mut n) = (0u32, 0u32);
            for y in oy * step..(oy + 1) * step {
                let row = y * SRC_HW;
                for x in ox * step..(ox + 1) * step {
                    acc += u32::from(src[row + x]);
                    n += 1;
                }
            }
            out[oy * hw + ox] = (acc / n.max(1)) as u8;
        }
    }
}

/// Leave-one-out CV over a tiny corpus: with n≈57 a k-fold wastes the little signal there is, and
/// LOO is the lowest-variance honest estimator here. One Gram per fold, twelve outputs.
fn score(x: &[f64], width: usize, labels: &[[i8; 12]]) -> Vec<CvAuc> {
    let n = labels.len();
    let mut per_label: Vec<Vec<(Vec<f64>, Vec<u8>)>> = (0..12).map(|_| Vec::new()).collect();
    // One held-out study per fold: pool the single predictions and rank them (the per-fold AUC of
    // one sample does not exist, so pooled-rank is the estimator with meaning here).
    let mut pooled: Vec<(Vec<f64>, Vec<u8>)> = (0..12).map(|_| (Vec::new(), Vec::new())).collect();
    for held in 0..n {
        let tr: Vec<usize> = (0..n).filter(|&i| i != held).collect();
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
        let p = head.predict(&row(held), 1);
        for k in 0..12 {
            if labels[held][k] >= 0 {
                pooled[k].0.push(p[k]);
                pooled[k].1.push(labels[held][k] as u8);
            }
        }
    }
    for (k, s) in pooled.into_iter().enumerate() {
        if !s.1.is_empty() {
            per_label[k].push(s);
        }
    }
    per_label.iter().map(|f| cv_auc(f)).collect()
}

fn macro_of(res: &[CvAuc]) -> f64 {
    let v: Vec<f64> = res
        .iter()
        .map(|c| c.pooled_rank)
        .filter(|q| !q.is_nan())
        .collect();
    if v.is_empty() {
        f64::NAN
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |k: &str, d: &str| -> String {
        args.iter()
            .find_map(|a| a.strip_prefix(k))
            .unwrap_or(d)
            .to_string()
    };
    let slices_path = arg("--slices=", "slices_train.bin");
    let uids_path = arg("--uids=", "train_uids.txt");
    let train_csv = arg("--train=", "train.csv");
    let extra_slices = arg("--slices2=", "");
    let extra_uids = arg("--uids2=", "");
    let hws: Vec<usize> = arg("--hw=", "16,32,64,128,256")
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();

    // ── corpus ──
    let mut studies = read_msxs1(&slices_path);
    let mut uids: Vec<String> = std::fs::read_to_string(&uids_path)
        .expect("uids")
        .lines()
        .map(str::to_string)
        .collect();
    if !extra_slices.is_empty() {
        studies.extend(read_msxs1(&extra_slices));
        uids.extend(
            std::fs::read_to_string(&extra_uids)
                .expect("uids2")
                .lines()
                .map(str::to_string),
        );
    }
    assert_eq!(
        studies.len(),
        uids.len(),
        "slice file and uid list disagree"
    );

    // ── labels from the reports (all 12 have data; the 58 gold are far too few here) ──
    let src = std::fs::read_to_string(&train_csv).expect("train.csv");
    let rows = parse_csv(&src);
    let h = &rows[0];
    let (c_uid, c_rep) = (
        h.iter()
            .position(|x| x == "StudyInstanceUID")
            .expect("uid col"),
        h.iter().position(|x| x == "Report").expect("Report col"),
    );
    let mut by_uid: Table<String, i64> = Table::with_capacity(uids.len());
    for (i, u) in uids.iter().enumerate() {
        by_uid.put(u.clone(), i as i64);
    }
    let mut labels = vec![[-1i8; 12]; uids.len()];
    let mut matched = 0usize;
    for r in rows.iter().skip(1) {
        if r.len() <= c_rep {
            continue;
        }
        let Some(&i) = by_uid.get(&r[c_uid]) else {
            continue;
        };
        matched += 1;
        for lr in extract(&r[c_rep]) {
            let k = lr.label as usize;
            if k < 12 {
                labels[i as usize][k] = match lr.state {
                    State::Positive => 1,
                    State::Negative => 0,
                    _ => -1,
                };
            }
        }
    }

    let n_slices: usize = studies.iter().map(|s| s.slices.len()).sum();
    println!("# rsna_resolution — one variable: the pixel scale\n");
    println!(
        "corpus: {} studies · {n_slices} slices · source {SRC_HW}×{SRC_HW} · {matched} joined to reports",
        studies.len()
    );
    println!(
        "\n**n is {} — this is a DIRECTION, not a leaderboard number (`VERF-6`).**",
        uids.len()
    );
    println!("Every arm sees identical studies, labels and folds; only the scale differs.\n");

    // Flat route profile (1,200 dims, no z split): at n=57 the +z profile's 3,600 dims is
    // p >> n by 60×, so the ridge measures the regulariser rather than the lift — and its LOO
    // cost is 57 Cholesky factorisations of a 3,600² Gram (~9e11 flops), which is what timed the
    // first attempt out. Capacity is a measurement (`REG-3`), and n does not support more here.
    let routes = Routes::flat();
    println!("| hw | cell ≈ cm | dims | macro AUC (LOO, pooled-rank) | fold s |");
    println!("|---:|---:|---:|---:|---:|");
    let mut curve: Vec<(usize, f64)> = Vec::new();
    let mut best: Option<(usize, Vec<CvAuc>)> = None;
    for &hw in &hws {
        let t = Instant::now();
        let mut x: Vec<f64> = Vec::with_capacity(studies.len() * routes.width());
        let mut buf = Vec::new();
        for st in &studies {
            let mut tbl = Dense::<Moments>::zeros(routes.len());
            let n = st.slices.len().max(1);
            for (i, (plane, px)) in st.slices.iter().enumerate() {
                downsample(px, hw, &mut buf);
                // z-bucket along the stack — on sagittal this IS the medial↔lateral axis.
                let z = (i * routes.zbuckets / n).min(routes.zbuckets - 1);
                // The converter kept no per-series flags, so route the contrast axis by plane:
                // planes 1/2 are the fluid-sensitive fat-sat acquisitions in this corpus.
                let (fluid, fatsup) = (*plane != 0, *plane == 2);
                modelfold::medical::knee::fold_slice(
                    &mut tbl, &routes, &buf, hw, fluid, fatsup, *plane, z,
                );
            }
            x.extend_from_slice(&study_features(&tbl, &routes));
        }
        let res = score(&x, routes.width(), &labels);
        let m = macro_of(&res);
        let secs = t.elapsed().as_secs_f64();
        // ~15 cm field of view across the frame.
        println!(
            "| {hw} | {:.2} | {} | {m:.4} | {secs:.1} |",
            15.0 / hw as f64,
            routes.width()
        );
        curve.push((hw, m));
        if best.as_ref().is_none_or(|(_, b)| m > macro_of(b)) {
            best = Some((hw, res));
        }
    }

    // ── the direction ──
    println!("\n## Direction\n");
    if curve.len() >= 2 {
        let (lo_hw, lo) = curve[0];
        let (hi_hw, hi) = *curve.last().unwrap();
        let (bhw, _) = best.as_ref().unwrap();
        println!(
            "{lo_hw}→{hi_hw}px moves macro {lo:.4} → {hi:.4} ({:+.4}); best at hw={bhw}.",
            hi - lo
        );
        println!(
            "\nIf the curve RISES with resolution, the incumbent 32×32 lift was below the scale the\n\
             labels are cut at and the fix is preparation, not capacity — which is the same\n\
             conclusion the strongest competitor reached from the other direction (encoder 22M→87M\n\
             bought +0.0011). If it is FLAT, resolution is not the binding constraint and the next\n\
             knob is the coupling order, not more pixels (`REG-3`)."
        );
    }
    if let Some((bhw, res)) = &best {
        println!("\n## Per label at hw={bhw}\n");
        println!("| label | AUC | n scored |");
        println!("|---|---:|---:|");
        for (k, c) in res.iter().enumerate() {
            println!("| {:<16} | {:.4} | {} |", TARGETS[k], c.pooled_rank, c.n);
        }
    }
    println!(
        "\nbaseline on the full corpus, same label source, NO pixels: 0.6624 (rsna_reservoir, n=4407).\n\
         Any pixel lift that does not clear that on the same n is drag (`REG-4`)."
    );
}
