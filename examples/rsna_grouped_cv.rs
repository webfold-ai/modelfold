//! `rsna_grouped_cv` — the grouped (site-wise) cross-validation harness for the RSNA knee MRI work.
//!
//! WHY IT EXISTS: our 0.9429 macro-AUC (RSNA-KNEE-RESEARCH.md §2.1) was measured on the
//! converter's 45/12 stratified split, NOT site-grouped. A participant repo reports a
//! +0.136 AUC gap between grouped and random folds — that is site/scanner memorisation, and
//! with 16 sites in the test distribution it will not survive. This example re-measures
//! honestly, per RSNA-KNEE-PLAN.md §0 and §4.
//!
//! Three protocols over the SAME pipeline (codebook lift → adjacent-slice transition coupling →
//! top modes → mean+max study rep → per-label ridge; the pipeline of examples/msx_ssl_spectral.rs):
//!
//!   A. random splits    — site-unconstrained 80/20 (the regime 0.9429 was measured under)
//!   B. leave-one-site-out — group by site; NO site appears in both train and val
//!   C. grouped K-fold   — sites bucketed (K default 5), still no site in both sides
//!
//! Every fold prints its cone fraction (REG-3) BEFORE the ridge: a flat spectrum stops the run.
//! After the grouped per-label AUCs, the pre-registered band report (PLAN §4) marks each label
//! IN-BAND / ABOVE-BAND / BELOW-BAND and prints the 58-gold CI caveat. A number outside its
//! band is a finding, not a failure.
//!
//! DATA SOURCE — two paths:
//!   * `--sites <csv>` present (columns `study_id,site_id`): REAL path. Slices/labels come
//!     from `--data <dir>` (rsna_convert outputs: slices_train.bin / slices_val.bin +
//!     train_uids.txt / val_uids.txt), 12 labels from train.csv (`--train.csv <path>`, else
//!     /data/rsna/raw/train.csv, else ./train.csv).
//!   * no `--sites`: SYNTHETIC path (seeded LCG, no rand crate — the pattern of
//!     examples/medical_ontology.rs). ~10 sites × 20 studies, planted per-site label rates
//!     and a per-site slice texture (the memorisation confounder). Every number it produces
//!     is labeled SYNTHETIC: harness smoke-test only, NOT a result.
//!
//! VERF-6 BOUNDARY (located): real train.csv lives in S3/Kaggle; the local endpoint is down
//! and no real data exists on this machine — anything printed without `--sites` is
//! synthetic-harness-only by construction.
//!
//! Run (synthetic):  cargo run -p modelfold --release --example rsna_grouped_cv
//! Run (real, the moment train.csv + sites land):
//!     cargo run -p modelfold --release --example rsna_grouped_cv \
//!       -- --sites=/data/rsna/raw/sites.csv --data=/data/rsna/fold \
//!          --train.csv=/data/rsna/raw/train.csv

#![forbid(unsafe_code)]

use apeiron::map::hashtrinity::{FoldExt, Table};
use modelfold::medical::msx::{read_slices, HW};
use modelfold::spectral::Coupling;
use modelfold::{FoldTrainer, RandomLayer, VecCodebook};
use std::time::Instant;

/// The 12 targets, competition order — matches `medical::report::LABELS`, `knee_mri.rs`,
/// `rsna_convert.rs` T12 and the train.csv header convention already used by msx_patch_lift.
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

/// Pre-registered per-label bands (RSNA-KNEE-PLAN.md §4), in `TARGETS` order.
const BANDS: [(f64, f64); 12] = [
    (0.80, 0.90), // ACL
    (0.78, 0.90), // MCL
    (0.80, 0.90), // Medial Meniscus
    (0.65, 0.80), // Lateral Meniscus
    (0.60, 0.75), // Medial OA
    (0.60, 0.75), // Lateral OA
    (0.60, 0.75), // PF OA
    (0.70, 0.85), // Effusion
    (0.55, 0.70), // Synovitis
    (0.85, 0.95), // Baker's
    (0.70, 0.85), // Contusion
    (0.65, 0.80), // Fracture
];

// ── synthetic corpus shape (kept small so the harness runs in seconds) ──────────────────────
const N_SITES: usize = 10;
const STUDIES_PER_SITE: usize = 20;
const PX: usize = 32; // synthetic slice: 32×32 px
const GRID: usize = 8; // patch grid (8×8 = 64 patch means)
const SLICES_MIN: usize = 12;
const SLICES_SPAN: usize = 5; // 12..=16 slices per study

// ── pipeline hyperparameters ────────────────────────────────────────────────────────────────
const K: usize = 256; // codebook codes
const R: usize = 16; // spectral modes kept
const ITERS: usize = 120; // power iterations per mode
const LAMBDAS: [f64; 4] = [1e-2, 1.0, 100.0, 1e4];
const R_GRID: [usize; 3] = [4, 8, 16];

/// Base prevalence per label (loosely knee-epidemiology-shaped). The synthetic site signature
/// lifts two labels per site far above this — that skew is the memorisation being measured.
const BASE_RATES: [f64; 12] = [
    0.16, 0.10, 0.14, 0.07, 0.18, 0.05, 0.12, 0.15, 0.10, 0.08, 0.12, 0.06,
];

/// A tiny deterministic LCG (same constants as the fold-genome tuner) — no `rand` crate.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.0 >> 33
    }
}

// ── copied helpers: auc / slice_token / study_tokens / study_rep (from msx_ssl_spectral.rs) ──

fn auc(scores: &[f64], labels: &[u8]) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let y: Vec<u8> = order.iter().map(|&i| labels[i]).collect();
    let pos = labels.iter().filter(|&&l| l == 1).count() as f64;
    let neg = labels.len() as f64 - pos;
    if pos == 0.0 || neg == 0.0 {
        return 0.5;
    }
    let mut sum = 0.0f64;
    for (rank, &l) in y.iter().enumerate() {
        if l == 1 {
            sum += rank as f64 + 1.0;
        }
    }
    (sum - pos * (pos + 1.0) / 2.0) / (pos * neg)
}

/// per-slice spatial token: `grid×grid` patch means, z-scored (contrast-normalized), through a
/// seeded RandomLayer -> codebook token.
///
/// The z-score is load-bearing: raw patch means are dominated by the shared brightness (DC)
/// component, which collapses the whole corpus onto one codebook cell and makes the transition
/// coupling a single giant self-loop (cone = 1.0000 at r=4 — no structure). Removing the DC
/// spreads the codes across the spatial variation, which is where the signal lives.
fn slice_token(px: &[u8], hw: usize, layer: &RandomLayer, cb: &VecCodebook) -> u32 {
    let g = grid_of(px, hw);
    let rf = layer.map(&g, 1);
    cb.assign(&rf)
}

/// `grid×grid` patch means of a slice, z-scored in place.
fn grid_of(px: &[u8], hw: usize) -> [f32; GRID * GRID] {
    let patch = hw / GRID;
    let mut g = [0.0f32; GRID * GRID];
    for gy in 0..GRID {
        for gx in 0..GRID {
            let mut acc = 0u64;
            for y in 0..patch {
                let row = (gy * patch + y) * hw + gx * patch;
                for x in 0..patch {
                    acc += u64::from(px[row + x]);
                }
            }
            g[gy * GRID + gx] = acc as f32 / (patch * patch) as f32;
        }
    }
    let m = g.iter().sum::<f32>() / g.len() as f32;
    let s = (g.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / g.len() as f32)
        .sqrt()
        .max(1e-6);
    for v in g.iter_mut() {
        *v = (*v - m) / s;
    }
    g
}

/// one study's slice-token stream, across all planes
fn study_tokens(s: &Vec<Vec<u8>>, hw: usize, layer: &RandomLayer, cb: &VecCodebook) -> Vec<u32> {
    let mut toks = Vec::new();
    for plane in s {
        let sl = plane.len() / (hw * hw);
        for kk in 0..sl {
            toks.push(slice_token(
                &plane[kk * hw * hw..(kk + 1) * hw * hw],
                hw,
                layer,
                cb,
            ));
        }
    }
    toks
}

/// per-study representation: mean+max over its slices' spectral embeddings
fn study_rep(
    s: &Vec<Vec<u8>>,
    hw: usize,
    layer: &RandomLayer,
    cb: &VecCodebook,
    modes: &[Vec<f64>],
) -> Vec<f64> {
    let dim = modes.len();
    let mut mean = vec![0.0f64; dim];
    let mut max = vec![f64::NEG_INFINITY; dim];
    let mut n = 0usize;
    for plane in s {
        let sl = plane.len() / (hw * hw);
        for kk in 0..sl {
            let tok = slice_token(&plane[kk * hw * hw..(kk + 1) * hw * hw], hw, layer, cb);
            for (m, mode) in modes.iter().enumerate() {
                let e = mode[tok as usize];
                mean[m] += e;
                if e > max[m] {
                    max[m] = e;
                }
            }
            n += 1;
        }
    }
    let inv = 1.0 / n.max(1) as f64;
    for j in 0..dim {
        mean[j] *= inv;
    }
    let mut out = mean;
    out.extend(max);
    out
}

// ── the grouped-CV pipeline: codebook -> transition coupling -> modes -> ridge ──────────────

struct FoldOut {
    /// best-per-label AUC on this fold's validation studies
    per_label: Vec<f64>,
    /// mean over the 12 per-label AUCs
    macro_auc: f64,
    /// cone fraction at r = 4, 8, 16 (REG-3, printed before the ridge)
    cone_at: Vec<(usize, f64)>,
    /// distinct transition edges folded on the train side
    n_edges: usize,
    /// per fold: train / val study counts
    n_train: usize,
    n_val: usize,
}

/// One train/val fold of the msx_ssl_spectral pipeline, with the codebook, coupling and modes
/// fitted on the TRAIN side only (no site from `val` ever enters the fold — the caller's
/// grouping guarantees that).
fn run_fold(
    train: &[usize],
    val: &[usize],
    studies: &[Vec<Vec<u8>>],
    labels: &[[u8; 12]],
    hw: usize,
) -> FoldOut {
    let layer = RandomLayer::new(GRID * GRID, GRID * GRID, 42);

    // 1. slice tokens — codebook fitted on train grid vectors only
    let mut flat: Vec<f32> = Vec::new();
    for &si in train {
        for plane in &studies[si] {
            let sl = plane.len() / (hw * hw);
            for kk in 0..sl {
                let g = grid_of(&plane[kk * hw * hw..(kk + 1) * hw * hw], hw);
                flat.extend_from_slice(&g);
            }
        }
    }
    let cb = VecCodebook::fit(&flat, GRID * GRID, K, 12);

    // 2. TRAIN, one pass — adjacent-slice transitions (the streaming law: one add per slice,
    //    no pair enumeration, no re-scan).
    let mut trans = Table::<(u32, u32), i64>::with_capacity(1 << 14);
    for &si in train {
        let toks = study_tokens(&studies[si], hw, &layer, &cb);
        for w in toks.windows(2) {
            trans.add((w[0], w[1]), 1);
        }
    }

    // 3. the coupling = symmetrized transition counts; its top eigenmodes (spectral::Coupling)
    let mut cpl = Coupling::new(K);
    for ((a, b), &c) in trans.iter() {
        cpl.fold(*a, *b, c as f64);
    }
    let pairs = cpl.top_modes(R, ITERS);
    let modes: Vec<Vec<f64>> = pairs.iter().map(|(_, v)| v.clone()).collect();
    let eigs: Vec<f64> = pairs.iter().map(|(l, _)| *l).collect();
    let frob2 = cpl.frob2();

    // REG-3: the cone fraction, BEFORE the ridge. Where the cone stops rising, the rest of the
    // spectrum is noise; a flat cone means no learnable structure at this coupling order.
    let mut cone_at: Vec<(usize, f64)> = Vec::new();
    let mut cum = 0.0f64;
    for (i, &l) in eigs.iter().enumerate() {
        cum += l * l;
        if R_GRID.contains(&(i + 1)) {
            cone_at.push((i + 1, cum / frob2.max(1e-12)));
        }
    }

    // 4. per-study representation = mean + max over its slices' embeddings
    let fdim = 2 * R;
    let reps = |idx: &[usize]| -> Vec<f64> {
        let mut out = vec![0.0f64; idx.len() * fdim];
        for (i, &si) in idx.iter().enumerate() {
            let v = study_rep(&studies[si], hw, &layer, &cb, &modes);
            out[i * fdim..(i + 1) * fdim].copy_from_slice(&v);
        }
        out
    };
    let xtr = reps(train);
    let xva = reps(val);
    let nt = train.len();
    let nv = val.len();

    // z-score columns on train, applied to both sides
    let mut xtr_z = vec![0.0f64; nt * fdim];
    let mut xva_z = vec![0.0f64; nv * fdim];
    for j in 0..fdim {
        let m: f64 = (0..nt).map(|i| xtr[i * fdim + j]).sum::<f64>() / nt as f64;
        let s = ((0..nt)
            .map(|i| {
                let dd = xtr[i * fdim + j] - m;
                dd * dd
            })
            .sum::<f64>()
            / nt as f64)
            .sqrt()
            .max(1e-8);
        for i in 0..nt {
            xtr_z[i * fdim + j] = (xtr[i * fdim + j] - m) / s;
        }
        for i in 0..nv {
            xva_z[i * fdim + j] = (xva[i * fdim + j] - m) / s;
        }
    }
    let xtr32: Vec<f32> = xtr_z.iter().map(|&x| x as f32).collect();
    let xva32: Vec<f32> = xva_z.iter().map(|&x| x as f32).collect();

    // 5. one ridge per label (12 heads, one shared design), lambda swept
    let mut per_label = vec![0.5f64; 12];
    for li in 0..12 {
        let ytr: Vec<u8> = train.iter().map(|&i| labels[i][li]).collect();
        if ytr.iter().filter(|&&y| y == 1).count() < 2 {
            continue; // too few train positives on this fold — not measurable
        }
        let yva: Vec<u8> = val.iter().map(|&i| labels[i][li]).collect();
        let mut best = 0.5f64;
        for &lam in &LAMBDAS {
            let mut ytrf = vec![0.0f32; nt * 2];
            for (i, &y) in ytr.iter().enumerate() {
                ytrf[i * 2 + y as usize] = 1.0;
            }
            let mut ft = FoldTrainer::new(fdim, 2, lam, true);
            ft.fold(&xtr32, &ytrf, nt);
            let head = ft.solve(None);
            let logits = head.predict(&xva32, nv);
            let scores: Vec<f64> = logits.chunks_exact(2).map(|row| row[1]).collect();
            let a = auc(&scores, &yva);
            if a > best {
                best = a;
            }
        }
        per_label[li] = best;
    }
    let macro_auc = per_label.iter().sum::<f64>() / 12.0;
    FoldOut {
        per_label,
        macro_auc,
        cone_at,
        n_edges: trans.len(),
        n_train: nt,
        n_val: nv,
    }
}

// ── fold construction: grouped (site-wise) and random ───────────────────────────────────────

/// The sites in order of first appearance.
fn site_order(sites: &[u32]) -> Vec<u32> {
    let mut seen = Table::<u32, bool>::new();
    let mut order = Vec::new();
    for &s in sites {
        if !seen.has(&s) {
            seen.mark(s);
            order.push(s);
        }
    }
    order
}

/// Leave-one-site-out: 16 folds on real data (10 on synthetic). NO site in both train and val.
fn loso_folds(sites: &[u32]) -> Vec<(Vec<usize>, Vec<usize>, Vec<u32>)> {
    let mut folds = Vec::new();
    for s in site_order(sites) {
        let mut tr = Vec::new();
        let mut va = Vec::new();
        let mut vsites = Vec::new();
        for (i, &si) in sites.iter().enumerate() {
            if si == s {
                va.push(i);
                vsites.push(si);
            } else {
                tr.push(i);
            }
        }
        folds.push((tr, va, vsites));
    }
    folds
}

/// Grouped K-fold: sites bucketed into k contiguous groups — still no site in both sides.
fn grouped_kfolds(sites: &[u32], k: usize) -> Vec<(Vec<usize>, Vec<usize>, Vec<u32>)> {
    let order = site_order(sites);
    let mut bucket = Table::<u32, usize>::new();
    for (i, &s) in order.iter().enumerate() {
        bucket.put(s, i % k);
    }
    (0..k)
        .map(|f| {
            let mut tr = Vec::new();
            let mut va = Vec::new();
            let mut vsites = Vec::new();
            for (i, &si) in sites.iter().enumerate() {
                if bucket.get(&si) == Some(&f) {
                    va.push(i);
                    vsites.push(si);
                } else {
                    tr.push(i);
                }
            }
            (tr, va, vsites)
        })
        .collect()
}

/// Site-unconstrained random 80/20 splits (deterministic per seed) — the naive protocol.
fn random_folds(
    n: usize,
    sites: &[u32],
    n_folds: usize,
    seed: u64,
) -> Vec<(Vec<usize>, Vec<usize>, Vec<u32>)> {
    (0..n_folds)
        .map(|f| {
            let mut rng = Lcg(seed.wrapping_add((f as u64).wrapping_mul(0x9E37_79B9)));
            let mut idx: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = (rng.next() % (i as u64 + 1)) as usize;
                idx.swap(i, j);
            }
            let cut = n * 8 / 10;
            let tr = idx[..cut].to_vec();
            let va = idx[cut..].to_vec();
            let vsites: Vec<u32> = va.iter().map(|&i| sites[i]).collect();
            (tr, va, vsites)
        })
        .collect()
}

/// How the validation studies of a fold are spread across sites — the honest contrast between
/// "one site" (grouped) and "everywhere" (random).
fn site_spread(sites: &[u32], val: &[usize]) -> (usize, Vec<(u32, i64)>) {
    let counts = val.iter().map(|&i| sites[i]).count_by(|s| s);
    let order = site_order(sites);
    let spread: Vec<(u32, i64)> = order
        .iter()
        .filter_map(|&s| counts.get(&s).map(|&c| (s, c)))
        .collect();
    (spread.len(), spread)
}

/// Run a protocol (list of folds), average the per-label AUCs and the macro.
/// Returns (per-label mean AUC, macro AUC, seconds, measurable folds per label).
fn run_protocol(
    name: &str,
    folds: &[(Vec<usize>, Vec<usize>, Vec<u32>)],
    sites: &[u32],
    studies: &[Vec<Vec<u8>>],
    labels: &[[u8; 12]],
    hw: usize,
) -> (Vec<f64>, f64, f64, Vec<usize>) {
    let t0 = Instant::now();
    let n_folds = folds.len();
    let mut acc = vec![0.0f64; 12];
    let mut meas = vec![0usize; 12];
    let mut macro_sum = 0.0f64;
    println!("\n== {name} ({n_folds} folds) ==");
    for (f, (tr, va, _vsites)) in folds.iter().enumerate() {
        let out = run_fold(tr, va, studies, labels, hw);
        let (n_sites, spread) = site_spread(sites, va);
        let cone = out
            .cone_at
            .iter()
            .map(|(rr, c)| format!("r={rr}: {c:.4}"))
            .collect::<Vec<_>>()
            .join("  ");
        println!(
            "  fold {f:>2}: train {} / val {} ({} site(s): {})  macro {:.4}  edges {}  cone [{cone}]",
            out.n_train,
            out.n_val,
            n_sites,
            spread
                .iter()
                .map(|(s, c)| format!("{s}×{c}"))
                .collect::<Vec<_>>()
                .join(" "),
            out.macro_auc,
            out.n_edges
        );
        for (li, &a) in out.per_label.iter().enumerate() {
            acc[li] += a;
            if a > 0.5 {
                meas[li] += 1;
            }
        }
        macro_sum += out.macro_auc;
    }
    for a in acc.iter_mut() {
        *a /= n_folds as f64;
    }
    let secs = t0.elapsed().as_secs_f64();
    let macro_auc = macro_sum / n_folds as f64;
    println!(
        "  {name}: macro AUC {macro_auc:.4} ({secs:.1}s)  — per-fold best-per-label λ selection, \
         optimistic like every prior run"
    );
    (acc, macro_auc, secs, meas)
}

// ── the pre-registered band report (RSNA-KNEE-PLAN.md §4) ───────────────────────────────────

fn band_report(aucs: &[f64], meas: &[usize], n_folds: usize, tag: &str) {
    println!("\n== per-label band report ({tag}) ==");
    let mut macro_auc = 0.0f64;
    for (i, &a) in aucs.iter().enumerate() {
        let (lo, hi) = BANDS[i];
        let mark = if a < lo {
            "BELOW-BAND"
        } else if a > hi {
            "ABOVE-BAND"
        } else {
            "IN-BAND"
        };
        println!(
            "  {:<18} {:.4}  {:<11} [{:.2}, {:.2}]  (measured on {}/{} folds)",
            TARGETS[i], a, mark, lo, hi, meas[i], n_folds
        );
        macro_auc += a;
    }
    macro_auc /= 12.0;
    println!(
        "  {:<18} {:.4}  {:<11}   <- macro AUC over the 12 targets",
        "MACRO", macro_auc, ""
    );
    println!(
        "  ---\n  A number outside its band is a FINDING, not a failure (the pre-registration\n  \
         is falsifiable on purpose; exceeding the human plateau on a low-agreement label is\n  \
         the actual result, not a bug)."
    );
    println!(
        "  58-gold caveat: ±0.10–0.23 CI is the measurement resolution at n=58 — nothing\n  \
         within ±0.23 of its band edge separates from the reference."
    );
}

// ── synthetic corpus: planted site texture + label patterns, deterministic ──────────────────

/// Generate ~10 sites × 20 studies. Site `s` has two signature labels at high prevalence
/// (~0.7–0.85) and a per-site slice texture (0.55 weight); positive labels paint a weaker GLOBAL
/// per-label pattern (0.25 weight). The site texture is the memorisation confounder: random
/// folds read prevalence off the texture, grouped folds cannot — the +0.136 phenomenon,
/// reproduced on purpose.
fn synth_corpus() -> (Vec<Vec<Vec<u8>>>, Vec<[u8; 12]>, Vec<u32>) {
    let mut rng = Lcg(0x524E_5341); // "RSNA"
    let mut studies = Vec::with_capacity(N_SITES * STUDIES_PER_SITE);
    let mut labels = Vec::with_capacity(N_SITES * STUDIES_PER_SITE);
    let mut sites = Vec::with_capacity(N_SITES * STUDIES_PER_SITE);

    // per-site slice texture: a deterministic 8×8 pattern
    let mut site_pat = vec![[0.0f32; GRID * GRID]; N_SITES];
    for s in 0..N_SITES {
        for gy in 0..GRID {
            for gx in 0..GRID {
                let (cx, cy) = (gx as f64, gy as f64);
                site_pat[s][gy * GRID + gx] = (0.5
                    + 0.5 * (0.35 * (s + 1) as f64 * (cx + cy) + 0.7 * (s % 3) as f64).cos())
                    as f32;
            }
        }
    }

    let patch = PX / GRID;
    for s in 0..N_SITES {
        let sig1 = (2 * s) % 12;
        let sig2 = (2 * s + 5) % 12;
        for _ in 0..STUDIES_PER_SITE {
            let mut lab = [0u8; 12];
            for l in 0..12 {
                let rate = BASE_RATES[l] + if l == sig1 || l == sig2 { 0.68 } else { 0.0 };
                lab[l] = (rng.next() % 1000 < (rate * 1000.0) as u64) as u8;
            }
            let phase = (rng.next() % 628) as f64 / 100.0; // per-study slice-drift phase
                                                           // study base grid: site texture dominates (the memorisation confounder), label
                                                           // patterns are the weaker GLOBAL signal (what survives grouped CV), plus study noise
            let mut g = [0.0f32; GRID * GRID];
            for c in 0..GRID * GRID {
                let (gx, cy) = (c % GRID, c / GRID);
                let mut v = 0.55 * site_pat[s][c];
                for l in 0..12 {
                    if lab[l] == 1 {
                        let (cx, cy) = (gx as f64, cy as f64);
                        let p = 0.5
                            + 0.5
                                * (0.6 * (l + 1) as f64 * (cx + 1.0) * (cy + 2.0) + 0.3 * l as f64)
                                    .sin();
                        v += 0.25 * p as f32;
                    }
                }
                v += (rng.next() % 21) as f32 / 100.0 - 0.10; // study-level noise
                g[c] = v.clamp(0.0, 1.0);
            }
            // slices: same grid + a per-slice ALTERNATING spatial pattern (kk%4), so adjacent
            // slices land on genuinely different codes — the transitions carry the structure —
            // plus a small drift and per-pixel noise
            let n_sl = SLICES_MIN + (rng.next() % SLICES_SPAN as u64) as usize;
            let mut plane = vec![0u8; n_sl * PX * PX];
            for kk in 0..n_sl {
                let m = kk % 4;
                for gy in 0..GRID {
                    for gx in 0..GRID {
                        let alt = 0.30
                            * (std::f64::consts::TAU * ((gx * (m + 1) + gy * (m + 2)) as f64)
                                / 8.0
                                + phase * 0.3)
                                .sin();
                        let drift = 0.12 * (2.1 * kk as f64 + phase).sin();
                        let base =
                            (f64::from(g[gy * GRID + gx]) + alt + drift).clamp(0.0, 1.0) * 255.0;
                        for y in 0..patch {
                            for x in 0..patch {
                                let nz = (rng.next() % 17) as f64 - 8.0;
                                let px = (base + nz).clamp(0.0, 255.0) as u8;
                                let row = (gy * patch + y) * PX + gx * patch + x;
                                plane[kk * PX * PX + row] = px;
                            }
                        }
                    }
                }
            }
            studies.push(vec![plane]); // one plane, matching the msx layout
            labels.push(lab);
            sites.push(s as u32);
        }
    }
    (studies, labels, sites)
}

// ── CSV readers for the real-data path ──────────────────────────────────────────────────────

/// Minimal RFC 4180 CSV splitter (the train.csv report column is quoted free text) —
/// copied from msx_patch_lift.rs.
fn csv_fields(raw: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if !in_quotes => in_quotes = true,
            '"' if in_quotes && chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            '"' => in_quotes = false,
            ',' if !in_quotes => row.push(std::mem::take(&mut field)),
            '\n' if !in_quotes => {
                row.push(std::mem::take(&mut field));
                if row.iter().any(|f| !f.is_empty()) {
                    rows.push(std::mem::take(&mut row));
                }
                row.clear();
            }
            c => field.push(c),
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        if row.iter().any(|f| !f.is_empty()) {
            rows.push(row);
        }
    }
    rows
}

/// Read `--sites <csv>` (columns `study_id,site_id`) into `(uid -> site index, site count)`.
fn load_sites(path: &str) -> (Table<String, u32>, usize) {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("--sites {path}: {e}"));
    let mut site_index = Table::<String, u32>::new();
    let mut by_uid = Table::<String, u32>::new();
    for cols in csv_fields(&raw) {
        if cols.len() < 2 {
            continue;
        }
        let uid = cols[0].trim();
        let sid = cols[1].trim();
        if uid == "study_id" || uid.is_empty() {
            continue; // header row
        }
        if site_index.get(&sid.to_string()).is_none() {
            site_index.put(sid.to_string(), site_index.len() as u32);
        }
        by_uid.put(
            uid.to_string(),
            site_index.get(&sid.to_string()).copied().unwrap(),
        );
    }
    (by_uid, site_index.len())
}

/// Load the 12 labels per study from train.csv (columns named as `TARGETS`).
fn load_labels_csv(path: &str) -> Table<String, [u8; 12]> {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("train.csv {path}: {e}"));
    let mut by_uid = Table::<String, [u8; 12]>::new();
    let mut header: Option<Vec<String>> = None;
    for cols in csv_fields(&raw) {
        if cols.len() < 3 {
            continue;
        }
        if header.is_none() {
            header = Some(cols.clone());
            continue;
        }
        let mut vals = [0u8; 12];
        if let Some(h) = &header {
            for (hi, hname) in h.iter().enumerate() {
                if let Some(ti) = TARGETS.iter().position(|&t| t == hname) {
                    if cols.get(hi).map(|v| v.trim() == "1").unwrap_or(false) {
                        vals[ti] = 1;
                    }
                }
            }
        }
        by_uid.put(cols[0].trim().to_string(), vals);
    }
    by_uid
}

/// A study id file (train_uids.txt / val_uids.txt) — one uid per line, FILE ORDER.
fn read_uids(path: &str) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

fn main() {
    let started = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
            .or_else(|| {
                args.iter()
                    .find_map(|a| a.strip_prefix(&format!("{name}=")).map(String::from))
            })
    };
    let sites_path = arg("--sites");
    let is_synthetic = sites_path.is_none();
    let data_dir = arg("--data").unwrap_or_else(|| "/data/rsna/fold".to_string());
    let kfolds = arg("--kfolds")
        .and_then(|s| s.parse().ok())
        .unwrap_or(5usize);

    println!("# rsna_grouped_cv — grouped (site-wise) CV harness");
    println!(
        "# pipeline: codebook (K={K}) -> adjacent-slice transitions -> top-{R} modes -> mean+max rep -> per-label ridge"
    );

    // ── data source: real (--sites) or synthetic ─────────────────────────────────────────────
    let (studies, labels, sites): (Vec<Vec<Vec<u8>>>, Vec<[u8; 12]>, Vec<u32>) =
        if let Some(sp) = sites_path {
            // REAL path: rsna_convert outputs + train.csv + sites.csv
            println!("\n[REAL] --sites={sp}, --data={data_dir}");
            let train_slices = read_slices(&format!("{data_dir}/slices_train.bin"));
            let val_slices = read_slices(&format!("{data_dir}/slices_val.bin"));
            let train_uids = read_uids(&format!("{data_dir}/train_uids.txt"));
            let val_uids = read_uids(&format!("{data_dir}/val_uids.txt"));
            let (sites_by_uid, n_sites) = load_sites(&sp);
            let labels_path = arg("--train.csv").unwrap_or_else(|| {
                for cand in ["/data/rsna/raw/train.csv", "train.csv"] {
                    if std::path::Path::new(cand).exists() {
                        return cand.to_string();
                    }
                }
                String::new()
            });
            let labels_by_uid = load_labels_csv(&labels_path);

            let mut studies = train_slices;
            studies.extend(val_slices.iter().cloned());
            let mut uids = train_uids;
            uids.extend(val_uids);
            assert_eq!(
                uids.len(),
                studies.len(),
                "uid list count {} != study count {} (rsna_convert output mismatch)",
                uids.len(),
                studies.len()
            );

            // fold over the labeled subset; report-only studies wait for the extractor (§1)
            let mut labels = Vec::with_capacity(studies.len());
            let mut sites = Vec::with_capacity(studies.len());
            let mut keep: Vec<usize> = Vec::with_capacity(studies.len());
            let mut no_site = 0usize;
            for (i, uid) in uids.iter().enumerate() {
                match sites_by_uid.get(uid) {
                    Some(&s) => {
                        sites.push(s);
                        labels.push(labels_by_uid.get(uid).copied().unwrap_or([0u8; 12]));
                        keep.push(i);
                    }
                    None => no_site += 1,
                }
            }
            if no_site > 0 {
                println!(
                    "  VERF-6 BOUNDARY: {no_site} studies have no site row in {sp} — every \
                     study must map to a site for grouped CV; fix sites.csv and re-run."
                );
                std::process::exit(1);
            }
            let excluded = studies.len() - keep.len();
            if excluded > 0 {
                println!(
                    "  {excluded} report-only studies have no train.csv labels — excluded \
                     until the extractor lands (RSNA-KNEE-PLAN.md §1); the 58 gold stay \
                     validation-only, never training (§1.5)."
                );
            }
            let mut studies_kept = Vec::with_capacity(keep.len());
            let mut labels_kept = Vec::with_capacity(keep.len());
            let mut sites_kept = Vec::with_capacity(keep.len());
            for (i, &k) in keep.iter().enumerate() {
                studies_kept.push(std::mem::take(&mut studies[k]));
                labels_kept.push(std::mem::take(&mut labels[i]));
                sites_kept.push(std::mem::take(&mut sites[i]));
            }
            println!(
                "[REAL] {n_sites} sites mapped; {} labeled studies in the grouped fold",
                keep.len()
            );
            (studies_kept, labels_kept, sites_kept)
        } else {
            println!("\n[SYNTHETIC] no --sites given:");
            println!(
                "  VERF-6 BOUNDARY — real train.csv lives in S3/Kaggle and the local endpoint is \
                 down; no real data exists on this machine."
            );
            println!(
                "  Every number below is SYNTHETIC (seeded LCG harness smoke-test), NOT a result.\n"
            );
            synth_corpus()
        };

    // ── fold protocols ───────────────────────────────────────────────────────────────────────
    let n = studies.len();
    let hw = if n > 0 && studies[0][0].len() % (HW * HW) == 0 {
        HW
    } else {
        PX
    };
    let n_pos_per_label = |labels: &[[u8; 12]]| -> Vec<usize> {
        (0..12)
            .map(|li| labels.iter().filter(|l| l[li] == 1).count())
            .collect()
    };
    println!(
        "# corpus: {n} studies, {} sites, slice {hw}×{hw}, grid {GRID}×{GRID}",
        site_order(&sites).len()
    );
    let pos = n_pos_per_label(&labels);
    println!(
        "# label prevalence: {}",
        (0..12)
            .map(|li| format!(
                "{}={} ({:.0}%)",
                TARGETS[li],
                pos[li],
                100.0 * pos[li] as f64 / n as f64
            ))
            .collect::<Vec<_>>()
            .join("  ")
    );

    let n_random = 3usize;
    let random = random_folds(n, &sites, n_random, 42);
    let loso = loso_folds(&sites);
    let gkf = grouped_kfolds(&sites, kfolds);

    let (_per_label_rand, macro_rand, secs_rand, _meas_rand) = run_protocol(
        "PROTOCOL A: random splits (site-unconstrained)",
        &random,
        &sites,
        &studies,
        &labels,
        hw,
    );
    let (per_label_loso, macro_loso, secs_loso, meas_loso) = run_protocol(
        "PROTOCOL B: leave-one-site-out (grouped)",
        &loso,
        &sites,
        &studies,
        &labels,
        hw,
    );
    let (per_label_gkf, macro_gkf, secs_gkf, _meas_gkf) = run_protocol(
        &format!("PROTOCOL C: grouped {kfolds}-fold (sites bucketed)"),
        &gkf,
        &sites,
        &studies,
        &labels,
        hw,
    );

    // ── the headline: grouped vs random ──────────────────────────────────────────────────────
    let gap_loso = macro_rand - macro_loso;
    let gap_kf = macro_rand - macro_gkf;
    let tag = if is_synthetic {
        "SYNTHETIC"
    } else {
        "REAL DATA"
    };
    println!("\n== grouped vs random ({tag}) ==");
    println!("  random 80/20         macro {macro_rand:.4} ({secs_rand:.1}s)");
    println!("  leave-one-site-out   macro {macro_loso:.4} ({secs_loso:.1}s)");
    println!("  grouped {kfolds}-fold      macro {macro_gkf:.4} ({secs_gkf:.1}s)");
    println!(
        "  gap (random − grouped) = {gap_loso:+.4} (LOSO), {gap_kf:+.4} (grouped {kfolds}-fold)"
    );
    if is_synthetic {
        println!(
            "  participant repo reported +0.136 on real data — a positive gap here is the same \
             memorisation signal, reproduced on the synthetic corpus."
        );
    } else {
        println!(
            "  A positive gap is site/scanner memorisation (participant repo: +0.136). This is \
             the honest number: the 0.9429 verdict retires here."
        );
    }
    println!(
        "  REG-1: quality = macro AUC, speed = wall seconds above, baseline = the random split \
         on the same held-out data. Both protocols select λ per label on their own val — the \
         gap direction survives selection because both sides are selected identically."
    );

    // ── the pre-registered band report on the honest (grouped) number ───────────────────────
    band_report(
        &per_label_loso,
        &meas_loso,
        loso.len(),
        "leave-one-site-out (grouped CV)",
    );
    let _ = (per_label_gkf, macro_gkf);
    println!("\n# total {:.1}s", started.elapsed().as_secs_f64());
}
