//! `rsna_basis_transfer` — fit a basis on MRNet, read RSNA through it.
//!
//! ## The finding this is answering
//!
//! Our routed-moment lift splits cleanly by label type on RSNA (site-grouped 5-fold, n=4,407,
//! 2,655 with ≥1 usable label):
//!
//! * **bulk morphology** — Medial OA 0.798, Lateral OA 0.799, Synovitis 0.735: in band.
//! * **fine structure** — ACL 0.661, MCL 0.637, Medial Meniscus 0.665: all BELOW band.
//!
//! Four-moment statistics over a 3×3 grid describe *how much bright stuff is where*. That is what
//! effusion and osteoarthritis are. A torn cruciate is a **thin dark band changing continuity** at
//! roughly constant regional brightness, and no amount of ridge on those 1,200 numbers recovers
//! it. The lift is the wall, not the readout.
//!
//! ## The claim under test
//!
//! The Platonic Representation Hypothesis: models and corpora of the same underlying thing
//! converge on the same geometry, so a basis fitted where fine-structure supervision *exists*
//! should transfer to a corpus where it does not. MRNet is 1,250 Stanford knee exams with an ACL
//! label; RSNA is 4,407 exams whose ACL column our lift cannot read. If the hypothesis holds here,
//! MRNet's geometry moves RSNA's ACL number. If it does not, we have located a boundary and we say
//! so.
//!
//! Everything below is closed form — `Cca::fold_onehot` → `lda_encoder`, and `Coupling::top_modes`.
//! No gradients (`SEED-2`), one pass per corpus.
//!
//! ## Why the feature space is 300-dim and not 1,200
//!
//! `Routes::flat()` addresses `contrast × plane × region`, where contrast is
//! `Fluid_Sensitive × Fat_Suppression` off `train_series.csv`. **MRNet's HuggingFace export ships
//! neither flag**, so its converter honestly writes `fluid: false, fatsup: false` for every slice
//! and the corpus occupies exactly one of the four contrast blocks. A basis fitted on it therefore
//! has *zero support* on 900 of the 1,200 dimensions, and projecting RSNA through it would silently
//! read only RSNA's non-fluid non-fatsup routes — a quarter of the corpus, reported as all of it.
//!
//! So the shared space is the **contrast-marginal**: sum each study's route table over the contrast
//! axis before reading features off it. `Moments` is a commutative monoid, so this is exactly "the
//! same statistics, ignoring which sequence they came from" — an algebraic identity, not an
//! approximation. Both corpora then live in the same 300 dimensions honestly. The 1,200-dim RSNA
//! lift is still the baseline arm; only the *transferred* part is marginal.
//!
//! ## The controls, which are the point
//!
//! A transferred basis that helps proves nothing on its own — 32 arbitrary linear reads of a
//! 300-dim space help a bit too. Three arms are scored against each other:
//!
//! * **random** — an orthonormal basis from a fixed seed. The floor. Anything at this level is
//!   dimensionality, not transfer.
//! * **RSNA self-basis** — the same spectral fit on RSNA's own moments. The ceiling for this
//!   *shape* of feature; it has seen the target corpus.
//! * **MRNet basis** — the transfer arm. Only interesting if it sits above random.
//!
//! And the diagnostic that costs nothing because both fold schemes always run: **if a transferred
//! basis helps on random folds but not on site-grouped folds, it encoded acquisition, not
//! anatomy.** Stanford is one scanner estate; a basis that merely recognises MRI protocol will
//! ride RSNA's site leakage and die when whole sites are held out.
//!
//! ## Run
//!
//! ```text
//! cargo run -p modelfold --release --example rsna_basis_transfer -- \
//!   --mrnet=$HOME/rsna-out/mrnet.knee \
//!   --rsna=$HOME/rsna-out/slices224.knee \
//!   --train=$HOME/rsna-out/train.csv
//! ```

use std::time::Instant;

use apeiron::map::hashtrinity::dense::Dense;
use apeiron::map::hashtrinity::{Monoid, Table};
use rayon::prelude::*;

use modelfold::foldtrain::FoldTrainer;
use modelfold::medical::knee::{
    cv_auc, map_cache, study_features, to_report_scale, CacheView, CvAuc, LabelVocab, Moments,
    Routes, FEATS_PER_ROUTE, KAPPA_EMPIRICAL,
};
use modelfold::medical::report::{extract, State};
use modelfold::spectral::Coupling;
use modelfold::train::cca::Cca;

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

/// The three RSNA labels the lift is BELOW band on — the ones this experiment exists to move.
const FINE: [usize; 3] = [0, 1, 2];

/// Bars from the 2026-08-15 full-corpus run, site-grouped 5-fold, per-fold-mean estimator.
const BAR_GROUPED: f64 = 0.6993;
const BAR_RANDOM: f64 = 0.7572;
const BAR_RESERVOIR_GROUPED: f64 = 0.6547;
const BAR_RESERVOIR_RANDOM: f64 = 0.6988;
const BAR_FINE: [f64; 3] = [0.661, 0.637, 0.665]; // ACL, MCL, Medial Meniscus (site-grouped)

const RIDGE: f64 = 1.0;
const MODE_ITERS: usize = 60;
const LDA_EPS: f64 = 1e-3;

// ── the shared 300-dim space ──────────────────────────────────────────────────────────────────

/// Planes × regions, contrast marginalised away.
fn marginal_routes(r: &Routes) -> usize {
    3 * r.zbuckets * r.regions()
}

/// Read a study's route table as the contrast-marginal feature row.
///
/// `Routes::id` lays contrast out as the slowest axis, so contrast `c` owns the contiguous block
/// `[c·B, (c+1)·B)` where `B = 3 · zbuckets · regions`. Summing the four blocks cell-wise is the
/// monoid merge (`Moments::combine`), which is the identity "same voxels, sequence label dropped".
fn marginal_features(table: &Dense<Moments>, r: &Routes) -> Vec<f64> {
    let b = marginal_routes(r);
    let cells = table.as_slice();
    let mut out = Vec::with_capacity(b * FEATS_PER_ROUTE);
    for j in 0..b {
        let mut m = Moments::identity();
        for c in 0..4 {
            m = m.combine(cells[c * b + j]);
        }
        out.extend_from_slice(&m.features());
    }
    out
}

/// Fold every study once and read BOTH the full routed row and the contrast-marginal row off the
/// same table — the pixels are the expensive part and they are touched exactly once.
fn lift_both(v: &CacheView<'static>, r: &Routes) -> (Vec<f64>, Vec<f64>) {
    let rows: Vec<(Vec<f64>, Vec<f64>)> = (0..v.len())
        .into_par_iter()
        .map(|i| {
            let t = v.fold_study(i, r);
            (study_features(&t, r), marginal_features(&t, r))
        })
        .collect();
    let mut full = Vec::with_capacity(rows.len() * r.width());
    let mut marg = Vec::with_capacity(rows.len() * marginal_routes(r) * FEATS_PER_ROUTE);
    for (f, m) in rows {
        full.extend_from_slice(&f);
        marg.extend_from_slice(&m);
    }
    (full, marg)
}

/// Column mean / sd of a row-major matrix. A constant column gets sd 1 so it maps to a constant 0
/// rather than to float noise divided by float noise.
fn col_stats(x: &[f64], w: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut mean, mut sd) = (vec![0.0f64; w], vec![0.0f64; w]);
    for i in 0..n {
        for f in 0..w {
            mean[f] += x[i * w + f];
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }
    for i in 0..n {
        for f in 0..w {
            let d = x[i * w + f] - mean[f];
            sd[f] += d * d;
        }
    }
    for s in &mut sd {
        *s = (*s / n as f64).sqrt();
        if *s < 1e-9 {
            *s = 1.0;
        }
    }
    (mean, sd)
}

/// Standardise by the given stats. Each corpus is standardised by **its own** statistics before the
/// basis touches it: that removes the trivial scanner-calibration offset between Stanford and the
/// RSNA estate, so what transfers has a chance of being shape rather than gain.
fn standardise(x: &[f64], w: usize, n: usize, mean: &[f64], sd: &[f64]) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * w);
    for i in 0..n {
        for f in 0..w {
            out.push(((x[i * w + f] - mean[f]) / sd[f]) as f32);
        }
    }
    out
}

// ── bases ─────────────────────────────────────────────────────────────────────────────────────

/// A basis as `rank` row vectors of length `w`, plus a per-axis strength for reporting.
struct Basis {
    name: String,
    rows: Vec<f32>,
    rank: usize,
    strength: Vec<f64>,
    /// What the strength column means for this basis — they are not the same quantity.
    strength_kind: &'static str,
}

impl Basis {
    fn project(&self, z: &[f32], w: usize, n: usize) -> Vec<f64> {
        (0..n)
            .into_par_iter()
            .flat_map_iter(|i| {
                let x = &z[i * w..i * w + w];
                (0..self.rank)
                    .map(|m| {
                        let row = &self.rows[m * w..m * w + w];
                        f64::from(row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>())
                    })
                    .collect::<Vec<f64>>()
            })
            .collect()
    }
}

/// Top-`rank` eigenvectors of a corpus's own feature correlation matrix. Unsupervised: this is the
/// arm that tests the Platonic claim directly, because it never sees a label at all.
fn spectral_basis(name: &str, z: &[f32], w: usize, n: usize, rank: usize) -> Basis {
    let mut c = vec![0.0f64; w * w];
    for i in 0..n {
        let x = &z[i * w..i * w + w];
        for a in 0..w {
            let za = f64::from(x[a]);
            if za == 0.0 {
                continue;
            }
            for b in 0..w {
                c[a * w + b] += za * f64::from(x[b]);
            }
        }
    }
    let inv = 1.0 / n as f64;
    let mut coupling = Coupling::new(w);
    for a in 0..w {
        for b in 0..w {
            let v = c[a * w + b] * inv;
            if v != 0.0 {
                coupling.fold(a as u32, b as u32, v);
            }
        }
    }
    let modes = coupling.top_modes(rank.min(w), MODE_ITERS);
    let mut rows = Vec::with_capacity(modes.len() * w);
    let mut strength = Vec::with_capacity(modes.len());
    for (lam, vec) in &modes {
        strength.push(*lam);
        rows.extend(vec.iter().map(|v| *v as f32));
    }
    Basis {
        name: name.to_string(),
        rank: modes.len(),
        rows,
        strength,
        strength_kind: "eigenvalue",
    }
}

/// Fisher discriminant directions from MRNet's ACL one-hot.
///
/// With two classes `rank(Sb) = 1`, so this basis is one-dimensional by construction and no choice
/// of `r` changes that. That is the honest ceiling of the supervision available: the HF MRNet
/// export ships a single `label` column, so abnormality and meniscus are absent, not withheld.
fn lda_basis(z: &[f32], w: usize, n: usize, y: &[i8]) -> (Basis, usize, usize) {
    let mut cca = Cca::new(w, 2);
    let (mut pos, mut neg) = (0usize, 0usize);
    for i in 0..n {
        match y[i] {
            1 => {
                pos += 1;
                cca.fold_onehot(&z[i * w..i * w + w], 1);
            }
            0 => {
                neg += 1;
                cca.fold_onehot(&z[i * w..i * w + w], 0);
            }
            _ => {}
        }
    }
    let enc = cca.lda_encoder(w, 1, MODE_ITERS, LDA_EPS);
    // Read the projection out through the encoder's own face rather than reaching into its fields:
    // one basis vector recovered as the image of the identity.
    let mut rows = vec![0.0f32; enc.dim() * w];
    for f in 0..w {
        let p = enc.project(&e_at(w, f));
        for m in 0..enc.dim() {
            rows[m * w + f] = p[m];
        }
    }
    (
        Basis {
            name: "MRNet LDA (ACL)".to_string(),
            rank: enc.dim(),
            rows,
            strength: enc.eigenvalues().to_vec(),
            strength_kind: "between/within",
        },
        pos,
        neg,
    )
}

fn e_at(w: usize, f: usize) -> Vec<f32> {
    let mut e = vec![0.0f32; w];
    e[f] = 1.0;
    e
}

/// A fixed-seed orthonormal basis — the floor. If the transferred basis does not clear this, the
/// gain was extra columns and not transferred structure.
///
/// Several seeds are run, not one. A single null draw gives a point, and a point cannot say whether
/// `+0.004` is structure or fold noise; the **spread across seeds** is the null band, and it is the
/// only thing in this file entitled to call a difference real.
fn random_basis(seed: u64, w: usize, rank: usize) -> Basis {
    let mut rng = Lcg(seed);
    let mut rows: Vec<f32> = vec![0.0; rank * w];
    for m in 0..rank {
        for f in 0..w {
            // Box-Muller-free: sum of 4 uniforms is close enough to Gaussian for a null basis, and
            // it is exactly reproducible.
            let u: f64 = (0..4)
                .map(|_| (rng.next() % 10_000) as f64 / 10_000.0)
                .sum::<f64>()
                - 2.0;
            rows[m * w + f] = u as f32;
        }
        // Gram-Schmidt against the earlier rows, then normalise.
        for p in 0..m {
            let dot: f32 = (0..w).map(|f| rows[m * w + f] * rows[p * w + f]).sum();
            for f in 0..w {
                rows[m * w + f] -= dot * rows[p * w + f];
            }
        }
        let nrm: f32 = (0..w)
            .map(|f| rows[m * w + f] * rows[m * w + f])
            .sum::<f32>()
            .sqrt();
        if nrm > 1e-6 {
            for f in 0..w {
                rows[m * w + f] /= nrm;
            }
        }
    }
    Basis {
        name: format!("random orthonormal #{seed:x}"),
        rank,
        rows,
        strength: vec![f64::NAN; rank],
        strength_kind: "n/a",
    }
}

// ── folds, ridge, scoring (same estimators as `rsna_ruler`) ───────────────────────────────────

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

fn site_grouped_folds(sites: &[u32], k: usize) -> Vec<Vec<usize>> {
    let mut uniq: Vec<u32> = sites.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    let mut by_size: Vec<(u32, usize)> = uniq
        .iter()
        .map(|&s| (s, sites.iter().filter(|&&t| t == s).count()))
        .collect();
    by_size.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut out = vec![Vec::new(); k];
    let mut load = vec![0usize; k];
    for (site, count) in by_size {
        let f = (0..k).min_by_key(|&f| (load[f], f)).unwrap();
        load[f] += count;
        for (i, &s) in sites.iter().enumerate() {
            if s == site {
                out[f].push(i);
            }
        }
    }
    out
}

struct Arm {
    name: String,
    width: usize,
    per_label: Vec<CvAuc>,
    macro_per_fold: f64,
    macro_pooled_rank: f64,
    secs: f64,
}

fn score_arm(
    name: String,
    x: &[f64],
    width: usize,
    labels: &[Vec<i8>],
    folds: &[Vec<usize>],
) -> Arm {
    let t0 = Instant::now();
    let n = labels.len();
    let nl = 12;
    let mut per_label: Vec<Vec<(Vec<f64>, Vec<u8>)>> = (0..nl).map(|_| Vec::new()).collect();

    for held in folds {
        let mut in_test = vec![false; n];
        for &i in held {
            in_test[i] = true;
        }
        let te: Vec<usize> = held.clone();
        let tr: Vec<usize> = (0..n).filter(|&i| !in_test[i]).collect();
        if tr.len() < 2 || te.is_empty() {
            continue;
        }
        let (mean, sd) = {
            let sub: Vec<f64> = tr
                .iter()
                .flat_map(|&i| x[i * width..i * width + width].to_vec())
                .collect();
            col_stats(&sub, width, tr.len())
        };
        let row = |i: usize| -> Vec<f32> {
            (0..width)
                .map(|f| ((x[i * width + f] - mean[f]) / sd[f]) as f32)
                .collect()
        };

        // ONE Gram, TWELVE outputs — the design matrix is shared, only the targets differ.
        // Masked rows (`-1`) are imputed to the training-fold base rate, the neutral element of
        // the centred XᵀY, and are never scored.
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
        let mut ys: Vec<f32> = Vec::with_capacity(tr.len() * nl);
        for &i in &tr {
            xs.extend_from_slice(&row(i));
            for k in 0..nl {
                ys.push(if labels[i][k] >= 0 {
                    f32::from(labels[i][k])
                } else {
                    base[k]
                });
            }
        }
        let mut ft = FoldTrainer::new(width, nl, RIDGE, true);
        ft.fold(&xs, &ys, tr.len());
        let head = ft.solve(None);

        let mut scored: Vec<(Vec<f64>, Vec<u8>)> =
            (0..nl).map(|_| (Vec::new(), Vec::new())).collect();
        for &i in &te {
            let p = head.predict(&row(i), 1);
            for k in 0..nl {
                if labels[i][k] >= 0 {
                    scored[k].0.push(p[k]);
                    scored[k].1.push(labels[i][k] as u8);
                }
            }
        }
        for (k, s) in scored.into_iter().enumerate() {
            let tr_pos = tr.iter().filter(|&&i| labels[i][k] == 1).count();
            let tr_neg = tr.iter().filter(|&&i| labels[i][k] == 0).count();
            if tr_pos > 0 && tr_neg > 0 && !s.1.is_empty() {
                per_label[k].push(s);
            }
        }
    }

    let results: Vec<CvAuc> = per_label.iter().map(|f| cv_auc(f)).collect();
    let macro_of = |pick: fn(&CvAuc) -> f64| -> f64 {
        let vals: Vec<f64> = results.iter().map(pick).filter(|v| !v.is_nan()).collect();
        if vals.is_empty() {
            f64::NAN
        } else {
            vals.iter().sum::<f64>() / vals.len() as f64
        }
    };
    Arm {
        name,
        width,
        macro_per_fold: macro_of(|c| c.per_fold_mean),
        macro_pooled_rank: macro_of(|c| c.pooled_rank),
        per_label: results,
        secs: t0.elapsed().as_secs_f64(),
    }
}

/// `[base | extra]`, row-wise.
fn concat(a: &[f64], wa: usize, b: &[f64], wb: usize, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n * (wa + wb));
    for i in 0..n {
        out.extend_from_slice(&a[i * wa..i * wa + wa]);
        out.extend_from_slice(&b[i * wb..i * wb + wb]);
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |k: &str, d: &str| -> String {
        args.iter()
            .find_map(|a| a.strip_prefix(k))
            .unwrap_or(d)
            .to_string()
    };
    let mrnet_path = arg("--mrnet=", "");
    let rsna_path = arg("--rsna=", "");
    let train_csv = arg("--train=", "");
    let k: usize = arg("--folds=", "5").parse().expect("--folds");
    let rank: usize = arg("--rank=", "32").parse().expect("--rank");
    assert!(
        !mrnet_path.is_empty() && !rsna_path.is_empty(),
        "--mrnet= and --rsna= are required"
    );

    println!("# rsna_basis_transfer\n");

    // ── MRNet ──
    let t = Instant::now();
    let mv =
        CacheView::open(map_cache(&mrnet_path).unwrap_or_else(|e| panic!("map {mrnet_path}: {e}")))
            .unwrap_or_else(|e| panic!("open {mrnet_path}: {e}"));
    let acl_col = mv
        .vocab()
        .index_of("ACL")
        .expect("MRNet cache must carry an ACL column");
    let n_m = mv.len();
    let r = Routes::flat();
    let wm = marginal_routes(&r) * FEATS_PER_ROUTE;
    let (_, xm) = lift_both(&mv, &r);
    let y_m: Vec<i8> = (0..n_m)
        .map(|i| mv.study(i).unwrap().labels[acl_col])
        .collect();
    let mrnet_s = t.elapsed().as_secs_f64();
    println!(
        "MRNet  : {n_m} studies · vocab {:?} · ACL col {acl_col} · marginal lift {wm} dims in {mrnet_s:.1}s",
        mv.vocab().0
    );

    // ── RSNA ──
    let t = Instant::now();
    let rv =
        CacheView::open(map_cache(&rsna_path).unwrap_or_else(|e| panic!("map {rsna_path}: {e}")))
            .unwrap_or_else(|e| panic!("open {rsna_path}: {e}"));
    let n_r = rv.len();
    let (xr_full, xr) = lift_both(&rv, &r);
    let sites: Vec<u32> = (0..n_r).map(|i| rv.study(i).unwrap().site).collect();
    let rsna_s = t.elapsed().as_secs_f64();
    let w_full = r.width();
    println!(
        "RSNA   : {n_r} studies · vocab {:?} · full lift {w_full} dims + marginal {wm} dims in {rsna_s:.1}s",
        rv.vocab().0
    );
    assert_eq!(
        rv.hw(),
        mv.hw(),
        "a basis must be fitted and applied at the same resolution"
    );
    assert_eq!(
        rv.vocab(),
        &LabelVocab::rsna(),
        "the RSNA arm scores the RSNA twelve"
    );

    // ── labels: joined from the reports, keyed by the .uids sidecar ──
    let mut labels: Vec<Vec<i8>> = (0..n_r).map(|i| rv.study(i).unwrap().labels).collect();
    if !train_csv.is_empty() {
        let uid_path = format!("{rsna_path}.uids");
        let uids: Vec<String> = std::fs::read_to_string(&uid_path)
            .unwrap_or_else(|e| panic!("read {uid_path}: {e}"))
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(uids.len(), labels.len(), "{uid_path} rows != cache rows");
        let mut idx: Table<String, i64> = Table::with_capacity(uids.len());
        for (i, u) in uids.iter().enumerate() {
            idx.put(u.clone(), i as i64);
        }
        let src =
            std::fs::read_to_string(&train_csv).unwrap_or_else(|e| panic!("read {train_csv}: {e}"));
        let rows = parse_csv(&src);
        let h = &rows[0];
        let c_uid = h
            .iter()
            .position(|x| x == "StudyInstanceUID")
            .expect("uid col");
        let c_rep = h.iter().position(|x| x == "Report").expect("Report col");
        for row in rows.iter().skip(1) {
            if row.len() <= c_rep {
                continue;
            }
            let Some(&i) = idx.get(&row[c_uid]) else {
                continue;
            };
            for lr in extract(&row[c_rep]) {
                let kk = lr.label as usize;
                if kk < 12 {
                    labels[i as usize][kk] = match lr.state {
                        State::Positive => 1,
                        State::Negative => 0,
                        _ => -1, // uncertain / not-mentioned stay MASKED
                    };
                }
            }
        }
    }
    let usable = labels.iter().filter(|l| l.iter().any(|&v| v >= 0)).count();
    println!("labels : {usable} of {n_r} studies have >=1 usable label (the effective n)\n");
    assert!(
        usable > 0,
        "no labels joined — the uid sidecar and train.csv do not match"
    );

    // ── standardise each corpus by its OWN column statistics ──
    let (mm, ms) = col_stats(&xm, wm, n_m);
    let zm = standardise(&xm, wm, n_m, &mm, &ms);
    let (rm, rs) = col_stats(&xr, wm, n_r);
    let zr = standardise(&xr, wm, n_r, &rm, &rs);

    // ── the bases ──
    let t = Instant::now();
    let b_mrnet = spectral_basis("MRNet spectral", &zm, wm, n_m, rank);
    let b_self = spectral_basis("RSNA self-spectral", &zr, wm, n_r, rank);
    const NULL_SEEDS: [u64; 5] = [
        0x5EED_10AD,
        0xC0FF_EE01,
        0x1234_5678,
        0xDEAD_BEEF,
        0xFEED_FACE,
    ];
    let rands: Vec<Basis> = NULL_SEEDS
        .iter()
        .map(|&s| random_basis(s, wm, rank))
        .collect();
    let (b_lda, pos, neg) = lda_basis(&zm, wm, n_m, &y_m);
    let basis_s = t.elapsed().as_secs_f64();
    println!(
        "MRNet ACL supervision: {pos} positive / {neg} negative ({:.1}%)\n",
        100.0 * pos as f64 / (pos + neg).max(1) as f64
    );

    println!("## The bases (REG-3: read the strength curve before any ridge)\n");
    println!("| basis | rank | strength kind | top 8 |");
    println!("|---|---:|---|---|");
    for b in [&b_mrnet, &b_self, &b_lda, &rands[0]] {
        let top: Vec<String> = b
            .strength
            .iter()
            .take(8)
            .map(|v| format!("{v:.3}"))
            .collect();
        println!(
            "| {} | {} | {} | {} |",
            b.name,
            b.rank,
            b.strength_kind,
            top.join(" ")
        );
    }
    println!("\nbases fitted in {basis_s:.1}s\n");

    // ── project RSNA through each basis and build the arms ──
    let mut designs: Vec<(String, Vec<f64>, usize)> = vec![(
        "routed moments (flat, 1200)".to_string(),
        xr_full.clone(),
        w_full,
    )];
    let mut projected: Vec<(String, Vec<f64>, usize)> = Vec::new();
    for b in rands.iter().chain([&b_self, &b_mrnet, &b_lda]) {
        let z = b.project(&zr, wm, n_r);
        projected.push((b.name.clone(), z, b.rank));
    }
    let n_null = rands.len();
    for (nm, z, rk) in &projected {
        designs.push((
            format!("+ {nm} ({rk})"),
            concat(&xr_full, w_full, z, *rk, n_r),
            w_full + rk,
        ));
    }
    // MRNet spectral + MRNet LDA together — everything MRNet has to give.
    {
        let (_, zs, rs_) = &projected[n_null + 1];
        let (_, zl, rl) = &projected[n_null + 2];
        let both = concat(zs, *rs_, zl, *rl, n_r);
        designs.push((
            format!("+ MRNet spectral + LDA ({})", rs_ + rl),
            concat(&xr_full, w_full, &both, rs_ + rl, n_r),
            w_full + rs_ + rl,
        ));
    }

    for (scheme, folds, bar, res_bar) in [
        (
            "Random K-fold (comparable to published numbers)",
            random_folds(n_r, k),
            BAR_RANDOM,
            BAR_RESERVOIR_RANDOM,
        ),
        (
            "Site-grouped K-fold (no site straddles the split)",
            site_grouped_folds(&sites, k),
            BAR_GROUPED,
            BAR_RESERVOIR_GROUPED,
        ),
    ] {
        let arms: Vec<Arm> = designs
            .iter()
            .map(|(nm, x, w)| score_arm(nm.clone(), x, *w, &labels, &folds))
            .collect();

        println!("\n### {scheme}\n");
        println!("| arm | dims | macro (per-fold) | Δ vs lift | macro (pooled rank) | ACL | MCL | Med.Men | secs |");
        println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
        let base = arms[0].macro_per_fold;
        for a in &arms {
            let f: Vec<String> = FINE
                .iter()
                .map(|&i| format!("{:.4}", a.per_label[i].per_fold_mean))
                .collect();
            println!(
                "| {:<34} | {:>5} | {:.4} | {:+.4} | {:.4} | {} | {} | {} | {:.1} |",
                a.name,
                a.width,
                a.macro_per_fold,
                a.macro_per_fold - base,
                a.macro_pooled_rank,
                f[0],
                f[1],
                f[2],
                a.secs
            );
        }
        // The null band: what 32 arbitrary linear reads of the same 300-dim space are worth. A
        // transfer arm inside this band is dimensionality, not transfer, and must be reported as
        // such no matter how nice its sign is.
        let nulls: Vec<f64> = arms[1..=n_null]
            .iter()
            .map(|a| a.macro_per_fold - base)
            .collect();
        let nmean = nulls.iter().sum::<f64>() / nulls.len() as f64;
        let nsd =
            (nulls.iter().map(|d| (d - nmean).powi(2)).sum::<f64>() / nulls.len() as f64).sqrt();
        let hi = nmean + 2.0 * nsd;
        println!(
            "\nnull band ({} random bases of the same rank): Δ = {:+.4} ± {:.4} (sd) — 2σ ceiling {:+.4}",
            nulls.len(),
            nmean,
            nsd,
            hi
        );
        for a in &arms[n_null + 1..] {
            let d = a.macro_per_fold - base;
            println!(
                "  {:<34} Δ {:+.4} → {}",
                a.name,
                d,
                if d > hi {
                    "ABOVE the null band"
                } else {
                    "inside the null band (not transfer)"
                }
            );
        }
        println!(
            "\nbars for this scheme — lift {bar:.4} · reservoir (no pixels) {res_bar:.4}{}",
            if bar == BAR_GROUPED {
                format!(
                    " · fine structure ACL {:.3} MCL {:.3} Med.Men {:.3}",
                    BAR_FINE[0], BAR_FINE[1], BAR_FINE[2]
                )
            } else {
                String::new()
            }
        );
    }

    // ── the full per-label table for the best arm, site-grouped ──
    let grouped = site_grouped_folds(&sites, k);
    let best = designs
        .iter()
        .map(|(nm, x, w)| score_arm(nm.clone(), x, *w, &labels, &grouped))
        .max_by(|a, b| a.macro_per_fold.partial_cmp(&b.macro_per_fold).unwrap())
        .expect("at least one arm");
    println!("\n## Per label — best site-grouped arm: {}\n", best.name);
    println!("| label | per-fold | pooled rank | folds | n |");
    println!("|---|---:|---:|---:|---:|");
    for (i, c) in best.per_label.iter().enumerate() {
        println!(
            "| {:<16} | {:.4} | {:.4} | {} | {} |",
            TARGETS[i], c.per_fold_mean, c.pooled_rank, c.folds_used, c.n
        );
    }
    println!(
        "\nκ = {KAPPA_EMPIRICAL}: the top public LB 0.9460 back-converts to {:.4} on this report-derived\n\
         scale. That is the ceiling of the ruler, not a target.",
        to_report_scale(0.946, KAPPA_EMPIRICAL)
    );
    println!(
        "\nREAD THE DIAGNOSTIC: a transferred basis that lifts the random-fold macro but not the\n\
         site-grouped macro encoded ACQUISITION, not anatomy — Stanford is one scanner estate, and\n\
         a protocol detector rides RSNA's site leakage and dies when whole sites are held out."
    );
}
