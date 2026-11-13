//! `rsna_ruler` — the corrected RSNA knee measurement, end to end.
//!
//! WHAT IT FIXES. Every knee number this repo has printed was unreadable for three independent
//! reasons, all of them in the *measurement* rather than the model:
//!
//! 1. **Wrong ruler.** CV scored against report-derived labels; the leaderboard scores against
//!    consensus expert image reads. Label noise attenuates AUC by a closed-form κ
//!    (`medical::knee::kappa_from_confusion`), so the two are different scales and our harness's
//!    ceiling is ≈0.81, not ≈0.95. The pre-registered bands in `RSNA-KNEE-PLAN.md` §4 are quoted
//!    on the expert scale, so they are pushed through `to_report_scale` here before they mark
//!    anything.
//! 2. **Wrong estimator.** `rsna_full_pipeline.rs:508` pools raw scores from per-fold ridge heads
//!    into a single AUC. Each fold has its own z-score, intercept and solution, so the pooled
//!    ranking is partly a ranking of *which fold a study was in*. All three estimators are
//!    reported side by side (`CvAuc`) so a change is attributable to the estimator or the model,
//!    never both.
//! 3. **No baseline.** `REG-4` requires beating the reservoir. The reservoir here is series
//!    composition — the four columns of `train_series.csv`, zero pixels read. Public reference on
//!    report-derived targets: 0.5954 random-fold; full DICOM headers 0.6516 random / 0.5981
//!    scanner-grouped (Kaggle discussion 733517). Our 2026-08-14 run's 0.6082 sits inside that
//!    band, which is the finding the previous harness could not surface.
//!
//! Both fold schemes are always run, because they answer different questions and the hosts have
//! declined to say which one matters (discussion 734681): random K-fold is comparable to every
//! published number, site-grouped is the honest one if whole sites are held out. The gap between
//! them is site memorisation, and it is a reported quantity here rather than a choice made
//! silently.
//!
//! `REG-3`: the cone fraction of the lift's own covariance is printed BEFORE any ridge. A flat
//! spectrum means the features carry no learnable structure and the run should stop there.
//!
//! ## Run
//!
//! ```text
//! # wiring test — every number printed is labelled SYNTHETIC and is not a result
//! cargo run -p modelfold --release --example rsna_ruler
//!
//! # real: against a decode cache built once (see medical::knee::SliceCache)
//! cargo run -p modelfold --release --example rsna_ruler -- --cache=/data/rsna/slices.knee
//! ```

use std::time::Instant;

use apeiron::map::hashtrinity::Table;
use modelfold::foldtrain::FoldTrainer;
use modelfold::medical::knee::{
    cv_auc, map_cache, series_composition_features, study_features, to_report_scale, CacheView,
    CachedSlice, CachedStudy, CvAuc, LabelVocab, Routes, SeriesMeta, SliceCache, KAPPA_EMPIRICAL,
    KAPPA_FLOOR, RESERVOIR_WIDTH,
};
use modelfold::medical::report::{extract, State};
use modelfold::spectral::Coupling;

/// RFC-4180 CSV: the report column carries commas AND embedded newlines, so a `split(',')`
/// mis-columns most rows.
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

/// The pre-registered bands from `RSNA-KNEE-PLAN.md` §4, **on the expert scale** — which is the
/// scale they were derived on (published reader agreement and MRNet-style external references).
/// They are converted down to the report scale before use; that conversion is the whole point.
const BANDS_EXPERT: [(f64, f64); 12] = [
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

/// Published reference points on report-derived targets (Kaggle discussion 733517 / 735154).
const REF_SERIES_COMPOSITION_RANDOM: f64 = 0.5954;
const REF_DICOM_HEADERS_GROUPED: f64 = 0.5981;
const REF_DICOM_HEADERS_RANDOM: f64 = 0.6516;
const REF_DINOV2S_RANDOM: f64 = 0.7931;
/// Our 2026-08-14 full-corpus run, site-grouped, pooled-raw estimator.
const OUR_INCUMBENT: f64 = 0.6082;

const RIDGE: f64 = 1.0;
const CONE_MODES: usize = 32;
/// The ladder REG-3 is actually read off: cut `r` where the cone stops rising.
const CONE_LADDER: [usize; 5] = [1, 4, 8, 16, 32];
const CONE_ITERS: usize = 40;

// ── folds ─────────────────────────────────────────────────────────────────────────────────────

/// Deterministic splitter: no `rand` dependency, and the same folds on every run and machine.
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

/// K folds that ignore site — comparable to every published number, and optimistic by exactly the
/// amount of site memorisation the model has learned.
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

/// K folds in which no site straddles the train/test boundary. Sites are assigned to the currently
/// smallest fold, largest site first, so the folds stay balanced without ever splitting a site.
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

// ── the arm: one design matrix, both fold schemes, all three estimators ───────────────────────

struct Arm {
    name: &'static str,
    width: usize,
    /// Per-label CV result, indexed by target.
    per_label: Vec<CvAuc>,
    /// Macro over labels that were measurable, per estimator.
    macro_per_fold: f64,
    macro_pooled_raw: f64,
    macro_pooled_rank: f64,
    secs: f64,
}

fn score_arm(
    name: &'static str,
    x: &[f64],
    width: usize,
    labels: &[Vec<i8>],
    folds: &[Vec<usize>],
) -> Arm {
    let t0 = Instant::now();
    let n = labels.len();
    let mut per_label: Vec<Vec<(Vec<f64>, Vec<u8>)>> = (0..12).map(|_| Vec::new()).collect();

    for held in folds {
        let te: Vec<usize> = held.clone();
        let tr: Vec<usize> = (0..n).filter(|i| !te.contains(i)).collect();
        if tr.len() < 2 || te.is_empty() {
            continue;
        }
        // z-score on the training rows only — the test fold never touches the statistics.
        let mut mean = vec![0.0f64; width];
        let mut var = vec![0.0f64; width];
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
                var[f] += d * d;
            }
        }
        for v in &mut var {
            *v = (*v / tr.len() as f64).sqrt() + 1e-9;
        }
        let row = |i: usize| -> Vec<f32> {
            (0..width)
                .map(|f| ((x[i * width + f] - mean[f]) / var[f]) as f32)
                .collect()
        };

        // ONE Gram, TWELVE outputs. The design matrix is identical for all 12 labels — only the
        // targets differ — so folding a separate `FoldTrainer` per label rebuilds the same XᵀX
        // twelve times and Cholesky-solves it twelve times. That is the "redid O(n) work N times"
        // failure, and at width 3,600 it is the difference between seconds and minutes.
        //
        // Masking: a label is `-1` (uncertain / not-mentioned / absent) on some rows. Those rows
        // are imputed to the **training-fold base rate** for that label, which is the neutral
        // element of the centred cross-moment XᵀY — the row contributes to XᵀX (it is a real
        // knee, and its features are real) but pushes that label's fit neither positive nor
        // negative. Scoring still excludes masked rows, so no imputed value is ever evaluated.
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

        // One forward pass per test row yields all 12 scores.
        let mut scored: Vec<(Vec<f64>, Vec<u8>)> =
            (0..12).map(|_| (Vec::new(), Vec::new())).collect();
        for &i in &te {
            let p = head.predict(&row(i), 1);
            for k in 0..12 {
                if labels[i][k] >= 0 {
                    scored[k].0.push(p[k]);
                    scored[k].1.push(labels[i][k] as u8);
                }
            }
        }
        for (k, s) in scored.into_iter().enumerate() {
            // A fold that saw only one class in training fit nothing; drop it rather than
            // report a degenerate ranking as a measurement.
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
        macro_pooled_raw: macro_of(|c| c.pooled_raw),
        macro_pooled_rank: macro_of(|c| c.pooled_rank),
        per_label: results,
        secs: t0.elapsed().as_secs_f64(),
    }
}

/// `REG-3` — the cone fraction of the lift's own feature covariance, before any ridge.
///
/// `cone = Σ_{k≤r} λ_k² / ‖C‖²_F` on `C = XᵀX / n`. `1 − cone` is the share of the feature
/// energy no rank-`r` read can reach: a located boundary, and a number rather than a shrug.
fn cone_of(x: &[f64], width: usize, n: usize) -> Vec<(usize, f64)> {
    // Z-score the columns first. The cone is a statement about the *shape* of the spectrum, and
    // on a raw covariance one high-variance feature dominates ‖C‖_F, so Σλ²/‖C‖²_F saturates at
    // 1.0 for every input and the diagnostic silently stops diagnosing. On the correlation matrix
    // every feature contributes equally to the trace, so the cone measures what it claims to:
    // how much of the feature energy a rank-r read can reach.
    let mut mean = vec![0.0f64; width];
    let mut sd = vec![0.0f64; width];
    for i in 0..n {
        for f in 0..width {
            mean[f] += x[i * width + f];
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }
    for i in 0..n {
        for f in 0..width {
            let d = x[i * width + f] - mean[f];
            sd[f] += d * d;
        }
    }
    for v in &mut sd {
        *v = (*v / n as f64).sqrt();
    }
    // A constant column carries no information; zero it rather than divide by ~0 and manufacture
    // a spurious mode out of float noise.
    let live: Vec<usize> = (0..width).filter(|&f| sd[f] > 1e-9).collect();
    if live.is_empty() {
        return Vec::new();
    }
    let p = live.len();
    let mut c = vec![0.0f64; p * p];
    let mut z = vec![0.0f64; p];
    for i in 0..n {
        for (a, &f) in live.iter().enumerate() {
            z[a] = (x[i * width + f] - mean[f]) / sd[f];
        }
        for a in 0..p {
            let za = z[a];
            for b in 0..p {
                c[a * p + b] += za * z[b];
            }
        }
    }
    let inv = 1.0 / n as f64;
    let mut coupling = Coupling::new(p);
    for a in 0..p {
        for b in 0..p {
            let v = c[a * p + b] * inv;
            if v != 0.0 {
                coupling.fold(a as u32, b as u32, v);
            }
        }
    }
    let modes = coupling.top_modes(CONE_MODES.min(p), CONE_ITERS);
    // The cone at each r on the ladder. A single number at r=32 saturates — λ² weighting puts
    // almost all Frobenius energy in the leading modes — so the readable diagnostic is the curve:
    // where it stops rising is where capacity stops paying (`AGENTS.md`: "cut r where the cone
    // stops rising"). Reported at 6 dp because the interesting differences are in the 4th.
    CONE_LADDER
        .iter()
        .map(|&r| {
            let k = r.min(modes.len());
            (
                r,
                if k == 0 {
                    f64::NAN
                } else {
                    coupling.cone_fraction(&modes[..k])
                },
            )
        })
        .collect()
}

// ── synthetic corpus (wiring test only — every number it produces is SYNTHETIC) ───────────────

fn synthetic(n_sites: usize, per_site: usize, hw: usize) -> SliceCache {
    let mut rng = Lcg(4407);
    let mut studies = Vec::new();
    for site in 0..n_sites {
        // Per-site texture offset: the memorisation confounder the grouped scheme must expose.
        let site_bias = (rng.next() % 40) as u8;
        for _ in 0..per_site {
            let mut labels = vec![0i8; 12];
            // Plant a real signal: label k fires when the study's bright fraction is high.
            let brightness = (rng.next() % 200) as u8;
            for (k, l) in labels.iter_mut().enumerate() {
                let thresh = 60 + (k as u64 * 9) % 90;
                *l = i8::from(u64::from(brightness) > thresh);
                if rng.next() % 7 == 0 {
                    *l = -1; // masked: uncertain / not-mentioned
                }
            }
            let mut slices = Vec::new();
            for plane in 0..3u8 {
                for z in 0..3u8 {
                    let px: Vec<u8> = (0..hw * hw)
                        .map(|i| {
                            // posterior third carries the signal; elsewhere is site texture
                            let y = i / hw;
                            if y * 3 / hw == 2 {
                                brightness.saturating_add(site_bias / 4)
                            } else {
                                site_bias.wrapping_add((i % 31) as u8)
                            }
                        })
                        .collect();
                    slices.push(CachedSlice {
                        plane,
                        fluid: plane != 0,
                        fatsup: plane == 2,
                        z,
                        px,
                    });
                }
            }
            studies.push(CachedStudy {
                site: site as u32,
                labels,
                // Vary the protocol per site so the reservoir is a real baseline rather than a
                // constant column: this is the site-fingerprint channel the metadata probe found
                // (0.5954 from series composition alone, discussion 733517).
                series: vec![
                    SeriesMeta {
                        fluid: true,
                        fatsup: true,
                        plane: 0,
                        slices: 3 + site % 3,
                    },
                    SeriesMeta {
                        fluid: true,
                        fatsup: false,
                        plane: 1,
                        slices: 3 + (site + 1) % 4,
                    },
                    SeriesMeta {
                        fluid: false,
                        fatsup: false,
                        plane: 2,
                        slices: 3 + usize::from(brightness > 100),
                    },
                ],
                slices,
            });
        }
    }
    SliceCache {
        hw,
        vocab: LabelVocab::rsna(),
        studies,
    }
}

// ── report ────────────────────────────────────────────────────────────────────────────────────

fn report(scheme: &str, arms: &[Arm], synthetic: bool) {
    println!("\n### {scheme}");
    println!("\n| arm | dims | macro (per-fold) | macro (pooled rank) | macro (pooled raw — incumbent) | secs |");
    println!("|---|---:|---:|---:|---:|---:|");
    for a in arms {
        println!(
            "| {:<26} | {:>5} | {:.4} | {:.4} | {:.4} | {:.2} |",
            a.name, a.width, a.macro_per_fold, a.macro_pooled_rank, a.macro_pooled_raw, a.secs
        );
    }
    if let Some(best) = arms.last() {
        println!(
            "\n| label | per-fold | pooled rank | band (expert) | band (report scale, κ={KAPPA_EMPIRICAL}) | verdict | folds | n |"
        );
        println!("|---|---:|---:|---|---|---|---:|---:|");
        for (k, c) in best.per_label.iter().enumerate() {
            let (lo_e, hi_e) = BANDS_EXPERT[k];
            let (lo, hi) = (
                to_report_scale(lo_e, KAPPA_EMPIRICAL),
                to_report_scale(hi_e, KAPPA_EMPIRICAL),
            );
            let v = c.per_fold_mean;
            let verdict = if v.is_nan() {
                "NO-DATA"
            } else if v < lo {
                "BELOW"
            } else if v > hi {
                "ABOVE"
            } else {
                "IN-BAND"
            };
            println!(
                "| {:<16} | {:.4} | {:.4} | {lo_e:.2}–{hi_e:.2} | {lo:.2}–{hi:.2} | {verdict:<7} | {} | {} |",
                TARGETS[k], v, c.pooled_rank, c.folds_used, c.n
            );
        }
    }
    if synthetic {
        println!("\n**SYNTHETIC** — wiring test only. Not a result (`VERF-6`).");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cache_path = args
        .iter()
        .find_map(|a| a.strip_prefix("--cache="))
        .map(str::to_string);
    let train_csv: String = args
        .iter()
        .find_map(|a| a.strip_prefix("--train="))
        .unwrap_or("")
        .to_string();
    let k: usize = args
        .iter()
        .find_map(|a| a.strip_prefix("--folds="))
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let with_z = args.iter().any(|a| a == "--with-z");

    // Real corpora are read through an mmap and never materialised: `map_cache` maps the file
    // once and `CacheView` borrows every pixel block out of it, so RSS tracks the working set
    // rather than the corpus. `SliceCache::decode` (one `Vec<u8>` per slice) is kept only for the
    // synthetic wiring path, where the corpus is a few MiB by construction.
    let t_load = Instant::now();
    let mapped: Option<CacheView<'static>> = match &cache_path {
        Some(p) => {
            let bytes = map_cache(p).unwrap_or_else(|e| panic!("map {p}: {e}"));
            Some(CacheView::open(bytes).unwrap_or_else(|e| panic!("open {p}: {e}")))
        }
        None => None,
    };
    let synth = if mapped.is_none() {
        Some(synthetic(8, 24, 32))
    } else {
        None
    };
    let is_synth = synth.is_some();
    let load_s = t_load.elapsed().as_secs_f64();

    // One accessor over both sources, so nothing below cares which it got.
    let n_studies = mapped
        .as_ref()
        .map_or_else(|| synth.as_ref().unwrap().studies.len(), CacheView::len);
    let hw = mapped
        .as_ref()
        .map_or_else(|| synth.as_ref().unwrap().hw, CacheView::hw);
    let n_slices: usize = match (&mapped, &synth) {
        (Some(v), _) => (0..v.len())
            .map(|i| v.study(i).map_or(0, |s| s.slices()))
            .sum(),
        (_, Some(c)) => c.slices(),
        _ => 0,
    };
    // Labels. The cache builder does not read `train.csv`, so a mapped cache carries
    // `labels: [-1; 12]` — every row masked, every AUC NaN. Join them here from the reports,
    // keyed by the `.uids` sidecar the builder writes in cache-row order. Without this the ruler
    // prints a table of NaN that still *looks* like a result, which is the failure mode this
    // whole file exists to stop.
    let mut labels: Vec<Vec<i8>> = match (&mapped, &synth) {
        (Some(v), _) => (0..v.len()).map(|i| v.study(i).unwrap().labels).collect(),
        (_, Some(c)) => c.studies.iter().map(|s| s.labels.clone()).collect(),
        _ => Vec::new(),
    };
    if let (Some(cp), true) = (&cache_path, !train_csv.is_empty()) {
        let uid_path = format!("{cp}.uids");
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
        let mut joined = 0usize;
        for r in rows.iter().skip(1) {
            if r.len() <= c_rep {
                continue;
            }
            let Some(&i) = idx.get(&r[c_uid]) else {
                continue;
            };
            joined += 1;
            for lr in extract(&r[c_rep]) {
                let k = lr.label as usize;
                if k < 12 {
                    labels[i as usize][k] = match lr.state {
                        State::Positive => 1,
                        State::Negative => 0,
                        _ => -1, // uncertain / not-mentioned stay MASKED, never projected to 0
                    };
                }
            }
        }
        let scored: usize = labels.iter().filter(|l| l.iter().any(|&v| v >= 0)).count();
        println!(
            "labels: joined {joined}/{} rows from reports; {scored} studies have >=1 usable label",
            uids.len()
        );
        assert!(
            scored > 0,
            "no labels joined — the uid sidecar and train.csv do not match"
        );
    }
    let sites: Vec<u32> = match (&mapped, &synth) {
        (Some(v), _) => (0..v.len()).map(|i| v.study(i).unwrap().site).collect(),
        (_, Some(c)) => c.studies.iter().map(|s| s.site).collect(),
        _ => Vec::new(),
    };
    // The design matrices. On the mapped path each study's pixels are folded straight out of the
    // mapping and never copied, so peak RSS is one route table plus the feature row.
    let reservoir_matrix = || -> Vec<f64> {
        match (&mapped, &synth) {
            (Some(v), _) => (0..v.len())
                .flat_map(|i| series_composition_features(&v.study(i).unwrap().series))
                .collect(),
            (_, Some(c)) => c.reservoir_matrix(),
            _ => Vec::new(),
        }
    };
    let lift_matrix = |r: &Routes| -> Vec<f64> {
        match (&mapped, &synth) {
            (Some(v), _) => (0..v.len())
                .flat_map(|i| study_features(&v.fold_study(i, r), r))
                .collect(),
            (_, Some(c)) => c.lift_matrix(r),
            _ => Vec::new(),
        }
    };

    println!("# rsna_ruler");
    println!(
        "\ncorpus: {} studies · {} slices · {}×{} px · {} sites · load {:.2}s{}",
        n_studies,
        n_slices,
        hw,
        hw,
        {
            let mut s = sites.clone();
            s.sort_unstable();
            s.dedup();
            s.len()
        },
        load_s,
        if is_synth { " (SYNTHETIC)" } else { "" }
    );
    println!(
        "\ncache: {} MiB decoded once; the 2026-08-14 run paid 4103.8s of decode per experiment.",
        mapped.as_ref().map_or_else(
            || synth.as_ref().unwrap().encoded_len() / (1024 * 1024),
            |_| std::fs::metadata(cache_path.as_ref().unwrap()).map_or(0, |m| m.len() as usize)
                / (1024 * 1024),
        )
    );

    let n = labels.len();

    // ── build the three design matrices, timed (REG-1: the speed column) ──
    let t = Instant::now();
    let x_res = reservoir_matrix();
    let res_s = t.elapsed().as_secs_f64();

    let r_flat = Routes::flat();
    let t = Instant::now();
    let x_flat = lift_matrix(&r_flat);
    let flat_s = t.elapsed().as_secs_f64();

    // The +z arm is opt-in. At 3,600 features it is p ≫ n on anything smaller than the full
    // corpus, and a ridge there measures the regulariser rather than the lift. `REG-3` is the
    // rule: raise capacity where the cone says there is signal, not by default.
    let r_z = Routes::default();
    let (x_z, z_s) = if with_z {
        let t = Instant::now();
        let m = lift_matrix(&r_z);
        (m, t.elapsed().as_secs_f64())
    } else {
        (Vec::new(), 0.0)
    };

    println!(
        "\nlift: reservoir {} dims in {res_s:.2}s · routed-flat {} dims in {flat_s:.2}s{}",
        RESERVOIR_WIDTH,
        r_flat.width(),
        if with_z {
            format!(" · routed-z {} dims in {z_s:.2}s", r_z.width())
        } else {
            format!(" · routed-z ({} dims) skipped — pass --with-z", r_z.width())
        }
    );

    // ── REG-3: the cone, before any ridge ──
    let cone_res = cone_of(&x_res, RESERVOIR_WIDTH, n);
    let cone_flat = cone_of(&x_flat, r_flat.width(), n);
    println!("\n# REG-3 cone (correlation matrix; cut r where the curve stops rising)\n");
    println!(
        "| arm | {} |",
        CONE_LADDER
            .iter()
            .map(|r| format!("r={r}"))
            .collect::<Vec<_>>()
            .join(" | ")
    );
    println!("|---|{}", "---:|".repeat(CONE_LADDER.len()));
    for (nm, cur) in [
        ("reservoir", &cone_res),
        ("routed moments (flat)", &cone_flat),
    ] {
        let cells: Vec<String> = cur.iter().map(|(_, v)| format!("{v:.6}")).collect();
        println!("| {nm} | {} |", cells.join(" | "));
    }
    println!(
        "\n#   1−cone(r) is the share of feature energy no rank-r read can reach — a located\n\
         #   boundary, not a shrug. A routed curve that does not rise above the reservoir's means\n\
         #   the routes add no structure: stop and report (REG-3)."
    );

    for (scheme, folds) in [
        (
            "Random K-fold (comparable to published numbers; optimistic by site memorisation)",
            random_folds(n, k),
        ),
        (
            "Site-grouped K-fold (no site straddles the split)",
            site_grouped_folds(&sites, k),
        ),
    ] {
        let mut arms = vec![
            score_arm(
                "reservoir (series comp)",
                &x_res,
                RESERVOIR_WIDTH,
                &labels,
                &folds,
            ),
            score_arm(
                "routed moments (flat)",
                &x_flat,
                r_flat.width(),
                &labels,
                &folds,
            ),
        ];
        if with_z {
            arms.push(score_arm(
                "routed moments (+z)",
                &x_z,
                r_z.width(),
                &labels,
                &folds,
            ));
        }
        report(scheme, &arms, is_synth);
    }

    println!("\n## The ruler (report-derived label scale)\n");
    println!("| reference | macro AUC | scheme | source |");
    println!("|---|---:|---|---|");
    println!("| series composition, no pixels | {REF_SERIES_COMPOSITION_RANDOM:.4} | random | discussion 733517 |");
    println!("| DICOM headers, no pixels | {REF_DICOM_HEADERS_GROUPED:.4} | scanner-grouped | discussion 733517 |");
    println!(
        "| DICOM headers, no pixels | {REF_DICOM_HEADERS_RANDOM:.4} | random | discussion 733517 |"
    );
    println!("| **our 2026-08-14 full run** | **{OUR_INCUMBENT:.4}** | site-grouped, pooled-raw | vision-full-20260814.log |");
    println!("| DINOv2-S 2.5D | {REF_DINOV2S_RANDOM:.4} | random 3-fold | discussion 735154 |");
    println!(
        "| top public LB 0.9460, back-converted | {:.4} | expert labels → report scale | κ={KAPPA_EMPIRICAL} |",
        to_report_scale(0.946, KAPPA_EMPIRICAL)
    );
    println!(
        "\nκ = {KAPPA_EMPIRICAL} (empirical anchor); κ = {KAPPA_FLOOR:.4} is the closed-form floor from the\n\
         240-decision gold audit (discussion 733826). Our harness cannot print a number above ≈{:.2}\n\
         no matter how good the model is — that is the ceiling, not a target.",
        to_report_scale(0.946, KAPPA_FLOOR)
    );
}
