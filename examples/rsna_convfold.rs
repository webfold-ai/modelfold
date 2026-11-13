//! `rsna_convfold` — train the convolutional fold on RSNA knee and score it on the same ruler.
//!
//! ## What is being trained, and why it is not the previous thing
//!
//! The routed-moment lift is saturated, and the reason is structural: four moments of a region's
//! intensity histogram are **invariant to every rearrangement of the pixels inside that region**,
//! including the rearrangement that tears a ligament. No resolution and no basis fixes that —
//! measured 2026-08-16, transfer bases and 224px both landed inside one null band.
//!
//! [`convfold`](modelfold::medical::convfold) is the smallest encoder that is *not* invariant to
//! rearrangement: standardise an 8×8 tile, hit it with a fixed random basis and a bounded
//! nonlinearity, pool the responses into `plane × region` with a commutative monoid. Structure
//! inside the tile survives; brightness does not (the standardisation divides it out). So it is
//! complementary to the moment lift by construction, and the two concatenate.
//!
//! No gradient anywhere (`SEED-2`): the basis is random and fixed, the readout is one Cholesky.
//!
//! ## The four properties, measured rather than claimed
//!
//! * **O(1) per patch** — one tile costs `dim × 64` MACs and one monoid `add`, independent of
//!   everything already folded. The run prints the achieved tiles/s.
//! * **Flat RAM** — the per-study accumulator is a fixed `routes × (2·dim + 1)` floats. The run
//!   prints its byte size next to the corpus's min and max slice count, so "a 12-slice study and a
//!   400-slice study cost the same" is a printed fact.
//! * **Streaming** — pixels are read through the mmap and never materialised; studies are folded
//!   in parallel and merged. `Pool::merge` and `FoldTrainer::merge` are the same associative law at
//!   two levels.
//! * **Arbitrary context length** — nothing is indexed by position-in-stack or bounded by a window.
//!
//! ## The controls
//!
//! `REG-4` is the reservoir. The bar that matters here is the **moment lift itself** — a new
//! encoder that does not beat the old one is not an encoder, it is a slower one. And because this
//! design matrix is `p > n` (7,710 features, 4,407 studies, 2,655 labelled), a **label-permutation
//! null** is run: the same features, the study↔label correspondence destroyed. Ridge at `p > n`
//! can manufacture apparent skill, and the permutation null is the thing that says how much.
//!
//! ## Run
//!
//! ```text
//! cargo run -p modelfold --release --example rsna_convfold -- \
//!   --cache=$HOME/rsna-out/slices224.knee --train=$HOME/rsna-out/train.csv --dim=128
//! ```

use std::time::Instant;

use apeiron::map::hashtrinity::Table;
use rayon::prelude::*;

use modelfold::foldtrain::{dual_ridge_predict, FoldTrainer};
use modelfold::medical::convfold::{ConvFold, ConvRoutes, FEATS_PER_UNIT};
use modelfold::medical::knee::{cv_auc, map_cache, study_features, CacheView, CvAuc, Routes};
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
/// The three the moment lift is below band on — the reason this encoder exists.
const FINE: [usize; 3] = [0, 1, 2];

/// Bars from the 2026-08-16 runs, per-fold-mean estimator, same harness, same folds.
const BAR_MOMENTS_RANDOM: f64 = 0.7572;
const BAR_MOMENTS_GROUPED: f64 = 0.6993;
const BAR_RESERVOIR_RANDOM: f64 = 0.6988;
const BAR_RESERVOIR_GROUPED: f64 = 0.6547;
/// Site-grouped ACL / MCL / Medial Meniscus under the moment lift.
const BAR_FINE: [f64; 3] = [0.6833, 0.6706, 0.6593];

const RIDGE: f64 = 1.0;
const N_PERM: usize = 3;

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

// ── scoring ───────────────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
struct Arm {
    name: String,
    width: usize,
    per_label: Vec<CvAuc>,
    macro_per_fold: f64,
    macro_pooled_rank: f64,
    secs: f64,
}

/// One Gram, twelve outputs, per fold. Masked labels are imputed to the training-fold base rate —
/// the neutral element of the centred `XᵀY` — and are never scored.
/// Score SEVERAL label sets against ONE design matrix, sharing the factorisation.
///
/// WHY SHARED. The three permutation-null arms use the *same* features as the real arm — only the
/// study↔label correspondence differs. Scoring them separately rebuilds the identical Gram and
/// re-runs the identical Cholesky four times, and that factorisation is the dominant cost of the
/// whole run. `solve_spd` already takes a column-block of right-hand sides, so stacking the label
/// sets into one `[n, sets × 12]` target block gets all four arms out of one factorisation.
fn score_arms(
    names: &[String],
    x: &[f32],
    width: usize,
    label_sets: &[&[Vec<i8>]],
    folds: &[Vec<usize>],
) -> Vec<Arm> {
    let t0 = Instant::now();
    let sets = label_sets.len();
    let out = sets * 12;
    let labels = label_sets[0];
    let n = labels.len();
    let mut per_label: Vec<Vec<Vec<(Vec<f64>, Vec<u8>)>>> = (0..sets)
        .map(|_| (0..12).map(|_| Vec::new()).collect())
        .collect();

    for held in folds {
        let mut in_test = vec![false; n];
        for &i in held {
            in_test[i] = true;
        }
        let tr: Vec<usize> = (0..n).filter(|&i| !in_test[i]).collect();
        if tr.len() < 2 || held.is_empty() {
            continue;
        }
        // z-score on training rows only; the test fold never touches the statistics.
        let (mut mean, mut sd) = (vec![0.0f64; width], vec![0.0f64; width]);
        for &i in &tr {
            for f in 0..width {
                mean[f] += f64::from(x[i * width + f]);
            }
        }
        for m in &mut mean {
            *m /= tr.len() as f64;
        }
        for &i in &tr {
            for f in 0..width {
                let d = f64::from(x[i * width + f]) - mean[f];
                sd[f] += d * d;
            }
        }
        for s in &mut sd {
            *s = (*s / tr.len() as f64).sqrt();
            if *s < 1e-9 {
                *s = 1.0;
            }
        }
        let row = |i: usize| -> Vec<f32> {
            (0..width)
                .map(|f| ((f64::from(x[i * width + f]) - mean[f]) / sd[f]) as f32)
                .collect()
        };

        // One imputation base rate per (label set, label), from the training fold only.
        let mut base = vec![0.0f32; out];
        for (si, ls) in label_sets.iter().enumerate() {
            for k in 0..12 {
                let obs: Vec<f32> = tr
                    .iter()
                    .filter(|&&i| ls[i][k] >= 0)
                    .map(|&i| f32::from(ls[i][k]))
                    .collect();
                base[si * 12 + k] = if obs.is_empty() {
                    0.5
                } else {
                    obs.iter().sum::<f32>() / obs.len() as f32
                };
            }
        }
        let mut ys: Vec<f32> = Vec::with_capacity(tr.len() * out);
        for &i in &tr {
            for (si, ls) in label_sets.iter().enumerate() {
                for k in 0..12 {
                    ys.push(if ls[i][k] >= 0 {
                        f32::from(ls[i][k])
                    } else {
                        base[si * 12 + k]
                    });
                }
            }
        }

        // Two exact routes to the same ridge solution; take whichever is cheaper.
        //
        // The primal Cholesky is O(width³) and SERIAL — measured at 137% CPU on an 8-core box,
        // one core solving while seven idle. This encoder is deliberately wide (p > n), which is
        // precisely where the representer identity makes the dual O(n³) instead, on a parallel
        // GEMM. `dual_ridge_predict` is pinned to `FoldTrainer` by test, so this is a speed
        // choice and never a model choice.
        let preds: Vec<f64> = if width > tr.len() {
            let xtr: Vec<f32> = tr.iter().flat_map(|&i| row(i)).collect();
            let xte: Vec<f32> = held.iter().flat_map(|&i| row(i)).collect();
            dual_ridge_predict(&xtr, tr.len(), &xte, held.len(), width, &ys, out, RIDGE)
        } else {
            let mut ft = FoldTrainer::new(width, out, RIDGE, true);
            // Fold in blocks so the staged `xs` stays bounded no matter how many training rows
            // there are — the same flat-RAM discipline the encoder uses, one level up.
            const BLOCK: usize = 256;
            for (b, chunk) in tr.chunks(BLOCK).enumerate() {
                let xs: Vec<f32> = chunk.iter().flat_map(|&i| row(i)).collect();
                let yb = &ys[b * BLOCK * out..b * BLOCK * out + chunk.len() * out];
                ft.fold(&xs, yb, chunk.len());
            }
            let head = ft.solve(None);
            let xte: Vec<f32> = held.iter().flat_map(|&i| row(i)).collect();
            head.predict(&xte, held.len())
        };

        for (si, ls) in label_sets.iter().enumerate() {
            let mut scored: Vec<(Vec<f64>, Vec<u8>)> =
                (0..12).map(|_| (Vec::new(), Vec::new())).collect();
            for (r, &i) in held.iter().enumerate() {
                for k in 0..12 {
                    if ls[i][k] >= 0 {
                        scored[k].0.push(preds[r * out + si * 12 + k]);
                        scored[k].1.push(ls[i][k] as u8);
                    }
                }
            }
            for (k, sc) in scored.into_iter().enumerate() {
                let tr_pos = tr.iter().filter(|&&i| ls[i][k] == 1).count();
                let tr_neg = tr.iter().filter(|&&i| ls[i][k] == 0).count();
                if tr_pos > 0 && tr_neg > 0 && !sc.1.is_empty() {
                    per_label[si][k].push(sc);
                }
            }
        }
    }

    let each = t0.elapsed().as_secs_f64() / sets as f64;
    per_label
        .into_iter()
        .enumerate()
        .map(|(si, pl)| {
            let results: Vec<CvAuc> = pl.iter().map(|f| cv_auc(f)).collect();
            let macro_of = |pick: fn(&CvAuc) -> f64| -> f64 {
                let v: Vec<f64> = results.iter().map(pick).filter(|x| !x.is_nan()).collect();
                if v.is_empty() {
                    f64::NAN
                } else {
                    v.iter().sum::<f64>() / v.len() as f64
                }
            };
            Arm {
                name: names[si].clone(),
                width,
                macro_per_fold: macro_of(|c| c.per_fold_mean),
                macro_pooled_rank: macro_of(|c| c.pooled_rank),
                per_label: results,
                secs: each,
            }
        })
        .collect()
}

fn concat(a: &[f32], wa: usize, b: &[f32], wb: usize, n: usize) -> Vec<f32> {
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

/// Peak RSS in MiB, straight off the kernel — the flat-RAM claim measured, not asserted.
fn peak_rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| {
                l.split_whitespace()
                    .nth(1)
                    .and_then(|v| v.parse::<f64>().ok())
            })
        })
        .map_or(f64::NAN, |kb| kb / 1024.0)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |k: &str, d: &str| -> String {
        args.iter()
            .find_map(|a| a.strip_prefix(k))
            .unwrap_or(d)
            .to_string()
    };
    let cache_path = arg("--cache=", "");
    let train_csv = arg("--train=", "");
    let dim: usize = arg("--dim=", "128").parse().expect("--dim");
    let zb: usize = arg("--z=", "1").parse().expect("--z");
    let k: usize = arg("--folds=", "5").parse().expect("--folds");
    let limit: usize = arg("--limit=", "0").parse().expect("--limit");
    assert!(!cache_path.is_empty(), "--cache= is required");

    println!("# rsna_convfold\n");

    let v =
        CacheView::open(map_cache(&cache_path).unwrap_or_else(|e| panic!("map {cache_path}: {e}")))
            .unwrap_or_else(|e| panic!("open {cache_path}: {e}"));
    let n = if limit == 0 {
        v.len()
    } else {
        limit.min(v.len())
    };
    let hw = v.hw();

    let cf = ConvFold::new(dim, ConvRoutes::with_z(zb), 0xC0FF_EE);
    let w_conv = cf.width();
    let r = Routes::flat();
    let w_mom = r.width();

    // ── the encode: one streaming pass, parallel over studies, flat RAM per study ──
    let t = Instant::now();
    let rows: Vec<(Vec<f32>, Vec<f32>, u32, usize)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let st = v.study(i).expect("study in range");
            let mut pool = cf.pool();
            for s in 0..st.slices() {
                let (plane, _, _, zbk, px) = st.slice(s);
                cf.add_slice(&mut pool, px, hw, (plane as usize).min(2), zbk as usize);
            }
            let conv: Vec<f32> = pool.features().iter().map(|x| *x as f32).collect();
            let mom: Vec<f32> = study_features(&v.fold_study(i, &r), &r)
                .iter()
                .map(|x| *x as f32)
                .collect();
            (conv, mom, st.site, st.slices())
        })
        .collect();
    let encode_s = t.elapsed().as_secs_f64();

    let mut x_conv: Vec<f32> = Vec::with_capacity(n * w_conv);
    let mut x_mom: Vec<f32> = Vec::with_capacity(n * w_mom);
    let mut sites: Vec<u32> = Vec::with_capacity(n);
    let (mut min_sl, mut max_sl, mut tot_sl) = (usize::MAX, 0usize, 0usize);
    for (c, m, s, sl) in rows {
        x_conv.extend_from_slice(&c);
        x_mom.extend_from_slice(&m);
        sites.push(s);
        min_sl = min_sl.min(sl);
        max_sl = max_sl.max(sl);
        tot_sl += sl;
    }
    let tiles = tot_sl * (hw / 8) * (hw / 8);
    let acc_bytes = ConvRoutes::with_z(zb).len() * (dim * FEATS_PER_UNIT + 1) * 4;

    println!("| property | measured |");
    println!("|---|---:|");
    println!("| studies | {n} |");
    println!("| slices | {tot_sl} |");
    println!("| slices per study (min … max) | {min_sl} … {max_sl} |");
    println!("| tiles encoded | {tiles} |");
    println!("| encode wall | {encode_s:.1}s |");
    println!("| tiles/s | {:.3e} |", tiles as f64 / encode_s);
    println!("| **per-study accumulator** | **{acc_bytes} bytes, constant** |");
    println!(
        "| convfold width | {w_conv} (dim {dim}, {} routes, z={zb}) |",
        ConvRoutes::with_z(zb).len()
    );
    println!("| moment width | {w_mom} |");
    println!("| peak RSS so far | {:.0} MiB |", peak_rss_mib());
    println!(
        "\nThe accumulator is {acc_bytes} bytes whether a study has {min_sl} slices or {max_sl} —\n\
         a {:.0}x range in context length at ZERO change in RAM. That is the arbitrary-context claim.\n",
        max_sl as f64 / min_sl.max(1) as f64
    );

    // ── labels ──
    let mut labels: Vec<Vec<i8>> = (0..n).map(|i| v.study(i).unwrap().labels).collect();
    if !train_csv.is_empty() {
        let uid_path = format!("{cache_path}.uids");
        let uids: Vec<String> = std::fs::read_to_string(&uid_path)
            .unwrap_or_else(|e| panic!("read {uid_path}: {e}"))
            .lines()
            .map(str::to_string)
            .collect();
        assert!(uids.len() >= n, "{uid_path} has fewer rows than the cache");
        let mut idx: Table<String, i64> = Table::with_capacity(n);
        for (i, u) in uids.iter().take(n).enumerate() {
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
                        _ => -1,
                    };
                }
            }
        }
    }
    let usable = labels.iter().filter(|l| l.iter().any(|&x| x >= 0)).count();
    println!("labels: {usable} of {n} studies have >=1 usable label (the effective n)");
    assert!(usable > 0, "no labels joined");

    let x_both = concat(&x_mom, w_mom, &x_conv, w_conv, n);
    let w_both = w_mom + w_conv;

    // Label-permutation null: same features, correspondence destroyed. At p > n this is the only
    // control that can distinguish skill from a ridge fitting noise it has enough capacity to fit.
    let perms: Vec<Vec<Vec<i8>>> = (0..N_PERM)
        .map(|p| {
            let mut order: Vec<usize> = (0..n).collect();
            let mut rng = Lcg(0xBEEF_0000 + p as u64);
            for i in (1..n).rev() {
                let j = (rng.next() % (i as u64 + 1)) as usize;
                order.swap(i, j);
            }
            order.iter().map(|&j| labels[j].clone()).collect()
        })
        .collect();

    for (scheme, folds, bar, res_bar) in [
        (
            "Random K-fold",
            random_folds(n, k),
            BAR_MOMENTS_RANDOM,
            BAR_RESERVOIR_RANDOM,
        ),
        (
            "Site-grouped K-fold",
            site_grouped_folds(&sites, k),
            BAR_MOMENTS_GROUPED,
            BAR_RESERVOIR_GROUPED,
        ),
    ] {
        let mut arms = score_arms(
            &["routed moments (flat)".to_string()],
            &x_mom,
            w_mom,
            &[&labels],
            &folds,
        );
        arms.extend(score_arms(
            &["moments + convfold".to_string()],
            &x_both,
            w_both,
            &[&labels],
            &folds,
        ));
        // The real convfold arm and its three permutation nulls share one factorisation.
        let mut conv_names = vec!["convfold".to_string()];
        let mut conv_sets: Vec<&[Vec<i8>]> = vec![&labels];
        for (p, pl) in perms.iter().enumerate() {
            conv_names.push(format!("convfold, labels permuted #{p}"));
            conv_sets.push(pl);
        }
        let conv_arms = score_arms(&conv_names, &x_conv, w_conv, &conv_sets, &folds);
        arms.insert(1, conv_arms[0].clone());
        arms.extend(conv_arms.into_iter().skip(1));

        println!("\n### {scheme}\n");
        println!(
            "| arm | dims | macro (per-fold) | macro (pooled rank) | ACL | MCL | Med.Men | secs |"
        );
        println!("|---|---:|---:|---:|---:|---:|---:|---:|");
        for a in &arms {
            let f: Vec<String> = FINE
                .iter()
                .map(|&i| format!("{:.4}", a.per_label[i].per_fold_mean))
                .collect();
            println!(
                "| {:<32} | {:>5} | {:.4} | {:.4} | {} | {} | {} | {:.1} |",
                a.name, a.width, a.macro_per_fold, a.macro_pooled_rank, f[0], f[1], f[2], a.secs
            );
        }
        let nulls: Vec<f64> = arms[3..].iter().map(|a| a.macro_per_fold).collect();
        let nmean = nulls.iter().sum::<f64>() / nulls.len() as f64;
        println!(
            "\npermutation null ({} draws): macro {nmean:.4} — anything at this level is ridge capacity, not skill.",
            nulls.len()
        );
        println!("bars — moment lift {bar:.4} · reservoir (no pixels) {res_bar:.4}");
        if (bar - BAR_MOMENTS_GROUPED).abs() < 1e-9 {
            println!(
                "fine-structure bars (site-grouped) — ACL {:.4} · MCL {:.4} · Med.Men {:.4}",
                BAR_FINE[0], BAR_FINE[1], BAR_FINE[2]
            );
        }
    }

    let grouped = site_grouped_folds(&sites, k);
    let best = score_arms(
        &["moments + convfold".to_string()],
        &x_both,
        w_both,
        &[&labels],
        &grouped,
    )
    .remove(0);
    println!("\n## Per label — moments + convfold, site-grouped\n");
    println!("| label | per-fold | pooled rank | folds | n |");
    println!("|---|---:|---:|---:|---:|");
    for (i, c) in best.per_label.iter().enumerate() {
        println!(
            "| {:<16} | {:.4} | {:.4} | {} | {} |",
            TARGETS[i], c.per_fold_mean, c.pooled_rank, c.folds_used, c.n
        );
    }
    println!("\npeak RSS for the whole run: {:.0} MiB", peak_rss_mib());
}
