//! hakken_tkg — time-aware multi-label relation prediction on PubTator3, scored under the
//! Hakken protocol (arXiv 2609.04494, SonyAI) so the closed-form/GBM stack can be put against it.
//!
//! Task (Hakken §4): for an unordered entity pair, predict which relation types will be FIRST
//! observed after a cut-off `C`, given only literature dated `<= C`. A pair is an evaluation pair
//! iff it gains at least one new relation type in `(C, C+H]`; label slots not newly observed are
//! negatives. Metrics are Hakken's: macro/weighted P/R/F1 at per-label thresholds, nDCG_mean over
//! k in {1,3,5,10}, and top-m macro F1 (m = 1,3,5). AUPRC is added (Hakken reports none).
//!
//! No neural encoder: pair features are graph-traversal folds over the `<= C` snapshot (history
//! counts, recency, degrees, per-entity label profiles, common-neighbour / Adamic-Adar / resource
//! allocation, per-label two-hop path counts) and the read is `modelfold::boost` (one logistic GBM
//! per label). Training is temporally disjoint from test: features at `C_train`, labels in
//! `(C_train, C_train+H]`, with `C_train + H <= C_test` — nothing from after the test cut-off.
//!
//! Input: a split directory written by `hakken_split` (cut-offs, windows and folds are fixed
//! there; this binary only subsamples the fit fold). Usage:
//!   cargo run --release --example hakken_tkg -- SPLIT_DIR [n_train=400000] [rounds=150] [seed=1] [models=gbm]
//!   models: comma list of gbm, ridge, rff/rff64, optionally suffixed `_spec`, `_coocspec`, `_mesh`, and `_fe`
//!   `_fe` selects lambda by exact linear-Gaussian variational free energy from accumulated train stats

#[path = "hakken/common.rs"]
mod common;

use common::{R, RELS};
use hashtrinity::Table;
use modelfold::boost::{apply_quantile_edges, fit_quantile_edges, train_gbm, GbmModel, Loss};
use modelfold::foldtrain::{chol_solve, cholesky};
use modelfold::{Coupling, FoldTrainer, LinearHead, RandomLayer};
use rayon::prelude::*;
use std::io::{BufRead, BufReader};
use std::time::Instant;

/// Per unordered pair: first year each relation was seen, and per-cut-off support counts.
#[derive(Clone, Copy, Default)]
struct PairRec {
    first: [u16; R],
    cnt_tr: [u16; R],
    cnt_te: [u16; R],
    /// Counts of facts <= cut-off + horizon: THiGER's validation context is `train + val`.
    cnt_full: [u16; R],
    last_tr: u16,
    last_te: u16,
    last_full: u16,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// One cut-off's snapshot: CSR adjacency with relation masks, degrees, label profiles.
struct Snapshot {
    off: Vec<u64>,
    nbr: Vec<u32>,
    mask: Vec<u16>,
    deg: Vec<u32>,
    recent: Vec<u32>,
    prof: Vec<[u32; R]>,
    /// `Â·P`: mean of the neighbours' normalised label profiles — one closed-form propagation
    /// step (the graph-closedform lift), so a never-labelled entity still carries its
    /// neighbourhood's relation prior.
    nprof: Vec<[f32; R]>,
}

fn snapshot(
    pairs: &[(u32, u32)],
    recs: &[PairRec],
    n_ent: usize,
    cut: u16,
    test: bool,
) -> Snapshot {
    let cnt = |p: &PairRec| if test { p.cnt_te } else { p.cnt_tr };
    let mut deg = vec![0u32; n_ent];
    let mut recent = vec![0u32; n_ent];
    let mut prof = vec![[0u32; R]; n_ent];
    for (&(a, b), p) in pairs.iter().zip(recs) {
        let c = cnt(p);
        if c.iter().all(|&x| x == 0) {
            continue;
        }
        let first = p
            .first
            .iter()
            .filter(|&&y| y > 0)
            .min()
            .copied()
            .unwrap_or(0);
        for e in [a, b] {
            deg[e as usize] += 1;
            if first + 3 > cut {
                recent[e as usize] += 1;
            }
            for r in 0..R {
                if c[r] > 0 {
                    prof[e as usize][r] += 1;
                }
            }
        }
    }
    let mut off = vec![0u64; n_ent + 1];
    for e in 0..n_ent {
        off[e + 1] = off[e] + u64::from(deg[e]);
    }
    let total = off[n_ent] as usize;
    let mut nbr = vec![0u32; total];
    let mut mask = vec![0u16; total];
    let mut fill = off.clone();
    for (&(a, b), p) in pairs.iter().zip(recs) {
        let c = cnt(p);
        let m = (0..R).fold(0u16, |m, r| if c[r] > 0 { m | (1 << r) } else { m });
        if m == 0 {
            continue;
        }
        for (x, y) in [(a, b), (b, a)] {
            let i = fill[x as usize] as usize;
            nbr[i] = y;
            mask[i] = m;
            fill[x as usize] += 1;
        }
    }
    // Sort each row by neighbour id so pair intersection is a binary-search probe.
    let rows: Vec<(usize, usize)> = (0..n_ent)
        .map(|e| (off[e] as usize, off[e + 1] as usize))
        .collect();
    let mut pairs_nm: Vec<(u32, u16)> = nbr.iter().copied().zip(mask.iter().copied()).collect();
    {
        let mut rest: &mut [(u32, u16)] = &mut pairs_nm;
        let mut slices: Vec<&mut [(u32, u16)]> = Vec::with_capacity(n_ent);
        let mut consumed = 0usize;
        for &(s, e) in &rows {
            debug_assert_eq!(s, consumed);
            let (head, tail) = rest.split_at_mut(e - s);
            slices.push(head);
            rest = tail;
            consumed = e;
        }
        slices
            .par_iter_mut()
            .for_each(|s| s.sort_unstable_by_key(|x| x.0));
    }
    for (i, (n, m)) in pairs_nm.into_iter().enumerate() {
        nbr[i] = n;
        mask[i] = m;
    }
    let nprof: Vec<[f32; R]> = (0..n_ent)
        .into_par_iter()
        .map(|e| {
            let (lo, hi) = (off[e] as usize, off[e + 1] as usize);
            let mut acc = [0f32; R];
            for &x in &nbr[lo..hi] {
                let d = deg[x as usize] as f32;
                for r in 0..R {
                    acc[r] += prof[x as usize][r] as f32 / d;
                }
            }
            if hi > lo {
                for v in &mut acc {
                    *v /= (hi - lo) as f32;
                }
            }
            acc
        })
        .collect();
    Snapshot {
        off,
        nbr,
        mask,
        deg,
        recent,
        prof,
        nprof,
    }
}

const NF: usize = R + 3 + 3 + 5 + 2 * R + 3 + R + 2 * R;
/// Offset of the per-label two-hop block (the rule baseline reads it).
const TWO_HOP_OFF: usize = NF - 3 * R;

/// Pair features at a cut-off — every value is a fold over the `<= cut` snapshot only.
fn features(
    s: &Snapshot,
    types: &[u8],
    a: u32,
    b: u32,
    p: &PairRec,
    cut: u16,
    test: bool,
) -> [f64; NF] {
    let mut f = [f64::NAN; NF];
    let c = if test { p.cnt_te } else { p.cnt_tr };
    let last = if test { p.last_te } else { p.last_tr };
    let mut k = 0;
    let mut nh = 0.0;
    let mut first_known = u16::MAX;
    for r in 0..R {
        f[k] = (f64::from(c[r])).ln_1p();
        k += 1;
        if c[r] > 0 {
            nh += 1.0;
            first_known = first_known.min(p.first[r]);
        }
    }
    f[k] = nh;
    f[k + 1] = if first_known == u16::MAX {
        f64::NAN
    } else {
        f64::from(cut - first_known)
    };
    f[k + 2] = if last == 0 {
        f64::NAN
    } else {
        f64::from(cut - last)
    };
    k += 3;
    let (ta, tb) = (types[a as usize], types[b as usize]);
    f[k] = f64::from(ta);
    f[k + 1] = f64::from(tb);
    f[k + 2] = f64::from(ta) * 8.0 + f64::from(tb);
    k += 3;
    let (da, db) = (s.deg[a as usize], s.deg[b as usize]);
    f[k] = f64::from(da).ln_1p();
    f[k + 1] = f64::from(db).ln_1p();
    f[k + 2] = f64::from(s.recent[a as usize]).ln_1p();
    f[k + 3] = f64::from(s.recent[b as usize]).ln_1p();
    f[k + 4] = (f64::from(da) * f64::from(db)).ln_1p();
    k += 5;
    for (e, d) in [(a, da), (b, db)] {
        for r in 0..R {
            f[k] = if d == 0 {
                f64::NAN
            } else {
                f64::from(s.prof[e as usize][r]) / f64::from(d)
            };
            k += 1;
        }
    }
    // Common neighbours: iterate the shorter row, binary-search the longer.
    let row = |e: u32| {
        let (lo, hi) = (s.off[e as usize] as usize, s.off[e as usize + 1] as usize);
        (&s.nbr[lo..hi], &s.mask[lo..hi])
    };
    let (ra, ma) = row(a);
    let (rb, mb) = row(b);
    let (short, smask, long, lmask) = if ra.len() <= rb.len() {
        (ra, ma, rb, mb)
    } else {
        (rb, mb, ra, ma)
    };
    let (mut cn, mut aa, mut ra_idx) = (0.0, 0.0, 0.0);
    let mut two_hop = [0u32; R];
    for (i, &x) in short.iter().enumerate() {
        if let Ok(j) = long.binary_search(&x) {
            cn += 1.0;
            let dx = f64::from(s.deg[x as usize]);
            aa += 1.0 / dx.max(2.0).ln();
            ra_idx += 1.0 / dx;
            let m = smask[i] | lmask[j];
            for (r, t) in two_hop.iter_mut().enumerate() {
                if m & (1 << r) != 0 {
                    *t += 1;
                }
            }
        }
    }
    f[k] = cn;
    f[k + 1] = aa;
    f[k + 2] = ra_idx;
    k += 3;
    for r in 0..R {
        f[k] = f64::from(two_hop[r]).ln_1p();
        k += 1;
    }
    for (e, d) in [(a, da), (b, db)] {
        for r in 0..R {
            f[k] = if d == 0 {
                f64::NAN
            } else {
                f64::from(s.nprof[e as usize][r])
            };
            k += 1;
        }
    }
    debug_assert_eq!(k, NF);
    f
}

struct Split {
    x: Vec<[f64; NF]>,
    y: Vec<[bool; R]>,
    tp: Vec<usize>,
}

fn build_split(
    idx: &[usize],
    pairs: &[(u32, u32)],
    recs: &[PairRec],
    types: &[u8],
    snap: &Snapshot,
    cut: u16,
    label: (u16, u16),
    test: bool,
) -> Split {
    let rows: Vec<([f64; NF], [bool; R], usize)> = idx
        .par_iter()
        .map(|&i| {
            let (a, b) = pairs[i];
            let p = &recs[i];
            let y = std::array::from_fn(|r| p.first[r] > label.0 && p.first[r] <= label.1);
            let tp = usize::from(types[a as usize]) * 8 + usize::from(types[b as usize]);
            (features(snap, types, a, b, p, cut, test), y, tp)
        })
        .collect();
    let mut s = Split {
        x: Vec::with_capacity(rows.len()),
        y: Vec::with_capacity(rows.len()),
        tp: Vec::with_capacity(rows.len()),
    };
    for (x, y, tp) in rows {
        s.x.push(x);
        s.y.push(y);
        s.tp.push(tp);
    }
    s
}

/// Per-label threshold maximising F1 on a validation score column.
fn best_threshold(scores: &[f64], y: &[bool]) -> f64 {
    let mut o: Vec<usize> = (0..scores.len()).collect();
    o.sort_unstable_by(|&i, &j| scores[j].partial_cmp(&scores[i]).unwrap());
    let pos = y.iter().filter(|&&v| v).count() as f64;
    if pos == 0.0 {
        return f64::INFINITY;
    }
    let (mut tp, mut best, mut thr) = (0.0, -1.0, f64::INFINITY);
    for (rank, &i) in o.iter().enumerate() {
        if y[i] {
            tp += 1.0;
        }
        // Only cut between distinct scores.
        if rank + 1 < o.len() && scores[o[rank + 1]] == scores[i] {
            continue;
        }
        let f1 = 2.0 * tp / (rank as f64 + 1.0 + pos);
        if f1 > best {
            best = f1;
            thr = scores[i];
        }
    }
    thr
}

fn average_precision(scores: &[f64], y: &[bool]) -> f64 {
    let mut o: Vec<usize> = (0..scores.len()).collect();
    o.sort_unstable_by(|&i, &j| scores[j].partial_cmp(&scores[i]).unwrap());
    let pos = y.iter().filter(|&&v| v).count() as f64;
    if pos == 0.0 {
        return f64::NAN;
    }
    let (mut tp, mut ap) = (0.0, 0.0);
    for (rank, &i) in o.iter().enumerate() {
        if y[i] {
            tp += 1.0;
            ap += tp / (rank as f64 + 1.0);
        }
    }
    ap / pos
}

#[derive(Default, Clone)]
struct Report {
    macro_p: f64,
    macro_r: f64,
    macro_f1: f64,
    w_p: f64,
    w_r: f64,
    w_f1: f64,
    ndcg: f64,
    top: [f64; 3],
    auprc: f64,
}

fn prf(tp: f64, fp: f64, fneg: f64) -> (f64, f64, f64) {
    let p = if tp + fp > 0.0 { tp / (tp + fp) } else { 0.0 };
    let r = if tp + fneg > 0.0 {
        tp / (tp + fneg)
    } else {
        0.0
    };
    let f = if p + r > 0.0 {
        2.0 * p * r / (p + r)
    } else {
        0.0
    };
    (p, r, f)
}

/// Score a method: `sc[i][r]` scores, thresholds from `thr`, labels `y`.
fn evaluate(sc: &[[f64; R]], y: &[[bool; R]], thr: &[f64; R]) -> Report {
    let n = y.len();
    let mut rep = Report::default();
    let support: Vec<f64> = (0..R)
        .map(|r| y.iter().filter(|v| v[r]).count() as f64)
        .collect();
    let tot: f64 = support.iter().sum();
    let live: Vec<usize> = (0..R).filter(|&r| support[r] > 0.0).collect();
    let nl = live.len() as f64;
    for &r in &live {
        let (mut tp, mut fp, mut fneg) = (0.0, 0.0, 0.0);
        for i in 0..n {
            match (sc[i][r] >= thr[r], y[i][r]) {
                (true, true) => tp += 1.0,
                (true, false) => fp += 1.0,
                (false, true) => fneg += 1.0,
                _ => {}
            }
        }
        let (p, rc, f) = prf(tp, fp, fneg);
        rep.macro_p += p / nl;
        rep.macro_r += rc / nl;
        rep.macro_f1 += f / nl;
        let w = support[r] / tot;
        rep.w_p += w * p;
        rep.w_r += w * rc;
        rep.w_f1 += w * f;
        let col: Vec<f64> = sc.iter().map(|s| s[r]).collect();
        let yc: Vec<bool> = y.iter().map(|v| v[r]).collect();
        rep.auprc += average_precision(&col, &yc) / nl;
    }
    // Ranking metrics over the full label set per pair.
    let ks = [1usize, 3, 5, 10];
    let mut ndcg = 0.0;
    let mut top_tp = [[0.0f64; R]; 3];
    let mut top_fp = [[0.0f64; R]; 3];
    for i in 0..n {
        let mut o: Vec<usize> = (0..R).collect();
        o.sort_by(|&p, &q| sc[i][q].partial_cmp(&sc[i][p]).unwrap().then(p.cmp(&q)));
        let npos = y[i].iter().filter(|&&v| v).count();
        let mut acc = 0.0;
        for &k in &ks {
            let dcg: f64 = (0..k)
                .filter(|&j| y[i][o[j]])
                .map(|j| 1.0 / ((j + 2) as f64).log2())
                .sum();
            let idcg: f64 = (0..k.min(npos))
                .map(|j| 1.0 / ((j + 2) as f64).log2())
                .sum();
            acc += if idcg > 0.0 { dcg / idcg } else { 0.0 };
        }
        ndcg += acc / ks.len() as f64;
        for (mi, &m) in [1usize, 3, 5].iter().enumerate() {
            for &r in &o[..m] {
                if y[i][r] {
                    top_tp[mi][r] += 1.0;
                } else {
                    top_fp[mi][r] += 1.0;
                }
            }
        }
    }
    rep.ndcg = ndcg / n as f64;
    for mi in 0..3 {
        rep.top[mi] = live
            .iter()
            .map(|&r| prf(top_tp[mi][r], top_fp[mi][r], support[r] - top_tp[mi][r]).2)
            .sum::<f64>()
            / nl;
    }
    rep
}

fn tune(sc: &[[f64; R]], y: &[[bool; R]]) -> [f64; R] {
    std::array::from_fn(|r| {
        let col: Vec<f64> = sc.iter().map(|s| s[r]).collect();
        let yc: Vec<bool> = y.iter().map(|v| v[r]).collect();
        best_threshold(&col, &yc)
    })
}

fn row(rep: &Report, name: &str) -> String {
    format!(
        "| {name} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |",
        100.0 * rep.macro_p,
        100.0 * rep.macro_r,
        100.0 * rep.macro_f1,
        100.0 * rep.w_p,
        100.0 * rep.w_r,
        100.0 * rep.w_f1,
        100.0 * rep.ndcg,
        100.0 * rep.top[0],
        100.0 * rep.top[1],
        100.0 * rep.top[2],
        100.0 * rep.auprc
    )
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(
        args.get(1)
            .expect("argv[1]: split directory written by hakken_split"),
    );
    let arg = |i: usize, d: u64| args.get(i).map_or(d, |s| s.parse().expect("numeric arg"));
    let n_train = arg(2, 400_000) as usize;
    let rounds = arg(3, 150) as u32;
    let seed = arg(4, 1);
    let man =
        |k: &str| common::manifest_get(&dir, k).unwrap_or_else(|| panic!("manifest: missing {k}"));
    let c_te: u16 = man("c_test").parse().unwrap();
    let c_tr: u16 = man("c_train").parse().unwrap();
    let h: u16 = man("horizon").parse().unwrap();
    if man("final") != "true" {
        eprintln!("WARNING: split is NOT final (year_coverage = {}) — numbers below are a pipeline check, not a result", man("year_coverage"));
    }

    // ── Temporal KG → per-pair records (rows are sorted by pair, then rel, then year) ──
    let types = common::read_entity_types(&dir);
    let n_ent = types.len();
    let tkg = common::read_tkg(&dir);
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    let mut recs: Vec<PairRec> = Vec::new();
    let mut pair_ix: Table<u64, u32> = Table::new();
    for t in &tkg {
        if pairs.last() != Some(&(t.a, t.b)) {
            pair_ix.insert_with(
                (u64::from(t.a) << 32) | u64::from(t.b),
                pairs.len() as u32,
                |old, _| old,
            );
            pairs.push((t.a, t.b));
            recs.push(PairRec::default());
        }
        let p = recs.last_mut().unwrap();
        let r = t.rel as usize;
        let n = t.n.min(u32::from(u16::MAX)) as u16;
        if p.first[r] == 0 || t.year < p.first[r] {
            p.first[r] = t.year;
        }
        if t.year <= c_tr {
            p.cnt_tr[r] = p.cnt_tr[r].saturating_add(n);
            p.last_tr = p.last_tr.max(t.year);
        }
        if t.year <= c_te {
            p.cnt_te[r] = p.cnt_te[r].saturating_add(n);
            p.last_te = p.last_te.max(t.year);
        }
        if t.year <= c_te + h {
            p.cnt_full[r] = p.cnt_full[r].saturating_add(n);
            p.last_full = p.last_full.max(t.year);
        }
    }
    drop(tkg);
    eprintln!(
        "split {}: {} entities, {} pairs, windows ({c_tr},{c_te}] / ({c_te},{}] ({:.1}s)",
        dir.display(),
        n_ent,
        pairs.len(),
        c_te + h,
        t0.elapsed().as_secs_f64()
    );

    // ── Folds from the split files; the model only subsamples within them ──
    let lookup = |w: &common::WindowPair, c: u16| -> usize {
        let i = *pair_ix
            .get(&((u64::from(w.a) << 32) | u64::from(w.b)))
            .expect("window pair missing from tkg.tsv") as usize;
        let mask = (0..R).fold(0u16, |m, r| {
            let y = recs[i].first[r];
            if y > c && y <= c + h {
                m | 1 << r
            } else {
                m
            }
        });
        assert_eq!(
            mask, w.mask,
            "split file disagrees with tkg.tsv for pair ({}, {})",
            w.a, w.b
        );
        i
    };
    let train_w = common::read_window(&dir, "train_window.tsv");
    let test_w = common::read_window(&dir, "test_window.tsv");
    let pick = |w: &[common::WindowPair], c: u16, fold: u8| -> Vec<usize> {
        w.iter()
            .filter(|p| p.fold == fold)
            .map(|p| lookup(p, c))
            .collect()
    };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ seed);
    let shuffle = |v: &mut Vec<usize>, rng: &mut Rng| {
        for i in (1..v.len()).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    };
    let mut fit_idx = pick(&train_w, c_tr, b'F');
    shuffle(&mut fit_idx, &mut rng);
    fit_idx.truncate(n_train);
    let mut val_lf_idx = pick(&train_w, c_tr, b'V');
    shuffle(&mut val_lf_idx, &mut rng);
    val_lf_idx.truncate(n_train / 4);
    let val_h_idx = pick(&test_w, c_te, b'H');
    let test_idx = pick(&test_w, c_te, b'T');
    drop(pair_ix);

    if std::env::var("HAKKEN_TASK").as_deref() == Ok("thiger") {
        let models = args.get(5).map_or("gbm", String::as_str);
        run_thiger_task(&pairs, &recs, &types, n_ent, c_te, h, n_train, rounds, seed, models);
        return;
    }

    let snap_tr = snapshot(&pairs, &recs, n_ent, c_tr, false);
    let fit = build_split(&fit_idx, &pairs, &recs, &types, &snap_tr, c_tr, (c_tr, c_tr + h), false);
    let val_lf = build_split(&val_lf_idx, &pairs, &recs, &types, &snap_tr, c_tr, (c_tr, c_tr + h), false);
    drop(snap_tr);
    let snap_te = snapshot(&pairs, &recs, n_ent, c_te, true);
    let val_h = build_split(&val_h_idx, &pairs, &recs, &types, &snap_te, c_te, (c_te, c_te + h), true);
    let test = build_split(&test_idx, &pairs, &recs, &types, &snap_te, c_te, (c_te, c_te + h), true);
    drop(snap_te);
    eprintln!(
        "features: fit {} / val_lf {} / val_hakken {} / test {} ({:.1}s)",
        fit.y.len(),
        val_lf.y.len(),
        val_h.y.len(),
        test.y.len(),
        t0.elapsed().as_secs_f64()
    );

    // ── Baselines (all fit on the train window only) ──
    let nf = fit.y.len() as f64;
    let prior: [f64; R] =
        std::array::from_fn(|r| fit.y.iter().filter(|v| v[r]).count() as f64 / nf);
    let mut tp_cnt = vec![[0.0f64; R]; 64];
    let mut tp_n = vec![0.0f64; 64];
    for (y, &tp) in fit.y.iter().zip(&fit.tp) {
        tp_n[tp] += 1.0;
        for r in 0..R {
            if y[r] {
                tp_cnt[tp][r] += 1.0;
            }
        }
    }
    let tp_prior = |tp: usize, r: usize| (tp_cnt[tp][r] + prior[r]) / (tp_n[tp] + 1.0);
    let prof_off = R + 3 + 3 + 5;
    let two_hop_off = TWO_HOP_OFF;

    type Scorer<'a> = Box<dyn Fn(&Split, usize, &mut Rng) -> [f64; R] + 'a>;
    let mut methods: Vec<(&str, Scorer)> = vec![
        (
            "Random",
            Box::new(|_, _, rng| std::array::from_fn(|_| rng.unit())),
        ),
        ("Label prior (global)", Box::new(|_, _, _| prior)),
        (
            "Label prior (type pair)",
            Box::new(|s, i, _| std::array::from_fn(|r| tp_prior(s.tp[i], r))),
        ),
        (
            "Entity label profiles + type prior",
            Box::new(|s, i, _| {
                std::array::from_fn(|r| {
                    let ps = s.x[i][prof_off + r];
                    let po = s.x[i][prof_off + R + r];
                    tp_prior(s.tp[i], r)
                        + if ps.is_nan() { 0.0 } else { ps }
                        + if po.is_nan() { 0.0 } else { po }
                })
            }),
        ),
        (
            "Rule: per-label 2-hop CN + PA",
            Box::new(|s, i, _| {
                std::array::from_fn(|r| s.x[i][two_hop_off + r] + 1e-3 * s.x[i][prof_off - 1])
            }),
        ),
    ];

    // ── Model registry: every model reads the same splits and is scored by the same scorer ──
    let wanted: Vec<String> = args
        .get(5)
        .map_or("gbm".to_string(), String::clone)
        .split(',')
        .map(str::to_string)
        .collect();
    let need_cooc_spec = wanted.iter().any(|m| m.contains("_coocspec"));
    let need_spec = wanted
        .iter()
        .any(|m| m.contains("_spec") && !m.contains("_coocspec"));
    let spec_r = 16usize;
    // Relation-graph spectral face and independently sourced paper co-mention face.
    let (spec_tr, spec_te) = if need_spec {
        let t = Instant::now();
        let e_tr = spectral_embed(&pairs, &recs, n_ent, false, spec_r, 25);
        let e_te = spectral_embed(&pairs, &recs, n_ent, true, spec_r, 25);
        eprintln!(
            "relation spectral: r={spec_r}, cone train {:.4} / test {:.4} ({:.1}s)",
            e_tr.1,
            e_te.1,
            t.elapsed().as_secs_f64()
        );
        (Some(e_tr.0), Some(e_te.0))
    } else {
        (None, None)
    };
    let (cooc_tr, cooc_te) = if need_cooc_spec {
        let train_path = std::env::var("HAKKEN_COOCCUR_TRAIN")
            .expect("set HAKKEN_COOCCUR_TRAIN to <= train-cutoff edge TSV");
        let test_path = std::env::var("HAKKEN_COOCCUR_TEST")
            .expect("set HAKKEN_COOCCUR_TEST to <= test-cutoff edge TSV");
        let t = Instant::now();
        let e_tr = spectral_embed_from_tsv(&train_path, n_ent, spec_r, 25);
        let e_te = spectral_embed_from_tsv(&test_path, n_ent, spec_r, 25);
        eprintln!(
            "paper co-mention spectral: r={spec_r}, cone train {:.4} / test {:.4} ({:.1}s)",
            e_tr.1,
            e_te.1,
            t.elapsed().as_secs_f64()
        );
        (Some(e_tr.0), Some(e_te.0))
    } else {
        (None, None)
    };
    let mesh_table = if wanted.iter().any(|m| m.contains("_mesh") || m.contains("_onto")) {
        let path = std::env::var("HAKKEN_MESH_TSV")
            .expect("set HAKKEN_MESH_TSV to the MeSH tree lookup TSV");
        Some(read_mesh_features(&dir, &path, n_ent))
    } else {
        None
    };
    let (onto_ix, onto_tr, onto_te) = if wanted.iter().any(|m| m.contains("_onto")) {
        let t = Instant::now();
        let ix = build_onto_index(&dir, mesh_table.as_ref().expect("mesh table"), n_ent);
        let tr = build_onto_cut(&ix, &pairs, &recs, n_ent, false);
        let te = build_onto_cut(&ix, &pairs, &recs, n_ent, true);
        eprintln!("onto: per-cut statistics built ({:.1}s), pair feature width {ONTO_DIM}", t.elapsed().as_secs_f64());
        (Some(ix), Some(tr), Some(te))
    } else {
        (None, None, None)
    };
    let (perm_ix, perm_tr, perm_te) = if wanted.iter().any(|m| m.contains("_ontoperm")) {
        let mut ix = build_onto_index(&dir, mesh_table.as_ref().expect("mesh table"), n_ent);
        permute_onto_cats(&mut ix, &types, seed);
        let tr = build_onto_cut(&ix, &pairs, &recs, n_ent, false);
        let te = build_onto_cut(&ix, &pairs, &recs, n_ent, true);
        eprintln!("onto: permuted-category control built");
        (Some(ix), Some(tr), Some(te))
    } else {
        (None, None, None)
    };
    let with_features = |s: &Split,
                         idx: &[usize],
                         emb: &Option<Vec<f32>>,
                         use_spec: bool,
                         use_mesh: bool,
                         onto: Option<(&OntoIndex, &OntoCut, u8)>|
     -> Vec<Vec<f64>> {
        s.x.iter()
            .zip(idx)
            .map(|(x, &i)| {
                let mut v = x.to_vec();
                if let Some((ix, cut, mode)) = onto {
                    v.extend(onto_pair(ix, cut, pairs[i].0, pairs[i].1, mode));
                }
                if use_spec {
                    if let Some(e) = emb {
                        v.extend(spectral_pair(e, spec_r, pairs[i].0, pairs[i].1));
                    }
                }
                if use_mesh {
                    let m = mesh_table.as_ref().expect("mesh table was loaded");
                    v.extend(mesh_pair(m, pairs[i].0, pairs[i].1));
                }
                v
            })
            .collect()
    };

    let header = "| Method | macro P | macro R | macro F1 | w P | w R | w F1 | nDCG_mean | top1 mF1 | top3 mF1 | top5 mF1 | macro AUPRC |\n|---|---|---|---|---|---|---|---|---|---|---|---|";
    let mut out_h = vec![header.to_string()];
    let mut out_lf = vec![header.to_string()];
    let mut timings: Vec<String> = Vec::new();
    let mut out_fixed: Vec<String> = vec![
        "| Model | macro P | macro R | macro F1 | micro F1 | weighted F1 |".to_string(),
        "|---|---|---|---|---|---|".to_string(),
    ];
    let score_all = |m: &Scorer, s: &Split, rng: &mut Rng| -> Vec<[f64; R]> {
        (0..s.y.len()).map(|i| m(s, i, rng)).collect()
    };
    for (name, m) in methods.drain(..) {
        let mut rng_m = Rng(0x2545_f491_4f6c_dd1d ^ seed);
        let st = score_all(&m, &test, &mut rng_m);
        let sh = score_all(&m, &val_h, &mut rng_m);
        let sl = score_all(&m, &val_lf, &mut rng_m);
        out_h.push(row(&evaluate(&st, &test.y, &tune(&sh, &val_h.y)), name));
        out_lf.push(row(&evaluate(&st, &test.y, &tune(&sl, &val_lf.y)), name));
    }

    for model in &wanted {
        let cooc_spec = model.contains("_coocspec");
        let spec = model.contains("_spec") || cooc_spec;
        let mesh = model.contains("_mesh");
        let free_energy: u8 = if model.contains("_fo") { 2 } else if model.contains("_fe") { 1 } else { 0 };
        let onto_mode: Option<u8> = if model.contains("_ontomesh") {
            Some(1)
        } else if model.contains("_ontogene") {
            Some(2)
        } else if model.contains("_onto") {
            Some(0)
        } else {
            None
        };
        let perm = model.contains("_ontoperm");
        let base = model
            .replace("_coocspec", "")
            .replace("_spec", "")
            .replace("_mesh", "")
            .replace("_ontomesh", "")
            .replace("_ontogene", "")
            .replace("_ontoperm", "")
            .replace("_onto", "")
            .replace("_fe", "")
            .replace("_fo", "");
        let (emb_tr, emb_te) = if cooc_spec {
            (&cooc_tr, &cooc_te)
        } else {
            (&spec_tr, &spec_te)
        };
        let (ot, oe) = match onto_mode {
            Some(m) => {
                let (ix, tr, te) = if perm {
                    (perm_ix.as_ref(), perm_tr.as_ref(), perm_te.as_ref())
                } else {
                    (onto_ix.as_ref(), onto_tr.as_ref(), onto_te.as_ref())
                };
                let ix = ix.expect("onto index");
                (Some((ix, tr.expect("train cut"), m)), Some((ix, te.expect("test cut"), m)))
            }
            None => (None, None),
        };
        let (xf, xl, xh, xt) = (
            with_features(&fit, &fit_idx, emb_tr, spec, mesh, ot),
            with_features(&val_lf, &val_lf_idx, emb_tr, spec, mesh, ot),
            with_features(&val_h, &val_h_idx, emb_te, spec, mesh, oe),
            with_features(&test, &test_idx, emb_te, spec, mesh, oe),
        );
        let t_fit = Instant::now();
        let scorer: Box<dyn Fn(&[Vec<f64>]) -> Vec<[f64; R]>> = match base.as_str() {
            "gbm" => Box::new(fit_gbm(&xf, &fit.y, rounds)),
            "ridge" => Box::new(fit_ridge(&xf, &fit.y, 1.0, 0, free_energy)),
            "rff" => Box::new(fit_ridge(&xf, &fit.y, 1.0, 1024, free_energy)),
            "rff64" => Box::new(fit_ridge(&xf, &fit.y, 1.0, 64, free_energy)),
            other => panic!(
                "unknown model {other} (known: gbm, ridge, rff, rff64, and *_spec/_coocspec/_mesh/_fe variants)"
            ),
        };
        let train_s = t_fit.elapsed().as_secs_f64();
        let t_inf = Instant::now();
        let st = scorer(&xt);
        let infer_s = t_inf.elapsed().as_secs_f64();
        let (sl, sh) = (scorer(&xl), scorer(&xh));
        let label = format!("**{model} (ours)**");
        out_h.push(row(&evaluate(&st, &test.y, &tune(&sh, &val_h.y)), &label));
        out_lf.push(row(&evaluate(&st, &test.y, &tune(&sl, &val_lf.y)), &label));
        let tm = torch_report(&st, &test.y);
        out_fixed.push(format!(
            "| {model} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |",
            100.0 * tm[0], 100.0 * tm[1], 100.0 * tm[2], 100.0 * tm[3], 100.0 * tm[4]
        ));
        timings.push(format!(
            "| {model} | {} | {train_s:.1} | {infer_s:.2} |",
            xf[0].len()
        ));
        eprintln!("model {model}: train {train_s:.1}s, test inference {infer_s:.2}s");
    }

    let support: Vec<String> = (0..R)
        .map(|r| format!("{}={}", RELS[r], test.y.iter().filter(|v| v[r]).count()))
        .collect();
    println!("# hakken_tkg — PubTator3, cut-off {c_te}, horizon {h}y, seed {seed}\n");
    println!(
        "train window: features <= {c_tr}, labels ({c_tr},{c_te}]; fit pairs {}; test pairs {}",
        fit.y.len(),
        test.y.len()
    );
    println!("test label support: {}\n", support.join(", "));
    println!(
        "## Thresholds tuned Hakken-style (100k post-cut-off pairs, excluded from test)\n\n{}\n",
        out_h.join("\n")
    );
    println!(
        "## Thresholds tuned leak-free (held-out train-window pairs, nothing after {c_te})\n\n{}\n",
        out_lf.join("\n")
    );
    println!(
        "## Fixed 0.5 threshold, torchmetrics semantics (probabilities only; linear heads are unbounded, read nDCG/AUPRC for those)\n\n{}\n",
        out_fixed.join("\n")
    );
    println!("## Cost (CPU, this host)\n\n| model | features | train s | test inference s |\n|---|---|---|---|\n{}\n", timings.join("\n"));
    println!(
        "GBM: {R} logistic models, {rounds} rounds, depth 6, 64 bins. Total wall {:.1}s",
        t0.elapsed().as_secs_f64()
    );
}

/// One logistic `boost::GbmModel` per label on quantile-binned columns (edges fit on the fit fold).
fn fit_gbm(x: &[Vec<f64>], y: &[[bool; R]], rounds: u32) -> impl Fn(&[Vec<f64>]) -> Vec<[f64; R]> {
    let nf = x[0].len();
    let edges: Vec<Vec<f64>> = (0..nf)
        .into_par_iter()
        .map(|j| fit_quantile_edges(&x.iter().map(|r| r[j]).collect::<Vec<_>>(), 64))
        .collect();
    let cols: Vec<Vec<u32>> = (0..nf)
        .into_par_iter()
        .map(|j| apply_quantile_edges(&x.iter().map(|r| r[j]).collect::<Vec<_>>(), &edges[j]))
        .collect();
    let t = Instant::now();
    let models: Vec<GbmModel> = (0..R)
        .map(|r| {
            let yr: Vec<f64> = y.iter().map(|v| if v[r] { 1.0 } else { 0.0 }).collect();
            let m = train_gbm(&cols, &yr, 64, 1.0, 0.0, 6, 50, rounds, 0.1, Loss::Logistic);
            eprintln!(
                "  gbm[{}] done ({:.1}s)",
                RELS[r],
                t.elapsed().as_secs_f64()
            );
            m
        })
        .collect();
    move |rows: &[Vec<f64>]| {
        rows.par_iter()
            .map(|row| {
                let b: Vec<u32> = (0..nf)
                    .map(|j| apply_quantile_edges(&[row[j]], &edges[j])[0])
                    .collect();
                std::array::from_fn(|r| models[r].predict_proba_row(&b))
            })
            .collect()
    }
}

/// Exact Gaussian variational free energy, `-log2 p(Y|X)`, at the conjugate posterior.
/// This is the static linear-Gaussian case, not full active inference; binary targets are treated
/// as numeric observations. The prior is W~N(0, λ⁻¹I), observation noise is unit Gaussian; U=XᵀX,
/// C=XᵀY, and YᵀY are sufficient statistics, so the score comes from the accumulated fold.
fn gaussian_free_energy_bits(tr: &FoldTrainer, y_sq: &[f64; R], lambda: f64) -> f64 {
    let d = tr.aug_dim();
    let n = tr.count() as f64;
    let mut precision = tr.drag().to_vec();
    for i in 0..d {
        precision[i * d + i] += lambda;
    }
    let l = cholesky(&precision, d);
    let logdet = 2.0 * (0..d).map(|i| l[i * d + i].ln()).sum::<f64>();
    let cross = tr.cross_term();
    let mut explained = 0.0;
    for o in 0..R {
        let rhs: Vec<f64> = (0..d).map(|i| cross[i * R + o]).collect();
        let posterior_mean = chol_solve(&l, &rhs, d);
        explained += rhs
            .iter()
            .zip(posterior_mean)
            .map(|(a, b)| a * b)
            .sum::<f64>();
    }
    let y2: f64 = y_sq.iter().sum();
    let log_evidence = -0.5
        * (n * R as f64 * std::f64::consts::TAU.ln() + y2 - explained
            + R as f64 * (logdet - d as f64 * lambda.ln()));
    -log_evidence / std::f64::consts::LN_2
}

/// Null model evidence for independent unit-Gaussian targets with zero mean and no learned weights.
fn gaussian_null_bits(n: f64, y_sq: &[f64; R]) -> f64 {
    0.5 * (n * R as f64 * std::f64::consts::TAU.ln() + y_sq.iter().sum::<f64>())
        / std::f64::consts::LN_2
}

/// Select λ on TRAIN only by exact linear-Gaussian evidence, using the fold's scale and no validation sweep.
fn select_gaussian_free_energy_lambda(tr: &FoldTrainer, y_sq: &[f64; R]) -> (f64, f64) {
    let d = tr.aug_dim();
    let scale = (0..d).map(|i| tr.drag()[i * d + i]).sum::<f64>() / d as f64;
    let center = scale.max(1e-12).ln();
    let mut best = (f64::INFINITY, center);
    for i in -48..=48 {
        let ln_lambda = center + i as f64 * 0.5;
        let lambda = ln_lambda.exp();
        let f = gaussian_free_energy_bits(tr, y_sq, lambda);
        if f < best.0 {
            best = (f, ln_lambda);
        }
    }
    let mut step = 0.25;
    for _ in 0..3 {
        for i in -10..=10 {
            let ln_lambda = best.1 + i as f64 * step;
            let lambda = ln_lambda.exp();
            let f = gaussian_free_energy_bits(tr, y_sq, lambda);
            if f < best.0 {
                best = (f, ln_lambda);
            }
        }
        step /= 10.0;
    }
    (best.1.exp(), best.0)
}

/// Per-output profile free energy (bits) at ridge ratio `lambda`, from the accumulated statistics
/// only. Prior `W_o ~ N(0, σ²_o/λ I)` (so λ is a dimensionless ridge ratio), noise `σ²_o` unknown
/// and profiled out analytically: with `A = XᵀX + λI`, `c_o = XᵀY_o`, `Q_o = y_oᵀy_o − c_oᵀA⁻¹c_o`
/// (Woodbury on `I + XXᵀ/λ`), `σ̂²_o = Q_o/n` and
/// `F_o = ½[n ln(2π Q_o/n) + n + ln|A| − d ln λ]`. The unit-noise version in
/// `gaussian_free_energy_bits` wrongly fixes `σ² = 1` on 0/1 labels whose residual variance is far
/// below 1, which over-regularises (held-out rff got worse while that F fell).
fn gaussian_free_energy_profile(tr: &FoldTrainer, y_sq: &[f64; R], lambda: f64) -> [f64; R] {
    let d = tr.aug_dim();
    let n = tr.count() as f64;
    let mut a = tr.drag().to_vec();
    for i in 0..d {
        a[i * d + i] += lambda;
    }
    let l = cholesky(&a, d);
    let logdet = 2.0 * (0..d).map(|i| l[i * d + i].ln()).sum::<f64>();
    let cross = tr.cross_term();
    std::array::from_fn(|o| {
        let rhs: Vec<f64> = (0..d).map(|i| cross[i * R + o]).collect();
        let w = chol_solve(&l, &rhs, d);
        let explained: f64 = rhs.iter().zip(&w).map(|(p, q)| p * q).sum();
        let q = (y_sq[o] - explained).max(1e-9 * y_sq[o].max(1e-9));
        0.5 * (n * (std::f64::consts::TAU * q / n).ln() + n + logdet - d as f64 * lambda.ln())
            / std::f64::consts::LN_2
    })
}

/// Per-label λ by minimum profile free energy on a 0.5-step log grid (±24 steps around the Gram's
/// mean diagonal), parabolic refinement from the neighbouring grid points (no extra factorisations).
/// Returns (λ_o, total F at the chosen λ_o, total F at `fixed`, null F, whether any label hit the
/// grid edge).
fn select_free_energy_lambdas(tr: &FoldTrainer, y_sq: &[f64; R], fixed: f64) -> ([f64; R], f64, f64, f64, bool) {
    let d = tr.aug_dim();
    let n = tr.count() as f64;
    let scale = (0..d).map(|i| tr.drag()[i * d + i]).sum::<f64>() / d as f64;
    let center = scale.max(1e-12).ln();
    let steps: Vec<i32> = (-24..=24).collect();
    let prof: Vec<[f64; R]> = steps
        .iter()
        .map(|&s| gaussian_free_energy_profile(tr, y_sq, (center + 0.5 * f64::from(s)).exp()))
        .collect();
    let mut lams = [0.0f64; R];
    let mut total = 0.0;
    let mut edge = false;
    for o in 0..R {
        let j = (0..steps.len()).min_by(|&a, &b| prof[a][o].partial_cmp(&prof[b][o]).unwrap()).unwrap();
        total += prof[j][o];
        let mut offset = 0.0;
        if j == 0 || j + 1 == steps.len() {
            edge = true;
        } else {
            let (fm, f0, fp) = (prof[j - 1][o], prof[j][o], prof[j + 1][o]);
            let denom = fm - 2.0 * f0 + fp;
            if denom > 0.0 {
                offset = (0.5 * (fm - fp) / denom).clamp(-1.0, 1.0);
            }
        }
        lams[o] = (center + 0.5 * (f64::from(steps[j]) + offset)).exp();
    }
    let f_fixed: f64 = gaussian_free_energy_profile(tr, y_sq, fixed).iter().sum();
    let f_null: f64 = y_sq
        .iter()
        .map(|&y2| 0.5 * (n * (std::f64::consts::TAU * y2.max(1e-9) / n).ln() + n) / std::f64::consts::LN_2)
        .sum();
    (lams, total, f_fixed, f_null, edge)
}

/// Closed-form multi-output ridge (`FoldTrainer`: one XᵀX fold, one solve, no gradient steps) on
/// z-scored features with mean imputation and a missing indicator per column that has NaNs.
fn fit_ridge(
    x: &[Vec<f64>],
    y: &[[bool; R]],
    ridge: f64,
    rff: usize,
    free_energy: u8,
) -> impl Fn(&[Vec<f64>]) -> Vec<[f64; R]> {
    let nf = x[0].len();
    let n = x.len() as f64;
    let mut mean = vec![0.0f64; nf];
    let mut cnt = vec![0.0f64; nf];
    let mut has_nan = vec![false; nf];
    for r in x {
        for j in 0..nf {
            if r[j].is_nan() {
                has_nan[j] = true;
            } else {
                mean[j] += r[j];
                cnt[j] += 1.0;
            }
        }
    }
    for j in 0..nf {
        mean[j] /= cnt[j].max(1.0);
    }
    let mut sd = vec![0.0f64; nf];
    for r in x {
        for j in 0..nf {
            if !r[j].is_nan() {
                sd[j] += (r[j] - mean[j]).powi(2);
            }
        }
    }
    for j in 0..nf {
        sd[j] = (sd[j] / cnt[j].max(1.0)).sqrt().max(1e-9);
    }
    let nan_cols: Vec<usize> = (0..nf).filter(|&j| has_nan[j]).collect();
    let width = nf + nan_cols.len();
    let encode = move |r: &[f64], out: &mut Vec<f32>| {
        for j in 0..nf {
            out.push(if r[j].is_nan() {
                0.0
            } else {
                ((r[j] - mean[j]) / sd[j]) as f32
            });
        }
        for &j in &nan_cols {
            out.push(if r[j].is_nan() { 1.0 } else { 0.0 });
        }
    };
    // Optional random nonlinear lift (foldnet::RandomLayer, the ELM / FoldJepa encoder): fixed
    // tanh features appended to the linear ones, readout still one closed-form solve.
    let layer = (rff > 0).then(|| RandomLayer::new(width, rff, 0x5eed_1fe5));
    let lifted = width + rff;
    let lift = move |buf: Vec<f32>, rows: usize| -> Vec<f32> {
        let Some(l) = &layer else { return buf };
        let h = l.map(&buf, rows);
        let mut out = Vec::with_capacity(rows * lifted);
        for i in 0..rows {
            out.extend_from_slice(&buf[i * width..(i + 1) * width]);
            out.extend_from_slice(&h[i * rff..(i + 1) * rff]);
        }
        out
    };
    let default_lam = ridge * n.max(1.0) / 1e4;
    let mut tr = FoldTrainer::new(lifted, R, default_lam, true);
    // HAKKEN_DUMP_DIR: write the exact lifted rows, labels and the solved head, so an external
    // accelerator implementation of the same fold can be timed and checked for parity.
    let dump = std::env::var("HAKKEN_DUMP_DIR").ok().map(|d| {
        std::fs::create_dir_all(&d).expect("dump dir");
        let f = |name: &str| {
            std::io::BufWriter::new(
                std::fs::File::create(format!("{d}/{name}")).expect("dump file"),
            )
        };
        (d.clone(), f("x.f32"), f("y.f32"))
    });
    let mut dump = dump;
    let mut y_sq = [0.0f64; R];
    let (mut t_lift, mut t_fold) = (0.0f64, 0.0f64);
    for (xc, yc) in x.chunks(16_384).zip(y.chunks(16_384)) {
        let t = Instant::now();
        let mut buf = Vec::with_capacity(xc.len() * width);
        for r in xc {
            encode(r, &mut buf);
        }
        let ys: Vec<f32> = yc
            .iter()
            .flat_map(|v| v.iter().map(|&b| if b { 1.0 } else { 0.0 }))
            .collect();
        for (i, &value) in ys.iter().enumerate() {
            y_sq[i % R] += f64::from(value) * f64::from(value);
        }
        let xl = lift(buf, xc.len());
        t_lift += t.elapsed().as_secs_f64();
        if let Some((_, fx, fy)) = dump.as_mut() {
            use std::io::Write;
            fx.write_all(&xl.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
                .unwrap();
            fy.write_all(&ys.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
                .unwrap();
        }
        let t = Instant::now();
        tr.fold(&xl, &ys, xc.len());
        t_fold += t.elapsed().as_secs_f64();
    }
    let mut per_output_head: Option<LinearHead> = None;
    let lam = if free_energy == 2 {
        let (lams, f_total, f_fixed, f_null, hit_edge) = select_free_energy_lambdas(&tr, &y_sq, default_lam);
        let desc: Vec<String> = (0..R).map(|o| format!("{}={:.3e}", RELS[o], lams[o])).collect();
        eprintln!(
            "  per-output noise free energy (bits, train only): null={f_null:.1}, fixed λ={default_lam:.3e} -> {f_fixed:.1}, per-label λ -> {f_total:.1}{}; λ: {}",
            if hit_edge { " [grid edge hit]" } else { "" },
            desc.join(" ")
        );
        let (di, out) = (lifted, R);
        let mut weight = vec![0.0f64; out * di];
        let mut bias = vec![0.0f64; out];
        for o in 0..R {
            let h = tr.solve(Some(lams[o]));
            weight[o * di..(o + 1) * di].copy_from_slice(&h.weight[o * di..(o + 1) * di]);
            bias[o] = h.bias[o];
        }
        per_output_head = Some(LinearHead { in_features: di, out_features: out, weight, bias });
        default_lam
    } else if free_energy == 1 {
        let (selected, f_bits) = select_gaussian_free_energy_lambda(&tr, &y_sq);
        let f_fixed = gaussian_free_energy_bits(&tr, &y_sq, default_lam);
        let f_null = gaussian_null_bits(tr.count() as f64, &y_sq);
        eprintln!("  exact Gaussian variational F (bits, train only): null={f_null:.3}, fixed λ={default_lam:.6e} -> {f_fixed:.3}, selected λ={selected:.6e} -> {f_bits:.3}");
        selected
    } else {
        default_lam
    };
    let t = Instant::now();
    let head = match per_output_head {
        Some(h) => h,
        None => tr.solve(Some(lam)),
    };
    let t_solve = t.elapsed().as_secs_f64();
    eprintln!(
        "  ridge[d={}] encode+lift {t_lift:.2}s, fold (XᵀX, XᵀY) {t_fold:.2}s, solve {t_solve:.2}s",
        lifted + 1
    );
    if let Some((d, fx, fy)) = dump.take() {
        drop((fx, fy));
        let mut w: Vec<u8> = Vec::new();
        for o in 0..R {
            for i in 0..lifted {
                w.extend_from_slice(&head.weight[o * lifted + i].to_le_bytes());
            }
        }
        for o in 0..R {
            w.extend_from_slice(&head.bias[o].to_le_bytes());
        }
        std::fs::write(format!("{d}/w_cpu.f64"), w).unwrap();
        std::fs::write(
            format!("{d}/meta.txt"),
            format!("rows {}\nin {lifted}\nout {R}\nlambda {lam}\nbias true\ncpu_fold_s {t_fold}\ncpu_solve_s {t_solve}\nlayout x row-major f32 [rows,in]; y f32 [rows,out]; w_cpu f64 weight[out,in] then bias[out]\n", x.len()),
        )
        .unwrap();
        eprintln!("  dumped lifted fit matrix to {d}");
    }
    move |rows: &[Vec<f64>]| {
        rows.par_chunks(4096)
            .flat_map_iter(|chunk| {
                let mut buf = Vec::with_capacity(chunk.len() * width);
                for r in chunk {
                    encode(r, &mut buf);
                }
                let p = head.predict(&lift(buf, chunk.len()), chunk.len());
                (0..chunk.len())
                    .map(move |i| std::array::from_fn(|r| p[i * R + r]))
                    .collect::<Vec<[f64; R]>>()
            })
            .collect()
    }
}

/// Spectral node coordinates at a cut-off: `Coupling` over the snapshot graph with symmetric
/// normalisation `w = 1/sqrt(d_a d_b)` (so the top modes are structure, not hub degree), top-`r`
/// modes by deflated power iteration. Returns a flat `[n_ent * r]` table and the cone fraction.
fn spectral_embed(
    pairs: &[(u32, u32)],
    recs: &[PairRec],
    n_ent: usize,
    test: bool,
    r: usize,
    iters: usize,
) -> (Vec<f32>, f64) {
    let live = |p: &PairRec| {
        (if test { p.cnt_te } else { p.cnt_tr })
            .iter()
            .any(|&c| c > 0)
    };
    let mut deg = vec![0u32; n_ent];
    for (&(a, b), p) in pairs.iter().zip(recs) {
        if live(p) {
            deg[a as usize] += 1;
            deg[b as usize] += 1;
        }
    }
    let mut c = Coupling::new(n_ent);
    for (&(a, b), p) in pairs.iter().zip(recs) {
        if live(p) {
            c.fold(
                a,
                b,
                1.0 / (f64::from(deg[a as usize]) * f64::from(deg[b as usize])).sqrt(),
            );
        }
    }
    let enc = c.encoder(r, iters);
    let mut out = vec![0f32; n_ent * r];
    for e in 0..n_ent {
        out[e * r..(e + 1) * r].copy_from_slice(&enc.embed(e));
    }
    (out, enc.cone())
}

/// Spectral node coordinates from a cutoff-specific paper co-mention edge list.
fn spectral_embed_from_tsv(path: &str, n_ent: usize, r: usize, iters: usize) -> (Vec<f32>, f64) {
    let file = std::fs::File::open(path).expect("open co-mention edge TSV");
    let mut c = Coupling::new(n_ent);
    let mut edges = 0usize;
    for line in BufReader::new(file).lines() {
        let line = line.expect("read co-mention edge");
        let mut cols = line.split('\t');
        let a: u32 = cols
            .next()
            .expect("edge a")
            .parse()
            .expect("numeric edge a");
        let b: u32 = cols
            .next()
            .expect("edge b")
            .parse()
            .expect("numeric edge b");
        let weight: f64 = cols
            .next()
            .expect("edge paper count")
            .parse()
            .expect("numeric edge weight");
        c.fold(a, b, weight);
        edges += 1;
    }
    eprintln!(
        "co-mention coupling: {} nodes, {edges} nonzero input edges from {path}",
        c.nodes()
    );
    let enc = c.encoder(r, iters);
    let mut out = vec![0f32; n_ent * r];
    for e in 0..n_ent {
        out[e * r..(e + 1) * r].copy_from_slice(&enc.embed(e));
    }
    (out, enc.cone())
}

/// Pair features from two spectral coordinates: per-mode Hadamard product (sign-invariant),
/// cosine, and both norms.
fn spectral_pair(emb: &[f32], r: usize, a: u32, b: u32) -> Vec<f64> {
    let ea = &emb[a as usize * r..(a as usize + 1) * r];
    let eb = &emb[b as usize * r..(b as usize + 1) * r];
    let mut v: Vec<f64> = ea.iter().zip(eb).map(|(x, y)| f64::from(x * y)).collect();
    let (na, nb) = (
        ea.iter().map(|x| f64::from(x * x)).sum::<f64>().sqrt(),
        eb.iter().map(|x| f64::from(x * x)).sum::<f64>().sqrt(),
    );
    let dot: f64 = v.iter().sum();
    v.push(if na > 0.0 && nb > 0.0 {
        dot / (na * nb)
    } else {
        0.0
    });
    v.push(na);
    v.push(nb);
    v
}

const MESH_CATS: usize = 26;
const MESH_CAT_PAIRS: usize = MESH_CATS * (MESH_CATS + 1) / 2;
const MESH_PAIR_DIM: usize = 2 * MESH_CATS + MESH_CAT_PAIRS + 5;

/// Per-entity tree placements from an NLM descriptor/SCR lookup. This is an experimental
/// ontology face; the caller must use a release valid at the benchmark's temporal cutoff.
struct MeshFeatureTable {
    trees: Vec<Vec<String>>,
    categories: Vec<u32>,
}

fn read_mesh_features(split: &std::path::Path, lookup: &str, n_ent: usize) -> MeshFeatureTable {
    let mut ids: Table<String, u32> = Table::with_capacity(n_ent);
    let entities = std::fs::File::open(split.join("entities.tsv")).expect("open entities.tsv");
    for line in BufReader::new(entities).lines() {
        let line = line.expect("read entities.tsv");
        let mut cols = line.splitn(3, '\t');
        let idx: u32 = cols
            .next()
            .expect("entity idx")
            .parse()
            .expect("numeric entity idx");
        let _type_idx = cols.next().expect("entity type");
        let raw = cols.next().expect("entity id");
        ids.insert_with(raw.to_string(), idx, |old, _| old);
    }
    let mut trees = vec![Vec::<String>::new(); n_ent];
    let mut categories = vec![0u32; n_ent];
    let file = std::fs::File::open(lookup).expect("open HAKKEN_MESH_TSV");
    for line in BufReader::new(file).lines().skip(1) {
        let line = line.expect("read MeSH lookup");
        let mut cols = line.split('\t');
        let raw = cols.next().expect("entity_id");
        let _mesh_id = cols.next().expect("mesh_id");
        let _descriptor = cols.next().expect("descriptor_ui");
        let tree = cols.next().expect("tree_number");
        let raw_key = raw.to_string();
        let Some(&idx) = ids.get(&raw_key) else {
            continue;
        };
        let i = idx as usize;
        if !trees[i].iter().any(|old| old == tree) {
            trees[i].push(tree.to_string());
            let cat = tree.as_bytes()[0];
            if cat.is_ascii_uppercase() {
                categories[i] |= 1 << usize::from(cat - b'A');
            }
        }
    }
    for paths in &mut trees {
        paths.sort_unstable();
    }
    let mapped = trees.iter().filter(|t| !t.is_empty()).count();
    eprintln!("MeSH lookup: {mapped}/{n_ent} entities have tree placements; pair feature width {MESH_PAIR_DIM}");
    MeshFeatureTable { trees, categories }
}

fn category_pair_index(a: usize, b: usize) -> usize {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    lo * MESH_CATS - lo * lo.saturating_sub(1) / 2 + (hi - lo)
}

fn tree_distance(a: &str, b: &str) -> (usize, usize) {
    let aa: Vec<&str> = a.split('.').collect();
    let bb: Vec<&str> = b.split('.').collect();
    let common = aa.iter().zip(&bb).take_while(|(x, y)| x == y).count();
    (aa.len() + bb.len() - 2 * common, common)
}

/// Fixed MeSH face: category-pair indicators (the model learns train-only relation priors),
/// shared categories, tree depths, and closest-tree distance/common-ancestor depth.
fn mesh_pair(table: &MeshFeatureTable, a: u32, b: u32) -> Vec<f64> {
    let (ta, tb) = (&table.trees[a as usize], &table.trees[b as usize]);
    let (ca, cb) = (table.categories[a as usize], table.categories[b as usize]);
    let mut out = vec![0.0; MESH_PAIR_DIM];
    for cat in 0..MESH_CATS {
        let bit = 1u32 << cat;
        out[cat] = if (ca | cb) & bit != 0 { 1.0 } else { 0.0 };
        out[MESH_CATS + cat] = if ca & cb & bit != 0 { 1.0 } else { 0.0 };
    }
    let pair_off = 2 * MESH_CATS;
    for i in 0..MESH_CATS {
        if ca & (1 << i) == 0 {
            continue;
        }
        for j in 0..MESH_CATS {
            if cb & (1 << j) != 0 {
                out[pair_off + category_pair_index(i, j)] = 1.0;
            }
        }
    }
    let depth = |paths: &[String]| {
        paths
            .iter()
            .map(|p| p.split('.').count())
            .collect::<Vec<_>>()
    };
    let da = depth(ta);
    let db = depth(tb);
    let tree_off = pair_off + MESH_CAT_PAIRS;
    if !da.is_empty() && !db.is_empty() {
        let (mut min_dist, mut max_common) = (usize::MAX, 0usize);
        for x in ta {
            for y in tb {
                let (dist, common) = tree_distance(x, y);
                min_dist = min_dist.min(dist);
                max_common = max_common.max(common);
            }
        }
        out[tree_off] = *da.iter().chain(&db).min().unwrap() as f64;
        out[tree_off + 1] = *da.iter().chain(&db).max().unwrap() as f64;
        out[tree_off + 2] = ((ta.len() + tb.len()) as f64).ln_1p();
        out[tree_off + 3] = max_common as f64;
        out[tree_off + 4] = min_dist as f64;
    } else {
        out[tree_off..].fill(f64::NAN);
    }
    out
}

#[cfg(test)]
mod mesh_tests {
    use super::*;

    #[test]
    fn tree_distance_uses_segment_boundaries() {
        assert_eq!(tree_distance("D03.633.100", "D03.633.200"), (2, 2));
        assert_eq!(tree_distance("D03.6", "D04.6"), (4, 0));
    }

    #[test]
    fn mesh_pair_is_symmetric_and_encodes_shared_ontology() {
        let table = MeshFeatureTable {
            trees: vec![vec!["D03.633.100".into()], vec!["D03.633.200".into()]],
            categories: vec![1 << 3, 1 << 3],
        };
        let ab = mesh_pair(&table, 0, 1);
        let ba = mesh_pair(&table, 1, 0);
        assert_eq!(ab, ba);
        assert_eq!(ab.len(), MESH_PAIR_DIM);
        assert_eq!(ab[3], 1.0); // top-level D category present
        assert_eq!(ab[MESH_CATS + 3], 1.0); // shared D category
        let tree_off = 2 * MESH_CATS + MESH_CAT_PAIRS;
        assert_eq!(ab[tree_off + 3], 2.0); // deepest common ancestor
        assert_eq!(ab[tree_off + 4], 2.0); // tree distance
    }
}

#[cfg(test)]
mod free_energy_tests {
    use super::*;

    #[test]
    fn gaussian_free_energy_is_shard_merge_invariant_and_prefers_aligned_signal() {
        let xs = [
            -2.0f32, 1.0, -1.0, 0.5, 1.0, -0.5, 2.0, -1.0, -1.5, 0.5, -0.5, 1.0, 1.5, -0.5, 2.5,
            -1.5,
        ];
        let mut aligned = vec![0.0f32; 8 * R];
        let mut shuffled = vec![0.0f32; 8 * R];
        for i in 0..8 {
            aligned[i * R] = if xs[i * 2] > 0.0 { 1.0 } else { 0.0 };
            shuffled[i * R] = if i % 2 == 0 { 0.0 } else { 1.0 };
        }
        let mut whole = FoldTrainer::new(2, R, 1.0, true);
        whole.fold(&xs, &aligned, 8);
        let mut left = FoldTrainer::new(2, R, 1.0, true);
        left.fold(&xs[..8], &aligned[..4 * R], 4);
        let mut right = FoldTrainer::new(2, R, 1.0, true);
        right.fold(&xs[8..], &aligned[4 * R..], 4);
        left.merge(&right);
        let mut y_sq = [0.0f64; R];
        for row in aligned.chunks_exact(R) {
            for r in 0..R {
                y_sq[r] += f64::from(row[r] * row[r]);
            }
        }
        let f_whole = gaussian_free_energy_bits(&whole, &y_sq, 1.0);
        let f_merged = gaussian_free_energy_bits(&left, &y_sq, 1.0);
        let mut null_aligned = FoldTrainer::new(2, R, 1.0, true);
        null_aligned.fold(&xs, &shuffled, 8);
        let mut y_sq_shuffled = [0.0f64; R];
        for row in shuffled.chunks_exact(R) {
            for r in 0..R {
                y_sq_shuffled[r] += f64::from(row[r] * row[r]);
            }
        }
        let f_shuffled = gaussian_free_energy_bits(&null_aligned, &y_sq_shuffled, 1.0);
        assert!(
            (f_whole - f_merged).abs() < 1e-9,
            "merge changed F: {f_whole} vs {f_merged}"
        );
        assert!(
            f_whole < f_shuffled,
            "aligned signal must beat shuffled control: {f_whole} vs {f_shuffled}"
        );
    }
}

/// History-propagated ontology face (`_onto`). Static structure from the MeSH tree (two prefix
/// levels per tree number) and the PubTator variant -> gene link; every statistic is a fold over
/// the `<= cut` snapshot only, so a rare or new chemical/disease inherits its MeSH category's
/// relation history and a variant inherits its gene's. No labels are read.
struct OntoIndex {
    /// Per level (0: first tree segment, e.g. `D02`; 1: two segments, e.g. `D02.241`): category ids.
    cats: [Vec<Vec<u32>>; 2],
    n_cats: [usize; 2],
    /// Variant/SNP entity -> its `CorrespondingGene` entity, `u32::MAX` if none.
    gene_of: Vec<u32>,
}

/// One cut-off's ontology statistics: `[12 relation counts, total]` per category, per category
/// pair (level 0), and per entity (for the gene link).
struct OntoCut {
    cat_prof: [Vec<[f32; R + 1]>; 2],
    pair_hist: Table<u64, [u32; R + 1]>,
    ent_prof: Vec<[f32; R + 1]>,
}

const ONTO_CAT_CAP: usize = 6;
const ONTO_DIM: usize = 2 * 2 * (R + 1) + (R + 1) + 2 * (R + 1);

fn build_onto_index(split: &std::path::Path, mesh: &MeshFeatureTable, n_ent: usize) -> OntoIndex {
    let mut names: Vec<String> = Vec::with_capacity(n_ent);
    let mut by_name: Table<String, u32> = Table::with_capacity(n_ent);
    let entities = std::fs::File::open(split.join("entities.tsv")).expect("open entities.tsv");
    for line in BufReader::new(entities).lines() {
        let line = line.expect("read entities.tsv");
        let raw = line.splitn(3, '\t').nth(2).expect("entity id").to_string();
        by_name.insert_with(raw.clone(), names.len() as u32, |old, _| old);
        names.push(raw);
    }
    let mut cats: [Vec<Vec<u32>>; 2] = [vec![Vec::new(); n_ent], vec![Vec::new(); n_ent]];
    let mut intern: [Table<String, u32>; 2] = [Table::new(), Table::new()];
    let mut n_cats = [0usize; 2];
    for e in 0..n_ent {
        for tree in &mesh.trees[e] {
            let segs: Vec<&str> = tree.split('.').collect();
            for lvl in 0..2 {
                if segs.len() <= lvl {
                    continue;
                }
                let key = segs[..=lvl].join(".");
                let id = match intern[lvl].get(&key) {
                    Some(&id) => id,
                    None => {
                        let id = n_cats[lvl] as u32;
                        intern[lvl].insert_with(key, id, |old, _| old);
                        n_cats[lvl] += 1;
                        id
                    }
                };
                if !cats[lvl][e].contains(&id) && cats[lvl][e].len() < ONTO_CAT_CAP {
                    cats[lvl][e].push(id);
                }
            }
        }
    }
    let mut gene_of = vec![u32::MAX; n_ent];
    let mut linked = 0usize;
    for (e, name) in names.iter().enumerate() {
        if let Some(pos) = name.find("CorrespondingGene:") {
            let gid = name[pos + "CorrespondingGene:".len()..].split([';', ',']).next().unwrap_or("");
            if let Some(&g) = by_name.get(&format!("Gene|{gid}")) {
                gene_of[e] = g;
                linked += 1;
            }
        }
    }
    eprintln!("onto: {} level-1 / {} level-2 MeSH categories; {linked} variants linked to a gene", n_cats[0], n_cats[1]);
    OntoIndex { cats, n_cats, gene_of }
}

fn build_onto_cut(ix: &OntoIndex, pairs: &[(u32, u32)], recs: &[PairRec], n_ent: usize, test: bool) -> OntoCut {
    let mut cat_prof: [Vec<[f32; R + 1]>; 2] = [vec![[0.0; R + 1]; ix.n_cats[0]], vec![[0.0; R + 1]; ix.n_cats[1]]];
    let mut ent_prof = vec![[0.0f32; R + 1]; n_ent];
    let mut pair_hist: Table<u64, [u32; R + 1]> = Table::new();
    for (&(a, b), p) in pairs.iter().zip(recs) {
        let c = if test { p.cnt_te } else { p.cnt_tr };
        let mut m = [0u32; R + 1];
        for r in 0..R {
            if c[r] > 0 {
                m[r] = 1;
                m[R] = 1;
            }
        }
        if m[R] == 0 {
            continue;
        }
        for e in [a, b] {
            for r in 0..=R {
                ent_prof[e as usize][r] += m[r] as f32;
            }
            for lvl in 0..2 {
                for &cat in &ix.cats[lvl][e as usize] {
                    for r in 0..=R {
                        cat_prof[lvl][cat as usize][r] += m[r] as f32;
                    }
                }
            }
        }
        for &ca in &ix.cats[0][a as usize] {
            for &cb in &ix.cats[0][b as usize] {
                pair_hist.insert_with((u64::from(ca) << 32) | u64::from(cb), m, |old, new| {
                    std::array::from_fn(|r| old[r] + new[r])
                });
            }
        }
    }
    OntoCut { cat_prof, pair_hist, ent_prof }
}

/// Normalised relation profile `[12 shares, ln(1+total)]`; NaN when there is no history.
fn onto_norm(p: &[f32; R + 1], out: &mut Vec<f64>) {
    let t = f64::from(p[R]);
    for r in 0..R {
        out.push(if t > 0.0 { f64::from(p[r]) / t } else { f64::NAN });
    }
    out.push(t.ln_1p());
}

/// `mode`: 0 = MeSH-category blocks + variant->gene blocks, 1 = category blocks only,
/// 2 = variant->gene blocks only (attribution controls for `_onto`).
fn onto_pair(ix: &OntoIndex, cut: &OntoCut, a: u32, b: u32, mode: u8) -> Vec<f64> {
    let mut out = Vec::with_capacity(ONTO_DIM);
    for lvl in 0..2 {
        if mode == 2 {
            break;
        }
        for e in [a, b] {
            let cs = &ix.cats[lvl][e as usize];
            let mut acc = [0.0f32; R + 1];
            for &c in cs {
                let p = &cut.cat_prof[lvl][c as usize];
                let t = p[R].max(1.0);
                for r in 0..R {
                    acc[r] += p[r] / t;
                }
                acc[R] += p[R];
            }
            if cs.is_empty() {
                out.extend(std::iter::repeat(f64::NAN).take(R + 1));
            } else {
                let k = cs.len() as f32;
                for r in 0..R {
                    out.push(f64::from(acc[r] / k));
                }
                out.push(f64::from(acc[R] / k).ln_1p());
            }
        }
    }
    if mode != 2 {
        let mut ph = [0u32; R + 1];
        for &ca in &ix.cats[0][a as usize] {
            for &cb in &ix.cats[0][b as usize] {
                if let Some(h) = cut.pair_hist.get(&((u64::from(ca) << 32) | u64::from(cb))) {
                    for r in 0..=R {
                        ph[r] += h[r];
                    }
                }
            }
        }
        onto_norm(&std::array::from_fn(|r| ph[r] as f32), &mut out);
    }
    if mode != 1 {
        for e in [a, b] {
            let g = ix.gene_of[e as usize];
            if g == u32::MAX {
                out.extend(std::iter::repeat(f64::NAN).take(R + 1));
            } else {
                onto_norm(&cut.ent_prof[g as usize], &mut out);
            }
        }
    }
    out
}

/// Control: permute MeSH category assignments among entities of the SAME PubTator type that have
/// any placement (same permutation at both levels), keeping the category-size marginals but
/// destroying which entity belongs to which category.
fn permute_onto_cats(ix: &mut OntoIndex, types: &[u8], seed: u64) {
    let mut rng = Rng(0xA17C_5EED ^ seed);
    for t in 0..8u8 {
        let members: Vec<usize> = (0..ix.cats[0].len())
            .filter(|&e| types[e] == t && !ix.cats[0][e].is_empty())
            .collect();
        let mut order: Vec<usize> = (0..members.len()).collect();
        for i in (1..order.len()).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        for lvl in 0..2 {
            let snap: Vec<Vec<u32>> = members.iter().map(|&e| ix.cats[lvl][e].clone()).collect();
            for (k, &e) in members.iter().enumerate() {
                ix.cats[lvl][e] = snap[order[k]].clone();
            }
        }
    }
}

/// torchmetrics `Multilabel{Precision,Recall,F1Score}` at `threshold=0.5` (`preds > 0.5`), the
/// scoring HakkenOSS uses for THiGER (`zero_division=0`): macro = plain mean over ALL labels,
/// micro = pooled counts, weighted = by label support. Returns
/// `[macro P, macro R, macro F1, micro F1, weighted F1]`.
fn torch_report(sc: &[[f64; R]], y: &[[bool; R]]) -> [f64; 5] {
    let (mut tp, mut fp, mut fneg) = ([0.0f64; R], [0.0f64; R], [0.0f64; R]);
    for (s, t) in sc.iter().zip(y) {
        for r in 0..R {
            match (s[r] > 0.5, t[r]) {
                (true, true) => tp[r] += 1.0,
                (true, false) => fp[r] += 1.0,
                (false, true) => fneg[r] += 1.0,
                _ => {}
            }
        }
    }
    let prf = |a: f64, b: f64, c: f64| {
        let p = if a + b > 0.0 { a / (a + b) } else { 0.0 };
        let r = if a + c > 0.0 { a / (a + c) } else { 0.0 };
        let f = if 2.0 * a + b + c > 0.0 { 2.0 * a / (2.0 * a + b + c) } else { 0.0 };
        (p, r, f)
    };
    let (mut mp, mut mr, mut mf, mut wf, mut sup) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for r in 0..R {
        let (p, rc, f) = prf(tp[r], fp[r], fneg[r]);
        mp += p / R as f64;
        mr += rc / R as f64;
        mf += f / R as f64;
        let s = tp[r] + fneg[r];
        wf += s * f;
        sup += s;
    }
    let (_, _, micro) = prf(tp.iter().sum(), fp.iter().sum(), fneg.iter().sum());
    [mp, mr, mf, micro, if sup > 0.0 { wf / sup } else { 0.0 }]
}

/// THiGER's own task on THiGER's own rows (HakkenOSS `load_datamodule_step` +
/// `FactBatchUtils.to_so_batch_and_relations`), trained and scored here in Rust.
/// * train rows: unique (s,o) pairs with any fact first observed <= cut-off; label = multi-hot of
///   every relation on the pair in the train split (so the pair's own edges are in the context);
/// * val rows: unique pairs with any fact first observed in (cut-off, cut-off+h]; label = the
///   relations first observed in that window;
/// * val context: THiGER uses `train + val` (the target edges are inside the graph). Scored twice:
///   `train+val ctx` (THiGER's literal setup) and `train ctx` (target edges removed, leak-free).
/// Scoring is torchmetrics at threshold 0.5. Linear heads output unbounded scores, so their
/// fixed-0.5 columns are not meaningful; nDCG and AUPRC are threshold-free.
fn run_thiger_task(
    pairs: &[(u32, u32)],
    recs: &[PairRec],
    types: &[u8],
    n_ent: usize,
    c_te: u16,
    h: u16,
    n_train: usize,
    rounds: u32,
    seed: u64,
    models: &str,
) {
    let t0 = Instant::now();
    let in_train = |p: &PairRec| p.first.iter().any(|&y| y > 0 && y <= c_te);
    let in_val = |p: &PairRec| p.first.iter().any(|&y| y > c_te && y <= c_te + h);
    let mut tr: Vec<usize> = (0..pairs.len()).filter(|&i| in_train(&recs[i])).collect();
    let val: Vec<usize> = (0..pairs.len()).filter(|&i| in_val(&recs[i])).collect();
    eprintln!("thiger task: {} train pairs, {} val pairs (cut-off {c_te}, window ({c_te},{}])", tr.len(), val.len(), c_te + h);
    let mut rng = Rng(0x7a1e_65e5 ^ seed);
    for i in (1..tr.len()).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        tr.swap(i, j);
    }
    tr.truncate(n_train);
    let recs_full: Vec<PairRec> = recs
        .iter()
        .map(|p| PairRec { cnt_te: p.cnt_full, last_te: p.last_full, ..*p })
        .collect();
    let snap_ctx = snapshot(pairs, recs, n_ent, c_te, true);
    let fit = build_split(&tr, pairs, recs, types, &snap_ctx, c_te, (0, c_te), true);
    let val_clean = build_split(&val, pairs, recs, types, &snap_ctx, c_te, (c_te, c_te + h), true);
    drop(snap_ctx);
    let snap_full = snapshot(pairs, &recs_full, n_ent, c_te + h, true);
    let val_leaky = build_split(&val, pairs, &recs_full, types, &snap_full, c_te + h, (c_te, c_te + h), true);
    drop(snap_full);
    eprintln!("thiger task: features built ({:.1}s)", t0.elapsed().as_secs_f64());
    let rows = |s: &Split| -> Vec<Vec<f64>> { s.x.iter().map(|x| x.to_vec()).collect() };
    let (xf, xc, xl) = (rows(&fit), rows(&val_clean), rows(&val_leaky));
    let support: Vec<String> = (0..R)
        .map(|r| format!("{}={}", RELS[r], val_clean.y.iter().filter(|v| v[r]).count()))
        .collect();
    let train_share: Vec<String> = (0..R)
        .map(|r| format!("{}={:.3}", RELS[r], fit.y.iter().filter(|v| v[r]).count() as f64 / fit.y.len() as f64))
        .collect();
    println!("# hakken_tkg THiGER task — cut-off {c_te}, window ({c_te},{}], seed {seed}\n", c_te + h);
    println!("train pairs {} (label = all relations on the pair <= {c_te}); val pairs {} (label = relations first seen in the window)", fit.y.len(), val_clean.y.len());
    println!("val support: {}\ntrain label share: {}\n", support.join(", "), train_share.join(", "));
    println!("| Model | val context | macro P | macro R | macro F1 | micro F1 | weighted F1 | nDCG_mean | macro AUPRC | train s | infer s |\n|---|---|---|---|---|---|---|---|---|---|---|");
    for model in models.split(',') {
        let t_fit = Instant::now();
        let scorer: Box<dyn Fn(&[Vec<f64>]) -> Vec<[f64; R]>> = match model {
            "gbm" => Box::new(fit_gbm(&xf, &fit.y, rounds)),
            "ridge" => Box::new(fit_ridge(&xf, &fit.y, 1.0, 0, 0)),
            "rff" => Box::new(fit_ridge(&xf, &fit.y, 1.0, 1024, 0)),
            other => panic!("unknown model {other} (known: gbm, ridge, rff)"),
        };
        let train_s = t_fit.elapsed().as_secs_f64();
        for (label, x, s) in [("train ctx (leak-free)", &xc, &val_clean), ("train+val ctx (THiGER's)", &xl, &val_leaky)] {
            let t_inf = Instant::now();
            let sc = scorer(x);
            let infer_s = t_inf.elapsed().as_secs_f64();
            let tm = torch_report(&sc, &s.y);
            let ev = evaluate(&sc, &s.y, &[0.5; R]);
            println!(
                "| {model} | {label} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {train_s:.1} | {infer_s:.2} |",
                100.0 * tm[0], 100.0 * tm[1], 100.0 * tm[2], 100.0 * tm[3], 100.0 * tm[4], 100.0 * ev.ndcg, 100.0 * ev.auprc
            );
        }
        eprintln!("thiger task: {model} done (train {train_s:.1}s)");
    }
    println!("\nwall {:.1}s", t0.elapsed().as_secs_f64());
}
