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
//!   models: comma list of gbm, ridge, rff (random tanh lift + ridge) and their `_spec` variants
//!   (`_spec` adds spectral pair features)

#[path = "hakken/common.rs"]
mod common;

use common::{R, RELS};
use modelfold::boost::{apply_quantile_edges, fit_quantile_edges, train_gbm, GbmModel, Loss};
use modelfold::{Coupling, FoldTrainer, RandomLayer};
use rayon::prelude::*;
use hashtrinity::Table;
use std::time::Instant;


/// Per unordered pair: first year each relation was seen, and per-cut-off support counts.
#[derive(Clone, Copy, Default)]
struct PairRec {
    first: [u16; R],
    cnt_tr: [u16; R],
    cnt_te: [u16; R],
    last_tr: u16,
    last_te: u16,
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

fn snapshot(pairs: &[(u32, u32)], recs: &[PairRec], n_ent: usize, cut: u16, test: bool) -> Snapshot {
    let cnt = |p: &PairRec| if test { p.cnt_te } else { p.cnt_tr };
    let mut deg = vec![0u32; n_ent];
    let mut recent = vec![0u32; n_ent];
    let mut prof = vec![[0u32; R]; n_ent];
    for (&(a, b), p) in pairs.iter().zip(recs) {
        let c = cnt(p);
        if c.iter().all(|&x| x == 0) {
            continue;
        }
        let first = p.first.iter().filter(|&&y| y > 0).min().copied().unwrap_or(0);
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
    let rows: Vec<(usize, usize)> = (0..n_ent).map(|e| (off[e] as usize, off[e + 1] as usize)).collect();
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
        slices.par_iter_mut().for_each(|s| s.sort_unstable_by_key(|x| x.0));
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
    Snapshot { off, nbr, mask, deg, recent, prof, nprof }
}

const NF: usize = R + 3 + 3 + 5 + 2 * R + 3 + R + 2 * R;
/// Offset of the per-label two-hop block (the rule baseline reads it).
const TWO_HOP_OFF: usize = NF - 3 * R;

/// Pair features at a cut-off — every value is a fold over the `<= cut` snapshot only.
fn features(s: &Snapshot, types: &[u8], a: u32, b: u32, p: &PairRec, cut: u16, test: bool) -> [f64; NF] {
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
    f[k + 1] = if first_known == u16::MAX { f64::NAN } else { f64::from(cut - first_known) };
    f[k + 2] = if last == 0 { f64::NAN } else { f64::from(cut - last) };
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
            f[k] = if d == 0 { f64::NAN } else { f64::from(s.prof[e as usize][r]) / f64::from(d) };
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
    let (short, smask, long, lmask) = if ra.len() <= rb.len() { (ra, ma, rb, mb) } else { (rb, mb, ra, ma) };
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
            f[k] = if d == 0 { f64::NAN } else { f64::from(s.nprof[e as usize][r]) };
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

fn build_split(idx: &[usize], pairs: &[(u32, u32)], recs: &[PairRec], types: &[u8], snap: &Snapshot, cut: u16, h: u16, test: bool) -> Split {
    let rows: Vec<([f64; NF], [bool; R], usize)> = idx
        .par_iter()
        .map(|&i| {
            let (a, b) = pairs[i];
            let p = &recs[i];
            let y = std::array::from_fn(|r| p.first[r] > cut && p.first[r] <= cut + h);
            let tp = usize::from(types[a as usize]) * 8 + usize::from(types[b as usize]);
            (features(snap, types, a, b, p, cut, test), y, tp)
        })
        .collect();
    let mut s = Split { x: Vec::with_capacity(rows.len()), y: Vec::with_capacity(rows.len()), tp: Vec::with_capacity(rows.len()) };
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
    let r = if tp + fneg > 0.0 { tp / (tp + fneg) } else { 0.0 };
    let f = if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 };
    (p, r, f)
}

/// Score a method: `sc[i][r]` scores, thresholds from `thr`, labels `y`.
fn evaluate(sc: &[[f64; R]], y: &[[bool; R]], thr: &[f64; R]) -> Report {
    let n = y.len();
    let mut rep = Report::default();
    let support: Vec<f64> = (0..R).map(|r| y.iter().filter(|v| v[r]).count() as f64).collect();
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
            let dcg: f64 = (0..k).filter(|&j| y[i][o[j]]).map(|j| 1.0 / ((j + 2) as f64).log2()).sum();
            let idcg: f64 = (0..k.min(npos)).map(|j| 1.0 / ((j + 2) as f64).log2()).sum();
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
    let dir = std::path::PathBuf::from(args.get(1).expect("argv[1]: split directory written by hakken_split"));
    let arg = |i: usize, d: u64| args.get(i).map_or(d, |s| s.parse().expect("numeric arg"));
    let n_train = arg(2, 400_000) as usize;
    let rounds = arg(3, 150) as u32;
    let seed = arg(4, 1);
    let man = |k: &str| common::manifest_get(&dir, k).unwrap_or_else(|| panic!("manifest: missing {k}"));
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
            pair_ix.insert_with((u64::from(t.a) << 32) | u64::from(t.b), pairs.len() as u32, |old, _| old);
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
    }
    drop(tkg);
    eprintln!("split {}: {} entities, {} pairs, windows ({c_tr},{c_te}] / ({c_te},{}] ({:.1}s)", dir.display(), n_ent, pairs.len(), c_te + h, t0.elapsed().as_secs_f64());

    // ── Folds from the split files; the model only subsamples within them ──
    let lookup = |w: &common::WindowPair, c: u16| -> usize {
        let i = *pair_ix.get(&((u64::from(w.a) << 32) | u64::from(w.b))).expect("window pair missing from tkg.tsv") as usize;
        let mask = (0..R).fold(0u16, |m, r| {
            let y = recs[i].first[r];
            if y > c && y <= c + h { m | 1 << r } else { m }
        });
        assert_eq!(mask, w.mask, "split file disagrees with tkg.tsv for pair ({}, {})", w.a, w.b);
        i
    };
    let train_w = common::read_window(&dir, "train_window.tsv");
    let test_w = common::read_window(&dir, "test_window.tsv");
    let pick = |w: &[common::WindowPair], c: u16, fold: u8| -> Vec<usize> { w.iter().filter(|p| p.fold == fold).map(|p| lookup(p, c)).collect() };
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

    let snap_tr = snapshot(&pairs, &recs, n_ent, c_tr, false);
    let fit = build_split(&fit_idx, &pairs, &recs, &types, &snap_tr, c_tr, h, false);
    let val_lf = build_split(&val_lf_idx, &pairs, &recs, &types, &snap_tr, c_tr, h, false);
    drop(snap_tr);
    let snap_te = snapshot(&pairs, &recs, n_ent, c_te, true);
    let val_h = build_split(&val_h_idx, &pairs, &recs, &types, &snap_te, c_te, h, true);
    let test = build_split(&test_idx, &pairs, &recs, &types, &snap_te, c_te, h, true);
    drop(snap_te);
    eprintln!("features: fit {} / val_lf {} / val_hakken {} / test {} ({:.1}s)", fit.y.len(), val_lf.y.len(), val_h.y.len(), test.y.len(), t0.elapsed().as_secs_f64());

    // ── Baselines (all fit on the train window only) ──
    let nf = fit.y.len() as f64;
    let prior: [f64; R] = std::array::from_fn(|r| fit.y.iter().filter(|v| v[r]).count() as f64 / nf);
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
        ("Random", Box::new(|_, _, rng| std::array::from_fn(|_| rng.unit()))),
        ("Label prior (global)", Box::new(|_, _, _| prior)),
        ("Label prior (type pair)", Box::new(|s, i, _| std::array::from_fn(|r| tp_prior(s.tp[i], r)))),
        (
            "Entity label profiles + type prior",
            Box::new(|s, i, _| {
                std::array::from_fn(|r| {
                    let ps = s.x[i][prof_off + r];
                    let po = s.x[i][prof_off + R + r];
                    tp_prior(s.tp[i], r) + if ps.is_nan() { 0.0 } else { ps } + if po.is_nan() { 0.0 } else { po }
                })
            }),
        ),
        (
            "Rule: per-label 2-hop CN + PA",
            Box::new(|s, i, _| std::array::from_fn(|r| s.x[i][two_hop_off + r] + 1e-3 * s.x[i][prof_off - 1])),
        ),
    ];

    // ── Model registry: every model reads the same splits and is scored by the same scorer ──
    let wanted: Vec<String> = args.get(5).map_or("gbm".to_string(), String::clone).split(',').map(str::to_string).collect();
    let need_spec = wanted.iter().any(|m| m.ends_with("_spec"));
    let spec_r = 16usize;
    // Spectral pair lift at each cut-off (closed-form stand-in for the per-snapshot GNN encoder).
    let (spec_tr, spec_te) = if need_spec {
        let t = Instant::now();
        let e_tr = spectral_embed(&pairs, &recs, n_ent, false, spec_r, 25);
        let e_te = spectral_embed(&pairs, &recs, n_ent, true, spec_r, 25);
        eprintln!("spectral: r={spec_r}, cone train {:.4} / test {:.4} ({:.1}s)", e_tr.1, e_te.1, t.elapsed().as_secs_f64());
        (Some(e_tr.0), Some(e_te.0))
    } else {
        (None, None)
    };
    let with_spec = |s: &Split, idx: &[usize], emb: &Option<Vec<f32>>| -> Vec<Vec<f64>> {
        s.x.iter()
            .zip(idx)
            .map(|(x, &i)| {
                let mut v = x.to_vec();
                if let Some(e) = emb {
                    v.extend(spectral_pair(e, spec_r, pairs[i].0, pairs[i].1));
                }
                v
            })
            .collect()
    };
    let plain = |s: &Split| -> Vec<Vec<f64>> { s.x.iter().map(|x| x.to_vec()).collect() };

    let header = "| Method | macro P | macro R | macro F1 | w P | w R | w F1 | nDCG_mean | top1 mF1 | top3 mF1 | top5 mF1 | macro AUPRC |\n|---|---|---|---|---|---|---|---|---|---|---|---|";
    let mut out_h = vec![header.to_string()];
    let mut out_lf = vec![header.to_string()];
    let mut timings: Vec<String> = Vec::new();
    let score_all = |m: &Scorer, s: &Split, rng: &mut Rng| -> Vec<[f64; R]> { (0..s.y.len()).map(|i| m(s, i, rng)).collect() };
    for (name, m) in methods.drain(..) {
        let mut rng_m = Rng(0x2545_f491_4f6c_dd1d ^ seed);
        let st = score_all(&m, &test, &mut rng_m);
        let sh = score_all(&m, &val_h, &mut rng_m);
        let sl = score_all(&m, &val_lf, &mut rng_m);
        out_h.push(row(&evaluate(&st, &test.y, &tune(&sh, &val_h.y)), name));
        out_lf.push(row(&evaluate(&st, &test.y, &tune(&sl, &val_lf.y)), name));
    }

    for model in &wanted {
        let spec = model.ends_with("_spec");
        let (xf, xl, xh, xt) = if spec {
            (
                with_spec(&fit, &fit_idx, &spec_tr),
                with_spec(&val_lf, &val_lf_idx, &spec_tr),
                with_spec(&val_h, &val_h_idx, &spec_te),
                with_spec(&test, &test_idx, &spec_te),
            )
        } else {
            (plain(&fit), plain(&val_lf), plain(&val_h), plain(&test))
        };
        let t_fit = Instant::now();
        let scorer: Box<dyn Fn(&[Vec<f64>]) -> Vec<[f64; R]>> = match model.trim_end_matches("_spec") {
            "gbm" => Box::new(fit_gbm(&xf, &fit.y, rounds)),
            "ridge" => Box::new(fit_ridge(&xf, &fit.y, 1.0, 0)),
            "rff" => Box::new(fit_ridge(&xf, &fit.y, 1.0, 1024)),
            other => panic!("unknown model {other} (known: gbm, ridge, rff, and *_spec of each)"),
        };
        let train_s = t_fit.elapsed().as_secs_f64();
        let t_inf = Instant::now();
        let st = scorer(&xt);
        let infer_s = t_inf.elapsed().as_secs_f64();
        let (sl, sh) = (scorer(&xl), scorer(&xh));
        let label = format!("**{model} (ours)**");
        out_h.push(row(&evaluate(&st, &test.y, &tune(&sh, &val_h.y)), &label));
        out_lf.push(row(&evaluate(&st, &test.y, &tune(&sl, &val_lf.y)), &label));
        timings.push(format!("| {model} | {} | {train_s:.1} | {infer_s:.2} |", xf[0].len()));
        eprintln!("model {model}: train {train_s:.1}s, test inference {infer_s:.2}s");
    }

    let support: Vec<String> = (0..R).map(|r| format!("{}={}", RELS[r], test.y.iter().filter(|v| v[r]).count())).collect();
    println!("# hakken_tkg — PubTator3, cut-off {c_te}, horizon {h}y, seed {seed}\n");
    println!("train window: features <= {c_tr}, labels ({c_tr},{c_te}]; fit pairs {}; test pairs {}", fit.y.len(), test.y.len());
    println!("test label support: {}\n", support.join(", "));
    println!("## Thresholds tuned Hakken-style (100k post-cut-off pairs, excluded from test)\n\n{}\n", out_h.join("\n"));
    println!("## Thresholds tuned leak-free (held-out train-window pairs, nothing after {c_te})\n\n{}\n", out_lf.join("\n"));
    println!("## Cost (CPU, this host)\n\n| model | features | train s | test inference s |\n|---|---|---|---|\n{}\n", timings.join("\n"));
    println!("GBM: {R} logistic models, {rounds} rounds, depth 6, 64 bins. Total wall {:.1}s", t0.elapsed().as_secs_f64());
}

/// One logistic `boost::GbmModel` per label on quantile-binned columns (edges fit on the fit fold).
fn fit_gbm(x: &[Vec<f64>], y: &[[bool; R]], rounds: u32) -> impl Fn(&[Vec<f64>]) -> Vec<[f64; R]> {
    let nf = x[0].len();
    let edges: Vec<Vec<f64>> = (0..nf).into_par_iter().map(|j| fit_quantile_edges(&x.iter().map(|r| r[j]).collect::<Vec<_>>(), 64)).collect();
    let cols: Vec<Vec<u32>> = (0..nf).into_par_iter().map(|j| apply_quantile_edges(&x.iter().map(|r| r[j]).collect::<Vec<_>>(), &edges[j])).collect();
    let t = Instant::now();
    let models: Vec<GbmModel> = (0..R)
        .map(|r| {
            let yr: Vec<f64> = y.iter().map(|v| if v[r] { 1.0 } else { 0.0 }).collect();
            let m = train_gbm(&cols, &yr, 64, 1.0, 0.0, 6, 50, rounds, 0.1, Loss::Logistic);
            eprintln!("  gbm[{}] done ({:.1}s)", RELS[r], t.elapsed().as_secs_f64());
            m
        })
        .collect();
    move |rows: &[Vec<f64>]| {
        rows.par_iter()
            .map(|row| {
                let b: Vec<u32> = (0..nf).map(|j| apply_quantile_edges(&[row[j]], &edges[j])[0]).collect();
                std::array::from_fn(|r| models[r].predict_proba_row(&b))
            })
            .collect()
    }
}

/// Closed-form multi-output ridge (`FoldTrainer`: one XᵀX fold, one solve, no gradient steps) on
/// z-scored features with mean imputation and a missing indicator per column that has NaNs.
fn fit_ridge(x: &[Vec<f64>], y: &[[bool; R]], ridge: f64, rff: usize) -> impl Fn(&[Vec<f64>]) -> Vec<[f64; R]> {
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
            out.push(if r[j].is_nan() { 0.0 } else { ((r[j] - mean[j]) / sd[j]) as f32 });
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
    let mut tr = FoldTrainer::new(lifted, R, ridge * n.max(1.0) / 1e4, true);
    for (xc, yc) in x.chunks(16_384).zip(y.chunks(16_384)) {
        let mut buf = Vec::with_capacity(xc.len() * width);
        for r in xc {
            encode(r, &mut buf);
        }
        let ys: Vec<f32> = yc.iter().flat_map(|v| v.iter().map(|&b| if b { 1.0 } else { 0.0 })).collect();
        tr.fold(&lift(buf, xc.len()), &ys, xc.len());
    }
    let head = tr.solve(None);
    move |rows: &[Vec<f64>]| {
        rows.par_chunks(4096)
            .flat_map_iter(|chunk| {
                let mut buf = Vec::with_capacity(chunk.len() * width);
                for r in chunk {
                    encode(r, &mut buf);
                }
                let p = head.predict(&lift(buf, chunk.len()), chunk.len());
                (0..chunk.len()).map(move |i| std::array::from_fn(|r| p[i * R + r])).collect::<Vec<[f64; R]>>()
            })
            .collect()
    }
}

/// Spectral node coordinates at a cut-off: `Coupling` over the snapshot graph with symmetric
/// normalisation `w = 1/sqrt(d_a d_b)` (so the top modes are structure, not hub degree), top-`r`
/// modes by deflated power iteration. Returns a flat `[n_ent * r]` table and the cone fraction.
fn spectral_embed(pairs: &[(u32, u32)], recs: &[PairRec], n_ent: usize, test: bool, r: usize, iters: usize) -> (Vec<f32>, f64) {
    let live = |p: &PairRec| (if test { p.cnt_te } else { p.cnt_tr }).iter().any(|&c| c > 0);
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
            c.fold(a, b, 1.0 / (f64::from(deg[a as usize]) * f64::from(deg[b as usize])).sqrt());
        }
    }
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
    let (na, nb) = (ea.iter().map(|x| f64::from(x * x)).sum::<f64>().sqrt(), eb.iter().map(|x| f64::from(x * x)).sum::<f64>().sqrt());
    let dot: f64 = v.iter().sum();
    v.push(if na > 0.0 && nb > 0.0 { dot / (na * nb) } else { 0.0 });
    v.push(na);
    v.push(nb);
    v
}
