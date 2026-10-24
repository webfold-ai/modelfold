//! hakken_split — build the PubTator3 temporal split for the Hakken protocol (arXiv 2609.04494)
//! as a fixed, seeded, on-disk dataset that `hakken_tkg` (and any other model) reads.
//!
//! Definitions (Hakken §4, transposed to PubTator3's 12 relation types):
//! * a fact is an unordered entity pair + relation type; its year is the publication year of the
//!   earliest PMID asserting it (first observation only, as in Hakken);
//! * at cut-off `C` with horizon `H`, an evaluation pair is a pair that gains >= 1 relation type
//!   first observed in `(C, C+H]`; its labels are exactly those new types, every other slot is
//!   negative (types already known at `C` are history, not labels);
//! * TEST window: `C = c_test`. Hakken-style validation = 100k random test-window pairs, removed
//!   from test (Hakken tunes thresholds/ensembles on these — post-cut-off data);
//! * TRAIN window: `C = c_test - H`, labels in `(c_test - H, c_test]` — entirely `<= c_test`, so a
//!   model fit here never sees test-period facts. 20% of it is held out as leak-free validation.
//!
//! The full temporal KG (`tkg.tsv`: pair, relation, year, row count) is written too, so any
//! snapshot `<= C` is derivable from the split directory alone.
//!
//! Usage:
//!   zcat relation2pubtator3.gz | cargo run --release --example hakken_split -- \
//!       years.tsv OUT_DIR [c_test=2020] [horizon=3] [seed=1]

#[path = "hakken/common.rs"]
mod common;

use common::{write_line, TkgRow, R, RELS, TYPES};
use hashtrinity::Table;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let years_path = args.get(1).expect("argv[1]: pmid\\tyear map");
    let out = Path::new(args.get(2).expect("argv[2]: output directory"));
    let arg = |i: usize, d: u64| args.get(i).map_or(d, |s| s.parse().expect("numeric arg"));
    let c_te = arg(3, 2020) as u16;
    let h = arg(4, 3) as u16;
    let seed = arg(5, 1);
    let c_tr = c_te - h;
    std::fs::create_dir_all(out).expect("create output dir");

    // ── PMID → year ──
    let mut year: Vec<u16> = Vec::new();
    for line in BufReader::new(std::fs::File::open(years_path).expect("open years")).lines() {
        let line = line.unwrap();
        let mut it = line.split('\t');
        let (Some(p), Some(y)) = (it.next(), it.next()) else { continue };
        let (Ok(p), Ok(y)) = (p.parse::<usize>(), y.parse::<u16>()) else { continue };
        if !(1800..=2100).contains(&y) {
            continue;
        }
        if p >= year.len() {
            year.resize(p + 1, 0);
        }
        year[p] = y;
    }
    let mapped = year.iter().filter(|&&y| y > 0).count();
    eprintln!("years: {mapped} pmids mapped ({:.1}s)", t0.elapsed().as_secs_f64());

    // ── Stream relations → (pair, rel, year) facts ──
    let mut ent: Table<String, u32> = Table::new();
    let mut key = String::new(); // reused probe buffer: no allocation per lookup
    let mut ent_names: Vec<String> = Vec::new();
    let mut types: Vec<u8> = Vec::new();
    let mut facts: Vec<(u64, u8, u16)> = Vec::with_capacity(40_000_000);
    let (mut rows, mut no_year, mut malformed, mut self_loops) = (0u64, 0u64, 0u64, 0u64);
    let mut pmids_seen: Vec<bool> = vec![false; year.len().max(45_000_000)];
    let (mut pmids_total, mut pmids_no_year) = (0u64, 0u64);
    let mut rd = BufReader::with_capacity(1 << 22, std::io::stdin().lock());
    let mut line = String::new();
    while rd.read_line(&mut line).unwrap() > 0 {
        rows += 1;
        let mut it = line.trim_end().split('\t');
        let parsed = (|| {
            let pmid: usize = it.next()?.parse().ok()?;
            let rel = it.next()?;
            let r = RELS.iter().position(|&x| x == rel)?;
            Some((pmid, r, it.next()?, it.next()?))
        })();
        let Some((pmid, r, e1, e2)) = parsed else {
            malformed += 1;
            line.clear();
            continue;
        };
        if pmid >= pmids_seen.len() {
            pmids_seen.resize(pmid + 1, false);
        }
        let y = year.get(pmid).copied().unwrap_or(0);
        if !pmids_seen[pmid] {
            pmids_seen[pmid] = true;
            pmids_total += 1;
            if y == 0 {
                pmids_no_year += 1;
            }
        }
        if y == 0 {
            no_year += 1;
            line.clear();
            continue;
        }
        let mut intern = |s: &str| -> Option<u32> {
            key.clear();
            key.push_str(s);
            if let Some(&i) = ent.get(&key) {
                return Some(i);
            }
            let t = TYPES.iter().position(|&t| s.split('|').next() == Some(t))? as u8;
            let i = types.len() as u32;
            ent.insert_with(s.to_string(), i, |old, _| old);
            ent_names.push(s.to_string());
            types.push(t);
            Some(i)
        };
        let (Some(a), Some(b)) = (intern(e1), intern(e2)) else {
            malformed += 1;
            line.clear();
            continue;
        };
        line.clear();
        if a == b {
            self_loops += 1;
            continue;
        }
        let (a, b) = if (types[a as usize], a) <= (types[b as usize], b) { (a, b) } else { (b, a) };
        facts.push(((u64::from(a) << 32) | u64::from(b), r as u8, y));
    }
    drop(ent);
    drop(pmids_seen);
    eprintln!("relations: {rows} rows → {} dated facts, {} entities ({:.1}s)", facts.len(), types.len(), t0.elapsed().as_secs_f64());

    // ── Temporal KG: sort, run-length (pair, rel, year) ──
    facts.sort_unstable();
    let mut tkg: Vec<TkgRow> = Vec::with_capacity(facts.len() / 2);
    for &(k, r, y) in &facts {
        match tkg.last_mut() {
            Some(t) if (u64::from(t.a) << 32 | u64::from(t.b)) == k && t.rel == r && t.year == y => t.n += 1,
            _ => tkg.push(TkgRow { a: (k >> 32) as u32, b: k as u32, rel: r, year: y, n: 1 }),
        }
    }
    drop(facts);

    // ── Windows: per pair, mask of relation types first observed inside the window ──
    let (mut train_w, mut test_w): (Vec<(u32, u32, u16)>, Vec<(u32, u32, u16)>) = (Vec::new(), Vec::new());
    let mut n_pairs = 0u64;
    let mut i = 0;
    while i < tkg.len() {
        let (a, b) = (tkg[i].a, tkg[i].b);
        let mut first = [0u16; R];
        while i < tkg.len() && tkg[i].a == a && tkg[i].b == b {
            let t = &tkg[i];
            if first[t.rel as usize] == 0 {
                first[t.rel as usize] = t.year; // rows are year-sorted within (pair, rel)
            }
            i += 1;
        }
        n_pairs += 1;
        let mask = |c: u16| (0..R).fold(0u16, |m, r| if first[r] > c && first[r] <= c + h { m | 1 << r } else { m });
        let (mtr, mte) = (mask(c_tr), mask(c_te));
        if mtr != 0 {
            train_w.push((a, b, mtr));
        }
        if mte != 0 {
            test_w.push((a, b, mte));
        }
    }

    // ── Seeded fold assignment ──
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ seed);
    let mut tr_order: Vec<usize> = (0..train_w.len()).collect();
    rng.shuffle(&mut tr_order);
    let n_val_lf = train_w.len() / 5;
    let mut tr_fold = vec![b'F'; train_w.len()];
    for &j in &tr_order[..n_val_lf] {
        tr_fold[j] = b'V';
    }
    let mut te_order: Vec<usize> = (0..test_w.len()).collect();
    rng.shuffle(&mut te_order);
    let n_val_h = 100_000.min(test_w.len() / 5);
    let mut te_fold = vec![b'T'; test_w.len()];
    for &j in &te_order[..n_val_h] {
        te_fold[j] = b'H';
    }

    // ── Write ──
    let mut w = common::writer(out, "entities.tsv");
    for (idx, (name, t)) in ent_names.iter().zip(&types).enumerate() {
        write_line(&mut w, format_args!("{idx}\t{t}\t{name}"));
    }
    w.flush().unwrap();
    let mut w = common::writer(out, "tkg.tsv");
    for t in &tkg {
        write_line(&mut w, format_args!("{}\t{}\t{}\t{}\t{}", t.a, t.b, t.rel, t.year, t.n));
    }
    w.flush().unwrap();
    for (name, win, fold) in [("train_window.tsv", &train_w, &tr_fold), ("test_window.tsv", &test_w, &te_fold)] {
        let mut w = common::writer(out, name);
        for (&(a, b, m), &f) in win.iter().zip(fold) {
            write_line(&mut w, format_args!("{a}\t{b}\t{m}\t{}", f as char));
        }
        w.flush().unwrap();
    }

    let support = |win: &[(u32, u32, u16)], fold: &[u8], want: u8| -> String {
        (0..R)
            .map(|r| {
                let n = win.iter().zip(fold).filter(|(p, &f)| f == want && p.2 & (1 << r) != 0).count();
                format!("{}:{n}", RELS[r])
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    let count = |fold: &[u8], want: u8| fold.iter().filter(|&&f| f == want).count();
    let coverage = 1.0 - pmids_no_year as f64 / pmids_total.max(1) as f64;
    let mut m = common::writer(out, "manifest.txt");
    let kv: Vec<(&str, String)> = vec![
        ("protocol", "hakken-2609.04494 on PubTator3 relation2pubtator3".into()),
        ("c_test", c_te.to_string()),
        ("c_train", c_tr.to_string()),
        ("horizon", h.to_string()),
        ("train_label_window", format!("({c_tr},{c_te}]")),
        ("test_label_window", format!("({c_te},{}]", c_te + h)),
        ("seed", seed.to_string()),
        ("relation_rows", rows.to_string()),
        ("rows_without_year", no_year.to_string()),
        ("rows_malformed", malformed.to_string()),
        ("rows_self_loop", self_loops.to_string()),
        ("pmids_total", pmids_total.to_string()),
        ("pmids_without_year", pmids_no_year.to_string()),
        ("year_coverage", format!("{coverage:.6}")),
        ("final", (coverage >= 0.99).to_string()),
        ("entities", types.len().to_string()),
        ("pairs", n_pairs.to_string()),
        ("tkg_rows", tkg.len().to_string()),
        ("train_window_pairs", train_w.len().to_string()),
        ("fit_pairs", count(&tr_fold, b'F').to_string()),
        ("val_leakfree_pairs", count(&tr_fold, b'V').to_string()),
        ("test_window_pairs", test_w.len().to_string()),
        ("val_hakken_pairs", count(&te_fold, b'H').to_string()),
        ("test_pairs", count(&te_fold, b'T').to_string()),
        ("support_fit", support(&train_w, &tr_fold, b'F')),
        ("support_test", support(&test_w, &te_fold, b'T')),
    ];
    for (k, v) in &kv {
        write_line(&mut m, format_args!("{k} = {v}"));
    }
    m.flush().unwrap();
    for (k, v) in &kv {
        eprintln!("{k} = {v}");
    }
    eprintln!("wrote {} ({:.1}s)", out.display(), t0.elapsed().as_secs_f64());
}
