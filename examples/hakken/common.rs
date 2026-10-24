//! Shared format for the Hakken-protocol PubTator3 benchmark: label/type vocabularies and the
//! on-disk temporal split written by `hakken_split` and read by `hakken_tkg`.
//!
//! Split directory layout (all TSV, no header, `#` lines are comments):
//!   entities.tsv      idx  type_idx  pubtator_id          (idx order = interning order)
//!   tkg.tsv           a  b  rel_idx  year  n_rows         (sorted; a<b by (type, idx) role order)
//!   train_window.tsv  a  b  new_mask  fold               (fold: F = fit, V = leak-free validation)
//!   test_window.tsv   a  b  new_mask  fold               (fold: T = test, H = Hakken-style validation)
//!   manifest.txt      key = value
//! `new_mask` bit r set  <=>  relation RELS[r] is first observed for the pair inside the window.

#![allow(dead_code)]

use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// PubTator3 relation types, in bit order.
pub const RELS: [&str; 12] = [
    "associate",
    "cause",
    "compare",
    "cotreat",
    "drug_interact",
    "inhibit",
    "interact",
    "negative_correlate",
    "positive_correlate",
    "prevent",
    "stimulate",
    "treat",
];
/// Number of relation labels.
pub const R: usize = RELS.len();
/// PubTator3 entity types, in index order.
pub const TYPES: [&str; 7] = [
    "Chemical",
    "Disease",
    "Gene",
    "SNP",
    "DNAMutation",
    "ProteinMutation",
    "Mutation",
];

/// One temporal-KG row: `n` relation rows for `(a, b, rel)` in publications of `year`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TkgRow {
    pub a: u32,
    pub b: u32,
    pub rel: u8,
    pub year: u16,
    pub n: u32,
}

/// One evaluation pair of a window.
#[derive(Clone, Copy, Debug)]
pub struct WindowPair {
    pub a: u32,
    pub b: u32,
    pub mask: u16,
    pub fold: u8,
}

pub fn writer(dir: &Path, name: &str) -> BufWriter<std::fs::File> {
    BufWriter::with_capacity(1 << 20, std::fs::File::create(dir.join(name)).unwrap_or_else(|e| panic!("create {name}: {e}")))
}

fn lines(dir: &Path, name: &str) -> impl Iterator<Item = String> {
    let f = std::fs::File::open(dir.join(name)).unwrap_or_else(|e| panic!("open {name}: {e}"));
    BufReader::with_capacity(1 << 22, f).lines().map(Result::unwrap).filter(|l| !l.starts_with('#') && !l.is_empty())
}

/// Entity type index per entity idx.
pub fn read_entity_types(dir: &Path) -> Vec<u8> {
    lines(dir, "entities.tsv")
        .map(|l| l.split('\t').nth(1).expect("entities: type column").parse().expect("entities: type idx"))
        .collect()
}

pub fn read_tkg(dir: &Path) -> Vec<TkgRow> {
    lines(dir, "tkg.tsv")
        .map(|l| {
            let mut it = l.split('\t').map(|v| v.parse::<u32>().expect("tkg: numeric"));
            let mut nx = || it.next().expect("tkg: 5 columns");
            TkgRow { a: nx(), b: nx(), rel: nx() as u8, year: nx() as u16, n: nx() }
        })
        .collect()
}

pub fn read_window(dir: &Path, name: &str) -> Vec<WindowPair> {
    lines(dir, name)
        .map(|l| {
            let mut it = l.split('\t');
            let mut nx = || it.next().expect("window: 4 columns");
            WindowPair {
                a: nx().parse().unwrap(),
                b: nx().parse().unwrap(),
                mask: nx().parse().unwrap(),
                fold: nx().as_bytes()[0],
            }
        })
        .collect()
}

/// `key = value` manifest lookup.
pub fn manifest_get(dir: &Path, key: &str) -> Option<String> {
    lines(dir, "manifest.txt").find_map(|l| {
        let (k, v) = l.split_once(" = ")?;
        (k == key).then(|| v.to_string())
    })
}

pub fn write_line(w: &mut impl Write, s: std::fmt::Arguments) {
    w.write_fmt(s).expect("write");
    w.write_all(b"\n").expect("write");
}
