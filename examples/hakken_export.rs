//! hakken_export — write a `hakken_split` directory in HakkenOSS's dataset-preparation input
//! format, so the reference THiGER (SonyResearch/HakkenOSS, `hakken-models`) trains on exactly
//! the facts and pairs our models see.
//!
//! HakkenOSS `processor_pubtator.py` keeps one row per (subject, relation, object) with
//! `year = min(PMID years)` and `number_of_occurrences = len(years)`, upper-cased domain and
//! relation. We reproduce that, with two deliberate, documented choices:
//! * `node_id` is the raw PubTator `Type|ID` (HakkenOSS uses `md5("Type|ID")`; any unique string
//!   works for its mapping step, and the raw id joins straight back to our split);
//! * facts first observed after `c_test + horizon` are dropped (HakkenOSS keeps everything and
//!   relies on `temporal_partitions`; dropping them here guarantees nothing past the test window
//!   can reach the context graph).
//! `number_of_occurrences` counts rows up to `c_test + horizon`, as HakkenOSS counts all years.
//!
//! Usage: cargo run --release --example hakken_export -- SPLIT_DIR OUT_DIR

#[path = "hakken/common.rs"]
mod common;

use common::{write_line, R, RELS, TYPES};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(args.get(1).expect("argv[1]: split directory"));
    let out = Path::new(args.get(2).expect("argv[2]: output directory"));
    std::fs::create_dir_all(out).expect("create output dir");
    let man = |k: &str| common::manifest_get(dir, k).unwrap_or_else(|| panic!("manifest: missing {k}"));
    let last_year: u16 = man("c_test").parse::<u16>().unwrap() + man("horizon").parse::<u16>().unwrap();

    // entities.tsv: idx, type_idx, raw "Type|ID"
    let mut names: Vec<String> = Vec::new();
    let mut types: Vec<u8> = Vec::new();
    let f = std::fs::File::open(dir.join("entities.tsv")).expect("entities.tsv");
    for line in BufReader::new(f).lines() {
        let line = line.unwrap();
        let mut it = line.splitn(3, '\t');
        let (_, t, name) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
        types.push(t.parse().unwrap());
        names.push(name.to_string());
    }
    let mut w = common::writer(out, "nodes_corrected.tsv");
    write_line(&mut w, format_args!("node_id\tnode_domain\tnode_name\tnode_domain_id"));
    for (name, &t) in names.iter().zip(&types) {
        let domain_id = name.split_once('|').map_or("", |(_, id)| id);
        write_line(&mut w, format_args!("{name}\t{}\t{name}\t{domain_id}", TYPES[t as usize].to_uppercase()));
    }
    w.flush().unwrap();

    // tkg.tsv is sorted by (a, b, rel, year): first row of a run is the first year.
    let tkg = common::read_tkg(dir);
    let mut w = common::writer(out, "edges.tsv");
    write_line(&mut w, format_args!("subject_id\tsubject_domain\trelation_type\tobject_id\tobject_domain\tyear\tnumber_of_occurrences"));
    let (mut facts, mut dropped_late) = (0u64, 0u64);
    let mut per_rel = [0u64; R];
    let mut i = 0;
    while i < tkg.len() {
        let (a, b, rel, first) = (tkg[i].a, tkg[i].b, tkg[i].rel, tkg[i].year);
        let mut n = 0u64;
        while i < tkg.len() && tkg[i].a == a && tkg[i].b == b && tkg[i].rel == rel {
            if tkg[i].year <= last_year {
                n += u64::from(tkg[i].n);
            }
            i += 1;
        }
        if first > last_year {
            dropped_late += 1;
            continue;
        }
        facts += 1;
        per_rel[rel as usize] += 1;
        let (sa, sb) = (&names[a as usize], &names[b as usize]);
        write_line(
            &mut w,
            format_args!(
                "{sa}\t{}\t{}\t{sb}\t{}\t{first}\t{n}",
                TYPES[types[a as usize] as usize].to_uppercase(),
                RELS[rel as usize].to_uppercase(),
                TYPES[types[b as usize] as usize].to_uppercase()
            ),
        );
    }
    w.flush().unwrap();
    eprintln!("nodes {} | facts {facts} (dropped {dropped_late} first observed after {last_year})", names.len());
    for r in 0..R {
        eprintln!("  {} {}", RELS[r], per_rel[r]);
    }
}
