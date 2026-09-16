//! `toolcorpus_fold` — fold real HF tool-calling corpora (sangdb column format, from
//! `bedrock`'s `parquet-ingest`) into a `TokenCountLM`, tokenized by a real checkpoint's own
//! tokenizer. One pass per row, no gradient — the same "forward-only finetuning" the doctrine
//! prescribes (`finetune.rs`), just at real corpus scale instead of a handful of hand-picked
//! examples.
//!
//! Dataset-agnostic on purpose: every `str` column in a table's `schema.tsv` is real text (chat
//! transcripts, tool schemas, JSON-flattened conversations), so each row's training text is just
//! its string columns concatenated in schema order.
//!
//! **Tokenize the dictionary, not the rows.** sangdb already dictionary-encodes every `str`
//! column — measured directly on the real corpus: glaive's `system` column has 36,536 distinct
//! values across 112,960 rows (68% share one with another row), `chat` 89,170/112,960. Tokenizing
//! per *row* (the first version of this tool) re-ran full BPE merge on identical text tens of
//! thousands of times. Tokenizing per *distinct dictionary entry* — once — then concatenating
//! already-tokenized id arrays by dictionary index per row turns that redundant work into O(1)
//! array lookups. This is the real fix for tokenize time; see `tok_profile.rs` for the row-length
//! tail that additionally motivated the length cap below.
//!
//! ```text
//! cargo run -p modelfold --release --example toolcorpus_fold -- \
//!   <sangdb-root> <tokenizer-dir> <order> <table> [<table> ...]
//! ```

use modelfold::tokenizer::Tokenizer;
use modelfold::TokenCountLM;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn unescape_entry(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn read_dict(path: &Path) -> Vec<String> {
    fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {path:?}: {e}"))
        .lines()
        .map(unescape_entry)
        .collect()
}

fn read_col_u64(path: &Path) -> Vec<u64> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    assert_eq!(raw.len() % 8, 0, "{path:?} is not a whole number of u64s");
    raw.chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

// Same rationale as before: a real multi-turn conversation can run to 10K+ characters and BPE
// merge is O(n log n) in a row's initial per-character symbol count (measured: one 12,049-char
// value took 1.3s alone). Applied per dictionary ENTRY now, not per row — cheaper to reason about
// and the entries are exactly the unit this tool tokenizes.
const MAX_CHARS: usize = 4000;

fn capped(mut s: String) -> String {
    if s.len() > MAX_CHARS {
        let cut = s
            .char_indices()
            .map(|(i, _)| i)
            .nth(MAX_CHARS)
            .unwrap_or(s.len());
        s.truncate(cut);
    }
    s
}

/// One table's rows as pre-tokenized id arrays, built by tokenizing each str column's *distinct*
/// dictionary entries once (in parallel) and concatenating by dictionary index per row — no row
/// ever gets its raw text rebuilt or re-tokenized.
fn table_row_ids(dir: &Path, tok: &Tokenizer) -> Vec<Vec<u32>> {
    let schema = fs::read_to_string(dir.join("schema.tsv"))
        .unwrap_or_else(|e| panic!("read {dir:?}/schema.tsv: {e}"));
    let mut num_rows = 0usize;
    // Per str column: (row -> dict index) and (dict index -> tokenized ids).
    let mut cols: Vec<(Vec<u64>, Vec<Vec<u32>>)> = Vec::new();
    for line in schema.lines() {
        let Some((name, kind)) = line.split_once('\t') else {
            continue;
        };
        if kind != "str" {
            continue;
        }
        let row_idx = read_col_u64(&dir.join(format!("{name}.col")));
        let dict = read_dict(&dir.join(format!("{name}.dict")));
        num_rows = num_rows.max(row_idx.len());
        let tokenized: Vec<Vec<u32>> = dict
            .into_par_iter()
            .map(|entry| {
                let entry = capped(entry);
                tok.encode(&entry).iter().map(|&t| t as u32).collect()
            })
            .collect();
        cols.push((row_idx, tokenized));
    }
    (0..num_rows)
        .map(|r| {
            let mut ids: Vec<u32> = Vec::new();
            for (row_idx, tokenized) in &cols {
                if let Some(&di) = row_idx.get(r) {
                    if let Some(piece) = tokenized.get(di as usize) {
                        if !piece.is_empty() {
                            ids.extend_from_slice(piece);
                        }
                    }
                }
            }
            ids
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!(
            "usage: toolcorpus_fold <sangdb-root> <tokenizer-dir> <order> <table> [<table> ...]"
        );
        std::process::exit(2);
    }
    let sangdb_root = Path::new(&args[1]);
    let tok_dir = &args[2];
    let order: usize = args[3].parse().expect("order must be a number");
    let tables = &args[4..];

    let tok = Tokenizer::from_file(&format!("{tok_dir}/tokenizer.json"));
    let vocab = tok.vocab_size();
    eprintln!(
        "tokenizer: {vocab} vocab, order {order}, {} threads",
        rayon::current_num_threads()
    );

    let t_tok = Instant::now();
    let mut all_ids: Vec<Vec<u32>> = Vec::new();
    for table in tables {
        let dir = sangdb_root.join(table);
        let rows = table_row_ids(&dir, &tok);
        eprintln!("{table}: {} rows tokenized (dictionary-cached)", rows.len());
        all_ids.extend(rows.into_iter().filter(|ids| ids.len() >= 2));
    }
    eprintln!(
        "tokenized {} rows in {:.3}s ({} threads, dictionary-cached)",
        all_ids.len(),
        t_tok.elapsed().as_secs_f64(),
        rayon::current_num_threads()
    );

    // One shared buffer, not one `Vec<u32>` per row: `fold_ranges_par(tokens, ranges)` folds a
    // range as two integers, "the caller just stops naming every position" (its own doc) — the
    // earlier `Vec<Vec<usize>>` of every position, and then a `Vec<Vec<u32>>` per row on top of
    // that, were the real cause of the last two OOMs. Rows are unrelated examples, though, and
    // `fold_range`'s context reads backward past its own `start` into whatever precedes it in the
    // buffer (its own doc: "context still reaches into the full buffer") — naively concatenating
    // would pollute counts with n-grams that splice one row's tail onto the next row's head. Fix:
    // separate rows with Gemma3's own real EOS id (`generation_config.json`: eos_token_id includes
    // 1) — exactly how real LM pretraining packs independent examples, and any n-gram spanning the
    // separator is inert at inference (a real query never carries a raw EOS mid-context).
    const EOS: u32 = 1;
    let t_flat = Instant::now();
    let total_len: usize = all_ids.iter().map(|ids| ids.len() + 1).sum();
    let mut all_tokens: Vec<u32> = Vec::with_capacity(total_len);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(all_ids.len());
    for ids in &all_ids {
        let start = all_tokens.len();
        all_tokens.extend_from_slice(ids);
        all_tokens.push(EOS);
        ranges.push((start, all_tokens.len()));
    }
    let total_tokens = all_tokens.len() as u64;
    drop(all_ids);
    eprintln!(
        "flat buffer built: {total_tokens} tokens, {} ranges, in {:.3}s",
        ranges.len(),
        t_flat.elapsed().as_secs_f64()
    );

    let t_distinct = Instant::now();
    let distinct: HashSet<u32> = all_tokens.par_iter().copied().collect();
    eprintln!(
        "distinct counted: {} in {:.3}s",
        distinct.len(),
        t_distinct.elapsed().as_secs_f64()
    );

    if std::env::var("SCALE_TEST").is_ok() {
        eprintln!("SCALE_TEST: fold_ranges_par at increasing prefix sizes, fresh table each time");
        for &n in &[1_000usize, 5_000, 20_000, 50_000, ranges.len()] {
            let n = n.min(ranges.len());
            let sub = &ranges[..n];
            let n_tok: u64 = sub.iter().map(|&(a, b)| (b - a) as u64).sum();
            let mut probe = TokenCountLM::with_capacity(order, vocab, n_tok as usize);
            let t = Instant::now();
            probe.fold_ranges_par(&all_tokens, sub);
            let dt = t.elapsed().as_secs_f64();
            eprintln!(
                "  n={n} rows, {n_tok} tokens: {:.3}s ({:.6}ms/token)",
                dt,
                dt * 1000.0 / n_tok.max(1) as f64
            );
            if let Ok(dir) = std::env::var("SCALE_SAVE") {
                let out = format!("{dir}/probe_{n}.seed");
                let ts = Instant::now();
                probe
                    .save(&out)
                    .unwrap_or_else(|e| panic!("save {out}: {e}"));
                let bytes = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
                eprintln!(
                    "    saved -> {out} ({bytes} bytes, {:.3}s)",
                    ts.elapsed().as_secs_f64()
                );
            }
        }
        std::process::exit(0);
    }

    let mut lm = TokenCountLM::with_capacity(order, vocab, total_tokens as usize);
    eprintln!("starting fold_ranges_par...");
    let t0 = Instant::now();
    lm.fold_ranges_par(&all_tokens, &ranges);
    let fold_time = t0.elapsed();
    eprintln!("fold_ranges_par done in {:.3}s", fold_time.as_secs_f64());

    println!(
        "folded {total_tokens} tokens, {} distinct real tokens, order {order}, chunked parallel fold + merge, no gradient",
        distinct.len()
    );
    println!(
        "fold time: {:.3}s ({:.5}ms/token)",
        fold_time.as_secs_f64(),
        fold_time.as_secs_f64() * 1000.0 / total_tokens.max(1) as f64
    );
    println!("link_conflicts (real, measured): {}", lm.link_conflicts());

    if let Ok(out) = std::env::var("SAVE_SEED") {
        let t_save = Instant::now();
        lm.save(&out).unwrap_or_else(|e| panic!("save {out}: {e}"));
        let bytes = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
        println!(
            "saved seed -> {out} ({bytes} bytes, {:.3}s)",
            t_save.elapsed().as_secs_f64()
        );
    }
}
