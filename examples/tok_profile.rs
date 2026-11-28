//! `tok_profile <iotadb-table-dir> <tokenizer-dir> [n_rows]` — time `Tokenizer::encode` per real
//! row from an iotadb table, report the distribution and the slowest rows. Diagnostic only.

use modelfold::tokenizer::Tokenizer;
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
    raw.chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn table_rows(dir: &Path) -> Vec<String> {
    let schema = fs::read_to_string(dir.join("schema.tsv")).unwrap();
    let mut str_cols: Vec<Vec<String>> = Vec::new();
    let mut num_rows = 0usize;
    for line in schema.lines() {
        let Some((name, kind)) = line.split_once('\t') else {
            continue;
        };
        if kind != "str" {
            continue;
        }
        let ids = read_col_u64(&dir.join(format!("{name}.col")));
        let dict = read_dict(&dir.join(format!("{name}.dict")));
        num_rows = num_rows.max(ids.len());
        let col: Vec<String> = ids
            .iter()
            .map(|&id| dict.get(id as usize).cloned().unwrap_or_default())
            .collect();
        str_cols.push(col);
    }
    (0..num_rows)
        .map(|r| {
            str_cols
                .iter()
                .filter_map(|c| c.get(r))
                .filter(|s| !s.is_empty())
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let tok_dir = &args[2];
    let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(500);

    let tok = Tokenizer::from_file(&format!("{tok_dir}/tokenizer.json"));
    let rows = table_rows(dir);
    let sample: Vec<&String> = rows
        .iter()
        .filter(|r| !r.trim().is_empty())
        .take(n)
        .collect();
    eprintln!("profiling {} rows from {dir:?}", sample.len());

    let mut times: Vec<(f64, usize)> = Vec::with_capacity(sample.len());
    let t0 = Instant::now();
    for row in &sample {
        let t = Instant::now();
        let ids = tok.encode(row);
        let dt = t.elapsed().as_secs_f64();
        times.push((dt, ids.len()));
        let _ = ids;
    }
    let total = t0.elapsed().as_secs_f64();

    times.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!(
        "total: {total:.4}s over {} rows ({:.4}ms/row avg)",
        sample.len(),
        total * 1000.0 / sample.len() as f64
    );
    println!("slowest 10 rows (time_ms, token_count):");
    for (i, &(t, tok_n)) in times.iter().take(10).enumerate() {
        println!("  #{i}: {:.2}ms, tokens={tok_n}", t * 1000.0);
    }
    let char_lens: Vec<usize> = sample.iter().map(|r| r.chars().count()).collect();
    println!(
        "row char length: min={} max={} avg={:.1}",
        char_lens.iter().min().unwrap(),
        char_lens.iter().max().unwrap(),
        char_lens.iter().sum::<usize>() as f64 / char_lens.len() as f64
    );
}
