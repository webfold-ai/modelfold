//! `fold_scale` — one point on the data-size scaling curve for the byte-level count model, in the contract the
//! webtrain-harness reads: a last line `PTYK_METRICS {...}`.
//!
//! Trains `TokenCountLM` (vocab 256, so bits per token is bits per byte) on the first `--bytes` bytes of a file and
//! scores it on the LAST `--held-bytes` bytes of the same file, so every rung of a size sweep is scored on the same
//! held-out text. Training is the parallel fold (`fold_ranges_par`); `--check-merge S` additionally folds `S` shards
//! separately, merges them in reverse order and compares the signature with the one-pass fold (the exactness gate).
//!
//!   cargo run --release --example fold_scale -- --data FILE --bytes 100000000 --order 6 \
//!       [--held-bytes 4000000] [--check-merge 4] [--seed 0]
//!
//! Reads only the bytes it needs (the training prefix and the held-out suffix), never the whole file.
//! `--seed` is accepted and ignored: counting is deterministic.

use modelfold::TokenCountLM;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

const CHUNK_TOKENS: usize = 8_000_000;

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

fn die(msg: &str) -> ! {
    eprintln!("fold_scale: {msg}");
    std::process::exit(2)
}

fn read_range(f: &mut File, start: u64, len: usize) -> Vec<u32> {
    f.seek(SeekFrom::Start(start))
        .unwrap_or_else(|e| die(&format!("seek: {e}")));
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)
        .unwrap_or_else(|e| die(&format!("read: {e}")));
    buf.into_iter().map(u32::from).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path: String = arg(&args, "--data").unwrap_or_else(|| die("--data FILE is required"));
    let bytes: usize = arg(&args, "--bytes").unwrap_or_else(|| die("--bytes N is required"));
    let order: usize = arg(&args, "--order").unwrap_or(6);
    let held_bytes: usize = arg(&args, "--held-bytes").unwrap_or(4_000_000);
    let check_shards: usize = arg(&args, "--check-merge").unwrap_or(0);

    let mut f = File::open(&path).unwrap_or_else(|e| die(&format!("open {path}: {e}")));
    let file_len = f
        .metadata()
        .unwrap_or_else(|e| die(&format!("stat: {e}")))
        .len();
    if (bytes + held_bytes) as u64 > file_len {
        die(&format!(
            "--bytes {bytes} + --held-bytes {held_bytes} exceeds the file ({file_len} bytes); the held-out suffix must not overlap training"
        ));
    }
    let train = read_range(&mut f, 0, bytes);
    let held = read_range(&mut f, file_len - held_bytes as u64, held_bytes);

    let ranges: Vec<(usize, usize)> = (0..train.len())
        .step_by(CHUNK_TOKENS)
        .map(|s| (s, (s + CHUNK_TOKENS).min(train.len())))
        .collect();

    let t0 = Instant::now();
    let mut lm = TokenCountLM::with_capacity(order, 256, train.len());
    lm.fold_ranges_par(&train, &ranges);
    let train_seconds = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let reader = lm.reader();
    let freeze_seconds = t1.elapsed().as_secs_f64();

    let bits_per_byte = reader.bits_per_token(&held);
    let table_bytes = reader.size_bytes();
    let (_, entries) = lm.signature();
    let link_conflicts = lm.link_conflicts();

    let merge_exact = if check_shards > 1 {
        let step = train.len().div_ceil(check_shards);
        let mut parts: Vec<TokenCountLM> = Vec::new();
        let mut s = 0;
        while s < train.len() {
            let e = (s + step).min(train.len());
            let mut p = TokenCountLM::with_capacity(order, 256, e - s);
            p.fold_range(&train, s, e);
            parts.push(p);
            s = e;
        }
        let mut merged = TokenCountLM::with_capacity(order, 256, train.len());
        for p in parts.iter().rev() {
            merged.merge(p);
        }
        let counts_ok =
            merged.signature() == lm.signature() && merged.link_signature() == lm.link_signature();
        // Totals alone cannot see counts moved between keys, so also require identical predictions: the merged model
        // must score the held-out text with exactly the same bits per token as the one-pass fold.
        let merged_bpb = merged.reader().bits_per_token(&held);
        counts_ok && merged_bpb.to_bits() == bits_per_byte.to_bits()
    } else {
        false
    };

    println!(
        "fold_scale: {bytes} train bytes, {held_bytes} held bytes, order {order}: {bits_per_byte:.4} bits/byte, \
         {entries} entries, table {table_bytes} B, fold {train_seconds:.1}s, freeze {freeze_seconds:.1}s"
    );
    if check_shards > 1 {
        println!("fold_scale: merge of {check_shards} shards in reverse order equals one pass (totals, link state and held-out bits): {merge_exact}");
    }
    println!(
        "PTYK_METRICS {{\"bits_per_byte\":{bits_per_byte},\"table_bytes\":{table_bytes},\"train_seconds\":{train_seconds},\
         \"freeze_seconds\":{freeze_seconds},\"entries\":{entries},\"link_conflicts\":{link_conflicts},\
         \"train_bytes\":{bytes},\"held_bytes\":{held_bytes},\"order\":{order},\"merge_exact\":{merge_exact}}}"
    );
}
