//! **Sub-linear memory scaling** — does the frozen model grow linearly with corpus size, or does
//! context reuse (the same suffix recurring across windows) make growth sub-linear?
//!
//! This is a real, previously unmeasured question about this codebase, not a claim carried over
//! from anywhere else: `pretrain.rs` and the Kronos comparison report model bytes at one corpus
//! size each, never bytes as a function of corpus size. A raw suffix table's worst case is linear
//! in rows folded (every window contributes new, never-seen contexts); its best case is sub-linear
//! if contexts recur (a repeated market pattern hits an existing key rather than minting one). Which
//! regime this corpus is in is an empirical question, answered here by folding increasing prefixes
//! of the same real corpus used in `pretrain.rs` and recording live size and live key count at each
//! checkpoint — no synthetic data, no invented numbers.
//!
//! ```bash
//! cargo run -p castfold --release --example memory_scaling
//! ```

use modelfold::cast::model::CastFold;
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;

const FEATURES: [&str; 6] = ["open", "high", "low", "close", "volume", "amount"];
const CLIP: f64 = 5.0;
const WIN: usize = 512;
const K1: usize = 64;
const K2: usize = 16;
const HIST: usize = 2;

fn window_of(cols: &[Vec<f64>], start: usize, len: usize) -> Vec<Vec<f64>> {
    let w = Window::fit(cols, start, len, CLIP);
    cols.iter()
        .enumerate()
        .map(|(v, c)| {
            c[start..start + len]
                .iter()
                .map(|&x| w.norm(v, x))
                .collect()
        })
        .collect()
}

fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    let path = format!("{dir}/HK_ali_09988_kline_5min.csv");
    let corpus = Csv::read(&path).expect("run bench/fetch.sh first");
    let cols = corpus.select(&FEATURES);
    let n = corpus.rows();
    let total_windows = n / WIN;

    println!("# Memory scaling — {path}");
    println!("# {n} bars, {total_windows} non-overlapping windows of {WIN}, tokenizer k={K1}x{K2}, hist={HIST}\n");

    // Fit the tokenizer once on the whole corpus, exactly as pretrain.rs does — the tokenizer is a
    // fixed-alphabet quantizer and carries no corpus-size-dependent state, so it is not part of what
    // this experiment measures.
    let mut sample: Vec<Vec<f64>> = vec![Vec::new(); FEATURES.len()];
    let mut s = 0usize;
    while s + WIN <= n {
        let w = window_of(&cols, s, WIN);
        for (v, c) in w.iter().enumerate() {
            sample[v].extend_from_slice(c);
        }
        s += WIN;
    }
    let q = Quantizer::fit(&sample, K1, K2, 12, Coding::Delta);
    drop(sample);

    // Checkpoint at 10%, 20%, ..., 100% of the available windows.
    let mut model = CastFold::new(&q, HIST);
    let mut w_idx = 0usize;
    let mut s = 0usize;
    let mut bars_folded = 0usize;
    let mut checkpoints: Vec<(usize, usize, usize, i64)> = Vec::new(); // (bars, wins, bytes, counts)
    let checkpoint_at: Vec<usize> = (1..=10).map(|p| total_windows * p / 10).collect();
    let mut next_cp = 0usize;

    println!("| pct | windows | bars folded | live bytes | live MB/1k-bars (marginal) | total counts | counts/bar (marginal) |");
    println!("|---|---|---|---|---|---|---|");

    let mut prev_bytes = 0usize;
    let mut prev_counts = 0i64;
    let mut prev_bars = 0usize;

    while s + WIN <= n {
        let w = window_of(&cols, s, WIN);
        model.fold(&q, &w);
        bars_folded += WIN;
        w_idx += 1;
        s += WIN;

        if next_cp < checkpoint_at.len() && w_idx >= checkpoint_at[next_cp] {
            let bytes = model.size_bytes();
            let counts: i64 = model.signature().iter().map(|x| x.0).sum();
            let marginal_bars = (bars_folded - prev_bars).max(1) as f64;
            let marginal_mb_per_1k =
                (bytes as f64 - prev_bytes as f64) / 1.048_576e6 / (marginal_bars / 1000.0);
            let marginal_counts_per_bar = (counts - prev_counts) as f64 / marginal_bars;
            println!(
                "| {}% | {w_idx} | {bars_folded} | {bytes} | {marginal_mb_per_1k:.4} | {counts} | {marginal_counts_per_bar:.2} |",
                (next_cp + 1) * 10
            );
            checkpoints.push((bars_folded, w_idx, bytes, counts));
            prev_bytes = bytes;
            prev_counts = counts;
            prev_bars = bars_folded;
            next_cp += 1;
        }
    }

    // Verdict: compare the marginal cost of the LAST tenth of the corpus against the FIRST tenth.
    // If growth were exactly linear, these would be equal. If context reuse makes growth
    // sub-linear, the last tenth adds counts (and bytes) more cheaply per bar than the first did.
    if checkpoints.len() >= 2 {
        let (bars0, _, bytes0, counts0) = checkpoints[0];
        let (barsn, _, bytesn, countsn) = *checkpoints.last().unwrap();
        let first_tenth_counts_per_bar = counts0 as f64 / bars0 as f64;
        let last_tenth_bars = (barsn - checkpoints[checkpoints.len() - 2].0).max(1) as f64;
        let last_tenth_counts = (countsn - checkpoints[checkpoints.len() - 2].3) as f64;
        let last_tenth_counts_per_bar = last_tenth_counts / last_tenth_bars;
        let first_tenth_bytes_per_bar = bytes0 as f64 / bars0 as f64;
        let last_tenth_bytes = (bytesn - checkpoints[checkpoints.len() - 2].2) as f64;
        let last_tenth_bytes_per_bar = last_tenth_bytes / last_tenth_bars;
        println!(
            "\n# Verdict: first-10%-of-corpus counts/bar = {first_tenth_counts_per_bar:.2}, last-10%-of-corpus counts/bar = {last_tenth_counts_per_bar:.2} \
             (ratio {:.3} — {} than linear)",
            last_tenth_counts_per_bar / first_tenth_counts_per_bar,
            if last_tenth_counts_per_bar < first_tenth_counts_per_bar * 0.95 { "cheaper" }
            else if last_tenth_counts_per_bar > first_tenth_counts_per_bar * 1.05 { "more expensive" }
            else { "indistinguishable from linear, not sub-linear" }
        );
        println!(
            "# Same comparison in frozen bytes: first-10% = {first_tenth_bytes_per_bar:.1} B/bar, last-10% = {last_tenth_bytes_per_bar:.1} B/bar (ratio {:.3})",
            last_tenth_bytes_per_bar / first_tenth_bytes_per_bar
        );
    }
}
