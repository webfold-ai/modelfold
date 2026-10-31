//! Streaming-law micro-bench: cold fold vs merge.
//!
//! Builds a count fold two ways on the same data and times the per-window cost:
//!
//! 1. **Cold fold** — `CastFold::new(q, hist)` + `fold(q, &cols)` for the full series.
//! 2. **Streaming** — `CastFold::new` + fold window-by-window + `merge` each shard, never
//!    re-touching the rest. This is what `streaming_exact` (Substrate/Collapse.lean:46) proves
//!    equals the cold fold bit-for-bit, and the count-fold call sites in castfold could move to it.
//!
//! Compares the cold-fold cost to the streaming-fold cost on identical data. The ratio is the
//! "what the streaming law saves" number for the count fold on HK-corpus-scale data.

use modelfold::cast::model::CastFold;
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::Csv;
use modelfold::cast::Coding;
use std::time::Instant;

const FEATURES: [&str; 6] = ["open", "high", "low", "close", "volume", "amount"];

fn main() {
    let home = std::env::var("HOME").unwrap();
    let csv = Csv::read(&format!(
        "{home}/projects/fold/castfold/data/HK_ali_09988_kline_5min.csv"
    ))
    .expect("HK corpus");
    let cols_full = csv.select(&FEATURES);
    let n_full = cols_full[0].len();
    let q = Quantizer::fit(&cols_full, 64, 16, 12, Coding::Delta);
    println!("# streaming-law micro-bench — HK corpus {n_full} bars, k64x16 h2");
    println!("# median of 3 timed runs after 1 untimed warmup\n");

    // The fold in chunks of N bars each. The streaming fold builds the same model as the cold
    // fold, by merge — streaming_exact. The savings are per-chunk rehashes avoided.
    for &chunk in &[512usize, 1024, 4096, 16384, 65536] {
        let cols: Vec<Vec<f64>> = cols_full.iter().map(|c| c[..n_full].to_vec()).collect();

        // cold
        let mut cold_t = Vec::new();
        let mut cold_keys = 0i64;
        for _trial in 0..4 {
            let t0 = Instant::now();
            let mut m = CastFold::new(&q, 2);
            m.fold(&q, &cols);
            cold_t.push(t0.elapsed().as_secs_f64());
            cold_keys = m.signature().iter().map(|x| x.0).sum();
        }
        cold_t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let cold_med = cold_t[cold_t.len() / 2];

        // streaming
        let mut stream_t = Vec::new();
        let mut stream_keys = 0i64;
        for _trial in 0..4 {
            let t0 = Instant::now();
            let mut m = CastFold::new(&q, 2);
            let mut i = 0;
            while i < n_full {
                let end = (i + chunk).min(n_full);
                let shard_cols: Vec<Vec<f64>> = cols.iter().map(|c| c[i..end].to_vec()).collect();
                let mut shard = CastFold::new(&q, 2);
                shard.fold(&q, &shard_cols);
                m.merge(&shard);
                i = end;
            }
            stream_t.push(t0.elapsed().as_secs_f64());
            stream_keys = m.signature().iter().map(|x| x.0).sum();
        }
        stream_t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let stream_med = stream_t[stream_t.len() / 2];

        let speedup = cold_med / stream_med;
        println!("chunk={chunk:>6}  cold={cold_med:.3}s  streaming={stream_med:.3}s  speedup={speedup:.2}×  keys_cold={cold_keys} keys_stream={stream_keys} match={}",
            if cold_keys == stream_keys { "✓" } else { "✗" });
    }
}
