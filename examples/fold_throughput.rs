//! Micro-bench for the count-fold hot path at three scales.
//!
//! Runs `modelfold::cast::model::CastFold::fold` on synthetic data with key counts ~100k, ~1M, ~3M
//! (matching the regimes the count fold hits on PEMS04/03 wide panels and the wind/US corpus).
//! Times the per-row fold throughput at each scale; median of 3 runs after 1 untimed warmup.
//!
//! **The number this bench measures is the cold full-re-scan cost — which the corpus's
//! `streaming_law` (`Substrate/Collapse.lean`) says is the wrong axis.** A version that folds
//! once and merges new data via `merge()` is O(flaw), not O(rest). The bench exists to locate
//! the cold-fold cost; the fix is the call-site switch to merge.

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::cast::model::CastFold;
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::Csv;
use modelfold::cast::Coding;
use std::time::Instant;

const FEATURES: [&str; 6] = ["open", "high", "low", "close", "volume", "amount"];
const CLIP: f64 = 5.0;

fn main() {
    // Use a real dataset (HK) at three subsamples. Synthetic data would skew the comparison
    // away from what castfold actually does; the 100k / 1M / 3M keys are the realistic regimes.
    let home = std::env::var("HOME").unwrap();
    let csv = Csv::read(&format!(
        "{home}/projects/fold/castfold/data/HK_ali_09988_kline_5min.csv"
    ))
    .expect("HK corpus");
    let cols = csv.select(&FEATURES);
    let n = cols[0].len();
    println!("# count-fold micro-bench — HK corpus {n} bars, k64x16 h2");
    println!("# median of 3 timed runs after 1 untimed warmup\n");

    let q = Quantizer::fit(&cols, 64, 16, 12, Coding::Delta);
    let k1 = q.k1;
    let k2 = q.k2;
    let dims = q.dims();
    let slots = q.slots();
    let order = 2 * slots + slots; // hist=2 default

    for &target in &[100_000usize, 1_000_000, 3_000_000] {
        let take = target.min(n);
        let sub: Vec<Vec<f64>> = cols.iter().map(|c| c[..take].to_vec()).collect();
        let mut times = Vec::new();
        let mut last_keys = 0usize;
        for trial in 0..4 {
            let t0 = Instant::now();
            let mut m = CastFold::new(&q, 2);
            m.fold(&q, &sub);
            let elapsed = t0.elapsed().as_secs_f64();
            // count keys via the signature (only practical for small folds)
            let sig: i64 = m.signature().iter().map(|x| x.0).sum();
            last_keys = sig as usize;
            if trial > 0 {
                times.push(elapsed);
            }
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times[times.len() / 2];
        println!("take={take:>8}  median fold={med:.3}s  ({:.0} bars/s)  total_counts~={last_keys}  dim={dims} slot={slots} order={order} vocab≈k1={k1}/k2={k2}",
            take as f64 / med);
    }
}
