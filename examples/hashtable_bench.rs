//! Hashtrinity accumulate micro-bench at the LTSF-count-fold's hot scale (2-3M keys, sparse).
//!
//! Times `apeiron::map::hashtrinity::Table::accumulate` on 100k, 1M, and 3M unique keys with realistic sparse
//! data (keys drawn from a larger space, growing from empty). Measures ops/sec at each scale.
//! Compares against `std::collections::HashMap` doing the same accumulation as a baseline.
//!
//! **Important caveat:** the count fold's hot path also builds a `Vec<u32>` context per row
//! (`build_ctx`) and runs a `for s in 0..slots` loop, so a hashtable-only bench is the best case
//! for apeiron throughput — the real fold mixes context-build cost with table ops. The bench
//! exists to locate the hashtable-only cost; the fold-level bench is `fold_throughput.rs`.

use apeiron::map::hashtrinity::Table;
use std::collections::HashMap;
use std::time::Instant;

fn main() {
    println!("# apeiron::map::hashtrinity::Table::accumulate micro-bench");
    println!("# keys drawn from a 100M keyspace; growing from empty (no capacity hint)");
    println!("# median of 3 timed runs after 1 untimed warmup\n");

    for &n in &[100_000usize, 1_000_000, 3_000_000] {
        // Build a deterministic sparse key set: `key i = i.wrapping_mul(PRIME) % KEYSPACE`.
        // PRIME ensures keys are spread, not adjacent. KEYSPACE >> n so most accumulators see one
        // observation (the count fold's regime on sparse panels).
        const KEYSPACE: u64 = 100_000_000;
        const PRIME: u64 = 2_654_387_593; // a 32-bit prime
        let keys: Vec<u64> = (0..n as u64)
            .map(|i| (i.wrapping_mul(PRIME)) % KEYSPACE)
            .collect();
        let acc_per_key: Vec<u32> = (0..n as u64).map(|i| ((i % 7) + 1) as u32).collect();

        // apeiron::map::hashtrinity::Table::accumulate
        let mut t_table = Vec::new();
        for _trial in 0..4 {
            let t0 = Instant::now();
            let mut t: Table<u64, u32> = Table::new();
            for (&k, &v) in keys.iter().zip(acc_per_key.iter()) {
                t.accumulate(k, v);
            }
            t_table.push(t0.elapsed().as_secs_f64());
        }
        t_table.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_table = t_table[t_table.len() / 2];
        let ops_per_sec_table = n as f64 / med_table;

        // std HashMap baseline (best case: insert with +=)
        let mut t_hm = Vec::new();
        for _trial in 0..4 {
            let t0 = Instant::now();
            let mut hm: HashMap<u64, u32> = HashMap::new();
            for (&k, &v) in keys.iter().zip(acc_per_key.iter()) {
                *hm.entry(k).or_insert(0) += v;
            }
            t_hm.push(t0.elapsed().as_secs_f64());
        }
        t_hm.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_hm = t_hm[t_hm.len() / 2];
        let ops_per_sec_hm = n as f64 / med_hm;

        println!("n={n:>8}  Table={med_table:.3}s ({:.2e} ops/s)  HashMap={med_hm:.3}s ({:.2e} ops/s)  ratio={:.2}×",
            ops_per_sec_table, ops_per_sec_hm, ops_per_sec_table / ops_per_sec_hm);
    }
}
