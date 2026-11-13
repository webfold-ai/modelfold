//! `fold_tps` — how fast is the fold, actually.
//!
//! The fold's cost is one table insert per (position, order). Past L3 the table is ~200 MB, so every
//! insert is a dependent cache miss and the loop runs at memory latency, not bandwidth —
//! `apeiron::map::hashtrinity::Table::count_each` exists to hide exactly that (16-deep prefetch pipeline, program
//! order preserved so duplicate keys still accumulate).
//!
//! This measures the primitive alone: one thread, one buffer, no rayon, no Mixture, no merge.
//!
//!   cargo run --release --example fold_tps -- [--mb 64] [--order 5]

use modelfold::{CountLM, TokenCountLM};
use std::time::Instant;

fn corpus(mb: usize) -> Vec<u8> {
    // Deterministic text-like bytes: a small word vocabulary in a mid-entropy arrangement, so the
    // table grows the way real text grows rather than degenerating to a handful of hot keys.
    // A LARGE vocabulary on purpose. A 36-word corpus produces ~6k distinct contexts, the table
    // stays in L2, and the fold measures its best case — not the regime that matters. Real document
    // text at order 5 produces millions of distinct contexts, so the table runs to hundreds of MB
    // and every insert is a dependent cache miss. Reproduce that or the number is meaningless.
    let mut s: u64 = 0x243F6A8885A308D3;
    let mut rng = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s >> 33
    };
    let vocab: Vec<Vec<u8>> = (0..60_000)
        .map(|_| {
            let len = 3 + (rng() % 9) as usize;
            (0..len).map(|_| b'a' + (rng() % 26) as u8).collect()
        })
        .collect();

    let target = mb * 1_000_000;
    let mut out = Vec::with_capacity(target + 64);
    while out.len() < target {
        out.extend_from_slice(&vocab[(rng() as usize) % vocab.len()]);
        out.push(b' ');
    }
    out.truncate(target);
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let num = |n: &str, d: usize| {
        args.iter()
            .position(|a| a == n)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let mb = num("--mb", 64);
    let order = num("--order", 5);

    let data = corpus(mb);
    println!("fold_tps — {} MB, order {}, single thread\n", mb, order);

    let report = |name: &str, secs: f64, obs: i64, entries: usize, rss_note: &str| {
        println!("{name}");
        println!("  wall            {:>10.2} s", secs);
        println!(
            "  throughput      {:>10.2} MB/s",
            data.len() as f64 / 1e6 / secs
        );
        println!("  inserts/s       {:>10.2} M/s", obs as f64 / secs / 1e6);
        println!("  distinct        {:>10}", entries);
        println!(
            "  dedup           {:>10.1}x",
            obs as f64 / entries.max(1) as f64
        );
        println!("  key storage     {rss_note}\n");
    };

    // ── CountLM: Table<(u8,u64,u16), i64> — the Stored face, O(k²) context packing ──
    let mut lm = CountLM::with_capacity(order, data.len() * order);
    let t = Instant::now();
    lm.fold(&data);
    let secs = t.elapsed().as_secs_f64();
    let (obs, entries) = lm.signature();
    report(
        "CountLM  (Table Stored, O(k^2) pack)",
        secs,
        obs,
        entries,
        "24 B/entry key array",
    );

    // ── TokenCountLM: CoordMap<u64,i64> — the Regen face, incremental rolling hash ──
    // Bytes are just tokens with vocab 256, so this is the same job through the fixed path.
    let toks: Vec<u32> = data.iter().map(|&b| b as u32).collect();
    let mut tlm = TokenCountLM::with_capacity(order, 256, toks.len());
    let t = Instant::now();
    tlm.fold(&toks);
    let secs2 = t.elapsed().as_secs_f64();
    let (obs2, entries2) = tlm.signature();
    report(
        "TokenCountLM (CoordMap Regen, O(k) hash)",
        secs2,
        obs2,
        entries2,
        "none — key regenerates from slot",
    );

    // ── TokenCountLM::fold_batch_par — the partition/drain path, all cores ──
    // Phase 1 materializes keys into per-shard bins with no table touched (cache-local, perfectly
    // independent); phase 2 drains shards concurrently over disjoint key ranges, so there is no
    // contention AND no merge. Bit-identical to the sequential fold (`Web.preduce_schedule_free`).
    let nthreads = rayon::current_num_threads();
    let per = toks.len().div_ceil(nthreads * 4).max(1);
    let items: Vec<(&[u32], Vec<usize>)> = (0..toks.len())
        .step_by(per)
        .map(|s| (&toks[..], (s..(s + per).min(toks.len())).collect()))
        .collect();
    let items: Vec<(&[u32], &[usize])> = items.iter().map(|(t, p)| (*t, p.as_slice())).collect();

    let mut plm = TokenCountLM::with_capacity(order, 256, toks.len());
    let t = Instant::now();
    plm.fold_batch_par(&items);
    let secs3 = t.elapsed().as_secs_f64();
    let (obs3, entries3) = plm.signature();
    report(
        &format!("TokenCountLM::fold_batch_par ({nthreads} threads)"),
        secs3,
        obs3,
        entries3,
        "none — partition/drain, no merge",
    );

    assert_eq!(
        (obs3, entries3),
        (obs2, entries2),
        "parallel fold must be bit-identical"
    );

    println!(
        "vs CountLM single: {:.1}x   vs TokenCountLM single: {:.1}x",
        secs / secs3.max(1e-9),
        secs2 / secs3.max(1e-9)
    );
}
