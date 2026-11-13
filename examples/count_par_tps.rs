//! `count_par_tps` — what the radix group-by count actually does on real corpus keys.
//!
//! `apeiron::map::hashtrinity::FreqMap::count_par` is the two-level GROUP BY: partition by home bucket
//! (`k·PHI` top bits, `RadixDescent.home_balanced`), prefix-sum, scatter into disjoint ranges, then
//! aggregate each bucket into its own map. Disjoint keys ⇒ **no merge** (`SharedFold.interleave_exact`).
//!
//! It needs `K: Coord` — a u64 coordinate. `CountLM`'s key is `(u8,u64,u16)` on the *Stored* face,
//! which is why it never used this. Packing the key to one u64 (as `token_countlm` already does)
//! is the whole wiring.
//!
//! Flat RAM: keys are generated and counted one bounded chunk at a time; the corpus is streamed,
//! never resident.
//!
//!   cargo run --release --example count_par_tps -- <file> [--mb 256] [--order 5] [--chunk-m 64]

use apeiron::map::hashtrinity::{CoordMap, FreqMap};
use modelfold::TokenCountLM;
use std::fs::File;
use std::io::Read;
use std::time::Instant;

/// (order, context-hash, label) → one u64 coordinate.
/// 5 bits order · 8 bits label · 51 bits context — the context hash is the dominant term, so it
/// gets the width. Collision fp at 51 bits over ~1e8 contexts is ~2e-3 of pairs, well under the
/// counts' own noise; widen by shrinking the order field if that ever matters.
#[inline]
fn pack_key(order: u8, ctx: u64, label: u8) -> u64 {
    ((order as u64) << 59) | ((label as u64) << 51) | (ctx & ((1u64 << 51) - 1))
}

const B: u64 = 0x9E37_79B9_7F4A_7C15;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).cloned().unwrap_or_else(|| {
        eprintln!("usage: count_par_tps <file> [--mb N] [--order N] [--chunk-m N]");
        std::process::exit(2);
    });
    let num = |n: &str, d: usize| {
        args.iter()
            .position(|a| a == n)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let mb = num("--mb", 256);
    let order = num("--order", 5);
    let chunk_keys = num("--chunk-m", 64) * 1_000_000;

    println!(
        "count_par_tps — {mb} MB, order {order}, chunk {} M keys",
        chunk_keys / 1_000_000
    );

    let mut f = File::open(&path).expect("open");
    let mut data = vec![0u8; mb * 1_000_000];
    let n = f.read(&mut data).expect("read");
    data.truncate(n);

    let t_all = Instant::now();
    let (mut gen_s, mut cnt_s, mut regen_s) = (0.0f64, 0.0f64, 0.0f64);
    let (mut regen_entries, mut regen_keys_seen) = (0usize, 0usize);
    let (mut total_keys, mut buckets_total, mut entries_total) = (0usize, 0usize, 0usize);

    let mut keys: Vec<u64> = Vec::with_capacity(chunk_keys + order);
    let mut i = 1usize;
    while i < n {
        // ── generate one bounded chunk of keys (rolling hash, O(order) per position) ──
        let t = Instant::now();
        keys.clear();
        while i < n && keys.len() + order <= chunk_keys {
            let label = data[i];
            let (mut h, mut bp) = (0u64, 1u64);
            for o in 1..=order.min(i) {
                h = h.wrapping_add((data[i - o] as u64).wrapping_mul(bp));
                bp = bp.wrapping_mul(B);
                keys.push(pack_key(o as u8, h, label));
            }
            i += 1;
        }
        gen_s += t.elapsed().as_secs_f64();

        // ── the radix group-by: partition, scatter, per-bucket aggregate, no merge ──
        let t = Instant::now();
        let maps = FreqMap::<u64, i64>::count_par(&keys);
        cnt_s += t.elapsed().as_secs_f64();

        // ── same algorithm on the Regen face: keys survive, so a Reader can be rebuilt ──
        let t = Instant::now();
        let cmaps = CoordMap::<u64, i64>::count_par(&keys);
        regen_s += t.elapsed().as_secs_f64();
        regen_entries += cmaps.iter().map(|m| m.len()).sum::<usize>();
        // Enumerability is the whole point of this face — count the keys we can read back.
        regen_keys_seen += cmaps.iter().map(|m| m.iter().count()).sum::<usize>();

        total_keys += keys.len();
        buckets_total = maps.len();
        entries_total += maps.iter().map(|m| m.len()).sum::<usize>();
    }

    let all = t_all.elapsed().as_secs_f64();
    println!("  bytes            {:>12.1} MB", n as f64 / 1e6);
    println!("  keys             {:>12.0}", total_keys as f64);
    println!("  buckets          {:>12}", buckets_total);
    println!("  distinct         {:>12}", entries_total);
    println!(
        "  keygen           {:>12.2} s  ({:.0} M keys/s)",
        gen_s,
        total_keys as f64 / gen_s.max(1e-9) / 1e6
    );
    println!(
        "  count_par        {:>12.2} s  ({:.0} M keys/s)",
        cnt_s,
        total_keys as f64 / cnt_s.max(1e-9) / 1e6
    );
    println!(
        "  count_par(Regen) {:>12.2} s  ({:.0} M keys/s)",
        regen_s,
        total_keys as f64 / regen_s.max(1e-9) / 1e6
    );
    println!("  regen distinct   {:>12}", regen_entries);
    println!(
        "  regen keys read  {:>12}  (enumerable: {})",
        regen_keys_seen,
        regen_keys_seen == regen_entries
    );
    println!("  total            {:>12.2} s", all);
    println!("  THROUGHPUT       {:>12.1} MB/s", n as f64 / 1e6 / all);

    // ── the real path: sharded stream fold, ranges only, no key array ──
    let toks: Vec<u32> = data.iter().map(|&b| b as u32).collect();
    let nt = rayon::current_num_threads().max(1);
    let per = toks.len().div_ceil(nt * 4).max(1);
    let ranges: Vec<(usize, usize)> = (0..toks.len())
        .step_by(per)
        .map(|s| (s, (s + per).min(toks.len())))
        .collect();
    let mut lm = TokenCountLM::new(order, 256);
    let t = Instant::now();
    lm.fold_ranges_par(&toks, &ranges);
    let fr = t.elapsed().as_secs_f64();
    let (obs, ent) = lm.signature();
    println!(
        "\n  fold_ranges_par  {:>12.2} s  ({:.0} M keys/s)",
        fr,
        obs as f64 / fr.max(1e-9) / 1e6
    );
    println!("  distinct         {:>12}", ent);
    println!("  THROUGHPUT       {:>12.1} MB/s", n as f64 / 1e6 / fr);

    // How much of that work was singletons? `fold_labeled_escalating` exists to never write them;
    // this sizes the prize on THIS corpus rather than assuming the WIND Toolkit's 85%.
    let before = ent;
    let t = Instant::now();
    let removed = lm.prune(2, 1);
    println!(
        "  prune(min_count=2) {:>10} removed of {} ({:.1}% singletons) in {:.2}s",
        removed,
        before,
        100.0 * removed as f64 / before.max(1) as f64,
        t.elapsed().as_secs_f64()
    );

    // ── escalating: same partition/drain, but phase 1 probes the shards read-only and stops
    //    generating orders whose shorter context is unattested ──
    let mut elm = TokenCountLM::new(order, 256);
    let t = Instant::now();
    elm.fold_ranges_par_escalating(&toks, &ranges);
    let es = t.elapsed().as_secs_f64();
    let (eobs, eent) = elm.signature();
    println!(
        "\n  escalating       {:>12.2} s  ({:.0} M keys/s)",
        es,
        eobs as f64 / es.max(1e-9) / 1e6
    );
    println!(
        "  distinct         {:>12}   ({:.1}% of all-orders)",
        eent,
        100.0 * eent as f64 / before.max(1) as f64
    );
    println!(
        "  writes           {:>12}   ({:.1}% of all-orders)",
        eobs,
        100.0 * eobs as f64 / obs.max(1) as f64
    );
    println!(
        "  THROUGHPUT       {:>12.1} MB/s   ({:.2}x)",
        n as f64 / 1e6 / es,
        fr / es.max(1e-9)
    );
}
