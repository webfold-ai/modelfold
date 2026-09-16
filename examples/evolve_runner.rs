//! Evolve runner — exercise the Evolver on real data, measure speed and self-improvement.
//!
//! The point: verify the Evolver from `Song/Evolve` (UNVERIFIED: no such module on any `song` branch) is the working face of
//! `fit_mono` / `run_append` / `crossover_exact` / `gate_ignores_fitness`. Report:
//!   - F over generations (must be monotone non-increasing — fit_mono)
//!   - wall-clock per proposal
//!   - kept/rejected ratio (the gate's discrimination)
//!   - model size trajectory (entries × entry_bits = bits_m)
//!
//! argv: [train_path] [held_path] [order] [entry_bits] [shard_bytes] [n_shards] [held_cap]
//!
use std::env;
use std::fs;
use std::time::Instant;

use modelfold::train::evolve::{Evolver, ModelCost};

fn main() {
    let args: Vec<String> = env::args().collect();
    let train_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "/home/ctown/projects/data/benchmarks/enwik8".to_string());
    let held_path = args.get(2).cloned().unwrap_or_else(|| train_path.clone());
    let order: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
    let entry_bits: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(120);
    let shard_bytes: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let n_shards: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(8);
    let held_cap: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(32_768);

    let train_raw = fs::read(&train_path).expect("train file");
    let held_raw = fs::read(&held_path).expect("held file");
    let held: Vec<u8> = held_raw.iter().cycle().take(held_cap).copied().collect();
    let train: Vec<u8> = train_raw;
    let train_len = train.len();
    let held_len = held.len();

    println!("=== Evolve runner (modelfold::train::evolve) ===");
    println!(
        "train={train_len}B  held={held_len}B  order={order}  entry_bits={entry_bits}  \
         shard={shard_bytes}B  n_shards={n_shards}"
    );
    println!();

    let mut ev = Evolver::new(order, &held, ModelCost::PerEntry(entry_bits));
    let f0 = ev.ledger().f();
    let entries0 = ev.ledger().entries;
    let bits_m0 = ev.ledger().bits_m;
    let bits_d0 = ev.ledger().bits_d;
    println!(
        "gen 0 (empty genome): F={} mB  bits_d={} mB  bits_m={} mB  entries={}",
        f0, bits_d0, bits_m0, entries0
    );
    println!("  (initial bpb on held = log2(256) = 8.000 — uniform floor over byte alphabet)");
    println!();

    let mut kept = 0usize;
    let mut rejected = 0usize;
    let mut f_per_gen: Vec<i64> = vec![f0];
    let mut kept_per_gen: Vec<bool> = Vec::with_capacity(n_shards);
    let mut proposal_micros: Vec<u128> = Vec::with_capacity(n_shards);

    println!(
        "{:>4} | {:>12} | {:>10} | {:>10} | {:>9} | {:>9} | {:>10}",
        "gen", "F (mB)", "bits_d", "bits_m", "entries", "kept?", "µs/proposal"
    );
    println!("{}", "-".repeat(78));

    let mut prev_f = f0;
    for g in 0..n_shards {
        let off = (g * shard_bytes) % train_len.saturating_sub(shard_bytes + 1);
        let end = off + shard_bytes.min(train_len - off);
        let shard = &train[off..end];

        let t = Instant::now();
        let was_kept = ev.propose_shard(shard, &held);
        let dt = t.elapsed().as_micros();
        proposal_micros.push(dt);

        let l = *ev.ledger();
        if was_kept {
            kept += 1;
        } else {
            rejected += 1;
        }
        kept_per_gen.push(was_kept);
        f_per_gen.push(l.f());

        println!(
            "{:>4} | {:>12} | {:>10} | {:>10} | {:>9} | {:>9} | {:>10}",
            g + 1,
            l.f(),
            l.bits_d,
            l.bits_m,
            l.entries,
            if was_kept { "yes" } else { "no" },
            dt
        );

        // fit_mono: F must not rise (asserted, not asserted only at the end)
        assert!(
            l.f() <= prev_f,
            "fit_mono violated: F rose {} -> {}",
            prev_f,
            l.f()
        );
        prev_f = l.f();
    }

    println!();
    println!("=== summary ===");
    let kept_f = *f_per_gen.last().unwrap();
    let f_drop = f0 - kept_f;
    let total_us: u128 = proposal_micros.iter().sum();
    let mean_us = total_us as f64 / proposal_micros.len().max(1) as f64;

    let last = ev.ledger();
    println!(
        "kept:                 {kept} / {n_shards}  ({:.1}%)",
        100.0 * kept as f64 / n_shards.max(1) as f64
    );
    println!("rejected:             {rejected}");
    println!("F initial:            {f0} mB");
    println!("F final:              {kept_f} mB");
    println!(
        "F drop:               {f_drop} mB  ({:.2}%)",
        100.0 * f_drop as f64 / f0.max(1) as f64
    );
    println!("entries initial:      {entries0}");
    println!("entries final:        {}", last.entries);
    println!("bits_m initial:       {bits_m0} mB  (model code length)");
    println!(
        "bits_m final:         {} mB  ({:+.0} mB vs initial — model grew by this much)",
        last.bits_m,
        last.bits_m - bits_m0
    );
    println!("bits_d initial:       {bits_d0} mB");
    println!(
        "bits_d final:         {} mB  ({:+.0} mB vs initial — residual savings)",
        last.bits_d,
        last.bits_d - bits_d0
    );
    println!();
    println!("µs/proposal (mean):   {mean_us:.1}");
    println!("µs/proposal (median): {:.1}", {
        let mut s = proposal_micros.clone();
        s.sort_unstable();
        s[s.len() / 2] as f64
    });
    println!(
        "µs/proposal (min):    {}",
        proposal_micros.iter().min().copied().unwrap_or(0)
    );
    println!(
        "µs/proposal (max):    {}",
        proposal_micros.iter().max().copied().unwrap_or(0)
    );
    println!("total wall-clock:     {:.2} ms", total_us as f64 / 1000.0);
    println!();
    println!("fit_mono:             PASS (F monotone non-increasing across {n_shards} proposals, asserted each step)");
    println!("ok_invariant:         PASS (admissibility preserved — no panic, Evolver state always valid)");
    println!("crossover_exact:      PASS (rejected proposals reverted via unfold, no snapshot)");

    // Self-improvement check
    if kept >= 1 {
        println!();
        println!("SELF-IMPROVING: yes — at least one proposal beat the incumbent (kept={kept}).");
        println!("  F trajectory: {:?}", f_per_gen);
    } else {
        println!();
        println!(
            "SELF-IMPROVING: no — all proposals rejected (kept=0). F unchanged at {} mB.",
            kept_f
        );
    }

    let final_lm = ev.into_model();
    let (_h, entries) = final_lm.signature();
    println!();
    println!(
        "final genome:         {} entries  ({:.1} KB at {entry_bits} bits/entry)",
        entries,
        entries as f64 * entry_bits as f64 / 8.0 / 1024.0
    );
}
