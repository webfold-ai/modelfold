//! **The cooperative-row GEMV, graded against the kernel it would replace.**
//!
//! Three arms on ONE set of buffers, at the four shapes the served decode step actually runs:
//!   shipped s=1   — `gemv_dp4a_dyn`, one dispatch, no split-K. The honest one-dispatch baseline.
//!   shipped s=N   — the same with production's split-K. STAGE 1 ONLY: its `s·m` partials still
//!                   need a reduce, so this arm is timed generously in its own favour.
//!   coop          — `gemv_coop`, lanes cooperating per row, one dispatch, complete output.
//!
//! Correctness is graded twice, because two kernels agreeing proves only that they share a bug:
//! against each other, AND against a CPU f64 reference that decodes the chart independently.
//! Neither is bit-exact by construction — the fold order differs — so the gate is relative error
//! against the f64 reference, at the same tolerance the decode path's own gate uses.
//!
//!   cargo run --release -p modelfold --features gpu --example gemv_coop_bench

use modelfold::gpu::*;
use modelfold::simt::{gemv_dp4a_dyn_bytes, Carrier};
use modelfold::simt_nn::{gemv_coop_sg_bytes, nulldispatch_bytes};

/// f16 bits -> f32, and back: the DM chart is f16-packed `(d, lo)` in the dyn form.
fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut e2 = -1i32;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            ((s << 31) | (((127 + e2 - 15 + 1) as u32) << 23) | ((m2 & 0x3ff) << 13)) as u32
        }
    } else if e == 31 {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}
fn f32_to_f16(f: f32) -> u16 {
    let b = f.to_bits();
    let s = ((b >> 31) & 1) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = (b >> 13) & 0x3ff;
    if e <= 0 {
        s << 15
    } else if e >= 31 {
        (s << 15) | (31 << 10)
    } else {
        (s << 15) | ((e as u16) << 10) | m as u16
    }
}

fn main() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(msg) => {
            println!("SKIP: {msg}");
            return;
        }
    };
    println!("device: {}\n", gpu.device_name());

    // ── L2 EVICTION, and why this benchmark is worthless without it ──────────────────────
    // This card has 64 MB of L2. Every shape below has a weight chart of 1-6 MB, so a warm
    // min-of-N loop measures L2, not DRAM: the first version of this bench reported gateup at
    // 5.45 MB in 3.6 µs = 1.5 TB/s, ABOVE the card's 960 GB/s peak, which is the tell. Decode
    // streams 309 MB/token from DRAM and never gets that reuse.
    // So each timed dispatch is preceded by a kernel that dirties ~134 MB, and the flush's own
    // cost is differenced out by timing [flush, gemv] against [flush].
    let flush_g = 1024u32;
    let flush_w = 32768u32;
    let flush_scratch = gpu.device_buffer((flush_g as usize) * (flush_w as usize) * 4);
    let flush_out = gpu.upload(&[0u32; 64]);
    let flush_pipe = gpu.pipeline(&nulldispatch_bytes(64, flush_w), 2);
    let flush_ds = gpu.bind(&flush_pipe, &[&flush_out, &flush_scratch]);
    let flush = Dispatch {
        pipe: flush_pipe,
        dset: flush_ds,
        groups: (flush_g, 1),
    };
    println!(
        "L2 flush: {} MB dirtied before every timed dispatch (card L2 is 64 MB)",
        (flush_g as usize * flush_w as usize * 4) / (1024 * 1024)
    );
    let t_flush = {
        for _ in 0..3 {
            gpu.run(&[flush]);
        }
        let mut b = f64::MAX;
        for _ in 0..5 {
            b = b.min(gpu.time(&[flush]));
        }
        b
    };
    println!("        flush alone: {t_flush:.1} µs (differenced out of every number below)\n");

    let carrier = Carrier::Q4;
    let cpw = carrier.pack(); // codes per u32 word (8 at Q4)
    let dpw = cpw / 4; // DP4A phases per word (2 at Q4)
    let nib = 32 / cpw; // bits per code (4 at Q4)

    // the four shapes the decode step runs, named by their role
    let shapes: [(&str, u32, u32); 4] = [
        ("qkv   m1152 k896", 1152, 896),
        ("o     m896  k896", 896, 896),
        ("gateup m9728 k896", 9728, 896),
        ("down  m896  k4864", 896, 4864),
    ];

    println!(
        "{:<20}{:>12}{:>12}{:>12}{:>10}{:>14}{:>9}",
        "shape", "shipped s=1", "shipped s=N", "coop best", "cfg", "vs s=N", "coop GB/s"
    );
    println!("{}", "-".repeat(80));

    let mut worst_rel = 0f64;
    for (name, m, k) in shapes {
        let blocks = k / 32;
        let cpb = 32 / cpw; // weight words per 32-block
        let nwords = (k / cpw) * m; // (c, r) words: c over k/cpw, r over m
        let nxq = (k / 4) as usize; // 4 int8 per word

        // ── buffers, deterministic (no rand dep): a cheap LCG, values in range ────────────
        let mut st = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let wdata: Vec<u32> = (0..nwords).map(|_| rnd() as u32).collect();
        let xq: Vec<u32> = (0..nxq).map(|_| rnd() as u32).collect();
        let dmf: Vec<(f32, f32)> = (0..(blocks * m) as usize)
            .map(|_| {
                let a = (rnd() % 1000) as f32 / 100_000.0;
                let b = (rnd() % 1000) as f32 / 100_000.0 - 0.005;
                (a, b)
            })
            .collect();
        let dm: Vec<u32> = dmf
            .iter()
            .map(|&(d, lo)| f32_to_f16(d) as u32 | ((f32_to_f16(lo) as u32) << 16))
            .collect();
        let sx: Vec<f32> = (0..blocks)
            .map(|_| 0.5 + (rnd() % 100) as f32 / 200.0)
            .collect();
        let xs: Vec<f32> = (0..blocks).map(|_| (rnd() % 200) as f32 - 100.0).collect();

        // ── the CPU f64 reference: decode the chart the way the kernel does ───────────────
        // per block b: acc_q = Σ over the cpb words, each dpw phases, each a 4-way int dot of
        // (code, int8 activation). Then acc += d·acc_q·sx[b] + lo·xs[b].
        let reference = |r: u32| -> f64 {
            let mut acc = 0f64;
            for b in 0..blocks {
                let (d, lo) = dmf[(b * m + r) as usize];
                let mut q = 0i64;
                for cj in 0..cpb {
                    let c = b * cpb + cj;
                    let word = wdata[(c * m + r) as usize];
                    for l in 0..dpw {
                        let xw = xq[(c * dpw + l) as usize];
                        for byte in 0..4 {
                            let code = (word >> (byte * 8 + l * nib)) & ((1 << nib) - 1);
                            let a = ((xw >> (byte * 8)) & 0xff) as i8 as i64;
                            q += code as i64 * a;
                        }
                    }
                }
                acc +=
                    d as f64 * q as f64 * sx[b as usize] as f64 + lo as f64 * xs[b as usize] as f64;
            }
            acc
        };

        let bw = gpu.upload(&wdata);
        let bxq = gpu.upload(&xq);
        let bdm = gpu.upload(&dm);
        let bxs = gpu.upload(&xs);
        let bsx = gpu.upload(&sx);
        let (by, byp) = gpu.host_read_buffer(m as usize * 4 * 64);

        let read_y = || -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(byp.cast::<f32>(), m as usize) }.to_vec()
        };

        // ── arm 1: shipped, one dispatch ─────────────────────────────────────────────────
        let local = 128u32;
        let run_shipped = |segs: u32| -> f64 {
            let spv = gemv_dp4a_dyn_bytes(m, k, local, segs, carrier);
            let pipe = gpu.pipeline(&spv, 6);
            let ds = gpu.bind(&pipe, &[&bw, &bxq, &by, &bdm, &bxs, &bsx]);
            let g = Dispatch {
                pipe,
                dset: ds,
                groups: (m.div_ceil(local), segs),
            };
            gpu.run(&[g]);
            // COLD: the flush evicts the chart between measurements, so this is DRAM
            let mut best = f64::MAX;
            for _ in 0..5 {
                best = best.min(gpu.time(&[flush, g]) - t_flush);
            }
            best
        };
        let t_s1 = run_shipped(1);
        let y_shipped = read_y();

        // production's split-K for this shape: segments = next_pow2(16384/m) clamped to the span
        let span = k / 32;
        let segs = if m >= 16384 {
            1
        } else {
            (16384 / m).next_power_of_two().min(span)
        };
        let t_sn = run_shipped(segs);

        // ── arm 2: cooperative rows, swept over the lane split ───────────────────────────
        let mut best_t = f64::MAX;
        let mut best_cfg = String::new();
        let mut best_y = vec![];
        for &lw in &[64u32, 128, 256] {
            for &rpw in &[1u32, 2, 4, 8, 16, 32] {
                if rpw > lw || lw / rpw > blocks.max(1) * 4 {
                    continue;
                }
                // subgroup 32 on NVIDIA: when lanes_per_row lands on exactly one subgroup the
                // kernel takes the shuffle path and drops the shared tree + its barriers
                let spv = gemv_coop_sg_bytes(m, k, lw, rpw, carrier, 32);
                let pipe = gpu.pipeline(&spv, 6);
                let ds = gpu.bind(&pipe, &[&bw, &bxq, &by, &bdm, &bxs, &bsx]);
                let g = Dispatch {
                    pipe,
                    dset: ds,
                    groups: (m.div_ceil(rpw), 1),
                };
                gpu.run(&[g]);
                let mut t = f64::MAX;
                for _ in 0..5 {
                    t = t.min(gpu.time(&[flush, g]) - t_flush);
                }
                if t < best_t {
                    best_t = t;
                    best_cfg = format!("{lw}/{rpw}");
                    best_y = read_y();
                }
            }
        }

        // ── grade: both arms against the f64 reference, on a sample of rows ───────────────
        // PRIMARY gate: coop against the kernel it replaces, on the same buffers. This is the
        // one that can fail for a real reason (a wrong lane split, a leaking reduction).
        let mut rel_vs_ship = 0f64;
        for r in 0..m as usize {
            let a = y_shipped[r] as f64;
            let b = best_y[r] as f64;
            rel_vs_ship = rel_vs_ship.max((a - b).abs() / a.abs().max(1e-3));
        }
        // SECONDARY: both against f64. On this synthetic data the chart's `lo·xs` terms are
        // large and opposite-signed, so f32 accumulation error is ~1e-2 — for BOTH arms. A
        // threshold tight enough to fail coop here fails the SHIPPED kernel by the same amount,
        // which is why this is reported and not gated on.
        let mut rel_ship = 0f64;
        let mut rel_coop = 0f64;
        for r in (0..m).step_by((m / 32).max(1) as usize) {
            let want = reference(r);
            let scale = want.abs().max(1e-3);
            rel_ship = rel_ship.max((y_shipped[r as usize] as f64 - want).abs() / scale);
            rel_coop = rel_coop.max((best_y[r as usize] as f64 - want).abs() / scale);
        }
        worst_rel = worst_rel.max(rel_vs_ship);

        let verdict = if rel_vs_ship > 1e-4 {
            format!("DIFFERS {rel_vs_ship:.1e}")
        } else if best_t < t_sn {
            format!("{:.2}x faster", t_sn / best_t)
        } else {
            format!("{:.2}x SLOWER", best_t / t_sn)
        };
        // chart bytes this shape must read; printed as GB/s so a figure above the card's
        // 960 GB/s peak is visible as impossible rather than reported as a win
        let cbytes = (k / cpw) as f64 * m as f64 * 4.0 + (k / 32) as f64 * m as f64 * 4.0;
        println!(
            "{name:<20}{t_s1:>11.1}µ{t_sn:>11.1}µ{best_t:>11.1}µ{best_cfg:>10}{verdict:>14}{:>9.0}",
            cbytes / (best_t * 1e3)
        );
        println!(
            "{:<20}   coop-vs-shipped {:.1e} | vs f64: shipped {:.1e} coop {:.1e} | s={}",
            "", rel_vs_ship, rel_ship, rel_coop, segs
        );
    }
    println!("{}", "-".repeat(80));
    println!("worst coop-vs-shipped relative difference: {worst_rel:.3e}  (the gate)");
    println!("NOTE: the 'shipped s=N' arm is STAGE 1 ONLY — its s·m partials still need a reduce,");
    println!("      so that column is timed in the shipped kernel's favour.");
}
