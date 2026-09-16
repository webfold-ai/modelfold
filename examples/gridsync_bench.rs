//! **β and L, measured — the two costs `megakernel_needs_few_barriers` compares.**
//!
//! Sanguine `Closures/Engineering/SynchronizationCost.megakernel_needs_few_barriers`: fusing wins
//! only when `n_bar·β < n_disp·L`. Both sides have been carried as estimates for a year. This
//! measures them, on this card, in one process, the same way:
//!
//!   L = the per-dispatch drain — the slope of (n chained trivial dispatches, each with the decode
//!       path's own barrier) in n. Not a launch cost: the kernel touches one word, so the slope is
//!       what it costs to END a dispatch and START the next behind a barrier.
//!   β = the per-grid-barrier cost — the slope of (one persistent dispatch doing r device-scope
//!       grid barriers) in r. Nothing else is in that kernel.
//!
//! Two-point slopes, so launch/teardown/submit differences out of both. The point of measuring β
//! at all: the 2026-07-08 chart-megakernel loss (`hashtrinity/GPU_PRIMITIVES.md`) blamed two
//! mechanisms at once — redundant per-workgroup RMSNorm AND the grid-barrier spin — and separated
//! neither. If β >= L the megakernel cannot win on sync alone at equal counts, and that is a
//! property of the card, not of any particular fusion.
//!
//! **Deadlock is the failure mode, not a wrong number.** A grid barrier where the grid exceeds
//! what the device holds resident hangs the card. Every spin is capped (`SPIN_CAP`) and the kernel
//! reports having given up; a run that trips the cap prints INVALID and its timing is discarded,
//! because a barrier that gave up is not a barrier that was cheap. The sweep starts small.
//!
//!   cargo run --release -p modelfold --example gridsync_bench

use modelfold::gpu::*;
use modelfold::simt_nn::{gridsync_bytes, nulldispatch_bytes, CTL_LEN, SPIN_CAP};

fn main() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(msg) => {
            println!("SKIP: {msg}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    println!(
        "spin cap {} iterations per barrier — a capped spin is why this cannot hang the display\n",
        SPIN_CAP
    );

    // ── L: the per-dispatch drain ────────────────────────────────────────────────────────────
    // One trivial kernel, chained. `run`/`time` put the same barrier between dispatches that the
    // decode path uses, so this is the L the audit measured end-to-end, isolated.
    let local = 64u32;
    let nd = gpu.upload(&[0u32; 64]);
    // scratch is sized for the largest (grid x work) the sweep uses
    let scratch = gpu.device_buffer(4096 * 65536 * 4);
    let pipe_n = gpu.pipeline(&nulldispatch_bytes(local, 0), 2);
    let ds_n = gpu.bind(&pipe_n, &[&nd, &scratch]);
    // `g` workgroups, because the drain is a function of how many must RETIRE — comparing a
    // 1-workgroup dispatch against a 256-workgroup grid barrier would be measuring two different
    // things and calling the difference a win.
    let chain = |n: usize, g: u32| -> f64 {
        let d: Vec<Dispatch> = (0..n)
            .map(|_| Dispatch {
                pipe: pipe_n,
                dset: ds_n,
                groups: (g, 1),
            })
            .collect();
        gpu.time(&d)
    };
    let l_at = |g: u32| -> f64 {
        let (n1, n2) = (32usize, 512usize);
        let mut best = f64::MAX;
        for _ in 0..5 {
            let (t1, t2) = (chain(n1, g), chain(n2, g));
            best = best.min((t2 - t1) / (n2 - n1) as f64);
        }
        best
    };
    // warm the pipeline/driver before any point is taken
    for _ in 0..3 {
        chain(64, 1);
    }
    let l_us = l_at(1);
    println!("L  (per-dispatch drain, 32->512 chained trivial dispatches)");
    println!("   L at grid 1 = {l_us:.3} µs/dispatch");
    println!("   (the DECODE path's own drain is 4.18 µs — real kernels launch hundreds of");
    println!("    workgroups and touch real working sets, so L is measured per grid below)\n");

    // ── β: the per-grid-barrier cost ─────────────────────────────────────────────────────────
    // Swept over grid size, because β is expected to grow with the number of workgroups that must
    // arrive, and because the resident limit is exactly what a persistent megakernel would have to
    // respect. Small grids first: the first g that trips the cap tells us the resident ceiling.
    println!("β vs L, BOTH at the same grid size (r=8 -> 64 barriers; n=32 -> 512 dispatches)");
    println!(
        "   {:>6}{:>11}{:>11}{:>9}{:>10}  {}",
        "grid", "beta us", "L us", "beta/L", "gaveup", "verdict"
    );
    println!("   {}", "-".repeat(76));

    let mut rows: Vec<(u32, f64, f64)> = Vec::new();
    for &g in &[
        1u32, 2, 4, 8, 16, 32, 64, 84, 128, 256, 512, 1024, 2048, 4096,
    ] {
        let ctl = gpu.upload(&vec![0u32; CTL_LEN as usize]);
        // `out` is host-visible so the give-up count can be read back; `ctl` must NOT be, or the
        // barrier's atomics would cross PCIe and this would measure the link.
        let (out, outp) = gpu.host_read_buffer((g * local) as usize * 4);
        let beta = |r: u32| -> (f64, u32) {
            gpu.write_into(&ctl, &vec![0u32; CTL_LEN as usize]);
            let pipe = gpu.pipeline(&gridsync_bytes(g, r, local, 0), 3);
            let ds = gpu.bind(&pipe, &[&ctl, &out, &scratch]);
            let t = gpu.time(&[Dispatch {
                pipe,
                dset: ds,
                groups: (g, 1),
            }]);
            // nonzero anywhere means at least one workgroup gave up waiting
            let slots = (g * local) as usize;
            let ov = unsafe { std::slice::from_raw_parts(outp.cast::<u32>(), slots) }
                .iter()
                .copied()
                .max()
                .unwrap_or(0);
            (t, ov)
        };
        let (r1, r2) = (8u32, 64u32);
        let (t1, o1) = beta(r1);
        let (t2, o2) = beta(r2);
        let b_us = (t2 - t1) / (r2 - r1) as f64;
        let ov = o1 + o2;
        let lg = l_at(g);
        let verdict = if ov > 0 {
            "INVALID - spin cap tripped, grid exceeds residency".to_string()
        } else if b_us < lg {
            format!("{:.2}x cheaper than a dispatch", lg / b_us)
        } else {
            format!("{:.2}x COSTLIER than a dispatch", b_us / lg)
        };
        println!(
            "   {:>6}{:>11.3}{:>11.3}{:>9.2}{:>10}  {}",
            g,
            b_us,
            lg,
            b_us / lg,
            ov,
            verdict
        );
        if ov == 0 {
            rows.push((g, b_us, lg));
        }
    }

    // ── the decisive sweep: beta and L at MATCHED working set ────────────────────────────────
    // Grid 128 is the regime the real decode gemvs launch in (m=9728 -> 152 WGs, m=1152 -> 144,
    // m=896 -> 196-224 at DEC_LOCAL=128), so this is the row that speaks to the megakernel.
    println!("\nβ vs L at grid 128, sweeping the working set each dirties before the sync");
    println!("(this is the question the empty-kernel rows CANNOT answer: a barrier's cost is");
    println!(" making the previous stage's writes visible, and an empty kernel has none)");
    // GB/s is printed because it is the only thing that says whether a row ISOLATES sync. Once
    // the dirty loop dominates, both columns measure an occupancy-limited write and their ratio
    // stops being about the barrier at all — a row far below the card's ~900 GB/s is not clean.
    println!(
        "   {:>9}{:>8}{:>10}{:>10}{:>8}{:>9}  {}",
        "words/WG", "KB/WG", "beta us", "L us", "beta/L", "GB/s", "clean?"
    );
    println!("   {}", "-".repeat(78));
    let gw = 128u32;
    let ctlw = gpu.upload(&vec![0u32; CTL_LEN as usize]);
    let (outw, outwp) = gpu.host_read_buffer((gw * local) as usize * 4);
    for &w in &[0u32, 256, 1024, 4096, 16384, 65536] {
        let bw = |r: u32| -> (f64, u32) {
            gpu.write_into(&ctlw, &vec![0u32; CTL_LEN as usize]);
            let pipe = gpu.pipeline(&gridsync_bytes(gw, r, local, w), 3);
            let ds = gpu.bind(&pipe, &[&ctlw, &outw, &scratch]);
            let t = gpu.time(&[Dispatch {
                pipe,
                dset: ds,
                groups: (gw, 1),
            }]);
            let ov =
                unsafe { std::slice::from_raw_parts(outwp.cast::<u32>(), (gw * local) as usize) }
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0);
            (t, ov)
        };
        let (t1, o1) = bw(8);
        let (t2, o2) = bw(64);
        let b_us = (t2 - t1) / 56.0;
        let pn = gpu.pipeline(&nulldispatch_bytes(local, w), 2);
        let dn = gpu.bind(&pn, &[&nd, &scratch]);
        let chain_w = |n: usize| -> f64 {
            let d: Vec<Dispatch> = (0..n)
                .map(|_| Dispatch {
                    pipe: pn,
                    dset: dn,
                    groups: (gw, 1),
                })
                .collect();
            gpu.time(&d)
        };
        let mut lw = f64::MAX;
        for _ in 0..3 {
            lw = lw.min((chain_w(512) - chain_w(32)) / 480.0);
        }
        let verdict = if o1 + o2 > 0 {
            "INVALID - spin cap tripped".to_string()
        } else if b_us < lw {
            format!("{:.2}x cheaper", lw / b_us)
        } else {
            format!("{:.2}x COSTLIER", b_us / lw)
        };
        // bytes dirtied per round/dispatch, over the measured time
        let mb = (gw as f64) * (w as f64) * 4.0;
        let gbs = if w > 0 { mb / (b_us * 1e3) } else { 0.0 };
        let clean = if o1 + o2 > 0 {
            "INVALID".to_string()
        } else if w == 0 || gbs < 100.0 {
            format!("{verdict}")
        } else {
            format!("{verdict} (traffic-bound)")
        };
        println!(
            "   {:>9}{:>8.0}{:>10.3}{:>10.3}{:>8.2}{:>9.1}  {}",
            w,
            w as f64 * 4.0 / 1024.0,
            b_us,
            lw,
            b_us / lw,
            gbs,
            clean
        );
    }

    println!("\n── megakernel_needs_few_barriers: n_bar·β < n_disp·L ──────────────────────────");
    println!("The served decode token is 150 dispatches over 24 layers (6 per layer: 4 gemv,");
    println!("fused_rope_kv, flash_partial). A layer megakernel fusing those 6 needs a grid");
    println!("barrier at each of the 5 internal dependency edges, so n_bar = 5 per layer against");
    println!("n_disp = 6 saved — a ratio of 5/6, which the law needs β to beat.\n");
    for (g, b, lg) in &rows {
        let saved = 6.0 * lg;
        let paid = 5.0 * b;
        println!(
            "   grid {:>4}: pay 5·β = {:>8.2} µs vs save 6·L = {:>7.2} µs  ->  {}",
            g,
            paid,
            saved,
            if paid < saved {
                format!("WIN by {:.2} µs/layer", saved - paid)
            } else {
                format!("LOSS by {:.2} µs/layer", paid - saved)
            }
        );
    }
    println!(
        "\nA layer needs enough workgroups to fill the card; the honest row is the largest grid"
    );
    println!("that did NOT trip the cap, since a megakernel cannot launch fewer and stay fast.");
}
