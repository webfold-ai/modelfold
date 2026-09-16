//! **The MoE DP4A gemv against a CPU reference, on the device.**
//!
//! One chart holding `E` experts back to back; `SEL` picks `n_used` of them; the kernel must
//! produce, at slot `s`, exactly what the CPU fold produces for expert `SEL[s]`. The selection is
//! deliberately out of order and repeats an expert, because the failure this gates is an expert
//! base computed from the SLOT rather than from `SEL[slot]` — which an in-order selection cannot
//! distinguish.
//!
//! Four sections per shape — 2 and 3 added when the routed weight moved into the epilogue
//! (`MUL_ROUTED_WEIGHT`, `results/moe-reference-set.md` §1), 4 when the DOWN projection was first
//! chained and the module turned out to read one activation for every slot:
//!
//! 1. **plain** — `OUT[s·M + r]` = the expert-`SEL[s]` fold. `weighted = false`.
//! 2. **weighted** — `OUT[s·M + r]` = `SWT[s] ·` that fold, same chart, same selection. A weight
//!    read from the SLOT instead of a slot-indexed weight would pass an in-order check; the
//!    repeated expert plus a per-slot-distinct `SWT` is what separates them.
//! 3. **combine-equivalence** — the arithmetic `moe_combine` used to own, `x + Σ_s swt[s]·edn[s]`,
//!    now reached by summing the kernel's separate weighted slot rows (what the chain's seg-reduce
//!    does) and adding the residual. This section is the replacement's gate: it was green before
//!    `moe_combine` was deleted.
//! 4. **x_slot** — every slot folds its OWN activation (`XQ[s·k/4 + …]`, `XS`/`SX[s·k/32 + …]`),
//!    which is the down projection's shape and the one `silu_mul_q_slot` writes. Sections 1-3 all
//!    pass with a kernel that ignores the slot on the activation side, because they share one
//!    activation; this is the section that does not.
use modelfold::gpu::*;
use modelfold::simt::{gemv_dp4a_moe_bytes, Carrier};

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
fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        s << 31
    } else if e == 31 {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn main() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(msg) => {
            println!("SKIP: {msg}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());

    let mut worst = 0f64;
    let mut worst_w = 0f64;
    let mut worst_c = 0f64;
    let mut worst_x = 0f64;
    for (carrier, m, k, n_exp, sel) in [
        (
            Carrier::Q4,
            256u32,
            256u32,
            8u32,
            vec![3u32, 0, 7, 3, 5, 1, 6, 2],
        ),
        (
            Carrier::Q4,
            1536,
            2048,
            16,
            vec![15u32, 0, 9, 9, 2, 14, 1, 7],
        ),
        (Carrier::Q8, 512, 512, 6, vec![5u32, 2, 0, 4]),
        (Carrier::Q2, 768, 1024, 5, vec![4u32, 1, 1, 0]),
    ] {
        let cpw = carrier.pack();
        let dpw = cpw / 4;
        let nib = 32 / cpw;
        let blocks = k / 32;
        let cpb = 32 / cpw;
        let wpe = (k / cpw) * m; //        u32 code words per expert
        let dmpe = blocks * m; //          u32 (d,lo) f16-packed words per expert
        let n_used = sel.len() as u32;

        let mut st = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let wdata: Vec<u32> = (0..wpe * n_exp).map(|_| rnd() as u32).collect();
        let xq: Vec<u32> = (0..(k / 4) as usize).map(|_| rnd() as u32).collect();
        let dmf: Vec<(f32, f32)> = (0..(dmpe * n_exp) as usize)
            .map(|_| {
                let a = f16_to_f32(f32_to_f16((rnd() % 1000) as f32 / 100_000.0));
                let b = f16_to_f32(f32_to_f16((rnd() % 1000) as f32 / 100_000.0 - 0.005));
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

        // the CPU fold for one (expert, row) against ONE activation, decoding the chart the way the
        // kernel does. The activation is a parameter because section 4 gives every slot its own.
        let fold = |e: u32, r: u32, xq: &[u32], sx: &[f32], xs: &[f32]| -> f64 {
            let (wb, db) = ((e * wpe) as usize, (e * dmpe) as usize);
            let mut acc = 0f64;
            for b in 0..blocks {
                let (d, lo) = dmf[db + (b * m + r) as usize];
                let mut q = 0i64;
                for cj in 0..cpb {
                    let c = b * cpb + cj;
                    let word = wdata[wb + (c * m + r) as usize];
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
        let reference = |e: u32, r: u32| -> f64 { fold(e, r, &xq, &sx, &xs) };

        // per-slot mixture weights, all distinct and none 1.0 — a weight read from the wrong slot
        // (or dropped) has to change the answer
        let swt: Vec<f32> = (0..n_used)
            .map(|_| 0.05 + (rnd() % 900) as f32 / 1000.0)
            .collect();
        // the residual the combine used to add
        let x0: Vec<f32> = (0..m)
            .map(|_| (rnd() % 2000) as f32 / 1000.0 - 1.0)
            .collect();

        let bw = gpu.upload(&wdata);
        let bxq = gpu.upload(&xq);
        let bdm = gpu.upload(&dm);
        let bxs = gpu.upload(&xs);
        let bsx = gpu.upload(&sx);
        let bsel = gpu.upload(&sel);
        let bswt = gpu.upload(&swt);
        let (by, byp) = gpu.host_read_buffer((m * n_used) as usize * 4);

        let local = 128u32;
        let dispatch = |weighted: bool| {
            let spv = gemv_dp4a_moe_bytes(m, k, local, carrier, wpe, dmpe, weighted, false);
            let nb = if weighted { 8 } else { 7 };
            let pipe = gpu.pipeline(&spv, nb);
            let mut bufs: Vec<&_> = vec![&bw, &bxq, &by, &bdm, &bxs, &bsx, &bsel];
            if weighted {
                bufs.push(&bswt);
            }
            let ds = gpu.bind(&pipe, &bufs);
            gpu.run(&[Dispatch {
                pipe,
                dset: ds,
                groups: (m.div_ceil(local), n_used),
            }]);
            unsafe { std::slice::from_raw_parts(byp.cast::<f32>(), (m * n_used) as usize) }.to_vec()
        };

        // ── 1. plain: the routed fold, no weight ──
        let got = dispatch(false);
        let mut err = 0f64;
        let mut scale = 1e-12f64;
        for s in 0..n_used {
            for r in 0..m {
                let want = reference(sel[s as usize], r);
                scale = scale.max(want.abs());
                err = err.max((got[(s * m + r) as usize] as f64 - want).abs());
            }
        }
        let rel = err / scale;
        worst = worst.max(rel);
        println!(
            "{:?} m{m} k{k} experts{n_exp} slots{n_used} sel{sel:?}: max rel err {rel:.3e}  {}",
            carrier,
            if rel < 1e-5 { "ok" } else { "MISMATCH" }
        );

        // ── 2. weighted: the epilogue applies swt[slot] ──
        let gotw = dispatch(true);
        let mut errw = 0f64;
        let mut scalew = 1e-12f64;
        for s in 0..n_used {
            for r in 0..m {
                let want = swt[s as usize] as f64 * reference(sel[s as usize], r);
                scalew = scalew.max(want.abs());
                errw = errw.max((gotw[(s * m + r) as usize] as f64 - want).abs());
            }
        }
        let relw = errw / scalew;
        worst_w = worst_w.max(relw);
        println!(
            "  weighted swt{:?}: max rel err {relw:.3e}  {}",
            swt.iter()
                .map(|v| (v * 1000.0).round() / 1000.0)
                .collect::<Vec<_>>(),
            if relw < 1e-5 { "ok" } else { "MISMATCH" }
        );

        // ── 3. combine-equivalence: x + Σ_s swt[s]·edn[s], the arithmetic moe_combine owned ──
        let mut errc = 0f64;
        let mut scalec = 1e-12f64;
        for r in 0..m {
            let mut want = x0[r as usize] as f64;
            let mut sum = x0[r as usize] as f64;
            for s in 0..n_used {
                want += swt[s as usize] as f64 * reference(sel[s as usize], r);
                sum += gotw[(s * m + r) as usize] as f64; //  the seg-reduce's job, on the host
            }
            scalec = scalec.max(want.abs());
            errc = errc.max((sum - want).abs());
        }
        let relc = errc / scalec;
        worst_c = worst_c.max(relc);
        println!(
            "  combine-equiv hidden{m} slots{n_used}: rel err {relc:.3e}  {}",
            if relc < 1e-5 { "ok" } else { "MISMATCH" }
        );
        assert!(
            relw < 1e-5,
            "the weighted epilogue disagrees with swt[s]·(CPU fold)"
        );
        assert!(
            relc < 1e-5,
            "summing the weighted slots does not reproduce the combine"
        );

        // ── 4. per-slot ACTIVATION (`x_slot`) — the DOWN projection's shape ─────────────────────
        // The gate/up gemv folds ONE activation against `n_used` experts; the down gemv folds
        // `n_used` DIFFERENT activations (each slot's own SwiGLU output, at `silu_mul_q_slot`'s
        // strides) against `n_used` experts. Every slot here gets a distinct random vector, so a
        // kernel that reads slot 0's activation for every slot — which is what this module did
        // before `x_slot` existed — cannot pass.
        let xqs: Vec<u32> = (0..(k / 4 * n_used) as usize)
            .map(|_| rnd() as u32)
            .collect();
        let sxs: Vec<f32> = (0..blocks * n_used)
            .map(|_| 0.5 + (rnd() % 100) as f32 / 200.0)
            .collect();
        let xss: Vec<f32> = (0..blocks * n_used)
            .map(|_| (rnd() % 200) as f32 - 100.0)
            .collect();
        let bxqs = gpu.upload(&xqs);
        let bsxs = gpu.upload(&sxs);
        let bxss = gpu.upload(&xss);
        let spv = gemv_dp4a_moe_bytes(m, k, local, carrier, wpe, dmpe, true, true);
        let pipe = gpu.pipeline(&spv, 8);
        let ds = gpu.bind(&pipe, &[&bw, &bxqs, &by, &bdm, &bxss, &bsxs, &bsel, &bswt]);
        gpu.run(&[Dispatch {
            pipe,
            dset: ds,
            groups: (m.div_ceil(local), n_used),
        }]);
        let gots = unsafe { std::slice::from_raw_parts(byp.cast::<f32>(), (m * n_used) as usize) }
            .to_vec();
        let mut errs = 0f64;
        let mut scales = 1e-12f64;
        for s in 0..n_used {
            let (w0, b0) = ((s * k / 4) as usize, (s * blocks) as usize);
            for r in 0..m {
                let want = swt[s as usize] as f64
                    * fold(sel[s as usize], r, &xqs[w0..], &sxs[b0..], &xss[b0..]);
                scales = scales.max(want.abs());
                errs = errs.max((gots[(s * m + r) as usize] as f64 - want).abs());
            }
        }
        let rels = errs / scales;
        worst_x = worst_x.max(rels);
        println!(
            "  x_slot (per-slot activation, weighted): max rel err {rels:.3e}  {}",
            if rels < 1e-5 { "ok" } else { "MISMATCH" }
        );
        assert!(
            rels < 1e-5,
            "the per-slot activation base reads the wrong slot"
        );
    }
    println!("\nworst relative error: plain {worst:.3e}, weighted {worst_w:.3e}, combine-equiv {worst_c:.3e}, x_slot {worst_x:.3e}");
    assert!(worst < 1e-5, "the MoE gemv disagrees with the CPU fold");
    println!("MOE_GEMV_CHECK ok");
}
