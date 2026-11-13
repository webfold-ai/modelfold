//! Gate 2 for the forward's glue kernels: run each on the GPU and compare against the CPU
//! reference (the `SeedForward.lean` semantics — rmsNormB / ropeB / attnHead / swigluB / addB),
//! same shape the 12-op check takes (`simt_check.rs`). Buffers host-visible (correctness gate,
//! not a bandwidth bench). Honest skip without a Vulkan device; any mismatch is exit 1.

use modelfold::gpu::*;
use modelfold::simt_nn::*;
use std::process::exit;

/// float → IEEE half, round-to-nearest-even (the embed store's pack).
fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 255 {
        return s | 0x7c00 | u16::from(m != 0);
    }
    let e16 = e - 127 + 15;
    if e16 >= 31 {
        return s | 0x7c00;
    }
    let (mant, shift) = if e16 <= 0 {
        if e16 < -10 {
            return s;
        }
        (m | 0x80_0000, (13 + 1 - e16) as u32)
    } else {
        (m, 13u32)
    };
    let base = if e16 <= 0 { 0u32 } else { (e16 as u32) << 10 };
    let kept = mant >> shift;
    let rem = mant & ((1 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let round_up = rem > half || (rem == half && kept & 1 == 1);
    s | ((base | (kept & 0x3ff)) + u32::from(round_up)) as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    if e == 0 {
        let v = m as f32 * (-24f32).exp2();
        if s == 1 {
            -v
        } else {
            v
        }
    } else if e == 31 {
        if m == 0 {
            f32::INFINITY * if s == 1 { -1.0 } else { 1.0 }
        } else {
            f32::NAN
        }
    } else {
        f32::from_bits((s << 31) | ((e + 112) << 23) | (m << 13))
    }
}

fn cell(i: u64) -> f32 {
    let h = i.wrapping_mul(apeiron::map::hashtrinity::PHI) >> 40;
    (h as f32) / 8_388_608.0 - 1.0
}

struct Gpu<'a> {
    vk: &'a Vk,
}

impl<'a> Gpu<'a> {
    /// Upload f32 data to a fresh host-visible buffer; returns (buffer, mapped ptr).
    unsafe fn buf_f32(&self, data: &[f32]) -> (Handle, *mut f32) {
        let (b, m) = self
            .vk
            .buffer(
                (data.len() * 4) as u64,
                BUFFER_USAGE_STORAGE,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
            .unwrap();
        let p = self.vk.map(m).cast::<f32>();
        std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
        (b, p)
    }
    unsafe fn buf_u32(&self, data: &[u32]) -> (Handle, *mut u32) {
        let (b, m) = self
            .vk
            .buffer(
                (data.len() * 4) as u64,
                BUFFER_USAGE_STORAGE,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
            .unwrap();
        let p = self.vk.map(m).cast::<u32>();
        std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
        (b, p)
    }
    /// Build a pipeline over `bufs`, dispatch `(gx, gy)`, wait.
    unsafe fn run(&self, spv: &[u8], bufs: &[Handle], gx: u32, gy: u32) {
        let (layout, dset) = self.vk.ssbo_set(bufs);
        let pipe = self.vk.pipeline(spv, layout);
        let cb = self.vk.command_buffer();
        self.vk.begin(cb);
        (self.vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, pipe);
        (self.vk.bind_sets)(
            cb,
            PIPELINE_BIND_POINT_COMPUTE,
            layout,
            0,
            1,
            &dset,
            0,
            std::ptr::null(),
        );
        (self.vk.dispatch)(cb, gx, gy, 1);
        self.vk.barrier(
            cb,
            STAGE_COMPUTE,
            STAGE_HOST,
            ACCESS_SHADER_WRITE,
            ACCESS_HOST_READ,
        );
        check((self.vk.end_cb)(cb), "vkEndCommandBuffer");
        self.vk.submit_wait(cb);
    }
}

fn close(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

fn main() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(msg) => {
            println!("SKIP: {msg}");
            return;
        }
    };
    let mut fails = 0usize;
    unsafe {
        let g = Gpu { vk: &vk };
        fails += check_embed(&g);
        fails += check_rmsnorm(&g);
        fails += check_silu_add(&g);
        fails += check_qk_norm(&g);
        fails += check_dp4a_dyn(&g);
    }
    if fails == 0 {
        println!("simt_nn: all glue kernels PASS on {}", vk.device_name);
    } else {
        eprintln!("simt_nn: {fails} kernel checks FAILED");
        exit(1);
    }
}

unsafe fn check_embed(g: &Gpu) -> usize {
    let (hidden, vocab) = (64u32, 128u32);
    // E f16 col-major: word k·(vocab/2)+t/2, lane t%2 — the lm_head pack, gathered by row
    let wv: Vec<f32> = (0..hidden * vocab).map(|i| cell(i as u64)).collect(); // [k, t] col-major-ish: wv[k*vocab+t]
    let mut ew = vec![0u32; (hidden * vocab / 2) as usize];
    for k in 0..hidden {
        for t in 0..vocab {
            let h = f32_to_f16(wv[(k * vocab + t) as usize]);
            ew[(k * (vocab / 2) + t / 2) as usize] |= (h as u32) << ((t % 2) * 16);
        }
    }
    let tok = 77u32;
    let (eb, _) = g.buf_u32(&ew);
    let (pb, _) = g.buf_u32(&[0, tok]);
    let (xb, xm) = g.buf_f32(&vec![0.0; hidden as usize]);
    g.run(
        &embed_f16_bytes(hidden, vocab, 64),
        &[eb, pb, xb],
        hidden.div_ceil(64),
        1,
    );
    let mut bad = 0;
    for k in 0..hidden {
        let want = f16_to_f32(f32_to_f16(wv[(k * vocab + tok) as usize]));
        let got = xm.add(k as usize).read_volatile();
        if got != want {
            eprintln!("FAIL embed k={k}: {got} vs {want}");
            bad += 1;
        }
    }
    if bad == 0 {
        println!("PASS embed ({hidden} dims)");
        0
    } else {
        1
    }
}

unsafe fn check_rmsnorm(g: &Gpu) -> usize {
    let n = 896u32;
    let eps = 1e-6f32;
    let x: Vec<f32> = (0..n).map(|i| cell(i as u64 + 9)).collect();
    let gain: Vec<f32> = (0..n).map(|i| 1.0 + 0.1 * cell(i as u64 + 999)).collect();
    let (xb, _) = g.buf_f32(&x);
    let (gb, _) = g.buf_f32(&gain);
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let r = (ss / n as f64 + eps as f64).sqrt();
    let mut bad = 0;
    // the fused one-dispatch variant (the live decode kernel)
    let (ob2, om2) = g.buf_f32(&vec![0.0; n as usize]);
    g.run(&rmsnorm_fused_bytes(n, eps), &[xb, gb, ob2], 1, 1);
    for i in 0..n as usize {
        let want = (x[i] as f64 / r * gain[i] as f64) as f32;
        let got = om2.add(i).read_volatile();
        if !close(got, want, 1e-5) {
            eprintln!("FAIL rmsnorm-fused i={i}: {got} vs {want}");
            bad += 1;
        }
    }
    if bad == 0 {
        println!("PASS rmsnorm (n={n}, fused workgroup variant)");
        0
    } else {
        1
    }
}

unsafe fn check_silu_add(g: &Gpu) -> usize {
    let n = 4864u32;
    let gv: Vec<f32> = (0..n).map(|i| 3.0 * cell(i as u64 + 1)).collect();
    let uv: Vec<f32> = (0..n).map(|i| cell(i as u64 + 2)).collect();
    let (gb, _) = g.buf_f32(&gv);
    let (ub, _) = g.buf_f32(&uv);
    let (ob, om) = g.buf_f32(&vec![0.0; n as usize]);
    g.run(
        &silu_mul_bytes(n, 256, 0),
        &[gb, ub, ob],
        n.div_ceil(256),
        1,
    );
    let mut bad = 0;
    for i in 0..n as usize {
        let x = gv[i] as f64;
        let want = (x / (1.0 + (-x).exp()) * uv[i] as f64) as f32;
        let got = om.add(i).read_volatile();
        if !close(got, want, 1e-5) {
            eprintln!("FAIL silu i={i}: {got} vs {want}");
            bad += 1;
        }
    }
    // residual add in place
    let a: Vec<f32> = (0..n).map(|i| cell(i as u64 + 7)).collect();
    let b: Vec<f32> = (0..n).map(|i| cell(i as u64 + 8)).collect();
    let (ab, am) = g.buf_f32(&a);
    let (bb, _) = g.buf_f32(&b);
    g.run(&add_inplace_bytes(n, 256), &[ab, bb], n.div_ceil(256), 1);
    for i in 0..n as usize {
        let got = am.add(i).read_volatile();
        if got != a[i] + b[i] {
            eprintln!("FAIL add i={i}");
            bad += 1;
        }
    }
    if bad == 0 {
        println!("PASS silu·mul + residual add (n={n})");
        0
    } else {
        1
    }
}

unsafe fn check_qk_norm(g: &Gpu) -> usize {
    let (heads, hd) = (14u32, 128u32);
    let eps = 1e-6f32;
    let x: Vec<f32> = (0..heads * hd).map(|i| cell(i as u64 + 12)).collect();
    let gain: Vec<f32> = (0..hd).map(|i| 1.0 + 0.2 * cell(i as u64 + 13)).collect();
    let (xb, xm) = g.buf_f32(&x);
    let (gb, _) = g.buf_f32(&gain);
    g.run(&qk_norm_bytes(heads, hd, eps, 0), &[xb, gb], heads, 1);
    let mut bad = 0;
    for h in 0..heads as usize {
        let base = h * hd as usize;
        let ss: f64 = (0..hd as usize).map(|i| (x[base + i] as f64).powi(2)).sum();
        let r = (ss / hd as f64 + eps as f64).sqrt();
        for i in 0..hd as usize {
            let want = (x[base + i] as f64 / r * gain[i] as f64) as f32;
            let got = xm.add(base + i).read_volatile();
            if !close(got, want, 1e-5) {
                eprintln!("FAIL qknorm h={h} i={i}: {got} vs {want}");
                bad += 1;
            }
        }
    }
    if bad == 0 {
        println!("PASS qk-norm (heads={heads} hd={hd})");
        0
    } else {
        1
    }
}

/// The decode-path DP4A chain end to end at a toy shape: GPU absmax → GPU pack (deinterleaved
/// phases) → GPU dyn-sx q4/q2 DP4A GEMV, against the f64 chart math over the SAME codes.
unsafe fn check_dp4a_dyn(g: &Gpu) -> usize {
    use modelfold::simt::{gemv_dp4a_dyn_bytes, Carrier};
    let (m, kdim) = (64usize, 64usize);
    let blocks = kdim / 32;
    let mut bad = 0;
    for carrier in [Carrier::Q4, Carrier::Q2] {
        let pack = carrier.pack() as usize;
        let dpw = (pack / 4) as u32;
        let levels = carrier.qmask() as f32;
        let width = (32 / pack) as u32;
        let wv: Vec<f32> = (0..m * kdim).map(|i| cell(i as u64 + 3)).collect(); // col-major [k*m+r]
        let xv: Vec<f32> = (0..kdim).map(|i| cell(i as u64 + 77)).collect();
        // host quantize (the load-time seal): per (block,row) absmax affine along k
        let mut w_words = vec![0u32; kdim / pack * m];
        let mut dm = vec![0u32; m * blocks];
        let mut dmf = vec![0f32; 2 * m * blocks];
        let mut codes_all = vec![0u32; m * kdim];
        for r in 0..m {
            for b in 0..blocks {
                let vals: Vec<f32> = (0..32).map(|j| wv[(b * 32 + j) * m + r]).collect();
                let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let d = if hi > lo { (hi - lo) / levels } else { 1.0 };
                let d16 = f16_to_f32(f32_to_f16(d));
                let lo16 = f16_to_f32(f32_to_f16(lo));
                let d16 = if d16 == 0.0 { 1.0 } else { d16 };
                dm[b * m + r] = (f32_to_f16(d16) as u32) | ((f32_to_f16(lo16) as u32) << 16);
                dmf[2 * (b * m + r)] = d16;
                dmf[2 * (b * m + r) + 1] = lo16;
                for (j, &v) in vals.iter().enumerate() {
                    let q = (((v - lo16) / d16).round() as i64).clamp(0, levels as i64) as u32;
                    let kk = b * 32 + j;
                    w_words[(kk / pack) * m + r] |= q << ((kk % pack) as u32 * width);
                    codes_all[kk * m + r] = q;
                }
            }
        }
        // GPU: absmax → pack → gemv(dyn)
        let (xb, _) = g.buf_f32(&xv);
        let (scb, scm) = g.buf_f32(&vec![0.0; blocks]);
        let (xqb, _) = g.buf_u32(&vec![0u32; kdim / 4]);
        let (xsb, _) = g.buf_f32(&vec![0.0; blocks]);
        // live fused activation quantize (absmax scale + pack + Σx in one WG)
        g.run(
            &quantize_vec_bytes(kdim as u32, dpw),
            &[xb, xqb, scb, xsb],
            1,
            1,
        );
        let (wb, _) = g.buf_u32(&w_words);
        let (dmb, _) = g.buf_u32(&dm);
        let (yb, ym) = g.buf_f32(&vec![0.0; m]);
        g.run(
            &gemv_dp4a_dyn_bytes(m as u32, kdim as u32, 64, 1, carrier),
            &[wb, xqb, yb, dmb, xsb, scb],
            1,
            1,
        );
        // f64 chart truth over the GPU's own per-block scales
        let sxs: Vec<f32> = (0..blocks).map(|b| scm.add(b).read_volatile()).collect();
        let xq: Vec<i64> = xv
            .iter()
            .enumerate()
            .map(|(i, &v)| ((v / sxs[i / 32]).round() as i64).clamp(-127, 127))
            .collect();
        for r in 0..m {
            let mut want = 0f64;
            for b in 0..blocks {
                let mut accq = 0i64;
                let mut xs = 0f64;
                for j in 0..32 {
                    let kk = b * 32 + j;
                    accq += codes_all[kk * m + r] as i64 * xq[kk];
                    xs += xv[kk] as f64;
                }
                want += dmf[2 * (b * m + r)] as f64 * accq as f64 * sxs[b] as f64
                    + dmf[2 * (b * m + r) + 1] as f64 * xs;
            }
            let got = ym.add(r).read_volatile();
            if ((got as f64 - want) / want.abs().max(1e-6)).abs() > 5e-4 {
                eprintln!("FAIL dp4a-dyn {:?} row {r}: {got} vs {want}", carrier);
                bad += 1;
            }
        }
    }
    if bad == 0 {
        println!("PASS dp4a-dyn gemv (q4/q2 chart, dyn activation scale)");
        0
    } else {
        1
    }
}
