//! The bandwidth duel, per carrier — ONE kernel, the precision is the dial
//! (`simt::Carrier`: F32 · F16 · Q8 · Q4; sanguine `MetalNative` §7b — the bit width is the
//! applicative, not a kernel zoo). Race each carrier against the vendor stack AT THE SAME
//! precision where a vendor kernel exists (torch.mv fp32 / fp16, measured separately with the
//! identical boost-aware protocol); Q8/Q4 have no cuBLAS counterpart — their line is the
//! dial's own effect, same kernel, fewer bytes.
//!
//! The kernel is the framework answer: W column-major (layout is DATA — `colmajor_unit_stride`,
//! `colmajor_reads_once` at M/pack for packed carriers), one invocation per row, a bare fold;
//! split-K fans the REDUCE when rows under-fill (`below_optimal_is_memory_bound` →
//! `latency_hidden`; stage 2 = the SAME module at F32 over the partials,
//! `stage2_is_the_same_fold`). Chart carriers run in the (code, scale) chart
//! (`SealChartFold.fold_in_the_seed_chart`), (d, m) fused in one interleaved buffer
//! (`GroupProbe.fused_payload_from_one_cell` — split arrays force a second line).
//!
//! W/x/params live DEVICE_LOCAL (staged); y host-visible. Timing: warm ≥500 ms (clock boost —
//! the measured source of run-to-run swings), then best-of-5 submits of ITERS barrier-separated
//! iterations. Correctness first, per carrier, against the f64 GEMV of that carrier's OWN
//! dequantized weights (rounding is the carrier's, ordering error is the gate's).

use apeiron::map::hashtrinity::PHI;
use modelfold::gpu::*;
use modelfold::simt::{gemv_bytes, gemv_dp4a_bytes, Carrier};
use std::process::exit;

const ITERS: u32 = 50;

fn local() -> u32 {
    std::env::var("SIMT_LOCAL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256)
}
fn thread_target() -> u32 {
    std::env::var("SIMT_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32_768)
}

/// The GPU energy meter, loaded once (NVML). `None` when the driver counter is absent.
fn nvml() -> Option<&'static nvml::Nvml> {
    use std::sync::OnceLock;
    static N: OnceLock<Option<nvml::Nvml>> = OnceLock::new();
    N.get_or_init(|| unsafe { nvml::Nvml::load() }).as_ref()
}

/// Deterministic fill in [-1, 1): the PHI fold as PRNG.
fn cell(i: u64) -> f32 {
    let h = i.wrapping_mul(PHI) >> 40;
    (h as f32) / 8_388_608.0 - 1.0
}

/// IEEE half → float, exact (the reference dequant must agree with the GPU's UnpackHalf2x16).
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

/// float → IEEE half, round-to-nearest-even (subnormals included — the fill has values
/// below the 2⁻¹⁴ normal floor).
fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 255 {
        return s | 0x7c00 | u16::from(m != 0); // inf / nan
    }
    let e16 = e - 127 + 15;
    if e16 >= 31 {
        return s | 0x7c00; // overflow → inf
    }
    let (mant, shift) = if e16 <= 0 {
        if e16 < -10 {
            return s; // underflow → ±0
        }
        (m | 0x80_0000, (13 + 1 - e16) as u32) // subnormal: implicit bit in, deeper shift
    } else {
        (m, 13u32)
    };
    let base = if e16 <= 0 { 0u32 } else { (e16 as u32) << 10 };
    let kept = mant >> shift;
    let rem = mant & ((1 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let round_up = rem > half || (rem == half && kept & 1 == 1);
    // mantissa carry rolls into the exponent correctly in this encoding
    s | ((base | (kept & 0x3ff)) + u32::from(round_up)) as u16
}

/// A carrier's device-side weight data: the W buffer image, optional chart params, and the
/// dequantized W′ the f64 reference runs on.
struct Prepared {
    w_data: Vec<u32>,
    dm: Option<Vec<f32>>, // interleaved (d, m) per (block, row) — one line per read
    wprime: Vec<f32>,
}

/// Quantize/pack `wv` (column-major) for `carrier`. Blocks of 32 along k for chart carriers.
fn prepare(carrier: Carrier, wv: &[f32], m: usize, k: usize) -> Prepared {
    let pack = carrier.pack() as usize;
    match carrier {
        // `Carrier::Q3` is a two-plane chart (`q3_planes_gpu_chart`) and this example's `prepare`
        // writes one word stream. `q3_gate` is its bench, and it grades against an f64 reference
        // rather than against this harness.
        Carrier::Q3 => panic!("simt_gemv has no two-plane packer — see examples/q3_gate"),
        Carrier::F32 => Prepared {
            w_data: wv.iter().map(|v| v.to_bits()).collect(),
            dm: None,
            wprime: wv.to_vec(),
        },
        Carrier::F16 => {
            let mut w_data = vec![0u32; m * k / 2];
            let mut wprime = vec![0f32; m * k];
            for kk in 0..k {
                for r in 0..m {
                    let h = f32_to_f16(wv[kk * m + r]);
                    w_data[kk * (m / 2) + r / 2] |= (h as u32) << ((r % 2) * 16);
                    wprime[kk * m + r] = f16_to_f32(h);
                }
            }
            Prepared {
                w_data,
                dm: None,
                wprime,
            }
        }
        Carrier::Q8 | Carrier::Q4 | Carrier::Q2 => {
            let levels = carrier.qmask() as f32;
            let width = 32 / pack as u32;
            let blocks = k / 32;
            let mut w_data = vec![0u32; m * k / pack];
            let mut dm = vec![0f32; 2 * m * blocks];
            let mut wprime = vec![0f32; m * k];
            for r in 0..m {
                for b in 0..blocks {
                    let vals: Vec<f32> = (0..32).map(|j| wv[(b * 32 + j) * m + r]).collect();
                    let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
                    let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let d = if hi > lo { (hi - lo) / levels } else { 1.0 };
                    dm[2 * (b * m + r)] = d;
                    dm[2 * (b * m + r) + 1] = lo;
                    for (j, &v) in vals.iter().enumerate() {
                        let q = (((v - lo) / d).round() as i64).clamp(0, levels as i64) as u32;
                        let kk = b * 32 + j;
                        w_data[kk * (m / pack) + r / pack] |= q << ((r % pack) as u32 * width);
                        wprime[kk * m + r] = d * q as f32 + lo;
                    }
                }
            }
            Prepared {
                w_data,
                dm: Some(dm),
                wprime,
            }
        }
    }
}

struct Stage {
    pipeline: Handle,
    layout: Handle,
    dset: Handle,
    groups: (u32, u32),
}

fn main() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(msg) => {
            println!("SKIP: {msg}");
            return;
        }
    };
    unsafe { run(&vk) }
}

unsafe fn run(vk: &Vk) {
    println!("device: {}", vk.device_name);
    let mut fail = false;
    for (m, k) in [(64usize, 64usize), (8192, 8192), (4096, 14336)] {
        for carrier in [Carrier::F32, Carrier::F16, Carrier::Q8, Carrier::Q4] {
            fail |= carrier_shape(vk, carrier, m, k);
        }
        // the integer-dot chart fold (DP4A), A/B against the float chart carriers above at the
        // same clock state: the SASS's I2FP+FFMA collapsed to one OpSUDot per 4 codes. Q4 halves
        // the weight transport (the measured energy floor) on top of that.
        fail |= dp4a_shape(vk, Carrier::Q8, m, k, false);
        fail |= dp4a_shape(vk, Carrier::Q4, m, k, false);
        // ternary (BitNet b1.58) = the DP4A chart at its floor: (d, lo) = (scale, −scale), codes
        // {0,1,2}, so w′ = scale·(q−1) = scale·{−1,0,+1} (sanguine TernaryDP4A). SAME kernel; the
        // trit is the data. Packed 4-bit (Q4) it moves HALF the weight bytes of Q8 — the byte lever
        // on metal (`ternary_transport_floor`). The Q8 form is the same-transport A/B control.
        fail |= dp4a_shape(vk, Carrier::Q8, m, k, true);
        fail |= dp4a_shape(vk, Carrier::Q4, m, k, true);
        // Q2 = the 2-bit floor: 16 codes/word, 4 DP4A phases. General 3-level, then TERNARY at 2
        // bits — 4× less weight transport than Q8 (`ternary_transport_floor`), the terminal byte
        // lever. The trit needs only these 2 bits; the top nibble/byte of Q4/Q8 was waste.
        fail |= dp4a_shape(vk, Carrier::Q2, m, k, false);
        fail |= dp4a_shape(vk, Carrier::Q2, m, k, true);
        // the 3-TRIT ternary BASIS (4-bit→ternary): a 27-level code as three {−1,0,+1} planes at
        // place values {1,3,9}, three Q2 gemvs summed (`dot_plane_sum`) — the post-hoc-quantizable
        // ternary the CPU eval measured at 93.8% of fp16, now on metal. 6 bit/w, no new kernel.
        fail |= dp4a_ternary3(vk, m, k);
    }
    if fail {
        exit(1);
    }
}

/// True = fail.
unsafe fn carrier_shape(vk: &Vk, carrier: Carrier, m: usize, k: usize) -> bool {
    let blocks = k / 32;
    let dev = MEMORY_DEVICE_LOCAL;
    let host = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT;

    let wv: Vec<f32> = (0..m * k).map(|i| cell(i as u64)).collect();
    let xv: Vec<f32> = (0..k).map(|i| cell((m * k + i) as u64)).collect();
    let prep = prepare(carrier, &wv, m, k);
    let xs: Vec<f32> = (0..blocks)
        .map(|b| (0..32).map(|j| xv[b * 32 + j]).sum())
        .collect();

    // one staging buffer sized for the largest upload
    let w_bytes = prep.w_data.len() * 4;
    let stage_bytes = w_bytes.max(2 * m * blocks * 4).max(k * 4) as u64;
    let (stage_buf, stage_mem) = vk
        .buffer(stage_bytes, BUFFER_USAGE_TRANSFER_SRC, host)
        .unwrap();
    let stage = vk.map(stage_mem).cast::<u8>();
    let up = |bytes: usize, ptr: *const u8| -> Handle {
        let (buf, _) = vk
            .buffer(
                bytes as u64,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
                dev,
            )
            .unwrap();
        std::ptr::copy_nonoverlapping(ptr, stage, bytes);
        upload(vk, stage_buf, buf, bytes as u64);
        buf
    };
    // L2-defeat: the 5080 carries a 64 MB L2 — a weight footprint that fits it would be
    // re-served from cache across bench iterations, inflating "bandwidth" past DRAM (observed:
    // q8 "1119 GB/s" > the 960 physical ceiling). Real decode visits a layer's weights once
    // per token with no cross-token reuse, so the honest bench rotates C copies of the
    // weights, C sized to overflow L2 at least twice.
    let footprint = w_bytes + prep.dm.as_ref().map_or(0, |dm| dm.len() * 4);
    let copies = (160_000_000usize).div_ceil(footprint).clamp(1, 4);
    let mut w_copies: Vec<Handle> = Vec::new();
    let mut chart_copies: Vec<(Handle, Handle)> = Vec::new();
    for _ in 0..copies {
        w_copies.push(up(w_bytes, prep.w_data.as_ptr().cast()));
        if let Some(dm) = prep.dm.as_ref() {
            chart_copies.push((
                up(dm.len() * 4, dm.as_ptr().cast()),
                up(blocks * 4, xs.as_ptr().cast()),
            ));
        }
    }
    let x_buf = up(k * 4, xv.as_ptr().cast());
    let (y_buf, y_mem) = vk
        .buffer((m * 4) as u64, BUFFER_USAGE_STORAGE, host)
        .unwrap();
    let y_map = vk.map(y_mem).cast::<f32>();

    // split-K at the measured knee; windows are blocks (chart) or elements (direct); the
    // window count is clamped to the span (windows past it are provably empty).
    let tt = thread_target();
    let span = if carrier.is_chart() {
        blocks as u32
    } else {
        k as u32
    };
    let segments = if (m as u32) < tt {
        (tt / m as u32).next_power_of_two().min(span)
    } else {
        1
    };
    let groups_x = (m as u32).div_ceil(local());
    let mut stages: Vec<Stage> = Vec::new();
    let out_stage1 = if segments > 1 {
        vk.buffer(
            (m * segments as usize * 4) as u64,
            BUFFER_USAGE_STORAGE,
            dev,
        )
        .unwrap()
        .0
    } else {
        y_buf
    };
    // one pipeline, one descriptor set PER WEIGHT COPY (the rotation swaps only the dset)
    let mut sets1: Vec<(Handle, Handle)> = Vec::new();
    for c in 0..copies {
        let mut bufs1 = vec![w_copies[c], x_buf, out_stage1];
        if let Some(&(dm_buf, xs_buf)) = chart_copies.get(c) {
            bufs1.extend([dm_buf, xs_buf]);
        }
        sets1.push(vk.ssbo_set(&bufs1));
    }
    let (l1, d1) = sets1[0];
    stages.push(Stage {
        pipeline: vk.pipeline(
            &gemv_bytes(m as u32, k as u32, local(), segments, carrier),
            l1,
        ),
        layout: l1,
        dset: d1,
        groups: (groups_x, segments),
    });
    if segments > 1 {
        let ones = vec![1f32; segments as usize];
        let ones_buf = up(segments as usize * 4, ones.as_ptr().cast());
        let (l2, d2) = vk.ssbo_set(&[out_stage1, ones_buf, y_buf]);
        stages.push(Stage {
            pipeline: vk.pipeline(
                &gemv_bytes(m as u32, segments, local(), 1, Carrier::F32),
                l2,
            ),
            layout: l2,
            dset: d2,
            groups: (groups_x, 1),
        });
    }

    // correctness: f64 truth over THIS carrier's dequantized weights
    let cb = vk.command_buffer();
    vk.begin(cb);
    record(vk, cb, &stages, true);
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
    let rows: Vec<usize> = if m <= 64 {
        (0..m).collect()
    } else {
        vec![0, 1, m / 2, m - 1]
    };
    let mut bad = 0usize;
    for &r in &rows {
        let truth: f64 = (0..k)
            .map(|kk| f64::from(prep.wprime[kk * m + r]) * f64::from(xv[kk]))
            .sum();
        let got = f64::from(y_map.add(r).read_volatile());
        if ((got - truth) / truth.abs().max(1e-6)).abs() > 5e-4 {
            eprintln!(
                "FAIL {} {m}x{k} row {r}: gpu {got}, truth {truth}",
                carrier.name()
            );
            bad += 1;
        }
    }
    if bad > 0 {
        return true;
    }
    if m <= 64 {
        println!(
            "gemv {m:>5}x{k:>5} {:>3}: correct on all {m} rows (toy shape, no bench)",
            carrier.name()
        );
        return false;
    }

    // bench: warm to boost, best of 5
    let bench = vk.command_buffer();
    vk.begin(bench);
    for i in 0..ITERS {
        if i > 0 {
            vk.barrier(
                bench,
                STAGE_COMPUTE,
                STAGE_COMPUTE,
                ACCESS_SHADER_WRITE,
                ACCESS_SHADER_WRITE,
            );
        }
        // rotate the weight copy: stage 1's dset cycles, everything else identical
        stages[0].dset = sets1[i as usize % copies].1;
        record(vk, bench, &stages, false);
    }
    check((vk.end_cb)(bench), "vkEndCommandBuffer");
    let warm = std::time::Instant::now();
    while warm.elapsed().as_millis() < 500 {
        vk.submit_wait(bench);
    }
    let mut times: Vec<f64> = (0..5)
        .map(|_| {
            let t0 = std::time::Instant::now();
            vk.submit_wait(bench);
            t0.elapsed().as_secs_f64()
        })
        .collect();
    // a dedicated energy pass: the NVML mJ counter ticks every ~10-100 ms, so a single 120 µs
    // submit can't be sampled — run continuously for ~300 ms (several ticks) and divide.
    let (e0, region) = (
        nvml().and_then(|n| n.energy_mj()),
        std::time::Instant::now(),
    );
    let mut eiters = 0u64;
    while region.elapsed().as_millis() < 300 {
        vk.submit_wait(bench);
        eiters += u64::from(ITERS);
    }
    let region_s = region.elapsed().as_secs_f64();
    let e1 = nvml().and_then(|n| n.energy_mj());
    times.sort_by(f64::total_cmp);
    let (dt, dt_med) = (times[0], times[2]);
    let param_bytes = if carrier.is_chart() {
        2 * m * blocks * 4 + blocks * 4
    } else {
        0
    };
    let bytes =
        (m * k * carrier.bytes_per_elem_x4() as usize / 4 + param_bytes + k * 4 + m * 4) as f64;
    let us = dt / f64::from(ITERS) * 1e6;
    let us_med = dt_med / f64::from(ITERS) * 1e6;
    let gbs = bytes * f64::from(ITERS) / dt / 1e9;
    // pJ per MAC (m·k multiply-adds/iter) and average board power over the region
    let energy = format!(
        "  energy: {}",
        match e0.zip(e1) {
            Some((a, b)) if b > a && eiters > 0 => {
                let mj = (b - a) as f64;
                let pj_per_mac = mj * 1e9 / (eiters as f64 * (m * k) as f64);
                let watts = mj / 1000.0 / region_s;
                format!("{pj_per_mac:.2} pJ/MAC  {watts:.0} W avg")
            }
            _ => "n/a".into(),
        }
    );
    println!(
        "gemv {m:>5}x{k:>5} {:>3}: {us:>7.1} µs/iter best ({us_med:.1} median)  {gbs:>7.1} GB/s eff{energy}  (S={segments}, C={copies})",
        carrier.name(),
    );
    false
}

/// Quantize block b, row r of column-major `wv` to `levels`-max codes: returns (d, lo, codes[32]).
fn quant_block(wv: &[f32], m: usize, b: usize, r: usize, levels: f32) -> (f32, f32, [u32; 32]) {
    let vals: [f32; 32] = std::array::from_fn(|j| wv[(b * 32 + j) * m + r]);
    let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let d = if hi > lo { (hi - lo) / levels } else { 1.0 };
    let codes = std::array::from_fn(|j| {
        (((vals[j] - lo) / d).round() as i64).clamp(0, levels as i64) as u32
    });
    (d, lo, codes)
}

/// **Symmetric ternary (BitNet b1.58) as the DP4A chart at its floor** — sanguine
/// `TernaryDP4A`: the trinity `{−1,0,+1}` weight is `dot_plane_sum`'s single-plane floor.
/// Per-block scale = mean(|w|); `t = round(w/scale) ∈ {−1,0,+1}`; encode as the chart code
/// `q = t + 1 ∈ {0,1,2}` with `d = scale`, `lo = −scale`, so the kernel's `w′ = d·q + lo =
/// scale·(q−1) = scale·t` — the SAME `gemv_dp4a_module`, only the (d, lo, code) data is the trit
/// (`ternary_dp4a_characterization`: ternary → DP4A is `(d,m)=(scale,−scale)`). Packed in a Q4
/// nibble it moves HALF the bytes of Q8 (`ternary_transport_floor`), the byte lever on metal.
fn quant_ternary_block(wv: &[f32], m: usize, b: usize, r: usize) -> (f32, f32, [u32; 32]) {
    let vals: [f32; 32] = std::array::from_fn(|j| wv[(b * 32 + j) * m + r]);
    let mean_abs = vals.iter().map(|v| v.abs()).sum::<f32>() / 32.0;
    let scale = if mean_abs > 0.0 { mean_abs } else { 1.0 };
    let codes = std::array::from_fn(|j| {
        let t = (vals[j] / scale).round().clamp(-1.0, 1.0) as i32; // {−1,0,+1} — the trinity
        (t + 1) as u32 // {0,1,2} — the chart code q, w′ = scale·(q−1)
    });
    (scale, -scale, codes)
}

/// The integer-dot (DP4A) chart GEMV — the `SealChartFold` fold in its native integer form,
/// the carrier is the dial. Q8: `W[c·M+r]` = 4 uint8 codes, one DP4A per word, activation
/// word XQ[c]. Q4: `W[c·M+r]` = 8 nibbles (HALF the weight transport — the measured energy
/// floor is bytes moved), split even/odd into two DP4A against deinterleaved activation words
/// XQ[2c] (even k) / XQ[2c+1] (odd k). Activations int8-quantized (global scale sx), the scale
/// premultiplied `d' = d·sx`. Correctness gated against the f64 of the KERNEL's own arithmetic
/// (the integer dot is exact) at 5e-4; the W8A8 deviation from full precision is reported
/// separately (the carrier's approximation, not the kernel's error).
///
/// True = fail.
unsafe fn dp4a_shape(vk: &Vk, carrier: Carrier, m: usize, k: usize, ternary: bool) -> bool {
    let blocks = k / 32;
    let pack = carrier.pack() as usize; //  codes per weight word (Q8 → 4, Q4 → 8)
    let chunks = k / pack; //               weight words along k
    let levels = carrier.qmask() as f32;
    let dev = MEMORY_DEVICE_LOCAL;
    let host = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT;

    let wv: Vec<f32> = (0..m * k).map(|i| cell(i as u64)).collect();
    let xv: Vec<f32> = (0..k).map(|i| cell((m * k + i) as u64)).collect();

    // int8 activations (global scale); block sums use TRUE x
    let xmax = xv.iter().fold(0f32, |a, &v| a.max(v.abs()));
    let sx = if xmax > 0.0 { xmax / 127.0 } else { 1.0 };
    let xq: Vec<i32> = xv
        .iter()
        .map(|&v| ((v / sx).round() as i32).clamp(-127, 127))
        .collect();
    let byte = |v: i32| u32::from(v as i8 as u8);
    // K/4 activation words either way: Q8 = 4 consecutive k per word; Q4 = deinterleaved
    // even/odd (XQ[2c] = k 8c,8c+2,…; XQ[2c+1] = k 8c+1,8c+3,…) to match the nibble split.
    // N-way deinterleave, matching the kernel's phase split: weight word `c` holds `pack` codes;
    // byte `b` of it carries codes at positions `b·dpw .. b·dpw+dpw-1`, so phase `l` (0..dpw) dots
    // against activation word XQ[dpw·c + l] whose byte `b` = xq[c·pack + b·dpw + l]. Q8 (dpw=1) →
    // XQ[c]; Q4 (dpw=2) → even/odd; Q2 (dpw=4) → the four 2-bit phases. Total k/4 activation words.
    let dpw = pack / 4;
    let mut xq_words = vec![0u32; k / 4];
    for c in 0..chunks {
        for phase in 0..dpw {
            for b in 0..4 {
                xq_words[dpw * c + phase] |= byte(xq[c * pack + b * dpw + phase]) << (b * 8);
            }
        }
    }
    let xs: Vec<f32> = (0..blocks)
        .map(|b| (0..32).map(|j| xv[b * 32 + j]).sum())
        .collect();

    // W k-packed + interleaved (d'=d·sx, lo) per (block, row)
    let width = 32 / pack as u32; //  bits per code in a word (Q8 → 8, Q4 → 4)
    let mut w_words = vec![0u32; chunks * m];
    let mut dm = vec![0f32; 2 * m * blocks];
    for r in 0..m {
        for b in 0..blocks {
            let (d, lo, codes) = if ternary {
                quant_ternary_block(&wv, m, b, r)
            } else {
                quant_block(&wv, m, b, r, levels)
            };
            dm[2 * (b * m + r)] = d * sx;
            dm[2 * (b * m + r) + 1] = lo;
            for j in 0..32 {
                let kk = b * 32 + j;
                w_words[(kk / pack) * m + r] |= codes[j] << ((kk % pack) as u32 * width);
            }
        }
    }

    // staging + upload
    let w_bytes = w_words.len() * 4;
    let stage_bytes = w_bytes.max(2 * m * blocks * 4).max(xq_words.len() * 4) as u64;
    let (stage_buf, stage_mem) = vk
        .buffer(stage_bytes, BUFFER_USAGE_TRANSFER_SRC, host)
        .unwrap();
    let stage = vk.map(stage_mem).cast::<u8>();
    let up = |bytes: usize, ptr: *const u8| -> Handle {
        let (buf, _) = vk
            .buffer(
                bytes as u64,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
                dev,
            )
            .unwrap();
        std::ptr::copy_nonoverlapping(ptr, stage, bytes);
        upload(vk, stage_buf, buf, bytes as u64);
        buf
    };
    // L2-defeat: rotate the dominant buffers (W + DM)
    let footprint = w_bytes + dm.len() * 4;
    let copies = (160_000_000usize).div_ceil(footprint).clamp(1, 4);
    let mut wdm_copies: Vec<(Handle, Handle)> = Vec::new();
    for _ in 0..copies {
        wdm_copies.push((
            up(w_bytes, w_words.as_ptr().cast()),
            up(dm.len() * 4, dm.as_ptr().cast()),
        ));
    }
    let xq_buf = up(xq_words.len() * 4, xq_words.as_ptr().cast());
    let xs_buf = up(blocks * 4, xs.as_ptr().cast());
    let (y_buf, y_mem) = vk
        .buffer((m * 4) as u64, BUFFER_USAGE_STORAGE, host)
        .unwrap();
    let y_map = vk.map(y_mem).cast::<f32>();

    // split-K over blocks, same knee as the chart path
    let tt = thread_target();
    let span = blocks as u32;
    let segments = if (m as u32) < tt {
        (tt / m as u32).next_power_of_two().min(span)
    } else {
        1
    };
    let groups_x = (m as u32).div_ceil(local());
    let out_stage1 = if segments > 1 {
        vk.buffer(
            (m * segments as usize * 4) as u64,
            BUFFER_USAGE_STORAGE,
            dev,
        )
        .unwrap()
        .0
    } else {
        y_buf
    };
    let mut sets1: Vec<(Handle, Handle)> = Vec::new();
    for c in 0..copies {
        let (w_buf, dm_buf) = wdm_copies[c];
        sets1.push(vk.ssbo_set(&[w_buf, xq_buf, out_stage1, dm_buf, xs_buf]));
    }
    let (l1, d1) = sets1[0];
    let mut stages: Vec<Stage> = vec![Stage {
        pipeline: vk.pipeline(
            &gemv_dp4a_bytes(m as u32, k as u32, local(), segments, carrier),
            l1,
        ),
        layout: l1,
        dset: d1,
        groups: (groups_x, segments),
    }];
    if segments > 1 {
        let ones = vec![1f32; segments as usize];
        let ones_buf = up(segments as usize * 4, ones.as_ptr().cast());
        let (l2, d2) = vk.ssbo_set(&[out_stage1, ones_buf, y_buf]);
        stages.push(Stage {
            pipeline: vk.pipeline(
                &gemv_bytes(m as u32, segments, local(), 1, Carrier::F32),
                l2,
            ),
            layout: l2,
            dset: d2,
            groups: (groups_x, 1),
        });
    }

    // correctness: f64 of the kernel's own arithmetic; report W8A8 deviation separately
    let cb = vk.command_buffer();
    vk.begin(cb);
    record(vk, cb, &stages, true);
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
    let tag = if ternary {
        format!("{}-tern", carrier.name())
    } else {
        format!("{}dp4a", carrier.name())
    };
    let rows: Vec<usize> = if m <= 64 {
        (0..m).collect()
    } else {
        vec![0, 1, m / 2, m - 1]
    };
    let (mut bad, mut max_w8a8) = (0usize, 0f64);
    for &r in &rows {
        let (mut kern, mut fp) = (0f64, 0f64);
        for b in 0..blocks {
            let (d, lo, codes) = if ternary {
                quant_ternary_block(&wv, m, b, r)
            } else {
                quant_block(&wv, m, b, r, levels)
            };
            let mut accq = 0i64;
            for j in 0..32 {
                let kk = b * 32 + j;
                accq += i64::from(codes[j]) * i64::from(xq[kk]); // exact integer inner sum
                fp += f64::from(d * codes[j] as f32 + lo) * f64::from(xv[kk]); // full-precision
            }
            kern += f64::from(d * sx) * accq as f64 + f64::from(lo) * f64::from(xs[b]);
        }
        let got = f64::from(y_map.add(r).read_volatile());
        if ((got - kern) / kern.abs().max(1e-6)).abs() > 5e-4 {
            eprintln!("FAIL {tag} {m}x{k} row {r}: gpu {got}, kernel-truth {kern}");
            bad += 1;
        }
        max_w8a8 = max_w8a8.max(((got - fp) / fp.abs().max(1e-6)).abs());
    }
    if bad > 0 {
        return true;
    }
    if m <= 64 {
        println!("gemv {m:>5}x{k:>5} {tag}: correct on all {m} rows (W8A8 dev {max_w8a8:.1e}, toy shape)");
        return false;
    }

    // bench: warm to boost, best of 5, then a dedicated energy pass
    let bench = vk.command_buffer();
    vk.begin(bench);
    for i in 0..ITERS {
        if i > 0 {
            vk.barrier(
                bench,
                STAGE_COMPUTE,
                STAGE_COMPUTE,
                ACCESS_SHADER_WRITE,
                ACCESS_SHADER_WRITE,
            );
        }
        stages[0].dset = sets1[i as usize % copies].1;
        record(vk, bench, &stages, false);
    }
    check((vk.end_cb)(bench), "vkEndCommandBuffer");
    let warm = std::time::Instant::now();
    while warm.elapsed().as_millis() < 500 {
        vk.submit_wait(bench);
    }
    let mut times: Vec<f64> = (0..5)
        .map(|_| {
            let t0 = std::time::Instant::now();
            vk.submit_wait(bench);
            t0.elapsed().as_secs_f64()
        })
        .collect();
    let (e0, region) = (
        nvml().and_then(|n| n.energy_mj()),
        std::time::Instant::now(),
    );
    let mut eiters = 0u64;
    while region.elapsed().as_millis() < 300 {
        vk.submit_wait(bench);
        eiters += u64::from(ITERS);
    }
    let region_s = region.elapsed().as_secs_f64();
    let e1 = nvml().and_then(|n| n.energy_mj());
    times.sort_by(f64::total_cmp);
    let (dt, dt_med) = (times[0], times[2]);
    // bytes moved: W codes (Q8 1 B/elem, Q4 0.5) + DM (2 f32/block·row) + XS + XQ + y
    let param_bytes = 2 * m * blocks * 4 + blocks * 4;
    let bytes = (w_bytes + param_bytes + xq_words.len() * 4 + m * 4) as f64;
    let us = dt / f64::from(ITERS) * 1e6;
    let us_med = dt_med / f64::from(ITERS) * 1e6;
    let gbs = bytes * f64::from(ITERS) / dt / 1e9;
    let energy = format!(
        "  energy: {}",
        match e0.zip(e1) {
            Some((a, b)) if b > a && eiters > 0 => {
                let mj = (b - a) as f64;
                let pj_per_mac = mj * 1e9 / (eiters as f64 * (m * k) as f64);
                let watts = mj / 1000.0 / region_s;
                format!("{pj_per_mac:.2} pJ/MAC  {watts:.0} W avg")
            }
            _ => "n/a".into(),
        }
    );
    println!(
        "gemv {m:>5}x{k:>5} {tag}: {us:>7.1} µs/iter best ({us_med:.1} median)  {gbs:>7.1} GB/s eff{energy}  (S={segments}, C={copies}, W8A8 dev {max_w8a8:.1e})",
    );
    false
}

/// **The 3-trit ternary BASIS on metal** — `4-bit→ternary` at inference. A 27-level code
/// `c = t₀·1 + t₁·3 + t₂·9`, `tₚ ∈ {−1,0,+1}` (`TernaryDP4A.balanced_ternary_lossless`), is THREE
/// `{−1,0,+1}` planes at place values {1,3,9}; each plane is a `Carrier::Q2` DP4A gemv, and their
/// dots recombine by place value (`TernaryDP4A.dot_plane_sum`). So the 3-trit matmul is three of the
/// proven ternary Q2 gemvs summed — no new kernel. Verifies the GPU 3-plane sum equals the 3-trit
/// kernel arithmetic, and reports the (small) 3-trit weight error vs fp. True = fail.
unsafe fn dp4a_ternary3(vk: &Vk, m: usize, k: usize) -> bool {
    let blocks = k / 32;
    let carrier = Carrier::Q2;
    let pack = carrier.pack() as usize; // 16 codes/word
    let chunks = k / pack;
    let width = 32 / pack as u32; // 2 bits/code
    let dev = MEMORY_DEVICE_LOCAL;
    let host = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT;

    let wv: Vec<f32> = (0..m * k).map(|i| cell(i as u64)).collect();
    let xv: Vec<f32> = (0..k).map(|i| cell((m * k + i) as u64)).collect();
    let xmax = xv.iter().fold(0f32, |a, &v| a.max(v.abs()));
    let sx = if xmax > 0.0 { xmax / 127.0 } else { 1.0 };
    let xq: Vec<i32> = xv
        .iter()
        .map(|&v| ((v / sx).round() as i32).clamp(-127, 127))
        .collect();
    let byte = |v: i32| u32::from(v as i8 as u8);
    let dpw = pack / 4; // 4 phases
    let mut xq_words = vec![0u32; k / 4];
    for c in 0..chunks {
        for phase in 0..dpw {
            for b in 0..4 {
                xq_words[dpw * c + phase] |= byte(xq[c * pack + b * dpw + phase]) << (b * 8);
            }
        }
    }
    let xs: Vec<f32> = (0..blocks)
        .map(|b| (0..32).map(|j| xv[b * 32 + j]).sum())
        .collect();

    // 3-trit quantize each 32-block, then split into 3 Q2 planes. scale = max|w|/13 (maxlev =
    // (3³−1)/2). Plane p: (d, lo) = (3ᵖ·scale, −3ᵖ·scale), code q = tₚ+1, so w′ₚ = 3ᵖ·scale·(q−1).
    let mut w_words: [Vec<u32>; 3] = std::array::from_fn(|_| vec![0u32; chunks * m]);
    let mut dm: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0f32; 2 * m * blocks]);
    for r in 0..m {
        for b in 0..blocks {
            let vals: [f32; 32] = std::array::from_fn(|j| wv[(b * 32 + j) * m + r]);
            let maxabs = vals.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let scale = if maxabs > 0.0 { maxabs / 13.0 } else { 1.0 };
            for (p, (dmp, place)) in dm.iter_mut().zip([1f32, 3.0, 9.0]).enumerate() {
                let _ = p;
                dmp[2 * (b * m + r)] = place * scale * sx;
                dmp[2 * (b * m + r) + 1] = -place * scale;
            }
            for j in 0..32 {
                let kk = b * 32 + j;
                let mut c = (vals[j] / scale).round().clamp(-13.0, 13.0) as i32;
                for wp in w_words.iter_mut() {
                    let mut rem = c % 3;
                    c /= 3;
                    if rem == 2 {
                        rem = -1;
                        c += 1;
                    } else if rem == -2 {
                        rem = 1;
                        c -= 1;
                    }
                    let code = (rem + 1) as u32; // {−1,0,+1} → {0,1,2}
                    wp[(kk / pack) * m + r] |= code << ((kk % pack) as u32 * width);
                }
            }
        }
    }

    // upload: shared activations; per-plane weights/scales/y.
    let wbytes = w_words[0].len() * 4;
    let stage_bytes = wbytes.max(dm[0].len() * 4).max(xq_words.len() * 4) as u64;
    let (stage_buf, stage_mem) = vk
        .buffer(stage_bytes, BUFFER_USAGE_TRANSFER_SRC, host)
        .unwrap();
    let stage = vk.map(stage_mem).cast::<u8>();
    let up = |bytes: usize, ptr: *const u8| -> Handle {
        let (buf, _) = vk
            .buffer(
                bytes as u64,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
                dev,
            )
            .unwrap();
        std::ptr::copy_nonoverlapping(ptr, stage, bytes);
        upload(vk, stage_buf, buf, bytes as u64);
        buf
    };
    let xq_buf = up(xq_words.len() * 4, xq_words.as_ptr().cast());
    let xs_buf = up(blocks * 4, xs.as_ptr().cast());
    let tt = thread_target();
    let segments = if (m as u32) < tt {
        (tt / m as u32).next_power_of_two().min(blocks as u32)
    } else {
        1
    };
    let groups_x = (m as u32).div_ceil(local());
    let ones_buf = (segments > 1).then(|| {
        up(
            segments as usize * 4,
            vec![1f32; segments as usize].as_ptr().cast(),
        )
    });

    let mut stages: Vec<Stage> = Vec::new();
    let mut y_maps: Vec<*mut f32> = Vec::new();
    for p in 0..3 {
        let w_buf = up(wbytes, w_words[p].as_ptr().cast());
        let dm_buf = up(dm[p].len() * 4, dm[p].as_ptr().cast());
        let (y_buf, y_mem) = vk
            .buffer((m * 4) as u64, BUFFER_USAGE_STORAGE, host)
            .unwrap();
        y_maps.push(vk.map(y_mem).cast::<f32>());
        let out1 = if segments > 1 {
            vk.buffer(
                (m * segments as usize * 4) as u64,
                BUFFER_USAGE_STORAGE,
                dev,
            )
            .unwrap()
            .0
        } else {
            y_buf
        };
        let (l1, d1) = vk.ssbo_set(&[w_buf, xq_buf, out1, dm_buf, xs_buf]);
        stages.push(Stage {
            pipeline: vk.pipeline(
                &gemv_dp4a_bytes(m as u32, k as u32, local(), segments, carrier),
                l1,
            ),
            layout: l1,
            dset: d1,
            groups: (groups_x, segments),
        });
        if segments > 1 {
            let (l2, d2) = vk.ssbo_set(&[out1, ones_buf.unwrap(), y_buf]);
            stages.push(Stage {
                pipeline: vk.pipeline(
                    &gemv_bytes(m as u32, segments, local(), 1, Carrier::F32),
                    l2,
                ),
                layout: l2,
                dset: d2,
                groups: (groups_x, 1),
            });
        }
    }

    let cb = vk.command_buffer();
    vk.begin(cb);
    record(vk, cb, &stages, true);
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);

    // correctness: GPU (Σ of 3 planes) == the 3-trit kernel arithmetic (each plane's d·sx·accq +
    // lo·xs, place-valued); report the 3-trit WEIGHT error vs fp separately.
    let rows: Vec<usize> = if m <= 64 {
        (0..m).collect()
    } else {
        vec![0, 1, m / 2, m - 1]
    };
    let (mut bad, mut max_qerr) = (0usize, 0f64);
    for &r in &rows {
        let (mut kern3, mut fp3, mut fpw) = (0f64, 0f64, 0f64);
        for b in 0..blocks {
            let vals: [f32; 32] = std::array::from_fn(|j| wv[(b * 32 + j) * m + r]);
            let maxabs = vals.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let scale = if maxabs > 0.0 { maxabs / 13.0 } else { 1.0 };
            let mut accq = [0i64; 3];
            for j in 0..32 {
                let kk = b * 32 + j;
                let cf = (vals[j] / scale).round().clamp(-13.0, 13.0);
                fp3 += f64::from(scale * cf) * f64::from(xv[kk]);
                fpw += f64::from(vals[j]) * f64::from(xv[kk]);
                let mut c = cf as i32;
                for a in accq.iter_mut() {
                    let mut rem = c % 3;
                    c /= 3;
                    if rem == 2 {
                        rem = -1;
                        c += 1;
                    } else if rem == -2 {
                        rem = 1;
                        c -= 1;
                    }
                    *a += i64::from((rem + 1) as i64) * i64::from(xq[kk]);
                }
            }
            for (a, place) in accq.iter().zip([1f64, 3.0, 9.0]) {
                kern3 += place * f64::from(scale) * f64::from(sx) * *a as f64
                    - place * f64::from(scale) * f64::from(xs[b]);
            }
        }
        let got: f64 = (0..3)
            .map(|p| f64::from(y_maps[p].add(r).read_volatile()))
            .sum();
        if ((got - kern3) / kern3.abs().max(1e-6)).abs() > 5e-4 {
            eprintln!("FAIL q2-tern3 {m}x{k} row {r}: gpu {got}, kernel {kern3}");
            bad += 1;
        }
        max_qerr = max_qerr.max(((fp3 - fpw) / fpw.abs().max(1e-6)).abs());
    }
    if bad > 0 {
        return true;
    }
    if m <= 64 {
        println!("gemv {m:>5}x{k:>5} q2-tern3: correct on all {m} rows (3-trit-vs-fp {max_qerr:.1e}, toy shape)");
        return false;
    }
    // latency: 3 plane-gemvs, best of 5. Transport = 3 planes × 2-bit = 6 bits/weight.
    let warm = std::time::Instant::now();
    while warm.elapsed().as_millis() < 500 {
        vk.submit_wait(cb);
    }
    let mut times: Vec<f64> = (0..5)
        .map(|_| {
            let t0 = std::time::Instant::now();
            vk.submit_wait(cb);
            t0.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(f64::total_cmp);
    let us = times[0] * 1e6;
    let wbits = 3.0 * 2.0; // 3 planes, 2 bits each
    println!(
        "gemv {m:>5}x{k:>5} q2-tern3: {us:>7.1} µs (3-plane sum)  {wbits:.0} bit/w  3-trit-vs-fp {max_qerr:.1e}  (S={segments})",
    );
    false
}

unsafe fn record(vk: &Vk, cb: CommandBuffer, stages: &[Stage], to_host: bool) {
    for (i, s) in stages.iter().enumerate() {
        if i > 0 {
            vk.barrier(
                cb,
                STAGE_COMPUTE,
                STAGE_COMPUTE,
                ACCESS_SHADER_WRITE,
                ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
            );
        }
        (vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
        (vk.bind_sets)(
            cb,
            PIPELINE_BIND_POINT_COMPUTE,
            s.layout,
            0,
            1,
            &s.dset,
            0,
            std::ptr::null(),
        );
        (vk.dispatch)(cb, s.groups.0, s.groups.1, 1);
    }
    if to_host {
        vk.barrier(
            cb,
            STAGE_COMPUTE,
            STAGE_HOST,
            ACCESS_SHADER_WRITE,
            ACCESS_HOST_READ,
        );
    }
}

unsafe fn upload(vk: &Vk, src: Handle, dst: Handle, size: u64) {
    let cb = vk.command_buffer();
    vk.begin(cb);
    let region = BufferCopy {
        src_offset: 0,
        dst_offset: 0,
        size,
    };
    (vk.copy_buffer)(cb, src, dst, 1, &region);
    vk.barrier(
        cb,
        STAGE_TRANSFER,
        STAGE_COMPUTE,
        ACCESS_TRANSFER_WRITE,
        ACCESS_SHADER_READ,
    );
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
}
