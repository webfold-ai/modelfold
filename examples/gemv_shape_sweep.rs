//! **Can the slow shapes reach the fast one's bandwidth?** — split-K and workgroup width swept at
//! the exact `(m, k)` the served Qwen3.8-27B decode runs.
//!
//! `results/27b-decode-profile.md` measured the same emitter reaching **893 GB/s on `lm_head` and
//! 531 on `dn_z`**. The slow ones are long-k/short-m, so row parallelism alone cannot fill 84 SMs
//! and split-K has to buy the occupancy — but `segs()` picks the segment count from ONE global
//! threshold (`DEC_SPLITK`, default 16384) that was tuned on the 0.5B. At the 27B that gives
//! `ffn_down` (m=5120) four segments = 160 workgroups, against `ffn_gateup`'s 272.
//!
//! This sweeps the dial instead of arguing about it. Synthetic weights, no model load, so a
//! configuration costs a second rather than a thirteen-minute load.
//!
//! **Stage 1 only — which BIASES this example toward large `s`, and the bias is measured.** Under
//! split-K the production path sets `fold = true`: partials land in `y` and the CONSUMING gemv
//! reduces them. The `s·m` floats are ~0.1% of the weight traffic, so this looked free; it is not.
//! In the chain, raising `DEC_SPLITK` 16384 -> 65536 on the 27B buys +5.6%, and 131072 LOSES 17%,
//! while this example goes on recommending 16-32 segments for every shape. Read the segment
//! optimum here as an upper bound and confirm it in the chain.
//!
//!   cargo run --release -p modelfold --features gpu --example gemv_shape_sweep

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("build with --features gpu");
    std::process::exit(2);
}

#[cfg(feature = "gpu")]
fn main() {
    use modelfold::gpu::runtime::{Dispatch, Gpu};
    use modelfold::simt::{gemv_dp4a_dyn_bytes_sc, Carrier};
    use modelfold::simt_nn::nulldispatch_bytes;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    // (label, m, k, carrier) — the rows of results/27b-decode-profile.md, with the measured
    // achieved GB/s alongside so a sweep result is read against what production got.
    let shapes: &[(&str, u32, u32, Carrier, f64)] = &[
        ("ffn_gateup", 34816, 5120, Carrier::Q2, 848.0),
        ("ffn_down", 5120, 17408, Carrier::Q2, 583.0),
        ("dn_qkv", 10240, 5120, Carrier::Q4, 691.0),
        ("dn_z", 6144, 5120, Carrier::Q2, 531.0),
        ("dn_out", 5120, 6144, Carrier::Q2, 732.0),
        ("attn_qkv", 14336, 5120, Carrier::Q4, 697.0),
        ("beta+alpha", 48, 5120, Carrier::Q2, 25.0),
    ];

    let gpu = Gpu::new().expect("vulkan");

    // ── DRAM, NOT L2 — by working-set size rather than by flushing ────────────────────────
    //
    // This card has 64 MB of L2 and the biggest chart here is ~45 MB, so a warm min-of-N loop on
    // ONE buffer reports bandwidth ABOVE the card's 960 GB/s peak. The first run of this sweep did
    // exactly that (ffn_gateup 2321 GB/s, dn_qkv 3026), which is the tell.
    //
    // The obvious fix — `gemv_coop_bench`'s flush kernel, timing [flush, gemv] minus [flush] — is
    // WORSE here and was tried first: the flush costs 141 us against a 10-60 us gemv, so the
    // signal is a difference of two large noisy numbers, and dirtying 128 MB leaves writebacks
    // competing with the timed read. It reported every shape BELOW what production measures in the
    // chain, which is the tell in the other direction.
    //
    // So: rotate over enough DISTINCT weight buffers that the working set cannot fit in L2, and
    // time them in one graph. No flush, no differencing, and every byte is read exactly once —
    // which is the arithmetic intensity decode actually has.
    const WORKING_SET: usize = 192 << 20; // 3x the card's L2

    // the two-level face's byte count — `chart_bytes_tl`'s expression, restated so this example
    // does not depend on bedrock
    let bytes_of = |m: u32, k: u32, c: Carrier| -> f64 {
        let codes = (k / c.pack()) as u64 * m as u64 * 4;
        let scales = (k / 32) as u64 * m.div_ceil(2) as u64 * 4 + m as u64 * 4;
        (codes + scales) as f64
    };

    println!(
        "{:<12} {:>6} {:>6} {:>5} {:>4} {:>4} {:>8} {:>9} {:>8}",
        "shape", "m", "k", "carr", "loc", "segs", "wgs", "µs", "GB/s"
    );
    println!("{}", "-".repeat(78));

    for &(label, m, k, carrier, measured) in shapes {
        let blocks = k / 32;
        let mut rng = Rng(0x243F_6A88_85A3_08D3 ^ ((m as u64) << 20) ^ k as u64);
        // codes, the two-level scale buffer, and the activation chart. Values are irrelevant to
        // BANDWIDTH — every configuration reads the identical bytes — so they are random.
        let words: Vec<u32> = (0..(k / carrier.pack()) as usize * m as usize)
            .map(|_| rng.next() as u32)
            .collect();
        let mrow = m.div_ceil(2) as usize;
        let two: Vec<u32> = (0..blocks as usize * mrow + m as usize)
            .map(|_| 0x3800_3800 | (rng.next() as u32 & 0x00ff_00ff))
            .collect();
        let xq: Vec<u32> = (0..(k / 4) as usize).map(|_| rng.next() as u32).collect();
        let xs: Vec<f32> = (0..blocks as usize).map(|_| 1.0).collect();
        let sx: Vec<f32> = (0..blocks as usize).map(|_| 0.01).collect();

        let nb = bytes_of(m, k, carrier);
        // enough copies to exceed L2; the codes dominate, so size the rotation off `nb`
        let nbuf = ((WORKING_SET as f64 / nb).ceil() as usize).clamp(2, 8);
        let w_bufs: Vec<_> = (0..nbuf).map(|_| gpu.upload(&words)).collect();
        let two_bufs: Vec<_> = (0..nbuf).map(|_| gpu.upload(&two)).collect();
        let xq_buf = gpu.upload(&xq);
        let xs_buf = gpu.upload(&xs);
        let sx_buf = gpu.upload(&sx);

        let mut best = (0f64, 0u32, 0u32);
        for &local in &[64u32, 128, 256] {
            for &s in &[1u32, 2, 4, 8, 16, 32] {
                if s > blocks {
                    continue;
                }
                let wgs = m.div_ceil(local) * s;
                // `y` holds `s·m` stage-1 partials under split-K
                let y = gpu.device_buffer((s as usize * m as usize).max(1) * 4);
                let spv = gemv_dp4a_dyn_bytes_sc(m, k, local, s, carrier, true);
                let pipe = gpu.pipeline(&spv, 6);
                // one dispatch per weight copy, so the graph streams `nbuf x nb` bytes and L2
                // cannot serve the second pass
                let graph: Vec<Dispatch> = (0..nbuf)
                    .map(|i| Dispatch {
                        pipe,
                        dset: gpu.bind(
                            &pipe,
                            &[&w_bufs[i], &xq_buf, &y, &two_bufs[i], &xs_buf, &sx_buf],
                        ),
                        groups: (m.div_ceil(local), s),
                    })
                    .collect();
                gpu.run(&graph);
                // best of five: this is a roofline question, so the fastest clean run is the
                // honest number and a slow one only says the card was busy.
                let mut us = f64::MAX;
                for _ in 0..5 {
                    let t = gpu.time(&graph);
                    if t.is_finite() && t > 0.0 {
                        us = us.min(t / nbuf as f64);
                    }
                }
                if !us.is_finite() {
                    continue;
                }
                let gbs = nb / (us * 1e3);
                if gbs > best.0 {
                    best = (gbs, local, s);
                }
                println!(
                    "{label:<12} {m:>6} {k:>6} {:>5} {local:>4} {s:>4} {wgs:>8} {us:>9.1} {gbs:>8.0}",
                    carrier.name()
                );
            }
        }
        println!(
            "  -> {label}: BEST {:.0} GB/s at local {} segs {} | production measured {:.0} GB/s \
({:+.0}%)\n",
            best.0,
            best.1,
            best.2,
            measured,
            100.0 * (best.0 / measured - 1.0)
        );
    }
}
