//! **The routed decode gemv, dumped at the MoE decode shapes** — `gemv_dp4a_moe_bytes` (Q4 carrier,
//! `dyn_sx = true`: the served path, `bedrock/src/serve/gpu.rs:308`) emitted as SPIR-V for the two
//! reference MoE configs, so its inner loop can be counted against vLLM's `fused_moe_kernel`
//! (`results/moe-ir-reference.md`).
//!
//! Always emits `<out>/*.spv` (no GPU needed — the module is pure emission). With `--features gpu`
//! it also compiles each module against a FRESH pipeline cache and writes `<out>/*.pcache`, the
//! one-container blob `scripts/nvuc_sass.py` carves SM120 SASS out of, plus the driver's own
//! statistics (registers/thread, binary bytes, spill bytes) — the same route
//! `bedrock/examples/decode_sass.rs` takes for the dense decode kernels.
//!
//!   cargo run --release --example moe_spirv_dump -- /tmp/moe_ir
//!   cargo run --release --features gpu --example moe_spirv_dump -- /tmp/moe_ir

use modelfold::simt::{gemv_dp4a_moe_bytes, Carrier};

/// `(name, m, k, weighted)` — one routed gemv per (model, matmul), at batch 1.
///
/// `m` is the PER-EXPERT row count and `k` the reduction length, matching
/// `bedrock::serve::gpu::make_moe_gemv`. w13 is the fused gate+up (`m = 2·moe_dff`), w2 the down
/// projection (`m = hidden`). The vLLM reference calls the same two matmuls `w1`/`w2` with
/// `w1 = [E, 2·moe_dff, hidden]` and `w2 = [E, hidden, moe_dff]`. `weighted` is the router-weight
/// epilogue (vLLM's `MUL_ROUTED_WEIGHT`) — on for the down projection only.
const SHAPES: [(&str, u32, u32, bool); 4] = [
    // OLMoE-1B-7B: E=64, hidden 2048, moe_dff 1024
    ("olmoe.w13", 2048, 2048, false),
    ("olmoe.w2", 2048, 1024, true),
    // Qwen3-30B-A3B: E=128, hidden 2048, moe_dff 768
    ("qwen3-30b-a3b.w13", 1536, 2048, false),
    ("qwen3-30b-a3b.w2", 2048, 768, true),
];

/// `bedrock::serve::gpu::local_wg()`'s default (`DEC_LOCAL`), replicated: modelfold examples do not
/// depend on the serving crate's dials.
const LOCAL: u32 = 128;

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/moe_ir".into());
    std::fs::create_dir_all(&out).ok();
    let carrier = Carrier::Q4;
    let jobs: Vec<(String, Vec<u8>)> = SHAPES
        .iter()
        .map(|&(nm, m, k, weighted)| {
            // the per-expert strides `make_moe_gemv` computes
            let wpe = (k / carrier.pack()) * m;
            let dmpe = (k / 32) * m;
            // `weighted` and `x_slot` are the same predicate in the chain — both are "this is the
            // DOWN projection": it applies the router weight AND reads each slot's own activation.
            let spv = gemv_dp4a_moe_bytes(m, k, LOCAL, carrier, wpe, dmpe, weighted, weighted);
            println!(
                "{nm}: m {m} k {k} {carrier:?} local {LOCAL} \
                 wpe {wpe} dmpe {dmpe} weighted {weighted} → {} SPIR-V bytes",
                spv.len()
            );
            (format!("moe.{nm}.q4.dyn"), spv)
        })
        .collect();
    for (nm, spv) in &jobs {
        std::fs::write(format!("{out}/{nm}.spv"), spv).ok();
    }
    println!("spv → {out}/*.spv  (spirv-dis to count the inner loop)");
    #[cfg(feature = "gpu")]
    sass(&jobs, &out);
}

/// Compile each module and file its isolated pipeline-cache blob + driver statistics.
#[cfg(feature = "gpu")]
fn sass(jobs: &[(String, Vec<u8>)], out: &str) {
    use modelfold::gpu::*;
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(msg) => {
            println!("SKIP pcache: {msg}");
            return;
        }
    };
    unsafe {
        println!("\ndevice: {}", vk.device_name);
        println!(
            "  {:<40} {:>5} {:>9} {:>8} {:>7}",
            "kernel", "regs", "binary B", "shared B", "spill B"
        );
        for (nm, code) in jobs {
            // bindings: 0 W, 1 XQ, 2 OUT, 3 DM, 4 XS, 5 SX, 6 SEL, 7 SWT (weighted only —
            // an extra unused SSBO in the set is harmless, so one layout serves both forms)
            let dummy: Vec<Handle> = (0..8)
                .map(|_| {
                    vk.buffer(4096, BUFFER_USAGE_STORAGE, MEMORY_DEVICE_LOCAL)
                        .unwrap()
                        .0
                })
                .collect();
            let (layout, _d) = vk.ssbo_set(&dummy);
            let (pipe, blob) = vk.isolated_cache_blob(code, layout);
            let stats = vk.stats(pipe);
            let get = |n: &str| {
                stats
                    .iter()
                    .find(|s| s.name.contains(n))
                    .map(|s| s.value.clone())
                    .unwrap_or_else(|| "-".into())
            };
            println!(
                "  {nm:<40} {:>5} {:>9} {:>8} {:>7}",
                get("Register Count"),
                get("Binary Size"),
                get("Shared Memory Size"),
                get("Stack Size")
            );
            std::fs::write(format!("{out}/{nm}.pcache"), &blob).ok();
        }
        println!("\n  pcache → {out}/*.pcache  (carve with scripts/nvuc_sass.py)");
    }
}
