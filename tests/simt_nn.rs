//! Gate 1 for the forward's glue kernels: every module accepted by the Khronos validator
//! (`spirv-val --target-env vulkan1.1`). Honest skip when spirv-val is absent. Gate 2 —
//! the metal correctness check against the CPU reference — is `examples/simt_nn_check.rs`.

use modelfold::simt_nn::*;
use std::io::Write;
use std::process::Command;

fn spirv_val(bytes: &[u8], label: &str) -> Option<bool> {
    if Command::new("spirv-val").arg("--version").output().is_err() {
        return None;
    }
    let path = std::env::temp_dir().join(format!("hashtrinity_simt_nn_{label}.spv"));
    let mut f = std::fs::File::create(&path).expect("temp .spv");
    f.write_all(bytes).expect("write .spv");
    drop(f);
    let out = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1"])
        .arg(&path)
        .output()
        .expect("run spirv-val");
    if !out.status.success() {
        eprintln!(
            "spirv-val [{label}]: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Some(out.status.success())
}

#[test]
fn nn_modules_validate() {
    let mods: Vec<(&str, Vec<u8>)> = vec![
        ("embed", embed_f16_bytes(896, 151936, 256)),
        (
            "fusedropekv",
            fused_rope_kv_bytes(14, 2, 64, 2048, 1e6, 0, 64, false),
        ),
        (
            "fusedropekvknot",
            fused_rope_kv_bytes(14, 2, 64, 2048, 1e6, 64, 64, false),
        ),
        (
            "flashpartial",
            flash_partial_bytes(14, 2, 64, 2048, 0.125, 8, 64, false, false, false, 0),
        ),
        (
            "flashpartialknot",
            flash_partial_bytes(14, 2, 64, 2048, 0.125, 8, 64, true, false, false, 0),
        ),
        ("thetascan", theta_scan_bytes(14, 2, 64, 2048, 0.125, 64, 8)),
        (
            "thetaselect",
            theta_select_bytes(14, 2048, 64, 8, 1, 2, 16.635, true, 0, 0),
        ),
        // compact addressing — the mode pool_fill exists to make legal
        (
            "flashpartialcompact",
            flash_partial_bytes(14, 2, 64, 2048, 0.125, 8, 64, true, true, false, 0),
        ),
        ("flashcombine", flash_combine_bytes(14, 64, 8)),
        // the grid barrier and its null control. spirv-val is the ONLY cheap gate here: a
        // structurally illegal atomic (Acquire on a store, a mis-scoped semantic) does not fail
        // loudly on the device, it hangs the card — so this must stay green before any run.
        ("gridsync", gridsync_bytes(64, 8, 64, 0)),
        ("gridsyncwork", gridsync_bytes(64, 8, 64, 1024)),
        // the cooperative-row gemv at the four real decode shapes, plus the lane splits
        (
            "coopqkv",
            gemv_coop_bytes(1152, 896, 128, 8, modelfold::simt::Carrier::Q4),
        ),
        (
            "coopo",
            gemv_coop_bytes(896, 896, 128, 8, modelfold::simt::Carrier::Q4),
        ),
        (
            "coopgateup",
            gemv_coop_bytes(9728, 896, 128, 8, modelfold::simt::Carrier::Q4),
        ),
        (
            "coopdown",
            gemv_coop_bytes(896, 4864, 128, 8, modelfold::simt::Carrier::Q4),
        ),
        (
            "coopwide",
            gemv_coop_bytes(896, 896, 128, 2, modelfold::simt::Carrier::Q4),
        ),
        // the subgroup-shuffle path: one row per 32-lane subgroup, no shared tree
        (
            "coopsg",
            gemv_coop_sg_bytes(896, 896, 128, 4, modelfold::simt::Carrier::Q4, 32),
        ),
        (
            "coopsggu",
            gemv_coop_sg_bytes(9728, 896, 256, 8, modelfold::simt::Carrier::Q4, 32),
        ),
        ("nulldispatch", nulldispatch_bytes(64, 0)),
        ("nulldispatchwork", nulldispatch_bytes(64, 1024)),
        // the delta fill behind compact addressing: 2 kv-heads, hd 64, 2048 store, blk 64,
        // a 32-block pool — P >= |kept| is the caller's assert, not the kernel's business
        ("poolfill", pool_fill_bytes(2, 64, 2048, 64, 32, 16)),
        // the device-side allocator: 14 q-heads over 2 kv-heads, 32 blocks of pool,
        // 16 fills max — LocalSize 1, one WG per kv-head, no atomics by construction
        ("poolalloc", pool_alloc_bytes(14, 2, 32, 32, 32, 16, 64)),
        ("silu", silu_mul_bytes(4864, 256, 4864)),
        ("add", add_inplace_bytes(896, 256)),
        ("qknorm", qk_norm_bytes(14, 128, 1e-6, 0)),
        (
            "dp4adyn",
            modelfold::simt::gemv_dp4a_dyn_bytes(896, 896, 256, 8, modelfold::simt::Carrier::Q4),
        ),
        ("rmsfused", rmsnorm_fused_bytes(896, 1e-6)),
        ("rmsfusedq", rmsnorm_fused_q_bytes(896, 1e-6, 2)),
        ("rmsaddqseg", rmsnorm_add_q_seg_bytes(896, 1e-6, 2, 8)),
        ("quantvec", quantize_vec_bytes(896, 2)),
        // fused RMSNorm+quant → DP4A gemv (the co-reduction): plain, split-K, and residual forms
        (
            "dp4anorm_q4",
            modelfold::simt_nn::gemv_dp4a_norm_bytes(
                1152,
                896,
                256,
                1,
                modelfold::simt::Carrier::Q4,
                1e-6,
                None,
            ),
        ),
        (
            "dp4anorm_q4_splitk",
            modelfold::simt_nn::gemv_dp4a_norm_bytes(
                1152,
                896,
                256,
                8,
                modelfold::simt::Carrier::Q4,
                1e-6,
                None,
            ),
        ),
        (
            "dp4anorm_q4_res",
            modelfold::simt_nn::gemv_dp4a_norm_bytes(
                1152,
                896,
                256,
                1,
                modelfold::simt::Carrier::Q4,
                1e-6,
                Some(8),
            ),
        ),
        (
            "dp4anorm_q8",
            modelfold::simt_nn::gemv_dp4a_norm_bytes(
                1152,
                896,
                256,
                1,
                modelfold::simt::Carrier::Q8,
                1e-6,
                None,
            ),
        ),
        (
            "dp4anorm_q2",
            modelfold::simt_nn::gemv_dp4a_norm_bytes(
                1152,
                896,
                256,
                1,
                modelfold::simt::Carrier::Q2,
                1e-6,
                Some(4),
            ),
        ),
        // the same fused-norm gemv, direct (F16) carrier — carrier is the dial, one kernel
        (
            "norm_f16",
            modelfold::simt_nn::gemv_norm_bytes(
                1152,
                896,
                256,
                1,
                modelfold::simt::Carrier::F16,
                1e-6,
                None,
            ),
        ),
        (
            "norm_f16_splitk",
            modelfold::simt_nn::gemv_norm_bytes(
                1152,
                896,
                256,
                8,
                modelfold::simt::Carrier::F16,
                1e-6,
                None,
            ),
        ),
        (
            "norm_f16_res",
            modelfold::simt_nn::gemv_norm_bytes(
                1152,
                896,
                256,
                1,
                modelfold::simt::Carrier::F16,
                1e-6,
                Some(8),
            ),
        ),
        ("siluq", silu_mul_q_bytes(4864, 4864, 2)),
        (
            "embchart",
            embed_chart_bytes(896, 151936, 256, modelfold::simt::Carrier::Q4),
        ),
        ("amaxp", argmax_partial_bytes(151936, 256, 256)),
        ("amaxf", argmax_finish_bytes(256)),
        ("commitadvance", commit_advance_bytes(3)),
    ];
    for (name, b) in mods {
        match spirv_val(&b, name) {
            None => {
                eprintln!("SKIP: spirv-val not installed");
                return;
            }
            Some(ok) => assert!(ok, "{name}: rejected by spirv-val"),
        }
    }
}
