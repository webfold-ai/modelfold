//! Descend below SPIR-V: dump the driver's own compiled form of our GEMV kernels and its
//! per-executable statistics (registers, occupancy, spills). This is the floor Vulkan exposes —
//! `VK_KHR_pipeline_executable_properties` (no vendor signature needed) — the ~15-op issue-bound
//! diagnosis verified at the metal, in the orders the hardware actually runs.
//!
//! Touch-first: NVIDIA may hand back text (SASS-shaped) or raw bytes. We print the stats always,
//! the IR text when it's text, and the first bytes + a saved .bin when it isn't (to disassemble
//! with nvdisasm, or decode ourselves). Honest skip when the extension/loader is absent.

use modelfold::gpu::*;
use modelfold::simt::{gemv_bytes, gemv_dp4a_bytes, Carrier};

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
    if !vk.has_exec {
        println!("SKIP: VK_KHR_pipeline_executable_properties absent");
        return;
    }
    // one representative shape; build one pipeline per carrier and read its compiled form
    let (m, k) = (8192u32, 8192u32);
    let x = 0u32; // dummy binding target sizes don't matter for compilation
    let _ = x;
    // the four float carriers, plus the integer-dot (DP4A) chart fold — the agnostic driver
    // readout (register count / binary size via VK_KHR_pipeline_executable_properties, no vendor
    // tools). The DP4A pipeline should carry fewer inner-loop instructions: the float tax
    // (I2F+FFMA per code) collapsed to one OpSUDot per 4 codes (SASS `IDP.4A.S8.U8`, confirmed
    // by scripts/dp4a_sass.sh). Energy floor is transport, not arithmetic.
    // the four float carriers, then the integer-dot (DP4A) chart fold at each width q8/q4/q2 — the
    // byte lever descending 8→4→2 bits, one OpSUDot per 4 codes and (Q4/Q2) the mask-split phases.
    let entries: [(&str, Carrier, bool); 7] = [
        ("f32", Carrier::F32, false),
        ("f16", Carrier::F16, false),
        ("q8", Carrier::Q8, false),
        ("q4", Carrier::Q4, false),
        ("q8dp4a", Carrier::Q8, true),
        ("q4dp4a", Carrier::Q4, true),
        ("q2dp4a", Carrier::Q2, true),
    ];
    for (idx, &(nm, carrier, is_dp4a)) in entries.iter().enumerate() {
        let names = entries.map(|e| e.0);
        let nbind = if is_dp4a || carrier.is_chart() { 5 } else { 3 };
        let dummy: Vec<Handle> = (0..nbind)
            .map(|_| {
                vk.buffer(1024, BUFFER_USAGE_STORAGE, MEMORY_DEVICE_LOCAL)
                    .unwrap()
                    .0
            })
            .collect();
        let (layout, _dset) = vk.ssbo_set(&dummy);
        let bytes = if is_dp4a {
            gemv_dp4a_bytes(m, k, 256, 1, carrier)
        } else {
            gemv_bytes(m, k, 256, 1, carrier)
        };
        let pipe = vk.pipeline(&bytes, layout);

        println!("\n════════ carrier {} ════════", nm);
        let stats = vk.stats(pipe);
        if stats.is_empty() {
            println!("  (no statistics exposed)");
        }
        for s in &stats {
            println!("  stat: {:<32} {}", s.name, s.value);
        }
        let irs = vk.disasm(pipe);
        for (name, is_text, data) in &irs {
            println!(
                "  ── IR '{name}' ({} bytes, {}) ──",
                data.len(),
                if *is_text { "text" } else { "binary" }
            );
            if *is_text {
                let text = String::from_utf8_lossy(data);
                let lines: Vec<&str> = text.lines().collect();
                // count real instruction lines (a crude proxy for the issue-op count)
                let insn = lines
                    .iter()
                    .filter(|l| l.contains('\t') || l.trim_start().starts_with('/'))
                    .count();
                println!("     ({} lines, ~{insn} instruction lines)", lines.len());
                for l in lines.iter().take(60) {
                    println!("     {l}");
                }
                if lines.len() > 60 {
                    println!("     … ({} more lines)", lines.len() - 60);
                }
                let path = format!("/tmp/simt_{}_{name}.txt", names[idx]);
                std::fs::write(&path, data).ok();
                println!("     full text → {path}");
            } else {
                let path = format!("/tmp/simt_{}_{}.bin", names[idx], name.replace('/', "_"));
                std::fs::write(&path, data).ok();
                let head: Vec<String> = data.iter().take(32).map(|b| format!("{b:02x}")).collect();
                println!("     head: {}", head.join(" "));
                println!("     raw → {path}  (nvdisasm -b SM120 or decode)");
            }
        }
    }

    // ── The SASS door: NVIDIA embeds its compiled kernels in the pipeline-cache blob. The layers
    //    (decoded 2026-07-06): Vulkan cache header → N zstd frames (one per pipeline) → each an
    //    `NVDANVVM` container holding `NVuc` (the microcode: NVVM-GLV IR text + the 128-bit
    //    Blackwell SASS stream). We characterize the container here; per-opcode NVuc disassembly
    //    is the undocumented-encoding decode frontier (named, not done inline). Real *named* SASS
    //    of the identical arithmetic is the nvcc→cuobjdump cross-check in scripts/q4_sass.sh. ──
    let blob = vk.cache_data();
    std::fs::write("/tmp/simt_pcache.bin", &blob).ok();
    println!(
        "\n════════ pipeline-cache blob: {} bytes → /tmp/simt_pcache.bin ════════",
        blob.len()
    );
    if blob.len() >= 32 {
        let vendor = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]);
        let device = u32::from_le_bytes([blob[12], blob[13], blob[14], blob[15]]);
        println!("vulkan cache header: vendorID {vendor:#06x} deviceID {device:#06x}");
    }
    let find = |m: &[u8]| {
        (0..blob.len().saturating_sub(m.len()))
            .filter(|&i| &blob[i..i + m.len()] == m)
            .count()
    };
    let zstd = find(&[0x28, 0xb5, 0x2f, 0xfd]);
    let elf = find(&[0x7f, b'E', b'L', b'F']);
    println!("container layers: {zstd} zstd frames (one per pipeline), {elf} plain-ELF cubins");
    if zstd > 0 && elf == 0 {
        println!("  → cubins are zstd-compressed NVDANVVM/NVuc microcode (not plain ELF);");
        println!(
            "    the 128-bit SM120 SASS stream lives inside each NVuc. Per-opcode decode is the"
        );
        println!("    next arc; the driver STATISTICS above (register count, binary size) are the");
        println!(
            "    cited high-level readout, cross-checked by scripts/q4_sass.sh (nvcc→cuobjdump)."
        );
    }
}
