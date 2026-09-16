//! **What does one host round-trip cost? — the tax a disk stager would pay per attention layer.**
//!
//! A disk-backed KV cannot be a mapping (this driver pins imported memory, `host_ptr_probe`), so it
//! has to STAGE: `pread` the missing blocks into a pinned window. But the fill list is computed ON
//! THE DEVICE by `pool_alloc`, so the host cannot know what to read without reading it back — and a
//! readback splits the per-token command buffer at every attention layer.
//!
//! That split, not the disk bandwidth, is the unmeasured risk in the design. `disk_kv_bench` already
//! showed the I/O is fine (150.8 MB/step at 5.38 GB/s warm = 28 ms, and ~10 ms with the pool's
//! measured 63.5 % carryover). This measures the other half.
//!
//! **What it reports.** The cost of `submit + wait` for a command buffer that does essentially
//! nothing — i.e. the pure round-trip, with no work to hide it. Multiplied by the attention-layer
//! count that is the per-token tax, and it is quoted against the 27B's measured 19 829 µs token so
//! the answer is a percentage rather than a number needing interpretation.
//!
//! Command buffers are allocated and recorded UP FRONT: `Vk::command_buffer` creates a fresh pool
//! per call, so allocating inside the timed loop would measure the allocator instead.
//!
//!     cargo run -p modelfold --release --features gpu --example submit_latency -- [n]
use modelfold::gpu::vulkan::Vk;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let vk = match unsafe { Vk::load() } {
        Ok(v) => v,
        Err(e) => {
            eprintln!("no Vulkan device: {e}");
            std::process::exit(2);
        }
    };

    // Pre-allocate and pre-record. Each `command_buffer()` builds its own pool, which is why this
    // is outside the loop and why the count is modest.
    let cbs: Vec<_> = (0..n)
        .map(|_| unsafe {
            let cb = vk.command_buffer();
            vk.begin(cb);
            // one global barrier so the buffer is not literally empty — the same barrier the decode
            // puts between dispatches, so this is a floor and not a fiction
            vk.barrier(
                cb,
                modelfold::gpu::vulkan::STAGE_COMPUTE,
                modelfold::gpu::vulkan::STAGE_COMPUTE,
                modelfold::gpu::vulkan::ACCESS_SHADER_WRITE,
                modelfold::gpu::vulkan::ACCESS_SHADER_READ,
            );
            (vk.end_cb)(cb);
            cb
        })
        .collect();

    let warm = (n / 10).max(1);
    for &cb in cbs.iter().take(warm) {
        unsafe { vk.submit_wait(cb) };
    }
    let t0 = std::time::Instant::now();
    for &cb in cbs.iter().skip(warm) {
        unsafe { vk.submit_wait(cb) };
    }
    let dt = t0.elapsed().as_secs_f64();
    let per = dt / (n - warm) as f64 * 1e6;

    println!(
        "submit + vkQueueWaitIdle round trip: {per:.2} µs  ({} samples)",
        n - warm
    );
    println!();
    // The two shapes that matter, quoted against measured tokens rather than left as a raw number.
    for (label, layers, token_us) in [
        (
            "Qwen3.8-27B (16 attention layers, 19 829 µs/token)",
            16.0,
            19829.0,
        ),
        (
            "Qwen3.5-0.8B (6 attention layers, 2 766 µs/token)",
            6.0,
            2766.0,
        ),
    ] {
        let tax = per * layers;
        println!(
            "  {label}\n    one readback per attention layer = {tax:.0} µs/token = {:.1}% of the token",
            100.0 * tax / token_us
        );
    }
    println!();
    println!(
        "READING: this is `vkQueueWaitIdle`, a FULL queue drain — the heaviest sync available and\n\
         what `submit_wait` does today. A fence, or a readback overlapped with the next layer's\n\
         compute, is strictly cheaper; this is the pessimistic bound on splitting the token."
    );
}
