//! Measure the in-command-buffer dispatch + full-barrier floor on this device: N trivial
//! dispatches separated by full compute→compute barriers, timed per submit. This is the
//! `FusionCost.stepLatency` floor of the recorded (non-graphed) path — the number that decides
//! how much fusing glue kernels is worth.
//!
//! Two independent trivial kernels (`add_inplace_bytes`, `commit_advance_bytes`) each get GPU-active
//! time (via timestamps, not wall-clock — wall-clock cannot separate GPU-active time from the
//! CPU-side vkQueueSubmit/vkQueueWaitIdle scheduling bubble) at N = [1,10,50,100,335,700,1000],
//! 335 being the live `DEC_DISPCOUNT`-confirmed per-token dispatch count in `simt_decode`. An
//! ordinary-least-squares fit of `gpu_active(N) = intercept + slope·N` separates the fixed
//! per-submit cost from the real per-dispatch marginal cost — the number a prior planning pass
//! cited as "~1.3µs, sovereign_gpu_stack" without any traceable source. That citation was
//! fabricated; this is the first real measurement of it.

use modelfold::gpu::*;
use modelfold::simt_nn::{add_inplace_bytes, commit_advance_bytes};

/// Ordinary least squares: fit y = a + b·x over the given points.
fn ols(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let (sx, sy) = (xs.iter().sum::<f64>(), ys.iter().sum::<f64>());
    let (sxx, sxy) = (
        xs.iter().map(|x| x * x).sum::<f64>(),
        xs.iter().zip(ys).map(|(x, y)| x * y).sum::<f64>(),
    );
    let b = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    let a = (sy - b * sx) / n;
    (a, b)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(msg) => {
            println!("SKIP: {msg}");
            return;
        }
    };
    if vk.timestamp_valid_bits == 0 {
        println!("SKIP: timestamps unsupported on this compute queue (valid_bits=0)");
        return;
    }
    let ns = [1u32, 10, 50, 100, 335, 700, 1000];
    unsafe {
        let pool = vk.timestamp_pool(2);
        let period = vk.timestamp_period as f64;

        // kernel A: add_inplace_bytes(1024, 256) — real (tiny) elementwise work, 4 WGs.
        let host = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT;
        let (xb, _) = vk.buffer(4096, BUFFER_USAGE_STORAGE, host).unwrap();
        let (yb, _) = vk.buffer(4096, BUFFER_USAGE_STORAGE, host).unwrap();
        let (l_add, d_add) = vk.ssbo_set(&[xb, yb]);
        let p_add = vk.pipeline(&add_inplace_bytes(1024, 256), l_add);

        // kernel B: commit_advance_bytes(0) — the cheapest real dispatch in the codebase: one
        // invocation, 3 loads + 2 stores, no loop, dispatch (1,1,1).
        let (pb, _) = vk.buffer(16, BUFFER_USAGE_STORAGE, host).unwrap();
        let (tb, _) = vk.buffer(16, BUFFER_USAGE_STORAGE, host).unwrap();
        let (l_ca, d_ca) = vk.ssbo_set(&[pb, tb]);
        let p_ca = vk.pipeline(&commit_advance_bytes(0), l_ca);

        let mut fits: Vec<(&str, f64, f64)> = Vec::new();
        for (label, pipe, layout, dset, groups) in [
            ("add_inplace(1024,256)", p_add, l_add, d_add, (4u32, 1u32)),
            ("commit_advance(0)", p_ca, l_ca, d_ca, (1u32, 1u32)),
        ] {
            println!("-- {label} --");
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for &n in &ns {
                let cb = vk.command_buffer();
                vk.begin(cb);
                vk.cmd_write_timestamp(cb, &pool, STAGE_ALL_COMMANDS, 0);
                for _ in 0..n {
                    (vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, pipe);
                    (vk.bind_sets)(
                        cb,
                        PIPELINE_BIND_POINT_COMPUTE,
                        layout,
                        0,
                        1,
                        &dset,
                        0,
                        std::ptr::null(),
                    );
                    (vk.dispatch)(cb, groups.0, groups.1, 1);
                    vk.barrier(
                        cb,
                        STAGE_COMPUTE,
                        STAGE_COMPUTE,
                        ACCESS_SHADER_WRITE,
                        ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
                    );
                }
                vk.cmd_write_timestamp(cb, &pool, STAGE_ALL_COMMANDS, 1);
                check((vk.end_cb)(cb), "end");

                let warm = std::time::Instant::now();
                while warm.elapsed().as_millis() < 300 {
                    vk.submit_wait(cb);
                }
                let (mut wall, mut gpu) = (Vec::new(), Vec::new());
                for _ in 0..5 {
                    vk.reset_timestamps_host(&pool);
                    let t0 = std::time::Instant::now();
                    vk.submit_wait(cb);
                    wall.push(t0.elapsed().as_secs_f64() * 1e6);
                    let ts = vk.read_timestamps(&pool);
                    gpu.push(ts[1].wrapping_sub(ts[0]) as f64 * period / 1000.0);
                }
                let (wmed, gmed) = (median(&mut wall), median(&mut gpu));
                println!(
                    "{n:>4} dispatches+barriers: wall {wmed:>9.1} µs/submit  gpu-active {gmed:>9.1} µs/submit  ({:.3} µs/dispatch gpu)",
                    gmed / n as f64
                );
                xs.push(n as f64);
                ys.push(gmed);
            }
            let (intercept, slope) = ols(&xs, &ys);
            println!("  fit: gpu_active(N) = {intercept:.2} + {slope:.4}·N  (intercept=per-submit µs, slope=per-dispatch µs)");
            fits.push((label, intercept, slope));
        }
        println!("== summary ==");
        for (label, a, b) in &fits {
            println!("{label}: intercept={a:.2} µs/submit, slope={b:.4} µs/dispatch");
        }
    }
}
