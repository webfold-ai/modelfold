//! Timestamp-query sanity probe: host-reset the pool, bracket a real compute workload (2000
//! dispatches) with two ALL_COMMANDS timestamps, read back GPU-active µs vs wall µs. Validates the
//! timestamp path used by simt_decode's DEC_TSGPU mode.

use modelfold::gpu::*;
use modelfold::simt_nn::add_inplace_bytes;

fn main() {
    let vk = match unsafe { Vk::load() } {
        Ok(v) => v,
        Err(m) => {
            println!("SKIP: {m}");
            return;
        }
    };
    println!(
        "device: {} · timestamp_period={} ns/tick · valid_bits={}",
        vk.device_name, vk.timestamp_period, vk.timestamp_valid_bits
    );
    if vk.timestamp_valid_bits == 0 {
        println!("timestamps unsupported on this queue");
        return;
    }
    unsafe {
        let pool = vk.timestamp_pool(2);
        let host = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT;
        let (xb, _) = vk.buffer(4096, BUFFER_USAGE_STORAGE, host).unwrap();
        let (yb, _) = vk.buffer(4096, BUFFER_USAGE_STORAGE, host).unwrap();
        let (layout, dset) = vk.ssbo_set(&[xb, yb]);
        let pipe = vk.pipeline(&add_inplace_bytes(1024, 256), layout);

        let cb = vk.command_buffer();
        vk.begin(cb);
        vk.cmd_write_timestamp(cb, &pool, STAGE_ALL_COMMANDS, 0);
        for _ in 0..2000 {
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
            (vk.dispatch)(cb, 4, 1, 1);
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

        for _ in 0..3 {
            vk.reset_timestamps_host(&pool); // host reset before each submit
            let t0 = std::time::Instant::now();
            vk.submit_wait(cb);
            let wall = t0.elapsed().as_secs_f64() * 1e6;
            let ts = vk.read_timestamps(&pool);
            println!(
                "ts={ts:?}  →  {:.1} µs GPU-active  (wall {:.1} µs)",
                ts[1].wrapping_sub(ts[0]) as f64 * vk.timestamp_period as f64 / 1000.0,
                wall
            );
        }
    }
}
