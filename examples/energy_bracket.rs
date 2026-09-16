//! Non-vacuous energy measurement: bracket any command with the NVML TOTAL-ENERGY counter
//! (`nvmlDeviceGetTotalEnergyConsumption`, monotonic mJ — NOT power sampling, which idle-contaminates).
//! Prints the mJ consumed over the child's lifetime + wall seconds. Pair with the DIFFERENCE METHOD
//! (run at N and 2N tokens; `(E_2N − E_N)/N` cancels model load, warmup, and fixed overhead) to get a
//! clean per-token energy that is apples-to-apples between OUR decode and llama.cpp.
//!   cargo run --release --example energy_bracket -- <cmd> [args...]
use modelfold::gpu::*;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: energy_bracket <cmd> [args...]");
        std::process::exit(2);
    }
    let nv = unsafe { nvml::Nvml::load() };
    let Some(n) = &nv else {
        eprintln!("ENERGY_BRACKET: NVML unavailable — cannot measure");
        std::process::exit(3);
    };
    // settle the driver so the first counter read is stable
    std::thread::sleep(std::time::Duration::from_millis(300));
    let e0 = unsafe { n.energy_mj() };
    let t0 = std::time::Instant::now();
    let status = std::process::Command::new(&args[0])
        .args(&args[1..])
        .status()
        .unwrap_or_else(|e| {
            eprintln!("ENERGY_BRACKET: failed to spawn {}: {e}", args[0]);
            std::process::exit(4);
        });
    let dt = t0.elapsed().as_secs_f64();
    let e1 = unsafe { n.energy_mj() };
    match (e0, e1) {
        (Some(a), Some(b)) if b >= a => {
            let mj = b - a;
            println!(
                "ENERGY_BRACKET mJ={mj} s={dt:.3} avgW={:.1} exit={}",
                mj as f64 / 1000.0 / dt,
                status.code().unwrap_or(-1)
            );
        }
        _ => println!("ENERGY_BRACKET: NVML energy read failed (counter unsupported?)"),
    }
}
