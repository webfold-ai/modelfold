//! `kronos_bench` — latency / memory of the native Kronos forecast and the GEMM kernel under it.
//!
//! ```text
//! kronos_bench [--threads N] [--format f32|bf16|i8] [--reps 3] [--model DIR] [--tok DIR] [--csv CSV] [--gemm]
//! ```
//! For (ctx, H) in {512, 256} x {30, 8} runs the 4 pinned protocol-M windows one at a time (`forecast` with a single
//! item: the per-forecast latency a caller sees) `reps` times after one warm-up pass and prints mean ms per forecast;
//! then the same windows as one batch of 4. Ends with the process's peak resident set (`VmHWM`).

use modelfold::cast::kronos::{load_kline_csv, Cfg, Input, Kronos, Linear, WeightFormat, NF, NS};
use std::time::Instant;

fn vmhwm_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find(|l| l.starts_with("VmHWM")).and_then(|l| {
                l.split_whitespace()
                    .nth(1)
                    .and_then(|v| v.parse::<f64>().ok())
            })
        })
        .map_or(f64::NAN, |kb| kb / 1024.0)
}

fn vmrss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find(|l| l.starts_with("VmRSS")).and_then(|l| {
                l.split_whitespace()
                    .nth(1)
                    .and_then(|v| v.parse::<f64>().ok())
            })
        })
        .map_or(f64::NAN, |kb| kb / 1024.0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mut threads, mut fmt, mut reps, mut gemm, mut ops) =
        (2usize, WeightFormat::F32, 3usize, false, false);
    let mut csv = "/home/user/shiyu-coder/kronos/tests/data/regression_input.csv".to_string();
    let (mut model, mut tok) = (
        "/home/user/kronos_w/Kronos-small".to_string(),
        "/home/user/kronos_w/Kronos-Tokenizer-base".to_string(),
    );
    let mut only = String::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                threads = args[i].parse().expect("threads");
            }
            "--format" => {
                i += 1;
                fmt = WeightFormat::parse(&args[i]).expect("format");
            }
            "--reps" => {
                i += 1;
                reps = args[i].parse().expect("reps");
            }
            "--csv" => {
                i += 1;
                csv = args[i].clone();
            }
            "--model" => {
                i += 1;
                model = args[i].clone();
            }
            "--tok" => {
                i += 1;
                tok = args[i].clone();
            }
            "--only" => {
                i += 1;
                only = args[i].clone();
            }
            "--gemm" => gemm = true,
            "--ops" => ops = true,
            o => panic!("unknown arg {o}"),
        }
        i += 1;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .expect("pool");
    println!(
        "threads={threads} format={fmt:?} (build: avx2={} avx512f={} fma={})",
        cfg!(target_feature = "avx2"),
        cfg!(target_feature = "avx512f"),
        cfg!(target_feature = "fma")
    );
    if gemm {
        let mut s = 1u64;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        for (n_out, n_in) in [
            (1536usize, 512usize),
            (512, 512),
            (2048, 512),
            (512, 1024),
            (1024, 512),
        ] {
            let w: Vec<f32> = (0..n_out * n_in).map(|_| rnd()).collect();
            let lin = Linear::pack(&w, n_out, n_in, None, fmt);
            for m in [1usize, 64, 512] {
                let a: Vec<f32> = (0..m * n_in).map(|_| rnd()).collect();
                let mut out = vec![0f32; m * n_out];
                lin.apply(&a, m, &mut out);
                let n = if m == 1 { 200 } else { 10 };
                let t = Instant::now();
                for _ in 0..n {
                    lin.apply(&a, m, &mut out);
                }
                let sec = t.elapsed().as_secs_f64() / n as f64;
                println!(
                    "gemm {n_in}->{n_out} m={m:<4} {:8.3} ms {:7.1} GFLOP/s ({:.1}/thread)",
                    sec * 1e3,
                    2.0 * (m * n_in * n_out) as f64 / sec / 1e9,
                    2.0 * (m * n_in * n_out) as f64 / sec / 1e9 / threads as f64
                );
            }
        }
    }
    let t0 = Instant::now();
    let rss0 = vmrss_mb();
    let k = Kronos::load(&model, &tok, fmt).expect("load");
    println!(
        "load: {:.2}s, weights {} MB, RSS before {:.0} MB -> after {:.0} MB",
        t0.elapsed().as_secs_f64(),
        k.weight_bytes() >> 20,
        rss0,
        vmrss_mb()
    );
    if ops {
        let _ = k.profile_window(512);
        let (p, tot) = k.profile_window(512);
        let names = [
            "rmsnorm",
            "qkv gemm",
            "rope",
            "attention",
            "out gemm",
            "resid+rmsnorm",
            "w13 gemm",
            "silu*mul",
            "w2 gemm+resid",
        ];
        println!(
            "one full 512-row window forward (embed + 8 blocks): {:.1} ms total",
            tot * 1e3
        );
        for (n, v) in names.iter().zip(p) {
            println!("  {n:<14} {:7.1} ms  {:4.1}%", v * 1e3, 100.0 * v / tot);
        }
    }
    let d = load_kline_csv(&csv).expect("csv");
    let cfg = Cfg::default();
    println!("| ctx | H | first call ms | mean ms/forecast (single) | min | max | ms/forecast (batch of 4) |");
    println!("|---|---|---|---|---|---|---|");
    for (ctx, h, idx) in [
        (512usize, 30usize, [1402usize, 1717, 1772, 2155]),
        (256, 30, [366, 484, 493, 1835]),
        (512, 8, [1402, 1717, 1772, 2155]),
        (256, 8, [366, 484, 493, 1835]),
    ] {
        if !only.is_empty() && only != format!("{ctx}x{h}") {
            continue;
        }
        let inputs: Vec<Input> = idx
            .iter()
            .map(|&o| Input {
                x: &d.x[(o - ctx) * NF..o * NF],
                stamp: &d.stamp[(o - ctx) * NS..(o + h) * NS],
                key: 0,
            })
            .collect();
        let t = Instant::now();
        let _ = k.forecast(&inputs[..1], h, &cfg);
        let first = t.elapsed().as_secs_f64() * 1e3;
        let mut per: Vec<f64> = Vec::new();
        for _ in 0..reps {
            for inp in &inputs {
                let t = Instant::now();
                let _ = k.forecast(std::slice::from_ref(inp), h, &cfg);
                per.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let t = Instant::now();
        for _ in 0..reps {
            let _ = k.forecast(&inputs, h, &cfg);
        }
        let batch = t.elapsed().as_secs_f64() * 1e3 / (reps * inputs.len()) as f64;
        let mean = per.iter().sum::<f64>() / per.len() as f64;
        println!(
            "| {ctx} | {h} | {first:.0} | {mean:.0} | {:.0} | {:.0} | {batch:.0} |",
            per.iter().cloned().fold(f64::MAX, f64::min),
            per.iter().cloned().fold(0f64, f64::max)
        );
    }
    println!("peak RSS (VmHWM): {:.0} MB", vmhwm_mb());
}
