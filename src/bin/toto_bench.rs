//! `toto_bench` — kernel and per-token cost measurements for the native Toto forward pass.
//!
//! ```text
//! toto_bench [--weights DIR] [--format f32|bf16|i8] [--threads N]
//! ```
//! Reports: GEMM GFLOP/s for the model's real matrix shapes, prefill ms/token (ett1-like group: 7 variates x 4096 points)
//! and decode ms/token (256 chains, one autoregressive step, prefill subtracted).

use modelfold::cast::toto::{Group, Linear, Toto, WeightFormat};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut weights = "/home/user/mf-toto-w/open-base".to_string();
    let mut fmt = WeightFormat::F32;
    let mut threads = 2usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                i += 1;
                weights = args[i].clone();
            }
            "--format" => {
                i += 1;
                fmt = WeightFormat::parse(&args[i]).expect("format");
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            o => panic!("unknown arg {o}"),
        }
        i += 1;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .unwrap();
    println!("threads={threads} format={fmt:?}");
    for (name, m, k, n) in [
        ("qkv  (768->2304)", 448usize, 768usize, 2304usize),
        ("w12  (768->6144)", 448, 768, 6144),
        ("w3   (3072->768)", 448, 3072, 768),
        ("unembed (768->49152) m=256", 256, 768, 49152),
        ("w12 m=1", 1, 768, 6144),
    ] {
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 7919 % 211) as f32 - 105.0) / 400.0)
            .collect();
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 104729 % 197) as f32 - 98.0) / 100.0)
            .collect();
        let lin = Linear::pack(&w, None, n, k, fmt).unwrap();
        let mut out = vec![0f32; m * n];
        lin.apply(&a, m, n, &mut out);
        let reps = ((2e10 / (2.0 * (m * k * n) as f64)).ceil() as usize).clamp(1, 50);
        let t = Instant::now();
        for _ in 0..reps {
            lin.apply(&a, m, n, &mut out);
        }
        let s = t.elapsed().as_secs_f64() / reps as f64;
        println!(
            "gemm {name:<28} {:>8.1} GFLOP/s  ({:.2} ms)",
            2.0 * (m * k * n) as f64 / s / 1e9,
            s * 1e3
        );
    }
    let model = Toto::load(&weights, fmt).expect("load");
    let (v, t) = (7usize, 4096usize);
    let data: Vec<f32> = (0..v * t)
        .map(|i| {
            ((i % t) as f32 * 0.05).sin() * 3.0 + (i / t) as f32 + ((i * 31 % 17) as f32) * 0.05
        })
        .collect();
    let g = Group {
        v,
        t,
        data,
        valid: None,
    };
    let gs = vec![g.clone(), g.clone()];
    let _ = model.forecast_mean(&gs[..1], 8); // warm
    let t0 = Instant::now();
    let _ = model.forecast_mean(&gs, 8);
    let s = t0.elapsed().as_secs_f64();
    let ntok = (2 * v * t / 64) as f64;
    println!(
        "prefill: {:.1} ms/token  ({:.2} s for {} tokens; includes heads for 8 steps)",
        1e3 * s / ntok,
        s,
        ntok
    );
    // decode: horizon 128 -> one decode step with 256 chains
    let t1 = Instant::now();
    let _ = model.forecast_samples(&gs[..1], 64, 256, &[1]);
    let s64 = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let _ = model.forecast_samples(&gs[..1], 128, 256, &[1]);
    let s128 = t2.elapsed().as_secs_f64();
    let dtok = (256 * v) as f64;
    println!("decode: {:.2} ms/token  (one step, {} tokens = 256 chains x {} variates: {:.2} s; step-0 only {:.2} s)", 1e3 * (s128 - s64) / dtok, dtok, v, s128 - s64, s64);
}
