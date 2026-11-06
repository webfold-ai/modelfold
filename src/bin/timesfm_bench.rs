//! `timesfm_bench` — per-token cost of the native TimesFM-2.5 forward pass and the GEMM kernel under it.
//!
//! ```text
//! timesfm_bench [--threads N] [--format f32|bf16|i8] [--ctx 1024] [--series 16] [--reps 3] [--weights PATH]
//! ```
//! Prints (1) GEMM GFLOP/s for the model's dominant shapes (`m` tokens x 1280 -> 3840 / 1280), (2) a full
//! `forecast` over synthetic series: ms per token (token = one 32-point patch through all 20 blocks, flip lanes
//! counted), effective GFLOP/s (2 x 197M MACs per token) and ms per forecast.

use modelfold::cast::timesfm::{ForecastCfg, Linear, TimesFm, WeightFormat};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mut threads, mut fmt, mut ctx, mut series, mut reps) =
        (2usize, WeightFormat::F32, 1024usize, 16usize, 3usize);
    let mut weights = String::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            "--format" => {
                i += 1;
                fmt = WeightFormat::parse(&args[i]).expect("format");
            }
            "--ctx" => {
                i += 1;
                ctx = args[i].parse().unwrap();
            }
            "--series" => {
                i += 1;
                series = args[i].parse().unwrap();
            }
            "--reps" => {
                i += 1;
                reps = args[i].parse().unwrap();
            }
            "--weights" => {
                i += 1;
                weights = args[i].clone();
            }
            o => panic!("unknown arg {o}"),
        }
        i += 1;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .unwrap();
    println!(
        "threads={threads} format={fmt:?} (build: avx2={} avx512f={} fma={})",
        cfg!(target_feature = "avx2"),
        cfg!(target_feature = "avx512f"),
        cfg!(target_feature = "fma")
    );

    // GEMM micro-benchmark on random weights
    let mut s = 1u64;
    let mut rnd = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    for (n_out, n_in) in [(3840usize, 1280usize), (1280, 1280)] {
        let w: Vec<f32> = (0..n_out * n_in).map(|_| rnd()).collect();
        let lin = Linear::pack(&w, n_out, n_in, fmt);
        for m in [32usize, 64, 256, 1024] {
            let a: Vec<f32> = (0..m * n_in).map(|_| rnd()).collect();
            let mut out = vec![0f32; m * n_out];
            lin.apply(&a, m, n_out, &mut out);
            let t = Instant::now();
            let n = 5;
            for _ in 0..n {
                lin.apply(&a, m, n_out, &mut out);
            }
            let sec = t.elapsed().as_secs_f64() / n as f64;
            println!(
                "gemm {n_in}->{n_out} m={m:<5} {:8.2} ms  {:7.1} GFLOP/s  ({:.1} per thread)",
                sec * 1e3,
                2.0 * (m * n_in * n_out) as f64 / sec / 1e9,
                2.0 * (m * n_in * n_out) as f64 / sec / 1e9 / threads as f64
            );
        }
    }

    // whole model
    if weights.is_empty() {
        let base = format!(
            "{}/.cache/huggingface/hub/models--google--timesfm-2.5-200m-pytorch/snapshots",
            std::env::var("HOME").unwrap_or_default()
        );
        weights = std::fs::read_dir(&base)
            .expect("hf cache")
            .next()
            .unwrap()
            .unwrap()
            .path()
            .join("model.safetensors")
            .to_string_lossy()
            .into_owned();
    }
    let model = TimesFm::try_load(&weights, fmt).expect("load");
    let data: Vec<Vec<f32>> = (0..series)
        .map(|k| {
            (0..ctx)
                .map(|t| {
                    50.0 + (k as f32)
                        + 10.0 * (t as f32 * 0.26).sin()
                        + ((t * 7919 + k * 31) % 13) as f32 * 0.1
                })
                .collect()
        })
        .collect();
    let refs: Vec<&[f32]> = data.iter().map(|d| d.as_slice()).collect();
    let cfg = ForecastCfg {
        ctx,
        ..Default::default()
    };
    let _ = model.forecast(&refs[..2.min(series)], 48, &cfg);
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        let _ = model.forecast(&refs, 48, &cfg);
        best = best.min(t.elapsed().as_secs_f64());
    }
    let tokens = series * 2 * (ctx / 32);
    let flop = tokens as f64 * 2.0 * 197e6;
    println!("forecast ctx={ctx} series={series} (flip lanes): {:.1} ms/forecast, {:.3} ms/token ({} tokens), ~{:.1} GFLOP/s effective (blocks only)", best * 1e3 / series as f64, best * 1e3 / tokens as f64, tokens, flop / best / 1e9);
}
