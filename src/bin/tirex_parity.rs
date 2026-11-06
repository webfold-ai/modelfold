//! `tirex_parity` — compare the native TiRex forward pass with tensors dumped from the PyTorch reference
//! (`tirex-ts` 1.4.2, torch backend, CPU; `ref_dump.py` -> `parity_ref.safetensors`).
//!
//! ```text
//! tirex_parity --ref parity_ref.safetensors [--weights PATH] [--format f32|bf16|i8] [--threads N] [--prec both|bf16ref|f32]
//! ```
//!
//! Two references are in the dump: `bf16` (the library as shipped: its torch sLSTM cell rounds inputs, recurrent kernel
//! and every state to bfloat16 each step) and `f32` (the same code with the cell kept in fp32). They are compared with
//! the Rust model in `Prec::Bf16Ref` and `Prec::F32` respectively.
//!
//! `rel` is `max|d| / max|ref|` (scale-relative); `relel` is the largest element-wise `|d| / max(|ref|, 1e-3 max|ref|)`.
//! Stage inputs are the reference's own tokens, so stage errors do not accumulate from earlier stages; the forecast rows
//! run the whole Rust pipeline (scaler included) on the raw series.

use modelfold::cast::tirex::{
    cell_step, ForecastCfg, Linear, Prec, Tirex, WeightFormat, D, NB, NQ, NT, P,
};
use modelfold::data::safetensors::Checkpoint;

fn diff(got: &[f32], want: &[f32]) -> (f64, f64, f64, f64) {
    assert_eq!(
        got.len(),
        want.len(),
        "length mismatch {} vs {}",
        got.len(),
        want.len()
    );
    let mx = want.iter().fold(0f64, |a, &v| a.max(f64::from(v).abs()));
    let (mut ma, mut me, mut sum) = (0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let d = (f64::from(*g) - f64::from(*w)).abs();
        ma = ma.max(d);
        sum += d;
        me = me.max(d / f64::from(*w).abs().max(1e-3 * mx));
    }
    (ma, ma / mx.max(1e-30), me, sum / got.len().max(1) as f64)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut refp = "/home/user/tirex_work/parity_ref.safetensors".to_string();
    let mut weights = "/home/user/tirex_work/tirex.safetensors".to_string();
    let mut fmt = WeightFormat::F32;
    let mut threads = 2usize;
    let mut which = "both".to_string();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ref" => {
                i += 1;
                refp = args[i].clone();
            }
            "--weights" => {
                i += 1;
                weights = args[i].clone();
            }
            "--format" => {
                i += 1;
                fmt = WeightFormat::parse(&args[i]).expect("format f32|bf16|i8");
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            "--prec" => {
                i += 1;
                which = args[i].clone();
            }
            "--bench" => {}
            o => panic!("unknown arg {o}"),
        }
        i += 1;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .unwrap();
    if args.iter().any(|a| a == "--bench") {
        bench(&weights, fmt);
        return;
    }
    let ck = Checkpoint::open(&refp).expect("open ref");
    let get = |n: &str| ck.tensor(n).unwrap_or_else(|e| panic!("{n}: {e}")).values;

    println!(
        "{:<44} {:>11} {:>11} {:>11} {:>11}",
        "stage", "max_abs", "rel(scale)", "max_relel", "mean_abs"
    );
    let row = |name: &str, got: &[f32], want: &[f32]| {
        let (a, r, e, m) = diff(got, want);
        println!("{name:<44} {a:>11.3e} {r:>11.3e} {e:>11.3e} {m:>11.3e}");
    };
    // (case, series count, horizon, rollout)
    let cases: [(&str, usize, usize, usize); 4] = [
        ("A", 3, 12, 1),
        ("B", 2, 48, 1),
        ("C", 2, 100, 1),
        ("D", 2, 100, 4),
    ];
    for (pname, prec) in [("bf16", Prec::Bf16Ref), ("f32", Prec::F32)] {
        if which != "both"
            && !(which == "bf16ref" && pname == "bf16")
            && !(which == "f32" && pname == "f32")
        {
            continue;
        }
        println!("\n=== Rust {prec:?} ({fmt:?} weights) vs PyTorch `{pname}` reference ===");
        let t0 = std::time::Instant::now();
        let model = Tirex::load(&weights, fmt, prec).expect("load");
        eprintln!(
            "loaded in {:.2}s ({} MB)",
            t0.elapsed().as_secs_f64(),
            model.weight_bytes() >> 20
        );
        for (case, nser, horizon, rollout) in cases {
            let series: Vec<Vec<f32>> = (0..nser).map(|b| get(&format!("{case}.in{b}"))).collect();
            if rollout == 1 {
                let toks = get(&format!("{case}.{pname}.tokens"));
                let loc = get(&format!("{case}.{pname}.loc"));
                let scale = get(&format!("{case}.{pname}.scale"));
                let embed = get(&format!("{case}.{pname}.embed"));
                let layers = get(&format!("{case}.{pname}.layers"));
                let head = get(&format!("{case}.{pname}.head"));
                for b in 0..nser {
                    let pre = format!("{case}.b{b}");
                    let (mytok, myloc, myscale) = Tirex::debug_tokens(&series[b]);
                    row(
                        &format!("{pre} tokens (scaler+patch+mask)"),
                        &mytok,
                        &toks[b * NT * 2 * P..(b + 1) * NT * 2 * P],
                    );
                    row(
                        &format!("{pre} loc,scale"),
                        &[myloc, myscale],
                        &[loc[b], scale[b]],
                    );
                    let tr =
                        model.debug_forward_tokens(&toks[b * NT * 2 * P..(b + 1) * NT * 2 * P]);
                    row(
                        &format!("{pre} embed"),
                        &tr.embed,
                        &embed[b * NT * D..(b + 1) * NT * D],
                    );
                    for k in [0usize, 2, 5, NB - 1] {
                        let base = (b * NB + k) * NT * D;
                        row(
                            &format!("{pre} block{k} out"),
                            &tr.layers[k],
                            &layers[base..base + NT * D],
                        );
                    }
                    row(
                        &format!("{pre} head (all 64 tokens)"),
                        &tr.head,
                        &head[b * NT * NQ * P..(b + 1) * NT * NQ * P],
                    );
                    if case == "B" {
                        // drift along the sequence: error of the last block's output per token position
                        let base = (b * NB + NB - 1) * NT * D;
                        let mut line = String::new();
                        for t in [0usize, 1, 3, 7, 15, 31, 47, 63] {
                            let (_, r, _, _) = diff(
                                &tr.layers[NB - 1][t * D..(t + 1) * D],
                                &layers[base + t * D..base + (t + 1) * D],
                            );
                            line.push_str(&format!(" t{t}:{r:.1e}"));
                        }
                        println!("{pre} drift block11 rel by token:{line}");
                    }
                }
            }
            let refq = get(&format!("{case}.{pname}.quant"));
            let refs: Vec<&[f32]> = series.iter().map(|s| s.as_slice()).collect();
            let cfg = ForecastCfg {
                rollout,
                ..Default::default()
            };
            let out = model.forecast(&refs, horizon, &cfg).expect("forecast");
            let out_nc = model
                .forecast(
                    &refs,
                    horizon,
                    &ForecastCfg {
                        rollout,
                        pad_cache: false,
                    },
                )
                .expect("forecast");
            for b in 0..nser {
                let got: Vec<f32> = out[b].iter().flat_map(|r| r.iter().copied()).collect();
                let want = &refq[b * horizon * NQ..(b + 1) * horizon * NQ];
                row(
                    &format!("{case}.b{b} forecast h={horizon} roll={rollout} (9 q)"),
                    &got,
                    want,
                );
                let gp: Vec<f32> = out[b].iter().map(|r| r[4]).collect();
                let wp: Vec<f32> = (0..horizon).map(|h| want[h * NQ + 4]).collect();
                row(&format!("{case}.b{b} forecast median"), &gp, &wp);
                let nc: Vec<f32> = out_nc[b].iter().flat_map(|r| r.iter().copied()).collect();
                let bitwise = got.iter().zip(&nc).all(|(a, b)| a.to_bits() == b.to_bits());
                let (a, _, _, _) = diff(&got, &nc);
                println!(
                    "{case}.b{b} pad-cache vs full pass: bitwise_equal={bitwise} max_abs={a:.3e}"
                );
            }
        }
    }
}

/// Single-thread kernel micro-benchmarks and per-token cost of the full model.
fn bench(weights: &str, fmt: WeightFormat) {
    use std::time::Instant;
    let w: Vec<f32> = (0..1408 * 512)
        .map(|i| ((i * 7919 % 101) as f32 - 50.0) / 500.0)
        .collect();
    let lin = Linear::pack(&w, 1408, 512, fmt).unwrap();
    for m in [1usize, 8, 64, 512] {
        let a: Vec<f32> = (0..m * 512)
            .map(|i| ((i * 104729 % 97) as f32 - 48.0) / 48.0)
            .collect();
        let mut out = vec![0f32; m * 1408];
        let reps = (2000 / m).max(5);
        let t = Instant::now();
        for _ in 0..reps {
            lin.apply(&a, m, 1408, &mut out);
        }
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        println!(
            "gemm 1408x512 m={m:<4} {:.3} ms  {:.2} GMAC/s",
            dt * 1e3,
            (m * 1408 * 512) as f64 / dt / 1e9
        );
    }
    let w2: Vec<f32> = (0..512 * 128)
        .map(|i| ((i * 31 % 101) as f32 - 50.0) / 500.0)
        .collect();
    let rec = Linear::pack(&w2, 512, 128, fmt).unwrap();
    for m in [1usize, 8] {
        let a = vec![0.5f32; m * 128];
        let mut out = vec![0f32; m * 512];
        let t = Instant::now();
        for _ in 0..20000 {
            rec.apply(&a, m, 512, &mut out);
        }
        let dt = t.elapsed().as_secs_f64() / 20000.0;
        println!(
            "recurrent 512x128 m={m}: {:.2} us  {:.2} GMAC/s",
            dt * 1e6,
            (m * 512 * 128) as f64 / dt / 1e9
        );
    }
    let t = Instant::now();
    let mut acc = 0f32;
    let n = 2_000_000;
    for i in 0..n {
        let x = (i % 1000) as f32 * 0.01 - 5.0;
        let (h, c, nn, m) = cell_step([x, x * 0.5, x * 0.3, -x], 0.2, 1.0 + x.abs(), 0.1, false);
        acc += h + c + nn + m;
    }
    println!(
        "cell_step: {:.1} ns/unit (acc {acc:.1})",
        t.elapsed().as_secs_f64() / n as f64 * 1e9
    );
    for prec in [Prec::Bf16Ref, Prec::F32] {
        let model = Tirex::load(weights, fmt, prec).unwrap();
        let series: Vec<Vec<f32>> = (0..8)
            .map(|k| {
                (0..2048)
                    .map(|i| (i as f32 / (5.0 + k as f32)).sin() + 0.001 * i as f32)
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = series.iter().map(|s| s.as_slice()).collect();
        let cfg = ForecastCfg::default();
        let _ = model.forecast(&refs[..1], 32, &cfg);
        let t = Instant::now();
        let _ = model.forecast(&refs, 32, &cfg).unwrap();
        let dt = t.elapsed().as_secs_f64();
        let toks = (8 * NT) as f64;
        println!(
            "[{prec:?} {fmt:?}] 8 x 2048-ctx, 1 patch, {} thread(s): {:.1} ms = {:.1} ms/forecast = {:.1} us per token ({:.1} us per token-block, {:.2} GMAC/s)",
            rayon::current_num_threads(),
            dt * 1e3,
            dt * 1e3 / 8.0,
            dt * 1e6 / toks,
            dt * 1e6 / toks / NB as f64,
            toks * 33.0e6 / dt / 1e9
        );
    }
}
