//! `kronos_regression` — the reference repo's own regression protocol, run with the native Rust port.
//!
//! ```text
//! kronos_regression [--csv regression_input.csv] [--model DIR] [--tok DIR] [--format f32|bf16|i8] [--threads N]
//!                   [--stages RMS] [--groups H30_ctx512,H8_ctx256,...] [--limit N]
//!                   [--results bench_out/kronos_results.json] [--tokens sweep_ref.safetensors] [--out out.json] [--no-cache]
//! ```
//! Stages:
//!
//! * `R` — `test_kronos_predictor_regression`: greedy 8-step forecast from the first 512 / 256 rows against the shipped
//!   `regression_output_{512,256}.csv`, all six features, `rtol = 1e-5` like `np.testing.assert_allclose`.
//! * `M` — `test_kronos_predictor_mse`: the 4 pinned windows per context (`valid.sample(n=4, random_state=123)`, indices
//!   taken from the PyTorch run since pandas' sampler is not reproduced here), H = 30, mean OHLC MSE against the pinned
//!   constants `0.008979` (ctx 512) and `0.003741` (ctx 256; the PyTorch run itself gives 0.0037415, i.e. "0.003742").
//! * `S` — every origin at stride 16 (`range(ctx, N - H, 16)`), H in {8, 30}, ctx in {512, 256}: per-window OHLC MSE and
//!   persistence MSE, compared per window with `--results` (the PyTorch run) and, with `--tokens`, the greedy token ids
//!   (context encoding and generated tokens) against the PyTorch dump.

use modelfold::cast::kronos::{
    load_kline_csv, st, Cfg, Forecast, Input, Kline, Kronos, WeightFormat, NF, NS,
};
use std::time::Instant;

fn ohlc_mse(rows: &[f32], d: &Kline, origin: usize, h: usize) -> f64 {
    let mut s = 0f64;
    for r in 0..h {
        for c in 0..4 {
            let e = f64::from(rows[r * NF + c]) - f64::from(d.x[(origin + r) * NF + c]);
            s += e * e;
        }
    }
    s / (h * 4) as f64
}

fn persist_mse(d: &Kline, origin: usize, h: usize) -> f64 {
    let mut s = 0f64;
    for r in 0..h {
        for c in 0..4 {
            let e = f64::from(d.x[(origin - 1) * NF + c]) - f64::from(d.x[(origin + r) * NF + c]);
            s += e * e;
        }
    }
    s / (h * 4) as f64
}

fn run(k: &Kronos, d: &Kline, cfg: &Cfg, origins: &[usize], ctx: usize, h: usize) -> Vec<Forecast> {
    let mut out = Vec::with_capacity(origins.len());
    for chunk in origins.chunks(4) {
        let inputs: Vec<Input> = chunk
            .iter()
            .map(|&o| Input {
                x: &d.x[(o - ctx) * NF..o * NF],
                stamp: &d.stamp[(o - ctx) * NS..(o + h) * NS],
                key: 0,
            })
            .collect();
        for r in k.forecast(&inputs, h, cfg) {
            out.push(r.expect("forecast"));
        }
    }
    out
}

fn ids(ck: &st::Reader, n: &str) -> Option<Vec<u16>> {
    ck.ints(n)
        .ok()
        .map(|v| v.1.iter().map(|&x| x as u16).collect())
}

/// `(enc mismatches, enc total, gen mismatches, gen total)` for one window.
fn token_check(
    k: &Kronos,
    ck: &st::Reader,
    key: &str,
    d: &Kline,
    origin: usize,
    ctx: usize,
    f: &Forecast,
) -> Option<(usize, usize, usize, usize, Option<usize>)> {
    let (r1, r2, g1, g2) = (
        ids(ck, &format!("{key}.enc_s1"))?,
        ids(ck, &format!("{key}.enc_s2"))?,
        ids(ck, &format!("{key}.gen_s1"))?,
        ids(ck, &format!("{key}.gen_s2"))?,
    );
    let (e1, e2) = k
        .encode_context(&d.x[(origin - ctx) * NF..origin * NF], &Cfg::default())
        .ok()?;
    let ne = e1.iter().zip(&r1).filter(|(a, b)| a != b).count()
        + e2.iter().zip(&r2).filter(|(a, b)| a != b).count();
    let ng = f.s1.iter().zip(&g1).filter(|(a, b)| a != b).count()
        + f.s2.iter().zip(&g2).filter(|(a, b)| a != b).count();
    let first = (0..g1.len()).find(|&i| f.s1.get(i) != g1.get(i) || f.s2.get(i) != g2.get(i));
    Some((ne, 2 * r1.len(), ng, 2 * g1.len(), first))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut csv = "/home/user/shiyu-coder/kronos/tests/data/regression_input.csv".to_string();
    let (mut model, mut tok, mut fmt, mut threads) = (
        "/home/user/kronos_w/Kronos-small".to_string(),
        "/home/user/kronos_w/Kronos-Tokenizer-base".to_string(),
        WeightFormat::F32,
        2usize,
    );
    let (mut stages, mut groups, mut limit) = ("RMS".to_string(), String::new(), usize::MAX);
    let (mut results, mut tokens, mut outp, mut cache) = (
        "/home/user/bench_out/kronos_results.json".to_string(),
        String::new(),
        String::new(),
        true,
    );
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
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
            "--format" => {
                i += 1;
                fmt = WeightFormat::parse(&args[i]).expect("format f32|bf16|i8");
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().expect("threads");
            }
            "--stages" => {
                i += 1;
                stages = args[i].clone();
            }
            "--groups" => {
                i += 1;
                groups = args[i].clone();
            }
            "--limit" => {
                i += 1;
                limit = args[i].parse().expect("limit");
            }
            "--results" => {
                i += 1;
                results = args[i].clone();
            }
            "--tokens" => {
                i += 1;
                tokens = args[i].clone();
            }
            "--out" => {
                i += 1;
                outp = args[i].clone();
            }
            "--no-cache" => cache = false,
            o => panic!("unknown arg {o}"),
        }
        i += 1;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .expect("pool");
    let k = Kronos::load(&model, &tok, fmt).expect("load");
    let d = load_kline_csv(&csv).expect("csv");
    let cfg = Cfg {
        kv_cache: cache,
        ..Cfg::default()
    };
    println!("# Kronos-small Rust port ({fmt:?}, {threads} threads, kv_cache={cache}); {} bars of regression_input.csv", d.n);
    let tk = if tokens.is_empty() {
        None
    } else {
        Some(st::Reader::open(&tokens).expect("tokens ref"))
    };
    let mut out_json = serde_json::Map::new();

    if stages.contains('R') {
        println!("\n## Protocol R: greedy 8-step forecast vs shipped regression_output_*.csv (rtol 1e-5, 6 features)");
        let dir = std::path::Path::new(&csv)
            .parent()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        for ctx in [512usize, 256] {
            let exp = load_kline_csv(&format!("{dir}/regression_output_{ctx}.csv"));
            let Ok(exp) = exp else {
                println!("ctx {ctx}: expected-output CSV unavailable");
                continue;
            };
            let h = exp.n;
            let f = k
                .forecast(
                    &[Input {
                        x: &d.x[..ctx * NF],
                        stamp: &d.stamp[..(ctx + h) * NS],
                        key: 0,
                    }],
                    h,
                    &cfg,
                )
                .remove(0)
                .expect("forecast");
            let (mut ma, mut mr, mut bad) = (0f64, 0f64, 0usize);
            for (g, w) in f.rows.iter().zip(&exp.x) {
                let a = (f64::from(*g) - f64::from(*w)).abs();
                let r = a / (f64::from(*w).abs() + 1e-9);
                ma = ma.max(a);
                mr = mr.max(r);
                if a > 1e-5 * f64::from(*w).abs() {
                    bad += 1;
                }
            }
            println!("ctx {ctx}: H={h} max abs diff {ma:.3e}, max rel diff {mr:.3e}, elements outside rtol 1e-5: {bad}/{}  -> {}", f.rows.len(), if bad == 0 { "PASS" } else { "FAIL" });
        }
    }

    if stages.contains('M') {
        println!("\n## Protocol M: 30-step greedy, mean OHLC MSE over the 4 pinned windows");
        println!("| ctx | window origins | per-window MSE (rust) | mean MSE (rust) | published | diff | tol 1e-6 | PyTorch run (this machine) |");
        println!("|---|---|---|---|---|---|---|---|");
        let torch: Option<serde_json::Value> = std::fs::read_to_string(&results)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        for (ctx, idx, published) in [
            (512usize, [1402usize, 1717, 1772, 2155], 0.008979f64),
            (256, [366, 484, 493, 1835], 0.003741),
        ] {
            let fs = run(&k, &d, &cfg, &idx, ctx, 30);
            let m: Vec<f64> = idx
                .iter()
                .zip(&fs)
                .map(|(&o, f)| ohlc_mse(&f.rows, &d, o, 30))
                .collect();
            let mean = m.iter().sum::<f64>() / m.len() as f64;
            let t = torch
                .as_ref()
                .and_then(|j| j["M"][ctx.to_string()]["mean"].as_f64());
            println!(
                "| {ctx} | {idx:?} | {} | {mean:.7} | {published:.6} | {:+.2e} | {} | {} |",
                m.iter()
                    .map(|v| format!("{v:.6}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                mean - published,
                if (mean - published).abs() <= 1e-6 {
                    "PASS"
                } else {
                    "FAIL"
                },
                t.map_or("n/a".into(), |t| format!(
                    "{t:.7} (rust - torch {:+.2e})",
                    mean - t
                ))
            );
            out_json.insert(
                format!("M_ctx{ctx}"),
                serde_json::json!({"idx": idx, "mse": m, "mean": mean}),
            );
            if let Some(ck) = &tk {
                for (&o, f) in idx.iter().zip(&fs) {
                    if let Some((ne, nt, ng, ngt, first)) =
                        token_check(&k, ck, &format!("M.ctx{ctx}.o{o}"), &d, o, ctx, f)
                    {
                        println!("    window {o}: encode-token mismatches {ne}/{nt}, generated-token mismatches {ng}/{ngt} (first {first:?})");
                    }
                }
            }
        }
    }

    if stages.contains('S') {
        println!("\n## Protocol S: every origin at stride 16, per-window vs the PyTorch run");
        let torch: serde_json::Value = std::fs::read_to_string(&results)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(serde_json::Value::Null);
        println!("| H | ctx | windows | rust mean MSE | torch mean MSE | rust persistence | torch persistence | max |dMSE|/MSE | max |dMSE| | windows with |dMSE|/MSE > 1e-3 | enc-token mismatches | gen-token mismatches (windows) | min top1-top2 logit gap | s/window |");
        println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
        for h in [8usize, 30] {
            for ctx in [512usize, 256] {
                let name = format!("H{h}_ctx{ctx}");
                if !groups.is_empty() && !groups.split(',').any(|g| g == name) {
                    continue;
                }
                let origins: Vec<usize> = (ctx..d.n.saturating_sub(h))
                    .step_by(16)
                    .take(limit)
                    .collect();
                let t0 = Instant::now();
                let fs = run(&k, &d, &cfg, &origins, ctx, h);
                let secs = t0.elapsed().as_secs_f64();
                let m: Vec<f64> = origins
                    .iter()
                    .zip(&fs)
                    .map(|(&o, f)| ohlc_mse(&f.rows, &d, o, h))
                    .collect();
                let p: Vec<f64> = origins.iter().map(|&o| persist_mse(&d, o, h)).collect();
                let (tm, tp) = (
                    torch["S"][&name]["mse"].as_array(),
                    torch["S"][&name]["persist"].as_array(),
                );
                let (mut maxrel, mut maxabs, mut over, mut tmean, mut tpers) =
                    (0f64, 0f64, 0usize, f64::NAN, f64::NAN);
                if let (Some(tm), Some(tp)) = (tm, tp) {
                    let tv: Vec<f64> = tm.iter().filter_map(|v| v.as_f64()).take(m.len()).collect();
                    let tpv: Vec<f64> =
                        tp.iter().filter_map(|v| v.as_f64()).take(m.len()).collect();
                    for (a, b) in m.iter().zip(&tv) {
                        let ab = (a - b).abs();
                        let rel = ab / b.abs().max(1e-12);
                        maxabs = maxabs.max(ab);
                        maxrel = maxrel.max(rel);
                        if rel > 1e-3 {
                            over += 1;
                        }
                    }
                    tmean = tv.iter().sum::<f64>() / tv.len().max(1) as f64;
                    tpers = tpv.iter().sum::<f64>() / tpv.len().max(1) as f64;
                }
                let (mut ne, mut nt, mut ng, mut ngt, mut gw) =
                    (0usize, 0usize, 0usize, 0usize, 0usize);
                let mut bad: Vec<String> = Vec::new();
                if let Some(ck) = &tk {
                    for (&o, f) in origins.iter().zip(&fs) {
                        if let Some((a, b, c, e, first)) = token_check(
                            &k,
                            ck,
                            &format!("S.{name}.o{o}")
                                .replace(name.as_str(), &format!("H{h}.ctx{ctx}")),
                            &d,
                            o,
                            ctx,
                            f,
                        ) {
                            ne += a;
                            nt += b;
                            ng += c;
                            ngt += e;
                            if c > 0 {
                                gw += 1;
                                bad.push(format!("o{o}@step{first:?}"));
                            }
                        }
                    }
                }
                let mean = m.iter().sum::<f64>() / m.len().max(1) as f64;
                let pm = p.iter().sum::<f64>() / p.len().max(1) as f64;
                let gap = fs
                    .iter()
                    .flat_map(|f| f.margins.iter().flat_map(|g| g.iter().copied()))
                    .fold(f32::MAX, f32::min);
                println!(
                    "| {h} | {ctx} | {} | {mean:.7} | {tmean:.7} | {pm:.7} | {tpers:.7} | {maxrel:.2e} | {maxabs:.2e} | {over} | {ne}/{nt} | {ng}/{ngt} ({gw}) | {gap:.2e} | {:.2} |",
                    origins.len(),
                    secs / origins.len().max(1) as f64
                );
                if !bad.is_empty() {
                    println!("    token-mismatch windows: {}", bad.join(" "));
                }
                out_json.insert(
                    name,
                    serde_json::json!({"origins": origins, "mse": m, "persist": p, "secs": secs}),
                );
            }
        }
    }
    if !outp.is_empty() {
        std::fs::write(
            &outp,
            serde_json::to_string_pretty(&serde_json::Value::Object(out_json)).expect("json"),
        )
        .expect("write");
    }
}
