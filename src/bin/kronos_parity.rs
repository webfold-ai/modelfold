//! `kronos_parity` — compare the native Kronos port with tensors dumped from the PyTorch reference
//! (`parity/dump_ref.py` -> `ref.safetensors`, `parity/dump_sweep.py` -> `sweep_ref.safetensors`).
//!
//! ```text
//! kronos_parity --ref ref.safetensors [--sweep sweep_ref.safetensors] [--csv regression_input.csv]
//!               [--model DIR] [--tok DIR] [--format f32|bf16|i8] [--threads N]
//! ```
//!
//! Stages (cases A..D of `dump_ref.py`): CSV parse and predictor normalisation, tokenizer encode (every block, the
//! pre-quantisation `z`, token ids exact), transformer hidden states / logits teacher-forced along the reference's own
//! greedy path (KV-cache and full-recompute variants), free-running greedy tokens exact, tokenizer decode stages and the
//! final de-normalised forecast. With `--sweep` the 8 pinned (protocol M) windows are replayed end to end.
//! `rel` is `max|d| / max|ref|` (scale-relative); `relel` is the largest element-wise `|d| / max(|ref|, 1e-3 max|ref|)`.

use modelfold::cast::kronos::{
    load_kline_csv, normalize, st, Cfg, Input, Kronos, WeightFormat, NF, NS,
};

fn diff(got: &[f32], want: &[f32]) -> (f64, f64, f64, f64) {
    if got.len() != want.len() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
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

fn row(name: &str, got: &[f32], want: &[f32]) {
    let (a, r, e, m) = diff(got, want);
    let exact = got
        .iter()
        .zip(want)
        .filter(|(g, w)| g.to_bits() == w.to_bits())
        .count();
    println!(
        "{name:<40} {a:>11.3e} {r:>11.3e} {e:>11.3e} {m:>11.3e}  bit-exact {exact}/{}",
        want.len()
    );
}

fn ids(ck: &st::Reader, n: &str) -> Vec<u16> {
    ck.ints(n)
        .unwrap_or_else(|e| panic!("{n}: {e}"))
        .1
        .iter()
        .map(|&v| v as u16)
        .collect()
}

fn mism(a: &[u16], b: &[u16]) -> (usize, Option<usize>) {
    let n = a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len());
    (n, a.iter().zip(b).position(|(x, y)| x != y))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut ref64 = String::new();
    let mut cases = "A,B,C,D".to_string();
    let (mut refp, mut sweep, mut csv) = (
        "parity/ref.safetensors".to_string(),
        String::new(),
        "/home/user/shiyu-coder/kronos/tests/data/regression_input.csv".to_string(),
    );
    let (mut model, mut tok, mut fmt, mut threads) = (
        "/home/user/kronos_w/Kronos-small".to_string(),
        "/home/user/kronos_w/Kronos-Tokenizer-base".to_string(),
        WeightFormat::F32,
        2usize,
    );
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ref" => {
                i += 1;
                refp = args[i].clone();
            }
            "--sweep" => {
                i += 1;
                sweep = args[i].clone();
            }
            "--ref64" => {
                i += 1;
                ref64 = args[i].clone();
            }
            "--cases" => {
                i += 1;
                cases = args[i].clone();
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
            "--format" => {
                i += 1;
                fmt = WeightFormat::parse(&args[i]).expect("format f32|bf16|i8");
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().expect("threads");
            }
            o => panic!("unknown arg {o}"),
        }
        i += 1;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .expect("pool");
    let t0 = std::time::Instant::now();
    let k = Kronos::load(&model, &tok, fmt).expect("load");
    eprintln!(
        "loaded {:?} weights in {:.2}s ({} MB resident)",
        fmt,
        t0.elapsed().as_secs_f64(),
        k.weight_bytes() / (1 << 20)
    );
    let ck = st::Reader::open(&refp).expect("open ref");
    let f = |n: &str| ck.f32(n).unwrap_or_else(|e| panic!("{n}: {e}")).1;
    let data = load_kline_csv(&csv).expect("csv");

    println!(
        "stage                                       max_abs  rel(scale)   max_relel    mean_abs"
    );
    for case in cases.split(',') {
        let meta = ck.ints(&format!("{case}.meta")).expect("meta").1;
        let (origin, ctx, h) = (meta[0] as usize, meta[1] as usize, meta[2] as usize);
        println!("--- case {case}: origin {origin} ctx {ctx} H {h}");
        let x_raw = f(&format!("{case}.x_raw"));
        let xs = f(&format!("{case}.x_stamp"));
        let ys = f(&format!("{case}.y_stamp"));
        let stamps: Vec<f32> = xs.iter().chain(ys.iter()).copied().collect();
        if meta.get(3).copied().unwrap_or(1) == 1 {
            row(
                &format!("{case} csv->x_raw (rust parse)"),
                &data.x[(origin - ctx) * NF..origin * NF],
                &x_raw,
            );
            row(
                &format!("{case} csv->stamps (rust calendar)"),
                &data.stamp[(origin - ctx) * NS..(origin + h) * NS],
                &stamps,
            );
        }
        let ref_xn = f(&format!("{case}.x_norm"));
        let n = normalize(&x_raw, ctx, 5.0);
        row(&format!("{case} predictor normalisation"), &n.xn, &ref_xn);
        // tokenizer, fed the reference's normalised input (isolates the tokenizer)
        let enc = k.debug_encode(&ref_xn, ctx);
        row(
            &format!("{case} tok embed"),
            &enc.embed,
            &f(&format!("{case}.tok.embed")),
        );
        for (l, h_) in enc.layers.iter().enumerate() {
            row(
                &format!("{case} tok enc block {l}"),
                h_,
                &f(&format!("{case}.tok.enc{l}")),
            );
        }
        let rz = f(&format!("{case}.tok.z"));
        row(&format!("{case} tok quant_embed z"), &enc.z, &rz);
        let (r1, r2) = (
            ids(&ck, &format!("{case}.enc_s1")),
            ids(&ck, &format!("{case}.enc_s2")),
        );
        let (m1, f1) = mism(&enc.s1, &r1);
        let (m2, f2) = mism(&enc.s2, &r2);
        let minz = rz.iter().fold(f64::MAX, |a, &v| a.min(f64::from(v).abs()));
        println!("{case} tok ids (ref-normalised input)   s1 mismatches {m1}/{ctx} {f1:?}  s2 mismatches {m2}/{ctx} {f2:?}   min|z| over all {} bits = {minz:.3e}", rz.len());
        if !ref64.is_empty() {
            let r64 = st::Reader::open(&ref64).expect("ref64");
            let g = |n: &str| r64.f32(n).unwrap_or_else(|e| panic!("{n}: {e}")).1;
            println!("    vs float64 truth (tokenizer encoder; 'rust' and 'torch-f32' are each compared to float64 torch):");
            for l in 0..enc.layers.len() {
                row(
                    &format!("{case} enc block {l}: rust vs f64"),
                    &enc.layers[l],
                    &g(&format!("{case}.f64.enc{l}")),
                );
                row(
                    &format!("{case} enc block {l}: torch-f32 vs f64"),
                    &f(&format!("{case}.tok.enc{l}")),
                    &g(&format!("{case}.f64.enc{l}")),
                );
            }
            row(
                &format!("{case} z: rust vs f64"),
                &enc.z,
                &g(&format!("{case}.f64.z")),
            );
            row(
                &format!("{case} z: torch-f32 vs f64"),
                &rz,
                &g(&format!("{case}.f64.z")),
            );
        }
        // tokens from Rust's own normalisation
        let (e1, e2) = k.encode_context(&x_raw, &Cfg::default()).expect("encode");
        let (m1, _) = mism(&e1, &r1);
        let (m2, _) = mism(&e2, &r2);
        println!("{case} tok ids (rust-normalised input)  s1 mismatches {m1}/{ctx}  s2 mismatches {m2}/{ctx}");

        // transformer, teacher-forced along the reference's greedy path
        let (g1, g2) = (
            ids(&ck, &format!("{case}.gen_s1")),
            ids(&ck, &format!("{case}.gen_s2")),
        );
        let rl1 = f(&format!("{case}.step_s1_logits"));
        let rl2 = f(&format!("{case}.step_s2_logits"));
        for (label, cache) in [("kv-cache", true), ("full-recompute", false)] {
            let tr = k.trace_decode(&r1, &r2, &stamps, &g1, &g2, 512, cache);
            if cache && !tr.layers.is_empty() {
                for (li, lname) in [(0usize, "0"), (3, "3"), (7, "7")] {
                    if li < tr.layers.len() {
                        row(
                            &format!("{case} transformer block {lname} (step 0)"),
                            &tr.layers[li],
                            &f(&format!("{case}.mod.l{li}")),
                        );
                    }
                }
                row(
                    &format!("{case} final norm (step 0)"),
                    &tr.ctx0,
                    &f(&format!("{case}.mod.norm")),
                );
            }
            let (got1, got2): (Vec<f32>, Vec<f32>) = (tr.s1_logits.concat(), tr.s2_logits.concat());
            row(
                &format!("{case} s1 logits all steps [{label}]"),
                &got1,
                &rl1,
            );
            row(
                &format!("{case} s2 logits all steps [{label}]"),
                &got2,
                &rl2,
            );
            let (v1, v2) = (rl1.len() / h, rl2.len() / h);
            let am = |l: &[f32]| {
                l.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| {
                        if v > a.1 {
                            (i, v)
                        } else {
                            a
                        }
                    })
                    .0
            };
            let a1 = (0..h)
                .filter(|&s| am(&tr.s1_logits[s]) == am(&rl1[s * v1..(s + 1) * v1]))
                .count();
            let a2 = (0..h)
                .filter(|&s| am(&tr.s2_logits[s]) == am(&rl2[s * v2..(s + 1) * v2]))
                .count();
            println!("{case} argmax agreement [{label}]: s1 {a1}/{h}  s2 {a2}/{h}");
        }

        // free-running greedy, both cache modes
        let ref_pred = f(&format!("{case}.pred"));
        for (label, cache) in [("kv-cache", true), ("full-recompute", false)] {
            let cfg = Cfg {
                kv_cache: cache,
                ..Cfg::default()
            };
            let out = k
                .forecast(
                    &[Input {
                        x: &x_raw,
                        stamp: &stamps,
                        key: 0,
                    }],
                    h,
                    &cfg,
                )
                .remove(0)
                .expect("forecast");
            let (m1, f1) = mism(&out.s1, &g1);
            let (m2, f2) = mism(&out.s2, &g2);
            println!("{case} free-run greedy tokens [{label}]  s1 mismatches {m1}/{h} {f1:?}  s2 mismatches {m2}/{h} {f2:?}  min margin {:.3e}", out.margins.iter().flat_map(|m| m.iter()).fold(f32::MAX, |a, &v| a.min(v)));
            row(
                &format!("{case} forecast OHLCVA [{label}]"),
                &out.rows,
                &ref_pred,
            );
            let ohlc = |r: &[f32]| -> Vec<f32> {
                r.chunks(NF).flat_map(|c| c[..4].iter().copied()).collect()
            };
            row(
                &format!("{case} forecast OHLC only [{label}]"),
                &ohlc(&out.rows),
                &ohlc(&ref_pred),
            );
        }

        // tokenizer decode stages on the reference's token window
        let total = ctx + h;
        let ws = total - total.min(512);
        let (mut a, mut b) = (r1.clone(), r2.clone());
        a.extend_from_slice(&g1);
        b.extend_from_slice(&g2);
        let dt = k.debug_decode(&a[ws..total], &b[ws..total]);
        row(
            &format!("{case} tok decode post_quant_embed"),
            &dt.pq,
            &f(&format!("{case}.tok.dec.pq")),
        );
        for (l, h_) in dt.layers.iter().enumerate() {
            row(
                &format!("{case} tok decode block {l}"),
                h_,
                &f(&format!("{case}.tok.dec.l{l}")),
            );
        }
        row(
            &format!("{case} tok decode head (normalised)"),
            &dt.out,
            &f(&format!("{case}.tok.dec.out")),
        );
    }

    if !sweep.is_empty() {
        println!("--- protocol M windows (end to end vs sweep_ref)");
        let sw = st::Reader::open(&sweep).expect("sweep ref");
        let mut tot = (0usize, 0usize, 0usize, 0usize);
        for ctx in [512usize, 256] {
            let mut names: Vec<String> = sw
                .names()
                .into_iter()
                .filter(|n| n.starts_with(&format!("M.ctx{ctx}.")) && n.ends_with(".pred"))
                .collect();
            names.sort();
            for n in names {
                let key = n.trim_end_matches(".pred");
                let origin: usize = key
                    .rsplit(".o")
                    .next()
                    .and_then(|s| s.parse().ok())
                    .expect("origin");
                let h = 30usize;
                let inp = Input {
                    x: &data.x[(origin - ctx) * NF..origin * NF],
                    stamp: &data.stamp[(origin - ctx) * NS..(origin + h) * NS],
                    key: 0,
                };
                let out = k
                    .forecast(&[inp], h, &Cfg::default())
                    .remove(0)
                    .expect("forecast");
                let (e1, e2) = k.encode_context(inp.x, &Cfg::default()).expect("enc");
                let (r1, r2) = (
                    ids(&sw, &format!("{key}.enc_s1")),
                    ids(&sw, &format!("{key}.enc_s2")),
                );
                let (g1, g2) = (
                    ids(&sw, &format!("{key}.gen_s1")),
                    ids(&sw, &format!("{key}.gen_s2")),
                );
                let (me1, _) = mism(&e1, &r1);
                let (me2, _) = mism(&e2, &r2);
                let (mg1, _) = mism(&out.s1, &g1);
                let (mg2, _) = mism(&out.s2, &g2);
                tot = (
                    tot.0 + me1 + me2,
                    tot.1 + 2 * ctx,
                    tot.2 + mg1 + mg2,
                    tot.3 + 2 * h,
                );
                let (a, r, e, _) =
                    diff(&out.rows, &sw.f32(&format!("{key}.pred")).expect("pred").1);
                println!("{key:<24} enc-token mismatches {}/{} gen-token mismatches {}/{}  forecast max_abs {a:.3e} rel {r:.3e} relel {e:.3e}", me1 + me2, 2 * ctx, mg1 + mg2, 2 * h);
            }
        }
        println!(
            "M total: encode-token mismatches {}/{}  generated-token mismatches {}/{}",
            tot.0, tot.1, tot.2, tot.3
        );
    }
}
