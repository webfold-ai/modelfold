//! `kronos_robust` — robustness / determinism checks for the native Kronos port.
//!
//! ```text
//! kronos_robust [--model DIR] [--tok DIR] [--format f32|bf16|i8] [--edge edge_ref.safetensors --edge-json edge_ref.json]
//! ```
//! Every check prints `PASS`/`FAIL` plus the measured number; the process exits non-zero if any check fails.
//! `--edge` (from `parity/dump_edge.py`) adds a comparison against the PyTorch reference on edge inputs. The last line
//! `HASH <fnv64>` fingerprints every output bit of the deterministic checks so two builds/machines can be compared.
//! Thread-count invariance is checked inside this process with dedicated rayon pools of 1, 2, 3 and 4 threads.

use modelfold::cast::kronos::{
    load_kline_csv, sample_token, st, Cfg, Forecast, Input, Kline, Kronos, KronosError,
    WeightFormat, NF, NS,
};

struct Ctx {
    fails: usize,
    hash: u64,
}

impl Ctx {
    fn check(&mut self, name: &str, ok: bool, detail: String) {
        if !ok {
            self.fails += 1;
        }
        println!(
            "{} {:<58} {}",
            if ok { "PASS" } else { "FAIL" },
            name,
            detail
        );
    }
    fn feed(&mut self, f: &Forecast) {
        let mut bytes: Vec<u8> = f
            .rows
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        bytes.extend(f.s1.iter().chain(&f.s2).flat_map(|v| v.to_le_bytes()));
        for b in bytes {
            self.hash = (self.hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
}

fn bits_eq(a: &Forecast, b: &Forecast) -> bool {
    a.rows.len() == b.rows.len()
        && a.rows
            .iter()
            .zip(&b.rows)
            .all(|(x, y)| x.to_bits() == y.to_bits())
        && a.s1 == b.s1
        && a.s2 == b.s2
}

fn finite(f: &Forecast) -> bool {
    f.rows.iter().all(|v| v.is_finite())
}

fn win<'a>(d: &'a Kline, o: usize, ctx: usize, h: usize) -> Input<'a> {
    Input {
        x: &d.x[(o - ctx) * NF..o * NF],
        stamp: &d.stamp[(o - ctx) * NS..(o + h) * NS],
        key: 0,
    }
}

fn one(k: &Kronos, i: Input, h: usize, cfg: &Cfg) -> Result<Forecast, KronosError> {
    k.forecast(&[i], h, cfg).remove(0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut csv = "/home/user/shiyu-coder/kronos/tests/data/regression_input.csv".to_string();
    let (mut model, mut tok, mut fmt) = (
        "/home/user/kronos_w/Kronos-small".to_string(),
        "/home/user/kronos_w/Kronos-Tokenizer-base".to_string(),
        WeightFormat::F32,
    );
    let (mut edge, mut edge_json) = (String::new(), String::new());
    let mut edge_only = false;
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
                fmt = WeightFormat::parse(&args[i]).expect("format");
            }
            "--edge" => {
                i += 1;
                edge = args[i].clone();
            }
            "--edge-json" => {
                i += 1;
                edge_json = args[i].clone();
            }
            "--edge-only" => edge_only = true,
            o => panic!("unknown arg {o}"),
        }
        i += 1;
    }
    let k = Kronos::load(&model, &tok, fmt).expect("load");
    let d = load_kline_csv(&csv).expect("csv");
    let cfg = Cfg::default();
    let mut c = Ctx {
        fails: 0,
        hash: 0xcbf2_9ce4_8422_2325,
    };
    let pool = |n: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("pool")
    };

    if !edge_only {
        // --- determinism, thread-count invariance, batch independence ---------------------------------------------------
        let (a_o, a_ctx, a_h) = (1402usize, 512usize, 12usize);
        let ref_out = pool(2)
            .install(|| one(&k, win(&d, a_o, a_ctx, a_h), a_h, &cfg))
            .expect("forecast");
        c.feed(&ref_out);
        let again = pool(2)
            .install(|| one(&k, win(&d, a_o, a_ctx, a_h), a_h, &cfg))
            .expect("forecast");
        c.check(
            "repeat run bit-identical",
            bits_eq(&ref_out, &again),
            String::new(),
        );
        for n in [1usize, 3, 4] {
            let o = pool(n)
                .install(|| one(&k, win(&d, a_o, a_ctx, a_h), a_h, &cfg))
                .expect("forecast");
            c.check(
                &format!("thread-count invariance 2 vs {n} threads (ctx512, slides)"),
                bits_eq(&ref_out, &o),
                String::new(),
            );
        }
        let b_out = pool(2)
            .install(|| one(&k, win(&d, 366, 256, 30), 30, &cfg))
            .expect("forecast");
        c.feed(&b_out);
        for n in [1usize, 3] {
            let o = pool(n)
                .install(|| one(&k, win(&d, 366, 256, 30), 30, &cfg))
                .expect("forecast");
            c.check(
                &format!("thread-count invariance 2 vs {n} threads (ctx256, KV cache)"),
                bits_eq(&b_out, &o),
                String::new(),
            );
        }
        // the same window inside batches of different composition and order
        let batch = pool(2).install(|| {
            k.forecast(
                &[
                    win(&d, 700, 100, 12),
                    win(&d, a_o, a_ctx, a_h),
                    win(&d, 1500, 37, 12),
                    win(&d, 300, 256, 12),
                ],
                12,
                &cfg,
            )
        });
        let in_batch = batch[1].as_ref().expect("batch member");
        c.check(
            "batch composition independence (alone vs in batch of 4)",
            bits_eq(&ref_out, in_batch),
            String::new(),
        );
        let rev = pool(3).install(|| {
            k.forecast(
                &[
                    win(&d, 300, 256, 12),
                    win(&d, 1500, 37, 12),
                    win(&d, a_o, a_ctx, a_h),
                    win(&d, 700, 100, 12),
                ],
                12,
                &cfg,
            )
        });
        c.check(
            "batch order independence (reversed, 3 threads)",
            bits_eq(&ref_out, rev[2].as_ref().expect("member"))
                && bits_eq(batch[0].as_ref().expect("m"), rev[3].as_ref().expect("m")),
            String::new(),
        );
        for f in batch.iter().flatten() {
            c.feed(f);
        }

        // --- KV cache is an exact shortcut -------------------------------------------------------------------------------
        let nc = Cfg {
            kv_cache: false,
            ..Cfg::default()
        };
        let mut worst = 0f64;
        let mut tok_ok = true;
        for (o, ctx, h) in [
            (366usize, 256usize, 30usize),
            (800, 37, 12),
            (484, 256, 30),
            (1100, 400, 100),
            (600, 100, 450),
        ] {
            let a = one(&k, win(&d, o, ctx, h), h, &cfg).expect("a");
            let b = one(&k, win(&d, o, ctx, h), h, &nc).expect("b");
            tok_ok &= a.s1 == b.s1 && a.s2 == b.s2;
            for (x, y) in a.rows.iter().zip(&b.rows) {
                worst = worst.max(f64::from((x - y).abs()) / (1.0 + f64::from(y.abs())));
            }
        }
        c.check(
            "KV cache vs full recompute (5 windows: tokens, rows)",
            tok_ok && worst < 1e-4,
            format!("tokens equal: {tok_ok}, max rel row diff {worst:.2e}"),
        );

        // --- edge inputs: never panic, always finite --------------------------------------------------------------------
        let st_all: Vec<f32> = (0..6000)
            .flat_map(|i| modelfold::cast::kronos::stamp_from_unix(1_700_000_000 + 300 * i))
            .collect();
        let rnd_series = |n: usize| -> Vec<f32> {
            let mut s = 1u64;
            let mut p = 50f32;
            (0..n)
                .flat_map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    p += ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
                    [
                        p,
                        p + 0.3,
                        p - 0.3,
                        p + 0.1,
                        100.0 + (s >> 60) as f32,
                        5000.0,
                    ]
                })
                .collect()
        };
        let normal = rnd_series(200);
        let mut with_nan = normal.clone();
        with_nan[6 * 50 + 3] = f32::NAN;
        with_nan[6 * 120] = f32::INFINITY;
        with_nan[6 * 121 + 5] = f32::NEG_INFINITY;
        let mut ffilled = normal.clone();
        // carry-forward repair, by hand: the three bad values take the previous row's value in their column
        ffilled[6 * 50 + 3] = ffilled[6 * 49 + 3];
        ffilled[6 * 120] = ffilled[6 * 119];
        ffilled[6 * 121 + 5] = ffilled[6 * 120 + 5];
        let small = Cfg {
            max_context: 64,
            ..Cfg::default()
        };
        let cases: Vec<(&str, Vec<f32>)> = vec![
            ("normal 200", normal.clone()),
            ("NaN/inf/-inf inside", with_nan.clone()),
            ("all NaN", vec![f32::NAN; 6 * 50]),
            ("all +inf", vec![f32::INFINITY; 6 * 50]),
            ("all f32::MAX", vec![f32::MAX; 6 * 50]),
            ("all zero", vec![0.0; 6 * 50]),
            ("constant 10", vec![10.0; 6 * 50]),
            ("1e12 scale", normal.iter().map(|v| v * 1e12).collect()),
            ("1e-9 scale", normal.iter().map(|v| v * 1e-9).collect()),
            ("1 bar", normal[..6].to_vec()),
            ("2 bars", normal[..12].to_vec()),
            ("3 bars", normal[..18].to_vec()),
            ("700 bars (> max_context)", rnd_series(700)),
            ("5000 bars (> max_encode)", rnd_series(5000)),
        ];
        for (name, x) in &cases {
            // horizons 0/1/2/30 at the real window; 200 with a 64-token window (long horizon: window slides 136 times and the
            // final decode runs in blocks) so the matrix stays cheap
            for (h, cf) in [
                (0usize, &cfg),
                (1, &cfg),
                (2, &cfg),
                (30, &cfg),
                (200, &small),
            ] {
                let t = x.len() / NF;
                let r = one(
                    &k,
                    Input {
                        x,
                        stamp: &st_all,
                        key: 0,
                    },
                    h,
                    cf,
                );
                let ok = match &r {
                    Ok(f) => {
                        f.rows.len() == h * NF
                            && finite(f)
                            && f.s1.len() == if h == 0 { 0 } else { h }
                    }
                    Err(_) => false,
                };
                let det = match &r {
                    Ok(f) => format!(
                        "rows {} finite {} repaired {} truncated {}",
                        f.rows.len(),
                        finite(f),
                        f.repaired,
                        f.truncated
                    ),
                    Err(e) => format!("error {e}"),
                };
                c.check(&format!("{name} ({t} bars) H={h}"), ok, det);
                if let Ok(f) = &r {
                    c.feed(f);
                }
            }
        }
        // one real long horizon: H = 600 > max_context = 512 (the reference cannot return this: ValueError in its DataFrame)
        let t600 = std::time::Instant::now();
        let lh = one(
            &k,
            Input {
                x: &normal,
                stamp: &st_all,
                key: 0,
            },
            600,
            &cfg,
        )
        .expect("H=600");
        c.check(
            "H=600 > max_context=512 (block decode), default config",
            finite(&lh) && lh.rows.len() == 600 * NF && lh.s1.len() == 600,
            format!("{:.1}s", t600.elapsed().as_secs_f64()),
        );
        c.feed(&lh);
        let e = one(
            &k,
            Input {
                x: &[],
                stamp: &st_all,
                key: 0,
            },
            3,
            &cfg,
        );
        c.check(
            "empty context -> Err(EmptyContext)",
            matches!(e, Err(KronosError::EmptyContext)),
            String::new(),
        );
        let e = one(
            &k,
            Input {
                x: &normal[..7],
                stamp: &st_all,
                key: 0,
            },
            3,
            &cfg,
        );
        c.check(
            "ragged x -> Err(BadShape)",
            matches!(e, Err(KronosError::BadShape(_))),
            String::new(),
        );
        let e = one(
            &k,
            Input {
                x: &normal,
                stamp: &st_all[..20],
                key: 0,
            },
            3,
            &cfg,
        );
        c.check(
            "short stamps -> Err(BadShape)",
            matches!(e, Err(KronosError::BadShape(_))),
            String::new(),
        );
        for h in [
            usize::MAX,
            usize::MAX / 2,
            1 << 40,
            modelfold::cast::kronos::MAX_HORIZON + 1,
        ] {
            let e = one(
                &k,
                Input {
                    x: &normal,
                    stamp: &st_all,
                    key: 0,
                },
                h,
                &cfg,
            );
            c.check(
                &format!("absurd horizon {h} -> Err(BadShape), no overflow/alloc abort"),
                matches!(e, Err(KronosError::BadShape(_))),
                String::new(),
            );
        }
        let wild_stamps: Vec<f32> = (0..(200 + 8) * NS)
            .map(|i| [f32::NAN, -5.0, 1e9, f32::INFINITY, 3.7][i % 5])
            .collect();
        let e = one(
            &k,
            Input {
                x: &normal,
                stamp: &wild_stamps,
                key: 0,
            },
            8,
            &cfg,
        );
        c.check(
            "NaN/negative/huge stamps are clamped, output finite",
            e.as_ref().is_ok_and(finite),
            String::new(),
        );
        let a = one(
            &k,
            Input {
                x: &with_nan,
                stamp: &st_all,
                key: 0,
            },
            8,
            &cfg,
        )
        .expect("a");
        let b = one(
            &k,
            Input {
                x: &ffilled,
                stamp: &st_all,
                key: 0,
            },
            8,
            &cfg,
        )
        .expect("b");
        c.check(
            "NaN/inf repair == manual forward-fill (bitwise)",
            bits_eq(&a, &b) && a.repaired == 3,
            format!("repaired {}", a.repaired),
        );

        // --- affine equivariance (the z-score makes the tokens scale/offset invariant) -----------------------------------
        let base = &d.x[(1402 - 256) * NF..1402 * NF];
        let sc: Vec<f32> = base
            .iter()
            .enumerate()
            .map(|(i, v)| if i % NF < 4 { v * 7.0 + 100.0 } else { *v })
            .collect();
        let stp = &d.stamp[(1402 - 256) * NS..(1402 + 12) * NS];
        let f0 = one(
            &k,
            Input {
                x: base,
                stamp: stp,
                key: 0,
            },
            12,
            &cfg,
        )
        .expect("f0");
        let f1 = one(
            &k,
            Input {
                x: &sc,
                stamp: stp,
                key: 0,
            },
            12,
            &cfg,
        )
        .expect("f1");
        let mut worst = 0f64;
        for r in 0..12 {
            for cc in 0..4 {
                worst = worst.max(
                    (f64::from(f1.rows[r * NF + cc])
                        - (7.0 * f64::from(f0.rows[r * NF + cc]) + 100.0))
                        .abs()
                        / 7.0,
                );
            }
        }
        c.check(
            "OHLC affine equivariance x -> 7x + 100 (tokens equal)",
            f0.s1 == f1.s1 && f0.s2 == f1.s2 && worst < 1e-3,
            format!(
                "tokens equal {}, max |err|/7 {worst:.2e}",
                f0.s1 == f1.s1 && f0.s2 == f1.s2
            ),
        );

        // --- sampling ----------------------------------------------------------------------------------------------------
        let sc = Cfg {
            top_k: 0,
            top_p: 0.9,
            temperature: 1.2,
            sample_count: 3,
            seed: 7,
            ..Cfg::default()
        };
        let s1 = one(&k, win(&d, 366, 256, 10), 10, &sc).expect("s1");
        let s2 = one(&k, win(&d, 366, 256, 10), 10, &sc).expect("s2");
        let s3 = one(
            &k,
            win(&d, 366, 256, 10),
            10,
            &Cfg {
                seed: 8,
                ..sc.clone()
            },
        )
        .expect("s3");
        c.check(
            "sampling deterministic for a fixed seed",
            bits_eq(&s1, &s2),
            String::new(),
        );
        c.check(
            "sampling differs between seeds",
            s1.s1 != s3.s1 || s1.s2 != s3.s2,
            String::new(),
        );
        let pb = pool(1).install(|| k.forecast(&[win(&d, 366, 256, 10)], 10, &sc));
        c.check(
            "sampling thread-count invariant",
            bits_eq(&s1, pb[0].as_ref().expect("p")),
            String::new(),
        );
        c.feed(&s1);
        // sampler statistics on synthetic logits: empirical frequencies vs softmax, top-k support
        let logits: Vec<f32> = (0..50)
            .map(|i| ((i * 37 % 50) as f32) * 0.15 - 3.0)
            .collect();
        let z: f64 = logits.iter().map(|&v| f64::from(v).exp()).sum();
        let mut cnt = vec![0usize; 50];
        let n = 200_000usize;
        let scs = Cfg {
            top_k: 0,
            top_p: 1.0,
            temperature: 1.0,
            seed: 3,
            ..Cfg::default()
        };
        for s in 0..n {
            cnt[sample_token(&logits, &scs, 1, s, 0, 0)] += 1;
        }
        let tv: f64 = (0..50)
            .map(|i| (cnt[i] as f64 / n as f64 - f64::from(logits[i]).exp() / z).abs())
            .sum::<f64>()
            / 2.0;
        c.check(
            "sampler: total variation vs softmax (N=200000)",
            tv < 0.005,
            format!(
                "TV {tv:.5} (iid expectation ~{:.5})",
                (50.0f64 / (2.0 * n as f64)).sqrt()
            ),
        );
        let skk = Cfg {
            top_k: 3,
            ..scs.clone()
        };
        let mut sup = std::collections::BTreeSet::new();
        for s in 0..20_000 {
            sup.insert(sample_token(&logits, &skk, 1, s, 0, 0));
        }
        let mut order: Vec<usize> = (0..50).collect();
        order.sort_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        c.check(
            "sampler: top_k=3 support is exactly the 3 largest",
            sup == order[..3].iter().copied().collect(),
            format!("{sup:?}"),
        );

        // --- bf16 / int8 do not crash and stay finite (accuracy is judged by kronos_regression) ----------------------------
        if fmt == WeightFormat::F32 {
            for f2 in [WeightFormat::Bf16, WeightFormat::I8] {
                let k2 = Kronos::load(&model, &tok, f2).expect("load");
                let o = one(&k2, win(&d, 366, 256, 8), 8, &cfg).expect("forecast");
                c.check(
                    &format!("{f2:?} weights: finite forecast"),
                    finite(&o),
                    format!("{} MB resident", k2.weight_bytes() >> 20),
                );
            }
        }
    }

    // --- against the PyTorch reference on edge inputs ------------------------------------------------------------------
    if !edge.is_empty() {
        let ck = st::Reader::open(&edge).expect("edge ref");
        let notes: serde_json::Value = if edge_json.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::from_str(&std::fs::read_to_string(&edge_json).expect("edge json"))
                .expect("json")
        };
        println!("--- edge cases vs PyTorch reference");
        let mut names: Vec<String> = ck
            .names()
            .into_iter()
            .filter(|n| n.ends_with(".pred"))
            .map(|n| n.trim_end_matches(".pred").to_string())
            .collect();
        names.sort();
        for n in names {
            let x0 = ck.f32(&format!("{n}.x")).expect("x").1;
            let cols: Vec<usize> = ck
                .ints(&format!("{n}.cols"))
                .expect("cols")
                .1
                .iter()
                .map(|&v| v as usize)
                .collect();
            let stamp = ck.f32(&format!("{n}.stamp")).expect("stamp").1;
            let h = ck.ints(&format!("{n}.H")).expect("H").1[0] as usize;
            let t = stamp.len() / NS - h;
            // `x` always holds the 6 feature columns; `cols` says which of them the reference was given. Rebuild the 6 features
            // exactly as KronosPredictor.predict does for missing columns.
            let nx = x0.len() / t.max(1);
            let mut ohlc: Vec<[f32; 4]> = Vec::new();
            let (mut vol, mut amt): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
            for r in 0..t {
                let g = |c_: usize| {
                    if cols.contains(&c_) && c_ < nx {
                        Some(x0[r * nx + c_])
                    } else {
                        None
                    }
                };
                ohlc.push([
                    g(0).unwrap_or(0.0),
                    g(1).unwrap_or(0.0),
                    g(2).unwrap_or(0.0),
                    g(3).unwrap_or(0.0),
                ]);
                vol.push(g(4).unwrap_or(f32::NAN));
                amt.push(g(5).unwrap_or(f32::NAN));
            }
            let has_vol = cols.contains(&4);
            let has_amt = cols.contains(&5);
            let x = modelfold::cast::kronos::features_from_ohlc(
                &ohlc,
                if has_vol { Some(&vol) } else { None },
                if has_amt { Some(&amt) } else { None },
            );
            let want = ck.f32(&format!("{n}.pred")).expect("pred").1;
            let (w1, w2): (Vec<u16>, Vec<u16>) = (
                ck.ints(&format!("{n}.gen_s1"))
                    .expect("g1")
                    .1
                    .iter()
                    .map(|&v| v as u16)
                    .collect(),
                ck.ints(&format!("{n}.gen_s2"))
                    .expect("g2")
                    .1
                    .iter()
                    .map(|&v| v as u16)
                    .collect(),
            );
            let r = one(
                &k,
                Input {
                    x: &x,
                    stamp: &stamp,
                    key: 0,
                },
                h,
                &cfg,
            );
            match r {
                Ok(f) => {
                    let mx = want.iter().fold(0f64, |a, &v| a.max(f64::from(v).abs()));
                    let md = f.rows.iter().zip(&want).fold(0f64, |a, (g, w)| {
                        a.max((f64::from(*g) - f64::from(*w)).abs())
                    });
                    let tm = f.s1.iter().zip(&w1).filter(|(a, b)| a != b).count()
                        + f.s2.iter().zip(&w2).filter(|(a, b)| a != b).count();
                    // first diverging step and the Rust top1-top2 logit gap there (a gap near the ~2e-5 logit noise of the
                    // parity table is a numerically-explained near-tie), plus the encoder's token agreement
                    let first =
                        (0..h).find(|&i| f.s1.get(i) != w1.get(i) || f.s2.get(i) != w2.get(i));
                    let why = first.map_or(String::new(), |i| {
                        let stage = if f.s1.get(i) != w1.get(i) { 0 } else { 1 };
                        format!(
                            ", first diverges at step {i} (s{}), rust gap there {:.2e}",
                            stage + 1,
                            f.margins.get(i).map_or(f32::NAN, |m| m[stage])
                        )
                    });
                    let (er1, er2): (Vec<u16>, Vec<u16>) = (
                        ck.ints(&format!("{n}.enc_s1"))
                            .expect("e1")
                            .1
                            .iter()
                            .map(|&v| v as u16)
                            .collect(),
                        ck.ints(&format!("{n}.enc_s2"))
                            .expect("e2")
                            .1
                            .iter()
                            .map(|&v| v as u16)
                            .collect(),
                    );
                    let enc_mm = k.encode_context(&x, &cfg).map_or(usize::MAX, |(a, b)| {
                        a.iter().zip(&er1).filter(|(p, q)| p != q).count()
                            + b.iter().zip(&er2).filter(|(p, q)| p != q).count()
                    });
                    // by-design differences: the reference raises on NaN, returns NaN on inf, and this port repairs non-finite /
                    // |x| > 1e15 values by carry-forward
                    let by_design = n == "huge_value" || n == "inf_in_ctx";
                    let ok = (tm == 0 && md / mx.max(1e-30) < 5e-6) || by_design;
                    c.check(&format!("edge {n} (ctx {t}, H {h}) vs torch{}", if by_design { " [INFO: differs by design]" } else { "" }), ok, format!("encode-token mismatches {enc_mm}/{}, generated-token mismatches {tm}/{}, max_abs {md:.3e}, rel(scale) {:.3e}{why}", 2 * t, 2 * h, md / mx.max(1e-30)));
                }
                Err(e) => c.check(
                    &format!("edge {n} (ctx {t}, H {h}) vs torch"),
                    false,
                    format!("rust error {e}"),
                ),
            }
        }
        if let Some(o) = notes.as_object() {
            println!("--- reference (PyTorch) behaviour on inputs it cannot serve; Rust result in the same row");
            for (n, v) in o {
                if v["status"] == "ok" {
                    continue;
                }
                println!(
                    "torch {n:<14} -> {} {}",
                    v["type"].as_str().unwrap_or("?"),
                    v["msg"].as_str().unwrap_or("")
                );
            }
        }
    }
    println!("HASH {:016x}", c.hash);
    println!("{} check(s) failed", c.fails);
    if c.fails > 0 {
        std::process::exit(1);
    }
}
