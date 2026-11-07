//! Robustness / determinism tests for `cast::tirex` (the silent-correctness edge cases of arXiv 2604.08720):
//! constant, tiny/huge, all-zero, NaN/inf, very short and empty contexts, repeated calls, batch-size / order /
//! thread-count independence, horizon edges, and a no-panic fuzz. Needs the converted weights
//! (`TIREX_WEIGHTS`); skipped when it is unset or the file is absent.
//!
//! `cargo test --release --test tirex_robust -- --nocapture --test-threads=1`

#![allow(clippy::needless_range_loop, clippy::manual_is_multiple_of)]
use modelfold::cast::tirex::{ForecastCfg, Prec, Tirex, TirexError, WeightFormat, MAX_HORIZON, NQ};
use std::sync::OnceLock;

fn weights() -> Option<String> {
    let p = std::env::var("TIREX_WEIGHTS").ok()?;
    std::path::Path::new(&p).exists().then_some(p)
}

fn model(prec: Prec) -> Option<&'static Tirex> {
    static B: OnceLock<Option<Tirex>> = OnceLock::new();
    static F: OnceLock<Option<Tirex>> = OnceLock::new();
    let cell = if prec == Prec::Bf16Ref { &B } else { &F };
    cell.get_or_init(|| weights().map(|p| Tirex::load(&p, WeightFormat::F32, prec).expect("load")))
        .as_ref()
}

fn fc(m: &Tirex, s: &[&[f32]], h: usize) -> Vec<Vec<[f32; NQ]>> {
    m.forecast(s, h, &ForecastCfg::default()).expect("forecast")
}

fn sine(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 10.0 + 3.0 * (i as f32 / 6.0).sin() + 0.01 * i as f32)
        .collect()
}

fn finite(f: &[Vec<[f32; NQ]>]) -> bool {
    f.iter()
        .all(|s| s.iter().all(|r| r.iter().all(|v| v.is_finite())))
}

fn bits(f: &[[f32; NQ]]) -> Vec<u32> {
    f.iter()
        .flat_map(|r| r.iter().map(|v| v.to_bits()))
        .collect()
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn unit(&mut self) -> f32 {
        (self.next() % 1_000_000) as f32 / 1_000_000.0
    }
}

macro_rules! both {
    ($name:ident, |$m:ident, $p:ident| $body:block) => {
        #[test]
        fn $name() {
            for $p in [Prec::Bf16Ref, Prec::F32] {
                let Some($m) = model($p) else {
                    eprintln!("weights missing, skipped");
                    return;
                };
                $body
            }
        }
    };
}

both!(constant_series, |m, p| {
    for (c, n) in [
        (5.0f32, 100usize),
        (0.1, 100),
        (-3.5, 3000),
        (1e12, 64),
        (1e-9, 64),
        (0.0, 200),
    ] {
        let s = vec![c; n];
        let f = fc(m, &[&s], 48);
        assert!(finite(&f));
        let dev = f[0].iter().map(|r| (r[4] - c).abs()).fold(0f32, f32::max);
        let spread = f[0].iter().map(|r| r[8] - r[0]).fold(0f32, f32::max);
        println!("[{p:?}] constant {c:e} n={n}: max |median - c| = {dev:.3e} (|c| = {:.1e}), max q0.9-q0.1 = {spread:.3e}", c.abs());
        // the scaler maps a constant series to scale |c| + 1e-5, so the model sees an all-zero input: the forecast must
        // stay within a small multiple of |c| + 1e-5 of the constant.
        assert!(
            dev <= 2.0 * (c.abs() + 1e-5),
            "constant {c}: forecast {dev} away"
        );
    }
});

both!(very_short_and_empty, |m, p| {
    for n in [0usize, 1, 2, 3, 5, 31, 32, 33] {
        let s: Vec<f32> = (0..n).map(|i| 4.0 + i as f32).collect();
        let f = fc(m, &[&s], 12);
        assert_eq!(f[0].len(), 12);
        assert!(finite(&f));
        println!(
            "[{p:?}] len {n}: median[0..3] = {:?}",
            f[0].iter().take(3).map(|r| r[4]).collect::<Vec<_>>()
        );
    }
    // quantiles of a 1-point series are not NaN and not crossing wildly
    let one = [7.0f32];
    let f = fc(m, &[&one], 12);
    assert!(f[0]
        .iter()
        .all(|r| r[0] <= r[8] + 1e-3 * r[4].abs().max(1.0)));
});

both!(nan_and_inf_inputs, |m, p| {
    let base = sine(300);
    let mut holes = base.clone();
    for i in 100..110 {
        holes[i] = f32::NAN;
    }
    holes[250] = f32::NAN;
    let mut lead = vec![f32::NAN; 40];
    lead.extend_from_slice(&base[..150]);
    let mut trail = base[..200].to_vec();
    trail.extend(vec![f32::NAN; 10]);
    let all_nan = vec![f32::NAN; 500];
    let mut with_inf = base.clone();
    with_inf[50] = f32::INFINITY;
    with_inf[60] = f32::NEG_INFINITY;
    let mut as_nan = base.clone();
    as_nan[50] = f32::NAN;
    as_nan[60] = f32::NAN;
    let f = fc(
        m,
        &[&holes, &lead, &trail, &all_nan, &with_inf, &as_nan],
        96,
    );
    assert!(finite(&f));
    // inf is documented to be treated as missing: identical to NaN, bitwise
    assert_eq!(bits(&f[4]), bits(&f[5]), "inf must equal NaN input");
    let clean = fc(m, &[&base], 96);
    let d = |a: &[[f32; NQ]], b: &[[f32; NQ]]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x[4] - y[4]).abs())
            .fold(0f32, f32::max)
    };
    println!(
        "[{p:?}] NaN holes vs clean series: max |median diff| = {:.3e} (series spans ~6)",
        d(&f[0], &clean[0])
    );
    println!(
        "[{p:?}] all-NaN series median[0..3] = {:?}",
        f[3].iter().take(3).map(|r| r[4]).collect::<Vec<_>>()
    );
    // all-NaN window has loc 0 / scale 1 and all tokens masked: same as an empty context
    let empty = fc(m, &[&[][..]], 96);
    assert_eq!(
        bits(&f[3]),
        bits(&empty[0]),
        "all-NaN must equal empty context"
    );
});

both!(all_zero_series, |m, p| {
    for n in [10usize, 200, 3000] {
        let s = vec![0f32; n];
        let f = fc(m, &[&s], 64);
        assert!(finite(&f));
        let mx = f[0]
            .iter()
            .flat_map(|r| r.iter())
            .fold(0f32, |a, v| a.max(v.abs()));
        println!("[{p:?}] all-zero n={n}: max |forecast| = {mx:.3e}");
        assert!(mx < 1e-2);
    }
});

both!(huge_and_tiny_magnitudes, |m, p| {
    let base = sine(400);
    let r = fc(m, &[&base], 64);
    for a in [1e12f32, 1e-9, 1e30, 1e-30] {
        let s: Vec<f32> = base.iter().map(|v| v * a).collect();
        let f = fc(m, &[&s], 64);
        assert!(finite(&f));
        let scale = r[0].iter().map(|x| x[4].abs()).fold(0f32, f32::max) * a;
        let dev = f[0]
            .iter()
            .zip(&r[0])
            .map(|(x, y)| (x[4] - y[4] * a).abs())
            .fold(0f32, f32::max);
        println!(
            "[{p:?}] scale x{a:e}: max |f(a x) - a f(x)| / (a max|f|) = {:.3e}",
            dev / scale
        );
        // bf16-state recurrence amplifies the 1e-7 re-rounding of loc/scale into ~1e-3 (ties flip); fp32 does not
        let tol = if p == Prec::Bf16Ref { 1e-2 } else { 2e-4 };
        assert!(dev / scale < tol, "{p:?} x{a:e}: {}", dev / scale);
    }
    // values at the edge of f32 range must give finite output, not inf/NaN
    let huge: Vec<f32> = base
        .iter()
        .enumerate()
        .map(|(i, v)| if i % 2 == 0 { 3.0e38 } else { -3.0e38 + v })
        .collect();
    let f = fc(m, &[&huge], 12);
    assert!(finite(&f));
    println!("[{p:?}] +-3e38 series: finite output ok");
    // an outlier spike must not break the scaler
    let mut spike = base.clone();
    spike[200] = 1e12;
    assert!(finite(&fc(m, &[&spike], 12)));
});

both!(repeated_calls_identical_no_state_leak, |m, p| {
    let a = sine(500);
    let b: Vec<f32> = sine(300).iter().map(|v| 100.0 - 7.0 * v).collect();
    let r1 = fc(m, &[&a], 64);
    let _ = fc(m, &[&b], 200);
    let _ = fc(m, &[&a, &b], 32);
    let r2 = fc(m, &[&a], 64);
    let r3 = fc(m, &[&a], 64);
    assert_eq!(bits(&r1[0]), bits(&r2[0]));
    assert_eq!(bits(&r1[0]), bits(&r3[0]));
    // a long series after a short one and vice versa
    let long = sine(5000);
    let l1 = fc(m, &[&long], 64);
    let _ = fc(m, &[&b], 64);
    let l2 = fc(m, &[&long], 64);
    assert_eq!(bits(&l1[0]), bits(&l2[0]));
    println!("[{p:?}] repeated / interleaved calls: bitwise identical");
});

both!(batch_size_order_thread_independence, |m, p| {
    let mut g = Lcg(7);
    let series: Vec<Vec<f32>> = (0..13)
        .map(|k| {
            let n = [3usize, 20, 70, 150, 500, 2100, 40, 90, 300, 5, 1000, 64, 33][k];
            (0..n)
                .map(|i| {
                    20.0 * g.unit()
                        + 5.0 * (i as f32 / (3.0 + k as f32)).sin()
                        + if i % 17 == 3 && k % 3 == 0 {
                            f32::NAN
                        } else {
                            0.0
                        }
                })
                .collect()
        })
        .collect();
    let refs: Vec<&[f32]> = series.iter().map(|s| s.as_slice()).collect();
    let all = fc(m, &refs, 70);
    for (i, s) in series.iter().enumerate() {
        let one = fc(m, &[s.as_slice()], 70);
        assert_eq!(
            bits(&one[0]),
            bits(&all[i]),
            "series {i} differs alone vs in batch of {}",
            series.len()
        );
    }
    // reversed order, and a batch of 3 neighbours
    let rev: Vec<&[f32]> = refs.iter().rev().copied().collect();
    let r = fc(m, &rev, 70);
    for i in 0..series.len() {
        assert_eq!(bits(&r[series.len() - 1 - i]), bits(&all[i]));
    }
    let tri = fc(m, &[refs[5], refs[1], refs[12]], 70);
    assert_eq!(bits(&tri[0]), bits(&all[5]));
    assert_eq!(bits(&tri[2]), bits(&all[12]));
    for threads in [1usize, 2] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let t = pool.install(|| fc(m, &refs, 70));
        for i in 0..series.len() {
            assert_eq!(bits(&t[i]), bits(&all[i]), "threads={threads} series {i}");
        }
    }
    println!("[{p:?}] 13 mixed series: alone == batch == reversed == sub-batch == 1 and 2 threads (bitwise)");
});

both!(horizon_edges_and_rollout, |m, p| {
    let s = sine(400);
    assert_eq!(fc(m, &[&s], 0)[0].len(), 0);
    for h in [1usize, 31, 32, 33, 64, 65, 500] {
        let f = fc(m, &[&s], h);
        assert_eq!(f[0].len(), h);
        assert!(finite(&f));
        // a longer horizon must extend, not change, the shorter one (same passes for the shared patches)
        let g = fc(m, &[&s], h + 1);
        let n = (h.div_ceil(32) * 32).min(h);
        assert_eq!(bits(&f[0][..n.min(h)]), bits(&g[0][..n.min(h)]));
    }
    assert_eq!(
        m.forecast(&[&s], MAX_HORIZON + 1, &ForecastCfg::default())
            .unwrap_err(),
        TirexError::HorizonTooLarge(MAX_HORIZON + 1)
    );
    assert_eq!(fc(m, &[], 12).len(), 0);
    for r in [0usize, 1, 2, 7, 1000, usize::MAX] {
        let f = m
            .forecast(
                &[&s],
                200,
                &ForecastCfg {
                    rollout: r,
                    pad_cache: true,
                },
            )
            .unwrap();
        assert_eq!(f[0].len(), 200);
        assert!(finite(&f));
    }
    let long = m
        .forecast(
            &[&s],
            MAX_HORIZON,
            &ForecastCfg {
                rollout: 64,
                pad_cache: true,
            },
        )
        .unwrap();
    assert_eq!(long[0].len(), MAX_HORIZON);
    assert!(finite(&long));
    println!("[{p:?}] horizons 0..{MAX_HORIZON}, rollout 0..usize::MAX, empty batch: defined results, all finite");
});

both!(pad_cache_is_exact, |m, p| {
    let mut g = Lcg(99);
    for k in 0..12 {
        let n = (g.next() % 400) as usize + 1;
        let s: Vec<f32> = (0..n).map(|_| 100.0 * g.unit()).collect();
        let a = m
            .forecast(
                &[&s],
                40,
                &ForecastCfg {
                    rollout: 1,
                    pad_cache: true,
                },
            )
            .unwrap();
        let b = m
            .forecast(
                &[&s],
                40,
                &ForecastCfg {
                    rollout: 1,
                    pad_cache: false,
                },
            )
            .unwrap();
        assert_eq!(bits(&a[0]), bits(&b[0]), "case {k} len {n}");
    }
    println!("[{p:?}] pad-state shortcut == full 64-token pass, bitwise, 12 random lengths");
});

both!(fuzz_never_panics, |m, p| {
    let mut g = Lcg(2024);
    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        1e-45,
        1e38,
        -1e38,
        1.0,
    ];
    let mut count = 0;
    for _ in 0..60 {
        let n = (g.next() % 2600) as usize;
        let mode = g.next() % 4;
        let s: Vec<f32> = (0..n)
            .map(|_| match mode {
                0 => specials[(g.next() % specials.len() as u64) as usize],
                1 => {
                    if g.next() % 5 == 0 {
                        specials[(g.next() % specials.len() as u64) as usize]
                    } else {
                        g.unit()
                    }
                }
                2 => (g.unit() - 0.5) * 10f32.powi((g.next() % 40) as i32 - 20),
                _ => f32::from_bits(g.next() as u32),
            })
            .collect();
        let h = (g.next() % 150) as usize;
        let f = fc(m, &[&s], h);
        assert_eq!(f[0].len(), h);
        assert!(finite(&f), "non-finite output for mode {mode} n {n}");
        count += 1;
    }
    println!("[{p:?}] fuzz: {count} random series (random bits, NaN/inf/subnormal/extremes, len 0..2600): no panic, all outputs finite");
});
