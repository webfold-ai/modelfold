//! `timesfm_robust` — robustness / determinism checks for the native TimesFM-2.5 port.
//!
//! ```text
//! timesfm_robust [--weights PATH] [--edge parity/edge.safetensors] [--threads N] [--format f32|bf16|i8]
//! ```
//!
//! Every check prints `PASS`/`FAIL` plus the measured number; the process exits non-zero if any check fails.
//! `--edge` (from `parity/dump_edge.py`) adds a comparison against the PyTorch reference on the edge inputs.
//! The last line `HASH <fnv64>` fingerprints every output bit, so two runs (e.g. `--threads 1` vs `--threads 3`) can be
//! compared externally.

#![allow(clippy::needless_range_loop, clippy::manual_is_multiple_of)]
use modelfold::cast::timesfm::{ForecastCfg, TimesFm, WeightFormat, Q};
use modelfold::data::safetensors::Checkpoint;

fn find_weights() -> String {
    let base = format!(
        "{}/.cache/huggingface/hub/models--google--timesfm-2.5-200m-pytorch/snapshots",
        std::env::var("HOME").unwrap_or_default()
    );
    let dir = std::fs::read_dir(&base)
        .expect("hf cache")
        .next()
        .expect("snapshot")
        .unwrap()
        .path();
    dir.join("model.safetensors").to_string_lossy().into_owned()
}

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
            "{} {:<52} {}",
            if ok { "PASS" } else { "FAIL" },
            name,
            detail
        );
    }
    fn feed(&mut self, rows: &[[f32; Q]]) {
        for r in rows {
            for v in r {
                for b in v.to_bits().to_le_bytes() {
                    self.hash = (self.hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    }
}

fn finite(rows: &[[f32; Q]]) -> bool {
    rows.iter().all(|r| r.iter().all(|v| v.is_finite()))
}
fn bits_eq(a: &[[f32; Q]], b: &[[f32; Q]]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()))
}
fn maxdev(rows: &[[f32; Q]], target: f32) -> f32 {
    rows.iter()
        .flat_map(|r| r.iter())
        .fold(0f32, |a, v| a.max((v - target).abs()))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mut weights, mut edge, mut threads, mut fmt) =
        (String::new(), String::new(), 2usize, WeightFormat::F32);
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                i += 1;
                weights = args[i].clone();
            }
            "--edge" => {
                i += 1;
                edge = args[i].clone();
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            "--format" => {
                i += 1;
                fmt = WeightFormat::parse(&args[i]).expect("format");
            }
            o => panic!("unknown arg {o}"),
        }
        i += 1;
    }
    if weights.is_empty() {
        weights = find_weights();
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .unwrap();
    let model = TimesFm::try_load(&weights, fmt).expect("load");
    let cfg = ForecastCfg {
        ctx: 256,
        ..Default::default()
    };
    let h = 12usize;
    let mut c = Ctx {
        fails: 0,
        hash: 0xcbf2_9ce4_8422_2325,
    };
    let f1 = |m: &TimesFm, x: &[f32], horizon: usize| -> Vec<[f32; Q]> {
        m.forecast(&[x], horizon, &cfg).remove(0)
    };

    // a realistic series for the equivariance / batching checks
    let mut s = 12345u64;
    let mut rnd = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    };
    let base: Vec<f32> = (0..300)
        .map(|t| 50.0 + 10.0 * (2.0 * std::f32::consts::PI * t as f32 / 24.0).sin() + 3.0 * rnd())
        .collect();

    // 1. constant series -> constant forecast
    for (name, v) in [
        ("constant 5.0 (len 200)", 5.0f32),
        ("constant -2.0 (len 64)", -2.0),
        ("constant 0.0 (len 100)", 0.0),
        ("constant 1e12", 1e12),
        ("constant 1e-9", 1e-9),
    ] {
        let x = vec![v; if v == 5.0 { 200 } else { 64 }];
        let r = f1(&model, &x, h);
        c.feed(&r);
        let dev = maxdev(&r, v);
        let floor = v != 0.0 && v.abs() < 1e-6; // below the reference's sigma floor (checked against PyTorch in section 6)
        c.check(
            name,
            finite(&r) && (floor || dev <= 1e-4 * v.abs().max(1e-12)),
            format!(
                "finite={} max|f-c|={:.3e} (rel {:.2e}){}",
                finite(&r),
                dev,
                dev / v.abs().max(1e-30),
                if floor {
                    "  [reference quirk, see PyTorch row]"
                } else {
                    ""
                }
            ),
        );
    }

    // 2. tiny contexts and degenerate inputs
    for n in [0usize, 1, 2, 3, 5] {
        let x: Vec<f32> = [3.0, 4.0, 2.5, 3.5, 4.5][..n].to_vec();
        let r = f1(&model, &x, h);
        c.feed(&r);
        c.check(
            &format!("context of {n} point(s)"),
            r.len() == h && finite(&r),
            format!(
                "rows={} finite={} q5[0]={:.4}",
                r.len(),
                finite(&r),
                r.first().map_or(f32::NAN, |a| a[5])
            ),
        );
    }
    let r0 = model.forecast(&[&base[..50]], 0, &cfg);
    c.check(
        "horizon 0 -> empty, no panic",
        r0.len() == 1 && r0[0].is_empty(),
        format!("{:?}", r0.iter().map(Vec::len).collect::<Vec<_>>()),
    );
    let rn = model.forecast(&[], 12, &cfg);
    c.check("no series -> empty, no panic", rn.is_empty(), String::new());
    let r1 = f1(&model, &base, 1);
    c.check("horizon 1", r1.len() == 1 && finite(&r1), String::new());
    let rl = f1(&model, &base, 300);
    c.feed(&rl);
    c.check(
        "horizon 300 (2 autoregressive steps)",
        rl.len() == 300 && finite(&rl),
        String::new(),
    );

    // 3. NaN / inf handling == forward-fill semantics
    let mut with_nan = base.clone();
    for k in [40usize, 41, 42, 120, 121, 250] {
        with_nan[k] = f32::NAN;
    }
    with_nan[7] = f32::INFINITY;
    with_nan[8] = f32::NEG_INFINITY;
    // expected: package semantics = linear interpolation across interior gaps (f64), computed independently here
    let mut filled = with_nan.clone();
    let mut k = 0;
    while k < filled.len() {
        if filled[k].is_finite() {
            k += 1;
            continue;
        }
        let s0 = k;
        while k < filled.len() && !filled[k].is_finite() {
            k += 1;
        }
        let (l, r) = (f64::from(filled[s0 - 1]), f64::from(filled[k])); // gaps here are interior
        for j in s0..k {
            filled[j] = (l + (r - l) * ((j - (s0 - 1)) as f64 / (k - (s0 - 1)) as f64)) as f32;
        }
    }
    let (a, b) = (f1(&model, &with_nan, h), f1(&model, &filled, h));
    c.feed(&a);
    c.check(
        "interior NaN/inf == linearly interpolated input (bitwise)",
        finite(&a) && bits_eq(&a, &b),
        format!("finite={}", finite(&a)),
    );
    let mut lead = base.clone();
    for v in lead.iter_mut().take(30) {
        *v = f32::NAN;
    }
    let (a, b) = (f1(&model, &lead, h), f1(&model, &base[30..], h));
    c.check(
        "leading NaN dropped (bitwise == series without them)",
        finite(&a) && bits_eq(&a, &b),
        String::new(),
    );
    for (name, x) in [
        ("all-NaN series", vec![f32::NAN; 80]),
        ("all +inf series", vec![f32::INFINITY; 80]),
    ] {
        let r = f1(&model, &x, h);
        c.feed(&r);
        let z = f1(&model, &[0.0], h);
        c.check(
            name,
            finite(&r) && bits_eq(&r, &z),
            format!("finite={} (== single-zero forecast)", finite(&r)),
        );
    }
    let r = f1(&model, &vec![0.0; 100], h);
    c.feed(&r);
    c.check(
        "all-zero series -> zeros",
        finite(&r) && maxdev(&r, 0.0) == 0.0,
        format!("max|f|={:.3e}", maxdev(&r, 0.0)),
    );

    // 4. magnitude equivariance
    let r0 = f1(&model, &base, h);
    c.feed(&r0);
    for (name, sc, tol) in [
        ("scale 1e12", 1e12f32, 1e-4f32),
        ("scale 1e-3", 1e-3, 1e-4),
        ("scale 1e-9", 1e-9, f32::INFINITY),
        ("negated series (flip)", -1.0, 1e-4),
    ] {
        let x: Vec<f32> = base.iter().map(|v| v * sc).collect();
        let r = f1(&model, &x, h);
        c.feed(&r);
        // compare f(sc*x)/sc with f(x); for negative sc quantile channels reverse
        let mut worst = 0f32;
        let range = r0
            .iter()
            .flat_map(|a| a.iter())
            .fold(0f32, |m, v| m.max(v.abs()));
        for (ra, rb) in r0.iter().zip(&r) {
            for q in 0..Q {
                let qb = if sc < 0.0 && q >= 1 { Q - q } else { q };
                worst = worst.max((rb[qb] / sc - ra[q]).abs() / range);
            }
        }
        c.check(
            &format!("magnitude: {name}"),
            finite(&r) && worst <= tol,
            format!(
                "finite={} max rel dev vs unscaled {:.3e}{}",
                finite(&r),
                worst,
                if tol.is_infinite() {
                    "  (below the reference's 1e-6 sigma floor: flat forecast, same as PyTorch)"
                } else {
                    ""
                }
            ),
        );
    }

    // 5. determinism and batch independence
    let again = f1(&model, &base, h);
    c.check(
        "repeated call, bitwise identical",
        bits_eq(&r0, &again),
        String::new(),
    );
    let other: Vec<Vec<f32>> = (0..5)
        .map(|k| {
            base.iter()
                .enumerate()
                .map(|(t, v)| v * (1.0 + 0.1 * k as f32) + (t % 7) as f32)
                .collect()
        })
        .collect();
    let mut batch: Vec<&[f32]> = other.iter().map(|v| v.as_slice()).collect();
    batch.insert(2, &base);
    let in_batch = model.forecast(&batch, h, &cfg);
    c.check(
        "alone == inside batch of 6 (position 2), bitwise",
        bits_eq(&r0, &in_batch[2]),
        String::new(),
    );
    let mut rev = batch.clone();
    rev.reverse();
    let in_rev = model.forecast(&rev, h, &cfg);
    c.check(
        "alone == inside reversed batch, bitwise",
        bits_eq(&r0, &in_rev[3]),
        String::new(),
    );
    let mixed: Vec<&[f32]> = vec![&base[..20], &base, &base[..150], &[1.0]];
    let m1 = model.forecast(&mixed, h, &cfg);
    c.check(
        "mixed context lengths: member == alone, bitwise",
        bits_eq(&m1[2], &f1(&model, &base[..150], h))
            && bits_eq(&m1[0], &f1(&model, &base[..20], h)),
        String::new(),
    );
    let mut cfg_nf = cfg.clone();
    cfg_nf.flip = false;
    let nf = model.forecast(&[&base[..]], h, &cfg_nf);
    c.check("flip off still finite", finite(&nf[0]), String::new());

    // 6. PyTorch reference on edge inputs
    if !edge.is_empty() {
        let ck = Checkpoint::open(&edge).expect("edge file");
        for name in [
            "const",
            "len1",
            "len2",
            "len3",
            "zeros",
            "base",
            "base_1e12",
            "base_1e-9",
            "base_neg",
            "const_neg",
            "const_1e-9",
            "const_1e12",
        ] {
            let xin = ck
                .tensor(&format!("{name}.in"))
                .unwrap_or_else(|e| panic!("{name}: {e}"))
                .values;
            let want = ck
                .tensor(&format!("{name}.quant"))
                .unwrap_or_else(|e| panic!("{name}: {e}"))
                .values;
            let got = f1(&model, &xin, h);
            c.feed(&got);
            let flat: Vec<f32> = got.iter().flat_map(|r| r.iter().copied()).collect();
            let mx = want.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-30);
            let d = flat
                .iter()
                .zip(&want)
                .fold(0f32, |a, (g, w)| a.max((g - w).abs()))
                / mx;
            c.check(
                &format!("vs PyTorch reference: {name}"),
                flat.len() == want.len() && d <= 1e-4,
                format!("max|d|/max|ref| = {d:.3e}"),
            );
        }
    }

    println!("HASH {:016x}", c.hash);
    println!("{} check(s) failed", c.fails);
    if c.fails > 0 {
        std::process::exit(1);
    }
}
