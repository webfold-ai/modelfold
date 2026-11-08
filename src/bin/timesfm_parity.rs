//! `timesfm_parity` — compare the native TimesFM-2.5 forward pass with tensors dumped from the PyTorch reference
//! (`parity/dump_ref.py` -> `parity/ref.safetensors`).
//!
//! ```text
//! timesfm_parity --ref parity/ref.safetensors [--weights PATH] [--format f32|bf16|i8] [--threads N]
//! ```
//!
//! Stages are compared on the non-padded patches only (the port never computes fully padded patches, see
//! `cast::timesfm` docs). `rel` is `max|d| / max|ref|` (scale-relative); `relel` is the largest element-wise
//! `|d| / max(|ref|, 1e-3 * max|ref|)`.

#![allow(clippy::needless_range_loop, clippy::manual_is_multiple_of)]
use modelfold::cast::timesfm::{ForecastCfg, TimesFm, WeightFormat, D, O, OS, Q};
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
    let mut refp = "parity/ref.safetensors".to_string();
    let mut weights = String::new();
    let mut fmt = WeightFormat::F32;
    let mut threads = 2usize;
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
    let t0 = std::time::Instant::now();
    let model = TimesFm::load(&weights, fmt);
    eprintln!(
        "loaded {:?} weights in {:.1}s ({} MB resident)",
        fmt,
        t0.elapsed().as_secs_f64(),
        model.weight_bytes() / (1 << 20)
    );
    let ck = Checkpoint::open(&refp).expect("open ref");
    let get = |n: &str| ck.tensor(n).unwrap_or_else(|e| panic!("{n}: {e}"));

    println!(
        "{:<34} {:>12} {:>12} {:>12} {:>12}",
        "stage", "max_abs", "rel(scale)", "max_relel", "mean_abs"
    );
    let row = |name: &str, got: &[f32], want: &[f32]| {
        let (a, r, e, m) = diff(got, want);
        println!("{name:<34} {a:>12.3e} {r:>12.3e} {e:>12.3e} {m:>12.3e}");
    };
    for (case, nser, horizon) in [("A", 3usize, 12usize), ("B", 2, 300)] {
        let dec = get(&format!("{case}.dec_inputs"));
        let masks = get(&format!("{case}.in_masks"));
        let ctx = dec.shape[1];
        for b in 0..nser {
            let x = &dec.values[b * ctx..(b + 1) * ctx];
            let m = &masks.values[b * ctx..(b + 1) * ctx];
            let tr = model.debug_prefill(x, m).expect("debug_prefill");
            let n = ctx / 32 - tr.p0;
            let sl = |t: &[f32]| t[tr.p0 * D..].to_vec();
            let pre = format!("{case}.b{b}");
            let _ = n;
            row(
                &format!("{pre} embed"),
                &tr.embed,
                &sl(&get(&format!("{pre}.embed")).values),
            );
            for k in [0usize, 10, 19] {
                row(
                    &format!("{pre} layer{k}"),
                    &tr.layers[k],
                    &sl(&get(&format!("{pre}.layer{k}")).values),
                );
            }
            row(
                &format!("{pre} point_out(last patch)"),
                &tr.point_out,
                &get(&format!("{pre}.point_out")).values,
            );
            row(
                &format!("{pre} quant_out(last patch)"),
                &tr.quant_out,
                &get(&format!("{pre}.quant_out")).values,
            );
            let _ = (O, OS);
        }
        // end-to-end forecast from the raw (padded) inputs
        let vals = get(&format!("{case}.in_values"));
        let refq = get(&format!("{case}.quant"));
        let mut series: Vec<Vec<f32>> = Vec::new();
        for b in 0..nser {
            let mk = &masks.values[b * ctx..(b + 1) * ctx];
            let v = &vals.values[b * ctx..(b + 1) * ctx];
            series.push(
                v.iter()
                    .zip(mk)
                    .filter(|(_, &m)| m == 0.0)
                    .map(|(&a, _)| a)
                    .collect(),
            );
        }
        let refs: Vec<&[f32]> = series.iter().map(|s| s.as_slice()).collect();
        let cfg = ForecastCfg {
            ctx,
            ..Default::default()
        };
        let out = model.forecast(&refs, horizon, &cfg);
        for b in 0..nser {
            let got: Vec<f32> = out[b].iter().flat_map(|r| r.iter().copied()).collect();
            let want = &refq.values[b * horizon * Q..(b + 1) * horizon * Q];
            row(&format!("{case}.b{b} forecast (quant 10ch)"), &got, want);
            let gp: Vec<f32> = out[b].iter().map(|r| r[5]).collect();
            let wp: Vec<f32> = (0..horizon).map(|h| want[h * Q + 5]).collect();
            row(&format!("{case}.b{b} forecast (point=q5)"), &gp, &wp);
        }
    }
}
