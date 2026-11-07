//! `toto_parity` — compare the native Toto forward pass with tensors dumped from the PyTorch reference
//! (`/home/user/mf-toto-py/dump_ref.py` -> `ref.safetensors`).
//!
//! ```text
//! toto_parity --ref ref.safetensors --weights DIR [--format f32|bf16|i8] [--threads N]
//! ```
//!
//! `rel` is `max|d| / max|ref|` (scale-relative); `relel` is the largest element-wise `|d| / max(|ref|, 1e-3 max|ref|)`.
//! Sampling is compared statistically (torch's random stream cannot be reproduced): per (variate, step) a KS test of the
//! probability-integral transform of 2048 Rust samples and 2048 torch samples under the analytic mixture CDF.

use modelfold::cast::toto::{Group, Toto, WeightFormat};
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
    let mut refp = "/home/user/mf-toto-py/ref.safetensors".to_string();
    let mut weights = "/home/user/mf-toto-w/open-base".to_string();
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
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .unwrap();
    let t0 = std::time::Instant::now();
    let model = Toto::load(&weights, fmt).expect("load");
    eprintln!(
        "loaded {:?} weights in {:.1}s ({} MB resident)",
        fmt,
        t0.elapsed().as_secs_f64(),
        model.weight_bytes() / (1 << 20)
    );
    let ck = Checkpoint::open(&refp).expect("open ref");
    let get = |n: &str| ck.tensor(n).unwrap_or_else(|e| panic!("{n}: {e}"));

    println!(
        "{:<30} {:>12} {:>12} {:>12} {:>12}",
        "stage", "max_abs", "rel(scale)", "max_relel", "mean_abs"
    );
    let row = |name: &str, got: &[f32], want: &[f32]| {
        let (a, r, e, m) = diff(got, want);
        println!("{name:<30} {a:>12.3e} {r:>12.3e} {e:>12.3e} {m:>12.3e}");
    };
    for (case, nb, v, horizons) in [
        ("A", 3usize, 1usize, [12usize, 150usize]),
        ("B", 1, 7, [48, 200]),
    ] {
        let series = get(&format!("{case}.series"));
        let valid = get(&format!("{case}.valid"));
        let t = series.shape[2];
        let np = t / 64;
        let mut groups = Vec::new();
        for b in 0..nb {
            let o = b * v * t;
            groups.push(Group {
                v,
                t,
                data: series.values[o..o + v * t].to_vec(),
                valid: Some(
                    valid.values[o..o + v * t]
                        .iter()
                        .map(|&x| x > 0.5)
                        .collect(),
                ),
            });
        }
        // stage-by-stage (concatenate over batch items)
        let mut cat: std::collections::BTreeMap<String, (Vec<f32>, Vec<f32>)> = Default::default();
        let mut push = |k: &str, got: &[f32], want: &[f32]| {
            let e = cat.entry(k.to_string()).or_default();
            e.0.extend_from_slice(got);
            e.1.extend_from_slice(want);
        };
        for (b, g) in groups.iter().enumerate() {
            let tr = model.debug_trace(g);
            let sl = |name: &str, per: usize| {
                get(&format!("{case}.{name}")).values[b * per..(b + 1) * per].to_vec()
            };
            push("scaled", &tr.scaled, &sl("scaled", v * t));
            push("loc", &tr.loc, &sl("loc", v * t));
            push("scale", &tr.scale, &sl("scale", v * t));
            push("patch_embed", &tr.embed, &sl("embed", v * np * 768));
            for k in [0usize, 5, 10, 11] {
                push(
                    &format!("layer{k}{}", if k == 11 { " (space-wise)" } else { "" }),
                    &tr.layers[k],
                    &sl(&format!("layer{k}"), v * np * 768),
                );
            }
            push(
                "unembed(last patch)",
                &tr.unembed_last,
                &sl("unembed_last", v * 64 * 768),
            );
            push("mix df", &tr.df, &sl("df", v * 64 * 24));
            push("mix loc", &tr.mloc, &sl("mloc", v * 64 * 24));
            push("mix scale", &tr.mscale, &sl("mscale", v * 64 * 24));
            push("mix probs", &tr.probs, &sl("probs", v * 64 * 24));
            push("affine loc (last patch)", &tr.aff_loc, &sl("aff_loc", v));
            push(
                "affine scale (last patch)",
                &tr.aff_scale,
                &sl("aff_scale", v),
            );
        }
        for (k, (g, w)) in &cat {
            row(&format!("{case} {k}"), g, w);
        }
        // deterministic forecasts
        for (hi, &h) in horizons.iter().enumerate() {
            let m = model.forecast_mean(&groups, h);
            let want = get(&format!("{case}.mean_{hi}"));
            let got: Vec<f32> = m.iter().flatten().copied().collect();
            row(
                &format!("{case} generate_mean H={h} ({} patch)", h.div_ceil(64)),
                &got,
                &want.values,
            );
        }
        // analytic quantiles
        let levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.025, 0.975];
        let an = model.forecast_analytic(&groups, 64, &levels);
        let wq = get(&format!("{case}.q"));
        let mut gq: Vec<f32> = Vec::new();
        for a in &an {
            gq.extend(a.quantiles.iter().map(|&x| x as f32));
        }
        row(
            &format!("{case} analytic quantiles (first patch)"),
            &gq,
            &wq.values,
        );
        // statistical comparison of sampling: probability-integral-transform KS test of both sample sets against the
        // analytic mixture CDF (torch's random stream cannot be reproduced, so this is the right comparison)
        let ns = 2048usize;
        let seeds: Vec<u64> = (0..groups.len() as u64).map(|i| 1000 + i).collect();
        let sm = model.forecast_samples(&groups, 64, ns, &seeds);
        let tsamp = get(&format!("{case}.samples")); // [B,V,64,2048]
        let ks = |u: &mut Vec<f64>| {
            u.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let n = u.len() as f64;
            u.iter().enumerate().fold(0f64, |m, (i, &x)| {
                m.max((x - i as f64 / n).abs())
                    .max(((i + 1) as f64 / n - x).abs())
            })
        };
        let (mut ks_rust, mut ks_torch) = (Vec::new(), Vec::new());
        for (b, g) in groups.iter().enumerate() {
            let tr = model.debug_trace(g);
            for vi in 0..v {
                for j in 0..64 {
                    let o = (vi * 64 + j) * 24;
                    let f = |x: &[f32]| x.iter().map(|&a| f64::from(a)).collect::<Vec<f64>>();
                    let (df, ml, ms, pr) = (
                        f(&tr.df[o..o + 24]),
                        f(&tr.mloc[o..o + 24]),
                        f(&tr.mscale[o..o + 24]),
                        f(&tr.probs[o..o + 24]),
                    );
                    let mx = modelfold::cast::toto::Mixture {
                        df: &df,
                        loc: &ml,
                        scale: &ms,
                        prob: &pr,
                    };
                    let (al, asc) = (f64::from(tr.aff_loc[vi]), f64::from(tr.aff_scale[vi]));
                    let mut ur: Vec<f64> = sm[b]
                        .at(vi, j)
                        .iter()
                        .map(|&x| mx.cdf((f64::from(x) - al) / asc))
                        .collect();
                    let oo = ((b * v + vi) * 64 + j) * ns;
                    let mut ut: Vec<f64> = tsamp.values[oo..oo + ns]
                        .iter()
                        .map(|&x| mx.cdf((f64::from(x) - al) / asc))
                        .collect();
                    ks_rust.push(ks(&mut ur));
                    ks_torch.push(ks(&mut ut));
                }
            }
        }
        let summ = |k: &mut Vec<f64>| {
            k.sort_by(|x, y| x.partial_cmp(y).unwrap());
            (k[k.len() / 2], k[k.len() - 1])
        };
        let (rm, rx) = summ(&mut ks_rust);
        let (tm, tx) = summ(&mut ks_torch);
        println!(
            "{case} sampling KS vs analytic mixture CDF over {} (variate,step) cells, N={ns}: rust median {rm:.4} max {rx:.4} | torch median {tm:.4} max {tx:.4} (iid expectation: median 0.0183, max over {} cells ~0.045; 5% critical 0.030)",
            ks_rust.len(),
            ks_rust.len()
        );
    }
}
