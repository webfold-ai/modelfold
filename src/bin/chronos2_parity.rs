//! `chronos2_parity` — compare the native Chronos-2 forward pass with tensors dumped from the PyTorch reference
//! (`parity/dump_ref.py` -> `parity/ref.safetensors`).
//!
//! ```text
//! chronos2_parity --ref parity/ref.safetensors [--weights PATH] [--format f32|bf16|i8] [--threads N]
//! ```
//!
//! Stages are compared on the non-padded tokens only (the port never computes fully padded patches, see the
//! `cast::chronos2` docs). `rel` is `max|d| / max|ref|` (scale-relative); `relel` is the largest element-wise
//! `|d| / max(|ref|, 1e-3 * max|ref|)`.

#![allow(clippy::needless_range_loop, clippy::manual_is_multiple_of)]
use modelfold::cast::chronos2::{Chronos2, ForecastCfg, WeightFormat, D, NQ, P};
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
    let mut refp = "parity/ref.safetensors".to_string();
    let mut weights = "/home/user/mf-chronos2-w/model.safetensors".to_string();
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
    let model = Chronos2::load(&weights, fmt).unwrap_or_else(|e| panic!("{e}"));
    eprintln!(
        "loaded {:?} weights in {:.1}s ({} MB resident)",
        fmt,
        t0.elapsed().as_secs_f64(),
        model.weight_bytes() / (1 << 20)
    );
    let ck = Checkpoint::open(&refp).expect("open ref");
    let get = |n: &str| ck.tensor(n).unwrap_or_else(|e| panic!("{n}: {e}"));

    println!(
        "{:<40} {:>12} {:>12} {:>12} {:>12}",
        "stage", "max_abs", "rel(scale)", "max_relel", "mean_abs"
    );
    let row = |name: &str, got: &[f32], want: &[f32]| {
        let (a, r, e, m) = diff(got, want);
        println!("{name:<40} {a:>12.3e} {r:>12.3e} {e:>12.3e} {m:>12.3e}");
    };

    // encoder-level cases: A (3 independent), B (one group of 3), C (ETT1 7-variate group, ctx 2000), D (ragged+NaN, groups {0,1},{2}), E (len 37)
    for case in ["A", "B", "C", "D", "E"] {
        let ctx = get(&format!("{case}.context"));
        let gids = get(&format!("{case}.group_ids")).values;
        let meta = get(&format!("{case}.meta")).values;
        let (n_out, l) = (meta[0] as usize, meta[1] as usize);
        let nb = ctx.shape[0];
        // groups in order of first appearance
        let mut order: Vec<i64> = Vec::new();
        for &g in &gids {
            if !order.contains(&(g as i64)) {
                order.push(g as i64);
            }
        }
        let mut members: Vec<usize> = Vec::new(); // batch row of each member, group-major
        let mut groups: Vec<Vec<&[f32]>> = Vec::new();
        for &g in &order {
            let mut gv = Vec::new();
            for b in 0..nb {
                if gids[b] as i64 == g {
                    members.push(b);
                    gv.push(&ctx.values[b * l..(b + 1) * l]);
                }
            }
            groups.push(gv);
        }
        let (tr, quant) = model.debug_encode(&groups, n_out, 8192);
        let n_ctx_b = l.div_ceil(P);
        let g_ref = n_ctx_b + 1 + n_out;
        let embed_ctx = get(&format!("{case}.embed_all"));
        let embed_fut = get(&format!("{case}.embed_fut"));
        let refs: Vec<(String, Vec<f32>)> = {
            let mut v = Vec::new();
            for name in [
                "block0", "block5", "block11", "time0", "group0", "time5", "group5",
            ] {
                v.push((name.to_string(), get(&format!("{case}.{name}")).values));
            }
            v
        };
        // gather helper: my rows of member k, compared against ref [batch row b][grid idx]
        let mut stages: Vec<(String, Vec<f32>, Vec<f32>)> = Vec::new(); // (name, got, want)
        let mut off = 0usize;
        let mut acc: std::collections::BTreeMap<String, (Vec<f32>, Vec<f32>)> = Default::default();
        for (k, &b) in members.iter().enumerate() {
            let rows = tr.member_rows[k];
            for r in 0..rows {
                let from_end = tr.from_end[k][r];
                let gi = g_ref - 1 - from_end;
                let reg = from_end == n_out;
                // embeddings (REG skipped)
                if !reg {
                    let want: &[f32] = if from_end < n_out {
                        let t = n_out - 1 - from_end;
                        &embed_fut.values[(b * n_out + t) * D..(b * n_out + t + 1) * D]
                    } else {
                        let t = gi; // context patch index in the batch grid
                        &embed_ctx.values[(b * n_ctx_b + t) * D..(b * n_ctx_b + t + 1) * D]
                    };
                    let e = acc.entry("embed".into()).or_default();
                    e.0.extend_from_slice(&tr.embed[(off + r) * D..(off + r + 1) * D]);
                    e.1.extend_from_slice(want);
                }
                let mine =
                    |blk: &Vec<f32>| -> Vec<f32> { blk[(off + r) * D..(off + r + 1) * D].to_vec() };
                for (name, want) in &refs {
                    let got_t: Option<Vec<f32>> = match name.as_str() {
                        "block0" => Some(mine(&tr.blocks[0])),
                        "block5" => Some(mine(&tr.blocks[5])),
                        "block11" => {
                            if from_end < n_out {
                                Some(mine(&tr.blocks[11]))
                            } else {
                                None
                            }
                        }
                        "time0" => tr.time_out.iter().find(|t| t.0 == 0).map(|t| mine(&t.1)),
                        "group0" => tr.group_out.iter().find(|t| t.0 == 0).map(|t| mine(&t.1)),
                        "time5" => tr.time_out.iter().find(|t| t.0 == 5).map(|t| mine(&t.1)),
                        "group5" => tr.group_out.iter().find(|t| t.0 == 5).map(|t| mine(&t.1)),
                        _ => None,
                    };
                    if let Some(g) = got_t {
                        let e = acc.entry(name.clone()).or_default();
                        e.0.extend_from_slice(&g);
                        e.1.extend_from_slice(
                            &want[(b * g_ref + gi) * D..(b * g_ref + gi + 1) * D],
                        );
                    }
                }
            }
            off += rows;
        }
        for (name, (g, w)) in acc {
            stages.push((name, g, w));
        }
        let order_names = [
            "embed", "block0", "time0", "group0", "block5", "time5", "group5", "block11",
        ];
        for n in order_names {
            if let Some((name, g, w)) = stages.iter().find(|s| s.0 == n) {
                row(&format!("{case} {name}"), g, w);
            }
        }
        // final_ln / head on future rows
        let fln = get(&format!("{case}.final_ln")).values;
        let head = get(&format!("{case}.head")).values;
        let mut gl = Vec::new();
        let mut wl = Vec::new();
        let mut gh = Vec::new();
        let mut wh = Vec::new();
        for (k, &b) in members.iter().enumerate() {
            for t in 0..n_out {
                let gi = g_ref - n_out + t;
                wl.extend_from_slice(&fln[(b * g_ref + gi) * D..(b * g_ref + gi + 1) * D]);
                wh.extend_from_slice(&head[(b * n_out + t) * NQ * P..(b * n_out + t + 1) * NQ * P]);
                gl.extend_from_slice(&tr.final_ln[(k * n_out + t) * D..(k * n_out + t + 1) * D]);
                gh.extend_from_slice(
                    &tr.head[(k * n_out + t) * NQ * P..(k * n_out + t + 1) * NQ * P],
                );
            }
        }
        row(&format!("{case} final_ln"), &gl, &wl);
        row(&format!("{case} head (normalised)"), &gh, &wh);
        // de-normalised quantiles vs ref [b, 21, n_out*16]
        let q = get(&format!("{case}.quant")).values;
        let mut gq = Vec::new();
        let mut wq = Vec::new();
        for (k, &b) in members.iter().enumerate() {
            for qi in 0..NQ {
                for s in 0..n_out * P {
                    gq.push(quant[k][s][qi]);
                    wq.push(q[(b * NQ + qi) * n_out * P + s]);
                }
            }
        }
        row(&format!("{case} quantiles (21ch, input units)"), &gq, &wq);
    }

    // pipeline-level (what the GIFT runner calls)
    let cfg = ForecastCfg::default();
    {
        let c0 = get("F.ctx0").values;
        let c1 = get("F.ctx1").values;
        let c2 = get("F.ctx2").values;
        let groups: Vec<Vec<&[f32]>> = vec![vec![&c0, &c1], vec![&c2]];
        let out = model.forecast(&groups, 20, &cfg).expect("forecast");
        let want = get("F.pipe_quant").values; // [3, 20, 21]
        let got: Vec<f32> = out
            .iter()
            .flat_map(|g| {
                g.iter()
                    .flat_map(|m| m.iter().flat_map(|r| r.iter().copied()))
            })
            .collect();
        row("F forecast h=20 (groups {a,b},{c})", &got, &want);
    }
    {
        let c0 = get("G.ctx0").values;
        let c1 = get("G.ctx1").values;
        let groups: Vec<Vec<&[f32]>> = vec![vec![&c0], vec![&c1]];
        let t = std::time::Instant::now();
        let out = model.forecast(&groups, 1100, &cfg).expect("forecast");
        eprintln!(
            "long horizon forecast took {:.1}s",
            t.elapsed().as_secs_f64()
        );
        let want = get("G.pipe_quant").values; // [2, 1100, 21]
        let got: Vec<f32> = out
            .iter()
            .flat_map(|g| {
                g.iter()
                    .flat_map(|m| m.iter().flat_map(|r| r.iter().copied()))
            })
            .collect();
        row("G forecast h=1100 (long-horizon unroll)", &got, &want);
        let n = 1100 * NQ;
        row(
            "G series0 steps 0..1024 (first pass)",
            &got[..1024 * NQ],
            &want[..1024 * NQ],
        );
        row(
            "G series0 steps 1024..1100 (unrolled)",
            &got[1024 * NQ..n],
            &want[1024 * NQ..n],
        );
    }
}
