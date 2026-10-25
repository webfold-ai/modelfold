//! kv_share — closed-form KV sharing fitted on a TRAINED Qwen2.5-0.5B (no retraining).
//!
//! Two sharing schemes from DeepSeek-V4.1-Flash (arXiv 2609.19969), which trains them from scratch,
//! re-expressed as one ridge fold each on a frozen checkpoint:
//!   * CED  — the bottom `L/2` layers are the encoder; every decoder layer's K,V are read from ONE
//!            shared latent of the encoder output `z = P·rms(x_{L/2})` through per-layer maps `W_l`.
//!            The cache keeps `k` numbers per token for ALL decoder layers.
//!   * CSA2 — a producer layer's K,V are reused by the next `g-1` layers through a per-layer map
//!            `A_l` (Reuse mode). The cache keeps one K,V per group.
//! Every map is a `FoldTrainer` solve on teacher-forced calibration activations; the latent is the
//! reduced-rank (CCA) projection. Free energy (profile Gaussian evidence) is printed next to the
//! held-out NLL so the two can be compared. Quality is measured by substituting the predicted K,V
//! into the real forward pass and scoring next-token NLL on files never used for fitting.
//!
//!   cargo run --release --example kv_share -- <model_dir> <corpus_list.txt> [cal_tokens] [eval_tokens]

use modelfold::data::safetensors::Checkpoint;
use modelfold::foldtrain::{chol_solve, cholesky};
use modelfold::tokenizer::Tokenizer;
use modelfold::{Cca, FoldTrainer};
use rayon::prelude::*;
use std::time::Instant;

const D: usize = 896;
const NH: usize = 14;
const NKV: usize = 2;
const HD: usize = 64;
const KVD: usize = NKV * HD; // 128
const FF: usize = 4864;
const NL: usize = 24;
const ENC: usize = 12; // encoder = layers 0..12, decoder = 12..24
const VOCAB: usize = 151_936;
const THETA: f32 = 1_000_000.0;
const EPS: f32 = 1e-6;

struct Layer {
    ln1: Vec<f32>,
    qw: Vec<f32>,
    qb: Vec<f32>,
    kw: Vec<f32>,
    kb: Vec<f32>,
    vw: Vec<f32>,
    vb: Vec<f32>,
    ow: Vec<f32>,
    ln2: Vec<f32>,
    gw: Vec<f32>,
    uw: Vec<f32>,
    dw: Vec<f32>,
}

struct Model {
    embed: Vec<f32>,
    layers: Vec<Layer>,
    norm: Vec<f32>,
}

fn load(dir: &str) -> Model {
    let ck = Checkpoint::open(dir).expect("open checkpoint");
    let t = |n: &str| ck.tensor(n).unwrap_or_else(|e| panic!("{n}: {e:?}")).values;
    let layers = (0..NL)
        .map(|i| {
            let p = format!("model.layers.{i}");
            Layer {
                ln1: t(&format!("{p}.input_layernorm.weight")),
                qw: t(&format!("{p}.self_attn.q_proj.weight")),
                qb: t(&format!("{p}.self_attn.q_proj.bias")),
                kw: t(&format!("{p}.self_attn.k_proj.weight")),
                kb: t(&format!("{p}.self_attn.k_proj.bias")),
                vw: t(&format!("{p}.self_attn.v_proj.weight")),
                vb: t(&format!("{p}.self_attn.v_proj.bias")),
                ow: t(&format!("{p}.self_attn.o_proj.weight")),
                ln2: t(&format!("{p}.post_attention_layernorm.weight")),
                gw: t(&format!("{p}.mlp.gate_proj.weight")),
                uw: t(&format!("{p}.mlp.up_proj.weight")),
                dw: t(&format!("{p}.mlp.down_proj.weight")),
            }
        })
        .collect();
    Model { embed: t("model.embed_tokens.weight"), layers, norm: t("model.norm.weight") }
}

/// `out[t] = W x[t] (+ b)` for `t` rows of width `din`, `W` row-major `[dout, din]`.
fn linear(x: &[f32], t: usize, din: usize, w: &[f32], b: Option<&[f32]>, dout: usize) -> Vec<f32> {
    let mut out = vec![0f32; t * dout];
    out.par_chunks_mut(dout).enumerate().for_each(|(r, o)| {
        let xr = &x[r * din..(r + 1) * din];
        for (j, oj) in o.iter_mut().enumerate() {
            let wr = &w[j * din..(j + 1) * din];
            let mut acc = [0f32; 8];
            for (xc, wc) in xr.chunks_exact(8).zip(wr.chunks_exact(8)) {
                for l in 0..8 {
                    acc[l] += xc[l] * wc[l];
                }
            }
            *oj = acc.iter().sum::<f32>() + b.map_or(0.0, |b| b[j]);
        }
    });
    out
}

fn rms(x: &[f32], w: Option<&[f32]>) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + EPS).sqrt();
    x.iter().enumerate().map(|(i, v)| v * s * w.map_or(1.0, |w| w[i])).collect()
}

fn rms_rows(x: &[f32], t: usize, w: Option<&[f32]>) -> Vec<f32> {
    let mut out = vec![0f32; t * D];
    out.par_chunks_mut(D).enumerate().for_each(|(r, o)| o.copy_from_slice(&rms(&x[r * D..(r + 1) * D], w)));
    out
}

fn rope(v: &mut [f32], pos: usize) {
    for i in 0..HD / 2 {
        let a = pos as f32 * THETA.powf(-2.0 * i as f32 / HD as f32);
        let (s, c) = a.sin_cos();
        let (x0, x1) = (v[i], v[i + HD / 2]);
        v[i] = x0 * c - x1 * s;
        v[i + HD / 2] = x1 * c + x0 * s;
    }
}

/// K,V recorded (pre-RoPE) per layer when `rec` is set; replaced when `over` is set.
fn layer_fwd(x: &mut Vec<f32>, t: usize, l: &Layer, over: Option<(&[f32], &[f32])>, rec: Option<(&mut Vec<f32>, &mut Vec<f32>)>) {
    let h = rms_rows(x, t, Some(&l.ln1));
    let mut q = linear(&h, t, D, &l.qw, Some(&l.qb), D);
    let (mut k, v) = match over {
        Some((k, v)) => (k.to_vec(), v.to_vec()),
        None => (linear(&h, t, D, &l.kw, Some(&l.kb), KVD), linear(&h, t, D, &l.vw, Some(&l.vb), KVD)),
    };
    if let Some((rk, rv)) = rec {
        rk.extend_from_slice(&k);
        rv.extend_from_slice(&v);
    }
    for p in 0..t {
        for hh in 0..NH {
            rope(&mut q[p * D + hh * HD..p * D + (hh + 1) * HD], p);
        }
        for hh in 0..NKV {
            rope(&mut k[p * KVD + hh * HD..p * KVD + (hh + 1) * HD], p);
        }
    }
    let scale = 1.0 / (HD as f32).sqrt();
    let mut att = vec![0f32; t * D];
    att.par_chunks_mut(D).enumerate().for_each(|(p, o)| {
        for hh in 0..NH {
            let kv = hh / (NH / NKV);
            let qh = &q[p * D + hh * HD..p * D + (hh + 1) * HD];
            let mut sc: Vec<f32> = (0..=p)
                .map(|s| qh.iter().zip(&k[s * KVD + kv * HD..s * KVD + (kv + 1) * HD]).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            let m = sc.iter().cloned().fold(f32::MIN, f32::max);
            let mut z = 0.0;
            for s in &mut sc {
                *s = (*s - m).exp();
                z += *s;
            }
            for (s, w) in sc.iter().enumerate() {
                let vh = &v[s * KVD + kv * HD..s * KVD + (kv + 1) * HD];
                for d in 0..HD {
                    o[hh * HD + d] += w / z * vh[d];
                }
            }
        }
    });
    let proj = linear(&att, t, D, &l.ow, None, D);
    for (a, b) in x.iter_mut().zip(&proj) {
        *a += b;
    }
    let h2 = rms_rows(x, t, Some(&l.ln2));
    let g = linear(&h2, t, D, &l.gw, None, FF);
    let u = linear(&h2, t, D, &l.uw, None, FF);
    let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
    let dn = linear(&a, t, FF, &l.dw, None, D);
    for (a, b) in x.iter_mut().zip(&dn) {
        *a += b;
    }
}

/// Mean next-token NLL (nats) of `ids` given final hidden `x`.
fn nll(m: &Model, x: &[f32], ids: &[usize]) -> (f64, usize) {
    let t = ids.len();
    let hn = rms_rows(x, t, Some(&m.norm));
    let tot: f64 = (0..t - 1)
        .into_par_iter()
        .map(|p| {
            let h = &hn[p * D..(p + 1) * D];
            let logits: Vec<f32> = (0..VOCAB).map(|v| m.embed[v * D..(v + 1) * D].iter().zip(h).map(|(a, b)| a * b).sum()).collect();
            let mx = logits.iter().cloned().fold(f32::MIN, f32::max);
            let lse = logits.iter().map(|l| ((l - mx) as f64).exp()).sum::<f64>().ln() + f64::from(mx);
            lse - f64::from(logits[ids[p + 1]])
        })
        .sum();
    (tot, t - 1)
}

fn embed_seq(m: &Model, ids: &[usize]) -> Vec<f32> {
    ids.iter().flat_map(|&i| m.embed[i * D..(i + 1) * D].to_vec()).collect()
}

/// Profile Gaussian free energy (bits) of a fitted ridge, from the accumulated statistics only.
fn profile_f(tr: &FoldTrainer, y_sq: &[f64], lambda: f64) -> f64 {
    let d = tr.aug_dim();
    let out = y_sq.len();
    let n = tr.count() as f64;
    let mut a = tr.drag().to_vec();
    for i in 0..d {
        a[i * d + i] += lambda;
    }
    let l = cholesky(&a, d);
    let logdet = 2.0 * (0..d).map(|i| l[i * d + i].ln()).sum::<f64>();
    let cross = tr.cross_term();
    let mut f = 0.0;
    for o in 0..out {
        let rhs: Vec<f64> = (0..d).map(|i| cross[i * out + o]).collect();
        let w = chol_solve(&l, &rhs, d);
        let ex: f64 = rhs.iter().zip(&w).map(|(p, q)| p * q).sum();
        let q = (y_sq[o] - ex).max(1e-9 * y_sq[o].max(1e-9));
        f += 0.5 * (n * (std::f64::consts::TAU * q / n).ln() + n + logdet - d as f64 * lambda.ln());
    }
    f / std::f64::consts::LN_2
}

/// Fit `y = W x + b` by one fold and pick λ on TRAIN only by profile free energy.
/// Returns `(weights [out, din], bias [out], F bits, λ)`.
fn fit_ridge_f(x: &[f32], y: &[f32], n: usize, din: usize, dout: usize) -> (Vec<f32>, Vec<f32>, f64, f64) {
    let mut tr = FoldTrainer::new(din, dout, 1.0, true);
    for (xc, yc) in x.chunks(4096 * din).zip(y.chunks(4096 * dout)) {
        tr.fold(xc, yc, xc.len() / din);
    }
    let mut y_sq = vec![0f64; dout];
    for r in y.chunks(dout) {
        for (o, v) in r.iter().enumerate() {
            y_sq[o] += f64::from(*v) * f64::from(*v);
        }
    }
    let d = tr.aug_dim();
    let scale = (0..d).map(|i| tr.drag()[i * d + i]).sum::<f64>() / d as f64;
    let mut best = (f64::INFINITY, scale.ln());
    for i in -12..=12 {
        let ll = scale.ln() + f64::from(i) * 1.0 - 9.0;
        let f = profile_f(&tr, &y_sq, ll.exp());
        if f < best.0 {
            best = (f, ll);
        }
    }
    let lam = best.1.exp();
    let h = tr.solve(Some(lam));
    let _ = n;
    (h.weight.iter().map(|&w| w as f32).collect(), h.bias.iter().map(|&b| b as f32).collect(), best.0, lam)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (dir, list) = (&args[1], &args[2]);
    let n_cal: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(24_000);
    let n_eval: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(6_144);
    const SEQ: usize = 512;
    let t0 = Instant::now();
    let m = load(dir);
    let tok = Tokenizer::from_file(&format!("{dir}/tokenizer.json"));
    eprintln!("loaded ({:.1}s)", t0.elapsed().as_secs_f64());

    // Files alternate calibration / held-out so no document is in both.
    let files: Vec<String> = std::fs::read_to_string(list).expect("corpus list").lines().map(String::from).collect();
    let (mut cal_ids, mut eval_ids) = (Vec::<usize>::new(), Vec::<usize>::new());
    for (i, f) in files.iter().enumerate() {
        let Ok(text) = std::fs::read_to_string(f) else { continue };
        let ids = tok.encode(&text);
        let dst = if i % 4 == 3 { &mut eval_ids } else { &mut cal_ids };
        if dst.len() < if i % 4 == 3 { n_eval } else { n_cal } {
            dst.extend(ids.into_iter().take(SEQ * 8));
        }
    }
    cal_ids.truncate(n_cal / SEQ * SEQ);
    eval_ids.truncate(n_eval / SEQ * SEQ);
    eprintln!("tokens: calibration {} held-out {}", cal_ids.len(), eval_ids.len());

    // ── calibration: teacher-forced K,V of every decoder layer and the encoder output ──
    let ndec = NL - ENC;
    let mut ctx = Vec::<f32>::new(); // rms(x_ENC) per token
    let mut tgt = vec![Vec::<f32>::new(); ndec]; // [K|V] per decoder layer per token (pre-RoPE)
    for seq in cal_ids.chunks(SEQ) {
        let mut x = embed_seq(&m, seq);
        for l in 0..ENC {
            layer_fwd(&mut x, SEQ, &m.layers[l], None, None);
        }
        ctx.extend(rms_rows(&x, SEQ, None));
        for l in ENC..NL {
            let (mut rk, mut rv) = (Vec::new(), Vec::new());
            layer_fwd(&mut x, SEQ, &m.layers[l], None, Some((&mut rk, &mut rv)));
            for p in 0..SEQ {
                tgt[l - ENC].extend_from_slice(&rk[p * KVD..(p + 1) * KVD]);
                tgt[l - ENC].extend_from_slice(&rv[p * KVD..(p + 1) * KVD]);
            }
        }
    }
    let n = cal_ids.len();
    eprintln!("calibration forward done ({:.1}s), {} rows", t0.elapsed().as_secs_f64(), n);

    // ── held-out: x_ENC per sequence cached once (layers < ENC never change) ──
    let evs: Vec<&[usize]> = eval_ids.chunks(SEQ).collect();
    let enc_out: Vec<Vec<f32>> = evs
        .iter()
        .map(|s| {
            let mut x = embed_seq(&m, s);
            for l in 0..ENC {
                layer_fwd(&mut x, SEQ, &m.layers[l], None, None);
            }
            x
        })
        .collect();

    // A scheme supplies, per decoder layer, replacement (K,V) for a held-out sequence, or None.
    let run = |name: &str, bytes_per_token: usize, f_bits: f64, subst: &dyn Fn(usize, &[f32], &[(Vec<f32>, Vec<f32>)]) -> Option<(Vec<f32>, Vec<f32>)>| {
        let (mut tot, mut cnt) = (0.0f64, 0usize);
        for (s, x0) in evs.iter().zip(&enc_out) {
            let mut x = x0.clone();
            let zin = rms_rows(&x, SEQ, None);
            // Reuse needs the producer's true K,V, which the forward records as it goes.
            let mut last: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
            for l in ENC..NL {
                let o = subst(l - ENC, &zin, &last);
                let (mut rk, mut rv) = (Vec::new(), Vec::new());
                match &o {
                    Some((k, v)) => layer_fwd(&mut x, SEQ, &m.layers[l], Some((k, v)), Some((&mut rk, &mut rv))),
                    None => layer_fwd(&mut x, SEQ, &m.layers[l], None, Some((&mut rk, &mut rv))),
                }
                last.push((rk, rv));
            }
            let (a, c) = nll(&m, &x, s);
            tot += a;
            cnt += c;
        }
        println!("| {name} | {bytes_per_token} | {:.4} | {:.4} | {} |", tot / cnt as f64, (tot / cnt as f64).exp(), if f_bits.is_nan() { "–".into() } else { format!("{f_bits:.0}") });
    };

    println!("# kv_share — Qwen2.5-0.5B, decoder = layers {ENC}..{NL}, calibration {n} tok, held-out {} tok\n", cnt_tokens(&evs));
    println!("| scheme | decoder KV bytes/token (bf16) | held-out NLL | ppl | train-only F (bits, sum over layers) |\n|---|---|---|---|---|");
    let base_bytes = ndec * 2 * KVD * 2;
    run("baseline (own K,V in every layer)", base_bytes, f64::NAN, &|_, _, _| None);

    // ── CED: shared latent of the encoder output ──
    let ctx_ref = &ctx;
    let tgt_ref = &tgt;
    let tgt_all: Vec<f32> = (0..n).flat_map(|r| (0..ndec).flat_map(move |l| tgt_row(tgt_ref, l, r)).collect::<Vec<_>>()).collect();
    for &k in &[896usize, 512, 256, 128, 64, 32] {
        let (proj, kdim): (Box<dyn Fn(&[f32]) -> Vec<f32> + Sync>, usize) = if k >= D {
            (Box::new(|x: &[f32]| x.to_vec()), D)
        } else {
            let mut cca = Cca::new(D, ndec * 2 * KVD);
            for r in 0..n {
                cca.fold(&ctx_ref[r * D..(r + 1) * D], &tgt_all[r * ndec * 2 * KVD..(r + 1) * ndec * 2 * KVD]);
            }
            let enc = cca.encoder(k, 512.min(ndec * 2 * KVD), 30, 1e-3);
            let kd = enc.dim();
            (Box::new(move |x: &[f32]| enc.project(x)), kd)
        };
        let z: Vec<f32> = (0..n).into_par_iter().flat_map_iter(|r| proj(&ctx_ref[r * D..(r + 1) * D])).collect();
        let (mut f_sum, mut maps) = (0.0, Vec::new());
        for l in 0..ndec {
            let y: Vec<f32> = (0..n).flat_map(|r| tgt_row(&tgt, l, r)).collect();
            let (w, b, f, _lam) = fit_ridge_f(&z, &y, n, kdim, 2 * KVD);
            f_sum += f;
            maps.push((w, b));
        }
        let name = format!("CED shared latent k={kdim}");
        let bytes = kdim * 2;
        run(&name, bytes, f_sum, &|l, zin, _| {
            let zz: Vec<f32> = (0..SEQ).into_par_iter().flat_map_iter(|r| proj(&zin[r * D..(r + 1) * D])).collect();
            let (w, b) = &maps[l];
            let out = linear(&zz, SEQ, kdim, w, Some(b), 2 * KVD);
            let (mut k_, mut v_) = (Vec::with_capacity(SEQ * KVD), Vec::with_capacity(SEQ * KVD));
            for p in 0..SEQ {
                k_.extend_from_slice(&out[p * 2 * KVD..p * 2 * KVD + KVD]);
                v_.extend_from_slice(&out[p * 2 * KVD + KVD..(p + 1) * 2 * KVD]);
            }
            Some((k_, v_))
        });
        eprintln!("CED k={kdim} done ({:.1}s)", t0.elapsed().as_secs_f64());
    }

    // ── CSA2-style Reuse: group producers, consumers read the producer's K,V through A_l ──
    for &g in &[2usize, 3, 4, 6, 12] {
        let mut maps: Vec<Option<(Vec<f32>, Vec<f32>)>> = Vec::new();
        let mut f_sum = 0.0;
        for l in 0..ndec {
            let p = l / g * g;
            if p == l {
                maps.push(None);
                continue;
            }
            let x: Vec<f32> = (0..n).flat_map(|r| tgt_row(&tgt, p, r)).collect();
            let y: Vec<f32> = (0..n).flat_map(|r| tgt_row(&tgt, l, r)).collect();
            let (w, b, f, _) = fit_ridge_f(&x, &y, n, 2 * KVD, 2 * KVD);
            f_sum += f;
            maps.push(Some((w, b)));
        }
        let producers = ndec.div_ceil(g);
        let name = format!("Reuse groups of {g} (producer K,V + per-layer map)");
        run(&name, producers * 2 * KVD * 2, f_sum, &|l, _, hist| {
            let (w, b) = maps[l].as_ref()?;
            let (pk, pv) = &hist[l / g * g];
            let mut x = Vec::with_capacity(SEQ * 2 * KVD);
            for p in 0..SEQ {
                x.extend_from_slice(&pk[p * KVD..(p + 1) * KVD]);
                x.extend_from_slice(&pv[p * KVD..(p + 1) * KVD]);
            }
            let out = linear(&x, SEQ, 2 * KVD, w, Some(b), 2 * KVD);
            let (mut k_, mut v_) = (Vec::with_capacity(SEQ * KVD), Vec::with_capacity(SEQ * KVD));
            for p in 0..SEQ {
                k_.extend_from_slice(&out[p * 2 * KVD..p * 2 * KVD + KVD]);
                v_.extend_from_slice(&out[p * 2 * KVD + KVD..(p + 1) * 2 * KVD]);
            }
            Some((k_, v_))
        });
        eprintln!("Reuse g={g} done ({:.1}s)", t0.elapsed().as_secs_f64());
    }
    println!("\nwall {:.0}s", t0.elapsed().as_secs_f64());
}

fn tgt_row(tgt: &[Vec<f32>], l: usize, r: usize) -> Vec<f32> {
    tgt[l][r * 2 * KVD..(r + 1) * 2 * KVD].to_vec()
}

fn cnt_tokens(evs: &[&[usize]]) -> usize {
    evs.iter().map(|s| s.len()).sum()
}
