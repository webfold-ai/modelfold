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
/// Sequence length for calibration and evaluation (env KV_SEQ, default 512).
fn seq() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("KV_SEQ").ok().and_then(|s| s.parse().ok()).unwrap_or(512))
}

/// Keys within `WIN` positions of the query use their TRUE K,V instead of the reconstruction (the
/// parabolic / hybrid face: an exact local window plus a compressed global latent). 0 = no window.
static WIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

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
fn layer_fwd(x: &mut Vec<f32>, t: usize, l: &Layer, over: Option<(&[f32], &[f32])>, rec: Option<(&mut Vec<f32>, &mut Vec<f32>)>, qsq: Option<&mut Vec<f64>>) {
    let h = rms_rows(x, t, Some(&l.ln1));
    let mut q = linear(&h, t, D, &l.qw, Some(&l.qb), D);
    if let Some(s) = qsq {
        for row in q.chunks(D) {
            for (a, v) in s.iter_mut().zip(row) {
                *a += f64::from(*v) * f64::from(*v);
            }
        }
    }
    let win = WIN.load(std::sync::atomic::Ordering::Relaxed);
    let mut truth = (over.is_some() && win > 0).then(|| (linear(&h, t, D, &l.kw, Some(&l.kb), KVD), linear(&h, t, D, &l.vw, Some(&l.vb), KVD)));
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
        if let Some((kt, _)) = truth.as_mut() {
            for hh in 0..NKV {
                rope(&mut kt[p * KVD + hh * HD..p * KVD + (hh + 1) * HD], p);
            }
        }
    }
    let scale = 1.0 / (HD as f32).sqrt();
    let mut att = vec![0f32; t * D];
    att.par_chunks_mut(D).enumerate().for_each(|(p, o)| {
        for hh in 0..NH {
            let kv = hh / (NH / NKV);
            let qh = &q[p * D + hh * HD..p * D + (hh + 1) * HD];
            let mut sc: Vec<f32> = (0..=p)
                .map(|s| {
                    let ksrc = match &truth {
                        Some((kt, _)) if p - s < win => kt,
                        _ => &k,
                    };
                    qh.iter().zip(&ksrc[s * KVD + kv * HD..s * KVD + (kv + 1) * HD]).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let m = sc.iter().cloned().fold(f32::MIN, f32::max);
            let mut z = 0.0;
            for s in &mut sc {
                *s = (*s - m).exp();
                z += *s;
            }
            for (s, w) in sc.iter().enumerate() {
                let vsrc = match &truth {
                    Some((_, vt)) if p - s < win => vt,
                    _ => &v,
                };
                let vh = &vsrc[s * KVD + kv * HD..s * KVD + (kv + 1) * HD];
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
            dst.extend(ids.into_iter().take(seq() * 8));
        }
    }
    cal_ids.truncate(n_cal / seq() * seq());
    eval_ids.truncate(n_eval / seq() * seq());
    eprintln!("tokens: calibration {} held-out {}", cal_ids.len(), eval_ids.len());

    // ── calibration: teacher-forced K,V of every decoder layer and the encoder output ──
    let ndec = NL - ENC;
    let mut ctx = Vec::<f32>::new(); // rms(x_ENC) per token
    let mut tgt = vec![Vec::<f32>::new(); ndec]; // [K|V] per decoder layer per token (pre-RoPE)
    let mut qsq = vec![vec![0f64; D]; ndec]; // per decoder layer: sum of q^2 per dim (pre-RoPE)
    for sq in cal_ids.chunks(seq()) {
        let mut x = embed_seq(&m, sq);
        for l in 0..ENC {
            layer_fwd(&mut x, seq(), &m.layers[l], None, None, None);
        }
        ctx.extend(rms_rows(&x, seq(), None));
        for l in ENC..NL {
            let (mut rk, mut rv) = (Vec::new(), Vec::new());
            layer_fwd(&mut x, seq(), &m.layers[l], None, Some((&mut rk, &mut rv)), Some(&mut qsq[l - ENC]));
            for p in 0..seq() {
                tgt[l - ENC].extend_from_slice(&rk[p * KVD..(p + 1) * KVD]);
                tgt[l - ENC].extend_from_slice(&rv[p * KVD..(p + 1) * KVD]);
            }
        }
    }
    let n = cal_ids.len();
    eprintln!("calibration forward done ({:.1}s), {} rows", t0.elapsed().as_secs_f64(), n);

    // ── held-out: x_ENC per sequence cached once (layers < ENC never change) ──
    let evs: Vec<&[usize]> = eval_ids.chunks(seq()).collect();
    let enc_out: Vec<Vec<f32>> = evs
        .iter()
        .map(|s| {
            let mut x = embed_seq(&m, s);
            for l in 0..ENC {
                layer_fwd(&mut x, seq(), &m.layers[l], None, None, None);
            }
            x
        })
        .collect();

    // A scheme supplies, per decoder layer, replacement (K,V) for a held-out sequence, or None.
    let run = |name: &str, bytes_per_token: usize, f_bits: f64, subst: &dyn Fn(usize, &[f32], &[(Vec<f32>, Vec<f32>)]) -> Option<(Vec<f32>, Vec<f32>)>| {
        let (mut tot, mut cnt) = (0.0f64, 0usize);
        for (s, x0) in evs.iter().zip(&enc_out) {
            let mut x = x0.clone();
            let zin = rms_rows(&x, seq(), None);
            // Reuse needs the producer's true K,V, which the forward records as it goes.
            let mut last: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
            for l in ENC..NL {
                let o = subst(l - ENC, &zin, &last);
                let (mut rk, mut rv) = (Vec::new(), Vec::new());
                match &o {
                    Some((k, v)) => layer_fwd(&mut x, seq(), &m.layers[l], Some((k, v)), Some((&mut rk, &mut rv)), None),
                    None => layer_fwd(&mut x, seq(), &m.layers[l], None, Some((&mut rk, &mut rv)), None),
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
    if std::env::var("KV_ONLY_RRR").is_err() {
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
            let zz: Vec<f32> = (0..seq()).into_par_iter().flat_map_iter(|r| proj(&zin[r * D..(r + 1) * D])).collect();
            let (w, b) = &maps[l];
            let out = linear(&zz, seq(), kdim, w, Some(b), 2 * KVD);
            let (mut k_, mut v_) = (Vec::with_capacity(seq() * KVD), Vec::with_capacity(seq() * KVD));
            for p in 0..seq() {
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
            let mut x = Vec::with_capacity(seq() * 2 * KVD);
            for p in 0..seq() {
                x.extend_from_slice(&pk[p * KVD..(p + 1) * KVD]);
                x.extend_from_slice(&pv[p * KVD..(p + 1) * KVD]);
            }
            let out = linear(&x, seq(), 2 * KVD, w, Some(b), 2 * KVD);
            let (mut k_, mut v_) = (Vec::with_capacity(seq() * KVD), Vec::with_capacity(seq() * KVD));
            for p in 0..seq() {
                k_.extend_from_slice(&out[p * 2 * KVD..p * 2 * KVD + KVD]);
                v_.extend_from_slice(&out[p * 2 * KVD + KVD..(p + 1) * 2 * KVD]);
            }
            Some((k_, v_))
        });
        eprintln!("Reuse g={g} done ({:.1}s)", t0.elapsed().as_secs_f64());
    }
    }
    if std::env::var("KV_SKIP_RRR").is_err() {
        rrr_experiments(&m, &ctx, &tgt, &qsq, n, ndec, &run);
    }
    if std::env::var("KV_CCA_Q").is_ok() {
        cca_quant(&ctx, &tgt, n, ndec, &run);
    }
    println!("\nwall {:.0}s", t0.elapsed().as_secs_f64());
}

fn tgt_row(tgt: &[Vec<f32>], l: usize, r: usize) -> Vec<f32> {
    tgt[l][r * 2 * KVD..(r + 1) * 2 * KVD].to_vec()
}

fn cnt_tokens(evs: &[&[usize]]) -> usize {
    evs.iter().map(|s| s.len()).sum()
}

// ───────────────────── importance-weighted reduced-rank latent + variable-bit codebooks ─────────────────────
// CCA whitens the targets, which gives every K/V direction equal weight. Attention does not: a key
// direction matters in proportion to the query variance along it, a value direction in proportion to
// the o_proj column norm that reads it. Reduced-rank regression in that DIAGONAL metric is
//   B  = ridge(x -> sqrt(w) * [K|V])           (one fold)
//   Vk = top-k eigenvectors of B Sigma_x B^T   (best rank-k fit in the Sigma_x metric)
//   z  = Vk^T B x                              (the cache; dimensions come out ordered by eigenvalue,
//                                               so any prefix of z is itself a valid latent: Matryoshka)
// and the decoder maps are then refit per layer in the ORIGINAL (unweighted) K,V coordinates.
// Variable precision: reverse water-filling assigns each latent dimension a level count from its
// variance (0 levels = the mean, 3 levels = ternary), and a per-dimension Lloyd-Max codebook is fitted
// on the calibration latents. Cost is log2(levels) bits per dimension, packed.

type Subst<'a> = &'a dyn Fn(usize, &[f32], &[(Vec<f32>, Vec<f32>)]) -> Option<(Vec<f32>, Vec<f32>)>;
type RunFn<'a> = &'a dyn Fn(&str, usize, f64, Subst<'_>);

fn importance(m: &Model, qsq: &[Vec<f64>], n: usize, ndec: usize) -> Vec<f32> {
    let grp = NH / NKV;
    let mut w = vec![0f32; ndec * 2 * KVD];
    for l in 0..ndec {
        let ow = &m.layers[ENC + l].ow;
        let (mut ks, mut vs) = (vec![0f64; KVD], vec![0f64; KVD]);
        for g in 0..NKV {
            for d in 0..HD {
                for hh in g * grp..(g + 1) * grp {
                    ks[g * HD + d] += qsq[l][hh * HD + d] / n as f64 / HD as f64;
                    vs[g * HD + d] += (0..D).map(|o| f64::from(ow[o * D + hh * HD + d]).powi(2)).sum::<f64>();
                }
            }
        }
        let (km, vm) = (ks.iter().sum::<f64>() / KVD as f64, vs.iter().sum::<f64>() / KVD as f64);
        for j in 0..KVD {
            w[l * 2 * KVD + j] = (ks[j] / km) as f32;
            w[l * 2 * KVD + KVD + j] = (vs[j] / vm) as f32;
        }
    }
    w
}

/// Symmetric eigendecomposition by cyclic Jacobi. Returns (eigenvalues, eigenvectors as columns).
fn jacobi(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..12 {
        let off: f64 = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j].powi(2)).sum();
        if off < 1e-18 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let th = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

/// Top-`kmax` reduced-rank projection `P [kmax, D]` of `ctx -> y` in the Sigma_x metric.
fn rrr_projection(ctx: &[f32], y: &[f32], n: usize, dy: usize, kmax: usize) -> Vec<f32> {
    let (bw, _, _, _) = fit_ridge_f(ctx, y, n, D, dy); // [dy, D]
    let mut mean = vec![0f64; D];
    for r in ctx.chunks(D) {
        for (m_, v) in mean.iter_mut().zip(r) {
            *m_ += f64::from(*v) / n as f64;
        }
    }
    let mut sx = vec![0f64; D * D];
    let rows: Vec<&[f32]> = ctx.chunks(D).collect();
    sx.par_chunks_mut(D).enumerate().for_each(|(i, row)| {
        for r in &rows {
            let xi = f64::from(r[i]) - mean[i];
            for j in 0..D {
                row[j] += xi * (f64::from(r[j]) - mean[j]);
            }
        }
        for v in row.iter_mut() {
            *v /= n as f64;
        }
    });
    let b: Vec<f64> = bw.iter().map(|&v| f64::from(v)).collect();
    // S = B Sx  [dy, D];  G = S B^T  [dy, dy]
    let mut s = vec![0f64; dy * D];
    s.par_chunks_mut(D).enumerate().for_each(|(o, row)| {
        for i in 0..D {
            let bi = b[o * D + i];
            for j in 0..D {
                row[j] += bi * sx[i * D + j];
            }
        }
    });
    let mut g = vec![0f64; dy * dy];
    g.par_chunks_mut(dy).enumerate().for_each(|(o, row)| {
        for p in 0..dy {
            row[p] = (0..D).map(|j| s[o * D + j] * b[p * D + j]).sum();
        }
    });
    drop(s);
    // subspace iteration
    let mcols = kmax + 16;
    let mut rng = Rng(0x5EED_0123);
    let mut v: Vec<f64> = (0..dy * mcols).map(|_| rng.unit() - 0.5).collect(); // [dy, mcols]
    let orth = |v: &mut Vec<f64>| {
        for c in 0..mcols {
            for p in 0..c {
                let dot: f64 = (0..dy).map(|r| v[r * mcols + c] * v[r * mcols + p]).sum();
                for r in 0..dy {
                    v[r * mcols + c] -= dot * v[r * mcols + p];
                }
            }
            let nrm = (0..dy).map(|r| v[r * mcols + c].powi(2)).sum::<f64>().sqrt().max(1e-300);
            for r in 0..dy {
                v[r * mcols + c] /= nrm;
            }
        }
    };
    orth(&mut v);
    let matmul_g = |v: &[f64]| -> Vec<f64> {
        let mut w = vec![0f64; dy * mcols];
        w.par_chunks_mut(mcols).enumerate().for_each(|(r, row)| {
            for p in 0..dy {
                let gp = g[r * dy + p];
                for c in 0..mcols {
                    row[c] += gp * v[p * mcols + c];
                }
            }
        });
        w
    };
    for _ in 0..14 {
        v = matmul_g(&v);
        orth(&mut v);
    }
    // Rayleigh-Ritz
    let gv = matmul_g(&v);
    let mut h = vec![0f64; mcols * mcols];
    for a in 0..mcols {
        for c in 0..mcols {
            h[a * mcols + c] = (0..dy).map(|r| v[r * mcols + a] * gv[r * mcols + c]).sum();
        }
    }
    let (ev, u) = jacobi(&mut h, mcols);
    let mut order: Vec<usize> = (0..mcols).collect();
    order.sort_by(|&a, &c| ev[c].partial_cmp(&ev[a]).unwrap());
    eprintln!("rrr: top eigenvalues {:?} ... k-th {:.3e}", &order.iter().take(4).map(|&i| ev[i]).collect::<Vec<_>>(), ev[order[kmax - 1]]);
    // P = Vk^T B,  Vk = V U[:, order[..kmax]]  -> [kmax, D]
    let mut p = vec![0f32; kmax * D];
    for (row, &col) in order.iter().take(kmax).enumerate() {
        let vk: Vec<f64> = (0..dy).map(|r| (0..mcols).map(|c| v[r * mcols + c] * u[c * mcols + col]).sum()).collect();
        for i in 0..D {
            p[row * D + i] = (0..dy).map(|o| vk[o] * b[o * D + i]).sum::<f64>() as f32;
        }
    }
    p
}

fn lloyd(col: &[f32], levels: usize) -> Vec<f32> {
    if levels <= 1 {
        return vec![col.iter().sum::<f32>() / col.len() as f32];
    }
    let mut s = col.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut c: Vec<f32> = (0..levels).map(|i| s[((2 * i + 1) * s.len() / (2 * levels)).min(s.len() - 1)]).collect();
    for _ in 0..25 {
        let (mut sum, mut cnt) = (vec![0f64; levels], vec![0usize; levels]);
        for &v in &s {
            let j = nearest(&c, v);
            sum[j] += f64::from(v);
            cnt[j] += 1;
        }
        for j in 0..levels {
            if cnt[j] > 0 {
                c[j] = (sum[j] / cnt[j] as f64) as f32;
            }
        }
        c.sort_by(|a, b| a.partial_cmp(b).unwrap());
    }
    c
}

fn nearest(c: &[f32], v: f32) -> usize {
    let i = c.partition_point(|&x| x < v);
    if i == 0 {
        0
    } else if i == c.len() || (v - c[i - 1]) <= (c[i] - v) {
        i - 1
    } else {
        i
    }
}

/// Reverse water-filling: level count per dimension for a total bit budget.
fn waterfill(var: &[f64], budget_bits: f64) -> Vec<usize> {
    let bits_at = |ld: f64| -> Vec<f64> { var.iter().map(|v| (0.5 * (v.max(1e-30).ln() - ld) / std::f64::consts::LN_2).clamp(0.0, 8.0)).collect() };
    let (mut lo, mut hi) = (-60.0f64, 60.0f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if bits_at(mid).iter().sum::<f64>() > budget_bits {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    bits_at(hi).iter().map(|b| 2f64.powf(*b).round().max(1.0) as usize).collect()
}

fn quantize_rows(z: &[f32], k: usize, books: &[Vec<f32>]) -> Vec<f32> {
    z.chunks(k)
        .flat_map(|r| r.iter().enumerate().map(|(j, &v)| books[j][nearest(&books[j], v)]).collect::<Vec<_>>())
        .collect()
}

fn rrr_experiments(m: &Model, ctx: &[f32], tgt: &[Vec<f32>], qsq: &[Vec<f64>], n: usize, ndec: usize, run: RunFn<'_>) {
    let dy = ndec * 2 * KVD;
    let w = importance(m, qsq, n, ndec);
    let y_full: Vec<f32> = (0..n).flat_map(|r| (0..ndec).flat_map(move |l| tgt_row(tgt, l, r)).collect::<Vec<_>>()).collect();
    let kmax = 512usize;
    for (label, weighted) in [("importance-weighted RRR", true), ("unweighted RRR", false)] {
        let t = Instant::now();
        let ys: Vec<f32> = if weighted { y_full.chunks(dy).flat_map(|r| r.iter().zip(&w).map(|(v, wi)| v * wi.sqrt()).collect::<Vec<_>>()).collect() } else { y_full.clone() };
        let p = rrr_projection(ctx, &ys, n, dy, kmax);
        drop(ys);
        eprintln!("{label}: projection fitted ({:.0}s)", t.elapsed().as_secs_f64());
        let z_full: Vec<f32> = linear(ctx, n, D, &p, None, kmax);
        let fit_maps = |zk: &[f32], k: usize| -> (Vec<(Vec<f32>, Vec<f32>)>, f64) {
            let mut f_sum = 0.0;
            let maps = (0..ndec)
                .map(|l| {
                    let y: Vec<f32> = (0..n).flat_map(|r| tgt_row(tgt, l, r)).collect();
                    let (wt, b, f, _) = fit_ridge_f(zk, &y, n, k, 2 * KVD);
                    f_sum += f;
                    (wt, b)
                })
                .collect();
            (maps, f_sum)
        };
        let sub = |maps: &Vec<(Vec<f32>, Vec<f32>)>, k: usize, p: &Vec<f32>, books: Option<&Vec<Vec<f32>>>| {
            let maps = maps.clone();
            let pk = p[..k * D].to_vec();
            let books = books.cloned();
            move |l: usize, zin: &[f32], _: &[(Vec<f32>, Vec<f32>)]| -> Option<(Vec<f32>, Vec<f32>)> {
                let mut z = linear(zin, seq(), D, &pk, None, k);
                if let Some(b) = &books {
                    z = quantize_rows(&z, k, b);
                }
                let (wt, bi) = &maps[l];
                let out = linear(&z, seq(), k, wt, Some(bi), 2 * KVD);
                let (mut k_, mut v_) = (Vec::with_capacity(seq() * KVD), Vec::with_capacity(seq() * KVD));
                for q in 0..seq() {
                    k_.extend_from_slice(&out[q * 2 * KVD..q * 2 * KVD + KVD]);
                    v_.extend_from_slice(&out[q * 2 * KVD + KVD..(q + 1) * 2 * KVD]);
                }
                Some((k_, v_))
            }
        };
        for &k in &[512usize, 256, 128, 64] {
            let zk: Vec<f32> = z_full.chunks(kmax).flat_map(|r| r[..k].to_vec()).collect();
            let (maps, f) = fit_maps(&zk, k);
            let s = sub(&maps, k, &p, None);
            run(&format!("{label}, prefix k={k}, bf16"), k * 2, f, &s);
            eprintln!("{label} k={k} done ({:.0}s)", t.elapsed().as_secs_f64());
        }
        if weighted {
            // variable precision on the 512-dim Matryoshka latent
            let var: Vec<f64> = (0..kmax)
                .map(|j| {
                    let mu = (0..n).map(|r| f64::from(z_full[r * kmax + j])).sum::<f64>() / n as f64;
                    (0..n).map(|r| (f64::from(z_full[r * kmax + j]) - mu).powi(2)).sum::<f64>() / n as f64
                })
                .collect();
            for &bits in &[4096.0f64, 2048.0, 1024.0, 768.0, 512.0, 384.0, 256.0] {
                let lv = waterfill(&var, bits);
                let books: Vec<Vec<f32>> = (0..kmax).map(|j| lloyd(&(0..n).map(|r| z_full[r * kmax + j]).collect::<Vec<_>>(), lv[j])).collect();
                let zq = quantize_rows(&z_full, kmax, &books);
                let (maps, f) = fit_maps(&zq, kmax);
                let used: f64 = lv.iter().map(|&l| (l as f64).log2()).sum();
                let live = lv.iter().filter(|&&l| l > 1).count();
                let tern = lv.iter().filter(|&&l| l == 3).count();
                let s = sub(&maps, kmax, &p, Some(&books));
                run(&format!("importance RRR k=512, water-filled {bits:.0} bits ({live} live dims, {tern} ternary)"), (used / 8.0).ceil() as usize, f, &s);
                eprintln!("quant {bits} done ({:.0}s)", t.elapsed().as_secs_f64());
            }
        }
    }
}

/// Same water-filled Lloyd quantisation, applied to the CCA latent (the better base in run 1).
fn cca_quant(ctx: &[f32], tgt: &[Vec<f32>], n: usize, ndec: usize, run: RunFn<'_>) {
    let dy = ndec * 2 * KVD;
    let kmax = 512usize;
    let t = Instant::now();
    let y_full: Vec<f32> = (0..n).flat_map(|r| (0..ndec).flat_map(move |l| tgt_row(tgt, l, r)).collect::<Vec<_>>()).collect();
    let mut cca = Cca::new(D, dy);
    for r in 0..n {
        cca.fold(&ctx[r * D..(r + 1) * D], &y_full[r * dy..(r + 1) * dy]);
    }
    let enc = cca.encoder(kmax, 512.min(dy), 30, 1e-3);
    let k = enc.dim();
    eprintln!("cca latent: dim {k} ({:.0}s)", t.elapsed().as_secs_f64());
    let z_full: Vec<f32> = (0..n).into_par_iter().flat_map_iter(|r| enc.project(&ctx[r * D..(r + 1) * D])).collect();
    // Whitened latents have unit variance in every dimension, so variance carries no allocation signal;
    // what differs is how much each canonical dimension predicts the K,V: its squared correlation.
    let var: Vec<f64> = enc.correlations().iter().take(k).map(|r| (r * r).max(1e-12)).collect();
    eprintln!("cca rho^2: first {:.3} median {:.3} last {:.4}", var[0], var[k / 2], var[k - 1]);
    let budgets: Vec<f64> = if std::env::var("KV_WINS").is_ok() { vec![1024.0, 512.0] } else { vec![2048.0, 1024.0, 768.0, 512.0, 384.0, 256.0, 128.0, 64.0] };
    for &bits in &budgets {
        let lv = waterfill(&var, bits);
        let books: Vec<Vec<f32>> = (0..k).map(|j| lloyd(&(0..n).map(|r| z_full[r * k + j]).collect::<Vec<_>>(), lv[j])).collect();
        let zq = quantize_rows(&z_full, k, &books);
        let mut f_sum = 0.0;
        let maps: Vec<(Vec<f32>, Vec<f32>)> = (0..ndec)
            .map(|l| {
                let y: Vec<f32> = (0..n).flat_map(|r| tgt_row(tgt, l, r)).collect();
                let (wt, b, f, _) = fit_ridge_f(&zq, &y, n, k, 2 * KVD);
                f_sum += f;
                (wt, b)
            })
            .collect();
        let used: f64 = lv.iter().map(|&l| (l as f64).log2()).sum();
        let live = lv.iter().filter(|&&l| l > 1).count();
        let tern = lv.iter().filter(|&&l| l == 3).count();
        let encr = &enc;
        let sub = |l: usize, zin: &[f32], _: &[(Vec<f32>, Vec<f32>)]| -> Option<(Vec<f32>, Vec<f32>)> {
            let z: Vec<f32> = (0..seq()).into_par_iter().flat_map_iter(|r| encr.project(&zin[r * D..(r + 1) * D])).collect();
            let z = quantize_rows(&z, k, &books);
            let (wt, bi) = &maps[l];
            let out = linear(&z, seq(), k, wt, Some(bi), 2 * KVD);
            let (mut k_, mut v_) = (Vec::with_capacity(seq() * KVD), Vec::with_capacity(seq() * KVD));
            for q in 0..seq() {
                k_.extend_from_slice(&out[q * 2 * KVD..q * 2 * KVD + KVD]);
                v_.extend_from_slice(&out[q * 2 * KVD + KVD..(q + 1) * 2 * KVD]);
            }
            Some((k_, v_))
        };
        let wins: Vec<usize> = std::env::var("KV_WINS").ok().map(|s| s.split(',').filter_map(|w| w.parse().ok()).collect()).unwrap_or_else(|| vec![0]);
        for &w in &wins {
            WIN.store(w, std::sync::atomic::Ordering::Relaxed);
            run(&format!("CCA k={k}, water-filled {bits:.0} bits ({live} live dims, {tern} ternary), exact window {w}"), (used / 8.0).ceil() as usize, f_sum, &sub);
        }
        WIN.store(0, std::sync::atomic::Ordering::Relaxed);
        eprintln!("cca quant {bits} done ({:.0}s)", t.elapsed().as_secs_f64());
    }
}
