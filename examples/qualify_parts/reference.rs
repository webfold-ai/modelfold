//! The reference path: a plain f64 reimplementation of the `NullSeed` forward (and loss), written from the
//! architecture's definition with no vector kernels, no pool, no cached buffers. It is the oracle for the
//! parity check (5), and, because it runs in f64, the surface the gradient check (2) differentiates numerically.
//!
//! It reads the weights the forward reads (`deq`, which equals `p` in `Mode::Fp`). It does not model the a8
//! activation fake-quant: the check list says so wherever that matters.

use modelfold::arch::nullseed::core::NullSeedCfg;

/// `out[m,n] = a[m,k] · b[n,k]ᵀ`, f64, naive triple loop.
fn mm_nt(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut o = vec![0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0f64;
            for t in 0..k {
                s += a[i * k + t] * b[j * k + t];
            }
            o[i * n + j] = s;
        }
    }
    o
}

/// `x·r·g` per row, `r = 1/√(mean x² + 1e-5)`.
fn rmsnorm(x: &[f64], g: &[f64], m: usize, c: usize) -> Vec<f64> {
    let mut o = vec![0f64; m * c];
    for r in 0..m {
        let row = &x[r * c..(r + 1) * c];
        let ms = row.iter().map(|v| v * v).sum::<f64>() / c as f64;
        let inv = 1.0 / (ms + 1e-5).sqrt();
        for j in 0..c {
            o[r * c + j] = row[j] * inv * g[j];
        }
    }
    o
}

/// The logits `[m, vocab]` of a batch of `m / block` sequences (row-major), from the flat parameter vector
/// `p` laid out by `NullSeedCfg`'s offsets.
pub fn logits(cfg: &NullSeedCfg, p: &[f64], idx: &[usize]) -> Vec<f64> {
    let (c, h, v, t_len) = (cfg.n_embd, cfg.n_head, cfg.vocab, cfg.block);
    let hd = c / h;
    let m = idx.len();
    let bsz = m / t_len;
    let mut x = vec![0f64; m * c];
    for r in 0..m {
        for j in 0..c {
            x[r * c + j] =
                p[cfg.tok_off() + idx[r] * c + j] + p[cfg.pos_off() + (r % t_len) * c + j];
        }
    }
    for l in 0..cfg.n_layer {
        let (g1, g2, qkv, proj, up, down) = cfg.loff(l);
        let h1 = rmsnorm(&x, &p[g1..g1 + c], m, c);
        let qk = mm_nt(&h1, &p[qkv..qkv + 3 * c * c], m, 3 * c, c);
        let mut att = vec![0f64; m * c];
        let scale = 1.0 / (hd as f64).sqrt();
        for b in 0..bsz {
            for hh in 0..h {
                for t in 0..t_len {
                    let q = &qk[(b * t_len + t) * 3 * c + hh * hd..][..hd];
                    let mut s = vec![0f64; t + 1];
                    for u in 0..=t {
                        let kk = &qk[(b * t_len + u) * 3 * c + c + hh * hd..][..hd];
                        s[u] = q.iter().zip(kk).map(|(a, b)| a * b).sum::<f64>() * scale;
                    }
                    let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let z: f64 = s.iter().map(|&a| (a - mx).exp()).sum();
                    for u in 0..=t {
                        let pu = (s[u] - mx).exp() / z;
                        let vv = &qk[(b * t_len + u) * 3 * c + 2 * c + hh * hd..][..hd];
                        for j in 0..hd {
                            att[(b * t_len + t) * c + hh * hd + j] += pu * vv[j];
                        }
                    }
                }
            }
        }
        let pr = mm_nt(&att, &p[proj..proj + c * c], m, c, c);
        let xmid: Vec<f64> = x.iter().zip(&pr).map(|(a, b)| a + b).collect();
        let h2 = rmsnorm(&xmid, &p[g2..g2 + c], m, c);
        let upv = mm_nt(&h2, &p[up..up + 4 * c * c], m, 4 * c, c);
        let s: Vec<f64> = upv.iter().map(|&u| u / (1.0 + (-u).exp())).collect();
        let dn = mm_nt(&s, &p[down..down + 4 * c * c], m, c, 4 * c);
        x = xmid.iter().zip(&dn).map(|(a, b)| a + b).collect();
    }
    let gf = cfg.gf_off();
    let hf = rmsnorm(&x, &p[gf..gf + c], m, c);
    let mut lg = mm_nt(&hf, &p[cfg.head_off()..cfg.head_off() + v * c], m, v, c);
    if cfg.has_bias {
        for r in 0..m {
            for j in 0..v {
                lg[r * v + j] += p[cfg.bias_off() + j];
            }
        }
    }
    lg
}

/// Per-row negative log-likelihood (nats) of `targets` under softmax of `lg`.
pub fn nll_rows(lg: &[f64], targets: &[usize], v: usize) -> Vec<f64> {
    targets
        .iter()
        .enumerate()
        .map(|(r, &t)| {
            let row = &lg[r * v..(r + 1) * v];
            let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = row.iter().map(|&a| (a - mx).exp()).sum();
            mx + z.ln() - row[t]
        })
        .collect()
}

/// Mean next-token loss (nats) — the quantity `NullSeed::step` / `eval_loss` return.
pub fn loss(cfg: &NullSeedCfg, p: &[f64], idx: &[usize], targets: &[usize]) -> f64 {
    let lg = logits(cfg, p, idx);
    let rows = nll_rows(&lg, targets, cfg.vocab);
    rows.iter().sum::<f64>() / rows.len() as f64
}

pub fn to_f64(p: &[f32]) -> Vec<f64> {
    p.iter().map(|&x| f64::from(x)).collect()
}
