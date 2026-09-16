//! The trained rotor recurrence — a natively-spinor LM with a FIXED-size state (flat VRAM at any
//! context), trained by exact backprop-through-scan. The context folds into a per-head SO(2)-rotor
//! carry `S_t = γ·R(θ)·S_{t-1} + kₜ⊗vₜ`, read `a_t = qₜ·S_t`; the rotor is an isometry
//! (`AttentionSpinor.rotor_isometry`), the lossless order-preserving carry. State size =
//! `layers·heads·hd²`, independent of sequence length. MULTI-LAYER with residual connections — depth
//! is required for retrieval (the induction-head result: one layer surfaces "what followed this key",
//! the next matches; a single layer provably cannot). A TRAINED rotor learns to write/read the needle
//! where the diffuse carry smears (legacy: 100% NIAH, fixed state). Trains on any teacher's outputs.
//!
//! Exact reverse-mode through the stacked scans, gradient-checked (`grad_check` — the gate).

use crate::gptq::{gptq_ternary, round_ternary};

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Quantize the `[out,n]` weight block at `p[off..]` to ternary against the input `gram` (`[n,n]`
/// drag) — the RIGHT distortion `‖X(W−Ŵ)‖²` (`gptq_ternary` error-feedback), writing back the
/// dequantized `trit·scale`. `gram = identity` recovers naive weight-MSE (`round_ternary`).
fn qblock_gptq(p: &mut [f64], off: usize, out: usize, n: usize, gram: &[f64], group: usize) {
    let w: Vec<f32> = (0..out * n).map(|i| p[off + i] as f32).collect();
    let q = gptq_ternary(&w, out, n, gram, 1, group);
    for i in 0..out * n {
        p[off + i] = f64::from(q.wq[i]);
    }
}

/// An `L`-layer rotor-recurrence LM: embed → L×(rotor attention + residual) → unembed.
pub struct RotorLM {
    pub v_sz: usize,
    pub d: usize,
    pub h: usize,
    pub hd: usize,
    pub layers: usize,
    pub p: Vec<f64>,
    /// Optional per-layer pre-projection RMSNorm weights (len d each; empty = disabled). Part of a
    /// TEACHER's layer geometry when transferring its projections (they were trained to consume
    /// rms-normalized inputs — without this the transplanted coupling is inert, measured: the
    /// zeroed-coupling control matched the full student to 0.003 bits/tok). NOTE: `grad` does not
    /// differentiate through this — norm/bias are for transfer-time forwards, not BPTT.
    pub ln1: Vec<Vec<f64>>,
    /// Optional per-layer q/k/v biases, head-expanded to d each (empty = disabled).
    pub qb: Vec<Vec<f64>>,
    pub kb: Vec<Vec<f64>>,
    pub vb: Vec<Vec<f64>>,
}

/// RMS-normalize `x` against weights `w` (the teacher's ln1): `x/rms(x) ⊙ w`.
fn rms_apply(x: &[f64], w: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + 1e-6).sqrt();
    x.iter().zip(w).map(|(a, b)| a * inv * b).collect()
}

/// Per-layer parameter block size: Wq/Wk/Wv/Wo (d·d each) + decay g[h] + rotor th[h].
fn layer_np(d: usize, h: usize) -> usize {
    4 * d * d + 2 * h
}

impl RotorLM {
    /// (Wq, Wk, Wv, Wo, g, th) offsets for layer `l`.
    fn loff(&self, l: usize) -> (usize, usize, usize, usize, usize, usize) {
        let base = self.v_sz * self.d + l * layer_np(self.d, self.h);
        let (d, h) = (self.d, self.h);
        (base, base + d * d, base + 2 * d * d, base + 3 * d * d, base + 4 * d * d, base + 4 * d * d + h)
    }
    fn uoff(&self) -> usize {
        self.v_sz * self.d + self.layers * layer_np(self.d, self.h)
    }
    /// The (Wq, Wk, Wv, Wo) parameter offsets of layer `l` — for initializing the coupling from a
    /// TEACHER's own projections (the distillation transfer; γ/θ stay the rotor's own).
    pub fn layer_offsets(&self, l: usize) -> (usize, usize, usize, usize) {
        let (wq, wk, wv, wo, _, _) = self.loff(l);
        (wq, wk, wv, wo)
    }

    /// A fresh O(hd) VECTOR carry — the Tier-2 spinor form: per (layer, head) the state is an
    /// hd-vector of rotor phase-pairs, `layers·h·hd` floats total (hd-fold smaller than the hd²
    /// matrix carry). The matrix carry existed for content recall; with the hashmap LTM doing
    /// recall, the workspace carries only sequential coherence — this is that cell.
    pub fn decode_state_vec(&self) -> Vec<f64> {
        vec![0f64; self.layers * self.h * self.hd]
    }

    /// One O(hd)-per-head step on the vector carry: `s ← γ·R(θ)s + k⊙v`, read `a = q⊙s` — the
    /// same Wq/Wk/Wv/Wo/γ/θ parameters as the matrix cell (transfer/fold/quantize reuse unchanged),
    /// with the carry collapsed from hd×hd to hd. Returns the pre-unembed hidden.
    pub fn step_hidden_vec(&self, st: &mut [f64], tok: usize) -> Vec<f64> {
        let (d, h, hd) = (self.d, self.h, self.hd);
        let mut x: Vec<f64> = (0..d).map(|k| self.p[tok * d + k]).collect();
        for l in 0..self.layers {
            let (wq, wk, wv, wo, goff, thoff) = self.loff(l);
            let xn_owned;
            let xn: &[f64] = if self.ln1.is_empty() {
                &x
            } else {
                xn_owned = rms_apply(&x, &self.ln1[l]);
                &xn_owned
            };
            let mut q = Self::matvec(&self.p[wq..wq + d * d], xn, d, d);
            let mut k = Self::matvec(&self.p[wk..wk + d * d], xn, d, d);
            let mut vv = Self::matvec(&self.p[wv..wv + d * d], xn, d, d);
            if !self.qb.is_empty() {
                for i in 0..d {
                    q[i] += self.qb[l][i];
                    k[i] += self.kb[l][i];
                    vv[i] += self.vb[l][i];
                }
            }
            let mut att = vec![0f64; d];
            for hh in 0..h {
                let (g, cs, sn) = (sigmoid(self.p[goff + hh]), self.p[thoff + hh].cos(), self.p[thoff + hh].sin());
                let sb = (l * h + hh) * hd;
                for b in 0..hd / 2 {
                    let (i0, i1) = (2 * b, 2 * b + 1);
                    let (s0, s1) = (st[sb + i0], st[sb + i1]);
                    st[sb + i0] = g * (cs * s0 - sn * s1) + k[hh * hd + i0] * vv[hh * hd + i0];
                    st[sb + i1] = g * (sn * s0 + cs * s1) + k[hh * hd + i1] * vv[hh * hd + i1];
                    att[hh * hd + i0] = q[hh * hd + i0] * st[sb + i0];
                    att[hh * hd + i1] = q[hh * hd + i1] * st[sb + i1];
                }
            }
            let o = Self::matvec(&self.p[wo..wo + d * d], &att, d, d);
            for i in 0..d {
                x[i] += o[i];
            }
        }
        x
    }

    /// Overwrite one head's coupling directly — for a STRUCTURALLY DERIVED (not fit, not searched)
    /// schedule: `theta` is the rotor angle (radians/step), `gate` is `γ ∈ (0,1)` (converted to the
    /// pre-sigmoid logit `self.p` stores). Lets the coupling come from a formula on `(layer, head)`
    /// while the readout is still fit by the closed-form ridge fold — no BPTT anywhere.
    pub fn set_head_coupling(&mut self, layer: usize, head: usize, theta: f64, gate: f64) {
        let (_, _, _, _, goff, thoff) = self.loff(layer);
        self.p[goff + head] = (gate / (1.0 - gate)).ln();
        self.p[thoff + head] = theta;
    }

    pub fn n_params(&self) -> usize {
        self.v_sz * self.d + self.layers * layer_np(self.d, self.h) + self.d * self.v_sz
    }
    pub fn new(v_sz: usize, d: usize, h: usize, layers: usize, seed: u64) -> RotorLM {
        let mut m = RotorLM { v_sz, d, h, hd: d / h, layers, p: Vec::new(), ln1: Vec::new(), qb: Vec::new(), kb: Vec::new(), vb: Vec::new() };
        let np = m.n_params();
        let mut s = seed | 1;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0
        };
        m.p = (0..np).map(|_| rnd() * 0.08).collect();
        for l in 0..layers {
            let (_, _, _, _, g, th) = m.loff(l);
            for hh in 0..h {
                m.p[g + hh] = 2.2; // γ ≈ 0.9
                m.p[th + hh] = 0.1;
            }
        }
        m
    }

    fn matvec(w: &[f64], x: &[f64], out_n: usize, in_n: usize) -> Vec<f64> {
        (0..out_n).map(|i| (0..in_n).map(|j| w[i * in_n + j] * x[j]).sum()).collect()
    }

    /// One rotor-attention layer at token `t`: reads `x_in`, advances the per-head carry `s`, returns
    /// `(q, k, v, att)` for the cache and `o = Wo·att`. Residual add is done by the caller.
    #[allow(clippy::too_many_arguments)]
    fn layer_fwd(&self, l: usize, x_in: &[f64], s: &mut [Vec<f64>]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (d, h, hd) = (self.d, self.h, self.hd);
        let (wq, wk, wv, wo, goff, thoff) = self.loff(l);
        let xn_owned;
        let xn: &[f64] = if self.ln1.is_empty() {
            x_in
        } else {
            xn_owned = rms_apply(x_in, &self.ln1[l]);
            &xn_owned
        };
        let mut q = Self::matvec(&self.p[wq..wq + d * d], xn, d, d);
        let mut k = Self::matvec(&self.p[wk..wk + d * d], xn, d, d);
        let mut vv = Self::matvec(&self.p[wv..wv + d * d], xn, d, d);
        if !self.qb.is_empty() {
            for i in 0..d {
                q[i] += self.qb[l][i];
                k[i] += self.kb[l][i];
                vv[i] += self.vb[l][i];
            }
        }
        let mut att = vec![0f64; d];
        for hh in 0..h {
            let (g, cs, sn) = (sigmoid(self.p[goff + hh]), self.p[thoff + hh].cos(), self.p[thoff + hh].sin());
            let sh = &mut s[hh];
            let (kh, vh) = (&k[hh * hd..(hh + 1) * hd], &vv[hh * hd..(hh + 1) * hd]);
            for b in 0..hd / 2 {
                let (r0, r1) = (2 * b, 2 * b + 1);
                for i in 0..hd {
                    let (o0, o1) = (sh[r0 * hd + i], sh[r1 * hd + i]);
                    sh[r0 * hd + i] = g * (cs * o0 - sn * o1) + kh[r0] * vh[i];
                    sh[r1 * hd + i] = g * (sn * o0 + cs * o1) + kh[r1] * vh[i];
                }
            }
            let qh = &q[hh * hd..(hh + 1) * hd];
            for i in 0..hd {
                att[hh * hd + i] = (0..hd).map(|j| qh[j] * sh[j * hd + i]).sum();
            }
        }
        let o = Self::matvec(&self.p[wo..wo + d * d], &att, d, d);
        (q, k, vv, att, o)
    }

    fn forward(&self, toks: &[usize]) -> (f64, Cache) {
        let (v, d, h, hd, ll) = (self.v_sz, self.d, self.h, self.hd, self.layers);
        let uoff = self.uoff();
        let t_len = toks.len();
        let mut c = Cache::new(ll);
        let mut s_state = vec![vec![vec![0f64; hd * hd]; h]; ll]; // [layer][head]
        let mut loss = 0.0;
        for t in 0..t_len.saturating_sub(1) {
            let tok = toks[t];
            let mut x: Vec<f64> = (0..d).map(|k| self.p[tok * d + k]).collect();
            for l in 0..ll {
                let xin = x.clone();
                let (q, k, vv, att, o) = self.layer_fwd(l, &xin, &mut s_state[l]);
                for i in 0..d {
                    x[i] += o[i]; // residual
                }
                let lc = &mut c.l[l];
                lc.xin.push(xin);
                lc.q.push(q);
                lc.k.push(k);
                lc.v.push(vv);
                lc.s.push(s_state[l].iter().flatten().cloned().collect());
                lc.att.push(att);
            }
            let logits = Self::matvec(&self.p[uoff..uoff + d * v], &x, v, d);
            let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = logits.iter().map(|&l| (l - mx).exp()).sum();
            let probs: Vec<f64> = logits.iter().map(|&l| (l - mx).exp() / z).collect();
            loss += -(probs[toks[t + 1]].max(1e-12)).ln();
            c.xf.push(x);
            c.probs.push(probs);
            c.tgt.push(toks[t + 1]);
            c.tok.push(tok);
        }
        (loss, c)
    }

    pub fn loss(&self, toks: &[usize]) -> f64 {
        self.forward(toks).0
    }
    pub fn predict_at(&self, toks: &[usize], pos: usize) -> Vec<f64> {
        self.forward(toks).1.probs[pos].clone()
    }

    /// The workspace TRACE for the two-memory read: per predicted position, `(hidden state h_t =
    /// pre-unembed residual, workspace next-token probs)`. `h_t` is the STM's context signature — the
    /// LTM's content-address key; the probs give the SURPRISE `−log p` the write-gate (`SparseAttention
    /// Budget` ignition) reads.
    pub fn trace(&self, toks: &[usize]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let (_, c) = self.forward(toks);
        (c.xf.clone(), c.probs.clone())
    }

    /// The `d`-dim embedding of token `tok` (the value the LTM stores; decoded by `·E[c]`).
    pub fn emb_of(&self, tok: usize) -> Vec<f64> {
        self.p[tok * self.d..(tok + 1) * self.d].to_vec()
    }

    /// The offset of the unembed (readout) block `[v, d]` in `p` — so the readout can be fit by the
    /// closed-form FOLD (`TrainingCollapse.ridgeHead_unique`) instead of gradient descent.
    pub fn unembed_offset(&self) -> usize {
        self.uoff()
    }

    /// **Ternary weights on the rotor (`TernaryDP4A`).** Quantize the projection matrices (Wq/Wk/Wv/Wo
    /// per layer + the unembed) to the trit basis `{−1,0,+1}·scale` (per-(row,`group`) scale,
    /// `round_ternary` levels=1) and return the dequantized model. The embeddings AND the rotor scalars
    /// `γ,θ` stay fp — so the rotor ISOMETRY is exactly preserved (`affC_contracts` untouched: the
    /// transition is unchanged, only the linear injections are quantized), and the decode stays exact-
    /// to-additive-error (`Numerics.lossy_error_is_additive`). The ternary GEMV is multiply-free
    /// (`ternary_dot_two_mask`) — the tern3/Q4-chart path to 100 tok/s. Streaming (`step`) is unaffected.
    pub fn ternarize(&self, group: usize) -> RotorLM {
        let (d, v) = (self.d, self.v_sz);
        let mut p = self.p.clone();
        let mut quant_block = |off: usize, out: usize, n: usize| {
            let w: Vec<f32> = (0..out * n).map(|i| p[off + i] as f32).collect();
            let q = round_ternary(&w, out, n, 1, group);
            for i in 0..out * n {
                p[off + i] = f64::from(q.wq[i]);
            }
        };
        for l in 0..self.layers {
            let (wq, wk, wv, wo, _, _) = self.loff(l);
            for off in [wq, wk, wv, wo] {
                quant_block(off, d, d);
            }
        }
        quant_block(self.uoff(), v, d); // the unembed (embeddings kept fp — the read-heavy floor)
        RotorLM { v_sz: v, d, h: self.h, hd: self.hd, layers: self.layers, p, ln1: self.ln1.clone(), qb: self.qb.clone(), kb: self.kb.clone(), vb: self.vb.clone() }
    }

    /// **The RIGHT-distortion ternary (`gptq_ternary`, function-aware).** Calibrate on `calib`: run one
    /// forward, accumulate each projection's INPUT Gram `Σ x xᵀ` from the cache (Wq/Wk/Wv share the
    /// layer input `x_in`; Wo the attention read `att`; the unembed the final `x`), then quantize each
    /// to the trit basis minimizing the drag-weighted distortion `‖X(W−Ŵ)‖²` (`TrainingCollapse`, the
    /// function-aware floor that beats naive weight-MSE — the located win). Rotor `γ,θ` + embeddings
    /// stay fp; streaming stays exact. Closed-form, no retraining.
    pub fn ternarize_gptq(&self, calib: &[usize], group: usize) -> RotorLM {
        let (d, v, ll) = (self.d, self.v_sz, self.layers);
        let (_, c) = self.forward(calib);
        let t_len = c.tok.len();
        let (mut gq, mut gwo) = (vec![vec![0f64; d * d]; ll], vec![vec![0f64; d * d]; ll]);
        let mut gu = vec![0f64; d * d];
        for l in 0..ll {
            for t in 0..t_len {
                let (xin, att) = (&c.l[l].xin[t], &c.l[l].att[t]);
                for i in 0..d {
                    for j in 0..d {
                        gq[l][i * d + j] += xin[i] * xin[j];
                        gwo[l][i * d + j] += att[i] * att[j];
                    }
                }
            }
        }
        for t in 0..t_len {
            let xf = &c.xf[t];
            for i in 0..d {
                for j in 0..d {
                    gu[i * d + j] += xf[i] * xf[j];
                }
            }
        }
        let mut p = self.p.clone();
        for l in 0..ll {
            let (wq, wk, wv, wo, _, _) = self.loff(l);
            qblock_gptq(&mut p, wq, d, d, &gq[l], group);
            qblock_gptq(&mut p, wk, d, d, &gq[l], group);
            qblock_gptq(&mut p, wv, d, d, &gq[l], group);
            qblock_gptq(&mut p, wo, d, d, &gwo[l], group);
        }
        qblock_gptq(&mut p, self.uoff(), v, d, &gu, group);
        RotorLM { v_sz: v, d, h: self.h, hd: self.hd, layers: ll, p, ln1: self.ln1.clone(), qb: self.qb.clone(), kb: self.kb.clone(), vb: self.vb.clone() }
    }

    /// A fresh O(1) decode carry (zero state) — the fixed per-(layer,head) rotor state, independent
    /// of context length.
    pub fn decode_state(&self) -> RotorState {
        RotorState { s: vec![vec![vec![0f64; self.hd * self.hd]; self.h]; self.layers], pos: 0 }
    }

    /// **Incremental streaming decode — O(1) per token, no re-scan.** Fold `tok` into the fixed carry
    /// `st` and return the next-token logits. Repeated `step` from a fresh `decode_state` reproduces
    /// [`RotorLM::forward`]'s per-position logits EXACTLY — the streaming-decode law
    /// (`song AttentionSpinor.rotor_stream_exact`: chunked = full for the rotor carry; sanguine
    /// `aff_chunked_eq_full` / `SpinorLoop.composeN_assoc`). This is the flat-VRAM decode the growing
    /// KV cache is replaced by: the whole context lives in `st`, `layers·heads·hd²` floats, fixed.
    pub fn step(&self, st: &mut RotorState, tok: usize) -> Vec<f64> {
        let (v, d) = (self.v_sz, self.d);
        let uoff = self.uoff();
        let x = self.step_hidden(st, tok);
        Self::matvec(&self.p[uoff..uoff + d * v], &x, v, d)
    }

    /// The same O(1)-per-step advance as `step`, but returns the pre-unembed hidden state instead of
    /// logits — for callers (e.g. the closed-form FOLD readout) that need `x_t` without paying for the
    /// unembed matvec or, more importantly, without `forward`'s per-timestep `Cache` (which retains
    /// q/k/v/s/att history sized for BPTT and is NOT needed here — that history is what OOMs a fold
    /// over long corpora despite the recurrence itself being genuinely O(1) resident per step).
    pub fn step_hidden(&self, st: &mut RotorState, tok: usize) -> Vec<f64> {
        let d = self.d;
        let mut x: Vec<f64> = (0..d).map(|k| self.p[tok * d + k]).collect();
        for l in 0..self.layers {
            let xin = x.clone();
            let (_, _, _, _, o) = self.layer_fwd(l, &xin, &mut st.s[l]);
            for i in 0..d {
                x[i] += o[i];
            }
        }
        st.pos += 1;
        x
    }

    /// Exact reverse-mode gradient through the stacked rotor scans + residuals.
    pub fn grad(&self, toks: &[usize]) -> (f64, Vec<f64>) {
        let (v, d, h, hd, ll) = (self.v_sz, self.d, self.h, self.hd, self.layers);
        let uoff = self.uoff();
        let (loss, c) = self.forward(toks);
        let mut gr = vec![0f64; self.n_params()];
        let t_len = c.tok.len();
        let mut d_s = vec![vec![vec![0f64; hd * hd]; h]; ll]; // reverse-scan carry [layer][head]
        for t in (0..t_len).rev() {
            // head: logits = U·xf
            let (probs, xf) = (&c.probs[t], &c.xf[t]);
            let mut dlogits = probs.clone();
            dlogits[c.tgt[t]] -= 1.0;
            let mut dx = vec![0f64; d];
            for i in 0..v {
                let (row, dl) = (uoff + i * d, dlogits[i]);
                for j in 0..d {
                    gr[row + j] += dl * xf[j];
                    dx[j] += dl * self.p[row + j];
                }
            }
            // layers, top-down
            for l in (0..ll).rev() {
                let (wq, wk, wv, wo, goff, thoff) = self.loff(l);
                let lc = &c.l[l];
                let (xin, q, k, vv, att, sh_all) = (&lc.xin[t], &lc.q[t], &lc.k[t], &lc.v[t], &lc.att[t], &lc.s[t]);
                // residual: x_out = x_in + o ; d_o = dx ; dx_in starts = dx (skip)
                let d_o = dx.clone();
                let mut d_att = vec![0f64; d];
                for i in 0..d {
                    let (row, dl) = (wo + i * d, d_o[i]);
                    for j in 0..d {
                        gr[row + j] += dl * att[j];
                        d_att[j] += dl * self.p[row + j];
                    }
                }
                let (mut d_q, mut d_k, mut d_v) = (vec![0f64; d], vec![0f64; d], vec![0f64; d]);
                for hh in 0..h {
                    let (g, cs, sn) = (sigmoid(self.p[goff + hh]), self.p[thoff + hh].cos(), self.p[thoff + hh].sin());
                    let (qh, kh, vh) = (&q[hh * hd..(hh + 1) * hd], &k[hh * hd..(hh + 1) * hd], &vv[hh * hd..(hh + 1) * hd]);
                    let sh = &sh_all[hh * hd * hd..(hh + 1) * hd * hd];
                    let ds = &mut d_s[l][hh];
                    for i in 0..hd {
                        let da = d_att[hh * hd + i];
                        for j in 0..hd {
                            ds[j * hd + i] += qh[j] * da;
                            d_q[hh * hd + j] += sh[j * hd + i] * da;
                        }
                    }
                    for j in 0..hd {
                        for i in 0..hd {
                            d_k[hh * hd + j] += ds[j * hd + i] * vh[i];
                            d_v[hh * hd + i] += ds[j * hd + i] * kh[j];
                        }
                    }
                    let (mut dg, mut dth) = (0.0f64, 0.0f64);
                    for b in 0..hd / 2 {
                        let (r0, r1) = (2 * b, 2 * b + 1);
                        for i in 0..hd {
                            let m0 = sh[r0 * hd + i] - kh[r0] * vh[i];
                            let m1 = sh[r1 * hd + i] - kh[r1] * vh[i];
                            let sp0 = (cs * m0 + sn * m1) / g;
                            let sp1 = (-sn * m0 + cs * m1) / g;
                            let (d0, d1) = (ds[r0 * hd + i], ds[r1 * hd + i]);
                            let (da00, da01, da10, da11) = (d0 * sp0, d0 * sp1, d1 * sp0, d1 * sp1);
                            dg += cs * (da00 + da11) + sn * (da10 - da01);
                            dth += g * (-sn * (da00 + da11) + cs * (da10 - da01));
                            ds[r0 * hd + i] = g * (cs * d0 + sn * d1);
                            ds[r1 * hd + i] = g * (-sn * d0 + cs * d1);
                        }
                    }
                    gr[goff + hh] += dg * g * (1.0 - g);
                    gr[thoff + hh] += dth;
                }
                // projections q/k/v = W·x_in → dW, and dx_in += Wᵀ·d(qkv)
                for (woff, dvec) in [(wq, &d_q), (wk, &d_k), (wv, &d_v)] {
                    for i in 0..d {
                        let (row, dl) = (woff + i * d, dvec[i]);
                        for j in 0..d {
                            gr[row + j] += dl * xin[j];
                        }
                    }
                }
                for j in 0..d {
                    let mut acc = 0.0;
                    for i in 0..d {
                        acc += d_q[i] * self.p[wq + i * d + j] + d_k[i] * self.p[wk + i * d + j] + d_v[i] * self.p[wv + i * d + j];
                    }
                    dx[j] += acc; // skip (already in dx) + the layer's contribution
                }
            }
            // dx is now d(E[tok])
            let tok = c.tok[t];
            for j in 0..d {
                gr[tok * d + j] += dx[j];
            }
        }
        (loss, gr)
    }

    /// **The coupling's gradient in ONE forward pass — no cache, no reverse-time loop.** Restricted to
    /// `layers==1, h==1` (the minimal case where θ,γ have no cross-layer/cross-head entanglement) to
    /// keep the tangent recurrence exact and checkable against `grad`'s bespoke reverse-mode.
    ///
    /// Forward-mode AD: since the loss is emitted PER TIMESTEP (next-token prediction depends only on
    /// the CURRENT state, never a future one), `dL_t/dθ` needs only `dS_t/dθ` — which is itself a
    /// recurrence of the SAME shape as the state recurrence (`u_t = ∂(γR(θ)S_{t-1})/∂θ + γR(θ)u_{t-1}`,
    /// a tangent carried forward alongside `S_t`). So the WHOLE gradient accumulates left-to-right,
    /// in step with the state — forward and "backward" are the same traversal, not two.
    ///
    /// Returns `(loss, dL/dθ, dL/dgate_raw)` — the same two entries `grad` writes to
    /// `gr[thoff+0]`/`gr[goff+0]` in the 1-layer/1-head case.
    pub fn grad_forward_mode_1l1h(&self, toks: &[usize]) -> (f64, f64, f64) {
        assert!(self.layers == 1 && self.h == 1, "grad_forward_mode_1l1h: only the minimal 1-layer/1-head case is implemented");
        let (v, d, hd) = (self.v_sz, self.d, self.hd);
        let uoff = self.uoff();
        let (wq, wk, wv, wo, goff, thoff) = self.loff(0);
        let (gate_raw, theta) = (self.p[goff], self.p[thoff]);
        let (g, cs, sn) = (sigmoid(gate_raw), theta.cos(), theta.sin());
        let dgate = g * (1.0 - g);

        let mut sh = vec![0f64; hd * hd];
        let mut u = vec![0f64; hd * hd]; // d(sh)/dtheta
        let mut w = vec![0f64; hd * hd]; // d(sh)/dgate_raw
        let mut loss = 0.0;
        let (mut dl_dtheta, mut dl_dgate) = (0.0, 0.0);

        for t in 0..toks.len().saturating_sub(1) {
            let tok = toks[t];
            let x_in: Vec<f64> = (0..d).map(|k| self.p[tok * d + k]).collect();
            let q = Self::matvec(&self.p[wq..wq + d * d], &x_in, d, d);
            let k = Self::matvec(&self.p[wk..wk + d * d], &x_in, d, d);
            let vv = Self::matvec(&self.p[wv..wv + d * d], &x_in, d, d);

            // advance state + both tangents together, one pass, using the OLD sh/u/w throughout.
            let (mut sh_new, mut u_new, mut w_new) = (vec![0f64; hd * hd], vec![0f64; hd * hd], vec![0f64; hd * hd]);
            for b in 0..hd / 2 {
                let (r0, r1) = (2 * b, 2 * b + 1);
                for i in 0..hd {
                    let (o0, o1) = (sh[r0 * hd + i], sh[r1 * hd + i]);
                    let (up0, up1) = (u[r0 * hd + i], u[r1 * hd + i]);
                    let (wp0, wp1) = (w[r0 * hd + i], w[r1 * hd + i]);
                    sh_new[r0 * hd + i] = g * (cs * o0 - sn * o1) + k[r0] * vv[i];
                    sh_new[r1 * hd + i] = g * (sn * o0 + cs * o1) + k[r1] * vv[i];
                    // d/dtheta: d(cs)/dtheta=-sn, d(sn)/dtheta=cs; k,v carry no theta-dependence.
                    u_new[r0 * hd + i] = g * (-sn * o0 - cs * o1 + cs * up0 - sn * up1);
                    u_new[r1 * hd + i] = g * (cs * o0 - sn * o1 + sn * up0 + cs * up1);
                    // d/dgate_raw: d(g)/dgate_raw = dgate; cs,sn fixed.
                    w_new[r0 * hd + i] = dgate * (cs * o0 - sn * o1) + g * (cs * wp0 - sn * wp1);
                    w_new[r1 * hd + i] = dgate * (sn * o0 + cs * o1) + g * (sn * wp0 + cs * wp1);
                }
            }
            sh = sh_new;
            u = u_new;
            w = w_new;

            let att: Vec<f64> = (0..hd).map(|i| (0..hd).map(|j| q[j] * sh[j * hd + i]).sum()).collect();
            let datt_dtheta: Vec<f64> = (0..hd).map(|i| (0..hd).map(|j| q[j] * u[j * hd + i]).sum()).collect();
            let datt_dgate: Vec<f64> = (0..hd).map(|i| (0..hd).map(|j| q[j] * w[j * hd + i]).sum()).collect();

            let o_out = Self::matvec(&self.p[wo..wo + d * d], &att, d, d);
            let do_dtheta = Self::matvec(&self.p[wo..wo + d * d], &datt_dtheta, d, d);
            let do_dgate = Self::matvec(&self.p[wo..wo + d * d], &datt_dgate, d, d);

            let final_x: Vec<f64> = (0..d).map(|i| x_in[i] + o_out[i]).collect();
            // x_in has zero derivative w.r.t. theta/gate (single layer, no upstream dependence).
            let dfx_dtheta = do_dtheta;
            let dfx_dgate = do_dgate;

            let logits = Self::matvec(&self.p[uoff..uoff + d * v], &final_x, v, d);
            let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = logits.iter().map(|&l| (l - mx).exp()).sum();
            let probs: Vec<f64> = logits.iter().map(|&l| (l - mx).exp() / z).collect();
            let target = toks[t + 1];
            loss += -(probs[target].max(1e-12)).ln();

            // dL_t/dlogits = probs - onehot(target); dlogits/dtheta = U · dfx_dtheta (chain through U).
            for c in 0..v {
                let dlogit = probs[c] - if c == target { 1.0 } else { 0.0 };
                let urow = &self.p[uoff + c * d..uoff + (c + 1) * d];
                let dlogit_dtheta: f64 = (0..d).map(|j| urow[j] * dfx_dtheta[j]).sum();
                let dlogit_dgate: f64 = (0..d).map(|j| urow[j] * dfx_dgate[j]).sum();
                dl_dtheta += dlogit * dlogit_dtheta;
                dl_dgate += dlogit * dlogit_dgate;
            }
        }
        (loss, dl_dtheta, dl_dgate)
    }
}

/// The O(1) streaming-decode carry — the fixed per-(layer, head) rotor state `S`, context-length-
/// independent (`layers·heads·hd²` floats). Advanced one token at a time by [`RotorLM::step`], which
/// reproduces the full forward exactly (`rotor_stream_exact`). This replaces the growing KV cache.
pub struct RotorState {
    s: Vec<Vec<Vec<f64>>>, // [layer][head] → hd·hd rotor carry
    /// Tokens folded so far.
    pub pos: usize,
}

struct LayerCache {
    xin: Vec<Vec<f64>>,
    q: Vec<Vec<f64>>,
    k: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
    s: Vec<Vec<f64>>,
    att: Vec<Vec<f64>>,
}
struct Cache {
    l: Vec<LayerCache>,
    xf: Vec<Vec<f64>>,
    probs: Vec<Vec<f64>>,
    tgt: Vec<usize>,
    tok: Vec<usize>,
}
impl Cache {
    fn new(ll: usize) -> Cache {
        Cache {
            l: (0..ll)
                .map(|_| LayerCache { xin: vec![], q: vec![], k: vec![], v: vec![], s: vec![], att: vec![] })
                .collect(),
            xf: vec![],
            probs: vec![],
            tgt: vec![],
            tok: vec![],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// THE GATE: the analytic gradient through the 2-layer stacked rotor scans matches finite diffs.
    #[test]
    fn grad_check() {
        let m = RotorLM::new(7, 8, 2, 2, 0xabc);
        let toks = [1usize, 3, 0, 5, 2, 6, 4, 1, 3];
        let (_, g) = m.grad(&toks);
        let (eps, np) = (1e-5, m.n_params());
        let mut max_rel = 0.0f64;
        for &i in &[0, 3, np / 7, np / 4, np / 3, np / 2, 2 * np / 3, 4 * np / 5, np - 1, np - 3] {
            let mut mp = RotorLM { v_sz: m.v_sz, d: m.d, h: m.h, hd: m.hd, layers: m.layers, p: m.p.clone() };
            mp.p[i] += eps;
            let lp = mp.loss(&toks);
            mp.p[i] -= 2.0 * eps;
            let lm = mp.loss(&toks);
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (fd - g[i]).abs() / fd.abs().max(g[i].abs()).max(1e-6);
            max_rel = max_rel.max(rel);
        }
        assert!(max_rel < 1e-3, "multi-layer rotor gradient mismatch, max rel err {max_rel:.2e}");
    }

    /// The streaming-decode law realized: incremental `step` over the fixed carry reproduces the full
    /// forward's per-position logits EXACTLY (`song rotor_stream_exact` — chunked = full). O(1)/token,
    /// no re-scan, flat state.
    #[test]
    fn streaming_eq_full() {
        let m = RotorLM::new(9, 12, 3, 2, 0x1dea);
        let toks = [1usize, 4, 2, 7, 0, 8, 3, 5, 6, 2, 1];
        let mut st = m.decode_state();
        let mut max_rel = 0.0f64;
        for t in 0..toks.len() - 1 {
            let logits = m.step(&mut st, toks[t]); // predicts toks[t+1], O(1) from the carry
            let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = logits.iter().map(|&l| (l - mx).exp()).sum();
            let p_stream: Vec<f64> = logits.iter().map(|&l| (l - mx).exp() / z).collect();
            let p_full = m.predict_at(&toks, t); // full re-scan to position t
            for (a, b) in p_stream.iter().zip(&p_full) {
                max_rel = max_rel.max((a - b).abs());
            }
        }
        assert!(max_rel < 1e-9, "streaming decode must equal full forward (rotor_stream_exact): {max_rel:.2e}");
        assert_eq!(st.pos, toks.len() - 1);
    }
}
