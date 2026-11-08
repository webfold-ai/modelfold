//! `timesfm` — Google's **TimesFM-2.5 (200M)** forward pass, written natively in Rust and loaded from the
//! real `google/timesfm-2.5-200m-pytorch` safetensors checkpoint. No torch, no ONNX.
//!
//! Everything here is a port of what the reference code does (`timesfm` 3.0.2: `timesfm_2p5/timesfm_2p5_torch.py`,
//! `torch/transformer.py`, `torch/dense.py`, `torch/normalization.py`, `torch/util.py`), not a re-derivation:
//!
//! * **Tokenizer**: a residual MLP `64 -> 1280 -> 1280` (+ linear residual `64 -> 1280`, biases, swish) over a
//!   32-point patch concatenated with its 32-bit padding mask.
//! * **20 blocks**: `x1 = x + post_attn_ln(attn(pre_attn_ln(x)))`, `x2 = x1 + post_ff_ln(ff1(swish(ff0(pre_ff_ln(x1)))))`.
//!   Attention is 16 heads x 80 with a fused `qkv_proj`, **rotary embedding applied before the per-head q/k RMSNorm**,
//!   `per_dim_scale` (`1.442695041/sqrt(80) * softplus(p)`) on q only, scale 1.0 softmax, causal over patches.
//!   RMSNorm multiplies by `scale` directly (not `1 + scale`), `eps = 1e-6`.
//! * **Heads**: residual-MLP point head (`1280 -> 128 x 10`, channel 0 = mean, 1..=9 = q0.1..q0.9) and quantile head
//!   (`1280 -> 1024 x 10`, the "continuous quantile head"), read at the **last** patch only.
//! * **Input handling**: global mean/std (`normalize_inputs`), per-patch *running* mean/std (RevIN over the prefix),
//!   forward + sign-flipped decode averaged (`force_flip_invariance`), autoregressive decode in 128-point steps feeding
//!   back channel 5 (the median), continuous-quantile-head override, quantile-crossing fix and positivity clamp —
//!   in exactly the order of `compile()._compiled_decode`.
//!
//! # Exact shortcuts (no approximation)
//!
//! The reference always pads the context to `max_context` and runs the full padded sequence. Fully padded patches are
//! never keys for any valid query (`kv_index >= num_masked`), rotary positions are counted from the first valid patch
//! (`position - num_masked`) and the running statistics ignore them, so the valid positions' outputs do not depend on
//! them. This port therefore never computes them (a hospital series with 72 points runs 3 patches, not 32). Likewise the
//! heads are only evaluated at the last position (all the reference reads), and the quantile head only for the first
//! `max_horizon` of its 1024 output rows.
//!
//! # Weight formats
//!
//! [`WeightFormat::F32`] reproduces the reference. `Bf16` and `I8` (per-output-channel symmetric scale) are
//! weight-only variants: the same fp32 activations and fp32 accumulation, only the stored weights are narrower.

// Numerics ported line by line from the reference code: its literals (e.g. 1.442695041) must stay as written so the
// results match bit-for-bit; the tile kernels and loaders take many explicit parameters by design.
#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::manual_is_multiple_of,
    clippy::manual_repeat_n,
    clippy::useless_vec,
    clippy::explicit_auto_deref,
    clippy::unnecessary_map_or
)]
#![allow(clippy::needless_range_loop)]

use crate::data::safetensors::Checkpoint;
use rayon::prelude::*;

/// Input patch length.
pub const P: usize = 32;
/// Output patch length (point head).
pub const O: usize = 128;
/// Output rows of the quantile head.
pub const OS: usize = 1024;
/// Channels per output step: mean + 9 quantiles.
pub const Q: usize = 10;
/// Model width.
pub const D: usize = 1280;
/// Attention heads.
pub const NH: usize = 16;
/// Head width.
pub const HD: usize = 80;
/// Transformer blocks.
pub const NL: usize = 20;
/// Channel fed back during autoregressive decoding (q0.5).
pub const ARIDX: usize = 5;
const EPS: f32 = 1e-6;
const TOL: f32 = 1e-6;

/// Output-column panel width of the packed GEMM (and register-tile width): 32 floats = two zmm / four ymm registers on
/// AVX-512 builds, 16 = two ymm on AVX2 builds.
#[cfg(target_feature = "avx512f")]
const NR: usize = 32;
#[cfg(not(target_feature = "avx512f"))]
const NR: usize = 16;
/// Rows of the register tile: `MR * NR / lanes` accumulator registers (AVX-512 NR=32 tile: 6 x 2 zmm = 12).
const MR: usize = 6;

// =================================================================================================================
// Model kernels: small, pure, total functions (no allocation, no panics on any input, no global state, no
// fast-math; `fma` is the only target-dependent op and is IEEE fused multiply-add). They are the sensitive
// scalar/row operations of the network, kept apart from the GEMM and plumbing so each can be differential-tested
// against an alternative arithmetic (e.g. a fixed-point exp/rsqrt/ln version) with this module as the f32 oracle.
// =================================================================================================================

/// The pure f32 kernels of the TimesFM-2.5 forward pass.
pub mod kernels {
    use super::{EPS, HD, TOL};

    /// Fused multiply-add `a*b + c` (single rounding when the build has FMA, else separate ops).
    #[cfg(target_feature = "fma")]
    #[inline(always)]
    pub fn fma(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }
    /// Fused multiply-add `a*b + c` (single rounding when the build has FMA, else separate ops).
    #[cfg(not(target_feature = "fma"))]
    #[inline(always)]
    pub fn fma(a: f32, b: f32, c: f32) -> f32 {
        a * b + c
    }

    /// `x * sigmoid(x)`.
    #[inline]
    pub fn swish(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// `ln(1 + e^x)`, identity above 20 (torch's `F.softplus` threshold).
    #[inline]
    pub fn softplus(x: f32) -> f32 {
        if x > 20.0 {
            x
        } else {
            x.exp().ln_1p()
        }
    }

    /// `x * rsqrt(mean(x^2) + eps) * scale`, in place; `scale` shorter than `x` leaves the tail unscaled-by-scale (never
    /// indexes out of range); an empty `x` is a no-op.
    #[inline]
    pub fn rms_norm(x: &mut [f32], scale: &[f32]) {
        let n = x.len();
        if n == 0 {
            return;
        }
        let mut s = 0f32;
        for v in x.iter() {
            s = fma(*v, *v, s);
        }
        let r = 1.0 / (s / n as f32 + EPS).sqrt();
        for (v, sc) in x.iter_mut().zip(scale) {
            *v = *v * r * sc;
        }
    }

    /// Numerically stable softmax in place (max-subtracted). If the row has no finite maximum or the normaliser is not a
    /// positive finite number the result is the uniform distribution; an empty row is a no-op.
    #[inline]
    pub fn softmax(x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
        let mx = x
            .iter()
            .fold(f32::NEG_INFINITY, |a, &v| if v > a { v } else { a });
        let mut z = 0f32;
        if mx.is_finite() {
            for v in x.iter_mut() {
                *v = (*v - mx).exp();
                z += *v;
            }
        }
        if z.is_finite() && z > 0.0 {
            for v in x.iter_mut() {
                *v /= z;
            }
        } else {
            let u = 1.0 / x.len() as f32;
            x.fill(u);
        }
    }

    /// Rotary embedding of one head (split-half convention): `dst[i] = a cos - b sin`, `dst[h+i] = b cos + a sin` with
    /// `a = src[i]`, `b = src[h+i]`, `h = cos.len()`. Operates on the shortest consistent length.
    #[inline]
    pub fn rotary(src: &[f32], cos: &[f32], sin: &[f32], dst: &mut [f32]) {
        let half = cos
            .len()
            .min(sin.len())
            .min(src.len() / 2)
            .min(dst.len() / 2);
        for i in 0..half {
            let (a, b) = (src[i], src[half + i]);
            dst[i] = a * cos[i] - b * sin[i];
            dst[half + i] = b * cos[i] + a * sin[i];
        }
    }

    /// Single-query attention for one head with scale 1 (the query already carries `per_dim_scale`): scores
    /// `q . k_j` for keys `0..len` (key `j`, head offset `head_off` inside a row of `row_stride` floats), softmax, then
    /// the value-weighted sum into `out` (length `HD`). `scores` is caller scratch and bounds `len`. Total: any
    /// inconsistent shape yields zeros rather than an out-of-range access.
    pub fn attention_head(
        q: &[f32],
        keys: &[f32],
        values: &[f32],
        row_stride: usize,
        head_off: usize,
        len: usize,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        out.fill(0.0);
        if row_stride == 0 || head_off + HD > row_stride || q.len() < HD || out.len() < HD {
            return;
        }
        let len = len
            .min(scores.len())
            .min(keys.len() / row_stride)
            .min(values.len() / row_stride);
        if len == 0 {
            return;
        }
        for j in 0..len {
            let k = &keys[j * row_stride + head_off..j * row_stride + head_off + HD];
            let mut s = 0f32;
            for i in 0..HD {
                s = fma(q[i], k[i], s);
            }
            scores[j] = s;
        }
        softmax(&mut scores[..len]);
        for j in 0..len {
            let w = scores[j];
            let v = &values[j * row_stride + head_off..j * row_stride + head_off + HD];
            for i in 0..HD {
                out[i] = fma(w, v[i], out[i]);
            }
        }
    }

    /// Running (count, mean, std) over patches — `util.update_running_stats`, f32 like the reference.
    #[derive(Clone, Copy, Debug)]
    pub struct Stats {
        /// Number of unmasked points seen.
        pub n: f32,
        /// Running mean.
        pub mu: f32,
        /// Running (population) standard deviation.
        pub sigma: f32,
    }

    /// Fold one patch (`masked[i]` true = padding) into the running statistics.
    pub fn update_stats(s: Stats, x: &[f32], masked: &[bool]) -> Stats {
        let mut inc_n = 0f32;
        let mut num = 0f32;
        for (v, m) in x.iter().zip(masked) {
            if !m {
                inc_n += 1.0;
                num += v;
            }
        }
        let inc_n_safe = if inc_n == 0.0 { 1.0 } else { inc_n };
        let inc_mu = if inc_n == 0.0 { 0.0 } else { num / inc_n_safe };
        let mut vn = 0f32;
        for (v, m) in x.iter().zip(masked) {
            if !m {
                vn += (v - inc_mu) * (v - inc_mu);
            }
        }
        let inc_var = if inc_n == 0.0 { 0.0 } else { vn / inc_n_safe };
        let inc_sigma = inc_var.sqrt();
        let new_n = s.n + inc_n;
        let new_n_safe = if new_n == 0.0 { 1.0 } else { new_n };
        let new_mu = if new_n == 0.0 {
            0.0
        } else {
            (s.n * s.mu + inc_mu * inc_n) / new_n_safe
        };
        let t1 = s.n * s.sigma * s.sigma;
        let t2 = inc_n * inc_sigma * inc_sigma;
        let t3 = s.n * (s.mu - new_mu) * (s.mu - new_mu);
        let t4 = inc_n * (inc_mu - new_mu) * (inc_mu - new_mu);
        let new_var = if new_n == 0.0 {
            0.0
        } else {
            (t1 + t2 + t3 + t4) / new_n_safe
        };
        Stats {
            n: new_n,
            mu: new_mu,
            sigma: new_var.max(0.0).sqrt(),
        }
    }

    /// RevIN forward: `(x - mu) / sigma`, with `sigma` below `1e-6` replaced by 1.
    #[inline]
    pub fn revin_fwd(x: f32, mu: f32, sigma: f32) -> f32 {
        (x - mu) / if sigma < TOL { 1.0 } else { sigma }
    }
}
use kernels::{fma, revin_fwd, rms_norm as rms_row, softplus, swish, update_stats, Stats};

fn rms_rows(x: &[f32], scale: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    y.par_chunks_mut(D).for_each(|row| rms_row(row, scale));
    y
}

/// Stored weight representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    /// IEEE fp32 (reference).
    F32,
    /// bfloat16 weights, widened to fp32 in the kernel.
    Bf16,
    /// int8 weights with one fp32 scale per output channel.
    I8,
}

impl WeightFormat {
    /// Parse `f32 | bf16 | i8`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "f32" | "fp32" => Some(Self::F32),
            "bf16" => Some(Self::Bf16),
            "i8" | "int8" => Some(Self::I8),
            _ => None,
        }
    }
}

trait Elem: Copy + Send + Sync {
    fn f(self) -> f32;
}
impl Elem for f32 {
    #[inline(always)]
    fn f(self) -> f32 {
        self
    }
}
impl Elem for u16 {
    #[inline(always)]
    fn f(self) -> f32 {
        f32::from_bits(u32::from(self) << 16)
    }
}
impl Elem for i8 {
    #[inline(always)]
    fn f(self) -> f32 {
        f32::from(self)
    }
}

fn to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    let r = 0x7fff + ((b >> 16) & 1);
    (b.wrapping_add(r) >> 16) as u16
}

enum Wts {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
    I8(Vec<i8>, Vec<f32>),
}

/// `y = x W^T` for an `[out, in]` PyTorch `Linear` weight (no bias), stored as 16-column panels (`[k][16]`) so the
/// micro-kernel streams one contiguous weight row per `k`.
pub struct Linear {
    /// Output features.
    pub n_out: usize,
    /// Input features.
    pub n_in: usize,
    w: Wts,
}

impl Linear {
    /// Pack a row-major `[n_out, n_in]` weight. Panics only if `w.len() != n_out * n_in` or `n_out % 16 != 0`
    /// (a loader/programming error; [`Linear::load`] validates before calling).
    pub fn pack(w: &[f32], n_out: usize, n_in: usize, fmt: WeightFormat) -> Self {
        assert_eq!(w.len(), n_out * n_in);
        assert_eq!(n_out % NR, 0, "n_out must be a multiple of the panel width");
        let np = n_out / NR;
        let scales: Vec<f32> = if fmt == WeightFormat::I8 {
            (0..n_out)
                .map(|o| {
                    let m = w[o * n_in..(o + 1) * n_in]
                        .iter()
                        .fold(0f32, |a, &v| a.max(v.abs()));
                    if m > 0.0 {
                        m / 127.0
                    } else {
                        1.0
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        macro_rules! pack_with {
            ($ty:ty, $conv:expr) => {{
                let mut out: Vec<$ty> = Vec::with_capacity(n_out * n_in);
                for p in 0..np {
                    for k in 0..n_in {
                        for j in 0..NR {
                            let o = p * NR + j;
                            #[allow(clippy::redundant_closure_call)]
                            out.push(($conv)(o, w[o * n_in + k]));
                        }
                    }
                }
                out
            }};
        }
        let w = match fmt {
            WeightFormat::F32 => Wts::F32(pack_with!(f32, |_o: usize, v: f32| v)),
            WeightFormat::Bf16 => Wts::Bf16(pack_with!(u16, |_o: usize, v: f32| to_bf16(v))),
            WeightFormat::I8 => {
                let q = pack_with!(i8, |o: usize, v: f32| (v / scales[o])
                    .round()
                    .clamp(-127.0, 127.0)
                    as i8);
                Wts::I8(q, scales)
            }
        };
        Self { n_out, n_in, w }
    }

    /// Load `name` (`[out, in]`) from a checkpoint.
    pub fn load(ck: &Checkpoint, name: &str, fmt: WeightFormat) -> Result<Self, String> {
        let t = ck.tensor(name).map_err(|e| format!("{name}: {e}"))?;
        if t.shape.len() != 2 || t.shape[0] % NR != 0 || t.values.len() != t.shape[0] * t.shape[1] {
            return Err(format!("{name}: unexpected shape {:?}", t.shape));
        }
        Ok(Self::pack(&t.values, t.shape[0], t.shape[1], fmt))
    }

    /// Bytes of resident weight storage.
    pub fn bytes(&self) -> usize {
        match &self.w {
            Wts::F32(v) => v.len() * 4,
            Wts::Bf16(v) => v.len() * 2,
            Wts::I8(v, s) => v.len() + s.len() * 4,
        }
    }

    /// `out[m x ncols] = a[m x n_in] · W[..ncols]^T` — only the first `ncols` output features are computed.
    pub fn apply(&self, a: &[f32], m: usize, ncols: usize, out: &mut [f32]) {
        let k = self.n_in;
        assert_eq!(a.len(), m * k);
        assert_eq!(out.len(), m * ncols);
        assert!(ncols % NR == 0 && ncols <= self.n_out);
        if m == 0 {
            return;
        }
        let np = ncols / NR;
        let mut buf = vec![0f32; np * m * NR];
        match &self.w {
            Wts::F32(w) => buf
                .par_chunks_mut(m * NR)
                .enumerate()
                .for_each(|(p, c)| gemm_panel(a, m, k, &w[p * k * NR..(p + 1) * k * NR], c)),
            Wts::Bf16(w) => buf
                .par_chunks_mut(m * NR)
                .enumerate()
                .for_each(|(p, c)| gemm_panel(a, m, k, &w[p * k * NR..(p + 1) * k * NR], c)),
            Wts::I8(w, s) => buf.par_chunks_mut(m * NR).enumerate().for_each(|(p, c)| {
                gemm_panel(a, m, k, &w[p * k * NR..(p + 1) * k * NR], c);
                let sc = &s[p * NR..(p + 1) * NR];
                for row in c.chunks_exact_mut(NR) {
                    for j in 0..NR {
                        row[j] *= sc[j];
                    }
                }
            }),
        }
        out.par_chunks_mut(ncols).enumerate().for_each(|(r, row)| {
            for p in 0..np {
                row[p * NR..(p + 1) * NR]
                    .copy_from_slice(&buf[(p * m + r) * NR..(p * m + r + 1) * NR]);
            }
        });
    }
}

#[inline(always)]
fn micro<E: Elem, const R: usize>(a: &[f32], k: usize, r0: usize, wp: &[E], out: &mut [f32]) {
    let rows: [&[f32]; R] = std::array::from_fn(|i| &a[(r0 + i) * k..(r0 + i + 1) * k]);
    let mut acc = [[0f32; NR]; R];
    for (kk, wk) in wp.chunks_exact(NR).enumerate() {
        let mut wf = [0f32; NR];
        for j in 0..NR {
            wf[j] = wk[j].f();
        }
        for r in 0..R {
            let av = rows[r][kk];
            for j in 0..NR {
                acc[r][j] = fma(av, wf[j], acc[r][j]);
            }
        }
    }
    for r in 0..R {
        out[(r0 + r) * NR..(r0 + r + 1) * NR].copy_from_slice(&acc[r]);
    }
}

/// One 16-column weight panel against all `m` rows of `a`; `out` is `[m][16]`.
fn gemm_panel<E: Elem>(a: &[f32], m: usize, k: usize, wp: &[E], out: &mut [f32]) {
    let mut r = 0;
    while r + MR <= m {
        micro::<E, MR>(a, k, r, wp, out);
        r += MR;
    }
    macro_rules! rem {
        ($($n:literal),*) => { match m - r { 0 => {}, $($n => micro::<E, $n>(a, k, r, wp, out),)* _ => unreachable!() } };
    }
    rem!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
}

/// Residual MLP block: `out(act(hidden(x))) + residual(x)`, optional biases, swish.
pub struct ResBlock {
    hid: Linear,
    out: Linear,
    res: Linear,
    bh: Option<Vec<f32>>,
    bo: Option<Vec<f32>>,
    br: Option<Vec<f32>>,
}

impl ResBlock {
    fn load(ck: &Checkpoint, name: &str, bias: bool, fmt: WeightFormat) -> Result<Self, String> {
        let vec = |n: String| {
            ck.tensor(&n)
                .map(|t| t.values)
                .map_err(|e| format!("{n}: {e}"))
        };
        let opt = |n: String| if bias { vec(n).map(Some) } else { Ok(None) };
        Ok(Self {
            hid: Linear::load(ck, &format!("{name}.hidden_layer.weight"), fmt)?,
            out: Linear::load(ck, &format!("{name}.output_layer.weight"), fmt)?,
            res: Linear::load(ck, &format!("{name}.residual_layer.weight"), fmt)?,
            bh: opt(format!("{name}.hidden_layer.bias"))?,
            bo: opt(format!("{name}.output_layer.bias"))?,
            br: opt(format!("{name}.residual_layer.bias"))?,
        })
    }

    /// `x [m x n_in]` -> `[m x ncols]` (first `ncols` output features).
    fn apply(&self, x: &[f32], m: usize, ncols: usize) -> Vec<f32> {
        let hn = self.hid.n_out;
        let mut h = vec![0f32; m * hn];
        self.hid.apply(x, m, hn, &mut h);
        h.par_chunks_mut(hn).for_each(|row| {
            for (i, v) in row.iter_mut().enumerate() {
                let b = self.bh.as_ref().map_or(0.0, |b| b[i]);
                *v = swish(*v + b);
            }
        });
        let mut y = vec![0f32; m * ncols];
        let mut r = vec![0f32; m * ncols];
        self.out.apply(&h, m, ncols, &mut y);
        self.res.apply(x, m, ncols, &mut r);
        y.par_chunks_mut(ncols)
            .zip(r.par_chunks(ncols))
            .for_each(|(yr, rr)| {
                for i in 0..ncols {
                    let bo = self.bo.as_ref().map_or(0.0, |b| b[i]);
                    let br = self.br.as_ref().map_or(0.0, |b| b[i]);
                    yr[i] += bo + rr[i] + br;
                }
            });
        y
    }

    fn bytes(&self) -> usize {
        self.hid.bytes() + self.out.bytes() + self.res.bytes()
    }
}

struct Layer {
    qkv: Linear,
    out: Linear,
    ff0: Linear,
    ff1: Linear,
    pre_attn: Vec<f32>,
    post_attn: Vec<f32>,
    pre_ff: Vec<f32>,
    post_ff: Vec<f32>,
    q_ln: Vec<f32>,
    k_ln: Vec<f32>,
    /// `1.442695041 / sqrt(80) * softplus(per_dim_scale)`
    pds: Vec<f32>,
}

/// One decode stream (one series, one sign): its patches' tokenizer inputs, running stats and per-layer KV cache.
struct Lane {
    /// Valid patches in the prefill.
    n: usize,
    /// `[n][64]` tokenizer inputs (normalised values, mask bits).
    toks: Vec<f32>,
    /// Per-patch running mean/std of the context.
    pmu: Vec<f32>,
    psigma: Vec<f32>,
    stats: Stats,
    past: usize,
    /// `(K, V)` per cache slot, each `[cap][1280]`.
    kv: Vec<(Vec<f32>, Vec<f32>)>,
}

impl Lane {
    /// `x`: decode input (already globally normalised and masked-to-zero not required), `masked`: padding flags,
    /// both starting at a patch boundary and containing only non-fully-padded patches.
    fn new(x: &[f32], masked: &[bool], steps: usize, keep_all_layers: bool) -> Self {
        assert!(x.len() % P == 0 && x.len() == masked.len() && !x.is_empty());
        let n = x.len() / P;
        let mut toks = vec![0f32; n * 2 * P];
        let (mut pmu, mut psigma) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut st = Stats {
            n: 0.0,
            mu: 0.0,
            sigma: 0.0,
        };
        for i in 0..n {
            let (xs, ms) = (&x[i * P..(i + 1) * P], &masked[i * P..(i + 1) * P]);
            st = update_stats(st, xs, ms);
            pmu.push(st.mu);
            psigma.push(st.sigma);
            for j in 0..P {
                toks[i * 2 * P + j] = if ms[j] {
                    0.0
                } else {
                    revin_fwd(xs[j], st.mu, st.sigma)
                };
                toks[i * 2 * P + P + j] = if ms[j] { 1.0 } else { 0.0 };
            }
        }
        let cap = n + steps * (O / P);
        let slots = if keep_all_layers { NL } else { 1 };
        let kv = (0..slots)
            .map(|_| (vec![0f32; cap * D], vec![0f32; cap * D]))
            .collect();
        Lane {
            n,
            toks,
            pmu,
            psigma,
            stats: st,
            past: 0,
            kv,
        }
    }
}

/// Which stages [`TimesFm::debug_prefill`] returns (valid patches only; `p0` is the first valid patch index).
pub struct PrefillTrace {
    /// First non-padded patch index in the padded context.
    pub p0: usize,
    /// Tokenizer output `[n][1280]`.
    pub embed: Vec<f32>,
    /// Output of each of the 20 blocks `[n][1280]`.
    pub layers: Vec<Vec<f32>>,
    /// Point head at the last patch, before de-normalisation `[1280]`.
    pub point_out: Vec<f32>,
    /// Quantile head at the last patch, before de-normalisation `[10240]`.
    pub quant_out: Vec<f32>,
}

/// Forecast options. `Default` is the configuration `bench_out/tfm_run.py` uses for the PyTorch reference.
#[derive(Clone, Debug)]
pub struct ForecastCfg {
    /// Context cap (rounded up to a multiple of 32); shorter series are front-padded to it for the global statistics.
    pub ctx: usize,
    /// `normalize_inputs`.
    pub normalize: bool,
    /// `force_flip_invariance`.
    pub flip: bool,
    /// `use_continuous_quantile_head`.
    pub continuous_quantile: bool,
    /// `fix_quantile_crossing`.
    pub fix_crossing: bool,
    /// `infer_is_positive`.
    pub positive: bool,
    /// Length the batch is padded to for the *global* mean/std (the reference pads every series of a batch to its
    /// longest member, capped at `ctx`); 0 means `ctx`. Only the normalisation statistics see the padding.
    pub pad_ctx: usize,
}

impl Default for ForecastCfg {
    fn default() -> Self {
        Self {
            ctx: 1024,
            normalize: true,
            flip: true,
            continuous_quantile: true,
            fix_crossing: true,
            positive: true,
            pad_ctx: 0,
        }
    }
}

/// The loaded TimesFM-2.5 model.
pub struct TimesFm {
    tokenizer: ResBlock,
    layers: Vec<Layer>,
    point: ResBlock,
    quant: ResBlock,
    fmt: WeightFormat,
}

impl TimesFm {
    /// Load the safetensors checkpoint (file or directory) with the given weight format.
    pub fn try_load(path: &str, fmt: WeightFormat) -> Result<Self, String> {
        let ck = Checkpoint::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let vec = |n: String, len: usize| -> Result<Vec<f32>, String> {
            let v = ck.tensor(&n).map_err(|e| format!("{n}: {e}"))?.values;
            if v.len() == len {
                Ok(v)
            } else {
                Err(format!("{n}: expected {len} values, found {}", v.len()))
            }
        };
        let mut layers = Vec::with_capacity(NL);
        for i in 0..NL {
            let p = format!("stacked_xf.{i}");
            let pds = vec(format!("{p}.attn.per_dim_scale.per_dim_scale"), HD)?
                .iter()
                .map(|&v| (1.442_695_041_f64 / (HD as f64).sqrt()) as f32 * softplus(v))
                .collect();
            layers.push(Layer {
                qkv: Linear::load(&ck, &format!("{p}.attn.qkv_proj.weight"), fmt)?,
                out: Linear::load(&ck, &format!("{p}.attn.out.weight"), fmt)?,
                ff0: Linear::load(&ck, &format!("{p}.ff0.weight"), fmt)?,
                ff1: Linear::load(&ck, &format!("{p}.ff1.weight"), fmt)?,
                pre_attn: vec(format!("{p}.pre_attn_ln.scale"), D)?,
                post_attn: vec(format!("{p}.post_attn_ln.scale"), D)?,
                pre_ff: vec(format!("{p}.pre_ff_ln.scale"), D)?,
                post_ff: vec(format!("{p}.post_ff_ln.scale"), D)?,
                q_ln: vec(format!("{p}.attn.query_ln.scale"), HD)?,
                k_ln: vec(format!("{p}.attn.key_ln.scale"), HD)?,
                pds,
            });
        }
        let m = Self {
            tokenizer: ResBlock::load(&ck, "tokenizer", true, fmt)?,
            layers,
            point: ResBlock::load(&ck, "output_projection_point", false, fmt)?,
            quant: ResBlock::load(&ck, "output_projection_quantiles", false, fmt)?,
            fmt,
        };
        // the shapes the forward pass relies on
        let ok = m.tokenizer.hid.n_in == 2 * P
            && m.tokenizer.out.n_out == D
            && m.point.out.n_out == O * Q
            && m.quant.out.n_out == OS * Q
            && m.layers.iter().all(|l| {
                l.qkv.n_in == D
                    && l.qkv.n_out == 3 * D
                    && l.out.n_in == D
                    && l.ff0.n_out == D
                    && l.ff1.n_in == D
            })
            && m.point.hid.n_in == D
            && m.quant.hid.n_in == D;
        if ok {
            Ok(m)
        } else {
            Err("checkpoint tensor shapes do not match TimesFM-2.5 (200M)".to_string())
        }
    }

    /// [`TimesFm::try_load`], panicking on error (CLI convenience).
    pub fn load(path: &str, fmt: WeightFormat) -> Self {
        Self::try_load(path, fmt).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Resident bytes of all weight matrices.
    pub fn weight_bytes(&self) -> usize {
        self.tokenizer.bytes()
            + self.point.bytes()
            + self.quant.bytes()
            + self
                .layers
                .iter()
                .map(|l| l.qkv.bytes() + l.out.bytes() + l.ff0.bytes() + l.ff1.bytes())
                .sum::<usize>()
    }

    /// The weight format this model was loaded with.
    pub fn format(&self) -> WeightFormat {
        self.fmt
    }

    /// Run `n_new[i]` new tokens (`inputs[i]`: `[n_new][64]`) of every lane through all blocks, appending to each
    /// lane's KV cache. Returns the final hidden states `[sum n_new][1280]`. `trace` receives the embedding and every
    /// block's output.
    fn forward(
        &self,
        lanes: &mut [Lane],
        inputs: &[&[f32]],
        mut trace: Option<&mut Vec<Vec<f32>>>,
    ) -> Vec<f32> {
        let counts: Vec<usize> = inputs.iter().map(|t| t.len() / (2 * P)).collect();
        let total: usize = counts.iter().sum();
        let mut tok_in = Vec::with_capacity(total * 2 * P);
        for t in inputs {
            tok_in.extend_from_slice(t);
        }
        let mut x = self.tokenizer.apply(&tok_in, total, D);
        if let Some(t) = trace.as_deref_mut() {
            t.push(x.clone());
        }
        let slots = lanes[0].kv.len();
        let mut attn_o = vec![0f32; total * D];
        let mut offs = Vec::with_capacity(lanes.len());
        let mut o = 0;
        for c in &counts {
            offs.push(o);
            o += c;
        }
        for (li, ly) in self.layers.iter().enumerate() {
            // attention
            let h = rms_rows(&x, &ly.pre_attn);
            let mut qkv = vec![0f32; total * 3 * D];
            ly.qkv.apply(&h, total, 3 * D, &mut qkv);
            {
                let mut jobs: Vec<(&mut Lane, &[f32], &mut [f32], usize)> =
                    Vec::with_capacity(lanes.len());
                let mut rest_o: &mut [f32] = &mut attn_o;
                let mut rest_q: &[f32] = &qkv;
                for (lane, &c) in lanes.iter_mut().zip(&counts) {
                    let (ao, r1) = rest_o.split_at_mut(c * D);
                    let (qq, r2) = rest_q.split_at(c * 3 * D);
                    rest_o = r1;
                    rest_q = r2;
                    jobs.push((lane, qq, ao, c));
                }
                jobs.into_par_iter()
                    .for_each(|(lane, qq, ao, c)| attend(ly, lane, li % slots, qq, ao, c));
            }
            let mut ao = vec![0f32; total * D];
            ly.out.apply(&attn_o, total, D, &mut ao);
            ao.par_chunks_mut(D)
                .zip(x.par_chunks_mut(D))
                .for_each(|(a, xr)| {
                    rms_row(a, &ly.post_attn);
                    for i in 0..D {
                        xr[i] += a[i];
                    }
                });
            // feed-forward
            let h = rms_rows(&x, &ly.pre_ff);
            let mut f0 = vec![0f32; total * D];
            ly.ff0.apply(&h, total, D, &mut f0);
            f0.par_iter_mut().for_each(|v| *v = swish(*v));
            let mut f1 = vec![0f32; total * D];
            ly.ff1.apply(&f0, total, D, &mut f1);
            f1.par_chunks_mut(D)
                .zip(x.par_chunks_mut(D))
                .for_each(|(a, xr)| {
                    rms_row(a, &ly.post_ff);
                    for i in 0..D {
                        xr[i] += a[i];
                    }
                });
            if let Some(t) = trace.as_deref_mut() {
                t.push(x.clone());
            }
        }
        for (lane, &c) in lanes.iter_mut().zip(&counts) {
            lane.past += c;
        }
        x
    }

    /// Stage-by-stage prefill of one decode stream, for parity checks. `x`/`masks` are the reference's `decode()` input
    /// (`[ctx]`, globally normalised) and padding flags (1.0 = padded).
    pub fn debug_prefill(&self, x: &[f32], masks: &[f32]) -> Result<PrefillTrace, String> {
        if x.is_empty() || x.len() % P != 0 || masks.len() != x.len() {
            return Err(
                "debug_prefill: x and masks must have equal length, a positive multiple of 32"
                    .into(),
            );
        }
        let np = x.len() / P;
        let p0 = (0..np)
            .find(|&j| masks[j * P + P - 1] == 0.0)
            .ok_or("debug_prefill: every patch is padding")?;
        let m: Vec<bool> = masks[p0 * P..].iter().map(|&v| v != 0.0).collect();
        let mut lanes = vec![Lane::new(&x[p0 * P..], &m, 0, false)];
        let toks = lanes[0].toks.clone();
        let mut tr = Vec::new();
        let xs = self.forward(&mut lanes, &[&toks], Some(&mut tr));
        let n = lanes[0].n;
        let last = &xs[(n - 1) * D..n * D];
        let point_out = self.point.apply(last, 1, O * Q);
        let quant_out = self.quant.apply(last, 1, OS * Q);
        let embed = tr.remove(0);
        Ok(PrefillTrace {
            p0,
            embed,
            layers: tr,
            point_out,
            quant_out,
        })
    }

    /// Forecast `horizon` steps for each series. `inputs` are histories of any length (including 0) and may contain
    /// non-finite values: leading non-finite points are dropped, later ones are forward-filled, and a series with no
    /// finite point is treated as a single 0. Only the last `cfg.ctx` points are used. Returns
    /// `[series][horizon][10]` (channel 0 = mean, 1..=9 = q0.1..q0.9; the point forecast is channel 5), in the original
    /// units. Total: never panics on any input; `horizon == 0` or no series gives empty rows, and if a row would contain
    /// a non-finite value (overflow on extreme magnitudes) it is replaced by the persistence forecast (last finite
    /// input value in every channel). Deterministic, and each series' result is bit-identical regardless of which other
    /// series share the call or how many threads run.
    pub fn forecast(
        &self,
        inputs: &[&[f32]],
        horizon: usize,
        cfg: &ForecastCfg,
    ) -> Vec<Vec<[f32; Q]>> {
        if horizon == 0 || inputs.is_empty() {
            return vec![Vec::new(); inputs.len()];
        }
        let cleaned: Vec<Vec<f32>> = inputs.iter().map(|i| sanitize(i)).collect();
        let inputs: Vec<&[f32]> = cleaned.iter().map(|c| c.as_slice()).collect();
        let ctx = cfg.ctx.max(P).div_ceil(P) * P;
        let max_h = horizon.div_ceil(O).max(1) * O;
        let steps = (max_h - 1) / O;
        let use_cq = cfg.continuous_quantile && max_h <= OS;
        let keep_all = steps > 0;
        let nser = inputs.len();
        let nsign = if cfg.flip { 2 } else { 1 };

        // per-series global statistics and lanes
        struct Meta {
            mu: f32,
            sigma: f32,
            positive: bool,
            last: f32,
        }
        let mut metas = Vec::with_capacity(nser);
        let mut lanes: Vec<Lane> = Vec::with_capacity(nser * nsign);
        for inp in inputs {
            let v: &[f32] = if inp.len() > ctx {
                &inp[inp.len() - ctx..]
            } else {
                inp
            };
            let v: Vec<f32> = if v.is_empty() { vec![0.0] } else { v.to_vec() };
            let total_len = (if cfg.pad_ctx > 0 {
                cfg.pad_ctx.min(ctx)
            } else {
                ctx
            })
            .max(v.len())
            .div_ceil(P)
                * P;
            let pad = total_len - v.len();
            let positive = cfg.positive && v.iter().all(|&a| a >= 0.0);
            let (mut mu, mut sigma) = (0f32, 1f32);
            if cfg.normalize {
                // torch.mean / torch.std (unbiased) over the *padded* vector, zeros included
                let n = total_len as f64;
                let m = v.iter().map(|&a| f64::from(a)).sum::<f64>() / n;
                let ss = v.iter().map(|&a| (f64::from(a) - m).powi(2)).sum::<f64>()
                    + (pad as f64) * m * m;
                mu = m as f32;
                sigma = (ss / (n - 1.0)).sqrt() as f32;
            }
            let xn: Vec<f32> = if cfg.normalize {
                v.iter().map(|&a| revin_fwd(a, mu, sigma)).collect()
            } else {
                v.clone()
            };
            // keep only patches that are not fully padded (exact, see module docs)
            let skip = pad / P * P;
            let keep = pad - skip;
            let mut xs = vec![0f32; keep];
            xs.extend_from_slice(&xn);
            let mut ms = vec![true; keep];
            ms.extend(std::iter::repeat(false).take(xn.len()));
            for s in 0..nsign {
                if s == 0 {
                    lanes.push(Lane::new(&xs, &ms, steps, keep_all));
                } else {
                    let neg: Vec<f32> = xs.iter().map(|a| -a).collect();
                    lanes.push(Lane::new(&neg, &ms, steps, keep_all));
                }
            }
            metas.push(Meta {
                mu,
                sigma,
                positive,
                last: v.last().copied().unwrap_or(0.0),
            });
        }

        // prefill + autoregressive decode, lane-batched
        let nl = lanes.len();
        let mut pf: Vec<Vec<[f32; Q]>> = vec![Vec::with_capacity(max_h); nl];
        let toks: Vec<Vec<f32>> = lanes.iter().map(|l| l.toks.clone()).collect();
        let tr: Vec<&[f32]> = toks.iter().map(|t| t.as_slice()).collect();
        let hs = self.forward(&mut lanes, &tr, None);
        let mut last_rows = vec![0f32; nl * D];
        let mut off = 0;
        for (i, l) in lanes.iter().enumerate() {
            off += l.n;
            last_rows[i * D..(i + 1) * D].copy_from_slice(&hs[(off - 1) * D..off * D]);
        }
        drop(hs);
        let po = self.point.apply(&last_rows, nl, O * Q);
        let mut prior: Vec<Vec<f32>> = Vec::with_capacity(nl);
        for i in 0..nl {
            let (mu, sg) = (
                *lanes[i].pmu.last().unwrap(),
                *lanes[i].psigma.last().unwrap(),
            );
            let mut rows = Vec::with_capacity(O);
            for r in 0..O {
                let mut a = [0f32; Q];
                for q in 0..Q {
                    a[q] = po[i * O * Q + r * Q + q] * sg + mu;
                }
                rows.push(a);
            }
            prior.push(rows.iter().map(|a| a[ARIDX]).collect());
            pf[i].extend(rows);
        }
        // continuous quantile head (last patch of the prefill, first max_h rows)
        let qs: Option<Vec<f32>> = if use_cq {
            Some(self.quant.apply(&last_rows, nl, max_h * Q))
        } else {
            None
        };
        let qs_rows = |i: usize| -> Vec<[f32; Q]> {
            let q = qs.as_ref().unwrap();
            let (mu, sg) = (
                *lanes[i].pmu.last().unwrap(),
                *lanes[i].psigma.last().unwrap(),
            );
            (0..max_h)
                .map(|r| {
                    let mut a = [0f32; Q];
                    for c in 0..Q {
                        a[c] = q[i * max_h * Q + r * Q + c] * sg + mu;
                    }
                    a
                })
                .collect()
        };
        let qs_per_lane: Vec<Vec<[f32; Q]>> = if use_cq {
            (0..nl).map(qs_rows).collect()
        } else {
            Vec::new()
        };

        for _ in 0..steps {
            let mut new_in: Vec<Vec<f32>> = Vec::with_capacity(nl);
            let mut last_stats: Vec<Stats> = Vec::with_capacity(nl);
            let mut final_ms: Vec<(f32, f32)> = Vec::with_capacity(nl);
            for i in 0..nl {
                let mut st = lanes[i].stats;
                let mut t = vec![0f32; (O / P) * 2 * P];
                let no_mask = [false; P];
                for pi in 0..O / P {
                    let xs = &prior[i][pi * P..(pi + 1) * P];
                    st = update_stats(st, xs, &no_mask);
                    for j in 0..P {
                        t[pi * 2 * P + j] = revin_fwd(xs[j], st.mu, st.sigma);
                    }
                }
                final_ms.push((st.mu, st.sigma));
                last_stats.push(st);
                new_in.push(t);
            }
            for (l, s) in lanes.iter_mut().zip(&last_stats) {
                l.stats = *s;
            }
            let tr: Vec<&[f32]> = new_in.iter().map(|t| t.as_slice()).collect();
            let hs = self.forward(&mut lanes, &tr, None);
            let m = O / P;
            let mut rows_in = vec![0f32; nl * D];
            for i in 0..nl {
                rows_in[i * D..(i + 1) * D]
                    .copy_from_slice(&hs[((i + 1) * m - 1) * D..(i + 1) * m * D]);
            }
            let po = self.point.apply(&rows_in, nl, O * Q);
            for i in 0..nl {
                let (mu, sg) = final_ms[i];
                let mut rows = Vec::with_capacity(O);
                for r in 0..O {
                    let mut a = [0f32; Q];
                    for q in 0..Q {
                        a[q] = po[i * O * Q + r * Q + q] * sg + mu;
                    }
                    rows.push(a);
                }
                prior[i] = rows.iter().map(|a| a[ARIDX]).collect();
                pf[i].extend(rows);
            }
        }

        // combine signs / continuous head / crossing / de-normalise / positivity
        let flipq = |a: [f32; Q]| -> [f32; Q] {
            let mut b = [0f32; Q];
            b[0] = a[0];
            for q in 1..Q {
                b[q] = a[Q - q];
            }
            b
        };
        let mut result = Vec::with_capacity(nser);
        for (si, meta) in metas.iter().enumerate() {
            let mut full: Vec<[f32; Q]> = pf[si * nsign].clone();
            let mut qsp: Vec<[f32; Q]> = if use_cq {
                qs_per_lane[si * nsign].clone()
            } else {
                Vec::new()
            };
            if cfg.flip {
                let fl = &pf[si * nsign + 1];
                for r in 0..full.len() {
                    let f = flipq(fl[r]);
                    for q in 0..Q {
                        full[r][q] = (full[r][q] - f[q]) / 2.0;
                    }
                }
                if use_cq {
                    let fl = &qs_per_lane[si * nsign + 1];
                    for r in 0..qsp.len() {
                        let f = flipq(fl[r]);
                        for q in 0..Q {
                            qsp[r][q] = (qsp[r][q] - f[q]) / 2.0;
                        }
                    }
                }
            }
            if use_cq {
                for r in 0..full.len() {
                    for &qi in &[1usize, 2, 3, 4, 6, 7, 8, 9] {
                        full[r][qi] = qsp[r][qi] - qsp[r][5] + full[r][5];
                    }
                }
            }
            full.truncate(horizon);
            if cfg.fix_crossing {
                for row in full.iter_mut() {
                    for i in [4usize, 3, 2, 1] {
                        row[i] = if row[i] < row[i + 1] {
                            row[i]
                        } else {
                            row[i + 1]
                        };
                    }
                    for i in [6usize, 7, 8, 9] {
                        row[i] = if row[i] > row[i - 1] {
                            row[i]
                        } else {
                            row[i - 1]
                        };
                    }
                }
            }
            for row in full.iter_mut() {
                for v in row.iter_mut() {
                    if cfg.normalize {
                        *v = *v * meta.sigma + meta.mu;
                    }
                    if meta.positive {
                        *v = v.max(0.0);
                    }
                }
            }
            if full.iter().any(|r| r.iter().any(|v| !v.is_finite())) {
                full = vec![[meta.last; Q]; horizon];
            }
            result.push(full);
        }
        result
    }
}

/// Make an arbitrary history usable, with the reference package's semantics (`strip_leading_nans` +
/// `linear_interpolation`): leading non-finite points are dropped, interior non-finite runs are linearly interpolated
/// between their finite neighbours (computed in f64 like `np.interp`), trailing ones hold the last finite value, and
/// "nothing finite" (including an empty slice) maps to a single `0.0`. Total.
pub fn sanitize(x: &[f32]) -> Vec<f32> {
    let first = match x.iter().position(|v| v.is_finite()) {
        Some(i) => i,
        None => return vec![0.0],
    };
    let x = &x[first..];
    let mut out = Vec::with_capacity(x.len());
    let mut i = 0;
    while i < x.len() {
        if x[i].is_finite() {
            out.push(x[i]);
            i += 1;
            continue;
        }
        let start = i; // run of non-finite values [start, end)
        while i < x.len() && !x[i].is_finite() {
            i += 1;
        }
        let left = f64::from(x[start - 1]); // exists: the first element is finite
        if i < x.len() {
            let right = f64::from(x[i]);
            let span = (i - (start - 1)) as f64;
            for k in start..i {
                let t = (k - (start - 1)) as f64 / span;
                out.push((left + (right - left) * t) as f32);
            }
        } else {
            out.extend(std::iter::repeat(x[start - 1]).take(i - start));
        }
    }
    out
}

/// Rotary + q/k RMSNorm + per-dim scale on one head, then cache the key/value and attend.
fn attend(ly: &Layer, lane: &mut Lane, slot: usize, qkv: &[f32], out: &mut [f32], count: usize) {
    let half = HD / 2;
    let ts: Vec<f32> = (0..half)
        .map(|i| 10000f32.powf(2.0 * i as f32 / HD as f32))
        .collect();
    let start = lane.past;
    let mut qn = vec![0f32; count * D];
    {
        let (kc, vc) = &mut lane.kv[slot];
        for t in 0..count {
            let pos = (start + t) as f32;
            let row = &qkv[t * 3 * D..(t + 1) * 3 * D];
            let (sin, cos): (Vec<f32>, Vec<f32>) = ts
                .iter()
                .map(|&s| {
                    let a = pos / s;
                    (a.sin(), a.cos())
                })
                .unzip();
            for h in 0..NH {
                let rot = |src: &[f32], dst: &mut [f32]| kernels::rotary(src, &cos, &sin, dst);
                let q = &mut qn[t * D + h * HD..t * D + (h + 1) * HD];
                rot(&row[h * HD..(h + 1) * HD], q);
                rms_row(q, &ly.q_ln);
                for i in 0..HD {
                    q[i] *= ly.pds[i];
                }
                let kd = &mut kc[(start + t) * D + h * HD..(start + t) * D + (h + 1) * HD];
                rot(&row[D + h * HD..D + (h + 1) * HD], kd);
                rms_row(kd, &ly.k_ln);
            }
            vc[(start + t) * D..(start + t + 1) * D].copy_from_slice(&row[2 * D..3 * D]);
        }
    }
    let (kc, vc) = &lane.kv[slot];
    let mut sc = vec![0f32; start + count];
    for t in 0..count {
        let len = start + t + 1;
        for h in 0..NH {
            let q = &qn[t * D + h * HD..t * D + (h + 1) * HD];
            let o = &mut out[t * D + h * HD..t * D + (h + 1) * HD];
            kernels::attention_head(q, kc, vc, D, h * HD, len, &mut sc, o);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_gemm_matches_naive() {
        let (m, k, n) = (13usize, 40usize, 64usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 7919 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 104729 % 97) as f32 - 48.0) / 48.0)
            .collect();
        let lin = Linear::pack(&w, n, k, WeightFormat::F32);
        let mut out = vec![0f32; m * n];
        lin.apply(&a, m, n, &mut out);
        for r in 0..m {
            for c in 0..n {
                let e: f32 = (0..k).map(|i| a[r * k + i] * w[c * k + i]).sum();
                assert!(
                    (out[r * n + c] - e).abs() < 1e-4,
                    "{r},{c}: {} vs {e}",
                    out[r * n + c]
                );
            }
        }
        let mut part = vec![0f32; m * NR];
        lin.apply(&a, m, NR, &mut part);
        for r in 0..m {
            for c in 0..NR {
                assert!((part[r * NR + c] - out[r * n + c]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn running_stats_match_direct_mean_std() {
        let x: Vec<f32> = (0..96)
            .map(|i| (i as f32 * 0.37).sin() * 3.0 + 2.0)
            .collect();
        let mut st = Stats {
            n: 0.0,
            mu: 0.0,
            sigma: 0.0,
        };
        let nm = [false; P];
        for c in x.chunks(P) {
            st = update_stats(st, c, &nm);
        }
        let m = x.iter().sum::<f32>() / 96.0;
        let sd = (x.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / 96.0).sqrt();
        assert!((st.mu - m).abs() < 1e-5 && (st.sigma - sd).abs() < 1e-5);
    }

    #[test]
    fn kernels_are_total() {
        use super::kernels::*;
        let mut e: [f32; 0] = [];
        softmax(&mut e);
        rms_norm(&mut e, &[]);
        let mut x = [f32::NAN, 1.0, f32::INFINITY];
        softmax(&mut x);
        assert!(x.iter().all(|v| v.is_finite()) && (x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let mut y = [f32::NEG_INFINITY; 4];
        softmax(&mut y);
        assert!(y.iter().all(|&v| (v - 0.25).abs() < 1e-7));
        let mut o = [1.0f32; HD];
        attention_head(&[0.0; HD], &[], &[], 0, 0, 5, &mut [], &mut o);
        assert!(o.iter().all(|&v| v == 0.0));
        attention_head(
            &[0.0; 3],
            &[0.0; 10],
            &[0.0; 10],
            10,
            9,
            5,
            &mut [0.0; 5],
            &mut o,
        );
        rotary(&[1.0; 3], &[1.0; 40], &[0.0; 40], &mut [0.0; 5]);
        assert_eq!(sanitize(&[]), vec![0.0]);
        assert_eq!(
            sanitize(&[f32::NAN, 2.0, f32::NAN, f32::INFINITY, 5.0, f32::NAN]),
            vec![2.0, 3.0, 4.0, 5.0, 5.0]
        );
    }
}
