//! `toto` — Datadog's **Toto** (Toto-Open-Base-1.0, 151M) forecasting transformer, forward pass written natively in
//! Rust and loaded from the real `Datadog/Toto-Open-Base-1.0` safetensors checkpoint. No torch, no ONNX, no `unsafe`.
//!
//! This is a port of what the reference does (`toto-ts` 0.2.0: `model/backbone.py`, `scaler.py`, `transformer.py`,
//! `attention.py`, `rope.py`, `distribution.py`, `inference/forecaster.py`), including its quirks, which were
//! verified numerically against PyTorch (`bin/toto_parity.rs`):
//!
//! * **Input scaling** (`CausalPatchStdMeanScaler`, `stabilize_with_global`): Welford causal mean / unbiased std over the
//!   non-padded points in f64, `sqrt(var + 0.1)`, clamped to `[max(0.1, 1e-10 g), 1e10 g]` with `g` the global std of the
//!   context; every patch uses the statistics at its *last* point; padded positions are scaled too (`(0 - mu) / sigma`).
//! * **Patch embedding**: `Linear(64, 768)` on non-overlapping 64-point patches. Padding is **not** masked in attention
//!   (it only changes the scaler), so padded patches are real tokens.
//! * **Blocks** (12): `x = x + attn(rms(x)); x = x + mlp(rms(x))`, RMSNorm `x / sqrt(mean x^2 + 1e-8) * scale`,
//!   SwiGLU MLP (`w12` -> `[gate | up]`, `silu(gate) * up`, `w3`). Layers 0..10 are time-wise (causal, rotary), layer 11 is
//!   space-wise (bidirectional across the variates of one item at each patch position, no rotary).
//! * **qkv layout** is `(qkv head_dim n_heads)` — head index varies fastest — and the attention output is `(n_heads head_dim)`.
//! * **XPos rotary** (interleaved pairs, `theta = 1e4`, `scale_base = 512`): q is multiplied and k divided by
//!   `scale[j mod 32] ^ ((pos - floor(max_pos / 2)) / 512)` where `max_pos` is the largest position **of the call that
//!   produced the token** (prefill: last context patch; each KV-cached decode step: that token itself). This is why the
//!   reference's KV-cached and uncached decoding differ; the leaderboard uses the KV cache, so this port does too.
//! * **Head**: `unembed Linear(768, 768*64)` on the last patch position, then a mixture of 24 Student-T components
//!   (`df = 2 + softplus`, `scale = softplus`, softmax weights) per output step, de-normalised by the last patch's
//!   scaler statistics. Every patch emits the next 64 steps; longer horizons are decoded autoregressively by feeding the
//!   sampled patch back.
//!
//! # Forecast modes
//!
//! * [`Toto::forecast_samples`] — what the GIFT-Eval leaderboard row does: `S` independent sample paths (default 256),
//!   quantiles are order statistics of the samples. Exactly reproducing PyTorch's samples is impossible (the reference's
//!   random stream is torch's, on GPU, under `torch.compile`); this port uses its own counter-based generator keyed by
//!   `(seed, step, chain, variate)`, so results are deterministic and independent of batch composition and threads.
//! * [`Toto::forecast_mean`] — `generate_mean`: feed back the mixture mean (deterministic, parity-checked).
//! * [`Toto::forecast_analytic`] — closed-form quantiles of the mixture at every step, with the mean fed back between
//!   patches (so for horizons > 64 the spread of later patches is conditional on the mean path, not marginal).
//!
//! # Exact shortcuts (no approximation)
//!
//! The reference repeats the context `S` times and prefills all copies; the prefill is identical for every copy, so it is
//! computed once and its KV cache is shared by all sample chains. Heads/unembedding are only evaluated for the output
//! steps actually needed, and only at the last position.
//!
//! # Totality
//!
//! No `unsafe`, no `unwrap` on user data, no fast-math. Non-finite or `|x| >= f32::MAX/2` inputs are *masked* (treated like
//! padding: value 0, weight 0 in the scaler). Empty groups / zero horizon / zero samples return empty results.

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
    clippy::unnecessary_map_or,
    clippy::needless_option_as_deref
)]
#![allow(clippy::needless_range_loop)]

use crate::data::safetensors::Checkpoint;
use rayon::prelude::*;

/// Output-column panel width of the packed GEMM.
const NR: usize = 16;
#[cfg(target_feature = "avx512f")]
const MR: usize = 12;
#[cfg(not(target_feature = "avx512f"))]
const MR: usize = 6;

#[cfg(target_feature = "fma")]
#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}
#[cfg(not(target_feature = "fma"))]
#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    a * b + c
}

/// `x * sigmoid(x)`.
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `torch.nn.functional.softplus` (beta 1, threshold 20).
#[inline(always)]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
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

/// `y = x W^T + b` for an `[out, in]` PyTorch `Linear` weight, stored as 16-column panels (`[k][16]`) so the
/// micro-kernel streams one contiguous weight row per `k`. Accumulation order per output element is independent of the
/// number of rows, so results do not depend on batching.
pub struct Linear {
    /// Output features.
    pub n_out: usize,
    /// Input features.
    pub n_in: usize,
    w: Wts,
    bias: Option<Vec<f32>>,
}

impl Linear {
    /// Pack a row-major `[n_out, n_in]` weight (`n_out` must be a multiple of 16).
    pub fn pack(
        w: &[f32],
        bias: Option<Vec<f32>>,
        n_out: usize,
        n_in: usize,
        fmt: WeightFormat,
    ) -> Result<Self, String> {
        if w.len() != n_out * n_in {
            return Err(format!(
                "weight has {} values, expected {n_out}x{n_in}",
                w.len()
            ));
        }
        if n_out % NR != 0 {
            return Err(format!("n_out {n_out} must be a multiple of {NR}"));
        }
        if let Some(b) = &bias {
            if b.len() != n_out {
                return Err(format!("bias has {} values, expected {n_out}", b.len()));
            }
        }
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
        Ok(Self {
            n_out,
            n_in,
            w,
            bias,
        })
    }

    /// Load `name.weight` (+ `name.bias` when `bias`) from a checkpoint.
    pub fn load(
        ck: &Checkpoint,
        name: &str,
        bias: bool,
        fmt: WeightFormat,
    ) -> Result<Self, String> {
        let t = ck
            .tensor(&format!("{name}.weight"))
            .map_err(|e| format!("{name}.weight: {e}"))?;
        if t.shape.len() != 2 {
            return Err(format!("{name}.weight must be 2-d"));
        }
        let b = if bias {
            Some(
                ck.tensor(&format!("{name}.bias"))
                    .map_err(|e| format!("{name}.bias: {e}"))?
                    .values,
            )
        } else {
            None
        };
        Self::pack(&t.values, b, t.shape[0], t.shape[1], fmt)
    }

    /// Bytes of resident weight storage.
    pub fn bytes(&self) -> usize {
        let b = self.bias.as_ref().map_or(0, |b| b.len() * 4);
        b + match &self.w {
            Wts::F32(v) => v.len() * 4,
            Wts::Bf16(v) => v.len() * 2,
            Wts::I8(v, s) => v.len() + s.len() * 4,
        }
    }

    /// `out[m x ncols] = a[m x n_in] W[..ncols]^T + b` — only the first `ncols` output features are computed.
    pub fn apply(&self, a: &[f32], m: usize, ncols: usize, out: &mut [f32]) {
        let k = self.n_in;
        assert_eq!(a.len(), m * k, "Linear::apply input size");
        assert_eq!(out.len(), m * ncols, "Linear::apply output size");
        assert!(
            ncols % NR == 0 && ncols <= self.n_out,
            "Linear::apply ncols"
        );
        if m == 0 || ncols == 0 {
            return;
        }
        let np = ncols / NR;
        // pack A once into row tiles [tile][k][R] so the micro-kernel reads both operands sequentially
        let tiles: Vec<(usize, usize)> = {
            let mut t = Vec::new();
            let mut r = 0;
            while r < m {
                let rr = MR.min(m - r);
                t.push((r, rr));
                r += rr;
            }
            t
        };
        let mut apack = vec![0f32; m * k];
        {
            let mut rest: &mut [f32] = &mut apack;
            let mut jobs: Vec<(usize, usize, &mut [f32])> = Vec::with_capacity(tiles.len());
            for &(r0, rr) in &tiles {
                let (head, tail) = rest.split_at_mut(rr * k);
                rest = tail;
                jobs.push((r0, rr, head));
            }
            jobs.into_par_iter().for_each(|(r0, rr, dst)| {
                for kk in 0..k {
                    for i in 0..rr {
                        dst[kk * rr + i] = a[(r0 + i) * k + kk];
                    }
                }
            });
        }
        let mut buf = vec![0f32; np * m * NR];
        match &self.w {
            Wts::F32(w) => buf.par_chunks_mut(m * NR).enumerate().for_each(|(p, c)| {
                gemm_panel(&apack, &tiles, k, &w[p * k * NR..(p + 1) * k * NR], c)
            }),
            Wts::Bf16(w) => buf.par_chunks_mut(m * NR).enumerate().for_each(|(p, c)| {
                gemm_panel(&apack, &tiles, k, &w[p * k * NR..(p + 1) * k * NR], c)
            }),
            Wts::I8(w, s) => buf.par_chunks_mut(m * NR).enumerate().for_each(|(p, c)| {
                gemm_panel(&apack, &tiles, k, &w[p * k * NR..(p + 1) * k * NR], c);
                let sc = &s[p * NR..(p + 1) * NR];
                for row in c.chunks_exact_mut(NR) {
                    for j in 0..NR {
                        row[j] *= sc[j];
                    }
                }
            }),
        }
        let bias = self.bias.as_deref();
        out.par_chunks_mut(ncols).enumerate().for_each(|(r, row)| {
            for p in 0..np {
                let src = &buf[(p * m + r) * NR..(p * m + r + 1) * NR];
                let dst = &mut row[p * NR..(p + 1) * NR];
                match bias {
                    Some(b) => {
                        for j in 0..NR {
                            dst[j] = src[j] + b[p * NR + j];
                        }
                    }
                    None => dst.copy_from_slice(src),
                }
            }
        });
    }
}

/// `R`-row register tile: `out[r][..16] = sum_k ap[k][r] * wp[k][..16]` (fused multiply-add in `k` order).
#[inline(always)]
fn micro<E: Elem, const R: usize>(ap: &[f32], wp: &[E], out: &mut [f32]) {
    let mut acc = [[0f32; NR]; R];
    for (ak, wk) in ap.chunks_exact(R).zip(wp.chunks_exact(NR)) {
        let mut wf = [0f32; NR];
        for j in 0..NR {
            wf[j] = wk[j].f();
        }
        for r in 0..R {
            let av = ak[r];
            for j in 0..NR {
                acc[r][j] = fma(av, wf[j], acc[r][j]);
            }
        }
    }
    for r in 0..R {
        out[r * NR..(r + 1) * NR].copy_from_slice(&acc[r]);
    }
}

/// One 16-column weight panel against all packed row tiles; `out` is `[m][16]`.
fn gemm_panel<E: Elem>(
    apack: &[f32],
    tiles: &[(usize, usize)],
    k: usize,
    wp: &[E],
    out: &mut [f32],
) {
    for &(r0, rr) in tiles {
        let ap = &apack[r0 * k..(r0 + rr) * k];
        let o = &mut out[r0 * NR..(r0 + rr) * NR];
        macro_rules! rem {
            ($($n:literal),*) => { match rr { MR => micro::<E, MR>(ap, wp, o), $($n => micro::<E, $n>(ap, wp, o),)* _ => {} } };
        }
        #[allow(unreachable_patterns)] // MR coincides with one of the literal remainders
        {
            rem!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// configuration

/// Architecture hyper-parameters (`config.json`) plus the scaler constants fixed in the reference code.
#[derive(Clone, Debug)]
pub struct TotoConfig {
    /// Patch size = stride = number of output steps per position.
    pub patch: usize,
    /// Model width.
    pub d: usize,
    /// Attention heads.
    pub heads: usize,
    /// Transformer layers.
    pub layers: usize,
    /// SwiGLU hidden width.
    pub mlp: usize,
    /// Mixture components.
    pub k: usize,
    /// One space-wise layer every `n` layers (`-1`: none).
    pub space_every: i64,
    /// Whether the space-wise layer opens each block of `space_every` layers.
    pub space_first: bool,
    /// `stabilize_with_global`.
    pub stabilize: bool,
    /// `scale_factor_exponent`.
    pub scale_exp: f64,
    /// `CausalPatchStdMeanScaler.minimum_scale` (default in the reference: 0.1).
    pub min_scale: f64,
}

impl TotoConfig {
    /// Parse a Toto-1.0 `config.json`.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("config.json: {e}"))?;
        let u = |k: &str| {
            v.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| format!("config.json: missing {k}"))
        };
        let scaler = v.get("scaler_cls").and_then(|x| x.as_str()).unwrap_or("");
        if !scaler.contains("CausalPatchStdMeanScaler") {
            return Err(format!("unsupported scaler_cls {scaler}"));
        }
        let dist = v
            .pointer("/output_distribution_classes/0")
            .and_then(|x| x.as_str())
            .unwrap_or("");
        if !dist.contains("MixtureOfStudentTsOutput") {
            return Err(format!("unsupported output distribution {dist}"));
        }
        let patch = u("patch_size")?;
        if u("stride")? != patch {
            return Err("stride != patch_size is not supported".into());
        }
        let cfg = Self {
            patch,
            d: u("embed_dim")?,
            heads: u("num_heads")?,
            layers: u("num_layers")?,
            mlp: u("mlp_hidden_dim")?,
            k: v.pointer("/output_distribution_kwargs/k_components")
                .and_then(|x| x.as_u64())
                .ok_or("config.json: missing k_components")? as usize,
            space_every: v
                .get("spacewise_every_n_layers")
                .and_then(|x| x.as_i64())
                .ok_or("config.json: missing spacewise_every_n_layers")?,
            space_first: v
                .get("spacewise_first")
                .and_then(|x| x.as_bool())
                .unwrap_or(true),
            stabilize: v
                .get("stabilize_with_global")
                .and_then(|x| x.as_bool())
                .unwrap_or(true),
            scale_exp: v
                .get("scale_factor_exponent")
                .and_then(|x| x.as_f64())
                .unwrap_or(10.0),
            min_scale: 0.1,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// `Toto-Open-Base-1.0`.
    pub fn open_base() -> Self {
        Self {
            patch: 64,
            d: 768,
            heads: 12,
            layers: 12,
            mlp: 3072,
            k: 24,
            space_every: 12,
            space_first: false,
            stabilize: true,
            scale_exp: 10.0,
            min_scale: 0.1,
        }
    }

    fn validate(&self) -> Result<(), String> {
        if self.heads == 0 || self.d % self.heads != 0 || (self.d / self.heads) % 2 != 0 {
            return Err("embed_dim must be divisible by num_heads with an even head width".into());
        }
        if self.patch == 0 || self.layers == 0 || self.k == 0 {
            return Err("patch_size, num_layers and k_components must be positive".into());
        }
        if self.space_every != -1
            && (self.space_every <= 0 || self.layers % self.space_every as usize != 0)
        {
            return Err("num_layers must be divisible by spacewise_every_n_layers".into());
        }
        Ok(())
    }

    /// Head width.
    pub fn head_dim(&self) -> usize {
        self.d / self.heads
    }

    /// Whether layer `i` attends over variates (space-wise) rather than time.
    pub fn is_space(&self, i: usize) -> bool {
        if self.space_every < 0 {
            return false;
        }
        let n = self.space_every as usize;
        if self.space_first {
            i % n == 0
        } else {
            i % n == n - 1
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// input scaling (CausalPatchStdMeanScaler with stabilize_with_global), f64 like the reference

/// Welford accumulator reproducing `compute_causal_statistics` element by element.
#[derive(Clone, Copy, Debug, Default)]
struct Welford {
    cw: f64,
    cv: f64,
    m2: f64,
    prev_mean: f64,
}

impl Welford {
    /// Push one point with weight `w` (0 or 1). Returns `(causal mean, scale before the global clamp)`.
    #[inline]
    fn push(&mut self, x: f64, w: f64, min_scale: f64) -> (f64, f64) {
        self.cw += w;
        self.cv += w * x;
        let denom = self.cw.max(1.0);
        let mean = self.cv / denom;
        let delta = x - self.prev_mean;
        self.m2 += delta * (x - mean) * w;
        self.prev_mean = mean;
        let var = self.m2 / (denom - 1.0).max(1.0);
        (mean, (var + min_scale).sqrt())
    }
}

/// Global (prefix) scale used to clamp the causal scale.
fn global_scale(x: &[f64], w: &[f64], min_scale: f64) -> f64 {
    let den = w.iter().sum::<f64>().max(1.0);
    let mut s = 0.0;
    for (a, b) in x.iter().zip(w) {
        s += a * b;
    }
    let mean = s / den;
    let mean = if mean.is_finite() { mean } else { 0.0 };
    let mut v = 0.0;
    for (a, b) in x.iter().zip(w) {
        let d = (a - mean) * b;
        v += d * d;
    }
    (v / den + min_scale).sqrt()
}

#[inline]
fn clamp_scale(raw: f64, gs: f64, cfg: &TotoConfig) -> f64 {
    if !cfg.stabilize {
        return raw;
    }
    let lo = cfg.min_scale.max(gs * 10f64.powf(-cfg.scale_exp));
    let hi = gs * 10f64.powf(cfg.scale_exp);
    raw.max(lo).min(hi)
}

// ---------------------------------------------------------------------------------------------------------------------
// random numbers (counter-based, so draws never depend on batching or thread count)

#[inline]
fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Small deterministic generator (splitmix64 stream).
pub struct Rng(u64);

impl Rng {
    /// A stream keyed by up to four integers.
    pub fn keyed(a: u64, b: u64, c: u64, d: u64) -> Self {
        Rng(splitmix(splitmix(splitmix(splitmix(a) ^ b) ^ c) ^ d))
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix(self.0)
    }
    /// Uniform in the open interval (0, 1).
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
    }
    /// Standard normal (Box-Muller).
    #[inline]
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    /// Gamma(shape `a` >= 1, scale 1) (Marsaglia-Tsang).
    pub fn gamma(&mut self, a: f64) -> f64 {
        let d = a - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        for _ in 0..1000 {
            let x = self.normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.uniform();
            if u.ln() < 0.5 * x * x + d - d * v3 + d * v3.ln() {
                return d * v3;
            }
        }
        d
    }
    /// Student-t with `df` degrees of freedom (`df >= 2`).
    pub fn student_t(&mut self, df: f64) -> f64 {
        let z = self.normal();
        let g = self.gamma(0.5 * df);
        z / (2.0 * g / df).sqrt()
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Student-t mixture utilities (f64)

fn ln_gamma(x: f64) -> f64 {
    // Lanczos, g = 7, n = 9
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + 7.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..500 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}

/// Regularised incomplete beta `I_x(a, b)`.
pub fn betai(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// CDF of the standard Student-t with `df` degrees of freedom.
pub fn t_cdf(t: f64, df: f64) -> f64 {
    let x = df / (df + t * t);
    let p = 0.5 * betai(0.5 * df, 0.5, x);
    if t > 0.0 {
        1.0 - p
    } else {
        p
    }
}

fn t_pdf(t: f64, df: f64) -> f64 {
    (ln_gamma(0.5 * (df + 1.0))
        - ln_gamma(0.5 * df)
        - 0.5 * (df * std::f64::consts::PI).ln()
        - 0.5 * (df + 1.0) * (1.0 + t * t / df).ln())
    .exp()
}

/// One mixture component set `(df, loc, scale, prob)`.
pub struct Mixture<'a> {
    /// Degrees of freedom per component.
    pub df: &'a [f64],
    /// Location per component (standardised units).
    pub loc: &'a [f64],
    /// Scale per component.
    pub scale: &'a [f64],
    /// Mixture weights (sum to 1).
    pub prob: &'a [f64],
}

impl Mixture<'_> {
    /// Mixture CDF.
    pub fn cdf(&self, x: f64) -> f64 {
        let mut s = 0.0;
        for i in 0..self.df.len() {
            s += self.prob[i] * t_cdf((x - self.loc[i]) / self.scale[i], self.df[i]);
        }
        s
    }
    fn pdf(&self, x: f64) -> f64 {
        let mut s = 0.0;
        for i in 0..self.df.len() {
            s +=
                self.prob[i] * t_pdf((x - self.loc[i]) / self.scale[i], self.df[i]) / self.scale[i];
        }
        s
    }
    /// Mixture mean (`sum p_k loc_k`; every component has `df > 2`).
    pub fn mean(&self) -> f64 {
        self.prob.iter().zip(self.loc).map(|(p, l)| p * l).sum()
    }
    /// `q`-quantile by safeguarded Newton / bisection on the CDF. Total: always returns a finite number for `q` in (0, 1).
    pub fn quantile(&self, q: f64) -> f64 {
        let q = q.clamp(1e-12, 1.0 - 1e-12);
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for i in 0..self.df.len() {
            lo = lo.min(self.loc[i] - self.scale[i]);
            hi = hi.max(self.loc[i] + self.scale[i]);
        }
        if !(lo.is_finite() && hi.is_finite()) {
            return 0.0;
        }
        let mut w = (hi - lo).max(1e-6);
        let mut it = 0;
        while self.cdf(lo) > q && it < 200 {
            lo -= w;
            w *= 2.0;
            it += 1;
        }
        w = (hi - lo).max(1e-6);
        it = 0;
        while self.cdf(hi) < q && it < 200 {
            hi += w;
            w *= 2.0;
            it += 1;
        }
        let mut x = 0.5 * (lo + hi);
        for _ in 0..200 {
            let f = self.cdf(x) - q;
            if f > 0.0 {
                hi = x;
            } else {
                lo = x;
            }
            let pd = self.pdf(x);
            let mut nx = if pd > 1e-300 { x - f / pd } else { f64::NAN };
            if !(nx > lo && nx < hi) {
                nx = 0.5 * (lo + hi);
            }
            if (nx - x).abs() <= 1e-13 * (1.0 + x.abs()) {
                return nx;
            }
            x = nx;
        }
        x
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// model

struct Layer {
    space: bool,
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    qkv: Linear,
    wo: Linear,
    w12: Linear,
    w3: Linear,
}

/// One item to forecast: `v` variates observed jointly over `t` time steps (row-major `[v][t]`).
#[derive(Clone, Debug)]
pub struct Group {
    /// Number of variates (jointly modelled, space-wise attention mixes them).
    pub v: usize,
    /// Context length (any value; it is front-padded to a multiple of the patch size).
    pub t: usize,
    /// Values `[v][t]`. Non-finite values are masked.
    pub data: Vec<f32>,
    /// Optional validity flags `[v][t]` (`false` = padding/missing, excluded from the scaler statistics).
    pub valid: Option<Vec<bool>>,
}

impl Group {
    /// A univariate group from a slice.
    pub fn univariate(x: &[f32]) -> Self {
        Self {
            v: 1,
            t: x.len(),
            data: x.to_vec(),
            valid: None,
        }
    }
}

/// Sampled forecast of one group.
#[derive(Clone, Debug, Default)]
pub struct SampleForecast {
    /// Variates.
    pub v: usize,
    /// Horizon.
    pub horizon: usize,
    /// Samples per point.
    pub samples: usize,
    /// `[v][h][s]`.
    pub data: Vec<f32>,
}

impl SampleForecast {
    /// The samples of variate `v`, step `h`.
    pub fn at(&self, v: usize, h: usize) -> &[f32] {
        let o = (v * self.horizon + h) * self.samples;
        &self.data[o..o + self.samples]
    }
}

/// Deterministic forecast of one group.
#[derive(Clone, Debug, Default)]
pub struct AnalyticForecast {
    /// Variates.
    pub v: usize,
    /// Horizon.
    pub horizon: usize,
    /// Mixture mean per step `[v][h]` (the `generate_mean` forecast).
    pub mean: Vec<f32>,
    /// Quantiles at the requested levels `[v][h][level]`.
    pub quantiles: Vec<f64>,
    /// The levels.
    pub levels: Vec<f64>,
}

/// The loaded model.
pub struct Toto {
    cfg: TotoConfig,
    pe: Linear,
    layers: Vec<Layer>,
    unembed: Linear,
    /// rows `[df | loc | scale | logits]`, each `k` rows
    heads: Linear,
    rope_freq: Vec<f32>,
    xpos_base: Vec<f32>,
    fmt: WeightFormat,
}

/// Per-group prefill product shared by all sample chains.
struct Pref {
    v: usize,
    /// patches (padded context)
    n: usize,
    /// per time-wise layer: keys / values `[v][n][d]` (rotated keys)
    kv: Vec<(Vec<f32>, Vec<f32>)>,
    /// causal state at the end of the context, per variate
    wf: Vec<Welford>,
    /// global scale per variate
    gs: Vec<f64>,
    /// loc / scale of the last patch per variate
    loc: Vec<f32>,
    scale: Vec<f32>,
    /// last-position hidden state `[v][d]`
    last: Vec<f32>,
}

/// Scaler + embedding inputs for one group.
struct Prepared {
    v: usize,
    n: usize,
    /// scaled patch inputs `[v][n][patch]`
    scaled: Vec<f32>,
    pref: Pref,
}

/// Tensors exposed for parity checks.
#[derive(Default)]
pub struct Trace {
    /// padded input `[v][T]`.
    pub series: Vec<f32>,
    /// `[v][T]`.
    pub scaled: Vec<f32>,
    /// `[v][T]`.
    pub loc: Vec<f32>,
    /// `[v][T]`.
    pub scale: Vec<f32>,
    /// patch embedding `[v][n][d]`.
    pub embed: Vec<f32>,
    /// output of each block `[v][n][d]`.
    pub layers: Vec<Vec<f32>>,
    /// unembed output at the last position `[v][patch][d]`.
    pub unembed_last: Vec<f32>,
    /// mixture parameters at the last position `[v][patch][k]` each.
    pub df: Vec<f32>,
    /// component locations.
    pub mloc: Vec<f32>,
    /// component scales.
    pub mscale: Vec<f32>,
    /// mixture weights.
    pub probs: Vec<f32>,
    /// affine loc / scale of the last patch `[v]`.
    pub aff_loc: Vec<f32>,
    /// affine scale.
    pub aff_scale: Vec<f32>,
    /// padded length.
    pub padded: usize,
}

#[inline]
fn is_extreme(x: f32) -> bool {
    !x.is_finite() || x.abs() >= f32::MAX / 2.0
}

fn rms_rows(x: &[f32], scale: &[f32], d: usize, out: &mut [f32]) {
    out.par_chunks_mut(d)
        .zip(x.par_chunks(d))
        .for_each(|(o, r)| {
            let mut s = 0f32;
            for v in r {
                s = fma(*v, *v, s);
            }
            let inv = 1.0 / (s / d as f32 + 1e-8).sqrt();
            for i in 0..d {
                o[i] = r[i] * inv * scale[i];
            }
        });
}

/// Rotary/xpos tables for one token position.
struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
    qs: Vec<f32>,
    ks: Vec<f32>,
}

impl Rope {
    fn new(freq: &[f32], base: &[f32], pos: f32, max_pos: f32) -> Self {
        let hd = freq.len() * 2;
        let half = base.len();
        let power = (pos - (max_pos / 2.0).floor()) / 512.0;
        let mut r = Rope {
            cos: vec![0.0; hd],
            sin: vec![0.0; hd],
            qs: vec![0.0; hd],
            ks: vec![0.0; hd],
        };
        for j in 0..hd {
            let ang = pos * freq[j / 2];
            r.cos[j] = ang.cos();
            r.sin[j] = ang.sin();
            let s = base[j % half].powf(power);
            r.qs[j] = s;
            r.ks[j] = 1.0 / s;
        }
        r
    }

    /// `t * cos * s + rotate_half(t) * sin * s` with interleaved pairs.
    #[inline]
    fn apply(&self, t: &[f32], scale: &[f32], out: &mut [f32]) {
        let hd = t.len();
        for j in 0..hd {
            let rot = if j % 2 == 0 { -t[j + 1] } else { t[j - 1] };
            out[j] = t[j] * self.cos[j] * scale[j] + rot * self.sin[j] * scale[j];
        }
    }
}

/// Split one fused qkv row into per-head `[h][d]` vectors for q, k, v (`(qkv head_dim n_heads)` layout).
#[inline]
fn split_qkv(
    row: &[f32],
    heads: usize,
    hd: usize,
    d: usize,
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
) {
    for h in 0..heads {
        for i in 0..hd {
            q[h * hd + i] = row[i * heads + h];
            k[h * hd + i] = row[d + i * heads + h];
            v[h * hd + i] = row[2 * d + i * heads + h];
        }
    }
}

impl Toto {
    /// Load a checkpoint (`model.safetensors` file or directory) with its `config.json` (directory) or the Open-Base
    /// defaults (file path without a sibling config).
    pub fn load(path: &str, fmt: WeightFormat) -> Result<Self, String> {
        let p = std::path::Path::new(path);
        let dir = if p.is_dir() {
            p.to_path_buf()
        } else {
            p.parent().map(|x| x.to_path_buf()).unwrap_or_default()
        };
        let cfg = match std::fs::read_to_string(dir.join("config.json")) {
            Ok(t) => TotoConfig::from_json(&t)?,
            Err(_) => TotoConfig::open_base(),
        };
        let ck = Checkpoint::open(path).map_err(|e| format!("open {path}: {e}"))?;
        Self::from_checkpoint(&ck, cfg, fmt)
    }

    /// Build from an opened checkpoint.
    pub fn from_checkpoint(
        ck: &Checkpoint,
        cfg: TotoConfig,
        fmt: WeightFormat,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let vecf = |n: &str| -> Result<Vec<f32>, String> {
            ck.tensor(n)
                .map(|t| t.values)
                .map_err(|e| format!("{n}: {e}"))
        };
        let has = |n: &str| ck.info(n).is_ok();
        let pe = Linear::load(ck, "model.patch_embed.projection", true, fmt)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("model.transformer.layers.{i}");
            let (w12n, w3n) = if has(&format!("{p}.mlp.0.w12.weight")) {
                (format!("{p}.mlp.0.w12"), format!("{p}.mlp.0.w3"))
            } else {
                (format!("{p}.mlp.0"), format!("{p}.mlp.2"))
            };
            layers.push(Layer {
                space: cfg.is_space(i),
                norm1: vecf(&format!("{p}.norm1.scale"))?,
                norm2: vecf(&format!("{p}.norm2.scale"))?,
                qkv: Linear::load(ck, &format!("{p}.attention.wQKV"), true, fmt)?,
                wo: Linear::load(ck, &format!("{p}.attention.wO"), true, fmt)?,
                w12: Linear::load(ck, &w12n, true, fmt)?,
                w3: Linear::load(ck, &w3n, true, fmt)?,
            });
        }
        let unembed = Linear::load(ck, "model.unembed", true, fmt)?;
        // pack the four distribution heads into one [4k, d] matrix
        let k = cfg.k;
        let mut hw = Vec::with_capacity(4 * k * cfg.d);
        let mut hb = Vec::with_capacity(4 * k);
        for n in ["df", "loc_proj", "scale_proj", "mixture_weights"] {
            let t = ck
                .tensor(&format!("model.output_distribution.{n}.weight"))
                .map_err(|e| format!("{n}: {e}"))?;
            if t.shape != [k, cfg.d] {
                return Err(format!(
                    "{n}.weight has shape {:?}, expected [{k}, {}]",
                    t.shape, cfg.d
                ));
            }
            hw.extend_from_slice(&t.values);
            hb.extend(vecf(&format!("model.output_distribution.{n}.bias"))?);
        }
        let heads = Linear::pack(&hw, Some(hb), 4 * k, cfg.d, fmt)?;
        Self::assemble(cfg, pe, layers, unembed, heads, fmt)
    }

    fn assemble(
        cfg: TotoConfig,
        pe: Linear,
        layers: Vec<Layer>,
        unembed: Linear,
        heads: Linear,
        fmt: WeightFormat,
    ) -> Result<Self, String> {
        let hd = cfg.head_dim();
        if pe.n_in != cfg.patch
            || pe.n_out != cfg.d
            || unembed.n_out != cfg.patch * cfg.d
            || unembed.n_in != cfg.d
        {
            return Err("embedding / unembedding shapes do not match the config".into());
        }
        let rope_freq: Vec<f32> = (0..hd / 2)
            .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / hd as f32))
            .collect();
        let xpos_base: Vec<f32> = (0..hd / 2)
            .map(|i| ((2 * i) as f32 + 0.4 * hd as f32) / (1.4 * hd as f32))
            .collect();
        Ok(Self {
            cfg,
            pe,
            layers,
            unembed,
            heads,
            rope_freq,
            xpos_base,
            fmt,
        })
    }

    /// A model with deterministic pseudo-random weights, for tests and kernel benchmarks (no checkpoint needed).
    pub fn random(cfg: TotoConfig, seed: u64, fmt: WeightFormat) -> Result<Self, String> {
        cfg.validate()?;
        let mut rng = Rng::keyed(seed, 1, 2, 3);
        let mut mat = |o: usize, i: usize, gain: f32, bias: bool| -> Result<Linear, String> {
            let s = gain / (i as f32).sqrt();
            let w: Vec<f32> = (0..o * i)
                .map(|_| (rng.uniform() as f32 * 2.0 - 1.0) * s * 1.7)
                .collect();
            let b = if bias {
                Some((0..o).map(|_| (rng.uniform() as f32 - 0.5) * 0.1).collect())
            } else {
                None
            };
            Linear::pack(&w, b, o, i, fmt)
        };
        let d = cfg.d;
        let pe = mat(d, cfg.patch, 1.0, true)?;
        let mut layers = Vec::new();
        for i in 0..cfg.layers {
            layers.push(Layer {
                space: cfg.is_space(i),
                norm1: vec![1.0; d],
                norm2: vec![1.0; d],
                qkv: mat(3 * d, d, 1.0, true)?,
                wo: mat(d, d, 0.7, true)?,
                w12: mat(2 * cfg.mlp, d, 1.0, true)?,
                w3: mat(d, cfg.mlp, 0.7, true)?,
            });
        }
        let unembed = mat(cfg.patch * d, d, 1.0, true)?;
        let heads = mat(4 * cfg.k, d, 1.0, true)?;
        Self::assemble(cfg, pe, layers, unembed, heads, fmt)
    }

    /// The configuration.
    pub fn config(&self) -> &TotoConfig {
        &self.cfg
    }

    /// The weight format.
    pub fn format(&self) -> WeightFormat {
        self.fmt
    }

    /// Resident bytes of all weight matrices.
    pub fn weight_bytes(&self) -> usize {
        self.pe.bytes()
            + self.unembed.bytes()
            + self.heads.bytes()
            + self
                .layers
                .iter()
                .map(|l| l.qkv.bytes() + l.wo.bytes() + l.w12.bytes() + l.w3.bytes())
                .sum::<usize>()
    }

    fn n_time_layers(&self) -> usize {
        self.layers.iter().filter(|l| !l.space).count()
    }

    // ---- scaler + patching -------------------------------------------------------------------------------------

    fn prepare(&self, g: &Group, trace: Option<&mut Trace>) -> Prepared {
        let p = self.cfg.patch;
        let v = g.v;
        let t = g.t;
        let n = t.div_ceil(p).max(1);
        let tp = n * p;
        let pad = tp - t;
        let mut series = vec![0f32; v * tp];
        let mut weight = vec![0f64; v * tp];
        for vi in 0..v {
            for i in 0..t {
                let idx = vi * t + i;
                let x = g.data.get(idx).copied().unwrap_or(0.0);
                let ok = g
                    .valid
                    .as_ref()
                    .map_or(true, |m| m.get(idx).copied().unwrap_or(false))
                    && !is_extreme(x);
                if ok {
                    series[vi * tp + pad + i] = x;
                    weight[vi * tp + pad + i] = 1.0;
                }
            }
        }
        let mut scaled = vec![0f32; v * tp];
        let mut loc_all = vec![0f32; v * tp];
        let mut scale_all = vec![0f32; v * tp];
        let mut wfs = Vec::with_capacity(v);
        let mut gss = Vec::with_capacity(v);
        let mut loc_last = Vec::with_capacity(v);
        let mut scale_last = Vec::with_capacity(v);
        for vi in 0..v {
            let xs: Vec<f64> = series[vi * tp..(vi + 1) * tp]
                .iter()
                .map(|&a| f64::from(a))
                .collect();
            let ws = &weight[vi * tp..(vi + 1) * tp];
            let gs = global_scale(&xs, ws, self.cfg.min_scale);
            let mut wf = Welford::default();
            for pi in 0..n {
                let mut mean = 0.0;
                let mut raw = 0.0;
                for j in 0..p {
                    let (m, s) = wf.push(xs[pi * p + j], ws[pi * p + j], self.cfg.min_scale);
                    mean = m;
                    raw = s;
                }
                let sc = clamp_scale(raw, gs, &self.cfg);
                let (l32, s32) = (mean as f32, sc as f32);
                for j in 0..p {
                    let i = vi * tp + pi * p + j;
                    loc_all[i] = l32;
                    scale_all[i] = s32;
                    scaled[i] = (series[i] - l32) / s32;
                }
                if pi == n - 1 {
                    loc_last.push(l32);
                    scale_last.push(s32);
                }
            }
            wfs.push(wf);
            gss.push(gs);
        }
        // sanitise (only reachable with absurd inputs; keeps the pipeline total)
        for x in scaled.iter_mut() {
            if !x.is_finite() {
                *x = 0.0;
            }
        }
        if let Some(tr) = trace {
            tr.series = series;
            tr.scaled = scaled.clone();
            tr.loc = loc_all;
            tr.scale = scale_all;
            tr.padded = tp;
        }
        Prepared {
            v,
            n,
            scaled,
            pref: Pref {
                v,
                n,
                kv: Vec::new(),
                wf: wfs,
                gs: gss,
                loc: loc_last,
                scale: scale_last,
                last: Vec::new(),
            },
        }
    }

    // ---- transformer stack -------------------------------------------------------------------------------------

    /// Run all blocks over `rows` token rows in `x`. `attn(layer, is_space, qkv_rows, out_rows)` implements attention
    /// for the call's token layout; `after(layer, x)` observes every block output.
    fn run_blocks(
        &self,
        x: &mut [f32],
        rows: usize,
        attn: &mut dyn FnMut(usize, bool, &[f32], &mut [f32]),
        mut after: Option<&mut dyn FnMut(usize, &[f32])>,
    ) {
        let d = self.cfg.d;
        let mlp = self.cfg.mlp;
        let mut h = vec![0f32; rows * d];
        let mut qkv = vec![0f32; rows * 3 * d];
        let mut ao = vec![0f32; rows * d];
        let mut proj = vec![0f32; rows * d];
        let mut g = vec![0f32; rows * 2 * mlp];
        let mut act = vec![0f32; rows * mlp];
        for (li, ly) in self.layers.iter().enumerate() {
            rms_rows(x, &ly.norm1, d, &mut h);
            ly.qkv.apply(&h, rows, 3 * d, &mut qkv);
            attn(li, ly.space, &qkv, &mut ao);
            ly.wo.apply(&ao, rows, d, &mut proj);
            x.par_chunks_mut(d)
                .zip(proj.par_chunks(d))
                .for_each(|(a, b)| {
                    for i in 0..d {
                        a[i] += b[i];
                    }
                });
            rms_rows(x, &ly.norm2, d, &mut h);
            ly.w12.apply(&h, rows, 2 * mlp, &mut g);
            act.par_chunks_mut(mlp)
                .zip(g.par_chunks(2 * mlp))
                .for_each(|(a, r)| {
                    for i in 0..mlp {
                        a[i] = silu(r[i]) * r[mlp + i];
                    }
                });
            ly.w3.apply(&act, rows, d, &mut proj);
            x.par_chunks_mut(d)
                .zip(proj.par_chunks(d))
                .for_each(|(a, b)| {
                    for i in 0..d {
                        a[i] += b[i];
                    }
                });
            if let Some(f) = after.as_deref_mut() {
                f(li, x);
            }
        }
    }

    /// Prefill several groups at once (token rows stacked), producing each group's [`Pref`].
    fn prefill(&self, preps: &mut [Prepared], mut trace: Option<&mut Trace>) -> Vec<Pref> {
        let (d, hn, hd, p) = (
            self.cfg.d,
            self.cfg.heads,
            self.cfg.head_dim(),
            self.cfg.patch,
        );
        let ntl = self.n_time_layers();
        let counts: Vec<usize> = preps.iter().map(|q| q.v * q.n).collect();
        let total: usize = counts.iter().sum();
        let offs: Vec<usize> = counts
            .iter()
            .scan(0, |s, &c| {
                let o = *s;
                *s += c;
                Some(o)
            })
            .collect();
        let mut inp = Vec::with_capacity(total * p);
        for q in preps.iter() {
            inp.extend_from_slice(&q.scaled);
        }
        let mut x = vec![0f32; total * d];
        self.pe.apply(&inp, total, d, &mut x);
        if let Some(tr) = trace.as_deref_mut() {
            tr.embed = x.clone();
        }
        for q in preps.iter_mut() {
            q.pref.kv = (0..ntl)
                .map(|_| (vec![0f32; q.v * q.n * d], vec![0f32; q.v * q.n * d]))
                .collect();
        }
        let freq = &self.rope_freq;
        let base = &self.xpos_base;
        let mut layer_trace: Vec<Vec<f32>> = Vec::new();
        {
            let preps_ref = &mut *preps;
            let mut attn = |li: usize, space: bool, qkv: &[f32], out: &mut [f32]| {
                let tl = self.layers[..li].iter().filter(|l| !l.space).count();
                // split rows per group
                let mut rest_q = qkv;
                let mut rest_o = &mut *out;
                let mut jobs: Vec<(&mut Prepared, &[f32], &mut [f32])> =
                    Vec::with_capacity(counts.len());
                let mut it = preps_ref.iter_mut();
                for &c in &counts {
                    let (qq, r1) = rest_q.split_at(c * 3 * d);
                    let (oo, r2) = rest_o.split_at_mut(c * d);
                    rest_q = r1;
                    rest_o = r2;
                    if let Some(pr) = it.next() {
                        jobs.push((pr, qq, oo));
                    }
                }
                jobs.into_par_iter().for_each(|(pr, qq, oo)| {
                    let (v, n) = (pr.v, pr.n);
                    if space {
                        // rows are [v][n]; attend over v at each time position
                        let mut qs = vec![0f32; v * d];
                        let mut ks = vec![0f32; v * d];
                        let mut vs = vec![0f32; v * d];
                        let mut sc = vec![0f32; v];
                        for t in 0..n {
                            for vi in 0..v {
                                let row = &qq[(vi * n + t) * 3 * d..(vi * n + t + 1) * 3 * d];
                                split_qkv(
                                    row,
                                    hn,
                                    hd,
                                    d,
                                    &mut qs[vi * d..(vi + 1) * d],
                                    &mut ks[vi * d..(vi + 1) * d],
                                    &mut vs[vi * d..(vi + 1) * d],
                                );
                            }
                            for vi in 0..v {
                                for h in 0..hn {
                                    let q = &qs[vi * d + h * hd..vi * d + (h + 1) * hd];
                                    let mut mx = f32::NEG_INFINITY;
                                    for vj in 0..v {
                                        let k = &ks[vj * d + h * hd..vj * d + (h + 1) * hd];
                                        let mut s = 0f32;
                                        for i in 0..hd {
                                            s = fma(q[i], k[i], s);
                                        }
                                        sc[vj] = s / (hd as f32).sqrt();
                                        mx = mx.max(sc[vj]);
                                    }
                                    let mut z = 0f32;
                                    for s in sc.iter_mut() {
                                        *s = (*s - mx).exp();
                                        z += *s;
                                    }
                                    let o = &mut oo[(vi * n + t) * d + h * hd
                                        ..(vi * n + t) * d + (h + 1) * hd];
                                    o.fill(0.0);
                                    for vj in 0..v {
                                        let w = sc[vj] / z;
                                        let vv = &vs[vj * d + h * hd..vj * d + (h + 1) * hd];
                                        for i in 0..hd {
                                            o[i] = fma(w, vv[i], o[i]);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        let max_pos = (n - 1) as f32;
                        let ropes: Vec<Rope> = (0..n)
                            .map(|t| Rope::new(freq, base, t as f32, max_pos))
                            .collect();
                        let (kc, vc) = &mut pr.pref.kv[tl];
                        for vi in 0..v {
                            let mut qn = vec![0f32; n * d];
                            let (mut q0, mut k0, mut v0) =
                                (vec![0f32; d], vec![0f32; d], vec![0f32; d]);
                            for t in 0..n {
                                let row = &qq[(vi * n + t) * 3 * d..(vi * n + t + 1) * 3 * d];
                                split_qkv(row, hn, hd, d, &mut q0, &mut k0, &mut v0);
                                for h in 0..hn {
                                    ropes[t].apply(
                                        &q0[h * hd..(h + 1) * hd],
                                        &ropes[t].qs,
                                        &mut qn[t * d + h * hd..t * d + (h + 1) * hd],
                                    );
                                    let o = (vi * n + t) * d + h * hd;
                                    ropes[t].apply(
                                        &k0[h * hd..(h + 1) * hd],
                                        &ropes[t].ks,
                                        &mut kc[o..o + hd],
                                    );
                                }
                                vc[(vi * n + t) * d..(vi * n + t + 1) * d].copy_from_slice(&v0);
                            }
                            let mut sc = vec![0f32; n];
                            for t in 0..n {
                                for h in 0..hn {
                                    let q = &qn[t * d + h * hd..t * d + (h + 1) * hd];
                                    let mut mx = f32::NEG_INFINITY;
                                    for j in 0..=t {
                                        let k = &kc[(vi * n + j) * d + h * hd
                                            ..(vi * n + j) * d + (h + 1) * hd];
                                        let mut s = 0f32;
                                        for i in 0..hd {
                                            s = fma(q[i], k[i], s);
                                        }
                                        sc[j] = s / (hd as f32).sqrt();
                                        mx = mx.max(sc[j]);
                                    }
                                    let mut z = 0f32;
                                    for s in sc[..=t].iter_mut() {
                                        *s = (*s - mx).exp();
                                        z += *s;
                                    }
                                    let o = &mut oo[(vi * n + t) * d + h * hd
                                        ..(vi * n + t) * d + (h + 1) * hd];
                                    o.fill(0.0);
                                    for j in 0..=t {
                                        let w = sc[j] / z;
                                        let vv = &vc[(vi * n + j) * d + h * hd
                                            ..(vi * n + j) * d + (h + 1) * hd];
                                        for i in 0..hd {
                                            o[i] = fma(w, vv[i], o[i]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            };
            if trace.is_some() {
                let mut obs = |_li: usize, xs: &[f32]| layer_trace.push(xs.to_vec());
                self.run_blocks(&mut x, total, &mut attn, Some(&mut obs));
            } else {
                self.run_blocks(&mut x, total, &mut attn, None);
            }
        }
        if let Some(tr) = trace.as_deref_mut() {
            tr.layers = layer_trace;
        }
        // last position per variate
        for (gi, q) in preps.iter_mut().enumerate() {
            let mut last = vec![0f32; q.v * d];
            for vi in 0..q.v {
                let r = offs[gi] + vi * q.n + q.n - 1;
                last[vi * d..(vi + 1) * d].copy_from_slice(&x[r * d..(r + 1) * d]);
            }
            q.pref.last = last;
        }
        preps
            .iter_mut()
            .map(|q| Pref {
                v: q.pref.v,
                n: q.pref.n,
                kv: std::mem::take(&mut q.pref.kv),
                wf: q.pref.wf.clone(),
                gs: q.pref.gs.clone(),
                loc: q.pref.loc.clone(),
                scale: q.pref.scale.clone(),
                last: std::mem::take(&mut q.pref.last),
            })
            .collect()
    }

    /// Unembed + distribution heads for `m` hidden rows, first `steps` output steps. Returns `[m][steps][4k]`.
    fn head_rows(&self, hidden: &[f32], m: usize, steps: usize) -> Vec<f32> {
        let (d, p, k) = (self.cfg.d, self.cfg.patch, self.cfg.k);
        let steps = steps.min(p);
        let mut un = vec![0f32; m * steps * d];
        // the unembed output of row r is [p][d]; compute only the first steps*d columns
        self.unembed.apply(hidden, m, steps * d, &mut un);
        let mut out = vec![0f32; m * steps * 4 * k];
        self.heads.apply(&un, m * steps, 4 * k, &mut out);
        out
    }

    /// Convert one 4k head row to `(df, loc, scale, probs)` (reference `MixtureOfStudentTsOutput.forward`).
    fn mix_params(&self, row: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let k = self.cfg.k;
        let eps = f32::EPSILON;
        let df: Vec<f32> = (0..k).map(|i| 2.0 + softplus(row[i]).max(eps)).collect();
        let loc: Vec<f32> = (0..k).map(|i| row[k + i]).collect();
        let scale: Vec<f32> = (0..k).map(|i| softplus(row[2 * k + i]).max(eps)).collect();
        let mx = row[3 * k..4 * k]
            .iter()
            .fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let mut pr: Vec<f32> = (0..k).map(|i| (row[3 * k + i] - mx).exp()).collect();
        let z: f32 = pr.iter().sum();
        for v in pr.iter_mut() {
            *v /= z;
        }
        (df, loc, scale, pr)
    }

    /// Full prefill trace for parity checks (one group).
    pub fn debug_trace(&self, g: &Group) -> Trace {
        let mut tr = Trace::default();
        let mut preps = vec![self.prepare(g, Some(&mut tr))];
        let prefs = self.prefill(&mut preps, Some(&mut tr));
        let pf = &prefs[0];
        let (p, d, k) = (self.cfg.patch, self.cfg.d, self.cfg.k);
        let v = pf.v;
        let mut un = vec![0f32; v * p * d];
        self.unembed.apply(&pf.last, v, p * d, &mut un);
        tr.unembed_last = un.clone();
        let mut hd_out = vec![0f32; v * p * 4 * k];
        self.heads.apply(&un, v * p, 4 * k, &mut hd_out);
        for r in 0..v * p {
            let (df, loc, sc, pr) = self.mix_params(&hd_out[r * 4 * k..(r + 1) * 4 * k]);
            tr.df.extend(df);
            tr.mloc.extend(loc);
            tr.mscale.extend(sc);
            tr.probs.extend(pr);
        }
        tr.aff_loc = pf.loc.clone();
        tr.aff_scale = pf.scale.clone();
        tr
    }

    // ---- autoregressive decoding -------------------------------------------------------------------------------

    /// Shared decode driver for one group. `steps_needed[s]` output steps are read at autoregressive step `s`;
    /// `emit(s, chain, v, rows, loc, scale, out)` turns the head rows (`[steps][4k]`) of one (chain, variate) into the
    /// values fed back / reported (`out`, `steps` long, real units).
    fn decode_group(
        &self,
        pf: &Pref,
        horizon: usize,
        chains: usize,
        emit: &(dyn Fn(usize, usize, usize, &[f32], f32, f32, &mut [f32]) + Sync),
        sink: &mut dyn FnMut(usize, usize, usize, &[f32], &[f32], f32, f32),
    ) {
        let (d, hn, hd, p, k) = (
            self.cfg.d,
            self.cfg.heads,
            self.cfg.head_dim(),
            self.cfg.patch,
            self.cfg.k,
        );
        let v = pf.v;
        let n = pf.n;
        let nsteps = horizon.div_ceil(p);
        let ntl = self.n_time_layers();
        let need = |s: usize| (horizon - s * p).min(p);
        // step 0 head rows are shared by all chains
        let h0 = self.head_rows(&pf.last, v, need(0));
        let cb = (512 / v.max(1)).clamp(1, chains.max(1));
        let freq = &self.rope_freq;
        let base = &self.xpos_base;
        let mut c0 = 0;
        while c0 < chains {
            let nb = cb.min(chains - c0);
            let rows = nb * v;
            // per chain/variate state
            let mut wf: Vec<Welford> = Vec::with_capacity(rows);
            for _ in 0..nb {
                for vi in 0..v {
                    wf.push(pf.wf[vi]);
                }
            }
            let mut loc: Vec<f32> = (0..rows).map(|r| pf.loc[r % v]).collect();
            let mut scale: Vec<f32> = (0..rows).map(|r| pf.scale[r % v]).collect();
            // extension KV: [tl][row][step][d]
            let mut ek: Vec<Vec<f32>> = (0..ntl)
                .map(|_| vec![0f32; rows * nsteps.saturating_sub(1) * d])
                .collect();
            let mut ev: Vec<Vec<f32>> = (0..ntl)
                .map(|_| vec![0f32; rows * nsteps.saturating_sub(1) * d])
                .collect();
            let mut vals = vec![0f32; rows * p];
            let mut last_hidden: Vec<f32> = Vec::new();
            for s in 0..nsteps {
                let nd = need(s);
                // head rows for this step: [rows][nd][4k]
                let hrows: Vec<f32> = if s == 0 {
                    let mut hh = Vec::with_capacity(rows * nd * 4 * k);
                    for _ in 0..nb {
                        hh.extend_from_slice(&h0);
                    }
                    hh
                } else {
                    self.head_rows(&last_hidden, rows, nd)
                };
                // emit values (samples or mean) for every row
                {
                    let (loc_r, scale_r) = (&loc, &scale);
                    vals.par_chunks_mut(p).enumerate().for_each(|(r, out)| {
                        let (c, vi) = (c0 + r / v, r % v);
                        emit(
                            s,
                            c,
                            vi,
                            &hrows[r * nd * 4 * k..(r + 1) * nd * 4 * k],
                            loc_r[r],
                            scale_r[r],
                            &mut out[..nd],
                        );
                        // `replace_extreme_values`
                        for x in out[..nd].iter_mut() {
                            if is_extreme(*x) {
                                *x = 0.0;
                            }
                        }
                    });
                }
                for r in 0..rows {
                    sink(
                        s,
                        c0 + r / v,
                        r % v,
                        &vals[r * p..r * p + nd],
                        &hrows[r * nd * 4 * k..(r + 1) * nd * 4 * k],
                        loc[r],
                        scale[r],
                    );
                }
                if s + 1 == nsteps {
                    break;
                }
                // build the next token: the reference feeds back a full patch (needs all p values)
                // (when nd < p there is no next step, so nd == p here)
                let mut scaled = vec![0f32; rows * p];
                for r in 0..rows {
                    let vi = r % v;
                    let mut mean = 0.0;
                    let mut raw = 0.0;
                    for j in 0..p {
                        let (m, sc) =
                            wf[r].push(f64::from(vals[r * p + j]), 1.0, self.cfg.min_scale);
                        mean = m;
                        raw = sc;
                    }
                    let sc = clamp_scale(raw, pf.gs[vi], &self.cfg);
                    loc[r] = mean as f32;
                    scale[r] = sc as f32;
                    for j in 0..p {
                        let x = (vals[r * p + j] - loc[r]) / scale[r];
                        scaled[r * p + j] = if x.is_finite() { x } else { 0.0 };
                    }
                }
                let mut x = vec![0f32; rows * d];
                self.pe.apply(&scaled, rows, d, &mut x);
                let pos = (n + s) as f32;
                let rope = Rope::new(freq, base, pos, pos);
                let e = s; // tokens already in the extension
                let mut attn = |li: usize, space: bool, qkv: &[f32], out: &mut [f32]| {
                    if space {
                        // rows are [chain][variate]; bidirectional over variates of one chain
                        out.par_chunks_mut(v * d)
                            .zip(qkv.par_chunks(v * 3 * d))
                            .for_each(|(oo, qq)| {
                                let mut qs = vec![0f32; v * d];
                                let mut ks = vec![0f32; v * d];
                                let mut vs = vec![0f32; v * d];
                                for vi in 0..v {
                                    split_qkv(
                                        &qq[vi * 3 * d..(vi + 1) * 3 * d],
                                        hn,
                                        hd,
                                        d,
                                        &mut qs[vi * d..(vi + 1) * d],
                                        &mut ks[vi * d..(vi + 1) * d],
                                        &mut vs[vi * d..(vi + 1) * d],
                                    );
                                }
                                let mut sc = vec![0f32; v];
                                for vi in 0..v {
                                    for h in 0..hn {
                                        let q = &qs[vi * d + h * hd..vi * d + (h + 1) * hd];
                                        let mut mx = f32::NEG_INFINITY;
                                        for vj in 0..v {
                                            let kk = &ks[vj * d + h * hd..vj * d + (h + 1) * hd];
                                            let mut sv = 0f32;
                                            for i in 0..hd {
                                                sv = fma(q[i], kk[i], sv);
                                            }
                                            sc[vj] = sv / (hd as f32).sqrt();
                                            mx = mx.max(sc[vj]);
                                        }
                                        let mut z = 0f32;
                                        for sv in sc.iter_mut() {
                                            *sv = (*sv - mx).exp();
                                            z += *sv;
                                        }
                                        let o = &mut oo[vi * d + h * hd..vi * d + (h + 1) * hd];
                                        o.fill(0.0);
                                        for vj in 0..v {
                                            let w = sc[vj] / z;
                                            let vv = &vs[vj * d + h * hd..vj * d + (h + 1) * hd];
                                            for i in 0..hd {
                                                o[i] = fma(w, vv[i], o[i]);
                                            }
                                        }
                                    }
                                }
                            });
                    } else {
                        let tl = self.layers[..li].iter().filter(|l| !l.space).count();
                        let stride = nsteps - 1;
                        let (kc, vc) = (&mut ek[tl], &mut ev[tl]);
                        // write this step's rotated key / value into each row's extension
                        for r in 0..rows {
                            let (mut q0, mut k0, mut v0) =
                                (vec![0f32; d], vec![0f32; d], vec![0f32; d]);
                            split_qkv(
                                &qkv[r * 3 * d..(r + 1) * 3 * d],
                                hn,
                                hd,
                                d,
                                &mut q0,
                                &mut k0,
                                &mut v0,
                            );
                            let o = (r * stride + e) * d;
                            for h in 0..hn {
                                rope.apply(
                                    &k0[h * hd..(h + 1) * hd],
                                    &rope.ks,
                                    &mut kc[o + h * hd..o + (h + 1) * hd],
                                );
                            }
                            vc[o..o + d].copy_from_slice(&v0);
                        }
                        let (kc, vc) = (&*kc, &*vc);
                        let (pk, pv) = (&pf.kv[tl].0, &pf.kv[tl].1);
                        out.par_chunks_mut(d).enumerate().for_each(|(r, oo)| {
                            let vi = r % v;
                            let (mut q0, mut k0, mut v0) =
                                (vec![0f32; d], vec![0f32; d], vec![0f32; d]);
                            split_qkv(
                                &qkv[r * 3 * d..(r + 1) * 3 * d],
                                hn,
                                hd,
                                d,
                                &mut q0,
                                &mut k0,
                                &mut v0,
                            );
                            let mut sc = vec![0f32; n + e + 1];
                            let mut qn = vec![0f32; hd];
                            for h in 0..hn {
                                rope.apply(&q0[h * hd..(h + 1) * hd], &rope.qs, &mut qn);
                                let mut mx = f32::NEG_INFINITY;
                                for j in 0..n + e + 1 {
                                    let kk: &[f32] = if j < n {
                                        &pk[(vi * n + j) * d + h * hd
                                            ..(vi * n + j) * d + (h + 1) * hd]
                                    } else {
                                        let o = (r * stride + (j - n)) * d + h * hd;
                                        &kc[o..o + hd]
                                    };
                                    let mut sv = 0f32;
                                    for i in 0..hd {
                                        sv = fma(qn[i], kk[i], sv);
                                    }
                                    sc[j] = sv / (hd as f32).sqrt();
                                    mx = mx.max(sc[j]);
                                }
                                let mut z = 0f32;
                                for sv in sc.iter_mut() {
                                    *sv = (*sv - mx).exp();
                                    z += *sv;
                                }
                                let o = &mut oo[h * hd..(h + 1) * hd];
                                o.fill(0.0);
                                for j in 0..n + e + 1 {
                                    let w = sc[j] / z;
                                    let vv: &[f32] = if j < n {
                                        &pv[(vi * n + j) * d + h * hd
                                            ..(vi * n + j) * d + (h + 1) * hd]
                                    } else {
                                        let o = (r * stride + (j - n)) * d + h * hd;
                                        &vc[o..o + hd]
                                    };
                                    for i in 0..hd {
                                        o[i] = fma(w, vv[i], o[i]);
                                    }
                                }
                            }
                        });
                    }
                };
                self.run_blocks(&mut x, rows, &mut attn, None);
                last_hidden = x;
            }
            c0 += nb;
        }
    }
}

impl Toto {
    /// Prefill the groups in chunks that bound the stacked token rows of one call. Lazy: a chunk's KV caches are built
    /// only when the iterator is advanced, so a caller that decodes each chunk before pulling the next keeps one
    /// chunk's caches resident instead of all of them.
    fn prefill_chunks<'a>(&'a self, groups: &'a [Group]) -> impl Iterator<Item = Vec<Pref>> + 'a {
        let budget = 4096usize;
        let mut i = 0;
        std::iter::from_fn(move || {
            if i >= groups.len() {
                return None;
            }
            let mut rows = 0usize;
            let mut j = i;
            while j < groups.len() {
                let r = groups[j].v * groups[j].t.div_ceil(self.cfg.patch).max(1);
                if j > i && rows + r > budget {
                    break;
                }
                rows += r;
                j += 1;
            }
            let mut preps: Vec<Prepared> =
                groups[i..j].iter().map(|g| self.prepare(g, None)).collect();
            i = j;
            Some(self.prefill(&mut preps, None))
        })
    }

    /// Sampled forecasts (`generate_samples`): `num_samples` independent paths per group. `seeds[i]` keys group `i`'s
    /// random stream (missing entries use 0); results depend only on the group, its seed and the model.
    pub fn forecast_samples(
        &self,
        groups: &[Group],
        horizon: usize,
        num_samples: usize,
        seeds: &[u64],
    ) -> Vec<SampleForecast> {
        let mut out: Vec<SampleForecast> = groups
            .iter()
            .map(|g| SampleForecast {
                v: g.v,
                horizon,
                samples: num_samples,
                data: vec![
                    0f32;
                    if g.v == 0 || horizon == 0 || num_samples == 0 {
                        0
                    } else {
                        g.v * horizon * num_samples
                    }
                ],
            })
            .collect();
        if horizon == 0 || num_samples == 0 {
            return out;
        }
        let k = self.cfg.k;
        let p = self.cfg.patch;
        let mut gi = 0;
        for chunk in self.prefill_chunks(groups) {
            for pf in chunk {
                let seed = seeds.get(gi).copied().unwrap_or(0);
                if pf.v > 0 {
                    let dst = &mut out[gi];
                    let emit = move |s: usize,
                                     c: usize,
                                     vi: usize,
                                     rows: &[f32],
                                     loc: f32,
                                     scale: f32,
                                     o: &mut [f32]| {
                        let mut rng = Rng::keyed(seed, s as u64, c as u64, vi as u64);
                        for (j, oj) in o.iter_mut().enumerate() {
                            let (df, ml, ms, pr) =
                                self.mix_params(&rows[j * 4 * k..(j + 1) * 4 * k]);
                            let u = rng.uniform() as f32;
                            let mut acc = 0f32;
                            let mut comp = k - 1;
                            for (ci, pc) in pr.iter().enumerate() {
                                acc += pc;
                                if u < acc {
                                    comp = ci;
                                    break;
                                }
                            }
                            let t = rng.student_t(f64::from(df[comp]));
                            let base = (f64::from(ml[comp]) + f64::from(ms[comp]) * t) as f32;
                            *oj = loc + scale * base;
                        }
                    };
                    let (hz, ns) = (horizon, num_samples);
                    let mut sink = |s: usize,
                                    c: usize,
                                    vi: usize,
                                    vals: &[f32],
                                    _h: &[f32],
                                    _l: f32,
                                    _sc: f32| {
                        for (j, x) in vals.iter().enumerate() {
                            dst.data[(vi * hz + s * p + j) * ns + c] = *x;
                        }
                    };
                    self.decode_group(&pf, horizon, num_samples, &emit, &mut sink);
                }
                gi += 1;
            }
        }
        out
    }

    /// Deterministic forecasts (`generate_mean`) plus closed-form mixture quantiles at `levels` for every step.
    /// Between patches the mixture mean is fed back, so quantiles of steps beyond the first patch are conditional on the
    /// mean path.
    pub fn forecast_analytic(
        &self,
        groups: &[Group],
        horizon: usize,
        levels: &[f64],
    ) -> Vec<AnalyticForecast> {
        let nl = levels.len();
        let mut out: Vec<AnalyticForecast> = groups
            .iter()
            .map(|g| {
                let ok = g.v > 0 && horizon > 0;
                AnalyticForecast {
                    v: g.v,
                    horizon,
                    mean: vec![0.0; if ok { g.v * horizon } else { 0 }],
                    quantiles: vec![0.0; if ok { g.v * horizon * nl } else { 0 }],
                    levels: levels.to_vec(),
                }
            })
            .collect();
        if horizon == 0 {
            return out;
        }
        let (k, p) = (self.cfg.k, self.cfg.patch);
        let mut gi = 0;
        for chunk in self.prefill_chunks(groups) {
            for pf in chunk {
                if pf.v > 0 {
                    let dst = &mut out[gi];
                    let emit = move |_s: usize,
                                     _c: usize,
                                     _vi: usize,
                                     rows: &[f32],
                                     loc: f32,
                                     scale: f32,
                                     o: &mut [f32]| {
                        for (j, oj) in o.iter_mut().enumerate() {
                            let (_df, ml, _ms, pr) =
                                self.mix_params(&rows[j * 4 * k..(j + 1) * 4 * k]);
                            let m: f32 = ml.iter().zip(&pr).map(|(a, b)| a * b).sum();
                            *oj = loc + scale * m;
                        }
                    };
                    let hz = horizon;
                    let mut sink = |s: usize,
                                    _c: usize,
                                    vi: usize,
                                    vals: &[f32],
                                    hrows: &[f32],
                                    loc: f32,
                                    scale: f32| {
                        let nd = vals.len();
                        for j in 0..nd {
                            dst.mean[vi * hz + s * p + j] = vals[j];
                        }
                        let qs: Vec<Vec<f64>> = (0..nd)
                            .into_par_iter()
                            .map(|j| {
                                let (df, ml, ms, pr) =
                                    self.mix_params(&hrows[j * 4 * k..(j + 1) * 4 * k]);
                                let f = |v: &Vec<f32>| {
                                    v.iter().map(|&a| f64::from(a)).collect::<Vec<f64>>()
                                };
                                let (df, ml, ms, pr) = (f(&df), f(&ml), f(&ms), f(&pr));
                                let mx = Mixture {
                                    df: &df,
                                    loc: &ml,
                                    scale: &ms,
                                    prob: &pr,
                                };
                                levels
                                    .iter()
                                    .map(|&q| f64::from(loc) + f64::from(scale) * mx.quantile(q))
                                    .collect()
                            })
                            .collect();
                        for (j, qj) in qs.iter().enumerate() {
                            for (li, q) in qj.iter().enumerate() {
                                dst.quantiles[((vi * hz) + s * p + j) * nl + li] = *q;
                            }
                        }
                    };
                    self.decode_group(&pf, horizon, 1, &emit, &mut sink);
                }
                gi += 1;
            }
        }
        out
    }

    /// `generate_mean` only (no quantiles). Returns `[v][h]` per group.
    pub fn forecast_mean(&self, groups: &[Group], horizon: usize) -> Vec<Vec<f32>> {
        let mut out: Vec<Vec<f32>> = groups
            .iter()
            .map(|g| vec![0f32; if g.v > 0 { g.v * horizon } else { 0 }])
            .collect();
        if horizon == 0 {
            return out;
        }
        let (k, p) = (self.cfg.k, self.cfg.patch);
        let mut gi = 0;
        for chunk in self.prefill_chunks(groups) {
            for pf in chunk {
                if pf.v > 0 {
                    let dst = &mut out[gi];
                    let emit = move |_s: usize,
                                     _c: usize,
                                     _vi: usize,
                                     rows: &[f32],
                                     loc: f32,
                                     scale: f32,
                                     o: &mut [f32]| {
                        for (j, oj) in o.iter_mut().enumerate() {
                            let (_df, ml, _ms, pr) =
                                self.mix_params(&rows[j * 4 * k..(j + 1) * 4 * k]);
                            let m: f32 = ml.iter().zip(&pr).map(|(a, b)| a * b).sum();
                            *oj = loc + scale * m;
                        }
                    };
                    let hz = horizon;
                    let mut sink = |s: usize,
                                    _c: usize,
                                    vi: usize,
                                    vals: &[f32],
                                    _h: &[f32],
                                    _l: f32,
                                    _sc: f32| {
                        for (j, x) in vals.iter().enumerate() {
                            dst[vi * hz + s * p + j] = *x;
                        }
                    };
                    self.decode_group(&pf, horizon, 1, &emit, &mut sink);
                }
                gi += 1;
            }
        }
        out
    }
}

/// `gluonts.SampleForecast.quantile`: nearest-rank on the sorted samples, index `round_half_even((n - 1) q)`.
pub fn nearest_rank_index(n: usize, q: f64) -> usize {
    if n == 0 {
        return 0;
    }
    let x = (n as f64 - 1.0) * q.clamp(0.0, 1.0);
    let f = x.floor();
    let frac = x - f;
    let r = if frac > 0.5 || (frac == 0.5 && (f as i64) % 2 != 0) {
        f + 1.0
    } else {
        f
    };
    (r as usize).min(n - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Toto {
        let cfg = TotoConfig {
            patch: 8,
            d: 32,
            heads: 4,
            layers: 4,
            mlp: 64,
            k: 4,
            space_every: 4,
            space_first: false,
            stabilize: true,
            scale_exp: 10.0,
            min_scale: 0.1,
        };
        Toto::random(cfg, 7, WeightFormat::F32).expect("tiny model")
    }

    fn real() -> Option<Toto> {
        let p = std::env::var("TOTO_WEIGHTS").ok()?;
        if !std::path::Path::new(&p).exists() {
            return None;
        }
        Toto::load(&p, WeightFormat::F32).ok()
    }

    fn wave(n: usize, a: f32, b: f32) -> Vec<f32> {
        (0..n)
            .map(|i| a + b * ((i as f32) * 0.3).sin() + 0.01 * i as f32 * b)
            .collect()
    }

    #[test]
    fn packed_gemm_matches_naive() {
        let (m, k, n) = (13usize, 40usize, 48usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 7919 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 104729 % 97) as f32 - 48.0) / 48.0)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        let lin = Linear::pack(&w, Some(bias.clone()), n, k, WeightFormat::F32).unwrap();
        let mut out = vec![0f32; m * n];
        lin.apply(&a, m, n, &mut out);
        for r in 0..m {
            for c in 0..n {
                let e: f32 = (0..k).map(|i| a[r * k + i] * w[c * k + i]).sum::<f32>() + bias[c];
                assert!((out[r * n + c] - e).abs() < 1e-4);
            }
        }
        // row-count independence: one row alone equals the same row in the batch, bit for bit
        let mut one = vec![0f32; n];
        lin.apply(&a[5 * k..6 * k], 1, n, &mut one);
        assert_eq!(&one[..], &out[5 * n..6 * n]);
    }

    #[test]
    fn causal_scaler_matches_direct_statistics() {
        let x: Vec<f64> = (0..200)
            .map(|i| ((i as f64) * 0.37).sin() * 3.0 + 2.0 + (i % 7) as f64)
            .collect();
        let mut wf = Welford::default();
        for (i, &v) in x.iter().enumerate() {
            let (m, s) = wf.push(v, 1.0, 0.1);
            let seen = &x[..=i];
            let mean = seen.iter().sum::<f64>() / seen.len() as f64;
            let var = if seen.len() > 1 {
                seen.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / (seen.len() as f64 - 1.0)
            } else {
                0.0
            };
            assert!((m - mean).abs() < 1e-9, "mean at {i}");
            assert!((s - (var + 0.1).sqrt()).abs() < 1e-9, "scale at {i}");
        }
    }

    #[test]
    fn mixture_quantile_inverts_cdf() {
        let (df, loc, sc, pr) = (
            [2.5, 7.0, 30.0],
            [-1.0, 0.5, 3.0],
            [0.7, 1.2, 0.3],
            [0.2, 0.5, 0.3],
        );
        let m = Mixture {
            df: &df,
            loc: &loc,
            scale: &sc,
            prob: &pr,
        };
        for q in [0.001, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999] {
            let x = m.quantile(q);
            assert!((m.cdf(x) - q).abs() < 1e-9, "q={q}");
        }
        // t cdf known values
        assert!((t_cdf(0.0, 5.0) - 0.5).abs() < 1e-12);
        assert!((t_cdf(2.015048, 5.0) - 0.95).abs() < 1e-5);
    }

    #[test]
    fn nearest_rank_matches_numpy_round() {
        // numpy rounds half to even: (256-1)*q
        let n = 256;
        let want = [
            (0.1, 26),
            (0.2, 51),
            (0.3, 76),
            (0.4, 102),
            (0.5, 128),
            (0.6, 153),
            (0.7, 178),
            (0.8, 204),
            (0.9, 230),
            (0.025, 6),
            (0.975, 249),
        ];
        for (q, i) in want {
            assert_eq!(nearest_rank_index(n, q), i, "q={q}");
        }
    }

    /// The edge-case battery of the robustness requirement, run on any model.
    fn battery(m: &Toto, horizon: usize, ns: usize) -> Vec<(String, f32, f32)> {
        let p = m.cfg.patch;
        let long = wave(3 * p + 5, 10.0, 2.0);
        let mut cases: Vec<(String, Group)> = vec![
            ("constant".into(), Group::univariate(&vec![5.0; 2 * p])),
            ("1 point".into(), Group::univariate(&[3.0])),
            ("2 points".into(), Group::univariate(&[3.0, 4.0])),
            ("3 points".into(), Group::univariate(&[3.0, 4.0, 2.0])),
            ("all zero".into(), Group::univariate(&vec![0.0; 2 * p])),
            ("1e12".into(), Group::univariate(&wave(2 * p, 1e12, 1e11))),
            ("1e-9".into(), Group::univariate(&wave(2 * p, 1e-9, 1e-10))),
            ("empty".into(), Group::univariate(&[])),
            ("normal".into(), Group::univariate(&long)),
        ];
        let mut nan = long.clone();
        nan[3] = f32::NAN;
        nan[10] = f32::INFINITY;
        nan[11] = f32::NEG_INFINITY;
        nan[20] = f32::MAX;
        cases.push(("NaN/inf/MAX inside".into(), Group::univariate(&nan)));
        cases.push(("all NaN".into(), Group::univariate(&vec![f32::NAN; p + 3])));
        cases.push((
            "multivariate 3 (one constant)".into(),
            Group {
                v: 3,
                t: 2 * p,
                data: [
                    wave(2 * p, 1.0, 1.0),
                    vec![7.0; 2 * p],
                    wave(2 * p, -5.0, 3.0),
                ]
                .concat(),
                valid: None,
            },
        ));
        let mut report = Vec::new();
        for (name, g) in &cases {
            let s = m.forecast_samples(std::slice::from_ref(g), horizon, ns, &[42]);
            let a = m.forecast_analytic(std::slice::from_ref(g), horizon, &[0.1, 0.5, 0.9]);
            let mn = m.forecast_mean(std::slice::from_ref(g), horizon);
            assert_eq!(s[0].data.len(), g.v * horizon * ns, "{name}");
            assert!(
                s[0].data.iter().all(|x| x.is_finite()),
                "{name}: non-finite sample"
            );
            assert!(
                a[0].mean.iter().all(|x| x.is_finite())
                    && a[0].quantiles.iter().all(|x| x.is_finite()),
                "{name}: non-finite analytic"
            );
            assert!(
                mn[0].iter().all(|x| x.is_finite()),
                "{name}: non-finite mean"
            );
            // analytic quantiles are ordered
            for r in a[0].quantiles.chunks(3) {
                assert!(r[0] <= r[1] && r[1] <= r[2], "{name}: quantile crossing");
            }
            let mut med: Vec<f32> = (0..horizon)
                .map(|h| {
                    let mut x = s[0].at(0, h).to_vec();
                    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    x[nearest_rank_index(x.len(), 0.5)]
                })
                .collect();
            med.sort_by(|a, b| a.partial_cmp(b).unwrap());
            report.push((name.clone(), med[med.len() / 2], a[0].mean[horizon / 2]));
        }
        // degenerate shapes must not panic
        assert!(m.forecast_samples(&[], horizon, ns, &[]).is_empty());
        let g = Group::univariate(&long);
        assert!(m.forecast_samples(std::slice::from_ref(&g), 0, ns, &[1])[0]
            .data
            .is_empty());
        assert!(
            m.forecast_samples(std::slice::from_ref(&g), horizon, 0, &[1])[0]
                .data
                .is_empty()
        );
        let z = Group {
            v: 0,
            t: 5,
            data: vec![],
            valid: None,
        };
        assert!(
            m.forecast_samples(std::slice::from_ref(&z), horizon, ns, &[1])[0]
                .data
                .is_empty()
        );
        let short_data = Group {
            v: 2,
            t: 10,
            data: vec![1.0; 7],
            valid: None,
        }; // inconsistent length: defined result
        assert!(
            m.forecast_samples(std::slice::from_ref(&short_data), horizon, ns, &[1])[0]
                .data
                .iter()
                .all(|x| x.is_finite())
        );
        report
    }

    fn determinism_and_batching(m: &Toto, horizon: usize, ns: usize) {
        let p = m.cfg.patch;
        let ga = Group::univariate(&wave(3 * p + 5, 10.0, 2.0));
        let gb = Group {
            v: 2,
            t: p + 3,
            data: [wave(p + 3, 1.0, 1.0), wave(p + 3, -2.0, 0.5)].concat(),
            valid: None,
        };
        let gc = Group::univariate(&wave(p - 1, 100.0, 20.0));
        // repeated calls, same seed: bit-identical
        let r1 = m.forecast_samples(std::slice::from_ref(&ga), horizon, ns, &[9]);
        let r2 = m.forecast_samples(std::slice::from_ref(&ga), horizon, ns, &[9]);
        assert_eq!(r1[0].data, r2[0].data, "repeat call differs");
        // different seed changes the samples
        let r3 = m.forecast_samples(std::slice::from_ref(&ga), horizon, ns, &[10]);
        assert_ne!(r1[0].data, r3[0].data);
        // batch-size independence: alone vs in a batch of three (any position), bit-identical
        let batch = m.forecast_samples(
            &[gc.clone(), ga.clone(), gb.clone()],
            horizon,
            ns,
            &[1, 9, 3],
        );
        assert_eq!(
            batch[1].data, r1[0].data,
            "sampled forecast depends on the batch"
        );
        let solo_b = m.forecast_samples(std::slice::from_ref(&gb), horizon, ns, &[3]);
        assert_eq!(batch[2].data, solo_b[0].data);
        let ma = m.forecast_mean(std::slice::from_ref(&ga), horizon);
        let mb = m.forecast_mean(&[gb.clone(), ga.clone()], horizon);
        assert_eq!(mb[1], ma[0], "mean forecast depends on the batch");
        let aa = m.forecast_analytic(std::slice::from_ref(&ga), horizon, &[0.1, 0.9]);
        let ab = m.forecast_analytic(&[gc, ga], horizon, &[0.1, 0.9]);
        assert_eq!(
            ab[1].quantiles, aa[0].quantiles,
            "analytic forecast depends on the batch"
        );
        // thread-count independence
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let three = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let t1 = one.install(|| m.forecast_samples(std::slice::from_ref(&gb), horizon, ns, &[3]));
        let t3 = three.install(|| m.forecast_samples(std::slice::from_ref(&gb), horizon, ns, &[3]));
        assert_eq!(t1[0].data, t3[0].data, "thread count changes results");
    }

    #[test]
    fn tiny_model_robustness_battery() {
        let m = tiny();
        let rep = battery(&m, 20, 16);
        assert!(rep.len() >= 10);
    }

    #[test]
    fn tiny_model_determinism_and_batch_independence() {
        determinism_and_batching(&tiny(), 20, 16);
    }

    #[test]
    fn tiny_model_scale_equivariance() {
        // the model sees (x - mu)/sigma per patch, so a large affine rescaling must give a proportional forecast
        let m = tiny();
        let base = wave(40, 300.0, 50.0); // variance >> the scaler's 0.1 floor, which is the only non-equivariant term
        let big: Vec<f32> = base.iter().map(|x| x * 1e6).collect();
        let a = m.forecast_mean(&[Group::univariate(&base)], 8);
        let b = m.forecast_mean(&[Group::univariate(&big)], 8);
        let rel = a[0]
            .iter()
            .zip(&b[0])
            .map(|(x, y)| ((y / 1e6) - x).abs() / (x.abs() + 50.0))
            .fold(0f32, f32::max);
        assert!(rel < 2e-3, "rel {rel}");
    }

    /// Real checkpoint: the same battery (skipped when the weights are not on disk). Run with `--nocapture` for the table.
    #[test]
    #[ignore = "needs the real checkpoint ($TOTO_WEIGHTS); run with --release -- --ignored"]
    fn real_model_robustness_battery() {
        let Some(m) = real() else { return };
        let rep = battery(&m, 100, 16);
        println!(
            "{:<34} {:>16} {:>16}",
            "case", "sample median", "analytic mean"
        );
        for (n, a, b) in rep {
            println!("{n:<34} {a:>16.6e} {b:>16.6e}");
        }
    }

    #[test]
    #[ignore = "needs the real checkpoint ($TOTO_WEIGHTS); run with --release -- --ignored"]
    fn real_model_determinism_and_batch_independence() {
        let Some(m) = real() else { return };
        determinism_and_batching(&m, 100, 16);
    }
}
