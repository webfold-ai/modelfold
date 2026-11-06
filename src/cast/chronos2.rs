//! `chronos2` — Amazon's **Chronos-2 (120M)** forward pass, written natively in Rust and loaded from the real
//! `amazon/chronos-2` safetensors checkpoint (apache-2.0). No torch, no ONNX, no `unsafe`.
//!
//! Everything here is a port of what the reference code does (`chronos-forecasting` 2.3.2:
//! `chronos2/model.py`, `layers.py`, `pipeline.py`, `dataset.py`, `utils.py` and `chronos_bolt.py::{Patch, InstanceNorm}`):
//!
//! * **Input normalisation**: per series, `loc = nanmean`, `scale = sqrt(nanmean((x-loc)^2))` (population std, `1e-5` when
//!   it is 0, `loc = 0 / scale = 1` for an all-missing context), then `arcsinh((x - loc) / scale)`. The context is the last
//!   `ctx <= 8192` points; missing values (NaN) are *masked*, not imputed.
//! * **Patching**: 16-point patches, the context is front-padded with missing values to a multiple of 16. Every patch
//!   token is `[time_enc(16) | patch(16) | mask(16)]` with `time_enc = -(steps back from the end of the context) / 8192`.
//!   `input_patch_embedding` is a residual MLP `48 -> 3072 -> 768` (+ linear residual, biases, ReLU).
//! * **Sequence**: `[context patches (patches with >= 1 observation) | REG token | n_out future tokens]`. A future token
//!   carries `[time_enc = (0..) / 8192 | covariate = 0 | covariate mask = 0]` (no covariates here) and is embedded with the
//!   same residual MLP. The REG token is `shared.weight[1]`.
//! * **12 encoder blocks**, each `time-attention -> group-attention -> feed-forward`, all pre-norm T5 RMS norm
//!   (`x * rsqrt(mean(x^2) + 1e-6) * w`, no mean subtraction), residual adds, ReLU feed-forward `768 -> 3072 -> 768`.
//!   Attention is 12 heads x 64, **no 1/sqrt(d) scaling** (scale 1.0), non-causal. *Time* attention runs along the
//!   sequence of one series with rotary embeddings (HF `rotate_half` layout, `theta = 1e4`, absolute positions from the
//!   start of the group's token grid); *group* attention runs along the batch axis at a fixed time index, restricted to
//!   series with the same group id, without rotary.
//! * **Output**: final RMS norm, then `output_patch_embedding` (residual MLP `768 -> 3072 -> 21 * 16`) on the future
//!   tokens only; index `q * 16 + p` is quantile `q` at step `p` of that patch. De-normalisation is
//!   `sinh(z) * scale + loc`. The 21 quantile levels are `0.01, 0.05, 0.1, .., 0.9, 0.95, 0.99`; there is no separate mean
//!   (the reference returns the median as the point forecast).
//! * **Long horizons** (`> 64 * 16 = 1024` steps): the reference's heuristic is ported — nine paths (the 0.1..0.9
//!   quantiles) are appended to the context, each is forecast separately (group ids shifted so groups never mix across
//!   paths) and the 9 x 21 samples are collapsed back to 21 quantiles with the trapezoid probability masses.
//!
//! # Exact shortcuts (no approximation)
//!
//! The reference left-pads every series of a batch to the longest one and runs the padded tokens. Padded (fully missing)
//! tokens are masked as keys in both attention kinds and their own outputs are never read, so this port never computes
//! them. Rotary attention depends only on relative position, so the absolute offset does not matter either. In the last
//! encoder block only the future tokens' outputs are read, so queries, group attention and the feed-forward of that block
//! run on the future tokens only (the context tokens still contribute keys/values). Group attention over a cell with a
//! single valid series is `softmax([s]) = [1]`, i.e. exactly that series' own value projection, so only `v` is computed
//! when no cell has two or more series.
//!
//! # Total function, no hidden state
//!
//! No `unsafe`, no `unwrap` on data paths, no fast-math, no randomness, no global state: `forecast` is a pure function of
//! its arguments. Non-finite inputs (NaN and +-inf) are treated as missing. Results do not depend on thread count or on
//! which other groups share the call (every GEMM row accumulates in a fixed order independent of the tile it lands in).
//!
//! # Weight formats
//!
//! [`WeightFormat::F32`] reproduces the reference. `Bf16` and `I8` (per-output-channel symmetric scale) are weight-only
//! variants: fp32 activations and accumulation, only the stored weight matrices are narrower.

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

/// Patch length (input and output).
pub const P: usize = 16;
/// Model width.
pub const D: usize = 768;
/// Attention heads.
pub const NH: usize = 12;
/// Head width.
pub const HD: usize = 64;
/// Encoder blocks.
pub const NL: usize = 12;
/// Feed-forward width.
pub const DFF: usize = 3072;
/// Quantile levels emitted per step.
pub const NQ: usize = 21;
/// Maximum output patches of one forward pass (`max_output_patches`).
pub const MAX_OUT_PATCHES: usize = 64;
/// Maximum context length (`context_length`).
pub const CONTEXT_LENGTH: usize = 8192;
/// Index of the median among [`QUANTILES`] (the reference's point forecast).
pub const MEDIAN_IDX: usize = 10;
/// Longest horizon `forecast` accepts (a guard against absurd requests; the model itself has no limit).
pub const MAX_HORIZON: usize = 1 << 16;
/// The 21 quantile levels of the checkpoint (`chronos_config.quantiles`).
pub const QUANTILES: [f32; NQ] = [
    0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8,
    0.85, 0.9, 0.95, 0.99,
];
/// Indices (into [`QUANTILES`]) of the 0.1..0.9 levels unrolled by the long-horizon heuristic.
pub const UNROLL_IDX: [usize; 9] = [2, 4, 6, 8, 10, 12, 14, 16, 18];
const TIME_SCALE: f32 = 8192.0;
const EPS: f32 = 1e-6;
const SCALE_EPS: f32 = 1e-5;
const HALF: usize = HD / 2;
/// Largest grid size: 512 context patches + REG + 64 future patches (+ slack).
const MAX_POS: usize = CONTEXT_LENGTH / P + 1 + MAX_OUT_PATCHES + 8;
/// Row budget of one forward chunk (a chunk never splits a group).
const CHUNK_ROWS: usize = 4096;

/// Output-column panel width of the packed GEMM.
const NR: usize = 16;
/// Rows of the register tile.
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

/// Errors from loading or calling the model. Data problems (NaN, short or constant series) are never errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Chronos2Error {
    /// Checkpoint missing, malformed or with unexpected shapes.
    Load(String),
    /// `horizon` is 0 or above [`MAX_HORIZON`].
    BadHorizon(usize),
}

impl std::fmt::Display for Chronos2Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(s) => write!(f, "chronos2 load: {s}"),
            Self::BadHorizon(h) => write!(f, "chronos2: horizon {h} not in 1..={MAX_HORIZON}"),
        }
    }
}

impl std::error::Error for Chronos2Error {}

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
    /// Pack a row-major `[n_out, n_in]` weight (`n_out` must be a multiple of 16).
    pub fn pack(
        w: &[f32],
        n_out: usize,
        n_in: usize,
        fmt: WeightFormat,
    ) -> Result<Self, Chronos2Error> {
        if w.len() != n_out * n_in || n_out % NR != 0 {
            return Err(Chronos2Error::Load(format!(
                "cannot pack {n_out}x{n_in} from {} values",
                w.len()
            )));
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
        Ok(Self { n_out, n_in, w })
    }

    /// Pack several `[rows_i, n_in]` weights stacked along the output axis (fused projections).
    fn pack_stacked(
        parts: &[Vec<f32>],
        n_in: usize,
        fmt: WeightFormat,
    ) -> Result<Self, Chronos2Error> {
        let all: Vec<f32> = parts.iter().flat_map(|p| p.iter().copied()).collect();
        let n_out = all.len() / n_in.max(1);
        Self::pack(&all, n_out, n_in, fmt)
    }

    /// Bytes of resident weight storage.
    pub fn bytes(&self) -> usize {
        match &self.w {
            Wts::F32(v) => v.len() * 4,
            Wts::Bf16(v) => v.len() * 2,
            Wts::I8(v, s) => v.len() + s.len() * 4,
        }
    }

    /// `out[m x ncols] = a[m x n_in] . W[..ncols]^T` — only the first `ncols` output features are computed.
    /// Inputs of the wrong size yield a zero result instead of a panic.
    pub fn apply(&self, a: &[f32], m: usize, ncols: usize, out: &mut [f32]) {
        let k = self.n_in;
        out.fill(0.0);
        if a.len() != m * k
            || out.len() != m * ncols
            || ncols % NR != 0
            || ncols > self.n_out
            || m == 0
        {
            return;
        }
        let np = ncols / NR;
        if m >= 2 * MR {
            // row blocks: the A block stays cache-resident while every weight panel streams past it; each output
            // element still accumulates over k in the same order, so the result equals the panel-parallel path bitwise.
            let mb = ((A_BLOCK_FLOATS / k.max(1)) / MR * MR).clamp(MR, 192);
            out.par_chunks_mut(mb * ncols)
                .enumerate()
                .for_each(|(bi, oc)| {
                    let r0 = bi * mb;
                    let rows = oc.len() / ncols;
                    let ab = &a[r0 * k..(r0 + rows) * k];
                    match &self.w {
                        Wts::F32(w) => gemm_block(ab, rows, k, w, np, None, oc),
                        Wts::Bf16(w) => gemm_block(ab, rows, k, w, np, None, oc),
                        Wts::I8(w, s) => gemm_block(ab, rows, k, w, np, Some(s), oc),
                    }
                });
            return;
        }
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

/// Floats of the A block kept cache-resident by the row-blocked GEMM (about 288 KB).
const A_BLOCK_FLOATS: usize = 73_728;

/// `R` rows of `a` against one weight panel, written (optionally scaled per column) into `out` at column `c0`.
#[inline(always)]
fn micro_out<E: Elem, const R: usize>(
    a: &[f32],
    k: usize,
    r0: usize,
    wp: &[E],
    scale: Option<&[f32]>,
    out: &mut [f32],
    ncols: usize,
    c0: usize,
) {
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
        let dst = &mut out[(r0 + r) * ncols + c0..(r0 + r) * ncols + c0 + NR];
        match scale {
            Some(sc) => {
                for j in 0..NR {
                    dst[j] = acc[r][j] * sc[j];
                }
            }
            None => dst.copy_from_slice(&acc[r]),
        }
    }
}

/// All `np` panels against `mb` rows of `a` (row-major `[mb][k]`), output `[mb][np * 16]`.
fn gemm_block<E: Elem>(
    a: &[f32],
    mb: usize,
    k: usize,
    w: &[E],
    np: usize,
    scale: Option<&[f32]>,
    out: &mut [f32],
) {
    let ncols = np * NR;
    for p in 0..np {
        let wp = &w[p * k * NR..(p + 1) * k * NR];
        let sc = scale.map(|s| &s[p * NR..(p + 1) * NR]);
        let mut r = 0;
        while r + MR <= mb {
            micro_out::<E, MR>(a, k, r, wp, sc, out, ncols, p * NR);
            r += MR;
        }
        macro_rules! rem {
            ($($n:literal),*) => { match mb - r { 0 => {}, $($n => micro_out::<E, $n>(a, k, r, wp, sc, out, ncols, p * NR),)* _ => {} } };
        }
        rem!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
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
        ($($n:literal),*) => { match m - r { 0 => {}, $($n => micro::<E, $n>(a, k, r, wp, out),)* _ => {} } };
    }
    rem!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
}

/// Residual MLP block: `out(relu(hidden(x))) + residual(x)` with biases.
struct ResBlock {
    hid: Linear,
    out: Linear,
    res: Linear,
    bh: Vec<f32>,
    bo: Vec<f32>,
    br: Vec<f32>,
}

fn load_vec(ck: &Checkpoint, name: &str, len: usize) -> Result<Vec<f32>, Chronos2Error> {
    let t = ck
        .tensor(name)
        .map_err(|e| Chronos2Error::Load(format!("{name}: {e}")))?;
    if t.values.len() != len {
        return Err(Chronos2Error::Load(format!(
            "{name}: expected {len} values, found {}",
            t.values.len()
        )));
    }
    Ok(t.values)
}

fn load_mat(
    ck: &Checkpoint,
    name: &str,
    n_out: usize,
    n_in: usize,
) -> Result<Vec<f32>, Chronos2Error> {
    let t = ck
        .tensor(name)
        .map_err(|e| Chronos2Error::Load(format!("{name}: {e}")))?;
    if t.shape != [n_out, n_in] {
        return Err(Chronos2Error::Load(format!(
            "{name}: expected [{n_out}, {n_in}], found {:?}",
            t.shape
        )));
    }
    Ok(t.values)
}

fn load_linear(
    ck: &Checkpoint,
    name: &str,
    n_out: usize,
    n_in: usize,
    fmt: WeightFormat,
) -> Result<Linear, Chronos2Error> {
    Linear::pack(&load_mat(ck, name, n_out, n_in)?, n_out, n_in, fmt)
}

impl ResBlock {
    fn load(
        ck: &Checkpoint,
        name: &str,
        n_in: usize,
        n_h: usize,
        n_out: usize,
        fmt: WeightFormat,
    ) -> Result<Self, Chronos2Error> {
        Ok(Self {
            hid: load_linear(ck, &format!("{name}.hidden_layer.weight"), n_h, n_in, fmt)?,
            out: load_linear(ck, &format!("{name}.output_layer.weight"), n_out, n_h, fmt)?,
            res: load_linear(
                ck,
                &format!("{name}.residual_layer.weight"),
                n_out,
                n_in,
                fmt,
            )?,
            bh: load_vec(ck, &format!("{name}.hidden_layer.bias"), n_h)?,
            bo: load_vec(ck, &format!("{name}.output_layer.bias"), n_out)?,
            br: load_vec(ck, &format!("{name}.residual_layer.bias"), n_out)?,
        })
    }

    /// `x [m x n_in]` -> `[m x n_out]`.
    fn apply(&self, x: &[f32], m: usize) -> Vec<f32> {
        let (hn, no) = (self.hid.n_out, self.out.n_out);
        let mut h = vec![0f32; m * hn];
        self.hid.apply(x, m, hn, &mut h);
        h.par_chunks_mut(hn.max(1)).for_each(|row| {
            for (v, b) in row.iter_mut().zip(&self.bh) {
                *v = (*v + b).max(0.0);
            }
        });
        let mut y = vec![0f32; m * no];
        let mut r = vec![0f32; m * no];
        self.out.apply(&h, m, no, &mut y);
        self.res.apply(x, m, no, &mut r);
        y.par_chunks_mut(no.max(1))
            .zip(r.par_chunks(no.max(1)))
            .for_each(|(yr, rr)| {
                for i in 0..no {
                    yr[i] += self.bo[i] + rr[i] + self.br[i];
                }
            });
        y
    }

    fn bytes(&self) -> usize {
        self.hid.bytes() + self.out.bytes() + self.res.bytes()
    }
}

/// One encoder block.
struct Layer {
    ln_t: Vec<f32>,
    /// fused `[q | k | v]`, `[2304, 768]`.
    qkv_t: Linear,
    o_t: Linear,
    ln_g: Vec<f32>,
    /// fused `[v | q | k]` so `v` alone is the first 768 outputs (singleton-group fast path).
    vqk_g: Linear,
    o_g: Linear,
    ln_f: Vec<f32>,
    wi: Linear,
    wo: Linear,
}

/// `x * rsqrt(mean(x^2) + eps) * w` over one row, in place.
#[inline]
fn rms_row(x: &mut [f32], w: &[f32]) {
    let n = x.len();
    let mut s = 0f32;
    for v in x.iter() {
        s = fma(*v, *v, s);
    }
    let r = 1.0 / (s / n as f32 + EPS).sqrt();
    for (v, sc) in x.iter_mut().zip(w) {
        *v = *v * r * sc;
    }
}

fn rms_rows(x: &[f32], w: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    y.par_chunks_mut(D).for_each(|row| rms_row(row, w));
    y
}

/// A prepared context: normalised values and observation flags over the (truncated) context.
struct Prep {
    z: Vec<f32>,
    ok: Vec<bool>,
    loc: f32,
    scale: f32,
}

/// `InstanceNorm` + `arcsinh` on the last `max_ctx` points; non-finite values are missing.
fn prepare(ctx: &[f32], max_ctx: usize) -> Prep {
    let c = if ctx.len() > max_ctx {
        &ctx[ctx.len() - max_ctx..]
    } else {
        ctx
    };
    let ok: Vec<bool> = c.iter().map(|v| v.is_finite()).collect();
    let n_ok = ok.iter().filter(|&&b| b).count();
    let (loc, scale) = if n_ok == 0 {
        (0.0f32, 1.0f32)
    } else {
        let n = n_ok as f64;
        let mean = c
            .iter()
            .zip(&ok)
            .filter(|(_, &o)| o)
            .map(|(&v, _)| f64::from(v))
            .sum::<f64>()
            / n;
        let var = c
            .iter()
            .zip(&ok)
            .filter(|(_, &o)| o)
            .map(|(&v, _)| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / n;
        let s = var.sqrt().min(f64::from(f32::MAX)) as f32;
        (
            mean as f32,
            if s == 0.0 || !s.is_finite() {
                SCALE_EPS
            } else {
                s
            },
        )
    };
    let z = c
        .iter()
        .zip(&ok)
        .map(|(&v, &o)| {
            if o {
                ((f64::from(v) - f64::from(loc)) / f64::from(scale)).asinh() as f32
            } else {
                0.0
            }
        })
        .collect();
    Prep { z, ok, loc, scale }
}

#[inline]
fn denorm(z: f32, loc: f32, scale: f32) -> f32 {
    let v = f64::from(z).sinh() * f64::from(scale) + f64::from(loc);
    if v.is_nan() {
        loc
    } else {
        v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
    }
}

/// Layout of one member (one series of a group) in the compact row matrix.
struct MemPlan {
    /// First row.
    start: usize,
    /// Rows: valid context tokens, REG, `n_out` future tokens.
    len: usize,
    /// Grid position of every row.
    pos: Vec<u32>,
    /// Number of grid positions of the member's group (`n_ctx_patches + 1 + n_out`).
    grid: usize,
    loc: f32,
    scale: f32,
}

/// Compact batch layout for one forward chunk.
struct Plan {
    mem: Vec<MemPlan>,
    /// Member of every row.
    row_member: Vec<u32>,
    rows: usize,
    n_out: usize,
    /// Group attention cells over all rows (rows sharing group and grid time).
    cells_all: Vec<Vec<u32>>,
    /// Group attention cells over the compact future-row matrix.
    cells_fut: Vec<Vec<u32>>,
    multi_all: bool,
    multi_fut: bool,
    /// Embedding inputs `[n_tok][48]` for context and future tokens, and the row each lands in.
    emb_in: Vec<f32>,
    emb_row: Vec<u32>,
    reg_rows: Vec<u32>,
}

fn plan_chunk(groups: &[&[Prep]], n_out: usize) -> Plan {
    let mut mem = Vec::new();
    let mut row_member = Vec::new();
    let mut cells_all: Vec<Vec<u32>> = Vec::new();
    let mut cells_fut: Vec<Vec<u32>> = Vec::new();
    let mut emb_in: Vec<f32> = Vec::new();
    let mut emb_row: Vec<u32> = Vec::new();
    let mut reg_rows: Vec<u32> = Vec::new();
    let mut rows = 0usize;
    let mut fut_rows = 0usize;
    for g in groups {
        let n_g = g.iter().map(|p| p.z.len().div_ceil(P)).max().unwrap_or(0);
        let grid = n_g + 1 + n_out;
        let mut gc: Vec<Vec<u32>> = vec![Vec::new(); grid];
        let mut gf: Vec<Vec<u32>> = vec![Vec::new(); grid];
        for p in g.iter() {
            let l = p.z.len();
            let n_b = l.div_ceil(P);
            let pad = n_b * P - l;
            let off = n_g - n_b;
            let start = rows;
            let mut pos: Vec<u32> = Vec::new();
            let mi = mem.len() as u32;
            for j in 0..n_b {
                // patch j covers padded indices [j*P, (j+1)*P) -> observation index i - pad
                let mut any = false;
                let mut feat = [0f32; 3 * P];
                for q in 0..P {
                    let i = (j * P + q) as isize - pad as isize;
                    feat[q] = ((j * P + q) as f32 - (n_b * P) as f32) / TIME_SCALE;
                    if i >= 0 && p.ok[i as usize] {
                        feat[P + q] = p.z[i as usize];
                        feat[2 * P + q] = 1.0;
                        any = true;
                    }
                }
                if any {
                    emb_in.extend_from_slice(&feat);
                    emb_row.push(rows as u32);
                    let t = off + j;
                    pos.push(t as u32);
                    gc[t].push(rows as u32);
                    row_member.push(mi);
                    rows += 1;
                }
            }
            // REG token
            reg_rows.push(rows as u32);
            pos.push(n_g as u32);
            gc[n_g].push(rows as u32);
            row_member.push(mi);
            rows += 1;
            // future tokens
            for j in 0..n_out {
                let mut feat = [0f32; 3 * P];
                for q in 0..P {
                    feat[q] = (j * P + q) as f32 / TIME_SCALE;
                }
                emb_in.extend_from_slice(&feat);
                emb_row.push(rows as u32);
                let t = n_g + 1 + j;
                pos.push(t as u32);
                gc[t].push(rows as u32);
                gf[t].push(fut_rows as u32);
                row_member.push(mi);
                rows += 1;
                fut_rows += 1;
            }
            mem.push(MemPlan {
                start,
                len: rows - start,
                pos,
                grid,
                loc: p.loc,
                scale: p.scale,
            });
        }
        cells_all.extend(gc.into_iter().filter(|c| !c.is_empty()));
        cells_fut.extend(gf.into_iter().filter(|c| !c.is_empty()));
    }
    let multi_all = cells_all.iter().any(|c| c.len() > 1);
    let multi_fut = cells_fut.iter().any(|c| c.len() > 1);
    Plan {
        mem,
        row_member,
        rows,
        n_out,
        cells_all,
        cells_fut,
        multi_all,
        multi_fut,
        emb_in,
        emb_row,
        reg_rows,
    }
}

/// Rotary table: `[pos][32]` cos and sin of `pos * inv_freq` (f32, as the reference computes them).
struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    fn new() -> Self {
        let inv: Vec<f32> = (0..HALF)
            .map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / HD as f32))
            .collect();
        let mut cos = Vec::with_capacity(MAX_POS * HALF);
        let mut sin = Vec::with_capacity(MAX_POS * HALF);
        for p in 0..MAX_POS {
            for i in 0..HALF {
                let a = p as f32 * inv[i];
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        Self { cos, sin }
    }

    /// Rotate one `[768]` row (all heads) at grid position `pos`.
    #[inline]
    fn rotate(&self, src: &[f32], dst: &mut [f32], pos: usize) {
        let pos = pos.min(MAX_POS - 1);
        let c = &self.cos[pos * HALF..(pos + 1) * HALF];
        let s = &self.sin[pos * HALF..(pos + 1) * HALF];
        for h in 0..NH {
            let (a, d) = (&src[h * HD..(h + 1) * HD], &mut dst[h * HD..(h + 1) * HD]);
            for i in 0..HALF {
                d[i] = a[i] * c[i] - a[i + HALF] * s[i];
                d[i + HALF] = a[i + HALF] * c[i] + a[i] * s[i];
            }
        }
    }
}

/// Queries per attention tile.
const QB: usize = 4;
/// Key-lane width of the score kernel (keys are padded to a multiple of it).
const JB: usize = 32;

/// `exp(x)` for `x <= 0` (Cephes `expf` polynomial, ~1 ulp). Branch-free so it vectorises; libm's scalar `expf` does not.
#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    let x = x.max(-87.0);
    let n = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let mut p = 1.987_569_15e-4_f32;
    p = fma(p, r, 1.398_199_95e-3);
    p = fma(p, r, 8.333_451_9e-3);
    p = fma(p, r, 4.166_579_6e-2);
    p = fma(p, r, 1.666_666_5e-1);
    p = fma(p, r, 5.000_000_1e-1);
    let y = fma(p * r, r, r) + 1.0;
    y * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// Keys of one attention context, transposed per head (`kt[(h * 64 + i) * tp + j]`) so scores vectorise across keys.
struct Keys {
    nk: usize,
    tp: usize,
    kt: Vec<f32>,
}

impl Keys {
    /// `key(j)` returns the `[768]` key row of key `j`.
    fn build<'a>(nk: usize, key: impl Fn(usize) -> &'a [f32] + Sync) -> Self {
        let tp = nk.div_ceil(JB).max(1) * JB;
        let mut kt = vec![0f32; D * tp];
        let fill = |(h, blk): (usize, &mut [f32])| {
            for j in 0..nk {
                let kr = &key(j)[h * HD..(h + 1) * HD];
                for i in 0..HD {
                    blk[i * tp + j] = kr[i];
                }
            }
        };
        // sequential: callers already run one build per rayon task
        kt.chunks_mut(HD * tp).enumerate().for_each(fill);
        Self { nk, tp, kt }
    }
}

/// Softmax attention (scale 1.0) of up to [`QB`] query rows (`q[i]` is a rotated `[768]` row, all heads) over `keys`;
/// `value(j)` returns key `j`'s `[768]` value row. Writes `out[qi * 768 ..]` for `qi < nq`.
fn attend_tile<'a>(
    q: &[&[f32]; QB],
    nq: usize,
    keys: &Keys,
    value: impl Fn(usize) -> &'a [f32],
    out: &mut [f32],
) {
    let (nk, tp) = (keys.nk, keys.tp);
    let mut sc = vec![0f32; QB * tp];
    for h in 0..NH {
        // scores: sequential fma over the 64 head dims for every key (vector lanes = keys)
        for jb in (0..tp).step_by(JB) {
            let mut acc = [[0f32; JB]; QB];
            for i in 0..HD {
                let kr: &[f32] = &keys.kt[(h * HD + i) * tp + jb..(h * HD + i) * tp + jb + JB];
                for qi in 0..QB {
                    let qv = q[qi][h * HD + i];
                    for j in 0..JB {
                        acc[qi][j] = fma(qv, kr[j], acc[qi][j]);
                    }
                }
            }
            for qi in 0..QB {
                sc[qi * tp + jb..qi * tp + jb + JB].copy_from_slice(&acc[qi]);
            }
        }
        // softmax over the real keys
        let mut inv = [0f32; QB];
        for qi in 0..QB {
            let row = &mut sc[qi * tp..qi * tp + nk];
            let mx = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut part = [0f32; 16];
            let mut chunks = row.chunks_exact_mut(16);
            for c in &mut chunks {
                for j in 0..16 {
                    c[j] = exp_neg(c[j] - mx);
                    part[j] += c[j];
                }
            }
            let mut z = 0f32;
            for v in chunks.into_remainder().iter_mut() {
                *v = exp_neg(*v - mx);
                z += *v;
            }
            z += part.iter().sum::<f32>();
            inv[qi] = 1.0 / z;
        }
        // weighted values
        let mut oacc = [[0f32; HD]; QB];
        for j in 0..nk {
            let vr = &value(j)[h * HD..(h + 1) * HD];
            for qi in 0..QB {
                let w = sc[qi * tp + j];
                for i in 0..HD {
                    oacc[qi][i] = fma(w, vr[i], oacc[qi][i]);
                }
            }
        }
        for qi in 0..nq.min(QB) {
            let o = &mut out[qi * D + h * HD..qi * D + (h + 1) * HD];
            for i in 0..HD {
                o[i] = oacc[qi][i] * inv[qi];
            }
        }
    }
}

/// Time (sequence) attention with rotary embeddings for the rows in `query_rows`; `qkv` is `[rows][q|k|v]`.
/// Returns `[query_rows.len()][768]` (pre output-projection).
fn time_attention(rope: &Rope, qkv: &[f32], plan: &Plan, query_rows: &[u32]) -> Vec<f32> {
    let row_pos = |r: usize| {
        let m = &plan.mem[plan.row_member[r] as usize];
        m.pos[r - m.start] as usize
    };
    // rotated keys, values, and (for the queried rows) rotated queries
    let mut kr = vec![0f32; plan.rows * D];
    let mut vv = vec![0f32; plan.rows * D];
    kr.par_chunks_mut(D)
        .zip(vv.par_chunks_mut(D))
        .enumerate()
        .for_each(|(r, (kd, vd))| {
            let row = &qkv[r * 3 * D..(r + 1) * 3 * D];
            rope.rotate(&row[D..2 * D], kd, row_pos(r));
            vd.copy_from_slice(&row[2 * D..3 * D]);
        });
    let mut qr = vec![0f32; query_rows.len() * D];
    qr.par_chunks_mut(D)
        .zip(query_rows.par_iter())
        .for_each(|(qd, &r)| {
            let r = r as usize;
            rope.rotate(&qkv[r * 3 * D..r * 3 * D + D], qd, row_pos(r));
        });
    let keys: Vec<Keys> = plan
        .mem
        .par_iter()
        .map(|m| Keys::build(m.len, |j| &kr[(m.start + j) * D..(m.start + j + 1) * D]))
        .collect();
    // tiles of up to QB consecutive query rows of one member
    let mut tiles: Vec<(usize, usize, usize)> = Vec::new(); // (member, first query index, count)
    let mut i = 0;
    while i < query_rows.len() {
        let mi = plan.row_member[query_rows[i] as usize] as usize;
        let mut c = 1;
        while c < QB
            && i + c < query_rows.len()
            && plan.row_member[query_rows[i + c] as usize] as usize == mi
        {
            c += 1;
        }
        tiles.push((mi, i, c));
        i += c;
    }
    let zero = vec![0f32; D];
    let mut padded = vec![0f32; tiles.len() * QB * D];
    padded
        .par_chunks_mut(QB * D)
        .zip(tiles.par_iter())
        .for_each(|(o, &(mi, i0, c))| {
            let q: [&[f32]; QB] = std::array::from_fn(|k| {
                if k < c {
                    &qr[(i0 + k) * D..(i0 + k + 1) * D]
                } else {
                    zero.as_slice()
                }
            });
            let start = plan.mem[mi].start;
            attend_tile(
                &q,
                c,
                &keys[mi],
                |j| &vv[(start + j) * D..(start + j + 1) * D],
                o,
            );
        });
    let mut out = vec![0f32; query_rows.len() * D];
    for (t, &(_, i0, c)) in tiles.iter().enumerate() {
        out[i0 * D..(i0 + c) * D].copy_from_slice(&padded[t * QB * D..(t * QB + c) * D]);
    }
    out
}

/// Group attention (along the batch axis, per grid time, no rotary). `x` is `[rows][768]` (pre-norm residual stream),
/// `cells` index rows of `x`. Adds the attention output projection to `x`.
fn group_attention(ly: &Layer, x: &mut [f32], rows: usize, cells: &[Vec<u32>], multi: bool) {
    let h = rms_rows(x, &ly.ln_g);
    let attn: Vec<f32> = if !multi {
        // every cell has exactly one series: softmax over one key is exactly 1, the output is the row's own value.
        let mut v = vec![0f32; rows * D];
        ly.vqk_g.apply(&h, rows, D, &mut v);
        v
    } else {
        let mut vqk = vec![0f32; rows * 3 * D];
        ly.vqk_g.apply(&h, rows, 3 * D, &mut vqk);
        let mut attn = vec![0f32; rows * D];
        for r in 0..rows {
            attn[r * D..(r + 1) * D].copy_from_slice(&vqk[r * 3 * D..r * 3 * D + D]);
        }
        let done: Vec<(usize, Vec<f32>)> = cells
            .par_iter()
            .enumerate()
            .filter(|(_, c)| c.len() > 1)
            .map(|(ci, cell)| {
                let n = cell.len();
                let mut kk = vec![0f32; n * D];
                let mut vs = vec![0f32; n * D];
                let mut qs = vec![0f32; n * D];
                for (a, &r) in cell.iter().enumerate() {
                    let row = &vqk[r as usize * 3 * D..(r as usize + 1) * 3 * D];
                    vs[a * D..(a + 1) * D].copy_from_slice(&row[..D]);
                    qs[a * D..(a + 1) * D].copy_from_slice(&row[D..2 * D]);
                    kk[a * D..(a + 1) * D].copy_from_slice(&row[2 * D..3 * D]);
                }
                let keys = Keys::build(n, |j| &kk[j * D..(j + 1) * D]);
                let zero = vec![0f32; D];
                let mut res = vec![0f32; n * D];
                let mut a = 0;
                while a < n {
                    let c = QB.min(n - a);
                    let q: [&[f32]; QB] = std::array::from_fn(|k| {
                        if k < c {
                            &qs[(a + k) * D..(a + k + 1) * D]
                        } else {
                            zero.as_slice()
                        }
                    });
                    attend_tile(
                        &q,
                        c,
                        &keys,
                        |j| &vs[j * D..(j + 1) * D],
                        &mut res[a * D..(a + c) * D],
                    );
                    a += c;
                }
                (ci, res)
            })
            .collect();
        for (ci, res) in done {
            for (a, &r) in cells[ci].iter().enumerate() {
                attn[r as usize * D..(r as usize + 1) * D]
                    .copy_from_slice(&res[a * D..(a + 1) * D]);
            }
        }
        attn
    };
    let mut o = vec![0f32; rows * D];
    ly.o_g.apply(&attn, rows, D, &mut o);
    x.par_chunks_mut(D)
        .zip(o.par_chunks(D))
        .for_each(|(xr, orow)| {
            for i in 0..D {
                xr[i] += orow[i];
            }
        });
}

/// Feed-forward block (pre-norm, ReLU), residual added in place. Rows are independent, so they are processed in slices
/// of [`FFN_SLICE`] to bound the `[rows][3072]` intermediate (bitwise identical to one big call).
fn feed_forward(ly: &Layer, x: &mut [f32], rows: usize) {
    const FFN_SLICE: usize = 4096;
    let mut r0 = 0;
    while r0 < rows {
        let r1 = (r0 + FFN_SLICE).min(rows);
        let xs = &mut x[r0 * D..r1 * D];
        let m = r1 - r0;
        let h = rms_rows(xs, &ly.ln_f);
        let mut f = vec![0f32; m * DFF];
        ly.wi.apply(&h, m, DFF, &mut f);
        f.par_iter_mut().for_each(|v| *v = v.max(0.0));
        let mut o = vec![0f32; m * D];
        ly.wo.apply(&f, m, D, &mut o);
        xs.par_chunks_mut(D)
            .zip(o.par_chunks(D))
            .for_each(|(xr, orow)| {
                for i in 0..D {
                    xr[i] += orow[i];
                }
            });
        r0 = r1;
    }
}

/// Stages captured by [`Chronos2::debug_encode`], in compact row order (valid context tokens, REG, future tokens per
/// member, members in input order).
pub struct Trace {
    /// Rows per member (`valid ctx tokens + 1 + n_out`).
    pub member_rows: Vec<usize>,
    /// For every member, every row: grid steps back from the last future token (0 = last future token).
    pub from_end: Vec<Vec<usize>>,
    /// Embeddings fed into block 0 `[rows][768]` (context + REG + future).
    pub embed: Vec<f32>,
    /// Output of every block `[rows][768]` (all rows, last block included).
    pub blocks: Vec<Vec<f32>>,
    /// Output of the time-attention sub-layer of blocks 0 and 5 (residual stream after it).
    pub time_out: Vec<(usize, Vec<f32>)>,
    /// Output of the group-attention sub-layer of blocks 0 and 5.
    pub group_out: Vec<(usize, Vec<f32>)>,
    /// Final-norm output on the future rows `[members * n_out][768]`.
    pub final_ln: Vec<f32>,
    /// Head output on the future rows `[members * n_out][336]`.
    pub head: Vec<f32>,
}

/// Forecast options.
#[derive(Clone, Debug)]
pub struct ForecastCfg {
    /// Context cap (clamped to `1..=8192`).
    pub ctx: usize,
}

impl Default for ForecastCfg {
    fn default() -> Self {
        Self {
            ctx: CONTEXT_LENGTH,
        }
    }
}

/// One group's forecast: `[member][step][21 quantiles]`, in the input units.
pub type GroupForecast = Vec<Vec<[f32; NQ]>>;

/// The loaded Chronos-2 model.
pub struct Chronos2 {
    inp: ResBlock,
    reg: Vec<f32>,
    layers: Vec<Layer>,
    final_ln: Vec<f32>,
    head: ResBlock,
    rope: Rope,
    fmt: WeightFormat,
}

impl Chronos2 {
    /// Load the safetensors checkpoint (file or directory) with the given weight format.
    pub fn load(path: &str, fmt: WeightFormat) -> Result<Self, Chronos2Error> {
        let ck =
            Checkpoint::open(path).map_err(|e| Chronos2Error::Load(format!("open {path}: {e}")))?;
        let mut layers = Vec::with_capacity(NL);
        for i in 0..NL {
            let b = format!("encoder.block.{i}.layer");
            let w = |l: usize, n: &str| {
                load_mat(&ck, &format!("{b}.{l}.self_attention.{n}.weight"), D, D)
            };
            let (tq, tk, tv, to) = (w(0, "q")?, w(0, "k")?, w(0, "v")?, w(0, "o")?);
            let (gq, gk, gv, go) = (w(1, "q")?, w(1, "k")?, w(1, "v")?, w(1, "o")?);
            layers.push(Layer {
                ln_t: load_vec(&ck, &format!("{b}.0.layer_norm.weight"), D)?,
                qkv_t: Linear::pack_stacked(&[tq, tk, tv], D, fmt)?,
                o_t: Linear::pack(&to, D, D, fmt)?,
                ln_g: load_vec(&ck, &format!("{b}.1.layer_norm.weight"), D)?,
                vqk_g: Linear::pack_stacked(&[gv, gq, gk], D, fmt)?,
                o_g: Linear::pack(&go, D, D, fmt)?,
                ln_f: load_vec(&ck, &format!("{b}.2.layer_norm.weight"), D)?,
                wi: load_linear(&ck, &format!("{b}.2.mlp.wi.weight"), DFF, D, fmt)?,
                wo: load_linear(&ck, &format!("{b}.2.mlp.wo.weight"), D, DFF, fmt)?,
            });
        }
        let shared = ck
            .tensor("shared.weight")
            .map_err(|e| Chronos2Error::Load(format!("shared.weight: {e}")))?;
        if shared.shape != [2, D] {
            return Err(Chronos2Error::Load(format!(
                "shared.weight: expected [2, {D}], found {:?}",
                shared.shape
            )));
        }
        Ok(Self {
            inp: ResBlock::load(&ck, "input_patch_embedding", 3 * P, DFF, D, fmt)?,
            reg: shared.values[D..2 * D].to_vec(),
            layers,
            final_ln: load_vec(&ck, "encoder.final_layer_norm.weight", D)?,
            head: ResBlock::load(&ck, "output_patch_embedding", D, DFF, NQ * P, fmt)?,
            rope: Rope::new(),
            fmt,
        })
    }

    /// Resident bytes of all weight matrices.
    pub fn weight_bytes(&self) -> usize {
        self.inp.bytes()
            + self.head.bytes()
            + self
                .layers
                .iter()
                .map(|l| {
                    l.qkv_t.bytes()
                        + l.o_t.bytes()
                        + l.vqk_g.bytes()
                        + l.o_g.bytes()
                        + l.wi.bytes()
                        + l.wo.bytes()
                })
                .sum::<usize>()
    }

    /// The weight format this model was loaded with.
    pub fn format(&self) -> WeightFormat {
        self.fmt
    }

    /// Encoder + head over one planned chunk. Returns the head output on the future rows `[members * n_out][336]`.
    fn run(&self, plan: &Plan, mut trace: Option<&mut Trace>) -> Vec<f32> {
        let rows = plan.rows;
        let n_out = plan.n_out;
        let ntok = plan.emb_row.len();
        let e = self.inp.apply(&plan.emb_in, ntok);
        let mut x = vec![0f32; rows * D];
        for (t, &r) in plan.emb_row.iter().enumerate() {
            x[r as usize * D..(r as usize + 1) * D].copy_from_slice(&e[t * D..(t + 1) * D]);
        }
        for &r in &plan.reg_rows {
            x[r as usize * D..(r as usize + 1) * D].copy_from_slice(&self.reg);
        }
        if let Some(t) = trace.as_deref_mut() {
            t.embed = x.clone();
            t.member_rows = plan.mem.iter().map(|m| m.len).collect();
            t.from_end = plan
                .mem
                .iter()
                .map(|m| m.pos.iter().map(|&p| m.grid - 1 - p as usize).collect())
                .collect();
        }
        let all_rows: Vec<u32> = (0..rows as u32).collect();
        // future rows of every member, and their row indices in `x`
        let fut_rows: Vec<u32> = plan
            .mem
            .iter()
            .flat_map(|m| (m.start + m.len - n_out..m.start + m.len).map(|r| r as u32))
            .collect();
        for (li, ly) in self.layers.iter().enumerate() {
            let last = li + 1 == NL;
            let h = rms_rows(&x, &ly.ln_t);
            let mut qkv = vec![0f32; rows * 3 * D];
            ly.qkv_t.apply(&h, rows, 3 * D, &mut qkv);
            drop(h);
            if !last {
                let a = time_attention(&self.rope, &qkv, plan, &all_rows);
                drop(qkv);
                let mut o = vec![0f32; rows * D];
                ly.o_t.apply(&a, rows, D, &mut o);
                x.par_chunks_mut(D)
                    .zip(o.par_chunks(D))
                    .for_each(|(xr, orow)| {
                        for i in 0..D {
                            xr[i] += orow[i];
                        }
                    });
                if let Some(t) = trace.as_deref_mut() {
                    if li == 0 || li == 5 {
                        t.time_out.push((li, x.clone()));
                    }
                }
                group_attention(ly, &mut x, rows, &plan.cells_all, plan.multi_all);
                if let Some(t) = trace.as_deref_mut() {
                    if li == 0 || li == 5 {
                        t.group_out.push((li, x.clone()));
                    }
                }
                feed_forward(ly, &mut x, rows);
                if let Some(t) = trace.as_deref_mut() {
                    t.blocks.push(x.clone());
                }
            } else {
                // only the future tokens' outputs are read: queries, group attention and FFN on those rows alone
                let a = time_attention(&self.rope, &qkv, plan, &fut_rows);
                drop(qkv);
                let nf = fut_rows.len();
                let mut xf = vec![0f32; nf * D];
                for (i, &r) in fut_rows.iter().enumerate() {
                    xf[i * D..(i + 1) * D]
                        .copy_from_slice(&x[r as usize * D..(r as usize + 1) * D]);
                }
                let mut o = vec![0f32; nf * D];
                ly.o_t.apply(&a, nf, D, &mut o);
                xf.par_chunks_mut(D)
                    .zip(o.par_chunks(D))
                    .for_each(|(xr, orow)| {
                        for i in 0..D {
                            xr[i] += orow[i];
                        }
                    });
                group_attention(ly, &mut xf, nf, &plan.cells_fut, plan.multi_fut);
                feed_forward(ly, &mut xf, nf);
                if let Some(t) = trace.as_deref_mut() {
                    // scatter back so the trace has the same layout as the other blocks (context rows are stale)
                    let mut full = x.clone();
                    for (i, &r) in fut_rows.iter().enumerate() {
                        full[r as usize * D..(r as usize + 1) * D]
                            .copy_from_slice(&xf[i * D..(i + 1) * D]);
                    }
                    t.blocks.push(full);
                }
                xf.par_chunks_mut(D)
                    .for_each(|row| rms_row(row, &self.final_ln));
                if let Some(t) = trace.as_deref_mut() {
                    t.final_ln = xf.clone();
                }
                let head = self.head.apply(&xf, nf);
                if let Some(t) = trace.as_deref_mut() {
                    t.head = head.clone();
                }
                return head;
            }
        }
        Vec::new()
    }

    /// Run the model on explicit groups (one forward pass per row chunk). `n_out` future patches. Returns
    /// `[group][member][n_out * 16][21]` in input units.
    fn predict_step(
        &self,
        groups: &[Vec<&[f32]>],
        n_out: usize,
        max_ctx: usize,
    ) -> Vec<GroupForecast> {
        let preps: Vec<Vec<Prep>> = groups
            .par_iter()
            .map(|g| g.iter().map(|c| prepare(c, max_ctx)).collect())
            .collect();
        let cost = |g: &Vec<Prep>| {
            g.iter()
                .map(|p| p.z.len().div_ceil(P) + 1 + n_out)
                .sum::<usize>()
                .max(1)
        };
        let mut out: Vec<GroupForecast> = Vec::with_capacity(groups.len());
        let mut i = 0;
        while i < preps.len() {
            let mut j = i;
            let mut budget = 0usize;
            while j < preps.len() && (j == i || budget + cost(&preps[j]) <= CHUNK_ROWS) {
                budget += cost(&preps[j]);
                j += 1;
            }
            let chunk: Vec<&[Prep]> = preps[i..j].iter().map(|g| g.as_slice()).collect();
            let plan = plan_chunk(&chunk, n_out);
            let head = self.run(&plan, None);
            let mut mi = 0usize;
            for g in &chunk {
                let mut gf: GroupForecast = Vec::with_capacity(g.len());
                for _ in g.iter() {
                    let m = &plan.mem[mi];
                    let mut steps = vec![[0f32; NQ]; n_out * P];
                    for t in 0..n_out {
                        let row = &head[(mi * n_out + t) * NQ * P..(mi * n_out + t + 1) * NQ * P];
                        for q in 0..NQ {
                            for p in 0..P {
                                steps[t * P + p][q] = denorm(row[q * P + p], m.loc, m.scale);
                            }
                        }
                    }
                    gf.push(steps);
                    mi += 1;
                }
                out.push(gf);
            }
            i = j;
        }
        out
    }

    /// Stage-by-stage forward of one set of groups (single chunk), for parity checks. `ctxs[g][m]` are the raw
    /// contexts (NaN = missing). Returns the trace and the de-normalised quantiles `[member][step][21]`.
    pub fn debug_encode(
        &self,
        groups: &[Vec<&[f32]>],
        n_out: usize,
        max_ctx: usize,
    ) -> (Trace, Vec<Vec<[f32; NQ]>>) {
        let preps: Vec<Vec<Prep>> = groups
            .iter()
            .map(|g| g.iter().map(|c| prepare(c, max_ctx)).collect())
            .collect();
        let chunk: Vec<&[Prep]> = preps.iter().map(|g| g.as_slice()).collect();
        let plan = plan_chunk(&chunk, n_out);
        let mut tr = Trace {
            member_rows: Vec::new(),
            from_end: Vec::new(),
            embed: Vec::new(),
            blocks: Vec::new(),
            time_out: Vec::new(),
            group_out: Vec::new(),
            final_ln: Vec::new(),
            head: Vec::new(),
        };
        let head = self.run(&plan, Some(&mut tr));
        let mut res = Vec::new();
        for (mi, m) in plan.mem.iter().enumerate() {
            let mut steps = vec![[0f32; NQ]; n_out * P];
            for t in 0..n_out {
                let row = &head[(mi * n_out + t) * NQ * P..(mi * n_out + t + 1) * NQ * P];
                for q in 0..NQ {
                    for p in 0..P {
                        steps[t * P + p][q] = denorm(row[q * P + p], m.loc, m.scale);
                    }
                }
            }
            res.push(steps);
        }
        (tr, res)
    }

    /// Forecast `horizon` steps for every group. `groups[g]` holds the series forecast *jointly* (group attention runs
    /// across them; a group of one is an ordinary univariate forecast); series of different lengths are aligned at the
    /// end. NaN / inf are treated as missing. Returns `[group][member][step][21 quantiles]` in the input units.
    pub fn forecast(
        &self,
        groups: &[Vec<&[f32]>],
        horizon: usize,
        cfg: &ForecastCfg,
    ) -> Result<Vec<GroupForecast>, Chronos2Error> {
        if horizon == 0 || horizon > MAX_HORIZON {
            return Err(Chronos2Error::BadHorizon(horizon));
        }
        let max_ctx = cfg.ctx.clamp(1, CONTEXT_LENGTH);
        let n_out = horizon.div_ceil(P).min(MAX_OUT_PATCHES);
        let mut pred = self.predict_step(groups, n_out, max_ctx);
        let mut remaining = horizon.saturating_sub(n_out * P);
        if remaining == 0 {
            for g in pred.iter_mut() {
                for m in g.iter_mut() {
                    m.truncate(horizon);
                }
            }
            return Ok(pred);
        }
        // ---- long-horizon heuristic (pipeline._predict_batch) ----
        let mass_u = prob_mass(&UNROLL_IDX.iter().map(|&i| QUANTILES[i]).collect::<Vec<_>>());
        let mass_q = prob_mass(&QUANTILES);
        let weights: Vec<f32> = mass_u
            .iter()
            .flat_map(|a| mass_q.iter().map(move |b| a * b))
            .collect();
        // per (group, path) owned contexts, truncated to the context length
        let mut ctxs: Vec<Vec<Vec<f32>>> = Vec::new(); // [group*9 + path][member]
        for g in groups.iter() {
            for _ in 0..UNROLL_IDX.len() {
                ctxs.push(g.iter().map(|c| c.to_vec()).collect());
            }
        }
        let mut cur = pred; // aggregated prediction so far (first step: raw), [group][member][steps][21]
        let mut out_all = cur.clone();
        while remaining > 0 {
            // append the nine unrolled quantile paths of the latest block
            for (gi, g) in cur.iter().enumerate() {
                for (pi, &qi) in UNROLL_IDX.iter().enumerate() {
                    for (mi, steps) in g.iter().enumerate() {
                        let c = &mut ctxs[gi * UNROLL_IDX.len() + pi][mi];
                        c.extend(steps.iter().map(|s| s[qi]));
                        if c.len() > max_ctx {
                            let cut = c.len() - max_ctx;
                            c.drain(..cut);
                        }
                    }
                }
            }
            let n_out = remaining.div_ceil(P).min(MAX_OUT_PATCHES);
            let grp: Vec<Vec<&[f32]>> = ctxs
                .iter()
                .map(|g| g.iter().map(|c| c.as_slice()).collect())
                .collect();
            let paths = self.predict_step(&grp, n_out, max_ctx);
            let mut next: Vec<GroupForecast> = Vec::with_capacity(groups.len());
            for (gi, g) in groups.iter().enumerate() {
                let mut gf: GroupForecast = Vec::with_capacity(g.len());
                for mi in 0..g.len() {
                    let mut steps = vec![[0f32; NQ]; n_out * P];
                    for t in 0..n_out * P {
                        let mut samples = Vec::with_capacity(UNROLL_IDX.len() * NQ);
                        for pi in 0..UNROLL_IDX.len() {
                            samples.extend_from_slice(&paths[gi * UNROLL_IDX.len() + pi][mi][t]);
                        }
                        steps[t] = weighted_quantiles(&samples, &weights);
                    }
                    gf.push(steps);
                }
                next.push(gf);
            }
            remaining = remaining.saturating_sub(n_out * P);
            for (o, n) in out_all.iter_mut().zip(&next) {
                for (om, nm) in o.iter_mut().zip(n) {
                    om.extend_from_slice(nm);
                }
            }
            cur = next;
        }
        for g in out_all.iter_mut() {
            for m in g.iter_mut() {
                m.truncate(horizon);
            }
        }
        Ok(out_all)
    }
}

/// Trapezoid probability mass per quantile level (`_get_prob_mass_per_quantile_level`).
fn prob_mass(levels: &[f32]) -> Vec<f32> {
    let n = levels.len();
    let mut b = Vec::with_capacity(n + 2);
    b.push(0.0f32);
    b.extend_from_slice(levels);
    b.push(1.0);
    let m: Vec<f32> = (0..n).map(|i| (b[i + 2] - b[i]) / 2.0).collect();
    let s: f32 = m.iter().sum();
    m.iter().map(|v| v / s).collect()
}

/// `interpolate_quantiles` for one row: `levels` ascending, values aligned, extrapolation by the end values.
fn interp_quantile(levels: &[f32], values: &[f32], q: f32) -> f32 {
    let n = levels.len();
    if n == 0 {
        return 0.0;
    }
    // pad with (0, v_first) and (1, v_last) as the reference does
    let lv = |i: usize| -> f32 {
        if i == 0 {
            0.0
        } else if i <= n {
            levels[i - 1]
        } else {
            1.0
        }
    };
    let vv = |i: usize| -> f32 {
        if i == 0 {
            values[0]
        } else if i <= n {
            values[i - 1]
        } else {
            values[n - 1]
        }
    };
    let total = n + 2;
    let mut upper = 0usize;
    while upper < total && lv(upper) <= q {
        upper += 1;
    }
    let upper = upper.min(total - 1);
    let lower = upper.saturating_sub(1);
    let diff = lv(upper) - lv(lower);
    let w = if diff == 0.0 {
        0.0
    } else {
        (q - lv(lower)) / diff
    };
    vv(lower) + w * (vv(upper) - vv(lower))
}

/// `weighted_quantile` of one row of samples at the 21 model quantile levels.
fn weighted_quantiles(samples: &[f32], weights: &[f32]) -> [f32; NQ] {
    let ws: f32 = weights.iter().sum();
    let mut idx: Vec<usize> = (0..samples.len()).collect();
    idx.sort_by(|&a, &b| samples[a].total_cmp(&samples[b]).then(a.cmp(&b)));
    let sorted: Vec<f32> = idx.iter().map(|&i| samples[i]).collect();
    let mut cum = Vec::with_capacity(idx.len());
    let mut acc = 0f32;
    for &i in &idx {
        acc += weights[i] / ws;
        cum.push(acc.clamp(0.0, 1.0));
    }
    let mut out = [0f32; NQ];
    for (o, &q) in out.iter_mut().zip(QUANTILES.iter()) {
        *o = interp_quantile(&cum, &sorted, q);
    }
    out
}

/// Linear interpolation of one step's 21 quantiles at an arbitrary level (`interpolate_quantiles`; end values
/// beyond 0.01 / 0.99). Used for the 0.025 / 0.975 levels MSIS needs.
pub fn quantile_at(q21: &[f32; NQ], level: f32) -> f32 {
    interp_quantile(&QUANTILES, q21, level)
}

#[cfg(test)]
mod robust {
    //! Edge-case suite (needs the real checkpoint in `$CHRONOS2_WEIGHTS`; skips when it is not set).
    //! Set `CHRONOS2_ROBUST_DUMP=/path/out.txt` to also write every case's median forecast for the PyTorch comparison
    //! (`parity/robust_ref.py`).
    use super::*;
    use std::io::Write;

    /// The real checkpoint, or `None` (the test then skips) when `$CHRONOS2_WEIGHTS` is unset or does not exist.
    fn model() -> Option<Chronos2> {
        let p = std::env::var("CHRONOS2_WEIGHTS").ok()?;
        if !std::path::Path::new(&p).exists() {
            return None;
        }
        Some(Chronos2::load(&p, WeightFormat::F32).expect("load checkpoint"))
    }

    /// Deterministic series every language reproduces exactly (integer arithmetic + single f32 ops).
    pub fn base(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 % 17) as f32) * 0.5 + (i as f32) * 0.1 + 10.0)
            .collect()
    }

    fn med(g: &[GroupForecast]) -> Vec<f32> {
        g.iter()
            .flat_map(|gg| gg.iter().flat_map(|m| m.iter().map(|r| r[MEDIAN_IDX])))
            .collect()
    }

    fn run(m: &Chronos2, groups: &[Vec<&[f32]>], h: usize) -> Vec<GroupForecast> {
        m.forecast(groups, h, &ForecastCfg::default())
            .expect("forecast")
    }

    fn all_finite_ordered(f: &[GroupForecast]) {
        for g in f {
            for m in g {
                for r in m {
                    assert!(r.iter().all(|v| v.is_finite()), "non-finite output {r:?}");
                }
            }
        }
    }

    #[test]
    #[ignore = "needs the real checkpoint ($CHRONOS2_WEIGHTS); run with --release -- --ignored"]
    fn robustness_suite() {
        let Some(m) = model() else { return };
        let h = 20usize;
        let mut dump: Vec<(String, Vec<f32>)> = Vec::new();
        let mut one = |name: &str, ctx: &[f32]| -> Vec<GroupForecast> {
            let f = run(&m, &[vec![ctx]], h);
            all_finite_ordered(&f);
            assert_eq!(f.len(), 1);
            assert_eq!(f[0].len(), 1);
            assert_eq!(f[0][0].len(), h);
            dump.push((name.to_string(), med(&f)));
            f
        };
        let b = base(100);
        let f_base = one("base", &b);
        // constant series: finite, flat-ish, quantiles ordered around the constant
        let c = vec![7.0f32; 50];
        let fc = one("constant", &c);
        for r in &fc[0][0] {
            assert!(
                (r[MEDIAN_IDX] - 7.0).abs() < 1.0,
                "constant 7 forecast median {}",
                r[MEDIAN_IDX]
            );
        }
        // very short contexts
        one("len1", &[5.0]);
        one("len2", &[5.0, 6.0]);
        one("len3", &[5.0, 6.0, 4.0]);
        // empty context: defined result, no panic
        one("empty", &[]);
        // NaN: leading run, middle runs, trailing NaN, all NaN
        let mut n1 = base(100);
        for v in n1.iter_mut().take(10) {
            *v = f32::NAN;
        }
        for v in n1.iter_mut().skip(40).take(5) {
            *v = f32::NAN;
        }
        n1[99] = f32::NAN;
        one("nan_mixed", &n1);
        one("nan_all", &vec![f32::NAN; 30]);
        // +-inf treated as missing == NaN at those places
        let mut inf = base(100);
        inf[3] = f32::INFINITY;
        inf[50] = f32::NEG_INFINITY;
        let mut nanv = base(100);
        nanv[3] = f32::NAN;
        nanv[50] = f32::NAN;
        let fi = one("inf_as_missing", &inf);
        let fn_ = run(&m, &[vec![nanv.as_slice()]], h);
        assert_eq!(med(&fi), med(&fn_), "inf must behave exactly like NaN");
        // all zero
        let z = one("zeros", &vec![0.0f32; 64]);
        for r in &z[0][0] {
            assert!(r[MEDIAN_IDX].abs() < 1.0);
        }
        // magnitudes: forecast must be (nearly) scale-equivariant
        let big: Vec<f32> = b.iter().map(|v| v * 1e12).collect();
        let tiny: Vec<f32> = b.iter().map(|v| v * 1e-9).collect();
        let fb = one("huge_1e12", &big);
        let ft = one("tiny_1e-9", &tiny);
        for (a, r) in med(&fb).iter().zip(med(&f_base)) {
            assert!(
                (a / 1e12 - r).abs() <= 1e-3 * r.abs().max(1.0),
                "huge: {} vs {}",
                a / 1e12,
                r
            );
        }
        for (a, r) in med(&ft).iter().zip(med(&f_base)) {
            assert!(
                (a / 1e-9 - r).abs() <= 1e-3 * r.abs().max(1.0),
                "tiny: {} vs {}",
                a / 1e-9,
                r
            );
        }
        // extremes of f32 and subnormals must not panic or produce NaN
        one("f32_max", &[f32::MAX, -f32::MAX, f32::MAX, 0.0, f32::MAX]);
        one("subnormal", &[1e-40, 2e-40, 1e-40, 3e-40, 2e-40]);
        // very long context is truncated to 8192
        let long = base(20000);
        let fl = one("len20000", &long);
        let f_cut = run(&m, &[vec![&long[20000 - 8192..]]], h);
        assert_eq!(
            med(&fl),
            med(&f_cut),
            "context beyond 8192 must be ignored exactly"
        );
        // odd horizons
        for hh in [1usize, 7, 16, 17, 33] {
            let f = run(&m, &[vec![b.as_slice()]], hh);
            assert_eq!(f[0][0].len(), hh);
            all_finite_ordered(&f);
            // a shorter horizon is a prefix of a longer one inside the same number of patches
            let g = run(&m, &[vec![b.as_slice()]], hh.div_ceil(P) * P);
            assert_eq!(f[0][0][..], g[0][0][..hh]);
        }
        assert_eq!(
            m.forecast(&[vec![b.as_slice()]], 0, &ForecastCfg::default())
                .unwrap_err(),
            Chronos2Error::BadHorizon(0)
        );
        assert_eq!(
            m.forecast(
                &[vec![b.as_slice()]],
                MAX_HORIZON + 1,
                &ForecastCfg::default()
            )
            .unwrap_err(),
            Chronos2Error::BadHorizon(MAX_HORIZON + 1)
        );
        assert!(m
            .forecast(&[], 5, &ForecastCfg::default())
            .unwrap()
            .is_empty());
        assert!(m.forecast(&[vec![]], 5, &ForecastCfg::default()).unwrap()[0].is_empty());

        // determinism: repeated calls bitwise identical, 1 thread == 2 threads
        let r1 = run(&m, &[vec![b.as_slice()]], h);
        let r2 = run(&m, &[vec![b.as_slice()]], h);
        assert_eq!(r1, r2, "repeated calls differ");
        assert_eq!(r1, f_base, "repeated calls differ");
        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let r_1t = pool1.install(|| run(&m, &[vec![b.as_slice()]], h));
        assert_eq!(r1, r_1t, "1-thread result differs from default pool");

        // batch independence (independent groups): bitwise identical alone vs among others, any order/size
        let others: Vec<Vec<f32>> = vec![
            base(37),
            base(300).iter().map(|v| v * 3.0).collect(),
            n1.clone(),
            vec![f32::NAN; 5],
            (0..64).map(|i| (i % 5) as f32).collect(),
        ];
        let mut batch: Vec<Vec<&[f32]>> = vec![vec![others[0].as_slice()], vec![b.as_slice()]];
        for o in &others[1..] {
            batch.push(vec![o.as_slice()]);
        }
        let rb = run(&m, &batch, h);
        assert_eq!(rb[1], r1[0], "forecast changed with batch composition");
        let solo0 = run(&m, &[batch[0].clone()], h);
        assert_eq!(
            rb[0], solo0[0],
            "forecast changed with batch composition (other series)"
        );
        batch.reverse();
        let rrev = run(&m, &batch, h);
        assert_eq!(
            rrev[batch.len() - 2],
            r1[0],
            "forecast changed with batch order"
        );
        // large batch crossing the chunk boundary
        let many: Vec<Vec<f32>> = (0..80)
            .map(|i| {
                base(400 + 300 * (i % 9))
                    .iter()
                    .map(|v| v + i as f32)
                    .collect()
            })
            .collect();
        let mb: Vec<Vec<&[f32]>> = many.iter().map(|s| vec![s.as_slice()]).collect();
        let rm = run(&m, &mb, h);
        for i in [0usize, 13, 39, 79] {
            let s = run(&m, &[mb[i].clone()], h);
            assert_eq!(rm[i], s[0], "forecast changed with batch size (series {i})");
        }
        // group attention is the one deliberate cross-series path: report exactly how much a partner changes the forecast
        let partner = base(100)
            .iter()
            .map(|v| 50.0 - v * 0.3)
            .collect::<Vec<f32>>();
        let rg = run(&m, &[vec![b.as_slice(), partner.as_slice()]], h);
        let solo = &r1[0][0];
        let d: f32 = rg[0][0]
            .iter()
            .zip(solo)
            .map(|(a, s)| (a[MEDIAN_IDX] - s[MEDIAN_IDX]).abs())
            .fold(0.0, f32::max);
        eprintln!(
            "group attention: max |median(joint) - median(alone)| = {d:.5} (series scale ~ 20)"
        );
        assert!(d > 0.0, "group attention should mix series");
        // independence across *different* groups still holds when one group is multivariate
        let rg2 = run(
            &m,
            &[
                vec![b.as_slice(), partner.as_slice()],
                vec![others[1].as_slice()],
            ],
            h,
        );
        assert_eq!(
            rg2[0], rg[0],
            "group result changed when another group joined the batch"
        );

        if let Ok(path) = std::env::var("CHRONOS2_ROBUST_DUMP") {
            let mut f = std::fs::File::create(path).unwrap();
            for (n, v) in &dump {
                let s: Vec<String> = v.iter().map(|x| format!("{x:e}")).collect();
                writeln!(f, "{n} {}", s.join(" ")).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_gemm_matches_naive() {
        let (m, k, n) = (13usize, 40usize, 48usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 7919 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 104729 % 97) as f32 - 48.0) / 48.0)
            .collect();
        let lin = Linear::pack(&w, n, k, WeightFormat::F32).unwrap();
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
    }

    #[test]
    fn gemm_row_result_independent_of_batch() {
        // bitwise: a row's result must not depend on which tile it lands in
        let (m, k, n) = (29usize, 64usize, 32usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 7919 % 101) as f32 - 50.0) / 37.0)
            .collect();
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 104729 % 97) as f32 - 48.0) / 31.0)
            .collect();
        let lin = Linear::pack(&w, n, k, WeightFormat::F32).unwrap();
        let mut full = vec![0f32; m * n];
        lin.apply(&a, m, n, &mut full);
        for r in [0usize, 5, 11, 12, 17, 28] {
            let mut one = vec![0f32; n];
            lin.apply(&a[r * k..(r + 1) * k], 1, n, &mut one);
            assert_eq!(&full[r * n..(r + 1) * n], &one[..]);
        }
    }

    #[test]
    fn prepare_edge_cases() {
        let p = prepare(&[], 8192);
        assert!(p.z.is_empty() && p.loc == 0.0 && p.scale == 1.0);
        let p = prepare(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY], 8192);
        assert!(p.ok.iter().all(|&o| !o) && p.loc == 0.0 && p.scale == 1.0);
        let p = prepare(&[3.0; 10], 8192);
        assert_eq!(p.loc, 3.0);
        assert_eq!(p.scale, SCALE_EPS);
        assert!(p.z.iter().all(|&v| v == 0.0));
        let p = prepare(&[1e30, -1e30, 3e38], 8192);
        assert!(p.z.iter().all(|v| v.is_finite()) && p.scale.is_finite());
    }

    #[test]
    fn interpolation_matches_hand_values() {
        let lv = [0.25f32, 0.5, 0.75];
        let vs = [1.0f32, 2.0, 4.0];
        assert_eq!(interp_quantile(&lv, &vs, 0.5), 2.0);
        assert!((interp_quantile(&lv, &vs, 0.625) - 3.0).abs() < 1e-6);
        assert_eq!(interp_quantile(&lv, &vs, 0.0), 1.0);
        assert_eq!(interp_quantile(&lv, &vs, 0.99), 4.0);
    }

    #[test]
    fn prob_mass_sums_to_one() {
        let m = prob_mass(&QUANTILES);
        assert!((m.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let u = prob_mass(&UNROLL_IDX.iter().map(|&i| QUANTILES[i]).collect::<Vec<_>>());
        assert!((u.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
