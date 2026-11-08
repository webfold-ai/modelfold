//! `tirex` — NX-AI's **TiRex (35M)** zero-shot forecaster, forward pass written natively in Rust and loaded from the
//! real `NX-AI/TiRex` weights (converted once from the PyTorch-Lightning checkpoint to safetensors). No torch, no ONNX,
//! no `unsafe`, no panics on any input.
//!
//! Everything here is a port of what the reference code does (`tirex-ts` 1.4.2: `models/tirex.py`,
//! `models/patcher.py`, `models/slstm/{block,layer,cell}.py`, `api_adapter/forecast.py`), not a re-derivation:
//!
//! * **Scaler / patching**: the context is cropped to the last `train_ctx_len = 2048` points and front-padded with `NaN`
//!   to exactly 2048; `loc = nanmean`, `scale = sqrt(nanmean((x-loc)^2))` (`scale == 0` becomes `|loc| + 1e-5`,
//!   all-`NaN` becomes `loc = 0, scale = 1`); the scaled series is cut into 64 patches of 32. Each token is the 32 scaled
//!   values (`NaN` -> 0) concatenated with the 32 observed-flags.
//! * **Input embedding**: `ResidualBlock(64 -> 2048 -> 512)`: `out(relu(hidden(x))) + residual(x)`, with biases.
//! * **12 sLSTM blocks**: `x = x + slstm_layer(rms(x))`; `x = x + ffn(rms(x))` (SwiGLU, `up = 1408`).
//!   `rms` multiplies by the weight directly (not `1 + w`), `eps = 1e-6`. The layer is four head-wise linear maps
//!   (`4 heads x 128 x 128`; the tensors named `fgate, igate, zgate, ogate` are used **positionally** as the cell's
//!   `i, f, z, o` pre-activations in that order, exactly like the reference), a recurrent kernel `[4 heads, 128, 4*128]`
//!   applied to the previous hidden state, and a bias. The cell uses exponential gating with the stabiliser state
//!   `m` (xLSTM paper eqs. 8-17, `fraw` clamped at 15, `logsigmoid`, `min(exp(.), 1)` gates, **the "first step" test
//!   `all(n == 0)` that replaces `max(i, f+m)` by `i`**), then a per-head group norm (`eps = 1e-5`, weight `1 + w`).
//! * **Head**: `out_norm` (RMS) then `ResidualBlock(512 -> 2048 -> 9*32)`; the 9 quantile rows of the **last** token are
//!   the next 32 steps, de-normalised with the window's `loc`/`scale`. The "mean" is the median (q0.5).
//! * **Multi-patch horizons**: a patch of `NaN` is appended to the context (the *prediction is not fed back*: TiRex was
//!   trained with contiguous patch masking), the window is re-cropped to 2048 and the model is re-run; this is the
//!   reference default. `rollout > 1` is the reference's `max_accelerated_rollout_steps`: that many `NaN` tokens are
//!   appended in a single pass and the last `rollout` outputs are read (much cheaper, slightly different numbers).
//!
//! # Precision
//!
//! The reference's pure-PyTorch cell (`sLSTMCell._impl_torch`) casts the gate inputs, the recurrent kernel and **every
//! state (`y, c, n, m`) to bfloat16 at every time step** (accumulation and the pointwise maths are fp32).
//! [`Prec::Bf16Ref`] reproduces exactly that rounding; [`Prec::F32`] keeps everything in fp32. Everything else is fp32
//! in both modes.
//!
//! # Exact shortcut (no approximation)
//!
//! The model is causal and its only memory is the 12 recurrent states. Leading all-`NaN` patches all feed the *same*
//! token (`value 0, mask 0`) from the zero state, so the state after `p` leading pad tokens is a data-independent
//! function of `p`. It is computed once at load ([`Tirex::load`]) and later series start from it, so a 72-point hospital
//! series runs 3 tokens instead of 64. The test in `tirex_parity` checks the shortcut against the unshortened pass.
//!
//! # Determinism and batch independence
//!
//! Every output element of the GEMM is accumulated sequentially over `k` independently of the other rows, and each
//! series is processed in its own lane, so results are bitwise independent of batch composition, thread count and
//! series order. No fast-math: Rust never reassociates float operations; `fma` is used only where the build enables it.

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
#![forbid(unsafe_code)]

use crate::data::safetensors::Checkpoint;
use rayon::prelude::*;

/// Input and output patch length.
pub const P: usize = 32;
/// Number of quantile channels (0.1 .. 0.9).
pub const NQ: usize = 9;
/// Model width.
pub const D: usize = 512;
/// sLSTM heads.
pub const NH: usize = 4;
/// Head width.
pub const DH: usize = D / NH;
/// sLSTM blocks.
pub const NB: usize = 12;
/// SwiGLU hidden width.
pub const FF: usize = 1408;
/// Hidden width of the two residual MLPs.
pub const HFF: usize = 2048;
/// Training context length (the window the model always sees).
pub const CTX: usize = 2048;
/// Tokens in a full window.
pub const NT: usize = CTX / P;
/// Index of the median among the quantile channels.
pub const MEDIAN: usize = 4;
/// Largest horizon [`Tirex::forecast`] accepts.
pub const MAX_HORIZON: usize = 1 << 16;
/// Most tokens a single pass may carry (`NT` plus the accelerated-rollout pads).
const MAX_TOKENS: usize = NT + MAX_HORIZON / P;
const STATE: usize = 4 * D;
/// Most series processed in lock-step by one worker.
const GROUP: usize = 16;

/// Output-column panel width of the packed GEMM.
const NR: usize = 16;
/// Rows of the register tile.
#[cfg(target_feature = "avx512f")]
const MR: usize = 12;
#[cfg(not(target_feature = "avx512f"))]
const MR: usize = 6;
/// Rows handled per GEMM call (stack scratch size).
const MAXM: usize = 16;

/// Errors from loading the model or asking for an unsupported forecast.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TirexError {
    /// A tensor is missing or has the wrong shape.
    Load(String),
    /// `horizon` exceeds [`MAX_HORIZON`].
    HorizonTooLarge(usize),
}

impl std::fmt::Display for TirexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(s) => write!(f, "tirex load: {s}"),
            Self::HorizonTooLarge(h) => write!(f, "tirex: horizon {h} exceeds {MAX_HORIZON}"),
        }
    }
}

impl std::error::Error for TirexError {}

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

// ---------------------------------------------------------------------------------------------------------------
// Small pure scalar kernels (the ones a later integer-arithmetic pass has to replace).
// ---------------------------------------------------------------------------------------------------------------

/// `exp(x)` for f32 to about 1 ulp, branch-free so loops over it auto-vectorise (std's `exp` is a scalar libm call).
///
/// Cody-Waite reduction `x = k ln2 + r`, `|r| <= ln2/2`, degree-7 Taylor polynomial, scaling by `2^k` through the
/// exponent bits. The argument is clamped to `[-87, 88]`, so the result is always finite and positive
/// (`exp(-87) = 1.6e-38`, i.e. underflow flushes to a tiny normal, never to a denormal or zero).
#[inline(always)]
pub fn exp_f32(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    // adding and subtracting 1.5 * 2^23 rounds to nearest even without a rounding instruction
    const MAGIC: f32 = 12_582_912.0;
    let x = x.clamp(-87.0, 88.0);
    let k = (x * LOG2E + MAGIC) - MAGIC;
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut p = 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    let scale = f32::from_bits(((k as i32 + 127) as u32) << 23);
    p * scale
}

/// `log(1 + y)` for `y` in `[0, 1]` to about 1e-7 absolute: `2 atanh(s)` with `s = y / (2 + y) <= 1/3`.
#[inline(always)]
fn ln1p_unit(y: f32) -> f32 {
    let s = y / (2.0 + y);
    let s2 = s * s;
    let mut p = 1.0 / 15.0;
    p = p * s2 + 1.0 / 13.0;
    p = p * s2 + 1.0 / 11.0;
    p = p * s2 + 1.0 / 9.0;
    p = p * s2 + 1.0 / 7.0;
    p = p * s2 + 1.0 / 5.0;
    p = p * s2 + 1.0 / 3.0;
    p = p * s2 + 1.0;
    2.0 * s * p
}

/// `silu(x) = x * sigmoid(x)`.
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp_f32(-x))
}

/// `sigmoid(x)`.
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp_f32(-x))
}

/// `tanh(x) = sign(x) (1 - e) / (1 + e)` with `e = exp(-2|x|)`.
#[inline(always)]
pub fn tanh_f32(x: f32) -> f32 {
    let e = exp_f32(-2.0 * x.abs());
    ((1.0 - e) / (1.0 + e)).copysign(x)
}

/// `log(sigmoid(x))`, the form PyTorch's `F.logsigmoid` evaluates: `min(x, 0) - log1p(exp(-|x|))`.
#[inline(always)]
pub fn logsigmoid(x: f32) -> f32 {
    x.min(0.0) - ln1p_unit(exp_f32(-x.abs()))
}

/// Round to the nearest bfloat16 (ties to even) and widen back to f32. NaN stays NaN.
#[inline(always)]
pub fn bf(x: f32) -> f32 {
    let b = x.to_bits();
    let r = f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000);
    if x.is_nan() {
        x
    } else {
        r
    }
}

/// f32 -> bfloat16 bits, round to nearest even.
#[inline(always)]
pub fn to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    let r = 0x7fff + ((b >> 16) & 1);
    (b.wrapping_add(r) >> 16) as u16
}

/// One sLSTM cell update for one hidden unit (reference `slstm_forward_pointwise`).
///
/// `raw = [i, f, z, o]` pre-activations, `st = [c, n, m]` previous state, `first` is the reference's
/// `all(n == 0)` test. Returns `(h, c, n, m)`.
#[inline(always)]
pub fn cell_step(raw: [f32; 4], c: f32, n: f32, m: f32, first: bool) -> (f32, f32, f32, f32) {
    let [iraw, fraw, zraw, oraw] = raw;
    let logfplusm = m + logsigmoid(fraw.min(15.0));
    let mnew = if first { iraw } else { iraw.max(logfplusm) };
    let ogate = sigmoid(oraw);
    let igate = exp_f32(iraw - mnew).min(1.0);
    let fgate = exp_f32(logfplusm - mnew).min(1.0);
    let zgate = tanh_f32(zraw);
    let cnew = fgate * c + igate * zgate;
    let nnew = fgate * n + igate;
    let hnew = ogate * cnew / nnew;
    (hnew, cnew, nnew, mnew)
}

/// [`cell_step`] over one token's 512 hidden units. `w`, `r`, `bias` are `[4][512]` (`Wx`, `Ry`, bias, gate order
/// `i f z o`), `st` is `[y | c | n | m]`, updated in place; `h_out` receives the new hidden state. `BF` rounds every
/// state to bfloat16 ([`Prec::Bf16Ref`]).
fn cell_row<const BF: bool>(
    w: &[f32],
    r: &[f32],
    bias: &[f32],
    st: &mut [f32],
    first: bool,
    h_out: &mut [f32],
) {
    let (y, rest) = st.split_at_mut(D);
    let (c, rest) = rest.split_at_mut(D);
    let (n, m) = rest.split_at_mut(D);
    let rd = |x: f32| if BF { bf(x) } else { x };
    for e in 0..D {
        let raw = [
            (w[e] + r[e]) + bias[e],
            (w[D + e] + r[D + e]) + bias[D + e],
            (w[2 * D + e] + r[2 * D + e]) + bias[2 * D + e],
            (w[3 * D + e] + r[3 * D + e]) + bias[3 * D + e],
        ];
        let (h_, c_, n_, m_) = cell_step(raw, c[e], n[e], m[e], first);
        let h_ = rd(h_);
        y[e] = h_;
        c[e] = rd(c_);
        n[e] = rd(n_);
        m[e] = rd(m_);
        h_out[e] = h_;
    }
}

/// `x * rsqrt(mean(x^2) + eps) * w`, in place over one row.
#[inline]
fn rms_row(x: &mut [f32], w: &[f32], eps: f32) {
    let mut s = 0f32;
    for v in x.iter() {
        s = fma(*v, *v, s);
    }
    let r = 1.0 / (s / x.len() as f32 + eps).sqrt();
    for (v, sc) in x.iter_mut().zip(w) {
        *v = *v * r * sc;
    }
}

/// Weight storage format of the large matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    /// IEEE fp32.
    F32,
    /// bfloat16 weights widened to fp32 in the kernel.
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

/// Recurrence precision (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prec {
    /// Round gate inputs, recurrent kernel and every state to bfloat16 each step, as the reference's torch cell does.
    Bf16Ref,
    /// Everything fp32.
    F32,
}

impl Prec {
    /// Parse `bf16ref | f32`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "bf16ref" | "bf16" | "ref" => Some(Self::Bf16Ref),
            "f32" | "fp32" => Some(Self::F32),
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

enum Wts {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
    I8(Vec<i8>, Vec<f32>),
}

/// `y = x W^T` for an `[out, in]` weight (no bias), stored as 16-column panels (`[k][16]`).
pub struct Linear {
    /// Output features.
    pub n_out: usize,
    /// Input features.
    pub n_in: usize,
    w: Wts,
}

impl Linear {
    /// Pack a row-major `[n_out, n_in]` weight. `n_out` must be a multiple of 16.
    pub fn pack(
        w: &[f32],
        n_out: usize,
        n_in: usize,
        fmt: WeightFormat,
    ) -> Result<Self, TirexError> {
        if w.len() != n_out * n_in || n_out % NR != 0 {
            return Err(TirexError::Load(format!(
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

    /// Bytes of resident weight storage.
    pub fn bytes(&self) -> usize {
        match &self.w {
            Wts::F32(v) => v.len() * 4,
            Wts::Bf16(v) => v.len() * 2,
            Wts::I8(v, s) => v.len() + s.len() * 4,
        }
    }

    /// `out[m x ncols] = a[m x n_in] . W[..ncols]^T`, single-threaded. Only the first `ncols` outputs are computed
    /// (`ncols` is rounded down to a multiple of 16 and clamped to `n_out`).
    pub fn apply(&self, a: &[f32], m: usize, ncols: usize, out: &mut [f32]) {
        let k = self.n_in;
        let ncols = (ncols.min(self.n_out) / NR) * NR;
        if m == 0 || ncols == 0 || a.len() < m * k || out.len() < m * ncols {
            return;
        }
        let np = ncols / NR;
        let mut panel = [0f32; MAXM * NR];
        let mut r0 = 0;
        while r0 < m {
            let rows = (m - r0).min(MAXM);
            let asub = &a[r0 * k..(r0 + rows) * k];
            for p in 0..np {
                let c = &mut panel[..rows * NR];
                match &self.w {
                    Wts::F32(w) => gemm_panel(asub, rows, k, &w[p * k * NR..(p + 1) * k * NR], c),
                    Wts::Bf16(w) => gemm_panel(asub, rows, k, &w[p * k * NR..(p + 1) * k * NR], c),
                    Wts::I8(w, s) => {
                        gemm_panel(asub, rows, k, &w[p * k * NR..(p + 1) * k * NR], c);
                        let sc = &s[p * NR..(p + 1) * NR];
                        for row in c.chunks_exact_mut(NR) {
                            for j in 0..NR {
                                row[j] *= sc[j];
                            }
                        }
                    }
                }
                for r in 0..rows {
                    out[(r0 + r) * ncols + p * NR..(r0 + r) * ncols + (p + 1) * NR]
                        .copy_from_slice(&panel[r * NR..(r + 1) * NR]);
                }
            }
            r0 += rows;
        }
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

/// One 16-column weight panel against `m` rows of `a`; `out` is `[m][16]`.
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

/// `out(relu(hidden(x))) + residual(x)` with biases.
struct ResBlock {
    hid: Linear,
    out: Linear,
    res: Linear,
    bh: Vec<f32>,
    bo: Vec<f32>,
    br: Vec<f32>,
}

impl ResBlock {
    fn apply(&self, x: &[f32], m: usize) -> Vec<f32> {
        let hn = self.hid.n_out;
        let no = self.out.n_out;
        let mut h = vec![0f32; m * hn];
        self.hid.apply(x, m, hn, &mut h);
        for row in h.chunks_mut(hn) {
            for (v, b) in row.iter_mut().zip(&self.bh) {
                *v = (*v + b).max(0.0);
            }
        }
        let mut y = vec![0f32; m * no];
        let mut r = vec![0f32; m * no];
        self.out.apply(&h, m, no, &mut y);
        self.res.apply(x, m, no, &mut r);
        for (yr, rr) in y.chunks_mut(no).zip(r.chunks(no)) {
            for i in 0..no {
                yr[i] = (yr[i] + self.bo[i]) + (rr[i] + self.br[i]);
            }
        }
        y
    }

    fn bytes(&self) -> usize {
        self.hid.bytes() + self.out.bytes() + self.res.bytes()
    }
}

struct Layer {
    norm_slstm: Vec<f32>,
    /// Per head: `[4*128 out (gate*128 + o), 128 in]`.
    gate: Vec<Linear>,
    /// Per head: `[4*128 out (gate*128 + o), 128 in (k)]`, `w[c*128 + k] = R[h][k][c]`.
    rec: Vec<Linear>,
    /// Bias in `[gate][head][dim]` layout.
    bias: Vec<f32>,
    /// `1 + group_norm.weight`.
    gn: Vec<f32>,
    norm_ffn: Vec<f32>,
    up_gate: Linear,
    up: Linear,
    down: Linear,
}

/// One scaled and patched window: the tokens that remain after the leading pad tokens covered by the pad cache.
struct Win {
    /// `[t][64]`: 32 scaled values (NaN -> 0) then 32 observed flags.
    toks: Vec<f32>,
    /// Leading pad tokens skipped (their effect is the cached state).
    p: usize,
    loc: f32,
    scale: f32,
}

impl Win {
    fn len(&self) -> usize {
        self.toks.len() / (2 * P)
    }
}

/// `(loc, scale)` of the observed values, exactly the reference's `StandardScaler.get_loc_scale` but accumulated in f64.
fn loc_scale(v: &[f32]) -> (f32, f32) {
    let (mut n, mut s) = (0f64, 0f64);
    for &x in v {
        if x.is_finite() {
            n += 1.0;
            s += f64::from(x);
        }
    }
    if n == 0.0 {
        return (0.0, 1.0);
    }
    let mu = s / n;
    let mut ss = 0f64;
    for &x in v {
        if x.is_finite() {
            let d = f64::from(x) - mu;
            ss += d * d;
        }
    }
    let loc = mu as f32;
    let mut sc = (ss / n).sqrt() as f32;
    if sc.is_nan() {
        sc = 0.0;
    }
    if sc > f32::MAX {
        sc = f32::MAX;
    }
    if sc == 0.0 {
        sc = loc.abs() + 1e-5;
    }
    (loc, sc)
}

/// Build the window the model sees for `seq` (any length, `NaN`/inf = missing): last [`CTX`] points, front-padded with
/// `NaN`, then `extra_tokens` all-`NaN` tokens appended (accelerated rollout). `n_out` tokens must be computed, so at
/// most `total - n_out` leading pad tokens (and at most `NT - 1`) are skipped. `skip = false` disables the shortcut.
fn build_window(seq: &[f32], extra_tokens: usize, n_out: usize, skip: bool) -> Win {
    let tail = if seq.len() > CTX {
        &seq[seq.len() - CTX..]
    } else {
        seq
    };
    let pad = CTX - tail.len();
    let (loc, scale) = loc_scale(tail);
    let total = NT + extra_tokens;
    let val = |j: usize| -> Option<f32> {
        if j < pad || j - pad >= tail.len() {
            return None;
        }
        let x = tail[j - pad];
        x.is_finite().then_some(x)
    };
    let mut p = 0;
    if skip {
        while p < NT - 1 && p + n_out < total && (p * P..(p + 1) * P).all(|j| val(j).is_none()) {
            p += 1;
        }
    }
    let mut toks = vec![0f32; (total - p) * 2 * P];
    for ti in p..total {
        let base = (ti - p) * 2 * P;
        for j in 0..P {
            if let Some(x) = val(ti * P + j) {
                let z = ((f64::from(x) - f64::from(loc)) / f64::from(scale)) as f32;
                toks[base + j] = z;
                toks[base + P + j] = 1.0;
            }
        }
    }
    Win {
        toks,
        p,
        loc,
        scale,
    }
}

/// Intermediate tensors of a full (unshortened) pass, for parity checks. All are `[tokens][width]`.
pub struct Trace {
    /// Input embedding `[T][512]`.
    pub embed: Vec<f32>,
    /// Output of each of the 12 blocks `[T][512]`.
    pub layers: Vec<Vec<f32>>,
    /// Head output for every token `[T][288]` (`q * 32 + j`).
    pub head: Vec<f32>,
}

/// Forecast options.
#[derive(Clone, Debug)]
pub struct ForecastCfg {
    /// Patches predicted per pass (`max_accelerated_rollout_steps`); 1 is the reference default.
    pub rollout: usize,
    /// Use the pad-state cache (exact; `false` only for verification).
    pub pad_cache: bool,
}

impl Default for ForecastCfg {
    fn default() -> Self {
        Self {
            rollout: 1,
            pad_cache: true,
        }
    }
}

/// The loaded TiRex model.
pub struct Tirex {
    embed: ResBlock,
    layers: Vec<Layer>,
    out_norm: Vec<f32>,
    head: ResBlock,
    fmt: WeightFormat,
    prec: Prec,
    /// `[p][layer]` -> state `[y | c | n | m]` after `p` leading pad tokens, `p in 0..NT`.
    pad: Vec<Vec<Vec<f32>>>,
}

fn take(ck: &Checkpoint, name: &str, shape: &[usize]) -> Result<Vec<f32>, TirexError> {
    let t = ck
        .tensor(name)
        .map_err(|e| TirexError::Load(format!("{name}: {e}")))?;
    if t.shape != shape {
        return Err(TirexError::Load(format!(
            "{name}: shape {:?}, expected {shape:?}",
            t.shape
        )));
    }
    Ok(t.values)
}

fn load_lin(
    ck: &Checkpoint,
    name: &str,
    n_out: usize,
    n_in: usize,
    fmt: WeightFormat,
) -> Result<Linear, TirexError> {
    Linear::pack(&take(ck, name, &[n_out, n_in])?, n_out, n_in, fmt)
}

fn load_res(
    ck: &Checkpoint,
    name: &str,
    n_in: usize,
    n_out: usize,
    fmt: WeightFormat,
) -> Result<ResBlock, TirexError> {
    Ok(ResBlock {
        hid: load_lin(ck, &format!("{name}.hidden_layer.weight"), HFF, n_in, fmt)?,
        out: load_lin(ck, &format!("{name}.output_layer.weight"), n_out, HFF, fmt)?,
        res: load_lin(
            ck,
            &format!("{name}.residual_layer.weight"),
            n_out,
            n_in,
            fmt,
        )?,
        bh: take(ck, &format!("{name}.hidden_layer.bias"), &[HFF])?,
        bo: take(ck, &format!("{name}.output_layer.bias"), &[n_out])?,
        br: take(ck, &format!("{name}.residual_layer.bias"), &[n_out])?,
    })
}

impl Tirex {
    /// Load the safetensors checkpoint (file or directory) and build the pad-state cache.
    pub fn load(path: &str, fmt: WeightFormat, prec: Prec) -> Result<Self, TirexError> {
        let ck =
            Checkpoint::open(path).map_err(|e| TirexError::Load(format!("open {path}: {e}")))?;
        // The reference casts the recurrent kernel to bf16, so in Bf16Ref mode it is stored as bf16 whatever `fmt` is.
        let rfmt = if prec == Prec::Bf16Ref {
            WeightFormat::Bf16
        } else {
            fmt
        };
        let mut layers = Vec::with_capacity(NB);
        for i in 0..NB {
            let p = format!("blocks.{i}");
            let sl = format!("{p}.slstm_layer");
            let gates: Vec<Vec<f32>> = ["fgate", "igate", "zgate", "ogate"]
                .iter()
                .map(|g| take(&ck, &format!("{sl}.{g}.weight"), &[NH, DH, DH]))
                .collect::<Result<_, _>>()?;
            let r = take(
                &ck,
                &format!("{sl}.slstm_cell._recurrent_kernel_"),
                &[NH, DH, 4 * DH],
            )?;
            let b = take(&ck, &format!("{sl}.slstm_cell._bias_"), &[NH * 4 * DH])?;
            let gnw = take(&ck, &format!("{sl}.group_norm.weight"), &[D])?;
            let mut gate = Vec::with_capacity(NH);
            let mut rec = Vec::with_capacity(NH);
            for h in 0..NH {
                let mut w = vec![0f32; 4 * DH * DH];
                for g in 0..4 {
                    for o in 0..DH {
                        for d in 0..DH {
                            w[(g * DH + o) * DH + d] = gates[g][(h * DH + o) * DH + d];
                        }
                    }
                }
                gate.push(Linear::pack(&w, 4 * DH, DH, fmt)?);
                let mut wr = vec![0f32; 4 * DH * DH];
                for c in 0..4 * DH {
                    for k in 0..DH {
                        wr[c * DH + k] = r[(h * DH + k) * 4 * DH + c];
                    }
                }
                rec.push(Linear::pack(&wr, 4 * DH, DH, rfmt)?);
            }
            let mut bias = vec![0f32; 4 * D];
            for h in 0..NH {
                for g in 0..4 {
                    for d in 0..DH {
                        bias[g * D + h * DH + d] = b[h * 4 * DH + g * DH + d];
                    }
                }
            }
            layers.push(Layer {
                norm_slstm: take(&ck, &format!("{p}.norm_slstm.weight"), &[D])?,
                gate,
                rec,
                bias,
                gn: gnw.iter().map(|w| 1.0 + w).collect(),
                norm_ffn: take(&ck, &format!("{p}.norm_ffn.weight"), &[D])?,
                up_gate: load_lin(&ck, &format!("{p}.ffn.proj_up_gate.weight"), FF, D, fmt)?,
                up: load_lin(&ck, &format!("{p}.ffn.proj_up.weight"), FF, D, fmt)?,
                down: load_lin(&ck, &format!("{p}.ffn.proj_down.weight"), D, FF, fmt)?,
            });
        }
        let mut m = Self {
            embed: load_res(&ck, "input_patch_embedding", 2 * P, D, fmt)?,
            layers,
            out_norm: take(&ck, "out_norm.weight", &[D])?,
            head: load_res(&ck, "output_patch_embedding", D, NQ * P, fmt)?,
            fmt,
            prec,
            pad: Vec::new(),
        };
        m.pad = m.build_pad_cache();
        Ok(m)
    }

    /// Resident bytes of all weight matrices.
    pub fn weight_bytes(&self) -> usize {
        self.embed.bytes()
            + self.head.bytes()
            + self
                .layers
                .iter()
                .map(|l| {
                    l.gate
                        .iter()
                        .chain(&l.rec)
                        .map(Linear::bytes)
                        .sum::<usize>()
                        + l.up_gate.bytes()
                        + l.up.bytes()
                        + l.down.bytes()
                })
                .sum::<usize>()
    }

    /// The weight format this model was loaded with.
    pub fn format(&self) -> WeightFormat {
        self.fmt
    }

    /// The recurrence precision this model was loaded with.
    pub fn prec(&self) -> Prec {
        self.prec
    }

    #[inline(always)]
    fn rnd(&self, x: f32) -> f32 {
        if self.prec == Prec::Bf16Ref {
            bf(x)
        } else {
            x
        }
    }

    /// One sLSTM block over `lens.len()` independent series whose rows are stacked in `x` (`offs` = first row of each).
    /// `st[i]` is series `i`'s state `[y|c|n|m]`, updated in place. `snap`, if given (single series), receives the state
    /// after every token.
    fn layer_fwd(
        &self,
        l: usize,
        x: &mut [f32],
        lens: &[usize],
        offs: &[usize],
        st: &mut [Vec<f32>],
        mut snap: Option<&mut Vec<Vec<f32>>>,
    ) {
        let ly = &self.layers[l];
        let n: usize = lens.iter().sum();
        // pre-norm
        let mut xn = x.to_vec();
        for row in xn.chunks_mut(D) {
            rms_row(row, &ly.norm_slstm, 1e-6);
        }
        // gate pre-activations: wx[row][gate*512 + head*128 + o]
        let mut wx = vec![0f32; n * 4 * D];
        {
            let mut xh = vec![0f32; n * DH];
            let mut oh = vec![0f32; n * 4 * DH];
            for h in 0..NH {
                for r in 0..n {
                    xh[r * DH..(r + 1) * DH]
                        .copy_from_slice(&xn[r * D + h * DH..r * D + (h + 1) * DH]);
                }
                ly.gate[h].apply(&xh, n, 4 * DH, &mut oh);
                for r in 0..n {
                    for g in 0..4 {
                        for o in 0..DH {
                            wx[r * 4 * D + g * D + h * DH + o] =
                                self.rnd(oh[r * 4 * DH + g * DH + o]);
                        }
                    }
                }
            }
        }
        // recurrence
        let tmax = lens.iter().copied().max().unwrap_or(0);
        let ns = lens.len();
        let mut hbuf = vec![0f32; n * D];
        let mut hin = vec![0f32; ns * DH];
        let mut ry_h = vec![0f32; ns * 4 * DH];
        let mut ry = vec![0f32; ns * 4 * D];
        let mut act: Vec<usize> = Vec::with_capacity(ns);
        for t in 0..tmax {
            act.clear();
            act.extend((0..ns).filter(|&i| lens[i] > t));
            let a = act.len();
            for h in 0..NH {
                for (ai, &i) in act.iter().enumerate() {
                    hin[ai * DH..(ai + 1) * DH].copy_from_slice(&st[i][h * DH..(h + 1) * DH]);
                }
                ly.rec[h].apply(&hin[..a * DH], a, 4 * DH, &mut ry_h[..a * 4 * DH]);
                for ai in 0..a {
                    for g in 0..4 {
                        for o in 0..DH {
                            ry[ai * 4 * D + g * D + h * DH + o] =
                                self.rnd(ry_h[ai * 4 * DH + g * DH + o]);
                        }
                    }
                }
            }
            for (ai, &i) in act.iter().enumerate() {
                let row = offs[i] + t;
                let first = st[i][2 * D..3 * D].iter().all(|&v| v == 0.0);
                let w = &wx[row * 4 * D..(row + 1) * 4 * D];
                let r = &ry[ai * 4 * D..(ai + 1) * 4 * D];
                let h_out = &mut hbuf[row * D..(row + 1) * D];
                if self.prec == Prec::Bf16Ref {
                    cell_row::<true>(w, r, &ly.bias, &mut st[i], first, h_out);
                } else {
                    cell_row::<false>(w, r, &ly.bias, &mut st[i], first, h_out);
                }
            }
            if let Some(sn) = snap.as_deref_mut() {
                if let Some(&i) = act.first() {
                    sn.push(st[i].clone());
                }
            }
        }
        // per-head group norm (eps 1e-5, weight 1+w) and residual
        for r in 0..n {
            let hr = &hbuf[r * D..(r + 1) * D];
            for h in 0..NH {
                let g = &hr[h * DH..(h + 1) * DH];
                let mut mean = 0f32;
                for v in g {
                    mean += v;
                }
                mean /= DH as f32;
                let mut var = 0f32;
                for v in g {
                    var += (v - mean) * (v - mean);
                }
                var /= DH as f32;
                let rs = 1.0 / (var + 1e-5).sqrt();
                for d in 0..DH {
                    let e = h * DH + d;
                    x[r * D + e] += (g[d] - mean) * rs * ly.gn[e];
                }
            }
        }
        // feed-forward
        let mut xf = x.to_vec();
        for row in xf.chunks_mut(D) {
            rms_row(row, &ly.norm_ffn, 1e-6);
        }
        let mut ug = vec![0f32; n * FF];
        let mut u = vec![0f32; n * FF];
        ly.up_gate.apply(&xf, n, FF, &mut ug);
        ly.up.apply(&xf, n, FF, &mut u);
        for (a, b) in ug.iter_mut().zip(&u) {
            *a = silu(*a) * b;
        }
        let mut d = vec![0f32; n * D];
        ly.down.apply(&ug, n, D, &mut d);
        for (xv, dv) in x.iter_mut().zip(&d) {
            *xv += dv;
        }
    }

    /// Data-independent state after `p` leading pad tokens, `p in 0..NT`.
    fn build_pad_cache(&self) -> Vec<Vec<Vec<f32>>> {
        let toks = vec![0f32; NT * 2 * P];
        let mut x = self.embed.apply(&toks, NT);
        let mut cache: Vec<Vec<Vec<f32>>> = (0..NT).map(|_| vec![Vec::new(); NB]).collect();
        for l in 0..NB {
            cache[0][l] = vec![0f32; STATE];
            let mut st = vec![vec![0f32; STATE]];
            let mut snaps = Vec::with_capacity(NT);
            self.layer_fwd(l, &mut x, &[NT], &[0], &mut st, Some(&mut snaps));
            for p in 1..NT {
                cache[p][l] = snaps[p - 1].clone();
            }
        }
        cache
    }

    /// Run a group of windows (sorted by token count, descending) through the stack; returns for each window the head
    /// output (`[n_out][288]`, last `n_out` tokens). With `trace`, the single window must have `p == 0` and every
    /// token's tensors are recorded.
    fn run_group(
        &self,
        wins: &[&Win],
        n_out: usize,
        mut trace: Option<&mut Trace>,
    ) -> Vec<Vec<f32>> {
        let lens: Vec<usize> = wins.iter().map(|w| w.len()).collect();
        let mut offs = Vec::with_capacity(lens.len());
        let mut n = 0;
        for &l in &lens {
            offs.push(n);
            n += l;
        }
        let mut tok = Vec::with_capacity(n * 2 * P);
        for w in wins {
            tok.extend_from_slice(&w.toks);
        }
        let mut x = self.embed.apply(&tok, n);
        if let Some(t) = trace.as_deref_mut() {
            t.embed = x.clone();
        }
        for l in 0..NB {
            let mut st: Vec<Vec<f32>> = wins
                .iter()
                .map(|w| {
                    if w.p == 0 {
                        vec![0f32; STATE]
                    } else {
                        self.pad[w.p.min(NT - 1)][l].clone()
                    }
                })
                .collect();
            self.layer_fwd(l, &mut x, &lens, &offs, &mut st, None);
            if let Some(t) = trace.as_deref_mut() {
                t.layers.push(x.clone());
            }
        }
        let head_of = |rows: &[f32], m: usize| -> Vec<f32> {
            let mut h = rows.to_vec();
            for row in h.chunks_mut(D) {
                rms_row(row, &self.out_norm, 1e-6);
            }
            self.head.apply(&h, m)
        };
        if let Some(t) = trace.as_deref_mut() {
            t.head = head_of(&x, n);
        }
        let mut res = Vec::with_capacity(wins.len());
        for i in 0..wins.len() {
            let k = n_out.min(lens[i]);
            let rows = &x[(offs[i] + lens[i] - k) * D..(offs[i] + lens[i]) * D];
            res.push(head_of(rows, k));
        }
        res
    }

    /// Run the model on explicit tokens `[T][64]` (scaled values with NaN already replaced by 0, then the flags),
    /// without the pad shortcut, recording every stage. For parity tests.
    pub fn debug_forward_tokens(&self, tokens: &[f32]) -> Trace {
        let mut tr = Trace {
            embed: Vec::new(),
            layers: Vec::new(),
            head: Vec::new(),
        };
        let t = tokens.len() / (2 * P);
        let w = Win {
            toks: tokens[..t * 2 * P].to_vec(),
            p: 0,
            loc: 0.0,
            scale: 1.0,
        };
        if t > 0 {
            self.run_group(&[&w], 1, Some(&mut tr));
        }
        tr
    }

    /// Scaled, patched and masked tokens of the 2048-point window for `ctx`, as the model's tokenizer produces them
    /// (`[64][64]`), plus `(loc, scale)`.
    pub fn debug_tokens(ctx: &[f32]) -> (Vec<f32>, f32, f32) {
        let w = build_window(ctx, 0, 1, false);
        (w.toks, w.loc, w.scale)
    }

    /// Forecast `horizon` steps for each series. `inputs` may contain NaN / inf (treated as missing) and have any length
    /// (including 0). Returns `[series][horizon][9]` (q0.1 .. q0.9 in the original units; the median, index 4, is the
    /// point forecast). Every value is finite. Deterministic and independent of batch composition.
    pub fn forecast(
        &self,
        inputs: &[&[f32]],
        horizon: usize,
        cfg: &ForecastCfg,
    ) -> Result<Vec<Vec<[f32; NQ]>>, TirexError> {
        if horizon > MAX_HORIZON {
            return Err(TirexError::HorizonTooLarge(horizon));
        }
        let nser = inputs.len();
        let mut out: Vec<Vec<[f32; NQ]>> = vec![Vec::with_capacity(horizon); nser];
        if horizon == 0 || nser == 0 {
            return Ok(out);
        }
        let rollout = cfg.rollout.clamp(1, MAX_TOKENS - NT + 1);
        let tails: Vec<Vec<f32>> = inputs
            .iter()
            .map(|s| {
                let t = if s.len() > CTX {
                    &s[s.len() - CTX..]
                } else {
                    s
                };
                t.iter()
                    .map(|&v| if v.is_finite() { v } else { f32::NAN })
                    .collect()
            })
            .collect();
        let mut remaining = horizon.div_ceil(P);
        let mut done = 0usize;
        while remaining > 0 {
            let cnt = remaining.min(rollout);
            // reference: appended NaN patches for earlier passes; this pass adds `cnt - 1` NaN tokens
            let wins: Vec<Win> = tails
                .par_iter()
                .map(|t| {
                    let mut seq = Vec::with_capacity(t.len() + done * P);
                    seq.extend_from_slice(t);
                    seq.resize(t.len() + done * P, f32::NAN);
                    build_window(&seq, cnt - 1, cnt, cfg.pad_cache)
                })
                .collect();
            let outs = self.run_wins(&wins, cnt);
            for (i, (w, o)) in wins.iter().zip(&outs).enumerate() {
                let k = o.len() / (NQ * P);
                for tk in 0..k {
                    for j in 0..P {
                        let mut row = [0f32; NQ];
                        for q in 0..NQ {
                            let v = o[tk * NQ * P + q * P + j] * w.scale + w.loc;
                            row[q] = if v.is_finite() {
                                v
                            } else if v.is_nan() {
                                w.loc
                            } else {
                                f32::MAX.copysign(v)
                            };
                        }
                        out[i].push(row);
                    }
                }
            }
            done += cnt;
            remaining -= cnt;
        }
        for o in out.iter_mut() {
            o.truncate(horizon);
        }
        Ok(out)
    }

    /// Run all windows, grouped by length for lane batching and spread over the rayon pool.
    fn run_wins(&self, wins: &[Win], n_out: usize) -> Vec<Vec<f32>> {
        let mut order: Vec<usize> = (0..wins.len()).collect();
        order.sort_by(|&a, &b| wins[b].len().cmp(&wins[a].len()).then(a.cmp(&b)));
        let threads = rayon::current_num_threads().max(1);
        let g = wins.len().div_ceil(2 * threads).clamp(1, GROUP);
        let chunks: Vec<&[usize]> = order.chunks(g).collect();
        let results: Vec<Vec<Vec<f32>>> = chunks
            .par_iter()
            .map(|c| {
                let ws: Vec<&Win> = c.iter().map(|&i| &wins[i]).collect();
                self.run_group(&ws, n_out, None)
            })
            .collect();
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); wins.len()];
        for (c, r) in chunks.iter().zip(results) {
            for (&i, o) in c.iter().zip(r) {
                out[i] = o;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_kernels_match_std() {
        let mut worst = [0f64; 4];
        let mut i = -8700;
        while i <= 8800 {
            let x = i as f32 * 0.01;
            let rel = |a: f32, b: f64| {
                ((f64::from(a) - b).abs() / b.abs().max(1e-30)).min((f64::from(a) - b).abs() * 1e30)
            };
            worst[0] = worst[0].max(rel(exp_f32(x), f64::from(x).exp()));
            worst[1] = worst[1].max((f64::from(tanh_f32(x)) - f64::from(x).tanh()).abs());
            worst[2] =
                worst[2].max((f64::from(sigmoid(x)) - 1.0 / (1.0 + (-f64::from(x)).exp())).abs());
            let ls = -(1.0 + (-f64::from(x)).exp()).ln();
            worst[3] = worst[3].max((f64::from(logsigmoid(x)) - ls).abs() / ls.abs().max(1.0));
            i += 1;
        }
        println!(
            "exp rel {:e}  tanh abs {:e}  sigmoid abs {:e}  logsigmoid abs {:e}",
            worst[0], worst[1], worst[2], worst[3]
        );
        assert!(worst[0] < 3e-7 && worst[1] < 2e-7 && worst[2] < 1e-7 && worst[3] < 3e-7);
        assert!(exp_f32(f32::NAN).is_finite() || exp_f32(f32::NAN).is_nan());
        assert!(exp_f32(1e30).is_finite() && exp_f32(-1e30) > 0.0);
    }

    #[test]
    fn bf16_rounding() {
        assert_eq!(bf(1.0), 1.0);
        assert_eq!(bf(1.0 + 1.0 / 256.0), 1.0); // tie rounds to even (down)
        assert_eq!(bf(1.0 + 3.0 / 256.0), 1.0 + 4.0 / 256.0); // tie rounds to even (up)
        assert!(bf(f32::NAN).is_nan());
        assert_eq!(bf(f32::INFINITY), f32::INFINITY);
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
        let lin = Linear::pack(&w, n, k, WeightFormat::F32).unwrap();
        let mut out = vec![0f32; m * n];
        lin.apply(&a, m, n, &mut out);
        for r in 0..m {
            for c in 0..n {
                let e: f32 = (0..k).map(|i| a[r * k + i] * w[c * k + i]).sum();
                assert!((out[r * n + c] - e).abs() < 1e-4);
            }
        }
        // rows are independent of the batch they are computed in (bitwise)
        let mut one = vec![0f32; n];
        for r in 0..m {
            lin.apply(&a[r * k..(r + 1) * k], 1, n, &mut one);
            assert_eq!(&one[..], &out[r * n..(r + 1) * n]);
        }
    }

    #[test]
    fn first_step_cell_matches_closed_form() {
        // first step: m' = i, igate = 1, c = z, n = 1, h = o * tanh(z)
        let (h, c, n, m) = cell_step([0.3, -1.0, 0.7, 0.2], 0.0, 0.0, 0.0, true);
        assert_eq!(n, 1.0);
        assert_eq!(m, 0.3);
        assert!((c - 0.7f32.tanh()).abs() < 1e-7);
        assert!((h - sigmoid(0.2) * 0.7f32.tanh()).abs() < 1e-6);
    }

    #[test]
    fn scaler_edge_cases() {
        assert_eq!(loc_scale(&[f32::NAN, f32::NAN]), (0.0, 1.0));
        let (l, s) = loc_scale(&[5.0, 5.0, f32::NAN]);
        assert_eq!(l, 5.0);
        assert!((s - (5.0 + 1e-5)).abs() < 1e-6);
        let (l, s) = loc_scale(&[0.0, 0.0]);
        assert_eq!((l, s), (0.0, 1e-5));
    }
}
