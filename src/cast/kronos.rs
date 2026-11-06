//! `kronos` — **Kronos** (shiyu-coder/Kronos, MIT; K-line foundation model) inference written natively in Rust and
//! loaded from the real `NeoQuasar/Kronos-small` (24.7M) + `NeoQuasar/Kronos-Tokenizer-base` safetensors checkpoints.
//! No torch, no ONNX, no `unsafe`.
//!
//! This is a port of what the reference does (`model/kronos.py`, `model/module.py`), including its quirks, each
//! verified numerically against PyTorch fp32 (`bin/kronos_parity.rs`, `bin/kronos_regression.rs`):
//!
//! * **Predictor pre/post-processing** (`KronosPredictor.predict`): features are `open high low close volume amount`;
//!   per-column z-score with `np.mean` / `np.std` in **f32 with numpy's pairwise summation** (the reference's
//!   `df.values` is Fortran-ordered, so the column reductions are contiguous and pairwise), `(x - mean) / (std + 1e-5)`,
//!   clip `+-5`; the forecast is de-normalised with the same `mean`, `std + 1e-5`.
//! * **Tokenizer** (`KronosTokenizer`): `Linear(6, 256)`, `n_enc_layers - 1 = 3` pre-norm blocks (RMSNorm eps 1e-5,
//!   4-head **causal** attention with split-half RoPE, SwiGLU `w2(silu(w1 x) * w3 x)`, no final norm),
//!   `Linear(256, 20)`, then binary spherical quantisation: bit `i` is `z_i > 0` (`z == 0` -> 0), the first 10 dims form
//!   `s1` (dim 0 = least significant bit) and the last 10 dims form `s2`. Decoding maps the bits to
//!   `(2 bit - 1) / sqrt(20)`, `Linear(20, 256)`, 3 blocks, `Linear(256, 6)`. The unit-sphere normalisation does not
//!   change signs and is therefore not computed.
//! * **Transformer** (`Kronos`): `fusion_proj(cat(emb_s1 * sqrt(d), emb_s2 * sqrt(d)))` plus the five learned temporal
//!   embeddings (minute, hour, weekday, day, month), 8 blocks (8 heads x 64), final RMSNorm, `proj_s1`. The s2 head is
//!   the **dependency-aware layer**: 4-head cross-attention whose single query is `emb_s1[sampled s1]` and whose keys and
//!   values are the final-normed hidden states of the whole window, `RMSNorm(h_last + attn)`, then `proj_s2`.
//!   **Quirk reproduced, not fixed**: the reference applies RoPE inside that cross-attention with a cos/sin cache sized by
//!   the *query* length (1), so queries and keys are all rotated by position 0, i.e. not at all; this port therefore
//!   omits RoPE there (exact for finite values).
//! * **Autoregressive loop** (`auto_regressive_inference`): at step `i` the model sees the last `min(L + i, max_context)`
//!   tokens with RoPE positions counted **from the start of that window** and the temporal stamps of those bars; the final
//!   decode runs the tokenizer decoder over the last `min(L + H, max_context)` tokens and keeps the last `H` rows.
//!
//! # Exact shortcuts (no approximation)
//!
//! * While `L + i <= max_context` the window starts at token 0 and causal attention makes earlier rows independent of
//!   later tokens, so a **KV cache** (self-attention K/V per layer plus the cross-attention K/V of the final hidden states)
//!   is mathematically identical to the reference's full recompute and is used. Once the window slides, every row's context
//!   changes (and RoPE positions shift), so the window is recomputed in full exactly as the reference does.
//!   [`Cfg::kv_cache`]` = false` forces full recompute everywhere; `bin/kronos_parity` compares the two.
//! * The heads are evaluated at the last position only (all the reference reads).
//!
//! # Sampling
//!
//! Greedy (`top_k == 1`) is argmax with lowest-index tie-break (the reference keeps *all* tied maxima and then draws among
//! them with torch's RNG; exact ties never occurred in any checked window). Other settings (temperature, `top_k`, `top_p`,
//! `sample_count`) follow `sample_from_logits` / `top_k_top_p_filtering` (including "top_k wins over top_p") but draw from
//! a counter-based generator keyed by `(seed, item key, sample, step, stage)`, so they are deterministic and independent of
//! batch composition and thread count; torch's random stream itself is not reproducible.
//!
//! # Totality
//!
//! No `unsafe`, no `unwrap`/index panics on user data. Non-finite values and `|x| > 1e15` in the context are repaired by
//! carrying the last valid value of the column forward (leading ones take the first valid value, an all-invalid column
//! becomes 0) and counted in [`Forecast::repaired`]; the reference raises on NaN and produces NaN for inf. An empty
//! context, a ragged `x`, too few stamps or a horizon above [`MAX_HORIZON`] are `Err`; horizon 0 is an empty `Ok`. Contexts longer than
//! [`Cfg::max_encode`] (default 4096) are cut to their most recent rows *after* the normalisation statistics (the
//! tokenizer is causal, so earlier rows only serve as encoder context). Horizons beyond `max_context` (the reference can
//! neither return nor decode them) are decoded in blocks of `max_context` rows, each over the window ending at that block.

//! # Licence and attribution
//!
//! This module is an independent Rust re-implementation (written from the reference source, nothing copied) of the inference path of Kronos
//! (<https://github.com/shiyu-coder/Kronos>, `model/kronos.py` and `model/module.py`), which is MIT-licensed:
//! `Copyright (c) 2025 ShiYu`. The weights it loads (`NeoQuasar/Kronos-small`, `NeoQuasar/Kronos-Tokenizer-base`,
//! `NeoQuasar/Kronos-base`) are declared `license: mit` in their Hugging Face model cards. MIT requires that the copyright
//! notice and permission notice accompany copies or substantial portions: when this port is distributed, ship the Kronos
//! `LICENSE` text next to it (a copy is kept in `results/licence/Kronos_LICENSE_MIT`) and, for the weights, a notice naming
//! the `NeoQuasar` Hugging Face repositories at the revisions used here. The authors ask that research use cite
//! arXiv:2508.02739 (Shi et al., "Kronos: A Foundation Model for the Language of Financial Markets").
//! The tensor names and the arithmetic are the compatibility surface.

#![allow(clippy::needless_range_loop)]
// The polynomial exp kernel and the normalisation constants are written with the digits they were fitted and checked
// with; the negated float comparisons are deliberate NaN-rejecting guards (`!(t > 0.0)`).
#![allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::manual_is_multiple_of,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::useless_vec
)]

use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

/// Number of input features: `open high low close volume amount`.
pub const NF: usize = 6;
/// Number of temporal stamp fields: `minute hour weekday day month`.
pub const NS: usize = 5;
const RMS_EPS: f32 = 1e-5;
const STD_EPS: f32 = 1e-5;
/// Magnitude above which an input value is treated as invalid (squares and their sums stay finite in f32).
const MAX_ABS: f32 = 1e15;
const ROPE_N: usize = 4096;
const DEP_HEADS: usize = 4;
/// Largest accepted horizon (a larger request is `Err(BadShape)`: it would only allocate and loop for ever).
pub const MAX_HORIZON: usize = 1 << 20;
const TIME_SIZES: [usize; 5] = [60, 24, 7, 32, 13];

// =================================================================================================================
// safetensors reader (own, because the tokenizer checkpoint carries int64 buffers that `Checkpoint` rejects)
// =================================================================================================================

/// Minimal safetensors reader: F32/F16/BF16 tensors as f32, integer tensors as i64.
pub mod st {
    use std::collections::HashMap;
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::PathBuf;

    struct Item {
        dtype: String,
        shape: Vec<usize>,
        start: u64,
        end: u64,
    }

    /// An opened safetensors file (header only; payloads are read per tensor).
    pub struct Reader {
        path: PathBuf,
        base: u64,
        items: HashMap<String, Item>,
    }

    fn width(dt: &str) -> Option<usize> {
        Some(match dt {
            "F32" | "I32" | "U32" => 4,
            "F16" | "BF16" | "I16" | "U16" => 2,
            "I64" | "U64" | "F64" => 8,
            "I8" | "U8" | "BOOL" => 1,
            _ => return None,
        })
    }

    fn f16_to_f32(h: u16) -> f32 {
        let s = u32::from(h >> 15) << 31;
        let e = u32::from((h >> 10) & 0x1f);
        let m = u32::from(h & 0x3ff);
        if e == 0 {
            let v = m as f32 * (1.0 / 16_777_216.0);
            return if s != 0 { -v } else { v };
        }
        if e == 31 {
            return f32::from_bits(s | 0x7f80_0000 | (m << 13));
        }
        f32::from_bits(s | ((e + 112) << 23) | (m << 13))
    }

    impl Reader {
        /// Open a `.safetensors` file, or a directory holding `model.safetensors`.
        pub fn open(path: &str) -> Result<Self, String> {
            let mut p = PathBuf::from(path);
            if p.is_dir() {
                p = p.join("model.safetensors");
            }
            let mut f = File::open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            let flen = f
                .metadata()
                .map_err(|e| format!("{}: {e}", p.display()))?
                .len();
            let mut pre = [0u8; 8];
            f.read_exact(&mut pre)
                .map_err(|e| format!("{}: {e}", p.display()))?;
            let hlen = u64::from_le_bytes(pre);
            if hlen > flen.saturating_sub(8) || hlen > (1 << 28) {
                return Err(format!("{}: bad header length {hlen}", p.display()));
            }
            let mut hb = vec![0u8; hlen as usize];
            f.read_exact(&mut hb)
                .map_err(|e| format!("{}: {e}", p.display()))?;
            let root: serde_json::Value = serde_json::from_slice(&hb)
                .map_err(|e| format!("{}: header json: {e}", p.display()))?;
            let obj = root
                .as_object()
                .ok_or_else(|| format!("{}: header is not an object", p.display()))?;
            let base = 8 + hlen;
            let mut items = HashMap::new();
            for (name, v) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = v
                    .get("dtype")
                    .and_then(|d| d.as_str())
                    .ok_or_else(|| format!("{name}: no dtype"))?
                    .to_string();
                let shape: Vec<usize> = v
                    .get("shape")
                    .and_then(|s| s.as_array())
                    .ok_or_else(|| format!("{name}: no shape"))?
                    .iter()
                    .map(|x| {
                        x.as_u64()
                            .map(|u| u as usize)
                            .ok_or_else(|| format!("{name}: bad shape"))
                    })
                    .collect::<Result<_, _>>()?;
                let off = v
                    .get("data_offsets")
                    .and_then(|s| s.as_array())
                    .ok_or_else(|| format!("{name}: no offsets"))?;
                let (s, e) = match (
                    off.first().and_then(|x| x.as_u64()),
                    off.get(1).and_then(|x| x.as_u64()),
                ) {
                    (Some(s), Some(e)) if s <= e => (s, e),
                    _ => return Err(format!("{name}: bad offsets")),
                };
                let w =
                    width(&dtype).ok_or_else(|| format!("{name}: unsupported dtype {dtype}"))?;
                let n = shape
                    .iter()
                    .try_fold(1usize, |a, &d| a.checked_mul(d))
                    .ok_or_else(|| format!("{name}: shape overflow"))?;
                if (e - s) as usize != n.saturating_mul(w) || base + e > flen {
                    return Err(format!("{name}: data length/offset mismatch"));
                }
                items.insert(
                    name.clone(),
                    Item {
                        dtype,
                        shape,
                        start: s,
                        end: e,
                    },
                );
            }
            Ok(Self {
                path: p,
                base,
                items,
            })
        }

        /// All tensor names.
        pub fn names(&self) -> Vec<String> {
            let mut v: Vec<String> = self.items.keys().cloned().collect();
            v.sort();
            v
        }

        /// Shape of a tensor.
        pub fn shape(&self, name: &str) -> Option<&[usize]> {
            self.items.get(name).map(|i| i.shape.as_slice())
        }

        fn raw(&self, name: &str) -> Result<(&Item, Vec<u8>), String> {
            let it = self
                .items
                .get(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            let mut f =
                File::open(&self.path).map_err(|e| format!("{}: {e}", self.path.display()))?;
            f.seek(SeekFrom::Start(self.base + it.start))
                .map_err(|e| format!("{name}: {e}"))?;
            let mut b = vec![0u8; (it.end - it.start) as usize];
            f.read_exact(&mut b).map_err(|e| format!("{name}: {e}"))?;
            Ok((it, b))
        }

        /// A floating-point tensor widened to f32.
        pub fn f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
            let (it, b) = self.raw(name)?;
            let v: Vec<f32> = match it.dtype.as_str() {
                "F32" => b
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                "BF16" => b
                    .chunks_exact(2)
                    .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                    .collect(),
                "F16" => b
                    .chunks_exact(2)
                    .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect(),
                d => return Err(format!("{name}: dtype {d} is not floating point")),
            };
            Ok((it.shape.clone(), v))
        }

        /// An integer tensor widened to i64.
        pub fn ints(&self, name: &str) -> Result<(Vec<usize>, Vec<i64>), String> {
            let (it, b) = self.raw(name)?;
            let v: Vec<i64> = match it.dtype.as_str() {
                "I32" => b
                    .chunks_exact(4)
                    .map(|c| i64::from(i32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                    .collect(),
                "I64" => b
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect(),
                "I16" => b
                    .chunks_exact(2)
                    .map(|c| i64::from(i16::from_le_bytes([c[0], c[1]])))
                    .collect(),
                "I8" => b.iter().map(|&c| i64::from(c as i8)).collect(),
                d => return Err(format!("{name}: dtype {d} is not a supported integer type")),
            };
            Ok((it.shape.clone(), v))
        }
    }
}

/// Where tensors come from: a safetensors file, or an in-memory map (tests).
pub trait Source {
    /// Tensor `name` as `(shape, f32 values)`.
    fn get(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String>;
}

impl Source for st::Reader {
    fn get(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        self.f32(name)
    }
}

impl Source for HashMap<String, (Vec<usize>, Vec<f32>)> {
    fn get(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        HashMap::get(self, name)
            .cloned()
            .ok_or_else(|| format!("missing tensor {name}"))
    }
}

fn vec_of(src: &dyn Source, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let (_, v) = src.get(name)?;
    if v.len() == len {
        Ok(v)
    } else {
        Err(format!("{name}: expected {len} values, found {}", v.len()))
    }
}

// =================================================================================================================
// f32 kernels
// =================================================================================================================

/// Pure f32 kernels (no allocation, no panics on any input, no fast-math; `fma` is IEEE fused multiply-add).
pub mod kernels {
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

    /// Branch-free f32 `exp` (Cephes `expf`: `2^n * poly(r)`, `|r| <= ln2/2`, ~1-2 ulp; NaN propagates, below `-87.3`
    /// gives 0, above `88.4` saturates to the largest finite value of the polynomial path). Written without calls into libm
    /// so that the compiler can vectorise the softmax and SiLU loops; the result depends only on `x`.
    #[inline(always)]
    pub fn exp_f32(x: f32) -> f32 {
        let xc = x.clamp(-87.336_54, 88.376_26);
        let n = (xc * 1.442_695_04).round();
        let r = (xc - n * 0.693_359_375) - n * (-2.121_944_4e-4);
        let r2 = r * r;
        let p = (((((1.987_569_15e-4 * r + 1.398_199_95e-3) * r + 8.333_451_9e-3) * r
            + 4.166_579_6e-2)
            * r
            + 1.666_666_5e-1)
            * r
            + 5.000_000_1e-1)
            * r2
            + r
            + 1.0;
        let two_n = f32::from_bits((((n as i32) + 127) as u32) << 23);
        let y = two_n * p;
        let y = if x < -87.336_54 { 0.0 } else { y };
        if x.is_nan() {
            x
        } else {
            y
        }
    }

    /// `x * sigmoid(x)`.
    #[inline(always)]
    pub fn silu(x: f32) -> f32 {
        x / (1.0 + exp_f32(-x))
    }

    /// Dot product with 8 independent accumulators (vectorisable, fixed summation order independent of anything but the
    /// length).
    #[inline(always)]
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = [0f32; 8];
        let mut i = 0;
        while i + 8 <= n {
            for j in 0..8 {
                acc[j] = fma(a[i + j], b[i + j], acc[j]);
            }
            i += 8;
        }
        let mut s =
            ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        while i < n {
            s = fma(a[i], b[i], s);
            i += 1;
        }
        s
    }

    /// `(x * rsqrt(mean(x^2) + eps)) * w` into `out` (all slices are processed over their common length; the mean is
    /// accumulated in f64).
    #[inline]
    pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        let n = x.len().min(out.len());
        if n == 0 {
            return;
        }
        let mut s = 0f64;
        for v in &x[..n] {
            s += f64::from(*v) * f64::from(*v);
        }
        let r = 1.0 / ((s / n as f64) as f32 + eps).sqrt();
        for i in 0..n {
            out[i] = x[i] * r * w.get(i).copied().unwrap_or(1.0);
        }
    }

    /// Softmax in place (max-subtracted); the uniform distribution if the row has no finite maximum or the normaliser is
    /// not a positive finite number; empty row is a no-op.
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
                *v = exp_f32(*v - mx);
            }
            let mut acc = [0f32; 8];
            let mut chunks = x.chunks_exact(8);
            for c in &mut chunks {
                for j in 0..8 {
                    acc[j] += c[j];
                }
            }
            z = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            for v in chunks.remainder() {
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

    /// Split-half rotary of one head: `dst[i] = a cos - b sin`, `dst[h+i] = b cos + a sin` (`a = src[i]`, `b = src[h+i]`),
    /// two roundings per product like the reference's `q * cos + rotate_half(q) * sin`.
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

    /// numpy's float32 `add.reduce` over a contiguous run (pairwise summation: 8 partial sums up to 128 elements, then
    /// recursive halving rounded to a multiple of 8).
    pub fn np_pairwise_sum(a: &[f32]) -> f32 {
        let n = a.len();
        if n < 8 {
            let mut r = 0f32;
            for v in a {
                r += *v;
            }
            r
        } else if n <= 128 {
            let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
            let mut i = 8;
            while i < n - (n % 8) {
                for j in 0..8 {
                    r[j] += a[i + j];
                }
                i += 8;
            }
            let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            while i < n {
                res += a[i];
                i += 1;
            }
            res
        } else {
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            np_pairwise_sum(&a[..n2]) + np_pairwise_sum(&a[n2..])
        }
    }
}
use kernels::{dot, fma, np_pairwise_sum, rms_norm, silu, softmax};

// =================================================================================================================
// packed GEMM (weight-only bf16 / int8 variants like the other ports)
// =================================================================================================================

#[cfg(target_feature = "avx512f")]
const NR: usize = 32;
#[cfg(not(target_feature = "avx512f"))]
const NR: usize = 16;
const MR: usize = 6;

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

/// `y = x W^T + b` for a PyTorch `[out, in]` weight, stored as `NR`-column panels (`[k][NR]`, output columns padded with
/// zeros to a multiple of `NR`) so the micro-kernel streams one contiguous weight row per `k`. Every output element is a
/// sequential fused-multiply-add chain over `k`, independent of `m`, tiling and thread count (bitwise reproducible).
pub struct Linear {
    /// Output features.
    pub n_out: usize,
    /// Input features.
    pub n_in: usize,
    w: Wts,
    bias: Option<Vec<f32>>,
}

impl Linear {
    /// Pack a row-major `[n_out, n_in]` weight (`w.len()` must equal `n_out * n_in`; a mismatch yields an all-zero layer
    /// rather than a panic — loaders validate shapes before calling).
    pub fn pack(
        w: &[f32],
        n_out: usize,
        n_in: usize,
        bias: Option<Vec<f32>>,
        fmt: WeightFormat,
    ) -> Self {
        let ok = w.len() == n_out * n_in;
        let np = n_out.div_ceil(NR);
        let at = |o: usize, k: usize| -> f32 {
            if ok && o < n_out {
                w[o * n_in + k]
            } else {
                0.0
            }
        };
        let scales: Vec<f32> = if fmt == WeightFormat::I8 {
            (0..np * NR)
                .map(|o| {
                    let m = (0..n_in).fold(0f32, |a, k| a.max(at(o, k).abs()));
                    if m > 0.0 && m.is_finite() {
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
                let mut out: Vec<$ty> = Vec::with_capacity(np * NR * n_in);
                for p in 0..np {
                    for k in 0..n_in {
                        for j in 0..NR {
                            let o = p * NR + j;
                            #[allow(clippy::redundant_closure_call)]
                            out.push(($conv)(o, at(o, k)));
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
        let bias = bias.filter(|b| b.len() == n_out);
        Self {
            n_out,
            n_in,
            w,
            bias,
        }
    }

    /// Bytes of resident weight storage (weights, scales and bias).
    pub fn bytes(&self) -> usize {
        let wb = match &self.w {
            Wts::F32(v) => v.len() * 4,
            Wts::Bf16(v) => v.len() * 2,
            Wts::I8(v, s) => v.len() + s.len() * 4,
        };
        wb + self.bias.as_ref().map_or(0, |b| b.len() * 4)
    }

    /// `out[m x n_out] = a[m x n_in] W^T + bias`. Inconsistent slice lengths leave `out` untouched.
    ///
    /// Large `m`: row blocks run in parallel, each walking all weight panels (the panel stays L2-resident across the
    /// block's rows) and storing straight into `out`. Small `m` (decode steps): weight panels run in parallel. Both give
    /// every element the same sequential FMA chain over `k`, so the result is independent of the path and thread count.
    pub fn apply(&self, a: &[f32], m: usize, out: &mut [f32]) {
        let (k, n) = (self.n_in, self.n_out);
        if m == 0 || a.len() < m * k || out.len() < m * n {
            return;
        }
        let a = &a[..m * k];
        let np = n.div_ceil(NR);
        let bias = self.bias.as_deref();
        if m >= 4 * MR {
            let threads = rayon::current_num_threads().max(1);
            let rows = (m.div_ceil(threads * 2)).div_ceil(MR) * MR;
            out[..m * n]
                .par_chunks_mut(rows * n)
                .enumerate()
                .for_each(|(ci, oc)| {
                    let r0 = ci * rows;
                    let mc = oc.len() / n;
                    let ac = &a[r0 * k..(r0 + mc) * k];
                    for p in 0..np {
                        let cols = (n - p * NR).min(NR);
                        let sc = match &self.w {
                            Wts::I8(_, s) => Some(&s[p * NR..(p + 1) * NR]),
                            _ => None,
                        };
                        let bp = bias.map(|b| &b[p * NR..p * NR + cols]);
                        match &self.w {
                            Wts::F32(w) => gemm_panel_out(
                                ac,
                                mc,
                                k,
                                &w[p * k * NR..(p + 1) * k * NR],
                                oc,
                                n,
                                p * NR,
                                cols,
                                sc,
                                bp,
                            ),
                            Wts::Bf16(w) => gemm_panel_out(
                                ac,
                                mc,
                                k,
                                &w[p * k * NR..(p + 1) * k * NR],
                                oc,
                                n,
                                p * NR,
                                cols,
                                sc,
                                bp,
                            ),
                            Wts::I8(w, _) => gemm_panel_out(
                                ac,
                                mc,
                                k,
                                &w[p * k * NR..(p + 1) * k * NR],
                                oc,
                                n,
                                p * NR,
                                cols,
                                sc,
                                bp,
                            ),
                        }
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
        out[..m * n]
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(r, row)| {
                for p in 0..np {
                    let cols = (n - p * NR).min(NR);
                    row[p * NR..p * NR + cols]
                        .copy_from_slice(&buf[(p * m + r) * NR..(p * m + r) * NR + cols]);
                }
                if let Some(b) = &self.bias {
                    for j in 0..n {
                        row[j] += b[j];
                    }
                }
            });
    }
}

/// One `NR`-column weight panel against `m` rows of `a`, results (times optional per-column scale, plus optional bias)
/// stored into `out` (row stride `ld`, first column `col0`, `cols <= NR` valid columns).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn micro_out<E: Elem, const R: usize>(
    a: &[f32],
    k: usize,
    r0: usize,
    wp: &[E],
    out: &mut [f32],
    ld: usize,
    col0: usize,
    cols: usize,
    sc: Option<&[f32]>,
    bias: Option<&[f32]>,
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
        let dst = &mut out[(r0 + r) * ld + col0..(r0 + r) * ld + col0 + cols];
        for j in 0..cols {
            let mut v = acc[r][j];
            if let Some(s) = sc {
                v *= s[j];
            }
            if let Some(b) = bias {
                v += b[j];
            }
            dst[j] = v;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm_panel_out<E: Elem>(
    a: &[f32],
    m: usize,
    k: usize,
    wp: &[E],
    out: &mut [f32],
    ld: usize,
    col0: usize,
    cols: usize,
    sc: Option<&[f32]>,
    bias: Option<&[f32]>,
) {
    let mut r = 0;
    while r + MR <= m {
        micro_out::<E, MR>(a, k, r, wp, out, ld, col0, cols, sc, bias);
        r += MR;
    }
    match m - r {
        1 => micro_out::<E, 1>(a, k, r, wp, out, ld, col0, cols, sc, bias),
        2 => micro_out::<E, 2>(a, k, r, wp, out, ld, col0, cols, sc, bias),
        3 => micro_out::<E, 3>(a, k, r, wp, out, ld, col0, cols, sc, bias),
        4 => micro_out::<E, 4>(a, k, r, wp, out, ld, col0, cols, sc, bias),
        5 => micro_out::<E, 5>(a, k, r, wp, out, ld, col0, cols, sc, bias),
        _ => {}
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

/// One `NR`-column weight panel against all `m` rows of `a`; `out` is `[m][NR]`.
fn gemm_panel<E: Elem>(a: &[f32], m: usize, k: usize, wp: &[E], out: &mut [f32]) {
    let mut r = 0;
    while r + MR <= m {
        micro::<E, MR>(a, k, r, wp, out);
        r += MR;
    }
    match m - r {
        1 => micro::<E, 1>(a, k, r, wp, out),
        2 => micro::<E, 2>(a, k, r, wp, out),
        3 => micro::<E, 3>(a, k, r, wp, out),
        4 => micro::<E, 4>(a, k, r, wp, out),
        5 => micro::<E, 5>(a, k, r, wp, out),
        _ => {}
    }
}

// =================================================================================================================
// RoPE, attention, transformer block
// =================================================================================================================

/// cos/sin tables of the reference's `RotaryPositionalEmbedding` (`freqs = t * inv_freq` in f32, `cos`/`sin` of that).
struct Rope {
    half: usize,
    n: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    fn new(inv_freq: &[f32], n: usize) -> Self {
        let half = inv_freq.len();
        let mut cos = Vec::with_capacity(n * half);
        let mut sin = Vec::with_capacity(n * half);
        for t in 0..n {
            for f in inv_freq {
                let a = (t as f32 * *f) as f64;
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        Self { half, n, cos, sin }
    }
    fn at(&self, pos: usize) -> (&[f32], &[f32]) {
        let p = pos.min(self.n.saturating_sub(1));
        (
            &self.cos[p * self.half..(p + 1) * self.half],
            &self.sin[p * self.half..(p + 1) * self.half],
        )
    }
}

/// Query rows per attention tile and key-panel width (the register tile of the score / value micro-kernels).
const AR: usize = 6;
const AN: usize = 16;

/// Per-layer K/V buffers. Values are `[cap][d]` row-major; post-RoPE keys are stored per head as `AN`-key panels
/// transposed to `[panel][dd][AN]` so a score tile is a GEMM-style micro-kernel (broadcast query component, vector of
/// keys) with no horizontal reductions.
struct Kv {
    cap: usize,
    heads: usize,
    hd: usize,
    np: usize,
    kt: Vec<f32>,
    v: Vec<f32>,
}

impl Kv {
    fn new(cap: usize, d: usize, heads: usize) -> Self {
        let heads = heads.max(1);
        let hd = d / heads;
        let np = cap.div_ceil(AN);
        Self {
            cap,
            heads,
            hd,
            np,
            kt: vec![0f32; heads * np * hd * AN],
            v: vec![0f32; cap * d],
        }
    }

    /// Store the (rotated) key `k` (`hd` values) of head `h` at position `pos`.
    #[inline]
    #[cfg(test)]
    fn put_k(&mut self, pos: usize, h: usize, k: &[f32]) {
        let base = (h * self.np + pos / AN) * self.hd * AN + pos % AN;
        for (dd, v) in k.iter().enumerate().take(self.hd) {
            self.kt[base + dd * AN] = *v;
        }
    }

    /// Store `m` rotated key rows (`krot`: `[m][d]`) at positions `pos0..pos0+m`; parallel over heads (disjoint regions).
    fn put_k_rows(&mut self, pos0: usize, m: usize, krot: &[f32]) {
        let (hd, np) = (self.hd, self.np);
        let d = self.heads * hd;
        if hd == 0 || krot.len() < m * d || self.cap < pos0 + m {
            return;
        }
        self.kt
            .par_chunks_mut(np * hd * AN)
            .enumerate()
            .for_each(|(h, reg)| {
                for i in 0..m {
                    let pos = pos0 + i;
                    let base = (pos / AN) * hd * AN + pos % AN;
                    let src = &krot[i * d + h * hd..i * d + (h + 1) * hd];
                    for dd in 0..hd {
                        reg[base + dd * AN] = src[dd];
                    }
                }
            });
    }
}

/// Causal attention for `m` query rows at positions `pos0..pos0+m` (`q`: `[m][d]`) over the keys/values of `kv`
/// (positions `0..pos0+m` filled) into `att` (`[m][d]`). Tiles of `R <= AR` rows x one head: scores with the
/// panel micro-kernel (sequential FMA chain over the head dimension per element), softmax per row over its valid length
/// (the vectorised `softmax`), then probabilities x values with a sequential chain over the keys per element. Every output
/// element's arithmetic depends only on its own row, head and length, never on the tile it is computed in.
fn attention_rows(
    q: &[f32],
    kv: &Kv,
    d: usize,
    scale: f32,
    pos0: usize,
    m: usize,
    att: &mut [f32],
) {
    if m == 0 || kv.cap < pos0 + m || q.len() < m * d || att.len() < m * d {
        return;
    }
    att[..m * d]
        .par_chunks_mut(AR * d)
        .enumerate()
        .for_each(|(t, orows)| {
            let i0 = t * AR;
            let rn = orows.len() / d;
            match rn {
                1 => attn_tile::<1>(q, kv, d, scale, pos0, i0, orows),
                2 => attn_tile::<2>(q, kv, d, scale, pos0, i0, orows),
                3 => attn_tile::<3>(q, kv, d, scale, pos0, i0, orows),
                4 => attn_tile::<4>(q, kv, d, scale, pos0, i0, orows),
                5 => attn_tile::<5>(q, kv, d, scale, pos0, i0, orows),
                _ => attn_tile::<AR>(q, kv, d, scale, pos0, i0, orows),
            }
        });
}

fn attn_tile<const R: usize>(
    q: &[f32],
    kv: &Kv,
    d: usize,
    scale: f32,
    pos0: usize,
    i0: usize,
    orows: &mut [f32],
) {
    let (heads, hd) = (kv.heads, kv.hd);
    let maxlen = pos0 + i0 + R;
    let np = maxlen.div_ceil(AN);
    let width = np * AN;
    let mut s = vec![0f32; R * width];
    let mut qt = vec![0f32; hd * R];
    let mut pt = vec![0f32; maxlen * R];
    for h in 0..heads {
        // query tile transposed to [dd][R] so each dd step reads R contiguous components
        for r in 0..R {
            let qr = &q[(i0 + r) * d + h * hd..(i0 + r) * d + (h + 1) * hd];
            for (dd, v) in qr.iter().enumerate() {
                qt[dd * R + r] = *v;
            }
        }
        for p in 0..np {
            let kp = &kv.kt[(h * kv.np + p) * hd * AN..(h * kv.np + p + 1) * hd * AN];
            let mut acc = [[0f32; AN]; R];
            for (kr, qd) in kp.chunks_exact(AN).zip(qt.chunks_exact(R)) {
                for r in 0..R {
                    let a = qd[r];
                    for j in 0..AN {
                        acc[r][j] = fma(a, kr[j], acc[r][j]);
                    }
                }
            }
            for r in 0..R {
                for j in 0..AN {
                    s[r * width + p * AN + j] = acc[r][j] * scale;
                }
            }
        }
        for r in 0..R {
            let len = pos0 + i0 + r + 1;
            softmax(&mut s[r * width..r * width + len]);
            for j in 0..maxlen {
                pt[j * R + r] = if j < len { s[r * width + j] } else { 0.0 };
            }
        }
        let nch = hd / AN;
        for c in 0..nch {
            let col = h * hd + c * AN;
            let mut acc = [[0f32; AN]; R];
            for (j, pj) in pt.chunks_exact(R).enumerate() {
                let vr = &kv.v[j * d + col..j * d + col + AN];
                for r in 0..R {
                    let pw = pj[r];
                    for x in 0..AN {
                        acc[r][x] = fma(pw, vr[x], acc[r][x]);
                    }
                }
            }
            for r in 0..R {
                orows[r * d + col..r * d + col + AN].copy_from_slice(&acc[r]);
            }
        }
        for x in nch * AN..hd {
            let col = h * hd + x;
            for r in 0..R {
                let len = pos0 + i0 + r + 1;
                let mut a = 0f32;
                for j in 0..len {
                    a = fma(pt[j * R + r], kv.v[j * d + col], a);
                }
                orows[r * d + col] = a;
            }
        }
    }
}

/// Attention of one query row (`q`, all heads) over keys/values `0..len` of `k`/`v` (`[*, d]` row-major); `out` is `[d]`.
fn attend_row(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    len: usize,
    heads: usize,
    scale: f32,
    out: &mut [f32],
) {
    let d = out.len();
    let hd = d / heads.max(1);
    let len = len.min(k.len() / d.max(1)).min(v.len() / d.max(1));
    out.fill(0.0);
    if len == 0 || hd == 0 || q.len() < d {
        return;
    }
    let mut sc = vec![0f32; len];
    for h in 0..heads {
        let qh = &q[h * hd..(h + 1) * hd];
        for j in 0..len {
            sc[j] = dot(qh, &k[j * d + h * hd..j * d + (h + 1) * hd]) * scale;
        }
        softmax(&mut sc);
        let oh = &mut out[h * hd..(h + 1) * hd];
        for j in 0..len {
            let w = sc[j];
            let vj = &v[j * d + h * hd..j * d + (h + 1) * hd];
            for i in 0..hd {
                oh[i] = fma(w, vj[i], oh[i]);
            }
        }
    }
}

/// One pre-norm block: `x += attn(rms(x))`, `x += w2(silu(w1 rms(x)) * w3 rms(x))`.
struct Block {
    d: usize,
    ff: usize,
    heads: usize,
    n1: Vec<f32>,
    n2: Vec<f32>,
    qkv: Linear,
    o: Linear,
    w13: Linear,
    w2: Linear,
    rope: Arc<Rope>,
}

fn cat_rows(parts: &[(&[f32], usize)], n_in: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(parts.iter().map(|p| p.1).sum::<usize>() * n_in);
    for (w, _) in parts {
        v.extend_from_slice(w);
    }
    v
}

fn share_rope(ropes: &mut Vec<(Vec<u32>, Arc<Rope>)>, inv: &[f32]) -> Arc<Rope> {
    let key: Vec<u32> = inv.iter().map(|v| v.to_bits()).collect();
    if let Some((_, r)) = ropes.iter().find(|(k, _)| *k == key) {
        return r.clone();
    }
    let r = Arc::new(Rope::new(inv, ROPE_N));
    ropes.push((key, r.clone()));
    r
}

impl Block {
    fn load(
        src: &dyn Source,
        p: &str,
        d: usize,
        heads: usize,
        ff: usize,
        fmt: WeightFormat,
        ropes: &mut Vec<(Vec<u32>, Arc<Rope>)>,
    ) -> Result<Self, String> {
        if heads == 0 || d % heads != 0 || (d / heads) % 2 != 0 {
            return Err(format!(
                "{p}: d_model {d} not divisible into {heads} even-width heads"
            ));
        }
        let hd = d / heads;
        let w = |n: &str, len: usize| vec_of(src, &format!("{p}.{n}"), len);
        let (wq, wk, wv) = (
            w("self_attn.q_proj.weight", d * d)?,
            w("self_attn.k_proj.weight", d * d)?,
            w("self_attn.v_proj.weight", d * d)?,
        );
        let (bq, bk, bv) = (
            w("self_attn.q_proj.bias", d)?,
            w("self_attn.k_proj.bias", d)?,
            w("self_attn.v_proj.bias", d)?,
        );
        let qkv = Linear::pack(
            &cat_rows(&[(&wq, d), (&wk, d), (&wv, d)], d),
            3 * d,
            d,
            Some([bq, bk, bv].concat()),
            fmt,
        );
        let o = Linear::pack(
            &w("self_attn.out_proj.weight", d * d)?,
            d,
            d,
            Some(w("self_attn.out_proj.bias", d)?),
            fmt,
        );
        let (w1, w3) = (w("ffn.w1.weight", ff * d)?, w("ffn.w3.weight", ff * d)?);
        let w13 = Linear::pack(&[w1, w3].concat(), 2 * ff, d, None, fmt);
        let w2 = Linear::pack(&w("ffn.w2.weight", d * ff)?, d, ff, None, fmt);
        let inv = w("self_attn.rotary.inv_freq", hd / 2)?;
        Ok(Self {
            d,
            ff,
            heads,
            n1: w("norm1.weight", d)?,
            n2: w("norm2.weight", d)?,
            qkv,
            o,
            w13,
            w2,
            rope: share_rope(ropes, &inv),
        })
    }

    fn bytes(&self) -> usize {
        self.qkv.bytes() + self.o.bytes() + self.w13.bytes() + self.w2.bytes()
    }

    /// Forward `m` rows (`x`, `[m][d]`, positions `pos0..pos0+m`). Keys/values of the new rows are written to `kv` at
    /// their positions; rows `0..pos0` of `kv` must already hold the cached prefix. Attention is causal.
    fn forward(&self, x: &mut [f32], m: usize, pos0: usize, kv: &mut Kv) {
        self.forward_p(x, m, pos0, kv, None);
    }

    /// [`Block::forward`] with optional per-phase wall-clock accumulation (seconds) into `prof`:
    /// `[norm, qkv gemm, rope, attention, out gemm, residual, w13 gemm, silu, w2 gemm]`.
    fn forward_p(
        &self,
        x: &mut [f32],
        m: usize,
        pos0: usize,
        kv: &mut Kv,
        mut prof: Option<&mut [f64; 9]>,
    ) {
        let d = self.d;
        let hd = d / self.heads;
        if m == 0 || x.len() < m * d || kv.cap < pos0 + m || kv.heads != self.heads {
            return;
        }
        let mut t = std::time::Instant::now();
        let mut tick = |slot: usize, t: &mut std::time::Instant| {
            if let Some(p) = prof.as_deref_mut() {
                p[slot] += t.elapsed().as_secs_f64();
            }
            *t = std::time::Instant::now();
        };
        let mut xn = vec![0f32; m * d];
        xn.par_chunks_mut(d)
            .zip(x.par_chunks(d))
            .for_each(|(o, xr)| rms_norm(xr, &self.n1, RMS_EPS, o));
        tick(0, &mut t);
        let mut qkv = vec![0f32; m * 3 * d];
        self.qkv.apply(&xn, m, &mut qkv);
        tick(1, &mut t);
        let mut q = vec![0f32; m * d];
        let mut krot = vec![0f32; m * d];
        q.par_chunks_mut(d)
            .zip(krot.par_chunks_mut(d))
            .enumerate()
            .for_each(|(i, (qr, kr))| {
                let (cos, sin) = self.rope.at(pos0 + i);
                let row = &qkv[i * 3 * d..(i + 1) * 3 * d];
                for h in 0..self.heads {
                    kernels::rotary(
                        &row[h * hd..(h + 1) * hd],
                        cos,
                        sin,
                        &mut qr[h * hd..(h + 1) * hd],
                    );
                    kernels::rotary(
                        &row[d + h * hd..d + (h + 1) * hd],
                        cos,
                        sin,
                        &mut kr[h * hd..(h + 1) * hd],
                    );
                }
            });
        kv.put_k_rows(pos0, m, &krot);
        kv.v[pos0 * d..(pos0 + m) * d]
            .par_chunks_mut(d)
            .enumerate()
            .for_each(|(i, vr)| vr.copy_from_slice(&qkv[i * 3 * d + 2 * d..(i + 1) * 3 * d]));
        tick(2, &mut t);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut att = vec![0f32; m * d];
        attention_rows(&q, kv, d, scale, pos0, m, &mut att);
        tick(3, &mut t);
        let mut proj = vec![0f32; m * d];
        self.o.apply(&att, m, &mut proj);
        tick(4, &mut t);
        x.par_iter_mut()
            .zip(proj.par_iter())
            .for_each(|(a, b)| *a += *b);
        xn.par_chunks_mut(d)
            .zip(x.par_chunks(d))
            .for_each(|(o, xr)| rms_norm(xr, &self.n2, RMS_EPS, o));
        tick(5, &mut t);
        let mut g = vec![0f32; m * 2 * self.ff];
        self.w13.apply(&xn, m, &mut g);
        tick(6, &mut t);
        let ff = self.ff;
        let mut h = vec![0f32; m * ff];
        h.par_chunks_mut(ff)
            .zip(g.par_chunks(2 * ff))
            .for_each(|(hr, gr)| {
                for j in 0..ff {
                    hr[j] = silu(gr[j]) * gr[ff + j];
                }
            });
        tick(7, &mut t);
        self.w2.apply(&h, m, &mut proj);
        x.par_iter_mut()
            .zip(proj.par_iter())
            .for_each(|(a, b)| *a += *b);
        tick(8, &mut t);
    }
}

// =================================================================================================================
// tokenizer
// =================================================================================================================

/// `KronosTokenizer` hyper-parameters (from `config.json`).
#[derive(Clone, Debug)]
pub struct TokCfg {
    /// Input features (6).
    pub d_in: usize,
    /// Width.
    pub d_model: usize,
    /// Attention heads.
    pub n_heads: usize,
    /// SwiGLU hidden width.
    pub ff_dim: usize,
    /// `n_enc_layers` of the config (the encoder holds one block fewer).
    pub n_enc_layers: usize,
    /// `n_dec_layers` of the config (the decoder holds one block fewer).
    pub n_dec_layers: usize,
    /// Bits of the coarse token.
    pub s1_bits: usize,
    /// Bits of the fine token.
    pub s2_bits: usize,
}

/// `Kronos` hyper-parameters (from `config.json`).
#[derive(Clone, Debug)]
pub struct ModelCfg {
    /// Width.
    pub d_model: usize,
    /// Attention heads.
    pub n_heads: usize,
    /// Transformer blocks.
    pub n_layers: usize,
    /// SwiGLU hidden width.
    pub ff_dim: usize,
    /// Bits of the coarse token.
    pub s1_bits: usize,
    /// Bits of the fine token.
    pub s2_bits: usize,
}

fn cfg_usize(v: &serde_json::Value, k: &str) -> Result<usize, String> {
    v.get(k)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .ok_or_else(|| format!("config.json: missing integer `{k}`"))
}

impl TokCfg {
    /// Parse a tokenizer `config.json`.
    pub fn from_json(s: &str) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(s).map_err(|e| format!("config.json: {e}"))?;
        Ok(Self {
            d_in: cfg_usize(&v, "d_in")?,
            d_model: cfg_usize(&v, "d_model")?,
            n_heads: cfg_usize(&v, "n_heads")?,
            ff_dim: cfg_usize(&v, "ff_dim")?,
            n_enc_layers: cfg_usize(&v, "n_enc_layers")?,
            n_dec_layers: cfg_usize(&v, "n_dec_layers")?,
            s1_bits: cfg_usize(&v, "s1_bits")?,
            s2_bits: cfg_usize(&v, "s2_bits")?,
        })
    }
}

impl ModelCfg {
    /// Parse a model `config.json`.
    pub fn from_json(s: &str) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(s).map_err(|e| format!("config.json: {e}"))?;
        if v.get("learn_te").and_then(|x| x.as_bool()) == Some(false) {
            return Err(
                "learn_te = false (fixed sinusoidal time embeddings) is not supported by this port"
                    .into(),
            );
        }
        Ok(Self {
            d_model: cfg_usize(&v, "d_model")?,
            n_heads: cfg_usize(&v, "n_heads")?,
            n_layers: cfg_usize(&v, "n_layers")?,
            ff_dim: cfg_usize(&v, "ff_dim")?,
            s1_bits: cfg_usize(&v, "s1_bits")?,
            s2_bits: cfg_usize(&v, "s2_bits")?,
        })
    }
}

/// Stages of [`Kronos::debug_encode`] (all rows).
pub struct EncTrace {
    /// `embed` output `[L][d]`.
    pub embed: Vec<f32>,
    /// Output of each encoder block `[L][d]`.
    pub layers: Vec<Vec<f32>>,
    /// `quant_embed` output (pre-quantisation) `[L][20]`.
    pub z: Vec<f32>,
    /// Coarse tokens.
    pub s1: Vec<u16>,
    /// Fine tokens.
    pub s2: Vec<u16>,
}

/// Stages of [`Kronos::debug_decode`] (all rows).
pub struct DecTrace {
    /// `post_quant_embed` output `[W][d]`.
    pub pq: Vec<f32>,
    /// Output of each decoder block `[W][d]`.
    pub layers: Vec<Vec<f32>>,
    /// Head output `[W][6]` (normalised feature space).
    pub out: Vec<f32>,
}

struct Tokenizer {
    cfg: TokCfg,
    embed: Linear,
    enc: Vec<Block>,
    quant: Linear,
    post: Linear,
    dec: Vec<Block>,
    head: Linear,
}

impl Tokenizer {
    fn load(src: &dyn Source, c: &TokCfg, fmt: WeightFormat) -> Result<Self, String> {
        let (d, cb) = (c.d_model, c.s1_bits + c.s2_bits);
        if c.s1_bits == 0 || c.s2_bits == 0 || c.s1_bits > 16 || c.s2_bits > 16 {
            return Err("s1_bits/s2_bits must be in 1..=16".into());
        }
        if c.d_in != NF {
            return Err(format!("tokenizer d_in {} != {NF}", c.d_in));
        }
        let mut ropes = Vec::new();
        let lin = |n: &str, o: usize, i: usize| -> Result<Linear, String> {
            Ok(Linear::pack(
                &vec_of(src, &format!("{n}.weight"), o * i)?,
                o,
                i,
                Some(vec_of(src, &format!("{n}.bias"), o)?),
                fmt,
            ))
        };
        let mut enc = Vec::new();
        for l in 0..c.n_enc_layers.saturating_sub(1) {
            enc.push(Block::load(
                src,
                &format!("encoder.{l}"),
                d,
                c.n_heads,
                c.ff_dim,
                fmt,
                &mut ropes,
            )?);
        }
        let mut dec = Vec::new();
        for l in 0..c.n_dec_layers.saturating_sub(1) {
            dec.push(Block::load(
                src,
                &format!("decoder.{l}"),
                d,
                c.n_heads,
                c.ff_dim,
                fmt,
                &mut ropes,
            )?);
        }
        Ok(Self {
            cfg: c.clone(),
            embed: lin("embed", d, c.d_in)?,
            enc,
            quant: lin("quant_embed", cb, d)?,
            post: lin("post_quant_embed", d, cb)?,
            dec,
            head: lin("head", c.d_in, d)?,
        })
    }

    fn bytes(&self) -> usize {
        self.embed.bytes()
            + self.quant.bytes()
            + self.post.bytes()
            + self.head.bytes()
            + self
                .enc
                .iter()
                .chain(self.dec.iter())
                .map(Block::bytes)
                .sum::<usize>()
    }

    /// Encode `l` normalised rows (`[l][6]`) into `(s1, s2)` tokens (causal over the whole run).
    fn encode(
        &self,
        x: &[f32],
        l: usize,
        mut trace: Option<&mut EncTrace>,
    ) -> (Vec<u16>, Vec<u16>) {
        let d = self.cfg.d_model;
        let cb = self.cfg.s1_bits + self.cfg.s2_bits;
        if l == 0 || x.len() < l * self.cfg.d_in {
            return (Vec::new(), Vec::new());
        }
        let mut h = vec![0f32; l * d];
        self.embed.apply(x, l, &mut h);
        if let Some(t) = trace.as_deref_mut() {
            t.embed = h.clone();
        }
        let mut kv = Kv::new(l, d, self.cfg.n_heads);
        for b in &self.enc {
            b.forward(&mut h, l, 0, &mut kv);
            if let Some(t) = trace.as_deref_mut() {
                t.layers.push(h.clone());
            }
        }
        let mut z = vec![0f32; l * cb];
        self.quant.apply(&h, l, &mut z);
        let (s1b, s2b) = (self.cfg.s1_bits, self.cfg.s2_bits);
        let mut s1 = vec![0u16; l];
        let mut s2 = vec![0u16; l];
        for i in 0..l {
            let r = &z[i * cb..(i + 1) * cb];
            let mut a = 0u32;
            for b in 0..s1b {
                if r[b] > 0.0 {
                    a |= 1 << b;
                }
            }
            let mut c = 0u32;
            for b in 0..s2b {
                if r[s1b + b] > 0.0 {
                    c |= 1 << b;
                }
            }
            s1[i] = a as u16;
            s2[i] = c as u16;
        }
        if let Some(t) = trace {
            t.z = z;
            t.s1 = s1.clone();
            t.s2 = s2.clone();
        }
        (s1, s2)
    }

    /// Decode a token window into `[w][6]` rows (normalised feature space).
    fn decode(&self, s1: &[u16], s2: &[u16], mut trace: Option<&mut DecTrace>) -> Vec<f32> {
        let d = self.cfg.d_model;
        let cb = self.cfg.s1_bits + self.cfg.s2_bits;
        let w = s1.len().min(s2.len());
        if w == 0 {
            return Vec::new();
        }
        let q = 1.0 / (cb as f32).sqrt();
        let mut bits = vec![0f32; w * cb];
        for i in 0..w {
            for b in 0..self.cfg.s1_bits {
                bits[i * cb + b] = ((((s1[i] >> b) & 1) as f32) * 2.0 - 1.0) * q;
            }
            for b in 0..self.cfg.s2_bits {
                bits[i * cb + self.cfg.s1_bits + b] = ((((s2[i] >> b) & 1) as f32) * 2.0 - 1.0) * q;
            }
        }
        let mut h = vec![0f32; w * d];
        self.post.apply(&bits, w, &mut h);
        if let Some(t) = trace.as_deref_mut() {
            t.pq = h.clone();
        }
        let mut kv = Kv::new(w, d, self.cfg.n_heads);
        for b in &self.dec {
            b.forward(&mut h, w, 0, &mut kv);
            if let Some(t) = trace.as_deref_mut() {
                t.layers.push(h.clone());
            }
        }
        let mut out = vec![0f32; w * self.cfg.d_in];
        self.head.apply(&h, w, &mut out);
        if let Some(t) = trace {
            t.out = out.clone();
        }
        out
    }
}

// =================================================================================================================
// the Kronos transformer
// =================================================================================================================

/// Per-step outputs of [`Kronos::trace_decode`] (teacher forced along a given token path).
#[derive(Default)]
pub struct StepTrace {
    /// Step 0: hidden state after each of the transformer blocks `[W][d]`.
    pub layers: Vec<Vec<f32>>,
    /// Step 0: final-normed hidden states `[W][d]` (the dependency layer's keys/values).
    pub ctx0: Vec<f32>,
    /// `s1` logits at the last position, per step `[H][vocab_s1]`.
    pub s1_logits: Vec<Vec<f32>>,
    /// `s2` logits at the last position, per step `[H][vocab_s2]`.
    pub s2_logits: Vec<Vec<f32>>,
}

struct Cross {
    q: Linear,
    kv: Linear,
    o: Linear,
    norm: Vec<f32>,
}

struct Model {
    cfg: ModelCfg,
    layers: Vec<Block>,
    norm: Vec<f32>,
    emb_s1: Vec<f32>,
    emb_s2: Vec<f32>,
    fusion: Linear,
    time: [Vec<f32>; NS],
    proj_s1: Linear,
    proj_s2: Linear,
    dep: Cross,
}

fn stamp_index(v: f32, n: usize) -> usize {
    if v >= 0.0 {
        (v as usize).min(n - 1)
    } else {
        0
    }
}

impl Model {
    fn load(src: &dyn Source, c: &ModelCfg, fmt: WeightFormat) -> Result<Self, String> {
        let d = c.d_model;
        if c.s1_bits == 0 || c.s2_bits == 0 || c.s1_bits > 16 || c.s2_bits > 16 {
            return Err("s1_bits/s2_bits must be in 1..=16".into());
        }
        let (v1, v2) = (1usize << c.s1_bits, 1usize << c.s2_bits);
        let mut ropes = Vec::new();
        let mut layers = Vec::new();
        for l in 0..c.n_layers {
            layers.push(Block::load(
                src,
                &format!("transformer.{l}"),
                d,
                c.n_heads,
                c.ff_dim,
                fmt,
                &mut ropes,
            )?);
        }
        let lin = |n: &str, o: usize, i: usize| -> Result<Linear, String> {
            Ok(Linear::pack(
                &vec_of(src, &format!("{n}.weight"), o * i)?,
                o,
                i,
                Some(vec_of(src, &format!("{n}.bias"), o)?),
                fmt,
            ))
        };
        let tn = [
            "minute_embed",
            "hour_embed",
            "weekday_embed",
            "day_embed",
            "month_embed",
        ];
        let mut time: Vec<Vec<f32>> = Vec::new();
        for (i, n) in tn.iter().enumerate() {
            let a = vec_of(src, &format!("time_emb.{n}.weight"), TIME_SIZES[i] * d);
            let t = match a {
                Ok(t) => t,
                Err(_) => vec_of(src, &format!("time_emb.{n}.emb.weight"), TIME_SIZES[i] * d)?,
            };
            time.push(t);
        }
        let time: [Vec<f32>; NS] = time.try_into().map_err(|_| "time embeddings".to_string())?;
        let cp = "dep_layer.cross_attn";
        if d % DEP_HEADS != 0 {
            return Err("d_model not divisible by the dependency layer's 4 heads".into());
        }
        let (wk, wv) = (
            vec_of(src, &format!("{cp}.k_proj.weight"), d * d)?,
            vec_of(src, &format!("{cp}.v_proj.weight"), d * d)?,
        );
        let (bk, bv) = (
            vec_of(src, &format!("{cp}.k_proj.bias"), d)?,
            vec_of(src, &format!("{cp}.v_proj.bias"), d)?,
        );
        let dep = Cross {
            q: lin(&format!("{cp}.q_proj"), d, d)?,
            kv: Linear::pack(&[wk, wv].concat(), 2 * d, d, Some([bk, bv].concat()), fmt),
            o: lin(&format!("{cp}.out_proj"), d, d)?,
            norm: vec_of(src, "dep_layer.norm.weight", d)?,
        };
        Ok(Self {
            cfg: c.clone(),
            layers,
            norm: vec_of(src, "norm.weight", d)?,
            emb_s1: vec_of(src, "embedding.emb_s1.weight", v1 * d)?,
            emb_s2: vec_of(src, "embedding.emb_s2.weight", v2 * d)?,
            fusion: lin("embedding.fusion_proj", d, 2 * d)?,
            time,
            proj_s1: lin("head.proj_s1", v1, d)?,
            proj_s2: lin("head.proj_s2", v2, d)?,
            dep,
        })
    }

    fn bytes(&self) -> usize {
        self.layers.iter().map(Block::bytes).sum::<usize>()
            + self.fusion.bytes()
            + self.proj_s1.bytes()
            + self.proj_s2.bytes()
            + self.dep.q.bytes()
            + self.dep.kv.bytes()
            + self.dep.o.bytes()
            + (self.emb_s1.len()
                + self.emb_s2.len()
                + self.time.iter().map(Vec::len).sum::<usize>())
                * 4
    }

    /// Token + temporal embedding of `m` rows.
    fn embed_rows(&self, s1: &[u16], s2: &[u16], stamps: &[f32], m: usize) -> Vec<f32> {
        let d = self.cfg.d_model;
        let sc = (d as f64).sqrt() as f32;
        let (v1, v2) = (self.emb_s1.len() / d.max(1), self.emb_s2.len() / d.max(1));
        let mut cat = vec![0f32; m * 2 * d];
        cat.par_chunks_mut(2 * d).enumerate().for_each(|(i, r)| {
            let (a, b) = (
                (s1[i] as usize).min(v1.saturating_sub(1)),
                (s2[i] as usize).min(v2.saturating_sub(1)),
            );
            for j in 0..d {
                r[j] = self.emb_s1[a * d + j] * sc;
                r[d + j] = self.emb_s2[b * d + j] * sc;
            }
        });
        let mut x = vec![0f32; m * d];
        self.fusion.apply(&cat, m, &mut x);
        x.par_chunks_mut(d).enumerate().for_each(|(i, r)| {
            let st = &stamps[i * NS..(i + 1) * NS];
            let ix: [usize; NS] = std::array::from_fn(|f| stamp_index(st[f], TIME_SIZES[f]));
            for j in 0..d {
                // reference order: hour + weekday + day + month + minute
                let t = (((self.time[1][ix[1] * d + j] + self.time[2][ix[2] * d + j])
                    + self.time[3][ix[3] * d + j])
                    + self.time[4][ix[4] * d + j])
                    + self.time[0][ix[0] * d + j];
                r[j] += t;
            }
        });
        x
    }

    /// s2 logits for the last row: `proj_s2(RMSNorm(h_last + cross_attn(query = emb_s1[t1]; keys/values = `kc`/`vc`)))`.
    fn s2_logits(
        &self,
        h_last: &[f32],
        t1: usize,
        kc: &[f32],
        vc: &[f32],
        klen: usize,
    ) -> Vec<f32> {
        let d = self.cfg.d_model;
        let t1 = t1.min((self.emb_s1.len() / d.max(1)).saturating_sub(1));
        let e = &self.emb_s1[t1 * d..(t1 + 1) * d];
        let mut q = vec![0f32; d];
        self.dep.q.apply(e, 1, &mut q);
        let hd = d / DEP_HEADS;
        let mut att = vec![0f32; d];
        attend_row(
            &q,
            kc,
            vc,
            klen,
            DEP_HEADS,
            1.0 / (hd as f32).sqrt(),
            &mut att,
        );
        let mut o = vec![0f32; d];
        self.dep.o.apply(&att, 1, &mut o);
        let sum: Vec<f32> = h_last.iter().zip(&o).map(|(a, b)| a + b).collect();
        let mut x2 = vec![0f32; d];
        rms_norm(&sum, &self.dep.norm, RMS_EPS, &mut x2);
        let mut lg = vec![0f32; 1 << self.cfg.s2_bits];
        self.proj_s2.apply(&x2, 1, &mut lg);
        lg
    }
}

// =================================================================================================================
// sampling
// =================================================================================================================

/// Reference `top_k_top_p_filtering` (top-k wins over top-p, ties at the k-th value are kept; the nucleus keeps the first
/// token above the threshold), applied to a logits row in place with `-inf` as the filter value.
pub fn filter_logits(logits: &mut [f32], top_k: usize, top_p: f32) {
    let n = logits.len();
    if n == 0 {
        return;
    }
    if top_k > 0 {
        let k = top_k.min(n);
        let mut s: Vec<f32> = logits.to_vec();
        s.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let kth = s[k - 1];
        for v in logits.iter_mut() {
            if *v < kth {
                *v = f32::NEG_INFINITY;
            }
        }
        return;
    }
    if top_p < 1.0 {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let mut p: Vec<f32> = idx.iter().map(|&i| logits[i]).collect();
        softmax(&mut p);
        let mut cum = 0f32;
        let mut remove_prev = false;
        for (r, &i) in idx.iter().enumerate() {
            cum += p[r];
            let remove_here = cum > top_p;
            if r > 0 && remove_prev {
                logits[i] = f32::NEG_INFINITY;
            }
            remove_prev = remove_here;
        }
    }
}

fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Uniform `[0, 1)` from a counter-based generator.
fn uniform(seed: u64, key: u64, sample: usize, step: usize, stage: usize) -> f64 {
    let mut z = mix64(seed);
    for v in [key, sample as u64, step as u64, stage as u64] {
        z = mix64(z ^ v.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    }
    (z >> 11) as f64 / (1u64 << 53) as f64
}

fn argmax(l: &[f32]) -> usize {
    let mut best = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in l.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best
}

/// `top1 - top2` of a logits row.
fn gap(l: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &v in l {
        if v > a {
            b = a;
            a = v;
        } else if v > b {
            b = v;
        }
    }
    a - b
}

/// Reference `sample_from_logits` on one row.
pub fn sample_token(
    logits: &[f32],
    cfg: &Cfg,
    key: u64,
    sample: usize,
    step: usize,
    stage: usize,
) -> usize {
    if cfg.top_k == 1 || !(cfg.temperature > 0.0) || !cfg.temperature.is_finite() {
        return argmax(logits);
    }
    let mut l: Vec<f32> = logits.iter().map(|v| v / cfg.temperature).collect();
    filter_logits(&mut l, cfg.top_k, cfg.top_p);
    softmax(&mut l);
    let u = uniform(cfg.seed, key, sample, step, stage);
    let mut c = 0f64;
    let mut last = 0;
    for (i, &p) in l.iter().enumerate() {
        if p > 0.0 {
            last = i;
        }
        c += f64::from(p);
        if u < c {
            return i;
        }
    }
    last
}

// =================================================================================================================
// public API
// =================================================================================================================

/// Forecast options. `Default` is the greedy configuration of the reference regression test
/// (`T=1.0, top_k=1, top_p=1.0, sample_count=1, max_context=512, clip=5`).
#[derive(Clone, Debug)]
pub struct Cfg {
    /// Transformer context window (tokens).
    pub max_context: usize,
    /// Normalised-input clip.
    pub clip: f32,
    /// Sampling temperature (`<= 0` means greedy).
    pub temperature: f32,
    /// Top-k (`1` = greedy, `0` = off).
    pub top_k: usize,
    /// Nucleus threshold (used only when `top_k == 0`).
    pub top_p: f32,
    /// Independent sample paths averaged in feature space (greedy decoding computes it once).
    pub sample_count: usize,
    /// Seed of the counter-based sampler.
    pub seed: u64,
    /// Use the exact KV cache while the window does not slide (identical results to full recompute up to f32 rounding).
    pub kv_cache: bool,
    /// Most recent context rows sent through the tokenizer encoder (see module docs).
    pub max_encode: usize,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            max_context: 512,
            clip: 5.0,
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            sample_count: 1,
            seed: 0,
            kv_cache: true,
            max_encode: 4096,
        }
    }
}

/// One series to forecast.
#[derive(Clone, Copy, Debug)]
pub struct Input<'a> {
    /// Context features `[T][6]` row-major: `open high low close volume amount`.
    pub x: &'a [f32],
    /// Temporal stamps `[(T + H)][5]` row-major (`minute hour weekday day month`): the context's, then the horizon's.
    pub stamp: &'a [f32],
    /// Distinguishes sampling streams between items (irrelevant for greedy decoding).
    pub key: u64,
}

/// A forecast.
#[derive(Clone, Debug, Default)]
pub struct Forecast {
    /// De-normalised forecast `[H][6]` row-major.
    pub rows: Vec<f32>,
    /// Generated coarse tokens (first sample path) `[H]`.
    pub s1: Vec<u16>,
    /// Generated fine tokens (first sample path) `[H]`.
    pub s2: Vec<u16>,
    /// Per generated step `[top1 - top2 logit gap of s1, same for s2]` along the first sample path (small gaps are where
    /// a different float summation order could flip a greedy token).
    pub margins: Vec<[f32; 2]>,
    /// Context values that were non-finite or `|x| > 1e15` and were repaired.
    pub repaired: usize,
    /// Whether the context was cut to `max_encode` rows.
    pub truncated: bool,
}

/// Why a series could not be forecast.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KronosError {
    /// The context has no rows.
    EmptyContext,
    /// `x` is not a multiple of 6 values, or `stamp` has fewer than `(T + H) * 5` values.
    BadShape(String),
}

impl std::fmt::Display for KronosError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyContext => write!(f, "empty context"),
            Self::BadShape(s) => write!(f, "bad shape: {s}"),
        }
    }
}

impl std::error::Error for KronosError {}

/// numpy `np.mean(x, 0)` / `np.std(x, 0)` for an F-ordered float32 `[T][6]` array (the layout of the reference's
/// `DataFrame.values`), i.e. per-column pairwise float32 sums.
pub fn col_stats(x: &[f32], t: usize) -> ([f32; NF], [f32; NF]) {
    let mut mean = [0f32; NF];
    let mut std = [0f32; NF];
    if t == 0 {
        return (mean, std);
    }
    for c in 0..NF {
        let col: Vec<f32> = (0..t).map(|r| x[r * NF + c]).collect();
        let m = np_pairwise_sum(&col) / t as f32;
        let sq: Vec<f32> = col.iter().map(|v| (v - m) * (v - m)).collect();
        mean[c] = m;
        std[c] = (np_pairwise_sum(&sq) / t as f32).sqrt();
    }
    (mean, std)
}

/// Result of [`normalize`].
pub struct Norm {
    /// Normalised, clipped rows `[T][6]`.
    pub xn: Vec<f32>,
    /// Column means (f32, numpy order).
    pub mean: [f32; NF],
    /// Column standard deviations (f32, numpy order).
    pub std: [f32; NF],
    /// Values repaired by [`Cfg`]-independent sanitisation (non-finite or `|x| > 1e15`).
    pub repaired: usize,
}

/// `KronosPredictor.predict` preprocessing: sanitise, per-column f32 mean/std, `(x - mean) / (std + 1e-5)`, clip `+-clip`.
pub fn normalize(x: &[f32], t: usize, clip: f32) -> Norm {
    let t = t.min(x.len() / NF);
    let (x, repaired) = sanitize(x, t);
    let (mean, std) = col_stats(&x, t);
    let clip = if clip.is_finite() && clip > 0.0 {
        clip
    } else {
        5.0
    };
    let mut xn = vec![0f32; t * NF];
    for r in 0..t {
        for c in 0..NF {
            xn[r * NF + c] = ((x[r * NF + c] - mean[c]) / (std[c] + STD_EPS)).clamp(-clip, clip);
        }
    }
    Norm {
        xn,
        mean,
        std,
        repaired,
    }
}

/// `open high low close [volume amount]` -> the `[T][6]` feature layout of `KronosPredictor.predict`: missing volume
/// becomes 0 (and amount 0), missing amount becomes `volume * mean(open, high, low, close)` (computed in f64 like pandas).
pub fn features_from_ohlc(
    ohlc: &[[f32; 4]],
    volume: Option<&[f32]>,
    amount: Option<&[f32]>,
) -> Vec<f32> {
    let mut x = Vec::with_capacity(ohlc.len() * NF);
    for (i, p) in ohlc.iter().enumerate() {
        let vol = volume.and_then(|v| v.get(i)).copied();
        let amt = match (amount.and_then(|a| a.get(i)).copied(), vol) {
            (Some(a), _) => a,
            (None, Some(v)) => {
                (f64::from(v)
                    * ((f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2]) + f64::from(p[3]))
                        / 4.0)) as f32
            }
            (None, None) => 0.0,
        };
        x.extend_from_slice(p);
        x.push(vol.unwrap_or(0.0));
        x.push(amt);
    }
    x
}

/// `[minute, hour, weekday (Monday = 0), day, month]` of a UTC unix timestamp (seconds).
pub fn stamp_from_unix(secs: i64) -> [f32; NS] {
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let (hour, minute) = (sod / 3600, (sod % 3600) / 60);
    let weekday = (days + 3).rem_euclid(7);
    // civil from days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let _ = era;
    [
        minute as f32,
        hour as f32,
        weekday as f32,
        day as f32,
        month as f32,
    ]
}

/// The loaded Kronos tokenizer + transformer.
pub struct Kronos {
    tok: Tokenizer,
    model: Model,
    fmt: WeightFormat,
}

fn sanitize(x: &[f32], t: usize) -> (Vec<f32>, usize) {
    let mut y = x[..t * NF].to_vec();
    let mut repaired = 0usize;
    for c in 0..NF {
        let valid = |v: f32| v.is_finite() && v.abs() <= MAX_ABS;
        let first = (0..t)
            .map(|r| y[r * NF + c])
            .find(|&v| valid(v))
            .unwrap_or(0.0);
        let mut last = first;
        for r in 0..t {
            let v = y[r * NF + c];
            if valid(v) {
                last = v;
            } else {
                y[r * NF + c] = last;
                repaired += 1;
            }
        }
    }
    (y, repaired)
}

impl Kronos {
    /// Load from in-memory sources (tests) or files.
    pub fn from_sources(
        model_src: &dyn Source,
        mc: &ModelCfg,
        tok_src: &dyn Source,
        tc: &TokCfg,
        fmt: WeightFormat,
    ) -> Result<Self, String> {
        if mc.s1_bits != tc.s1_bits || mc.s2_bits != tc.s2_bits {
            return Err("model and tokenizer disagree on s1_bits/s2_bits".into());
        }
        Ok(Self {
            tok: Tokenizer::load(tok_src, tc, fmt)?,
            model: Model::load(model_src, mc, fmt)?,
            fmt,
        })
    }

    /// Load `Kronos-*` and `Kronos-Tokenizer-*` directories (each holding `config.json` + `model.safetensors`).
    pub fn load(model_dir: &str, tokenizer_dir: &str, fmt: WeightFormat) -> Result<Self, String> {
        let rd = |d: &str| {
            std::fs::read_to_string(format!("{d}/config.json"))
                .map_err(|e| format!("{d}/config.json: {e}"))
        };
        let mc = ModelCfg::from_json(&rd(model_dir)?)?;
        let tc = TokCfg::from_json(&rd(tokenizer_dir)?)?;
        let ms = st::Reader::open(model_dir)?;
        let ts = st::Reader::open(tokenizer_dir)?;
        Self::from_sources(&ms, &mc, &ts, &tc, fmt)
    }

    /// Resident bytes of all weights (matrices, embeddings, biases).
    pub fn weight_bytes(&self) -> usize {
        self.tok.bytes() + self.model.bytes()
    }

    /// The weight format this model was loaded with.
    pub fn format(&self) -> WeightFormat {
        self.fmt
    }

    /// `(vocab_s1, vocab_s2)`.
    pub fn vocab(&self) -> (usize, usize) {
        (1 << self.model.cfg.s1_bits, 1 << self.model.cfg.s2_bits)
    }

    /// Wall-clock seconds per phase of one transformer block, summed over all blocks, for one full-window forward of `m` rows
    /// (what each sliding-window decode step costs): `[norm, qkv gemm, rope, attention, out gemm, residual+norm, w13 gemm,
    /// silu, w2 gemm+residual]`, plus the time of the whole embedding+blocks+final norm in the last slot.
    pub fn profile_window(&self, m: usize) -> ([f64; 9], f64) {
        let d = self.model.cfg.d_model;
        let s1 = vec![1u16; m];
        let s2 = vec![2u16; m];
        let st: Vec<f32> = (0..m * NS).map(|i| (i % 7) as f32).collect();
        let t0 = std::time::Instant::now();
        let mut x = self.model.embed_rows(&s1, &s2, &st, m);
        let mut prof = [0f64; 9];
        let mut kvs: Vec<Kv> = self
            .model
            .layers
            .iter()
            .map(|_| Kv::new(m, d, self.model.cfg.n_heads))
            .collect();
        for (b, kv) in self.model.layers.iter().zip(kvs.iter_mut()) {
            b.forward_p(&mut x, m, 0, kv, Some(&mut prof));
        }
        (prof, t0.elapsed().as_secs_f64())
    }

    /// Tokenizer encode of normalised rows `[l][6]`, returning every intermediate stage.
    pub fn debug_encode(&self, x_norm: &[f32], l: usize) -> EncTrace {
        let mut t = EncTrace {
            embed: Vec::new(),
            layers: Vec::new(),
            z: Vec::new(),
            s1: Vec::new(),
            s2: Vec::new(),
        };
        self.tok.encode(x_norm, l, Some(&mut t));
        t
    }

    /// Tokenizer decode of a token window, returning every intermediate stage.
    pub fn debug_decode(&self, s1: &[u16], s2: &[u16]) -> DecTrace {
        let mut t = DecTrace {
            pq: Vec::new(),
            layers: Vec::new(),
            out: Vec::new(),
        };
        self.tok.decode(s1, s2, Some(&mut t));
        t
    }

    /// Run the autoregressive loop with the tokens of `path_s1/path_s2` forced at every step (teacher forcing along the
    /// reference's own greedy path) and return the logits the model produced at each step. `s1`/`s2` are the encoded
    /// context tokens, `stamps` `[(L + H)][5]`.
    pub fn trace_decode(
        &self,
        s1: &[u16],
        s2: &[u16],
        stamps: &[f32],
        path_s1: &[u16],
        path_s2: &[u16],
        max_context: usize,
        use_cache: bool,
    ) -> StepTrace {
        let h = path_s1.len().min(path_s2.len());
        let mut t = StepTrace::default();
        let (mut a, mut b) = (s1.to_vec(), s2.to_vec());
        let mut chooser = |step: usize, stage: usize, _l: &[f32]| -> usize {
            if stage == 0 {
                path_s1[step] as usize
            } else {
                path_s2[step] as usize
            }
        };
        self.decode_loop(
            &mut a,
            &mut b,
            stamps,
            h,
            max_context.max(1),
            use_cache,
            &mut chooser,
            Some(&mut t),
        );
        t
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_loop(
        &self,
        s1: &mut Vec<u16>,
        s2: &mut Vec<u16>,
        stamps: &[f32],
        horizon: usize,
        maxc: usize,
        use_cache: bool,
        chooser: &mut dyn FnMut(usize, usize, &[f32]) -> usize,
        mut trace: Option<&mut StepTrace>,
    ) {
        let m = &self.model;
        let d = m.cfg.d_model;
        let l0 = s1.len();
        let cap = (l0 + horizon).min(maxc).max(1);
        let mut kvs: Vec<Kv> = (0..m.layers.len())
            .map(|_| Kv::new(cap, d, m.cfg.n_heads))
            .collect();
        let mut kc = vec![0f32; cap * d];
        let mut vc = vec![0f32; cap * d];
        let mut cached = 0usize;
        for i in 0..horizon {
            let cur = l0 + i;
            let incremental = use_cache && cur <= maxc;
            let (start, pos0) = if incremental {
                (cached, cached)
            } else {
                (cur - cur.min(maxc), 0)
            };
            let rows = cur - start;
            let mut x = m.embed_rows(
                &s1[start..cur],
                &s2[start..cur],
                &stamps[start * NS..cur * NS],
                rows,
            );
            for (li, b) in m.layers.iter().enumerate() {
                b.forward(&mut x, rows, pos0, &mut kvs[li]);
                if i == 0 {
                    if let Some(t) = trace.as_deref_mut() {
                        t.layers.push(x.clone());
                    }
                }
            }
            x.par_chunks_mut(d).for_each(|r| {
                let src = r.to_vec();
                rms_norm(&src, &m.norm, RMS_EPS, r);
            });
            if i == 0 {
                if let Some(t) = trace.as_deref_mut() {
                    t.ctx0 = x.clone();
                }
            }
            let mut kv = vec![0f32; rows * 2 * d];
            m.dep.kv.apply(&x, rows, &mut kv);
            for r in 0..rows {
                kc[(pos0 + r) * d..(pos0 + r + 1) * d]
                    .copy_from_slice(&kv[r * 2 * d..r * 2 * d + d]);
                vc[(pos0 + r) * d..(pos0 + r + 1) * d]
                    .copy_from_slice(&kv[r * 2 * d + d..(r + 1) * 2 * d]);
            }
            if incremental {
                cached = cur;
            }
            let klen = pos0 + rows;
            let h_last = &x[(rows - 1) * d..rows * d];
            let mut l1 = vec![0f32; 1 << m.cfg.s1_bits];
            m.proj_s1.apply(h_last, 1, &mut l1);
            let t1 = chooser(i, 0, &l1);
            let l2 = m.s2_logits(h_last, t1, &kc, &vc, klen);
            let t2 = chooser(i, 1, &l2);
            if let Some(t) = trace.as_deref_mut() {
                t.s1_logits.push(l1);
                t.s2_logits.push(l2);
            }
            s1.push(t1 as u16);
            s2.push(t2 as u16);
        }
    }

    /// Decode the last `h` generated rows from the token sequence (blocks of at most `maxc` rows, each over the window
    /// ending at that block; for `h <= maxc` this is the reference's single final decode).
    fn decode_generated(
        &self,
        s1: &[u16],
        s2: &[u16],
        l0: usize,
        h: usize,
        maxc: usize,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(h * NF);
        let mut b0 = 0;
        while b0 < h {
            let b1 = (b0 + maxc).min(h);
            let e = l0 + b1;
            let ws = e - e.min(maxc);
            let z = self.tok.decode(&s1[ws..e], &s2[ws..e], None);
            let w = e - ws;
            out.extend_from_slice(&z[(w - (b1 - b0)) * NF..w * NF]);
            b0 = b1;
        }
        out
    }

    fn forecast_one(
        &self,
        inp: &Input,
        horizon: usize,
        cfg: &Cfg,
    ) -> Result<Forecast, KronosError> {
        if inp.x.len() % NF != 0 {
            return Err(KronosError::BadShape(format!(
                "x has {} values, not a multiple of {NF}",
                inp.x.len()
            )));
        }
        let t = inp.x.len() / NF;
        if t == 0 {
            return Err(KronosError::EmptyContext);
        }
        if horizon > MAX_HORIZON {
            return Err(KronosError::BadShape(format!(
                "horizon {horizon} exceeds MAX_HORIZON {MAX_HORIZON}"
            )));
        }
        let need = (t + horizon) * NS;
        if inp.stamp.len() < need {
            return Err(KronosError::BadShape(format!(
                "stamp has {} values, need {need} ((T+H)*{NS})",
                inp.stamp.len()
            )));
        }
        if horizon == 0 {
            return Ok(Forecast::default());
        }
        let Norm {
            xn,
            mean,
            std,
            repaired,
        } = normalize(inp.x, t, cfg.clip);
        let keep = t.min(cfg.max_encode.max(1));
        let off = t - keep;
        let (e1, e2) = self.tok.encode(&xn[off * NF..], keep, None);
        let maxc = cfg.max_context.max(1);
        let stamps = &inp.stamp[off * NS..(t + horizon) * NS];
        let greedy = cfg.top_k == 1 || !(cfg.temperature > 0.0) || !cfg.temperature.is_finite();
        let samples = if greedy { 1 } else { cfg.sample_count.max(1) };
        let mut acc = vec![0f32; horizon * NF];
        let (mut g1, mut g2) = (Vec::new(), Vec::new());
        let mut margins: Vec<[f32; 2]> = Vec::new();
        for s in 0..samples {
            let (mut a, mut b) = (e1.clone(), e2.clone());
            let mut chooser = |step: usize, stage: usize, l: &[f32]| {
                if s == 0 {
                    if stage == 0 {
                        margins.push([gap(l), 0.0]);
                    } else if let Some(m) = margins.last_mut() {
                        m[1] = gap(l);
                    }
                }
                sample_token(l, cfg, inp.key, s, step, stage)
            };
            self.decode_loop(
                &mut a,
                &mut b,
                stamps,
                horizon,
                maxc,
                cfg.kv_cache,
                &mut chooser,
                None,
            );
            let z = self.decode_generated(&a, &b, keep, horizon, maxc);
            for (o, v) in acc.iter_mut().zip(&z) {
                *o += *v;
            }
            if s == 0 {
                g1 = a[keep..].to_vec();
                g2 = b[keep..].to_vec();
            }
        }
        let n = samples as f32;
        let mut rows = vec![0f32; horizon * NF];
        for r in 0..horizon {
            for c in 0..NF {
                rows[r * NF + c] = (acc[r * NF + c] / n) * (std[c] + STD_EPS) + mean[c];
            }
        }
        Ok(Forecast {
            rows,
            s1: g1,
            s2: g2,
            margins,
            repaired,
            truncated: off > 0,
        })
    }

    /// Forecast every input `horizon` steps ahead. Items are independent: results do not depend on which other items are in
    /// the call, nor on the thread count.
    pub fn forecast(
        &self,
        inputs: &[Input],
        horizon: usize,
        cfg: &Cfg,
    ) -> Vec<Result<Forecast, KronosError>> {
        inputs
            .par_iter()
            .map(|i| self.forecast_one(i, horizon, cfg))
            .collect()
    }

    /// Tokenizer encode of a raw (un-normalised) context exactly as `forecast` prepares it (sanitise, z-score, clip).
    pub fn encode_context(
        &self,
        x: &[f32],
        cfg: &Cfg,
    ) -> Result<(Vec<u16>, Vec<u16>), KronosError> {
        if x.len() % NF != 0 || x.is_empty() {
            return Err(KronosError::EmptyContext);
        }
        let t = x.len() / NF;
        let n = normalize(x, t, cfg.clip);
        let keep = t.min(cfg.max_encode.max(1));
        Ok(self.tok.encode(&n.xn[(t - keep) * NF..], keep, None))
    }
}

// =================================================================================================================
// CSV / timestamp helpers (the regression data format: `timestamps,open,high,low,close,volume,amount`)
// =================================================================================================================

/// Days since 1970-01-01 of a proleptic-Gregorian civil date (Howard Hinnant's algorithm).
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Unix seconds of `YYYY-MM-DD HH:MM:SS` (UTC); `None` if malformed.
pub fn parse_timestamp(s: &str) -> Option<i64> {
    let s = s.trim();
    let (date, time) = s.split_once([' ', 'T'])?;
    let mut d = date.split('-');
    let (y, mo, da) = (
        d.next()?.parse::<i64>().ok()?,
        d.next()?.parse::<i64>().ok()?,
        d.next()?.parse::<i64>().ok()?,
    );
    let mut t = time.split(':');
    let (h, mi) = (
        t.next()?.parse::<i64>().ok()?,
        t.next()?.parse::<i64>().ok()?,
    );
    let se = t.next().map_or(Some(0), |v| {
        v.split('.').next().and_then(|x| x.parse::<i64>().ok())
    })?;
    if !(1..=12).contains(&mo)
        || !(1..=31).contains(&da)
        || !(0..24).contains(&h)
        || !(0..60).contains(&mi)
        || !(0..61).contains(&se)
    {
        return None;
    }
    Some(days_from_civil(y, mo, da) * 86_400 + h * 3600 + mi * 60 + se)
}

/// A loaded K-line CSV.
pub struct Kline {
    /// `[N][6]` row-major `open high low close volume amount` (parsed as f64, stored as f32 like pandas `astype`).
    pub x: Vec<f32>,
    /// `[N][5]` row-major stamps `minute hour weekday day month`.
    pub stamp: Vec<f32>,
    /// Number of rows.
    pub n: usize,
}

/// Read a K-line CSV with a header containing `timestamps,open,high,low,close,volume,amount`.
pub fn load_kline_csv(path: &str) -> Result<Kline, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut lines = text.lines();
    let head: Vec<&str> = lines
        .next()
        .ok_or("empty csv")?
        .split(',')
        .map(str::trim)
        .collect();
    let col = |n: &str| {
        head.iter()
            .position(|h| *h == n)
            .ok_or_else(|| format!("{path}: no column `{n}`"))
    };
    let ct = col("timestamps")?;
    let mut cf = [0usize; 6];
    for (i, n) in ["open", "high", "low", "close", "volume", "amount"]
        .iter()
        .enumerate()
    {
        cf[i] = col(n)?;
    }
    let (mut x, mut stamp, mut n) = (Vec::new(), Vec::new(), 0usize);
    for (ln, l) in lines.enumerate() {
        if l.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = l.split(',').collect();
        let ts = f
            .get(ct)
            .and_then(|s| parse_timestamp(s))
            .ok_or_else(|| format!("{path}:{}: bad timestamp", ln + 2))?;
        for &c in &cf {
            let v: f64 = f
                .get(c)
                .and_then(|s| s.trim().parse().ok())
                .ok_or_else(|| format!("{path}:{}: bad number in column {c}", ln + 2))?;
            x.push(v as f32);
        }
        stamp.extend_from_slice(&stamp_from_unix(ts));
        n += 1;
    }
    Ok(Kline { x, stamp, n })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(s: &mut u64) -> f32 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    }

    /// Random tiny checkpoint with the exact tensor names/shapes of the real ones.
    fn tiny() -> (
        HashMap<String, (Vec<usize>, Vec<f32>)>,
        ModelCfg,
        HashMap<String, (Vec<usize>, Vec<f32>)>,
        TokCfg,
    ) {
        let mut s = 7u64;
        let mc = ModelCfg {
            d_model: 32,
            n_heads: 4,
            n_layers: 2,
            ff_dim: 48,
            s1_bits: 3,
            s2_bits: 3,
        };
        let tc = TokCfg {
            d_in: 6,
            d_model: 16,
            n_heads: 2,
            ff_dim: 24,
            n_enc_layers: 3,
            n_dec_layers: 3,
            s1_bits: 3,
            s2_bits: 3,
        };
        let mut mw: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let mut tw: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let mut put = |m: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
                       n: &str,
                       shape: &[usize],
                       scale: f32,
                       base: f32,
                       s: &mut u64| {
            let len: usize = shape.iter().product();
            m.insert(
                n.to_string(),
                (
                    shape.to_vec(),
                    (0..len).map(|_| base + scale * rnd(s)).collect(),
                ),
            );
        };
        let block = |m: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
                     p: &str,
                     d: usize,
                     heads: usize,
                     ff: usize,
                     s: &mut u64,
                     put: &mut dyn FnMut(
            &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
            &str,
            &[usize],
            f32,
            f32,
            &mut u64,
        )| {
            for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                put(
                    m,
                    &format!("{p}.self_attn.{n}.weight"),
                    &[d, d],
                    0.3,
                    0.0,
                    s,
                );
                put(m, &format!("{p}.self_attn.{n}.bias"), &[d], 0.1, 0.0, s);
            }
            let hd = d / heads;
            let inv: Vec<f32> = (0..hd / 2)
                .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / hd as f32))
                .collect();
            m.insert(
                format!("{p}.self_attn.rotary.inv_freq"),
                (vec![hd / 2], inv),
            );
            put(m, &format!("{p}.ffn.w1.weight"), &[ff, d], 0.3, 0.0, s);
            put(m, &format!("{p}.ffn.w3.weight"), &[ff, d], 0.3, 0.0, s);
            put(m, &format!("{p}.ffn.w2.weight"), &[d, ff], 0.3, 0.0, s);
            put(m, &format!("{p}.norm1.weight"), &[d], 0.2, 1.0, s);
            put(m, &format!("{p}.norm2.weight"), &[d], 0.2, 1.0, s);
        };
        let d = mc.d_model;
        for l in 0..mc.n_layers {
            block(
                &mut mw,
                &format!("transformer.{l}"),
                d,
                mc.n_heads,
                mc.ff_dim,
                &mut s,
                &mut put,
            );
        }
        let cp = "dep_layer.cross_attn";
        for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            put(
                &mut mw,
                &format!("{cp}.{n}.weight"),
                &[d, d],
                0.3,
                0.0,
                &mut s,
            );
            put(&mut mw, &format!("{cp}.{n}.bias"), &[d], 0.1, 0.0, &mut s);
        }
        put(&mut mw, "dep_layer.norm.weight", &[d], 0.2, 1.0, &mut s);
        put(&mut mw, "norm.weight", &[d], 0.2, 1.0, &mut s);
        put(
            &mut mw,
            "embedding.emb_s1.weight",
            &[8, d],
            0.5,
            0.0,
            &mut s,
        );
        put(
            &mut mw,
            "embedding.emb_s2.weight",
            &[8, d],
            0.5,
            0.0,
            &mut s,
        );
        put(
            &mut mw,
            "embedding.fusion_proj.weight",
            &[d, 2 * d],
            0.2,
            0.0,
            &mut s,
        );
        put(
            &mut mw,
            "embedding.fusion_proj.bias",
            &[d],
            0.1,
            0.0,
            &mut s,
        );
        for (i, n) in [
            "minute_embed",
            "hour_embed",
            "weekday_embed",
            "day_embed",
            "month_embed",
        ]
        .iter()
        .enumerate()
        {
            put(
                &mut mw,
                &format!("time_emb.{n}.weight"),
                &[TIME_SIZES[i], d],
                0.4,
                0.0,
                &mut s,
            );
        }
        put(&mut mw, "head.proj_s1.weight", &[8, d], 0.4, 0.0, &mut s);
        put(&mut mw, "head.proj_s1.bias", &[8], 0.1, 0.0, &mut s);
        put(&mut mw, "head.proj_s2.weight", &[8, d], 0.4, 0.0, &mut s);
        put(&mut mw, "head.proj_s2.bias", &[8], 0.1, 0.0, &mut s);
        let td = tc.d_model;
        for l in 0..2 {
            block(
                &mut tw,
                &format!("encoder.{l}"),
                td,
                tc.n_heads,
                tc.ff_dim,
                &mut s,
                &mut put,
            );
            block(
                &mut tw,
                &format!("decoder.{l}"),
                td,
                tc.n_heads,
                tc.ff_dim,
                &mut s,
                &mut put,
            );
        }
        for (n, o, i) in [
            ("embed", td, 6),
            ("quant_embed", 6, td),
            ("post_quant_embed", td, 6),
            ("head", 6, td),
        ] {
            put(&mut tw, &format!("{n}.weight"), &[o, i], 0.5, 0.0, &mut s);
            put(&mut tw, &format!("{n}.bias"), &[o], 0.1, 0.0, &mut s);
        }
        (mw, mc, tw, tc)
    }

    fn series(t: usize, h: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut s = seed;
        let mut x = Vec::new();
        let mut p = 10.0f32;
        for _ in 0..t {
            p += rnd(&mut s);
            x.extend_from_slice(&[
                p,
                p + 0.2,
                p - 0.2,
                p + 0.05,
                100.0 + 10.0 * rnd(&mut s),
                1000.0 + 50.0 * rnd(&mut s),
            ]);
        }
        let mut st = Vec::new();
        for i in 0..t + h {
            st.extend_from_slice(&stamp_from_unix(1_700_000_000 + 300 * i as i64));
        }
        (x, st)
    }

    #[test]
    fn packed_gemm_matches_naive() {
        let mut s = 3u64;
        for (n_out, n_in, m) in [
            (5usize, 7usize, 1usize),
            (20, 33, 13),
            (70, 64, 6),
            (130, 9, 17),
            (70, 33, 50),
            (37, 64, 100),
        ] {
            let w: Vec<f32> = (0..n_out * n_in).map(|_| rnd(&mut s)).collect();
            let b: Vec<f32> = (0..n_out).map(|_| rnd(&mut s)).collect();
            let a: Vec<f32> = (0..m * n_in).map(|_| rnd(&mut s)).collect();
            let lin = Linear::pack(&w, n_out, n_in, Some(b.clone()), WeightFormat::F32);
            let mut out = vec![0f32; m * n_out];
            lin.apply(&a, m, &mut out);
            for r in 0..m {
                for o in 0..n_out {
                    let want: f64 = (0..n_in)
                        .map(|k| f64::from(a[r * n_in + k]) * f64::from(w[o * n_in + k]))
                        .sum::<f64>()
                        + f64::from(b[o]);
                    assert!(
                        (f64::from(out[r * n_out + o]) - want).abs() < 1e-4,
                        "{n_out}x{n_in} m={m} r={r} o={o}"
                    );
                }
            }
        }
    }

    #[test]
    fn pairwise_sum_matches_sequential_on_small_and_is_close_on_large() {
        let a: Vec<f32> = (0..7).map(|i| i as f32 * 0.5).collect();
        assert_eq!(np_pairwise_sum(&a), 10.5);
        let mut s = 1u64;
        let big: Vec<f32> = (0..1000).map(|_| rnd(&mut s) + 3.0).collect();
        let exact: f64 = big.iter().map(|&v| f64::from(v)).sum();
        assert!((f64::from(np_pairwise_sum(&big)) - exact).abs() < 1e-3);
    }

    #[test]
    fn attention_tiles_match_naive() {
        let mut s = 11u64;
        for (heads, hd, pos0, m) in [
            (3usize, 20usize, 5usize, 13usize),
            (2, 64, 0, 7),
            (1, 16, 30, 1),
            (4, 8, 2, 12),
        ] {
            let d = heads * hd;
            let mut kv = Kv::new(pos0 + m, d, heads);
            let mut kfull = vec![0f32; (pos0 + m) * d];
            for p in 0..pos0 + m {
                for h in 0..heads {
                    let k: Vec<f32> = (0..hd).map(|_| rnd(&mut s)).collect();
                    kfull[p * d + h * hd..p * d + (h + 1) * hd].copy_from_slice(&k);
                    kv.put_k(p, h, &k);
                }
                for j in 0..d {
                    kv.v[p * d + j] = rnd(&mut s);
                }
            }
            let q: Vec<f32> = (0..m * d).map(|_| rnd(&mut s)).collect();
            let mut att = vec![0f32; m * d];
            let scale = 1.0 / (hd as f32).sqrt();
            attention_rows(&q, &kv, d, scale, pos0, m, &mut att);
            for i in 0..m {
                for h in 0..heads {
                    let len = pos0 + i + 1;
                    let sc: Vec<f64> = (0..len)
                        .map(|j| {
                            (0..hd)
                                .map(|x| {
                                    f64::from(q[i * d + h * hd + x])
                                        * f64::from(kfull[j * d + h * hd + x])
                                })
                                .sum::<f64>()
                                * f64::from(scale)
                        })
                        .collect();
                    let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                    let z: f64 = sc.iter().map(|v| (v - mx).exp()).sum();
                    for x in 0..hd {
                        let want: f64 = (0..len)
                            .map(|j| (sc[j] - mx).exp() / z * f64::from(kv.v[j * d + h * hd + x]))
                            .sum();
                        assert!(
                            (f64::from(att[i * d + h * hd + x]) - want).abs() < 1e-5,
                            "heads {heads} hd {hd} i {i} h {h} x {x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exp_f32_accuracy_and_edges() {
        let mut worst = 0f64;
        let mut x = -87.0f32;
        while x < 88.0 {
            let (got, want) = (f64::from(kernels::exp_f32(x)), f64::from(x).exp());
            worst = worst.max((got - want).abs() / want);
            x += 0.01237;
        }
        assert!(worst < 3e-7, "max rel err {worst}");
        assert_eq!(kernels::exp_f32(0.0), 1.0);
        assert_eq!(kernels::exp_f32(f32::NEG_INFINITY), 0.0);
        assert_eq!(kernels::exp_f32(-200.0), 0.0);
        assert!(kernels::exp_f32(f32::NAN).is_nan());
        assert!(kernels::exp_f32(1000.0).is_finite());
        assert!(kernels::exp_f32(f32::INFINITY).is_finite());
    }

    #[test]
    fn unix_stamps() {
        // 2024-06-18 11:15:00 UTC was a Tuesday
        let s = stamp_from_unix(1_718_709_300);
        assert_eq!(s, [15.0, 11.0, 1.0, 18.0, 6.0]);
        assert_eq!(stamp_from_unix(0), [0.0, 0.0, 3.0, 1.0, 1.0]);
        assert_eq!(stamp_from_unix(-1), [59.0, 23.0, 2.0, 31.0, 12.0]);
    }

    #[test]
    fn filter_semantics() {
        let mut l = [1.0f32, 3.0, 2.0, 3.0, 0.0];
        filter_logits(&mut l, 2, 0.5);
        assert_eq!(
            l,
            [
                f32::NEG_INFINITY,
                3.0,
                f32::NEG_INFINITY,
                3.0,
                f32::NEG_INFINITY
            ]
        );
        let mut l = [0.0f32, 10.0, 9.0, -5.0];
        filter_logits(&mut l, 0, 0.5);
        assert!(l[1].is_finite() && l[0] == f32::NEG_INFINITY && l[3] == f32::NEG_INFINITY);
    }

    #[test]
    fn tiny_model_cache_equals_recompute_and_batch_independent() {
        let (mw, mc, tw, tc) = tiny();
        let k = Kronos::from_sources(&mw, &mc, &tw, &tc, WeightFormat::F32).expect("load");
        let (x1, s1) = series(40, 20, 1);
        let (x2, s2) = series(25, 20, 2);
        let cfg_c = Cfg {
            max_context: 48,
            ..Cfg::default()
        };
        let cfg_f = Cfg {
            kv_cache: false,
            ..cfg_c.clone()
        };
        let a = k
            .forecast(
                &[Input {
                    x: &x1,
                    stamp: &s1,
                    key: 0,
                }],
                20,
                &cfg_c,
            )
            .remove(0)
            .expect("a");
        let b = k
            .forecast(
                &[Input {
                    x: &x1,
                    stamp: &s1,
                    key: 0,
                }],
                20,
                &cfg_f,
            )
            .remove(0)
            .expect("b");
        assert_eq!(a.s1, b.s1);
        assert_eq!(a.s2, b.s2);
        for (p, q) in a.rows.iter().zip(&b.rows) {
            assert!((p - q).abs() < 1e-3 * (1.0 + q.abs()), "{p} {q}");
        }
        let both = k.forecast(
            &[
                Input {
                    x: &x2,
                    stamp: &s2,
                    key: 0,
                },
                Input {
                    x: &x1,
                    stamp: &s1,
                    key: 0,
                },
            ],
            20,
            &cfg_c,
        );
        let c = both[1].as_ref().expect("c");
        assert!(a
            .rows
            .iter()
            .zip(&c.rows)
            .all(|(p, q)| p.to_bits() == q.to_bits()));
        assert_eq!(a.s1, c.s1);
    }

    #[test]
    fn tiny_model_robustness() {
        let (mw, mc, tw, tc) = tiny();
        let k = Kronos::from_sources(&mw, &mc, &tw, &tc, WeightFormat::F32).expect("load");
        let cfg = Cfg {
            max_context: 32,
            ..Cfg::default()
        };
        let st: Vec<f32> = (0..400)
            .flat_map(|i| stamp_from_unix(1_700_000_000 + 300 * i))
            .collect();
        let nan = vec![f32::NAN; 6 * 10];
        let inf = vec![f32::INFINITY; 6 * 10];
        let zeros = vec![0f32; 6 * 10];
        let big = vec![1e30f32; 6 * 10];
        let one = vec![1.0f32; 12];
        for x in [
            &nan[..],
            &inf[..],
            &zeros[..],
            &big[..],
            &one[..],
            &one[..6],
        ] {
            for h in [0usize, 1, 7, 70] {
                let f = k
                    .forecast(
                        &[Input {
                            x,
                            stamp: &st,
                            key: 0,
                        }],
                        h,
                        &cfg,
                    )
                    .remove(0)
                    .expect("ok");
                assert_eq!(f.rows.len(), h * NF);
                assert!(f.rows.iter().all(|v| v.is_finite()));
            }
        }
        assert!(matches!(
            k.forecast(
                &[Input {
                    x: &[],
                    stamp: &st,
                    key: 0
                }],
                3,
                &cfg
            )
            .remove(0),
            Err(KronosError::EmptyContext)
        ));
        assert!(k
            .forecast(
                &[Input {
                    x: &zeros[..7],
                    stamp: &st,
                    key: 0
                }],
                3,
                &cfg
            )
            .remove(0)
            .is_err());
        assert!(k
            .forecast(
                &[Input {
                    x: &zeros,
                    stamp: &st[..20],
                    key: 0
                }],
                3,
                &cfg
            )
            .remove(0)
            .is_err());
        // sampling: deterministic and key-dependent
        let (x, s) = series(30, 10, 5);
        let sc = Cfg {
            max_context: 32,
            top_k: 0,
            top_p: 0.9,
            temperature: 1.3,
            sample_count: 3,
            seed: 9,
            ..Cfg::default()
        };
        let a = k
            .forecast(
                &[Input {
                    x: &x,
                    stamp: &s,
                    key: 4,
                }],
                10,
                &sc,
            )
            .remove(0)
            .expect("a");
        let b = k
            .forecast(
                &[Input {
                    x: &x,
                    stamp: &s,
                    key: 4,
                }],
                10,
                &sc,
            )
            .remove(0)
            .expect("b");
        assert!(a
            .rows
            .iter()
            .zip(&b.rows)
            .all(|(p, q)| p.to_bits() == q.to_bits()));
    }
}
