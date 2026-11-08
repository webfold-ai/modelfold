//! Pure-Rust masked-autoencoder ViT over multispectral patches. Owned by the ViT task.
//!
//! No autograd. Every layer has a `forward` that returns `(output, cache)` and a `backward`
//! that consumes the cache, accumulates parameter gradients into a flat buffer laid out exactly
//! like the parameter vector, and returns the gradient with respect to its input.
//!
//! All parameters live in one `Vec<f32>`. Layers hold offsets into it, so the optimiser, the
//! gradient-norm clip and the checkpoint format all operate on one contiguous buffer.

use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

const LN_EPS: f32 = 1e-5;
const NORM_EPS: f64 = 1e-12;
const GELU_C: f32 = 0.797_884_6; // sqrt(2 / pi)
const GELU_A: f32 = 0.044_715;
const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;
const WEIGHT_DECAY: f32 = 0.05;
const CLIP_NORM: f32 = 1.0;
const TOKEN_INIT: f32 = 0.02;
const MAX_DIM: usize = 4096;
const MAX_DEPTH: usize = 256;
const HEADER_BYTES: usize = 9 * 8;

/// Hyper-parameters of the encoder and the MAE decoder.
#[derive(Clone, Debug, PartialEq)]
pub struct VitConfig {
    pub bands: usize,
    pub img: usize,
    pub patch: usize,
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
    pub mlp_dim: usize,
    pub decoder_dim: usize,
    pub decoder_depth: usize,
}

impl Default for VitConfig {
    fn default() -> Self {
        Self {
            bands: 4,
            img: 128,
            patch: 16,
            dim: 64,
            depth: 2,
            heads: 4,
            mlp_dim: 128,
            decoder_dim: 32,
            decoder_depth: 1,
        }
    }
}

impl VitConfig {
    /// Number of patches per chip, row-major over the patch grid.
    pub fn n_patches(&self) -> usize {
        let side = self.img / self.patch;
        side * side
    }

    /// Length of one flattened patch, ordered (band, row, col).
    pub fn patch_dim(&self) -> usize {
        self.bands * self.patch * self.patch
    }

    fn fields(&self) -> [usize; 9] {
        [
            self.bands,
            self.img,
            self.patch,
            self.dim,
            self.depth,
            self.heads,
            self.mlp_dim,
            self.decoder_dim,
            self.decoder_depth,
        ]
    }

    /// Checks the constraints the layers rely on. The size caps keep a corrupt checkpoint from
    /// requesting an absurd layout before the file length is checked.
    fn validate(&self) -> Result<(), String> {
        let named = [
            ("bands", self.bands),
            ("img", self.img),
            ("patch", self.patch),
            ("dim", self.dim),
            ("heads", self.heads),
            ("mlp_dim", self.mlp_dim),
            ("decoder_dim", self.decoder_dim),
        ];
        for (name, value) in named {
            if value == 0 {
                return Err(format!("{name} must be positive"));
            }
            if value > MAX_DIM {
                return Err(format!("{name} = {value} exceeds {MAX_DIM}"));
            }
        }
        if self.depth > MAX_DEPTH || self.decoder_depth > MAX_DEPTH {
            return Err(format!("depth exceeds {MAX_DEPTH}"));
        }
        if !self.img.is_multiple_of(self.patch) {
            return Err(format!(
                "img {} is not divisible by patch {}",
                self.img, self.patch
            ));
        }
        if !self.dim.is_multiple_of(self.heads) {
            return Err(format!(
                "dim {} is not divisible by heads {}",
                self.dim, self.heads
            ));
        }
        if !self.decoder_dim.is_multiple_of(self.heads) {
            return Err(format!(
                "decoder_dim {} is not divisible by heads {}",
                self.decoder_dim, self.heads
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Parameter layout
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Kind {
    Weight { fan_in: usize, fan_out: usize },
    Bias,
    Gain,
    Token,
}

#[derive(Clone, Debug)]
struct Seg {
    off: usize,
    len: usize,
    kind: Kind,
    #[cfg_attr(not(test), allow(dead_code))]
    name: String,
}

/// Linear layer: `y = x W^T + b`, with `W` stored row-major as `dout x din`.
#[derive(Clone, Copy, Debug)]
struct Lin {
    w: usize,
    b: usize,
    din: usize,
    dout: usize,
}

/// LayerNorm over the last axis of width `d`.
#[derive(Clone, Copy, Debug)]
struct Norm {
    g: usize,
    b: usize,
    d: usize,
}

/// Pre-LN transformer block: attention then GELU MLP, each with a residual connection.
#[derive(Clone, Copy, Debug)]
struct Block {
    ln1: Norm,
    qkv: Lin,
    proj: Lin,
    ln2: Norm,
    fc1: Lin,
    fc2: Lin,
    heads: usize,
    d: usize,
}

#[derive(Clone, Debug)]
struct Layout {
    pe: Lin,
    pos_enc: usize,
    enc_blocks: Vec<Block>,
    enc_norm: Norm,
    enc2dec: Lin,
    mask_tok: usize,
    pos_dec: usize,
    dec_blocks: Vec<Block>,
    dec_norm: Norm,
    pred: Lin,
    segs: Vec<Seg>,
    len: usize,
}

struct Alloc {
    len: usize,
    segs: Vec<Seg>,
}

impl Alloc {
    fn take(&mut self, name: String, n: usize, kind: Kind) -> usize {
        let off = self.len;
        self.len += n;
        self.segs.push(Seg {
            off,
            len: n,
            kind,
            name,
        });
        off
    }

    fn lin(&mut self, name: &str, din: usize, dout: usize) -> Lin {
        let w = self.take(
            format!("{name}.w"),
            din * dout,
            Kind::Weight {
                fan_in: din,
                fan_out: dout,
            },
        );
        let b = self.take(format!("{name}.b"), dout, Kind::Bias);
        Lin { w, b, din, dout }
    }

    fn norm(&mut self, name: &str, d: usize) -> Norm {
        let g = self.take(format!("{name}.g"), d, Kind::Gain);
        let b = self.take(format!("{name}.b"), d, Kind::Bias);
        Norm { g, b, d }
    }

    fn block(&mut self, name: &str, d: usize, heads: usize, mlp: usize) -> Block {
        let ln1 = self.norm(&format!("{name}.ln1"), d);
        let qkv = self.lin(&format!("{name}.qkv"), d, 3 * d);
        let proj = self.lin(&format!("{name}.proj"), d, d);
        let ln2 = self.norm(&format!("{name}.ln2"), d);
        let fc1 = self.lin(&format!("{name}.fc1"), d, mlp);
        let fc2 = self.lin(&format!("{name}.fc2"), mlp, d);
        Block {
            ln1,
            qkv,
            proj,
            ln2,
            fc1,
            fc2,
            heads,
            d,
        }
    }
}

impl Layout {
    fn new(cfg: &VitConfig) -> Self {
        let n = cfg.n_patches();
        let (d, dd, mlp) = (cfg.dim, cfg.decoder_dim, cfg.mlp_dim);
        let mut a = Alloc {
            len: 0,
            segs: Vec::new(),
        };
        let pe = a.lin("patch_embed", cfg.patch_dim(), d);
        let pos_enc = a.take("pos_enc".into(), n * d, Kind::Token);
        let enc_blocks = (0..cfg.depth)
            .map(|i| a.block(&format!("enc{i}"), d, cfg.heads, mlp))
            .collect();
        let enc_norm = a.norm("enc_norm", d);
        let enc2dec = a.lin("enc2dec", d, dd);
        let mask_tok = a.take("mask_token".into(), dd, Kind::Token);
        let pos_dec = a.take("pos_dec".into(), n * dd, Kind::Token);
        let dec_blocks = (0..cfg.decoder_depth)
            .map(|i| a.block(&format!("dec{i}"), dd, cfg.heads, mlp))
            .collect();
        let dec_norm = a.norm("dec_norm", dd);
        let pred = a.lin("pred", dd, cfg.patch_dim());
        Layout {
            pe,
            pos_enc,
            enc_blocks,
            enc_norm,
            enc2dec,
            mask_tok,
            pos_dec,
            dec_blocks,
            dec_norm,
            pred,
            segs: a.segs,
            len: a.len,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------------------------

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn gelu(x: f32) -> f32 {
    let u = GELU_C * (x + GELU_A * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}

fn gelu_grad(x: f32) -> f32 {
    let u = GELU_C * (x + GELU_A * x * x * x);
    let t = u.tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_A * x * x)
}

/// splitmix64. Deterministic, dependency-free.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in [0, n).
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Per-band z-score normalisation of a CHW chip. Statistics are accumulated in f64.
/// A constant band maps to zeros.
pub fn normalise_chip(chip: &[f32], bands: usize, pixels: usize) -> Vec<f32> {
    assert!(pixels > 0, "normalise_chip: pixels must be positive");
    assert_eq!(
        chip.len(),
        bands * pixels,
        "normalise_chip: chip length mismatch"
    );
    let mut out = vec![0.0f32; chip.len()];
    for b in 0..bands {
        let src = &chip[b * pixels..(b + 1) * pixels];
        let mean = src.iter().map(|&v| v as f64).sum::<f64>() / pixels as f64;
        let var = src
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / pixels as f64;
        let inv = 1.0 / (var + NORM_EPS).sqrt();
        for (o, &v) in out[b * pixels..(b + 1) * pixels].iter_mut().zip(src) {
            *o = ((v as f64 - mean) * inv) as f32;
        }
    }
    out
}

/// Cuts a CHW chip into non-overlapping `patch x patch` squares. Output is `n_patches x
/// patch_dim`, row-major by patch index (row-major over the patch grid), and each patch row is
/// ordered (band, row, col).
pub fn patchify(chip: &[f32], cfg: &VitConfig) -> Vec<f32> {
    let (bands, img, p) = (cfg.bands, cfg.img, cfg.patch);
    assert_eq!(
        chip.len(),
        bands * img * img,
        "patchify: chip length mismatch"
    );
    let side = img / p;
    let pd = cfg.patch_dim();
    let mut out = vec![0.0f32; side * side * pd];
    for pr in 0..side {
        for pc in 0..side {
            let pi = pr * side + pc;
            for band in 0..bands {
                for r in 0..p {
                    let src = band * img * img + (pr * p + r) * img + pc * p;
                    let dst = pi * pd + band * p * p + r * p;
                    out[dst..dst + p].copy_from_slice(&chip[src..src + p]);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Layers: Linear, LayerNorm, attention, Block
// ---------------------------------------------------------------------------------------------

struct LinCache {
    x: Vec<f32>,
}

impl Lin {
    fn forward(&self, p: &[f32], x: &[f32], rows: usize) -> (Vec<f32>, LinCache) {
        let (din, dout) = (self.din, self.dout);
        let w = &p[self.w..self.w + din * dout];
        let b = &p[self.b..self.b + dout];
        let mut y = vec![0.0f32; rows * dout];
        for r in 0..rows {
            let xr = &x[r * din..(r + 1) * din];
            let yr = &mut y[r * dout..(r + 1) * dout];
            for o in 0..dout {
                yr[o] = b[o] + dot(xr, &w[o * din..(o + 1) * din]);
            }
        }
        (
            y,
            LinCache {
                x: x[..rows * din].to_vec(),
            },
        )
    }

    fn backward(
        &self,
        p: &[f32],
        g: &mut [f32],
        dy: &[f32],
        c: &LinCache,
        rows: usize,
    ) -> Vec<f32> {
        self.backward_impl(p, g, dy, c, rows, true)
    }

    /// Accumulates parameter gradients, and returns the input gradient only when asked for.
    fn backward_impl(
        &self,
        p: &[f32],
        g: &mut [f32],
        dy: &[f32],
        c: &LinCache,
        rows: usize,
        want_dx: bool,
    ) -> Vec<f32> {
        let (din, dout) = (self.din, self.dout);
        let w = &p[self.w..self.w + din * dout];
        let mut dx = if want_dx {
            vec![0.0f32; rows * din]
        } else {
            Vec::new()
        };
        for r in 0..rows {
            let dyr = &dy[r * dout..(r + 1) * dout];
            let xr = &c.x[r * din..(r + 1) * din];
            for o in 0..dout {
                let d = dyr[o];
                if d == 0.0 {
                    continue;
                }
                g[self.b + o] += d;
                let gw = &mut g[self.w + o * din..self.w + (o + 1) * din];
                for (gi, &xi) in gw.iter_mut().zip(xr) {
                    *gi += d * xi;
                }
                if want_dx {
                    let dxr = &mut dx[r * din..(r + 1) * din];
                    let wo = &w[o * din..(o + 1) * din];
                    for (di, &wi) in dxr.iter_mut().zip(wo) {
                        *di += d * wi;
                    }
                }
            }
        }
        dx
    }
}

struct NormCache {
    xhat: Vec<f32>,
    inv: Vec<f32>,
}

impl Norm {
    fn forward(&self, p: &[f32], x: &[f32], rows: usize) -> (Vec<f32>, NormCache) {
        let d = self.d;
        let gamma = &p[self.g..self.g + d];
        let beta = &p[self.b..self.b + d];
        let mut y = vec![0.0f32; rows * d];
        let mut xhat = vec![0.0f32; rows * d];
        let mut inv = vec![0.0f32; rows];
        for r in 0..rows {
            let xr = &x[r * d..(r + 1) * d];
            let mean = xr.iter().sum::<f32>() / d as f32;
            let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let iv = 1.0 / (var + LN_EPS).sqrt();
            inv[r] = iv;
            for i in 0..d {
                let xh = (xr[i] - mean) * iv;
                xhat[r * d + i] = xh;
                y[r * d + i] = gamma[i] * xh + beta[i];
            }
        }
        (y, NormCache { xhat, inv })
    }

    fn backward(
        &self,
        p: &[f32],
        g: &mut [f32],
        dy: &[f32],
        c: &NormCache,
        rows: usize,
    ) -> Vec<f32> {
        let d = self.d;
        let gamma = &p[self.g..self.g + d];
        let mut dx = vec![0.0f32; rows * d];
        for r in 0..rows {
            let dyr = &dy[r * d..(r + 1) * d];
            let xh = &c.xhat[r * d..(r + 1) * d];
            let mut m1 = 0.0f32;
            let mut m2 = 0.0f32;
            for i in 0..d {
                let dxh = dyr[i] * gamma[i];
                m1 += dxh;
                m2 += dxh * xh[i];
            }
            m1 /= d as f32;
            m2 /= d as f32;
            for i in 0..d {
                g[self.g + i] += dyr[i] * xh[i];
                g[self.b + i] += dyr[i];
                let dxh = dyr[i] * gamma[i];
                dx[r * d + i] = c.inv[r] * (dxh - m1 - xh[i] * m2);
            }
        }
        dx
    }
}

/// Multi-head softmax attention over a `t x 3d` qkv buffer. Each row is laid out as
/// `[q | k | v]`, and head `h` owns columns `h*hd .. (h+1)*hd` of each third. Returns the
/// `t x d` concatenated head outputs and the `heads x t x t` attention probabilities.
fn attn_forward(qkv: &[f32], t: usize, d: usize, heads: usize) -> (Vec<f32>, Vec<f32>) {
    let hd = d / heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let stride = 3 * d;
    let mut out = vec![0.0f32; t * d];
    let mut probs = vec![0.0f32; heads * t * t];
    for h in 0..heads {
        let (qo, ko, vo) = (h * hd, d + h * hd, 2 * d + h * hd);
        for i in 0..t {
            let qi = &qkv[i * stride + qo..i * stride + qo + hd];
            let prow = &mut probs[(h * t + i) * t..(h * t + i + 1) * t];
            let mut max = f32::NEG_INFINITY;
            for j in 0..t {
                let kj = &qkv[j * stride + ko..j * stride + ko + hd];
                let s = dot(qi, kj) * scale;
                prow[j] = s;
                if s > max {
                    max = s;
                }
            }
            let mut sum = 0.0f32;
            for v in prow.iter_mut() {
                *v = (*v - max).exp();
                sum += *v;
            }
            let inv = 1.0 / sum;
            for v in prow.iter_mut() {
                *v *= inv;
            }
            let oi = &mut out[i * d + qo..i * d + qo + hd];
            for j in 0..t {
                let pj = prow[j];
                let vj = &qkv[j * stride + vo..j * stride + vo + hd];
                for (o, &vv) in oi.iter_mut().zip(vj) {
                    *o += pj * vv;
                }
            }
        }
    }
    (out, probs)
}

/// Backward of `attn_forward`. Returns the gradient with respect to the `t x 3d` qkv buffer.
fn attn_backward(
    dout: &[f32],
    qkv: &[f32],
    probs: &[f32],
    t: usize,
    d: usize,
    heads: usize,
) -> Vec<f32> {
    let hd = d / heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let stride = 3 * d;
    let mut dqkv = vec![0.0f32; t * stride];
    let mut dp = vec![0.0f32; t];
    for h in 0..heads {
        let (qo, ko, vo) = (h * hd, d + h * hd, 2 * d + h * hd);
        for i in 0..t {
            let doi = &dout[i * d + h * hd..i * d + h * hd + hd];
            let prow = &probs[(h * t + i) * t..(h * t + i + 1) * t];
            for j in 0..t {
                dp[j] = dot(doi, &qkv[j * stride + vo..j * stride + vo + hd]);
            }
            let row_dot: f32 = (0..t).map(|j| prow[j] * dp[j]).sum();
            for j in 0..t {
                let ds = prow[j] * (dp[j] - row_dot) * scale;
                let (qi, kj) = (i * stride + qo, j * stride + ko);
                for c in 0..hd {
                    dqkv[i * stride + qo + c] += ds * qkv[kj + c];
                    dqkv[j * stride + ko + c] += ds * qkv[qi + c];
                }
                let pj = prow[j];
                for c in 0..hd {
                    dqkv[j * stride + vo + c] += pj * doi[c];
                }
            }
        }
    }
    dqkv
}

struct BlockCache {
    ln1: NormCache,
    qkv: LinCache,
    qkv_out: Vec<f32>,
    probs: Vec<f32>,
    proj: LinCache,
    ln2: NormCache,
    fc1: LinCache,
    pre: Vec<f32>,
    fc2: LinCache,
}

impl Block {
    fn forward(&self, p: &[f32], x: &[f32], rows: usize) -> (Vec<f32>, BlockCache) {
        let (h, ln1) = self.ln1.forward(p, x, rows);
        let (qkv_out, qkv) = self.qkv.forward(p, &h, rows);
        let (o, probs) = attn_forward(&qkv_out, rows, self.d, self.heads);
        let (a, proj) = self.proj.forward(p, &o, rows);
        let x1: Vec<f32> = x.iter().zip(&a).map(|(u, v)| u + v).collect();
        let (h2, ln2) = self.ln2.forward(p, &x1, rows);
        let (pre, fc1) = self.fc1.forward(p, &h2, rows);
        let act: Vec<f32> = pre.iter().map(|&v| gelu(v)).collect();
        let (m, fc2) = self.fc2.forward(p, &act, rows);
        let out: Vec<f32> = x1.iter().zip(&m).map(|(u, v)| u + v).collect();
        let cache = BlockCache {
            ln1,
            qkv,
            qkv_out,
            probs,
            proj,
            ln2,
            fc1,
            pre,
            fc2,
        };
        (out, cache)
    }

    fn backward(
        &self,
        p: &[f32],
        g: &mut [f32],
        dout: &[f32],
        c: &BlockCache,
        rows: usize,
    ) -> Vec<f32> {
        // MLP branch: out = x1 + fc2(gelu(fc1(ln2(x1)))).
        let dact = self.fc2.backward(p, g, dout, &c.fc2, rows);
        let dpre: Vec<f32> = dact
            .iter()
            .zip(&c.pre)
            .map(|(&d, &x)| d * gelu_grad(x))
            .collect();
        let dh2 = self.fc1.backward(p, g, &dpre, &c.fc1, rows);
        let dx1_ln = self.ln2.backward(p, g, &dh2, &c.ln2, rows);
        let dx1: Vec<f32> = dout.iter().zip(&dx1_ln).map(|(a, b)| a + b).collect();
        // Attention branch: x1 = x + proj(attn(ln1(x))).
        let d_o = self.proj.backward(p, g, &dx1, &c.proj, rows);
        let dqkv = attn_backward(&d_o, &c.qkv_out, &c.probs, rows, self.d, self.heads);
        let dh = self.qkv.backward(p, g, &dqkv, &c.qkv, rows);
        let dx_ln = self.ln1.backward(p, g, &dh, &c.ln1, rows);
        dx1.iter().zip(&dx_ln).map(|(a, b)| a + b).collect()
    }
}

// ---------------------------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------------------------

struct EncCache {
    pe: LinCache,
    blocks: Vec<BlockCache>,
    norm: NormCache,
}

struct DecCache {
    enc2dec: LinCache,
    blocks: Vec<BlockCache>,
    norm: NormCache,
    pred: LinCache,
}

/// Masked-autoencoder ViT. Owns all parameters and the AdamW state.
#[derive(Clone)]
pub struct Vit {
    cfg: VitConfig,
    layout: Layout,
    params: Vec<f32>,
    adam_m: Vec<f32>,
    adam_v: Vec<f32>,
    adam_t: u64,
}

impl Vit {
    /// Builds a model with deterministic initialisation from `seed`.
    /// Panics if `cfg` is inconsistent (for example `img` not divisible by `patch`).
    pub fn new(cfg: VitConfig, seed: u64) -> Self {
        if let Err(e) = cfg.validate() {
            panic!("invalid VitConfig: {e}");
        }
        let layout = Layout::new(&cfg);
        let mut params = vec![0.0f32; layout.len];
        let mut rng = Rng::new(seed);
        for seg in &layout.segs {
            let range = seg.off..seg.off + seg.len;
            match seg.kind {
                Kind::Weight { fan_in, fan_out } => {
                    let a = (6.0 / (fan_in + fan_out) as f32).sqrt();
                    for v in &mut params[range] {
                        *v = (2.0 * rng.unit() - 1.0) * a;
                    }
                }
                Kind::Bias => {}
                Kind::Gain => {
                    for v in &mut params[range] {
                        *v = 1.0;
                    }
                }
                Kind::Token => {
                    for v in &mut params[range] {
                        *v = (2.0 * rng.unit() - 1.0) * TOKEN_INIT;
                    }
                }
            }
        }
        let n = layout.len;
        Vit {
            cfg,
            layout,
            params,
            adam_m: vec![0.0; n],
            adam_v: vec![0.0; n],
            adam_t: 0,
        }
    }

    pub fn config(&self) -> &VitConfig {
        &self.cfg
    }

    pub fn num_params(&self) -> usize {
        self.params.len()
    }

    /// Encoder over the patches listed in `idx` (in that order). Returns `idx.len() x dim`.
    fn encode(&self, patches: &[f32], idx: &[usize]) -> (Vec<f32>, EncCache) {
        let (p, l) = (&self.params[..], &self.layout);
        let (pd, d) = (self.cfg.patch_dim(), self.cfg.dim);
        let v = idx.len();
        let mut gathered = vec![0.0f32; v * pd];
        for (k, &i) in idx.iter().enumerate() {
            gathered[k * pd..(k + 1) * pd].copy_from_slice(&patches[i * pd..(i + 1) * pd]);
        }
        let (mut x, pe) = l.pe.forward(p, &gathered, v);
        for (k, &i) in idx.iter().enumerate() {
            let pos = &p[l.pos_enc + i * d..l.pos_enc + (i + 1) * d];
            for (xi, &pi) in x[k * d..(k + 1) * d].iter_mut().zip(pos) {
                *xi += pi;
            }
        }
        let mut blocks = Vec::with_capacity(l.enc_blocks.len());
        for blk in &l.enc_blocks {
            let (y, c) = blk.forward(p, &x, v);
            x = y;
            blocks.push(c);
        }
        let (y, norm) = l.enc_norm.forward(p, &x, v);
        (y, EncCache { pe, blocks, norm })
    }

    fn encode_backward(&self, g: &mut [f32], dy: &[f32], idx: &[usize], c: &EncCache) {
        let (p, l) = (&self.params[..], &self.layout);
        let d = self.cfg.dim;
        let v = idx.len();
        let mut dx = l.enc_norm.backward(p, g, dy, &c.norm, v);
        for (blk, bc) in l.enc_blocks.iter().zip(&c.blocks).rev() {
            dx = blk.backward(p, g, &dx, bc, v);
        }
        for (k, &i) in idx.iter().enumerate() {
            for j in 0..d {
                g[l.pos_enc + i * d + j] += dx[k * d + j];
            }
        }
        // The gradient with respect to the raw patches is not needed.
        l.pe.backward_impl(p, g, &dx, &c.pe, v, false);
    }

    /// Decoder over all `n` positions. Visible positions (`!masked`) take the projected encoder
    /// output in `vis` order, masked positions take the mask token. Returns `n x patch_dim`.
    fn decode(&self, enc: &[f32], vis: &[usize], masked: &[bool]) -> (Vec<f32>, DecCache) {
        let (p, l) = (&self.params[..], &self.layout);
        let dd = self.cfg.decoder_dim;
        let n = masked.len();
        let (proj, enc2dec) = l.enc2dec.forward(p, enc, vis.len());
        let mut x = vec![0.0f32; n * dd];
        for i in 0..n {
            if masked[i] {
                x[i * dd..(i + 1) * dd].copy_from_slice(&p[l.mask_tok..l.mask_tok + dd]);
            }
        }
        for (k, &i) in vis.iter().enumerate() {
            x[i * dd..(i + 1) * dd].copy_from_slice(&proj[k * dd..(k + 1) * dd]);
        }
        for i in 0..n {
            for j in 0..dd {
                x[i * dd + j] += p[l.pos_dec + i * dd + j];
            }
        }
        let mut blocks = Vec::with_capacity(l.dec_blocks.len());
        for blk in &l.dec_blocks {
            let (y, c) = blk.forward(p, &x, n);
            x = y;
            blocks.push(c);
        }
        let (y, norm) = l.dec_norm.forward(p, &x, n);
        let (pred, pred_c) = l.pred.forward(p, &y, n);
        (
            pred,
            DecCache {
                enc2dec,
                blocks,
                norm,
                pred: pred_c,
            },
        )
    }

    /// Backward of `decode`. Returns the gradient with respect to the encoder output (`v x dim`).
    fn decode_backward(
        &self,
        g: &mut [f32],
        dpred: &[f32],
        vis: &[usize],
        masked: &[bool],
        c: &DecCache,
    ) -> Vec<f32> {
        let (p, l) = (&self.params[..], &self.layout);
        let dd = self.cfg.decoder_dim;
        let n = masked.len();
        let mut dx = l.pred.backward(p, g, dpred, &c.pred, n);
        dx = l.dec_norm.backward(p, g, &dx, &c.norm, n);
        for (blk, bc) in l.dec_blocks.iter().zip(&c.blocks).rev() {
            dx = blk.backward(p, g, &dx, bc, n);
        }
        for i in 0..n {
            for j in 0..dd {
                let gr = dx[i * dd + j];
                g[l.pos_dec + i * dd + j] += gr;
                if masked[i] {
                    g[l.mask_tok + j] += gr;
                }
            }
        }
        let mut dproj = vec![0.0f32; vis.len() * dd];
        for (k, &i) in vis.iter().enumerate() {
            dproj[k * dd..(k + 1) * dd].copy_from_slice(&dx[i * dd..(i + 1) * dd]);
        }
        l.enc2dec.backward(p, g, &dproj, &c.enc2dec, vis.len())
    }

    /// Forward (and, when `grads` is given, backward) for one chip. Returns the sum of squared
    /// errors over masked patches. `dscale` is the derivative of the loss with respect to that sum.
    fn mae_sample(
        &self,
        patches: &[f32],
        vis: &[usize],
        masked: &[bool],
        grads: Option<&mut [f32]>,
        dscale: f32,
    ) -> f64 {
        let pd = self.cfg.patch_dim();
        let n = masked.len();
        let want = grads.is_some();
        let (enc_out, enc_c) = self.encode(patches, vis);
        let (pred, dec_c) = self.decode(&enc_out, vis, masked);
        let mut dpred = vec![0.0f32; if want { n * pd } else { 0 }];
        let mut loss = 0.0f64;
        for (i, &is_masked) in masked.iter().enumerate().take(n) {
            if !is_masked {
                continue;
            }
            for c in 0..pd {
                let k = i * pd + c;
                let e = pred[k] - patches[k];
                loss += (e as f64) * (e as f64);
                if want {
                    dpred[k] = 2.0 * e * dscale;
                }
            }
        }
        if let Some(g) = grads {
            let d_enc = self.decode_backward(g, &dpred, vis, masked, &dec_c);
            self.encode_backward(g, &d_enc, vis, &enc_c);
        }
        loss
    }

    /// Number of masked patches per chip for a given ratio. Always leaves at least one visible.
    fn mask_count(&self, mask_ratio: f32) -> usize {
        let n = self.cfg.n_patches();
        ((mask_ratio.clamp(0.0, 1.0) * n as f32).round() as usize).min(n.saturating_sub(1))
    }

    fn sample_masks(&self, batch: usize, mask_ratio: f32, seed: u64) -> Vec<Vec<bool>> {
        let n = self.cfg.n_patches();
        let m = self.mask_count(mask_ratio);
        let mut rng = Rng::new(seed);
        (0..batch)
            .map(|_| {
                let mut order: Vec<usize> = (0..n).collect();
                for k in 0..m {
                    let j = k + rng.below(n - k);
                    order.swap(k, j);
                }
                let mut mask = vec![false; n];
                for &i in &order[..m] {
                    mask[i] = true;
                }
                mask
            })
            .collect()
    }

    /// Mean masked MSE over the batch for the given masks. Returns the gradient too when
    /// `want_grads` is set (otherwise the second value is empty).
    fn loss_and_grads(
        &self,
        batch: &[Vec<f32>],
        masks: &[Vec<bool>],
        want_grads: bool,
    ) -> (f64, Vec<f32>) {
        assert_eq!(batch.len(), masks.len(), "one mask per chip");
        let n = self.cfg.n_patches();
        let pd = self.cfg.patch_dim();
        let chip_len = self.cfg.bands * self.cfg.img * self.cfg.img;
        let m = masks
            .first()
            .map_or(0, |mk| mk.iter().filter(|&&x| x).count());
        let mut grads = if want_grads {
            vec![0.0f32; self.layout.len]
        } else {
            Vec::new()
        };
        if batch.is_empty() || m == 0 {
            return (0.0, grads);
        }
        let denom = (batch.len() * m * pd) as f64;
        let dscale = (1.0 / denom) as f32;
        let mut total = 0.0f64;
        for (chip, mask) in batch.iter().zip(masks) {
            assert_eq!(chip.len(), chip_len, "chip length must be bands*img*img");
            assert_eq!(mask.len(), n, "mask length must be n_patches");
            assert_eq!(
                mask.iter().filter(|&&x| x).count(),
                m,
                "every chip needs the same mask count"
            );
            let patches = patchify(chip, &self.cfg);
            let vis: Vec<usize> = (0..n).filter(|&i| !mask[i]).collect();
            let g = if want_grads {
                Some(grads.as_mut_slice())
            } else {
                None
            };
            total += self.mae_sample(&patches, &vis, mask, g, dscale);
        }
        (total / denom, grads)
    }

    /// One AdamW step (decoupled weight decay on weight matrices only), with gradient-norm
    /// clipping over the whole parameter vector. `batch` holds normalised CHW chips. Returns the
    /// mean masked MSE before the update, or 0.0 when no patches are masked.
    pub fn mae_step(
        &mut self,
        batch: &[Vec<f32>],
        mask_ratio: f32,
        lr: f32,
        step_seed: u64,
    ) -> f32 {
        if batch.is_empty() || self.mask_count(mask_ratio) == 0 {
            return 0.0;
        }
        let masks = self.sample_masks(batch.len(), mask_ratio, step_seed);
        let (loss, mut grads) = self.loss_and_grads(batch, &masks, true);
        clip_grad_norm(&mut grads, CLIP_NORM);
        self.adam_update(&grads, lr);
        loss as f32
    }

    fn adam_update(&mut self, g: &[f32], lr: f32) {
        self.adam_t += 1;
        let t = self.adam_t as i32;
        let bc1 = 1.0 - ADAM_BETA1.powi(t);
        let bc2 = 1.0 - ADAM_BETA2.powi(t);
        for seg in &self.layout.segs {
            let wd = if matches!(seg.kind, Kind::Weight { .. }) {
                WEIGHT_DECAY
            } else {
                0.0
            };
            for (i, &gi) in g.iter().enumerate().skip(seg.off).take(seg.len) {
                let m = ADAM_BETA1 * self.adam_m[i] + (1.0 - ADAM_BETA1) * gi;
                let v = ADAM_BETA2 * self.adam_v[i] + (1.0 - ADAM_BETA2) * gi * gi;
                self.adam_m[i] = m;
                self.adam_v[i] = v;
                let mhat = m / bc1;
                let vhat = v / bc2;
                self.params[i] -= lr * (mhat / (vhat.sqrt() + ADAM_EPS) + wd * self.params[i]);
            }
        }
    }

    /// Encodes every patch of an unmasked chip. The chip is normalised internally. Returns
    /// `n_patches x dim` token embeddings after the final LayerNorm, row-major.
    pub fn embed(&self, chip: &[f32]) -> Vec<f32> {
        let normed = normalise_chip(chip, self.cfg.bands, self.cfg.img * self.cfg.img);
        let patches = patchify(&normed, &self.cfg);
        let idx: Vec<usize> = (0..self.cfg.n_patches()).collect();
        let (out, _) = self.encode(&patches, &idx);
        out
    }

    /// Writes the config as little-endian u64s, then the parameters as little-endian f32s.
    /// Adam state is not saved.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        for v in self.cfg.fields() {
            w.write_all(&(v as u64).to_le_bytes())?;
        }
        for p in &self.params {
            w.write_all(&p.to_le_bytes())?;
        }
        w.flush()
    }

    /// Reads a file written by `save`. Rejects files whose length does not match the config.
    pub fn load(path: &Path) -> io::Result<Vit> {
        let bad = |msg: String| io::Error::new(io::ErrorKind::InvalidData, msg);
        let mut bytes = Vec::new();
        File::open(path)?.read_to_end(&mut bytes)?;
        if bytes.len() < HEADER_BYTES {
            return Err(bad(format!(
                "checkpoint is {} bytes, shorter than the header",
                bytes.len()
            )));
        }
        let mut f = [0usize; 9];
        for (k, slot) in f.iter_mut().enumerate() {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[k * 8..k * 8 + 8]);
            *slot = usize::try_from(u64::from_le_bytes(b))
                .map_err(|_| bad("config field out of range".into()))?;
        }
        let cfg = VitConfig {
            bands: f[0],
            img: f[1],
            patch: f[2],
            dim: f[3],
            depth: f[4],
            heads: f[5],
            mlp_dim: f[6],
            decoder_dim: f[7],
            decoder_depth: f[8],
        };
        cfg.validate().map_err(bad)?;
        let layout = Layout::new(&cfg);
        let expected = HEADER_BYTES + 4 * layout.len;
        if bytes.len() != expected {
            return Err(bad(format!(
                "checkpoint is {} bytes, expected {expected}",
                bytes.len()
            )));
        }
        let params: Vec<f32> = bytes[HEADER_BYTES..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let n = layout.len;
        Ok(Vit {
            cfg,
            layout,
            params,
            adam_m: vec![0.0; n],
            adam_v: vec![0.0; n],
            adam_t: 0,
        })
    }
}

/// Scales `g` so its L2 norm is at most `max_norm`. Returns the norm before clipping.
fn clip_grad_norm(g: &mut [f32], max_norm: f32) -> f32 {
    let norm = g
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm > max_norm as f64 {
        let s = (max_norm as f64 / (norm + 1e-6)) as f32;
        for x in g.iter_mut() {
            *x *= s;
        }
    }
    norm as f32
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn random_chip(rng: &mut Rng, len: usize) -> Vec<f32> {
        (0..len).map(|_| 0.02 + 0.5 * rng.unit()).collect()
    }

    fn random_batch(rng: &mut Rng, batch: usize, cfg: &VitConfig) -> Vec<Vec<f32>> {
        (0..batch)
            .map(|_| {
                let raw = random_chip(rng, cfg.bands * cfg.img * cfg.img);
                normalise_chip(&raw, cfg.bands, cfg.img * cfg.img)
            })
            .collect()
    }

    #[test]
    fn patchify_orders_patch_index_then_band_row_col() {
        let cfg = VitConfig {
            bands: 2,
            img: 4,
            patch: 2,
            dim: 4,
            depth: 0,
            heads: 1,
            mlp_dim: 4,
            decoder_dim: 4,
            decoder_depth: 0,
        };
        // value = band*100 + row*10 + col
        let mut chip = Vec::new();
        for b in 0..2 {
            for r in 0..4 {
                for c in 0..4 {
                    chip.push((b * 100 + r * 10 + c) as f32);
                }
            }
        }
        let p = patchify(&chip, &cfg);
        assert_eq!(p.len(), cfg.n_patches() * cfg.patch_dim());
        // Patch 1 is grid cell (0, 1): rows 0..2, cols 2..4.
        let patch1 = &p[8..16];
        assert_eq!(&patch1[0..4], &[2.0, 3.0, 12.0, 13.0]);
        assert_eq!(&patch1[4..8], &[102.0, 103.0, 112.0, 113.0]);
    }

    #[test]
    fn normalise_chip_is_zero_mean_unit_variance_per_band() {
        let mut rng = Rng::new(1);
        let (bands, pixels) = (3, 64);
        let raw = random_chip(&mut rng, bands * pixels);
        let out = normalise_chip(&raw, bands, pixels);
        for b in 0..bands {
            let s = &out[b * pixels..(b + 1) * pixels];
            let mean: f32 = s.iter().sum::<f32>() / pixels as f32;
            let var: f32 = s.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / pixels as f32;
            assert!(mean.abs() < 1e-5, "band {b} mean {mean}");
            assert!((var - 1.0).abs() < 1e-4, "band {b} var {var}");
        }
    }

    /// Float64 reference forward of the masked loss. The f32 forward rounds the loss at about
    /// 1e-7, which swamps central differences for gradients near 1e-4, so the gradient check
    /// differentiates this copy instead. It reads the same layout and parameters.
    mod f64ref {
        use super::super::*;

        fn lin(p: &[f64], l: &Lin, x: &[f64], rows: usize) -> Vec<f64> {
            let (din, dout) = (l.din, l.dout);
            let mut y = vec![0.0f64; rows * dout];
            for r in 0..rows {
                for o in 0..dout {
                    let mut s = p[l.b + o];
                    for i in 0..din {
                        s += x[r * din + i] * p[l.w + o * din + i];
                    }
                    y[r * dout + o] = s;
                }
            }
            y
        }

        fn norm(p: &[f64], nm: &Norm, x: &[f64], rows: usize) -> Vec<f64> {
            let d = nm.d;
            let mut y = vec![0.0f64; rows * d];
            for r in 0..rows {
                let xr = &x[r * d..(r + 1) * d];
                let mean = xr.iter().sum::<f64>() / d as f64;
                let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / d as f64;
                let iv = 1.0 / (var + LN_EPS as f64).sqrt();
                for i in 0..d {
                    y[r * d + i] = p[nm.g + i] * (xr[i] - mean) * iv + p[nm.b + i];
                }
            }
            y
        }

        fn gelu(x: f64) -> f64 {
            let (c, a) = (GELU_C as f64, GELU_A as f64);
            0.5 * x * (1.0 + (c * (x + a * x * x * x)).tanh())
        }

        fn attn(qkv: &[f64], t: usize, d: usize, heads: usize) -> Vec<f64> {
            let hd = d / heads;
            let scale = 1.0 / (hd as f64).sqrt();
            let stride = 3 * d;
            let mut out = vec![0.0f64; t * d];
            for h in 0..heads {
                let (qo, ko, vo) = (h * hd, d + h * hd, 2 * d + h * hd);
                for i in 0..t {
                    let mut s = vec![0.0f64; t];
                    for j in 0..t {
                        let mut acc = 0.0f64;
                        for c in 0..hd {
                            acc += qkv[i * stride + qo + c] * qkv[j * stride + ko + c];
                        }
                        s[j] = acc * scale;
                    }
                    let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let mut sum = 0.0f64;
                    for v in s.iter_mut() {
                        *v = (*v - mx).exp();
                        sum += *v;
                    }
                    for j in 0..t {
                        let pj = s[j] / sum;
                        for c in 0..hd {
                            out[i * d + h * hd + c] += pj * qkv[j * stride + vo + c];
                        }
                    }
                }
            }
            out
        }

        fn block(p: &[f64], b: &Block, x: &[f64], rows: usize) -> Vec<f64> {
            let h = norm(p, &b.ln1, x, rows);
            let qkv = lin(p, &b.qkv, &h, rows);
            let o = attn(&qkv, rows, b.d, b.heads);
            let a = lin(p, &b.proj, &o, rows);
            let x1: Vec<f64> = x.iter().zip(&a).map(|(u, v)| u + v).collect();
            let h2 = norm(p, &b.ln2, &x1, rows);
            let pre = lin(p, &b.fc1, &h2, rows);
            let act: Vec<f64> = pre.iter().map(|&v| gelu(v)).collect();
            let m = lin(p, &b.fc2, &act, rows);
            x1.iter().zip(&m).map(|(u, v)| u + v).collect()
        }

        /// Masked MSE, the same quantity `Vit::loss_and_grads` returns, computed in f64.
        pub fn loss(model: &Vit, p: &[f64], batch: &[Vec<f32>], masks: &[Vec<bool>]) -> f64 {
            let (cfg, l) = (&model.cfg, &model.layout);
            let (n, pd, dd, d) = (cfg.n_patches(), cfg.patch_dim(), cfg.decoder_dim, cfg.dim);
            let m = masks[0].iter().filter(|&&x| x).count();
            let mut total = 0.0f64;
            for (chip, mask) in batch.iter().zip(masks) {
                let patches: Vec<f64> = patchify(chip, cfg).iter().map(|&v| v as f64).collect();
                let vis: Vec<usize> = (0..n).filter(|&i| !mask[i]).collect();
                let v = vis.len();
                let mut gathered = vec![0.0f64; v * pd];
                for (k, &i) in vis.iter().enumerate() {
                    gathered[k * pd..(k + 1) * pd].copy_from_slice(&patches[i * pd..(i + 1) * pd]);
                }
                let mut x = lin(p, &l.pe, &gathered, v);
                for (k, &i) in vis.iter().enumerate() {
                    for j in 0..d {
                        x[k * d + j] += p[l.pos_enc + i * d + j];
                    }
                }
                for blk in &l.enc_blocks {
                    x = block(p, blk, &x, v);
                }
                let enc = norm(p, &l.enc_norm, &x, v);
                let proj = lin(p, &l.enc2dec, &enc, v);
                let mut xd = vec![0.0f64; n * dd];
                for i in 0..n {
                    if mask[i] {
                        for j in 0..dd {
                            xd[i * dd + j] = p[l.mask_tok + j];
                        }
                    }
                }
                for (k, &i) in vis.iter().enumerate() {
                    for j in 0..dd {
                        xd[i * dd + j] = proj[k * dd + j];
                    }
                }
                for i in 0..n {
                    for j in 0..dd {
                        xd[i * dd + j] += p[l.pos_dec + i * dd + j];
                    }
                }
                for blk in &l.dec_blocks {
                    xd = block(p, blk, &xd, n);
                }
                let y = norm(p, &l.dec_norm, &xd, n);
                let pred = lin(p, &l.pred, &y, n);
                for i in 0..n {
                    if mask[i] {
                        for c in 0..pd {
                            let e = pred[i * pd + c] - patches[i * pd + c];
                            total += e * e;
                        }
                    }
                }
            }
            total / (batch.len() * m * pd) as f64
        }
    }

    #[test]
    fn gradient_check_against_central_differences() {
        let cfg = VitConfig {
            bands: 2,
            img: 16,
            patch: 4,
            dim: 8,
            depth: 1,
            heads: 2,
            mlp_dim: 16,
            decoder_dim: 8,
            decoder_depth: 1,
        };
        let model = Vit::new(cfg.clone(), 7);
        let mut rng = Rng::new(99);
        let batch = random_batch(&mut rng, 2, &cfg);
        let masks = model.sample_masks(2, 0.5, 1234);
        let (loss32, analytic) = model.loss_and_grads(&batch, &masks, true);

        let mut p64: Vec<f64> = model.params.iter().map(|&v| v as f64).collect();
        let loss64 = f64ref::loss(&model, &p64, &batch, &masks);
        println!("masked MSE: f32 forward {loss32:.9}, f64 reference {loss64:.9}");
        assert!(
            (loss32 - loss64).abs() < 1e-5,
            "f32 and f64 forwards disagree"
        );

        // Two random coordinates from every parameter segment, so each group is covered.
        let segs = model.layout.segs.clone();
        let mut pick = Rng::new(5);
        let h = 1e-5f64;
        let mut checked = 0usize;
        let mut worst_rel = (0.0f64, String::new());
        let mut worst_abs = (0.0f64, String::new());
        let mut group_lines = Vec::new();
        for seg in &segs {
            let mut seg_worst = 0.0f64;
            for _ in 0..2 {
                let idx = seg.off + pick.below(seg.len);
                let orig = p64[idx];
                p64[idx] = orig + h;
                let lp = f64ref::loss(&model, &p64, &batch, &masks);
                p64[idx] = orig - h;
                let lm = f64ref::loss(&model, &p64, &batch, &masks);
                p64[idx] = orig;
                let numeric = (lp - lm) / (2.0 * h);
                let a = analytic[idx] as f64;
                let abs_err = (a - numeric).abs();
                let denom = a.abs().max(numeric.abs());
                let rel = if denom == 0.0 { 0.0 } else { abs_err / denom };
                let name = format!("{}[{}]", seg.name, idx - seg.off);
                checked += 1;
                seg_worst = seg_worst.max(rel);
                if rel > worst_rel.0 {
                    worst_rel = (rel, format!("{name} analytic={a:e} numeric={numeric:e}"));
                }
                if abs_err > worst_abs.0 {
                    worst_abs = (abs_err, name.clone());
                }
                assert!(
                    rel < 2e-2,
                    "{name}: analytic {a:e} vs numeric {numeric:e}, rel {rel:e}"
                );
            }
            group_lines.push(format!("  {:<16} worst rel {:.3e}", seg.name, seg_worst));
        }
        println!(
            "gradient check: {checked} parameters across {} groups",
            segs.len()
        );
        for line in &group_lines {
            println!("{line}");
        }
        println!(
            "worst relative error {:.3e} at {}",
            worst_rel.0, worst_rel.1
        );
        println!(
            "worst absolute error {:.3e} at {}",
            worst_abs.0, worst_abs.1
        );
        assert!(checked >= 40);
    }

    #[test]
    fn overfits_one_fixed_batch() {
        let cfg = VitConfig {
            bands: 4,
            img: 16,
            patch: 4,
            dim: 32,
            depth: 2,
            heads: 4,
            mlp_dim: 64,
            decoder_dim: 32,
            decoder_depth: 1,
        };
        let mut model = Vit::new(cfg.clone(), 11);
        let mut rng = Rng::new(3);
        let batch = random_batch(&mut rng, 4, &cfg);
        // A fixed step seed keeps the masks identical across steps, so the returned losses are
        // the masked MSE of the same patches before each update.
        let step_seed = 0xC0FFEE;
        let eval_masks = model.sample_masks(4, 0.5, 999);
        let eval_before = model.loss_and_grads(&batch, &eval_masks, false).0;
        let mut losses = Vec::new();
        for _ in 0..150 {
            losses.push(model.mae_step(&batch, 0.5, 3e-3, step_seed));
        }
        let eval_after = model.loss_and_grads(&batch, &eval_masks, false).0;
        println!("masked MSE step 0   = {:.6}", losses[0]);
        println!("masked MSE step 50  = {:.6}", losses[50]);
        println!("masked MSE step 149 = {:.6}", losses[149]);
        println!("held-out masks (seed 999): before {eval_before:.6}, after {eval_after:.6}");
        assert!(losses.iter().all(|l| l.is_finite()));
        assert!(
            losses[149] <= 0.5 * losses[0],
            "loss went from {} to {}, less than 50% reduction",
            losses[0],
            losses[149]
        );
    }

    /// Synthetic multispectral chip with structure a masked model can learn. A shared smooth field
    /// (a gradient plus a sinusoidal texture) is drawn per chip from `rng`. Each band gets its own
    /// gain, offset and a weak band-specific texture, plus a little noise. The per-band offsets
    /// are removed by `normalise_chip`, as they would be for real chips.
    fn structured_chip(rng: &mut Rng, cfg: &VitConfig) -> Vec<f32> {
        use std::f32::consts::TAU;
        let (bands, img) = (cfg.bands, cfg.img);
        let (gx, gy) = (2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0);
        let fx = 1.0 + rng.below(3) as f32;
        let fy = 1.0 + rng.below(3) as f32;
        let phase = TAU * rng.unit();
        let amp = 0.5 + 0.5 * rng.unit();
        let mut raw = Vec::with_capacity(bands * img * img);
        for _ in 0..bands {
            let offset = 0.1 + 0.8 * rng.unit();
            let gain = 0.5 + rng.unit();
            let tex_f = 2.0 + rng.below(3) as f32;
            for r in 0..img {
                for c in 0..img {
                    let y = r as f32 / img as f32;
                    let x = c as f32 / img as f32;
                    let shared = 0.5 * (gx * x + gy * y)
                        + amp * (TAU * fx * x + phase).sin() * (TAU * fy * y).cos();
                    let texture = 0.1 * (TAU * tex_f * (x + y)).sin();
                    let noise = 0.02 * (rng.unit() - 0.5);
                    raw.push(offset + gain * shared + texture + noise);
                }
            }
        }
        normalise_chip(&raw, bands, img * img)
    }

    /// Held-out masked MSE does not rise after training with fresh masks on every step. This is
    /// a non-regression check, not a generalisation check. At this scale (dim 16, one block, 64
    /// synthetic chips, 600 steps of 16-chip batches) held-out loss falls by about 11%, short of
    /// a 30% target, so improvement is not shown by this test.
    #[test]
    fn held_out_loss_does_not_regress_with_fresh_masks() {
        let cfg = VitConfig {
            bands: 4,
            img: 32,
            patch: 8,
            dim: 16,
            depth: 1,
            heads: 2,
            mlp_dim: 32,
            decoder_dim: 16,
            decoder_depth: 1,
        };
        const POOL_CHIPS: usize = 64;
        const HELD_CHIPS: usize = 8;
        const STEPS: usize = 600;
        const BATCH: usize = 16;
        const LR: f32 = 3e-3;

        let mut data_rng = Rng::new(0xDA7A);
        let pool: Vec<Vec<f32>> = (0..POOL_CHIPS)
            .map(|_| structured_chip(&mut data_rng, &cfg))
            .collect();
        let held: Vec<Vec<f32>> = (0..HELD_CHIPS)
            .map(|_| structured_chip(&mut data_rng, &cfg))
            .collect();

        let (before, after, losses) = fresh_mask_run(&cfg, &pool, &held, STEPS, BATCH, LR);

        println!(
            "fresh-mask non-regression: {POOL_CHIPS} train chips, batch {BATCH}, {HELD_CHIPS} held-out, \
             {STEPS} steps, mask ratio 0.5, lr {LR}"
        );
        for step in [0, 100, 200, 300, 400, 500, STEPS - 1] {
            println!("  train masked MSE step {step:>3} = {:.6}", losses[step]);
        }
        let change = 100.0 * (after - before) / before;
        println!("held-out masked MSE: before {before:.6}, after {after:.6}, change {change:.1}%");

        assert!(losses.iter().all(|l| l.is_finite()));
        assert!(before.is_finite() && after.is_finite());
        assert!(
            after <= before,
            "held-out masked MSE rose from {before} to {after} after training"
        );
    }

    /// Draws `k` distinct chips from `pool`, deterministically from `seed`.
    fn minibatch(pool: &[Vec<f32>], k: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = Rng::new(seed ^ 0xB47C_4000);
        let mut order: Vec<usize> = (0..pool.len()).collect();
        for i in 0..k {
            let j = i + rng.below(pool.len() - i);
            order.swap(i, j);
        }
        order[..k].iter().map(|&i| pool[i].clone()).collect()
    }

    /// Trains a fresh model with a new step seed on every step. Returns held-out masked MSE
    /// before and after training, and the training loss of each step.
    fn fresh_mask_run(
        cfg: &VitConfig,
        pool: &[Vec<f32>],
        held: &[Vec<f32>],
        steps: usize,
        batch: usize,
        lr: f32,
    ) -> (f64, f64, Vec<f32>) {
        let mut model = Vit::new(cfg.clone(), 21);
        let eval_masks = model.sample_masks(held.len(), 0.5, 0xE7A1);
        let before = model.loss_and_grads(held, &eval_masks, false).0;
        let mut losses = Vec::with_capacity(steps);
        for step in 0..steps {
            let step_seed = 0x5EED_0000u64 + step as u64;
            let chips = minibatch(pool, batch, step_seed);
            losses.push(model.mae_step(&chips, 0.5, lr, step_seed));
        }
        let after = model.loss_and_grads(held, &eval_masks, false).0;
        (before, after, losses)
    }

    #[test]
    fn save_load_round_trip_gives_identical_embed() {
        let cfg = VitConfig {
            bands: 3,
            img: 16,
            patch: 4,
            dim: 16,
            depth: 2,
            heads: 2,
            mlp_dim: 32,
            decoder_dim: 8,
            decoder_depth: 1,
        };
        let mut model = Vit::new(cfg.clone(), 3);
        let mut rng = Rng::new(4);
        let batch = random_batch(&mut rng, 2, &cfg);
        for s in 0..3 {
            model.mae_step(&batch, 0.5, 1e-3, s);
        }
        let chip = random_chip(&mut rng, cfg.bands * cfg.img * cfg.img);
        let before = model.embed(&chip);
        assert_eq!(before.len(), cfg.n_patches() * cfg.dim);

        let path =
            std::env::temp_dir().join(format!("eofold_vit_roundtrip_{}.bin", std::process::id()));
        model.save(&path).unwrap();
        let loaded = Vit::load(&path).unwrap();
        let file_len = std::fs::metadata(&path).unwrap().len() as usize;
        std::fs::remove_file(&path).ok();

        assert_eq!(file_len, HEADER_BYTES + 4 * model.num_params());
        assert_eq!(loaded.config(), model.config());
        assert_eq!(loaded.num_params(), model.num_params());
        assert_eq!(loaded.embed(&chip), before);

        // A file with a valid header but a short parameter block must be rejected.
        let short =
            std::env::temp_dir().join(format!("eofold_vit_short_{}.bin", std::process::id()));
        {
            let mut w = BufWriter::new(File::create(&short).unwrap());
            for v in cfg.fields() {
                w.write_all(&(v as u64).to_le_bytes()).unwrap();
            }
            w.write_all(&[0u8; 8]).unwrap();
            w.flush().unwrap();
        }
        assert!(Vit::load(&short).is_err());
        std::fs::remove_file(&short).ok();
    }

    #[test]
    #[ignore]
    fn timing_default_config() {
        let cfg = VitConfig::default();
        let mut model = Vit::new(cfg.clone(), 1);
        let mut rng = Rng::new(2);
        let batch = random_batch(&mut rng, 8, &cfg);
        let chip = random_chip(&mut rng, cfg.bands * cfg.img * cfg.img);
        println!("default config: num_params = {}", model.num_params());

        let mut step_ms = Vec::new();
        for s in 0..6 {
            let t0 = Instant::now();
            model.mae_step(&batch, 0.75, 1e-3, s);
            step_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let first = step_ms[0];
        let timed = &step_ms[1..];
        let mean = timed.iter().sum::<f64>() / timed.len() as f64;
        let min = timed.iter().cloned().fold(f64::INFINITY, f64::min);
        println!("mae_step batch 8: first {first:.2} ms, mean {mean:.2} ms, min {min:.2} ms (5 timed after warm-up)");

        let mut embed_ms = Vec::new();
        for _ in 0..6 {
            let t0 = Instant::now();
            let out = model.embed(&chip);
            embed_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(out.len(), cfg.n_patches() * cfg.dim);
        }
        let embed_mean = embed_ms[1..].iter().sum::<f64>() / 5.0;
        println!("embed one chip: mean {embed_mean:.2} ms (5 timed after warm-up)");
    }
}
