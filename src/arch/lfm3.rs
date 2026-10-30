//! lfm3 — LiquidAI's LFM3 architecture (`LiquidAI/LFM3-1.7B`, `model_type: lfm3`), organised like
//! [`crate::arch::lfm2`]: one subsystem, `crate::arch::lfm3::core::Lfm3`, loaded straight from the real HF
//! safetensors checkpoint via [`crate::data::safetensors::Checkpoint`]. No torch, no ONNX, no llama.cpp.

pub mod core {
    //! `lfm3::core` — a from-scratch CPU forward pass for LFM3, with a KV/conv-state incremental decode path and an
    //! independent full-sequence path.
    //!
    //! Every op below was read out of the checkpoint's own `modeling_lfm3.py`, `configuration_lfm3.py`,
    //! `lfm3_conv.py` and `config.json` (revision `ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7`), not guessed from the
    //! architecture name. **Parity with the reference implementation is NOT established**: there is no `transformers`
    //! on this box (the no-Python rule), so no reference logits exist to diff against. What was checked instead is in
    //! `docs/LFM3.md` (full-sequence vs incremental agreement, finiteness, per-layer references on tiny random
    //! weights written from the same reading, plausibility of bits/byte on English text).
    //!
    //! **The architecture, exactly** (`config.json`): 24 layers, `hidden=2048`, per-layer `layer_types` =
    //! 13 gated short convolutions, 5 sliding-window attention (window 256) and 6 global attention layers; GQA
    //! `16 heads / 4 kv-heads`, `head_dim=128`; SwiGLU FFN `intermediate=7680` (`w2(silu(w1 x) * w3 x)`); tied
    //! embeddings, vocab `128000`. What this family does that LFM2 ([`crate::arch::lfm2`]) does not:
    //!
    //! 1. **Sandwich norm** (`use_sandwich_norm`): `h = h + post_operator_norm(op(operator_norm(h)))` and
    //!    `h = h + post_ffn_norm(ffn(ffn_norm(h)))`: an RMSNorm on the operator and FFN outputs before they enter the
    //!    residual stream.
    //! 2. **Attention is gated**: `gate_proj: hidden -> n_heads`, `sigmoid` of it scales each head's output before
    //!    `o_proj` (the gate reads the same normed input as `q/k/v_proj`), plus per-head Q/K RMSNorm (before RoPE).
    //! 3. **Two RoPE tables by layer type**: `full_attention` layers use `theta=1e6` and `partial_rotary_factor=0.5`
    //!    (only the first `0.5 * head_dim / 2 = 32` frequency pairs rotate, the other 32 have inverse frequency 0, so
    //!    those dims are left alone; the frequencies keep the progression of the FULL head dim, `theta^(-2i/head_dim)`),
    //!    `sliding_attention` layers use `theta=1e4` over all 64 pairs. Split-half (`rotate_half`) convention.
    //! 4. **Short convolution of width 7**, no bias: `in_proj: hidden -> 3*hidden` chunked `(B, C, x)` along the
    //!    channel axis, `B*x` through a causal depthwise FIR (`out[t] = sum_k w[k] * (B*x)[t-6+k]`), then `C * conv`,
    //!    `out_proj`. The decode state is the last 6 values of `B*x` per channel.
    //! 5. **Sliding window**: a query at position `p` attends to keys `p-255 ..= p` (the mask is
    //!    `kv_idx > q_idx - sliding_window`), global layers to `0 ..= p`.
    //!
    //! `embedding_norm` is, as in LFM2, the FINAL norm (applied once after the last layer, before the tied lm_head).
    //!
    //! **Numerics.** The checkpoint is bf16. Weights stay bf16 in memory (3.46 GB, `u16`) and are widened to f32
    //! inside the kernels; activations are f32 throughout. The reference runs bf16 activations with f32 inside norm,
    //! softmax and RoPE, so this port is a higher-precision variant of it, not a bit-for-bit copy.
    //!
    //! **Two paths.** [`Lfm3::forward_hidden`]/[`Lfm3::step`] carry a [`State`] (KV cache for attention layers, trimmed
    //! to the window on sliding layers; conv window for conv layers) and are what decoding and scoring use.
    //! [`Lfm3::forward_full`] runs a whole sequence with no state at all, with its own attention and convolution
    //! loops written in the plainest form (explicit index masks, bounds-checked conv taps); comparing the two catches
    //! cache, trimming and chunking bugs.

    use crate::data::safetensors::Checkpoint;
    use rayon::prelude::*;

    /// Hidden width.
    pub const HIDDEN: usize = 2048;
    /// Vocabulary size (tied embed/lm_head).
    pub const VOCAB: usize = 128_000;
    /// `<|startoftext|>`, the bos the tokenizer's template puts in front of every sequence.
    pub const BOS: u32 = 124_894;
    /// `<|im_start|>`.
    pub const IM_START: u32 = 124_899;
    /// `<|im_end|>`, the eos of the chat template.
    pub const EOS: u32 = 124_900;

    /// The operator of one layer (`config.layer_types`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Kind {
        /// Gated short convolution (`conv`).
        Conv,
        /// Sliding-window attention (`sliding_attention`).
        Sliding,
        /// Global attention (`full_attention`).
        Full,
    }

    /// Everything the forward needs from `config.json`; [`Cfg::lfm3_1_7b`] is the shipped model, smaller ones exist
    /// for the unit tests.
    #[derive(Clone, Debug)]
    pub struct Cfg {
        /// `hidden_size`.
        pub hidden: usize,
        /// `vocab_size`.
        pub vocab: usize,
        /// `intermediate_size`.
        pub ffn: usize,
        /// `num_attention_heads`.
        pub heads: usize,
        /// `num_key_value_heads`.
        pub kv_heads: usize,
        /// `head_dim`.
        pub head_dim: usize,
        /// `conv_L_cache`.
        pub conv_k: usize,
        /// `sliding_window`.
        pub window: usize,
        /// `norm_eps`.
        pub eps: f32,
        /// `rope_parameters.full_attention.rope_theta`.
        pub theta_full: f64,
        /// `rope_parameters.sliding_attention.rope_theta`.
        pub theta_sliding: f64,
        /// `rope_parameters.full_attention.partial_rotary_factor`.
        pub partial_full: f64,
        /// `layer_types`.
        pub kinds: Vec<Kind>,
    }

    impl Cfg {
        /// `LiquidAI/LFM3-1.7B` exactly as `config.json` states it.
        pub fn lfm3_1_7b() -> Cfg {
            use Kind::{Conv, Full, Sliding};
            Cfg {
                hidden: HIDDEN,
                vocab: VOCAB,
                ffn: 7680,
                heads: 16,
                kv_heads: 4,
                head_dim: 128,
                conv_k: 7,
                window: 256,
                eps: 1e-5,
                theta_full: 1_000_000.0,
                theta_sliding: 10_000.0,
                partial_full: 0.5,
                kinds: vec![
                    Conv, Conv, Full, Conv, Sliding, Conv, Full, Conv, Sliding, Conv, Full, Conv,
                    Sliding, Conv, Full, Conv, Sliding, Conv, Full, Conv, Sliding, Conv, Full,
                    Conv,
                ],
            }
        }

        /// Inverse frequencies of the RoPE of a layer kind, in the zero-tail layout of
        /// `Lfm3RotaryEmbedding.compute_default_rope_parameters`: `head_dim/2` entries, the first
        /// `int(partial * head_dim) / 2` follow `theta^(-2i/head_dim)`, the rest are 0.
        pub fn inv_freq(&self, kind: Kind) -> Vec<f32> {
            let half = self.head_dim / 2;
            let (theta, partial) = match kind {
                Kind::Full => (self.theta_full, self.partial_full),
                _ => (self.theta_sliding, 1.0),
            };
            let angles = ((partial * self.head_dim as f64) as usize) / 2;
            (0..half)
                .map(|i| {
                    if i < angles {
                        (1.0 / theta.powf((2 * i) as f64 / self.head_dim as f64)) as f32
                    } else {
                        0.0
                    }
                })
                .collect()
        }
    }

    // -- kernels ----------------------------------------------------------------------------------------------

    /// bf16 -> f32 is a 16-bit shift.
    #[inline(always)]
    fn bf(x: u16) -> f32 {
        f32::from_bits(u32::from(x) << 16)
    }

    /// f32 -> bf16, round to nearest even (used by the random-weight fixtures and the loader's narrowing of values
    /// that were widened from bf16, which is exact).
    #[inline]
    pub(crate) fn to_bf16(x: f32) -> u16 {
        let b = x.to_bits();
        if x.is_nan() {
            return ((b >> 16) | 0x40) as u16;
        }
        let r = 0x7fff + ((b >> 16) & 1);
        ((b.wrapping_add(r)) >> 16) as u16
    }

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

    /// `sum_i bf16(w[i]) * x[i]`, 16 independent lanes.
    #[inline]
    fn dot_bf16(w: &[u16], x: &[f32]) -> f32 {
        let mut acc = [0f32; 16];
        let (wc, xc) = (w.chunks_exact(16), x.chunks_exact(16));
        let (wr, xr) = (wc.remainder(), xc.remainder());
        for (a, b) in wc.zip(xc) {
            for j in 0..16 {
                acc[j] = fma(bf(a[j]), b[j], acc[j]);
            }
        }
        let mut s: f32 = acc.iter().sum();
        for (a, b) in wr.iter().zip(xr) {
            s = fma(bf(*a), *b, s);
        }
        s
    }

    /// An `MR x NR` register tile: `out[r][t] = sum_k w[r][k] * x[t][k]`. With AVX2 + FMA (the `x86-64-v3` build
    /// this model needs) it is `MR * NR` ymm accumulators fed by one load per row and per token per eight values of
    /// `k`; elsewhere it is [`tile_scalar`].
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    #[inline(always)]
    fn tile<const MR: usize, const NR: usize>(w: [&[f32]; MR], x: [&[f32]; NR]) -> [[f32; NR]; MR] {
        use std::arch::x86_64::*;
        let len = w[0].len();
        assert!(w.iter().all(|r| r.len() == len) && x.iter().all(|r| r.len() == len));
        let full = len / 8 * 8;
        // SAFETY: every load reads `k..k + 8` with `k + 8 <= full <= len`, and every slice has `len` elements
        // (asserted above); the target features are enabled by the cfg.
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); NR]; MR];
            let mut k = 0;
            while k < full {
                let mut xv = [_mm256_setzero_ps(); NR];
                for t in 0..NR {
                    xv[t] = _mm256_loadu_ps(x[t].as_ptr().add(k));
                }
                for r in 0..MR {
                    let wv = _mm256_loadu_ps(w[r].as_ptr().add(k));
                    for t in 0..NR {
                        acc[r][t] = _mm256_fmadd_ps(wv, xv[t], acc[r][t]);
                    }
                }
                k += 8;
            }
            let mut out = [[0f32; NR]; MR];
            for r in 0..MR {
                for t in 0..NR {
                    let mut lanes = [0f32; 8];
                    _mm256_storeu_ps(lanes.as_mut_ptr(), acc[r][t]);
                    let mut s: f32 = lanes.iter().sum();
                    for kk in full..len {
                        s = fma(w[r][kk], x[t][kk], s);
                    }
                    out[r][t] = s;
                }
            }
            out
        }
    }

    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )))]
    #[inline(always)]
    fn tile<const MR: usize, const NR: usize>(w: [&[f32]; MR], x: [&[f32]; NR]) -> [[f32; NR]; MR] {
        tile_scalar(w, x)
    }

    /// Portable `MR x NR` tile: eight lanes per (row, token) pair in plain arrays. The AVX2 tile is checked against it
    /// in the tests; builds without AVX2 + FMA run it.
    #[allow(dead_code)]
    #[inline(always)]
    fn tile_scalar<const MR: usize, const NR: usize>(
        w: [&[f32]; MR],
        x: [&[f32]; NR],
    ) -> [[f32; NR]; MR] {
        let len = w[0].len();
        let full = len / 8 * 8;
        let mut acc = [[[0f32; 8]; NR]; MR];
        let mut k = 0;
        while k < full {
            let mut xv = [[0f32; 8]; NR];
            for t in 0..NR {
                xv[t].copy_from_slice(&x[t][k..k + 8]);
            }
            for r in 0..MR {
                let mut wv = [0f32; 8];
                wv.copy_from_slice(&w[r][k..k + 8]);
                for t in 0..NR {
                    for j in 0..8 {
                        acc[r][t][j] = fma(wv[j], xv[t][j], acc[r][t][j]);
                    }
                }
            }
            k += 8;
        }
        let mut out = [[0f32; NR]; MR];
        for r in 0..MR {
            for t in 0..NR {
                let mut s: f32 = acc[r][t].iter().sum();
                for kk in full..len {
                    s = fma(w[r][kk], x[t][kk], s);
                }
                out[r][t] = s;
            }
        }
        out
    }

    /// A dense `[out, in]` row-major bf16 weight, `y[o] = sum_i w[o*in+i] * x[i]` (`nn.Linear(bias=False)`).
    pub(crate) struct Mat {
        pub(crate) w: Vec<u16>,
        pub(crate) out_dim: usize,
        pub(crate) in_dim: usize,
    }

    impl Mat {
        /// `y[t*out + o] = sum_i w[o*in + i] * x[t*in + i]` for `t in 0..n`.
        ///
        /// `n == 1` is a bf16 GEMV (memory bound, row-parallel). `n > 1` is a tiled GEMM: a task owns a block of
        /// output rows, widens them to f32 once, and sweeps every token past them in 4x2 register tiles; the block's
        /// result is laid out `[token][row]` and transposed into `y` afterwards.
        pub(crate) fn apply(&self, x: &[f32], n: usize, y: &mut [f32]) {
            let (o, i) = (self.out_dim, self.in_dim);
            assert_eq!(x.len(), n * i, "apply: x length");
            assert_eq!(y.len(), n * o, "apply: y length");
            if n == 1 {
                y.par_chunks_mut(16)
                    .zip(self.w.par_chunks(16 * i))
                    .for_each(|(yo, wr)| {
                        for (v, row) in yo.iter_mut().zip(wr.chunks(i)) {
                            *v = dot_bf16(row, x);
                        }
                    });
                return;
            }
            let rb_max = if i > 4096 { 8 } else { 16 };
            let mut buf = vec![0f32; n * o];
            buf.par_chunks_mut(n * rb_max)
                .zip(self.w.par_chunks(rb_max * i))
                .for_each(|(out, wrows)| {
                    let rb = wrows.len() / i;
                    let mut wf = vec![0f32; rb * i];
                    for (d, s) in wf.iter_mut().zip(wrows) {
                        *d = bf(*s);
                    }
                    // token blocks of 63 keep the block's activations (63 * in * 4 bytes) in L2 while every row quad of
                    // the task sweeps them; a quad's four widened rows stay in L1 across the block's token triples
                    let mut tb = 0;
                    while tb < n {
                        let te = (tb + 63).min(n);
                        let mut r0 = 0;
                        while r0 < rb {
                            let q = (rb - r0).min(4);
                            let rows = |r: usize| &wf[(r0 + r) * i..(r0 + r + 1) * i];
                            let mut t = tb;
                            while t < te {
                                let m = (te - t).min(3);
                                let xs = |u: usize| &x[(t + u) * i..(t + u + 1) * i];
                                macro_rules! go {
                                    ($mr:literal, $nr:literal) => {{
                                        let mut wr: [&[f32]; $mr] = [&[]; $mr];
                                        for (r, slot) in wr.iter_mut().enumerate() {
                                            *slot = rows(r);
                                        }
                                        let mut xr: [&[f32]; $nr] = [&[]; $nr];
                                        for (u, slot) in xr.iter_mut().enumerate() {
                                            *slot = xs(u);
                                        }
                                        let res = tile::<$mr, $nr>(wr, xr);
                                        for r in 0..$mr {
                                            for u in 0..$nr {
                                                out[(t + u) * rb + r0 + r] = res[r][u];
                                            }
                                        }
                                    }};
                                }
                                match (q, m) {
                                    (4, 3) => go!(4, 3),
                                    (4, 2) => go!(4, 2),
                                    (4, 1) => go!(4, 1),
                                    _ => {
                                        for r in 0..q {
                                            for u in 0..m {
                                                out[(t + u) * rb + r0 + r] =
                                                    tile::<1, 1>([rows(r)], [xs(u)])[0][0];
                                            }
                                        }
                                    }
                                }
                                t += m;
                            }
                            r0 += q;
                        }
                        tb = te;
                    }
                });
            let blocks = buf.chunks(n * rb_max).collect::<Vec<_>>();
            y.par_chunks_mut(o).enumerate().for_each(|(t, yrow)| {
                for (b, blk) in blocks.iter().enumerate() {
                    let rb = blk.len() / n;
                    yrow[b * rb_max..b * rb_max + rb].copy_from_slice(&blk[t * rb..(t + 1) * rb]);
                }
            });
        }

        /// Row `r` widened to f32 (the embedding lookup).
        pub(crate) fn row_f32(&self, r: usize, out: &mut [f32]) {
            for (d, s) in out
                .iter_mut()
                .zip(&self.w[r * self.in_dim..(r + 1) * self.in_dim])
            {
                *d = bf(*s);
            }
        }
    }

    /// `x * rsqrt(mean(x^2) + eps) * w` (the weight is NOT offset by 1), accumulated in f32.
    pub(crate) fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        let n = x.len() as f32;
        let var = x.iter().map(|v| v * v).sum::<f32>() / n;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..x.len() {
            out[i] = x[i] * inv * w[i];
        }
    }

    fn rmsnorm_rows(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        let d = w.len();
        out.par_chunks_mut(d)
            .zip(x.par_chunks(d))
            .for_each(|(o, r)| rmsnorm(r, w, eps, o));
    }

    #[inline]
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    #[inline]
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    // -- model --------------------------------------------------------------------------------------------------

    pub(crate) enum Op {
        Attn {
            q_proj: Mat,
            k_proj: Mat,
            v_proj: Mat,
            o_proj: Mat,
            gate_proj: Mat,
            q_norm: Vec<f32>,
            k_norm: Vec<f32>,
        },
        Conv {
            in_proj: Mat,
            /// `[hidden, conv_k]`, one causal tap set per channel (`conv.weight` is `[hidden, 1, conv_k]`).
            conv_w: Vec<f32>,
            out_proj: Mat,
        },
    }

    struct Layer {
        kind: Kind,
        op: Op,
        operator_norm: Vec<f32>,
        post_operator_norm: Vec<f32>,
        ffn_norm: Vec<f32>,
        post_ffn_norm: Vec<f32>,
        w1: Mat,
        w2: Mat,
        w3: Mat,
    }

    /// The whole model: bf16 weights in memory, f32 norm vectors and conv taps.
    pub struct Lfm3 {
        cfg: Cfg,
        embed: Mat,
        embedding_norm: Vec<f32>,
        layers: Vec<Layer>,
        /// Inverse frequencies per kind (`[full, sliding]`).
        inv_full: Vec<f32>,
        inv_sliding: Vec<f32>,
    }

    /// Per-layer decode state.
    enum LayerState {
        /// The last `conv_k - 1 + slack` values of `B*x`, oldest first, `[(conv_k-1+slack) * hidden]` (rows before
        /// the start of the sequence are zeros, which is the conv's own zero padding).
        Conv { hist: Vec<f32> },
        /// Cached keys and values, `[stored][kv_heads * head_dim]`; `base` is the absolute position of the first
        /// stored row (sliding layers drop rows that fell out of every future window).
        Attn {
            k: Vec<f32>,
            v: Vec<f32>,
            base: usize,
            slack: usize,
        },
    }

    /// The decode state of a sequence: KV cache on attention layers, conv window on conv layers.
    pub struct State {
        pos: usize,
        slack: usize,
        layers: Vec<LayerState>,
    }

    impl State {
        /// Number of tokens consumed so far.
        pub fn pos(&self) -> usize {
            self.pos
        }
        /// Rewind the state by `r` tokens: `r` must be at most the `slack` the state was made with
        /// ([`Lfm3::new_state_slack`]) and at most the length of the last block consumed. Global layers drop their
        /// last `r` cached rows, sliding layers keep `slack` rows beyond the window so the rows before the dropped
        /// ones are still there, conv layers shift their window back (the rows that fall off the front are zeroed:
        /// they are older than anything a block of at least `r` tokens reads). Speculative decoding uses this to
        /// discard rejected draft tokens. `hidden` and `kv_dim` are the model's `hidden` and `kv_heads * head_dim`.
        pub fn rewind(&mut self, r: usize, hidden: usize, kv_dim: usize) {
            assert!(
                r <= self.slack && r <= self.pos,
                "rewind {r} beyond slack {} / pos {}",
                self.slack,
                self.pos
            );
            self.pos -= r;
            for l in self.layers.iter_mut() {
                match l {
                    LayerState::Conv { hist } => {
                        let len = hist.len();
                        hist.copy_within(0..len - r * hidden, r * hidden);
                        hist[..r * hidden].fill(0.0);
                    }
                    LayerState::Attn { k, v, .. } => {
                        let keep = k.len() - r * kv_dim;
                        k.truncate(keep);
                        v.truncate(keep);
                    }
                }
            }
        }
        /// Bytes held by this state.
        pub fn size_bytes(&self) -> usize {
            self.layers
                .iter()
                .map(|l| match l {
                    LayerState::Conv { hist } => hist.len() * 4,
                    LayerState::Attn { k, v, .. } => (k.len() + v.len()) * 4,
                })
                .sum()
        }
    }

    pub(crate) fn tensor(ckpt: &Checkpoint, name: &str) -> Vec<f32> {
        ckpt.tensor(name)
            .unwrap_or_else(|e| panic!("missing tensor {name}: {e}"))
            .values
    }

    /// Reads a projection as bf16. The loader widens bf16 to f32 exactly, so narrowing again is exact; the f32 copy
    /// lives only for the duration of this call.
    pub(crate) fn mat(ckpt: &Checkpoint, name: &str, out_dim: usize, in_dim: usize) -> Mat {
        let t = tensor(ckpt, name);
        assert_eq!(t.len(), out_dim * in_dim, "{name} shape mismatch");
        Mat {
            w: t.iter().map(|&v| to_bf16(v)).collect(),
            out_dim,
            in_dim,
        }
    }

    impl Lfm3 {
        /// Load every tensor, by its exact HF name (confirmed against the real safetensors header). Panics with the
        /// missing name on any mismatch rather than loading a partial model.
        pub fn load(ckpt: &Checkpoint) -> Self {
            let cfg = Cfg::lfm3_1_7b();
            let h = cfg.hidden;
            let (qd, kd) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
            let embed = mat(ckpt, "model.embed_tokens.weight", cfg.vocab, h);
            let embedding_norm = tensor(ckpt, "model.embedding_norm.weight");
            assert_eq!(embedding_norm.len(), h);
            let mut layers = Vec::with_capacity(cfg.kinds.len());
            for (i, &kind) in cfg.kinds.iter().enumerate() {
                let p = format!("model.layers.{i}");
                let op = if kind == Kind::Conv {
                    let conv_w = tensor(ckpt, &format!("{p}.conv.conv.weight"));
                    assert_eq!(conv_w.len(), h * cfg.conv_k, "conv weight shape mismatch");
                    Op::Conv {
                        in_proj: mat(ckpt, &format!("{p}.conv.in_proj.weight"), 3 * h, h),
                        conv_w,
                        out_proj: mat(ckpt, &format!("{p}.conv.out_proj.weight"), h, h),
                    }
                } else {
                    Op::Attn {
                        q_proj: mat(ckpt, &format!("{p}.self_attn.q_proj.weight"), qd, h),
                        k_proj: mat(ckpt, &format!("{p}.self_attn.k_proj.weight"), kd, h),
                        v_proj: mat(ckpt, &format!("{p}.self_attn.v_proj.weight"), kd, h),
                        o_proj: mat(ckpt, &format!("{p}.self_attn.o_proj.weight"), h, qd),
                        gate_proj: mat(
                            ckpt,
                            &format!("{p}.self_attn.gate_proj.weight"),
                            cfg.heads,
                            h,
                        ),
                        q_norm: tensor(ckpt, &format!("{p}.self_attn.q_norm.weight")),
                        k_norm: tensor(ckpt, &format!("{p}.self_attn.k_norm.weight")),
                    }
                };
                layers.push(Layer {
                    kind,
                    op,
                    operator_norm: tensor(ckpt, &format!("{p}.operator_norm.weight")),
                    post_operator_norm: tensor(ckpt, &format!("{p}.post_operator_norm.weight")),
                    ffn_norm: tensor(ckpt, &format!("{p}.ffn_norm.weight")),
                    post_ffn_norm: tensor(ckpt, &format!("{p}.post_ffn_norm.weight")),
                    w1: mat(ckpt, &format!("{p}.feed_forward.w1.weight"), cfg.ffn, h),
                    w2: mat(ckpt, &format!("{p}.feed_forward.w2.weight"), h, cfg.ffn),
                    w3: mat(ckpt, &format!("{p}.feed_forward.w3.weight"), cfg.ffn, h),
                });
            }
            Self::assemble(cfg, embed, embedding_norm, layers)
        }

        fn assemble(cfg: Cfg, embed: Mat, embedding_norm: Vec<f32>, layers: Vec<Layer>) -> Self {
            Lfm3 {
                inv_full: cfg.inv_freq(Kind::Full),
                inv_sliding: cfg.inv_freq(Kind::Sliding),
                cfg,
                embed,
                embedding_norm,
                layers,
            }
        }

        /// The configuration this model was built with.
        pub fn cfg(&self) -> &Cfg {
            &self.cfg
        }

        /// Bytes of weights resident (bf16 matrices plus f32 vectors).
        pub fn weight_bytes(&self) -> usize {
            let m = |m: &Mat| m.w.len() * 2;
            let mut b = m(&self.embed) + self.embedding_norm.len() * 4;
            for l in &self.layers {
                b += m(&l.w1) + m(&l.w2) + m(&l.w3);
                b += (l.operator_norm.len()
                    + l.post_operator_norm.len()
                    + l.ffn_norm.len()
                    + l.post_ffn_norm.len())
                    * 4;
                b += match &l.op {
                    Op::Attn {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        gate_proj,
                        q_norm,
                        k_norm,
                    } => {
                        m(q_proj)
                            + m(k_proj)
                            + m(v_proj)
                            + m(o_proj)
                            + m(gate_proj)
                            + (q_norm.len() + k_norm.len()) * 4
                    }
                    Op::Conv {
                        in_proj,
                        conv_w,
                        out_proj,
                    } => m(in_proj) + m(out_proj) + conv_w.len() * 4,
                };
            }
            b
        }

        /// A fresh decode state (position 0, empty caches, zero conv window).
        pub fn new_state(&self) -> State {
            self.new_state_slack(0)
        }

        /// A fresh decode state that can later be rewound by up to `slack` tokens ([`State::rewind`]).
        pub fn new_state_slack(&self, slack: usize) -> State {
            let c = &self.cfg;
            State {
                pos: 0,
                slack,
                layers: self
                    .layers
                    .iter()
                    .map(|l| match l.kind {
                        Kind::Conv => LayerState::Conv {
                            hist: vec![0.0; (c.conv_k - 1 + slack) * c.hidden],
                        },
                        _ => LayerState::Attn {
                            k: Vec::new(),
                            v: Vec::new(),
                            base: 0,
                            slack,
                        },
                    })
                    .collect(),
            }
        }

        fn embed_rows(&self, ids: &[u32]) -> Vec<f32> {
            let h = self.cfg.hidden;
            let mut x = vec![0f32; ids.len() * h];
            x.par_chunks_mut(h)
                .zip(ids.par_iter())
                .for_each(|(row, &id)| {
                    assert!((id as usize) < self.cfg.vocab, "token id {id} out of vocab");
                    self.embed.row_f32(id as usize, row);
                });
            x
        }

        /// Cos/sin tables `[n][head_dim/2]` for positions `pos0 .. pos0+n` (f32 angle, like the reference's
        /// `position_ids.float() * inv_freq`).
        fn rope_tables(&self, kind: Kind, pos0: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
            let inv = if kind == Kind::Full {
                &self.inv_full
            } else {
                &self.inv_sliding
            };
            let half = inv.len();
            let mut cs = vec![0f32; n * half];
            let mut sn = vec![0f32; n * half];
            for t in 0..n {
                let p = (pos0 + t) as f32;
                for i in 0..half {
                    let a = p * inv[i];
                    cs[t * half + i] = a.cos();
                    sn[t * half + i] = a.sin();
                }
            }
            (cs, sn)
        }

        /// `rotate_half` RoPE on `heads` heads of one token, in place.
        fn rope_token(v: &mut [f32], heads: usize, d: usize, cs: &[f32], sn: &[f32]) {
            let half = d / 2;
            for h in 0..heads {
                let s = &mut v[h * d..(h + 1) * d];
                for i in 0..half {
                    let (x1, x2) = (s[i], s[i + half]);
                    s[i] = x1 * cs[i] - x2 * sn[i];
                    s[i + half] = x2 * cs[i] + x1 * sn[i];
                }
            }
        }

        /// The projections of an attention layer: normed, RoPE'd `q [n][heads*d]`, `k`, `v [n][kv*d]`, and the
        /// sigmoid gate `[n][heads]`.
        #[allow(clippy::type_complexity)]
        fn attn_inputs(
            &self,
            l: &Layer,
            normed: &[f32],
            n: usize,
            pos0: usize,
        ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let c = &self.cfg;
            let Op::Attn {
                q_proj,
                k_proj,
                v_proj,
                gate_proj,
                q_norm,
                k_norm,
                ..
            } = &l.op
            else {
                unreachable!("attention layer")
            };
            let (d, qd, kd) = (c.head_dim, c.heads * c.head_dim, c.kv_heads * c.head_dim);
            let mut q = vec![0f32; n * qd];
            let mut k = vec![0f32; n * kd];
            let mut v = vec![0f32; n * kd];
            let mut g = vec![0f32; n * c.heads];
            q_proj.apply(normed, n, &mut q);
            k_proj.apply(normed, n, &mut k);
            v_proj.apply(normed, n, &mut v);
            gate_proj.apply(normed, n, &mut g);
            for x in g.iter_mut() {
                *x = sigmoid(*x);
            }
            let (cs, sn) = self.rope_tables(l.kind, pos0, n);
            let half = d / 2;
            q.par_chunks_mut(qd)
                .zip(k.par_chunks_mut(kd))
                .enumerate()
                .for_each(|(t, (qt, kt))| {
                    // per-head Q/K RMSNorm first, then RoPE (`apply_rotary_pos_emb` runs after `q_norm`/`k_norm`)
                    let mut tmp = vec![0f32; d];
                    for h in 0..c.heads {
                        let s = &mut qt[h * d..(h + 1) * d];
                        tmp.copy_from_slice(s);
                        rmsnorm(&tmp, q_norm, c.eps, s);
                    }
                    for h in 0..c.kv_heads {
                        let s = &mut kt[h * d..(h + 1) * d];
                        tmp.copy_from_slice(s);
                        rmsnorm(&tmp, k_norm, c.eps, s);
                    }
                    Self::rope_token(
                        qt,
                        c.heads,
                        d,
                        &cs[t * half..(t + 1) * half],
                        &sn[t * half..(t + 1) * half],
                    );
                    Self::rope_token(
                        kt,
                        c.kv_heads,
                        d,
                        &cs[t * half..(t + 1) * half],
                        &sn[t * half..(t + 1) * half],
                    );
                });
            (q, k, v, g)
        }

        /// Attention over the cache (incremental path): append this block's keys/values, attend every query to
        /// `lo ..= p` (`lo = p - window + 1` on sliding layers, 0 on global ones), then drop what no later query can
        /// see. Returns `[n][heads*d]` with the sigmoid gate already applied.
        #[allow(clippy::too_many_arguments)]
        fn attn_cached(
            &self,
            kind: Kind,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            gate: &[f32],
            n: usize,
            pos0: usize,
            st: &mut LayerState,
        ) -> Vec<f32> {
            let c = &self.cfg;
            let LayerState::Attn {
                k: kc,
                v: vc,
                base,
                slack,
            } = st
            else {
                unreachable!("attention state")
            };
            let (d, kd) = (c.head_dim, c.kv_heads * c.head_dim);
            kc.extend_from_slice(k);
            vc.extend_from_slice(v);
            let group = c.heads / c.kv_heads;
            let scale = 1.0 / (d as f32).sqrt();
            let (kc_r, vc_r, base_v) = (&*kc, &*vc, *base);
            let mut out = vec![0f32; n * c.heads * d];
            out.par_chunks_mut(d).enumerate().for_each(|(idx, o)| {
                let (t, h) = (idx / c.heads, idx % c.heads);
                let p = pos0 + t;
                let lo = if kind == Kind::Sliding {
                    (p + 1).saturating_sub(c.window)
                } else {
                    0
                };
                let kvh = h / group;
                let qh = &q[t * c.heads * d + h * d..t * c.heads * d + (h + 1) * d];
                let mut scores = Vec::with_capacity(p + 1 - lo);
                for j in lo..=p {
                    let r = (j - base_v) * kd + kvh * d;
                    let ks = &kc_r[r..r + d];
                    let mut s = 0f32;
                    for e in 0..d {
                        s += qh[e] * ks[e];
                    }
                    scores.push(s * scale);
                }
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0f32;
                for s in scores.iter_mut() {
                    *s = (*s - m).exp();
                    z += *s;
                }
                for (jj, s) in scores.iter().enumerate() {
                    let w = s / z;
                    let r = (lo + jj - base_v) * kd + kvh * d;
                    let vs = &vc_r[r..r + d];
                    for e in 0..d {
                        o[e] += w * vs[e];
                    }
                }
                let g = gate[t * c.heads + h];
                for e in o.iter_mut() {
                    *e *= g;
                }
            });
            if kind == Kind::Sliding {
                // the next query is at pos0+n and reads back to pos0+n-window+1
                let keep_from = (pos0 + n + 1).saturating_sub(c.window + *slack);
                if keep_from > *base {
                    let drop = (keep_from - *base).min(kc.len() / kd);
                    kc.drain(..drop * kd);
                    vc.drain(..drop * kd);
                    *base += drop;
                }
            }
            out
        }

        /// Attention of a whole sequence with no state (the independent path): the key of query `p`, key `j` is
        /// visible iff `j <= p` and, on sliding layers, `j > p - window`.
        fn attn_full(
            &self,
            kind: Kind,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            gate: &[f32],
            n: usize,
        ) -> Vec<f32> {
            let c = &self.cfg;
            let (d, kd) = (c.head_dim, c.kv_heads * c.head_dim);
            let group = c.heads / c.kv_heads;
            let scale = 1.0 / (d as f32).sqrt();
            let mut out = vec![0f32; n * c.heads * d];
            out.par_chunks_mut(d).enumerate().for_each(|(idx, o)| {
                let (p, h) = (idx / c.heads, idx % c.heads);
                let kvh = h / group;
                let visible = |j: usize| {
                    j <= p && (kind != Kind::Sliding || j as isize > p as isize - c.window as isize)
                };
                let mut scores = vec![f32::NEG_INFINITY; n];
                for j in 0..n {
                    if visible(j) {
                        let mut s = 0f32;
                        for e in 0..d {
                            s += q[p * c.heads * d + h * d + e] * k[j * kd + kvh * d + e];
                        }
                        scores[j] = s * scale;
                    }
                }
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0f32;
                for s in scores.iter_mut() {
                    *s = if *s == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (*s - m).exp()
                    };
                    z += *s;
                }
                for j in 0..n {
                    let w = scores[j] / z;
                    if w != 0.0 {
                        for e in 0..d {
                            o[e] += w * v[j * kd + kvh * d + e];
                        }
                    }
                }
                for e in o.iter_mut() {
                    *e *= gate[p * c.heads + h];
                }
            });
            out
        }

        /// `(B, C, x) = chunk(in_proj(normed))`, `Bx = B * x`; returns `(bx [n][hidden], cgate [n][hidden])`.
        fn conv_inputs(&self, l: &Layer, normed: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
            let h = self.cfg.hidden;
            let Op::Conv { in_proj, .. } = &l.op else {
                unreachable!("conv layer")
            };
            let mut bcx = vec![0f32; n * 3 * h];
            in_proj.apply(normed, n, &mut bcx);
            let mut bx = vec![0f32; n * h];
            let mut cg = vec![0f32; n * h];
            bx.par_chunks_mut(h)
                .zip(cg.par_chunks_mut(h))
                .zip(bcx.par_chunks(3 * h))
                .for_each(|((bxr, cr), row)| {
                    for ch in 0..h {
                        bxr[ch] = row[ch] * row[2 * h + ch];
                        cr[ch] = row[h + ch];
                    }
                });
            (bx, cg)
        }

        /// Causal conv through the window state (incremental path): `ext = [hist ; bx]`,
        /// `out[t][ch] = C[t][ch] * sum_k w[ch][k] * ext[t+k][ch]`, then the window becomes the last `k-1` rows.
        fn conv_cached(
            &self,
            l: &Layer,
            bx: &[f32],
            cg: &[f32],
            n: usize,
            st: &mut LayerState,
        ) -> Vec<f32> {
            let (h, kk) = (self.cfg.hidden, self.cfg.conv_k);
            let Op::Conv { conv_w, .. } = &l.op else {
                unreachable!("conv layer")
            };
            let LayerState::Conv { hist } = st else {
                unreachable!("conv state")
            };
            let hrows = hist.len() / h;
            let off = hrows - (kk - 1);
            let mut ext = Vec::with_capacity(hist.len() + n * h);
            ext.extend_from_slice(hist);
            ext.extend_from_slice(bx);
            let mut y = vec![0f32; n * h];
            y.par_chunks_mut(h).enumerate().for_each(|(t, yr)| {
                for ch in 0..h {
                    let mut acc = 0f32;
                    for k in 0..kk {
                        acc += conv_w[ch * kk + k] * ext[(off + t + k) * h + ch];
                    }
                    yr[ch] = cg[t * h + ch] * acc;
                }
            });
            hist.copy_from_slice(&ext[n * h..(n + hrows) * h]);
            y
        }

        /// Causal conv of a whole sequence with bounds-checked taps and no state (the independent path).
        fn conv_full(&self, l: &Layer, bx: &[f32], cg: &[f32], n: usize) -> Vec<f32> {
            let (h, kk) = (self.cfg.hidden, self.cfg.conv_k);
            let Op::Conv { conv_w, .. } = &l.op else {
                unreachable!("conv layer")
            };
            let mut y = vec![0f32; n * h];
            y.par_chunks_mut(h).enumerate().for_each(|(t, yr)| {
                for ch in 0..h {
                    let mut acc = 0f32;
                    for k in 0..kk {
                        let src = t as isize - (kk as isize - 1) + k as isize;
                        if src >= 0 {
                            acc += conv_w[ch * kk + k] * bx[src as usize * h + ch];
                        }
                    }
                    yr[ch] = cg[t * h + ch] * acc;
                }
            });
            y
        }

        /// One layer on a block of `n` rows `x` (residual stream, updated in place). `st` is the layer's state, or
        /// `None` for the stateless full-sequence path (which then starts at position 0).
        fn layer(
            &self,
            l: &Layer,
            x: &mut [f32],
            n: usize,
            pos0: usize,
            st: Option<&mut LayerState>,
        ) {
            let c = &self.cfg;
            let h = c.hidden;
            let mut normed = vec![0f32; n * h];
            rmsnorm_rows(x, &l.operator_norm, c.eps, &mut normed);
            let mut op_out = vec![0f32; n * h];
            match &l.op {
                Op::Attn { o_proj, .. } => {
                    let (q, k, v, g) = self.attn_inputs(l, &normed, n, pos0);
                    let a = match st {
                        Some(s) => self.attn_cached(l.kind, &q, &k, &v, &g, n, pos0, s),
                        None => self.attn_full(l.kind, &q, &k, &v, &g, n),
                    };
                    o_proj.apply(&a, n, &mut op_out);
                }
                Op::Conv { out_proj, .. } => {
                    let (bx, cg) = self.conv_inputs(l, &normed, n);
                    let y = match st {
                        Some(s) => self.conv_cached(l, &bx, &cg, n, s),
                        None => self.conv_full(l, &bx, &cg, n),
                    };
                    out_proj.apply(&y, n, &mut op_out);
                }
            }
            // sandwich norm: the operator output is normed before it joins the residual stream
            let mut post = vec![0f32; n * h];
            rmsnorm_rows(&op_out, &l.post_operator_norm, c.eps, &mut post);
            x.par_iter_mut()
                .zip(post.par_iter())
                .for_each(|(a, b)| *a += *b);

            rmsnorm_rows(x, &l.ffn_norm, c.eps, &mut normed);
            let mut g = vec![0f32; n * c.ffn];
            let mut u = vec![0f32; n * c.ffn];
            l.w1.apply(&normed, n, &mut g);
            l.w3.apply(&normed, n, &mut u);
            g.par_iter_mut()
                .zip(u.par_iter())
                .for_each(|(a, b)| *a = silu(*a) * b);
            l.w2.apply(&g, n, &mut op_out);
            rmsnorm_rows(&op_out, &l.post_ffn_norm, c.eps, &mut post);
            x.par_iter_mut()
                .zip(post.par_iter())
                .for_each(|(a, b)| *a += *b);
        }

        /// Run `ids` through the stack from the state's position and extend the state. Returns the FINAL-normed
        /// hidden rows `[ids.len()][hidden]` (feed them to [`Self::logits_of`]). Long blocks are processed in
        /// chunks of 256 tokens (bounds the activation memory; the result does not depend on the chunking).
        pub fn forward_hidden(&self, st: &mut State, ids: &[u32]) -> Vec<f32> {
            let h = self.cfg.hidden;
            let mut out = vec![0f32; ids.len() * h];
            let mut done = 0;
            for chunk in ids.chunks(256) {
                let n = chunk.len();
                let mut x = self.embed_rows(chunk);
                let pos0 = st.pos;
                for (l, ls) in self.layers.iter().zip(st.layers.iter_mut()) {
                    self.layer(l, &mut x, n, pos0, Some(ls));
                }
                st.pos += n;
                rmsnorm_rows(
                    &x,
                    &self.embedding_norm,
                    self.cfg.eps,
                    &mut out[done * h..(done + n) * h],
                );
                done += n;
            }
            out
        }

        /// The stateless full-sequence path: every position's final-normed hidden row, `[ids.len()][hidden]`.
        pub fn forward_full_hidden(&self, ids: &[u32]) -> Vec<f32> {
            let (h, n) = (self.cfg.hidden, ids.len());
            let mut x = self.embed_rows(ids);
            for l in &self.layers {
                self.layer(l, &mut x, n, 0, None);
            }
            let mut out = vec![0f32; n * h];
            rmsnorm_rows(&x, &self.embedding_norm, self.cfg.eps, &mut out);
            out
        }

        /// Logits `[n][vocab]` of final-normed hidden rows (tied lm_head). For long `n` use
        /// [`Self::for_each_logits`] instead: `n * 128000` f32 is 0.5 MB per row.
        pub fn logits_of(&self, hidden: &[f32], n: usize) -> Vec<f32> {
            let mut y = vec![0f32; n * self.cfg.vocab];
            self.embed.apply(hidden, n, &mut y);
            y
        }

        /// Logits of `rows` in batches of 32, handed to `f(row_index, logits)` one row at a time.
        pub fn for_each_logits(
            &self,
            hidden: &[f32],
            rows: usize,
            mut f: impl FnMut(usize, &[f32]),
        ) {
            let (h, v) = (self.cfg.hidden, self.cfg.vocab);
            for b in (0..rows).step_by(32) {
                let m = (rows - b).min(32);
                let y = self.logits_of(&hidden[b * h..(b + m) * h], m);
                for r in 0..m {
                    f(b + r, &y[r * v..(r + 1) * v]);
                }
            }
        }

        /// Full-sequence logits `[ids.len()][vocab]` via the stateless path.
        pub fn forward_full(&self, ids: &[u32]) -> Vec<f32> {
            let hid = self.forward_full_hidden(ids);
            self.logits_of(&hid, ids.len())
        }

        /// Consume `ids` through the incremental path and return the logits of the last one.
        pub fn prefill(&self, st: &mut State, ids: &[u32]) -> Vec<f32> {
            let h = self.cfg.hidden;
            let hid = self.forward_hidden(st, ids);
            self.logits_of(&hid[(ids.len() - 1) * h..], 1)
        }

        /// One decode step: consume `id`, return the next-token logits.
        pub fn step(&self, st: &mut State, id: u32) -> Vec<f32> {
            self.prefill(st, &[id])
        }

        /// Teacher-forced scoring of one window: `ids = [x_0 .. x_L]`, row `r` (input `x_r`, context `x_0..=x_r`)
        /// predicts `x_{r+1}`. Returns `p_true` (the model's probability of the true token) for rows
        /// `first_r .. L`, one per scored target, with a fresh state (the window has no memory of earlier windows).
        pub fn score_window(&self, ids: &[u32], first_r: usize) -> Vec<f32> {
            let (h, rows) = (self.cfg.hidden, ids.len() - 1);
            let mut st = self.new_state();
            let mut out = Vec::with_capacity(rows - first_r);
            let mut r0 = 0;
            while r0 < rows {
                let r1 = (r0 + 256).min(rows);
                let hid = self.forward_hidden(&mut st, &ids[r0..r1]);
                if r1 > first_r {
                    let a = first_r.max(r0) - r0;
                    self.for_each_logits(&hid[a * h..], r1 - r0 - a, |i, row| {
                        let target = ids[r0 + a + i + 1] as usize;
                        out.push(p_true(row, target));
                    });
                }
                r0 = r1;
            }
            out
        }

        /// Greedy continuation of `prompt`: up to `max_new` tokens, stopping after `<|im_end|>`.
        pub fn generate_greedy(&self, prompt: &[u32], max_new: usize) -> Vec<u32> {
            let mut st = self.new_state();
            let mut logits = self.prefill(&mut st, prompt);
            let mut out = Vec::new();
            for _ in 0..max_new {
                let next = argmax(&logits) as u32;
                out.push(next);
                if next == EOS {
                    break;
                }
                logits = self.step(&mut st, next);
            }
            out
        }

        /// A tiny random model (tests): weights ~ `scale * N(0,1)`-ish uniform noise from a splitmix stream, norm
        /// weights around 1, narrowed to bf16 like the real ones.
        pub fn random(cfg: Cfg, seed: u64) -> Self {
            let mut g = Rng(seed);
            let h = cfg.hidden;
            let (qd, kd) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
            let mut rm = |out_dim: usize, in_dim: usize| {
                let s = 1.0 / (in_dim as f32).sqrt();
                Mat {
                    w: (0..out_dim * in_dim)
                        .map(|_| to_bf16(g.unit() * 2.0 * s))
                        .collect(),
                    out_dim,
                    in_dim,
                }
            };
            let embed = rm(cfg.vocab, h);
            let mut layers = Vec::new();
            let kinds = cfg.kinds.clone();
            let mut gv = Rng(seed ^ 0xABCD);
            let mut vecn = |n: usize, base: f32, amp: f32| {
                (0..n).map(|_| base + amp * gv.unit()).collect::<Vec<f32>>()
            };
            let mut norms: Vec<Vec<f32>> = Vec::new();
            for _ in &kinds {
                for _ in 0..4 {
                    norms.push(vecn(h, 1.0, 0.2));
                }
            }
            let qkn: Vec<(Vec<f32>, Vec<f32>)> = kinds
                .iter()
                .map(|_| (vecn(cfg.head_dim, 1.0, 0.2), vecn(cfg.head_dim, 1.0, 0.2)))
                .collect();
            let conv_ws: Vec<Vec<f32>> = kinds
                .iter()
                .map(|_| vecn(h * cfg.conv_k, 0.0, 0.5))
                .collect();
            let en = vecn(h, 1.0, 0.2);
            for (i, &kind) in kinds.iter().enumerate() {
                let op = if kind == Kind::Conv {
                    Op::Conv {
                        in_proj: rm(3 * h, h),
                        conv_w: conv_ws[i].clone(),
                        out_proj: rm(h, h),
                    }
                } else {
                    Op::Attn {
                        q_proj: rm(qd, h),
                        k_proj: rm(kd, h),
                        v_proj: rm(kd, h),
                        o_proj: rm(h, qd),
                        gate_proj: rm(cfg.heads, h),
                        q_norm: qkn[i].0.clone(),
                        k_norm: qkn[i].1.clone(),
                    }
                };
                layers.push(Layer {
                    kind,
                    op,
                    operator_norm: norms[4 * i].clone(),
                    post_operator_norm: norms[4 * i + 1].clone(),
                    ffn_norm: norms[4 * i + 2].clone(),
                    post_ffn_norm: norms[4 * i + 3].clone(),
                    w1: rm(cfg.ffn, h),
                    w2: rm(h, cfg.ffn),
                    w3: rm(cfg.ffn, h),
                });
            }
            Self::assemble(cfg, embed, en, layers)
        }
    }

    /// SplitMix64 for the random fixtures.
    pub(crate) struct Rng(pub(crate) u64);

    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        /// Uniform in `[-0.5, 0.5)`.
        pub(crate) fn unit(&mut self) -> f32 {
            ((self.next() >> 40) as f32) / (1u64 << 24) as f32 - 0.5
        }
    }

    /// `softmax(logits)` in f64 at temperature 1.
    pub fn softmax_f64(row: &[f32]) -> Vec<f64> {
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut p: Vec<f64> = row.iter().map(|&v| ((v as f64) - m).exp()).collect();
        let z: f64 = p.iter().sum();
        for x in p.iter_mut() {
            *x /= z;
        }
        p
    }

    /// Inverse-CDF sample of an (approximately) normalized distribution with `u` uniform in `[0, 1)`.
    pub fn sample_from(p: &[f64], u: f64) -> u32 {
        let z: f64 = p.iter().sum();
        let mut acc = 0.0;
        let target = u * z;
        for (i, &x) in p.iter().enumerate() {
            acc += x;
            if target < acc {
                return i as u32;
            }
        }
        (p.len() - 1) as u32
    }

    /// One round of exact speculative sampling (Leviathan et al. 2023; Chen et al. 2023). `draft` holds `k` tokens
    /// sampled from the drafter, `q[i]` is the drafter's distribution that token `i` was drawn from, and `p[i]` the
    /// TARGET's distribution at the same position (conditioned on the draft prefix `draft[..i]`); `p` has `k + 1`
    /// entries, the last one the target's distribution after the whole draft. Token `i` is accepted with
    /// probability `min(1, p[i][x] / q[i][x])`; at the first rejection a replacement is drawn from
    /// `normalize(max(0, p[i] - q[i]))` and the round ends; if all `k` are accepted a bonus token is drawn from
    /// `p[k]`. Returns `(accepted, extra)`; the emitted tokens are `draft[..accepted]` followed by `extra`, and their
    /// joint distribution equals the target's own, whatever `q` is. `uniform` yields i.i.d. uniform `[0, 1)`.
    pub fn speculative_accept(
        p: &[Vec<f64>],
        q: &[Vec<f64>],
        draft: &[u32],
        uniform: &mut dyn FnMut() -> f64,
    ) -> (usize, u32) {
        let k = draft.len();
        assert_eq!(p.len(), k + 1);
        assert_eq!(q.len(), k);
        for i in 0..k {
            let x = draft[i] as usize;
            let (px, qx) = (p[i][x], q[i][x]);
            if uniform() * qx < px {
                continue; // accepted: u < p/q (qx > 0 since x was drawn from q; the product form also covers qx = 0)
            }
            let resid: Vec<f64> = p[i]
                .iter()
                .zip(&q[i])
                .map(|(a, b)| (a - b).max(0.0))
                .collect();
            return (i, sample_from(&resid, uniform()));
        }
        (k, sample_from(&p[k], uniform()))
    }

    /// Index of the largest logit.
    pub fn argmax(row: &[f32]) -> usize {
        let mut best = 0;
        for (i, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = i;
            }
        }
        best
    }

    /// `softmax(row)[target]` computed in f64, clamped to the smallest positive normal f32 so the dump's
    /// `p_true in (0, 1]` contract holds.
    pub fn p_true(row: &[f32], target: usize) -> f32 {
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let z: f64 = row.iter().map(|&v| ((v as f64) - m).exp()).sum();
        let p = ((row[target] as f64) - m).exp() / z;
        (p as f32).clamp(f32::MIN_POSITIVE, 1.0)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A small config that exercises every code path: GQA (4 heads / 2 kv), partial RoPE on global layers, a
        /// window (8) far smaller than the test sequences, all three layer kinds, `conv_k = 7`.
        fn tiny() -> Cfg {
            use Kind::{Conv, Full, Sliding};
            Cfg {
                hidden: 48,
                vocab: 61,
                ffn: 72,
                heads: 4,
                kv_heads: 2,
                head_dim: 16,
                conv_k: 7,
                window: 8,
                eps: 1e-5,
                theta_full: 1_000_000.0,
                theta_sliding: 10_000.0,
                partial_full: 0.5,
                kinds: vec![Conv, Conv, Full, Conv, Sliding, Conv, Full, Sliding],
            }
        }

        fn ids(n: usize, vocab: usize, seed: u64) -> Vec<u32> {
            let mut g = Rng(seed);
            (0..n).map(|_| (g.next() % vocab as u64) as u32).collect()
        }

        // -- plain f64 reference, written straight from the spec, no tiling/batching/caching ------------------

        fn w64(m: &Mat, o: usize, i: usize) -> f64 {
            f64::from(bf(m.w[o * m.in_dim + i]))
        }
        fn lin(m: &Mat, x: &[f64]) -> Vec<f64> {
            (0..m.out_dim)
                .map(|o| (0..m.in_dim).map(|i| w64(m, o, i) * x[i]).sum())
                .collect()
        }
        fn rms(x: &[f64], w: &[f32], eps: f32) -> Vec<f64> {
            let v = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
            let inv = 1.0 / (v + f64::from(eps)).sqrt();
            x.iter()
                .zip(w)
                .map(|(a, b)| a * inv * f64::from(*b))
                .collect()
        }
        fn rot(head: &mut [f64], pos: usize, inv: &[f32]) {
            let half = head.len() / 2;
            let src = head.to_vec();
            for i in 0..half {
                let a = pos as f64 * f64::from(inv[i]);
                head[i] = src[i] * a.cos() - src[i + half] * a.sin();
                head[i + half] = src[i + half] * a.cos() + src[i] * a.sin();
            }
        }

        /// Reference logits for every position, one token at a time over growing per-layer histories.
        fn reference(m: &Lfm3, ids: &[u32]) -> Vec<Vec<f64>> {
            let c = &m.cfg;
            let (h, d) = (c.hidden, c.head_dim);
            let n = ids.len();
            // x[l][t] = residual stream entering layer l
            let mut x: Vec<Vec<f64>> = ids
                .iter()
                .map(|&id| (0..h).map(|i| w64(&m.embed, id as usize, i)).collect())
                .collect();
            for l in &m.layers {
                let normed: Vec<Vec<f64>> =
                    x.iter().map(|r| rms(r, &l.operator_norm, c.eps)).collect();
                let opo: Vec<Vec<f64>> = match &l.op {
                    Op::Attn {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        gate_proj,
                        q_norm,
                        k_norm,
                    } => {
                        let inv = c.inv_freq(l.kind);
                        let mut qs = Vec::new();
                        let mut ks = Vec::new();
                        let mut vs = Vec::new();
                        let mut gs = Vec::new();
                        for (t, nr) in normed.iter().enumerate() {
                            let mut q = lin(q_proj, nr);
                            let mut k = lin(k_proj, nr);
                            let v = lin(v_proj, nr);
                            for hh in 0..c.heads {
                                let nq = rms(&q[hh * d..(hh + 1) * d], q_norm, c.eps);
                                q[hh * d..(hh + 1) * d].copy_from_slice(&nq);
                                rot(&mut q[hh * d..(hh + 1) * d], t, &inv);
                            }
                            for hh in 0..c.kv_heads {
                                let nk = rms(&k[hh * d..(hh + 1) * d], k_norm, c.eps);
                                k[hh * d..(hh + 1) * d].copy_from_slice(&nk);
                                rot(&mut k[hh * d..(hh + 1) * d], t, &inv);
                            }
                            gs.push(
                                lin(gate_proj, nr)
                                    .into_iter()
                                    .map(|a| 1.0 / (1.0 + (-a).exp()))
                                    .collect::<Vec<f64>>(),
                            );
                            qs.push(q);
                            ks.push(k);
                            vs.push(v);
                        }
                        (0..n)
                            .map(|p| {
                                let mut cat = vec![0f64; c.heads * d];
                                for hh in 0..c.heads {
                                    let kvh = hh * c.kv_heads / c.heads;
                                    let lo = if l.kind == Kind::Sliding {
                                        (p + 1).saturating_sub(c.window)
                                    } else {
                                        0
                                    };
                                    let sc: Vec<f64> = (lo..=p)
                                        .map(|j| {
                                            (0..d)
                                                .map(|e| qs[p][hh * d + e] * ks[j][kvh * d + e])
                                                .sum::<f64>()
                                                / (d as f64).sqrt()
                                        })
                                        .collect();
                                    let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                                    let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                                    let z: f64 = ex.iter().sum();
                                    for e in 0..d {
                                        cat[hh * d + e] = gs[p][hh]
                                            * ex.iter()
                                                .enumerate()
                                                .map(|(jj, w)| w / z * vs[lo + jj][kvh * d + e])
                                                .sum::<f64>();
                                    }
                                }
                                lin(o_proj, &cat)
                            })
                            .collect()
                    }
                    Op::Conv {
                        in_proj,
                        conv_w,
                        out_proj,
                    } => {
                        let bcx: Vec<Vec<f64>> = normed.iter().map(|r| lin(in_proj, r)).collect();
                        let bx: Vec<Vec<f64>> = bcx
                            .iter()
                            .map(|r| (0..h).map(|ch| r[ch] * r[2 * h + ch]).collect())
                            .collect();
                        (0..n)
                            .map(|t| {
                                let y: Vec<f64> = (0..h)
                                    .map(|ch| {
                                        let mut a = 0.0;
                                        for k in 0..c.conv_k {
                                            // padding = k-1 on the left, output truncated to seq_len
                                            let j =
                                                t as isize + k as isize - (c.conv_k as isize - 1);
                                            if j >= 0 {
                                                a += f64::from(conv_w[ch * c.conv_k + k])
                                                    * bx[j as usize][ch];
                                            }
                                        }
                                        bcx[t][h + ch] * a
                                    })
                                    .collect();
                                lin(out_proj, &y)
                            })
                            .collect()
                    }
                };
                for t in 0..n {
                    let po = rms(&opo[t], &l.post_operator_norm, c.eps);
                    for i in 0..h {
                        x[t][i] += po[i];
                    }
                    let nf = rms(&x[t], &l.ffn_norm, c.eps);
                    let g = lin(&l.w1, &nf);
                    let u = lin(&l.w3, &nf);
                    let mix: Vec<f64> = g
                        .iter()
                        .zip(&u)
                        .map(|(a, b)| a / (1.0 + (-a).exp()) * b)
                        .collect();
                    let dn = lin(&l.w2, &mix);
                    let pf = rms(&dn, &l.post_ffn_norm, c.eps);
                    for i in 0..h {
                        x[t][i] += pf[i];
                    }
                }
            }
            x.iter()
                .map(|r| {
                    let hn = rms(r, &m.embedding_norm, c.eps);
                    (0..c.vocab)
                        .map(|v| (0..h).map(|i| w64(&m.embed, v, i) * hn[i]).sum())
                        .collect()
                })
                .collect()
        }

        fn max_diff(a: &[f32], b: &[Vec<f64>]) -> f64 {
            let v = b[0].len();
            let mut m = 0f64;
            for (t, row) in b.iter().enumerate() {
                for (i, &r) in row.iter().enumerate() {
                    m = m.max((f64::from(a[t * v + i]) - r).abs());
                }
            }
            m
        }

        /// The tiled GEMM equals a naive dot for odd sizes (tails in rows, tokens and the inner dimension) and both
        /// the GEMV and the GEMM branch.
        #[test]
        fn gemm_matches_naive_dot() {
            let mut g = Rng(7);
            for &(o, i, n) in &[
                (33usize, 29usize, 1usize),
                (33, 29, 5),
                (16, 64, 2),
                (7, 8, 3),
                (130, 4100, 3),
                (5, 3, 1),
            ] {
                let m = Mat {
                    w: (0..o * i).map(|_| to_bf16(g.unit())).collect(),
                    out_dim: o,
                    in_dim: i,
                };
                let x: Vec<f32> = (0..n * i).map(|_| g.unit() * 4.0).collect();
                let mut y = vec![0f32; n * o];
                m.apply(&x, n, &mut y);
                for t in 0..n {
                    for r in 0..o {
                        let want: f64 = (0..i)
                            .map(|k| f64::from(bf(m.w[r * i + k])) * f64::from(x[t * i + k]))
                            .sum();
                        assert!(
                            (f64::from(y[t * o + r]) - want).abs() < 1e-3 * (1.0 + want.abs()),
                            "{o}x{i} n{n} t{t} r{r}"
                        );
                    }
                }
            }
        }

        #[test]
        fn bf16_round_trip_is_exact_on_widened_values() {
            let mut g = Rng(3);
            for _ in 0..1000 {
                let b = (g.next() & 0xffff) as u16;
                if (b & 0x7f80) == 0x7f80 {
                    continue; // inf/nan
                }
                assert_eq!(to_bf16(bf(b)), b);
            }
        }

        /// Partial RoPE: global layers have exactly `head_dim/4` non-zero frequencies (the zero tail rotates by 0),
        /// sliding layers all `head_dim/2`; frequencies follow the full-head-dim progression.
        #[test]
        fn rope_tables_follow_the_zero_tail_layout() {
            let c = Cfg::lfm3_1_7b();
            let f = c.inv_freq(Kind::Full);
            assert_eq!(f.len(), 64);
            assert!(f[..32].iter().all(|&v| v > 0.0) && f[32..].iter().all(|&v| v == 0.0));
            assert_eq!(f[0], 1.0);
            assert!((f[1] as f64 - 1e6f64.powf(-2.0 / 128.0)).abs() < 1e-7);
            assert!((f[31] as f64 - 1e6f64.powf(-62.0 / 128.0)).abs() < 1e-9);
            let s = c.inv_freq(Kind::Sliding);
            assert!(s.iter().all(|&v| v > 0.0));
            assert!((s[63] as f64 - 1e4f64.powf(-126.0 / 128.0)).abs() < 1e-9);
        }

        /// The tiny model's stateless full-sequence logits equal the f64 reference (catches indexing bugs in the
        /// GEMM, GQA mapping, RoPE, window mask, conv taps; does not catch a misreading of the spec, since the
        /// reference was written from the same reading).
        #[test]
        fn full_path_matches_plain_reference() {
            let m = Lfm3::random(tiny(), 11);
            let t = ids(37, 61, 5);
            let got = m.forward_full(&t);
            let want = reference(&m, &t);
            let d = max_diff(&got, &want);
            assert!(d < 2e-3, "max|dlogit| = {d}");
        }

        /// Incremental decode (token by token, KV + conv state) equals the full-sequence path, and so does chunked
        /// prefill with ragged chunk sizes crossing the window.
        #[test]
        fn incremental_matches_full_token_by_token_and_chunked() {
            let m = Lfm3::random(tiny(), 12);
            let t = ids(41, 61, 6);
            let full = m.forward_full(&t);
            let v = m.cfg.vocab;
            let mut st = m.new_state();
            let mut worst = 0f32;
            for (i, &id) in t.iter().enumerate() {
                let lg = m.step(&mut st, id);
                for k in 0..v {
                    worst = worst.max((lg[k] - full[i * v + k]).abs());
                }
            }
            assert!(worst < 2e-3, "token-by-token worst {worst}");
            let mut st2 = m.new_state();
            let mut at = 0;
            let mut worst2 = 0f32;
            for &len in &[1usize, 5, 9, 2, 13, 11] {
                let hid = m.forward_hidden(&mut st2, &t[at..at + len]);
                let lg = m.logits_of(&hid, len);
                for r in 0..len {
                    for k in 0..v {
                        worst2 = worst2.max((lg[r * v + k] - full[(at + r) * v + k]).abs());
                    }
                }
                at += len;
            }
            assert_eq!(at, t.len());
            assert!(worst2 < 2e-3, "chunked worst {worst2}");
            // sliding layers must hold at most window-1 cached rows after a block; global layers hold everything
            for (l, s) in m.layers.iter().zip(&st.layers) {
                if let LayerState::Attn { k, .. } = s {
                    let rows = k.len() / (m.cfg.kv_heads * m.cfg.head_dim);
                    match l.kind {
                        Kind::Sliding => assert!(rows < m.cfg.window, "sliding rows {rows}"),
                        _ => assert_eq!(rows, t.len()),
                    }
                }
            }
        }

        /// The window really is a window: perturbing a token more than `window` back changes nothing in a model that
        /// has only sliding-attention and no conv layers.
        #[test]
        fn sliding_window_has_a_horizon() {
            use Kind::Sliding;
            let mut c = tiny();
            c.kinds = vec![Sliding];
            let m = Lfm3::random(c, 13);
            let mut a = ids(30, 61, 8);
            let la = m.forward_full(&a);
            a[3] = (a[3] + 1) % 61;
            let lb = m.forward_full(&a);
            let v = 61;
            // one layer: position p sees p-7..=p; token 3 matters for p in 3..=10 only
            for p in 11..30 {
                for k in 0..v {
                    assert_eq!(la[p * v + k], lb[p * v + k], "p {p}");
                }
            }
            assert!((0..v).any(|k| la[5 * v + k] != lb[5 * v + k]));
        }

        #[test]
        fn p_true_is_a_probability() {
            let row = [1.0f32, 2.0, 3.0, -50.0];
            let s: f64 = (0..4).map(|t| f64::from(p_true(&row, t))).sum();
            assert!((s - 1.0).abs() < 1e-6);
            assert!(p_true(&[0.0, -1000.0], 1) > 0.0);
        }

        /// No NaN/Inf in a longer random run through the incremental path.
        #[test]
        fn long_random_run_is_finite() {
            let m = Lfm3::random(tiny(), 14);
            let t = ids(300, 61, 9);
            let mut st = m.new_state();
            let hid = m.forward_hidden(&mut st, &t);
            assert!(hid.iter().all(|v| v.is_finite()));
        }

        /// Rewinding after a block gives the state a fresh pass over the surviving tokens would have: random
        /// block sizes and rewind amounts across the sliding window, every surviving row's logits compared with the
        /// stateless path over the committed sequence.
        #[test]
        fn rewind_equals_a_fresh_pass() {
            let m = Lfm3::random(tiny(), 15);
            let c = &m.cfg;
            let (h, kd, v) = (c.hidden, c.kv_heads * c.head_dim, c.vocab);
            let stream = ids(400, 61, 10);
            let mut g = Rng(99);
            let mut st = m.new_state_slack(6);
            let mut committed: Vec<u32> = Vec::new();
            let mut at = 0;
            let mut rows_checked = 0;
            for _ in 0..40 {
                let n = 1 + (g.next() % 7) as usize;
                let r = (g.next() % (n.min(6) as u64 + 1)) as usize;
                let blk = &stream[at..at + n];
                at += n;
                let hid = m.forward_hidden(&mut st, blk);
                let lg = m.logits_of(&hid, n);
                st.rewind(r, h, kd);
                committed.extend_from_slice(&blk[..n - r]);
                assert_eq!(st.pos(), committed.len());
                let full = m.forward_full(&committed);
                let base = committed.len() - (n - r);
                for i in 0..n - r {
                    for k in 0..v {
                        let d = (lg[i * v + k] - full[(base + i) * v + k]).abs();
                        assert!(d < 2e-3, "n {n} r {r} row {i} d {d}");
                    }
                    rows_checked += 1;
                }
            }
            assert!(rows_checked > 60);
        }

        /// The acceptance rule is lossless: with a Markov target and a (deliberately wrong) Markov drafter, the
        /// empirical distribution of 3-token outputs of speculative rounds (k = 2) matches the target's exact joint
        /// within sampling error, while the drafter's own joint is far from it.
        #[test]
        fn speculative_acceptance_is_lossless() {
            const V: usize = 5;
            let norm = |mut v: Vec<f64>| {
                let z: f64 = v.iter().sum();
                v.iter_mut().for_each(|x| *x /= z);
                v
            };
            // row 0 is the start state, rows 1..=V the previous token
            let mut g = Rng(2024);
            let mut chain = |sharp: f64| -> Vec<Vec<f64>> {
                (0..=V)
                    .map(|_| {
                        norm(
                            (0..V)
                                .map(|_| (sharp * (g.unit() as f64 + 0.5)).exp())
                                .collect(),
                        )
                    })
                    .collect()
            };
            let target = chain(3.0);
            let drafter = chain(3.0);
            let row = |prev: Option<u32>| prev.map_or(0, |t| t as usize + 1);
            let p_next = |prefix: &[u32]| target[row(prefix.last().copied())].clone();
            let q_next = |prefix: &[u32]| drafter[row(prefix.last().copied())].clone();
            let mut rs = Rng(7);
            let mut uni = move || (rs.next() >> 11) as f64 / (1u64 << 53) as f64;
            let trials = 600_000usize;
            let (len, k) = (3usize, 2usize);
            let mut counts = vec![0usize; V * V * V];
            let mut accepted_total = 0usize;
            let mut rounds = 0usize;
            for _ in 0..trials {
                let mut out: Vec<u32> = Vec::new();
                while out.len() < len {
                    let mut draft = Vec::new();
                    let mut q = Vec::new();
                    let mut pre = out.clone();
                    for _ in 0..k {
                        let qd = q_next(&pre);
                        let x = sample_from(&qd, uni());
                        q.push(qd);
                        draft.push(x);
                        pre.push(x);
                    }
                    let mut p = Vec::new();
                    let mut pre2 = out.clone();
                    p.push(p_next(&pre2));
                    for &x in &draft {
                        pre2.push(x);
                        p.push(p_next(&pre2));
                    }
                    let (acc, extra) = speculative_accept(&p, &q, &draft, &mut uni);
                    accepted_total += acc;
                    rounds += 1;
                    out.extend_from_slice(&draft[..acc]);
                    out.push(extra);
                }
                out.truncate(len);
                counts[(out[0] as usize * V + out[1] as usize) * V + out[2] as usize] += 1;
            }
            let (mut worst_sigma, mut tv_target, mut tv_drafter) = (0f64, 0f64, 0f64);
            for a in 0..V {
                for b in 0..V {
                    for c in 0..V {
                        let exact = target[0][a] * target[a + 1][b] * target[b + 1][c];
                        let wrong = drafter[0][a] * drafter[a + 1][b] * drafter[b + 1][c];
                        let emp = counts[(a * V + b) * V + c] as f64 / trials as f64;
                        let sigma = (exact * (1.0 - exact) / trials as f64).sqrt();
                        worst_sigma = worst_sigma.max((emp - exact).abs() / sigma);
                        tv_target += 0.5 * (emp - exact).abs();
                        tv_drafter += 0.5 * (wrong - exact).abs();
                    }
                }
            }
            assert!(
                worst_sigma < 4.5,
                "worst deviation {worst_sigma} sigma over 125 cells"
            );
            assert!(
                tv_target < 0.01,
                "total variation to the target {tv_target}"
            );
            assert!(
                tv_drafter > 5.0 * tv_target,
                "the drafter was not distinguishable: {tv_drafter} vs {tv_target}"
            );
            assert!(
                accepted_total as f64 / rounds as f64 > 0.3,
                "the drafter should be accepted sometimes"
            );
        }

        /// `cargo test --release -- --ignored --nocapture bench_gemm`: matrix-product throughput at the model's real
        /// shapes (not a correctness test).
        #[test]
        #[ignore]
        fn bench_gemm() {
            let mut g = Rng(5);
            for &(o, i, n) in &[
                (7680usize, 2048usize, 256usize),
                (2048, 7680, 256),
                (2048, 2048, 256),
                (7680, 2048, 8),
                (7680, 2048, 1),
            ] {
                let m = Mat {
                    w: (0..o * i).map(|_| to_bf16(g.unit())).collect(),
                    out_dim: o,
                    in_dim: i,
                };
                let x: Vec<f32> = (0..n * i).map(|_| g.unit()).collect();
                let mut y = vec![0f32; n * o];
                m.apply(&x, n, &mut y);
                let reps = if n >= 64 { 3 } else { 10 };
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    m.apply(&x, n, &mut y);
                }
                let dt = t.elapsed().as_secs_f64() / reps as f64;
                let flops = 2.0 * o as f64 * i as f64 * n as f64;
                println!(
                    "{o}x{i} n={n}: {:.1} ms, {:.1} GFLOP/s, {:.2} GB/s of bf16 weights",
                    dt * 1e3,
                    flops / dt / 1e9,
                    (o * i * 2) as f64 / dt / 1e9
                );
            }
        }

        /// The register tile (AVX2 + FMA when built for it) equals the portable tile, for every shape the GEMM uses
        /// and for lengths with a tail.
        #[test]
        fn simd_tile_matches_scalar_tile() {
            let mut g = Rng(21);
            for &len in &[8usize, 13, 64, 2048, 77] {
                let w: Vec<Vec<f32>> = (0..4)
                    .map(|_| (0..len).map(|_| g.unit()).collect())
                    .collect();
                let x: Vec<Vec<f32>> = (0..3)
                    .map(|_| (0..len).map(|_| g.unit()).collect())
                    .collect();
                let a = tile::<4, 3>([&w[0], &w[1], &w[2], &w[3]], [&x[0], &x[1], &x[2]]);
                let b = tile_scalar::<4, 3>([&w[0], &w[1], &w[2], &w[3]], [&x[0], &x[1], &x[2]]);
                let c = tile::<1, 1>([&w[0]], [&x[0]]);
                for r in 0..4 {
                    for t in 0..3 {
                        assert!((a[r][t] - b[r][t]).abs() < 1e-3, "len {len} r {r} t {t}");
                    }
                }
                assert!((c[0][0] - b[0][0]).abs() < 1e-3);
            }
        }
    }
}
