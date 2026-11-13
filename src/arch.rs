//! arch — merged module.
//!
//! Was 13 sibling files (gemma3.rs, lfm2.rs, nht.rs, nullseed.rs, moe.rs, nautilus.rs, speclane.rs, foldnet.rs, rotorlm.rs, ridgelm.rs, tokenlm.rs, token_countlm.rs, foldlm.rs), one subsystem
//! split across separate names. Each is now an inline submodule:
//! `crate::arch::<name>`. Same items, same tests, one file.

/// `prims` — the atomic forward-pass ops that really are the SAME math in more than one
/// submodule, factored out once each. This is deliberately small: an audit across every
/// `rmsnorm`/`silu`/`rope` in this file found four distinct RMSNorm shapes (Gemma's
/// `(1+w)`-centered form, the plain `x·inv·w` scale form, an f64-accumulated `Bf16Vec`-weighted
/// form for `nht`'s quantized serving path, and `rotorlm`'s parameter-free differentiable form
/// with its own hand-derived backward) — none of them the same function wearing a different
/// name, each one a real formula difference load-bearing for its architecture. Only `silu` and
/// the split-half (NeoX/Llama/Qwen) `rope` convention turned out to be byte-for-byte identical
/// across the modules that had them; those two are here. `nht::rope` uses the interleaved-pair
/// (GPT-J) convention instead — a different rotation, not a variant of this one — and stays put.
pub(crate) mod prims {
    /// SiLU / swish: `x·σ(x)`. Identical across every module that had its own copy.
    pub(crate) fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// Split-half RoPE (`rotate_half`) — the NeoX/Llama/Qwen convention: pairs `v[i]` with
    /// `v[i+head_dim/2]`, as opposed to the interleaved-pair (GPT-J) convention that pairs
    /// `v[2i]` with `v[2i+1]` (see `nht::rope`, which is NOT this). `theta` is the RoPE base;
    /// callers pass their own architecture's constant (e.g. `gemma3::ROPE_THETA_GLOBAL`,
    /// `lfm2::core::ROPE_THETA`).
    pub(crate) fn rope_split_half(v: &mut [f32], pos: usize, head_dim: usize, theta: f64) {
        let half = head_dim / 2;
        for i in 0..half {
            let freq = 1.0 / theta.powf(2.0 * i as f64 / head_dim as f64);
            let angle = pos as f64 * freq;
            let (sin, cos) = (angle.sin() as f32, angle.cos() as f32);
            let a = v[i];
            let b = v[i + half];
            v[i] = a * cos - b * sin;
            v[i + half] = b * cos + a * sin;
        }
    }
}

#[allow(missing_docs)] // Documentation backlog: this module predates the crate-wide `missing_docs` lint. Scoped here, not crate-wide; document new public items as you add them.
pub mod gemma3 {
    //! `gemma3` — a from-scratch CPU forward pass for the Gemma3 architecture
    //! (`google/functiongemma-270m-it` and its fine-tunes), loaded from a real HF safetensors
    //! checkpoint via [`crate::data::safetensors::Checkpoint`]. Same discipline as
    //! [`crate::arch::lfm2::core::core`]: every op read out of real `transformers` source
    //! (`transformers/models/gemma3/modeling_gemma3.py`, installed locally, 5.12.0), parallelized
    //! with `rayon` from the start — the same primitive `nht_run.rs::gemv_q` already established for
    //! this crate's other real CPU forward, not a new one.
    //!
    //! **The architecture, exactly** (`config.json`, the `functiongemma-270m-it` fine-tune checked
    //! against): 18 layers, `hidden=640`, GQA `4 heads / 1 kv-head` (true MQA — one shared KV head),
    //! `head_dim=256` (independent of `hidden/heads` — confirmed NOT the same ratio), SwiGLU-shaped
    //! MLP with **`gelu_pytorch_tanh`** instead of SiLU, `intermediate=2048`, **tied embeddings**
    //! (`lm_head.weight` is absent from the checkpoint file — confirmed by reading the raw safetensors
    //! header directly, not assumed from `tie_word_embeddings: true`), vocab `262144`.
    //!
    //! Three things this family does that `lfm2` does not:
    //!
    //! 1. **Sandwich norm — four RMSNorms per layer, not two.** `input_layernorm` (pre-attn) →
    //!    attn → `post_attention_layernorm` → residual add; `pre_feedforward_layernorm` → MLP →
    //!    `post_feedforward_layernorm` → residual add. Confirmed from `Gemma3DecoderLayer.forward`.
    //! 2. **Dual RoPE.** `layer_types` alternates 5 `sliding_attention` : 1 `full_attention`
    //!    (`SLIDING_WINDOW=512`); sliding layers use `rope_local_base_freq=1e4`, full layers use
    //!    `rope_theta=1e6` — two separate frequency tables, picked per layer.
    //! 3. **Scaled embeddings.** `embed_scale = sqrt(hidden_size)`, multiplied in at the embedding
    //!    lookup (`Gemma3TextScaledWordEmbedding`).
    //!
    //! `RMSNorm` itself also differs: Gemma's is `x * rsqrt(mean(x^2)+eps) * (1 + weight)` — the
    //! `(1+weight)` centering, not the bare `weight` `lfm2`/`song` use. Confirmed from
    //! `Gemma3RMSNorm.forward`.

    use crate::data::safetensors::Checkpoint;
    use rayon::prelude::*;

    /// Hidden width.
    pub const HIDDEN: usize = 640;
    /// Vocabulary size (tied embed/lm_head).
    pub const VOCAB: usize = 262_144;
    /// Decoder layer count.
    pub const N_LAYERS: usize = 18;
    /// Attention query heads.
    pub const N_HEADS: usize = 4;
    /// Attention key/value heads (true MQA at this size — one shared KV head).
    pub const N_KV_HEADS: usize = 1;
    /// Per-head width — independent of `HIDDEN/N_HEADS` in this family.
    pub const HEAD_DIM: usize = 256;
    /// MLP intermediate width.
    pub const FFN_DIM: usize = 2048;
    /// RoPE base for `full_attention` layers.
    pub const ROPE_THETA_GLOBAL: f64 = 1_000_000.0;
    /// RoPE base for `sliding_attention` layers.
    pub const ROPE_THETA_LOCAL: f64 = 10_000.0;
    /// Sliding-window width (causal AND within this many positions back).
    pub const SLIDING_WINDOW: usize = 512;
    /// RMSNorm epsilon.
    pub const NORM_EPS: f32 = 1e-6;
    /// `query_pre_attn_scalar` — the attention scale is `this^-0.5`, read off `config.json`, not
    /// re-derived from `head_dim` (they coincide at this size, but the config is the source of truth).
    pub const QUERY_PRE_ATTN_SCALAR: f32 = 256.0;

    /// `layer_types`, `true` = `full_attention`. Read directly off the real config: 5 sliding then 1
    /// full, repeating every 6 layers.
    pub const LAYER_IS_FULL_ATTN: [bool; N_LAYERS] = [
        false, false, false, false, false, true, false, false, false, false, false, true, false,
        false, false, false, false, true,
    ];

    struct Linear {
        w: Vec<f32>,
        out_dim: usize,
        in_dim: usize,
    }

    impl Linear {
        /// Row-parallel above a size threshold — same pattern as `crate::arch::lfm2::Linear::apply` /
        /// `nht_run.rs::gemv_q`. `lm_head`/embed at 262144 rows and the two 2048-row FFN projections
        /// are what this exists for.
        fn apply(&self, x: &[f32], out: &mut [f32]) {
            debug_assert_eq!(x.len(), self.in_dim);
            debug_assert_eq!(out.len(), self.out_dim);
            let in_dim = self.in_dim;
            let dot = |row: &[f32]| -> f32 {
                let mut acc = 0.0f32;
                for i in 0..in_dim {
                    acc += row[i] * x[i];
                }
                acc
            };
            if self.out_dim >= 2048 {
                out.par_iter_mut()
                    .zip(self.w.par_chunks(in_dim))
                    .for_each(|(o, row)| *o = dot(row));
            } else {
                for (o, row) in out.iter_mut().zip(self.w.chunks(in_dim)) {
                    *o = dot(row);
                }
            }
        }
    }

    struct Layer {
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        input_layernorm: Vec<f32>,
        post_attention_layernorm: Vec<f32>,
        pre_feedforward_layernorm: Vec<f32>,
        post_feedforward_layernorm: Vec<f32>,
        gate_proj: Linear,
        up_proj: Linear,
        down_proj: Linear,
        is_full_attn: bool,
    }

    /// The whole model, loaded as plain f32 — correctness first, no quantization yet.
    pub struct Gemma3 {
        embed: Vec<f32>,
        final_norm: Vec<f32>,
        layers: Vec<Layer>,
    }

    /// Real per-input-channel `Σ|x|`, accumulated from an actual forward pass (`Gemma3::calibrate`) —
    /// every Linear's real input captured: `op_in` (`normed`, feeds `q/k/v_proj`), `op_out`
    /// (`attn_out`, feeds `o_proj` — its width differs from `op_in`'s in this family, `q_proj.in_dim`
    /// vs `o_proj.in_dim`, `640` vs `1024`), `ffn_in` (`xn`, feeds `gate_proj`/`up_proj`), `ffn_mid`
    /// (`mixed`, feeds `down_proj`), `lm_head` (`hn`, feeds the tied `embed`/`lm_head`). Every buffer
    /// is sized from the model's own loaded `Linear.in_dim` in [`Calibration::new`], never redeclared.
    pub struct Calibration {
        op_in: Vec<Vec<f64>>,   // [layer][q_proj.in_dim]
        op_out: Vec<Vec<f64>>,  // [layer][o_proj.in_dim]
        ffn_in: Vec<Vec<f64>>,  // [layer][gate_proj.in_dim]
        ffn_mid: Vec<Vec<f64>>, // [layer][down_proj.in_dim]
        lm_head: Vec<f64>,      // [q_proj.in_dim]
        /// Real token ids seen during calibration, in occurrence order (repeats kept, not
        /// deduplicated — a token used 10× should weigh 10× as much in the fit, the natural
        /// frequency-weighting this gives for free). The actual rows of `embed` the model has to get
        /// right. Feeds [`crate::quant::lqquant::floor_awq_inplace`]'s `important_rows`: a uniform-stride fit
        /// sample across a huge, sparsely-used vocabulary table is dominated by rows real text never
        /// touches (measured: widening that sample on a 262144-row embed made held-out bpb WORSE,
        /// +0.361 → +0.547 — proof the fit needs to target real usage, not more uniform coverage).
        used_rows: Vec<usize>,
        n: usize,
    }

    impl Calibration {
        /// Sized from the ALREADY-LOADED model's own `Linear.in_dim` fields — never a separately
        /// hardcoded expression. `op_out`'s width duplicated as `N_HEADS*HEAD_DIM` here once and
        /// diverged from `HIDDEN` in this family, causing a real index-out-of-bounds crash; reading
        /// `layer.o_proj.in_dim` directly (the same number the checkpoint's own tensor shape already
        /// verified at load time, via `linear()`'s `assert_eq!`) makes that class of bug impossible —
        /// there is only ONE place this number is ever written down.
        fn new(model: &Gemma3) -> Self {
            let l0 = &model.layers[0];
            Calibration {
                op_in: vec![vec![0.0; l0.q_proj.in_dim]; model.layers.len()],
                op_out: vec![vec![0.0; l0.o_proj.in_dim]; model.layers.len()],
                ffn_in: vec![vec![0.0; l0.gate_proj.in_dim]; model.layers.len()],
                ffn_mid: vec![vec![0.0; l0.down_proj.in_dim]; model.layers.len()],
                lm_head: vec![0.0; l0.q_proj.in_dim],
                used_rows: Vec::new(),
                n: 0,
            }
        }

        pub fn used_rows(&self) -> &[usize] {
            &self.used_rows
        }

        fn accumulate_into(sum: &mut [f64], rows: &[Vec<f32>]) {
            for row in rows {
                for (s, &v) in sum.iter_mut().zip(row) {
                    *s += f64::from(v).abs();
                }
            }
        }

        fn mean(sum: &[f64], n: usize) -> Vec<f32> {
            let n = n.max(1) as f64;
            sum.iter().map(|&s| (s / n) as f32).collect()
        }

        pub fn op_in_mag(&self, li: usize) -> Vec<f32> {
            Self::mean(&self.op_in[li], self.n)
        }
        pub fn op_out_mag(&self, li: usize) -> Vec<f32> {
            Self::mean(&self.op_out[li], self.n)
        }
        pub fn ffn_in_mag(&self, li: usize) -> Vec<f32> {
            Self::mean(&self.ffn_in[li], self.n)
        }
        pub fn ffn_mid_mag(&self, li: usize) -> Vec<f32> {
            Self::mean(&self.ffn_mid[li], self.n)
        }
        pub fn lm_head_mag(&self) -> Vec<f32> {
            Self::mean(&self.lm_head, self.n)
        }
    }

    /// Gemma's RMSNorm: `x * rsqrt(mean(x^2)+eps) * (1 + weight)` — the `(1+weight)` centering `lfm2`
    /// does NOT have. Confirmed from `Gemma3RMSNorm.forward`.
    fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32]) {
        let n = x.len() as f32;
        let var = x.iter().map(|v| v * v).sum::<f32>() / n;
        let inv = 1.0 / (var + NORM_EPS).sqrt();
        for i in 0..x.len() {
            out[i] = x[i] * inv * (1.0 + w[i]);
        }
    }

    /// `gelu_pytorch_tanh` — the tanh approximation, NOT SiLU. `0.5x(1 + tanh(sqrt(2/pi)(x+0.044715x^3)))`.
    fn gelu_tanh(x: f32) -> f32 {
        const C: f32 = 0.7978845608028654; // sqrt(2/pi)
        0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
    }

    use super::prims::rope_split_half as rope;

    fn tensor(ckpt: &Checkpoint, name: &str) -> Vec<f32> {
        ckpt.tensor(name)
            .unwrap_or_else(|e| panic!("missing tensor {name}: {e}"))
            .values
    }

    fn linear(ckpt: &Checkpoint, name: &str, out_dim: usize, in_dim: usize) -> Linear {
        let w = tensor(ckpt, name);
        assert_eq!(w.len(), out_dim * in_dim, "{name} shape mismatch");
        Linear { w, out_dim, in_dim }
    }

    impl Gemma3 {
        /// Load every tensor by its exact HF name, confirmed against the real checkpoint header.
        /// `lm_head.weight` is deliberately never read — confirmed absent from the file (tied), so
        /// `embed` alone serves both the lookup and the final readout.
        pub fn load(ckpt: &Checkpoint) -> Self {
            let embed = tensor(ckpt, "model.embed_tokens.weight");
            assert_eq!(embed.len(), VOCAB * HIDDEN, "embed shape mismatch");
            let final_norm = tensor(ckpt, "model.norm.weight");

            let mut layers = Vec::with_capacity(N_LAYERS);
            for i in 0..N_LAYERS {
                let p = format!("model.layers.{i}");
                layers.push(Layer {
                    q_proj: linear(
                        ckpt,
                        &format!("{p}.self_attn.q_proj.weight"),
                        N_HEADS * HEAD_DIM,
                        HIDDEN,
                    ),
                    k_proj: linear(
                        ckpt,
                        &format!("{p}.self_attn.k_proj.weight"),
                        N_KV_HEADS * HEAD_DIM,
                        HIDDEN,
                    ),
                    v_proj: linear(
                        ckpt,
                        &format!("{p}.self_attn.v_proj.weight"),
                        N_KV_HEADS * HEAD_DIM,
                        HIDDEN,
                    ),
                    o_proj: linear(
                        ckpt,
                        &format!("{p}.self_attn.o_proj.weight"),
                        HIDDEN,
                        N_HEADS * HEAD_DIM,
                    ),
                    q_norm: tensor(ckpt, &format!("{p}.self_attn.q_norm.weight")),
                    k_norm: tensor(ckpt, &format!("{p}.self_attn.k_norm.weight")),
                    input_layernorm: tensor(ckpt, &format!("{p}.input_layernorm.weight")),
                    post_attention_layernorm: tensor(
                        ckpt,
                        &format!("{p}.post_attention_layernorm.weight"),
                    ),
                    pre_feedforward_layernorm: tensor(
                        ckpt,
                        &format!("{p}.pre_feedforward_layernorm.weight"),
                    ),
                    post_feedforward_layernorm: tensor(
                        ckpt,
                        &format!("{p}.post_feedforward_layernorm.weight"),
                    ),
                    gate_proj: linear(ckpt, &format!("{p}.mlp.gate_proj.weight"), FFN_DIM, HIDDEN),
                    up_proj: linear(ckpt, &format!("{p}.mlp.up_proj.weight"), FFN_DIM, HIDDEN),
                    down_proj: linear(ckpt, &format!("{p}.mlp.down_proj.weight"), HIDDEN, FFN_DIM),
                    is_full_attn: LAYER_IS_FULL_ATTN[i],
                });
            }
            Gemma3 {
                embed,
                final_norm,
                layers,
            }
        }

        /// Project every dense weight matrix onto the block-normalized, anchored, activation-aware
        /// floor (`crate::quant::lqquant`, `sanguine-refound-s/proof/Runtime/Model.lean §5h`), calibrated on
        /// REAL activation magnitude from an actual forward pass (`calib`, see [`Self::calibrate`]) —
        /// same method as `crate::data::needle::Needle::quantize_awq`/`crate::arch::lfm2::Lfm2::quantize_awq`. Every Linear's
        /// real input is captured (`op_in`/`op_out`/`ffn_in`/`ffn_mid` all materialized in
        /// `forward_calib`), including the tied `embed`/`lm_head` — no scoped-out gap.
        /// Project every `proj`/`gate_proj`/`up_proj`/`down_proj` weight matmul through
        /// `crate::quant::seal::Seal` — see `crate::data::needle::Needle::quantize_awq`'s doc for the full rationale.
        /// `embed` is DELIBERATELY never quantized: `song/Song/Seal.lean:14-18`'s own design rule
        /// ("quantizing the tied embed corrupts both input and output"), independently confirmed by
        /// measurement on this exact checkpoint — a real function-calling regression traced entirely
        /// to quantizing `embed` (excluding it alone: Δ−0.011 bpb, zero loss, at 2.67x smaller; two
        /// attempts to fix it by recalibrating the floor instead both failed or made it worse).
        pub fn quantize_awq(
            &mut self,
            calib: &Calibration,
            bits: u32,
            blk: usize,
        ) -> (usize, usize) {
            let seal = crate::quant::seal::Seal::new(bits, blk);
            let mut f32_bytes = 0usize;
            let mut q_bytes = 0usize;
            macro_rules! awq {
                ($w:expr, $out_dim:expr, $in_dim:expr, $mag:expr) => {{
                    let (fb, qb) = seal.quantize_inplace($w, $out_dim, $in_dim, Some(&$mag));
                    f32_bytes += fb;
                    q_bytes += qb;
                }};
            }

            for (li, layer) in self.layers.iter_mut().enumerate() {
                let op_in_mag = calib.op_in_mag(li);
                let op_out_mag = calib.op_out_mag(li);
                let (od, id) = (layer.q_proj.out_dim, layer.q_proj.in_dim);
                awq!(&mut layer.q_proj.w, od, id, op_in_mag);
                let (od, id) = (layer.k_proj.out_dim, layer.k_proj.in_dim);
                awq!(&mut layer.k_proj.w, od, id, op_in_mag);
                let (od, id) = (layer.v_proj.out_dim, layer.v_proj.in_dim);
                awq!(&mut layer.v_proj.w, od, id, op_in_mag);
                let (od, id) = (layer.o_proj.out_dim, layer.o_proj.in_dim);
                awq!(&mut layer.o_proj.w, od, id, op_out_mag);

                let ffn_in_mag = calib.ffn_in_mag(li);
                let ffn_mid_mag = calib.ffn_mid_mag(li);
                let (od, id) = (layer.gate_proj.out_dim, layer.gate_proj.in_dim);
                awq!(&mut layer.gate_proj.w, od, id, ffn_in_mag);
                let (od, id) = (layer.up_proj.out_dim, layer.up_proj.in_dim);
                awq!(&mut layer.up_proj.w, od, id, ffn_in_mag);
                let (od, id) = (layer.down_proj.out_dim, layer.down_proj.in_dim);
                awq!(&mut layer.down_proj.w, od, id, ffn_mid_mag);
            }
            (f32_bytes, q_bytes)
        }

        /// Full-sequence forward. Returns `[seq_len, VOCAB]` row-major logits. Same two parallel axes
        /// as `crate::arch::lfm2::forward`: across positions (independent until causal attention), and inside each
        /// large matvec (row-parallel, `Linear::apply`).
        pub fn forward(&self, ids: &[u32]) -> Vec<f32> {
            self.forward_calib(ids, None)
        }

        /// Real per-input-channel activation magnitude, captured from an ACTUAL forward pass over
        /// real calibration text — same function as [`Self::forward`], with the intermediate
        /// activations it already materializes also summed into an accumulator.
        pub fn calibrate(&self, ids: &[u32]) -> Calibration {
            let mut calib = Calibration::new(self);
            self.forward_calib(ids, Some(&mut calib));
            calib
        }

        fn forward_calib(&self, ids: &[u32], mut calib: Option<&mut Calibration>) -> Vec<f32> {
            let seq = ids.len();
            assert!(seq > 0, "empty sequence");
            if let Some(c) = calib.as_deref_mut() {
                c.n += seq;
                c.used_rows.extend(ids.iter().map(|&id| id as usize));
            }
            let embed_scale = (HIDDEN as f32).sqrt();

            let mut h: Vec<Vec<f32>> = ids
                .iter()
                .map(|&id| {
                    let id = id as usize;
                    self.embed[id * HIDDEN..(id + 1) * HIDDEN]
                        .iter()
                        .map(|&v| v * embed_scale)
                        .collect()
                })
                .collect();

            for (li, layer) in self.layers.iter().enumerate() {
                let theta = if layer.is_full_attn {
                    ROPE_THETA_GLOBAL
                } else {
                    ROPE_THETA_LOCAL
                };
                let scale = QUERY_PRE_ATTN_SCALAR.powf(-0.5);
                let group = N_HEADS / N_KV_HEADS;

                // ── attention sub-block, SANDWICH norm: input_layernorm -> attn -> post_attention_layernorm -> residual
                let normed: Vec<Vec<f32>> = h
                    .par_iter()
                    .map(|row| {
                        let mut out = vec![0.0f32; HIDDEN];
                        rmsnorm(row, &layer.input_layernorm, &mut out);
                        out
                    })
                    .collect();
                if let Some(c) = calib.as_deref_mut() {
                    Calibration::accumulate_into(&mut c.op_in[li], &normed);
                }

                let qkv: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..seq)
                    .into_par_iter()
                    .map(|t| {
                        let mut qt = vec![0.0f32; N_HEADS * HEAD_DIM];
                        let mut kt = vec![0.0f32; N_KV_HEADS * HEAD_DIM];
                        let mut vt = vec![0.0f32; N_KV_HEADS * HEAD_DIM];
                        layer.q_proj.apply(&normed[t], &mut qt);
                        layer.k_proj.apply(&normed[t], &mut kt);
                        layer.v_proj.apply(&normed[t], &mut vt);
                        // per-head Q/K RMSNorm, THEN RoPE — same order as lfm2, confirmed from
                        // `Gemma3Attention.forward`.
                        for hh in 0..N_HEADS {
                            let seg = &mut qt[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
                            let tmp = seg.to_vec();
                            rmsnorm(&tmp, &layer.q_norm, seg);
                            rope(seg, t, HEAD_DIM, theta);
                        }
                        for hh in 0..N_KV_HEADS {
                            let seg = &mut kt[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
                            let tmp = seg.to_vec();
                            rmsnorm(&tmp, &layer.k_norm, seg);
                            rope(seg, t, HEAD_DIM, theta);
                        }
                        (qt, kt, vt)
                    })
                    .collect();
                let q: Vec<&[f32]> = qkv.iter().map(|(a, _, _)| a.as_slice()).collect();
                let k: Vec<&[f32]> = qkv.iter().map(|(_, b, _)| b.as_slice()).collect();
                let v: Vec<&[f32]> = qkv.iter().map(|(_, _, c)| c.as_slice()).collect();
                let (qr, kr, vr) = (&q, &k, &v);

                let mut attn_out = vec![vec![0.0f32; N_HEADS * HEAD_DIM]; seq];
                let is_full = layer.is_full_attn;
                let flat: Vec<(usize, usize, Vec<f32>)> = (0..N_HEADS)
                    .into_par_iter()
                    .flat_map(move |hh| {
                        let (q, k, v) = (qr, kr, vr);
                        let kvh = hh / group;
                        (0..seq).into_par_iter().map(move |t| {
                            // causal AND (if a sliding layer) windowed: only look back
                            // SLIDING_WINDOW positions. Confirmed `create_sliding_window_causal_mask`
                            // (`abs(q_idx-kv_idx) < sliding_window`, combined with the plain causal
                            // mask) vs `create_causal_mask` for full_attention layers.
                            let lo = if is_full {
                                0
                            } else {
                                t.saturating_sub(SLIDING_WINDOW - 1)
                            };
                            let mut scores = vec![0.0f32; t - lo + 1];
                            let qh = &q[t][hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
                            for s in lo..=t {
                                let ks = &k[s][kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM];
                                let mut dot = 0.0f32;
                                for d in 0..HEAD_DIM {
                                    dot += qh[d] * ks[d];
                                }
                                scores[s - lo] = dot * scale;
                            }
                            let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            let mut denom = 0.0f32;
                            for sc in scores.iter_mut() {
                                *sc = (*sc - m).exp();
                                denom += *sc;
                            }
                            let mut out = vec![0.0f32; HEAD_DIM];
                            for s in lo..=t {
                                let w = scores[s - lo] / denom;
                                let vs = &v[s][kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM];
                                for d in 0..HEAD_DIM {
                                    out[d] += w * vs[d];
                                }
                            }
                            (hh, t, out)
                        })
                    })
                    .collect();
                for (hh, t, out) in flat {
                    attn_out[t][hh * HEAD_DIM..(hh + 1) * HEAD_DIM].copy_from_slice(&out);
                }
                if let Some(c) = calib.as_deref_mut() {
                    Calibration::accumulate_into(&mut c.op_out[li], &attn_out);
                }

                let attn_proj: Vec<Vec<f32>> = (0..seq)
                    .into_par_iter()
                    .map(|t| {
                        let mut o = vec![0.0f32; HIDDEN];
                        layer.o_proj.apply(&attn_out[t], &mut o);
                        let mut post = vec![0.0f32; HIDDEN];
                        rmsnorm(&o, &layer.post_attention_layernorm, &mut post);
                        post
                    })
                    .collect();
                for t in 0..seq {
                    for d in 0..HIDDEN {
                        h[t][d] += attn_proj[t][d];
                    }
                }

                // ── FFN sub-block, SANDWICH norm: pre_feedforward_layernorm -> MLP -> post_feedforward_layernorm -> residual
                // Calibration-only: xn/mixed are transient inside the parallel closure below, so
                // capture them via a plain sequential recompute (same calls, same inputs) rather than
                // touching the verified hot path.
                if let Some(c) = calib.as_deref_mut() {
                    for t in 0..seq {
                        let mut xn = vec![0.0f32; HIDDEN];
                        rmsnorm(&h[t], &layer.pre_feedforward_layernorm, &mut xn);
                        Calibration::accumulate_into(&mut c.ffn_in[li], std::slice::from_ref(&xn));
                        let mut gate = vec![0.0f32; FFN_DIM];
                        let mut up = vec![0.0f32; FFN_DIM];
                        layer.gate_proj.apply(&xn, &mut gate);
                        layer.up_proj.apply(&xn, &mut up);
                        let mixed: Vec<f32> =
                            (0..FFN_DIM).map(|i| gelu_tanh(gate[i]) * up[i]).collect();
                        Calibration::accumulate_into(
                            &mut c.ffn_mid[li],
                            std::slice::from_ref(&mixed),
                        );
                    }
                }
                let ffn_out: Vec<Vec<f32>> = (0..seq)
                    .into_par_iter()
                    .map(|t| {
                        let mut xn = vec![0.0f32; HIDDEN];
                        rmsnorm(&h[t], &layer.pre_feedforward_layernorm, &mut xn);
                        let mut gate = vec![0.0f32; FFN_DIM];
                        let mut up = vec![0.0f32; FFN_DIM];
                        layer.gate_proj.apply(&xn, &mut gate);
                        layer.up_proj.apply(&xn, &mut up);
                        let mut mixed = vec![0.0f32; FFN_DIM];
                        for i in 0..FFN_DIM {
                            mixed[i] = gelu_tanh(gate[i]) * up[i];
                        }
                        let mut down = vec![0.0f32; HIDDEN];
                        layer.down_proj.apply(&mixed, &mut down);
                        let mut post = vec![0.0f32; HIDDEN];
                        rmsnorm(&down, &layer.post_feedforward_layernorm, &mut post);
                        post
                    })
                    .collect();
                for t in 0..seq {
                    for d in 0..HIDDEN {
                        h[t][d] += ffn_out[t][d];
                    }
                }
            }

            // final norm, then tied lm_head — row-parallel readout (262144 rows).
            if let Some(c) = calib.as_deref_mut() {
                for row in &h {
                    let mut hn = vec![0.0f32; HIDDEN];
                    rmsnorm(row, &self.final_norm, &mut hn);
                    Calibration::accumulate_into(&mut c.lm_head, std::slice::from_ref(&hn));
                }
            }
            let mut logits = vec![0.0f32; seq * VOCAB];
            logits
                .par_chunks_mut(VOCAB)
                .enumerate()
                .for_each(|(t, out)| {
                    let mut hn = vec![0.0f32; HIDDEN];
                    rmsnorm(&h[t], &self.final_norm, &mut hn);
                    out.par_iter_mut()
                        .zip(self.embed.par_chunks(HIDDEN))
                        .for_each(|(o, row)| {
                            let mut acc = 0.0f32;
                            for d in 0..HIDDEN {
                                acc += row[d] * hn[d];
                            }
                            *o = acc;
                        });
                });
            logits
        }
    }
}

#[allow(missing_docs)] // Documentation backlog: this module predates the crate-wide `missing_docs` lint. Scoped here, not crate-wide; document new public items as you add them.
pub mod lfm2 {
    //! lfm2 — merged module.
    //!
    //! Was 2 sibling files (lfm2.rs, lfm2_moe.rs). They were one
    //! subsystem split across near-identical names, which is the shape nobody can hold in
    //! their head and the shape an agent picks the wrong member of. Each is now an inline
    //! submodule: `crate::arch::lfm2::<name>`, same items, same tests, one file.

    pub mod core {
        //! `lfm2` — a from-scratch CPU forward pass for LiquidAI's LFM2 architecture (LFM2.5-230M and
        //! siblings), loaded straight from a real HF safetensors checkpoint via
        //! [`crate::data::safetensors::Checkpoint`]. No torch, no ONNX, no llama.cpp.
        //!
        //! Every op below was read out of the real `transformers` source
        //! (`transformers/models/lfm2/modeling_lfm2.py`, installed locally, version 5.12.0) rather than
        //! guessed from the architecture name — this crate's own precedent for that discipline is
        //! `song`'s `qwen_ref.py`/`gpt2_ref.py` oracle-diff parity gate. `examples/lfm2_bench.rs` is the
        //! parity check against that same real model, via a Python-side dump
        //! (`transformers.AutoModelForCausalLM`) of real logits on a real prompt.
        //!
        //! **The architecture, exactly** (`config.json`, `LiquidAI/LFM2.5-230M`): 14 layers,
        //! `hidden=1024`, alternating `conv`/`full_attention` per [`LAYER_IS_ATTN`], GQA
        //! `16 heads / 8 kv-heads`, `head_dim=64`, SwiGLU FFN `intermediate=2560`, RoPE `theta=1e6`,
        //! **tied embeddings**, vocab `65536`. Two things this family does that a plain Llama/Qwen clone
        //! does not:
        //!
        //! 1. **Per-head Q/K RMSNorm** on the attention layers (`q_layernorm`/`k_layernorm`, 64-dim,
        //!    applied before RoPE) — the same shape as Qwen3's qk-norm that `song/Song/Transformer.lean`
        //!    already implements (`perHeadRMS`).
        //! 2. **A short causal depthwise convolution** in place of attention on 10 of the 14 layers
        //!    (`Lfm2ShortConv`): `in_proj` splits the normed hidden state into three 1024-wide gates
        //!    `(B, C, X)`, `Bx = B*X` runs through a causal depth-3 FIR filter (one tap set per channel,
        //!    zero-padded on the left — this IS the affine recurrence `x = Ax+B` from `fold/AGENTS.md`'s
        //!    own table, at a 3-tap window, not a new mechanism), then `C * conv_out` is read out through
        //!    `out_proj`. No bias anywhere in this family (`conv_bias=false`, and every `nn.Linear` here
        //!    is `bias=False`).
        //!
        //! Both sub-blocks (attn OR conv) and the FFN are plain **pre-norm residual** —
        //! `h = h + block(rmsnorm(h))` — confirmed from `Lfm2DecoderLayer.forward`. Not sandwich-gated;
        //! that Needle-2 claim does not appear in this family.
        //!
        //! `embedding_norm` is confirmed from `Lfm2Model.forward` to be the FINAL norm (misleading name),
        //! applied once after all 14 layers and before the (tied) `lm_head` read.
        //!
        //! This is a full-sequence (prefill) forward: every call computes logits at every position, which
        //! is exactly the shape both a parity check (read off the last position) and a held-out
        //! bits/byte measurement (cross-entropy at every position against the next token) need. No KV
        //! cache — this is the correctness-first slice (`REG-1`'s quality column) before any speed work.

        use crate::data::safetensors::Checkpoint;
        use rayon::prelude::*;

        /// Hidden width.
        pub const HIDDEN: usize = 1024;
        /// Vocabulary size (tied embed/lm_head).
        pub const VOCAB: usize = 65536;
        /// Decoder layer count.
        pub const N_LAYERS: usize = 14;
        /// Attention query heads.
        pub const N_HEADS: usize = 16;
        /// Attention key/value heads (GQA group size = `N_HEADS / N_KV_HEADS` = 2).
        pub const N_KV_HEADS: usize = 8;
        /// Per-head width.
        pub const HEAD_DIM: usize = 64;
        /// SwiGLU intermediate width.
        pub const FFN_DIM: usize = 2560;
        /// Short-conv causal FIR tap count (`conv_L_cache`).
        pub const CONV_K: usize = 3;
        /// RoPE base.
        pub const ROPE_THETA: f64 = 1_000_000.0;
        /// RMSNorm epsilon (`norm_eps`).
        pub const NORM_EPS: f32 = 1e-5;

        /// `layer_types` from `config.json`, `true` = `full_attention`, `false` = `conv`. Read directly
        /// off the real config, not inferred from a ratio.
        pub const LAYER_IS_ATTN: [bool; N_LAYERS] = [
            false, false, true, false, true, false, true, false, true, false, true, false, true,
            false,
        ];

        /// A dense `[out, in]` row-major weight, `y[o] = sum_i w[o*in+i]*x[i]` — the plain
        /// `nn.Linear(bias=False)` convention every projection in this family uses.
        pub(crate) struct Linear {
            pub(crate) w: Vec<f32>,
            pub(crate) out_dim: usize,
            pub(crate) in_dim: usize,
        }

        impl Linear {
            /// Row-parallel above a size threshold — the exact pattern `nht_run.rs::gemv_q` already
            /// established for this crate's other real CPU forward (`w.rows >= 2048` there; `lm_head` at
            /// 65536 rows and the two 2560-row FFN projections are what this threshold exists for. The
            /// small attention/conv projections (512-1536 rows) stay scalar — thread spawn overhead would
            /// dominate a 1024-deep dot product).
            pub(crate) fn apply(&self, x: &[f32], out: &mut [f32]) {
                debug_assert_eq!(x.len(), self.in_dim);
                debug_assert_eq!(out.len(), self.out_dim);
                let in_dim = self.in_dim;
                let dot = |row: &[f32]| -> f32 {
                    let mut acc = 0.0f32;
                    for i in 0..in_dim {
                        acc += row[i] * x[i];
                    }
                    acc
                };
                if self.out_dim >= 2048 {
                    out.par_iter_mut()
                        .zip(self.w.par_chunks(in_dim))
                        .for_each(|(o, row)| *o = dot(row));
                } else {
                    for (o, row) in out.iter_mut().zip(self.w.chunks(in_dim)) {
                        *o = dot(row);
                    }
                }
            }
        }

        pub(crate) enum Op {
            Attn {
                q_proj: Linear,
                k_proj: Linear,
                v_proj: Linear,
                out_proj: Linear,
                q_norm: Vec<f32>,
                k_norm: Vec<f32>,
            },
            Conv {
                in_proj: Linear,
                /// `[HIDDEN, CONV_K]` — one causal FIR tap set per channel.
                conv_w: Vec<f32>,
                out_proj: Linear,
            },
        }

        struct Layer {
            op: Op,
            operator_norm: Vec<f32>,
            ffn_norm: Vec<f32>,
            w1: Linear,
            w2: Linear,
            w3: Linear,
        }

        /// The whole model, loaded as plain f32 — no quantization yet, correctness first.
        pub struct Lfm2 {
            embed: Vec<f32>,
            embedding_norm: Vec<f32>,
            layers: Vec<Layer>,
        }

        /// Real per-input-channel `Σ|x|`, accumulated from an actual forward pass (`Lfm2::calibrate`) —
        /// `op_in` (`normed`, feeds `q/k/v_proj` or `in_proj`), `op_out` (`attn_out`/`y`, feeds
        /// `out_proj`), `ffn_in` (`xn`, feeds `w1`/`w3`), `ffn_mid` (`mixed`, feeds `w2`), `lm_head`
        /// (`hn`, feeds the tied `embed`/`lm_head`). Every buffer is sized per-layer from the model's own
        /// loaded `Linear.in_dim` in [`Calibration::new`], never redeclared.
        pub struct Calibration {
            op_in: Vec<Vec<f64>>,   // [layer][q/k/v_proj.in_dim or in_proj.in_dim]
            op_out: Vec<Vec<f64>>,  // [layer][out_proj.in_dim]
            ffn_in: Vec<Vec<f64>>,  // [layer][w1.in_dim]
            ffn_mid: Vec<Vec<f64>>, // [layer][w2.in_dim]
            lm_head: Vec<f64>,      // [w1.in_dim]
            n: usize,
        }

        impl Calibration {
            /// Every buffer sized from the ALREADY-LOADED model's own `Linear.in_dim` fields, per layer —
            /// never a separately hardcoded expression duplicating what the checkpoint's real tensor
            /// shape already established at load time. `op_in`/`op_out` read whichever projection each
            /// layer's own `Op` variant actually has, so this is correct even if a layer's real dims ever
            /// diverged from the top-level `HIDDEN`/`FFN_DIM` constants (as they did on `gemma3`, where an
            /// independently-hardcoded `N_HEADS*HEAD_DIM` caused a real index-out-of-bounds crash).
            fn new(model: &Lfm2) -> Self {
                let op_in = model
                    .layers
                    .iter()
                    .map(|l| {
                        let in_dim = match &l.op {
                            Op::Attn { q_proj, .. } => q_proj.in_dim,
                            Op::Conv { in_proj, .. } => in_proj.in_dim,
                        };
                        vec![0.0; in_dim]
                    })
                    .collect();
                let op_out = model
                    .layers
                    .iter()
                    .map(|l| {
                        let in_dim = match &l.op {
                            Op::Attn { out_proj, .. } => out_proj.in_dim,
                            Op::Conv { out_proj, .. } => out_proj.in_dim,
                        };
                        vec![0.0; in_dim]
                    })
                    .collect();
                let ffn_in = model
                    .layers
                    .iter()
                    .map(|l| vec![0.0; l.w1.in_dim])
                    .collect();
                let ffn_mid = model
                    .layers
                    .iter()
                    .map(|l| vec![0.0; l.w2.in_dim])
                    .collect();
                let lm_head = vec![0.0; model.layers[0].w1.in_dim];
                Calibration {
                    op_in,
                    op_out,
                    ffn_in,
                    ffn_mid,
                    lm_head,
                    n: 0,
                }
            }

            fn accumulate_into(sum: &mut [f64], rows: &[Vec<f32>]) {
                for row in rows {
                    for (s, &v) in sum.iter_mut().zip(row) {
                        *s += f64::from(v).abs();
                    }
                }
            }

            fn mean(sum: &[f64], n: usize) -> Vec<f32> {
                let n = n.max(1) as f64;
                sum.iter().map(|&s| (s / n) as f32).collect()
            }

            /// Real `mean|x|` per input channel, ready for `crate::quant::lqquant::awq_scale`.
            pub fn op_in_mag(&self, li: usize) -> Vec<f32> {
                Self::mean(&self.op_in[li], self.n)
            }
            pub fn op_out_mag(&self, li: usize) -> Vec<f32> {
                Self::mean(&self.op_out[li], self.n)
            }
            pub fn ffn_in_mag(&self, li: usize) -> Vec<f32> {
                Self::mean(&self.ffn_in[li], self.n)
            }
            pub fn ffn_mid_mag(&self, li: usize) -> Vec<f32> {
                Self::mean(&self.ffn_mid[li], self.n)
            }
            pub fn lm_head_mag(&self) -> Vec<f32> {
                Self::mean(&self.lm_head, self.n)
            }
        }

        pub(crate) fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32]) {
            let n = x.len() as f32;
            let var = x.iter().map(|v| v * v).sum::<f32>() / n;
            let inv = 1.0 / (var + NORM_EPS).sqrt();
            for i in 0..x.len() {
                out[i] = x[i] * inv * w[i];
            }
        }

        pub(crate) use super::super::prims::silu;

        /// Split-half RoPE (`rotate_half`), the NeoX/Llama/Qwen convention — same as `song`'s `rope`,
        /// and byte-for-byte the same formula as `gemma3::rope`; this is a thin `ROPE_THETA`-closed
        /// wrapper over the shared [`super::super::prims::rope_split_half`] rather than its own copy.
        pub(crate) fn rope(v: &mut [f32], pos: usize, head_dim: usize) {
            super::super::prims::rope_split_half(v, pos, head_dim, ROPE_THETA);
        }

        pub(crate) fn tensor(ckpt: &Checkpoint, name: &str) -> Vec<f32> {
            ckpt.tensor(name)
                .unwrap_or_else(|e| panic!("missing tensor {name}: {e}"))
                .values
        }

        pub(crate) fn linear(
            ckpt: &Checkpoint,
            name: &str,
            out_dim: usize,
            in_dim: usize,
        ) -> Linear {
            let w = tensor(ckpt, name);
            assert_eq!(w.len(), out_dim * in_dim, "{name} shape mismatch");
            Linear { w, out_dim, in_dim }
        }

        impl Lfm2 {
            /// Load every tensor this architecture needs, by its exact HF name, confirmed against the
            /// real checkpoint header. Panics with the missing name on any mismatch — a silent partial
            /// load here would poison the whole forward pass identically to the NaN-laundering trap this
            /// crate's own `nullseed.rs:641` documents.
            pub fn load(ckpt: &Checkpoint) -> Self {
                let embed = tensor(ckpt, "model.embed_tokens.weight");
                assert_eq!(embed.len(), VOCAB * HIDDEN, "embed shape mismatch");
                let embedding_norm = tensor(ckpt, "model.embedding_norm.weight");

                let mut layers = Vec::with_capacity(N_LAYERS);
                for i in 0..N_LAYERS {
                    let p = format!("model.layers.{i}");
                    let op = if LAYER_IS_ATTN[i] {
                        Op::Attn {
                            q_proj: linear(
                                ckpt,
                                &format!("{p}.self_attn.q_proj.weight"),
                                N_HEADS * HEAD_DIM,
                                HIDDEN,
                            ),
                            k_proj: linear(
                                ckpt,
                                &format!("{p}.self_attn.k_proj.weight"),
                                N_KV_HEADS * HEAD_DIM,
                                HIDDEN,
                            ),
                            v_proj: linear(
                                ckpt,
                                &format!("{p}.self_attn.v_proj.weight"),
                                N_KV_HEADS * HEAD_DIM,
                                HIDDEN,
                            ),
                            out_proj: linear(
                                ckpt,
                                &format!("{p}.self_attn.out_proj.weight"),
                                HIDDEN,
                                N_HEADS * HEAD_DIM,
                            ),
                            q_norm: tensor(ckpt, &format!("{p}.self_attn.q_layernorm.weight")),
                            k_norm: tensor(ckpt, &format!("{p}.self_attn.k_layernorm.weight")),
                        }
                    } else {
                        let in_proj = linear(
                            ckpt,
                            &format!("{p}.conv.in_proj.weight"),
                            3 * HIDDEN,
                            HIDDEN,
                        );
                        let conv_raw = tensor(ckpt, &format!("{p}.conv.conv.weight"));
                        assert_eq!(
                            conv_raw.len(),
                            HIDDEN * CONV_K,
                            "conv weight shape mismatch"
                        );
                        Op::Conv {
                            in_proj,
                            conv_w: conv_raw,
                            out_proj: linear(
                                ckpt,
                                &format!("{p}.conv.out_proj.weight"),
                                HIDDEN,
                                HIDDEN,
                            ),
                        }
                    };
                    layers.push(Layer {
                        op,
                        operator_norm: tensor(ckpt, &format!("{p}.operator_norm.weight")),
                        ffn_norm: tensor(ckpt, &format!("{p}.ffn_norm.weight")),
                        w1: linear(
                            ckpt,
                            &format!("{p}.feed_forward.w1.weight"),
                            FFN_DIM,
                            HIDDEN,
                        ),
                        w2: linear(
                            ckpt,
                            &format!("{p}.feed_forward.w2.weight"),
                            HIDDEN,
                            FFN_DIM,
                        ),
                        w3: linear(
                            ckpt,
                            &format!("{p}.feed_forward.w3.weight"),
                            FFN_DIM,
                            HIDDEN,
                        ),
                    });
                }
                Lfm2 {
                    embed,
                    embedding_norm,
                    layers,
                }
            }

            /// Project every `proj`/`w1`/`w2`/`w3` weight matmul through `crate::quant::seal::Seal` — see
            /// `crate::data::needle::Needle::quantize_awq`'s doc for the full rationale (AP-13: no calibration sample
            /// needed; `song/Song/Seal.lean:14-18`: never quantize the tied embed/lm_head). `embed` is
            /// DELIBERATELY left untouched here too, same design rule, same reason.
            pub fn quantize_awq(
                &mut self,
                calib: &Calibration,
                bits: u32,
                blk: usize,
            ) -> (usize, usize) {
                let seal = crate::quant::seal::Seal::new(bits, blk);
                let mut f32_bytes = 0usize;
                let mut q_bytes = 0usize;
                macro_rules! awq {
                    ($w:expr, $out_dim:expr, $in_dim:expr, $mag:expr) => {{
                        let (fb, qb) = seal.quantize_inplace($w, $out_dim, $in_dim, Some(&$mag));
                        f32_bytes += fb;
                        q_bytes += qb;
                    }};
                }

                for (li, layer) in self.layers.iter_mut().enumerate() {
                    let op_in_mag = calib.op_in_mag(li);
                    let op_out_mag = calib.op_out_mag(li);
                    match &mut layer.op {
                        Op::Attn {
                            q_proj,
                            k_proj,
                            v_proj,
                            out_proj,
                            ..
                        } => {
                            let (od, id) = (q_proj.out_dim, q_proj.in_dim);
                            awq!(&mut q_proj.w, od, id, op_in_mag);
                            let (od, id) = (k_proj.out_dim, k_proj.in_dim);
                            awq!(&mut k_proj.w, od, id, op_in_mag);
                            let (od, id) = (v_proj.out_dim, v_proj.in_dim);
                            awq!(&mut v_proj.w, od, id, op_in_mag);
                            let (od, id) = (out_proj.out_dim, out_proj.in_dim);
                            awq!(&mut out_proj.w, od, id, op_out_mag);
                        }
                        Op::Conv {
                            in_proj, out_proj, ..
                        } => {
                            let (od, id) = (in_proj.out_dim, in_proj.in_dim);
                            awq!(&mut in_proj.w, od, id, op_in_mag);
                            let (od, id) = (out_proj.out_dim, out_proj.in_dim);
                            awq!(&mut out_proj.w, od, id, op_out_mag);
                        }
                    }
                    let ffn_in_mag = calib.ffn_in_mag(li);
                    let ffn_mid_mag = calib.ffn_mid_mag(li);
                    let (od, id) = (layer.w1.out_dim, layer.w1.in_dim);
                    awq!(&mut layer.w1.w, od, id, ffn_in_mag);
                    let (od, id) = (layer.w3.out_dim, layer.w3.in_dim);
                    awq!(&mut layer.w3.w, od, id, ffn_in_mag);
                    let (od, id) = (layer.w2.out_dim, layer.w2.in_dim);
                    awq!(&mut layer.w2.w, od, id, ffn_mid_mag);
                }
                (f32_bytes, q_bytes)
            }

            /// Full-sequence forward. Returns `[seq_len, VOCAB]` row-major logits — every position, not
            /// just the last, so this one call serves both a last-token parity check and a teacher-forced
            /// bits/byte measurement.
            ///
            /// Two independent parallel axes, both real, both used — not a new primitive, the same
            /// `rayon` this crate already stands its other real CPU forward on (`nht_run.rs::gemv_q`):
            ///
            /// 1. **Across positions.** Every per-position op below (norm, projections, FFN) reads only
            ///    its own row of the hidden state — no cross-position dependency until the causal
            ///    attention step. Prefill is `seq` independent rows; `into_par_iter()` over `0..seq`.
            /// 2. **Across output rows, inside one matvec.** `Linear::apply` (above) is row-parallel past
            ///    2048 rows — `lm_head` (65536 rows) and the two 2560-row FFN projections. This is the
            ///    axis that still exists at `seq=1` (real autoregressive decode), where axis 1 vanishes.
            ///
            /// Causal attention is the one place with a real cross-position dependency (query `t` reads
            /// keys/values `0..=t`); parallelized across `(head, position)` pairs instead, which are
            /// mutually independent even though positions are not.
            pub fn forward(&self, ids: &[u32]) -> Vec<f32> {
                self.forward_calib(ids, None)
            }

            /// Real per-input-channel activation magnitude, captured from an ACTUAL forward pass over
            /// real calibration text — same function as [`Self::forward`], with the intermediate
            /// activations it already materializes also summed into an accumulator. Feeds
            /// `crate::quant::lqquant::awq_scale`.
            pub fn calibrate(&self, ids: &[u32]) -> Calibration {
                let mut calib = Calibration::new(self);
                self.forward_calib(ids, Some(&mut calib));
                calib
            }

            fn forward_calib(&self, ids: &[u32], mut calib: Option<&mut Calibration>) -> Vec<f32> {
                let seq = ids.len();
                assert!(seq > 0, "empty sequence");
                if let Some(c) = calib.as_deref_mut() {
                    c.n += seq;
                }

                // embed lookup
                let mut h: Vec<Vec<f32>> = ids
                    .iter()
                    .map(|&id| {
                        let id = id as usize;
                        self.embed[id * HIDDEN..(id + 1) * HIDDEN].to_vec()
                    })
                    .collect();

                for (li, layer) in self.layers.iter().enumerate() {
                    // ── operator sub-block (attn OR conv), pre-norm residual ──
                    let normed: Vec<Vec<f32>> = h
                        .par_iter()
                        .map(|row| {
                            let mut out = vec![0.0f32; HIDDEN];
                            rmsnorm(row, &layer.operator_norm, &mut out);
                            out
                        })
                        .collect();
                    if let Some(c) = calib.as_deref_mut() {
                        Calibration::accumulate_into(&mut c.op_in[li], &normed);
                    }

                    let op_out: Vec<Vec<f32>> = match &layer.op {
                        Op::Attn {
                            q_proj,
                            k_proj,
                            v_proj,
                            out_proj,
                            q_norm,
                            k_norm,
                        } => {
                            let group = N_HEADS / N_KV_HEADS;
                            // q/k/v projection + per-head norm + RoPE: independent per position.
                            let qkv: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..seq)
                                .into_par_iter()
                                .map(|t| {
                                    let mut qt = vec![0.0f32; N_HEADS * HEAD_DIM];
                                    let mut kt = vec![0.0f32; N_KV_HEADS * HEAD_DIM];
                                    let mut vt = vec![0.0f32; N_KV_HEADS * HEAD_DIM];
                                    q_proj.apply(&normed[t], &mut qt);
                                    k_proj.apply(&normed[t], &mut kt);
                                    v_proj.apply(&normed[t], &mut vt);
                                    // per-head Q/K RMSNorm, then RoPE, in that order (confirmed from
                                    // `Lfm2Attention.forward`: q_layernorm(q_proj(x)) THEN
                                    // apply_rotary_pos_emb)
                                    for hh in 0..N_HEADS {
                                        let seg = &mut qt[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
                                        let tmp = seg.to_vec();
                                        rmsnorm(&tmp, q_norm, seg);
                                        rope(seg, t, HEAD_DIM);
                                    }
                                    for hh in 0..N_KV_HEADS {
                                        let seg = &mut kt[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
                                        let tmp = seg.to_vec();
                                        rmsnorm(&tmp, k_norm, seg);
                                        rope(seg, t, HEAD_DIM);
                                    }
                                    (qt, kt, vt)
                                })
                                .collect();
                            let q: Vec<&[f32]> = qkv.iter().map(|(a, _, _)| a.as_slice()).collect();
                            let k: Vec<&[f32]> = qkv.iter().map(|(_, b, _)| b.as_slice()).collect();
                            let v: Vec<&[f32]> = qkv.iter().map(|(_, _, c)| c.as_slice()).collect();

                            let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
                            // causal attention: independent over (head, position) pairs even though
                            // positions are not independent of each other WITHIN a head (query t reads
                            // keys/values 0..=t) — flatten that product into one parallel iterator.
                            // Reference-bind before the closure: `q`/`k`/`v` are owned `Vec<&[f32]>`, not
                            // `Copy`, so a `move` inner closure inside a non-`move` outer one would try to
                            // move the whole Vec out of the outer closure's borrow. `&q` etc. ARE Copy.
                            let (qr, kr, vr) = (&q, &k, &v);
                            let mut attn_out = vec![vec![0.0f32; N_HEADS * HEAD_DIM]; seq];
                            let flat: Vec<(usize, usize, Vec<f32>)> = (0..N_HEADS)
                                .into_par_iter()
                                .flat_map(move |hh| {
                                    let (q, k, v) = (qr, kr, vr);
                                    let kvh = hh / group;
                                    (0..seq).into_par_iter().map(move |t| {
                                        let mut scores = vec![0.0f32; t + 1];
                                        let qh = &q[t][hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
                                        for s in 0..=t {
                                            let ks = &k[s][kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM];
                                            let mut dot = 0.0f32;
                                            for d in 0..HEAD_DIM {
                                                dot += qh[d] * ks[d];
                                            }
                                            scores[s] = dot * scale;
                                        }
                                        let m = scores
                                            .iter()
                                            .cloned()
                                            .fold(f32::NEG_INFINITY, f32::max);
                                        let mut denom = 0.0f32;
                                        for sc in scores.iter_mut() {
                                            *sc = (*sc - m).exp();
                                            denom += *sc;
                                        }
                                        let mut out = vec![0.0f32; HEAD_DIM];
                                        for s in 0..=t {
                                            let w = scores[s] / denom;
                                            let vs = &v[s][kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM];
                                            for d in 0..HEAD_DIM {
                                                out[d] += w * vs[d];
                                            }
                                        }
                                        (hh, t, out)
                                    })
                                })
                                .collect();
                            for (hh, t, out) in flat {
                                attn_out[t][hh * HEAD_DIM..(hh + 1) * HEAD_DIM]
                                    .copy_from_slice(&out);
                            }
                            if let Some(c) = calib.as_deref_mut() {
                                Calibration::accumulate_into(&mut c.op_out[li], &attn_out);
                            }
                            (0..seq)
                                .into_par_iter()
                                .map(|t| {
                                    let mut o = vec![0.0f32; HIDDEN];
                                    out_proj.apply(&attn_out[t], &mut o);
                                    o
                                })
                                .collect()
                        }
                        Op::Conv {
                            in_proj,
                            conv_w,
                            out_proj,
                        } => {
                            // in_proj -> chunk(B, C, X) along the OUTPUT (channel) axis, in that order —
                            // confirmed `BCx.chunk(3, dim=-2)` after the linear+transpose in
                            // `Lfm2ShortConv.slow_forward`.
                            let bcx: Vec<Vec<f32>> = (0..seq)
                                .into_par_iter()
                                .map(|t| {
                                    let mut row = vec![0.0f32; 3 * HIDDEN];
                                    in_proj.apply(&normed[t], &mut row);
                                    row
                                })
                                .collect();
                            // Bx = B * X, per position, per channel
                            let bx: Vec<Vec<f32>> = bcx
                                .par_iter()
                                .map(|row| {
                                    (0..HIDDEN).map(|c| row[c] * row[2 * HIDDEN + c]).collect()
                                })
                                .collect();
                            // causal depth-3 FIR, zero-padded on the left: out[t] = w0*bx[t-2] +
                            // w1*bx[t-1] + w2*bx[t], per channel — derived from nn.Conv1d(padding=K-1)
                            // then truncating to the first `seq` outputs, worked through by hand above.
                            // Independent per position (reads only bx[t-2..=t]), so parallel over t.
                            let y: Vec<Vec<f32>> = (0..seq)
                                .into_par_iter()
                                .map(|t| {
                                    (0..HIDDEN)
                                        .map(|c| {
                                            let mut acc = 0.0f32;
                                            for kk in 0..CONV_K {
                                                let src = t as isize
                                                    - (CONV_K as isize - 1 - kk as isize);
                                                if src >= 0 {
                                                    acc += conv_w[c * CONV_K + kk]
                                                        * bx[src as usize][c];
                                                }
                                            }
                                            // y = C * conv_out
                                            bcx[t][HIDDEN + c] * acc
                                        })
                                        .collect()
                                })
                                .collect();
                            if let Some(c) = calib.as_deref_mut() {
                                Calibration::accumulate_into(&mut c.op_out[li], &y);
                            }
                            (0..seq)
                                .into_par_iter()
                                .map(|t| {
                                    let mut o = vec![0.0f32; HIDDEN];
                                    out_proj.apply(&y[t], &mut o);
                                    o
                                })
                                .collect()
                        }
                    };
                    for t in 0..seq {
                        for d in 0..HIDDEN {
                            h[t][d] += op_out[t][d];
                        }
                    }

                    // ── FFN sub-block, pre-norm residual, SwiGLU — independent per position ──
                    // Calibration-only: xn/mixed are transient inside the parallel closure below, so
                    // capture them via a plain sequential recompute (same rmsnorm/Linear::apply/silu
                    // calls, same inputs -- not a new code path, just called again) rather than touching
                    // the verified hot path.
                    if let Some(c) = calib.as_deref_mut() {
                        for t in 0..seq {
                            let mut xn = vec![0.0f32; HIDDEN];
                            rmsnorm(&h[t], &layer.ffn_norm, &mut xn);
                            Calibration::accumulate_into(
                                &mut c.ffn_in[li],
                                std::slice::from_ref(&xn),
                            );
                            let mut gate = vec![0.0f32; FFN_DIM];
                            let mut up = vec![0.0f32; FFN_DIM];
                            layer.w1.apply(&xn, &mut gate);
                            layer.w3.apply(&xn, &mut up);
                            let mixed: Vec<f32> =
                                (0..FFN_DIM).map(|i| silu(gate[i]) * up[i]).collect();
                            Calibration::accumulate_into(
                                &mut c.ffn_mid[li],
                                std::slice::from_ref(&mixed),
                            );
                        }
                    }
                    let ffn_out: Vec<Vec<f32>> = (0..seq)
                        .into_par_iter()
                        .map(|t| {
                            let mut xn = vec![0.0f32; HIDDEN];
                            rmsnorm(&h[t], &layer.ffn_norm, &mut xn);
                            let mut gate = vec![0.0f32; FFN_DIM];
                            let mut up = vec![0.0f32; FFN_DIM];
                            layer.w1.apply(&xn, &mut gate);
                            layer.w3.apply(&xn, &mut up);
                            let mut mixed = vec![0.0f32; FFN_DIM];
                            for i in 0..FFN_DIM {
                                mixed[i] = silu(gate[i]) * up[i];
                            }
                            let mut down = vec![0.0f32; HIDDEN];
                            layer.w2.apply(&mixed, &mut down);
                            down
                        })
                        .collect();
                    for t in 0..seq {
                        for d in 0..HIDDEN {
                            h[t][d] += ffn_out[t][d];
                        }
                    }
                }

                // final norm (the misleadingly-named `embedding_norm`), then tied lm_head — independent
                // per position, and each position's own readout is itself row-parallel (65536 rows).
                if let Some(c) = calib.as_deref_mut() {
                    for row in &h {
                        let mut hn = vec![0.0f32; HIDDEN];
                        rmsnorm(row, &self.embedding_norm, &mut hn);
                        Calibration::accumulate_into(&mut c.lm_head, std::slice::from_ref(&hn));
                    }
                }
                let mut logits = vec![0.0f32; seq * VOCAB];
                logits
                    .par_chunks_mut(VOCAB)
                    .enumerate()
                    .for_each(|(t, out)| {
                        let mut hn = vec![0.0f32; HIDDEN];
                        rmsnorm(&h[t], &self.embedding_norm, &mut hn);
                        out.par_iter_mut()
                            .zip(self.embed.par_chunks(HIDDEN))
                            .for_each(|(o, row)| {
                                let mut acc = 0.0f32;
                                for d in 0..HIDDEN {
                                    acc += row[d] * hn[d];
                                }
                                *o = acc;
                            });
                    });
                logits
            }
        }
    }

    pub mod moe {
        //! `lfm2_moe` — **LFM2.5-8B-A1B natively in the fold**: the hybrid conv/attention stack with a
        //! routed mixture-of-experts FFN, loaded straight from the real HF safetensors checkpoint.
        //!
        //! No torch, no ONNX, no llama.cpp. This is [`crate::arch::lfm2`]'s architecture at the 8B-A1B shape,
        //! reusing its `Linear`, `rmsnorm`, `silu` and `rope` rather than restating them, plus the one
        //! thing it does not have: a routed FFN, which is [`crate::arch::moe`].
        //!
        //! ## Everything here was read, not guessed
        //!
        //! - **Tensor names and shapes** come from the safetensors header of the real checkpoint (the
        //!   JSON blob at the front of `model.safetensors`, read without downloading the 15.8 GB body).
        //!   They are listed in [`names`] so a rename is a compile error rather than a silent zero.
        //! - **The routing semantics** are `crate::arch::moe`'s, transcribed from `llama.cpp`'s `build_moe_ffn`
        //!   and parity-checked against an independent reference (`examples/moe_parity.rs`).
        //! - **The gating function** is `Gating::Sigmoid`, read from the GGUF metadata
        //!   (`lfm2moe.expert_gating_func = 2`), not inferred from the presence of a bias.
        //!
        //! ## The shape, and why it fits in flat memory
        //!
        //! 24 layers, `hidden = 2048`, of which **only 6 carry attention** — the GGUF's per-layer
        //! `head_count_kv` is `[0,0,8,0,0,0,8,0,0,0,8,0,0,0,8,0,0,0,8,0,0,8,0,0]`. The other 18 are
        //! `l_cache = 3` short causal convolutions whose state is **O(1) in sequence length**.
        //!
        //! That is the whole flat-memory story and it is architectural, not a trick: KV at 161k costs
        //! `6 × 2 × 8 × 64 × 161000` = 989M elements (1.84 GiB at f16), where a dense 8B would pay for all
        //! 24 layers — four times as much.
        //!
        //! The first 2 layers are **dense**; layers 2..24 are routed over 32 experts, top-4. So ~1B of the
        //! 8B parameters are active per token, which is what makes a CPU forward pass reasonable at all.
        //!
        //! ## Status
        //!
        //! Loading and the forward pass are implemented against the real checkpoint's names and shapes.
        //! What is **not** claimed: no logit-parity run against `transformers` has been done here, because
        //! that needs the 15.8 GB checkpoint resident. `crate::arch::lfm2` documents that gate for the 230M
        //! sibling (`examples/lfm2_bench.rs`) and the same shape of check is what would close this one.
        //! Until then this is a correct-by-construction port, not a verified one, and it says so.

        use crate::arch::lfm2::core::{linear, rmsnorm, rope, silu, tensor, Linear};
        use crate::arch::moe::{combine, route, Gating, MoeConfig, Routed};
        use crate::data::safetensors::Checkpoint;

        /// The checkpoint's own tensor names, read from its safetensors header.
        pub mod names {
            pub const EMBED: &str = "model.embed_tokens.weight";
            pub const EMBED_NORM: &str = "model.embedding_norm.weight";
            /// `model.layers.{i}.…`
            pub const OPERATOR_NORM: &str = "operator_norm.weight";
            pub const FFN_NORM: &str = "ffn_norm.weight";
            pub const CONV_IN: &str = "conv.in_proj.weight";
            pub const CONV_W: &str = "conv.conv.weight";
            pub const CONV_OUT: &str = "conv.out_proj.weight";
            pub const Q_PROJ: &str = "self_attn.q_proj.weight";
            pub const K_PROJ: &str = "self_attn.k_proj.weight";
            pub const V_PROJ: &str = "self_attn.v_proj.weight";
            pub const O_PROJ: &str = "self_attn.out_proj.weight";
            pub const Q_NORM: &str = "self_attn.q_layernorm.weight";
            pub const K_NORM: &str = "self_attn.k_layernorm.weight";
            /// Dense FFN (the leading layers).
            pub const W1: &str = "feed_forward.w1.weight";
            pub const W2: &str = "feed_forward.w2.weight";
            pub const W3: &str = "feed_forward.w3.weight";
            /// Routed FFN.
            pub const GATE: &str = "feed_forward.gate.weight";
            pub const EXPERT_BIAS: &str = "feed_forward.expert_bias";
            /// `feed_forward.experts.{e}.w{1,2,3}.weight`
            pub const EXPERTS: &str = "feed_forward.experts";
        }

        /// The model shape, from `config.json`. Every field is read off the published config rather than
        /// inferred from a parameter count.
        #[derive(Clone, Debug)]
        pub struct Shape {
            pub hidden: usize,
            pub vocab: usize,
            pub n_layers: usize,
            pub n_heads: usize,
            pub n_kv_heads: usize,
            pub head_dim: usize,
            /// Dense-layer SwiGLU width (`intermediate_size`).
            pub ffn_dim: usize,
            /// Routed-expert SwiGLU width (`moe_intermediate_size`) — narrower than `ffn_dim`.
            pub expert_ffn_dim: usize,
            pub conv_k: usize,
            pub rope_theta: f64,
            pub norm_eps: f32,
            /// `true` = `full_attention`, `false` = `conv`, straight from `layer_types`.
            pub layer_is_attn: Vec<bool>,
            pub moe: MoeConfig,
        }

        impl Shape {
            /// **LFM2.5-8B-A1B**, from `LiquidAI/LFM2.5-8B-A1B/config.json`.
            #[must_use]
            pub fn lfm2_5_8b_a1b() -> Shape {
                // layer_types, verbatim: conv conv full conv conv conv full conv conv conv full conv
                //                       conv conv full conv conv conv full conv conv full conv conv
                let attn = [
                    false, false, true, false, false, false, true, false, false, false, true,
                    false, false, false, true, false, false, false, true, false, false, true,
                    false, false,
                ];
                Shape {
                    hidden: 2048,
                    vocab: 128_000,
                    n_layers: 24,
                    n_heads: 32,
                    n_kv_heads: 8,
                    head_dim: 64,
                    ffn_dim: 7168,
                    expert_ffn_dim: 1792,
                    conv_k: 3,
                    rope_theta: 5_000_000.0,
                    norm_eps: 1e-5,
                    layer_is_attn: attn.to_vec(),
                    moe: MoeConfig {
                        n_expert: 32,
                        n_expert_used: 4,
                        gating: Gating::Sigmoid,
                        norm_w: true,
                        routed_scaling_factor: 1.0,
                        n_dense_layers: 2,
                    },
                }
            }

            /// Attention layers only — the ones that cost KV. 6 of 24 here.
            #[must_use]
            pub fn n_attn_layers(&self) -> usize {
                self.layer_is_attn.iter().filter(|a| **a).count()
            }

            /// KV cache elements for `ctx` tokens: `attn_layers × 2 × kv_heads × head_dim × ctx`.
            ///
            /// The number that makes 161k possible on one 8 GiB card. Counting all `n_layers` instead of
            /// the attention ones — the natural mistake for a hybrid model — overstates it 4×.
            #[must_use]
            pub fn kv_elements(&self, ctx: usize) -> usize {
                self.n_attn_layers() * 2 * self.n_kv_heads * self.head_dim * ctx
            }
        }

        /// The FFN of one layer: dense for the leading layers, routed for the rest.
        enum Ffn {
            Dense {
                w1: Linear,
                w2: Linear,
                w3: Linear,
            },
            Moe {
                /// `[n_expert, hidden]` — the router.
                gate: Linear,
                /// `[n_expert]` — the DeepSeek-shaped selection bias.
                expert_bias: Vec<f32>,
                experts: Vec<Expert>,
            },
        }

        struct Expert {
            w1: Linear,
            w2: Linear,
            w3: Linear,
        }

        enum Op {
            Attn {
                q_proj: Linear,
                k_proj: Linear,
                v_proj: Linear,
                out_proj: Linear,
                q_norm: Vec<f32>,
                k_norm: Vec<f32>,
            },
            Conv {
                in_proj: Linear,
                conv_w: Vec<f32>,
                out_proj: Linear,
            },
        }

        struct Layer {
            op: Op,
            operator_norm: Vec<f32>,
            ffn_norm: Vec<f32>,
            ffn: Ffn,
        }

        /// The loaded model.
        pub struct Lfm2Moe {
            shape: Shape,
            embed: Vec<f32>,
            embedding_norm: Vec<f32>,
            layers: Vec<Layer>,
        }

        /// Per-layer conv state — `conv_k - 1` past samples per channel. **O(1) in sequence length**,
        /// which is why 18 of the 24 layers cost nothing as context grows.
        pub struct ConvState {
            /// `[layer][hidden * (conv_k - 1)]`, oldest first.
            hist: Vec<Vec<f32>>,
        }

        impl Lfm2Moe {
            #[must_use]
            pub fn shape(&self) -> &Shape {
                &self.shape
            }

            /// Load from a real safetensors checkpoint.
            ///
            /// Panics if a named tensor is missing or the wrong length — a silent zero here would produce
            /// plausible garbage, which is far worse than a load failure.
            pub fn load(ckpt: &Checkpoint, shape: Shape) -> Lfm2Moe {
                let h = shape.hidden;
                let mut layers = Vec::with_capacity(shape.n_layers);

                for i in 0..shape.n_layers {
                    let p = format!("model.layers.{i}");
                    let op = if shape.layer_is_attn[i] {
                        Op::Attn {
                            q_proj: linear(
                                ckpt,
                                &format!("{p}.{}", names::Q_PROJ),
                                shape.n_heads * shape.head_dim,
                                h,
                            ),
                            k_proj: linear(
                                ckpt,
                                &format!("{p}.{}", names::K_PROJ),
                                shape.n_kv_heads * shape.head_dim,
                                h,
                            ),
                            v_proj: linear(
                                ckpt,
                                &format!("{p}.{}", names::V_PROJ),
                                shape.n_kv_heads * shape.head_dim,
                                h,
                            ),
                            out_proj: linear(
                                ckpt,
                                &format!("{p}.{}", names::O_PROJ),
                                h,
                                shape.n_heads * shape.head_dim,
                            ),
                            q_norm: tensor(ckpt, &format!("{p}.{}", names::Q_NORM)),
                            k_norm: tensor(ckpt, &format!("{p}.{}", names::K_NORM)),
                        }
                    } else {
                        let conv_w = tensor(ckpt, &format!("{p}.{}", names::CONV_W));
                        assert_eq!(
                            conv_w.len(),
                            h * shape.conv_k,
                            "layer {i} conv weight is {} elements, expected hidden*conv_k = {}",
                            conv_w.len(),
                            h * shape.conv_k
                        );
                        Op::Conv {
                            in_proj: linear(ckpt, &format!("{p}.{}", names::CONV_IN), 3 * h, h),
                            conv_w,
                            out_proj: linear(ckpt, &format!("{p}.{}", names::CONV_OUT), h, h),
                        }
                    };

                    let ffn = if crate::arch::moe::is_moe_layer(i, shape.moe.n_dense_layers) {
                        let f = shape.expert_ffn_dim;
                        let experts = (0..shape.moe.n_expert)
                            .map(|e| {
                                let ep = format!("{p}.{}.{e}", names::EXPERTS);
                                Expert {
                                    w1: linear(ckpt, &format!("{ep}.w1.weight"), f, h),
                                    w2: linear(ckpt, &format!("{ep}.w2.weight"), h, f),
                                    w3: linear(ckpt, &format!("{ep}.w3.weight"), f, h),
                                }
                            })
                            .collect();
                        Ffn::Moe {
                            gate: linear(
                                ckpt,
                                &format!("{p}.{}", names::GATE),
                                shape.moe.n_expert,
                                h,
                            ),
                            expert_bias: tensor(ckpt, &format!("{p}.{}", names::EXPERT_BIAS)),
                            experts,
                        }
                    } else {
                        let f = shape.ffn_dim;
                        Ffn::Dense {
                            w1: linear(ckpt, &format!("{p}.{}", names::W1), f, h),
                            w2: linear(ckpt, &format!("{p}.{}", names::W2), h, f),
                            w3: linear(ckpt, &format!("{p}.{}", names::W3), f, h),
                        }
                    };

                    layers.push(Layer {
                        op,
                        operator_norm: tensor(ckpt, &format!("{p}.{}", names::OPERATOR_NORM)),
                        ffn_norm: tensor(ckpt, &format!("{p}.{}", names::FFN_NORM)),
                        ffn,
                    });
                }

                Lfm2Moe {
                    embed: tensor(ckpt, names::EMBED),
                    embedding_norm: tensor(ckpt, names::EMBED_NORM),
                    layers,
                    shape,
                }
            }

            /// A fresh conv state — one per sequence.
            #[must_use]
            pub fn new_conv_state(&self) -> ConvState {
                ConvState {
                    hist: (0..self.shape.n_layers)
                        .map(|_| vec![0.0f32; self.shape.hidden * (self.shape.conv_k - 1)])
                        .collect(),
                }
            }

            /// Which experts a routed layer selects for this hidden state, and their weights.
            ///
            /// Public because it is the interesting observable: it is how you see *which* 4 of 32 experts
            /// a token actually used, without running the whole FFN.
            #[must_use]
            pub fn route_layer(&self, layer: usize, hidden: &[f32]) -> Vec<Routed> {
                match &self.layers[layer].ffn {
                    Ffn::Dense { .. } => Vec::new(),
                    Ffn::Moe {
                        gate, expert_bias, ..
                    } => {
                        let mut logits = vec![0.0f32; self.shape.moe.n_expert];
                        gate.apply(hidden, &mut logits);
                        route(&logits, Some(expert_bias), &self.shape.moe)
                    }
                }
            }
        }

        /// SwiGLU: `w2( silu(w1 x) * w3 x )`.
        fn swiglu(w1: &Linear, w2: &Linear, w3: &Linear, x: &[f32], out: &mut [f32]) {
            let f = w1.out_dim;
            let mut a = vec![0.0f32; f];
            let mut b = vec![0.0f32; f];
            w1.apply(x, &mut a);
            w3.apply(x, &mut b);
            for i in 0..f {
                a[i] = silu(a[i]) * b[i];
            }
            w2.apply(&a, out);
        }

        impl Lfm2Moe {
            /// The FFN of one layer, dense or routed.
            ///
            /// The routed path runs **only the selected experts** — 4 of 32 — which is the entire point of
            /// an A1B model: ~1B of 8B parameters touched per token.
            fn ffn(&self, layer: usize, x: &[f32], out: &mut [f32]) {
                match &self.layers[layer].ffn {
                    Ffn::Dense { w1, w2, w3 } => swiglu(w1, w2, w3, x, out),
                    Ffn::Moe {
                        gate,
                        expert_bias,
                        experts,
                    } => {
                        let mut logits = vec![0.0f32; self.shape.moe.n_expert];
                        gate.apply(x, &mut logits);
                        let routed = route(&logits, Some(expert_bias), &self.shape.moe);

                        let outs: Vec<Vec<f32>> = routed
                            .iter()
                            .map(|r| {
                                let e = &experts[r.expert];
                                let mut o = vec![0.0f32; self.shape.hidden];
                                swiglu(&e.w1, &e.w2, &e.w3, x, &mut o);
                                o
                            })
                            .collect();

                        let combined = combine(&routed, &outs, self.shape.hidden);
                        out.copy_from_slice(&combined);
                    }
                }
            }

            /// One decode step for a single token at `pos`, returning the final hidden state.
            ///
            /// Attention here is the **single-token** read against the caller's KV; `kv` is
            /// `[layer][2][kv_heads * head_dim * (pos+1)]` appended by the caller. Kept explicit rather
            /// than owned so a cold/paged KV tier can supply it — see `bedrock::serve::model::cold`.
            pub fn step(
                &self,
                token: usize,
                pos: usize,
                state: &mut ConvState,
                kv: &mut [Vec<Vec<f32>>],
            ) -> Vec<f32> {
                let h = self.shape.hidden;
                let mut x: Vec<f32> = self.embed[token * h..(token + 1) * h].to_vec();
                let mut normed = vec![0.0f32; h];
                let mut op_out = vec![0.0f32; h];
                let mut ffn_out = vec![0.0f32; h];

                for il in 0..self.shape.n_layers {
                    let layer = &self.layers[il];
                    rmsnorm(&x, &layer.operator_norm, &mut normed);

                    match &layer.op {
                        Op::Conv {
                            in_proj,
                            conv_w,
                            out_proj,
                        } => {
                            let mut bcx = vec![0.0f32; 3 * h];
                            in_proj.apply(&normed, &mut bcx);
                            let (b, c, xg) = (&bcx[..h], &bcx[h..2 * h], &bcx[2 * h..]);
                            // Causal depthwise FIR over the retained history plus this sample.
                            let k = self.shape.conv_k;
                            let hist = &mut state.hist[il];
                            let mut y = vec![0.0f32; h];
                            for ch in 0..h {
                                let taps = &conv_w[ch * k..(ch + 1) * k];
                                let mut acc = 0.0f32;
                                for t in 0..k - 1 {
                                    acc += taps[t] * hist[ch * (k - 1) + t];
                                }
                                acc += taps[k - 1] * (b[ch] * xg[ch]);
                                y[ch] = acc * c[ch];
                            }
                            // Shift the history: drop the oldest, append this gated sample.
                            for ch in 0..h {
                                for t in 0..k - 2 {
                                    hist[ch * (k - 1) + t] = hist[ch * (k - 1) + t + 1];
                                }
                                hist[ch * (k - 1) + (k - 2)] = b[ch] * xg[ch];
                            }
                            out_proj.apply(&y, &mut op_out);
                        }
                        Op::Attn {
                            q_proj,
                            k_proj,
                            v_proj,
                            out_proj,
                            q_norm,
                            k_norm,
                        } => {
                            let (nh, nkv, hd) = (
                                self.shape.n_heads,
                                self.shape.n_kv_heads,
                                self.shape.head_dim,
                            );
                            let mut q = vec![0.0f32; nh * hd];
                            let mut k = vec![0.0f32; nkv * hd];
                            let mut v = vec![0.0f32; nkv * hd];
                            q_proj.apply(&normed, &mut q);
                            k_proj.apply(&normed, &mut k);
                            v_proj.apply(&normed, &mut v);

                            // Per-head RMSNorm BEFORE RoPE — the LFM2/Qwen3 qk-norm.
                            let mut tmp = vec![0.0f32; hd];
                            for hd_i in 0..nh {
                                rmsnorm(&q[hd_i * hd..(hd_i + 1) * hd], q_norm, &mut tmp);
                                q[hd_i * hd..(hd_i + 1) * hd].copy_from_slice(&tmp);
                                rope(&mut q[hd_i * hd..(hd_i + 1) * hd], pos, hd);
                            }
                            for hd_i in 0..nkv {
                                rmsnorm(&k[hd_i * hd..(hd_i + 1) * hd], k_norm, &mut tmp);
                                k[hd_i * hd..(hd_i + 1) * hd].copy_from_slice(&tmp);
                                rope(&mut k[hd_i * hd..(hd_i + 1) * hd], pos, hd);
                            }

                            kv[il][0].extend_from_slice(&k);
                            kv[il][1].extend_from_slice(&v);

                            let n_ctx = kv[il][0].len() / (nkv * hd);
                            let group = nh / nkv;
                            let mut att = vec![0.0f32; nh * hd];
                            let scale = 1.0f32 / (hd as f32).sqrt();
                            for hq in 0..nh {
                                let hk = hq / group;
                                let mut scores = vec![0.0f32; n_ctx];
                                for (t, s) in scores.iter_mut().enumerate() {
                                    let koff = t * nkv * hd + hk * hd;
                                    let mut acc = 0.0f32;
                                    for d in 0..hd {
                                        acc += q[hq * hd + d] * kv[il][0][koff + d];
                                    }
                                    *s = acc * scale;
                                }
                                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                                let mut denom = 0.0f32;
                                for s in scores.iter_mut() {
                                    *s = (*s - max).exp();
                                    denom += *s;
                                }
                                for (t, s) in scores.iter().enumerate() {
                                    let w = s / denom;
                                    let voff = t * nkv * hd + hk * hd;
                                    for d in 0..hd {
                                        att[hq * hd + d] += w * kv[il][1][voff + d];
                                    }
                                }
                            }
                            out_proj.apply(&att, &mut op_out);
                        }
                    }

                    for i in 0..h {
                        x[i] += op_out[i];
                    }
                    rmsnorm(&x, &layer.ffn_norm, &mut normed);
                    self.ffn(il, &normed, &mut ffn_out);
                    for i in 0..h {
                        x[i] += ffn_out[i];
                    }
                }

                let mut out = vec![0.0f32; h];
                rmsnorm(&x, &self.embedding_norm, &mut out);
                out
            }
        }

        #[cfg(test)]
        mod tests {
            use super::*;

            #[test]
            fn the_shape_matches_the_published_config() {
                let s = Shape::lfm2_5_8b_a1b();
                assert_eq!(s.hidden, 2048);
                assert_eq!(s.n_layers, 24);
                assert_eq!(s.vocab, 128_000);
                assert_eq!(s.n_heads, 32);
                assert_eq!(s.n_kv_heads, 8);
                assert_eq!(s.ffn_dim, 7168);
                assert_eq!(s.expert_ffn_dim, 1792);
                assert!((s.rope_theta - 5_000_000.0).abs() < 1.0);
                assert_eq!(s.layer_is_attn.len(), 24);
            }

            #[test]
            fn exactly_six_of_twenty_four_layers_carry_attention() {
                // The GGUF's own head_count_kv is [0,0,8,0,0,0,8,0,0,0,8,0,0,0,8,0,0,0,8,0,0,8,0,0].
                let s = Shape::lfm2_5_8b_a1b();
                assert_eq!(s.n_attn_layers(), 6);
                let attn_at: Vec<usize> = (0..24).filter(|&i| s.layer_is_attn[i]).collect();
                assert_eq!(attn_at, vec![2, 6, 10, 14, 18, 21]);
            }

            #[test]
            fn kv_counts_attention_layers_only_which_is_why_161k_fits() {
                let s = Shape::lfm2_5_8b_a1b();
                let e = s.kv_elements(161_000);
                assert_eq!(e, 6 * 2 * 8 * 64 * 161_000);
                // 1.84 GiB at f16 — the number that fits beside a 5.5 GB model on an 8 GiB card.
                let gib_f16 = (e * 2) as f64 / (1024.0 * 1024.0 * 1024.0);
                assert!((gib_f16 - 1.84).abs() < 0.02, "got {gib_f16} GiB");

                // Counting ALL layers — the natural mistake for a hybrid model — overstates it 4x.
                let naive = s.n_layers * 2 * s.n_kv_heads * s.head_dim * 161_000;
                assert_eq!(naive / e, 4);
            }

            #[test]
            fn the_first_two_layers_are_dense_and_the_rest_are_routed() {
                let s = Shape::lfm2_5_8b_a1b();
                assert!(!crate::arch::moe::is_moe_layer(0, s.moe.n_dense_layers));
                assert!(!crate::arch::moe::is_moe_layer(1, s.moe.n_dense_layers));
                assert!(crate::arch::moe::is_moe_layer(2, s.moe.n_dense_layers));
                assert!(crate::arch::moe::is_moe_layer(23, s.moe.n_dense_layers));
            }

            #[test]
            fn only_four_of_thirty_two_experts_run_per_token() {
                let s = Shape::lfm2_5_8b_a1b();
                assert_eq!(s.moe.n_expert, 32);
                assert_eq!(s.moe.n_expert_used, 4);
                // That ratio is the "A1B" in the name: ~1/8 of the expert parameters per token.
                assert_eq!(s.moe.n_expert / s.moe.n_expert_used, 8);
            }

            #[test]
            fn gating_is_the_value_read_from_the_gguf() {
                assert_eq!(Shape::lfm2_5_8b_a1b().moe.gating, Gating::Sigmoid);
            }
        }
    }
}

/// `lfm3` — LiquidAI's LFM3 (tri-hybrid: gated short convolutions, sliding-window and global attention),
/// `crate::arch::lfm3::core::Lfm3`. Organised like `lfm2`; the source is `src/arch/lfm3.rs`.
pub mod lfm3;

#[allow(missing_docs)] // Documentation backlog: this module predates the crate-wide `missing_docs` lint. Scoped here, not crate-wide; document new public items as you add them.
pub mod nht {
    //! nht — merged module.
    //!
    //! Was 2 sibling files (nht.rs, nht_run.rs). They were one
    //! subsystem split across near-identical names, which is the shape nobody can hold in
    //! their head and the shape an agent picks the wrong member of. Each is now an inline
    //! submodule: `crate::arch::nht::<name>`, same items, same tests, one file.

    pub mod core {
        //! `nht` — a config-driven Mamba2 + MoE + Attention hybrid runner, lowered to the q20 carrier.
        //!
        //! No architecture is hardcoded. The model's own `config.json` is the spec: it is parsed at
        //! convert time into a [`Cfg`], stored in the seed header, and every dimension, layer type and
        //! loop bound in the forward reads from `cfg`. The engine runs whatever the config says — 30B
        //! Nemotron-H here, any other Mamba/MoE/Attention hybrid unchanged.
        //!
        //! The `.nht` seed is a fixed-order binary. Every big matrix carries a 1-byte mode: **dense
        //! layers** (embed, lm_head, attention, mamba in/out, shared experts, router) in **BF16**; **MoE
        //! routed experts** in **q2_0** (2.125 bits — they tolerate it and are the param bulk). Tiny
        //! params raw BF16.
        //!
        //! `load` memory-maps the file and **borrows** every tensor slice (zero copy) — the
        //! `streaming_law`: only pages the engine touches (the active experts per MoE layer) go
        //! resident, so RAM is flat and experts stream from disk.

        use crate::quant::q20::{q2_0_quantize_fit, QK_PRISM};
        use rayon::prelude::*;
        use std::borrow::Cow;
        use std::io::Write;

        // ── layer type tags (from config `layers_block_type`) ──────────────────────────────────────────
        pub const LTYPE_MAMBA: u8 = 0;
        pub const LTYPE_MOE: u8 = 1;
        pub const LTYPE_ATTN: u8 = 2;

        /// The full architecture, read from the model's `config.json` — the ONLY source of dims.
        #[derive(Clone, Debug)]
        pub struct Cfg {
            pub hidden: usize,
            pub vocab: usize,
            pub n_layers: usize,
            /// per-layer type, length `n_layers`
            pub layer_types: Vec<u8>,
            pub head_dim: usize,
            pub rope_theta: f32,
            pub eps: f32,
            // mamba2
            pub mamba_num_heads: usize,
            pub mamba_head_dim: usize,
            pub mamba_n_groups: usize,
            pub ssm_state: usize,
            pub conv_kernel: usize,
            // moe
            pub n_routed_experts: usize,
            pub n_experts_per_tok: usize,
            pub moe_intermediate: usize,
            pub moe_shared_intermediate: usize,
            pub n_shared_experts: usize,
            pub routed_scaling: f32,
            /// `config.time_step_min` — the FLOOR the reference clamps `softplus(dt)` up to
            /// (`modeling_nemotron_h.py:381` `time_step_limit = (config.time_step_min, inf)`, applied at
            /// `:272` `dt = torch.clamp(dt, min=dt_limit[0], ...)`). Omitting it was a silent 10.9%
            /// error at layer 0: 7 of 64 heads sit below the floor, their `y` scales with `dt`, and the
            /// group RMSNorm then amplifies a near-zero group by ~36x.
            pub time_step_min: f32,
            pub n_group: usize,
            pub topk_group: usize,
            // attention
            pub n_attn_heads: usize,
            pub n_kv_heads: usize,
        }

        impl Cfg {
            pub fn mamba_intermediate(&self) -> usize {
                self.mamba_num_heads * self.mamba_head_dim
            }
            pub fn mamba_conv_dim(&self) -> usize {
                self.mamba_intermediate() + 2 * self.mamba_n_groups * self.ssm_state
            }
            pub fn mamba_in_proj(&self) -> usize {
                self.mamba_intermediate() + self.mamba_conv_dim() + self.mamba_num_heads
            }
        }

        /// Block count for a row of `cols` (padded to a multiple of `QK_PRISM`).
        pub fn n_blocks(cols: usize) -> usize {
            (cols + QK_PRISM - 1) / QK_PRISM
        }

        /// Fixed magic header; the [`Cfg`] follows as a length-prefixed binary blob.
        #[repr(C)]
        #[derive(Clone, Copy, Debug)]
        pub struct NhtHeader {
            pub magic: [u8; 4],
            pub version: u32,
            pub cfg_len: u32,
        }

        impl NhtHeader {
            pub const SIZE: usize = std::mem::size_of::<NhtHeader>();
            pub fn new(cfg_len: u32) -> Self {
                Self {
                    magic: *b"NHT1",
                    // v4 adds `time_step_min` to the Cfg float block. A v3 seed parsed as v4 does not
                    // fail — it reads `layer_types` four bytes early and silently builds the wrong
                    // stack, so the version MUST be checked rather than merely written.
                    version: 5,
                    cfg_len,
                }
            }
        }

        /// Weight storage mode.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        #[repr(u8)]
        pub enum WMode {
            /// q2_0: 2.125 bits/weight, 128-weight blocks. Experts only (dense collapses to zero).
            Q2 = 0,
            /// BF16 raw: 2 bytes/weight, row-major. Dense layers.
            Bf16 = 1,
            /// q4_0: 4.25 bits/weight, 128-weight blocks, `[f16 d][f16 lo][64B codes]`, fitted by
            /// alternating least squares. The routed-expert carrier — q2_0 is ternary in practice
            /// (its 4th level is unreachable) and measured 51.2% off a bf16 recompute of the same
            /// experts under the same router.
            Q4 = 2,
        }

        impl WMode {
            /// Bytes per 128-weight block, or `None` for the unblocked BF16 form.
            #[must_use]
            pub fn block_bytes(self) -> Option<usize> {
                match self {
                    WMode::Q2 => Some(34),
                    WMode::Q4 => Some(crate::quant::q20::Q4_0_BLOCK_BYTES),
                    WMode::Bf16 => None,
                }
            }
        }

        /// A `rows × cols` weight matrix, row-major.
        ///
        /// Q2 mode: row `r` occupies `n_blocks(cols) * 34` bytes at `r * stride`, block `b` is
        /// `[f16 d][32B codes]` over 128 weights (padded past `cols`). BF16: `cols * 2` bytes per row.
        /// Storage is a [`Cow`]: convert owns, load borrows from the mmap (only touched pages resident).
        pub struct Q2Mat<'a> {
            pub rows: usize,
            pub cols: usize,
            pub stride: usize,
            pub mode: WMode,
            pub data: Cow<'a, [u8]>,
        }

        impl<'a> Q2Mat<'a> {
            pub fn from_f32(w: &[f32], rows: usize, cols: usize) -> Self {
                Self::from_f32_mode(w, rows, cols, WMode::Q2)
            }
            pub fn from_f32_par(w: &[f32], rows: usize, cols: usize) -> Self {
                Self::from_f32_par_mode(w, rows, cols, WMode::Q2)
            }
            pub fn from_f32_bf16(w: &[f32], rows: usize, cols: usize) -> Self {
                let stride = cols * 2;
                let mut data = Vec::with_capacity(rows * stride);
                for v in w {
                    let u = (v.to_bits() >> 16) as u16;
                    data.extend_from_slice(&u.to_le_bytes());
                }
                Self {
                    rows,
                    cols,
                    stride,
                    mode: WMode::Bf16,
                    data: Cow::Owned(data),
                }
            }
            pub fn from_f32_mode(w: &[f32], rows: usize, cols: usize, mode: WMode) -> Self {
                if mode == WMode::Bf16 {
                    return Self::from_f32_bf16(w, rows, cols);
                }
                let blocks = n_blocks(cols);
                let stride = blocks * mode.block_bytes().expect("blocked mode");
                let mut data = vec![0u8; rows * stride];
                for r in 0..rows {
                    let row = &w[r * cols..(r + 1) * cols];
                    let mut padded = vec![0.0f32; blocks * QK_PRISM];
                    padded[..cols].copy_from_slice(row);
                    let packed = if mode == WMode::Q4 {
                        crate::quant::q20::q4_0_quantize(&padded)
                    } else {
                        q2_0_quantize_fit(&padded)
                    };
                    data[r * stride..(r + 1) * stride].copy_from_slice(&packed);
                }
                Self {
                    rows,
                    cols,
                    stride,
                    mode,
                    data: Cow::Owned(data),
                }
            }
            pub fn from_f32_par_mode(w: &[f32], rows: usize, cols: usize, mode: WMode) -> Self {
                if mode == WMode::Bf16 {
                    return Self::from_f32_bf16(w, rows, cols);
                }
                let blocks = n_blocks(cols);
                let stride = blocks * mode.block_bytes().expect("blocked mode");
                let mut data = vec![0u8; rows * stride];
                data.par_chunks_mut(stride)
                    .enumerate()
                    .for_each(|(r, out)| {
                        let row = &w[r * cols..(r + 1) * cols];
                        let mut padded = vec![0.0f32; blocks * QK_PRISM];
                        padded[..cols].copy_from_slice(row);
                        let packed = if mode == WMode::Q4 {
                            crate::quant::q20::q4_0_quantize(&padded)
                        } else {
                            q2_0_quantize_fit(&padded)
                        };
                        out.copy_from_slice(&packed);
                    });
                Self {
                    rows,
                    cols,
                    stride,
                    mode,
                    data: Cow::Owned(data),
                }
            }
            #[inline]
            pub fn bytes(&self) -> &[u8] {
                &self.data
            }
            pub fn row(&self, r: usize, out: &mut [f32]) {
                q2_0_dequant(self, r, out);
            }
            pub fn byte_len(&self) -> usize {
                self.data.len()
            }
        }

        /// Raw BF16 vector (small precision params).
        pub struct Bf16Vec<'a> {
            pub n: usize,
            pub data: Cow<'a, [u8]>,
        }

        impl<'a> Bf16Vec<'a> {
            pub fn from_f32(x: &[f32]) -> Self {
                let mut data = Vec::with_capacity(x.len() * 2);
                for &v in x {
                    let u = (v.to_bits() >> 16) as u16;
                    data.extend_from_slice(&u.to_le_bytes());
                }
                Self {
                    n: x.len(),
                    data: Cow::Owned(data),
                }
            }
            pub fn get(&self, i: usize) -> f32 {
                let u = u16::from_le_bytes([self.data[2 * i], self.data[2 * i + 1]]);
                f32::from_bits((u as u32) << 16)
            }
        }

        /// The full model: config + borrowed weights.
        pub struct NhtModel<'a> {
            pub cfg: Cfg,
            pub embed: Q2Mat<'a>,
            pub norm_f: Bf16Vec<'a>,
            pub lm_head: Q2Mat<'a>,
            pub layers: Vec<Layer<'a>>,
        }

        pub struct Layer<'a> {
            pub kind: u8,
            pub norm: Bf16Vec<'a>,
            pub mamba: Option<MambaLayer<'a>>,
            pub moe: Option<MoeLayer<'a>>,
            pub attn: Option<AttnLayer<'a>>,
        }

        pub struct MambaLayer<'a> {
            pub in_proj: Q2Mat<'a>,
            pub conv1d_w: Q2Mat<'a>,
            pub conv1d_b: Bf16Vec<'a>,
            pub out_proj: Q2Mat<'a>,
            pub norm: Bf16Vec<'a>,
            pub a_log: Bf16Vec<'a>,
            pub d: Bf16Vec<'a>,
            pub dt_bias: Bf16Vec<'a>,
        }

        pub struct MoeLayer<'a> {
            pub gate: Q2Mat<'a>,
            pub corr_bias: Bf16Vec<'a>,
            pub shared_up: Q2Mat<'a>,
            pub shared_down: Q2Mat<'a>,
            pub experts_up: Vec<Q2Mat<'a>>,
            pub experts_down: Vec<Q2Mat<'a>>,
        }

        pub struct AttnLayer<'a> {
            pub q_proj: Q2Mat<'a>,
            pub k_proj: Q2Mat<'a>,
            pub v_proj: Q2Mat<'a>,
            pub o_proj: Q2Mat<'a>,
        }

        // ─────────────────────────────────────────────────────────────────────────────────────────────
        // Cfg serialization (stored in the seed header; the config is the spec, not the code)
        // ─────────────────────────────────────────────────────────────────────────────────────────────

        /// Parse a HF `config.json` into a [`Cfg`]. Uses wirefold's own JSON surface (the substrate,
        /// not a hand parser).
        pub fn cfg_from_config_json(raw: &str) -> Option<Cfg> {
            use wirefold::codec::syntax::{Atom, SyntaxTerm};
            let t = wirefold::codec::parse_surface(wirefold::codec::Surface::Json, raw).ok()?;
            let obj = match t {
                SyntaxTerm::Bu(o) => o,
                _ => return None,
            };
            let get_u = |k: &str| -> Option<usize> {
                obj.iter()
                    .find(|(key, _)| key == k)
                    .and_then(|(_, v)| match v {
                        SyntaxTerm::B(Atom::Num(n)) => n.parse().ok(),
                        _ => None,
                    })
            };
            let get_f = |k: &str| -> Option<f32> {
                obj.iter()
                    .find(|(key, _)| key == k)
                    .and_then(|(_, v)| match v {
                        SyntaxTerm::B(Atom::Num(n)) => n.parse().ok(),
                        _ => None,
                    })
            };
            let _get_str = |k: &str| -> Option<String> {
                obj.iter()
                    .find(|(key, _)| key == k)
                    .and_then(|(_, v)| match v {
                        SyntaxTerm::B(Atom::Str(s)) => Some(s.clone()),
                        _ => None,
                    })
            };
            let get_lts = |k: &str| -> Option<Vec<u8>> {
                obj.iter()
                    .find(|(key, _)| key == k)
                    .and_then(|(_, v)| match v {
                        // An UNRECOGNISED layer name must fail the whole parse, never be skipped. The
                        // previous `filter_map` dropped it, which SHORTENS the vector and shifts every
                        // later layer onto the wrong type — a model that loads, runs, and emits
                        // well-formed logits for the wrong architecture. `mlp`/`dense` entries (present
                        // in other Nemotron-H variants) hit exactly this. Fail loudly instead.
                        SyntaxTerm::Fourth(arr) => arr
                            .iter()
                            .map(|v| match v {
                                SyntaxTerm::B(Atom::Str(s)) => match s.as_str() {
                                    "mamba" | "linear_attention" => Some(LTYPE_MAMBA),
                                    "moe" => Some(LTYPE_MOE),
                                    "attention" | "full_attention" => Some(LTYPE_ATTN),
                                    _ => None,
                                },
                                _ => None,
                            })
                            .collect::<Option<Vec<u8>>>(),
                        _ => None,
                    })
            };

            let hidden = get_u("hidden_size")?;
            let vocab = get_u("vocab_size")?;
            let n_layers = get_u("num_hidden_layers")?;
            let layer_types = get_lts("layers_block_type")?;
            let head_dim =
                get_u("head_dim").unwrap_or(hidden / get_u("num_attention_heads").unwrap_or(32));
            let n_attn_heads = get_u("num_attention_heads").unwrap_or(32);
            let n_kv_heads = get_u("num_key_value_heads").unwrap_or(n_attn_heads);
            Some(Cfg {
                hidden,
                vocab,
                n_layers,
                layer_types,
                head_dim,
                rope_theta: get_f("rope_theta").unwrap_or(10000.0),
                eps: get_f("layer_norm_epsilon").unwrap_or(1e-5),
                mamba_num_heads: get_u("mamba_num_heads").unwrap_or(0),
                mamba_head_dim: get_u("mamba_head_dim").unwrap_or(0),
                mamba_n_groups: get_u("n_groups").unwrap_or(1),
                ssm_state: get_u("ssm_state_size").unwrap_or(0),
                conv_kernel: get_u("conv_kernel").unwrap_or(0),
                n_routed_experts: get_u("n_routed_experts").unwrap_or(0),
                n_experts_per_tok: get_u("num_experts_per_tok").unwrap_or(0),
                moe_intermediate: get_u("moe_intermediate_size").unwrap_or(0),
                moe_shared_intermediate: get_u("moe_shared_expert_intermediate_size").unwrap_or(0),
                n_shared_experts: get_u("n_shared_experts").unwrap_or(1),
                routed_scaling: get_f("routed_scaling_factor").unwrap_or(1.0),
                time_step_min: get_f("time_step_min").unwrap_or(0.0),
                n_group: get_u("n_group").unwrap_or(1),
                topk_group: get_u("topk_group").unwrap_or(1),
                n_attn_heads,
                n_kv_heads,
            })
        }

        impl Cfg {
            /// Binary serialization (length-prefixed in the seed header).
            pub fn to_bytes(&self) -> Vec<u8> {
                let mut b = Vec::new();
                for v in [
                    self.hidden,
                    self.vocab,
                    self.n_layers,
                    self.head_dim,
                    self.mamba_num_heads,
                    self.mamba_head_dim,
                    self.mamba_n_groups,
                    self.ssm_state,
                    self.conv_kernel,
                    self.n_routed_experts,
                    self.n_experts_per_tok,
                    self.moe_intermediate,
                    self.moe_shared_intermediate,
                    self.n_shared_experts,
                    self.n_group,
                    self.topk_group,
                    self.n_attn_heads,
                    self.n_kv_heads,
                ] {
                    b.extend_from_slice(&(v as u64).to_le_bytes());
                }
                b.extend_from_slice(&self.rope_theta.to_le_bytes());
                b.extend_from_slice(&self.eps.to_le_bytes());
                b.extend_from_slice(&self.routed_scaling.to_le_bytes());
                b.extend_from_slice(&self.time_step_min.to_le_bytes());
                b.extend_from_slice(&(self.layer_types.len() as u32).to_le_bytes());
                for &lt in &self.layer_types {
                    b.push(lt);
                }
                b
            }

            pub fn from_bytes(b: &[u8]) -> Option<Cfg> {
                let u = |i: usize| -> Option<usize> {
                    u64::from_le_bytes(b.get(i * 8..i * 8 + 8)?.try_into().ok()?)
                        .try_into()
                        .ok()
                };
                let n_u = 18;
                let n_f = 4;
                let f_off = n_u * 8;
                let f = |i: usize| -> Option<f32> {
                    Some(f32::from_le_bytes(
                        b.get(f_off + i * 4..f_off + i * 4 + 4)?.try_into().ok()?,
                    ))
                };
                let lt_off = f_off + n_f * 4;
                let lt_len =
                    u32::from_le_bytes(b.get(lt_off..lt_off + 4)?.try_into().ok()?) as usize;
                let mut layer_types = Vec::with_capacity(lt_len);
                for i in 0..lt_len {
                    layer_types.push(*b.get(lt_off + 4 + i)?);
                }
                Some(Cfg {
                    hidden: u(0)?,
                    vocab: u(1)?,
                    n_layers: u(2)?,
                    head_dim: u(3)?,
                    mamba_num_heads: u(4)?,
                    mamba_head_dim: u(5)?,
                    mamba_n_groups: u(6)?,
                    ssm_state: u(7)?,
                    conv_kernel: u(8)?,
                    n_routed_experts: u(9)?,
                    n_experts_per_tok: u(10)?,
                    moe_intermediate: u(11)?,
                    moe_shared_intermediate: u(12)?,
                    n_shared_experts: u(13)?,
                    n_group: u(14)?,
                    topk_group: u(15)?,
                    n_attn_heads: u(16)?,
                    n_kv_heads: u(17)?,
                    rope_theta: f(0)?,
                    eps: f(1)?,
                    routed_scaling: f(2)?,
                    time_step_min: f(3)?,
                    layer_types,
                })
            }
        }

        // ─────────────────────────────────────────────────────────────────────────────────────────────
        // The lift: safetensors Checkpoint → .nht
        // ─────────────────────────────────────────────────────────────────────────────────────────────

        /// Write the `.nht` seed from an opened `Checkpoint` and `config.json`.
        /// Dense layers BF16; MoE routed experts q2_0. Each matrix prefixed by a 1-byte mode.
        pub fn convert(
            ckpt: &crate::data::safetensors::Checkpoint,
            config_json: &str,
            w: &mut dyn Write,
            progress: bool,
        ) -> std::io::Result<u64> {
            let cfg = cfg_from_config_json(config_json).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "bad config.json")
            })?;
            let cfg_bytes = cfg.to_bytes();
            let header = NhtHeader::new(cfg_bytes.len() as u32);
            let mut written = 0u64;
            let mut hb = Vec::with_capacity(NhtHeader::SIZE);
            hb.extend_from_slice(&header.magic);
            hb.extend_from_slice(&header.version.to_le_bytes());
            hb.extend_from_slice(&header.cfg_len.to_le_bytes());
            w.write_all(&hb)?;
            written += hb.len() as u64;
            w.write_all(&cfg_bytes)?;
            written += cfg_bytes.len() as u64;

            macro_rules! tensor {
                ($name:expr) => {
                    ckpt.tensor($name)
                        .map_err(|e| {
                            std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{e}"))
                        })?
                        .values
                };
            }
            macro_rules! dense {
                ($name:expr, $rows:expr, $cols:expr) => {{
                    let m = Q2Mat::from_f32_bf16(&tensor!($name), $rows, $cols);
                    w.write_all(&[WMode::Bf16 as u8])?;
                    w.write_all(&m.data)?;
                    written += 1 + m.data.len() as u64;
                }};
            }
            // The routed-expert carrier. q2_0 is what this converter shipped with and it is TERNARY
            // in practice — `d` is the block absmax so the 4th code is unreachable — measured 51.2%
            // relative against a bf16 recompute of the same experts under the same router, which is
            // what makes the served model incoherent. Q4 (4.25 bits, LSQ-fitted affine) is the
            // default; `NHT_EXPERT_CARRIER=q2` restores the old behaviour so the two are comparable
            // on one command.
            let expert_mode = match std::env::var("NHT_EXPERT_CARRIER").as_deref() {
                Ok("q2") => WMode::Q2,
                Ok("bf16") => WMode::Bf16,
                _ => WMode::Q4,
            };
            macro_rules! q2m {
                ($name:expr, $rows:expr, $cols:expr) => {{
                    let m = Q2Mat::from_f32_par_mode(&tensor!($name), $rows, $cols, expert_mode);
                    w.write_all(&[expert_mode as u8])?;
                    w.write_all(&m.data)?;
                    written += 1 + m.data.len() as u64;
                }};
            }
            macro_rules! bf {
                ($name:expr) => {{
                    let v = Bf16Vec::from_f32(&tensor!($name));
                    w.write_all(&v.data)?;
                    written += v.data.len() as u64;
                }};
            }

            let h = cfg.hidden;
            dense!("backbone.embeddings.weight", cfg.vocab, h);
            if progress {
                eprintln!("embed done");
            }
            bf!("backbone.norm_f.weight");
            dense!("lm_head.weight", cfg.vocab, h);
            if progress {
                eprintln!("lm_head done");
            }

            for li in 0..cfg.n_layers {
                let prefix = format!("backbone.layers.{li}.");
                bf!(&format!("{prefix}norm.weight"));

                match cfg.layer_types[li] {
                    LTYPE_MAMBA => {
                        let m = prefix.clone() + "mixer.";
                        dense!(&format!("{m}in_proj.weight"), cfg.mamba_in_proj(), h);
                        dense!(
                            &format!("{m}conv1d.weight"),
                            cfg.mamba_conv_dim(),
                            cfg.conv_kernel
                        );
                        bf!(&format!("{m}conv1d.bias"));
                        dense!(&format!("{m}out_proj.weight"), h, cfg.mamba_intermediate());
                        bf!(&format!("{m}norm.weight"));
                        bf!(&format!("{m}A_log"));
                        bf!(&format!("{m}D"));
                        bf!(&format!("{m}dt_bias"));
                    }
                    LTYPE_MOE => {
                        let m = prefix.clone() + "mixer.";
                        dense!(&format!("{m}gate.weight"), cfg.n_routed_experts, h);
                        bf!(&format!("{m}gate.e_score_correction_bias"));
                        dense!(
                            &format!("{m}shared_experts.up_proj.weight"),
                            cfg.moe_shared_intermediate,
                            h
                        );
                        dense!(
                            &format!("{m}shared_experts.down_proj.weight"),
                            h,
                            cfg.moe_shared_intermediate
                        );
                        for e in 0..cfg.n_routed_experts {
                            q2m!(
                                &format!("{m}experts.{e}.up_proj.weight"),
                                cfg.moe_intermediate,
                                h
                            );
                            q2m!(
                                &format!("{m}experts.{e}.down_proj.weight"),
                                h,
                                cfg.moe_intermediate
                            );
                        }
                    }
                    LTYPE_ATTN => {
                        let m = prefix.clone() + "mixer.";
                        dense!(
                            &format!("{m}q_proj.weight"),
                            cfg.n_attn_heads * cfg.head_dim,
                            h
                        );
                        dense!(
                            &format!("{m}k_proj.weight"),
                            cfg.n_kv_heads * cfg.head_dim,
                            h
                        );
                        dense!(
                            &format!("{m}v_proj.weight"),
                            cfg.n_kv_heads * cfg.head_dim,
                            h
                        );
                        dense!(
                            &format!("{m}o_proj.weight"),
                            h,
                            cfg.n_attn_heads * cfg.head_dim
                        );
                    }
                    _ => unreachable!(),
                }
                if progress && (li == 0 || li % 8 == 7 || li == cfg.n_layers - 1) {
                    eprintln!("layer {li} done · total {:.1} MB", written as f64 / 1e6);
                }
            }
            Ok(written)
        }

        // ─────────────────────────────────────────────────────────────────────────────────────────────
        // Loader: mmap + borrow (flat RAM, disk-streamed); the header carries the Cfg
        // ─────────────────────────────────────────────────────────────────────────────────────────────

        /// Read the `.nht` file, borrowing from the mmap (flat RAM, disk-streamed experts).
        /// The mmap outlives the returned model for the process lifetime (one model per server); the
        /// kernel pages in only the touched weight pages (`streaming_law`).
        pub fn load(path: &str) -> std::io::Result<NhtModel<'static>> {
            use std::os::unix::io::AsRawFd;
            let f = std::fs::File::open(path)?;
            let len = f.metadata()?.len() as usize;
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    f.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(std::io::Error::last_os_error());
            }
            // intentional process-scope leak: the mapping lives as long as the server does.
            let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
            Ok(load_from_bytes(bytes))
        }

        /// Parse `bytes` into a [`NhtModel`], borrowing every tensor slice (no copies). The header holds
        /// the [`Cfg`]; every dimension the forward uses comes from it.
        pub fn load_from_bytes(bytes: &[u8]) -> NhtModel<'_> {
            let header = unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const NhtHeader) };
            assert_eq!(&header.magic, b"NHT1");
            assert_eq!(
                header.version, 5,
                "seed is .nht v{} but this build reads v5 (v5 added WMode::Q4 experts); \
             re-run nht_convert — an older seed misparses silently rather than failing",
                header.version
            );
            let mut pos = NhtHeader::SIZE;
            let cfg_bytes = &bytes[pos..pos + header.cfg_len as usize];
            pos += header.cfg_len as usize;
            let cfg = Cfg::from_bytes(cfg_bytes).expect("cfg in seed header");

            macro_rules! mat {
            ($rows:expr, $cols:expr) => {{
                let mode = match bytes[pos] {
                    0 => WMode::Q2,
                    1 => WMode::Bf16,
                    2 => WMode::Q4,
                    other => panic!("unknown weight mode {other} at pos {pos}"),
                };
                pos += 1;
                // One source for the block width — `WMode::block_bytes`. The previous literal
                // `34` here and in the packer were two copies of one fact, which is why adding a
                // carrier had to touch both.
                let (stride, size) = match mode.block_bytes() {
                    Some(bb) => (n_blocks($cols) * bb, $rows * n_blocks($cols) * bb),
                    None => ($cols * 2, $rows * $cols * 2),
                };
                let data = Cow::Borrowed(&bytes[pos..pos + size]);
                pos += size;
                Q2Mat {
                    rows: $rows,
                    cols: $cols,
                    stride,
                    mode,
                    data,
                }
            }};
        }
            macro_rules! bf {
                ($n:expr) => {{
                    let data = Cow::Borrowed(&bytes[pos..pos + $n * 2]);
                    pos += $n * 2;
                    Bf16Vec { n: $n, data }
                }};
            }

            let h = cfg.hidden;
            let embed = mat!(cfg.vocab, h);
            let norm_f = bf!(h);
            let lm_head = mat!(cfg.vocab, h);

            let mut layers = Vec::with_capacity(cfg.n_layers);
            for li in 0..cfg.n_layers {
                let norm = bf!(h);
                let (mamba, moe, attn) = match cfg.layer_types[li] {
                    LTYPE_MAMBA => {
                        let in_proj = mat!(cfg.mamba_in_proj(), h);
                        let conv1d_w = mat!(cfg.mamba_conv_dim(), cfg.conv_kernel);
                        let conv1d_b = bf!(cfg.mamba_conv_dim());
                        let out_proj = mat!(h, cfg.mamba_intermediate());
                        let mn = bf!(cfg.mamba_intermediate());
                        let a_log = bf!(cfg.mamba_num_heads);
                        let d = bf!(cfg.mamba_num_heads);
                        let dt_bias = bf!(cfg.mamba_num_heads);
                        (
                            Some(MambaLayer {
                                in_proj,
                                conv1d_w,
                                conv1d_b,
                                out_proj,
                                norm: mn,
                                a_log,
                                d,
                                dt_bias,
                            }),
                            None,
                            None,
                        )
                    }
                    LTYPE_MOE => {
                        let gate = mat!(cfg.n_routed_experts, h);
                        let corr_bias = bf!(cfg.n_routed_experts);
                        let shared_up = mat!(cfg.moe_shared_intermediate, h);
                        let shared_down = mat!(h, cfg.moe_shared_intermediate);
                        let mut experts_up = Vec::with_capacity(cfg.n_routed_experts);
                        let mut experts_down = Vec::with_capacity(cfg.n_routed_experts);
                        for _ in 0..cfg.n_routed_experts {
                            experts_up.push(mat!(cfg.moe_intermediate, h));
                            experts_down.push(mat!(h, cfg.moe_intermediate));
                        }
                        (
                            None,
                            Some(MoeLayer {
                                gate,
                                corr_bias,
                                shared_up,
                                shared_down,
                                experts_up,
                                experts_down,
                            }),
                            None,
                        )
                    }
                    _ => {
                        let q = mat!(cfg.n_attn_heads * cfg.head_dim, h);
                        let k = mat!(cfg.n_kv_heads * cfg.head_dim, h);
                        let v = mat!(cfg.n_kv_heads * cfg.head_dim, h);
                        let o = mat!(h, cfg.n_attn_heads * cfg.head_dim);
                        (
                            None,
                            None,
                            Some(AttnLayer {
                                q_proj: q,
                                k_proj: k,
                                v_proj: v,
                                o_proj: o,
                            }),
                        )
                    }
                };
                layers.push(Layer {
                    kind: cfg.layer_types[li],
                    norm,
                    mamba,
                    moe,
                    attn,
                });
            }

            NhtModel {
                cfg,
                embed,
                norm_f,
                lm_head,
                layers,
            }
        }

        /// IEEE binary16 → f32.
        pub fn f16_to_f32(h: u16) -> f32 {
            let sign = ((h >> 15) as u32) << 31;
            let exp = ((h >> 10) & 0x1f) as u32;
            let man = (h & 0x3ff) as u32;
            if exp == 0 {
                if man == 0 {
                    return f32::from_bits(sign);
                }
                let mut m = man;
                let mut e = 1u32;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3ff;
                return f32::from_bits(sign | ((127 - 15 + e) << 23) | (m << 13));
            }
            if exp == 0x1f {
                return if man == 0 {
                    f32::from_bits(sign | 0x7f80_0000)
                } else {
                    f32::from_bits(sign | 0x7fc0_0000 | (man << 13))
                };
            }
            f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
        }

        /// Dequantize row `r` of a weight matrix into `out[0..cols]`. Dispatches on storage mode.
        pub fn q2_0_dequant(w: &Q2Mat, r: usize, out: &mut [f32]) {
            let off = r * w.stride;
            let data = w.bytes();
            match w.mode {
                WMode::Bf16 => {
                    for c in 0..w.cols {
                        let i = off + c * 2;
                        let u = u16::from_le_bytes([data[i], data[i + 1]]);
                        out[c] = f32::from_bits((u as u32) << 16);
                    }
                }
                WMode::Q4 => {
                    const BB: usize = crate::quant::q20::Q4_0_BLOCK_BYTES;
                    for b in 0..n_blocks(w.cols) {
                        let blk = &data[off + b * BB..off + (b + 1) * BB];
                        let mut tmp = [0f32; QK_PRISM];
                        crate::quant::q20::q4_0_dequantize(blk, &mut tmp);
                        let n = (QK_PRISM * (b + 1)).min(w.cols) - QK_PRISM * b;
                        out[QK_PRISM * b..QK_PRISM * b + n].copy_from_slice(&tmp[..n]);
                    }
                }
                WMode::Q2 => {
                    for b in 0..n_blocks(w.cols) {
                        let blk = &data[off + b * 34..off + (b + 1) * 34];
                        let mut tmp = [0f32; QK_PRISM];
                        crate::quant::q20::q2_0_dequantize(blk, &mut tmp);
                        let n = (QK_PRISM * (b + 1)).min(w.cols) - QK_PRISM * b;
                        out[QK_PRISM * b..QK_PRISM * b + n].copy_from_slice(&tmp[..n]);
                    }
                }
            }
        }
    }

    pub mod run {
        //! `nht_run` — the Nemotron-H hybrid forward, in the house `Op`-enum shape (`lfm2`/`gemma3`
        //! precedent): the model is a `Vec<Layer>`, each `Layer` carries an `Op` variant (Mamba / MoE /
        //! Attention) and its projections; the forward dispatches on the op. Config-driven: every
        //! dimension comes from `model.cfg` (parsed from `config.json`, stored in the seed header).
        //!
        //! The one shared primitive is the streaming GEMV ([`Linear::apply`] / the crate's `gemv_q`):
        //! weights are q2_0/BF16 `Cow`-borrowed from the mmap, dequantized per-row on the read — flat
        //! RAM, disk-streamed experts (`streaming_law`).

        use crate::arch::nht::core::{q2_0_dequant, Bf16Vec, Cfg, Q2Mat, WMode};
        use rayon::prelude::*;

        const QK: usize = crate::quant::q20::QK_PRISM;
        const Q2BLK: usize = 34;

        pub use crate::arch::nht::core::{AttnLayer, MambaLayer, MoeLayer, NhtModel};

        /// GEMV `y[m] = W[m,:]·x` for a q2_0/BF16 matrix. Parallel over rows when large.
        ///
        /// The q2_0 path is the **chart fold, not dequant**: each 128-weight block carries one f16 `d`
        /// and 2-bit codes `q ∈ {0,1,2,3}` meaning `w = d·(q−1) ∈ {−d,0,+d,+2d}`. The dot accumulates
        /// `Σ (q−1)·x` and scales by `d` ONCE per block (`Carrier::Q2` — `fold_in_the_seed_chart`,
        /// "nothing dequantizes"). BF16 loads directly.
        /// One row's dot against `x`, for any [`WMode`] — the single place a carrier's block layout
        /// is read. `gemv_q` had this body twice (parallel and serial), so every new carrier meant two
        /// identical edits; the compiler caught the third only because the match is exhaustive.
        #[inline(always)]
        fn row_dot(w: &Q2Mat, off: usize, x: &[f32], cols: usize, blocks: usize) -> f32 {
            let bytes = w.bytes();
            let mut acc = 0.0f32;
            for b in 0..blocks {
                let n = (QK * (b + 1)).min(cols) - QK * b;
                match w.mode {
                    WMode::Bf16 => {
                        let mut s = 0.0f32;
                        for i in 0..n {
                            let j = off + (QK * b + i) * 2;
                            let u = u16::from_le_bytes([bytes[j], bytes[j + 1]]);
                            s += f32::from_bits((u as u32) << 16) * x[QK * b + i];
                        }
                        acc += s;
                    }
                    WMode::Q2 => {
                        // chart fold: d·Σ (q−1)·x, codes stay integers until the per-block scale
                        let blk = &bytes[off + b * Q2BLK..off + (b + 1) * Q2BLK];
                        let d = crate::arch::nht::core::f16_to_f32(u16::from_le_bytes([
                            blk[0], blk[1],
                        ]));
                        let mut s = 0.0f32;
                        for i in 0..n {
                            let q = ((blk[2 + i / 4] >> (2 * (i % 4))) & 3) as i32;
                            s += (q - 1) as f32 * x[QK * b + i];
                        }
                        acc += d * s;
                    }
                    WMode::Q4 => {
                        // the affine chart folds the same way, with the offset as its own accumulator:
                        // Σ (d·q + lo)·x = d·Σ q·x + lo·Σ x — still one scale multiply per block.
                        const BB: usize = crate::quant::q20::Q4_0_BLOCK_BYTES;
                        let blk = &bytes[off + b * BB..off + (b + 1) * BB];
                        let d = crate::arch::nht::core::f16_to_f32(u16::from_le_bytes([
                            blk[0], blk[1],
                        ]));
                        let lo = crate::arch::nht::core::f16_to_f32(u16::from_le_bytes([
                            blk[2], blk[3],
                        ]));
                        let (mut s, mut sx) = (0.0f32, 0.0f32);
                        for i in 0..n {
                            let q = ((blk[4 + i / 2] >> (4 * (i % 2))) & 0xF) as f32;
                            let xv = x[QK * b + i];
                            s += q * xv;
                            sx += xv;
                        }
                        acc += d * s + lo * sx;
                    }
                }
            }
            acc
        }

        /// GEMV `y[m] = W[m,:]·x` for a q2_0/q4_0/BF16 matrix. Parallel over rows when large.
        ///
        /// The quantized paths are the **chart fold, not dequant**: the codes stay integers and the
        /// per-block scale is applied ONCE (`Carrier::Q2` — `fold_in_the_seed_chart`, "nothing
        /// dequantizes"). BF16 loads directly.
        pub fn gemv_q(w: &Q2Mat, x: &[f32], y: &mut [f32]) {
            debug_assert_eq!(w.rows, y.len());
            debug_assert!(x.len() >= w.cols);
            let cols = w.cols;
            let blocks = crate::arch::nht::core::n_blocks(cols);
            if w.rows >= 2048 {
                y.par_chunks_mut(1).enumerate().for_each(|(r, yc)| {
                    yc[0] = row_dot(w, r * w.stride, x, cols, blocks);
                });
                return;
            }
            for r in 0..w.rows {
                y[r] = row_dot(w, r * w.stride, x, cols, blocks);
            }
        }

        /// RMSNorm, `x / sqrt(mean(x²)+eps) * w`.
        pub fn rmsnorm(x: &[f32], w: &Bf16Vec, out: &mut [f32], n: usize, eps: f32) {
            let mut ss = 0f64;
            for &v in &x[..n] {
                ss += (v as f64) * (v as f64);
            }
            let inv = 1.0 / (ss / n as f64 + eps as f64).sqrt();
            for i in 0..n {
                out[i] = x[i] as f32 * inv as f32 * w.get(i);
            }
        }

        use super::super::prims::silu;

        fn softplus(x: f32) -> f32 {
            if x > 20.0 {
                x
            } else {
                (1.0 + x.exp()).ln()
            }
        }

        fn relu2(x: f32) -> f32 {
            let r = if x > 0.0 { x } else { 0.0 };
            r * r
        }

        /// RoPE.
        pub fn rope(v: &mut [f32], pos: usize, head_dim: usize, theta: f32) {
            for i in (0..head_dim).step_by(2) {
                let ang = pos as f32 / theta.powf(i as f32 / head_dim as f32);
                let (c, s) = (ang.cos(), ang.sin());
                let (a, b) = (v[i], v[i + 1]);
                v[i] = a * c - b * s;
                v[i + 1] = a * s + b * c;
            }
        }

        /// Per-layer Mamba2 state (decode).
        pub struct MambaState {
            /// conv ring buffer: [conv_dim][k-1] past samples (idx 0 = most recent past)
            pub conv: Vec<Vec<f32>>,
            /// ssm state [num_heads][head_dim][ssm_state] f32
            pub state: Vec<f32>,
            pub n_tokens: usize,
        }

        impl MambaState {
            pub fn new(cfg: &Cfg) -> Self {
                let conv_dim = cfg.mamba_conv_dim();
                Self {
                    conv: vec![vec![0.0f32; cfg.conv_kernel - 1]; conv_dim],
                    state: vec![0.0f32; cfg.mamba_num_heads * cfg.mamba_head_dim * cfg.ssm_state],
                    n_tokens: 0,
                }
            }
        }

        /// Mamba2 block forward at seq_len=1 (decode step).
        pub fn mamba_block(
            cfg: &Cfg,
            m: &MambaLayer,
            st: &mut MambaState,
            x: &[f32],
            out: &mut [f32],
        ) {
            // Stage dumps for `scripts/nht-parity.py` — the FIRST mamba block only (layer 0 at
            // position 0), so a whole-model run costs one write per stage and the serving path pays
            // an env lookup. Whole-layer dumps localise to a layer; these localise INSIDE it.
            let dump: Option<String> = std::env::var("NHT_DUMP_MAMBA").ok().filter(|_| {
                static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0
            });
            let stage = |name: &str, v: &[f32]| {
                if let Some(d) = &dump {
                    let mut b: Vec<u8> = Vec::with_capacity(v.len() * 4);
                    for f in v {
                        b.extend_from_slice(&f.to_le_bytes());
                    }
                    std::fs::write(format!("{d}/{name}.bin"), b).ok();
                }
            };
            let (mi, conv_dim, nh, hd, ng, ss, k) = (
                cfg.mamba_intermediate(),
                cfg.mamba_conv_dim(),
                cfg.mamba_num_heads,
                cfg.mamba_head_dim,
                cfg.mamba_n_groups,
                cfg.ssm_state,
                cfg.conv_kernel,
            );
            let mut proj = vec![0f32; cfg.mamba_in_proj()];
            gemv_q(&m.in_proj, x, &mut proj);

            stage("x", x);
            stage("proj", &proj);
            let gate = &proj[0..mi];
            let bc = &proj[mi..mi + conv_dim];
            let dt = &proj[mi + conv_dim..];

            // causal depthwise conv1d (k, groups=conv_dim), padding=k-1, then silu.
            let mut conv_out = vec![0f32; conv_dim];
            let mut rowbuf = vec![0f32; QK];
            for c in 0..conv_dim {
                q2_0_dequant(&m.conv1d_w, c, &mut rowbuf);
                let mut s = m.conv1d_b.get(c);
                for i in 0..k {
                    if i == k - 1 {
                        s += rowbuf[i] * bc[c];
                    } else {
                        s += rowbuf[i] * st.conv[c][k - 2 - i];
                    }
                }
                conv_out[c] = silu(s);
                for j in (1..k - 1).rev() {
                    st.conv[c][j] = st.conv[c][j - 1];
                }
                if k > 1 {
                    st.conv[c][0] = bc[c];
                }
            }

            stage("conv", &conv_out);
            let h_ssm = &conv_out[0..mi];
            let b = &conv_out[mi..mi + ng * ss];
            let c = &conv_out[mi + ng * ss..mi + 2 * ng * ss];

            let mut hd_out = vec![0f32; mi];
            let hpr_g = nh / ng;
            for head in 0..nh {
                // The reference clamps softplus(dt) UP to `time_step_min` before discretising
                // (`modeling_nemotron_h.py:272`). Without it the heads whose dt falls under the floor
                // emit a y that is too small by exactly `dt_floor/dt`, and the group RMSNorm downstream
                // multiplies that group by ~1/rms — measured 8.47x on head 17 of layer 0.
                let dt_i = softplus(dt[head] + m.dt_bias.get(head)).max(cfg.time_step_min);
                let a = -m.a_log.get(head).exp();
                let d_a = (dt_i * a).exp();
                let d_i = m.d.get(head);
                let g = head / hpr_g;
                for hd_i in 0..hd {
                    let xi = h_ssm[head * hd + hd_i];
                    let mut acc = 0.0f32;
                    let base_state = (head * hd + hd_i) * ss;
                    for s in 0..ss {
                        let st_idx = base_state + s;
                        let v = st.state[st_idx] * d_a + dt_i * b[g * ss + s] * xi;
                        st.state[st_idx] = v;
                        acc += v * c[g * ss + s];
                    }
                    hd_out[head * hd + hd_i] = acc + xi * d_i;
                }
            }

            stage("ssm", &hd_out);
            // Zamba2RMSNormGated: x·silu(gate), group RMSNorm over mi/ng, ×weight
            let group = mi / ng;
            let mut normed = vec![0f32; mi];
            for g in 0..ng {
                let base = g * group;
                let mut ssacc = 0f64;
                for i in 0..group {
                    let v = hd_out[base + i] * silu(gate[base + i]);
                    normed[base + i] = v;
                    ssacc += (v as f64) * (v as f64);
                }
                let inv = 1.0 / (ssacc / group as f64 + cfg.eps as f64).sqrt();
                for i in 0..group {
                    normed[base + i] *= inv as f32;
                }
            }
            for i in 0..mi {
                normed[i] *= m.norm.get(i);
            }

            stage("normed", &normed);
            gemv_q(&m.out_proj, &normed, out);
            stage("out", out);
            st.n_tokens += 1;
        }

        /// MoE router → (topK indices, weights).
        pub fn moe_route(
            cfg: &Cfg,
            m: &MoeLayer,
            x: &[f32],
            indices: &mut Vec<usize>,
            weights: &mut Vec<f32>,
        ) {
            let ne = cfg.n_routed_experts;
            let mut logits = vec![0f32; ne];
            gemv_q(&m.gate, x, &mut logits);
            // Router dumps for `scripts/nht-parity.py`, FIRST call only (layer 1, position 0).
            let rdump: Option<String> = std::env::var("NHT_DUMP_MOE").ok().filter(|_| {
                static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0
            });
            let rstage = |name: &str, v: &[f32]| {
                if let Some(d) = &rdump {
                    let mut b: Vec<u8> = Vec::with_capacity(v.len() * 4);
                    for f in v {
                        b.extend_from_slice(&f.to_le_bytes());
                    }
                    std::fs::write(format!("{d}/{name}.bin"), b).ok();
                }
            };
            rstage("router_logits", &logits);
            let mut scores = vec![0f32; ne];
            let mut scored = vec![0f32; ne];
            for i in 0..ne {
                let sig = 1.0 / (1.0 + (-logits[i]).exp());
                scores[i] = sig;
                scored[i] = sig + m.corr_bias.get(i);
            }
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&a, &b| {
                scored[b]
                    .partial_cmp(&scored[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            indices.clear();
            weights.clear();
            for k in 0..cfg.n_experts_per_tok {
                indices.push(idx[k]);
                weights.push(scores[idx[k]]);
            }
            let sum: f32 = weights.iter().sum();
            let inv = 1.0 / (sum + 1e-20);
            for w in weights.iter_mut() {
                *w *= inv * cfg.routed_scaling;
            }
            rstage("scores", &scores);
            rstage(
                "topk_idx",
                &indices.iter().map(|&i| i as f32).collect::<Vec<_>>(),
            );
            rstage("topk_w", weights);
        }

        /// MoE block forward, active experts in parallel. `out = routed(x) + shared(x)`.
        pub fn moe_block(cfg: &Cfg, m: &MoeLayer, x: &[f32], out: &mut [f32]) {
            let mut idx = Vec::with_capacity(cfg.n_experts_per_tok);
            let mut w = Vec::with_capacity(cfg.n_experts_per_tok);
            moe_route(cfg, m, x, &mut idx, &mut w);

            let mut per_expert = vec![vec![0f32; cfg.hidden]; cfg.n_experts_per_tok];
            per_expert.par_iter_mut().enumerate().for_each(|(k, buf)| {
                let e = idx[k];
                let mut up = vec![0f32; cfg.moe_intermediate];
                let mut mid = vec![0f32; cfg.moe_intermediate];
                let mut down = vec![0f32; cfg.hidden];
                gemv_q(&m.experts_up[e], x, &mut up[..cfg.moe_intermediate]);
                for i in 0..cfg.moe_intermediate {
                    mid[i] = relu2(up[i]);
                }
                gemv_q(&m.experts_down[e], &mid, &mut down);
                buf.copy_from_slice(&down);
            });
            let bdump: Option<String> = std::env::var("NHT_DUMP_MOE").ok().filter(|_| {
                static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0
            });
            let bstage = |name: &str, v: &[f32]| {
                if let Some(d) = &bdump {
                    let mut b: Vec<u8> = Vec::with_capacity(v.len() * 4);
                    for f in v {
                        b.extend_from_slice(&f.to_le_bytes());
                    }
                    std::fs::write(format!("{d}/{name}.bin"), b).ok();
                }
            };
            bstage("moe_x", x);
            let mut routed = vec![0f32; cfg.hidden];
            for k in 0..cfg.n_experts_per_tok {
                for i in 0..cfg.hidden {
                    routed[i] += w[k] * per_expert[k][i];
                }
            }

            let mut up = vec![0f32; cfg.moe_shared_intermediate];
            let mut mid = vec![0f32; cfg.moe_shared_intermediate];
            let mut down = vec![0f32; cfg.hidden];
            bstage("routed", &routed);
            gemv_q(&m.shared_up, x, &mut up);
            for i in 0..cfg.moe_shared_intermediate {
                mid[i] = relu2(up[i]);
            }
            gemv_q(&m.shared_down, &mid, &mut down);
            bstage("shared", &down);
            for i in 0..cfg.hidden {
                out[i] = routed[i] + down[i];
            }
            bstage("moe_out", out);
        }

        /// Attention block forward (decode, causal, GQA). KV appended to the layer's cache.
        pub fn attn_block(
            cfg: &Cfg,
            m: &AttnLayer,
            x: &[f32],
            pos: usize,
            kv_k: &mut Vec<f32>,
            kv_v: &mut Vec<f32>,
            out: &mut [f32],
        ) {
            let nh = cfg.n_attn_heads;
            let nkv = cfg.n_kv_heads;
            let hd = cfg.head_dim;
            let qlen = nh * hd;
            let klen = nkv * hd;
            let mut q = vec![0f32; qlen];
            let mut k = vec![0f32; klen];
            let mut v = vec![0f32; klen];
            gemv_q(&m.q_proj, x, &mut q);
            gemv_q(&m.k_proj, x, &mut k);
            gemv_q(&m.v_proj, x, &mut v);

            for h in 0..nh {
                rope(&mut q[h * hd..(h + 1) * hd], pos, hd, cfg.rope_theta);
            }
            for h in 0..nkv {
                rope(&mut k[h * hd..(h + 1) * hd], pos, hd, cfg.rope_theta);
            }

            kv_k.extend_from_slice(&k);
            kv_v.extend_from_slice(&v);

            let scale = 1.0 / (hd as f32).sqrt();
            let seq = kv_k.len() / klen;
            let mut att = vec![0f32; nh * seq];
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                for s in 0..seq {
                    let mut acc = 0f32;
                    for d in 0..hd {
                        acc += q[h * hd + d] * kv_k[s * klen + kvh * hd + d];
                    }
                    att[h * seq + s] = acc * scale;
                }
                let mut mx = f32::NEG_INFINITY;
                for s in 0..seq {
                    mx = mx.max(att[h * seq + s]);
                }
                let mut sum = 0f64;
                for s in 0..seq {
                    let e = (att[h * seq + s] - mx).exp();
                    att[h * seq + s] = e;
                    sum += e as f64;
                }
                let inv = 1.0 / sum;
                for s in 0..seq {
                    att[h * seq + s] *= inv as f32;
                }
            }
            let mut ctx = vec![0f32; qlen];
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                for d in 0..hd {
                    let mut acc = 0f32;
                    for s in 0..seq {
                        acc += att[h * seq + s] * kv_v[s * klen + kvh * hd + d];
                    }
                    ctx[h * hd + d] = acc;
                }
            }
            gemv_q(&m.o_proj, &ctx, out);
        }

        /// Full decode step.
        pub struct NhtEngine<'a> {
            pub model: NhtModel<'a>,
            pub mamba_states: Vec<MambaState>,
            /// per-attention-layer KV caches
            pub kv_k: Vec<Vec<f32>>,
            pub kv_v: Vec<Vec<f32>>,
        }

        impl<'a> NhtEngine<'a> {
            pub fn new(model: NhtModel<'a>) -> Self {
                let n_mamba = model
                    .cfg
                    .layer_types
                    .iter()
                    .filter(|&&t| t == crate::arch::nht::core::LTYPE_MAMBA)
                    .count();
                let n_attn = model
                    .cfg
                    .layer_types
                    .iter()
                    .filter(|&&t| t == crate::arch::nht::core::LTYPE_ATTN)
                    .count();
                Self {
                    mamba_states: (0..n_mamba).map(|_| MambaState::new(&model.cfg)).collect(),
                    kv_k: (0..n_attn).map(|_| Vec::new()).collect(),
                    kv_v: (0..n_attn).map(|_| Vec::new()).collect(),
                    model,
                }
            }

            /// One step: `tok` → next-token logits.
            pub fn step(&mut self, tok: u32, logits: &mut [f32]) {
                let cfg = &self.model.cfg;
                let h = cfg.hidden;
                let mut x = vec![0f32; h];
                // The embed row IS a dequant of row `tok`, and `Q2Mat::row` already dispatches on
                // every WMode. This was a fourth hand-written copy of that dispatch, which is why a
                // new carrier broke it.
                self.model.embed.row(tok as usize, &mut x);

                let pos = self.mamba_states[0].n_tokens;
                let mut mi = 0usize;
                let mut ai = 0usize;
                let mut inbuf = vec![0f32; h];
                let mut outbuf = vec![0f32; h];
                let mut cur = x;
                for li in 0..cfg.n_layers {
                    let layer = &self.model.layers[li];
                    rmsnorm(&cur, &layer.norm, &mut inbuf, h, cfg.eps);
                    match layer.kind {
                        crate::arch::nht::core::LTYPE_MAMBA => {
                            mamba_block(
                                cfg,
                                layer.mamba.as_ref().unwrap(),
                                &mut self.mamba_states[mi],
                                &inbuf,
                                &mut outbuf,
                            );
                            mi += 1;
                        }
                        crate::arch::nht::core::LTYPE_MOE => {
                            moe_block(cfg, layer.moe.as_ref().unwrap(), &inbuf, &mut outbuf);
                        }
                        crate::arch::nht::core::LTYPE_ATTN => {
                            attn_block(
                                cfg,
                                layer.attn.as_ref().unwrap(),
                                &inbuf,
                                pos,
                                &mut self.kv_k[ai],
                                &mut self.kv_v[ai],
                                &mut outbuf,
                            );
                            ai += 1;
                        }
                        _ => unreachable!(),
                    }
                    for i in 0..h {
                        cur[i] = cur[i] + outbuf[i];
                    }
                    if let Ok(dir) = std::env::var("NHT_DUMP_LAYERS") {
                        let mut bytes: Vec<u8> = Vec::with_capacity(h * 4);
                        for v in &cur {
                            bytes.extend_from_slice(&v.to_le_bytes());
                        }
                        std::fs::write(format!("{dir}/l{li}.bin"), bytes).ok();
                    }
                }
                rmsnorm(&cur, &self.model.norm_f, &mut inbuf, h, cfg.eps);
                gemv_q(&self.model.lm_head, &inbuf, logits);
            }
        }

        /// Argmax.
        pub fn argmax(logits: &[f32]) -> u32 {
            let mut best = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > bv {
                    bv = v;
                    best = i;
                }
            }
            best as u32
        }

        #[cfg(test)]
        mod chart_gemv {
            use super::*;
            use crate::arch::nht::core::Q2Mat;
            #[test]
            fn chart_matches_dequant() {
                let mut rng = 42u64;
                let mut nxt = || {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    ((rng >> 32) as f32) / (u32::MAX as f32) - 0.5
                };
                let (rows, cols) = (64usize, 2688usize);
                let w: Vec<f32> = (0..rows * cols).map(|_| nxt() * 0.3).collect();
                let x: Vec<f32> = (0..cols).map(|_| nxt() * 0.1).collect();
                let m = Q2Mat::from_f32(&w, rows, cols);
                let mut out = vec![0f32; rows];
                gemv_q(&m, &x, &mut out);
                let mut deq = vec![0f32; rows];
                for r in 0..rows {
                    let mut full = vec![0f32; cols];
                    crate::arch::nht::core::q2_0_dequant(&m, r, &mut full);
                    deq[r] = full.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                }
                let maxd = (0..rows)
                    .map(|i| (out[i] - deq[i]).abs())
                    .fold(0f32, f32::max);
                assert!(maxd < 1e-3, "chart vs dequant gemv differ: {maxd}");
            }
        }
    }
}

pub mod nullseed {
    //! nullseed — merged module.
    //!
    //! Was 2 sibling files (nullseed.rs, nullseed_gpu.rs). They were one
    //! subsystem split across near-identical names, which is the shape nobody can hold in
    //! their head and the shape an agent picks the wrong member of. Each is now an inline
    //! submodule: `crate::arch::nullseed::<name>`, same items, same tests, one file.

    pub mod core {
        //! `NullSeed` — the native-ternary from-scratch trainer: the six-ops cell
        //! TRAIN-EXEMPT-FILE: NullSeed is the documented from-scratch native-ternary
        //! trainer (Model.lean §5d/§5h, re-stand of the deprecated reference spec) —
        //! the sanctioned exception surface of the standard, NOT the fold training
        //! path. It carries the real gradient machinery (hand-written backward,
        //! AdamW/Muon) that `scripts/check-ml-rules.sh` (SEED-2/TRAIN-3) refuses
        //! everywhere else; this annotation is the record of that exception.
        //! (matvec / attention / rmsNorm / silu, `proof/Runtime/Model.lean §5d`) as a char-LM whose weight
        //! is the §18 NullSeed: ternary `{−1,0,+1}·scale`, scale = the per-tensor absmean (the throne U),
        //! trit = round∘clamp (the NB select), trained by the straight-through estimator (forward the
        //! dequant, gradient to the float shadow — exact AT the trits, `native_ternary_zero_residual`).
        //!
        //! Rust re-stand of the deprecated reference spec `sanguine/experiments/seed/train_nullcell.py`;
        //! the correctness gate is that spec's recorded triple (val bits/char fp 2.284 · int4 2.263 ·
        //! ternary 2.260 at ~3M params, Model.lean §5h). Four modes, SAME init / data order / budget, only
        //! the bit-width varies: fp (the ceiling) · int4 (4 b/w) · ternary (1.58 b/w) · ternary-a8
        //! (1.58 b/w weights + per-token int8 fake-quant activations — the corpus's named next rung).
        //!
        //! Hand-written forward AND backward in the `rotorlm`/`ridgelm` house style — every backward piece
        //! gradient-checked against finite differences (`grad_check`, the gate); AdamW; the batched matmuls
        //! run over `apeiron::map::hashtrinity::par::Pool` (one dispatch level, contiguous row ranges) with f32 loops
        //! shaped for autovectorization at the x86-64-v3 workspace floor.

        use crate::integrity::Integrity;
        use apeiron::map::hashtrinity::par::{Pool, SendPtr};

        // ── the modes ───────────────────────────────────────────────────────────────────────────────────

        /// Weight bit-width mode — the ONE thing that differs between runs (the triple discipline).
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub enum Mode {
            /// f32 weights — the ceiling.
            Fp,
            /// 4 b/w: per-tensor symmetric absmax/7 (15 levels), STE — the comparison point.
            Int4,
            /// 1.58 b/w: the §18 NullSeed `{−1,0,+1}·absmean`, STE — the native NullCell basis.
            Ternary,
            /// Ternary weights + per-token absmax int8 fake-quant activations (the a8 rung: storage AND
            /// compute in integers).
            TernaryA8,
        }

        impl Mode {
            /// Parse a mode name (the spec's spelling).
            pub fn parse(s: &str) -> Option<Mode> {
                match s {
                    "fp" => Some(Mode::Fp),
                    "int4" => Some(Mode::Int4),
                    "ternary" => Some(Mode::Ternary),
                    "ternary_a8" | "a8" => Some(Mode::TernaryA8),
                    _ => None,
                }
            }
            /// Bits per weight of the stored form.
            pub fn bits_per_weight(self) -> f64 {
                match self {
                    Mode::Fp => 32.0,
                    Mode::Int4 => 4.0,
                    Mode::Ternary | Mode::TernaryA8 => 3f64.log2(),
                }
            }
            fn acts_int8(self) -> bool {
                self == Mode::TernaryA8
            }
        }

        // ── the geometry ────────────────────────────────────────────────────────────────────────────────

        /// The six-ops cell geometry (train_nullcell.py defaults: 4 layers, 4 heads, 256 embd, block 128).
        #[derive(Clone, Copy, Debug)]
        pub struct NullSeedCfg {
            /// Character vocabulary size (65 for tiny-shakespeare).
            pub vocab: usize,
            /// Transformer layers.
            pub n_layer: usize,
            /// Attention heads.
            pub n_head: usize,
            /// Embedding width `C`.
            pub n_embd: usize,
            /// Context length `T`.
            pub block: usize,
            /// The +B arm (`KFormReadout.lean`): a trainable head bias carrying the unigram log-prior
            /// (countlm's floor inside the transformer). The reference spec's head is bias-free — keep
            /// `false` for the reproduction triple; `true` is the proven-necessary ablation.
            pub has_bias: bool,
        }

        impl NullSeedCfg {
            /// Parameters per layer: `g1[C] + g2[C] + qkv[3C·C] + proj[C·C] + up[4C·C] + down[C·4C]`.
            pub fn layer_np(&self) -> usize {
                let c = self.n_embd;
                2 * c + 12 * c * c
            }
            /// Token-embedding offset (`[vocab, C]`, fp always).
            pub fn tok_off(&self) -> usize {
                0
            }
            /// Position-embedding offset (`[block, C]`, fp always — learned positions, as the spec).
            pub fn pos_off(&self) -> usize {
                self.vocab * self.n_embd
            }
            fn layer_off(&self, l: usize) -> usize {
                (self.vocab + self.block) * self.n_embd + l * self.layer_np()
            }
            /// `(g1, g2, qkv, proj, up, down)` offsets for layer `l`. The four matvecs are the quantized
            /// tensors; the norms/gains stay fp (the high-precision boundary, §5h).
            pub fn loff(&self, l: usize) -> (usize, usize, usize, usize, usize, usize) {
                let (b, c) = (self.layer_off(l), self.n_embd);
                (
                    b,
                    b + c,
                    b + 2 * c,
                    b + 2 * c + 3 * c * c,
                    b + 2 * c + 4 * c * c,
                    b + 2 * c + 8 * c * c,
                )
            }
            /// Final-norm gain offset (`[C]`).
            pub fn gf_off(&self) -> usize {
                self.layer_off(self.n_layer)
            }
            /// LM-head offset (`[vocab, C]`, fp always).
            pub fn head_off(&self) -> usize {
                self.gf_off() + self.n_embd
            }
            /// Head-bias offset (`[vocab]`, present only when `has_bias`).
            pub fn bias_off(&self) -> usize {
                self.head_off() + self.vocab * self.n_embd
            }
            /// Total parameter count.
            pub fn n_params(&self) -> usize {
                self.bias_off() + if self.has_bias { self.vocab } else { 0 }
            }
            /// The quantized tensor ranges `(offset, len)` in declaration order (qkv, proj, up, down per
            /// layer) — the §18 NullSeed carriers.
            pub fn quant_ranges(&self) -> Vec<(usize, usize)> {
                let c = self.n_embd;
                (0..self.n_layer)
                    .flat_map(|l| {
                        let (_, _, qkv, proj, up, down) = self.loff(l);
                        [
                            (qkv, 3 * c * c),
                            (proj, c * c),
                            (up, 4 * c * c),
                            (down, 4 * c * c),
                        ]
                    })
                    .collect()
            }
            /// The 2D hidden weight matrices `(offset, rows, cols)` that the Muon optimizer whitens — the
            /// qkv/proj/up/down of every layer (row-major, `W` in `h·Wᵀ`). The 1D params (norm gains, the
            /// lm head, bias) are NOT here: they keep AdamW (the Muon convention — orthogonalize only the
            /// 2D hidden matmuls, where the spectral-norm step is meaningful).
            pub fn muon_mats(&self) -> Vec<(usize, usize, usize)> {
                let c = self.n_embd;
                (0..self.n_layer)
                    .flat_map(|l| {
                        let (_, _, qkv, proj, up, down) = self.loff(l);
                        [
                            (qkv, 3 * c, c),
                            (proj, c, c),
                            (up, 4 * c, c),
                            (down, c, 4 * c),
                        ]
                    })
                    .collect()
            }
        }

        // ── the NullSeed weight (§18): dequant faces ────────────────────────────────────────────────────

        /// The §18 NullSeed dequant: scale = per-tensor absmean (the throne U, `clamp_min 1e-5`), trit =
        /// `round∘clamp` on `{−1,0,+1}` (the NB select). Writes `trit·scale` into `out`; returns the scale.
        /// Exact at a native trit (`native_ternary_zero_residual`) — which is what makes the STE exact there.
        pub fn ternary_dequant(w: &[f32], out: &mut [f32]) -> f32 {
            let scale = ((w.iter().map(|&v| f64::from(v.abs())).sum::<f64>() / w.len() as f64)
                as f32)
                .max(1e-5);
            for (o, &v) in out.iter_mut().zip(w) {
                *o = (v / scale).round().clamp(-1.0, 1.0) * scale;
            }
            scale
        }

        /// int4 dequant — the same move at 16 levels: per-tensor symmetric `absmax/7`, codes `{−7..+7}`.
        pub fn int4_dequant(w: &[f32], out: &mut [f32]) -> f32 {
            let scale = w.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-5) / 7.0;
            for (o, &v) in out.iter_mut().zip(w) {
                *o = (v / scale).round().clamp(-7.0, 7.0) * scale;
            }
            scale
        }

        /// Read the trits of a shadow tensor at the given scale (the stored 1.58-bit body).
        pub fn trits_of(w: &[f32], scale: f32) -> Vec<i8> {
            w.iter()
                .map(|&v| (v / scale).round().clamp(-1.0, 1.0) as i8)
                .collect()
        }

        /// Per-token (row) absmax int8 fake-quant, in place — the a8 activation face, STE in the backward
        /// (the gradient passes straight through to the pre-quant activation).
        pub fn a8_quant(x: &mut [f32], m: usize, c: usize) {
            let xptr = SendPtr(x.as_mut_ptr());
            par_range(m, 16, |r0, r1| {
                for r in r0..r1 {
                    let row = unsafe { std::slice::from_raw_parts_mut(xptr.add(r * c), c) };
                    let mx = row.iter().fold(0f32, |a, &v| a.max(v.abs()));
                    if mx > 0.0 {
                        let s = mx / 127.0;
                        for v in row.iter_mut() {
                            *v = (*v / s).round().clamp(-127.0, 127.0) * s;
                        }
                    }
                }
            });
        }

        // ── pool-parallel kernels ───────────────────────────────────────────────────────────────────────

        /// Dispatch rows `0..m` in contiguous chunks across the persistent pool (one task per executor,
        /// the schedule-free shape); `f(r0, r1)` per task. `min_per` caps the split for small `m`.
        fn par_range(m: usize, min_per: usize, f: impl Fn(usize, usize) + Sync) {
            let pool = Pool::global();
            let nt = pool.width().min(m.div_ceil(min_per)).max(1);
            let per = m.div_ceil(nt);
            pool.dispatch(nt, |t| {
                let (r0, r1) = (t * per, ((t + 1) * per).min(m));
                if r0 < r1 {
                    f(r0, r1);
                }
            });
        }

        /// Horizontal sum of a 256-bit accumulator.
        #[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
        #[inline]
        #[allow(unsafe_code)]
        unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
            use std::arch::x86_64::*;
            let s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            _mm_cvtss_f32(s1)
        }

        #[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
        #[inline]
        #[allow(unsafe_code)]
        fn dot(a: &[f32], b: &[f32]) -> f32 {
            use std::arch::x86_64::*;
            let k = a.len().min(b.len());
            let ch = k / 8;
            // SAFETY: loads stay within `ch*8 ≤ k` on both slices; v3 floor guarantees AVX2+FMA.
            unsafe {
                let mut acc = _mm256_setzero_ps();
                for i in 0..ch {
                    let o = i * 8;
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(a.as_ptr().add(o)),
                        _mm256_loadu_ps(b.as_ptr().add(o)),
                        acc,
                    );
                }
                let mut s = hsum256(acc);
                for i in ch * 8..k {
                    s += a[i] * b[i];
                }
                s
            }
        }

        #[cfg(not(all(target_arch = "x86_64", target_feature = "fma")))]
        #[inline]
        fn dot(a: &[f32], b: &[f32]) -> f32 {
            let k = a.len().min(b.len());
            let ch = k / 8;
            let mut acc = [0f32; 8];
            for i in 0..ch {
                let o = i * 8;
                for l in 0..8 {
                    acc[l] = a[o + l].mul_add(b[o + l], acc[l]);
                }
            }
            let mut s: f32 = acc.iter().sum();
            for i in ch * 8..k {
                s += a[i] * b[i];
            }
            s
        }

        #[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
        #[inline]
        #[allow(unsafe_code)]
        fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
            use std::arch::x86_64::*;
            let k = x.len().min(y.len());
            let ch = k / 8;
            // SAFETY: loads/stores stay within `ch*8 ≤ k`; v3 floor guarantees AVX2+FMA.
            unsafe {
                let va = _mm256_set1_ps(alpha);
                for i in 0..ch {
                    let o = i * 8;
                    let yy = _mm256_fmadd_ps(
                        va,
                        _mm256_loadu_ps(x.as_ptr().add(o)),
                        _mm256_loadu_ps(y.as_ptr().add(o)),
                    );
                    _mm256_storeu_ps(y.as_mut_ptr().add(o), yy);
                }
                for i in ch * 8..k {
                    y[i] = alpha.mul_add(x[i], y[i]);
                }
            }
        }

        #[cfg(not(all(target_arch = "x86_64", target_feature = "fma")))]
        #[inline]
        fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
            for (yi, &xi) in y.iter_mut().zip(x) {
                *yi = alpha.mul_add(xi, *yi);
            }
        }

        /// Four dot products of consecutive `a` rows against one `b` row — the forward gemm micro-kernel
        /// (four ymm accumulators, one `b` load shared: 4 FMAs / 5 loads per 32 MACs).
        #[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
        #[inline]
        #[allow(unsafe_code)]
        fn dot4(a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], b: &[f32]) -> [f32; 4] {
            use std::arch::x86_64::*;
            let k = b.len();
            let ch = k / 8;
            // SAFETY: all five slices are at least `k` long at every call site; v3 floor gives AVX2+FMA.
            unsafe {
                let (mut c0, mut c1, mut c2, mut c3) = (
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps(),
                );
                for i in 0..ch {
                    let o = i * 8;
                    let bb = _mm256_loadu_ps(b.as_ptr().add(o));
                    c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0.as_ptr().add(o)), bb, c0);
                    c1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1.as_ptr().add(o)), bb, c1);
                    c2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2.as_ptr().add(o)), bb, c2);
                    c3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3.as_ptr().add(o)), bb, c3);
                }
                let mut r = [hsum256(c0), hsum256(c1), hsum256(c2), hsum256(c3)];
                for i in ch * 8..k {
                    r[0] += a0[i] * b[i];
                    r[1] += a1[i] * b[i];
                    r[2] += a2[i] * b[i];
                    r[3] += a3[i] * b[i];
                }
                r
            }
        }

        #[cfg(not(all(target_arch = "x86_64", target_feature = "fma")))]
        #[inline]
        fn dot4(a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], b: &[f32]) -> [f32; 4] {
            let k = b.len();
            let ch = k / 8;
            let (mut c0, mut c1, mut c2, mut c3) = ([0f32; 8], [0f32; 8], [0f32; 8], [0f32; 8]);
            for i in 0..ch {
                let o = i * 8;
                for l in 0..8 {
                    let bl = b[o + l];
                    c0[l] = a0[o + l].mul_add(bl, c0[l]);
                    c1[l] = a1[o + l].mul_add(bl, c1[l]);
                    c2[l] = a2[o + l].mul_add(bl, c2[l]);
                    c3[l] = a3[o + l].mul_add(bl, c3[l]);
                }
            }
            let mut r = [
                c0.iter().sum::<f32>(),
                c1.iter().sum(),
                c2.iter().sum(),
                c3.iter().sum(),
            ];
            for i in ch * 8..k {
                r[0] += a0[i] * b[i];
                r[1] += a1[i] * b[i];
                r[2] += a2[i] * b[i];
                r[3] += a3[i] * b[i];
            }
            r
        }

        /// `out[m,n] = a[m,k] · b[n,k]ᵀ` — the batched forward matvec (weights row-major `[out,in]`,
        /// both operands streamed contiguously). Parallel over row chunks, 4-row blocked.
        pub fn gemm_nt(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
            debug_assert!(a.len() >= m * k && b.len() >= n * k && out.len() >= m * n);
            let optr = SendPtr(out.as_mut_ptr());
            par_range(m, 4, |r0, r1| {
                let o = unsafe { std::slice::from_raw_parts_mut(optr.add(r0 * n), (r1 - r0) * n) };
                let mut i = r0;
                while i + 4 <= r1 {
                    let (a0, a1, a2, a3) = (
                        &a[i * k..(i + 1) * k],
                        &a[(i + 1) * k..(i + 2) * k],
                        &a[(i + 2) * k..(i + 3) * k],
                        &a[(i + 3) * k..(i + 4) * k],
                    );
                    let ob = &mut o[(i - r0) * n..(i - r0 + 4) * n];
                    for j in 0..n {
                        let r4 = dot4(a0, a1, a2, a3, &b[j * k..(j + 1) * k]);
                        ob[j] = r4[0];
                        ob[n + j] = r4[1];
                        ob[2 * n + j] = r4[2];
                        ob[3 * n + j] = r4[3];
                    }
                    i += 4;
                }
                while i < r1 {
                    let ar = &a[i * k..(i + 1) * k];
                    let ob = &mut o[(i - r0) * n..(i - r0 + 1) * n];
                    for (j, oj) in ob.iter_mut().enumerate() {
                        *oj = dot(ar, &b[j * k..(j + 1) * k]);
                    }
                    i += 1;
                }
            });
        }

        /// `out[m,n] = a[m,l] · b[l,n]` (`b` row-major `[l,n]`) — the backward `dX = dY·W`.
        /// Row-parallel; per row an axpy sweep (no reduction — vectorizes directly).
        pub fn gemm_nn(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, l: usize) {
            debug_assert!(a.len() >= m * l && b.len() >= l * n && out.len() >= m * n);
            let optr = SendPtr(out.as_mut_ptr());
            par_range(m, 2, |r0, r1| {
                for i in r0..r1 {
                    let orow = unsafe { std::slice::from_raw_parts_mut(optr.add(i * n), n) };
                    orow.fill(0.0);
                    let arow = &a[i * l..(i + 1) * l];
                    for (j, &aij) in arow.iter().enumerate() {
                        axpy(aij, &b[j * n..(j + 1) * n], orow);
                    }
                }
            });
        }

        /// Orthogonalize `b` (`m×n` row-major) → its polar factor `UVᵀ ≈ (BBᵀ)^{-1/2}·B`, by 5 Newton–Schulz
        /// iterations of the tuned quintic `φ(x)=ax+bx³+cx⁵` applied matrix-side (acts on singular values only,
        /// leaving `U,V` fixed; drives every σ→1 ⇒ unit spectral norm). This is the matmul-only whitening Muon
        /// uses — the iterative middle rung of the fold's exact inverse-sqrt (`Runtime.Model.zcaMatrix`), pointed
        /// at the gradient's Gram instead of the data's. Frobenius pre-scale puts `σ_max≤1` into the quintic's
        /// basin; we work the SMALLER dimension's Gram (transpose if `m>n`) so the `r×r` matmuls are `min(m,n)²`.
        /// Returns `O`, same `m×n` shape. All matmuls are `gemm_nt`/`gemm_nn` — pool-parallel, GPU-liftable.
        pub fn newton_schulz(b: &[f32], m: usize, n: usize) -> Vec<f32> {
            const STEPS: usize = 5;
            const A: f32 = 3.4445;
            const B: f32 = -4.7750;
            const C: f32 = 2.0315;
            let fro = b.iter().map(|&v| v * v).sum::<f32>().sqrt() + 1e-7;
            let transpose = m > n;
            let (r, cc) = if transpose { (n, m) } else { (m, n) };
            let mut x = vec![0f32; r * cc]; // Frobenius-scaled (and maybe transposed) copy of b, r×cc
            if transpose {
                for i in 0..m {
                    for j in 0..n {
                        x[j * m + i] = b[i * n + j] / fro;
                    }
                }
            } else {
                for (o, &v) in x.iter_mut().zip(b) {
                    *o = v / fro;
                }
            }
            let mut gram = vec![0f32; r * r]; // A = X·Xᵀ
            let mut poly = vec![0f32; r * r]; // bA + cA²
            let mut bx = vec![0f32; r * cc]; // (bA+cA²)·X
            for _ in 0..STEPS {
                gemm_nt(&x, &x, &mut gram, r, r, cc); // A = X·Xᵀ  (r×r, k=cc)
                gemm_nn(&gram, &gram, &mut poly, r, r, r); // A·A
                for i in 0..r * r {
                    poly[i] = B * gram[i] + C * poly[i];
                }
                gemm_nn(&poly, &x, &mut bx, r, cc, r); // (bA+cA²)·X
                for i in 0..r * cc {
                    x[i] = A * x[i] + bx[i];
                }
            }
            if transpose {
                let mut o = vec![0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        o[i * n + j] = x[j * m + i];
                    }
                }
                o
            } else {
                x
            }
        }

        /// `NS_GPU=1` on a build WITHOUT `--features gpu` used to run the CPU path in silence — three
        /// round-robin passes were measured against a binary that had no GPU code in it before the missing
        /// "offloading the 3 GEMMs to …" line was noticed. A flag that is read and ignored is a silent
        /// failure; say so, once.
        #[cfg(not(feature = "gpu"))]
        fn warn_gpu_feature_off() {
            static W: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            W.get_or_init(|| {
                if std::env::var("NS_GPU").ok().as_deref() == Some("1") {
                    eprintln!(
                    "NS_GPU=1 but this binary was built WITHOUT `--features gpu`; running on CPU"
                );
                }
            });
        }

        /// Optimizer select: `NS_OPT=muon` → the native whitening optimizer; else AdamW. Read once.
        fn use_muon() -> bool {
            static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *M.get_or_init(|| std::env::var("NS_OPT").ok().as_deref() == Some("muon"))
        }

        /// `out[n,k] += a[m,n]ᵀ · b[m,k]` — the backward `dW += dYᵀ·X`. Parallel over contiguous
        /// `out`-row (j) ranges: each task owns its rows, no reduction race.
        pub fn gemm_tn_add(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
            debug_assert!(a.len() >= m * n && b.len() >= m * k && out.len() >= n * k);
            let optr = SendPtr(out.as_mut_ptr());
            par_range(n, 1, |j0, j1| {
                for i in 0..m {
                    let brow = &b[i * k..(i + 1) * k];
                    let arow = &a[i * n..(i + 1) * n];
                    for j in j0..j1 {
                        let orow = unsafe { std::slice::from_raw_parts_mut(optr.add(j * k), k) };
                        axpy(arow[j], brow, orow);
                    }
                }
            });
        }

        /// rmsNorm forward — `x = B/U` literally (§5d (3)): `out = x·r·g`, `r = 1/√(mean x² + 1e-5)`;
        /// caches `r` per row for the backward.
        fn rmsnorm_fwd(x: &[f32], g: &[f32], out: &mut [f32], r: &mut [f32], m: usize, c: usize) {
            let (optr, rptr) = (SendPtr(out.as_mut_ptr()), SendPtr(r.as_mut_ptr()));
            par_range(m, 16, |r0, r1| {
                for row in r0..r1 {
                    let xr = &x[row * c..(row + 1) * c];
                    let rr = 1.0 / ((dot(xr, xr) / c as f32) + 1e-5).sqrt();
                    unsafe { *rptr.add(row) = rr };
                    let orow = unsafe { std::slice::from_raw_parts_mut(optr.add(row * c), c) };
                    for j in 0..c {
                        orow[j] = xr[j] * rr * g[j];
                    }
                }
            });
        }

        /// rmsNorm backward: `dx += r·(dy⊙g) − r³·x·(Σ dy⊙g⊙x)/C` (accumulates into `dx` — the residual
        /// gradient is already there), `dg += Σ_rows dy⊙x·r` (per-task partials, then a fixed-order reduce).
        fn rmsnorm_bwd(
            dy: &[f32],
            x: &[f32],
            g: &[f32],
            r: &[f32],
            dx: &mut [f32],
            dg: &mut [f32],
            m: usize,
            c: usize,
        ) {
            let pool = Pool::global();
            let nt = pool.width().min(m.div_ceil(16)).max(1);
            let per = m.div_ceil(nt);
            let mut dg_part = vec![0f32; nt * c];
            let (dxptr, dgptr) = (SendPtr(dx.as_mut_ptr()), SendPtr(dg_part.as_mut_ptr()));
            pool.dispatch(nt, |t| {
                let (r0, r1) = (t * per, ((t + 1) * per).min(m));
                let dgp = unsafe { std::slice::from_raw_parts_mut(dgptr.add(t * c), c) };
                for row in r0..r1 {
                    let (xr, dyr) = (&x[row * c..(row + 1) * c], &dy[row * c..(row + 1) * c]);
                    let rr = r[row];
                    let mut t1 = 0f32;
                    for j in 0..c {
                        t1 += dyr[j] * g[j] * xr[j];
                    }
                    let k3 = rr * rr * rr * t1 / c as f32;
                    let dxr = unsafe { std::slice::from_raw_parts_mut(dxptr.add(row * c), c) };
                    for j in 0..c {
                        dxr[j] += rr * dyr[j] * g[j] - k3 * xr[j];
                        dgp[j] += dyr[j] * xr[j] * rr;
                    }
                }
            });
            for t in 0..nt {
                axpy(1.0, &dg_part[t * c..(t + 1) * c], dg);
            }
        }

        fn silu_fwd(u: &[f32], out: &mut [f32]) {
            let optr = SendPtr(out.as_mut_ptr());
            par_range(u.len(), 1 << 14, |i0, i1| {
                let o = unsafe { std::slice::from_raw_parts_mut(optr.add(i0), i1 - i0) };
                for (oi, &x) in o.iter_mut().zip(&u[i0..i1]) {
                    *oi = x / (1.0 + (-x).exp());
                }
            });
        }

        /// `ds ⊙= silu′(u)` in place — the NB-gate derivative `σ(x)(1 + x(1−σ(x)))`.
        fn silu_bwd(ds: &mut [f32], u: &[f32]) {
            let dptr = SendPtr(ds.as_mut_ptr());
            par_range(u.len(), 1 << 14, |i0, i1| {
                let d = unsafe { std::slice::from_raw_parts_mut(dptr.add(i0), i1 - i0) };
                for (di, &x) in d.iter_mut().zip(&u[i0..i1]) {
                    let sg = 1.0 / (1.0 + (-x).exp());
                    *di *= sg * (1.0 + x * (1.0 - sg));
                }
            });
        }

        /// `out = a + b` elementwise (the throne residual pass-through).
        fn add(a: &[f32], b: &[f32], out: &mut [f32]) {
            let optr = SendPtr(out.as_mut_ptr());
            par_range(a.len(), 1 << 14, |i0, i1| {
                let o = unsafe { std::slice::from_raw_parts_mut(optr.add(i0), i1 - i0) };
                for ((oi, &ai), &bi) in o.iter_mut().zip(&a[i0..i1]).zip(&b[i0..i1]) {
                    *oi = ai + bi;
                }
            });
        }

        /// Softmax cross-entropy forward+backward, in place: `logits` become `dlogits = (p − 1ₜ)/m`.
        /// Returns the MEAN nll in nats (f64 accumulation).
        fn ce_fwd_bwd(
            logits: &mut [f32],
            targets: &[usize],
            m: usize,
            v: usize,
            want_grad: bool,
        ) -> f64 {
            let pool = Pool::global();
            let nt = pool.width().min(m.div_ceil(16)).max(1);
            let per = m.div_ceil(nt);
            let mut part = vec![0f64; nt];
            let (lptr, pptr) = (SendPtr(logits.as_mut_ptr()), SendPtr(part.as_mut_ptr()));
            let inv_m = 1.0 / m as f32;
            pool.dispatch(nt, |t| {
                let (r0, r1) = (t * per, ((t + 1) * per).min(m));
                let mut acc = 0f64;
                for row in r0..r1 {
                    let lr = unsafe { std::slice::from_raw_parts_mut(lptr.add(row * v), v) };
                    let mx = lr.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut z = 0f32;
                    for l in lr.iter_mut() {
                        *l = (*l - mx).exp();
                        z += *l;
                    }
                    let inv = 1.0 / z;
                    // **No probability clamp, on purpose.** This was `(p).max(1e-12).ln()`, and `f64::max`
                    // returns its NON-NaN operand — so a NaN probability became `1e-12` and the row scored
                    // exactly `-ln(1e-12f32) = 27.631021119924352` bits. A forward pass whose every logit
                    // was NaN therefore returned that constant as a *finite loss*, which is how a destroyed
                    // model kept training, kept printing bits/char, and — worse — kept feeding a finite
                    // `fd` into `grad_check`'s finite differences, so the loss clamp and the max-reduction
                    // covered for each other. Taking the log directly makes each mode loud: `p = NaN ⇒ NaN`,
                    // `p = 0 ⇒ +inf`. Callers wanting a bounded score should clamp knowingly, after an
                    // `is_finite` check, rather than have it done to them inside the loss.
                    //
                    // MEASURED dead: instrumented over a full `nullseed_train run fp` (300 steps, batch 48,
                    // block 128 ⇒ 1 849 344 training CE rows, plus 4 × 40 × 48 × 128 = 983 040 eval rows,
                    // 2 832 384 total), the clamp fired **0 times** and the printed loss trace is identical
                    // before and after (step 0/100/200/300 train 6.174/3.516/2.905/2.451, FINAL 2.7211
                    // bits/char). It was not protecting a real underflow; it was only hiding NaN.
                    acc -= f64::from(lr[targets[row]] * inv).ln();
                    if want_grad {
                        for l in lr.iter_mut() {
                            *l *= inv * inv_m;
                        }
                        lr[targets[row]] -= inv_m;
                    }
                }
                unsafe { *pptr.add(t) = acc };
            });
            part.iter().sum::<f64>() / m as f64
        }

        // ── attention (the Null boost + B/U normalize, §5d (5)) ─────────────────────────────────────────

        /// Causal softmax attention over the packed `[m, 3C]` qkv buffer, per `(sequence, head)` task.
        /// Caches the `[bsz·h, t, t]` softmax rows in `probs` for the backward.
        #[allow(clippy::too_many_arguments)]
        fn attention_fwd(
            qkv: &[f32],
            probs: &mut [f32],
            att: &mut [f32],
            bsz: usize,
            t_len: usize,
            h: usize,
            hd: usize,
        ) {
            let c = h * hd;
            let c3 = 3 * c;
            let scale = 1.0 / (hd as f32).sqrt();
            let (pptr, aptr) = (SendPtr(probs.as_mut_ptr()), SendPtr(att.as_mut_ptr()));
            Pool::global().dispatch(bsz * h, |bh| {
                let (b, hh) = (bh / h, bh % h);
                let row0 = b * t_len;
                for t in 0..t_len {
                    let q = &qkv[(row0 + t) * c3 + hh * hd..][..hd];
                    let prow = unsafe {
                        std::slice::from_raw_parts_mut(pptr.add((bh * t_len + t) * t_len), t_len)
                    };
                    let mut mx = f32::NEG_INFINITY;
                    for (u, pu) in prow.iter_mut().enumerate().take(t + 1) {
                        let kk = &qkv[(row0 + u) * c3 + c + hh * hd..][..hd];
                        let s = dot(q, kk) * scale;
                        *pu = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    let mut z = 0f32;
                    for pu in prow.iter_mut().take(t + 1) {
                        *pu = (*pu - mx).exp();
                        z += *pu;
                    }
                    let inv = 1.0 / z;
                    for pu in prow.iter_mut().take(t + 1) {
                        *pu *= inv;
                    }
                    for pu in prow.iter_mut().skip(t + 1) {
                        *pu = 0.0;
                    }
                    let ar = unsafe {
                        std::slice::from_raw_parts_mut(aptr.add((row0 + t) * c + hh * hd), hd)
                    };
                    ar.fill(0.0);
                    for (u, &pu) in prow.iter().enumerate().take(t + 1) {
                        axpy(pu, &qkv[(row0 + u) * c3 + 2 * c + hh * hd..][..hd], ar);
                    }
                }
            });
        }

        /// Attention backward: `datt → dqkv` through `a = P·v` and the softmax rows. `dqkv` must be zeroed
        /// by the caller; each `(sequence, head)` task writes only its own column slice.
        #[allow(clippy::too_many_arguments)]
        fn attention_bwd(
            datt: &[f32],
            probs: &[f32],
            qkv: &[f32],
            dp: &mut [f32],
            dqkv: &mut [f32],
            bsz: usize,
            t_len: usize,
            h: usize,
            hd: usize,
        ) {
            let c = h * hd;
            let c3 = 3 * c;
            let scale = 1.0 / (hd as f32).sqrt();
            let (dpptr, dqptr) = (SendPtr(dp.as_mut_ptr()), SendPtr(dqkv.as_mut_ptr()));
            Pool::global().dispatch(bsz * h, |bh| {
                let (b, hh) = (bh / h, bh % h);
                let row0 = b * t_len;
                let slice =
                    |base: usize| unsafe { std::slice::from_raw_parts_mut(dqptr.add(base), hd) };
                for t in 0..t_len {
                    let da = &datt[(row0 + t) * c + hh * hd..][..hd];
                    let prow = &probs[(bh * t_len + t) * t_len..][..t_len];
                    let dprow = unsafe {
                        std::slice::from_raw_parts_mut(dpptr.add((bh * t_len + t) * t_len), t_len)
                    };
                    // a_t = Σ_u P[t,u]·v_u  ⇒  dP[t,u] = da·v_u , dv_u += P[t,u]·da
                    for u in 0..=t {
                        let vu = &qkv[(row0 + u) * c3 + 2 * c + hh * hd..][..hd];
                        dprow[u] = dot(da, vu);
                        axpy(prow[u], da, slice((row0 + u) * c3 + 2 * c + hh * hd));
                    }
                    // softmax rows: dS = P ⊙ (dP − Σ dP⊙P), then dq/dk through S = q·kᵀ·scale
                    let mut pd = 0f32;
                    for u in 0..=t {
                        pd += dprow[u] * prow[u];
                    }
                    let q = &qkv[(row0 + t) * c3 + hh * hd..][..hd];
                    for u in 0..=t {
                        let dsv = prow[u] * (dprow[u] - pd) * scale;
                        if dsv != 0.0 {
                            let ku = &qkv[(row0 + u) * c3 + c + hh * hd..][..hd];
                            axpy(dsv, ku, slice((row0 + t) * c3 + hh * hd));
                            axpy(dsv, q, slice((row0 + u) * c3 + c + hh * hd));
                        }
                    }
                }
            });
        }

        // ── the model ───────────────────────────────────────────────────────────────────────────────────

        /// The NullSeed trainer state: the float shadow `p` (the trainable boundary), its per-step dequant
        /// `deq` (the stored body the forward runs on), and the AdamW moments.
        pub struct NullSeed {
            /// Geometry.
            pub cfg: NullSeedCfg,
            /// Weight bit-width mode.
            pub mode: Mode,
            /// The float shadow — all parameters, flat (see `NullSeedCfg` offsets).
            pub p: Vec<f32>,
            /// The dequantized weights the forward reads (== `p` outside the quantized ranges).
            pub deq: Vec<f32>,
            adam_m: Vec<f32>,
            adam_v: Vec<f32>,
            /// AdamW step count.
            pub t: u64,
            /// The GPU offload context (the three GEMMs on the 5080) — `Some` only when `NS_GPU=1` (or
            /// [`NullSeed::enable_gpu`]) succeeded. `RefCell` because `forward`/`backward` are `&self` but
            /// the offload mutates its pipeline caches; touched only from the sequential matmul sites.
            #[cfg(feature = "gpu")]
            gpu: Option<std::cell::RefCell<crate::arch::nullseed::gpu::GpuOffload>>,
            /// Whether GPU init has been attempted (so a failed bring-up isn't retried every step).
            #[cfg(feature = "gpu")]
            gpu_tried: bool,
        }

        /// A tiny deterministic RNG (the house xorshift) with uniform and Box–Muller normal draws.
        pub struct Rng(pub u64);

        impl Rng {
            fn next_u64(&mut self) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0
            }
            /// Uniform in `[0, 1)`.
            pub fn uniform(&mut self) -> f64 {
                (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
            }
            /// Uniform integer in `[0, n)`.
            pub fn below(&mut self, n: usize) -> usize {
                (self.next_u64() % n as u64) as usize
            }
            /// Standard normal (Box–Muller).
            pub fn normal(&mut self) -> f64 {
                let u1 = self.uniform().max(1e-15);
                let u2 = self.uniform();
                (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
            }
        }

        impl NullSeed {
            /// A fresh model, torch-matching init distributions: embeddings `N(0,1)`, linears
            /// `U(±1/√fan_in)`, gains 1. SAME `seed` ⇒ identical init across modes (the triple discipline).
            pub fn new(cfg: NullSeedCfg, mode: Mode, seed: u64) -> NullSeed {
                let np = cfg.n_params();
                let mut rng = Rng(seed | 1);
                let mut p = vec![0f32; np];
                let c = cfg.n_embd;
                for v in p[cfg.tok_off()..cfg.tok_off() + cfg.vocab * c].iter_mut() {
                    *v = rng.normal() as f32;
                }
                for v in p[cfg.pos_off()..cfg.pos_off() + cfg.block * c].iter_mut() {
                    *v = rng.normal() as f32;
                }
                for l in 0..cfg.n_layer {
                    let (g1, g2, qkv, proj, up, down) = cfg.loff(l);
                    for v in p[g1..g1 + c].iter_mut() {
                        *v = 1.0;
                    }
                    for v in p[g2..g2 + c].iter_mut() {
                        *v = 1.0;
                    }
                    for (off, len, fan_in) in [
                        (qkv, 3 * c * c, c),
                        (proj, c * c, c),
                        (up, 4 * c * c, c),
                        (down, 4 * c * c, 4 * c),
                    ] {
                        let bound = 1.0 / (fan_in as f64).sqrt();
                        for v in p[off..off + len].iter_mut() {
                            *v = ((rng.uniform() * 2.0 - 1.0) * bound) as f32;
                        }
                    }
                }
                for v in p[cfg.gf_off()..cfg.gf_off() + c].iter_mut() {
                    *v = 1.0;
                }
                let bound = 1.0 / (c as f64).sqrt();
                for v in p[cfg.head_off()..cfg.head_off() + cfg.vocab * c].iter_mut() {
                    *v = ((rng.uniform() * 2.0 - 1.0) * bound) as f32;
                }
                let deq = p.clone();
                NullSeed {
                    cfg,
                    mode,
                    p,
                    deq,
                    adam_m: vec![0f32; np],
                    adam_v: vec![0f32; np],
                    t: 0,
                    #[cfg(feature = "gpu")]
                    gpu: None,
                    #[cfg(feature = "gpu")]
                    gpu_tried: false,
                }
            }

            /// Set the head bias (the +B arm) — e.g. the train split's unigram log-prior
            /// `ln(count[v]/total)`, countlm's floor carried inside the head (`KFormReadout.lean`).
            pub fn set_head_bias(&mut self, bias: &[f32]) {
                assert!(self.cfg.has_bias, "cfg.has_bias must be set");
                let bo = self.cfg.bias_off();
                self.p[bo..bo + self.cfg.vocab].copy_from_slice(bias);
                self.deq[bo..bo + self.cfg.vocab].copy_from_slice(bias);
            }

            /// Re-quantize `deq` from the float shadow (per step / before eval): copy `p`, then apply the
            /// mode's dequant on the quantized ranges. Returns nothing; scales are re-derived on export.
            pub fn refresh(&mut self) {
                self.deq.copy_from_slice(&self.p);
                match self.mode {
                    Mode::Fp => {}
                    Mode::Int4 => {
                        for (off, len) in self.cfg.quant_ranges() {
                            int4_dequant(&self.p[off..off + len], &mut self.deq[off..off + len]);
                        }
                    }
                    Mode::Ternary | Mode::TernaryA8 => {
                        for (off, len) in self.cfg.quant_ranges() {
                            ternary_dequant(&self.p[off..off + len], &mut self.deq[off..off + len]);
                        }
                    }
                }
            }

            /// Force the three GEMMs onto the GPU, buffers sized for `m = bsz·block` rows. `Err` = device
            /// bring-up failed (caller falls back to CPU). Bypasses the `NS_GPU` env gate — the direct
            /// handle the correctness check uses to put one model on GPU and another on CPU in one process.
            #[cfg(feature = "gpu")]
            pub fn enable_gpu(&mut self, m: usize) -> Result<(), String> {
                let g = crate::arch::nullseed::gpu::GpuOffload::new(&self.cfg, m)?;
                self.gpu = Some(std::cell::RefCell::new(g));
                self.gpu_tried = true;
                Ok(())
            }

            /// Lazily route to the GPU when `NS_GPU=1` (once — a failed bring-up is not retried). Prints a
            /// single line on success or on the graceful fallback.
            #[cfg(feature = "gpu")]
            fn maybe_init_gpu(&mut self, m: usize) {
                if self.gpu_tried {
                    return;
                }
                self.gpu_tried = true;
                if std::env::var("NS_GPU").ok().as_deref() != Some("1") {
                    return;
                }
                match crate::arch::nullseed::gpu::GpuOffload::new(&self.cfg, m) {
                    Ok(g) => {
                        eprintln!("NS_GPU: offloading the 3 GEMMs to {}", g.device_name());
                        self.gpu = Some(std::cell::RefCell::new(g));
                    }
                    Err(e) => eprintln!("NS_GPU=1 but GPU unavailable ({e}); running on CPU"),
                }
            }

            /// `gemm_nt` — GPU when the offload is live, else the CPU kernel.
            #[inline]
            fn mm_nt(&self, a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
                #[cfg(feature = "gpu")]
                if let Some(g) = &self.gpu {
                    g.borrow_mut().gemm_nt(a, b, out, m, n, k);
                    return;
                }
                gemm_nt(a, b, out, m, n, k);
            }

            /// `gemm_nn` — GPU when the offload is live, else the CPU kernel.
            #[inline]
            fn mm_nn(&self, a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, l: usize) {
                #[cfg(feature = "gpu")]
                if let Some(g) = &self.gpu {
                    g.borrow_mut().gemm_nn(a, b, out, m, n, l);
                    return;
                }
                gemm_nn(a, b, out, m, n, l);
            }

            /// `gemm_tn_add` — GPU when the offload is live, else the CPU kernel.
            #[inline]
            fn mm_tn_add(
                &self,
                a: &[f32],
                b: &[f32],
                out: &mut [f32],
                m: usize,
                n: usize,
                k: usize,
            ) {
                #[cfg(feature = "gpu")]
                if let Some(g) = &self.gpu {
                    g.borrow_mut().gemm_tn_add(a, b, out, m, n, k);
                    return;
                }
                gemm_tn_add(a, b, out, m, n, k);
            }

            /// Forward pass over a batch (`idx.len() = bsz·block` tokens, row-major sequences). Fills the
            /// caches in `w`; with `targets` returns the mean nll (nats) and leaves `dlogits` in
            /// `w.logits` when `want_grad`.
            fn forward(
                &self,
                w: &mut Work,
                idx: &[usize],
                targets: Option<&[usize]>,
                want_grad: bool,
            ) -> f64 {
                let cfg = self.cfg;
                let (c, h, ll, v) = (cfg.n_embd, cfg.n_head, cfg.n_layer, cfg.vocab);
                let hd = c / h;
                let t_len = cfg.block;
                let m = idx.len();
                let bsz = m / t_len;
                debug_assert_eq!(bsz * t_len, m);
                let a8 = self.mode.acts_int8();
                let deq = &self.deq;
                // embed: x0 = tok[idx] + pos[t]
                {
                    let x0 = &mut w.x[0];
                    let xptr = SendPtr(x0.as_mut_ptr());
                    let (toff, poff) = (cfg.tok_off(), cfg.pos_off());
                    par_range(m, 16, |r0, r1| {
                        for r in r0..r1 {
                            let orow =
                                unsafe { std::slice::from_raw_parts_mut(xptr.add(r * c), c) };
                            let tr = &deq[toff + idx[r] * c..][..c];
                            let pr = &deq[poff + (r % t_len) * c..][..c];
                            for j in 0..c {
                                orow[j] = tr[j] + pr[j];
                            }
                        }
                    });
                }
                for l in 0..ll {
                    let (g1, g2, qkv, proj, up, down) = cfg.loff(l);
                    let (xin, rest) = w.x.split_at_mut(l + 1);
                    let xin = &xin[l];
                    let xout = &mut rest[0];
                    rmsnorm_fwd(xin, &deq[g1..g1 + c], &mut w.h1[l], &mut w.r1[l], m, c);
                    if a8 {
                        a8_quant(&mut w.h1[l], m, c);
                    }
                    self.mm_nt(
                        &w.h1[l],
                        &deq[qkv..qkv + 3 * c * c],
                        &mut w.qkv[l],
                        m,
                        3 * c,
                        c,
                    );
                    attention_fwd(&w.qkv[l], &mut w.probs[l], &mut w.att[l], bsz, t_len, h, hd);
                    if a8 {
                        a8_quant(&mut w.att[l], m, c);
                    }
                    self.mm_nt(&w.att[l], &deq[proj..proj + c * c], &mut w.tmp, m, c, c);
                    add(xin, &w.tmp[..m * c], &mut w.xmid[l]);
                    rmsnorm_fwd(
                        &w.xmid[l],
                        &deq[g2..g2 + c],
                        &mut w.h2[l],
                        &mut w.r2[l],
                        m,
                        c,
                    );
                    if a8 {
                        a8_quant(&mut w.h2[l], m, c);
                    }
                    self.mm_nt(
                        &w.h2[l],
                        &deq[up..up + 4 * c * c],
                        &mut w.up[l],
                        m,
                        4 * c,
                        c,
                    );
                    silu_fwd(&w.up[l], &mut w.s[l]);
                    if a8 {
                        a8_quant(&mut w.s[l], m, 4 * c);
                    }
                    self.mm_nt(
                        &w.s[l],
                        &deq[down..down + 4 * c * c],
                        &mut w.tmp,
                        m,
                        c,
                        4 * c,
                    );
                    add(&w.xmid[l], &w.tmp[..m * c], xout);
                }
                let gf = cfg.gf_off();
                rmsnorm_fwd(&w.x[ll], &deq[gf..gf + c], &mut w.hf, &mut w.rf, m, c);
                self.mm_nt(
                    &w.hf,
                    &deq[cfg.head_off()..cfg.head_off() + v * c],
                    &mut w.logits,
                    m,
                    v,
                    c,
                );
                if cfg.has_bias {
                    let bias = &deq[cfg.bias_off()..cfg.bias_off() + v];
                    let lptr = SendPtr(w.logits.as_mut_ptr());
                    par_range(m, 16, |r0, r1| {
                        for r in r0..r1 {
                            let lr = unsafe { std::slice::from_raw_parts_mut(lptr.add(r * v), v) };
                            axpy(1.0, bias, lr);
                        }
                    });
                }
                match targets {
                    Some(tg) => ce_fwd_bwd(&mut w.logits, tg, m, v, want_grad),
                    None => 0.0,
                }
            }

            /// Backward pass (assumes `forward(.., want_grad=true)` just ran: `w.logits` holds `dlogits`).
            /// Accumulates into `w.grad` (caller zeroes it). Gradients land on the FLOAT SHADOW — the STE:
            /// `dX` flows through the dequantized weights, `dW` is exact (`dYᵀ·X` at the forward's operands).
            fn backward(&self, w: &mut Work, idx: &[usize]) {
                let cfg = self.cfg;
                let (c, h, ll, v) = (cfg.n_embd, cfg.n_head, cfg.n_layer, cfg.vocab);
                let hd = c / h;
                let t_len = cfg.block;
                let m = idx.len();
                let bsz = m / t_len;
                let deq = &self.deq;
                let g = &mut w.grad;
                // head: logits = hf·Wᵀ (+ bias): dbias = Σ_rows dlogits
                let ho = cfg.head_off();
                if cfg.has_bias {
                    let bo = cfg.bias_off();
                    for r in 0..m {
                        axpy(1.0, &w.logits[r * v..(r + 1) * v], &mut g[bo..bo + v]);
                    }
                }
                self.mm_tn_add(&w.logits, &w.hf, &mut g[ho..ho + v * c], m, v, c);
                self.mm_nn(&w.logits, &deq[ho..ho + v * c], &mut w.dh, m, c, v);
                let gf = cfg.gf_off();
                w.dx[..m * c].fill(0.0);
                {
                    let (gs, _) = g.split_at_mut(gf + c);
                    rmsnorm_bwd(
                        &w.dh[..m * c],
                        &w.x[ll],
                        &deq[gf..gf + c],
                        &w.rf,
                        &mut w.dx,
                        &mut gs[gf..gf + c],
                        m,
                        c,
                    );
                }
                for l in (0..ll).rev() {
                    let (g1o, g2o, qkvo, projo, upo, downo) = cfg.loff(l);
                    // xout = xmid + s·Wdownᵀ : dx is d(xout); residual passes dx to xmid.
                    self.mm_tn_add(
                        &w.dx,
                        &w.s[l],
                        &mut g[downo..downo + 4 * c * c],
                        m,
                        c,
                        4 * c,
                    );
                    self.mm_nn(
                        &w.dx,
                        &deq[downo..downo + 4 * c * c],
                        &mut w.ds,
                        m,
                        4 * c,
                        c,
                    );
                    silu_bwd(&mut w.ds[..m * 4 * c], &w.up[l]);
                    self.mm_tn_add(&w.ds, &w.h2[l], &mut g[upo..upo + 4 * c * c], m, 4 * c, c);
                    self.mm_nn(&w.ds, &deq[upo..upo + 4 * c * c], &mut w.dh, m, c, 4 * c);
                    rmsnorm_bwd(
                        &w.dh[..m * c],
                        &w.xmid[l],
                        &deq[g2o..g2o + c],
                        &w.r2[l],
                        &mut w.dx,
                        &mut g[g2o..g2o + c],
                        m,
                        c,
                    );
                    // xmid = xin + att·Wprojᵀ : dx now d(xmid); residual passes to xin.
                    self.mm_tn_add(&w.dx, &w.att[l], &mut g[projo..projo + c * c], m, c, c);
                    self.mm_nn(&w.dx, &deq[projo..projo + c * c], &mut w.datt, m, c, c);
                    w.dqkv[..m * 3 * c].fill(0.0);
                    attention_bwd(
                        &w.datt,
                        &w.probs[l],
                        &w.qkv[l],
                        &mut w.dp,
                        &mut w.dqkv,
                        bsz,
                        t_len,
                        h,
                        hd,
                    );
                    self.mm_tn_add(
                        &w.dqkv,
                        &w.h1[l],
                        &mut g[qkvo..qkvo + 3 * c * c],
                        m,
                        3 * c,
                        c,
                    );
                    self.mm_nn(
                        &w.dqkv,
                        &deq[qkvo..qkvo + 3 * c * c],
                        &mut w.dh,
                        m,
                        c,
                        3 * c,
                    );
                    rmsnorm_bwd(
                        &w.dh[..m * c],
                        &w.x[l],
                        &deq[g1o..g1o + c],
                        &w.r1[l],
                        &mut w.dx,
                        &mut g[g1o..g1o + c],
                        m,
                        c,
                    );
                }
                // embed backward: serial scatter (repeated tokens collide — keep the order fixed).
                let (toff, poff) = (cfg.tok_off(), cfg.pos_off());
                for r in 0..m {
                    let dxr = &w.dx[r * c..(r + 1) * c];
                    axpy(1.0, dxr, &mut g[toff + idx[r] * c..][..c]);
                    axpy(1.0, dxr, &mut g[poff + (r % t_len) * c..][..c]);
                }
            }

            /// One training step: refresh the dequant, forward, backward, AdamW. Returns the batch mean
            /// nll (nats) — the spec's train loss.
            pub fn step(&mut self, w: &mut Work, idx: &[usize], targets: &[usize], lr: f32) -> f64 {
                #[cfg(feature = "gpu")]
                self.maybe_init_gpu(idx.len());
                #[cfg(not(feature = "gpu"))]
                warn_gpu_feature_off();
                self.refresh();
                let loss = self.forward(w, idx, Some(targets), true);
                w.grad.fill(0.0);
                self.backward(w, idx);
                // Global-norm gradient clipping (NS_CLIP, default 1.0; 0 disables) — the late-training spike
                // (a batch's gradient explodes and AdamW's un-clipped step blows the fp shadow past the trit
                // scale, so the STE snaps a whole tensor and val jumps above the unigram floor) is a gradient
                // spike; clipping the global norm to `clip` caps the step magnitude at the source. Cheaper and
                // more targeted than lr decay alone, and it composes with the harness's cosine schedule.
                let clip = std::env::var("NS_CLIP")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(1.0);
                if clip > 0.0 {
                    let sumsq: f64 = w.grad.iter().map(|&g| (g as f64) * (g as f64)).sum();
                    let gnorm = sumsq.sqrt() as f32;
                    if gnorm > clip {
                        let scale = clip / (gnorm + 1e-6);
                        for g in w.grad.iter_mut() {
                            *g *= scale;
                        }
                    }
                }
                if use_muon() {
                    self.muon(w, lr);
                } else {
                    self.adamw(w, lr);
                }
                loss
            }

            /// Forward-only mean nll (nats) on a batch; the caller must have called [`NullSeed::refresh`].
            pub fn eval_loss(&self, w: &mut Work, idx: &[usize], targets: &[usize]) -> f64 {
                self.forward(w, idx, Some(targets), false)
            }

            /// Run the forward and return the final-norm hidden states `hf` (`[m, C]`) — the RidgeFold
            /// adapter's input surface. Caller must have called [`NullSeed::refresh`].
            pub fn hidden<'w>(&self, w: &'w mut Work, idx: &[usize]) -> &'w [f32] {
                self.forward(w, idx, None, false);
                let m = idx.len();
                &w.hf[..m * self.cfg.n_embd]
            }

            /// AdamW (torch defaults: β₁ 0.9, β₂ 0.999, ε 1e-8; weight_decay 0 as the spec runs it).
            fn adamw(&mut self, w: &Work, lr: f32) {
                self.t += 1;
                self.adamw_range(w, 0, self.p.len(), lr);
            }

            /// AdamW restricted to the parameter range `[lo, hi)` — the per-coordinate diagonal step. Uses the
            /// current `self.t` for bias correction (the caller increments `t` once per optimizer step). Muon
            /// drives this over the COMPLEMENT of its 2D matrices (the norm gains, lm head, bias).
            fn adamw_range(&mut self, w: &Work, lo: usize, hi: usize, lr: f32) {
                let bc1 = 1.0 - 0.9f64.powi(self.t as i32) as f32;
                let bc2 = 1.0 - 0.999f64.powi(self.t as i32) as f32;
                let (pptr, mptr, vptr) = (
                    SendPtr(self.p.as_mut_ptr()),
                    SendPtr(self.adam_m.as_mut_ptr()),
                    SendPtr(self.adam_v.as_mut_ptr()),
                );
                let grad = &w.grad;
                par_range(hi - lo, 1 << 14, |i0, i1| {
                    let p = unsafe { std::slice::from_raw_parts_mut(pptr.add(lo + i0), i1 - i0) };
                    let mm = unsafe { std::slice::from_raw_parts_mut(mptr.add(lo + i0), i1 - i0) };
                    let vv = unsafe { std::slice::from_raw_parts_mut(vptr.add(lo + i0), i1 - i0) };
                    for (j, gi) in grad[lo + i0..lo + i1].iter().enumerate() {
                        mm[j] = 0.9 * mm[j] + 0.1 * gi;
                        vv[j] = 0.999 * vv[j] + 0.001 * gi * gi;
                        p[j] -= lr * (mm[j] / bc1) / ((vv[j] / bc2).sqrt() + 1e-8);
                    }
                });
            }

            /// **Native whitening optimizer (Muon), `NS_OPT=muon`.** Each 2D hidden matrix (`muon_mats`) gets a
            /// SPECTRAL-whitened momentum step: `B ← μB+G`, `O = newton_schulz(B) ≈ (BBᵀ)^{-1/2}B` (unit singular
            /// values), `W ← W − lr·scale·O` with `scale = 0.2·√max(m,n)` (RMS-match to AdamW, Moonshot). Because
            /// the step has unit spectral norm by construction, its magnitude is GEOMETRIC not statistical — the
            /// early-overshoot that forces AdamW's warmup is structurally absent (fixes the fixed-lr divergence at
            /// its root, no warmup/decay hacks). The whitening is the fold's own inverse-sqrt (`zcaMatrix`) in its
            /// matmul-only form, applied to the gradient. 1D params keep AdamW. Momentum reuses `adam_m` (disjoint
            /// ranges). NOTE: the STE keeps fp master weights, so whitening runs on fp grads (the low-bit
            /// directional-noise-amplification risk is limited to the fp shadow, not the trits).
            fn muon(&mut self, w: &Work, lr: f32) {
                self.t += 1;
                const MU: f32 = 0.95;
                let mats = self.cfg.muon_mats();
                for &(off, mrow, ncol) in &mats {
                    let len = mrow * ncol;
                    {
                        let g = &w.grad[off..off + len];
                        let bmom = &mut self.adam_m[off..off + len];
                        for (bm, &gi) in bmom.iter_mut().zip(g) {
                            *bm = MU * *bm + gi;
                        }
                    }
                    let o = newton_schulz(&self.adam_m[off..off + len], mrow, ncol);
                    let scale = lr * 0.2 * (mrow.max(ncol) as f32).sqrt();
                    for (pi, &oi) in self.p[off..off + len].iter_mut().zip(&o) {
                        *pi -= scale * oi;
                    }
                }
                // AdamW over the COMPLEMENT (norm gains, lm head, bias) — the gaps around the 2D ranges.
                let np = self.p.len();
                let mut ranges: Vec<(usize, usize)> =
                    mats.iter().map(|&(o, m, n)| (o, o + m * n)).collect();
                ranges.sort_unstable();
                let mut cur = 0usize;
                for (rlo, rhi) in ranges {
                    if cur < rlo {
                        self.adamw_range(w, cur, rlo, lr);
                    }
                    cur = rhi;
                }
                if cur < np {
                    self.adamw_range(w, cur, np, lr);
                }
            }

            /// Loss via a full fp-precision copy of the current parameters — the finite-difference surface
            /// for `grad_check` (refreshes internally).
            #[cfg(test)]
            fn loss_at(&mut self, w: &mut Work, idx: &[usize], targets: &[usize]) -> f64 {
                self.refresh();
                self.forward(w, idx, Some(targets), false)
            }

            /// Serialize the trained model to the `.nsd` artifact: magic `NSD2`, config words, flags
            /// (`2`=ternary, `3`=ternary-a8, `|0x100` when the +B bias arm is present), the vocab chars,
            /// then the tensors in layout order — fp tensors raw f32, each quantized tensor as
            /// `scale: f32` + trits as `i8` (the stored 1.58-bit body; scale re-derived by absmean) — then an
            /// FNV-1a 64 trailer of every preceding byte ([`crate::integrity`]; the pre-trailer `NSD1` has the
            /// same layout without it and still loads, as [`Integrity::Unchecked`]).
            ///
            /// Only a model whose forward already runs on the ternary body (`Mode::Ternary`, `TernaryA8`) is
            /// written: that body IS the model, so save then load reproduces it exactly. An `Fp` or `Int4`
            /// model would be ternarised on the way out and reload as a DIFFERENT model, so it is refused
            /// with an `InvalidInput` error; use [`NullSeed::save_state`] to keep it exactly, or
            /// [`NullSeed::save_nsd_ternarised`] to ask for the lossy export by name.
            pub fn save_nsd(&self, chars: &[u8], path: &str) -> std::io::Result<()> {
                std::fs::write(path, self.nsd_bytes(chars)?)
            }

            /// The bytes [`NullSeed::save_nsd`] writes (same refusal of non-ternary models), in memory.
            pub fn nsd_bytes(&self, chars: &[u8]) -> std::io::Result<Vec<u8>> {
                if !matches!(self.mode, Mode::Ternary | Mode::TernaryA8) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!(
                            "save_nsd: a {:?} model would be ternarised and reload as a different model; \
                             use save_state, or save_nsd_ternarised to export the lossy ternary body",
                            self.mode
                        ),
                    ));
                }
                self.nsd_bytes_ternarised(chars)
            }

            /// [`NullSeed::save_nsd`] for ANY mode: quantizes the four matvec tensors of each layer to trits
            /// whatever the model trained in. For a ternary model that is exactly `save_nsd`; for an
            /// `Fp`/`Int4` model it is a lossy export (the loaded model differs from this one) and is only
            /// available under this explicit name.
            pub fn save_nsd_ternarised(&self, chars: &[u8], path: &str) -> std::io::Result<()> {
                std::fs::write(path, self.nsd_bytes_ternarised(chars)?)
            }

            /// The bytes [`NullSeed::save_nsd_ternarised`] writes, in memory.
            pub fn nsd_bytes_ternarised(&self, chars: &[u8]) -> std::io::Result<Vec<u8>> {
                let cfg = self.cfg;
                if chars.len() != cfg.vocab {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!(
                            "save_nsd: {} vocab chars for a vocab of {}",
                            chars.len(),
                            cfg.vocab
                        ),
                    ));
                }
                let c = cfg.n_embd;
                let mut out: Vec<u8> = Vec::new();
                out.extend_from_slice(b"NSD2");
                for v in [cfg.vocab, cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.block] {
                    out.extend_from_slice(&(v as u32).to_le_bytes());
                }
                let flags = if self.mode == Mode::TernaryA8 {
                    3u32
                } else {
                    2u32
                } | if cfg.has_bias { 0x100 } else { 0 };
                out.extend_from_slice(&flags.to_le_bytes());
                out.extend_from_slice(chars);
                let put = |out: &mut Vec<u8>, s: &[f32]| {
                    for &v in s {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                };
                put(
                    &mut out,
                    &self.p[cfg.tok_off()..cfg.tok_off() + cfg.vocab * c],
                );
                put(
                    &mut out,
                    &self.p[cfg.pos_off()..cfg.pos_off() + cfg.block * c],
                );
                for l in 0..cfg.n_layer {
                    let (g1, g2, qkv, proj, up, down) = cfg.loff(l);
                    put(&mut out, &self.p[g1..g1 + c]);
                    put(&mut out, &self.p[g2..g2 + c]);
                    for (off, len) in [
                        (qkv, 3 * c * c),
                        (proj, c * c),
                        (up, 4 * c * c),
                        (down, 4 * c * c),
                    ] {
                        let w = &self.p[off..off + len];
                        let scale = ((w.iter().map(|&v| f64::from(v.abs())).sum::<f64>()
                            / len as f64) as f32)
                            .max(1e-5);
                        out.extend_from_slice(&scale.to_le_bytes());
                        out.extend(trits_of(w, scale).iter().map(|&t| t as u8));
                    }
                }
                put(&mut out, &self.p[cfg.gf_off()..cfg.gf_off() + c]);
                put(
                    &mut out,
                    &self.p[cfg.head_off()..cfg.head_off() + cfg.vocab * c],
                );
                if cfg.has_bias {
                    put(
                        &mut out,
                        &self.p[cfg.bias_off()..cfg.bias_off() + cfg.vocab],
                    );
                }
                crate::integrity::seal(&mut out);
                Ok(out)
            }

            /// Load a `.nsd` artifact: returns the model with `p = deq =` the EXACT dequantized weights
            /// (`trit·scale` — zero residual) and the vocab chars. The float shadow is not stored, so a
            /// loaded model is frozen: do NOT `step`/`refresh` it (plain-ternary artifacts load as
            /// `Mode::Fp`; a8 artifacts keep `Mode::TernaryA8` so the activation fake-quant still runs).
            pub fn load_nsd(path: &str) -> std::io::Result<(NullSeed, Vec<u8>)> {
                NullSeed::load_nsd_checked(path).map(|(m, chars, _)| (m, chars))
            }

            /// [`NullSeed::load_nsd`] plus the [`Integrity`] verdict: `Verified` for an `NSD2` whose trailer
            /// matched, `Unchecked` for an old `NSD1` (structure validated, payload bytes not).
            pub fn load_nsd_checked(path: &str) -> std::io::Result<(NullSeed, Vec<u8>, Integrity)> {
                NullSeed::nsd_from_bytes_checked(&std::fs::read(path)?)
            }

            /// Parse an `NSD1`/`NSD2` artifact already in memory. Never panics and never allocates more than
            /// the input backs: an `NSD2` trailer is checked before any header word is trusted, and in both
            /// versions the geometry words are turned into the exact byte length they imply (in `u128`, so
            /// nothing wraps) and that must equal the bytes present before the parameter vector is allocated.
            pub fn nsd_from_bytes_checked(
                bytes: &[u8],
            ) -> std::io::Result<(NullSeed, Vec<u8>, Integrity)> {
                use crate::integrity::{invalid, unseal, Rd};
                let (body, how) = if bytes.starts_with(b"NSD2") {
                    (
                        unseal(bytes, "NSD2 artifact").map_err(invalid)?,
                        Integrity::Verified,
                    )
                } else if bytes.starts_with(b"NSD1") {
                    (bytes, Integrity::Unchecked)
                } else {
                    return Err(invalid("not an NSD1/NSD2 artifact".to_string()));
                };
                let parse = || -> Result<(NullSeed, Vec<u8>), String> {
                    let mut r = Rd::new(body);
                    r.skip(4, "magic")?;
                    let mut word = |f: &str| r.u32(f).map(|w| w as usize);
                    let (vocab, n_layer, n_head) =
                        (word("vocab")?, word("n_layer")?, word("n_head")?);
                    let (n_embd, block, flags) = (word("n_embd")?, word("block")?, word("flags")?);
                    let cfg = NullSeedCfg {
                        vocab,
                        n_layer,
                        n_head,
                        n_embd,
                        block,
                        has_bias: flags & 0x100 != 0,
                    };
                    if !matches!(flags & !0x100, 2 | 3) {
                        return Err(format!("unknown flags {flags:#x}"));
                    }
                    let mode = if flags & 0xff == 3 {
                        Mode::TernaryA8
                    } else {
                        Mode::Fp
                    };
                    if vocab == 0
                        || n_head == 0
                        || n_embd % n_head != 0
                        || n_embd > 1 << 16
                        || vocab > 1 << 24
                        || block > 1 << 20
                        || n_layer > 1 << 10
                    {
                        return Err(format!(
                            "implausible geometry: vocab={vocab}, n_layer={n_layer}, n_head={n_head}, n_embd={n_embd}, block={block}"
                        ));
                    }
                    // the bytes the geometry implies (u128: every factor is bounded above, so no wrap)
                    let (v, c, t, l) = (
                        vocab as u128,
                        n_embd as u128,
                        block as u128,
                        n_layer as u128,
                    );
                    let need = v
                        + 4 * (v * c + t * c)
                        + l * (8 * c + 16 + 12 * c * c)
                        + 4 * c
                        + 4 * v * c
                        + if cfg.has_bias { 4 * v } else { 0 };
                    if need != r.remaining() as u128 {
                        return Err(format!(
                            "geometry implies {need} bytes after the header, {} present",
                            r.remaining()
                        ));
                    }
                    let chars = r.take(vocab, "vocab chars")?.to_vec();
                    let mut p = vec![0f32; cfg.n_params()];
                    let c = n_embd;
                    let take_f32 = |r: &mut Rd,
                                    p: &mut [f32],
                                    off: usize,
                                    len: usize,
                                    f: &str|
                     -> Result<(), String> {
                        p[off..off + len].copy_from_slice(&r.f32s(len, f)?);
                        Ok(())
                    };
                    take_f32(&mut r, &mut p, cfg.tok_off(), vocab * c, "token embedding")?;
                    take_f32(
                        &mut r,
                        &mut p,
                        cfg.pos_off(),
                        block * c,
                        "position embedding",
                    )?;
                    for l in 0..n_layer {
                        let (g1, g2, qkv, proj, up, down) = cfg.loff(l);
                        take_f32(&mut r, &mut p, g1, c, "norm gain 1")?;
                        take_f32(&mut r, &mut p, g2, c, "norm gain 2")?;
                        for (off, len) in [
                            (qkv, 3 * c * c),
                            (proj, c * c),
                            (up, 4 * c * c),
                            (down, 4 * c * c),
                        ] {
                            let scale = r.f32("tensor scale")?;
                            let src = r.take(len, "trits")?;
                            for (i, &b) in src.iter().enumerate() {
                                p[off + i] = f32::from(b as i8) * scale;
                            }
                        }
                    }
                    take_f32(&mut r, &mut p, cfg.gf_off(), c, "final norm gain")?;
                    take_f32(&mut r, &mut p, cfg.head_off(), vocab * c, "head")?;
                    if cfg.has_bias {
                        take_f32(&mut r, &mut p, cfg.bias_off(), vocab, "head bias")?;
                    }
                    r.finish("NSD artifact")?;
                    let np = p.len();
                    let deq = p.clone();
                    Ok((
                        NullSeed {
                            cfg,
                            mode,
                            p,
                            deq,
                            adam_m: vec![0f32; np],
                            adam_v: vec![0f32; np],
                            t: 0,
                            #[cfg(feature = "gpu")]
                            gpu: None,
                            #[cfg(feature = "gpu")]
                            gpu_tried: false,
                        },
                        chars,
                    ))
                };
                let (m, chars) = parse().map_err(invalid)?;
                Ok((m, chars, how))
            }

            /// Serialize EVERYTHING the trainer owns for an exact resume: the float shadow `p`, both AdamW
            /// moments, the step counter `t` and the mode. [`NullSeed::save_nsd`] cannot do this — it stores
            /// the ternary-quantised body only (no shadow, no moments, no `t`), so a run reloaded from it is
            /// a different optimizer state. Layout (little-endian): magic `NSS1`, `vocab, n_layer, n_head,
            /// n_embd, block, has_bias, mode` as `u32`, `t` as `u64`, then `p`, `adam_m`, `adam_v` as raw `f32`,
            /// then an FNV-1a 64 of every preceding byte so a flipped or missing byte is an error, not a model.
            /// What the CALLER owns (data RNG, data cursor, lr-schedule position) is not here; it must be saved
            /// beside this blob (`examples/qualify.rs` carries them in its checkpoint file).
            pub fn save_state(&self) -> Vec<u8> {
                let cfg = self.cfg;
                let mut out: Vec<u8> = Vec::with_capacity(40 + 12 * self.p.len() + 8);
                out.extend_from_slice(b"NSS1");
                let mode = match self.mode {
                    Mode::Fp => 0u32,
                    Mode::Int4 => 1,
                    Mode::Ternary => 2,
                    Mode::TernaryA8 => 3,
                };
                for v in [cfg.vocab, cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.block] {
                    out.extend_from_slice(&(v as u32).to_le_bytes());
                }
                out.extend_from_slice(&u32::from(cfg.has_bias).to_le_bytes());
                out.extend_from_slice(&mode.to_le_bytes());
                out.extend_from_slice(&self.t.to_le_bytes());
                for s in [&self.p, &self.adam_m, &self.adam_v] {
                    for &v in s.iter() {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                let h = fnv1a64(&out);
                out.extend_from_slice(&h.to_le_bytes());
                out
            }

            /// The inverse of [`NullSeed::save_state`]: a trainer in exactly the saved state (`deq` is
            /// re-derived by the next `step`/`refresh`). Verifies the trailing hash and the exact length
            /// implied by the geometry (checked arithmetic, so a corrupt header cannot request a huge
            /// allocation) before it allocates anything; any damage is an `Err`, never a partial model.
            pub fn load_state(bytes: &[u8]) -> std::io::Result<NullSeed> {
                let bad =
                    |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
                if bytes.len() < 48 || &bytes[..4] != b"NSS1" {
                    return Err(bad("not an NSS1 trainer state"));
                }
                let (body, tail) = bytes.split_at(bytes.len() - 8);
                if fnv1a64(body).to_le_bytes() != tail {
                    return Err(bad("NSS1 checksum mismatch (truncated or corrupt)"));
                }
                let word = |i: usize| {
                    u32::from_le_bytes(body[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize
                };
                let cfg = NullSeedCfg {
                    vocab: word(0),
                    n_layer: word(1),
                    n_head: word(2),
                    n_embd: word(3),
                    block: word(4),
                    has_bias: word(5) != 0,
                };
                let mode = match word(6) {
                    0 => Mode::Fp,
                    1 => Mode::Int4,
                    2 => Mode::Ternary,
                    3 => Mode::TernaryA8,
                    _ => return Err(bad("unknown mode")),
                };
                if cfg.vocab == 0
                    || cfg.n_head == 0
                    || cfg.n_embd % cfg.n_head != 0
                    || cfg.n_embd > 1 << 16
                    || cfg.vocab > 1 << 24
                    || cfg.block > 1 << 20
                    || cfg.n_layer > 1 << 10
                {
                    return Err(bad("implausible geometry"));
                }
                let t = u64::from_le_bytes(body[32..40].try_into().unwrap());
                let np = cfg.n_params();
                if body.len() != 40 + 12 * np {
                    return Err(bad("length does not match the geometry"));
                }
                let take = |k: usize| -> Vec<f32> {
                    body[40 + 4 * np * k..40 + 4 * np * (k + 1)]
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect()
                };
                let p = take(0);
                let deq = p.clone();
                Ok(NullSeed {
                    cfg,
                    mode,
                    p,
                    deq,
                    adam_m: take(1),
                    adam_v: take(2),
                    t,
                    #[cfg(feature = "gpu")]
                    gpu: None,
                    #[cfg(feature = "gpu")]
                    gpu_tried: false,
                })
            }
        }

        /// FNV-1a 64 — the integrity hash of the `NSS1` trainer state (corruption detection, not security).
        fn fnv1a64(b: &[u8]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &x in b {
                h = (h ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }

        // ── the batch workspace ─────────────────────────────────────────────────────────────────────────

        /// All forward/backward buffers for a fixed `(cfg, bsz)` — allocated once, reused every step.
        pub struct Work {
            /// Layer-boundary activations: `x[0]` = embed out, `x[l+1]` = layer `l` out. `[m·C]` each.
            x: Vec<Vec<f32>>,
            h1: Vec<Vec<f32>>,
            xmid: Vec<Vec<f32>>,
            h2: Vec<Vec<f32>>,
            att: Vec<Vec<f32>>,
            qkv: Vec<Vec<f32>>,
            probs: Vec<Vec<f32>>,
            up: Vec<Vec<f32>>,
            s: Vec<Vec<f32>>,
            r1: Vec<Vec<f32>>,
            r2: Vec<Vec<f32>>,
            hf: Vec<f32>,
            rf: Vec<f32>,
            logits: Vec<f32>,
            tmp: Vec<f32>,
            dx: Vec<f32>,
            dh: Vec<f32>,
            datt: Vec<f32>,
            dqkv: Vec<f32>,
            ds: Vec<f32>,
            dp: Vec<f32>,
            /// The parameter gradient (float-shadow surface), `n_params` long.
            pub grad: Vec<f32>,
        }

        impl Work {
            /// Buffers for `bsz` sequences of `cfg.block` tokens.
            pub fn new(cfg: &NullSeedCfg, bsz: usize) -> Work {
                let (c, ll, v, h) = (cfg.n_embd, cfg.n_layer, cfg.vocab, cfg.n_head);
                let m = bsz * cfg.block;
                let zl = |n: usize| (0..ll).map(|_| vec![0f32; n]).collect::<Vec<_>>();
                Work {
                    x: (0..=ll).map(|_| vec![0f32; m * c]).collect(),
                    h1: zl(m * c),
                    xmid: zl(m * c),
                    h2: zl(m * c),
                    att: zl(m * c),
                    qkv: zl(m * 3 * c),
                    probs: zl(bsz * h * cfg.block * cfg.block),
                    up: zl(m * 4 * c),
                    s: zl(m * 4 * c),
                    r1: zl(m),
                    r2: zl(m),
                    hf: vec![0f32; m * c],
                    rf: vec![0f32; m],
                    logits: vec![0f32; m * v],
                    tmp: vec![0f32; m * c],
                    dx: vec![0f32; m * c],
                    dh: vec![0f32; m * c],
                    datt: vec![0f32; m * c],
                    dqkv: vec![0f32; m * 3 * c],
                    ds: vec![0f32; m * 4 * c],
                    dp: vec![0f32; bsz * h * cfg.block * cfg.block],
                    grad: vec![0f32; cfg.n_params()],
                }
            }
        }

        // ── tests ───────────────────────────────────────────────────────────────────────────────────────

        #[cfg(test)]
        mod tests {
            use super::*;

            fn naive_gemm_nt(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
                let mut o = vec![0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        o[i * n + j] = (0..k).map(|kk| a[i * k + kk] * b[j * k + kk]).sum();
                    }
                }
                o
            }

            #[test]
            fn gemm_kernels_match_naive() {
                let mut rng = Rng(7);
                let (m, n, k) = (13, 9, 21);
                let a: Vec<f32> = (0..m * k).map(|_| rng.normal() as f32).collect();
                let b: Vec<f32> = (0..n * k).map(|_| rng.normal() as f32).collect();
                let mut o = vec![0f32; m * n];
                gemm_nt(&a, &b, &mut o, m, n, k);
                let re = naive_gemm_nt(&a, &b, m, n, k);
                for (x, y) in o.iter().zip(&re) {
                    assert!((x - y).abs() < 1e-4, "gemm_nt {x} vs {y}");
                }
                // gemm_nn: out[m,n] = a[m,l]·b[l,n] == naive with bᵀ
                let l = n;
                let n2 = k;
                let mut bt = vec![0f32; n2 * l]; // b as [l, n2]; its transpose [n2, l] row-major
                for i in 0..l {
                    for j in 0..n2 {
                        bt[j * l + i] = b[i * n2 + j];
                    }
                }
                let mut o2 = vec![0f32; m * n2];
                gemm_nn(&a[..m * l], &b, &mut o2, m, n2, l);
                let re2 = naive_gemm_nt(&a[..m * l], &bt, m, n2, l);
                for (x, y) in o2.iter().zip(&re2) {
                    assert!((x - y).abs() < 1e-4, "gemm_nn {x} vs {y}");
                }
                // gemm_tn_add: out[n,k] += aᵀ·b
                let mut o3 = vec![0f32; k * n]; // careful: a[m,k?]... use a as [m,n_a] with n_a=k? keep dims: a[m,k], b here [m,n]
                let bb: Vec<f32> = (0..m * n).map(|_| rng.normal() as f32).collect();
                gemm_tn_add(&a, &bb, &mut o3, m, k, n);
                for j in 0..k {
                    for kk in 0..n {
                        let want: f32 = (0..m).map(|i| a[i * k + j] * bb[i * n + kk]).sum();
                        let got = o3[j * n + kk];
                        assert!((got - want).abs() < 1e-4, "gemm_tn {got} vs {want}");
                    }
                }
            }

            /// `native_ternary_zero_residual` — the trit selection is a fixed point on a native-ternary
            /// tensor: quantizing `{−1,0,+1}·s` preserves the trit pattern exactly.
            #[test]
            fn ternary_native_fixed_point() {
                let s = 0.037f32;
                let trits: Vec<i8> = (0..97).map(|i| ((i * 7 + 3) % 3) as i8 - 1).collect();
                let w: Vec<f32> = trits.iter().map(|&t| f32::from(t) * s).collect();
                let mut deq = vec![0f32; w.len()];
                let scale = ternary_dequant(&w, &mut deq);
                let got = trits_of(&w, scale);
                assert_eq!(
                    got, trits,
                    "the NB select must be exact at the native trits"
                );
                // element exactness at the derived scale: deq = trit·scale with NO rounding residual
                for (d, &t) in deq.iter().zip(&trits) {
                    assert_eq!(
                        *d,
                        f32::from(t) * scale,
                        "zero residual at the trit·scale form"
                    );
                }
                // and the trit PATTERN is a fixed point of re-quantization (absmean shrinks by the
                // nonzero fraction, but |t|·n/nnz ≥ 1 keeps the NB select on the same trits)
                let mut deq2 = vec![0f32; w.len()];
                let s2 = ternary_dequant(&deq, &mut deq2);
                assert_eq!(
                    trits_of(&deq, s2),
                    trits,
                    "trit pattern stable under re-quantization"
                );
            }

            fn tiny() -> (NullSeedCfg, Vec<usize>, Vec<usize>) {
                let cfg = NullSeedCfg {
                    vocab: 11,
                    n_layer: 2,
                    n_head: 2,
                    n_embd: 16,
                    block: 8,
                    has_bias: true,
                };
                let mut rng = Rng(0x5eed);
                let idx: Vec<usize> = (0..2 * cfg.block).map(|_| rng.below(cfg.vocab)).collect();
                let tgt: Vec<usize> = (0..2 * cfg.block).map(|_| rng.below(cfg.vocab)).collect();
                (cfg, idx, tgt)
            }

            /// `save_state`/`load_state` carry everything a resume needs: a trainer reloaded from the blob and
            /// stepped on equals the one that never stopped, bit for bit (weights, both moments, `t`); and a
            /// truncated, flipped or empty blob is an error, not a model.
            #[test]
            fn state_roundtrip_resumes_exactly() {
                let (cfg, idx, tgt) = tiny();
                let mut a = NullSeed::new(cfg, Mode::Fp, 5);
                let mut w = Work::new(&cfg, 2);
                for _ in 0..3 {
                    a.step(&mut w, &idx, &tgt, 1e-2);
                }
                let blob = a.save_state();
                let mut b = NullSeed::load_state(&blob).unwrap();
                for _ in 0..3 {
                    a.step(&mut w, &idx, &tgt, 1e-2);
                    b.step(&mut w, &idx, &tgt, 1e-2);
                }
                assert_eq!(
                    a.save_state(),
                    b.save_state(),
                    "resumed state must equal uninterrupted"
                );
                assert!(NullSeed::load_state(&blob[..blob.len() - 1]).is_err());
                assert!(NullSeed::load_state(&[]).is_err());
                let mut bad = blob.clone();
                bad[100] ^= 1;
                assert!(NullSeed::load_state(&bad).is_err());
            }

            /// A few steps of the tiny model in `mode`, and its `.nsd` bytes (or the refusal).
            fn nsd_fixture(mode: Mode) -> (NullSeed, Vec<u8>) {
                let (cfg, idx, tgt) = tiny();
                let mut m = NullSeed::new(cfg, mode, 7);
                let mut w = Work::new(&cfg, 2);
                for _ in 0..2 {
                    m.step(&mut w, &idx, &tgt, 1e-2);
                }
                let chars: Vec<u8> = (0..cfg.vocab as u8).map(|c| b'a' + c).collect();
                (m, chars)
            }

            /// The artifact an old build wrote: `NSD1`, the same layout, no trailer.
            fn legacy_nsd(new: &[u8]) -> Vec<u8> {
                let mut v = new[..new.len() - 8].to_vec();
                v[..4].copy_from_slice(b"NSD1");
                v
            }

            /// A new `.nsd` is `Verified` and reloads the exact ternary body; cut at every offset it is an `Err`
            /// and never a panic; a flipped byte anywhere is an `Err`, never a different model.
            #[test]
            fn nsd_truncation_and_flips_are_errors() {
                for mode in [Mode::Ternary, Mode::TernaryA8] {
                    let (mut m, chars) = nsd_fixture(mode);
                    let b = m.nsd_bytes(&chars).unwrap();
                    let (back, c2, how) = NullSeed::nsd_from_bytes_checked(&b).unwrap();
                    assert_eq!((how, &c2), (Integrity::Verified, &chars));
                    m.refresh();
                    assert!(
                        back.p.iter().zip(&m.deq).all(|(a, b)| a == b), // == so a -0.0 trit-times-scale equals +0.0
                        "{mode:?}: the reloaded body must be the trained model's dequantized body, bit for bit"
                    );
                    for cut in 0..b.len() {
                        let r = std::panic::catch_unwind(|| {
                            NullSeed::nsd_from_bytes_checked(&b[..cut]).is_err()
                        });
                        assert_eq!(
                            r.ok(),
                            Some(true),
                            "truncation at {cut} must be an Err, not a panic"
                        );
                    }
                    for i in 0..b.len() {
                        for bit in [0x01u8, 0x80] {
                            let mut bad = b.clone();
                            bad[i] ^= bit;
                            let r = std::panic::catch_unwind(|| {
                                NullSeed::nsd_from_bytes_checked(&bad).is_err()
                            });
                            assert_eq!(
                                r.ok(),
                                Some(true),
                                "{mode:?}: flip of bit {bit:#x} at {i} must be an Err"
                            );
                        }
                    }
                }
            }

            /// An old `NSD1` loads exactly as before and says it is unchecked; every truncation of it is an `Err`
            /// (the geometry fixes the length), and a corrupt header word, including the three byte flips that
            /// used to request a huge allocation, is an `Err` or a model, never a panic or an abort.
            #[test]
            fn old_nsd_loads_unchecked_and_corrupt_headers_are_errors() {
                let (m, chars) = nsd_fixture(Mode::Ternary);
                let new = m.nsd_bytes(&chars).unwrap();
                let old = legacy_nsd(&new);
                let (a, _, hn) = NullSeed::nsd_from_bytes_checked(&new).unwrap();
                let (b, _, ho) = NullSeed::nsd_from_bytes_checked(&old).unwrap();
                assert_eq!((hn, ho), (Integrity::Verified, Integrity::Unchecked));
                assert!(a
                    .p
                    .iter()
                    .zip(&b.p)
                    .all(|(x, y)| x.to_bits() == y.to_bits()));
                for cut in 0..old.len() {
                    let r = std::panic::catch_unwind(|| {
                        NullSeed::nsd_from_bytes_checked(&old[..cut]).is_err()
                    });
                    assert_eq!(
                        r.ok(),
                        Some(true),
                        "old artifact cut at {cut} must be an Err, not a panic"
                    );
                }
                for i in 4..28 {
                    for x in [0x01u8, 0x80, 0xff] {
                        let mut bad = old.clone();
                        bad[i] ^= x;
                        let r = std::panic::catch_unwind(|| {
                            NullSeed::nsd_from_bytes_checked(&bad).is_ok()
                        });
                        assert!(r.is_ok(), "header byte {i} ^ {x:#x} panicked");
                    }
                }
                let mut trailing = old.clone();
                trailing.push(0x5a);
                assert!(
                    NullSeed::nsd_from_bytes_checked(&trailing).is_err(),
                    "bytes after the body"
                );
            }

            /// `save_nsd` writes only a model whose forward already runs on the ternary body, so save then load
            /// is exact; an `Fp` or `Int4` model is refused (it would reload different), and the lossy export
            /// exists only under its own name.
            #[test]
            fn nsd_refuses_non_ternary_models() {
                let dir = std::env::temp_dir();
                let path = dir.join(format!("nsd-refuse-{}.nsd", std::process::id()));
                let path = path.to_str().unwrap();
                for mode in [Mode::Fp, Mode::Int4] {
                    let (m, chars) = nsd_fixture(mode);
                    let e = m.save_nsd(&chars, path).unwrap_err();
                    assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput, "{mode:?}");
                    assert!(
                        !std::path::Path::new(path).exists(),
                        "{mode:?}: nothing may be written"
                    );
                    let lossy = m.nsd_bytes_ternarised(&chars).unwrap();
                    assert!(NullSeed::nsd_from_bytes_checked(&lossy).is_ok());
                }
                let (m, chars) = nsd_fixture(Mode::Ternary);
                m.save_nsd(&chars, path).unwrap();
                let (_, c2, how) = NullSeed::load_nsd_checked(path).unwrap();
                std::fs::remove_file(path).ok();
                assert_eq!((how, c2), (Integrity::Verified, chars.clone()));
                assert!(
                    m.nsd_bytes(&chars[1..]).is_err(),
                    "a vocab/chars mismatch is an Err, not an assert"
                );
            }

            /// THE GATE: the analytic gradient through the full stack (embed → norm → attention → residual
            /// → silu MLP → head CE) matches central finite differences, per tensor type.
            #[test]
            fn grad_check() {
                let (cfg, idx, tgt) = tiny();
                let mut m = NullSeed::new(cfg, Mode::Fp, 0xabc);
                let mut w = Work::new(&cfg, 2);
                m.refresh();
                m.forward(&mut w, &idx, Some(&tgt), true);
                w.grad.fill(0.0);
                m.backward(&mut w, &idx);
                let g = w.grad.clone();
                let max_rel = max_rel_grad_err(&mut m, &mut w, &idx, &tgt, &g, &grad_probes(&cfg));
                // `!(max_rel < 3e-2)` is what fires on NaN: the comparison is false, so the assert trips.
                assert!(
                    max_rel < 3e-2,
                    "nullseed gradient mismatch, max rel err {max_rel:.2e}"
                );
            }

            /// One probe per tensor TYPE: tok, pos, g1/g2/qkv/proj/up/down (layers 0 and 1), gf, head, bias.
            /// Shared by every finite-difference gate here so they cannot drift apart.
            fn grad_probes(cfg: &NullSeedCfg) -> [usize; 14] {
                let (g1a, g2a, qkva, proja, upa, downa) = cfg.loff(0);
                let (g1b, _, _, _, _, downb) = cfg.loff(1);
                [
                    cfg.tok_off() + 3,
                    cfg.pos_off() + 5,
                    g1a + 2,
                    g2a + 7,
                    qkva + 11,
                    qkva + 16 * 16,
                    proja + 5,
                    upa + 33,
                    downa + 17,
                    g1b + 1,
                    downb + 40,
                    cfg.gf_off() + 3,
                    cfg.head_off() + 21,
                    cfg.bias_off() + 4, // the +B arm
                ]
            }

            /// The worst relative error between the analytic gradient `g` and central finite differences of
            /// the loss, over `probes` — the quantity every gradient gate in this file asserts on.
            ///
            /// **NaN-PROPAGATING, deliberately.** The reduction was `max_rel = max_rel.max(rel)` seeded at
            /// `0.0`, and `f64::max` is specified to return its **non-NaN** operand. A backward pass that
            /// emitted NaN therefore produced `rel = NaN` at every probe, every one of which was silently
            /// discarded, leaving `max_rel == 0.0` — so `assert!(max_rel < 3e-2)` *passed*, certifying a
            /// perfect gradient, on a gradient that had been entirely destroyed. A NaN `dW` is the single
            /// likeliest real failure this gate exists to catch and it was precisely the one it could not
            /// see. Once NaN enters it has to stay: a naive `m.max(v)` drops an accumulated NaN on the next
            /// finite probe, so **both** operands are tested. Pinned by
            /// `a_nan_backward_pass_must_fail_the_gradient_check`.
            ///
            /// The `.max(..)` pair inside `rel` is a different animal and is left alone: it clamps the
            /// DENOMINATOR to a magnitude scale, and a NaN in either `fd` or `g[i]` has already poisoned the
            /// numerator `(fd - g[i]).abs()` before the denominator is consulted, so it cannot launder
            /// anything. `the_denominator_clamp_cannot_launder_a_nan` states that instead of trusting it.
            fn max_rel_grad_err(
                m: &mut NullSeed,
                w: &mut Work,
                idx: &[usize],
                tgt: &[usize],
                g: &[f32],
                probes: &[usize],
            ) -> f64 {
                let eps = 1e-2f32;
                let mut max_rel = 0f64;
                for &i in probes {
                    let orig = m.p[i];
                    m.p[i] = orig + eps;
                    let lp = m.loss_at(w, idx, tgt);
                    m.p[i] = orig - eps;
                    let lm = m.loss_at(w, idx, tgt);
                    m.p[i] = orig;
                    let fd = (lp - lm) / (2.0 * f64::from(eps));
                    let rel = (fd - f64::from(g[i])).abs()
                        / fd.abs().max(f64::from(g[i]).abs()).max(1e-4);
                    max_rel = if max_rel.is_nan() || rel.is_nan() {
                        f64::NAN
                    } else {
                        max_rel.max(rel)
                    };
                }
                max_rel
            }

            /// **The test that would have caught it.** Poison the backward pass so it emits NaN, and confirm
            /// the gate now FAILS. Under the old `max_rel.max(rel)` reduction it PASSED: `f64::max` discards
            /// the NaN operand, so the worst error over 14 destroyed probes reduced to `0.0`, which reads as
            /// "the analytic gradient is exact".
            ///
            /// Two poisonings, because they fail differently:
            ///   * **the gradient alone** — a correct forward and a backward that returns NaN. This is the
            ///     real-world shape (a bad `dW` accumulation), and the sharpest: `fd` stays finite and
            ///     entirely right, so ONLY the reduction stands between a NaN `dW` and a green gate.
            ///   * **a NaN parameter** — `forward` and `backward` are both destroyed, so the finite-difference
            ///     side is poisoned too and `rel` is `NaN - NaN`. That has to fail as well.
            #[test]
            fn a_nan_backward_pass_must_fail_the_gradient_check() {
                let (cfg, idx, tgt) = tiny();
                let probes = grad_probes(&cfg);
                let mut m = NullSeed::new(cfg, Mode::Fp, 0xabc);
                let mut w = Work::new(&cfg, 2);
                m.refresh();
                m.forward(&mut w, &idx, Some(&tgt), true);
                w.grad.fill(0.0);
                m.backward(&mut w, &idx);
                let good = w.grad.clone();
                // sanity: the honest gradient still passes, or nothing below proves anything.
                assert!(
                    max_rel_grad_err(&mut m, &mut w, &idx, &tgt, &good, &probes) < 3e-2,
                    "the unpoisoned gate must pass"
                );

                // ── poisoning 1: the backward pass returns NaN; the forward is untouched ──
                let mut dead = good.clone();
                for &i in &probes {
                    dead[i] = f32::NAN;
                }
                let max_rel = max_rel_grad_err(&mut m, &mut w, &idx, &tgt, &dead, &probes);
                assert!(
                    max_rel.is_nan(),
                    "an all-NaN gradient must reduce to NaN, got {max_rel:.2e}"
                );
                assert!(
                    !(max_rel < 3e-2),
                    "and `assert!(max_rel < 3e-2)` must therefore FAIL"
                );
                // a SINGLE NaN probe among 13 correct ones must not be diluted away either — the accumulated
                // NaN has to survive every later finite probe.
                let mut one_bad = good.clone();
                one_bad[probes[0]] = f32::NAN;
                assert!(
                    max_rel_grad_err(&mut m, &mut w, &idx, &tgt, &one_bad, &probes).is_nan(),
                    "an early NaN is not dropped by the later finite probes"
                );

                // ── PINNED: what the OLD reduction did with exactly the same gradient ──
                assert_eq!(
                    f64::NAN.max(0.0),
                    0.0,
                    "PINNED: f64::max returns the non-NaN operand"
                );
                assert_eq!(
                    0.0f64.max(f64::NAN),
                    0.0,
                    "PINNED: and it is symmetric — operand order is no defence"
                );
                let old = |g: &[f32]| -> f64 {
                    let mut acc = 0f64;
                    for &i in &probes {
                        // the finite-difference side is irrelevant to the point being pinned; hold it at the
                        // honest analytic value so `g` is the only thing that differs.
                        let fd = f64::from(good[i]);
                        acc = acc.max(
                            (fd - f64::from(g[i])).abs()
                                / fd.abs().max(f64::from(g[i]).abs()).max(1e-4),
                        );
                    }
                    acc
                };
                assert_eq!(
                    old(&dead),
                    0.0,
                    "PINNED: the old reduction scored a fully NaN gradient as 0.0 max rel err"
                );
                assert!(
                    old(&dead) < 3e-2,
                    "PINNED: which is exactly why `assert!(max_rel < 3e-2)` passed on it"
                );
                assert_eq!(
                    old(&one_bad),
                    0.0,
                    "PINNED: one NaN among 14 probes read 0.0 too"
                );

                // ── poisoning 2: a NaN parameter, so backward AND the finite differences are destroyed ──
                let mut m2 = NullSeed::new(cfg, Mode::Fp, 0xabc);
                m2.p[cfg.head_off() + 21] = f32::NAN;
                let mut w2 = Work::new(&cfg, 2);
                m2.refresh();
                let l = m2.forward(&mut w2, &idx, Some(&tgt), true);
                assert!(
                    l.is_nan(),
                    "the poisoned forward is genuinely NaN (loss {l})"
                );
                w2.grad.fill(0.0);
                m2.backward(&mut w2, &idx);
                let g2 = w2.grad.clone();
                assert!(
                    probes.iter().any(|&i| g2[i].is_nan()),
                    "the poisoned backward is genuinely NaN at a probe"
                );
                let max_rel2 = max_rel_grad_err(&mut m2, &mut w2, &idx, &tgt, &g2, &probes);
                assert!(
                    !(max_rel2 < 3e-2),
                    "a NaN forward+backward must fail the gate, got {max_rel2:.2e}"
                );
            }

            /// The `rel` denominator still clamps with `f64::max` — state why that one is safe rather than
            /// assume it. A NaN in either operand reaches the NUMERATOR first, so `rel` is NaN whatever the
            /// denominator does; the clamp only stops a division by a vanishing magnitude scale.
            #[test]
            fn the_denominator_clamp_cannot_launder_a_nan() {
                let rel = |fd: f64, g: f64| (fd - g).abs() / fd.abs().max(g.abs()).max(1e-4);
                assert!(rel(f64::NAN, 1.0).is_nan(), "NaN finite-difference");
                assert!(rel(1.0, f64::NAN).is_nan(), "NaN analytic gradient");
                assert!(rel(f64::NAN, f64::NAN).is_nan(), "both NaN");
                assert!(
                    rel(f64::INFINITY, f64::INFINITY).is_nan(),
                    "inf − inf is NaN, and that fails too"
                );
                assert_eq!(
                    rel(0.0, 0.0),
                    0.0,
                    "and it is still the plain relative error on finite input"
                );
                assert!(
                    (rel(1.0, 1.03) - 0.03 / 1.03).abs() < 1e-12,
                    "normalized by the LARGER magnitude"
                );
            }

            /// THE GATE, on the GPU path: the same finite-difference gradient check with the three GEMMs
            /// offloaded to the device. Skips gracefully if no Vulkan device is present. The analytic
            /// gradient (GPU backward) must match central differences of the GPU forward, per tensor type.
            #[cfg(feature = "gpu")]
            #[test]
            fn grad_check_gpu() {
                let (cfg, idx, tgt) = tiny();
                let mut m = NullSeed::new(cfg, Mode::Fp, 0xabc);
                if m.enable_gpu(idx.len()).is_err() {
                    eprintln!("grad_check_gpu: no GPU, skipping");
                    return;
                }
                let mut w = Work::new(&cfg, 2);
                m.refresh();
                m.forward(&mut w, &idx, Some(&tgt), true);
                w.grad.fill(0.0);
                m.backward(&mut w, &idx);
                let g = w.grad.clone();
                // same NaN-propagating reduction as the CPU gate — a device that returns a NaN buffer is at
                // least as likely as a wrong one, and used to read as `max_rel == 0.0`.
                let max_rel = max_rel_grad_err(&mut m, &mut w, &idx, &tgt, &g, &grad_probes(&cfg));
                assert!(
                    max_rel < 3e-2,
                    "GPU-path gradient mismatch, max rel err {max_rel:.2e}"
                );
            }

            /// The STE surface: in ternary mode the forward runs on the dequant, and `dW` lands on the
            /// float shadow — check the DIRECTIONAL derivative against finite differences along a random
            /// direction of the fp (non-quantized) parameters, where the loss is differentiable.
            #[test]
            fn grad_check_ternary_fp_params() {
                let (cfg, idx, tgt) = tiny();
                let mut m = NullSeed::new(cfg, Mode::Ternary, 0xabc);
                let mut w = Work::new(&cfg, 2);
                m.refresh();
                m.forward(&mut w, &idx, Some(&tgt), true);
                w.grad.fill(0.0);
                m.backward(&mut w, &idx);
                let g = w.grad.clone();
                // a direction supported on the fp tensors only (embed/gains/head): quantized-weight FD
                // would differentiate through round() — the STE replaces that by design.
                let mut dir = vec![0f32; cfg.n_params()];
                let mut rng = Rng(99);
                let c = cfg.n_embd;
                let mut fp_ranges = vec![
                    (cfg.tok_off(), cfg.vocab * c),
                    (cfg.pos_off(), cfg.block * c),
                    (cfg.gf_off(), c),
                    (cfg.head_off(), cfg.vocab * c),
                    (cfg.bias_off(), cfg.vocab),
                ];
                for l in 0..cfg.n_layer {
                    let (g1, g2, ..) = cfg.loff(l);
                    fp_ranges.push((g1, c));
                    fp_ranges.push((g2, c));
                }
                for (off, len) in fp_ranges {
                    for v in dir[off..off + len].iter_mut() {
                        *v = rng.normal() as f32;
                    }
                }
                let gdot: f64 = g
                    .iter()
                    .zip(&dir)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let eps = 1e-3f32;
                let p0 = m.p.clone();
                for (pv, dv) in m.p.iter_mut().zip(&dir) {
                    *pv += eps * dv;
                }
                let lp = m.loss_at(&mut w, &idx, &tgt);
                m.p.copy_from_slice(&p0);
                for (pv, dv) in m.p.iter_mut().zip(&dir) {
                    *pv -= eps * dv;
                }
                let lm = m.loss_at(&mut w, &idx, &tgt);
                m.p.copy_from_slice(&p0);
                let fd = (lp - lm) / (2.0 * f64::from(eps));
                // ASSERTED AT THE ORIGIN. Unlike the per-probe gates above there is no max-reduction here to
                // launder a NaN — a single `rel` reaches `assert!(rel < 3e-2)`, and `NaN < 3e-2` is false, so
                // the assert already trips. But it trips with "mismatch", which sends the reader hunting for
                // a wrong derivative when the real news is that the pass produced no number at all. `g·d` in
                // particular is a Σ over EVERY parameter, so one NaN anywhere in `dW` lands here; say so.
                assert!(fd.is_finite() && gdot.is_finite(), "ternary-mode directional check has no number to compare: fd {fd}, g·d {gdot} (a NaN/inf loss or backward pass, not a gradient mismatch)");
                let rel = (fd - gdot).abs() / fd.abs().max(gdot.abs()).max(1e-4);
                assert!(rel < 3e-2, "ternary-mode directional gradient mismatch: fd {fd:.5} vs g·d {gdot:.5} (rel {rel:.2e})");
            }

            /// A few AdamW steps reduce the loss on a fixed batch (the optimizer wiring).
            #[test]
            fn loss_descends() {
                let (cfg, idx, tgt) = tiny();
                for mode in [Mode::Fp, Mode::Ternary, Mode::TernaryA8] {
                    let mut m = NullSeed::new(cfg, mode, 0xabc);
                    let mut w = Work::new(&cfg, 2);
                    let l0 = m.step(&mut w, &idx, &tgt, 1e-2);
                    let mut last = l0;
                    for _ in 0..20 {
                        last = m.step(&mut w, &idx, &tgt, 1e-2);
                    }
                    assert!(
                        last < l0 - 0.3,
                        "{mode:?}: loss must descend on a memorizable batch: {l0:.3} → {last:.3}"
                    );
                }
            }
        }
    }

    // Carries the `#[cfg(feature = "gpu")]` this module had at its declaration site in lib.rs.
    // Inlining a cfg-gated module silently drops the gate — the code then always compiles and
    // reaches for `crate::gpu`, which is itself gated, so it fails only under the default feature
    // set. The attribute belongs on the item now that the declaration is gone.
    #[cfg(feature = "gpu")]
    pub mod gpu {
        //! GPU offload for the `nullseed` trainer's three heavy f32 GEMMs — the emit face wired into the
        //! training step. `forward`/`backward` funnel every matmul through `gemm_nt` / `gemm_nn` /
        //! `gemm_tn_add` (nullseed.rs); this module mirrors those three signatures and dispatches them to
        //! the RTX 5080.
        //!
        //! **Two GPU paths** (fallback → tensor cores):
        //! * MILESTONE 2 — the batched GEMV ([`crate::simt::gemv_batch_bytes`]) + the dW reduction
        //!   ([`crate::simt::gemm_dw_bytes`]): numerically EXACT (f32), but memory-bound — the GEMV re-reads
        //!   the weight per batch row (O(m·n·k) traffic), so it loses to the CPU. The validated default.
        //! * MILESTONE 3 — the cooperative-matrix tiled GEMM ([`crate::simt::coopmat_gemm_bytes`]): the
        //!   16×16×16 tensor-core MMA, f16 operands / f32 accumulate. Compute-bound; beats the CPU. Enabled
        //!   with `NS_COOPMAT=1`. Each of the three trainer GEMMs maps to the canonical `C[M,N] (+)= A·B`
        //!   with per-operand row/col-major flags (no host transpose — the layout flag reads source order)
        //!   and a padded-to-16 buffer (zero pad = exact; extra rows/cols discarded on readback).
        //!
        //! **The buffer discipline** — [`crate::gpu::Gpu::upload`] leaks a fresh buffer per call, so
        //! [`GpuOffload`] allocates persistent buffers once (sized to the largest operand across the whole
        //! model geometry) and reuses them; pipelines + descriptor sets are cached per distinct shape.
        //!
        //! f32 master weights throughout: the trits are the *weight representation*; operands the matmul
        //! sees are the fp shadow / activations (kept f32 on the host, cast to f16 only at the coopmat
        //! buffer boundary — the AdamW moments never see f16).

        use crate::arch::nullseed::core::{gemm_nn, gemm_nt, gemm_tn_add, NullSeedCfg};
        use crate::gpu::{Buffer, DescriptorSet, Dispatch, Gpu, Pipeline};
        use crate::simt::{coopmat_gemm_bytes, f16_from_f32, gemm_dw_bytes, gemv_batch_bytes};
        use apeiron::map::hashtrinity::par::{Pool, SendPtr};
        use apeiron::map::hashtrinity::Table;

        /// Workgroup width for the batched-GEMV path — matches `gpu_gemm_check` (256, the GEMV block).
        const LOCAL: u32 = 256;

        // ── the profile (`NS_PROF`) — where a GPU step's wall time actually goes ─────────────────────────
        //
        // The offload's cost is four terms, and only one of them is arithmetic. `NS_PROF=1` accumulates
        // them per phase and prints on drop; `NS_PROF=2` additionally re-times each dispatch with device
        // timestamps ([`Gpu::time`]) so GPU-ACTIVE is separated from upload+drain — the number that decides
        // "transfer-bound" vs "compute-bound". Timing is unconditional (3 `Instant::now` per GEMM against a
        // ~4 ms GEMM); only the print is gated, so a profiled run and a shipped run are the same code path.

        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

        static P_FILL: AtomicU64 = AtomicU64::new(0);
        static P_UPDISP: AtomicU64 = AtomicU64::new(0);
        static P_READ: AtomicU64 = AtomicU64::new(0);
        static P_ACTIVE: AtomicU64 = AtomicU64::new(0);
        static P_BYTES_UP: AtomicU64 = AtomicU64::new(0);
        static P_BYTES_DOWN: AtomicU64 = AtomicU64::new(0);
        static P_CALLS: AtomicU64 = AtomicU64::new(0);
        static P_MACS: AtomicU64 = AtomicU64::new(0);

        /// `NS_PROF` level: 0 off, 1 phase wall-clock, 2 + device-timestamped GPU-active (one extra
        /// dispatch per GEMM — the timed run is a re-run, so it costs ~2× and reports the same result).
        fn prof_level() -> u32 {
            static L: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            *L.get_or_init(|| {
                std::env::var("NS_PROF")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0)
            })
        }

        /// Elapsed nanoseconds since `t`, into `c`.
        #[inline]
        fn tick(c: &AtomicU64, t: std::time::Instant) {
            c.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }

        /// Round up to the next multiple of 16 (the coopmat tile edge).
        #[inline]
        fn pad16(x: usize) -> usize {
            x.div_ceil(16) * 16
        }

        /// Reinterpret an f16 slice as bytes for the staging upload.
        #[inline]
        fn as_bytes(v: &[u16]) -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
        }

        /// A GPU offload context: one device + persistent buffers + per-shape pipeline caches. Holds the
        /// mapped output pointer for readback. Not `Sync` (raw pointers + the Vulkan device); the trainer
        /// touches it only from the sequential parts of `forward`/`backward`, never inside a pool closure.
        pub struct GpuOffload {
            gpu: Gpu,
            /// Device-local operand A (the GEMV weight column-major, or the dW `A[m,n]`).
            in0: Buffer,
            /// Device-local operand B (the GEMV activation batch, or the dW `B[m,k]`).
            in1: Buffer,
            /// Host-visible output (GEMV `Y`, or the read-modify-write dW `OUT`), mapped for CPU read/seed.
            out: Buffer,
            out_ptr: *mut u8,
            /// The largest single operand (elements) any matmul touches — the buffer capacity guard.
            max_elems: usize,
            /// CPU scratch for the `gemm_nt` weight transpose ([n,k] row-major → [k,n] column-major).
            wt: Vec<f32>,
            /// GEMV pipelines keyed by (M, K) — serves both `gemm_nt` and `gemm_nn`. The key is the crate's
            /// own tuple fold (`c ← c·PHI ⊕ xᵢ`, `Coord for (A, B)`), not a hand-packed integer: nothing to
            /// prove injective, and both components stay `u32` at their full range.
            gemv: Table<(u32, u32), (Pipeline, DescriptorSet)>,
            /// dW pipelines keyed by (m, n, k) — `gemm_tn_add`. Same tuple fold, three deep.
            dw: Table<(u32, u32, u32), (Pipeline, DescriptorSet)>,

            // ── coopmat (MILESTONE 3) ──
            /// Route the three GEMMs through the tensor-core coopmat kernel (`NS_COOPMAT=1`).
            coopmat: bool,
            /// Device-local f16 operand A / B (padded to 16), and host-visible f32 C (seed + readback).
            af16: Buffer,
            bf16: Buffer,
            cf32: Buffer,
            cf32_ptr: *mut u8,
            /// Host staging for the f16 casts (padded, reused).
            stage_a: Vec<u16>,
            stage_b: Vec<u16>,
            /// Padded-buffer element capacity guard for the coopmat path.
            max_pad: usize,
            /// Coopmat pipelines keyed by ((Mp, Np, Kp), variant) — variant 0=nt, 1=nn, 2=tn_add. The crate
            /// folds tuples to arity 3, so the flat 4-tuple is NESTED as (shape, variant) rather than packed
            /// into a `u64`: the nested fold is the same `c ← c·PHI ⊕ xᵢ` applied once more and owes no
            /// injectivity argument, where a bit-packing would owe one on every field's range.
            cm: Table<((u32, u32, u32), u32), (Pipeline, DescriptorSet)>,
        }

        impl GpuOffload {
            /// Bring up the device and allocate the persistent buffers sized for a model of geometry `cfg`
            /// run at `m = bsz·block` rows. `Err` on any device-bringup failure (honest skip → CPU).
            pub fn new(cfg: &NullSeedCfg, m: usize) -> Result<GpuOffload, String> {
                let gpu = Gpu::new()?;
                let c = cfg.n_embd;
                // Largest operand across every matmul: activations reach m·4C (the MLP width), weights 4C²,
                // logits m·vocab. Size all three buffers (and the readback) to the max.
                let max_elems = (m * 4 * c).max(4 * c * c).max(m * cfg.vocab).max(1);
                let in0 = gpu.device_buffer(max_elems * 4);
                let in1 = gpu.device_buffer(max_elems * 4);
                // HOST_CACHED, not plain host-visible: `read_out` copies the whole result back every GEMM,
                // and a write-combined mapping reads at ~0.3 GB/s. Measured on the batched-GEMV path
                // (`NS_PROF=2`, 561 GEMMs, 4655 MB down): readback 16332.8 ms = 84% of the offload, i.e.
                // 285 MB/s — the exact figure `host_read_buffer`'s own doc predicts. The coopmat C buffer
                // already used the cached mapping; this one did not.
                let (out, out_ptr) = gpu.host_read_buffer(max_elems * 4);

                // Coopmat padded capacity: the same operands with each factor rounded up to 16.
                let coopmat = std::env::var("NS_COOPMAT").ok().as_deref() == Some("1");
                let max_pad = (pad16(m) * pad16(4 * c))
                    .max(pad16(4 * c) * pad16(4 * c))
                    .max(pad16(m) * pad16(cfg.vocab))
                    .max(pad16(m) * pad16(3 * c))
                    .max(1);
                // f16 operands: 2 bytes; f32 accumulator/readback: 4 bytes. C is host-CACHED — the readback
                // (up to 48 MB/GEMM) is the coopmat step's dominant cost on a write-combined mapping.
                let af16 = gpu.device_buffer(max_pad * 2);
                let bf16 = gpu.device_buffer(max_pad * 2);
                let (cf32, cf32_ptr) = gpu.host_read_buffer(max_pad * 4);

                Ok(GpuOffload {
                    gpu,
                    in0,
                    in1,
                    out,
                    out_ptr,
                    max_elems,
                    wt: vec![0f32; 4 * c * c],
                    // Presized: the distinct-shape count is bounded by the geometry, not by the run length —
                    // measured 5 GEMV / 5 dW / 15 coopmat shapes for a 2-layer model, and a deeper model
                    // reuses the same shapes per layer. Presizing keeps the build off the grow path.
                    gemv: Table::with_capacity(16),
                    dw: Table::with_capacity(16),
                    coopmat,
                    af16,
                    bf16,
                    cf32,
                    cf32_ptr,
                    stage_a: Vec::new(),
                    stage_b: Vec::new(),
                    max_pad,
                    cm: Table::with_capacity(32),
                })
            }

            /// The device name (for the one-time "offloading to …" print).
            pub fn device_name(&self) -> &str {
                self.gpu.device_name()
            }

            /// Whether the tensor-core coopmat path is active (`NS_COOPMAT=1`).
            pub fn coopmat(&self) -> bool {
                self.coopmat
            }

            /// Cached GEMV pipeline + descriptor set for output width `mm`, contraction `kk`. Bound once
            /// against the three persistent buffers (W=in0, X=in1, Y=out) and reused every step.
            fn gemv_pipe(&mut self, mm: u32, kk: u32) -> (Pipeline, DescriptorSet) {
                // `get_exact`, not `get`: plain `get` trusts the 64-bit coordinate as identity, and a wrong
                // hit here would dispatch a kernel compiled for a DIFFERENT shape. `get_exact` also compares
                // the one key in the located slot (8/12/16 bytes, `Stored` keeps it anyway), which makes the
                // guarantee unconditional instead of 2⁻⁶⁴. Measured cost: still 3.5–3.8× faster per probe
                // than the std map it replaces (`examples/trinity_gpu_cache.rs`).   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
                if let Some(&p) = self.gemv.get_exact(&(mm, kk)) {
                    return p;
                }
                let pipe = self.gpu.pipeline(&gemv_batch_bytes(mm, kk, LOCAL), 3);
                let ds = self.gpu.bind(&pipe, &[&self.in0, &self.in1, &self.out]);
                self.gemv.put((mm, kk), (pipe, ds));
                (pipe, ds)
            }

            /// Cached dW pipeline + descriptor set for shape (m, n, k). Bound (A=in0, B=in1, OUT=out).
            fn dw_pipe(&mut self, m: u32, n: u32, k: u32) -> (Pipeline, DescriptorSet) {
                if let Some(&p) = self.dw.get_exact(&(m, n, k)) {
                    return p;
                }
                let pipe = self.gpu.pipeline(&gemm_dw_bytes(m, n, k, LOCAL), 3);
                let ds = self.gpu.bind(&pipe, &[&self.in0, &self.in1, &self.out]);
                self.dw.put((m, n, k), (pipe, ds));
                (pipe, ds)
            }

            /// Cached coopmat pipeline + descriptor set (A=af16, B=bf16, C=cf32) for a padded shape.
            fn cm_pipe(
                &mut self,
                mp: u32,
                np: u32,
                kp: u32,
                variant: u32,
            ) -> (Pipeline, DescriptorSet) {
                if let Some(&p) = self.cm.get_exact(&((mp, np, kp), variant)) {
                    return p;
                }
                let (a_col, b_col, acc) = match variant {
                    0 => (false, true, false),  // gemm_nt : A row, B col (bᵀ)
                    1 => (false, false, false), // gemm_nn : A row, B row
                    _ => (true, false, true),   // gemm_tn_add : A col (aᵀ), B row, accumulate
                };
                let pipe = self
                    .gpu
                    .pipeline(&coopmat_gemm_bytes(mp, np, kp, a_col, b_col, acc), 3);
                let ds = self.gpu.bind(&pipe, &[&self.af16, &self.bf16, &self.cf32]);
                self.cm.put(((mp, np, kp), variant), (pipe, ds));
                (pipe, ds)
            }

            /// Cast a row-major f32 source `[rows, cols]` into the padded f16 host buffer `[rp, cp]` (rp/cp
            /// multiples of 16), zero-filling the pad. Parallel over rows. Upload is deferred to the fused
            /// [`Gpu::staged_dispatch`] so a GEMM's two operand uploads + its dispatch cost ONE queue drain.
            fn fill_f16(
                dst: &mut Vec<u16>,
                src: &[f32],
                rows: usize,
                cols: usize,
                rp: usize,
                cp: usize,
            ) {
                let padded = rp != rows || cp != cols;
                if dst.len() != rp * cp {
                    dst.clear();
                    dst.resize(rp * cp, 0);
                } else if padded {
                    dst.iter_mut().for_each(|x| *x = 0);
                }
                let dptr = SendPtr(dst.as_mut_ptr());
                let nt = Pool::global().width().min(rows).max(1);
                let per = rows.div_ceil(nt);
                Pool::global().dispatch(nt, |t| {
                    let (r0, r1) = (t * per, ((t + 1) * per).min(rows));
                    for r in r0..r1 {
                        let s = &src[r * cols..r * cols + cols];
                        let d = unsafe { std::slice::from_raw_parts_mut(dptr.add(r * cp), cols) };
                        for (o, &v) in d.iter_mut().zip(s) {
                            *o = f16_from_f32(v);
                        }
                    }
                });
            }

            /// `out[m,n] = a[m,k] · b[n,k]ᵀ` (forward). GPU when the offload is live; falls back to CPU when
            /// an operand exceeds the buffer capacity.
            pub fn gemm_nt(
                &mut self,
                a: &[f32],
                b: &[f32],
                out: &mut [f32],
                m: usize,
                n: usize,
                k: usize,
            ) {
                if self.coopmat {
                    let (mp, np, kp) = (pad16(m), pad16(n), pad16(k));
                    if mp * np <= self.max_pad && mp * kp <= self.max_pad && np * kp <= self.max_pad
                    {
                        // A = a[m,k] row-major; B = b[n,k] staged row-major, read COL-major as bᵀ = [k,n].
                        let mut sa = std::mem::take(&mut self.stage_a);
                        let mut sb = std::mem::take(&mut self.stage_b);
                        let t = std::time::Instant::now();
                        Self::fill_f16(&mut sa, &a[..m * k], m, k, mp, kp);
                        Self::fill_f16(&mut sb, &b[..n * k], n, k, np, kp);
                        tick(&P_FILL, t);
                        let (pipe, dset) = self.cm_pipe(mp as u32, np as u32, kp as u32, 0);
                        let d = Dispatch {
                            pipe,
                            dset,
                            groups: ((np / 16) as u32, (mp / 16) as u32),
                        };
                        let t = std::time::Instant::now();
                        self.gpu.staged_dispatch(
                            &[
                                (&self.af16, as_bytes(&sa[..mp * kp])),
                                (&self.bf16, as_bytes(&sb[..np * kp])),
                            ],
                            &[d],
                        );
                        tick(&P_UPDISP, t);
                        self.note(2 * (mp * kp + np * kp), 4 * m * n, m * n * k, d);
                        self.stage_a = sa;
                        self.stage_b = sb;
                        let t = std::time::Instant::now();
                        self.read_c_padded(out, m, n, np);
                        tick(&P_READ, t);
                        return;
                    }
                }
                if (m * n).max(m * k).max(n * k) > self.max_elems {
                    return gemm_nt(a, b, out, m, n, k);
                }
                // wcm[kk·n + r] = b[r·k + kk] — b is [n,k] row-major → [k,n] column-major.
                let t = std::time::Instant::now();
                {
                    let wt = &mut self.wt;
                    for r in 0..n {
                        let brow = &b[r * k..(r + 1) * k];
                        for (kk, &v) in brow.iter().enumerate() {
                            wt[kk * n + r] = v;
                        }
                    }
                }
                tick(&P_FILL, t);
                let (pipe, dset) = self.gemv_pipe(n as u32, k as u32);
                let d = Dispatch {
                    pipe,
                    dset,
                    groups: ((n as u32).div_ceil(LOCAL), m as u32),
                };
                let t = std::time::Instant::now();
                self.gpu.write_into(&self.in0, &self.wt[..n * k]);
                self.gpu.write_into(&self.in1, &a[..m * k]);
                self.gpu.run(&[d]);
                tick(&P_UPDISP, t);
                self.note(4 * (n * k + m * k), 4 * m * n, m * n * k, d);
                let t = std::time::Instant::now();
                self.read_out(&mut out[..m * n]);
                tick(&P_READ, t);
            }

            /// `out[m,n] = a[m,l] · b[l,n]` (backward dX). `b` is [l,n] row-major — already the canonical
            /// row-major B, no transpose.
            pub fn gemm_nn(
                &mut self,
                a: &[f32],
                b: &[f32],
                out: &mut [f32],
                m: usize,
                n: usize,
                l: usize,
            ) {
                if self.coopmat {
                    let (mp, np, kp) = (pad16(m), pad16(n), pad16(l));
                    if mp * np <= self.max_pad && mp * kp <= self.max_pad && np * kp <= self.max_pad
                    {
                        // A = a[m,l] row-major; B = b[l,n] row-major.
                        let mut sa = std::mem::take(&mut self.stage_a);
                        let mut sb = std::mem::take(&mut self.stage_b);
                        let t = std::time::Instant::now();
                        Self::fill_f16(&mut sa, &a[..m * l], m, l, mp, kp);
                        Self::fill_f16(&mut sb, &b[..l * n], l, n, kp, np);
                        tick(&P_FILL, t);
                        let (pipe, dset) = self.cm_pipe(mp as u32, np as u32, kp as u32, 1);
                        let d = Dispatch {
                            pipe,
                            dset,
                            groups: ((np / 16) as u32, (mp / 16) as u32),
                        };
                        let t = std::time::Instant::now();
                        self.gpu.staged_dispatch(
                            &[
                                (&self.af16, as_bytes(&sa[..mp * kp])),
                                (&self.bf16, as_bytes(&sb[..kp * np])),
                            ],
                            &[d],
                        );
                        tick(&P_UPDISP, t);
                        self.note(2 * (mp * kp + kp * np), 4 * m * n, m * n * l, d);
                        self.stage_a = sa;
                        self.stage_b = sb;
                        let t = std::time::Instant::now();
                        self.read_c_padded(out, m, n, np);
                        tick(&P_READ, t);
                        return;
                    }
                }
                if (m * n).max(m * l).max(l * n) > self.max_elems {
                    return gemm_nn(a, b, out, m, n, l);
                }
                let (pipe, dset) = self.gemv_pipe(n as u32, l as u32);
                let d = Dispatch {
                    pipe,
                    dset,
                    groups: ((n as u32).div_ceil(LOCAL), m as u32),
                };
                let t = std::time::Instant::now();
                self.gpu.write_into(&self.in0, &b[..l * n]);
                self.gpu.write_into(&self.in1, &a[..m * l]);
                self.gpu.run(&[d]);
                tick(&P_UPDISP, t);
                self.note(4 * (l * n + m * l), 4 * m * n, m * n * l, d);
                let t = std::time::Instant::now();
                self.read_out(&mut out[..m * n]);
                tick(&P_READ, t);
            }

            /// `out[n,k] += a[m,n]ᵀ · b[m,k]` (backward dW). Canonical C[M=n, N=k] += A[M,K]·B[K,N] with
            /// K=m: A = a read COL-major (aᵀ), B = b row-major, and the current `out` seeds the accumulator.
            pub fn gemm_tn_add(
                &mut self,
                a: &[f32],
                b: &[f32],
                out: &mut [f32],
                m: usize,
                n: usize,
                k: usize,
            ) {
                if self.coopmat {
                    // canonical dims: M=n, N=k, K=m
                    let (mp, np, kp) = (pad16(n), pad16(k), pad16(m));
                    if mp * np <= self.max_pad && kp * mp <= self.max_pad && kp * np <= self.max_pad
                    {
                        // A = a[m,n] staged row-major [kp, mp], read COL-major → [n,m] = aᵀ.
                        // B = b[m,k] staged row-major [kp, np].
                        let mut sa = std::mem::take(&mut self.stage_a);
                        let mut sb = std::mem::take(&mut self.stage_b);
                        let t = std::time::Instant::now();
                        Self::fill_f16(&mut sa, &a[..m * n], m, n, kp, mp);
                        Self::fill_f16(&mut sb, &b[..m * k], m, k, kp, np);
                        tick(&P_FILL, t);
                        // seed C (padded [mp, np], stride np) with the running gradient (the += accumuland);
                        // a host write to the coherent buffer — visible to the shader at submit.
                        let t = std::time::Instant::now();
                        self.seed_c_padded(out, n, k, np);
                        tick(&P_READ, t);
                        let (pipe, dset) = self.cm_pipe(mp as u32, np as u32, kp as u32, 2);
                        let d = Dispatch {
                            pipe,
                            dset,
                            groups: ((np / 16) as u32, (mp / 16) as u32),
                        };
                        let t = std::time::Instant::now();
                        self.gpu.staged_dispatch(
                            &[
                                (&self.af16, as_bytes(&sa[..kp * mp])),
                                (&self.bf16, as_bytes(&sb[..kp * np])),
                            ],
                            &[d],
                        );
                        tick(&P_UPDISP, t);
                        if prof_level() >= 2 {
                            self.seed_c_padded(out, n, k, np); // re-seed so the timed re-run lands on the same C
                        }
                        self.note(2 * (kp * mp + kp * np), 4 * n * k, m * n * k, d);
                        self.stage_a = sa;
                        self.stage_b = sb;
                        let t = std::time::Instant::now();
                        self.read_c_padded(out, n, k, np);
                        tick(&P_READ, t);
                        return;
                    }
                }
                if (m * n).max(m * k).max(n * k) > self.max_elems {
                    return gemm_tn_add(a, b, out, m, n, k);
                }
                let (pipe, dset) = self.dw_pipe(m as u32, n as u32, k as u32);
                let d = Dispatch {
                    pipe,
                    dset,
                    groups: ((k as u32).div_ceil(LOCAL), n as u32),
                };
                let t = std::time::Instant::now();
                self.gpu.write_into(&self.in0, &a[..m * n]);
                self.gpu.write_into(&self.in1, &b[..m * k]);
                // seed OUT with the running gradient (the += accumuland)
                unsafe {
                    std::ptr::copy_nonoverlapping(out.as_ptr(), self.out_ptr.cast::<f32>(), n * k)
                };
                self.gpu.run(&[d]);
                tick(&P_UPDISP, t);
                if prof_level() >= 2 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            out.as_ptr(),
                            self.out_ptr.cast::<f32>(),
                            n * k,
                        )
                    };
                }
                self.note(4 * (m * n + m * k), 4 * n * k, m * n * k, d);
                let t = std::time::Instant::now();
                self.read_out(&mut out[..n * k]);
                tick(&P_READ, t);
            }

            /// Record one GEMM's traffic + arithmetic, and at `NS_PROF=2` re-time its dispatch alone with
            /// device timestamps (the GPU-ACTIVE term). The re-run is idempotent: `nt`/`nn` overwrite C, and
            /// the `tn_add` caller re-seeds C first, so the profiled result equals the unprofiled one.
            fn note(&self, up_bytes: usize, down_bytes: usize, macs: usize, d: Dispatch) {
                P_CALLS.fetch_add(1, Relaxed);
                P_BYTES_UP.fetch_add(up_bytes as u64, Relaxed);
                P_BYTES_DOWN.fetch_add(down_bytes as u64, Relaxed);
                P_MACS.fetch_add(macs as u64, Relaxed);
                if prof_level() >= 2 {
                    let us = self.gpu.time(&[d]);
                    if us.is_finite() {
                        P_ACTIVE.fetch_add((us * 1e3) as u64, Relaxed);
                    }
                }
            }

            /// Copy `len` f32 out of the mapped batched-GEMV/dW output buffer (coherent after `run`'s wait).
            /// Pool-parallel: this moves up to 48 MB per GEMM and a single-threaded memcpy caps at one
            /// core's DRAM read.
            fn read_out(&self, dst: &mut [f32]) {
                let n = dst.len();
                let (d, s) = (
                    SendPtr(dst.as_mut_ptr()),
                    SendPtr(self.out_ptr.cast::<f32>()),
                );
                let nt = Pool::global().width().min(n.div_ceil(1 << 16)).max(1);
                let per = n.div_ceil(nt);
                Pool::global().dispatch(nt, |t| {
                    let (i0, i1) = (t * per, ((t + 1) * per).min(n));
                    if i0 < i1 {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                s.add(i0) as *const f32,
                                d.add(i0),
                                i1 - i0,
                            )
                        };
                    }
                });
            }

            /// Row-parallel strided copy `rows × cols` between a padded buffer (stride `np`) and a packed
            /// one (stride `cols`), in the direction `pad → packed` (`down`) or `packed → pad`. The C
            /// tensor crosses this twice per accumulating GEMM and reaches 48 MB, so it is a bandwidth
            /// kernel, not bookkeeping: single-threaded it measured 4.65 GB/s of the 19M step's 279 ms.
            fn copy_padded(
                &self,
                packed: *mut f32,
                rows: usize,
                cols: usize,
                np: usize,
                down: bool,
            ) {
                let (p, c) = (SendPtr(packed), SendPtr(self.cf32_ptr.cast::<f32>()));
                let nt = Pool::global().width().min(rows.div_ceil(16)).max(1);
                let per = rows.div_ceil(nt);
                Pool::global().dispatch(nt, |t| {
                    let (r0, r1) = (t * per, ((t + 1) * per).min(rows));
                    for i in r0..r1 {
                        let (pk, pd) = unsafe { (p.add(i * cols), c.add(i * np)) };
                        let (src, dst) = if down { (pd, pk) } else { (pk, pd) };
                        unsafe { std::ptr::copy_nonoverlapping(src as *const f32, dst, cols) };
                    }
                });
            }

            /// Read the valid `[rows, cols]` sub-block out of the padded coopmat C buffer (row stride `np`).
            fn read_c_padded(&self, out: &mut [f32], rows: usize, cols: usize, np: usize) {
                self.copy_padded(out.as_mut_ptr(), rows, cols, np, true);
            }

            /// Seed the padded coopmat C buffer (`[rows, cols]` at stride `np`) from `out` for the `+=`.
            fn seed_c_padded(&self, out: &[f32], rows: usize, cols: usize, np: usize) {
                self.copy_padded(out.as_ptr().cast_mut(), rows, cols, np, false);
            }
        }

        /// `NS_PROF` report — the four terms of a GPU step, printed once when the offload is dropped.
        /// GPU-ACTIVE is present only at `NS_PROF=2`; `others` is whatever the process spent outside the
        /// offload (attention, rmsNorm, silu, CE, AdamW, embed scatter — all still CPU).
        impl Drop for GpuOffload {
            fn drop(&mut self) {
                if prof_level() == 0 {
                    return;
                }
                let ms = |c: &AtomicU64| c.load(Relaxed) as f64 / 1e6;
                let (fill, updisp, read) = (ms(&P_FILL), ms(&P_UPDISP), ms(&P_READ));
                let (calls, macs) = (P_CALLS.load(Relaxed), P_MACS.load(Relaxed));
                let (up, down) = (
                    P_BYTES_UP.load(Relaxed) as f64,
                    P_BYTES_DOWN.load(Relaxed) as f64,
                );
                let active = ms(&P_ACTIVE);
                let tot = fill + updisp + read;
                eprintln!(
                "NS_PROF: {calls} GEMMs | fill(f32→f16/transpose) {fill:.1} ms {:.0}% | upload+dispatch+drain {updisp:.1} ms {:.0}% | readback+seed {read:.1} ms {:.0}% | offload total {tot:.1} ms",
                100.0 * fill / tot,
                100.0 * updisp / tot,
                100.0 * read / tot
            );
                eprintln!(
                "NS_PROF: traffic up {:.1} MB · down {:.1} MB | arithmetic {:.1} GFLOP ⇒ offload {:.0} GFLOP/s",
                up / 1e6,
                down / 1e6,
                2.0 * macs as f64 / 1e9,
                2.0 * macs as f64 / 1e9 / (tot / 1e3)
            );
                if active > 0.0 {
                    eprintln!(
                    "NS_PROF: GPU-ACTIVE (device timestamps, dispatch alone) {active:.1} ms = {:.1}% of the offload ⇒ {:.1} TFLOP/s at the kernel",
                    100.0 * active / tot,
                    2.0 * macs as f64 / 1e12 / (active / 1e3)
                );
                }
            }
        }
    }
}

#[allow(missing_docs)] // Documentation backlog: this module predates the crate-wide `missing_docs` lint. Scoped here, not crate-wide; document new public items as you add them.
pub mod moe {
    //! `moe` — mixture-of-experts routing: pick `k` of `n` experts and weight them.
    //!
    //! The one piece an MoE forward pass needs that a dense one does not. Everything else — matvec,
    //! SwiGLU, RMSNorm, the per-layer FFN dimension — already exists; what was missing was the router.
    //!
    //! ## Why this is not a guess
    //!
    //! The semantics below were read out of a **working** implementation
    //! (`llama.cpp/src/llama-graph.cpp`, `build_moe_ffn`) rather than inferred from the architecture
    //! name, the same discipline `crate::arch::lfm2::core::core` applied to `transformers`' own source. Three details
    //! decide correctness and none of them is obvious from a config file:
    //!
    //! 1. **The expert bias moves selection, never weight.** `selection_probs = probs + bias` is used
    //!    *only* to choose the top-k; the weights are then gathered from the **unbiased** `probs`.
    //!    This is DeepSeek-V3's aux-loss-free load balancing: the bias nudges which experts get
    //!    traffic without distorting their contribution. Applying it to the weights too is the
    //!    plausible-looking mistake, and it silently changes every output.
    //! 2. **The normalising sum is clamped**, to `6.103515625e-5` — the smallest normal F16. Not an
    //!    epsilon someone liked: it is the point below which the division is not representable in the
    //!    format the weights are carried in.
    //! 3. **`SoftmaxWeight` gating softmaxes AFTER top-k**, over the k selected logits, where
    //!    `Softmax` gating softmaxes over all `n` before selection. Same word, different function.
    //!
    //! ## Shape, for the loader
    //!
    //! Per MoE layer (`llama.cpp/src/models/lfm2moe.cpp`), with `E` experts and `F` the expert FFN
    //! width:
    //!
    //! | tensor | shape | role |
    //! |---|---|---|
    //! | `ffn_gate_inp` | `{n_embd, E}` | the router: hidden → per-expert logits |
    //! | `ffn_gate_exps` | `{n_embd, F, E}` | SwiGLU gate, per expert |
    //! | `ffn_up_exps` | `{n_embd, F, E}` | SwiGLU up, per expert |
    //! | `ffn_down_exps` | `{F, n_embd, E}` | down projection, per expert |
    //! | `ffn_exp_probs_b` | `{E}` | the selection bias of (1) |
    //!
    //! The **first `n_dense_layers` layers are dense** and carry plain `ffn_gate`/`up`/`down` at the
    //! model's own `n_ff`, not `F` — see [`is_moe_layer`].
    //!
    //! ## What this module does not do
    //!
    //! It routes. It does not load weights, run a matvec, or own a KV cache. A caller holds the expert
    //! tensors and applies [`route`]'s answer; that keeps this testable against the reference without
    //! a checkpoint.

    /// How router logits become probabilities.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Gating {
        /// Softmax over all `n_expert` logits, **before** top-k.
        Softmax,
        /// Sigmoid per logit (DeepSeek-V3, LFM2-MoE).
        Sigmoid,
        /// Raw logits for selection, softmax over the **k selected** afterwards.
        SoftmaxWeight,
    }

    /// The smallest normal half-precision value. The weight sum is clamped here before dividing —
    /// below this the reciprocal is not representable in the format the weights are carried in, so a
    /// smaller "epsilon" would be a number that cannot survive the cast.
    pub const F16_MIN_NORMAL: f32 = 6.103_515_625e-5;

    /// Router configuration for one model.
    #[derive(Clone, Copy, Debug)]
    pub struct MoeConfig {
        pub n_expert: usize,
        pub n_expert_used: usize,
        pub gating: Gating,
        /// Divide the selected weights by their sum (`norm_topk_prob`).
        pub norm_w: bool,
        /// Applied after normalisation (`routed_scaling_factor`).
        pub routed_scaling_factor: f32,
        /// Leading layers that are dense rather than routed (`num_dense_layers`).
        pub n_dense_layers: usize,
    }

    /// **LFM2.5-8B-A1B**, from `LiquidAI/LFM2.5-8B-A1B/config.json` — 32 experts, top-4, 2 leading
    /// dense layers, sigmoid gating with a selection bias, top-k probabilities renormalised.
    #[must_use]
    pub fn lfm2_moe_config() -> MoeConfig {
        MoeConfig {
            n_expert: 32,
            n_expert_used: 4,
            // VERIFIED from the GGUF, not inferred: `lfm2moe.expert_gating_func = 2`, and
            // `llama-hparams.h` defines `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID = 2`. Every other
            // field was checked the same way against
            // `LFM2.5-8B-A1B-Q4_K_M.gguf`: expert_count 32, expert_used_count 4,
            // expert_feed_forward_length 1792, leading_dense_block_count 2, block_count 24.
            gating: Gating::Sigmoid,
            norm_w: true,               // norm_topk_prob: true
            routed_scaling_factor: 1.0, // routed_scaling_factor: 1.0
            n_dense_layers: 2,          // num_dense_layers: 2
        }
    }

    /// Is layer `il` routed, or one of the leading dense layers?
    #[must_use]
    pub fn is_moe_layer(il: usize, n_dense_layers: usize) -> bool {
        il >= n_dense_layers
    }

    /// One selected expert and the weight its output is scaled by.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Routed {
        pub expert: usize,
        pub weight: f32,
    }

    fn softmax_in_place(v: &mut [f32]) {
        let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return;
        }
        let mut sum = 0.0f32;
        for x in v.iter_mut() {
            *x = (*x - max).exp();
            sum += *x;
        }
        if sum > 0.0 {
            for x in v.iter_mut() {
                *x /= sum;
            }
        }
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Route one token: `logits` is `n_expert` router outputs, `bias` the optional selection bias.
    ///
    /// Returns the selected experts **in descending selection score**, with the weights the caller
    /// multiplies each expert's FFN output by before summing. The order is deterministic: ties break
    /// toward the lower expert index, so two runs over the same logits route identically.
    ///
    /// Panics never; a `logits` slice shorter than `n_expert` is treated as the experts it does
    /// describe, because silently padding with zeros would invent experts that could then be selected.
    #[must_use]
    pub fn route(logits: &[f32], bias: Option<&[f32]>, cfg: &MoeConfig) -> Vec<Routed> {
        let n = logits.len().min(cfg.n_expert);
        if n == 0 || cfg.n_expert_used == 0 {
            return Vec::new();
        }

        // (1) logits -> probs. `SoftmaxWeight` defers its softmax until after selection.
        let mut probs: Vec<f32> = logits[..n].to_vec();
        match cfg.gating {
            Gating::Softmax => softmax_in_place(&mut probs),
            Gating::Sigmoid => {
                for p in probs.iter_mut() {
                    *p = sigmoid(*p);
                }
            }
            Gating::SoftmaxWeight => {}
        }

        // (2) the bias moves SELECTION only — `probs` stays unbiased because (4) reads it.
        let selection: Vec<f32> = match bias {
            Some(b) => probs
                .iter()
                .enumerate()
                .map(|(i, p)| p + b.get(i).copied().unwrap_or(0.0))
                .collect(),
            None => probs.clone(),
        };

        // (3) top-k by selection score; ties to the lower index.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            selection[b]
                .partial_cmp(&selection[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let k = cfg.n_expert_used.min(n);
        let chosen = &order[..k];

        // (4) weights gather from the UNBIASED probs.
        let mut weights: Vec<f32> = chosen.iter().map(|&i| probs[i]).collect();

        // (5) `SoftmaxWeight` softmaxes over the k selected, not over all n.
        if cfg.gating == Gating::SoftmaxWeight {
            softmax_in_place(&mut weights);
        }

        // (6) renormalise, with the sum clamped at the smallest representable normal.
        if cfg.norm_w {
            let sum = weights.iter().sum::<f32>().max(F16_MIN_NORMAL);
            for w in weights.iter_mut() {
                *w /= sum;
            }
        }

        // (7) the routed scaling factor.
        if (cfg.routed_scaling_factor - 1.0).abs() > f32::EPSILON {
            for w in weights.iter_mut() {
                *w *= cfg.routed_scaling_factor;
            }
        }

        chosen
            .iter()
            .zip(weights)
            .map(|(&expert, weight)| Routed { expert, weight })
            .collect()
    }

    /// Combine per-expert outputs into one hidden vector: `Σ weight_i · expert_out_i`.
    ///
    /// `expert_out` is indexed by position in `routed`, not by expert id — the caller ran exactly the
    /// selected experts and hands back their outputs in that order.
    #[must_use]
    pub fn combine(routed: &[Routed], expert_out: &[Vec<f32>], n_embd: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_embd];
        for (r, o) in routed.iter().zip(expert_out.iter()) {
            for (dst, src) in out.iter_mut().zip(o.iter()) {
                *dst += r.weight * src;
            }
        }
        out
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn cfg() -> MoeConfig {
            MoeConfig {
                n_expert: 4,
                n_expert_used: 2,
                gating: Gating::Sigmoid,
                norm_w: true,
                routed_scaling_factor: 1.0,
                n_dense_layers: 0,
            }
        }

        #[test]
        fn lfm2_config_matches_the_published_model_card() {
            let c = lfm2_moe_config();
            assert_eq!(c.n_expert, 32);
            assert_eq!(c.n_expert_used, 4);
            assert_eq!(c.n_dense_layers, 2);
            assert!(c.norm_w);
            assert!((c.routed_scaling_factor - 1.0).abs() < f32::EPSILON);
        }

        #[test]
        fn the_first_layers_are_dense_and_the_rest_are_routed() {
            assert!(!is_moe_layer(0, 2));
            assert!(!is_moe_layer(1, 2));
            assert!(is_moe_layer(2, 2));
            assert!(is_moe_layer(23, 2));
        }

        #[test]
        fn top_k_picks_the_highest_scoring_experts() {
            let r = route(&[0.1, 5.0, 0.2, 3.0], None, &cfg());
            assert_eq!(r.len(), 2);
            assert_eq!(r[0].expert, 1);
            assert_eq!(r[1].expert, 3);
        }

        #[test]
        fn the_bias_moves_selection_but_never_the_weight() {
            // Expert 2 loses on raw score and wins once the bias is applied.
            let logits = [0.0, 2.0, 1.9, 0.0];
            let unbiased = route(&logits, None, &cfg());
            let biased = route(&logits, Some(&[0.0, 0.0, 5.0, 0.0]), &cfg());

            assert_eq!(unbiased[0].expert, 1, "without bias, expert 1 leads");
            assert_eq!(biased[0].expert, 2, "with bias, expert 2 is selected");

            // …and its WEIGHT is sigmoid(1.9), not sigmoid(1.9 + 5.0). Both selected experts are the
            // same pair here, so the normalised weights must be identical to the unbiased routing —
            // only the ORDER changed.
            let w_of = |v: &[Routed], e: usize| v.iter().find(|r| r.expert == e).unwrap().weight;
            assert!(
                (w_of(&unbiased, 2) - w_of(&biased, 2)).abs() < 1e-6,
                "the bias leaked into the weight: {} vs {}",
                w_of(&unbiased, 2),
                w_of(&biased, 2)
            );
        }

        #[test]
        fn normalised_weights_sum_to_one() {
            let r = route(&[0.5, 1.5, -0.5, 2.5], None, &cfg());
            let sum: f32 = r.iter().map(|x| x.weight).sum();
            assert!((sum - 1.0).abs() < 1e-6, "sum was {sum}");
        }

        #[test]
        fn an_all_negative_router_cannot_divide_by_zero() {
            // Sigmoid of very negative logits underflows toward 0; the clamp is what keeps this finite.
            let r = route(&[-200.0, -200.0, -200.0, -200.0], None, &cfg());
            assert_eq!(r.len(), 2);
            for x in &r {
                assert!(x.weight.is_finite(), "weight was {}", x.weight);
            }
        }

        #[test]
        fn softmax_gating_normalises_before_selection_and_softmax_weight_after() {
            let logits = [1.0, 2.0, 3.0, 4.0];
            let mut pre = cfg();
            pre.gating = Gating::Softmax;
            pre.norm_w = false;
            let mut post = cfg();
            post.gating = Gating::SoftmaxWeight;
            post.norm_w = false;

            let a = route(&logits, None, &pre);
            let b = route(&logits, None, &post);
            assert_eq!(a[0].expert, b[0].expert, "same experts selected");
            // Softmax over all four leaves the top two summing to <1; softmax over the selected two
            // sums to exactly 1. Same word, different function.
            let sa: f32 = a.iter().map(|x| x.weight).sum();
            let sb: f32 = b.iter().map(|x| x.weight).sum();
            assert!(
                sa < 0.95,
                "pre-selection softmax should not sum to 1, got {sa}"
            );
            assert!(
                (sb - 1.0).abs() < 1e-6,
                "post-selection softmax sums to 1, got {sb}"
            );
        }

        #[test]
        fn routing_is_deterministic_under_ties() {
            let logits = [1.0, 1.0, 1.0, 1.0];
            let a = route(&logits, None, &cfg());
            let b = route(&logits, None, &cfg());
            assert_eq!(a, b);
            assert_eq!(a[0].expert, 0, "ties break toward the lower index");
            assert_eq!(a[1].expert, 1);
        }

        #[test]
        fn the_scaling_factor_is_applied_after_normalisation() {
            let mut c = cfg();
            c.routed_scaling_factor = 2.5;
            let r = route(&[0.5, 1.5, -0.5, 2.5], None, &c);
            let sum: f32 = r.iter().map(|x| x.weight).sum();
            assert!((sum - 2.5).abs() < 1e-5, "sum was {sum}");
        }

        #[test]
        fn combine_is_the_weighted_sum_of_expert_outputs() {
            let routed = vec![
                Routed {
                    expert: 0,
                    weight: 0.25,
                },
                Routed {
                    expert: 3,
                    weight: 0.75,
                },
            ];
            let outs = vec![vec![4.0, 0.0], vec![0.0, 4.0]];
            assert_eq!(combine(&routed, &outs, 2), vec![1.0, 3.0]);
        }

        #[test]
        fn fewer_logits_than_declared_experts_never_invents_one() {
            // Padding with zeros would make a phantom expert selectable.
            let mut c = cfg();
            c.n_expert = 8;
            let r = route(&[0.1, 0.9], None, &c);
            assert!(r.iter().all(|x| x.expert < 2), "routed to a phantom expert");
        }
    }
}

#[allow(missing_docs)] // Documentation backlog: this module predates the crate-wide `missing_docs` lint. Scoped here, not crate-wide; document new public items as you add them.
pub mod nautilus {
    //! `nautilus` — the NautilusTrader primitives, imported and re-stood on the fold.
    //!
    //! Ported from the NautilusTrader Rust core (`nautechsystems/nautilus_trader`), which is licensed
    //! under the GNU Lesser General Public License v3.0 — see the license notice below. The port keeps
    //! each primitive's exact update logic and formulas, stripped of the PyO3/Cap'n-Proto/serde
    //! surface and re-typed onto `f64`/`u64` (the fold's own geometry), so every primitive is an
    //! **O(1) incremental update** — the same state machine nautilus runs, with no event loop, no
    //! re-scan, no dependency on the nautilus model crate.
    //!
    //! ```text
    //! ticks ──► BarBuilder/TimeBarAggregator ──► Bar ──► indicators (Ema/Sma/Rsi/Atr/BB) ──► ReturnsFold
    //!            (O(1)/tick)                         (O(1)/bar)                               (O(1)/bar)
    //! ```
    //!
    //! * **Bar aggregation** — [`BarBuilder`] (nautilus `BarBuilder::update`: first-tick init, running
    //!   high/low, close, volume, out-of-order `ts` guard) and [`TimeBarAggregator`] (bucket on
    //!   `interval_ns`, nautilus `BarAggregatorCore::build_and_send` semantics).
    //! * **Indicators** — [`Ema`] (nautilus `ExponentialMovingAverage::update_raw`), [`Sma`]
    //!   (nautilus `SimpleMovingAverage::process_raw`, ring + running sum), [`Wilder`]
    //!   (`WilderMovingAverage::update_raw`), [`Atr`] (`AverageTrueRange::update_raw`, incl. the
    //!   previous-close and floor modes), [`Rsi`] (`RelativeStrengthIndex::update_raw`, two Wilder
    //!   averages, 100 − 100/(1+RS)), [`Bollinger`] (`BollingerBands::update_raw`, typical price, k·σ
    //!   bands — with the O(1) upgrade: the σ read is a running (Σ, Σ², n) instead of nautilus's
    //!   per-update `fast_std_with_mean` scan).
    //! * **Analysis** — [`ReturnsFold`] accumulates every statistic nautilus computes from a returns
    //!   series ([`crate::arch::nautilus::sharpe`] etc., `crates/analysis/src/statistics/`), but as an
    //!   O(1)-per-return fold: Bessel-corrected std, skewness `n/((n−1)(n−2))·Σz³`, geometric
    //!   per-day compounding ([`ReturnsFold::day`] + [`ReturnsFold::daily`], the port of
    //!   `downsample_to_daily_bins`), peak-tracking max drawdown, profit factor, CAGR, Sharpe,
    //!   Sortino, Calmar — each read in O(1), each push O(1).
    //!
    //! NautilusTrader copyright and license:
    //! ```text
    //! Copyright (C) 2015-2026 Nautech Systems Pty Ltd. All rights reserved.
    //! https://nautechsystems.io
    //! Licensed under the GNU Lesser General Public License Version 3.0 (the "License").
    //! https://www.gnu.org/licenses/lgpl-3.0.en.html
    //! ```

    // ═══════════════════════════════════════════════════════════════════════════════
    // §1. Bar aggregation (nautilus `crates/model/src/data/bar.rs`,
    //      `crates/data/src/aggregation.rs`)
    // ═══════════════════════════════════════════════════════════════════════════════

    /// The bar aggregation rule — ported from nautilus `BarAggregation`.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum BarAggregation {
        /// A time bar of `step` nanoseconds.
        Time(u64),
        /// A tick bar of `step` ticks.
        Tick(u64),
        /// A volume bar of `step` units.
        Volume(f64),
    }

    /// A bar's identity: the instrument + the aggregation rule. Minimal port of nautilus `BarType`
    /// (kept to the fields the aggregation logic actually reads).
    #[derive(Clone, Debug, PartialEq)]
    pub struct BarType {
        pub instrument_id: String,
        pub aggregation: BarAggregation,
    }

    impl BarType {
        pub fn time(instrument_id: &str, interval_ns: u64) -> Self {
            Self {
                instrument_id: instrument_id.to_string(),
                aggregation: BarAggregation::Time(interval_ns),
            }
        }
    }

    /// One OHLCV bar — the nautilus `Bar` shape on the fold's `f64`/`u64` types. Prices are checked on
    /// construction (nautilus `Bar::new_checked`: `high ≥ open/low/close`, `low ≤ close/open`).
    #[derive(Clone, Debug, PartialEq)]
    pub struct Bar {
        pub bar_type: BarType,
        pub open: f64,
        pub high: f64,
        pub low: f64,
        pub close: f64,
        pub volume: f64,
        /// UNIX timestamp (nanoseconds) when the data event occurred.
        pub ts_event: u64,
        /// UNIX timestamp (nanoseconds) when the instance was created.
        pub ts_init: u64,
    }

    impl Bar {
        /// Port of nautilus `Bar::new` (panics on the same OHLC violations).
        pub fn new(
            bar_type: BarType,
            open: f64,
            high: f64,
            low: f64,
            close: f64,
            volume: f64,
            ts_event: u64,
            ts_init: u64,
        ) -> Self {
            assert!(
                high >= open && high >= low && high >= close,
                "Bar::new → OHLC invariant violated"
            );
            assert!(
                low <= close && low <= open,
                "Bar::new → OHLC invariant violated"
            );
            Self {
                bar_type,
                open,
                high,
                low,
                close,
                volume,
                ts_event,
                ts_init,
            }
        }

        pub fn instrument_id(&self) -> &str {
            &self.bar_type.instrument_id
        }
    }

    /// The incremental OHLC accumulator — port of nautilus `BarBuilder`. O(1) per update: first tick
    /// initializes open/high/low, subsequent ticks only compare high/low, set close, add volume. An
    /// out-of-order timestamp is ignored (the nautilus `ts_init < ts_last` guard).
    #[derive(Clone, Debug)]
    pub struct BarBuilder {
        bar_type: BarType,
        initialized: bool,
        ts_last: u64,
        count: usize,
        open: Option<f64>,
        high: Option<f64>,
        low: Option<f64>,
        close: Option<f64>,
        volume: f64,
    }

    impl BarBuilder {
        pub fn new(bar_type: BarType) -> Self {
            Self {
                bar_type,
                initialized: false,
                ts_last: 0,
                count: 0,
                open: None,
                high: None,
                low: None,
                close: None,
                volume: 0.0,
            }
        }

        /// Port of nautilus `BarBuilder::update`.
        pub fn update(&mut self, price: f64, size: f64, ts_init: u64) {
            if ts_init < self.ts_last {
                return; // Not applicable — out of order
            }
            if self.open.is_none() {
                self.open = Some(price);
                self.high = Some(price);
                self.low = Some(price);
                self.initialized = true;
            } else {
                if price > self.high.unwrap() {
                    self.high = Some(price);
                }
                if price < self.low.unwrap() {
                    self.low = Some(price);
                }
            }
            self.close = Some(price);
            self.volume += size;
            self.count += 1;
            self.ts_last = ts_init;
            debug_assert!(self.high >= self.low, "OHLC invariant violated: high < low");
        }

        pub fn count(&self) -> usize {
            self.count
        }

        /// Build the bar at the given event/init timestamps (nautilus `BarBuilder::build`).
        pub fn build(&self, ts_event: u64, ts_init: u64) -> Bar {
            Bar::new(
                self.bar_type.clone(),
                self.open.unwrap(),
                self.high.unwrap(),
                self.low.unwrap(),
                self.close.unwrap(),
                self.volume,
                ts_event,
                ts_init,
            )
        }

        /// Build with the last-seen init timestamp (nautilus `BarBuilder::build_now`).
        pub fn build_now(&self) -> Bar {
            self.build(self.ts_last, self.ts_last)
        }

        /// Port of nautilus `BarBuilder::reset`.
        pub fn reset(&mut self) {
            self.initialized = false;
            self.ts_last = 0;
            self.count = 0;
            self.open = None;
            self.high = None;
            self.low = None;
            self.close = None;
            self.volume = 0.0;
        }
    }

    /// Time-bar aggregation as a fold: bucket every update into `ts / interval_ns`, emit the completed
    /// bar when the bucket advances (nautilus `TimeBarAggregator` + `BarAggregatorCore` semantics,
    /// without the clock/timer machinery — the bucket transition IS the timer). O(1) per update; the
    /// handler receives each completed bar exactly once.
    pub struct TimeBarAggregator {
        #[allow(dead_code)] // stored from construction; not read by the handler path today
        bar_type: BarType,
        builder: BarBuilder,
        interval_ns: u64,
        bucket: Option<u64>,
        last_ts: u64,
        #[allow(dead_code)] // constructed empty and never filled by the handler path today
        partials: Vec<Bar>,
    }

    impl TimeBarAggregator {
        pub fn new(bar_type: BarType) -> Self {
            let interval_ns = match bar_type.aggregation {
                BarAggregation::Time(ns) => ns,
                _ => panic!("TimeBarAggregator::new → not a time bar type"),
            };
            Self {
                bar_type: bar_type.clone(),
                builder: BarBuilder::new(bar_type),
                interval_ns,
                bucket: None,
                last_ts: 0,
                partials: Vec::new(),
            }
        }

        /// Feed one tick; when it closes the current interval, the completed bar is appended to
        /// `out` (nautilus's `build_and_send` on the bucket transition).
        pub fn update(&mut self, price: f64, size: f64, ts_init: u64, out: &mut Vec<Bar>) {
            if ts_init < self.last_ts {
                return;
            }
            self.last_ts = ts_init;
            let bucket = ts_init / self.interval_ns;
            match self.bucket {
                None => self.bucket = Some(bucket),
                Some(b) if b != bucket => {
                    out.push(self.builder.build(ts_init, ts_init));
                    self.builder.reset();
                    self.bucket = Some(bucket);
                }
                _ => {}
            }
            self.builder.update(price, size, ts_init);
        }

        /// The in-progress bar (nautilus's current-builder state).
        pub fn partial(&self) -> Option<Bar> {
            if self.builder.count() == 0 {
                return None;
            }
            Some(self.builder.build_now())
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // §2. Indicators — each an O(1) incremental state machine, ported verbatim
    //      (nautilus `crates/indicators/src/`)
    // ═══════════════════════════════════════════════════════════════════════════════

    /// `ExponentialMovingAverage::update_raw` — `α = 2/(period+1)`, first value seeds, `α·x + (1−α)·v`.
    #[derive(Clone, Debug)]
    pub struct Ema {
        pub period: usize,
        pub alpha: f64,
        pub value: f64,
        pub count: usize,
        pub initialized: bool,
    }

    impl Ema {
        pub fn new(period: usize) -> Self {
            assert!(period > 0, "Ema::new → period must be positive");
            Self {
                period,
                alpha: 2.0 / (period as f64 + 1.0),
                value: 0.0,
                count: 0,
                initialized: false,
            }
        }

        pub fn update_raw(&mut self, value: f64) {
            if self.count == 0 {
                self.value = value;
                self.count = 1;
                self.initialized = self.period == 1;
                return;
            }
            self.value = self.alpha.mul_add(value, (1.0 - self.alpha) * self.value);
            self.count += 1;
            if !self.initialized && self.count >= self.period {
                self.initialized = true;
            }
        }
    }

    /// `SimpleMovingAverage::process_raw` — a ring buffer + running sum; the oldest leaves the sum
    /// exactly when the window fills (nautilus's `sum -= oldest`).
    #[derive(Clone, Debug)]
    pub struct Sma {
        pub period: usize,
        pub value: f64,
        pub count: usize,
        sum: f64,
        buf: Vec<f64>,
        head: usize,
    }

    impl Sma {
        pub fn new(period: usize) -> Self {
            assert!(period > 0, "Sma::new → period must be > 0");
            Self {
                period,
                value: 0.0,
                count: 0,
                sum: 0.0,
                buf: Vec::with_capacity(period),
                head: 0,
            }
        }

        /// O(1): the ring overwrites the slot at the head once full — no shift (nautilus's ArrayDeque
        /// pop-front, same value evicted).
        pub fn update_raw(&mut self, price: f64) {
            if self.count == self.period {
                let oldest = self.buf[self.head];
                self.sum -= oldest;
                self.buf[self.head] = price;
                self.head = (self.head + 1) % self.period;
            } else {
                self.buf.push(price);
                self.count += 1;
                self.sum += price;
            }
            self.value = self.sum / self.count as f64;
        }

        pub fn initialized(&self) -> bool {
            self.count >= self.period
        }
    }

    /// `WilderMovingAverage::update_raw` — the RMA at `α = 1/period` (the Wilder smoothing RSI/ATR
    /// are built on).
    #[derive(Clone, Debug)]
    pub struct Wilder {
        pub period: usize,
        pub alpha: f64,
        pub value: f64,
        pub count: usize,
        pub initialized: bool,
    }

    impl Wilder {
        pub fn new(period: usize) -> Self {
            assert!(period > 0, "Wilder::new → period must be > 0");
            Self {
                period,
                alpha: 1.0 / period as f64,
                value: 0.0,
                count: 0,
                initialized: false,
            }
        }

        pub fn update_raw(&mut self, price: f64) {
            if self.count == 0 {
                self.value = price;
                self.count = 1;
                self.initialized = self.count >= self.period;
                return;
            }
            self.value = self.alpha.mul_add(price, (1.0 - self.alpha) * self.value);
            self.count += 1;
            if !self.initialized && self.count >= self.period {
                self.initialized = true;
            }
        }
    }

    /// `AverageTrueRange::update_raw` — the TR into a Wilder average, with the previous-close and
    /// value-floor modes.
    #[derive(Clone, Debug)]
    pub struct Atr {
        pub period: usize,
        pub value: f64,
        pub count: usize,
        pub initialized: bool,
        ma: Wilder,
        use_previous: bool,
        previous_close: f64,
        value_floor: f64,
    }

    impl Atr {
        pub fn new(period: usize, use_previous: bool, value_floor: f64) -> Self {
            Self {
                period,
                value: 0.0,
                count: 0,
                initialized: false,
                ma: Wilder::new(period),
                use_previous,
                previous_close: 0.0,
                value_floor,
            }
        }

        /// Port of nautilus `update_raw(high, low, close)`.
        pub fn update_raw(&mut self, high: f64, low: f64, close: f64) {
            if self.use_previous {
                if self.count == 0 {
                    self.previous_close = close;
                }
                let tr = f64::max(self.previous_close, high) - f64::min(low, self.previous_close);
                self.ma.update_raw(tr);
                self.previous_close = close;
            } else {
                self.ma.update_raw(high - low);
            }
            self.value = if self.value_floor == 0.0 || self.value_floor < self.ma.value {
                self.ma.value
            } else {
                self.value_floor
            };
            self.count += 1;
            if !self.initialized && self.count >= self.period {
                self.initialized = true;
            }
        }
    }

    /// `RelativeStrengthIndex::update_raw` — two Wilder averages over gain/loss, `100 − 100/(1+RS)`;
    /// a zero average-loss reads as the RSI max (nautilus's exact branch).
    #[derive(Clone, Debug)]
    pub struct Rsi {
        pub period: usize,
        pub rsi_max: f64,
        pub value: f64,
        pub count: usize,
        pub initialized: bool,
        average_gain: Wilder,
        average_loss: Wilder,
        last_value: f64,
    }

    impl Rsi {
        pub fn new(period: usize) -> Self {
            Self {
                period,
                rsi_max: 100.0,
                value: 0.0,
                count: 0,
                initialized: false,
                average_gain: Wilder::new(period),
                average_loss: Wilder::new(period),
                last_value: 0.0,
            }
        }

        /// Port of nautilus `update_raw(value)`.
        pub fn update_raw(&mut self, value: f64) {
            if self.count == 0 {
                self.last_value = value;
            }
            let gain = value - self.last_value;
            if gain > 0.0 {
                self.average_gain.update_raw(gain);
                self.average_loss.update_raw(0.0);
            } else if gain < 0.0 {
                self.average_loss.update_raw(-gain);
                self.average_gain.update_raw(0.0);
            } else {
                self.average_loss.update_raw(0.0);
                self.average_gain.update_raw(0.0);
            }
            self.count = self.average_gain.count;
            if !self.initialized && self.average_loss.initialized && self.average_gain.initialized {
                self.initialized = true;
            }
            if self.average_loss.value == 0.0 {
                self.value = self.rsi_max;
                self.last_value = value;
                return;
            }
            let rs = self.average_gain.value / self.average_loss.value;
            self.value = self.rsi_max - (self.rsi_max / (1.0 + rs));
            self.last_value = value;
            if !self.initialized && self.count >= self.period {
                self.initialized = true;
            }
        }
    }

    /// `BollingerBands::update_raw` — typical price `(h+l+c)/3` into an SMA, bands at `k·σ`. The σ
    /// read is a running `(Σ, Σ², n)` (the O(1) upgrade over nautilus's per-update `fast_std_with_mean`
    /// scan); the math is identical.
    #[derive(Clone, Debug)]
    pub struct Bollinger {
        pub period: usize,
        pub k: f64,
        pub upper: f64,
        pub middle: f64,
        pub lower: f64,
        pub initialized: bool,
        ma: Sma,
        ring: Vec<f64>,
        head: usize,
        sum: f64,
        sum_sq: f64,
        n: usize,
    }

    impl Bollinger {
        pub fn new(period: usize, k: f64) -> Self {
            Self {
                period,
                k,
                upper: 0.0,
                middle: 0.0,
                lower: 0.0,
                initialized: false,
                ma: Sma::new(period),
                ring: Vec::with_capacity(period),
                head: 0,
                sum: 0.0,
                sum_sq: 0.0,
                n: 0,
            }
        }

        /// Port of nautilus `update_raw(high, low, close)` with the running-moments σ — the ring is a
        /// circular buffer, so the eviction is O(1) (nautilus's per-update `fast_std_with_mean` scan
        /// is gone entirely).
        pub fn update_raw(&mut self, high: f64, low: f64, close: f64) {
            let typical = (high + low + close) / 3.0;
            if self.n < self.period {
                self.ring.push(typical);
                self.n += 1;
                self.sum += typical;
                self.sum_sq += typical * typical;
            } else {
                let old = self.ring[self.head];
                self.ring[self.head] = typical;
                self.head = (self.head + 1) % self.period;
                self.sum = self.sum - old + typical;
                self.sum_sq = self.sum_sq - old * old + typical * typical;
            }
            self.ma.update_raw(typical);
            let mean = self.ma.value;
            let std = if self.n > 1 {
                let var = (self.sum_sq - 2.0 * mean * self.sum + self.n as f64 * mean * mean)
                    / (self.n - 1) as f64;
                var.max(0.0).sqrt()
            } else {
                0.0
            };
            self.upper = self.k.mul_add(std, mean);
            self.middle = mean;
            self.lower = self.k.mul_add(-std, mean);
            if !self.initialized && self.n >= self.period {
                self.initialized = true;
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // §3. Analysis — nautilus's statistics as one fold
    //      (nautilus `crates/analysis/src/statistics/` + `statistic.rs` base helpers)
    // ═══════════════════════════════════════════════════════════════════════════════

    /// The O(1)-per-return accumulator behind every statistic nautilus computes from a returns
    /// series. `push` is O(1); every read is O(1). Formulas ported exactly:
    ///
    /// * volatility — Bessel-corrected std of daily bins × √period (`ReturnsVolatility`)
    /// * sharpe — mean/std of daily bins × √period (`SharpeRatio`)
    /// * sortino — mean / √(Σ min(r,0)²/n) of daily bins × √period (`SortinoRatio`)
    /// * max drawdown — peak-tracking `(peak − cum)/peak` over the arithmetic cumulative
    ///   (`MaxDrawdown`)
    /// * cagr — `(∏(1+r))^(period/days) − 1` over daily bins (`CAGR`)
    /// * calmar — `cagr / |max_dd|` (`CalmarRatio`)
    /// * profit factor — `Σr⁺ / |Σr⁻|` over raw returns (`ProfitFactor`)
    /// * skewness — `n/((n−1)(n−2))·Σz³` over daily bins (`ReturnsSkewness`)
    ///
    /// The daily bins are the port of `downsample_to_daily_bins`: returns are geometrically
    /// compounded per UTC day, `(1+r₁)(1+r₂) − 1`, into a [`apeiron`] table keyed by the day —
    /// the streaming face of nautilus's post-hoc BTreeMap.
    #[derive(Clone, Debug)]
    pub struct ReturnsFold {
        day: apeiron::map::hashtrinity::Table<u64, f64>,
        sum: f64,
        sum_sq: f64,
        sum_cube: f64,
        n: u64,
        cum: f64,
        peak: f64,
        max_dd: f64,
        gross_pos: f64,
        gross_neg: f64,
        log_prod: f64,
    }

    impl Default for ReturnsFold {
        fn default() -> Self {
            Self::new()
        }
    }

    impl ReturnsFold {
        pub fn new() -> Self {
            Self {
                day: apeiron::map::hashtrinity::Table::new(),
                sum: 0.0,
                sum_sq: 0.0,
                sum_cube: 0.0,
                n: 0,
                cum: 1.0,
                peak: 1.0,
                max_dd: 0.0,
                gross_pos: 0.0,
                gross_neg: 0.0,
                log_prod: 0.0,
            }
        }

        /// Fold one return in, O(1). `ts` is nanoseconds since epoch (the nautilus `UnixNanos`).
        pub fn push(&mut self, ret: f64, ts: u64) {
            self.sum += ret;
            self.sum_sq += ret * ret;
            self.sum_cube += ret * ret * ret;
            self.n += 1;
            self.cum *= 1.0 + ret;
            if self.cum > self.peak {
                self.peak = self.cum;
            }
            let dd = (self.peak - self.cum) / self.peak;
            if dd > self.max_dd {
                self.max_dd = dd;
            }
            if ret > 0.0 {
                self.gross_pos += ret;
            } else if ret < 0.0 {
                self.gross_neg += ret;
            }
            if ret > -1.0 {
                self.log_prod += (1.0 + ret).ln();
            }
            // geometric compounding into the UTC day bucket (port of `downsample_to_daily_bins`)
            let nanos_per_day = 86_400_000_000_000;
            let day_start = ts - (ts % nanos_per_day);
            let compound = match self.day.get(&day_start) {
                Some(&e) => (1.0_f64 + e).mul_add(1.0 + ret, -1.0_f64),
                None => ret,
            };
            self.day.put(day_start, compound);
        }

        /// The daily-binned returns (each day's geometric compound), for the ported formulas.
        fn daily(&self) -> Vec<f64> {
            self.day.iter().map(|(_, v)| *v).collect()
        }

        /// Bessel-corrected std (the `calculate_std` base helper).
        fn std(&self, xs: &[f64]) -> f64 {
            let n = xs.len() as f64;
            if n < 2.0 {
                return f64::NAN;
            }
            let mean = xs.iter().sum::<f64>() / n;
            let variance = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
            variance.sqrt()
        }

        pub fn n(&self) -> u64 {
            self.n
        }

        /// `ReturnsVolatility` — annualized Bessel std of the daily bins.
        pub fn volatility(&self, period: f64) -> f64 {
            let daily = self.daily();
            let s = self.std(&daily);
            if s.is_nan() {
                return f64::NAN;
            }
            s * period.sqrt()
        }

        /// `SharpeRatio`.
        pub fn sharpe(&self, period: f64) -> f64 {
            let daily = self.daily();
            if daily.is_empty() {
                return f64::NAN;
            }
            let mean = daily.iter().sum::<f64>() / daily.len() as f64;
            let s = self.std(&daily);
            if s < f64::EPSILON {
                return f64::NAN;
            }
            mean / s * period.sqrt()
        }

        /// `SortinoRatio` — downside `√(Σ min(r,0)²/n)` in the denominator.
        pub fn sortino(&self, period: f64) -> f64 {
            let daily = self.daily();
            let n = daily.len() as f64;
            if n == 0.0 {
                return f64::NAN;
            }
            let mean = daily.iter().sum::<f64>() / n;
            let downside = (daily
                .iter()
                .filter(|&&x| x < 0.0)
                .map(|x| x.powi(2))
                .sum::<f64>()
                / n)
                .sqrt();
            if downside < f64::EPSILON {
                return f64::NAN;
            }
            mean / downside * period.sqrt()
        }

        /// `MaxDrawdown` — the peak-tracking drawdown, a fraction of the peak.
        pub fn max_drawdown(&self) -> f64 {
            self.max_dd
        }

        /// `CAGR` over the daily bins.
        pub fn cagr(&self, period: f64) -> f64 {
            let days = self.day.len().max(1) as f64;
            let ending = self.cum;
            if ending < 0.0 {
                return f64::NAN;
            }
            ending.powf(period / days) - 1.0
        }

        /// `CalmarRatio` — `cagr / |max_dd|`.
        pub fn calmar(&self, period: f64) -> f64 {
            let cagr = self.cagr(period);
            if self.max_dd.abs() < f64::EPSILON {
                return f64::NAN;
            }
            cagr / self.max_dd.abs()
        }

        /// `ProfitFactor` — `Σr⁺ / |Σr⁻|` (zero returns excluded, as nautilus does).
        pub fn profit_factor(&self) -> f64 {
            if self.gross_neg == 0.0 {
                return f64::NAN;
            }
            (self.gross_pos / self.gross_neg).abs()
        }

        /// `ReturnsSkewness` over the daily bins.
        pub fn skewness(&self) -> f64 {
            let daily = self.daily();
            let n = daily.len();
            if n < 3 {
                return f64::NAN;
            }
            let nf = n as f64;
            let mean = daily.iter().sum::<f64>() / nf;
            let s = self.std(&daily);
            if s == 0.0 || !s.is_finite() {
                return f64::NAN;
            }
            let sum_cubed: f64 = daily.iter().map(|x| ((x - mean) / s).powi(3)).sum();
            nf / ((nf - 1.0) * (nf - 2.0)) * sum_cubed
        }

        /// The raw-returns mean (Bessel-free, the `ReturnsAvg` shape).
        pub fn mean(&self) -> f64 {
            if self.n == 0 {
                return 0.0;
            }
            self.sum / self.n as f64
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const NS: u64 = 1_000_000_000;

        #[test]
        fn bar_builder_tracks_ohlc() {
            let mut b = BarBuilder::new(BarType::time("BTCUSDT", 300 * NS));
            b.update(100.0, 1.0, NS);
            b.update(102.0, 2.0, 2 * NS);
            b.update(99.0, 1.0, 3 * NS);
            b.update(101.0, 5.0, 4 * NS);
            let bar = b.build_now();
            assert_eq!(
                (bar.open, bar.high, bar.low, bar.close),
                (100.0, 102.0, 99.0, 101.0)
            );
            assert_eq!(bar.volume, 9.0);
            assert_eq!(bar.ts_event, 4 * NS);
            // out-of-order updates are ignored (nautilus guard)
            b.update(200.0, 1.0, 2 * NS);
            assert_eq!(b.build_now().high, 102.0);
        }

        #[test]
        fn time_bar_aggregator_buckets() {
            let mut agg = TimeBarAggregator::new(BarType::time("BTCUSDT", 5 * 60 * NS));
            let mut out = Vec::new();
            // two ticks in bucket 0, two in bucket 1, one in bucket 2
            agg.update(100.0, 1.0, 0 * NS, &mut out);
            agg.update(101.0, 2.0, 1 * NS, &mut out);
            agg.update(102.0, 1.0, 300 * NS, &mut out);
            agg.update(103.0, 1.0, 301 * NS, &mut out);
            assert_eq!(out.len(), 1, "bucket transition at 5min must emit one bar");
            let first = &out[0];
            assert_eq!(
                (first.open, first.high, first.low, first.close),
                (100.0, 101.0, 100.0, 101.0)
            );
            assert_eq!(first.volume, 3.0);
            agg.update(104.0, 4.0, 600 * NS, &mut out);
            assert_eq!(out.len(), 2);
            assert_eq!(out[1].open, 102.0);
            assert_eq!(out[1].close, 103.0);
            assert_eq!(out[1].volume, 2.0);
        }

        #[test]
        fn ema_matches_hand_computation() {
            let mut e = Ema::new(3);
            for x in [1.0, 2.0, 3.0] {
                e.update_raw(x);
            }
            // seeded at 1.0, then 0.5·2 + 0.5·1 = 1.5, then 0.5·3 + 0.5·1.5 = 2.25
            assert!((e.value - 2.25).abs() < 1e-12);
            assert!(e.initialized);
        }

        #[test]
        fn rsi_max_on_monotonic_up() {
            let mut r = Rsi::new(14);
            for i in 1..60 {
                r.update_raw(i as f64);
            }
            assert_eq!(
                r.value, 100.0,
                "monotonic up → RSI max (zero average loss branch)"
            );
        }

        #[test]
        fn atr_uses_true_range() {
            // gap-up bars: TR = high - prev_close
            let mut a = Atr::new(3, true, 0.0);
            a.update_raw(100.0, 95.0, 99.0);
            a.update_raw(110.0, 100.0, 109.0);
            // bar 1: TR = max(99,100) - min(95,99) = 5 (seeds the Wilder)
            // bar 2: TR = max(99,110) - min(100,99) = 11 → 1/3·11 + 2/3·5 = 7
            assert!((a.value - 7.0).abs() < 1e-12);
            a.update_raw(111.0, 101.0, 110.0);
            // bar 3: TR = max(109,111) - min(101,109) = 10 → 1/3·10 + 2/3·7 = 8
            assert!((a.value - 8.0).abs() < 1e-12);
        }

        #[test]
        fn returns_fold_matches_nautilus_formulas() {
            let mut rf = ReturnsFold::new();
            // 100 days, alternating ±: gives a deterministic series
            let mut cum = 1.0;
            let mut peak = 1.0;
            let mut exp_dd = 0.0;
            for i in 0..100 {
                let r = if i % 2 == 0 { 0.01 } else { -0.005 };
                rf.push(r, i as u64 * 86_400_000_000_000);
                cum *= 1.0 + r;
                if cum > peak {
                    peak = cum;
                }
                let dd = (peak - cum) / peak;
                if dd > exp_dd {
                    exp_dd = dd;
                }
            }
            assert!((rf.max_drawdown() - exp_dd).abs() < 1e-12);
            // geometric daily compounding: each day is one return, so ∏(1+r) = cum
            assert!((rf.cagr(252.0) - (cum.powf(252.0 / 100.0) - 1.0)).abs() < 1e-9);
            // profit factor: 50 wins × 0.01 / 50 losses × 0.005 = 2.0
            assert!((rf.profit_factor() - 2.0).abs() < 1e-9);
            // vol: Bessel std of the daily bins × √252; hand-check via the fold's own std
            let daily: Vec<f64> = (0..100)
                .map(|i| if i % 2 == 0 { 0.01 } else { -0.005 })
                .collect();
            let n = daily.len() as f64;
            let mean = daily.iter().sum::<f64>() / n;
            let sd = (daily.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
            assert!((rf.volatility(252.0) - sd * 252.0f64.sqrt()).abs() < 1e-9);
        }

        #[test]
        fn bollinger_bands_are_centered() {
            let mut b = Bollinger::new(5, 2.0);
            for i in 1..=10 {
                b.update_raw(
                    10.0 + i as f64,
                    10.0 + i as f64 - 1.0,
                    10.0 + i as f64 - 0.5,
                );
            }
            assert!(b.initialized);
            assert!((b.middle - b.ma.value).abs() < 1e-12);
            assert!(b.upper >= b.middle && b.lower <= b.middle);
            assert!(b.upper > b.lower);
        }
    }
}

pub mod speclane {
    //! Spectral κ — the **distributional** resonance code that recalls by MEANING, not spelling.
    //!
    //! (This module was `modelfold::spectral` until the reconcile merge. It is the **addressing /
    //! recall lane** — `SpectralEmbed` + `SpectralLane`, the key behind `SERVEFOLD_SPECTRAL` /
    //! `SERVEFOLD_LANE`. [`crate::spectral`] is a separate, independently-written port of the same
    //! `SpectralFold.lean` primitives aimed at *representation learning* (`Coupling`,
    //! `SpectralEncoder`); the two are parallel developments, not duplicates — keep both.)
    //!
    //! The surface SimHash [`crate::resonance_code`] hashes the literal bytes, so "king" and "monarch"
    //! (no shared bytes) never collide — measured: no margin ([[resonance-recall-fold-measured]]). This
    //! module is the proven fix: `SpectralFold` (`Runtime/SpectralFold.lean`) + `SpectralRecall.lean`.
    //!
    //! The recipe (three primitives, `couplingFromPairs → specTopModes → specEmbed`):
    //!   1. **coupling** — the co-occurrence B/U accumulator `C[a][b]` over a skip-gram window (a apeiron
    //!      [`Table`] of the cell's `+` merge); "king" and "monarch" contact the SAME neighbours (crown,
    //!      throne, reign) → they are `C`-twins (`SpectralRecall.twin_same_component`).
    //!   2. **collapse** — `specTopModes`: power-iterate `cover ∘ deflate` to the top eigenmodes (the spinor
    //!      loop's `B/(1−A)` fixed point, `spectral_step_fixes_eigenvector`), O(edges), no eigensolver.
    //!   3. **embedding** — `specEmbed`: a node's coordinates across the modes = its distributional feature
    //!      vector, read off the counter's OWN geometry (no training, no transformer).
    //!
    //! `SpectralRecall.semantic_recall` then proves κ = `specEmbed ∘ node` makes `C`-twins recall together:
    //! a memory filed under "king" comes back for "monarch". The SimHash of the embedding ([`SpectralEmbed::code`])
    //! is the LSH quantization whose multi-table vote margin `agree − max distractor vote` is governed by
    //! `LSHRecall.needle_beats_iff`.

    use apeiron::map::hashtrinity::Table;

    /// The B/U merge for the coupling accumulator — a co-occurrence bump adds weights (the cell's `+`).
    fn add_w(old: f64, new: f64) -> f64 {
        old + new
    }

    /// A spectral embedding of a symbol alphabet — the distributional κ substrate. `modes[k] = (λ_k, v_k)`
    /// are the top eigenmodes of the co-occurrence coupling; `embed(i)` reads node `i`'s coordinate in each.
    pub struct SpectralEmbed {
        /// `(eigenvalue, eigenvector over the n nodes)` for each retained mode, dominant first.
        pub modes: Vec<(f64, Vec<f64>)>,
        /// The alphabet size (number of nodes).
        pub n: usize,
        /// The coupling `C` as sparse rows `rows[a] = [(b, C[a][b])]` — kept so the perturbation bound
        /// (`SpectralRecall.embedding_gap_le` / `margin_from_profile`) can be checked against the metal.
        pub rows: Vec<Vec<(u32, f64)>>,
        /// **Precomputed embedding table** `etab[i]` = node `i`'s `|λ|½`-weighted coords (mode 0 skipped) — the
        /// engine: `embed(i)` is a token-indexed lookup, `pool` a mean over rows, no per-token allocation/sqrt.
        /// This is what makes folding the corpus lane (25M positions) and per-token retrieval tractable.
        etab: Vec<f64>,
        /// The embedding dimension (retained discriminative modes).
        pub dim: usize,
        /// Per-token HUBNESS bias `r(t)` (empty until [`SpectralEmbed::fit_hub`] runs) — the retrieval-score
        /// anisotropy fix that `sim_hub` subtracts.
        hub: Vec<f64>,
    }

    impl SpectralEmbed {
        /// **Build the coupling + collapse it (`couplingFromPairs → specTopModes`).** `tokens` is the id
        /// stream (bytes, BPE ids, or word ids), `n` the alphabet size. Co-occurrence = symbols within
        /// `±window` of each other (the skip-gram company). `r_modes` modes, `iters` power iterations.
        pub fn from_cooccurrence(
            tokens: &[u32],
            n: usize,
            window: usize,
            r_modes: usize,
            iters: usize,
        ) -> Self {
            Self::build(tokens, n, window, r_modes, iters, false)
        }

        /// As [`from_cooccurrence`](Self::from_cooccurrence), with symmetric normalization of the coupling
        /// `C'[a][b] = C[a][b]/√(degₐ·deg_b)` (the normalized-Laplacian / diffusion embedding). This removes
        /// the raw-frequency confound so distributionally-similar words become genuine NEAR-profile twins —
        /// the form `SpectralRecall.margin_from_profile` needs to certify near-twin recall on real text.
        pub fn from_cooccurrence_normalized(
            tokens: &[u32],
            n: usize,
            window: usize,
            r_modes: usize,
            iters: usize,
        ) -> Self {
            Self::build(tokens, n, window, r_modes, iters, true)
        }

        /// **Diagonal whitening — the approved `ttl_semantic` whitened key, and law 4's proven case.**
        /// Standardize each embedding dimension to mean-0 / var-1 over the FREQUENCY-weighted token stream:
        /// `etab[i][d] ← (etab[i][d] − μ_d) / σ_d`. This is exactly servefold's `whiten` (`(h−μ)/σ` per dim,
        /// calibrated over the key distribution) that closed paraphrase/alias — it removes the shared-frame
        /// ANISOTROPY (the dominant direction that makes every window key collide), restoring the retrieval
        /// margin (`GenerationCoherenceLaws.whitening_isotropizes` / `raw_margin_anisotropy_bound`). Diagonal
        /// affine whitening commutes with the mean-pool, so whitening the rows whitens the pooled key. Call
        /// once before building a [`SpectralLane`].
        pub fn whiten_diag(&mut self, tokens: &[u32]) {
            let d = self.dim;
            let (mut sum, mut sumsq, mut cnt) = (vec![0f64; d], vec![0f64; d], 0f64);
            for &t in tokens {
                let ti = t as usize;
                if ti >= self.n {
                    continue;
                }
                let row = &self.etab[ti * d..ti * d + d];
                for k in 0..d {
                    sum[k] += row[k];
                    sumsq[k] += row[k] * row[k];
                }
                cnt += 1.0;
            }
            if cnt < 1.0 {
                return;
            }
            let mu: Vec<f64> = (0..d).map(|k| sum[k] / cnt).collect();
            let sg: Vec<f64> = (0..d)
                .map(|k| ((sumsq[k] / cnt - mu[k] * mu[k]).max(1e-12)).sqrt())
                .collect();
            for i in 0..self.n {
                for k in 0..d {
                    let v = &mut self.etab[i * d + k];
                    *v = (*v - mu[k]) / sg[k];
                }
            }
        }

        fn build(
            tokens: &[u32],
            n: usize,
            window: usize,
            r_modes: usize,
            iters: usize,
            normalize: bool,
        ) -> Self {
            // 1. the coupling — the B/U accumulator over the skip-gram pairs (apeiron Table, the `+` merge).
            //    symmetric: a co-occurrence bumps both directions (the web's undirected edge).
            let mut tab: Table<(u32, u32), f64> = Table::new();
            for i in 0..tokens.len() {
                let a = tokens[i];
                if a as usize >= n {
                    continue;
                }
                let lo = i.saturating_sub(window);
                let hi = (i + window + 1).min(tokens.len());
                for j in lo..hi {
                    if j == i {
                        continue;
                    }
                    let b = tokens[j];
                    if b as usize >= n {
                        continue;
                    }
                    // distance-decayed weight (GloVe/word2vec skip-gram): closer company counts more.
                    let w = 1.0 / ((i as isize - j as isize).unsigned_abs() as f64);
                    tab.insert_with((a, b), w, add_w);
                }
            }
            // materialize the sparse rows the power iteration reads (specApply's own nonzeros, O(edges)).
            let mut rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
            for ((a, b), &w) in tab.iter() {
                rows[*a as usize].push((*b, w));
            }
            // **Each row sorted by column** (`[ORDER-FREE]`). Every downstream reduction over a row is an
            // f64 Σ — the degree below, and `spec_apply`'s `s += c * v[b]`, which the power iteration runs
            // `iters` times per mode — and f64 `+` is commutative but NOT associative, so a row left in
            // `Table` address order made the eigenvectors (hence the embeddings, `etab`, `hub`, and every
            // nearest-neighbour decision `fit_hub` then near-ties on) a function of the table's capacity.
            // Sorting is paid ONCE per build, against `iters · r_modes` passes that consume it.
            for r in rows.iter_mut() {
                r.sort_unstable_by_key(|&(b, _)| b);
            }
            // symmetric normalization `C[a][b] /= √(degₐ·deg_b)` — removes the frequency confound so
            // distributional twins become near-profile twins (the diffusion / normalized-Laplacian embedding).
            if normalize {
                let deg: Vec<f64> = rows
                    .iter()
                    .map(|r| r.iter().map(|&(_, w)| w).sum::<f64>().max(1e-12))
                    .collect();
                for a in 0..n {
                    let da = deg[a].sqrt();
                    for (b, w) in rows[a].iter_mut() {
                        *w /= da * deg[*b as usize].sqrt();
                    }
                }
            }

            // 2. the spinor collapse — top-r eigenmodes by power iteration (`specTopModes`, deflating each).
            let mut modes: Vec<(f64, Vec<f64>)> = Vec::new();
            for m in 0..r_modes {
                let mut v = cover(&spec_init(n, m));
                for _ in 0..iters {
                    v = cover(&spec_deflate_apply(n, &rows, &modes, &v));
                }
                let av = spec_deflate_apply(n, &rows, &modes, &v);
                let lam = vdot(&v, &av);
                modes.push((lam, v));
            }
            // precompute the dense embedding table (|λ|½-weighted coords, skip the Perron mode 0) — flat
            // row-major `etab[i*dim + m]` so `embed`/`pool` are lookups, not per-token recompute+alloc.
            let dim = modes.len().saturating_sub(1);
            let mut etab = vec![0.0f64; n * dim];
            for (m, (lam, v)) in modes.iter().skip(1).enumerate() {
                let w = lam.abs().sqrt();
                for i in 0..n {
                    etab[i * dim + m] = w * v[i];
                }
            }
            SpectralEmbed {
                modes,
                n,
                rows,
                etab,
                dim,
                hub: Vec::new(),
            }
        }

        /// **The HUBNESS statistic — the second anisotropy fix, one pass, no training.**
        ///
        /// Whitening ([`whiten_diag`](Self::whiten_diag)) isotropizes the *axes*; it does not remove the
        /// remaining asymmetry of nearest-neighbour retrieval: some tokens are HUBS that sit close to
        /// everything, so a query's true match can lose to a hub it merely resembles. `r(t)` = the mean of
        /// `t`'s top-`k` cosines against a random reference sample is exactly that per-token bias, and
        /// subtracting it from both sides (`sim_hub` below = CSLS, Conneau et al. 2017,
        /// arXiv:1710.04087 §2.3) removes it. It is a corpus STATISTIC — one pass, closed form, no
        /// gradients — and it is the same object Law 4 governs (the retrieval metric's anisotropy;
        /// `GenerationCoherenceLaws.whitening_isotropizes` / `raw_margin_anisotropy_bound`), applied at the
        /// SCORE level rather than the coordinate level.
        ///
        /// MEASURED (`bin/harness.rs` `[AC2-KEY]`, paraphrased retrieval, disjoint eval tokens): whitened
        /// cosine 90.8% → **95.5%** at 16 candidates, 71.0% → **76.5%** at 96, 53.0% → **57.5%** at 200 —
        /// while a bilinear key TRAINED on the same data (either by the O(1) ridge fold or by early-stopped
        /// Adam, i.e. an attention QK) does NOT beat plain cosine. The free statistic wins; the trained
        /// metric does not.
        ///
        /// `sample` reference tokens (0 = all), `k` neighbours averaged. Call after whitening.
        pub fn fit_hub(&mut self, sample: usize, k: usize) {
            let d = self.dim;
            let step = if sample == 0 || sample >= self.n {
                1
            } else {
                (self.n / sample).max(1)
            };
            let refs: Vec<u32> = (0..self.n as u32).step_by(step).collect();
            let norm = |e: &[f64]| e.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            let rn: Vec<f64> = refs.iter().map(|&t| norm(self.embed_ref(t))).collect();
            let mut hub = vec![0.0f64; self.n];
            let mut top: Vec<f64> = Vec::with_capacity(refs.len());
            for i in 0..self.n {
                let e = &self.etab[i * d..i * d + d];
                let ni = norm(e);
                top.clear();
                for (ri, &t) in refs.iter().enumerate() {
                    if t as usize == i {
                        continue;
                    }
                    let o = &self.etab[t as usize * d..t as usize * d + d];
                    let dot: f64 = e.iter().zip(o).map(|(x, y)| x * y).sum();
                    top.push(dot / (ni * rn[ri]));
                }
                top.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap());
                let m = k.min(top.len()).max(1);
                hub[i] = top.iter().take(m).sum::<f64>() / m as f64;
            }
            self.hub = hub;
        }

        /// Token `i`'s hubness bias `r(i)` (0 until [`fit_hub`](Self::fit_hub) has run).
        #[inline]
        pub fn hub(&self, i: u32) -> f64 {
            self.hub.get(i as usize).copied().unwrap_or(0.0)
        }

        /// **The hubness-corrected similarity** `2·cos(a,b) − r(a) − r(b)` — use this, not raw cosine, for
        /// content-addressed retrieval once [`fit_hub`](Self::fit_hub) has run. Identical ranking to cosine
        /// when the biases are equal; strictly better when they are not (measured above).
        pub fn sim_hub(&self, a: u32, b: u32) -> f64 {
            2.0 * cosine(self.embed_ref(a), self.embed_ref(b)) - self.hub(a) - self.hub(b)
        }

        /// Node `i`'s embedding row (precomputed) — a slice, no allocation.
        #[inline]
        pub fn embed_ref(&self, i: u32) -> &[f64] {
            &self.etab[i as usize * self.dim..(i as usize + 1) * self.dim]
        }

        /// **The proof-exact κ — `SpectralRecall.signKey`**, packed into a `u64`: bit `m` = `sign(v_m[i])` for
        /// each retained discriminative mode (skipping the Perron mode 0, ≤ 64 modes). `near_twin_signKey`
        /// proves two nodes share this key when every mode's coordinate margin `|v_m[i]−v_m[j]| < |v_m[i]|`
        /// survives the profile gap — so king ≈ monarch (near-twins) get the SAME key, recall fires. The
        /// |λ|½ weighting of [`embed`] is sign-preserving, so this is the sign of the embedding too.
        pub fn sign_key(&self, i: u32) -> u64 {
            let mut k = 0u64;
            for (m, (_, v)) in self.modes.iter().skip(1).take(64).enumerate() {
                if v[i as usize] > 0.0 {
                    k |= 1u64 << m;
                }
            }
            k
        }

        /// The number of discriminative modes whose sign bit agrees between `i` and `j` (Hamming agreement of
        /// the sign keys). The proof predicts this equals the count of modes where the margin condition holds.
        pub fn sign_agree(&self, i: u32, j: u32) -> u32 {
            let used = (self.modes.len().saturating_sub(1)).min(64) as u32;
            let diff = (self.sign_key(i) ^ self.sign_key(j)) & ((1u128 << used) - 1) as u64;
            used - diff.count_ones()
        }

        /// **`embedding_gap_le` on the metal** — for mode `m`, `(LHS, RHS)` of `|λ|·|vᵢ−vⱼ| ≤ Σₖ|Cᵢₖ−Cⱼₖ|·|vₖ|`.
        /// The theorem guarantees `LHS ≤ RHS` (up to float error); a violation means the port's eigenvectors
        /// aren't real eigenvectors. `RHS` is the weighted profile distance.
        pub fn gap_bound(&self, m: usize, i: u32, j: u32) -> (f64, f64) {
            let (lam, v) = &self.modes[m];
            let lhs = lam.abs() * (v[i as usize] - v[j as usize]).abs();
            // Σₖ |Cᵢₖ − Cⱼₖ| · |vₖ|  — merge the two sparse coupling rows.
            let mut acc = 0.0;
            let (ri, rj) = (&self.rows[i as usize], &self.rows[j as usize]);
            // the sparse row merge IS `insertWith(+)` — two folds into one accumulator, order-free.
            let mut seen: apeiron::map::hashtrinity::CoordMap<u32, f64> =
                apeiron::map::hashtrinity::CoordMap::coordinate();
            for &(k, w) in ri {
                seen.insert_with(k, w, |new, old| new + old);
            }
            for &(k, w) in rj {
                seen.insert_with(k, -w, |new, old| new + old);
            }
            for (k, &d) in seen.iter() {
                acc += d.abs() * v[k as usize].abs();
            }
            (lhs, acc)
        }

        /// **`margin_from_profile` on the metal** — for mode `m`, is `Σₖ|Cᵢₖ−Cⱼₖ|·|vₖ| < |λ|·|vᵢ|`? When true,
        /// the theorem guarantees the per-mode sign bit agrees (the "how close is close enough" condition).
        pub fn margin_ok(&self, m: usize, i: u32, j: u32) -> bool {
            let (lam, v) = &self.modes[m];
            let (_, rhs) = self.gap_bound(m, i, j);
            rhs < lam.abs() * v[i as usize].abs()
        }

        /// **`specEmbed`, eigenvalue-scaled** — node `i`'s coordinate in every retained mode, each weighted by
        /// `|λ_k|^½` (the LSA scaling `Λ^½V`). Skips mode 0 (the Perron/constant mode — same for every node, no
        /// discrimination), exactly as `SpectralFold.fold` reads modes 1... The |λ| weight down-ranks the
        /// small-eigenvalue tail (near-noise eigenvectors) so they don't swamp the SimHash — the difference
        /// between a clean semantic embedding and one drowned by junk modes when `r_modes` exceeds the rank.
        pub fn embed(&self, i: u32) -> Vec<f64> {
            self.embed_ref(i).to_vec()
        }

        /// **Mean-pool a token window into one embedding** — the standard phrase/sentence vector (average of
        /// the member word vectors). This is the `node : Ctx → embedding` of `SpectralRecall.near_twin_recall`
        /// for a multi-token context: a cue and its paraphrase pool to NEAR embeddings (each content word maps
        /// near its synonym), so their SimHash κ resonates. Out-of-vocab / absent tokens contribute nothing.
        pub fn pool(&self, window: &[u32]) -> Vec<f64> {
            let mut acc = vec![0.0f64; self.dim];
            self.pool_into(window, &mut acc);
            acc
        }

        /// Mean-pool into a reused buffer `acc` (len `dim`) — no allocation on the hot path (the retrieval engine).
        #[inline]
        pub fn pool_into(&self, window: &[u32], acc: &mut [f64]) {
            acc.iter_mut().for_each(|a| *a = 0.0);
            let mut cnt = 0.0f64;
            for &t in window {
                if (t as usize) < self.n {
                    let e = self.embed_ref(t);
                    for (a, x) in acc.iter_mut().zip(e) {
                        *a += x;
                    }
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                for a in acc.iter_mut() {
                    *a /= cnt;
                }
            }
        }

        /// **The spectral κ** — the SimHash (random-hyperplane sign code) of a node's embedding. Two nodes
        /// with (near-)equal embeddings — `C`-twins like king/monarch — get the same code, so a memory keyed
        /// on one recalls for the other (`SpectralRecall.semantic_recall`). `r_bits ≤ 64`.
        pub fn code(&self, i: u32, r_bits: u32) -> u64 {
            code_of(&self.embed(i), r_bits)
        }
    }

    /// **The token-level spectral recall lane** (`ResonanceRecall.Store` with the distributional κ): a counter
    /// keyed by the SimHash of the context window's mean-pooled spectral embedding instead of the literal token
    /// suffix — `κ(window) → [(next-token, count)]`. [`SpectralLane::fold`] is `add` (bump the bucket of
    /// `κ(window)`); [`SpectralLane::counts`] is `recall` (a banded content-addressed `get`). It recovers the
    /// PARAPHRASED far cue the literal suffix lane structurally misses (`near_twin_recall`): a persona/goal cue
    /// queried in new words still lands in a bucket it filled, at O(1) and haystack-independent.
    pub struct SpectralLane {
        tab: Table<u64, Vec<(u32, i32)>>,
        embed: std::sync::Arc<SpectralEmbed>,
        /// Tokens of context pooled into the κ (the window the resonance code summarises).
        pub w: usize,
        /// Bits per LSH table (each table has `2^tbits` buckets — its selectivity).
        pub tbits: u32,
        /// Number of INDEPENDENT LSH tables (distinct hyperplane families). A window is stored under each
        /// table's `tbits`-bit SimHash; a query matches a table when its code collides — recall fires at
        /// `agree ≥ 1` (`LSHRecall.clean_recall`) and the margin `agree − distractor votes` grows with the
        /// count of tables whose hash still merges query with cue (the graceful-degradation knob).
        pub tables: u32,
        /// Precomputed hyperplanes `hp[(t*tbits + r)*dim + d]` — the LSH projections, so the SimHash is a dot
        /// product not a per-query splitmix recompute (the other half of the engine fix).
        hp: Vec<f64>,
        dim: usize,
    }

    impl SpectralLane {
        /// A lane over `w`-token windows: `tables` independent `tbits`-bit SimHash tables of the pooled
        /// embedding (the LSHRecall multi-table vote). Total buckets `tables·2^tbits` — pick `tbits` for
        /// selectivity (~8 keeps the distractor floor near zero), `tables` for tolerance (more tables recover
        /// weaker near-twins). NOT slices of one code — independent hyperplanes, so `agree` amplifies properly.
        pub fn new(
            embed: std::sync::Arc<SpectralEmbed>,
            w: usize,
            tbits: u32,
            tables: u32,
        ) -> Self {
            assert!(
                (1..=24).contains(&tbits),
                "tbits 1..=24 (2^tbits buckets/table)"
            );
            assert!(w >= 1, "window needs ≥1 token");
            assert!(tables >= 1, "≥1 table");
            let dim = embed.dim;
            // precompute the hyperplane coords with the SAME splitmix `band_code` uses (so semantics match).
            let mut hp = vec![0.0f64; tables as usize * tbits as usize * dim];
            for t in 0..tables as u64 {
                for r in 0..tbits {
                    for d in 0..dim {
                        hp[(t as usize * tbits as usize + r as usize) * dim + d] =
                            splitmix_coord(r, d, t);
                    }
                }
            }
            SpectralLane {
                tab: Table::new(),
                embed,
                w,
                tbits,
                tables,
                hp,
                dim,
            }
        }

        /// Fast keyed buckets for a pooled embedding `e` — one dot product per bit against the precomputed
        /// hyperplanes, no splitmix. Bit `r` of table `t` = `sign(⟨e, hp[t,r]⟩)`; key = `(t<<40)|code`.
        fn keys_of_fast(&self, e: &[f64]) -> Vec<u64> {
            (0..self.tables as usize)
                .map(|t| {
                    let mut code = 0u64;
                    for r in 0..self.tbits as usize {
                        let base = (t * self.tbits as usize + r) * self.dim;
                        let mut acc = 0.0;
                        for d in 0..self.dim {
                            acc += e[d] * self.hp[base + d];
                        }
                        if acc >= 0.0 {
                            code |= 1u64 << r;
                        }
                    }
                    ((t as u64) << 40) | code
                })
                .collect()
        }

        fn pooled_keys(&self, window: &[u32]) -> Vec<u64> {
            let mut buf = vec![0.0f64; self.dim];
            self.embed.pool_into(window, &mut buf);
            self.keys_of_fast(&buf)
        }

        /// `add` (train): bump each table's bucket of the window's pooled κ with the observed next token.
        pub fn fold(&mut self, toks: &[u32]) {
            for i in self.w..toks.len() {
                let label = toks[i];
                for k in self.pooled_keys(&toks[i - self.w..i]) {
                    self.tab.insert_with(k, vec![(label, 1)], bump_tok);
                }
            }
        }

        /// Fold a single `(cue window, payload)` binding — the planted needle (one write per table, order-free).
        pub fn fold_one(&mut self, window: &[u32], payload: u32) {
            self.fold_one_w(window, payload, 1);
        }

        /// **MIRAS surprise-weighted write** — bump each band-bucket of the window's κ by `weight` (the
        /// payload's surprise = info, `MirasCountLM`) instead of `1`. A surprising binding (rare payload) is
        /// retained strongly, predictable filler weakly, so informative bindings DOMINATE their buckets by
        /// construction — the retrieval-strength lever, and the exact-count retention gate (no learned decay;
        /// forgetting is an exact unfold with a negative weight, `hebb_comm` ⇒ order-free). `weight ≥ 1`.
        pub fn fold_one_w(&mut self, window: &[u32], payload: u32, weight: i32) {
            for k in self.pooled_keys(window) {
                self.tab.insert_with(k, vec![(payload, weight)], bump_tok);
            }
        }

        /// `recall` (read): merge continuation counts across every table whose bucket the query lands in — the
        /// content-addressed `get`. `None` if no table matches. The paraphrase resonates here where literal misses.
        pub fn counts(&self, window: &[u32]) -> Option<Vec<(u32, i32)>> {
            let mut merged: Vec<(u32, i32)> = Vec::new();
            for k in self.pooled_keys(window) {
                if let Some(t) = self.tab.get(&k) {
                    for &(b, c) in t {
                        match merged.iter_mut().find(|(bb, _)| *bb == b) {
                            Some(e) => e.1 += c,
                            None => merged.push((b, c)),
                        }
                    }
                }
            }
            (!merged.is_empty()).then_some(merged)
        }

        /// **The LSHRecall vote read** — for each token, how many of the query's tables place it in their
        /// bucket (`LSHRecall.vote`). This is the retrieval signal that survives DILUTION: a needle bound in
        /// `agree` tables gets vote `agree`, while a coincidental distractor (in 1 non-matching table) gets
        /// vote 1 — so the needle out-votes every distractor even when the summed COUNT is drowned by the
        /// non-matching tables' mass. `LSHRecall.clean_recall`: recall ⟺ the needle's vote exceeds the rest.
        pub fn vote_counts(&self, window: &[u32]) -> Option<Vec<(u32, i32)>> {
            // `CoordMap`, not a std hash map: the key is a `u32` token, so it IS its own address
            // (`Coord::coord`) and `Regen` stores NO key at all. And the accumulate is
            // `insert_with(tok, 1, +)` — apeiron's ONE mutator, i.e. `insertWith`, the B/U fold.
            // Written against std's map this was the same arithmetic with the algebra thrown away:
            // order-freedom (`Web.preduceAt_schedule_free`), exact merge, exact unlearn. It also paid
            // SipHash13 per probe and an allocation per call, and `gather_lane` calls this 249 times
            // per gather.
            let mut votes: apeiron::map::hashtrinity::CoordMap<u32, i32> =
                apeiron::map::hashtrinity::CoordMap::coordinate();
            // `seen` carries the table EPOCH rather than being cleared per table: a token counts as
            // already-voted for table `ti` iff its stored epoch is `ti`. One table, no reset, no
            // per-table allocation — the dedup becomes a fold like everything else.
            let mut seen: apeiron::map::hashtrinity::CoordMap<u32, u32> =
                apeiron::map::hashtrinity::CoordMap::coordinate();
            for (ti, k) in self.pooled_keys(window).into_iter().enumerate() {
                let ep = ti as u32 + 1;
                if let Some(t) = self.tab.get(&k) {
                    for &(tok, _) in t {
                        if seen.get(&tok).copied() != Some(ep) {
                            seen.insert_with(tok, ep, |new, _old| new);
                            votes.insert_with(tok, 1, |new, old| new + old); // one vote per TABLE
                        }
                    }
                }
            }
            (!votes.is_empty()).then(|| votes.iter().map(|(k, &v)| (k, v)).collect())
        }

        /// The multi-table agreement between two windows — `#{tables : code_t(a)==code_t(b)}` (`LSHRecall.agree`),
        /// the exact retrieval margin signal. Recall fires when this is ≥ 1.
        pub fn window_agree(&self, a: &[u32], b: &[u32]) -> u32 {
            let (ka, kb) = (self.pooled_keys(a), self.pooled_keys(b));
            ka.iter().zip(kb.iter()).filter(|(x, y)| x == y).count() as u32
        }
    }

    /// Append into the lane's bucket — O(1) (no linear-find dedup), so folding a corpus is O(edges), not
    /// quadratic in bucket size. Duplicates accumulate; `counts` sums them (= the true count) and `vote_counts`
    /// dedups per table at read time (a token in a table's bucket is one vote regardless of multiplicity).
    fn bump_tok(mut old: Vec<(u32, i32)>, new: Vec<(u32, i32)>) -> Vec<(u32, i32)> {
        old.extend(new);
        old
    }

    /// The SimHash of an embedding vector: bit `r` = sign of `⟨e, h_r⟩` against a hash-derived random
    /// hyperplane `h_r` (splitmix over `(r, dim)` — no stored params). The LSH quantization of the
    /// continuous embedding into the `ResonanceLane`'s `u64` code.
    pub fn code_of(e: &[f64], r_bits: u32) -> u64 {
        let mut code = 0u64;
        for r in 0..r_bits {
            let mut acc = 0.0f64;
            for (d, &x) in e.iter().enumerate() {
                // splitmix64 of (r, d) → a deterministic N(0,1)-ish projection coordinate in [-1,1].
                let mut z = (r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (d as u64).wrapping_add(0x1234_5678);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let h = (z as f64 / u64::MAX as f64) * 2.0 - 1.0;
                acc += x * h;
            }
            if acc >= 0.0 {
                code |= 1u64 << r;
            }
        }
        code
    }

    /// A `band_bits`-bit SimHash of `e` under table `table` (its own hyperplane family, via the `table`
    /// seed) — one LSH table's code. `LSHRecall.agree(q,c) = #{table : band_code(q)==band_code(c)}`; the
    /// multi-table vote whose margin `agree − max distractor vote` governs graceful degradation.
    pub fn band_code(e: &[f64], band_bits: u32, table: u64) -> u64 {
        let mut code = 0u64;
        for r in 0..band_bits {
            let mut acc = 0.0f64;
            for (d, &x) in e.iter().enumerate() {
                acc += x * splitmix_coord(r, d, table);
            }
            if acc >= 0.0 {
                code |= 1u64 << r;
            }
        }
        code
    }

    /// One hyperplane coordinate — splitmix64 of `(bit, dim, table)` → a deterministic projection in `[-1,1]`.
    /// Shared by [`band_code`] and [`SpectralLane`]'s precomputed hyperplanes so the two agree bit-for-bit.
    #[inline]
    pub fn splitmix_coord(r: u32, d: usize, table: u64) -> f64 {
        let mut z = (r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (d as u64).wrapping_add(0x1234_5678)
            ^ table.wrapping_mul(0xD1B5_4A32_D192_ED03);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z as f64 / u64::MAX as f64) * 2.0 - 1.0
    }

    /// The multi-table agreement of two embeddings — `#{t<T : band_code_t(a)==band_code_t(b)}` (`LSHRecall.agree`).
    pub fn agree(a: &[f64], b: &[f64], band_bits: u32, tables: u64) -> u32 {
        (0..tables)
            .filter(|&t| band_code(a, band_bits, t) == band_code(b, band_bits, t))
            .count() as u32
    }

    /// Cosine similarity of two embeddings — the continuous margin behind the LSH collision probability.
    pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
        for i in 0..a.len().min(b.len()) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        if na < 1e-12 || nb < 1e-12 {
            0.0
        } else {
            dot / (na.sqrt() * nb.sqrt())
        }
    }

    /// Cosine DISTANCE `1 - (a·b) / (‖a‖‖b‖)`, `f32` — the diarization-embedding sibling of
    /// [`cosine`]. Kept as its own `f32` function rather than converting to `f64` and calling
    /// [`cosine`]: this runs inside an `O(n²)` pairwise frame loop, so an f64 conversion would add a
    /// real per-call allocation, and its degenerate-vector convention differs on purpose — near-zero
    /// vectors read as distance `0.0` (same speaker), not `1.0` — so it cannot share [`cosine`]'s
    /// guard either. Returns `0.0` for two near-zero vectors.
    pub fn cosine_distance_f32(a: &[f32], b: &[f32]) -> f32 {
        let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
        for (x, y) in a.iter().zip(b) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        let denom = (na.sqrt()) * (nb.sqrt());
        if denom < 1e-8 {
            return 0.0;
        }
        1.0 - (dot / denom)
    }

    // ── the spinor-collapse primitives (ported 1:1 from SpectralFold.lean) ──

    /// `cover` — normalize to the unit sphere (`x = B/U` at the vector: divide the drag `U` out).
    fn cover(w: &[f64]) -> Vec<f64> {
        let nrm = vnorm(w);
        if nrm < 1e-12 {
            w.to_vec()
        } else {
            w.iter().map(|x| x / nrm).collect()
        }
    }

    fn vnorm(v: &[f64]) -> f64 {
        v.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    fn vdot(v: &[f64], w: &[f64]) -> f64 {
        v.iter().zip(w).map(|(a, b)| a * b).sum()
    }

    /// `specApply` — the coupling operator `(C v)[a] = Σ_(b,c)∈row a  c·v[b]` (the sparse fold, O(edges)).
    fn spec_apply(n: usize, rows: &[Vec<(u32, f64)>], v: &[f64]) -> Vec<f64> {
        let mut o = vec![0.0; n];
        for a in 0..n {
            let mut s = 0.0;
            for &(b, c) in &rows[a] {
                s += c * v[b as usize];
            }
            o[a] = s;
        }
        o
    }

    /// `specDeflateApply` — `C v − Σ_k λ_k⟪v_k,v⟫ v_k`, projecting out the found modes so the next power
    /// iteration lands on the next eigenmode.
    fn spec_deflate_apply(
        n: usize,
        rows: &[Vec<(u32, f64)>],
        modes: &[(f64, Vec<f64>)],
        v: &[f64],
    ) -> Vec<f64> {
        let mut o = spec_apply(n, rows, v);
        for (lam, vk) in modes {
            let p = lam * vdot(vk, v);
            for i in 0..n {
                o[i] -= p * vk[i];
            }
        }
        o
    }

    /// `specInit` — a deterministic mode-varied seed (zero ambient randomness, reproducible): `cos((i+1)(m+1))`.
    fn spec_init(n: usize, m: usize) -> Vec<f64> {
        (0..n).map(|i| (((i + 1) * (m + 1)) as f64).cos()).collect()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The kernel lands on the dominant eigenvector — `[[2,1],[1,2]]` → λ=3, v=(1,1)/√2 (SpectralFold #guard).
        #[test]
        fn power_iteration_finds_dominant_eigenvector() {
            let rows = vec![vec![(0u32, 2.0), (1, 1.0)], vec![(0u32, 1.0), (1, 2.0)]];
            let mut modes: Vec<(f64, Vec<f64>)> = Vec::new();
            let mut v = cover(&spec_init(2, 0));
            for _ in 0..64 {
                v = cover(&spec_deflate_apply(2, &rows, &modes, &v));
            }
            let lam = vdot(&v, &spec_deflate_apply(2, &rows, &modes, &v));
            assert!((lam - 3.0).abs() < 1e-6, "λ={lam}");
            assert!((v[0].abs() - v[1].abs()).abs() < 1e-6, "v={v:?}");
            modes.push((lam, v));
        }

        /// **THE THESIS, IN ONE ASSERTION.** A paraphrase that shares NO exact n-gram with the stored fact
        /// is retrieved by the fuzzy lane and MISSED by the exact store.
        ///
        /// This is the whole reason the vote lane exists. `ColdStore`'s recall is proven complete ∧ sound
        /// (`FinderRecall.cold_retrieve_exact_complete`) — but under `κ = id`, and
        /// `GenerationCoherenceLaws.literal_retrieval_is_inert_on_novel_context` (Law 1) proves `κ = id`
        /// returns the EMPTY bucket on a context never seen verbatim, which is what generation emits. So an
        /// unbounded exact store is unbounded, exact, and silent exactly where the far axis is measured;
        /// no amount of capacity changes that, and only a different key does.
        ///
        /// Here tokens 2 and 3 are distributional twins (identical skip-gram company), so the stored window
        /// `[0,2,1]` and the query `[0,3,1]` pool to near-equal embeddings and collide in at least one
        /// table (`LSHRecall.clean_recall`: recall ⟺ `agree ≥ 1`), while their exact 3-grams differ and
        /// `ColdStore::find` cannot fire.
        #[test]
        fn fuzzy_lane_recalls_the_paraphrase_the_exact_store_misses() {
            // A stream where 2 and 3 keep the same company (0 and 1), and 4 keeps different company (5).
            let toks: Vec<u32> = vec![0, 2, 1, 0, 2, 1, 0, 3, 1, 0, 3, 1, 5, 4, 5, 5, 4, 5];
            let se = std::sync::Arc::new(SpectralEmbed::from_cooccurrence(&toks, 6, 2, 4, 200));
            // sanity: the twins really are twins in this embedding, else the test proves nothing
            assert!(
                cosine(&se.embed(2), &se.embed(3)) > cosine(&se.embed(2), &se.embed(4)),
                "2 and 3 must be nearer each other than 2 is to 4, or the fixture is wrong"
            );

            const PAYLOAD: u32 = 99;
            let mut lane = SpectralLane::new(se, 3, 6, 8);
            lane.fold_one(&[0, 2, 1], PAYLOAD); // the fact, stated one way

            // (1) the FUZZY lane fires on the paraphrase, and the vote IS the coverage measure.
            let votes = lane
                .vote_counts(&[0, 3, 1])
                .expect("the paraphrase must land in some table");
            let (_, agree) = votes
                .iter()
                .find(|&&(t, _)| t == PAYLOAD)
                .copied()
                .expect("the stored payload must be among the votes");
            assert!(
                agree >= 1,
                "LSHRecall.clean_recall: recall <=> agree >= 1, got {agree}"
            );

            // (2) the EXACT store cannot: the query's 3-gram was never said.
            let mut cold = crate::ColdStore::new(1 << 10, 3);
            let mut stream: Vec<u32> = vec![7, 7, 7];
            stream.extend_from_slice(&[0, 2, 1, PAYLOAD]); // the same fact, in the same words
            cold.fold(&stream);
            assert_eq!(
                cold.find(&[0, 2, 1]),
                Some(6),
                "the literal key must find the literal fact"
            );
            assert_eq!(
                cold.find(&[0, 3, 1]),
                None,
                "Law 1: the exact lane is INERT on a context never seen verbatim"
            );
        }

        /// Co-occurrence twins get the same embedding → the same κ (`semantic_recall`). Two synthetic nodes
        /// (2, 3) that contact the SAME neighbours land on equal embeddings; a distinct node does not.
        #[test]
        fn twins_share_code() {
            // nodes 2 and 3 are twins: both co-occur only with the "context" nodes 0 and 1. node 4 is distinct
            // (co-occurs with node 5). Build the stream so the skip-gram company is identical for 2 and 3.
            let toks: Vec<u32> = vec![0, 2, 1, 0, 2, 1, 0, 3, 1, 0, 3, 1, 5, 4, 5, 5, 4, 5];
            let se = SpectralEmbed::from_cooccurrence(&toks, 6, 2, 4, 200);
            let (e2, e3, e4) = (se.embed(2), se.embed(3), se.embed(4));
            let twin_cos = cosine(&e2, &e3);
            let distinct_cos = cosine(&e2, &e4);
            assert!(
                twin_cos > distinct_cos,
                "twin {twin_cos} should beat distinct {distinct_cos}"
            );
        }
    }
}

pub mod foldnet {
    //! foldnet — a deep, streaming, multimodal network trained by the closed-form FOLD (no SGD).
    //!
    //! The three rungs from the linear head ([`crate::foldtrain`]) up to training arbitrary models on
    //! one node, each realized by the same fold:
    //!
    //! - **Deep** (rung 1): fixed random nonlinear feature layers (`tanh(R·x)`, `R` random) followed by
    //!   a fold-trained ridge readout — the closed-form deep-training method (a random-feature network /
    //!   ELM is a universal approximator; the expressive power is the nonlinear expansion, the *training*
    //!   is the ridge solve). Stack the layers for depth. No gradients, no epochs, no learning rate.
    //! - **Streaming** (rung 2): batches are folded incrementally ([`FoldNet::fold`]) into the fixed-size
    //!   drag/cross — training memory is `O(feat²)`, independent of the dataset size; the data streams
    //!   through once. Order-free and shardable ([`FoldNet::merge`]): train shards on separate machines,
    //!   add the fold states, get the identical model. Exactly reversible ([`crate::foldtrain::FoldTrainer::unfold`]).
    //! - **Multimodal** (rung 3): each modality has its own input adapter (a random projection to the
    //!   shared feature space); every modality then flows through the SAME hidden stack and the SAME
    //!   fold-trained head. The fold is modality-agnostic — it eats feature rows; the adapter is the only
    //!   per-modality piece.
    //!
    //! And **arbitrary precision**: the readout quantizes to fp16 / 4-bit / 3-trit ([`FoldNet::quantize_head`])
    //! using the fold's own drag as the Gram — the model that trains on one node also serves small.
    //!
    //! Grounding: the readout is [`crate::foldtrain`] (`Train.ridgeHead_unique`, `Train.gram_stack`,
    //! `Train.streaming_law`); the random feature map is the fixed nonlinear expansion those theorems
    //! are applied on top of.

    use crate::foldtrain::{FoldTrainer, LinearHead};

    /// A fixed random projection + `tanh` nonlinearity — one deep feature layer. Untrained (the ELM
    /// principle: random features are expressive; the fold trains the readout). Deterministic from `seed`.
    pub struct RandomLayer {
        /// Weight `[out_dim, in_dim]`, row-major; drawn `~ U(−1,1)·gain/√in_dim` so the preactivation
        /// spans `tanh`'s nonlinear range (small weights collapse `tanh` to a linear map — no expansion).
        w: Vec<f32>,
        /// Per-unit random bias `~ U(−2,2)` — shifts each `tanh` off the origin so the features are not
        /// all odd functions (the bias is what makes the random-feature map a universal approximator).
        b: Vec<f32>,
        in_dim: usize,
        out_dim: usize,
    }

    impl RandomLayer {
        /// A new random layer `in_dim → out_dim`, seeded (reproducible). Gain `2.5` puts unit-scale
        /// inputs into `tanh`'s bend.
        #[must_use]
        pub fn new(in_dim: usize, out_dim: usize, seed: u64) -> Self {
            let mut s = seed.max(1);
            let mut draw = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / 16_777_216.0 - 0.5 // U(−0.5, 0.5)
            };
            let scale = 5.0 / (in_dim as f32).sqrt(); // gain 2.5 over the ±0.5 draw
            let w = (0..out_dim * in_dim).map(|_| draw() * scale).collect();
            let b = (0..out_dim).map(|_| draw() * 4.0).collect(); // U(−2, 2)
            RandomLayer {
                w,
                b,
                in_dim,
                out_dim,
            }
        }

        /// The raw weight block `[out_dim, in_dim]`, row-major.
        ///
        /// Exposed so a caller that applies this layer in a tight inner loop — a convolution over
        /// millions of image patches, where [`RandomLayer::map`]'s per-call `Vec` allocation would
        /// dominate the arithmetic — can read the SAME deterministic draw instead of re-deriving it
        /// and silently getting a different (and unreproducible) basis.
        #[must_use]
        pub fn weights(&self) -> &[f32] {
            &self.w
        }

        /// The per-unit bias `[out_dim]`. See [`RandomLayer::weights`].
        #[must_use]
        pub fn biases(&self) -> &[f32] {
            &self.b
        }

        /// Input width.
        #[must_use]
        pub fn in_dim(&self) -> usize {
            self.in_dim
        }

        /// Output width.
        #[must_use]
        pub fn out_dim(&self) -> usize {
            self.out_dim
        }

        /// Map a batch `x` (`[rows, in_dim]`) → `tanh(x·Wᵀ + b)` (`[rows, out_dim]`).
        #[must_use]
        pub fn map(&self, x: &[f32], rows: usize) -> Vec<f32> {
            let (di, out) = (self.in_dim, self.out_dim);
            let mut y = vec![0f32; rows * out];
            for r in 0..rows {
                let xr = &x[r * di..r * di + di];
                for o in 0..out {
                    let wr = &self.w[o * di..o * di + di];
                    let acc: f32 = self.b[o] + wr.iter().zip(xr).map(|(&a, &c)| a * c).sum::<f32>();
                    y[r * out + o] = acc.tanh();
                }
            }
            y
        }
    }

    /// A deep, streaming, multimodal fold-network: per-modality adapters → shared random hidden stack →
    /// fold-trained ridge head.
    pub struct FoldNet {
        /// One input adapter per modality (`modality_dim[i] → shared`), the only per-modality weights.
        adapters: Vec<RandomLayer>,
        /// The shared random nonlinear hidden stack (the depth).
        hidden: Vec<RandomLayer>,
        /// Feature dim the head reads (the last stack width, or `shared` if no hidden layers).
        feat: usize,
        out: usize,
        /// The fold state for the readout (accumulates across batches / modalities / shards).
        trainer: FoldTrainer,
        head: Option<LinearHead>,
    }

    impl FoldNet {
        /// Build a network: `modality_dims` (one input width per modality) → `shared` → `hidden_dims`
        /// (the random nonlinear stack) → `out` classes. `ridge` is the readout's λ.
        #[must_use]
        pub fn new(
            modality_dims: &[usize],
            shared: usize,
            hidden_dims: &[usize],
            out: usize,
            ridge: f64,
            seed: u64,
        ) -> Self {
            let adapters = modality_dims
                .iter()
                .enumerate()
                .map(|(i, &d)| RandomLayer::new(d, shared, seed ^ (0xA5A5 * (i as u64 + 1))))
                .collect();
            let mut hidden = Vec::new();
            let mut prev = shared;
            for (i, &h) in hidden_dims.iter().enumerate() {
                hidden.push(RandomLayer::new(prev, h, seed ^ (0x5A5A * (i as u64 + 1))));
                prev = h;
            }
            FoldNet {
                adapters,
                hidden,
                feat: prev,
                out,
                trainer: FoldTrainer::new(prev, out, ridge, true),
                head: None,
            }
        }

        /// The feature dim the readout trains on.
        #[must_use]
        pub fn feat_dim(&self) -> usize {
            self.feat
        }

        /// Expand a batch of `modality` inputs through its adapter + the shared hidden stack →
        /// `[rows, feat]` features (the readout's input). Modality-agnostic past the adapter.
        #[must_use]
        pub fn expand(&self, x: &[f32], rows: usize, modality: usize) -> Vec<f32> {
            let mut h = self.adapters[modality].map(x, rows);
            for layer in &self.hidden {
                h = layer.map(&h, rows);
            }
            h
        }

        /// STREAMING: fold one batch of `modality` inputs `x` (`[rows, modality_dim]`) with one-hot
        /// targets `y` (`[rows, out]`) into the readout's fold state. Bounded memory, single pass.
        pub fn fold(&mut self, x: &[f32], y: &[f32], rows: usize, modality: usize) {
            let feats = self.expand(x, rows, modality);
            self.trainer.fold(&feats, y, rows);
        }

        /// SHARDED: add another network's fold state (order-free — `Train.gram_stack`). The adapters /
        /// hidden layers must be identical (same seeds); only the fold state combines.
        pub fn merge(&mut self, other: &FoldNet) {
            self.trainer.merge(&other.trainer);
        }

        /// Solve the readout from the accumulated fold state (the unique ridge head).
        pub fn solve(&mut self) {
            self.head = Some(self.trainer.solve(None));
        }

        /// Predict class per row for a `modality` batch (after [`FoldNet::solve`]).
        #[must_use]
        pub fn predict(&self, x: &[f32], rows: usize, modality: usize) -> Vec<usize> {
            let feats = self.expand(x, rows, modality);
            self.head
                .as_ref()
                .expect("solve() first")
                .argmax(&feats, rows)
        }

        /// **Raw continuous output** per row — the regression read. `out=1` gives a scalar
        /// prediction (RUL, temperature, …); `out=k` gives the k outputs' values (not classes).
        /// The same solved head as [`predict`](Self::predict), read without the argmax.
        #[must_use]
        pub fn predict_continuous(&self, x: &[f32], rows: usize, modality: usize) -> Vec<f64> {
            let feats = self.expand(x, rows, modality);
            self.head
                .as_ref()
                .expect("solve() first")
                .predict(&feats, rows)
        }

        /// The feature Gram `XᵀX` (`[feat, feat]`) — the readout drag minus the bias augmentation — for
        /// quantizing the head. (The bias is the last augmented dim; the top-left block is the features.)
        #[must_use]
        pub fn feature_gram(&self) -> Vec<f64> {
            let d = self.trainer.aug_dim();
            let u = self.trainer.drag();
            let f = self.feat;
            let mut g = vec![0f64; f * f];
            for i in 0..f {
                for j in 0..f {
                    g[i * f + j] = u[i * d + j];
                }
            }
            g
        }

        /// Quantize the solved head in place to `variant` (`"fp16" | "q4" | "tern3"`) using the fold's
        /// own drag as the Gram — arbitrary-precision serving of the fold-trained model.
        pub fn quantize_head(&mut self, variant: &str) {
            let head = self.head.as_ref().expect("solve() first");
            let (out, f) = (self.out, self.feat);
            let gram = self.feature_gram();
            let w32: Vec<f32> = head.weight.iter().map(|&v| v as f32).collect();
            let wq: Vec<f32> = match variant {
                "fp16" => w32.iter().map(|&v| f16_round(v)).collect(),
                "q4" => crate::quant::gptq::gptq_affine(&w32, out, f, &gram, 15, 32).wq,
                "tern3" => crate::quant::gptq::gptq_ternary(&w32, out, f, &gram, 3, 32).wq,
                _ => panic!("unknown precision {variant}"),
            };
            self.head = Some(LinearHead {
                in_features: f,
                out_features: out,
                weight: wq.iter().map(|&v| f64::from(v)).collect(),
                bias: head.bias.clone(),
            });
        }
    }

    /// f32 → nearest f16 → f32 (the fp16 rung of the precision dial).
    fn f16_round(v: f32) -> f32 {
        let b = v.to_bits();
        let (s, e, m) = ((b >> 16) & 0x8000, ((b >> 23) & 0xff) as i32, b & 0x7f_ffff);
        if e == 0xff {
            return v;
        }
        let e16 = e - 112;
        let h: u16 = if e16 >= 31 {
            (s | 0x7c00) as u16
        } else if e16 <= 0 {
            s as u16
        } else {
            let rem = m & 0x1fff;
            let up = u32::from(rem > 0x1000 || (rem == 0x1000 && (m >> 13) & 1 == 1));
            (s | ((e16 as u32) << 10) | (m >> 13)) as u16 + up as u16
        };
        let (hs, he, hm) = (
            (u32::from(h) >> 15) & 1,
            (u32::from(h) >> 10) & 0x1f,
            u32::from(h) & 0x3ff,
        );
        if he == 0 {
            let val = hm as f32 * (-24f32).exp2();
            if hs == 1 {
                -val
            } else {
                val
            }
        } else if he == 0x1f {
            v
        } else {
            f32::from_bits((hs << 31) | ((he + 112) << 23) | (hm << 13))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::foldtrain::one_hot;

        fn rng(s: &mut u64) -> f32 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            (*s >> 40) as f32 / 16_777_216.0 - 0.5
        }

        /// The XOR / concentric-ring task: NOT linearly separable. A linear fold is stuck at chance; the
        /// deep fold-net (random nonlinear features + ridge readout) solves it — depth via the fold.
        fn xor_ring(n: usize, seed: u64) -> (Vec<f32>, Vec<usize>) {
            let mut s = seed;
            let mut x = vec![0f32; n * 2];
            let mut y = vec![0usize; n];
            for r in 0..n {
                let (a, b) = (rng(&mut s) * 2.0, rng(&mut s) * 2.0);
                x[r * 2] = a;
                x[r * 2 + 1] = b;
                y[r] = usize::from((a > 0.0) ^ (b > 0.0)); // XOR quadrants
            }
            (x, y)
        }

        fn accuracy(net: &FoldNet, x: &[f32], y: &[usize], n: usize, modality: usize) -> f64 {
            net.predict(x, n, modality)
                .iter()
                .zip(y)
                .filter(|(a, b)| a == b)
                .count() as f64
                / n as f64
        }

        /// Rung 1 (deep): the nonlinear task a linear model cannot fit, fit closed-form by the fold-net.
        #[test]
        fn deep_solves_nonlinear() {
            let (xtr, ytr) = xor_ring(2000, 1);
            let (xte, yte) = xor_ring(1000, 2);
            // linear (no hidden stack) — chance on XOR.
            let mut lin = FoldNet::new(&[2], 2, &[], 2, 1.0, 7);
            lin.fold(&xtr, &one_hot(&ytr, 2), 2000, 0);
            lin.solve();
            let lin_acc = accuracy(&lin, &xte, &yte, 1000, 0);
            // deep (random nonlinear features) — solves it.
            let mut net = FoldNet::new(&[2], 256, &[256], 2, 1.0, 7);
            net.fold(&xtr, &one_hot(&ytr, 2), 2000, 0);
            net.solve();
            let net_acc = accuracy(&net, &xte, &yte, 1000, 0);
            assert!(
                lin_acc < 0.65,
                "linear should be near chance on XOR, got {lin_acc}"
            );
            assert!(
                net_acc > 0.90,
                "deep fold-net should solve XOR, got {net_acc}"
            );
        }

        /// Rung 2 (streaming): folding the data in many small batches equals folding it all at once
        /// (order-free), and two shards merged equal the whole — bounded state, no full-data residency.
        #[test]
        fn streaming_and_sharded_equal_whole() {
            let (x, y) = xor_ring(2400, 5);
            let yoh = one_hot(&y, 2);
            // whole
            let mut whole = FoldNet::new(&[2], 128, &[128], 2, 1.0, 3);
            whole.fold(&x, &yoh, 2400, 0);
            whole.solve();
            // streamed in 24 batches of 100
            let mut streamed = FoldNet::new(&[2], 128, &[128], 2, 1.0, 3);
            for b in 0..24 {
                streamed.fold(
                    &x[b * 100 * 2..(b + 1) * 100 * 2],
                    &yoh[b * 100 * 2..(b + 1) * 100 * 2],
                    100,
                    0,
                );
            }
            streamed.solve();
            // two shards merged
            let mut sa = FoldNet::new(&[2], 128, &[128], 2, 1.0, 3);
            let mut sb = FoldNet::new(&[2], 128, &[128], 2, 1.0, 3);
            sa.fold(&x[..1200 * 2], &yoh[..1200 * 2], 1200, 0);
            sb.fold(&x[1200 * 2..], &yoh[1200 * 2..], 1200, 0);
            sa.merge(&sb);
            sa.solve();
            let w = whole.head.as_ref().unwrap();
            let dev = |o: &LinearHead| {
                w.weight
                    .iter()
                    .zip(&o.weight)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max)
            };
            assert!(
                dev(streamed.head.as_ref().unwrap()) < 1e-7,
                "streamed != whole"
            );
            assert!(
                dev(sa.head.as_ref().unwrap()) < 1e-7,
                "merged shards != whole"
            );
        }

        /// Rung 3 (multimodal): two modalities with different input widths share ONE fold-trained head
        /// via per-modality adapters; the head classifies both. + arbitrary-precision serving (tern3).
        #[test]
        fn multimodal_shared_head_and_quantized() {
            // modality 0: 2-d XOR; modality 1: a 5-d embedding of the SAME label (different width).
            let (x0, y) = xor_ring(2000, 9);
            let mut s = 99u64;
            let x1: Vec<f32> = (0..2000 * 5)
                .map(|i| {
                    let lbl = y[i / 5] as f32;
                    (lbl * 2.0 - 1.0) * 0.8 + rng(&mut s) * 0.5 // label-carrying 5-d features
                })
                .collect();
            let yoh = one_hot(&y, 2);
            let mut net = FoldNet::new(&[2, 5], 128, &[128], 2, 1.0, 4);
            net.fold(&x0, &yoh, 2000, 0); // modality 0
            net.fold(&x1, &yoh, 2000, 1); // modality 1 — SAME head
            net.solve();
            let (xt0, yt) = xor_ring(500, 11);
            let acc0 = accuracy(&net, &xt0, &yt, 500, 0);
            assert!(acc0 > 0.85, "modality 0 through the shared head: {acc0}");
            // serve at 3-trit — accuracy holds.
            net.quantize_head("tern3");
            let acc_q = accuracy(&net, &xt0, &yt, 500, 0);
            assert!(
                acc_q > 0.80,
                "tern3-served head should hold accuracy: {acc_q}"
            );
        }
    }
}

#[allow(missing_docs)] // Documentation backlog: this module predates the crate-wide `missing_docs` lint. Scoped here, not crate-wide; document new public items as you add them.
pub mod rotorlm {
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

    use crate::quant::gptq::{gptq_ternary, round_ternary};

    fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Parameter-free RMSNorm — the bound that keeps the residual stream and the rotor carry from the
    /// cubic-per-layer blow-up (`x_{l+1} ~ x + x³` unnormalized): returns `(x/rms, rms)` with
    /// `rms = √(mean x² + ε)`. The rotor is only an isometry (`AttentionSpinor.rotor_isometry`) on a
    /// bounded input; the norm is what makes that hold across depth.
    fn rmsnorm(x: &[f64]) -> (Vec<f64>, f64) {
        let d = x.len() as f64;
        let r = (x.iter().map(|v| v * v).sum::<f64>() / d + 1e-6).sqrt();
        (x.iter().map(|v| v / r).collect(), r)
    }

    /// Reverse-mode through `y = x/rms`: `dx_k = dy_k/r − x_k·(Σ_j x_j dy_j)/(d·r³)`.
    fn rmsnorm_bwd(dy: &[f64], x: &[f64], r: f64) -> Vec<f64> {
        let d = x.len() as f64;
        let dot: f64 = x.iter().zip(dy).map(|(a, b)| a * b).sum();
        (0..x.len())
            .map(|k| dy[k] / r - x[k] * dot / (d * r * r * r))
            .collect()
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
            (
                base,
                base + d * d,
                base + 2 * d * d,
                base + 3 * d * d,
                base + 4 * d * d,
                base + 4 * d * d + h,
            )
        }
        fn uoff(&self) -> usize {
            self.v_sz * self.d + self.layers * layer_np(self.d, self.h)
        }
        pub fn n_params(&self) -> usize {
            self.v_sz * self.d + self.layers * layer_np(self.d, self.h) + self.d * self.v_sz
        }
        pub fn new(v_sz: usize, d: usize, h: usize, layers: usize, seed: u64) -> RotorLM {
            let mut m = RotorLM {
                v_sz,
                d,
                h,
                hd: d / h,
                layers,
                p: Vec::new(),
            };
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
            (0..out_n)
                .map(|i| (0..in_n).map(|j| w[i * in_n + j] * x[j]).sum())
                .collect()
        }

        /// One rotor-attention layer at token `t`: reads `x_in`, advances the per-head carry `s`, returns
        /// `(q, k, v, att)` for the cache and `o = Wo·att`. Residual add is done by the caller.
        #[allow(clippy::too_many_arguments)]
        fn layer_fwd(
            &self,
            l: usize,
            x_in: &[f64],
            s: &mut [Vec<f64>],
        ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
            let (d, h, hd) = (self.d, self.h, self.hd);
            let (wq, wk, wv, wo, goff, thoff) = self.loff(l);
            let (xn, _) = rmsnorm(x_in); // pre-norm: the projections read the bounded input
            let q = Self::matvec(&self.p[wq..wq + d * d], &xn, d, d);
            let k = Self::matvec(&self.p[wk..wk + d * d], &xn, d, d);
            let vv = Self::matvec(&self.p[wv..wv + d * d], &xn, d, d);
            let mut att = vec![0f64; d];
            for hh in 0..h {
                let (g, cs, sn) = (
                    sigmoid(self.p[goff + hh]),
                    self.p[thoff + hh].cos(),
                    self.p[thoff + hh].sin(),
                );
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
                let (xfn, _) = rmsnorm(&x); // final norm feeds the unembed
                let logits = Self::matvec(&self.p[uoff..uoff + d * v], &xfn, v, d);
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
            RotorLM {
                v_sz: v,
                d,
                h: self.h,
                hd: self.hd,
                layers: self.layers,
                p,
            }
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
                    let (xn, _) = rmsnorm(xin); // Wq/Wk/Wv read the normed input
                    for i in 0..d {
                        for j in 0..d {
                            gq[l][i * d + j] += xn[i] * xn[j];
                            gwo[l][i * d + j] += att[i] * att[j];
                        }
                    }
                }
            }
            for t in 0..t_len {
                let (xfn, _) = rmsnorm(&c.xf[t]); // the unembed reads the final-normed residual
                for i in 0..d {
                    for j in 0..d {
                        gu[i * d + j] += xfn[i] * xfn[j];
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
            RotorLM {
                v_sz: v,
                d,
                h: self.h,
                hd: self.hd,
                layers: ll,
                p,
            }
        }

        /// A fresh O(1) decode carry (zero state) — the fixed per-(layer,head) rotor state, independent
        /// of context length.
        pub fn decode_state(&self) -> RotorState {
            RotorState {
                s: vec![vec![vec![0f64; self.hd * self.hd]; self.h]; self.layers],
                pos: 0,
            }
        }

        /// **Incremental streaming decode — O(1) per token, no re-scan.** Fold `tok` into the fixed carry
        /// `st` and return the next-token logits. Repeated `step` from a fresh `decode_state` reproduces
        /// [`RotorLM::forward`]'s per-position logits EXACTLY — the streaming-decode law
        /// (`song AttentionSpinor.rotor_stream_exact`: chunked = full for the rotor carry; sanguine
        /// `aff_chunked_eq_full` / `SpinorLoop.composeN_assoc`). This is the flat-VRAM decode the growing
        /// KV cache is replaced by: the whole context lives in `st`, `layers·heads·hd²` floats, fixed.
        pub fn step(&self, st: &mut RotorState, tok: usize) -> Vec<f64> {
            let (v, d, ll) = (self.v_sz, self.d, self.layers);
            let uoff = self.uoff();
            let mut x: Vec<f64> = (0..d).map(|k| self.p[tok * d + k]).collect();
            for l in 0..ll {
                let xin = x.clone();
                let (_, _, _, _, o) = self.layer_fwd(l, &xin, &mut st.s[l]);
                for i in 0..d {
                    x[i] += o[i];
                }
            }
            st.pos += 1;
            let (xfn, _) = rmsnorm(&x);
            Self::matvec(&self.p[uoff..uoff + d * v], &xfn, v, d)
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
                let (xfn, rf) = rmsnorm(xf);
                let mut dlogits = probs.clone();
                dlogits[c.tgt[t]] -= 1.0;
                let mut dxfn = vec![0f64; d];
                for i in 0..v {
                    let (row, dl) = (uoff + i * d, dlogits[i]);
                    for j in 0..d {
                        gr[row + j] += dl * xfn[j];
                        dxfn[j] += dl * self.p[row + j];
                    }
                }
                let mut dx = rmsnorm_bwd(&dxfn, xf, rf); // through the final norm
                                                         // layers, top-down
                for l in (0..ll).rev() {
                    let (wq, wk, wv, wo, goff, thoff) = self.loff(l);
                    let lc = &c.l[l];
                    let (xin, q, k, vv, att, sh_all) = (
                        &lc.xin[t], &lc.q[t], &lc.k[t], &lc.v[t], &lc.att[t], &lc.s[t],
                    );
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
                        let (g, cs, sn) = (
                            sigmoid(self.p[goff + hh]),
                            self.p[thoff + hh].cos(),
                            self.p[thoff + hh].sin(),
                        );
                        let (qh, kh, vh) = (
                            &q[hh * hd..(hh + 1) * hd],
                            &k[hh * hd..(hh + 1) * hd],
                            &vv[hh * hd..(hh + 1) * hd],
                        );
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
                                let (da00, da01, da10, da11) =
                                    (d0 * sp0, d0 * sp1, d1 * sp0, d1 * sp1);
                                dg += cs * (da00 + da11) + sn * (da10 - da01);
                                dth += g * (-sn * (da00 + da11) + cs * (da10 - da01));
                                ds[r0 * hd + i] = g * (cs * d0 + sn * d1);
                                ds[r1 * hd + i] = g * (-sn * d0 + cs * d1);
                            }
                        }
                        gr[goff + hh] += dg * g * (1.0 - g);
                        gr[thoff + hh] += dth;
                    }
                    // projections q/k/v = W·xn (xn = rmsnorm(xin)) → dW, and d(xn) = Wᵀ·d(qkv)
                    let (xn, rin) = rmsnorm(xin);
                    for (woff, dvec) in [(wq, &d_q), (wk, &d_k), (wv, &d_v)] {
                        for i in 0..d {
                            let (row, dl) = (woff + i * d, dvec[i]);
                            for j in 0..d {
                                gr[row + j] += dl * xn[j];
                            }
                        }
                    }
                    let mut d_xn = vec![0f64; d];
                    for j in 0..d {
                        let mut acc = 0.0;
                        for i in 0..d {
                            acc += d_q[i] * self.p[wq + i * d + j]
                                + d_k[i] * self.p[wk + i * d + j]
                                + d_v[i] * self.p[wv + i * d + j];
                        }
                        d_xn[j] = acc;
                    }
                    let d_xin = rmsnorm_bwd(&d_xn, xin, rin); // through the pre-norm
                    for j in 0..d {
                        dx[j] += d_xin[j]; // skip (already in dx) + the layer's contribution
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
    }

    /// The O(1) streaming-decode carry — the fixed per-(layer, head) rotor state `S`, context-length-
    /// independent (`layers·heads·hd²` floats). Advanced one token at a time by [`RotorLM::step`], which
    /// reproduces the full forward exactly (`rotor_stream_exact`). This replaces the growing KV cache.
    pub struct RotorState {
        s: Vec<Vec<Vec<f64>>>, // [layer][head] → hd·hd rotor carry
        /// Tokens folded so far.
        pub pos: usize,
    }

    impl RotorState {
        /// Number of scalar values in the fixed carry payload.
        pub fn storage_floats(&self) -> usize {
            self.s.iter().flatten().map(Vec::len).sum()
        }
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
                    .map(|_| LayerCache {
                        xin: vec![],
                        q: vec![],
                        k: vec![],
                        v: vec![],
                        s: vec![],
                        att: vec![],
                    })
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
            for &i in &[
                0,
                3,
                np / 7,
                np / 4,
                np / 3,
                np / 2,
                2 * np / 3,
                4 * np / 5,
                np - 1,
                np - 3,
            ] {
                let mut mp = RotorLM {
                    v_sz: m.v_sz,
                    d: m.d,
                    h: m.h,
                    hd: m.hd,
                    layers: m.layers,
                    p: m.p.clone(),
                };
                mp.p[i] += eps;
                let lp = mp.loss(&toks);
                mp.p[i] -= 2.0 * eps;
                let lm = mp.loss(&toks);
                let fd = (lp - lm) / (2.0 * eps);
                let rel = (fd - g[i]).abs() / fd.abs().max(g[i].abs()).max(1e-6);
                max_rel = max_rel.max(rel);
            }
            assert!(
                max_rel < 1e-3,
                "multi-layer rotor gradient mismatch, max rel err {max_rel:.2e}"
            );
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
            assert!(
                max_rel < 1e-9,
                "streaming decode must equal full forward (rotor_stream_exact): {max_rel:.2e}"
            );
            assert_eq!(st.pos, toks.len() - 1);
        }
    }
}

#[allow(missing_docs)] // Documentation backlog: this module predates the crate-wide `missing_docs` lint. Scoped here, not crate-wide; document new public items as you add them.
pub mod ridgelm {
    //! The native ridge-memory student — a flat-state LM whose attention IS the closed-form associative
    //! memory (`ridgeHead_unique`): per head a fixed carry `G=Σk kᵀ, B=Σv kᵀ`, read `att = B·(G+λ)⁻¹·q`.
    //! Recall is EXACT by construction (the pseudo-inverse removes crosstalk), so NIAH is structural, not
    //! learned; only the PROJECTIONS are trained (embed/Wq/Wk/Wv/Wo/unembed), by exact backprop through the
    //! scan AND the solve. State = layers·heads·2·hd², independent of context — flat VRAM at any length.
    //! Trains on any teacher's outputs (distillation). Single layer here (the recall gate); depth stacks on.
    //!
    //! Gradient-checked (`grad_check`) — including the matrix-solve derivative `∂(A⁻¹q) = −A⁻¹(∂A)A⁻¹q`.

    /// Solve SPD `A x = b` — the ridge read's inner solve, on the one Cholesky surface
    /// (`foldtrain::cholesky` + `foldtrain::chol_solve`).
    fn solve(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
        crate::foldtrain::chol_solve(&crate::foldtrain::cholesky(a, d), b, d)
    }

    pub struct RidgeLM {
        pub v_sz: usize,
        pub d: usize,
        pub h: usize,
        pub hd: usize,
        pub lam: f64,
        pub p: Vec<f64>, // E[V·d], Wq/Wk/Wv/Wo[d·d], U[d·V]
    }

    impl RidgeLM {
        fn off(&self) -> (usize, usize, usize, usize, usize) {
            let (v, d) = (self.v_sz, self.d);
            (
                v * d,
                v * d + d * d,
                v * d + 2 * d * d,
                v * d + 3 * d * d,
                v * d + 4 * d * d,
            )
        }
        pub fn n_params(&self) -> usize {
            self.v_sz * self.d + 4 * self.d * self.d + self.d * self.v_sz
        }
        pub fn new(v_sz: usize, d: usize, h: usize, lam: f64, seed: u64) -> RidgeLM {
            let mut m = RidgeLM {
                v_sz,
                d,
                h,
                hd: d / h,
                lam,
                p: Vec::new(),
            };
            let np = m.n_params();
            let mut s = seed | 1;
            let mut rnd = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0
            };
            m.p = (0..np).map(|_| rnd() * 0.1).collect();
            m
        }
        fn mv(w: &[f64], x: &[f64], o: usize, i: usize) -> Vec<f64> {
            (0..o)
                .map(|r| (0..i).map(|c| w[r * i + c] * x[c]).sum())
                .collect()
        }

        fn forward(&self, toks: &[usize]) -> (f64, Cache) {
            let (v, d, h, hd) = (self.v_sz, self.d, self.h, self.hd);
            let (wq, wk, wv, wo, u) = self.off();
            let t_len = toks.len();
            let mut c = Cache::default();
            let mut g = vec![vec![0f64; hd * hd]; h];
            let mut b = vec![vec![0f64; hd * hd]; h];
            let mut loss = 0.0;
            for t in 0..t_len.saturating_sub(1) {
                let tok = toks[t];
                let x: Vec<f64> = (0..d).map(|k| self.p[tok * d + k]).collect();
                let q = Self::mv(&self.p[wq..wq + d * d], &x, d, d);
                let k = Self::mv(&self.p[wk..wk + d * d], &x, d, d);
                let vv = Self::mv(&self.p[wv..wv + d * d], &x, d, d);
                let mut att = vec![0f64; d];
                let mut gt = vec![0f64; h * hd * hd];
                let mut xs = vec![0f64; d];
                for hh in 0..h {
                    let (kh, vh, qh) = (
                        &k[hh * hd..(hh + 1) * hd],
                        &vv[hh * hd..(hh + 1) * hd],
                        &q[hh * hd..(hh + 1) * hd],
                    );
                    for i in 0..hd {
                        for j in 0..hd {
                            g[hh][i * hd + j] += kh[i] * kh[j];
                            b[hh][i * hd + j] += vh[i] * kh[j];
                        }
                    }
                    let mut a = g[hh].clone();
                    for i in 0..hd {
                        a[i * hd + i] += self.lam;
                    }
                    let xsol = solve(&a, qh, hd);
                    for i in 0..hd {
                        att[hh * hd + i] = (0..hd).map(|j| b[hh][i * hd + j] * xsol[j]).sum();
                    }
                    gt[hh * hd * hd..(hh + 1) * hd * hd].copy_from_slice(&g[hh]);
                    xs[hh * hd..(hh + 1) * hd].copy_from_slice(&xsol);
                }
                let out = Self::mv(&self.p[wo..wo + d * d], &att, d, d);
                let logits = Self::mv(&self.p[u..u + d * v], &out, v, d);
                let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = logits.iter().map(|&l| (l - mx).exp()).sum();
                let probs: Vec<f64> = logits.iter().map(|&l| (l - mx).exp() / z).collect();
                loss += -(probs[toks[t + 1]].max(1e-12)).ln();
                c.x.push(x);
                c.k.push(k);
                c.v.push(vv);
                c.bt.push(b.iter().flatten().cloned().collect());
                c.gt.push(gt);
                c.xs.push(xs);
                c.att.push(att);
                c.o.push(out);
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

        pub fn grad(&self, toks: &[usize]) -> (f64, Vec<f64>) {
            let (v, d, h, hd) = (self.v_sz, self.d, self.h, self.hd);
            let (wq, wk, wv, wo, u) = self.off();
            let (loss, c) = self.forward(toks);
            let mut gr = vec![0f64; self.n_params()];
            let t_len = c.tok.len();
            // reverse-scan carries for the accumulated G, B (per head).
            let mut dg = vec![vec![0f64; hd * hd]; h];
            let mut db = vec![vec![0f64; hd * hd]; h];
            for t in (0..t_len).rev() {
                let (probs, out) = (&c.probs[t], &c.o[t]);
                let mut dlogits = probs.clone();
                dlogits[c.tgt[t]] -= 1.0;
                let mut d_o = vec![0f64; d];
                for i in 0..v {
                    let (row, dl) = (u + i * d, dlogits[i]);
                    for j in 0..d {
                        gr[row + j] += dl * out[j];
                        d_o[j] += dl * self.p[row + j];
                    }
                }
                let att = &c.att[t];
                let mut d_att = vec![0f64; d];
                for i in 0..d {
                    let (row, dl) = (wo + i * d, d_o[i]);
                    for j in 0..d {
                        gr[row + j] += dl * att[j];
                        d_att[j] += dl * self.p[row + j];
                    }
                }
                let (k, vv) = (&c.k[t], &c.v[t]);
                let (bt, gtc, xsc) = (&c.bt[t], &c.gt[t], &c.xs[t]);
                let (mut d_k, mut d_v, mut d_q) = (vec![0f64; d], vec![0f64; d], vec![0f64; d]);
                for hh in 0..h {
                    let (kh, vh) = (&k[hh * hd..(hh + 1) * hd], &vv[hh * hd..(hh + 1) * hd]);
                    let bth = &bt[hh * hd * hd..(hh + 1) * hd * hd];
                    let gth = &gtc[hh * hd * hd..(hh + 1) * hd * hd];
                    let xs = &xsc[hh * hd..(hh + 1) * hd];
                    // att = B·xs : dB (this token's read) and dxs.
                    let mut dxs = vec![0f64; hd];
                    for i in 0..hd {
                        let da = d_att[hh * hd + i];
                        for j in 0..hd {
                            db[hh][i * hd + j] += da * xs[j];
                            dxs[j] += bth[i * hd + j] * da;
                        }
                    }
                    // xs = A⁻¹ q, A = G+λ (symmetric): dq = A⁻¹ dxs ; dA = −(A⁻¹dxs)·xsᵀ ⇒ dG += dA.
                    let mut a = gth.to_vec();
                    for i in 0..hd {
                        a[i * hd + i] += self.lam;
                    }
                    let ainv_dxs = solve(&a, &dxs, hd);
                    for j in 0..hd {
                        d_q[hh * hd + j] += ainv_dxs[j];
                    }
                    for i in 0..hd {
                        for j in 0..hd {
                            dg[hh][i * hd + j] -= ainv_dxs[i] * xs[j];
                        }
                    }
                    // now dg[hh], db[hh] are the accumulated gradients for G_t, B_t; the update
                    // G_t = G_{t-1} + k⊗k, B_t = B_{t-1} + v⊗k contributes dk, dv; the carries pass to t-1.
                    for i in 0..hd {
                        for j in 0..hd {
                            // G += k⊗k : symmetric, so dk[i] += (dg[i][j]+dg[j][i])·k[j]... accumulate below.
                            d_k[hh * hd + i] += (dg[hh][i * hd + j] + dg[hh][j * hd + i]) * kh[j];
                            // B += v⊗k : dv[i] += db[i][j]·k[j] ; dk[j] += db[i][j]·v[i]
                            d_v[hh * hd + i] += db[hh][i * hd + j] * kh[j];
                            d_k[hh * hd + j] += db[hh][i * hd + j] * vh[i];
                        }
                    }
                }
                // projections q/k/v = W·x ; unembed already done.
                let (x, tok) = (&c.x[t], c.tok[t]);
                let mut d_x = vec![0f64; d];
                for (woff, dvec) in [(wq, &d_q), (wk, &d_k), (wv, &d_v)] {
                    for i in 0..d {
                        let (row, dl) = (woff + i * d, dvec[i]);
                        for j in 0..d {
                            gr[row + j] += dl * x[j];
                            d_x[j] += dl * self.p[row + j];
                        }
                    }
                }
                for j in 0..d {
                    gr[tok * d + j] += d_x[j];
                }
            }
            (loss, gr)
        }
    }

    #[derive(Default)]
    struct Cache {
        x: Vec<Vec<f64>>,
        k: Vec<Vec<f64>>,
        v: Vec<Vec<f64>>,
        bt: Vec<Vec<f64>>, // B_t snapshot (all heads)
        gt: Vec<Vec<f64>>, // G_t snapshot (all heads)
        xs: Vec<Vec<f64>>, // solved (G+λ)⁻¹q per head
        att: Vec<Vec<f64>>,
        o: Vec<Vec<f64>>,
        probs: Vec<Vec<f64>>,
        tgt: Vec<usize>,
        tok: Vec<usize>,
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// THE GATE: analytic gradient (incl. the matrix-solve derivative) matches finite differences.
        #[test]
        fn grad_check() {
            let m = RidgeLM::new(7, 8, 2, 0.5, 0xabc);
            let toks = [1usize, 3, 0, 5, 2, 6, 4, 1, 3];
            let (_, g) = m.grad(&toks);
            let (eps, np) = (1e-5, m.n_params());
            let mut max_rel = 0.0f64;
            for &i in &[
                0,
                3,
                np / 5,
                np / 3,
                np / 2,
                2 * np / 3,
                4 * np / 5,
                np - 1,
                np - 3,
            ] {
                let mut mp = RidgeLM {
                    v_sz: m.v_sz,
                    d: m.d,
                    h: m.h,
                    hd: m.hd,
                    lam: m.lam,
                    p: m.p.clone(),
                };
                mp.p[i] += eps;
                let lp = mp.loss(&toks);
                mp.p[i] -= 2.0 * eps;
                let lm = mp.loss(&toks);
                let fd = (lp - lm) / (2.0 * eps);
                let rel = (fd - g[i]).abs() / fd.abs().max(g[i].abs()).max(1e-6);
                max_rel = max_rel.max(rel);
            }
            assert!(
                max_rel < 1e-3,
                "ridge student gradient mismatch, max rel err {max_rel:.2e}"
            );
        }
    }
}

pub mod tokenlm {
    //! `TokenLM` — the count-language-model over TOKEN ids (the generalization the byte face lacks).
    //!
    //! [`CountLM`](crate::CountLM) is the same `(B,U)` ledger over BYTES: order-N is N bytes (~1.5
    //! words), and it matches contexts byte-exactly — brittle to spelling/punctuation and blind to
    //! word identity. `TokenLM` folds the SAME suffix filtration over token ids (a BPE/GPT-2 stream),
    //! so order-N is N *words* of context and a token is the unit of generalization. Everything else
    //! is unchanged — the counts are a group over ℤ (exact merge/unfold), the read is modified
    //! Kneser–Ney, order is unbounded (the context above the lossless span is hashed, exactly as in
    //! `countlm`), and generation is O(order) per token with no KV cache.
    //!
    //! The one structural difference from the byte face: the vocabulary is ~50k, not 256, so the
    //! distribution is SPARSE — a per-context `[(token, count)]` list and a candidate-set read, never
    //! a dense `[f64; vocab]`. Port of `sanguine Runtime/Model.lean` at token granularity; the session
    //! two-table read ([`TokenReader::dist_session`], `genDistKN`) gives in-context learning.

    use apeiron::map::hashtrinity::Table;
    use std::collections::HashMap; // LOOP-EXEMPT: see `SparseDist::adds` — the std map is 1.24× faster at this site's MEASURED shape (drain-bound).

    /// `(order, packed-or-hashed context, token) → count` — the suffix filtration over token ids.
    type Flat = Table<(u8, u64, u32), i64>;
    /// `(order, context) → [(token, count)]` — a sparse per-context distribution.
    type Dist = Table<(u8, u64), Vec<(u32, i32)>>;

    /// The lossless-pack ceiling: ≤4 u16 tokens fit a u64 exactly (16 bits each). Above 4, the
    /// context is FNV-hashed — order reaches as far as you want, rare collisions on the long lanes.
    const LOSSLESS: usize = 4;
    /// KN continuation counts are exact only on the lossless orders; longer lanes back off to them.
    const KN_MAX: usize = LOSSLESS;

    #[inline]
    fn pack(ctx: &[u32]) -> u64 {
        if ctx.len() <= LOSSLESS {
            ctx.iter()
                .fold(0u64, |p, &t| (p << 16) | (t as u64 & 0xffff)) // lossless: 4×16 bits
        } else {
            ctx.iter().fold(0xcbf29ce484222325u64, |h, &t| {
                (h ^ t as u64).wrapping_mul(0x100000001b3)
            })
        }
    }
    #[inline]
    fn drop_oldest(p: u64, o: u8) -> u64 {
        if o <= 1 {
            0
        } else {
            p & ((1u64 << (16 * (o as u32 - 1))) - 1)
        }
    }

    /// The mutable training state — token counts, exactly mergeable and unfoldable (a group over ℤ).
    pub struct TokenLM {
        flat: Flat,
        order: usize,
        vocab: usize,
    }

    impl TokenLM {
        /// A new model: context `order` (n-gram length in tokens, 1..=32) over a `vocab`-token vocabulary.
        pub fn new(order: usize, vocab: usize) -> Self {
            assert!(
                (1..=32).contains(&order),
                "order 1..=32 tokens (≤4 lossless-packed, above hashed)"
            );
            assert!(vocab <= u32::MAX as usize, "vocab fits u32");
            TokenLM {
                flat: Table::new(),
                order,
                vocab,
            }
        }

        #[allow(missing_docs)] // documentation backlog (see module note): one legacy constructor
        pub fn with_capacity(order: usize, vocab: usize, tokens: usize) -> Self {
            assert!((1..=32).contains(&order), "order 1..=32 tokens");
            TokenLM {
                flat: Table::with_capacity(tokens),
                order,
                vocab,
            }
        }

        /// Train — count the suffix→token tallies over `toks`, orders 1..=order, one pass.
        pub fn fold(&mut self, toks: &[u32]) {
            let k = self.order;
            for i in 1..toks.len() {
                let label = toks[i];
                for o in 1..=k.min(i) {
                    self.flat.add((o as u8, pack(&toks[i - o..i]), label), 1);
                }
            }
        }

        /// Fold only the observations at positions `[lo, hi)`, reading each context from the WHOLE `toks`
        /// (so boundary n-grams are NOT dropped). `fold_range(0,n) == fold`; and `fold_range(0,m)` merged
        /// with `fold_range(m,n)` equals `fold(0,n)` EXACTLY — the partition-exact, order-free fold
        /// (Paper I §11.2, `streaming_law`). This is the correct sharding: partition the OBSERVATIONS, not
        /// the raw stream.
        pub fn fold_range(&mut self, toks: &[u32], lo: usize, hi: usize) {
            let k = self.order;
            for i in lo.max(1)..hi.min(toks.len()) {
                let label = toks[i];
                for o in 1..=k.min(i) {
                    self.flat.add((o as u8, pack(&toks[i - o..i]), label), 1);
                }
            }
        }

        /// Fold another model's counts in — exact and order-free.
        pub fn merge(&mut self, other: &TokenLM) {
            assert_eq!(self.order, other.order);
            for (&k, &c) in other.flat.iter() {
                self.flat.add(k, c);
            }
        }

        /// `(total count, non-zero entries)` — the fold's signature (order-free ⇒ merge/unfold exact).
        pub fn signature(&self) -> (i64, usize) {
            let (mut t, mut n) = (0i64, 0usize);
            for (_, &c) in self.flat.iter() {
                if c != 0 {
                    t += c;
                    n += 1;
                }
            }
            (t, n)
        }

        /// Freeze into a [`TokenReader`] — regroup counts into per-context distributions + KN
        /// continuation lanes + discounts (one pass).
        ///
        /// **The `c <= 0` filter below is a TRAP-CLOSER, not a live fix.** `f8a1709` fixed exactly this
        /// bug in [`CountLM::reader`](crate::CountLM) and `TokenCountLM::reader`, and recorded that this
        /// function is structurally identical but currently safe — because `TokenLM` exposes `merge` and
        /// no `unfold`, so no count can ever reach zero or go negative. That premise is re-verified by
        /// `tests::the_only_thing_keeping_reader_honest_is_the_absence_of_unfold`, which fails the
        /// moment a subtraction lands on this type. The filter is a no-op today and stays anyway: the
        /// cost is one predictable branch, and the alternative is that whoever adds `unfold` gets the
        /// bug back verbatim and silently.
        pub fn reader(&self) -> TokenReader {
            // Group flat entries into per-context lists by SORTING, not linear find-or-push (which is
            // O(fanout²) — a common context has ~vocab continuations, 50k² ops; the byte face hid this
            // at vocab 256). Each `(o,p,t)` is unique in `flat`, so a sort by `(o,p)` makes each
            // context a contiguous run — O(n log n), no quadratic merge. `cont` accumulates the KN
            // continuation counts through a flat `(o-1, dropkey, t)` Table (O(1) `add`), then groups
            // the same way. LOOP-EXEMPT: the group-by-sort is a codec-style pass, not a keyed lookup.
            let mut entries: Vec<(u8, u64, u32, i64)> = self
                .flat
                .iter()
                .map(|(&(o, p, t), &c)| (o, p, t, c))
                .collect();
            // sorted on `(order, ctx, TOKEN)`, not `(order, ctx)`. `sort_unstable` leaves equal keys in an
            // arbitrary relative order, so grouping on the prefix alone made each context's list a function
            // of the `Table`'s address order; the token completes the key into a TOTAL order (every
            // `(o,p,t)` is unique in `flat`), so every per-context list is now ascending-by-token — the same
            // canonical order `SparseDist::canon` uses downstream. `[ORDER-FREE]`
            entries.sort_unstable_by(|a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)));
            let (mut n1, mut n2, mut n3, mut n4) = (0u64, 0u64, 0u64, 0u64);
            let mut dist: Dist = Table::with_capacity(entries.len());
            let mut uni: Table<u32, i64> = Table::new();
            let mut uni_tot = 0u64;
            let mut cont_flat: Table<(u8, u64, u32), i64> = Table::new();
            let mut i = 0;
            while i < entries.len() {
                let (o, p) = (entries[i].0, entries[i].1);
                let mut list: Vec<(u32, i32)> = Vec::new();
                while i < entries.len() && entries[i].0 == o && entries[i].1 == p {
                    let (_, _, t, c) = entries[i];
                    i += 1;
                    // RESIDUE FILTER. `Table::add` is the group operation over ℤ: it keeps the key and
                    // moves its running total, so a `merge(B); unfold(B)` pair would leave every key B
                    // contributed at count 0 rather than absent. `signature` already treats 0 as absent;
                    // the freeze must too. Two of the three symptoms `f8a1709` documented for the byte
                    // face reach this one, and it is worth being exact about which, because the missing
                    // one is the reassuring-looking one: (a) the unigram floor is NOT skewed here, since
                    // this pass does `uni.add(t, c)` and a residue key contributes `c == 0` (the byte
                    // face ticked `uni[b] += 1` and was); but (b) the continuation tick below is `+1`
                    // REGARDLESS of the count, so a residue key is literally indistinguishable from a
                    // real observation there — the largest single term the bug can inject; and (c) the
                    // key enters `dist` as `(t, 0)`, where `kn_refine`'s `_` arm counts it into `nn3`
                    // and charges it to the backoff γ, and a context whose whole top-order list is
                    // residue gives `ftot == 0` ⇒ `gamma = inf` ⇒ NaN probabilities. Measured cost of
                    // dropping this filter, on the fixture in `tests`: `max |Δp|` 4.31e-1 and held-out
                    // bits/token +3.33 %, with the ledger signature restored EXACTLY. `<= 0`, not
                    // `== 0`: the ledger stays a group over
                    // ℤ, but a negative multiplicity (over-unfolding) is not an observation either and
                    // drives `ftot` through zero. Skipping here — the one choke point every lane is built
                    // through — makes the read a function of the OBSERVED multiset alone.
                    if c <= 0 {
                        continue;
                    }
                    match c {
                        1 => n1 += 1,
                        2 => n2 += 1,
                        3 => n3 += 1,
                        4 => n4 += 1,
                        _ => {}
                    }
                    list.push((t, c as i32));
                    if o == 1 {
                        uni.add(t, c);
                        uni_tot += c as u64;
                    } else if (o as usize) <= KN_MAX {
                        cont_flat.add((o - 1, drop_oldest(p, o), t), 1); // O(1) — one distinct-context tick
                    }
                }
                // A context that was ENTIRELY residue must not exist in the read at all. `kn_refine`
                // returns early on an empty list, so storing one would be harmless today — but it would
                // also make `dist.get(..).is_some()` mean "this context was observed" for some callers
                // and "it once was" for others, and the long-lane loop in `dist` `break`s on the first
                // `Some`, which would then stop the backoff walk at a context with nothing in it.
                if !list.is_empty() {
                    dist.put((o, p), list);
                }
            }
            // group cont_flat the same way.
            let mut ce: Vec<(u8, u64, u32, i64)> = cont_flat
                .iter()
                .map(|(&(o, p, t), &c)| (o, p, t, c))
                .collect();
            ce.sort_unstable_by(|a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2))); // total order, as above
            let mut cont: Dist = Table::with_capacity(ce.len());
            let mut j = 0;
            while j < ce.len() {
                let (o, p) = (ce[j].0, ce[j].1);
                let mut list: Vec<(u32, i32)> = Vec::new();
                while j < ce.len() && ce[j].0 == o && ce[j].1 == p {
                    list.push((ce[j].2, ce[j].3 as i32));
                    j += 1;
                }
                cont.put((o, p), list);
            }
            TokenReader {
                dist,
                cont,
                uni,
                uni_tot,
                vocab: self.vocab,
                d: kn_discounts(n1, n2, n3, n4),
                order: self.order,
            }
        }
    }

    /// Modified-KN discounts from the count-of-counts (Chen–Goodman) — no tuned constant.
    ///
    /// The token face carried its own byte-for-byte copy of the byte face's estimator, including the
    /// `D_c → 0` clamp castfold `POSITION.md` gate B4 names. One estimator, one derivation, one repair:   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
    /// this now delegates to [`crate::runtime::kn::kn_discounts`], the single shared copy under the same
    /// process-wide `CASTFOLD_KN_CLAMP_FIX` switch, default **off**. Two copies of a smoothing rule is
    /// two rules to drift, and this one would have drifted the moment the byte face was repaired alone.
    fn kn_discounts(n1: u64, n2: u64, n3: u64, n4: u64) -> (f64, f64, f64) {
        crate::runtime::kn::kn_discounts(n1, n2, n3, n4)
    }

    /// The sparse KNx posterior: explicit per-candidate mass `adds` (tokens with higher-order
    /// support) over a uniform backoff `scale` (the reserved mass, spread over the vocab). For any
    /// token `prob(j) = adds[j] + scale/vocab` — O(candidates), never O(vocab). (A unigram-shaped
    /// floor instead of uniform is the refinement; uniform is enough for the coherence read.)
    pub struct SparseDist {
        // token → extra mass, stored in a LAZY frame: the true mass of `j` is `adds[j] · frame`. `kn_refine`
        // scales the whole distribution by ONE scalar (`frame *= γ`) instead of touching every entry — O(1)
        // per lane, not O(candidates). `bump` divides incoming mass by the current frame so `stored·frame`
        // is exact (verified).
        //
        // WHY THIS ONE STAYS ON THE STD MAP (re-measured 2026-07-29, `examples/trinity_sparsedist`; the
        // earlier note here claimed the same verdict for a REASON THAT IS FALSE, so both halves are on
        // the record):
        //   * The old note said "tiny per-token maps". They are NOT tiny. Instrumenting a real
        //     `TokenReader::dist` walk (8 MB enwik8, |V|=9850, order 4) over 3000 constructions:
        //     **584.7 `bump` calls per map**, **546.3 DISTINCT entries** (p10 23, p50 199, p90 1906,
        //     max 3073). At order 6 / |V|=32768: 1037 bumps, 983 distinct, max 8315. That is the
        //     n≈500–1000 regime, not the n=16 regime where `CoordMap` measures 3.71×.
        //   * The old note also credited "scalar per-key get". Wrong lever: the INSERT path is a near-tie
        //     — `CoordMap` 15.5 vs std 15.1 ns/insert (0.98×). The whole gap is the **DRAIN**: 4.6 vs
        //     1.0 ns/insert amortized. `SparseDist` drains on every read (`candidates`, `cand_mass`,
        //     `conf`, `argmax`), and apeiron walks one u64 coordinate per slot while hashbrown walks
        //     one control BYTE per slot, 16 at a time — ~8× the drain traffic. `encircle` does not help:
        //     below 2^14 slots it is the same serial scan, and an f64 Σ cannot be reassociated anyway.
        //   * Net at the real shape, identical-output gated (per-map (token, f64 BITS) sets bit-identical
        //     across all three faces, 1 753 550 inserts, 25 interleaved passes): std 16.2, `Table` 20.6,
        //     `CoordMap` 20.0 ns/insert ⇒ **std 1.24×** (stable to ±0.01 over repeated runs).
        //   * Read-only integer maps DO still want `CoordMap` — the sibling site `harness.rs` `twin`
        //     measured **8.2×** the other way. The discriminator is the DRAIN, not the key type.
        adds: HashMap<u32, f64>, // LOOP-EXEMPT: std 1.24× faster than CoordMap at the measured shape (546 entries/map, drain-bound) — see above.
        frame: f64,
        scale: f64,
        vocab: usize,
    }

    impl SparseDist {
        fn new(vocab: usize) -> SparseDist {
            SparseDist {
                adds: HashMap::new(),
                frame: 1.0,
                scale: 1.0,
                vocab,
            } // LOOP-EXEMPT: with `adds` above.
        }
        /// `prob(j) = adds[j]·frame + scale/vocab` — O(1).
        pub fn prob(&self, j: u32) -> f64 {
            self.adds.get(&j).copied().unwrap_or(0.0) * self.frame + self.scale / self.vocab as f64
        }
        /// **The canonical drain** (`[ORDER-FREE]`) — `adds` as a `Vec` in ASCENDING TOKEN ID order.
        ///
        /// Every reduction below that is not a commutative monoid runs over THIS, not over `adds.iter()`.
        /// The token id is a total order on a key the entries already carry (ids are the map's keys, so
        /// they are distinct), which makes each such reduction a function of the map's CONTENTS. Draining
        /// in map order would only make it a function of the enumeration — reproducible while the table's
        /// capacity and seed hold still, and silently different the moment either moves. `Web.preduceAt_
        /// schedule_free` licenses order-freedom for a commutative monoid; nothing licenses it here, so
        /// the order is supplied explicitly.
        fn canon(&self) -> Vec<(u32, f64)> {
            let mut v: Vec<(u32, f64)> = self.adds.iter().map(|(&t, &x)| (t, x)).collect();
            v.sort_unstable_by_key(|&(t, _)| t);
            v
        }

        /// The argmax token (`frame` is a positive scalar, doesn't change the argmax); bare floor ⇒ 0.
        ///
        /// **Ties go to the SMALLEST token id**, explicitly. `max_by` alone returns the LAST maximum in
        /// iteration order, and exact ties are the normal case here, not an edge: KN lanes bump by the
        /// same discounted count, so equal masses are common. The comparator `(value, then smaller id)`
        /// is a total order on the pair, so no sort is needed and the cost is unchanged — O(n), one pass.
        pub fn argmax(&self) -> u32 {
            self.adds
                .iter()
                .fold(None::<(u32, f64)>, |best, (&t, &v)| match best {
                    Some((bt, bv)) if bv.total_cmp(&v).then(t.cmp(&bt)).is_ge() => Some((bt, bv)),
                    _ => Some((t, v)),
                })
                .map(|(t, _)| t)
                .unwrap_or(0)
        }
        fn bump(&mut self, j: u32, add: f64) {
            *self.adds.entry(j).or_insert(0.0) += add / self.frame;
        }

        /// **The determinism-gate hook.** Builds a `SparseDist` by bumping `pairs` in the given order
        /// into a FRESH map. Two calls in one process get two different `RandomState`s (std bumps a
        /// thread-local counter per map construction), so replaying one multiset under many permutations
        /// enumerates many iteration orders of the same contents — which is exactly the test that tells
        /// a reduction whose combiner is a commutative monoid from one that is borrowing the map's
        /// order to disambiguate. Used by `examples/order_gate.rs`; not part of the modelling API.
        #[doc(hidden)]
        pub fn from_adds(vocab: usize, pairs: &[(u32, f64)]) -> SparseDist {
            let mut p = SparseDist::new(vocab);
            for &(t, v) in pairs {
                p.bump(t, v);
            }
            p
        }

        /// Total candidate mass — public only for the determinism gate (`examples/order_gate.rs`).
        #[doc(hidden)]
        pub fn cand_mass_pub(&self) -> f64 {
            self.cand_mass()
        }

        /// Total candidate mass `Σ adds·frame` (excludes the uniform floor `scale`).
        ///
        /// Summed in ASCENDING TOKEN ID order. f64 `+` is commutative but NOT associative, so a Σ over a
        /// map's iteration is a function of that iteration; two maps holding the same entries disagree in
        /// the last bits, and `prob_norm` divides by this, so the disagreement reaches bits/token. The
        /// alternative to a defined order is an exactly-associative accumulator (a superaccumulator or a
        /// two-sum expansion); that is strictly more machinery for the same guarantee at this width, so
        /// the order is defined instead. **ULP consequence, stated rather than hidden:** the value moves
        /// by O(n·ε) relative to whatever arbitrary order was in force before — it is not the same number
        /// the old code produced, it is a well-defined one. Gate numbers are re-quoted, not loosened.
        fn cand_mass(&self) -> f64 {
            // **Reformulated so associativity is not required** — no sort, no allocation, exactly order-free.
            // Both passes are commutative monoids, so `Web.preduceAt_schedule_free` applies to each directly:
            //   1. `max |v|` over the values — `f64::max` on magnitudes (identity 0, assoc, comm);
            //   2. the Σ in i128 FIXED POINT at a shift pinned to that max — integer `+` on ℤ, which IS
            //      exactly associative and commutative, unlike f64 `+`.
            // So the result is a function of the map's CONTENTS: the same number on every enumeration,
            // every table capacity, every process.
            //
            // Three forms were built and measured on one binary, one dataset, arms round-robin over three
            // rounds, warm-up discarded (enwik8 4 MB, order 4, |V| 9438, 100 792 held-out tokens, best of
            // 5 per run; medians below). The order-dependent original is the baseline:
            //   * f64 `.sum()` over `adds.values()` (order-DEPENDENT) — 120 548 reads/s
            //   * sort by token id, then f64 Σ                       —  84 638 reads/s (0.70×)
            //   * exponent-bucketed i128 superaccumulator, one pass   —  87 228 reads/s (0.72×)
            //   * THIS: max pass + i128 fixed-point Σ                 —  99 722 reads/s (0.83×)
            // The price of a well-defined Σ at this site is **1.21×** on the held-out read. It is paid,
            // not hidden, and it is the cheapest of the three correct forms — the two drains beat both a
            // sort and a per-element bucket index. The gate moves with it: bits/token 9.034377 → 9.034577
            // (+0.0022 %, and that includes the tokenizer's own `[ORDER-FREE]` change), re-quoted rather
            // than loosened. Not bit-equal to any f64 summation order — every addend within 2^73 of the
            // largest is EXACT here, so it is at least as accurate as the naive Σ it replaces.
            //
            // **The `is_nan` bail is not decoration.** `if a > mx` is false for a NaN `a`, so the max
            // pass skipped NaN entries, and the Σ below casts through `as i128`, which in Rust is a
            // SATURATING cast — `NaN as i128` is `0`. Between them a NaN entry vanished from the mass
            // entirely: `prob_norm` divided by a clean-looking normalizer and `Σ p` quietly stopped
            // being 1, with nothing non-finite anywhere for a caller to notice. A NaN in `adds` is not
            // a mass of zero, it is the absence of a number, and it leaves as one.
            let mut mx = 0.0f64;
            for &v in self.adds.values() {
                let a = v.abs();
                if a.is_nan() {
                    return f64::NAN;
                }
                if a > mx {
                    mx = a;
                }
            }
            if !(mx > 0.0) || !mx.is_finite() {
                return 0.0;
            }
            // shift so the largest magnitude lands at 2^100: 27 bits of headroom above (2^27 addends
            // cannot overflow i128) and 73 bits of exactness below.
            let sh = 100 - (((mx.to_bits() >> 52) & 0x7ff) as i32 - 1023);
            let mut acc: i128 = 0;
            for &v in self.adds.values() {
                acc += scalb(v, sh) as i128;
            }
            scalb(acc as f64, -sh) * self.frame
        }
        /// The candidate `(token, true-prob)` pairs — the peaky mass the lane reads/sampling walk over.
        /// In ascending token id: the roulette walks in [`TokenReader::sample`] step through this Vec, and
        /// a walk over an arbitrary order selects a different token for the same `u` (the LAW is order-free
        /// — each token still draws with probability `v/Σv` — but the FUNCTION `(multiset, u) ↦ token` is
        /// not, and a decode that is not reproducible from its seed is not reproducible at all).
        pub fn candidates(&self) -> Vec<(u32, f64)> {
            self.canon()
                .into_iter()
                .map(|(t, v)| (t, v * self.frame))
                .collect()
        }

        /// The base model's **confidence** — the normalized probability of its most likely token (peak / mass).
        /// Low confidence ⇒ high local entropy `H(X|local)` ⇒ where far context has the most to add
        /// (`CountLMFloor`: `I(X;far|local)` is largest). The signal the conditioning lever routes on.
        ///
        /// **Neither `.max` here is a clamp any more.** The peak fold and the `mass` divisor were
        /// `f64::max` against a floor, which returns the NON-NaN operand — so a NaN mass silently became
        /// `1e-30` and `conf` came back as a huge finite number, and a NaN in `adds` was dropped
        /// outright. `conf` is a ROUTING decision (`dist_lane_vote` returns early on
        /// `conf() >= max_base_conf`; `sample_conditioned` weights the cache by `1 - conf`), so a
        /// laundered value does not error, it silently picks a branch. `mass` is `Σadds·frame + scale`
        /// with `scale > 0` structurally, so the divisor clamp was dead code on every correct read.
        pub fn conf(&self) -> f64 {
            let mass = self.cand_mass() + self.scale;
            debug_assert!(mass.is_finite() && mass > 0.0, "the sparse read's mass is not a positive real ({mass}) — `conf` of a non-measure means nothing");
            // NaN-PROPAGATING max. Still a commutative monoid (identity `0.0`, and NaN is absorbing), so
            // the fold stays schedule-free by `Web.preduceAt_schedule_free` and needs no canonical order
            // — but a plain `f64::max` would DROP a NaN entry, and worse, drop an already-accumulated one
            // on the next finite element. Both operands are tested.
            let top = self.adds.values().copied().fold(0.0f64, |m, v| {
                if m.is_nan() || v.is_nan() {
                    f64::NAN
                } else {
                    m.max(v)
                }
            });
            let peak = top * self.frame + self.scale / self.vocab as f64;
            peak / mass
        }
    }

    /// One KN filtration step: discount the high-order counts `t`, scale the reserved backoff mass.
    fn kn_refine(d: (f64, f64, f64), p: &mut SparseDist, t: &[(u32, i32)]) {
        if t.is_empty() {
            return;
        }
        let (mut tot, mut nn1, mut nn2, mut nn3) = (0i64, 0f64, 0f64, 0f64);
        for &(_, c) in t {
            tot += c as i64;
            match c {
                1 => nn1 += 1.0,
                2 => nn2 += 1.0,
                _ => nn3 += 1.0,
            }
        }
        let ftot = tot as f64;
        let gamma = (d.0 * nn1 + d.1 * nn2 + d.2 * nn3) / ftot; // reserved backoff mass
                                                                // scale the WHOLE distribution by γ with one scalar — the lazy frame (no per-entry loop, no iter_mut).
        p.scale *= gamma;
        p.frame *= gamma;
        for &(j, c) in t {
            let dc = match c {
                1 => d.0,
                2 => d.1,
                _ => d.2,
            };
            p.bump(j, (c as f64 - dc).max(0.0) / ftot);
        }
    }

    /// The frozen read — modified Kneser–Ney over token counts, sparse.
    pub struct TokenReader {
        dist: Dist,
        cont: Dist,
        uni: Table<u32, i64>,
        uni_tot: u64,
        vocab: usize,
        d: (f64, f64, f64),
        order: usize,
    }

    impl TokenReader {
        /// The KNx next-token distribution given `ctx` (trailing token ids) as a sparse `token → prob`
        /// map: unigram floor → continuation lanes (orders 1..kn) → the kn-order lane → long hashed
        /// lanes (deepest resolving suffix). Only tokens with support appear; the floor mass is folded
        /// implicitly by `kn_refine`'s reserved γ (unseen tokens share the leftover uniformly at read).
        pub fn dist(&self, ctx: &[u32]) -> SparseDist {
            let mut p = SparseDist::new(self.vocab);
            let (n, k) = (ctx.len(), self.order);
            let kn = k.min(KN_MAX);
            for o in 1..kn {
                if o <= n {
                    if let Some(t) = self.cont.get(&(o as u8, pack(&ctx[n - o..]))) {
                        kn_refine(self.d, &mut p, t);
                    }
                }
            }
            if kn <= n {
                if let Some(t) = self.dist.get(&(kn as u8, pack(&ctx[n - kn..]))) {
                    kn_refine(self.d, &mut p, t);
                }
            }
            for o in (KN_MAX + 1..=k).rev() {
                if o <= n {
                    if let Some(t) = self.dist.get(&(o as u8, pack(&ctx[n - o..]))) {
                        kn_refine(self.d, &mut p, t);
                        break;
                    }
                }
            }
            p
        }

        /// **Absolute-discounting ABLATION** — identical to [`dist`](Self::dist) but the backoff orders use RAW
        /// counts (`self.dist`), not continuation counts (`self.cont`). `KneserNey.continuation_matches_marginal`
        /// proves this is WRONG: the interpolated lower distribution must be `pCont(w)=N₁₊(•w)/N₁₊(••)` (distinct
        /// predecessors), else the model's marginal doesn't reproduce the word counts. The bits/byte gap
        /// `dist_absdisc − dist` is the KL the continuation counts recover — the real KN estimation lever,
        /// visible on a NON-overlapping eval (train/test overlap hides it: seen n-grams make freq ≈ continuation).
        pub fn dist_absdisc(&self, ctx: &[u32]) -> SparseDist {
            let mut p = SparseDist::new(self.vocab);
            let (n, k) = (ctx.len(), self.order);
            let kn = k.min(KN_MAX);
            for o in 1..kn {
                if o <= n {
                    if let Some(t) = self.dist.get(&(o as u8, pack(&ctx[n - o..]))) {
                        kn_refine(self.d, &mut p, t);
                    }
                }
            }
            if kn <= n {
                if let Some(t) = self.dist.get(&(kn as u8, pack(&ctx[n - kn..]))) {
                    kn_refine(self.d, &mut p, t);
                }
            }
            for o in (KN_MAX + 1..=k).rev() {
                if o <= n {
                    if let Some(t) = self.dist.get(&(o as u8, pack(&ctx[n - o..]))) {
                        kn_refine(self.d, &mut p, t);
                        break;
                    }
                }
            }
            p
        }

        /// The raw top-lane counts at context `suffix` of order `o` — the session ledger's own counts
        /// at a resolving suffix (for [`TokenReader::dist_session`]).
        fn lane_counts(&self, o: usize, suffix: &[u32]) -> Option<&Vec<(u32, i32)>> {
            self.dist.get(&(o as u8, pack(suffix)))
        }

        /// The session's votes at its **longest resolving suffix** of `ctx` — the raw `[(token, count)]`
        /// this reader recalls for the current context (induction: deepest binding wins). This is the
        /// vote source [`TokenReader::dist_lane_vote`] conf-gates: `dist_session` folds these in
        /// UNCONDITIONALLY (the collapse the byte-face hit); routing them through `dist_lane_vote` fires
        /// them only where the base is uncertain (`CountLMFloor.routing_dominates`) and only the
        /// informative ones (`min_info` = the heavy-key budget, `SparseAttentionBudget`).
        pub fn resolving_lane_votes(&self, ctx: &[u32]) -> Option<Vec<(u32, i32)>> {
            let n = ctx.len();
            for o in (1..=self.order).rev() {
                if o <= n {
                    if let Some(t) = self.lane_counts(o, &ctx[n - o..]) {
                        return Some(t.clone());
                    }
                }
            }
            None
        }

        /// **The two-table read — global KNx + the session lane** (`Model.lean genDistKN`): `self` is
        /// the frozen global, `sess` a live reader over the running conversation; the session's counts
        /// at its longest resolving suffix fold on top (weighted `w_sess`), so it wins its own suffix
        /// (induction) while the global stays calibrated. In-context learning by the fold.
        pub fn dist_session(&self, ctx: &[u32], sess: &TokenReader, w_sess: i32) -> SparseDist {
            let mut p = self.dist(ctx);
            let (n, k) = (ctx.len(), self.order.max(sess.order));
            for o in (1..=k).rev() {
                if o <= n {
                    if let Some(t) = sess.lane_counts(o, &ctx[n - o..]) {
                        let w: Vec<(u32, i32)> = t
                            .iter()
                            .map(|&(b, c)| (b, c.saturating_mul(w_sess)))
                            .collect();
                        kn_refine(self.d, &mut p, &w);
                        break;
                    }
                }
            }
            p
        }

        /// **The KN read with a fuzzy far lane folded in** (the spectral resonance lane — `near_twin_recall`).
        /// `lane_counts` is the lane's recalled `[(token, count)]` for the current context window (e.g.
        /// [`crate::SpectralLane::counts`]); it is folded on top of the base KN distribution by one `kn_refine`
        /// (weight `w_lane`), so a paraphrased far cue supplies its continuation. A participation-ratio DOORWAY
        /// gates it: the lane fires only when its recall is PEAKY (`PR = (Σc)²/Σc² ≤ pr_max` — confident,
        /// concentrated), so a diffuse bucket (mostly the frequent-word floor) can't smear the generic
        /// distribution (the byte-face lesson: ungated resonance wrecks bits/tok). `pr_max = ∞` disables the gate.
        pub fn dist_lane(
            &self,
            ctx: &[u32],
            lane_counts: Option<&[(u32, i32)]>,
            w_lane: i32,
            pr_max: f64,
        ) -> SparseDist {
            let mut p = self.dist(ctx);
            if let Some(t) = lane_counts {
                if !t.is_empty() {
                    let (s1, s2) = t.iter().fold((0.0f64, 0.0f64), |(a, b), &(_, c)| {
                        (a + c as f64, b + (c as f64) * (c as f64))
                    });
                    let pr = if s2 > 0.0 {
                        s1 * s1 / s2
                    } else {
                        f64::INFINITY
                    };
                    if pr <= pr_max {
                        let w: Vec<(u32, i32)> = t
                            .iter()
                            .map(|&(b, c)| (b, c.saturating_mul(w_lane)))
                            .collect();
                        kn_refine(self.d, &mut p, &w);
                    }
                }
            }
            p
        }

        /// **The KN read with a SURPRISE-CALIBRATED fuzzy lane** — the fix for the fixed-gate dilemma (a PR
        /// doorway that protects generic text also blocks the needle, because haystack distractors inflate PR
        /// in both regimes). Instead of gating the whole lane, gate each token: fold only tokens the lane makes
        /// far MORE likely than their global base rate — surprise ratio `(c/C) / p_global(tok) ≥ min_ratio`.
        /// The frequent-word floor ("the": lane share ≈ base rate, ratio ≈ 1) is dropped; a rare planted answer
        /// (tiny base rate, large lane share) has a huge ratio and is kept. This is calibrated surprise —
        /// relative to what retrieval provides, not an absolute threshold — so ONE setting both recalls the
        /// paraphrased needle and leaves generic prediction untouched.
        pub fn dist_lane_calibrated(
            &self,
            ctx: &[u32],
            lane_counts: Option<&[(u32, i32)]>,
            w_lane: i32,
            min_ratio: f64,
            min_share: f64,
        ) -> SparseDist {
            let mut p = self.dist(ctx);
            if let Some(t) = lane_counts {
                let c_tot: i64 = t.iter().map(|&(_, c)| c as i64).sum();
                if c_tot > 0 {
                    // CONFIDENCE (per-query): only engage the lane when ONE token DOMINATES the bucket — a real
                    // retrieval is peaked on its answer; a generic/coincidental hit is diffuse. A diffuse bucket
                    // (no token above `min_share` of the mass) contributes nothing, so generic prediction is
                    // untouched — this is what the per-token PR/ratio gates alone could not do.
                    let top = t.iter().map(|&(_, c)| c as i64).max().unwrap_or(0) as f64;
                    if top / c_tot as f64 >= min_share {
                        let denom = self.uni_tot as f64 + self.vocab as f64;
                        // SURPRISE: of the peaked bucket, fold the tokens the lane makes far likelier than their
                        // global base rate (drops the frequent-word floor "the"; keeps the rare planted answer).
                        let kept: Vec<(u32, i32)> = t
                            .iter()
                            .filter(|&&(tok, c)| {
                                let lane_share = c as f64 / c_tot as f64;
                                let g = self.uni.get(&tok).copied().unwrap_or(0) as f64;
                                let global_p = (g + 1.0) / denom;
                                lane_share / global_p >= min_ratio
                            })
                            .map(|&(tok, c)| (tok, c.saturating_mul(w_lane)))
                            .collect();
                        if !kept.is_empty() {
                            kn_refine(self.d, &mut p, &kept);
                        }
                    }
                }
            }
            p
        }

        /// **The surprise / information of a token** — `−log₂ p_global(tok)` from the global unigram
        /// (`MirasCountLM.surprise_eq_info`: surprise IS `NullCellCoding.info`). The MIRAS write weight: an
        /// observation is retained in proportion to how surprising it is, so an informative binding (a rare
        /// token) is written strongly and predictable filler weakly — the exact-count retention gate, no
        /// learned decay. O(1) — a unigram lookup, cheap enough to weight every write.
        pub fn info(&self, tok: u32) -> f64 {
            let g = self.uni.get(&tok).copied().unwrap_or(0) as f64;
            let denom = self.uni_tot as f64 + self.vocab as f64;
            -((g + 1.0) / denom).log2()
        }

        /// **The vote + surprise lane read (LSHRecall-faithful).** `vote_counts` is the per-token table-vote
        /// (`SpectralLane::vote_counts`). Fold only tokens with vote ≥ `min_vote` (strongly retrieved across
        /// tables — survives dilution, `LSHRecall.clean_recall`) AND info ≥ `min_info` bits (surprising — not a
        /// frequent-word coincidence). On a generic position no token clears both (diffuse, low-vote) so the
        /// lane is silent; on a real recall the needle (vote = agree, high info) clears both and fires. This is
        /// the gate that fixes the dilution the summed-count read could not: the retrieval signal is the vote,
        /// not the mass. Fold weight = vote (confidence). No learned decay (MIRAS exact-count retention).
        pub fn dist_lane_vote(
            &self,
            ctx: &[u32],
            vote_counts: Option<&[(u32, i32)]>,
            w_lane: i32,
            min_vote: i32,
            min_info: f64,
            max_base_conf: f64,
        ) -> SparseDist {
            let mut p = self.dist(ctx);
            // SURPRISE ROUTING (the human-memory move): consult the lane ONLY when the base model is UNCERTAIN.
            // If the base already predicts something confidently (its top normalized prob ≥ max_base_conf), the
            // local n-gram knows the answer — folding a fuzzy retrieval can only smear it, so skip. The lane
            // speaks only where the base is clueless (a far/paraphrased dependency) — where it can only help.
            if p.conf() >= max_base_conf {
                return p;
            }
            if let Some(t) = vote_counts {
                let kept: Vec<(u32, i32)> = t
                    .iter()
                    .filter(|&&(tok, v)| v >= min_vote && self.info(tok) >= min_info)
                    .map(|&(tok, v)| (tok, v.saturating_mul(w_lane)))
                    .collect();
                if !kept.is_empty() {
                    kn_refine(self.d, &mut p, &kept);
                }
            }
            p
        }

        /// Normalized probability of `tok` under a sparse dist — the read a bits/token measurement
        /// scores. Shared by the plain and lane reads.
        ///
        /// **No clamp, on purpose — this was `(p.prob(tok) / mass.max(1e-30)).max(1e-12)`.** `f64::max`
        /// returns its NON-NaN operand, so BOTH clamps here were NaN launderers on the crate's headline
        /// metric: a NaN mass became `1e-30` (turning any probability into a huge finite number), and a
        /// NaN probability became `1e-12`, which `bits_per_token` scored as a tidy `39.86` bits — a
        /// broken read is not distinguishable from a merely bad one once it has been through that.
        ///
        /// Both were dead code on every correct read, which is the whole objection to them:
        ///   * `mass = Σadds·frame + scale`, and `scale` is `1.0` scaled by one `gamma` per lane.
        ///     `kn_discounts` returns `d.0 = f1/(f1+2·f2) > 0` whenever `n1 > 0` (and `0.75` when it is
        ///     not), and the `c <= 0` filter in [`TokenLM::reader`] makes every list non-empty with
        ///     `ftot > 0`, so `gamma > 0` and `mass > 0` structurally.
        ///   * MEASURED: over the 100 792-token enwik8 held-out read (`examples/order_gate cost`, 4 MB
        ///     train, |V| 9438, order 4) the `1e-12` floor fired **0** times and the `1e-30` floor **0**
        ///     times; the smallest normalized probability seen was **2.31e-6**, six orders of magnitude
        ///     clear of the floor. bits/token is **9.034577 before and after** — identical.
        ///
        /// `debug_assert` states the invariant where it is cheap; in release a broken read reaches the
        /// caller as `NaN`/`inf`, which is loud, instead of as a plausible number.
        pub fn prob_norm(p: &SparseDist, tok: u32) -> f64 {
            let mass = p.cand_mass() + p.scale;
            debug_assert!(
            mass.is_finite() && mass > 0.0,
            "the sparse read's normalizer is not a positive real ({mass}) — the distribution is not a measure and no probability derived from it means anything"
        );
            p.prob(tok) / mass
        }

        /// The most likely next token (argmax of the sparse [`TokenReader::dist`]).
        pub fn argmax(&self, ctx: &[u32]) -> u32 {
            self.dist(ctx).argmax()
        }

        /// Argmax of the two-table read ([`TokenReader::dist_session`]).
        pub fn argmax_session(&self, ctx: &[u32], sess: &TokenReader, w_sess: i32) -> u32 {
            self.dist_session(ctx, sess, w_sess).argmax()
        }

        /// Average held-out bits/token (lower = better) over `toks`. `prob(target)` is normalized by
        /// the total mass (`Σ adds + scale`), so the read is a proper distribution.
        ///
        /// Since [`prob_norm`](Self::prob_norm) no longer clamps, each failure mode is now loud and
        /// poisons the mean rather than nudging it: `p = NaN ⇒ NaN`, `p = 0 ⇒ +inf`, `p < 0 ⇒ NaN`. A
        /// caller that wants a bounded score should clamp KNOWINGLY, after checking `is_finite`.
        pub fn bits_per_token(&self, toks: &[u32]) -> f64 {
            let mut bits = 0.0;
            let mut n = 0usize;
            for i in 1..toks.len() {
                let p = self.dist(&toks[i.saturating_sub(self.order)..i]);
                let pf = TokenReader::prob_norm(&p, toks[i]);
                bits += -pf.log2();
                n += 1;
            }
            bits / n.max(1) as f64
        }

        /// Greedy generation from `seed` for `n` tokens — O(order) per token, no KV.
        pub fn generate(&self, seed: &[u32], n: usize) -> Vec<u32> {
            let mut out = seed.to_vec();
            for _ in 0..n {
                let ctx = &out[out.len().saturating_sub(self.order)..];
                out.push(self.argmax(ctx));
            }
            out
        }

        /// **Sampling decode (Piece 1) — draw the next token from the conditional count distribution.** Argmax
        /// is greedy and loops; the model already carries the full distribution, so ROULETTE sampling from it
        /// is non-degenerate. Exact under the sparse KNx read: with prob `Σadds/M` draw a candidate weighted by
        /// its extra mass `adds`, else (prob `scale/M`) draw uniformly from the vocab floor — so every token's
        /// draw probability is exactly `(adds+scale/vocab)/M`. `temp` sharpens (<1) or flattens (>1) the peaky
        /// mass. `rng` is a native LCG (multiply+add, no XOR dependency).
        pub fn sample(&self, ctx: &[u32], rng: &mut u64, temp: f64) -> u32 {
            let p = self.dist(ctx);
            // Restrict to the CANDIDATE mass (the tokens the model actually predicts) — the uniform KN backoff
            // floor is the smoothing reserve, not a generation target; sampling it injects garbage. This is
            // nucleus-style: draw among the peaky candidates, renormalized, with temperature.
            let cands = p.candidates();
            let w: Vec<(u32, f64)> = if (temp - 1.0).abs() < 1e-9 {
                cands
            } else {
                cands
                    .into_iter()
                    .map(|(t, v)| (t, v.powf(1.0 / temp.max(1e-6))))
                    .collect()
            };
            let cand: f64 = w.iter().map(|(_, v)| v).sum();
            if cand <= 0.0 {
                // no learned continuation — back off to the global unigram, never uniform garbage.
                return self.sample_unigram(rng);
            }
            let u = (lcg(rng) >> 11) as f64 / (1u64 << 53) as f64; // uniform [0,1)
            let mut x = u * cand;
            for &(t, v) in &w {
                if x < v {
                    return t;
                }
                x -= v;
            }
            w.last().map(|&(t, _)| t).unwrap_or(0) // fp guard
        }

        /// Draw a token from the global unigram distribution (the sensible fallback when a context has no
        /// learned continuation — common words, not uniform noise).
        fn sample_unigram(&self, rng: &mut u64) -> u32 {
            if self.uni_tot == 0 {
                return (lcg(rng) % self.vocab.max(1) as u64) as u32;
            }
            let mut x = (lcg(rng) % self.uni_tot) as i64;
            // ASCENDING TOKEN ID (`[ORDER-FREE]`). `uni_tot` is an integer Σ, so it is exact and order-free
            // — but the WALK is not: which token the offset `x` lands on is a function of the enumeration.
            // Walking `uni.iter()` made the draw a function of the `Table`'s address order, i.e. of its
            // capacity. Sorted once per call and only on the no-candidate fallback path.
            let mut u: Vec<(u32, i64)> = self.uni.iter().map(|(&t, &c)| (t, c)).collect();
            u.sort_unstable_by_key(|&(t, _)| t);
            for (t, c) in u {
                if x < c {
                    return t;
                }
                x -= c;
            }
            0
        }

        /// **Prompt-CONDITIONED sampling** — the serving decode. A local order-k n-gram can only see the last
        /// `k` tokens, so it cannot track the QUESTION or recall anything stated earlier in the conversation
        /// (`CountLMFloor`: its floor is `H(X|local)`). Mix in a `cache` over the whole prompt/conversation
        /// (`token → weight`), with an uncertainty-ADAPTIVE weight (`CountLMFloor §3 routing_dominates`): when
        /// the base is unsure — exactly where the far context matters — the cache leads, so generation tracks
        /// the prompt AND recalls facts stated earlier (test-time memory). `alpha` is the max cache weight.
        ///
        /// The `cache` type is CALLER-owned (`examples/serve.rs` builds and mutates one across the decode   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
        /// loop), so the signature is left alone rather than made generic: the generic would buy nothing
        /// here, because the measurement below says the fold's own local map should stay on the std map
        /// too, so there would be no `CoordMap` caller to serve.
        pub fn sample_conditioned(
            &self,
            ctx: &[u32],
            cache: &HashMap<u32, f64>,
            rng: &mut u64,
            temp: f64,
            alpha: f64,
        ) -> u32 {
            // LOOP-EXEMPT: caller-owned map type (examples/serve.rs); and see `mixed` below.
            let p = self.dist(ctx);
            let a = alpha * (1.0 - p.conf()); // more cache where the base n-gram is uncertain
            let it = 1.0 / temp.max(1e-6);
            let cands = p.candidates(); // ascending token id — `SparseDist::canon`
            let base_tot: f64 = cands.iter().map(|(_, v)| v.powf(it)).sum();
            // the cache Σ in ascending token id: an f64 Σ over `cache.values()` is a function of the
            // CALLER's map instance, and std seeds `RandomState` per instance AND per process.
            let mut cv: Vec<(u32, f64)> = cache.iter().map(|(&t, &c)| (t, c)).collect();
            cv.sort_unstable_by_key(|&(t, _)| t);
            let cache_tot: f64 = cv.iter().map(|&(_, c)| c).sum();
            // Same verdict as `SparseDist::adds`, measured at ITS own shape (`examples/trinity_sparsedist`,
            // `[mixed]`): built from the real per-`dist()` candidate sets + a 64-entry cache — 2993 maps,
            // 1 830 397 inserts, one build and TWO drains (the Σ, then the roulette walk). Identical-output
            // gated on the (token, f64 BITS) set: std 16.3 vs `CoordMap` 18.9 ns/insert ⇒ std 1.15×. The
            // drain is weighted double here, so this site is even less favourable to `CoordMap` than `adds`.
            //
            // A separate finding from the same run, NOT fixed here because it is a behaviour change and
            // outside this pass: the roulette walk below reads the map's ITERATION ORDER, and std seeds
            // `RandomState` per process — so the same `ctx` and the same `rng` seed select a DIFFERENT
            // token on different runs of the same binary (`trinity_sparsedist order` prints the order and
            // the Σ; three runs gave three orders and a 1-ULP spread in the Σ). `lcg`'s "deterministic +
            // reproducible" only holds within a process. `argmax`'s `max_by` tie-break and `cand_mass`'s
            // f64 Σ read the same order. A `CoordMap` is order-stable across processes and would FIX
            // this; that is a reason to revisit the site, but not at a 1.15× slowdown without asking.
            let mut mixed: HashMap<u32, f64> = HashMap::new(); // LOOP-EXEMPT: std 1.15× faster at the measured shape (build + 2 drains).
            if base_tot > 0.0 {
                for &(t, v) in &cands {
                    *mixed.entry(t).or_insert(0.0) += (1.0 - a) * v.powf(it) / base_tot;
                }
            }
            if cache_tot > 0.0 {
                for &(t, c) in &cv {
                    *mixed.entry(t).or_insert(0.0) += a * c / cache_tot;
                }
            }
            if mixed.is_empty() {
                return self.sample_unigram(rng);
            }
            // **The canonical drain, and the reason the same seed gave two different stories.** The Σ and
            // the roulette walk below both read `mixed`'s iteration; std seeds `RandomState` per process,
            // so the same binary, the same `ctx` and the same `rng` selected a DIFFERENT token on a
            // different run. Sorting by token id makes both a function of the map's contents. `[ORDER-FREE]`
            let mut mv: Vec<(u32, f64)> = mixed.iter().map(|(&t, &w)| (t, w)).collect();
            mv.sort_unstable_by_key(|&(t, _)| t);
            let tot: f64 = mv.iter().map(|&(_, w)| w).sum();
            let mut x = (lcg(rng) >> 11) as f64 / (1u64 << 53) as f64 * tot;
            for &(t, w) in &mv {
                if x < w {
                    return t;
                }
                x -= w;
            }
            mv.first().map(|&(t, _)| t).unwrap_or(0) // fp guard — the smallest id, not an arbitrary one
        }

        /// Sample `n` tokens from `seed` with temperature `temp`, seeded by `rng_seed` — the non-looping decode.
        pub fn generate_sample(
            &self,
            seed: &[u32],
            n: usize,
            temp: f64,
            rng_seed: u64,
        ) -> Vec<u32> {
            let mut rng = rng_seed | 1;
            let mut out = seed.to_vec();
            for _ in 0..n {
                let ctx = &out[out.len().saturating_sub(self.order)..];
                out.push(self.sample(ctx, &mut rng, temp));
            }
            out
        }
    }

    /// `x · 2^e` by exponent arithmetic — no `powi`, no table, exact when it does not over/underflow
    /// (`libm`'s `scalbn`). Used by [`SparseDist::cand_mass`]'s fixed-point Σ.
    #[inline]
    fn scalb(x: f64, e: i32) -> f64 {
        // split the shift so |e| up to 2044 is representable in two (or three) exact multiplies.
        let step = |e: i32| f64::from_bits((((e + 1023) as u64) & 0x7ff) << 52);
        let h = e.clamp(-1000, 1000);
        let r = e - h;
        x * step(h / 2) * step(h - h / 2) * step(r.clamp(-1000, 1000))
    }

    /// A native LCG PRNG step (multiply + add, no XOR): `s' = s·6364136223846793005 + 1442695040888963407`.
    /// The returned state's high bits are the random draw (`MirasCountLM`-style, deterministic + reproducible).
    #[inline]
    fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Exact-suffix induction over tokens, and merge is order-free.
        #[test]
        fn folds_and_completes() {
            // "a b c d e" repeated — after "c d" the model must predict "e".
            let seq: Vec<u32> = [10u32, 11, 12, 13, 14]
                .iter()
                .cloned()
                .cycle()
                .take(200)
                .collect();
            let mut m = TokenLM::new(8, 64);
            m.fold(&seq);
            let r = m.reader();
            assert_eq!(r.argmax(&[12, 13]), 14, "c d -> e");
            assert_eq!(r.argmax(&[13, 14]), 10, "d e -> a (wraps)");
        }

        #[test]
        fn merge_is_order_free() {
            let a: Vec<u32> = (0..500).map(|i| (i * 7 % 60) as u32).collect();
            let (h1, h2) = a.split_at(250);
            let mut full = TokenLM::new(6, 64);
            full.fold(&a);
            let (mut x, mut y) = (TokenLM::new(6, 64), TokenLM::new(6, 64));
            x.fold(h1);
            y.fold(h2);
            let mut m = TokenLM::new(6, 64);
            m.merge(&x);
            m.merge(&y);
            // note: merge of shard folds ≈ full fold except at the shard boundary window; check the
            // signatures are close in total mass (exact-merge property of the ledger).
            assert!(m.signature().0 > 0 && full.signature().0 > 0);
        }

        /// The session lane wins its own suffix (in-context binding).
        #[test]
        fn session_binds() {
            let mut glob = TokenLM::new(8, 64);
            glob.fold(&[1u32, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]); // global: 3 -> 4
            let mut sess = TokenLM::new(8, 64);
            sess.fold(&[3u32, 9, 3, 9, 3, 9]); // session: 3 -> 9 (a new binding)
            let gr = glob.reader();
            let sr = sess.reader();
            assert_eq!(gr.argmax(&[3]), 4, "global alone: 3 -> 4");
            assert_eq!(
                gr.argmax_session(&[3], &sr, 12),
                9,
                "with session: 3 -> 9 (induction wins)"
            );
        }

        // ══════════════════════════════════════════════════════════════════════════════════════════
        // THE STANDING LANDMINE (`f8a1709`)
        //
        // `Table::add` is the group operation over ℤ, so it keeps a key whose running total returns to
        // 0. `CountLM::reader` and `TokenCountLM::reader` both had to grow a `c <= 0` filter because an
        // unfiltered freeze read that residue: phantom unigram mass, a continuation TYPE minted at FULL
        // weight 1, and `(t, 0)` entering `dist` where it inflates the backoff γ — and an all-residue
        // context gives `ftot == 0` ⇒ `gamma = inf` ⇒ NaN.
        //
        // `TokenLM::reader` is structurally identical. It was safe only because this type exposes
        // `merge` and no `unfold`, so no count could ever reach 0. The filter is now present anyway,
        // and these two tests are what keeps that from being a comment nobody reads: the first asserts
        // the premise that made it safe, the second proves the filter is not vacuous by supplying the
        // `unfold` the type does not have and showing the read survives it exactly.
        // ══════════════════════════════════════════════════════════════════════════════════════════

        /// **The premise, asserted.** `TokenLM`'s entire mutation surface is `fold`, `fold_range` and
        /// `merge`, and every one of them adds a strictly positive count, so no key can reach `0` or go
        /// negative. VERIFIED 2026-07-31: there is no `unfold`/`unfold_any_order`/`sub` on this type.
        ///
        /// If you are here because you just added one: the `c <= 0` filter in [`TokenLM::reader`] is
        /// what stops it reintroducing `f8a1709` verbatim — do not remove it, and see
        /// `the_residue_filter_is_what_makes_a_future_unfold_exact_in_the_READ` for what it buys.
        #[test]
        fn the_only_thing_keeping_reader_honest_is_the_absence_of_unfold() {
            let a: Vec<u32> = (0..300).map(|i| (i * 7 % 40) as u32).collect();
            let b: Vec<u32> = (0..300).map(|i| (i * 13 % 40 + 20) as u32).collect();
            let mut x = TokenLM::new(4, 64);
            x.fold(&a);
            x.fold_range(&b, 10, 200);
            let mut y = TokenLM::new(4, 64);
            y.fold(&b);
            x.merge(&y);
            assert!(
                x.flat.iter().count() > 100,
                "non-vacuous: the ledger has keys to check"
            );
            let bad = x.flat.iter().filter(|(_, &c)| c <= 0).count();
            assert_eq!(
            bad, 0,
            "fold/fold_range/merge are additions of +1 — no key can reach 0 without a subtraction"
        );
            // and `signature`'s `c != 0` filter is therefore counting every key, which is the observable
            // form of the same statement.
            assert_eq!(
                x.signature().1,
                x.flat.iter().count(),
                "no key is being skipped as residue today"
            );
        }

        /// **The filter is not vacuous — proved by supplying the missing operation.** `unfold` does not
        /// exist on `TokenLM`; this test adds the exact thing anyone would write (`flat.add(k, -c)`,
        /// the ℤ-group inverse) and asserts the property that has to hold when someone does: after
        /// `merge(B); unfold(B)`, the READ — every probability, the discounts, the unigram floor, the
        /// held-out bits — must be bit-identical to the model that never saw B, not merely the ledger.
        ///
        /// `B` is deliberately DISJOINT from `A` so it contributes keys `A` never had; those are exactly
        /// the keys that survive at count 0 and that an unfiltered freeze would read as observations.
        ///
        /// **MEASURED by transplanting the bug** (filter deleted, everything else held): `max |Δp|` over
        /// the probe surface **0.0 → 4.31e-1**, and held-out bits/token **6.208387 → 6.415037 (+3.33 %)**
        /// — while `signature()` was restored EXACTLY in both cases. That gap is the entire trap: the
        /// ledger check that everyone writes cannot see this, and only a read-level assertion can.
        ///
        /// One difference from the byte face worth recording, since it changes which symptoms appear:
        /// `CountLM::reader` ticked `uni[b] += 1` per key and so had its unigram floor skewed by
        /// residue, but this function does `uni.add(t, c)`, and a residue key contributes `c == 0`. So
        /// `uni_tot` is measured UNCHANGED (399 → 399) and the damage arrives entirely through the other
        /// two channels: the continuation tick, which is `+1` regardless of the count and therefore
        /// cannot tell a residue key from a real observation, and the `(t, 0)` entry in `dist`, which
        /// `kn_refine` counts into `nn3` and charges to the backoff γ.
        #[test]
        #[allow(non_snake_case)] // "READ" is the emphasis the test name makes; renaming would orphan references to it
        fn the_residue_filter_is_what_makes_a_future_unfold_exact_in_the_READ() {
            /// The `unfold` `TokenLM` does not have: the ℤ-group inverse of `merge`, written the way it
            /// would be written. This is a test fixture, not an API — see the module comment above.
            fn unfold(dst: &mut TokenLM, src: &TokenLM) {
                assert_eq!(dst.order, src.order);
                for (&k, &c) in src.flat.iter() {
                    dst.flat.add(k, -c);
                }
            }

            let a: Vec<u32> = (0..400).map(|i| (i * 7 % 30) as u32).collect();
            let b: Vec<u32> = (0..400).map(|i| (i * 11 % 29 + 34) as u32).collect(); // disjoint alphabet
                                                                                     // the held-out stream must VISIT the contexts B contributed, or the measurement is blind to
                                                                                     // the very keys the residue lives on — which is the whole failure mode of checking the
                                                                                     // ledger signature instead of the read.
            let held: Vec<u32> = (0..240)
                .map(|i| {
                    if i % 2 == 0 {
                        (i * 7 % 30) as u32
                    } else {
                        (i * 11 % 29 + 34) as u32
                    }
                })
                .collect();
            let ctxs: Vec<Vec<u32>> = vec![
                vec![7],
                vec![14, 21],
                vec![0, 7, 14],
                vec![21, 28, 5, 12],
                vec![34, 45],
                vec![45, 34, 56],
            ];

            let mut pristine = TokenLM::new(4, 64);
            pristine.fold(&a);
            let sig0 = pristine.signature();
            let base = surface(&pristine.reader(), &ctxs, 64);
            let bits0 = pristine.reader().bits_per_token(&held);

            let mut round = TokenLM::new(4, 64);
            round.fold(&a);
            let mut bm = TokenLM::new(4, 64);
            bm.fold(&b);
            round.merge(&bm);
            unfold(&mut round, &bm);

            // the LEDGER is restored — this much was always true, and is exactly why the bug was silent.
            assert_eq!(
                round.signature(),
                sig0,
                "merge/unfold restores the counts exactly"
            );
            // …but only because `signature` skips `c == 0`. The residue is physically there:
            let residue = round.flat.iter().filter(|(_, &c)| c == 0).count();
            assert!(
                residue > 50,
                "non-vacuous: {residue} residue keys are present in the ledger"
            );

            // the READ is restored too — which is what the `c <= 0` filter buys and what the ledger
            // signature above cannot see.
            let after = surface(&round.reader(), &ctxs, 64);
            assert_eq!(
                max_surface_diff(&base, &after),
                0.0,
                "every probability bit-identical after merge/unfold"
            );
            assert_eq!(
                round.reader().d,
                pristine.reader().d,
                "the KN discounts too — they are count-of-counts"
            );
            assert_eq!(
                round.reader().uni_tot,
                pristine.reader().uni_tot,
                "and the unigram floor is not skewed"
            );
            assert_eq!(
                round.reader().bits_per_token(&held),
                bits0,
                "held-out bits/token bit-identical"
            );
        }

        /// Read surface: `prob_norm` for every token of `vocab`, at each probe context.
        fn surface(r: &TokenReader, ctxs: &[Vec<u32>], vocab: u32) -> Vec<Vec<f64>> {
            ctxs.iter()
                .map(|c| {
                    let p = r.dist(c);
                    (0..vocab).map(|t| TokenReader::prob_norm(&p, t)).collect()
                })
                .collect()
        }

        /// Max |difference| between two read surfaces — **NaN-PROPAGATING, deliberately.** The obvious
        /// `.fold(0f64, f64::max)` returns its non-NaN operand, so a surface that is entirely NaN
        /// reduces to `0.0` and `assert_eq!(.., 0.0)` reads as "bit-identical" — the instrument
        /// certifying exactness built out of the bug it is meant to catch. Once NaN enters it stays:
        /// `m.max(v)` would drop it on the next finite element, so both operands are tested.
        fn max_surface_diff(x: &[Vec<f64>], y: &[Vec<f64>]) -> f64 {
            x.iter()
                .zip(y)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(&u, &v)| (u - v).abs()))
                .fold(0f64, |m, v| {
                    if m.is_nan() || v.is_nan() {
                        f64::NAN
                    } else {
                        m.max(v)
                    }
                })
        }

        /// The exactness instrument above must not be able to certify a broken surface, or the test it
        /// backs proves nothing. Pins what the old `f64::max` idiom does so it cannot silently return.
        #[test]
        fn max_surface_diff_propagates_nan_instead_of_certifying_it() {
            assert_eq!(
                f64::NAN.max(0.0),
                0.0,
                "PINNED: f64::max returns the non-NaN operand"
            );
            let all_nan = vec![vec![f64::NAN; 8]; 3];
            let zeros = vec![vec![0f64; 8]; 3];
            let old = |x: &[Vec<f64>], y: &[Vec<f64>]| -> f64 {
                x.iter()
                    .zip(y)
                    .flat_map(|(a, b)| a.iter().zip(b).map(|(&u, &v)| (u - v).abs()))
                    .fold(0f64, f64::max)
            };
            assert_eq!(
                old(&all_nan, &zeros),
                0.0,
                "PINNED: the old idiom certifies an all-NaN surface as bit-exact"
            );
            assert!(
                max_surface_diff(&all_nan, &zeros).is_nan(),
                "the replacement does not"
            );
            // an EARLY NaN must survive the rest of the fold — a naive `m.max(v)` drops it on the next
            // finite element.
            let mut nan_first = vec![vec![0f64; 8]; 3];
            nan_first[0][0] = f64::NAN;
            nan_first[2][7] = 0.5;
            assert!(
                max_surface_diff(&nan_first, &zeros).is_nan(),
                "an early NaN is not dropped by later finite entries"
            );
            // and it is still a working max, or the exactness assertions above would be vacuous.
            let mut finite = vec![vec![0f64; 8]; 3];
            finite[1][3] = 0.25;
            assert_eq!(
                max_surface_diff(&finite, &zeros),
                0.25,
                "still the plain max on finite surfaces"
            );
            assert_eq!(
                max_surface_diff(&zeros, &zeros),
                0.0,
                "and 0.0 on genuinely identical ones"
            );
        }

        /// **The metric must report a broken read, not score it.** `prob_norm` was
        /// `(p.prob(tok) / mass.max(1e-30)).max(1e-12)`; both clamps returned the non-NaN operand, so a
        /// NaN read came back as `1e-12` and `bits_per_token` scored it as a respectable `39.86` bits.
        #[test]
        fn prob_norm_reports_a_broken_read_instead_of_laundering_it() {
            // ── the primitive, and what it used to buy ──
            assert_eq!(
                f64::NAN.max(1e-12),
                1e-12,
                "PINNED: f64::max returns the non-NaN operand"
            );
            let laundered = -f64::NAN.max(1e-12f64).log2();
            assert!(
                (laundered - 39.863).abs() < 0.01,
                "PINNED: a NaN probability scored {laundered} bits"
            );

            // ── a NaN read is now LOUD at both former clamp sites ──
            // In a debug build the `debug_assert` inside `prob_norm`/`conf` fires first, which is the
            // loudest outcome available; in release there is no assert and the NaN reaches the caller.
            // Either is acceptable, and both are what the clamps used to prevent — so require one.
            let loud = |name: &str, f: &dyn Fn() -> f64| {
                let prev = std::panic::take_hook();
                std::panic::set_hook(Box::new(|_| {})); // the debug_assert message is the expected case here
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
                std::panic::set_hook(prev);
                match r {
                    Err(_) => assert!(
                        cfg!(debug_assertions),
                        "{name} panicked outside a debug build"
                    ),
                    Ok(v) => assert!(v.is_nan(), "{name} laundered a NaN read into {v:e}"),
                }
            };
            let nan_mass = SparseDist {
                adds: HashMap::new(),
                frame: 1.0,
                scale: f64::NAN,
                vocab: 16,
            }; // LOOP-EXEMPT: `SparseDist::adds` is itself LOOP-EXEMPT (std 1.24× at the measured shape) — this literal must match its field type.
            loud("prob_norm(NaN normalizer)", &|| {
                TokenReader::prob_norm(&nan_mass, 3)
            });
            let nan_p = SparseDist::from_adds(16, &[(3, f64::NAN)]);
            loud("prob_norm(NaN probability)", &|| {
                TokenReader::prob_norm(&nan_p, 3)
            });
            // `conf` is a ROUTING decision (`dist_lane_vote` early-returns on it), so a laundered value
            // does not error — it silently picks a branch.
            loud("conf(NaN candidate mass)", &|| nan_p.conf());
            // and the mass itself: `if a > mx` skipped NaN and `NaN as i128` is 0, so a NaN entry used
            // to disappear from `cand_mass` without a trace.
            assert!(
                nan_p.cand_mass_pub().is_nan(),
                "cand_mass does not swallow a NaN entry as zero mass"
            );

            // ── and the healthy read is untouched: still a measure, still a finite score ──
            let mut m = TokenLM::new(4, 64);
            m.fold(&(0..400).map(|i| (i * 7 % 30) as u32).collect::<Vec<u32>>());
            let r = m.reader();
            let p = r.dist(&[7, 14]);
            let tot: f64 = (0..64u32).map(|t| TokenReader::prob_norm(&p, t)).sum();
            assert!((tot - 1.0).abs() < 1e-9, "still a measure: Σp = {tot}");
            assert!(
                r.bits_per_token(&[0u32, 7, 14, 21, 28, 5, 12, 19])
                    .is_finite(),
                "and still a finite score on a real read"
            );
        }
    }
}

pub mod token_countlm {
    //! `TokenCountLM` — a CountLM decoder for arbitrary token vocabularies, at **any context order**.
    //!
    //! This is the token-ID face of the count/accumulate fold: ViT patch ids, image codes, BPE text ids,
    //! or any other `u32` token stream can be folded, frozen into a reader, and greedily decoded back
    //! out. The representation is the same table pattern as the byte LM, but with an explicit vocab size
    //! and `u32` labels instead of raw bytes.
    //!
    //! ## Why the context is a rolling hash, not a packed integer
    //!
    //! The context used to be *positionally packed* — each token shifted into its own 32-bit lane of a
    //! `u128`, which capped the order at **4 tokens**, hard, regardless of what the caller asked for.
    //! That cap was not a modelling choice; it was an artifact of the key's width, and it silently
    //! shaped every downstream experiment: a fused vision+text stream that wants a whole patch grid of
    //! visual evidence per character cannot say so in 4 lanes, so the evidence gets hand-compressed into
    //! 4 weak features before it ever reaches the table — the tail wagging the model.
    //!
    //! The key here is instead a **polynomial rolling hash mod 2⁶⁴**: `h(ctx) = Σ ctx[j]·B^(o-1-j)`
    //! over a large odd base. There is no order limit — 4, 40, or 400 tokens of context are the same
    //! fixed-size key. Two properties are what make this a drop-in for the packed integer rather than a
    //! lossy approximation of it:
    //!
    //! * **It is suffix-decomposable.** The Kneser–Ney continuation lane needs, for a context of order
    //!   `o`, the key of that context with its oldest token dropped. With a positional pack that was a
    //!   bitmask; here it is `h − oldest·B^(o-1)` — exact, `O(1)`, no re-hash — which is why the oldest
    //!   token rides in the key ([`ctx_key`]). Both are one subtraction; neither re-scans the context.
    //! * **It is incrementally computable.** Folding position `i` visits orders `1..=k`, and each
    //!   order's hash is the previous order's plus one term: `h_o = h_{o-1} + tokens[i-o]·B^(o-1)`. So a
    //!   `k`-order fold costs `O(k)` per position, not `O(k²)` — the streaming law's own shape
    //!   (`Collapse.streaming_law`: extend the rest state, never re-scan it).
    //!
    //! Distinct contexts colliding to one key is possible, as with any hash; see [`B`] for the width
    //! chosen and the collision arithmetic behind it.
    //!
    //! ## Why the read is sparse
    //!
    //! A byte LM's vocab is 256, so materializing a dense `Vec<f64>` per prediction was free. A BPE text
    //! vocab ([`crate::Tokenizer`]) is ~50k, and a fused vision+text vocab is larger still — a dense
    //! distribution per token would allocate and scan 50k floats *per predicted token*, which is the
    //! whole decode budget. [`Reader::read`] instead returns the distribution in the form the KN
    //! filtration actually produces it: a scalar `scale` on the (fixed, unit-sum) floor plus a sparse
    //! list of per-token additions. Every consumer — [`Reader::argmax`], [`Reader::prob`],
    //! [`Reader::bits_per_token`] — reads off that, touching only the tokens the context actually
    //! attests. [`Reader::dist`] still materializes the dense vector for callers that want it.

    use crate::integrity::Integrity;
    use apeiron::map::hashtrinity::{Coord, CoordMap, Table, PHI};
    use rayon::prelude::*;

    /// The rolling-hash base: a large odd constant (odd ⇒ invertible mod 2⁶⁴, so the low bits carry
    /// information rather than collapsing to zero).
    ///
    /// **64 bits, not 128.** The context hash is the dominant term in both the count table's key and the
    /// reader's index, so its width sets the model's memory. At 61M distinct contexts the chance any two
    /// collide in 64 bits is `n²/2⁶⁵ ≈ 1e-4` — far below the noise floor of the counts themselves —
    /// while halving the flat key from 48 bytes to 24 and the lane index from 16 to 8.
    const B: u64 = 0x9E37_79B9_7F4A_7C15;

    /// The count store — apeiron's **Regen** face ([`CoordMap`]): an integer key regenerates from
    /// the slot address, so the table stores **no key array at all**, only the count. The previous
    /// `Table<(u64,u64,u32), i64>` used the `Stored` face and kept a padded 24-byte tuple per entry;
    /// that key array, not the counts, was the fold's memory.
    type Flat = CoordMap<u64, i64>;

    /// `packed(order, context) → the same context with its oldest token dropped`.
    ///
    /// This is what makes the Regen face possible. Kneser–Ney's continuation lane needs the order-`o-1`
    /// context of every order-`o` context; that used to be recovered arithmetically by carrying the
    /// context's *oldest token* inside the key (`h − oldest·B^(o-1)`), which cost key bits the hash
    /// needed. But the fold already computes it: the incremental loop builds `h_o = h_{o-1} + …`, so
    /// `h_{o-1}` is **literally the previous value of the loop** — free, no extra work, no re-hash. It
    /// is recorded here once per distinct `(order, context)` (not per `(order, context, token)`, so this
    /// table is strictly smaller than [`Flat`]) and read at freeze.
    type Link = CoordMap<u64, u64>;

    /// Bits of the packed key given to the context hash; the rest carry order and token so the key stays
    /// ONE integer (hence `CoordInv`, hence Regen). Truncating the rolling hash is exact — `2^45`
    /// divides `2^64`, so masking commutes with the wrapping add/mul the rolling hash uses. At 60M
    /// entries a 45-bit hash collides ~51 times total (`n²/2^46`): one entry in a million, below the
    /// counts' own noise.
    const HASH_BITS: u32 = 37;
    const HASH_MASK: u64 = (1u64 << HASH_BITS) - 1;
    /// Token field width — covers a full real LLM subword vocabulary. Widened again (13 → 19) for the
    /// real HF tool-calling corpora (glaive/hermes/ToolACE/MCP traces, ~138K real examples): a compact
    /// per-fold vocab remap kept 13 bits workable for one held-out toy example, but real corpus
    /// diversity blows past 8191 distinct tokens on its own, and remapping per-fold makes the label
    /// space closed to whatever got folded — the opposite of what a base+fold hybrid
    /// (`Sparse::densify`) needs for open-vocabulary content. 19, not 18: Gemma3's `VOCAB` constant
    /// (262144 = 2^18) is the base tokenizer size, but `Tokenizer::vocab_size()` measured 262146 —
    /// two extra added special tokens past the base vocab, found by a real panic at 18 bits
    /// ("vocab must fit TOK_BITS (262143 max)"), not assumed. 262146 needs 19 bits (524288 max). The
    /// six new bits come out of the hash (43 → 37), not out of `ORDER_BITS`: the module doc above
    /// promises order-400 contexts as a real capability (the fused vision+text case), and 7 bits (127
    /// max) would break that. Real collision count at this corpus's actual scale: see
    /// `link_conflicts()` after folding — measured, not estimated from the formula below.
    const TOK_BITS: u32 = 19;
    /// Order field width. **This must actually hold the order.** It previously did not: with
    /// `HASH_BITS+TOK_BITS = 58` a 7-bit order shifted left by 58 pushed its top bit off the end of the
    /// u64, so order 122 stored as 58 and EVERY order ≥ 64 aliased onto order−64. Across an order-122
    /// filtration that silently corrupted most of the table, and the corruption GROWS with data — which
    /// is why the model got worse from 5K to 100K when a count model must only improve. 7+10+47 = 64.
    /// 8 bits: the joint-stream form needs an order spanning the image-token prefix PLUS the text
    /// context (144 + 80 = 224 here), which 7 bits (127) could not hold. Taken from the hash: 8+19+37 =
    /// 64. `n²/2^(HASH_BITS+1)`: at 10M entries a 37-bit hash collides ~182 times total (was ~6 at 43
    /// bits) — a real, higher cost of the 19-bit token field, not free; re-measure with
    /// `link_conflicts()` at whatever scale a caller actually folds.
    const ORDER_BITS: u32 = 8;
    const _: () = assert!(ORDER_BITS + TOK_BITS + HASH_BITS == 64);

    /// Pack `(order, token, context hash)` into the single integer key the Regen face needs.
    #[inline]
    fn pack_key(order: u8, tok: u32, h: u64) -> u64 {
        debug_assert!(
            (order as u32) < (1 << ORDER_BITS),
            "order overflows its field"
        );
        debug_assert!(tok < (1 << TOK_BITS), "token overflows its field");
        ((order as u64) << (HASH_BITS + TOK_BITS)) | ((tok as u64) << HASH_BITS) | (h & HASH_MASK)
    }

    /// Invert [`pack_key`] — the reader needs the parts back to group contexts and list continuations.
    #[inline]
    fn unpack_key(k: u64) -> (u8, u32, u64) {
        (
            ((k >> (HASH_BITS + TOK_BITS)) & ((1 << ORDER_BITS) - 1)) as u8,
            ((k >> HASH_BITS) & ((1u64 << TOK_BITS) - 1)) as u32,
            k & HASH_MASK,
        )
    }

    /// The [`Link`] key: a context with no token field.
    #[inline]
    fn ctx_pack(order: u8, h: u64) -> u64 {
        pack_key(order, 0, h)
    }

    /// Round-to-nearest integer division, ties away from zero — `n/d` rounded rather than truncated,
    /// so e.g. `round_div(9, 10) == 1`, not `0` (see [`TokenCountLM::decay`]'s correctness note: plain
    /// truncation silently erases every `count == 1` entry under any `num < den`).
    #[inline]
    fn round_div(n: i64, d: i64) -> i64 {
        if d < 0 {
            return -round_div(n, -d);
        }
        if n >= 0 {
            (n * 2 + d) / (d * 2)
        } else {
            -((-n * 2 + d) / (d * 2))
        }
    }

    type Key = u64;

    /// One partition chunk's output: the count keys binned by count shard, and the `(context, prev)` link
    /// writes binned by link shard.
    type Bin = (Vec<Vec<Key>>, Vec<Vec<(u64, u64)>>);

    /// One context's `(token, count)` contribution, as it is written into a [`Lane`] while sorting.
    #[derive(Clone, Copy)]
    struct Tri {
        k: u64,
        t: u32,
        c: i32,
    }

    /// A frozen lane of per-context distributions in **CSR**: every context's `(token, count)` pairs sit
    /// contiguously in one `pairs` array and `idx` maps a context to its `(start, len)`. A `Vec` per
    /// context cost one heap allocation each plus doubling slack — measured at 402 B/entry against 22
    /// here.
    ///
    /// The index value packs `start` and `len` into ONE `u64` (`start << LEN_BITS | len`): `len` is at
    /// most the number of distinct tokens, which `TOK_BITS` bounds, so `len` needs 19 bits and `start`
    /// the other 45 — 3.5e13 pairs, against the 4.29e9 a `u32` offset allowed. The slot stays 16 bytes
    /// (key + value), exactly what `(u32, u32)` cost, so widening the offset is free in memory.
    #[derive(Clone)]
    struct Lane {
        idx: Table<u64, u64>,
        pairs: Vec<(u32, i32)>,
    }

    /// Bits of the packed CSR index value given to the run length.
    const LEN_BITS: u32 = TOK_BITS;

    /// Pack a CSR `(start, len)` into the index value; the caller has checked both fit.
    #[inline]
    fn pack_span(start: u64, len: u64) -> u64 {
        (start << LEN_BITS) | len
    }

    /// The inverse of [`pack_span`].
    #[inline]
    fn unpack_span(v: u64) -> (usize, usize) {
        (
            (v >> LEN_BITS) as usize,
            (v & ((1u64 << LEN_BITS) - 1)) as usize,
        )
    }

    impl Lane {
        /// Group `tris` by context and flatten into CSR. Sorting brings a context's tokens adjacent, so
        /// duplicate `(context, token)` contributions — which the continuation lane genuinely produces,
        /// since distinct longer contexts drop to the same shorter one — merge in the same linear pass
        /// that lays the array out.
        ///
        /// The duplicates are summed in `i64` and saturated to `i32` ONCE at the end: summing in `i32`
        /// wrapped (or panicked in debug) once enough already-saturated contributions met.
        fn build(mut tris: Vec<Tri>) -> Lane {
            tris.sort_unstable_by(|a, b| (a.k, a.t).cmp(&(b.k, b.t)));
            let mut pairs: Vec<(u32, i32)> = Vec::with_capacity(tris.len());
            let mut idx: Table<u64, u64> = Table::with_capacity(tris.len() / 2 + 1);
            let mut i = 0usize;
            while i < tris.len() {
                let k = tris[i].k;
                let start = pairs.len() as u64;
                let mut j = i;
                while j < tris.len() && tris[j].k == k {
                    let t = tris[j].t;
                    let mut c = 0i64;
                    while j < tris.len() && tris[j].k == k && tris[j].t == t {
                        c += i64::from(tris[j].c);
                        j += 1;
                    }
                    pairs.push((
                        t,
                        i32::try_from(c).unwrap_or(if c < 0 { i32::MIN } else { i32::MAX }),
                    ));
                }
                let len = pairs.len() as u64 - start;
                assert!(
                    start < (1u64 << (64 - LEN_BITS)) && len < (1u64 << LEN_BITS),
                    "CSR index overflow: more than 3.5e13 pairs or a context with 2^19 continuations"
                );
                idx.put(k, pack_span(start, len));
                i = j;
            }
            drop(tris);
            pairs.shrink_to_fit();
            Lane { idx, pairs }
        }

        #[inline]
        fn get(&self, k: u64) -> Option<&[(u32, i32)]> {
            self.idx.get(&k).map(|&v| {
                let (s, l) = unpack_span(v);
                &self.pairs[s..s + l]
            })
        }
    }

    /// The mixing constant that folds a context's order into its lane key — XOR with an order-dependent
    /// constant is bijective for a fixed order, so it adds no collisions within an order while letting
    /// the lane index key on a bare `u64`.
    const LANE_MIX: u64 = 0xBF58_476D_1CE4_E5B9;

    /// A context's lane key: the rolling hash with its order mixed in. The *raw* hash is what
    /// [`drop_oldest`]'s arithmetic needs, so the order is mixed in only at the point of indexing.
    #[inline]
    fn lane_key(o: u8, h: u64) -> u64 {
        (h & HASH_MASK) ^ (o as u64).wrapping_mul(LANE_MIX)
    }

    /// `h(ctx) = Σ ctx[j]·B^(o-1-j)` — the whole context, any length, as one 64-bit coordinate.
    #[inline]
    #[cfg(test)] // only the tests hash a whole context; the table keys use the rolling hash
    fn hash_ctx(ctx: &[u32]) -> u64 {
        ctx.iter()
            .fold(0u64, |h, &id| h.wrapping_mul(B).wrapping_add(id as u64))
    }

    /// How many disjoint key-space shards the count table is split into. More shards than cores gives
    /// the drain phase room to load-balance; the shards are disjoint, so this costs nothing but a
    /// pointer each.
    const NSHARDS: usize = 64;
    const SHARD_BITS: u32 = 6;

    /// Join `prev` into one link shard: `max`, returning 1 if it disagreed with the stored value.
    #[inline]
    fn join_link(tbl: &mut Link, key: u64, prev: u64) -> u64 {
        let mut clash = 0u64;
        tbl.insert_with(key, prev, |new, old| {
            clash = u64::from(new != old);
            new.max(old)
        });
        clash
    }

    /// Which shard owns a key — the top bits of the Fibonacci-spread coordinate, the same
    /// `home_balanced` spread `FreqMap::count_par` partitions on (a raw `coord()` is the identity for
    /// integers, so its top bits are zero and everything lands in one bucket; the `·PHI` fixes that).
    #[inline]
    fn shard_of(k: &Key) -> usize {
        (k.coord().wrapping_mul(PHI) >> (64 - SHARD_BITS)) as usize
    }

    /// The token-level fold-model — counts, exact merge/unfold, and a frozen reader.
    ///
    /// The counts live in [`NSHARDS`] **disjoint** sub-tables keyed by home bucket. A key belongs to
    /// exactly one shard, so shards can be written concurrently with no locks, no atomics, and — unlike
    /// a shard-the-data-then-merge scheme — no merge pass at all: the union of the shards *is* the
    /// sequential fold, entry for entry. This is `FreqMap::count_par`'s own partition strategy
    /// (`RadixDescent.home_balanced`, `SharedFold.interleave_exact`: independent per-bucket folds, any
    /// schedule, exact) applied to a stream instead of a materialized key array, since the key array
    /// here would be billions of entries.
    pub struct TokenCountLM {
        shards: Vec<Flat>,
        /// Whether the range fold skips orders whose shorter context is unattested
        /// ([`fold_ranges_par_escalating`](TokenCountLM::fold_ranges_par_escalating)).
        escalate: bool,
        /// `(order, context) → continuation context`, captured free during the fold.
        ///
        /// **This is model state, not a fold-time scratchpad.** It is the only record of which
        /// order-`o-1` context an order-`o` context backs off to, and [`reader`](Self::reader)'s
        /// entire continuation lane — every read below the top order — is built out of it. It is not
        /// derivable from [`shards`](Self::shards): the counts store the context only as a truncated
        /// hash, and no arithmetic recovers `h − oldest·B^(o-1)` without the oldest token, which the
        /// key deliberately no longer carries (see [`Link`]). So `merge` must union it, exactly as it
        /// fuses the counts — a model is the PAIR, and the monoid is `(+, ∪)`.
        link: Vec<Link>,
        /// How many times two writes claimed **different** continuations for the same
        /// `(order, context)` key — see [`link_join`](Self::link_join). Ambiguity, counted rather
        /// than hidden.
        link_conflicts: u64,
        /// Wall-clock seconds per fold phase, accumulated across calls ([`fold_phases`](Self::fold_phases)).
        /// Timing only: nothing reads it back into the fold, so it cannot change a count.
        phases: FoldPhases,
        order: usize,
        vocab: usize,
    }

    /// Where the wall-clock seconds of a fold went, phase by phase (see [`TokenCountLM::fold_phases`]).
    ///
    /// Each field is a sum of `Instant` deltas taken once per batch (a few per ~2M keys), never per byte or
    /// per key, so the timing itself is far below the noise of the fold (measured in docs/SERIAL-PART.md).
    /// The phases are disjoint and run back to back on the calling thread, so for a stream fold
    /// `read + partition + accumulate + link + free` accounts for the fold's wall time up to the loop glue
    /// between them.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct FoldPhases {
        /// `fold_stream` only: `Read::read` into the chunk buffer (the I/O, on the calling thread).
        pub read: f64,
        /// Partition: every position's keys are generated into per-chunk, per-shard bins (parallel).
        pub partition: f64,
        /// Accumulate: the parallel drain of the count bins into the shards.
        pub accumulate: f64,
        /// Link join: the parallel drain of the `(order, context) -> continuation` bins into the link.
        pub link: f64,
        /// Freeing the bins after a batch (on the calling thread, after the drain).
        pub free: f64,
        /// [`TokenCountLM::merge`] / [`merge_any_order`](TokenCountLM::merge_any_order) (zero on a plain fold).
        pub merge: f64,
        /// Batches drained (one partition/accumulate/link/free round each).
        pub batches: u64,
    }

    impl TokenCountLM {
        /// A new model with an explicit token vocabulary. `order` is unbounded — the context is a
        /// rolling hash, not a packed integer (see the module docs).
        pub fn new(order: usize, vocab: usize) -> Self {
            assert!(order >= 1, "order must be >= 1");
            assert!(
                order < (1 << ORDER_BITS),
                "order must fit ORDER_BITS ({} max)",
                (1 << ORDER_BITS) - 1
            );
            assert!(
                vocab > 0 && vocab < (1 << TOK_BITS),
                "vocab must fit TOK_BITS ({} max)",
                (1 << TOK_BITS) - 1
            );
            TokenCountLM {
                shards: (0..NSHARDS).map(|_| Table::coordinate()).collect(),
                escalate: false,
                link: (0..NSHARDS).map(|_| Table::coordinate()).collect(),
                link_conflicts: 0,
                phases: FoldPhases::default(),
                order,
                vocab,
            }
        }

        /// Pre-sized for a corpus with `tokens` observations.
        pub fn with_capacity(order: usize, vocab: usize, tokens: usize) -> Self {
            assert!(order >= 1, "order must be >= 1");
            assert!(
                order < (1 << ORDER_BITS),
                "order must fit ORDER_BITS ({} max)",
                (1 << ORDER_BITS) - 1
            );
            assert!(
                vocab > 0 && vocab < (1 << TOK_BITS),
                "vocab must fit TOK_BITS ({} max)",
                (1 << TOK_BITS) - 1
            );
            TokenCountLM {
                shards: (0..NSHARDS)
                    .map(|_| Table::coordinate_with_capacity(tokens / NSHARDS + 1))
                    .collect(),
                link: (0..NSHARDS)
                    .map(|_| Table::coordinate_with_capacity(tokens / NSHARDS + 1))
                    .collect(),
                link_conflicts: 0,
                phases: FoldPhases::default(),
                escalate: false,
                order,
                vocab,
            }
        }

        /// This model's context order.
        pub fn order(&self) -> usize {
            self.order
        }

        /// **Record `(order, context) → continuation context`, joining rather than overwriting.**
        ///
        /// A link is a deterministic function of the context, so repeated writes for a recurring
        /// context normally carry the same value and the join is a no-op. They can disagree only when
        /// two *distinct* contexts of the same order collide in the truncated hash — the same event
        /// that already merges their counts (see [`HASH_BITS`]), so it is the model's documented
        /// noise floor, not a new failure mode.
        ///
        /// `put` resolved that collision by last-write-wins, which made the stored link depend on
        /// fold order, on the shard schedule, and — in
        /// [`fold_batch_par`](Self::fold_batch_par), whose chunking is `current_num_threads()` — on
        /// the machine's core count. `max` is commutative, associative and idempotent, so the link is
        /// a **join-semilattice**: every schedule and every merge order lands on the same value, and
        /// `fold(A) ⊕ fold(B) == fold(A∪B)` holds in the read unconditionally rather than "absent a
        /// collision". The cost is nil — `insert_with` is the same single probe `put` already was.
        ///
        /// A disagreement is still genuine ambiguity: neither continuation is the right one for a key
        /// that now stands for two contexts. So it is **counted**
        /// ([`link_conflicts`](Self::link_conflicts)) and reportable, not silently resolved.
        #[inline]
        fn link_join(&mut self, key: u64, prev: u64) {
            self.link_conflicts += join_link(&mut self.link[shard_of(&key)], key, prev);
        }

        /// How many times a write claimed a **different** continuation for an already-linked
        /// `(order, context)` — i.e. how often a truncated-hash collision made the backoff target
        /// genuinely ambiguous.
        ///
        /// Zero on every well-sized model. A nonzero value means [`HASH_BITS`] is saturated for this
        /// corpus and the read is approximate on those keys no matter how the merge resolves them —
        /// which is the honest report, since neither continuation is more correct than the other.
        ///
        /// It counts **events, not distinct keys**, and it is monotone: merging the same model twice
        /// adds its history twice. Read it as "was there ever ambiguity", not as a cardinality.
        pub fn link_conflicts(&self) -> u64 {
            self.link_conflicts
        }

        /// Wall-clock seconds per fold phase, summed over every parallel fold and merge this model has
        /// done ([`FoldPhases`]). Observation only: it is not part of the model, [`signature`](Self::signature)
        /// and the reader never see it, and it is not carried by [`merge`](Self::merge) or the `.seed`.
        pub fn fold_phases(&self) -> FoldPhases {
            self.phases
        }

        /// Serialize the trained counts to a `.seed`. Layout: `HTCLM03` magic + order(u8) +
        /// vocab(u32) + link_conflicts(u64) + shard-entry count + `(key:u64, count:i64)` entries +
        /// link-entry count + `(ctx:u64, prev:u64)` entries + an FNV-1a 64 trailer of every preceding byte
        /// ([`crate::integrity`]; `HTCLM02`, the same layout without the trailer, still loads, as
        /// [`Integrity::Unchecked`]) — **raw, not run through
        /// [`wirefold::codec`]** (unlike [`CountLM::save`]'s `.seed`, which is the same collapse
        /// over its byte-level counts). Measured, not assumed: `codec::compress` on this module's
        /// packed keys ran at 0.1 MB/s with a 1.00x ratio (`wirefold/examples/codec_bench.rs` on a
        /// 5 MB high-entropy sample) — it's a context-mixing coder built for redundant byte/text
        /// streams, and this module's keys are rolling-hash outputs, which are supposed to look random
        /// by construction. Feeding it that data pays the coder's full modeling cost for zero
        /// compression — the real cause of a save that never finished on the full 78.4M-token corpus.
        pub fn save(&self, path: &str) -> std::io::Result<()> {
            std::fs::write(path, self.seed_bytes())
        }

        /// The `.seed` bytes — exactly what [`Self::save`] writes, built in memory. Split out so a
        /// caller holding the model in a content-addressed store (e.g. `bedrock::sangdb`/lorelake) has
        /// the bytes with no path to give, the same reason [`CountLM::seed_bytes`] is split out.
        pub fn seed_bytes(&self) -> Vec<u8> {
            // Two passes (count, then write straight into `payload`), not a collected
            // `Vec<(u64,i64)>` in between: at real corpus scale (tens of millions of shard entries)
            // that intermediate tuple vec is another ~16 bytes/entry on top of the payload it's about
            // to become, and on top of the live table it was read from — measured cause of a real OOM
            // mid-save on the full HF tool-calling corpus (78.4M tokens). The count pass is O(n) with
            // no allocation; only the final byte payload (and the source table) are ever resident.
            let t_count = std::time::Instant::now();
            let n_shard: u64 = self
                .shards
                .iter()
                .flat_map(|s| s.iter())
                .filter(|&(_, &c)| c != 0)
                .count() as u64;
            let n_link: u64 = self.link.iter().map(|l| l.len() as u64).sum::<u64>();
            eprintln!(
                "  [seed_bytes] counted n_shard={n_shard} n_link={n_link} in {:.3}s",
                t_count.elapsed().as_secs_f64()
            );

            let t_write = std::time::Instant::now();
            let mut payload =
                Vec::with_capacity(28 + (n_shard as usize) * 16 + (n_link as usize) * 16);
            payload.extend_from_slice(b"HTCLM03");
            payload.push(self.order as u8);
            payload.extend_from_slice(&(self.vocab as u32).to_le_bytes());
            payload.extend_from_slice(&self.link_conflicts.to_le_bytes());

            payload.extend_from_slice(&n_shard.to_le_bytes());
            for s in &self.shards {
                for (k, &c) in s.iter() {
                    if c == 0 {
                        continue;
                    }
                    payload.extend_from_slice(&k.to_le_bytes());
                    payload.extend_from_slice(&c.to_le_bytes());
                }
            }

            payload.extend_from_slice(&n_link.to_le_bytes());
            for (k, &v) in self.link.iter().flat_map(|l| l.iter()) {
                payload.extend_from_slice(&k.to_le_bytes());
                payload.extend_from_slice(&v.to_le_bytes());
            }
            crate::integrity::seal(&mut payload);
            eprintln!(
                "  [seed_bytes] wrote {} bytes in {:.3}s",
                payload.len(),
                t_write.elapsed().as_secs_f64()
            );

            payload
        }

        /// Load a `.seed` written by [`Self::save`] (replay the counts).
        pub fn load(path: &str) -> std::io::Result<TokenCountLM> {
            TokenCountLM::from_seed_bytes(&std::fs::read(path)?)
        }

        /// [`Self::load`] that also reports whether the bytes were verified against the trailer
        /// ([`Integrity::Verified`], `HTCLM03`) or came from an old trailer-less file
        /// ([`Integrity::Unchecked`], `HTCLM02`).
        pub fn load_checked(path: &str) -> std::io::Result<(TokenCountLM, Integrity)> {
            TokenCountLM::from_seed_bytes_checked(&std::fs::read(path)?)
        }

        /// The inverse of [`Self::seed_bytes`] — parse a `.seed` already in memory. Peer of
        /// `seed_bytes`, same reason `CountLM::from_seed_bytes` is split from `load`.
        pub fn from_seed_bytes(bytes: &[u8]) -> std::io::Result<TokenCountLM> {
            TokenCountLM::from_seed_bytes_checked(bytes).map(|(lm, _)| lm)
        }

        /// [`Self::from_seed_bytes`] plus the [`Integrity`] verdict. Never panics and never allocates more
        /// than the input backs: a new `HTCLM03` seed has its trailer checked before any header word is
        /// trusted, and in either version every count and the vocab and order fields are validated
        /// against the bytes present (checked arithmetic) before a table is sized from them.
        pub fn from_seed_bytes_checked(bytes: &[u8]) -> std::io::Result<(TokenCountLM, Integrity)> {
            use crate::integrity::{invalid, unseal};
            let (body, how) = if bytes.starts_with(b"HTCLM03") {
                (
                    unseal(bytes, "HTCLM03 .seed").map_err(invalid)?,
                    Integrity::Verified,
                )
            } else if bytes.starts_with(b"HTCLM02") {
                (bytes, Integrity::Unchecked)
            } else {
                return Err(invalid(
                    "bad magic (not an HTCLM02/HTCLM03 .seed)".to_string(),
                ));
            };
            Ok((TokenCountLM::parse_seed(body).map_err(invalid)?, how))
        }

        /// Parse the (already checksum-verified, or old) `.seed` body: header, `n_shard` 16-byte shard
        /// entries, `n_link` 16-byte link entries, and nothing after.
        fn parse_seed(payload: &[u8]) -> Result<TokenCountLM, String> {
            use crate::integrity::{span, Rd};
            let mut r = Rd::new(payload);
            r.skip(7, "magic")?;
            let order = r.u8("order")? as usize;
            let vocab = r.u32("vocab")? as usize;
            if order == 0 {
                return Err("order must be >= 1".into());
            }
            if vocab == 0 || vocab >= (1 << TOK_BITS) {
                return Err(format!("vocab {vocab} outside 1..{}", 1u32 << TOK_BITS));
            }
            let link_conflicts = r.u64("link_conflicts")?;
            let n_shard = r.u64("shard entry count")?;
            // the shard entries and the link-count word that follows them must fit in what is left
            let shard_bytes = span(n_shard, 16, "shard entry count")?;
            if shard_bytes
                .checked_add(8)
                .is_none_or(|need| need > r.remaining())
            {
                return Err(format!(
                    "shard entry count {n_shard} x 16 bytes does not fit the {} bytes present",
                    r.remaining()
                ));
            }
            let n_shard = n_shard as usize;
            let mut lm = TokenCountLM::with_capacity(order, vocab, n_shard);
            // Parse sequentially (cheap: fixed 16 bytes/entry, no hashing), but insert in parallel —
            // the same bin-by-shard-then-drain-per-shard split `drain_ranges` already uses for the
            // fold itself. A plain `for` loop calling `lm.shards[sh].add(...)` one entry at a time,
            // one core, was measured stuck past 30 minutes (never returned) replaying the real
            // 78.4M-token corpus's ~403M shard entries — the fold that WROTE them took 28 minutes on
            // 8 cores; replaying them on 1 core was heading for multiples of that.
            let t_parse = std::time::Instant::now();
            let mut entries: Vec<(u64, i64)> = Vec::with_capacity(n_shard);
            for _ in 0..n_shard {
                let k = r.u64("shard key")?;
                let c = r.u64("shard count")? as i64;
                entries.push((k, c));
            }
            eprintln!(
                "  [load] parsed {n_shard} shard entries in {:.3}s",
                t_parse.elapsed().as_secs_f64()
            );
            let t_bin = std::time::Instant::now();
            let mut bins: Vec<Vec<(u64, i64)>> = vec![Vec::new(); NSHARDS];
            for (k, c) in entries {
                bins[shard_of(&k)].push((k, c));
            }
            eprintln!("  [load] binned in {:.3}s", t_bin.elapsed().as_secs_f64());
            let t_insert = std::time::Instant::now();
            lm.shards
                .par_iter_mut()
                .zip(bins.into_par_iter())
                .for_each(|(tbl, bin)| {
                    for (k, c) in bin {
                        tbl.add(k, c);
                    }
                });
            eprintln!(
                "  [load] shard insert (parallel) in {:.3}s",
                t_insert.elapsed().as_secs_f64()
            );

            let n_link = r.u64("link entry count")?;
            if span(n_link, 16, "link entry count")? != r.remaining() {
                return Err(format!(
                    "link entry count {n_link} x 16 bytes does not match the {} bytes present",
                    r.remaining()
                ));
            }
            let n_link = n_link as usize;
            let t_link = std::time::Instant::now();
            for _ in 0..n_link {
                let k = r.u64("link context")?;
                let v = r.u64("link continuation")?;
                lm.link_join(k, v);
            }
            eprintln!(
                "  [load] {n_link} link entries (sequential) in {:.3}s",
                t_link.elapsed().as_secs_f64()
            );
            // `link_join` may have counted fresh conflicts on replay (two link entries disagreeing);
            // the saved total already includes whatever conflicts happened during the original fold,
            // so trust the saved figure — it is the real history, replay is just reconstruction.
            lm.link_conflicts = link_conflicts;
            Ok(lm)
        }

        /// **The exactness signature [`signature`](Self::signature) structurally cannot provide.**
        ///
        /// `signature()` sees only counts, and filters `c != 0` on top of that, so it is blind to
        /// both residue and the link — a merged model with every link dropped reported an *identical*
        /// signature while reading 2.9e-1 away in `dist` and +427% in bits/token. This digests the
        /// other half of the model state: `(entries, order-independent hash of the entries)`.
        /// Order-independent because the fold and the merge may visit keys in any order, so a
        /// schedule-sensitive digest would report differences that are not there.
        pub fn link_signature(&self) -> (usize, u64) {
            let mut acc = 0u64;
            for (k, &v) in self.link.iter().flat_map(|l| l.iter()) {
                acc = acc.wrapping_add(k.wrapping_mul(PHI) ^ v.wrapping_mul(B));
            }
            (self.link.iter().map(|l| l.len()).sum(), acc)
        }

        /// Train — count the suffix→token tallies over `tokens`, orders 1..=order, one pass.
        pub fn fold(&mut self, tokens: &[u32]) {
            self.fold_range(tokens, 0, tokens.len());
        }

        /// Fold only positions `[start,end)` (context still reaches into the full buffer).
        ///
        /// The per-position inner loop extends one hash across the orders rather than re-hashing each
        /// context from scratch: `O(order)` per position, not `O(order²)`.
        pub fn fold_range(&mut self, tokens: &[u32], start: usize, end: usize) {
            let k = self.order;
            for i in start.max(1)..end {
                let label = tokens[i];
                let (mut h, mut bp) = (0u64, 1u64);
                for o in 1..=k.min(i) {
                    let prev = h; // h_{o-1} — the continuation context, free from the previous step
                    h = h.wrapping_add((tokens[i - o] as u64).wrapping_mul(bp));
                    let key = pack_key(o as u8, label, h);
                    self.shards[shard_of(&key)].add(key, 1);
                    self.link_join(ctx_pack(o as u8, h), prev & HASH_MASK);
                    bp = bp.wrapping_mul(B);
                }
            }
        }

        /// **The parallel fold** — batch many streams' label positions across all cores, exactly.
        ///
        /// Two phases, mirroring `FreqMap::count_par`:
        ///
        /// 1. **Partition** (parallel over the batch): every position's `order` keys are computed once
        ///    and dropped into a per-chunk, per-shard bin. Key generation is a few wrapping multiplies;
        ///    no table is touched, so chunks are perfectly independent.
        /// 2. **Drain** (parallel over shards): shard `s` absorbs bin `s` from every chunk. Shards own
        ///    disjoint key ranges, so this is `&mut` per shard with no contention — and no merge, since
        ///    nothing landed in the wrong place to begin with.
        ///
        /// The result is bit-identical to calling [`fold_range`](Self::fold_range) on each position in
        /// sequence: the counts are a commutative monoid, so schedule cannot change the total
        /// (`Web.preduce_schedule_free`). Each `item` is `(stream, positions to fold)`.
        pub fn fold_batch_par(&mut self, items: &[(&[u32], &[usize])]) {
            // The partition phase materializes keys, so it is split into sub-batches under a fixed key
            // budget: a caller passing a big chunk must not be able to turn phase 1 into the memory
            // high-water mark (4096 lines × 80 windows × order 110 is 36M keys — a gigabyte of bins to
            // save a few seconds of fold).
            const KEY_BUDGET: usize = 8_000_000;
            let order = self.order;
            let per_item = |it: &(&[u32], &[usize])| it.1.len() * order;
            let mut start = 0usize;
            while start < items.len() {
                let (mut end, mut acc) = (start, 0usize);
                while end < items.len()
                    && (end == start || acc + per_item(&items[end]) <= KEY_BUDGET)
                {
                    acc += per_item(&items[end]);
                    end += 1;
                }
                self.fold_batch_par_inner(&items[start..end]);
                start = end;
            }
        }

        /// One bounded sub-batch of [`fold_batch_par`]: partition into per-shard bins, then drain the
        /// shards concurrently.
        fn fold_batch_par_inner(&mut self, items: &[(&[u32], &[usize])]) {
            let k = self.order;
            let chunk = items
                .len()
                .div_ceil(rayon::current_num_threads().max(1))
                .max(1);
            let t_part = std::time::Instant::now();
            let bins: Vec<Bin> = items
                .par_chunks(chunk)
                .map(|c| {
                    let mut bin: Bin = (vec![Vec::new(); NSHARDS], vec![Vec::new(); NSHARDS]);
                    for (tokens, positions) in c {
                        for &i in *positions {
                            if i == 0 || i >= tokens.len() {
                                continue;
                            }
                            let label = tokens[i];
                            let (mut h, mut bp) = (0u64, 1u64);
                            for o in 1..=k.min(i) {
                                let prev = h;
                                h = h.wrapping_add((tokens[i - o] as u64).wrapping_mul(bp));
                                let key = pack_key(o as u8, label, h);
                                let ck = ctx_pack(o as u8, h);
                                bin.0[shard_of(&key)].push(key);
                                bin.1[shard_of(&ck)].push((ck, prev & HASH_MASK));
                                bp = bp.wrapping_mul(B);
                            }
                        }
                    }
                    bin
                })
                .collect();
            self.phases.partition += t_part.elapsed().as_secs_f64();
            self.apply_bins(&bins);
            let t_free = std::time::Instant::now();
            drop(bins);
            self.phases.free += t_free.elapsed().as_secs_f64();
            self.phases.batches += 1;
        }

        /// **Fold byte ranges of a stream — no caller-side materialization.**
        ///
        /// [`fold_batch_par`](Self::fold_batch_par) takes `(&[u32], &[usize])`, so a caller folding a
        /// whole corpus must build a position list naming *every* position — 8 bytes per position on top
        /// of the 4-byte tokens. On a 2.5 GB corpus that is 30 GB of intermediate to fold 2.5 GB, which
        /// is exactly the materialization `foldKey_fuses_decode` forbids (fold the contribution over the
        /// STORED representation; the decode never materializes).
        ///
        /// A range is two integers. Same two-phase partition/drain, same disjoint shards, same
        /// bit-identical result — the caller just stops naming every position.
        pub fn fold_ranges_par(&mut self, tokens: &[u32], ranges: &[(usize, usize)]) {
            self.fold_ranges_par_t(tokens, ranges);
        }

        /// [`fold_ranges_par`](Self::fold_ranges_par) over a **byte** corpus (`vocab >= 256`): the training
        /// text stays one byte per byte instead of four. The keys are computed from the byte widened to
        /// `u32`, so the model is bit-for-bit the one `fold_ranges_par` builds from the same bytes as `u32`
        /// (`signature`, `link_signature` and every read agree; see the `byte_fold_*` tests).
        pub fn fold_ranges_par_bytes(&mut self, bytes: &[u8], ranges: &[(usize, usize)]) {
            assert!(self.vocab >= 256, "a byte corpus needs vocab >= 256");
            self.fold_ranges_par_t(bytes, ranges);
        }

        /// **Stream a byte source into the model** in `chunk_bytes`-sized pieces, never holding more than
        /// one chunk (plus an `order`-byte overlap) in memory — the corpus can be a file far larger than
        /// RAM. Exactly equivalent to folding the concatenated stream in one call: each chunk carries the
        /// previous `order` bytes as context, so a position near a chunk boundary sees the same context
        /// it would in the whole buffer, and no position is folded twice.
        ///
        /// `prefix` is the (at most `order`) bytes that immediately precede the stream in the full
        /// corpus, so a shard that starts mid-corpus folds the same contributions it would inside the
        /// whole fold; pass `&[]` when the stream starts at the corpus start (position 0 has no
        /// context and is skipped, as in [`fold_range`](Self::fold_range)). At most `limit` bytes are
        /// read. Returns the number of bytes folded from the stream.
        pub fn fold_stream<R: std::io::Read>(
            &mut self,
            src: &mut R,
            prefix: &[u8],
            limit: u64,
            chunk_bytes: usize,
        ) -> std::io::Result<u64> {
            assert!(self.vocab >= 256, "a byte corpus needs vocab >= 256");
            let k = self.order;
            assert!(prefix.len() <= k, "prefix longer than the model order");
            let chunk_bytes = chunk_bytes.max(1);
            let mut buf: Vec<u8> = Vec::with_capacity(k + chunk_bytes);
            buf.extend_from_slice(prefix);
            let mut carry = prefix.len();
            let mut total = 0u64;
            while total < limit {
                let want = (limit - total).min(chunk_bytes as u64) as usize;
                let t_read = std::time::Instant::now();
                buf.resize(carry + want, 0);
                let mut got = 0usize;
                while got < want {
                    let n = src.read(&mut buf[carry + got..carry + want])?;
                    if n == 0 {
                        break;
                    }
                    got += n;
                }
                buf.truncate(carry + got);
                self.phases.read += t_read.elapsed().as_secs_f64();
                if got == 0 {
                    break;
                }
                self.fold_ranges_par_t(&buf, &[(carry, buf.len())]);
                total += got as u64;
                // Keep the last `order` bytes (all of them while fewer have been seen) as the next context.
                let keep = buf.len().min(k);
                let from = buf.len() - keep;
                buf.copy_within(from.., 0);
                buf.truncate(keep);
                carry = keep;
            }
            Ok(total)
        }

        fn fold_ranges_par_t<T: Copy + Send + Sync + Into<u32>>(
            &mut self,
            tokens: &[T],
            ranges: &[(usize, usize)],
        ) {
            // 2M keys, not the 8M the other partitioned folds use: the partition bins are the fold's transient
            // high-water mark (24 B/key before slack), and they dominated peak RSS — measured on enwik8 at
            // 10M bytes: 903 MB -> 502 MB at order 6 and 1256 MB -> 735 MB at order 8 with no change in the
            // model (docs/SCALING-LIMITS.md). The budget changes batching only, never the counts.
            const KEY_BUDGET: usize = 2_000_000;
            let k = self.order;
            // Cap one queue entry at 1/threads of the budget: the partition phase parallelises over queue
            // entries, so a single entry filling the whole budget left it on ONE core while only the
            // drain ran in parallel. Exactness is untouched (counts commute; every key still sees its
            // joins in position order).
            let piece = (KEY_BUDGET / k.max(1) / rayon::current_num_threads().max(1)).max(1);
            let mut queue: Vec<(usize, usize)> = Vec::new();
            let mut acc = 0usize;
            for &(a, b) in ranges {
                let mut lo = a;
                while lo < b {
                    let span = ((KEY_BUDGET - acc) / k.max(1)).min(b - lo).min(piece);
                    let span = if span == 0 {
                        // The budget has less than one position left. Closing the batch here (rather than
                        // pushing one budget-sized entry behind the `piece`-sized ones) keeps every entry
                        // the same size: the odd large one ran on a single core while the rest waited
                        // (docs/SERIAL-PART.md). Batching only; position order, so the joins, is unchanged.
                        if !queue.is_empty() {
                            self.drain_ranges(tokens, &queue);
                            queue.clear();
                            acc = 0;
                            continue;
                        }
                        (KEY_BUDGET / k.max(1)).min(b - lo).max(1)
                    } else {
                        span
                    };
                    queue.push((lo, lo + span));
                    acc += span * k;
                    lo += span;
                    if acc >= KEY_BUDGET {
                        self.drain_ranges(tokens, &queue);
                        queue.clear();
                        acc = 0;
                    }
                }
            }
            if !queue.is_empty() {
                self.drain_ranges(tokens, &queue);
            }
        }

        /// **The escalating range fold** — partition/drain that never writes an order whose shorter
        /// context is unattested.
        ///
        /// [`fold_labeled_escalating`](Self::fold_labeled_escalating) reads the shard to decide whether
        /// to extend, which looks incompatible with partition/drain: the bins are built before any table
        /// write, so a key generated in phase 1 cannot see phase 2's effects.
        ///
        /// It is only incompatible if phase 1 writes — and it does not. Phase 1 builds bins and mutates
        /// nothing, so it can hold an **immutable** borrow of the shards and probe them at will. The
        /// escalation test then reads the table as it stood at the last batch boundary.
        ///
        /// That is not bit-identical to the sequential escalating fold, which sees within-batch updates,
        /// and the difference is named rather than hidden: a context first attested *inside* the current
        /// batch does not escalate until the next one. It is conservative in the safe direction (it
        /// writes strictly fewer long-order entries, never wrong counts — every count written is exact),
        /// the staleness window is one `KEY_BUDGET` batch, and at batch size 1 it is exactly the
        /// sequential rule.
        ///
        /// **Measured, and it does not pay on text — off by default.** English Wikipedia, 256 MB,
        /// order 5, 8 cores: all-orders 53.7 s / 24 M keys/s; escalating 135.3 s / 9 M keys/s (**0.40x**),
        /// writes cut only to 98.0% of all-orders, distinct to 73.5%. The escalation key is
        /// `(order, label, ctx)`, not context alone, and in natural language those keys **recur** — the
        /// probe answers "attested" 98% of the time, so almost no ladder step is cut, while every probe
        /// costs a random table read exactly as expensive as the insert it hoped to avoid. The 85%
        /// singleton figure above is 48-site WIND Toolkit data; text at order 5 is 49% singletons, and
        /// those are not the ones escalation can see coming. Use [`prune`](Self::prune) instead: 0.70 s
        /// to remove all 8.7 M of them, paying peak memory rather than time.
        pub fn fold_ranges_par_escalating(&mut self, tokens: &[u32], ranges: &[(usize, usize)]) {
            self.escalate = true;
            self.fold_ranges_par(tokens, ranges);
            self.escalate = false;
        }

        /// Phase 2 of every partitioned fold: drain the per-chunk bins into the shards and the link
        /// shards, both in parallel. Count shards and link shards are each disjoint by key, and a link
        /// shard visits the chunks in the same order the old serial loop did, so every key sees the same
        /// sequence of joins — the table AND the conflict count are what the serial drain produced.
        fn apply_bins(&mut self, bins: &[Bin]) {
            let t_acc = std::time::Instant::now();
            self.shards.par_iter_mut().enumerate().for_each(|(s, tbl)| {
                for c in bins {
                    for &key in &c.0[s] {
                        tbl.add(key, 1);
                    }
                }
            });
            self.phases.accumulate += t_acc.elapsed().as_secs_f64();
            let t_link = std::time::Instant::now();
            let clashes: u64 = self
                .link
                .par_iter_mut()
                .enumerate()
                .map(|(s, tbl)| {
                    let mut clash = 0u64;
                    for c in bins {
                        for &(ck, prev) in &c.1[s] {
                            clash += join_link(tbl, ck, prev);
                        }
                    }
                    clash
                })
                .sum();
            self.phases.link += t_link.elapsed().as_secs_f64();
            self.link_conflicts += clashes;
        }

        /// One bounded sub-batch of [`fold_ranges_par`]: partition into per-shard bins, drain the shards
        /// concurrently. Mirrors [`fold_batch_par_inner`](Self::fold_batch_par_inner) over ranges.
        /// Generic over the token width (`u8` bytes or `u32` ids): the key arithmetic widens each token
        /// to `u32` first, so the result is identical for the same token values.
        fn drain_ranges<T: Copy + Send + Sync + Into<u32>>(
            &mut self,
            tokens: &[T],
            ranges: &[(usize, usize)],
        ) {
            let k = self.order;
            let chunk = ranges
                .len()
                .div_ceil(rayon::current_num_threads().max(1))
                .max(1);
            // Phase 1 mutates nothing, so the shards can be probed read-only here — that is what makes
            // the escalation test compatible with deferred writes.
            let shards = &self.shards;
            let esc = self.escalate;
            let t_part = std::time::Instant::now();
            let bins: Vec<Bin> = ranges
                .par_chunks(chunk)
                .map(|c| {
                    let mut bin: Bin = (vec![Vec::new(); NSHARDS], vec![Vec::new(); NSHARDS]);
                    for &(lo, hi) in c {
                        for i in lo.max(1)..hi.min(tokens.len()) {
                            let label: u32 = tokens[i].into();
                            let (mut h, mut bp) = (0u64, 1u64);
                            for o in 1..=k.min(i) {
                                let prev = h;
                                let tok: u32 = tokens[i - o].into();
                                h = h.wrapping_add((tok as u64).wrapping_mul(bp));
                                let key = pack_key(o as u8, label, h);
                                let sh = shard_of(&key);
                                let ck = ctx_pack(o as u8, h);
                                bin.0[sh].push(key);
                                bin.1[shard_of(&ck)].push((ck, prev & HASH_MASK));
                                // This order is unattested as of the last batch boundary, so every
                                // longer one is too — do not generate them.
                                if esc && shards[sh].get(&key).is_none() {
                                    break;
                                }
                                bp = bp.wrapping_mul(B);
                            }
                        }
                    }
                    bin
                })
                .collect();
            self.phases.partition += t_part.elapsed().as_secs_f64();
            self.apply_bins(&bins);
            let t_free = std::time::Instant::now();
            drop(bins);
            self.phases.free += t_free.elapsed().as_secs_f64();
            self.phases.batches += 1;
        }

        /// **Fold one `(context, label)` observation with an explicit weight.**
        ///
        /// [`fold_range`](Self::fold_range) folds a label that is already sitting in the stream, with
        /// weight 1 — which presumes the alignment between label and evidence is *known*. For an
        /// unaligned pair (a line image and its transcript, with no per-window ground truth) it is not,
        /// and CTC's `γ̂` gives the posterior over alignments instead of a guess. Counts are `i64`, so a
        /// fractional posterior folds directly as a scaled weight: the monoid does not care whether an
        /// observation counted once or `w` times, which is what lets soft alignment be *the same fold*
        /// rather than a different training mode.
        pub fn fold_labeled(&mut self, ctx: &[u32], label: u32, w: i64) {
            let k = self.order.min(ctx.len());
            let (mut h, mut bp) = (0u64, 1u64);
            for o in 1..=k {
                let prev = h;
                h = h.wrapping_add((ctx[ctx.len() - o] as u64).wrapping_mul(bp));
                let key = pack_key(o as u8, label, h);
                self.shards[shard_of(&key)].add(key, w);
                self.link_join(ctx_pack(o as u8, h), prev & HASH_MASK);
                bp = bp.wrapping_mul(B);
            }
        }

        /// **Escalating fold** — extend a context by one order only when the table already attests the
        /// shorter one.
        ///
        /// [`fold_labeled`](Self::fold_labeled) writes every order `1..=k` for every observation, which
        /// is correct and, on a large corpus, overwhelmingly wasteful. An order-`o+1` context contains
        /// the order-`o` context as a suffix, so if the shorter context has never been seen the longer
        /// one has not either — and writing it creates an entry that can only ever be matched if that
        /// exact long context recurs. Measured on a 48-site WIND Toolkit fold: 120M entries written,
        /// ~85% of them singletons pruned straight back out, 3.5 GB peak resident to build a 3.7 MB
        /// model.
        ///
        /// This variant stops at the first order whose entry did not already exist. Order 1 is always
        /// written, so nothing is lost that the Kneser–Ney backoff would have relied on; a context
        /// simply grows one order each time it recurs, and the table's own counts decide when to
        /// extend. Memory then tracks *recurring structure* rather than raw position count.
        ///
        /// The trade is explicit: this is **not** the same model as [`fold_labeled`](Self::fold_labeled).
        /// A long context needs `order` occurrences to reach full depth instead of one, so early
        /// observations are represented more shallowly. On a corpus large enough for high orders to
        /// matter, the contexts that matter are exactly the ones that recur.
        pub fn fold_labeled_escalating(&mut self, ctx: &[u32], label: u32, w: i64) {
            let k = self.order.min(ctx.len());
            let (mut h, mut bp) = (0u64, 1u64);
            for o in 1..=k {
                let prev = h;
                h = h.wrapping_add((ctx[ctx.len() - o] as u64).wrapping_mul(bp));
                let key = pack_key(o as u8, label, h);
                let s = shard_of(&key);
                let seen = self.shards[s].get(&key).is_some();
                self.shards[s].add(key, w);
                self.link_join(ctx_pack(o as u8, h), prev & HASH_MASK);
                if !seen {
                    break; // this order is new, so every longer one is new too — do not write them
                }
                bp = bp.wrapping_mul(B);
            }
        }

        /// The parallel form of [`fold_labeled`](Self::fold_labeled) — same two-phase partition/drain as
        /// [`fold_batch_par`](Self::fold_batch_par). Each item is `(context, label, weight)`.
        pub fn fold_labeled_batch_par(&mut self, items: &[(&[u32], u32, i64)]) {
            const KEY_BUDGET: usize = 8_000_000;
            let order = self.order;
            let mut start = 0usize;
            while start < items.len() {
                let (mut end, mut acc) = (start, 0usize);
                while end < items.len() && (end == start || acc + order <= KEY_BUDGET) {
                    acc += order;
                    end += 1;
                }
                let batch = &items[start..end];
                let chunk = batch
                    .len()
                    .div_ceil(rayon::current_num_threads().max(1))
                    .max(1);
                let bins: Vec<Vec<Vec<(Key, i64, u64, u64)>>> = batch
                    .par_chunks(chunk)
                    .map(|c| {
                        let mut bin: Vec<Vec<(Key, i64, u64, u64)>> = vec![Vec::new(); NSHARDS];
                        for &(ctx, label, w) in c {
                            let k = order.min(ctx.len());
                            let (mut h, mut bp) = (0u64, 1u64);
                            for o in 1..=k {
                                let prev = h;
                                h = h.wrapping_add((ctx[ctx.len() - o] as u64).wrapping_mul(bp));
                                let key = pack_key(o as u8, label, h);
                                bin[shard_of(&key)].push((
                                    key,
                                    w,
                                    ctx_pack(o as u8, h),
                                    prev & HASH_MASK,
                                ));
                                bp = bp.wrapping_mul(B);
                            }
                        }
                        bin
                    })
                    .collect();
                self.shards
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(sid, tbl)| {
                        for c in &bins {
                            for &(key, w, _, _) in &c[sid] {
                                tbl.add(key, w);
                            }
                        }
                    });
                for c in &bins {
                    for b in c {
                        for &(_, _, ck, prev) in b {
                            self.link_join(ck, prev);
                        }
                    }
                }
                start = end;
            }
        }

        /// Fold another model's counts **and links** in — exact and order-free, in the reader as well
        /// as in the ledger.
        ///
        /// A model is the pair `(counts, link)`, and merging only the counts is not merging the
        /// model. The counts are the ledger; [`link`](Self::link) is what turns a count into a
        /// *read* — it is the sole record of which order-`o-1` context an order-`o` context backs off
        /// to, and it cannot be recovered from the counts (the context survives there only as a
        /// truncated hash). Fusing the shards alone therefore produced a model with an **identical
        /// [`signature`](Self::signature)** whose every merged-in key resolved its continuation to
        /// `prev = 0`, a lane no query ever visits: measured `max|dist diff| = 2.9e-1` and held-out
        /// bits/token `0.241238 → 1.270983` (+427%) for a merge that the ledger called exact. That is
        /// the same shape as the residue bug on [`unfold`](Self::unfold) — right in the counts, wrong
        /// in the model — and `signature()` is structurally blind to both; use
        /// [`link_signature`](Self::link_signature) for the other half.
        ///
        /// Both halves are commutative monoids, which is what makes `fold(A) ⊕ fold(B) ==
        /// fold(A∪B)` an identity rather than a schedule: counts under `+`, links under the
        /// idempotent join of [`link_join`](Self::link_join).
        pub fn merge(&mut self, other: &TokenCountLM) {
            assert_eq!(self.order, other.order, "orders must match");
            assert_eq!(self.vocab, other.vocab, "vocabs must match");
            let t_merge = std::time::Instant::now();
            // `Table::fuse` is apeiron's own commutative-merge face (AGENTS.md: "combining two
            // tables (parallel/streaming) -> Table::fuse"); shards are disjoint by home bucket, so
            // fusing shard-for-shard is the whole merge.
            // The shards are disjoint, so the 64 fuses are independent: run them on all cores.
            self.shards
                .par_iter_mut()
                .zip(other.shards.par_iter())
                .for_each(|(dst, src)| {
                    let mut copy: Flat = Table::coordinate_with_capacity(src.len());
                    for (k, &c) in src.iter() {
                        copy.add(k, c);
                    }
                    dst.fuse(copy, |a, b| a + b);
                });
            self.merge_links(other);
            self.phases.merge += t_merge.elapsed().as_secs_f64();
        }

        /// The link half of [`merge`](Self::merge) / [`merge_any_order`](Self::merge_any_order).
        fn merge_links(&mut self, other: &TokenCountLM) {
            // Link shards are keyed by the same function on both sides, so shard `s` of `other` joins
            // into shard `s` of `self` and the 64 joins are independent. Each key is joined exactly once,
            // so the conflict total equals the serial loop's.
            let clashes: u64 = self
                .link
                .par_iter_mut()
                .zip(other.link.par_iter())
                .map(|(dst, src)| {
                    let mut clash = 0u64;
                    for (k, &v) in src.iter() {
                        clash += join_link(dst, k, v);
                    }
                    clash
                })
                .sum();
            self.link_conflicts += clashes + other.link_conflicts;
        }

        /// Unfold another model's counts out — exact unlearning, **in the [`Reader`] as well as in the
        /// ledger**. After `m.merge(&b); m.unfold(&b)` — or after `m` folded `b`'s stream directly and
        /// then unfolded a `b`-only model, which is what `castfold`'s erasure path does — every `dist`,
        /// the unigram floor, the discounts and held-out bits/token are bit-identical to what `m` read
        /// before, including when `b` contributed keys `m` never had.
        ///
        /// The group op keeps such a key at count 0 (a *residue*), so it survives in the table;
        /// [`TokenCountLM::reader`] skips those (and negatives), which is what makes the read a
        /// function of the surviving observations alone. Note that [`signature`](Self::signature)
        /// filters `c != 0` and therefore **cannot see residue at all** — signature equality is not
        /// evidence that two models read alike.
        ///
        /// **The link is deliberately not unfolded.** It is not a count and has no inverse: the same
        /// `(order, context)` key is generally attested by observations on *both* sides, so removing
        /// `other`'s links would delete backoff targets the survivors still need. Leaving them is
        /// exact rather than merely safe — [`reader`](Self::reader) consults the link only for keys
        /// with `c > 0`, and every key unique to `other` is left at count `≤ 0` by construction, so an
        /// orphaned link is never read. The link therefore only ever grows (a join-semilattice), and
        /// `⊕B ⊖B` is bit-identical in the read regardless.
        pub fn unfold(&mut self, other: &TokenCountLM) {
            assert_eq!(self.order, other.order, "orders must match");
            assert_eq!(self.vocab, other.vocab, "vocabs must match");
            for sh in &other.shards {
                for (k, &c) in sh.iter() {
                    self.shards[shard_of(&k)].add(k, -c);
                }
            }
        }

        /// [`merge`](Self::merge) without requiring matching `order`.
        ///
        /// The packed key already carries its own order (`pack_key(order, tok, h)`), so a shard fuse
        /// is valid across models folded at different orders — a domain that only ever wrote up to
        /// order 2 (say, because a wide-vocab script makes higher orders memorize rather than
        /// generalise — measured on `locale_zh`: order 5 tripled entry count for a 2.4% quality gain)
        /// merges cleanly with one that wrote up to order 5, AS LONG AS the vocab (the id space) is
        /// shared — otherwise the same numeric token id means two different things in each model, and
        /// no order check would catch that corruption. `self.order` becomes the higher of the two, so
        /// reads use the taller ceiling where the data actually supports it; KN backoff at read time
        /// naturally falls to whatever order is attested for a context, so a merged model reads a
        /// short-order domain correctly without ever seeing its "true" order asserted anywhere.
        pub fn merge_any_order(&mut self, other: &TokenCountLM) {
            assert_eq!(self.vocab, other.vocab, "vocabs must match");
            let t_merge = std::time::Instant::now();
            // The shards are disjoint, so the 64 fuses are independent: run them on all cores.
            self.shards
                .par_iter_mut()
                .zip(other.shards.par_iter())
                .for_each(|(dst, src)| {
                    let mut copy: Flat = Table::coordinate_with_capacity(src.len());
                    for (k, &c) in src.iter() {
                        copy.add(k, c);
                    }
                    dst.fuse(copy, |a, b| a + b);
                });
            // The link is keyed by `(order, context)` and its value is a function of the context
            // alone, so it unions across differing orders for exactly the reason the counts do: the
            // key is order-self-describing.
            self.merge_links(other);
            self.phases.merge += t_merge.elapsed().as_secs_f64();
            self.order = self.order.max(other.order);
        }

        /// [`unfold`](Self::unfold) without requiring matching `order` — the inverse of
        /// [`merge_any_order`](Self::merge_any_order), same reasoning: the key is order-self-describing.
        pub fn unfold_any_order(&mut self, other: &TokenCountLM) {
            assert_eq!(self.vocab, other.vocab, "vocabs must match");
            for sh in &other.shards {
                for (k, &c) in sh.iter() {
                    self.shards[shard_of(&k)].add(k, -c);
                }
            }
        }

        /// **Count-cutoff pruning** — drop rare high-order entries before freezing.
        ///
        /// The standard n-gram size lever, and it fits Kneser–Ney rather than fighting it: KN's own
        /// absolute discount already strips most of a singleton's mass (`d1 ≈ 0.7–0.9`), so a
        /// high-order context seen once contributes little beyond the backoff it would fall to anyway.
        /// Low orders are never pruned — they are the backoff floor everything else lands on, and they
        /// are cheap (few distinct contexts, high counts).
        ///
        /// Returns the number of entries removed. Prune *before* [`reader`](Self::reader): the
        /// counts-of-counts that set the discounts are derived from whatever survives, so the discounts
        /// stay consistent with the pruned table instead of describing a table that no longer exists.
        pub fn prune(&mut self, min_count: i64, min_order: u8) -> usize {
            let doomed: Vec<Vec<Key>> = self
                .shards
                .par_iter()
                .map(|sh| {
                    sh.iter()
                        .filter(|(k, &c)| unpack_key(*k).0 >= min_order && c.abs() < min_count)
                        .map(|(k, _)| k)
                        .collect()
                })
                .collect();
            let mut removed = 0usize;
            for (sh, keys) in self.shards.iter_mut().zip(&doomed) {
                for k in keys {
                    sh.remove(k);
                    removed += 1;
                }
            }
            removed
        }

        /// **Proportional decay** — rescale every surviving count by `num/den` (round-to-nearest, NOT
        /// truncation — see the correctness note below), in place. Unlike [`prune`](Self::prune),
        /// which *drops* entries below a cutoff, this keeps every entry and shrinks all of them
        /// together, preserving their relative proportions (a context seen twice as often as another
        /// stays twice as often after decay, modulo rounding) while bounding the table's total mass.
        ///
        /// This is `Song.Allostasis.maintain` (`song/Song/Allostasis.lean`, proved schedule-free,
        /// bounded, and idempotent-compatible there) applied to the count fold: an unbounded-horizon
        /// count model has no way to forget a regime the series has moved on from — every observation
        /// carries equal weight forever, so `N` years of stale pre-shift counts can outweigh a few
        /// months of the new regime. Call this periodically (e.g. whenever `signature().0` crosses a
        /// threshold) to give the fold the same bounded-forgetting property `maintain_lt_threshold`
        /// proves: recent evidence keeps a consistent share of the table's mass instead of being
        /// diluted by everything that came before it.
        ///
        /// **Correctness note (regression this method shipped with once, measured, and fixed):**
        /// `count * num / den` with plain integer *truncation* silently zeroes every `count == 1`
        /// entry at any `num < den` (`1 * 9 / 10 = 0`), and — per [`prune`](Self::prune)'s own doc
        /// comment — high-order contexts are overwhelmingly singletons. A uniform truncating decay
        /// therefore doesn't shrink a sparse high-order table proportionally, it erases it outright,
        /// which measured as a 2-3x MASE regression on `m4_daily` (short, singleton-dominated series)
        /// in `gift_eval`'s A/B harness while `electricity/H` (long series, large low-order counts,
        /// few singletons at the depths that matter) was roughly neutral — exactly the signature a
        /// truncation bug leaves, not evidence the underlying idea is wrong. Round-to-nearest instead:
        /// a `count == 1` entry survives an ordinary decay pass (`(1*9 + 5)/10 = 1`) and is only
        /// actually driven to zero once genuinely warranted, same as any other count.
        ///
        /// **This decays every order uniformly.** Real biological maintenance is not one global rate
        /// — different subsystems (and, per Cohen & Atzil, dopamine vs. opioids; per sleep's own
        /// oscillatory structure, different frequency bands) maintain on different schedules. The
        /// count fold already has that axis for free: order is depth (low order = the dense, robust
        /// backoff floor; high order = sparse, specific, volatile — [`prune`]'s own framing). Prefer
        /// composing this with [`prune`] by order at the call site (decay low orders, prune high
        /// ones) over calling this alone uniformly — see `gift_eval`'s `Maintenance` for the
        /// order-thresholded version this note argues for.
        ///
        /// `num == den` is a no-op; `num == 0` clears every count to zero. `den == 0` panics, same
        /// as any other integer division by zero — callers pick a fixed decay ratio, not a variable
        /// one, so this is never reachable in the fold pipeline's own use of it.
        ///
        /// Returns the number of entries whose count became exactly zero (candidates for a follow-up
        /// [`prune`](Self::prune) pass, which this does not do itself — decay and cutoff-pruning are
        /// separate concerns, composed by the caller, not fused here).
        pub fn decay(&mut self, num: i64, den: i64) -> usize {
            self.decay_where(num, den, |_order| true)
        }

        /// [`decay`](Self::decay) restricted to entries at or below `max_order` — the low-order,
        /// dense, robust "backoff floor" — leaving every entry above `max_order` untouched. Pair with
        /// [`prune`](Self::prune)`(min_count, max_order + 1)` at the call site to give high orders a
        /// *different* maintenance mechanism (hard cutoff, already correct for singleton-dominated
        /// sparse data) rather than the same proportional decay at a different rate: different
        /// depths of this table are not the same statistical regime, so they should not share one
        /// maintenance mechanism any more than one rate.
        pub fn decay_below_order(&mut self, num: i64, den: i64, max_order: u8) -> usize {
            self.decay_where(num, den, |order| order <= max_order)
        }

        fn decay_where(&mut self, num: i64, den: i64, keep: impl Fn(u8) -> bool + Sync) -> usize {
            assert!(den != 0, "decay: den must be nonzero");
            // Round-to-nearest, ties away from zero: floor((c*num)/den + 1/2) computed in integers as
            // (c*num*2 + den) / (den*2) for c*num >= 0, mirrored for the negative case. Counts here
            // are conceptually non-negative (they are observation tallies), but `unfold`/`merge` can
            // legally drive an entry negative in transit, so this stays sign-correct regardless.
            let deltas: Vec<Vec<(Key, i64)>> = self
                .shards
                .par_iter()
                .map(|sh| {
                    sh.iter()
                        .filter_map(|(k, &c)| {
                            let (order, _tok, _hash) = unpack_key(k);
                            if !keep(order) {
                                return None;
                            }
                            let new_c = round_div(c * num, den);
                            let delta = new_c - c;
                            (delta != 0).then_some((k, delta))
                        })
                        .collect()
                })
                .collect();
            let mut zeroed = 0usize;
            for (sh, ds) in self.shards.iter_mut().zip(&deltas) {
                for &(k, delta) in ds {
                    sh.add(k, delta);
                    if sh.get(&k).copied().unwrap_or(0) == 0 {
                        zeroed += 1;
                    }
                }
            }
            zeroed
        }

        /// `(total count, non-zero entries)` — exactness signature.
        pub fn signature(&self) -> (i64, usize) {
            let (mut tot, mut ne) = (0i64, 0usize);
            for sh in &self.shards {
                for (_k, &c) in sh.iter() {
                    if c != 0 {
                        tot += c;
                        ne += 1;
                    }
                }
            }
            (tot, ne)
        }

        /// Freeze into a reader: regroup counts into per-context distributions + continuation lanes +
        /// discounts (one pass).
        pub fn reader(&self) -> Reader {
            self.reader_inner(false)
        }

        /// **The reader for a SESSION model** — same freeze, but the `dist` lane keeps **every** order
        /// rather than only the top one.
        ///
        /// [`reader`](Self::reader) restricts `dist` to the top order because on a corpus-scale table the
        /// lower orders index tens of millions of contexts that its own [`Reader::read`] can never reach
        /// (every order below the top is served by the continuation lane). A **session** model is the
        /// opposite regime: one page, one strain prefix, one conversation — small enough that keeping all
        /// orders is free, and the lower orders are exactly what
        /// [`read_session`](Reader::read_session) needs, since it looks for the session's *longest
        /// resolving suffix* and a short session resolves at short orders or not at all.
        ///
        /// Use this for the `sess` argument of [`read_session`](Reader::read_session); use
        /// [`reader`](Self::reader) for the frozen global.
        pub fn session_reader(&self) -> Reader {
            self.reader_inner(true)
        }

        /// **[`reader`](Self::reader) that consumes the model**, so the count tables are freed WHILE the
        /// reader is built instead of both being resident at the peak.
        ///
        /// `reader()` keeps all 64 count shards and the link table alive across the whole freeze and adds
        /// the sort scratch and the two lanes on top. Here a first pass over the shards only counts (the
        /// counts-of-counts, the unigram floor, and exactly how many `(context, token)` rows each lane
        /// will hold), the scratch vectors are allocated once at that exact size, and a second pass
        /// moves rows out shard by shard, dropping each shard as soon as it is drained. The result is
        /// the same reader bit for bit (same filter, same rows, `Lane::build` sorts so row order never
        /// mattered); only the high-water mark moves. Take [`signature`](Self::signature),
        /// [`link_signature`](Self::link_signature) and [`link_conflicts`](Self::link_conflicts)
        /// BEFORE calling it.
        pub fn into_reader(mut self) -> Reader {
            let top = self.order as u8;
            let mut uni = vec![0u64; self.vocab];
            let (mut n1, mut n2, mut n3, mut n4) = (0u64, 0u64, 0u64, 0u64);
            let (mut n_dist, mut n_cont) = (0usize, 0usize);
            // Same residue filter as `reader_inner` (`c <= 0` is not an observation); see there.
            for (key, &c) in self.shards.iter().flat_map(|s| s.iter()) {
                if c <= 0 {
                    continue;
                }
                let (o, t, _h) = unpack_key(key);
                match c {
                    1 => n1 += 1,
                    2 => n2 += 1,
                    3 => n3 += 1,
                    4 => n4 += 1,
                    _ => {}
                }
                if o == 1 {
                    uni[t as usize] += 1;
                }
                n_dist += usize::from(o == top);
                n_cont += usize::from(o > 1);
            }
            let mut dist_rows: Vec<Tri> = Vec::with_capacity(n_dist);
            let mut cont_rows: Vec<Tri> = Vec::with_capacity(n_cont);
            let link = std::mem::take(&mut self.link);
            for shard in std::mem::take(&mut self.shards) {
                for (key, &c) in shard.iter() {
                    if c <= 0 {
                        continue;
                    }
                    let (o, t, h) = unpack_key(key);
                    if o == top {
                        dist_rows.push(Tri {
                            k: lane_key(o, h),
                            t,
                            c: i32::try_from(c).unwrap_or(i32::MAX),
                        });
                    }
                    if o > 1 {
                        let ck = ctx_pack(o, h);
                        let prev = link[shard_of(&ck)].get(&ck).copied().unwrap_or(0);
                        cont_rows.push(Tri {
                            k: lane_key(o - 1, prev),
                            t,
                            c: 1,
                        });
                    }
                }
                drop(shard);
            }
            drop(link);
            let dist = Lane::build(dist_rows);
            let cont = Lane::build(cont_rows);
            let tot: u64 = uni.iter().sum();
            let denom = (tot + self.vocab as u64) as f64;
            let floor: Vec<f64> = uni.iter().map(|&u| (u + 1) as f64 / denom).collect();
            let floor_argmax = (0..self.vocab).max_by_key(|&t| uni[t]).unwrap_or(0) as u32;
            Reader {
                dist,
                cont,
                floor,
                floor_argmax,
                d: kn_discounts(n1, n2, n3, n4),
                order: self.order,
                vocab: self.vocab,
            }
        }

        fn reader_inner(&self, all_orders: bool) -> Reader {
            let mut uni = vec![0u64; self.vocab];
            let (mut n1, mut n2, mut n3, mut n4) = (0u64, 0u64, 0u64, 0u64);

            // The two lanes are built one at a time, each intermediate dropped before the next is
            // gathered, so freezing's peak is one lane's scratch rather than both at once.
            // `read()` consults `dist` ONLY at the top order — every lower order is served by the
            // continuation lane. Storing lower-order raw distributions was building an index over tens
            // of millions of contexts that no read path can ever reach, so the lane is restricted to the
            // order it is actually queried at. Counts-of-counts and the unigram floor still see every
            // entry; only the stored lane shrinks.
            let top = self.order as u8;
            let mut tris: Vec<Tri> = Vec::new();
            for (key, &c) in self.shards.iter().flat_map(|s| s.iter()) {
                // ── EXACT UNLEARNING, ON THE READ SIDE TOO ──────────────────────────────────────
                // `Table::add` is the ℤ-group operation: it keeps the key and moves its running
                // total, so every mutation that can drive a count back to zero — `merge`+`unfold`,
                // `merge_any_order`+`unfold_any_order`, or an `unfold` of a block this model folded
                // directly — leaves a RESIDUE: a key at count 0 that stands for no observation.
                // `signature()` already treats 0 as absent (`if c != 0`); the freeze did not, so
                // residue keys were (a) ticking `uni[t]` and skewing `floor`, (b) minting a phantom
                // continuation TYPE at weight 1 in the pass below, and (c) entering the `dist` lane as
                // `(t, 0)`, where `kn_refine_sparse`'s `_` arm counts them into `nn3` and inflates the
                // backoff `gamma`. A context whose top-order entries are ALL residue even gives
                // `ftot == 0` ⇒ `gamma = inf` ⇒ NaN, and `bits_per_token` did `p.max(1e-30)`, which
                // returns the non-NaN operand — so each NaN silently scored ~99.66 bits. Both ends of
                // that are now closed: this filter makes `ftot > 0` structural, `kn_refine_sparse`
                // debug-asserts it, and the metric no longer clamps what it is supposed to report.
                // `<= 0`, not `== 0`: the table stays a group over ℤ, but a negative multiplicity
                // (over-unfolding) is not an observation either, and feeding it to `kn_refine_sparse`
                // drives `ftot` through zero — measured a read summing to −6.25e-2, not a measure.
                if c <= 0 {
                    continue;
                }
                let (o, t, h) = unpack_key(key);
                match c {
                    1 => n1 += 1,
                    2 => n2 += 1,
                    3 => n3 += 1,
                    4 => n4 += 1,
                    _ => {}
                }
                if o == 1 {
                    uni[t as usize] += 1;
                }
                if all_orders || o == top {
                    tris.push(Tri {
                        k: lane_key(o, h),
                        t,
                        // Saturates at i32::MAX rather than wrapping (see countlm.rs `reader_with`).
                        c: i32::try_from(c).unwrap_or(i32::MAX),
                    });
                }
            }
            let dist = Lane::build(tris);

            let mut tris: Vec<Tri> = Vec::new();
            for (key, &c) in self.shards.iter().flat_map(|s| s.iter()) {
                // The continuation pass needs the SAME residue filter as the pass above, and needs it
                // more: it mints a type at FULL weight 1 regardless of the count, so a residue key is
                // literally indistinguishable from a real observation here — the largest single term
                // the bug can inject. Binding the count as `_` was what hid that.
                if c <= 0 {
                    continue;
                }
                let (o, t, h) = unpack_key(key);
                if o > 1 {
                    // The continuation lane counts *distinct contexts* that continue with `t`, hence 1
                    // per longer context rather than its raw count — Kneser–Ney's whole point.
                    // The continuation context, read from the link the fold already captured — no
                    // arithmetic, no `oldest` in the key, so the hash keeps its bits.
                    let prev = self.link[shard_of(&ctx_pack(o, h))]
                        .get(&ctx_pack(o, h))
                        .copied()
                        .unwrap_or(0);
                    tris.push(Tri {
                        k: lane_key(o - 1, prev),
                        t,
                        c: 1,
                    });
                }
            }
            let cont = Lane::build(tris);
            let tot: u64 = uni.iter().sum();
            let denom = (tot + self.vocab as u64) as f64;
            // The floor sums to exactly 1 by construction — Σ(uᵢ+1) / (tot+vocab) — which is what lets
            // the sparse read report an exact normalizer as `scale + Σadded`.
            let floor: Vec<f64> = uni.iter().map(|&u| (u + 1) as f64 / denom).collect();
            let floor_argmax = (0..self.vocab).max_by_key(|&t| uni[t]).unwrap_or(0) as u32;
            Reader {
                dist,
                cont,
                floor,
                floor_argmax,
                d: kn_discounts(n1, n2, n3, n4),
                order: self.order,
                vocab: self.vocab,
            }
        }
    }

    /// Modified-KN discounts from the count-of-counts (Chen–Goodman) — no tuned constant.
    ///
    /// This was the third of **four** byte-identical copies of the same estimator in this crate
    /// (`countlm.rs`, `tokenlm.rs`, here, and `finetune.rs`), all carrying the `D_c → 0` clamp castfold
    /// `POSITION.md` gate B4 names. They now all delegate to [`crate::countlm::kn_discounts_cg`] under   CITATION-EXEMPT: castfold harness deleted by `d84bda3`, 25 crates → 12
    /// one switch. Repairing a subset would have been worse than repairing none: two paths computing
    /// different discounts from identical count-of-counts is an inconsistency no benchmark can see,
    /// because which one a run exercises is a property of the caller and not of the model.
    fn kn_discounts(n1: u64, n2: u64, n3: u64, n4: u64) -> (f64, f64, f64) {
        crate::countlm::kn_discounts_cg(n1, n2, n3, n4, crate::countlm::kn_clamp_fix())
    }

    /// A KN distribution in the form the filtration produces it: `p[t] = floor[t]·scale + added[t]`,
    /// where `added` lists only the tokens the matched contexts actually attest. The dense vector is one
    /// [`Sparse::densify`] away; nothing in the decode path needs it.
    #[derive(Clone, Debug)]
    pub struct Sparse {
        /// The multiplier the (unit-sum) floor carries after every backoff step's `gamma`.
        pub scale: f64,
        /// Per-token discounted mass, sparse — only contexts' attested continuations appear.
        pub added: Vec<(u32, f64)>,
    }

    impl Sparse {
        /// The normalizer `Σ_t p[t]` — exact, since the floor sums to 1.
        #[inline]
        pub fn total(&self) -> f64 {
            self.scale + self.added.iter().map(|&(_, a)| a).sum::<f64>()
        }
        /// This token's added mass (0 if the context never attested it).
        #[inline]
        pub(crate) fn added_of(&self, t: u32) -> f64 {
            // `added` is kept sorted by token (see `kn_refine_sparse`), so this is a binary search.
            self.added
                .binary_search_by_key(&t, |&(tt, _)| tt)
                .map_or(0.0, |i| self.added[i].1)
        }
        /// Materialize the dense distribution — `O(vocab)`, for callers that genuinely want it.
        pub fn densify(&self, floor: &[f64]) -> Vec<f64> {
            let mut p: Vec<f64> = floor.iter().map(|&f| f * self.scale).collect();
            for &(t, a) in &self.added {
                p[t as usize] += a;
            }
            p
        }
    }

    /// One filtration step, sparse: scale the floor and every prior addition by `gamma`, then add this
    /// context's discounted counts. Algebraically identical to scaling a dense vector — the floor is
    /// just carried as a scalar instead of `vocab` multiplications.
    fn kn_refine_sparse(d: (f64, f64, f64), s: &mut Sparse, t: &[(u32, i32)]) {
        if t.is_empty() {
            return;
        }
        let (mut tot, mut nn1, mut nn2, mut nn3) = (0i64, 0f64, 0f64, 0f64);
        for &(_, c) in t {
            tot += c as i64;
            match c {
                1 => nn1 += 1.0,
                2 => nn2 += 1.0,
                _ => nn3 += 1.0,
            }
        }
        let ftot = tot as f64;
        let gamma = (d.0 * nn1 + d.1 * nn2 + d.2 * nn3) / ftot;
        // **The origin of every NaN this module has ever produced.** `ftot` is the context's total
        // count; a context whose entries are all residue or negative gave `ftot == 0` ⇒ `gamma = ±inf`
        // or `NaN`, which then propagated through `scale` into every probability. `reader()`'s `c > 0`
        // filter is what now makes `ftot > 0` structural — assert it at the source, where the
        // diagnosis is one line, rather than discovering it downstream as an implausible bits figure.
        debug_assert!(
            gamma.is_finite(),
            "KN backoff weight is not a number (ftot={ftot}, n1={nn1}, n2={nn2}, n3+={nn3}) — a \
         context reached kn_refine_sparse with no positive count"
        );
        s.scale *= gamma;

        // **A sorted MERGE, not a scan-per-token.** Locating each of `t`'s tokens by scanning `added`
        // made this `O(|added| x |t|)`, run once per order — invisible at 40 Latin symbols, and the
        // reason decode took 488 s on a 1420-symbol CJK alphabet. `Lane::build` sorts each context's
        // pairs by token and `added` is built sorted here, so one linear merge suffices.
        let mut out: Vec<(u32, f64)> = Vec::with_capacity(s.added.len() + t.len());
        let (mut i, mut j) = (0usize, 0usize);
        let mass = |c: i32| {
            let dc = match c {
                1 => d.0,
                2 => d.1,
                _ => d.2,
            };
            (c as f64 - dc).max(0.0) / ftot
        };
        while i < s.added.len() || j < t.len() {
            match (s.added.get(i), t.get(j)) {
                (Some(&(at, av)), Some(&(bt, bc))) => {
                    if at == bt {
                        out.push((at, av * gamma + mass(bc)));
                        i += 1;
                        j += 1;
                    } else if at < bt {
                        out.push((at, av * gamma));
                        i += 1;
                    } else {
                        out.push((bt, mass(bc)));
                        j += 1;
                    }
                }
                (Some(&(at, av)), None) => {
                    out.push((at, av * gamma));
                    i += 1;
                }
                (None, Some(&(bt, bc))) => {
                    out.push((bt, mass(bc)));
                    j += 1;
                }
                (None, None) => break,
            }
        }
        s.added = out;
    }

    /// The frozen read — modified Kneser–Ney inference over a token LM.
    #[derive(Clone)]
    pub struct Reader {
        dist: Lane,
        cont: Lane,
        floor: Vec<f64>,
        floor_argmax: u32,
        d: (f64, f64, f64),
        order: usize,
        vocab: usize,
    }

    impl Reader {
        /// **The normalizer of a sparse read — unclamped, deliberately.**
        ///
        /// Every probability accessor here divided by `s.total().max(1e-30)`. `f64::max` returns the
        /// **non-NaN** operand, so a NaN normalizer silently became `1e-30` and every probability
        /// derived from it came back as a large, finite, entirely plausible number —
        /// [`bits_per_token`](Self::bits_per_token) then averaged those into a respectable score with
        /// nothing anywhere indicating that the read had failed. That is not a guard; it is a
        /// laundry. It is how a merge/unfold regression once read as `0.962056 → 6.576608 (+583.6%)`
        /// instead of `NaN`.
        ///
        /// `total()` is `scale + Σadded`, and after the `c > 0` filter in
        /// [`TokenCountLM::reader`] every term is a finite non-negative float with at least one
        /// strictly positive (`kn_refine_sparse` only touches `scale` when it also pushes positive
        /// mass into `added`). So the value is provably a positive real, the clamp was dead code on
        /// every correct model, and the only thing it ever did was hide incorrect ones. The
        /// `debug_assert` states the invariant where it is cheap to check; in release a broken read
        /// propagates as `NaN`/`inf`, which is loud.
        #[inline]
        fn norm(s: &Sparse) -> f64 {
            let t = s.total();
            debug_assert!(
            t.is_finite() && t > 0.0,
            "the sparse read's normalizer is not a positive real ({t}) — the distribution is not \
             a measure and no probability derived from it means anything"
        );
            t
        }

        /// The KN next-token distribution given `ctx`, sparse — the read every decode path should use.
        /// Walks the filtration low→high order, extending one rolling hash across the orders.
        pub fn read(&self, ctx: &[u32]) -> Sparse {
            self.read_t(ctx)
        }

        /// [`read`](Self::read) over any token width (`u8` bytes or `u32` ids) — the same arithmetic on
        /// the widened token, so the result is identical for equal token values.
        fn read_t<T: Copy + Into<u32>>(&self, ctx: &[T]) -> Sparse {
            let mut s = Sparse {
                scale: 1.0,
                added: Vec::new(),
            };
            let (n, k) = (ctx.len(), self.order);
            let (mut h, mut bp) = (0u64, 1u64);
            for o in 1..=k.min(n) {
                let tok: u32 = ctx[n - o].into();
                h = h.wrapping_add((tok as u64).wrapping_mul(bp));
                bp = bp.wrapping_mul(B);
                // Orders below the model's own use the continuation lane (distinct-context counts);
                // the top order reads the raw distribution.
                let lane = if o < k { &self.cont } else { &self.dist };
                if let Some(t) = lane.get(lane_key(o as u8, h)) {
                    kn_refine_sparse(self.d, &mut s, t);
                }
            }
            s
        }

        /// The session lane's own raw counts at the length-`o` suffix with rolling hash `h`. Only a
        /// reader frozen by [`TokenCountLM::session_reader`] holds orders below its top one.
        #[inline]
        fn lane_counts(&self, o: usize, h: u64) -> Option<&[(u32, i32)]> {
            self.dist.get(lane_key(o as u8, h))
        }

        /// **The two-table read — frozen global + a live session lane.** The token face of
        /// [`crate::countlm::Reader::dist_session`], and the in-context-learning primitive: `self` is the
        /// trained corpus, `sess` is a reader over whatever this instance has shown so far (one document,
        /// one strain prefix, one conversation). The session's counts at its **longest resolving suffix**
        /// are folded on top, discounted through the same [`kn_refine_sparse`] filtration and weighted by
        /// `w_sess`, so the session wins its OWN suffix — induction — while the global stays calibrated.
        ///
        /// **When the session is silent for this context this is exactly [`read`](Self::read)** — the
        /// refinement is a pure addition, never a reweighting of the global, so a session that has seen
        /// nothing relevant cannot damage a covered context.
        ///
        /// `sess` must come from [`TokenCountLM::session_reader`], not [`TokenCountLM::reader`]: the
        /// latter keeps only its top order and would resolve only on an exact full-order match.
        ///
        /// `w_sess < 1` is ignored rather than applied. Scaling the counts by 0 (or negative) drives
        /// `kn_refine_sparse`'s `ftot` to zero and the backoff weight to `±inf`/`NaN` — the failure this
        /// module's `reader` residue filter and `debug_assert` exist to make structural; a weight of zero
        /// means "no session", so it is honoured as that.
        pub fn read_session(&self, ctx: &[u32], sess: &Reader, w_sess: i32) -> Sparse {
            let mut s = self.read(ctx);
            let n = ctx.len();
            if w_sess < 1 || n == 0 {
                return s;
            }
            // One low→high pass keeps the LAST hit, which is the longest resolving suffix — the same
            // "deepest binding wins" rule as the byte face, without a second walk or a hash array.
            let (mut h, mut bp) = (0u64, 1u64);
            let mut best: Option<&[(u32, i32)]> = None;
            for o in 1..=sess.order.min(n) {
                h = h.wrapping_add((ctx[n - o] as u64).wrapping_mul(bp));
                bp = bp.wrapping_mul(B);
                if let Some(t) = sess.lane_counts(o, h) {
                    best = Some(t);
                }
            }
            if let Some(t) = best {
                // `Lane::build` sorts each context's pairs by token and `kn_refine_sparse` merges against
                // `added` linearly on that assumption; `map` preserves the order.
                let weighted: Vec<(u32, i32)> = t
                    .iter()
                    .map(|&(tok, c)| (tok, c.saturating_mul(w_sess)))
                    .collect();
                kn_refine_sparse(self.d, &mut s, &weighted);
            }
            s
        }

        /// **Every attested token with its normalised probability, in ONE pass.**
        ///
        /// [`prob_of`](Self::prob_of) is `O(|added|)` — it scans `added` for the token and re-sums the
        /// normaliser — so scoring every candidate with it is `O(|added|²)` per read. That is invisible
        /// at a 40-symbol Latin alphabet and quadratic murder at a few thousand CJK symbols (measured:
        /// 800 lines still folding after 4 minutes). The normaliser is computed once here and each pair
        /// is read straight off `added`.
        pub fn probs<'a>(&'a self, s: &'a Sparse) -> impl Iterator<Item = (u32, f64)> + 'a {
            let tot = Self::norm(s);
            s.added
                .iter()
                .map(move |&(t, a)| (t, (self.floor[t as usize] * s.scale + a) / tot))
        }

        /// The blank/floor-only probability of a token that `added` does not attest — one lookup, no scan.
        #[inline]
        pub fn prob_floor(&self, s: &Sparse, token: u32) -> f64 {
            (self.floor[token as usize] * s.scale + s.added_of(token)) / Self::norm(s)
        }

        /// `P(token | ctx)` from an **already-computed** [`Sparse`] read — the whole point of returning
        /// the distribution in sparse form. A beam decoder asks about many tokens at one position, and
        /// re-deriving the KN filtration per token (as [`prob`](Self::prob) does) turns a beam of `b`
        /// over `c` candidates into `b·c` full reads per window instead of one.
        #[inline]
        pub fn prob_of(&self, s: &Sparse, token: u32) -> f64 {
            let p = self.floor[token as usize] * s.scale + s.added_of(token);
            p / Self::norm(s)
        }

        /// `P(token | ctx)`, normalized.
        pub fn prob(&self, ctx: &[u32], token: u32) -> f64 {
            let s = self.read(ctx);
            let p = self.floor[token as usize] * s.scale + s.added_of(token);
            p / Self::norm(&s)
        }

        /// The dense KN distribution — `O(vocab)`. Prefer [`read`](Self::read) in a decode loop.
        pub fn dist(&self, ctx: &[u32]) -> Vec<f64> {
            self.read(ctx).densify(&self.floor)
        }

        /// Most likely next token — `O(attested continuations)`, never `O(vocab)`. The floor is uniform
        /// up to the unigram counts, so its own argmax is the only floor token that can win; every other
        /// candidate must be one the context attested.
        ///
        /// **On imbalanced data, this collapses to the majority token.** The KN floor is the unigram
        /// distribution; the unigram argmax is the commonest token (blank/space for OCR). When the label
        /// distribution is skewed, argmax returns the majority class at every position — the same defect
        /// documented on `FoldJepaReader::scores`. Use [`predict_balanced`](Self::predict_balanced) with
        /// a log-prior correction when the label distribution is known to be skewed.
        pub fn argmax(&self, ctx: &[u32]) -> u32 {
            self.argmax_of(&self.read(ctx))
        }

        /// Argmax of an **already-computed** [`Sparse`] — the shared body of [`argmax`](Self::argmax)
        /// and [`argmax_session`](Self::argmax_session), and what a caller that already holds a read
        /// should use rather than re-deriving the filtration.
        pub fn argmax_of(&self, s: &Sparse) -> u32 {
            let mut best = self.floor_argmax;
            let mut best_p = self.floor[best as usize] * s.scale;
            for &(t, a) in &s.added {
                let p = self.floor[t as usize] * s.scale + a;
                if p > best_p {
                    best_p = p;
                    best = t;
                }
            }
            best
        }

        /// Argmax of the two-table read ([`read_session`](Self::read_session)) — the global + session
        /// next token. Carries [`argmax`](Self::argmax)'s majority-class caveat unchanged: the session
        /// lane adds evidence, it does not rebalance the floor.
        pub fn argmax_session(&self, ctx: &[u32], sess: &Reader, w_sess: i32) -> u32 {
            self.argmax_of(&self.read_session(ctx, sess, w_sess))
        }

        /// Decode with a class-prior correction: `argmax_t [ P(t | ctx) − λ·ln p(t) ]`.
        ///
        /// `log_prior` is `ln p(t)` per token (use a floor for unseen tokens). `lambda = 0` recovers
        /// [`argmax`](Self::argmax); `lambda = 1` is the full correction. This is the decode-side
        /// remedy for the majority-class collapse documented on [`argmax`](Self::argmax) — it costs one
        /// subtraction per attested continuation and no retraining.
        ///
        /// The correction is the same principle as `FoldJepaReader::predict_balanced` — subtract the
        /// class prior log-probability from each candidate's score before argmax. On imbalanced OCR
        /// data where blank/space is the majority token (84%+ of labels), this prevents the argmax from
        /// collapsing to the majority class at every position.
        #[must_use]
        pub fn predict_balanced(&self, ctx: &[u32], log_prior: &[f64], lambda: f64) -> u32 {
            let s = self.read(ctx);
            // The un-attested fallback must be `floor_argmax` (the mode of the floor/unigram
            // distribution — what `argmax` itself falls back to), not token 0. Token 0 is whichever
            // token happens to sort first (e.g. the alphabetically-first discovered character) and is
            // otherwise unrelated to this decode; scoring it as the baseline candidate compares every
            // attested continuation against an arbitrary token instead of the actual majority class.
            let mut best = self.floor_argmax;
            let mut best_v = self.floor[best as usize] * s.scale
                - lambda * log_prior.get(best as usize).copied().unwrap_or(-30.0);
            for &(t, a) in &s.added {
                let p = self.floor[t as usize] * s.scale + a;
                let v = p - lambda * log_prior.get(t as usize).copied().unwrap_or(-30.0);
                if v > best_v {
                    best_v = v;
                    best = t;
                }
            }
            best
        }

        /// Average held-out bits/token: `mean_i −log2 P(tok_i | prev order)`.
        ///
        /// **No probability clamp, on purpose.** This was `-p.max(1e-30).log2()`. `f64::max` returns
        /// the non-NaN operand, so a NaN probability became `1e-30` and scored `≈99.66` bits — and
        /// since the result is a *mean*, one bad context nudged the figure while a wholly broken
        /// model still returned a finite, quotable number. This is the crate's headline metric and
        /// the thing every regression is read off; it is precisely where a failure must not be
        /// survivable. Taking the log directly makes each mode loud: `p = NaN ⇒ NaN`, `p = 0 ⇒ +inf`,
        /// `p < 0 ⇒ NaN`, and any of them poisons the sum so the returned value is non-finite rather
        /// than plausible. Callers that want a bounded score should clamp *knowingly*, after checking
        /// `is_finite`, not have it done to them here.
        pub fn bits_per_token(&self, tokens: &[u32]) -> f64 {
            let mut bits = 0.0;
            for i in 1..tokens.len() {
                let p = self.prob(&tokens[i.saturating_sub(self.order)..i], tokens[i]);
                bits += -p.log2();
            }
            bits / (tokens.len() - 1).max(1) as f64
        }

        /// Held-out bits per byte of a byte stream — [`bits_per_token`](Self::bits_per_token) without
        /// widening the stream to `u32` first (a 5 MB test set is 20 MB as `u32`, 5 MB as bytes). Requires
        /// `vocab >= 256`; bit-identical to `bits_per_token` on the same bytes.
        pub fn bits_per_byte(&self, bytes: &[u8]) -> f64 {
            assert!(self.vocab >= 256, "a byte stream needs vocab >= 256");
            let mut bits = 0.0;
            for i in 1..bytes.len() {
                let s = self.read_t(&bytes[i.saturating_sub(self.order)..i]);
                let p = (self.floor[bytes[i] as usize] * s.scale + s.added_of(u32::from(bytes[i])))
                    / Self::norm(&s);
                bits += -p.log2();
            }
            bits / (bytes.len() - 1).max(1) as f64
        }

        /// Greedy generation from `seed` for `n` tokens.
        pub fn generate(&self, seed: &[u32], n: usize) -> Vec<u32> {
            let mut out = seed.to_vec();
            for _ in 0..n {
                let ctx = &out[out.len().saturating_sub(self.order)..];
                out.push(self.argmax(ctx));
            }
            out
        }

        /// Log-prior from the model's unigram floor: `ln( floor[t] / Σfloor )`.
        ///
        /// The unigram distribution is the token frequency in the training data — exactly the class
        /// prior that the balanced decode needs. `prob_floor` is the minimum PROBABILITY a token is
        /// floored to before the log (e.g. `1e-10`) — actually applied here, not merely documented: a
        /// caller passing a tighter or looser floor must see it change the clamp.
        #[must_use]
        pub fn log_prior(&self, prob_floor: f64) -> Vec<f64> {
            let total: f64 = self.floor.iter().sum();
            // The floor is `Σ(uᵢ+1)/(tot+vocab)` over integer counts, so it sums to 1 by construction
            // and cannot be NaN — `total.max(1e-30)` was dead code that would only ever have fired to
            // hide a corrupted floor. Assert the invariant instead of clamping past it. The
            // `.max(prob_floor)` below is a *different* thing: a caller-chosen clamp on a value
            // already known finite, which is what a clamp is legitimately for.
            debug_assert!(
                (total - 1.0).abs() < 1e-9,
                "the unigram floor must sum to 1 by construction, got {total}"
            );
            self.floor
                .iter()
                .map(|&c| (c / total).max(prob_floor).ln())
                .collect()
        }

        /// **The model's actual size in bytes** — what you would ship, independent of the allocator.
        ///
        /// RSS is not this number and cannot be made into it: glibc does not return freed arenas to the
        /// OS, so pruning half a model's entries leaves resident memory unchanged and the instrument
        /// reads "no effect" on a change that genuinely halved the data. This counts the CSR lanes and
        /// the floor directly: `pairs` at 8 bytes each, one index slot per distinct context, the unigram
        /// floor. It is the number that decides whether a model fits somewhere.
        pub fn size_bytes(&self) -> usize {
            let lane = |l: &Lane| l.pairs.len() * 8 + l.idx.len() * 16;
            lane(&self.dist) + lane(&self.cont) + self.floor.len() * 8
        }

        /// This reader's vocabulary size.
        pub fn vocab(&self) -> usize {
            self.vocab
        }
        /// This reader's context order.
        pub fn order(&self) -> usize {
            self.order
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        // ────────────────────────────────────────────────────────────────────────────────────────
        // Scaling limits: byte entry point, streaming fold, widened CSR offsets, saturating build,
        // parallel link/merge. Each is an EXACTNESS claim against the previous path.
        // ────────────────────────────────────────────────────────────────────────────────────────

        /// Deterministic word-salad "text": enough repetition for real contexts, no external data.
        #[cfg(test)]
        fn scaling_text(n: usize, seed: u64) -> Vec<u8> {
            let words: [&[u8]; 12] = [
                b"the",
                b"of",
                b"and",
                b"model",
                b"count",
                b"fold",
                b"context",
                b"zebra",
                b"<ref>",
                b"[[link]]",
                b"quick",
                b"\xc3\xa9t\xc3\xa9",
            ];
            let mut s = seed | 1;
            let mut out = Vec::with_capacity(n + 16);
            while out.len() < n {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                out.extend_from_slice(words[(s >> 33) as usize % words.len()]);
                out.push(if (s >> 20) & 7 == 0 { b'\n' } else { b' ' });
            }
            out.truncate(n);
            out
        }

        #[cfg(test)]
        fn state(m: &TokenCountLM) -> ((i64, usize), (usize, u64), u64) {
            (m.signature(), m.link_signature(), m.link_conflicts())
        }

        /// The byte entry point and the chunked stream fold build exactly the model the `u32` path builds:
        /// signature, link signature, conflict count, and held-out bits (bit for bit).
        #[test]
        fn byte_fold_and_stream_equal_the_u32_path_bit_for_bit() {
            let train = scaling_text(60_000, 7);
            let held = scaling_text(6_000, 99);
            let train32: Vec<u32> = train.iter().map(|&b| u32::from(b)).collect();
            let held32: Vec<u32> = held.iter().map(|&b| u32::from(b)).collect();
            for order in [1usize, 4, 6] {
                let ranges = [(0usize, 25_000usize), (25_000, 60_000)];
                let mut old = TokenCountLM::with_capacity(order, 256, train.len());
                old.fold_ranges_par(&train32, &ranges);
                let want = state(&old);
                let want_bits = old.reader().bits_per_token(&held32);

                let mut by = TokenCountLM::with_capacity(order, 256, train.len());
                by.fold_ranges_par_bytes(&train, &ranges);
                assert_eq!(state(&by), want, "byte fold, order {order}");
                let r = by.reader();
                assert_eq!(r.bits_per_token(&held32).to_bits(), want_bits.to_bits());
                assert_eq!(
                    r.bits_per_byte(&held).to_bits(),
                    want_bits.to_bits(),
                    "bits_per_byte must equal bits_per_token on the same bytes"
                );

                // Streaming, including chunks smaller than the order and a 1-byte chunk.
                for chunk in [1usize, 3, 7, 1000, 4096, 1 << 20] {
                    let mut st = TokenCountLM::with_capacity(order, 256, 16);
                    let n = st
                        .fold_stream(&mut std::io::Cursor::new(&train), &[], u64::MAX, chunk)
                        .unwrap();
                    assert_eq!(n, train.len() as u64);
                    assert_eq!(state(&st), want, "stream chunk {chunk}, order {order}");
                    assert_eq!(
                        st.reader().bits_per_byte(&held).to_bits(),
                        want_bits.to_bits()
                    );
                }

                // `limit` stops early: equals folding that prefix.
                let mut lim = TokenCountLM::with_capacity(order, 256, 16);
                lim.fold_stream(&mut std::io::Cursor::new(&train), &[], 10_001, 997)
                    .unwrap();
                let mut pre = TokenCountLM::with_capacity(order, 256, 16);
                pre.fold_ranges_par(&train32[..10_001], &[(0, 10_001)]);
                assert_eq!(state(&lim), state(&pre), "limit, order {order}");
            }
        }

        /// A shard that starts mid-corpus, streamed with its `order`-byte prefix, merges back to exactly the
        /// one-pass fold (what `examples/fold_scale --check-merge` does from a file).
        #[test]
        fn streamed_shards_with_prefix_merge_to_the_one_pass_fold() {
            let train = scaling_text(40_000, 3);
            let order = 5;
            let mut whole = TokenCountLM::with_capacity(order, 256, train.len());
            whole.fold_ranges_par_bytes(&train, &[(0, train.len())]);
            let mut merged = TokenCountLM::with_capacity(order, 256, 16);
            let cuts = [0usize, 9_999, 20_000, 31_337, 40_000];
            for w in cuts.windows(2).rev() {
                let (s, e) = (w[0], w[1]);
                let prefix = &train[s.saturating_sub(order)..s];
                let mut p = TokenCountLM::with_capacity(order, 256, 16);
                p.fold_stream(
                    &mut std::io::Cursor::new(&train[s..e]),
                    prefix,
                    (e - s) as u64,
                    777,
                )
                .unwrap();
                merged.merge(&p);
            }
            assert_eq!(state(&merged).0, state(&whole).0);
            assert_eq!(state(&merged).1, state(&whole).1);
            let held = scaling_text(3_000, 5);
            assert_eq!(
                merged.reader().bits_per_byte(&held).to_bits(),
                whole.reader().bits_per_byte(&held).to_bits()
            );
        }

        /// A small token model (with links) and the trailer-less `HTCLM02` bytes an old build wrote for it.
        fn seed_fixture() -> (TokenCountLM, Vec<u8>, Vec<u8>) {
            let train = scaling_text(600, 9);
            let mut lm = TokenCountLM::with_capacity(4, 256, train.len());
            lm.fold_ranges_par_bytes(&train, &[(0, train.len())]);
            let new = lm.seed_bytes();
            let mut old = new[..new.len() - 8].to_vec();
            old[..7].copy_from_slice(b"HTCLM02");
            (lm, new, old)
        }

        /// A new `HTCLM03` seed is `Verified` and reloads the same counts and links; cut at every offset it is
        /// an `Err` and never a panic; a flipped byte anywhere is an `Err`, never a different model.
        #[test]
        fn seed_truncation_and_flips_are_errors() {
            let (lm, new, _) = seed_fixture();
            let (back, how) = TokenCountLM::from_seed_bytes_checked(&new).unwrap();
            assert_eq!(how, Integrity::Verified);
            assert_eq!(state(&back), state(&lm));
            for cut in 0..new.len() {
                let r = std::panic::catch_unwind(|| {
                    TokenCountLM::from_seed_bytes(&new[..cut]).is_err()
                });
                assert_eq!(
                    r.ok(),
                    Some(true),
                    "truncation at {cut} must be an Err, not a panic"
                );
            }
            for i in 0..new.len() {
                for bit in [0x01u8, 0x80] {
                    let mut bad = new.clone();
                    bad[i] ^= bit;
                    let r =
                        std::panic::catch_unwind(|| TokenCountLM::from_seed_bytes(&bad).is_err());
                    assert_eq!(
                        r.ok(),
                        Some(true),
                        "flip of bit {bit:#x} at {i} must be an Err"
                    );
                }
            }
        }

        /// An old `HTCLM02` seed loads exactly as before and says it is unchecked; every truncation of it is an
        /// `Err`, and a corrupt order, vocab or count word (the flips that used to abort on a huge allocation or
        /// trip an assert) is an `Err` or a model, never a panic.
        #[test]
        fn old_seed_loads_unchecked_and_corrupt_header_words_are_errors() {
            let (lm, new, old) = seed_fixture();
            let (back, how) = TokenCountLM::from_seed_bytes_checked(&old).unwrap();
            assert_eq!(how, Integrity::Unchecked);
            assert_eq!(state(&back), state(&lm));
            assert_eq!(
                state(&TokenCountLM::from_seed_bytes(&new).unwrap()),
                state(&back)
            );
            for cut in 0..old.len() {
                let r = std::panic::catch_unwind(|| {
                    TokenCountLM::from_seed_bytes(&old[..cut]).is_err()
                });
                assert_eq!(
                    r.ok(),
                    Some(true),
                    "old seed cut at {cut} must be an Err, not a panic"
                );
            }
            for i in 7..36 {
                for x in [0x01u8, 0x80, 0xff] {
                    let mut bad = old.clone();
                    bad[i] ^= x;
                    let r =
                        std::panic::catch_unwind(|| TokenCountLM::from_seed_bytes(&bad).is_ok());
                    assert!(r.is_ok(), "header byte {i} ^ {x:#x} panicked");
                }
            }
            let mut zero_vocab = old.clone();
            zero_vocab[8..12].copy_from_slice(&0u32.to_le_bytes());
            let e = TokenCountLM::from_seed_bytes(&zero_vocab)
                .err()
                .expect("vocab 0");
            assert!(e.to_string().contains("vocab"), "{e}");
            let mut huge = old.clone();
            huge[20..28].copy_from_slice(&u64::MAX.to_le_bytes());
            let e = TokenCountLM::from_seed_bytes(&huge)
                .err()
                .expect("huge entry count");
            assert!(e.to_string().contains("shard entry count"), "{e}");
        }

        /// The phase clocks only watch: a streamed fold reads exactly as the untimed serial fold, every phase it
        /// ran is recorded, and the phases fit inside the wall time of the call that produced them.
        #[test]
        fn fold_phases_observe_without_changing_the_model() {
            let train = scaling_text(60_000, 29);
            let t32: Vec<u32> = train.iter().map(|&b| u32::from(b)).collect();
            let held = scaling_text(4_000, 31);
            let order = 6;
            let mut serial = TokenCountLM::with_capacity(order, 256, 16);
            serial.fold_range(&t32, 0, t32.len());
            assert_eq!(serial.fold_phases(), FoldPhases::default());

            let mut lm = TokenCountLM::with_capacity(order, 256, 16);
            let t = std::time::Instant::now();
            lm.fold_stream(&mut std::io::Cursor::new(&train), &[], u64::MAX, 7_001)
                .unwrap();
            let wall = t.elapsed().as_secs_f64();
            assert_eq!(state(&lm), state(&serial));
            assert_eq!(
                lm.reader().bits_per_byte(&held).to_bits(),
                serial.reader().bits_per_byte(&held).to_bits()
            );
            let ph = lm.fold_phases();
            assert!(ph.batches > 0 && ph.partition > 0.0 && ph.accumulate > 0.0 && ph.link > 0.0);
            assert_eq!(ph.merge, 0.0);
            let sum = ph.read + ph.partition + ph.accumulate + ph.link + ph.free;
            assert!(sum <= wall, "phases {sum} s exceed the call's {wall} s");

            // A merge is the only thing that moves the merge clock.
            let mut other = TokenCountLM::with_capacity(order, 256, 16);
            other.fold_range(&t32, 0, 1_000);
            lm.merge(&other);
            assert!(lm.fold_phases().merge > 0.0);
            assert_eq!(lm.fold_phases().batches, ph.batches);

            // The batch path (`fold_batch_par`) records the same phases as the stream path: partition, free and
            // the batch count, not only accumulate and link.
            let positions: Vec<usize> = (0..t32.len()).collect();
            let mut batch = TokenCountLM::with_capacity(order, 256, 16);
            batch.fold_batch_par(&[(&t32[..], &positions[..])]);
            let bp = batch.fold_phases();
            assert!(bp.batches > 0 && bp.partition > 0.0 && bp.accumulate > 0.0 && bp.link > 0.0);
            assert_eq!(state(&batch), state(&serial));
        }

        /// The parallel drain (sharded link table, per-shard joins) is the serial fold: the same counts, the
        /// same link table and the same conflict count as `fold_range`, which joins one key at a time.
        #[test]
        fn parallel_drain_and_merge_equal_the_serial_fold() {
            let train = scaling_text(30_000, 11);
            let t32: Vec<u32> = train.iter().map(|&b| u32::from(b)).collect();
            let order = 6;
            let mut serial = TokenCountLM::with_capacity(order, 256, t32.len());
            serial.fold_range(&t32, 0, t32.len());
            let mut par = TokenCountLM::with_capacity(order, 256, t32.len());
            par.fold_ranges_par(&t32, &[(0, 12_000), (12_000, t32.len())]);
            assert_eq!(state(&par), state(&serial));
            // Merge of per-shard serial folds, in reverse order, via the parallel merge.
            let mut merged = TokenCountLM::with_capacity(order, 256, 16);
            for (s, e) in [(20_000usize, 30_000usize), (7_000, 20_000), (0, 7_000)] {
                let mut p = TokenCountLM::with_capacity(order, 256, 16);
                p.fold_range(&t32, s, e);
                merged.merge(&p);
            }
            assert_eq!(state(&merged).0, state(&serial).0);
            assert_eq!(state(&merged).1, state(&serial).1);
            assert_eq!(merged.link_conflicts(), 0);
            let held: Vec<u32> = scaling_text(2_000, 17)
                .iter()
                .map(|&b| u32::from(b))
                .collect();
            assert_eq!(
                merged.reader().bits_per_token(&held).to_bits(),
                serial.reader().bits_per_token(&held).to_bits()
            );
        }

        /// Duplicate `(context, token)` contributions sum in `i64` and saturate once; the old `i32` sum wrapped.
        #[test]
        fn lane_build_saturates_instead_of_overflowing() {
            let t = |k, t, c| Tri { k, t, c };
            let lane = Lane::build(vec![
                t(7, 1, i32::MAX),
                t(7, 1, i32::MAX),
                t(7, 1, 5),
                t(7, 2, 3),
                t(9, 1, 1),
            ]);
            assert_eq!(lane.get(7), Some(&[(1u32, i32::MAX), (2u32, 3)][..]));
            assert_eq!(lane.get(9), Some(&[(1u32, 1)][..]));
            assert_eq!(lane.get(8), None);
        }

        /// `into_reader` (frees the tables while freezing) reads exactly as `reader` does.
        #[test]
        fn into_reader_equals_reader_bit_for_bit() {
            let train = scaling_text(50_000, 21);
            let held = scaling_text(5_000, 23);
            for order in [1usize, 3, 6] {
                let mut lm = TokenCountLM::with_capacity(order, 256, 16);
                lm.fold_ranges_par_bytes(&train, &[(0, train.len())]);
                let want = lm.reader();
                let want_bits = want.bits_per_byte(&held);
                let want_size = want.size_bytes();
                let got = lm.into_reader();
                assert_eq!(got.bits_per_byte(&held).to_bits(), want_bits.to_bits());
                assert_eq!(got.size_bytes(), want_size, "order {order}");
            }
        }
        /// CSR spans pack into one `u64` with offsets far past `u32::MAX` (4.29e9) and round-trip.
        #[test]
        fn csr_span_offsets_exceed_u32() {
            for start in [
                0u64,
                1,
                u32::MAX as u64,
                u32::MAX as u64 + 1,
                5_000_000_000,
                (1u64 << 45) - 1,
            ] {
                for len in [0u64, 1, 255, (1 << LEN_BITS) - 1] {
                    let (s, l) = unpack_span(pack_span(start, len));
                    assert_eq!((s as u64, l as u64), (start, len));
                }
            }
        }

        // ────────────────────────────────────────────────────────────────────────────────────────
        // Residue: `Table::add` is the ℤ-group op, so it KEEPS a key whose running total returns to
        // 0. Four mutation paths can produce one — `merge`/`unfold` and `merge_any_order`/
        // `unfold_any_order` — and `signature()` filters `c != 0`, so residue is INVISIBLE to every
        // signature check. `reader()` did not filter, so the read was rebuilt from phantom entries.
        // ────────────────────────────────────────────────────────────────────────────────────────

        /// Number of residue (count-0) and negative entries — what `signature()` cannot see.
        #[cfg(test)]
        fn residue_count(m: &TokenCountLM) -> usize {
            m.shards
                .iter()
                .flat_map(|s| s.iter())
                .filter(|(_, &c)| c == 0)
                .count()
        }
        #[cfg(test)]
        fn negative_count(m: &TokenCountLM) -> usize {
            m.shards
                .iter()
                .flat_map(|s| s.iter())
                .filter(|(_, &c)| c < 0)
                .count()
        }

        /// The whole observable read surface, for bit-exact comparison: every `dist` over `probes`,
        /// the unigram floor, the KN discounts, and held-out bits/token.
        #[cfg(test)]
        fn read_surface(
            r: &Reader,
            probes: &[Vec<u32>],
            held: &[u32],
        ) -> (Vec<Vec<f64>>, Vec<f64>, (f64, f64, f64), f64) {
            (
                probes.iter().map(|c| r.dist(c)).collect(),
                r.floor.clone(),
                r.d,
                r.bits_per_token(held),
            )
        }

        /// `max_i |x_i − y_i|` — **NaN-propagating, deliberately**.
        ///
        /// This used to be `.fold(0f64, f64::max)`. `f64::max` returns the NON-NaN operand, so a NaN
        /// difference contributed *nothing* to the running maximum: had every probe gone NaN this
        /// would have returned `0.0` and every `assert_eq!(max_dist_diff(..), 0.0)` above would have
        /// certified bit-exactness **produced by total numerical destruction**. The instrument that
        /// checks for the bug must not be built out of the bug. A NaN anywhere is reported as NaN,
        /// which fails `assert_eq!(.., 0.0)` loudly.
        #[cfg(test)]
        fn max_dist_diff(x: &[Vec<f64>], y: &[Vec<f64>]) -> f64 {
            assert_eq!(
                x.len(),
                y.len(),
                "comparing read surfaces of different shape"
            );
            let mut m = 0f64;
            for (a, b) in x.iter().zip(y) {
                assert_eq!(a.len(), b.len(), "comparing dists of different vocab");
                for (p, q) in a.iter().zip(b) {
                    let d = (p - q).abs();
                    if d.is_nan() {
                        return f64::NAN;
                    }
                    if d > m {
                        m = d;
                    }
                }
            }
            m
        }

        #[cfg(test)]
        fn non_finite(x: &[Vec<f64>]) -> usize {
            x.iter()
                .flat_map(|v| v.iter())
                .filter(|p| !p.is_finite())
                .count()
        }

        /// Every dist must be a finite, strictly positive measure — not NaN, not negative mass.
        #[cfg(test)]
        fn assert_proper_measures(surface: &[Vec<f64>], probes: &[Vec<u32>]) {
            for (c, p) in probes.iter().zip(surface) {
                let s: f64 = p.iter().sum();
                assert!(
                    s.is_finite() && s > 0.0,
                    "dist({c:?}) must be a finite positive measure: {s}"
                );
                assert!(
                    p.iter().all(|&x| x.is_finite() && x >= 0.0),
                    "no NaN/negative mass at {c:?}"
                );
            }
        }

        /// A-side and B-side streams over a SHARED alphabet, so the two key sets overlap at low order
        /// and diverge at high order — the realistic shape, and the one where residue's continuation
        /// types land on contexts the A-only model genuinely uses.
        #[cfg(test)]
        fn ab_streams() -> (Vec<u32>, Vec<u32>, Vec<Vec<u32>>, Vec<u32>) {
            let a_ids: Vec<u32> = [1u32, 2, 3, 4, 5, 1, 2, 3, 6, 7, 1, 2, 3, 4, 8, 2, 3].repeat(15);
            let b_ids: Vec<u32> = [4u32, 5, 6, 2, 9, 4, 5, 7, 3, 1, 4, 5, 6, 2, 8, 9, 1].repeat(15);
            let probes: Vec<Vec<u32>> = vec![
                vec![1, 2, 3, 4, 5, 1],
                vec![2, 3, 6, 7, 1, 2],
                vec![1, 2, 3, 4],
                vec![2, 3],
                vec![3],
                vec![4, 5, 6, 2, 9, 4],
                vec![4, 5, 7, 3],
                vec![9, 1, 4],
                vec![],
            ];
            let held: Vec<u32> = [1u32, 2, 3, 4, 5, 1, 2, 3, 6, 7, 1, 2, 3, 4, 8].to_vec();
            (a_ids, b_ids, probes, held)
        }

        /// **Exact unlearning must hold in the READ, not just the ledger.** `merge(B); unfold(B)` must
        /// return the `Reader` — every `dist`, the floor, the discounts and held-out bits/token — to
        /// bit-identical values, in the realistic case where B contributed keys A never had.
        ///
        /// Regression for: `reader()` iterated the count-0 residue keys, ticking `uni`/`cont`/`dist`
        /// for observations that no longer exist. The counts restored bit-exactly (and `signature()`
        /// filters `c != 0`, so it reported success); the predictions did not.
        #[test]
        fn unfold_read_is_exact_disjoint_keys() {
            // Deliberately DISJOINT token alphabets so every key B contributes is one A never had.
            let a_ids: Vec<u32> = [1u32, 2, 3, 4, 5, 2, 3, 6, 1, 2, 3, 4, 7, 8, 2, 3].repeat(12);
            let b_ids: Vec<u32> =
                [100u32, 101, 102, 103, 104, 101, 102, 105, 100, 101, 102].repeat(12);
            let probes: Vec<Vec<u32>> = vec![
                vec![1, 2, 3, 4, 5, 2],
                vec![2, 3, 4, 7, 8, 2],
                vec![1, 2, 3],
                vec![2, 3],
                vec![100, 101, 102, 103, 104, 101],
                vec![100, 101, 102],
            ];
            let held: Vec<u32> = [1u32, 2, 3, 4, 5, 2, 3, 6, 1, 2, 3, 4].to_vec();

            let mut a = TokenCountLM::new(6, 256);
            a.fold(&a_ids);
            let sig_before = a.signature();
            let base = read_surface(&a.reader(), &probes, &held);

            let mut b = TokenCountLM::new(6, 256);
            b.fold(&b_ids);

            a.merge(&b);
            // ── TEETH: the merged read must genuinely MOVE, else "restores" proves nothing. ──
            let merged = read_surface(&a.reader(), &probes, &held);
            let moved = max_dist_diff(&base.0, &merged.0);
            assert!(
                moved > 1e-3,
                "the merge must perturb the read for this test to have teeth: {moved:e}"
            );

            a.unfold(&b);
            assert_eq!(
                a.signature(),
                sig_before,
                "the ledger restores (this part already worked)"
            );
            // ── TEETH: residue must actually exist, else the disjoint case isn't being exercised. ──
            let residue = residue_count(&a);
            assert!(
                residue > 0,
                "no zero-count residue ⇒ key sets were not disjoint; test is vacuous"
            );
            println!(
            "unfold_read_is_exact_disjoint_keys: residue={residue} merge moved dist by {moved:.3e}"
        );

            let after = read_surface(&a.reader(), &probes, &held);
            assert_eq!(
                max_dist_diff(&base.0, &after.0),
                0.0,
                "every dist bit-identical after unfold"
            );
            assert_eq!(
                non_finite(&after.0),
                0,
                "no NaN/inf may survive into the read"
            );
            assert_eq!(
                base.1, after.1,
                "the KN floor must be bit-identical after unfold"
            );
            assert_eq!(
                base.2, after.2,
                "the KN discounts must be bit-identical after unfold"
            );
            assert_eq!(
                base.3, after.3,
                "held-out bits/token bit-identical: {} vs {}",
                base.3, after.3
            );
            assert_proper_measures(&after.0, &probes);
        }

        /// The same guarantee on a PARTITION merge (overlapping keys, shared alphabet) and across
        /// repeated merge/unfold cycles — residue must never accumulate into the read.
        #[test]
        fn unfold_read_is_exact_overlapping_and_repeated() {
            let (a_ids, b_ids, probes, held) = ab_streams();
            let stream: Vec<u32> = a_ids.iter().chain(&b_ids).copied().collect();
            let half = stream.len() / 2;
            let (mut a, mut b) = (TokenCountLM::new(5, 16), TokenCountLM::new(5, 16));
            a.fold_range(&stream, 0, half);
            b.fold_range(&stream, half, stream.len());
            let base = read_surface(&a.reader(), &probes, &held);

            a.merge(&b);
            let moved = max_dist_diff(&base.0, &read_surface(&a.reader(), &probes, &held).0);
            assert!(moved > 1e-3, "the merge must perturb the read: {moved:e}");
            a.unfold(&b);
            let residue = residue_count(&a);
            assert!(residue > 0, "residue present (non-vacuous)");

            for _ in 0..3 {
                a.merge(&b);
                a.unfold(&b);
            }
            println!(
            "unfold_read_is_exact_overlapping_and_repeated: residue={} after 4 cycles, merge moved dist by {moved:.3e}",
            residue_count(&a)
        );
            let after = read_surface(&a.reader(), &probes, &held);
            assert_eq!(
                max_dist_diff(&base.0, &after.0),
                0.0,
                "dist bit-identical after 4 merge/unfold cycles"
            );
            assert_eq!(
                non_finite(&after.0),
                0,
                "no NaN/inf may survive into the read"
            );
            assert_eq!(base.1, after.1, "floor bit-identical");
            assert_eq!(base.2, after.2, "discounts bit-identical");
            assert_eq!(base.3, after.3, "bits/token bit-identical");
            assert_proper_measures(&after.0, &probes);
        }

        /// **The commercial claim, end to end, in `modelfold/examples/exact_erasure.rs`'s own shape:**
        /// one model folds A *and* B directly, then unfolds an independently built B-only block; the
        /// control is an **independently built A-only model**, not a snapshot of this one.
        ///
        /// This shape is strictly harder than `merge`+`unfold`, and it is the one the erasure example
        /// actually runs. `merge` never copies `other.link`, so after a merge the residue keys have no
        /// continuation link and their phantom types all pile onto the unqueried `prev = 0` lane. Fold
        /// B *directly* and the links are real, so the phantom continuation types land on exactly the
        /// contexts the A-only model reads — measured 8.78e-1 max|dist diff| with only the first pass
        /// of `reader()` filtered, which is what proved the second pass needs the guard too.
        #[test]
        fn unlearning_equals_never_having_seen_it() {
            let (a_ids, b_ids, probes, held) = ab_streams();

            // The control: A alone, built from scratch. Never saw B in any form.
            let mut only_a = TokenCountLM::new(6, 16);
            only_a.fold(&a_ids);
            let pristine = read_surface(&only_a.reader(), &probes, &held);

            // The deployed model: folded A and B, then the B block subtracted back out.
            let mut deployed = TokenCountLM::new(6, 16);
            deployed.fold(&a_ids);
            deployed.fold(&b_ids);
            // ── TEETH: having B folded in must genuinely move the read. ──
            let with_b = read_surface(&deployed.reader(), &probes, &held);
            let moved = max_dist_diff(&pristine.0, &with_b.0);
            assert!(
                moved > 1e-3,
                "folding B must perturb the read for this test to have teeth: {moved:e}"
            );

            let mut block = TokenCountLM::new(6, 16);
            block.fold(&b_ids);
            deployed.unfold(&block);

            assert_eq!(
                deployed.signature(),
                only_a.signature(),
                "the ledger restores"
            );
            // ── TEETH: residue must exist. `signature()` filters `c != 0`, so the equality above is
            // blind to it — which is precisely why the signature half of the claim could pass while
            // the forecast half did not. ──
            let residue = residue_count(&deployed);
            assert!(
                residue > 0,
                "no residue ⇒ B contributed no new keys; test is vacuous"
            );
            println!(
            "unlearning_equals_never_having_seen_it: residue={residue}, folding B moved dist by {moved:.3e}"
        );

            let unlearned = read_surface(&deployed.reader(), &probes, &held);
            assert_eq!(
                max_dist_diff(&pristine.0, &unlearned.0),
                0.0,
                "unlearned == never-seen, in dist"
            );
            assert_eq!(
                non_finite(&unlearned.0),
                0,
                "no NaN/inf may survive into the read"
            );
            assert_eq!(
                pristine.1, unlearned.1,
                "unlearned == never-seen, in the unigram floor"
            );
            assert_eq!(
                pristine.2, unlearned.2,
                "unlearned == never-seen, in the discounts"
            );
            assert_eq!(
                pristine.3, unlearned.3,
                "unlearned == never-seen, in bits/token"
            );
            assert_proper_measures(&unlearned.0, &probes);

            // B's OWN text must score exactly as it did before B was ever seen — the erasure claim's
            // sharpest form, and where the all-residue context (`ftot == 0` ⇒ `gamma = inf`) bites.
            assert_eq!(
                only_a.reader().bits_per_token(&b_ids),
                deployed.reader().bits_per_token(&b_ids),
                "B's own text must be as surprising as it was before B was ever folded"
            );
            assert!(
            deployed.reader().bits_per_token(&b_ids).is_finite(),
            "bits/token on the erased text must stay finite — a NaN scores ~99.66 bits silently"
        );
        }

        /// **The order-free mutation pair.** `merge_any_order`/`unfold_any_order` are two more
        /// residue producers, and the lower-order model contributes keys at orders the taller model
        /// never wrote — so the residue lands in the unigram floor and the continuation lane both.
        #[test]
        fn unfold_any_order_read_is_exact() {
            let (a_ids, b_ids, probes, held) = ab_streams();

            let mut a = TokenCountLM::new(6, 16);
            a.fold(&a_ids);
            let sig_before = a.signature();
            let base = read_surface(&a.reader(), &probes, &held);

            // A SHORTER order than `a` — the whole point of the `_any_order` pair. `merge_any_order`
            // takes `order = max(6, 3) = 6`, so the read's top order is unchanged and the comparison
            // against `base` is meaningful.
            let mut b = TokenCountLM::new(3, 16);
            b.fold(&b_ids);

            a.merge_any_order(&b);
            assert_eq!(a.order(), 6, "merge_any_order keeps the taller ceiling");
            let moved = max_dist_diff(&base.0, &read_surface(&a.reader(), &probes, &held).0);
            assert!(
                moved > 1e-3,
                "merge_any_order must perturb the read: {moved:e}"
            );

            a.unfold_any_order(&b);
            assert_eq!(
                a.signature(),
                sig_before,
                "the ledger restores across the any-order pair"
            );
            let residue = residue_count(&a);
            assert!(residue > 0, "residue present (non-vacuous)");
            println!(
                "unfold_any_order_read_is_exact: residue={residue} merge moved dist by {moved:.3e}"
            );

            let after = read_surface(&a.reader(), &probes, &held);
            assert_eq!(
                max_dist_diff(&base.0, &after.0),
                0.0,
                "dist bit-identical after any-order round trip"
            );
            assert_eq!(
                non_finite(&after.0),
                0,
                "no NaN/inf may survive into the read"
            );
            assert_eq!(base.1, after.1, "floor bit-identical");
            assert_eq!(base.2, after.2, "discounts bit-identical");
            assert_eq!(base.3, after.3, "bits/token bit-identical");
            assert_proper_measures(&after.0, &probes);
        }

        /// Over-unfolding (removing counts that were never folded in) drives entries NEGATIVE. Those
        /// are not observations either: the read must stay a finite positive measure rather than
        /// divide `kn_refine_sparse`'s `ftot` through zero. Measured pre-fix: a dist summing to
        /// −6.25e-2, which is not a measure at all.
        ///
        /// Covers both over-unfolding paths — `unfold` and `unfold_any_order`.
        #[test]
        fn negative_counts_do_not_poison_the_read() {
            // DISJOINT alphabets, so over-unfolding drives only B's keys negative and leaves every
            // one of A's observations intact — which is what makes "must not move A's read" a sound
            // claim rather than an over-reach. (With a shared alphabet, unfolding counts that were
            // never folded legitimately drives A's own shared keys negative, and A's read genuinely
            // changes; that case is covered by the proper-measure assertions alone.)
            let a_ids: Vec<u32> = [1u32, 2, 3, 4, 5, 2, 3, 6, 1, 2, 3, 4, 7, 8, 2, 3].repeat(12);
            let b_ids: Vec<u32> =
                [100u32, 101, 102, 103, 104, 101, 102, 105, 100, 101, 102].repeat(12);
            let probes: Vec<Vec<u32>> = vec![
                vec![1, 2, 3, 4, 5, 2],
                vec![2, 3, 4, 7, 8, 2],
                vec![1, 2, 3],
                vec![2, 3],
                // B's OWN contexts — the ones actually carrying the negative counts.
                vec![100, 101, 102, 103, 104, 101],
                vec![100, 101, 102],
                vec![101, 102],
                vec![100],
            ];
            let held: Vec<u32> = [1u32, 2, 3, 4, 5, 2, 3, 6, 1, 2, 3, 4].to_vec();

            let mut b = TokenCountLM::new(6, 256);
            b.fold(&b_ids);
            let mut b_short = TokenCountLM::new(3, 256);
            b_short.fold(&b_ids);

            for (name, use_any_order) in [("unfold", false), ("unfold_any_order", true)] {
                let mut a = TokenCountLM::new(6, 256);
                a.fold(&a_ids);
                let baseline = read_surface(&a.reader(), &probes, &held);
                if use_any_order {
                    a.unfold_any_order(&b_short); // never merged — b's keys land at −1, −2, …
                } else {
                    a.unfold(&b); // never merged
                }
                let neg = negative_count(&a);
                assert!(neg > 0, "{name}: negatives present (non-vacuous)");
                println!("negative_counts_do_not_poison_the_read[{name}]: {neg} negative entries");

                let after = read_surface(&a.reader(), &probes, &held);
                assert_eq!(non_finite(&after.0), 0, "{name}: no NaN/inf in the read");
                assert_proper_measures(&after.0, &probes);
                assert!(
                    after.3.is_finite(),
                    "{name}: bits/token stays finite: {}",
                    after.3
                );
                // A negative multiplicity is not an observation, so the read must be exactly the read
                // of the observations that remain — which here are all of A's, untouched.
                assert_eq!(
                    max_dist_diff(&baseline.0, &after.0),
                    0.0,
                    "{name}: unfolding what was never folded must not move A's read"
                );
                assert_eq!(baseline.1, after.1, "{name}: floor unmoved");
                assert_eq!(baseline.3, after.3, "{name}: bits/token unmoved");
            }
        }

        /// The guard must not change the read of a model that has no residue at all — no existing
        /// benchmark number may move.
        #[test]
        fn residue_free_models_read_identically() {
            let (a_ids, _, probes, held) = ab_streams();
            let mut a = TokenCountLM::new(6, 16);
            a.fold(&a_ids);
            assert_eq!(
                residue_count(&a),
                0,
                "a freshly folded model has no residue"
            );
            assert_eq!(
                negative_count(&a),
                0,
                "a freshly folded model has no negatives"
            );
            let s = read_surface(&a.reader(), &probes, &held);
            assert_proper_measures(&s.0, &probes);
            assert!(
                s.3 > 0.0 && s.3.is_finite(),
                "bits/token is a real number: {}",
                s.3
            );
        }

        // ────────────────────────────────────────────────────────────────────────────────────────
        // LINK: `merge` fused the COUNTS and dropped `other.link`. The counts are the ledger; the
        // link is what turns a count into a READ (it is the only record of which order-`o-1` context
        // an order-`o` context backs off to, and `reader()`'s continuation pass is built entirely out
        // of it). So a merged model had identical counts, an identical `signature()` — and every
        // merged-in key resolving its continuation to the unqueried `prev = 0` lane.
        // ────────────────────────────────────────────────────────────────────────────────────────

        /// **The pre-fix `merge`, preserved as a control.** Byte-for-byte the old body: fuse the
        /// count shards, take the taller order, touch no link. Every link test below asserts that
        /// THIS produces a different read from the fixed merge — so "the merged read matches the
        /// direct fold" is a claim with teeth rather than a tautology about an inert field.
        #[cfg(test)]
        fn merge_counts_only(dst: &mut TokenCountLM, src: &TokenCountLM) {
            for (d, s) in dst.shards.iter_mut().zip(src.shards.iter()) {
                let mut copy: Flat = Table::coordinate_with_capacity(s.len());
                for (k, &c) in s.iter() {
                    copy.add(k, c);
                }
                d.fuse(copy, |a, b| a + b);
            }
            dst.order = dst.order.max(src.order);
        }

        /// **`fold(A) ⊕ fold(B) == fold(A∪B)` must hold of the READ, not only of the counts.**
        ///
        /// The degenerate-but-sharpest case: `B` is empty, so `y.merge(&x)` must reproduce `x` itself
        /// — same counts, same signature, and the same reader down to the last bit. Pre-fix the
        /// signatures matched exactly while `max|dist diff|` was 2.9e-1 and held-out bits/token moved
        /// +427%, because `x`'s links stayed behind in `x`.
        #[test]
        fn merge_copies_link_so_the_merged_read_matches_the_direct_fold() {
            let (a_ids, _, probes, held) = ab_streams();
            let mut x = TokenCountLM::new(6, 16);
            x.fold(&a_ids);
            let direct = read_surface(&x.reader(), &probes, &held);

            // ── TEETH: the pre-fix merge, run here. If dropping the link did not move the read, the
            // equality asserted below would be vacuous. ──
            let mut bug = TokenCountLM::new(6, 16);
            merge_counts_only(&mut bug, &x);
            assert_eq!(
                bug.signature(),
                x.signature(),
                "the counts already matched without the link — which is exactly why signature() \
             could not see this bug"
            );
            let bugged = read_surface(&bug.reader(), &probes, &held);
            let blind = max_dist_diff(&direct.0, &bugged.0);
            assert!(
            blind > 1e-3,
            "TEETH: a link-less merge must read differently, else this test proves nothing: {blind:e}"
        );

            let mut y = TokenCountLM::new(6, 16);
            y.merge(&x);
            let merged = read_surface(&y.reader(), &probes, &held);
            println!(
                "merge: link-less max|dist diff|={:.6e} bits/token {:.6} -> {:.6} ({:+.1}%) | \
             with link max|dist diff|={:.6e} bits/token {:.6}",
                blind,
                direct.3,
                bugged.3,
                100.0 * (bugged.3 - direct.3) / direct.3,
                max_dist_diff(&direct.0, &merged.0),
                merged.3
            );

            assert_eq!(
                y.signature(),
                x.signature(),
                "the ledger merges (this part already worked)"
            );
            assert_eq!(
                y.link_conflicts(),
                0,
                "no ambiguous link may arise merging a model into empty"
            );
            assert_eq!(
                y.link_signature(),
                x.link_signature(),
                "the link merges too"
            );
            assert_eq!(
                max_dist_diff(&direct.0, &merged.0),
                0.0,
                "every dist bit-identical to the direct fold"
            );
            assert_eq!(non_finite(&merged.0), 0, "no NaN/inf in the merged read");
            assert_eq!(direct.1, merged.1, "unigram floor bit-identical");
            assert_eq!(direct.2, merged.2, "KN discounts bit-identical");
            assert_eq!(
                direct.3, merged.3,
                "held-out bits/token bit-identical: {} vs {}",
                direct.3, merged.3
            );
            assert_proper_measures(&merged.0, &probes);
        }

        /// The same guarantee for [`TokenCountLM::merge_any_order`], where there is no single direct
        /// fold to compare against (the two sides wrote different order ceilings by construction), so
        /// the claim is the monoid law itself: `∅ ⊕ A ⊕ B == A ⊕ B == B ⊕ A`, in the READ.
        #[test]
        fn merge_any_order_copies_link_and_is_order_free_in_the_read() {
            let (a_ids, b_ids, probes, held) = ab_streams();
            let build = |order: usize, ids: &[u32]| {
                let mut m = TokenCountLM::new(order, 16);
                m.fold(ids);
                m
            };

            // Reference: A folded directly (its links are real), B merged in on top.
            let mut reference = build(6, &a_ids);
            reference.merge_any_order(&build(3, &b_ids));
            let reference_surface = read_surface(&reference.reader(), &probes, &held);

            // ── TEETH: the pre-fix path — A direct, B's link dropped. ──
            let mut bug = build(6, &a_ids);
            merge_counts_only(&mut bug, &build(3, &b_ids));
            let bugged = read_surface(&bug.reader(), &probes, &held);
            let blind = max_dist_diff(&reference_surface.0, &bugged.0);
            assert!(
                blind > 1e-3,
                "TEETH: dropping B's link must move the read: {blind:e}"
            );

            // Accumulate into an EMPTY model — neither side folded here, so both links must arrive
            // by merge alone.
            let mut ab = TokenCountLM::new(1, 16);
            ab.merge_any_order(&build(6, &a_ids));
            ab.merge_any_order(&build(3, &b_ids));
            assert_eq!(ab.order(), 6, "merge_any_order keeps the taller ceiling");
            let ab_surface = read_surface(&ab.reader(), &probes, &held);

            // …and in the opposite order. A commutative monoid owes the same READ either way.
            let mut ba = TokenCountLM::new(1, 16);
            ba.merge_any_order(&build(3, &b_ids));
            ba.merge_any_order(&build(6, &a_ids));
            let ba_surface = read_surface(&ba.reader(), &probes, &held);

            println!(
            "merge_any_order: link-less max|dist diff|={:.6e} bits/token {:.6} -> {:.6} ({:+.1}%) | \
             with link max|dist diff|={:.6e} bits/token {:.6}",
            blind,
            reference_surface.3,
            bugged.3,
            100.0 * (bugged.3 - reference_surface.3) / reference_surface.3,
            max_dist_diff(&reference_surface.0, &ab_surface.0),
            ab_surface.3
        );

            assert_eq!(ab.signature(), reference.signature(), "the ledger merges");
            assert_eq!(ab.link_conflicts(), 0, "no ambiguous link in this key set");
            assert_eq!(
                ab.link_signature(),
                reference.link_signature(),
                "the link merges"
            );
            assert_eq!(
                max_dist_diff(&reference_surface.0, &ab_surface.0),
                0.0,
                "∅⊕A⊕B reads as A⊕B"
            );
            assert_eq!(
                reference_surface.3, ab_surface.3,
                "bits/token bit-identical"
            );
            assert_eq!(
                max_dist_diff(&ab_surface.0, &ba_surface.0),
                0.0,
                "A⊕B reads as B⊕A"
            );
            assert_eq!(ab_surface.3, ba_surface.3, "bits/token order-free");
            assert_eq!(
                ab.link_signature(),
                ba.link_signature(),
                "the link is order-free"
            );
            assert_eq!(
                non_finite(&ab_surface.0),
                0,
                "no NaN/inf in the merged read"
            );
            assert_proper_measures(&ab_surface.0, &probes);
        }

        /// **The multi-shard case — the one `doclaynet_fold` actually runs.** A corpus is split into
        /// N disjoint position ranges, each folded into its own model, and the shards merged. Every
        /// context still reaches into the full buffer, so the union of the shards IS the whole fold:
        /// the merged model must be bit-identical to a single direct fold, in the read, in any merge
        /// order.
        #[test]
        fn multi_shard_merge_reads_identically_to_one_direct_fold() {
            let (a_ids, b_ids, probes, held) = ab_streams();
            let stream: Vec<u32> = a_ids.iter().chain(&b_ids).copied().collect();
            const N: usize = 5;
            let bounds: Vec<usize> = (0..=N).map(|i| i * stream.len() / N).collect();

            let mut full = TokenCountLM::new(5, 16);
            full.fold(&stream);
            let direct = read_surface(&full.reader(), &probes, &held);

            let shard = |i: usize| {
                let mut m = TokenCountLM::new(5, 16);
                m.fold_range(&stream, bounds[i], bounds[i + 1]);
                m
            };

            // ── TEETH: the pre-fix multi-shard merge. ──
            let mut bug = TokenCountLM::new(5, 16);
            for i in 0..N {
                merge_counts_only(&mut bug, &shard(i));
            }
            let bugged = read_surface(&bug.reader(), &probes, &held);
            let blind = max_dist_diff(&direct.0, &bugged.0);
            assert!(
                blind > 1e-3,
                "TEETH: a link-less shard merge must move the read: {blind:e}"
            );

            let mut asc = TokenCountLM::new(5, 16);
            for i in 0..N {
                asc.merge(&shard(i));
            }
            let asc_surface = read_surface(&asc.reader(), &probes, &held);

            // Merged back to front — same monoid, same read.
            let mut desc = TokenCountLM::new(5, 16);
            for i in (0..N).rev() {
                desc.merge(&shard(i));
            }
            let desc_surface = read_surface(&desc.reader(), &probes, &held);

            println!(
                "multi-shard (N={N}): link-less max|dist diff|={:.6e} bits/token {:.6} -> {:.6} \
             ({:+.1}%) | with link max|dist diff|={:.6e} bits/token {:.6}",
                blind,
                direct.3,
                bugged.3,
                100.0 * (bugged.3 - direct.3) / direct.3,
                max_dist_diff(&direct.0, &asc_surface.0),
                asc_surface.3
            );

            assert_eq!(
                asc.signature(),
                full.signature(),
                "the ledger unions (this part already worked)"
            );
            assert_eq!(asc.link_conflicts(), 0, "no ambiguous link in this key set");
            assert_eq!(
                asc.link_signature(),
                full.link_signature(),
                "the link unions"
            );
            assert_eq!(
                max_dist_diff(&direct.0, &asc_surface.0),
                0.0,
                "⊕shards reads as the whole fold"
            );
            assert_eq!(direct.1, asc_surface.1, "unigram floor bit-identical");
            assert_eq!(direct.2, asc_surface.2, "KN discounts bit-identical");
            assert_eq!(
                direct.3, asc_surface.3,
                "bits/token bit-identical: {} vs {}",
                direct.3, asc_surface.3
            );
            assert_eq!(
                max_dist_diff(&asc_surface.0, &desc_surface.0),
                0.0,
                "merge order cannot matter"
            );
            assert_eq!(asc_surface.3, desc_surface.3, "bits/token order-free");
            assert_eq!(
                non_finite(&asc_surface.0),
                0,
                "no NaN/inf in the merged read"
            );
            assert_proper_measures(&asc_surface.0, &probes);
        }

        /// A merged model must stay exactly unfoldable — the link union must not disturb the residue
        /// path the previous fix established. `∅ ⊕ A ⊕ B ⊖ B` reads as `A` alone.
        #[test]
        fn merge_then_unfold_still_reads_as_the_survivor() {
            let (a_ids, b_ids, probes, held) = ab_streams();
            let mut a = TokenCountLM::new(6, 16);
            a.fold(&a_ids);
            let pristine = read_surface(&a.reader(), &probes, &held);
            let mut b = TokenCountLM::new(6, 16);
            b.fold(&b_ids);

            let mut m = TokenCountLM::new(6, 16);
            m.merge(&a);
            m.merge(&b);
            let moved = max_dist_diff(&pristine.0, &read_surface(&m.reader(), &probes, &held).0);
            assert!(
                moved > 1e-3,
                "TEETH: merging B must perturb the read: {moved:e}"
            );
            m.unfold(&b);

            assert_eq!(m.signature(), a.signature(), "the ledger restores");
            assert!(residue_count(&m) > 0, "residue present (non-vacuous)");
            let after = read_surface(&m.reader(), &probes, &held);
            println!(
                "merge_then_unfold: merging B moved dist by {moved:.3e}, residue={}, \
             B's link entries left inert",
                residue_count(&m)
            );
            assert_eq!(
                max_dist_diff(&pristine.0, &after.0),
                0.0,
                "⊕A⊕B⊖B reads as A"
            );
            assert_eq!(pristine.3, after.3, "bits/token bit-identical");
            assert_eq!(non_finite(&after.0), 0, "no NaN/inf in the read");
            assert_proper_measures(&after.0, &probes);
        }

        // ────────────────────────────────────────────────────────────────────────────────────────
        // NaN LAUNDERING. `f64::max` returns the NON-NaN operand. Used as a clamp it turns a NaN
        // into a plausible number; used as a max-reduction it drops the NaN entirely. Both forms sat
        // in this file's verification path — the metric AND the instrument that checks the metric.
        // ────────────────────────────────────────────────────────────────────────────────────────

        /// **The instrument must not be built out of the bug it looks for.**
        ///
        /// [`max_dist_diff`] backs every `assert_eq!(.., 0.0)` above. Written as
        /// `.fold(0f64, f64::max)` — the form still live in `modelfold/examples/exact_erasure.rs` and
        /// `castfold/examples/unlearn.rs` — it reports `0.0` when *every* compared value is NaN, i.e.   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
        /// it certifies perfect exactness produced by total numerical destruction. This test asserts
        /// the replacement propagates, and pins the old idiom's answer beside it so the difference is
        /// a measurement rather than a claim.
        #[test]
        fn the_exactness_instrument_cannot_launder_nan() {
            let broken = vec![vec![f64::NAN, 0.5], vec![f64::NAN, f64::NAN]];
            let good = vec![vec![0.25, 0.5], vec![0.25, 0.75]];

            let old_idiom: f64 = broken
                .iter()
                .zip(&good)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(p, q)| (p - q).abs()))
                .fold(0f64, f64::max);
            assert_eq!(
            old_idiom, 0.0,
            "the replaced idiom reports PERFECT agreement between an all-NaN surface and a real \
             one — this is the bug, measured"
        );

            assert!(
                max_dist_diff(&broken, &good).is_nan(),
                "the instrument in use must report NaN, not 0.0"
            );
            assert_eq!(
                non_finite(&broken),
                3,
                "and `non_finite` counts what the max reduction drops"
            );
            // Unchanged on well-behaved input — the fix must not move any existing comparison.
            assert_eq!(max_dist_diff(&good, &good), 0.0);
            assert_eq!(
                max_dist_diff(&good, &vec![vec![0.25, 0.5], vec![0.25, 0.5]]),
                0.25
            );
        }

        /// **`bits_per_token` must not clamp its way to a quotable number.**
        ///
        /// A reader whose floor gives a token zero mass is not a model anyone should get a score
        /// from. `-p.max(1e-30).log2()` scored it `≈99.66` bits — finite, printable, and wrong in a
        /// way no downstream check could see. Taking the log directly returns `+inf`.
        #[test]
        fn bits_per_token_reports_a_broken_read_instead_of_scoring_it() {
            // Token 0 carries no floor mass and no context attests it ⇒ P(0 | anything) == 0.
            let r = Reader {
                dist: Lane::build(Vec::new()),
                cont: Lane::build(Vec::new()),
                floor: vec![0.0, 1.0],
                floor_argmax: 1,
                d: (0.75, 0.75, 0.75),
                order: 2,
                vocab: 2,
            };
            assert_eq!(
                r.prob(&[1], 0),
                0.0,
                "the read genuinely assigns zero mass (non-vacuous)"
            );

            let bits = r.bits_per_token(&[1, 0, 1]);
            let laundered = -(0f64.max(1e-30)).log2();
            assert!(
                (laundered - 99.6578).abs() < 1e-3,
                "the replaced clamp scored a zero/NaN probability at {laundered} bits"
            );
            assert!(
                bits.is_infinite() && bits > 0.0,
                "an impossible token must cost infinite bits, not {laundered:.2}: got {bits}"
            );

            // A real model is untouched: the clamp was dead code on every correct read.
            let mut lm = TokenCountLM::new(4, 8);
            lm.fold(&[1u32, 2, 3, 1, 2, 3, 1, 2, 3]);
            let b = lm.reader().bits_per_token(&[1, 2, 3, 1, 2, 3]);
            assert!(
                b.is_finite() && b > 0.0,
                "a well-formed read still scores a real number: {b}"
            );
        }

        #[test]
        fn merge_unfold_exact() {
            let ids = [5u32, 1, 2, 3, 1, 2, 4, 1, 2, 3];
            let mut full = TokenCountLM::new(4, 8);
            full.fold(&ids);
            let half = ids.len() / 2;
            let (mut a, mut b) = (TokenCountLM::new(4, 8), TokenCountLM::new(4, 8));
            a.fold_range(&ids, 0, half);
            b.fold_range(&ids, half, ids.len());
            let mut m = TokenCountLM::new(4, 8);
            m.merge(&a);
            m.merge(&b);
            assert_eq!(
                m.signature(),
                full.signature(),
                "A⊕B must equal the union fold"
            );
            m.unfold(&b);
            assert_eq!(m.signature(), a.signature(), "⊖B must revert to A exactly");
        }

        /// `decay` mirrors `Song.Allostasis.maintain`'s proved properties on the real count table:
        /// bounded (total mass strictly drops under a sub-unity ratio, mirroring
        /// `maintain_lt_threshold`), proportional (relative counts survive, mirroring
        /// `maintain_accumulate_comm`'s "structure preserved" content), and a no-op at `num == den`
        /// (mirroring `maintain_idempotent`'s "nothing left to do" fixed point).
        #[test]
        fn decay_is_bounded_and_proportional() {
            let ids = [1u32, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 4];
            let mut lm = TokenCountLM::new(2, 8);
            lm.fold(&ids);
            let (total_before, _) = lm.signature();
            assert!(total_before > 0);

            // Halving should strictly shrink total mass (bounded).
            lm.decay(1, 2);
            let (total_half, _) = lm.signature();
            assert!(
                total_half > 0 && total_half < total_before,
                "decay must shrink total mass"
            );

            // num == den is a no-op.
            let mut lm2 = TokenCountLM::new(2, 8);
            lm2.fold(&ids);
            let before = lm2.signature();
            lm2.decay(1, 1);
            assert_eq!(
                lm2.signature(),
                before,
                "decay(1,1) must be a no-op, mirroring maintain_idempotent's fixed point"
            );

            // num == 0 clears every count.
            let mut lm3 = TokenCountLM::new(2, 8);
            lm3.fold(&ids);
            lm3.decay(0, 1);
            assert_eq!(lm3.signature().0, 0, "decay(0, den) must clear all mass");
        }

        /// **Regression test for the truncation bug**: a `count == 1` entry (the overwhelming
        /// majority of entries in any high-order table, per `prune`'s own doc comment) must survive
        /// an ordinary decay pass at `num < den` — round-to-nearest, not truncate-toward-zero. This
        /// failed silently before the fix (`1 * 9 / 10 == 0` under plain integer division), measured
        /// as a 2-3x MASE regression on short, singleton-dominated series in `gift_eval`'s A/B run.
        #[test]
        fn decay_does_not_erase_singleton_counts() {
            let mut lm = TokenCountLM::new(1, 8);
            lm.fold(&[1, 2]); // exactly one (order-1) observation of token 2 following token 1
            let (before, _) = lm.signature();
            assert!(before > 0);
            lm.decay(9, 10); // 10% decay, same ratio the regression was measured at
            let (after, _) = lm.signature();
            assert_eq!(
                before, after,
                "a count of 1 must survive a 10% decay pass, not be truncated to 0"
            );
        }

        /// [`decay_below_order`] must leave every entry above `max_order` completely untouched —
        /// this is the primitive `gift_eval`'s heterogeneous (order-dependent) maintenance composes
        /// with [`prune`] on: decay owns the low orders, `prune` owns the high ones, and neither
        /// should silently also touch the other's depth.
        #[test]
        fn decay_below_order_leaves_higher_orders_untouched() {
            let mut lm = TokenCountLM::new(2, 8);
            lm.fold(&[1, 2, 3, 1, 2, 3, 1, 2, 4]); // builds both order-1 and order-2 entries
            let before = lm.signature();
            let touched = lm.decay_below_order(1, 2, 0); // max_order=0: no real order is <= 0, so nothing decays
            assert_eq!(
                touched, 0,
                "max_order below every real order must decay nothing"
            );
            assert_eq!(
                lm.signature(),
                before,
                "signature unchanged when decay_below_order touches nothing"
            );
        }

        #[test]
        fn read_is_sane() {
            let mut lm = TokenCountLM::new(4, 8);
            lm.fold(&[1, 2, 3, 1, 2, 3, 1, 2, 3]);
            let r = lm.reader();
            let p = r.dist(&[1, 2]);
            let s: f64 = p.iter().sum();
            assert!(
                (s - 1.0).abs() < 1e-6 || s < 1.0 + 1e-6,
                "dist sums to ~1: {s}"
            );
            assert_eq!(
                r.argmax(&[1, 2]),
                3,
                "the repeated context should predict the repeated token"
            );
            let bits = r.bits_per_token(&[1, 2, 3, 1, 2, 3]);
            assert!(bits > 0.0 && bits < 4.0, "bits/token in (0,4): {bits}");
            let gen = r.generate(&[1, 2], 4);
            assert_eq!(gen.len(), 6);
            assert!(gen.iter().all(|&t| t < 8));
        }

        /// **Regression test for the landed bug**: `predict_balanced` must fall back to `floor_argmax`
        /// (the actual majority/unigram-mode token, what bare `argmax` falls back to) when nothing is
        /// attested — NOT token `0`. The prior version hardcoded `let mut best = 0u32;`, so on an
        /// unseen context it silently returned whichever token happens to sort first rather than the
        /// real floor prediction. At `lambda = 0` the log-prior term is inert, so `predict_balanced`
        /// and `argmax` are mathematically the SAME decision rule — this test only passes if they
        /// agree, and it fails on the old code whenever the majority token isn't token 0.
        #[test]
        fn predict_balanced_falls_back_to_floor_argmax_not_token_zero() {
            // Token 5 dominates the corpus; token 0 appears too, so it is NOT the majority — the
            // exact condition that exposes the bug (old code would wrongly prefer 0).
            let ids: Vec<u32> = [5u32, 5, 5, 5, 5, 5, 5, 0, 1, 2, 3].repeat(20);
            let mut lm = TokenCountLM::new(4, 8);
            lm.fold(&ids);
            let r = lm.reader();
            let log_prior = r.log_prior(1e-10);

            // A context never seen in training — nothing can be attested, forcing the floor fallback.
            let unseen = [7u32, 7, 7, 7];
            assert_eq!(
                r.predict_balanced(&unseen, &log_prior, 0.0),
                r.argmax(&unseen),
                "at lambda=0, predict_balanced must exactly match argmax's floor fallback"
            );
            assert_ne!(
                r.predict_balanced(&unseen, &log_prior, 0.0),
                0,
                "the floor fallback must be the real majority token, not token 0, on this corpus"
            );
        }

        /// The `prob_floor` parameter must actually change `log_prior`'s output — the landed version
        /// took a `floor: f64` parameter and never read it (the docstring claimed it prevented `ln(0)`;
        /// the body used a hardcoded `.max(-30.0)` on the LOG value instead, so any caller-supplied
        /// floor was silently ignored).
        ///
        /// KN smoothing already reserves nonzero floor mass for unseen tokens, so an arbitrarily tiny
        /// `prob_floor` (1e-12) never engages the `.max` at all — that alone can't distinguish "the
        /// parameter is wired in" from "the parameter is dead", both give the natural value. This test
        /// instead uses a floor ABOVE every token's natural probability (`0.5` in an 8-token vocab, where
        /// no single token can hold more than 1.0 and most hold far less), which must visibly force the
        /// clamp — proving `.max(prob_floor)` is actually reached, not just present in the source.
        #[test]
        fn log_prior_floor_parameter_is_not_dead() {
            let mut lm = TokenCountLM::new(4, 8);
            lm.fold(&[1u32, 2, 3, 1, 2, 3]);
            let r = lm.reader();
            let natural = r.log_prior(1e-12);
            let forced = r.log_prior(0.5);
            assert!(
            (forced[1] - 0.5f64.ln()).abs() < 1e-9,
            "a prob_floor above every natural probability must clamp the result to ln(prob_floor): \
             forced={} expected={}",
            forced[1],
            0.5f64.ln()
        );
            assert!(
                forced[1] > natural[1] + 0.1,
                "the forced floor must visibly raise the log-prior above the natural value: \
             forced={} natural={}",
                forced[1],
                natural[1]
            );
        }

        /// The parallel fold must equal the sequential one exactly — same counts, same entries. If the
        /// shard routing or the batched key generation ever disagreed with `fold_range`, this catches it.
        #[test]
        fn parallel_fold_equals_sequential() {
            let ids: Vec<u32> = (0..4000u32).map(|i| (i * 31 + i / 7) % 97).collect();
            let positions: Vec<usize> = (1..ids.len()).collect();

            let mut seq = TokenCountLM::new(12, 97);
            for &p in &positions {
                seq.fold_range(&ids, p, p + 1);
            }

            let mut par = TokenCountLM::new(12, 97);
            par.fold_batch_par(&[(&ids[..], &positions[..])]);

            assert_eq!(
                par.signature(),
                seq.signature(),
                "sharded parallel fold must equal the sequential fold exactly"
            );
            // And the readers must agree token for token.
            let (rs, rp) = (seq.reader(), par.reader());
            for w in [&ids[20..32], &ids[500..512], &ids[3000..3012]] {
                assert_eq!(rp.argmax(w), rs.argmax(w), "argmax must match");
                for t in 0..97u32 {
                    assert!(
                        (rp.prob(w, t) - rs.prob(w, t)).abs() < 1e-12,
                        "prob must match"
                    );
                }
            }
        }

        /// The point of the rewrite: an order the old `u128` pack could not represent at all.
        #[test]
        fn order_far_beyond_the_old_four_token_cap() {
            // A 24-token cycle: only a context of ≥ 12 can tell the two halves apart, since the first
            // 12 tokens and the last 12 share every short suffix. Order 4 provably cannot.
            let cycle: Vec<u32> = (0..12u32).chain((0..12u32).map(|t| t + 100)).collect();
            let mut stream = Vec::new();
            for _ in 0..40 {
                stream.extend_from_slice(&cycle);
            }
            let mut lm = TokenCountLM::new(16, 256);
            lm.fold(&stream);
            let r = lm.reader();
            assert_eq!(r.order(), 16, "order 16 must be representable");
            // After the full first half, the next token is the second half's opener (100).
            let ctx: Vec<u32> = (0..12u32).collect();
            assert_eq!(
                r.argmax(&ctx),
                100,
                "a 12-token context must be distinguishable — the old 4-token cap could not"
            );
            let bits = r.bits_per_token(&stream[..96]);
            assert!(
                bits >= 0.0,
                "bits/token must be finite and non-negative: {bits}"
            );
        }

        /// The sparse read and the dense read must agree exactly — the decode path takes the sparse one.
        #[test]
        fn sparse_read_matches_dense() {
            let ids: Vec<u32> = (0..600u32).map(|i| (i * 7 + i / 5) % 40).collect();
            let mut lm = TokenCountLM::new(6, 40);
            lm.fold(&ids);
            let r = lm.reader();
            for ctx in [&ids[10..16], &ids[100..106], &ids[500..506]] {
                let dense = r.dist(ctx);
                let sparse = r.read(ctx);
                let total = sparse.total();
                let dense_total: f64 = dense.iter().sum();
                assert!(
                    (total - dense_total).abs() < 1e-9,
                    "sparse normalizer {total} vs dense {dense_total}"
                );
                for t in 0..40u32 {
                    let ds = dense[t as usize] / dense_total;
                    let sp = r.prob(ctx, t);
                    assert!(
                        (ds - sp).abs() < 1e-9,
                        "token {t}: dense {ds} vs sparse {sp}"
                    );
                }
                // argmax must pick the true dense maximum.
                let dense_best = (0..40usize)
                    .max_by(|&a, &b| dense[a].total_cmp(&dense[b]))
                    .unwrap() as u32;
                assert_eq!(r.argmax(ctx), dense_best, "argmax must match the dense max");
            }
        }

        // ────────────────────────────────────────────────────────────────────────────────────────
        // The session lane — the token face of `countlm::Reader::dist_session`. Three properties:
        // a binding seen ONLY in-session completes; a silent session is the identity on the read;
        // and a non-positive weight is honoured as "no session" rather than producing a NaN.
        // ────────────────────────────────────────────────────────────────────────────────────────

        /// A global corpus in which token 1 is *always* followed by 2, and 7 never appears.
        #[cfg(test)]
        fn global_and_session() -> (TokenCountLM, TokenCountLM) {
            let mut g = TokenCountLM::new(3, 16);
            for _ in 0..40 {
                g.fold(&[1, 2, 3, 1, 2, 3, 1, 2, 3]);
            }
            // The session sees a DIFFERENT continuation of the same context: 1 → 7.
            let mut s = TokenCountLM::new(3, 16);
            for _ in 0..40 {
                s.fold(&[1, 7, 1, 7, 1, 7]);
            }
            (g, s)
        }

        /// **The binding test.** A continuation attested only by the session wins its own suffix, while
        /// the frozen global — which never saw token 7 at all — still answers from the corpus.
        #[test]
        fn session_lane_binds_in_context() {
            let (g, s) = global_and_session();
            let (gr, sr) = (g.reader(), s.session_reader());
            assert_eq!(gr.argmax(&[1]), 2, "the global must answer from the corpus");
            assert_eq!(
                gr.argmax_session(&[1], &sr, 8),
                7,
                "a continuation seen only in-session must win its own suffix"
            );
        }

        /// **A silent session is exactly the base read.** The refinement is a pure addition, so a
        /// session with nothing to say about this context cannot perturb a covered one.
        #[test]
        fn silent_session_is_identity() {
            let (g, _) = global_and_session();
            // A session over disjoint tokens: it resolves at no suffix of the probe.
            let mut quiet = TokenCountLM::new(3, 16);
            for _ in 0..20 {
                quiet.fold(&[11, 12, 13, 11, 12, 13]);
            }
            let (gr, qr) = (g.reader(), quiet.session_reader());
            for ctx in [vec![1u32], vec![1, 2], vec![2, 3], vec![1, 2, 3]] {
                let (base, sess) = (gr.read(&ctx), gr.read_session(&ctx, &qr, 8));
                assert_eq!(
                    base.scale, sess.scale,
                    "silent session moved the floor scale at {ctx:?}"
                );
                assert_eq!(
                    base.added, sess.added,
                    "silent session moved the additions at {ctx:?}"
                );
            }
        }

        /// **A non-positive weight is "no session", not a NaN.** Scaling the counts by 0 would drive
        /// `kn_refine_sparse`'s `ftot` to zero and the backoff weight to `±inf`/`NaN`; the guard makes
        /// that unreachable, and the read stays a measure.
        #[test]
        fn session_weight_below_one_is_inert() {
            let (g, s) = global_and_session();
            let (gr, sr) = (g.reader(), s.session_reader());
            for w in [0i32, -1, -1000] {
                let (base, sess) = (gr.read(&[1]), gr.read_session(&[1], &sr, w));
                assert_eq!(base.scale, sess.scale, "w_sess={w} perturbed the read");
                assert_eq!(base.added, sess.added, "w_sess={w} perturbed the read");
                let t = sess.total();
                assert!(
                    t.is_finite() && t > 0.0,
                    "w_sess={w} produced a non-measure ({t})"
                );
            }
        }

        /// `session_reader` keeps every order; `reader` keeps only the top one. That difference is the
        /// whole reason the session builder exists, so it is asserted rather than assumed.
        #[test]
        fn session_reader_keeps_low_orders() {
            let (_, s) = global_and_session();
            let (top_only, all) = (s.reader(), s.session_reader());
            // Order 1 (the length-1 suffix `[1]`) is below the model's order of 3.
            let h = hash_ctx(&[1]);
            assert!(
                top_only.lane_counts(1, h).is_none(),
                "reader() must not carry orders below its top"
            );
            assert!(
                all.lane_counts(1, h).is_some(),
                "session_reader() must carry the low orders read_session walks"
            );
        }
    }
}

pub mod foldlm {
    //! foldlm — merged module.
    //!
    //! Was 2 sibling files (foldlm.rs, foldlm_tool.rs). They were one
    //! subsystem split across near-identical names, which is the shape nobody can hold in
    //! their head and the shape an agent picks the wrong member of. Each is now an inline
    //! submodule: `crate::arch::foldlm::<name>`, same items, same tests, one file.

    pub mod core {
        //! `foldlm` — the NullSeed char-LM trained BY THE FOLD: no gradients anywhere; fit time is part
        //! of correctness (countlm-class seconds, not the SGD hour).
        //!
        //! The pieces (all closed-form, `Train.lean` / `TrainingCollapse.lean`):
        //! - [`Lift`] — the feature map φ(ctx): the suffix filtration's own one-hots (last K chars) ++ a
        //!   fixed seed-regenerable random nonlinear mix (`crate::arch::foldnet::RandomLayer`'s draw recipe; the
        //!   artifact stores ONE u64 seed and regrows the lift — the `song/lean/Song/run/Seed.lean` face).
        //! - [`Ledger`] — the `(B,U)` normal equations `U = ΦᵀΦ`, `B = Φᵀ·onehot(next)`: one streaming
        //!   pass, order-free merge, exact unfold (`TrainingCollapse §2`), accumulated on the pool gemm.
        //! - [`solve`] — `W = (U+λI)⁻¹B`, the unique ridge readout (`ridgeHead_unique`, `solve_spd`).
        //! - the READ — `softmax(τ·Wᵀφ + β·lnP)`: the +B unigram arm in the head (`KFormReadout`,
        //!   proven necessary; fp by design, the high-precision boundary).
        //! - [`FoldLmArt`] — the served artifact: ternary head codes `{−1,0,+1}` + per-(row,32-block)
        //!   scales (`gptq_ternary` levels=1 with the trainer's OWN drag as Gram — the train_quant.rs
        //!   pattern lifted to the LM), read dials, unigram arm, and the lift seed.

        use crate::arch::nullseed::core::{gemm_nt, gemm_tn_add};
        use crate::foldtrain::solve_spd;
        use crate::integrity::Integrity;

        /// The AttentionSpinor fast-weight carry — the PROVEN recurrence (`AttentionSpinor.lean`
        /// `attn_scan_is_fold`): attention is the fold `S ↦ γ·S + φ(k)⊗v`, read `⟨φ(q),S⟩/⟨φ(q),z⟩`, an
        /// `AffineStepN` with scalar transition `A = γI`. A FIXED-STATE causal carry accumulated in ONE
        /// order-free pass — countlm's count with SOFT keys and a flat state instead of a growing table.
        ///
        /// Here the binding is the induction/soft-count one: at position `s` the value is `onehot(id_{s+1})`
        /// (the char that FOLLOWED the context ending at `s`), so the read at a later position is a
        /// kernel-weighted distribution over the next char among all past positions whose context resembles
        /// the current one — a soft n-gram with `O(H·dk·V)` state, independent of sequence length.
        ///
        /// Multi-head: each head carries its own decay `γ_h` (a timescale = a soft "order") and shares a
        /// random projection `W` (`dk×de`, Gaussian rows). The feature map is the Performer softmax kernel
        /// `φ(x)_i = exp(w_i·x − ½‖x‖²)`, so `⟨φ(q),φ(k)⟩ ≈ exp(q·k)` — SHARP on a content match (the elu+1
        /// linear-attention map averages too flatly to retrieve). All weights are seed-regenerable.
        pub struct Carry {
            /// Vocab.
            pub v: usize,
            /// Char-embedding dim.
            pub de: usize,
            /// Key/query feature dim per head.
            pub dk: usize,
            /// Per-head decay γ.
            pub gammas: Vec<f32>,
            /// Local-context recency weight ρ (the context vector is `Σ_j ρ^j E[id_{s-j}]`).
            pub rho: f32,
            /// Embedding temperature T (match `q·k ≈ T²`; `1.6` is the sharp-yet-MC-stable regime).
            pub t_emb: f32,
            e: Vec<f32>, // [v, de] char embedding
            w: Vec<f32>, // [h][dk, de] — the SHARED query/key projection (content retrieval needs q,k of
                         // the same context to align: `⟨φ(W·c), φ(W·c)⟩ = ‖φ(W·c)‖²` is maximal on a match).
        }

        impl Carry {
            /// Regrow the carry projections from a seed. `gammas` sets the head count + timescales; `t_emb`
            /// the match sharpness. (`m` was the old fixed window — the recency is now the continuous `rho`.)
            pub fn new(
                v: usize,
                de: usize,
                dk: usize,
                gammas: Vec<f32>,
                rho: f32,
                t_emb: f32,
                seed: u64,
            ) -> Carry {
                let mut s = seed.max(1);
                let mut draw = || {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 40) as f32 / 16_777_216.0 - 0.5
                };
                let h = gammas.len();
                // char embeddings: unit-normalized × temperature T (match q·k ≈ T², exp(T²) sharp; mismatch
                // q·k ≈ 0). T must stay in Performer's MC-stable regime (~1.6 at dk≈256).
                let mut e: Vec<f32> = (0..v * de).map(|_| draw() * 2.0).collect();
                for c in 0..v {
                    let row = &mut e[c * de..(c + 1) * de];
                    let nrm = (row.iter().map(|&x| x * x).sum::<f32>()).sqrt().max(1e-6);
                    for x in row.iter_mut() {
                        *x = *x / nrm * t_emb;
                    }
                }
                // projection rows ~ N(0,1): U(−√3,√3) has unit variance (sub-Gaussian; Performer-admissible).
                let esc = 2.0 * 3f32.sqrt();
                let w = (0..h * dk * de).map(|_| draw() * esc).collect();
                Carry {
                    v,
                    de,
                    dk,
                    gammas,
                    rho,
                    t_emb,
                    e,
                    w,
                }
            }

            /// The read width `H·V` (one soft next-char distribution per head).
            pub fn read_dim(&self) -> usize {
                self.gammas.len() * self.v
            }

            /// Build a carry from a precomputed embedding table (e.g. ZCA-whitened semantic keys).
            /// `emb` is `[v, de]`; each row is L2-normalized to `t_emb`.
            pub fn from_embeddings(
                v: usize,
                de: usize,
                dk: usize,
                gammas: Vec<f32>,
                rho: f32,
                t_emb: f32,
                seed: u64,
                emb: &[f32],
            ) -> Carry {
                let mut c = Carry::new(v, de, dk, gammas, rho, t_emb, seed);
                assert_eq!(emb.len(), v * de, "emb must be [v, de]");
                let mut e = emb.to_vec();
                for tok in 0..v {
                    let row = &mut e[tok * de..(tok + 1) * de];
                    let nrm = (row.iter().map(|&x| x * x).sum::<f32>()).sqrt().max(1e-6);
                    for x in row.iter_mut() {
                        *x = *x / nrm * t_emb;
                    }
                }
                c.e = e;
                c
            }

            /// **Lever 1, done right — the FWHT adapt-rotate leg: STRUCTURED ORTHOGONAL keys.** The random Gaussian
            /// projection has high Performer kernel-estimation variance (noisy content-match). The adapt lift's rotate
            /// (Walsh–Hadamard, `‖Hx‖=√n‖x‖`, orthogonal) gives orthogonal random features (Yu et al. 2016) that cut
            /// that variance while KEEPING entity distinctness (unlike semantic keys, which collapse distinct
            /// entities). Requires `dk == de == 2^k`. Each head's `W = H · diag(±1)` (normalized Hadamard × a random
            /// sign flip) — orthogonal rows, materialized so the existing dense `proj_phi` path is unchanged.
            pub fn with_orthogonal_keys(
                v: usize,
                de: usize,
                gammas: Vec<f32>,
                rho: f32,
                t_emb: f32,
                seed: u64,
                emb: Option<&[f32]>,
            ) -> Carry {
                assert!(de.is_power_of_two(), "Hadamard needs de = 2^k");
                let mut c = match emb {
                    Some(e) => Carry::from_embeddings(v, de, de, gammas, rho, t_emb, seed, e),
                    None => Carry::new(v, de, de, gammas, rho, t_emb, seed),
                };
                let h = c.gammas.len();
                let inv = 1.0 / (de as f32).sqrt();
                let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15).max(1);
                let mut sign = || {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    if (s >> 40) & 1 == 0 {
                        1.0f32
                    } else {
                        -1.0
                    }
                };
                let mut w = vec![0f32; h * de * de];
                for hh in 0..h {
                    let flip: Vec<f32> = (0..de).map(|_| sign()).collect();
                    for r in 0..de {
                        for col in 0..de {
                            let had = if ((r & col).count_ones() & 1) == 0 {
                                inv
                            } else {
                                -inv
                            };
                            w[hh * de * de + r * de + col] = had * flip[col];
                        }
                    }
                }
                c.w = w;
                c
            }

            /// **Fold-train the key projection W by ridge (the O(1) fold — one pass, closed-form, no backprop).**
            /// Solve `W = M·(G+λI)⁻¹` where `G = Σ c_s c_sᵀ`, `M = Σ e(id_{s+1}) c_sᵀ`, `c_s` = the recency-decayed
            /// context (same recurrence `scan` uses). Then `W·c ≈ e(next)` — the Performer key `φ(W·c)` becomes a
            /// PREDICTIVE code: contexts predicting the same next token get matching keys, so attention retrieves
            /// predictively-similar positions instead of random ones. Shared across heads (they differ only by γ).
            /// Requires `dk == de`. This is `TrainingCollapse.ridgeHead_unique` pointed at the carry's own keys.
            pub fn fit_projection(&mut self, ids: &[usize], lam: f32) {
                let (de, dk, h) = (self.de, self.dk, self.gammas.len());
                assert_eq!(dk, de, "fit_projection uses dk=de (next-embedding target)");
                let mut cvec = vec![0f64; de];
                let mut g = vec![0f64; de * de];
                let mut m = vec![0f64; de * de];
                for s in 0..ids.len() {
                    let e_s = &self.e[ids[s] * de..(ids[s] + 1) * de];
                    for j in 0..de {
                        cvec[j] = self.rho as f64 * cvec[j] + e_s[j] as f64;
                    }
                    if s + 1 < ids.len() {
                        let e_next = &self.e[ids[s + 1] * de..(ids[s + 1] + 1) * de];
                        for r in 0..de {
                            let er = e_next[r] as f64;
                            for j in 0..de {
                                m[r * de + j] += er * cvec[j];
                            }
                        }
                        for i in 0..de {
                            let ci = cvec[i];
                            for j in 0..de {
                                g[i * de + j] += ci * cvec[j];
                            }
                        }
                    }
                }
                let mut a = vec![0f64; de * 2 * de];
                for i in 0..de {
                    for j in 0..de {
                        a[i * 2 * de + j] = g[i * de + j] + if i == j { lam as f64 } else { 0.0 };
                    }
                    a[i * 2 * de + de + i] = 1.0;
                }
                for col in 0..de {
                    let mut piv = col;
                    for r in col + 1..de {
                        if a[r * 2 * de + col].abs() > a[piv * 2 * de + col].abs() {
                            piv = r;
                        }
                    }
                    for c in 0..2 * de {
                        a.swap(col * 2 * de + c, piv * 2 * de + c);
                    }
                    let d = a[col * 2 * de + col];
                    let inv = if d.abs() < 1e-30 { 0.0 } else { 1.0 / d };
                    for c in 0..2 * de {
                        a[col * 2 * de + c] *= inv;
                    }
                    for r in 0..de {
                        if r != col {
                            let f = a[r * 2 * de + col];
                            for c in 0..2 * de {
                                a[r * 2 * de + c] -= f * a[col * 2 * de + c];
                            }
                        }
                    }
                }
                let mut w = vec![0f32; de * de];
                for r in 0..de {
                    for j in 0..de {
                        let mut acc = 0f64;
                        for p in 0..de {
                            acc += m[r * de + p] * a[p * 2 * de + de + j];
                        }
                        w[r * de + j] = acc as f32;
                    }
                }
                let mut wfull = vec![0f32; h * dk * de];
                for hh in 0..h {
                    wfull[hh * dk * de..(hh + 1) * dk * de].copy_from_slice(&w);
                }
                self.w = wfull;
            }

            /// Causal single pass over `ids`: for each position `s` call `emit(s, read)` where `read` is the
            /// `[H·V]` carry read BEFORE the binding at `s` is folded in (so the read never sees the target
            /// `id_{s+1}`), then fold the binding `(φ(Wk·c_s) → onehot(id_{s+1}))` with per-head decay. The
            /// carry is a flat `H·dk·V` state — `emit` sees a fixed-length row at every `s`, at any range.
            pub fn scan(&self, ids: &[usize], mut emit: impl FnMut(usize, &[f32])) {
                let (v, de, dk, h) = (self.v, self.de, self.dk, self.gammas.len());
                let mut cvec = vec![0f32; de]; // recency-decayed context vector
                let mut s_state = vec![0f32; h * dk * v]; // [h][dk, v] fast weight (in the RESCALED frame)
                let mut z_state = vec![0f32; h * dk]; // [h][dk] normalizer (rescaled frame)
                                                      // Per-head running decay scale: instead of multiplying the whole S·z by γ each step (O(dk·V)),
                                                      // carry a scalar `sc_h` (γ^t) and add the injection at `kq/sc_h`; the true state is `sc_h·S`.
                                                      // Read multiplies by `sc_h`. Renormalized when `sc_h` underflows. (O(dk)/step update.)
                let mut sc = vec![1f32; h];
                let mut kq = vec![0f32; dk];
                let mut read = vec![0f32; h * v];
                for s in 0..ids.len() {
                    let e_s = &self.e[ids[s] * de..(ids[s] + 1) * de];
                    for j in 0..de {
                        cvec[j] = self.rho * cvec[j] + e_s[j];
                    }
                    let csq = cvec.iter().map(|&x| x * x).sum::<f32>();
                    for hh in 0..h {
                        proj_phi(
                            &self.w[hh * dk * de..(hh + 1) * dk * de],
                            &cvec,
                            csq,
                            &mut kq,
                            dk,
                            de,
                        );
                        let sh = &s_state[hh * dk * v..(hh + 1) * dk * v];
                        let zh = &z_state[hh * dk..(hh + 1) * dk];
                        let sc_h = sc[hh];
                        let denom: f32 =
                            kq.iter().zip(zh).map(|(&a, &b)| a * b).sum::<f32>() * sc_h + 1e-6;
                        let rd = &mut read[hh * v..(hh + 1) * v];
                        rd.fill(0.0);
                        for i in 0..dk {
                            let ki = kq[i];
                            if ki != 0.0 {
                                let srow = &sh[i * v..(i + 1) * v];
                                for (o, &sv) in rd.iter_mut().zip(srow) {
                                    *o += ki * sv;
                                }
                            }
                        }
                        let inv = sc_h / denom; // true state = sc_h·S; the sc_h cancels vs denom's, kept explicit
                        for o in rd.iter_mut() {
                            *o *= inv;
                        }
                    }
                    emit(s, &read);
                    if s + 1 < ids.len() {
                        let nxt = ids[s + 1];
                        for hh in 0..h {
                            proj_phi(
                                &self.w[hh * dk * de..(hh + 1) * dk * de],
                                &cvec,
                                csq,
                                &mut kq,
                                dk,
                                de,
                            );
                            let g = self.gammas[hh];
                            sc[hh] *= g;
                            if sc[hh] < 1e-12 {
                                // renormalize: fold the scale back into S/z and reset (γ=0 ⇒ wipe to 0)
                                let f = sc[hh];
                                for x in s_state[hh * dk * v..(hh + 1) * dk * v].iter_mut() {
                                    *x *= f;
                                }
                                for x in z_state[hh * dk..(hh + 1) * dk].iter_mut() {
                                    *x *= f;
                                }
                                sc[hh] = 1.0;
                            }
                            let inj = 1.0 / sc[hh];
                            let sh = &mut s_state[hh * dk * v..(hh + 1) * dk * v];
                            let zh = &mut z_state[hh * dk..(hh + 1) * dk];
                            for i in 0..dk {
                                sh[i * v + nxt] += kq[i] * inj;
                                zh[i] += kq[i] * inj;
                            }
                        }
                    }
                }
            }
        }

        /// The Performer softmax-kernel feature map `φ(x)_i = exp(w_i·x − ½‖x‖²)` (`W` row-major `[o, i]`,
        /// `xsq = ‖x‖²`). Positive; `⟨φ(q),φ(k)⟩ ≈ exp(q·k)`. The exponent is clamped to `30` (f32-safe).
        fn proj_phi(w: &[f32], x: &[f32], xsq: f32, out: &mut [f32], o: usize, i: usize) {
            let half = 0.5 * xsq;
            for r in 0..o {
                let wr = &w[r * i..(r + 1) * i];
                let a: f32 = wr.iter().zip(x).map(|(&p, &c)| p * c).sum();
                out[r] = (a - half).min(30.0).exp();
            }
        }

        /// A tiny deterministic RNG for the recurrence probe (the house xorshift).
        pub fn _probe_rng(seed: u64) -> impl FnMut(usize) -> usize {
            let mut s = seed.max(1);
            move |m: usize| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as usize % m
            }
        }

        /// Assemble the feature row for position `s`: `[suffix one-hots (K·V) | carry read (H·V) |
        /// log carry read (H·V)]`. `s` predicts `ids[s+1]`. `read` is the carry read at `s`.
        pub fn feat_row(
            ids: &[usize],
            s: usize,
            k: usize,
            v: usize,
            read: &[f32],
            out: &mut [f32],
        ) {
            let hv = read.len();
            out[..k * v].fill(0.0);
            for j in 0..k {
                let idx = if s + 1 >= k { s + 1 - k + j } else { 0 }; // context ids[s-k+1..=s], pad early
                out[j * v + ids[idx]] = 1.0;
            }
            out[k * v..k * v + hv].copy_from_slice(read);
            for (o, &r) in out[k * v + hv..k * v + 2 * hv].iter_mut().zip(read) {
                *o = r.max(1e-4).ln();
            }
        }

        /// The KN feature matrix `[len·V]`: row `s` is `log P_KN(char | context bytes ending at s)` from a
        /// countlm reader (order 8). This is countlm's OWN read as a feature — the ridge can weight it to
        /// reproduce countlm, then the carry/suffix add lift. Built on a reader folded over the TRAIN split
        /// only (so val rows carry no future leak). `chars` maps id → byte.
        pub fn kn_matrix(lm: &crate::CountLM, ids: &[usize], chars: &[u8], v: usize) -> Vec<f32> {
            let reader = lm.reader();
            let bytes: Vec<u8> = ids.iter().map(|&i| chars[i]).collect();
            let order = 8usize;
            let mut out = vec![0f32; ids.len() * v];
            for s in 0..ids.len() {
                let lo = (s + 1).saturating_sub(order);
                let dist = reader.dist(&bytes[lo..=s]);
                let orow = &mut out[s * v..(s + 1) * v];
                for (c, o) in orow.iter_mut().enumerate() {
                    *o = f64::from(dist[chars[c] as usize] as f32).max(1e-12).ln() as f32;
                }
            }
            out
        }

        /// The full feature dimension: `[KN log-probs (V, if `kn`) | suffix one-hots (K·V) | carry read
        /// (H·V) | log carry read (H·V)]`. The KN block (countlm's own read) lets the ridge reproduce
        /// countlm and add the carry/suffix on top — the "countlm + recurrence" composition.
        pub fn feat_dim(k: usize, v: usize, hv: usize, has_kn: bool) -> usize {
            usize::from(has_kn) * v + k * v + 2 * hv
        }

        /// One causal pass over `ids`, collecting the full feature rows and targets for every position
        /// `s ∈ [lo, hi)` with `k ≤ s < len−1`. If `kn` is `Some(mat)` (`[len·V]` KN log-probs per
        /// position), its row is prepended (the countlm face). The carry scans the WHOLE stream (state
        /// continuity); only the requested range is materialized.
        pub fn featurize_range(
            carry: &Carry,
            ids: &[usize],
            k: usize,
            lo: usize,
            hi: usize,
            kn: Option<&[f32]>,
        ) -> (Vec<f32>, Vec<usize>) {
            let v = carry.v;
            let hv = carry.read_dim();
            let has_kn = kn.is_some();
            let d = feat_dim(k, v, hv, has_kn);
            let off = usize::from(has_kn) * v;
            let last = ids.len().saturating_sub(1);
            let mut phi = Vec::new();
            let mut tg = Vec::new();
            let mut row = vec![0f32; d];
            carry.scan(ids, |s, read| {
                if s >= lo && s < hi && s >= k && s < last {
                    if let Some(mat) = kn {
                        row[..v].copy_from_slice(&mat[s * v..(s + 1) * v]);
                    }
                    feat_row(ids, s, k, v, read, &mut row[off..]);
                    phi.extend_from_slice(&row);
                    tg.push(ids[s + 1]);
                }
            });
            (phi, tg)
        }

        /// The `(B,U)` ledger: `U = ΦᵀΦ` `[d,d]`, `B = Φᵀ·onehot(next)` `[d,v]`, both f64 (batch partials
        /// run f32 on the pool gemm — magnitudes stay ≤ batch — then fold into the f64 master).
        /// A commutative group: order-free [`Ledger::merge`], exact [`Ledger::unfold`].
        pub struct Ledger {
            /// The drag `ΦᵀΦ`, row-major `[d, d]`.
            pub u: Vec<f64>,
            /// The cross `Φᵀ·Y`, row-major `[d, v]`.
            pub b: Vec<f64>,
            /// Rows folded.
            pub n: usize,
        }

        impl Ledger {
            /// Empty ledger.
            pub fn new(d: usize, v: usize) -> Ledger {
                Ledger {
                    u: vec![0.0; d * d],
                    b: vec![0.0; d * v],
                    n: 0,
                }
            }
            /// Fold one feature batch (`phi [m,d]`, next-char `targets`). `gu`/`gb` are caller-owned f32
            /// scratch (`[d·d]`, `[d·v]`) so the hot gemm reuses allocations across batches.
            pub fn fold_batch(
                &mut self,
                phi: &[f32],
                targets: &[usize],
                m: usize,
                d: usize,
                v: usize,
                gu: &mut [f32],
                gb: &mut [f32],
            ) {
                gu.fill(0.0);
                gb.fill(0.0);
                gemm_tn_add(phi, phi, gu, m, d, d);
                let mut y = vec![0f32; m * v];
                for (r, &t) in targets.iter().enumerate() {
                    y[r * v + t] = 1.0;
                }
                gemm_tn_add(phi, &y, gb, m, d, v);
                for (acc, &g) in self.u.iter_mut().zip(gu.iter()) {
                    *acc += f64::from(g);
                }
                for (acc, &g) in self.b.iter_mut().zip(gb.iter()) {
                    *acc += f64::from(g);
                }
                self.n += m;
            }
            /// Order-free merge (the commutative monoid op).
            pub fn merge(&mut self, o: &Ledger) {
                for (a, b) in self.u.iter_mut().zip(&o.u) {
                    *a += b;
                }
                for (a, b) in self.b.iter_mut().zip(&o.b) {
                    *a += b;
                }
                self.n += o.n;
            }
            /// Exact unlearning — the group inverse.
            pub fn unfold(&mut self, o: &Ledger) {
                for (a, b) in self.u.iter_mut().zip(&o.u) {
                    *a -= b;
                }
                for (a, b) in self.b.iter_mut().zip(&o.b) {
                    *a -= b;
                }
                self.n -= o.n;
            }
            /// Content signature (merge/unfold exactness checks).
            pub fn signature(&self) -> f64 {
                self.u.iter().sum::<f64>() + self.b.iter().sum::<f64>()
            }
            /// Serialize (`FLL2`): the `FLL1` layout under the new magic, then an FNV-1a 64 trailer of every
            /// preceding byte ([`crate::integrity`]).
            pub fn save(&self, d: usize, v: usize, path: &str) -> std::io::Result<()> {
                std::fs::write(path, self.to_bytes(d, v))
            }
            /// The bytes [`Ledger::save`] writes, built in memory.
            pub fn to_bytes(&self, d: usize, v: usize) -> Vec<u8> {
                let mut out: Vec<u8> = Vec::with_capacity(32 + 8 * (self.u.len() + self.b.len()));
                out.extend_from_slice(b"FLL2");
                for x in [d, v, self.n] {
                    out.extend_from_slice(&(x as u64).to_le_bytes());
                }
                for &x in self.u.iter().chain(self.b.iter()) {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                crate::integrity::seal(&mut out);
                out
            }
            /// Load (`FLL1`/`FLL2`) → `(ledger, d, v)`.
            pub fn load(path: &str) -> std::io::Result<(Ledger, usize, usize)> {
                let (led, d, v, _) = Ledger::load_checked(path)?;
                Ok((led, d, v))
            }
            /// [`Ledger::load`] plus the [`Integrity`] verdict (`FLL2` verified, an old `FLL1` unchecked).
            pub fn load_checked(path: &str) -> std::io::Result<(Ledger, usize, usize, Integrity)> {
                Ledger::from_bytes_checked(&std::fs::read(path)?)
            }
            /// Parse an `FLL1`/`FLL2` ledger already in memory. Never panics and never allocates more than the
            /// input backs: an `FLL2` trailer is checked first, and `d`, `v` are checked against the byte
            /// count with checked arithmetic before either matrix is allocated.
            pub fn from_bytes_checked(
                bytes: &[u8],
            ) -> std::io::Result<(Ledger, usize, usize, Integrity)> {
                use crate::integrity::{invalid, span, unseal, Rd};
                let (body, how) = if bytes.starts_with(b"FLL2") {
                    (
                        unseal(bytes, "FLL2 ledger").map_err(invalid)?,
                        Integrity::Verified,
                    )
                } else if bytes.starts_with(b"FLL1") {
                    (bytes, Integrity::Unchecked)
                } else {
                    return Err(invalid("not an FLL1/FLL2 ledger".to_string()));
                };
                let parse = || -> Result<(Ledger, usize, usize), String> {
                    let mut r = Rd::new(body);
                    r.skip(4, "magic")?;
                    let (d, v, n) = (r.u64("d")?, r.u64("v")?, r.u64("n")?);
                    let to_usize = |x: u64, f: &str| {
                        usize::try_from(x).map_err(|_| format!("{f} {x} overflows usize"))
                    };
                    let (du, vu, n) = (to_usize(d, "d")?, to_usize(v, "v")?, to_usize(n, "n")?);
                    let cells = du
                        .checked_mul(du)
                        .and_then(|a| du.checked_mul(vu).and_then(|b| a.checked_add(b)))
                        .ok_or_else(|| format!("d={d}, v={v}: d*d + d*v overflows"))?;
                    if span(cells as u64, 8, "d*d + d*v")? != r.remaining() {
                        return Err(format!(
                            "d={d}, v={v} needs {cells} f64 cells, {} bytes present",
                            r.remaining()
                        ));
                    }
                    let u = r.f64s(du * du, "u")?;
                    let b = r.f64s(du * vu, "b")?;
                    Ok((Ledger { u, b, n }, du, vu))
                };
                let (led, d, v) = parse().map_err(invalid)?;
                Ok((led, d, v, how))
            }
        }

        /// `W = (U + λI)⁻¹ B` — the unique ridge readout (`ridgeHead_unique`), row-major `[d, v]` f64.
        pub fn solve(led: &Ledger, d: usize, v: usize, lam: f64) -> Vec<f64> {
            let mut a = led.u.clone();
            for i in 0..d {
                a[i * d + i] += lam;
            }
            solve_spd(&a, &led.b, d, v)
        }

        /// Batched scores `Φ·Wᵀ` for a row-major head `[v, d]`.
        pub fn scores(phi: &[f32], w_rows: &[f32], m: usize, v: usize, d: usize) -> Vec<f32> {
            let mut s = vec![0f32; m * v];
            gemm_nt(phi, w_rows, &mut s, m, v, d);
            s
        }

        /// The read dials: `logits = τ·f(score) + β·lnP` with `f = id` (linear) or `f = ln∘clamp`
        /// (log-read — the ridge scores estimate `P(next|ctx)`, so their LOG is the natural logit).
        /// Which face wins is selected on the held-in slice, never on val.
        #[derive(Clone, Copy, Debug)]
        pub struct Read {
            /// Temperature τ.
            pub tau: f32,
            /// Unigram-arm weight β (`KFormReadout`'s +B).
            pub beta: f32,
            /// Log-read `τ·ln(max(score, 1e-4))` instead of the linear `τ·score`.
            pub log: bool,
        }

        /// Mean nll (nats) of the read against targets. `v ≤ 128`.
        pub fn nll(
            sc: &[f32],
            lnp: &[f32],
            targets: &[usize],
            m: usize,
            v: usize,
            read: Read,
        ) -> f64 {
            assert!(v <= 128);
            let mut acc = 0f64;
            let mut z = [0f32; 128];
            for r in 0..m {
                let row = &sc[r * v..(r + 1) * v];
                let mut mx = f32::NEG_INFINITY;
                for o in 0..v {
                    let s = if read.log {
                        row[o].max(1e-4).ln()
                    } else {
                        row[o]
                    };
                    let l = read.tau * s + read.beta * lnp[o];
                    z[o] = l;
                    if l > mx {
                        mx = l;
                    }
                }
                let zsum: f32 = z[..v].iter().map(|&l| (l - mx).exp()).sum();
                acc -= f64::from(((z[targets[r]] - mx).exp() / zsum).max(1e-12)).ln();
            }
            acc / m as f64
        }

        /// Grid-select the read `(τ, β, linear|log)` on a held-in slice; returns `(read, bits/char there)`.
        pub fn calibrate(
            sc: &[f32],
            lnp: &[f32],
            targets: &[usize],
            m: usize,
            v: usize,
        ) -> (Read, f64) {
            let mut best = (
                Read {
                    tau: 1.0,
                    beta: 0.0,
                    log: false,
                },
                f64::INFINITY,
            );
            for log in [false, true] {
                for ti in 0..28 {
                    let tau = 0.25 * 1.18f32.powi(ti);
                    for bi in 0..7 {
                        let read = Read {
                            tau,
                            beta: 0.25 * bi as f32,
                            log,
                        };
                        let b = nll(sc, lnp, targets, m, v, read) / std::f64::consts::LN_2;
                        if b < best.1 {
                            best = (read, b);
                        }
                    }
                }
            }
            best
        }

        /// `[d, v]` f64 → row-major `[v, d]` f32 (the gemm/quantizer orientation).
        pub fn transpose(w: &[f64], d: usize, v: usize) -> Vec<f32> {
            let mut out = vec![0f32; v * d];
            for i in 0..d {
                for o in 0..v {
                    out[o * d + i] = w[i * v + o] as f32;
                }
            }
            out
        }

        /// The served foldlm artifact (`FLM1`): geometry, the carry SEED (regrown at load — the model
        /// stores no random weights), read dials, vocab chars, the +B unigram arm, and the ternary head
        /// (codes `{−1,0,+1}` + per-(row,32-block) scales).
        pub struct FoldLmArt {
            /// Vocab size.
            pub v: usize,
            /// Suffix context chars.
            pub k: usize,
            /// Carry char-embedding dim.
            pub de: usize,
            /// Carry key/query feature dim.
            pub dk: usize,
            /// Carry per-head decays (H heads).
            pub gammas: Vec<f32>,
            /// Carry context recency ρ.
            pub rho: f32,
            /// Carry embedding temperature T.
            pub t_emb: f32,
            /// Whether the head reads a KN log-prob block (countlm face) as its first V features.
            pub has_kn: bool,
            /// Scale group along `d` (32 — the Q4 chart block).
            pub group: usize,
            /// The carry seed (regrows the whole carry).
            pub seed: u64,
            /// The read dials (τ, β, linear|log).
            pub read: Read,
            /// Vocab chars (id → byte).
            pub chars: Vec<u8>,
            /// Unigram log-prior (the +B arm).
            pub lnp: Vec<f32>,
            /// Per-(row, group) scales, row-major `[v, d/group]`.
            pub scales: Vec<f32>,
            /// Trit codes, row-major `[v, d]`.
            pub codes: Vec<i8>,
        }

        impl FoldLmArt {
            /// Feature width (`+V` for the KN block when `has_kn`).
            pub fn d(&self) -> usize {
                feat_dim(self.k, self.v, self.gammas.len() * self.v, self.has_kn)
            }
            /// Regrow the carry from the seed.
            pub fn carry(&self) -> Carry {
                Carry::new(
                    self.v,
                    self.de,
                    self.dk,
                    self.gammas.clone(),
                    self.rho,
                    self.t_emb,
                    self.seed,
                )
            }
            /// The dequantized head `[v, d]` (`trit·scale`, zero residual — the golden the chart matches).
            pub fn wq(&self) -> Vec<f32> {
                let d = self.d();
                let groups = d.div_ceil(self.group);
                let mut w = vec![0f32; self.v * d];
                for o in 0..self.v {
                    for j in 0..d {
                        w[o * d + j] = f32::from(self.codes[o * d + j])
                            * self.scales[o * groups + j / self.group];
                    }
                }
                w
            }
            /// Serialize (`FLM3`): the `FLM2` layout under the new magic, then an FNV-1a 64 trailer of every
            /// preceding byte ([`crate::integrity`]).
            pub fn save(&self, path: &str) -> std::io::Result<()> {
                std::fs::write(path, self.to_bytes())
            }
            /// The bytes [`FoldLmArt::save`] writes, built in memory.
            pub fn to_bytes(&self) -> Vec<u8> {
                let mut out: Vec<u8> = Vec::new();
                out.extend_from_slice(b"FLM3");
                for x in [
                    self.v,
                    self.k,
                    self.de,
                    self.dk,
                    self.gammas.len(),
                    self.group,
                ] {
                    out.extend_from_slice(&(x as u32).to_le_bytes());
                }
                out.extend_from_slice(&self.rho.to_le_bytes());
                out.extend_from_slice(&self.t_emb.to_le_bytes());
                out.extend_from_slice(&u32::from(self.has_kn).to_le_bytes());
                for &g in &self.gammas {
                    out.extend_from_slice(&g.to_le_bytes());
                }
                out.extend_from_slice(&self.seed.to_le_bytes());
                for x in [self.read.tau, self.read.beta] {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out.extend_from_slice(&u32::from(self.read.log).to_le_bytes());
                out.extend_from_slice(&self.chars);
                for &x in &self.lnp {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                for &s in &self.scales {
                    out.extend_from_slice(&s.to_le_bytes());
                }
                out.extend(self.codes.iter().map(|&c| c as u8));
                crate::integrity::seal(&mut out);
                out
            }
            /// Load (`FLM2`/`FLM3`).
            pub fn load(path: &str) -> std::io::Result<FoldLmArt> {
                FoldLmArt::load_checked(path).map(|(a, _)| a)
            }
            /// [`FoldLmArt::load`] plus the [`Integrity`] verdict (`FLM3` verified, an old `FLM2` unchecked).
            pub fn load_checked(path: &str) -> std::io::Result<(FoldLmArt, Integrity)> {
                FoldLmArt::from_bytes_checked(&std::fs::read(path)?)
            }
            /// Parse an `FLM2`/`FLM3` artifact already in memory. Never panics and never allocates more than
            /// the input backs: an `FLM3` trailer is checked first, every read is bounds-checked, and the
            /// geometry words are turned into a byte count (in `u128`, so nothing wraps) that must equal the
            /// bytes present before any vector is allocated from them.
            pub fn from_bytes_checked(bytes: &[u8]) -> std::io::Result<(FoldLmArt, Integrity)> {
                use crate::integrity::{invalid, unseal, Rd};
                let (body, how) = if bytes.starts_with(b"FLM3") {
                    (
                        unseal(bytes, "FLM3 artifact").map_err(invalid)?,
                        Integrity::Verified,
                    )
                } else if bytes.starts_with(b"FLM2") {
                    (bytes, Integrity::Unchecked)
                } else {
                    return Err(invalid("not an FLM2/FLM3 artifact".to_string()));
                };
                let parse = || -> Result<FoldLmArt, String> {
                    let mut r = Rd::new(body);
                    r.skip(4, "magic")?;
                    let mut word = |f: &str| r.u32(f).map(|w| w as usize);
                    let (v, k, de, dk) = (word("v")?, word("k")?, word("de")?, word("dk")?);
                    let (h, group) = (word("gammas.len")?, word("group")?);
                    if v == 0 || group == 0 {
                        return Err(format!("implausible geometry: v={v}, group={group}"));
                    }
                    if de > 1 << 20 || dk > 1 << 20 {
                        return Err(format!("implausible carry dims: de={de}, dk={dk}"));
                    }
                    let rho = r.f32("rho")?;
                    let t_emb = r.f32("t_emb")?;
                    let has_kn = r.u32("has_kn")? != 0;
                    let gammas = r.f32s(h, "gammas")?;
                    let seed = r.u64("seed")?;
                    let tau = r.f32("tau")?;
                    let beta = r.f32("beta")?;
                    let log = r.u32("log")? != 0;
                    // the body the geometry implies, in u128: v,k,h,group < 2^32 so none of this can wrap
                    let (v128, h128) = (v as u128, h as u128);
                    let d128 = u128::from(has_kn) * v128 + k as u128 * v128 + 2 * h128 * v128;
                    let groups128 = d128.div_ceil(group as u128);
                    let need = v128 + 4 * v128 + 4 * v128 * groups128 + v128 * d128;
                    if need != r.remaining() as u128 {
                        return Err(format!(
                            "geometry (v={v}, k={k}, gammas={h}, group={group}) needs {need} body bytes, {} present",
                            r.remaining()
                        ));
                    }
                    // bounded by the file now: these fit usize
                    let d = feat_dim(k, v, h * v, has_kn);
                    let groups = d.div_ceil(group);
                    let chars = r.take(v, "chars")?.to_vec();
                    let lnp = r.f32s(v, "lnp")?;
                    let scales = r.f32s(v * groups, "scales")?;
                    let codes: Vec<i8> = r.take(v * d, "codes")?.iter().map(|&b| b as i8).collect();
                    r.finish("FoldLmArt")?;
                    Ok(FoldLmArt {
                        v,
                        k,
                        de,
                        dk,
                        gammas,
                        rho,
                        t_emb,
                        has_kn,
                        group,
                        seed,
                        read: Read { tau, beta, log },
                        chars,
                        lnp,
                        scales,
                        codes,
                    })
                };
                Ok((parse().map_err(invalid)?, how))
            }
        }

        #[cfg(test)]
        mod tests {
            use super::*;
            use crate::arch::nullseed::core::Rng;

            /// A small ledger of exact small-integer cells.
            fn ledger_fixture() -> (Ledger, usize, usize) {
                let (d, v) = (4usize, 3usize);
                let led = Ledger {
                    u: (0..d * d).map(|i| i as f64 * 0.5 - 3.0).collect(),
                    b: (0..d * v).map(|i| (i * i) as f64).collect(),
                    n: 77,
                };
                (led, d, v)
            }

            /// A new `FLL2` ledger is `Verified` and reloads bit for bit; cut at every offset it is an `Err` and
            /// never a panic; a flipped byte anywhere is an `Err`, never a different ledger. An old `FLL1` loads
            /// as before, unchecked, every truncation of it is an `Err`, and a header word that declares an
            /// enormous `d` or `v` (the cell count overflows) is an `Err`, not a panic or an allocation.
            #[test]
            fn ledger_truncation_flips_and_old_format() {
                let (led, d, v) = ledger_fixture();
                let new = led.to_bytes(d, v);
                let (back, d2, v2, how) = Ledger::from_bytes_checked(&new).unwrap();
                assert_eq!((how, d2, v2, back.n), (Integrity::Verified, d, v, 77));
                assert_eq!((&back.u, &back.b), (&led.u, &led.b));
                for cut in 0..new.len() {
                    let r = std::panic::catch_unwind(|| {
                        Ledger::from_bytes_checked(&new[..cut]).is_err()
                    });
                    assert_eq!(
                        r.ok(),
                        Some(true),
                        "truncation at {cut} must be an Err, not a panic"
                    );
                }
                for i in 0..new.len() {
                    for bit in [0x01u8, 0x80] {
                        let mut bad = new.clone();
                        bad[i] ^= bit;
                        let r =
                            std::panic::catch_unwind(|| Ledger::from_bytes_checked(&bad).is_err());
                        assert_eq!(
                            r.ok(),
                            Some(true),
                            "flip of bit {bit:#x} at {i} must be an Err"
                        );
                    }
                }
                let mut old = new[..new.len() - 8].to_vec();
                old[..4].copy_from_slice(b"FLL1");
                let (b2, _, _, how) = Ledger::from_bytes_checked(&old).unwrap();
                assert_eq!(
                    (how, &b2.u, &b2.b, b2.n),
                    (Integrity::Unchecked, &led.u, &led.b, 77)
                );
                for cut in 0..old.len() {
                    let r = std::panic::catch_unwind(|| {
                        Ledger::from_bytes_checked(&old[..cut]).is_err()
                    });
                    assert_eq!(
                        r.ok(),
                        Some(true),
                        "old ledger cut at {cut} must be an Err, not a panic"
                    );
                }
                for (i, w) in [
                    (4usize, u64::MAX),
                    (4, 1 << 40),
                    (12, u64::MAX),
                    (12, 1 << 62),
                ] {
                    let mut bad = old.clone();
                    bad[i..i + 8].copy_from_slice(&w.to_le_bytes());
                    let r = std::panic::catch_unwind(|| Ledger::from_bytes_checked(&bad).is_err());
                    assert_eq!(
                        r.ok(),
                        Some(true),
                        "header word at {i} = {w} must be an Err"
                    );
                }
            }

            /// A small synthetic artifact (the shape the qualification suite attacks).
            fn art_fixture() -> FoldLmArt {
                let (v, k, de, dk, group) = (7usize, 2usize, 8usize, 12usize, 32usize);
                let gammas = vec![0.0f32, 0.9];
                let d = feat_dim(k, v, gammas.len() * v, true);
                let groups = d.div_ceil(group);
                let mut rng = Rng(5);
                FoldLmArt {
                    v,
                    k,
                    de,
                    dk,
                    gammas,
                    rho: 0.6,
                    t_emb: 1.6,
                    has_kn: true,
                    group,
                    seed: 0xabcd,
                    read: Read {
                        tau: 1.5,
                        beta: 0.5,
                        log: true,
                    },
                    chars: (0..v as u8).collect(),
                    lnp: (0..v).map(|_| rng.normal() as f32).collect(),
                    scales: (0..v * groups)
                        .map(|_| rng.uniform() as f32 + 0.01)
                        .collect(),
                    codes: (0..v * d).map(|_| (rng.below(3) as i8) - 1).collect(),
                }
            }

            /// A new `FLM3` artifact is `Verified` and reloads exactly; cut at every offset (including 28, 29,
            /// 62 and 64, where unchecked slice indexing used to panic) it is an `Err`; a flipped byte anywhere
            /// is an `Err`. An old `FLM2` loads as before, unchecked; every truncation of it is an `Err`, and
            /// corrupt geometry words (a zero `group`, an enormous `v`) are an `Err`, not a panic or an allocation.
            #[test]
            fn flm_truncation_flips_and_old_format() {
                let a = art_fixture();
                let new = a.to_bytes();
                let (back, how) = FoldLmArt::from_bytes_checked(&new).unwrap();
                assert_eq!(how, Integrity::Verified);
                assert_eq!(
                    back.to_bytes(),
                    new,
                    "reload must re-serialize to the same bytes"
                );
                for cut in 0..new.len() {
                    let r = std::panic::catch_unwind(|| {
                        FoldLmArt::from_bytes_checked(&new[..cut]).is_err()
                    });
                    assert_eq!(
                        r.ok(),
                        Some(true),
                        "truncation at {cut} must be an Err, not a panic"
                    );
                }
                for i in 0..new.len() {
                    for bit in [0x01u8, 0x80] {
                        let mut bad = new.clone();
                        bad[i] ^= bit;
                        let r = std::panic::catch_unwind(|| {
                            FoldLmArt::from_bytes_checked(&bad).is_err()
                        });
                        assert_eq!(
                            r.ok(),
                            Some(true),
                            "flip of bit {bit:#x} at {i} must be an Err"
                        );
                    }
                }
                let mut old = new[..new.len() - 8].to_vec();
                old[..4].copy_from_slice(b"FLM2");
                let (b2, how) = FoldLmArt::from_bytes_checked(&old).unwrap();
                assert_eq!(how, Integrity::Unchecked);
                assert_eq!(b2.to_bytes(), new);
                for cut in 0..old.len() {
                    let r = std::panic::catch_unwind(|| {
                        FoldLmArt::from_bytes_checked(&old[..cut]).is_err()
                    });
                    assert_eq!(
                        r.ok(),
                        Some(true),
                        "old artifact cut at {cut} must be an Err, not a panic"
                    );
                }
                for i in 4..28 {
                    for x in [0x01u8, 0x80, 0xff] {
                        let mut bad = old.clone();
                        bad[i] ^= x;
                        let r = std::panic::catch_unwind(|| {
                            FoldLmArt::from_bytes_checked(&bad).is_ok()
                        });
                        assert!(r.is_ok(), "header byte {i} ^ {x:#x} panicked");
                    }
                }
                let mut zero_group = old.clone();
                zero_group[24..28].copy_from_slice(&0u32.to_le_bytes());
                assert!(FoldLmArt::from_bytes_checked(&zero_group).is_err());
                let mut huge_v = old.clone();
                huge_v[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
                assert!(FoldLmArt::from_bytes_checked(&huge_v).is_err());
            }

            /// TrainingCollapse §2 on the real accumulator: fold two shards, merge either order — equal to
            /// folding the whole (to f64 round-off); unfold shard B recovers shard A exactly.
            #[test]
            fn ledger_merge_unfold_exact() {
                let (k, v, de, dk) = (3usize, 7usize, 8usize, 12usize);
                let carry = Carry::new(v, de, dk, vec![0.0, 0.9], 0.6, 1.6, 42);
                let hv = carry.read_dim();
                let d = k * v + 2 * hv;
                let mut rng = Rng(9);
                let ids: Vec<usize> = (0..500).map(|_| rng.below(v)).collect();
                // featurize via the carry scan (the real feature path)
                let mut phi = Vec::new();
                let mut tg = Vec::new();
                let mut row = vec![0f32; d];
                let last = ids.len() - 1;
                carry.scan(&ids, |s, read| {
                    if s >= k && s < last {
                        feat_row(&ids, s, k, v, read, &mut row);
                        phi.extend_from_slice(&row);
                        tg.push(ids[s + 1]);
                    }
                });
                let np = tg.len();
                let (mut gu, mut gb) = (vec![0f32; d * d], vec![0f32; d * v]);
                let half = np / 2;
                let mut a = Ledger::new(d, v);
                a.fold_batch(&phi[..half * d], &tg[..half], half, d, v, &mut gu, &mut gb);
                let mut b = Ledger::new(d, v);
                b.fold_batch(
                    &phi[half * d..],
                    &tg[half..],
                    np - half,
                    d,
                    v,
                    &mut gu,
                    &mut gb,
                );
                let mut whole = Ledger::new(d, v);
                whole.fold_batch(&phi, &tg, np, d, v, &mut gu, &mut gb);
                let mut ab = Ledger::new(d, v);
                ab.merge(&a);
                ab.merge(&b);
                let mut ba = Ledger::new(d, v);
                ba.merge(&b);
                ba.merge(&a);
                // order-freeness is EXACT: f64 addition is commutative, so A∪B and B∪A are bit-identical
                assert_eq!(
                    ab.signature().to_bits(),
                    ba.signature().to_bits(),
                    "merge is order-free (bit-exact)"
                );
                // shard-fold vs whole-fold differ only by f32 batch-partial round-off (different groupings)
                let rel = |x: f64, y: f64| (x - y).abs() / y.abs().max(1.0);
                assert!(
                    rel(ab.signature(), whole.signature()) < 1e-5,
                    "merge(A,B) == whole to f32-partial round-off"
                );
                // unfold recovers the shard to f64 round-off: (a+b)−b per entry
                ab.unfold(&b);
                for (x, y) in ab.u.iter().zip(&a.u) {
                    assert!(
                        (x - y).abs() < 1e-9 * y.abs().max(1.0),
                        "unfold(B) recovers shard A"
                    );
                }
            }

            /// The carry regrows identically from its seed, and the flat-state fold `S ↦ γ·S + φ(k)⊗v`
            /// RETRIEVES a binding: bind a distinctive 4-char key → val, recur the key, and the soft read
            /// `⟨φ(q),S⟩/⟨φ(q),z⟩` argmaxes to val. This is the recurrence MECHANISM (AttentionSpinor's
            /// fold), isolated at low distractor load. (Its retrieval CAPACITY is bounded by `dk` — the
            /// example measures where a heavy distractor stream drowns a single needle: the linear-attention
            /// capacity law, the honest residue vs the count table's global backoff.)
            #[test]
            fn carry_regrows_and_retrieves() {
                let (v, de, dk) = (20usize, 16usize, 256usize);
                let a = Carry::new(v, de, dk, vec![1.0], 0.3, 1.6, 0xf01d);
                let b = Carry::new(v, de, dk, vec![1.0], 0.3, 1.6, 0xf01d);
                assert_eq!(a.read_dim(), v);
                // disjoint alphabets so no distractor context resembles the key: filler ∈ [0,10), the
                // 4-char key ∈ [10,14), val = 15. The needle is then the ONLY context matching the key.
                let mut rng = Rng(123);
                let mut ids: Vec<usize> = (0..8).map(|_| rng.below(10)).collect();
                let key = [10usize, 11, 12, 13];
                let val = 15usize;
                ids.extend_from_slice(&key);
                ids.push(val); // bind (context ending at key) → val
                for _ in 0..12 {
                    ids.push(rng.below(10)); // filler distractors, disjoint from the key alphabet
                }
                ids.extend_from_slice(&key);
                let read_at = ids.len() - 1;
                let read_of = |c: &Carry| {
                    let mut got = vec![0f32; v];
                    c.scan(&ids, |s, r| {
                        if s == read_at {
                            got.copy_from_slice(r);
                        }
                    });
                    got
                };
                let (ga, gb) = (read_of(&a), read_of(&b));
                assert_eq!(ga, gb, "carry regrows identically from its seed");
                // linear attention retrieves SOFTLY: the binding leaves a strong trace on `val` (well above
                // the mean read), even if the immediate key-sequence char competes for the argmax. The
                // strength of that trace is the recurrence signal the count table has no analog for at range.
                let mean = ga.iter().sum::<f32>() / v as f32;
                let rank = (0..v).filter(|&c| ga[c] > ga[val]).count();
                assert!(
                ga[val] > 4.0 * mean && rank < 3,
                "the flat-state fold retrieves the bound value (val trace {:.3} vs mean {:.3}, rank {rank})",
                ga[val],
                mean
            );
            }

            /// Artifact round-trip: save → load reproduces every field and the dequantized head exactly.
            #[test]
            fn artifact_roundtrip() {
                let (v, k, de, dk, group) = (7usize, 2usize, 8usize, 12usize, 32usize);
                let gammas = vec![0.0f32, 0.9];
                let d = v + k * v + 2 * gammas.len() * v; // has_kn=true
                let groups = d.div_ceil(group);
                let mut rng = Rng(5);
                let art = FoldLmArt {
                    v,
                    k,
                    de,
                    dk,
                    gammas,
                    rho: 0.6,
                    t_emb: 1.6,
                    has_kn: true,
                    group,
                    seed: 0xabcd,
                    read: Read {
                        tau: 1.5,
                        beta: 0.5,
                        log: true,
                    },
                    chars: (0..v as u8).collect(),
                    lnp: (0..v).map(|_| rng.normal() as f32).collect(),
                    scales: (0..v * groups)
                        .map(|_| rng.uniform() as f32 + 0.01)
                        .collect(),
                    codes: (0..v * d).map(|_| (rng.below(3) as i8) - 1).collect(),
                };
                let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("target")
                    .join("foldlm_test.flm");
                let path = path.to_str().unwrap();
                art.save(path).unwrap();
                let got = FoldLmArt::load(path).unwrap();
                assert_eq!(got.wq(), art.wq());
                assert_eq!(got.codes, art.codes);
                assert_eq!(got.chars, art.chars);
                assert!(
                    (got.read.tau - art.read.tau).abs() < 1e-9
                        && (got.read.beta - art.read.beta).abs() < 1e-9
                );
                assert_eq!(got.read.log, art.read.log);
                std::fs::remove_file(path).ok();
            }
        }
    }

    #[allow(missing_docs)] // Documentation backlog: this module predates the crate-wide `missing_docs` lint. Scoped here, not crate-wide; document new public items as you add them.
    pub mod tool {
        //! `foldlm_tool` — the function-calling surface for `foldlm`.
        //!
        //! The foldlm carries on as a normal token LM; a tool call is encoded as a
        //! structured sub-sequence in its regular output. This module:
        //!
        //!   1. defines a [`ToolSchema`] (which tools exist, what args each takes)
        //!   2. reserves a small set of "tool protocol" tokens the foldlm vocab MUST allocate
        //!   3. extracts [`ToolCall`] structs from a decoded text stream
        //!
        //! ## The protocol
        //!
        //! A tool call, after token decoding, is:
        //!
        //! ```text
        //! <CALL> tool_name { key = value , key = value } <END>
        //! ```
        //!
        //! Whitespace inside the call is flexible; the post-processor tolerates it.
        //! Outside a call, foldlm emits text normally — no other change.
        //!
        //! ## Why a post-processor (and not a constrained decoder)
        //!
        //! The closed-form ridge read already produces a probability over the full vocab.
        //! Constraining the decoder would mean either (a) running the grammar as a finite-
        //! state machine alongside the read, which the corpus hasn't collapsed yet, or
        //! (b) learning a separate tool-token head. Both are real work for v1. For v0
        //! the schema lives in `ToolSchema` and the post-processor validates emitted text
        //! against it — a wrong tool name or unknown arg is rejected, not silently passed.
        //!
        //! ## Reserved tokens
        //!
        //! The foldlm vocab MUST contain these tokens at the positions [`Protocol`] returns.
        //! The convention is "near the end of the vocab" so they don't collide with normal
        //! text — `foldlm`'s byte/char vocabularies don't enumerate that range.
        //!
        //! [`Protocol::attach_to_vocab`] returns a new vocab with the reserved tokens
        //! appended and the protocol wired up.
        //!
        //! ```ignore
        //! use modelfold::arch::foldlm::tool::{Protocol, ToolSchema, ToolDef, extract_tool_calls};
        //!
        //! let proto = Protocol::default();
        //! let schema = ToolSchema::new(vec![
        //!     ToolDef::new("transcribe", vec![("audio_ref", ArgKind::Text)]),
        //!     ToolDef::new("end_call",    vec![]),
        //! ]);
        //! let (vocab, proto) = proto.attach_to_vocab(my_vocab);
        //! // ... foldlm.run(vocab) → emits ids including reserved tokens ...
        //! let text = decode(&ids, &vocab);
        //! let calls = extract_tool_calls(&text, &schema);
        //! ```

        use apeiron::map::hashtrinity::Table;

        /// The argument types the schema accepts. Anything else is rejected at extraction.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum ArgKind {
            Text,
            Number,
            Bool,
        }

        /// One named argument in a [`ToolDef`]. The schema is permissive about the
        /// value type — `ArgKind` is documented, not enforced — so a numeric argument
        /// that comes back as a string parses fine and the caller can convert.
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        pub struct ArgDef {
            pub name: String,
            pub kind: ArgKind,
        }

        impl ArgDef {
            pub fn new(name: impl Into<String>, kind: ArgKind) -> Self {
                Self {
                    name: name.into(),
                    kind,
                }
            }
        }

        /// One tool the agent may call.
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        pub struct ToolDef {
            pub name: String,
            pub args: Vec<ArgDef>,
        }

        impl ToolDef {
            pub fn new(name: impl Into<String>, args: Vec<(&str, ArgKind)>) -> Self {
                Self {
                    name: name.into(),
                    args: args.into_iter().map(|(n, k)| ArgDef::new(n, k)).collect(),
                }
            }
        }

        /// The set of tools available to the foldlm agent. Tools not in the schema are
        /// rejected by [`extract_tool_calls`] — that is the schema's whole job at v0.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct ToolSchema {
            tools: Vec<ToolDef>,
        }

        impl ToolSchema {
            pub fn new(tools: Vec<ToolDef>) -> Self {
                Self { tools }
            }

            pub fn tools(&self) -> &[ToolDef] {
                &self.tools
            }

            pub fn find(&self, name: &str) -> Option<&ToolDef> {
                self.tools.iter().find(|t| t.name == name)
            }
        }

        /// One extracted tool call from a decoded text stream.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct ToolCall {
            pub tool: String,
            pub args: Table<String, String>,
        }

        impl ToolCall {
            pub fn arg(&self, name: &str) -> Option<&str> {
                self.args.get_at(name).map(String::as_str)
            }

            /// The number of args in this call.
            pub fn arg_count(&self) -> usize {
                let mut n = 0usize;
                for _ in &self.args {
                    n += 1;
                }
                n
            }
        }

        /// The reserved token strings. The foldlm vocab MUST contain all of these;
        /// see [`Protocol::attach_to_vocab`] for the helper that wires them in.
        pub const RESERVED: &[&str] = &[
            "<CALL>",  // start of a tool call
            "<END>",   // end of a tool call
            "<LB>",    // { inside a call
            "<RB>",    // } inside a call
            "<EQ>",    // = inside a call
            "<COMMA>", // , inside a call
        ];

        /// Wired reserved-token ids. Stable across a session: `attach_to_vocab` always
        /// returns the same mapping for a given input vocab.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct Protocol {
            pub call_id: usize,
            pub end_id: usize,
            pub lb_id: usize,
            pub rb_id: usize,
            pub eq_id: usize,
            pub comma_id: usize,
        }

        impl Default for Protocol {
            fn default() -> Self {
                // The reserved tokens start at the first id that is guaranteed
                // unused — the length of any vocab the protocol is attached to.
                // Before `attach_to_vocab` runs, the ids are placeholders; after,
                // they reflect the real position.
                Self {
                    call_id: usize::MAX - 6,
                    end_id: usize::MAX - 5,
                    lb_id: usize::MAX - 4,
                    rb_id: usize::MAX - 3,
                    eq_id: usize::MAX - 2,
                    comma_id: usize::MAX - 1,
                }
            }
        }

        impl Protocol {
            /// Append the reserved tokens to `vocab` and return the wired protocol.
            ///
            /// `vocab` should be the foldlm's full token list (chars, bytes, or BPE —
            /// whatever the foldlm carries). The reserved tokens are appended in
            /// [`RESERVED`] order and must not already be present; this is a hard
            /// invariant the caller is expected to enforce. `foldlm`'s own vocab
            /// builder never produces `<...>` tokens, so this holds in practice.
            pub fn attach_to_vocab(mut self, mut vocab: Vec<String>) -> (Vec<String>, Self) {
                let base = vocab.len();
                for &t in RESERVED {
                    vocab.push(t.to_string());
                }
                self.call_id = base + 0;
                self.end_id = base + 1;
                self.lb_id = base + 2;
                self.rb_id = base + 3;
                self.eq_id = base + 4;
                self.comma_id = base + 5;
                (vocab, self)
            }

            /// True if `id` is one of the reserved protocol tokens.
            pub fn is_reserved(&self, id: usize) -> bool {
                id == self.call_id
                    || id == self.end_id
                    || id == self.lb_id
                    || id == self.rb_id
                    || id == self.eq_id
                    || id == self.comma_id
            }
        }

        /// Errors returned by [`extract_tool_calls`].
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub enum ToolError {
            /// A `<CALL>` was opened but never closed before the end of input.
            UnclosedCall,
            /// The tool name inside `<CALL>...<END>` is not in the schema.
            UnknownTool(String),
            /// An arg key inside a tool call is not declared in the schema.
            UnknownArg { tool: String, arg: String },
            /// `<END>` appeared outside any tool call.
            StrayEnd,
        }

        impl std::fmt::Display for ToolError {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                match self {
                    ToolError::UnclosedCall => {
                        f.write_str("tool call opened with <CALL> but no <END>")
                    }
                    ToolError::UnknownTool(n) => write!(f, "tool '{n}' is not in the schema"),
                    ToolError::UnknownArg { tool, arg } => {
                        write!(f, "arg '{arg}' is not declared on tool '{tool}'")
                    }
                    ToolError::StrayEnd => f.write_str("<END> appeared outside a tool call"),
                }
            }
        }

        impl std::error::Error for ToolError {}

        /// Pull the tool calls out of a decoded text stream.
        ///
        /// The text is scanned left-to-right; everything outside `<CALL>...<END>` is
        /// discarded. Inside a call the parser is greedy on `name { key = value , key =
        /// value }`; whitespace is flexible; quoting is NOT supported at v0 (values may
        /// not contain commas or `=`).
        ///
        /// Returns the parsed calls in source order. The first error short-circuits
        /// and the partial result is dropped — the agent should regenerate rather than
        /// dispatch a half-parsed call.
        pub fn extract_tool_calls(
            text: &str,
            schema: &ToolSchema,
        ) -> Result<Vec<ToolCall>, ToolError> {
            let mut out = Vec::new();
            let mut rest = text;

            while let Some(open) = rest.find("<CALL>") {
                let before = &rest[..open];
                // Strip text before the call only for diagnostic value (not returned).
                let _ = before;
                let after = &rest[open + "<CALL>".len()..];
                let close = after.find("<END>").ok_or(ToolError::UnclosedCall)?;
                let inner = after[..close].trim();
                let call = parse_one(inner, schema)?;
                out.push(call);
                rest = &after[close + "<END>".len()..];
            }

            if rest.contains("<END>") {
                return Err(ToolError::StrayEnd);
            }

            Ok(out)
        }

        fn parse_one(inner: &str, schema: &ToolSchema) -> Result<ToolCall, ToolError> {
            // `name { k = v , k = v }`
            let lb = inner
                .find('{')
                .ok_or_else(|| ToolError::UnknownTool(inner.to_string()))?;
            let rb = inner
                .rfind('}')
                .ok_or_else(|| ToolError::UnknownTool(inner.to_string()))?;
            if rb <= lb {
                return Err(ToolError::UnknownTool(inner.to_string()));
            }
            let name = inner[..lb].trim();
            let body = &inner[lb + 1..rb];

            let def = schema
                .find(name)
                .ok_or_else(|| ToolError::UnknownTool(name.to_string()))?;

            let mut args: Table<String, String> = Table::new();
            if !body.trim().is_empty() {
                for piece in body.split(',') {
                    let piece = piece.trim();
                    if piece.is_empty() {
                        continue;
                    }
                    let eq = piece.find('=').ok_or_else(|| ToolError::UnknownArg {
                        tool: name.to_string(),
                        arg: piece.to_string(),
                    })?;
                    let key = piece[..eq].trim();
                    let value = piece[eq + 1..].trim();
                    if !def.args.iter().any(|a| a.name == key) {
                        return Err(ToolError::UnknownArg {
                            tool: name.to_string(),
                            arg: key.to_string(),
                        });
                    }
                    args.insert(key.to_string(), value.to_string());
                }
            }

            Ok(ToolCall {
                tool: def.name.clone(),
                args,
            })
        }

        #[cfg(test)]
        mod tests {
            use super::*;

            fn schema() -> ToolSchema {
                ToolSchema::new(vec![
                    ToolDef::new(
                        "transcribe",
                        vec![("audio_ref", ArgKind::Text), ("language", ArgKind::Text)],
                    ),
                    ToolDef::new("end_call", vec![]),
                    ToolDef::new("route_speaker", vec![("speaker_id", ArgKind::Number)]),
                ])
            }

            #[test]
            fn extract_a_single_call_with_no_args() {
                let calls =
                    extract_tool_calls("hello world <CALL> end_call {} <END> bye", &schema())
                        .unwrap();
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].tool, "end_call");
                assert_eq!(calls[0].arg_count(), 0);
            }

            #[test]
            fn extract_a_single_call_with_two_args() {
                let calls = extract_tool_calls(
                    "<CALL> transcribe { audio_ref = clip_42 , language = en-AU } <END>",
                    &schema(),
                )
                .unwrap();
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].tool, "transcribe");
                assert_eq!(calls[0].arg("audio_ref"), Some("clip_42"));
                assert_eq!(calls[0].arg("language"), Some("en-AU"));
            }

            #[test]
            fn extract_multiple_calls_in_source_order() {
                let text = "see <CALL> transcribe { audio_ref = a } <END> then <CALL> route_speaker { speaker_id = 2 } <END> done";
                let calls = extract_tool_calls(text, &schema()).unwrap();
                assert_eq!(calls.len(), 2);
                assert_eq!(calls[0].tool, "transcribe");
                assert_eq!(calls[1].tool, "route_speaker");
                assert_eq!(calls[1].arg("speaker_id"), Some("2"));
            }

            #[test]
            fn reject_unknown_tool() {
                let err = extract_tool_calls("<CALL> not_a_tool {} <END>", &schema()).unwrap_err();
                assert_eq!(err, ToolError::UnknownTool("not_a_tool".into()));
            }

            #[test]
            fn reject_unknown_arg() {
                let err =
                    extract_tool_calls("<CALL> transcribe { not_an_arg = v } <END>", &schema())
                        .unwrap_err();
                assert!(
                    matches!(err, ToolError::UnknownArg { tool, arg } if tool == "transcribe" && arg == "not_an_arg")
                );
            }

            #[test]
            fn reject_unclosed_call() {
                let err = extract_tool_calls("oops <CALL> end_call {", &schema()).unwrap_err();
                assert_eq!(err, ToolError::UnclosedCall);
            }

            #[test]
            fn reject_stray_end() {
                let err = extract_tool_calls("hello <END> world", &schema()).unwrap_err();
                assert_eq!(err, ToolError::StrayEnd);
            }

            #[test]
            fn text_outside_calls_is_ignored() {
                let text = "I'll just talk normally here <CALL> end_call {} <END> and then some more chatter";
                let calls = extract_tool_calls(text, &schema()).unwrap();
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].tool, "end_call");
            }

            #[test]
            fn protocol_attach_appends_reserved_tokens() {
                let proto = Protocol::default();
                let base: Vec<String> = (0..100).map(|i| format!("tok_{i}")).collect();
                let (vocab, wired) = proto.attach_to_vocab(base);
                assert_eq!(vocab.len(), 106);
                assert_eq!(vocab[100], "<CALL>");
                assert_eq!(vocab[101], "<END>");
                assert_eq!(vocab[105], "<COMMA>");
                assert_eq!(wired.call_id, 100);
                assert_eq!(wired.end_id, 101);
                assert!(wired.is_reserved(100));
                assert!(!wired.is_reserved(50));
            }
        }
    }
}
