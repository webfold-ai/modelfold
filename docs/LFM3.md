> **Preview build. Unreviewed numbers.** Measurements in this document are not peer reviewed and are not backed by a claim row with a receipt, a control and a same-data baseline unless a link here says so. Comparisons with third-party models or published leaderboards are unverified. Research code, no stability, compatibility or support guarantee.

# LFM3-1.7B in modelfold: a reference model for CountLM, foldlm and the fold programme

`LiquidAI/LFM3-1.7B` is ported to modelfold as `modelfold::arch::lfm3::core::Lfm3` (`src/arch/lfm3.rs`, organised like
`arch::lfm2`), and used as a reference: scored on the data ladder, compared token by token with a `TokenCountLM` that shares its
tokenizer, loaded directly (no teacher, no distillation) and probed as a speculative-decoding target. Everything below was measured on this box
(4 vCPU shared with other agents, 15 GB, no GPU) unless it says "not run". No Python was used to produce any number here; the
model repo's `.py` files were read as specification and never executed.

**Parity with the reference implementation (`transformers`) is NOT established.** There is no `transformers` on this box (the
no-Python rule), so there are no reference logits to diff against. See "Verification and its limits" for what was checked and what
would establish it.

## What was fetched, and verified

Source: Hugging Face `LiquidAI/LFM3-1.7B`, revision `ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7`, ungated (`gated: false`), downloaded
over https with `curl -C -` from `.../resolve/<revision>/<file>`. pirateface.co lists the model as a BitTorrent with 0 seeders; it was
not used. Licence: card field `license: other`, `license_name: lfm1.0`; the repo's `LICENSE` is titled "LFM Open License v1.0"
(sha256 `4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c`). The corpusforge classifier puts `other` in class `unknown`.
The manifest (`models/lfm3-1.7b/manifest.json` in the scratchpad, v1 dataset record shape) records all of this.

| file | bytes | sha256 | check |
|---|---|---|---|
| `model.safetensors` | 3,457,635,448 | `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330` | equals the hub LFS oid |
| `tokenizer.json` | 17,908,635 | `7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701` | equals the hub LFS oid |
| `config.json` | 1,454 | `8c6ae8b8f6d88c87cfb98cf4b5e34e943d0ee07e24215c4121b3159a46e1399d` | local hash (the hub lists a git blob oid only) |
| `modeling_lfm3.py` | 42,359 | `e8cd5254ea99ce6bd731b57b10908c2e8b5010ce8315341f895a38484885eeab` | local hash |
| `configuration_lfm3.py` | 6,113 | `176cced35657aedfea7d7002221360582d1c05fcaca882c21508bc3a73b282e5` | local hash |
| `lfm3_conv.py` | 8,532 | `80d4a985382a22774212759248a6b4c737bfbf9c2a47b3dd7f797dda748e4bb4` | local hash |

(The other small files, `README.md`, `chat_template.jinja`, `generation_config.json`, `special_tokens_map.json`,
`tokenizer_config.json`, are in the manifest with their hashes.) The tree listing used for the oids is the response of
`https://huggingface.co/api/models/LiquidAI/LFM3-1.7B/tree/main`, sha256 `852d414a3de66bb50bffb4967266ce6d9b3d00879faa2b8a7284fcb28076c930`.

The model is the post-trained chat/agent model (`base_model: LiquidAI/LFM3-1.7B-Base`), not the base model. Its loss on raw text is
therefore not a base-model perplexity; it is what the released checkpoint assigns to the text.

## The architecture as ported

Read off `config.json`, `modeling_lfm3.py`, `configuration_lfm3.py`, `lfm3_conv.py`. 24 layers, `hidden 2048`, vocab 128,000, tied
embeddings, `norm_eps 1e-5`, `layer_types` = 13 `conv`, 5 `sliding_attention`, 6 `full_attention` (conv, conv, full, conv, sliding, ...,
full, conv).

* **Block (sandwich norm).** `h = h + post_operator_norm(op(operator_norm(h)))`, then `h = h + post_ffn_norm(ffn(ffn_norm(h)))`.
  RMSNorm is `x * rsqrt(mean(x^2) + eps) * w` (no `1 + w`).
* **FFN.** `w2(silu(w1 x) * w3 x)`, intermediate 7680.
* **Attention (global and sliding).** GQA 16 query heads over 4 kv heads, `head_dim 128`; `q_proj/k_proj/v_proj/o_proj` plus
  `gate_proj: 2048 -> 16`; per-head RMSNorm on q and k (weights of size 128) before RoPE; `sigmoid(gate_proj(x))` scales each head's
  output before `o_proj` (the gate reads the same normed input as the projections); scale `128^-0.5`.
* **RoPE.** `rotate_half` convention. Global layers: `theta 1e6`, `partial_rotary_factor 0.5`: the first 32 of the 64 frequency
  pairs rotate with `theta^(-2i/128)` (the progression of the full head dim) and the other 32 have inverse frequency 0, so those
  dimensions are untouched. Sliding layers: `theta 1e4`, all 64 pairs. Angles are computed in f32 as `position * inv_freq`.
* **Sliding window 256.** A query at position `p` attends to keys `p-255 ..= p` (mask `kv_idx > q_idx - sliding_window`); global
  layers attend to `0 ..= p`.
* **Gated short convolution** (13 layers). `in_proj: 2048 -> 6144` chunked `(B, C, x)` along channels, `B*x` through a causal
  depthwise width-7 FIR (`out[t] = sum_k w[k] * (B*x)[t-6+k]`, zero padded, no bias), then `C * conv`, `out_proj`. Decode state: the
  last 6 values of `B*x` per channel.
* `embedding_norm` is the FINAL norm (applied once after layer 24), then the tied lm_head.

Numerics: weights stay bf16 in memory (3.46 GB as `u16`, widened to f32 inside the kernels), activations are f32. The reference runs
bf16 activations (f32 inside norm, softmax and RoPE), so this is a higher-precision variant, not a bit-for-bit copy. Compute:
the matrix products are a tiled GEMM (4 output rows x 2 tokens register tile, rows widened once per task, `rayon` over row blocks)
for blocks of tokens and a bf16 GEMV for single-token decode; attention and conv are parallel over (token, head) and token.

Two forward paths: `Lfm3::forward_hidden`/`step` (incremental: KV cache that sliding layers trim to the window, conv window; prefill
in chunks of 256 tokens; `State::rewind` for speculative decoding) and `Lfm3::forward_full` (no state, with its own explicit-mask
attention and bounds-checked conv loops).

## Verification and its limits

TBD
