//! modelfold — raw kernels: `emit` (GPU kernel-gen: `simt`, `simt_nn`, `gpu`), `carrier`
//! (quantization: `quant`), and the fold (closed-form accumulate-and-solve: `foldtrain`,
//! `spectral`, `gramvt`, `countlm`, `token_countlm`, `boost`), plus the forecasting stack `cast`.
//! Model architectures, runtime, training pipelines and data paths live in webtrainer
//! (`pgn-models`); the decision engine `auto` lives in `verdict::auto`.
pub mod simt;
#[path = "simt_nn/mod.rs"]
pub mod simt_nn;

/// Byte-level BPE — the GPT-2/Llama scheme HuggingFace ships, lifted from
/// `tokenizer.json` through wirefold's own JSON parser.   CITATION-EXEMPT: HuggingFace `tokenizers` artifact, a data file, not a repo path
pub use crate::text::bpe::{Bpe, Merge};

/// The Table's *learning* face — `CountLM`, a byte LM trained by the count/accumulate merge (exact,
/// order-free, exactly unfoldable), read by Kneser–Ney. The hashmap used as a learner.
pub mod countlm;
pub use countlm::{resonance_canon, resonance_code, CountLM, ResonanceLane};

/// Token-ID CountLM decoder for arbitrary vocabularies — the same count/freeze/generate path for
/// ViT patch tokens, image codes, or any other `u32` token stream.
pub use crate::token_countlm::{FoldPhases, TokenCountLM};

// The foreign-tokenizer reader lives in the `tokenizer` crate (its `artifact` module), beside
// the count fold: one home for "text to ids", two types because they are two laws.
pub use tokenizer::artifact::Tokenizer;

pub mod quant;
pub mod text;

/// The admission guard (`Guard`, `Sketch`, `fnv1a32`) — guardfold's, re-exported so the root paths
/// stay (they were `auto::guard`, itself a re-export of guardfold's).
pub use guardfold::guard::{fnv1a32, Guard, Sketch};

pub mod boost;
pub mod cast;
/// Training a linear head as an order-free fold (closed-form ridge solve), not gradient descent.
/// The same monoid-accumulate as the four faces, over the normal equations — order-free, exactly
/// unfoldable, shard-mergeable. Port of Sanguine paper 1's `Train.lean` (`proof/THEOREMS.md`).
pub mod foldtrain;
pub use foldtrain::{fit_logistic, one_hot, CpuBackend, FoldTrainer, GramBackend, LinearHead};

/// The spectral coupling encoder — a representation LEARNED from data in closed form (co-occurrence
/// accumulate → power-iterated eigenmodes → per-node coordinate), the one primitive measured to beat
/// a gradient-trained encoder (`jepa-v2-fold`: MSE 0.006085 vs SGD 0.006249). Also carries
/// `cone_fraction`, the cheap diagnostic for whether a dataset has learnable structure at all —
/// run it before optimising, since one whole plateau class turned out to be datasets with no headroom.
pub mod spectral;
pub use spectral::{Coupling, SpectralEncoder};

/// A learned vector Lloyd codebook — the generalisation of `boostfold::quant::fit` from a scalar to
/// an arbitrary-dimensional feature.
pub use crate::quant::veccode::VecCodebook;

/// The peregrine↔lorelake checkpoint adapter — the byte-level bridge between peregrine-unsloth's
/// lossless `{manifest.tsv, data.bin, meta.tsv}` face and a Lorelake-shaped CAS substrate (consumed
/// through the [`crate::checkpoint::LorelakeApi`] trait).
pub mod checkpoint;
pub mod gramvt;
/// The GPU runtime (device / buffer / pipeline / dispatch) that dispatches the `simt`/`simt_nn`
/// kernel builders — re-exported from apeiron.
#[cfg(feature = "gpu")]
pub mod gpu;
/// The shared defence of the persisted formats against truncated and corrupted input: the trailing
/// checksum the new format versions end in, and a bounds-checked reader for untrusted bytes.
pub mod integrity;
// Kernel-side modules lifted out of the merged `arch.rs` / `train.rs` / `data.rs` / `runtime.rs`
// before those files moved to webtrainer's `pgn-models`.
pub mod evolve;
pub mod safetensors;
pub mod stats;
pub mod token_countlm;
