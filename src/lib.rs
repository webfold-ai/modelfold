
pub mod simt;
#[path = "simt_nn/mod.rs"]
pub mod simt_nn;

/// The spectral lane — a position-aware embedding via `SpectralFold` (co-occurrence
/// accumulate → top eigenmodes → per-node coordinate), the semantic key that makes
/// king/monarch relations recoverable in closed form.
pub use crate::arch::speclane::{agree, band_code, cosine, SpectralEmbed, SpectralLane};


/// Semantic storage — the surface-token position index built over `crate::runtime::finder::ColdStore`.
pub use crate::runtime::finder::{ColdStore, ContinuationFinder};

/// Byte-level BPE — the GPT-2/Llama scheme HuggingFace ships, lifted from
/// `tokenizer.json` through wirefold's own JSON parser.   CITATION-EXEMPT: HuggingFace `tokenizers` artifact, a data file, not a repo path
pub use crate::text::bpe::{Bpe, Merge};


/// The Table's *learning* face — `CountLM`, a byte LM trained by the count/accumulate merge (exact,
/// order-free, exactly unfoldable), read by Kneser–Ney. The hashmap used as a learner.
pub mod countlm;
pub use crate::arch::tokenlm::{TokenLM, TokenReader};
/// The DNA face — a fixed-order 2-bit rolling-register fold (`DnaFold`): one `CoordMap` `add` per
/// base, O(1) at every order, with a vocab-4 modified-KN read and zero-shot variant-effect scoring.
pub use crate::data::dna::{base_bits, DnaFold, DnaReader};
/// The count-language-model over TOKEN ids (`TokenLM`) — the same `(B,U)` suffix-filtration ledger
/// as [`countlm`] but folded over a BPE/GPT-2 token stream, so order-N is N *words* and the token
/// is the unit of generalization. Sparse (vocab ~50k) KNx read + the session two-table `genDistKN`.
pub use countlm::{resonance_canon, resonance_code, CountLM, ResonanceLane};



/// Token-ID CountLM decoder for arbitrary vocabularies — the same count/freeze/generate path for
/// ViT patch tokens, image codes, or any other `u32` token stream.
pub use crate::arch::token_countlm::{FoldPhases, TokenCountLM};


/// Byte-level BPE — the GPT-2/Llama scheme HuggingFace ships, lifted from `tokenizer.json` through   CITATION-EXEMPT: HuggingFace `tokenizers` artifact, a data file, not a repo path
/// wirefold's own JSON parser. A *model* primitive, not a serving one: every token stream this
/// crate folds (text, and the text half of a fused vision+text stream) is tokenized here, so the
/// tokenizer sits at the same layer as [`countlm`]/[`token_countlm`] that consume it. `servefold`
/// re-exports it unchanged.
/// (2026-08-22: extracted from `text.rs`'s nested `pub mod tokenizer` to this top-level file — the
/// extraction had been left half-done, with the old nested copy still live and this file's GGUF
/// loader (`from_gguf_parts`) + `special_id` face unreachable dead code. The nested copy is
/// deleted; `bedrock::serve` reaches the same type through the re-export below.)
// The foreign-tokenizer reader lives in the `tokenizer` crate (its `artifact` module), beside
// the count fold: one home for "text to ids", two types because they are two laws.
pub use tokenizer::artifact::Tokenizer;



pub use crate::train::finetune::FoldAdapter;
pub mod quant;



/// Nemotron-H 30B-A3B hybrid (Mamba2 + MoE + Attention) — the `.nht` seed format, the lift from
/// a sharded BF16 safetensors checkpoint, and the CPU forward. Lowered to the q20 carrier.
/// Mixture-of-experts routing — the one primitive an MoE forward pass needs that a dense one
/// does not. Semantics read from a working reference, not inferred; see the module doc.
pub mod text;

pub use crate::train::crossmoment::{CrossEncoder, CrossMoment};
pub use crate::train::cca::{Cca, CcaEncoder, LdaEncoder};
pub use crate::train::ridgefold::{RidgeFold, RidgeStream};









/// Closed-form ridge head adapter — `RidgeFold`, the weight-update finetune: accumulate the ridge
/// normal equations over a domain and solve the anchored head in closed form (`Train.lean`), exact
/// unfold. The other finetune mode beside `FoldAdapter`.
pub use auto::guard::{fnv1a32, Guard, Sketch};

pub mod auto;
pub mod boost;
pub mod cast;
/// Doubly-robust (AIPW) ATE/ATT/ATO estimation — cross-fit `boost::GbmModel` nuisances, one
/// closed-form pseudo-outcome pass for the point estimate and its influence-function SE. No SGD,
/// no autodiff; the outside comparison is Netflix's oci-agent (EconML DRLearner/AIPW). // TRAIN-EXEMPT: documents the absence of a gradient path
pub mod causal;
/// Training a linear head as an order-free fold (closed-form ridge solve), not gradient descent.
/// The same monoid-accumulate as the four faces, over the normal equations — order-free, exactly
/// unfoldable, shard-mergeable. Port of Sanguine paper 1's `Train.lean` (`proof/THEOREMS.md`).
pub mod foldtrain;
pub mod pipeline;
pub mod pipeline_numeric;
pub use crate::runtime::registry::{
    ActionConfig, BoostConfig, FaceConfig, ModelRegistry, ModelSpec, NamedFaceConfig,
    RegistryConfig,
};
pub use foldtrain::{fit_logistic, one_hot, CpuBackend, FoldTrainer, GramBackend, LinearHead};



/// The fold-trained NullSeed — `foldlm`: suffix one-hots + a seed-regenerable random mix, the
/// ridge readout solved closed-form, ternary-collapsed by `gptq` on the trainer's own drag. No
/// gradients anywhere; fit time is a reported metric (`Train.lean`, `TrainingCollapse.lean`).
pub use crate::arch::foldnet::{FoldNet, RandomLayer};

/// JEPA (LeCun 2022) as one fold: fixed random context/target encoders (`crate::arch::foldnet::RandomLayer` +
/// a Gaussian embedding table), a closed-form ridge predictor (`foldtrain::FoldTrainer`) between
/// them. Countlm-shaped (`fold`/`unfold`/`merge`/`reader`); no SGD anywhere. See
/// `ptyktos/drafts/jepa-v2-fold/paper.md` for the measured 96x/1208x speedup over an SGD/transformer   CITATION-EXEMPT: `ptyktos` drafts, a tree outside `fold`
/// predictor at identical accuracy — the fixed encoder is the ceiling, not the predictor.
pub use crate::train::foldjepa::{FoldJepa, FoldJepaReader};

/// The spectral coupling encoder — a representation LEARNED from data in closed form (co-occurrence
/// accumulate → power-iterated eigenmodes → per-node coordinate), the one primitive measured to beat
/// a gradient-trained encoder (`jepa-v2-fold`: MSE 0.006085 vs SGD 0.006249). Also carries
/// `cone_fraction`, the cheap diagnostic for whether a dataset has learnable structure at all —
/// run it before optimising, since one whole plateau class turned out to be datasets with no headroom.
pub mod spectral;
pub use spectral::{Coupling, SpectralEncoder};

/// The systematic-trading primitives — bars → features → forecast → signal → risk → metrics,
/// every layer an O(1) fold, gated by the measured ρ² forecastability law.
pub use crate::runtime::market::{
    Bar, EquityFold, FeatureFold, ForecastHead, Moments, Pipeline, RiskModel, SignalModel,
};

/// The NautilusTrader import — bar aggregation, indicators, and analysis statistics ported from
/// `nautechsystems/nautilus_trader` (LGPL-3.0) onto the fold's `f64`/`u64` geometry, every
/// primitive an O(1) incremental update.
pub use crate::arch::nautilus::{
    Atr, BarBuilder, BarType, Bollinger, Ema, ReturnsFold, Rsi, Sma, TimeBarAggregator, Wilder,
};

/// The tabular interaction fold — full feature-tuple target statistics with Kneser–Ney backoff
/// (the TabPFN-class primitive the trading signal layer reads; also standalone for any tabular
/// task where the exact interaction is the signal).
pub use crate::data::tabular::TabFold;

/// The manufacturing applicative of [`cast`] — plant sensor time series and manufacturing text,
/// two modalities each riding fold's own proven primitives, no shared tokenizer forced between
/// them. See `PLANTFOLD_RESEARCH.md` for the evidence this module's scope stands on.
pub mod plant;



/// A learned vector Lloyd codebook — the generalisation of `boostfold::quant::fit`
/// (`Song/BoostKernel` (on song's unmerged branch `clay/song-boost-tabular-integer-grid`, `4dec433`)'s `lloydFit`) from a scalar to an arbitrary-dimensional feature.
/// Built specifically to fix `fused_ocr`'s measured failure: raw, ungrouped visual quantization
/// has no notion of "close", so real font/scan diversity explodes both the count table's memory
/// (73.4GB OOM at `order=122` on the real 54K-row corpus) and its accuracy (84.51% CER, 64.6%
/// deletions, empty predictions on dense CJK). A learned codebook collapses near-duplicate raw
/// patterns onto shared discrete symbols before counting ever sees them — closed-form, one pass,
/// no gradient.
pub use crate::quant::veccode::VecCodebook;

/// Model-neutral audio media, task interfaces, DSP lifts, and fold-trained readers.
/// Compressed media decoding remains in `transcode`; this surface consumes validated PCM.
/// The peregrine↔lorelake checkpoint adapter — the byte-level bridge between
/// peregrine-unsloth's lossless `{manifest.tsv, data.bin, meta.tsv}` face and a Lorelake-shaped
/// CAS substrate (consumed through the [`crate::checkpoint::LorelakeApi`] trait so modelfold stays
/// free of a `bedrock` dep — the cycle `bedrock → modelfold → bedrock` would otherwise form).
/// The downstream `impl LorelakeApi for bedrock::iotadb::Lorelake` bridge is a one-liner outside
/// this crate.
/// The GPU runtime (device / buffer / pipeline / dispatch) that dispatches the `simt`/`simt_nn`
/// kernel builders — the device-side parallel of the apeiron Table. Sovereign dlopen Vulkan FFI.
pub mod checkpoint;
pub mod gramvt;
#[cfg(feature = "gpu")]
pub mod gpu;
/// The shared defence of the persisted formats against truncated and corrupted input: the trailing
/// checksum the new format versions end in, and a bounds-checked reader for untrusted bytes.
pub mod integrity;
// Kernel-side modules lifted out of the merged `arch.rs` / `train.rs` / `data.rs` (the old paths
// `arch::token_countlm`, `train::evolve`, `data::safetensors` re-export them), so those files can
// leave modelfold without taking the count-table reader, the evolve gate or the checkpoint reader.
pub mod evolve;
pub mod safetensors;
pub mod stats;
pub mod token_countlm;
pub use crate::data::column::{Column, ColumnField};


pub mod arch;
pub mod data;
/// Medical model folds and their domain-specific image/volume lifts.
pub mod runtime;
/// Fold-native text embedding — hash-trick n-gram counts through `arch::RandomLayer`'s fixed
/// random projection. See the module doc for why this is the `REG-4` baseline, not a new
/// architecture, applied to a new input type.
pub mod text_embed;
pub mod train;

