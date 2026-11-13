//! `castfold` — the **discretize-and-generate** time-series foundation model as one fold.
//!
//! Kronos (financial K-lines, 45 exchanges) and WindFM (wind power, 126 000 sites) are the same
//! two-stage machine at two applicatives:
//!
//! 1. a **tokenizer** quantizes a continuous multivariate bar into hierarchical discrete tokens
//!    (Kronos: a 4-layer Transformer encoder + Binary Spherical Quantization into two 10-bit
//!    streams, `s1_bits=10`, `s2_bits=10`; WindFM: an unpublished "custom time-series tokenizer"
//!    of the same shape), and
//! 2. a **decoder-only Transformer** is pre-trained to predict the next token autoregressively
//!    (Kronos-small 24.7M params / 8 layers / `d_model=512`; WindFM 8.1M params).
//!
//! Both stages are gradient-trained. Both are replaced here by closed forms that already exist in
//! this workspace:
//!
//! | Stage | Kronos / WindFM | castfold |
//! |---|---|---|
//! | tokenizer | learned encoder + BSQ, trained by SGD | [`quantize::Quantizer`] — per-variable two-stage residual **Lloyd codebook** ([`boostfold::quant`]), fit by accumulate-then-divide |
//! | autoregressive head | decoder-only Transformer, trained by SGD | [`model::CastFold`] — a slot-factorized **count fold** ([`crate::TokenCountLM`]), read by modified Kneser–Ney |
//!
//! Nothing here runs a gradient step. Training is [`Table::add`](apeiron::map::hashtrinity::Table::add) over the
//! suffix filtration, so the model inherits the count fold's three structural properties, none of
//! which a backpropagated network has: it is **exactly mergeable** across shards (a group over ℤ),
//! **exactly unfoldable** (a site or a date range can be *removed* bit-for-bit, not fine-tuned
//! away), and its inference is `O(order)` per emitted token with no KV cache.
//!
//! ## What is genuinely different, and what is not
//!
//! The *mechanism* is replaced. The *pretraining corpus* is not: Kronos carries weights fit on 45
//! exchanges and WindFM on ~150 billion time steps, and this crate carries none. So a castfold
//! model reads only the series in front of it. Where the comparison is against a pretrained
//! checkpoint run zero-shot, that asymmetry is the whole story and is reported as such — see the
//! `kronos_regression` example, which measures both the strictly context-only setting (the same
//! information Kronos's context window carries) and the in-domain setting (folding the series'
//! own past, which is what a deployed count model would actually do).
//!
//! ## The pipeline
//!
//! ```
//! use crate::cast::{model::{CastFold, Sampling}, quantize::Quantizer, series::Window, Coding};
//! # let raw: Vec<Vec<f64>> = (0..6).map(|v| (0..600).map(|i| ((i + v) as f64 * 0.05).sin()).collect()).collect();
//! // 1. normalize a context window exactly as KronosPredictor does (per-column z-score, clip ±5)
//! let w = Window::fit(&raw, 0, 512, 5.0);
//! let norm = w.apply(&raw);
//! // 2. fit the tokenizer (closed form — no SGD)
//! let q = Quantizer::fit(&norm, 32, 8, 12, Coding::Delta);
//! // 3. fold the counts (one pass, `+`)
//! let mut m = CastFold::new(&q, 3);
//! m.fold(&q, &norm);
//! // 4. roll the forecast out autoregressively, greedily (top_k = 1)
//! let pred = m.reader().forecast(&q, &norm, 512, 30, &Sampling::default());
//! assert_eq!(pred.steps.len(), 30);
//! ```

#![forbid(unsafe_code)]

pub mod bench;
pub mod chronos2;
pub mod cli;
pub mod cmap;
pub mod common;
pub mod data;
pub mod direct;
pub mod emit;
pub mod entropy;
pub mod foundation;
pub mod gift;
pub mod gluonts;
pub mod harness;
pub mod heads;
pub mod knfold;
pub mod kronos;
pub mod linear;
pub mod lloyd;
pub mod ltsf;
pub mod metrics;
pub mod model;
pub mod moments;
pub mod ngram;
pub mod phasefold;
pub mod pipeline;
pub mod quantize;
pub mod regime;
pub mod seasonal;
pub mod series;
pub mod skill;
pub mod stamps;
pub mod tabular;
pub mod timesfm;
pub mod tirex;
pub mod toto;
pub mod trace;

pub use model::{CastFold, CastReader, Forecast};
pub use quantize::Quantizer;
pub use series::Window;

/// What the tokenizer actually quantizes: the level itself, or its first difference.
///
/// This is the one modelling knob that matters on a near-random-walk series, and it is a genuine
/// trade, measured rather than assumed (see the examples' ablation):
///
/// * [`Coding::Level`] quantizes the normalized value. Reconstruction is a table lookup, so
///   quantization error does **not** accumulate over the horizon — but the level of a drifting
///   series is non-stationary, so the count statistics are spread thin over the codebook.
/// * [`Coding::Delta`] quantizes `x[t] − x[t−1]` and reconstructs by cumulative sum from the last
///   observed value. The increment distribution *is* stationary, which is what a count model wants
///   — but every step's quantization error is carried forward, so error grows with the horizon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coding {
    /// Quantize the normalized level directly.
    Level,
    /// Quantize the first difference; reconstruct by cumulative sum.
    Delta,
}
