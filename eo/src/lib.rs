//! eofold — Earth-observation ingest, a pure-Rust masked-autoencoder ViT, and a closed-form probe.
//!
//! Modules:
//! - `io`    — STAC search, streaming Cloud-Optimized GeoTIFF reads over HTTP range requests,
//!             and GeoTIFF writes for raster output.
//! - `vit`   — a ViT over multispectral patches, with a masked-autoencoder pretraining step and
//!             hand-written backward passes (no autograd).
//! - `probe` — closed-form ridge regression over frozen features (the fold-native readout).

pub mod io;
pub mod probe;
pub mod vit;
