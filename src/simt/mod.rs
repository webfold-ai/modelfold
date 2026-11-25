//! `simt` - **re-exported from the core.**
//!
//! The SIMT substrate (the `Carrier` value, the DP4A integer-dot chart GEMM, the float-carrier GEMM
//! family, the row-tiled and SUPERBLOCK kernels) lives in `apeiron::gpu::simt`. This module used to
//! be a fork of it - identical module documentation, near-identical bodies (2163 vs 2039 lines for
//! `superblock`, 1687 vs 1687 for `dp4a`, 1541 vs 1527 for `gemv`) - which is exactly the
//! duplication `docs/OVERLAP-INDEX.md` exists to end. A kernel is a primitive: one home.
pub use apeiron::gpu::simt::*;
