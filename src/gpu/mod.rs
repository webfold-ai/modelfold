//! gpu — **re-exported from the core.**
//!
//! The GPU runtime (device / buffer / pipeline / dispatch over a hand-rolled dlopen of
//! `libvulkan.so.1`) lives in `apeiron::gpu`. This module used to be a fork of it: `vulkan.rs` and
//! `runtime.rs` exported the same 30 and 18 public names, and apeiron's copy is the newer one
//! (modelfold -> apeiron diff: +114/-4 lines for `vulkan`, +86/-15 for `runtime`). A runtime is a
//! primitive: one home. The paths `modelfold::gpu::{runtime, vulkan, Gpu, Buffer, ...}` are kept.
//!
//! The kernel builders it dispatches are the `_bytes` builders in [`crate::simt`] /
//! [`crate::simt_nn`], re-exported here so `gpu::gemv_dp4a_bytes` reads as one namespace. Behind the
//! `gpu` feature, which forwards to `apeiron/gpu`.

pub use apeiron::gpu::runtime;
pub use apeiron::gpu::vulkan;
pub use apeiron::gpu::vulkan::*;
pub use apeiron::gpu::{Buffer, DescriptorSet, Dispatch, Gpu, Pipeline};

// The op builder families — the kernels the runtime dispatches. Re-exported under the one gpu
// namespace so a consumer needs only `use modelfold::gpu::*`.
pub use crate::{simt, simt_nn};
