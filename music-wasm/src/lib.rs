//! `foldmusic-wasm` — the wasm-bindgen wrapper for the fold music module.
//!
//! ## Status (2026-08-30)
//!
//! This crate is currently a **placeholder** for the extraction arc
//! described in `docs/MUSIC-OPERATIONS.md` §"Path B" (the 30-minute
//! phone path). The music module's source under
//! `modelfold/src/audio/music/` is wasm32-portable (no `std::os::unix`,
//! no `libc::`, no native syscall code — verified by code review).
//! The whole `modelfold` crate does **not** currently compile for
//! wasm32 because of unix-specific dependencies in
//! `hashtrinity::sync` (S3, SFTP, file metadata), `transcode`, and
//! `cast` (TensorRT bindings). Extracting the music module into a
//! standalone `foldmusic` crate is the next arc to ship.
//!
//! ## What this crate will look like when the extraction lands
//!
//! ```ignore
//! use wasm_bindgen::prelude::*;
//! use foldmusic::{ChordTemplates, NextChord, chord_token};
//!
//! #[wasm_bindgen]
//! pub struct WasmNextChord(NextChord);
//!
//! #[wasm_bindgen]
//! impl WasmNextChord {
//!     #[wasm_bindgen(constructor)]
//!     pub fn new() -> Self { Self(NextChord::default()) }
//!
//!     #[wasm_bindgen]
//!     pub fn fold(&mut self, tokens: &[u8]) {
//!         self.0.fold(tokens);
//!     }
//!
//!     #[wasm_bindgen]
//!     pub fn predict(&self, context: &[u8], k: usize) -> js_sys::Array {
//!         self.0.predict(context, k).iter().map(...).collect()
//!     }
//! }
//! ```
//!
//! Then the PWA in `modelfold/music-pwa/` consumes it via
//! `import init, { WasmNextChord } from "./foldmusic_wasm.js"`.
//!
//! ## Current build surface
//!
//! `wasm-bindgen` is the only declared dependency, with the feature
//! list left open for the eventual `serde-wasm-bindgen` integration
//! that lets the JSON event schema cross the JS boundary typed. The
//! crate compiles today to a `cdylib` artifact and an empty
//! `rlib`; the placeholder functions below are a smoke test that
//! the toolchain resolves.

#![cfg_attr(all(target_arch = "wasm32", target_os = "unknown"), no_std)]

extern crate alloc;

/// Version of the wasm interface — bump on every breaking change
/// to the `#[wasm_bindgen]` exports.
#[no_mangle]
pub static FOLDMUSIC_WASM_VERSION: u32 = 1;

/// Smoke-test export. Returns the version number so the JS side
/// can confirm the wasm module loaded.
///
/// # wasm-bindgen export
/// ```js
/// import init, { version } from "./foldmusic_wasm.js";
/// await init();
/// console.log("foldmusic-wasm version:", version());
/// ```
#[no_mangle]
pub extern "C" fn foldmusic_wasm_version() -> u32 {
    FOLDMUSIC_WASM_VERSION
}
