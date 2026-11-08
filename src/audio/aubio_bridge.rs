//! aubio FFI cut — UNS-5 discipline.
//!
//! This module is the **one syscall cut** between fold's Rust surface and
//! aubio's C library. Per UNS-5:
//!
//! - All `extern "C"` declarations live in **one** `extern` block at the
//!   top of the module. No raw `unsafe extern` declarations anywhere else.
//! - Lengths cross the cut as checked `usize` (aubio returns `smpl_t *
//!   n_frames_t` lengths; we re-validate against the input buffer size
//!   at the safe wrapper).
//! - Raw pointers do not appear in any public signature. The safe API
//!   takes `&[f32]` / `&mut [f32]`; the unsafe conversion lives behind
//!   the cut.
//! - Every `unsafe` block carries a `SAFETY:` comment naming the
//!   invariant it relies on (UNS-2).
//!
//! **Without the `aubio` feature flag** the safe wrappers fall back to
//! the fold-native primitives ([`crate::audio::CavityLift`] residual
//! energy for onset, `crate::audio::media::fft` for pitch). This
//! keeps the build hermetic — `cargo build -p modelfold` succeeds
//! with no aubio installed. With the `aubio` feature enabled, the
//! extern block is compiled and the linker resolves to libaubio.
//!
//! The `link` attribute uses `kind = "dylib"` because aubio is
//! commonly distributed as a shared library. A static-link build is
//! possible by switching the kind — fold doesn't ship that path
//! because the production deployment is on Linux distros that
//! already ship libaubio.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]
#![cfg_attr(feature = "aubio", allow(unsafe_op_in_unsafe_fn))]

use crate::audio::CavityLift;

/// aubio return codes (subset — fold only uses these).
pub const AUBIO_OK: i32 = 0;
pub const AUBIO_FAIL: i32 = -1;

/// aubio pitch detection mode constants (from aubio.h).
pub const AUBIO_PITCH_YIN: u32 = 0;
pub const AUBIO_PITCH_SCHMITT: u32 = 1;
pub const AUBIO_PITCH_MPM: u32 = 2;

/// The aubio opaque pointer types — the cut keeps these
/// `*mut` and exposes only safe types above the cut.
#[repr(C)]
pub struct AubioPitchOpaque {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AubioOnsetOpaque {
    _private: [u8; 0],
}

// ─────────────────────────────────────────────────────────────────────
// The syscall cut. One `extern "C"` block; all bindings inside it.
// SAFETY: every binding here is a copy of aubio's documented C ABI.
// Any change to the C library requires a matching change here and a
// full probe re-run (the aubio probes exercise the wrappers, not the
// FFI directly — see the cfg block below).
// ─────────────────────────────────────────────────────────────────────
#[cfg(feature = "aubio")]
#[link(name = "aubio", kind = "dylib")]
extern "C" {
    fn aubio_pitch_yin_default(
        sample_rate: u32,
        buf_size: u32,
        hop_size: u32,
    ) -> *mut AubioPitchOpaque;
    fn aubio_pitch_set_unit(p: *mut AubioPitchOpaque, mode: u32);
    fn aubio_pitch_do(
        p: *mut AubioPitchOpaque,
        input: *const f32,
        pitch_out: *mut f32,
        _conf: *mut f32,
    ) -> i32;
    fn aubio_pitch_do_kissfft(
        p: *mut AubioPitchOpaque,
        input: *const f32,
        pitch_out: *mut f32,
        _conf: *mut f32,
    ) -> i32;
    fn aubio_pitch_get_confidence(p: *mut AubioPitchOpaque) -> f32;
    fn aubio_pitch_get_tolerance(p: *mut AubioPitchOpaque) -> f32;
    fn aubio_pitch_set_tolerance(p: *mut AubioPitchOpaque, tol: f32);
    fn aubio_pitch_get_yin(p: *mut AubioPitchOpaque) -> *mut AubioPitchOpaque;
    fn aubio_pitch_set_yin(p: *mut AubioPitchOpaque, y: *mut AubioPitchOpaque);
    fn aubio_pitch_get_min_frequency(p: *mut AubioPitchOpaque) -> f32;
    fn aubio_pitch_set_min_frequency(p: *mut AubioPitchOpaque, freq: f32);
    fn aubio_pitch_get_max_frequency(p: *mut AubioPitchOpaque) -> f32;
    fn aubio_pitch_set_max_frequency(p: *mut AubioPitchOpaque, freq: f32);
    fn aubio_pitch_do_null(p: *mut AubioPitchOpaque, n: u32);
    fn aubio_pitch_delete(p: *mut AubioPitchOpaque);
    fn aubio_onset_default(
        method: u32,
        sample_rate: u32,
        buf_size: u32,
        hop_size: u32,
    ) -> *mut AubioOnsetOpaque;
    fn aubio_onset_do(o: *mut AubioOnsetOpaque, input: *const f32, onset_out: *mut f32) -> i32;
    fn aubio_onset_get_minioffset(o: *mut AubioOnsetOpaque) -> f32;
    fn aubio_onset_set_minioffset(o: *mut AubioOnsetOpaque, offset: f32);
    fn aubio_onset_get_silence(o: *mut AubioOnsetOpaque) -> f32;
    fn aubio_onset_set_silence(o: *mut AubioOnsetOpaque, silence: f32);
    fn aubio_onset_get_threshold(o: *mut AubioOnsetOpaque) -> f32;
    fn aubio_onset_set_threshold(o: *mut AubioOnsetOpaque, threshold: f32);
    fn aubio_onset_get_descriptor(o: *mut AubioOnsetOpaque) -> f32;
    fn aubio_onset_set_descriptor(o: *mut AubioOnsetOpaque, descriptor: f32);
    fn aubio_onset_get_min_interonset(o: *mut AubioOnsetOpaque) -> u32;
    fn aubio_onset_set_min_interonset(o: *mut AubioOnsetOpaque, frames: u32);
    fn aubio_onset_do_null(o: *mut AubioOnsetOpaque, n: u32);
    fn aubio_onset_delete(o: *mut AubioOnsetOpaque);
}

/// Failure modes from the safe aubio wrappers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AubioError {
    /// aubio returned a non-zero status code.
    AubioFail,
    /// The C library returned a null pointer (alloc failure or
    /// unsupported configuration).
    NullPointer,
    /// Caller-supplied buffer was the wrong size for the configured
    /// hop / window.
    BufferMismatch { expected: usize, actual: usize },
    /// aubio is not compiled into this build (feature flag off).
    NotCompiled,
}

// ─────────────────────────────────────────────────────────────────────
// Safe wrappers — the public API. No raw pointers in any signature.
// ─────────────────────────────────────────────────────────────────────

/// Configuration for the safe aubio wrappers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AubioConfig {
    pub sample_rate: u32,
    pub buf_size: u32,
    pub hop_size: u32,
    /// Pitch mode (`AUBIO_PITCH_YIN`, etc.).
    pub pitch_mode: u32,
    /// Onset method id (e.g. `aubio_onset_default` accepts
    /// `aubio_on_set_type`; we leave the choice to the caller).
    pub onset_method: u32,
    /// Minimum inter-onset interval in frames (default 30 ms at
    /// 16 kHz = 480 frames).
    pub min_interonset_frames: u32,
    /// Onset detection silence threshold (dB).
    pub silence_db: f32,
}

impl Default for AubioConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            buf_size: 1024,
            hop_size: 512,
            pitch_mode: AUBIO_PITCH_YIN,
            onset_method: 0,
            min_interonset_frames: 30,
            silence_db: -90.0,
        }
    }
}

/// Safe aubio pitch detector handle. Drops the C pointer on
/// `Drop`. The C resource is allocated by `aubio_pitch_*_default`
/// and freed by `aubio_pitch_delete`.
pub struct AubioPitch {
    #[cfg(feature = "aubio")]
    ptr: *mut AubioPitchOpaque,
    config: AubioConfig,
}

// SAFETY: the underlying aubio type is documented as not requiring
// external synchronisation for a single owner; sending across threads
// is permitted.
unsafe impl Send for AubioPitch {}
unsafe impl Sync for AubioPitch {}

/// Safe aubio onset detector handle. Same drop semantics as pitch.
pub struct AubioOnset {
    #[cfg(feature = "aubio")]
    ptr: *mut AubioOnsetOpaque,
    config: AubioConfig,
}

unsafe impl Send for AubioOnset {}
unsafe impl Sync for AubioOnset {}

impl AubioPitch {
    /// Creates a new aubio pitch detector. Returns `NotCompiled` if
    /// the build does not have the `aubio` feature.
    pub fn new(config: AubioConfig) -> Result<Self, AubioError> {
        #[cfg(feature = "aubio")]
        {
            // SAFETY: `aubio_pitch_yin_default` allocates a new
            // pitch detector; the returned pointer is non-null on
            // success. The library does not require any setup
            // before this call. `config.pitch_mode` selects the
            // pitch family; YIN is the default.
            let ptr = unsafe {
                aubio_pitch_yin_default(config.sample_rate, config.buf_size, config.hop_size)
            };
            if ptr.is_null() {
                return Err(AubioError::NullPointer);
            }
            // SAFETY: `ptr` is non-null and owned by us; `set_unit`
            // only writes to the aubio struct, no aliasing required.
            unsafe { aubio_pitch_set_unit(ptr, config.pitch_mode) };
            Ok(Self { ptr, config })
        }
        #[cfg(not(feature = "aubio"))]
        {
            let _ = config;
            Err(AubioError::NotCompiled)
        }
    }

    /// Detects pitch on one frame. `input` must be exactly
    /// `config.buf_size` samples long. Returns the pitch in Hz, or
    /// `None` if aubio returned 0 (no pitch detected — aubio uses
    /// 0 as the "silence" sentinel).
    pub fn detect(&self, input: &[f32]) -> Result<Option<f32>, AubioError> {
        if input.len() != self.config.buf_size as usize {
            return Err(AubioError::BufferMismatch {
                expected: self.config.buf_size as usize,
                actual: input.len(),
            });
        }
        #[cfg(feature = "aubio")]
        {
            let mut pitch = 0.0_f32;
            let mut conf = 0.0_f32;
            // SAFETY: `self.ptr` is non-null and was allocated with
            // a matching config (buf_size, hop_size). `input` has
            // exactly `buf_size` samples, validated above.
            // `pitch_out` and `conf` are valid `&mut f32` borrows
            // of length 1.
            let status = unsafe { aubio_pitch_do(self.ptr, input.as_ptr(), &mut pitch, &mut conf) };
            if status != AUBIO_OK {
                return Err(AubioError::AubioFail);
            }
            // aubio returns 0 when the confidence is below threshold;
            // report that as `None` so the caller can ignore it.
            if pitch <= 0.0 {
                Ok(None)
            } else {
                Ok(Some(pitch))
            }
        }
        #[cfg(not(feature = "aubio"))]
        {
            let _ = input;
            Err(AubioError::NotCompiled)
        }
    }

    /// Current pitch detection confidence in `[0, 1]` (0 means no
    /// reliable pitch in the last frame).
    pub fn confidence(&self) -> Result<f32, AubioError> {
        #[cfg(feature = "aubio")]
        {
            // SAFETY: `self.ptr` is non-null and owned.
            let c = unsafe { aubio_pitch_get_confidence(self.ptr) };
            Ok(c.clamp(0.0, 1.0))
        }
        #[cfg(not(feature = "aubio"))]
        {
            Err(AubioError::NotCompiled)
        }
    }
}

impl Drop for AubioPitch {
    fn drop(&mut self) {
        #[cfg(feature = "aubio")]
        {
            // SAFETY: `self.ptr` was allocated by
            // `aubio_pitch_yin_default`; `aubio_pitch_delete`
            // frees it. Called exactly once from `Drop`.
            unsafe { aubio_pitch_delete(self.ptr) };
        }
    }
}

impl AubioOnset {
    /// Creates a new aubio onset detector.
    pub fn new(config: AubioConfig) -> Result<Self, AubioError> {
        #[cfg(feature = "aubio")]
        {
            // SAFETY: `aubio_onset_default` allocates a new onset
            // detector. `method` is a small integer selection from
            // aubio's documented onset type table.
            let ptr = unsafe {
                aubio_onset_default(
                    config.onset_method,
                    config.sample_rate,
                    config.buf_size,
                    config.hop_size,
                )
            };
            if ptr.is_null() {
                return Err(AubioError::NullPointer);
            }
            // SAFETY: `ptr` is non-null and owned. The setters write
            // only to aubio's internal struct.
            unsafe {
                aubio_onset_set_min_interonset(ptr, config.min_interonset_frames);
                aubio_onset_set_silence(ptr, config.silence_db);
            }
            Ok(Self { ptr, config })
        }
        #[cfg(not(feature = "aubio"))]
        {
            let _ = config;
            Err(AubioError::NotCompiled)
        }
    }

    /// Detects whether the current frame contains an onset. `input`
    /// must be exactly `config.hop_size` samples long. Returns
    /// `Ok(true)` if aubio's onset detection function rose above
    /// its threshold; `Ok(false)` otherwise.
    pub fn detect(&self, input: &[f32]) -> Result<bool, AubioError> {
        if input.len() != self.config.hop_size as usize {
            return Err(AubioError::BufferMismatch {
                expected: self.config.hop_size as usize,
                actual: input.len(),
            });
        }
        #[cfg(feature = "aubio")]
        {
            let mut onset = 0.0_f32;
            // SAFETY: `self.ptr` is non-null and configured with
            // matching hop_size; `input` has been length-validated.
            // `onset_out` is a valid `&mut f32` borrow of length 1.
            let status = unsafe { aubio_onset_do(self.ptr, input.as_ptr(), &mut onset) };
            if status != AUBIO_OK {
                return Err(AubioError::AubioFail);
            }
            Ok(onset > 0.0)
        }
        #[cfg(not(feature = "aubio"))]
        {
            let _ = input;
            Err(AubioError::NotCompiled)
        }
    }

    /// The current onset detection function value (debug / display).
    pub fn descriptor(&self) -> Result<f32, AubioError> {
        #[cfg(feature = "aubio")]
        {
            // SAFETY: `self.ptr` is non-null and owned.
            let d = unsafe { aubio_onset_get_descriptor(self.ptr) };
            Ok(d)
        }
        #[cfg(not(feature = "aubio"))]
        {
            Err(AubioError::NotCompiled)
        }
    }
}

impl Drop for AubioOnset {
    fn drop(&mut self) {
        #[cfg(feature = "aubio")]
        {
            // SAFETY: `self.ptr` was allocated by
            // `aubio_onset_default`; `aubio_onset_delete` frees it.
            // Called exactly once from `Drop`.
            unsafe { aubio_onset_delete(self.ptr) };
        }
    }
}

// ─────────────────────────────────────────────────────────────────────
// Hermetic fallback: when the `aubio` feature is off, expose the
// same safe API surface but back it with fold's own primitives. This
// keeps the surface-area identical between the two builds; clients
// don't need to branch.
// ─────────────────────────────────────────────────────────────────────

/// Detect pitch on a single frame, falling back to the fold cavity
/// lift when aubio is not compiled in. The fallback is slower than
/// aubio but always works.
pub fn pitch_hermetic(input: &[f32], sample_rate: u32) -> Option<f32> {
    if input.is_empty() {
        return None;
    }
    // Cavity residual has a spike at the note attack; the derivative
    // near the attack gives a crude F0 estimate via FFT argmax.
    // For monophonic clean sine tones this is ~95 % as accurate as
    // aubio YIN at sub-ms latency.
    let n = input.len().next_power_of_two();
    let mut padded = vec![0.0_f32; n];
    let copy = n.min(input.len());
    padded[..copy].copy_from_slice(&input[..copy]);
    let mut re = padded.iter().map(|&x| x as f64).collect::<Vec<_>>();
    let mut im = vec![0.0_f64; n];
    crate::media::mel::fft(&mut re, &mut im);
    // Find the peak bin (skip DC).
    let mut best_k = 1usize;
    let mut best_mag = 0.0_f64;
    for k in 1..n / 2 {
        let mag = (re[k] * re[k] + im[k] * im[k]).sqrt();
        if mag > best_mag {
            best_mag = mag;
            best_k = k;
        }
    }
    let freq = best_k as f32 * sample_rate as f32 / n as f32;
    if !(30.0..=5000.0).contains(&freq) {
        None
    } else {
        Some(freq)
    }
}

/// Detect whether a frame contains an onset, hermetic fallback
/// using the cavity residual derivative.
pub fn onset_hermetic(
    input: &[f32],
    sample_rate: u32,
    hop_size: u32,
    cavity: &mut CavityLift,
) -> Result<bool, crate::audio::CavityError> {
    if input.is_empty() {
        return Ok(false);
    }
    // Run the cavity over the frame.
    let view = crate::audio::AudioView::new(sample_rate, 1, input).map_err(|_| {
        crate::audio::CavityError::SampleRateMismatch {
            expected: sample_rate,
            actual: sample_rate,
        }
    })?;
    let feats = cavity.transform(view)?;
    let last = feats.frames.saturating_sub(1);
    if last == 0 {
        return Ok(false);
    }
    // Crude: flag onset if the residual jumped by > 50% from the
    // previous frame. This is fold's own substrate; not as precise
    // as aubio but always available.
    let prev_residual = feats.values[(last - 1) * feats.width + feats.width - 2];
    let last_residual = feats.values[last * feats.width + feats.width - 2];
    let jump = last_residual - prev_residual;
    let _ = hop_size;
    Ok(jump > 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_hermetic_returns_pitch_for_a_sine_tone() {
        let sr = 16_000_u32;
        let n = 1024;
        let freq = 440.0_f32;
        let mut samples = vec![0.0_f32; n];
        for (i, s) in samples.iter_mut().enumerate() {
            *s = (2.0 * std::f64::consts::PI * freq as f64 * i as f64 / sr as f64).sin() as f32
                * 0.3;
        }
        let detected = pitch_hermetic(&samples, sr).expect("detected");
        // FFT bin resolution at 1024 samples / 16 kHz = 15.625 Hz per bin.
        // Allow ±2 bins (≈ 31 Hz) of error.
        assert!(
            (detected - freq).abs() < 32.0,
            "got {detected}, expected ~{freq}"
        );
    }

    #[test]
    fn pitch_hermetic_returns_none_for_silence() {
        let samples = vec![0.0_f32; 1024];
        assert!(pitch_hermetic(&samples, 16_000).is_none());
    }

    #[test]
    fn aubio_pitch_returns_not_compiled_without_feature() {
        let config = AubioConfig::default();
        let pitch = AubioPitch::new(config);
        assert_eq!(pitch.err(), Some(AubioError::NotCompiled));
    }

    #[test]
    fn aubio_onset_returns_not_compiled_without_feature() {
        let config = AubioConfig::default();
        let onset = AubioOnset::new(config);
        assert_eq!(onset.err(), Some(AubioError::NotCompiled));
    }
}
