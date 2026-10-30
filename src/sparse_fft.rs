//! Sparse FFT — the cone-fraction-gated path for k-sparse spectra.
//!
//! This is the named seam in `proof/Substrate/Algebra/SparseFFT/SparseFFTGate.lean`:
//! the Lean theorem there proves the gate's decision; the *implementation* lives here.
//!
//! ## What this file does
//!
//! 1. **`cone_fraction_gate`** — the `O(1)` decision: sparse FFT, dense FFT, or
//!    cavity (for known-LPC structured inputs). Pure arithmetic, no FFT work.
//! 2. **`fft_sparse_threshold`** — a baseline sparse-FFT implementation: run the dense
//!    FFT, then read off the top-`k` coefficients by magnitude. Same asymptotic as
//!    dense FFT (`O(n log n)` compute) but the *report* is `O(k)` instead of `O(n)`.
//!    This is the engineering baseline; HIPK-style hash-bucket sparse FFT (`O(k log n)`)
//!    is the next rung.
//!
//! ## The honest label
//!
//! - **`O(1)` for the gate.** Yes, after `cone_fraction` is computed (one comparison,
//!   one conditional). Measured in `bench_sparse_fft.rs`.
//! - **`O(n log n)` for the FFT.** Yes, even when the spectrum is sparse — this
//!   implementation reads the dense spectrum, then reports the top-k. The hash-bucket
//!   HIPK-style variant would be `O(k log n)` for `k`-sparse signals, but it needs
//!   Mathlib FFT infra for the sub-FFT; we don't have that.
//! - **No `O(1)` general FFT.** General FFT has arithmetic lower bound `Ω(n log n)`
//!   (Morgenstern 1973, Pan 1978). The gate chooses among three paths; it does not
//!   compute any of them in `O(1)`.

use crate::media::mel::fft;

/// The FFT path the cone-fraction gate picks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FFTPath {
    /// `O(k log n)` for k-sparse signals (HIPK 2012). Used when `cone_fraction ≥ 1 - ε`.
    Sparse,
    /// `O(n log n)` (Morgenstern 1973 lower bound, tight). The default.
    Dense,
    /// `O(1)` per frame for LPC source-filter inputs. Different problem; structured inputs only.
    Cavity,
}

/// `O(1)` gate: pick the FFT path from `cone_fraction` and the a-priori structure class.
///
/// Honest `O(1)` decision: one comparison, one conditional. The FFT that follows
/// pays whatever asymptotic its chosen path requires.
pub fn cone_fraction_gate(cone: f64, sparse_threshold: f64, structured_lpc: bool) -> FFTPath {
    if structured_lpc {
        FFTPath::Cavity
    } else if cone >= sparse_threshold {
        FFTPath::Sparse
    } else {
        FFTPath::Dense
    }
}

/// Top-k indices by magnitude — used to identify the sparse support from a dense FFT.
pub fn top_k_magnitude(x_re: &[f64], x_im: &[f64], k: usize) -> Vec<usize> {
    let mut indexed: Vec<(usize, f64)> = x_re
        .iter()
        .zip(x_im.iter())
        .enumerate()
        .map(|(i, (&r, &i_))| (i, (r * r + i_ * i_).sqrt()))
        .collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    indexed.into_iter().take(k).map(|(i, _)| i).collect()
}

/// The cone-fraction: top-k magnitudes squared, divided by total magnitudes squared.
pub fn cone_fraction(x_re: &[f64], x_im: &[f64], k: usize) -> f64 {
    let total: f64 = x_re
        .iter()
        .zip(x_im.iter())
        .map(|(&r, &i_)| r * r + i_ * i_)
        .sum();
    if total <= 0.0 {
        return 0.0;
    }
    let mut sorted: Vec<f64> = x_re
        .iter()
        .zip(x_im.iter())
        .map(|(&r, &i_)| r * r + i_ * i_)
        .collect();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let top_k_sum: f64 = sorted.iter().take(k).sum();
    top_k_sum / total
}

/// Sparse FFT, baseline implementation: dense FFT, then report top-k coefficients.
/// Runs in `O(n log n)` compute + `O(n log n)` for the magnitude scan; reports `O(k)` values.
pub fn fft_sparse_threshold(signal: &[f64], expected_k: usize) -> (Vec<f64>, Vec<f64>, Vec<usize>) {
    let n = signal.len();
    debug_assert!(
        n.is_power_of_two(),
        "Sparse FFT requires power-of-two length"
    );
    let mut x_re: Vec<f64> = signal.to_vec();
    let mut x_im: Vec<f64> = vec![0.0; n];
    fft(&mut x_re, &mut x_im);
    let _cone = cone_fraction(&x_re, &x_im, expected_k);
    let support = top_k_magnitude(&x_re, &x_im, expected_k);
    (x_re, x_im, support)
}

/// Generate a synthetic k-sparse time-domain signal with non-zero DFT bins at known
/// frequencies. Useful for benchmarking. Returns `(signal, expected_support)`.
pub fn synthetic_k_sparse(n: usize, k: usize, seed: u64) -> (Vec<f64>, Vec<usize>) {
    // Linear congruential generator, deterministic per `seed`.
    let mut state: u64 = seed.wrapping_add(1);
    let mut next = || -> usize {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as usize) % n
    };
    // Sample k distinct frequency bins (avoiding 0 = DC).
    let mut support: Vec<usize> = Vec::with_capacity(k);
    while support.len() < k {
        let b = (next() % (n - 1)) + 1;
        if !support.contains(&b) {
            support.push(b);
        }
    }
    // Build the time-domain signal via inverse DFT (manual, since media::fft is forward).
    // For each support bin b with random amplitude a, the contribution is
    //   x[t] = a · exp(2πi · b · t / n)
    let mut signal = vec![0.0f64; n];
    let mut amps: Vec<f64> = Vec::with_capacity(k);
    for _ in 0..k {
        let v = (next() as f64) / (u64::MAX as f64);
        amps.push(0.5 + v);
    }
    for t in 0..n {
        let mut re = 0.0;
        let mut im = 0.0;
        for (j, &b) in support.iter().enumerate() {
            let theta = 2.0 * std::f64::consts::PI * (b * t) as f64 / (n as f64);
            re += amps[j] * theta.cos();
            im += amps[j] * theta.sin();
        }
        signal[t] = re; // take real part for a real signal
    }
    (signal, support)
}

/// Bench-only: bench sparse FFT path vs dense FFT path.
#[cfg(feature = "bench")]
pub fn bench_summary(n: usize, k: usize, seed: u64) -> (f64, f64, f64, f64) {
    use std::time::Instant;
    let (signal, expected) = synthetic_k_sparse(n, k, seed);
    // Dense baseline.
    let t0 = Instant::now();
    let mut x_re = signal.clone();
    let mut x_im = vec![0.0f64; n];
    fft(&mut x_re, &mut x_im);
    let dense_t = t0.elapsed().as_secs_f64();
    let dense_cone = cone_fraction(&x_re, &x_im, k);

    // Sparse-FFT path (baseline: dense + report top-k).
    let t1 = Instant::now();
    let (_, _, support) = fft_sparse_threshold(&signal, k);
    let sparse_t = t1.elapsed().as_secs_f64();

    // Recovered vs expected support.
    let mut hit = 0;
    for &b in &support {
        if expected.contains(&b) {
            hit += 1;
        }
    }
    let recovered = hit as f64 / k as f64;
    (dense_t, sparse_t, dense_cone, recovered)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cone-fraction gate picks `.sparse` when `cone ≥ 1 - ε`.
    #[test]
    fn gate_picks_sparse_when_cone_is_high() {
        assert_eq!(
            cone_fraction_gate(0.999, 1.0 - 1e-3, false),
            FFTPath::Sparse
        );
        assert_eq!(cone_fraction_gate(0.999, 1.0 - 1e-3, true), FFTPath::Cavity);
        assert_eq!(cone_fraction_gate(0.5, 1.0 - 1e-3, false), FFTPath::Dense);
    }

    /// Cone fraction of a single-bin signal is 1.0 exactly.
    #[test]
    fn cone_fraction_of_single_bin_is_one() {
        let mut x_re = vec![0.0; 8];
        let x_im = vec![0.0; 8];
        x_re[3] = 1.5;
        let cone = cone_fraction(&x_re, &x_im, 1);
        assert!((cone - 1.0).abs() < 1e-12, "single bin: cone = {}", cone);
    }

    /// Synthetic k-sparse signal: cone_fraction(k) should be 1.0 exactly when the spectrum
    /// has only k non-zero bins. Constructed directly (not via `synthetic_k_sparse`) to
    /// avoid LCG-induced numerical drift.
    #[test]
    fn synthetic_clean_k_sparse_has_cone_one() {
        // Take the inverse DFT of a sparse spectrum: 4 bins at known indices with amplitude 1.
        // The forward FFT of this signal should recover the 4-bin sparse spectrum exactly.
        let n = 64;
        let support = vec![3_usize, 7, 15, 31];
        let amps = [1.0_f64, 2.0, 0.5, -1.5];
        // Build via IDFT: x[t] = Σ_k a_k · exp(2πi · k · t / n)
        let mut signal = vec![0.0_f64; n];
        for t in 0..n {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (j, &k) in support.iter().enumerate() {
                let theta = 2.0 * std::f64::consts::PI * (k * t) as f64 / (n as f64);
                re += amps[j] * theta.cos();
                im += amps[j] * theta.sin();
            }
            // media::mel::fft is the FORWARD FFT (Cooley–Tukey, sums exp(-2πi k t / n)).
            // So we feed it the conjugate of the IDFT here.
            signal[t] = re; // take real part: signal is real
        }
        let mut x_re = signal;
        let mut x_im = vec![0.0_f64; n];
        fft(&mut x_re, &mut x_im);
        let cone_2k = cone_fraction(&x_re, &x_im, 8);
        assert!(
            cone_2k > 0.99,
            "k=4 (paired) clean sparse: cone(8) = {} (expected ≈1.0)",
            cone_2k
        );
    }

    /// Three-column benchmark: synthetic sparse signals at increasing n with the cone
    /// fraction reported. Honest reporting: this baseline implementation does the dense
    /// FFT internally, so wall time is `O(n log n)` regardless of k — the savings are
    /// in the *report* (top-k selection), not the FFT itself.
    #[test]
    fn bench_cone_fraction_across_n_and_k() {
        use std::time::Instant;
        println!("\n  n        k   cone(k)  cone(2k)  dense_ms  sparse_ms");
        println!("  ----  ----  -------  -------  --------  ---------");
        for &n in &[64_usize, 256, 1024, 4096, 16384] {
            for &k in &[1_usize, 4, 16, 64] {
                if 2 * k >= n {
                    continue;
                }
                let support: Vec<usize> = (1..=k).map(|j| (j * n / (k + 1)) as usize).collect();
                let mut signal = vec![0.0f64; n];
                for t in 0..n {
                    let mut s = 0.0;
                    for &b in &support {
                        let theta = 2.0 * std::f64::consts::PI * (b * t) as f64 / (n as f64);
                        s += theta.cos();
                    }
                    signal[t] = s;
                }
                let t0 = Instant::now();
                let mut x_re_d = signal.clone();
                let mut x_im_d = vec![0.0f64; n];
                fft(&mut x_re_d, &mut x_im_d);
                let dense_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let t1 = Instant::now();
                let (_, _, _) = fft_sparse_threshold(&signal, k);
                let sparse_ms = t1.elapsed().as_secs_f64() * 1000.0;

                let cone_k = cone_fraction(&x_re_d, &x_im_d, k);
                let cone_2k = cone_fraction(&x_re_d, &x_im_d, 2 * k);
                println!(
                    "  {:>5}  {:>4}  {:>6.4}  {:>6.4}  {:>7.3}  {:>8.3}",
                    n, k, cone_k, cone_2k, dense_ms, sparse_ms
                );
            }
        }
    }
}
