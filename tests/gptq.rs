//! GPTQ-ternary gates: error-feedback beats naive rounding on the metric the model feels; the
//! balanced-trit planes (Path B) reconstruct the affine codes (Path A) exactly.

use modelfold::foldtrain::{CpuBackend, GramBackend};
use modelfold::quant::gptq::{gptq_affine, gptq_ternary, output_error, round_ternary};

/// The naive per-block asymmetric affine fit — bit-for-bit what `decode_common::pack_proj` does
/// (min/max, no error-feedback). The baseline `gptq_affine` must beat.
fn naive_affine(w: &[f32], out: usize, n: usize, levels: u32, group: usize) -> Vec<f32> {
    let lvl = levels as f32;
    let mut wq = vec![0f32; out * n];
    for o in 0..out {
        let mut g0 = 0;
        while g0 < n {
            let g1 = (g0 + group).min(n);
            let lo = (g0..g1).map(|j| w[o * n + j]).fold(f32::INFINITY, f32::min);
            let hi = (g0..g1)
                .map(|j| w[o * n + j])
                .fold(f32::NEG_INFINITY, f32::max);
            let d = if hi > lo { (hi - lo) / lvl } else { 1.0 };
            for j in g0..g1 {
                let q = ((w[o * n + j] - lo) / d).round().clamp(0.0, lvl);
                wq[o * n + j] = d * q + lo;
            }
            g0 = g1;
        }
    }
    wq
}

/// Deterministic xorshift in [−0.5, 0.5).
fn rng(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 40) as f32 / 16_777_216.0 - 0.5
}

/// Build a synthetic `(W, X)` with unequal per-channel activation energy, and the calibration Gram
/// `G = XᵀX` via the shared [`foldtrain`] backend (the same `U = XᵀX` accumulate GPTQ feeds on).
fn setup(out: usize, n: usize, t: usize, seed: u64) -> (Vec<f32>, Vec<f64>) {
    let mut s = seed;
    let w: Vec<f32> = (0..out * n).map(|_| rng(&mut s)).collect();
    // Real activations are CORRELATED (channels share latent structure), so the calibration Gram is
    // strongly non-diagonal — the regime GPTQ exists for: a column's residual, fed through H⁻¹,
    // genuinely cancels output error on the coupled columns. A per-token shared latent + unequal
    // channel gains builds that coupling (independent channels → diagonal H → nothing to feed).
    let gain: Vec<f32> = (0..n)
        .map(|j| if j % 3 == 0 { 6.0 } else { 0.25 })
        .collect();
    let shared: Vec<f32> = (0..t).map(|_| rng(&mut s)).collect();
    let x: Vec<f32> = (0..t * n)
        .map(|i| {
            let (ti, j) = (i / n, i % n);
            (rng(&mut s) + 0.9 * shared[ti]) * gain[j]
        })
        .collect();
    let xf: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let mut gram = vec![0f64; n * n];
    CpuBackend.gram(&xf, t, n, &mut gram, 1.0); // G = XᵀX
    (w, gram)
}

/// The whole thesis: at `L = 3` (3 trits, the 4-bit→ternary target), error-feedback lands a
/// strictly smaller OUTPUT distortion than naive rounding — the residual it pushes forward is
/// distortion it does not pay.
#[test]
fn gptq_beats_round_l3() {
    let (out, n, t) = (16usize, 96usize, 128usize);
    let (w, gram) = setup(out, n, t, 0x1234_5678);
    let group = 32;
    let fed = gptq_ternary(&w, out, n, &gram, 3, group);
    let raw = round_ternary(&w, out, n, 3, group);
    let e_fed = output_error(&w, &fed.wq, out, n, &gram);
    let e_raw = output_error(&w, &raw.wq, out, n, &gram);
    assert!(
        e_fed < e_raw,
        "error-feedback {e_fed:.4e} must beat naive round {e_raw:.4e}"
    );
    // 3 trits over the 4-bit range should be a small forward distortion outright.
    assert!(
        e_fed < 0.05,
        "L=3 GPTQ distortion {e_fed:.4e} unexpectedly large"
    );
}

/// The carrier-chart integration: GPTQ error-feedback into the SAME asymmetric affine chart the
/// GPU decode reads (`w=d·q+lo`) beats the naive min/max pack on output distortion — at both the
/// 2-bit (levels=3) and 4-bit (levels=15) carrier widths. This is the drop-in `pack_proj` fix.
#[test]
fn gptq_affine_beats_naive_pack() {
    let (out, n, t) = (16usize, 96usize, 128usize);
    let (w, gram) = setup(out, n, t, 0x0FF1_CE55);
    for levels in [3u32, 15] {
        let ch = gptq_affine(&w, out, n, &gram, levels, 32);
        let naive = naive_affine(&w, out, n, levels, 32);
        let e_gptq = output_error(&w, &ch.wq, out, n, &gram);
        let e_naive = output_error(&w, &naive, out, n, &gram);
        assert!(
            e_gptq < e_naive,
            "levels={levels}: gptq {e_gptq:.4e} must beat naive {e_naive:.4e}"
        );
        assert!(
            ch.codes.iter().all(|&q| u32::from(q) <= levels),
            "codes exceed the carrier width"
        );
    }
}

/// Path B ≡ Path A: summing the balanced-trit Q2 planes reproduces the affine dequant bit-for-bit
/// (`balanced_ternary_lossless` / `dot_plane_sum`) — the two consumptions are one code set.
#[test]
fn planes_reconstruct_affine() {
    let (out, n, t) = (8usize, 48usize, 64usize);
    let (w, gram) = setup(out, n, t, 0xBEEF_CAFE);
    for levels in [1u32, 2, 3] {
        let q = gptq_ternary(&w, out, n, &gram, levels, 24);
        let planes = q.trit_planes();
        assert_eq!(planes.len() as u32, levels);
        let back = q.dequant_planes(&planes);
        assert!(
            q.wq.iter()
                .zip(&back)
                .all(|(a, b)| (a - b).abs() <= 1e-4 * a.abs().max(1.0)),
            "L={levels}: plane sum must reconstruct the affine golden"
        );
        // every plane code is a genuine trit {0,1,2}.
        assert!(planes.iter().all(|p| p.code.iter().all(|&c| c <= 2)));
    }
}
