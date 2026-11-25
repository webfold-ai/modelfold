//! quant — merged module.
//!
//! Was 5 sibling files (gptq.rs, lqquant.rs, q20.rs, seal.rs, veccode.rs), one subsystem
//! split across separate names. Each is now an inline submodule:
//! `crate::quant::<name>`. Same items, same tests, one file.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

pub mod gptq {
    //! GPTQ-ternary — error-feedback quantization of an *existing* model to balanced trits.
    //!
    //! A weight quantizer that minimizes `‖W − Ŵ‖²` minimizes the wrong thing: the model feels the
    //! OUTPUT distortion `‖(W − Ŵ)Xᵀ‖²`. GPTQ compensates — quantize a column, then push its residual
    //! onto the not-yet-quantized columns through the inverse Hessian `H⁻¹` (`H = XᵀX + damping`). It is
    //! the closed-form training fold ([`crate::foldtrain`]) turned on quantization: this module reuses
    //! [`crate::foldtrain::solve_spd`] to form `H⁻¹` (one jitter-guarded factorization, `Train.drag_posDef`)
    //! rather than carry a second one.
    //!
    //! **Why ternary, and why post-hoc.** `levels = L` balanced trits give `maxlev = (3^L − 1)/2` codes
    //! `c ∈ {−maxlev, …, +maxlev}`. `L = 3` (27 levels) covers the 4-bit dynamic range and lands within
    //! ~1% of fp16 on real weights (`spinor-ttl/bench/ternary_descent.py`) — while quantizing a model   CITATION-EXEMPT: `spinor-ttl`, a tree outside `fold`
    //! that already exists, which a from-scratch ternary basis (BitNet, Bonsai) structurally cannot do.
    //! `L = 1` (a single trit, true 1.58-bit) is the ¼-transport multiply-free floor, but it is a
    //! *training* property (`ternary_lossless_iff`) — only reachable from a ternary basis, not by
    //! quantizing fp16 — so it is out of scope here.
    //!
    //! **Two consumptions of the one code set** (a library supports both):
    //! - **Path A — the affine code chart.** [`Quant::codes`] + [`Quant::scale`] IS the `(code, d, m)`
    //!   chart the DP4A carriers read (`w ≈ d·c`, the same shape as [`crate::quant::seal`] / [`crate::simt::Carrier`]);
    //!   the 27 levels ride a wide carrier and the dot is an integer multiply-accumulate.
    //! - **Path B — the balanced-trit planes.** [`Quant::trit_planes`] splits each code
    //!   `c = Σ_k tₖ·3ᵏ`, `tₖ ∈ {−1,0,+1}` (`TernaryDP4A.balanced_ternary_lossless`), into `L` planes. Each plane is
    //!   a [`crate::simt::Carrier::Q2`] chart (`{0,1,2}` codes, `w = place·s·(q−1)`), so the dot is the
    //!   multiply-free `Σ₊ − Σ₋` (`TernaryDP4A.ternary_dot_two_mask`) and the planes recombine by place value
    //!   (`TernaryDP4A.dot_plane_sum`). Same numbers as Path A; the multiply-free win is realized on multiplier-poor /
    //!   energy-bound substrates (`InstructionEnergy.transport_is_majority`) and the transport floor is
    //!   `TernaryDP4A.ternary_transport_floor`.
    //!
    //! Port of `spinor-ttl/bench/ternary_descent.py::gptq_ternary`. The round-to-trit projection is exact
    //! on trits (`TernaryDP4A.sgn_fixes_ternary`) and the dropped residual is bounded (`TernaryDP4A.residual_bound`).

    use crate::foldtrain::solve_spd;

    /// A GPTQ result: integer trit codes, per-row/per-group scales, and the dequantized golden.
    /// `codes`/`scale` are Path A (the affine chart); [`Quant::trit_planes`] is Path B.
    pub struct Quant {
        /// Balanced integer codes `c ∈ [−maxlev, maxlev]`, row-major `[out, n]`.
        pub codes: Vec<i8>,
        /// Per-row, per-group scale `s` (`w ≈ s·c`), row-major `[out, groups]`.
        pub scale: Vec<f32>,
        /// The dequantized weights `Ŵ = s·c`, row-major `[out, n]` — the CPU golden the kernel matches.
        pub wq: Vec<f32>,
        /// Output rows.
        pub out: usize,
        /// Contraction width (columns).
        pub n: usize,
        /// Group (block) length along `n` — the scale granularity, and the Q2 block for Path B.
        pub group: usize,
        /// Trits per weight (`L`).
        pub levels: u32,
    }

    impl Quant {
        /// The largest code magnitude, `(3^L − 1)/2`.
        #[must_use]
        pub fn maxlev(&self) -> i64 {
            (3i64.pow(self.levels) - 1) / 2
        }

        /// Number of groups (blocks) along `n`.
        #[must_use]
        pub fn groups(&self) -> usize {
            self.n.div_ceil(self.group)
        }
    }

    /// One balanced-ternary plane in the [`crate::simt::Carrier::Q2`] chart: `{0,1,2}` codes with
    /// per-(row, group) `(d, m) = (place·s, −place·s)`, so `d·q + m = place·s·(q−1) = place·s·t`.
    pub struct Q2Plane {
        /// Place value `3ᵏ` for plane `k` — how this plane's ternary dot recombines with the others.
        pub place: i64,
        /// Per-(row, group) scale `d = place·s`, row-major `[out, groups]`.
        pub d: Vec<f32>,
        /// Per-(row, group) offset `m = −place·s`, row-major `[out, groups]`.
        pub m: Vec<f32>,
        /// The `{0,1,2}` trit codes (`q = t + 1`), row-major `[out, n]`.
        pub code: Vec<u8>,
    }

    /// Quantize `w` (`[out, n]`, row-major) to `levels` balanced trits with GPTQ error-feedback over
    /// the calibration Gram `gram` (`[n, n]`, `= XᵀX`). `group` is the scale/block granularity along `n`.
    ///
    /// Reuses [`crate::foldtrain::solve_spd`] to form `H⁻¹` (single source of truth, jitter-guarded).
    #[must_use]
    pub fn gptq_ternary(
        w: &[f32],
        out: usize,
        n: usize,
        gram: &[f64],
        levels: u32,
        group: usize,
    ) -> Quant {
        assert_eq!(w.len(), out * n);
        assert_eq!(gram.len(), n * n);
        assert!(group > 0 && levels >= 1);
        let maxlev = ((3i64.pow(levels) - 1) / 2) as f64;
        let groups = n.div_ceil(group);
        let hi = feedback_hi(gram, n);

        let mut wk: Vec<f64> = w.iter().map(|&x| f64::from(x)).collect();
        let mut codes = vec![0i8; out * n];
        let mut scale = vec![0f32; out * groups];
        let mut wq = vec![0f32; out * n];
        let mut g0 = 0;
        let mut gi = 0;
        while g0 < n {
            let g1 = (g0 + group).min(n);
            // per-row scale over this group of the CURRENT (error-fed) W — max-abs / maxlev.
            for o in 0..out {
                let mx = (g0..g1).map(|j| wk[o * n + j].abs()).fold(0.0f64, f64::max);
                let s = (mx / maxlev).max(1e-12);
                scale[o * groups + gi] = s as f32;
                for j in g0..g1 {
                    let hijj = hi[j * n + j];
                    let wv = wk[o * n + j];
                    let c = (wv / s).round().clamp(-maxlev, maxlev);
                    let qv = c * s;
                    codes[o * n + j] = c as i8;
                    wq[o * n + j] = qv as f32;
                    // push the residual onto columns j.. through row j of U.
                    let err = (wv - qv) / hijj;
                    for k in j..n {
                        wk[o * n + k] -= err * hi[j * n + k];
                    }
                }
            }
            g0 = g1;
            gi += 1;
        }
        Quant {
            codes,
            scale,
            wq,
            out,
            n,
            group,
            levels,
        }
    }

    /// [`gptq_ternary`] at `levels = 1` with the §18 NullSeed throne: per-group scale = **absmean**
    /// (`Model.lean` §18 — the single-trit basis's natural scale) instead of `absmax/maxlev`. With one
    /// trit, absmax zeroes every weight under half the group's largest (heavy-tailed rows collapse to
    /// ~all-zero); absmean keeps the mass. Same error-feedback over the same Gram.
    #[must_use]
    pub fn gptq_ternary_absmean(
        w: &[f32],
        out: usize,
        n: usize,
        gram: &[f64],
        group: usize,
    ) -> Quant {
        assert_eq!(w.len(), out * n);
        assert_eq!(gram.len(), n * n);
        assert!(group > 0);
        let groups = n.div_ceil(group);
        let hi = feedback_hi(gram, n);
        let mut wk: Vec<f64> = w.iter().map(|&x| f64::from(x)).collect();
        let mut codes = vec![0i8; out * n];
        let mut scale = vec![0f32; out * groups];
        let mut wq = vec![0f32; out * n];
        let mut g0 = 0;
        let mut gi = 0;
        while g0 < n {
            let g1 = (g0 + group).min(n);
            for o in 0..out {
                let mean = (g0..g1).map(|j| wk[o * n + j].abs()).sum::<f64>() / (g1 - g0) as f64;
                let s = mean.max(1e-12);
                scale[o * groups + gi] = s as f32;
                for j in g0..g1 {
                    let hijj = hi[j * n + j];
                    let wv = wk[o * n + j];
                    let c = (wv / s).round().clamp(-1.0, 1.0);
                    let qv = c * s;
                    codes[o * n + j] = c as i8;
                    wq[o * n + j] = qv as f32;
                    let err = (wv - qv) / hijj;
                    for k in j..n {
                        wk[o * n + k] -= err * hi[j * n + k];
                    }
                }
            }
            g0 = g1;
            gi += 1;
        }
        Quant {
            codes,
            scale,
            wq,
            out,
            n,
            group,
            levels: 1,
        }
    }

    /// Naive round-to-trit — the same per-group scale, NO error-feedback. The baseline GPTQ beats;
    /// the gap between this and [`gptq_ternary`] is exactly the error-feedback's worth.
    #[must_use]
    pub fn round_ternary(w: &[f32], out: usize, n: usize, levels: u32, group: usize) -> Quant {
        assert_eq!(w.len(), out * n);
        let maxlev = ((3i64.pow(levels) - 1) / 2) as f64;
        let groups = n.div_ceil(group);
        let mut codes = vec![0i8; out * n];
        let mut scale = vec![0f32; out * groups];
        let mut wq = vec![0f32; out * n];
        for o in 0..out {
            let mut g0 = 0;
            let mut gi = 0;
            while g0 < n {
                let g1 = (g0 + group).min(n);
                let mx = (g0..g1)
                    .map(|j| f64::from(w[o * n + j]).abs())
                    .fold(0.0f64, f64::max);
                let s = (mx / maxlev).max(1e-12);
                scale[o * groups + gi] = s as f32;
                for j in g0..g1 {
                    let c = (f64::from(w[o * n + j]) / s).round().clamp(-maxlev, maxlev);
                    codes[o * n + j] = c as i8;
                    wq[o * n + j] = (c * s) as f32;
                }
                g0 = g1;
                gi += 1;
            }
        }
        Quant {
            codes,
            scale,
            wq,
            out,
            n,
            group,
            levels,
        }
    }

    impl Quant {
        /// Path B: split each code `c = Σ_k tₖ·3ᵏ` into `levels` balanced-ternary planes, each a Q2
        /// chart. Recombining the plane dots by place value reproduces the affine dot exactly
        /// (`TernaryDP4A.dot_plane_sum`, `TernaryDP4A.balanced_ternary_lossless`).
        #[must_use]
        pub fn trit_planes(&self) -> Vec<Q2Plane> {
            let groups = self.groups();
            let mut planes: Vec<Q2Plane> = (0..self.levels)
                .map(|k| Q2Plane {
                    place: 3i64.pow(k),
                    d: vec![0f32; self.out * groups],
                    m: vec![0f32; self.out * groups],
                    code: vec![0u8; self.out * self.n],
                })
                .collect();
            for (bg, plane) in planes.iter_mut().enumerate() {
                let place = plane.place as f32;
                for o in 0..self.out {
                    for gi in 0..groups {
                        let s = self.scale[o * groups + gi] * place;
                        plane.d[o * groups + gi] = s; // d = place·s
                        plane.m[o * groups + gi] = -s; // m = −place·s  ⇒ d·q+m = place·s·(q−1)
                    }
                }
                let _ = bg;
            }
            for o in 0..self.out {
                for j in 0..self.n {
                    let trits =
                        balanced_trits(i32::from(self.codes[o * self.n + j]), self.levels as usize);
                    for (k, plane) in planes.iter_mut().enumerate() {
                        plane.code[o * self.n + j] = (trits[k] + 1) as u8; // t ∈ {−1,0,1} → q ∈ {0,1,2}
                    }
                }
            }
            planes
        }

        /// Dequantize Path B: sum every plane's `place·s·(q−1)` — bit-parity target is [`Quant::wq`]
        /// (Path A), the two consumptions agree by construction.
        #[must_use]
        pub fn dequant_planes(&self, planes: &[Q2Plane]) -> Vec<f32> {
            let groups = self.groups();
            let mut w = vec![0f32; self.out * self.n];
            for plane in planes {
                for o in 0..self.out {
                    for j in 0..self.n {
                        let gi = (j / self.group).min(groups - 1);
                        let d = plane.d[o * groups + gi];
                        let m = plane.m[o * groups + gi];
                        w[o * self.n + j] += d * f32::from(plane.code[o * self.n + j]) + m;
                    }
                }
            }
            w
        }
    }

    /// Relative output distortion `tr[(W−Ŵ) G (W−Ŵ)ᵀ] / tr[W G Wᵀ]` — the τ-metric the forward feels.
    #[must_use]
    pub fn output_error(w: &[f32], wq: &[f32], out: usize, n: usize, gram: &[f64]) -> f64 {
        let quad = |a: &[f32]| -> f64 {
            let mut tot = 0.0f64;
            for o in 0..out {
                let row = &a[o * n..(o + 1) * n];
                for i in 0..n {
                    let ri = f64::from(row[i]);
                    if ri == 0.0 {
                        continue;
                    }
                    let mut s = 0.0f64;
                    for j in 0..n {
                        s += gram[i * n + j] * f64::from(row[j]);
                    }
                    tot += ri * s;
                }
            }
            tot
        };
        let r: Vec<f32> = w.iter().zip(wq).map(|(a, b)| a - b).collect();
        quad(&r) / quad(w).max(1e-30)
    }

    /// The balanced-ternary digits of `c` (`c = Σ_k t[k]·3ᵏ`, each `t[k] ∈ {−1,0,+1}`), `l` digits.
    /// Exact and unique for `|c| ≤ (3^l − 1)/2` (`TernaryDP4A.balanced_ternary_lossless`).
    fn balanced_trits(mut c: i32, l: usize) -> Vec<i8> {
        let mut t = vec![0i8; l];
        for tk in t.iter_mut() {
            let mut r = c % 3;
            c /= 3;
            if r == 2 {
                r = -1;
                c += 1;
            } else if r == -2 {
                r = 1;
                c -= 1;
            }
            *tk = r as i8;
        }
        t
    }

    /// The error-feedback factor `U` (`Uᵀ U = H⁻¹`, upper-triangular `[n, n]`) from the calibration
    /// Gram: `H = G + 0.01·mean(diag)·I` (damped, dead-column guarded), `H⁻¹` via the shared SPD solve
    /// ([`crate::foldtrain::solve_spd`], one jitter-guarded factorization, `Train.drag_posDef`), then
    /// its upper Cholesky. Row `j` of `U` drives the column-`j` error-feedback (`u[j,j]` = the
    /// restricted-inverse pivot, `u[j, j..]` the spread onto the not-yet-quantized columns).
    ///
    /// A prior version of this function tried to shortcut the dense `H⁻¹` entirely, claiming
    /// `U = L⁻ᵀ` (`H = L·Lᵀ`) satisfies `Uᵀ·U = H⁻¹` directly. **That was wrong, verified numerically**
    /// (`Mᵀ·M = H⁻¹` does hold for `M = L⁻¹`, but `M` is lower triangular, and the *specific*
    /// upper-triangular factor GPTQ's column-by-column algorithm needs -- the one this function's own
    /// name promises -- is a DIFFERENT matrix: a 2×2 hand check gave `[[0.612,-0.408],[0,0.577]]` for
    /// the real `cholesky_upper(H⁻¹)` vs `[[0.5,-0.354],[0,0.707]]` for the shortcut's `L⁻ᵀ` -- not
    /// equal). Running the shortcut measurably made quantization WORSE (relative deviation 1.94 vs the
    /// naive scheme's 1.06, when calibration is supposed to reduce error below naive, not double it) --
    /// caught by that regression, not by the math alone. Reverted to the original two-Cholesky route;
    /// `solve_spd`'s own forward/backward substitution stays parallelized (`solve_spd` in
    /// `foldtrain.rs`), which is a real, verified speedup with no algorithmic change.
    fn feedback_hi(gram: &[f64], n: usize) -> Vec<f64> {
        let mean_diag: f64 = (0..n).map(|i| gram[i * n + i]).sum::<f64>() / n as f64;
        let damp = 0.01 * mean_diag;
        let mut h = gram.to_vec();
        for i in 0..n {
            h[i * n + i] += damp;
            if h[i * n + i] == 0.0 {
                h[i * n + i] = 1.0; // a dead input channel ⇒ pin its pivot (no column to feed)
            }
        }
        let mut ident = vec![0.0f64; n * n];
        for i in 0..n {
            ident[i * n + i] = 1.0;
        }
        let hinv = solve_spd(&h, &ident, n, n);
        cholesky_upper(&hinv, n)
    }

    /// Upper Cholesky `U` (`Uᵀ U = a`, `U` upper-triangular row-major `[d, d]`) of symmetric PD `a`.
    /// GPTQ-specific: [`crate::foldtrain::cholesky`] is the LOWER factor of `H`; the error-feedback
    /// needs the UPPER factor of `H⁻¹` (column-elimination order), so this small factor stays local.
    fn cholesky_upper(a: &[f64], d: usize) -> Vec<f64> {
        // The upper factor of `H^-1`, from the core's one implementation of it
        // (`apeiron::learn::solve::inv::inv_factor_upper`, `src/learn/solve/inv.rs:307`). This used
        // to be a local factorisation; the crate already depends on apeiron.
        let (aq, _, _) = crate::foldtrain::q32_pair(a, &[]);
        match apeiron::learn::solve::inv::inv_factor_upper(&aq, d) {
            Ok(u) => u.iter().map(|v| (*v as f64) / 4_294_967_296.0).collect(),
            // The core refuses a non-positive-definite matrix; so did the local loop, by clamping
            // its pivot to 1e-30. Fall back to that clamp rather than answering with noise.
            Err(_) => {
                let mut u = vec![0.0f64; d * d];
                for j in 0..d {
                    let mut s = a[j * d + j];
                    for k in 0..j {
                        s -= u[k * d + j] * u[k * d + j];
                    }
                    let ujj = s.max(1e-30).sqrt();
                    u[j * d + j] = ujj;
                    for i in (j + 1)..d {
                        let mut s = a[j * d + i];
                        for k in 0..j {
                            s -= u[k * d + j] * u[k * d + i];
                        }
                        u[j * d + i] = s / ujj;
                    }
                }
                u
            }
        }
    }

    /// The carrier's asymmetric affine chart — codes `q ∈ 0..=levels`, per-(row, group) `(d, lo)`,
    /// dequant `w ≈ d·q + lo`. Exactly [`crate::simt::Carrier`]'s DP4A chart, but the codes carry
    /// GPTQ error-feedback instead of a naive per-block min/max fit.
    pub struct AffineChart {
        /// Codes `q ∈ 0..=levels`, row-major `[out, n]`.
        pub codes: Vec<u8>,
        /// Per-(row, group) step `d`, row-major `[out, groups]`.
        pub d: Vec<f32>,
        /// Per-(row, group) offset `lo`, row-major `[out, groups]`.
        pub lo: Vec<f32>,
        /// Dequantized `Ŵ = d·q + lo`, row-major `[out, n]` — the CPU golden the GPU chart matches.
        pub wq: Vec<f32>,
        /// Output rows / contraction width / group length / code ceiling.
        pub out: usize,
        pub n: usize,
        pub group: usize,
        pub levels: u32,
    }

    /// GPTQ error-feedback into the carrier's asymmetric affine chart (`w ≈ d·q + lo`, `q ∈ 0..=levels`),
    /// over the calibration Gram `gram` (`[n, n]`). The per-group `(lo, d)` is a min/max fit of the
    /// CURRENT (error-fed) block — the SAME chart the naive pack builds, but each column's residual is
    /// pushed onto the remaining columns through `H⁻¹`, so the codes minimize the OUTPUT distortion.
    ///
    /// `levels = carrier.qmask()` (Q8→255, Q4→15, Q2→3). Reuses [`feedback_hi`] (shared with
    /// [`gptq_ternary`]). `TernaryDP4A.residual_bound` bounds the per-code drop.
    #[must_use]
    pub fn gptq_affine(
        w: &[f32],
        out: usize,
        n: usize,
        gram: &[f64],
        levels: u32,
        group: usize,
    ) -> AffineChart {
        assert_eq!(w.len(), out * n);
        assert_eq!(gram.len(), n * n);
        assert!(group > 0 && levels >= 1);
        let lvl = f64::from(levels);
        let groups = n.div_ceil(group);
        let hi = feedback_hi(gram, n);

        let mut wk: Vec<f64> = w.iter().map(|&x| f64::from(x)).collect();
        let mut codes = vec![0u8; out * n];
        let mut ds = vec![0f32; out * groups];
        let mut los = vec![0f32; out * groups];
        let mut wq = vec![0f32; out * n];
        let mut g0 = 0;
        let mut gi = 0;
        while g0 < n {
            let g1 = (g0 + group).min(n);
            for o in 0..out {
                // (lo, d) = asymmetric fit of THIS block of the current (error-fed) row.
                let lo = (g0..g1)
                    .map(|j| wk[o * n + j])
                    .fold(f64::INFINITY, f64::min);
                let hg = (g0..g1)
                    .map(|j| wk[o * n + j])
                    .fold(f64::NEG_INFINITY, f64::max);
                let d = if hg > lo { (hg - lo) / lvl } else { 1.0 };
                ds[o * groups + gi] = d as f32;
                los[o * groups + gi] = lo as f32;
                for j in g0..g1 {
                    let hijj = hi[j * n + j];
                    let wv = wk[o * n + j];
                    let q = ((wv - lo) / d).round().clamp(0.0, lvl);
                    let qv = d * q + lo;
                    codes[o * n + j] = q as u8;
                    wq[o * n + j] = qv as f32;
                    let err = (wv - qv) / hijj;
                    for k in j..n {
                        wk[o * n + k] -= err * hi[j * n + k];
                    }
                }
            }
            g0 = g1;
            gi += 1;
        }
        AffineChart {
            codes,
            d: ds,
            lo: los,
            wq,
            out,
            n,
            group,
            levels,
        }
    }
}

pub mod lqquant {
    //! LqQuant — the mixed water-filling quantizer, ported from `Song/LqQuant` (UNVERIFIED: no such module on any `song` branch).
    //!
    //! The carrier face beyond the single-scheme seal/gptq: per TENSOR, pick the smallest
    //! Lloyd-codebook level whose relative reconstruction RMS clears the budget τ — ternary
    //! (2b, K=3) · 2b (K=4) · 4b (K=16) · 6b (K=64) · 8b (K=256) — or bf16 passthrough
    //! (lossless) when none does. The water-fill: sensitive tensors (high recon error at a
    //! coarse level) are promoted; redundant ones stay at 1.6–2 bits. The codebook is the
    //! same Lloyd (`crate::quant::veccode::VecCodebook::fit`, `Boost.lloydFit`) the whole corpus uses; the
    //! codes ride BIT-PACKED, not block-sealed (the bitstream `packBits`/`unpackBits`).
    //!
    //! The Lean theorems cited: `LqQuant.pickLevel` (the level-search on a 3000-point
    //! subsample, then a 12-iteration fit + full assign), `reconRMS` (relative RMS:
    //! `√(Σ(v−cb[idx])² / Σv²)` — the water-fill criterion), `encTensor` (the serialized
    //! `[bits][K][ne] codebook packed-codes` form, bf16 at 16 bits). The levels ladder is
    //! the same `(packbits, K)` table: `[(2,3),(2,4),(4,16),(6,64),(8,256)]` + bf16.
    //!
    //! Below that: the BLOCK-normalized, activation-aware floor from `sanguine-refound-s/proof/
    //! Runtime/Model.lean §5h` (`cbFloor`/`lloydFit`/`awqScale`/`awqFloor`, "the NF4-beating
    //! function-aware floor"), a real refinement `pick_level` above does not have — see the doc
    //! comment on [`cb_floor`] for why per-block + activation-aware beats a flat per-tensor fit.

    use crate::quant::veccode::VecCodebook;

    /// **THE FUNCTION-AWARE FLOOR** — `sanguine-refound-s/proof/Runtime/Model.lean §5h`
    /// (`cbFloor`/`lloydFit`/`awqScale`/`awqFloor`), ported faithfully rather than the per-TENSOR,
    /// non-activation-aware fit above. Two things this adds over [`pick_level`]:
    ///
    /// 1. **Per-BLOCK, not per-tensor, scale.** [`pick_level`] fits one Lloyd codebook directly on a
    ///    tensor's raw values — a single global shape for the whole tensor's distribution. `cb_floor`
    ///    instead normalizes each `block`-sized run by its OWN absmax first, so the shared codebook
    ///    (fit on the NORMALIZED, block-relative scale) only has to describe one shape, and every
    ///    block gets its own dynamic range — the NF4 design, and the reason it beats a flat per-tensor
    ///    fit on heavy-tailed weight distributions.
    /// 2. **Activation-aware column scaling (`awq_floor`).** A weight's rounding error only matters in
    ///    proportion to how much the function actually excites that input channel. `awq_scale` reads
    ///    REAL per-channel activation magnitude captured from an actual forward pass over real
    ///    calibration text (never synthetic — see `crate::data::needle::Calibration`), and `awq_floor` scales each
    ///    input channel up by its activation drag before flooring and folds `1/s` back after, so
    ///    channels the model leans on hardest survive the floor instead of being crushed alongside
    ///    channels it barely uses. This is why treating quantization as "minimize ‖W−Ŵ‖²" (blind to
    ///    which directions of `W` the function actually reads) is the wrong objective — the floor
    ///    should minimize the OUTPUT error `‖X(W−Ŵ)‖²` the forward pass actually feels, not a
    ///    context-free norm on the weights alone.
    ///
    /// Every step here is the same three-step closed form as [`pick_level`] — SELECT nearest → ACCUMULATE
    /// per cluster → centroid `= x = B/U` — with no gradient and one forward pass over the calibration
    /// stream to get `act_mag`; there is no backward pass or SGD anywhere in this file.
    /// Per-block absmax normalize (`Model.lean`'s `cbFloor`'s `u`): returns the normalized values and
    /// each block's scale (floored at `1e-12` so an all-zero block never divides by zero).
    fn block_normalize(w: &[f32], block: usize) -> (Vec<f32>, Vec<f32>) {
        let nb = w.len().div_ceil(block);
        let mut normed = vec![0.0f32; w.len()];
        let mut scales = vec![0.0f32; nb];
        for bi in 0..nb {
            let lo = bi * block;
            let hi = (lo + block).min(w.len());
            let u = w[lo..hi].iter().fold(1e-12f32, |m, &v| m.max(v.abs()));
            scales[bi] = u;
            for i in lo..hi {
                normed[i] = w[i] / u;
            }
        }
        (normed, scales)
    }

    /// Strided-sample `n_blocks` block-starts and normalize ONLY those blocks by their own absmax —
    /// `O(n_blocks * block)` memory, never `O(w.len())`. [`block_normalize`] materializes the WHOLE
    /// tensor's normalized copy even when the caller only wants a few thousand fit points; on a large
    /// tensor (Gemma3's `262144×640` embed, 671MB in f32) that full materialization, repeated across
    /// [`floor_awq_inplace`]'s sampling step AND its real floor step, stacked to several redundant
    /// whole-tensor copies alive at once and OOM-killed the process (measured, real: exit 137, this
    /// crate's own `fold/AGENTS.md` "stream, don't RAM-load" doctrine violated). This is the fix —
    /// used for FITTING only; the real floor step still needs one full-tensor pass (unavoidable, it
    /// produces a full-size output), but never for finding a few thousand representative points.
    fn sample_block_normalized(w: &[f32], block: usize, n_blocks: usize) -> Vec<f32> {
        let total_blocks = w.len().div_ceil(block);
        let stride = (total_blocks / n_blocks.max(1)).max(1);
        let mut out = Vec::with_capacity(n_blocks.min(total_blocks) * block);
        let mut bi = 0usize;
        while bi < total_blocks && out.len() < n_blocks.min(total_blocks) * block {
            let lo = bi * block;
            let hi = (lo + block).min(w.len());
            let u = w[lo..hi].iter().fold(1e-12f32, |m, &v| m.max(v.abs()));
            out.extend(w[lo..hi].iter().map(|&v| v / u));
            bi += stride;
        }
        out
    }

    /// As [`sample_block_normalized`], but for the AWQ-scaled distribution `w[i*inc+j] * s[j]` — never
    /// materializes the full scaled tensor, just the sampled blocks. `block` must divide `inc` evenly
    /// or be a multiple of it in the same way [`awq_floor`]/[`cb_floor`] already assume (this
    /// architecture's projections all have `inc` a multiple of 128, so every block stays within one
    /// output row's columns — no cross-row mixing).
    fn sample_block_normalized_awq(
        w: &[f32],
        in_dim: usize,
        s: &[f32],
        block: usize,
        n_blocks: usize,
    ) -> Vec<f32> {
        let total_blocks = w.len().div_ceil(block);
        let stride = (total_blocks / n_blocks.max(1)).max(1);
        let mut out = Vec::with_capacity(n_blocks.min(total_blocks) * block);
        let mut bi = 0usize;
        while bi < total_blocks && out.len() < n_blocks.min(total_blocks) * block {
            let lo = bi * block;
            let hi = (lo + block).min(w.len());
            let scaled_block: Vec<f32> = (lo..hi).map(|i| w[i] * s[i % in_dim]).collect();
            let u = scaled_block.iter().fold(1e-12f32, |m, &v| m.max(v.abs()));
            out.extend(scaled_block.iter().map(|&v| v / u));
            bi += stride;
        }
        out
    }

    /// Fit sample built from SPECIFIC rows, not a uniform stride — for a huge, sparsely-used table
    /// (a vocabulary embedding: `w` is `n_rows × row_width` row-major) where most rows never appear
    /// in real text, a uniform stride samples overwhelmingly from rows the model never has to predict
    /// well. Measured real regression: widening the uniform-stride sample on FunctionGemma's
    /// `262144×640` embed made held-out bpb WORSE (+0.361 → +0.547), because more uniform coverage
    /// just diluted the fit further into the unused long tail — proof the problem was never coverage,
    /// it was WHICH rows. `rows` should be the real, deduplicated token ids seen in calibration text
    /// (`Calibration::used_rows`) — fit the codebook on the rows the model actually has to get right.
    /// `row_width` must be a multiple of `block` (true for every architecture in this crate).
    fn sample_targeted_rows_awq(
        w: &[f32],
        row_width: usize,
        s: &[f32],
        block: usize,
        rows: &[usize],
    ) -> Vec<f32> {
        let blocks_per_row = row_width / block.max(1);
        let mut out = Vec::with_capacity(rows.len() * row_width);
        for &r in rows {
            let row_lo = r * row_width;
            if row_lo + row_width > w.len() {
                continue;
            }
            for bi in 0..blocks_per_row {
                let lo = row_lo + bi * block;
                let hi = lo + block;
                let scaled_block: Vec<f32> = (lo..hi).map(|i| w[i] * s[i - row_lo]).collect();
                let u = scaled_block.iter().fold(1e-12f32, |m, &v| m.max(v.abs()));
                out.extend(scaled_block.iter().map(|&v| v / u));
            }
        }
        out
    }

    fn nearest_level(levels: &[f32], x: f32) -> usize {
        let mut bj = 0usize;
        let mut bd = f32::INFINITY;
        for (j, &c) in levels.iter().enumerate() {
            let d = (x - c).abs();
            if d < bd {
                bd = d;
                bj = j;
            }
        }
        bj
    }

    /// **THE FLOOR** — `Model.lean`'s `cbFloor`: per-block absmax `u`, assign the normalized value to
    /// its nearest codebook level, dequantize as `level * u`. `levels` live on the codebook's own
    /// normalized `[-1,1]` scale (see [`lloyd_fit_anchored`]), not the raw weight scale. `w` flat
    /// row-major.
    /// One fused streaming pass — normalize, assign, dequantize, per block — writing straight into
    /// `out`. Deliberately does NOT call [`block_normalize`] first: that would materialize a whole
    /// second `w.len()`-sized copy (`normed`) alive at the same time as `out`, doubling peak memory
    /// for no reason on a large tensor (this is what actually OOM-killed the process on Gemma3's
    /// 262144×640 embed — confirmed by process RSS climbing then the process vanishing with exit 137
    /// on the first attempt). Same `fold/AGENTS.md` "stream, don't RAM-load" doctrine as everywhere
    /// else in this crate — this file just hadn't followed it yet on the real-tensor floor path.
    #[must_use]
    pub fn cb_floor(levels: &[f32], block: usize, w: &[f32]) -> Vec<f32> {
        let nb = w.len().div_ceil(block);
        let mut out = vec![0.0f32; w.len()];
        for bi in 0..nb {
            let lo = bi * block;
            let hi = (lo + block).min(w.len());
            let u = w[lo..hi].iter().fold(1e-12f32, |m, &v| m.max(v.abs()));
            for i in lo..hi {
                out[i] = levels[nearest_level(levels, w[i] / u)] * u;
            }
        }
        out
    }

    /// **THE ANCHORED LLOYD FIT** — `Model.lean`'s `lloydFit`/`lloydStep`: the same Lloyd mechanics
    /// `VecCodebook::fit` already proves (`dim=1`, SELECT → ACCUMULATE → centroid), run on a sample
    /// that must ALREADY be per-block-normalized (build it by [`block_normalize`]-ing real blocks and
    /// concatenating their normalized halves — so the fit sees the same `[-1,1]`-ish scale `cb_floor`
    /// applies levels at), then pin the throne: force the min/max centroid to exactly `-1.0`/`1.0` and
    /// whichever level lands nearest zero to exactly `0.0` (NF4's own design — zero must be exactly
    /// representable, since a heavy-tailed weight distribution is spiked there).
    #[must_use]
    pub fn lloyd_fit_anchored(normalized_sample: &[f32], k: usize, iters: usize) -> Vec<f32> {
        let cb = VecCodebook::fit(normalized_sample, 1, k, iters);
        let mut levels: Vec<f32> = (0..cb.k()).map(|j| cb.centroid(j as u32)[0]).collect();
        levels.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if let Some(first) = levels.first_mut() {
            *first = -1.0;
        }
        if let Some(last) = levels.last_mut() {
            *last = 1.0;
        }
        let z = nearest_level(&levels, 0.0);
        levels[z] = 0.0;
        levels
    }

    /// Per-input-channel activation scale — `Model.lean`'s `awqScale`: `s_j = actMag_j^α`, normalized
    /// to unit mean (the x=B/U spend: resolution proportional to the REAL activation drag). `α=0` ⇒
    /// all-ones ⇒ plain round-to-nearest (no activation awareness).
    #[must_use]
    pub fn awq_scale(alpha: f64, act_mag: &[f32]) -> Vec<f32> {
        let s: Vec<f64> = act_mag
            .iter()
            .map(|&a| (alpha * f64::from(a).max(1e-6).ln()).exp())
            .collect();
        let mean = s.iter().sum::<f64>() / s.len().max(1) as f64;
        s.iter().map(|&v| (v / mean.max(1e-12)) as f32).collect()
    }

    /// **THE FUNCTION-AWARE FLOOR** — `Model.lean`'s `awqFloor`: scale each input channel `j` of the
    /// `outc×inc` row-major `w` by `s[j]` (the activation drag) before flooring, unscale after — `1/s`
    /// folds back so the forward is unchanged where the floor is exact, and the salient
    /// (high-activation) channels survive the floor instead of being crushed alongside channels the
    /// function barely reads.
    #[must_use]
    pub fn awq_floor(
        levels: &[f32],
        block: usize,
        outc: usize,
        inc: usize,
        s: &[f32],
        w: &[f32],
    ) -> Vec<f32> {
        let mut scaled = vec![0.0f32; w.len()];
        for i in 0..outc {
            for j in 0..inc {
                scaled[i * inc + j] = w[i * inc + j] * s[j];
            }
        }
        let wq = cb_floor(levels, block, &scaled);
        let mut out = vec![0.0f32; w.len()];
        for i in 0..outc {
            for j in 0..inc {
                out[i * inc + j] = wq[i * inc + j] / s[j];
            }
        }
        out
    }

    /// Build a per-block-normalized fit sample from a real weight tensor — the input
    /// [`lloyd_fit_anchored`] expects. Strided subsample of the normalized values (matching
    /// [`sample_vals`]'s "the codebook fits on a few thousand representative points").
    #[must_use]
    pub fn normalized_fit_sample(w: &[f32], block: usize, n: usize) -> Vec<f32> {
        let (normed, _) = block_normalize(w, block);
        sample_vals(&normed, n)
    }

    /// The fit-sample block count for a tensor with `total_blocks` blocks — 1% coverage, floored at
    /// 156 blocks (the old fixed `20_000/block` budget, kept as the minimum for small tensors) and
    /// capped at 20,000 blocks (≈10MB of sample at `block=128`, still cheap). A FIXED sample size
    /// regardless of tensor size starves the fit on a huge tensor: measured real bug, FunctionGemma's
    /// `262144×640` embed has 1,310,720 blocks, so the old fixed 156-block sample covered 0.012% of
    /// it — 40× sparser than the same fixed budget on Needle's much smaller embed — and the resulting
    /// poorly-fit codebook alone accounted for the ENTIRE quantization quality loss (isolated by
    /// testing with `embed` left at f32: Δ dropped from +0.361 to −0.011 bits/byte, i.e. every other
    /// tensor in the model was already near-lossless). Scaling the sample with tensor size fixes the
    /// actual cause instead of just papering over the symptom on this one tensor.
    fn fit_block_budget(total_blocks: usize) -> usize {
        (total_blocks / 100)
            .clamp(156, 20_000)
            .min(total_blocks.max(1))
    }

    /// Apply the block-anchored floor to one tensor IN PLACE, no activation scaling — fit
    /// [`lloyd_fit_anchored`] on the tensor's own per-block-normalized distribution, then
    /// [`cb_floor`]. Shared by every real model in this crate (`needle`/`lfm2`/`gemma3`) rather than
    /// reimplemented per file — the floor mechanism is one idea, the architecture wiring around it is
    /// the only thing that legitimately differs per model. Returns `(f32_bytes, packed_bytes)`.
    pub fn floor_plain_inplace(
        w: &mut Vec<f32>,
        k: usize,
        iters: usize,
        block: usize,
        bits_per_weight: usize,
    ) -> (usize, usize) {
        let f32_bytes = w.len() * 4;
        // sample WITHOUT materializing a full tensor-sized normalized copy (see
        // `sample_block_normalized`'s doc — the OOM this fixes).
        let total_blocks = w.len().div_ceil(block);
        let sample = sample_block_normalized(w, block, fit_block_budget(total_blocks));
        let levels = lloyd_fit_anchored(&sample, k, iters);
        *w = cb_floor(&levels, block, w);
        let q_bytes = (w.len() * bits_per_weight).div_ceil(8)
            + levels.len() * 4
            + w.len().div_ceil(block) * 2;
        (f32_bytes, q_bytes)
    }

    /// Apply the block-anchored, activation-aware floor to one tensor IN PLACE — scale columns by
    /// real activation magnitude, fit [`lloyd_fit_anchored`] on the SCALED distribution (the one
    /// actually floored, not the raw weights), [`awq_floor`], unscale. `w` is `out_dim × in_dim`
    /// row-major. Shared by every real model in this crate. Returns `(f32_bytes, packed_bytes)` (the
    /// per-tensor `s` scale vector counted in the packed size too).
    pub fn floor_awq_inplace(
        w: &mut Vec<f32>,
        in_dim: usize,
        out_dim: usize,
        act_mag: &[f32],
        k: usize,
        iters: usize,
        block: usize,
        alpha: f64,
        bits_per_weight: usize,
        important_rows: Option<&[usize]>,
    ) -> (usize, usize) {
        let f32_bytes = w.len() * 4;
        let s = awq_scale(alpha, act_mag);
        let _ = out_dim; // shape check lives in the sizes below; kept for signature symmetry with awq_floor
                         // sample the AWQ-scaled distribution WITHOUT ever materializing the full scaled tensor (see
                         // `sample_block_normalized_awq`'s doc). `important_rows`, when given, targets the fit at the
                         // rows that actually matter (e.g. real used token ids for a huge vocab embedding) instead of
                         // a uniform stride across every row — the real fix for the starved-fit-on-the-wrong-rows bug
                         // measured on a huge, sparsely-used tensor (see `sample_targeted_rows_awq`'s doc: widening the
                         // uniform sample made it WORSE, +0.361 → +0.547 bpb, proving coverage wasn't the problem).
        let sample = match important_rows {
            Some(rows) if !rows.is_empty() => sample_targeted_rows_awq(w, in_dim, &s, block, rows),
            _ => {
                let total_blocks = w.len().div_ceil(block);
                sample_block_normalized_awq(w, in_dim, &s, block, fit_block_budget(total_blocks))
            }
        };
        let levels = lloyd_fit_anchored(&sample, k, iters);
        // The real floor step, fully streamed: no `w.len()`-sized `scaled` copy at all, just a
        // `block`-sized scratch buffer reused per block. This (plus `cb_floor`'s own fused pass) is
        // what actually fixes the OOM this function caused on Gemma3's 262144×640 embed tensor —
        // reducing the sample size alone was not enough, the real floor application still needed a
        // full-tensor `scaled` copy before this fix. `fold/AGENTS.md`'s "stream, don't RAM-load".
        let nb = w.len().div_ceil(block);
        let mut scratch = vec![0.0f32; block];
        for bi in 0..nb {
            let lo = bi * block;
            let hi = (lo + block).min(w.len());
            let n = hi - lo;
            for (offset, i) in (lo..hi).enumerate() {
                scratch[offset] = w[i] * s[i % in_dim];
            }
            let u = scratch[..n].iter().fold(1e-12f32, |m, &v| m.max(v.abs()));
            for (offset, i) in (lo..hi).enumerate() {
                let level = levels[nearest_level(&levels, scratch[offset] / u)];
                w[i] = (level * u) / s[i % in_dim];
            }
        }
        let q_bytes = (w.len() * bits_per_weight).div_ceil(8)
            + levels.len() * 4
            + w.len().div_ceil(block) * 2
            + s.len() * 4;
        (f32_bytes, q_bytes)
    }

    /// The mixed levels, ascending: (packbits, K). 16-bit = bf16 passthrough (K=0 sentinel).
    pub const LEVELS: [(u8, usize); 5] = [(2, 3), (2, 4), (4, 16), (6, 64), (8, 256)];

    /// One water-filled quantized tensor.
    #[derive(Clone, Debug)]
    pub struct QuantTensor {
        /// Packed bits per code (16 = bf16 passthrough, `cb`/`idx` empty).
        pub bits: u8,
        /// Codebook size (0 for the bf16 passthrough).
        pub k: usize,
        /// The Lloyd codebook (length `k`, scalar — the weights are 1-D).
        pub cb: Vec<f32>,
        /// The assigned codes (length = element count at `bits` ≠ 16).
        pub idx: Vec<u32>,
        /// The original element count (recovery bound).
        pub n: usize,
    }

    /// Relative reconstruction RMS: `√(Σ(v − cb[idx])² / Σv²)` — the water-fill criterion.
    #[must_use]
    pub fn recon_rms(vals: &[f32], cb: &[f32], idx: &[u32]) -> f64 {
        let (mut e, mut s) = (0.0f64, 0.0f64);
        for (i, &v) in vals.iter().enumerate() {
            let d = f64::from(v) - f64::from(cb[idx[i] as usize]);
            e += d * d;
            s += f64::from(v) * f64::from(v);
        }
        if s == 0.0 {
            0.0
        } else {
            (e / s).sqrt()
        }
    }

    /// Strided subsample (the codebook fits on a few thousand representative points).
    /// Strided subsample (the codebook fits on a few thousand representative points).
    #[must_use]
    pub fn sample_vals(vals: &[f32], n: usize) -> Vec<f32> {
        if vals.len() <= n {
            return vals.to_vec();
        }
        let step = vals.len() / n;
        (0..n).map(|i| vals[i * step]).collect()
    }

    /// The water-fill: the smallest level whose subsample recon-RMS ≤ τ; else bf16.
    /// The chosen level's codebook is re-fit with more iterations, then ALL values assign.
    #[must_use]
    pub fn pick_level(vals: &[f32], tau: f64) -> QuantTensor {
        let n = vals.len();
        let smp = sample_vals(vals, 3000.min(vals.len()).max(1));
        let mut chosen: Option<(u8, usize)> = None;
        for &(bits, k) in &LEVELS {
            let cb = VecCodebook::fit(&smp, 1, k, 6);
            let idx: Vec<u32> = smp.iter().map(|&v| cb.assign(&[v])).collect();
            if recon_rms(&smp, &cb.centroids(), &idx) <= tau {
                chosen = Some((bits, k));
                break;
            }
        }
        match chosen {
            Some((bits, k)) => {
                let cb = VecCodebook::fit(&smp, 1, k, 12);
                let idx: Vec<u32> = vals.iter().map(|&v| cb.assign(&[v])).collect();
                QuantTensor {
                    bits,
                    k,
                    cb: cb.centroids().to_vec(),
                    idx,
                    n,
                }
            }
            None => QuantTensor {
                bits: 16,
                k: 0,
                cb: Vec::new(),
                idx: Vec::new(),
                n,
            },
        }
    }

    /// The serialized size: `[bits:1][K:1][ne:4]` + codebook f32s + packed codes (or bf16).
    impl QuantTensor {
        #[must_use]
        pub fn encoded_bytes(&self) -> usize {
            if self.bits == 16 {
                6 + self.n * 2
            } else {
                6 + self.cb.len() * 4 + (self.n * self.bits as usize).div_ceil(8)
            }
        }

        /// The dequantized weights (recovery: bf16 passthrough is exact; else cb[idx]).
        #[must_use]
        pub fn decode(&self) -> Vec<f32> {
            if self.bits == 16 {
                Vec::new() // bf16 passthrough — the caller keeps the originals
            } else {
                self.idx.iter().map(|&i| self.cb[i as usize]).collect()
            }
        }
    }

    /// Pack `bits`-bit codes into a little-endian bitstream (`LqQuant.packBits`).
    #[must_use]
    pub fn pack_bits(bits: u8, codes: &[u32]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        let mut acc: u64 = 0;
        let mut nb: u8 = 0;
        for &c in codes {
            acc |= (u64::from(c) & ((1u64 << bits) - 1)) << nb;
            nb += bits;
            while nb >= 8 {
                out.push((acc & 0xFF) as u8);
                acc >>= 8;
                nb -= 8;
            }
        }
        if nb > 0 {
            out.push((acc & 0xFF) as u8);
        }
        out
    }

    /// Unpack `count` `bits`-bit codes from `b` at `start`; returns (codes, bytes consumed).
    #[must_use]
    pub fn unpack_bits(bits: u8, count: usize, b: &[u8], start: usize) -> (Vec<u32>, usize) {
        let mask = (1u64 << bits) - 1;
        let mut out = Vec::with_capacity(count);
        let mut acc: u64 = 0;
        let mut nb: u8 = 0;
        let mut p = start;
        for _ in 0..count {
            while nb < bits {
                acc |= u64::from(b[p]) << nb;
                nb += 8;
                p += 1;
            }
            out.push((acc & mask) as u32);
            acc >>= bits;
            nb -= bits;
        }
        (out, p - start)
    }

    /// Quantize a whole weight tensor at the water-fill budget τ (relative RMS).
    #[must_use]
    pub fn quantize_tensor(vals: &[f32], tau: f64) -> QuantTensor {
        pick_level(vals, tau)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn bit_pack_round_trip() {
            let codes = vec![3u32, 0, 1, 2, 3, 1, 0, 2, 3, 3];
            let packed = pack_bits(2, &codes);
            let (unpacked, used) = unpack_bits(2, codes.len(), &packed, 0);
            assert_eq!(unpacked, codes);
            assert_eq!(used, packed.len());
        }

        #[test]
        fn constant_tensor_water_fills_to_ternary() {
            // a near-constant tensor: the ternary level (K=3) must clear a tight budget
            let vals: Vec<f32> = (0..2000).map(|i| 0.42 + (i % 3) as f32 * 0.01).collect();
            let qt = pick_level(&vals, 0.05);
            assert_eq!(
                qt.bits, 2,
                "constant-ish tensor should water-fill to the 2-bit level"
            );
            assert!(recon_rms(&vals, &qt.cb, &qt.idx) <= 0.05);
        }

        #[test]
        fn noise_tensor_passes_through_bf16() {
            let vals: Vec<f32> = (0u32..2000)
                .map(|i| (i.wrapping_mul(2654435761) % 1000) as f32 / 17.0)
                .collect();
            let qt = pick_level(&vals, 0.01);
            assert_eq!(
                qt.bits, 16,
                "high-entropy tensor at a tight budget → bf16 passthrough"
            );
        }
    }
}

pub mod q20 {
    //! `q20` — the PrismML llama.cpp fork's `block_q1_0` / `block_q2_0` weight carriers, byte-exact.
    //!
    //! Source of truth: `~/Workspace/llama.cpp`, branch `prism/prism` (head `9ca265a57`),
    //! `ggml/src/ggml-common.h` (the structs) and `ggml/src/ggml-quants.c`
    //! (`quantize_row_q1_0_ref` / `quantize_row_q2_0_ref` / `dequantize_row_q1_0` /
    //! `dequantize_row_q2_0`). These are NOT llama.cpp mainline's `TQ1_0`/`TQ2_0` (a different
    //! layout), and NOT this repo's `rowq2s`/`dsb` superblock chart (`block_tq2_0`, symmetric
    //! 3-level, one f16 scale per 256 weights, 2.0625 bits/weight). The prism formats:
    //!
    //! ```text
    //! block_q1_0:  { f16 d; u8 qs[16] }  per 128 weights → 18 B = 1.125 bits/weight
    //!              d = mean |x| over the block (f32 accumulation, in order)
    //!              bit j (byte j/8, offset j%8) = 1 iff x[j] >= 0;   decode: bit ? +d : −d
    //! block_q2_0:  { f16 d; u8 qs[32] }  per 128 weights → 34 B = 2.125 bits/weight
    //!              d = absmax over the block; q = round(x/d) + 1 clamped to [0,3]
    //!              code j at byte j/4, bit offset (j%4)·2;  decode: (q − 1)·d
    //!              levels 00=−d, 01=0, 10=+d, 11=+2d
    //! ```
    //!
    //! ⚠ TWO PROPERTIES A PORT MUST NOT MISS, both verified by tests below:
    //! 1. **The +2 level is unreachable from the reference packer.** `d` is the block's absmax, so
    //!    `round(x/d) ∈ {−1, 0, +1}` always and code 3 is never emitted — `block_q2_0` as shipped is
    //!    a TERNARY code spending 2 bits/weight, with the fourth level dead. A dequant kernel must
    //!    still decode `11 → +2d` (file compatibility), but a packer test that asserts code 3 occurs
    //!    will never pass on reference-packed data.
    //! 2. **The quantization step uses the UNROUNDED f32 scale; the dequant uses the f16-ROUNDED
    //!    one.** `id = 1/amax` before `d` goes through f16 — matching the C exactly matters for
    //!    byte-identical packs (codes near the .5 boundary can differ otherwise).
    //!
    //! The scale derivation difference between the two prism formats is itself the known ternary
    //! trade: absMEAN (q1_0's `d`) is the L1-optimal magnitude for a sign code, absMAX (q2_0's `d`)
    //! makes the three levels exactly representable. Scales are stored little-endian f16, matching
    //! the on-disk GGUF byte order on x86.

    use crate::quant::seal::{f16_bits, f16_to_f32};

    /// Block width shared by both prism formats (`QK1_0 == QK2_0 == 128`).
    pub const QK_PRISM: usize = 128;
    /// `sizeof(block_q1_0)` = 2 (f16 d) + 128/8 (sign bits) = 18 bytes → 1.125 bits/weight.
    pub const Q1_0_BLOCK_BYTES: usize = 2 + QK_PRISM / 8;
    /// `sizeof(block_q2_0)` = 2 (f16 d) + 128/4 (2-bit codes) = 34 bytes → 2.125 bits/weight.
    pub const Q2_0_BLOCK_BYTES: usize = 2 + QK_PRISM / 4;

    /// Pack a row (length a multiple of 128) into `block_q2_0` bytes — `quantize_row_q2_0_ref`,
    /// byte-for-byte: LE f16 absmax scale, then 32 bytes of 2-bit codes, code j at byte j/4 bit
    /// offset (j%4)·2.
    pub fn q2_0_quantize(x: &[f32]) -> Vec<u8> {
        assert!(
            x.len() % QK_PRISM == 0,
            "q2_0 rows are multiples of {QK_PRISM}, got {}",
            x.len()
        );
        let mut out = vec![0u8; (x.len() / QK_PRISM) * Q2_0_BLOCK_BYTES];
        for (blk, xb) in out
            .chunks_exact_mut(Q2_0_BLOCK_BYTES)
            .zip(x.chunks_exact(QK_PRISM))
        {
            let amax = xb.iter().fold(0f32, |m, &v| m.max(v.abs()));
            // the C computes codes from the UNROUNDED amax (id = 1/d before FP32_TO_FP16)
            let id = if amax > 0.0 { 1.0 / amax } else { 0.0 };
            blk[..2].copy_from_slice(&f16_bits(amax).to_le_bytes());
            for (j, &w) in xb.iter().enumerate() {
                let q = ((w * id).round() as i32 + 1).clamp(0, 3) as u8;
                blk[2 + j / 4] |= q << ((j % 4) * 2);
            }
        }
        out
    }

    /// Decode `block_q2_0` bytes back to f32 — `dequantize_row_q2_0`: `(q − 1) · f16(d)`.
    pub fn q2_0_dequantize(bytes: &[u8], out: &mut [f32]) {
        assert!(
            bytes.len() % Q2_0_BLOCK_BYTES == 0
                && out.len() == bytes.len() / Q2_0_BLOCK_BYTES * QK_PRISM
        );
        for (blk, ob) in bytes
            .chunks_exact(Q2_0_BLOCK_BYTES)
            .zip(out.chunks_exact_mut(QK_PRISM))
        {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for (j, o) in ob.iter_mut().enumerate() {
                let q = (blk[2 + j / 4] >> ((j % 4) * 2)) & 3;
                *o = (i32::from(q) - 1) as f32 * d;
            }
        }
    }

    /// `sizeof(block_q4_0)` = 2 (f16 d) + 2 (f16 lo) + 128/2 (4-bit codes) = 68 bytes
    /// → **4.25 bits/weight**.
    pub const Q4_0_BLOCK_BYTES: usize = 4 + QK_PRISM / 2;

    /// **The alternating least-squares affine fit** — `min_{d,lo} Σ (w − d·q − lo)²` with
    /// `q = clamp(round((w − lo)/d), 0, levels)`, seeded from the min/max span so it can only
    /// improve on it. Ported from `bedrock::serve::model::quant::fit_affine_lsq`, which
    /// `results/imatrix-is-the-fit.md` measured at **−20.0 %** block error against the span over
    /// 219 904 real blocks at 3-bit. It lived in bedrock, so the `.nht` path — a different crate,
    /// and one bedrock cannot be a dependency of — never got it.
    ///
    /// Deterministic: fixed iteration count, no randomness, returns the seed unchanged if the
    /// solve degenerates.
    #[must_use]
    pub fn fit_affine_lsq(w: &[f32], levels: f32) -> (f32, f32) {
        let (mn, mx) = w
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, z), &v| (a.min(v), z.max(v)));
        let seed = (((mx - mn) / levels).max(f32::MIN_POSITIVE), mn);
        let (mut d, mut lo) = (f64::from(seed.0), f64::from(seed.1));
        for _ in 0..8 {
            let (mut sa, mut sq, mut sqq, mut sw, mut sqw) = (0f64, 0f64, 0f64, 0f64, 0f64);
            for &v in w {
                let x = f64::from(v);
                let q = ((x - lo) / d).round().clamp(0.0, f64::from(levels));
                sa += 1.0;
                sq += q;
                sqq += q * q;
                sw += x;
                sqw += q * x;
            }
            let det = sa * sqq - sq * sq;
            if det.abs() < 1e-30 {
                break;
            }
            let nd = (sa * sqw - sq * sw) / det;
            let nlo = (sqq * sw - sq * sqw) / det;
            if nd <= 0.0 || !nd.is_finite() || !nlo.is_finite() {
                break;
            }
            let done = (nd - d).abs() < 1e-12 * d.abs();
            d = nd;
            lo = nlo;
            if done {
                break;
            }
        }
        if d > 0.0 && d.is_finite() && lo.is_finite() {
            (d as f32, lo as f32)
        } else {
            seed
        }
    }

    /// Pack a row into `block_q4_0`: LE f16 `d`, LE f16 `lo`, then 64 bytes of 4-bit codes
    /// (code `j` in byte `j/2`, low nibble for even `j`).
    ///
    /// Unlike [`q2_0_quantize`], the codes are computed against the **f16-ROUNDED** `d`/`lo`. q2_0
    /// uses the unrounded scale to stay byte-identical with llama.cpp's C; there is no C reference
    /// for this block, so the free choice goes to reconstruction error instead — the decoder only
    /// ever sees the rounded pair, so fitting the codes to it is strictly better.
    ///
    /// **Why 4 bits at all.** q2_0's `d` is the block absmax, so `round(x/d) ∈ {−1,0,+1}` and code
    /// `3` is never emitted — it is a TERNARY code costing 2.125 bits. Measured on this model:
    /// q2_0 routed experts land **51.2 % relative** off a bf16 recompute of the same experts under
    /// the same router. 16 levels with a fitted affine pair is the next rung.
    #[must_use]
    pub fn q4_0_quantize(x: &[f32]) -> Vec<u8> {
        assert!(
            x.len() % QK_PRISM == 0,
            "q4_0 rows are multiples of {QK_PRISM}, got {}",
            x.len()
        );
        let mut out = vec![0u8; (x.len() / QK_PRISM) * Q4_0_BLOCK_BYTES];
        for (blk, xb) in out
            .chunks_exact_mut(Q4_0_BLOCK_BYTES)
            .zip(x.chunks_exact(QK_PRISM))
        {
            let (d, lo) = fit_affine_lsq(xb, 15.0);
            let (db, lob) = (f16_bits(d), f16_bits(lo));
            blk[..2].copy_from_slice(&db.to_le_bytes());
            blk[2..4].copy_from_slice(&lob.to_le_bytes());
            let (dr, lor) = (f16_to_f32(db), f16_to_f32(lob));
            let id = if dr > 0.0 { 1.0 / dr } else { 0.0 };
            for (j, &w) in xb.iter().enumerate() {
                let q = (((w - lor) * id).round() as i32).clamp(0, 15) as u8;
                blk[4 + j / 2] |= q << ((j % 2) * 4);
            }
        }
        out
    }

    /// Decode `block_q4_0` back to f32: `d·q + lo`.
    pub fn q4_0_dequantize(bytes: &[u8], out: &mut [f32]) {
        assert!(
            bytes.len() % Q4_0_BLOCK_BYTES == 0
                && out.len() == bytes.len() / Q4_0_BLOCK_BYTES * QK_PRISM
        );
        for (blk, ob) in bytes
            .chunks_exact(Q4_0_BLOCK_BYTES)
            .zip(out.chunks_exact_mut(QK_PRISM))
        {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let lo = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            for (j, o) in ob.iter_mut().enumerate() {
                let q = (blk[4 + j / 2] >> ((j % 2) * 4)) & 0xF;
                *o = f32::from(q) * d + lo;
            }
        }
    }

    /// Pack a row into `block_q1_0` bytes — `quantize_row_q1_0_ref`: LE f16 absMEAN scale
    /// (f32 accumulation, in block order, matching the C), then 16 sign-bit bytes, bit j set iff
    /// `x[j] >= 0` (so exact zeros decode to `+d`, as in the reference).
    pub fn q1_0_quantize(x: &[f32]) -> Vec<u8> {
        assert!(
            x.len() % QK_PRISM == 0,
            "q1_0 rows are multiples of {QK_PRISM}, got {}",
            x.len()
        );
        let mut out = vec![0u8; (x.len() / QK_PRISM) * Q1_0_BLOCK_BYTES];
        for (blk, xb) in out
            .chunks_exact_mut(Q1_0_BLOCK_BYTES)
            .zip(x.chunks_exact(QK_PRISM))
        {
            let mut sum_abs = 0f32;
            for &v in xb {
                sum_abs += v.abs();
            }
            blk[..2].copy_from_slice(&f16_bits(sum_abs / QK_PRISM as f32).to_le_bytes());
            for (j, &w) in xb.iter().enumerate() {
                if w >= 0.0 {
                    blk[2 + j / 8] |= 1 << (j % 8);
                }
            }
        }
        out
    }

    /// Decode `block_q1_0` bytes back to f32 — `dequantize_row_q1_0`: bit ? `+d` : `−d`.
    pub fn q1_0_dequantize(bytes: &[u8], out: &mut [f32]) {
        assert!(
            bytes.len() % Q1_0_BLOCK_BYTES == 0
                && out.len() == bytes.len() / Q1_0_BLOCK_BYTES * QK_PRISM
        );
        for (blk, ob) in bytes
            .chunks_exact(Q1_0_BLOCK_BYTES)
            .zip(out.chunks_exact_mut(QK_PRISM))
        {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for (j, o) in ob.iter_mut().enumerate() {
                *o = if (blk[2 + j / 8] >> (j % 8)) & 1 == 1 {
                    d
                } else {
                    -d
                };
            }
        }
    }

    /// Round a row through the carrier — pack then unpack in place. What a served `q2_0` model's
    /// weights ARE; the grading harness writes this into the f32 mirror the F16 CPU path reads.
    pub fn q2_0_roundtrip(x: &mut [f32]) {
        let b = q2_0_quantize(x);
        q2_0_dequantize(&b, x);
    }

    /// FITTED-scale `block_q2_0` packer — the SAME format (any `f16 d` + codes is a legal block; every
    /// reader/shader decodes it identically), a different choice of `d`.
    ///
    /// The reference packer's `d = absmax` is correct only when the block is already ternary
    /// (`w ∈ {−s, 0, +s}` ⇒ absmax = s and the roundtrip is exact). On a DENSE checkpoint absmax over
    /// 128 weights sits at 4–5σ, so `round(w/d)` zeroes every |w| < d/2 — measured **~84% of real qwen
    /// rows** — and the block collapses. This packer sweeps `d = amax·i/64` (each candidate f16-rounded,
    /// since f16(d) is what the decoder multiplies by), assigns `q = clamp(round(w/d), −1, 2)` (the +2
    /// level is reachable here, unlike under the reference), and keeps the least-squares `d`. It prices
    /// the FORMAT's ceiling on dense weights, as distinct from the reference packer's.
    pub fn q2_0_quantize_fit(x: &[f32]) -> Vec<u8> {
        assert!(
            x.len() % QK_PRISM == 0,
            "q2_0 rows are multiples of {QK_PRISM}, got {}",
            x.len()
        );
        let mut out = vec![0u8; (x.len() / QK_PRISM) * Q2_0_BLOCK_BYTES];
        for (blk, xb) in out
            .chunks_exact_mut(Q2_0_BLOCK_BYTES)
            .zip(x.chunks_exact(QK_PRISM))
        {
            let amax = xb.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let mut best = (f32::INFINITY, 0f32);
            if amax > 0.0 {
                for i in 1..=64 {
                    let d = f16_to_f32(f16_bits(amax * i as f32 / 64.0));
                    if d == 0.0 {
                        continue;
                    }
                    let e: f32 = xb
                        .iter()
                        .map(|&w| {
                            let q = (w / d).round().clamp(-1.0, 2.0);
                            let r = w - d * q;
                            r * r
                        })
                        .sum();
                    if e < best.0 {
                        best = (e, d);
                    }
                }
            }
            let d = best.1;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            blk[..2].copy_from_slice(&f16_bits(d).to_le_bytes());
            for (j, &w) in xb.iter().enumerate() {
                let q = ((w * id).round() as i32 + 1).clamp(0, 3) as u8;
                blk[2 + j / 4] |= q << ((j % 4) * 2);
            }
        }
        out
    }

    /// [`q2_0_quantize_fit`] then decode in place — the fitted-packer roundtrip.
    pub fn q2_0_roundtrip_fit(x: &mut [f32]) {
        let b = q2_0_quantize_fit(x);
        q2_0_dequantize(&b, x);
    }

    /// As [`q2_0_roundtrip`] for `block_q1_0`.
    pub fn q1_0_roundtrip(x: &mut [f32]) {
        let b = q1_0_quantize(x);
        q1_0_dequantize(&b, x);
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn block_sizes_match_the_c_structs() {
            assert_eq!(Q1_0_BLOCK_BYTES, 18); // sizeof(block_q1_0)
            assert_eq!(Q2_0_BLOCK_BYTES, 34); // sizeof(block_q2_0)
        }

        /// Golden layout vector, hand-computed from `quantize_row_q2_0_ref`: amax = 1.0 so
        /// d = f16(1.0) = 0x3C00 (bytes [0x00, 0x3C] LE); codes for [0.4, −1.0, 1.0, 0.6] are
        /// [1, 0, 2, 2] → byte 0 = 1 | 0<<2 | 2<<4 | 2<<6 = 0xA1; the 124 zeros are code 1 → 0x55.
        #[test]
        fn q2_0_golden_layout() {
            let mut x = [0f32; QK_PRISM];
            (x[0], x[1], x[2], x[3]) = (0.4, -1.0, 1.0, 0.6);
            let b = q2_0_quantize(&x);
            assert_eq!(&b[..4], &[0x00, 0x3C, 0xA1, 0x55]);
            assert!(b[4..].iter().all(|&v| v == 0x55));
            let mut y = [0f32; QK_PRISM];
            q2_0_dequantize(&b, &mut y);
            assert_eq!(&y[..4], &[0.0, -1.0, 1.0, 1.0]);
            assert!(y[4..].iter().all(|&v| v == 0.0));
        }

        /// The +2 level (code 3) is unreachable from the reference packer: d is the block absmax,
        /// so round(x/d) ∈ {−1,0,+1} for every element. A port that "fixes" this changes the format.
        #[test]
        fn q2_0_plus_two_is_dead_on_pack() {
            let x: Vec<f32> = (0..QK_PRISM * 8)
                .map(|i| ((i * 2654435761usize) as f32).sin() * 3.0)
                .collect();
            for blk in q2_0_quantize(&x).chunks_exact(Q2_0_BLOCK_BYTES) {
                for &byte in &blk[2..] {
                    for s in [0, 2, 4, 6] {
                        assert_ne!((byte >> s) & 3, 3, "reference packer emitted the +2 code");
                    }
                }
            }
            // …but the decoder must still honour it (file compatibility): patch a code to 3.
            let mut b = q2_0_quantize(&[1.0f32; QK_PRISM]);
            b[2] = (b[2] & !3) | 3;
            let mut y = [0f32; QK_PRISM];
            q2_0_dequantize(&b, &mut y);
            assert_eq!(y[0], 2.0);
        }

        /// Golden q1_0: [1, −1, 1, −1, …] → d = mean|x| = 1.0; sign bits alternate → 0x55 bytes.
        /// Every decoded value is ±d and an exact zero comes back +d (the C's `x >= 0`).
        #[test]
        fn q1_0_golden_layout() {
            let x: Vec<f32> = (0..QK_PRISM)
                .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            let b = q1_0_quantize(&x);
            assert_eq!(&b[..2], &[0x00, 0x3C]);
            assert!(b[2..].iter().all(|&v| v == 0x55));
            let mut y = vec![0f32; QK_PRISM];
            q1_0_dequantize(&b, &mut y);
            assert_eq!(y, x);
            let mut z = [0f32; QK_PRISM];
            q1_0_roundtrip(&mut z);
            assert!(z.iter().all(|&v| v == 0.0)); // d = 0 block: all-zero row survives
        }

        /// The DESIGN DOMAIN: a native-ternary row (`w ∈ {−s, 0, +s}`, per-row scale) survives the
        /// reference packer EXACTLY when `s` is f16-representable, and to one f16 rounding of `s`
        /// otherwise. This is what `block_q2_0` is for (the prism fork serves ternary-native
        /// checkpoints — Bonsai); the dense-checkpoint collapse above is not a defect in this.
        #[test]
        fn q2_0_is_exact_on_native_ternary() {
            let s_exact = f16_to_f32(f16_bits(0.037_f32)); // an exactly-f16 per-row scale
            let x: Vec<f32> = (0..QK_PRISM * 4)
                .map(|i| ((i * 7 + 3) % 3) as f32 - 1.0)
                .map(|t| t * s_exact)
                .collect();
            let mut y = x.clone();
            q2_0_roundtrip(&mut y);
            assert_eq!(
                x, y,
                "ternary rows must survive the reference packer bit-exactly"
            );
            // arbitrary f32 scale: error is exactly the f16 rounding of the scale, nothing more
            let s = 0.0371234_f32;
            let x: Vec<f32> = (0..QK_PRISM)
                .map(|i| (((i * 5 + 1) % 3) as f32 - 1.0) * s)
                .collect();
            let mut y = x.clone();
            q2_0_roundtrip(&mut y);
            let s16 = f16_to_f32(f16_bits(s));
            for (a, b) in x.iter().zip(&y) {
                let t = if *a == 0.0 { 0.0 } else { a.signum() };
                assert_eq!(*b, t * s16, "expected the trit times the f16-rounded scale");
            }
        }

        /// The fitted packer emits the same legal format (decodable by the same function), never a
        /// worse block error than the reference packer, and reaches the +2 level the reference cannot.
        #[test]
        fn q2_0_fit_is_same_format_and_never_worse() {
            let x: Vec<f32> = (0..QK_PRISM * 8)
                .map(|i| ((i * 2654435761usize) as f32).sin() * 0.05)
                .collect();
            let (br, bf) = (q2_0_quantize(&x), q2_0_quantize_fit(&x));
            assert_eq!(br.len(), bf.len());
            let (mut yr, mut yf) = (vec![0f32; x.len()], vec![0f32; x.len()]);
            q2_0_dequantize(&br, &mut yr);
            q2_0_dequantize(&bf, &mut yf);
            for ((xs, rs), fs) in x
                .chunks_exact(QK_PRISM)
                .zip(yr.chunks_exact(QK_PRISM))
                .zip(yf.chunks_exact(QK_PRISM))
            {
                let e = |y: &[f32]| {
                    xs.iter()
                        .zip(y)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f32>()
                };
                assert!(
                    e(fs) <= e(rs) + 1e-12,
                    "fit worse than reference: {} > {}",
                    e(fs),
                    e(rs)
                );
            }
            // a block shaped {tiny bulk, one 2x outlier} uses the +2 level under fit
            let mut x2 = vec![0.01f32; QK_PRISM];
            x2[0] = 0.02;
            x2[1] = -0.01;
            let b = q2_0_quantize_fit(&x2);
            let has_plus2 = b[2..]
                .iter()
                .any(|&byte| (0..4).any(|s| (byte >> (2 * s)) & 3 == 3));
            assert!(
                has_plus2,
                "fit never reached the +2 level on an outlier block"
            );
        }

        /// Roundtrip lands every value on the carrier's own grid and is idempotent from the grid.
        #[test]
        fn q2_0_roundtrip_is_grid_projection() {
            let mut x: Vec<f32> = (0..QK_PRISM * 4)
                .map(|i| (i as f32 * 0.7133).sin() * 0.02)
                .collect();
            let orig = x.clone();
            q2_0_roundtrip(&mut x);
            for (xs, os) in x.chunks_exact(QK_PRISM).zip(orig.chunks_exact(QK_PRISM)) {
                let d = f16_to_f32(f16_bits(os.iter().fold(0f32, |m, &v| m.max(v.abs()))));
                for &v in xs {
                    assert!(
                        v == 0.0 || v == d || v == -d,
                        "off-grid value {v} (d = {d})"
                    );
                }
            }
            let again = x.clone();
            q2_0_roundtrip(&mut x);
            assert_eq!(x, again);
        }
    }
}

pub mod seal {
    //! `Seal` — activation-aware weight quantization: the proven core of `spinor-ttl seal.py`.
    //!
    //! The forward error a quantized weight actually causes is not `‖W−Wq‖²` but the *function
    //! distortion* `‖X(W−Wq)‖² = Σ_j τ_j r_j²`, where `τ_j` is the energy of input channel `j` (the
    //! DUAL of the weight, read from a calibration forward). Proven (sanguine `Numerics.lean §N5`:
    //! `output_error_is_function_distortion`, `aware_scale_is_the_chart`, `weight_only_is_dual_blind`):
    //! the per-channel scale `s_j = √τ_j` is the exact change of chart that turns the distortion into a
    //! plain residual — so minimizing MSE in the scaled chart minimizes the true forward error, and
    //! `α = ½` is forced, not tuned. A weight-only floor cannot read `τ` (W carries no information
    //! about X), which is why it loses to NF4. Measured (Qwen2.5-0.5B): seal 4.27 vs NF4 4.30 bits/token
    //! at fewer bits/weight.
    //!
    //! This module ports the proven core — `aware_scale` + the importance-weighted affine block fit
    //! (`fit_blocks`) — producing the (code, d, m) chart the GPU gemv already consumes
    //! ([`crate::simt::Carrier`]). The further refinements in `seal.py` (the Hadamard rotor, the   CITATION-EXEMPT: upstream SEAL, a tree outside `fold`
    //! water-fill bit dials, recursive scale quantization) are follow-ons, not yet ported.
    //!
    //! **Quantization is one face of the `.seed` collapse `x = B/U`** (`theory/SEED_SPEC.md`: one
    //! primitive, three faces). The affine chart `w ≈ d·q + m` is the Being floor `B`; the *lossy*
    //! face drops the residual to that bounded floor (the codes `q`) — an *executable* layout the GPU
    //! reads directly. The *lossless* face keeps the exact residual and entropy-codes it (that is
    //! [`wirefold::codec`], the compressing `.seed` used by [`crate::CountLM::save`]). Same collapse; the
    //! residual-treatment knob picks quantize-to-run vs compress-to-store.
    //!
    //! ```
    //! use modelfold::quant::seal::{Seal, aware_scale, function_distortion};
    //! # let (m, k) = (8usize, 32usize);
    //! # let w: Vec<f32> = (0..m*k).map(|i| ((i*7 % 13) as f32 - 6.0) * 0.1).collect();
    //! # let act: Vec<f32> = (0..k).map(|j| 1.0 + (j % 4) as f32).collect();
    //! let seal = Seal::new(4, 32);            // 4-bit codes, block 32 along the contraction dim
    //! let wq = seal.quantize(&w, m, k, Some(&act)); // activation-aware dequantized weights
    //! ```

    /// The function-aware per-input-channel scale: `s_j = (mean_t |X[t,j]|)^α`, unit-mean normalized
    /// (`α = ½` forced). `act` is the per-channel mean-abs activation from a calibration forward.
    pub fn aware_scale(act: &[f32], alpha: f32) -> Vec<f32> {
        let s: Vec<f32> = act.iter().map(|&a| a.max(1e-6).powf(alpha)).collect();
        let mean = s.iter().sum::<f32>() / s.len().max(1) as f32;
        s.iter().map(|&v| v / mean.max(1e-30)).collect()
    }

    /// The relative function distortion `‖X(W−Wq)‖² / ‖XW‖²` — the error the forward actually feels.
    /// `x` is `t×k` row-major (t tokens), `w`/`wq` are `m×k` row-major.
    pub fn function_distortion(
        x: &[f32],
        w: &[f32],
        wq: &[f32],
        t: usize,
        m: usize,
        k: usize,
    ) -> f64 {
        let (mut num, mut den) = (0f64, 0f64);
        for ti in 0..t {
            for r in 0..m {
                let (mut yb, mut yq) = (0f64, 0f64);
                for j in 0..k {
                    let xv = x[ti * k + j] as f64;
                    yb += xv * w[r * k + j] as f64;
                    yq += xv * wq[r * k + j] as f64;
                }
                num += (yb - yq) * (yb - yq);
                den += yb * yb;
            }
        }
        num / den.max(1e-30)
    }

    /// f32 → nearest f16 (IEEE 754 half, round-to-nearest-even) — the block scale's STORAGE width.
    /// The scale is itself quantized (task: recursive scale quant): an f16 scale has 11 mantissa bits,
    /// a relative grid ≤ 2⁻¹¹ ≈ 0.05% — two orders under the s/2 code error it multiplies, so the
    /// floor's error bound is unmoved while the store drops 2 bytes/block. Exhaustively tested
    /// (`f16_exhaustive_roundtrip`: all 63488 non-NaN halves survive both directions bit-exactly).
    pub fn f16_bits(v: f32) -> u16 {
        let x = v.to_bits();
        let sign = ((x >> 16) & 0x8000) as u16;
        let e = ((x >> 23) & 0xFF) as i32;
        let m = x & 0x007F_FFFF;
        if e == 255 {
            return sign | 0x7C00 | u16::from(m != 0); // inf / NaN (payload collapsed)
        }
        let he = e - 112; // half exponent (bias 15 vs 127)
        if he >= 31 {
            return sign | 0x7C00; // overflow → inf
        }
        if he <= 0 {
            // subnormal half: value·2²⁴ ≤ 1024 here; round-ties-even in the integer grid.
            // (A carry to exactly 1024 = 0x0400 is the smallest NORMAL half — correct by encoding.)
            let r = (f32::from_bits(x & 0x7FFF_FFFF) * 16_777_216.0).round_ties_even() as u32;
            return sign | r as u16;
        }
        let half = ((he as u32) << 10) | (m >> 13);
        let rem = m & 0x1FFF;
        // round to nearest even; a mantissa carry correctly bumps the exponent (and may reach inf)
        sign | (half + u32::from(rem > 0x1000 || (rem == 0x1000 && half & 1 == 1))) as u16
    }

    /// The inverse of [`f16_bits`] — exact (every half is an f32).
    pub(crate) fn f16_to_f32(h: u16) -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let e = (h >> 10) & 0x1F;
        let m = u32::from(h & 0x3FF);
        match (e, m) {
            (0, 0) => f32::from_bits(sign),
            (0, _) => {
                let v = m as f32 * 5.960_464_5e-8; // m·2⁻²⁴, exact
                if sign != 0 {
                    -v
                } else {
                    v
                }
            }
            (0x1F, 0) => f32::from_bits(sign | 0x7F80_0000),
            (0x1F, _) => f32::from_bits(sign | 0x7FC0_0000),
            _ => f32::from_bits(sign | ((u32::from(e) + 112) << 23) | (m << 13)),
        }
    }

    /// Round an f32 through the f16 grid — what a stored scale reads back as.
    #[inline]
    fn f16_round(v: f32) -> f32 {
        f16_to_f32(f16_bits(v))
    }

    /// The importance-weighted affine fit of one block `vals` to `w ≈ d·q + m`, codes in `0..=nmax`.
    /// Weight `wt_i = rms(vals) + |vals_i|` (emphasize the large magnitudes); a 5-candidate offset grid
    /// over the round baseline, weighted least-squares for `(d, m)` per candidate, best by weighted
    /// error. Port of `fit_blocks` (one block). Returns `(d, m, codes)`.
    fn fit_block(vals: &[f32], nmax: u32) -> (f32, f32, Vec<u32>) {
        const FIT_CAND: usize = 5;
        let n = vals.len();
        let mn = vals.iter().copied().fold(f32::INFINITY, f32::min).min(0.0);
        let mx = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let rng = (mx - mn).max(1e-30);
        let avx = (vals.iter().map(|&v| v * v).sum::<f32>() / n as f32).sqrt();
        let wt: Vec<f32> = vals.iter().map(|&v| avx + v.abs()).collect();
        let sw: f32 = wt.iter().sum();
        let sx: f32 = wt.iter().zip(vals).map(|(&w, &v)| w * v).sum();
        let codes = |isc: f32| -> Vec<u32> {
            vals.iter()
                .map(|&v| (isc * (v - mn)).round().clamp(0.0, nmax as f32) as u32)
                .collect()
        };
        let werr = |d: f32, m: f32, q: &[u32]| -> f32 {
            wt.iter()
                .zip(q)
                .zip(vals)
                .map(|((&w, &qq), &v)| {
                    let e = d * qq as f32 + m - v;
                    w * e * e
                })
                .sum()
        };
        let (mut d_b, mut m_b) = (rng / nmax as f32, mn);
        let mut q_b = codes(nmax as f32 / rng);
        let mut e_b = werr(d_b, m_b, &q_b);
        for i in 0..FIT_CAND {
            let delta = -0.9 + 1.8 / (FIT_CAND - 1) as f32 * i as f32;
            let q = codes((delta + nmax as f32) / rng);
            let sl: f32 = wt.iter().zip(&q).map(|(&w, &qq)| w * qq as f32).sum();
            let sl2: f32 = wt
                .iter()
                .zip(&q)
                .map(|(&w, &qq)| w * (qq * qq) as f32)
                .sum();
            let sxl: f32 = wt
                .iter()
                .zip(&q)
                .zip(vals)
                .map(|((&w, &qq), &v)| w * qq as f32 * v)
                .sum();
            let dd = sw * sl2 - sl * sl;
            if dd <= 0.0 {
                continue;
            }
            let ts0 = (sw * sxl - sx * sl) / dd.max(1e-30);
            let tm0 = (sl2 * sx - sl * sxl) / dd.max(1e-30);
            // constrain min ≤ 0 (the `loadSeed` law stores the min negative); if the free fit pushes it
            // positive, pin m=0 and refit d = sxl/sl2.
            let (ts, tm) = if tm0 > 0.0 {
                (if sl2 > 0.0 { sxl / sl2.max(1e-30) } else { ts0 }, 0.0)
            } else {
                (ts0, tm0)
            };
            let e = werr(ts, tm, &q);
            if e < e_b {
                d_b = ts;
                m_b = tm;
                e_b = e;
                q_b = q;
            }
        }
        if mx <= mn {
            return (0.0, f16_round(-mn), vec![0u32; n]); // dead block
        }
        // the scales live on the f16 grid (their storage width) — quantize and the packed store
        // share ONE floor, so `unpack ∘ pack ≡ quantize` stays bit-exact
        (f16_round(d_b), f16_round(m_b), q_b)
    }

    /// The activation-aware block quantizer.
    pub struct Seal {
        /// Code width in bits (e.g. 4 → codes in 0..=15).
        pub bits: u32,
        /// Block length along the contraction dim `k` (e.g. 32, matching the GPU chart).
        pub blk: usize,
    }

    impl Seal {
        /// A new seal at `bits`-bit codes and `blk`-length blocks.
        pub fn new(bits: u32, blk: usize) -> Self {
            assert!((1..=8).contains(&bits) && blk > 0);
            Seal { bits, blk }
        }

        /// [`Self::quantize`] applied in place, reporting `(f32_bytes, packed_bytes)` — the real
        /// on-disk cost of the `(codes, d, m, s)` chart (`bits`/weight codes + one f16 `d` and one f16
        /// `m` per block + the per-channel `f32` activation scale, once, if `act` is given), not an
        /// estimate. `m`/`k` name the row-major shape (`w` is `m×k`, `k` the contraction/block axis) —
        /// same convention this crate's `Linear { out_dim, in_dim }` already uses.
        pub fn quantize_inplace(
            &self,
            w: &mut Vec<f32>,
            m: usize,
            k: usize,
            act: Option<&[f32]>,
        ) -> (usize, usize) {
            let f32_bytes = w.len() * 4;
            *w = self.quantize(w, m, k, act);
            let nblocks = m * (k / self.blk);
            let q_bytes = (w.len() * self.bits as usize).div_ceil(8)
                + nblocks * 4 // one f16 d + one f16 m per block
                + act.map_or(0, |a| a.len() * 4); // the per-channel f32 activation scale, once
            (f32_bytes, q_bytes)
        }

        /// Quantize `w` (m rows × k cols, row-major) and return the dequantized `W'` (same shape).
        /// With `act` (per-input-channel mean-abs, length k), the weights are scaled by `√τ` before the
        /// fit and un-scaled after — the activation-aware chart. Blocks run along `k`; `k % blk == 0`.
        pub fn quantize(&self, w: &[f32], m: usize, k: usize, act: Option<&[f32]>) -> Vec<f32> {
            assert_eq!(k % self.blk, 0, "k must divide the block length");
            let nmax = (1u32 << self.bits) - 1;
            let s = act.map(|a| aware_scale(a, 0.5));
            let mut wq = vec![0f32; m * k];
            let mut block = vec![0f32; self.blk];
            for r in 0..m {
                for b in 0..(k / self.blk) {
                    for (i, bi) in block.iter_mut().enumerate() {
                        let j = b * self.blk + i;
                        *bi = w[r * k + j] * s.as_ref().map_or(1.0, |s| s[j]);
                    }
                    let (d, mm, q) = fit_block(&block, nmax);
                    for (i, &qq) in q.iter().enumerate() {
                        let j = b * self.blk + i;
                        let dq = d * qq as f32 + mm; // dequantized (scaled) weight
                        wq[r * k + j] = dq / s.as_ref().map_or(1.0, |s| s[j]); // un-scale
                    }
                }
            }
            wq
        }
    }

    // ── the seal's `.seed` — SEED_SPEC §5.1 realized: entropy-code the streams GGUF stores raw ──
    // The seal's fit is `(codes, d, m)` per block plus the aware chart `s`; GGUF's treaty stores the
    // codes raw (bit-packed) for mmap-dequant and pays the full 4.5–5.0 bits/weight. The `.seed` face
    // keeps the SAME fit losslessly and routes each stream through the seq coder (`wirefold::codec::lz`,
    // the router picks each stream's own generator): the codes stream is peaked (the fit centers mass),
    // the d/m planes are f32-lane-shaped — both below their raw width. This is the "entropy coder on
    // the index/residue stream" SEED_SPEC names as the one addition that turns competitive into ahead;
    // the store is the LOSSLESS face of the collapse (the quantize was the lossy step — the knob in the
    // module doc above).

    /// One packed seal: `HTSEAL1 | bits | blk | m | k | hasS | 4×[len | seq-frame]` (codes, d, m, s).
    #[cfg(feature = "codec")]
    impl Seal {
        /// Quantize and PACK: the `.seed` store of the seal — the exact `(codes, d, m, s)` fit,
        /// each stream entropy-coded by the routed seq face. `unpack` reproduces [`Seal::quantize`]'s
        /// output bit-exactly (same arithmetic, same order).
        pub fn pack(&self, w: &[f32], m: usize, k: usize, act: Option<&[f32]>) -> Vec<u8> {
            assert_eq!(k % self.blk, 0, "k must divide the block length");
            let nmax = (1u32 << self.bits) - 1;
            let s = act.map(|a| aware_scale(a, 0.5));
            let nblocks = m * (k / self.blk);
            let mut codes = Vec::with_capacity(m * k);
            let mut ds = Vec::with_capacity(nblocks * 4);
            let mut ms = Vec::with_capacity(nblocks * 4);
            let mut block = vec![0f32; self.blk];
            for r in 0..m {
                for b in 0..(k / self.blk) {
                    for (i, bi) in block.iter_mut().enumerate() {
                        let j = b * self.blk + i;
                        *bi = w[r * k + j] * s.as_ref().map_or(1.0, |sv| sv[j]);
                    }
                    let (d, mm, q) = fit_block(&block, nmax);
                    ds.extend_from_slice(&f16_bits(d).to_le_bytes()); // scales live on the f16 grid
                    ms.extend_from_slice(&f16_bits(mm).to_le_bytes());
                    codes.extend(q.iter().map(|&qq| qq as u8));
                }
            }
            let mut out = Vec::new();
            out.extend_from_slice(b"HTSEAL1");
            out.push(self.bits as u8);
            out.extend_from_slice(&(self.blk as u32).to_le_bytes());
            out.extend_from_slice(&(m as u64).to_le_bytes());
            out.extend_from_slice(&(k as u64).to_le_bytes());
            out.push(u8::from(s.is_some()));
            let sbytes: Vec<u8> = s.map_or_else(Vec::new, |sv| {
                sv.iter().flat_map(|v| v.to_le_bytes()).collect()
            });
            for stream in [&codes, &ds, &ms, &sbytes] {
                let z = wirefold::codec::lz::compress(stream);
                out.extend_from_slice(&(z.len() as u64).to_le_bytes());
                out.extend_from_slice(&z);
            }
            out
        }

        /// Unpack a [`Seal::pack`] store to the dequantized weights — bit-identical to what
        /// [`Seal::quantize`] returned for the same inputs.
        pub fn unpack(bytes: &[u8]) -> (Vec<f32>, usize, usize) {
            assert_eq!(&bytes[..7], b"HTSEAL1", "bad magic (not a HTSEAL1 .seed)");
            let blk = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
            let m = u64::from_le_bytes(bytes[12..20].try_into().unwrap()) as usize;
            let k = u64::from_le_bytes(bytes[20..28].try_into().unwrap()) as usize;
            let has_s = bytes[28] != 0;
            let mut p = 29usize;
            let mut streams: [Vec<u8>; 4] = Default::default();
            for st in &mut streams {
                let zl = u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap()) as usize;
                p += 8;
                *st = wirefold::codec::lz::decompress(&bytes[p..p + zl]);
                p += zl;
            }
            let [codes, ds, ms, sbytes] = streams;
            let f16s = |b: &[u8]| -> Vec<f32> {
                b.chunks_exact(2)
                    .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                    .collect()
            };
            let (ds, ms) = (f16s(&ds), f16s(&ms));
            let s = has_s.then(|| {
                sbytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect::<Vec<f32>>()
            });
            let mut wq = vec![0f32; m * k];
            for r in 0..m {
                for b in 0..(k / blk) {
                    let bi = r * (k / blk) + b;
                    let (d, mm) = (ds[bi], ms[bi]);
                    for i in 0..blk {
                        let j = b * blk + i;
                        let dq = d * f32::from(codes[bi * blk + i]) + mm;
                        wq[r * k + j] = dq / s.as_ref().map_or(1.0, |sv| sv[j]);
                    }
                }
            }
            (wq, m, k)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Activation-aware quantization causes strictly less forward error than a weight-only
        /// (activation-blind) fit, when the input channels have unequal energy — the whole thesis.
        #[test]
        fn aware_beats_blind() {
            let (t, m, k) = (64usize, 16usize, 64usize);
            // deterministic pseudo-random W and X; give X strongly unequal per-channel energy.
            let mut s = 0x1234_5678u64;
            let mut rng = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / 16_777_216.0 - 0.5
            };
            let w: Vec<f32> = (0..m * k).map(|_| rng()).collect();
            let chan_gain: Vec<f32> = (0..k).map(|j| if j % 4 == 0 { 8.0 } else { 0.2 }).collect();
            let x: Vec<f32> = (0..t * k).map(|i| rng() * chan_gain[i % k]).collect();
            // the per-channel mean-abs activation (the dual τ, from the "calibration" X)
            let act: Vec<f32> = (0..k)
                .map(|j| (0..t).map(|ti| x[ti * k + j].abs()).sum::<f32>() / t as f32)
                .collect();

            let seal = Seal::new(4, 32);
            let blind = seal.quantize(&w, m, k, None);
            let aware = seal.quantize(&w, m, k, Some(&act));
            let d_blind = function_distortion(&x, &w, &blind, t, m, k);
            let d_aware = function_distortion(&x, &w, &aware, t, m, k);
            assert!(
                d_aware < d_blind,
                "aware {d_aware:.3e} must beat blind {d_blind:.3e}"
            );
        }

        /// Every non-NaN half survives f32 and back bit-exactly, and the f32→f16 rounding is
        /// idempotent — the hand-rolled conversion pair is exhaustively correct.
        #[test]
        fn f16_exhaustive_roundtrip() {
            for h in 0..=u16::MAX {
                if (h >> 10) & 0x1F == 0x1F && h & 0x3FF != 0 {
                    continue; // NaN payloads collapse by design
                }
                let v = f16_to_f32(h);
                assert_eq!(f16_bits(v), h, "half {h:#06x} did not survive");
            }
        }

        /// The `.seed` store is a LOSSLESS store of the lossy floor: `unpack(pack(w))` is bit-identical
        /// to `quantize(w)` — same fit, same arithmetic, through the entropy-coded streams and back.
        #[cfg(feature = "codec")]
        #[test]
        fn pack_roundtrip_is_quantize() {
            let (m, k) = (24usize, 128usize);
            let mut s = 0xBEEF_CAFEu64;
            let mut rng = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / 16_777_216.0 - 0.5
            };
            let w: Vec<f32> = (0..m * k).map(|_| rng()).collect();
            let act: Vec<f32> = (0..k).map(|j| 0.1 + (j % 5) as f32).collect();
            for (bits, a) in [(4u32, None), (8u32, Some(&act))] {
                let seal = Seal::new(bits, 32);
                let wq = seal.quantize(&w, m, k, a.map(|v| &v[..]));
                let packed = seal.pack(&w, m, k, a.map(|v| &v[..]));
                let (back, m2, k2) = Seal::unpack(&packed);
                assert_eq!((m2, k2), (m, k));
                assert!(
                    wq.iter()
                        .zip(&back)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "unpack must reproduce quantize bit-exactly (bits {bits})"
                );
            }
        }
    }
}

pub mod veccode {
    //! `veccode` — a LEARNED discrete visual vocabulary, closed-form. The generalisation of
    //! [`boostfold::quant::fit`] (`Song/BoostKernel` (on song's unmerged branch `clay/song-boost-tabular-integer-grid`, `4dec433`)'s `lloydFit`) from a 1-D scalar to an
    //! arbitrary-dimensional feature vector: SELECT nearest centroid → ACCUMULATE per cluster →
    //! centroid = `x = B/U`, to a fixed point. Same law, same three-step closed form, no gradient,
    //! one pass over the data (plus a handful of Lloyd refinement sweeps) — not a new mechanism, the
    //! existing one applied at the dimensionality this problem actually has.
    //!
    //! **Why this exists.** `fused_ocr`'s visual "vocabulary" is 228 raw, per-cell, contrast-normalised
    //! quantization buckets (`Q=4` levels × 57 pyramid cells) — no clustering, no notion of "close".
    //! Two windows that are the SAME glyph in different fonts, or the same glyph with one pixel of
    //! anti-aliasing difference, land on different exact codes and are treated as fully unrelated by
    //! the downstream count table. Measured on the real 54K-row corpus (`pdfa`/`odb_si`/`odb_en`,
    //! thousands of fonts/scan qualities/scripts): this explodes the count table to 73.4GB (OOM at
    //! `order=122`) and even after cutting `order` to 48 to survive, CER lands at 84.51% — 64.6%
    //! deletions, and complete failure (empty prediction) on dense CJK — the exact shape of "the
    //! representation cannot generalise across real-world diversity" already diagnosed elsewhere in
    //! this corpus for the sibling glyph-cell pipeline (`glyph_ocr`'s HOG codebook, oracle raw-read
    //! accuracy 0.006 on real data vs 0.784 on same-font synthetic).
    //!
    //! **The fix is the same one `castfold` already validated for time series**: replace the ungrouped
    //! raw quantization with a LEARNED codebook fit on the actual data distribution, so near-duplicate
    //! raw patterns collapse onto a SHARED discrete symbol before the count step ever sees them. This
    //! bounds vocabulary by construction (`K`, chosen ahead of time) rather than by "however many
    //! distinct patterns the real corpus happens to contain" — fixing the memory explosion and the
    //! generalisation failure with the same move, because they are the same defect.
    //!
    //! No `sorry`, no gradient, no `rand` dependency (deterministic strided init, matching this
    //! crate's convention elsewhere — `crossmoment.rs`, `spectral.rs`, `cca.rs`).

    /// A `K`-centroid vector codebook: each centroid is a `dim`-length `x = B/U` (cluster mean),
    /// stored flat `[k, dim]` row-major.
    #[derive(Clone)]
    pub struct VecCodebook {
        dim: usize,
        centroids: Vec<f32>, // [k, dim]
    }

    impl VecCodebook {
        #[must_use]
        pub fn k(&self) -> usize {
            self.centroids.len() / self.dim.max(1)
        }

        #[must_use]
        pub fn dim(&self) -> usize {
            self.dim
        }

        /// The centroid vector for a code — the dequantize read (code → patch vector).
        #[must_use]
        pub fn centroid(&self, code: u32) -> &[f32] {
            let i = (code as usize * self.dim).min(self.centroids.len().saturating_sub(self.dim));
            &self.centroids[i..i + self.dim]
        }

        /// Nearest centroid by squared Euclidean distance (Song `cbAssign`, generalised from a scalar
        /// gap to a vector norm — the SELECT half of the Lloyd step).
        #[must_use]
        /// All centroids, flat `[k, dim]` — the codebook's full content (the carrier's chart).

        pub fn centroids(&self) -> &[f32] {
            &self.centroids
        }

        pub fn assign(&self, v: &[f32]) -> u32 {
            let (mut bj, mut bd) = (0u32, f32::INFINITY);
            for (j, c) in self.centroids.chunks(self.dim).enumerate() {
                let d: f32 = c.iter().zip(v).map(|(a, b)| (a - b) * (a - b)).sum();
                if d < bd {
                    bd = d;
                    bj = j as u32;
                }
            }
            bj
        }

        /// **Fit a `K`-centroid codebook** to a sample of feature vectors, each `dim`-length, flat
        /// row-major `[n, dim]`. Deterministic strided-sample init (order statistics along dimension 0
        /// — a cheap stand-in for k-means++ that avoids empty clusters on skewed data better than a
        /// uniform grid, matching `boostfold::quant::fit`'s quantile init), then Lloyd sweeps to the
        /// fixed point: SELECT nearest → ACCUMULATE (sum, count) → re-centre at `x = B/U`.
        ///
        /// # Panics
        /// If `k == 0`, `dim == 0`, or `flat` is empty or not a multiple of `dim`.
        #[must_use]
        pub fn fit(flat: &[f32], dim: usize, k: usize, iters: usize) -> VecCodebook {
            assert!(k >= 1 && dim >= 1 && !flat.is_empty() && flat.len() % dim == 0);
            let n = flat.len() / dim;
            let k = k.min(n);

            // Deterministic init: order the sample by its first coordinate (a real axis of variation
            // for a contrast-normalised patch — brightness), then take k evenly-spaced rows, so init
            // centroids start spread across the data's actual range rather than clumped.
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| {
                flat[a * dim]
                    .partial_cmp(&flat[b * dim])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut centroids = vec![0.0f32; k * dim];
            for j in 0..k {
                let idx = order[(((j as f64 + 0.5) / k as f64) * n as f64) as usize % n];
                centroids[j * dim..j * dim + dim]
                    .copy_from_slice(&flat[idx * dim..idx * dim + dim]);
            }

            let mut cb = VecCodebook { dim, centroids };
            for _ in 0..iters {
                let mut sum = vec![0.0f64; k * dim];
                let mut cnt = vec![0u64; k];
                for row in flat.chunks(dim) {
                    let j = cb.assign(row) as usize;
                    cnt[j] += 1;
                    let s = &mut sum[j * dim..j * dim + dim];
                    for (a, b) in s.iter_mut().zip(row) {
                        *a += f64::from(*b);
                    }
                }
                for j in 0..k {
                    if cnt[j] > 0 {
                        let s = &sum[j * dim..j * dim + dim];
                        let c = &mut cb.centroids[j * dim..j * dim + dim];
                        for (cv, sv) in c.iter_mut().zip(s) {
                            *cv = (*sv / cnt[j] as f64) as f32; // centroid = x = B/U
                        }
                    }
                    // An empty cluster keeps its init centroid rather than collapsing to zero —
                    // zero is a real, meaningful point in a contrast-normalised feature space (it
                    // means "blank"), so it must never be a silent default for "no data assigned".
                }
            }
            cb
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The point of the module: two near-duplicate vectors (the same planted centroid plus small
        /// independent noise, standing in for "same glyph, different font/anti-aliasing") must be
        /// assigned to the SAME code. Exact-match quantization would give them different raw buckets;
        /// the learned codebook is checked here to actually collapse them, not just compile.
        #[test]
        fn near_duplicates_collapse_to_the_same_code() {
            let dim = 8;
            let centers = [vec![0.1f32; 8], vec![0.9f32; 8], {
                let mut v = vec![0.5f32; 8];
                v[3] = 0.0;
                v
            }];
            let mut flat = Vec::new();
            let mut s = 0x1234u64;
            let mut jitter = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32 * 0.02
            };
            for _ in 0..60 {
                for c in &centers {
                    let v: Vec<f32> = c.iter().map(|x| x + jitter()).collect();
                    flat.extend_from_slice(&v);
                }
            }
            let cb = VecCodebook::fit(&flat, dim, 3, 12);
            assert_eq!(cb.k(), 3);

            // Two FRESH near-duplicates of the same planted center must land on the same code.
            let a: Vec<f32> = centers[0].iter().map(|x| x + jitter()).collect();
            let b: Vec<f32> = centers[0].iter().map(|x| x + jitter()).collect();
            assert_eq!(
                cb.assign(&a),
                cb.assign(&b),
                "near-duplicates of the same centre must share a code"
            );

            // And the three planted centers must NOT all collapse onto one code (the codebook must
            // still discriminate real differences, not just be a constant function).
            let codes: std::collections::HashSet<u32> =
                centers.iter().map(|c| cb.assign(c)).collect();
            assert_eq!(
                codes.len(),
                3,
                "distinct planted centres must get distinct codes"
            );
        }

        #[test]
        fn assign_is_deterministic_and_bounded() {
            let dim = 4;
            let flat: Vec<f32> = (0..200).map(|i| ((i * 7) % 11) as f32 / 11.0).collect();
            let cb = VecCodebook::fit(&flat, dim, 16, 8);
            for row in flat.chunks(dim) {
                let j = cb.assign(row);
                assert!(j < cb.k() as u32);
                assert_eq!(
                    j,
                    cb.assign(row),
                    "assign must be a pure function of the codebook and input"
                );
            }
        }

        /// An empty cluster must keep a real centroid, not collapse to the origin — zero is a
        /// meaningful point (blank) in a contrast-normalised feature space, not a safe "no data" default.
        #[test]
        fn empty_cluster_keeps_a_real_centroid_not_zero() {
            // Two tight groups, more centroids requested than the data can support -> some start
            // empty on iteration 1 and must not decay toward the origin.
            let dim = 3;
            let mut flat = Vec::new();
            for i in 0..40 {
                let v = if i % 2 == 0 {
                    [0.8, 0.8, 0.8]
                } else {
                    [0.82, 0.79, 0.81]
                };
                flat.extend_from_slice(&v);
            }
            let cb = VecCodebook::fit(&flat, dim, 5, 6);
            for c in cb.centroids.chunks(dim) {
                let norm: f32 = c.iter().map(|v| v * v).sum::<f32>().sqrt();
                assert!(
                    norm > 0.1,
                    "a centroid collapsed toward zero instead of keeping its init: {c:?}"
                );
            }
        }
    }
}
