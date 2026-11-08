//! media — merged module.
//!
//! Was 3 sibling files (mel.rs, vidgen.rs, voxgen.rs), one subsystem
//! split across separate names. Each is now an inline submodule:
//! `crate::media::<name>`. Same items, same tests, one file.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

pub mod mel {
    //! Mel — the audio frontend of the STT stack: PCM → mel-spectrogram frames. The missing
    //! primitive between transcode's decoders (audio → PCM samples) and the fold's models
    //! (the count/ridge reads). Pure Rust, zero deps — the corpus's own style: framing +
    //! Hann window + radix-2 FFT + the mel filterbank + log.
    //!
    //! The mel frame IS the audio's code-lattice: (frame, band) cells of log energy — the
    //! same lattice shape `vidgen_fold` folds on time, `geo_fold` on space; here the fold's
    //! context rides the TIME axis (previous frames' mel-codes in the suffix filtration).
    //! Standard frontend geometry: 16 kHz, 25 ms frames (400 samples), 10 ms hop (160),
    //! 512-pt FFT, 80 mel bands.

    /// Radix-2 iterative FFT (Cooley–Tukey with bit-reversal) over complex samples.
    /// `n` must be a power of two. In-place.
    pub fn fft(re: &mut [f64], im: &mut [f64]) {
        let n = re.len();
        debug_assert!(n.is_power_of_two());
        // bit-reversal permutation
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        while len <= n {
            let ang = -2.0 * std::f64::consts::PI / len as f64;
            let (wr, wi) = (ang.cos(), ang.sin());
            let mut half = 0usize;
            while half < n {
                let (mut cur_r, mut cur_i) = (1.0f64, 0.0f64);
                for k in 0..len / 2 {
                    let i0 = half + k;
                    let i1 = i0 + len / 2;
                    let (tr, ti) = (
                        cur_r * re[i1] - cur_i * im[i1],
                        cur_r * im[i1] + cur_i * re[i1],
                    );
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                    let nr = cur_r * wr - cur_i * wi;
                    cur_i = cur_r * wi + cur_i * wr;
                    cur_r = nr;
                }
                half += len;
            }
            len <<= 1;
        }
    }

    /// Mel filterbank: `n_mels` triangular filters over the mel-scaled spectrum, mapping
    /// `n_fft/2+1` bins → `n_mels` bands. The classic HTK-style mel scale: `2595·log10(1+f/700)`.
    #[must_use]
    pub fn mel_filterbank(sample_rate: u32, n_fft: usize, n_mels: usize) -> Vec<f64> {
        let n_bins = n_fft / 2 + 1;
        let f_min = 0.0f64;
        let f_max = sample_rate as f64 / 2.0;
        let mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
        let inv = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
        let (m_min, m_max) = (mel(f_min), mel(f_max));
        let mut banks = vec![0.0f64; n_bins * n_mels];
        for m in 0..n_mels {
            let (m0, m1, m2) = (
                m_min + (m as f64 - 1.0) * (m_max - m_min) / (n_mels as f64 + 1.0),
                m_min + m as f64 * (m_max - m_min) / (n_mels as f64 + 1.0),
                m_min + (m as f64 + 1.0) * (m_max - m_min) / (n_mels as f64 + 1.0),
            );
            let (f0, f1, f2) = (inv(m0), inv(m1), inv(m2));
            for k in 0..n_bins {
                let f = k as f64 * sample_rate as f64 / n_fft as f64;
                let h = if f < f0 || f > f2 {
                    0.0
                } else if f <= f1 {
                    (f - f0) / (f1 - f0).max(1e-9)
                } else {
                    (f2 - f) / (f2 - f1).max(1e-9)
                };
                banks[m * n_bins + k] = h;
            }
        }
        banks
    }

    /// The mel frontend: PCM (mono, f32 in −1..1) → log-mel frames, row-major
    /// `[n_frames, n_mels]`. Standard geometry: `sample_rate`, `n_fft` (pow2), `hop`,
    /// `n_mels`. Frames are Hann-windowed; the log is floor-guarded.
    #[must_use]
    pub fn mel_frames(
        pcm: &[f32],
        sample_rate: u32,
        n_fft: usize,
        hop: usize,
        n_mels: usize,
    ) -> Vec<f32> {
        let bank = mel_filterbank(sample_rate, n_fft, n_mels);
        let n_bins = n_fft / 2 + 1;
        let n_frames = pcm.len().saturating_sub(n_fft) / hop + 1;
        let mut out = vec![0f32; n_frames * n_mels];
        let hann: Vec<f64> = (0..n_fft)
            .map(|i| {
                0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / (n_fft - 1) as f64).cos())
            })
            .collect();
        let mut re = vec![0f64; n_fft];
        let mut im = vec![0f64; n_fft];
        for t in 0..n_frames {
            let base = t * hop;
            for i in 0..n_fft {
                re[i] = f64::from(pcm[base + i]) * hann[i];
                im[i] = 0.0;
            }
            fft(&mut re, &mut im);
            // power spectrum, then the mel-weighted log energies
            for m in 0..n_mels {
                let mut e = 0.0f64;
                for k in 0..n_bins {
                    let b = bank[m * n_bins + k];
                    if b > 0.0 {
                        e += b * (re[k] * re[k] + im[k] * im[k]);
                    }
                }
                out[t * n_mels + m] = (e.max(1e-10).ln() * 10.0) as f32;
            }
        }
        out
    }

    /// A pure tone at `freq` Hz, `secs` long at `sample_rate` — the frontend's test signal.
    #[must_use]
    pub fn tone(freq: f64, secs: f64, sample_rate: u32) -> Vec<f32> {
        let n = (secs * sample_rate as f64) as usize;
        (0..n)
            .map(|i| {
                (2.0 * std::f64::consts::PI * freq * i as f64 / sample_rate as f64).sin() as f32
                    * 0.5
            })
            .collect()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn fft_of_a_pure_tone_peaks_at_its_bin() {
            let sr = 16000u32;
            let n_fft = 512usize;
            let pcm = tone(1000.0, 0.1, sr);
            let mut re: Vec<f64> = pcm.iter().take(n_fft).map(|&v| f64::from(v)).collect();
            let mut im = vec![0f64; n_fft];
            fft(&mut re, &mut im);
            let expected = (1000.0 * n_fft as f64 / sr as f64).round() as usize;
            let peak = (1..n_fft / 2)
                .max_by(|&a, &b| {
                    (re[a] * re[a] + im[a] * im[a]).total_cmp(&(re[b] * re[b] + im[b] * im[b]))
                })
                .unwrap();
            assert!(
                (peak as i64 - expected as i64).abs() <= 1,
                "peak {peak} vs expected {expected}"
            );
        }

        #[test]
        fn mel_energy_concentrates_in_the_tone_band() {
            let sr = 16000u32;
            let frames = mel_frames(&tone(1000.0, 0.2, sr), sr, 512, 160, 40);
            let n_frames = frames.len() / 40;
            assert!(n_frames >= 10);
            // the loudest band over the middle frame should be the 1 kHz band: mel(1000)=1000,
            // mel(8000)=2840, band m peaks at m·2840/41 → m ≈ 14
            let mid = frames[n_frames / 2 * 40..(n_frames / 2 + 1) * 40].to_vec();
            let peak = mid
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert!(
                (12..=17).contains(&peak),
                "peak mel band {peak} should sit near 1 kHz (computed ~14)"
            );
        }
    }
}

pub mod vidgen {
    //! VidGen — the video surface as the temporal lattice fold.
    //!
    //! The same lattice-fold as the image surface with the TEMPORAL face added: the code
    //! stream's context carries the PREVIOUS FRAME's codes at the same spatial positions
    //! (the suffix filtration has no order limit — the causal spacetime lattice). The
    //! measurement is the temporal win: bits/code with the temporal context vs spatial-only
    //! on the SAME data, same alphabet. Generation rolls the future out of a seed frame.
    //!
    //! The fold's one operation on video: frames → patch-code lattice (veccode alphabet),
    //! the count model folds (spatial + temporal) contexts, and the next frame's codes are
    //! read off the seed — O(1) per patch, the streaming law (the fold once, reads after).

    use crate::arch::token_countlm::TokenCountLM;
    use crate::quant::veccode::VecCodebook;

    /// The temporal-lattice model: one seed over a video corpus.
    pub struct VidGen {
        /// The codebook (the video's own alphabet).
        pub cb: VecCodebook,
        /// The count model: context = [left, up, ul] + [t−1: left, up, same].
        pub lm: TokenCountLM,
    }

    impl VidGen {
        /// Fold a corpus of videos: each is (code stream per frame), the 2D+time context.
        /// `codes_of` maps a frame's patch vectors to codes through `self.cb`.
        #[must_use]
        pub fn fold_corpus(frames: &[Vec<f32>], dim: usize, k: usize, sample: usize) -> VidGen {
            // the alphabet over the corpus's patches
            let mut flat: Vec<f32> = Vec::new();
            for fr in frames {
                for (i, v) in fr.chunks(dim).enumerate() {
                    if i % sample == 0 {
                        flat.extend_from_slice(v);
                    }
                }
            }
            let cb = VecCodebook::fit(&flat, dim, k, 6);
            // the fold: per frame, the 2D+time context
            let mut lm = TokenCountLM::new(6, k);
            for (fi, fr) in frames.iter().enumerate() {
                let g = ((fr.len() / dim) as f64).sqrt() as usize;
                let codes: Vec<u32> = fr.chunks(dim).map(|ch| cb.assign(ch)).collect();
                if fi > 0 {
                    let prev: Vec<u32> =
                        frames[fi - 1].chunks(dim).map(|ch| cb.assign(ch)).collect();
                    for py in 0..g {
                        for px in 0..g {
                            let i = py * g + px;
                            let (left, up, ul) = (
                                if px > 0 {
                                    codes[i - 1]
                                } else {
                                    u32::MAX % k as u32
                                },
                                if py > 0 {
                                    codes[i - g]
                                } else {
                                    u32::MAX % k as u32
                                },
                                if px > 0 && py > 0 {
                                    codes[i - g - 1]
                                } else {
                                    u32::MAX % k as u32
                                },
                            );
                            let (t_l, t_u, t_s) = (
                                if px > 0 {
                                    prev[i - 1]
                                } else {
                                    u32::MAX % k as u32
                                },
                                if py > 0 {
                                    prev[i - g]
                                } else {
                                    u32::MAX % k as u32
                                },
                                prev[i],
                            );
                            lm.fold_labeled(&[left, up, ul, t_l, t_u, t_s], codes[i], 1);
                        }
                    }
                }
            }
            VidGen { cb, lm }
        }

        /// Held-out bits/code: temporal (6-ctx) vs spatial-only (3-ctx) on the same data.
        #[must_use]
        pub fn bits(&self, frames: &[Vec<f32>], dim: usize) -> (f64, f64) {
            let r = self.lm.reader();
            let k = self.cb.k();
            let (mut bt, mut bs, mut n) = (0.0f64, 0.0f64, 0usize);
            for (fi, fr) in frames.iter().enumerate() {
                let g = ((fr.len() / dim) as f64).sqrt() as usize;
                let codes: Vec<u32> = fr.chunks(dim).map(|ch| self.cb.assign(ch)).collect();
                if fi == 0 {
                    continue;
                }
                let prev: Vec<u32> = frames[fi - 1]
                    .chunks(dim)
                    .map(|ch| self.cb.assign(ch))
                    .collect();
                for py in 0..g {
                    for px in 0..g {
                        let i = py * g + px;
                        let (left, up, ul) = (
                            if px > 0 {
                                codes[i - 1]
                            } else {
                                u32::MAX % k as u32
                            },
                            if py > 0 {
                                codes[i - g]
                            } else {
                                u32::MAX % k as u32
                            },
                            if px > 0 && py > 0 {
                                codes[i - g - 1]
                            } else {
                                u32::MAX % k as u32
                            },
                        );
                        bs += -r.prob(&[left, up, ul], codes[i]).max(1e-9).log2();
                        let (t_l, t_u, t_s) = (
                            if px > 0 {
                                prev[i - 1]
                            } else {
                                u32::MAX % k as u32
                            },
                            if py > 0 {
                                prev[i - g]
                            } else {
                                u32::MAX % k as u32
                            },
                            prev[i],
                        );
                        bt += -r
                            .prob(&[left, up, ul, t_l, t_u, t_s], codes[i])
                            .max(1e-9)
                            .log2();
                        n += 1;
                    }
                }
            }
            (bs / n.max(1) as f64, bt / n.max(1) as f64)
        }

        /// The model's size in bytes.
        #[must_use]
        pub fn seed_bytes(&self) -> usize {
            self.lm.reader().size_bytes()
        }
    }
}

pub mod voxgen {
    //! VoxGen — the 3D surface: the O-Voxel-style geometry lattice fold. The TRELLIS.2
    //! foundation stood on the fold primitives.
    //!
    //! TRELLIS.2 (Microsoft, MIT, 4B): image → 3D via the **O-Voxel** sparse-voxel
    //! representation (the 3D alphabet: textured mesh ↔ voxel lattice, <10s CPU) + SC-VAE
    //! (16× latent compression) + three image-conditioned DiT rectified-flow models
    //! (structure → shape → texture). The fold's reading, one operation:
    //!
    //!   - **O-Voxel = the geometry code stream** — a shape is a quantized SDF/voxel lattice;
    //!     `veccode` is the alphabet, the lattice the context (this module).
    //!   - **the flows = the conditional joint folds** — `p(shape | image ctx)` is the same
    //!     `fold_labeled` shape the mask/action surfaces already measure; the O(1) diffusion
    //!     is the affine closed form (`crate::train::affine`) on the few-step trajectory.
    //!   - **the 4B weights = the carriers** (`crate::quant::lqquant`) + the MIX forward — the
    //!     DiT spec through the one interpreter.
    //!
    //! This module is the lattice core: fold a voxel/SDF lattice with the 3D causal
    //! neighborhood (left, up, front + diagonals), read bits/voxel (the shape's own
    //! redundancy), and roll out a shape from a seed slice.

    use crate::arch::token_countlm::TokenCountLM;

    /// The 3D lattice model over quantized voxel levels.
    pub struct VoxGen {
        pub lm: TokenCountLM,
        pub g: usize,
        pub levels: usize,
    }

    impl VoxGen {
        /// Fold a corpus of `g³` shapes (each `Vec<u32>` voxel levels, z-y-x raster) with the
        /// 6-neighbor 3D causal context.
        #[must_use]
        pub fn fold_corpus(shapes: &[Vec<u32>], g: usize, levels: usize) -> VoxGen {
            let mut lm = TokenCountLM::new(6, levels);
            for sh in shapes {
                for z in 0..g {
                    for y in 0..g {
                        for x in 0..g {
                            let c = |dx: i64, dy: i64, dz: i64| -> u32 {
                                let (nx, ny, nz) = (x as i64 + dx, y as i64 + dy, z as i64 + dz);
                                if nx < 0
                                    || ny < 0
                                    || nz < 0
                                    || nx >= g as i64
                                    || ny >= g as i64
                                    || nz >= g as i64
                                {
                                    u32::MAX % levels as u32
                                } else {
                                    sh[(nz * g as i64 + ny) as usize * g + nx as usize]
                                }
                            };
                            let ctx = [
                                c(-1, 0, 0),
                                c(0, -1, 0),
                                c(0, 0, -1),
                                c(-1, -1, 0),
                                c(-1, 0, -1),
                                c(0, -1, -1),
                            ];
                            lm.fold_labeled(&ctx, sh[(z * g + y) * g + x], 1);
                        }
                    }
                }
            }
            VoxGen { lm, g, levels }
        }

        /// Held-out bits/voxel vs the alphabet's uniform entropy — the shape's redundancy.
        #[must_use]
        pub fn bits_voxel(&self, shapes: &[Vec<u32>]) -> f64 {
            let r = self.lm.reader();
            let g = self.g;
            let (mut bits, mut n) = (0.0f64, 0usize);
            for sh in shapes {
                for z in 0..g {
                    for y in 0..g {
                        for x in 0..g {
                            let c = |dx: i64, dy: i64, dz: i64| -> u32 {
                                let (nx, ny, nz) = (x as i64 + dx, y as i64 + dy, z as i64 + dz);
                                if nx < 0
                                    || ny < 0
                                    || nz < 0
                                    || nx >= g as i64
                                    || ny >= g as i64
                                    || nz >= g as i64
                                {
                                    u32::MAX % self.levels as u32
                                } else {
                                    sh[(nz * g as i64 + ny) as usize * g + nx as usize]
                                }
                            };
                            let ctx = [
                                c(-1, 0, 0),
                                c(0, -1, 0),
                                c(0, 0, -1),
                                c(-1, -1, 0),
                                c(-1, 0, -1),
                                c(0, -1, -1),
                            ];
                            bits += -r.prob(&ctx, sh[(z * g + y) * g + x]).max(1e-9).log2();
                            n += 1;
                        }
                    }
                }
            }
            bits / n.max(1) as f64
        }

        /// Roll out a shape from a seed (the z=0 slice true): greedy decode the rest.
        #[must_use]
        pub fn roll_out(&self, seed_z0: &[u32]) -> Vec<u32> {
            let g = self.g;
            let mut codes = vec![0u32; g * g * g];
            for i in 0..g * g {
                codes[i] = seed_z0[i];
            }
            let r = self.lm.reader();
            for z in 1..g {
                for y in 0..g {
                    for x in 0..g {
                        let c = |dx: i64, dy: i64, dz: i64| -> u32 {
                            let (nx, ny, nz) = (x as i64 + dx, y as i64 + dy, z as i64 + dz);
                            if nx < 0
                                || ny < 0
                                || nz < 0
                                || nx >= g as i64
                                || ny >= g as i64
                                || nz >= g as i64
                            {
                                u32::MAX % self.levels as u32
                            } else {
                                codes[(nz * g as i64 + ny) as usize * g + nx as usize]
                            }
                        };
                        let ctx = [
                            c(-1, 0, 0),
                            c(0, -1, 0),
                            c(0, 0, -1),
                            c(-1, -1, 0),
                            c(-1, 0, -1),
                            c(0, -1, -1),
                        ];
                        let s = r.read(&ctx);
                        let mut best = 0;
                        let mut bp = 0.0f64;
                        for (t, pr) in r.probs(&s) {
                            if pr > bp {
                                bp = pr;
                                best = t;
                            }
                        }
                        codes[(z * g + y) * g + x] = best;
                    }
                }
            }
            codes
        }

        #[must_use]
        pub fn seed_bytes(&self) -> usize {
            self.lm.reader().size_bytes()
        }
    }
}
