//! `msx_knee` — pick the LIFT by the knee in its log-spectrum, before fitting any head.
//!
//! ## Why this exists
//!
//! Every `msx_*` example in this directory optimises the READ over one fixed lift, and the corpus
//! is unanimous that this is the wrong free variable — `graph-closedform-vs-gnn/NOTES.md:43`:
//! "holding the lift fixed and optimizing the read harder moved every number DOWN. The bottleneck
//! is the lift, not the read." This example does not fit a classifier at all. It measures a
//! property of each lift's Gram and reports whether a read over that lift could pay for itself.
//!
//! ## The criterion, in log coordinates
//!
//! The ridge is a Lagrangian: `min ||XW - Y||^2` subject to `||W||^2 <= C`, with lambda the
//! multiplier. Its effective degrees of freedom is EXACTLY a logistic in log-eigenvalue space:
//!
//! ```text
//!   df(lambda) = sum_j  s_j/(s_j + lambda)
//!              = sum_j  1/(1 + exp(-(ln s_j - ln lambda)))
//!              = sum_j  sigma(ln s_j - ln lambda)
//! ```
//!
//! so lambda is a SOFT THRESHOLD sliding along the log-spectrum: modes with `ln s_j` well above
//! `ln lambda` count 1, those below count 0, and each switches over a width of order 1 nat.
//!
//! The MDL free energy (`modelfold::train::evolve`, `Song/Evolve.lean`) is `F = bits(M) + bits(D|M)`, one
//! integer, no weight to tune. `bits(M)` falls with lambda (fewer effective parameters) and
//! `bits(D|M)` rises (worse fit). F has an INTERIOR minimum only where those rates cross — and
//! that requires a PLATEAU in df, i.e. a range of `ln lambda` over which no mode is switching.
//!
//! A plateau in df is a GAP in the log-spectrum. So:
//!
//! > **A lift is worth reading iff its Gram's log-spectrum has a knee.** The knee's location is
//! > `ln lambda*`; the plateau's width is the margin by which F can clear the null model.
//!
//! Measured on the rotor-carry lift (`msx_vision_carry`): 44 modes spread over **6.11 nats**, i.e.
//! 44 unit-width logistic steps packed into 6 nats. They switch off together, df has no plateau, F
//! never turns, and no lambda beats the null — F 46,009 vs null 43,693, short by 2,316 millibits.
//! That is a near-white spectrum: `REG-3`'s flat-spectrum verdict read in the coordinate where it
//! is legible.
//!
//! ## Two cheap identities this relies on
//!
//! 1. `n << p`, so use the SAMPLE Gram `K = X X^T` (n x n), whose nonzero spectrum is identical to
//!    `X^T X`'s (p x p). For n=45, p=1536 that is ~1000x less work than the 18.4s dense path
//!    `msx_vision_carry` was taking. Same kernel-trick identity that keeps `cca.rs` off a dense
//!    `dx x dx` inverse.
//! 2. In `K`'s eigenbasis with `c_j = v_j . y`, the ridge residual is closed form at every lambda:
//!    `RSS(lambda) = sum_j [lambda/(s_j+lambda)]^2 c_j^2`. One eigendecomposition serves the whole
//!    `ln lambda` axis — no refit per candidate. The loop never runs.
//!
//! ```text
//!   cargo run -p modelfold --release --example msx_knee -- --data=<dir>
//! ```

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::arch::rotorlm::RotorLM;
use modelfold::medical::msx::{
    aggregates, load_features, load_labels, read_slices, F_SLICE, HW, PLANES,
};
use modelfold::VecCodebook;
use rayon::prelude::*;
use std::time::Instant;

/// Deflated power iteration on a dense symmetric matrix. Rayleigh quotient taken on the
/// UN-normalised image (`spectral.rs:180`), mode-varied seed (`spectral.rs:170`) — the two things
/// the hand-rolled copies in this directory each got wrong.
fn top_modes_dense(a: &[f64], d: usize, r: usize, iters: usize) -> Vec<(f64, Vec<f64>)> {
    let mut modes: Vec<(f64, Vec<f64>)> = Vec::with_capacity(r);
    let mut matrix = a.to_vec();
    for m in 0..r {
        let mut v: Vec<f64> = (0..d).map(|i| (((i + 1) * (m + 1)) as f64).cos()).collect();
        let n0 = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        v.iter_mut().for_each(|x| *x /= n0);
        let mut av = vec![0.0f64; d];
        for _ in 0..iters {
            for i in 0..d {
                av[i] = (0..d).map(|j| matrix[i * d + j] * v[j]).sum();
            }
            let nn = av.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nn < 1e-300 {
                break;
            }
            for i in 0..d {
                v[i] = av[i] / nn;
            }
        }
        for i in 0..d {
            av[i] = (0..d).map(|j| matrix[i * d + j] * v[j]).sum();
        }
        let lam: f64 = v.iter().zip(&av).map(|(a, b)| a * b).sum();
        for i in 0..d {
            for j in 0..d {
                matrix[i * d + j] -= lam * v[i] * v[j];
            }
        }
        modes.push((lam, v));
    }
    modes
}

/// Column z-score using TRAIN statistics only; non-finite values are zeroed before they can reach
/// a fold (`FoldTrainer::fold` and `Cca::fold` perform no finiteness check of their own, and a
/// single NaN poisons an entire row AND column of the Gram).
fn zscore(x: &mut [f64], n: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut mu, mut sd) = (vec![0.0f64; d], vec![1.0f64; d]);
    for j in 0..d {
        let m: f64 = (0..n).map(|i| x[i * d + j]).sum::<f64>() / n as f64;
        let s = ((0..n)
            .map(|i| {
                let e = x[i * d + j] - m;
                e * e
            })
            .sum::<f64>()
            / n as f64)
            .sqrt();
        let s = if s.is_finite() && s > 1e-8 { s } else { 1.0 };
        mu[j] = m;
        sd[j] = s;
        for i in 0..n {
            let v = (x[i * d + j] - m) / s;
            x[i * d + j] = if v.is_finite() { v } else { 0.0 };
        }
    }
    (mu, sd)
}

/// Apply TRAIN statistics to held-out rows. Never refit on val.
fn apply_z(x: &mut [f64], n: usize, d: usize, mu: &[f64], sd: &[f64]) {
    for i in 0..n {
        for j in 0..d {
            let v = (x[i * d + j] - mu[j]) / sd[j];
            x[i * d + j] = if v.is_finite() { v } else { 0.0 };
        }
    }
}

fn auc(scores: &[f64], labels: &[u8]) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let pos = labels.iter().filter(|&&l| l == 1).count() as f64;
    let neg = labels.len() as f64 - pos;
    if pos == 0.0 || neg == 0.0 {
        return 0.5;
    }
    let mut sum = 0.0f64;
    for (rank, &i) in order.iter().enumerate() {
        if labels[i] == 1 {
            sum += rank as f64 + 1.0;
        }
    }
    (sum - pos * (pos + 1.0) / 2.0) / (pos * neg)
}

struct Knee {
    kept: usize,
    ln_spread: f64,
    gap: f64,
    gap_at: f64,
    df_at_gap: f64,
    f_min: i64,
    f_null: i64,
    ln_lam_star: f64,
    turned: bool,
    val_auc: f64,
    val_auc_interp: f64,
}

/// The whole measurement: sample Gram -> spectrum -> log-geometry -> free energy over ln lambda,
/// then the held-out AUC AT the selected lambda. Selection uses train only; val is scored once.
#[allow(clippy::too_many_arguments)]
fn knee(x: &mut [f64], n: usize, d: usize, y: &[u8], xv: &mut [f64], nv: usize, yv: &[u8]) -> Knee {
    let (mu, sd) = zscore(x, n, d);
    apply_z(xv, nv, d, &mu, &sd);

    // K = X X^T (n x n) — same nonzero spectrum as X^T X (d x d), at (n/d)^2 the cost.
    let mut kmat = vec![0.0f64; n * n];
    for a in 0..n {
        for b in a..n {
            let v: f64 = (0..d).map(|j| x[a * d + j] * x[b * d + j]).sum();
            kmat[a * n + b] = v;
            kmat[b * n + a] = v;
        }
    }
    let mut modes = top_modes_dense(&kmat, n, n, 300);

    // Relative floor: X^T X is PSD, so anything at or below s_1*1e-10 is roundoff. An ABSOLUTE
    // floor (1e-12, as used elsewhere in this crate) sits below the roundoff level of data at this
    // scale and admits junk directions — which then set ln(s_min) to garbage and blow the log-grid
    // out by hundreds of decades.
    let s1 = modes[0].0;
    let keep = modes
        .iter()
        .position(|(s, _)| *s <= s1 * 1e-10)
        .unwrap_or(modes.len());
    modes.truncate(keep.max(1));
    let kept = modes.len();
    let s: Vec<f64> = modes.iter().map(|(l, _)| *l).collect();
    let lns: Vec<f64> = s.iter().map(|v| v.ln()).collect();

    // The knee: the largest consecutive gap in ln s. That gap IS the df plateau — no mode switches
    // across it, so lambda can sit in it and F can have an interior minimum there.
    let (mut gap, mut gap_at, mut df_at_gap) = (0.0f64, 0.0f64, 0.0f64);
    for j in 0..kept.saturating_sub(1) {
        let g = lns[j] - lns[j + 1];
        if g > gap {
            gap = g;
            gap_at = 0.5 * (lns[j] + lns[j + 1]);
            df_at_gap = (j + 1) as f64;
        }
    }

    // y centred; c_j = v_j . y in K's eigenbasis. RSS(lambda) is then closed form at every lambda.
    let ybar = y.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let yc: Vec<f64> = y.iter().map(|&v| v as f64 - ybar).collect();
    let c: Vec<f64> = modes
        .iter()
        .map(|(_, v)| v.iter().zip(&yc).map(|(a, b)| a * b).sum::<f64>())
        .collect();
    // CLASSIFICATION code length, not Gaussian. `(n/2)log2(RSS/n)` diverges to -inf as RSS -> 0,
    // and with rank 44 against n=45 the design interpolates the labels exactly at small lambda —
    // so every lift "cleared the null" by an unbounded margin, which is the currency failing, not
    // the lifts succeeding. The labels are binary; charge -log2 p[true], which is bounded below by
    // 0. Hard check on the result: the null must land at n*H(prior) for EVERY lift, since it does
    // not depend on the features at all.
    let price = 0.5 * (n as f64).log2();
    let bits_ce = |yhat: &[f64]| -> f64 {
        let mut b = 0.0f64;
        for (i, &p) in yhat.iter().enumerate() {
            let p = p.clamp(1e-6, 1.0 - 1e-6);
            b += if y[i] == 1 {
                -p.log2()
            } else {
                -(1.0 - p).log2()
            };
        }
        b
    };
    let f_null = (bits_ce(&vec![ybar; n]) * 1000.0).round() as i64;

    // Grid uniform in ln lambda, range read off the spectrum: below ln s_min every mode is on,
    // above ln s_max every mode is off, so [ln s_min - 3, ln s_max + 3] covers the whole transition
    // and nothing else. No arbitrary decades; no chance of the optimum sitting off the edge.
    let (lo, hi) = (lns[kept - 1] - 3.0, lns[0] + 3.0);
    let steps = 400;
    let (mut f_min, mut ln_lam_star, mut prev, mut turned) = (i64::MAX, 0.0f64, i64::MAX, false);
    for i in 0..=steps {
        let ln_lam = lo + (hi - lo) * (i as f64 / steps as f64);
        let lam = ln_lam.exp();
        let df: f64 = s.iter().map(|sj| sj / (sj + lam)).sum();
        // Fitted values, closed form in K's eigenbasis: yhat = ybar + sum_j [s_j/(s_j+lam)] c_j v_j.
        // One eigendecomposition serves every lambda — no refit.
        let mut yhat = vec![ybar; n];
        for (j, (sj, cj)) in s.iter().zip(&c).enumerate() {
            let shrink = sj / (sj + lam);
            let vj = &modes[j].1;
            for i in 0..n {
                yhat[i] += shrink * cj * vj[i];
            }
        }
        let f = ((df * price + bits_ce(&yhat)) * 1000.0).round() as i64;
        if f > prev && !turned && i > 0 {
            turned = true;
        }
        prev = f;
        if f < f_min {
            f_min = f;
            ln_lam_star = ln_lam;
        }
    }

    // Held-out score, in the kernel form. w = X^T (K+lam I)^-1 yc, so
    //   yhat_val = (Xva X^T) (K+lam I)^-1 yc  =  Kva . sum_j [c_j/(s_j+lam)] v_j
    // Evaluated ONCE, at the lambda the free energy selected on train. Val never enters selection.
    let mut kva = vec![0.0f64; nv * n];
    for a in 0..nv {
        for b in 0..n {
            kva[a * n + b] = (0..d).map(|j| xv[a * d + j] * x[b * d + j]).sum();
        }
    }
    let score_at = |lam: f64| -> Vec<f64> {
        let mut alpha = vec![0.0f64; n];
        for (j, (sj, cj)) in s.iter().zip(&c).enumerate() {
            let w = cj / (sj + lam);
            let vj = &modes[j].1;
            for i in 0..n {
                alpha[i] += w * vj[i];
            }
        }
        (0..nv)
            .map(|a| (0..n).map(|b| kva[a * n + b] * alpha[b]).sum::<f64>())
            .collect()
    };
    let val_auc = auc(&score_at(ln_lam_star.exp()), yv);
    // Reference point: lambda at the knee itself (the geometry's own pick), independent of the
    // MDL price constant. If the criterion is real these two should agree.
    let val_auc_interp = auc(&score_at(gap_at.exp()), yv);

    Knee {
        kept,
        ln_spread: lns[0] - lns[kept - 1],
        gap,
        gap_at,
        df_at_gap,
        f_min,
        f_null,
        ln_lam_star,
        turned,
        val_auc,
        val_auc_interp,
    }
}

fn report(name: &str, k: &Knee) {
    let margin = k.f_null - k.f_min;
    println!(
        "{name:<18} {:>4} {:>9.2} {:>8.2} {:>7.1} {:>9} {:>8} {:>10.4} {:>10.4}",
        k.kept,
        k.ln_spread,
        k.gap,
        k.df_at_gap,
        margin,
        if k.turned { "interior" } else { "edge" },
        k.val_auc,
        k.val_auc_interp
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = args
        .iter()
        .position(|a| a == "--data")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| {
            args.iter()
                .position(|a| a.starts_with("--data="))
                .and_then(|i| args[i].strip_prefix("--data=").map(String::from))
                .expect("--data=<dir>")
        });
    let started = Instant::now();
    let labels = load_labels(&format!("{data}/msx_train.bin"));
    let n = labels.len();
    println!(
        "msx_knee: {n} train studies, {:.1}% positive\n",
        100.0 * labels.iter().filter(|&&l| l == 1).count() as f64 / n as f64
    );
    println!("A lift is worth reading iff its log-spectrum has a knee: a gap in ln s is a plateau");
    println!("in df(lambda) = sum_j sigma(ln s_j - ln lambda), and only a plateau lets F turn.\n");
    let labels_v = load_labels(&format!("{data}/msx_val.bin"));
    let nv = labels_v.len();
    println!(
        "{:<18} {:>4} {:>9} {:>8} {:>7} {:>9} {:>8} {:>10} {:>10}",
        "lift", "rank", "ln-spread", "knee-gap", "df@knee", "F-margin", "min", "AUC@F*", "AUC@knee"
    );

    let studies = load_features(&format!("{data}/msx_train.bin"));
    let studies_v = load_features(&format!("{data}/msx_val.bin"));

    // ── LIFT 1: MSXF2 hand features, mean+max pooled per plane (the msx_reg3 / historical lift)
    let handfeat = |ss: &[modelfold::medical::msx::Study]| -> (Vec<f64>, usize) {
        let d = 2 * F_SLICE * PLANES;
        let mut x = vec![0.0f64; ss.len() * d];
        for (i, s) in ss.iter().enumerate() {
            for p in 0..PLANES {
                let ns = s.slices(p);
                for j in 0..F_SLICE {
                    let mut mean = 0.0f64;
                    let mut mx = f64::NEG_INFINITY;
                    for sl in 0..ns {
                        let v = s.f(p, sl, j) as f64;
                        mean += v;
                        if v > mx {
                            mx = v;
                        }
                    }
                    let (mean, mx) = if ns > 0 {
                        (mean / ns as f64, mx)
                    } else {
                        (0.0, 0.0)
                    };
                    x[i * d + p * F_SLICE + j] = mean;
                    x[i * d + PLANES * F_SLICE + p * F_SLICE + j] = mx;
                }
            }
        }
        (x, d)
    };
    {
        let (mut x, d) = handfeat(&studies);
        let (mut xv, _) = handfeat(&studies_v);
        report(
            "msxf2-handfeat",
            &knee(&mut x, n, d, &labels, &mut xv, nv, &labels_v),
        );
    }

    // ── LIFT 2: study aggregates (the N_AGG summary vector)
    let agg = |ss: &[modelfold::medical::msx::Study]| -> (Vec<f64>, usize) {
        let d = aggregates(&ss[0]).len();
        let mut x = vec![0.0f64; ss.len() * d];
        for (i, s) in ss.iter().enumerate() {
            let a = aggregates(s);
            let m = d.min(a.len());
            x[i * d..i * d + m].copy_from_slice(&a[..m]);
        }
        (x, d)
    };
    {
        let (mut x, d) = agg(&studies);
        let (mut xv, _) = agg(&studies_v);
        report(
            "msxf2-aggregates",
            &knee(&mut x, n, d, &labels, &mut xv, nv, &labels_v),
        );
    }

    // ── LIFT 3: Lloyd codebook over slice features, per-study code histogram.
    //    The codebook is fitted on TRAIN ONLY and then applied to val — fitting it on the union
    //    would leak the held-out geometry into the lift.
    {
        let kcodes = 256usize;
        let flatten = |ss: &[modelfold::medical::msx::Study]| -> (Vec<f32>, Vec<usize>) {
            let (mut flat, mut per) = (Vec::new(), Vec::with_capacity(ss.len()));
            for s in ss {
                let mut cnt = 0usize;
                for p in 0..PLANES {
                    for sl in 0..s.slices(p) {
                        for j in 0..F_SLICE {
                            flat.push(s.f(p, sl, j));
                        }
                        cnt += 1;
                    }
                }
                per.push(cnt);
            }
            (flat, per)
        };
        let (flat, per_study) = flatten(&studies);
        let (flat_v, per_v) = flatten(&studies_v);
        let cb = VecCodebook::fit(&flat, F_SLICE, kcodes, 12);
        let hist = |flat: &[f32], per: &[usize]| -> Vec<f64> {
            let mut x = vec![0.0f64; per.len() * kcodes];
            let mut fi = 0usize;
            for (i, &cnt) in per.iter().enumerate() {
                for _ in 0..cnt {
                    let code = cb.assign(&flat[fi * F_SLICE..(fi + 1) * F_SLICE]) as usize;
                    x[i * kcodes + code] += 1.0;
                    fi += 1;
                }
            }
            x
        };
        let mut x = hist(&flat, &per_study);
        let mut xv = hist(&flat_v, &per_v);
        report(
            "lloyd-code-hist",
            &knee(&mut x, n, kcodes, &labels, &mut xv, nv, &labels_v),
        );
    }

    // ── LIFT 4: the rotor carry (msx_vision_carry's lift) — needs the raw slices
    {
        let slices = read_slices(&format!("{data}/slices_train.bin"));
        let slices_v = read_slices(&format!("{data}/slices_val.bin"));
        let rotor = RotorLM::new(256, 64, 8, 2, 42);
        let dr = rotor.v_sz;
        let d = 2 * dr * PLANES;
        let build = |slices: &[Vec<Vec<u8>>], rows: usize| -> Vec<f64> {
            let mut x = vec![0.0f64; rows * d];
            x.par_chunks_mut(d)
                .zip(slices.par_iter())
                .for_each(|(row, s)| {
                    let mut mean = vec![0.0f64; dr * PLANES];
                    let mut mx = vec![f64::NEG_INFINITY; dr * PLANES];
                    let mut cnt = vec![0usize; PLANES];
                    let patch = HW / 16;
                    for p in 0..PLANES {
                        let sl = s[p].len() / (HW * HW);
                        for kk in 0..sl {
                            let px = &s[p][kk * HW * HW..(kk + 1) * HW * HW];
                            let mut st = rotor.decode_state();
                            let mut sv = vec![0.0f64; dr];
                            let mut toks = [0usize; 256];
                            for gy in 0..16 {
                                for gx in 0..16 {
                                    let mut acc = 0u64;
                                    for yy in 0..patch {
                                        let row0 = (gy * patch + yy) * HW + gx * patch;
                                        for xx in 0..patch {
                                            acc += u64::from(px[row0 + xx]);
                                        }
                                    }
                                    toks[gy * 16 + gx] =
                                        ((acc / (patch * patch) as u64) as usize).min(255);
                                }
                            }
                            for &t in toks.iter() {
                                sv = rotor.step(&mut st, t);
                            }
                            for j in 0..dr {
                                mean[p * dr + j] += sv[j];
                                if sv[j] > mx[p * dr + j] {
                                    mx[p * dr + j] = sv[j];
                                }
                            }
                            cnt[p] += 1;
                        }
                        if cnt[p] > 0 {
                            for j in 0..dr {
                                mean[p * dr + j] /= cnt[p] as f64;
                            }
                        } else {
                            for j in 0..dr {
                                mx[p * dr + j] = 0.0;
                            }
                        }
                    }
                    row[..dr * PLANES].copy_from_slice(&mean);
                    row[dr * PLANES..].copy_from_slice(&mx);
                    for v in row.iter_mut() {
                        if !v.is_finite() {
                            *v = 0.0;
                        }
                    }
                });
            x
        };
        let mut x = build(&slices, n);
        let mut xv = build(&slices_v, nv);
        report(
            "rotor-carry",
            &knee(&mut x, n, d, &labels, &mut xv, nv, &labels_v),
        );
    }

    println!("\ntotal {:.1}s", started.elapsed().as_secs_f64());
}
