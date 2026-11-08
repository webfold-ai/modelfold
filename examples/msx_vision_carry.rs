//! MSX via the native vision fold — the incumbent learned at O(1), no gradient.
//!
//! The same strong model we built for genomics (seed-regenerated encoder + the
//! label-subspace spectral read) applied to knee-MRI, using modelfold's native
//! vision face (`crate::arch::rotorlm::RotorLM` — fixed-size O(1) carry, no KV, no gradient):
//!
//!   1. per slice: fold the 256x256 u8 raster through a SEEDED rotor carry
//!      -> slice state (fixed size, independent of slice count)
//!   2. per study: mean + max pool the slice states (the MRNet aggregation)
//!   3. the label-subspace spectral read: drag X^T X + l I, power-iterate the
//!      top eigenmodes that carry the label, project, ridge-read
//!   4. AUC vs the MRNet incumbent 0.965
//!
//!   cargo run -p modelfold --release --example msx_vision_carry -- --data=<feats_dir>

// Matrices and projections keep their mathematical names (X, P) so the code reads like the derivation.
#![allow(non_snake_case)]

use modelfold::arch::rotorlm::RotorLM;
use modelfold::medical::msx::{load_labels, read_slices, HW, PLANES};
use modelfold::FoldTrainer;
use rayon::prelude::*;
use std::time::Instant;

fn auc(scores: &[f64], labels: &[u8]) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let y: Vec<u8> = order.iter().map(|&i| labels[i]).collect();
    let pos = labels.iter().filter(|&&l| l == 1).count() as f64;
    let neg = labels.len() as f64 - pos;
    if pos == 0.0 || neg == 0.0 {
        return 0.5;
    }
    let mut sum = 0.0f64;
    for (rank, &l) in y.iter().enumerate() {
        if l == 1 {
            sum += rank as f64 + 1.0;
        }
    }
    (sum - pos * (pos + 1.0) / 2.0) / (pos * neg)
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
    let train_labels = load_labels(&format!("{data}/msx_train.bin"));
    let validation_labels = load_labels(&format!("{data}/msx_val.bin"));
    let train_slices = read_slices(&format!("{data}/slices_train.bin"));
    let validation_slices = read_slices(&format!("{data}/slices_val.bin"));
    let n_train = train_labels.len();
    let n_val = validation_labels.len();
    let pos = train_labels.iter().filter(|&&l| l == 1).count();
    println!(
        "msx_vision_carry: {n_train} train / {n_val} val ({:.1}% pos)",
        100.0 * pos as f64 / n_train as f64
    );

    // the seeded rotor: v_sz = 256 (grayscale patch tokens), fixed O(1) carry
    let rotor = RotorLM::new(256, 64, 8, 2, 42);
    let d = rotor.v_sz; // the step read: vocab distribution (256-d), the slice encoding
    let dim = 2 * d * PLANES;
    println!("rotor state dim per slice: {d} floats (fixed, no KV, no gradient)");

    // 1+2: per slice, average each 16x16 pixel block -> 256 patch tokens (the
    // vision-native tokenization: 256 steps/slice, not 65K pixels); fold the
    // patch stream through the seeded rotor; per study, mean + max pool across
    // planes (the MRNet aggregation)
    fn study_states(rotor: &RotorLM, s: &[Vec<u8>], d: usize) -> Vec<f64> {
        let mut mean = vec![0.0f64; d * PLANES];
        let mut max = vec![f64::NEG_INFINITY; d * PLANES];
        let mut cnt = vec![0usize; PLANES];
        let patch = HW / 16;
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            for k in 0..sl {
                let px = &s[p][k * HW * HW..(k + 1) * HW * HW];
                if px.len() != HW * HW {
                    continue;
                }
                let mut st = rotor.decode_state();
                let mut sv = vec![0.0f64; d];
                // 256 patch tokens: mean of each 16x16 block, quantized to u8
                let mut patch_tokens = [0usize; 256];
                for gy in 0..16 {
                    for gx in 0..16 {
                        let mut acc = 0u64;
                        for y in 0..patch {
                            let row = (gy * patch + y) * HW + gx * patch;
                            for x in 0..patch {
                                acc += u64::from(px[row + x]);
                            }
                        }
                        patch_tokens[gy * 16 + gx] =
                            ((acc / (patch * patch) as u64) as usize).min(255);
                    }
                }
                for &t in patch_tokens.iter() {
                    sv = rotor.step(&mut st, t);
                }
                for j in 0..d {
                    mean[p * d + j] += sv[j];
                    if sv[j] > max[p * d + j] {
                        max[p * d + j] = sv[j];
                    }
                }
                cnt[p] += 1;
            }
            if cnt[p] > 0 {
                for j in 0..d {
                    mean[p * d + j] /= cnt[p] as f64;
                }
            } else {
                // THE NaN SOURCE (fixed 2026-08-11). `max` is seeded to NEG_INFINITY and only
                // written inside `if sv[j] > max[..]`, which sits inside the per-slice loop. A
                // plane with no usable slice left 256 entries at -inf, and the `cnt[p] > 0` guard
                // above only ever repaired `mean`. Downstream the train-only z-score computed
                // `-inf - (-inf) = NaN`, and `sqrt(NaN).max(1e-8)` returned 1e-8 -- because
                // `f64::max` returns its NON-NaN operand, the guard that looks protective is what
                // concealed the failure. Same trap this crate already documented at
                // `nullseed.rs:641`. One NaN feature then poisons a whole row AND column of the
                // 1536x1536 drag, so every eigenvalue came out NaN, every study score came out
                // NaN, and the reported AUC was decided by `total_cmp`'s ordering of the 12
                // validation studies -- a constant 0.8571 at every lambda, which is exactly the
                // "number that does not move with any input" signature.
                for j in 0..d {
                    max[p * d + j] = 0.0;
                }
            }
        }
        let mut out = mean;
        out.extend(max);
        // Belt and braces: no non-finite value may reach the fold. `Cca::fold`/`FoldTrainer::fold`
        // perform no finiteness check, so this is the last place it can be caught.
        for v in out.iter_mut() {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        out
    }

    // The fold is per-study independent, so it is embarrassingly parallel — it was costing ~69s
    // single-threaded on an 8-core box for 57 studies. Studies map to rows; nothing is shared but
    // the read-only rotor. Same shape as `doclaynet_fold.rs`.
    let t0 = Instant::now();
    let mut Xtr = vec![0.0f64; n_train * dim];
    Xtr.par_chunks_mut(dim)
        .zip(train_slices.par_iter())
        .for_each(|(row, s)| row.copy_from_slice(&study_states(&rotor, s, d)));
    let mut Xva = vec![0.0f64; n_val * dim];
    Xva.par_chunks_mut(dim)
        .zip(validation_slices.par_iter())
        .for_each(|(row, s)| row.copy_from_slice(&study_states(&rotor, s, d)));
    println!(
        "folded {n_train} train + {n_val} val studies in {:.1}s (O(1)/pixel, fixed state, {} threads)",
        t0.elapsed().as_secs_f64(),
        rayon::current_num_threads()
    );

    // z-score on TRAIN only
    let mut Xtr_z = vec![0.0f64; n_train * dim];
    let mut Xva_z = vec![0.0f64; n_val * dim];
    for j in 0..dim {
        let m: f64 = (0..n_train).map(|i| Xtr[i * dim + j]).sum::<f64>() / n_train as f64;
        let s = ((0..n_train)
            .map(|i| {
                let dd = Xtr[i * dim + j] - m;
                dd * dd
            })
            .sum::<f64>()
            / n_train as f64)
            .sqrt()
            .max(1e-8);
        for i in 0..n_train {
            Xtr_z[i * dim + j] = (Xtr[i * dim + j] - m) / s;
        }
        for i in 0..n_val {
            Xva_z[i * dim + j] = (Xva[i * dim + j] - m) / s;
        }
    }

    // 3: the drag's top eigenmodes.
    //
    // NOTE ON THE NAME: this is NOT a "label-subspace" read. It power-iterates X^T X + lambda I,
    // the features' OWN second moment — nothing in it refers to the label. The label-directed
    // reads in this crate are `crate::train::cca::Cca::{encoder, lda_encoder}` (whitened cross-moment),
    // `crate::train::crossmoment::CrossMoment` (PLS), and `foldtrain::FoldTrainer::solve` (ridge). Keeping the
    // misnomer out of the code so the next reader does not infer supervision that is not here.
    //
    // TWO BUGS FIXED (2026-08-11), both of which made the 32 modes near-duplicates of one
    // direction — which is also why the ridge below was invariant across lambda=1..10000:
    //
    //   1. The eigenvalue was `vector . matrix[..d]` — the eigenvector dotted against the
    //      matrix's FIRST ROW. Not a Rayleigh quotient, not even dimensionally the right object.
    //      Deflation then subtracted that meaningless scalar times v v^T, so each mode was
    //      barely removed and the next iteration re-found it. Correct form, per
    //      `spectral.rs:180`: apply the matrix to the converged v WITHOUT normalising, then take
    //      `lam = v . (A v)`.
    //   2. The seed was `vec![1.0; d]` — IDENTICAL for every mode. `spectral.rs:170` varies it
    //      per mode (`cos((i+1)(m+1))`) so the modes start apart.
    //
    // The same defect in `msx_ssl_spectral.rs` moved that example from AUC 0.9429 to 0.6286 when
    // corrected, so expect this number to move too.
    fn top_modes_dense(a: &[f64], d: usize, r: usize, iters: usize) -> Vec<(f64, Vec<f64>)> {
        let mut modes = Vec::new();
        let mut matrix = a.to_vec();
        for m in 0..r {
            // mode-varied deterministic seed, `spectral.rs:170`
            let mut vector: Vec<f64> = (0..d).map(|i| (((i + 1) * (m + 1)) as f64).cos()).collect();
            let nrm0 = vector.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            for x in vector.iter_mut() {
                *x /= nrm0;
            }
            let mut previous = f64::INFINITY;
            let mut stable = 0usize;
            for _ in 0..iters {
                let mut scratch = vec![0.0f64; d];
                for i in 0..d {
                    for j in 0..d {
                        scratch[i] += matrix[i * d + j] * vector[j];
                    }
                }
                let norm = (scratch.iter().map(|x| x * x).sum::<f64>())
                    .sqrt()
                    .max(1e-12);
                for x in scratch.iter_mut() {
                    *x /= norm;
                }
                let eigenvalue = vector.iter().zip(&scratch).map(|(a, b)| a * b).sum::<f64>();
                let relative = ((eigenvalue - previous) / eigenvalue.abs().max(1e-12)).abs();
                previous = eigenvalue;
                vector = scratch;
                if relative < 1e-8 {
                    stable += 1;
                    if stable > 2 {
                        break;
                    }
                } else {
                    stable = 0;
                }
            }
            // the Rayleigh quotient: A v on the UN-normalised image, then v . (A v)
            let mut av = vec![0.0f64; d];
            for i in 0..d {
                let mut acc = 0.0f64;
                for j in 0..d {
                    acc += matrix[i * d + j] * vector[j];
                }
                av[i] = acc;
            }
            let eigenvalue = vector.iter().zip(&av).map(|(a, b)| a * b).sum::<f64>();
            for i in 0..d {
                for j in 0..d {
                    matrix[i * d + j] -= eigenvalue * vector[i] * vector[j];
                }
            }
            modes.push((eigenvalue, vector));
        }
        modes
    }

    // The Gram, with NO ridge baked in. It used to be `X^T X + 1000*I`, and that 1000 was a
    // second, hidden lambda: it floor-compressed the spectrum (every eigenvalue past the rank sat
    // at exactly 1000), so the log-spectrum the selection below reads was an artifact of the
    // constant rather than the data. lambda belongs in ONE place — the multiplier — and it is
    // applied in the read, not the accumulate.
    let mut drag = vec![0.0f64; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            for k in 0..n_train {
                drag[i * dim + j] += Xtr_z[k * dim + i] * Xtr_z[k * dim + j];
            }
        }
    }
    let t1 = Instant::now();
    // rank(X^T X) <= n_train, so there are at most n_train nonzero modes. Taking exactly that many
    // is not a truncation choice — it is the whole spectrum. The hard `k = 32` this replaces was
    // choosing the cutoff TWICE: once by truncating, then again by regularising, when in log
    // coordinates df(lambda) = sum_j sigma(ln s_j - ln lambda) shows lambda already IS the soft
    // cutoff sliding along the log-spectrum. One cutoff, and it is the multiplier.
    let k_req = n_train.min(dim);
    let mut modes = top_modes_dense(&drag, dim, k_req, 200);
    // RELATIVE tolerance, not absolute. X^T X is PSD, so a negative eigenvalue is proof of
    // roundoff, and the first run produced s_45 = -5.4e-3: the design is z-scored over n_train
    // rows, so centring costs one and the true rank is <= n_train - 1. `top_modes_dense` has no
    // stopping rule of its own, and an ABSOLUTE floor (the 1e-12 used elsewhere in this crate)
    // sits below the roundoff level of data at this scale, so junk directions get accepted as
    // modes. Worse, they then set ln(s_min) to garbage and blow the log-grid below out to 300
    // decades, which is what made the stationary point unfindable. Cut relative to s_1.
    let s1 = modes[0].0;
    let keep = modes
        .iter()
        .position(|(s, _)| *s <= s1 * 1e-10)
        .unwrap_or(modes.len());
    modes.truncate(keep.max(1));
    let k = modes.len();
    println!(
        "Gram eigenmodes: requested {k_req} (rank bound), kept {k} above the relative floor s_1*1e-10, in {:.1}s",
        t1.elapsed().as_secs_f64()
    );
    // REG-3: print the spectrum BEFORE the ridge. A row of near-identical eigenvalues is the
    // signature of the deflation bug fixed above; a real spectrum decays. drag = X^T X + lam*I
    // with lam=1000 and rank(X^T X) <= n_train=45, so the tail SHOULD sit at ~1000 exactly.
    let frob2: f64 = drag.iter().map(|x| x * x).sum();
    let cone: f64 = modes.iter().map(|(l, _)| l * l).sum::<f64>() / frob2.max(1e-12);
    // Reported in LOG coordinates, because that is the coordinate the selection actually lives in:
    // df(lambda) = sum_j sigma(ln s_j - ln lambda), so what matters is the SPREAD of ln s, not the
    // absolute scale. A narrow log-spread means lambda cannot separate the modes — every mode
    // switches on and off together and there is no interior optimum to find.
    let ln_hi = modes[0].0.max(1e-300).ln();
    let ln_lo = modes[k - 1].0.max(1e-300).ln();
    println!(
        "  spectrum: s_1 {:.4e}  s_{k} {:.4e}   ln-spread {:.2} nats ({:.2} decades)   cone_{k} {:.4}",
        modes[0].0,
        modes[k - 1].0,
        ln_hi - ln_lo,
        (ln_hi - ln_lo) / std::f64::consts::LN_10,
        cone
    );

    let mut Ptr = vec![0.0f64; n_train * k];
    let mut Pva = vec![0.0f64; n_val * k];
    for i in 0..n_train {
        for m in 0..k {
            let mut acc = 0.0f64;
            for j in 0..dim {
                acc += Xtr_z[i * dim + j] * modes[m].1[j];
            }
            Ptr[i * k + m] = acc;
        }
    }
    for i in 0..n_val {
        for m in 0..k {
            let mut acc = 0.0f64;
            for j in 0..dim {
                acc += Xva_z[i * dim + j] * modes[m].1[j];
            }
            Pva[i * k + m] = acc;
        }
    }

    println!("\nCONTROL prevalence constant: AUC 0.5000 (by construction)");
    let mut ytr = vec![0.0f32; n_train * 2];
    for i in 0..n_train {
        ytr[i * 2 + train_labels[i] as usize] = 1.0;
    }
    let p32: Vec<f32> = Ptr.iter().map(|&x| x as f32).collect();
    let v32: Vec<f32> = Pva.iter().map(|&x| x as f32).collect();

    // ── THE READ IS SELECTED BY FREE ENERGY, NOT BY VALIDATION AUC ──────────────────────────
    //
    // What this replaces: a sweep over lambda in {1,10,100,1000,10000} that printed five AUCs,
    // followed by a headline that refit at a HARDCODED lambda=100 — so the reported number
    // (0.6571) was not even the sweep's own best (0.7143 at lambda=1000). Both halves are wrong:
    // the ladder is an arbitrary decade decay (`AP-6 The Tuning Knob`), and picking a maximum over
    // it USING THE VALIDATION SET makes the reported number a max-of-N, not an estimate. With
    // n_val = 12 (35 positive/negative pairs, AUC quantised to 1/35 = 0.0286) that bias is larger
    // than every gap it was being used to rank.
    //
    // The corpus already has the criterion: `modelfold::train::evolve` (`Song/Evolve.lean`) scores a
    // candidate by the FREE ENERGY `F = bits(M) + bits(D|M)` — one integer in millibits, so
    // "smallest" and "most accurate" are two terms in one currency WITH NO WEIGHT TO TUNE
    // (`evolve.rs:11-14`). `Ledger::f()` is that sum; `stepOne` takes a proposal iff it strictly
    // lowers F; `fit_mono` proves the run is monotone non-increasing; `admits` gates on the static
    // cost alone and provably never reads either fitness term (`gate_ignores_fitness`), which is
    // why the lane count `k` is a GATE here and not a third term.
    //
    // Both terms are computed on TRAIN ONLY. The validation studies are not consulted until after
    // the read is fixed, so the number printed at the end is an estimate rather than a selected
    // maximum. That is the whole point of the change.
    //
    //   bits(D|M) — the training targets' code length under the fitted head: softmax the logits,
    //               charge -log2 p[true class] per study. This is the residual term.
    //   bits(M)   — the head's own code length. For a ridge the honest parameter count is the
    //               EFFECTIVE degrees of freedom df(lambda) = sum_j s_j/(s_j + lambda) over the
    //               eigenvalues s_j of the PROJECTED design's Gram P^T P, priced at the standard
    //               MDL rate of (1/2)log2(n) bits per effective parameter, per output class.
    //               Note it must be P^T P and NOT the drag printed above: that drag is
    //               X^T X + 1000*I, which already carries a lambda and would double-count it.
    //
    // As lambda rises, df falls (bits_m down) and the residual rises (bits_d up). F is their sum,
    // so its minimum is a genuine setpoint of the data, not a knob — and per `Allostasis.lean` the
    // maintenance that holds a system at such a setpoint is schedule-free (`maintain_accumulate_comm`),
    // bounded (`maintain_lt_threshold`: carried state is O(theta), not O(elapsed)) and idempotent.
    let mut pg = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..k {
            let mut acc = 0.0f64;
            for s in 0..n_train {
                acc += Ptr[s * k + i] * Ptr[s * k + j];
            }
            pg[i * k + j] = acc;
        }
    }
    let pspec: Vec<f64> = top_modes_dense(&pg, k, k, 200)
        .iter()
        .map(|(l, _)| l.max(0.0))
        .collect();

    let mdl_bit_price = 0.5 * (n_train as f64).log2();

    // THE INCUMBENT IS THE NULL MODEL — bits_m = 0 (no head to describe), bits_d = the training
    // labels' code length under the class prior alone. `stepOne` takes a proposal iff it STRICTLY
    // lowers F, so seeding the run with the null makes the question the right one: does any read
    // pay for itself? This is `no_free_accuracy` — a candidate improves only if its residual saving
    // strictly exceeds its model growth. Without this seed the loop would just report the least-bad
    // member of a ladder that might contain nothing worth having.
    let p1 = train_labels.iter().filter(|&&l| l == 1).count() as f64 / n_train as f64;
    let h_prior = -(p1 * p1.log2() + (1.0 - p1) * (1.0 - p1).log2());
    let f_null = ((h_prior * n_train as f64) * 1000.0).round() as i64;
    println!(
        "  INCUMBENT null model (predict the prior): bits_m 0  bits_d {f_null}  F {f_null} millibits  (prior p1={p1:.3}, H={h_prior:.4} bits)"
    );

    let mut best: Option<(f64, i64, i64, i64, f64, f64)> = None; // (lam, F, bits_m, bits_d, df, val_auc)
    println!(
        "  selection on TRAIN by free energy F = bits(M) + bits(D|M), millibits (lower wins):"
    );
    // The grid is UNIFORM IN ln(lambda) and its range is READ OFF THE SPECTRUM, not chosen.
    // Because df(lambda) = sum_j sigma(ln s_j - ln lambda), lambda is a soft threshold sliding
    // along the log-spectrum: below ln(s_min) every mode is on (df = k), above ln(s_max) every mode
    // is off (df = 0), and all of the action is in between. Sampling uniformly in ln over
    // [ln s_min - 3, ln s_max + 3] therefore covers the whole transition and nothing else — no
    // arbitrary decades, and no possibility of the optimum sitting off the edge of the ladder,
    // which is the defect that voided both the previous run and this file's sibling.
    let grid: Vec<f64> = (0..=48)
        .map(|i| {
            let t = (ln_lo - 3.0) + (ln_hi + 3.0 - (ln_lo - 3.0)) * (i as f64 / 48.0);
            t.exp()
        })
        .collect();
    let mut prev_f = i64::MAX;
    let mut turned = false;
    for lam in grid {
        let mut ft = FoldTrainer::new(k, 2, lam, true);
        ft.fold(&p32, &ytr, n_train);
        let w = ft.solve(None);

        // bits(D|M) on TRAIN
        let tr_logits = w.predict(&p32, n_train);
        let mut bits_d = 0.0f64;
        for (i, row) in tr_logits.chunks_exact(2).enumerate() {
            let (a, b) = (row[0] as f64, row[1] as f64);
            let m = a.max(b);
            let z = (a - m).exp() + (b - m).exp();
            let lp = (if train_labels[i] == 1 { b } else { a }) - m - z.ln();
            bits_d += -lp / std::f64::consts::LN_2;
        }

        // bits(M) from the effective degrees of freedom
        let df: f64 = pspec.iter().map(|s| s / (s + lam)).sum();
        let bits_m = df * 2.0 * mdl_bit_price;

        let (bm, bd) = (
            (bits_m * 1000.0).round() as i64,
            (bits_d * 1000.0).round() as i64,
        );
        let f = bm + bd;

        // reported for transparency only — NOT used to select
        let logits = w.predict(&v32, n_val);
        let scores: Vec<f64> = logits.chunks_exact(2).map(|row| row[1] as f64).collect();
        let va = auc(&scores, &validation_labels);

        // Print only the turning point and the endpoints — 49 rows of a smooth curve is noise.
        if f > prev_f && !turned {
            turned = true;
            println!(
                "    ln(lam)={:>7.2}  df {df:>6.2}  bits_m {bm:>9}  bits_d {bd:>9}  F {f:>10}   <- F TURNS UP here (interior stationary point)",
                lam.ln()
            );
        }
        prev_f = f;
        // `stepOne`: take the proposal iff it STRICTLY lowers the free energy.
        if best.map_or(true, |(_, bf, _, _, _, _)| f < bf) {
            best = Some((lam, f, bm, bd, df, va));
        }
    }
    if !turned {
        println!(
            "    F never turns up across the whole log-spectrum: no interior stationary point."
        );
    }

    let (lam_sel, f_sel, bm_sel, bd_sel, df_sel, auc_sel) = best.expect("at least one candidate");
    println!(
        "\nbest candidate: ln(lam)={:.2}  df {df_sel:.2}  F {f_sel} = {bm_sel} + {bd_sel} millibits",
        lam_sel.ln()
    );
    if f_sel < f_null {
        println!(
            "ACCEPTED: F {f_sel} < null {f_null} — the read pays for itself by {} millibits",
            f_null - f_sel
        );
        println!(
            "val AUC at the selected read: {auc_sel:.4}  vs MRNet 0.965   (total {:.1}s)",
            started.elapsed().as_secs_f64()
        );
    } else {
        // VERF-6: a located boundary, reported naked. This is the result, not a failure to tune.
        println!(
            "REJECTED: F {f_sel} >= null {f_null} — no candidate pays for itself (short by {} millibits).",
            f_sel - f_null
        );
        println!(
            "  The read is not licensed by the data at n_train={n_train}, k={k}: the head's own"
        );
        println!(
            "  description costs more than the residual it saves. Reporting its val AUC would be"
        );
        println!("  reporting the AUC of a model the free energy says should not exist.");
        println!("  (total {:.1}s)", started.elapsed().as_secs_f64());
    }
    let pairs = validation_labels.iter().filter(|&&l| l == 1).count()
        * validation_labels.iter().filter(|&&l| l == 0).count();
    println!(
        "  n_val={n_val} => {pairs} pos/neg pairs, AUC quantised to {:.4}; selection never touched val, so this is an estimate, not a max-of-N",
        1.0 / pairs as f64
    );
}
