//! foldlm — countlm's `(B,U)` ledger + the PROVEN recurrent fast-weight carry (`AttentionSpinor`),
//! trained BY THE FOLD: no gradients anywhere. Fit time is part of correctness (countlm-class
//! seconds), reported next to bits/char. This is countlm with SOFT keys and a FLAT state instead of
//! a growing table.
//!
//!   feature φ(ctx@s) = [ suffix one-hots (last K chars, the exact-count face)
//!                        | carry read a_s (H·V soft next-char dists — the recurrence, flat state)
//!                        | log a_s (soft counts, linearized to add with the suffix counts) ]
//!   readout   = ridge `W = (ΦᵀΦ + λ)⁻¹ Φᵀ·onehot(next)`   (foldtrain solve_spd)
//!   read      = softmax(τ·f(Wᵀφ) + β·lnP)                   (+B unigram arm, KFormReadout)
//!   ternary   = gptq collapse of W on the trainer's OWN drag ΦᵀΦ (train_quant.rs pattern)
//! The carry `S ↦ γ·S + φ(k)⊗onehot(next)` is `attn_scan_is_fold` — one order-free causal pass.
//!
//!   cargo run --release -p modelfold --example foldlm
//! Env: FL_K (suffix chars, 8), FL_DK (carry key dim, 48), FL_DE (char emb, 24), FL_SEED, NS_DATA.

use modelfold::arch::foldlm::core::{
    calibrate, feat_row, nll, scores, solve, transpose, Carry, FoldLmArt, Ledger, Read,
};
use modelfold::quant::gptq::{gptq_ternary, gptq_ternary_absmean, round_ternary};
use modelfold::CountLM;
use std::time::Instant;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn get_data() -> (Vec<usize>, usize, Vec<u8>, Vec<u8>) {
    let path = std::env::var("NS_DATA")
        .unwrap_or_else(|_| "/home/socol/models/data/tinyshakespeare.txt".into());
    let text = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut seen = [false; 256];
    for &b in &text {
        seen[b as usize] = true;
    }
    let chars: Vec<u8> = (0..256).filter(|&i| seen[i]).map(|i| i as u8).collect();
    let mut stoi = [0usize; 256];
    for (i, &ch) in chars.iter().enumerate() {
        stoi[ch as usize] = i;
    }
    let ids: Vec<usize> = text.iter().map(|&b| stoi[b as usize]).collect();
    let split = ids.len() * 9 / 10;
    (ids, split, chars, text)
}

/// The recurrence probe (ridge_filtration-style): a random stream with planted needles — a KEY
/// appears with its VALUE right after; the SAME key recurs `gap` chars later; predict the VALUE. A
/// finite-order count table (order-8) misses any recurrence whose gap exceeds its order; the
/// flat-state carry retrieves it (`attn_scan_is_fold` — the binding survives at any depth). Returns
/// (carry top-1, count-order-8 top-1) over the probed recurrences.
fn recurrence_probe(carry: &Carry, v: usize, gap: usize) -> (f64, f64) {
    let mut rng = modelfold::arch::foldlm::core::_probe_rng(0x511 * gap as u64 + 7);
    let n = 8; // in-context needles (linear attention retrieves softly; few distractors)
    let kl = 4; // distinctive 4-char keys
    let mut ids: Vec<usize> = Vec::new();
    let mut probes: Vec<(usize, usize)> = Vec::new();
    for _ in 0..n {
        for _ in 0..gap {
            ids.push(rng(v));
        }
        let key: Vec<usize> = (0..kl).map(|_| rng(v)).collect();
        let val = rng(v);
        ids.extend_from_slice(&key);
        ids.push(val); // first binding: (context ending at the key) → val
        for _ in 0..gap {
            ids.push(rng(v));
        }
        ids.extend_from_slice(&key);
        probes.push((ids.len() - 1, val)); // read at the last key char, expect val
        ids.push(val);
    }
    let hv = carry.read_dim();
    let h = hv / v;
    let want: std::collections::HashMap<usize, usize> = probes.iter().copied().collect();
    let mut hits_c = 0usize;
    carry.scan(&ids, |s, read| {
        if let Some(&val) = want.get(&s) {
            let mut agg = vec![0f32; v];
            for hh in 0..h {
                for o in 0..v {
                    agg[o] += read[hh * v + o];
                }
            }
            if (0..v).max_by(|&a, &b| agg[a].total_cmp(&agg[b])).unwrap() == val {
                hits_c += 1;
            }
        }
    });
    // for the count table to have ANY chance we bind key→val in its context (the first occurrence);
    // but the gap-`gap` recurrence pushes the earlier binding out of its order-8 window, so it can
    // only fall back to shorter-context statistics — 0 signal for gap ≥ 8.
    let bytes: Vec<u8> = ids.iter().map(|&i| i as u8).collect();
    let mut clm = CountLM::new(8);
    clm.fold(&bytes);
    let rdr = clm.reader();
    let mut hits_t = 0usize;
    for &(p, val) in &probes {
        let ctx = &bytes[p.saturating_sub(8)..=p];
        if rdr.argmax(ctx) as usize == val {
            hits_t += 1;
        }
    }
    (
        hits_c as f64 / probes.len() as f64,
        hits_t as f64 / probes.len() as f64,
    )
}

#[allow(clippy::too_many_lines)]
fn main() {
    let (ids, split, chars, text) = get_data();
    let v = chars.len();
    let k = env_usize("FL_K", 8);
    let de = env_usize("FL_DE", 24);
    let dk = env_usize("FL_DK", 128);
    let seed = env_usize("FL_SEED", 0x5eed_f01d) as u64;
    // heads: γ = 0 (induction/bigram), 0.9 (~10 chars), 0.99 (~100 chars) — soft multi-order
    let gammas = vec![0.0f32, 0.9, 0.99];
    let carry = Carry::new(v, de, dk, gammas.clone(), 0.6, 1.6, seed);
    let hv = carry.read_dim();
    let has_kn = env_usize("FL_KN", 1) != 0; // stand on countlm's read (the count face) as a feature
    let d = modelfold::arch::foldlm::core::feat_dim(k, v, hv, has_kn);
    let koff = usize::from(has_kn) * v;
    println!(
        "foldlm: vocab {v} | {}K={k} suffix ({}) + carry H={} dk={dk} de={de} read {hv}×2 = d {d} | recurrent, no gradients",
        if has_kn { "KN(V) + " } else { "" },
        k * v,
        gammas.len()
    );

    let sel0 = split * 98 / 100; // held-in dial-selection slice = last 2% of train
                                 // countlm row (the exact face) on the identical split — and its read AS a feature (the KN block).
                                 // The KN feature must be OUT-OF-FOLD for the ridge's training positions, or the ridge is fit to
                                 // a leak-perfect KN and miscalibrates on val. Cross-fit: two half-count models score each other's
                                 // half; the full model (train counts) scores sel/val (which it never counted). `clm` (full) is the
                                 // served KN source and the reported countlm row.
                                 // HONEST BASELINE (Lucas, 2026-07-20): countlm's ONLY compute knob is order, and it is nearly
                                 // free — order-8 OVERFITS this corpus (rare high-order n-grams memorized), so comparing foldlm
                                 // to order-8 flatters foldlm. Sweep 1..=8 and report countlm's OWN best (order-6 ≈ 2.1978 here),
                                 // not a cherry-picked weak order. Re-folding identical data is a NO-OP (KN reads ratios), so
                                 // "more compute" for a count table means higher order, full stop.
    let (mut best_order, mut clm_bits, mut clm_fit) = (8usize, f64::INFINITY, 0.0);
    for order in 1..=8 {
        let t_c = Instant::now();
        let mut c = CountLM::new(order);
        c.fold(&text[..split]);
        let b = c.reader().bits_per_byte(&text[split..]);
        let dt = t_c.elapsed().as_secs_f64();
        println!("  countlm order {order}: {b:.4} bits/char | fit {dt:.2}s");
        if b < clm_bits {
            (best_order, clm_bits, clm_fit) = (order, b, dt);
        }
    }
    println!("  → countlm BEST = order {best_order} @ {clm_bits:.4} bits/char ({clm_fit:.2}s) — the honest baseline");
    // the served KN feature stays order-8 (the design choice for the feature block); the BASELINE row is best_order.
    let mut clm = CountLM::new(8);
    clm.fold(&text[..split]);
    let kn_all: Vec<f32> = if has_kn {
        // fully out-of-fold KN: two halves of the ridge-fit region [0, sel0) score each other; their
        // merge (train-only counts, excludes sel AND val) scores sel/val. No position is ever scored
        // by a model that counted it — the ridge and its dials are calibrated on clean features.
        let mid = sel0 / 2;
        let (mut ca, mut cb) = (CountLM::new(8), CountLM::new(8));
        ca.fold(&text[..mid]); // counts [0, mid) — scores [mid, sel0)
        cb.fold(&text[mid..sel0]); // counts [mid, sel0) — scores [0, mid)
        let mut ct = CountLM::new(8);
        ct.merge(&ca);
        ct.merge(&cb); // train-only counts [0, sel0) — scores sel (excludes sel)
                       // val [split, len) uses the FULL clm (= served countlm.bin, excludes val → clean, max counts);
                       // sel [sel0, split) uses ct (excludes sel); train halves score each other.
        let mut kn = modelfold::arch::foldlm::core::kn_matrix(&clm, &ids, &chars, v);
        let ct_kn = modelfold::arch::foldlm::core::kn_matrix(&ct, &ids, &chars, v);
        let first = modelfold::arch::foldlm::core::kn_matrix(&cb, &ids, &chars, v);
        let second = modelfold::arch::foldlm::core::kn_matrix(&ca, &ids, &chars, v);
        kn[..mid * v].copy_from_slice(&first[..mid * v]);
        kn[mid * v..sel0 * v].copy_from_slice(&second[mid * v..sel0 * v]);
        kn[sel0 * v..split * v].copy_from_slice(&ct_kn[sel0 * v..split * v]);
        kn
    } else {
        Vec::new()
    };

    // unigram log-prior of the train split (the +B arm)
    let mut counts = vec![1f64; v];
    for &id in &ids[k..sel0] {
        counts[id] += 1.0;
    }
    let total: f64 = counts.iter().sum();
    let lnp: Vec<f32> = counts.iter().map(|&c| (c / total).ln() as f32).collect();

    // ── THE FOLD: ONE continuous causal pass (the carry is unbroken across train→val) ──
    let t_fit = Instant::now();
    let bsz = 8192usize;
    let mut led_a = Ledger::new(d, v);
    let mut led_b = Ledger::new(d, v);
    let (mut gu, mut gb) = (vec![0f32; d * d], vec![0f32; d * v]);
    let mut batch = vec![0f32; bsz * d];
    let mut btg = vec![0usize; bsz];
    let mut bn = 0usize;
    let mut which_a = true;
    let (mut phi_sel, mut tg_sel) = (Vec::<f32>::new(), Vec::<usize>::new());
    let (mut phi_val, mut tg_val) = (Vec::<f32>::new(), Vec::<usize>::new());
    let last = ids.len() - 1;
    let mut row = vec![0f32; d];
    carry.scan(&ids, |s, read| {
        if s < k || s >= last {
            return;
        }
        if has_kn {
            row[..v].copy_from_slice(&kn_all[s * v..(s + 1) * v]);
        }
        feat_row(&ids, s, k, v, read, &mut row[koff..]);
        let tgt = ids[s + 1];
        if s < sel0 {
            batch[bn * d..(bn + 1) * d].copy_from_slice(&row);
            btg[bn] = tgt;
            bn += 1;
            if bn == bsz {
                let shard = if which_a { &mut led_a } else { &mut led_b };
                shard.fold_batch(&batch, &btg, bn, d, v, &mut gu, &mut gb);
                which_a = !which_a;
                bn = 0;
            }
        } else if s < split {
            phi_sel.extend_from_slice(&row);
            tg_sel.push(tgt);
        } else {
            phi_val.extend_from_slice(&row);
            tg_val.push(tgt);
        }
    });
    if bn > 0 {
        let shard = if which_a { &mut led_a } else { &mut led_b };
        shard.fold_batch(&batch[..bn * d], &btg[..bn], bn, d, v, &mut gu, &mut gb);
    }
    let mut led = Ledger::new(d, v);
    led.merge(&led_a);
    led.merge(&led_b);
    let accum_s = t_fit.elapsed().as_secs_f64();

    // merge/unfold exactness (TrainingCollapse §2)
    let mut ba = Ledger::new(d, v);
    ba.merge(&led_b);
    ba.merge(&led_a);
    let merge_dev = (ba.signature() - led.signature()).abs() / led.signature().abs().max(1.0);
    let mut wa = Ledger::new(d, v);
    wa.merge(&led);
    wa.unfold(&led_b);
    let unfold_dev = (wa.signature() - led_a.signature()).abs() / led_a.signature().abs().max(1.0);
    println!(
        "  ledger: {} rows folded in {accum_s:.1}s | order-free merge dev {merge_dev:.1e} | exact unfold dev {unfold_dev:.1e}",
        led.n
    );
    let (nsel, nval) = (tg_sel.len(), tg_val.len());

    // ── λ sweep (held-in) + the solve ──
    let mut best: Option<(f64, f64, Vec<f64>, Read)> = None;
    for lam in [1.0f64, 8.0, 64.0] {
        let t = Instant::now();
        let w = solve(&led, d, v, lam);
        let wt = transpose(&w, d, v);
        let sc = scores(&phi_sel, &wt, nsel, v, d);
        let (read_d, bits) = calibrate(&sc, &lnp, &tg_sel, nsel, v);
        println!(
            "  λ {lam:<5} : held-in {bits:.4} bits/char ({read_d:?}) | solve {:.1}s",
            t.elapsed().as_secs_f64()
        );
        if best.as_ref().map_or(true, |b| bits < b.1) {
            best = Some((lam, bits, w, read_d));
        }
    }
    let (lam, _, w, read_fp) = best.unwrap();
    let wt = transpose(&w, d, v);
    let fit_s = t_fit.elapsed().as_secs_f64();
    let fp_bits = nll(
        &scores(&phi_val, &wt, nval, v, d),
        &lnp,
        &tg_val,
        nval,
        v,
        read_fp,
    ) / std::f64::consts::LN_2;

    // ablations: suffix-only (first K·V cols) and carry-only (the 2·H·V read cols) — submatrices of
    // the SAME ledger, zero extra passes.
    let sub_bits = |cols: std::ops::Range<usize>| -> f64 {
        let dc = cols.len();
        let mut us = vec![0f64; dc * dc];
        for (ii, i) in cols.clone().enumerate() {
            for (jj, j) in cols.clone().enumerate() {
                us[ii * dc + jj] = led.u[i * d + j];
            }
        }
        let mut bs = vec![0f64; dc * v];
        for (ii, i) in cols.clone().enumerate() {
            bs[ii * v..(ii + 1) * v].copy_from_slice(&led.b[i * v..(i + 1) * v]);
        }
        let sled = Ledger {
            u: us,
            b: bs,
            n: led.n,
        };
        let take = |phi: &[f32], m: usize| {
            let mut sub = vec![0f32; m * dc];
            for r in 0..m {
                for (jj, j) in cols.clone().enumerate() {
                    sub[r * dc + jj] = phi[r * d + j];
                }
            }
            sub
        };
        let (ss, sv) = (take(&phi_sel, nsel), take(&phi_val, nval));
        let mut bv = f64::INFINITY;
        for lam_s in [1.0f64, 8.0, 64.0] {
            let ws = transpose(&solve(&sled, dc, v, lam_s), dc, v);
            let (rd, _) = calibrate(&scores(&ss, &ws, nsel, v, dc), &lnp, &tg_sel, nsel, v);
            bv = bv.min(
                nll(&scores(&sv, &ws, nval, v, dc), &lnp, &tg_val, nval, v, rd)
                    / std::f64::consts::LN_2,
            );
        }
        bv
    };
    let kn_bits = if has_kn { sub_bits(0..v) } else { f64::NAN };
    let suffix_bits = sub_bits(koff..koff + k * v);
    let carry_only_bits = sub_bits(koff + k * v..koff + k * v + 2 * hv);

    // ── ternary collapse (Gram = the trainer's own drag) ──
    let t_q = Instant::now();
    let q_mean = gptq_ternary_absmean(&wt, v, d, &led.u, 32);
    let q_max = gptq_ternary(&wt, v, d, &led.u, 1, 32);
    let q_naive = round_ternary(&wt, v, d, 1, 32);
    let quant_s = t_q.elapsed().as_secs_f64();
    let mut tern = Vec::new();
    let mut read_mean = read_fp;
    for (name, q) in [
        ("tern-absmean-gptq", &q_mean),
        ("tern-absmax-gptq ", &q_max),
        ("tern-naive       ", &q_naive),
    ] {
        let (rd, _) = calibrate(&scores(&phi_sel, &q.wq, nsel, v, d), &lnp, &tg_sel, nsel, v);
        if name.trim() == "tern-absmean-gptq" {
            read_mean = rd;
        }
        let bits = nll(
            &scores(&phi_val, &q.wq, nval, v, d),
            &lnp,
            &tg_val,
            nval,
            v,
            rd,
        ) / std::f64::consts::LN_2;
        tern.push((name, bits));
    }
    let (nneg, nzero, npos) =
        q_mean
            .codes
            .iter()
            .fold((0usize, 0usize, 0usize), |(a, b, c), &t| match t {
                -1 => (a + 1, b, c),
                0 => (a, b + 1, c),
                _ => (a, b, c + 1),
            });
    let ncodes = q_mean.codes.len() as f64;

    // ── THE CROSS-ENTROPY READOUT (KFormReadout: the LM head is a density estimator — softmax over a
    // log-prior + a correction, MLE, not squared-error regression). The KN log-prob is the log-prior
    // OFFSET (fixed weight-1 pass-through — countlm), and the carry/suffix ridge scores are the
    // correction, mixed by cross-entropy-calibrated block gains (a·KN + b·carry + c·suffix). This is
    // the RidgeFold anchor at W₀=count-read (NOT fit_logistic's anchor-at-0, which over log-prob
    // features underfits to uniform or overfits to garbage — measured 34 b/c). At (a,b,c)=(1,0,0) the
    // readout IS countlm, so it stands on the count face and can only improve if carry/suffix add.
    let ce_readout = if has_kn {
        let t = Instant::now();
        // ridge scores of the carry-only and suffix-only blocks (the corrections)
        let block_score = |cols: std::ops::Range<usize>| -> (Vec<f32>, Vec<f32>) {
            let dc = cols.len();
            let mut us = vec![0f64; dc * dc];
            for (ii, i) in cols.clone().enumerate() {
                for (jj, j) in cols.clone().enumerate() {
                    us[ii * dc + jj] = led.u[i * d + j];
                }
            }
            let mut bs = vec![0f64; dc * v];
            for (ii, i) in cols.clone().enumerate() {
                bs[ii * v..(ii + 1) * v].copy_from_slice(&led.b[i * v..(i + 1) * v]);
            }
            let sled = Ledger {
                u: us,
                b: bs,
                n: led.n,
            };
            let ws = transpose(&solve(&sled, dc, v, 8.0), dc, v);
            let take = |phi: &[f32], m: usize| {
                let mut sub = vec![0f32; m * dc];
                for r in 0..m {
                    for (jj, j) in cols.clone().enumerate() {
                        sub[r * dc + jj] = phi[r * d + j];
                    }
                }
                sub
            };
            (
                scores(&take(&phi_sel, nsel), &ws, nsel, v, dc),
                scores(&take(&phi_val, nval), &ws, nval, v, dc),
            )
        };
        let (car_s, car_v) = block_score(koff + k * v..koff + k * v + 2 * hv);
        let (suf_s, suf_v) = block_score(koff..koff + k * v);
        // KN log-prob offset (first V cols)
        let kn_s: Vec<f32> = (0..nsel)
            .flat_map(|r| phi_sel[r * d..r * d + v].to_vec())
            .collect();
        let kn_v: Vec<f32> = (0..nval)
            .flat_map(|r| phi_val[r * d..r * d + v].to_vec())
            .collect();
        let ce = |kn: &[f32],
                  car: &[f32],
                  suf: &[f32],
                  tg: &[usize],
                  m: usize,
                  a: f32,
                  b: f32,
                  c: f32|
         -> f64 {
            let mut acc = 0f64;
            for r in 0..m {
                let (o, mut mx) = (r * v, f64::NEG_INFINITY);
                let mut lg = [0f64; 128];
                for x in 0..v {
                    let l = f64::from(a * kn[o + x] + b * car[o + x] + c * suf[o + x]);
                    lg[x] = l;
                    mx = mx.max(l);
                }
                let z: f64 = lg[..v].iter().map(|&l| (l - mx).exp()).sum();
                acc -= ((lg[tg[r]] - mx).exp() / z).max(1e-12).ln();
            }
            acc / m as f64 / std::f64::consts::LN_2
        };
        // calibrate (a,b,c) on the held-in slice, report on val
        let mut best = (1.0f32, 0.0f32, 0.0f32, f64::INFINITY);
        for &a in &[0.7f32, 0.85, 1.0, 1.15, 1.3] {
            for &b in &[0.0f32, 0.1, 0.25, 0.5] {
                for &c in &[0.0f32, 0.1, 0.25, 0.5] {
                    let bits = ce(&kn_s, &car_s, &suf_s, &tg_sel, nsel, a, b, c);
                    if bits < best.3 {
                        best = (a, b, c, bits);
                    }
                }
            }
        }
        let (a, b, c, _) = best;
        let val_bits = ce(&kn_v, &car_v, &suf_v, &tg_val, nval, a, b, c);
        let kn_only = ce(&kn_v, &car_v, &suf_v, &tg_val, nval, 1.0, 0.0, 0.0);
        Some((val_bits, kn_only, a, b, c, t.elapsed().as_secs_f64()))
    } else {
        None
    };

    // ── recurrence probe: flat-state retrieval the count table can't do ──
    let (c16, t16) = recurrence_probe(&carry, v, 16);
    let (c64, t64) = recurrence_probe(&carry, v, 64);

    // ── export ──
    let dir = "/home/socol/models/sanguine-nullseed-foldlm";
    std::fs::create_dir_all(dir).unwrap();
    let art = FoldLmArt {
        v,
        k,
        de,
        dk,
        gammas: gammas.clone(),
        rho: 0.6,
        t_emb: 1.6,
        has_kn,
        group: 32,
        seed,
        read: read_mean,
        chars: chars.clone(),
        lnp: lnp.clone(),
        scales: q_mean.scale.clone(),
        codes: q_mean.codes.clone(),
    };
    art.save(&format!("{dir}/model.flm")).unwrap();
    led.save(d, v, &format!("{dir}/ledger.bin")).unwrap();
    if has_kn {
        clm.save(&format!("{dir}/countlm.bin")).unwrap(); // the KN feature source, for serving
    }
    let fsz = std::fs::metadata(format!("{dir}/model.flm"))
        .map(|m| m.len())
        .unwrap_or(0);
    println!("  exported {dir}/model.flm ({fsz} bytes — carry is a SEED, regrown at load) + ledger.bin{}", if has_kn { " + countlm.bin" } else { "" });

    println!("\n=== foldlm (countlm ledger + AttentionSpinor carry, trained BY THE FOLD) ===");
    println!("  countlm BEST-order (exact face): {clm_bits:.4} bits/char | fit {clm_fit:.2}s  (order {best_order}, swept)");
    if has_kn {
        println!("  foldlm-KN-ridge (sq-err)       : {kn_bits:.4} bits/char (ridge over countlm's read — DEGRADES it)");
        if let Some((vb, kn_only, a, b, c, ct)) = ce_readout {
            println!("  foldlm-CE  KN-offset only      : {kn_only:.4} bits/char (a,b,c=1,0,0 → IS countlm)");
            println!("  foldlm-CE  +carry +suffix      : {vb:.4} bits/char (cross-ent calib a={a} b={b} c={c}, {ct:.1}s) ← RIGHT readout");
        }
    }
    println!("  foldlm-suffix  (marginal 1hot) : {suffix_bits:.4} bits/char");
    println!("  foldlm-carry   (recurrent face): {carry_only_bits:.4} bits/char");
    println!("  foldlm-fp      (solve, d={d})  : {fp_bits:.4} bits/char | fit {fit_s:.1}s (accumulate {accum_s:.1}s)");
    for (name, bits) in &tern {
        println!("  foldlm-{name}      : {bits:.4} bits/char | collapse {quant_s:.1}s");
    }
    println!(
        "  trit distribution (absmean)    : -1 {:.1}% | 0 {:.1}% | +1 {:.1}% | λ={lam} read {read_mean:?}",
        100.0 * nneg as f64 / ncodes,
        100.0 * nzero as f64 / ncodes,
        100.0 * npos as f64 / ncodes
    );
    println!("\n=== recurrence probe (flat-state retrieval vs a growing count table) ===");
    println!(
        "  gap 16 : carry top-1 {:.0}% | count order-8 top-1 {:.0}%",
        100.0 * c16,
        100.0 * t16
    );
    println!(
        "  gap 64 : carry top-1 {:.0}% | count order-8 top-1 {:.0}% (chance {:.1}%)",
        100.0 * c64,
        100.0 * t64,
        100.0 / v as f64
    );
}
