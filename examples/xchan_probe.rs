//! **Does cross-channel information close the gap?** — one question, one measurement.
//!
//! The suite measured a deficit against the published band that tracks channel count at `r = 0.86`:
//! 0.8% on 7-channel ETT, 33.9% on 862-channel Traffic. Both castfold heads are channel-independent,
//! and iTransformer's contribution is modelling correlations across variates, so the hypothesis is
//! that the deficit is **channel-independence, not the closed form**.
//!
//! The full benchmark sweeps anchors, periods, normalizations, backoff depths and ridge paths, which
//! is the right thing for a reported number and the wrong thing for testing one hypothesis — it takes
//! hours and confounds the answer with selection. This probe fixes every other knob and varies only
//! the cross-channel factor count `k`, on the test split, for both heads.
//!
//! It is therefore **not** a reportable benchmark row: nothing here is selected on validation, and
//! reading the test split at several `k` is exactly the selection-on-test the suite avoids. It is a
//! diagnostic, and the number it produces decides whether the fix is worth building properly.
//!
//! Run with `cargo run --release --example xchan_probe -- [dataset ...]`.

use modelfold::cast::direct::{Anchor, Config, DirectFold};
use modelfold::cast::linear::{factors, LinearFold};
use modelfold::cast::ltsf::{window_count, Scaler, Spec};
use rayon::prelude::*;

/// Horizon probed. 96 is the shortest published horizon and the cheapest to measure.
const H: usize = 96;
/// Factor counts compared.
const KS: &[usize] = &[0, 1, 4, 8];
/// Cap on scored origins — this is a diagnostic, not a reported row.
const MAX_ORIGINS: usize = 400;

fn mse_of(
    preds: impl Fn(&[f64], usize, &mut [f64]) + Sync,
    cols: &[Vec<f64>],
    os: &[usize],
) -> f64 {
    let (s, n) = os
        .par_iter()
        .map(|&o| {
            let mut out = vec![0.0; H];
            let (mut s, mut n) = (0.0f64, 0usize);
            for c in cols {
                preds(c, o, &mut out);
                for (step, &p) in out.iter().enumerate() {
                    let d = p - c[o + step];
                    s += d * d;
                    n += 1;
                }
            }
            (s, n)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    s / n.max(1) as f64
}

fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    let args: Vec<String> = std::env::args().skip(1).collect();
    let names: Vec<String> = if args.is_empty() {
        [
            "ETTh1",
            "Weather",
            "Electricity",
            "Solar",
            "Traffic",
            "PEMS08",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect()
    } else {
        args
    };

    println!("# Cross-channel probe — horizon {H}, everything else fixed.");
    println!("# k = number of cross-channel factors (0 = the channel-independent model).");
    println!("# DIAGNOSTIC ONLY: read on the test split at every k, so not a reportable row.\n");
    println!("| dataset | channels | head | k=0 | k=1 | k=4 | k=8 | best change |");
    println!("|---|---|---|---|---|---|---|---|");

    for name in &names {
        let Some(spec) = Spec::find(name) else {
            continue;
        };
        let Ok(raw) = spec.load(&dir) else {
            println!("| {name} | — | — | — | — | — | — | file missing |");
            continue;
        };
        let (rows, chans) = (raw[0].len(), raw.len());
        let b = spec.borders(rows);
        let cols = Scaler::fit(&raw, b[0].1).apply(&raw);
        drop(raw);
        let l = spec.seq_len;
        let glob = factors(&cols, *KS.iter().max().unwrap());

        let ntest = window_count(b[2].1 - b[2].0, l, H);
        if ntest == 0 {
            continue;
        }
        let step = ntest.div_ceil(MAX_ORIGINS).max(1);
        let os: Vec<usize> = (0..ntest).step_by(step).map(|i| b[2].0 + i + l).collect();
        // one fold stride, chosen so the probe is quick and identical across k
        let ntrain = window_count(b[0].1 - b[0].0, l, H);
        let fst = (ntrain * chans).div_ceil(200_000).max(1);

        // ---- linear head. The ridge is swept **per k**: `d` grows from 97 to 865 across the
        //      grid, so holding λ fixed would compare a well-regularized k=0 against an
        //      under-regularized k=8 and answer a question nobody asked.
        let mut lin = Vec::new();
        let mut lam_at = Vec::new();
        for &k in KS {
            let mut m = LinearFold::new(l, H, Anchor::Mean, 24, false, k);
            m.fold(&cols, &glob, b[0].0, b[0].1, fst);
            let (mut best, mut bl) = (f64::INFINITY, 0.0);
            for &lam in &[1e-2f64, 1.0, 1e2, 1e3, 1e4, 1e5, 1e6] {
                let r = m.solve(lam);
                let e = mse_of(|c, o, out| r.predict(c, &glob, o, out), &cols, &os);
                if e < best {
                    best = e;
                    bl = lam;
                }
            }
            lin.push(best);
            lam_at.push(bl);
        }
        let lbest = lin.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "| {name} | {chans} | linear (best λ) | {:.4} | {:.4} | {:.4} | {:.4} | **{:+.1}%** |",
            lin[0],
            lin[1],
            lin[2],
            lin[3],
            (lbest - lin[0]) / lin[0] * 100.0
        );
        println!(
            "| {name} | {chans} | _λ selected_ | _{:e}_ | _{:e}_ | _{:e}_ | _{:e}_ | |",
            lam_at[0], lam_at[1], lam_at[2], lam_at[3]
        );

        // ---- per-channel maps. The shared head fits ONE 96->96 map for all C channels; on a
        //      321-consumer panel that map must serve 321 different load shapes at once. iTransformer
        //      and PatchTST both carry per-variate structure. Because XᵀX accumulates per channel
        //      independently and the solve is one Cholesky, "one map per channel" costs the same
        //      total arithmetic as one shared map — it is a different partition of the same fold.
        let per: f64 = {
            let (num, den) = cols
                .par_iter()
                .map(|c| {
                    let one = std::slice::from_ref(c);
                    let mut m = LinearFold::new(l, H, Anchor::Mean, 24, false, 0);
                    m.fold(one, &[], b[0].0, b[0].1, fst);
                    let (mut best, mut bn) = (f64::INFINITY, 0usize);
                    for &lam in &[1e-2f64, 1.0, 1e2, 1e3, 1e4, 1e5] {
                        let r = m.solve(lam);
                        let mut out = vec![0.0; H];
                        let (mut s, mut n) = (0.0f64, 0usize);
                        for &o in &os {
                            r.predict(c, &[], o, &mut out);
                            for (step, &pv) in out.iter().enumerate() {
                                let d = pv - c[o + step];
                                s += d * d;
                                n += 1;
                            }
                        }
                        if s / n as f64 <= best {
                            best = s / n as f64;
                            bn = n;
                        }
                    }
                    (best * bn as f64, bn)
                })
                .reduce(|| (0.0, 0), |a, bb| (a.0 + bb.0, a.1 + bb.1));
            num / den as f64
        };
        println!(
            "| {name} | {chans} | **per-channel maps** | {:.4} | — | — | — | **{:+.1}%** |",
            per,
            (per - lin[0]) / lin[0] * 100.0
        );

        // ---- count head: the factor is one token, so only on/off
        let period = spec.periods[0];
        let mut cnt = Vec::new();
        for on in [false, true] {
            let cfg = Config {
                anchor: Anchor::Seasonal,
                lookback: l,
                horizon: H,
                period,
                depth: 4,
                alpha: 16.0,
                levels: 16,
                scale: false,
                global: on,
            };
            let mut cfg = cfg;
            while cfg.depth > 1 && modelfold::cast::direct::keyspace(&cfg) > 4_000_000 {
                cfg.depth -= 1;
            }
            let gr = if on {
                glob.first().map(Vec::as_slice)
            } else {
                None
            };
            let mut m = DirectFold::new(&cols, b[0], cfg);
            m.fold(&cols, gr, b[0].0, b[0].1, fst);
            // sweep the shrinkage too, for the same reason the ridge is swept
            let mut best = f64::INFINITY;
            for d in 1..=cfg.depth {
                for &a in &[4.0f64, 16.0, 64.0, 256.0, 1024.0] {
                    let r = m.read(d, a);
                    best = best.min(mse_of(|c, o, out| r.predict(c, gr, o, out), &cols, &os));
                }
            }
            cnt.push(best);
        }
        println!(
            "| {name} | {chans} | count | {:.4} | — | {:.4} | — | **{:+.1}%** |",
            cnt[0],
            cnt[1],
            (cnt[1] - cnt[0]) / cnt[0] * 100.0
        );
    }
    println!("\n# 'best change' is the best k against k=0. Negative is an improvement.");
}
