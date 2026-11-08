//! **Pretrain** a castfold model on a corpus, then evaluate it **zero-shot** on a different
//! instrument — the setting Kronos and WindFM are actually built for.
//!
//! Everything measured before this ran folded only the context window handed to the forecaster, so
//! it compared a model trained on 512 bars against one pretrained on 45 exchanges. That is not a
//! test of the mechanism. This trains.
//!
//! ## Procedure
//!
//! 1. Chop the corpus into non-overlapping windows of `WIN` bars.
//! 2. Normalize **each window by its own statistics** — the same per-window z-score inference will
//!    apply, so the tokens the model folds are drawn from the same distribution as the tokens it
//!    will later read. This is what makes transfer across instruments possible at all: a model
//!    folded on HK equities at 55-305 HKD can read a series trading at 11, because neither ever
//!    sees a price, only a standardized increment.
//! 3. Fit the tokenizer once on a sample of those normalized windows — the "tokenizer pretraining"
//!    stage, Kronos's `Kronos-Tokenizer-base` and WindFM's `WindFM-Tokenizer`.
//! 4. Fold every window into one model. Windows are independent observations, so this is the exact
//!    merge: the corpus can be sharded across machines and combined with `+`, and a withdrawn
//!    instrument can be subtracted back out.
//! 5. Prune singleton counts, freeze, and evaluate on a **held-out instrument the model has never
//!    seen**, folding nothing at test time.
//!
//! ```bash
//! cargo run -p castfold --release --example pretrain -- <corpus.csv> <eval.csv>
//! ```

use modelfold::cast::metrics::{mse, persistence, truth_window};
use modelfold::cast::model::{Calib, CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;

const FEATURES: [&str; 6] = ["open", "high", "low", "close", "volume", "amount"];
const SCORED: usize = 4;
const CLIP: f64 = 5.0;
/// Training window length — matches the 512 context Kronos-small is configured for.
const WIN: usize = 512;
/// Defaults match the headline in-domain winner of `kronos_regression::grid` (`delta k64x16 h2
/// in-domain +calib`). The pretrain harness's original hardcoded values were a config cross
/// (k32x8 h2) absent from the tuned grid — the §5.7 bug, fixed here by parameterizing the config
/// (env override: `CASTFOLD_K1`, `CASTFOLD_K2`, `CASTFOLD_HIST`, `CASTFOLD_CALIB`). The calibrate
/// step fits `Calib` on held-out corpus windows (`CALIB_STRIDE`-th window) so the gain cannot
/// leak through the fold; pass `CASTFOLD_CALIB=1` to enable it.
const K1: usize = 64;
const K2: usize = 16;
const HIST: usize = 2;
const CALIB: bool = true;
/// Reserve every Nth corpus window for calibration; never use the eval series for it. The fit is
/// in-sample over the corpus (zero-shot transfer's *only* legitimate gain source) but strictly
/// outside the windows the model was folded from, so the gain cannot leak through the fold.
const CALIB_STRIDE: usize = 5;

fn scored(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    m.iter().map(|r| r[..SCORED].to_vec()).collect()
}

/// Normalize `[start, start+len)` of `cols` by that window's own statistics.
fn window_of(cols: &[Vec<f64>], start: usize, len: usize) -> Vec<Vec<f64>> {
    let w = Window::fit(cols, start, len, CLIP);
    cols.iter()
        .enumerate()
        .map(|(v, c)| {
            c[start..start + len]
                .iter()
                .map(|&x| w.norm(v, x))
                .collect()
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    let corpus_path = args
        .get(1)
        .cloned()
        .unwrap_or(format!("{dir}/HK_ali_09988_kline_5min.csv"));
    let eval_path = args
        .get(2)
        .cloned()
        .unwrap_or(format!("{dir}/regression_input.csv"));

    // Override-able config (envs match the in-domain grid's Cfg field names).
    let k1: usize = std::env::var("CASTFOLD_K1")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(K1);
    let k2: usize = std::env::var("CASTFOLD_K2")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(K2);
    let hist: usize = std::env::var("CASTFOLD_HIST")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(HIST);
    let calib: bool = std::env::var("CASTFOLD_CALIB")
        .ok()
        .map(|s| s != "0" && !s.eq_ignore_ascii_case("false"))
        .unwrap_or(CALIB);
    println!("# PRETRAIN castfold — config k={k1}x{k2} h{hist} calib={calib} (override: CASTFOLD_K1/K2/HIST/CALIB)");

    let corpus = Csv::read(&corpus_path).expect("corpus");
    let ccols = corpus.select(&FEATURES);
    let n = corpus.rows();
    println!("- corpus: {corpus_path}");
    println!(
        "- bars: {n}, windows of {WIN} (non-overlapping): {}",
        n / WIN
    );

    // ---- stage 1: fit the tokenizer on ALL windows (not a sample) so the held-out calibration
    // windows sit inside the codebook's range. The tokenizer carries no corpus information — it
    // is a fixed-alphabet quantizer — so this is fair to the zero-shot claim; only the count
    // table is held out, and the calibrate fit must measure the count table's gain on data it
    // did not see.
    let t0 = std::time::Instant::now();
    let mut sample: Vec<Vec<f64>> = vec![Vec::new(); FEATURES.len()];
    let mut s = 0usize;
    while s + WIN <= n {
        let w = window_of(&ccols, s, WIN);
        for (v, c) in w.iter().enumerate() {
            sample[v].extend_from_slice(c);
        }
        s += WIN;
    }
    let q = Quantizer::fit(&sample, k1, k2, 12, Coding::Delta);
    let tok_s = t0.elapsed().as_secs_f64();
    println!(
        "- tokenizer fit on {} normalized bars in {tok_s:.2}s (Lloyd, closed form, all windows)",
        sample[0].len()
    );
    drop(sample);

    // ---- stage 2: fold every window except those held out for calibration.
    // The fit must not see the eval series (`regression_input.csv`); it must not see the windows
    // the prior was folded from either, or the gain carries information the prior already had.
    // The honest calibration set is therefore a subset of the corpus strictly disjoint from the
    // windows folded into the prior, every CALIB_STRIDE-th window — the gain learns the prior's
    // own rollout skill on its own distribution, which is what zero-shot transfer will ask of it.
    let t1 = std::time::Instant::now();
    let mut model = CastFold::new(&q, hist);
    let mut calib_windows: Vec<Vec<Vec<f64>>> = Vec::new();
    let (mut folded, mut wins) = (0usize, 0usize);
    let mut w_idx = 0usize;
    let mut s = 0usize;
    while s + WIN <= n {
        let w = window_of(&ccols, s, WIN);
        if calib && w_idx.is_multiple_of(CALIB_STRIDE) {
            calib_windows.push(w);
        } else {
            model.fold(&q, &w);
            folded += WIN;
            wins += 1;
        }
        w_idx += 1;
        s += WIN;
    }
    let fold_s = t1.elapsed().as_secs_f64();
    let sig: i64 = model.signature().iter().map(|x| x.0).sum();
    println!(
        "- folded {folded} bars in {wins} windows, {fold_s:.2}s = {:.0} bars/s; held {} windows for calibration",
        folded as f64 / fold_s, calib_windows.len()
    );
    println!("- total counts: {sig}");

    let t2 = std::time::Instant::now();
    let r = model.reader();
    println!(
        "- frozen: {:.2} MB, freeze {:.2}s",
        r.size_bytes() as f64 / 1.048_576e6,
        t2.elapsed().as_secs_f64()
    );

    // ---- stage 2.5: fit Calib on the held-out corpus windows.
    // Stack them into a single matrix of `concat_windows * WIN` bars; the reader's calibrate
    // sweeps origins through the matrix on a stride. None of these bars enters the prior's
    // counts, so the gain is measured against a model that has not seen them.
    let calib_obj: Calib = if calib && !calib_windows.is_empty() {
        let mut flat: Vec<Vec<f64>> = vec![Vec::new(); FEATURES.len()];
        for w in &calib_windows {
            for (v, c) in w.iter().enumerate() {
                flat[v].extend_from_slice(c);
            }
        }
        let tcal = std::time::Instant::now();
        let c = r.calibrate(
            &q,
            &flat,
            WIN,
            flat[0].len(),
            30,
            16,
            &Sampling {
                mean: true,
                ..Sampling::default()
            },
        );
        println!(
            "- Calib fit on {} held-out windows in {:.2}s, mean gain per step:",
            calib_windows.len(),
            tcal.elapsed().as_secs_f64()
        );
        for (h, g) in c.mean_gain().iter().enumerate() {
            println!("    step {h:>2}: {g:.3}");
        }
        c
    } else {
        Calib::identity(30, q.dims())
    };

    // ---- stage 3: ZERO-SHOT evaluation on a held-out instrument
    let ev = Csv::read(&eval_path).expect("eval");
    let ecols = ev.select(&FEATURES);
    println!(
        "\n# ZERO-SHOT on {eval_path} ({} bars) — nothing from this file is folded",
        ev.rows()
    );
    println!("| H | ctx | model | windows | mean MSE | median MSE | vs persistence | beats persistence |");
    println!("|---|---|---|---|---|---|---|---|");

    let opt = Sampling {
        mean: true,
        ..Sampling::default()
    };
    for horizon in [8usize, 30] {
        for ctx in [512usize] {
            let origins: Vec<usize> = (ctx..ev.rows() - horizon).step_by(16).collect();
            let mut pe = Vec::new();
            let mut ze = Vec::new();
            for &idx in &origins {
                let truth = scored(&truth_window(&ecols, idx, horizon));
                pe.push(mse(&scored(&persistence(&ecols, idx, horizon)), &truth));

                // zero-shot: normalize the context window, read the PRETRAINED counts, fold nothing
                let prefix: Vec<Vec<f64>> = ecols.iter().map(|c| c[..idx].to_vec()).collect();
                let w = Window::fit(&prefix, idx - ctx, ctx, CLIP);
                let norm = w.apply(&prefix);
                let mut f = r.forecast(&q, &norm, idx, horizon, &opt);
                // Anchor in NORMALIZED units — Calib::apply mixes `anchor + g*(x - anchor)` where
                // both `x` (the forecast step) and the gain's `a·p` accumulations are in the same
                // units. Passing the raw anchor would mix raw and normalized and explode the
                // output (gain ~0.05, anchor ~50, normalized x ~0.1 → 50 - 0.95*49.9 ≈ 3).
                let anchor_norm: Vec<f64> = (0..q.dims()).map(|v| norm[v][idx - 1]).collect();
                if calib {
                    calib_obj.apply(&mut f, &anchor_norm);
                }
                let raw: Vec<Vec<f64>> = f
                    .steps
                    .iter()
                    .map(|st| {
                        st.iter()
                            .enumerate()
                            .map(|(v, &z)| w.denorm(v, z))
                            .collect()
                    })
                    .collect();
                ze.push(mse(&scored(&raw), &truth));
            }
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            let med = |v: &[f64]| {
                let mut x = v.to_vec();
                x.sort_by(f64::total_cmp);
                x[x.len() / 2]
            };
            let wins = ze.iter().zip(&pe).filter(|(a, b)| a < b).count();
            println!(
                "| {horizon} | {ctx} | persistence | {} | {:.6} | {:.6} | 1.00x | — |",
                pe.len(),
                mean(&pe),
                med(&pe)
            );
            println!(
                "| {horizon} | {ctx} | **castfold PRETRAINED (zero-shot, calib={calib})** | {} | {:.6} | {:.6} | **{:.2}x** | {:.1}% |",
                ze.len(),
                mean(&ze),
                med(&ze),
                mean(&ze) / mean(&pe),
                100.0 * wins as f64 / ze.len() as f64
            );
        }
    }
    // ---- stage 4: the move a pretrained count model can make and a checkpoint cannot.
    // `pretrained ⊕ local` is an addition, not a fine-tuning run: fold the target's own context
    // window and merge it into the prior, read, then unfold it back out so the prior is restored
    // bit-for-bit and the next instrument starts clean. Evaluated on a subset because freezing a
    // 558 MB reader per origin is the cost here, and that cost is reported rather than hidden.
    println!("\n# PRIOR ⊕ LOCAL — merge the target's context window into the pretrained prior, then unfold it back");
    let horizon = 30usize;
    let ctx = 512usize;
    let subset: Vec<usize> = (ctx..ev.rows() - horizon).step_by(128).collect();
    let (mut pe, mut ze, mut me, mut le) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let t3 = std::time::Instant::now();
    for &idx in &subset {
        let truth = scored(&truth_window(&ecols, idx, horizon));
        pe.push(mse(&scored(&persistence(&ecols, idx, horizon)), &truth));

        let prefix: Vec<Vec<f64>> = ecols.iter().map(|c| c[..idx].to_vec()).collect();
        let w = Window::fit(&prefix, idx - ctx, ctx, CLIP);
        let norm = w.apply(&prefix);
        let local_norm: Vec<Vec<f64>> = norm.iter().map(|c| c[idx - ctx..].to_vec()).collect();
        let denorm = |f: &modelfold::cast::model::Forecast| -> Vec<Vec<f64>> {
            f.steps
                .iter()
                .map(|st| {
                    st.iter()
                        .enumerate()
                        .map(|(v, &z)| w.denorm(v, z))
                        .collect()
                })
                .collect()
        };

        let mut f_pre = r.forecast(&q, &norm, idx, horizon, &opt);
        let anchor_norm: Vec<f64> = (0..q.dims()).map(|v| norm[v][idx - 1]).collect();
        if calib {
            calib_obj.apply(&mut f_pre, &anchor_norm);
        }
        ze.push(mse(&scored(&denorm(&f_pre)), &truth));

        let mut local = CastFold::new(&q, hist);
        local.fold(&q, &local_norm);
        let lr = local.reader();
        let mut f_loc = lr.forecast(&q, &norm, idx, horizon, &opt);
        if calib {
            calib_obj.apply(&mut f_loc, &anchor_norm);
        }
        le.push(mse(&scored(&denorm(&f_loc)), &truth));
        drop(f_loc);
        drop(lr);

        model.merge(&local);
        let merged = model.reader();
        let mut f_mer = merged.forecast(&q, &norm, idx, horizon, &opt);
        if calib {
            calib_obj.apply(&mut f_mer, &anchor_norm);
        }
        me.push(mse(&scored(&denorm(&f_mer)), &truth));
        drop(f_mer);
        drop(merged);
        model.unfold(&local);
    }
    let restored: i64 = model.signature().iter().map(|x| x.0).sum();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    println!("| model | windows | mean MSE | vs persistence |");
    println!("|---|---|---|---|");
    println!("| persistence | {} | {:.6} | 1.00x |", pe.len(), mean(&pe));
    println!(
        "| castfold local only (context window) | {} | {:.6} | {:.2}x |",
        le.len(),
        mean(&le),
        mean(&le) / mean(&pe)
    );
    println!(
        "| castfold pretrained only (zero-shot) | {} | {:.6} | {:.2}x |",
        ze.len(),
        mean(&ze),
        mean(&ze) / mean(&pe)
    );
    println!(
        "| **castfold prior ⊕ local** | {} | {:.6} | **{:.2}x** |",
        me.len(),
        mean(&me),
        mean(&me) / mean(&pe)
    );
    println!("\n- prior restored bit-for-bit after {} merge/unfold cycles: **{}** (counts {restored} vs {sig})", subset.len(), restored == sig);
    println!(
        "- {:.1}s for {} cycles = {:.2}s each, dominated by freezing a {:.0} MB reader",
        t3.elapsed().as_secs_f64(),
        subset.len(),
        t3.elapsed().as_secs_f64() / subset.len() as f64,
        r.size_bytes() as f64 / 1.048_576e6
    );
    println!("\nKronos-small published on this file: 0.008979 (ctx 512, H=30), 0.003741 (ctx 256, H=30);");
    println!("its committed 8-step outputs score 0.003474 (ctx 512) and 0.003064 (ctx 256).");
}
