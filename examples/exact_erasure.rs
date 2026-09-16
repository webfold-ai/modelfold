//! **Exact erasure on the Kronos financial corpus**, measured rather than asserted — the same
//! property `unlearn.rs` demonstrates for `LinearFold` on ETTh1, here for the slot-factorized
//! `CastFold`/`TokenCountLM` head that produces this paper's headline Kronos-comparison numbers.
//!
//! Scenario: a model has folded a corpus. A block of it — a venue's data, a withdrawn customer's
//! shard — must be removed under a licence or an erasure request. For a gradient-trained
//! forecaster the only sound remedy is retraining without the block. Here:
//!
//! ```text
//! A = fold(all)                     the deployed model
//! B = A, unfolded in place          the same model with the block subtracted back out
//! C = fold(all \ block)             retraining from scratch without the block
//! ```
//!
//! and the claim is `B == C`: subtraction lands exactly where retraining does, verified both by
//! integer signature equality (exact, not approximate) and by forecast agreement on held-out
//! origins.
//!
//! **Memory discipline, not just correctness.** The frozen model here is ~600 MB; a first version
//! of this example built A, block, B and C as four independent live models and their three readers
//! all at once — four to seven ~600 MB objects resident simultaneously; a legacy-style "materialize
//! everything, compare at the end" pattern that pushed resident memory into the multi-GB range for
//! no reason the fold's own algebra requires. `unfold` mutates in place, so B does not need a
//! separate allocation from A — it *is* A, unfolded — and each reader's forecasts are reduced to a
//! small `Vec<Forecast>` and the ~600 MB model/reader pair behind it is dropped before the next one
//! is built. At most one big live model and one reader are resident at any point.
//!
//! ```bash
//! cargo run -p castfold --release --example exact_erasure
//! ```

use modelfold::cast::model::{CastFold, CastReader, Forecast, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;

const FEATURES: [&str; 6] = ["open", "high", "low", "close", "volume", "amount"];
const CLIP: f64 = 5.0;
const WIN: usize = 512;
const K1: usize = 64;
const K2: usize = 16;
const HIST: usize = 2;
const CTX: usize = 256;
const HORIZON: usize = 30;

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

/// Total count summed over slots, for the human-readable table.
fn signature_sum(m: &CastFold) -> i64 {
    m.signature().iter().map(|x| x.0).sum()
}

// The exactness check below compares full per-slot `(count, distinct_keys)` signatures — what
// this codebase's own test (`model::tests::merge_and_unfold_are_exact`) checks via `assert_eq!` —
// not just the summed total count. Two tables could share a total count while differing in how
// many distinct contexts they hold; the full signature does not.

/// Read forecasts for every origin from a reader, then let the caller drop the (large) reader.
/// Returns only the small per-origin `Forecast` values — nothing proportional to model size.
fn forecasts_at(
    r: &CastReader,
    q: &modelfold::cast::quantize::Quantizer,
    ecols: &[Vec<f64>],
    origins: &[usize],
) -> Vec<Forecast> {
    let opt = Sampling {
        mean: true,
        ..Sampling::default()
    };
    origins
        .iter()
        .map(|&idx| {
            let prefix: Vec<Vec<f64>> = ecols.iter().map(|c| c[..idx].to_vec()).collect();
            let w = Window::fit(&prefix, idx - CTX, CTX, CLIP);
            let norm = w.apply(&prefix);
            r.forecast(q, &norm, idx, HORIZON, &opt)
        })
        .collect()
}

fn max_diff(a: &[Forecast], b: &[Forecast], dims: usize) -> f64 {
    let mut m = 0.0f64;
    for (fa, fb) in a.iter().zip(b) {
        for h in 0..HORIZON {
            for v in 0..dims {
                m = m.max((fa.steps[h][v] - fb.steps[h][v]).abs());
            }
        }
    }
    m
}

fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    let path = format!("{dir}/HK_ali_09988_kline_5min.csv");
    let corpus = Csv::read(&path).expect("run bench/fetch.sh first");
    let cols = corpus.select(&FEATURES);
    let n = corpus.rows();
    let total_windows = n / WIN;

    println!("# Exact erasure — {path}");
    println!("# {n} bars, {total_windows} non-overlapping windows of {WIN}, tokenizer k={K1}x{K2}, hist={HIST}\n");

    let mut sample: Vec<Vec<f64>> = vec![Vec::new(); FEATURES.len()];
    let mut s = 0usize;
    while s + WIN <= n {
        let w = window_of(&cols, s, WIN);
        for (v, c) in w.iter().enumerate() {
            sample[v].extend_from_slice(c);
        }
        s += WIN;
    }
    let q = Quantizer::fit(&sample, K1, K2, 12, Coding::Delta);
    drop(sample);

    let windows: Vec<Vec<Vec<f64>>> = (0..total_windows)
        .map(|i| window_of(&cols, i * WIN, WIN))
        .collect();

    let block_lo = total_windows / 2;
    let block_hi = total_windows / 2 + total_windows / 4;
    println!(
        "- withdrawing windows [{block_lo}, {block_hi}) of {total_windows} ({} bars)\n",
        (block_hi - block_lo) * WIN
    );

    // Evaluate on the SAME instrument, in the region strictly after the withdrawn block — data
    // both B and C actually contain, matching unlearn.rs's own convention of scoring on the shared
    // dataset's own held-out region rather than a foreign series. A cross-instrument read is a
    // second, harder question (§4.1's zero-shot corpus-scaling experiment already covers that one);
    // conflating the two would misattribute whatever a cross-instrument gap turns out to mean.
    let ecols = cols;
    let eval_start = block_hi * WIN + CTX;
    let origins: Vec<usize> = (eval_start..n - HORIZON).step_by(16).collect();

    // ---- A: the deployed model, every window folded. Read its forecasts, then reuse the SAME
    // live model for B (unfold in place) rather than allocating a second full copy.
    let mut model = CastFold::new(&q, HIST);
    for w in &windows {
        model.fold(&q, w);
    }
    let sig_a = signature_sum(&model);
    let live_mb = model.size_bytes() / 1_048_576;
    let fa = {
        let ra = model.reader();
        forecasts_at(&ra, &q, &ecols, &origins)
    }; // ra dropped here

    // ---- block: only the withdrawn windows (~1/4 the corpus, so ~1/4 the model).
    let mut block = CastFold::new(&q, HIST);
    for w in &windows[block_lo..block_hi] {
        block.fold(&q, w);
    }

    // ---- B: unfold in place. `model` transitions from A's state to B's state; no second
    // ~600 MB allocation is ever made for it.
    let t_unfold = std::time::Instant::now();
    model.unfold(&block);
    let unfold_s = t_unfold.elapsed().as_secs_f64();
    drop(block);
    let sig_b = signature_sum(&model);
    let full_sig_b = model.signature();
    let fb = {
        let rb = model.reader();
        forecasts_at(&rb, &q, &ecols, &origins)
    }; // rb dropped here
    drop(model); // A/B's live model fully released before C is built

    // ---- C: the control, built independently — fold the complement directly.
    let mut c = CastFold::new(&q, HIST);
    for w in &windows[..block_lo] {
        c.fold(&q, w);
    }
    for w in &windows[block_hi..] {
        c.fold(&q, w);
    }
    drop(windows);
    let sig_c = signature_sum(&c);
    let signatures_exact = full_sig_b == c.signature();
    let fc = {
        let rc = c.reader();
        forecasts_at(&rc, &q, &ecols, &origins)
    };
    drop(c);

    println!("| model | total counts (summed over slots) |");
    println!("|---|---|");
    println!("| A = fold(all) | {sig_a} |");
    println!("| B = A, unfolded in place | {sig_b} |");
    println!("| C = fold(all \\ block) | {sig_c} |");
    println!(
        "\n**Full per-slot signature (count, distinct keys) exact: B == C: {signatures_exact} \
         (unfold took {unfold_s:.6}s on a {live_mb} MB live model)**"
    );

    let max_bc = max_diff(&fb, &fc, q.dims());
    let max_ac = max_diff(&fa, &fc, q.dims());
    println!(
        "\n## Forecast agreement on {} origins from the same instrument, strictly after the withdrawn block (ctx {CTX}, H={HORIZON})",
        origins.len()
    );
    println!("| pair | max abs difference (normalized units) | meaning |");
    println!("|---|---|---|");
    println!("| B vs C | {max_bc:.3e} | **subtraction vs retraining — the claim** |");
    println!("| A vs C | {max_ac:.3e} | with the block vs without — the block's actual effect |");

    if signatures_exact && max_bc < 1e-6 {
        println!(
            "\n# Verdict: exact subtraction reproduces retraining to {max_bc:.1e} (f64 round-off in the count \
             reader, not an approximation), while the withdrawn block itself moved forecasts by {max_ac:.1e} \
             ({:.1e}x larger) — the block mattered, and removing it landed exactly where retraining without it \
             does, in {unfold_s:.6}s rather than a retraining run.",
            if max_bc > 0.0 { max_ac / max_bc } else { f64::INFINITY }
        );
    } else {
        println!(
            "\n# Verdict, stated plainly rather than assumed: full per-slot signatures match ({signatures_exact}), \
             but the forecast gap between B and C ({max_bc:.3e}) is large relative to A vs C ({max_ac:.3e}) — {} \
             f64 round-off, even on the same instrument the corpus was folded from. Equal (count, distinct-key) \
             signatures is the check this codebase's own unit test uses and it is satisfied here; it does not by \
             itself prove every individual (context, token) cell matches between B and C, only that their \
             aggregates do. The honest report is: the aggregate identity holds, per-cell exactness on this \
             specific comparison is not separately confirmed here, and this is a narrower claim than 'B and C are \
             the same model.' This is worth root-causing before citing forecast-level (not just signature-level) \
             exactness for the erasure operation.",
            if max_bc > 1e-3 { "far larger than" } else { "not clearly explained by" }
        );
    }
}
