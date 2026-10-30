//! Check 10: sample accounting. No sample id may be repeated or skipped across a resume.
//!
//! Two cursors exist in the tree and they are judged separately:
//!   * the streaming fold's byte-range cursor (`TokenCountLM::fold_stream` fed `[s, e)` with the `order`-byte
//!     prefix, as `examples/fold_scale.rs` does): audited with a recording reader, plus an independent position
//!     count from the model's own signature;
//!   * `examples/gradient_bytes.rs`'s sampler: windows drawn i.i.d. from one `Rng` state with replacement. It has
//!     a resumable cursor only if that one `u64` is persisted, which the example does not do (source inspection).

use super::fold::stream_segment;
use super::harness::{Out, Suite, Tol};
use modelfold::arch::nullseed::core::Rng;
use modelfold::TokenCountLM;

/// Bytes of the corpus covered twice or not at all by the reads of a resumed stream; none is allowed.
const CURSOR_BYTES: f64 = 0.0;
/// Positions' worth of counts the model's total may differ from `sum_i min(order, i)`; none is allowed (every
/// position adds exactly `min(order, i)` counts, so one repeated or skipped position moves the total).
const POSITION_COUNTS: f64 = 0.0;

/// Gaps plus overlaps (in bytes) of `reads` against the tiling `[0, n)`.
fn tiling_defect(reads: &[(usize, usize)], n: usize) -> usize {
    let mut v = reads.to_vec();
    v.sort_unstable();
    let (mut at, mut defect) = (0usize, 0usize);
    for (s, l) in v {
        defect += if s > at { s - at } else { at - s };
        at = s + l;
    }
    defect + if at < n { n - at } else { at - n }
}

pub fn samples(s: &mut Suite) {
    let n = 20_000usize;
    let order = 4usize;
    let chunk = 997usize;
    let text = super::artifacts::gen_text(n, 0x5a3b);
    let expected_total: i64 = (1..n).map(|i| order.min(i) as i64).sum();

    // Run the resumed stream through `cuts`, killing (serialise, drop, reload) at each interior cut; `skew` shifts
    // the resume cursor (0 = correct).
    let resumed = |cuts: &[usize], skew: isize| -> (TokenCountLM, Vec<(usize, usize)>, u64) {
        let mut m = TokenCountLM::new(order, 256);
        let (mut reads, mut folded) = (Vec::new(), 0u64);
        for (i, w) in cuts.windows(2).enumerate() {
            let a = if i == 0 {
                w[0]
            } else {
                (w[0] as isize + skew) as usize
            };
            let (got, r) = stream_segment(&mut m, &text, a, w[1], order, chunk);
            folded += got;
            reads.extend(r);
            let bytes = m.seed_bytes();
            drop(m);
            m = TokenCountLM::from_seed_bytes(&bytes).unwrap();
        }
        (m, reads, folded)
    };
    let cuts = [0usize, 5003, 13001, n];

    s.run("samples", "stream_resume_cursor_tiles_the_byte_range", "bytes repeated or skipped", Tol::AtMost(CURSOR_BYTES), || {
        let (_, reads, folded) = resumed(&cuts, 0);
        let defect = tiling_defect(&reads, n);
        Out::Measured(
            defect as f64 + (folded as i64 - n as i64).unsigned_abs() as f64,
            format!("3 segments killed and reloaded at byte 5003 and 13001, chunk {chunk}: {} source reads logged, fold_stream reported {folded} bytes folded of {n}; reads tile [0, {n}) with no gap or overlap when the defect is 0", reads.len()),
        )
    });

    s.run("samples", "stream_resume_folds_every_position_exactly_once", "counts off", Tol::AtMost(POSITION_COUNTS), || {
        let (m, _, _) = resumed(&cuts, 0);
        let got = m.signature().0;
        Out::Measured((got - expected_total).unsigned_abs() as f64, format!("total count {got} vs sum_i min(order, i) = {expected_total} over {n} positions: an independent per-position count, not read from the reads log"))
    });

    s.run(
        "samples",
        "accounting_detects_a_repeated_or_skipped_sample",
        "controls detected (of 2)",
        Tol::AtLeast(2.0),
        || {
            let mut detected = 0;
            let mut notes = Vec::new();
            for (skew, what) in [
                (-1isize, "resume cursor one byte early (a repeat)"),
                (1, "resume cursor one byte late (a skip)"),
            ] {
                let (m, reads, _) = resumed(&cuts, skew);
                let by_reads = tiling_defect(&reads, n) > 0;
                let by_total = m.signature().0 != expected_total;
                notes.push(format!(
                    "{what}: reads log {}, total count {}",
                    if by_reads { "flags it" } else { "MISSES it" },
                    if by_total { "flags it" } else { "MISSES it" }
                ));
                if by_reads && by_total {
                    detected += 1;
                }
            }
            Out::Measured(
                f64::from(detected),
                format!(
                    "control: both instruments must flag a deliberately wrong cursor; {}",
                    notes.join("; ")
                ),
            )
        },
    );

    // gradient_bytes' sampler, replicated call for call: Rng(1234 ^ seed*C | 1), g.below(len - block - 1) per window.
    let draws = |g: &mut Rng, k: usize, len: usize, block: usize| -> Vec<usize> {
        (0..k).map(|_| g.below(len - block - 1)).collect()
    };
    let (len, block, k) = (1_000_000usize, 128usize, 4000usize);
    let seed0 = || Rng(1234 ^ 0u64.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1);

    s.run("samples", "gradient_sampler_resumes_exactly_from_its_rng_state", "window ids that differ", Tol::AtMost(0.0), || {
        let mut g = seed0();
        let straight = draws(&mut g, k, len, block);
        let mut a = seed0();
        let mut first = draws(&mut a, k / 2, len, block);
        let mut b = Rng(a.0); // the one u64 that would have to be persisted
        first.extend(draws(&mut b, k - k / 2, len, block));
        let diff = straight.iter().zip(&first).filter(|(x, y)| x != y).count();
        Out::Measured(diff as f64, format!("{k} window starts drawn straight vs {} + restore Rng.0 + {}: identical iff the RNG state is carried", k / 2, k - k / 2))
    });

    s.run("samples", "restart_without_rng_state_repeats_samples", "repeated window ids (control)", Tol::AtLeast(1.0), || {
        let mut g = seed0();
        let before = draws(&mut g, k / 2, len, block);
        let mut fresh = seed0(); // what a restart with no saved cursor does
        let after = draws(&mut fresh, k / 2, len, block);
        let rep = before.iter().zip(&after).filter(|(x, y)| x == y).count();
        Out::Measured(rep as f64, format!("a resume that re-seeds replays the first {} windows: {rep} of {} are repeated ids; this is the failure the sampler check above rules out when the state is persisted", k / 2, k / 2))
    });

    s.run("samples", "gradient_bytes_persists_a_resumable_cursor", "gaps", Tol::AtMost(0.0), || {
        let src = include_str!("../gradient_bytes.rs");
        let has = |p: &str| src.contains(p);
        let flag = ["--resume", "--checkpoint", "save_state", "load_state"].iter().any(|p| has(p));
        if flag {
            return Out::NotRun("gradient_bytes.rs now mentions a resume/checkpoint surface; its behaviour is not verified by this suite".into());
        }
        let mut gaps = vec!["no --resume/--checkpoint flag and no call to save_state/load_state: a killed run restarts from step 0".to_string(), "the data RNG `g` is derived from --seed each run and its state is never written, so a restart replays the first windows".to_string()];
        if has("t0.elapsed()") && has("el / budget") {
            gaps.push("with --budget-seconds the lr schedule is a function of wall-clock progress, not of the step count, so even a restored step counter cannot restore the schedule position".to_string());
        }
        gaps.push("windows are drawn i.i.d. with replacement (g.below per window): there is no epoch or consumed-id ledger, so 'no sample repeated or skipped' is not a property of the sampler even without a resume (at 32,000 draws, i.e. 1,000 steps of batch 32, over 1M start positions about 1.6% of draws repeat an earlier start, and almost all starts are never drawn)".to_string());
        Out::Measured(gaps.len() as f64, format!("source inspection of examples/gradient_bytes.rs: {}", gaps.join("; ")))
    });
}
