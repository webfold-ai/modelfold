//! Check 9 and the fold half of 10: the closed-form fold trainers. A count model has no gradients, so none are
//! invented; the properties a fold has are tested instead: order-free merge under random partitions and merge
//! orders, exact unfold, the signature of a merged model equals the single-pass model's, serialization round
//! trip, and kill-and-resume of a streamed fold from a serialized state.
//!
//! Exactness is stated per family. The count models (`CountLM`, `TokenCountLM`) add `i64` counts and take a
//! `max` join over links: integer arithmetic, so their merges are bit-exact in any order. `FoldTrainer` and the
//! foldlm `Ledger` accumulate f64 second moments: exact only when the data are integers (all partial sums are
//! integers below 2^53), and equal to f64 round-off otherwise, which is measured against a stated tolerance.

use super::artifacts::{countlm_digest, counts_equal, gen_text, token_digests};
use super::harness::{Out, Suite, Tol};
use modelfold::arch::foldlm::core::{solve, Ledger};
use modelfold::arch::nullseed::core::Rng;
use modelfold::foldtrain::FoldTrainer;
use modelfold::{CountLM, TokenCountLM};
use std::io::Read;

/// Count-model merges are integer: any difference is a bug, not noise.
const COUNT_MISMATCHES: f64 = 0.0;
/// f64 accumulation of `n <= 60` row products reordered by a partition: measured 3.7e-16 (a few ulp); the bound
/// 1e-14 is ~30x that and still ~12 decades below what a dropped or doubled row does (O(1/n) ~ 1e-2). The
/// textbook bound (each partial sum carries <= n·2^-53 relative error, ~7e-15) sits within 2x of the bound.
const F64_FOLD_REL_TOL: f64 = 1e-14;

/// Fisher-Yates with the crate's RNG.
fn shuffle<T>(v: &mut [T], g: &mut Rng) {
    for i in (1..v.len()).rev() {
        v.swap(i, g.below(i + 1));
    }
}

/// `k - 1` random cut points in `[0, n]` (may coincide: empty shards are legal), as `k` ranges tiling `[0, n)`.
fn random_ranges(n: usize, k: usize, g: &mut Rng) -> Vec<(usize, usize)> {
    let mut cuts: Vec<usize> = (0..k - 1).map(|_| g.below(n + 1)).collect();
    cuts.push(0);
    cuts.push(n);
    cuts.sort_unstable();
    cuts.windows(2).map(|w| (w[0], w[1])).collect()
}

/// Merge `parts` into one by repeatedly picking two at random (a random binary tree, random operand order).
fn random_merge<T>(mut parts: Vec<T>, g: &mut Rng, merge: impl Fn(&mut T, &T)) -> T {
    while parts.len() > 1 {
        let a = g.below(parts.len());
        let mut x = parts.swap_remove(a);
        let b = g.below(parts.len());
        let y = parts.swap_remove(b);
        merge(&mut x, &y);
        parts.push(x);
    }
    parts.pop().unwrap()
}

/// The probe contexts the read-side comparisons use.
fn probes(text: &[u8], k: usize, step: usize) -> Vec<Vec<u8>> {
    (0..text.len() - k - 1)
        .step_by(step)
        .map(|i| text[i..i + k].to_vec())
        .collect()
}

/// Bytes `[from, n)` of `text` through a recording `Read`: every `read` call is logged as `(start, len)` so the
/// cursor's coverage can be audited.
pub struct Rec<'a> {
    pub data: &'a [u8],
    pub pos: usize,
    pub log: Vec<(usize, usize)>,
}

impl Read for Rec<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = buf.len().min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        if n > 0 {
            self.log.push((self.pos, n));
        }
        self.pos += n;
        Ok(n)
    }
}

/// Stream `[s, e)` of `text` into `lm` the way `examples/fold_scale.rs::stream_range` does: the `order` bytes
/// before `s` as the prefix, then `fold_stream` from `s` for `e - s` bytes. Returns the reads logged.
pub fn stream_segment(
    lm: &mut TokenCountLM,
    text: &[u8],
    s: usize,
    e: usize,
    order: usize,
    chunk: usize,
) -> (u64, Vec<(usize, usize)>) {
    let pre = s.min(order);
    let prefix = text[s - pre..s].to_vec();
    let mut src = Rec {
        data: text,
        pos: s,
        log: Vec::new(),
    };
    let n = lm
        .fold_stream(&mut src, &prefix, (e - s) as u64, chunk)
        .unwrap();
    (n, src.log)
}

pub fn fold(s: &mut Suite) {
    let n = 6000;
    let text = gen_text(n, 0xf01d);
    let order = 4;

    // ── CountLM ──────────────────────────────────────────────────────────────────────────────────────────────
    let single = {
        let mut m = CountLM::new(order);
        m.fold(&text);
        m
    };
    let (sig0, dig0) = (single.signature(), countlm_digest(&single));
    let clone_of = |m: &CountLM| m.clone();

    s.run("fold", "countlm_random_partition_merge_equivalence", "mismatching trials", Tol::AtMost(COUNT_MISMATCHES), || {
        let mut g = Rng(0xc0a1 | 1);
        let (trials, mut bad, mut empty) = (200usize, 0usize, 0usize);
        for t in 0..trials {
            let k = 2 + g.below(8);
            let ranges = random_ranges(n, k, &mut g);
            empty += ranges.iter().filter(|r| r.0 == r.1).count();
            let mut parts: Vec<CountLM> = ranges
                .iter()
                .map(|&(a, b)| {
                    let mut m = CountLM::new(order);
                    m.fold_range(&text, a, b);
                    m
                })
                .collect();
            shuffle(&mut parts, &mut g);
            let merged = random_merge(parts, &mut g, |x, y| x.merge(y));
            if merged.signature() != sig0
                || !counts_equal(&merged, &single)
                || (t < 2 && countlm_digest(&merged) != dig0)
            {
                bad += 1;
            }
        }
        Out::Measured(bad as f64, format!("{trials} random partitions into 2..9 ranges (cut points random, {empty} empty shards among them), shards folded with fold_range over the whole buffer, merged in random tree order; every trial's signature and exact cancellation (merged ⊖ single leaves no nonzero entry) compared with the single pass, the sorted-entry digest cross-checking the first two"))
    });

    s.run(
        "fold",
        "countlm_signature_merged_equals_single_pass",
        "mismatches",
        Tol::AtMost(COUNT_MISMATCHES),
        || {
            let parts: Vec<CountLM> = [(0, 1500), (1500, 3000), (3000, 4500), (4500, n)]
                .iter()
                .rev()
                .map(|&(a, b)| {
                    let mut m = CountLM::new(order);
                    m.fold_range(&text, a, b);
                    m
                })
                .collect();
            let merged: CountLM = parts.into_iter().sum();
            Out::Measured(
                f64::from(u8::from(merged.signature() != sig0)),
                format!(
                    "4 shards, reverse order, via the Sum impl: signature {:?} vs single pass {:?}",
                    merged.signature(),
                    sig0
                ),
            )
        },
    );

    s.run("fold", "countlm_exact_unfold", "mismatches", Tol::AtMost(COUNT_MISMATCHES), || {
        let mut g = Rng(0x0f01 | 1);
        let mut bad = 0usize;
        let ctxs = probes(&text, order, 53);
        for _ in 0..40 {
            let cut = 1 + g.below(n - 1);
            let (mut a, mut b) = (CountLM::new(order), CountLM::new(order));
            a.fold_range(&text, 0, cut);
            b.fold_range(&text, cut, n);
            let before = (clone_of(&a), a.reader());
            a.merge(&b);
            a.unfold(&b);
            let r = a.reader();
            let same_reads = ctxs.iter().all(|c| before.1.dist(c) == r.dist(c));
            if !counts_equal(&a, &before.0) || !same_reads {
                bad += 1;
            }
        }
        Out::Measured(bad as f64, "40 random cuts: fold A, merge B, unfold B; exact count cancellation and the frozen reader's distributions on 100+ probe contexts equal to A alone".into())
    });

    s.run("fold", "countlm_kill_and_resume_from_serialized_state", "mismatches", Tol::AtMost(COUNT_MISMATCHES), || {
        // a small corpus: every kill pays a context-mixing compress and decompress (~50 KB/s)
        let (rn, ro) = (900usize, 3usize);
        let rtext = gen_text(rn, 0xf02);
        let rsingle = {
            let mut m = CountLM::new(ro);
            m.fold(&rtext);
            m
        };
        let mut g = Rng(0x4111 | 1);
        let mut bad = 0usize;
        let trials = 6;
        for t in 0..trials {
            // up to two kills; each kill serialises, drops the model and rebuilds it from bytes (alternating the
            // in-memory and the on-disk loader)
            let cuts = {
                let mut c = vec![0, 1 + g.below(rn - 1), 1 + g.below(rn - 1), rn];
                c[1..3].sort_unstable();
                c
            };
            let mut m = CountLM::new(ro);
            for w in cuts.windows(2) {
                m.fold_range(&rtext, w[0], w[1]);
                let bytes = m.seed_bytes();
                drop(m);
                m = if t % 2 == 0 {
                    CountLM::from_seed_bytes(&bytes).unwrap()
                } else {
                    let p = std::env::temp_dir().join(format!("qualify-cl-{}.seed", std::process::id()));
                    std::fs::write(&p, &bytes).unwrap();
                    let r = CountLM::load(p.to_str().unwrap()).unwrap();
                    std::fs::remove_file(&p).ok();
                    r
                };
            }
            if !counts_equal(&m, &rsingle) {
                bad += 1;
            }
        }
        Out::Measured(bad as f64, format!("{trials} runs over a {rn}-byte corpus (order {ro}) with two random kill points: fold_range, seed_bytes, drop, reload (bytes or file), continue from the byte cursor; final counts vs the single pass by exact cancellation"))
    });

    // ── TokenCountLM ─────────────────────────────────────────────────────────────────────────────────────────
    let tsingle = {
        let mut m = TokenCountLM::new(order, 256);
        m.fold_ranges_par_bytes(&text, &[(0, n)]);
        m
    };
    let (tsig0, tlink0, tdig0) = (
        tsingle.signature(),
        tsingle.link_signature(),
        token_digests(&tsingle),
    );
    let tprobe: Vec<Vec<u32>> = probes(&text, order, 211)
        .iter()
        .map(|c| c.iter().map(|&b| u32::from(b)).collect())
        .collect();

    s.run("fold", "token_random_partition_merge_equivalence", "mismatching trials", Tol::AtMost(COUNT_MISMATCHES), || {
        let mut g = Rng(0x70c0 | 1);
        let (trials, mut bad) = (60usize, 0usize);
        let r0 = tsingle.reader();
        for t in 0..trials {
            let k = 2 + g.below(7);
            let ranges = random_ranges(n, k, &mut g);
            let mut parts: Vec<TokenCountLM> = ranges
                .iter()
                .map(|&(a, b)| {
                    let mut m = TokenCountLM::new(order, 256);
                    if a < b {
                        m.fold_ranges_par_bytes(&text, &[(a, b)]);
                    }
                    m
                })
                .collect();
            shuffle(&mut parts, &mut g);
            let merged = random_merge(parts, &mut g, |x, y| x.merge(y));
            let mut ok = merged.signature() == tsig0 && merged.link_signature() == tlink0;
            if t < 6 {
                // the strong comparison (sorted entries, then the frozen reader) on the first trials
                let r = merged.reader();
                ok &= token_digests(&merged) == tdig0 && tprobe.iter().all(|c| r0.dist(c) == r.dist(c));
            }
            if !ok {
                bad += 1;
            }
        }
        Out::Measured(bad as f64, format!("{trials} random partitions (2..8 ranges incl. empty), random merge tree; signature and link_signature every trial, sorted-entry digests and frozen-reader distributions on {} probe contexts for the first 6", tprobe.len()))
    });

    s.run("fold", "token_signature_merged_equals_single_pass", "mismatches", Tol::AtMost(COUNT_MISMATCHES), || {
        let mut parts: Vec<TokenCountLM> = Vec::new();
        for &(a, b) in [(0, 1500), (1500, 3000), (3000, 4500), (4500, n)].iter().rev() {
            let mut m = TokenCountLM::new(order, 256);
            m.fold_ranges_par_bytes(&text, &[(a, b)]);
            parts.push(m);
        }
        let mut it = parts.into_iter();
        let mut merged = it.next().unwrap();
        for m in it {
            merged.merge(&m);
        }
        let bad = merged.signature() != tsig0 || merged.link_signature() != tlink0;
        Out::Measured(f64::from(u8::from(bad)), format!("4 shards merged in reverse order: signature {:?}, link_signature {:?} vs single pass {:?}, {:?}", merged.signature(), merged.link_signature(), tsig0, tlink0))
    });

    s.run("fold", "token_exact_unfold", "mismatches", Tol::AtMost(COUNT_MISMATCHES), || {
        let mut g = Rng(0x7f01 | 1);
        let mut bad = 0usize;
        for _ in 0..12 {
            let cut = 1 + g.below(n - 1);
            let (mut a, mut b) = (TokenCountLM::new(order, 256), TokenCountLM::new(order, 256));
            a.fold_ranges_par_bytes(&text, &[(0, cut)]);
            b.fold_ranges_par_bytes(&text, &[(cut, n)]);
            let before = (token_digests(&a).0, a.signature(), a.reader());
            a.merge(&b);
            a.unfold(&b);
            let r = a.reader();
            let same_reads = tprobe.iter().all(|c| before.2.dist(c) == r.dist(c));
            if token_digests(&a).0 != before.0 || a.signature() != before.1 || !same_reads {
                bad += 1;
            }
        }
        Out::Measured(bad as f64, "12 random cuts: fold A, merge B, unfold B; nonzero-count digest, signature and frozen-reader distributions equal to A alone (links are not unfolded by design: the read is what must match)".into())
    });

    s.run("fold", "token_kill_and_resume_streamed_fold", "mismatches", Tol::AtMost(COUNT_MISMATCHES), || {
        let mut g = Rng(0x57ee | 1);
        let (trials, mut bad) = (12usize, 0usize);
        for t in 0..trials {
            let chunk = [97usize, 997, 1500][t % 3];
            let cuts = {
                let mut c = vec![0, 1 + g.below(n - 1), 1 + g.below(n - 1), n];
                c[1..3].sort_unstable();
                c
            };
            // the single pass is the same stream in one segment at the same chunk size
            let mut one = TokenCountLM::new(order, 256);
            stream_segment(&mut one, &text, 0, n, order, chunk);
            let mut m = TokenCountLM::new(order, 256);
            for w in cuts.windows(2) {
                stream_segment(&mut m, &text, w[0], w[1], order, chunk);
                let bytes = m.seed_bytes();
                drop(m);
                m = TokenCountLM::from_seed_bytes(&bytes).unwrap();
            }
            let same = m.signature() == one.signature() && m.link_signature() == one.link_signature() && token_digests(&m) == token_digests(&one) && m.signature() == tsig0;
            if !same {
                bad += 1;
            }
        }
        Out::Measured(bad as f64, format!("{trials} streamed folds (chunk 97/997/1500 bytes) killed at two random byte offsets: seed_bytes, drop, from_seed_bytes, resume fold_stream at the byte cursor with the `order`-byte prefix; digests and signatures vs one uninterrupted stream and vs the in-memory single pass"))
    });

    // ── FoldTrainer (closed-form ridge) ──────────────────────────────────────────────────────────────────────
    let (din, dout, rows) = (5usize, 3usize, 60usize);
    let mut g = Rng(0xf7a1 | 1);
    let xi: Vec<f32> = (0..rows * din).map(|_| g.below(7) as f32 - 3.0).collect();
    let yi: Vec<f32> = (0..rows * dout).map(|_| g.below(5) as f32 - 2.0).collect();
    let xr: Vec<f32> = (0..rows * din).map(|_| g.normal() as f32).collect();
    let yr: Vec<f32> = (0..rows * dout).map(|_| g.normal() as f32).collect();
    let build = |x: &[f32], y: &[f32], a: usize, b: usize| {
        let mut t = FoldTrainer::new(din, dout, 1e-3, true);
        if a < b {
            t.fold(&x[a * din..b * din], &y[a * dout..b * dout], b - a);
        }
        t
    };
    // Integer data: every partial sum is an integer far below 2^53, so any partition and merge order is bit-exact.
    let ft_trial = |x: &[f32], y: &[f32], seed: u64| -> (f64, bool) {
        let whole = build(x, y, 0, rows);
        let mut g = Rng(seed | 1);
        let ranges = random_ranges(rows, 2 + g.below(6), &mut g);
        let mut parts: Vec<FoldTrainer> = ranges.iter().map(|&(a, b)| build(x, y, a, b)).collect();
        shuffle(&mut parts, &mut g);
        let m = random_merge(parts, &mut g, |p, q| p.merge(q));
        let rel = |a: &[f64], b: &[f64]| {
            let sc = a.iter().fold(0f64, |s, v| s.max(v.abs())).max(1e-300);
            a.iter().zip(b).fold(0f64, |s, (p, q)| s.max((p - q).abs())) / sc
        };
        let exact = m
            .drag()
            .iter()
            .zip(whole.drag())
            .all(|(p, q)| p.to_bits() == q.to_bits())
            && m.cross_term()
                .iter()
                .zip(whole.cross_term())
                .all(|(p, q)| p.to_bits() == q.to_bits())
            && m.count() == whole.count();
        (
            rel(m.drag(), whole.drag()).max(rel(m.cross_term(), whole.cross_term())),
            exact,
        )
    };
    s.run("fold", "foldtrainer_merge_order_free_exact_on_integer_data", "non-bit-exact trials", Tol::AtMost(COUNT_MISMATCHES), || {
        let bad = (0..100u64).filter(|&t| !ft_trial(&xi, &yi, 100 + t).1).count();
        Out::Measured(bad as f64, "100 random partitions and merge trees of a 60-row small-integer problem; drag XᵀX, cross term XᵀY and count compared bit for bit with the single fold".into())
    });
    s.run("fold", "foldtrainer_merge_order_on_real_data_within_f64_roundoff", "max rel deviation", Tol::AtMost(F64_FOLD_REL_TOL), || {
        let worst = (0..100u64).map(|t| ft_trial(&xr, &yr, 500 + t).0).fold(0f64, f64::max);
        Out::Measured(worst, "same 100 partitions on Gaussian data: f64 addition is not associative, so the merged moments differ from the single fold by round-off; max |dev| / max|entry|".into())
    });
    s.run("fold", "foldtrainer_exact_unfold", "max rel deviation", Tol::AtMost(0.0), || {
        // integer data: fold(A); fold(B); unfold(B) must equal fold(A) bit for bit, and so must the solved head
        let a = build(&xi, &yi, 0, 35);
        let mut ab = build(&xi, &yi, 0, 35);
        let b = &build(&xi, &yi, 35, rows);
        ab.merge(b);
        ab.unfold(&xi[35 * din..], &yi[35 * dout..], rows - 35);
        let same = ab.drag().iter().zip(a.drag()).all(|(p, q)| p.to_bits() == q.to_bits()) && ab.cross_term().iter().zip(a.cross_term()).all(|(p, q)| p.to_bits() == q.to_bits()) && ab.count() == a.count();
        let (h0, h1) = (a.solve(None), ab.solve(None));
        let x = &xr[..din * 4];
        let (p0, p1) = (h0.predict(x, 4), h1.predict(x, 4));
        let heads_same = p0.iter().zip(&p1).all(|(p, q)| p.to_bits() == q.to_bits());
        Out::Measured(f64::from(u8::from(!(same && heads_same))), "merge(A,B) then unfold(B rows) vs A alone on integer data: moments, count and the solved head's predictions bitwise".into())
    });
    s.not_run(
        "fold",
        "foldtrainer_serialization_and_kill_resume",
        "FoldTrainer has no save/load or state setter: its moments are private and `merge` is the only way in, so a serialized fold state cannot be restored into it (only Clone). Order-free merge and unfold are verified above; the serialization round trip and kill-and-resume exist for CountLM, TokenCountLM and the foldlm Ledger, not for this trainer",
    );

    // ── foldlm Ledger (f64 moments, FLL2 serialization) ──────────────────────────────────────────────────────
    let (d, v, m_rows) = (6usize, 5usize, 40usize);
    let ledger_of = |phi: &[f32], tg: &[usize], a: usize, b: usize| {
        let mut l = Ledger::new(d, v);
        if a < b {
            l.fold_batch(
                &phi[a * d..b * d],
                &tg[a..b],
                b - a,
                d,
                v,
                &mut vec![0f32; d * d],
                &mut vec![0f32; d * v],
            );
        }
        l
    };
    let mut g = Rng(0x1ed1 | 1);
    let phi_i: Vec<f32> = (0..m_rows * d).map(|_| g.below(5) as f32 - 2.0).collect();
    let phi_r: Vec<f32> = (0..m_rows * d).map(|_| g.normal() as f32).collect();
    let tg: Vec<usize> = (0..m_rows).map(|_| g.below(v)).collect();
    let led_trial = |phi: &[f32], seed: u64| -> (f64, bool) {
        let whole = ledger_of(phi, &tg, 0, m_rows);
        let mut g = Rng(seed | 1);
        let ranges = random_ranges(m_rows, 2 + g.below(5), &mut g);
        let mut parts: Vec<Ledger> = ranges
            .iter()
            .map(|&(a, b)| ledger_of(phi, &tg, a, b))
            .collect();
        shuffle(&mut parts, &mut g);
        let m = random_merge(parts, &mut g, |p, q| p.merge(q));
        let (w0, w1) = (solve(&whole, d, v, 1e-3), solve(&m, d, v, 1e-3));
        let sc = w0.iter().fold(0f64, |s, x| s.max(x.abs())).max(1e-300);
        let dev = w0
            .iter()
            .zip(&w1)
            .fold(0f64, |s, (p, q)| s.max((p - q).abs()))
            / sc;
        (dev, m.signature().to_bits() == whole.signature().to_bits())
    };
    s.run("fold", "foldlm_ledger_merge_order_free_exact_on_integer_features", "non-bit-exact trials", Tol::AtMost(COUNT_MISMATCHES), || {
        let bad = (0..60u64).filter(|&t| led_trial(&phi_i, 900 + t).1 == false).count();
        Out::Measured(bad as f64, "60 random partitions/merge trees of small-integer features (f32 gemm exact); ledger signature bitwise vs the single fold".into())
    });
    s.run("fold", "foldlm_ledger_merge_order_on_real_features_solved_head", "max rel deviation of W", Tol::AtMost(1e-5), || {
        // The ledger accumulates each batch with an f32 gemm before adding in f64, so partitions change which
        // products share an f32 accumulator (~6e-8 relative); the ridge solve (lambda 1e-3) amplifies by the
        // Gram's condition number, which for this 40x6 problem is O(1e3). Measured 2.4e-7; 1e-5 is the stated bound.
        let worst = (0..60u64).map(|t| led_trial(&phi_r, 1200 + t).0).fold(0f64, f64::max);
        Out::Measured(worst, "60 random partitions of Gaussian features: ridge head W from the merged ledger vs from the single fold".into())
    });
    s.run("fold", "foldlm_ledger_save_load_and_kill_resume", "non-bit-exact trials", Tol::AtMost(COUNT_MISMATCHES), || {
        let whole = ledger_of(&phi_i, &tg, 0, m_rows);
        let mut bad = 0usize;
        let mut g = Rng(0x1ed2 | 1);
        for t in 0..20 {
            let cut = 1 + g.below(m_rows - 1);
            let a = ledger_of(&phi_i, &tg, 0, cut);
            let p = std::env::temp_dir().join(format!("qualify-lr-{}-{t}.fll", std::process::id()));
            a.save(d, v, p.to_str().unwrap()).unwrap();
            drop(a);
            let (mut back, d2, v2) = Ledger::load(p.to_str().unwrap()).unwrap();
            std::fs::remove_file(&p).ok();
            let rest = ledger_of(&phi_i, &tg, cut, m_rows);
            back.merge(&rest);
            if d2 != d || v2 != v || back.signature().to_bits() != whole.signature().to_bits() {
                bad += 1;
            }
        }
        Out::Measured(bad as f64, "20 random cuts: fold the prefix, save (FLL2), drop, load, fold the rest, merge; signature bitwise equal to the single fold (integer features)".into())
    });

    // Controls: the equivalence checks above must be able to fail. Drop one shard (or fold one twice) and each family's
    // own instrument has to notice.
    s.run(
        "fold",
        "controls_detect_a_dropped_or_doubled_shard",
        "mutations detected (of 4)",
        Tol::AtLeast(4.0),
        || {
            let mut notes = Vec::new();
            let mut hit = 0;
            let quarter = [(0, 1500), (1500, 3000), (3000, 4500), (4500, n)];
            let mut c = CountLM::new(order);
            for &(a, b) in quarter.iter().filter(|r| r.0 != 1500) {
                let mut m = CountLM::new(order);
                m.fold_range(&text, a, b);
                c.merge(&m);
            }
            let d1 = !counts_equal(&c, &single) && c.signature() != sig0;
            let mut t = TokenCountLM::new(order, 256);
            for &(a, b) in quarter.iter().filter(|r| r.0 != 1500) {
                let mut m = TokenCountLM::new(order, 256);
                m.fold_ranges_par_bytes(&text, &[(a, b)]);
                t.merge(&m);
            }
            let d2 = t.signature() != tsig0;
            let mut f = build(&xi, &yi, 0, rows);
            f.merge(&build(&xi, &yi, 0, 20));
            let whole = build(&xi, &yi, 0, rows);
            let d3 = f
                .drag()
                .iter()
                .zip(whole.drag())
                .any(|(p, q)| p.to_bits() != q.to_bits());
            let mut l = ledger_of(&phi_i, &tg, 0, m_rows);
            l.merge(&ledger_of(&phi_i, &tg, 0, 10));
            let d4 =
                l.signature().to_bits() != ledger_of(&phi_i, &tg, 0, m_rows).signature().to_bits();
            for (ok, what) in [
                (d1, "CountLM shard dropped"),
                (d2, "TokenCountLM shard dropped"),
                (d3, "FoldTrainer rows doubled"),
                (d4, "Ledger rows doubled"),
            ] {
                hit += usize::from(ok);
                notes.push(format!(
                    "{what}: {}",
                    if ok { "detected" } else { "MISSED" }
                ));
            }
            Out::Measured(hit as f64, notes.join("; "))
        },
    );
}
