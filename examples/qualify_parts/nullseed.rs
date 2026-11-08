//! Checks 1-5 for the gradient trainer (family A: `modelfold::arch::nullseed::core::NullSeed`, the trainer
//! `examples/gradient_bytes.rs` drives): causal masking and the target shift, the numerical gradient check,
//! tiny-batch overfit, gradient-accumulation weighting, and reference-versus-optimised parity.
//!
//! The trainer's `forward`/`backward` are private, so everything here goes through the public surface:
//! `hidden` (the final-norm states), `eval_loss`, and `step` (whose `Work::grad` is the raw gradient once the
//! global-norm clip is switched off with `NS_CLIP=0` and the learning rate is 0).

use super::harness::{l2_rel, l2_rel32, max_ulp, Out, Suite, Tol};
use super::reference;
use modelfold::arch::nullseed::core::{gemm_nt, Mode, NullSeed, NullSeedCfg, Rng, Work};

// ── tolerances (each says why it is the number it is) ─────────────────────────────────────────────────────────

/// Causality is a structural property of the compute graph, not of rounding: the same batch shape runs the same
/// kernels over the same row blocks, so an earlier position's bits cannot depend on a later token. Any nonzero
/// distance means information flowed backwards (a mask bug), not noise.
const CAUSAL_ULP: f64 = 0.0;
/// Trainer loss versus the f64 reference loss on one batch (nats). The f32 forward rounds at ~6e-8 per op over
/// ~60 ops and the loss averages `m` rows in f64: measured gaps are 5e-9..4e-8 in both builds, so 1e-6 is >25x
/// that and 1e4x smaller than the loss shift a one-token target misalignment causes (the control below).
const LOSS_TOL: f64 = 1e-6;
/// Smallest loss gap a deliberately misaligned target must show against the reference for the shift check to
/// have any power (otherwise equality with the reference would prove nothing). Measured gaps are 0.02 and 0.07.
const SHIFT_CONTROL_MIN_GAP: f64 = 1e-3;
/// Per-tensor `‖g_analytic(f32) − g_fd(f64)‖ / ‖g‖` bound. The f64 central difference (eps 1e-5) is exact to
/// ~1e-9, so the gap is the f32 backward's rounding alone: measured 2.4e-7..3.7e-7 in both builds. 1e-4 keeps
/// >250x headroom for that and still trips on a 0.2% error in any single backward term (the mutation control
/// > below injects one into every tensor in turn and requires the check to see it).
const GRAD_L2_TOL: f64 = 1e-4;
/// Size of the error the mutation control injects into each tensor's gradient. Must exceed `GRAD_L2_TOL` by 2x
/// after the norm-relative scaling (a uniform 0.2% scale error reads as ~2e-3).
const GRAD_MUTANT_SCALE: f64 = 1.002;
/// Worst single-coordinate `|g − g_fd| / max|g_fd|` within a tensor. Coordinates near zero have no relative
/// scale of their own, so the scale is the tensor's largest gradient. Measured 4.5e-7..4.8e-7; 1e-3 is looser
/// than the norm bound because one coordinate has no averaging.
const GRAD_ELEM_TOL: f64 = 1e-3;
/// Secondary, f32-forward finite difference (eps 1e-2, the in-crate gate's method). Its noise is the f32 loss
/// rounding (~1e-7) over `2·eps` plus O(eps²) truncation: measured 0.011 (target-cpu) and 0.025 (default flags)
/// on 68 sampled parameters. 5e-2 is ~2x the worst; the f64 checks above are the binding ones.
const GRAD_F32_FD_TOL: f64 = 5e-2;
/// STE routing is the same arithmetic on the same operands, so it must be bit-identical.
const STE_ULP: f64 = 0.0;
/// Final-loss target of the memorisation check (nats; `ln 11 = 2.40` at init). 0.05 means the true next token
/// carries ~95% of the mass on average: it cannot be reached unless every embedding, attention, MLP and head
/// gradient is doing its job on a 32-token set.
const OVERFIT_LOSS: f64 = 0.05;
/// Step budget for it. AdamW at lr 1e-2 reaches the target in 30 steps (measured); 600 is generous on purpose so
/// the check fails on a broken optimiser or gradient, not on a slow seed.
const OVERFIT_MAX_STEPS: f64 = 600.0;
/// Held-out loss on the deterministic successor pattern (`s[t+1] = s[t]+3 mod V`): 0.05 nats, same reasoning
/// (measured 9e-4).
const PATTERN_HELDOUT_LOSS: f64 = 0.05;
/// Token-weighted combination of microbatch gradients versus the one-batch gradient: f32 summation order
/// differs between the two; measured 1.4e-7, so 1e-5 is ~70x headroom and ~4 decades below the microbatch-mean
/// error the control exhibits (0.44).
const ACCUM_L2_TOL: f64 = 1e-5;
/// The microbatch-mean (wrong) weighting must differ from the one-batch gradient by at least this much on the
/// unequal split, or the case does not distinguish token weighting from microbatch weighting.
const ACCUM_CONTROL_MIN_GAP: f64 = 1e-2;
/// f32 logits of the trainer (target-cpu build or not) versus the f64 reference, as `max|Δ| / max(max|ref|, 1)`.
/// Measured 1.6e-7 (target-cpu) and 2.0e-7 (default flags) over 3 geometries and 2 modes: the f32 matmul chains
/// accumulate ~sqrt(k)·6e-8 per layer. 1e-5 is ~50x that.
const PARITY_LOGIT_TOL: f64 = 1e-5;
/// Loss gap versus the reference over the same batches (nats); measured 4e-8.
const PARITY_LOSS_TOL: f64 = 1e-6;
/// Optimised build versus default-flags build on the same inputs (logits, loss and raw gradient): same f32
/// arithmetic up to FMA contraction and the summation order of the dot kernels, so it can only be
/// rounding-sized; measured 1.5e-7.
const CROSS_BUILD_TOL: f64 = 1e-5;
/// A leaky model learns the unpredictable next token and falls below the entropy floor `ln V`; sampling noise on
/// ~2k fresh tokens is ~0.01 nats, so 0.05 is ~4 sigma. (Measured: 0 nats below the floor.)
const LEAK_BELOW_FLOOR_TOL: f64 = 0.05;

// ── shared helpers ────────────────────────────────────────────────────────────────────────────────────────

/// The tiny geometry every numerical check uses: 2 layers, 2 heads, 16 wide, 8 positions, 11 tokens, +B head
/// bias on (so every tensor type in the layout has a gradient to check). 6 735 parameters.
pub fn tiny_cfg() -> NullSeedCfg {
    NullSeedCfg {
        vocab: 11,
        n_layer: 2,
        n_head: 2,
        n_embd: 16,
        block: 8,
        has_bias: true,
    }
}

/// Width 20 is not a multiple of the 8-lane kernel, so the scalar tail loops of `dot`/`dot4`/`axpy` run.
fn tail_cfg() -> NullSeedCfg {
    NullSeedCfg {
        vocab: 13,
        n_layer: 2,
        n_head: 2,
        n_embd: 20,
        block: 6,
        has_bias: false,
    }
}

/// Wide enough that the vector kernels run many 8-lane chunks (k = 256 in the MLP down projection).
fn mid_cfg() -> NullSeedCfg {
    NullSeedCfg {
        vocab: 64,
        n_layer: 3,
        n_head: 4,
        n_embd: 64,
        block: 32,
        has_bias: true,
    }
}

/// `NS_CLIP` and `NS_OPT` are process-global env reads inside `step`; pin them so a caller's environment cannot
/// change what is measured. `clip = None` is the trainer's default (global-norm 1.0).
pub fn set_env(clip: Option<&str>) {
    match clip {
        Some(c) => std::env::set_var("NS_CLIP", c),
        None => std::env::remove_var("NS_CLIP"),
    }
    std::env::set_var("NS_OPT", "adamw");
    std::env::remove_var("NS_GPU");
}

pub fn rand_tokens(rng: &mut Rng, n: usize, v: usize) -> Vec<usize> {
    (0..n).map(|_| rng.below(v)).collect()
}

/// The raw loss and parameter gradient of one batch at parameters `p`: a fresh model, one `step` at lr 0 with
/// the clip off (lr 0 leaves `p` untouched; the moments it updates belong to the throwaway model).
pub fn raw_grad(
    cfg: NullSeedCfg,
    mode: Mode,
    p: &[f32],
    idx: &[usize],
    tgt: &[usize],
) -> (f64, Vec<f32>) {
    set_env(Some("0"));
    let mut m = NullSeed::new(cfg, mode, 1);
    m.p.copy_from_slice(p);
    let mut w = Work::new(&cfg, idx.len() / cfg.block);
    let loss = m.step(&mut w, idx, tgt, 0.0);
    assert!(m.p == p, "lr 0 must not move the parameters");
    (loss, w.grad.clone())
}

/// Final-norm states `[m, C]` through the trainer's own forward (after the per-step dequant refresh).
fn hidden_of(m: &mut NullSeed, w: &mut Work, idx: &[usize]) -> Vec<f32> {
    m.refresh();
    m.hidden(w, idx).to_vec()
}

/// Logits `[m, V]` from those states with the trainer's own head kernel (`gemm_nt`) and bias.
fn logits_of(m: &NullSeed, hf: &[f32]) -> Vec<f32> {
    let cfg = m.cfg;
    let (c, v) = (cfg.n_embd, cfg.vocab);
    let rows = hf.len() / c;
    let mut lg = vec![0f32; rows * v];
    gemm_nt(
        hf,
        &m.deq[cfg.head_off()..cfg.head_off() + v * c],
        &mut lg,
        rows,
        v,
        c,
    );
    if cfg.has_bias {
        for r in 0..rows {
            for j in 0..v {
                lg[r * v + j] += m.deq[cfg.bias_off() + j];
            }
        }
    }
    lg
}

/// `(x, y)` for windows of `block` tokens starting at `starts`, built exactly as `gradient_bytes` builds its
/// batches: `x = seq[i..i+block]`, `y = seq[i+1..i+1+block]` (the one-token shift).
fn window_xy(seq: &[usize], starts: &[usize], block: usize) -> (Vec<usize>, Vec<usize>) {
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for &i in starts {
        x.extend_from_slice(&seq[i..i + block]);
        y.extend_from_slice(&seq[i + 1..i + 1 + block]);
    }
    (x, y)
}

/// Named flat-parameter ranges of the layout, one per tensor (per layer where it repeats).
fn tensor_ranges(cfg: &NullSeedCfg) -> Vec<(String, usize, usize)> {
    let c = cfg.n_embd;
    let mut r = vec![
        (
            "tok".to_string(),
            cfg.tok_off(),
            cfg.tok_off() + cfg.vocab * c,
        ),
        (
            "pos".to_string(),
            cfg.pos_off(),
            cfg.pos_off() + cfg.block * c,
        ),
    ];
    for l in 0..cfg.n_layer {
        let (g1, g2, qkv, proj, up, down) = cfg.loff(l);
        r.push((format!("l{l}.g1"), g1, g1 + c));
        r.push((format!("l{l}.g2"), g2, g2 + c));
        r.push((format!("l{l}.qkv"), qkv, qkv + 3 * c * c));
        r.push((format!("l{l}.proj"), proj, proj + c * c));
        r.push((format!("l{l}.up"), up, up + 4 * c * c));
        r.push((format!("l{l}.down"), down, down + 4 * c * c));
    }
    r.push(("gf".to_string(), cfg.gf_off(), cfg.gf_off() + c));
    r.push((
        "head".to_string(),
        cfg.head_off(),
        cfg.head_off() + cfg.vocab * c,
    ));
    if cfg.has_bias {
        r.push((
            "bias".to_string(),
            cfg.bias_off(),
            cfg.bias_off() + cfg.vocab,
        ));
    }
    r
}

// ── check 1: causal masking and the one-token target shift ───────────────────────────────────────────────────

pub fn causal(s: &mut Suite) {
    let cfg = tiny_cfg();
    let (t_len, v) = (cfg.block, cfg.vocab);
    let bsz = 3;

    // (a) change a FUTURE token; every earlier position's states and logits are bit-identical.
    // (b) change another sequence of the batch; this sequence is bit-identical.
    let mut rng = Rng(0xca05a1 | 1);
    let base: Vec<usize> = rand_tokens(&mut rng, bsz * t_len, v);
    let mut m = NullSeed::new(cfg, Mode::Fp, 7);
    let mut w = Work::new(&cfg, bsz);
    let hf0 = hidden_of(&mut m, &mut w, &base);
    let lg0 = logits_of(&m, &hf0);
    let c = cfg.n_embd;

    s.run("causal", "future_token_invariance", "ulp", Tol::AtMost(CAUSAL_ULP), || {
        let (mut worst, mut cases, mut insensitive) = (0u64, 0usize, 0usize);
        for b in 0..bsz {
            for t0 in 1..t_len {
                for whole_suffix in [false, true] {
                    let mut idx = base.clone();
                    let hi = if whole_suffix { t_len } else { t0 + 1 };
                    for t in t0..hi {
                        idx[b * t_len + t] = (idx[b * t_len + t] + 1 + t) % v;
                    }
                    let hf = hidden_of(&mut m, &mut w, &idx);
                    let lg = logits_of(&m, &hf);
                    cases += 1;
                    for r in 0..bsz * t_len {
                        let (rb, rt) = (r / t_len, r % t_len);
                        if rb == b && rt < t0 {
                            worst = worst
                                .max(max_ulp(&hf[r * c..(r + 1) * c], &hf0[r * c..(r + 1) * c]))
                                .max(max_ulp(&lg[r * v..(r + 1) * v], &lg0[r * v..(r + 1) * v]));
                        }
                    }
                    // sensitivity control: the changed position itself must move, or the test is vacuous
                    let r = b * t_len + t0;
                    if max_ulp(&hf[r * c..(r + 1) * c], &hf0[r * c..(r + 1) * c]) == 0 {
                        insensitive += 1;
                    }
                }
            }
        }
        let d = format!(
            "{cases} perturbations (single future token and whole suffix, every sequence, every cut), states and logits of all earlier positions compared; {insensitive} perturbations left the changed position itself unmoved"
        );
        if insensitive > 0 {
            Out::Fail(worst as f64, format!("vacuous: {d}"))
        } else {
            Out::Measured(worst as f64, d)
        }
    });

    s.run(
        "causal",
        "batch_row_independence",
        "ulp",
        Tol::AtMost(CAUSAL_ULP),
        || {
            let mut worst = 0u64;
            for b in 0..bsz {
                let mut idx = base.clone();
                for t in 0..t_len {
                    idx[b * t_len + t] = (idx[b * t_len + t] + 3 + t) % v;
                }
                let hf = hidden_of(&mut m, &mut w, &idx);
                for r in 0..bsz * t_len {
                    if r / t_len != b {
                        worst =
                            worst.max(max_ulp(&hf[r * c..(r + 1) * c], &hf0[r * c..(r + 1) * c]));
                    }
                }
            }
            Out::Measured(
                worst as f64,
                "each sequence rewritten in turn; the other sequences' states compared".into(),
            )
        },
    );

    // (c) the loss target at position t is token t+1: the trainer's loss on a window batch equals the f64
    // reference loss with y = seq[i+1..], and a misaligned target (y = x, or shifted by 2) is far from it.
    s.run("causal", "target_is_next_token", "nats", Tol::AtMost(LOSS_TOL), || {
        let mut rng = Rng(0x7a2 | 1);
        let seq = rand_tokens(&mut rng, 64, v);
        let starts = [3usize, 21, 40];
        let (x, y) = window_xy(&seq, &starts, t_len);
        let y_same = x.clone();
        let y2: Vec<usize> = starts
            .iter()
            .flat_map(|&i| seq[i + 2..i + 2 + t_len].to_vec())
            .collect();
        let mut m = NullSeed::new(cfg, Mode::Fp, 11);
        let mut w = Work::new(&cfg, starts.len());
        m.refresh();
        let got = m.eval_loss(&mut w, &x, &y);
        let p = reference::to_f64(&m.p);
        let want = reference::loss(&cfg, &p, &x, &y);
        let gap0 = (reference::loss(&cfg, &p, &x, &y_same) - want).abs();
        let gap2 = (reference::loss(&cfg, &p, &x, &y2) - want).abs();
        let dev = (got - want).abs();
        let d = format!("trainer {got:.7} vs reference {want:.7}; misaligned-target control gaps {gap0:.3} (y=x) and {gap2:.3} (y shifted by 2), required >= {SHIFT_CONTROL_MIN_GAP}");
        if gap0.min(gap2) < SHIFT_CONTROL_MIN_GAP {
            Out::Fail(dev, format!("control has no power: {d}"))
        } else {
            Out::Measured(dev, d)
        }
    });

    // The shift is built by the caller, not the trainer: pin the text of gradient_bytes' builders so a change to
    // them forces a re-audit of this check.
    s.run("causal", "gradient_bytes_batch_builders_shift_by_one", "missing patterns", Tol::AtMost(0.0), || {
        let src = include_str!("../gradient_bytes.rs");
        // each requirement is a list of acceptable spellings (the scorer has had two: whole windows and strided windows)
        let need: [&[&str]; 4] = [
            &["x.extend_from_slice(&train[i..i + cfg.block]);"],
            &["y.extend_from_slice(&train[i + 1..i + 1 + cfg.block]);"],
            &["g.below(train.len() - cfg.block - 1)"],
            &[
                "y.extend_from_slice(&text[s + 1..s + 1 + block]);",
                "y.extend_from_slice(&text[win.start + 1..win.start + 1 + block]);",
            ],
        ];
        let missing: Vec<String> = need
            .iter()
            .filter(|alts| !alts.iter().any(|p| src.contains(p)))
            .map(|alts| alts[0].to_string())
            .collect();
        let d = if missing.is_empty() {
            "train and score builders both pair x = w[i..i+B] with y = w[i+1..i+1+B]; the start bound keeps i+1+B inside the slice (source-text assertion on examples/gradient_bytes.rs)".to_string()
        } else {
            format!("builder text changed, re-audit the shift: missing {missing:?}")
        };
        Out::Measured(missing.len() as f64, d)
    });

    // Training-side leak probe: on iid uniform tokens the next token is unpredictable, so a model that
    // cannot see the future cannot get below ln V on fresh data. If a future token (or the target itself)
    // were visible it would. The positive control shows the probe can see a leak at all.
    let lnv = (v as f64).ln();
    let leak = |copy_task: bool| -> f64 {
        set_env(None);
        let lcfg = NullSeedCfg {
            n_embd: 32,
            block: 16,
            ..cfg
        };
        let mut m = NullSeed::new(lcfg, Mode::Fp, 5);
        let bs = 8;
        let mut w = Work::new(&lcfg, bs);
        let mut g = Rng(0x1ea6 | 1);
        let batch = |g: &mut Rng| {
            let mut x = Vec::new();
            let mut y = Vec::new();
            for _ in 0..bs {
                let seq = rand_tokens(g, lcfg.block + 1, v);
                x.extend_from_slice(&seq[..lcfg.block]);
                if copy_task {
                    y.extend_from_slice(&seq[..lcfg.block]);
                } else {
                    y.extend_from_slice(&seq[1..]);
                }
            }
            (x, y)
        };
        for _ in 0..500 {
            let (x, y) = batch(&mut g);
            m.step(&mut w, &x, &y, 3e-3);
        }
        m.refresh();
        let mut tot = 0f64;
        for _ in 0..16 {
            let (x, y) = batch(&mut g);
            tot += m.eval_loss(&mut w, &x, &y);
        }
        tot / 16.0
    };
    s.run("causal", "no_leak_on_unpredictable_data", "nats below ln V", Tol::AtMost(LEAK_BELOW_FLOOR_TOL), || {
        let nll = leak(false);
        let below = (lnv - nll).max(0.0);
        Out::Measured(below, format!("held-out loss {nll:.4} on iid uniform tokens after 500 steps; entropy floor ln {v} = {lnv:.4}"))
    });
    s.run("causal", "leak_probe_positive_control", "nats", Tol::AtMost(lnv - 1.0), || {
        let nll = leak(true);
        Out::Measured(nll, format!("target = the visible input token (an injected leak): held-out loss {nll:.4}, must fall more than 1.0 nat below ln V = {lnv:.4} for the probe to be able to see a leak"))
    });

    // Masked / padded positions. The trainer has no mask: ce_fwd_bwd averages every one of the m rows.
    s.run("causal", "masked_positions_zero_loss", "", Tol::AtMost(0.0), || {
        let mut rng = Rng(0x3a5c | 1);
        let (x, y) = (rand_tokens(&mut rng, 2 * t_len, v), rand_tokens(&mut rng, 2 * t_len, v));
        let p = NullSeed::new(cfg, Mode::Fp, 3).p;
        let (l0, g0) = raw_grad(cfg, Mode::Fp, &p, &x, &y);
        let mut y2 = y.clone();
        y2[5] = (y2[5] + 1) % v; // the "padded" position's target token changed
        let (l1, g1) = raw_grad(cfg, Mode::Fp, &p, &x, &y2);
        Out::NotRun(format!(
            "NullSeed has no loss mask or ignore-index: every one of the m rows enters the mean. Measured: changing ONE target token moved the loss by {:.3e} and the gradient by {:.3e} (norm-relative), so a padded position WOULD be trained on. gradient_bytes never pads (fixed windows, trailing partial window dropped), so nothing wrong happens today; any caller that pads needs a mask added to ce_fwd_bwd first",
            (l1 - l0).abs(),
            l2_rel32(&g0, &g1)
        ))
    });
}

// ── check 2: numerical gradient check ────────────────────────────────────────────────────────────────────────

pub fn grad(s: &mut Suite) {
    let cfg = tiny_cfg();
    let bsz = 2;
    let mut rng = Rng(0x6ad | 1);
    let idx = rand_tokens(&mut rng, bsz * cfg.block, cfg.vocab);
    let tgt = rand_tokens(&mut rng, bsz * cfg.block, cfg.vocab);
    let m0 = NullSeed::new(cfg, Mode::Fp, 0xabc);
    let (loss, g) = raw_grad(cfg, Mode::Fp, &m0.p, &idx, &tgt);

    // Central differences in f64 of the reference loss, over EVERY parameter.
    let p64 = reference::to_f64(&m0.p);
    let eps = 1e-5;
    let mut fd = vec![0f64; p64.len()];
    let mut scratch = p64.clone();
    for i in 0..p64.len() {
        scratch[i] = p64[i] + eps;
        let lp = reference::loss(&cfg, &scratch, &idx, &tgt);
        scratch[i] = p64[i] - eps;
        let lm = reference::loss(&cfg, &scratch, &idx, &tgt);
        scratch[i] = p64[i];
        fd[i] = (lp - lm) / (2.0 * eps);
    }
    let g64: Vec<f64> = g.iter().map(|&x| f64::from(x)).collect();
    let ranges = tensor_ranges(&cfg);

    s.run(
        "grad",
        "reference_loss_matches_trainer_loss",
        "nats",
        Tol::AtMost(LOSS_TOL),
        || {
            Out::Measured(
                (reference::loss(&cfg, &p64, &idx, &tgt) - loss).abs(),
                "the f64 function being differentiated is the function the trainer minimises"
                    .into(),
            )
        },
    );

    s.run("grad", "all_params_l2_vs_f64_central_difference", "rel L2", Tol::AtMost(GRAD_L2_TOL), || {
        let mut rows: Vec<(f64, String)> = ranges
            .iter()
            .map(|(n, lo, hi)| (l2_rel(&g64[*lo..*hi], &fd[*lo..*hi]), n.clone()))
            .collect();
        rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let worst = if rows.iter().any(|r| r.0.is_nan()) { f64::NAN } else { rows[0].0 };
        Out::Measured(
            worst,
            format!(
                "{} parameters in {} tensors (embedding tok/pos, rmsnorm g1/g2/gf, attention qkv/proj, MLP up/down incl. silu, head, bias), eps 1e-5 f64; worst three: {}",
                p64.len(),
                ranges.len(),
                rows.iter().take(3).map(|(e, n)| format!("{n} {e:.2e}")).collect::<Vec<_>>().join(", ")
            ),
        )
    });

    s.run(
        "grad",
        "all_params_elementwise_vs_f64_central_difference",
        "rel to tensor max",
        Tol::AtMost(GRAD_ELEM_TOL),
        || {
            let mut worst = 0f64;
            let mut at = String::new();
            for (n, lo, hi) in &ranges {
                let scale = fd[*lo..*hi]
                    .iter()
                    .fold(0f64, |a, &b| a.max(b.abs()))
                    .max(1e-12);
                for i in *lo..*hi {
                    let e = (g64[i] - fd[i]).abs() / scale;
                    if e.is_nan() {
                        return Out::Fail(f64::NAN, format!("NaN at {n}[{}]", i - lo));
                    }
                    if e > worst {
                        worst = e;
                        at = format!("{n}[{}]", i - lo);
                    }
                }
            }
            Out::Measured(
                worst,
                format!("worst coordinate {at}; scale is each tensor's largest |gradient|"),
            )
        },
    );

    // Mutation control: a 1% error injected into any one tensor's gradient must be flagged by the L2 criterion.
    s.run("grad", "detects_a_0p2_percent_error_in_every_tensor", "min rel L2 of mutant", Tol::AtLeast(2.0 * GRAD_L2_TOL), || {
        let mut least = f64::INFINITY;
        let mut which = String::new();
        for (n, lo, hi) in &ranges {
            let mutant: Vec<f64> = g64[*lo..*hi].iter().map(|&x| x * GRAD_MUTANT_SCALE).collect();
            let e = l2_rel(&mutant, &fd[*lo..*hi]);
            if e < least {
                least = e;
                which = n.clone();
            }
        }
        Out::Measured(least, format!("scaling one tensor's analytic gradient by 1.002 and re-judging; weakest detection is {which}"))
    });

    // f32 finite differences through the trainer's own forward, a sample per tensor (the in-crate gate's method).
    s.run("grad", "f32_forward_finite_difference_sample", "rel", Tol::AtMost(GRAD_F32_FD_TOL), || {
        set_env(None);
        let mut m = NullSeed::new(cfg, Mode::Fp, 0xabc);
        let mut w = Work::new(&cfg, bsz);
        let eps32 = 1e-2f32;
        let mut worst = 0f64;
        let mut n = 0usize;
        let mut pr = Rng(0xfd | 1);
        for (_, lo, hi) in &ranges {
            for _ in 0..4 {
                let i = lo + pr.below(hi - lo);
                let orig = m.p[i];
                m.p[i] = orig + eps32;
                m.refresh();
                let lp = m.eval_loss(&mut w, &idx, &tgt);
                m.p[i] = orig - eps32;
                m.refresh();
                let lm = m.eval_loss(&mut w, &idx, &tgt);
                m.p[i] = orig;
                let f = (lp - lm) / (2.0 * f64::from(eps32));
                let a = f64::from(g[i]);
                let rel = (f - a).abs() / f.abs().max(a.abs()).max(1e-4);
                if rel.is_nan() {
                    return Out::Fail(f64::NAN, format!("NaN at flat index {i}"));
                }
                worst = worst.max(rel);
                n += 1;
            }
        }
        Out::Measured(worst, format!("{n} sampled parameters (4 per tensor), f32 forward, eps 1e-2, failure = relative error above the bound"))
    });

    // STE: in Ternary mode the gradient lands on the float shadow and equals the Fp gradient at the dequantised
    // weights, bit for bit (dX flows through the dequant, dW is exact at the forward's operands).
    s.run("grad", "ternary_ste_gradient_is_fp_gradient_at_dequant", "ulp", Tol::AtMost(STE_ULP), || {
        set_env(None);
        let mut mt = NullSeed::new(cfg, Mode::Ternary, 0xabc);
        mt.refresh();
        let deq = mt.deq.clone();
        let (lt, gt) = raw_grad(cfg, Mode::Ternary, &mt.p, &idx, &tgt);
        let (lf, gf) = raw_grad(cfg, Mode::Fp, &deq, &idx, &tgt);
        let u = max_ulp(&gt, &gf).max(if lt.to_bits() == lf.to_bits() { 0 } else { 1 });
        Out::Measured(u as f64, "ternary-mode gradient at p vs fp-mode gradient at p := dequant(p); loss and every gradient coordinate compared. Not covered: int4/a8 (no derivative to difference; same routing code)".into())
    });
}

// ── check 3: tiny-batch overfit ──────────────────────────────────────────────────────────────────────────────

pub fn overfit(s: &mut Suite) {
    let cfg = tiny_cfg();
    let v = cfg.vocab;
    s.run("overfit", "memorise_four_sequences", "steps to loss <= 0.05", Tol::AtMost(OVERFIT_MAX_STEPS), || {
        set_env(None);
        let mut rng = Rng(0x0f17 | 1);
        let bs = 4;
        let idx = rand_tokens(&mut rng, bs * cfg.block, v);
        let tgt = rand_tokens(&mut rng, bs * cfg.block, v);
        let mut m = NullSeed::new(cfg, Mode::Fp, 21);
        let mut w = Work::new(&cfg, bs);
        let first = m.step(&mut w, &idx, &tgt, 1e-2);
        let mut hit = None;
        let mut last = first;
        for step in 2..=OVERFIT_MAX_STEPS as usize {
            last = m.step(&mut w, &idx, &tgt, 1e-2);
            if hit.is_none() && last <= OVERFIT_LOSS {
                hit = Some(step);
            }
        }
        let d = format!(
            "{} target tokens, AdamW lr 1e-2, clip 1.0 (the trainer default): loss {first:.3} at step 1, {last:.4} at step {}",
            bs * cfg.block,
            OVERFIT_MAX_STEPS as usize
        );
        match hit {
            Some(h) => Out::Measured(h as f64, d),
            None => Out::Fail(f64::INFINITY, format!("never reached 0.05: {d}")),
        }
    });

    s.run("overfit", "learns_deterministic_successor_pattern", "held-out nats", Tol::AtMost(PATTERN_HELDOUT_LOSS), || {
        set_env(None);
        let mut m = NullSeed::new(cfg, Mode::Fp, 22);
        let bs = 8;
        let mut w = Work::new(&cfg, bs);
        let mut g = Rng(0x9a77 | 1);
        let batch = |g: &mut Rng| {
            let (mut x, mut y) = (Vec::new(), Vec::new());
            for _ in 0..bs {
                let mut t = g.below(v);
                let mut seq = vec![t];
                for _ in 0..cfg.block {
                    t = (t + 3) % v;
                    seq.push(t);
                }
                x.extend_from_slice(&seq[..cfg.block]);
                y.extend_from_slice(&seq[1..]);
            }
            (x, y)
        };
        for _ in 0..300 {
            let (x, y) = batch(&mut g);
            m.step(&mut w, &x, &y, 1e-2);
        }
        m.refresh();
        let mut tot = 0f64;
        for _ in 0..8 {
            let (x, y) = batch(&mut g);
            tot += m.eval_loss(&mut w, &x, &y);
        }
        Out::Measured(tot / 8.0, "s[t+1] = s[t]+3 mod 11 from random starts, 300 steps; scored on fresh starts (ln 11 = 2.398 at chance)".into())
    });
}

// ── check 4: gradient-accumulation equivalence ───────────────────────────────────────────────────────────────

/// Token-weighted and microbatch-weighted combinations of the gradients of consecutive microbatches
/// (`sizes` sequences each), against the single-batch gradient.
fn accum_case(
    cfg: NullSeedCfg,
    p: &[f32],
    idx: &[usize],
    tgt: &[usize],
    sizes: &[usize],
) -> (f64, f64, f64) {
    let t = cfg.block;
    let total_seqs: usize = sizes.iter().sum();
    let (lf, gf) = raw_grad(cfg, Mode::Fp, p, idx, tgt);
    let n_tok = (total_seqs * t) as f64;
    let mut gw = vec![0f64; gf.len()];
    let mut gm = vec![0f64; gf.len()];
    let (mut lw, mut lm_) = (0f64, 0f64);
    let mut at = 0usize;
    for &sz in sizes {
        let (l, g) = raw_grad(
            cfg,
            Mode::Fp,
            p,
            &idx[at * t..(at + sz) * t],
            &tgt[at * t..(at + sz) * t],
        );
        let (wt, wm) = ((sz * t) as f64 / n_tok, 1.0 / sizes.len() as f64);
        for (i, &x) in g.iter().enumerate() {
            gw[i] += wt * f64::from(x);
            gm[i] += wm * f64::from(x);
        }
        lw += wt * l;
        lm_ += wm * l;
        at += sz;
    }
    let gfull: Vec<f64> = gf.iter().map(|&x| f64::from(x)).collect();
    let dev_tok = l2_rel(&gfull, &gw).max((lw - lf).abs() / lf.abs());
    let dev_mean = l2_rel(&gfull, &gm).max((lm_ - lf).abs() / lf.abs());
    (dev_tok, dev_mean, (lm_ - lf).abs() / lf.abs())
}

pub fn accum(s: &mut Suite) {
    let cfg = tiny_cfg();
    let mut rng = Rng(0xacc | 1);
    let bs = 4;
    let idx = rand_tokens(&mut rng, bs * cfg.block, cfg.vocab);
    let tgt = rand_tokens(&mut rng, bs * cfg.block, cfg.vocab);
    let p = NullSeed::new(cfg, Mode::Fp, 31).p;

    s.run("accum", "token_weighted_microbatches_equal_one_batch", "rel L2 / rel loss", Tol::AtMost(ACCUM_L2_TOL), || {
        let (even_tok, even_mean, _) = accum_case(cfg, &p, &idx, &tgt, &[2, 2]);
        let (uneven_tok, _, _) = accum_case(cfg, &p, &idx, &tgt, &[1, 3]);
        let (many_tok, _, _) = accum_case(cfg, &p, &idx, &tgt, &[1, 1, 2]);
        Out::Measured(
            even_tok.max(uneven_tok).max(many_tok),
            format!(
                "weights n_k/N over microbatch gradients of splits [2,2], [1,3], [1,1,2] of a 4-sequence batch (each call's loss is the mean over its own tokens); equal split microbatch-weighted gap {even_mean:.1e} (equal sizes: both weightings agree)"
            ),
        )
    });

    s.run("accum", "microbatch_mean_differs_on_unequal_split", "rel L2", Tol::AtLeast(ACCUM_CONTROL_MIN_GAP), || {
        let (_, mean_dev, loss_dev) = accum_case(cfg, &p, &idx, &tgt, &[1, 3]);
        Out::Measured(mean_dev, format!("control: weighting [1,3] microbatches 1/2 each (the common accumulation bug) is off by {mean_dev:.2e} in gradient and {loss_dev:.2e} in loss, so the case separates token from microbatch weighting"))
    });

    s.not_run(
        "accum",
        "trainer_accumulation_entry_point",
        "NullSeed::step zeroes the gradient, clips and applies AdamW in one call; there is no accumulate-then-apply API, so the implementation can be neither token- nor microbatch-weighted: K-microbatch training does not exist in this trainer. What was verified is the math a future implementation must follow (n_k/N weights, per-call mean reduction); the update equivalence (AdamW applied to an accumulated gradient) cannot be exercised without such an entry point. Variable-length sequences within a batch are also unsupported (fixed block, no mask)",
    );
}

// ── check 5: reference versus optimised parity ───────────────────────────────────────────────────────────────

/// One parity case: trainer logits, loss and raw gradient for `(cfg, mode)` on a fixed batch.
pub struct ParityArt {
    pub name: String,
    pub loss: f64,
    pub logits: Vec<f32>,
    pub grad: Vec<f32>,
}

fn parity_arts() -> Vec<(ParityArt, f64, f64)> {
    let mut out = Vec::new();
    for (cname, cfg, bsz) in [
        ("tiny", tiny_cfg(), 2usize),
        ("tail", tail_cfg(), 3),
        ("mid", mid_cfg(), 2),
    ] {
        for mode in [Mode::Fp, Mode::Ternary] {
            let mut rng = Rng(0xbea7 | 1);
            let idx = rand_tokens(&mut rng, bsz * cfg.block, cfg.vocab);
            let tgt = rand_tokens(&mut rng, bsz * cfg.block, cfg.vocab);
            let mut m = NullSeed::new(cfg, mode, 77);
            let mut w = Work::new(&cfg, bsz);
            let hf = hidden_of(&mut m, &mut w, &idx);
            let lg = logits_of(&m, &hf);
            let loss = m.eval_loss(&mut w, &idx, &tgt);
            let p0 = m.p.clone();
            let (_, grad) = raw_grad(cfg, mode, &p0, &idx, &tgt);
            let refp = reference::to_f64(&m.deq);
            let rl = reference::logits(&cfg, &refp, &idx);
            let scale = rl.iter().fold(1f64, |a, &b| a.max(b.abs()));
            let dlog = lg
                .iter()
                .zip(&rl)
                .fold(0f64, |a, (&x, &y)| a.max((f64::from(x) - y).abs()))
                / scale;
            let rloss = reference::loss(&cfg, &refp, &idx, &tgt);
            out.push((
                ParityArt {
                    name: format!("{cname}/{mode:?}"),
                    loss,
                    logits: lg,
                    grad,
                },
                dlog,
                (loss - rloss).abs(),
            ));
        }
    }
    out
}

/// The dump a default-flags build writes and the optimised build reads back: per case, name, loss, logits and
/// gradient as little-endian bits.
pub fn write_dump(path: &str) -> std::io::Result<()> {
    set_env(Some("0"));
    let mut b: Vec<u8> = Vec::new();
    for (a, _, _) in parity_arts() {
        b.extend_from_slice(&(a.name.len() as u32).to_le_bytes());
        b.extend_from_slice(a.name.as_bytes());
        b.extend_from_slice(&a.loss.to_le_bytes());
        for v in [&a.logits, &a.grad] {
            b.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for x in v.iter() {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    std::fs::write(path, b)
}

fn read_dump(path: &str) -> std::io::Result<Vec<ParityArt>> {
    let b = std::fs::read(path)?;
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    let at = std::cell::Cell::new(0usize);
    let take = |n: usize| -> std::io::Result<&[u8]> {
        let s = b
            .get(at.get()..at.get() + n)
            .ok_or_else(|| bad("truncated dump"))?;
        at.set(at.get() + n);
        Ok(s)
    };
    let mut out = Vec::new();
    while at.get() < b.len() {
        let nl = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
        let name = String::from_utf8_lossy(take(nl)?).to_string();
        let loss = f64::from_le_bytes(take(8)?.try_into().unwrap());
        let mut vs: Vec<Vec<f32>> = Vec::new();
        for _ in 0..2 {
            let n = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
            let raw = take(4 * n)?;
            vs.push(
                raw.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            );
        }
        let grad = vs.pop().unwrap();
        let logits = vs.pop().unwrap();
        out.push(ParityArt {
            name,
            loss,
            logits,
            grad,
        });
    }
    Ok(out)
}

pub fn parity(s: &mut Suite, parity_ref: Option<&str>) {
    set_env(Some("0"));
    let arts = parity_arts();
    let kernel = if cfg!(all(target_arch = "x86_64", target_feature = "fma")) {
        "avx2+fma kernels (target-cpu build)"
    } else {
        "portable mul_add fallback kernels (default flags)"
    };
    s.run("parity", "forward_logits_vs_f64_reference", "max|d| / max(|ref|,1)", Tol::AtMost(PARITY_LOGIT_TOL), || {
        let worst = arts.iter().fold(0f64, |a, x| a.max(x.1));
        Out::Measured(
            worst,
            format!(
                "this build runs {kernel}; cases {}: Fp and Ternary on 3 geometries (width 16, width 20 = scalar-tail lanes, width 64 with 3 layers); reference is a plain f64 reimplementation",
                arts.iter().map(|a| a.0.name.as_str()).collect::<Vec<_>>().join(" ")
            ),
        )
    });
    s.run(
        "parity",
        "loss_vs_f64_reference",
        "nats",
        Tol::AtMost(PARITY_LOSS_TOL),
        || {
            Out::Measured(
                arts.iter().fold(0f64, |a, x| a.max(x.2)),
                "same cases".into(),
            )
        },
    );
    match parity_ref {
        None => s.not_run("parity", "optimised_build_vs_default_build", "no --parity-ref FILE given; produce one with a default-flags build: `qualify parity --dump FILE`, then run this suite from the target-cpu build with `--parity-ref FILE`"),
        Some(path) => s.run("parity", "optimised_build_vs_default_build", "max rel L2 (logits, grad) / loss rel", Tol::AtMost(CROSS_BUILD_TOL), || match read_dump(path) {
            Err(e) => Out::Fail(f64::NAN, format!("cannot read {path}: {e}")),
            Ok(theirs) => {
                if theirs.len() != arts.len() {
                    return Out::Fail(f64::NAN, format!("dump has {} cases, this build {}", theirs.len(), arts.len()));
                }
                let mut worst = 0f64;
                for (a, t) in arts.iter().map(|x| &x.0).zip(&theirs) {
                    if a.name != t.name {
                        return Out::Fail(f64::NAN, format!("case order differs: {} vs {}", a.name, t.name));
                    }
                    worst = worst
                        .max(l2_rel32(&a.logits, &t.logits))
                        .max(l2_rel32(&a.grad, &t.grad))
                        .max((a.loss - t.loss).abs() / t.loss.abs().max(1e-12));
                }
                Out::Measured(worst, format!("this build ({kernel}) against the dump at {path}: logits, loss and raw gradient of every case"))
            }
        }),
    }
}
