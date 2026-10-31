//! Check 6: checkpoint/resume equivalence for the gradient trainer. Train N steps uninterrupted; train N/2,
//! serialise everything the trainer owns, reload in a FRESH PROCESS (`qualify __resume_child`), continue the
//! other N/2, and demand the final state match bit for bit. When it does not, the report names the piece.
//!
//! What "everything" is, for a loop like `gradient_bytes`'s:
//!   owned by `NullSeed`   : the float shadow `p`, the AdamW moments `adam_m`/`adam_v`, the step counter `t`
//!                           (`NullSeed::save_state`; `save_nsd` stores none of the last three and quantises `p`)
//!   owned by the loop     : the lr-schedule position (a function of the step), the data RNG state, and the
//!                           data cursor / consumed count (here: draws taken from the RNG)
//! The loop's pieces live in the `Ckpt` below, which is also the file format the child reads.

use super::harness::{fnv64, Out, Suite, Tol};
use super::nullseed::{set_env, tiny_cfg};
use modelfold::arch::nullseed::core::{Mode, NullSeed, Rng, Work};

/// A resumed run must reproduce the uninterrupted one exactly: the trainer is deterministic for a fixed pool
/// width (rows and reductions are owned per task), so any difference is state that was not carried.
const RESUME_DIFF_BYTES: f64 = 0.0;
/// Each ablation (one piece of state dropped) must change the result in at least this many state bytes, or the
/// piece is not actually exercised by the loop and the exact-resume check above would not need it.
const ABLATION_MIN_DIFF_BYTES: f64 = 1.0;

const TOTAL_STEPS: usize = 40;
const KILL_AT: usize = 20;
const HORIZON: usize = TOTAL_STEPS;
const BATCH: usize = 4;
const BASE_LR: f32 = 3e-3;
const WARM: usize = 10;

/// A byte-level corpus with structure to learn, tokens in `0..vocab`.
fn corpus(vocab: usize) -> Vec<usize> {
    let mut g = Rng(0xc0de | 1);
    let mut prev = 0usize;
    (0..4000)
        .map(|_| {
            prev = (prev * 3 + g.below(3)) % vocab;
            prev
        })
        .collect()
}

/// `gradient_bytes`'s schedule, step-indexed: linear warmup then cosine to 10% over the planned horizon.
fn lr_at(step: usize) -> f32 {
    let prog = (step as f64 / HORIZON as f64).min(1.0);
    let cos = 0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
    BASE_LR * (cos as f32) * ((step + 1).min(WARM) as f32 / WARM as f32)
}

/// Everything the training loop owns besides the model.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopState {
    /// Steps completed; the lr schedule is a function of this.
    pub step: u64,
    /// The data RNG's state (`Rng.0`).
    pub rng: u64,
    /// RNG draws consumed so far (the data cursor: window `k` is draw `k`).
    pub draws: u64,
}

/// One checkpoint file: the loop state, then the trainer state blob, then an FNV-1a 64 over both.
pub struct Ckpt {
    pub lp: LoopState,
    pub model: Vec<u8>,
}

impl Ckpt {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = b"QCK1".to_vec();
        for v in [
            self.lp.step,
            self.lp.rng,
            self.lp.draws,
            self.model.len() as u64,
        ] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&self.model);
        let h = fnv64(&b);
        b.extend_from_slice(&h.to_le_bytes());
        b
    }
    pub fn from_bytes(b: &[u8]) -> Result<Ckpt, String> {
        if b.len() < 44 || &b[..4] != b"QCK1" {
            return Err("not a QCK1 checkpoint".into());
        }
        let (body, tail) = b.split_at(b.len() - 8);
        if fnv64(body).to_le_bytes() != tail {
            return Err("QCK1 checksum mismatch".into());
        }
        let w = |i: usize| u64::from_le_bytes(body[4 + 8 * i..12 + 8 * i].try_into().unwrap());
        let n = w(3) as usize;
        if body.len() != 36 + n {
            return Err("QCK1 length mismatch".into());
        }
        Ok(Ckpt {
            lp: LoopState {
                step: w(0),
                rng: w(1),
                draws: w(2),
            },
            model: body[36..].to_vec(),
        })
    }
}

/// Run `from..to` steps of the loop on `m` (the same loop `gradient_bytes` runs, minus wall-clock progress).
fn train(m: &mut NullSeed, lp: &mut LoopState, to: usize) {
    let cfg = m.cfg;
    let data = corpus(cfg.vocab);
    let mut w = Work::new(&cfg, BATCH);
    let mut g = Rng(lp.rng);
    for step in lp.step as usize..to {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for _ in 0..BATCH {
            let i = g.below(data.len() - cfg.block - 1);
            lp.draws += 1;
            x.extend_from_slice(&data[i..i + cfg.block]);
            y.extend_from_slice(&data[i + 1..i + 1 + cfg.block]);
        }
        m.step(&mut w, &x, &y, lr_at(step));
        lp.step = step as u64 + 1;
    }
    lp.rng = g.0;
}

fn fresh() -> (NullSeed, LoopState) {
    set_env(None);
    (
        NullSeed::new(tiny_cfg(), Mode::Fp, 0x5eed),
        LoopState {
            step: 0,
            rng: 1234 | 1,
            draws: 0,
        },
    )
}

/// Names of the state pieces (in `save_state` order) whose words differ between two `NSS1` blobs.
fn diff_pieces(a: &[u8], b: &[u8]) -> Vec<(String, usize)> {
    let (ma, mb) = (NullSeed::load_state(a), NullSeed::load_state(b));
    let (Ok(ma), Ok(mb)) = (ma, mb) else {
        return vec![("unreadable state".into(), usize::MAX)];
    };
    let cmp = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count()
    };
    // adam_m / adam_v are private; read them back through the blob layout (header 40 bytes, then p, m, v)
    let np = ma.p.len();
    let sect = |blob: &[u8], k: usize| -> Vec<f32> {
        blob[40 + 4 * np * k..40 + 4 * np * (k + 1)]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let mut v = Vec::new();
    for (name, k) in [("weights p", 0usize), ("adam_m", 1), ("adam_v", 2)] {
        let n = cmp(&sect(a, k), &sect(b, k));
        if n > 0 {
            v.push((name.to_string(), n));
        }
    }
    if ma.t != mb.t {
        v.push(("step counter t".to_string(), 1));
    }
    v
}

/// The reference: N steps with no interruption; the final `save_state` blob.
fn uninterrupted() -> Vec<u8> {
    let (mut m, mut lp) = fresh();
    train(&mut m, &mut lp, TOTAL_STEPS);
    m.save_state()
}

/// The child half: read a checkpoint file, restore everything, finish the run, write the final state.
pub fn child(ckpt: &str, out: &str) -> ! {
    let b = std::fs::read(ckpt).unwrap_or_else(|e| {
        eprintln!("read {ckpt}: {e}");
        std::process::exit(2)
    });
    let c = Ckpt::from_bytes(&b).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    let mut m = NullSeed::load_state(&c.model).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    set_env(None);
    let mut lp = c.lp;
    train(&mut m, &mut lp, TOTAL_STEPS);
    std::fs::write(out, m.save_state()).unwrap();
    std::process::exit(0)
}

pub fn resume(s: &mut Suite) {
    let reference = uninterrupted();
    let tmp = std::env::temp_dir().join(format!("qualify-resume-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    s.run("resume", "uninterrupted_run_is_deterministic", "differing state bytes", Tol::AtMost(0.0), || {
        let again = uninterrupted();
        let n = reference.iter().zip(&again).filter(|(a, b)| a != b).count();
        Out::Measured(n as f64, "two uninterrupted runs from the same seed compared byte for byte (the precondition for any resume comparison)".into())
    });

    s.run("resume", "kill_and_resume_in_fresh_process_is_bit_exact", "differing state bytes", Tol::AtMost(RESUME_DIFF_BYTES), || {
        let (mut m, mut lp) = fresh();
        train(&mut m, &mut lp, KILL_AT);
        let ck = Ckpt {
            lp: lp.clone(),
            model: m.save_state(),
        };
        let (cin, cout) = (tmp.join("half.qck"), tmp.join("final.nss"));
        std::fs::write(&cin, ck.to_bytes()).unwrap();
        drop(m);
        let st = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["__resume_child", cin.to_str().unwrap(), cout.to_str().unwrap()])
            .stdout(std::process::Stdio::null())
            .status()
            .unwrap();
        if !st.success() {
            return Out::Fail(f64::NAN, format!("the resumed process exited with {st}"));
        }
        let got = std::fs::read(&cout).unwrap();
        let pieces = diff_pieces(&reference, &got);
        let n = got.len().abs_diff(reference.len()) + got.iter().zip(&reference).filter(|(a, b)| a != b).count();
        if n == 0 {
            Out::Measured(0.0, format!("{TOTAL_STEPS} steps vs {KILL_AT} + serialise (weights, both AdamW moments, t, lr step, RNG state, draw count) + fresh process + {} more: the whole final state is byte-identical", TOTAL_STEPS - KILL_AT))
        } else {
            Out::Measured(
                n as f64,
                format!(
                    "state differs in: {}",
                    pieces.iter().map(|(p, c)| format!("{p} ({c} words)")).collect::<Vec<_>>().join(", ")
                ),
            )
        }
    });

    // Leave-one-out: restore everything except one piece; the result must differ, which is what proves the piece
    // has to be in the checkpoint (and that the check above is sensitive to it).
    let half = {
        let (mut m, mut lp) = fresh();
        train(&mut m, &mut lp, KILL_AT);
        (m.save_state(), lp)
    };
    let variant = |mutate: &dyn Fn(&mut NullSeed, &mut LoopState)| -> usize {
        let mut m = NullSeed::load_state(&half.0).unwrap();
        let mut lp = half.1.clone();
        mutate(&mut m, &mut lp);
        train(&mut m, &mut lp, TOTAL_STEPS);
        let st = m.save_state();
        st.iter().zip(&reference).filter(|(a, b)| a != b).count()
    };
    s.run(
        "resume",
        "state_needed.adam_moments",
        "differing state bytes",
        Tol::AtLeast(ABLATION_MIN_DIFF_BYTES),
        || {
            // The moments are private and `save_nsd` has no field for them: this is exactly the state a resume could
            // rebuild from the public surface before `save_state` existed (weights and t restored, moments zero).
            let mut m = NullSeed::new(tiny_cfg(), Mode::Fp, 1);
            let src = NullSeed::load_state(&half.0).unwrap();
            m.p.copy_from_slice(&src.p);
            m.t = src.t;
            let mut lp = half.1.clone();
            train(&mut m, &mut lp, TOTAL_STEPS);
            let n = m
                .save_state()
                .iter()
                .zip(&reference)
                .filter(|(a, b)| a != b)
                .count();
            Out::Measured(
                n as f64,
                "weights, t, RNG, schedule restored; AdamW m and v left at zero".into(),
            )
        },
    );
    s.run(
        "resume",
        "state_needed.nsd_export_is_not_a_checkpoint",
        "differing state bytes",
        Tol::AtLeast(ABLATION_MIN_DIFF_BYTES),
        || {
            // the only checkpoint-shaped writer that existed before `save_state`: `.nsd` keeps the ternary body (not the
            // shadow), no moments and no `t`; a run resumed from it is a different run
            let src = NullSeed::load_state(&half.0).unwrap();
            let chars: Vec<u8> = (0..src.cfg.vocab as u8).collect();
            let path = tmp.join("half.nsd");
            src.save_nsd_ternarised(&chars, path.to_str().unwrap()).unwrap();
            let (mut m, _) = NullSeed::load_nsd(path.to_str().unwrap()).unwrap();
            let mut lp = half.1.clone();
            train(&mut m, &mut lp, TOTAL_STEPS);
            let n = m
                .save_state()
                .iter()
                .zip(&reference)
                .filter(|(a, b)| a != b)
                .count();
            Out::Measured(
                n as f64,
                "save_nsd_ternarised then load_nsd then continue: the quantised body replaces the shadow and the moments and t are gone".into(),
            )
        },
    );
    s.run(
        "resume",
        "state_needed.step_counter",
        "differing state bytes",
        Tol::AtLeast(ABLATION_MIN_DIFF_BYTES),
        || {
            let n = variant(&|m, _| m.t = 0);
            Out::Measured(
                n as f64,
                "t reset to 0 (AdamW bias correction restarts) with everything else restored"
                    .into(),
            )
        },
    );
    s.run(
        "resume",
        "state_needed.lr_schedule_position",
        "differing state bytes",
        Tol::AtLeast(ABLATION_MIN_DIFF_BYTES),
        || {
            let n = variant(&|_, lp| lp.step = 0);
            Out::Measured(
                n as f64,
                "the loop's step index (lr schedule) restarted with everything else restored"
                    .into(),
            )
        },
    );
    s.run("resume", "state_needed.data_rng", "differing state bytes", Tol::AtLeast(ABLATION_MIN_DIFF_BYTES), || {
        let n = variant(&|_, lp| lp.rng = 1234 | 1);
        Out::Measured(n as f64, "the data RNG re-seeded (the cursor restarts, early windows repeat) with everything else restored".into())
    });
    std::fs::remove_dir_all(&tmp).ok();
}
