//! Check 8: serialization/inference equivalence. Save the trained tiny model, reload it through the path the
//! serving code uses, and compare logits (or probabilities) on a fixed probe set.
//!
//! The serving paths found in the tree:
//!   NullSeed  : `NullSeed::save_nsd` -> `NullSeed::load_nsd` (the `NSD2` artifact; read by
//!               `examples/nullseed_finetune.rs` and by servefold's `nullseed_serve`, which lives outside this repo)
//!   CountLM   : `CountLM::save`/`seed_bytes` -> `CountLM::load`/`from_seed_bytes` (the `.seed`)
//!   TokenLM   : `TokenCountLM::save`/`seed_bytes` -> `load`/`from_seed_bytes` (the `HTCLM03` `.seed`)
//!   foldlm    : `FoldLmArt::save` -> `FoldLmArt::load` (the `.flm`), and the `FLL2` ledger
//! plus the trainer-state blob (`NSS1`), which is what training resumes from.

use super::artifacts::{
    counts_equal, gen_text, synth_flm, synth_ledger, token_digests, trained_tiny,
};
use super::harness::{max_ulp, Out, Suite, Tol};
use super::nullseed::{rand_tokens, tiny_cfg};
use modelfold::arch::foldlm::core::{FoldLmArt, Ledger};
use modelfold::arch::nullseed::core::{gemm_nt, Mode, NullSeed, Rng, Work};
use modelfold::{CountLM, TokenCountLM};

/// A reloaded artifact must serve the same numbers: the stored body is exactly what the forward reads
/// (`trit·scale`, or raw f32), so the probe outputs must be bit-identical, not merely close.
const SERVE_ULP: f64 = 0.0;

fn tmp(name: &str) -> String {
    std::env::temp_dir()
        .join(format!("qualify-serve-{}-{name}", std::process::id()))
        .to_str()
        .unwrap()
        .to_string()
}

/// Logits of the fixed probe set `[4 windows × block]` through whatever `m` is.
/// `refresh` is true for a trainer-side model (the per-step dequant must be derived) and false for a model returned by
/// `load_nsd`: its `deq` is already the exact stored body, and `load_nsd`'s own doc says not to refresh it (an a8
/// artifact re-quantised from `trit·scale` gets a different absmean scale; measured and recorded in the docs).
fn probe_logits(m: &mut NullSeed, refresh: bool) -> Vec<f32> {
    let cfg = m.cfg;
    let mut rng = Rng(0x5afe | 1);
    let idx = rand_tokens(&mut rng, 4 * cfg.block, cfg.vocab);
    let mut w = Work::new(&cfg, 4);
    if refresh {
        m.refresh();
    }
    let hf = m.hidden(&mut w, &idx).to_vec();
    let (c, v) = (cfg.n_embd, cfg.vocab);
    let mut lg = vec![0f32; 4 * cfg.block * v];
    gemm_nt(
        &hf,
        &m.deq[cfg.head_off()..cfg.head_off() + v * c],
        &mut lg,
        4 * cfg.block,
        v,
        c,
    );
    if cfg.has_bias {
        for r in 0..4 * cfg.block {
            for j in 0..v {
                lg[r * v + j] += m.deq[cfg.bias_off() + j];
            }
        }
    }
    lg
}

pub fn serving(s: &mut Suite) {
    for (label, mode) in [("ternary", Mode::Ternary), ("ternary_a8", Mode::TernaryA8)] {
        s.run("serving", &format!("nsd_{label}_logits_after_reload"), "ulp", Tol::AtMost(SERVE_ULP), || {
            let mut m = trained_tiny(mode, 30);
            let before = probe_logits(&mut m, true);
            let path = tmp(&format!("{label}.nsd"));
            let chars: Vec<u8> = (0..m.cfg.vocab as u8).collect();
            m.save_nsd(&chars, &path).unwrap();
            let (mut back, c2) = NullSeed::load_nsd(&path).unwrap();
            std::fs::remove_file(&path).ok();
            let after = probe_logits(&mut back, false);
            let u = max_ulp(&before, &after).max(if c2 == chars { 0 } else { 1 });
            Out::Measured(u as f64, format!("train 30 steps in {mode:?}, save_nsd, load_nsd (the nullseed_finetune/servefold path), 4 probe windows, every logit compared bitwise; vocab chars round-trip too"))
        });
    }

    // What the .nsd path does to a model that is NOT ternary: it must either refuse or round-trip. It refuses; the
    // explicit lossy export is measured too so the drift it was refused for stays on record.
    s.run("serving", "nsd_export_of_fp_model_is_lossless_or_refused", "max |dlogit|", Tol::AtMost(0.0), || {
        let mut m = trained_tiny(Mode::Fp, 30);
        let before = probe_logits(&mut m, true);
        let chars: Vec<u8> = (0..m.cfg.vocab as u8).collect();
        let drift = |m: &NullSeed, save: &dyn Fn(&NullSeed, &str) -> std::io::Result<()>, before: &[f32]| {
            let path = tmp("fp.nsd");
            let saved = save(m, &path);
            let d = saved.as_ref().ok().map(|_| {
                let (mut back, _) = NullSeed::load_nsd(&path).unwrap();
                let after = probe_logits(&mut back, false);
                before.iter().zip(&after).fold(0f32, |a, (x, y)| a.max((x - y).abs()))
            });
            std::fs::remove_file(&path).ok();
            (saved, d)
        };
        let (saved, d) = drift(&m, &|m, p| m.save_nsd(&chars, p), &before);
        let (_, lossy) = drift(&m, &|m, p| m.save_nsd_ternarised(&chars, p), &before);
        let lossy = lossy.unwrap_or(f32::NAN);
        match (saved, d) {
            (Err(e), _) if e.kind() == std::io::ErrorKind::InvalidInput => Out::Measured(0.0, format!("save_nsd refused the Fp model ({e}); the explicit save_nsd_ternarised export still changes the logits by {lossy:.3}")),
            (Err(e), _) => Out::Fail(f64::NAN, format!("save_nsd failed with an unexpected error: {e}")),
            (Ok(()), d) => Out::Measured(f64::from(d.unwrap_or(f32::NAN)), format!("DEFECT: save_nsd wrote an Fp model and it reloaded different (max logit change {:.3})", d.unwrap_or(f32::NAN))),
        }
    });

    s.run(
        "serving",
        "trainer_state_roundtrip_logits",
        "ulp",
        Tol::AtMost(SERVE_ULP),
        || {
            let mut m = trained_tiny(Mode::Fp, 30);
            let before = probe_logits(&mut m, true);
            let mut back = NullSeed::load_state(&m.save_state()).unwrap();
            let after = probe_logits(&mut back, true);
            Out::Measured(
                max_ulp(&before, &after) as f64,
                "NSS1 save_state -> load_state, same probe set".into(),
            )
        },
    );

    s.run("serving", "countlm_seed_probabilities_after_reload", "max |dp|", Tol::AtMost(0.0), || {
        let text = gen_text(1500, 11);
        let mut lm = CountLM::new(4);
        lm.fold(&text);
        let path = tmp("c.seed");
        lm.save(&path).unwrap();
        let viafile = CountLM::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let viabytes = CountLM::from_seed_bytes(&lm.seed_bytes()).unwrap();
        let (r0, r1, r2) = (lm.reader(), viafile.reader(), viabytes.reader());
        let mut worst = 0f64;
        let mut n = 0usize;
        for i in (0..text.len() - 8).step_by(23) {
            let ctx = &text[i..i + 4];
            let (a, b, c) = (r0.dist(ctx), r1.dist(ctx), r2.dist(ctx));
            for j in 0..256 {
                worst = worst.max((a[j] - b[j]).abs()).max((a[j] - c[j]).abs());
            }
            n += 1;
        }
        let same = counts_equal(&lm, &viafile) && counts_equal(&lm, &viabytes);
        if same {
            Out::Measured(worst, format!("{n} probe contexts x 256 next-byte probabilities, via file (load) and via bytes (from_seed_bytes); counts equal by exact cancellation"))
        } else {
            Out::Fail(worst, "reloaded counts differ from the saved model".into())
        }
    });

    s.run("serving", "token_seed_probabilities_after_reload", "max |dp|", Tol::AtMost(0.0), || {
        let text = gen_text(4000, 12);
        let mut lm = TokenCountLM::new(4, 256);
        lm.fold_ranges_par_bytes(&text, &[(0, text.len())]);
        let path = tmp("t.seed");
        lm.save(&path).unwrap();
        let viafile = TokenCountLM::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let (r0, r1) = (lm.reader(), viafile.reader());
        let mut worst = 0f64;
        let mut n = 0usize;
        for i in (0..text.len() - 8).step_by(97) {
            let ctx: Vec<u32> = text[i..i + 4].iter().map(|&b| u32::from(b)).collect();
            let (a, b) = (r0.dist(&ctx), r1.dist(&ctx));
            for (x, y) in a.iter().zip(&b) {
                worst = worst.max((x - y).abs());
            }
            n += 1;
        }
        let same = token_digests(&lm) == token_digests(&viafile) && lm.signature() == viafile.signature() && lm.link_signature() == viafile.link_signature();
        if same {
            Out::Measured(worst, format!("{n} probe contexts, full next-token distributions; count and link digests, signature and link_signature equal"))
        } else {
            Out::Fail(worst, "reloaded counts/links differ from the saved model".into())
        }
    });

    s.run("serving", "flm_artifact_roundtrip", "differing fields", Tol::AtMost(0.0), || {
        let art = synth_flm();
        let path = tmp("m.flm");
        art.save(&path).unwrap();
        let got = FoldLmArt::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let diffs = [
            got.v != art.v,
            got.k != art.k,
            got.de != art.de,
            got.dk != art.dk,
            bits(&got.gammas) != bits(&art.gammas),
            got.rho.to_bits() != art.rho.to_bits(),
            got.t_emb.to_bits() != art.t_emb.to_bits(),
            got.has_kn != art.has_kn,
            got.group != art.group,
            got.seed != art.seed,
            got.read.tau.to_bits() != art.read.tau.to_bits(),
            got.read.beta.to_bits() != art.read.beta.to_bits(),
            got.read.log != art.read.log,
            got.chars != art.chars,
            bits(&got.lnp) != bits(&art.lnp),
            bits(&got.scales) != bits(&art.scales),
            got.codes != art.codes,
            bits(&got.wq()) != bits(&art.wq()),
        ];
        Out::Measured(diffs.iter().filter(|&&d| d).count() as f64, "every field and the dequantised head wq() (the served matrix) compared bitwise after save -> load".into())
    });

    s.run("serving", "foldlm_ledger_roundtrip", "differing f64 words", Tol::AtMost(0.0), || {
        let (led, d, v) = synth_ledger();
        let path = tmp("l.fll");
        led.save(d, v, &path).unwrap();
        let (got, d2, v2) = Ledger::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let ok = d2 == d && v2 == v && got.signature().to_bits() == led.signature().to_bits();
        let w0 = modelfold::arch::foldlm::core::solve(&led, d, v, 1e-3);
        let w1 = modelfold::arch::foldlm::core::solve(&got, d, v, 1e-3);
        let n = w0.iter().zip(&w1).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        if ok {
            Out::Measured(n as f64, "FLL2 save -> load; ridge solve of the loaded ledger compared bitwise with the original's".into())
        } else {
            Out::Fail(n as f64, "geometry or signature changed".into())
        }
    });
    let _ = tiny_cfg();
}
