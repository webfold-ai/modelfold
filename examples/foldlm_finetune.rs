//! foldlm finetune — for a fold-trained model, finetuning IS MORE FOLDING: featurize the new domain
//! through the SAME carry, fold it into the SAME `(B,U)` ledger, re-solve. Anchoring is the base
//! ledger itself (its drag keeps the old domain's directions); unlearning the domain is the exact
//! group inverse (`TrainingCollapse`, `stage_removal_exact`). No gradients, no epochs — the finetune
//! costs one causal pass + one solve.
//!
//!   cargo run --release -p modelfold --example foldlm_finetune
//!
//! Loads /home/socol/models/sanguine-nullseed-foldlm/{model.flm,ledger.bin}; domain shift = prose8
//! web text (NS_FT_DATA, default hashtrinity/prose8.txt, first NS_FT_CHARS=1000000). Reports prose8
//! + shakespeare bits before/after, the ternary collapse of the merged solve, and the exact unfold.

use modelfold::arch::foldlm::core::{
    calibrate, featurize_range, kn_matrix, nll, scores, solve, transpose, Carry, FoldLmArt, Ledger,
};
use modelfold::quant::gptq::gptq_ternary_absmean;
use modelfold::CountLM;
use std::time::Instant;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn to_ids(text: &[u8], chars: &[u8]) -> Vec<usize> {
    let mut stoi = [usize::MAX; 256];
    for (i, &ch) in chars.iter().enumerate() {
        stoi[ch as usize] = i;
    }
    let space = stoi[b' ' as usize];
    text.iter()
        .map(|&b| {
            if stoi[b as usize] == usize::MAX {
                space
            } else {
                stoi[b as usize]
            }
        })
        .collect()
}

/// Cached held-in/val features for one domain (one causal pass each) + a bits() reader.
struct EvalSet {
    phi_sel: Vec<f32>,
    tg_sel: Vec<usize>,
    phi_val: Vec<f32>,
    tg_val: Vec<usize>,
    d: usize,
    v: usize,
}

impl EvalSet {
    fn build(
        carry: &Carry,
        ids: &[usize],
        k: usize,
        sel: (usize, usize),
        val: (usize, usize),
        kn: Option<&[f32]>,
        d: usize,
    ) -> EvalSet {
        let (phi_sel, tg_sel) = featurize_range(carry, ids, k, sel.0, sel.1, kn);
        let (phi_val, tg_val) = featurize_range(carry, ids, k, val.0, val.1, kn);
        EvalSet {
            phi_sel,
            tg_sel,
            phi_val,
            tg_val,
            d,
            v: carry.v,
        }
    }
    fn bits(&self, w_rows: &[f32], lnp: &[f32]) -> f64 {
        let (d, v) = (self.d, self.v);
        let (rd, _) = calibrate(
            &scores(&self.phi_sel, w_rows, self.tg_sel.len(), v, d),
            lnp,
            &self.tg_sel,
            self.tg_sel.len(),
            v,
        );
        nll(
            &scores(&self.phi_val, w_rows, self.tg_val.len(), v, d),
            lnp,
            &self.tg_val,
            self.tg_val.len(),
            v,
            rd,
        ) / std::f64::consts::LN_2
    }
}

fn unigram_lnp(ids: &[usize], v: usize) -> Vec<f32> {
    let mut c = vec![1f64; v];
    for &id in ids {
        c[id] += 1.0;
    }
    let t: f64 = c.iter().sum();
    c.iter().map(|&x| (x / t).ln() as f32).collect()
}

fn main() {
    let dir = "/home/socol/models/sanguine-nullseed-foldlm";
    let art = FoldLmArt::load(&format!("{dir}/model.flm")).unwrap();
    let (base_led, d, v) = Ledger::load(&format!("{dir}/ledger.bin")).unwrap();
    let carry = art.carry();
    let k = art.k;
    println!(
        "foldlm finetune: d {d} vocab {v} | base ledger n={} | finetune = MORE FOLDING",
        base_led.n
    );

    // the base KN source (countlm.bin) — the SAME count read map applied to BOTH domains, so the
    // merged ledger's features are consistent (finetune-is-more-folding needs one feature map).
    let clm = art.has_kn.then(|| {
        let path = std::env::var("NS_CLM").unwrap_or_else(|_| format!("{dir}/countlm.bin"));
        CountLM::load(&path).unwrap_or_else(|e| panic!("load {path}: {e}"))
    });

    // shakespeare (original domain) — the drift check
    let shak_path = std::env::var("NS_DATA")
        .unwrap_or_else(|_| "/home/socol/models/data/tinyshakespeare.txt".into());
    let shak = to_ids(&std::fs::read(&shak_path).unwrap(), &art.chars);
    let ssplit = shak.len() * 9 / 10;
    let kn_shak = clm.as_ref().map(|c| kn_matrix(c, &shak, &art.chars, v));
    let eval_shak = EvalSet::build(
        &carry,
        &shak,
        k,
        (ssplit * 98 / 100, ssplit),
        (ssplit, shak.len()),
        kn_shak.as_deref(),
        d,
    );
    let lnp_shak = art.lnp.clone();

    // prose8 (domain shift): 80% fold | 10% dial-select | 10% val
    let ft_path = std::env::var("NS_FT_DATA")
        .unwrap_or_else(|_| "/home/socol/Workspace/fold/hashtrinity/prose8.txt".into());
    let n_chars = env_usize("NS_FT_CHARS", 1_000_000);
    let prose_raw = std::fs::read(&ft_path).unwrap();
    let prose = to_ids(&prose_raw[..n_chars.min(prose_raw.len())], &art.chars);
    let (tr_end, sel_end) = (prose.len() * 8 / 10, prose.len() * 9 / 10);
    let lnp_prose = unigram_lnp(&prose[k..tr_end], v);
    let kn_prose = clm.as_ref().map(|c| kn_matrix(c, &prose, &art.chars, v));
    let eval_prose = EvalSet::build(
        &carry,
        &prose,
        k,
        (tr_end, sel_end),
        (sel_end, prose.len()),
        kn_prose.as_deref(),
        d,
    );

    let lam = 8.0f64;
    let w_base = transpose(&solve(&base_led, d, v, lam), d, v);
    let before_p = eval_prose.bits(&w_base, &lnp_prose);
    let before_s = eval_shak.bits(&w_base, &lnp_shak);
    println!(
        "  base  : prose8 val {before_p:.4} bits/char | shakespeare val {before_s:.4} bits/char"
    );

    // ── THE FINETUNE: featurize the domain (one causal pass), fold, merge, re-solve ──
    let t0 = Instant::now();
    let (phi_tr, tg_tr) = featurize_range(&carry, &prose, k, k, tr_end, kn_prose.as_deref());
    let ntr = tg_tr.len();
    let (mut gu, mut gb) = (vec![0f32; d * d], vec![0f32; d * v]);
    let mut dom = Ledger::new(d, v);
    for (c, chunk) in tg_tr.chunks(8192).enumerate() {
        let m = chunk.len();
        dom.fold_batch(
            &phi_tr[c * 8192 * d..c * 8192 * d + m * d],
            chunk,
            m,
            d,
            v,
            &mut gu,
            &mut gb,
        );
    }
    let mut merged = Ledger::new(d, v);
    merged.merge(&base_led);
    merged.merge(&dom);
    let w_ft = transpose(&solve(&merged, d, v, lam), d, v);
    let ft_s = t0.elapsed().as_secs_f64();
    let after_p = eval_prose.bits(&w_ft, &lnp_prose);
    let after_s = eval_shak.bits(&w_ft, &lnp_shak);
    println!(
        "  +fold : prose8 val {after_p:.4} ({:+.4}) | shakespeare val {after_s:.4} ({:+.4}) | {ntr} domain rows folded + re-solved in {ft_s:.1}s",
        after_p - before_p,
        after_s - before_s
    );

    // ternary collapse of the finetuned head (Gram = the MERGED drag — the trainer's own, still)
    let q = gptq_ternary_absmean(&w_ft, v, d, &merged.u, 32);
    let after_p_t = eval_prose.bits(&q.wq, &lnp_prose);
    println!("  +tern : prose8 val {after_p_t:.4} bits/char (ternary-collapsed finetuned head)");

    // ── EXACT UNLEARNING: unfold the domain, re-solve — recovers the base model ──
    let mut back = Ledger::new(d, v);
    back.merge(&merged);
    back.unfold(&dom);
    let w_back = transpose(&solve(&back, d, v, lam), d, v);
    let max_dw = w_back
        .iter()
        .zip(&w_base)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let back_p = eval_prose.bits(&w_back, &lnp_prose);
    println!("  unfold: max|ΔW| vs base {max_dw:.2e} | prose8 val {back_p:.4} (== base {before_p:.4}) — the finetune is exactly removable");
}
