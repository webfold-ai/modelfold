//! Stage 4: closed-form fine-tune of the trained NullSeed ternary model — `RidgeFold` head
//! adapter (`TrainingCollapse.lean §11`, LoRA-as-anchored-ridge) over the model's final hidden
//! states, on a domain shift (Shakespeare → prose8 web text). One streaming pass accumulates the
//! normal equations, one solve, NO gradient — train → finetune → infer entirely in Rust.
//!
//!   cargo run --release -p modelfold --example nullseed_finetune [-- /path/to/model.nsd]
//!
//! Reports bits/char on held-out prose8 before/after the adapter (β selected on a held-in slice),
//! and the adapter's effect back on the original Shakespeare val (the forgetting check).

use modelfold::arch::nullseed::core::{NullSeed, Rng, Work};
use modelfold::RidgeFold;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

/// Map a byte corpus into the artifact's char vocab (unknown chars → space).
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

/// Non-overlapping batches of `bsz` windows covering `data` once; calls `f(idx, targets)`.
fn sweep(data: &[usize], bsz: usize, block: usize, mut f: impl FnMut(&[usize], &[usize])) {
    let m = bsz * block;
    let mut at = 0usize;
    while at + m + 1 <= data.len() {
        let x = &data[at..at + m];
        let y = &data[at + 1..at + m + 1];
        f(x, y);
        at += m;
    }
}

/// bits/char of base logits (+ optional adapter delta) over a corpus, teacher-forced windows.
fn bits(
    m: &NullSeed,
    w: &mut Work,
    data: &[usize],
    bsz: usize,
    adapter: Option<(&RidgeFold, &[f32], f32)>,
) -> f64 {
    let cfg = m.cfg;
    let (c, v) = (cfg.n_embd, cfg.vocab);
    let (ho, bo) = (cfg.head_off(), cfg.bias_off());
    let mut nll = 0f64;
    let mut n = 0usize;
    sweep(data, bsz, cfg.block, |x, y| {
        let hidden = m.hidden(w, x).to_vec();
        for r in 0..x.len() {
            let hf = &hidden[r * c..(r + 1) * c];
            let mut logits: Vec<f32> = (0..v)
                .map(|o| {
                    m.deq[ho + o * c..ho + (o + 1) * c]
                        .iter()
                        .zip(hf)
                        .map(|(&a, &b)| a * b)
                        .sum::<f32>()
                })
                .collect();
            if cfg.has_bias {
                for (lg, &b) in logits.iter_mut().zip(&m.deq[bo..bo + v]) {
                    *lg += b;
                }
            }
            if let Some((rf, u_inv, beta)) = adapter {
                let delta = rf.logit_delta(u_inv, hf);
                for (lg, &d) in logits.iter_mut().zip(&delta) {
                    *lg += beta * d;
                }
            }
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let z: f32 = logits.iter().map(|&l| (l - mx).exp()).sum();
            nll -= f64::from(((logits[y[r]] - mx).exp() / z).max(1e-12)).ln();
            n += 1;
        }
    });
    nll / n as f64 / std::f64::consts::LN_2
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/home/socol/models/sanguine-nullseed-3m/model.nsd".into());
    let (m, chars) = NullSeed::load_nsd(&path).unwrap_or_else(|e| panic!("load {path}: {e}"));
    let cfg = m.cfg;
    println!(
        "loaded {path}: {}L/{} block {} vocab {}",
        cfg.n_layer, cfg.n_embd, cfg.block, cfg.vocab
    );
    let bsz = env_usize("NS_BATCH", 48);
    let mut w = Work::new(&cfg, bsz);

    // the domain shift: prose8 web text, mapped into the char vocab
    let prose_path = std::env::var("NS_FT_DATA")
        .unwrap_or_else(|_| "/home/socol/Workspace/fold/hashtrinity/prose8.txt".into());
    let n_chars = env_usize("NS_FT_CHARS", 2_000_000);
    let prose = std::fs::read(&prose_path).unwrap_or_else(|e| panic!("read {prose_path}: {e}"));
    let ids = to_ids(&prose[..n_chars.min(prose.len())], &chars);
    let n_tr = ids.len() * 8 / 10;
    let n_sel = ids.len() * 9 / 10;
    let (ft_train, rest) = ids.split_at(n_tr);
    let (ft_sel, ft_val) = rest.split_at(n_sel - n_tr); // held-in β-selection slice | held-out val

    // the original-domain val (forgetting check)
    let shak_path = std::env::var("NS_DATA")
        .unwrap_or_else(|_| "/home/socol/models/data/tinyshakespeare.txt".into());
    let shak = std::fs::read(&shak_path).unwrap();
    let shak_ids = to_ids(&shak, &chars);
    let shak_val = &shak_ids[shak_ids.len() * 9 / 10..];

    let before_ft = bits(&m, &mut w, ft_val, bsz, None);
    let before_shak = bits(&m, &mut w, shak_val, bsz, None);
    println!("base model : prose8 val {before_ft:.4} bits/char | shakespeare val {before_shak:.4} bits/char");

    // ── the fold: one streaming pass of (hidden, next) over the domain, then one solve ──
    let lam = 1.0f32;
    let mut rf = RidgeFold::new(cfg.n_embd, cfg.vocab, lam, 1.0); // β applied at read time
    let t0 = std::time::Instant::now();
    let c = cfg.n_embd;
    let mut folded = 0usize;
    sweep(ft_train, bsz, cfg.block, |x, y| {
        let hidden = m.hidden(&mut w, x).to_vec();
        for r in 0..x.len() {
            rf.fold(&hidden[r * c..(r + 1) * c], y[r] as u32);
        }
        folded += x.len();
    });
    let u_inv = rf.solve();
    println!(
        "adapter    : folded {} (hidden, next) pairs + ONE solve in {:.1}s (λ={lam}, gradient-free)",
        folded,
        t0.elapsed().as_secs_f64()
    );

    // β on the held-in slice, report on the held-out val
    let mut best = (0.0f32, before_ft);
    for beta in [0.25f32, 0.5, 1.0, 2.0, 4.0] {
        let b = bits(&m, &mut w, ft_sel, bsz, Some((&rf, &u_inv, beta)));
        println!("  β {beta:<4} : prose8 held-in {b:.4} bits/char");
        if b < best.1 {
            best = (beta, b);
        }
    }
    let (beta, _) = best;
    let after_ft = bits(&m, &mut w, ft_val, bsz, Some((&rf, &u_inv, beta)));
    let after_shak = bits(&m, &mut w, shak_val, bsz, Some((&rf, &u_inv, beta)));
    println!("\n=== closed-form finetune (RidgeFold head adapter, β={beta}) ===");
    println!(
        "  prose8 val      : {before_ft:.4} → {after_ft:.4} bits/char ({:+.4})",
        after_ft - before_ft
    );
    println!(
        "  shakespeare val : {before_shak:.4} → {after_shak:.4} bits/char ({:+.4})",
        after_shak - before_shak
    );
}
