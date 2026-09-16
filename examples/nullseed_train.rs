//! The NullSeed trainer harness — reproduce the train_nullcell.py record in Rust, then extend it.
//!
//! Modes (the triple discipline: SAME init seed / data order / budget, only bit-width varies):
//!
//!   cargo run --release -p modelfold --example nullseed_train -- bench            # steps/s probe
//!   cargo run --release -p modelfold --example nullseed_train -- run fp           # one mode
//!   cargo run --release -p modelfold --example nullseed_train -- triple           # fp, int4, ternary
//!   cargo run --release -p modelfold --example nullseed_train -- a8               # the a8 rung
//!
//! Env (matching the spec's NC_*): NS_STEPS, NS_LAYER, NS_HEAD, NS_EMBD, NS_BLOCK, NS_BATCH,
//! NS_LR, NS_EVAL, NS_DATA. The record's config is the default (4/4/256/128/48/3000, lr 3e-3).
//! Data: tiny-shakespeare chars (the spec downloads the same corpus; we read it from disk).
//!
//! `run ternary` / `run a8` export the trained trits+scales artifact to
//! `/home/socol/models/sanguine-nullseed-3m/` for servefold (stage 3).

use modelfold::arch::nullseed::core::{trits_of, Mode, NullSeed, NullSeedCfg, Rng, Work};
use modelfold::CountLM;
use std::io::Write as _;
use std::time::Instant;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}
fn env_f32(k: &str, d: f32) -> f32 {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

/// Load the corpus and derive the sorted char vocab (the spec's `get_data`): 90/10 split.
/// Also returns the raw text (countlm's byte face runs on the identical splits).
fn get_data() -> (Vec<usize>, Vec<usize>, Vec<u8>, Vec<u8>) {
    let path = std::env::var("NS_DATA")
        .unwrap_or_else(|_| "/home/socol/models/data/tinyshakespeare.txt".into());
    let text = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut seen = [false; 256];
    for &b in &text {
        seen[b as usize] = true;
    }
    let chars: Vec<u8> = (0..256).filter(|&i| seen[i]).map(|i| i as u8).collect();
    let mut stoi = [0usize; 256];
    for (i, &ch) in chars.iter().enumerate() {
        stoi[ch as usize] = i;
    }
    let data: Vec<usize> = text.iter().map(|&b| stoi[b as usize]).collect();
    let n = data.len() * 9 / 10;
    let (train, val) = data.split_at(n);
    (train.to_vec(), val.to_vec(), chars, text)
}

/// The exact face of the same `(B,U)` ledger: countlm order-8 (KNx read) on the IDENTICAL train
/// split, bits/char on the IDENTICAL val split — the fourth row of every triple. The corpus
/// precedent (MODEL_MEASUREMENTS §1) is that this BEATS small gradient transformers.
fn countlm_row(text: &[u8], split: usize) -> (f64, f64) {
    let t0 = Instant::now();
    let mut lm = CountLM::new(8);
    lm.fold(&text[..split]);
    let fit_s = t0.elapsed().as_secs_f64();
    let bpb = lm.reader().bits_per_byte(&text[split..]);
    (bpb, fit_s)
}

/// The spec's `batchify`: `batch` random windows of `block+1` chars → (inputs, targets).
fn batchify(data: &[usize], g: &mut Rng, batch: usize, block: usize) -> (Vec<usize>, Vec<usize>) {
    let mut x = Vec::with_capacity(batch * block);
    let mut y = Vec::with_capacity(batch * block);
    for _ in 0..batch {
        let i = g.below(data.len() - block - 1);
        x.extend_from_slice(&data[i..i + block]);
        y.extend_from_slice(&data[i + 1..i + 1 + block]);
    }
    (x, y)
}

/// The spec's `val_bits`: mean nll over 40 fixed-seed val batches, in bits/char.
fn val_bits(m: &mut NullSeed, w: &mut Work, val: &[usize], batch: usize, block: usize) -> f64 {
    m.refresh();
    let mut g = Rng(99);
    let mut acc = 0f64;
    for _ in 0..40 {
        let (x, y) = batchify(val, &mut g, batch, block);
        acc += m.eval_loss(w, &x, &y);
    }
    acc / 40.0 / std::f64::consts::LN_2
}

struct Hyper {
    cfg: NullSeedCfg,
    batch: usize,
    steps: usize,
    lr: f32,
    eval_every: usize,
}

fn hyper(vocab: usize) -> Hyper {
    Hyper {
        cfg: NullSeedCfg {
            vocab,
            n_layer: env_usize("NS_LAYER", 4),
            n_head: env_usize("NS_HEAD", 4),
            n_embd: env_usize("NS_EMBD", 256),
            block: env_usize("NS_BLOCK", 128),
            has_bias: env_usize("NS_BIAS", 0) != 0,
        },
        batch: env_usize("NS_BATCH", 48),
        steps: env_usize("NS_STEPS", 3000),
        lr: env_f32("NS_LR", 3e-3),
        eval_every: env_usize("NS_EVAL", 500),
    }
}

/// Train one mode start-to-finish (the spec's `train_mode`): same init seed 0-analog, same data
/// generator 1234, same budget. Returns final val bits/char.
fn train_mode(mode: Mode, train: &[usize], val: &[usize], hy: &Hyper) -> (f64, NullSeed) {
    let mut m = NullSeed::new(hy.cfg, mode, 0x5eed_0000); // SAME init per mode
    if hy.cfg.has_bias {
        // the +B arm: unigram log-prior of the train split (KFormReadout.lean)
        let mut counts = vec![1f64; hy.cfg.vocab]; // +1 smoothing
        for &t in train {
            counts[t] += 1.0;
        }
        let total: f64 = counts.iter().sum();
        let bias: Vec<f32> = counts
            .iter()
            .map(|&cnt| (cnt / total).ln() as f32)
            .collect();
        m.set_head_bias(&bias);
    }
    let mut w = Work::new(&hy.cfg, hy.batch);
    let mut g = Rng(1234); // SAME data order per mode
    let t0 = Instant::now();
    for step in 0..=hy.steps {
        let (x, y) = batchify(train, &mut g, hy.batch, hy.cfg.block);
        let loss = m.step(&mut w, &x, &y, hy.lr);
        if step % hy.eval_every == 0 {
            let vb = val_bits(&mut m, &mut w, val, hy.batch, hy.cfg.block);
            println!(
                "  [{:<10}] step {:4} | train {:.3} | val {:.4} bits/char | {:.0}s",
                format!("{mode:?}").to_lowercase(),
                step,
                loss / std::f64::consts::LN_2,
                vb,
                t0.elapsed().as_secs_f64()
            );
            std::io::stdout().flush().ok();
        }
    }
    (val_bits(&mut m, &mut w, val, hy.batch, hy.cfg.block), m)
}

/// Per-tensor trit histogram of a trained ternary model (the Bonsai-prior audit surface).
fn trit_report(m: &NullSeed) {
    let (mut n_neg, mut n_zero, mut n_pos, mut tot) = (0usize, 0usize, 0usize, 0usize);
    for (off, len) in m.cfg.quant_ranges() {
        let w = &m.p[off..off + len];
        let scale =
            ((w.iter().map(|&v| f64::from(v.abs())).sum::<f64>() / len as f64) as f32).max(1e-5);
        for t in trits_of(w, scale) {
            match t {
                -1 => n_neg += 1,
                0 => n_zero += 1,
                _ => n_pos += 1,
            }
        }
        tot += len;
    }
    println!(
        "  trit distribution (all quantized tensors, {} weights): -1 {:.1}% | 0 {:.1}% | +1 {:.1}%",
        tot,
        100.0 * n_neg as f64 / tot as f64,
        100.0 * n_zero as f64 / tot as f64,
        100.0 * n_pos as f64 / tot as f64
    );
}

/// Export the trained ternary model as the `NSD1` artifact (trits + scales + fp boundary tensors),
/// consumed by servefold/examples/nullseed_serve.rs and the finetune example.
fn export(m: &NullSeed, chars: &[u8], dir: &str) {
    std::fs::create_dir_all(dir).unwrap();
    let path = format!("{dir}/model.nsd");
    m.save_nsd(chars, &path).unwrap();
    let bytes = std::fs::metadata(&path).map(|md| md.len()).unwrap_or(0);
    println!("  exported {path} ({bytes} bytes)");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("triple");
    let (train, val, chars, text) = get_data();
    let split = text.len() * 9 / 10;
    let hy = hyper(chars.len());
    println!(
        "vocab {} | model n_layer={} n_embd={} n_head={} block={} | batch={} steps={} lr={} | params {}",
        chars.len(),
        hy.cfg.n_layer,
        hy.cfg.n_embd,
        hy.cfg.n_head,
        hy.cfg.block,
        hy.batch,
        hy.steps,
        hy.lr,
        hy.cfg.n_params()
    );
    match cmd {
        "bench" => {
            let mut m = NullSeed::new(hy.cfg, Mode::Ternary, 0x5eed_0000);
            let mut w = Work::new(&hy.cfg, hy.batch);
            let mut g = Rng(1234);
            let (x, y) = batchify(&train, &mut g, hy.batch, hy.cfg.block);
            m.step(&mut w, &x, &y, hy.lr); // warm the pool + page in buffers
            let n = 10;
            let t0 = Instant::now();
            for _ in 0..n {
                let (x, y) = batchify(&train, &mut g, hy.batch, hy.cfg.block);
                m.step(&mut w, &x, &y, hy.lr);
            }
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "bench: {:.3} steps/s ({:.1} ms/step) → {:.0}s per mode at {} steps",
                n as f64 / dt,
                dt / n as f64 * 1e3,
                hy.steps as f64 * dt / n as f64,
                hy.steps
            );
        }
        "run" => {
            let mode = Mode::parse(args.get(1).map(String::as_str).unwrap_or("ternary"))
                .expect("mode: fp|int4|ternary|a8");
            println!(
                "--- training {:?} ({:.2} bits/weight) ---",
                mode,
                mode.bits_per_weight()
            );
            let (vb, m) = train_mode(mode, &train, &val, &hy);
            println!("  FINAL {:?}: {:.4} bits/char", mode, vb);
            if matches!(mode, Mode::Ternary | Mode::TernaryA8) {
                trit_report(&m);
                let dir = if mode == Mode::TernaryA8 {
                    "/home/socol/models/sanguine-nullseed-3m-a8"
                } else {
                    "/home/socol/models/sanguine-nullseed-3m"
                };
                export(&m, &chars, dir);
            }
        }
        "countlm" => {
            let (bpb, fit_s) = countlm_row(&text, split);
            println!("  countlm order-8 (exact face, one fold pass): {bpb:.4} bits/char | fit {fit_s:.2}s");
        }
        "triple" | "a8" => {
            let modes: &[Mode] = if cmd == "a8" {
                &[Mode::TernaryA8]
            } else {
                &[Mode::Fp, Mode::Int4, Mode::Ternary]
            };
            let (clm_bpb, clm_fit) = countlm_row(&text, split);
            println!("  countlm order-8 (exact face): {clm_bpb:.4} bits/char | fit {clm_fit:.2}s");
            let mut res = Vec::new();
            for &mode in modes {
                println!(
                    "\n--- training {:?} ({:.2} bits/weight) ---",
                    mode,
                    mode.bits_per_weight()
                );
                let (vb, m) = train_mode(mode, &train, &val, &hy);
                res.push((mode, vb));
                if matches!(mode, Mode::Ternary | Mode::TernaryA8) {
                    trit_report(&m);
                    let dir = if mode == Mode::TernaryA8 {
                        "/home/socol/models/sanguine-nullseed-3m-a8"
                    } else {
                        "/home/socol/models/sanguine-nullseed-3m"
                    };
                    export(&m, &chars, dir);
                }
            }
            println!(
                "\n=== PARITY: val bits/char (record: fp 2.284 | int4 2.263 | ternary 2.260) ==="
            );
            println!(
                "  {:<10} exact face : {:.4} bits/char (countlm order-8, one pass, weightless)",
                "countlm", clm_bpb
            );
            for (mode, vb) in &res {
                println!(
                    "  {:<10} {:>5.2} b/w : {:.4} bits/char",
                    format!("{mode:?}").to_lowercase(),
                    mode.bits_per_weight(),
                    vb
                );
            }
        }
        other => eprintln!("unknown command {other}; use bench|run|triple|a8"),
    }
}
