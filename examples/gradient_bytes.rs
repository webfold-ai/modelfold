//! `gradient_bytes` — the competent gradient byte baseline: a byte-level causal transformer trained by real
//! backpropagation (hand-written backward, AdamW, global-norm clip; the in-crate `nullseed` fp trainer) on CPU,
//! in the same contract as `fold_scale`: a last line `PTYK_METRICS {...}`.
//!
//! Trains on the first `--bytes` bytes of a file and scores on the LAST `--held-bytes` bytes of the same file, so
//! the held-out text is identical to `fold_scale`'s. `--val-bytes V` (sweep mode) instead holds out the last V
//! bytes of the TRAINING region as a validation slice (trains on the first `bytes - V`, scores on `[bytes-V, bytes)`),
//! so hyper-parameters can be chosen without ever touching the held-out suffix.
//!
//!   cargo run --release --example gradient_bytes -- --data FILE --bytes 1000000 [--held-bytes 4000000] [--seed 0]
//!       [--budget-seconds T] [--steps S] [--lr X] [--layers 4] [--heads 4] [--embd 256] [--block 128] [--batch 32]
//!       [--val-bytes V]
//!
//! Training stops at whichever comes first: `--budget-seconds` of wall clock or `--steps` steps. The LR schedule is
//! linear warmup (100 steps) then cosine to 10% of peak over the planned horizon (time- or step-based, whichever
//! is further along). Scoring uses non-overlapping windows of `--block` bytes (each window restarts context, so
//! early positions see little context: a pessimistic estimate); a trailing partial window is not scored and
//! `scored_bytes` is reported. Unigram and bigram (interpolated, add-k) baselines trained on the same bytes are
//! scored on exactly the same positions and reported in the metrics.

use modelfold::arch::nullseed::core::{Mode, NullSeed, NullSeedCfg, Rng, Work};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

fn die(msg: &str) -> ! {
    eprintln!("gradient_bytes: {msg}");
    std::process::exit(2)
}

fn read_range(f: &mut File, start: u64, len: usize) -> Vec<usize> {
    f.seek(SeekFrom::Start(start))
        .unwrap_or_else(|e| die(&format!("seek: {e}")));
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)
        .unwrap_or_else(|e| die(&format!("read: {e}")));
    buf.into_iter().map(usize::from).collect()
}

fn peak_rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
        })
        .unwrap_or(0)
}

/// Whole batches of non-overlapping windows that fit in `len` bytes (the scored positions, shared by all models).
fn n_windows(len: usize, block: usize, batch: usize) -> usize {
    ((len.saturating_sub(1)) / block) / batch * batch
}

/// Score `text` with the transformer over non-overlapping `block` windows; returns (bits/byte, scored bytes).
fn score_nn(
    m: &mut NullSeed,
    w: &mut Work,
    text: &[usize],
    block: usize,
    batch: usize,
) -> (f64, usize) {
    m.refresh();
    let nwin = n_windows(text.len(), block, batch);
    let mut nats = 0f64;
    for bi in 0..nwin / batch {
        let mut x = Vec::with_capacity(batch * block);
        let mut y = Vec::with_capacity(batch * block);
        for k in 0..batch {
            let s = (bi * batch + k) * block;
            x.extend_from_slice(&text[s..s + block]);
            y.extend_from_slice(&text[s + 1..s + 1 + block]);
        }
        nats += m.eval_loss(w, &x, &y) * (batch * block) as f64;
    }
    let n = nwin * block;
    (nats / n as f64 / std::f64::consts::LN_2, n)
}

/// Unigram and interpolated bigram bits/byte on the same scored positions (`nwin*block` targets starting at 1).
fn score_ngram(train: &[usize], text: &[usize], block: usize, batch: usize) -> (f64, f64) {
    let mut uni = [1f64; 256];
    let mut bi = vec![0f64; 256 * 256];
    let mut row = [0f64; 256];
    for &t in train {
        uni[t] += 1.0;
    }
    for p in train.windows(2) {
        bi[p[0] * 256 + p[1]] += 1.0;
        row[p[0]] += 1.0;
    }
    let tot: f64 = uni.iter().sum();
    let nwin = n_windows(text.len(), block, batch);
    let (mut u_bits, mut b_bits, mut n) = (0f64, 0f64, 0usize);
    for wi in 0..nwin {
        for j in 0..block {
            let (c, t) = (text[wi * block + j], text[wi * block + j + 1]);
            let pu = uni[t] / tot;
            // Jelinek-Mercer-style: p = (count + k*pu) / (row + k), k = 2 (a bigram that backs off to the unigram)
            let pb = (bi[c * 256 + t] + 2.0 * pu) / (row[c] + 2.0);
            u_bits -= pu.log2();
            b_bits -= pb.log2();
            n += 1;
        }
    }
    (u_bits / n as f64, b_bits / n as f64)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path: String = arg(&args, "--data").unwrap_or_else(|| die("--data FILE is required"));
    let bytes: usize = arg(&args, "--bytes").unwrap_or_else(|| die("--bytes N is required"));
    let held_bytes: usize = arg(&args, "--held-bytes").unwrap_or(4_000_000);
    let val_bytes: usize = arg(&args, "--val-bytes").unwrap_or(0);
    let seed: u64 = arg(&args, "--seed").unwrap_or(0);
    let budget: f64 = arg(&args, "--budget-seconds").unwrap_or(f64::INFINITY);
    let max_steps: usize = arg(&args, "--steps").unwrap_or(usize::MAX);
    let lr: f32 = arg(&args, "--lr").unwrap_or(3e-3);
    let batch: usize = arg(&args, "--batch").unwrap_or(32);
    let cfg = NullSeedCfg {
        vocab: 256,
        n_layer: arg(&args, "--layers").unwrap_or(4),
        n_head: arg(&args, "--heads").unwrap_or(4),
        n_embd: arg(&args, "--embd").unwrap_or(256),
        block: arg(&args, "--block").unwrap_or(128),
        has_bias: false,
    };
    if budget.is_infinite() && max_steps == usize::MAX {
        die("give --budget-seconds and/or --steps");
    }
    if val_bytes >= bytes {
        die("--val-bytes must be < --bytes");
    }

    let mut f = File::open(&path).unwrap_or_else(|e| die(&format!("open {path}: {e}")));
    let file_len = f
        .metadata()
        .unwrap_or_else(|e| die(&format!("stat: {e}")))
        .len();
    if (bytes + held_bytes) as u64 > file_len {
        die(&format!(
            "--bytes {bytes} + --held-bytes {held_bytes} exceeds the file ({file_len} bytes); the held-out suffix must not overlap training"
        ));
    }
    let all_train = read_range(&mut f, 0, bytes);
    let (train, eval): (&[usize], Vec<usize>) = if val_bytes > 0 {
        (
            &all_train[..bytes - val_bytes],
            all_train[bytes - val_bytes..].to_vec(),
        )
    } else {
        (
            &all_train[..],
            read_range(&mut f, file_len - held_bytes as u64, held_bytes),
        )
    };
    let eval_len = eval.len();

    let n_params = cfg.n_params();
    let mut m = NullSeed::new(
        cfg,
        Mode::Fp,
        0x5eed_0000 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    let mut w = Work::new(&cfg, batch);
    let mut g = Rng(1234 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1);
    eprintln!(
        "gradient_bytes: params {n_params} layers {} embd {} heads {} block {} batch {batch} lr {lr} seed {seed} train {} eval {} ({})",
        cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.block, train.len(), eval_len,
        if val_bytes > 0 { "validation slice of the training region" } else { "held-out suffix" }
    );

    let t0 = Instant::now();
    let warm = 100usize;
    let mut steps = 0usize;
    let mut last_loss = 0f64;
    loop {
        let el = t0.elapsed().as_secs_f64();
        if el >= budget || steps >= max_steps {
            break;
        }
        let prog = {
            let a = if budget.is_finite() { el / budget } else { 0.0 };
            let b = if max_steps != usize::MAX {
                steps as f64 / max_steps as f64
            } else {
                0.0
            };
            a.max(b).min(1.0)
        };
        let cos = 0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
        let cur = lr * (cos as f32) * ((steps + 1).min(warm) as f32 / warm as f32);
        let mut x = Vec::with_capacity(batch * cfg.block);
        let mut y = Vec::with_capacity(batch * cfg.block);
        for _ in 0..batch {
            let i = g.below(train.len() - cfg.block - 1);
            x.extend_from_slice(&train[i..i + cfg.block]);
            y.extend_from_slice(&train[i + 1..i + 1 + cfg.block]);
        }
        last_loss = m.step(&mut w, &x, &y, cur);
        steps += 1;
        if steps % 200 == 0 {
            eprintln!(
                "  step {steps} train {:.4} bits/byte lr {cur:.2e} {:.0}s",
                last_loss / std::f64::consts::LN_2,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    let train_seconds = t0.elapsed().as_secs_f64();
    let seen = steps * batch * cfg.block;

    let t1 = Instant::now();
    let (bpb, scored) = score_nn(&mut m, &mut w, &eval, cfg.block, batch);
    let eval_seconds = t1.elapsed().as_secs_f64();
    let (uni, bi) = score_ngram(train, &eval, cfg.block, batch);
    let rss = peak_rss_kb();
    let diverged = !bpb.is_finite();

    println!(
        "gradient_bytes: {} train bytes, {} {} bytes ({scored} scored), params {n_params}: {bpb:.4} bits/byte \
         (unigram {uni:.4}, bigram {bi:.4}), {steps} steps, {seen} byte-positions seen, train {train_seconds:.1}s, eval {eval_seconds:.1}s",
        train.len(), eval_len, if val_bytes > 0 { "validation" } else { "held" }
    );
    println!(
        "PTYK_METRICS {{\"bits_per_byte\":{bpb},\"params\":{n_params},\"train_seconds\":{train_seconds},\"steps\":{steps},\
         \"lr\":{lr},\"peak_rss_kb\":{rss},\"train_bytes\":{},\"held_bytes\":{eval_len},\"scored_bytes\":{scored},\
         \"eval_is_validation\":{},\"seed\":{seed},\"batch\":{batch},\"layers\":{},\"embd\":{},\"heads\":{},\"block\":{},\
         \"bytes_seen\":{seen},\"unigram_bpb\":{uni},\"bigram_bpb\":{bi},\"final_train_bits\":{},\"eval_seconds\":{eval_seconds},\
         \"diverged\":{diverged}}}",
        train.len(), val_bytes > 0, cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.block,
        last_loss / std::f64::consts::LN_2
    );
}
