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
//!       [--val-bytes V] [--eval strided|windows|both] [--stride S] [--dump-nll FILE]
//!
//! Training stops at whichever comes first: `--budget-seconds` of wall clock or `--steps` steps. The LR schedule is
//! linear warmup (100 steps) then cosine to 10% of peak over the planned horizon (time- or step-based, whichever
//! is further along).
//!
//! `--eval` picks how the held-out text is scored (`eval_mode` and `eval_stride` are in PTYK_METRICS):
//!   * `strided` (default): the standard sliding-window method. Windows of `--block` bytes advance by `--stride`
//!     (default `block / 2`: each scored byte has at least `block / 2 + 1` bytes of context at half the cost of
//!     stride 1); only the newest `stride` bytes of each window are scored (the whole first window), so every target
//!     byte `1..len` is scored exactly once, with the longest context any window gives it. A tail shorter than a
//!     stride is covered by a last window flush with the end of the text.
//!   * `windows`: the old rule, non-overlapping `block` windows that restart context, whole batches only (a tail is
//!     not scored; `scored_bytes` says how many). Kept for continuity with earlier numbers; it understates the model.
//!   * `both`: scores both on the same trained model in one run; the primary number (`bits_per_byte`) is the strided one.
//!
//! Held byte 0 has no context and is scored by no model (CountLM skips it too), so the scored positions are held
//!
//! bytes `1..len` and `fold_scale --dump-nll` scores the very same ones. `windows` scores a prefix of them.
//!
//! `--dump-nll FILE` writes the probability of the TRUE byte at every scored position as little-endian f32 (not the
//! nll, so models can be mixed offline) plus `FILE.json` (offsets, data sha256, count, model and flags). With
//! `--eval both` the windows dump goes to `FILE.windows`. Read them with `eval_report`.
//!
//! Unigram and bigram (interpolated, add-k) baselines trained on the same bytes are scored on exactly the primary
//! mode's positions and reported in the metrics.

use modelfold::arch::nullseed::core::{Mode, NullSeed, NullSeedCfg, Rng, Work};
use rayon::prelude::*;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

#[path = "eval_common/mod.rs"]
mod eval_common;
use eval_common::{strided_plan, Win};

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

/// Whole batches of non-overlapping windows that fit in `len` bytes (the scored positions of `windows` mode).
fn n_windows(len: usize, block: usize, batch: usize) -> usize {
    ((len.saturating_sub(1)) / block) / batch * batch
}

/// The `windows` plan: `nwin` non-overlapping windows, every row scored.
fn windows_plan(nwin: usize, block: usize) -> Vec<Win> {
    (0..nwin)
        .map(|k| Win {
            start: k * block,
            first_r: 0,
        })
        .collect()
}

/// Write `P(true byte)` for the scored rows of `wins` into `out` (entry `target - 1`). One forward over the batch
/// of windows gives the final-norm hidden states; the logits are formed here (`hidden @ head^T`, the same product
/// the trainer's loss reads) and softmaxed in f64 per scored row, in parallel over rows.
fn score_batch(m: &NullSeed, w: &mut Work, text: &[usize], wins: &[Win], out: &mut [f32]) {
    let (c, v, block) = (m.cfg.n_embd, m.cfg.vocab, m.cfg.block);
    let mut x = Vec::with_capacity(wins.len() * block);
    for win in wins {
        x.extend_from_slice(&text[win.start..win.start + block]);
    }
    let hf = m.hidden(w, &x);
    let head = &m.deq[m.cfg.head_off()..m.cfg.head_off() + v * c];
    let bias = m
        .cfg
        .has_bias
        .then(|| &m.deq[m.cfg.bias_off()..m.cfg.bias_off() + v]);
    // (row of hf, target index in text) for every scored row
    let mut rows = Vec::new();
    for (k, win) in wins.iter().enumerate() {
        for r in win.first_r..block {
            rows.push((k * block + r, win.start + r + 1));
        }
    }
    let ps: Vec<f32> = rows
        .par_iter()
        .map(|&(row, t)| {
            let h = &hf[row * c..(row + 1) * c];
            let mut logit = [0f32; 256];
            for (j, l) in logit.iter_mut().enumerate().take(v) {
                let wv = &head[j * c..(j + 1) * c];
                let mut a = 0f32;
                for k in 0..c {
                    a += h[k] * wv[k];
                }
                *l = a + bias.map_or(0.0, |b| b[j]);
            }
            let mx = logit[..v].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let z: f64 = logit[..v].iter().map(|&l| f64::from(l - mx).exp()).sum();
            (f64::from(logit[text[t]] - mx).exp() / z) as f32
        })
        .collect();
    for (&(_, t), p) in rows.iter().zip(ps) {
        out[t - 1] = p;
    }
}

/// `P(true byte)` of every scored position of `plan` (entry `target - 1`; positions the plan does not score stay
/// NaN). `batch` windows share a forward; a last partial batch is padded with windows that score nothing.
fn score_plan(
    m: &mut NullSeed,
    w: &mut Work,
    text: &[usize],
    plan: &[Win],
    batch: usize,
) -> Vec<f32> {
    m.refresh();
    let mut out = vec![f32::NAN; text.len() - 1];
    for wins in plan.chunks(batch) {
        // the trainer's buffers want a whole batch: pad a last partial one with windows that score no rows
        let mut full = wins.to_vec();
        full.resize(
            batch,
            Win {
                start: 0,
                first_r: m.cfg.block,
            },
        );
        score_batch(m, w, text, &full, &mut out);
    }
    out
}

/// Mean bits per byte of the scored entries (NaN entries are positions the plan skipped) and how many were scored.
fn bits_of(p: &[f32]) -> (f64, usize) {
    let (mut bits, mut n) = (0f64, 0usize);
    for &x in p.iter().filter(|x| !x.is_nan()) {
        bits -= f64::from(x).log2();
        n += 1;
    }
    (bits / n.max(1) as f64, n)
}

/// Largest |mean nll from `score_batch` - `eval_loss`| in nats over the first `nb` whole batches of windows: the
/// check that the p_true path scores what the trainer's own loss scores.
fn ce_crosscheck(m: &mut NullSeed, w: &mut Work, text: &[usize], batch: usize, nb: usize) -> f64 {
    let block = m.cfg.block;
    m.refresh();
    let mut worst = 0f64;
    for bi in 0..nb.min(n_windows(text.len(), block, batch) / batch) {
        let wins = windows_plan(batch, block)
            .into_iter()
            .map(|win| Win {
                start: win.start + bi * batch * block,
                first_r: 0,
            })
            .collect::<Vec<_>>();
        let mut out = vec![f32::NAN; text.len() - 1];
        score_batch(m, w, text, &wins, &mut out);
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut nats = 0f64;
        for win in &wins {
            x.extend_from_slice(&text[win.start..win.start + block]);
            y.extend_from_slice(&text[win.start + 1..win.start + 1 + block]);
            for r in 0..block {
                nats -= f64::from(out[win.start + r]).ln();
            }
        }
        let ce = m.eval_loss(w, &x, &y);
        worst = worst.max((nats / (batch * block) as f64 - ce).abs());
    }
    worst
}

/// Unigram and interpolated bigram bits/byte on targets `1..=n` of `text`.
fn score_ngram(train: &[usize], text: &[usize], n: usize) -> (f64, f64) {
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
    let (mut u_bits, mut b_bits) = (0f64, 0f64);
    for i in 1..=n {
        let (c, t) = (text[i - 1], text[i]);
        let pu = uni[t] / tot;
        // Jelinek-Mercer-style: p = (count + k*pu) / (row + k), k = 2 (a bigram that backs off to the unigram)
        let pb = (bi[c * 256 + t] + 2.0 * pu) / (row[c] + 2.0);
        u_bits -= pu.log2();
        b_bits -= pb.log2();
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
    let eval_mode: String = arg(&args, "--eval").unwrap_or_else(|| "strided".to_string());
    let dump: Option<String> = arg(&args, "--dump-nll");
    let cfg = NullSeedCfg {
        vocab: 256,
        n_layer: arg(&args, "--layers").unwrap_or(4),
        n_head: arg(&args, "--heads").unwrap_or(4),
        n_embd: arg(&args, "--embd").unwrap_or(256),
        block: arg(&args, "--block").unwrap_or(128),
        has_bias: false,
    };
    let stride: usize = arg(&args, "--stride").unwrap_or(cfg.block / 2);
    if !["strided", "windows", "both"].contains(&eval_mode.as_str()) {
        die("--eval must be strided, windows or both");
    }
    if stride == 0 || stride > cfg.block {
        die("--stride must be in 1..=block");
    }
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
    // `eval_start` is the file offset of the first scored-region byte
    let (train, eval, eval_start): (&[usize], Vec<usize>, u64) = if val_bytes > 0 {
        (
            &all_train[..bytes - val_bytes],
            all_train[bytes - val_bytes..].to_vec(),
            (bytes - val_bytes) as u64,
        )
    } else {
        let s = file_len - held_bytes as u64;
        (&all_train[..], read_range(&mut f, s, held_bytes), s)
    };
    let eval_len = eval.len();
    if eval_len < cfg.block + 1 {
        die("the scored region is shorter than one window");
    }

    let n_params = cfg.n_params();
    let mut m = NullSeed::new(
        cfg,
        Mode::Fp,
        0x5eed_0000 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    let mut w = Work::new(&cfg, batch);
    let mut g = Rng(1234 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1);
    eprintln!(
        "gradient_bytes: params {n_params} layers {} embd {} heads {} block {} batch {batch} lr {lr} seed {seed} train {} eval {} ({}) eval mode {eval_mode} stride {stride}",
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
        if steps.is_multiple_of(200) {
            eprintln!(
                "  step {steps} train {:.4} bits/byte lr {cur:.2e} {:.0}s",
                last_loss / std::f64::consts::LN_2,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    let train_seconds = t0.elapsed().as_secs_f64();
    let seen = steps * batch * cfg.block;

    // Scoring. Each requested mode scores its plan from the same trained weights; the weights are frozen (no online
    // adaptation, no use of held-out bytes for anything but scoring).
    let t1 = Instant::now();
    let mut p_strided: Option<Vec<f32>> = None;
    let mut p_windows: Option<Vec<f32>> = None;
    let mut forward_rows = 0usize;
    if eval_mode != "windows" {
        let plan =
            strided_plan(eval_len, cfg.block, stride).unwrap_or_else(|| die("no strided plan"));
        forward_rows += plan.len() * cfg.block;
        p_strided = Some(score_plan(&mut m, &mut w, &eval, &plan, batch));
    }
    if eval_mode != "strided" {
        if n_windows(eval_len, cfg.block, batch) == 0 {
            die("windows mode: the scored region holds no whole batch of windows");
        }
        let nwin = n_windows(eval_len, cfg.block, batch);
        forward_rows += nwin * cfg.block;
        p_windows = Some(score_plan(
            &mut m,
            &mut w,
            &eval,
            &windows_plan(nwin, cfg.block),
            batch,
        ));
    }
    let ce_diff = ce_crosscheck(&mut m, &mut w, &eval, batch, 4);
    let eval_seconds = t1.elapsed().as_secs_f64();
    let bpb_strided = p_strided.as_deref().map(bits_of);
    let bpb_windows = p_windows.as_deref().map(bits_of);
    // the primary number: strided when it ran, else windows
    let ((bpb, scored), primary) = match (bpb_strided, bpb_windows) {
        (Some(s), _) => (s, "strided"),
        (None, Some(wd)) => (wd, "windows"),
        _ => unreachable!("one mode always runs"),
    };
    let (uni, bi) = score_ngram(train, &eval, scored.min(eval_len - 1).max(1));
    let rss = peak_rss_kb();
    let diverged = !bpb.is_finite();
    // the declared data: whole-file, training-region and scored-region digests (after the timed phases)
    let train_end = train.len() as u64;
    let dg = eval_common::file_digests(
        &path,
        (0, train_end),
        (eval_start, eval_start + eval_len as u64),
    )
    .unwrap_or_else(|e| die(&format!("digest: {e}")));
    let flags = args[1..].join(" ");
    if let Some(d) = &dump {
        let one = |file: &str, p: &[f32], mode: &str, stride: usize| {
            let (_, n) = bits_of(p);
            // the scored positions are a prefix `1..=n` of the held bytes (all of them for strided)
            let p: Vec<f32> = p[..n].to_vec();
            let side = eval_common::Sidecar {
                unit: "byte",
                model: format!(
                    "gradient_bytes transformer {}x{} heads {} params {n_params} steps {steps}",
                    cfg.n_layer, cfg.n_embd, cfg.n_head
                ),
                flags: flags.clone(),
                data_path: path.clone(),
                data_sha256: dg.file.clone(),
                data_len: dg.file_len,
                train_start: 0,
                train_end,
                eval_start,
                eval_len: eval_len as u64,
                first_scored: eval_start + 1,
                last_scored: eval_start + n as u64,
                count: n as u64,
                eval_mode: mode.to_string(),
                block: cfg.block,
                stride,
                context_bytes: 0,
                seed,
                dump_sha256: String::new(),
                extra: format!(
                    "\"params\":{n_params},\"steps\":{steps},\"train_sha256\":\"{}\",\"eval_sha256\":\"{}\"",
                    dg.train, dg.eval
                ),
            };
            eval_common::write_dump(file, &p, side)
                .unwrap_or_else(|e| die(&format!("dump {file}: {e}")));
        };
        if let Some(p) = &p_strided {
            one(d, p, "strided", stride);
        }
        if let Some(p) = &p_windows {
            let name = if p_strided.is_some() {
                format!("{d}.windows")
            } else {
                d.clone()
            };
            one(&name, p, "windows", cfg.block);
        }
    }

    let fmt = |o: Option<(f64, usize)>| o.map_or("null".to_string(), |(b, _)| format!("{b}"));
    println!(
        "gradient_bytes: {} train bytes, {} {} bytes ({scored} scored, {primary}), params {n_params}: {bpb:.4} bits/byte \
         (unigram {uni:.4}, bigram {bi:.4}), {steps} steps, {seen} byte-positions seen, train {train_seconds:.1}s, eval {eval_seconds:.1}s",
        train.len(), eval_len, if val_bytes > 0 { "validation" } else { "held" }
    );
    if eval_mode == "both" {
        println!(
            "gradient_bytes: same model, strided (block {} stride {stride}) {} bits/byte over {} bytes; windows (block {}, restart) {} bits/byte over {} bytes",
            cfg.block,
            fmt(bpb_strided),
            bpb_strided.map_or(0, |x| x.1),
            cfg.block,
            fmt(bpb_windows),
            bpb_windows.map_or(0, |x| x.1)
        );
    }
    println!(
        "PTYK_METRICS {{\"bits_per_byte\":{bpb},\"params\":{n_params},\"train_seconds\":{train_seconds},\"steps\":{steps},\
         \"lr\":{lr},\"peak_rss_kb\":{rss},\"train_bytes\":{},\"held_bytes\":{eval_len},\"scored_bytes\":{scored},\
         \"eval_is_validation\":{},\"seed\":{seed},\"batch\":{batch},\"layers\":{},\"embd\":{},\"heads\":{},\"block\":{},\
         \"bytes_seen\":{seen},\"unigram_bpb\":{uni},\"bigram_bpb\":{bi},\"final_train_bits\":{},\"eval_seconds\":{eval_seconds},\
         \"diverged\":{diverged},\"eval_mode\":\"{eval_mode}\",\"eval_stride\":{stride},\"bpb_strided\":{},\"bpb_windows\":{},\
         \"primary_mode\":\"{primary}\",\"eval_forward_positions\":{forward_rows},\"ce_crosscheck_max_abs_nats\":{ce_diff},\
         \"data_sha256\":\"{}\",\"data_len\":{},\"train_start\":0,\"train_end\":{train_end},\"train_sha256\":\"{}\",\
         \"eval_start\":{eval_start},\"eval_end\":{},\"eval_sha256\":\"{}\",\"train_bytes_unique\":{},\"train_bytes_presented\":{seen},\
         \"eval_online\":false,\"frozen\":true,\"commit\":{},\"hardware\":{},\"dump\":{}}}",
        train.len(), val_bytes > 0, cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.block,
        last_loss / std::f64::consts::LN_2,
        fmt(bpb_strided), fmt(bpb_windows),
        dg.file, dg.file_len, dg.train, eval_start + eval_len as u64, dg.eval, train.len(),
        eval_common::json_str(&eval_common::commit()),
        eval_common::json_str(&eval_common::hardware()),
        dump.as_deref().map_or("null".to_string(), eval_common::json_str)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> (NullSeed, NullSeedCfg) {
        let cfg = NullSeedCfg {
            vocab: 256,
            n_layer: 1,
            n_head: 2,
            n_embd: 16,
            block: 8,
            has_bias: false,
        };
        (NullSeed::new(cfg, Mode::Fp, 7), cfg)
    }

    fn text(n: usize) -> Vec<usize> {
        let mut g = Rng(99);
        (0..n).map(|_| g.below(40) + 60).collect()
    }

    /// Strided scoring scores every target byte once and only once, with a probability in (0, 1], for several
    /// block/stride pairs and lengths, including a tail shorter than a stride. Mechanics, not direction.
    #[test]
    fn strided_scores_every_byte_once() {
        let (mut m, cfg) = tiny();
        let mut w = Work::new(&cfg, 3);
        for &(stride, len) in &[
            (4usize, 41usize),
            (4, 42),
            (4, 43),
            (3, 30),
            (8, 33),
            (1, 20),
        ] {
            let t = text(len);
            let plan = strided_plan(len, cfg.block, stride).unwrap();
            let p = score_plan(&mut m, &mut w, &t, &plan, 3);
            assert_eq!(p.len(), len - 1);
            assert!(
                p.iter().all(|&x| x > 0.0 && x <= 1.0),
                "stride {stride} len {len}: every target scored, in (0, 1]: {p:?}"
            );
        }
    }

    /// The batch size does not change a scored probability (a last partial batch is as good as a full one).
    #[test]
    fn batching_does_not_change_scores() {
        let (mut m, cfg) = tiny();
        let t = text(53);
        let plan = strided_plan(t.len(), cfg.block, 3).unwrap();
        let mut run = |bs: usize| score_plan(&mut m, &mut Work::new(&cfg, bs), &t, &plan, bs);
        let (a, b, c) = (run(1), run(5), run(4));
        for i in 0..a.len() {
            assert!(
                (a[i] - b[i]).abs() < 1e-6 && (a[i] - c[i]).abs() < 1e-6,
                "target {}",
                i + 1
            );
        }
    }

    /// Stride = block is non-overlapping windows: same probabilities as the `windows` plan on the positions the
    /// windows plan covers.
    #[test]
    fn stride_equal_block_matches_windows() {
        let (mut m, cfg) = tiny();
        let t = text(41);
        let mut w = Work::new(&cfg, 2);
        let s = score_plan(&mut m, &mut w, &t, &strided_plan(41, 8, 8).unwrap(), 2);
        let nwin = n_windows(41, 8, 2);
        assert_eq!(nwin, 4);
        let wd = score_plan(&mut m, &mut w, &t, &windows_plan(nwin, 8), 2);
        for i in 0..nwin * 8 {
            assert_eq!(s[i].to_bits(), wd[i].to_bits(), "target {}", i + 1);
        }
        assert!(
            wd[nwin * 8..].iter().all(|x| x.is_nan()),
            "windows leaves the tail unscored"
        );
    }

    /// The probabilities `score_batch` forms from the hidden states are the ones the trainer's own loss reads:
    /// the mean nll over a batch of windows equals `eval_loss`.
    #[test]
    fn p_true_path_matches_the_trainer_loss() {
        let (mut m, cfg) = tiny();
        let t = text(80);
        let mut w = Work::new(&cfg, 4);
        let d = ce_crosscheck(&mut m, &mut w, &t, 4, 2);
        assert!(d < 1e-5, "p_true path and eval_loss differ by {d} nats");
        // a trained-a-little model too: the match must not depend on the init
        for _ in 0..5 {
            let x: Vec<usize> = (0..4 * 8).map(|i| t[i]).collect();
            let y: Vec<usize> = (0..4 * 8).map(|i| t[i + 1]).collect();
            m.step(&mut w, &x, &y, 1e-2);
        }
        let d = ce_crosscheck(&mut m, &mut w, &t, 4, 2);
        assert!(d < 1e-5, "after steps: {d} nats");
    }
}
