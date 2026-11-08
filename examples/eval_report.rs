//! `eval_report` — compare two or more models scored on the SAME held-out bytes, from their `--dump-nll` dumps
//! (`gradient_bytes`, `fold_scale`): little-endian f32 `p_true` (the probability of the true byte) plus `FILE.json`.
//!
//!   cargo run --release --example eval_report -- A.f32 B.f32 [C.f32 ...] [--block 4096] [--resamples 2000]
//!       [--seed N] [--data FILE] [--truncate-to-common] [--bucket-by I]
//!
//! It refuses dumps that are not the same positions of the same data (different data sha256, first scored byte or
//! count; `--truncate-to-common` keeps the common prefix when only the count differs, e.g. a `windows` dump that
//! drops a tail against a full dump), a dump whose bytes do not hash to its sidecar, and any `p_true` outside (0, 1].
//!
//! Prints, with the delta always `bits(first) - bits(second)` per byte (negative: the first model is better):
//!   * bits/byte per model;
//!   * the paired difference of every model pair with a 95% percentile interval from a MOVING-BLOCK bootstrap over
//!     contiguous blocks (`--block` bytes, default 4096; `--resamples`, default 2000; fixed `--seed`). Byte-level
//!     resampling treats the per-byte losses as independent, but they are not: neighbouring bytes share context and
//!     repeat words and passages, so their losses are strongly autocorrelated and an i.i.d. resample gives an
//!     interval that is far too narrow. Resampling contiguous blocks keeps that dependence inside each block.
//!   * loss by the context length the reference model had at each position (`--bucket-by`, default the first dump
//!     with a transformer geometry): 0-7, 8-31, 32-127, 128+ bytes, for every model on those same positions;
//!   * loss by byte class (letters, digits, whitespace, punctuation, control, high bytes), needs the data file;
//!   * the rare-versus-frequent split is NOT computed: it needs the training-set frequency of each byte's word-like
//!     token, and the dumps carry no training text (skipped, and said so);
//!   * for every pair, the best fixed weight `lambda` of `p = lambda*p1 + (1-lambda)*p2`, CHOSEN on the first half of
//!     the held-out bytes and EVALUATED on the second half only, with its interval (a weight tuned and scored on the
//!     same bytes would be optimistic).
//!
//! The last line is `PTYK_EVAL {...}`.

use std::process::exit;

#[path = "eval_common/mod.rs"]
mod eval_common;

fn die(msg: &str) -> ! {
    eprintln!("eval_report: {msg}");
    exit(2)
}

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

/// The fields of a sidecar the report needs.
#[derive(Clone, Debug)]
struct Meta {
    unit: String,
    model: String,
    data_path: String,
    data_sha256: String,
    first_scored: u64,
    count: u64,
    eval_len: u64,
    eval_mode: String,
    block: usize,
    stride: usize,
    dump_sha256: String,
}

impl Meta {
    fn parse(v: &serde_json::Value) -> Result<Meta, String> {
        let s = |k: &str| {
            v[k].as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("sidecar field {k} missing"))
        };
        let n = |k: &str| {
            v[k].as_u64()
                .ok_or_else(|| format!("sidecar field {k} missing"))
        };
        Ok(Meta {
            unit: s("unit")?,
            model: s("model")?,
            data_path: s("data_path")?,
            data_sha256: s("data_sha256")?,
            first_scored: n("first_scored")?,
            count: n("count")?,
            eval_len: n("eval_len")?,
            eval_mode: s("eval_mode")?,
            block: n("block")? as usize,
            stride: n("stride")? as usize,
            dump_sha256: s("dump_sha256")?,
        })
    }
}

/// Whether `b` scores the same positions of the same data as `a`; the common prefix length if `truncate`.
fn compatible(a: &Meta, b: &Meta, truncate: bool) -> Result<u64, String> {
    if a.unit != b.unit || (a.unit != "byte" && a.unit != "token") {
        return Err(format!(
            "dumps are per {} and per {}: only dumps of the same unit (byte or token) can be paired",
            a.unit, b.unit
        ));
    }
    if a.data_sha256 != b.data_sha256 {
        return Err(format!(
            "different data: sha256 {} vs {}",
            a.data_sha256, b.data_sha256
        ));
    }
    if a.first_scored != b.first_scored {
        return Err(format!(
            "different first scored byte: {} vs {}",
            a.first_scored, b.first_scored
        ));
    }
    if a.count != b.count && !truncate {
        return Err(format!(
            "different counts: {} vs {} (the tail of one model's positions is not scored by the other; \
             --truncate-to-common compares on the common prefix)",
            a.count, b.count
        ));
    }
    Ok(a.count.min(b.count))
}

/// `Err` naming the first `p` that is not in (0, 1] (NaN included).
fn check_range(p: &[f32]) -> Result<(), String> {
    match p.iter().position(|&x| !(x > 0.0 && x <= 1.0)) {
        Some(i) => Err(format!("p_true[{i}] = {} is not in (0, 1]", p[i])),
        None => Ok(()),
    }
}

#[inline]
fn bits(p: f32) -> f64 {
    -f64::from(p).log2()
}

/// Per-byte bits of one dump.
fn bits_vec(p: &[f32]) -> Vec<f64> {
    p.iter().map(|&x| bits(x)).collect()
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len().max(1) as f64
}

/// SplitMix64: a small fixed-seed generator, so the intervals reproduce.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Mean of `d` and its 95% percentile interval from a moving-block bootstrap: each resample draws
/// `ceil(n / block)` blocks of `block` consecutive entries, starting anywhere in `0..=n-block` (overlapping blocks),
/// and takes the mean of the draw. `block = 1` is the ordinary byte-level bootstrap.
fn block_bootstrap(d: &[f64], block: usize, resamples: usize, seed: u64) -> (f64, f64, f64) {
    let n = d.len();
    if n == 0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let l = block.clamp(1, n);
    let k = n.div_ceil(l);
    let mut pre = Vec::with_capacity(n + 1);
    pre.push(0.0);
    let mut run = 0.0;
    for &x in d {
        run += x;
        pre.push(run);
    }
    let mut g = Rng(seed);
    let mut means: Vec<f64> = (0..resamples)
        .map(|_| {
            let mut s = 0.0;
            for _ in 0..k {
                let a = g.below(n - l + 1);
                s += pre[a + l] - pre[a];
            }
            s / (k * l) as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    let q = |f: f64| means[((resamples.saturating_sub(1)) as f64 * f).round() as usize];
    (mean(d), q(0.025), q(0.975))
}

/// Mean bits of `lambda*p1 + (1-lambda)*p2` over the bytes.
fn mix_mean_bits(p1: &[f32], p2: &[f32], lam: f64) -> f64 {
    let mut s = 0.0;
    for (&a, &b) in p1.iter().zip(p2) {
        s -= (lam * f64::from(a) + (1.0 - lam) * f64::from(b)).log2();
    }
    s / p1.len().max(1) as f64
}

/// The fixed weight on `p1` minimizing the mean bits of `lambda*p1 + (1-lambda)*p2` over the slices given: a grid
/// of 0.01 on [0, 1], then 0.001 steps around the best grid point. Pass ONLY the selection half.
fn choose_lambda(p1: &[f32], p2: &[f32]) -> f64 {
    let best = |lo: f64, hi: f64, step: f64| {
        let n = ((hi - lo) / step).round() as usize;
        (0..=n)
            .map(|i| lo + i as f64 * step)
            .map(|l| (l, mix_mean_bits(p1, p2, l.clamp(0.0, 1.0))))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0.5, |x| x.0)
    };
    let coarse = best(0.0, 1.0, 0.01);
    best((coarse - 0.01).max(0.0), (coarse + 0.01).min(1.0), 0.001).clamp(0.0, 1.0)
}

/// Choose lambda on the FIRST half of the bytes only. Returns it and the split point (the evaluation starts there).
fn split_lambda(p1: &[f32], p2: &[f32]) -> (f64, usize) {
    let h = p1.len() / 2;
    (choose_lambda(&p1[..h], &p2[..h]), h)
}

/// Byte classes of the report.
const CLASSES: [&str; 6] = [
    "letters",
    "digits",
    "whitespace",
    "punctuation",
    "control",
    "high bytes",
];

fn class_of(b: u8) -> usize {
    match b {
        b'A'..=b'Z' | b'a'..=b'z' => 0,
        b'0'..=b'9' => 1,
        b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c => 2,
        0x21..=0x7e => 3,
        0x80..=0xff => 5,
        _ => 4,
    }
}

/// Context-length buckets (bytes the reference model read): the labels, and the bucket of a length.
const BUCKETS: [&str; 4] = ["0-7", "8-31", "32-127", "128+"];

fn bucket_of(ctx: u32) -> usize {
    match ctx {
        0..=7 => 0,
        8..=31 => 1,
        32..=127 => 2,
        _ => 3,
    }
}

fn short(path: &str) -> String {
    path.rsplit('/').next().unwrap_or(path).to_string()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let valued = ["--block", "--resamples", "--seed", "--data", "--bucket-by"];
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if valued.contains(&args[i].as_str()) {
            i += 2;
        } else if args[i].starts_with("--") {
            i += 1;
        } else {
            files.push(args[i].clone());
            i += 1;
        }
    }
    if files.len() < 2 {
        die("give two or more p_true dumps");
    }
    let block: usize = arg(&args, "--block").unwrap_or(4096);
    let resamples: usize = arg(&args, "--resamples").unwrap_or(2000);
    let seed: u64 = arg(&args, "--seed").unwrap_or(0x5eed);
    let truncate = args.iter().any(|a| a == "--truncate-to-common");
    if resamples < 20 {
        die("--resamples must be at least 20");
    }

    let mut metas = Vec::new();
    let mut ps: Vec<Vec<f32>> = Vec::new();
    for f in &files {
        let js = std::fs::read_to_string(format!("{f}.json"))
            .unwrap_or_else(|e| die(&format!("{f}.json: {e}")));
        let v: serde_json::Value =
            serde_json::from_str(&js).unwrap_or_else(|e| die(&format!("{f}.json: {e}")));
        let m = Meta::parse(&v).unwrap_or_else(|e| die(&format!("{f}.json: {e}")));
        let p = eval_common::read_ptrue(f).unwrap_or_else(|e| die(&format!("{f}: {e}")));
        let h = eval_common::sha256_file(f).unwrap_or_else(|e| die(&format!("{f}: {e}")));
        if h != m.dump_sha256 {
            die(&format!("{f} does not hash to its sidecar's dump_sha256"));
        }
        if p.len() as u64 != m.count {
            die(&format!(
                "{f} holds {} entries, its sidecar says {}",
                p.len(),
                m.count
            ));
        }
        check_range(&p).unwrap_or_else(|e| die(&format!("{f}: {e}")));
        metas.push(m);
        ps.push(p);
    }
    let mut n = metas[0].count;
    for (f, m) in files.iter().zip(&metas).skip(1) {
        n = n.min(compatible(&metas[0], m, truncate).unwrap_or_else(|e| die(&format!("{f}: {e}"))));
    }
    let n = n as usize;
    for p in &mut ps {
        p.truncate(n);
    }
    println!(
        "eval_report: {} models on the same {n} held-out bytes (first scored byte {}, data sha256 {}); every p_true is in (0, 1]: checked",
        files.len(),
        metas[0].first_scored,
        &metas[0].data_sha256[..16]
    );
    if metas[0].unit == "token" {
        println!("  (unit: token: below, every \"byte\" and every \"bits/byte\" means one token and bits per token)");
    }
    let names: Vec<String> = files.iter().map(|f| short(f)).collect();
    let bv: Vec<Vec<f64>> = ps.iter().map(|p| bits_vec(p)).collect();
    let k = files.len();

    println!("\nbits/byte per model");
    for j in 0..k {
        println!(
            "  {:<28} {:.4}   ({} {}{})",
            names[j],
            mean(&bv[j]),
            metas[j].model,
            metas[j].eval_mode,
            if metas[j].block > 0 {
                format!(" block {} stride {}", metas[j].block, metas[j].stride)
            } else {
                String::new()
            }
        );
    }

    let pairs: Vec<(usize, usize)> = (0..k)
        .flat_map(|a| (a + 1..k).map(move |b| (a, b)))
        .collect();
    println!(
        "\npaired difference, bits/byte, first minus second, 95% moving-block bootstrap interval (block {block}, {resamples} resamples, seed {seed:#x})"
    );
    let mut json_pairs = Vec::new();
    for &(a, b) in &pairs {
        let d: Vec<f64> = bv[a].iter().zip(&bv[b]).map(|(x, y)| x - y).collect();
        let (m, lo, hi) = block_bootstrap(&d, block, resamples, seed);
        let (_, ilo, ihi) = block_bootstrap(&d, 1, resamples, seed);
        println!(
            "  {} - {}: {m:+.4}  [{lo:+.4}, {hi:+.4}]   (byte-level resampling would give [{ilo:+.4}, {ihi:+.4}]: too narrow)",
            names[a], names[b]
        );
        json_pairs.push(format!(
            "{{\"a\":{},\"b\":{},\"diff\":{m},\"lo\":{lo},\"hi\":{hi}}}",
            eval_common::json_str(&names[a]),
            eval_common::json_str(&names[b])
        ));
    }

    // position-in-context buckets, by the reference model's context length at each position
    let token_unit = metas[0].unit == "token";
    let by = if token_unit {
        None // the geometry of a token dump is in tokens; the bucket edges are bytes
    } else {
        arg::<usize>(&args, "--bucket-by").or_else(|| metas.iter().position(|m| m.block > 0))
    };
    println!("\nloss by context length (bytes the reference model read at that position)");
    let mut json_buckets = Vec::new();
    match by {
        Some(r) if metas[r].block > 0 => {
            let m = &metas[r];
            let ctx: Vec<u32> = if m.eval_mode == "windows" {
                (1..=n).map(|t| eval_common::windows_ctx_len(t, m.block)).collect()
            } else {
                eval_common::strided_ctx_lens(m.eval_len as usize, m.block, m.stride)
                    .unwrap_or_else(|| die("cannot rebuild the reference geometry"))
            };
            println!("  reference: {} ({} block {} stride {})", names[r], m.eval_mode, m.block, m.stride);
            let mut sums = vec![vec![0f64; k]; BUCKETS.len()];
            let mut cnt = vec![0usize; BUCKETS.len()];
            for t in 0..n {
                let bk = bucket_of(ctx[t]);
                cnt[bk] += 1;
                for j in 0..k {
                    sums[bk][j] += bv[j][t];
                }
            }
            print!("  {:<8} {:>9}", "context", "bytes");
            for nm in &names {
                print!(" {:>14}", short(nm).chars().take(14).collect::<String>());
            }
            for &(a, b) in &pairs {
                print!(" {:>10}", format!("d{a}-{b}"));
            }
            println!();
            for bk in 0..BUCKETS.len() {
                if cnt[bk] == 0 {
                    continue;
                }
                let c = cnt[bk] as f64;
                print!("  {:<8} {:>9}", BUCKETS[bk], cnt[bk]);
                for j in 0..k {
                    print!(" {:>14.4}", sums[bk][j] / c);
                }
                for &(a, b) in &pairs {
                    print!(" {:>+10.4}", (sums[bk][a] - sums[bk][b]) / c);
                }
                println!();
                json_buckets.push(format!(
                    "{{\"context\":\"{}\",\"bytes\":{},\"bits\":[{}]}}",
                    BUCKETS[bk],
                    cnt[bk],
                    (0..k).map(|j| format!("{}", sums[bk][j] / c)).collect::<Vec<_>>().join(",")
                ));
            }
            println!("  (d{{a}}-{{b}} is the column a minus column b; the count models read at most their order, the transformer up to its block)");
        }
        _ => println!("  skipped: no dump carries a transformer geometry (block/stride), so there is no context length to bucket by"),
    }

    // byte classes need the data bytes
    println!("\nloss by byte class");
    let data_path: String = arg(&args, "--data").unwrap_or_else(|| metas[0].data_path.clone());
    let mut json_classes = Vec::new();
    match std::fs::metadata(&data_path) {
        _ if token_unit => {
            println!("  skipped: the dumps are per token, so there is no byte under each loss")
        }
        Ok(_) => {
            let h = eval_common::sha256_file(&data_path)
                .unwrap_or_else(|e| die(&format!("{data_path}: {e}")));
            if h != metas[0].data_sha256 {
                die(&format!(
                    "{data_path} does not hash to the dumps' data sha256"
                ));
            }
            let bytes = eval_common::read_span(&data_path, metas[0].first_scored, n)
                .unwrap_or_else(|e| die(&format!("{data_path}: {e}")));
            let mut sums = vec![vec![0f64; k]; CLASSES.len()];
            let mut cnt = vec![0usize; CLASSES.len()];
            for t in 0..n {
                let c = class_of(bytes[t]);
                cnt[c] += 1;
                for j in 0..k {
                    sums[c][j] += bv[j][t];
                }
            }
            print!("  {:<12} {:>9} {:>7}", "class", "bytes", "share");
            for nm in &names {
                print!(" {:>14}", short(nm).chars().take(14).collect::<String>());
            }
            for &(a, b) in &pairs {
                print!(" {:>10}", format!("d{a}-{b}"));
            }
            println!();
            for c in 0..CLASSES.len() {
                if cnt[c] == 0 {
                    continue;
                }
                let cf = cnt[c] as f64;
                print!(
                    "  {:<12} {:>9} {:>6.1}%",
                    CLASSES[c],
                    cnt[c],
                    100.0 * cf / n as f64
                );
                for j in 0..k {
                    print!(" {:>14.4}", sums[c][j] / cf);
                }
                for &(a, b) in &pairs {
                    print!(" {:>+10.4}", (sums[c][a] - sums[c][b]) / cf);
                }
                println!();
                json_classes.push(format!(
                    "{{\"class\":\"{}\",\"bytes\":{},\"bits\":[{}]}}",
                    CLASSES[c],
                    cnt[c],
                    (0..k)
                        .map(|j| format!("{}", sums[c][j] / cf))
                        .collect::<Vec<_>>()
                        .join(",")
                ));
            }
        }
        Err(_) => println!("  skipped: data file {data_path} not found (pass --data FILE)"),
    }
    println!("\nrare-vs-frequent split: skipped (it needs the training-set frequency of each byte's word-like token; the dumps carry no training text)");

    // interpolation: chosen on the first half, evaluated on the second half only
    println!("\ninterpolation p = lambda*p_first + (1-lambda)*p_second, lambda chosen on the FIRST half ({} bytes), scored on the SECOND half ({} bytes) only", n / 2, n - n / 2);
    let mut json_mix = Vec::new();
    for &(a, b) in &pairs {
        let (lam, h) = split_lambda(&ps[a], &ps[b]);
        let (pa, pb) = (&ps[a][h..], &ps[b][h..]);
        let bm: Vec<f64> = pa
            .iter()
            .zip(pb)
            .map(|(&x, &y)| -(lam * f64::from(x) + (1.0 - lam) * f64::from(y)).log2())
            .collect();
        let (ba, bb) = (&bv[a][h..], &bv[b][h..]);
        let d_a: Vec<f64> = bm.iter().zip(ba).map(|(x, y)| x - y).collect();
        let d_b: Vec<f64> = bm.iter().zip(bb).map(|(x, y)| x - y).collect();
        let (mm, mlo, mhi) = block_bootstrap(&bm, block, resamples, seed);
        let (da, dalo, dahi) = block_bootstrap(&d_a, block, resamples, seed);
        let (db, dblo, dbhi) = block_bootstrap(&d_b, block, resamples, seed);
        println!(
            "  {} + {}: lambda {lam:.3} (weight on {})",
            names[a], names[b], names[a]
        );
        println!(
            "    second-half bits/byte: mix {mm:.4} [{mlo:.4}, {mhi:.4}]   {} {:.4}   {} {:.4}",
            names[a],
            mean(ba),
            names[b],
            mean(bb)
        );
        println!(
            "    mix minus {}: {da:+.4} [{dalo:+.4}, {dahi:+.4}]   mix minus {}: {db:+.4} [{dblo:+.4}, {dbhi:+.4}]",
            names[a], names[b]
        );
        json_mix.push(format!(
            "{{\"a\":{},\"b\":{},\"lambda\":{lam},\"selection_bytes\":{h},\"eval_bytes\":{},\"mix_bits\":{mm},\"mix_lo\":{mlo},\"mix_hi\":{mhi},\
             \"a_bits\":{},\"b_bits\":{},\"mix_minus_a\":{da},\"mix_minus_a_lo\":{dalo},\"mix_minus_a_hi\":{dahi},\
             \"mix_minus_b\":{db},\"mix_minus_b_lo\":{dblo},\"mix_minus_b_hi\":{dbhi}}}",
            eval_common::json_str(&names[a]),
            eval_common::json_str(&names[b]),
            n - h,
            mean(ba),
            mean(bb)
        ));
    }

    println!(
        "PTYK_EVAL {{\"n\":{n},\"first_scored\":{},\"data_sha256\":\"{}\",\"block\":{block},\"resamples\":{resamples},\"seed\":{seed},\
         \"models\":[{}],\"bits\":[{}],\"pairs\":[{}],\"buckets\":[{}],\"classes\":[{}],\"mix\":[{}],\"rare_vs_frequent\":\"skipped\"}}",
        metas[0].first_scored,
        metas[0].data_sha256,
        names.iter().map(|s| eval_common::json_str(s)).collect::<Vec<_>>().join(","),
        (0..k).map(|j| format!("{}", mean(&bv[j]))).collect::<Vec<_>>().join(","),
        json_pairs.join(","),
        json_buckets.join(","),
        json_classes.join(","),
        json_mix.join(",")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut g = Rng(seed);
        (0..n)
            .map(|_| (g.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5)
            .collect()
    }

    /// A paired difference of exactly zero, and a symmetric noisy one, both give an interval containing 0.
    #[test]
    fn zero_difference_interval_contains_zero() {
        let (m, lo, hi) = block_bootstrap(&vec![0.0; 5000], 4096, 200, 1);
        assert!(m == 0.0 && lo == 0.0 && hi == 0.0, "{m} {lo} {hi}");
        let d = noise(20_000, 7);
        let (m, lo, hi) = block_bootstrap(&d, 512, 1000, 3);
        assert!(m.abs() < 0.01);
        assert!(lo < 0.0 && 0.0 < hi, "[{lo}, {hi}] must contain 0");
    }

    /// A constant shift on top of the same noise gives an interval that excludes 0 and brackets the shift.
    #[test]
    fn constant_shift_interval_excludes_zero() {
        let d: Vec<f64> = noise(20_000, 7).into_iter().map(|x| x + 0.05).collect();
        let (m, lo, hi) = block_bootstrap(&d, 512, 1000, 3);
        assert!(lo > 0.0, "[{lo}, {hi}] must exclude 0");
        assert!(lo < 0.05 && 0.05 < hi && (m - 0.05).abs() < 0.01);
        // the same seed reproduces the interval exactly
        assert_eq!(block_bootstrap(&d, 512, 1000, 3), (m, lo, hi));
    }

    /// Why blocks: on autocorrelated losses the block interval is wider than the byte-level one.
    #[test]
    fn blocks_widen_the_interval_of_autocorrelated_data() {
        let e = noise(40_000, 11);
        let mut x = 0.0;
        let d: Vec<f64> = e
            .iter()
            .map(|&u| {
                x = 0.98 * x + u;
                x
            })
            .collect();
        let (_, lo1, hi1) = block_bootstrap(&d, 1, 1000, 5);
        let (_, lo2, hi2) = block_bootstrap(&d, 2048, 1000, 5);
        assert!(
            hi2 - lo2 > 2.0 * (hi1 - lo1),
            "block {} vs byte {}",
            hi2 - lo2,
            hi1 - lo1
        );
    }

    /// The weight is chosen on the first half only: changing the second half cannot move it, and it equals the
    /// choice made on the first-half slices alone; a model that is better on the first half and worse on the second
    /// still gets the first-half weight.
    #[test]
    fn lambda_is_chosen_on_the_first_half_only() {
        let n = 2000;
        let mut p1 = vec![0.0f32; n];
        let mut p2 = vec![0.0f32; n];
        for i in 0..n {
            if i < n / 2 {
                p1[i] = 0.8;
                p2[i] = 0.1;
            } else {
                p1[i] = 0.1;
                p2[i] = 0.8;
            }
        }
        let (lam, h) = split_lambda(&p1, &p2);
        assert_eq!(h, n / 2);
        assert!(lam > 0.95, "first half prefers model 1 outright: {lam}");
        assert_eq!(lam, choose_lambda(&p1[..h], &p2[..h]));
        // scribble over the second half: same weight
        let mut q1 = p1.clone();
        let mut q2 = p2.clone();
        for i in h..n {
            q1[i] = 0.5;
            q2[i] = 0.001;
        }
        assert_eq!(split_lambda(&q1, &q2).0, lam);
        // and scored on the second half the chosen weight is worse than the better single model there
        assert!(mix_mean_bits(&p1[h..], &p2[h..], lam) > mix_mean_bits(&p2[h..], &p1[h..], 1.0));
    }

    /// Two models that err in different places: the mix on held-out bytes beats both and lambda is interior.
    #[test]
    fn lambda_is_interior_for_complementary_models() {
        let n = 4000;
        let p1: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 0.9 } else { 0.1 }).collect();
        let p2: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 0.1 } else { 0.9 }).collect();
        let (lam, h) = split_lambda(&p1, &p2);
        assert!((lam - 0.5).abs() < 0.01, "{lam}");
        assert!(mix_mean_bits(&p1[h..], &p2[h..], lam) < mix_mean_bits(&p1[h..], &p2[h..], 1.0));
    }

    #[test]
    fn range_check_rejects_zero_above_one_and_nan() {
        assert!(check_range(&[1.0, 0.5, 1e-30]).is_ok());
        assert!(check_range(&[0.5, 0.0]).is_err());
        assert!(check_range(&[0.5, 1.000_001]).is_err());
        assert!(check_range(&[f32::NAN]).is_err());
        assert!(check_range(&[-0.1]).is_err());
    }

    fn meta(hash: &str, first: u64, count: u64) -> Meta {
        Meta {
            unit: "byte".to_string(),
            model: "m".to_string(),
            data_path: "d".to_string(),
            data_sha256: hash.to_string(),
            first_scored: first,
            count,
            eval_len: count + 1,
            eval_mode: "strided".to_string(),
            block: 8,
            stride: 4,
            dump_sha256: String::new(),
        }
    }

    /// Dumps of other data, other positions or another count are refused (the count only when not truncating).
    #[test]
    fn mismatched_positions_are_refused() {
        let a = meta("aa", 10, 100);
        assert_eq!(compatible(&a, &meta("aa", 10, 100), false), Ok(100));
        assert!(compatible(&a, &meta("bb", 10, 100), false).is_err());
        assert!(compatible(&a, &meta("aa", 11, 100), false).is_err());
        assert!(compatible(&a, &meta("aa", 10, 90), false).is_err());
        assert_eq!(compatible(&a, &meta("aa", 10, 90), true), Ok(90));
        let mut t = meta("aa", 10, 100);
        t.unit = "token".to_string();
        assert!(compatible(&a, &t, true).is_err());
    }

    #[test]
    fn classes_and_buckets() {
        assert_eq!(class_of(b'a'), 0);
        assert_eq!(class_of(b'7'), 1);
        assert_eq!(class_of(b'\n'), 2);
        assert_eq!(class_of(b'.'), 3);
        assert_eq!(class_of(0x01), 4);
        assert_eq!(class_of(0xe9), 5);
        assert_eq!(
            [1, 7, 8, 31, 32, 127, 128, 500].map(bucket_of),
            [0, 0, 1, 1, 2, 2, 3, 3]
        );
    }
}
