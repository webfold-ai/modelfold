//! `fold_scale` — one point on the data-size scaling curve for the byte-level count model, in the contract the
//! webtrain-harness reads: a last line `PTYK_METRICS {...}`.
//!
//! Trains `TokenCountLM` (vocab 256, so bits per token is bits per byte) on the first `--bytes` bytes of a file and
//! scores it on the LAST `--held-bytes` bytes of the same file, so every rung of a size sweep is scored on the same
//! held-out text. Training is the parallel fold; `--check-merge S` additionally folds `S` shards separately, merges
//! them in reverse order and compares the signature, link state and held-out bits with the one-pass fold (the
//! exactness gate).
//!
//!   cargo run --release --example fold_scale -- --data FILE --bytes 100000000 --order 6 \
//!       [--held-bytes 4000000] [--check-merge 4] [--path stream|bytes|u32] [--model token|byte] [--seed 0]
//!
//! `--path` picks how the training bytes reach the model (all three build the identical model; the exactness tests in
//! `arch.rs` and the equal `bits_per_byte` of the three paths on the same data say so):
//!   * `stream` (default): the file is streamed through `TokenCountLM::fold_stream` in `CHUNK_BYTES` pieces with an
//!     `order`-byte overlap. The training prefix is NEVER resident: memory is the model plus one chunk.
//!   * `bytes`: the prefix is read once as `Vec<u8>` (1 byte per input byte) and folded with `fold_ranges_par_bytes`.
//!   * `u32`: the legacy path — the prefix widened to `Vec<u32>` (4 bytes per input byte). Kept to measure against.
//!   * `serial`: the single-threaded reference `fold_range` on the same resident `u32` buffer (used to check that the
//!     parallel drain reproduces the serial fold, link-join order included).
//!
//! `--model byte` runs the byte `CountLM` (src/countlm.rs) instead, for the memory comparison (serial fold; the
//! prefix is held as `Vec<u8>`).
//!
//! `--dump-nll FILE` writes the probability of the TRUE byte at every scored held-out position (held bytes `1..len`: held
//! byte 0 has no context, as in `bits_per_byte`) as little-endian f32, plus `FILE.json` (offsets, data sha256, count, model
//! and flags). `gradient_bytes --dump-nll` scores the same positions, so `eval_report` can pair and mix the two. The count
//! model reads at most `order` bytes of context, taken from the held-out text itself (it never reads the training tail),
//! exactly as `bits_per_byte` does. The run also declares its data in PTYK_METRICS: digests of the whole file, the training
//! region and the held-out region (hashed after the timed phases), the offsets, and the unique versus presented training
//! bytes (a count fold presents each training byte once).
//!
//! Reads only the bytes it needs (the training prefix and the held-out suffix) for the fold and the score; the digests
//! stream the whole file once at the end.
//! `--seed` is accepted and ignored: counting is deterministic.
//!
//! Metrics added for scaling work: `peak_rss_kb` (`VmHWM` of this process at the end), `rss_after_fold_kb` (`VmHWM`
//! after the fold, before the freeze) and `bytes_per_input_byte` (= `table_bytes / train_bytes`).

use modelfold::{CountLM, TokenCountLM};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

#[path = "eval_common/mod.rs"]
mod eval_common;

/// Bytes streamed per `fold_stream` chunk.
const CHUNK_BYTES: usize = 8_000_000;
/// Positions per range for the legacy / resident-buffer paths.
const CHUNK_TOKENS: usize = 8_000_000;

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

fn die(msg: &str) -> ! {
    eprintln!("fold_scale: {msg}");
    std::process::exit(2)
}

/// A `kB` field of `/proc/self/status` (`VmHWM` = peak resident set, `VmRSS` = current), 0 if unavailable.
fn proc_status_kb(field: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(field))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
        })
        .unwrap_or(0)
}

fn read_bytes(f: &mut File, start: u64, len: usize) -> Vec<u8> {
    f.seek(SeekFrom::Start(start))
        .unwrap_or_else(|e| die(&format!("seek: {e}")));
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)
        .unwrap_or_else(|e| die(&format!("read: {e}")));
    buf
}

/// Fold bytes `[s, e)` of the file into `lm` by streaming, with the `order` bytes before `s` as context.
fn stream_range(lm: &mut TokenCountLM, f: &mut File, s: u64, e: u64, order: usize) {
    let pre = (s as usize).min(order);
    let prefix = read_bytes(f, s - pre as u64, pre);
    f.seek(SeekFrom::Start(s))
        .unwrap_or_else(|er| die(&format!("seek: {er}")));
    let n = lm
        .fold_stream(f, &prefix, e - s, CHUNK_BYTES)
        .unwrap_or_else(|er| die(&format!("stream: {er}")));
    if n != e - s {
        die(&format!("short read: {n} of {} bytes", e - s));
    }
}

/// What the run declares about its data and, with `--dump-nll`, the per-byte dump.
struct Decl {
    path: String,
    train_bytes: usize,
    held_start: u64,
    flags: String,
    seed: u64,
    dump: Option<String>,
}

impl Decl {
    /// Digest the data file (after every timed phase), write the `p_true` dump if asked (checking that it reproduces
    /// `bits_per_byte`), and return the declaration members for PTYK_METRICS, without a leading comma.
    fn declare(
        &self,
        model: &str,
        order: usize,
        held_len: usize,
        bits_per_byte: f64,
        p_true: &dyn Fn() -> Vec<f64>,
    ) -> String {
        let t = Instant::now();
        let held_end = self.held_start + held_len as u64;
        let dg = eval_common::file_digests(
            &self.path,
            (0, self.train_bytes as u64),
            (self.held_start, held_end),
        )
        .unwrap_or_else(|e| die(&format!("digest: {e}")));
        let scored = held_len.saturating_sub(1);
        let mut dump_diff = "null".to_string();
        if let Some(d) = &self.dump {
            let p = p_true();
            let bits = -p.iter().map(|x| x.log2()).sum::<f64>() / scored.max(1) as f64;
            if (bits - bits_per_byte).abs() > 1e-9 {
                die(&format!(
                    "the dump's mean bits {bits} differ from bits_per_byte {bits_per_byte}"
                ));
            }
            dump_diff = format!("{}", (bits - bits_per_byte).abs());
            let p32: Vec<f32> = p.iter().map(|&x| x as f32).collect();
            let side = eval_common::Sidecar {
                unit: "byte",
                model: format!("{model} order {order}"),
                flags: self.flags.clone(),
                data_path: self.path.clone(),
                data_sha256: dg.file.clone(),
                data_len: dg.file_len,
                train_start: 0,
                train_end: self.train_bytes as u64,
                eval_start: self.held_start,
                eval_len: held_len as u64,
                first_scored: self.held_start + 1,
                last_scored: held_end - 1,
                count: scored as u64,
                eval_mode: "full-context".to_string(),
                block: 0,
                stride: 0,
                context_bytes: order,
                seed: self.seed,
                dump_sha256: String::new(),
                extra: format!(
                    "\"train_sha256\":\"{}\",\"eval_sha256\":\"{}\"",
                    dg.train, dg.eval
                ),
            };
            eval_common::write_dump(d, &p32, side)
                .unwrap_or_else(|e| die(&format!("dump {d}: {e}")));
        }
        format!(
            "\"data_sha256\":\"{}\",\"data_len\":{},\"train_start\":0,\"train_end\":{},\"train_sha256\":\"{}\",\
             \"eval_start\":{},\"eval_end\":{held_end},\"eval_sha256\":\"{}\",\"scored_bytes\":{scored},\
             \"train_bytes_unique\":{},\"train_bytes_presented\":{},\"eval_mode\":\"full-context\",\"context_bytes\":{order},\
             \"eval_online\":false,\"frozen\":true,\"seed\":{},\"commit\":{},\"hardware\":{},\"dump\":{},\
             \"dump_crosscheck_abs_diff\":{dump_diff},\"digest_seconds\":{}",
            dg.file,
            dg.file_len,
            self.train_bytes,
            dg.train,
            self.held_start,
            dg.eval,
            self.train_bytes,
            self.train_bytes,
            self.seed,
            eval_common::json_str(&eval_common::commit()),
            eval_common::json_str(&eval_common::hardware()),
            self.dump
                .as_deref()
                .map_or("null".to_string(), eval_common::json_str),
            t.elapsed().as_secs_f64()
        )
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path: String = arg(&args, "--data").unwrap_or_else(|| die("--data FILE is required"));
    let bytes: usize = arg(&args, "--bytes").unwrap_or_else(|| die("--bytes N is required"));
    let order: usize = arg(&args, "--order").unwrap_or(6);
    let held_bytes: usize = arg(&args, "--held-bytes").unwrap_or(4_000_000);
    let check_shards: usize = arg(&args, "--check-merge").unwrap_or(0);
    let model: String = arg(&args, "--model").unwrap_or_else(|| "token".to_string());
    // `tokens` pre-sizes the tables for one entry per input byte (the library's `with_capacity`); `none` lets
    // them grow (default: it has the lower peak RSS at every size measured, at some cost in fold seconds; the
    // numbers are in docs/SCALING-LIMITS.md).
    // `consume` (default) freezes with `into_reader`, which frees the count tables while the reader is built;
    // `borrow` is the old `reader()` that keeps them alive. Same reader either way.
    let freeze: String = arg(&args, "--freeze").unwrap_or_else(|| "consume".to_string());
    let presize: String = arg(&args, "--presize").unwrap_or_else(|| "none".to_string());
    let how: String = arg(&args, "--path").unwrap_or_else(|| "stream".to_string());
    if !["stream", "bytes", "u32", "serial"].contains(&how.as_str()) {
        die("--path must be stream, bytes, u32 or serial");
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
    let held = read_bytes(&mut f, file_len - held_bytes as u64, held_bytes);
    let decl = Decl {
        path: path.clone(),
        train_bytes: bytes,
        held_start: file_len - held_bytes as u64,
        flags: args[1..].join(" "),
        seed: arg(&args, "--seed").unwrap_or(0),
        dump: arg(&args, "--dump-nll"),
    };

    if model == "byte" {
        let train = read_bytes(&mut f, 0, bytes);
        byte_model(
            &train,
            &held,
            order,
            bytes,
            held_bytes,
            freeze == "borrow",
            presize == "none",
            &decl,
        );
        return;
    }

    let t0 = Instant::now();
    let mut lm = if presize == "none" {
        TokenCountLM::new(order, 256)
    } else {
        TokenCountLM::with_capacity(order, 256, bytes)
    };
    // `train` stays empty on the stream path; the u32 buffer exists only on the legacy path.
    let mut train8: Vec<u8> = Vec::new();
    let mut train32: Vec<u32> = Vec::new();
    // Seconds spent reading the training bytes into memory outside the library (the resident-buffer paths);
    // the stream path reads inside `fold_stream`, which times it itself.
    let mut read_outside = 0.0f64;
    match how.as_str() {
        "stream" => stream_range(&mut lm, &mut f, 0, bytes as u64, order),
        "bytes" => {
            let tr = Instant::now();
            train8 = read_bytes(&mut f, 0, bytes);
            read_outside = tr.elapsed().as_secs_f64();
            let ranges = chunk_ranges(bytes);
            lm.fold_ranges_par_bytes(&train8, &ranges);
        }
        "serial" => {
            // The single-threaded reference fold (`fold_range`), u32 resident: the order every key sees its
            // link joins in is plain position order.
            let tr = Instant::now();
            train32 = read_bytes(&mut f, 0, bytes)
                .into_iter()
                .map(u32::from)
                .collect();
            read_outside = tr.elapsed().as_secs_f64();
            lm.fold_range(&train32, 0, bytes);
        }
        _ => {
            let tr = Instant::now();
            train32 = read_bytes(&mut f, 0, bytes)
                .into_iter()
                .map(u32::from)
                .collect();
            read_outside = tr.elapsed().as_secs_f64();
            let ranges = chunk_ranges(bytes);
            lm.fold_ranges_par(&train32, &ranges);
        }
    }
    let train_seconds = t0.elapsed().as_secs_f64();
    let phases = lm.fold_phases();
    let rss_after_fold_kb = proc_status_kb("VmHWM:");

    // Everything that reads the count tables comes BEFORE the freeze, so `--freeze consume` can free them.
    let sig = lm.signature();
    let link_sig = lm.link_signature();
    let link_conflicts = lm.link_conflicts();
    let entries = sig.1;
    let t1 = Instant::now();
    let reader = if freeze == "borrow" {
        lm.reader()
    } else {
        lm.into_reader()
    };
    let freeze_seconds = t1.elapsed().as_secs_f64();

    let t_score = Instant::now();
    // `bits_per_byte` on bytes is bit-identical to `bits_per_token` on the same bytes widened (tested).
    let bits_per_byte = if how == "u32" || how == "serial" {
        let held32: Vec<u32> = held.iter().map(|&b| u32::from(b)).collect();
        reader.bits_per_token(&held32)
    } else {
        reader.bits_per_byte(&held)
    };
    let score_seconds = t_score.elapsed().as_secs_f64();
    let table_bytes = reader.size_bytes();
    let peak_rss_kb = proc_status_kb("VmHWM:");
    let bytes_per_input_byte = table_bytes as f64 / bytes as f64;

    // The merge gate. Each shard is folded from the file by streaming (so no path holds the training prefix),
    // except on the legacy `u32` path, which folds shards out of its resident buffer as before.
    let mut merge_seconds = 0.0f64;
    let merge_exact = if check_shards > 1 {
        let step = bytes.div_ceil(check_shards);
        let mut parts: Vec<TokenCountLM> = Vec::new();
        let mut s = 0;
        while s < bytes {
            let e = (s + step).min(bytes);
            let mut p = TokenCountLM::with_capacity(order, 256, e - s);
            if how == "u32" || how == "serial" {
                p.fold_range(&train32, s, e);
            } else {
                stream_range(&mut p, &mut f, s as u64, e as u64, order);
            }
            parts.push(p);
            s = e;
        }
        let mut merged = TokenCountLM::with_capacity(order, 256, bytes);
        for p in parts.iter().rev() {
            merged.merge(p);
        }
        merge_seconds = merged.fold_phases().merge;
        let counts_ok = merged.signature() == sig && merged.link_signature() == link_sig;
        // Totals alone cannot see counts moved between keys, so also require identical predictions: the merged model
        // must score the held-out text with exactly the same bits per token as the one-pass fold.
        let merged_bpb = merged.reader().bits_per_byte(&held);
        counts_ok && merged_bpb.to_bits() == bits_per_byte.to_bits()
    } else {
        false
    };
    drop((train8, train32));

    // Phase accounting. The fold phases and the freeze must add up to `train_seconds + freeze_seconds`; what they
    // do not cover (loop glue, the `Vec` growth of the first batch, rayon fork/join between the timed regions) is
    // reported as `phase_other_seconds`, and the run says so when it exceeds the tolerance. Merge and score run
    // after the freeze, so they are reported but are not part of this sum. The serial path is not instrumented
    // (one `fold_range` call, no batches), so its fold lands entirely in `other` and the check is skipped.
    let wall = train_seconds + freeze_seconds;
    let timed = read_outside
        + phases.read
        + phases.partition
        + phases.accumulate
        + phases.link
        + phases.free;
    let phase_sum = timed + freeze_seconds;
    let phase_other = wall - phase_sum;
    let tolerance = (0.02 * wall).max(0.05);
    let phase_checked = how != "serial";
    let phase_sum_ok = phase_checked && phase_other >= -1e-3 && phase_other <= tolerance;
    let phase_read = read_outside + phases.read;

    // `P(true byte)` of the held positions `1..` through the reader's `prob` (the same read `bits_per_byte` makes).
    let declared = decl.declare("TokenCountLM", order, held_bytes, bits_per_byte, &|| {
        let mut ctx: Vec<u32> = Vec::with_capacity(order);
        (1..held.len())
            .map(|i| {
                ctx.clear();
                ctx.extend(
                    held[i.saturating_sub(order)..i]
                        .iter()
                        .map(|&b| u32::from(b)),
                );
                reader.prob(&ctx, u32::from(held[i]))
            })
            .collect()
    });

    println!(
        "fold_scale[{how}]: {bytes} train bytes, {held_bytes} held bytes, order {order}: {bits_per_byte:.4} bits/byte, \
         {entries} entries, table {table_bytes} B, fold {train_seconds:.1}s, freeze {freeze_seconds:.1}s, peak RSS {peak_rss_kb} kB"
    );
    println!(
        "fold_scale: phases read {phase_read:.2}s partition {:.2}s accumulate {:.2}s link {:.2}s free {:.2}s freeze {freeze_seconds:.2}s | other {phase_other:.2}s of {wall:.2}s (tolerance {tolerance:.2}s: {}) | merge {merge_seconds:.2}s score {score_seconds:.2}s | {} batches",
        phases.partition,
        phases.accumulate,
        phases.link,
        phases.free,
        if !phase_checked { "not instrumented" } else if phase_sum_ok { "ok" } else { "EXCEEDED" },
        phases.batches
    );
    if check_shards > 1 {
        println!("fold_scale: merge of {check_shards} shards in reverse order equals one pass (totals, link state and held-out bits): {merge_exact}");
    }
    println!(
        "PTYK_METRICS {{\"bits_per_byte\":{bits_per_byte},\"table_bytes\":{table_bytes},\"train_seconds\":{train_seconds},\
         \"freeze_seconds\":{freeze_seconds},\"entries\":{entries},\"link_conflicts\":{link_conflicts},\
         \"train_bytes\":{bytes},\"held_bytes\":{held_bytes},\"order\":{order},\"merge_exact\":{merge_exact},\
         \"peak_rss_kb\":{peak_rss_kb},\"rss_after_fold_kb\":{rss_after_fold_kb},\"bytes_per_input_byte\":{bytes_per_input_byte},\
         \"phase_read_seconds\":{phase_read},\"phase_partition_seconds\":{},\"phase_accumulate_seconds\":{},\"phase_link_seconds\":{},\"phase_free_seconds\":{},\
         \"phase_merge_seconds\":{merge_seconds},\"phase_freeze_seconds\":{freeze_seconds},\"phase_score_seconds\":{score_seconds},\
         \"phase_other_seconds\":{phase_other},\"phase_sum_seconds\":{phase_sum},\"phase_tolerance_seconds\":{tolerance},\
         \"phase_checked\":{phase_checked},\"phase_sum_ok\":{phase_sum_ok},\"phase_batches\":{},{declared}}}",
        phases.partition, phases.accumulate, phases.link, phases.free, phases.batches
    );
}

fn chunk_ranges(n: usize) -> Vec<(usize, usize)> {
    (0..n)
        .step_by(CHUNK_TOKENS)
        .map(|s| (s, (s + CHUNK_TOKENS).min(n)))
        .collect()
}

/// The byte-level `CountLM` (src/countlm.rs) on the same split, for the memory comparison.
fn byte_model(
    train: &[u8],
    held: &[u8],
    order: usize,
    bytes: usize,
    held_bytes: usize,
    borrow: bool,
    grow: bool,
    decl: &Decl,
) {
    let t0 = Instant::now();
    let mut lm = if grow {
        CountLM::new(order)
    } else {
        CountLM::with_capacity(order, train.len())
    };
    lm.fold(train);
    let train_seconds = t0.elapsed().as_secs_f64();
    let rss_after_fold_kb = proc_status_kb("VmHWM:");
    let entries = lm.signature().1;
    let t1 = Instant::now();
    let reader = if borrow {
        lm.reader()
    } else {
        lm.into_reader()
    };
    let freeze_seconds = t1.elapsed().as_secs_f64();
    let bits_per_byte = reader.bits_per_byte(held);
    let table_bytes = reader.size_bytes();
    let peak_rss_kb = proc_status_kb("VmHWM:");
    let bytes_per_input_byte = table_bytes as f64 / bytes as f64;
    let declared = decl.declare("CountLM", order, held_bytes, bits_per_byte, &|| {
        reader.p_true_all(held)
    });
    println!(
        "fold_scale[byte]: {bytes} train bytes, {held_bytes} held bytes, order {order}: {bits_per_byte:.4} bits/byte, \
         {entries} entries, table {table_bytes} B, fold {train_seconds:.1}s, freeze {freeze_seconds:.1}s, peak RSS {peak_rss_kb} kB"
    );
    println!(
        "PTYK_METRICS {{\"model\":\"byte\",\"bits_per_byte\":{bits_per_byte},\"table_bytes\":{table_bytes},\"train_seconds\":{train_seconds},\
         \"freeze_seconds\":{freeze_seconds},\"entries\":{entries},\"train_bytes\":{bytes},\"held_bytes\":{held_bytes},\"order\":{order},\
         \"peak_rss_kb\":{peak_rss_kb},\"rss_after_fold_kb\":{rss_after_fold_kb},\"bytes_per_input_byte\":{bytes_per_input_byte},{declared}}}"
    );
}
