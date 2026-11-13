//! Shared pieces of the evaluation contract (docs/GRADIENT-BASELINE.md, "Evaluation contract"), included by
//! `gradient_bytes`, `fold_scale`, `climbmix_train` and `eval_report` with `#[path = "eval_common/mod.rs"] mod eval_common;`.
//! This is a subdirectory with no `main.rs`, so cargo does not build it as an example of its own.
//!
//! * the `p_true` dump: the probability the model gave the TRUE byte (not the nll, so two models can be mixed
//!   offline), little-endian `f32`, one entry per scored byte in held-out order, plus a sidecar `FILE.json`;
//! * the file digests (whole file, training region, held-out region) streamed in 8 MB pieces;
//! * the strided-window plan and the per-position context length it implies.

#![allow(dead_code)]

use apeiron::map::hashtrinity::crypto::{to_hex, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};

/// Bytes hashed per read.
const HASH_CHUNK: usize = 8 << 20;

/// SHA-256 digests (lowercase hex) of the whole data file and of two byte ranges of it.
pub struct Digests {
    pub file: String,
    pub train: String,
    pub eval: String,
    pub file_len: u64,
}

/// Stream `path` once and return the digest of the whole file and of `[train.0, train.1)` and `[eval.0, eval.1)`.
pub fn file_digests(path: &str, train: (u64, u64), eval: (u64, u64)) -> std::io::Result<Digests> {
    let mut f = File::open(path)?;
    let (mut whole, mut tr, mut ev) = (Sha256::new(), Sha256::new(), Sha256::new());
    let mut buf = vec![0u8; HASH_CHUNK];
    let mut pos = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let (a, b) = (pos, pos + n as u64);
        whole.update(&buf[..n]);
        for (h, r) in [(&mut tr, train), (&mut ev, eval)] {
            let (lo, hi) = (a.max(r.0), b.min(r.1));
            if lo < hi {
                h.update(&buf[(lo - a) as usize..(hi - a) as usize]);
            }
        }
        pos = b;
    }
    Ok(Digests {
        file: to_hex(&whole.finalize()),
        train: to_hex(&tr.finalize()),
        eval: to_hex(&ev.finalize()),
        file_len: pos,
    })
}

/// SHA-256 of a whole file (streamed).
pub fn sha256_file(path: &str) -> std::io::Result<String> {
    Ok(file_digests(path, (0, 0), (0, 0))?.file)
}

/// Write `p` as little-endian `f32`, one entry per scored byte.
pub fn write_ptrue(path: &str, p: &[f32]) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(p.len() * 4);
    for v in p {
        out.extend_from_slice(&v.to_le_bytes());
    }
    File::create(path)?.write_all(&out)
}

/// Read a `p_true` dump written by [`write_ptrue`].
pub fn read_ptrue(path: &str) -> std::io::Result<Vec<f32>> {
    let mut raw = Vec::new();
    File::open(path)?.read_to_end(&mut raw)?;
    if raw.len() % 4 != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "p_true dump length is not a multiple of 4",
        ));
    }
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Bytes `[start, start + len)` of `path`.
pub fn read_span(path: &str, start: u64, len: usize) -> std::io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(start))?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

/// JSON string literal for `s` (quotes, backslashes and control characters escaped).
pub fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// CPU model and logical cores of this machine, for the run declaration.
pub fn hardware() -> String {
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1).map(|v| v.trim().to_string()))
        })
        .unwrap_or_else(|| "unknown cpu".to_string());
    let cores = std::thread::available_parallelism().map_or(0, |n| n.get());
    format!("{cpu}, {cores} logical cores")
}

/// The commit the run was built from: `PTYK_COMMIT` if set (the harness exports it), else `unknown`.
pub fn commit() -> String {
    std::env::var("PTYK_COMMIT").unwrap_or_else(|_| "unknown".to_string())
}

/// Everything the sidecar `FILE.json` of a `p_true` dump records.
pub struct Sidecar {
    /// `byte` or `token`.
    pub unit: &'static str,
    pub model: String,
    /// The command line the run was given.
    pub flags: String,
    pub data_path: String,
    pub data_sha256: String,
    pub data_len: u64,
    pub train_start: u64,
    pub train_end: u64,
    /// File offset of the first held-out byte; the scored bytes are `eval_start + 1 ..= eval_start + eval_len - 1`.
    pub eval_start: u64,
    pub eval_len: u64,
    /// Index (in the data file) of the first and last scored byte, and how many were scored.
    pub first_scored: u64,
    pub last_scored: u64,
    pub count: u64,
    /// `strided`, `windows` or `full-context` (the count models read all the context there is up to `context_bytes`).
    pub eval_mode: String,
    /// Transformer geometry; 0 for the count models.
    pub block: usize,
    pub stride: usize,
    /// Context bytes a count model reads; 0 for the transformer.
    pub context_bytes: usize,
    pub seed: u64,
    pub dump_sha256: String,
    /// Extra pre-rendered JSON members (`"k":v,"k2":v2`), appended verbatim; empty for none.
    pub extra: String,
}

impl Sidecar {
    pub fn to_json(&self) -> String {
        let mut s = format!(
            "{{\"format\":\"ptyk-ptrue-v1\",\"unit\":{},\"dtype\":\"f32le\",\"model\":{},\"flags\":{},\
             \"data_path\":{},\"data_sha256\":{},\"data_len\":{},\"train_start\":{},\"train_end\":{},\
             \"eval_start\":{},\"eval_len\":{},\"first_scored\":{},\"last_scored\":{},\"count\":{},\
             \"eval_mode\":{},\"block\":{},\"stride\":{},\"context_bytes\":{},\"seed\":{},\
             \"dump_sha256\":{},\"commit\":{},\"hardware\":{}",
            json_str(self.unit),
            json_str(&self.model),
            json_str(&self.flags),
            json_str(&self.data_path),
            json_str(&self.data_sha256),
            self.data_len,
            self.train_start,
            self.train_end,
            self.eval_start,
            self.eval_len,
            self.first_scored,
            self.last_scored,
            self.count,
            json_str(&self.eval_mode),
            self.block,
            self.stride,
            self.context_bytes,
            self.seed,
            json_str(&self.dump_sha256),
            json_str(&commit()),
            json_str(&hardware()),
        );
        if !self.extra.is_empty() {
            s.push(',');
            s.push_str(&self.extra);
        }
        s.push('}');
        s
    }
}

/// Write the dump `path` and its sidecar `path.json` (the dump's own SHA-256 is filled in here).
pub fn write_dump(path: &str, p: &[f32], mut side: Sidecar) -> std::io::Result<()> {
    write_ptrue(path, p)?;
    side.dump_sha256 = sha256_file(path)?;
    std::fs::write(format!("{path}.json"), side.to_json() + "\n")
}

/// One window of the strided plan: it reads `x = text[start .. start + block]` and scores target rows
/// `first_r .. block`, row `r` being the prediction of `text[start + r + 1]` from `x[0..=r]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Win {
    pub start: usize,
    pub first_r: usize,
}

/// The sliding-window plan over `len` bytes of text, window `block`, step `stride`. Every target
/// `1..len` (byte 0 has no context) is scored exactly once, by the first window that can reach it, with the
/// longest context any window gives it: the first window scores all `block` of its rows, each later window only
/// its newest `stride` rows (context `block - stride + 1 ..= block` bytes), and a final window flush with the end
/// of the text covers a tail shorter than a stride (its `first_r` skips what the previous window already scored).
/// `None` if the text is too short for one window (`len < block + 1`).
pub fn strided_plan(len: usize, block: usize, stride: usize) -> Option<Vec<Win>> {
    if block == 0 || stride == 0 || stride > block || len < block + 1 {
        return None;
    }
    let last_target = len - 1;
    let mut plan = vec![Win {
        start: 0,
        first_r: 0,
    }];
    let mut done = block; // targets 1..=done are scored
    let mut start = stride;
    while done < last_target {
        let s = start.min(last_target - block); // the final window is flush with the end
                                                // its row r predicts target s + r + 1; targets <= done are already scored
        let first_r = done + 1 - (s + 1);
        plan.push(Win { start: s, first_r });
        done = s + block;
        start += stride;
    }
    Some(plan)
}

/// Context length (bytes the model read) of every scored target of the strided plan, indexed `target - 1`.
pub fn strided_ctx_lens(len: usize, block: usize, stride: usize) -> Option<Vec<u32>> {
    let plan = strided_plan(len, block, stride)?;
    let mut out = vec![0u32; len - 1];
    for w in &plan {
        for r in w.first_r..block {
            out[w.start + r] = (r + 1) as u32;
        }
    }
    Some(out)
}

/// Context length of target `t` (1-based, `t <= n`) under non-overlapping windows: the window restarts every
/// `block` targets.
pub fn windows_ctx_len(t: usize, block: usize) -> u32 {
    (((t - 1) % block) + 1) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> String {
        let d = std::env::temp_dir().join(format!("ptyk_eval_common_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join(name).to_string_lossy().into_owned()
    }

    /// Every target `1..len` is scored exactly once, for several block/stride pairs including tails shorter
    /// than a stride and a tail of one byte, and every scored row has at least `block - stride + 1` bytes of
    /// context except the first window's.
    #[test]
    fn strided_plan_scores_every_byte_exactly_once() {
        for &(block, stride) in &[(8, 4), (8, 8), (8, 1), (8, 3), (16, 5), (7, 2), (128, 64)] {
            for len in block + 1..block + 1 + 3 * stride + 5 {
                let plan = strided_plan(len, block, stride).unwrap();
                let mut seen = vec![0u32; len];
                for w in &plan {
                    assert!(
                        w.start + block < len,
                        "window must fit with its last target"
                    );
                    assert!(w.first_r < block);
                    for r in w.first_r..block {
                        seen[w.start + r + 1] += 1;
                    }
                }
                assert_eq!(seen[0], 0, "byte 0 has no context");
                assert!(
                    seen[1..].iter().all(|&c| c == 1),
                    "B {block} S {stride} len {len}: {seen:?}"
                );
                let ctx = strided_ctx_lens(len, block, stride).unwrap();
                assert_eq!(ctx.len(), len - 1);
                // the first window gives targets 1..=block a context of 1..=block bytes
                for t in 1..=block {
                    assert_eq!(ctx[t - 1] as usize, t);
                }
                // later targets read at least block - stride + 1 bytes (the tail window reads more)
                for t in block + 1..len {
                    assert!(
                        ctx[t - 1] as usize > block - stride,
                        "t {t} ctx {}",
                        ctx[t - 1]
                    );
                }
            }
        }
        assert!(strided_plan(8, 8, 4).is_none(), "no room for one window");
        assert!(strided_plan(20, 8, 9).is_none(), "stride above block");
    }

    /// Stride = block is non-overlapping windows: the same rows `windows` mode scores.
    #[test]
    fn stride_equal_block_is_windows() {
        let plan = strided_plan(33, 8, 8).unwrap();
        let starts: Vec<usize> = plan.iter().map(|w| w.start).collect();
        assert_eq!(starts, vec![0, 8, 16, 24]);
        assert!(plan[..3].iter().all(|w| w.first_r == 0));
        // the 4th window starts at 24 and predicts targets 25..=32: the last target is 32 = len - 1
        assert_eq!(plan[3].first_r, 0);
        assert_eq!(windows_ctx_len(1, 8), 1);
        assert_eq!(windows_ctx_len(8, 8), 8);
        assert_eq!(windows_ctx_len(9, 8), 1);
    }

    #[test]
    fn dump_round_trip_is_bit_exact() {
        let p: Vec<f32> = vec![
            1.0,
            0.5,
            1e-30,
            f32::MIN_POSITIVE,
            0.123_456_79,
            0.999_999_94,
        ];
        let path = tmp("rt.f32");
        let side = Sidecar {
            unit: "byte",
            model: "m \"quoted\"".to_string(),
            flags: "--a 1".to_string(),
            data_path: "d".to_string(),
            data_sha256: "00".to_string(),
            data_len: 10,
            train_start: 0,
            train_end: 4,
            eval_start: 4,
            eval_len: 7,
            first_scored: 5,
            last_scored: 10,
            count: 6,
            eval_mode: "full-context".to_string(),
            block: 0,
            stride: 0,
            context_bytes: 6,
            seed: 0,
            dump_sha256: String::new(),
            extra: String::new(),
        };
        write_dump(&path, &p, side).unwrap();
        let q = read_ptrue(&path).unwrap();
        assert_eq!(p.len(), q.len());
        assert!(p.iter().zip(&q).all(|(a, b)| a.to_bits() == b.to_bits()));
        let j: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{path}.json")).unwrap())
                .unwrap();
        assert_eq!(j["count"], 6);
        assert_eq!(j["first_scored"], 5);
        assert_eq!(j["model"], "m \"quoted\"");
        assert_eq!(
            j["dump_sha256"].as_str().unwrap(),
            sha256_file(&path).unwrap()
        );
    }

    /// The digests of a file and of two ranges of it equal the digests of those bytes hashed directly.
    #[test]
    fn file_digests_match_direct_hashes() {
        let data: Vec<u8> = (0..300_000u32).map(|i| (i * 31 % 251) as u8).collect();
        let path = tmp("digest.bin");
        std::fs::write(&path, &data).unwrap();
        let d = file_digests(&path, (0, 1000), (299_000, 300_000)).unwrap();
        let h = |b: &[u8]| to_hex(&apeiron::map::hashtrinity::crypto::sha256(b));
        assert_eq!(d.file, h(&data));
        assert_eq!(d.train, h(&data[..1000]));
        assert_eq!(d.eval, h(&data[299_000..]));
        assert_eq!(d.file_len, 300_000);
    }
}
