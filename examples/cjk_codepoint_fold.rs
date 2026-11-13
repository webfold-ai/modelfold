//! `cjk_codepoint_fold` — fold CJK at the CODEPOINT level, not the byte level, streamed.
//!
//! Measured on `locale_zh`: **2.66 bytes/char**, thousands of distinct characters. An order-5 BYTE
//! model sees `5 / 2.66 ≈ 1.9` characters of context — less than one word; English sees 5 full
//! characters at the same order. `token_countlm.rs` provisioned the fix and nobody used it —
//! `TOK_BITS` is 13 (8192 slots) specifically because "the label alphabet moved from bytes to
//! CODEPOINTS: a CJK corpus has thousands of distinct characters."
//!
//! **Two passes, both streaming from disk** (`Collapse.streaming_law`: certify the rest, read each
//! chunk at its own coordinate, never hold the corpus resident):
//!   1. frequency, one persistent `CoordMap<u32,i64>` (bounded by ~30K distinct chars, not corpus
//!      size), extended chunk by chunk — the recursor reading the accumulator it built
//!      (`song/lean/Song/kernel/Fold.lean`: `fold` never re-scans the rest, it extends the running state).
//!   2. rank → build the id map (bounded) → stream again, decode to token ids ONE CHUNK AT A TIME,
//!      fold into the persistent `TokenCountLM`. No `Vec` ever holds the whole corpus, in bytes,
//!      codepoints, or token ids — a chunk is read, folded, and dropped before the next is read.
//!
//! An earlier shape of this file `read_to_end`'d the whole file, then `.chars().collect()`ed a
//! full-corpus `Vec<u32>` of codepoints, then a SECOND full-corpus `Vec<u32>` of token ids — three
//! corpus-sized buffers resident before a single fold ran. That is the materialization
//! `foldKey_fuses_decode` forbids, at three times the multiplier. This is the fix.
//!
//! Reports bits/BYTE-equivalent (bits/token × tokens ÷ bytes) so the number is comparable to the
//! byte-level own-seed figure already measured (`locale_zh` 2.2025).
//!
//!   cargo run --release --example cjk_codepoint_fold -- <file> [--order 5] [--holdout 10]

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use apeiron::map::hashtrinity::CoordMap;
use modelfold::TokenCountLM;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

/// Reserve slot 0 for UNK; the rest of the 13-bit token field for ranked codepoints.
const UNK: u32 = 0;
const MAX_VOCAB: usize = (1 << 13) - 2; // this pipeline's own cap (ids 0..8191, minus UNK, minus the exclusive bound) — TOK_BITS itself is now 18, this is not the module's limit
/// Streamed read chunk, in raw bytes — bounded regardless of corpus size.
const CHUNK: usize = 32 << 20;
/// Held-out characters scored — far past where bits/token stabilises, trivial to hold.
const SCORE_CHARS: usize = 200_000;

/// Read the next chunk starting at `pos`, trimmed back to the last valid UTF-8 boundary so a
/// multi-byte character is never split across the read. Returns the decoded text and how many bytes
/// of `pos..` it consumed (always ≥1 on a non-empty read, since a single char is ≤4 bytes ≤ CHUNK).
fn read_chunk_utf8(f: &mut File, pos: usize, limit: usize) -> (String, usize) {
    let want = CHUNK.min(limit.saturating_sub(pos));
    if want == 0 {
        return (String::new(), 0);
    }
    let mut buf = vec![0u8; want];
    f.seek(SeekFrom::Start(pos as u64)).expect("seek");
    let n = f.read(&mut buf).expect("read");
    buf.truncate(n);

    // `pos` may be an arbitrary seek (the held-out cut point), not one of this function's own
    // previously-returned `consumed` boundaries — trimming only the END cannot recover from a
    // bad START, since `str::from_utf8` fails at the first invalid byte and a leading UTF-8
    // continuation byte (10xxxxxx) makes the WHOLE slice invalid from byte 0 on. Skip up to 3
    // leading continuation bytes to realign to the next character start first; callers that
    // always advance by the returned `consumed` never trigger this (the boundary is already
    // aligned), so the self-chaining callers pay nothing extra.
    let mut start = 0usize;
    while start < buf.len() && start < 3 && (buf[start] & 0xC0) == 0x80 {
        start += 1;
    }
    let mut end = buf.len();
    while end > start && std::str::from_utf8(&buf[start..end]).is_err() {
        end -= 1;
    }
    let text = std::str::from_utf8(&buf[start..end])
        .expect("valid utf8")
        .to_string();
    (text, end) // consumed is bytes from `pos`, including the realignment skip
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).cloned().unwrap_or_else(|| {
        eprintln!("usage: cjk_codepoint_fold <file.txt> [--order 5] [--holdout 10]");
        std::process::exit(2);
    });
    let num = |n: &str, d: usize| {
        args.iter()
            .position(|a| a == n)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let order = num("--order", 5);
    let holdout_pct = num("--holdout", 10);

    let flen = std::fs::metadata(&path).expect("stat").len() as usize;
    let cut = flen * (100 - holdout_pct) / 100;

    println!(
        "═══ cjk_codepoint_fold — order {order}, {:.1} MB, streamed ═══\n",
        flen as f64 / 1e6
    );

    // ── pass 1: streaming frequency — ONE small persistent table, corpus never resident ──
    // A char's codepoint IS its own coordinate (`Coord for char`); using the raw `u32` gets
    // `CoordInv` from the int impls for free. `insert_with` on this table is cheap: distinct chars
    // top out in the tens of thousands, so the table stays cache-resident the whole pass.
    let t = Instant::now();
    let mut freq: CoordMap<u32, i64> = CoordMap::coordinate();
    {
        let mut f = File::open(&path).expect("open");
        let mut pos = 0usize;
        while pos < flen {
            let (text, consumed) = read_chunk_utf8(&mut f, pos, flen);
            if consumed == 0 {
                break;
            }
            for c in text.chars() {
                freq.insert_with(c as u32, 1i64, |new, old| new + old);
            }
            pos += consumed;
        }
    }
    let mut ranked: Vec<(u32, i64)> = freq.iter().map(|(k, &v)| (k, v)).collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    let vocab_size = ranked.len().min(MAX_VOCAB);

    let mut id_of: CoordMap<u32, u32> = CoordMap::coordinate_with_capacity(vocab_size);
    for (i, &(cp, _)) in ranked.iter().take(vocab_size).enumerate() {
        id_of.insert_with(cp, (i + 1) as u32, |new, _old| new); // +1: id 0 reserved for UNK
    }
    let covered: i64 = ranked.iter().take(vocab_size).map(|&(_, n)| n).sum();
    let total: i64 = ranked.iter().map(|&(_, n)| n).sum();
    println!(
        "pass 1  {:.2}s   {} distinct chars, top {} kept ({:.2}% of occurrences), vocab {}",
        t.elapsed().as_secs_f64(),
        ranked.len(),
        vocab_size,
        100.0 * covered as f64 / total.max(1) as f64,
        vocab_size + 1
    );

    // ── pass 2: stream again, decode to token ids ONE CHUNK AT A TIME, fold, drop ──
    let t = Instant::now();
    let nt = rayon::current_num_threads().max(1);
    let mut lm = TokenCountLM::new(order, vocab_size + 1);
    let mut folded_bytes = 0usize;
    let obs: i64;
    {
        let mut f = File::open(&path).expect("open");
        let mut pos = 0usize;
        let mut carry: Vec<u32> = Vec::with_capacity(order); // last `order` token ids, across chunk seams
        let mut toks: Vec<u32> = Vec::with_capacity(CHUNK / 2 + order);
        while pos < cut {
            let (text, consumed) = read_chunk_utf8(&mut f, pos, cut);
            if consumed == 0 {
                break;
            }
            toks.clear();
            toks.extend_from_slice(&carry);
            toks.extend(
                text.chars()
                    .map(|c| id_of.get(&(c as u32)).copied().unwrap_or(UNK)),
            );

            let back = carry.len();
            let per = (toks.len() - back).div_ceil(nt * 4).max(1);
            let ranges: Vec<(usize, usize)> = (back.max(1)..toks.len())
                .step_by(per)
                .map(|s| (s, (s + per).min(toks.len())))
                .collect();
            lm.fold_ranges_par(&toks, &ranges);

            carry.clear();
            carry.extend_from_slice(&toks[toks.len().saturating_sub(order)..]);
            pos += consumed;
            folded_bytes += consumed;
        }
    }
    let fold_s = t.elapsed().as_secs_f64();
    let pruned = lm.prune(2, 1);
    let (o, entries) = lm.signature();
    obs = o;

    println!(
        "pass 2  {:.2}s   {:.1} MB streamed, {} tokens folded, {} distinct, {} pruned",
        fold_s,
        folded_bytes as f64 / 1e6,
        obs,
        entries,
        pruned
    );

    // ── held-out: SCORE_CHARS at the cut coordinate, nothing more read ──
    let mut hold: Vec<u32> = Vec::with_capacity(SCORE_CHARS);
    let mut hold_bytes = 0usize;
    {
        let mut f = File::open(&path).expect("open");
        let mut pos = cut;
        while hold.len() < SCORE_CHARS && pos < flen {
            let (text, consumed) = read_chunk_utf8(&mut f, pos, (cut + SCORE_CHARS * 4).min(flen));
            if consumed == 0 {
                break;
            }
            for c in text.chars() {
                if hold.len() >= SCORE_CHARS {
                    break;
                }
                hold.push(id_of.get(&(c as u32)).copied().unwrap_or(UNK));
                hold_bytes += c.len_utf8();
            }
            pos += consumed;
        }
    }

    assert!(
        hold.len() >= SCORE_CHARS / 2,
        "held-out read starved: {} of {} chars — the score below is not trustworthy",
        hold.len(),
        SCORE_CHARS
    );
    let bpt = lm.reader().bits_per_token(&hold);
    let bpb_equiv = bpt * hold.len() as f64 / hold_bytes.max(1) as f64;

    println!("\n┌─ RESULT ───────────────────────────────────────────────────────┐");
    println!(
        "│  vocab                  {:>10}                             │",
        vocab_size + 1
    );
    println!(
        "│  effective context      {:>10} chars (order {order})               │",
        order
    );
    println!(
        "│  bits/token             {:>10.4}                             │",
        bpt
    );
    println!(
        "│  bits/BYTE-equivalent   {:>10.4}   (vs 2.2025 byte-level own-seed)│",
        bpb_equiv
    );
    println!("└────────────────────────────────────────────────────────────────┘");
}
