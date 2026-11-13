//! `doclaynet_fold` — one seed per domain, CODEPOINT-native, one shared vocab, merged.
//!
//! DocLayNet ships 6 document categories; `locale_zh`/`locale_en` add Wikipedia at each locale
//! OmniDocBench needs (54% of its pages are Chinese/mixed — a byte-level English-only model is
//! blind to that half). Every domain carries its own name — that IS the domain split.
//!
//! **Codepoint, not byte, and ONE vocab shared across every domain.** A byte model is blind past
//! `5/2.66 ≈ 1.9` characters of context on Chinese text (2.66 bytes/char measured on `locale_zh`);
//! codepoints see the full window. But two domains under DIFFERENT id spaces cannot merge — byte 65
//! means `'A'`, codepoint-rank 65 means some arbitrary hanzi, and flattening them into one table
//! would silently corrupt it. So the vocab is ranked ONCE, across all domains combined, before any
//! domain is folded — the same numeric id means the same character everywhere.
//!
//! **Order is per-domain, not copied from one domain to the rest.** `Song.Evolve.F = bits(M) +
//! bits(D|M)` says order is a parameter to search: measured on `locale_zh`, order 5's state space
//! (`vocab^order ≈ 3.7e19`) is so far past the corpus's real information content that 82.6% of
//! entries were singletons — order 5's F was 2.3x order 2's on the same slice. `order_for` records
//! that measurement; the other domains keep order 5 because their byte-level fold never showed the
//! blowup (small, mostly-ASCII alphabets — state space stays far below corpus size).
//!
//! **Merge across different orders is still exact** — [`TokenCountLM::merge_any_order`]: the packed
//! key already carries its own order, so a shard fuse is valid regardless, as long as the vocab (id
//! space) is shared. KN backoff at read time falls to whatever order a context actually attests.
//!
//! Both passes stream from disk in bounded chunks (`Collapse.streaming_law`): nothing here holds a
//! whole domain resident, in bytes, codepoints, or token ids.
//!
//!   cargo run --release --example doclaynet_fold -- <dir> [--holdout 10]

use apeiron::map::hashtrinity::CoordMap;
use modelfold::TokenCountLM;
use rayon::prelude::*;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

const UNK: u32 = 0;
const MAX_VOCAB: usize = (1 << 13) - 2; // this pipeline's own cap (ids 0..8191, minus UNK, minus the exclusive bound) — TOK_BITS itself is now 18, this is not the module's limit
const CHUNK: usize = 32 << 20;
/// Held-out characters scored per domain (read twice: merged reader + own-seed reader).
const SCORE_CHARS: usize = 50_000;

/// Per-domain context order. `locale_zh` is measured (`cjk_codepoint_fold`'s sweep: order 2 wins
/// F by 2.3x over order 5 on this corpus). The rest keep order 5 unswept but not unfounded — their
/// byte-level entry counts never showed the memorization blowup zh's did (financial_reports 3.6M,
/// government_tenders 947K, ... vs zh's tens of millions at order 5), consistent with small,
/// mostly-ASCII alphabets keeping `vocab^order` far below corpus size. Named as measured vs assumed,
/// not silently uniform.
fn order_for(domain: &str) -> usize {
    match domain {
        "locale_zh" => 2,
        _ => 5,
    }
}

/// Read the next chunk starting at `pos`, realigned to a valid UTF-8 character boundary at both
/// ends. `pos` may be an arbitrary seek (a held-out cut point), not one of this function's own
/// previously-returned `consumed` boundaries — trimming only the END cannot recover from a bad
/// START (a leading continuation byte makes the whole slice invalid from byte 0), so up to 3
/// leading bytes are skipped to realign first. Self-chaining callers (advancing by `consumed`)
/// never trigger that skip — the boundary is already aligned, so they pay nothing extra.
fn read_chunk_utf8(f: &mut File, pos: usize, limit: usize) -> (String, usize) {
    let want = CHUNK.min(limit.saturating_sub(pos));
    if want == 0 {
        return (String::new(), 0);
    }
    let mut buf = vec![0u8; want];
    f.seek(SeekFrom::Start(pos as u64)).expect("seek");
    let n = f.read(&mut buf).expect("read");
    buf.truncate(n);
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
    (text, end)
}

/// Stream a file's `[0, to)` range into a codepoint-token seed. Flat RAM: each chunk is decoded,
/// folded, and dropped before the next is read — never a corpus-sized `Vec` of chars or ids.
fn fold_file(
    order: usize,
    vocab: usize,
    path: &Path,
    to: usize,
    id_of: &CoordMap<u32, u32>,
) -> TokenCountLM {
    let mut f = File::open(path).expect("open");
    let mut lm = TokenCountLM::new(order, vocab);
    let nt = rayon::current_num_threads().max(1);
    let mut pos = 0usize;
    let mut carry: Vec<u32> = Vec::with_capacity(order);
    let mut toks: Vec<u32> = Vec::with_capacity(CHUNK / 2 + order);
    while pos < to {
        let (text, consumed) = read_chunk_utf8(&mut f, pos, to);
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
    }
    lm
}

/// Read `SCORE_CHARS` codepoint tokens starting at the held-out cut, realigned to a char boundary.
fn held_out(path: &Path, cut: usize, flen: usize, id_of: &CoordMap<u32, u32>) -> Vec<u32> {
    let mut hold = Vec::with_capacity(SCORE_CHARS);
    let mut f = File::open(path).expect("open");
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
        }
        pos += consumed;
    }
    hold
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).cloned().unwrap_or_else(|| {
        eprintln!("usage: doclaynet_fold <dir-of-domain-txt> [--holdout 10]");
        std::process::exit(2);
    });
    let holdout_pct = args
        .iter()
        .position(|a| a == "--holdout")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(10usize);

    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| {
            eprintln!("cannot read {dir}: {e}");
            std::process::exit(2)
        })
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "txt"))
        .collect();
    files.sort();

    println!("═══ doclaynet_fold — codepoint-native, shared vocab, per-domain order ═══");
    println!(
        "held-out {holdout_pct}% · threads {}\n",
        rayon::current_num_threads()
    );

    // ── pass 0: ONE shared codepoint frequency, across ALL domains, streaming ──
    let t = Instant::now();
    let mut freq: CoordMap<u32, i64> = CoordMap::coordinate();
    for path in &files {
        let flen = std::fs::metadata(path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        if flen < 1024 {
            continue;
        }
        let mut f = File::open(path).expect("open");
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
        id_of.insert_with(cp, (i + 1) as u32, |new, _old| new);
    }
    let covered: i64 = ranked.iter().take(vocab_size).map(|&(_, n)| n).sum();
    let total: i64 = ranked.iter().map(|&(_, n)| n).sum();
    println!(
        "pass 0  {:.2}s   {} distinct chars across all domains, top {} kept ({:.2}%), vocab {}\n",
        t.elapsed().as_secs_f64(),
        ranked.len(),
        vocab_size,
        100.0 * covered as f64 / total.max(1) as f64,
        vocab_size + 1
    );

    // ── per domain: codepoint fold at its own order, held-out read ──
    println!(
        "{:<24} {:>3} {:>10} {:>12} {:>9} {:>10} {:>11}",
        "DOMAIN", "ORD", "TRAIN MB", "ENTRIES", "FOLD s", "MB/s", "PRUNED"
    );
    println!("{}", "─".repeat(86));

    let mut seeds: Vec<(String, TokenCountLM, Vec<u32>)> = Vec::new();
    let (mut total_bytes, mut total_obs, t0) = (0usize, 0i64, Instant::now());

    for path in &files {
        let dom = path.file_stem().unwrap().to_string_lossy().to_string();
        let flen = std::fs::metadata(path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        if flen < 1024 {
            continue;
        }
        let order = order_for(&dom);
        let cut = flen * (100 - holdout_pct) / 100;
        let hold = held_out(path, cut, flen, &id_of);

        let t = Instant::now();
        let mut lm = fold_file(order, vocab_size + 1, path, cut, &id_of);
        let pruned = lm.prune(2, 1);
        let secs = t.elapsed().as_secs_f64();
        let (obs, entries) = lm.signature();

        println!(
            "{:<24} {:>3} {:>10.1} {:>12} {:>9.2} {:>10.2} {:>11}",
            dom,
            order,
            cut as f64 / 1e6,
            entries,
            secs,
            cut as f64 / 1e6 / secs.max(1e-9),
            pruned
        );
        total_bytes += cut;
        total_obs += obs;
        seeds.push((dom, lm, hold));
    }

    let fold_secs = t0.elapsed().as_secs_f64();

    // The merged model — `preduce`'s monoid, order-agnostic since the vocab is shared.
    let t = Instant::now();
    let mut merged = TokenCountLM::new(5, vocab_size + 1);
    for (_, lm, _) in &seeds {
        merged.merge_any_order(lm);
    }
    let merge_secs = t.elapsed().as_secs_f64();
    let (m_obs, m_entries) = merged.signature();

    println!("\n┌─ THE FOLD ─────────────────────────────────────────────────────┐");
    println!(
        "│  domains                {:>12}                          │",
        seeds.len()
    );
    println!(
        "│  shared vocab           {:>12}                          │",
        vocab_size + 1
    );
    println!(
        "│  train bytes            {:>12.1} MB                       │",
        total_bytes as f64 / 1e6
    );
    println!(
        "│  observations folded    {:>12.0}                          │",
        total_obs as f64
    );
    println!(
        "│  distinct entries       {:>12}                          │",
        m_entries
    );
    println!(
        "│  DEDUP RATIO            {:>12.1}x                         │",
        m_obs as f64 / m_entries.max(1) as f64
    );
    println!(
        "│  fold wall              {:>12.1} s                        │",
        fold_secs
    );
    println!(
        "│  fold throughput        {:>12.2} MB/s                     │",
        total_bytes as f64 / 1e6 / fold_secs
    );
    println!(
        "│  merge wall             {:>12.1} s                        │",
        merge_secs
    );
    println!(
        "│  params                 {:>12}                          │",
        0
    );
    println!("└────────────────────────────────────────────────────────────────┘");

    // Held-out bits/token, merged vs own-seed. Same units everywhere now (codepoint tokens under
    // one shared vocab), so this comparison is finally apples-to-apples across ALL 8 domains,
    // including zh — the earlier byte-level run couldn't score zh meaningfully at all.
    let r_all = merged.reader();
    println!(
        "\n{:<24} {:>12} {:>12} {:>9}",
        "DOMAIN (held-out)", "MERGED b/tok", "OWN b/tok", "Δ"
    );
    println!("{}", "─".repeat(62));
    let rows: Vec<(String, f64, f64)> = seeds
        .par_iter()
        .map(|(dom, lm, hold)| {
            (
                dom.clone(),
                r_all.bits_per_token(hold),
                lm.reader().bits_per_token(hold),
            )
        })
        .collect();
    for (dom, m, o) in &rows {
        println!("{:<24} {:>12.4} {:>12.4} {:>9.4}", dom, m, o, m - o);
    }

    // Exact removal — the group inverse, once, no rebuild, order-agnostic.
    if let Some((first, lm0, _)) = seeds.first() {
        let t = Instant::now();
        let mut dropped = merged;
        dropped.unfold_any_order(lm0);
        let secs = t.elapsed().as_secs_f64();

        let mut check = TokenCountLM::new(5, vocab_size + 1);
        for (_, lm, _) in seeds.iter().skip(1) {
            check.merge_any_order(lm);
        }
        println!(
            "\ndrop '{first}': {} in {:.2}s (O(that domain), not O(corpus))",
            if dropped.signature() == check.signature() {
                "EXACT"
            } else {
                "MISMATCH"
            },
            secs
        );
    }
}
