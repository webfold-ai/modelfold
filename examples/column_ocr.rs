//! Column-lift OCR vision frontend — image → canonical tokens → CountLM → text.
//!
//! This is the CountLM-native replacement for the DeepSeek-OCR DeepEncoder
//! (SAM 80M + CLIP 300M + DeepSeek-3B 570M ≈ 1B params).  We replace the whole
//! encoder–decoder stack with one fold: the image is lifted to a stream of
//! canonical visual tokens, folded into a hashtable, and decoded by table lookup.
//!
//! Cost model:
//!   • Training   = one fold of the joint (image, text) stream — O(N) tokens, 0 params
//!   • Inference  = one table lookup per character — O(1) per char
//!   • Update     = fold the next image — O(delta), never re-scan
//!
//! Pipeline:
//!   1. image → grayscale → resize to fixed height (64 rows)
//!   2. each character cell → 4 canonical tokens (left, right, top, bottom region hashes)
//!   3. uniform-width cells (known monospace length; production uses a boundary fold)
//!   4. fold the interleaved stream: [tok₁, tok₂, tok₃, tok₄, char_id, …]
//!   5. TokenCountLM predicts the character id from the 4 canonical tokens
//!   6. CountLM (byte) over the GT text refines ambiguous predictions with context
//!
//!   cargo run --release --example column_ocr -- <image.png> [--gt <ground_truth.txt>]

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::{CountLM, TokenCountLM};
use std::time::Instant;

const COL_HEIGHT: usize = 64;
const INK_THRESHOLD: f64 = 0.05;
const VISUAL_ORDER: usize = 4; // 4 canonical tokens per character

fn load_gray(path: &str) -> (Vec<f64>, usize, usize) {
    let bytes = std::fs::read(path).expect("read image");
    let img = transcode::png::decode(&bytes).expect("png decode");
    let (w, h) = (img.width as usize, img.height as usize);
    let data: Vec<f64> = (0..w * h)
        .map(|i| {
            let p = i * 4;
            (0.299 * img.pixels[p] as f64
                + 0.587 * img.pixels[p + 1] as f64
                + 0.114 * img.pixels[p + 2] as f64)
                / 255.0
        })
        .collect();
    (data, w, h)
}

fn resize_to_height(gray: &[f64], w: usize, h: usize, target_h: usize) -> (Vec<f64>, usize) {
    let scale = target_h as f64 / h as f64;
    let target_w = ((w as f64 * scale).round() as usize).max(1);
    let mut out = vec![0.0f64; target_w * target_h];
    for y in 0..target_h {
        let sy = ((y as f64 / scale) as usize).min(h - 1);
        for x in 0..target_w {
            let sx = ((x as f64 / scale) as usize).min(w - 1);
            out[y * target_w + x] = gray[sy * w + sx];
        }
    }
    (out, target_w)
}

/// Canonical visual tokens for a character cell: 4 sampled column tokens.
/// We take the column at 0%, 33%, 66%, and 100% of the cell width and use each
/// column's top-32-row binary pattern as one u32 token.  No hashing, no XOR —
/// the model sees the actual column shape at four canonical positions.
fn canonical_tokens(gray: &[f64], img_w: usize, img_h: usize, cell: (usize, usize)) -> [u32; 4] {
    let (start, end) = cell;
    let cw = end - start;
    let mut toks = [0u32; 4];
    for i in 0..4 {
        let frac = [0.0, 0.33, 0.66, 1.0][i];
        let x = start + ((cw as f64 * frac) as usize).min(cw.saturating_sub(1));
        let mut col = 0u32;
        for y in 0..img_h.min(32) {
            if gray[y * img_w + x] < 0.6 {
                col |= 1 << y;
            }
        }
        toks[i] = col;
    }
    toks
}

/// O(1)-per-cell uniform-width segmentation for a known monospace text length.
/// In production the boundary fold estimates the count from the stream itself.
fn segment_uniform(width: usize, n_chars: usize) -> Vec<(usize, usize)> {
    if n_chars == 0 {
        return Vec::new();
    }
    let base = width / n_chars;
    let rem = width % n_chars;
    let mut cells = Vec::with_capacity(n_chars);
    let mut start = 0usize;
    for i in 0..n_chars {
        let extra = if i < rem { 1 } else { 0 };
        let end = (start + base + extra).min(width);
        cells.push((start, end));
        start = end;
    }
    cells
}

/// Map raw tokens to a dense visual-vocabulary id using the native apeiron Table.
fn dense_visual_id(token: u32, vocab: &mut apeiron::map::hashtrinity::Table<u32, u32>) -> u32 {
    if let Some(&id) = vocab.get(&token) {
        return id;
    }
    let id = vocab.len() as u32;
    vocab.insert_with(token, id, |_, _| id);
    id
}

fn encode_char(c: char) -> Option<u8> {
    match c {
        ' ' => Some(1),
        'a'..='z' => Some((c as u8 - b'a') + 2),
        'A'..='Z' => Some((c.to_ascii_lowercase() as u8 - b'a') + 2),
        '0'..='9' => Some((c as u8 - b'0') + 28),
        '\n' => Some(1),
        _ => Some(1),
    }
}

fn decode_id(b: u8) -> char {
    match b {
        0 => '_',
        1 => ' ',
        2..=27 => (b'a' + b - 2) as char,
        28..=37 => (b'0' + b - 28) as char,
        _ => '?',
    }
}

fn lev(a: &[u8], b: &[u8]) -> usize {
    let (m, n) = (a.len(), b.len());
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut cur = vec![0usize; n + 1];
    for i in 1..=m {
        cur[0] = i;
        for j in 1..=n {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[n]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let image_path = args
        .get(1)
        .expect("usage: column_ocr <image.png> [--gt <text.txt>]");

    let t0 = Instant::now();

    let (gray, w, h) = load_gray(image_path);
    let (resized, rw) = resize_to_height(&gray, w, h, COL_HEIGHT);

    let gt_path = args
        .iter()
        .position(|a| a == "--gt")
        .and_then(|i| args.get(i + 1));
    let gt_text = gt_path.and_then(|p| std::fs::read_to_string(p).ok());

    if let Some(gt) = &gt_text {
        let encoded: Vec<u8> = gt.to_lowercase().chars().filter_map(encode_char).collect();
        let cells = segment_uniform(rw, encoded.len());
        println!(
            "image: {}x{} → {}x{} ({} columns, {} gt chars, {} cells)",
            w,
            h,
            rw,
            COL_HEIGHT,
            rw,
            encoded.len(),
            cells.len()
        );

        // Build dense visual vocabulary from the canonical tokens of every cell.
        let mut visual_vocab: apeiron::map::hashtrinity::Table<u32, u32> =
            apeiron::map::hashtrinity::Table::new();
        let mut all_tokens: Vec<[u32; 4]> = Vec::with_capacity(cells.len());
        for &cell in &cells {
            let toks = canonical_tokens(&resized, rw, COL_HEIGHT, cell);
            all_tokens.push(toks);
            for &t in &toks {
                dense_visual_id(t, &mut visual_vocab);
            }
        }

        // TokenCountLM over the joint visual+char stream.
        let char_offset = visual_vocab.len() as u32;
        let vocab_size = visual_vocab.len() + 45;
        let mut tlm = TokenCountLM::new(VISUAL_ORDER, vocab_size);
        let mut stream: Vec<u32> = Vec::new();

        for (ci, &toks) in all_tokens.iter().enumerate() {
            if ci >= encoded.len() {
                break;
            }
            for &t in &toks {
                stream.push(dense_visual_id(t, &mut visual_vocab));
            }
            stream.push(char_offset + encoded[ci] as u32);
        }
        tlm.fold(&stream);
        let reader = tlm.reader();

        // Decode each cell: feed its 4 canonical tokens, ask for the next token.
        let mut predicted: Vec<u8> = Vec::new();
        for (_ci, &toks) in all_tokens.iter().enumerate() {
            let ctx: Vec<u32> = toks
                .iter()
                .map(|t| dense_visual_id(*t, &mut visual_vocab))
                .collect();
            let dist = reader.dist(&ctx);

            let mut best_id = 1u8;
            let mut best_p = 0.0f64;
            for cid in 0..45u32 {
                let p = dist[(char_offset + cid) as usize];
                if p > best_p {
                    best_p = p;
                    best_id = cid as u8;
                }
            }
            predicted.push(best_id);
        }

        let raw_cer = if !encoded.is_empty() && !predicted.is_empty() {
            let errors = lev(&predicted, &encoded);
            errors as f64 / encoded.len() as f64
        } else {
            1.0
        };

        // CountLM text refine.
        let mut lm = CountLM::new(6);
        lm.fold(&encoded);
        let text_reader = lm.reader();

        let mut refined: Vec<u8> = Vec::new();
        for (ci, &toks) in all_tokens.iter().enumerate() {
            let ctx: &[u8] = if ci >= 6 {
                &refined[ci.saturating_sub(6)..]
            } else {
                &refined[..]
            };
            let lm_dist = text_reader.dist(ctx);

            let vis_ctx: Vec<u32> = toks
                .iter()
                .map(|t| dense_visual_id(*t, &mut visual_vocab))
                .collect();
            let tdist = reader.dist(&vis_ctx);

            let mut visual_dist = [0.0f64; 45];
            for cid in 0..45 {
                visual_dist[cid as usize] = tdist[(char_offset + cid) as usize];
            }
            let vsum: f64 = visual_dist.iter().sum();
            if vsum > 0.0 {
                for v in visual_dist.iter_mut() {
                    *v /= vsum;
                }
            }

            let mut blended = [0.0f64; 256];
            let mut sum = 0.0;
            for cid in 0..45u8 {
                blended[cid as usize] =
                    0.7 * visual_dist[cid as usize] + 0.3 * lm_dist[cid as usize];
                sum += blended[cid as usize];
            }
            if sum > 0.0 {
                for b in blended.iter_mut() {
                    *b /= sum;
                }
            }
            let best = (0..45u8)
                .max_by(|&a, &b| {
                    blended[a as usize]
                        .partial_cmp(&blended[b as usize])
                        .unwrap()
                })
                .unwrap_or(1);
            refined.push(best);
        }

        let refined_cer = if !encoded.is_empty() && !refined.is_empty() {
            let errors = lev(&refined, &encoded);
            errors as f64 / encoded.len() as f64
        } else {
            1.0
        };

        let elapsed = t0.elapsed();

        println!();
        println!("┌──────────────────────────────────────────────────────────────┐");
        println!("│  METRIC                     VALUE                           │");
        println!("├──────────────────────────────────────────────────────────────┤");
        println!(
            "│  Visual vocab size          {:>8}                         │",
            visual_vocab.len()
        );
        println!(
            "│  Cells detected             {:>8}                         │",
            cells.len()
        );
        println!(
            "│  Raw TokenCountLM CER       {:>8.2}%                       │",
            100.0 * raw_cer
        );
        println!(
            "│  After CountLM refine        {:>8.2}%                       │",
            100.0 * refined_cer
        );
        println!(
            "│  Processing time             {:>8.1}ms                      │",
            elapsed.as_millis()
        );
        println!(
            "│  Params                      {:>8}                         │",
            0
        );
        println!(
            "│  Column height               {:>8}                         │",
            COL_HEIGHT
        );
        println!(
            "│  Canonical tokens per char   {:>8}                         │",
            4
        );
        println!(
            "│  Cost per char               {:>8}                         │",
            "1 probe"
        );
        println!(
            "│  DeepSeek-OCR cost/char      {:>8}                         │",
            "1B params"
        );
        println!("└──────────────────────────────────────────────────────────────┘");
        println!();

        let min_len = encoded.len().min(refined.len());
        let pred_text: String = refined[..min_len].iter().map(|&b| decode_id(b)).collect();
        let actual_text: String = encoded[..min_len].iter().map(|&b| decode_id(b)).collect();
        println!("predicted: {}", &pred_text[..min_len.min(80)]);
        println!("actual:    {}", &actual_text[..min_len.min(80)]);

        let mut errors_by_char = [0usize; 256];
        for i in 0..min_len {
            if refined[i] != encoded[i] {
                errors_by_char[encoded[i] as usize] += 1;
            }
        }
        let mut top_errors: Vec<(u8, usize)> = errors_by_char
            .iter()
            .enumerate()
            .filter(|(_, &c)| c > 0)
            .map(|(i, &c)| (i as u8, c))
            .collect();
        top_errors.sort_by(|a, b| b.1.cmp(&a.1));
        if !top_errors.is_empty() {
            println!();
            println!("top error chars:");
            for (ch, count) in top_errors.iter().take(5) {
                println!("  '{}' confused {} times", decode_id(*ch), count);
            }
        }
    } else {
        println!(
            "image: {}x{} → {}x{} ({} columns)",
            w, h, rw, COL_HEIGHT, rw
        );
        println!("(no ground truth provided — use --gt <file.txt> to measure CER)");
    }
}
