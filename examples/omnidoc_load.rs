//! `omnidoc_load` — load real OmniDocBench pages: image + ground truth text, in reading order.
//!
//! The first honest step toward a real CER number, and everything it needs already existed:
//! `hashtrinity::codec::parse_surface(Surface::Json, ..)` reads `OmniDocBench.json` (the anti-   CITATION-EXEMPT: the OmniDocBench dataset, a tree outside `fold`
//! parser-diff discipline — the JSON tree is lifted, not hand-scanned); `transcode::decode_image`
//! decodes the page PNGs (magic-byte dispatch, PNG/JPEG/WebP). No new decoder, no new parser.
//!
//! Ground truth per page is `layout_dets[].text`, concatenated in `order`, skipping `ignore: true`
//! regions (page furniture the benchmark itself marks as not part of the reading-order content).
//! `page_info.page_attribute.{data_source, language}` is the domain/locale label — the same shape
//! `doclaynet_fold` already keys on, so a page here routes to the same domain vocabulary.
//!
//!   cargo run --release --example omnidoc_load -- <omnidocbench_dir> [--n 20]

use hashtrinity::codec::syntax::{Atom, SyntaxTerm};
use hashtrinity::codec::{parse_surface, Surface};

fn field<'a>(t: &'a SyntaxTerm, k: &str) -> Option<&'a SyntaxTerm> {
    match t {
        SyntaxTerm::Bu(fields) => fields.iter().find(|(kk, _)| kk == k).map(|(_, v)| v),
        _ => None,
    }
}
fn as_str(t: &SyntaxTerm) -> Option<&str> {
    match t {
        SyntaxTerm::B(Atom::Str(s)) => Some(s),
        _ => None,
    }
}
fn as_f64(t: &SyntaxTerm) -> Option<f64> {
    match t {
        SyntaxTerm::B(Atom::Num(s)) => s.parse().ok(),
        _ => None,
    }
}
fn as_bool(t: &SyntaxTerm) -> bool {
    matches!(t, SyntaxTerm::B(Atom::Bool(true)))
}
fn arr(t: &SyntaxTerm) -> &[SyntaxTerm] {
    match t {
        SyntaxTerm::Fourth(v) => v,
        _ => &[],
    }
}

/// One loaded page: the decoded image, its ground truth (reading order, furniture excluded), and
/// the domain/locale labels that route it to a `doclaynet_fold` seed.
struct Page {
    path: String,
    width: u32,
    height: u32,
    gt: String,
    data_source: String,
    language: String,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).cloned().unwrap_or_else(|| {
        eprintln!("usage: omnidoc_load <omnidocbench_dir> [--n 20]");
        std::process::exit(2);
    });
    let n = args
        .iter()
        .position(|a| a == "--n")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(20usize);

    let json_path = format!("{dir}/OmniDocBench.json");
    let raw = std::fs::read_to_string(&json_path).unwrap_or_else(|e| {
        eprintln!("cannot read {json_path}: {e}");
        std::process::exit(2);
    });
    println!("═══ omnidoc_load — real pages, real ground truth ═══\n");
    println!(
        "parsing {} MB of JSON via hashtrinity's own surface parser...",
        raw.len() / 1_000_000
    );
    let t = parse_surface(Surface::Json, &raw).expect("parse OmniDocBench.json");
    let records = arr(&t);
    println!("{} page records\n", records.len());

    let mut pages: Vec<Page> = Vec::with_capacity(n);
    let (mut decode_fail, mut gt_empty) = (0usize, 0usize);
    // Small, fixed-cardinality tallies (~10 domains, ~5 languages) — a linear Vec scan is the right
    // primitive at this scale, not a hashmap of any kind, std or hashtrinity's.
    let mut by_domain: Vec<(String, usize)> = Vec::new();
    let mut by_lang: Vec<(String, usize)> = Vec::new();

    for rec in records.iter().take(n.max(records.len().min(n * 20))) {
        if pages.len() >= n {
            break;
        }
        let Some(info) = field(rec, "page_info") else {
            continue;
        };
        let Some(img_path) = field(info, "image_path").and_then(as_str) else {
            continue;
        };
        let attr = field(info, "page_attribute");
        let data_source = attr
            .and_then(|a| field(a, "data_source"))
            .and_then(as_str)
            .unwrap_or("?")
            .to_string();
        let language = attr
            .and_then(|a| field(a, "language"))
            .and_then(as_str)
            .unwrap_or("?")
            .to_string();

        let full_path = format!("{dir}/images/{img_path}");
        let bytes = match std::fs::read(&full_path) {
            Ok(b) => b,
            Err(_) => {
                decode_fail += 1;
                continue;
            }
        };
        let img = match transcode::preview::decode_image(&bytes) {
            Ok(i) => i,
            Err(_) => {
                decode_fail += 1;
                continue;
            }
        };

        // Ground truth: layout_dets[].text in reading `order`, skipping ignored furniture.
        let mut dets: Vec<(f64, &str)> = Vec::new();
        for d in arr(field(rec, "layout_dets").unwrap_or(&SyntaxTerm::Nb)) {
            if as_bool(field(d, "ignore").unwrap_or(&SyntaxTerm::Nb)) {
                continue;
            }
            let Some(txt) = field(d, "text").and_then(as_str) else {
                continue;
            };
            if txt.is_empty() {
                continue;
            }
            let order = field(d, "order").and_then(as_f64).unwrap_or(0.0);
            dets.push((order, txt));
        }
        dets.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let gt: String = dets.iter().map(|(_, t)| *t).collect::<Vec<_>>().join(" ");
        if gt.is_empty() {
            gt_empty += 1;
        }

        match by_domain.iter_mut().find(|(k, _)| *k == data_source) {
            Some((_, c)) => *c += 1,
            None => by_domain.push((data_source.clone(), 1)),
        }
        match by_lang.iter_mut().find(|(k, _)| *k == language) {
            Some((_, c)) => *c += 1,
            None => by_lang.push((language.clone(), 1)),
        }

        pages.push(Page {
            path: img_path.to_string(),
            width: img.width,
            height: img.height,
            gt,
            data_source,
            language,
        });
    }

    println!(
        "loaded {} pages ({} decode/read failures, {} with empty ground truth)\n",
        pages.len(),
        decode_fail,
        gt_empty
    );

    println!("{:<12} {:>6}", "DOMAIN", "N");
    by_domain.sort_by_key(|b| std::cmp::Reverse(b.1));
    for (k, c) in &by_domain {
        println!("{k:<12} {c:>6}");
    }
    println!("\n{:<20} {:>6}", "LANGUAGE", "N");
    by_lang.sort_by_key(|b| std::cmp::Reverse(b.1));
    for (k, c) in &by_lang {
        println!("{k:<20} {c:>6}");
    }

    println!(
        "\n{:<50} {:>6} {:>6} {:>10} {:<12} {:<10}",
        "PATH", "W", "H", "GT CHARS", "DOMAIN", "LANG"
    );
    for p in pages.iter().take(8) {
        let short = if p.path.len() > 48 {
            &p.path[..48]
        } else {
            &p.path
        };
        println!(
            "{:<50} {:>6} {:>6} {:>10} {:<12} {:<10}",
            short,
            p.width,
            p.height,
            p.gt.chars().count(),
            p.data_source,
            p.language
        );
    }
    if let Some(p) = pages.first() {
        let preview: String = p.gt.chars().take(200).collect();
        println!(
            "\nfirst page GT preview ({} total chars):\n{}",
            p.gt.chars().count(),
            preview
        );
    }
    if let Some(p) = pages.iter().find(|p| p.language == "simplified_chinese") {
        let preview: String = p.gt.chars().take(120).collect();
        println!(
            "\nfirst zh page GT preview ({}, {} total chars):\n{}",
            p.path,
            p.gt.chars().count(),
            preview
        );
    }
}
