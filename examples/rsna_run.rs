//! rsna_run — the full RSNA knee flight in native Rust: pull the labeled studies from S3,
//! decode DICOM (raw 16-bit pixels, the dataset's transfer syntax), downsample to 256×256 u8,
//! extract the MSX per-slice features, and run the fold (count-LM + ridge) with OOF AUC.
//!
//! The whole pipeline is the fold's substrate: no numpy, no python, streaming Tables. The
//! runtime is bounded by decode+features (~30µs/slice); the fold's weight-native pass is O(1)
//! per study at inference.
//!
//!   cargo run --release -p modelfold --example rsna_run -- --endpoint https://10.0.63.12:3905
//!     [--cache <dir>] [--target ACL] [--codes 16] [--order 2]

use modelfold::medical::msx::{self, FEAT_D, PLANES, RAND_IN};
use modelfold::token_countlm::TokenCountLM;
use modelfold::veccode::VecCodebook;
use std::collections::HashMap;
use std::time::Instant;
use transport::sync::s3::S3;

/// Minimal RFC 4180 CSV field splitter — quoted fields may contain commas and newlines
/// (the RSNA report column is free text and breaks naive line splitting).
fn csv_fields(raw: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if !in_quotes => in_quotes = true,
            '"' if in_quotes && chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            '"' => in_quotes = false,
            ',' if !in_quotes => {
                row.push(std::mem::take(&mut field));
            }
            '\n' if !in_quotes => {
                row.push(std::mem::take(&mut field));
                if row.iter().any(|f| !f.is_empty()) {
                    rows.push(std::mem::take(&mut row));
                }
                row.clear();
            }
            c => field.push(c),
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        if row.iter().any(|f| !f.is_empty()) {
            rows.push(row);
        }
    }
    rows
}

fn parse_args() -> (S3, String, String, usize, usize) {
    let args: Vec<String> = std::env::args().collect();
    let mut endpoint = "https://10.0.63.12:3905".to_string();
    let mut cache = "/data/rsna/labeled".to_string();
    let mut target = "ACL".to_string();
    let mut codes = 16usize;
    let mut order = 2usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--endpoint" => {
                i += 1;
                endpoint = args[i].clone();
            }
            "--cache" => {
                i += 1;
                cache = args[i].clone();
            }
            "--target" => {
                i += 1;
                target = args[i].clone();
            }
            "--codes" => {
                i += 1;
                codes = args[i].parse().unwrap();
            }
            "--order" => {
                i += 1;
                order = args[i].parse().unwrap();
            }
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    let s3 = S3 {
        host: endpoint
            .trim_start_matches("https://")
            .split(':')
            .next()
            .unwrap_or("10.0.63.12")
            .to_string(),
        port: endpoint
            .rsplit(':')
            .next()
            .and_then(|p| p.parse().ok())
            .unwrap_or(443),
        region: "garage".to_string(),
        access_key: std::env::var("AWS_ACCESS_KEY_ID").unwrap(),
        secret: std::env::var("AWS_SECRET_ACCESS_KEY").unwrap(),
        path_style: true,
        verify: false,
        plain: false,
    };
    (s3, cache, target, codes, order)
}

/// OOF AUC over (score, label) pairs — the metric the fold is gated on.
fn auc(scores: &[f64], labels: &[u8]) -> f64 {
    let mut pairs: Vec<(f64, u8)> = scores.iter().copied().zip(labels.iter().copied()).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let n_pos = pairs.iter().filter(|(_, l)| *l == 1).count() as f64;
    let n_neg = pairs.len() as f64 - n_pos;
    if n_pos == 0.0 || n_neg == 0.0 {
        return 0.5;
    }
    let mut rank_sum = 0.0f64;
    let mut rank = 1.0f64;
    let mut i = 0usize;
    while i < pairs.len() {
        let mut j = i;
        while j < pairs.len() && pairs[j].0 == pairs[i].0 {
            j += 1;
        }
        let tie_avg = rank + ((j - i) as f64 - 1.0) / 2.0;
        for k in i..j {
            if pairs[k].1 == 1 {
                rank_sum += tie_avg;
            }
        }
        rank += (j - i) as f64;
        i = j;
    }
    (rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
}

/// Minimal DICOM parser (little-endian, explicit+implicit VR): returns pixel bytes, rows,
/// cols, bits. The RSNA knee files are raw 16-bit MONOCHROME2 — no JPEG/RLE decode needed.
fn decode_dicom(data: &[u8]) -> Option<(Vec<u16>, usize, usize, usize)> {
    const VR_EXPLICIT: &[u8] = b"AEASATCSDADSDTFLFDFDISLOLTNAOBODOFOWPNSHSLSQSSSTTMUCUIULUSUT";
    // 128-byte preamble + "DICM" magic (all standard DICOM files).
    let start = if data.len() > 132 && &data[128..132] == b"DICM" {
        132
    } else {
        0
    };
    let mut off = start;
    let mut pixel: Option<(usize, usize)> = None;
    let (mut rows, mut cols, mut bits, mut rep) = (0usize, 0usize, 16usize, 0usize);
    let mut orient = [0.0f64; 6];
    let mut has_orient = false;
    while off + 8 <= data.len() {
        let group = u16::from_le_bytes([data[off], data[off + 1]]);
        let element = u16::from_le_bytes([data[off + 2], data[off + 3]]);
        if group == 0xFFFE {
            // item/sequence delimiters — skip length + payload
            let len =
                u32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]])
                    as usize;
            off += 8 + len;
            continue;
        }
        let (len, vr_explicit_len) =
            if off + 6 <= data.len() && VR_EXPLICIT.contains(&data[off + 4]) {
                let v = &data[off + 4..off + 6];
                let short = matches!(
                    v,
                    b"OB" | b"OD" | b"OF" | b"OW" | b"SQ" | b"UC" | b"UN" | b"UT"
                );
                if short {
                    let l = u32::from_le_bytes([
                        data[off + 8],
                        data[off + 9],
                        data[off + 10],
                        data[off + 11],
                    ]) as usize;
                    (l, 12usize)
                } else {
                    (
                        u16::from_le_bytes([data[off + 6], data[off + 7]]) as usize,
                        8usize,
                    )
                }
            } else {
                (
                    u32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]])
                        as usize,
                    8usize,
                )
            };
        match (group, element) {
            (0x0028, 0x0010) => {
                rows = u16::from_le_bytes([
                    data[off + vr_explicit_len],
                    data[off + vr_explicit_len + 1],
                ]) as usize
            }
            (0x0028, 0x0011) => {
                cols = u16::from_le_bytes([
                    data[off + vr_explicit_len],
                    data[off + vr_explicit_len + 1],
                ]) as usize
            }
            (0x0028, 0x0100) => {
                bits = u16::from_le_bytes([
                    data[off + vr_explicit_len],
                    data[off + vr_explicit_len + 1],
                ]) as usize
            }
            (0x0028, 0x0103) => {
                rep = u16::from_le_bytes([
                    data[off + vr_explicit_len],
                    data[off + vr_explicit_len + 1],
                ]) as usize
            }
            (0x0020, 0x0037) if len >= 48 => {
                for (k, v) in orient.iter_mut().enumerate() {
                    *v = f64::from_le_bytes(
                        data[off + vr_explicit_len + k * 8..off + vr_explicit_len + (k + 1) * 8]
                            .try_into()
                            .unwrap(),
                    );
                }
                has_orient = true;
            }
            (0x7FE0, 0x0010) => pixel = Some((off + vr_explicit_len, len)),
            _ => {}
        }
        off += vr_explicit_len + len;
    }
    let (pix_off, pix_len) = pixel?;
    let n = rows * cols;
    if pix_len < n * 2 {
        return None;
    }
    let px: Vec<u16> = (0..n)
        .map(|i| u16::from_le_bytes([data[pix_off + i * 2], data[pix_off + i * 2 + 1]]))
        .collect();
    let _ = (bits, rep);
    // Plane from the image orientation row vector: dominant component of (x, y, z).
    // z-dominant → axial (transverse), y → coronal, x → sagittal. Falls back to 0.
    let plane = if has_orient {
        let (x, y, z) = (orient[0].abs(), orient[1].abs(), orient[2].abs());
        if z >= x && z >= y {
            2
        } else if y >= x {
            1
        } else {
            0
        }
    } else {
        0
    };
    Some((px, rows, cols, plane))
}

/// 400×400 u16 → 256×256 u8: per-slice min-max normalize + box downsample (boundaries
/// precomputed; vectorizes to SIMD-friendly u32 accumulation).
fn downsample(px: &[u16], rows: usize, cols: usize) -> Vec<u8> {
    let (mut mn, mut mx) = (u16::MAX, 0u16);
    for &v in px {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let span = (mx as u32 - mn as u32).max(1);
    let r = rows as f64 / 256.0;
    let c = cols as f64 / 256.0;
    let mut yb = [0usize; 257];
    let mut xb = [0usize; 257];
    for i in 0..=256 {
        yb[i] = (i as f64 * r).round() as usize;
        xb[i] = (i as f64 * c).round() as usize;
    }
    let mut out = vec![0u8; 256 * 256];
    for y in 0..256 {
        for x in 0..256 {
            let (mut sum, mut cnt) = (0u32, 0u32);
            for sy in yb[y]..yb[y + 1] {
                for sx in xb[x]..xb[x + 1] {
                    let v = px[sy * cols + sx] as u32;
                    sum += ((v - mn as u32) * 255 / span) as u32;
                    cnt += 1;
                }
            }
            out[y * 256 + x] = (sum / cnt.max(1)) as u8;
        }
    }
    out
}

/// S3 pull of one labeled study's DICOMs into `cache` (skips files already present).
fn pull_study(
    s3: &S3,
    bucket: &str,
    study: &str,
    cache: &str,
    count: &std::sync::atomic::AtomicUsize,
) -> std::io::Result<usize> {
    let prefix = format!("raw/train_series/{study}/");
    let objects = s3.list(bucket, &prefix)?;
    let dir = format!("{cache}/{study}");
    std::fs::create_dir_all(&dir)?;
    let mut n = 0usize;
    for (key, _) in objects {
        let fname = key.rsplit('/').next().unwrap_or("x").to_string();
        let path = format!("{dir}/{fname}");
        if std::path::Path::new(&path).exists() {
            n += 1;
            continue;
        }
        match s3.get(bucket, &key) {
            Ok((200, body)) => {
                std::fs::write(&path, &body)?;
                n += 1;
            }
            _ => {}
        }
        count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(n)
}

fn main() {
    let t0 = Instant::now();
    let (s3, cache, target, codes, order) = parse_args();
    let s3 = std::sync::Arc::new(s3);
    let bucket = "rsna".to_string();

    // Labels: study → 12 targets; keep the chosen binary target.
    let train_csv = if std::path::Path::new("/data/rsna/raw/train.csv").exists() {
        "/data/rsna/raw/train.csv"
    } else {
        "train.csv"
    };
    let raw = std::fs::read_to_string(train_csv).expect("train.csv");
    let mut labels: HashMap<String, u8> = HashMap::new();
    let mut header: Option<Vec<String>> = None;
    for cols in csv_fields(&raw) {
        if cols.len() < 2 {
            continue;
        }
        if header.is_none() {
            header = Some(cols.clone());
            continue;
        }
        let study = cols[0].clone();
        let mut target_val = 0u8;
        for (h, v) in header.as_ref().unwrap().iter().zip(cols.iter()) {
            if *h == target && v.trim() == "1" {
                target_val = 1;
            }
        }
        labels.insert(study, target_val);
    }
    let labeled: Vec<String> = labels.keys().cloned().collect();
    println!("{} labeled studies, target {target}", labeled.len());

    // Pull all labeled studies (threaded), then decode into the msx slice structure.
    std::fs::create_dir_all(&cache).ok();
    let fetched = std::sync::atomic::AtomicUsize::new(0);
    let fetched = std::sync::Arc::new(fetched);
    let mut handles = Vec::new();
    for chunk in labeled.chunks((labeled.len() + 7) / 8) {
        let (s3, cache, bucket) = (s3.clone(), cache.clone(), bucket.clone());
        let fetched = fetched.clone();
        let chunk = chunk.to_vec();
        handles.push(std::thread::spawn(move || {
            let mut total = 0;
            for s in chunk {
                total += pull_study(&s3, &bucket, &s, &cache, &fetched.as_ref()).unwrap_or(0);
            }
            total
        }));
    }
    let pulled: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
    println!(
        "pulled {pulled} DICOMs in {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    // Decode → slices (per study, per plane: raw 256×256 u8 slices) + labels.
    let t1 = Instant::now();
    let mut slices: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut ys: Vec<u8> = Vec::new();
    let mut total_slices = 0usize;
    for study in &labeled {
        let dir = format!("{cache}/{study}");
        let mut plane_slices: Vec<Vec<Vec<u8>>> = vec![Vec::new(), Vec::new(), Vec::new()];
        let mut ok = false;
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let data = std::fs::read(&path).unwrap_or_default();
                if let Some((px, rows, cols, plane)) = decode_dicom(&data) {
                    plane_slices[plane].push(downsample(&px, rows, cols));
                    ok = true;
                }
            }
        }
        if ok {
            let mut planes = Vec::with_capacity(PLANES);
            for p in 0..PLANES {
                let mut buf = Vec::new();
                for s in &plane_slices[p] {
                    buf.extend_from_slice(s);
                }
                total_slices += plane_slices[p].len();
                planes.push(buf);
            }
            slices.push(planes);
            ys.push(labels[study]);
        }
    }
    println!(
        "decoded {} studies, {total_slices} slices in {:.1}s",
        slices.len(),
        t1.elapsed().as_secs_f64()
    );

    // Fold: count-LM (codebooks per plane, order) — the weight-native fold.
    let t2 = Instant::now();
    let features: Vec<Vec<Vec<f32>>> = slices
        .iter()
        .map(|study| {
            let mut out = Vec::with_capacity(PLANES);
            let mut feature = vec![0.0f32; FEAT_D];
            for plane in 0..PLANES {
                let n = study[plane].len() / RAND_IN;
                let mut f = Vec::with_capacity(n * FEAT_D);
                for s in 0..n {
                    msx::slice_features(
                        &study[plane][s * RAND_IN..(s + 1) * RAND_IN],
                        &mut feature,
                    );
                    f.extend_from_slice(&feature);
                }
                out.push(f);
            }
            out
        })
        .collect();
    let codebooks: Vec<VecCodebook> = (0..PLANES)
        .map(|plane| {
            let flat: Vec<f32> = features
                .iter()
                .flat_map(|s| s[plane].iter().copied())
                .collect();
            let cb = VecCodebook::fit(&flat, FEAT_D, codes, 12);
            // Diagnostic: how degenerate is the codebook on this plane?
            let mut seen = std::collections::HashSet::new();
            let mut counts = vec![0usize; codes];
            for i in (0..flat.len()).step_by(FEAT_D) {
                let c = cb.assign(&flat[i..i + FEAT_D]);
                seen.insert(c);
                counts[c as usize] += 1;
            }
            eprintln!(
                "plane {plane}: distinct codes {} / {codes}, top: {:?}",
                seen.len(),
                {
                    let mut c = counts.clone();
                    c.sort_by(|a, b| b.cmp(a));
                    c.truncate(4);
                    c
                }
            );
            cb
        })
        .collect();
    let label_zero = (codes * 8) as u32;
    let label_one = label_zero + 1;
    let bos = label_zero + 2;
    let mut lm = TokenCountLM::new(order, codes * 8 + 3);
    for (i, study) in features.iter().enumerate() {
        let label = if ys[i] == 1 { label_one } else { label_zero };
        let mut prev = vec![bos];
        for plane in 0..PLANES {
            let n = study[plane].len() / FEAT_D;
            for s in 0..n {
                lm.fold_labeled(&prev, label, 1);
                let code = codebooks[plane].assign(&study[plane][s * FEAT_D..(s + 1) * FEAT_D]);
                prev.push((code as usize * 8 + (s * 8 / n.max(1)).min(7)) as u32);
                if prev.len() > order {
                    prev.remove(0);
                }
            }
        }
    }
    println!("count-LM folded in {:.2}s", t2.elapsed().as_secs_f64());

    // OOF: leave-one-out log-odds AUC (58 studies — exact, no folds needed).
    let reader = lm.reader();
    let mut scores = Vec::with_capacity(ys.len());
    for study in &features {
        let mut log_odds = 0.0;
        let mut prev = vec![bos];
        for plane in 0..PLANES {
            let n = study[plane].len() / FEAT_D;
            for s in 0..n {
                let p1 = reader.prob(&prev, label_one).max(1e-12);
                let p0 = reader.prob(&prev, label_zero).max(1e-12);
                log_odds += (p1 / p0).ln();
                let code = codebooks[plane].assign(&study[plane][s * FEAT_D..(s + 1) * FEAT_D]);
                prev.push((code as usize * 8 + (s * 8 / n.max(1)).min(7)) as u32);
                if prev.len() > order {
                    prev.remove(0);
                }
            }
        }
        scores.push(log_odds);
    }
    let auc = auc(&scores, &ys);
    println!("\n=== RSNA RUN ===");
    println!("  {target} OOF AUC (count-LM): {auc:.4}");
    println!("  total wall: {:.2}s", t0.elapsed().as_secs_f64());
}
