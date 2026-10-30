//! rsna_convert — the RSNA knee DICOM → fold-framework ingest.
//!
//! Produces the framework's own binary formats (`modelfold::medical::msx` readers):
//!
//!   slices_train.bin / slices_val.bin   — MSXS1: raw 256×256 u8 slices, per study per plane
//!   msx_train.bin / msx_val.bin         — MSXF2: label + plane counts + 10 hand features/slice
//!
//! The model itself is NOT here: `msx_bench --data=<dir>` runs the proven stack (count-LM,
//! ridge, attention) on these files. This binary is only the lift — DICOM bytes into the
//! framework's formats, from the zip object in S3 (range reads) or a local tree.
//!
//!   rsna_convert --full --endpoint http://127.0.0.1:3900 --out /data/rsna/fold
//!   rsna_convert --labeled --endpoint https://10.0.63.12:3905 --out /data/rsna/fold

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use hashtrinity::sync::s3::S3;
use modelfold::medical::msx::{self, F_SLICE, HW, PLANES};
use std::collections::HashMap;
use std::time::Instant;

impl StudyData {
    fn clone_study(&self) -> StudyData {
        StudyData {
            uid: self.uid.clone(),
            label: self.label,
            labels: self.labels,
            slices: self.slices.clone(),
            hand: self.hand.clone(),
        }
    }
}

trait ClonedStudy {
    fn cloned_study(&self) -> Vec<StudyData>;
}
impl ClonedStudy for [StudyData] {
    fn cloned_study(&self) -> Vec<StudyData> {
        self.iter().map(StudyData::clone_study).collect()
    }
}

#[derive(Clone)]
struct StudyData {
    uid: String,
    label: u8,
    labels: [u8; 12],
    slices: Vec<Vec<Vec<u8>>>, // plane → raw HW×HW slices
    hand: Vec<Vec<Vec<f32>>>,  // plane → 10 features per slice
}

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

/// Minimal DICOM parser (little-endian, explicit+implicit VR): pixels u16, rows, cols, plane.
fn decode_dicom(data: &[u8]) -> Option<(Vec<u16>, usize, usize, usize)> {
    const VR_EXPLICIT: &[u8] = b"AEASATCSDADSDTFLFDFDISLOLTNAOBODOFOWPNSHSLSQSSSTTMUCUIULUSUT";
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
            let len =
                u32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]])
                    as usize;
            off += 8 + len;
            continue;
        }
        let (len, vr_len) = if off + 6 <= data.len() && VR_EXPLICIT.contains(&data[off + 4]) {
            let v = &data[off + 4..off + 6];
            if matches!(
                v,
                b"OB" | b"OD" | b"OF" | b"OW" | b"SQ" | b"UC" | b"UN" | b"UT"
            ) {
                (
                    u32::from_le_bytes([
                        data[off + 8],
                        data[off + 9],
                        data[off + 10],
                        data[off + 11],
                    ]) as usize,
                    12usize,
                )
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
                rows = u16::from_le_bytes([data[off + vr_len], data[off + vr_len + 1]]) as usize
            }
            (0x0028, 0x0011) => {
                cols = u16::from_le_bytes([data[off + vr_len], data[off + vr_len + 1]]) as usize
            }
            (0x0028, 0x0100) => {
                bits = u16::from_le_bytes([data[off + vr_len], data[off + vr_len + 1]]) as usize
            }
            (0x0028, 0x0103) => {
                rep = u16::from_le_bytes([data[off + vr_len], data[off + vr_len + 1]]) as usize
            }
            (0x0020, 0x0037) if len >= 48 => {
                for (k, v) in orient.iter_mut().enumerate() {
                    *v = f64::from_le_bytes(
                        data[off + vr_len + k * 8..off + vr_len + (k + 1) * 8]
                            .try_into()
                            .unwrap(),
                    );
                }
                has_orient = true;
            }
            (0x7FE0, 0x0010) => pixel = Some((off + vr_len, len)),
            _ => {}
        }
        off += vr_len + len;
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

/// Min-max normalize + box downsample to the framework's 256×256 u8 input (HW × HW).
fn to_slice_u8(px: &[u16], rows: usize, cols: usize) -> Vec<u8> {
    let (mut mn, mut mx) = (u16::MAX, 0u16);
    for &v in px {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let span = (mx as u32 - mn as u32).max(1);
    let r = rows as f64 / HW as f64;
    let c = cols as f64 / HW as f64;
    let mut yb = [0usize; HW + 1];
    let mut xb = [0usize; HW + 1];
    for i in 0..=HW {
        yb[i] = (i as f64 * r).round() as usize;
        xb[i] = (i as f64 * c).round() as usize;
    }
    let mut out = vec![0u8; HW * HW];
    for y in 0..HW {
        for x in 0..HW {
            let (mut sum, mut cnt) = (0u32, 0u32);
            for sy in yb[y]..yb[y + 1] {
                for sx in xb[x]..xb[x + 1] {
                    sum += ((px[sy * cols + sx] as u32 - mn as u32) * 255 / span) as u32;
                    cnt += 1;
                }
            }
            out[y * HW + x] = (sum / cnt.max(1)) as u8;
        }
    }
    out
}

/// Write the MSXS1 slice file (readers: `msx::read_slices`).
fn write_msxs1(path: &str, studies: &[(String, Vec<Vec<u8>>)]) -> std::io::Result<()> {
    let mut out = Vec::new();
    out.extend_from_slice(b"MSXS1");
    out.extend_from_slice(&(studies.len() as u32).to_le_bytes());
    for (_idx, (_, planes)) in studies.iter().enumerate() {
        let lens = [
            planes[0].len() / (HW * HW),
            planes[1].len() / (HW * HW),
            planes[2].len() / (HW * HW),
        ];
        let counts: [u8; PLANES] = [lens[0] as u8, lens[1] as u8, lens[2] as u8];
        out.extend_from_slice(&counts);
        for plane in planes {
            out.extend_from_slice(plane);
        }
    }
    std::fs::write(path, out)
}

/// Write the MSXF2 feature file (readers: `msx::load_labels` / `msx::load_features`).
fn write_msxf2(path: &str, studies: &[(String, u8, Vec<Vec<f32>>)]) -> std::io::Result<()> {
    let mut out = Vec::new();
    out.extend_from_slice(b"MSXF2");
    out.extend_from_slice(&(studies.len() as u32).to_le_bytes());
    out.extend_from_slice(&(F_SLICE as u32).to_le_bytes());
    let mut n_written = 0usize;
    for (_, label, planes) in studies {
        out.push(*label);
        let counts: [u8; PLANES] = [
            (planes[0].len() / F_SLICE) as u8,
            (planes[1].len() / F_SLICE) as u8,
            (planes[2].len() / F_SLICE) as u8,
        ];
        out.extend_from_slice(&counts);
        for plane in planes {
            for f in plane {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        n_written += 1;
    }
    eprintln!(
        "DBG {path}: header n={} written={} bytes={}",
        studies.len(),
        n_written,
        out.len()
    );
    std::fs::write(path, out)
}

fn main() {
    let t0 = Instant::now();
    let out_dir = std::env::args()
        .position(|a| a == "--out")
        .map(|i| std::env::args().nth(i + 1).unwrap())
        .unwrap_or_else(|| "/data/rsna/fold".to_string());
    let endpoint = std::env::args()
        .position(|a| a == "--endpoint")
        .map(|i| std::env::args().nth(i + 1).unwrap())
        .unwrap_or_else(|| "http://127.0.0.1:3900".to_string());
    let cache = std::env::args()
        .position(|a| a == "--cache")
        .map(|i| std::env::args().nth(i + 1).unwrap())
        .unwrap_or_else(|| "/data/rsna/labeled".to_string());

    let (plain, host, port) = if let Some(rest) = endpoint.strip_prefix("http://") {
        let (h, p) = rest
            .rsplit_once(':')
            .map(|(h, p)| (h.to_string(), p.parse().unwrap()))
            .unwrap_or((rest.to_string(), 80));
        (true, h, p)
    } else {
        let rest = endpoint.strip_prefix("https://").unwrap_or(&endpoint);
        let (h, p) = rest
            .rsplit_once(':')
            .map(|(h, p)| (h.to_string(), p.parse().unwrap()))
            .unwrap_or((rest.to_string(), 443));
        (false, h, p)
    };
    let s3 = S3 {
        host,
        port,
        region: "garage".to_string(),
        access_key: std::env::var("AWS_ACCESS_KEY_ID").unwrap(),
        secret: std::env::var("AWS_SECRET_ACCESS_KEY").unwrap(),
        path_style: true,
        verify: false,
        plain,
    };

    // Labels: the 58 expert-labeled studies; binary label = ACL (the framework faces are
    // binary; the 12-target macro comes from the multi-target stack later).
    let labels_path = if std::path::Path::new("/data/rsna/raw/train.csv").exists() {
        "/data/rsna/raw/train.csv"
    } else {
        "train.csv"
    };
    const T12: [&str; 12] = [
        "ACL",
        "MCL",
        "Medial Meniscus",
        "Lateral Meniscus",
        "Medial OA",
        "Lateral OA",
        "PF OA",
        "Effusion",
        "Synovitis",
        "Baker's",
        "Contusion",
        "Fracture",
    ];
    let raw = std::fs::read_to_string(labels_path).expect("train.csv");
    let mut labels12: HashMap<String, [u8; 12]> = HashMap::new();
    let mut header: Option<Vec<String>> = None;
    for cols in csv_fields(&raw) {
        if cols.len() < 3 {
            continue;
        }
        if header.is_none() {
            header = Some(cols.clone());
            continue;
        }
        let uid = cols[0].trim().to_string();
        let mut vals = [0u8; 12];
        if let Some(h) = &header {
            for (hi, hname) in h.iter().enumerate() {
                if let Some(ti) = T12.iter().position(|&t| t == hname) {
                    if cols.get(hi).map(|v| v.trim() == "1").unwrap_or(false) {
                        vals[ti] = 1;
                    }
                }
            }
        }
        labels12.insert(uid, vals);
    }
    let acl: HashMap<String, u8> = labels12.iter().map(|(u, l)| (u.clone(), l[0])).collect();
    // Pull all labeled-study objects (threaded, cached).
    std::fs::create_dir_all(&cache).ok();
    let studies: Vec<String> = {
        let mut all: Vec<String> = Vec::new();
        let mut list = s3.list("rsna", "raw/train_series/").unwrap_or_default();
        list.sort();
        let mut last = String::new();
        for (key, _) in list {
            let study = key.split('/').nth(2).unwrap_or("").to_string();
            if study != last && !study.is_empty() {
                all.push(study.clone());
                last = study;
            }
        }
        all
    };
    println!("{} labeled studies in bucket", studies.len());

    // Pull + decode per study, freeing DICOM bytes immediately (the full labeled set is
    // ~6.5GB of raw DICOMs — larger than the available disk — so no full cache is possible).
    let s3 = std::sync::Arc::new(s3);
    let fetched = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let decoded: std::sync::Mutex<Vec<StudyData>> = std::sync::Mutex::new(Vec::new());
    let _t1 = Instant::now();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in studies.chunks(8) {
            let (s3, cache) = (s3.clone(), cache.clone());
            let acl = acl.clone();
            let labels12 = labels12.clone();
            let chunk = chunk.to_vec();
            let fetched = fetched.clone();
            let decoded = &decoded;
            handles.push(scope.spawn(move || {
                for study in chunk {
                    let dir = format!("{cache}/{study}");
                    std::fs::create_dir_all(&dir).ok();
                    let prefix = format!("raw/train_series/{study}/");
                    let mut plane_slices: Vec<Vec<Vec<u8>>> =
                        vec![Vec::new(), Vec::new(), Vec::new()];
                    let mut plane_hand: Vec<Vec<Vec<f32>>> =
                        vec![Vec::new(), Vec::new(), Vec::new()];
                    let mut ok = false;
                    if let Ok(objects) = s3.list("rsna", &prefix) {
                        for (key, _) in objects {
                            if let Ok((200, body)) = s3.get("rsna", &key) {
                                fetched.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if let Some((px, rows, cols, plane)) = decode_dicom(&body) {
                                    if plane_slices[plane].len() >= 255 {
                                        continue;
                                    }
                                    let img = to_slice_u8(&px, rows, cols);
                                    plane_slices[plane].push(img);
                                    plane_hand[plane].push(
                                        msx::hand_features_10(&plane_slices[plane].last().unwrap())
                                            .to_vec(),
                                    );
                                    ok = true;
                                }
                            }
                        }
                    }
                    std::fs::remove_dir_all(&dir).ok();
                    if ok {
                        decoded.lock().unwrap().push(StudyData {
                            uid: study.clone(),
                            label: acl.get(&study).copied().unwrap_or(0),
                            labels: labels12.get(&study).copied().unwrap_or([0u8; 12]),
                            slices: plane_slices,
                            hand: plane_hand,
                        });
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
    let mut decoded = decoded.into_inner().unwrap();
    println!(
        "pulled+decoded {} studies ({} objects) in {:.1}s",
        decoded.len(),
        fetched.load(std::sync::atomic::Ordering::Relaxed),
        t0.elapsed().as_secs_f64()
    );

    // Multi-label stratified 46/12 split: EVERY target keeps ~20% of its positives in val
    // (the ACL-only stratification floored the other 11 targets' val AUC at 0.50). Greedy:
    // studies sorted by total positive count (rarest first), val-quota per target = 20%.
    decoded.sort_by(|a, b| a.uid.cmp(&b.uid));
    let n_val = 18usize;
    let all_12: Vec<[u8; 12]> = decoded.iter().map(|s| s.labels).collect();
    let totals: [usize; 12] =
        std::array::from_fn(|ti| all_12.iter().filter(|l| l[ti] == 1).count());
    let quota: [usize; 12] = std::array::from_fn(|ti| ((totals[ti] as f64) * 0.3).ceil() as usize);
    // Study order: rarest-positive first (greedy fills the hardest quotas first).
    let mut order: Vec<usize> = (0..decoded.len()).collect();
    order.sort_by(|&a, &b| {
        let pa = all_12[a].iter().filter(|&&v| v == 1).count();
        let pb = all_12[b].iter().filter(|&&v| v == 1).count();
        pa.cmp(&pb).then(decoded[a].uid.cmp(&decoded[b].uid))
    });
    let mut train: Vec<StudyData> = Vec::new();
    let mut val: Vec<StudyData> = Vec::new();
    let mut assigned = vec![false; decoded.len()];
    // Per-target quota rounds, rarest target first: each target's positives are drafted into
    // val until its 20% quota is met (guarantees every target has val positives).
    let mut target_order: Vec<usize> = (0..12).collect();
    target_order.sort_by(|&a, &b| totals[a].cmp(&totals[b]));
    for ti in target_order {
        let mut picked = 0;
        for &i in &order {
            if picked >= quota[ti] || val.len() >= n_val {
                break;
            }
            if !assigned[i] && decoded[i].labels[ti] == 1 {
                assigned[i] = true;
                val.push(decoded[i].clone());
                picked += 1;
            }
        }
    }
    // Fill the remaining val slots with any unassigned studies.
    for &i in &order {
        if val.len() >= n_val {
            break;
        }
        if !assigned[i] {
            assigned[i] = true;
            val.push(decoded[i].clone());
        }
    }
    for (i, s) in decoded.iter().enumerate() {
        if !assigned[i] {
            train.push(s.clone());
        }
    }
    let _ = &mut order;
    eprintln!(
        "DBG train {} (pos {}) / val {} (pos {})",
        train.len(),
        train.iter().filter(|t| t.label == 1).count(),
        val.len(),
        val.iter().filter(|t| t.label == 1).count()
    );
    println!("train {} / val {} studies", train.len(), val.len());

    // Flatten into the framework's file layout.
    let flatten = |set: &[StudyData]| -> (
        Vec<(String, Vec<Vec<u8>>)>,
        Vec<(String, u8, Vec<Vec<f32>>)>,
    ) {
        let slices: Vec<(String, Vec<Vec<u8>>)> = set
            .iter()
            .map(|s| {
                let planes: Vec<Vec<u8>> = s
                    .slices
                    .iter()
                    .map(|p| {
                        let mut buf = Vec::new();
                        for img in p {
                            buf.extend_from_slice(img);
                        }
                        buf
                    })
                    .collect();
                (s.uid.clone(), planes)
            })
            .collect();
        let hand: Vec<(String, u8, Vec<Vec<f32>>)> = set
            .iter()
            .map(|s| {
                let planes: Vec<Vec<f32>> = s
                    .hand
                    .iter()
                    .map(|p| p.iter().flatten().copied().collect())
                    .collect();
                (s.uid.clone(), s.label, planes)
            })
            .collect();
        (slices, hand)
    };
    let (train_slices, train_hand) = flatten(&train);
    let (val_slices, val_hand) = flatten(&val);

    std::fs::create_dir_all(&out_dir).expect("create out dir");
    write_msxs1(&format!("{out_dir}/slices_train.bin"), &train_slices).expect("slices_train");
    write_msxs1(&format!("{out_dir}/slices_val.bin"), &val_slices).expect("slices_val");
    write_msxf2(&format!("{out_dir}/msx_train.bin"), &train_hand).expect("msx_train");
    write_msxf2(&format!("{out_dir}/msx_val.bin"), &val_hand).expect("msx_val");
    // UID lists in FILE ORDER — the label key for downstream consumers (MSXF2 has no UIDs).
    std::fs::write(
        format!("{out_dir}/train_uids.txt"),
        train
            .iter()
            .map(|s| s.uid.clone() + "\n")
            .collect::<String>(),
    )
    .expect("train_uids");
    std::fs::write(
        format!("{out_dir}/val_uids.txt"),
        val.iter().map(|s| s.uid.clone() + "\n").collect::<String>(),
    )
    .expect("val_uids");
    println!(
        "wrote {out_dir}/{{slices_train,slices_val,msx_train,msx_val}}.bin in {:.1}s",
        t0.elapsed().as_secs_f64()
    );
    println!("next: msx_bench --data={out_dir} --features=countlm --metric=oof_auc");
}
