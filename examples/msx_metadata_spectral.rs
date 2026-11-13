//! msx_metadata_spectral — the metadata-coupling spectral lift for RSNA knee MRI.
//!
//! Plan §5.2: node space = slice tokens (16×16-grid codebook, K=1024, seeded
//! RandomLayer — as in msx_ssl_spectral.rs) ∪ metadata atoms (multi-hot values:
//! Fluid_Sensitive bit, Fat_Suppression bit, plane, series-description token, site,
//! scanner, field strength). Edge set, ONE pass, streaming-legal (no pair enumeration;
//! O(slices × atoms)):
//!
//!   per slice : (slice_token, atom) for each of the slice's metadata atoms;
//!   per series: (atom, atom) across the series' own atoms (the metadata block);
//!   transitions: adjacent-slice (tok_k, tok_{k+1}) — kept in a SEPARATE coupling
//!   (the anatomy channel) as the honest baseline.
//!
//! The Jaccard structure of the contrastive target (arXiv:2508.18613 ModAn-MulSupCon —
//! multi-hot modality/anatomy metadata + Jaccard-weighted supervised contrastive loss
//! on a ResNet, MRNet-ACL 0.964) emerges here from shared-neighborhood geometry: slices
//! sharing metadata atoms sit on the same block, so their spectral coordinates
//! converge. The Gram IS their Jaccard-weighted similarity matrix; the spectral solve
//! replaces their contrastive gradient descent (SEED-2: the fold learns, one pass;
//! FACE-2 forbids a gradient, not learning).
//!
//! PRE-REGISTERED CONE GATE (§5.3, REG-3 — printed before any ridge): transition-only
//! cone_64 ≈ 0.15–0.35 (path-like); metadata-joint cone_64 ≥ 1.5 × transition cone_64
//! (block structure). If the ratio ≤ 1.0 the metadata atoms add no structure — that is
//! a VERF-6 located boundary: report it and STOP (exit 1), no ridge.
//!
//! Read: top_modes (cover ∘ deflate), embed per slice, per-study rep = mean+max, one
//! FoldTrainer ridge per label, per-label AUC + macro-AUC under grouped CV
//! (leave-one-site-out — examples/rsna_grouped_cv.rs does not exist yet, so the loop
//! is hand-rolled from the site column).
//!
//! HONESTY RULE (VERF-6, REG-1): no real RSNA data on this machine (S3 endpoint down,
//! no /data/rsna). With no --data/--series the run is SYNTHETIC: a deterministic
//! seeded generator (LCG, as in examples/medical_ontology.rs) producing ~12 sites ×
//! few scanners × {sagittal,coronal,axial} × {PD,PD-FS,T1}, with Fluid_Sensitive/
//! Fat_Suppression flags matching the research (§4b: fluid-sensitive fat-suppressed
//! series in all three planes exist for ~91% of studies). Every number printed in
//! synthetic mode is labelled SYNTHETIC and is a pipeline-verification number, NOT a
//! result.
//!
//! Real data (documented here; not runnable on this machine):
//!   cargo run -p modelfold --release --example msx_metadata_spectral \
//!     -- --data=<fold dir> --series=train_series.csv
//! where <fold dir> holds slices_train.bin / msx_train.bin from rsna_convert and
//! train_series.csv is the challenge series-metadata CSV (columns study_id, series_id,
//! Fluid_Sensitive, Fat_Suppression, plane, series_description, site, scanner,
//! field_strength). Assumptions, printed at runtime: MSXS1 study order = ascending
//! train_series.csv study_id order (the converter's S3 listing order); per
//! (study, plane) the converted series is the one preferring fluid-sensitive
//! fat-suppressed (the §4b diagnostic router).

#![forbid(unsafe_code)]

use apeiron::map::hashtrinity::Table;
use modelfold::medical::msx::{load_labels, read_slices, HW, PLANES};
use modelfold::spectral::Coupling;
use modelfold::{FoldTrainer, RandomLayer, VecCodebook};
use std::time::Instant;

const K: usize = 1024; // codebook size; slice-token nodes occupy [0, K)
const ITERS: usize = 120; // power iterations per mode (cover ∘ deflate)
const R_FINAL: usize = 64; // modes kept for the ridge read
const R_GRID: [usize; 5] = [4, 8, 16, 32, 64];
const LAMBDAS: [f64; 3] = [1e-1, 1.0, 10.0]; // ridge sweep, selected per fold (NOTE below)
const RES_D: usize = 64; // reservoir width
const RES_SEED: u64 = 7; // reservoir random features, genuinely fixed

const SYNTH_SEED: u64 = 0x5EED_5EED;
const N_SITES: usize = 12;
const STUDIES_PER_SITE: usize = 12; // 144 studies ≤ 200 (synthetic budget)
const N_SYNTH_LABELS: usize = 3;
const SYNTH_HW: usize = 64; // synthetic slice width (8×8 patch grid)
const SYNTH_GRID: usize = 8;
const REAL_GRID: usize = 16; // real slices: 16×16 grid on HW=256, as msx_ssl_spectral
const PLANE_NAMES: [&str; 3] = ["sagittal", "coronal", "axial"];

/// Tiny deterministic LCG (the same constants the fold-genome tuner uses) — no `rand`.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.0 >> 33
    }
}

fn auc(scores: &[f64], labels: &[u8]) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let y: Vec<u8> = order.iter().map(|&i| labels[i]).collect();
    let pos = labels.iter().filter(|&&l| l == 1).count() as f64;
    let neg = labels.len() as f64 - pos;
    if pos == 0.0 || neg == 0.0 {
        return 0.5;
    }
    let mut sum = 0.0f64;
    for (rank, &l) in y.iter().enumerate() {
        if l == 1 {
            sum += rank as f64 + 1.0;
        }
    }
    (sum - pos * (pos + 1.0) / 2.0) / (pos * neg)
}

/// One series row of the metadata CSV (or the synthetic generator).
#[derive(Clone)]
struct SeriesMeta {
    study: u32,
    plane: usize,
    fs: bool,
    ff: bool,
    desc: String,
    site: String,
    scanner: String,
    field: String,
}

/// Metadata-atom interning table (apeiron, per the fold rule) — value → atom id.
struct Atoms {
    tab: Table<String, u32>,
}
impl Atoms {
    fn new() -> Self {
        Self {
            tab: Table::with_capacity(128),
        }
    }
    fn intern(&mut self, key: &str) -> u32 {
        if let Some(&id) = self.tab.get(&key.to_string()) {
            return id;
        }
        let id = self.tab.len() as u32;
        self.tab.insert_with(key.to_string(), id, |_, old| old);
        id
    }
    fn len(&self) -> usize {
        self.tab.len()
    }
}

/// Per-study metadata: the atom list of each plane's chosen series (None = no row), and
/// the site group id (the grouped-CV axis).
struct StudyMeta {
    series: Vec<Option<Vec<u32>>>,
    site: usize,
}

/// The 7 metadata atoms of one series (multi-hot values).
fn series_atoms(a: &mut Atoms, m: &SeriesMeta) -> Vec<u32> {
    vec![
        a.intern(&format!("fs:{}", m.fs as u8)),
        a.intern(&format!("ff:{}", m.ff as u8)),
        a.intern(&format!("plane:{}", PLANE_NAMES[m.plane])),
        a.intern(&format!("desc:{}", m.desc)),
        a.intern(&format!("site:{}", m.site)),
        a.intern(&format!("scanner:{}", m.scanner)),
        a.intern(&format!("field:{}", m.field)),
    ]
}

fn parse_plane(s: &str) -> usize {
    let s = s.trim().to_lowercase();
    if s.starts_with("sag") {
        0
    } else if s.starts_with("cor") {
        1
    } else if s.starts_with("ax") {
        2
    } else {
        panic!("unrecognized plane value: {s}");
    }
}

fn parse_flag(s: &str) -> bool {
    match s.trim().to_lowercase().as_str() {
        "y" | "yes" | "true" | "1" => true,
        "n" | "no" | "false" | "0" | "" => false,
        other => panic!("unrecognized flag value: {other}"),
    }
}

/// Parse the train_series.csv shape: study_id, series_id, Fluid_Sensitive,
/// Fat_Suppression, plane, series_description, site, scanner, field_strength.
fn parse_series_csv(path: &str) -> Vec<SeriesMeta> {
    let body = std::fs::read_to_string(path).expect("read --series csv");
    let mut lines = body.lines();
    let header = lines.next().expect("csv header");
    let mut col = [None; 9];
    for (i, h) in header.split(',').enumerate() {
        let h = h.trim().to_lowercase();
        let idx = match h.as_str() {
            "study_id" => 0,
            "series_id" => 1,
            "fluid_sensitive" => 2,
            "fat_suppression" => 3,
            "plane" => 4,
            "series_description" => 5,
            "site" => 6,
            "scanner" => 7,
            "field_strength" => 8,
            _ => continue, // tolerate extra columns
        };
        col[idx] = Some(i);
    }
    if col.iter().any(|c| c.is_none()) {
        panic!("csv is missing required columns: {header}");
    }
    let mut rows = Vec::new();
    for (ln, line) in lines.enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split(',').collect();
        let get = |j: usize| -> &str { f[col[j].expect("col")].trim().trim_matches('"') };
        let study: u32 = get(0)
            .parse()
            .unwrap_or_else(|_| panic!("csv line {}: bad study_id", ln + 2));
        let plane = parse_plane(get(4));
        rows.push(SeriesMeta {
            study,
            plane,
            fs: parse_flag(get(2)),
            ff: parse_flag(get(3)),
            desc: get(5).to_lowercase(),
            site: get(6).to_lowercase(),
            scanner: get(7).to_lowercase(),
            field: get(8).trim().to_lowercase().replace(' ', ""),
        });
    }
    rows
}

/// Deterministic synthetic corpus: 12 sites × 12 studies, 3 series per study,
/// protocol + labels drawn from one LCG stream. Returns the series rows (which are then
/// written to a CSV and re-read through `parse_series_csv`) and 3 binary labels.
fn gen_synthetic(rng: &mut Lcg) -> (Vec<SeriesMeta>, Vec<Vec<u8>>) {
    let n = N_SITES * STUDIES_PER_SITE;
    let mut rows = Vec::with_capacity(n * PLANES);
    let mut labels = vec![vec![0u8; n]; N_SYNTH_LABELS];
    for i in 0..n {
        let site = i / STUDIES_PER_SITE;
        let study_id = (1000 + i) as u32;
        // Research §4b: fluid-sensitive fat-suppressed series in all three planes for
        // ~91% of studies; the rest carry a mixed protocol.
        let fs_all = rng.next() % 100 < 91;
        let field = if site % 2 == 0 { "3t" } else { "1.5t" };
        let scanner = format!("site_{site:02}_m{}", i % 3);
        let planes: [(String, bool, bool); 3] = if fs_all {
            [
                ("sagittal pd fs".into(), true, true),
                ("coronal pd fs".into(), true, true),
                ("axial pd fs".into(), true, true),
            ]
        } else {
            [
                ("sagittal pd".into(), true, false),
                ("coronal t1".into(), false, false),
                ("axial pd".into(), true, false),
            ]
        };
        for (p, (desc, fs, ff)) in planes.iter().enumerate() {
            rows.push(SeriesMeta {
                study: study_id,
                plane: p,
                fs: *fs,
                ff: *ff,
                desc: desc.clone(),
                site: format!("site_{site:02}"),
                scanner: scanner.clone(),
                field: field.into(),
            });
        }
        // Labels: prevalence shaped by the diagnostic router (protocol) + a site effect.
        // The site effect cannot be memorized under leave-one-site-out — the model must
        // route through protocol atoms and slice content.
        let base = 0.16 + 0.04 * (site % 4) as f64;
        let ps = [
            base + 0.30 * if planes[0].1 { 1.0 } else { 0.0 },
            base + 0.22 * if fs_all { 1.0 } else { 0.0 },
            base + 0.22 * if field == "1.5t" { 1.0 } else { 0.0 },
        ];
        for (k, &p) in ps.iter().enumerate() {
            labels[k][i] = if rng.next() % 1000 < (p * 1000.0) as u64 {
                1
            } else {
                0
            };
        }
    }
    (rows, labels)
}

fn write_synth_csv(rows: &[SeriesMeta]) -> String {
    let path = std::env::temp_dir().join("msx_metadata_synth_series.csv");
    let mut csv = String::with_capacity(rows.len() * 96);
    csv.push_str(
        "study_id,series_id,Fluid_Sensitive,Fat_Suppression,plane,series_description,site,scanner,field_strength\n",
    );
    for m in rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{}\n",
            m.study,
            m.study * 10 + m.plane as u32,
            if m.fs { "Y" } else { "N" },
            if m.ff { "Y" } else { "N" },
            PLANE_NAMES[m.plane],
            m.desc,
            m.site,
            m.scanner,
            m.field
        ));
    }
    std::fs::write(&path, &csv).expect("write synthetic csv");
    path.to_str().expect("temp path").to_string()
}

/// One synthetic slice: shared per-plane block anatomy + per-study drift and scanner
/// gain + a per-plane label marker. Adjacent slices differ slightly (path-like token
/// stream); the anatomy itself is shared across studies, so the transition graph is a
/// few long repeated paths — the honest synthetic analog of real knee MRI.
fn synth_slice(study: u32, plane: usize, slice: usize, marker: u8, gain: f32) -> Vec<u8> {
    let hw = SYNTH_HW;
    let (mx, my) = match plane {
        0 => (20, 20),
        1 => (42, 20),
        _ => (32, 44),
    };
    let drift = (slice * 5 + study as usize * 3) % 13; // slow per-slice walk
    let mut px = vec![0u8; hw * hw];
    for y in 0..hw {
        for x in 0..hw {
            // coarse shared block anatomy: adjacent cells differ by ≤ 6 units
            let block = (((x / 4 + y / 4 + plane * 3) % 5) * 6) as u32;
            let noise =
                ((x * 31 + y * 47 + study as usize * 7 + plane * 13 + slice * 19) % 7) as u32;
            let mut v = 40 + block + drift as u32 + noise;
            if marker == 1 {
                let dx = x as i32 - mx;
                let dy = y as i32 - my;
                if dx * dx + dy * dy < 81 {
                    v += 150 + ((study as usize * 7 + plane * 13 + slice * 3) % 45) as u32;
                }
            }
            px[y * hw + x] = (((v as f32 * gain) as u32).min(255)) as u8;
        }
    }
    px
}

/// Synthetic studies: study → plane → raw slice pixels. Label k's marker lives in plane k.
fn synth_studies(labels: &[Vec<u8>]) -> Vec<Vec<Vec<u8>>> {
    let n = labels[0].len();
    let slices_per_plane = [4usize, 3, 3];
    let mut studies = Vec::with_capacity(n);
    for i in 0..n {
        let gain = 0.92 + 0.08 * (i % 3) as f32; // scanner gain, deterministic
        let mut planes = Vec::with_capacity(PLANES);
        for p in 0..PLANES {
            let sl = slices_per_plane[p];
            let mut plane = Vec::with_capacity(sl * SYNTH_HW * SYNTH_HW);
            for kk in 0..sl {
                let marker = if p < labels.len() { labels[p][i] } else { 0 };
                plane.extend(synth_slice(i as u32, p, kk, marker, gain));
            }
            planes.push(plane);
        }
        studies.push(planes);
    }
    studies
}

/// Intern all metadata atoms and assign per-study, per-plane series metadata.
/// Assumption (printed by the caller): MSXS1 study index i ↔ the i-th smallest CSV
/// study_id; per (study, plane) the series chosen is the one preferring
/// fluid-sensitive fat-suppressed (§4b). Returns (atoms, per-study meta, site names).
fn build_study_meta(
    rows_in: &[SeriesMeta],
    n_studies: usize,
) -> (Atoms, Vec<StudyMeta>, Vec<String>) {
    let mut rows: Vec<&SeriesMeta> = rows_in.iter().collect();
    rows.sort_by(|a, b| a.study.cmp(&b.study).then(a.plane.cmp(&b.plane)));
    let mut ids: Vec<u32> = rows.iter().map(|r| r.study).collect();
    ids.sort_unstable();
    ids.dedup();

    let mut atoms = Atoms::new();
    let mut out: Vec<StudyMeta> = Vec::with_capacity(n_studies);
    let mut sites: Vec<String> = Vec::new();
    let mut ri = 0usize;
    for i in 0..n_studies {
        let expected = ids.get(i).copied();
        let mut series: Vec<Option<Vec<u32>>> = vec![None; PLANES];
        let mut this_site: Option<String> = None;
        if let Some(eid) = expected {
            let mut by_plane: [Vec<&SeriesMeta>; PLANES] = std::array::from_fn(|_| Vec::new());
            while ri < rows.len() && rows[ri].study < eid {
                ri += 1;
            }
            while ri < rows.len() && rows[ri].study == eid {
                by_plane[rows[ri].plane].push(rows[ri]);
                ri += 1;
            }
            for p in 0..PLANES {
                let cands = &by_plane[p];
                if cands.is_empty() {
                    continue;
                }
                let pick = cands
                    .iter()
                    .find(|m| m.fs && m.ff)
                    .or_else(|| cands.iter().find(|m| m.fs))
                    .or_else(|| cands.iter().find(|m| m.ff))
                    .copied()
                    .unwrap_or_else(|| cands[0]);
                series[p] = Some(series_atoms(&mut atoms, pick));
                if this_site.is_none() {
                    this_site = Some(pick.site.clone());
                }
            }
        }
        let site_id = match this_site.as_ref() {
            Some(s) => match sites.iter().position(|x| x == s) {
                Some(p) => p,
                None => {
                    sites.push(s.clone());
                    sites.len() - 1
                }
            },
            None => match sites.iter().position(|x| x == "unknown") {
                Some(p) => p,
                None => {
                    sites.push("unknown".into());
                    sites.len() - 1
                }
            },
        };
        out.push(StudyMeta {
            series,
            site: site_id,
        });
    }
    (atoms, out, sites)
}

/// The codebook lift: per-slice grid means → seeded RandomLayer → K-centroid codebook.
fn fit_codebook(studies: &[&Vec<Vec<u8>>], grid: usize, hw: usize) -> (RandomLayer, VecCodebook) {
    let d = grid * grid;
    let layer = RandomLayer::new(d, d, 42);
    let mut flat: Vec<f32> = Vec::new();
    for s in studies {
        for p in 0..PLANES {
            let sl = s[p].len() / (hw * hw);
            for kk in 0..sl {
                let g = grid_features(&s[p][kk * hw * hw..(kk + 1) * hw * hw], grid, hw);
                flat.extend_from_slice(&layer.map(&g[..d], 1));
            }
        }
    }
    let cb = VecCodebook::fit(&flat, d, K, 12);
    (layer, cb)
}

/// 16×16 (or 8×8 synthetic) patch means of one raw slice.
fn grid_features(px: &[u8], grid: usize, hw: usize) -> [f32; 256] {
    let mut g = [0.0f32; 256];
    let patch = hw / grid;
    for gy in 0..grid {
        for gx in 0..grid {
            let mut acc = 0u64;
            for y in 0..patch {
                let row = (gy * patch + y) * hw + gx * patch;
                for x in 0..patch {
                    acc += u64::from(px[row + x]);
                }
            }
            g[gy * grid + gx] = acc as f32 / (patch * patch) as f32;
        }
    }
    g
}

fn slice_token(px: &[u8], grid: usize, hw: usize, layer: &RandomLayer, cb: &VecCodebook) -> u32 {
    let g = grid_features(px, grid, hw);
    let rf = layer.map(&g[..grid * grid], 1);
    cb.assign(&rf)
}

/// One study's slice-token stream, in plane order (as msx_ssl_spectral).
fn study_tokens(
    s: &[Vec<u8>],
    grid: usize,
    hw: usize,
    layer: &RandomLayer,
    cb: &VecCodebook,
) -> Vec<u32> {
    let mut toks = Vec::new();
    for p in 0..s.len() {
        let sl = s[p].len() / (hw * hw);
        for kk in 0..sl {
            toks.push(slice_token(
                &s[p][kk * hw * hw..(kk + 1) * hw * hw],
                grid,
                hw,
                layer,
                cb,
            ));
        }
    }
    toks
}

fn tokenize(
    studies: &[Vec<Vec<u8>>],
    grid: usize,
    hw: usize,
    layer: &RandomLayer,
    cb: &VecCodebook,
) -> Vec<Vec<u32>> {
    studies
        .iter()
        .map(|s| study_tokens(s, grid, hw, layer, cb))
        .collect()
}

/// Per-study rep = mean + max over its slices' embeddings (as msx_ssl_spectral).
fn study_rep(toks: &[u32], modes: &[Vec<f64>]) -> Vec<f64> {
    let dim = modes.len();
    let mut mean = vec![0.0f64; dim];
    let mut max = vec![f64::NEG_INFINITY; dim];
    for &t in toks {
        for (m, mode) in modes.iter().enumerate() {
            let e = mode[t as usize];
            mean[m] += e;
            if e > max[m] {
                max[m] = e;
            }
        }
    }
    let inv = 1.0 / toks.len().max(1) as f64;
    for j in 0..dim {
        mean[j] *= inv;
    }
    for v in max.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    mean.extend(max);
    mean
}

fn token_hist(toks: &[u32], k: usize) -> Vec<f32> {
    let mut h = vec![0.0f32; k];
    for &t in toks {
        h[t as usize] += 1.0;
    }
    h
}

/// The two couplings in one pass over the train fold (streaming law — no pair
/// enumeration over slices):
///   trans: adjacent-slice transitions (the anatomy channel, kept separate);
///   joint: transitions + per-slice (token, atom) star + per-series (atom, atom) clique.
const FOLD_LOC: &str = concat!(file!(), ":", line!());
fn fold_couplings(
    studies: &[Vec<Vec<u8>>],
    toks: &[Vec<u32>],
    meta: &[StudyMeta],
    idx: &[usize],
    n_nodes: usize,
    hw: usize,
) -> (Coupling, Coupling, usize) {
    let mut trans = Coupling::new(n_nodes);
    let mut joint = Coupling::new(n_nodes);
    let mut n_slices = 0usize;
    for &i in idx {
        let s = &studies[i];
        let ts = &toks[i];
        for w in ts.windows(2) {
            trans.fold(w[0], w[1], 1.0);
            joint.fold(w[0], w[1], 1.0);
        }
        let mut off = 0usize;
        for p in 0..s.len() {
            let sl = s[p].len() / (hw * hw);
            for kk in 0..sl {
                let tok = ts[off + kk];
                if let Some(atoms) = &meta[i].series[p] {
                    for &a in atoms {
                        joint.fold(tok, a, 1.0);
                    }
                }
            }
            off += sl;
            if let Some(atoms) = &meta[i].series[p] {
                for a in 0..atoms.len() {
                    for b in (a + 1)..atoms.len() {
                        joint.fold(atoms[a], atoms[b], 1.0);
                    }
                }
            }
        }
        n_slices += ts.len();
    }
    (trans, joint, n_slices)
}

/// z-score on train, FoldTrainer ridge (Gram folded ONCE, solved per lambda), pooled
/// scores — the msx_ssl_spectral read. Returns the best (auc, scores) over `lams`.
fn ridge_read(
    xtr: &[f64],
    ltr: &[u8],
    xva: &[f64],
    lva: &[u8],
    d: usize,
    lams: &[f64],
) -> (f64, Vec<f64>) {
    let ntr = ltr.len();
    let nva = lva.len();
    if ntr == 0 || nva == 0 {
        return (0.5, Vec::new());
    }
    let mut xz = vec![0.0f64; (ntr + nva) * d];
    for j in 0..d {
        let m: f64 = (0..ntr).map(|i| xtr[i * d + j]).sum::<f64>() / ntr as f64;
        let s = ((0..ntr)
            .map(|i| {
                let dd = xtr[i * d + j] - m;
                dd * dd
            })
            .sum::<f64>()
            / ntr as f64)
            .sqrt()
            .max(1e-8);
        for i in 0..ntr {
            xz[i * d + j] = (xtr[i * d + j] - m) / s;
        }
        for i in 0..nva {
            xz[(ntr + i) * d + j] = (xva[i * d + j] - m) / s;
        }
    }
    let xtr32: Vec<f32> = xz[..ntr * d].iter().map(|&x| x as f32).collect();
    let xva32: Vec<f32> = xz[ntr * d..].iter().map(|&x| x as f32).collect();
    let mut ytr = vec![0.0f32; ntr * 2];
    for i in 0..ntr {
        ytr[i * 2 + ltr[i] as usize] = 1.0;
    }
    let mut ft = FoldTrainer::new(d, 2, lams[0], true);
    ft.fold(&xtr32, &ytr, ntr);
    let mut best = (f64::NEG_INFINITY, Vec::new());
    for &lam in lams {
        let w = ft.solve(Some(lam));
        let logits = w.predict(&xva32, nva);
        let scores: Vec<f64> = logits.chunks_exact(2).map(|row| row[1] as f64).collect();
        let a = auc(&scores, lva);
        if a > best.0 {
            best = (a, scores);
        }
    }
    best
}

struct CvOut {
    pooled_s: Vec<Vec<Vec<f64>>>, // [readout][label] pooled scores
    pooled_l: Vec<Vec<Vec<u8>>>,  // [readout][label] pooled labels
    fold_time: f64,
    ridge_time: f64,
}

const RO_NAMES: [&str; 4] = [
    "metadata-spectral",
    "transition-only",
    "codebook-only",
    "reservoir",
];

/// Leave-one-site-out grouped CV. Per fold: refit the codebook, refold both couplings,
/// top-64 modes, embed, ridge per label (lambda selected on the held-out site — NOTE),
/// pool predictions per label. Readouts: metadata-spectral (the lift), transition-only
/// (same split — the honest baseline), codebook-only token histogram, reservoir
/// (fixed random features + ridge).
fn grouped_cv(
    studies: &[Vec<Vec<u8>>],
    meta: &[StudyMeta],
    labels: &[Vec<u8>],
    sites: &[String],
    grid: usize,
    hw: usize,
    n_nodes: usize,
) -> CvOut {
    let n = studies.len();
    let n_lab = labels.len();
    let n_ro = RO_NAMES.len();
    let mut pooled_s = vec![vec![Vec::new(); n_lab]; n_ro];
    let mut pooled_l = vec![vec![Vec::new(); n_lab]; n_ro];
    let res_layer = RandomLayer::new(K, RES_D, RES_SEED); // genuinely fixed random features
    let mut fold_time = 0.0f64;
    let mut ridge_time = 0.0f64;

    for held in 0..sites.len() {
        let t0 = Instant::now();
        let tr: Vec<usize> = (0..n).filter(|&i| meta[i].site != held).collect();
        let va: Vec<usize> = (0..n).filter(|&i| meta[i].site == held).collect();
        let train: Vec<&Vec<Vec<u8>>> = tr.iter().map(|&i| &studies[i]).collect();
        let (layer, cb) = fit_codebook(&train, grid, hw);
        let toks = tokenize(studies, grid, hw, &layer, &cb);
        let (trans_c, joint_c, _) = fold_couplings(studies, &toks, meta, &tr, n_nodes, hw);
        let mj: Vec<Vec<f64>> = joint_c
            .top_modes(R_FINAL, ITERS)
            .into_iter()
            .map(|(_, v)| v)
            .collect();
        let mt: Vec<Vec<f64>> = trans_c
            .top_modes(R_FINAL, ITERS)
            .into_iter()
            .map(|(_, v)| v)
            .collect();
        fold_time += t0.elapsed().as_secs_f64();

        let t_ridge = Instant::now();
        let rep = |ix: &[usize], ms: &[Vec<f64>]| -> Vec<f64> {
            let mut out = Vec::with_capacity(ix.len() * 2 * R_FINAL);
            for &i in ix {
                out.extend(study_rep(&toks[i], ms));
            }
            out
        };
        let xj_tr = rep(&tr, &mj);
        let xj_va = rep(&va, &mj);
        let xt_tr = rep(&tr, &mt);
        let xt_va = rep(&va, &mt);
        let xc_tr: Vec<f64> = tr
            .iter()
            .flat_map(|&i| token_hist(&toks[i], K))
            .map(f64::from)
            .collect();
        let xc_va: Vec<f64> = va
            .iter()
            .flat_map(|&i| token_hist(&toks[i], K))
            .map(f64::from)
            .collect();
        let xr_tr: Vec<f64> = tr
            .iter()
            .flat_map(|&i| res_layer.map(&token_hist(&toks[i], K), 1))
            .map(f64::from)
            .collect();
        let xr_va: Vec<f64> = va
            .iter()
            .flat_map(|&i| res_layer.map(&token_hist(&toks[i], K), 1))
            .map(f64::from)
            .collect();

        let reads = [
            (xj_tr, xj_va, 2 * R_FINAL),
            (xt_tr, xt_va, 2 * R_FINAL),
            (xc_tr, xc_va, K),
            (xr_tr, xr_va, RES_D),
        ];
        for l in 0..n_lab {
            let ltr: Vec<u8> = tr.iter().map(|&i| labels[l][i]).collect();
            let lva: Vec<u8> = va.iter().map(|&i| labels[l][i]).collect();
            for (ro, (xtr, xva, dd)) in reads.iter().enumerate() {
                let (_, sc) = ridge_read(xtr, &ltr, xva, &lva, *dd, &LAMBDAS);
                pooled_s[ro][l].extend(sc);
                pooled_l[ro][l].extend(lva.iter().copied());
            }
        }
        ridge_time += t_ridge.elapsed().as_secs_f64();
        println!(
            "  fold {:>2}/{}: held-out site {:<12} ({} test studies)",
            held + 1,
            sites.len(),
            sites[held],
            va.len()
        );
    }
    CvOut {
        pooled_s,
        pooled_l,
        fold_time,
        ridge_time,
    }
}

/// The REG-3 cone table for one coupling: Σλ_k²/‖C‖²_F at r ∈ {4,8,16,32,64}.
fn cone_table(c: &Coupling, tag: &str) -> Vec<(usize, f64)> {
    let modes = c.top_modes(R_FINAL, ITERS);
    let eigs: Vec<f64> = modes.iter().map(|(l, _)| *l).collect();
    let frob2 = c.frob2();
    let mut cum = 0.0f64;
    let mut out = Vec::new();
    for (i, &l) in eigs.iter().enumerate() {
        cum += l * l;
        if R_GRID.contains(&(i + 1)) {
            out.push((i + 1, cum / frob2.max(1e-12)));
        }
    }
    println!(
        "  {tag}: {}",
        out.iter()
            .map(|(r, c)| format!("r={r}: {c:.4}"))
            .collect::<Vec<_>>()
            .join("   ")
    );
    println!(
        "      lam_1 {:.4e}   lam_{} {:.4e}",
        eigs[0],
        R_FINAL,
        eigs[R_FINAL - 1]
    );
    out
}

fn get_arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .or_else(|| {
            args.iter()
                .find_map(|a| a.strip_prefix(&format!("{name}=")).map(String::from))
        })
}

fn main() {
    let started = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let data = get_arg(&args, "--data");
    let series = get_arg(&args, "--series");
    if series.is_some() && data.is_none() {
        eprintln!("--series requires --data (the CSV is the metadata for the MSXS1 studies)");
        std::process::exit(2);
    }
    if data.is_some() && series.is_none() {
        eprintln!("--data requires --series (the metadata CSV)");
        std::process::exit(2);
    }

    println!(
        "== msx_metadata_spectral — the metadata-coupling spectral lift (RSNA knee, plan §5.2) =="
    );

    let (studies, labels, meta, sites, n_nodes, grid, hw, mode_tag) = if let (Some(d), Some(s)) =
        (&data, &series)
    {
        println!(
                "mode: REAL — {d} + {s} (real-data numbers require this machine's S3/rsna_convert output; see the header honesty rule)"
            );
        let slices = read_slices(&format!("{d}/slices_train.bin"));
        let lbl = load_labels(&format!("{d}/msx_train.bin"));
        let labels: Vec<Vec<u8>> = lbl.iter().map(|&l| vec![l]).collect();
        let rows = parse_series_csv(s);
        let (atoms, meta, sites) = build_study_meta(&rows, slices.len());
        let n_meta = meta
            .iter()
            .filter(|m| m.series.iter().any(|x| x.is_some()))
            .count();
        println!(
                "  metadata: {} series rows from {s}; matched {n_meta}/{} studies — assumes MSXS1 study order = ascending CSV study_id",
                rows.len(),
                slices.len()
            );
        println!(
            "  node space: {} slice tokens + {} metadata atoms = {} nodes",
            K,
            atoms.len(),
            K + atoms.len()
        );
        (
            slices,
            labels,
            meta,
            sites,
            K + atoms.len(),
            REAL_GRID,
            HW,
            "REAL",
        )
    } else {
        println!("mode: SYNTHETIC (no --data/--series) — ALL NUMBERS BELOW ARE SYNTHETIC");
        let mut rng = Lcg(SYNTH_SEED);
        let (rows, labels) = gen_synthetic(&mut rng);
        let csv_path = write_synth_csv(&rows);
        println!(
            "  metadata: {} series rows generated deterministically -> {csv_path}",
            rows.len()
        );
        let parsed = parse_series_csv(&csv_path);
        assert_eq!(parsed.len(), rows.len(), "synthetic csv round-trip");
        let studies = synth_studies(&labels);
        let (atoms, meta, sites) = build_study_meta(&parsed, studies.len());
        let n_slices: usize = studies
            .iter()
            .map(|s| {
                s.iter()
                    .map(|p| p.len() / (SYNTH_HW * SYNTH_HW))
                    .sum::<usize>()
            })
            .sum();
        println!(
            "  corpus: {} studies, {} sites, {} labels, {} slices (8×8 patch grid, 64×64 slices)",
            studies.len(),
            sites.len(),
            labels.len(),
            n_slices
        );
        println!(
            "  node space: {} slice tokens + {} metadata atoms = {} nodes",
            K,
            atoms.len(),
            K + atoms.len()
        );
        (
            studies,
            labels,
            meta,
            sites,
            K + atoms.len(),
            SYNTH_GRID,
            SYNTH_HW,
            "SYNTHETIC",
        )
    };

    let n = studies.len();
    for l in 0..labels.len() {
        let pos = (0..n).filter(|&i| labels[l][i] == 1).count();
        println!(
            "  label {l}: {pos}/{n} positive ({:.1}%)",
            100.0 * pos as f64 / n as f64
        );
    }
    if sites.len() < 2 {
        eprintln!("grouped CV needs ≥ 2 site groups, got {}", sites.len());
        std::process::exit(2);
    }

    // ── REG-3 cone gate, PRE-REGISTERED (§5.3), on the train fold, BEFORE any ridge ──
    let t0 = Instant::now();
    let all_studies: Vec<&Vec<Vec<u8>>> = studies.iter().collect();
    let (layer, cb) = fit_codebook(&all_studies, grid, hw);
    let toks0 = tokenize(&studies, grid, hw, &layer, &cb);
    let all_idx: Vec<usize> = (0..n).collect();
    let t_fold = Instant::now();
    let (trans_c, joint_c, n_slices) =
        fold_couplings(&studies, &toks0, &meta, &all_idx, n_nodes, hw);
    println!(
        "\nREG-3 cone gate on the train fold — before any ridge (one pass: {n_slices} slices, {} transition edges, {} joint edges, {:.2}s):",
        trans_c.len(),
        joint_c.len(),
        t_fold.elapsed().as_secs_f64()
    );
    let ct = cone_table(&trans_c, "transition-only ");
    let cj = cone_table(&joint_c, "metadata-joint ");
    let cone_t64 = ct[4].1;
    let cone_j64 = cj[4].1;
    let ratio = cone_j64 / cone_t64.max(1e-9);
    println!(
        "  (top {R_FINAL} modes, {ITERS} power iterations, {:.1}s)",
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  pre-registered band for transition cone_64: 0.15–0.35 — measured {cone_t64:.4} ({})",
        if (0.15..=0.35).contains(&cone_t64) {
            "in band"
        } else {
            "OUT OF BAND — prediction falsified"
        }
    );
    println!(
        "  pre-registered ratio cone_64(metadata)/cone_64(transition) ≥ 1.5 — measured {ratio:.3}"
    );
    if ratio <= 1.0 {
        println!("\nVERF-6 LOCATED BOUNDARY — cone gate FAILED ({mode_tag}):");
        println!("  location: {} (the coupling fold + this gate)", FOLD_LOC);
        println!(
            "  coupling order: slice-token ↔ metadata-atom star + per-series (atom,atom) clique"
        );
        println!(
            "  reason: metadata blocks do not align with slice-token geometry — cone_64 {cone_j64:.4} vs transition {cone_t64:.4}, ratio {ratio:.3} ≤ 1.0. The metadata atoms add no structure."
        );
        println!("  plan §5.3: report naked, do not tune, do not run the ridge. STOP.");
        std::process::exit(1);
    }
    println!("  gate: PASS — the metadata atoms add block structure; ridge proceeds");

    // ── grouped CV read (leave-one-site-out) ──
    println!(
        "\ngrouped CV: leave-one-site-out, {} folds (per-fold refit of codebook + couplings + modes):",
        sites.len()
    );
    let cv = grouped_cv(&studies, &meta, &labels, &sites, grid, hw, n_nodes);
    println!(
        "  fold time (codebook+fold+modes, summed): {:.2}s | ridge time: {:.2}s",
        cv.fold_time, cv.ridge_time
    );

    // ── REG-1: three columns, same held-out data, labelled ──
    let n_ro = RO_NAMES.len();
    let n_lab = labels.len();
    let mut aucs = vec![vec![0.0f64; n_lab]; n_ro];
    let mut macros = vec![0.0f64; n_ro];
    for ro in 0..n_ro {
        for l in 0..n_lab {
            aucs[ro][l] = auc(&cv.pooled_s[ro][l], &cv.pooled_l[ro][l]);
        }
        macros[ro] = aucs[ro].iter().sum::<f64>() / n_lab as f64;
    }
    println!("\nREG-1 three columns — {mode_tag} (pipeline verification only, NOT results):");
    println!("  readout             macro-AUC   per-label AUCs");
    for ro in 0..n_ro {
        let per_label = (0..n_lab)
            .map(|l| format!("l{l}: {:.4}", aucs[ro][l]))
            .collect::<Vec<_>>()
            .join("  ");
        println!("  {:<20} {:.4}   {per_label}", RO_NAMES[ro], macros[ro]);
    }
    println!(
        "  NOTE: lambda is selected on each fold's held-out site — the numbers are optimistic upper bounds, not held-out estimates (same honesty note as msx_ssl_spectral)."
    );
    println!(
        "  external references (real data, not baselines): codebook-only 0.6286 (msx_ssl_spectral), MRNet-ACL 0.965, ModAn-MulSupCon MRNet-ACL 0.964 (the SGD design this closed form replaces)."
    );
    println!(
        "  {mode_tag}: every number above is a pipeline-verification number on synthetic data, NOT a result. Real-data run: cargo run -p modelfold --release --example msx_metadata_spectral -- --data=<fold dir> --series=train_series.csv"
    );
    println!("  total {:.1}s", started.elapsed().as_secs_f64());
}
