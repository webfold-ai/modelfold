//! End-to-end land-cover probe: do MAE-pretrained ViT features beat raw-pixel statistics and an
//! untrained ViT on per-patch land-cover labels?
//!
//! Data
//! - Sentinel-2 L2A (Earth Search v1, 10 m UTM COGs): blue, green, red, nir (plus SCL for QC).
//!   Train scene: S2B_55GCP_20240615 (west Tasmania). Test scene: S2A_55GEP_20240707 (east
//!   Tasmania, about 200 km away, no overlap).
//! - ESA WorldCover 2021 v200 (EPSG:4326, 1/12000 deg), resampled onto the 10 m S2 grid by
//!   inverse-projecting each pixel centre (WGS84 UTM) to lon/lat and taking the nearest WorldCover
//!   pixel.
//!
//! Usage
//!   cargo run --release --example eo_probe -- --data-only          (data + labels only)
//!   cargo run --release --example eo_probe -- [--mae-secs 900]     (full run)
//!
//! Outputs (in results/): results.json, summary.md, mae_checkpoint.bin.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::time::Instant;

use eofold::io::cog::{self, PixelWindow, RangeReader};
use eofold::io::stac::{Item, StacSearch};
use eofold::probe::{Head, RidgeProbe};
use eofold::vit::{normalise_chip, Vit, VitConfig};
use serde_json::{json, Value};
use tiff::decoder::{Decoder, DecodingResult};
use tiff::tags::Tag;

type Res<T> = Result<T, Box<dyn Error>>;

const STAC_API: &str = "https://earth-search.aws.element84.com/v1";
const S2_COLLECTION: &str = "sentinel-2-l2a";
const WC_BASE: &str = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/";
const WC_RES: f64 = 12000.0; // WorldCover pixels per degree
const WC_TILE_PX: i64 = 36000; // 3 degrees at WC_RES
const BANDS: usize = 4;
const BAND_KEYS: [&str; 4] = ["blue", "green", "red", "nir"];
const CHIP: usize = 128; // pixels at 10 m
const PATCH: usize = 16;
const PPS: usize = CHIP / PATCH; // patches per side
const NPATCH: usize = PPS * PPS;
const MIN_SHARE: f64 = 0.6;
const MIN_TRAIN_PATCHES: usize = 50;
const SCL_BAD: [u8; 6] = [0, 1, 3, 8, 9, 10]; // no-data, defective, shadow, cloud x2, cirrus
const MAX_BAD_FRAC: f64 = 0.02;
const LAMBDAS: [f64; 3] = [0.1, 1.0, 10.0];
const FIT_COL_MAX: usize = 12; // lambda selection: train chips with col < 12 fit the probe
const VAL_COL_MIN: usize = 13; // ... and cols >= 13 are the held-out block (col 12 is a buffer)
const MAE_BATCH: usize = 8;
const MAE_MASK: f32 = 0.75;
const MAE_LR: f32 = 1e-3;
const MAE_LOG_EVERY: u64 = 1000;
const VIT_SEED: u64 = 1;

/// The 12 Sentinel-2 L2A bands in OlmoEarth's band order: (band, Earth Search asset key, resolution
/// factor relative to 10 m).
const S2_12: [(&str, &str, usize); 12] = [
    ("B02", "blue", 1),
    ("B03", "green", 1),
    ("B04", "red", 1),
    ("B08", "nir", 1),
    ("B05", "rededge1", 2),
    ("B06", "rededge2", 2),
    ("B07", "rededge3", 2),
    ("B8A", "nir08", 2),
    ("B11", "swir16", 2),
    ("B12", "swir22", 2),
    ("B01", "coastal", 6),
    ("B09", "nir09", 6),
];

/// All 12 S2 L2A bands for `win` (10 m pixel coordinates), in OlmoEarth's band order, resampled to
/// the 10 m grid. Each band is read on its own grid; a 10 m pixel (X, Y) takes the asset pixel
/// (X / f, Y / f), i.e. nearest neighbour. Output is [band][row][col], row-major.
fn read_s2_12(item: &Item, win: PixelWindow) -> Res<Vec<f32>> {
    let (h, w) = (win.h as usize, win.w as usize);
    let mut out = vec![0f32; S2_12.len() * h * w];
    for (b, &(_, key, f)) in S2_12.iter().enumerate() {
        let href = asset(item, key)?;
        let f32f = f as u32;
        let (x0, y0) = (win.x0 / f32f, win.y0 / f32f);
        let x1 = (win.x0 + win.w).div_ceil(f32f);
        let y1 = (win.y0 + win.h).div_ceil(f32f);
        let src = cog::read_window(
            &href,
            PixelWindow {
                x0,
                y0,
                w: x1 - x0,
                h: y1 - y0,
            },
            &[0],
        )?;
        if src.h != (y1 - y0) as usize || src.w != (x1 - x0) as usize {
            return Err(format!("{key}: window is clipped by the raster edge").into());
        }
        for i in 0..h {
            let sy = (win.y0 as usize + i) / f - y0 as usize;
            for j in 0..w {
                let sx = (win.x0 as usize + j) / f - x0 as usize;
                out[(b * h + i) * w + j] = src.data[sy * src.w + sx];
            }
        }
        eprintln!("[s2-12] {} ({key}) read at factor {f}", S2_12[b].0);
    }
    Ok(out)
}

fn read_f32(path: &std::path::Path) -> Res<Vec<f32>> {
    let b = fs::read(path)?;
    if b.len() % 4 != 0 {
        return Err(format!("{} is not a whole number of f32 values", path.display()).into());
    }
    Ok(b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

struct SplitSpec {
    name: &'static str,
    item_id: &'static str,
    /// STAC search window: the scene's acquisition day, so the 100-item limit is not exhausted.
    search_datetime: &'static str,
    search_bbox: [f64; 4],
    /// Top-left of the chip grid in S2 pixel coordinates (even, so SCL aligns at 20 m).
    x0: u32,
    y0: u32,
    cols: usize,
    rows: usize,
}

const TRAIN: SplitSpec = SplitSpec {
    name: "train",
    item_id: "S2B_55GCP_20240615_0_L2A",
    search_datetime: "2024-06-15T00:00:00Z/2024-06-15T23:59:59Z",
    search_bbox: [144.6, -42.5, 145.9, -41.55],
    x0: 4480,
    y0: 4480,
    cols: 16,
    rows: 16,
};

const TEST: SplitSpec = SplitSpec {
    name: "test",
    item_id: "S2A_55GEP_20240707_0_L2A",
    search_datetime: "2024-07-07T00:00:00Z/2024-07-07T23:59:59Z",
    search_bbox: [147.05, -42.5, 148.3, -41.6],
    x0: 4480,
    y0: 4480,
    cols: 10,
    rows: 10,
};

fn vit_cfg() -> VitConfig {
    VitConfig {
        bands: 4,
        img: 128,
        patch: 16,
        dim: 64,
        depth: 2,
        heads: 4,
        mlp_dim: 128,
        decoder_dim: 32,
        decoder_depth: 1,
    }
}

fn class_name(code: u8) -> &'static str {
    match code {
        10 => "Tree cover",
        20 => "Shrubland",
        30 => "Grassland",
        40 => "Cropland",
        50 => "Built-up",
        60 => "Bare / sparse",
        70 => "Snow and ice",
        80 => "Permanent water",
        90 => "Herbaceous wetland",
        95 => "Mangroves",
        100 => "Moss and lichen",
        _ => "other",
    }
}

fn asset(item: &Item, key: &str) -> Res<String> {
    item.assets
        .get(key)
        .cloned()
        .ok_or_else(|| format!("item {} has no asset {key}", item.id).into())
}

fn find_item(spec: &SplitSpec) -> Res<Item> {
    let search = StacSearch {
        api: STAC_API.to_string(),
        collections: vec![S2_COLLECTION.to_string()],
        bbox: spec.search_bbox,
        datetime: spec.search_datetime.to_string(),
        limit: 100,
    };
    let items = search.search()?;
    let n = items.len();
    let item = items
        .into_iter()
        .find(|i| i.id == spec.item_id)
        .ok_or_else(|| format!("{} not in the {n} search results", spec.item_id))?;
    eprintln!(
        "[stac] {} split: {} (datetime {}, cloud {:?}) found among {n} results",
        spec.name, item.id, item.datetime, item.cloud_cover
    );
    Ok(item)
}

// ---------------------------------------------------------------------------------------------
// WGS84 UTM inverse. cog::lonlat_to_utm is the forward map; invert it by Newton iteration.
// ---------------------------------------------------------------------------------------------

fn utm_to_lonlat(epsg: u32, e: f64, n: f64) -> (f64, f64) {
    let zone = (epsg % 100) as f64;
    let lon0 = zone * 6.0 - 183.0;
    let mut lon = lon0 + (e - 500_000.0) / (111_320.0 * 42.5f64.to_radians().cos());
    let mut lat = -42.0;
    for _ in 0..30 {
        let (x, y) = cog::lonlat_to_utm(epsg, lon, lat);
        let (fx, fy) = (x - e, y - n);
        if fx.abs() < 1e-6 && fy.abs() < 1e-6 {
            break;
        }
        let h = 1e-7;
        let (x1, y1) = cog::lonlat_to_utm(epsg, lon + h, lat);
        let (x2, y2) = cog::lonlat_to_utm(epsg, lon, lat + h);
        let (a, b) = ((x1 - x) / h, (x2 - x) / h); // dx/dlon, dx/dlat
        let (c, d) = ((y1 - y) / h, (y2 - y) / h); // dy/dlon, dy/dlat
        let det = a * d - b * c;
        lon += (-fx * d + fy * b) / det;
        lat += (fx * c - fy * a) / det;
    }
    (lon, lat)
}

// ---------------------------------------------------------------------------------------------
// WorldCover tile reader. The v200 tiles are 8-bit palette TIFFs (PhotometricInterpretation 3).
// tiff 0.9.1 rejects every palette image in colortype(), which both Decoder::read_chunk and
// cog::read_window go through, so cog::read_window cannot read them. The stored values are the
// class codes themselves. This reader rewrites the first IFD's PhotometricInterpretation from
// Palette (3) to BlackIsZero (1) as bytes stream past, then decodes the 8-bit indices as gray.
// The ColorMap is not used. Nothing in src/ is changed.
// ---------------------------------------------------------------------------------------------

struct PatchedReader {
    inner: RangeReader,
    pos: u64,
    patches: Vec<(u64, u8)>,
}

impl Read for PatchedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let start = self.pos;
        let n = self.inner.read(buf)?;
        for &(p, v) in &self.patches {
            if p >= start && p < start + n as u64 {
                buf[(p - start) as usize] = v;
            }
        }
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for PatchedReader {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.pos = self.inner.seek(from)?;
        Ok(self.pos)
    }
}

fn uint_le_be(b: &[u8], le: bool) -> u64 {
    if le {
        b.iter().rev().fold(0u64, |v, &x| (v << 8) | x as u64)
    } else {
        b.iter().fold(0u64, |v, &x| (v << 8) | x as u64)
    }
}

fn read_at(r: &mut PatchedReader, pos: u64, len: usize) -> Res<Vec<u8>> {
    r.seek(SeekFrom::Start(pos))?;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

/// Find the PhotometricInterpretation value in the first IFD (classic or BigTIFF) and return the
/// byte patch that turns Palette (3) into BlackIsZero (1).
fn photometric_patch(r: &mut PatchedReader) -> Res<Vec<(u64, u8)>> {
    let head = read_at(r, 0, 16)?;
    let le = match &head[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Err("WorldCover tile is not a TIFF".into()),
    };
    let (ifd, big) = match uint_le_be(&head[2..4], le) {
        42 => (uint_le_be(&head[4..8], le), false),
        43 => (uint_le_be(&head[8..16], le), true),
        m => return Err(format!("unknown TIFF magic {m}").into()),
    };
    let (count_len, entry_len, val_off) = if big { (8, 20, 12) } else { (2, 12, 8) };
    let count = uint_le_be(&read_at(r, ifd, count_len)?, le);
    let entries = read_at(r, ifd + count_len as u64, count as usize * entry_len)?;
    for (idx, e) in entries.chunks(entry_len).enumerate() {
        if uint_le_be(&e[0..2], le) != 262 {
            continue;
        }
        if uint_le_be(&e[2..4], le) != 3 {
            return Err("PhotometricInterpretation is not a SHORT".into());
        }
        let at = ifd + count_len as u64 + idx as u64 * entry_len as u64 + val_off as u64;
        let current = uint_le_be(&read_at(r, at, 2)?, le);
        if current != 3 {
            return Err(
                format!("PhotometricInterpretation is {current}, expected Palette (3)").into(),
            );
        }
        let new = if le { [1u8, 0u8] } else { [0u8, 1u8] };
        return Ok(vec![(at, new[0]), (at + 1, new[1])]);
    }
    Err("no PhotometricInterpretation tag in the first IFD".into())
}

/// Read `win` of one WorldCover tile as u8 class codes (row-major). Checks that the tile's
/// top-left corner is (tile_lon, tile_lat_top) at 1/12000 deg.
fn wc_read_window(url: &str, win: PixelWindow, tile_lon: f64, tile_lat_top: f64) -> Res<Vec<u8>> {
    let mut r = PatchedReader {
        inner: RangeReader::new(url)?,
        pos: 0,
        patches: Vec::new(),
    };
    r.patches = photometric_patch(&mut r)?;
    r.seek(SeekFrom::Start(0))?;
    let mut dec = Decoder::new(&mut r)?;
    let (width, height) = dec.dimensions()?;
    let (width, height) = (width as usize, height as usize);
    let scale = dec.get_tag_f64_vec(Tag::ModelPixelScaleTag)?;
    let tie = dec.get_tag_f64_vec(Tag::ModelTiepointTag)?;
    let ox = tie[3] - tie[0] * scale[0];
    let oy = tie[4] + tie[1] * scale[1];
    if (scale[0] - 1.0 / WC_RES).abs() > 1e-12
        || (scale[1] - 1.0 / WC_RES).abs() > 1e-12
        || (ox - tile_lon).abs() > 1e-6
        || (oy - tile_lat_top).abs() > 1e-6
    {
        return Err(format!(
            "WorldCover georef mismatch for {url}: origin ({ox}, {oy}), pixel {}",
            scale[0]
        )
        .into());
    }
    let spp = dec
        .find_tag_unsigned::<u16>(Tag::SamplesPerPixel)?
        .unwrap_or(1);
    if spp != 1 {
        return Err(format!("WorldCover tile has {spp} samples per pixel").into());
    }
    let (x0, y0) = (win.x0 as usize, win.y0 as usize);
    let (w, h) = (win.w as usize, win.h as usize);
    if x0 + w > width || y0 + h > height {
        return Err("WorldCover window outside the tile".into());
    }
    let (cw, ch) = dec.chunk_dimensions();
    let (cw, ch) = (cw as usize, ch as usize);
    let across = width.div_ceil(cw);
    let mut out = vec![0u8; w * h];
    for tr in (y0 / ch)..=((y0 + h - 1) / ch) {
        for tc in (x0 / cw)..=((x0 + w - 1) / cw) {
            let idx = (tr * across + tc) as u32;
            let (dw, dh) = dec.chunk_data_dimensions(idx);
            let (dw, dh) = (dw as usize, dh as usize);
            let data = match dec.read_chunk(idx)? {
                DecodingResult::U8(v) => v,
                _ => return Err("WorldCover chunk did not decode as u8".into()),
            };
            let (cx, cy) = (tc * cw, tr * ch);
            let xa = cx.max(x0);
            let xb = (cx + dw).min(x0 + w);
            let ya = cy.max(y0);
            let yb = (cy + dh).min(y0 + h);
            for y in ya..yb {
                for x in xa..xb {
                    out[(y - y0) * w + (x - x0)] = data[(y - cy) * dw + (x - cx)];
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// WorldCover canvas: a stitched u8 raster on the global 1/12000 deg grid covering one region.
// ---------------------------------------------------------------------------------------------

struct Canvas {
    gc0: i64,
    gr0: i64,
    w: i64,
    h: i64,
    px: Vec<u8>,
}

impl Canvas {
    fn get(&self, gc: i64, gr: i64) -> Option<u8> {
        let (j, i) = (gc - self.gc0, gr - self.gr0);
        if j < 0 || i < 0 || j >= self.w || i >= self.h {
            None
        } else {
            Some(self.px[(i * self.w + j) as usize])
        }
    }
}

fn wc_tile_name(tlat: i64, tlon: i64) -> String {
    let ns = if tlat < 0 { 'S' } else { 'N' };
    let ew = if tlon < 0 { 'W' } else { 'E' };
    format!("{ns}{:02}{ew}{:03}", tlat.abs(), tlon.abs())
}

/// Read every WorldCover tile that the region touches, stitching the windows into one canvas.
fn wc_canvas(epsg: u32, ox: f64, oy: f64, w: usize, h: usize) -> Res<Canvas> {
    let (mut min_lon, mut max_lon) = (f64::MAX, f64::MIN);
    let (mut min_lat, mut max_lat) = (f64::MAX, f64::MIN);
    for fi in 0..=4 {
        for fj in 0..=4 {
            let e = ox + (fj as f64 / 4.0) * w as f64 * 10.0;
            let n = oy - (fi as f64 / 4.0) * h as f64 * 10.0;
            let (lon, lat) = utm_to_lonlat(epsg, e, n);
            min_lon = min_lon.min(lon);
            max_lon = max_lon.max(lon);
            min_lat = min_lat.min(lat);
            max_lat = max_lat.max(lat);
        }
    }
    let m = 0.002;
    let gc0 = ((min_lon - m + 180.0) * WC_RES).floor() as i64;
    let gc1 = ((max_lon + m + 180.0) * WC_RES).ceil() as i64;
    let gr0 = ((90.0 - (max_lat + m)) * WC_RES).floor() as i64;
    let gr1 = ((90.0 - (min_lat - m)) * WC_RES).ceil() as i64;
    let (cw, ch) = (gc1 - gc0, gr1 - gr0);
    let mut px = vec![0u8; (cw * ch) as usize];

    let klo = ((min_lon - m) / 3.0).floor() as i64;
    let khi = ((max_lon + m) / 3.0).floor() as i64;
    let mlo = ((min_lat - m) / 3.0).floor() as i64;
    let mhi = ((max_lat + m) / 3.0).floor() as i64;
    for kx in klo..=khi {
        for ky in mlo..=mhi {
            let (tlon, tlat) = (3 * kx, 3 * ky); // lower-left corner of the tile
            let tgc0 = (tlon + 180) * 12000;
            let tgr0 = (90 - (tlat + 3)) * 12000;
            let a0 = gc0.max(tgc0);
            let a1 = gc1.min(tgc0 + WC_TILE_PX);
            let b0 = gr0.max(tgr0);
            let b1 = gr1.min(tgr0 + WC_TILE_PX);
            if a1 <= a0 || b1 <= b0 {
                continue;
            }
            let name = wc_tile_name(tlat, tlon);
            let url = format!("{WC_BASE}ESA_WorldCover_10m_2021_v200_{name}_Map.tif");
            let (x0, y0) = (a0 - tgc0, b0 - tgr0);
            let (ww, hh) = (a1 - a0, b1 - b0);
            let win = PixelWindow {
                x0: x0 as u32,
                y0: y0 as u32,
                w: ww as u32,
                h: hh as u32,
            };
            let t = Instant::now();
            let vals = wc_read_window(&url, win, tlon as f64, (tlat + 3) as f64)?;
            for i in 0..hh {
                for j in 0..ww {
                    let dst = (b0 - gr0 + i) * cw + (a0 - gc0 + j);
                    px[dst as usize] = vals[(i * ww + j) as usize];
                }
            }
            eprintln!(
                "[worldcover] {name}: window {ww}x{hh} px at ({x0},{y0}), georef verified, {:.2}s",
                t.elapsed().as_secs_f64()
            );
        }
    }
    Ok(Canvas {
        gc0,
        gr0,
        w: cw,
        h: ch,
        px,
    })
}

// ---------------------------------------------------------------------------------------------
// Sentinel-2 region read, chip extraction, QC, and patch labels
// ---------------------------------------------------------------------------------------------

struct Chip {
    row: usize,
    col: usize,
    /// Raw reflectance, CHW (blue, green, red, nir), 128 x 128.
    data: Vec<f32>,
    /// UTM top-left corner of the chip.
    ox: f64,
    oy: f64,
}

struct SplitData {
    item: Item,
    epsg: u32,
    chips: Vec<Chip>,
    /// Valid patches: (chip index, patch index, WorldCover code).
    pats: Vec<(usize, usize, u8)>,
    counts: Value,
}

fn majority(codes: &[u8], p: usize) -> (u8, f64) {
    let (pr, pc) = (p / PPS, p % PPS);
    let mut cnt = [0u32; 256];
    for i in 0..PATCH {
        for j in 0..PATCH {
            cnt[codes[(pr * PATCH + i) * CHIP + pc * PATCH + j] as usize] += 1;
        }
    }
    let (mut best, mut bc) = (0u8, 0u32);
    for (c, &n) in cnt.iter().enumerate() {
        if n > bc {
            bc = n;
            best = c as u8;
        }
    }
    (best, bc as f64 / (PATCH * PATCH) as f64)
}

fn patch_mean(chip: &[f32], band: usize, p: usize) -> f64 {
    let (pr, pc) = (p / PPS, p % PPS);
    let mut s = 0f64;
    for i in 0..PATCH {
        for j in 0..PATCH {
            s += chip[band * CHIP * CHIP + (pr * PATCH + i) * CHIP + pc * PATCH + j] as f64;
        }
    }
    s / (PATCH * PATCH) as f64
}

fn chip_codes(chip: &Chip, epsg: u32, canvas: &Canvas, oob: &mut u64) -> Vec<u8> {
    let mut out = vec![0u8; CHIP * CHIP];
    for i in 0..CHIP {
        for j in 0..CHIP {
            let e = chip.ox + (j as f64 + 0.5) * 10.0;
            let n = chip.oy - (i as f64 + 0.5) * 10.0;
            let (lon, lat) = utm_to_lonlat(epsg, e, n);
            let gc = ((lon + 180.0) * WC_RES).floor() as i64;
            let gr = ((90.0 - lat) * WC_RES).floor() as i64;
            out[i * CHIP + j] = match canvas.get(gc, gr) {
                Some(v) => v,
                None => {
                    *oob += 1;
                    0
                }
            };
        }
    }
    out
}

fn load_split(spec: &SplitSpec, item: Item) -> Res<SplitData> {
    let t = Instant::now();
    let hrefs: Vec<String> = BAND_KEYS
        .iter()
        .map(|k| asset(&item, k))
        .collect::<Res<_>>()?;
    let scl_href = asset(&item, "scl")?;
    let refs: Vec<&str> = hrefs.iter().map(|s| s.as_str()).collect();
    let win = PixelWindow {
        x0: spec.x0,
        y0: spec.y0,
        w: (spec.cols * CHIP) as u32,
        h: (spec.rows * CHIP) as u32,
    };
    let bands = cog::read_bands(&refs, win)?;
    let scl = cog::read_window(
        &scl_href,
        PixelWindow {
            x0: spec.x0 / 2,
            y0: spec.y0 / 2,
            w: win.w / 2,
            h: win.h / 2,
        },
        &[0],
    )?;
    let (h, w) = (bands.h, bands.w);
    if h != win.h as usize || w != win.w as usize || scl.h != h / 2 || scl.w != w / 2 {
        return Err("region is clipped by the raster edge".into());
    }
    let epsg = bands.georef.epsg.ok_or("S2 COG has no EPSG code")?;
    if (bands.georef.pixel_x - 10.0).abs() > 1e-9 || (bands.georef.pixel_y - 10.0).abs() > 1e-9 {
        return Err("S2 band is not 10 m".into());
    }
    let (rox, roy) = (bands.georef.origin_x, bands.georef.origin_y);
    eprintln!(
        "[s2] {}: read {}x{} px x {} bands + SCL in {:.1}s (EPSG {epsg}, origin {rox:.1},{roy:.1})",
        spec.name,
        w,
        h,
        BANDS,
        t.elapsed().as_secs_f64()
    );

    let canvas = wc_canvas(epsg, rox, roy, w, h)?;

    let mut chips = Vec::new();
    let mut candidates = 0usize;
    let mut qc_fail = 0usize;
    for r in 0..spec.rows {
        for c in 0..spec.cols {
            candidates += 1;
            let mut bad_scl = 0usize;
            for i in 0..CHIP / 2 {
                for j in 0..CHIP / 2 {
                    let v = scl.data[(r * CHIP / 2 + i) * (w / 2) + c * CHIP / 2 + j] as u8;
                    if SCL_BAD.contains(&v) {
                        bad_scl += 1;
                    }
                }
            }
            let mut nodata = 0usize;
            for i in 0..CHIP {
                for j in 0..CHIP {
                    let idx = (r * CHIP + i) * w + c * CHIP + j;
                    if (0..BANDS).any(|b| bands.data[b * h * w + idx] == 0.0) {
                        nodata += 1;
                    }
                }
            }
            let bad_frac = (bad_scl as f64 / ((CHIP / 2) * (CHIP / 2)) as f64)
                .max(nodata as f64 / (CHIP * CHIP) as f64);
            if bad_frac > MAX_BAD_FRAC {
                qc_fail += 1;
                continue;
            }
            let mut data = vec![0f32; BANDS * CHIP * CHIP];
            for b in 0..BANDS {
                for i in 0..CHIP {
                    let src = b * h * w + (r * CHIP + i) * w + c * CHIP;
                    let dst = b * CHIP * CHIP + i * CHIP;
                    data[dst..dst + CHIP].copy_from_slice(&bands.data[src..src + CHIP]);
                }
            }
            chips.push(Chip {
                row: r,
                col: c,
                data,
                ox: rox + (c * CHIP) as f64 * 10.0,
                oy: roy - (r * CHIP) as f64 * 10.0,
            });
        }
    }

    let mut pats = Vec::new();
    let (mut patches_total, mut patches_nodata, mut patches_low, mut oob) =
        (0usize, 0usize, 0usize, 0u64);
    for (k, chip) in chips.iter().enumerate() {
        let codes = chip_codes(chip, epsg, &canvas, &mut oob);
        for p in 0..NPATCH {
            patches_total += 1;
            let (code, share) = majority(&codes, p);
            if code == 0 {
                patches_nodata += 1;
            } else if share < MIN_SHARE {
                patches_low += 1;
            } else {
                pats.push((k, p, code));
            }
        }
    }
    if oob > 0 {
        return Err(format!("{oob} chip pixels fell outside the WorldCover canvas").into());
    }

    let counts = json!({
        "candidate_chips": candidates,
        "chips_failed_s2_qc": qc_fail,
        "chips_kept": chips.len(),
        "patches_total": patches_total,
        "patches_majority_nodata": patches_nodata,
        "patches_majority_share_below_0.6": patches_low,
        "patches_valid": pats.len(),
    });
    eprintln!(
        "[{}] candidates {candidates}, failed S2 QC {qc_fail}, kept chips {}, patches total {patches_total}, valid {} (nodata {patches_nodata}, share<0.6 {patches_low}); {:.1}s",
        spec.name,
        chips.len(),
        pats.len(),
        t.elapsed().as_secs_f64()
    );
    Ok(SplitData {
        item,
        epsg,
        chips,
        pats,
        counts,
    })
}

// ---------------------------------------------------------------------------------------------
// Features
// ---------------------------------------------------------------------------------------------

/// Per-chip raw baseline: normalise the chip, then per patch the mean and std of each band.
/// Output: NPATCH x 8, ordered (mean b0, std b0, mean b1, std b1, ...).
fn raw_patch_stats(chip: &[f32]) -> Vec<f32> {
    let norm = normalise_chip(chip, BANDS, CHIP * CHIP);
    let mut out = vec![0f32; NPATCH * 2 * BANDS];
    let n = (PATCH * PATCH) as f64;
    for p in 0..NPATCH {
        let (pr, pc) = (p / PPS, p % PPS);
        for b in 0..BANDS {
            let (mut s, mut ss) = (0f64, 0f64);
            for i in 0..PATCH {
                for j in 0..PATCH {
                    let v = norm[b * CHIP * CHIP + (pr * PATCH + i) * CHIP + pc * PATCH + j] as f64;
                    s += v;
                    ss += v * v;
                }
            }
            let m = s / n;
            let var = (ss / n - m * m).max(0.0);
            out[p * 8 + 2 * b] = m as f32;
            out[p * 8 + 2 * b + 1] = var.sqrt() as f32;
        }
    }
    out
}

/// Rows of per-patch features for the selected (chip, patch) pairs. `per_chip[k]` holds
/// NPATCH x dim values for chip k.
fn gather_patches(per_chip: &[Vec<f32>], dim: usize, pats: &[(usize, usize, u8)]) -> Vec<f32> {
    let mut out = Vec::with_capacity(pats.len() * dim);
    for &(k, p, _) in pats {
        out.extend_from_slice(&per_chip[k][p * dim..(p + 1) * dim]);
    }
    out
}

fn gather_rows(x: &[f32], dim: usize, rows: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() * dim);
    for &r in rows {
        out.extend_from_slice(&x[r * dim..(r + 1) * dim]);
    }
    out
}

fn col_stats(x: &[f32], dim: usize) -> (Vec<f64>, Vec<f64>) {
    let n = x.len() / dim;
    let mut mu = vec![0f64; dim];
    let mut m2 = vec![0f64; dim];
    for r in 0..n {
        for j in 0..dim {
            mu[j] += x[r * dim + j] as f64;
        }
    }
    for m in &mut mu {
        *m /= n as f64;
    }
    for r in 0..n {
        for j in 0..dim {
            let d = x[r * dim + j] as f64 - mu[j];
            m2[j] += d * d;
        }
    }
    let sd = m2
        .iter()
        .map(|v| {
            let s = (v / n as f64).sqrt();
            if s > 1e-12 {
                s
            } else {
                1.0
            }
        })
        .collect();
    (mu, sd)
}

fn apply_std(x: &[f32], dim: usize, mu: &[f64], sd: &[f64]) -> Vec<f32> {
    x.iter()
        .enumerate()
        .map(|(i, &v)| ((v as f64 - mu[i % dim]) / sd[i % dim]) as f32)
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Probe and metrics
// ---------------------------------------------------------------------------------------------

fn fit_head(x: &[f32], y: &[usize], dim: usize, classes: usize, lambda: f64) -> Head {
    let mut p = RidgeProbe::new(dim, classes);
    p.fold(x, y);
    p.solve(lambda)
}

struct Metrics {
    acc: f64,
    macro_f1: f64,
    per_class: Vec<Value>,
}

/// Macro-F1 averages over the classes that occur in the truth or the predictions.
fn metrics(truth: &[usize], pred: &[usize], classes: usize) -> Metrics {
    let n = truth.len().max(1) as f64;
    let hits = truth.iter().zip(pred).filter(|(t, p)| t == p).count();
    let mut f1s = Vec::new();
    let mut per_class = Vec::new();
    for c in 0..classes {
        let tp = truth
            .iter()
            .zip(pred)
            .filter(|(t, p)| **t == c && **p == c)
            .count() as f64;
        let fp = truth
            .iter()
            .zip(pred)
            .filter(|(t, p)| **t != c && **p == c)
            .count() as f64;
        let fneg = truth
            .iter()
            .zip(pred)
            .filter(|(t, p)| **t == c && **p != c)
            .count() as f64;
        let support = truth.iter().filter(|&&t| t == c).count();
        if support == 0 && fp == 0.0 {
            continue;
        }
        let prec = if tp + fp > 0.0 { tp / (tp + fp) } else { 0.0 };
        let rec = if tp + fneg > 0.0 {
            tp / (tp + fneg)
        } else {
            0.0
        };
        let f1 = if 2.0 * tp + fp + fneg > 0.0 {
            2.0 * tp / (2.0 * tp + fp + fneg)
        } else {
            0.0
        };
        f1s.push(f1);
        per_class.push(json!({
            "class_index": c, "support": support,
            "precision": prec, "recall": rec, "f1": f1,
        }));
    }
    Metrics {
        acc: hits as f64 / n,
        macro_f1: f1s.iter().sum::<f64>() / f1s.len().max(1) as f64,
        per_class,
    }
}

/// Lambda selection on the spatial held-out block of the train split, then one test evaluation.
#[allow(clippy::too_many_arguments)] // the probe protocol takes its inputs explicitly
fn evaluate(
    name: &str,
    dim: usize,
    xtr: &[f32],
    ytr: &[usize],
    coltr: &[usize],
    xte: &[f32],
    yte: &[usize],
    classes: usize,
    standardise: bool,
) -> Value {
    let identity = (vec![0f64; dim], vec![1f64; dim]);
    let rows = ytr.len();
    let fit: Vec<usize> = (0..rows).filter(|&r| coltr[r] < FIT_COL_MAX).collect();
    let val: Vec<usize> = (0..rows).filter(|&r| coltr[r] >= VAL_COL_MIN).collect();
    let xfit = gather_rows(xtr, dim, &fit);
    let yfit: Vec<usize> = fit.iter().map(|&r| ytr[r]).collect();
    let xval = gather_rows(xtr, dim, &val);
    let yval: Vec<usize> = val.iter().map(|&r| ytr[r]).collect();
    let (mu, sd) = if standardise {
        col_stats(&xfit, dim)
    } else {
        identity.clone()
    };
    let xfit_s = apply_std(&xfit, dim, &mu, &sd);
    let xval_s = apply_std(&xval, dim, &mu, &sd);

    let mut sweep = Vec::new();
    let mut best: Option<(f64, f64)> = None;
    for &lam in &LAMBDAS {
        let head = fit_head(&xfit_s, &yfit, dim, classes, lam);
        let pred = head.predict(&xval_s, yval.len());
        let m = metrics(&yval, &pred, classes);
        eprintln!(
            "[probe] {name} lambda {lam}: val acc {:.4} macro-F1 {:.4} (fit {} rows, val {} rows)",
            m.acc,
            m.macro_f1,
            yfit.len(),
            yval.len()
        );
        sweep.push(json!({"lambda": lam, "val_acc": m.acc, "val_macro_f1": m.macro_f1}));
        if best.is_none_or(|(f, _)| m.macro_f1 > f) {
            best = Some((m.macro_f1, lam));
        }
    }
    let (val_f1, lam) = best.expect("LAMBDAS is non-empty");

    let (mu, sd) = if standardise {
        col_stats(xtr, dim)
    } else {
        identity
    };
    let xtr_s = apply_std(xtr, dim, &mu, &sd);
    let xte_s = apply_std(xte, dim, &mu, &sd);
    let head = fit_head(&xtr_s, ytr, dim, classes, lam);
    let pred = head.predict(&xte_s, yte.len());
    let m = metrics(yte, &pred, classes);
    eprintln!(
        "[probe] {name} (standardise={standardise}) chosen lambda {lam}: TEST acc {:.4} macro-F1 {:.4}",
        m.acc, m.macro_f1
    );
    json!({
        "dim": dim,
        "standardised": standardise,
        "lambda_sweep_val": sweep,
        "chosen_lambda": lam,
        "chosen_val_macro_f1": val_f1,
        "test_accuracy": m.acc,
        "test_macro_f1": m.macro_f1,
        "test_per_class": m.per_class,
    })
}

fn majority_baseline(ytr: &[usize], yte: &[usize], classes: usize) -> Value {
    let mut counts = vec![0usize; classes];
    for &y in ytr {
        counts[y] += 1;
    }
    let maj = counts
        .iter()
        .enumerate()
        .fold(
            (0usize, 0usize),
            |best, (c, &n)| if n > best.1 { (c, n) } else { best },
        )
        .0;
    let pred = vec![maj; yte.len()];
    let m = metrics(yte, &pred, classes);
    json!({
        "majority_class_index": maj,
        "train_share": counts[maj] as f64 / ytr.len().max(1) as f64,
        "test_accuracy": m.acc,
        "test_macro_f1": m.macro_f1,
    })
}

// ---------------------------------------------------------------------------------------------
// MAE pretraining on train chips only, for a fixed wall-clock budget
// ---------------------------------------------------------------------------------------------

struct SplitMix(u64);

impl SplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

struct MaeRun {
    vit: Vit,
    steps: u64,
    seconds: f64,
    curve: Vec<(u64, f64)>,
}

fn train_mae(train_norm: &[Vec<f32>], cfg: &VitConfig, secs: f64) -> MaeRun {
    let mut vit = Vit::new(cfg.clone(), VIT_SEED);
    let t0 = Instant::now();
    let mut rng = SplitMix(0x5EED_0001);
    let mut step: u64 = 0;
    let (mut block_sum, mut block_n) = (0f64, 0u64);
    let mut curve = Vec::new();
    while t0.elapsed().as_secs_f64() < secs {
        let batch: Vec<Vec<f32>> = (0..MAE_BATCH)
            .map(|_| {
                let k = (rng.next_u64() % train_norm.len() as u64) as usize;
                train_norm[k].clone()
            })
            .collect();
        step += 1;
        // A fresh step_seed per step gives fresh masks per step.
        let loss = vit.mae_step(&batch, MAE_MASK, MAE_LR, step) as f64;
        block_sum += loss;
        block_n += 1;
        if step.is_multiple_of(MAE_LOG_EVERY) {
            let mean = block_sum / block_n as f64;
            curve.push((step, mean));
            eprintln!(
                "[mae] step {step} mean masked MSE {mean:.5} elapsed {:.1}s",
                t0.elapsed().as_secs_f64()
            );
            block_sum = 0.0;
            block_n = 0;
        }
    }
    MaeRun {
        vit,
        steps: step,
        seconds: t0.elapsed().as_secs_f64(),
        curve,
    }
}

// ---------------------------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------------------------

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut mae_secs = 900.0f64;
    let mut data_only = false;
    let mut dump_dir: Option<PathBuf> = None;
    let mut olmo_dir: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mae-secs" => {
                mae_secs = args.get(i + 1).ok_or("--mae-secs needs a value")?.parse()?;
                i += 2;
            }
            "--data-only" => {
                data_only = true;
                i += 1;
            }
            "--dump-s2-12" => {
                dump_dir = Some(PathBuf::from(
                    args.get(i + 1).ok_or("--dump-s2-12 needs a directory")?,
                ));
                i += 2;
            }
            "--olmo-dir" => {
                olmo_dir = Some(PathBuf::from(
                    args.get(i + 1).ok_or("--olmo-dir needs a directory")?,
                ));
                i += 2;
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let total = Instant::now();
    // Head-to-head runs write to results/h2h so the committed MAE results are not overwritten.
    let results_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(if olmo_dir.is_some() {
        "results/h2h"
    } else {
        "results"
    });
    fs::create_dir_all(&results_dir)?;

    // 1. Scenes
    let train_item = find_item(&TRAIN)?;
    let test_item = find_item(&TEST)?;
    let scene_json = |item: &Item| {
        json!({
            "item_id": item.id,
            "datetime": item.datetime,
            "eo_cloud_cover_percent": item.cloud_cover,
        })
    };

    // 2. Chips and labels
    let train = load_split(&TRAIN, train_item)?;
    let test = load_split(&TEST, test_item)?;

    // 3. Classes: keep those with >= MIN_TRAIN_PATCHES train patches.
    let mut train_counts: BTreeMap<u8, usize> = BTreeMap::new();
    for &(_, _, code) in &train.pats {
        *train_counts.entry(code).or_default() += 1;
    }
    let kept: Vec<u8> = train_counts
        .iter()
        .filter(|(_, &n)| n >= MIN_TRAIN_PATCHES)
        .map(|(&c, _)| c)
        .collect();
    let classes = kept.len();
    if classes < 2 {
        return Err(
            format!("only {classes} classes reach {MIN_TRAIN_PATCHES} train patches").into(),
        );
    }
    let index_of = |code: u8| kept.iter().position(|&c| c == code);
    let train_pats: Vec<(usize, usize, u8)> = train
        .pats
        .iter()
        .copied()
        .filter(|&(_, _, c)| index_of(c).is_some())
        .collect();
    let test_pats: Vec<(usize, usize, u8)> = test
        .pats
        .iter()
        .copied()
        .filter(|&(_, _, c)| index_of(c).is_some())
        .collect();
    let mut test_counts: BTreeMap<u8, usize> = BTreeMap::new();
    for &(_, _, code) in &test_pats {
        *test_counts.entry(code).or_default() += 1;
    }
    // Label sanity: mean raw NIR and red DN per class over the train patches. Water should be far
    // darker in NIR than tree cover if the WorldCover-to-S2 alignment is right.
    let class_mean = |c: u8, band: usize| -> f64 {
        let vals: Vec<f64> = train_pats
            .iter()
            .filter(|p| p.2 == c)
            .map(|&(k, p, _)| patch_mean(&train.chips[k].data, band, p))
            .collect();
        vals.iter().sum::<f64>() / vals.len().max(1) as f64
    };
    let class_table: Vec<Value> = kept
        .iter()
        .map(|&c| {
            json!({
                "worldcover_code": c,
                "name": class_name(c),
                "train_patches_all": train_counts.get(&c).copied().unwrap_or(0),
                "train_patches": train_pats.iter().filter(|p| p.2 == c).count(),
                "test_patches": test_counts.get(&c).copied().unwrap_or(0),
                "train_mean_red_dn": class_mean(c, 2),
                "train_mean_nir_dn": class_mean(c, 3),
            })
        })
        .collect();
    let dropped_classes: Vec<Value> = train_counts
        .iter()
        .filter(|(_, &n)| n < MIN_TRAIN_PATCHES)
        .map(|(&c, &n)| json!({"worldcover_code": c, "name": class_name(c), "train_patches": n}))
        .collect();
    eprintln!("[classes] kept {classes}: {:?}", kept);
    for row in &class_table {
        eprintln!(
            "[classes]   {:>3} {:<18} train {:>5} test {:>5} mean red {:>7.1} nir {:>7.1}",
            row["worldcover_code"],
            row["name"].as_str().unwrap_or(""),
            row["train_patches"],
            row["test_patches"],
            row["train_mean_red_dn"].as_f64().unwrap_or(0.0),
            row["train_mean_nir_dn"].as_f64().unwrap_or(0.0)
        );
    }
    eprintln!(
        "[patches] train kept {} / test kept {} (test excluded for non-kept class: {})",
        train_pats.len(),
        test_pats.len(),
        test.pats.len() - test_pats.len()
    );

    if let Some(dir) = &dump_dir {
        fs::create_dir_all(dir)?;
        for (name, sp, spec, pats) in [
            ("train", &train, &TRAIN, &train_pats),
            ("test", &test, &TEST, &test_pats),
        ] {
            let win = PixelWindow {
                x0: spec.x0,
                y0: spec.y0,
                w: (spec.cols * CHIP) as u32,
                h: (spec.rows * CHIP) as u32,
            };
            let full = read_s2_12(&sp.item, win)?;
            let (fh, fw) = (spec.rows * CHIP, spec.cols * CHIP);
            let mut out = Vec::with_capacity(sp.chips.len() * S2_12.len() * CHIP * CHIP);
            let mut mismatch = 0usize;
            for chip in &sp.chips {
                for b in 0..S2_12.len() {
                    for i in 0..CHIP {
                        let src = b * fh * fw + (chip.row * CHIP + i) * fw + chip.col * CHIP;
                        out.extend_from_slice(&full[src..src + CHIP]);
                    }
                }
                // The first four bands must match the 4-band chips the probe already uses.
                for b in 0..4 {
                    for i in 0..CHIP {
                        for j in 0..CHIP {
                            let a = chip.data[(b * CHIP + i) * CHIP + j];
                            let c = full[(b * fh + chip.row * CHIP + i) * fw + chip.col * CHIP + j];
                            if a != c {
                                mismatch += 1;
                            }
                        }
                    }
                }
            }
            if mismatch != 0 {
                return Err(format!(
                    "{name}: {mismatch} 4-band values differ from the probe chips"
                )
                .into());
            }
            let mut bytes = Vec::with_capacity(out.len() * 4);
            for v in &out {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            fs::write(dir.join(format!("s2_12_{name}.f32")), bytes)?;
            let rows: Vec<Value> = pats
                .iter()
                .map(|&(k, p, code)| json!([k, p, index_of(code).unwrap()]))
                .collect();
            fs::write(
                dir.join(format!("pats_{name}.json")),
                serde_json::to_string(&json!({
                    "chips": sp.chips.len(),
                    "bands": S2_12.iter().map(|b| b.0).collect::<Vec<_>>(),
                    "chip_px": CHIP,
                    "classes": kept,
                    "pats": rows,
                }))?,
            )?;
            eprintln!(
                "[dump] {name}: {} chips x 12 bands, {} patches",
                sp.chips.len(),
                pats.len()
            );
        }
        eprintln!("[done] dumped to {}", dir.display());
        return Ok(());
    }

    if data_only {
        eprintln!("[done] data-only in {:.1}s", total.elapsed().as_secs_f64());
        return Ok(());
    }

    let cfg = vit_cfg();
    let dim_vit = cfg.dim;

    // 4. Features
    let raw_tr: Vec<Vec<f32>> = train
        .chips
        .iter()
        .map(|c| raw_patch_stats(&c.data))
        .collect();
    let raw_te: Vec<Vec<f32>> = test
        .chips
        .iter()
        .map(|c| raw_patch_stats(&c.data))
        .collect();

    let vit0 = Vit::new(cfg.clone(), VIT_SEED);
    let vit0_tr: Vec<Vec<f32>> = train.chips.iter().map(|c| vit0.embed(&c.data)).collect();
    let vit0_te: Vec<Vec<f32>> = test.chips.iter().map(|c| vit0.embed(&c.data)).collect();
    eprintln!(
        "[features] raw and untrained-ViT features computed (ViT params {})",
        vit0.num_params()
    );

    // The MAE is trained only for the committed run. With --olmo-dir the OlmoEarth features replace
    // it, so the MAE is skipped entirely: no training, no embedding, no checkpoint.
    let (mae_tr, mae_te, mae_json): (Vec<Vec<f32>>, Vec<Vec<f32>>, Value) = if olmo_dir.is_none() {
        let train_norm: Vec<Vec<f32>> = train
            .chips
            .iter()
            .map(|c| normalise_chip(&c.data, BANDS, CHIP * CHIP))
            .collect();
        let mae = train_mae(&train_norm, &cfg, mae_secs);
        eprintln!(
            "[mae] done: {} steps in {:.1}s on {} train chips",
            mae.steps,
            mae.seconds,
            train_norm.len()
        );
        let ckpt_path = results_dir.join("mae_checkpoint.bin");
        mae.vit.save(&ckpt_path)?;
        let reloaded = Vit::load(&ckpt_path)?;
        let probe_chip = &test.chips[0].data;
        let max_diff = mae
            .vit
            .embed(probe_chip)
            .iter()
            .zip(reloaded.embed(probe_chip))
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("[mae] checkpoint saved and reloaded, max embedding diff {max_diff}");

        let mae_tr: Vec<Vec<f32>> = train.chips.iter().map(|c| mae.vit.embed(&c.data)).collect();
        let mae_te: Vec<Vec<f32>> = test.chips.iter().map(|c| mae.vit.embed(&c.data)).collect();
        let mae_json = json!({
                "config": {"bands": cfg.bands, "img": cfg.img, "patch": cfg.patch, "dim": cfg.dim, "depth": cfg.depth, "heads": cfg.heads, "mlp_dim": cfg.mlp_dim, "decoder_dim": cfg.decoder_dim, "decoder_depth": cfg.decoder_depth},
                "init_seed": VIT_SEED,
                "train_chips": train_norm.len(),
                "batch": MAE_BATCH,
                "mask_ratio": MAE_MASK,
                "lr": MAE_LR,
                "steps": mae.steps,
                "train_seconds": mae.seconds,
                "wall_budget_seconds": mae_secs,
                "step_seed": "step index (fresh per step)",
                "loss_curve": mae.curve.iter().map(|(s, l)| json!({"step": s, "mean_masked_mse": l})).collect::<Vec<_>>(),
                "checkpoint": ckpt_path.display().to_string(),
                "checkpoint_reload_max_embedding_diff": max_diff,
        });
        (mae_tr, mae_te, mae_json)
    } else {
        (
            Vec::new(),
            Vec::new(),
            json!({"skipped": "olmo-dir run: the OlmoEarth features replace the MAE"}),
        )
    };

    // 5. Probes
    let ytr: Vec<usize> = train_pats.iter().map(|p| index_of(p.2).unwrap()).collect();
    let yte: Vec<usize> = test_pats.iter().map(|p| index_of(p.2).unwrap()).collect();
    let coltr: Vec<usize> = train_pats.iter().map(|p| train.chips[p.0].col).collect();
    let mut feats: Vec<(&str, usize, Vec<f32>, Vec<f32>)> = vec![
        (
            "raw_pixel_meanstd",
            8,
            gather_patches(&raw_tr, 8, &train_pats),
            gather_patches(&raw_te, 8, &test_pats),
        ),
        (
            "vit_untrained",
            dim_vit,
            gather_patches(&vit0_tr, dim_vit, &train_pats),
            gather_patches(&vit0_te, dim_vit, &test_pats),
        ),
    ];
    if olmo_dir.is_none() {
        feats.insert(
            2,
            (
                "vit_mae",
                dim_vit,
                gather_patches(&mae_tr, dim_vit, &train_pats),
                gather_patches(&mae_te, dim_vit, &test_pats),
            ),
        );
    }
    if let Some(dir) = &olmo_dir {
        // OlmoEarth student location tokens, one [NPATCH x dim] block per chip, in chip order.
        for (name, dim) in [("olmo_student128", 128usize), ("olmo_student64", 64)] {
            let file = |split: &str| dir.join(format!("olmo_{split}_{name}.f32"));
            let tr = read_f32(&file("train"))?;
            let te = read_f32(&file("test"))?;
            if tr.len() != train.chips.len() * NPATCH * dim
                || te.len() != test.chips.len() * NPATCH * dim
            {
                return Err(
                    format!("{name}: feature file size does not match the chip count").into(),
                );
            }
            let per_tr: Vec<Vec<f32>> = tr.chunks(NPATCH * dim).map(|c| c.to_vec()).collect();
            let per_te: Vec<Vec<f32>> = te.chunks(NPATCH * dim).map(|c| c.to_vec()).collect();
            feats.push((
                name,
                dim,
                gather_patches(&per_tr, dim, &train_pats),
                gather_patches(&per_te, dim, &test_pats),
            ));
        }
    }
    let baseline = majority_baseline(&ytr, &yte, classes);
    eprintln!("[baseline] majority: {baseline}");

    let mut standardised = serde_json::Map::new();
    let mut unstandardised = serde_json::Map::new();
    for (name, dim, xtr, xte) in &feats {
        let s = evaluate(name, *dim, xtr, &ytr, &coltr, xte, &yte, classes, true);
        let u = evaluate(name, *dim, xtr, &ytr, &coltr, xte, &yte, classes, false);
        standardised.insert(name.to_string(), s);
        unstandardised.insert(name.to_string(), u);
    }

    // 6. Sanity checks
    let base_acc = baseline["test_accuracy"].as_f64().unwrap_or(0.0);
    let mut sanity = serde_json::Map::new();
    for (name, _, _, _) in &feats {
        let acc = standardised[*name]["test_accuracy"].as_f64().unwrap_or(0.0);
        let pass = acc > base_acc;
        eprintln!(
            "[sanity] {name}: test acc {acc:.4} vs majority {base_acc:.4} -> {}",
            if pass {
                "beats majority"
            } else {
                "DOES NOT beat majority"
            }
        );
        sanity.insert(name.to_string(), json!(pass));
    }

    let elapsed = total.elapsed().as_secs_f64();
    let invocation = args.join(" ");
    let commands = vec![
        "cargo build --release --example eo_probe".to_string(),
        "cargo run --release --example eo_probe -- --data-only".to_string(),
        format!("cargo run --release --example eo_probe -- --mae-secs {mae_secs} > results/run.log 2>&1"),
        format!("(this run) eo_probe {invocation}"),
    ];

    let results = json!({
        "area": {
            "description": "West Tasmania (train) and East Tasmania (test), two Sentinel-2 tiles about 200 km apart; no spatial overlap",
            "train_search_bbox_lonlat": TRAIN.search_bbox,
            "test_search_bbox_lonlat": TEST.search_bbox,
            "s2_search_window": {"train": TRAIN.search_datetime, "test": TEST.search_datetime},
            "utm_epsg": train.epsg,
        },
        "scenes": {
            "train": scene_json(&train.item),
            "test": scene_json(&test.item),
        },
        "chip_grid": {
            "train": {"x0": TRAIN.x0, "y0": TRAIN.y0, "cols": TRAIN.cols, "rows": TRAIN.rows, "chip_px": CHIP, "pixel_m": 10},
            "test": {"x0": TEST.x0, "y0": TEST.y0, "cols": TEST.cols, "rows": TEST.rows, "chip_px": CHIP, "pixel_m": 10},
        },
        "qc": {
            "rule": "chip dropped if >2% of its pixels are SCL in {0,1,3,8,9,10} or have a zero band value",
            "patch_rule": "patch label = majority WorldCover class of its 256 pixels; dropped if share < 0.6 or majority is no-data",
            "min_train_patches_per_class": MIN_TRAIN_PATCHES,
        },
        "splits": {
            "train": train.counts,
            "test": test.counts,
        },
        "patches_after_class_filter": {
            "train": train_pats.len(),
            "test": test_pats.len(),
            "test_excluded_for_non_kept_class": test.pats.len() - test_pats.len(),
            "train_excluded_for_non_kept_class": train.pats.len() - train_pats.len(),
        },
        "chips_after_qc": {"train": train.chips.len(), "test": test.chips.len()},
        "classes_kept": class_table,
        "classes_dropped_train_below_min": dropped_classes,
        "lambda_selection": {
            "procedure": "standardise with fit-block stats; fit on train chips with col < 12; choose lambda by held-out macro-F1 on train chips with col >= 13 (col 12 unused); then refit on all train patches and evaluate on test once",
            "lambdas": LAMBDAS,
        },
        "features": standardised,
        "features_unstandardised_ablation": unstandardised,
        "baseline_majority": baseline,
        "sanity_beats_majority": sanity,
        "mae": mae_json,
        "network": {
            "requests": null,
            "bytes": null,
            "note": "eofold::io exposes RangeReader::requests()/bytes_fetched(), but read_window/read_bands discard their reader (read_window_counted is private), so the counts are not reported here",
        },
        "timing_seconds": {"total": elapsed},
        "commands": commands,
    });
    let json_path = results_dir.join("results.json");
    fs::write(&json_path, serde_json::to_string_pretty(&results)?)?;

    let summary = build_summary(&results, &train, &test, &kept, mae_secs);
    let md_path = results_dir.join("summary.md");
    fs::write(&md_path, summary)?;
    eprintln!(
        "[done] wrote {} and {} in {elapsed:.1}s",
        json_path.display(),
        md_path.display()
    );
    Ok(())
}

/// The feature rows this run evaluated, in table order.
fn feature_names(results: &Value) -> Vec<&'static str> {
    [
        "raw_pixel_meanstd",
        "vit_untrained",
        "vit_mae",
        "olmo_student128",
        "olmo_student64",
    ]
    .into_iter()
    .filter(|n| !results["features"][*n].is_null())
    .collect()
}

fn build_summary(
    results: &Value,
    train: &SplitData,
    test: &SplitData,
    kept: &[u8],
    mae_secs: f64,
) -> String {
    let f = |v: &Value| format!("{:.4}", v.as_f64().unwrap_or(f64::NAN));
    let mut s = String::new();
    s.push_str("# eofold EO probe: MAE vs raw-pixel and untrained-ViT features\n\n");
    s.push_str("## Area and scenes\n\n");
    s.push_str(&format!(
        "- Train scene: `{}` ({}), west Tasmania, lon 144.6 to 145.9.\n",
        train.item.id, train.item.datetime
    ));
    s.push_str(&format!(
        "- Test scene: `{}` ({}), east Tasmania, lon 147.0 to 148.3, about 200 km from the train scene.\n",
        test.item.id, test.item.datetime
    ));
    s.push_str(&format!(
        "- Chips are 128 x 128 px at 10 m, non-overlapping, bands blue, green, red, nir (EPSG:{}).\n\n",
        train.epsg
    ));

    s.push_str("## Chips and patches\n\n| split | candidate chips | failed S2 QC | kept chips | patches total | valid patches (after 0.6 share) | patches used |\n|---|---|---|---|---|---|---|\n");
    for (name, sp, used) in [
        (
            "train",
            train,
            results["patches_after_class_filter"]["train"].clone(),
        ),
        (
            "test",
            test,
            results["patches_after_class_filter"]["test"].clone(),
        ),
    ] {
        let c = &sp.counts;
        s.push_str(&format!(
            "| {name} | {} | {} | {} | {} | {} | {} |\n",
            c["candidate_chips"],
            c["chips_failed_s2_qc"],
            c["chips_kept"],
            c["patches_total"],
            c["patches_valid"],
            used
        ));
    }
    s.push('\n');

    s.push_str("## Classes (WorldCover 2021 v200)\n\n| code | name | train patches | test patches |\n|---|---|---|---|\n");
    for row in results["classes_kept"].as_array().into_iter().flatten() {
        s.push_str(&format!(
            "| {} | {} | {} | {} |\n",
            row["worldcover_code"],
            row["name"].as_str().unwrap_or(""),
            row["train_patches"],
            row["test_patches"]
        ));
    }
    s.push_str(&format!(
        "\nKept {} classes with at least {MIN_TRAIN_PATCHES} train patches ({:?}).\n\n",
        kept.len(),
        kept
    ));

    s.push_str("## Test results (one evaluation, lambda chosen on the held-out train block)\n\n| features | dim | chosen lambda | val macro-F1 | test accuracy | test macro-F1 | beats majority |\n|---|---|---|---|---|---|---|\n");
    for name in feature_names(results) {
        let r = &results["features"][name];
        s.push_str(&format!(
            "| {name} | {} | {} | {} | {} | {} | {} |\n",
            r["dim"],
            r["chosen_lambda"],
            f(&r["chosen_val_macro_f1"]),
            f(&r["test_accuracy"]),
            f(&r["test_macro_f1"]),
            results["sanity_beats_majority"][name]
        ));
    }
    let b = &results["baseline_majority"];
    s.push_str(&format!(
        "| majority class (index {}) | - | - | - | {} | {} | - |\n\n",
        b["majority_class_index"],
        f(&b["test_accuracy"]),
        f(&b["test_macro_f1"])
    ));

    s.push_str("### Ablation: features not standardised (same lambda grid and selection)\n\n| features | chosen lambda | test accuracy | test macro-F1 |\n|---|---|---|---|\n");
    for name in feature_names(results) {
        let r = &results["features_unstandardised_ablation"][name];
        s.push_str(&format!(
            "| {name} | {} | {} | {} |\n",
            r["chosen_lambda"],
            f(&r["test_accuracy"]),
            f(&r["test_macro_f1"])
        ));
    }
    s.push('\n');

    let m = &results["mae"];
    if m.get("skipped").is_some() {
        s.push_str("## MAE pretraining\n\nSkipped in this run: `--olmo-dir` replaces the MAE with OlmoEarth features.\n\n");
    } else {
        s.push_str("## MAE pretraining\n\n");
        s.push_str(&format!(
            "- Config: {} bands, {} px, patch {}, dim {}, depth {}, heads {}, mlp {}, decoder dim {} depth {}; init seed {VIT_SEED}.\n",
            m["config"]["bands"], m["config"]["img"], m["config"]["patch"], m["config"]["dim"], m["config"]["depth"], m["config"]["heads"], m["config"]["mlp_dim"], m["config"]["decoder_dim"], m["config"]["decoder_depth"]
        ));
        s.push_str(&format!(
            "- Trained on the {} train chips only, batch {MAE_BATCH}, mask ratio {MAE_MASK}, lr {MAE_LR}, fixed budget {mae_secs} s.\n",
            m["train_chips"]
        ));
        s.push_str(&format!(
            "- Steps: {}, training time: {:.1} s.\n",
            m["steps"],
            m["train_seconds"].as_f64().unwrap_or(0.0)
        ));
        s.push_str(&format!(
            "- Checkpoint: `{}`.\n\n",
            m["checkpoint"].as_str().unwrap_or("")
        ));
    }

    s.push_str("## Network\n\nNot reported: `eofold::io` does not expose the request or byte counters for `read_window` or `read_bands`.\n\n");

    s.push_str("## Commands\n\n```text\n");
    for c in results["commands"].as_array().into_iter().flatten() {
        s.push_str(c.as_str().unwrap_or(""));
        s.push('\n');
    }
    s.push_str("```\n");
    s
}
