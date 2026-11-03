//! Streaming Cloud-Optimized GeoTIFF reads. Only the tiles or strips that intersect a window are
//! fetched, using HTTP `Range` requests through [`RangeReader`].

use std::io::{self, Read, Seek, SeekFrom};
use std::time::Duration;

use tiff::decoder::{Decoder, DecodingResult};
use tiff::tags::Tag;

use super::IoError;

/// Read-ahead block size for [`RangeReader`]. Each miss fetches one aligned block.
const BLOCK: u64 = 256 * 1024;

/// A pixel rectangle in the source raster (0-based, top-left origin).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelWindow {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
}

/// North-up affine georeference. `origin_*` is the top-left corner in the source CRS.
#[derive(Clone, Debug, PartialEq)]
pub struct Georef {
    pub epsg: Option<u32>,
    pub origin_x: f64,
    pub origin_y: f64,
    pub pixel_x: f64,
    pub pixel_y: f64,
}

/// A decoded window, CHW row-major f32.
#[derive(Clone, Debug, PartialEq)]
pub struct Chip {
    pub bands: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
    pub georef: Georef,
}

fn tiff_err(e: tiff::TiffError) -> IoError {
    IoError::Tiff(e.to_string())
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(120))
        .build()
}

/// `Read + Seek` over an HTTP(S) resource using `Range` requests, with a single read-ahead block
/// cache. Counts the requests and bytes it fetches so callers can measure partial reads.
pub struct RangeReader {
    url: String,
    agent: ureq::Agent,
    len: u64,
    pos: u64,
    block_start: u64,
    block: Vec<u8>,
    requests: u64,
    bytes: u64,
}

impl RangeReader {
    /// Open `url`. The first block is fetched immediately; its `Content-Range` gives the total length.
    pub fn new(url: &str) -> Result<Self, IoError> {
        let mut r = RangeReader {
            url: url.to_string(),
            agent: agent(),
            len: 0,
            pos: 0,
            block_start: 0,
            block: Vec::new(),
            requests: 0,
            bytes: 0,
        };
        r.fetch(0)?;
        Ok(r)
    }

    /// Total length of the resource in bytes.
    pub fn content_len(&self) -> u64 {
        self.len
    }

    /// Number of HTTP range requests issued so far.
    pub fn requests(&self) -> u64 {
        self.requests
    }

    /// Number of body bytes received so far.
    pub fn bytes_fetched(&self) -> u64 {
        self.bytes
    }

    fn fetch(&mut self, start: u64) -> Result<(), IoError> {
        let end = start + BLOCK - 1;
        let resp = self
            .agent
            .get(&self.url)
            .set("Range", &format!("bytes={start}-{end}"))
            .call()
            .map_err(|e| IoError::Http(format!("GET {}: {e}", self.url)))?;
        self.requests += 1;
        if resp.status() != 206 {
            return Err(IoError::Http(format!(
                "GET {} bytes={start}-{end}: expected 206 Partial Content, got {}",
                self.url,
                resp.status()
            )));
        }
        let cr = resp
            .header("Content-Range")
            .ok_or_else(|| IoError::Http(format!("GET {}: no Content-Range", self.url)))?
            .to_string();
        let bad = || {
            IoError::Http(format!(
                "GET {}: unparseable Content-Range {cr:?}",
                self.url
            ))
        };
        let spec = cr.strip_prefix("bytes ").ok_or_else(bad)?;
        let (span, total) = spec.split_once('/').ok_or_else(bad)?;
        let (s, e) = span.split_once('-').ok_or_else(bad)?;
        let s: u64 = s.trim().parse().map_err(|_| bad())?;
        let e: u64 = e.trim().parse().map_err(|_| bad())?;
        let total: u64 = total.trim().parse().map_err(|_| bad())?;
        if s != start || e < s {
            return Err(bad());
        }
        let expected = e - s + 1;
        let mut buf = Vec::with_capacity(expected as usize);
        resp.into_reader()
            .take(expected)
            .read_to_end(&mut buf)
            .map_err(|e| IoError::Http(format!("GET {}: body: {e}", self.url)))?;
        if buf.len() as u64 != expected {
            return Err(IoError::Http(format!(
                "GET {}: short body, got {} of {expected} bytes",
                self.url,
                buf.len()
            )));
        }
        self.bytes += buf.len() as u64;
        self.len = total;
        self.block_start = start;
        self.block = buf;
        Ok(())
    }
}

impl Read for RangeReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() || self.pos >= self.len {
            return Ok(0);
        }
        let cached =
            self.pos >= self.block_start && self.pos < self.block_start + self.block.len() as u64;
        if !cached {
            let aligned = self.pos / BLOCK * BLOCK;
            self.fetch(aligned)
                .map_err(|e| io::Error::other(e.to_string()))?;
        }
        let off = (self.pos - self.block_start) as usize;
        let n = out.len().min(self.block.len() - off);
        out[..n].copy_from_slice(&self.block[off..off + n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for RangeReader {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let target = match from {
            SeekFrom::Start(n) => n as i128,
            SeekFrom::End(d) => self.len as i128 + d as i128,
            SeekFrom::Current(d) => self.pos as i128 + d as i128,
        };
        if target < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "seek before start",
            ));
        }
        self.pos = target as u64;
        Ok(self.pos)
    }
}

/// Parse the EPSG code from GeoKeyDirectory: ProjectedCSTypeGeoKey (3072), else
/// GeographicTypeGeoKey (2048). Returns None for user-defined (32767) or absent keys.
fn read_epsg<R: Read + Seek>(dec: &mut Decoder<R>) -> Result<Option<u32>, IoError> {
    if dec
        .find_tag(Tag::GeoKeyDirectoryTag)
        .map_err(tiff_err)?
        .is_none()
    {
        return Ok(None);
    }
    let keys = dec
        .get_tag_u16_vec(Tag::GeoKeyDirectoryTag)
        .map_err(tiff_err)?;
    if keys.len() < 4 {
        return Err(IoError::Tiff("GeoKeyDirectory header too short".into()));
    }
    let n = keys[3] as usize;
    if keys.len() < 4 + 4 * n {
        return Err(IoError::Tiff("GeoKeyDirectory truncated".into()));
    }
    let mut geographic = None;
    for i in 0..n {
        let k = &keys[4 + 4 * i..8 + 4 * i];
        // TIFFTagLocation == 0 means the value is inline in the key entry.
        if k[1] != 0 {
            continue;
        }
        let value = if k[3] == 32767 {
            None
        } else {
            Some(k[3] as u32)
        };
        match k[0] {
            3072 => return Ok(value),
            2048 => geographic = value,
            _ => {}
        }
    }
    Ok(geographic)
}

/// Read the north-up georeference (ModelPixelScale + ModelTiepoint) and EPSG from the first IFD.
pub(crate) fn read_georef<R: Read + Seek>(dec: &mut Decoder<R>) -> Result<Georef, IoError> {
    if dec
        .find_tag(Tag::ModelTransformationTag)
        .map_err(tiff_err)?
        .is_some()
    {
        return Err(IoError::Tiff(
            "ModelTransformationTag present: only north-up ModelPixelScale is supported".into(),
        ));
    }
    let scale = dec
        .get_tag_f64_vec(Tag::ModelPixelScaleTag)
        .map_err(tiff_err)?;
    let tie = dec
        .get_tag_f64_vec(Tag::ModelTiepointTag)
        .map_err(tiff_err)?;
    if scale.len() < 2 || tie.len() < 6 {
        return Err(IoError::Tiff(
            "ModelPixelScale or ModelTiepoint too short".into(),
        ));
    }
    let (pixel_x, pixel_y) = (scale[0], scale[1]);
    if !(pixel_x > 0.0 && pixel_y > 0.0) {
        return Err(IoError::Tiff(
            "non-positive pixel size; only north-up rasters are supported".into(),
        ));
    }
    // Tiepoint (i, j) in raster space maps to (x, y) in CRS space; x grows east, y shrinks south.
    let origin_x = tie[3] - tie[0] * pixel_x;
    let origin_y = tie[4] + tie[1] * pixel_y;
    Ok(Georef {
        epsg: read_epsg(dec)?,
        origin_x,
        origin_y,
        pixel_x,
        pixel_y,
    })
}

fn to_f32(v: DecodingResult) -> Vec<f32> {
    match v {
        DecodingResult::U8(v) => v.into_iter().map(f32::from).collect(),
        DecodingResult::U16(v) => v.into_iter().map(f32::from).collect(),
        DecodingResult::U32(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::U64(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I8(v) => v.into_iter().map(f32::from).collect(),
        DecodingResult::I16(v) => v.into_iter().map(f32::from).collect(),
        DecodingResult::I32(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I64(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::F32(v) => v,
        DecodingResult::F64(v) => v.into_iter().map(|x| x as f32).collect(),
    }
}

/// Clipped pixel bounds `[x0, x1) x [y0, y1)` in raster coordinates.
#[derive(Clone, Copy)]
struct Bounds {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

/// Copy the overlap of one decoded chunk (tile or strip) into one band of the output window.
/// `src` is `dw x dh` pixels with `spp` interleaved samples; `sample` selects the band in `src`.
#[allow(clippy::too_many_arguments)]
fn copy_chunk(
    src: &[f32],
    (dw, dh, spp, sample): (usize, usize, usize, usize),
    (chunk_x, chunk_y): (usize, usize),
    win: Bounds,
    out_w: usize,
    dst: &mut [f32],
) {
    let xa = chunk_x.max(win.x0);
    let xb = (chunk_x + dw).min(win.x1);
    let ya = chunk_y.max(win.y0);
    let yb = (chunk_y + dh).min(win.y1);
    for y in ya..yb {
        let ly = y - chunk_y;
        for x in xa..xb {
            let lx = x - chunk_x;
            dst[(y - win.y0) * out_w + (x - win.x0)] = src[(ly * dw + lx) * spp + sample];
        }
    }
}

/// Read `window` from one COG, returning the selected 0-based `bands` as CHW f32.
///
/// Only the tiles (or strips) intersecting the window are decoded, so only their byte ranges are
/// fetched. The window is clipped to the raster extent; the returned chip reports the clipped
/// size, and its georef is the top-left corner of the clipped window.
pub fn read_window(href: &str, window: PixelWindow, bands: &[usize]) -> Result<Chip, IoError> {
    read_window_counted(href, window, bands).map(|(chip, _, _)| chip)
}

/// As [`read_window`], also returning the (requests, bytes) fetched from the network.
fn read_window_counted(
    href: &str,
    window: PixelWindow,
    bands: &[usize],
) -> Result<(Chip, u64, u64), IoError> {
    if bands.is_empty() {
        return Err(IoError::Shape("no bands requested"));
    }
    if window.w == 0 || window.h == 0 {
        return Err(IoError::Shape("empty window"));
    }
    let mut reader = RangeReader::new(href)?;
    let chip = {
        let mut dec = Decoder::new(&mut reader).map_err(tiff_err)?;
        let (width, height) = dec.dimensions().map_err(tiff_err)?;
        let (width, height) = (width as usize, height as usize);
        let georef = read_georef(&mut dec)?;
        let spp = dec
            .find_tag_unsigned::<u16>(Tag::SamplesPerPixel)
            .map_err(tiff_err)?
            .unwrap_or(1) as usize;
        let planar = dec
            .find_tag_unsigned::<u16>(Tag::PlanarConfiguration)
            .map_err(tiff_err)?
            .unwrap_or(1);
        if bands.iter().any(|&b| b >= spp) {
            return Err(IoError::Shape("band index out of range for this raster"));
        }
        let (x0, y0) = (window.x0 as usize, window.y0 as usize);
        if x0 >= width || y0 >= height {
            return Err(IoError::Shape("window starts outside the raster"));
        }
        let win = Bounds {
            x0,
            y0,
            x1: (x0 + window.w as usize).min(width),
            y1: (y0 + window.h as usize).min(height),
        };
        let (w, h) = (win.x1 - win.x0, win.y1 - win.y0);

        let (cw, ch) = dec.chunk_dimensions();
        let (cw, ch) = (cw as usize, ch as usize);
        let across = width.div_ceil(cw);
        let down = height.div_ceil(ch);
        let per_plane = across * down;

        let nb = bands.len();
        let mut out = vec![0f32; nb * h * w];
        for tr in (win.y0 / ch)..=((win.y1 - 1) / ch) {
            for tc in (win.x0 / cw)..=((win.x1 - 1) / cw) {
                let tile = tr * across + tc;
                let origin = (tc * cw, tr * ch);
                if planar == 2 {
                    // Separate planes: one chunk per band.
                    for (bi, &b) in bands.iter().enumerate() {
                        let idx = (b * per_plane + tile) as u32;
                        let (dw, dh) = dec.chunk_data_dimensions(idx);
                        let data = to_f32(dec.read_chunk(idx).map_err(tiff_err)?);
                        let dst = &mut out[bi * h * w..(bi + 1) * h * w];
                        copy_chunk(&data, (dw as usize, dh as usize, 1, 0), origin, win, w, dst);
                    }
                } else {
                    // Interleaved: one chunk holds every sample; decode it once.
                    let (dw, dh) = dec.chunk_data_dimensions(tile as u32);
                    let data = to_f32(dec.read_chunk(tile as u32).map_err(tiff_err)?);
                    for (bi, &b) in bands.iter().enumerate() {
                        let dst = &mut out[bi * h * w..(bi + 1) * h * w];
                        copy_chunk(
                            &data,
                            (dw as usize, dh as usize, spp, b),
                            origin,
                            win,
                            w,
                            dst,
                        );
                    }
                }
            }
        }

        Chip {
            bands: nb,
            h,
            w,
            data: out,
            georef: Georef {
                origin_x: georef.origin_x + win.x0 as f64 * georef.pixel_x,
                origin_y: georef.origin_y - win.y0 as f64 * georef.pixel_y,
                ..georef
            },
        }
    };
    Ok((chip, reader.requests(), reader.bytes_fetched()))
}

/// Read one window from several single-band COGs (one href per band, e.g. Sentinel-2 B04, B03,
/// B02, B08) and stack them into one chip, in the order given. Each href contributes its first
/// band. All bands must share the same shape and georeference.
pub fn read_bands(hrefs: &[&str], window: PixelWindow) -> Result<Chip, IoError> {
    read_bands_counted(hrefs, window).map(|(chip, _, _)| chip)
}

fn read_bands_counted(hrefs: &[&str], window: PixelWindow) -> Result<(Chip, u64, u64), IoError> {
    if hrefs.is_empty() {
        return Err(IoError::Shape("no band hrefs given"));
    }
    let (mut requests, mut bytes) = (0u64, 0u64);
    let mut parts = Vec::with_capacity(hrefs.len());
    for href in hrefs {
        let (chip, r, b) = read_window_counted(href, window, &[0])?;
        requests += r;
        bytes += b;
        parts.push(chip);
    }
    let first = &parts[0];
    for p in &parts[1..] {
        if p.h != first.h || p.w != first.w {
            return Err(IoError::Shape("band windows differ in shape"));
        }
        if p.georef != first.georef {
            return Err(IoError::Shape("band windows differ in georeference"));
        }
    }
    let mut data = Vec::with_capacity(parts.len() * first.h * first.w);
    for p in &parts {
        data.extend_from_slice(&p.data);
    }
    let chip = Chip {
        bands: parts.len(),
        h: first.h,
        w: first.w,
        data,
        georef: first.georef.clone(),
    };
    Ok((chip, requests, bytes))
}

/// Convert a lon/lat bounding box `[min_lon, min_lat, max_lon, max_lat]` to a pixel window in a
/// raster with georeference `georef` and CRS `epsg` (WGS84 UTM only). The four corners are
/// projected and the enclosing pixel window is returned, clamped to non-negative indices.
pub fn bbox_to_window(
    georef: &Georef,
    epsg: u32,
    bbox_lonlat: [f64; 4],
) -> Result<PixelWindow, IoError> {
    if utm_zone(epsg).is_none() {
        return Err(IoError::Shape(
            "bbox_to_window supports only WGS84 UTM EPSG codes",
        ));
    }
    if let Some(e) = georef.epsg {
        if e != epsg {
            return Err(IoError::Shape("bbox EPSG differs from raster EPSG"));
        }
    }
    if !bbox_lonlat.iter().all(|v| v.is_finite()) {
        return Err(IoError::Shape("bbox has non-finite coordinates"));
    }
    let [min_lon, min_lat, max_lon, max_lat] = bbox_lonlat;
    let corners = [
        (min_lon, min_lat),
        (max_lon, min_lat),
        (min_lon, max_lat),
        (max_lon, max_lat),
    ];
    let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
    let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (lon, lat) in corners {
        let (x, y) = lonlat_to_utm(epsg, lon, lat);
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let col_min = ((min_x - georef.origin_x) / georef.pixel_x)
        .floor()
        .max(0.0);
    let col_max = ((max_x - georef.origin_x) / georef.pixel_x).ceil().max(0.0);
    let row_min = ((georef.origin_y - max_y) / georef.pixel_y)
        .floor()
        .max(0.0);
    let row_max = ((georef.origin_y - min_y) / georef.pixel_y).ceil().max(0.0);
    if col_max <= col_min || row_max <= row_min {
        return Err(IoError::Shape("bbox does not intersect the raster"));
    }
    Ok(PixelWindow {
        x0: col_min as u32,
        y0: row_min as u32,
        w: (col_max - col_min) as u32,
        h: (row_max - row_min) as u32,
    })
}

// ---------------------------------------------------------------------------------------------
// WGS84 UTM (Snyder, "Map Projections: A Working Manual", eqs. 8-9, 8-10, 8-17, 8-18, 3-21).
// ---------------------------------------------------------------------------------------------

const WGS84_A: f64 = 6_378_137.0;
const WGS84_F: f64 = 1.0 / 298.257_223_563;
const UTM_K0: f64 = 0.9996;
const UTM_FALSE_EASTING: f64 = 500_000.0;
const UTM_FALSE_NORTHING_SOUTH: f64 = 10_000_000.0;

/// Returns (zone, south) for WGS84 UTM EPSG codes 326xx (north) and 327xx (south).
fn utm_zone(epsg: u32) -> Option<(u32, bool)> {
    match epsg {
        32601..=32660 => Some((epsg - 32600, false)),
        32701..=32760 => Some((epsg - 32700, true)),
        _ => None,
    }
}

fn utm_params() -> (f64, f64) {
    let e2 = WGS84_F * (2.0 - WGS84_F);
    let ep2 = e2 / (1.0 - e2);
    (e2, ep2)
}

/// Project WGS84 lon/lat (degrees) to UTM easting/northing (metres) for an EPSG code in
/// 326xx (north) or 327xx (south). Returns `(NAN, NAN)` for any other code.
pub fn lonlat_to_utm(epsg: u32, lon: f64, lat: f64) -> (f64, f64) {
    let Some((zone, south)) = utm_zone(epsg) else {
        return (f64::NAN, f64::NAN);
    };
    let (e2, ep2) = utm_params();
    let a = WGS84_A;
    let lon0 = (zone as f64 * 6.0 - 183.0).to_radians();
    let phi = lat.to_radians();
    let lam = lon.to_radians();

    let sin_phi = phi.sin();
    let cos_phi = phi.cos();
    let tan_phi = phi.tan();
    let n = a / (1.0 - e2 * sin_phi * sin_phi).sqrt();
    let t = tan_phi * tan_phi;
    let c = ep2 * cos_phi * cos_phi;
    let big_a = (lam - lon0) * cos_phi;

    let m = a
        * ((1.0 - e2 / 4.0 - 3.0 * e2 * e2 / 64.0 - 5.0 * e2.powi(3) / 256.0) * phi
            - (3.0 * e2 / 8.0 + 3.0 * e2 * e2 / 32.0 + 45.0 * e2.powi(3) / 1024.0)
                * (2.0 * phi).sin()
            + (15.0 * e2 * e2 / 256.0 + 45.0 * e2.powi(3) / 1024.0) * (4.0 * phi).sin()
            - (35.0 * e2.powi(3) / 3072.0) * (6.0 * phi).sin());

    let a2 = big_a * big_a;
    let a3 = a2 * big_a;
    let a4 = a2 * a2;
    let a5 = a4 * big_a;
    let a6 = a3 * a3;

    let x = UTM_K0
        * n
        * (big_a
            + (1.0 - t + c) * a3 / 6.0
            + (5.0 - 18.0 * t + t * t + 72.0 * c - 58.0 * ep2) * a5 / 120.0)
        + UTM_FALSE_EASTING;
    let y = UTM_K0
        * (m + n
            * tan_phi
            * (a2 / 2.0
                + (5.0 - t + 9.0 * c + 4.0 * c * c) * a4 / 24.0
                + (61.0 - 58.0 * t + t * t + 600.0 * c - 330.0 * ep2) * a6 / 720.0))
        + if south { UTM_FALSE_NORTHING_SOUTH } else { 0.0 };
    (x, y)
}

/// Inverse of [`lonlat_to_utm`]: UTM (easting, northing) to WGS84 (lon, lat) in degrees.
#[cfg_attr(not(test), allow(dead_code))]
fn utm_to_lonlat(epsg: u32, easting: f64, northing: f64) -> Option<(f64, f64)> {
    let (zone, south) = utm_zone(epsg)?;
    let (e2, ep2) = utm_params();
    let a = WGS84_A;
    let lon0 = (zone as f64 * 6.0 - 183.0).to_radians();
    let x = easting - UTM_FALSE_EASTING;
    let y = northing - if south { UTM_FALSE_NORTHING_SOUTH } else { 0.0 };

    let e1 = (1.0 - (1.0 - e2).sqrt()) / (1.0 + (1.0 - e2).sqrt());
    let m1 = y / UTM_K0;
    let mu = m1 / (a * (1.0 - e2 / 4.0 - 3.0 * e2 * e2 / 64.0 - 5.0 * e2.powi(3) / 256.0));
    let phi1 = mu
        + (3.0 * e1 / 2.0 - 27.0 * e1.powi(3) / 32.0) * (2.0 * mu).sin()
        + (21.0 * e1 * e1 / 16.0 - 55.0 * e1.powi(4) / 32.0) * (4.0 * mu).sin()
        + (151.0 * e1.powi(3) / 96.0) * (6.0 * mu).sin()
        + (1097.0 * e1.powi(4) / 512.0) * (8.0 * mu).sin();

    let sin1 = phi1.sin();
    let cos1 = phi1.cos();
    let tan1 = phi1.tan();
    let n1 = a / (1.0 - e2 * sin1 * sin1).sqrt();
    let r1 = a * (1.0 - e2) / (1.0 - e2 * sin1 * sin1).powf(1.5);
    let t1 = tan1 * tan1;
    let c1 = ep2 * cos1 * cos1;
    let d = x / (n1 * UTM_K0);

    let lat = phi1
        - (n1 * tan1 / r1)
            * (d * d / 2.0
                - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1 * c1 - 9.0 * ep2) * d.powi(4) / 24.0
                + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1 * t1 - 252.0 * ep2 - 3.0 * c1 * c1)
                    * d.powi(6)
                    / 720.0);
    let lon = lon0
        + (d - (1.0 + 2.0 * t1 + c1) * d.powi(3) / 6.0
            + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1 * c1 + 8.0 * ep2 + 24.0 * t1 * t1)
                * d.powi(5)
                / 120.0)
            / cos1;
    Some((lon.to_degrees(), lat.to_degrees()))
}

#[cfg(test)]
mod utm_tests {
    use super::*;

    #[test]
    fn utm_round_trip_and_sanity() {
        // Zone 55 south (EPSG 32755): central meridian 147 E. Point is 0.3 deg east of it.
        let (lon, lat) = (147.3, -42.9);
        let (e, n) = lonlat_to_utm(32755, lon, lat);
        // PROJ reference: (524492.131, 5250246.288).
        assert!(
            (e - 524_492.131).abs() < 0.01 && (n - 5_250_246.288).abs() < 0.01,
            "{e} {n}"
        );
        assert!(
            (e - 500_000.0).abs() < 100_000.0,
            "easting {e} not within 100 km of 500000"
        );
        assert!(
            n > 5_000_000.0 && n < 5_500_000.0,
            "southern northing {n} out of range"
        );
        let (lon2, lat2) = utm_to_lonlat(32755, e, n).unwrap();
        assert!((lon2 - lon).abs() < 1e-8, "lon round trip {lon2} vs {lon}");
        assert!((lat2 - lat).abs() < 1e-8, "lat round trip {lat2} vs {lat}");

        // Exactly on the central meridian at the equator: easting is the false easting and
        // northing is zero (north zone).
        let (e0, n0) = lonlat_to_utm(32633, 15.0, 0.0);
        assert!(
            (e0 - 500_000.0).abs() < 1e-6,
            "central meridian easting {e0}"
        );
        assert!(n0.abs() < 1e-6, "equator northing {n0}");

        // Northern zone round trip (Berlin-ish).
        let (e, n) = lonlat_to_utm(32633, 13.4, 52.5);
        // Reference values from pyproj (PROJ), checked in a scratch venv, not a crate dependency.
        assert!(
            (e - 391_390.731).abs() < 0.01 && (n - 5_817_855.241).abs() < 0.01,
            "{e} {n}"
        );
        let (lon2, lat2) = utm_to_lonlat(32633, e, n).unwrap();
        assert!((lon2 - 13.4).abs() < 1e-8 && (lat2 - 52.5).abs() < 1e-8);

        // Unsupported CRS yields NaN, not a bogus coordinate.
        let (ex, _) = lonlat_to_utm(4326, lon, lat);
        assert!(ex.is_nan());
    }
}

#[cfg(test)]
mod net_tests {
    use super::*;
    use crate::io::stac::StacSearch;

    /// Live check: Element84 Earth Search -> first Sentinel-2 L2A item -> stream a 128x128 window of
    /// B04, B03, B02, B08 from sentinel-cogs. Needs network access and TLS trust for both hosts.
    #[test]
    #[ignore = "network: earth-search.aws.element84.com and sentinel-cogs S3"]
    fn sentinel2_stac_then_read_bands() {
        let search = StacSearch {
            api: "https://earth-search.aws.element84.com/v1".into(),
            collections: vec!["sentinel-2-l2a".into()],
            bbox: [147.2, -43.0, 147.4, -42.8],
            datetime: "2024-06-01T00:00:00Z/2024-08-31T23:59:59Z".into(),
            limit: 3,
        };
        let items = search.search().expect("STAC search");
        assert!(!items.is_empty(), "STAC search returned no items");
        let item = &items[0];

        // Earth Search v1 keys bands by common name (blue, green, red, nir); accept B0x keys too.
        let pick = |b: &str, common: &str| -> String {
            item.assets
                .get(b)
                .or_else(|| item.assets.get(common))
                .unwrap_or_else(|| panic!("item {} has no {b}/{common} asset", item.id))
                .clone()
        };
        let hrefs = [
            pick("B04", "red"),
            pick("B03", "green"),
            pick("B02", "blue"),
            pick("B08", "nir"),
        ];
        let refs: Vec<&str> = hrefs.iter().map(|s| s.as_str()).collect();

        // Window: top-left of the bbox in the first band's CRS, 128 x 128 pixels.
        let (georef, epsg) = {
            let mut r = RangeReader::new(&hrefs[0]).expect("open B04");
            let mut dec = Decoder::new(&mut r).expect("tiff header");
            let g = read_georef(&mut dec).expect("georef");
            let epsg = g.epsg.expect("EPSG in GeoKeyDirectory");
            (g, epsg)
        };
        let bbox_win = bbox_to_window(&georef, epsg, search.bbox).expect("bbox_to_window");
        let window = PixelWindow {
            x0: bbox_win.x0,
            y0: bbox_win.y0,
            w: 128,
            h: 128,
        };

        let (chip, requests, bytes) = read_bands_counted(&refs, window).expect("read_bands");
        println!(
            "item {} window {:?} requests={} bytes={}",
            item.id, window, requests, bytes
        );
        assert_eq!((chip.bands, chip.h, chip.w), (4, 128, 128));
        assert_eq!(chip.data.len(), 4 * 128 * 128);
        assert!(chip.data.iter().any(|v| *v != 0.0), "all values are zero");
    }
}

#[cfg(test)]
mod local_tests {
    use super::*;
    use crate::io::geotiff::write_chip;
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::path::PathBuf;

    /// Serve `files` over HTTP on 127.0.0.1 with `Range` support. Returns the base URL.
    fn serve(files: HashMap<String, Vec<u8>>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut sock) = stream else { continue };
                let mut reader = BufReader::new(sock.try_clone().unwrap());
                let mut request_line = String::new();
                reader.read_line(&mut request_line).unwrap();
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .trim_start_matches('/')
                    .to_string();
                let mut range = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        let (a, b) = v.trim().split_once('-').unwrap();
                        range = Some((a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()));
                    }
                }
                let Some(data) = files.get(&path) else {
                    let _ = sock.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                    continue;
                };
                let total = data.len();
                let resp = match range {
                    Some((a, b)) => {
                        let b = b.min(total - 1);
                        let body = &data[a..=b];
                        let mut r = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {a}-{b}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                        .into_bytes();
                        r.extend_from_slice(body);
                        r
                    }
                    None => {
                        let mut r = format!("HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n").into_bytes();
                        r.extend_from_slice(data);
                        r
                    }
                };
                let _ = sock.write_all(&resp);
            }
        });
        base
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("eofold-cog-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn sample_georef() -> Georef {
        Georef {
            epsg: Some(32755),
            origin_x: 399_960.0,
            origin_y: 5_300_020.0,
            pixel_x: 10.0,
            pixel_y: 10.0,
        }
    }

    #[test]
    fn range_reader_counts_and_seeks() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        let base = serve(HashMap::from([("blob".to_string(), data.clone())]));
        let mut r = RangeReader::new(&format!("{base}/blob")).unwrap();
        assert_eq!(r.content_len(), 1000);
        assert_eq!(r.requests(), 1);
        r.seek(SeekFrom::Start(990)).unwrap();
        let mut tail = Vec::new();
        r.read_to_end(&mut tail).unwrap();
        assert_eq!(tail, &data[990..]);
        // Still inside the one cached 256 KiB block: no new requests.
        assert_eq!(r.requests(), 1);
        assert_eq!(r.bytes_fetched(), 1000);
    }

    #[test]
    fn read_window_and_read_bands_match_source() {
        let dir = temp_dir("window");
        let (nb, h, w) = (4usize, 40usize, 50usize);
        let data: Vec<f32> = (0..nb * h * w).map(|i| (i as f32) * 0.25 + 1.0).collect();
        let chip = Chip {
            bands: nb,
            h,
            w,
            data: data.clone(),
            georef: sample_georef(),
        };
        let path = dir.join("multi.tif");
        write_chip(&path, &chip).unwrap();
        let base = serve(HashMap::from([(
            "multi.tif".to_string(),
            std::fs::read(&path).unwrap(),
        )]));
        let url = format!("{base}/multi.tif");

        // Interleaved multi-band file: select bands 3 and 0 out of order.
        let win = PixelWindow {
            x0: 10,
            y0: 7,
            w: 20,
            h: 12,
        };
        let out = read_window(&url, win, &[3, 0]).unwrap();
        assert_eq!((out.bands, out.h, out.w), (2, 12, 20));
        for (bi, &b) in [3usize, 0].iter().enumerate() {
            for y in 0..12 {
                for x in 0..20 {
                    assert_eq!(
                        out.data[(bi * 12 + y) * 20 + x],
                        data[(b * h + 7 + y) * w + 10 + x]
                    );
                }
            }
        }
        assert_eq!(out.georef.origin_x, 399_960.0 + 10.0 * 10.0);
        assert_eq!(out.georef.origin_y, 5_300_020.0 - 7.0 * 10.0);

        // Window past the raster edge is clipped to the raster extent.
        let clip = read_window(
            &url,
            PixelWindow {
                x0: 45,
                y0: 35,
                w: 128,
                h: 128,
            },
            &[0],
        )
        .unwrap();
        assert_eq!((clip.h, clip.w), (5, 5));

        // Band index out of range is a shape error, not a panic.
        assert!(matches!(
            read_window(&url, win, &[4]),
            Err(IoError::Shape(_))
        ));

        // Stacking single-band files: each href contributes its first band.
        let mut hrefs = Vec::new();
        let mut files = HashMap::new();
        for b in 0..3usize {
            let one = Chip {
                bands: 1,
                h,
                w,
                data: data[b * h * w..(b + 1) * h * w].to_vec(),
                georef: sample_georef(),
            };
            let p = dir.join(format!("band{b}.tif"));
            write_chip(&p, &one).unwrap();
            files.insert(format!("band{b}.tif"), std::fs::read(&p).unwrap());
            hrefs.push(format!("band{b}.tif"));
        }
        let file_bytes: u64 = files.values().map(|v| v.len() as u64).sum();
        let base = serve(files);
        let urls: Vec<String> = hrefs.iter().map(|h| format!("{base}/{h}")).collect();
        let refs: Vec<&str> = urls.iter().map(|s| s.as_str()).collect();
        let (stacked, requests, bytes) = read_bands_counted(&refs, win).unwrap();
        assert_eq!((stacked.bands, stacked.h, stacked.w), (3, 12, 20));
        for b in 0..3usize {
            for y in 0..12 {
                for x in 0..20 {
                    assert_eq!(
                        stacked.data[(b * 12 + y) * 20 + x],
                        data[(b * h + 7 + y) * w + 10 + x]
                    );
                }
            }
        }
        // Each small file fits in one block, so one request per band.
        assert_eq!(requests, 3);
        assert_eq!(bytes, file_bytes);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn bbox_to_window_covers_projected_corners() {
        let g = sample_georef();
        let bbox = [147.25, -42.95, 147.35, -42.85];
        let win = bbox_to_window(&g, 32755, bbox).unwrap();
        let (mut minx, mut maxx, mut miny, mut maxy) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for (lon, lat) in [
            (bbox[0], bbox[1]),
            (bbox[2], bbox[1]),
            (bbox[0], bbox[3]),
            (bbox[2], bbox[3]),
        ] {
            let (x, y) = lonlat_to_utm(32755, lon, lat);
            minx = minx.min(x);
            maxx = maxx.max(x);
            miny = miny.min(y);
            maxy = maxy.max(y);
        }
        let left = g.origin_x + win.x0 as f64 * g.pixel_x;
        let right = g.origin_x + (win.x0 + win.w) as f64 * g.pixel_x;
        let top = g.origin_y - win.y0 as f64 * g.pixel_y;
        let bottom = g.origin_y - (win.y0 + win.h) as f64 * g.pixel_y;
        assert!(left <= minx && right >= maxx && bottom <= miny && top >= maxy);
        // Tight: within two pixels on each side.
        assert!(
            minx - left < 20.0 && right - maxx < 20.0 && top - maxy < 20.0 && miny - bottom < 20.0
        );

        // A bbox entirely off the raster to the west is an error.
        assert!(bbox_to_window(&g, 32755, [100.0, -43.0, 100.1, -42.9]).is_err());
        // Non-UTM CRS is rejected.
        assert!(matches!(
            bbox_to_window(&g, 4326, bbox),
            Err(IoError::Shape(_))
        ));
    }
}
