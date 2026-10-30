//! Streaming Cloud-Optimized GeoTIFF reads. Only the tiles or strips that intersect a window are
//! fetched, using HTTP `Range` requests through [`RangeReader`].

use super::IoError;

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
            - (3.0 * e2 / 8.0 + 3.0 * e2 * e2 / 32.0 + 45.0 * e2.powi(3) / 1024.0) * (2.0 * phi).sin()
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
        assert!((e - 524_492.131).abs() < 0.01 && (n - 5_250_246.288).abs() < 0.01, "{e} {n}");
        assert!((e - 500_000.0).abs() < 100_000.0, "easting {e} not within 100 km of 500000");
        assert!(n > 5_000_000.0 && n < 5_500_000.0, "southern northing {n} out of range");
        let (lon2, lat2) = utm_to_lonlat(32755, e, n).unwrap();
        assert!((lon2 - lon).abs() < 1e-8, "lon round trip {lon2} vs {lon}");
        assert!((lat2 - lat).abs() < 1e-8, "lat round trip {lat2} vs {lat}");

        // Exactly on the central meridian at the equator: easting is the false easting and
        // northing is zero (north zone).
        let (e0, n0) = lonlat_to_utm(32633, 15.0, 0.0);
        assert!((e0 - 500_000.0).abs() < 1e-6, "central meridian easting {e0}");
        assert!(n0.abs() < 1e-6, "equator northing {n0}");

        // Northern zone round trip (Berlin-ish).
        let (e, n) = lonlat_to_utm(32633, 13.4, 52.5);
        // Reference values from pyproj (PROJ), checked in a scratch venv, not a crate dependency.
        assert!((e - 391_390.731).abs() < 0.01 && (n - 5_817_855.241).abs() < 0.01, "{e} {n}");
        let (lon2, lat2) = utm_to_lonlat(32633, e, n).unwrap();
        assert!((lon2 - 13.4).abs() < 1e-8 && (lat2 - 52.5).abs() < 1e-8);

        // Unsupported CRS yields NaN, not a bogus coordinate.
        let (ex, _) = lonlat_to_utm(4326, lon, lat);
        assert!(ex.is_nan());
    }
}
