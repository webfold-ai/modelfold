//! Earth-observation I/O: STAC search (`stac`), streaming Cloud-Optimized GeoTIFF reads over
//! HTTP range requests (`cog`), and GeoTIFF writes for raster output (`geotiff`).

use std::fmt;

pub mod cog;
pub mod geotiff;
pub mod stac;

/// Error type shared by the io submodules.
#[derive(Debug, Clone, PartialEq)]
pub enum IoError {
    /// Transport or HTTP status failure (STAC POST, COG range GET).
    Http(String),
    /// JSON encode or decode failure.
    Json(String),
    /// TIFF decode/encode failure, malformed GeoTIFF tags, or file I/O.
    Tiff(String),
    /// Shape, index or georeference mismatch between inputs.
    Shape(&'static str),
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IoError::Http(m) => write!(f, "http error: {m}"),
            IoError::Json(m) => write!(f, "json error: {m}"),
            IoError::Tiff(m) => write!(f, "tiff error: {m}"),
            IoError::Shape(m) => write!(f, "shape error: {m}"),
        }
    }
}

impl std::error::Error for IoError {}
