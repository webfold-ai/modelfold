//! Streaming COG reads. Placeholder types; full implementation follows.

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
