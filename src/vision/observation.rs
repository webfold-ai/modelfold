//! Owned, model-neutral vision outputs.

use super::geometry::Rect;

/// A 2D point in source-frame coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point2 {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
}

/// A floating-point oriented rectangle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OrientedRect {
    /// Center x coordinate.
    pub center_x: f32,
    /// Center y coordinate.
    pub center_y: f32,
    /// Nonnegative width by convention.
    pub width: f32,
    /// Nonnegative height by convention.
    pub height: f32,
    /// Counter-clockwise rotation in radians.
    pub angle_radians: f32,
}

/// One foreground run in a compact mask, in row-major flattened coordinates.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MaskRun {
    /// First covered pixel index.
    pub start: u32,
    /// Number of covered pixels.
    pub len: u32,
}

/// Owned mask samples.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MaskData {
    /// Foreground-only row-major runs.
    Compact(Vec<MaskRun>),
    /// Dense row-major values with an explicit row stride.
    Dense {
        /// Number of bytes between row starts.
        stride: u32,
        /// Mask bytes; callers define whether these are binary, labels, or confidence bins.
        values: Vec<u8>,
    },
}

/// Mask dimensions, placement, and owned samples.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Mask {
    /// X coordinate of the mask origin in the source frame.
    pub x: i64,
    /// Y coordinate of the mask origin in the source frame.
    pub y: i64,
    /// Mask width in pixels.
    pub width: u32,
    /// Mask height in pixels.
    pub height: u32,
    /// Compact or dense mask data.
    pub data: MaskData,
}

/// A named or indexed 2D keypoint.
#[derive(Clone, Debug, PartialEq)]
pub struct Keypoint {
    /// Optional model-neutral keypoint label.
    pub label: Option<String>,
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
    /// Optional confidence score.
    pub score: Option<f32>,
    /// Optional visibility flag supplied by the model or dataset.
    pub visible: Option<bool>,
}

/// Dense row-major depth output.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseDepth {
    /// Depth-map width.
    pub width: u32,
    /// Depth-map height.
    pub height: u32,
    /// Number of scalar elements between row starts.
    pub stride: u32,
    /// Multiplicative conversion from stored values to source units.
    pub scale: f32,
    /// Owned row-major depth values.
    pub values: Vec<f32>,
}

/// One 3D point with optional confidence and color.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point3 {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
    /// Z coordinate.
    pub z: f32,
    /// Optional confidence score.
    pub score: Option<f32>,
    /// Optional RGB color.
    pub color: Option<[u8; 3]>,
}

/// Geometry carried by an observation.
#[derive(Clone, Debug, PartialEq)]
pub enum Geometry {
    /// Axis-aligned integer rectangle.
    Rect(Rect),
    /// Rotated floating-point rectangle.
    OrientedRect(OrientedRect),
    /// Compact or dense segmentation mask.
    Mask(Mask),
    /// Closed polygon outline (first point is not repeated at the end).
    Polygon(Vec<Point2>),
    /// Open polyline outline.
    Polyline(Vec<Point2>),
    /// Ordered pose, landmark, or corner keypoints.
    Keypoints(Vec<Keypoint>),
    /// Dense depth map.
    DenseDepth(DenseDepth),
    /// Unstructured 3D point cloud.
    PointCloud(Vec<Point3>),
}

impl Geometry {
    /// The axis-aligned rectangle when this geometry is a rect — `None` for every
    /// other kind. Rectangle-only evaluation (bbox IoU/AP/MOTA) filters on this.
    pub fn as_rect(&self) -> Option<Rect> {
        match self {
            Geometry::Rect(rect) => Some(*rect),
            _ => None,
        }
    }
}

/// An owned attribute value.
#[derive(Clone, Debug, PartialEq)]
pub enum AttributeValue {
    /// Boolean value.
    Bool(bool),
    /// Signed integer value.
    Integer(i64),
    /// Floating-point value.
    Float(f64),
    /// Text value.
    Text(String),
    /// Opaque bytes.
    Bytes(Vec<u8>),
}

/// Where an observation came from.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Provenance {
    /// Model or producer identifier.
    pub producer: Option<String>,
    /// Source stream, image, or asset identifier.
    pub source: Option<String>,
    /// Frame index when the source is ordered.
    pub frame_index: Option<u64>,
    /// Source timestamp in nanoseconds.
    pub timestamp_ns: Option<i64>,
}

/// One aligned, owned model output.
///
/// `geometries` permits a face or tracked pose to carry a rectangle and
/// landmarks together. Attributes are aligned pairs because this substrate
/// does not require keyed lookup or a hash table.
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    /// Observation-local identifier.
    pub id: Option<u64>,
    /// Cross-frame tracker identifier.
    pub track_id: Option<u64>,
    /// Model or dataset class identifier.
    pub class_id: Option<u32>,
    /// Optional class label, including OCR text when appropriate.
    pub class_label: Option<String>,
    /// Optional model confidence score.
    pub score: Option<f32>,
    /// One or more aligned geometric outputs.
    pub geometries: Vec<Geometry>,
    /// Optional dense feature vector.
    pub embedding: Vec<f32>,
    /// Ordered, owned metadata pairs.
    pub attributes: Vec<(String, AttributeValue)>,
    /// Source metadata.
    pub provenance: Provenance,
}

impl Observation {
    /// Creates an observation containing one geometry and no optional metadata.
    pub fn new(geometry: Geometry) -> Self {
        Self {
            id: None,
            track_id: None,
            class_id: None,
            class_label: None,
            score: None,
            geometries: vec![geometry],
            embedding: Vec::new(),
            attributes: Vec::new(),
            provenance: Provenance::default(),
        }
    }
}
