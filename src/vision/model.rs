//! Model-neutral request, result, and inference interfaces for vision products.

use super::depth::DepthUnit;
use super::geometry::Rect;
use super::observation::{AttributeValue, DenseDepth, Mask, Observation};

/// A validated, borrowed view of interleaved image bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ImageView<'a> {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Number of interleaved channels per pixel.
    pub channels: u8,
    /// Number of bytes between adjacent row starts.
    pub stride: usize,
    /// Borrowed image storage.
    pub data: &'a [u8],
}

impl<'a> ImageView<'a> {
    /// Constructs and validates an image view.
    pub fn new(
        width: u32,
        height: u32,
        channels: u8,
        stride: usize,
        data: &'a [u8],
    ) -> Result<Self, ImageViewError> {
        let image = Self {
            width,
            height,
            channels,
            stride,
            data,
        };
        image.validate()?;
        Ok(image)
    }

    /// Validates dimensions, row layout, arithmetic, and accessible storage.
    pub fn validate(&self) -> Result<(), ImageViewError> {
        if self.width == 0 || self.height == 0 {
            return Err(ImageViewError::EmptyImage);
        }
        if self.channels == 0 {
            return Err(ImageViewError::ZeroChannels);
        }

        let row_bytes = usize::try_from(self.width)
            .ok()
            .and_then(|width| width.checked_mul(usize::from(self.channels)))
            .ok_or(ImageViewError::LayoutOverflow)?;
        if self.stride < row_bytes {
            return Err(ImageViewError::StrideTooSmall {
                minimum: row_bytes,
                actual: self.stride,
            });
        }

        let preceding_rows = usize::try_from(self.height - 1)
            .ok()
            .and_then(|height| height.checked_mul(self.stride))
            .ok_or(ImageViewError::LayoutOverflow)?;
        let required = preceding_rows
            .checked_add(row_bytes)
            .ok_or(ImageViewError::LayoutOverflow)?;
        if self.data.len() < required {
            return Err(ImageViewError::DataTooShort {
                required,
                actual: self.data.len(),
            });
        }
        Ok(())
    }
}

/// Why a borrowed image view is invalid.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImageViewError {
    /// Width and height must both be nonzero.
    EmptyImage,
    /// At least one channel is required.
    ZeroChannels,
    /// Width, channels, height, or stride overflowed addressable storage arithmetic.
    LayoutOverflow,
    /// A row cannot contain all declared pixels.
    StrideTooSmall {
        /// Minimum valid row stride.
        minimum: usize,
        /// Supplied row stride.
        actual: usize,
    },
    /// The final declared pixel is outside the borrowed storage.
    DataTooShort {
        /// Minimum required byte length.
        required: usize,
        /// Supplied byte length.
        actual: usize,
    },
}

/// A labelled point prompt for foreground or background guidance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointPrompt {
    /// Horizontal image coordinate.
    pub x: f32,
    /// Vertical image coordinate.
    pub y: f32,
    /// Whether the point identifies foreground.
    pub foreground: bool,
}

/// Model-neutral guidance for prompted segmentation.
#[derive(Clone, Debug, PartialEq)]
pub enum Prompt {
    /// A foreground or background point.
    Point(PointPrompt),
    /// An axis-aligned region of interest.
    Box(Rect),
    /// A prior mask in source-image coordinates.
    Mask(Mask),
    /// Free-form textual guidance.
    Text(String),
}

/// Input to an unprompted detector.
#[derive(Clone, Copy, Debug)]
pub struct DetectionRequest<'a> {
    /// Validated source image.
    pub image: ImageView<'a>,
    /// Optional model-score cutoff.
    pub score_threshold: Option<f32>,
}

/// Input to a prompted segmenter.
#[derive(Clone, Copy, Debug)]
pub struct SegmentationRequest<'a> {
    /// Validated source image.
    pub image: ImageView<'a>,
    /// Ordered prompts interpreted together.
    pub prompts: &'a [Prompt],
}

/// Input for products operating on selected image regions.
#[derive(Clone, Copy, Debug)]
pub struct RegionRequest<'a> {
    /// Validated source image.
    pub image: ImageView<'a>,
    /// Regions to process in input order; empty means the whole image.
    pub regions: &'a [Rect],
}

/// A feature vector and the region from which it was produced.
#[derive(Clone, Debug, PartialEq)]
pub struct Embedding {
    /// Source region, or `None` for the whole image.
    pub region: Option<Rect>,
    /// Dense model-neutral feature values.
    pub values: Vec<f32>,
}

/// Recognized text aligned to an image region.
#[derive(Clone, Debug, PartialEq)]
pub struct TextRecognition {
    /// Region that was recognized.
    pub region: Rect,
    /// Recognized text.
    pub text: String,
    /// Optional recognition confidence.
    pub score: Option<f32>,
}

/// Predicted attributes aligned to an optional image region.
#[derive(Clone, Debug, PartialEq)]
pub struct AttributePrediction {
    /// Source region, or `None` for the whole image.
    pub region: Option<Rect>,
    /// Ordered attribute name/value pairs.
    pub attributes: Vec<(String, AttributeValue)>,
}

/// A presentation-attack or liveness prediction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LivenessPrediction {
    /// Source region, or `None` for the whole image.
    pub region: Option<Rect>,
    /// Whether the subject was classified as live.
    pub is_live: bool,
    /// Optional liveness confidence.
    pub score: Option<f32>,
}

/// Dense depth and its physical or model-relative unit.
#[derive(Clone, Debug, PartialEq)]
pub struct DepthEstimate {
    /// Dense depth samples and their stored-value scale.
    pub depth: DenseDepth,
    /// Unit obtained after applying `depth.scale`.
    pub unit: DepthUnit,
}

/// Produces object, face, landmark, or other spatial observations.
pub trait Detector {
    /// Backend-specific failure type.
    type Error;

    /// Detects observations in one image.
    fn detect(&self, request: DetectionRequest<'_>) -> Result<Vec<Observation>, Self::Error>;
}

/// Produces masks or related observations from image prompts.
pub trait PromptedSegmenter {
    /// Backend-specific failure type.
    type Error;

    /// Segments one image from ordered prompts.
    fn segment(&self, request: SegmentationRequest<'_>) -> Result<Vec<Observation>, Self::Error>;
}

/// Produces comparable feature vectors for images or selected regions.
pub trait Embedder {
    /// Backend-specific failure type.
    type Error;

    /// Embeds the requested regions in input order.
    fn embed(&self, request: RegionRequest<'_>) -> Result<Vec<Embedding>, Self::Error>;
}

/// Estimates dense depth from an image.
pub trait DepthEstimator {
    /// Backend-specific failure type.
    type Error;

    /// Estimates one dense depth map.
    fn estimate_depth(&self, image: ImageView<'_>) -> Result<DepthEstimate, Self::Error>;
}

/// Locates regions containing text.
pub trait TextDetector {
    /// Backend-specific failure type.
    type Error;

    /// Detects text regions as spatial observations.
    fn detect_text(&self, request: DetectionRequest<'_>) -> Result<Vec<Observation>, Self::Error>;
}

/// Recognizes text in selected image regions.
pub trait TextRecognizer {
    /// Backend-specific failure type.
    type Error;

    /// Recognizes requested regions in input order.
    fn recognize_text(
        &self,
        request: RegionRequest<'_>,
    ) -> Result<Vec<TextRecognition>, Self::Error>;
}

/// Predicts named properties for an image or selected regions.
pub trait AttributePredictor {
    /// Backend-specific failure type.
    type Error;

    /// Predicts attributes for requested regions in input order.
    fn predict_attributes(
        &self,
        request: RegionRequest<'_>,
    ) -> Result<Vec<AttributePrediction>, Self::Error>;
}

/// Predicts whether subjects are live rather than presentation attacks.
pub trait LivenessPredictor {
    /// Backend-specific failure type.
    type Error;

    /// Predicts liveness for requested regions in input order.
    fn predict_liveness(
        &self,
        request: RegionRequest<'_>,
    ) -> Result<Vec<LivenessPrediction>, Self::Error>;
}

/// Failure from an embedding metric or normalization operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmbeddingError {
    /// The compared embeddings have different dimensions.
    DimensionMismatch,
    /// At least one component is NaN or infinite.
    NonFinite,
    /// At least one embedding has zero Euclidean norm.
    ZeroNorm,
}

/// Computes cosine similarity in `O(d)` time and `O(1)` auxiliary space.
///
/// Empty and zero vectors return [`EmbeddingError::ZeroNorm`].
pub fn cosine_similarity(left: &[f32], right: &[f32]) -> Result<f32, EmbeddingError> {
    if left.len() != right.len() {
        return Err(EmbeddingError::DimensionMismatch);
    }

    let mut dot = 0.0_f64;
    let mut left_squared = 0.0_f64;
    let mut right_squared = 0.0_f64;
    for (&left_value, &right_value) in left.iter().zip(right) {
        if !left_value.is_finite() || !right_value.is_finite() {
            return Err(EmbeddingError::NonFinite);
        }
        let left_value = f64::from(left_value);
        let right_value = f64::from(right_value);
        dot += left_value * right_value;
        left_squared += left_value * left_value;
        right_squared += right_value * right_value;
    }
    if left_squared == 0.0 || right_squared == 0.0 {
        return Err(EmbeddingError::ZeroNorm);
    }
    Ok((dot / (left_squared.sqrt() * right_squared.sqrt())) as f32)
}

/// Returns an L2-normalized copy in `O(d)` time and `O(d)` output space.
///
/// Empty and zero vectors return [`EmbeddingError::ZeroNorm`].
pub fn normalized_embedding(values: &[f32]) -> Result<Vec<f32>, EmbeddingError> {
    let mut squared_norm = 0.0_f64;
    for &value in values {
        if !value.is_finite() {
            return Err(EmbeddingError::NonFinite);
        }
        let value = f64::from(value);
        squared_norm += value * value;
    }
    if squared_norm == 0.0 {
        return Err(EmbeddingError::ZeroNorm);
    }
    let norm = squared_norm.sqrt();
    Ok(values
        .iter()
        .map(|&value| (f64::from(value) / norm) as f32)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::{
        cosine_similarity, normalized_embedding, EmbeddingError, ImageView, ImageViewError,
    };

    #[test]
    fn image_view_accepts_padding_without_requiring_trailing_padding() {
        let data = [0_u8; 14];
        let image = ImageView::new(2, 2, 3, 8, &data).unwrap();
        assert_eq!(image.data.len(), 14);
        assert_eq!(image.validate(), Ok(()));
    }

    #[test]
    fn image_view_rejects_invalid_layouts() {
        assert_eq!(
            ImageView::new(0, 1, 3, 3, &[0; 3]),
            Err(ImageViewError::EmptyImage)
        );
        assert_eq!(
            ImageView::new(1, 1, 0, 1, &[0]),
            Err(ImageViewError::ZeroChannels)
        );
        assert_eq!(
            ImageView::new(2, 1, 3, 5, &[0; 6]),
            Err(ImageViewError::StrideTooSmall {
                minimum: 6,
                actual: 5,
            })
        );
        assert_eq!(
            ImageView::new(2, 2, 3, 8, &[0; 13]),
            Err(ImageViewError::DataTooShort {
                required: 14,
                actual: 13,
            })
        );
    }

    #[test]
    fn embedding_metrics_are_linear_and_numerically_defined() {
        assert!(
            (cosine_similarity(&[1.0, 0.0], &[1.0, 1.0]).unwrap()
                - std::f32::consts::FRAC_1_SQRT_2)
                .abs()
                < 1.0e-6
        );
        assert_eq!(
            cosine_similarity(&[1.0], &[1.0, 2.0]),
            Err(EmbeddingError::DimensionMismatch)
        );
        assert_eq!(
            cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]),
            Err(EmbeddingError::ZeroNorm)
        );
        assert_eq!(
            cosine_similarity(&[f32::NAN], &[1.0]),
            Err(EmbeddingError::NonFinite)
        );

        let normalized = normalized_embedding(&[3.0, 4.0]).unwrap();
        assert!((normalized[0] - 0.6).abs() < 1.0e-6);
        assert!((normalized[1] - 0.8).abs() < 1.0e-6);
        assert_eq!(normalized_embedding(&[]), Err(EmbeddingError::ZeroNorm));
    }
}
