//! Model-neutral face analysis, gallery matching, quality, and privacy primitives.
//!
//! This module provides product orchestration around model traits; it does not provide or claim
//! any detector, embedding, attribute, or liveness model. Gallery search is deliberately exact:
//! verification is `O(templates * d)`, and identification is
//! `O(subjects * templates * d)` time with `O(subjects)` score storage.

use apeiron::map::hashtrinity::Table;

use super::geometry::Rect;
use super::model::{
    cosine_similarity, normalized_embedding, AttributePrediction, AttributePredictor,
    DetectionRequest, Detector, Embedder, EmbeddingError, ImageView, ImageViewError,
    LivenessPrediction, LivenessPredictor, RegionRequest,
};
use super::observation::{Geometry, Observation};

/// One enrolled identity and its normalized face templates.
#[derive(Clone, Debug, PartialEq)]
pub struct Subject {
    /// Exact, caller-supplied identity.
    pub id: String,
    /// Whether this identity participates in verification and identification.
    pub active: bool,
    /// L2-normalized templates, all with the gallery's embedding dimension.
    pub templates: Vec<Vec<f32>>,
}

/// How template scores are reduced to one subject score.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScoreAggregation {
    /// Highest similarity to any enrolled template.
    Best,
    /// Arithmetic mean similarity across all enrolled templates.
    Mean,
}

/// Failure from gallery configuration, enrollment, or matching.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GalleryError {
    /// Subject identifiers must not be empty.
    EmptySubjectId,
    /// At least one template must be allowed per subject.
    ZeroTemplateLimit,
    /// The subject already contains the configured maximum number of templates.
    TemplateLimitReached,
    /// The subject does not exist.
    SubjectNotFound,
    /// The subject is disabled.
    SubjectDisabled,
    /// The embedding dimension differs from the gallery dimension.
    DimensionMismatch {
        /// Required embedding width.
        expected: usize,
        /// Supplied embedding width.
        actual: usize,
    },
    /// An embedding contains NaN or infinity.
    NonFiniteEmbedding,
    /// An embedding is empty or has zero Euclidean norm.
    ZeroNormEmbedding,
    /// A caller-supplied decision threshold is NaN or infinite.
    NonFiniteThreshold,
}

impl From<EmbeddingError> for GalleryError {
    fn from(error: EmbeddingError) -> Self {
        match error {
            EmbeddingError::DimensionMismatch => GalleryError::DimensionMismatch {
                expected: 0,
                actual: 0,
            },
            EmbeddingError::NonFinite => GalleryError::NonFiniteEmbedding,
            EmbeddingError::ZeroNorm => GalleryError::ZeroNormEmbedding,
        }
    }
}

/// Verification result using a threshold calibrated and supplied by the caller.
#[derive(Clone, Debug, PartialEq)]
pub struct Verification {
    /// Exact enrolled subject identifier.
    pub subject_id: String,
    /// Aggregated cosine similarity.
    pub score: f32,
    /// Whether `score >= threshold`.
    pub accepted: bool,
}

/// One exact-gallery identification candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct Identification {
    /// Exact enrolled subject identifier.
    pub subject_id: String,
    /// Aggregated cosine similarity.
    pub score: f32,
}

/// Exact, in-memory face-template gallery.
///
/// Subject lookup is expected `O(1)` through [`Table::get_exact`]. Enrollment is `O(d)` plus
/// existing-subject template storage. Matching remains exhaustive and makes no ANN claim.
pub struct SubjectGallery {
    subjects: Table<String, Subject>,
    embedding_dimension: Option<usize>,
    template_limit: usize,
}

impl SubjectGallery {
    /// Creates an empty gallery with a per-subject template limit.
    pub fn new(template_limit: usize) -> Result<Self, GalleryError> {
        if template_limit == 0 {
            return Err(GalleryError::ZeroTemplateLimit);
        }
        Ok(Self {
            subjects: Table::new(),
            embedding_dimension: None,
            template_limit,
        })
    }

    /// Returns the number of stored subjects, including disabled subjects.
    pub fn len(&self) -> usize {
        self.subjects.len()
    }

    /// Returns whether no subjects are stored.
    pub fn is_empty(&self) -> bool {
        self.subjects.is_empty()
    }

    /// Returns the established embedding dimension, if any.
    pub fn embedding_dimension(&self) -> Option<usize> {
        self.embedding_dimension
    }

    /// Looks up a subject by exact identifier in expected `O(1)` time.
    pub fn subject(&self, id: &str) -> Option<&Subject> {
        self.subjects.get_exact(&id.to_string())
    }

    /// Normalizes and adds one template in `O(d)` time.
    pub fn enroll(&mut self, id: &str, embedding: &[f32]) -> Result<usize, GalleryError> {
        if id.is_empty() {
            return Err(GalleryError::EmptySubjectId);
        }
        self.validate_dimension(embedding.len())?;
        let normalized = normalized_embedding(embedding).map_err(GalleryError::from)?;
        let key = id.to_string();
        let mut subject = if self.subjects.get_exact(&key).is_some() {
            self.subjects
                .remove(&key)
                .expect("exactly located subject remains present")
        } else {
            Subject {
                id: key.clone(),
                active: true,
                templates: Vec::new(),
            }
        };
        if subject.templates.len() >= self.template_limit {
            self.subjects.put(key, subject);
            return Err(GalleryError::TemplateLimitReached);
        }
        subject.templates.push(normalized);
        let count = subject.templates.len();
        self.subjects.put(key, subject);
        self.embedding_dimension = Some(embedding.len());
        Ok(count)
    }

    /// Enables or disables a stored subject in expected `O(1)` time.
    pub fn set_active(&mut self, id: &str, active: bool) -> Result<(), GalleryError> {
        let key = id.to_string();
        if self.subjects.get_exact(&key).is_none() {
            return Err(GalleryError::SubjectNotFound);
        }
        let mut subject = self
            .subjects
            .remove(&key)
            .expect("exactly located subject remains present");
        subject.active = active;
        self.subjects.put(key, subject);
        Ok(())
    }

    /// Deletes a subject and its templates, returning whether it existed.
    pub fn delete(&mut self, id: &str) -> bool {
        let key = id.to_string();
        let removed = if self.subjects.get_exact(&key).is_some() {
            self.subjects
                .remove(&key)
                .expect("exactly located subject remains present");
            true
        } else {
            false
        };
        if removed && self.subjects.is_empty() {
            self.embedding_dimension = None;
        }
        removed
    }

    /// Deletes every subject and resets embedding dimension enforcement.
    pub fn clear(&mut self) {
        self.subjects = Table::new();
        self.embedding_dimension = None;
    }

    /// Verifies one normalized query against one active subject in `O(templates * d)` time.
    pub fn verify(
        &self,
        id: &str,
        query: &[f32],
        aggregation: ScoreAggregation,
        threshold: f32,
    ) -> Result<Verification, GalleryError> {
        if !threshold.is_finite() {
            return Err(GalleryError::NonFiniteThreshold);
        }
        let query = self.prepare_query(query)?;
        let subject = self.subject(id).ok_or(GalleryError::SubjectNotFound)?;
        if !subject.active {
            return Err(GalleryError::SubjectDisabled);
        }
        let score = aggregate_score(&subject.templates, &query, aggregation);
        Ok(Verification {
            subject_id: subject.id.clone(),
            score,
            accepted: score >= threshold,
        })
    }

    /// Exhaustively identifies the top `k` active subjects.
    ///
    /// Time is honestly `O(subjects * templates * d + subjects log subjects)` because every active
    /// template is compared and the subject scores are sorted. Ties use ascending exact subject ID,
    /// so output does not depend on table iteration order. Auxiliary storage is `O(subjects + d)`.
    pub fn identify(
        &self,
        query: &[f32],
        aggregation: ScoreAggregation,
        k: usize,
    ) -> Result<Vec<Identification>, GalleryError> {
        let query = self.prepare_query(query)?;
        let mut matches = Vec::new();
        for (_, subject) in self.subjects.iter() {
            if subject.active {
                matches.push(Identification {
                    subject_id: subject.id.clone(),
                    score: aggregate_score(&subject.templates, &query, aggregation),
                });
            }
        }
        matches.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.subject_id.cmp(&right.subject_id))
        });
        matches.truncate(k);
        Ok(matches)
    }

    fn validate_dimension(&self, actual: usize) -> Result<(), GalleryError> {
        if let Some(expected) = self.embedding_dimension {
            if actual != expected {
                return Err(GalleryError::DimensionMismatch { expected, actual });
            }
        }
        Ok(())
    }

    fn prepare_query(&self, query: &[f32]) -> Result<Vec<f32>, GalleryError> {
        self.validate_dimension(query.len())?;
        normalized_embedding(query).map_err(GalleryError::from)
    }
}

fn aggregate_score(templates: &[Vec<f32>], query: &[f32], aggregation: ScoreAggregation) -> f32 {
    let mut best = f32::NEG_INFINITY;
    let mut sum = 0.0_f64;
    for template in templates {
        // Enrollment and query preparation establish finite, nonzero, equal-width vectors.
        let score = cosine_similarity(template, query).expect("validated gallery embeddings");
        best = best.max(score);
        sum += f64::from(score);
    }
    match aggregation {
        ScoreAggregation::Best => best,
        ScoreAggregation::Mean => (sum / templates.len() as f64) as f32,
    }
}

/// Model-independent checks for one embedding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmbeddingQuality {
    /// Number of scalar components.
    pub dimension: usize,
    /// Euclidean norm before any normalization.
    pub norm: f64,
}

/// Checks finite values, optional dimension, and nonzero norm in `O(d)` time.
pub fn embedding_quality(
    embedding: &[f32],
    expected_dimension: Option<usize>,
) -> Result<EmbeddingQuality, GalleryError> {
    if let Some(expected) = expected_dimension {
        if embedding.len() != expected {
            return Err(GalleryError::DimensionMismatch {
                expected,
                actual: embedding.len(),
            });
        }
    }
    let mut squared = 0.0_f64;
    for &value in embedding {
        if !value.is_finite() {
            return Err(GalleryError::NonFiniteEmbedding);
        }
        squared += f64::from(value) * f64::from(value);
    }
    if squared == 0.0 {
        return Err(GalleryError::ZeroNormEmbedding);
    }
    Ok(EmbeddingQuality {
        dimension: embedding.len(),
        norm: squared.sqrt(),
    })
}

/// Model-free image measurements over the in-bounds part of a face rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceImageQuality {
    /// Mean grayscale intensity in `[0, 255]`.
    pub brightness: f32,
    /// Population standard deviation of grayscale intensity.
    pub contrast: f32,
    /// Variance of the four-neighbor discrete Laplacian; larger values imply sharper edges.
    pub sharpness: f32,
    /// Fraction of pixels with grayscale intensity at most 5 or at least 250.
    pub clipping_fraction: f32,
    /// Number of measured in-bounds pixels.
    pub pixels: usize,
    /// Rectangle actually measured after clipping to image bounds.
    pub crop: Rect,
}

/// Failure from region-based image processing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FaceImageError {
    /// The image view has an invalid layout.
    InvalidImage(ImageViewError),
    /// The rectangle has no in-bounds pixels.
    EmptyCrop,
    /// A mutable image has zero channels.
    ZeroChannels,
    /// Mutable image dimensions or stride overflowed.
    LayoutOverflow,
    /// A mutable image stride cannot hold one declared row.
    StrideTooSmall,
    /// Mutable image storage cannot hold the declared pixels.
    DataTooShort,
    /// A fill color does not contain exactly one byte per channel.
    FillChannelMismatch,
    /// Pixel blocks must have positive width.
    ZeroBlockSize,
    /// Blur radius must be positive.
    ZeroBlurRadius,
}

/// Computes brightness, contrast, Laplacian variance, and clipping in `O(crop pixels * channels)`
/// time and `O(crop pixels)` temporary grayscale storage.
pub fn face_image_quality(
    image: ImageView<'_>,
    rect: Rect,
) -> Result<FaceImageQuality, FaceImageError> {
    image.validate().map_err(FaceImageError::InvalidImage)?;
    let crop = clipped_rect(rect, image.width, image.height).ok_or(FaceImageError::EmptyCrop)?;
    let width = (crop.x1 - crop.x0) as usize;
    let height = (crop.y1 - crop.y0) as usize;
    let mut gray = Vec::with_capacity(width * height);
    let mut sum = 0.0_f64;
    let mut squared_sum = 0.0_f64;
    let mut clipped = 0_usize;
    for y in crop.y0 as usize..crop.y1 as usize {
        for x in crop.x0 as usize..crop.x1 as usize {
            let value = pixel_gray(image.data, image.stride, image.channels, x, y);
            gray.push(value);
            sum += value;
            squared_sum += value * value;
            if value <= 5.0 || value >= 250.0 {
                clipped += 1;
            }
        }
    }
    let pixels = gray.len();
    let mean = sum / pixels as f64;
    let contrast = (squared_sum / pixels as f64 - mean * mean).max(0.0).sqrt();

    let mut lap_sum = 0.0_f64;
    let mut lap_squared_sum = 0.0_f64;
    let mut lap_count = 0_usize;
    if width >= 3 && height >= 3 {
        for y in 1..height - 1 {
            for x in 1..width - 1 {
                let center = gray[y * width + x];
                let laplacian = gray[(y - 1) * width + x]
                    + gray[(y + 1) * width + x]
                    + gray[y * width + x - 1]
                    + gray[y * width + x + 1]
                    - 4.0 * center;
                lap_sum += laplacian;
                lap_squared_sum += laplacian * laplacian;
                lap_count += 1;
            }
        }
    }
    let sharpness = if lap_count == 0 {
        0.0
    } else {
        let lap_mean = lap_sum / lap_count as f64;
        (lap_squared_sum / lap_count as f64 - lap_mean * lap_mean).max(0.0)
    };
    Ok(FaceImageQuality {
        brightness: mean as f32,
        contrast: contrast as f32,
        sharpness: sharpness as f32,
        clipping_fraction: clipped as f32 / pixels as f32,
        pixels,
        crop,
    })
}

fn pixel_gray(data: &[u8], stride: usize, channels: u8, x: usize, y: usize) -> f64 {
    let channels = usize::from(channels);
    let offset = y * stride + x * channels;
    let color_channels = channels.min(3);
    let sum: usize = data[offset..offset + color_channels]
        .iter()
        .map(|&value| usize::from(value))
        .sum();
    sum as f64 / color_channels as f64
}

fn clipped_rect(rect: Rect, width: u32, height: u32) -> Option<Rect> {
    let clipped = Rect::new(
        rect.x0.max(0).min(i64::from(width)),
        rect.y0.max(0).min(i64::from(height)),
        rect.x1.max(0).min(i64::from(width)),
        rect.y1.max(0).min(i64::from(height)),
    );
    (clipped.area() > 0).then_some(clipped)
}

/// Validated mutable interleaved `u8` image storage.
pub struct InterleavedImageMut<'a> {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Number of interleaved bytes per pixel.
    pub channels: u8,
    /// Number of bytes between row starts.
    pub stride: usize,
    /// Mutable image storage.
    pub data: &'a mut [u8],
}

impl<'a> InterleavedImageMut<'a> {
    /// Constructs a mutable image after validating dimensions, stride, arithmetic, and storage.
    pub fn new(
        width: u32,
        height: u32,
        channels: u8,
        stride: usize,
        data: &'a mut [u8],
    ) -> Result<Self, FaceImageError> {
        validate_mut_layout(width, height, channels, stride, data.len())?;
        Ok(Self {
            width,
            height,
            channels,
            stride,
            data,
        })
    }
}

fn validate_mut_layout(
    width: u32,
    height: u32,
    channels: u8,
    stride: usize,
    data_len: usize,
) -> Result<(), FaceImageError> {
    if channels == 0 {
        return Err(FaceImageError::ZeroChannels);
    }
    let row_bytes = usize::try_from(width)
        .ok()
        .and_then(|value| value.checked_mul(usize::from(channels)))
        .ok_or(FaceImageError::LayoutOverflow)?;
    if stride < row_bytes {
        return Err(FaceImageError::StrideTooSmall);
    }
    let required = if height == 0 || width == 0 {
        0
    } else {
        usize::try_from(height - 1)
            .ok()
            .and_then(|value| value.checked_mul(stride))
            .and_then(|value| value.checked_add(row_bytes))
            .ok_or(FaceImageError::LayoutOverflow)?
    };
    if data_len < required {
        return Err(FaceImageError::DataTooShort);
    }
    Ok(())
}

/// Replaces every in-bounds pixel in `rect` with `fill` in `O(crop pixels * channels)` time.
pub fn solid_fill(
    image: &mut InterleavedImageMut<'_>,
    rect: Rect,
    fill: &[u8],
) -> Result<Rect, FaceImageError> {
    if fill.len() != usize::from(image.channels) {
        return Err(FaceImageError::FillChannelMismatch);
    }
    validate_mut_layout(
        image.width,
        image.height,
        image.channels,
        image.stride,
        image.data.len(),
    )?;
    let crop = clipped_rect(rect, image.width, image.height).ok_or(FaceImageError::EmptyCrop)?;
    let channels = usize::from(image.channels);
    for y in crop.y0 as usize..crop.y1 as usize {
        for x in crop.x0 as usize..crop.x1 as usize {
            let offset = y * image.stride + x * channels;
            image.data[offset..offset + channels].copy_from_slice(fill);
        }
    }
    Ok(crop)
}

/// Pixelates the in-bounds crop using block means in `O(crop pixels * channels)` time.
pub fn pixelate(
    image: &mut InterleavedImageMut<'_>,
    rect: Rect,
    block_size: usize,
) -> Result<Rect, FaceImageError> {
    if block_size == 0 {
        return Err(FaceImageError::ZeroBlockSize);
    }
    validate_mut_layout(
        image.width,
        image.height,
        image.channels,
        image.stride,
        image.data.len(),
    )?;
    let crop = clipped_rect(rect, image.width, image.height).ok_or(FaceImageError::EmptyCrop)?;
    let channels = usize::from(image.channels);
    let mut by = crop.y0 as usize;
    while by < crop.y1 as usize {
        let y_end = (by + block_size).min(crop.y1 as usize);
        let mut bx = crop.x0 as usize;
        while bx < crop.x1 as usize {
            let x_end = (bx + block_size).min(crop.x1 as usize);
            let count = (y_end - by) * (x_end - bx);
            let mut means = vec![0_u64; channels];
            for y in by..y_end {
                for x in bx..x_end {
                    let offset = y * image.stride + x * channels;
                    for (channel, mean) in means.iter_mut().enumerate() {
                        *mean += u64::from(image.data[offset + channel]);
                    }
                }
            }
            for mean in &mut means {
                *mean = (*mean + count as u64 / 2) / count as u64;
            }
            for y in by..y_end {
                for x in bx..x_end {
                    let offset = y * image.stride + x * channels;
                    for (channel, &mean) in means.iter().enumerate() {
                        image.data[offset + channel] = mean as u8;
                    }
                }
            }
            bx = x_end;
        }
        by = y_end;
    }
    Ok(crop)
}

/// Applies a clipped square box blur to `rect`.
///
/// This direct implementation is `O(crop pixels * radius^2 * channels)` time and
/// `O(crop pixels * channels)` temporary storage. Samples never cross the crop boundary.
pub fn box_blur(
    image: &mut InterleavedImageMut<'_>,
    rect: Rect,
    radius: usize,
) -> Result<Rect, FaceImageError> {
    if radius == 0 {
        return Err(FaceImageError::ZeroBlurRadius);
    }
    validate_mut_layout(
        image.width,
        image.height,
        image.channels,
        image.stride,
        image.data.len(),
    )?;
    let crop = clipped_rect(rect, image.width, image.height).ok_or(FaceImageError::EmptyCrop)?;
    let channels = usize::from(image.channels);
    let width = (crop.x1 - crop.x0) as usize;
    let height = (crop.y1 - crop.y0) as usize;
    let mut output = vec![0_u8; width * height * channels];
    for local_y in 0..height {
        let y0 = local_y.saturating_sub(radius);
        let y1 = local_y.saturating_add(radius).saturating_add(1).min(height);
        for local_x in 0..width {
            let x0 = local_x.saturating_sub(radius);
            let x1 = local_x.saturating_add(radius).saturating_add(1).min(width);
            let count = (y1 - y0) * (x1 - x0);
            for channel in 0..channels {
                let mut sum = 0_u64;
                for source_y in y0..y1 {
                    for source_x in x0..x1 {
                        let offset = (crop.y0 as usize + source_y) * image.stride
                            + (crop.x0 as usize + source_x) * channels
                            + channel;
                        sum += u64::from(image.data[offset]);
                    }
                }
                output[(local_y * width + local_x) * channels + channel] =
                    ((sum + count as u64 / 2) / count as u64) as u8;
            }
        }
    }
    for local_y in 0..height {
        let source = local_y * width * channels;
        let destination = (crop.y0 as usize + local_y) * image.stride + crop.x0 as usize * channels;
        image.data[destination..destination + width * channels]
            .copy_from_slice(&output[source..source + width * channels]);
    }
    Ok(crop)
}

/// One detector observation aligned with its face region and downstream model outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceAnalysis {
    /// Original detector observation containing the selected rectangle.
    pub detection: Observation,
    /// First axis-aligned rectangle in `detection`, clipped only by downstream model policy.
    pub face: Rect,
    /// Normalized face embedding.
    pub embedding: Vec<f32>,
    /// Optional aligned attribute output.
    pub attributes: Option<AttributePrediction>,
    /// Optional aligned liveness output.
    pub liveness: Option<LivenessPrediction>,
}

/// Stage-specific face-pipeline failure.
#[derive(Debug)]
pub enum FacePipelineError<DetectorError, EmbedderError, AttributeError, LivenessError> {
    /// Detector backend failure.
    Detector(DetectorError),
    /// Embedder backend failure.
    Embedder(EmbedderError),
    /// Attribute backend failure.
    Attributes(AttributeError),
    /// Liveness backend failure.
    Liveness(LivenessError),
    /// A stage returned a different number of records than requested regions.
    MisalignedOutput {
        /// Pipeline stage name.
        stage: &'static str,
        /// Number of face regions supplied.
        expected: usize,
        /// Number of records returned.
        actual: usize,
    },
    /// A returned embedding failed finite, norm, or dimension checks.
    InvalidEmbedding {
        /// Face index in detector rectangle order.
        index: usize,
        /// Embedding validation failure.
        error: GalleryError,
    },
}

/// Result type for [`analyze_faces`], preserving each backend's concrete failure type.
pub type FacePipelineResult<D, E, A, L> = Result<
    Vec<FaceAnalysis>,
    FacePipelineError<
        <D as Detector>::Error,
        <E as Embedder>::Error,
        <A as AttributePredictor>::Error,
        <L as LivenessPredictor>::Error,
    >,
>;

/// Runs detector -> rectangle extraction -> embedder -> optional attributes/liveness.
///
/// Detector observations without an axis-aligned [`Rect`] are ignored. Each downstream trait is
/// called once with all face regions and must preserve input order. Runtime is detector/model work
/// plus `O(faces * embedding dimension)` normalization and `O(faces)` assembly. No concrete face
/// model or face-alignment transform is supplied by this module.
pub fn analyze_faces<D, E, A, L>(
    detector: &D,
    embedder: &E,
    attributes: Option<&A>,
    liveness: Option<&L>,
    request: DetectionRequest<'_>,
) -> FacePipelineResult<D, E, A, L>
where
    D: Detector,
    E: Embedder,
    A: AttributePredictor,
    L: LivenessPredictor,
{
    let detections = detector
        .detect(request)
        .map_err(FacePipelineError::Detector)?;
    let mut selected = Vec::new();
    let mut regions = Vec::new();
    for detection in detections {
        if let Some(face) = detection
            .geometries
            .iter()
            .find_map(|geometry| match geometry {
                Geometry::Rect(rect) if rect.area() > 0 => Some(*rect),
                _ => None,
            })
        {
            selected.push(detection);
            regions.push(face);
        }
    }
    if regions.is_empty() {
        return Ok(Vec::new());
    }
    let region_request = RegionRequest {
        image: request.image,
        regions: &regions,
    };
    let embeddings = embedder
        .embed(region_request)
        .map_err(FacePipelineError::Embedder)?;
    if embeddings.len() != regions.len() {
        return Err(FacePipelineError::MisalignedOutput {
            stage: "embedder",
            expected: regions.len(),
            actual: embeddings.len(),
        });
    }
    let attribute_outputs = match attributes {
        Some(predictor) => {
            let outputs = predictor
                .predict_attributes(region_request)
                .map_err(FacePipelineError::Attributes)?;
            if outputs.len() != regions.len() {
                return Err(FacePipelineError::MisalignedOutput {
                    stage: "attributes",
                    expected: regions.len(),
                    actual: outputs.len(),
                });
            }
            Some(outputs)
        }
        None => None,
    };
    let liveness_outputs = match liveness {
        Some(predictor) => {
            let outputs = predictor
                .predict_liveness(region_request)
                .map_err(FacePipelineError::Liveness)?;
            if outputs.len() != regions.len() {
                return Err(FacePipelineError::MisalignedOutput {
                    stage: "liveness",
                    expected: regions.len(),
                    actual: outputs.len(),
                });
            }
            Some(outputs)
        }
        None => None,
    };

    let expected_dimension = embeddings.first().map(|embedding| embedding.values.len());
    let mut analyses = Vec::with_capacity(regions.len());
    for (index, ((detection, face), embedding)) in selected
        .into_iter()
        .zip(regions)
        .zip(embeddings)
        .enumerate()
    {
        embedding_quality(&embedding.values, expected_dimension)
            .map_err(|error| FacePipelineError::InvalidEmbedding { index, error })?;
        let normalized = normalized_embedding(&embedding.values).map_err(|error| {
            FacePipelineError::InvalidEmbedding {
                index,
                error: GalleryError::from(error),
            }
        })?;
        analyses.push(FaceAnalysis {
            detection,
            face,
            embedding: normalized,
            attributes: attribute_outputs
                .as_ref()
                .map(|outputs| outputs[index].clone()),
            liveness: liveness_outputs.as_ref().map(|outputs| outputs[index]),
        });
    }
    Ok(analyses)
}

#[cfg(test)]
mod tests {
    use super::super::model::{Embedding, LivenessPrediction};
    use super::*;

    struct TestDetector;

    impl Detector for TestDetector {
        type Error = ();

        fn detect(&self, _: DetectionRequest<'_>) -> Result<Vec<Observation>, Self::Error> {
            Ok(vec![Observation::new(Geometry::Rect(Rect::new(
                0, 0, 1, 1,
            )))])
        }
    }

    struct TestEmbedder;

    impl Embedder for TestEmbedder {
        type Error = ();

        fn embed(&self, request: RegionRequest<'_>) -> Result<Vec<Embedding>, Self::Error> {
            Ok(request
                .regions
                .iter()
                .map(|region| Embedding {
                    region: Some(*region),
                    values: vec![3.0, 4.0],
                })
                .collect())
        }
    }

    struct TestAttributes;

    impl AttributePredictor for TestAttributes {
        type Error = ();

        fn predict_attributes(
            &self,
            request: RegionRequest<'_>,
        ) -> Result<Vec<AttributePrediction>, Self::Error> {
            Ok(request
                .regions
                .iter()
                .map(|region| AttributePrediction {
                    region: Some(*region),
                    attributes: Vec::new(),
                })
                .collect())
        }
    }

    struct TestLiveness;

    impl LivenessPredictor for TestLiveness {
        type Error = ();

        fn predict_liveness(
            &self,
            request: RegionRequest<'_>,
        ) -> Result<Vec<LivenessPrediction>, Self::Error> {
            Ok(request
                .regions
                .iter()
                .map(|region| LivenessPrediction {
                    region: Some(*region),
                    is_live: true,
                    score: Some(0.9),
                })
                .collect())
        }
    }

    #[test]
    fn pipeline_preserves_region_alignment_and_normalizes_embeddings() {
        let data = [0_u8];
        let image = ImageView::new(1, 1, 1, 1, &data).unwrap();
        let analyses = analyze_faces(
            &TestDetector,
            &TestEmbedder,
            Some(&TestAttributes),
            Some(&TestLiveness),
            DetectionRequest {
                image,
                score_threshold: None,
            },
        )
        .unwrap();
        assert_eq!(analyses.len(), 1);
        assert_eq!(analyses[0].face, Rect::new(0, 0, 1, 1));
        assert_eq!(analyses[0].embedding, vec![0.6, 0.8]);
        assert!(analyses[0].attributes.is_some());
        assert!(analyses[0].liveness.unwrap().is_live);
    }

    #[test]
    fn enroll_verify_and_identify_use_normalized_multiple_templates() {
        let mut gallery = SubjectGallery::new(2).unwrap();
        assert_eq!(gallery.enroll("alice", &[3.0, 0.0]).unwrap(), 1);
        assert_eq!(gallery.enroll("alice", &[0.0, 2.0]).unwrap(), 2);
        gallery.enroll("bob", &[-1.0, 0.0]).unwrap();
        assert_eq!(gallery.embedding_dimension(), Some(2));
        assert_eq!(
            gallery.subject("alice").unwrap().templates[0],
            vec![1.0, 0.0]
        );
        assert_eq!(
            gallery.enroll("alice", &[1.0, 1.0]),
            Err(GalleryError::TemplateLimitReached)
        );
        assert_eq!(
            gallery.enroll("carol", &[1.0]),
            Err(GalleryError::DimensionMismatch {
                expected: 2,
                actual: 1
            })
        );

        let best = gallery
            .verify("alice", &[2.0, 0.0], ScoreAggregation::Best, 0.9)
            .unwrap();
        assert!(best.accepted);
        assert!((best.score - 1.0).abs() < 1.0e-6);
        let mean = gallery
            .verify("alice", &[1.0, 0.0], ScoreAggregation::Mean, 0.6)
            .unwrap();
        assert!(!mean.accepted);
        assert!((mean.score - 0.5).abs() < 1.0e-6);

        let matches = gallery
            .identify(&[-1.0, 0.0], ScoreAggregation::Best, 1)
            .unwrap();
        assert_eq!(matches[0].subject_id, "bob");
    }

    #[test]
    fn identification_ties_are_ordered_by_exact_id() {
        let mut gallery = SubjectGallery::new(1).unwrap();
        gallery.enroll("zeta", &[1.0, 0.0]).unwrap();
        gallery.enroll("alpha", &[1.0, 0.0]).unwrap();
        let matches = gallery
            .identify(&[1.0, 0.0], ScoreAggregation::Best, 10)
            .unwrap();
        assert_eq!(matches[0].subject_id, "alpha");
        assert_eq!(matches[1].subject_id, "zeta");
    }

    #[test]
    fn disabled_deleted_and_cleared_subjects_are_honest() {
        let mut gallery = SubjectGallery::new(1).unwrap();
        gallery.enroll("alice", &[1.0, 0.0]).unwrap();
        gallery.enroll("bob", &[0.0, 1.0]).unwrap();
        gallery.set_active("alice", false).unwrap();
        assert_eq!(
            gallery.verify("alice", &[1.0, 0.0], ScoreAggregation::Best, 0.5),
            Err(GalleryError::SubjectDisabled)
        );
        assert_eq!(
            gallery
                .identify(&[1.0, 0.0], ScoreAggregation::Best, 10)
                .unwrap()
                .len(),
            1
        );
        assert!(gallery.delete("alice"));
        assert!(!gallery.delete("alice"));
        assert!(gallery.subject("alice").is_none());
        gallery.clear();
        assert!(gallery.is_empty());
        assert_eq!(gallery.embedding_dimension(), None);
        gallery.enroll("new", &[1.0, 2.0, 3.0]).unwrap();
    }

    #[test]
    fn embedding_and_face_quality_are_computed() {
        let quality = embedding_quality(&[3.0, 4.0], Some(2)).unwrap();
        assert_eq!(quality.norm, 5.0);
        assert_eq!(
            embedding_quality(&[f32::NAN], None),
            Err(GalleryError::NonFiniteEmbedding)
        );

        let data = [0_u8, 100, 200, 255, 0, 100, 200, 255, 0];
        let image = ImageView::new(3, 3, 1, 3, &data).unwrap();
        let quality = face_image_quality(image, Rect::new(0, 0, 3, 3)).unwrap();
        assert!((quality.brightness - 123.333_336).abs() < 1.0e-5);
        assert!(quality.contrast > 80.0);
        assert!(quality.sharpness >= 0.0);
        assert!((quality.clipping_fraction - 5.0 / 9.0).abs() < 1.0e-6);

        let textured = [0_u8, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0];
        let image = ImageView::new(4, 3, 1, 4, &textured).unwrap();
        assert!(
            face_image_quality(image, Rect::new(0, 0, 4, 3))
                .unwrap()
                .sharpness
                > 0.0
        );
    }

    #[test]
    fn quality_crop_clips_safely_to_bounds() {
        let data = [10_u8, 20, 30, 40];
        let image = ImageView::new(2, 2, 1, 2, &data).unwrap();
        let quality = face_image_quality(image, Rect::new(-5, -4, 1, 2)).unwrap();
        assert_eq!(quality.crop, Rect::new(0, 0, 1, 2));
        assert_eq!(quality.pixels, 2);
        assert_eq!(quality.brightness, 20.0);
        assert_eq!(
            face_image_quality(image, Rect::new(5, 5, 6, 6)),
            Err(FaceImageError::EmptyCrop)
        );
    }

    #[test]
    fn solid_fill_mutates_only_clipped_region() {
        let mut data = [1_u8; 12];
        let mut image = InterleavedImageMut::new(2, 2, 3, 6, &mut data).unwrap();
        assert_eq!(
            solid_fill(&mut image, Rect::new(-2, 0, 1, 3), &[9, 8, 7]).unwrap(),
            Rect::new(0, 0, 1, 2)
        );
        assert_eq!(data, [9, 8, 7, 1, 1, 1, 9, 8, 7, 1, 1, 1]);
    }

    #[test]
    fn pixelation_uses_per_channel_block_means() {
        let mut data = [0_u8, 10, 20, 30, 40, 50, 60, 70];
        let mut image = InterleavedImageMut::new(2, 2, 2, 4, &mut data).unwrap();
        pixelate(&mut image, Rect::new(0, 0, 2, 2), 2).unwrap();
        assert_eq!(data, [30, 40, 30, 40, 30, 40, 30, 40]);
    }

    #[test]
    fn box_blur_is_bounds_safe_and_does_not_touch_outside_crop() {
        let mut data = [100_u8, 0, 0, 0, 100];
        let mut image = InterleavedImageMut::new(5, 1, 1, 5, &mut data).unwrap();
        box_blur(&mut image, Rect::new(1, -3, 4, 4), 1).unwrap();
        assert_eq!(data, [100, 0, 0, 0, 100]);

        let mut data = [0_u8, 0, 90];
        let mut image = InterleavedImageMut::new(3, 1, 1, 3, &mut data).unwrap();
        box_blur(&mut image, Rect::new(0, 0, 3, 1), 1).unwrap();
        assert_eq!(data, [0, 30, 45]);
    }

    #[test]
    fn mutable_layout_and_anonymizer_parameters_are_validated() {
        let mut data = [0_u8; 3];
        assert!(matches!(
            InterleavedImageMut::new(2, 1, 2, 3, &mut data),
            Err(FaceImageError::StrideTooSmall)
        ));
        let mut image = InterleavedImageMut::new(3, 1, 1, 3, &mut data).unwrap();
        assert_eq!(
            pixelate(&mut image, Rect::new(0, 0, 3, 1), 0),
            Err(FaceImageError::ZeroBlockSize)
        );
        assert_eq!(
            box_blur(&mut image, Rect::new(0, 0, 3, 1), 0),
            Err(FaceImageError::ZeroBlurRadius)
        );
    }
}
