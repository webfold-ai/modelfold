//! Typed COCO bounding-box import, indexing, evaluation, and run provenance.
//!
//! This module intentionally implements only the detection (`bbox`) surface. Segmentation,
//! keypoints, and detector networks belong elsewhere.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use std::fmt;

use apeiron::map::hashtrinity::crypto::{blake3, to_hex};
use apeiron::map::hashtrinity::{FoldExt, Table};
use wirefold::codec::syntax::{parse_surface, render_surface, AsTerm, Atom, Surface, SyntaxTerm};
use wirefold::Term;

/// BLAKE3 and byte-length provenance for an imported JSON document.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct CocoSourceProvenance {
    /// Caller-supplied path, URI, or logical source name.
    pub source: Option<String>,
    /// Lower-case BLAKE3 digest of the exact source bytes.
    pub blake3: String,
    /// Length of the exact source in bytes.
    pub size_bytes: u64,
}

impl CocoSourceProvenance {
    fn new(source: Option<String>, bytes: &[u8]) -> Self {
        Self {
            source,
            blake3: to_hex(&blake3(bytes)),
            size_bytes: bytes.len() as u64,
        }
    }
}

/// A standard COCO image record. Unknown JSON fields are ignored.
#[derive(Clone, Debug, PartialEq)]
pub struct CocoImage {
    /// Image ID referenced by annotations and predictions.
    pub id: u64,
    /// Image width when present.
    pub width: Option<u64>,
    /// Image height when present.
    pub height: Option<u64>,
    /// File name when present.
    pub file_name: Option<String>,
}

/// A standard COCO category record. Unknown JSON fields are ignored.
#[derive(Clone, Debug, PartialEq)]
pub struct CocoCategory {
    /// Category ID referenced by annotations and predictions.
    pub id: u64,
    /// Display name when present.
    pub name: Option<String>,
    /// Supercategory when present.
    pub supercategory: Option<String>,
}

/// A standard COCO ground-truth detection annotation.
#[derive(Clone, Debug, PartialEq)]
pub struct CocoAnnotation {
    /// Annotation ID, unique within the ground-truth document.
    pub id: u64,
    /// Referenced image ID.
    pub image_id: u64,
    /// Referenced category ID.
    pub category_id: u64,
    /// Fractional `[x, y, width, height]`, preserved as `f64`.
    pub bbox: [f64; 4],
    /// COCO area. Defaults to `width * height` when omitted.
    pub area: f64,
    /// Whether this annotation is a crowd region.
    pub iscrowd: bool,
    /// Whether this annotation is ignored for scoring.
    pub ignore: bool,
}

/// One standard top-level COCO prediction item.
#[derive(Clone, Debug, PartialEq)]
pub struct CocoDetection {
    /// Optional extension ID. Standard result files usually omit it.
    pub id: Option<u64>,
    /// Referenced image ID.
    pub image_id: u64,
    /// Referenced category ID.
    pub category_id: u64,
    /// Fractional `[x, y, width, height]`, preserved as `f64`.
    pub bbox: [f64; 4],
    /// Finite detection confidence.
    pub score: f64,
}

/// A validated, indexed COCO ground-truth document.
#[derive(Clone, Debug)]
pub struct CocoGroundTruth {
    /// Typed images in source order.
    pub images: Vec<CocoImage>,
    /// Typed categories in source order.
    pub categories: Vec<CocoCategory>,
    /// Typed annotations in source order.
    pub annotations: Vec<CocoAnnotation>,
    /// Exact source provenance.
    pub provenance: CocoSourceProvenance,
    image_index: Table<u64, usize>,
    category_index: Table<u64, usize>,
    annotation_groups: Table<(u64, u64), Vec<usize>>,
}

impl CocoGroundTruth {
    /// Imports UTF-8 COCO ground-truth JSON without a logical source name.
    pub fn from_json(json: &str) -> Result<Self, CocoError> {
        Self::from_json_with_source(None, json.as_bytes())
    }

    /// Imports UTF-8 COCO ground-truth JSON and records the caller-supplied source name.
    pub fn from_json_with_source(source: Option<String>, bytes: &[u8]) -> Result<Self, CocoError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|error| CocoError::Json(format!("source is not UTF-8: {error}")))?;
        let term =
            parse_surface(Surface::Json, text).map_err(|error| CocoError::Json(error.msg))?;
        let root = object(&term, "ground truth")?;
        let images = array_field(root, "images")?
            .iter()
            .enumerate()
            .map(|(i, value)| parse_image(value, i))
            .collect::<Result<Vec<_>, _>>()?;
        let categories = array_field(root, "categories")?
            .iter()
            .enumerate()
            .map(|(i, value)| parse_category(value, i))
            .collect::<Result<Vec<_>, _>>()?;
        let annotations = array_field(root, "annotations")?
            .iter()
            .enumerate()
            .map(|(i, value)| parse_annotation(value, i))
            .collect::<Result<Vec<_>, _>>()?;

        reject_duplicate_ids("image", images.iter().map(|value| value.id))?;
        reject_duplicate_ids("category", categories.iter().map(|value| value.id))?;
        reject_duplicate_ids("annotation", annotations.iter().map(|value| value.id))?;

        let image_index = images
            .iter()
            .enumerate()
            .map(|(i, value)| (value.id, i))
            .index_by(|pair| pair);
        let category_index = categories
            .iter()
            .enumerate()
            .map(|(i, value)| (value.id, i))
            .index_by(|pair| pair);
        for annotation in &annotations {
            if image_index.get(&annotation.image_id).is_none() {
                return Err(CocoError::UnknownReference {
                    kind: "image",
                    id: annotation.image_id,
                });
            }
            if category_index.get(&annotation.category_id).is_none() {
                return Err(CocoError::UnknownReference {
                    kind: "category",
                    id: annotation.category_id,
                });
            }
        }
        let annotation_groups = annotations
            .iter()
            .enumerate()
            .map(|(i, value)| ((value.image_id, value.category_id), i))
            .group_by(|pair| pair);

        Ok(Self {
            images,
            categories,
            annotations,
            provenance: CocoSourceProvenance::new(source, bytes),
            image_index,
            category_index,
            annotation_groups,
        })
    }

    /// Returns an image by exact ID.
    pub fn image(&self, id: u64) -> Option<&CocoImage> {
        self.image_index.get(&id).map(|index| &self.images[*index])
    }

    /// Returns a category by exact ID.
    pub fn category(&self, id: u64) -> Option<&CocoCategory> {
        self.category_index
            .get(&id)
            .map(|index| &self.categories[*index])
    }

    /// Returns annotations for one image/category pair in source order.
    pub fn annotations_for(&self, image_id: u64, category_id: u64) -> Vec<&CocoAnnotation> {
        self.annotation_groups
            .neighbors(&(image_id, category_id))
            .iter()
            .map(|index| &self.annotations[*index])
            .collect()
    }
}

/// A validated, indexed top-level COCO predictions array.
#[derive(Clone, Debug)]
pub struct CocoPredictions {
    /// Typed detections in source order.
    pub detections: Vec<CocoDetection>,
    /// Exact source provenance.
    pub provenance: CocoSourceProvenance,
    groups: Table<(u64, u64), Vec<usize>>,
}

impl CocoPredictions {
    /// Imports a standard top-level COCO prediction array without a logical source name.
    pub fn from_json(json: &str, ground_truth: &CocoGroundTruth) -> Result<Self, CocoError> {
        Self::from_json_with_source(None, json.as_bytes(), ground_truth)
    }

    /// Imports a standard top-level COCO prediction array and records its source name.
    pub fn from_json_with_source(
        source: Option<String>,
        bytes: &[u8],
        ground_truth: &CocoGroundTruth,
    ) -> Result<Self, CocoError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|error| CocoError::Json(format!("source is not UTF-8: {error}")))?;
        let term =
            parse_surface(Surface::Json, text).map_err(|error| CocoError::Json(error.msg))?;
        let SyntaxTerm::Fourth(items) = term else {
            return Err(CocoError::Shape(
                "predictions must be a top-level JSON array".into(),
            ));
        };
        let detections = items
            .iter()
            .enumerate()
            .map(|(i, value)| parse_detection(value, i))
            .collect::<Result<Vec<_>, _>>()?;
        reject_duplicate_optional_ids(detections.iter().filter_map(|value| value.id))?;
        for detection in &detections {
            if ground_truth.image(detection.image_id).is_none() {
                return Err(CocoError::UnknownReference {
                    kind: "image",
                    id: detection.image_id,
                });
            }
            if ground_truth.category(detection.category_id).is_none() {
                return Err(CocoError::UnknownReference {
                    kind: "category",
                    id: detection.category_id,
                });
            }
        }
        let groups = detections
            .iter()
            .enumerate()
            .map(|(i, value)| ((value.image_id, value.category_id), i))
            .group_by(|pair| pair);
        Ok(Self {
            detections,
            provenance: CocoSourceProvenance::new(source, bytes),
            groups,
        })
    }

    /// Returns predictions for one image/category pair in source order.
    pub fn detections_for(&self, image_id: u64, category_id: u64) -> Vec<&CocoDetection> {
        self.groups
            .neighbors(&(image_id, category_id))
            .iter()
            .map(|index| &self.detections[*index])
            .collect()
    }
}

/// COCO import or artifact error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CocoError {
    /// JSON syntax failure.
    Json(String),
    /// Required JSON shape or field failure.
    Shape(String),
    /// A duplicate standard ID.
    DuplicateId { kind: &'static str, id: u64 },
    /// An annotation or prediction references an unknown entity.
    UnknownReference { kind: &'static str, id: u64 },
    /// A numeric field is non-finite or outside its allowed range.
    InvalidNumber(String),
    /// Artifact content hash does not match its canonical payload.
    ContentHashMismatch,
}

impl fmt::Display for CocoError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(message) | Self::Shape(message) | Self::InvalidNumber(message) => {
                formatter.write_str(message)
            }
            Self::DuplicateId { kind, id } => write!(formatter, "duplicate {kind} id {id}"),
            Self::UnknownReference { kind, id } => {
                write!(formatter, "unknown {kind} reference {id}")
            }
            Self::ContentHashMismatch => formatter.write_str("artifact content hash mismatch"),
        }
    }
}

impl std::error::Error for CocoError {}

/// Reference COCO bounding-box evaluation parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct CocoEvalConfig {
    /// IoU thresholds, normally `.50:.05:.95`.
    pub iou_thresholds: Vec<f64>,
    /// Recall samples, normally `0:.01:1`.
    pub recall_thresholds: Vec<f64>,
    /// Per-image detection limits, normally `1, 10, 100`.
    pub max_detections: Vec<usize>,
}

impl Default for CocoEvalConfig {
    fn default() -> Self {
        Self {
            iou_thresholds: (0..10).map(|i| 0.50 + i as f64 * 0.05).collect(),
            recall_thresholds: (0..=100).map(|i| i as f64 / 100.0).collect(),
            max_detections: vec![1, 10, 100],
        }
    }
}

/// The twelve standard COCO bbox summary metrics. `None` means no eligible ground truth.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct CocoSummary {
    /// AP over IoU `.50:.05:.95`, all areas, maxDets 100.
    pub ap: Option<f64>,
    /// AP at IoU .50.
    pub ap50: Option<f64>,
    /// AP at IoU .75.
    pub ap75: Option<f64>,
    /// AP for area below 32².
    pub ap_small: Option<f64>,
    /// AP for area in `[32², 96²]`.
    pub ap_medium: Option<f64>,
    /// AP for area at least 96².
    pub ap_large: Option<f64>,
    /// AR with maxDets 1.
    pub ar1: Option<f64>,
    /// AR with maxDets 10.
    pub ar10: Option<f64>,
    /// AR with maxDets 100.
    pub ar100: Option<f64>,
    /// AR for small objects with maxDets 100.
    pub ar_small: Option<f64>,
    /// AR for medium objects with maxDets 100.
    pub ar_medium: Option<f64>,
    /// AR for large objects with maxDets 100.
    pub ar_large: Option<f64>,
}

/// Per-category metrics retained alongside the aggregate summary.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct CocoCategoryMetrics {
    /// Category ID.
    pub category_id: u64,
    /// AP over all standard IoUs and all areas.
    pub ap: Option<f64>,
    /// AR at maxDets 100 over all standard IoUs.
    pub ar100: Option<f64>,
}

/// Result of reference-compatible COCO bbox evaluation.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct CocoEvaluation {
    /// Standard twelve-number summary.
    pub summary: CocoSummary,
    /// Metrics for categories with eligible ground truth.
    pub categories: Vec<CocoCategoryMetrics>,
}

#[derive(Clone, Copy)]
enum AreaRange {
    All,
    Small,
    Medium,
    Large,
}

impl AreaRange {
    fn contains(self, area: f64) -> bool {
        match self {
            Self::All => area <= 100_000.0 * 100_000.0,
            Self::Small => area <= 32.0 * 32.0,
            Self::Medium => area >= 32.0 * 32.0 && area <= 96.0 * 96.0,
            Self::Large => area >= 96.0 * 96.0 && area <= 100_000.0 * 100_000.0,
        }
    }
}

#[derive(Clone, Copy)]
struct PointMetric {
    ap: f64,
    recall: f64,
}

/// Evaluates COCO bounding boxes with image/category-independent greedy matching.
///
/// Matching follows the reference ordering and ignore rules: stable descending detection scores,
/// non-ignored GT before ignored GT, reusable crowd regions with intersection/detection-area IoU,
/// ignored matches removed from TP/FP, unmatched out-of-range detections ignored, and maxDets applied
/// per image before dataset accumulation.
pub fn evaluate_coco_bbox(
    ground_truth: &CocoGroundTruth,
    predictions: &CocoPredictions,
    config: &CocoEvalConfig,
) -> CocoEvaluation {
    let max1 = configured_max(config, 1);
    let max10 = configured_max(config, 10);
    let max100 = configured_max(config, 100);

    let all100 = evaluate_grid(ground_truth, predictions, config, AreaRange::All, max100);
    let small100 = evaluate_grid(ground_truth, predictions, config, AreaRange::Small, max100);
    let medium100 = evaluate_grid(ground_truth, predictions, config, AreaRange::Medium, max100);
    let large100 = evaluate_grid(ground_truth, predictions, config, AreaRange::Large, max100);
    let all1 = evaluate_grid(ground_truth, predictions, config, AreaRange::All, max1);
    let all10 = evaluate_grid(ground_truth, predictions, config, AreaRange::All, max10);

    let summary = CocoSummary {
        ap: grid_mean(&all100, |metric| metric.ap),
        ap50: threshold_mean(config, &all100, 0.50, |metric| metric.ap),
        ap75: threshold_mean(config, &all100, 0.75, |metric| metric.ap),
        ap_small: grid_mean(&small100, |metric| metric.ap),
        ap_medium: grid_mean(&medium100, |metric| metric.ap),
        ap_large: grid_mean(&large100, |metric| metric.ap),
        ar1: grid_mean(&all1, |metric| metric.recall),
        ar10: grid_mean(&all10, |metric| metric.recall),
        ar100: grid_mean(&all100, |metric| metric.recall),
        ar_small: grid_mean(&small100, |metric| metric.recall),
        ar_medium: grid_mean(&medium100, |metric| metric.recall),
        ar_large: grid_mean(&large100, |metric| metric.recall),
    };
    let mut categories: Vec<_> = ground_truth
        .categories
        .iter()
        .enumerate()
        .filter_map(|(index, category)| {
            let metrics = &all100[index];
            let ap = row_mean(metrics, |metric| metric.ap);
            ap.map(|value| CocoCategoryMetrics {
                category_id: category.id,
                ap: Some(value),
                ar100: row_mean(metrics, |metric| metric.recall),
            })
        })
        .collect();
    categories.sort_by_key(|metrics| metrics.category_id);
    CocoEvaluation {
        summary,
        categories,
    }
}

fn configured_max(config: &CocoEvalConfig, wanted: usize) -> usize {
    config
        .max_detections
        .iter()
        .copied()
        .find(|value| *value == wanted)
        .unwrap_or(wanted)
}

fn evaluate_grid(
    gt: &CocoGroundTruth,
    dt: &CocoPredictions,
    config: &CocoEvalConfig,
    area: AreaRange,
    max_det: usize,
) -> Vec<Vec<Option<PointMetric>>> {
    gt.categories
        .iter()
        .map(|category| {
            config
                .iou_thresholds
                .iter()
                .map(|threshold| {
                    evaluate_point(
                        gt,
                        dt,
                        category.id,
                        *threshold,
                        area,
                        max_det,
                        &config.recall_thresholds,
                    )
                })
                .collect()
        })
        .collect()
}

#[derive(Clone, Copy)]
struct DetectionOutcome {
    score: f64,
    true_positive: bool,
    ignored: bool,
    order: usize,
}

fn evaluate_point(
    gt: &CocoGroundTruth,
    dt: &CocoPredictions,
    category_id: u64,
    threshold: f64,
    area: AreaRange,
    max_det: usize,
    recall_thresholds: &[f64],
) -> Option<PointMetric> {
    let mut positives = 0usize;
    let mut outcomes = Vec::new();
    let mut order = 0usize;
    for image in &gt.images {
        let mut ground: Vec<_> = gt.annotations_for(image.id, category_id);
        ground.sort_by_key(|annotation| {
            annotation.ignore || annotation.iscrowd || !area.contains(annotation.area)
        });
        let ground_ignored: Vec<_> = ground
            .iter()
            .map(|annotation| {
                annotation.ignore || annotation.iscrowd || !area.contains(annotation.area)
            })
            .collect();
        positives += ground_ignored.iter().filter(|ignored| !**ignored).count();

        let mut detections = dt.detections_for(image.id, category_id);
        detections.sort_by(|left, right| right.score.total_cmp(&left.score));
        detections.truncate(max_det);
        let mut matched = vec![false; ground.len()];
        for detection in detections {
            let mut best_iou = threshold.min(1.0 - 1e-10);
            let mut best: Option<usize> = None;
            for (index, annotation) in ground.iter().enumerate() {
                if matched[index] && !annotation.iscrowd {
                    continue;
                }
                if let Some(previous) = best {
                    if !ground_ignored[previous] && ground_ignored[index] {
                        break;
                    }
                }
                let overlap = bbox_iou(detection.bbox, annotation.bbox, annotation.iscrowd);
                if overlap < best_iou {
                    continue;
                }
                best_iou = overlap;
                best = Some(index);
            }
            let (true_positive, ignored) = if let Some(index) = best {
                matched[index] = true;
                (!ground_ignored[index], ground_ignored[index])
            } else {
                (false, !area.contains(bbox_area(detection.bbox)))
            };
            outcomes.push(DetectionOutcome {
                score: detection.score,
                true_positive,
                ignored,
                order,
            });
            order += 1;
        }
    }
    if positives == 0 {
        return None;
    }
    outcomes.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then(left.order.cmp(&right.order))
    });
    let kept: Vec<_> = outcomes.iter().filter(|outcome| !outcome.ignored).collect();
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut recalls = Vec::with_capacity(kept.len());
    let mut precisions = Vec::with_capacity(kept.len());
    for outcome in kept {
        if outcome.true_positive {
            tp += 1;
        } else {
            fp += 1;
        }
        recalls.push(tp as f64 / positives as f64);
        precisions.push(tp as f64 / (tp + fp) as f64);
    }
    for index in (1..precisions.len()).rev() {
        precisions[index - 1] = precisions[index - 1].max(precisions[index]);
    }
    let ap = if recall_thresholds.is_empty() {
        0.0
    } else {
        recall_thresholds
            .iter()
            .map(|sample| {
                recalls
                    .iter()
                    .position(|recall| recall >= sample)
                    .map_or(0.0, |index| precisions[index])
            })
            .sum::<f64>()
            / recall_thresholds.len() as f64
    };
    Some(PointMetric {
        ap,
        recall: tp as f64 / positives as f64,
    })
}

fn bbox_area(bbox: [f64; 4]) -> f64 {
    bbox[2] * bbox[3]
}

fn bbox_iou(detection: [f64; 4], ground: [f64; 4], crowd: bool) -> f64 {
    let left = detection[0].max(ground[0]);
    let top = detection[1].max(ground[1]);
    let right = (detection[0] + detection[2]).min(ground[0] + ground[2]);
    let bottom = (detection[1] + detection[3]).min(ground[1] + ground[3]);
    let intersection = (right - left).max(0.0) * (bottom - top).max(0.0);
    let detection_area = bbox_area(detection);
    let denominator = if crowd {
        detection_area
    } else {
        detection_area + bbox_area(ground) - intersection
    };
    if denominator > 0.0 {
        intersection / denominator
    } else {
        0.0
    }
}

fn row_mean(row: &[Option<PointMetric>], value: impl Fn(PointMetric) -> f64) -> Option<f64> {
    mean(row.iter().filter_map(|metric| metric.map(&value)))
}

fn grid_mean(grid: &[Vec<Option<PointMetric>>], value: impl Fn(PointMetric) -> f64) -> Option<f64> {
    mean(
        grid.iter()
            .flat_map(|row| row.iter())
            .filter_map(|metric| metric.map(&value)),
    )
}

fn threshold_mean(
    config: &CocoEvalConfig,
    grid: &[Vec<Option<PointMetric>>],
    threshold: f64,
    value: impl Fn(PointMetric) -> f64,
) -> Option<f64> {
    let index = config
        .iou_thresholds
        .iter()
        .position(|candidate| (*candidate - threshold).abs() < 1e-9)?;
    mean(
        grid.iter()
            .filter_map(|row| row.get(index).copied().flatten())
            .map(value),
    )
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, count) = values.fold((0.0, 0usize), |(sum, count), value| {
        (sum + value, count + 1)
    });
    (count != 0).then_some(sum / count as f64)
}

/// Evaluator implementation identity recorded by a COCO run artifact.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct CocoEvaluatorProvenance {
    /// Evaluator implementation name.
    pub name: String,
    /// Specification, paper, implementation, or compatibility reference.
    pub reference: Option<String>,
    /// Published modelfold package version.
    pub modelfold_version: String,
    /// More precise source-tree or evaluator code version when available.
    pub code_version: Option<String>,
}

/// Model identity recorded by a COCO run artifact.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct CocoModelProvenance {
    /// Model name.
    pub name: String,
    /// Model producer or organization.
    pub producer: Option<String>,
    /// Model/checkpoint revision.
    pub revision: Option<String>,
    /// Checkpoint path, registry location, or URI.
    pub checkpoint_uri: Option<String>,
    /// BLAKE3 of the exact checkpoint bytes.
    pub checkpoint_blake3: Option<String>,
    /// Checkpoint license identifier or text reference.
    pub checkpoint_license: Option<String>,
    /// Preprocessing pipeline revision.
    pub preprocess_revision: Option<String>,
}

/// Runtime environment recorded by a COCO run artifact.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct CocoEnvironmentProvenance {
    /// Exact process argument vector.
    pub command_argv: Vec<String>,
    /// Git commit of the invoking source tree.
    pub git_commit: Option<String>,
    /// Rust compilation target triple.
    pub target: Option<String>,
    /// Host name.
    pub hostname: Option<String>,
    /// Operating-system identity.
    pub operating_system: Option<String>,
    /// CPU architecture.
    pub architecture: Option<String>,
    /// Optional accelerator identity.
    pub accelerator: Option<String>,
}

/// Inputs and outputs recorded by a COCO run artifact.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct CocoMeasurementProvenance {
    /// End-to-end wall-clock duration in nanoseconds.
    pub wall_time_ns: Option<u64>,
    /// Peak resident set size in bytes.
    pub peak_rss_bytes: Option<u64>,
    /// Peak accelerator memory use in bytes.
    pub peak_vram_bytes: Option<u64>,
    /// Ground-truth source provenance.
    pub ground_truth: CocoSourceProvenance,
    /// Prediction source provenance.
    pub predictions: CocoSourceProvenance,
    /// Full aggregate and per-category bbox evaluation.
    pub evaluation: CocoEvaluation,
}

/// Deterministic, machine-readable record of one COCO bbox evaluation run.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct CocoRunArtifact {
    /// Stable artifact schema identity.
    pub schema: String,
    /// Artifact schema version.
    pub schema_version: u64,
    /// Caller-assigned unique run identity.
    pub run_id: String,
    /// Artifact creation time in Unix epoch nanoseconds.
    pub created_at_ns: Option<u64>,
    /// Evaluator identity and implementation versions.
    pub evaluator: CocoEvaluatorProvenance,
    /// Model provenance.
    pub model: CocoModelProvenance,
    /// Environment provenance.
    pub environment: CocoEnvironmentProvenance,
    /// Measurement provenance and results.
    pub measurement: CocoMeasurementProvenance,
    /// BLAKE3 of canonical JSON with this field set to the empty string.
    pub content_hash: String,
}

impl CocoRunArtifact {
    /// Creates and seals a version-one artifact.
    pub fn new(
        run_id: String,
        created_at_ns: Option<u64>,
        evaluator: CocoEvaluatorProvenance,
        model: CocoModelProvenance,
        environment: CocoEnvironmentProvenance,
        measurement: CocoMeasurementProvenance,
    ) -> Self {
        let mut artifact = Self {
            schema: "modelfold.coco.run".into(),
            schema_version: 1,
            run_id,
            created_at_ns,
            evaluator,
            model,
            environment,
            measurement,
            content_hash: String::new(),
        };
        artifact.content_hash = artifact.expected_content_hash();
        artifact
    }

    /// Renders deterministic compact JSON using wirefold's universal `Term` codec.
    pub fn to_json(&self) -> String {
        render_surface(&self.to_term(), Surface::Json)
    }

    /// Parses and verifies a deterministic artifact JSON document.
    pub fn from_json(json: &str) -> Result<Self, CocoError> {
        let term =
            parse_surface(Surface::Json, json).map_err(|error| CocoError::Json(error.msg))?;
        let artifact =
            <Self as AsTerm>::from_term(&term).map_err(|error| CocoError::Shape(error.msg))?;
        if artifact.content_hash != artifact.expected_content_hash() {
            return Err(CocoError::ContentHashMismatch);
        }
        Ok(artifact)
    }

    /// Recomputes the canonical payload hash.
    pub fn expected_content_hash(&self) -> String {
        let mut payload = self.clone();
        payload.content_hash.clear();
        to_hex(&blake3(
            render_surface(&payload.to_term(), Surface::Json).as_bytes(),
        ))
    }
}

fn parse_image(term: &SyntaxTerm, index: usize) -> Result<CocoImage, CocoError> {
    let fields = object(term, &format!("images[{index}]"))?;
    Ok(CocoImage {
        id: required_u64(fields, "id")?,
        width: optional_u64(fields, "width")?,
        height: optional_u64(fields, "height")?,
        file_name: optional_string(fields, "file_name")?,
    })
}

fn parse_category(term: &SyntaxTerm, index: usize) -> Result<CocoCategory, CocoError> {
    let fields = object(term, &format!("categories[{index}]"))?;
    Ok(CocoCategory {
        id: required_u64(fields, "id")?,
        name: optional_string(fields, "name")?,
        supercategory: optional_string(fields, "supercategory")?,
    })
}

fn parse_annotation(term: &SyntaxTerm, index: usize) -> Result<CocoAnnotation, CocoError> {
    let fields = object(term, &format!("annotations[{index}]"))?;
    let bbox = required_bbox(fields, "bbox")?;
    let area = optional_f64(fields, "area")?.unwrap_or_else(|| bbox_area(bbox));
    validate_nonnegative_finite(area, "annotation area")?;
    Ok(CocoAnnotation {
        id: required_u64(fields, "id")?,
        image_id: required_u64(fields, "image_id")?,
        category_id: required_u64(fields, "category_id")?,
        bbox,
        area,
        iscrowd: optional_boolish(fields, "iscrowd")?.unwrap_or(false),
        ignore: optional_boolish(fields, "ignore")?.unwrap_or(false),
    })
}

fn parse_detection(term: &SyntaxTerm, index: usize) -> Result<CocoDetection, CocoError> {
    let fields = object(term, &format!("predictions[{index}]"))?;
    let score = required_f64(fields, "score")?;
    validate_nonnegative_finite(score, "prediction score")?;
    Ok(CocoDetection {
        id: optional_u64(fields, "id")?,
        image_id: required_u64(fields, "image_id")?,
        category_id: required_u64(fields, "category_id")?,
        bbox: required_bbox(fields, "bbox")?,
        score,
    })
}

fn reject_duplicate_ids(
    kind: &'static str,
    ids: impl Iterator<Item = u64>,
) -> Result<(), CocoError> {
    let counts = ids.count_by(|id| id);
    if let Some((id, _)) = counts.iter().find(|(_, count)| **count > 1) {
        return Err(CocoError::DuplicateId { kind, id: *id });
    }
    Ok(())
}

fn reject_duplicate_optional_ids(ids: impl Iterator<Item = u64>) -> Result<(), CocoError> {
    reject_duplicate_ids("prediction", ids)
}

fn object<'a>(
    term: &'a SyntaxTerm,
    context: &str,
) -> Result<&'a [(String, SyntaxTerm)], CocoError> {
    match term {
        SyntaxTerm::Bu(fields) => Ok(fields),
        _ => Err(CocoError::Shape(format!("{context} must be an object"))),
    }
}

fn field<'a>(fields: &'a [(String, SyntaxTerm)], name: &str) -> Option<&'a SyntaxTerm> {
    fields
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value)
}

fn array_field<'a>(
    fields: &'a [(String, SyntaxTerm)],
    name: &str,
) -> Result<&'a [SyntaxTerm], CocoError> {
    match field(fields, name) {
        Some(SyntaxTerm::Fourth(values)) => Ok(values),
        _ => Err(CocoError::Shape(format!("{name} must be an array"))),
    }
}

fn number_text<'a>(fields: &'a [(String, SyntaxTerm)], name: &str) -> Result<&'a str, CocoError> {
    match field(fields, name) {
        Some(SyntaxTerm::B(Atom::Num(value))) => Ok(value),
        _ => Err(CocoError::Shape(format!("{name} must be a number"))),
    }
}

fn required_u64(fields: &[(String, SyntaxTerm)], name: &str) -> Result<u64, CocoError> {
    number_text(fields, name)?
        .parse()
        .map_err(|_| CocoError::InvalidNumber(format!("{name} must be a non-negative integer")))
}

fn optional_u64(fields: &[(String, SyntaxTerm)], name: &str) -> Result<Option<u64>, CocoError> {
    match field(fields, name) {
        None | Some(SyntaxTerm::Nb) => Ok(None),
        Some(SyntaxTerm::B(Atom::Num(value))) => value.parse().map(Some).map_err(|_| {
            CocoError::InvalidNumber(format!("{name} must be a non-negative integer"))
        }),
        _ => Err(CocoError::Shape(format!("{name} must be a number"))),
    }
}

fn required_f64(fields: &[(String, SyntaxTerm)], name: &str) -> Result<f64, CocoError> {
    number_text(fields, name)?
        .parse()
        .map_err(|_| CocoError::InvalidNumber(format!("{name} must be finite")))
}

fn optional_f64(fields: &[(String, SyntaxTerm)], name: &str) -> Result<Option<f64>, CocoError> {
    match field(fields, name) {
        None | Some(SyntaxTerm::Nb) => Ok(None),
        Some(SyntaxTerm::B(Atom::Num(value))) => value
            .parse()
            .map(Some)
            .map_err(|_| CocoError::InvalidNumber(format!("{name} must be finite"))),
        _ => Err(CocoError::Shape(format!("{name} must be a number"))),
    }
}

fn optional_string(
    fields: &[(String, SyntaxTerm)],
    name: &str,
) -> Result<Option<String>, CocoError> {
    match field(fields, name) {
        None | Some(SyntaxTerm::Nb) => Ok(None),
        Some(SyntaxTerm::B(Atom::Str(value))) => Ok(Some(value.clone())),
        _ => Err(CocoError::Shape(format!("{name} must be a string"))),
    }
}

fn optional_boolish(
    fields: &[(String, SyntaxTerm)],
    name: &str,
) -> Result<Option<bool>, CocoError> {
    match field(fields, name) {
        None | Some(SyntaxTerm::Nb) => Ok(None),
        Some(SyntaxTerm::B(Atom::Bool(value))) => Ok(Some(*value)),
        Some(SyntaxTerm::B(Atom::Num(value))) if value == "0" => Ok(Some(false)),
        Some(SyntaxTerm::B(Atom::Num(value))) if value == "1" => Ok(Some(true)),
        _ => Err(CocoError::Shape(format!("{name} must be boolean or 0/1"))),
    }
}

fn required_bbox(fields: &[(String, SyntaxTerm)], name: &str) -> Result<[f64; 4], CocoError> {
    let Some(SyntaxTerm::Fourth(values)) = field(fields, name) else {
        return Err(CocoError::Shape(format!("{name} must be an array")));
    };
    if values.len() != 4 {
        return Err(CocoError::Shape(format!(
            "{name} must contain four numbers"
        )));
    }
    let mut bbox = [0.0_f64; 4];
    for (index, value) in values.iter().enumerate() {
        let SyntaxTerm::B(Atom::Num(number)) = value else {
            return Err(CocoError::Shape(format!(
                "{name}[{index}] must be a number"
            )));
        };
        bbox[index] = number
            .parse()
            .map_err(|_| CocoError::InvalidNumber(format!("{name}[{index}] must be finite")))?;
        if !bbox[index].is_finite() {
            return Err(CocoError::InvalidNumber(format!(
                "{name}[{index}] must be finite"
            )));
        }
    }
    if bbox[2] < 0.0 || bbox[3] < 0.0 {
        return Err(CocoError::InvalidNumber(format!(
            "{name} width and height must be non-negative"
        )));
    }
    Ok(bbox)
}

fn validate_nonnegative_finite(value: f64, context: &str) -> Result<(), CocoError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(CocoError::InvalidNumber(format!(
            "{context} must be finite and non-negative"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gt(annotations: &str, categories: &str) -> CocoGroundTruth {
        CocoGroundTruth::from_json(&format!(
            r#"{{"images":[{{"id":1}},{{"id":2}}],"categories":{categories},"annotations":{annotations}}}"#
        ))
        .unwrap()
    }

    fn predictions(json: &str, gt: &CocoGroundTruth) -> CocoPredictions {
        CocoPredictions::from_json(json, gt).unwrap()
    }

    fn one_threshold() -> CocoEvalConfig {
        CocoEvalConfig {
            iou_thresholds: vec![0.5],
            recall_thresholds: (0..=100).map(|i| i as f64 / 100.0).collect(),
            max_detections: vec![1, 10, 100],
        }
    }

    #[test]
    fn imports_fractional_boxes_and_records_exact_source() {
        let json = r#"{"images":[{"id":1}],"categories":[{"id":7}],"annotations":[{"id":9,"image_id":1,"category_id":7,"bbox":[0.25,-1.5,3.75,4.5]}]}"#;
        let imported = CocoGroundTruth::from_json_with_source(
            Some("memory://gt.json".into()),
            json.as_bytes(),
        )
        .unwrap();
        assert_eq!(imported.annotations[0].bbox, [0.25, -1.5, 3.75, 4.5]);
        assert_eq!(imported.annotations[0].area, 16.875);
        assert_eq!(imported.provenance.size_bytes, json.len() as u64);
        assert_eq!(imported.provenance.blake3, to_hex(&blake3(json.as_bytes())));
        assert_eq!(imported.annotations_for(1, 7).len(), 1);
    }

    #[test]
    fn rejects_duplicate_ids_unknown_refs_and_invalid_numbers() {
        let duplicate = r#"{"images":[{"id":1},{"id":1}],"categories":[],"annotations":[]}"#;
        assert!(matches!(
            CocoGroundTruth::from_json(duplicate),
            Err(CocoError::DuplicateId {
                kind: "image",
                id: 1
            })
        ));
        let unknown = r#"{"images":[{"id":1}],"categories":[{"id":2}],"annotations":[{"id":3,"image_id":9,"category_id":2,"bbox":[0,0,1,1]}]}"#;
        assert!(matches!(
            CocoGroundTruth::from_json(unknown),
            Err(CocoError::UnknownReference {
                kind: "image",
                id: 9
            })
        ));
        let negative = r#"{"images":[{"id":1}],"categories":[{"id":2}],"annotations":[{"id":3,"image_id":1,"category_id":2,"bbox":[0,0,-1,1]}]}"#;
        assert!(matches!(
            CocoGroundTruth::from_json(negative),
            Err(CocoError::InvalidNumber(_))
        ));
        let base = gt("[]", r#"[{"id":1}]"#);
        assert!(matches!(
            CocoPredictions::from_json(
                r#"[{"image_id":1,"category_id":1,"bbox":[0,0,1,1],"score":1e999}]"#,
                &base
            ),
            Err(CocoError::InvalidNumber(_))
        ));
    }

    #[test]
    fn duplicate_detection_is_a_false_positive() {
        let ground = gt(
            r#"[{"id":1,"image_id":1,"category_id":1,"bbox":[0,0,10,10]},{"id":2,"image_id":1,"category_id":1,"bbox":[20,0,10,10]}]"#,
            r#"[{"id":1}]"#,
        );
        let detected = predictions(
            r#"[{"image_id":1,"category_id":1,"bbox":[0,0,10,10],"score":0.9},{"image_id":1,"category_id":1,"bbox":[0,0,10,10],"score":0.8},{"image_id":1,"category_id":1,"bbox":[20,0,10,10],"score":0.7}]"#,
            &ground,
        );
        let metric =
            evaluate_point(&ground, &detected, 1, 0.5, AreaRange::All, 100, &[0.0, 1.0]).unwrap();
        assert_eq!(metric.recall, 1.0);
        assert!((metric.ap - 5.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn crowd_uses_detection_area_denominator_and_absorbs_duplicates() {
        let ground = gt(
            r#"[{"id":1,"image_id":1,"category_id":1,"bbox":[0,0,100,100],"iscrowd":1},{"id":2,"image_id":2,"category_id":1,"bbox":[0,0,10,10]}]"#,
            r#"[{"id":1}]"#,
        );
        let detected = predictions(
            r#"[{"image_id":1,"category_id":1,"bbox":[10,10,5,5],"score":0.99},{"image_id":1,"category_id":1,"bbox":[20,20,5,5],"score":0.98},{"image_id":2,"category_id":1,"bbox":[0,0,10,10],"score":0.5}]"#,
            &ground,
        );
        let result = evaluate_coco_bbox(&ground, &detected, &one_threshold());
        assert_eq!(result.summary.ap, Some(1.0));
        assert_eq!(result.summary.ar100, Some(1.0));
    }

    #[test]
    fn ignored_gt_does_not_enter_denominator_or_create_fp() {
        let ground = gt(
            r#"[{"id":1,"image_id":1,"category_id":1,"bbox":[0,0,10,10],"ignore":1},{"id":2,"image_id":2,"category_id":1,"bbox":[0,0,10,10]}]"#,
            r#"[{"id":1}]"#,
        );
        let detected = predictions(
            r#"[{"image_id":1,"category_id":1,"bbox":[0,0,10,10],"score":0.99},{"image_id":2,"category_id":1,"bbox":[0,0,10,10],"score":0.5}]"#,
            &ground,
        );
        assert_eq!(
            evaluate_coco_bbox(&ground, &detected, &one_threshold())
                .summary
                .ap,
            Some(1.0)
        );
    }

    #[test]
    fn area_filter_ignores_out_of_range_unmatched_detections() {
        let ground = gt(
            r#"[{"id":1,"image_id":1,"category_id":1,"bbox":[0,0,10,10]}]"#,
            r#"[{"id":1}]"#,
        );
        let detected = predictions(
            r#"[{"image_id":1,"category_id":1,"bbox":[100,100,100,100],"score":0.99},{"image_id":1,"category_id":1,"bbox":[0,0,10,10],"score":0.5}]"#,
            &ground,
        );
        let metric = evaluate_point(
            &ground,
            &detected,
            1,
            0.5,
            AreaRange::Small,
            100,
            &[0.0, 1.0],
        )
        .unwrap();
        assert_eq!(metric.ap, 1.0);
    }

    #[test]
    fn max_det_is_applied_per_image() {
        let ground = gt(
            r#"[{"id":1,"image_id":1,"category_id":1,"bbox":[0,0,10,10]},{"id":2,"image_id":2,"category_id":1,"bbox":[0,0,10,10]}]"#,
            r#"[{"id":1}]"#,
        );
        let detected = predictions(
            r#"[{"image_id":1,"category_id":1,"bbox":[0,0,10,10],"score":0.9},{"image_id":2,"category_id":1,"bbox":[0,0,10,10],"score":0.8}]"#,
            &ground,
        );
        let metric =
            evaluate_point(&ground, &detected, 1, 0.5, AreaRange::All, 1, &[0.0, 1.0]).unwrap();
        assert_eq!(metric.recall, 1.0);
    }

    #[test]
    fn precision_uses_101_point_envelope() {
        let ground = gt(
            r#"[{"id":1,"image_id":1,"category_id":1,"bbox":[0,0,10,10]},{"id":2,"image_id":1,"category_id":1,"bbox":[20,0,10,10]}]"#,
            r#"[{"id":1}]"#,
        );
        let detected = predictions(
            r#"[{"image_id":1,"category_id":1,"bbox":[0,0,10,10],"score":0.9},{"image_id":1,"category_id":1,"bbox":[100,0,10,10],"score":0.8},{"image_id":1,"category_id":1,"bbox":[20,0,10,10],"score":0.7}]"#,
            &ground,
        );
        let metric = evaluate_point(
            &ground,
            &detected,
            1,
            0.5,
            AreaRange::All,
            100,
            &one_threshold().recall_thresholds,
        )
        .unwrap();
        let expected = (51.0 * 1.0 + 50.0 * (2.0 / 3.0)) / 101.0;
        assert!(
            (metric.ap - expected).abs() < 1e-12,
            "{} != {expected}",
            metric.ap
        );
    }

    #[test]
    fn categories_without_ground_truth_are_excluded() {
        let ground = gt(
            r#"[{"id":1,"image_id":1,"category_id":1,"bbox":[0,0,10,10]}]"#,
            r#"[{"id":1},{"id":2}]"#,
        );
        let detected = predictions("[]", &ground);
        let result = evaluate_coco_bbox(&ground, &detected, &one_threshold());
        assert_eq!(result.summary.ap, Some(0.0));
        assert_eq!(result.categories.len(), 1);
        assert_eq!(result.categories[0].category_id, 1);
    }

    #[test]
    fn standard_defaults_have_expected_grids() {
        let config = CocoEvalConfig::default();
        assert_eq!(config.iou_thresholds.len(), 10);
        assert_eq!(config.recall_thresholds.len(), 101);
        assert_eq!(config.max_detections, [1, 10, 100]);
        assert!((config.iou_thresholds[9] - 0.95).abs() < 1e-12);
    }

    #[test]
    fn artifact_json_roundtrip_and_hash_are_deterministic() {
        let ground = gt("[]", r#"[{"id":1}]"#);
        let detected = predictions("[]", &ground);
        let evaluation = evaluate_coco_bbox(&ground, &detected, &CocoEvalConfig::default());
        let artifact = CocoRunArtifact::new(
            "run-2026-08-11-001".into(),
            Some(1_786_406_400_000_000_000),
            CocoEvaluatorProvenance {
                name: "modelfold-coco-bbox".into(),
                reference: Some("COCOeval bbox compatibility".into()),
                modelfold_version: env!("CARGO_PKG_VERSION").into(),
                code_version: Some("coco-v1".into()),
            },
            CocoModelProvenance {
                name: "detector".into(),
                producer: Some("TWN".into()),
                revision: Some("abc".into()),
                checkpoint_uri: Some("file:///models/detector.seed".into()),
                checkpoint_blake3: Some("0123456789abcdef".into()),
                checkpoint_license: Some("Apache-2.0".into()),
                preprocess_revision: Some("letterbox-v2".into()),
            },
            CocoEnvironmentProvenance {
                command_argv: vec!["coco-eval".into(), "predictions.json".into()],
                git_commit: Some("deadbeef".into()),
                target: Some("x86_64-unknown-linux-gnu".into()),
                hostname: Some("eval-host".into()),
                operating_system: Some("linux".into()),
                architecture: Some("x86_64".into()),
                accelerator: Some("NVIDIA test GPU".into()),
            },
            CocoMeasurementProvenance {
                wall_time_ns: Some(42_000_000),
                peak_rss_bytes: Some(128 * 1024 * 1024),
                peak_vram_bytes: Some(256 * 1024 * 1024),
                ground_truth: ground.provenance.clone(),
                predictions: detected.provenance.clone(),
                evaluation: evaluation.clone(),
            },
        );
        let json = artifact.to_json();
        let decoded = CocoRunArtifact::from_json(&json).unwrap();
        assert_eq!(decoded, artifact);
        assert_eq!(decoded.schema, "modelfold.coco.run");
        assert_eq!(decoded.run_id, "run-2026-08-11-001");
        assert_eq!(decoded.model.producer.as_deref(), Some("TWN"));
        assert_eq!(decoded.environment.command_argv.len(), 2);
        assert_eq!(decoded.measurement.wall_time_ns, Some(42_000_000));
        assert_eq!(decoded.measurement.evaluation, evaluation);
        assert_eq!(decoded.measurement.ground_truth, ground.provenance);
        assert_eq!(decoded.measurement.predictions, detected.provenance);
        assert_eq!(artifact.to_json(), json);
        let tampered = json.replace("detector", "other");
        assert_eq!(
            CocoRunArtifact::from_json(&tampered),
            Err(CocoError::ContentHashMismatch)
        );
    }
}
