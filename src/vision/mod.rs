//! Shared, model-neutral computer-vision geometry, outputs, post-processing, and metrics.

#[cfg(feature = "vision-teachers")]
pub mod clip;
pub mod coco;
pub mod corpus;
pub mod dataset;
pub mod depth;
pub mod face;
pub mod geometry;
pub mod metric;
pub mod model;
pub mod observation;
pub mod post;
#[cfg(feature = "vision-teachers")]
pub mod sam2;
#[cfg(all(feature = "vision-teachers", feature = "gpu"))]
mod sam2_gpu;
pub mod track;
pub mod wire;

#[cfg(feature = "vision-teachers")]
pub use clip::{ClipL14, ClipTokens};
pub use coco::{
    evaluate_coco_bbox, CocoAnnotation, CocoCategory, CocoCategoryMetrics, CocoDetection,
    CocoEnvironmentProvenance, CocoError, CocoEvalConfig, CocoEvaluation, CocoEvaluatorProvenance,
    CocoGroundTruth, CocoImage, CocoMeasurementProvenance, CocoModelProvenance, CocoPredictions,
    CocoRunArtifact, CocoSourceProvenance, CocoSummary,
};
pub use corpus::{
    bom_from_log, content_digest, schema_digest, ArtifactKind, BomArtifact, BomAttestation,
    BomCode, BomEnvironment, BomEvidence, BomInput, BomModel, CorpusCatalog, CorpusDataset,
    CorpusError, CorpusLogEntry, DatasetRevision, FieldKind, FieldSchema, MediaRef,
};
pub use dataset::{DatasetCatalog, Sample};
pub use depth::{CameraIntrinsics, DepthUnit, PointCloud};
pub use face::{FaceAnalysis, SubjectGallery};
pub use geometry::{ExactRatio, Rect};
pub use model::{Detector, Embedder, ImageView, PromptedSegmenter};
pub use observation::{
    Geometry, Keypoint, Mask, MaskData, MaskRun, Observation, OrientedRect, Point2, Point3,
};
pub use post::{NmsMode, ScoredRect};
pub use track::{TrackConfig, TrackLifecycle, TrackSnapshot, Tracker};
