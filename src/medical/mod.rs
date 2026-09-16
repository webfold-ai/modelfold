//! Domain-specific medical model folds.

/// DICOM Part 10 metadata and native monochrome pixel ingestion.
/// Convolutional patch encoder trained by folding — O(1) per patch, flat RAM, streaming,
/// arbitrary slice count. The answer to the moment lift's rearrangement-invariance wall.
pub mod convfold;
pub mod dicom;

/// RSNA knee: the routed-regional-moment lift, the label-noise-corrected AUC ruler, and the
/// series-composition reservoir baseline (`REG-4`).
pub mod knee;

/// MSX knee-MRI study formats and feature extraction.
pub mod msx;

/// RSNA knee report → four-state label extractor (report/label lift).
pub mod report;
