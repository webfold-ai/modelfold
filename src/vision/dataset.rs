//! Exact-ID sample catalog and deterministic vision-curation queries.
//!
//! The catalog uses [`apeiron::map::hashtrinity::Table`] rather than an ordered index. ID
//! lookup and membership are expected `O(1)` and use the table's exact stored-key
//! comparison. Views resolve an explicit ID list in its given order. Curation
//! queries scan the catalog and then sort their results; they are not `O(1)`.

use apeiron::map::hashtrinity::Table;

use super::metric::match_detections;
use super::observation::{Geometry, Observation};
use super::post::{sort_by_score, ScoredRect};

/// Dataset-level origin and revision information for one sample.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SampleProvenance {
    /// Name or URI of the source dataset.
    pub source: Option<String>,
    /// Identifier used for this sample by the source dataset.
    pub source_sample_id: Option<String>,
    /// Importer, annotator, or pipeline revision.
    pub revision: Option<String>,
    /// Import time in nanoseconds since the Unix epoch, when known.
    pub imported_at_ns: Option<i64>,
    /// Last update time in nanoseconds since the Unix epoch, when known.
    pub updated_at_ns: Option<i64>,
}

/// One media sample and its attached labels.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    /// Stable catalog identifier.
    pub id: String,
    /// Local path, object URI, or network URI for the media.
    pub media_uri: String,
    /// Dataset split such as `train`, `validation`, or `test`.
    pub split: Option<String>,
    /// Ordered unique tags. Catalog tag operations preserve this order.
    pub tags: Vec<String>,
    /// Media width in pixels, when known.
    pub width: Option<u32>,
    /// Media height in pixels, when known.
    pub height: Option<u32>,
    /// Number of frames, when known. Images commonly use `Some(1)`.
    pub frame_count: Option<u64>,
    /// Dataset annotations.
    pub ground_truth: Vec<Observation>,
    /// Model outputs attached for evaluation or curation.
    pub predictions: Vec<Observation>,
    /// Dataset-level source and revision metadata.
    pub provenance: SampleProvenance,
}

impl Sample {
    /// Creates an unlabeled sample with no optional metadata.
    pub fn new(id: impl Into<String>, media_uri: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            media_uri: media_uri.into(),
            split: None,
            tags: Vec::new(),
            width: None,
            height: None,
            frame_count: None,
            ground_truth: Vec::new(),
            predictions: Vec::new(),
            provenance: SampleProvenance::default(),
        }
    }
}

/// Per-sample detection errors for one pre-grouped rectangle class.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SampleErrorSummary {
    /// Stable sample identifier.
    pub sample_id: String,
    /// Class whose rectangle observations were evaluated.
    pub class_id: u32,
    /// Number of ground-truth rectangles in the class.
    pub ground_truth: usize,
    /// Number of predicted rectangles in the class.
    pub predictions: usize,
    /// Predictions greedily matched to an unclaimed ground truth.
    pub true_positives: usize,
    /// Predictions with no match at the requested IoU threshold.
    pub false_positives: usize,
    /// Ground truths left unmatched at the requested IoU threshold.
    pub false_negatives: usize,
}

/// A sample selected because at least one prediction has a low confidence.
#[derive(Clone, Debug, PartialEq)]
pub struct LowConfidenceSample {
    /// Stable sample identifier.
    pub sample_id: String,
    /// Lowest finite or non-finite attached prediction score below the threshold.
    pub minimum_score: f32,
}

/// Exact-ID dataset catalog backed by `apeiron`.
#[derive(Clone, Debug, Default)]
pub struct DatasetCatalog {
    samples: Table<String, Sample>,
}

impl DatasetCatalog {
    /// Creates an empty catalog.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty catalog sized for `capacity` samples.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            samples: Table::with_capacity(capacity),
        }
    }

    /// Inserts a sample only when its exact ID is absent.
    ///
    /// Returns `true` when inserted and `false` when the ID already exists.
    /// Expected complexity is `O(1)`.
    pub fn insert(&mut self, sample: Sample) -> bool {
        if self.contains(&sample.id) {
            return false;
        }
        let id = sample.id.clone();
        self.samples.put(id, sample);
        true
    }

    /// Inserts or replaces a sample by its stable ID in expected `O(1)` time.
    pub fn upsert(&mut self, sample: Sample) {
        let id = sample.id.clone();
        self.samples.put(id, sample);
    }

    /// Returns a sample after an exact stored-string comparison.
    ///
    /// Expected complexity is `O(1)`.
    pub fn get(&self, id: &str) -> Option<&Sample> {
        self.samples.get_exact_at(id)
    }

    /// Tests exact ID membership in expected `O(1)` time.
    pub fn contains(&self, id: &str) -> bool {
        self.get(id).is_some()
    }

    /// Returns the number of catalog samples in `O(1)` time.
    pub fn count(&self) -> usize {
        self.samples.len()
    }

    /// Replaces the predictions attached to an existing sample.
    ///
    /// `Table` has no exact-key mutable borrowed projection. This operation
    /// therefore performs an exact read, clones the full sample, changes the
    /// clone, and puts it back. Lookup is expected `O(1)`, while cloning costs
    /// `O(sample payload)`.
    pub fn attach_predictions(&mut self, id: &str, predictions: Vec<Observation>) -> bool {
        self.update_sample(id, |sample| sample.predictions = predictions)
    }

    /// Replaces the ground truth attached to an existing sample.
    ///
    /// This uses the documented exact read-clone-put update and therefore
    /// costs `O(sample payload)` in addition to expected `O(1)` table work.
    pub fn attach_ground_truth(&mut self, id: &str, ground_truth: Vec<Observation>) -> bool {
        self.update_sample(id, |sample| sample.ground_truth = ground_truth)
    }

    /// Adds a tag if the sample exists and does not already carry it.
    ///
    /// Returns whether the tag was added. This uses exact read-clone-put and
    /// scans the sample's tags, so its cost is `O(sample payload + tags)`.
    pub fn add_tag(&mut self, id: &str, tag: impl Into<String>) -> bool {
        let tag = tag.into();
        let Some(mut sample) = self.get(id).cloned() else {
            return false;
        };
        if sample.tags.iter().any(|existing| existing == &tag) {
            return false;
        }
        sample.tags.push(tag);
        self.samples.put(sample.id.clone(), sample);
        true
    }

    /// Removes all occurrences of a tag from an existing sample.
    ///
    /// Returns whether a tag was removed. This uses exact read-clone-put and
    /// costs `O(sample payload + tags)`.
    pub fn remove_tag(&mut self, id: &str, tag: &str) -> bool {
        let Some(mut sample) = self.get(id).cloned() else {
            return false;
        };
        let old_len = sample.tags.len();
        sample.tags.retain(|existing| existing != tag);
        if sample.tags.len() == old_len {
            return false;
        }
        self.samples.put(sample.id.clone(), sample);
        true
    }

    /// Resolves exact IDs in the caller's order, preserving duplicates and skipping misses.
    ///
    /// Complexity is expected `O(ids)` table work. The result is deterministic
    /// because it does not depend on the table's arbitrary iteration order.
    pub fn view<'a>(&'a self, ids: &[&str]) -> Vec<&'a Sample> {
        ids.iter().filter_map(|id| self.get(id)).collect()
    }

    /// Returns detection errors for one sample and one pre-grouped class.
    ///
    /// Only [`Geometry::Rect`] values whose observation `class_id` equals
    /// `class_id` participate. Predictions are stably sorted by confidence;
    /// missing scores sort as negative infinity. Matching reuses the vision
    /// metric's greedy IoU matcher. Complexity is
    /// `O(p log p + p * g)` for `p` predictions and `g` ground truths.
    pub fn error_summary(
        &self,
        id: &str,
        class_id: u32,
        threshold_num: u128,
        threshold_den: u128,
    ) -> Option<SampleErrorSummary> {
        self.get(id)
            .map(|sample| summarize_errors(sample, class_id, threshold_num, threshold_den))
    }

    /// Scans for samples containing false-positive rectangle predictions.
    ///
    /// Results are sorted by sample ID. For `n` samples this is an `O(n)`
    /// catalog scan plus each sample's `O(p log p + p * g)` matching cost.
    pub fn false_positive_candidates(
        &self,
        class_id: u32,
        threshold_num: u128,
        threshold_den: u128,
    ) -> Vec<SampleErrorSummary> {
        self.error_candidates(class_id, threshold_num, threshold_den, |summary| {
            summary.false_positives > 0
        })
    }

    /// Scans for samples containing unmatched ground-truth rectangles.
    ///
    /// Results are sorted by sample ID. For `n` samples this is an `O(n)`
    /// catalog scan plus each sample's `O(p log p + p * g)` matching cost.
    pub fn false_negative_candidates(
        &self,
        class_id: u32,
        threshold_num: u128,
        threshold_den: u128,
    ) -> Vec<SampleErrorSummary> {
        self.error_candidates(class_id, threshold_num, threshold_den, |summary| {
            summary.false_negatives > 0
        })
    }

    /// Scans for samples with any prediction score strictly below `threshold`.
    ///
    /// Predictions without a score are ignored. Results sort by minimum score,
    /// then sample ID, using `f32::total_cmp` for deterministic non-finite values.
    /// Complexity is `O(n + predictions + matches log matches)`.
    pub fn low_confidence_samples(&self, threshold: f32) -> Vec<LowConfidenceSample> {
        let mut matches: Vec<_> = self
            .samples
            .iter()
            .filter_map(|(_, sample)| {
                sample
                    .predictions
                    .iter()
                    .filter_map(|prediction| prediction.score)
                    .filter(|score| *score < threshold)
                    .min_by(f32::total_cmp)
                    .map(|minimum_score| LowConfidenceSample {
                        sample_id: sample.id.clone(),
                        minimum_score,
                    })
            })
            .collect();
        matches.sort_by(|left, right| {
            left.minimum_score
                .total_cmp(&right.minimum_score)
                .then_with(|| left.sample_id.cmp(&right.sample_id))
        });
        matches
    }

    /// Scans for samples with no attached ground-truth observations.
    ///
    /// IDs are returned lexicographically. Complexity is `O(n log n)` due to
    /// deterministic sorting after the `O(n)` catalog scan.
    pub fn samples_missing_ground_truth(&self) -> Vec<String> {
        let mut ids: Vec<_> = self
            .samples
            .iter()
            .filter(|(_, sample)| sample.ground_truth.is_empty())
            .map(|(_, sample)| sample.id.clone())
            .collect();
        ids.sort();
        ids
    }

    fn update_sample(&mut self, id: &str, update: impl FnOnce(&mut Sample)) -> bool {
        let Some(mut sample) = self.get(id).cloned() else {
            return false;
        };
        update(&mut sample);
        self.samples.put(sample.id.clone(), sample);
        true
    }

    fn error_candidates(
        &self,
        class_id: u32,
        threshold_num: u128,
        threshold_den: u128,
        include: impl Fn(&SampleErrorSummary) -> bool,
    ) -> Vec<SampleErrorSummary> {
        let mut summaries: Vec<_> = self
            .samples
            .iter()
            .map(|(_, sample)| summarize_errors(sample, class_id, threshold_num, threshold_den))
            .filter(include)
            .collect();
        summaries.sort_by(|left, right| left.sample_id.cmp(&right.sample_id));
        summaries
    }
}

fn summarize_errors(
    sample: &Sample,
    class_id: u32,
    threshold_num: u128,
    threshold_den: u128,
) -> SampleErrorSummary {
    let ground_truth: Vec<_> = sample
        .ground_truth
        .iter()
        .filter(|observation| observation.class_id == Some(class_id))
        .flat_map(|observation| observation.geometries.iter())
        .filter_map(|geometry| match geometry {
            Geometry::Rect(rect) => Some(*rect),
            _ => None,
        })
        .collect();
    let predictions: Vec<_> = sample
        .predictions
        .iter()
        .filter(|observation| observation.class_id == Some(class_id))
        .flat_map(|observation| {
            observation
                .geometries
                .iter()
                .filter_map(|geometry| match geometry {
                    Geometry::Rect(rect) => Some(ScoredRect {
                        rect: *rect,
                        score: observation.score.unwrap_or(f32::NEG_INFINITY),
                        class_id: Some(class_id),
                    }),
                    _ => None,
                })
        })
        .collect();
    let sorted = sort_by_score(&predictions);
    let prediction_rects: Vec<_> = sorted.iter().map(|prediction| prediction.rect).collect();
    let matched = match_detections(
        &prediction_rects,
        &ground_truth,
        threshold_num,
        threshold_den,
    );
    let true_positives = matched.into_iter().filter(|is_match| *is_match).count();

    SampleErrorSummary {
        sample_id: sample.id.clone(),
        class_id,
        ground_truth: ground_truth.len(),
        predictions: prediction_rects.len(),
        true_positives,
        false_positives: prediction_rects.len() - true_positives,
        false_negatives: ground_truth.len() - true_positives,
    }
}

#[cfg(test)]
mod tests {
    use super::super::geometry::Rect;
    use super::super::observation::{Geometry, Observation};
    use super::{DatasetCatalog, Sample};

    fn rect_observation(rect: Rect, class_id: u32, score: Option<f32>) -> Observation {
        let mut observation = Observation::new(Geometry::Rect(rect));
        observation.class_id = Some(class_id);
        observation.score = score;
        observation
    }

    #[test]
    fn upsert_and_exact_get_replace_by_stable_id() {
        let mut catalog = DatasetCatalog::new();
        let first = Sample::new("sample-1", "file:///first.jpg");
        assert!(catalog.insert(first));
        assert!(!catalog.insert(Sample::new("sample-1", "file:///ignored.jpg")));
        assert_eq!(catalog.count(), 1);
        assert!(catalog.contains("sample-1"));
        assert_eq!(
            catalog.get("sample-1").unwrap().media_uri,
            "file:///first.jpg"
        );

        catalog.upsert(Sample::new("sample-1", "file:///replacement.jpg"));
        assert_eq!(catalog.count(), 1);
        assert_eq!(
            catalog.get("sample-1").unwrap().media_uri,
            "file:///replacement.jpg"
        );
        assert!(catalog.get("missing").is_none());
    }

    #[test]
    fn explicit_view_preserves_order_duplicates_and_skips_misses() {
        let mut catalog = DatasetCatalog::new();
        catalog.upsert(Sample::new("b", "b.jpg"));
        catalog.upsert(Sample::new("a", "a.jpg"));

        let ids: Vec<_> = catalog
            .view(&["a", "missing", "b", "a"])
            .into_iter()
            .map(|sample| sample.id.as_str())
            .collect();
        assert_eq!(ids, ["a", "b", "a"]);
    }

    #[test]
    fn prediction_attachment_replaces_existing_predictions() {
        let mut catalog = DatasetCatalog::new();
        catalog.upsert(Sample::new("sample", "image.jpg"));
        let prediction = rect_observation(Rect::new(0, 0, 10, 10), 1, Some(0.8));

        assert!(catalog.attach_predictions("sample", vec![prediction.clone()]));
        assert_eq!(catalog.get("sample").unwrap().predictions, [prediction]);
        assert!(catalog.attach_predictions("sample", Vec::new()));
        assert!(catalog.get("sample").unwrap().predictions.is_empty());
        assert!(!catalog.attach_predictions("missing", Vec::new()));
    }

    #[test]
    fn hard_example_and_error_queries_find_fp_fn_low_confidence_and_missing_gt() {
        let a = Rect::new(0, 0, 10, 10);
        let b = Rect::new(20, 20, 30, 30);
        let far = Rect::new(100, 100, 110, 110);
        let mut catalog = DatasetCatalog::new();

        let mut hard = Sample::new("hard", "hard.jpg");
        hard.ground_truth = vec![rect_observation(a, 7, None), rect_observation(b, 7, None)];
        hard.predictions = vec![
            rect_observation(a, 7, Some(0.9)),
            rect_observation(far, 7, Some(0.1)),
        ];
        catalog.upsert(hard);
        catalog.upsert(Sample::new("missing", "missing.jpg"));

        let summary = catalog.error_summary("hard", 7, 1, 2).unwrap();
        assert_eq!(
            (
                summary.true_positives,
                summary.false_positives,
                summary.false_negatives
            ),
            (1, 1, 1)
        );
        assert_eq!(
            catalog.false_positive_candidates(7, 1, 2),
            std::slice::from_ref(&summary)
        );
        assert_eq!(catalog.false_negative_candidates(7, 1, 2), [summary]);
        assert_eq!(catalog.low_confidence_samples(0.5)[0].sample_id, "hard");
        assert_eq!(catalog.low_confidence_samples(0.5)[0].minimum_score, 0.1);
        assert_eq!(catalog.samples_missing_ground_truth(), ["missing"]);
    }
}
