//! Greedy IoU matching and raw average precision.

use super::geometry::{ExactRatio, Rect};
use super::post::{sort_by_score, ScoredRect};

/// Returns the best unclaimed ground-truth index clearing the IoU threshold.
///
/// Equal-IoU ties select the later ground truth, matching the Lean left fold.
/// `claimed` must be at least as long as `ground_truth`.
pub fn best_gt_match(
    detection: Rect,
    ground_truth: &[Rect],
    claimed: &[bool],
    threshold_num: u128,
    threshold_den: u128,
) -> Option<usize> {
    assert!(claimed.len() >= ground_truth.len());

    let mut winner: Option<(usize, ExactRatio)> = None;
    for (index, gt) in ground_truth.iter().enumerate() {
        if claimed[index] {
            continue;
        }
        let iou = detection.iou(*gt);
        if winner
            .as_ref()
            .is_none_or(|(_, best_iou)| iou.at_least_ratio(*best_iou))
        {
            winner = Some((index, iou));
        }
    }

    winner.and_then(|(index, iou)| iou.at_least(threshold_num, threshold_den).then_some(index))
}

/// Greedily matches detections that are already in best-first score order.
///
/// Returns one true-positive flag per detection. Complexity is `O(d * g)`
/// time and `O(g)` auxiliary space for `d` detections and `g` ground truths.
pub fn match_detections(
    detections: &[Rect],
    ground_truth: &[Rect],
    threshold_num: u128,
    threshold_den: u128,
) -> Vec<bool> {
    let mut claimed = vec![false; ground_truth.len()];
    let mut matches = Vec::with_capacity(detections.len());

    for detection in detections {
        if let Some(index) = best_gt_match(
            *detection,
            ground_truth,
            &claimed,
            threshold_num,
            threshold_den,
        ) {
            claimed[index] = true;
            matches.push(true);
        } else {
            matches.push(false);
        }
    }

    matches
}

/// Computes raw, uninterpolated average precision for one pre-grouped class.
///
/// AP is `(1 / num_gt) * sum(precision at each true-positive rank)`.
/// Score sorting is stable, so equal-score detections retain input order.
pub fn average_precision(
    detections: &[ScoredRect],
    ground_truth: &[Rect],
    threshold_num: u128,
    threshold_den: u128,
) -> f64 {
    if ground_truth.is_empty() {
        return 0.0;
    }

    let sorted = sort_by_score(detections);
    let rects: Vec<_> = sorted.iter().map(|detection| detection.rect).collect();
    let matches = match_detections(&rects, ground_truth, threshold_num, threshold_den);

    let mut true_positives = 0usize;
    let mut precision_sum = 0.0;
    for (rank, matched) in matches.into_iter().enumerate() {
        if matched {
            true_positives += 1;
            precision_sum += true_positives as f64 / (rank + 1) as f64;
        }
    }
    precision_sum / ground_truth.len() as f64
}

/// Returns the arithmetic mean of pre-grouped per-class AP values.
pub fn mean_ap(average_precisions: &[f64]) -> f64 {
    if average_precisions.is_empty() {
        0.0
    } else {
        average_precisions.iter().sum::<f64>() / average_precisions.len() as f64
    }
}

/// COCO-style interpolated AP: the 101-point interpolation. For every recall level
/// `r ∈ {0/100, …, 100/100}`, take the maximum precision over all ranks whose recall
/// is at least `r`; AP is the mean over the 101 levels. This is the standard COCO
/// interpolation (`pycocotools`'s `VocEvaluator`-style curve), the completion of the raw
/// `average_precision` above. Deterministic: score sorting is stable.
pub fn interpolated_ap(
    detections: &[ScoredRect],
    ground_truth: &[Rect],
    threshold_num: u128,
    threshold_den: u128,
) -> f64 {
    if ground_truth.is_empty() {
        return 0.0;
    }
    let sorted = sort_by_score(detections);
    let rects: Vec<_> = sorted.iter().map(|detection| detection.rect).collect();
    let matches = match_detections(&rects, ground_truth, threshold_num, threshold_den);
    let num_gt = ground_truth.len() as f64;
    let mut precisions = Vec::with_capacity(matches.len());
    let mut recalls = Vec::with_capacity(matches.len());
    let mut tp = 0usize;
    let mut fp = 0usize;
    for matched in &matches {
        if *matched {
            tp += 1;
        } else {
            fp += 1;
        }
        precisions.push(tp as f64 / (tp + fp) as f64);
        recalls.push(tp as f64 / num_gt);
    }
    let mut ap = 0.0;
    for level in 0..=100 {
        let recall_level = level as f64 / 100.0;
        let mut best = 0.0f64;
        for (index, &recall) in recalls.iter().enumerate() {
            if recall >= recall_level {
                best = best.max(precisions[index]);
            }
        }
        ap += best;
    }
    ap / 101.0
}

/// COCO mAP@[.5:.95]: interpolated AP at each IoU threshold `0.50 … 0.50 + 0.05·(steps−1)`,
/// one value per threshold in order. The caller averages with [`mean_ap`] for the COCO
/// primary metric.
pub fn ap_sweep(detections: &[ScoredRect], ground_truth: &[Rect], steps: usize) -> Vec<f64> {
    (0..steps)
        .map(|step| {
            let iou = 0.5 + 0.05 * step as f64;
            let threshold_num = (iou * 1000.0).round() as u128;
            interpolated_ap(detections, ground_truth, threshold_num, 1000)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::geometry::Rect;
    use super::super::post::ScoredRect;
    use super::{ap_sweep, average_precision, interpolated_ap, match_detections, mean_ap};

    fn detection(rect: Rect, score: f32) -> ScoredRect {
        ScoredRect::new(rect, score)
    }

    #[test]
    fn perfect_single_gt_interpolated_ap_is_exactly_one() {
        let a = Rect::new(0, 0, 10, 10);
        let detections = [detection(a, 0.9)];
        assert_eq!(interpolated_ap(&detections, &[a], 1, 2), 1.0);
        let sweep = ap_sweep(&detections, &[a], 10);
        assert_eq!(sweep.len(), 10);
        assert!(sweep.iter().all(|ap| *ap == 1.0));
    }

    #[test]
    fn interpolated_ap_is_bounded_and_sweep_is_monotone() {
        let a = Rect::new(0, 0, 10, 10);
        let b = Rect::new(20, 20, 30, 30);
        let c = Rect::new(40, 40, 50, 50);
        let detections = [
            detection(a, 100.0),
            detection(b, 90.0),
            detection(a, 80.0),
            detection(c, 70.0),
        ];
        let interp = interpolated_ap(&detections, &[a, b, c], 1, 2);
        assert!((0.0..=1.0).contains(&interp));
        let sweep = ap_sweep(&detections, &[a, b, c], 10);
        assert!(sweep[0] >= sweep[9], "AP is monotone in the IoU threshold");
        let map = mean_ap(&sweep);
        assert!((0.0..=1.0).contains(&map));
    }

    #[test]
    fn duplicate_after_all_hits_preserves_ap_one() {
        let a = Rect::new(0, 0, 10, 10);
        let b = Rect::new(20, 20, 30, 30);
        let detections = [detection(a, 90.0), detection(b, 80.0), detection(a, 70.0)];

        assert_eq!(
            match_detections(&[a, b, a], &[a, b], 1, 2),
            [true, true, false]
        );
        assert_eq!(average_precision(&detections, &[a, b], 1, 2), 1.0);
    }

    #[test]
    fn duplicate_between_hits_costs_raw_precision() {
        let a = Rect::new(0, 0, 10, 10);
        let b = Rect::new(20, 20, 30, 30);
        let c = Rect::new(40, 40, 50, 50);
        let d = Rect::new(60, 60, 70, 70);
        let detections = [
            detection(a, 100.0),
            detection(b, 90.0),
            detection(a, 80.0),
            detection(c, 70.0),
        ];

        assert_eq!(
            match_detections(&[a, b, a, c], &[a, b, c, d], 1, 2),
            [true, true, false, true]
        );
        let ap = average_precision(&detections, &[a, b, c, d], 1, 2);
        assert_eq!(ap, 0.6875);
        assert_eq!(mean_ap(&[1.0, ap]), 0.84375);
    }
}
