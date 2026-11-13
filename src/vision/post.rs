//! Deterministic score ordering and non-max suppression.

use apeiron::map::hashtrinity::{Dense, Monoid, Table};

use super::geometry::Rect;

const MAX_CELLS_PER_RECT: u128 = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SeenStamp(u64);

impl Monoid for SeenStamp {
    fn identity() -> Self {
        Self(0)
    }

    fn combine(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }
}

#[derive(Clone, Copy)]
struct CellRange {
    x0: i64,
    x1: i64,
    y0: i64,
    y1: i64,
}

/// A rectangle with its score and optional class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoredRect {
    /// Rectangle geometry.
    pub rect: Rect,
    /// Model confidence score.
    pub score: f32,
    /// Optional class identifier used by class-aware NMS.
    pub class_id: Option<u32>,
}

impl ScoredRect {
    /// Creates a scored rectangle without a class identifier.
    pub const fn new(rect: Rect, score: f32) -> Self {
        Self {
            rect,
            score,
            class_id: None,
        }
    }
}

/// Whether overlapping rectangles from different classes may suppress each other.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NmsMode {
    /// Every candidate competes with every kept rectangle.
    #[default]
    ClassAgnostic,
    /// Candidates compete only when their optional class identifiers are equal.
    ClassAware,
}

/// Returns candidates best-first with input order preserved for equal scores.
///
/// Scores use [`f32::total_cmp`], giving NaNs and signed zero a deterministic
/// order. Stable sorting preserves the Lean `extractBest` behavior for exact
/// score ties. Complexity is `O(n log n)` time and `O(n)` output space.
pub fn sort_by_score(candidates: &[ScoredRect]) -> Vec<ScoredRect> {
    let mut sorted = candidates.to_vec();
    sorted.sort_by(|left, right| right.score.total_cmp(&left.score));
    sorted
}

/// Performs spatially indexed greedy non-max suppression in deterministic score order.
///
/// A candidate is suppressed when an applicable kept rectangle has IoU
/// greater than or equal to `threshold_num / threshold_den`. The graph face of
/// [`Table`] indexes kept rectangles by `(class, cell_x, cell_y)` and a
/// coordinate-addressed [`Dense`] stamp table deduplicates multi-cell contacts.
/// Normal work is proportional to local overlaps; giant, degenerate, and zero
/// thresholds retain an exact `O(n^2)` fallback. Output is identical to the
/// exhaustive scan for every rectangle and threshold.
pub fn nms(
    candidates: &[ScoredRect],
    threshold_num: u128,
    threshold_den: u128,
    mode: NmsMode,
) -> Vec<ScoredRect> {
    let sorted = sort_by_score(candidates);
    let cell_size = spatial_cell_size(&sorted);
    let mut contacts: Table<(u64, i64, i64), Vec<usize>> =
        Table::with_capacity(sorted.len().saturating_mul(4));
    let mut broad: Vec<usize> = Vec::new();
    let mut seen = Dense::<SeenStamp>::zeros(sorted.len());
    let mut kept: Vec<ScoredRect> = Vec::with_capacity(sorted.len());

    for (rank, candidate) in sorted.into_iter().enumerate() {
        let cells = if threshold_num == 0 || threshold_den == 0 {
            None
        } else {
            cell_range(candidate.rect, cell_size)
        };
        let stamp = (rank as u64).saturating_add(1);
        let mut suppressed = false;

        if let Some(cells) = cells {
            for &prior_index in &broad {
                if suppresses(
                    candidate,
                    kept[prior_index],
                    threshold_num,
                    threshold_den,
                    mode,
                ) {
                    suppressed = true;
                    break;
                }
            }
            let class = class_coordinate(candidate.class_id, mode);
            'cells: for y in cells.y0..=cells.y1 {
                for x in cells.x0..=cells.x1 {
                    for &prior_index in contacts.neighbors(&(class, x, y)) {
                        if seen.get(prior_index) == SeenStamp(stamp) {
                            continue;
                        }
                        seen.add(prior_index, SeenStamp(stamp));
                        if suppresses(
                            candidate,
                            kept[prior_index],
                            threshold_num,
                            threshold_den,
                            mode,
                        ) {
                            suppressed = true;
                            break 'cells;
                        }
                    }
                }
            }
        } else {
            suppressed = kept
                .iter()
                .any(|&prior| suppresses(candidate, prior, threshold_num, threshold_den, mode));
        }

        if !suppressed {
            let kept_index = kept.len();
            kept.push(candidate);
            if let Some(cells) = cells {
                let class = class_coordinate(candidate.class_id, mode);
                for y in cells.y0..=cells.y1 {
                    for x in cells.x0..=cells.x1 {
                        contacts.push((class, x, y), kept_index);
                    }
                }
            } else {
                broad.push(kept_index);
            }
        }
    }

    kept
}

fn suppresses(
    candidate: ScoredRect,
    prior: ScoredRect,
    threshold_num: u128,
    threshold_den: u128,
    mode: NmsMode,
) -> bool {
    (mode == NmsMode::ClassAgnostic || candidate.class_id == prior.class_id)
        && candidate
            .rect
            .iou(prior.rect)
            .at_least(threshold_num, threshold_den)
}

fn class_coordinate(class_id: Option<u32>, mode: NmsMode) -> u64 {
    match mode {
        NmsMode::ClassAgnostic => 0,
        NmsMode::ClassAware => class_id.map_or(0, |class| u64::from(class) + 1),
    }
}

fn spatial_cell_size(candidates: &[ScoredRect]) -> i64 {
    let mut sizes: Vec<u64> = candidates
        .iter()
        .map(|candidate| candidate.rect.width().max(candidate.rect.height()))
        .filter(|&size| size != 0)
        .collect();
    if sizes.is_empty() {
        return 1;
    }
    let middle = sizes.len() / 2;
    sizes.select_nth_unstable(middle);
    sizes[middle].clamp(1, i64::MAX as u64) as i64
}

fn cell_range(rect: Rect, cell_size: i64) -> Option<CellRange> {
    if rect.area() == 0 {
        return None;
    }
    let range = CellRange {
        x0: rect.x0.div_euclid(cell_size),
        x1: (rect.x1 - 1).div_euclid(cell_size),
        y0: rect.y0.div_euclid(cell_size),
        y1: (rect.y1 - 1).div_euclid(cell_size),
    };
    let width = i128::from(range.x1) - i128::from(range.x0) + 1;
    let height = i128::from(range.y1) - i128::from(range.y0) + 1;
    let cells = u128::try_from(width)
        .ok()?
        .checked_mul(u128::try_from(height).ok()?)?;
    (cells <= MAX_CELLS_PER_RECT).then_some(range)
}

#[cfg(test)]
mod tests {
    use super::super::geometry::Rect;
    use super::{nms, sort_by_score, NmsMode, ScoredRect};

    fn scan_nms(
        candidates: &[ScoredRect],
        threshold_num: u128,
        threshold_den: u128,
        mode: NmsMode,
    ) -> Vec<ScoredRect> {
        let mut kept = Vec::new();
        for candidate in sort_by_score(candidates) {
            let suppressed = kept.iter().any(|prior: &ScoredRect| {
                let applicable =
                    mode == NmsMode::ClassAgnostic || candidate.class_id == prior.class_id;
                applicable
                    && candidate
                        .rect
                        .iou(prior.rect)
                        .at_least(threshold_num, threshold_den)
            });
            if !suppressed {
                kept.push(candidate);
            }
        }
        kept
    }

    fn scored(rect: Rect, score: f32, class_id: u32) -> ScoredRect {
        ScoredRect {
            rect,
            score,
            class_id: Some(class_id),
        }
    }

    #[test]
    fn suppression_follows_scores_and_keeps_ties_stable() {
        let high = Rect::new(0, 0, 10, 10);
        let low = Rect::new(1, 1, 10, 10);
        let far = Rect::new(100, 100, 110, 110);
        let candidates = [
            scored(low, 80.0, 1),
            scored(far, 70.0, 1),
            scored(high, 90.0, 1),
        ];

        let kept = nms(&candidates, 1, 2, NmsMode::ClassAgnostic);
        assert_eq!(kept, vec![scored(high, 90.0, 1), scored(far, 70.0, 1)]);

        let tied = [scored(high, 90.0, 1), scored(low, 90.0, 1)];
        assert_eq!(sort_by_score(&tied), tied);
        assert_eq!(nms(&tied, 1, 2, NmsMode::ClassAgnostic), vec![tied[0]]);
    }

    #[test]
    fn class_aware_nms_does_not_cross_classes() {
        let a = scored(Rect::new(0, 0, 10, 10), 90.0, 1);
        let b = scored(Rect::new(1, 1, 10, 10), 80.0, 2);

        assert_eq!(nms(&[a, b], 1, 2, NmsMode::ClassAware), vec![a, b]);
        assert_eq!(nms(&[a, b], 1, 2, NmsMode::ClassAgnostic), vec![a]);
    }

    #[test]
    fn spatial_nms_matches_exact_scan_on_mixed_geometry() {
        let mut state = 7_u64;
        let mut candidates = Vec::new();
        for index in 0..512 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let x0 = (state as i64).rem_euclid(4096) - 2048;
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let y0 = (state as i64).rem_euclid(4096) - 2048;
            let width = ((state >> 32) % 192) as i64;
            let height = ((state >> 40) % 192) as i64;
            candidates.push(ScoredRect {
                rect: Rect::new(x0, y0, x0 + width, y0 + height),
                score: (512 - index) as f32,
                class_id: (index % 5 != 0).then_some((index % 4) as u32),
            });
        }
        candidates.extend([
            scored(
                Rect::new(-1_000_000_000, -1_000_000_000, 1_000_000_000, 1_000_000_000),
                10_000.0,
                1,
            ),
            scored(Rect::new(5, 5, 5, 9), 9_999.0, 1),
            scored(Rect::new(8, 8, 2, 2), 9_998.0, 1),
        ]);

        for mode in [NmsMode::ClassAgnostic, NmsMode::ClassAware] {
            for (numerator, denominator) in [(0, 1), (1, 2), (1, 1)] {
                assert_eq!(
                    nms(&candidates, numerator, denominator, mode),
                    scan_nms(&candidates, numerator, denominator, mode)
                );
            }
        }
    }
}
