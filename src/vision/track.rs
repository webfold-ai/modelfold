//! Deterministic two-stage motion-and-IoU multi-object tracking.
//!
//! This implements ByteTrack's central policy: globally associate
//! high-confidence detections first, then give unmatched tracks a second chance
//! with low-confidence detections. Tracks use a constant-velocity alpha-beta
//! filter over rectangle center and size, rather than ByteTrack's exact 8D
//! Kalman filter. Association is class-aware, IoU-gated, and solved globally by
//! a rectangular Hungarian algorithm. `ScoredRect` has no appearance vector,
//! so BoT-SORT ReID and camera-motion compensation remain open.

use super::geometry::Rect;
use super::post::ScoredRect;

/// Configuration for [`Tracker`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackConfig {
    /// Scores at or above this value enter first-stage association and may
    /// create new tracks.
    pub high_detection_threshold: f32,
    /// Scores at or above this value, but below the high threshold, enter
    /// second-stage association and cannot create tracks.
    pub low_detection_threshold: f32,
    /// Minimum IoU accepted by either association stage.
    pub match_iou_threshold: f32,
    /// Number of associated detections required to confirm a track.
    pub confirmation_hits: u64,
    /// Number of missed frames retained before a track is removed.
    pub lost_buffer: u64,
}

impl Default for TrackConfig {
    fn default() -> Self {
        Self {
            high_detection_threshold: 0.6,
            low_detection_threshold: 0.1,
            match_iou_threshold: 0.3,
            confirmation_hits: 3,
            lost_buffer: 30,
        }
    }
}

impl TrackConfig {
    /// Validates score, IoU, and lifecycle settings.
    pub fn validate(self) -> Result<Self, TrackError> {
        if !valid_unit(self.low_detection_threshold) {
            return Err(TrackError::InvalidConfig(
                "low detection threshold must be finite and in [0, 1]",
            ));
        }
        if !valid_unit(self.high_detection_threshold) {
            return Err(TrackError::InvalidConfig(
                "high detection threshold must be finite and in [0, 1]",
            ));
        }
        if self.low_detection_threshold > self.high_detection_threshold {
            return Err(TrackError::InvalidConfig(
                "low detection threshold must not exceed high detection threshold",
            ));
        }
        if !valid_unit(self.match_iou_threshold) {
            return Err(TrackError::InvalidConfig(
                "match IoU threshold must be finite and in [0, 1]",
            ));
        }
        if self.confirmation_hits == 0 {
            return Err(TrackError::InvalidConfig(
                "confirmation hits must be greater than zero",
            ));
        }
        Ok(self)
    }
}

/// A track's current lifecycle state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrackLifecycle {
    /// Seen fewer than the configured confirmation hits.
    Tentative,
    /// Seen at least the configured confirmation hits.
    Confirmed,
    /// Unmatched, but still inside the configured lost buffer.
    Lost,
    /// Expired; returned once by the update that removes it.
    Removed,
}

/// Immutable state returned for a track after an update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackSnapshot {
    /// Stable identifier allocated by this tracker.
    pub track_id: u64,
    /// Current lifecycle state.
    pub lifecycle: TrackLifecycle,
    /// Number of frame positions spanned since creation, including its first.
    pub age: u64,
    /// Number of detections associated over the track's lifetime.
    pub hits: u64,
    /// Consecutive frames without an associated detection.
    pub missed: u64,
    /// Optional detection class; matching always requires class equality.
    pub class_id: Option<u32>,
    /// Rectangle from the most recent associated detection.
    pub last_rect: Rect,
    /// Score from the most recent associated detection.
    pub last_score: f32,
    /// Frame containing the most recent associated detection.
    pub last_observed_frame: u64,
}

/// Errors produced while constructing or updating a tracker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrackError {
    /// A configuration invariant was violated.
    InvalidConfig(&'static str),
    /// Updates must use strictly increasing frame indices.
    NonMonotonicFrame {
        /// Most recently accepted frame.
        previous: u64,
        /// Rejected frame.
        received: u64,
    },
    /// No further persistent IDs can be allocated.
    TrackIdExhausted,
}

#[derive(Clone, Copy, Debug)]
struct MotionState {
    position: [f64; 4],
    velocity: [f64; 4],
}

impl MotionState {
    fn from_rect(rect: Rect) -> Self {
        let width = rect.width() as f64;
        let height = rect.height() as f64;
        Self {
            position: [
                rect.x0 as f64 + width * 0.5,
                rect.y0 as f64 + height * 0.5,
                width,
                height,
            ],
            velocity: [0.0; 4],
        }
    }

    fn predict(&mut self, elapsed: u64) {
        let elapsed = elapsed as f64;
        for component in 0..4 {
            self.position[component] += self.velocity[component] * elapsed;
        }
        self.position[2] = self.position[2].max(0.0);
        self.position[3] = self.position[3].max(0.0);
    }

    fn update(&mut self, rect: Rect, elapsed: u64) {
        let measurement = Self::from_rect(rect).position;
        let elapsed = elapsed as f64;
        // Unit alpha and beta make this alpha-beta filter responsive to the
        // detector while retaining constant-velocity prediction through gaps.
        for (component, measurement) in measurement.into_iter().enumerate() {
            let residual = measurement - self.position[component];
            self.position[component] += residual;
            self.velocity[component] += residual / elapsed;
        }
    }

    fn rect(self) -> Rect {
        let half_width = self.position[2].max(0.0) * 0.5;
        let half_height = self.position[3].max(0.0) * 0.5;
        Rect::new(
            round_i64(self.position[0] - half_width),
            round_i64(self.position[1] - half_height),
            round_i64(self.position[0] + half_width),
            round_i64(self.position[1] + half_height),
        )
    }
}

#[derive(Clone, Copy, Debug)]
struct Track {
    snapshot: TrackSnapshot,
    motion: MotionState,
}

/// Stateful deterministic two-stage motion-and-IoU tracker.
///
/// Active state is an ID-ordered `Vec`, not a keyed map: updates need ordered
/// lifecycle iteration and bulk expiry, not track-ID lookup. This makes tie
/// behavior independent of hash-table layout and avoids `std::collections`.
/// Removed tracks are returned once and then discarded.
#[derive(Debug)]
pub struct Tracker {
    config: TrackConfig,
    tracks: Vec<Track>,
    next_track_id: u64,
    last_frame: Option<u64>,
}

impl Tracker {
    /// Creates an empty tracker after validating `config`.
    pub fn new(config: TrackConfig) -> Result<Self, TrackError> {
        Ok(Self {
            config: config.validate()?,
            tracks: Vec::new(),
            next_track_id: 1,
            last_frame: None,
        })
    }

    /// Advances tracking to `frame_index` and returns all retained snapshots.
    ///
    /// Snapshots are ordered by track ID. Lost tracks remain present; removed
    /// tracks appear only in the update that expires them. Non-finite detection
    /// scores and scores below the low threshold are ignored. Each stage uses
    /// minimum-cost rectangular Hungarian assignment; stable track-ID row and
    /// detection-input column traversal makes ties deterministic. Matching is
    /// class-aware. For `T` tracks and `D` detections, each stage costs
    /// `O(T * D + T^2 * (D + T))` time and `O(T * (D + T))` temporary space.
    pub fn update(
        &mut self,
        frame_index: u64,
        detections: &[ScoredRect],
    ) -> Result<Vec<TrackSnapshot>, TrackError> {
        let elapsed = match self.last_frame {
            Some(previous) if frame_index <= previous => {
                return Err(TrackError::NonMonotonicFrame {
                    previous,
                    received: frame_index,
                });
            }
            Some(previous) => frame_index - previous,
            None => 1,
        };

        let mut removed = Vec::new();
        let skipped = elapsed.saturating_sub(1);
        for track in &mut self.tracks {
            let snapshot = &mut track.snapshot;
            snapshot.age = snapshot.age.saturating_add(elapsed);
            track.motion.predict(elapsed);
            let absent_before_frame = snapshot.missed.saturating_add(skipped);
            if snapshot.lifecycle == TrackLifecycle::Tentative && skipped != 0
                || absent_before_frame > self.config.lost_buffer
            {
                snapshot.missed = absent_before_frame;
                snapshot.lifecycle = TrackLifecycle::Removed;
            }
        }
        removed.extend(
            self.tracks
                .iter()
                .filter(|track| track.snapshot.lifecycle == TrackLifecycle::Removed)
                .map(|track| track.snapshot),
        );
        self.tracks
            .retain(|track| track.snapshot.lifecycle != TrackLifecycle::Removed);

        let mut high = Vec::new();
        let mut low = Vec::new();
        for (detection_index, detection) in detections.iter().enumerate() {
            if !detection.score.is_finite() {
                continue;
            }
            if detection.score >= self.config.high_detection_threshold {
                high.push(detection_index);
            } else if detection.score >= self.config.low_detection_threshold {
                low.push(detection_index);
            }
        }

        let mut track_matched = vec![false; self.tracks.len()];
        let mut detection_used = vec![false; detections.len()];
        let first = associate(
            &self.tracks,
            detections,
            &high,
            self.config.match_iou_threshold,
            false,
            &mut track_matched,
            &mut detection_used,
        );
        self.apply_matches(frame_index, elapsed, detections, &first);

        let second = associate(
            &self.tracks,
            detections,
            &low,
            self.config.match_iou_threshold,
            true,
            &mut track_matched,
            &mut detection_used,
        );
        self.apply_matches(frame_index, elapsed, detections, &second);

        for (track, matched) in self.tracks.iter_mut().zip(track_matched.iter()) {
            if *matched {
                continue;
            }
            let snapshot = &mut track.snapshot;
            snapshot.missed = snapshot.missed.saturating_add(elapsed);
            if snapshot.lifecycle == TrackLifecycle::Tentative
                || snapshot.missed > self.config.lost_buffer
            {
                snapshot.lifecycle = TrackLifecycle::Removed;
            } else {
                snapshot.lifecycle = TrackLifecycle::Lost;
            }
        }
        removed.extend(
            self.tracks
                .iter()
                .filter(|track| track.snapshot.lifecycle == TrackLifecycle::Removed)
                .map(|track| track.snapshot),
        );
        self.tracks
            .retain(|track| track.snapshot.lifecycle != TrackLifecycle::Removed);

        let new_count = high
            .iter()
            .filter(|&&detection_index| !detection_used[detection_index])
            .count() as u64;
        if new_count > u64::MAX - self.next_track_id {
            return Err(TrackError::TrackIdExhausted);
        }
        for detection_index in high {
            if detection_used[detection_index] {
                continue;
            }
            let detection = detections[detection_index];
            let lifecycle = if self.config.confirmation_hits == 1 {
                TrackLifecycle::Confirmed
            } else {
                TrackLifecycle::Tentative
            };
            self.tracks.push(Track {
                motion: MotionState::from_rect(detection.rect),
                snapshot: TrackSnapshot {
                    track_id: self.next_track_id,
                    lifecycle,
                    age: 1,
                    hits: 1,
                    missed: 0,
                    class_id: detection.class_id,
                    last_rect: detection.rect,
                    last_score: detection.score,
                    last_observed_frame: frame_index,
                },
            });
            self.next_track_id += 1;
        }

        self.last_frame = Some(frame_index);
        let mut snapshots = Vec::with_capacity(self.tracks.len() + removed.len());
        snapshots.extend(self.tracks.iter().map(|track| track.snapshot));
        snapshots.extend(removed);
        snapshots.sort_by_key(|snapshot| snapshot.track_id);
        Ok(snapshots)
    }

    fn apply_matches(
        &mut self,
        frame_index: u64,
        elapsed: u64,
        detections: &[ScoredRect],
        matches: &[(usize, usize)],
    ) {
        for &(track_index, detection_index) in matches {
            let detection = detections[detection_index];
            let track = &mut self.tracks[track_index];
            track.motion.update(detection.rect, elapsed);
            let snapshot = &mut track.snapshot;
            snapshot.last_rect = detection.rect;
            snapshot.last_score = detection.score;
            snapshot.last_observed_frame = frame_index;
            snapshot.hits = snapshot.hits.saturating_add(1);
            snapshot.missed = 0;
            snapshot.lifecycle = if snapshot.hits >= self.config.confirmation_hits {
                TrackLifecycle::Confirmed
            } else {
                TrackLifecycle::Tentative
            };
        }
    }
}

fn valid_unit(value: f32) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

fn round_i64(value: f64) -> i64 {
    value.round() as i64
}

fn associate(
    tracks: &[Track],
    detections: &[ScoredRect],
    candidate_indices: &[usize],
    threshold: f32,
    confirmed_only: bool,
    track_matched: &mut [bool],
    detection_used: &mut [bool],
) -> Vec<(usize, usize)> {
    const FORBIDDEN: f64 = 1_000_000.0;
    const UNMATCHED: f64 = 1.000_000_001;

    let track_indices: Vec<_> = tracks
        .iter()
        .enumerate()
        .filter_map(|(index, track)| {
            (!track_matched[index]
                && (!confirmed_only
                    || matches!(
                        track.snapshot.lifecycle,
                        TrackLifecycle::Confirmed | TrackLifecycle::Lost
                    )))
            .then_some(index)
        })
        .collect();
    let detection_indices: Vec<_> = candidate_indices
        .iter()
        .copied()
        .filter(|&index| !detection_used[index])
        .collect();
    if track_indices.is_empty() || detection_indices.is_empty() {
        return Vec::new();
    }

    // One dummy column per row permits every track to remain unmatched while
    // preserving a rectangular rows <= columns problem.
    let mut costs = Vec::with_capacity(track_indices.len());
    for &track_index in &track_indices {
        let track = tracks[track_index];
        let mut row = Vec::with_capacity(detection_indices.len() + track_indices.len());
        for &detection_index in &detection_indices {
            let detection = detections[detection_index];
            let overlap = track.motion.rect().iou(detection.rect);
            let allowed = track.snapshot.class_id == detection.class_id
                && iou_at_least_f32(overlap.numerator, overlap.denominator, threshold);
            row.push(if allowed {
                1.0 - ratio_f64(overlap.numerator, overlap.denominator)
            } else {
                FORBIDDEN
            });
        }
        row.resize(detection_indices.len() + track_indices.len(), UNMATCHED);
        costs.push(row);
    }

    let assignment = hungarian(&costs);
    let mut matches = Vec::new();
    for (row, column) in assignment.into_iter().enumerate() {
        if column < detection_indices.len() && costs[row][column] < UNMATCHED {
            let track_index = track_indices[row];
            let detection_index = detection_indices[column];
            track_matched[track_index] = true;
            detection_used[detection_index] = true;
            matches.push((track_index, detection_index));
        }
    }
    matches
}

fn ratio_f64(numerator: u128, denominator: u128) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn iou_at_least_f32(numerator: u128, denominator: u128, threshold: f32) -> bool {
    if threshold == 0.0 {
        return true;
    }
    if denominator == 0 || numerator == 0 {
        return false;
    }

    let bits = threshold.to_bits();
    let exponent = (bits >> 23) & 0xff;
    let fraction = bits & 0x7f_ffff;
    let (significand, shift) = if exponent == 0 {
        (fraction, 149)
    } else {
        (fraction | (1 << 23), 150 - exponent)
    };
    cmp_shifted_to_product(numerator, shift, denominator, significand)
}

// Compare `left << shift` with `right * factor` using two u128 limbs.
fn cmp_shifted_to_product(left: u128, shift: u32, right: u128, factor: u32) -> bool {
    let left_bits = 128 - left.leading_zeros();
    let right_bits = 128 - right.leading_zeros();
    let factor_bits = 32 - factor.leading_zeros();
    if left_bits + shift > right_bits + factor_bits {
        return true;
    }
    if left_bits + shift + 1 < right_bits + factor_bits {
        return false;
    }

    let (left_hi, left_lo) = if shift == 0 {
        (0, left)
    } else if shift < 128 {
        (left >> (128 - shift), left << shift)
    } else {
        (left << (shift - 128), 0)
    };
    let low_mask = u64::MAX as u128;
    let right_low = right & low_mask;
    let right_high = right >> 64;
    let low_product = right_low * u128::from(factor);
    let high_product = right_high * u128::from(factor) + (low_product >> 64);
    let product = (
        high_product >> 64,
        (high_product << 64) | (low_product & low_mask),
    );
    (left_hi, left_lo) >= product
}

/// Rectangular Hungarian minimization for finite matrices with rows <= columns.
fn hungarian(costs: &[Vec<f64>]) -> Vec<usize> {
    if costs.is_empty() {
        return Vec::new();
    }
    let rows = costs.len();
    let columns = costs[0].len();
    debug_assert!(rows <= columns && costs.iter().all(|row| row.len() == columns));

    let mut row_potential = vec![0.0; rows + 1];
    let mut column_potential = vec![0.0; columns + 1];
    let mut matched_row = vec![0usize; columns + 1];
    let mut predecessor = vec![0usize; columns + 1];
    for row in 1..=rows {
        matched_row[0] = row;
        let mut column = 0;
        let mut minimum = vec![f64::INFINITY; columns + 1];
        let mut used = vec![false; columns + 1];
        loop {
            used[column] = true;
            let current_row = matched_row[column];
            let mut delta = f64::INFINITY;
            let mut next_column = 0;
            for candidate in 1..=columns {
                if used[candidate] {
                    continue;
                }
                let reduced = costs[current_row - 1][candidate - 1]
                    - row_potential[current_row]
                    - column_potential[candidate];
                if reduced < minimum[candidate] {
                    minimum[candidate] = reduced;
                    predecessor[candidate] = column;
                }
                if minimum[candidate] < delta {
                    delta = minimum[candidate];
                    next_column = candidate;
                }
            }
            for candidate in 0..=columns {
                if used[candidate] {
                    row_potential[matched_row[candidate]] += delta;
                    column_potential[candidate] -= delta;
                } else {
                    minimum[candidate] -= delta;
                }
            }
            column = next_column;
            if matched_row[column] == 0 {
                break;
            }
        }
        loop {
            let previous = predecessor[column];
            matched_row[column] = matched_row[previous];
            column = previous;
            if column == 0 {
                break;
            }
        }
    }

    let mut assignment = vec![columns; rows];
    for column in 1..=columns {
        if matched_row[column] != 0 {
            assignment[matched_row[column] - 1] = column - 1;
        }
    }
    assignment
}

#[cfg(test)]
mod tests {
    use super::{hungarian, TrackConfig, TrackLifecycle, Tracker};
    use crate::vision::{Rect, ScoredRect};

    fn config(confirmation_hits: u64, lost_buffer: u64) -> TrackConfig {
        TrackConfig {
            high_detection_threshold: 0.6,
            low_detection_threshold: 0.1,
            match_iou_threshold: 0.5,
            confirmation_hits,
            lost_buffer,
        }
    }

    fn detection(rect: Rect, score: f32, class_id: u32) -> ScoredRect {
        ScoredRect {
            rect,
            score,
            class_id: Some(class_id),
        }
    }

    #[test]
    fn stable_id_over_frames() {
        let mut tracker = Tracker::new(config(1, 2)).unwrap();
        let first = tracker
            .update(10, &[detection(Rect::new(0, 0, 10, 10), 0.9, 1)])
            .unwrap();
        let second = tracker
            .update(11, &[detection(Rect::new(1, 0, 11, 10), 0.8, 1)])
            .unwrap();

        assert_eq!(first[0].track_id, second[0].track_id);
        assert_eq!((second[0].age, second[0].hits, second[0].missed), (2, 2, 0));
    }

    #[test]
    fn low_score_detection_recovers_without_starting_a_track() {
        let mut tracker = Tracker::new(config(1, 2)).unwrap();
        assert!(tracker
            .update(1, &[detection(Rect::new(50, 50, 60, 60), 0.2, 1)])
            .unwrap()
            .is_empty());
        let created = tracker
            .update(2, &[detection(Rect::new(0, 0, 10, 10), 0.9, 1)])
            .unwrap();
        let recovered = tracker
            .update(3, &[detection(Rect::new(0, 0, 10, 10), 0.2, 1)])
            .unwrap();

        assert_eq!(created[0].track_id, recovered[0].track_id);
        assert_eq!(recovered[0].hits, 2);
        assert_eq!(recovered[0].last_score, 0.2);
    }

    #[test]
    fn new_track_moves_from_tentative_to_confirmed() {
        let mut tracker = Tracker::new(config(2, 2)).unwrap();
        let detection = detection(Rect::new(0, 0, 10, 10), 0.9, 1);

        assert_eq!(
            tracker.update(1, &[detection]).unwrap()[0].lifecycle,
            TrackLifecycle::Tentative
        );
        assert_eq!(
            tracker.update(2, &[detection]).unwrap()[0].lifecycle,
            TrackLifecycle::Confirmed
        );
    }

    #[test]
    fn track_is_removed_after_lost_buffer() {
        let mut tracker = Tracker::new(config(1, 1)).unwrap();
        tracker
            .update(1, &[detection(Rect::new(0, 0, 10, 10), 0.9, 1)])
            .unwrap();
        let lost = tracker.update(2, &[]).unwrap();
        let removed = tracker.update(3, &[]).unwrap();

        assert_eq!(lost[0].lifecycle, TrackLifecycle::Lost);
        assert_eq!(lost[0].missed, 1);
        assert_eq!(removed[0].lifecycle, TrackLifecycle::Removed);
        assert!(tracker.update(4, &[]).unwrap().is_empty());
    }

    #[test]
    fn different_classes_do_not_match() {
        let mut tracker = Tracker::new(config(1, 2)).unwrap();
        tracker
            .update(1, &[detection(Rect::new(0, 0, 10, 10), 0.9, 1)])
            .unwrap();
        let snapshots = tracker
            .update(2, &[detection(Rect::new(0, 0, 10, 10), 0.9, 2)])
            .unwrap();

        assert_eq!(snapshots.len(), 2);
        assert_eq!(snapshots[0].lifecycle, TrackLifecycle::Lost);
        assert_eq!(snapshots[1].track_id, 2);
    }

    #[test]
    fn equal_iou_tie_uses_detection_input_order() {
        let mut tracker = Tracker::new(config(1, 2)).unwrap();
        tracker
            .update(1, &[detection(Rect::new(0, 0, 10, 10), 0.9, 1)])
            .unwrap();
        let left = detection(Rect::new(-2, 0, 8, 10), 0.8, 1);
        let right = detection(Rect::new(2, 0, 12, 10), 0.7, 1);
        let snapshots = tracker.update(2, &[left, right]).unwrap();

        assert_eq!(snapshots[0].last_rect, left.rect);
        assert_eq!(snapshots[1].last_rect, right.rect);
    }

    #[test]
    fn global_assignment_beats_row_greedy_on_adversarial_costs() {
        // Row-greedy chooses 1 then 100. The global optimum chooses 2 then 2.
        let costs = vec![vec![1.0, 2.0], vec![2.0, 100.0]];
        let assignment = hungarian(&costs);

        assert_eq!(assignment, vec![1, 0]);
        assert_eq!(costs[0][assignment[0]] + costs[1][assignment[1]], 4.0);
    }

    #[test]
    fn global_iou_assignment_beats_track_order_greedy() {
        let mut tracker = Tracker::new(config(1, 2)).unwrap();
        tracker
            .update(
                1,
                &[
                    detection(Rect::new(0, 0, 10, 10), 0.9, 1),
                    detection(Rect::new(2, 0, 12, 10), 0.9, 1),
                ],
            )
            .unwrap();
        // Track 1 ties on both detections. Row-greedy takes detection 0 and
        // leaves the weaker 7/13 overlap for track 2; global assignment gives
        // both tracks a 9/11 overlap.
        let assigned = tracker
            .update(
                2,
                &[
                    detection(Rect::new(1, 0, 11, 10), 0.9, 1),
                    detection(Rect::new(-1, 0, 9, 10), 0.9, 1),
                ],
            )
            .unwrap();

        assert_eq!(assigned[0].last_rect, Rect::new(-1, 0, 9, 10));
        assert_eq!(assigned[1].last_rect, Rect::new(1, 0, 11, 10));
    }

    #[test]
    fn crossing_motion_preserves_directional_ids() {
        let mut moving = config(1, 2);
        moving.match_iou_threshold = 0.3;
        let mut tracker = Tracker::new(moving).unwrap();
        tracker
            .update(
                1,
                &[
                    detection(Rect::new(0, 0, 12, 12), 0.9, 1),
                    detection(Rect::new(20, 0, 32, 12), 0.9, 1),
                ],
            )
            .unwrap();
        tracker
            .update(
                2,
                &[
                    detection(Rect::new(6, 0, 18, 12), 0.9, 1),
                    detection(Rect::new(14, 0, 26, 12), 0.9, 1),
                ],
            )
            .unwrap();
        // Input order follows position, not identity, after the crossing.
        let crossed = tracker
            .update(
                3,
                &[
                    detection(Rect::new(8, 0, 20, 12), 0.9, 1),
                    detection(Rect::new(12, 0, 24, 12), 0.9, 1),
                ],
            )
            .unwrap();

        assert_eq!(crossed[0].last_rect, Rect::new(12, 0, 24, 12));
        assert_eq!(crossed[1].last_rect, Rect::new(8, 0, 20, 12));
    }

    #[test]
    fn frame_gap_uses_multi_step_prediction() {
        let mut tracker = Tracker::new(config(1, 3)).unwrap();
        tracker
            .update(1, &[detection(Rect::new(0, 0, 20, 10), 0.9, 1)])
            .unwrap();
        tracker
            .update(2, &[detection(Rect::new(5, 0, 25, 10), 0.9, 1)])
            .unwrap();
        let after_gap = tracker
            .update(4, &[detection(Rect::new(15, 0, 35, 10), 0.9, 1)])
            .unwrap();

        assert_eq!(after_gap.len(), 1);
        assert_eq!((after_gap[0].track_id, after_gap[0].hits), (1, 3));
        assert_eq!(after_gap[0].age, 4);
    }

    #[test]
    fn confirmed_lost_track_recovers_with_motion() {
        let mut tracker = Tracker::new(config(1, 3)).unwrap();
        tracker
            .update(1, &[detection(Rect::new(0, 0, 20, 10), 0.9, 1)])
            .unwrap();
        tracker
            .update(2, &[detection(Rect::new(4, 0, 24, 10), 0.9, 1)])
            .unwrap();
        assert_eq!(
            tracker.update(3, &[]).unwrap()[0].lifecycle,
            TrackLifecycle::Lost
        );
        let recovered = tracker
            .update(4, &[detection(Rect::new(12, 0, 32, 10), 0.9, 1)])
            .unwrap();

        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].track_id, 1);
        assert_eq!(recovered[0].lifecycle, TrackLifecycle::Confirmed);
        assert_eq!(recovered[0].missed, 0);
    }

    #[test]
    fn tentative_track_is_not_confirmed_by_low_detection() {
        let mut tracker = Tracker::new(config(2, 30)).unwrap();
        tracker
            .update(1, &[detection(Rect::new(0, 0, 10, 10), 0.9, 1)])
            .unwrap();
        let removed = tracker
            .update(2, &[detection(Rect::new(0, 0, 10, 10), 0.2, 1)])
            .unwrap();

        assert_eq!(removed[0].lifecycle, TrackLifecycle::Removed);
        assert!(tracker.update(3, &[]).unwrap().is_empty());
    }

    #[test]
    fn hungarian_ties_are_deterministic() {
        let costs = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
        let expected = hungarian(&costs);

        for _ in 0..16 {
            assert_eq!(hungarian(&costs), expected);
        }
    }
}
