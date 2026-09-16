//! Exact integer rectangle geometry.

use std::cmp::Ordering;

/// An axis-aligned rectangle with integer corners.
///
/// Corners follow the half-open convention `[x0, x1) x [y0, y1)`. Malformed
/// or degenerate rectangles have zero area rather than a negative area.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Rect {
    /// Left edge.
    pub x0: i64,
    /// Top edge.
    pub y0: i64,
    /// Right edge.
    pub x1: i64,
    /// Bottom edge.
    pub y1: i64,
}

impl Rect {
    /// Creates a rectangle from integer corners.
    pub const fn new(x0: i64, y0: i64, x1: i64, y1: i64) -> Self {
        Self { x0, y0, x1, y1 }
    }

    /// Returns the nonnegative width.
    pub fn width(self) -> u64 {
        if self.x1 > self.x0 {
            (i128::from(self.x1) - i128::from(self.x0)) as u64
        } else {
            0
        }
    }

    /// Returns the nonnegative height.
    pub fn height(self) -> u64 {
        if self.y1 > self.y0 {
            (i128::from(self.y1) - i128::from(self.y0)) as u64
        } else {
            0
        }
    }

    /// Returns the exact nonnegative area.
    pub fn area(self) -> u128 {
        u128::from(self.width()) * u128::from(self.height())
    }

    /// Returns the coordinatewise intersection rectangle.
    ///
    /// Disjoint inputs produce a malformed or degenerate rectangle whose
    /// clamped dimensions and area are zero.
    pub fn intersection(self, other: Self) -> Self {
        Self {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        }
    }

    /// Returns the exact intersection area.
    pub fn intersection_area(self, other: Self) -> u128 {
        self.intersection(other).area()
    }

    /// Returns the exact union area by inclusion-exclusion.
    pub fn union_area(self, other: Self) -> u128 {
        let intersection = self.intersection_area(other);
        (self.area() - intersection) + other.area()
    }

    /// Returns exact intersection-over-union without floating-point division.
    ///
    /// Two zero-area rectangles produce `0/0`, matching the source semantics.
    /// Threshold comparison remains defined for that representation.
    pub fn iou(self, other: Self) -> ExactRatio {
        ExactRatio::new(self.intersection_area(other), self.union_area(other))
    }
}

/// An unreduced exact nonnegative ratio.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ExactRatio {
    /// Ratio numerator.
    pub numerator: u128,
    /// Ratio denominator.
    pub denominator: u128,
}

impl ExactRatio {
    /// Creates an exact ratio without normalization or division.
    pub const fn new(numerator: u128, denominator: u128) -> Self {
        Self {
            numerator,
            denominator,
        }
    }

    /// Tests whether `self >= numerator / denominator` exactly.
    ///
    /// This is equivalent to cross-multiplication for nonnegative values, but
    /// uses continued-fraction comparison so intermediate products cannot
    /// overflow. As in the Lean definition, `0/0` is at least every threshold
    /// because both cross-products are zero.
    pub fn at_least(self, numerator: u128, denominator: u128) -> bool {
        self.at_least_ratio(Self::new(numerator, denominator))
    }

    /// Tests whether this ratio is at least another exact ratio.
    pub fn at_least_ratio(self, other: Self) -> bool {
        match (self.denominator, other.denominator) {
            (0, _) => true,
            (_, 0) => other.numerator == 0,
            _ => compare_positive(self, other) != Ordering::Less,
        }
    }
}

// Compare nonnegative ratios with positive denominators by repeatedly
// comparing integer parts and inverting the nonzero remainders.
fn compare_positive(mut left: ExactRatio, mut right: ExactRatio) -> Ordering {
    let mut reversed = false;
    loop {
        let left_whole = left.numerator / left.denominator;
        let right_whole = right.numerator / right.denominator;
        let whole_order = left_whole.cmp(&right_whole);
        if whole_order != Ordering::Equal {
            return if reversed {
                whole_order.reverse()
            } else {
                whole_order
            };
        }

        let left_remainder = left.numerator % left.denominator;
        let right_remainder = right.numerator % right.denominator;
        let remainder_order = match (left_remainder == 0, right_remainder == 0) {
            (true, true) => return Ordering::Equal,
            (true, false) => Some(Ordering::Less),
            (false, true) => Some(Ordering::Greater),
            (false, false) => None,
        };
        if let Some(order) = remainder_order {
            return if reversed { order.reverse() } else { order };
        }

        left = ExactRatio::new(left.denominator, left_remainder);
        right = ExactRatio::new(right.denominator, right_remainder);
        reversed = !reversed;
    }
}

#[cfg(test)]
mod tests {
    use super::{ExactRatio, Rect};

    #[test]
    fn exact_iou_and_thresholds_match_detect_semantics() {
        let a = Rect::new(0, 0, 2, 2);
        let b = Rect::new(1, 1, 3, 3);

        assert_eq!(a.area(), 4);
        assert_eq!(a.intersection_area(b), 1);
        assert_eq!(a.union_area(b), 7);
        assert_eq!(a.iou(b), ExactRatio::new(1, 7));
        assert!(a.iou(b).at_least(1, 8));
        assert!(!a.iou(b).at_least(1, 6));
        assert!(a.iou(a).at_least(1, 1));
    }

    #[test]
    fn malformed_degenerate_and_disjoint_rectangles_are_total() {
        let malformed = Rect::new(5, 5, 2, 2);
        let flat = Rect::new(0, 0, 0, 10);
        let unit = Rect::new(0, 0, 2, 2);
        let far = Rect::new(10, 10, 12, 12);

        assert_eq!(
            (malformed.width(), malformed.height(), malformed.area()),
            (0, 0, 0)
        );
        assert_eq!(flat.area(), 0);
        assert_eq!(unit.intersection_area(far), 0);
        assert_eq!(unit.union_area(far), 8);
        assert_eq!(malformed.iou(flat), ExactRatio::new(0, 0));
        assert!(malformed.iou(flat).at_least(1, 2));
    }

    #[test]
    fn threshold_comparison_does_not_overflow() {
        let almost_one = ExactRatio::new(u128::MAX - 1, u128::MAX);
        assert!(almost_one.at_least(u128::MAX - 2, u128::MAX - 1));
        assert!(!almost_one.at_least(1, 0));
    }
}
