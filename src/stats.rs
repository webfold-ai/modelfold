//! `stats` — the shared statistics primitives every face's "high scrutinization" report rides,
//! lifted out of [`crate::runtime::market`] (where [`Moments`] originated) so it reads as a first-class
//! `modelfold` primitive rather than a market-specific accumulator other faces have to reach
//! sideways for. `market.rs` re-exports [`Moments`] unchanged — nothing there had to move.

/// The `(Σ, Σ², n)` monoid every statistic in this module is. `pop` removes a value exactly, so a
/// rolling window is push-then-pop — O(1), exactly unfoldable, never a re-scan
/// (`Collapse.streaming_exact_removal`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moments {
    pub sum: f64,
    pub sum_sq: f64,
    pub n: u64,
}

impl Moments {
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            sum_sq: 0.0,
            n: 0,
        }
    }

    /// Fold one observation in.
    pub fn push(&mut self, x: f64) {
        self.sum += x;
        self.sum_sq += x * x;
        self.n += 1;
    }

    /// Remove one observation exactly — the window removal.
    pub fn pop(&mut self, x: f64) {
        debug_assert!(self.n > 0);
        self.sum -= x;
        self.sum_sq -= x * x;
        self.n -= 1;
    }

    /// Combine two accumulators (order-free; shards in any order).
    pub fn merge(&mut self, o: &Moments) {
        self.sum += o.sum;
        self.sum_sq += o.sum_sq;
        self.n += o.n;
    }

    pub fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum / self.n as f64
        }
    }

    /// Sample variance (n ≥ 2, else 0).
    pub fn variance(&self) -> f64 {
        if self.n < 2 {
            return 0.0;
        }
        let m = self.mean();
        let s = self.sum_sq - 2.0 * m * self.sum + self.n as f64 * m * m;
        (s / (self.n - 1) as f64).max(0.0)
    }

    pub fn std(&self) -> f64 {
        self.variance().sqrt()
    }

    /// The z-score of `x` against this accumulator — the divide, `x = B/U`.
    pub fn z(&self, x: f64) -> f64 {
        let s = self.std();
        if s < 1e-12 {
            0.0
        } else {
            (x - self.mean()) / s
        }
    }
}

/// One `repeated_holdout` run's verdict — a distribution over trials, not one holdout number.
/// The "high scrutinization" report: `mean_accuracy`/`std_accuracy` come from folding every
/// trial's score into a [`Moments`] (the exact discipline `crate::runtime::market::monte_carlo` already
/// established for a repeated-resampling report, generalized past the market domain).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepeatedHoldout {
    /// How many trials actually scored — may be less than requested if a trial's split degenerated
    /// (e.g. too few witnesses left in one class after rotation); never silently padded.
    pub trials: usize,
    pub mean_accuracy: f64,
    pub std_accuracy: f64,
    pub mean_baseline: f64,
    /// `mean_accuracy - 2*std_accuracy > mean_baseline` — a conservative, one-sided check: even
    /// the accuracy distribution's pessimistic tail still clears baseline. `std_accuracy == 0.0`
    /// (every trial scored identically) falls back to a plain mean comparison, since a
    /// zero-width interval has nothing to be pessimistic about.
    pub beats_baseline_at_2sigma: bool,
}

/// Repeat `trial` over `trials` deterministic rotations of `items` (no RNG — a fixed-point
/// systematic sweep, matching `cast::harness::tune_genome_for_task`'s own `sample: (0..n).map(|i|
/// i*n/sample_n)` discipline rather than reaching for a random shuffle this crate has no seeded
/// RNG primitive for), folding each trial's `(accuracy, baseline)` into two [`Moments`].
///
/// `trial` receives one ROTATED copy of `items` — a caller building witnesses from it (e.g. via
/// `auto::label::Rubric::from_labelled` + a fixed `holdout_frac` positional cut) gets a genuinely
/// different train/holdout partition each call, without this function knowing anything about
/// `Witness`, `DistillConfig`, or any other face-specific type — it is generic over "some items,
/// some way to score one arrangement of them."
#[must_use]
pub fn repeated_holdout<T: Clone>(
    items: &[T],
    trials: usize,
    mut trial: impl FnMut(&[T]) -> Option<(f64, f64)>,
) -> RepeatedHoldout {
    let requested = trials.max(1);
    let n = items.len();
    let mut acc = Moments::new();
    let mut base = Moments::new();
    let mut ran = 0usize;
    for i in 0..requested {
        let shift = if n == 0 { 0 } else { (i * n / requested) % n };
        let mut rotated = Vec::with_capacity(n);
        rotated.extend_from_slice(&items[shift..]);
        rotated.extend_from_slice(&items[..shift]);
        if let Some((accuracy, baseline)) = trial(&rotated) {
            acc.push(accuracy);
            base.push(baseline);
            ran += 1;
        }
    }
    let mean_accuracy = acc.mean();
    let std_accuracy = acc.std();
    let mean_baseline = base.mean();
    let beats_baseline_at_2sigma = if std_accuracy > 0.0 {
        mean_accuracy - 2.0 * std_accuracy > mean_baseline
    } else {
        mean_accuracy > mean_baseline
    };
    RepeatedHoldout {
        trials: ran,
        mean_accuracy,
        std_accuracy,
        mean_baseline,
        beats_baseline_at_2sigma,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_pop_is_exact_removal() {
        let mut m = Moments::new();
        for x in [1.0, 2.0, 3.0, 4.0] {
            m.push(x);
        }
        let mean_before = m.mean();
        m.push(100.0);
        m.pop(100.0);
        assert!(
            (m.mean() - mean_before).abs() < 1e-9,
            "pop must undo push exactly"
        );
        assert_eq!(m.n, 4);
    }

    #[test]
    fn merge_is_order_free() {
        let mut a = Moments::new();
        let mut b = Moments::new();
        for x in [1.0, 2.0, 3.0] {
            a.push(x);
        }
        for x in [4.0, 5.0] {
            b.push(x);
        }
        let mut ab = a;
        ab.merge(&b);
        let mut whole = Moments::new();
        for x in [1.0, 2.0, 3.0, 4.0, 5.0] {
            whole.push(x);
        }
        assert!((ab.mean() - whole.mean()).abs() < 1e-9);
        assert_eq!(ab.n, whole.n);
    }

    #[test]
    fn z_is_zero_variance_safe() {
        let mut m = Moments::new();
        m.push(5.0);
        assert_eq!(
            m.z(5.0),
            0.0,
            "a single observation has no variance to divide by"
        );
    }

    #[test]
    fn repeated_holdout_rotates_through_every_trial() {
        let items: Vec<i32> = (0..10).collect();
        let mut seen_first_elements = Vec::new();
        let result = repeated_holdout(&items, 5, |rotated| {
            seen_first_elements.push(rotated[0]);
            Some((1.0, 0.0))
        });
        assert_eq!(result.trials, 5);
        assert_eq!(
            seen_first_elements,
            vec![0, 2, 4, 6, 8],
            "5 trials over 10 items must rotate by 2 each time"
        );
        assert!((result.mean_accuracy - 1.0).abs() < 1e-9);
        assert!((result.mean_baseline - 0.0).abs() < 1e-9);
    }

    #[test]
    fn repeated_holdout_reports_a_partial_count_when_some_trials_fail_to_score() {
        let items: Vec<i32> = (0..4).collect();
        let mut call = 0;
        let result = repeated_holdout(&items, 4, |_| {
            call += 1;
            if call % 2 == 0 {
                None // simulates a degenerate split
            } else {
                Some((0.8, 0.5))
            }
        });
        assert_eq!(
            result.trials, 2,
            "only the scoring trials count, never padded to the request"
        );
    }

    #[test]
    fn beats_baseline_at_2sigma_is_false_when_the_lower_tail_does_not_clear_baseline() {
        let items: Vec<i32> = (0..6).collect();
        // High-variance accuracy (0.9 and 0.5 alternating) against a fixed 0.6 baseline: the mean
        // (0.7) beats baseline, but the 2-sigma lower tail does not — the conservative check must
        // catch that a naive mean comparison would miss.
        let mut call = 0;
        let result = repeated_holdout(&items, 6, |_| {
            call += 1;
            let acc = if call % 2 == 0 { 0.9 } else { 0.5 };
            Some((acc, 0.6))
        });
        assert!(
            result.mean_accuracy > result.mean_baseline,
            "the naive mean does beat baseline"
        );
        assert!(
            !result.beats_baseline_at_2sigma,
            "but the 2-sigma lower tail must not, given how much these trials disagree: {result:?}"
        );
    }
}
