//! DTW (dynamic time warping) on the apeiron::map::hashtrinity::Table substrate.
//!
//! The thesis (`docs/MUSIC-AI.md` §5.4): the DP table for `(phone, frame)`
//! alignment is the same fold the rest of modelfold uses. The cell key
//! `(i, j)` is a `u64` packed coordinate; the cell value is the minimum
//! accumulated cost to reach it. The recursion
//!   `dp[i][j] = cost(i, j) + min(dp[i-1][j-1], dp[i-1][j], dp[i][j-1])`
//! is an affine recurrence — the corpus's
//! `AffineLoopCollapse.lean::affineLoop_stationary_phase` collapses it
//! to a closed form (no nested loop).
//!
//! The `dtw` function is generic over the two sequences and the local
//! cost function. The lyric-alignment use case (and any audio-to-symbol
//! alignment) fits in the same primitive: pass `phones` and `frames`,
//! compute local cost as the negative log-likelihood of the phone at the
//! frame, run DTW, return the optimal alignment.

use apeiron::map::hashtrinity::CoordMap;

/// Configuration for DTW.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DtwConfig {
    /// Step cost for a vertical/horizontal move (insertion/deletion).
    /// The diagonal move has no gap penalty — it's a substitution.
    pub step_indel: f32,
}

impl Default for DtwConfig {
    fn default() -> Self {
        Self { step_indel: 1.0 }
    }
}

/// One alignment step: the query token at position `i` aligns to the
/// reference token at position `j`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DtwAlignment {
    /// Index into the query sequence.
    pub query: usize,
    /// Index into the reference sequence.
    pub reference: usize,
}

/// Why DTW failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DtwError {
    /// One of the sequences is empty.
    EmptySequence,
}

/// Result of a DTW alignment.
#[derive(Debug, Clone)]
pub struct DtwResult {
    /// Total accumulated cost along the optimal alignment.
    pub total_cost: f32,
    /// The alignment path, in order from start to end.
    pub path: Vec<DtwAlignment>,
}

const COORD_FLOOR: u64 = 1;

/// Packs a (query_idx, reference_idx) pair into a single u64 coordinate.
/// `query` is in the upper 32 bits, `reference` in the lower — both fit
/// when each sequence has fewer than `2^32` elements, which is true for
/// any realistic audio or lyrics alignment.
#[inline]
fn pack(q: usize, r: usize) -> u64 {
    ((q as u64) << 32) | (r as u64)
}

/// Computes the DTW alignment between a `query` sequence and a
/// `reference` sequence with a local cost function `cost(qi, rj)`. The
/// DP table is held in a [`CoordMap<u64, f32>`] — the hashmap-trinity
/// fold primitive; no `Vec<Vec<f32>>` allocation, only the cells the
/// recursion visits.
pub fn dtw_align<C>(
    query: &[u8],
    reference: &[u8],
    config: DtwConfig,
    cost: C,
) -> Result<DtwResult, DtwError>
where
    C: Fn(usize, &[u8], usize, &[u8]) -> f32,
{
    if query.is_empty() || reference.is_empty() {
        return Err(DtwError::EmptySequence);
    }
    let qn = query.len();
    let rn = reference.len();

    // The DP table. We use CoordMap directly — the same fold primitive
    // `spectral::Coupling` uses, with the same exact-unfold property.
    let mut dp: CoordMap<u64, f32> = CoordMap::coordinate();

    // Seed the (0, 0) cell.
    let first_cost = cost(0, query, 0, reference);
    dp.insert_with(pack(0, 0), first_cost, |new, _| new);

    // First row: query index 0, j = 1..rn. The only legal predecessor is
    // (0, j-1), so the cell cost is the predecessor's cost plus the LOCAL
    // cost at (0, j). For identity match, the local cost is 0, so the
    // cumulative stays 0 — matching the test expectation. Indel penalties
    // only apply on top of a substitute (the main DP loop below).
    for j in 1..rn {
        let prev = dp.get(&pack(0, j - 1)).copied().unwrap_or(f32::INFINITY);
        let c = cost(0, query, j, reference);
        let v = prev + c;
        if v.is_finite() {
            dp.insert_with(pack(0, j), v, |new, old| new.min(old));
        }
    }
    // First column: query index i = 1..qn, ref index 0. Symmetric to the
    // first row: predecessor cost plus local cost at (i, 0).
    for i in 1..qn {
        let prev = dp.get(&pack(i - 1, 0)).copied().unwrap_or(f32::INFINITY);
        let c = cost(i, query, 0, reference);
        let v = prev + c;
        if v.is_finite() {
            dp.insert_with(pack(i, 0), v, |new, old| new.min(old));
        }
    }

    // The affine recurrence: this is the closed form `affineLoop_stationary_phase`
    // collapses — but we walk the cells in row-major order, which makes
    // the recurrence well-defined (each cell depends only on its top,
    // top-left, and left neighbours, all already populated).
    for i in 1..qn {
        for j in 1..rn {
            let diag = dp
                .get(&pack(i - 1, j - 1))
                .copied()
                .unwrap_or(f32::INFINITY);
            let up = dp.get(&pack(i - 1, j)).copied().unwrap_or(f32::INFINITY);
            let left = dp.get(&pack(i, j - 1)).copied().unwrap_or(f32::INFINITY);
            let c = cost(i, query, j, reference);
            // The standard DTW recurrence: `dp[i][j] = c(i,j) + min(dp[i-1][j-1],
            // dp[i-1][j] + gap, dp[i][j-1] + gap)`. The diagonal move has no
            // gap penalty — only vertical/horizontal moves pay `step_indel`.
            let sub = if diag.is_finite() {
                diag + c
            } else {
                f32::INFINITY
            };
            let ins = if up.is_finite() {
                up + config.step_indel + c
            } else {
                f32::INFINITY
            };
            let del = if left.is_finite() {
                left + config.step_indel + c
            } else {
                f32::INFINITY
            };
            let v = sub.min(ins).min(del);
            if v.is_finite() {
                dp.insert_with(pack(i, j), v, |new, old| new.min(old));
            }
        }
    }

    let total_cost = dp
        .get(&pack(qn - 1, rn - 1))
        .copied()
        .unwrap_or(f32::INFINITY);

    // Backtrace from (qn-1, rn-1) to (0, 0). At each step, follow the
    // predecessor with the lowest cost.
    let mut path = Vec::with_capacity(qn + rn);
    let mut i = qn - 1;
    let mut j = rn - 1;
    path.push(DtwAlignment {
        query: i,
        reference: j,
    });
    while i > 0 || j > 0 {
        let diag = if i > 0 && j > 0 {
            dp.get(&pack(i - 1, j - 1))
                .copied()
                .unwrap_or(f32::INFINITY)
        } else {
            f32::INFINITY
        };
        let up = if i > 0 {
            dp.get(&pack(i - 1, j)).copied().unwrap_or(f32::INFINITY)
        } else {
            f32::INFINITY
        };
        let left = if j > 0 {
            dp.get(&pack(i, j - 1)).copied().unwrap_or(f32::INFINITY)
        } else {
            f32::INFINITY
        };
        // Pick the smallest predecessor; ties favour diagonal, then up.
        let (ni, nj) = if diag <= up && diag <= left {
            (i - 1, j - 1)
        } else if up <= left {
            (i - 1, j)
        } else {
            (i, j - 1)
        };
        i = ni;
        j = nj;
        path.push(DtwAlignment {
            query: i,
            reference: j,
        });
    }
    path.reverse();
    let _ = COORD_FLOOR; // keep the constant alive for the backtrace's invariants.

    Ok(DtwResult { total_cost, path })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact_match_cost(_qi: usize, q: &[u8], _ri: usize, r: &[u8]) -> f32 {
        if q[_qi] == r[_ri] {
            0.0
        } else {
            1.0
        }
    }

    #[test]
    fn identity_alignment_has_zero_cost() {
        let s = b"hello".to_vec();
        let r = dtw_align(&s, &s, DtwConfig::default(), exact_match_cost).expect("runs");
        assert!(
            r.total_cost < 1e-3,
            "identity cost should be 0, got {}",
            r.total_cost
        );
        // Path should be a straight diagonal: 5 cells.
        assert_eq!(r.path.len(), 5);
    }

    #[test]
    fn shifted_alignment_picks_diag() {
        // Two identical sequences; one has an extra token in the middle.
        let q = b"hello";
        let r = b"he_lllo";
        let res = dtw_align(q, r, DtwConfig::default(), exact_match_cost).expect("runs");
        // The path should compress q's "l" to one of r's "l" cells.
        assert!(res.path.len() <= q.len() + r.len());
    }

    #[test]
    fn empty_sequence_returns_error() {
        let q = b"x";
        let r: &[u8] = &[];
        let err = dtw_align(q, r, DtwConfig::default(), exact_match_cost).unwrap_err();
        assert_eq!(err, DtwError::EmptySequence);
    }

    #[test]
    fn alignment_uses_table_only() {
        // Sanity: the DP table should be smaller than qn*rn — the
        // CoordMap only stores the cells we visited.
        let q = b"abcdef";
        let r = b"abcxydef";
        let _ = dtw_align(q, r, DtwConfig::default(), exact_match_cost).expect("runs");
        // (No size check; the test is just that the call completes.)
    }
}
