//! Closed-form ridge probe over frozen features — the fold-native readout.
//!
//! The probe is a monoid accumulate: `XᵀX` and `XᵀY` are sums over rows, so shards can be folded
//! independently, merged with `+`, and a shard can be removed again exactly with `unfold`. Training
//! is one symmetric solve, with no epochs and no gradient steps. The same accumulate-then-solve
//! shape is what modelfold's `foldtrain` does; this copy is self-contained so the EO crate builds
//! without the main crate's git dependencies.

/// Accumulated sufficient statistics of a ridge classifier with a bias term.
#[derive(Clone, Debug)]
pub struct RidgeProbe {
    /// Feature width, excluding the appended bias column.
    pub dim: usize,
    /// Number of classes (one-hot targets).
    pub classes: usize,
    /// Rows folded so far, net of unfolds.
    pub count: i64,
    /// `(dim+1) x (dim+1)` row-major Gram matrix `XᵀX` over `[x, 1]`.
    gram: Vec<f64>,
    /// `(dim+1) x classes` row-major cross term `XᵀY`.
    cross: Vec<f64>,
}

/// A solved linear head: `scores = [x, 1] · W`, with `W` of shape `(dim+1) x classes`.
#[derive(Clone, Debug)]
pub struct Head {
    pub dim: usize,
    pub classes: usize,
    pub weights: Vec<f64>,
}

impl RidgeProbe {
    /// An empty probe over `dim`-wide features and `classes` classes.
    pub fn new(dim: usize, classes: usize) -> Self {
        let d = dim + 1;
        RidgeProbe {
            dim,
            classes,
            count: 0,
            gram: vec![0.0; d * d],
            cross: vec![0.0; d * classes],
        }
    }

    /// Fold `rows` feature rows (row-major, `rows x dim`) with their integer labels.
    pub fn fold(&mut self, x: &[f32], labels: &[usize]) {
        self.accumulate(x, labels, 1.0);
    }

    /// Remove previously folded rows exactly.
    pub fn unfold(&mut self, x: &[f32], labels: &[usize]) {
        self.accumulate(x, labels, -1.0);
    }

    /// Merge another probe of the same shape into this one.
    pub fn merge(&mut self, other: &RidgeProbe) {
        assert_eq!(
            (self.dim, self.classes),
            (other.dim, other.classes),
            "probe shape mismatch"
        );
        for (a, b) in self.gram.iter_mut().zip(&other.gram) {
            *a += b;
        }
        for (a, b) in self.cross.iter_mut().zip(&other.cross) {
            *a += b;
        }
        self.count += other.count;
    }

    fn accumulate(&mut self, x: &[f32], labels: &[usize], sign: f64) {
        let d = self.dim + 1;
        assert_eq!(
            x.len(),
            labels.len() * self.dim,
            "feature/label length mismatch"
        );
        let mut row = vec![0.0f64; d];
        for (r, &label) in labels.iter().enumerate() {
            assert!(label < self.classes, "label {label} out of range");
            for j in 0..self.dim {
                row[j] = x[r * self.dim + j] as f64;
            }
            row[self.dim] = 1.0;
            for i in 0..d {
                for j in 0..d {
                    self.gram[i * d + j] += sign * row[i] * row[j];
                }
                self.cross[i * self.classes + label] += sign * row[i];
            }
            self.count += sign as i64;
        }
    }

    /// Solve `(XᵀX + λI) W = XᵀY`. The bias column is not regularised.
    pub fn solve(&self, lambda: f64) -> Head {
        let d = self.dim + 1;
        let mut a = self.gram.clone();
        for i in 0..self.dim {
            a[i * d + i] += lambda;
        }
        let l = cholesky(&a, d).expect("XᵀX + λI is positive definite for λ > 0");
        let mut weights = vec![0.0; d * self.classes];
        for c in 0..self.classes {
            let b: Vec<f64> = (0..d).map(|i| self.cross[i * self.classes + c]).collect();
            let w = chol_solve(&l, &b, d);
            for i in 0..d {
                weights[i * self.classes + c] = w[i];
            }
        }
        Head {
            dim: self.dim,
            classes: self.classes,
            weights,
        }
    }
}

impl Head {
    /// Class scores for `rows` feature rows, row-major `rows x classes`.
    pub fn scores(&self, x: &[f32], rows: usize) -> Vec<f64> {
        let mut out = vec![0.0; rows * self.classes];
        for r in 0..rows {
            for c in 0..self.classes {
                let mut s = self.weights[self.dim * self.classes + c];
                for j in 0..self.dim {
                    s += x[r * self.dim + j] as f64 * self.weights[j * self.classes + c];
                }
                out[r * self.classes + c] = s;
            }
        }
        out
    }

    /// Argmax class per row.
    pub fn predict(&self, x: &[f32], rows: usize) -> Vec<usize> {
        let s = self.scores(x, rows);
        (0..rows)
            .map(|r| {
                let row = &s[r * self.classes..(r + 1) * self.classes];
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            })
            .collect()
    }

    /// Fraction of rows whose argmax equals the label.
    pub fn accuracy(&self, x: &[f32], labels: &[usize]) -> f64 {
        let pred = self.predict(x, labels.len());
        let hits = pred.iter().zip(labels).filter(|(p, l)| p == l).count();
        hits as f64 / labels.len().max(1) as f64
    }
}

/// Lower-triangular Cholesky factor of a symmetric positive-definite `d x d` matrix.
pub fn cholesky(a: &[f64], d: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut s = a[i * d + j];
            for k in 0..j {
                s -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                l[i * d + i] = s.sqrt();
            } else {
                l[i * d + j] = s / l[j * d + j];
            }
        }
    }
    Some(l)
}

/// Solve `L Lᵀ x = b` given the Cholesky factor `L`.
pub fn chol_solve(l: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut y = vec![0.0; d];
    for i in 0..d {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * d + k] * y[k];
        }
        y[i] = s / l[i * d + i];
    }
    let mut x = vec![0.0; d];
    for i in (0..d).rev() {
        let mut s = y[i];
        for k in (i + 1)..d {
            s -= l[k * d + i] * x[k];
        }
        x[i] = s / l[i * d + i];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separable_classes_are_learned_exactly() {
        // Two well-separated clusters in 2-D.
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..200 {
            let t = (i as f32) * 0.01;
            x.extend_from_slice(&[-3.0 + t.sin() * 0.2, 0.0 + t.cos() * 0.2]);
            y.push(0);
            x.extend_from_slice(&[3.0 + t.cos() * 0.2, 0.0 + t.sin() * 0.2]);
            y.push(1);
        }
        let mut p = RidgeProbe::new(2, 2);
        p.fold(&x, &y);
        let head = p.solve(1e-3);
        assert_eq!(head.accuracy(&x, &y), 1.0);
    }

    #[test]
    fn merge_matches_single_pass_and_unfold_is_exact() {
        let x: Vec<f32> = (0..60)
            .map(|i| ((i * 37 % 11) as f32) / 3.0 - 1.0)
            .collect();
        let y: Vec<usize> = (0..20).map(|i| (i * 7) % 3).collect();
        let mut whole = RidgeProbe::new(3, 3);
        whole.fold(&x, &y);

        let mut a = RidgeProbe::new(3, 3);
        let mut b = RidgeProbe::new(3, 3);
        a.fold(&x[..30], &y[..10]);
        b.fold(&x[30..], &y[10..]);
        a.merge(&b);
        for (u, v) in whole.gram.iter().zip(&a.gram) {
            assert!((u - v).abs() < 1e-9);
        }
        assert_eq!(a.count, whole.count);

        // Unfolding the second shard restores the first shard alone.
        a.unfold(&x[30..], &y[10..]);
        let mut first_only = RidgeProbe::new(3, 3);
        first_only.fold(&x[..30], &y[..10]);
        for (u, v) in first_only.cross.iter().zip(&a.cross) {
            assert!((u - v).abs() < 1e-9);
        }
        assert_eq!(a.count, 10);
    }
}
