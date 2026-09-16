//! Series plumbing: the per-window normalization both target models use, and a dependency-free
//! CSV reader for their published example data.

use std::io::BufRead;

/// The per-window affine normalization `KronosPredictor.predict` applies before tokenizing, and
/// inverts after decoding: a **per-column z-score over the context window only**, then a symmetric
/// clip.
///
/// Reproduced exactly rather than approximated, because every measured comparison in this crate is
/// against that model's own published outputs — `x_mean, x_std = np.mean(x, 0), np.std(x, 0)`,
/// `x = clip((x − mean) / (std + 1e-5), −clip, clip)`, and the inverse
/// `pred * (std + 1e-5) + mean`. `np.std` is the **population** standard deviation (`ddof=0`); the
/// `1e-5` is inside the divisor, not added to the variance, so it must be reproduced literally or
/// the round-trip is off by a scale factor on low-variance columns.
///
/// Statistics come from the context window alone, so nothing downstream of a window sees a value
/// derived from its own future.
#[derive(Clone, Debug)]
pub struct Window {
    /// Per-column mean over the context rows.
    pub mean: Vec<f64>,
    /// Per-column population standard deviation over the context rows.
    pub std: Vec<f64>,
    /// The symmetric clip applied after standardizing (Kronos ships `clip=5`).
    pub clip: f64,
}

impl Window {
    /// Fit the per-column statistics over rows `[start, start+len)` of `cols`.
    #[must_use]
    pub fn fit(cols: &[Vec<f64>], start: usize, len: usize, clip: f64) -> Window {
        let n = len as f64;
        let mut mean = Vec::with_capacity(cols.len());
        let mut std = Vec::with_capacity(cols.len());
        for c in cols {
            let m = c[start..start + len].iter().sum::<f64>() / n;
            let var = c[start..start + len]
                .iter()
                .map(|&x| (x - m) * (x - m))
                .sum::<f64>()
                / n;
            mean.push(m);
            std.push(var.sqrt());
        }
        Window { mean, std, clip }
    }

    /// Standardize one raw value of column `v`.
    #[inline]
    #[must_use]
    pub fn norm(&self, v: usize, x: f64) -> f64 {
        ((x - self.mean[v]) / (self.std[v] + 1e-5)).clamp(-self.clip, self.clip)
    }

    /// Invert one standardized value of column `v` back to raw units.
    #[inline]
    #[must_use]
    pub fn denorm(&self, v: usize, z: f64) -> f64 {
        z * (self.std[v] + 1e-5) + self.mean[v]
    }

    /// Standardize every row of every column (the whole series, under this window's statistics).
    #[must_use]
    pub fn apply(&self, cols: &[Vec<f64>]) -> Vec<Vec<f64>> {
        cols.iter()
            .enumerate()
            .map(|(v, c)| c.iter().map(|&x| self.norm(v, x)).collect())
            .collect()
    }
}

/// A parsed CSV: the header names and one `Vec<f64>` per column (non-numeric cells become `NaN`).
pub struct Csv {
    /// Column names, in file order, with any UTF-8 BOM stripped from the first.
    pub header: Vec<String>,
    /// One column of parsed values per header entry.
    pub cols: Vec<Vec<f64>>,
    /// The raw text of the first column, kept for timestamps.
    pub stamps: Vec<String>,
}

impl Csv {
    /// Read `path`, splitting on commas (the published example files are plain comma CSV with no
    /// quoting). The first column's text is retained in [`Csv::stamps`] because it is a timestamp
    /// in every file this crate reads.
    ///
    /// Streams the file line-by-line via [`std::io::BufReader`] rather than reading it whole into
    /// one `String` first: the raw text is never resident beyond one line at a time, so peak
    /// memory is the parsed `header`/`cols`/`stamps` output plus a bounded read buffer, not
    /// `file_bytes + parsed_bytes` held at once. The parsed columns are still fully materialized
    /// on return — every real caller (`Csv::select`, per-Type/per-origin slicing in the plant
    /// sensor benchmarks) needs random access to arbitrary rows scattered across the whole file,
    /// which is not a reducible running statistic, so that part is a deliberate choice, not the
    /// habit this streams away.
    ///
    /// # Errors
    /// Propagates any I/O error from reading the file, including a mid-file decode error that
    /// `read_to_string` would have surfaced up front — reading incrementally means such an error
    /// now takes as many lines to reach, but it is still returned via `?` rather than swallowed.
    pub fn read(path: &str) -> std::io::Result<Csv> {
        let file = std::fs::File::open(path)?;
        let mut lines = std::io::BufReader::new(file).lines();
        let head = match lines.next() {
            Some(line) => line?,
            None => String::new(),
        };
        let head = head.trim_start_matches('\u{feff}');
        let header: Vec<String> = head.split(',').map(|s| s.trim().to_string()).collect();
        let mut cols: Vec<Vec<f64>> = vec![Vec::new(); header.len()];
        let mut stamps = Vec::new();
        for line in lines {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let mut n = 0usize;
            for (i, cell) in line.split(',').enumerate() {
                if i >= header.len() {
                    break;
                }
                if i == 0 {
                    stamps.push(cell.trim().to_string());
                }
                cols[i].push(cell.trim().parse::<f64>().unwrap_or(f64::NAN));
                n += 1;
            }
            for c in cols.iter_mut().take(header.len()).skip(n) {
                c.push(f64::NAN);
            }
        }
        Ok(Csv {
            header,
            cols,
            stamps,
        })
    }

    /// The column named `name`, or `None` if the header has no such entry.
    #[must_use]
    pub fn col(&self, name: &str) -> Option<&Vec<f64>> {
        self.header
            .iter()
            .position(|h| h == name)
            .map(|i| &self.cols[i])
    }

    /// The named columns in the given order, cloned into a fresh matrix.
    ///
    /// # Panics
    /// Panics if any name is absent from the header — a benchmark reading the wrong schema should
    /// stop, not silently forecast a column of `NaN`.
    #[must_use]
    pub fn select(&self, names: &[&str]) -> Vec<Vec<f64>> {
        names
            .iter()
            .map(|n| {
                self.col(n)
                    .unwrap_or_else(|| panic!("column {n:?} not in header {:?}", self.header))
                    .clone()
            })
            .collect()
    }

    /// Number of data rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.cols.first().map_or(0, Vec::len)
    }
}

impl Csv {
    /// The column at `idx`, if it exists — the index form `examples/harness.rs` uses.
    #[must_use]
    pub fn col_by_idx(&self, idx: usize) -> Option<&Vec<f64>> {
        self.cols.get(idx)
    }

    /// The header name at `idx`, if it exists.
    #[must_use]
    pub fn col_name(&self, idx: usize) -> Option<&str> {
        self.header.get(idx).map(|s| s.as_str())
    }

    /// Number of columns.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.cols.len()
    }
}

/// Stream one column's raw text by position (0-indexed against the header row, which is skipped),
/// without materializing the whole file or building the numeric matrix.
///
/// [`Csv`] only retains column 0 as text (in [`Csv::stamps`]) because that is the timestamp column
/// in every file this crate reads; a caller that needs a *different* raw text column (e.g. AI4I's
/// `Type` column, which `Csv::read` would otherwise parse to `NaN`) used to re-read the whole file
/// a second time with its own ad hoc `read_to_string` + `.lines()` just to pull one field per row.
/// This does the same job in one streaming pass, so reading `path` twice is never necessary just to
/// see it two different ways.
///
/// # Errors
/// Propagates any I/O error from reading the file.
pub fn read_column_strings(path: &str, col: usize) -> std::io::Result<Vec<String>> {
    let file = std::fs::File::open(path)?;
    let mut lines = std::io::BufReader::new(file).lines();
    lines.next(); // header row, discarded
    let mut out = Vec::new();
    for line in lines {
        let line = line?;
        if let Some(cell) = line.split(',').nth(col) {
            out.push(cell.trim().to_string());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The normalization round-trips: `denorm(norm(x)) == x` for any value inside the clip.
    #[test]
    fn window_roundtrip() {
        let cols = vec![
            vec![10.0, 11.0, 12.0, 13.0],
            vec![100.0, 100.0, 100.0, 100.0],
        ];
        let w = Window::fit(&cols, 0, 4, 5.0);
        for v in 0..2 {
            for &x in &cols[v] {
                let z = w.norm(v, x);
                assert!(
                    (w.denorm(v, z) - x).abs() < 1e-9,
                    "col {v} value {x} round-trip"
                );
            }
        }
        // a constant column has std 0; the 1e-5 floor keeps the transform finite and invertible
        assert!(w.std[1] == 0.0 && w.norm(1, 100.0).abs() < 1e-9);
    }

    /// The clip is symmetric and applied after standardizing, as in the reference implementation.
    #[test]
    fn window_clips() {
        let cols = vec![vec![0.0, 0.0, 0.0, 1.0]];
        let w = Window::fit(&cols, 0, 4, 0.5);
        assert!(w.norm(0, 1e9) == 0.5, "clipped above");
        assert!(w.norm(0, -1e9) == -0.5, "clipped below");
    }
}
