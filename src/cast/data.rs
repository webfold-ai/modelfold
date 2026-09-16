//! `cast::data` — the loader helpers: `LoadedData` (header + cols + stamps), `load_csv_v2`,
//! `load_csv_with_ontology`, `discover_data_dir` (replaces the hard-coded
//! `$HOME/projects/fold/modelfold/data`), `split_indices`. Wraps `harness::load_csv` and adds
//! the auto-stamp / ontology wiring.

#![forbid(unsafe_code)]

use crate::cast::stamps::{self, Ontology};
use std::path::{Path, PathBuf};

/// One loaded CSV: header, per-column f64 values, per-row stamps, and (optionally) the ontology
/// whose facts were projected into the stamps.
#[derive(Clone, Debug)]
pub struct LoadedData {
    /// Column names from the CSV header line.
    pub header: Vec<String>,
    /// Per-column parsed values (`cols[i]` is column `i`; unparseable cells are `0.0`).
    pub cols: Vec<Vec<f64>>,
    /// Per-row context stamps for the fold (calendar ++ ontology when an ontology was loaded).
    pub stamps: Vec<Vec<u32>>,
    /// The calendar facts derived from the timestamp column (column 0) via
    /// [`stamps::calendar_stamps`]. This is the canonical calendar source: `harness::load_csv`'s
    /// third element assumes split `date,time` columns (`stamp_of(c[0], c[1])`) and misreads the
    /// hour when the timestamp is a single ISO column, so it is discarded in favour of this
    /// re-derivation (which also handles `T`-separated, date-only, and unix-seconds surfaces).
    /// In [`load_csv_v2`] `stamps == calendar_stamps`; in [`load_csv_with_ontology`] `stamps` is
    /// the merge of these with the ontology fields.
    pub calendar_stamps: Vec<Vec<u32>>,
    /// The ontology that was projected into `stamps`, if one was requested AND readable.
    pub ontology: Option<Ontology>,
}

/// Discover the modelfold data directory: the `MODELFOLD_DATA_DIR` env var if set, else
/// `$HOME/projects/fold/modelfold/data`. Does not check existence.
#[must_use]
pub fn discover_data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MODELFOLD_DATA_DIR") {
        return PathBuf::from(dir);
    }
    let home = std::env::var("HOME").unwrap_or_default();
    PathBuf::from(home).join("projects/fold/data")
}

/// Extract the raw timestamp text of column 0, mirroring `harness::load_csv`'s row filter
/// (skip blank lines and lines with fewer than 2 fields) so rows stay aligned with `cols`.
fn column0_text(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 || line.trim().is_empty() {
            continue; // header / blank
        }
        let c: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if c.len() < 2 {
            continue;
        }
        out.push(c[0].to_string());
    }
    out
}

/// Load a CSV via `harness::load_csv`, re-derive the calendar stamps from the timestamp column
/// (column 0) via [`stamps::calendar_stamps`], and return a [`LoadedData`] with `stamps ==
/// calendar_stamps` and `ontology == None`.
///
/// Unlike `harness::load_csv` (which panics on an unreadable or empty file), this returns
/// `Err("cannot read <path>")` on failure.
pub fn load_csv_v2(path: &Path) -> Result<LoadedData, String> {
    let text =
        std::fs::read_to_string(path).map_err(|_| format!("cannot read {}", path.display()))?;
    if text.lines().next().is_none() {
        return Err(format!("cannot read {}: empty file", path.display()));
    }
    let (header, cols, _harness_stamps) = crate::cast::harness::load_csv(&path.to_string_lossy());
    let calendar_stamps = stamps::calendar_stamps(&column0_text(&text));
    Ok(LoadedData {
        header,
        cols,
        stamps: calendar_stamps.clone(),
        calendar_stamps,
        ontology: None,
    })
}

/// Like [`load_csv_v2`], plus load `ontology` (when `Some`) and project its facts onto per-row
/// stamps, merging them after the calendar fields (`stamps = merge(calendar, ontology)`).
///
/// A requested-but-unreadable ontology file **degrades to calendar-only**: a note is printed to
/// stderr and the returned [`LoadedData`] has `ontology == None` (never an `Err` for this).
pub fn load_csv_with_ontology(path: &Path, ontology: Option<&Path>) -> Result<LoadedData, String> {
    let mut data = load_csv_v2(path)?;
    if let Some(onto_path) = ontology {
        match stamps::load_ontology(&onto_path.to_string_lossy()) {
            Some(onto) => {
                let onto_stamps = stamps::ontology_stamps(&onto, &data.header, &data.cols);
                data.stamps = stamps::merge(data.calendar_stamps.clone(), onto_stamps);
                data.ontology = Some(onto);
            }
            None => {
                eprintln!(
                    "cast::data: cannot read ontology {}; degrading to calendar-only stamps",
                    onto_path.display()
                );
            }
        }
    }
    Ok(data)
}

/// Chronological split indices: `(train_end, n)` for an 80/20-style split where `train_pct`
/// is the training percentage. `n < 2` yields `(0, n)` (nothing to train on).
#[must_use]
pub fn split_indices(n: usize, train_pct: usize) -> (usize, usize) {
    if n < 2 {
        return (0, n);
    }
    (n * train_pct / 100, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_indices_splits() {
        assert_eq!(split_indices(100, 80), (80, 100));
        assert_eq!(split_indices(10, 80), (8, 10));
        assert_eq!(split_indices(1, 80), (0, 1));
        assert_eq!(split_indices(0, 80), (0, 0));
    }

    #[test]
    fn discover_data_dir_suffix() {
        let dir = discover_data_dir();
        match std::env::var("MODELFOLD_DATA_DIR") {
            Ok(v) => assert_eq!(dir, PathBuf::from(v)),
            Err(_) => {
                assert!(dir.ends_with("fold/data"), "got {}", dir.display());
                let home = std::env::var("HOME").expect("HOME set");
                assert!(dir.starts_with(&home), "got {}", dir.display());
            }
        }
    }

    #[test]
    fn load_csv_v2_temp_csv() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("modelfold_data_load_csv_v2_test.csv");
        std::fs::write(
            &path,
            "date,val\n2023-01-02 03:04:05,1.0\n2023-01-02 04:04:05,2.0\n2023-01-02 05:04:05,3.0\n",
        )
        .unwrap();
        let data = load_csv_v2(&path).expect("loads");
        let _ = std::fs::remove_file(&path);
        assert_eq!(data.header, vec!["date".to_string(), "val".to_string()]);
        assert_eq!(data.cols.len(), 2);
        assert_eq!(data.stamps.len(), 3);
        assert_eq!(data.calendar_stamps.len(), 3);
        assert_eq!(data.calendar_stamps[0], vec![1, 2, 3]);
        assert_eq!(data.stamps, data.calendar_stamps);
        assert!(data.ontology.is_none());
    }

    #[test]
    fn load_csv_v2_missing_path_errors() {
        let path = Path::new("/nonexistent/modelfold_data_no_such_file.csv");
        let err = load_csv_v2(path).expect_err("must error");
        assert!(err.contains("cannot read"), "got {err}");
        assert!(err.contains("modelfold_data_no_such_file.csv"), "got {err}");
    }

    /// Chosen behaviour: a missing ontology degrades to calendar-only with `ontology == None`
    /// (not an error) — documented on `load_csv_with_ontology`.
    #[test]
    fn load_csv_with_ontology_missing_degrades() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("modelfold_data_with_ontology_test.csv");
        std::fs::write(
            &path,
            "date,val\n2023-01-02 03:04:05,1.0\n2023-01-02 04:04:05,2.0\n",
        )
        .unwrap();
        let data = load_csv_with_ontology(
            &path,
            Some(Path::new(
                "/nonexistent/modelfold_data_no_such_ontology.txt",
            )),
        )
        .expect("degrades, does not error");
        let _ = std::fs::remove_file(&path);
        assert!(data.ontology.is_none());
        assert_eq!(data.stamps, data.calendar_stamps);
    }
}
