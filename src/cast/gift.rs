//! Loaded GIFT-Eval series plus the benchmark's FIXED evaluation windows.
//!
//! # Where the data comes from
//!
//! The GIFT-Eval benchmark ships as HuggingFace `datasets` Arrow directories. Pulling arrow-rs
//! into this crate to read a list of float vectors is not worth it, so the Arrow is converted
//! once, out-of-band, by `benchmarks/scripts/export_gifteval.py`, into the flat `CFSERIE1` binary
//! that this module reads. That script copies values verbatim (float32 -> float64, an exact
//! widening) and performs no imputation, resampling, rescaling or synthesis of any kind. Since
//! `prediction_length`/`windows` depend on `term` (see below), one `.cfseries` file covers one
//! full `dataset/freq/term` task — the same granularity as a leaderboard row.
//!
//! Regenerate with:
//!
//! ```text
//! python benchmarks/scripts/export_gifteval.py --task solar/H/short --task solar/H/medium
//! # or, for the complete official 97-row benchmark:
//! python benchmarks/scripts/export_gifteval.py --all
//! ```
//!
//! Output lands in `modelfold/data/<dataset>_<freq>_<term>.cfseries`, which
//! [`load_dataset`](SeriesSet::load_dataset) resolves directly: `load_dataset("solar/H/short")`
//! -> `solar_H_short.cfseries` via [`dataset_file_name`].
//!
//! # The split convention, and where it came from
//!
//! **This is transcribed from the official loader, not invented here.** Source:
//! `src/gift_eval/data.py` in <https://github.com/SalesforceAIResearch/gift-eval> (branch `main`,
//! fetched 2026-07-31). The load-bearing constants there are:
//!
//! ```text
//! TEST_SPLIT = 0.1
//! MAX_WINDOW = 20
//! PRED_LENGTH_MAP = {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60}
//! Term.SHORT/MEDIUM/LONG multiplier = 1 / 10 / 15
//!
//! prediction_length = term.multiplier * PRED_LENGTH_MAP[freq]
//! windows = min(max(1, ceil(TEST_SPLIT * min_series_length / prediction_length)), MAX_WINDOW)
//!
//! training_dataset   = split(ds, offset=-prediction_length * (windows + 1))[0]
//! validation_dataset = split(ds, offset=-prediction_length * windows)[0]
//! test_data          = split(ds, offset=-prediction_length * windows)[1]
//!                        .generate_instances(prediction_length, windows,
//!                                            distance=prediction_length)
//! ```
//!
//! `gluonts.dataset.split.split(ds, offset=-k)` truncates each entry to `series[..len - k]`, and
//! `generate_instances(.., distance=prediction_length)` walks non-overlapping windows forward from
//! that cut. So for a series of length `L` with prediction length `P` and `W` windows:
//!
//! ```text
//! train                = series[.. L - P * (W + 1)]
//! validation           = series[.. L - P * W]
//! test window i (0..W) = context series[.. L - P*W + i*P]
//!                        target  series[L - P*W + i*P .. L - P*W + (i+1)*P]
//! ```
//!
//! The final window's target ends exactly at `L`. Note the *test contexts overlap the validation
//! range and each other* — that is the benchmark's design (rolling origin), not leakage, because
//! every context is strictly earlier than its own target. What must never happen is a model seeing
//! index `>= L - P*W + i*P` while predicting window `i`; [`TestWindow`] enforces that by
//! construction, since `context` and `target` are disjoint adjacent slices.
//!
//! `P` and `W` are computed by the exporter from the *shortest* series in the dataset and stored
//! in the file header. This module re-derives the per-series indices from each series' own length,
//! which keeps the convention right for ragged datasets.
//!
//! For `solar/H` this resolves concretely to `P = 48`, `W = 19`, `L = 8760`, so
//! `train = [0, 7800)`, `validation = [0, 7848)`, and the test targets tile `[7848, 8760)`.
//!
//! # File format `CFSERIE1`
//!
//! Little-endian throughout. `str` means a `u32` byte length followed by that many UTF-8 bytes.
//!
//! ```text
//! magic              [u8; 8]   b"CFSERIE1"
//! version            u32       = 1
//! n_series           u32
//! prediction_length  u32
//! windows            u32
//! dataset_name       str       e.g. "solar/H"
//! freq               str       e.g. "H"
//! repeat n_series times:
//!     name           str       the Arrow `item_id`, e.g. "item_0"
//!     n_values       u64
//!     values         [f64; n_values]
//! ```
//!
//! Missing observations are `NaN` (GIFT-Eval's own convention). Series may differ in length.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

/// Magic bytes at the head of every `.cfseries` file.
pub const MAGIC: &[u8; 8] = b"CFSERIE1";
/// Format version this module understands.
pub const FORMAT_VERSION: u32 = 1;

/// One univariate time series.
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    /// The GIFT-Eval `item_id`, e.g. `"item_0"`.
    pub name: String,
    /// Pandas-style frequency string as recorded in the Arrow file, e.g. `"H"`, `"15T"`.
    pub freq: String,
    /// Observations in time order. `NaN` marks a missing observation.
    pub values: Vec<f64>,
}

impl Series {
    /// Number of observations.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the series has no observations.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Count of non-finite entries (missing observations, and any inf).
    pub fn missing(&self) -> usize {
        self.values.iter().filter(|v| !v.is_finite()).count()
    }

    /// `(min, max)` over finite values, or `None` if every value is non-finite.
    pub fn finite_range(&self) -> Option<(f64, f64)> {
        let mut it = self.values.iter().copied().filter(|v| v.is_finite());
        let first = it.next()?;
        Some(it.fold((first, first), |(lo, hi), v| (lo.min(v), hi.max(v))))
    }
}

/// A dataset: every series at one frequency, plus the benchmark's fixed window geometry.
#[derive(Clone, Debug)]
pub struct SeriesSet {
    /// e.g. `"solar/H"`.
    pub dataset: String,
    /// e.g. `"H"`.
    pub freq: String,
    /// GIFT-Eval `prediction_length` (horizon of every test window).
    pub prediction_length: usize,
    /// GIFT-Eval `windows` (number of rolling test origins).
    pub windows: usize,
    /// The series, in the order they appear in the source Arrow file.
    pub series: Vec<Series>,
}

/// One fixed evaluation window: the history a model may read, and the horizon it must predict.
///
/// `context` and `target` are disjoint and adjacent, so a model handed a `TestWindow` cannot see
/// its own target.
#[derive(Clone, Copy, Debug)]
pub struct TestWindow<'a> {
    /// Index into [`SeriesSet::series`].
    pub series_index: usize,
    /// The series' `item_id`.
    pub series_name: &'a str,
    /// Rolling-origin index in `0..windows`, or `None` for the validation window.
    pub window_index: Option<usize>,
    /// Everything strictly before the forecast origin: `series[.. origin]`.
    pub context: &'a [f64],
    /// The horizon to predict: `series[origin .. origin + prediction_length]`.
    pub target: &'a [f64],
}

impl SeriesSet {
    /// Read a `CFSERIE1` file produced by `scripts/export_gifteval.py`.
    ///
    /// Streams directly off a buffered file handle rather than reading the whole file into a
    /// `Vec<u8>` first — the earlier version did `fs::read` (the whole file) and then parsed it
    /// into `Vec<Series>` while that byte buffer was still alive, so peak memory during load was
    /// roughly **2x the file size**. Confirmed on `electricity_15T_medium.cfseries` (396 MB):
    /// that alone accounted for most of the ~1 GB peak RSS a single-task run measured. This
    /// version's only extra allocation beyond the final `Vec<Series>` is one reused 64 KiB chunk
    /// buffer ([`read_values`]), independent of file or series size.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, SeriesError> {
        let path = path.as_ref();
        let file = fs::File::open(path).map_err(|e| SeriesError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        let mut r = std::io::BufReader::new(file);
        parse_stream(&mut r).map_err(|e| match e {
            SeriesError::Format { detail, .. } => SeriesError::Format {
                path: Some(path.to_path_buf()),
                detail,
            },
            other => other,
        })
    }

    /// Load a dataset by GIFT-Eval name (e.g. `"solar/H"`) from [`default_data_dir`].
    pub fn load_dataset(name: &str) -> Result<Self, SeriesError> {
        SeriesSet::load(default_data_dir().join(dataset_file_name(name)))
    }

    /// Parse a `CFSERIE1` image already in memory — same streaming parser as [`load`](Self::load),
    /// just fed from a `std::io::Cursor` over the given slice instead of a file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SeriesError> {
        let mut r = std::io::Cursor::new(bytes);
        parse_stream(&mut r)
    }

    /// Every series must be long enough to hold a non-empty train prefix plus all `windows`
    /// targets, or the split is meaningless.
    fn validate(&self) -> Result<(), SeriesError> {
        let need = self
            .prediction_length
            .checked_mul(self.windows + 1)
            .ok_or_else(|| SeriesError::format("prediction_length * (windows+1) overflows"))?;
        for s in &self.series {
            if s.values.len() <= need {
                return Err(SeriesError::format(format!(
                    "series {:?} has {} points, but the split needs more than {} \
                     (prediction_length {} x (windows {} + 1)) to leave any training data",
                    s.name,
                    s.values.len(),
                    need,
                    self.prediction_length,
                    self.windows
                )));
            }
        }
        Ok(())
    }

    /// Number of series.
    pub fn len(&self) -> usize {
        self.series.len()
    }

    /// Whether the set holds no series.
    pub fn is_empty(&self) -> bool {
        self.series.is_empty()
    }

    /// Total number of test windows across the whole dataset: `n_series * windows`.
    pub fn total_windows(&self) -> usize {
        self.series.len() * self.windows
    }

    /// End (exclusive) of the training prefix for a series of length `len`:
    /// `len - prediction_length * (windows + 1)`.
    pub fn train_end(&self, len: usize) -> usize {
        len.saturating_sub(self.prediction_length * (self.windows + 1))
    }

    /// End (exclusive) of the validation prefix for a series of length `len`, which is also the
    /// forecast origin of test window 0: `len - prediction_length * windows`.
    pub fn validation_end(&self, len: usize) -> usize {
        len.saturating_sub(self.prediction_length * self.windows)
    }

    /// Training slice of `series` — the only data a model may fit on.
    pub fn train<'a>(&self, series: &'a Series) -> &'a [f64] {
        &series.values[..self.train_end(series.values.len())]
    }

    /// Validation slice of `series` (train plus the one held-out window before the test region).
    pub fn validation<'a>(&self, series: &'a Series) -> &'a [f64] {
        &series.values[..self.validation_end(series.values.len())]
    }

    /// The single window between `train_end` and `validation_end`, for hyperparameter selection.
    ///
    /// Tuning on the test windows is exactly the selection bias this crate exists to avoid; tune
    /// here instead. Its `window_index` is `None` so it can never be mistaken for a scored window.
    pub fn validation_window(&self, series_index: usize) -> Option<TestWindow<'_>> {
        let s = self.series.get(series_index)?;
        let origin = self.train_end(s.values.len());
        let end = self.validation_end(s.values.len());
        debug_assert!(origin <= end && end <= s.values.len());
        Some(TestWindow {
            series_index,
            series_name: &s.name,
            window_index: None,
            context: &s.values[..origin],
            target: &s.values[origin..end],
        })
    }

    /// The fixed test window `window_index` of series `series_index`.
    pub fn test_window(&self, series_index: usize, window_index: usize) -> Option<TestWindow<'_>> {
        if window_index >= self.windows {
            return None;
        }
        let s = self.series.get(series_index)?;
        let origin = self.validation_end(s.values.len()) + window_index * self.prediction_length;
        let end = origin + self.prediction_length;
        debug_assert!(end <= s.values.len());
        Some(TestWindow {
            series_index,
            series_name: &s.name,
            window_index: Some(window_index),
            context: &s.values[..origin],
            target: &s.values[origin..end],
        })
    }

    /// Every fixed test window, series-major then window-major.
    ///
    /// This is the complete GIFT-Eval evaluation set for this dataset. Evaluate on all of it —
    /// reporting a subset chosen after seeing the scores is the selection bias this crate exists
    /// to avoid.
    pub fn test_windows(&self) -> impl Iterator<Item = TestWindow<'_>> + '_ {
        (0..self.series.len()).flat_map(move |si| {
            (0..self.windows).map(move |wi| {
                self.test_window(si, wi)
                    .expect("indices are in range by construction")
            })
        })
    }

    /// Descriptive statistics over every value in every series. Useful for sanity checks; see
    /// `tests/series_test.rs` for the ones that actually assert.
    pub fn stats(&self) -> SetStats {
        let mut st = SetStats {
            n_series: self.series.len(),
            n_points: 0,
            n_missing: 0,
            n_zero: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            mean: f64::NAN,
            min_len: usize::MAX,
            max_len: 0,
        };
        let mut sum = 0.0f64;
        let mut n_finite = 0usize;
        for s in &self.series {
            st.n_points += s.values.len();
            st.min_len = st.min_len.min(s.values.len());
            st.max_len = st.max_len.max(s.values.len());
            for &v in &s.values {
                if v.is_finite() {
                    n_finite += 1;
                    sum += v;
                    if v < st.min {
                        st.min = v;
                    }
                    if v > st.max {
                        st.max = v;
                    }
                    if v == 0.0 {
                        st.n_zero += 1;
                    }
                } else {
                    st.n_missing += 1;
                }
            }
        }
        if st.min_len == usize::MAX {
            st.min_len = 0;
        }
        if n_finite > 0 {
            st.mean = sum / n_finite as f64;
        }
        st
    }
}

/// Descriptive statistics over a [`SeriesSet`]. `min`/`max`/`mean` ignore non-finite values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SetStats {
    pub n_series: usize,
    pub n_points: usize,
    pub n_missing: usize,
    pub n_zero: usize,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub min_len: usize,
    pub max_len: usize,
}

impl fmt::Display for SetStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} series, len {}..={}, {} points, {} missing, {} zero, finite range [{}, {}], mean {}",
            self.n_series,
            self.min_len,
            self.max_len,
            self.n_points,
            self.n_missing,
            self.n_zero,
            self.min,
            self.max,
            self.mean
        )
    }
}

/// The 97 official `dataset/freq/term` rows the GIFT-Eval leaderboard scores — scraped verbatim
/// from `results/seasonal_naive/all_results.csv` on the `Salesforce/GIFT-Eval` HF Space (fetched
/// 2026-08-01/02). The single source of truth this list is transcribed from: keep it and
/// `benchmarks/scripts/export_gifteval.py`'s `OFFICIAL_TASKS` in sync (both are copies of the same
/// 97 strings, generated together — see that script if this list ever needs regenerating).
pub const OFFICIAL_TASKS: &[&str] = &[
    "bitbrains_fast_storage/H/short",
    "bitbrains_fast_storage/5T/short",
    "bitbrains_fast_storage/5T/medium",
    "bitbrains_fast_storage/5T/long",
    "solar/H/short",
    "solar/H/medium",
    "solar/H/long",
    "solar/W/short",
    "solar/D/short",
    "solar/10T/short",
    "solar/10T/medium",
    "solar/10T/long",
    "m_dense/D/short",
    "m_dense/H/short",
    "m_dense/H/medium",
    "m_dense/H/long",
    "ett2/H/short",
    "ett2/H/medium",
    "ett2/H/long",
    "ett2/D/short",
    "ett2/W/short",
    "ett2/15T/short",
    "ett2/15T/medium",
    "ett2/15T/long",
    "ett1/H/short",
    "ett1/H/medium",
    "ett1/H/long",
    "ett1/D/short",
    "ett1/W/short",
    "ett1/15T/short",
    "ett1/15T/medium",
    "ett1/15T/long",
    "electricity/15T/short",
    "electricity/15T/medium",
    "electricity/15T/long",
    "electricity/W/short",
    "electricity/H/short",
    "electricity/H/medium",
    "electricity/H/long",
    "electricity/D/short",
    "bitbrains_rnd/H/short",
    "bitbrains_rnd/5T/short",
    "bitbrains_rnd/5T/medium",
    "bitbrains_rnd/5T/long",
    "loop_seattle/H/short",
    "loop_seattle/H/medium",
    "loop_seattle/H/long",
    "loop_seattle/5T/short",
    "loop_seattle/5T/medium",
    "loop_seattle/5T/long",
    "loop_seattle/D/short",
    "bizitobs_application/10S/short",
    "bizitobs_application/10S/medium",
    "bizitobs_application/10S/long",
    "bizitobs_service/10S/short",
    "bizitobs_service/10S/medium",
    "bizitobs_service/10S/long",
    "bizitobs_l2c/5T/short",
    "bizitobs_l2c/5T/medium",
    "bizitobs_l2c/5T/long",
    "bizitobs_l2c/H/short",
    "bizitobs_l2c/H/medium",
    "bizitobs_l2c/H/long",
    "temperature_rain/D/short",
    "saugeen/W/short",
    "saugeen/M/short",
    "saugeen/D/short",
    "covid_deaths/D/short",
    "us_births/D/short",
    "us_births/M/short",
    "us_births/W/short",
    "m4_weekly/W/short",
    "m4_quarterly/Q/short",
    "m4_daily/D/short",
    "m4_hourly/H/short",
    "m4_yearly/A/short",
    "m4_monthly/M/short",
    "car_parts/M/short",
    "sz_taxi/H/short",
    "sz_taxi/15T/short",
    "sz_taxi/15T/medium",
    "sz_taxi/15T/long",
    "hospital/M/short",
    "jena_weather/10T/short",
    "jena_weather/10T/medium",
    "jena_weather/10T/long",
    "jena_weather/D/short",
    "jena_weather/H/short",
    "jena_weather/H/medium",
    "jena_weather/H/long",
    "kdd_cup_2018/D/short",
    "kdd_cup_2018/H/short",
    "kdd_cup_2018/H/medium",
    "kdd_cup_2018/H/long",
    "restaurant/D/short",
    "hierarchical_sales/D/short",
    "hierarchical_sales/W/short",
];

/// `"solar/H"` -> `"solar_H.cfseries"`, matching what `export_gifteval.py` writes.
pub fn dataset_file_name(dataset: &str) -> String {
    format!("{}.cfseries", dataset.replace('/', "_"))
}

/// Directory holding exported `.cfseries` files: `$CASTFOLD_DATA_DIR`, else `<crate>/data`.
pub fn default_data_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("CASTFOLD_DATA_DIR") {
        return PathBuf::from(dir);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../data")
}

/// Forward-fill (last observation carried forward) imputation of `NaN` — GIFT-Eval's own
/// convention for missing observations (confirmed on real data: `electricity/15T` alone has
/// ~10M `NaN` target points across 212/370 series), matching the reference `NaivePredictor`'s
/// `LastValueImputation`. Leading `NaN` runs fall back to `0.0`, matching gluonts' default. Models
/// can't consume `NaN` (a window's mean/std would themselves become `NaN`), so this imputes the
/// model's *input* only — scoring stays on the untouched raw target via `GiftAccum`'s own
/// `mask_invalid_label` handling.
pub fn impute_forward(series: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(series.len());
    let mut last = 0.0f64;
    for &v in series {
        if v.is_finite() {
            last = v;
        }
        out.push(last);
    }
    out
}

/// Reclamp a genome's `hist` to what `train_len` can actually support before it is ever fit or
/// scored. GIFT-Eval series range from ~20 points (some `m4_yearly` rows) to ~70,000 (15-minute
/// frequencies); without this, a genome tuned/fixed for one regime would fail the length check on
/// another and score as unusable rather than degrading gracefully.
pub fn clamp_to_series(
    g: &crate::cast::harness::FoldGenome,
    train_len: usize,
) -> crate::cast::harness::FoldGenome {
    let mut c = g.clone();
    let max_hist = train_len.saturating_sub(2).max(1);
    c.hist = c.hist.clamp(1, max_hist);
    c
}

/// `dataset key -> (domain, num_variates)` — informational CSV columns only (never used in
/// scoring), transcribed from `notebooks/dataset_properties.json` on the gift-eval GitHub repo
/// (fetched 2026-08-02).
pub fn domain_and_variates(dataset_key: &str) -> (&'static str, usize) {
    match dataset_key {
        "m4_yearly" | "m4_quarterly" | "m4_monthly" | "m4_weekly" | "m4_daily" | "m4_hourly" => {
            ("Econ/Fin", 1)
        }
        "electricity" => ("Energy", 1),
        "ett1" | "ett2" => ("Energy", 7),
        "solar" => ("Energy", 1),
        "hospital" | "covid_deaths" | "us_births" => ("Healthcare", 1),
        "saugeen" | "temperature_rain" | "kdd_cup_2018" => ("Nature", 1),
        "jena_weather" => ("Nature", 21),
        "car_parts" | "restaurant" | "hierarchical_sales" => ("Sales", 1),
        "loop_seattle" | "sz_taxi" | "m_dense" => ("Transport", 1),
        "bitbrains_fast_storage" | "bitbrains_rnd" => ("Web/CloudOps", 2),
        "bizitobs_application" | "bizitobs_service" => ("Web/CloudOps", 2),
        "bizitobs_l2c" => ("Web/CloudOps", 7),
        other => {
            eprintln!(
                "WARNING: no domain/num_variates entry for {other:?}, defaulting to (Unknown, 1)"
            );
            ("Unknown", 1)
        }
    }
}

/// Failure to load a series file.
#[derive(Debug)]
pub enum SeriesError {
    /// The file could not be read at all.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The bytes were readable but are not a well-formed `CFSERIE1` image.
    Format {
        path: Option<PathBuf>,
        detail: String,
    },
}

impl SeriesError {
    fn format(detail: impl Into<String>) -> Self {
        SeriesError::Format {
            path: None,
            detail: detail.into(),
        }
    }

    /// True when the underlying cause is a missing file — the one failure a caller may
    /// legitimately want to treat as "data not exported yet" rather than a bug.
    pub fn is_not_found(&self) -> bool {
        matches!(self, SeriesError::Io { source, .. }
            if source.kind() == std::io::ErrorKind::NotFound)
    }
}

impl fmt::Display for SeriesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SeriesError::Io { path, source } => {
                write!(f, "cannot read {}: {source}", path.display())?;
                if source.kind() == std::io::ErrorKind::NotFound {
                    write!(
                        f,
                        " (regenerate with: python benchmarks/scripts/export_gifteval.py \
                         --task <dataset>/<freq>/<term>, output {})",
                        path.display()
                    )?;
                }
                Ok(())
            }
            SeriesError::Format { path, detail } => match path {
                Some(p) => write!(f, "malformed series file {}: {detail}", p.display()),
                None => write!(f, "malformed series data: {detail}"),
            },
        }
    }
}

impl std::error::Error for SeriesError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SeriesError::Io { source, .. } => Some(source),
            SeriesError::Format { .. } => None,
        }
    }
}

/// Serialise a [`SeriesSet`] back to `CFSERIE1` bytes.
///
/// The real exporter is the Python script; this exists so tests can round-trip the format without
/// needing the 1.5 GB benchmark on disk. It is not a source of benchmark data.
pub fn to_bytes(set: &SeriesSet) -> Vec<u8> {
    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(set.series.len() as u32).to_le_bytes());
    out.extend_from_slice(&(set.prediction_length as u32).to_le_bytes());
    out.extend_from_slice(&(set.windows as u32).to_le_bytes());
    put_str(&mut out, &set.dataset);
    put_str(&mut out, &set.freq);
    for s in &set.series {
        put_str(&mut out, &s.name);
        out.extend_from_slice(&(s.values.len() as u64).to_le_bytes());
        for &v in &s.values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Every read here is checked (`std::io::Read::read_exact`'s own `UnexpectedEof` on truncation),
/// so a truncated or corrupt file produces a `Format` error rather than a panic — same guarantee
/// the earlier byte-slice `Cursor` gave, generalized to any `Read` (a file *or* an in-memory
/// slice via `std::io::Cursor`) so [`SeriesSet::load`] and [`SeriesSet::from_bytes`] share one
/// parser instead of two copies that could drift.
fn read_u32<R: std::io::Read>(r: &mut R) -> Result<u32, SeriesError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|e| SeriesError::format(format!("truncated reading a u32: {e}")))?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: std::io::Read>(r: &mut R) -> Result<u64, SeriesError> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)
        .map_err(|e| SeriesError::format(format!("truncated reading a u64: {e}")))?;
    Ok(u64::from_le_bytes(buf))
}

fn read_string<R: std::io::Read>(r: &mut R) -> Result<String, SeriesError> {
    let n = read_u32(r)? as usize;
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)
        .map_err(|e| SeriesError::format(format!("truncated reading a {n}-byte string: {e}")))?;
    String::from_utf8(buf).map_err(|e| SeriesError::format(format!("string is not UTF-8: {e}")))
}

/// Read exactly `n` little-endian `f64`s, in fixed-size chunks through one reused stack buffer —
/// the whole point of the streaming rewrite. The earlier version read the *entire* series'
/// `n * 8` bytes into one `Vec<u8>` before converting it; for a 396 MB file that meant a
/// same-sized temporary allocation per series on top of the `Vec<f64>` being built. This caps
/// that temporary at 64 KiB regardless of `n`.
fn read_values<R: std::io::Read>(r: &mut R, n: usize) -> Result<Vec<f64>, SeriesError> {
    const CHUNK_VALUES: usize = 8192; // 65536 bytes / 8
    let mut values = Vec::with_capacity(n);
    let mut buf = [0u8; CHUNK_VALUES * 8];
    let mut remaining = n;
    while remaining > 0 {
        let this_chunk = remaining.min(CHUNK_VALUES);
        let byte_len = this_chunk * 8;
        r.read_exact(&mut buf[..byte_len])
            .map_err(|e| SeriesError::format(format!("truncated reading series values: {e}")))?;
        for chunk in buf[..byte_len].chunks_exact(8) {
            values.push(f64::from_le_bytes(chunk.try_into().unwrap()));
        }
        remaining -= this_chunk;
    }
    Ok(values)
}

/// The one `CFSERIE1` parser [`SeriesSet::load`] and [`SeriesSet::from_bytes`] both call —
/// generic over `Read` so it works identically streaming off disk or off an in-memory slice.
fn parse_stream<R: std::io::Read>(r: &mut R) -> Result<SeriesSet, SeriesError> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| SeriesError::format(format!("truncated reading the magic header: {e}")))?;
    if &magic != MAGIC {
        return Err(SeriesError::format(format!(
            "bad magic {magic:?}, expected {MAGIC:?} — is this a .cfseries file?"
        )));
    }
    let version = read_u32(r)?;
    if version != FORMAT_VERSION {
        return Err(SeriesError::format(format!(
            "format version {version}, this build understands {FORMAT_VERSION}"
        )));
    }
    let n_series = read_u32(r)? as usize;
    let prediction_length = read_u32(r)? as usize;
    let windows = read_u32(r)? as usize;
    if prediction_length == 0 {
        return Err(SeriesError::format("prediction_length is 0"));
    }
    if windows == 0 {
        return Err(SeriesError::format("windows is 0"));
    }
    let dataset = read_string(r)?;
    let freq = read_string(r)?;

    let mut series = Vec::with_capacity(n_series.min(1 << 16));
    for i in 0..n_series {
        let name = read_string(r)?;
        let n = read_u64(r)? as usize;
        n.checked_mul(8)
            .ok_or_else(|| SeriesError::format(format!("series {i} length {n} overflows")))?;
        let values = read_values(r, n)?;
        series.push(Series {
            name,
            freq: freq.clone(),
            values,
        });
    }

    // Trailing-bytes check: on a stream we can't ask "how many bytes are left" the way the old
    // byte-slice Cursor could, so instead try to read one more byte and expect EOF.
    let mut probe = [0u8; 1];
    match r.read(&mut probe) {
        Ok(0) => {}
        Ok(_) => return Err(SeriesError::format("trailing bytes after the last series")),
        Err(e) => {
            return Err(SeriesError::format(format!(
                "error checking for trailing bytes: {e}"
            )))
        }
    }

    let set = SeriesSet {
        dataset,
        freq,
        prediction_length,
        windows,
        series,
    };
    set.validate()?;
    Ok(set)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_set() -> SeriesSet {
        SeriesSet {
            dataset: "test/H".into(),
            freq: "H".into(),
            prediction_length: 2,
            windows: 1,
            series: vec![
                Series {
                    name: "a".into(),
                    freq: "H".into(),
                    values: (0..10).map(|i| i as f64).collect(),
                },
                Series {
                    name: "b".into(),
                    freq: "H".into(),
                    values: vec![1.0, f64::NAN, 3.0, 4.0, 5.0, 6.0, 7.0],
                },
            ],
        }
    }

    /// `from_bytes(to_bytes(set))` round-trips exactly — the in-memory path through
    /// [`parse_stream`] (fed by a `std::io::Cursor`), which every real `.cfseries` file also
    /// goes through when [`SeriesSet::load`] reads it off disk.
    #[test]
    fn round_trip_from_bytes() {
        let set = tiny_set();
        let bytes = to_bytes(&set);
        let back = SeriesSet::from_bytes(&bytes).expect("parse");
        assert_eq!(back.dataset, set.dataset);
        assert_eq!(back.freq, set.freq);
        assert_eq!(back.prediction_length, set.prediction_length);
        assert_eq!(back.windows, set.windows);
        assert_eq!(back.series.len(), set.series.len());
        for (a, b) in set.series.iter().zip(&back.series) {
            assert_eq!(a.name, b.name);
            // NaN != NaN, so compare bit patterns rather than `==`
            assert_eq!(
                a.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
        }
    }

    /// [`SeriesSet::load`]'s streaming file path (`BufReader<File>` -> [`parse_stream`]) must
    /// parse identically to the in-memory path — this is the actual rewrite's target, so this
    /// test exercises real disk I/O, not just an in-memory buffer. Written under the crate's own
    /// `target/` dir, not `/tmp` — this machine's `/tmp` is RAM-backed tmpfs.
    #[test]
    fn round_trip_through_load() {
        let set = tiny_set();
        let bytes = to_bytes(&set);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("gift_test_round_trip.cfseries");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &bytes).unwrap();

        let back = SeriesSet::load(&path).expect("load");
        assert_eq!(back.series.len(), set.series.len());
        assert_eq!(back.series[0].values, set.series[0].values);
        assert_eq!(back.prediction_length, set.prediction_length);
        assert_eq!(back.windows, set.windows);

        let _ = std::fs::remove_file(&path);
    }

    /// A series long enough to force [`read_values`]'s chunk loop to run more than one 8192-value
    /// (65536-byte) chunk — the streaming rewrite's actual point of risk (an off-by-one in the
    /// chunk-boundary arithmetic would only show up past the first chunk).
    #[test]
    fn round_trip_spans_multiple_read_chunks() {
        let n = 8192 * 3 + 17; // > 3 chunks, not chunk-aligned
        let set = SeriesSet {
            dataset: "test/H".into(),
            freq: "H".into(),
            prediction_length: 2,
            windows: 1,
            series: vec![Series {
                name: "big".into(),
                freq: "H".into(),
                values: (0..n).map(|i| (i as f64) * 0.5 - 100.0).collect(),
            }],
        };
        let bytes = to_bytes(&set);
        let back = SeriesSet::from_bytes(&bytes).expect("parse");
        assert_eq!(back.series[0].values, set.series[0].values);
    }

    /// A truncated file (cut off mid-series) must produce a `Format` error, not a panic.
    #[test]
    fn truncated_file_is_an_error_not_a_panic() {
        let set = tiny_set();
        let mut bytes = to_bytes(&set);
        bytes.truncate(bytes.len() - 5);
        let result = SeriesSet::from_bytes(&bytes);
        assert!(result.is_err());
    }

    /// Trailing garbage after the last declared series is rejected, not silently ignored.
    #[test]
    fn trailing_bytes_is_an_error() {
        let set = tiny_set();
        let mut bytes = to_bytes(&set);
        bytes.push(0xFF);
        let result = SeriesSet::from_bytes(&bytes);
        assert!(result.is_err());
    }

    /// [`SeriesSet::load`] on a nonexistent path reports `is_not_found`, the one failure mode
    /// callers are documented to special-case ("data not exported yet" vs. a real bug).
    #[test]
    fn missing_file_is_not_found() {
        let err = SeriesSet::load("/nonexistent/path/does_not_exist.cfseries").unwrap_err();
        assert!(err.is_not_found());
    }
}
