//! The **long-term forecasting (LTSF) benchmark protocol**, reproduced from THUML's
//! `Time-Series-Library` data loaders rather than approximated.
//!
//! Every published multivariate number this crate is compared against — PatchTST, iTransformer,
//! DLinear, TimesNet, and the zero-shot foundation models evaluated in the same harness — is an MSE
//! computed under one specific convention. Reproducing that convention is the whole of the
//! comparison's validity, so it is spelled out here and implemented literally:
//!
//! 1. **Splits are positional, not random.** ETT uses calendar months (12 train / 4 val / 4 test),
//!    every other dataset uses a 70 / 10 / 20 row ratio. The val and test ranges are each extended
//!    *backwards* by `seq_len` so the first window of a split has a full lookback
//!    ([`Spec::borders`]).
//! 2. **The scaler is fit on the training rows only** — `StandardScaler().fit(df[0:num_train])` —
//!    and then applied to all three splits ([`Scaler::fit`]).
//! 3. **The metric is computed in scaled units**, not raw units. TSLib's
//!    `exp_long_term_forecasting.py` scores the network's output directly against the scaled   CITATION-EXEMPT: upstream Time-Series-Library, a tree outside `fold`
//!    target; no inverse transform happens before `metric()`. A benchmark that de-normalizes first
//!    reports numbers on a different axis and is not comparable.
//! 4. **Windows are stride-1 and the horizon is scored whole.** `len(data_x) − seq_len − pred_len
//!    + 1` windows, each contributing `pred_len × channels` cells to one flat mean.
//!
//! ETT deliberately stops at 20 months: rows past `12+4+4` months of the 17 420-row file are never
//! read by any published ETT number. That is reproduced, not corrected.

use std::io::BufRead;

/// How a dataset's train/val/test boundaries are computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    /// ETT hourly: 12 / 4 / 4 months at 24 samples per day.
    EttHour,
    /// ETT 15-minute: the same months at 96 samples per day.
    EttMinute,
    /// Everything else: `0.7 / 0.1 / 0.2` of the rows, train-first.
    Ratio,
    /// PeMS: `0.6 / 0.2 / 0.2`, and — unlike every other loader in TSLib — **no backward extension**
    /// of the val/test ranges. `Dataset_PEMS` slices the three splits into independent arrays and
    /// windows each one on its own, so a split's first origin sits a full `seq_len` inside it.
    PemsRatio,
}

/// How a dataset's file is laid out on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// A header row, and a leading `date` column to discard (the ETT files).
    DatedCsv,
    /// Bare comma-separated numbers — every column is a channel (the LSTNet `.txt` mirrors and the
    /// headerless `weather` / `illness` exports).
    Bare,
}

/// One benchmark dataset's fixed protocol: where its file is, how it splits, and its dominant
/// seasonal period in samples.
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    /// The name used in published tables.
    pub name: &'static str,
    /// File name inside the data directory.
    pub file: &'static str,
    /// On-disk layout.
    pub layout: Layout,
    /// Split rule.
    pub split: Split,
    /// Candidate seasonal periods in samples, most plausible first. The bench selects among these
    /// **on the validation split**; the test split never participates in the choice.
    pub periods: &'static [usize],
    /// The horizons published for this dataset (`{96,192,336,720}` everywhere except ILI).
    pub horizons: &'static [usize],
    /// The lookback length published alongside those horizons (96, or 36 for ILI).
    pub seq_len: usize,
}

/// The nine datasets that make up the standard multivariate LTSF suite, plus Solar-Energy.
///
/// `periods` are stated in samples at each file's own frequency: hourly files get 24 (daily) and
/// 168 (weekly); 15-minute files 96 and 672; 10-minute files 144 and 1008. Exchange-rate is daily
/// FX with no established cycle, so its only candidate is `1` — which collapses the seasonal tier
/// onto the horizon tier and lets the model report that there is nothing there.
pub const SUITE: &[Spec] = &[
    Spec {
        name: "ETTh1",
        file: "ETTh1.csv",
        layout: Layout::DatedCsv,
        split: Split::EttHour,
        periods: &[24, 168],
        horizons: &[96, 192, 336, 720],
        seq_len: 96,
    },
    Spec {
        name: "ETTh2",
        file: "ETTh2.csv",
        layout: Layout::DatedCsv,
        split: Split::EttHour,
        periods: &[24, 168],
        horizons: &[96, 192, 336, 720],
        seq_len: 96,
    },
    Spec {
        name: "ETTm1",
        file: "ETTm1.csv",
        layout: Layout::DatedCsv,
        split: Split::EttMinute,
        periods: &[96, 672],
        horizons: &[96, 192, 336, 720],
        seq_len: 96,
    },
    Spec {
        name: "ETTm2",
        file: "ETTm2.csv",
        layout: Layout::DatedCsv,
        split: Split::EttMinute,
        periods: &[96, 672],
        horizons: &[96, 192, 336, 720],
        seq_len: 96,
    },
    Spec {
        name: "Weather",
        file: "weather.csv",
        layout: Layout::Bare,
        split: Split::Ratio,
        periods: &[144, 1008],
        horizons: &[96, 192, 336, 720],
        seq_len: 96,
    },
    Spec {
        name: "Electricity",
        file: "electricity.txt",
        layout: Layout::Bare,
        split: Split::Ratio,
        periods: &[24, 168],
        horizons: &[96, 192, 336, 720],
        seq_len: 96,
    },
    Spec {
        name: "Traffic",
        file: "traffic.txt",
        layout: Layout::Bare,
        split: Split::Ratio,
        periods: &[168, 24],
        horizons: &[96, 192, 336, 720],
        seq_len: 96,
    },
    Spec {
        name: "Solar",
        file: "solar_AL.txt",
        layout: Layout::Bare,
        split: Split::Ratio,
        periods: &[144, 1008],
        horizons: &[96, 192, 336, 720],
        seq_len: 96,
    },
    Spec {
        name: "Exchange",
        file: "exchange_rate.txt",
        layout: Layout::Bare,
        split: Split::Ratio,
        periods: &[1],
        horizons: &[96, 192, 336, 720],
        seq_len: 96,
    },
    Spec {
        name: "ILI",
        file: "illness.csv",
        layout: Layout::Bare,
        split: Split::Ratio,
        periods: &[52, 1],
        horizons: &[24, 36, 48, 60],
        seq_len: 36,
    },
    // PeMS: 5-minute loop-detector flow. Horizons {12,24,36,48} and a 0.6/0.2/0.2 split, per
    // `Dataset_PEMS`. 288 samples is one day, 2016 one week.
    Spec {
        name: "PEMS03",
        file: "PEMS03.txt",
        layout: Layout::Bare,
        split: Split::PemsRatio,
        periods: &[288],
        horizons: &[12, 24, 36, 48],
        seq_len: 96,
    },
    Spec {
        name: "PEMS04",
        file: "PEMS04.txt",
        layout: Layout::Bare,
        split: Split::PemsRatio,
        periods: &[288],
        horizons: &[12, 24, 36, 48],
        seq_len: 96,
    },
    Spec {
        name: "PEMS07",
        file: "PEMS07.txt",
        layout: Layout::Bare,
        split: Split::PemsRatio,
        periods: &[288],
        horizons: &[12, 24, 36, 48],
        seq_len: 96,
    },
    Spec {
        name: "PEMS08",
        file: "PEMS08.txt",
        layout: Layout::Bare,
        split: Split::PemsRatio,
        periods: &[288],
        horizons: &[12, 24, 36, 48],
        seq_len: 96,
    },
];

impl Spec {
    /// The dataset named `name`, if it is in [`SUITE`].
    #[must_use]
    pub fn find(name: &str) -> Option<&'static Spec> {
        SUITE.iter().find(|s| s.name.eq_ignore_ascii_case(name))
    }

    /// The `[(start, end); 3]` row ranges for train, val and test over an `n`-row file.
    ///
    /// Reproduces `border1s` / `border2s` from `data_provider/data_loader.py`: each split's *start*   CITATION-EXEMPT: upstream Time-Series-Library, a tree outside `fold`
    /// is pulled back by `seq_len` for val and test, so window 0 of each has a full lookback
    /// without reading into its own split's targets.
    ///
    /// # Panics
    /// Panics if the file is shorter than the ETT month layout it claims.
    #[must_use]
    pub fn borders(&self, n: usize) -> [(usize, usize); 3] {
        let l = self.seq_len;
        let (tr, va, te) = match self.split {
            // 12 / 4 / 4 months of 30 days. ETT files run longer; the tail is never scored.
            Split::EttHour => (12 * 30 * 24, 4 * 30 * 24, 4 * 30 * 24),
            Split::EttMinute => (12 * 30 * 24 * 4, 4 * 30 * 24 * 4, 4 * 30 * 24 * 4),
            Split::Ratio => {
                let tr = (n as f64 * 0.7) as usize;
                let te = (n as f64 * 0.2) as usize;
                (tr, n - tr - te, te)
            }
            Split::PemsRatio => {
                let tr = (n as f64 * 0.6) as usize;
                let va = (n as f64 * 0.8) as usize - tr;
                (tr, va, n - tr - va)
            }
        };
        assert!(
            tr + va + te <= n,
            "{} needs {} rows, file has {n}",
            self.name,
            tr + va + te
        );
        // PeMS windows each split independently; everything else pulls val/test back by `seq_len`
        // so the first window of a split has a lookback that does not reach into its own targets.
        if self.split == Split::PemsRatio {
            return [(0, tr), (tr, tr + va), (tr + va, n)];
        }
        let end = match self.split {
            Split::Ratio => n,
            _ => tr + va + te,
        };
        [(0, tr), (tr - l, tr + va), (end - te - l, end)]
    }

    /// Load this dataset's channel-major matrix from `dir`.
    ///
    /// # Errors
    /// Propagates any I/O error from reading the file.
    pub fn load(&self, dir: &str) -> std::io::Result<Vec<Vec<f64>>> {
        read_matrix(&format!("{dir}/{}", self.file), self.layout)
    }
}

/// Read a numeric matrix as **channel-major** columns (`out[c][t]`).
///
/// Streams the file line-by-line via [`std::io::BufReader`] instead of reading it whole into one
/// `String` first, so the raw text is never resident beyond one line at a time — peak memory is
/// the returned channel-major matrix plus a bounded read buffer, not `file_bytes + matrix_bytes`
/// held at once. The matrix itself is still fully materialized on return: [`Spec::borders`]'s
/// val/test windows are stride-1 over the *whole* split ([`window_count`]), and
/// [`Scaler::fit`]/[`Scaler::apply`] both need every row addressable, so every real caller needs
/// random access across the whole file — that is a deliberate choice for this reproduction, not a
/// default habit, since the published benchmark protocol is defined in terms of arbitrary-offset
/// windows over the complete series rather than a running statistic.
///
/// # Errors
/// Propagates any I/O error from reading the file.
pub fn read_matrix(path: &str, layout: Layout) -> std::io::Result<Vec<Vec<f64>>> {
    let file = std::fs::File::open(path)?;
    let mut lines = std::io::BufReader::new(file)
        .lines()
        .filter(|l| l.as_ref().map(|s| !s.trim().is_empty()).unwrap_or(true));
    let skip = usize::from(layout == Layout::DatedCsv);
    if layout == Layout::DatedCsv {
        lines.next();
    }
    let mut cols: Vec<Vec<f64>> = Vec::new();
    for line in lines {
        let line = line?;
        for (i, cell) in line.split(',').skip(skip).enumerate() {
            if i == cols.len() {
                cols.push(Vec::new());
            }
            cols[i].push(cell.trim().parse::<f64>().unwrap_or(f64::NAN));
        }
    }
    Ok(cols)
}

/// The per-channel `StandardScaler` TSLib fits on the **training rows only**.
///
/// Its `std` is `np.std` — the population form, `ddof = 0` — and scikit-learn's `StandardScaler`
/// substitutes `1.0` for a zero scale rather than dividing by epsilon. Both are reproduced: a
/// constant channel (Weather ships several, and Solar is exactly zero every night) must map to zero
/// rather than to a large finite number, or its error dominates the flat mean.
#[derive(Clone, Debug)]
pub struct Scaler {
    /// Per-channel training mean.
    pub mean: Vec<f64>,
    /// Per-channel training population standard deviation, with zeros replaced by `1.0`.
    pub scale: Vec<f64>,
}

impl Scaler {
    /// Fit over rows `[0, train_end)` of every channel.
    #[must_use]
    pub fn fit(cols: &[Vec<f64>], train_end: usize) -> Scaler {
        let n = train_end as f64;
        let mut mean = Vec::with_capacity(cols.len());
        let mut scale = Vec::with_capacity(cols.len());
        for c in cols {
            let m = c[..train_end].iter().sum::<f64>() / n;
            let v = c[..train_end]
                .iter()
                .map(|&x| (x - m) * (x - m))
                .sum::<f64>()
                / n;
            let s = v.sqrt();
            mean.push(m);
            // scikit-learn's `_handle_zeros_in_scale`: a zero-variance feature scales by 1.0.
            scale.push(if s > 1e-12 { s } else { 1.0 });
        }
        Scaler { mean, scale }
    }

    /// Apply to the whole matrix, returning a fresh channel-major copy in scaled units — the space
    /// every published MSE on this benchmark is reported in.
    #[must_use]
    pub fn apply(&self, cols: &[Vec<f64>]) -> Vec<Vec<f64>> {
        cols.iter()
            .enumerate()
            .map(|(c, col)| {
                col.iter()
                    .map(|&x| (x - self.mean[c]) / self.scale[c])
                    .collect()
            })
            .collect()
    }
}

/// The number of stride-1 test windows the protocol defines for a split of `len` rows.
///
/// This is `Dataset.__len__` — `len(data_x) − seq_len − pred_len + 1`. Reported beside every result
/// so a row's sample size is visible rather than implied.
#[must_use]
pub fn window_count(len: usize, seq_len: usize, pred_len: usize) -> usize {
    (len + 1).saturating_sub(seq_len + pred_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ETTh1's borders are the numbers every published ETT row is computed over: train
    /// `[0, 8640)`, val `[8544, 11520)`, test `[11424, 14400)` at `seq_len = 96`.
    #[test]
    fn etth_borders_match_tslib() {
        let s = Spec::find("ETTh1").unwrap();
        assert_eq!(s.borders(17420), [(0, 8640), (8544, 11520), (11424, 14400)]);
    }

    /// ETTm1 is the same calendar at four samples per hour.
    #[test]
    fn ettm_borders_match_tslib() {
        let s = Spec::find("ETTm1").unwrap();
        assert_eq!(
            s.borders(69680),
            [(0, 34560), (34464, 46080), (45984, 57600)]
        );
    }

    /// The custom-dataset rule is a 70/10/20 row split with the same backward extension.
    #[test]
    fn ratio_borders_match_tslib() {
        let s = Spec::find("Electricity").unwrap();
        // 26304 rows: train 18412, test 5260, val the remainder (2632)
        assert_eq!(
            s.borders(26304),
            [(0, 18412), (18316, 21044), (20948, 26304)]
        );
    }

    /// ETTh1 at `pred_len = 96` defines 2785 test windows — the sample size behind every published
    /// ETTh1/96 number.
    #[test]
    fn etth1_test_window_count() {
        let s = Spec::find("ETTh1").unwrap();
        let (b1, b2) = s.borders(17420)[2];
        assert_eq!(window_count(b2 - b1, 96, 96), 2785);
    }

    /// PeMS splits 0.6/0.2/0.2 and does NOT pull val/test back by `seq_len` — each split is windowed
    /// on its own, which is `Dataset_PEMS`'s behaviour and differs from every other TSLib loader.
    #[test]
    fn pems_borders_are_independent_splits() {
        let s = Spec::find("PEMS08").unwrap();
        // 17856 rows: train [0,10713), val [10713,14284), test [14284,17856)
        assert_eq!(
            s.borders(17856),
            [(0, 10713), (10713, 14284), (14284, 17856)]
        );
    }

    /// A zero-variance channel scales to exactly zero, not to a large finite number.
    #[test]
    fn constant_channel_scales_to_zero() {
        let cols = vec![vec![7.0; 100], vec![0.0, 1.0].repeat(50)];
        let sc = Scaler::fit(&cols, 100);
        assert_eq!(sc.scale[0], 1.0);
        assert!(sc.apply(&cols)[0].iter().all(|&x| x == 0.0));
    }
}
