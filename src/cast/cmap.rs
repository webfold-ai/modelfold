//! `cast::cmap` — the **C-MAPSS feature factory** that the 9 `cmapss_rul*` examples all re-implement.
//!
//! 14 informative sensors × 4 stats (mean / population-std / linear-regression slope / last-value)
//! over a W-cycle window = 56 features. The factory lives here once; the 9 RUL experiments stay
//! (research, not glue) and thin to `cast::cmap::featurize_window(rest)`.
//!
//! Field conventions: the NASA C-MAPSS documentation's informative subset is sensors
//! `2,3,4,7,8,9,11,12,13,14,15,17,20,21` (1-indexed); the constant 7 carry no signal in FD001.
//! The piecewise-linear RUL cap is 125 cycles (the field standard Dual-Mixer also uses).

#![allow(missing_docs)]

/// The informative sensors, 0-indexed (the literature's 1-indexed list minus 1).
pub const CMAPSS_INFORMATIVE_SENSORS: &[usize] =
    &[1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20];

/// The standard piecewise-linear RUL cap, in cycles.
pub const CMAPSS_RUL_CAP: f64 = 125.0;

#[derive(Clone, Debug)]
pub struct CmapssFeaturizer {
    pub window: usize,
    pub sensors: Vec<usize>,
    pub rul_cap: f64,
}

impl Default for CmapssFeaturizer {
    fn default() -> Self {
        Self::standard()
    }
}

impl CmapssFeaturizer {
    pub fn standard() -> Self {
        CmapssFeaturizer {
            window: 30,
            sensors: CMAPSS_INFORMATIVE_SENSORS.to_vec(),
            rul_cap: CMAPSS_RUL_CAP,
        }
    }
    pub fn with_window(mut self, w: usize) -> Self {
        self.window = w;
        self
    }
    pub fn with_sensors(mut self, s: Vec<usize>) -> Self {
        self.sensors = s;
        self
    }
    pub fn with_rul_cap(mut self, c: f64) -> Self {
        self.rul_cap = c;
        self
    }
}

/// The 4 closed-form stats over one sensor's window: mean, population std,
/// linear-regression slope (x = step index), last value.
pub fn four_stats(s: &[f64]) -> [f64; 4] {
    let n = s.len();
    if n == 0 {
        return [f64::NAN; 4];
    }
    let nf = n as f64;
    let mean = s.iter().sum::<f64>() / nf;
    let var = s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / nf;
    let std = var.sqrt();
    let (mut sx, mut sxx, mut sxy) = (0.0f64, 0.0f64, 0.0f64);
    for (i, &y) in s.iter().enumerate() {
        let x = i as f64;
        sx += x;
        sxx += x * x;
        sxy += x * y;
    }
    let denom = nf * sxx - sx * sx;
    let slope = if denom.abs() > 1e-12 {
        (nf * sxy - sx * mean * nf) / denom
    } else {
        0.0
    };
    [mean, std, slope, s[n - 1]]
}

/// One window's 56-feature vector: `four_stats` per chosen sensor, concatenated.
///
/// `window` is a slice of steps; each step is a `Vec<f64>` of one step's sensor reads
/// (length = number of sensor channels in the file). The feature for sensor `s` is the
/// `four_stats` of `window[t][s]` over all steps `t`. Returns an empty `Vec` if the window
/// is shorter than 4 steps (the regression slope is undefined there) or `sensors` is empty.
pub fn featurize_window(window: &[Vec<f64>], sensors: &[usize]) -> Vec<f64> {
    if window.len() < 4 || sensors.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(sensors.len() * 4);
    for &s in sensors {
        let col: Vec<f64> = window
            .iter()
            .filter_map(|step| step.get(s).copied())
            .collect();
        if col.len() != window.len() {
            return Vec::new();
        }
        out.extend_from_slice(&four_stats(&col));
    }
    out
}

/// The piecewise-linear RUL cap: `min(rul, cap)`.
pub fn clip_rul(rul: f64, cap: f64) -> f64 {
    rul.min(cap)
}

/// Build the sliding-window feature matrix over `cols` (n_rows × n_cols), dropping column
/// `col_idx` first (typically the unit-id column at index 0). Windows are `featurizer.window`
/// rows long, contiguous, step 1. Returns one 56-vector per valid window.
pub fn slide_windows(cols: &[Vec<f64>], col_idx: usize, f: &CmapssFeaturizer) -> Vec<Vec<f64>> {
    let n = cols.first().map_or(0, Vec::len);
    if n < f.window || cols.is_empty() {
        return Vec::new();
    }
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|t| {
            cols.iter()
                .enumerate()
                .filter(|(i, _)| *i != col_idx)
                .map(|(_, c)| c[t])
                .collect()
        })
        .collect();
    let mut out = Vec::new();
    for start in 0..=n - f.window {
        let w = &rows[start..start + f.window];
        let feats = featurize_window(w, &f.sensors);
        if !feats.is_empty() {
            out.push(feats);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_stats_is_closed_form() {
        let [mean, std, slope, last] = four_stats(&[1.0, 2.0, 3.0, 4.0]);
        assert!((mean - 2.5).abs() < 1e-12);
        assert!((std - 1.118_033_988_749_9).abs() < 1e-9);
        assert!((slope - 1.0).abs() < 1e-9);
        assert!((last - 4.0).abs() < 1e-12);
    }

    #[test]
    fn featurize_window_56_features() {
        let window = vec![vec![1.0; 24]; 30];
        let feats = featurize_window(&window, &CMAPSS_INFORMATIVE_SENSORS);
        assert_eq!(feats.len(), 56);
        assert!((feats[0] - 1.0).abs() < 1e-12);
        assert!((feats[3] - 1.0).abs() < 1e-12); // last-value of sensor 1
    }

    #[test]
    fn featurize_window_rejects_short_and_empty() {
        assert!(featurize_window(&vec![vec![1.0; 24]; 3], &CMAPSS_INFORMATIVE_SENSORS).is_empty());
        assert!(featurize_window(&vec![vec![1.0; 24]; 30], &[]).is_empty());
    }

    #[test]
    fn clip_rul_is_min() {
        assert!((clip_rul(150.0, 125.0) - 125.0).abs() < 1e-12);
        assert!((clip_rul(80.0, 125.0) - 80.0).abs() < 1e-12);
    }

    #[test]
    fn slide_windows_count_and_shape() {
        let cols = vec![vec![1.0; 10]; 24];
        let f = CmapssFeaturizer::standard().with_window(5);
        let wins = slide_windows(&cols, 0, &f);
        assert_eq!(wins.len(), 6);
        assert!(wins.iter().all(|w| w.len() == 56));
    }

    #[test]
    fn standard_featurizer_defaults() {
        let f = CmapssFeaturizer::standard();
        assert_eq!(f.window, 30);
        assert_eq!(f.sensors.len(), 14);
        assert!((f.rul_cap - 125.0).abs() < 1e-12);
        assert_eq!(f.sensors[0], 1);
    }
}
