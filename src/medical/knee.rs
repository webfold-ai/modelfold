//! `knee` — the RSNA knee lift (routed regional moments) and the AUC **ruler**.
//!
//! WHY THIS EXISTS. Two separate defects were located on 2026-08-15, both of which make every
//! number the knee pipeline has ever printed unreadable:
//!
//! 1. **The ruler.** The competition's test labels are *image-derived*: "independently labeled by
//!    two subspecialty-trained MSK radiologists, with disagreements adjudicated by a third"
//!    (host, Kaggle discussion 733826). Our CV labels are *report-derived*. A 240-decision audit
//!    over 20 of the 58 gold studies measured the disagreement exactly — TP 68, FP 25, FN 17,
//!    TN 130 — and label noise **attenuates AUC by a closed-form factor** ([`kappa_from_confusion`]).
//!    Measuring on report labels and comparing to a leaderboard scored on expert labels is a
//!    category error: our harness's ceiling is ≈0.81, not ≈0.95. Every band in
//!    `RSNA-KNEE-PLAN.md` §4 is quoted on the expert scale and must be pushed through
//!    [`to_report_scale`] before it can mark IN-BAND / BELOW-BAND on anything we measure.
//!
//! 2. **The lift.** The incumbent lift collapses each slice to ONE symbol from a 256-word
//!    codebook (`rsna_full_pipeline.rs:104`), and a whole knee to 64 floats. But every label in
//!    this competition is **severity-thresholded on bulk morphology** — "a *moderate or large*
//!    amount of fluid distending the joint", "a *moderate or large* fluid collection" (Baker's),
//!    "roughly *1 cm or greater*" of ">50 percent" cartilage loss, and "ambiguous or borderline
//!    findings ('on the fence') were graded as negative" (host, discussion 733343). A
//!    nearest-centroid `assign()` discards magnitude, which is the exact quantity the ground
//!    truth is cut on. The measured consequence: our macro 0.6082 sits +0.010 over a
//!    gradient-boosted model fed **DICOM headers with the pixels deleted** (0.5981 scanner-grouped,
//!    discussion 733517) — i.e. inside the reservoir, which `REG-4` says is drag.
//!
//! WHAT THIS IS. The lift is [`Moments`] — a commutative monoid over voxel intensity —
//! accumulated into a [`Dense`] table whose **address is the route**
//! (`contrast × plane × z-bucket × region`). That is `apeiron`'s Count face at the identity
//! address function: no probe, no coordinate column, `fuse` is elementwise and order-free, so the
//! whole "training pass" is shard-mergeable and reproducible bit-for-bit regardless of the order
//! slices are visited in. No gradient anywhere (`SEED-2`); the lift is a fixed type choice, not a
//! trained layer (`FACE-2`); no pretrained encoder (`AP-1`/`AP-5`, settled — and independently
//! nulled by a competitor who measured DINOv2-S → DINOv2-B at +0.0011 against a 0.0020 noise
//! floor, discussion 735154).
//!
//! THE BASELINE THIS MUST BEAT (`REG-4`). [`series_composition_features`] is the reservoir: the
//! four columns already in `train_series.csv`, no DICOM read at all. Public reference points on
//! report-derived targets: series-composition 0.5954 (random folds), full DICOM headers 0.6516
//! (random) / 0.5981 (scanner-grouped). A lift that does not clear those is drag, and saying so
//! is the result.
//!
//! Verify: `cargo test -p modelfold medical::knee`

use apeiron::map::hashtrinity::{Dense, Monoid};

// ── The ruler ─────────────────────────────────────────────────────────────────────────────────

/// Report-vs-expert agreement audited over 240 decisions on 20 of the 58 gold studies
/// (Kaggle discussion 733826): true-positive, false-positive, false-negative, true-negative,
/// where "true" is the expert image-derived label and "predicted" is the report-derived one.
pub const GOLD_AUDIT: (u32, u32, u32, u32) = (68, 25, 17, 130);

/// The attenuation factor implied by [`GOLD_AUDIT`] under the non-differential-noise model —
/// the **floor**, because report noise concentrates on the mild/borderline cases where a model
/// also errs, and aligned errors attenuate less than independent ones.
pub const KAPPA_FLOOR: f64 = 0.6155;

/// The attenuation factor implied by the two public anchor points: a DINOv2-S 2.5D model scoring
/// 0.7931 out-of-fold on report-derived targets (discussion 735154) alongside DINOv3 notebooks
/// landing 0.912–0.916 on the expert-labelled public leaderboard. Prefer this for conversion and
/// treat [`KAPPA_FLOOR`] as the pessimistic bound.
pub const KAPPA_EMPIRICAL: f64 = 0.70;

/// The AUC attenuation factor for a noisy label set, in closed form.
///
/// With `π` the prevalence of the *true* positive class, `η₊ = P(Ỹ=0 | Y=1)` and
/// `η₋ = P(Ỹ=1 | Y=0)` the two flip rates, and
/// `a=(1−η₊)π, b=η₋(1−π), c=η₊π, d=(1−η₋)(1−π)`, the observed AUC against `Ỹ` satisfies
///
/// ```text
/// AUC_obs − ½ = κ · (AUC_true − ½),    κ = (ad − bc) / ((a+b)(c+d))
/// ```
///
/// The derivation is four Mann–Whitney terms: mixing each observed class as a two-component
/// mixture of the true classes gives `AUC_obs = [ac·½ + ad·A + bc·(1−A) + bd·½] / (P₁P₀)`, and
/// every term without an `A` cancels against `½·(a+b)(c+d)`.
///
/// This assumes the noise is **non-differential** — independent of the model's score given the
/// true label. Report noise is not: it is concentrated on the borderline cases a model also gets
/// wrong. So this returns a lower bound on κ, i.e. an upper bound on the implied true AUC.
///
/// Arguments are counts from the audit confusion matrix `(tp, fp, fn_, tn)` where "predicted" is
/// the noisy label set and "actual" is the reference. Returns `None` if a margin is empty.
#[must_use]
pub fn kappa_from_confusion(tp: u32, fp: u32, fn_: u32, tn: u32) -> Option<f64> {
    let (tp, fp, fn_, tn) = (f64::from(tp), f64::from(fp), f64::from(fn_), f64::from(tn));
    let total = tp + fp + fn_ + tn;
    if total == 0.0 {
        return None;
    }
    // a,b,c,d are the four joint cells (noisy × true) as fractions of the whole.
    let (a, b, c, d) = (tp / total, fp / total, fn_ / total, tn / total);
    let denom = (a + b) * (c + d);
    if denom == 0.0 {
        return None;
    }
    Some((a * d - b * c) / denom)
}

/// Convert an AUC measured against **report-derived** labels onto the expert (leaderboard) scale.
///
/// This is the inverse of the attenuation, so it *amplifies* the distance from 0.5 and therefore
/// also amplifies the measurement's error bars. Report it as an estimate with the κ it used,
/// never as a measured number (`VERF-6`).
#[must_use]
pub fn to_expert_scale(auc_report: f64, kappa: f64) -> f64 {
    if kappa <= 0.0 {
        return f64::NAN;
    }
    0.5 + (auc_report - 0.5) / kappa
}

/// Convert an AUC stated on the expert scale (a leaderboard score, or a pre-registered band from
/// `RSNA-KNEE-PLAN.md` §4) down onto the report-derived scale our CV actually measures on.
///
/// **This is the one every band table needs.** Without it a band quoted as 0.80–0.90 marks
/// BELOW-BAND forever, because the harness cannot reach 0.80 on report labels no matter how good
/// the model is.
#[must_use]
pub fn to_report_scale(auc_expert: f64, kappa: f64) -> f64 {
    0.5 + (auc_expert - 0.5) * kappa
}

/// Mann–Whitney AUC. Ties are handled by mid-rank, which matters here: a ridge over a
/// low-capacity lift produces genuine ties, and integer ranking silently biases them.
///
/// Returns `NaN` when either class is empty — a label with no positives in a fold is a
/// measurement that does not exist, not a 0.5.
#[must_use]
pub fn auc(scores: &[f64], labels: &[u8]) -> f64 {
    debug_assert_eq!(scores.len(), labels.len());
    let pos = labels.iter().filter(|&&l| l == 1).count() as f64;
    let neg = labels.len() as f64 - pos;
    if pos == 0.0 || neg == 0.0 {
        return f64::NAN;
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    // Mid-rank the tied runs, then sum the positive ranks.
    let mut sum = 0.0f64;
    let mut i = 0usize;
    while i < order.len() {
        let mut j = i + 1;
        while j < order.len() && scores[order[j]].total_cmp(&scores[order[i]]).is_eq() {
            j += 1;
        }
        // ranks i+1 ..= j, mean = (i+1 + j) / 2
        let mid = (i as f64 + 1.0 + j as f64) / 2.0;
        for &k in &order[i..j] {
            if labels[k] == 1 {
                sum += mid;
            }
        }
        i = j;
    }
    (sum - pos * (pos + 1.0) / 2.0) / (pos * neg)
}

/// Rank-normalise scores in place to `[0, 1)` (mid-rank / n).
///
/// WHY. Pooling raw scores from per-fold ridge heads into one AUC — what
/// `rsna_full_pipeline.rs:508` does — mixes score scales: each fold has its own z-score
/// statistics, its own intercept, its own ridge solution. The pooled ranking is then partly a
/// ranking of *which fold a study was in*, which biases the AUC toward 0.5. Rank-normalising
/// within each fold before pooling removes the scale, keeps the within-fold ordering, and makes
/// the pooled statistic mean what it looks like it means.
pub fn rank_normalise(scores: &mut [f64]) {
    let n = scores.len();
    if n == 0 {
        return;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let mut out = vec![0.0f64; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && scores[order[j]].total_cmp(&scores[order[i]]).is_eq() {
            j += 1;
        }
        let mid = (i as f64 + j as f64 - 1.0) / 2.0;
        for &k in &order[i..j] {
            out[k] = mid / n as f64;
        }
        i = j;
    }
    scores.copy_from_slice(&out);
}

/// One label's cross-validated AUC, reported three ways because the three disagree and the
/// disagreement is itself information.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CvAuc {
    /// Mean of the per-fold AUCs, over folds where the label had both classes. This is the
    /// estimator to quote: it never mixes score scales across folds.
    pub per_fold_mean: f64,
    /// AUC over raw scores pooled across every fold — the incumbent estimator, kept so the
    /// regression against previously reported numbers is visible rather than silent.
    pub pooled_raw: f64,
    /// AUC over scores rank-normalised **within** each fold and then pooled. Uses all studies at
    /// once (so it is not thinned by small folds) without inheriting per-fold score scales.
    pub pooled_rank: f64,
    /// Folds that contributed (had at least one positive and one negative).
    pub folds_used: usize,
    /// Total scored studies across contributing folds.
    pub n: usize,
}

/// Score one label across folds. `folds` is one `(scores, labels)` pair per fold.
///
/// This is the whole ruler fix: it computes all three estimators from the same inputs, so a
/// change in the reported number can always be attributed to the estimator or to the model, never
/// to both at once.
#[must_use]
pub fn cv_auc(folds: &[(Vec<f64>, Vec<u8>)]) -> CvAuc {
    let mut per_fold: Vec<f64> = Vec::new();
    let mut pooled_s: Vec<f64> = Vec::new();
    let mut pooled_r: Vec<f64> = Vec::new();
    let mut pooled_l: Vec<u8> = Vec::new();
    for (s, l) in folds {
        let a = auc(s, l);
        if !a.is_nan() {
            per_fold.push(a);
        }
        let mut r = s.clone();
        rank_normalise(&mut r);
        pooled_s.extend_from_slice(s);
        pooled_r.extend_from_slice(&r);
        pooled_l.extend_from_slice(l);
    }
    let folds_used = per_fold.len();
    CvAuc {
        per_fold_mean: if folds_used == 0 {
            f64::NAN
        } else {
            per_fold.iter().sum::<f64>() / folds_used as f64
        },
        pooled_raw: auc(&pooled_s, &pooled_l),
        pooled_rank: auc(&pooled_r, &pooled_l),
        folds_used,
        n: pooled_l.len(),
    }
}

// ── The lift: routed regional moments ─────────────────────────────────────────────────────────

/// Intensity thresholds (on the windowed 0–255 slice) at which a voxel counts as "bright".
///
/// These are the "moderate or large amount of fluid" detector. On a fluid-sensitive fat-suppressed
/// sequence, effusion / Baker's / marrow oedema are all *bright*, and the label is a statement
/// about **how much** bright there is in a **named place** — which is exactly a thresholded count
/// per route. Fixed constants, not fitted: `FACE-2` requires the lift be a type choice.
pub const BRIGHT: [u8; 3] = [160, 200, 240];

/// Per-route feature count emitted by [`Moments::features`].
pub const FEATS_PER_ROUTE: usize = 10;

/// A commutative monoid over voxel intensity: the raw power sums, the extremes, and the
/// bright-voxel counts.
///
/// Every field is additive (or a min/max), so `combine` is commutative and associative up to
/// float rounding, and `Dense::fuse` — which is elementwise and never re-brackets a single cell's
/// history — is order-free and bit-reproducible. That is what makes the accumulate shardable
/// across threads and studies with no merge protocol.
///
/// Deliberately **not** a [`apeiron::map::hashtrinity::Group`]: `lo`/`hi` are min/max, which have no
/// inverse, so an exact `unfuse` is not available and claiming it would be a lie. Drop the
/// extremes if you need reversibility.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moments {
    /// Voxel count.
    pub n: f64,
    /// Σx, Σx², Σx³, Σx⁴ — the first four raw power sums.
    pub s: [f64; 4],
    /// Minimum intensity seen (`+inf` when empty).
    pub lo: f64,
    /// Maximum intensity seen (`−inf` when empty).
    pub hi: f64,
    /// Counts of voxels at or above each threshold in [`BRIGHT`].
    pub bright: [f64; BRIGHT.len()],
}

impl Default for Moments {
    fn default() -> Self {
        Self::identity()
    }
}

impl Monoid for Moments {
    #[inline]
    fn identity() -> Self {
        Moments {
            n: 0.0,
            s: [0.0; 4],
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
            bright: [0.0; BRIGHT.len()],
        }
    }

    #[inline]
    fn combine(self, other: Self) -> Self {
        let mut s = [0.0f64; 4];
        for k in 0..4 {
            s[k] = self.s[k] + other.s[k];
        }
        let mut bright = [0.0f64; BRIGHT.len()];
        for k in 0..BRIGHT.len() {
            bright[k] = self.bright[k] + other.bright[k];
        }
        Moments {
            n: self.n + other.n,
            s,
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
            bright,
        }
    }
}

impl Moments {
    /// Fold one voxel in. O(1), branch-light, no allocation — this is the inner loop over
    /// every pixel of every kept slice.
    #[inline]
    pub fn add(&mut self, x: u8) {
        let v = f64::from(x);
        let v2 = v * v;
        self.n += 1.0;
        self.s[0] += v;
        self.s[1] += v2;
        self.s[2] += v2 * v;
        self.s[3] += v2 * v2;
        if v < self.lo {
            self.lo = v;
        }
        if v > self.hi {
            self.hi = v;
        }
        for k in 0..BRIGHT.len() {
            if x >= BRIGHT[k] {
                self.bright[k] += 1.0;
            }
        }
    }

    /// Mean intensity (0 when empty).
    #[must_use]
    pub fn mean(&self) -> f64 {
        if self.n == 0.0 {
            0.0
        } else {
            self.s[0] / self.n
        }
    }

    /// Population variance (0 when empty), clamped at 0 against float cancellation.
    #[must_use]
    pub fn variance(&self) -> f64 {
        if self.n == 0.0 {
            return 0.0;
        }
        let m = self.mean();
        (self.s[1] / self.n - m * m).max(0.0)
    }

    /// Standardised third moment. 0 when the variance is degenerate.
    #[must_use]
    pub fn skewness(&self) -> f64 {
        let var = self.variance();
        if self.n == 0.0 || var <= 1e-12 {
            return 0.0;
        }
        let m = self.mean();
        let m3 = self.s[2] / self.n - 3.0 * m * self.s[1] / self.n + 2.0 * m * m * m;
        m3 / var.powf(1.5)
    }

    /// Standardised fourth moment (not excess). 0 when the variance is degenerate.
    #[must_use]
    pub fn kurtosis(&self) -> f64 {
        let var = self.variance();
        if self.n == 0.0 || var <= 1e-12 {
            return 0.0;
        }
        let m = self.mean();
        let m4 = self.s[3] / self.n - 4.0 * m * self.s[2] / self.n
            + 6.0 * m * m * self.s[1] / self.n
            - 3.0 * m * m * m * m;
        m4 / (var * var)
    }

    /// The [`FEATS_PER_ROUTE`] numbers this route contributes to the design matrix.
    ///
    /// Intensities are scaled to `[0,1]` and the bright counts are emitted as **fractions** of the
    /// route's voxels, so a route's features do not depend on how many slices happened to land in
    /// it — the study-level rep is then comparable across studies with different slice counts,
    /// which is the whole reason the route is the address and the count is a feature.
    #[must_use]
    pub fn features(&self) -> [f64; FEATS_PER_ROUTE] {
        if self.n == 0.0 {
            return [0.0; FEATS_PER_ROUTE];
        }
        let inv = 1.0 / self.n;
        [
            (self.n).ln_1p(), // occupancy, compressed
            self.mean() / 255.0,
            self.variance().sqrt() / 255.0,
            self.skewness(),
            self.kurtosis(),
            self.lo / 255.0,
            self.hi / 255.0,
            self.bright[0] * inv,
            self.bright[1] * inv,
            self.bright[2] * inv,
        ]
    }
}

/// The route space: `contrast × plane × z-bucket × region`.
///
/// WHY THESE AXES. Each one is a documented property of the target, not a hyperparameter search:
///
/// * **contrast** = `Fluid_Sensitive × Fat_Suppression`, the two flags shipped in
///   `train_series.csv`. The host's own overview says fluid-sensitive sequences "make edema,
///   effusion, and tears appear bright and are central to detecting most abnormalities". Averaging
///   a T1 into the same bucket as a STIR destroys that channel, so it gets its own address.
/// * **plane** — "different structures are best seen in different planes"; the cruciates and
///   menisci on sagittal/coronal, patellofemoral cartilage on axial.
/// * **z-bucket** — position along the stack. On sagittal this *is* the medial↔lateral axis, which
///   is what separates Medial from Lateral OA and medial from lateral meniscus.
/// * **region** — a `grid × grid` split of the slice plus a whole-slice cell. Baker's cyst is
///   posterior, effusion suprapatellar/anterior, the ACL central (intercondylar notch), PF OA
///   anterior. The labels are cut on *where the bright thing is*, so location has to survive
///   into the feature vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Routes {
    /// Spatial grid per slice (`grid × grid` cells, plus one whole-slice cell).
    pub grid: usize,
    /// Buckets along the slice stack.
    pub zbuckets: usize,
}

impl Default for Routes {
    /// The compact profile: 3×3 grid + whole, 3 z-buckets ⇒ 360 routes, 3,600 features.
    fn default() -> Self {
        Routes {
            grid: 3,
            zbuckets: 3,
        }
    }
}

impl Routes {
    /// The trimmed profile: 3×3 grid + whole, no z split ⇒ 120 routes, 1,200 features. Use this
    /// as the cheap arm when pricing whether the z axis pays (`REG-3`: raise capacity only where
    /// the cone says there is signal).
    #[must_use]
    pub fn flat() -> Self {
        Routes {
            grid: 3,
            zbuckets: 1,
        }
    }

    /// Regions per (contrast, plane, z) cell: the grid plus the whole-slice cell.
    #[must_use]
    pub fn regions(&self) -> usize {
        self.grid * self.grid + 1
    }

    /// Total addressable routes — the size of the [`Dense`] key space.
    #[must_use]
    pub fn len(&self) -> usize {
        4 * 3 * self.zbuckets * self.regions()
    }

    /// Whether the route space is empty (never, for a valid profile; present for clippy).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Feature-vector width: one [`FEATS_PER_ROUTE`] block per route.
    #[must_use]
    pub fn width(&self) -> usize {
        self.len() * FEATS_PER_ROUTE
    }

    /// The address of one route. `fluid` and `fatsup` are the `train_series.csv` flags, `plane`
    /// is 0=sagittal 1=coronal 2=axial, `z` indexes the stack bucket, `region` indexes
    /// `0..grid*grid` for the spatial cells and `grid*grid` for the whole slice.
    ///
    /// # Panics
    /// If any index is outside its axis — an out-of-range route is a wiring bug, and a silent
    /// clamp would fold two anatomies into one address.
    #[must_use]
    pub fn id(&self, fluid: bool, fatsup: bool, plane: usize, z: usize, region: usize) -> usize {
        assert!(plane < 3, "plane {plane} out of range");
        assert!(z < self.zbuckets, "z-bucket {z} out of range");
        assert!(region < self.regions(), "region {region} out of range");
        let contrast = usize::from(fluid) * 2 + usize::from(fatsup);
        ((contrast * 3 + plane) * self.zbuckets + z) * self.regions() + region
    }
}

/// Accumulate one slice into a study's route table.
///
/// `px` is the windowed 8-bit slice, row-major, `hw × hw`. `z` is the slice's bucket along the
/// stack. Each pixel is folded as a **single-voxel monoid** into two addresses — its spatial cell
/// and the whole-slice cell — so the coarse and fine views are both addressable and the ridge
/// picks. `Dense::add` *is* the monoid merge, so what gets added is the delta: no read-modify-write
/// and therefore no double counting.
///
/// O(hw²), no allocation, no branch on the accumulator — which is why the whole corpus is one
/// streaming pass (`Collapse.lean` `streaming_law`: certify the seed once, read each contact at
/// its coordinate, never re-scan).
///
/// Cell boundaries are an integer split, so an `hw` not divisible by `grid` still partitions the
/// slice exactly once with no gap and no overlap.
pub fn fold_slice(
    table: &mut Dense<Moments>,
    routes: &Routes,
    px: &[u8],
    hw: usize,
    fluid: bool,
    fatsup: bool,
    plane: usize,
    z: usize,
) {
    debug_assert_eq!(px.len(), hw * hw);
    let g = routes.grid;
    let whole = routes.id(fluid, fatsup, plane, z, g * g);
    for y in 0..hw {
        let gy = (y * g) / hw;
        let row = y * hw;
        for x in 0..hw {
            let gx = (x * g) / hw;
            let mut one = Moments::identity();
            one.add(px[row + x]);
            table.add(routes.id(fluid, fatsup, plane, z, gy * g + gx), one);
            table.add(whole, one);
        }
    }
}

/// Flatten a study's route table into its design-matrix row (`routes.width()` features).
#[must_use]
pub fn study_features(table: &Dense<Moments>, routes: &Routes) -> Vec<f64> {
    let mut out = Vec::with_capacity(routes.width());
    for cell in table.as_slice() {
        out.extend_from_slice(&cell.features());
    }
    debug_assert_eq!(out.len(), routes.width());
    out
}

// ── The reservoir baseline (REG-4) ────────────────────────────────────────────────────────────

/// One series' four `train_series.csv` columns — everything the reservoir baseline is allowed to
/// see. No DICOM is opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeriesMeta {
    /// `Fluid_Sensitive`.
    pub fluid: bool,
    /// `Fat_Suppression`.
    pub fatsup: bool,
    /// 0 = sagittal, 1 = coronal, 2 = axial.
    pub plane: usize,
    /// Slice count in the series.
    pub slices: usize,
}

/// Feature width of [`series_composition_features`].
pub const RESERVOIR_WIDTH: usize = 4 * 3 * 2 + 2;

/// The `REG-4` reservoir: the study's **series composition**, from `train_series.csv` alone.
///
/// One count and one slice-total per `contrast × plane` cell, plus the study's series and slice
/// totals. Published reference on report-derived targets: 0.5954 macro under random folds
/// (discussion 733517) — meaning the protocol signature of a scanner already carries most of what
/// a weak model extracts. Any pixel-reading lift must clear this on the same split, or it is drag
/// and that is the finding.
#[must_use]
pub fn series_composition_features(series: &[SeriesMeta]) -> Vec<f64> {
    let mut out = vec![0.0f64; RESERVOIR_WIDTH];
    for s in series {
        assert!(s.plane < 3, "plane {} out of range", s.plane);
        let contrast = usize::from(s.fluid) * 2 + usize::from(s.fatsup);
        let cell = (contrast * 3 + s.plane) * 2;
        out[cell] += 1.0;
        out[cell + 1] += s.slices as f64;
    }
    out[RESERVOIR_WIDTH - 2] = (series.len() as f64).ln_1p();
    out[RESERVOIR_WIDTH - 1] = (series.iter().map(|s| s.slices).sum::<usize>() as f64).ln_1p();
    out
}

// ── The decode cache ──────────────────────────────────────────────────────────────────────────

/// Magic + version of the slice cache. Bump the digit on any layout change; a stale cache read as
/// a fresh one is the silent-wrong-number failure this header exists to make impossible.
pub const CACHE_MAGIC: &[u8; 9] = b"KNEEFOLD2";

/// The previous layout, which [`CacheView`] still reads.
///
/// WHY BACK-COMPAT AND NOT A REBUILD. `KNEEFOLD1` is not an unknown format: it is exactly this
/// format with `n_labels = 12` and the vocabulary fixed to [`LabelVocab::rsna`], because that was
/// the only corpus that existed when it was written. Refusing it would force an 11.0 GB re-decode
/// of the 224×224 RSNA cache to recover information the reader already knows statically. Writers
/// only ever emit [`CACHE_MAGIC`]; this is a read-side accommodation with a fixed interpretation,
/// not a second live format.
pub const CACHE_MAGIC_V1: &[u8; 9] = b"KNEEFOLD1";

/// The label vocabulary a cache was built with — one name per label column, in column order.
///
/// WHY THE FORMAT CARRIES THIS. `KNEEFOLD1` hard-coded RSNA's twelve labels as `[i8; 12]`, which
/// silently assumed every corpus has the same targets. MRNet has three (ACL / meniscus /
/// abnormal), OAI ships MOAKS grades, the X-ray sets ship Kellgren-Lawrence. Hard-coding twelve
/// means every external corpus needs its own cache format — and then the fold, the routing, the
/// cone and the ridge all fork per dataset, which is exactly the N-pipelines outcome the single
/// cache exists to prevent. One cache, one fold, the label set travelling WITH the data.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LabelVocab(pub Vec<String>);

impl LabelVocab {
    /// The twelve RSNA knee targets, in competition column order.
    #[must_use]
    pub fn rsna() -> Self {
        LabelVocab(
            [
                "ACL",
                "MCL",
                "Medial Meniscus",
                "Lateral Meniscus",
                "Medial OA",
                "Lateral OA",
                "PF OA",
                "Effusion",
                "Synovitis",
                "Baker's",
                "Contusion",
                "Fracture",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        )
    }

    /// MRNet's three targets.
    #[must_use]
    pub fn mrnet() -> Self {
        LabelVocab(
            ["Abnormal", "ACL", "Meniscus"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        )
    }

    /// Number of label columns.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the vocabulary is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Column index of `name`, for joining two corpora whose columns differ in order — the
    /// operation basis transfer needs and index arithmetic cannot express.
    #[must_use]
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.0.iter().position(|n| n == name)
    }

    /// Newline-joined, as stored in the cache header.
    #[must_use]
    pub fn encode(&self) -> String {
        self.0.join("\n")
    }

    /// Parse the header form. An empty string is an empty vocabulary, not a one-entry one.
    #[must_use]
    pub fn decode(s: &str) -> Self {
        if s.is_empty() {
            return LabelVocab(Vec::new());
        }
        LabelVocab(s.split('\n').map(str::to_string).collect())
    }
}

/// One slice, already windowed, downsampled and routed. `px` is `hw × hw` row-major u8.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedSlice {
    /// 0 = sagittal, 1 = coronal, 2 = axial.
    pub plane: u8,
    /// `Fluid_Sensitive`.
    pub fluid: bool,
    /// `Fat_Suppression`.
    pub fatsup: bool,
    /// Bucket along the stack, precomputed at cache-build time.
    pub z: u8,
    /// The windowed pixels.
    pub px: Vec<u8>,
}

/// One study: its site (the CV grouping key), its 12 labels, and its kept slices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedStudy {
    /// Site / scanner-fingerprint id — the group for site-grouped CV.
    pub site: u32,
    /// One entry per column of the cache's [`LabelVocab`]; `-1` means masked (uncertain,
    /// not-mentioned, or absent). Width is the vocabulary's, not a hard-coded twelve.
    pub labels: Vec<i8>,
    /// Series composition, retained so the `REG-4` reservoir can be scored on the same rows
    /// without re-reading `train_series.csv`.
    pub series: Vec<SeriesMeta>,
    /// The kept slices.
    pub slices: Vec<CachedSlice>,
}

/// The corpus, decoded exactly once.
///
/// WHY THIS EXISTS. The 2026-08-14 full run spent **4,103.8 s of 5,134.7 s in decode** — 836.5 GB
/// of uncompressed DICOM at 204 MB/s, single-stream, because `rsna_full_pipeline.rs` contains no
/// `rayon`, no `par_iter` and no `thread::scope` anywhere in its decode path. That work is thrown
/// away when the process exits and paid again next run.
///
/// But the model never sees 836 GB. After slice selection and the downsample to `hw`, the entire
/// visual input is `studies × slices × hw²` bytes — at `hw = 32` and ~54 kept slices per study
/// that is well under a gigabyte, which fits in page cache outright. Decode once, memory-map
/// forever, and every subsequent experiment is the fold plus the solve.
///
/// A competitor measured the same thing independently and reported the identical remedy: 55 min
/// of decode was 72% of a fold, and persisting the array removed it permanently (discussion
/// 735154).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SliceCache {
    /// Slice edge length in pixels (slices are square).
    pub hw: usize,
    /// The label columns these studies carry — travels with the data (see [`LabelVocab`]).
    pub vocab: LabelVocab,
    /// The studies.
    pub studies: Vec<CachedStudy>,
}

/// Why a cache blob could not be read. A truncated or mislabelled cache must fail loudly — a
/// partial read that silently yields fewer studies is a wrong number with no error attached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheError {
    /// Missing or wrong `KNEEFOLD` magic / version.
    BadMagic,
    /// The blob ended mid-record.
    Truncated,
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CacheError::BadMagic => write!(f, "not a KNEEFOLD1 slice cache (bad magic/version)"),
            CacheError::Truncated => write!(f, "slice cache truncated mid-record"),
        }
    }
}

impl std::error::Error for CacheError {}

impl SliceCache {
    /// Total kept slices across the corpus — the number that sets the fold's cost.
    #[must_use]
    pub fn slices(&self) -> usize {
        self.studies.iter().map(|s| s.slices.len()).sum()
    }

    /// Bytes the encoded cache will occupy.
    #[must_use]
    pub fn encoded_len(&self) -> usize {
        let per_slice = 4 + self.hw * self.hw;
        let nl = self.vocab.len();
        let voc = self.vocab.encode().len();
        CACHE_MAGIC.len()
            + 2  // hw
            + 2  // label count
            + 4 + voc // vocabulary
            + 4  // study count
            + self
                .studies
                .iter()
                .map(|s| 4 + nl + 4 + s.series.len() * 8 + 4 + s.slices.len() * per_slice)
                .sum::<usize>()
    }

    /// Serialise to the cache blob. Little-endian throughout; the layout is fixed-stride per slice
    /// so a reader can seek to any study without parsing the ones before it.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len());
        out.extend_from_slice(CACHE_MAGIC);
        out.extend_from_slice(&(self.hw as u16).to_le_bytes());
        out.extend_from_slice(&(self.vocab.len() as u16).to_le_bytes());
        let voc = self.vocab.encode();
        out.extend_from_slice(&(voc.len() as u32).to_le_bytes());
        out.extend_from_slice(voc.as_bytes());
        out.extend_from_slice(&(self.studies.len() as u32).to_le_bytes());
        for st in &self.studies {
            out.extend_from_slice(&st.site.to_le_bytes());
            out.extend(st.labels.iter().map(|l| *l as u8));
            out.extend_from_slice(&(st.series.len() as u32).to_le_bytes());
            for m in &st.series {
                out.push(u8::from(m.fluid));
                out.push(u8::from(m.fatsup));
                out.push(m.plane as u8);
                out.push(0); // pad, keeps the series record 8 bytes
                out.extend_from_slice(&(m.slices as u32).to_le_bytes());
            }
            out.extend_from_slice(&(st.slices.len() as u32).to_le_bytes());
            for sl in &st.slices {
                out.push(sl.plane);
                out.push(u8::from(sl.fluid));
                out.push(u8::from(sl.fatsup));
                out.push(sl.z);
                out.extend_from_slice(&sl.px);
            }
        }
        out
    }

    /// Parse a cache blob, or say precisely why not.
    ///
    /// # Errors
    /// [`CacheError::BadMagic`] if the header is not `KNEEFOLD1`; [`CacheError::Truncated`] if any
    /// record runs past the end of the blob.
    pub fn decode(data: &[u8]) -> Result<Self, CacheError> {
        let mut p = 0usize;
        let take = |p: &mut usize, n: usize| -> Result<std::ops::Range<usize>, CacheError> {
            if *p + n > data.len() {
                return Err(CacheError::Truncated);
            }
            let r = *p..*p + n;
            *p += n;
            Ok(r)
        };
        if data.len() < CACHE_MAGIC.len() || &data[..CACHE_MAGIC.len()] != CACHE_MAGIC {
            return Err(CacheError::BadMagic);
        }
        p += CACHE_MAGIC.len();
        let hw = u16::from_le_bytes(data[take(&mut p, 2)?].try_into().unwrap()) as usize;
        let nl = u16::from_le_bytes(data[take(&mut p, 2)?].try_into().unwrap()) as usize;
        let vlen = u32::from_le_bytes(data[take(&mut p, 4)?].try_into().unwrap()) as usize;
        let vocab = LabelVocab::decode(&String::from_utf8_lossy(&data[take(&mut p, vlen)?]));
        let n = u32::from_le_bytes(data[take(&mut p, 4)?].try_into().unwrap()) as usize;
        let mut studies = Vec::with_capacity(n);
        for _ in 0..n {
            let site = u32::from_le_bytes(data[take(&mut p, 4)?].try_into().unwrap());
            let lr = take(&mut p, nl)?;
            let labels: Vec<i8> = data[lr].iter().map(|b| *b as i8).collect();
            let ns = u32::from_le_bytes(data[take(&mut p, 4)?].try_into().unwrap()) as usize;
            let mut series = Vec::with_capacity(ns);
            for _ in 0..ns {
                let r = take(&mut p, 4)?;
                let (fluid, fatsup, plane) = (
                    data[r.start] != 0,
                    data[r.start + 1] != 0,
                    data[r.start + 2] as usize,
                );
                let slices =
                    u32::from_le_bytes(data[take(&mut p, 4)?].try_into().unwrap()) as usize;
                series.push(SeriesMeta {
                    fluid,
                    fatsup,
                    plane,
                    slices,
                });
            }
            let nsl = u32::from_le_bytes(data[take(&mut p, 4)?].try_into().unwrap()) as usize;
            let mut slices = Vec::with_capacity(nsl);
            for _ in 0..nsl {
                let r = take(&mut p, 4)?;
                let (plane, fluid, fatsup, z) = (
                    data[r.start],
                    data[r.start + 1] != 0,
                    data[r.start + 2] != 0,
                    data[r.start + 3],
                );
                let px = data[take(&mut p, hw * hw)?].to_vec();
                slices.push(CachedSlice {
                    plane,
                    fluid,
                    fatsup,
                    z,
                    px,
                });
            }
            studies.push(CachedStudy {
                site,
                labels,
                series,
                slices,
            });
        }
        Ok(SliceCache { hw, vocab, studies })
    }

    /// Fold one study into its route table — the whole per-study "training pass".
    ///
    /// The result is a [`Dense`] over [`Routes`], so two studies' tables are `fuse`-able and a
    /// thread pool can shard the corpus with no merge protocol beyond elementwise addition.
    #[must_use]
    pub fn fold_study(&self, st: &CachedStudy, routes: &Routes) -> Dense<Moments> {
        let mut t = Dense::<Moments>::zeros(routes.len());
        for sl in &st.slices {
            let z = (sl.z as usize).min(routes.zbuckets - 1);
            let plane = (sl.plane as usize).min(2);
            fold_slice(
                &mut t, routes, &sl.px, self.hw, sl.fluid, sl.fatsup, plane, z,
            );
        }
        t
    }

    /// The full design matrix for the routed-moment lift: one row per study, row-major.
    #[must_use]
    pub fn lift_matrix(&self, routes: &Routes) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.studies.len() * routes.width());
        for st in &self.studies {
            out.extend_from_slice(&study_features(&self.fold_study(st, routes), routes));
        }
        out
    }

    /// The `REG-4` reservoir design matrix: series composition only, no pixels touched.
    #[must_use]
    pub fn reservoir_matrix(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.studies.len() * RESERVOIR_WIDTH);
        for st in &self.studies {
            out.extend_from_slice(&series_composition_features(&st.series));
        }
        out
    }
}

// ── The constant-RAM read path ────────────────────────────────────────────────────────────────

/// A **borrowed** view over an encoded cache: study/slice records are located by offset and every
/// pixel block is a `&[u8]` into the backing bytes. Nothing is copied and nothing is owned.
///
/// WHY THIS EXISTS. [`SliceCache::decode`] allocates a `Vec<u8>` per slice — for the full corpus
/// that is ~219k copies, all resident, and it makes the read cost scale with corpus size instead
/// of with the working set. Reading must be **constant RAM**: map the file once, let the kernel
/// page in only what is touched, and index at coordinates
/// (`Substrate/Collapse.streaming_law` — certify the seed once, then read each contact at its
/// coordinate, never re-scan and never materialise).
///
/// Measured on 10.0.63.12 (3,000 chunk files): whole-file reads moved 5,056 MB and 1,187 files/s;
/// mmap plus a strided touch of the same files ran at 32,867 files/s with a **peak RSS delta of
/// 8.1 MiB**. Same data, same disk — the difference is materialising versus not.
///
/// The index is built once by [`CacheView::open`] (a scan of the fixed-stride records, no pixel
/// bytes touched), so a lookup is O(1) thereafter.
#[derive(Clone, Debug)]
pub struct CacheView<'a> {
    bytes: &'a [u8],
    hw: usize,
    n_labels: usize,
    vocab: LabelVocab,
    /// Byte offset of each study's record, in cache order.
    studies: Vec<usize>,
}

/// One study, read in place. `slices` are offsets of each slice record's 4-byte prefix.
#[derive(Clone, Debug)]
pub struct StudyView<'a> {
    bytes: &'a [u8],
    hw: usize,
    #[allow(dead_code)] // part of the record layout; not read by this struct's accessors today
    n_labels: usize,
    /// Site / scanner-fingerprint id — the CV grouping key.
    pub site: u32,
    /// One entry per vocabulary column; `-1` is masked.
    pub labels: Vec<i8>,
    /// Series composition, for the `REG-4` reservoir.
    pub series: Vec<SeriesMeta>,
    slices: Vec<usize>,
}

impl<'a> CacheView<'a> {
    /// Index an encoded cache without copying any pixel data.
    ///
    /// # Errors
    /// [`CacheError::BadMagic`] on a wrong header, [`CacheError::Truncated`] if a record runs past
    /// the end — the same refusals as [`SliceCache::decode`], because a short read that silently
    /// yields fewer studies is a wrong number with no error attached.
    pub fn open(bytes: &'a [u8]) -> Result<Self, CacheError> {
        if bytes.len() < CACHE_MAGIC.len() + 6 {
            return Err(CacheError::BadMagic);
        }
        let v1 = &bytes[..CACHE_MAGIC.len()] == CACHE_MAGIC_V1;
        if !v1 && &bytes[..CACHE_MAGIC.len()] != CACHE_MAGIC {
            return Err(CacheError::BadMagic);
        }
        let mut p = CACHE_MAGIC.len();
        let hw = u16::from_le_bytes(bytes[p..p + 2].try_into().unwrap()) as usize;
        p += 2;
        // v1 carried neither a label count nor a vocabulary: both were the RSNA twelve, always.
        let (n_labels, vocab) = if v1 {
            (LabelVocab::rsna().len(), LabelVocab::rsna())
        } else {
            let nl = u16::from_le_bytes(bytes[p..p + 2].try_into().unwrap()) as usize;
            p += 2;
            let vlen = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            if p + vlen > bytes.len() {
                return Err(CacheError::Truncated);
            }
            let v = LabelVocab::decode(&String::from_utf8_lossy(&bytes[p..p + vlen]));
            p += vlen;
            (nl, v)
        };
        if p + 4 > bytes.len() {
            return Err(CacheError::Truncated);
        }
        let n = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        let per_slice = 4 + hw * hw;
        let mut studies = Vec::with_capacity(n);
        for _ in 0..n {
            studies.push(p);
            // site(4) + labels(n_labels)
            p = p.checked_add(4 + n_labels).ok_or(CacheError::Truncated)?;
            if p + 4 > bytes.len() {
                return Err(CacheError::Truncated);
            }
            let ns = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
            p = p.checked_add(4 + ns * 8).ok_or(CacheError::Truncated)?;
            if p + 4 > bytes.len() {
                return Err(CacheError::Truncated);
            }
            let nsl = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
            p = p
                .checked_add(4 + nsl * per_slice)
                .ok_or(CacheError::Truncated)?;
            if p > bytes.len() {
                return Err(CacheError::Truncated);
            }
        }
        Ok(CacheView {
            bytes,
            hw,
            n_labels,
            vocab,
            studies,
        })
    }

    /// Slice edge length.
    #[must_use]
    pub fn hw(&self) -> usize {
        self.hw
    }

    /// The label columns this cache carries.
    #[must_use]
    pub fn vocab(&self) -> &LabelVocab {
        &self.vocab
    }

    /// Number of studies.
    #[must_use]
    pub fn len(&self) -> usize {
        self.studies.len()
    }

    /// Whether the cache holds no studies.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.studies.is_empty()
    }

    /// Study `i`, read in place. Returns `None` if `i` is out of range.
    #[must_use]
    pub fn study(&self, i: usize) -> Option<StudyView<'a>> {
        let mut p = *self.studies.get(i)?;
        let b = self.bytes;
        let site = u32::from_le_bytes(b[p..p + 4].try_into().ok()?);
        p += 4;
        let labels: Vec<i8> = b
            .get(p..p + self.n_labels)?
            .iter()
            .map(|x| *x as i8)
            .collect();
        p += self.n_labels;
        let ns = u32::from_le_bytes(b[p..p + 4].try_into().ok()?) as usize;
        p += 4;
        let mut series = Vec::with_capacity(ns);
        for _ in 0..ns {
            series.push(SeriesMeta {
                fluid: b[p] != 0,
                fatsup: b[p + 1] != 0,
                plane: b[p + 2] as usize,
                slices: u32::from_le_bytes(b[p + 4..p + 8].try_into().ok()?) as usize,
            });
            p += 8;
        }
        let nsl = u32::from_le_bytes(b[p..p + 4].try_into().ok()?) as usize;
        p += 4;
        let per_slice = 4 + self.hw * self.hw;
        let slices = (0..nsl).map(|k| p + k * per_slice).collect();
        Some(StudyView {
            bytes: b,
            hw: self.hw,
            n_labels: self.n_labels,
            site,
            labels,
            series,
            slices,
        })
    }

    /// Fold study `i` into its route table, touching only that study's pixel pages.
    ///
    /// This is the whole per-study training pass at constant RAM: the pixels are read straight out
    /// of the mapping, never copied into a `Vec`, and the kernel is free to evict the pages the
    /// moment the fold has passed over them.
    #[must_use]
    pub fn fold_study(&self, i: usize, routes: &Routes) -> Dense<Moments> {
        let mut t = Dense::<Moments>::zeros(routes.len());
        let Some(st) = self.study(i) else { return t };
        for k in 0..st.slices.len() {
            let (plane, fluid, fatsup, z, px) = st.slice(k);
            fold_slice(
                &mut t,
                routes,
                px,
                self.hw,
                fluid,
                fatsup,
                (plane as usize).min(2),
                (z as usize).min(routes.zbuckets - 1),
            );
        }
        t
    }
}

impl<'a> StudyView<'a> {
    /// Number of slices.
    #[must_use]
    pub fn slices(&self) -> usize {
        self.slices.len()
    }

    /// Slice `k` as `(plane, fluid, fatsup, z, pixels)` — `pixels` borrows the mapping.
    ///
    /// # Panics
    /// If `k` is out of range; the index came from the same scan that validated the extent.
    #[must_use]
    pub fn slice(&self, k: usize) -> (u8, bool, bool, u8, &'a [u8]) {
        let p = self.slices[k];
        let b = self.bytes;
        (
            b[p],
            b[p + 1] != 0,
            b[p + 2] != 0,
            b[p + 3],
            &b[p + 4..p + 4 + self.hw * self.hw],
        )
    }
}

/// Map an encoded cache file read-only and hand back its bytes for the process lifetime.
///
/// The same loader shape as `crate::arch::nht::load` (`modelfold/src/nht.rs:548`) — `MAP_SHARED`, `PROT_READ`,
/// the mapping intentionally outliving the call so views can borrow `'static`. The kernel pages in
/// only what a fold actually touches, so RSS tracks the working set and not the file.
///
/// # Errors
/// Any `open`/`fstat` failure, or `mmap` returning `MAP_FAILED`.
#[allow(unsafe_code)] // the one cut to the metal; same pattern and justification as crate::arch::nht::load
pub fn map_cache(path: &str) -> std::io::Result<&'static [u8]> {
    use std::os::unix::io::AsRawFd;
    let f = std::fs::File::open(path)?;
    let len = f.metadata()?.len() as usize;
    if len == 0 {
        return Ok(&[]);
    }
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            f.as_raw_fd(),
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error());
    }
    // Intentional process-scope mapping: views borrow it for the run, exactly as `crate::arch::nht::load` does.
    Ok(unsafe { std::slice::from_raw_parts(ptr as *const u8, len) })
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── the ruler ──

    #[test]
    fn kappa_matches_the_audited_confusion_matrix() {
        let (tp, fp, fn_, tn) = GOLD_AUDIT;
        let k = kappa_from_confusion(tp, fp, fn_, tn).expect("non-degenerate audit");
        assert!(
            (k - KAPPA_FLOOR).abs() < 5e-4,
            "kappa from the 733826 audit was {k}, expected ~{KAPPA_FLOOR}"
        );
    }

    #[test]
    fn clean_labels_do_not_attenuate() {
        // No false positives or negatives ⇒ κ = 1 ⇒ the ruler is the identity.
        let k = kappa_from_confusion(30, 0, 0, 70).unwrap();
        assert!((k - 1.0).abs() < 1e-12, "clean labels gave kappa {k}");
        assert!((to_expert_scale(0.83, k) - 0.83).abs() < 1e-12);
    }

    #[test]
    fn the_scales_are_inverse() {
        let k = KAPPA_EMPIRICAL;
        for a in [0.55, 0.6082, 0.7931, 0.946] {
            assert!((to_report_scale(to_expert_scale(a, k), k) - a).abs() < 1e-12);
        }
    }

    #[test]
    fn our_harness_ceiling_is_far_below_the_leaderboard() {
        // The finding this module exists for: a leaderboard-topping model, scored against
        // report-derived labels, cannot print a number near its leaderboard score.
        let ceiling = to_report_scale(0.946, KAPPA_EMPIRICAL);
        assert!(
            (0.80..0.82).contains(&ceiling),
            "expected the report-scale ceiling near 0.81, got {ceiling}"
        );
        // And our 0.6082 is worth appreciably more than it looks.
        let ours = to_expert_scale(0.6082, KAPPA_EMPIRICAL);
        assert!((0.65..0.66).contains(&ours), "0.6082 mapped to {ours}");
    }

    #[test]
    fn auc_is_the_mann_whitney_statistic() {
        // Perfect separation, both orientations, and chance.
        assert!((auc(&[0.1, 0.2, 0.8, 0.9], &[0, 0, 1, 1]) - 1.0).abs() < 1e-12);
        assert!(auc(&[0.9, 0.8, 0.2, 0.1], &[0, 0, 1, 1]).abs() < 1e-12);
        assert!((auc(&[1.0, 1.0, 1.0, 1.0], &[0, 0, 1, 1]) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn auc_mid_ranks_ties() {
        // One positive, two negatives: it beats the first outright and ties the second, so the
        // tie is worth half a pair — (1 + 0.5) / 2 = 0.75. Integer ranking would give 0.5 or 1.0
        // depending on which side of the tie the sort happened to put it, which is the silent bias.
        let a = auc(&[0.0, 1.0, 1.0], &[0, 1, 0]);
        assert!((a - 0.75).abs() < 1e-12, "tie handling gave {a}");
        // A tie against every negative is exactly chance, and must not depend on sort order.
        assert!((auc(&[1.0, 1.0, 0.0], &[0, 1, 0]) - 0.75).abs() < 1e-12);
        assert!((auc(&[5.0, 5.0], &[0, 1]) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn empty_class_is_nan_not_half() {
        assert!(auc(&[0.1, 0.2], &[0, 0]).is_nan());
        assert!(auc(&[0.1, 0.2], &[1, 1]).is_nan());
    }

    #[test]
    fn rank_normalise_preserves_order_and_bounds() {
        let mut s = vec![5.0, -1.0, 3.0, 3.0];
        rank_normalise(&mut s);
        assert!(s.iter().all(|v| (0.0..1.0).contains(v)));
        assert!(s[1] < s[2] && s[2] < s[0]);
        assert!(
            (s[2] - s[3]).abs() < 1e-12,
            "ties must map to the same rank"
        );
    }

    #[test]
    fn pooling_raw_scores_across_folds_is_the_bug() {
        // Two folds, each perfectly ranked internally, but on disjoint score scales — exactly
        // what per-fold z-scoring plus per-fold ridge intercepts produces.
        let f0 = (vec![0.0, 0.1, 0.2, 0.3], vec![0u8, 0, 1, 1]);
        let f1 = (vec![10.0, 10.1, 10.2, 10.3], vec![0u8, 0, 1, 1]);
        let cv = cv_auc(&[f0, f1]);
        assert!(
            (cv.per_fold_mean - 1.0).abs() < 1e-12,
            "per-fold mean {}",
            cv.per_fold_mean
        );
        assert!(
            (cv.pooled_rank - 1.0).abs() < 1e-12,
            "pooled rank {}",
            cv.pooled_rank
        );
        // The incumbent estimator reports a materially worse number for a perfect model.
        assert!(
            cv.pooled_raw < 0.9,
            "pooled_raw should be dragged down by the fold offset, got {}",
            cv.pooled_raw
        );
        assert_eq!(cv.folds_used, 2);
        assert_eq!(cv.n, 8);
    }

    #[test]
    fn a_fold_with_one_class_is_skipped_not_counted() {
        let f0 = (vec![0.0, 1.0], vec![0u8, 1]);
        let f1 = (vec![0.0, 1.0], vec![1u8, 1]);
        let cv = cv_auc(&[f0, f1]);
        assert_eq!(cv.folds_used, 1);
        assert!((cv.per_fold_mean - 1.0).abs() < 1e-12);
    }

    // ── the lift ──

    #[test]
    fn moments_is_a_commutative_monoid() {
        let mut a = Moments::identity();
        let mut b = Moments::identity();
        for x in [3u8, 200, 17] {
            a.add(x);
        }
        for x in [250u8, 1] {
            b.add(x);
        }
        let ab = a.combine(b);
        let ba = b.combine(a);
        assert_eq!(ab, ba, "combine must be commutative");
        assert_eq!(
            a.combine(Moments::identity()),
            a,
            "identity must be neutral"
        );

        // and it agrees with the direct fold over the concatenation
        let mut direct = Moments::identity();
        for x in [3u8, 200, 17, 250, 1] {
            direct.add(x);
        }
        assert_eq!(direct.n, ab.n);
        assert!((direct.s[0] - ab.s[0]).abs() < 1e-9);
        assert!((direct.s[3] - ab.s[3]).abs() < 1e-6);
        assert_eq!(direct.lo, ab.lo);
        assert_eq!(direct.hi, ab.hi);
    }

    #[test]
    fn moments_statistics_are_right() {
        let mut m = Moments::identity();
        for x in [10u8, 20, 30, 40] {
            m.add(x);
        }
        assert!((m.mean() - 25.0).abs() < 1e-9);
        assert!((m.variance() - 125.0).abs() < 1e-9); // population variance of 10,20,30,40
        assert!(
            m.skewness().abs() < 1e-9,
            "symmetric sample must have ~0 skew"
        );
        assert_eq!(m.lo, 10.0);
        assert_eq!(m.hi, 40.0);
    }

    #[test]
    fn bright_counts_track_the_thresholds() {
        let mut m = Moments::identity();
        for x in [0u8, 100, 170, 210, 250] {
            m.add(x);
        }
        assert_eq!(m.bright[0], 3.0); // >=160
        assert_eq!(m.bright[1], 2.0); // >=200
        assert_eq!(m.bright[2], 1.0); // >=240
    }

    #[test]
    fn routes_address_space_is_bijective() {
        let r = Routes::default();
        assert_eq!(r.regions(), 10);
        assert_eq!(r.len(), 4 * 3 * 3 * 10);
        assert_eq!(r.width(), r.len() * FEATS_PER_ROUTE);
        let mut seen = vec![false; r.len()];
        for fluid in [false, true] {
            for fatsup in [false, true] {
                for plane in 0..3 {
                    for z in 0..r.zbuckets {
                        for region in 0..r.regions() {
                            let id = r.id(fluid, fatsup, plane, z, region);
                            assert!(!seen[id], "route {id} collided");
                            seen[id] = true;
                        }
                    }
                }
            }
        }
        assert!(seen.into_iter().all(|b| b), "route space has holes");
    }

    #[test]
    fn folding_a_slice_is_order_free_and_shard_mergeable() {
        let r = Routes::flat();
        let hw = 6;
        // A slice that is dark on the left half and bright on the right.
        let px: Vec<u8> = (0..hw * hw)
            .map(|i| if (i % hw) >= hw / 2 { 250 } else { 5 })
            .collect();

        let mut whole = Dense::<Moments>::zeros(r.len());
        fold_slice(&mut whole, &r, &px, hw, true, true, 0, 0);

        // The same slice folded as two disjoint row-shards and fused must be identical. Rows are
        // sharded (not pixels) so each shard still knows each pixel's absolute y, which is what a
        // real per-thread split over slices looks like.
        let shard = |dst: &mut Dense<Moments>, y0: usize, y1: usize| {
            for y in y0..y1 {
                let gy = (y * r.grid) / hw;
                for x in 0..hw {
                    let mut one = Moments::identity();
                    one.add(px[y * hw + x]);
                    let gx = (x * r.grid) / hw;
                    dst.add(r.id(true, true, 0, 0, gy * r.grid + gx), one);
                    dst.add(r.id(true, true, 0, 0, r.grid * r.grid), one);
                }
            }
        };
        let mut a = Dense::<Moments>::zeros(r.len());
        let mut b = Dense::<Moments>::zeros(r.len());
        shard(&mut a, 0, hw / 2);
        shard(&mut b, hw / 2, hw);
        a.fuse(&b);
        for (i, (l, rr)) in whole.as_slice().iter().zip(a.as_slice()).enumerate() {
            assert_eq!(l.n, rr.n, "route {i}: voxel count differs after fuse");
            assert!(
                (l.s[0] - rr.s[0]).abs() < 1e-9,
                "route {i}: Σx differs after fuse"
            );
        }

        // And the lift actually separates left from right — the property the codebook destroys.
        let left = whole.get(r.id(true, true, 0, 0, 0));
        let right = whole.get(r.id(true, true, 0, 0, 2));
        assert!(left.mean() < 10.0 && right.mean() > 240.0);
        assert_eq!(left.bright[2], 0.0);
        assert!(right.bright[2] > 0.0);
    }

    #[test]
    fn study_features_are_the_declared_width() {
        let r = Routes::default();
        let t = Dense::<Moments>::zeros(r.len());
        assert_eq!(study_features(&t, &r).len(), r.width());
        // An empty study is all-zero, not NaN — an absent route reads as the identity.
        assert!(study_features(&t, &r).iter().all(|v| *v == 0.0));
    }

    // ── the cache ──

    fn toy_cache(hw: usize) -> SliceCache {
        let mk = |seed: u8, plane: u8, z: u8| CachedSlice {
            plane,
            fluid: plane != 0,
            fatsup: plane == 2,
            z,
            px: (0..hw * hw)
                .map(|i| seed.wrapping_add((i * 7) as u8))
                .collect(),
        };
        SliceCache {
            hw,
            vocab: LabelVocab::rsna(),
            studies: vec![
                CachedStudy {
                    site: 3,
                    labels: vec![1, 0, -1, 1, 0, 0, -1, 1, 0, 1, 0, -1],
                    series: vec![SeriesMeta {
                        fluid: true,
                        fatsup: true,
                        plane: 0,
                        slices: 2,
                    }],
                    slices: vec![mk(0, 0, 0), mk(90, 1, 2)],
                },
                CachedStudy {
                    site: 7,
                    labels: vec![0i8; 12],
                    series: vec![SeriesMeta {
                        fluid: false,
                        fatsup: false,
                        plane: 2,
                        slices: 1,
                    }],
                    slices: vec![mk(200, 2, 1)],
                },
            ],
        }
    }

    #[test]
    fn cache_roundtrips_exactly() {
        let c = toy_cache(8);
        let blob = c.encode();
        assert_eq!(
            blob.len(),
            c.encoded_len(),
            "encoded_len must predict the blob size"
        );
        let back = SliceCache::decode(&blob).expect("roundtrip");
        assert_eq!(back, c, "decode(encode(x)) must be x");
        assert_eq!(back.slices(), 3);
    }

    #[test]
    fn cache_refuses_a_bad_header_and_a_truncated_blob() {
        let c = toy_cache(8);
        let blob = c.encode();
        assert_eq!(
            SliceCache::decode(b"nope").unwrap_err(),
            CacheError::BadMagic
        );
        let mut wrong = blob.clone();
        wrong[8] = b'9'; // KNEEFOLD9 — a future layout must not be read as this one
        assert_eq!(
            SliceCache::decode(&wrong).unwrap_err(),
            CacheError::BadMagic
        );
        assert_eq!(
            SliceCache::decode(&blob[..blob.len() - 1]).unwrap_err(),
            CacheError::Truncated,
            "a blob one byte short must fail, not yield a short corpus"
        );
    }

    /// The 224×224 RSNA cache on disk is `KNEEFOLD1` and costs an 11.0 GB re-decode to rebuild.
    /// `CacheView` must read it as RSNA-12 and hand back byte-identical studies — otherwise the
    /// basis-transfer run silently compares two different corpora.
    #[test]
    fn cache_view_reads_the_v1_layout_as_rsna_twelve() {
        let c = toy_cache(8);
        let v2 = c.encode();
        // v1 = v2 minus the label-count + vocabulary header, which v1 pinned to RSNA's twelve.
        let vlen = u32::from_le_bytes(v2[13..17].try_into().unwrap()) as usize;
        let mut v1 = v2[..11].to_vec();
        v1[8] = b'1';
        v1.extend_from_slice(&v2[17 + vlen..]);

        let a = CacheView::open(&v1).expect("v1 must still open");
        let b = CacheView::open(&v2).expect("v2 must open");
        assert_eq!(
            a.vocab(),
            &LabelVocab::rsna(),
            "v1 carries no vocab; it IS the RSNA twelve"
        );
        assert_eq!(a.hw(), b.hw());
        assert_eq!(
            a.len(),
            b.len(),
            "the study scan must not drift between layouts"
        );
        for i in 0..a.len() {
            let (sa, sb) = (a.study(i).unwrap(), b.study(i).unwrap());
            assert_eq!(sa.site, sb.site);
            assert_eq!(sa.labels, sb.labels);
            assert_eq!(sa.slices(), sb.slices());
            for k in 0..sa.slices() {
                assert_eq!(
                    sa.slice(k),
                    sb.slice(k),
                    "study {i} slice {k} must be identical"
                );
            }
        }
    }

    #[test]
    fn lift_and_reservoir_matrices_have_one_row_per_study() {
        let c = toy_cache(8);
        let r = Routes::flat();
        let lift = c.lift_matrix(&r);
        assert_eq!(lift.len(), c.studies.len() * r.width());
        assert!(
            lift.iter().all(|v| v.is_finite()),
            "no NaN may reach the ridge"
        );
        let res = c.reservoir_matrix();
        assert_eq!(res.len(), c.studies.len() * RESERVOIR_WIDTH);
        // The two studies differ in contrast and plane, so their reservoir rows must differ —
        // otherwise the baseline is measuring nothing and beating it would prove nothing.
        assert_ne!(res[..RESERVOIR_WIDTH], res[RESERVOIR_WIDTH..]);
    }

    #[test]
    fn folding_a_study_is_shard_mergeable_across_studies() {
        let c = toy_cache(8);
        let r = Routes::flat();
        let mut a = c.fold_study(&c.studies[0], &r);
        let b = c.fold_study(&c.studies[1], &r);
        a.fuse(&b);
        let total: f64 = a.as_slice().iter().map(|m| m.n).sum();
        // Every voxel lands in exactly two addresses: its spatial cell and the whole-slice cell.
        assert_eq!(total, (c.slices() * 8 * 8 * 2) as f64);
    }

    #[test]
    fn view_reads_the_same_corpus_without_copying() {
        let c = toy_cache(8);
        let blob = c.encode();
        let v = CacheView::open(&blob).expect("open");
        assert_eq!(v.len(), c.studies.len());
        assert_eq!(v.hw(), c.hw);
        for (i, want) in c.studies.iter().enumerate() {
            let got = v.study(i).expect("study");
            assert_eq!(got.site, want.site);
            assert_eq!(got.labels, want.labels);
            assert_eq!(got.series, want.series);
            assert_eq!(got.slices(), want.slices.len());
            for k in 0..got.slices() {
                let (plane, fluid, fatsup, z, px) = got.slice(k);
                let w = &want.slices[k];
                assert_eq!((plane, fluid, fatsup, z), (w.plane, w.fluid, w.fatsup, w.z));
                assert_eq!(px, &w.px[..], "study {i} slice {k} pixels differ");
                // The borrow must point INTO the blob, not at a copy.
                let base = blob.as_ptr() as usize;
                let p = px.as_ptr() as usize;
                assert!(
                    p >= base && p < base + blob.len(),
                    "slice {k} was copied, not borrowed"
                );
            }
        }
    }

    #[test]
    fn view_folds_identically_to_the_owned_path() {
        let c = toy_cache(8);
        let blob = c.encode();
        let v = CacheView::open(&blob).unwrap();
        let r = Routes::flat();
        for i in 0..c.studies.len() {
            let owned = c.fold_study(&c.studies[i], &r);
            let viewed = v.fold_study(i, &r);
            for (j, (a, b)) in owned.as_slice().iter().zip(viewed.as_slice()).enumerate() {
                assert_eq!(a.n, b.n, "study {i} route {j}: count differs");
                assert!(
                    (a.s[0] - b.s[0]).abs() < 1e-9,
                    "study {i} route {j}: Σx differs"
                );
                assert_eq!(
                    a.bright, b.bright,
                    "study {i} route {j}: bright counts differ"
                );
            }
        }
    }

    #[test]
    fn view_refuses_the_same_corruption_decode_does() {
        let blob = toy_cache(8).encode();
        assert_eq!(CacheView::open(b"nope").unwrap_err(), CacheError::BadMagic);
        assert_eq!(
            CacheView::open(&blob[..blob.len() - 1]).unwrap_err(),
            CacheError::Truncated,
            "a blob one byte short must fail, not yield a short corpus"
        );
    }

    #[test]
    fn reservoir_counts_series_composition() {
        let s = [
            SeriesMeta {
                fluid: true,
                fatsup: true,
                plane: 0,
                slices: 30,
            },
            SeriesMeta {
                fluid: true,
                fatsup: true,
                plane: 0,
                slices: 26,
            },
            SeriesMeta {
                fluid: false,
                fatsup: false,
                plane: 2,
                slices: 20,
            },
        ];
        let f = series_composition_features(&s);
        assert_eq!(f.len(), RESERVOIR_WIDTH);
        let cell = ((1 * 2 + 1) * 3 + 0) * 2;
        assert_eq!(f[cell], 2.0, "two fluid+fatsat sagittal series");
        assert_eq!(f[cell + 1], 56.0, "their slice total");
        assert!((f[RESERVOIR_WIDTH - 2] - 3.0f64.ln_1p()).abs() < 1e-12);
        assert!((f[RESERVOIR_WIDTH - 1] - 76.0f64.ln_1p()).abs() < 1e-12);
    }
}
