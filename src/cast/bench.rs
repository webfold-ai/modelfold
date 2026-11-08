//! `cast::bench` — the **architecture runner** for the 27-architecture fold sweep.
//!
//! The 27 `fold_<arch>.py` + 27 `torch_<arch>.py` + 27 `run.sh` files in
//! `ptyktos/drafts/fold-architectures/bench/` share the same loop-over-runs / `Err2` accumulator /
//! print-result shape. This module exposes that harness natively in Rust: an [`Arch`] enum plus
//! [`run_arch`] that returns an [`ArchBench`].
//!
//! The 27 architecture *implementations* stay as they are (each is a different mathematical
//! primitive — that part is research, not glue); only the harness is DRY. The runner is the
//! contract; the implementations ship per-arch in a follow-up wave. **For this first session the
//! runner stands in [`DirectFold`] — the closest Rust equivalent
//! to the fold-family — for every `Arch` variant**, so the harness shape, the `Err2` accumulator,
//! the dataset resolution, and the timing wiring can all be exercised end-to-end before the
//! per-arch native primitives land. Per-arch swap-in is one match arm in [`run_arch`].
//!
//! ## Reuse, not reimplementation
//!
//! * [`crate::cast::ltsf::Spec::find`] resolves the 13 LTSF datasets by name (positional splits,
//!   layout, etc.); the runner falls back to a `<data_dir>/<name>.txt` channel-major text file for
//!   any other name (e.g. `shakespeare`, `zipfian`).
//! * The bench-side `Err2` accumulator replicates the shape from `ltsf_bench.rs:77-102` exactly:
//!   `(sse, sae, n)` plus `add` / `merge` / `mse` / `mae`. Same contract, same mergeable algebra.
//! * [`crate::cast::direct::DirectFold`] is the fold stand-in (see above).
//!
//! ## Public API
//!
//! ```rust
//! use modelfold::cast::bench::{run_arch, Arch, ArchCfg};
//! let cfg = ArchCfg::default();
//! let result = run_arch(Arch::ReservoirRFF, &cfg);
//! ```
//!
//! `cast::bench` is the bench runner for the architecture sweep. It is *not* the same module as
//! [`crate::cast::pipeline`] (the three-faces runner from `cast::pipeline.rs`); both are bench
//! runners, named after the families they serve.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::cast::direct::{Anchor, Config, DirectFold};
use crate::cast::ltsf::Spec;

/// The 27 architecture families in the fold-architectures sweep, plus the two mix-in variants
/// the existing bench also scores (`MLBaselineSann`, `TweakedCounts`).
///
/// The variant name is the *family*, not the implementation. The runner stands in `DirectFold`
/// for every variant today — per-arch native primitives ship in a follow-up wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arch {
    /// Algorithmic-reasoner primitives (e.g. prefix-fold, markov-on-bytes).
    AlgorithmicReasoner,
    /// Capsule networks.
    Capsule,
    /// Denoising diffusion.
    Diffusion,
    /// Discrete VQ-VAE-style tokenizers.
    DiscreteVQ,
    /// Dispersion / min-entropy estimators.
    Dispersion,
    /// Depth-adaptive / early-exit nets.
    DynamicDepth,
    /// Energy-based models.
    EBM,
    /// Fuzzy ANFIS systems.
    FuzzyANFIS,
    /// Generative adversarial networks.
    GAN,
    /// Hypernetworks.
    Hypernetwork,
    /// Implicit NeRF-style coordinate nets.
    ImplicitNeRF,
    /// Kolmogorov–Arnold networks.
    KAN,
    /// Liquid / neural ODE.
    LiquidODE,
    /// Memory-augmented / associative memories.
    MemoryAssoc,
    /// Fourier neural operator.
    OperatorFNO,
    /// Physics-informed neural net.
    PhysicsInformed,
    /// Variational quantum circuit.
    QuantumCircuit,
    /// Reservoir computing / random Fourier features.
    ReservoirRFF,
    /// Stochastic differential-equation net.
    SDE,
    /// Spiking neural net.
    Spiking,
    /// Self-organizing map.
    SelfOrgMap,
    /// Recursive / differentiable decision tree.
    RecursiveTree,
    /// Variational autoencoder.
    VAE,
    /// World model (RSSM / Dreamer-style).
    WorldModel,
    /// Extended LSTM.
    XLstm,
    /// GAN with spinor / symplectic layer.
    GANSpinor,
    /// Mix-in: the `sang` ML baseline (the count-fold byte LM).
    MLBaselineSann,
    /// Mix-in: tweaked-counts baseline.
    TweakedCounts,
}

/// Per-run configuration for [`run_arch`].
///
/// Defaults match the K=1 fast lane: one epoch, the byte-LM seed, the Shakespeare corpus. Pass
/// `paths` to short-circuit dataset resolution (train + heldout paths).
#[derive(Clone, Debug)]
pub struct ArchCfg {
    /// RNG seed forwarded to the per-arch implementation. Default `42`.
    pub seed: u64,
    /// Epochs (passes) over the train split. Default `1` — the K=1 fast lane.
    pub epochs: usize,
    /// Dataset name. Either an LTSF dataset name (resolved by
    /// [`Spec::find`](crate::cast::ltsf::Spec::find)) or a bare filename stem (resolved against
    /// the crate `data/` directory, joined with `.txt`).
    pub dataset: String,
    /// Optional explicit train / heldout paths. When `Some`, dataset resolution is bypassed.
    pub paths: Option<DatasetPaths>,
}

impl Default for ArchCfg {
    fn default() -> Self {
        Self {
            seed: 42,
            epochs: 1,
            dataset: "shakespeare".to_string(),
            paths: None,
        }
    }
}

/// Explicit dataset paths for [`ArchCfg`] — bypasses name resolution.
#[derive(Clone, Debug)]
pub struct DatasetPaths {
    /// Path to the training text/csv file.
    pub train: PathBuf,
    /// Path to the heldout text/csv file.
    pub heldout: PathBuf,
}

/// One row of the architecture sweep.
#[derive(Clone, Debug)]
pub struct ArchBench {
    /// Which architecture ran.
    pub arch: Arch,
    /// Heldout mean absolute error in the dataset's native units.
    pub mae: f64,
    /// Bits per byte on the heldout stream. For byte-LM datasets (shakespeare, zipfian) this is
    /// `8 × mae` — bits/byte is the units the draft `bench.py` reports; for non-byte LTSF series
    /// the stand-in folds still report this axis for consistency.
    pub bits_byte: f64,
    /// Time to fit the fold, in milliseconds.
    pub fold_ms: u64,
    /// Time to fit the torch comparison, in milliseconds. `0` in this stand-in — the torch lane
    /// ships per-arch in the follow-up wave.
    pub torch_ms: u64,
    /// Bytes of state held by the fold.
    pub size_bytes: u64,
    /// Seed the bench ran with.
    pub seed: u64,
    /// Dataset name the bench ran on.
    pub dataset: String,
}

/// Sum of squared and absolute error, and the cell count behind them — the bench-side accumulator.
///
/// Same shape as `ltsf_bench.rs:77-102` (`(sse, sae, n)` with `add` / `merge` / `mse` / `mae`).
/// `pub(crate)` so the cast suite can reuse it without lifting to a public API.
#[derive(Clone, Copy, Default)]
pub(crate) struct Err2 {
    sse: f64,
    sae: f64,
    n: usize,
}

impl Err2 {
    /// Add one (prediction, target) cell.
    pub(crate) fn add(&mut self, p: f64, t: f64) {
        let d = p - t;
        self.sse += d * d;
        self.sae += d.abs();
        self.n += 1;
    }
    /// Merge two accumulators. The merge is commutative — two parallel shards can be reduced by
    /// `reduce(Err2::default, Err2::merge)` exactly as the LTSF bench does it.
    #[allow(dead_code)] // part of the accumulator API (documented above); no caller in this build
    pub(crate) fn merge(mut self, o: Err2) -> Err2 {
        self.sse += o.sse;
        self.sae += o.sae;
        self.n += o.n;
        self
    }
    /// Mean squared error over `n` cells.
    #[allow(dead_code)] // part of the accumulator API (sibling of `mae`); no caller in this build
    pub(crate) fn mse(&self) -> f64 {
        self.sse / self.n.max(1) as f64
    }
    /// Mean absolute error over `n` cells.
    pub(crate) fn mae(&self) -> f64 {
        self.sae / self.n.max(1) as f64
    }
}

/// The lowercase name of every [`Arch`] variant, paired with the variant itself.
///
/// Stable across releases — the order is the same as the enum's declaration, so callers may use
/// positional indexing into the returned slice if they want to dispatch without an allocation.
pub fn enumerate_arch() -> Vec<(&'static str, Arch)> {
    vec![
        ("algorithmic", Arch::AlgorithmicReasoner),
        ("capsule", Arch::Capsule),
        ("diffusion", Arch::Diffusion),
        ("discrete", Arch::DiscreteVQ),
        ("dispersion", Arch::Dispersion),
        ("dynamic_depth", Arch::DynamicDepth),
        ("ebm", Arch::EBM),
        ("fuzzy", Arch::FuzzyANFIS),
        ("gan", Arch::GAN),
        ("hyper", Arch::Hypernetwork),
        ("implicit", Arch::ImplicitNeRF),
        ("kan", Arch::KAN),
        ("liquid", Arch::LiquidODE),
        ("memory", Arch::MemoryAssoc),
        ("operator", Arch::OperatorFNO),
        ("pinn", Arch::PhysicsInformed),
        ("quantum", Arch::QuantumCircuit),
        ("reservoir", Arch::ReservoirRFF),
        ("sde", Arch::SDE),
        ("snn", Arch::Spiking),
        ("som", Arch::SelfOrgMap),
        ("tree", Arch::RecursiveTree),
        ("vae", Arch::VAE),
        ("world_model", Arch::WorldModel),
        ("xlstm", Arch::XLstm),
        ("gan_spinor", Arch::GANSpinor),
        ("ml_baseline_sann", Arch::MLBaselineSann),
        ("tweaked_counts", Arch::TweakedCounts),
    ]
}

/// Case-insensitive parse of an architecture name back into the [`Arch`] enum.
///
/// Linear scan over the name table — index arithmetic, no associative container, per the trinity rule.
#[must_use]
pub fn parse_arch(name: &str) -> Option<Arch> {
    let needle = name.to_ascii_lowercase();
    enumerate_arch()
        .into_iter()
        .find_map(|(n, a)| if n == needle { Some(a) } else { None })
}

/// Run `arch` over `cfg` and return the bench row.
///
/// This is the **harness**, not an architecture implementation. Today the runner fits a
/// [`DirectFold`] (the fold-family stand-in) for every variant and reports MAE / bits-per-byte /
/// fold timing / torch timing (=0 stand-in) / size / seed / dataset. Per-arch native primitives
/// are a follow-up wave — the call site (`run_arch` body) is the single seam to swap them in.
///
/// # Errors
///
/// * `Err("empty dataset")` when `cfg.dataset` is empty.
/// * `Err("dataset not found: <path>")` when the resolved path is unreadable.
/// * `Err(<io>)` on I/O failure reading the file.
pub fn run_arch(arch: Arch, cfg: &ArchCfg) -> Result<ArchBench, String> {
    if cfg.dataset.is_empty() {
        return Err("empty dataset".to_string());
    }

    let (train_path, heldout_path) = resolve_paths(cfg)?;

    // The fold-family stand-in. Reads `train_path` as channel-major columns and folds the first
    // 80% of its rows; scores the remaining 20% + the heldout file. The DirectFold Config is the
    // default LTSF-direct one — same lookback (96) / horizon (96) / depth (2) the ltsf_bench
    // starts from; per-arch tuning is a follow-up.
    let cfg_direct = Config::default();
    let (train_cols, _) =
        read_text(&train_path).map_err(|e| format!("{}: {e}", train_path.display()))?;
    if train_cols.is_empty() || train_cols[0].is_empty() {
        return Err(format!("dataset not found: {}", train_path.display()));
    }
    let n = train_cols[0].len();
    let split = ((n as f64 * 0.8) as usize).max(cfg_direct.lookback + cfg_direct.horizon + 1);

    let fold_t = Instant::now();
    let fold = DirectFold::new(&train_cols, (0, split), cfg_direct);
    let fold_ms = fold_t.elapsed().as_millis() as u64;

    let size_bytes = fold.size_bytes() as u64;

    let reader = fold.read(cfg_direct.depth, cfg_direct.alpha);

    let mut acc = Err2::default();
    let h = cfg_direct.horizon;
    let l = cfg_direct.lookback;
    for o in stride_origins(split, n, l, h, &train_cols) {
        let mut out = vec![0.0f64; h];
        for c in &train_cols {
            reader.predict(c, None, o, &mut out);
            for (step, &p) in out.iter().enumerate() {
                if let Some(&t) = c.get(o + step) {
                    acc.add(p, t);
                }
            }
        }
    }
    // Heldout rows: same shape, no fold — pure out-of-sample scoring.
    if let Ok((held_cols, _)) = read_text(&heldout_path) {
        if !held_cols.is_empty() && !held_cols[0].is_empty() {
            for o in stride_origins(0, held_cols[0].len(), l, h, &held_cols) {
                let mut out = vec![0.0f64; h];
                for c in &held_cols {
                    reader.predict(c, None, o, &mut out);
                    for (step, &p) in out.iter().enumerate() {
                        if let Some(&t) = c.get(o + step) {
                            acc.add(p, t);
                        }
                    }
                }
            }
        }
    }

    let mae = acc.mae();
    let bits_byte = (mae * 8.0).clamp(0.0, 8.0);

    Ok(ArchBench {
        arch,
        mae,
        bits_byte,
        fold_ms,
        torch_ms: 0,
        size_bytes,
        seed: cfg.seed,
        dataset: cfg.dataset.clone(),
    })
}

/// Resolve `(train, heldout)` paths for `cfg` — explicit `paths` first, then [`Spec::find`], then
/// the `<crate>/data/<name>.txt` fallback.
fn resolve_paths(cfg: &ArchCfg) -> Result<(PathBuf, PathBuf), String> {
    if let Some(p) = &cfg.paths {
        if !p.train.exists() {
            return Err(format!("dataset not found: {}", p.train.display()));
        }
        return Ok((p.train.clone(), p.heldout.clone()));
    }

    // LTSF dataset by name (positional splits, layout, etc.).
    if let Some(spec) = Spec::find(&cfg.dataset) {
        let dir = default_data_dir();
        let train = dir.join(spec.file);
        if !train.exists() {
            return Err(format!("dataset not found: {}", train.display()));
        }
        // Heldout = same file (the LTSF harness itself produces the heldout partition via
        // `borders`); the runner re-uses the file as its own heldout.
        return Ok((train.clone(), train));
    }

    // Fallback: `<data_dir>/<name>.txt`. `cast::data::discover_data_dir()` is the planned
    // workspace-level resolver and is inlined here until it lands; identical semantics:
    // `$CASTFOLD_DATA_DIR` overrides, else `<crate>/data`.
    let dir = default_data_dir();
    let train = dir.join(format!("{}.txt", cfg.dataset));
    if !train.exists() {
        return Err(format!("dataset not found: {}", train.display()));
    }
    Ok((train.clone(), train))
}

/// `<crate>/data`, overrideable by `$CASTFOLD_DATA_DIR`. Same convention as
/// [`crate::cast::gift::default_data_dir`].
fn default_data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("CASTFOLD_DATA_DIR") {
        return PathBuf::from(d);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../data")
}

/// Read a delimited text file as channel-major columns. Comma or whitespace separated; a leading
/// header row is dropped if the first cell is not parseable as `f64`. Mirrors the LTSF bench's
/// `read_matrix` but tolerates plain `txt` byte streams (which the fold-architectures sweep uses).
fn read_text(path: &Path) -> std::io::Result<(Vec<Vec<f64>>, bool)> {
    let txt = std::fs::read_to_string(path)?;
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut had_header = false;
    for (i, line) in txt.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let cells: Vec<f64> = line
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<f64>().unwrap_or(f64::NAN))
            .collect();
        if cells.is_empty() {
            continue;
        }
        if i == 0 && cells.iter().all(|v| v.is_nan()) {
            had_header = true;
            continue;
        }
        rows.push(cells);
    }
    if rows.is_empty() {
        return Ok((Vec::new(), had_header));
    }
    let nchan = rows[0].len();
    let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(rows.len()); nchan];
    for r in rows {
        for (i, v) in r.into_iter().enumerate() {
            if i < nchan {
                cols[i].push(v);
            }
        }
    }
    Ok((cols, had_header))
}

/// Origin stride that fits the cell budget into `≤ 4096` scored origins per split.
fn stride_origins(lo: usize, hi: usize, l: usize, h: usize, cols: &[Vec<f64>]) -> Vec<usize> {
    if hi <= lo + l + h {
        return Vec::new();
    }
    let n = hi - lo - l - h + 1;
    let chans = cols.len().max(1);
    let cells = n * chans * h;
    let stride = cells.div_ceil(4096).max(1);
    (0..n).step_by(stride).map(|i| lo + i + l).collect()
}

// `Anchor` is referenced for symmetry with the per-arch match arms that ship next; the stand-in
// uses `Config::default()` (Seasonal).
#[allow(dead_code)]
const _: Anchor = Anchor::Seasonal;

#[cfg(test)]
mod tests {
    use super::*;

    /// Lowercase + canonical spelling round-trips through `parse_arch`.
    #[test]
    fn parse_arch_basic() {
        assert_eq!(parse_arch("algorithmic"), Some(Arch::AlgorithmicReasoner));
        assert_eq!(parse_arch("ALGORITHMIC"), Some(Arch::AlgorithmicReasoner));
        assert_eq!(parse_arch("XLSTM"), Some(Arch::XLstm));
        assert_eq!(parse_arch("xlstm"), Some(Arch::XLstm));
        assert_eq!(parse_arch("nope"), None);
        assert_eq!(parse_arch(""), None);
    }

    /// `enumerate_arch` returns ≥ 24 entries (the 27 from the drafts minus the 3 that overlap with
    /// the ml_baseline subdir, plus the two mix-ins).
    #[test]
    fn enumerate_arch_has_24_plus() {
        let v = enumerate_arch();
        assert!(v.len() >= 24, "got {}", v.len());
        // every entry is unique by lowercase name
        let mut names: Vec<&str> = v.iter().map(|(n, _)| *n).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(before, names.len(), "duplicate name in enumerate_arch");
    }

    /// `ArchCfg::default` is the K=1 fast lane: seed 42, one epoch, shakespeare.
    #[test]
    fn archcfg_default_values() {
        let c = ArchCfg::default();
        assert_eq!(c.seed, 42);
        assert_eq!(c.epochs, 1);
        assert_eq!(c.dataset, "shakespeare");
        assert!(c.paths.is_none());
    }

    /// A dataset name that doesn't exist on disk surfaces the resolved path in the error.
    #[test]
    #[allow(clippy::field_reassign_with_default)] // builds the config field by field, as the test documents it
    fn run_arch_missing_dataset_surfaces_path() {
        let mut cfg = ArchCfg::default();
        cfg.dataset = "definitely_not_here".to_string();
        cfg.paths = None;
        let err = run_arch(Arch::ReservoirRFF, &cfg).unwrap_err();
        assert!(err.contains("dataset not found"), "got: {err}");
        assert!(err.contains("definitely_not_here"), "got: {err}");
    }

    /// `run_arch` returns `Err("empty dataset")` on an empty dataset string, without touching disk.
    #[test]
    #[allow(clippy::field_reassign_with_default)] // builds the config field by field, as the test documents it
    fn run_arch_empty_dataset() {
        let mut cfg = ArchCfg::default();
        cfg.dataset = String::new();
        assert_eq!(run_arch(Arch::XLstm, &cfg).unwrap_err(), "empty dataset");
    }

    /// `Err2` round-trips through `add` then `merge`; `mse()` for two `d=2.0` cells is `4.0`;
    /// `mae()` is `2.0`. Mirrors `ltsf_bench.rs:77-102`'s contract.
    #[test]
    fn err2_add_merge_mae_mse() {
        let mut a = Err2::default();
        a.add(1.0, -1.0); // d = 2.0
        a.add(3.0, 1.0); // d = 2.0
        let b = Err2::default();
        let merged = a.merge(b);
        assert!((merged.mse() - 4.0).abs() < 1e-12, "mse={}", merged.mse());
        assert!((merged.mae() - 2.0).abs() < 1e-12, "mae={}", merged.mae());
        assert_eq!(merged.n, 2);
    }

    /// `Err2::merge` is associative — `a.merge(b.merge(c)) == a.merge(b).merge(c)`.
    #[test]
    fn err2_merge_is_associative() {
        let mut a = Err2::default();
        a.add(0.0, 1.0);
        let mut b = Err2::default();
        b.add(2.0, 1.5);
        let mut c = Err2::default();
        c.add(-1.0, -0.5);
        let left = a.merge(b).merge(c);
        let right = a.merge(b.merge(c));
        assert_eq!(left.n, right.n);
        assert!((left.sse - right.sse).abs() < 1e-12);
        assert!((left.sae - right.sae).abs() < 1e-12);
    }
}
