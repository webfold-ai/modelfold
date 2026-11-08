//! `modelfold::checkpoint` — the peregrine↔lorelake adapter. Bridges peregrine-unsloth's
//! `tracker.rs`-style lossless checkpoint face (`{manifest.tsv, data.bin, meta.tsv}` packed into
//! one `Vec<u8>`) to a Lorelake-shaped CAS substrate (the versioned content-addressed blob store
//! already exposed by `bedrock::sangdb::Lorelake`, but consumed here through the
//! `LorelakeApi` trait so modelfold stays free of a `bedrock` dep — the cycle bedrock→modelfold
//! would form otherwise).
//!
//! No new mechanism: the bytestream is the one peregrine proves lossless, and the version/diff/
//! log layer is the one CAS already on disk. This module is the seam that glues them, replacing a
//! hand-rolled `modelfold::save` path with one CAS commit per checkpoint.
//!
//! ## Packed-blob layout (little-endian everywhere; safe under any alignment)
//!
//! ```text
//!   [4]   magic                = "FLD2"   (an old blob has "FOLD" and no trailer, see below)
//!   [4]   manifest_len        : u32 LE   — bytes of manifest.tsv
//!   [N]   manifest.tsv bytes
//!   [8]   data_offset         : u64 LE   — byte index where data.bin begins (= 16 + manifest_len)
//!   [M]   data.bin bytes       — offset-addressed f32 LE (peregrine's partial-load substrate)
//!   [T]   Lineage, TSV-encoded (no serde — hand-rolled, exactly like lorelake and bedrock's
//!           safetensors ingest next door)
//!   [8]   FNV-1a 64 of every preceding byte, u64 LE   — "FLD2" only ([`crate::integrity`])
//! ```
//!
//! The trailer is verified before any length field is trusted, so a truncated or flipped blob is an `Err`. An
//! old `FOLD` blob has no trailer and still unpacks (`Integrity::Unchecked`): its lengths are validated,
//! and its lineage tail must hold every line `to_tsv` writes, but a flipped byte inside a tensor or the final
//! value of the tail cannot be told from valid data.
//!
//! ## Substrate map — what the adapter calls on the CAS
//!
//! | checkpoint op         | LorelakeApi call                                 |
//! |-----------------------|--------------------------------------------------|
//! | `save`                | `commit_with` (Lineage rides on the Note)        |
//! | `resume`              | `resolve_ref` → `checkout` → local `unpack`      |
//! | `track_best`          | `fork_ref(best_ref, &hash)`                      |
//! | `prune_run`           | `log` + `list_refs` + `delete_ref`               |
//! | `migrate_from_dir`    | read `dir/{manifest,data.bin,meta}.tsv`, then save |
//! | `append_to_log`       | `log` + `annotate`                               |
//!
//! Conventions: no `std::collections` maps/sets (fold rule — `hashtrinity::Table` only); no serde;
//! `#![forbid(unsafe_code)]` at file scope so an `unsafe` in this adapter fails the build instead
//! of hiding inside the existing `gpu`/`vulkan` blast radius.
#![forbid(unsafe_code)]

use crate::integrity::Integrity;
use hashtrinity::Table;
use std::fs;
use std::io;
use std::path::Path;

// ── Trait: the CAS surface the adapter uses (the narrow contract over `bedrock::sangdb::Lorelake`) ─

/// The narrow Lorelake contract this adapter requires. `bedrock::sangdb::Lorelake` satisfies
/// every method via its existing `commit`/`commit_with`/`checkout`/`log`/etc. surface — a
/// downstream bridge `impl` wires the two sides. Tests use `TestLake`,
/// a hashtrinity-only mock.
pub trait LorelakeApi {
    /// Commit `data` under `ref_name`, returning the version hash. Identical re-commits dedup to
    /// the same version (the byte-identical content-addressing `Lorelake` provides).
    fn commit(&mut self, ref_name: &str, data: &[u8]) -> String;
    /// Commit with an annotation. The Lineage rides on the Note here (replaces flat meta.tsv).
    fn commit_with(&mut self, ref_name: &str, data: &[u8], note: Note) -> String;
    /// Replace the Note on an existing version.
    fn annotate(&mut self, version_hash: &str, note: Note);
    /// Reconstruct the bytes for a version (concatenate its chunks in order).
    fn checkout(&self, version_hash: &str) -> Option<Vec<u8>>;
    /// The version a ref points at.
    fn resolve_ref(&self, ref_name: &str) -> Option<String>;
    /// Every ref currently stored.
    fn list_refs(&self) -> Vec<String>;
    /// `git log` walk — newest first, parent-chain.
    fn log(&self, ref_name: &str) -> Vec<LogEntry>;
    /// Point a ref at an existing version (`git branch <name> <commit>`).
    fn fork_ref(&mut self, new_ref: &str, from_version: &str) -> bool;
    /// Drop a ref. The version manifest stays (content-addressed: it might be shared).
    fn delete_ref(&mut self, ref_name: &str) -> bool;
}

/// The annotation we ride on every checkpoint commit (replaces `meta.tsv`, but the *data* is the
/// same TSV — encoding reused, persisted in the `Note::message` field for line-level retrievability).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Note {
    /// Unix seconds the note was written (0 when unset).
    pub timestamp: i64,
    /// Who wrote the note (empty when unset).
    pub author: String,
    /// Free-text message; the annotation payload.
    pub message: String,
}

impl Note {
    #[must_use]
    /// A note carrying `message`, with no author and timestamp 0.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            timestamp: 0,
            author: String::new(),
            message: message.into(),
        }
    }
    #[must_use]
    /// Set the author.
    pub fn by(mut self, author: impl Into<String>) -> Self {
        self.author = author.into();
        self
    }
    #[must_use]
    /// Set the timestamp (unix seconds).
    pub fn at(mut self, ts: i64) -> Self {
        self.timestamp = ts;
        self
    }
}

/// One entry of a ref's history walk.
#[derive(Clone, Debug, PartialEq)]
pub struct LogEntry {
    /// Version hash (hex) of this commit.
    pub version: String,
    /// Parent version hash, `None` at the root of the history.
    pub parent: Option<String>,
    /// Total payload bytes of the checkpoint at this version.
    pub total_bytes: usize,
    /// The annotation attached to this commit, if any.
    pub note: Option<Note>,
}

// ── Tensor + ParamSet — same lossless face peregrine exposes ──────────────────────────────────

/// A single tensor to save. Same shape as `peregrine_unsloth::gguf_compare::checkpoint::Tensor`
/// (`(name, shape, f32 payload)`); the byte format peregrine writes to `data.bin` is preserved
/// verbatim, so a checkpoint saved by peregrine's `save_set` can be `migrate_from_dir`'d in
/// without any per-tensor re-encoding.
pub struct Tensor {
    /// Tensor name (the `l{l}.{kind}` convention for per-layer blocks).
    pub name: String,
    /// Dimensions, outermost first.
    pub shape: Vec<usize>,
    /// Row-major f32 payload; `data.len()` equals the product of `shape`.
    pub data: Vec<f32>,
}

/// A modality's parameter manifest — declared ONCE, then driving every init/save/resume/report
/// path uniformly (the substrate primitive that kills hand-rolled
/// `vec![Tensor { name: "emb".into(), .. }]` lists each trainer duplicates). Per-layer blocks
/// use the `l{l}.{kind}` convention already shared by `run_lm` / `run_ocr` / `run_stt`.
#[derive(Clone, Default)]
pub struct ParamSet {
    /// Declared tensor names, in manifest order.
    pub names: Vec<String>,
}

impl ParamSet {
    #[must_use]
    /// An empty manifest.
    pub fn new() -> Self {
        Self { names: Vec::new() }
    }

    /// Declare one named tensor (chainable).
    pub fn add(&mut self, name: impl Into<String>) -> &mut Self {
        self.names.push(name.into());
        self
    }

    /// Declare a block repeated per layer as `{prefix}{l}.{kind}` for `l in 0..n_layers`
    /// (chainable). Default `prefix = "l"` matches the peregrine convention; passing "" emits
    /// `{l}.{kind}` — equivalent bytes, different surface.
    pub fn per_layer(&mut self, prefix: &str, kinds: &[&str], n_layers: usize) -> &mut Self {
        for l in 0..n_layers {
            for k in kinds {
                self.names.push(format!("{prefix}{l}.{k}"));
            }
        }
        self
    }

    /// Total tensor count (NOT scalars — shapes are loaded from the manifest at save time; this
    /// is the same scalar-count metric peregrine exposes, just on a names-only `ParamSet`).
    #[must_use]
    pub fn total(&self) -> usize {
        self.names.len()
    }

    #[must_use]
    /// The declared names, in manifest order.
    pub fn names(&self) -> &[String] {
        &self.names
    }
}

// ── Lineage — replaces flat `meta.tsv`. Stored as a `Lorelake::Note` on the version hash ──────

/// Run-level metadata. Carries the run identifier, the global step at save time, the static
/// config the model was trained under (so a resume can verify the loaded weights match the
/// declared architecture — the "config-mismatch guard"), the dataset name, and the latest
/// EMA-of-loss + the previous minimum tracked held-ppl.
#[derive(Clone, Debug, PartialEq)]
pub struct Lineage {
    /// Run identifier.
    pub run_id: String,
    /// Global step at save time.
    pub step: usize,
    /// Static config the model was trained under, as ordered key/value pairs (the resume guard compares these).
    pub config: Vec<(String, String)>,
    /// Dataset name.
    pub dataset: String,
    /// Latest tracked metric (held-out perplexity), if any.
    pub metric: Option<f64>,
    /// Latest EMA-of-loss, if any.
    pub ema: Option<f64>,
}

impl Lineage {
    /// Encode to TSV — one field per line:
    /// `run_id\t<run_id>\nstep\t<step>\nconfig\t<key>\t<value>\n...\ndataset\t...\nmetric\t...\nema\t...`
    /// Peregrine's `meta.tsv` is flat `key\tvalue`; the `config` field widens to per-key rows
    /// (one per config entry) so a config-mismatch check can grep exact rows.
    #[must_use]
    pub fn to_tsv(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("run_id\t{}\n", self.run_id));
        out.push_str(&format!("step\t{}\n", self.step));
        for (k, v) in &self.config {
            out.push_str(&format!("config\t{k}\t{v}\n"));
        }
        out.push_str(&format!("dataset\t{}\n", self.dataset));
        out.push_str(&format!(
            "metric\t{}\n",
            self.metric.map_or(String::new(), |v| v.to_string())
        ));
        out.push_str(&format!(
            "ema\t{}",
            self.ema.map_or(String::new(), |v| v.to_string())
        ));
        out
    }

    /// Inverse of [`to_tsv`](Self::to_tsv). Missing fields fall back to defaults; an empty
    /// value parses as `None` for `metric`/`ema`. Order-independent — collects `config` rows in
    /// encounter order.
    pub fn from_tsv(s: &str) -> Self {
        let mut run_id = String::new();
        let mut step = 0usize;
        let mut config: Vec<(String, String)> = Vec::new();
        let mut dataset = String::new();
        let mut metric: Option<f64> = None;
        let mut ema: Option<f64> = None;
        for line in s.lines() {
            let mut f = line.splitn(3, '\t');
            let key = f.next().unwrap_or("");
            let v1 = f.next().unwrap_or("");
            match key {
                "run_id" => run_id = v1.to_string(),
                "step" => step = v1.parse().unwrap_or(0),
                "config" => {
                    if let Some(v2) = f.next() {
                        config.push((v1.to_string(), v2.to_string()));
                    }
                }
                "dataset" => dataset = v1.to_string(),
                "metric" => metric = v1.parse().ok(),
                "ema" => ema = v1.parse().ok(),
                _ => {}
            }
        }
        Self {
            run_id,
            step,
            config,
            dataset,
            metric,
            ema,
        }
    }
}

// ── Pack / unpack — the byte-level bridge between peregrine's 3-file dir and one CAS blob ─────

/// Pack peregrine's 3-file directory face (`manifest.tsv`, `data.bin`, `meta.tsv`) into a single
/// `Vec<u8>` that the CAS stores as one version's content. The manifest carries per-tensor shape
/// and offset — partial load (a single tensor seek) survives: [`unpack`] returns the manifest
/// string and the full data bin, and the caller can do its own seek by offset.
///
/// `fetch(name)` is the caller's GPU→CPU bridge (e.g. a `dtoh` memcpy from a `cuda::Tensor`).
pub fn pack(ps: &ParamSet, fetch: impl Fn(&str) -> Vec<f32>, lineage: &Lineage) -> Vec<u8> {
    let mut manifest = String::new();
    let mut data_bytes: Vec<u8> = Vec::new();
    for name in &ps.names {
        let vals = fetch(name);
        let nbytes = (vals.len() * 4) as u64;
        let off = data_bytes.len() as u64;
        // Single-dim shape `[vals.len()]` — the safe default when no shape is declared. Callers
        // who care about the original n-dim carry it in their own config and re-shape on resume
        // (matches how `gguf-compare`'s modalities own their own reshape).
        let shape_str = format!("[{}]", vals.len());
        manifest.push_str(&format!("{name}\t1\t{shape_str}\t{off}\t{nbytes}\tf32\n"));
        for &v in &vals {
            data_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }

    let meta_tsv = lineage.to_tsv();
    let manifest_bytes = manifest.as_bytes();
    let data_offset = (4 + 4 + manifest_bytes.len() + 8) as u64;
    let mut blob = Vec::with_capacity(
        4 + 4 + manifest_bytes.len() + 8 + data_bytes.len() + meta_tsv.len() + 8,
    );
    blob.extend_from_slice(b"FLD2");
    blob.extend_from_slice(&(manifest_bytes.len() as u32).to_le_bytes());
    blob.extend_from_slice(manifest_bytes);
    blob.extend_from_slice(&data_offset.to_le_bytes());
    blob.extend_from_slice(&data_bytes);
    blob.extend_from_slice(meta_tsv.as_bytes());
    crate::integrity::seal(&mut blob);
    blob
}

/// The three sections a packed blob carries back: the manifest text, the (full) data bin, and
/// the parsed Lineage, plus whether the blob's trailer was verified.
pub struct Unpacked {
    /// The manifest text (`manifest.tsv` rows).
    pub manifest: String,
    /// The full `data.bin` payload.
    pub data: Vec<u8>,
    /// The parsed run lineage.
    pub meta: Lineage,
    /// [`Integrity::Verified`] for an `FLD2` blob whose trailer matched; `Integrity::Unchecked` for an old
    /// `FOLD` blob, which has none (its structure is validated, its payload bytes cannot be).
    pub integrity: Integrity,
}

/// Inverse of [`pack`]. Returns `Err` on a bad magic, a checksum mismatch, a length that disagrees with
/// the bytes present, or a lineage tail that is not whole (the blob is one content-addressed object;
/// tampering on disk is detectable). Never panics on any input: the `FLD2` trailer is verified before any
/// length field is read, every slice is bounds-checked, and the arithmetic on lengths read from the blob
/// is checked.
pub fn unpack(blob: &[u8]) -> Result<Unpacked, String> {
    if blob.len() < 16 {
        return Err("blob too short for header".into());
    }
    let (blob, integrity) = match &blob[0..4] {
        b"FLD2" => (
            crate::integrity::unseal(blob, "FLD2 blob")?,
            Integrity::Verified,
        ),
        b"FOLD" => (blob, Integrity::Unchecked),
        m => return Err(format!("bad magic: expected 'FLD2' or 'FOLD', got {m:?}")),
    };
    if blob.len() < 16 {
        return Err("blob too short for header".into());
    }
    let manifest_len = match <[u8; 4]>::try_from(&blob[4..8]) {
        Ok(arr) => u32::from_le_bytes(arr) as usize,
        Err(e) => return Err(format!("manifest_len read: {e}")),
    };
    let manifest_end = 8usize
        .checked_add(manifest_len)
        .ok_or_else(|| "manifest_len overflow".to_string())?;
    let header_end = manifest_end
        .checked_add(8)
        .ok_or_else(|| "manifest_len overflow".to_string())?;
    if blob.len() < header_end {
        return Err("blob truncated before data offset".into());
    }
    let data_offset = match <[u8; 8]>::try_from(&blob[manifest_end..header_end]) {
        Ok(arr) => u64::from_le_bytes(arr),
        Err(e) => return Err(format!("data_offset read: {e}")),
    };
    if data_offset != header_end as u64 {
        return Err(format!(
            "data_offset {data_offset} ≠ header end {header_end}"
        ));
    }
    let data_offset = header_end;
    let manifest =
        std::str::from_utf8(&blob[8..manifest_end]).map_err(|e| format!("manifest utf8: {e}"))?;

    // The meta block rides the blob tail, directly after the last tensor byte. The manifest is
    // the authoritative map of the data region — it declares each tensor's offset and byte
    // length, so `data` spans [data_offset, data_offset + max(off + nbytes)) and the meta begins
    // exactly there. A TSV tail-scan can't locate that boundary: the meta's first line is
    // preceded by data bytes, not `\n`, so line-start probes never land on it (and a naive
    // newline walk from the tail revisits the same position forever). Deriving the boundary from
    // the manifest is both exact for the format `pack` writes and O(manifest) — no scan loop.
    let mut data_len = 0usize;
    for r in parse_manifest(manifest) {
        let end = usize::try_from(r.off)
            .ok()
            .and_then(|off| off.checked_add(r.nbytes))
            .ok_or_else(|| format!("manifest row {:?}: offset + length overflows", r.name))?;
        data_len = data_len.max(end);
    }
    let data_end = data_offset
        .checked_add(data_len)
        .ok_or_else(|| "manifest data length overflow".to_string())?;
    if data_end > blob.len() {
        return Err(format!(
            "manifest declares data ending at {data_end}, past blob end {}",
            blob.len()
        ));
    }
    let meta_str = std::str::from_utf8(&blob[data_end..])
        .map_err(|e| format!("meta utf8 at {data_end}: {e}"))?;
    // `from_tsv` is lenient (missing fields default), so a blob cut inside the tail would still parse:
    // require every line `to_tsv` always writes.
    for key in ["run_id", "step", "dataset", "metric", "ema"] {
        let has = |l: &str| l.strip_prefix(key).is_some_and(|r| r.starts_with('\t'));
        if !meta_str.lines().any(has) {
            return Err(format!("lineage tail is truncated: no `{key}` line"));
        }
    }
    let meta = Lineage::from_tsv(meta_str);
    if meta.run_id.is_empty() {
        return Err("no parseable Lineage in blob tail".to_string());
    }
    let data = blob[data_offset..data_end].to_vec();
    Ok(Unpacked {
        manifest: manifest.to_string(),
        data,
        meta,
        integrity,
    })
}

/// One row of `manifest.tsv` parsed.
struct ManifestRow {
    name: String,
    #[allow(dead_code)]
    // parsed from the manifest row; the loader takes sizes from `nbytes`, not `dims`
    dims: Vec<usize>,
    off: u64,
    nbytes: usize,
}

fn parse_manifest(manifest: &str) -> impl Iterator<Item = ManifestRow> + '_ {
    manifest.lines().filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 6 {
            return None;
        }
        let name = f[0].to_string();
        let dims = if f[2].is_empty() {
            Vec::new()
        } else {
            // accept either "d0,d1,.." or "[d0]" — peregrine uses the former, our `pack` writes the latter
            let stripped = f[2].trim_start_matches('[').trim_end_matches(']');
            stripped.split(',').filter_map(|x| x.parse().ok()).collect()
        };
        let off = f[3].parse().ok()?;
        let nbytes = f[4].parse().ok()?;
        Some(ManifestRow {
            name,
            dims,
            off,
            nbytes,
        })
    })
}

fn read_tensor(manifest: &str, data: &[u8], want: &str) -> Option<Vec<f32>> {
    for row in parse_manifest(manifest) {
        if row.name == want {
            let end = (row.off as usize).checked_add(row.nbytes)?;
            let bytes = data.get(row.off as usize..end)?;
            return Some(
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
            );
        }
    }
    None
}

// ── LorelakeApi calls — the substrate layer, no logic duplicate of lorelake itself ─────────────

/// Save under a run's mainline ref (one packed blob per checkpoint). Returns the new version
/// hash the ref now points at. The Lineage rides on a `Note` so it survives `checkout`.
pub fn save<L: LorelakeApi>(
    lake: &mut L,
    run_ref: &str,
    ps: &ParamSet,
    fetch: impl Fn(&str) -> Vec<f32>,
    lineage: &Lineage,
) -> Result<String, String> {
    let blob = pack(ps, fetch, lineage);
    let note =
        Note::new(format!("step={} dataset={}", lineage.step, lineage.dataset)).by("checkpoint");
    Ok(lake.commit_with(run_ref, &blob, note))
}

/// Resume — read the latest version of `run_ref`, verify the config-mismatch guard against
/// `expected`, load every tensor the `ParamSet` declares by name. Returns `(Table<name,Vec<f32>>,
/// Lineage)` or a typed error.
pub fn resume<L: LorelakeApi>(
    lake: &L,
    run_ref: &str,
    ps: &ParamSet,
    expected: &Lineage,
) -> Result<(Table<String, Vec<f32>>, Lineage), ResumeError> {
    let head = lake.resolve_ref(run_ref).ok_or(ResumeError::UnknownRef)?;
    let bytes = lake.checkout(&head).ok_or(ResumeError::UnknownRef)?;
    let unpacked = unpack(&bytes).map_err(ResumeError::Other)?;

    // First-mismatch wins on the expected config's keys (insertion order — the same order
    // `Lineage::to_tsv` round-trips).
    for (k, v) in &expected.config {
        let found = unpacked
            .meta
            .config
            .iter()
            .find(|(kk, _)| kk == k)
            .map(|(_, vv)| vv.as_str());
        match found {
            Some(fv) if fv == v => {}
            Some(fv) => {
                return Err(ResumeError::ConfigMismatch {
                    key: k.clone(),
                    expected: v.clone(),
                    found: fv.to_string(),
                });
            }
            None => {
                return Err(ResumeError::ConfigMismatch {
                    key: k.clone(),
                    expected: v.clone(),
                    found: String::new(),
                });
            }
        }
    }

    let mut tensors: Table<String, Vec<f32>> = Table::new();
    for name in &ps.names {
        let data = read_tensor(&unpacked.manifest, &unpacked.data, name)
            .ok_or_else(|| ResumeError::MissingTensor(name.clone()))?;
        tensors.put(name.clone(), data);
    }
    Ok((tensors, unpacked.meta))
}

#[derive(Debug)]
/// Why a resume refused or failed.
pub enum ResumeError {
    /// The named ref does not exist in the store.
    UnknownRef,
    /// The saved config disagrees with the one the resume declared.
    ConfigMismatch {
        /// The config key that differs.
        key: String,
        /// The value the resume declared.
        expected: String,
        /// The value found in the checkpoint.
        found: String,
    },
    /// A tensor named in the manifest has no payload in the checkpoint.
    MissingTensor(String),
    /// Any other failure, with its message.
    Other(String),
}

impl std::fmt::Display for ResumeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownRef => write!(f, "unknown ref"),
            Self::ConfigMismatch {
                key,
                expected,
                found,
            } => {
                write!(
                    f,
                    "config mismatch on `{key}`: expected `{expected}`, found `{found}`"
                )
            }
            Self::MissingTensor(n) => write!(f, "missing tensor: {n}"),
            Self::Other(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for ResumeError {}

/// Best-checkpoint tracking — when `ema` dips below the running minimum `*best_ema` (and we're
/// past `warmup_steps`), advance `best_ref` to point at this `hash`. Returns `true` iff the ref
/// moved. Updates `*best_ema` to the new minimum (or leaves it unchanged if not advanced).
pub fn track_best<L: LorelakeApi>(
    lake: &mut L,
    run_ref: &str,
    best_ref: &str,
    hash: &str,
    ema: f64,
    best_ema: &mut f64,
    warmup_steps: usize,
    step: usize,
) -> bool {
    let _ = run_ref; // the run_ref is informational here — the caller's commit chain advanced it
    if step < warmup_steps {
        return false;
    }
    if ema < *best_ema && lake.fork_ref(best_ref, hash) {
        *best_ema = ema;
        return true;
    }
    false
}

/// keep-N pruning over the run's log; `protected` ref names are NEVER deleted (e.g.
/// `*-best`, `*-final`). Walks `log(run_ref)` to find the oldest `len - keep_n` versions, then
/// deletes every other ref that points at any of them.
pub fn prune_run<L: LorelakeApi>(lake: &mut L, run_ref: &str, keep_n: usize, protected: &[&str]) {
    let entries = lake.log(run_ref);
    if entries.len() <= keep_n {
        return;
    }
    // oldest keep_n-or-more entries → oldest versions → GC candidates
    let mut old_hashes: Table<&str, bool> = Table::new();
    for entry in &entries[keep_n..] {
        old_hashes.mark(entry.version.as_str());
    }
    for r in lake.list_refs() {
        // protection is by ref NAME — a `-best`/`-final` ref is never deleted even when it
        // points at an old version (the version itself survives: `delete_ref` drops only the
        // ref, the content-addressed blob stays reachable from the protected ref).
        if r == run_ref || protected.contains(&r.as_str()) {
            continue;
        }
        if let Some(h) = lake.resolve_ref(&r) {
            // `old_hashes` is keyed by `&str` from the LogEntry; `Table::has` takes `&K` so
            // we hand it `&&str`.
            if old_hashes.has(&h.as_str()) {
                lake.delete_ref(&r);
            }
        }
    }
}

/// One-shot migration: read a peregrine-style checkpoint directory (`manifest.tsv`, `data.bin`,
/// `meta.tsv`) and commit it to the lake under `run_ref`. The on-disk `meta.tsv` is read for
/// fields the caller didn't plumb; the caller's `lineage` is authoritative for run-id /
/// step / config / dataset.
pub fn migrate_from_dir<L: LorelakeApi>(
    lake: &mut L,
    run_ref: &str,
    peregrine_dir: &str,
    ps: &ParamSet,
    lineage: &Lineage,
) -> Result<String, String> {
    let dir = Path::new(peregrine_dir);
    let manifest_path = dir.join("manifest.tsv");
    let data_path = dir.join("data.bin");
    let meta_path = dir.join("meta.tsv");

    let on_disk_meta = if meta_path.exists() {
        fs::read_to_string(&meta_path).unwrap_or_default()
    } else {
        String::new()
    };
    let mut merged = Lineage::from_tsv(&on_disk_meta);
    merged.run_id = lineage.run_id.clone();
    merged.step = lineage.step;
    if !lineage.config.is_empty() {
        merged.config = lineage.config.clone();
    }
    if !lineage.dataset.is_empty() {
        merged.dataset = lineage.dataset.clone();
    }
    if lineage.metric.is_some() {
        merged.metric = lineage.metric;
    }
    if lineage.ema.is_some() {
        merged.ema = lineage.ema;
    }

    let manifest_bytes = fs::read(&manifest_path).map_err(|e| format!("read manifest.tsv: {e}"))?;
    let manifest_str = std::str::from_utf8(&manifest_bytes)
        .map_err(|e| format!("manifest utf8: {e}"))?
        .to_string();
    let data_bytes = fs::read(&data_path).map_err(|e| format!("read data.bin: {e}"))?;

    let fetch = |name: &str| -> Vec<f32> {
        read_tensor(&manifest_str, &data_bytes, name).unwrap_or_default()
    };
    save(lake, run_ref, ps, fetch, &merged)
}

/// Annotate the run's HEAD with the Lineage (attached to the most-recent version on `run_ref`)
/// and return the full log so far. `&mut L` because `annotate` writes a Note.
pub fn append_to_log<L: LorelakeApi>(
    lake: &mut L,
    run_ref: &str,
    _hash: &str,
    lineage: &Lineage,
) -> Vec<LogEntry> {
    if let Some(head) = lake.resolve_ref(run_ref) {
        let note = Note::new(format!("lineage: {}", lineage.run_id)).by("checkpoint-log");
        lake.annotate(&head, note);
    }
    lake.log(run_ref)
}

// ── Suppress unused warnings on items only used in some build configurations ───────────────

#[allow(dead_code)]
fn read_manifest_str(p: &Path) -> io::Result<String> {
    fs::read_to_string(p)
}

// ── tests ──────────────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use hashtrinity::crypto::{blake3, to_hex};

    /// A minimal `LorelakeApi` over hashtrinity `Table`s — content-defined chunking + version
    /// chain + refs + notes, no bedrock dep. This is the test substrate; production code uses
    /// `bedrock::sangdb::Lorelake` (same contract, real persistence).
    ///
    /// NOT a re-implementation of lorelake — just a hashtrinity-faithful *minimum* the adapter
    /// exercises. The algorithm of the bedrock CAS (gear-hash chunking, ancestry BFS, etc.)
    /// lives in `bedrock::sangdb` and is unchanged by this module.
    pub struct TestLake {
        chunks: Table<String, Vec<u8>>,
        manifests: Table<String, Vec<String>>, // hash -> chunk hashes (in order)
        parents: Table<String, String>,        // version hash -> parent hash
        refs: Table<String, String>,
        notes: Table<String, Note>,
    }

    impl TestLake {
        pub fn new() -> Self {
            Self {
                chunks: Table::new(),
                manifests: Table::new(),
                parents: Table::new(),
                refs: Table::new(),
                notes: Table::new(),
            }
        }
        fn put_chunk(&mut self, data: &[u8]) -> String {
            let h = to_hex(&blake3(data));
            if self.chunks.get(&h).is_none() {
                self.chunks.put(h.clone(), data.to_vec());
            }
            h
        }
        fn version_hash(chunks: &[String], parent: Option<&String>) -> String {
            let mut buf = Vec::new();
            for c in chunks {
                buf.extend_from_slice(c.as_bytes());
                buf.push(b'\n');
            }
            if let Some(p) = parent {
                buf.extend_from_slice(p.as_bytes());
            }
            to_hex(&blake3(&buf))
        }
    }

    impl LorelakeApi for TestLake {
        fn commit(&mut self, ref_name: &str, data: &[u8]) -> String {
            // naive single-chunk split; the real Lorelake does content-defined chunking, but
            // for the adapter's contract what matters is the byte-identical content.
            let chunk_hash = self.put_chunk(data);
            let chunks = vec![chunk_hash];
            let parent = self.refs.get(&ref_name.to_string()).cloned();
            let hash = Self::version_hash(&chunks, parent.as_ref());
            self.manifests.put(hash.clone(), chunks);
            if let Some(p) = parent {
                self.parents.put(hash.clone(), p);
            }
            self.refs.put(ref_name.to_string(), hash.clone());
            hash
        }
        fn commit_with(&mut self, ref_name: &str, data: &[u8], note: Note) -> String {
            let hash = self.commit(ref_name, data);
            self.notes.put(hash.clone(), note);
            hash
        }
        fn annotate(&mut self, version_hash: &str, note: Note) {
            self.notes.put(version_hash.to_string(), note);
        }
        fn checkout(&self, version_hash: &str) -> Option<Vec<u8>> {
            let chunks = self.manifests.get(&version_hash.to_string())?;
            let mut out = Vec::new();
            for c in chunks {
                out.extend_from_slice(self.chunks.get(c)?);
            }
            Some(out)
        }
        fn resolve_ref(&self, ref_name: &str) -> Option<String> {
            self.refs.get(&ref_name.to_string()).cloned()
        }
        fn list_refs(&self) -> Vec<String> {
            self.refs.iter().map(|(k, _)| k.to_string()).collect()
        }
        fn log(&self, ref_name: &str) -> Vec<LogEntry> {
            let head = match self.resolve_ref(ref_name) {
                Some(h) => h,
                None => return Vec::new(),
            };
            let mut out = Vec::new();
            let mut seen: Table<String, bool> = Table::new();
            let mut cursor = Some(head);
            while let Some(h) = cursor {
                if seen.has(&h) {
                    break;
                }
                seen.mark(h.clone());
                let total = self
                    .manifests
                    .get(&h)
                    .map(|c| {
                        c.iter()
                            .map(|x| self.chunks.get(x).map_or(0, |v| v.len()))
                            .sum::<usize>()
                    })
                    .unwrap_or(0);
                out.push(LogEntry {
                    version: h.clone(),
                    parent: self.parents.get(&h).cloned(),
                    total_bytes: total,
                    note: self.notes.get(&h).cloned(),
                });
                cursor = self.parents.get(&h).cloned();
            }
            out
        }
        fn fork_ref(&mut self, new_ref: &str, from_version: &str) -> bool {
            if self.manifests.get(&from_version.to_string()).is_none() {
                return false;
            }
            self.refs.put(new_ref.to_string(), from_version.to_string());
            true
        }
        fn delete_ref(&mut self, ref_name: &str) -> bool {
            self.refs.remove(&ref_name.to_string()).is_some()
        }
    }

    fn three_tensor_ps() -> ParamSet {
        let mut ps = ParamSet::new();
        ps.add("emb").add("wu").add("layer.0.wb");
        ps
    }

    fn deterministic_fetch(name: &str) -> Vec<f32> {
        let n = match name {
            "emb" => 8,
            "wu" => 6,
            "layer.0.wb" => 4,
            _ => 0,
        };
        (0..n)
            .map(|i| (name.len() as f32).mul_add(100.0, i as f32))
            .collect()
    }

    #[allow(clippy::approx_constant)] // arbitrary test metrics, not mathematical constants
    fn sample_lineage() -> Lineage {
        Lineage {
            run_id: "exp-1".into(),
            step: 42,
            config: vec![
                ("hidden".into(), "256".into()),
                ("heads".into(), "4".into()),
            ],
            dataset: "sanguine".into(),
            metric: Some(3.14),
            ema: Some(2.71),
        }
    }

    // 1. pack + unpack round-trip — manifest, data, meta all match.
    #[test]
    fn pack_unpack_roundtrip() {
        let ps = three_tensor_ps();
        let lin = sample_lineage();
        let blob = pack(&ps, deterministic_fetch, &lin);
        let u = unpack(&blob).expect("unpack");
        for name in ps.names() {
            let recovered = read_tensor(&u.manifest, &u.data, name).unwrap();
            let original = deterministic_fetch(name);
            assert_eq!(recovered, original, "tensor {name} mismatch");
        }
        assert_eq!(u.meta, lin);
    }

    // 2. Lineage::to_tsv + from_tsv round-trip with a non-empty config.
    #[test]
    fn lineage_tsv_roundtrip() {
        let lin = Lineage {
            run_id: "abc".into(),
            step: 100,
            config: vec![("k1".into(), "v1".into()), ("k2".into(), "v2".into())],
            dataset: "ds".into(),
            metric: Some(0.5),
            ema: None,
        };
        let s = lin.to_tsv();
        let back = Lineage::from_tsv(&s);
        assert_eq!(back, lin);
        // config rows are emitted verbatim so the guard can grep them
        for (k, v) in &lin.config {
            assert!(
                s.contains(&format!("config\t{k}\t{v}")),
                "missing config row in TSV: {s}"
            );
        }
    }

    // 3. pack without serde — magic header is "FLD2", data section is offset-addressed.
    #[test]
    fn pack_header_and_data_offset() {
        let ps = three_tensor_ps();
        let lin = Lineage {
            run_id: "r".into(),
            step: 1,
            config: vec![],
            dataset: "".into(),
            metric: None,
            ema: None,
        };
        let blob = pack(&ps, deterministic_fetch, &lin);
        assert_eq!(&blob[..4], b"FLD2");
        let manifest_len = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
        let manifest_str = std::str::from_utf8(&blob[8..8 + manifest_len]).unwrap();
        let expected_emb = deterministic_fetch("emb");
        let expected_emb_off = 0u64;
        let expected_emb_nbytes = (expected_emb.len() * 4) as u64;
        assert!(
            manifest_str.contains(&format!(
                "emb\t1\t[{}]\t{}\t{}\tf32",
                expected_emb.len(),
                expected_emb_off,
                expected_emb_nbytes
            )),
            "manifest.tsv row missing:\n{manifest_str}"
        );
        let data_offset = u64::from_le_bytes(
            blob[8 + manifest_len..8 + manifest_len + 8]
                .try_into()
                .unwrap(),
        ) as usize;
        assert_eq!(data_offset, 8 + manifest_len + 8);
        // zero-copy view: read `emb` bytes at its manifest offset, no copy of the full blob.
        let emb_bytes = &blob[data_offset..data_offset + expected_emb_nbytes as usize];
        let recovered: Vec<f32> = emb_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(
            recovered, expected_emb,
            "offset-addressed read of `emb` matches fetch"
        );
    }

    /// The blob an old build wrote: `FOLD`, the same layout, no trailer.
    fn legacy_blob(new: &[u8]) -> Vec<u8> {
        let mut v = new[..new.len() - 8].to_vec();
        v[..4].copy_from_slice(b"FOLD");
        v
    }

    // 3a. a new blob ends in a verified trailer; every truncation is an Err (never a panic) and every flipped
    // byte is an Err, never a different checkpoint.
    #[test]
    fn unpack_new_blob_truncation_and_flips_are_errors() {
        let blob = pack(&three_tensor_ps(), deterministic_fetch, &sample_lineage());
        let u = unpack(&blob).expect("unpack");
        assert_eq!(u.integrity, Integrity::Verified);
        for cut in 0..blob.len() {
            let r = std::panic::catch_unwind(|| unpack(&blob[..cut]).is_err());
            assert_eq!(
                r.ok(),
                Some(true),
                "truncation at {cut} must be an Err, not a panic"
            );
        }
        for i in 0..blob.len() {
            for bit in [0x01u8, 0x80] {
                let mut bad = blob.clone();
                bad[i] ^= bit;
                let r = std::panic::catch_unwind(|| unpack(&bad).is_err());
                assert_eq!(
                    r.ok(),
                    Some(true),
                    "flip of bit {bit:#x} at {i} must be an Err"
                );
            }
        }
    }

    // 3b. an old `FOLD` blob still unpacks exactly as before and says it is unchecked; a blob cut anywhere
    // before the end of the lineage tail's last line (the `ema` value) is rejected, none panics.
    #[test]
    fn unpack_old_blob_loads_unchecked_and_rejects_a_truncated_tail() {
        let lin = sample_lineage();
        let new = pack(&three_tensor_ps(), deterministic_fetch, &lin);
        let old = legacy_blob(&new);
        let (u_old, u_new) = (unpack(&old).unwrap(), unpack(&new).unwrap());
        assert_eq!(u_old.integrity, Integrity::Unchecked);
        assert_eq!(u_old.meta, lin);
        assert_eq!(
            (&u_old.manifest, &u_old.data),
            (&u_new.manifest, &u_new.data)
        );
        // the last value of the tail, `ema\t2.71`, is the one part a cut cannot be told from valid data
        let tail_end = old.len() - "2.71".len();
        for cut in 0..tail_end {
            let r = std::panic::catch_unwind(|| unpack(&old[..cut]).is_err());
            assert_eq!(
                r.ok(),
                Some(true),
                "old blob cut at {cut} must be an Err, not a panic"
            );
        }
        // a header that declares a huge manifest or a data span that overflows is refused, not sliced
        let mut huge = old.clone();
        huge[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(unpack(&huge).is_err());
        let mut manifest_overflow = old.clone();
        let m_len = u32::from_le_bytes(old[4..8].try_into().unwrap()) as usize;
        let rows = std::str::from_utf8(&old[8..8 + m_len]).unwrap().replacen(
            "\t0\t",
            "\t18446744073709551615\t",
            1,
        );
        // same length is not required: rebuild a consistent header around the hostile manifest
        manifest_overflow.splice(8..8 + m_len, rows.bytes());
        let new_len = (rows.len() as u32).to_le_bytes();
        manifest_overflow[4..8].copy_from_slice(&new_len);
        let off = (16 + rows.len()) as u64;
        manifest_overflow[8 + rows.len()..16 + rows.len()].copy_from_slice(&off.to_le_bytes());
        let r = std::panic::catch_unwind(|| unpack(&manifest_overflow).is_err());
        assert_eq!(
            r.ok(),
            Some(true),
            "an offset that overflows usize must be an Err"
        );
    }

    // 4. prune_run logic: 10 versions → keep 5 → 5 oldest ckpt-* deleted, protected refs survive.
    #[test]
    fn prune_run_keeps_newest_n_and_protects() {
        let mut lake = TestLake::new();
        let mut hashes = Vec::new();
        for i in 0..10 {
            let blob = vec![i as u8; 32 + i];
            let h = lake.commit_with("run", &blob, Note::new(format!("step {i}")));
            hashes.push(h);
        }
        for (i, h) in hashes.iter().enumerate() {
            assert!(lake.fork_ref(&format!("ckpt-{i}"), h));
        }
        // protected refs: oldest + newest survive their respective eras.
        lake.fork_ref("run-best", &hashes[0]);
        lake.fork_ref("run-final", &hashes[9]);

        prune_run(&mut lake, "run", 5, &["run-best", "run-final"]);

        for i in 0..5 {
            assert!(
                lake.resolve_ref(&format!("ckpt-{i}")).is_none(),
                "ckpt-{i} should have been pruned"
            );
        }
        for i in 5..10 {
            assert!(
                lake.resolve_ref(&format!("ckpt-{i}")).is_some(),
                "ckpt-{i} must survive"
            );
        }
        assert!(
            lake.resolve_ref("run-best").is_some(),
            "protected ref run-best must survive"
        );
        assert!(
            lake.resolve_ref("run-final").is_some(),
            "protected ref run-final must survive"
        );
        assert!(
            lake.resolve_ref("run").is_some(),
            "run_ref itself must not be touched"
        );
    }

    // 5. migrate_from_dir: build a temp peregrine checkpoint dir, migrate, commit, resume —
    //    assert the config-mismatch guard fires on a wrong config.
    #[test]
    fn migrate_and_resume_with_config_mismatch_guard() {
        let mut lake = TestLake::new();
        let dir =
            std::env::temp_dir().join(format!("peregrine_migrate_test_{}", std::process::id()));
        let dir_str = dir.to_str().unwrap();
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let ps_src = {
            let mut p = ParamSet::new();
            p.add("a").add("b");
            p
        };
        let fetch = |n: &str| -> Vec<f32> {
            match n {
                "a" => vec![1.0, 2.0, 3.0, 4.0],
                "b" => vec![-0.5, 0.5],
                _ => vec![],
            }
        };

        let lin_src = Lineage {
            run_id: "r-init".into(),
            step: 0,
            config: vec![("hidden".into(), "128".into())],
            dataset: "tiny".into(),
            metric: Some(2.0),
            ema: Some(2.0),
        };
        // Materialise a real 3-file dir on disk via pack/unpack — same bytes peregrine writes.
        let blob = pack(&ps_src, fetch, &lin_src);
        let u = unpack(&blob).unwrap();

        fs::write(dir.join("manifest.tsv"), u.manifest.as_bytes()).unwrap();
        fs::write(dir.join("data.bin"), &u.data).unwrap();
        fs::write(dir.join("meta.tsv"), u.meta.to_tsv()).unwrap();

        let lin_target = Lineage {
            run_id: "r-init".into(),
            step: 0,
            config: vec![("hidden".into(), "128".into())], // matches
            dataset: "tiny".into(),
            metric: None,
            ema: None,
        };
        let hash =
            migrate_from_dir(&mut lake, "run-a", dir_str, &ps_src, &lin_target).expect("migrate");
        assert!(!hash.is_empty());

        // Resume with the matching config — should succeed, tensors recovered exactly.
        let (tensors, loaded_lin) =
            resume(&lake, "run-a", &ps_src, &lin_target).expect("matching resume");
        for name in ps_src.names() {
            let v = tensors.get(name).expect(name);
            assert_eq!(*v, fetch(name), "{name} mismatch after migrate→resume");
        }
        assert_eq!(loaded_lin.run_id, "r-init");
        assert_eq!(loaded_lin.config, vec![("hidden".into(), "128".into())]);

        // Resume with a WRONG config: the guard must fire on the first mismatching key.
        let lin_bad = Lineage {
            run_id: "r-init".into(),
            step: 0,
            config: vec![("hidden".into(), "999".into())],
            dataset: "tiny".into(),
            metric: None,
            ema: None,
        };
        match resume(&lake, "run-a", &ps_src, &lin_bad) {
            Err(ResumeError::ConfigMismatch {
                key,
                expected,
                found,
            }) => {
                assert_eq!(key, "hidden");
                assert_eq!(expected, "999");
                assert_eq!(found, "128");
            }
            other => panic!("expected ConfigMismatch, got {other:?}"),
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
