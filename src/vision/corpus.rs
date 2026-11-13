//! General corpus types: dataset revisions, media references, field schemas, and the
//! AI bill of materials (BOM).
//!
//! These types model a dataset *corpus* independent of any single facet (image, tabular,
//! text, time series, audio). A dataset is one revisioned catalog; a revision is an immutable,
//! content-addressed manifest plus its attestation trail. The AI BOM is the closure of that
//! revision graph: every input, code revision, model, attestation, and evidence record behind
//! an artifact. Bedrock's Lorelake provides the DVC substrate these types ride on.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use apeiron::map::hashtrinity::crypto::{blake3, to_hex};
use apeiron::map::hashtrinity::Table;
use wirefold::codec::syntax::{parse_surface, render_surface, AsTerm, Surface};
use wirefold::Term;

use std::fmt;

/// Identifies the broad artifact a BOM describes.
#[derive(Clone, Debug, PartialEq, Eq, Term)]
pub enum ArtifactKind {
    /// A dataset revision (manifest of samples + media refs).
    Dataset,
    /// A single media asset (image, video frame, audio clip, document, volume slice).
    Media,
    /// A named label field revision.
    Labels,
    /// A model or checkpoint artifact.
    Model,
    /// A run (inference, embedding, projection, evaluation) result.
    Run,
    /// An evaluation report.
    Evaluation,
    /// An export artifact.
    Export,
    /// A code or transform revision referenced by a run.
    Code,
}

/// Opaque, content-addressed reference to a media asset.
///
/// The durable identity is `content_digest` (BLAKE3 of the exact bytes). `storage_key` is the
/// current retrieval path — today an S3/object key via the Garage node, tomorrow a Lorelake
/// coordinate — and MUST change without changing the identity. Decode policy is part of identity:
/// the same bytes under a different decode policy are a different asset.
#[derive(Clone, Debug, PartialEq, Eq, Term)]
pub struct MediaRef {
    /// BLAKE3 digest of the exact media bytes — the durable key.
    pub content_digest: String,
    /// Byte length of the decoded asset.
    pub byte_size: u64,
    /// IANA media type, e.g. `image/jpeg`.
    pub media_type: String,
    /// Current retrieval path (object key, lake ref, or URI). Not the identity.
    pub storage_key: String,
    /// Optional decode/window/policy tag; part of identity when present.
    pub decode_policy: Option<String>,
}

/// Immutable coordinate of one dataset revision.
///
/// `revision_id` is the content hash of the revision (a Lorelake version hash in practice);
/// `manifest_digest` is the BLAKE3 of the manifest bytes themselves. `parent_revision` chains the
/// revision graph; the root has `None`.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct DatasetRevision {
    /// Stable dataset identity this revision belongs to.
    pub dataset_id: String,
    /// Content hash of the revision (e.g. Lorelake version hash).
    pub revision_id: String,
    /// BLAKE3 of the manifest bytes.
    pub manifest_digest: String,
    /// Parent revision content hash, or `None` for the root.
    pub parent_revision: Option<String>,
    /// Creation time, Unix epoch nanoseconds.
    pub created_at_ns: i64,
    /// Optional human source description.
    pub source: Option<String>,
    /// Optional license identifier (SPDX or project terms).
    pub license: Option<String>,
    /// BLAKE3 of the field schema for this revision.
    pub schema_digest: String,
}

/// Broad field kind for a corpus field. The precise scalar type is a presentation concern; this
/// is the semantic family that drives indexing, querying, and facet presentation.
#[derive(Clone, Debug, PartialEq, Eq, Term)]
pub enum FieldKind {
    Scalar,
    List,
    Object,
    Classification,
    Regression,
    Detection,
    Polyline,
    Polygon,
    Keypoint,
    Segmentation,
    Heatmap,
    Temporal,
    Geolocation,
    Embedding,
    Depth,
    PointCloud,
    Cuboid,
    Custom,
}

/// Named field in a dataset's schema.
#[derive(Clone, Debug, PartialEq, Eq, Term)]
pub struct FieldSchema {
    /// Stable field name.
    pub name: String,
    /// Semantic family.
    pub kind: FieldKind,
    /// Whether the field may be absent on a sample.
    pub nullable: bool,
}

/// One input revision a BOM artifact derives from.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct BomInput {
    /// Input revision content hash.
    pub revision_id: String,
    /// What kind of artifact the input is.
    pub kind: ArtifactKind,
    /// BLAKE3 of the input artifact's bytes.
    pub digest: String,
}

/// A code or transform revision applied to produce a BOM artifact.
#[derive(Clone, Debug, PartialEq, Eq, Term)]
pub struct BomCode {
    /// Code/transform name.
    pub name: String,
    /// Code revision content hash.
    pub revision_id: String,
    /// Optional code role (preprocess, augment, lift, trainer, evaluator).
    pub role: Option<String>,
}

/// Model identity recorded by a BOM.
#[derive(Clone, Debug, PartialEq, Eq, Term)]
pub struct BomModel {
    /// Model name.
    pub name: String,
    /// Model/checkpoint revision.
    pub revision: String,
    /// Optional checkpoint or registry URI.
    pub uri: Option<String>,
}

/// Runtime environment recorded by a BOM.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct BomEnvironment {
    /// Evaluator or application revision.
    pub runtime: String,
    /// Operating-system identity.
    pub operating_system: String,
    /// CPU architecture.
    pub architecture: String,
    /// Optional accelerator identity.
    pub accelerator: Option<String>,
    /// Wall-clock duration of the producing run, nanoseconds.
    pub wall_time_ns: Option<u64>,
    /// Peak resident set size, bytes.
    pub peak_rss_bytes: Option<u64>,
    /// Peak accelerator memory, bytes.
    pub peak_vram_bytes: Option<u64>,
}

/// One attestation step in a BOM: who, when, why, on which revision.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct BomAttestation {
    /// Attesting actor.
    pub author: String,
    /// Attestation time, Unix epoch nanoseconds.
    pub timestamp_ns: i64,
    /// Why this step was performed.
    pub message: String,
    /// The revision this attestation applies to.
    pub revision_id: String,
}

/// Quality/runtime evidence for one step in a BOM.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct BomEvidence {
    /// Evidence kind, e.g. `ap`, `cer`, `auc`, `latency`.
    pub metric: String,
    /// Measured value.
    pub value: f64,
    /// Optional named reference the value is compared against.
    pub reference: Option<String>,
    /// Optional tolerance applied to the comparison.
    pub tolerance: Option<f64>,
    /// The revision this evidence was measured on.
    pub revision_id: String,
}

/// Deterministic, machine-readable AI bill of materials for one artifact.
///
/// `revision_id` (with `artifact_kind`) identifies the artifact; `inputs` closes over its parent
/// revisions; `code` the transforms applied; `attestation` the who/when/why trail; `evidence` the
/// measured quality and runtime. `content_hash` is the BLAKE3 of the canonical JSON with that
/// field cleared — identical BOMs hash identically and are deduplicated by the DVC store.
#[derive(Clone, Debug, PartialEq, Term)]
pub struct BomArtifact {
    /// Artifact schema identity.
    pub schema: String,
    /// Artifact schema version.
    pub schema_version: u64,
    /// Artifact identity (stable id or content hash).
    pub artifact_id: String,
    /// What kind of artifact this is.
    pub artifact_kind: ArtifactKind,
    /// Content hash of this artifact's bytes (dataset manifest, checkpoint, result).
    pub revision_id: String,
    /// Creation time, Unix epoch nanoseconds.
    pub created_at_ns: Option<i64>,
    /// Parent/input revisions.
    pub inputs: Vec<BomInput>,
    /// Code or transform revisions applied.
    pub code: Vec<BomCode>,
    /// Optional model identity.
    pub model: Option<BomModel>,
    /// Optional runtime environment and measurements.
    pub environment: Option<BomEnvironment>,
    /// Who/when/why attestation trail, oldest first.
    pub attestation: Vec<BomAttestation>,
    /// Quality and runtime evidence.
    pub evidence: Vec<BomEvidence>,
    /// Licenses declared across the closure.
    pub licenses: Vec<String>,
    /// BLAKE3 of canonical JSON with this field set to the empty string.
    pub content_hash: String,
}

/// A content-addressed identifier whose retrieved bytes did not hash to the declared value.
///
/// Used by [`BomVerificationReport`] to record both revision hash mismatches (the bytes returned
/// by the store for `revision_id` did not hash back to `revision_id`) and media hash mismatches
/// (the bytes returned by the store for `digest` did not hash back to `digest`).
#[derive(Clone, Debug, PartialEq, Eq, Term)]
pub struct BomHashMismatch {
    /// The identifier the BOM declared.
    pub revision_id: String,
    /// The actual content hash of the bytes the store returned.
    pub actual: String,
}

/// Result of walking a sealed BOM's reproduction closure against a [`BomStore`].
///
/// `ok` is `true` iff **every** check below passes:
/// - `bom_content_hash_verified` — `BomArtifact::content_hash == BomArtifact::expected_content_hash`
/// - every `BomAttestation.revision_id` resolves through the store **and** the bytes hash back
/// - every `BomInput.digest` resolves through the store **and** the bytes hash back
#[derive(Clone, Debug, PartialEq, Default, Term)]
pub struct BomVerificationReport {
    /// `true` iff every check in the closure passed.
    pub ok: bool,
    /// Number of revision entries examined (passing or not).
    pub revisions_checked: usize,
    /// Revision IDs whose `store` returned `None` from the version read.
    pub revisions_missing: Vec<String>,
    /// Revision IDs whose bytes hashed to a different digest than declared.
    pub revisions_hash_mismatch: Vec<BomHashMismatch>,
    /// Number of media inputs examined (passing or not).
    pub media_checked: usize,
    /// Content digests whose `store` returned `None` from the media read.
    pub media_missing: Vec<String>,
    /// Content digests whose media bytes hashed to a different digest than declared.
    pub media_hash_mismatch: Vec<BomHashMismatch>,
    /// Whether `BomArtifact::content_hash` matches `BomArtifact::expected_content_hash`.
    pub bom_content_hash_verified: bool,
}

/// Minimal store interface needed to verify a sealed BOM's reproduction closure.
///
/// Defined as a trait so the verification function lives in `modelfold` without depending on
/// `bedrock`. The natural implementor is `bedrock::sangdb::DatasetStore`, whose
/// `checkout(version_hash)` and `get_media(content_digest)` already do exactly this work — the
/// methods are renamed here so the trait does not collide with that store's own API.
pub trait BomStore {
    /// Read raw bytes for a content-addressed revision by its version hash.
    fn read_revision(&self, version_hash: &str) -> Option<Vec<u8>>;
    /// Read raw bytes for a content-addressed media asset by its BLAKE3 content digest.
    fn read_media(&self, content_digest: &str) -> Option<Vec<u8>>;
}

/// Walk a sealed BOM's reproduction closure through `store` and report every failure.
///
/// For each `BomAttestation.revision_id` we call `store.read_revision`, then check that
/// `content_digest(bytes) == revision_id`. For each `BomInput.digest` we call `store.read_media`,
/// then check that `content_digest(bytes) == digest`. The BOM's own content hash is verified
/// against [`BomArtifact::expected_content_hash`]. The returned [`BomVerificationReport`] is
/// exhaustive — `ok` is `true` iff every check passed.
pub fn verify_reproduction(bom: &BomArtifact, store: &impl BomStore) -> BomVerificationReport {
    let bom_content_hash_verified = bom.content_hash == bom.expected_content_hash();
    let mut revisions_missing = Vec::new();
    let mut revisions_hash_mismatch = Vec::new();
    let mut revisions_checked = 0usize;
    for att in &bom.attestation {
        revisions_checked += 1;
        match store.read_revision(&att.revision_id) {
            None => revisions_missing.push(att.revision_id.clone()),
            Some(bytes) => {
                let actual = content_digest(&bytes);
                if actual != att.revision_id {
                    revisions_hash_mismatch.push(BomHashMismatch {
                        revision_id: att.revision_id.clone(),
                        actual,
                    });
                }
            }
        }
    }
    let mut media_missing = Vec::new();
    let mut media_hash_mismatch = Vec::new();
    let mut media_checked = 0usize;
    for input in &bom.inputs {
        media_checked += 1;
        match store.read_media(&input.digest) {
            None => media_missing.push(input.digest.clone()),
            Some(bytes) => {
                let actual = content_digest(&bytes);
                if actual != input.digest {
                    media_hash_mismatch.push(BomHashMismatch {
                        revision_id: input.digest.clone(),
                        actual,
                    });
                }
            }
        }
    }
    let ok = bom_content_hash_verified
        && revisions_missing.is_empty()
        && revisions_hash_mismatch.is_empty()
        && media_missing.is_empty()
        && media_hash_mismatch.is_empty();
    BomVerificationReport {
        ok,
        revisions_checked,
        revisions_missing,
        revisions_hash_mismatch,
        media_checked,
        media_missing,
        media_hash_mismatch,
        bom_content_hash_verified,
    }
}

impl BomArtifact {
    /// Creates and seals a version-one artifact.
    pub fn new(
        artifact_id: String,
        artifact_kind: ArtifactKind,
        revision_id: String,
        created_at_ns: Option<i64>,
        inputs: Vec<BomInput>,
        code: Vec<BomCode>,
        model: Option<BomModel>,
        environment: Option<BomEnvironment>,
        attestation: Vec<BomAttestation>,
        evidence: Vec<BomEvidence>,
        licenses: Vec<String>,
    ) -> Self {
        let mut artifact = Self {
            schema: "modelfold.corpus.bom".into(),
            schema_version: 1,
            artifact_id,
            artifact_kind,
            revision_id,
            created_at_ns,
            inputs,
            code,
            model,
            environment,
            attestation,
            evidence,
            licenses,
            content_hash: String::new(),
        };
        artifact.content_hash = artifact.expected_content_hash();
        artifact
    }

    /// Renders deterministic compact JSON using the universal `Term` codec.
    pub fn to_json(&self) -> String {
        render_surface(&self.to_term(), Surface::Json)
    }

    /// Parses and verifies a BOM JSON document.
    pub fn from_json(json: &str) -> Result<Self, CorpusError> {
        let term =
            parse_surface(Surface::Json, json).map_err(|error| CorpusError::Codec(error.msg))?;
        let artifact =
            <Self as AsTerm>::from_term(&term).map_err(|error| CorpusError::Shape(error.msg))?;
        if artifact.content_hash != artifact.expected_content_hash() {
            return Err(CorpusError::ContentHashMismatch);
        }
        Ok(artifact)
    }

    /// Recomputes the canonical payload hash.
    pub fn expected_content_hash(&self) -> String {
        let mut payload = self.clone();
        payload.content_hash.clear();
        to_hex(&blake3(
            render_surface(&payload.to_term(), Surface::Json).as_bytes(),
        ))
    }
}

/// Corpus error type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CorpusError {
    /// Codec (syntax) failure.
    Codec(String),
    /// Required shape or field failure.
    Shape(String),
    /// Artifact content hash does not match its canonical payload.
    ContentHashMismatch,
    /// A duplicate identity.
    DuplicateId(String),
    /// An unknown reference.
    UnknownReference(String),
    /// A numeric field is outside its allowed range.
    InvalidNumber(String),
}

impl fmt::Display for CorpusError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Codec(message) | Self::Shape(message) | Self::InvalidNumber(message) => {
                formatter.write_str(message)
            }
            Self::DuplicateId(id) => write!(formatter, "duplicate id {id}"),
            Self::UnknownReference(id) => write!(formatter, "unknown reference {id}"),
            Self::ContentHashMismatch => formatter.write_str("BOM content hash mismatch"),
        }
    }
}

impl std::error::Error for CorpusError {}

/// BLAKE3 digest of arbitrary bytes.
pub fn content_digest(bytes: &[u8]) -> String {
    to_hex(&blake3(bytes))
}

/// Computes the schema digest (BLAKE3 over the deterministic field encodings).
pub fn schema_digest(fields: &[FieldSchema]) -> String {
    let mut buf = Vec::new();
    for field in fields {
        buf.extend_from_slice(field.name.as_bytes());
        buf.push(b'\n');
        buf.extend_from_slice(format!("{:?}", field.kind).as_bytes());
        buf.push(b'\n');
        buf.push(if field.nullable { b'1' } else { b'0' });
        buf.push(b'\n');
    }
    content_digest(&buf)
}

/// Lightweight, portable log entry for BOM assembly. A DVC store translates its native log into
/// this; `bom_from_log` turns it into a sealed `BomArtifact`. Kept free of any specific store
/// dependency so any Lorelake-backed or Oxen-backed store can feed it.
#[derive(Clone, Debug, PartialEq)]
pub struct CorpusLogEntry {
    /// Revision content hash.
    pub version_id: String,
    /// Parent revision hash, or `None` for the root.
    pub parent: Option<String>,
    /// Total bytes of the revision.
    pub total_bytes: usize,
    /// Attesting actor, if any.
    pub author: Option<String>,
    /// Attestation message, if any.
    pub message: Option<String>,
    /// Attestation time, Unix epoch nanoseconds, if any.
    pub timestamp_ns: Option<i64>,
}

/// Assembles a dataset `BomArtifact` from a revision log.
///
/// `inputs` is the set of parent revisions the artifact derives from; `code`, `model`,
/// `environment`, `evidence`, and `licenses` are supplied by the caller. The `attestation` trail
/// is derived directly from the log — one `BomAttestation` per entry, oldest first — which is the
/// closure of who changed what and when.
pub fn bom_from_log(
    dataset_id: String,
    revision_id: String,
    created_at_ns: Option<i64>,
    log: &[CorpusLogEntry],
    inputs: Vec<BomInput>,
    code: Vec<BomCode>,
    model: Option<BomModel>,
    environment: Option<BomEnvironment>,
    evidence: Vec<BomEvidence>,
    licenses: Vec<String>,
) -> BomArtifact {
    let attestation: Vec<BomAttestation> = log
        .iter()
        .map(|entry| BomAttestation {
            author: entry.author.clone().unwrap_or_default(),
            timestamp_ns: entry.timestamp_ns.unwrap_or(0),
            message: entry.message.clone().unwrap_or_default(),
            revision_id: entry.version_id.clone(),
        })
        .collect();
    BomArtifact::new(
        dataset_id,
        ArtifactKind::Dataset,
        revision_id,
        created_at_ns,
        inputs,
        code,
        model,
        environment,
        attestation,
        evidence,
        licenses,
    )
}

/// In-memory, exact-ID corpus catalog backed by `apeiron`.
///
/// Stores datasets keyed by stable id. Each dataset holds its head revision and the field schema.
/// Sample-level detail lives in the DVC store (Lorelake) under dataset-scoped refs; this catalog
/// is the coordination layer, not the byte store.
#[derive(Clone, Debug, Default)]
pub struct CorpusCatalog {
    datasets: Table<String, CorpusDataset>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CorpusDataset {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub facet: FieldKind,
    pub head_revision: Option<String>,
    pub schema: Vec<FieldSchema>,
    pub tags: Vec<String>,
}

impl CorpusCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            datasets: Table::with_capacity(capacity),
        }
    }

    pub fn insert(&mut self, dataset: CorpusDataset) -> bool {
        if self.datasets.get(&dataset.id).is_some() {
            return false;
        }
        let id = dataset.id.clone();
        self.datasets.put(id, dataset);
        true
    }

    pub fn upsert(&mut self, dataset: CorpusDataset) {
        let id = dataset.id.clone();
        self.datasets.put(id, dataset);
    }

    pub fn get(&self, id: &str) -> Option<&CorpusDataset> {
        self.datasets.get(&id.to_string())
    }

    pub fn contains(&self, id: &str) -> bool {
        self.datasets.get(&id.to_string()).is_some()
    }

    pub fn count(&self) -> usize {
        self.datasets.len()
    }

    pub fn delete(&mut self, id: &str) -> bool {
        self.datasets.remove(&id.to_string()).is_some()
    }

    pub fn update<F>(&mut self, id: &str, update: F) -> bool
    where
        F: FnOnce(&mut CorpusDataset),
    {
        let Some(mut dataset) = self.datasets.get(&id.to_string()).cloned() else {
            return false;
        };
        update(&mut dataset);
        self.datasets.put(id.to_string(), dataset);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_media() -> MediaRef {
        MediaRef {
            content_digest: content_digest(b"hello world"),
            byte_size: 11,
            media_type: "application/octet-stream".into(),
            storage_key: "datasets/c1/media/0".into(),
            decode_policy: None,
        }
    }

    #[test]
    fn media_ref_is_content_addressed() {
        let a = sample_media();
        let mut b = sample_media();
        b.storage_key = "somewhere/else".into();
        // identity follows the digest, not the storage key
        assert_eq!(a.content_digest, b.content_digest);
    }

    #[test]
    fn content_digest_is_stable() {
        assert_eq!(content_digest(b"x"), content_digest(b"x"));
        assert_ne!(content_digest(b"x"), content_digest(b"y"));
    }

    #[test]
    fn schema_digest_is_order_sensitive() {
        let s1 = schema_digest(&[
            FieldSchema::new("a".into(), FieldKind::Scalar, false),
            FieldSchema::new("b".into(), FieldKind::Detection, true),
        ]);
        let s2 = schema_digest(&[
            FieldSchema::new("b".into(), FieldKind::Detection, true),
            FieldSchema::new("a".into(), FieldKind::Scalar, false),
        ]);
        assert_ne!(s1, s2);
    }

    #[test]
    fn bom_roundtrips_and_verifies() {
        let artifact = BomArtifact::new(
            "ds/1".into(),
            ArtifactKind::Dataset,
            content_digest(b"manifest"),
            Some(1_700_000_000_000_000_000),
            vec![BomInput {
                revision_id: "parent-hash".into(),
                kind: ArtifactKind::Media,
                digest: content_digest(b"img"),
            }],
            vec![BomCode {
                name: "resize".into(),
                revision_id: "code-hash".into(),
                role: Some("preprocess".into()),
            }],
            Some(BomModel {
                name: "detector".into(),
                revision: "ckpt-hash".into(),
                uri: None,
            }),
            Some(BomEnvironment {
                runtime: "modelfold".into(),
                operating_system: "linux".into(),
                architecture: "x86_64".into(),
                accelerator: None,
                wall_time_ns: Some(123_456),
                peak_rss_bytes: Some(1024),
                peak_vram_bytes: None,
            }),
            vec![BomAttestation {
                author: "alice".into(),
                timestamp_ns: 1_700_000_000_000_000_000,
                message: "import v1".into(),
                revision_id: "v1-hash".into(),
            }],
            vec![BomEvidence {
                metric: "ap".into(),
                value: 0.81,
                reference: Some("pycocotools@2.0.8".into()),
                tolerance: Some(1e-6),
                revision_id: "v1-hash".into(),
            }],
            vec!["Apache-2.0".into()],
        );
        let json = artifact.to_json();
        let parsed = BomArtifact::from_json(&json).unwrap();
        assert_eq!(parsed, artifact);
        let tampered = json.replace("ds/1", "ds/2");
        assert_eq!(
            BomArtifact::from_json(&tampered),
            Err(CorpusError::ContentHashMismatch)
        );
    }

    #[test]
    fn bom_from_log_derives_attestation() {
        let log = vec![
            CorpusLogEntry {
                version_id: "root".into(),
                parent: None,
                total_bytes: 10,
                author: Some("importer".into()),
                message: Some("seed".into()),
                timestamp_ns: Some(1),
            },
            CorpusLogEntry {
                version_id: "child".into(),
                parent: Some("root".into()),
                total_bytes: 20,
                author: Some("curator".into()),
                message: Some("dedup".into()),
                timestamp_ns: Some(2),
            },
        ];
        let artifact = bom_from_log(
            "ds".into(),
            "child".into(),
            Some(2),
            &log,
            vec![],
            vec![],
            None,
            None,
            vec![],
            vec![],
        );
        assert_eq!(artifact.attestation.len(), 2);
        assert_eq!(artifact.attestation[0].author, "importer");
        assert_eq!(artifact.attestation[1].message, "dedup");
        assert_eq!(artifact.schema, "modelfold.corpus.bom");
    }

    #[test]
    fn corpus_catalog_insert_get_delete() {
        let mut catalog = CorpusCatalog::new();
        assert!(catalog.insert(CorpusDataset {
            id: "a".into(),
            name: "A".into(),
            description: None,
            facet: FieldKind::Detection,
            head_revision: None,
            schema: vec![],
            tags: vec!["x".into()],
        }));
        assert!(!catalog.insert(CorpusDataset {
            id: "a".into(),
            name: "dup".into(),
            description: None,
            facet: FieldKind::Scalar,
            head_revision: None,
            schema: vec![],
            tags: vec![],
        }));
        assert_eq!(catalog.get("a").unwrap().name, "A");
        assert!(catalog.update("a", |d| d.head_revision = Some("rev1".into())));
        assert_eq!(
            catalog.get("a").unwrap().head_revision.as_deref(),
            Some("rev1")
        );
        assert!(catalog.delete("a"));
        assert_eq!(catalog.count(), 0);
    }
}

impl FieldSchema {
    pub fn new(name: String, kind: FieldKind, nullable: bool) -> Self {
        Self {
            name,
            kind,
            nullable,
        }
    }
}
