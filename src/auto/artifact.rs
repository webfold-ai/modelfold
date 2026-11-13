//! Auto's `spec/artifact.md`, restood: the portable form an [`crate::auto::AutoUnit`] compiles to, and   CITATION-EXEMPT: Auto's own spec, a tree outside `fold`
//! a content-addressed store for it. Auto's own `.cbin` is a wasm-sandboxed container — this
//! framework's own path rejects wasm (AGENTS.md Axiom XI: the syscall is the one cut, `sang emit`
//! produces native ELFs, never a sandboxed VM), so an [`Artifact`] here is PURE DATA instead:
//! capability confinement by construction, not by a runtime sandbox — the bytes are guard
//! witnesses, GBM trees, and quantile-bin edges, nothing executable, so there is no code path for
//! it to do anything except be read by [`crate::auto::AutoUnit::decide`], the one fixed evaluator.
//!
//! The content hash is real **BLAKE3** (`apeiron-crypto`, bit-identical to the reference,
//! verified against its own official test vectors) — the SAME primitive already standing behind
//! `lore-storage`'s own content-addressed object store (`lore/lore-storage/Cargo.toml`: "Native   CITATION-EXEMPT: `lore`, a tree outside `fold`
//! BLAKE3 ... zero-dep outside apeiron ... Replaces the `blake3` crate"). An earlier pass here
//! used `apeiron::map::hashtrinity::Coord::coord()` (a fast, non-cryptographic avalanche mix) — fine for
//! hashmap-slot placement, the wrong tool for an ADVERSARIAL tamper-evidence property; swapped for
//! the real digest once `apeiron-crypto` turned out to already exist, rather than continuing
//! to name that as an open gap.
//!
//! The [`Registry`] is `Song/Table.lean`'s **`set`** merge (`Table.set : V → V → V := fun new _ =>
//! new`, "last write wins — lookup, environments, caches"), specialised to content-addressing: the
//! key IS the content's own hash, so a `put` at a key that already holds different bytes is not a
//! normal overwrite, it's the tamper signal — recomputing the hash on every `get` (Auto's own
//! M9/M17, "registry recomputes content digest on get") is what turns "last write wins" into
//! "tampering is structurally detectable," the SAME proven merge, read at its edge case.
//!
//! **`Artifact::seal` is gated by a [`Verdict`], matching upstream's real `emit.rs`**: it refuses
//! to write bytes unless `verdict == Verdict::Pass`, no force flag — the one missing edge this
//! crate previously left open (sealing was unconditional; `contract.rs`'s own doc already declares
//! "there is no force flag," but nothing enforced that at the actual emit boundary until now).

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::contract::Verdict;
use crate::auto::{AutoUnit, DistillError};
use apeiron::map::hashtrinity::crypto::to_hex;
use apeiron::map::hashtrinity::Table;

/// The content hash: real BLAKE3 (32 bytes), hex-encoded — a hex `String` is `apeiron::map::hashtrinity::Coord`
/// (proven, no new impl needed) and is the conventional, human-readable content-hash form (git,
/// Lore, and this framework's own `apeiron-crypto::to_hex` all agree on it).
#[must_use]
pub fn content_hash(bytes: &[u8]) -> String {
    to_hex(&apeiron::map::hashtrinity::crypto::blake3(bytes))
}

/// Why [`Artifact::seal`] refused to emit — Auto's own rule, no force flag: `Fail` and
/// `Inconclusive` block emit exactly alike (see [`Verdict::blocks_emit`]).
#[derive(Debug, Clone, PartialEq)]
pub enum SealError {
    ContractBlocked(Verdict),
}

/// A sealed, portable artifact: the serialized unit plus its own content hash.
#[derive(Clone, Debug, PartialEq)]
pub struct Artifact {
    pub content_hash: String,
    pub bytes: Vec<u8>,
}

impl Artifact {
    /// Serialize `unit` and hash the result — but ONLY if `verdict == Verdict::Pass`. Matches
    /// upstream's `emit.rs` exactly: a `Fail` or `Inconclusive` verdict refuses to write a single
    /// byte, and there is no way to override that (no force flag, by construction — the caller
    /// cannot pass anything that bypasses this check, only a genuine `Verdict::Pass`).
    pub fn seal(unit: &AutoUnit, verdict: &Verdict) -> Result<Self, SealError> {
        if verdict.blocks_emit() {
            return Err(SealError::ContractBlocked(verdict.clone()));
        }
        let bytes = unit.to_bytes();
        let hash = content_hash(&bytes);
        Ok(Artifact {
            content_hash: hash,
            bytes,
        })
    }

    /// Reconstruct the unit, verifying the content hash FIRST — an artifact whose bytes don't
    /// match its own declared hash is refused, never silently loaded (Auto's own M9/M17: tamper
    /// evidence is structural, not a policy check that can be skipped).
    pub fn open(&self) -> Result<AutoUnit, DistillError> {
        let recomputed = content_hash(&self.bytes);
        if recomputed != self.content_hash {
            return Err(DistillError::Corrupt(format!(
                "content hash mismatch: declared {}, recomputed {recomputed} — tampered or corrupted",
                self.content_hash
            )));
        }
        AutoUnit::from_bytes(&self.bytes)
    }
}

/// A content-addressed artifact store — `apeiron::map::hashtrinity::Table`'s `put`/`get` (`Song/Table.lean`'s
/// `set` merge), keyed by the artifact's own BLAKE3 content hash.
#[derive(Default)]
pub struct Registry {
    store: Table<String, Vec<u8>>,
}

/// Why [`Registry::get`] refused to hand back an artifact.
#[derive(Debug, Clone, PartialEq)]
pub enum RegistryError {
    NotFound,
    /// The stored bytes no longer hash to their own key — tampering or corruption at rest.
    Tampered {
        key: String,
        recomputed: String,
    },
}

impl Registry {
    #[must_use]
    pub fn new() -> Self {
        Registry::default()
    }

    /// Store an artifact under its own content hash, returning that hash as the retrieval key.
    #[must_use]
    pub fn put(&mut self, artifact: &Artifact) -> String {
        self.store
            .put(artifact.content_hash.clone(), artifact.bytes.clone());
        artifact.content_hash.clone()
    }

    /// Retrieve and verify: recompute the content hash of what's stored at `key` and refuse if it
    /// doesn't match `key` itself — the registry's whole tamper-evidence story is this one check,
    /// run on every read rather than trusted once at write time.
    pub fn get(&self, key: &str) -> Result<Artifact, RegistryError> {
        let bytes = self
            .store
            .get(&key.to_string())
            .ok_or(RegistryError::NotFound)?;
        let recomputed = content_hash(bytes);
        if recomputed != key {
            return Err(RegistryError::Tampered {
                key: key.to_string(),
                recomputed,
            });
        }
        Ok(Artifact {
            content_hash: key.to_string(),
            bytes: bytes.clone(),
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.store.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto::{DistillConfig, Witness};

    fn ticket_unit() -> AutoUnit {
        let ws = vec![
            Witness {
                text: "why was I charged twice for my card".into(),
                class: 0,
            },
            Witness {
                text: "my invoice shows the wrong amount".into(),
                class: 0,
            },
            Witness {
                text: "the app crashes when I open settings".into(),
                class: 1,
            },
            Witness {
                text: "clicking save throws an error".into(),
                class: 1,
            },
            Witness {
                text: "please add dark mode support".into(),
                class: 2,
            },
            Witness {
                text: "add an export to CSV option".into(),
                class: 2,
            },
        ];
        AutoUnit::distill(&ws, &DistillConfig::default()).unwrap()
    }

    #[test]
    fn content_hash_is_a_real_blake3_digest() {
        // apeiron-crypto's blake3 is verified bit-identical to the reference in its own test
        // suite; this just checks the wiring here (32 bytes -> 64 hex chars) is honest about it.
        let h = content_hash(b"hello world");
        assert_eq!(
            h.len(),
            64,
            "a 32-byte BLAKE3 digest hex-encodes to 64 chars"
        );
    }

    #[test]
    fn sealed_artifact_opens_back_to_an_equivalent_unit() {
        let unit = ticket_unit();
        let artifact = Artifact::seal(&unit, &Verdict::Pass).unwrap();
        let reopened = artifact.open().unwrap();
        // same decisions on the same probes -- the round trip preserves behavior, not just bytes
        for text in [
            "billing dispute on my account",
            "the settings page is broken",
            "add a dark theme",
        ] {
            assert_eq!(
                format!("{:?}", unit.decide(text)),
                format!("{:?}", reopened.decide(text))
            );
        }
    }

    #[test]
    fn tampered_artifact_bytes_refuse_to_open() {
        let unit = ticket_unit();
        let mut artifact = Artifact::seal(&unit, &Verdict::Pass).unwrap();
        artifact.bytes[0] ^= 0xff; // flip a bit -- simulates corruption/tampering at rest
        assert!(matches!(artifact.open(), Err(DistillError::Corrupt(_))));
    }

    #[test]
    fn a_failing_verdict_refuses_to_seal_no_force_flag() {
        let unit = ticket_unit();
        let verdict = Verdict::Fail {
            reasons: vec!["holdout accuracy too low".into()],
        };
        let err = Artifact::seal(&unit, &verdict).unwrap_err();
        assert_eq!(err, SealError::ContractBlocked(verdict));
    }

    #[test]
    fn an_inconclusive_verdict_also_refuses_to_seal() {
        // Auto's own rule, restood in contract.rs's doc comment: Fail AND Inconclusive both block
        // emit -- "not enough evidence" is not a license to ship, any more than "refuted" is.
        let unit = ticket_unit();
        let verdict = Verdict::Inconclusive {
            reason: "no witnesses to replay".into(),
        };
        let err = Artifact::seal(&unit, &verdict).unwrap_err();
        assert_eq!(err, SealError::ContractBlocked(verdict));
    }

    #[test]
    fn registry_round_trips_a_stored_artifact() {
        let unit = ticket_unit();
        let artifact = Artifact::seal(&unit, &Verdict::Pass).unwrap();
        let mut registry = Registry::new();
        let key = registry.put(&artifact);
        let fetched = registry.get(&key).unwrap();
        assert_eq!(fetched.content_hash, artifact.content_hash);
        assert_eq!(fetched.bytes, artifact.bytes);
    }

    #[test]
    fn registry_detects_tampering_at_rest() {
        let unit = ticket_unit();
        let artifact = Artifact::seal(&unit, &Verdict::Pass).unwrap();
        let mut registry = Registry::new();
        let key = registry.put(&artifact);
        // simulate bit rot / tampering in the underlying store directly
        registry.store.put(key.clone(), {
            let mut b = artifact.bytes.clone();
            b[0] ^= 0xff;
            b
        });
        assert!(matches!(
            registry.get(&key),
            Err(RegistryError::Tampered { .. })
        ));
    }

    #[test]
    fn missing_key_is_not_found() {
        let registry = Registry::new();
        assert_eq!(registry.get("does-not-exist"), Err(RegistryError::NotFound));
    }
}
