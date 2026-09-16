//! `plant` — the manufacturing applicative of the same two-stage machine `cast` already is for
//! finance (Kronos) and wind (WindFM): a closed-form tokenizer plus a count-fold autoregressive
//! head, retargeted at plant sensor streams and manufacturing text.
//!
//! See `PLANTFOLD_RESEARCH.md` at the crate root for the evidence this module stands on — four
//! specific objections to a "Kronos for manufacturing" (mechanism complexity, data silos,
//! heterogeneous modalities, label scarcity) checked against real literature before writing any
//! of this. The short version: this is **not** a foundation model in Kronos's sense (no
//! pretrained zero-shot checkpoint — [`crate::cast`] already discloses that a castfold model
//! "reads only the series in front of it", and zero-shot general TSFMs are shown failing badly
//! out-of-domain in that research). It is a fast, closed-form, exactly-mergeable/removable
//! per-plant fitting substrate, with two modalities riding fold's own proven primitives:
//!
//! * [`sensor`] — plant sensor time series, on [`crate::cast`] (the Kronos-class tokenizer +
//!   count-fold head). New here: [`sensor::PlantMixture`], the per-plant analog of
//!   [`crate::data::corpus::Mixture`] retargeted from [`crate::countlm::CountLM`] to
//!   [`crate::cast::model::CastFold`] — one seed per plant, merged and removed exactly, no raw
//!   sensor row ever crossing a plant boundary. A raw high-frequency tick stream (rather than an
//!   already-sampled series) aggregates into OHLCV-shaped bars with
//!   [`crate::arch::nautilus::TimeBarAggregator`] directly — nothing manufacturing-specific needed
//!   there, since the OHLC invariant (`low ≤ {open,close} ≤ high`) holds for any bounded sensor
//!   reading exactly as it does for a price.
//!
//! * manufacturing **text** — technical specs, work orders, maintenance logs, PLC/ladder-logic
//!   source. This needs **no new code**: [`crate::data::corpus::Mixture`] already folds named byte-
//!   stream domains, merges them at any weight, and removes one exactly — the same capability
//!   [`sensor::PlantMixture`] gives sensor series, already proven and tested generically in
//!   `corpus.rs`. Applying it to a manufacturing corpus is a naming choice, not an implementation:
//!
//!   ```
//!   use modelfold::data::corpus::Mixture;
//!   // one domain per plant's technical documents — specs, work orders, maintenance logs
//!   let mut docs = Mixture::new(8);
//!   docs.fold_domain("plant_a_specs", &[b"torque spec: M12 bolt, 45 Nm +/- 5" as &[u8]], 1);
//!   docs.fold_domain("plant_b_specs", &[b"maintenance log: bearing replaced, unit 14" as &[u8]], 1);
//!   let combined = docs.build();          // both plants' text, one model, no data ever pooled
//!   let no_plant_a = docs.without("plant_a_specs");  // exact removal on contract exit
//!   ```
//!
//!   Deliberately **not** attempted: unifying sensor series and text under one shared tokenizer.
//!   The literature this module stands on (`PLANTFOLD_RESEARCH.md`, Objection 3) finds that even
//!   general-purpose multimodal foundation models don't do that in practice — the real pattern is
//!   per-modality encoders plus a separate alignment/fusion stage, not one tokenizer for
//!   everything. `sensor` and this text path are two separate folds for that reason, not an
//!   oversight.
//!
//! ## What this deliberately does not attempt
//!
//! CAD/3D geometry and vision-based inspection: fold has no geometry, mesh, or vision/CNN
//! primitive anywhere in this workspace, so building either here would mean inventing a new
//! capability rather than composing a proven one — the opposite of `AGENTS.md`'s pipeline rule.
//! Mechanism cognition, knowledge Q&A, and scientific discovery: a count-fold has no embedded
//! physics or reasoning; it folds observed structure, nothing more.

pub mod bench;
pub mod sensor;
pub mod surface;
