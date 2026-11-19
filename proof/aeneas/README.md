# Aeneas extraction for `modelfold::gramvt`

The Rust in `src/gramvt.rs` is written for extraction, not for the optimiser: no closures, no
iterator chains, no trait objects, no `?`, no panics on the hot path; index loops over `&[f64]` and
explicit out-parameters only.

```sh
charon rustc -- --crate-type lib   # LLBC out of src/gramvt.rs
aeneas -backend lean gramvt.llbc    # -> GramVt/Generated/Funs.lean
```

`apeiron/proof/patches/` carries the three patches the toolchain needs
(`aeneas-array-repeat.patch`, `aeneas-lean-model.patch`, `Charon repeat-op`), so the same pinned
Charlot/Aeneas pair is used across the org.

Extraction is **not** run here: the toolchain is not installed in this workspace, so
`proof/GramVt.lean` states the definitions and the theorems against the *source* signatures and
marks the extracted-functions link `sorry` with that reason. Nothing in this directory claims a
completed refinement proof.
