# Contributing to `modelfold`

> Preview build: research code, not published to crates.io, no stability, compatibility or support guarantee.

- Build and test: `cargo build --release` and `cargo test --release` on the crate you changed; also
  `cargo fmt --all -- --check` and `cargo clippy --all-targets -- -D warnings`. Git dependencies must be
  readable by you for the build to succeed.
- Do not add performance or accuracy numbers to docs without a reproducible receipt, a control and a same-data
  baseline. Existing numbers in `docs/` are unreviewed measurements (see the banner in each file).
- Do not paste code from other projects without recording its source and licence in `ATTRIBUTION.md`; ports of
  third-party models also need their notices under `licenses/`.
- By submitting a contribution you agree it is licensed under Apache-2.0 (section 5 of the licence).
- Security issues: see `SECURITY.md`, not a public issue.
- Record user-visible changes under `[Unreleased]` in `CHANGELOG.md`.
