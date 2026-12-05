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

## Commit sign-off

For new contributions, read the [Developer Certificate of Origin 1.1](DCO) and add your own sign-off to each commit you submit. Contributions stay under the existing open-source license applicable to the files. You retain your copyright. The DCO requires no separate CLA, copyright assignment, additional patent waiver or general permission to relicense your work.

Sign only when you can certify one of clauses (a)–(c) and acknowledge clause (d). Check any employer or third-party rights that affect your authority to submit the work. Use your own contributor details with Git:

```sh
git commit -s
```

Git adds a trailer like this fictional example:

```text
Signed-off-by: Example Contributor <contributor@example.invalid>
```

For your own most recent unpublished commit, use `git commit --amend --no-edit -s`. For a shared branch or an open pull request, ask a maintainer how to correct a missing sign-off while preserving shared history. Only the contributor can certify their authority. Never add a sign-off on behalf of another person or automatically sign third-party, bot or AI-assisted work.

The trailer records this certification. Cryptographic signing, tests, review and security reporting follow the repository's existing procedures. The policy applies prospectively and leaves earlier commits and agreements intact.
