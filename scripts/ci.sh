#!/usr/bin/env bash
# The single definition of CI's checks. .github/workflows/ci.yml calls this script, so a local run
# and a CI run execute the same commands with the same flags:
#
#   scripts/ci.sh fmt | check | test | clippy
#
# Run `scripts/ci.sh all` to run every job in order before pushing.
set -euo pipefail
cd "$(dirname "$0")/.."
export RUSTFLAGS="-D warnings"

job_fmt()    { cargo fmt --all -- --check; }
job_check()  { cargo check --workspace --all-targets; }
job_test()   { cargo test --workspace --lib; }
job_clippy() { cargo clippy --workspace --all-targets -- -D warnings; }

# eo/ is an isolated workspace (its own [workspace] table), so it is checked from its own directory.
# The eo app moved out of this tree, so the job skips when there is nothing to check; it still runs
# the app if it is ever vendored back.
job_eo()     { if [ -d eo ]; then (cd eo && cargo fmt -- --check && cargo clippy --all-targets -- -D warnings && cargo test); else echo "eo/ is not in this tree; skipping"; fi; }

case "${1:-}" in
  fmt|check|test|clippy|eo) "job_$1" ;;
  all) for j in fmt check test clippy eo; do echo "== $j"; "job_$j"; done ;;
esac
