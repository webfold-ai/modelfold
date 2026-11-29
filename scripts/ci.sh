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

case "${1:-}" in
  fmt|check|test|clippy) "job_$1" ;;
  all) for j in fmt check test clippy; do echo "== $j"; "job_$j"; done ;;
  *) echo "usage: scripts/ci.sh fmt|check|test|clippy|all" >&2; exit 2 ;;
esac
