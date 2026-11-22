#!/usr/bin/env bash
# Task: rust-image-conditioned-GRBFWQNkQoq2l3gpzk6M3n.
# Head-vs-base gate for the modelfold image lift.
#   - with scripts/base-spectral_image.rs present: the base run happens first, then the head run;
#   - without it: only the head run happens.
set -u
export CARGO_INCREMENTAL=0
WORK="${BOXRUN_WORK:-.box}"
mkdir -p "$WORK"
cp src/spectral_image.rs "$WORK/head-spectral_image.rs"
restore_head() { cp "$WORK/head-spectral_image.rs" src/spectral_image.rs; }
trap restore_head EXIT

BASE_FILE=""
if test -d .git; then
    git show "${BASE_REF:-origin/main}:src/spectral_image.rs" > "$WORK/base-spectral_image.rs"
    BASE_FILE="$WORK/base-spectral_image.rs"
elif test -f scripts/base-spectral_image.rs; then
    BASE_FILE="scripts/base-spectral_image.rs"
fi

if test -n "$BASE_FILE"; then
    echo "== base (main)"
    cp "$BASE_FILE" src/spectral_image.rs
    cargo test --locked --lib > "$WORK/base-test.log" 2>&1
    echo "base_test_exit=$?"
    cargo clippy --locked --lib --all-targets --no-deps -- -D warnings > "$WORK/base-clippy.log" 2>&1
    echo "base_clippy_exit=$?"
    cargo fmt --all -- --check > "$WORK/base-fmt.log" 2>&1
    echo "base_fmt_exit=$?"
fi

echo "== head"
restore_head
cargo test --locked --lib > "$WORK/head-test.log" 2>&1
echo "head_test_exit=$?"
cargo clippy --locked --lib --all-targets --no-deps -- -D warnings > "$WORK/head-clippy.log" 2>&1
echo "head_clippy_exit=$?"
cargo fmt --all -- --check > "$WORK/head-fmt.log" 2>&1
echo "head_fmt_exit=$?"
rustfmt --check --edition 2021 src/spectral_image.rs
echo "touched_file_fmt_exit=$?"
