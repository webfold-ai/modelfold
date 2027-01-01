#!/bin/sh
# Run from the Modelfold root with sibling statfold and apeiron checkouts.
set -eu
mkdir -p target/bc
rustc --edition 2021 -O --crate-name statfold --crate-type rlib ../statfold/src/lib.rs --out-dir target/bc
rustc --edition 2021 -O --cfg 'feature="algebra"' --crate-name apeiron --crate-type rlib ../apeiron/src/lib.rs --out-dir target/bc
rustc --edition 2021 -O --crate-name offline_rl --crate-type rlib src/rl.rs --out-dir target/bc
rustc --edition 2021 -O benchmarks/fit_bc.rs --extern statfold=target/bc/libstatfold.rlib --extern apeiron=target/bc/libapeiron.rlib --extern offline_rl=target/bc/liboffline_rl.rlib -o target/bc/fit_bc
rustc --edition 2021 -O benchmarks/gram.rs --extern statfold=target/bc/libstatfold.rlib --extern apeiron=target/bc/libapeiron.rlib -o target/bc/gram
rustc --edition 2021 -O benchmarks/fit_control.rs --extern statfold=target/bc/libstatfold.rlib --extern apeiron=target/bc/libapeiron.rlib --extern offline_rl=target/bc/liboffline_rl.rlib -o target/bc/fit_control
