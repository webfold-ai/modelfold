#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} != --local ]]; then
    exec "${APEIRON_HOME:?point to Apeiron}/tools/cloud-proof/core" "$@" bash ./check-core.sh --local
fi
[[ $(lean --version) == 'Lean (version 4.30.0-rc2,'* ]]
# GramVt imports Mathlib and remains a separate check.
for file in FoldExact.lean GramExact.lean WorkModel.lean; do
    echo "Checking $file"
    lean -j1 -DwarningAsError=true "$file"
done
