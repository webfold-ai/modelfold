#!/usr/bin/env bash
# capture_all.sh — opt-in Laya + competitor re-capture for the JEV
# bench. Gated entirely by env vars: when the relevant vars are unset,
# the corresponding capture step is skipped silently.
#
# Run from the bench dir:
#   CAPTURE_LAYA=1 ./scripts/capture_all.sh
#   CAPTURE_COMPETITOR=1 \
#       COMPETITOR_NAME=glm5 \
#       COMPETITOR_BASE_URL=https://api.example.com/v1 \
#       COMPETITOR_MODEL=glm-5 \
#       COMPETITOR_API_KEY=$GLM_API_KEY \
#       ./scripts/capture_all.sh
#
# The GitHub Actions workflow at jev-as-judge-bench.yml wires this in
# on a manual workflow_dispatch trigger (so re-captures are explicit,
# not implicit).

set -euo pipefail
bench="${BENCH_DIR:-$(dirname "$(readlink -f "$0")")/../evals/jev-as-judge}"
scripts="$bench/scripts"

if [ "${CAPTURE_LAYA:-0}" = "1" ]; then
  if [ -d "$bench/../.venv" ]; then
    source "$bench/../.venv/bin/activate"
  fi
  python3 "$scripts/capture_laya.py" "$@"
fi

if [ "${CAPTURE_COMPETITOR:-0}" = "1" ]; then
  if [ -z "${COMPETITOR_NAME:-}" ] || [ -z "${COMPETITOR_BASE_URL:-}" ] || \
     [ -z "${COMPETITOR_MODEL:-}" ] || [ -z "${COMPETITOR_API_KEY:-}" ]; then
    echo "skip competitor capture: COMPETITOR_{NAME,BASE_URL,MODEL,API_KEY} required"
  else
    python3 "$scripts/capture_competitor.py" "$@"
  fi
fi
