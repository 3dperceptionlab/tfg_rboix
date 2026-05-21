#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RUN_AFFORDANCES="${RUN_AFFORDANCES:-0}" \
AFFORDANCE_TYPES="${AFFORDANCE_TYPES:-none}" \
SEEDS="${SEEDS:-1}" \
FRAMES="${FRAMES:-uniform_sampling}" \
bash "${SCRIPT_DIR}/run_all_fusion_experiments.sh"
