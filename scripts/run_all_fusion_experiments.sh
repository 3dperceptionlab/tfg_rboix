#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/outputs/experiment_runs/${TIMESTAMP}}"
LOG_DIR="${RUN_ROOT}/logs"
SUMMARY_CSV="${RUN_ROOT}/summary.csv"
SUMMARY_ALL_SEEDS_CSV="${RUN_ROOT}/summary_all_seeds.csv"
COMMANDS_TXT="${RUN_ROOT}/commands.txt"

RUN_EMBEDDINGS="${RUN_EMBEDDINGS:-1}"
RUN_AFFORDANCES="${RUN_AFFORDANCES:-0}"
RUN_FUSE="${RUN_FUSE:-1}"
RUN_MLP="${RUN_MLP:-1}"
SEEDS="${SEEDS:-1 2 3 4 5}"
FRAMES="${FRAMES:-uniform_sampling}"
AFFORDANCE_TYPES="${AFFORDANCE_TYPES:-none}"
AFFORDANCES_DIR="${AFFORDANCES_DIR:-${REPO_ROOT}/affordances/output/embeddings}"
AFFORDANCE_VIDEO_ID="${AFFORDANCE_VIDEO_ID:-}"
AFFORDANCE_LIMIT="${AFFORDANCE_LIMIT:-}"
AFFORDANCE_WORKERS="${AFFORDANCE_WORKERS:-4}"

TRAIN_ANN="${TRAIN_ANN:-/datasets/MECCANO_active_objects_annotations/instances_meccano_train.json}"
VAL_ANN="${VAL_ANN:-/datasets/MECCANO_active_objects_annotations/instances_meccano_val.json}"
TEST_ANN="${TEST_ANN:-/datasets/MECCANO_active_objects_annotations/instances_meccano_test.json}"
ANNOTATIONS_DIR="${ANNOTATIONS_DIR:-/datasets/MECCANO_active_objects_annotations}"

TRAIN_CSV="${TRAIN_CSV:-/datasets/MECCANO_action_annotations/MECCANO_train_actions.csv}"
VAL_CSV="${VAL_CSV:-/datasets/MECCANO_action_annotations/MECCANO_val_actions.csv}"
TEST_CSV="${TEST_CSV:-/datasets/MECCANO_action_annotations/MECCANO_test_actions.csv}"

mkdir -p "${LOG_DIR}"

{
  echo "timestamp,run_name,frames,affordance_type,fusion,object_pooling,seed,best_val,top1,top5,log_path"
} > "${SUMMARY_CSV}"

touch "${COMMANDS_TXT}"

run_logged() {
  local name="$1"
  shift
  local log_path="${LOG_DIR}/${name}.log"

  echo
  echo "=================================================="
  echo "Running: ${name}"
  echo "Log: ${log_path}"
  echo "Command: $*"
  echo "=================================================="

  printf '%s\n' "$*" >> "${COMMANDS_TXT}"

  (
    cd "${REPO_ROOT}"
    "$@"
  ) | tee "${log_path}"
}

extract_metric() {
  local log_path="$1"
  local pattern="$2"
  local field="$3"
  local value

  value="$(grep -F "${pattern}" "${log_path}" | tail -n 1 | awk -v idx="${field}" '{print $idx}' | tr -d '%' || true)"
  printf '%s' "${value}"
}

extract_best_val() {
  local log_path="$1"
  local value

  value="$(grep -F "Best model (val=" "${log_path}" | tail -n 1 | awk -F'val=|%' '{print $2}' || true)"
  printf '%s' "${value}"
}

append_summary_row() {
  local summary_name="$1"
  local frames="$2"
  local affordance_type="$3"
  local fusion="$4"
  local object_pooling="$5"
  local seed="$6"
  local log_name="${summary_name}_seed${seed}"
  local log_path="${LOG_DIR}/${log_name}.log"

  local best_val
  local top1
  local top5
  local precision
  local recall
  local f1

  best_val="$(extract_best_val "${log_path}")"
  top1="$(extract_metric "${log_path}" "Top-1 Accuracy:" 3)"
  top5="$(extract_metric "${log_path}" "Top-5 Accuracy:" 3)"

  {
    printf '%s,' "${TIMESTAMP}"
    printf '%s,' "${summary_name}"
    printf '%s,' "${frames}"
    printf '%s,' "${affordance_type}"
    printf '%s,' "${fusion}"
    printf '%s,' "${object_pooling}"
    printf '%s,' "${seed}"
    printf '%s,' "${best_val}"
    printf '%s,' "${top1}"
    printf '%s,' "${top5}"
    printf '%s\n' "${log_path}"
  } >> "${SUMMARY_CSV}"
}

run_mlp_experiment() {
  local name="$1"
  local frames="$2"
  local affordance_type="$3"
  local fusion="$4"
  local object_pooling="$5"
  local seed

  for seed in ${SEEDS}; do
    local seeded_name="${name}_seed${seed}"
    local cmd=(
      "${PYTHON_BIN}"
      "mlp.py"
      "--frames" "${frames}"
      "--affordance-type" "${affordance_type}"
      "--fusion" "${fusion}"
      "--seed" "${seed}"
    )

    if [[ "${object_pooling}" != "mean" ]]; then
      cmd+=("--object-pooling" "${object_pooling}")
    fi

    run_logged "${seeded_name}" "${cmd[@]}"
    append_summary_row "${name}" "${frames}" "${affordance_type}" "${fusion}" "${object_pooling}" "${seed}"
  done
}

build_aggregate_summary() {
  "${PYTHON_BIN}" - "${SUMMARY_CSV}" "${SUMMARY_ALL_SEEDS_CSV}" <<'PY'
import csv
import math
import sys
from collections import defaultdict

summary_csv = sys.argv[1]
summary_all_csv = sys.argv[2]

metric_names = ["best_val", "top1", "top5"]
groups = defaultdict(list)

with open(summary_csv, newline="", encoding="utf-8") as handle:
    reader = csv.DictReader(handle)
    for row in reader:
        key = (row["run_name"], row["frames"], row["affordance_type"], row["fusion"], row["object_pooling"])
        groups[key].append(row)

def mean(values):
    return sum(values) / len(values) if values else float("nan")

def std(values):
    if not values:
        return float("nan")
    mu = mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / len(values))

with open(summary_all_csv, "w", newline="", encoding="utf-8") as handle:
    fieldnames = [
        "run_name",
        "frames",
        "affordance_type",
        "fusion",
        "object_pooling",
        "num_seeds",
    ]
    for metric in metric_names:
        fieldnames.append(f"{metric}_mean")
        fieldnames.append(f"{metric}_std")

    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()

    for key in sorted(groups):
        rows = groups[key]
        out = {
            "run_name": key[0],
            "frames": key[1],
            "affordance_type": key[2],
            "fusion": key[3],
            "object_pooling": key[4],
            "num_seeds": len(rows),
        }
        for metric in metric_names:
            values = [float(row[metric]) for row in rows if row[metric]]
            out[f"{metric}_mean"] = f"{mean(values):.4f}"
            out[f"{metric}_std"] = f"{std(values):.4f}"
        writer.writerow(out)
PY
}

if [[ "${RUN_AFFORDANCES}" == "1" ]]; then
  affordance_cmd=(
    "${PYTHON_BIN}" affordances/generate_gemini_affordance_samples.py
    --annotations-dir "${ANNOTATIONS_DIR}"
    --output-dir "${AFFORDANCES_DIR}"
    --append-existing
    --workers "${AFFORDANCE_WORKERS}"
  )
  if [[ -n "${AFFORDANCE_VIDEO_ID}" ]]; then
    affordance_cmd+=(--video-id "${AFFORDANCE_VIDEO_ID}")
  fi
  if [[ -n "${AFFORDANCE_LIMIT}" ]]; then
    affordance_cmd+=(--limit "${AFFORDANCE_LIMIT}")
  fi
  run_logged "generate_affordance_embeddings" \
    "${affordance_cmd[@]}"
fi

if [[ "${RUN_EMBEDDINGS}" == "1" ]]; then
  embed_args=()
  if [[ "${AFFORDANCE_TYPES}" != "none" ]]; then
    embed_args+=("--affordances-dir" "${AFFORDANCES_DIR}")
  fi

  run_logged "embed_train" \
    "${PYTHON_BIN}" generate_embeddings/embed_action_segments.py \
    --ann-path "${TRAIN_ANN}" \
    --actions-csv "${TRAIN_CSV}" \
    --frames "${FRAMES}" \
    "${embed_args[@]}"

  run_logged "embed_val" \
    "${PYTHON_BIN}" generate_embeddings/embed_action_segments.py \
    --ann-path "${VAL_ANN}" \
    --actions-csv "${VAL_CSV}" \
    --frames "${FRAMES}" \
    "${embed_args[@]}"

  run_logged "embed_test" \
    "${PYTHON_BIN}" generate_embeddings/embed_action_segments.py \
    --ann-path "${TEST_ANN}" \
    --actions-csv "${TEST_CSV}" \
    --frames "${FRAMES}" \
    "${embed_args[@]}"
fi

if [[ "${RUN_FUSE}" == "1" ]]; then
  for affordance_type in ${AFFORDANCE_TYPES}; do
    run_logged "fuse_segment_objects_${affordance_type}" \
      "${PYTHON_BIN}" generate_embeddings/fuse_video_object_embeddings.py \
      --fusion concat \
      --frames "${FRAMES}" \
      --affordance-type "${affordance_type}"
  done
fi

if [[ "${RUN_MLP}" == "1" ]]; then
  for affordance_type in ${AFFORDANCE_TYPES}; do
    run_mlp_experiment "video_only_${affordance_type}" "${FRAMES}" "${affordance_type}" "video" "mean"
    run_mlp_experiment "objects_only_${affordance_type}" "${FRAMES}" "${affordance_type}" "objects" "mean"
    run_mlp_experiment "concat_${affordance_type}" "${FRAMES}" "${affordance_type}" "concat" "mean"
    run_mlp_experiment "sum_${affordance_type}" "${FRAMES}" "${affordance_type}" "sum" "mean"
    run_mlp_experiment "average_${affordance_type}" "${FRAMES}" "${affordance_type}" "average" "mean"
    run_mlp_experiment "product_${affordance_type}" "${FRAMES}" "${affordance_type}" "product" "mean"
    run_mlp_experiment "weighted_sum_${affordance_type}" "${FRAMES}" "${affordance_type}" "weighted_sum" "mean"

    run_mlp_experiment "intra_attention_concat_${affordance_type}" "${FRAMES}" "${affordance_type}" "concat" "self_attention"
    run_mlp_experiment "intra_attention_sum_${affordance_type}" "${FRAMES}" "${affordance_type}" "sum" "self_attention"
    run_mlp_experiment "intra_attention_average_${affordance_type}" "${FRAMES}" "${affordance_type}" "average" "self_attention"
    run_mlp_experiment "intra_attention_product_${affordance_type}" "${FRAMES}" "${affordance_type}" "product" "self_attention"
    run_mlp_experiment "intra_attention_weighted_sum_${affordance_type}" "${FRAMES}" "${affordance_type}" "weighted_sum" "self_attention"

    run_mlp_experiment "full_self_attention_${affordance_type}" "${FRAMES}" "${affordance_type}" "self_attention" "self_attention"
  done

  if [[ "${RUN_AFFORDANCES}" == "0" ]]; then
    run_mlp_experiment "video" "${FRAMES}"  "video" "mean"
    run_mlp_experiment "objects" "${FRAMES}"  "objects" "mean"
    run_mlp_experiment "concat" "${FRAMES}" "concat" "mean"
    run_mlp_experiment "sum" "${FRAMES}" "sum" "mean"
    run_mlp_experiment "average" "${FRAMES}" "average" "mean"
    run_mlp_experiment "product" "${FRAMES}" "product" "mean"
    run_mlp_experiment "weighted_sum" "${FRAMES}" "weighted_sum" "mean"

    run_mlp_experiment "intra_attention_concat" "${FRAMES}" "concat" "self_attention"
    run_mlp_experiment "intra_attention_sum" "${FRAMES}" "sum" "self_attention"
    run_mlp_experiment "intra_attention_average" "${FRAMES}" "average" "self_attention"
    run_mlp_experiment "intra_attention_product" "${FRAMES}" "product" "self_attention"
    run_mlp_experiment "intra_attention_weighted_sum" "${FRAMES}" "weighted_sum" "self_attention"

    run_mlp_experiment "full_self_attention" "${FRAMES}" "self_attention" "self_attention"

  fi
fi




build_aggregate_summary

echo
echo "Finished."
echo "Run root: ${RUN_ROOT}"
echo "Summary CSV: ${SUMMARY_CSV}"
echo "Summary all seeds CSV: ${SUMMARY_ALL_SEEDS_CSV}"
