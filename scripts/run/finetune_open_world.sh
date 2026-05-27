#!/bin/bash
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "Usage: bash scripts/run/finetune_open_world.sh <num_gpus> <task_config> [hydra overrides ...]"
  echo "Example: bash scripts/run/finetune_open_world.sh 1 real/g0plus_r1lite_finetune model.batch_size=2"
  exit 1
fi

NUM_GPU=$1
TASK_CONFIG=$2
shift 2

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd -P)
WORKSPACE_ROOT=$(cd "$REPO_ROOT/../.." && pwd -P)

DATA_ROOT=${GALAXEA_OPEN_WORLD_DATA_ROOT:-$WORKSPACE_ROOT/data/lerobot_extracted}
FILTER_REGEX=${GALAXEA_DATASET_FILTER_REGEX:-}
MAX_DATASETS=${GALAXEA_MAX_DATASETS:-0}
LOGGER_TYPE=${GALAXEA_LOGGER_TYPE:-none}

if [ ! -d "$DATA_ROOT" ]; then
  echo "Dataset root not found: $DATA_ROOT" >&2
  echo "Set GALAXEA_OPEN_WORLD_DATA_ROOT to your extracted LeRobot dataset directory." >&2
  exit 1
fi

export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$WORKSPACE_ROOT/data/.cache/huggingface}"
export GALAXEA_FM_OUTPUT_DIR="${GALAXEA_FM_OUTPUT_DIR:-$REPO_ROOT/outputs}"
export GALAXEA_FM_DATASET_STATS_CACHE_DIR="${GALAXEA_FM_DATASET_STATS_CACHE_DIR:-$REPO_ROOT/outputs/dataset_stats}"

declare -a DATASET_DIRS=()
while IFS= read -r candidate_dir; do
  if [ ! -f "$candidate_dir/meta/info.json" ]; then
    continue
  fi

  dataset_name=$(basename "$candidate_dir")
  if [ -n "$FILTER_REGEX" ] && [[ ! "$dataset_name" =~ $FILTER_REGEX ]]; then
    continue
  fi

  DATASET_DIRS+=("$candidate_dir")

  if [ "$MAX_DATASETS" -gt 0 ] && [ "${#DATASET_DIRS[@]}" -ge "$MAX_DATASETS" ]; then
    break
  fi
done < <(find "$DATA_ROOT" -mindepth 1 -maxdepth 1 -type d | sort)

if [ "${#DATASET_DIRS[@]}" -eq 0 ]; then
  echo "No valid dataset directories were found under: $DATA_ROOT" >&2
  echo "Expected each dataset directory to contain meta/info.json" >&2
  exit 1
fi

DATASET_DIRS_OVERRIDE="["
for dataset_dir in "${DATASET_DIRS[@]}"; do
  escaped_path=${dataset_dir//\\/\\\\}
  escaped_path=${escaped_path//\"/\\\"}
  DATASET_DIRS_OVERRIDE+="\"${escaped_path}\","
done
DATASET_DIRS_OVERRIDE="${DATASET_DIRS_OVERRIDE%,}]"

echo "Using ${#DATASET_DIRS[@]} extracted datasets from $DATA_ROOT"
if [ -n "$FILTER_REGEX" ]; then
  echo "Applied dataset filter regex: $FILTER_REGEX"
fi
echo "Outputs will be written to: $GALAXEA_FM_OUTPUT_DIR"
echo "Dataset stats cache: $GALAXEA_FM_DATASET_STATS_CACHE_DIR"

declare -a CMD=(
  bash "$SCRIPT_DIR/finetune.sh"
  "$NUM_GPU"
  "$TASK_CONFIG"
  "logger.type=${LOGGER_TYPE}"
  "data.dataset.dataset_dirs=${DATASET_DIRS_OVERRIDE}"
  "$@"
)

if [ "${GALAXEA_DRY_RUN:-0}" = "1" ]; then
  printf 'Dry run command:\n  %q' "${CMD[0]}"
  for ((i = 1; i < ${#CMD[@]}; ++i)); do
    printf ' %q' "${CMD[i]}"
  done
  printf '\n'
  exit 0
fi

mkdir -p \
  "$HF_DATASETS_CACHE" \
  "$GALAXEA_FM_OUTPUT_DIR" \
  "$GALAXEA_FM_DATASET_STATS_CACHE_DIR"

"${CMD[@]}"
