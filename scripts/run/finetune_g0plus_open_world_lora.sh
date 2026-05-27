#!/bin/bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/run/finetune_g0plus_open_world_lora.sh <num_gpus> [hydra overrides ...]"
  echo "Required env vars:"
  echo "  GALAXEA_G0PLUS_CKPT=/path/to/G0Plus_260202"
  echo "  GALAXEA_PALIGEMMA_PATH=/path/to/google/paligemma-3b-pt-224"
  exit 1
fi

NUM_GPU=$1
shift

: "${GALAXEA_G0PLUS_CKPT:?Set GALAXEA_G0PLUS_CKPT to the G0Plus fine-tuning checkpoint directory.}"
: "${GALAXEA_PALIGEMMA_PATH:?Set GALAXEA_PALIGEMMA_PATH to the local PaliGemma checkpoint directory.}"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)

RESOLVED_CKPT_PATH="$GALAXEA_G0PLUS_CKPT"
declare -a CKPT_FORMAT_OVERRIDES=()

if [ -d "$GALAXEA_G0PLUS_CKPT" ] && [ -f "$GALAXEA_G0PLUS_CKPT/model.pt" ]; then
  RESOLVED_CKPT_PATH="$GALAXEA_G0PLUS_CKPT"
elif [ -d "$GALAXEA_G0PLUS_CKPT" ] && [ -f "$GALAXEA_G0PLUS_CKPT/checkpoints/model_state_dict.pt" ]; then
  RESOLVED_CKPT_PATH="$GALAXEA_G0PLUS_CKPT/checkpoints/model_state_dict.pt"
  CKPT_FORMAT_OVERRIDES+=("load_legacy_checkpoint=true")
elif [ -d "$GALAXEA_G0PLUS_CKPT" ] && [ -f "$GALAXEA_G0PLUS_CKPT/model_state_dict.pt" ]; then
  RESOLVED_CKPT_PATH="$GALAXEA_G0PLUS_CKPT/model_state_dict.pt"
  CKPT_FORMAT_OVERRIDES+=("load_legacy_checkpoint=true")
elif [ -f "$GALAXEA_G0PLUS_CKPT" ]; then
  RESOLVED_CKPT_PATH="$GALAXEA_G0PLUS_CKPT"
  case "$RESOLVED_CKPT_PATH" in
    *.pt) CKPT_FORMAT_OVERRIDES+=("load_legacy_checkpoint=true") ;;
  esac
else
  echo "Could not resolve a supported checkpoint from GALAXEA_G0PLUS_CKPT=$GALAXEA_G0PLUS_CKPT" >&2
  echo "Expected one of:" >&2
  echo "  - <dir>/model.pt" >&2
  echo "  - <dir>/checkpoints/model_state_dict.pt" >&2
  echo "  - <dir>/model_state_dict.pt" >&2
  echo "  - a direct .pt checkpoint path" >&2
  exit 1
fi

declare -a OVERRIDES=(
  "model.pretrained_ckpt=${RESOLVED_CKPT_PATH}"
  "model.model_arch.pretrained_model_path=${GALAXEA_PALIGEMMA_PATH}"
  "model.model_arch.vla_training_strategy=action-expert-only"
  "+model.lora.enabled=true"
  "+model.lora.rank=${GALAXEA_LORA_RANK:-16}"
  "+model.lora.alpha=${GALAXEA_LORA_ALPHA:-32}"
  "+model.lora.dropout=${GALAXEA_LORA_DROPOUT:-0.05}"
)
OVERRIDES+=("${CKPT_FORMAT_OVERRIDES[@]}")

if [ -n "${GALAXEA_BATCH_SIZE:-}" ]; then
  OVERRIDES+=("model.batch_size=${GALAXEA_BATCH_SIZE}")
fi

if [ -n "${GALAXEA_MAX_EPOCHS:-}" ]; then
  OVERRIDES+=("model.max_epochs=${GALAXEA_MAX_EPOCHS}")
fi

bash "$SCRIPT_DIR/finetune_open_world.sh" \
  "$NUM_GPU" \
  "real/g0plus_r1lite_finetune" \
  "${OVERRIDES[@]}" \
  "$@"
