#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${SCRIPT_DIR}/lmms-eval:${REPO_ROOT}/infer/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

: "${MODEL_PATH:=Qwen/Qwen2.5-VL-7B-Instruct}"
: "${PRUNER_CHECKPOINT:?Set PRUNER_CHECKPOINT to the FlashPruner checkpoint path}"
: "${RETENTION_RATIO:=0.10}"
: "${GAMMA:=6}"
: "${EXIT_LAYERS:=7}"
: "${DEVICE:=cuda}"
: "${DTYPE:=bfloat16}"
: "${ATTENTION:=sdpa}"

MODEL_ARGS="pretrained=${MODEL_PATH},pruner_checkpoint=${PRUNER_CHECKPOINT}"
MODEL_ARGS+=",retention_ratio=${RETENTION_RATIO},gamma=${GAMMA}"
MODEL_ARGS+=",early_exit_layers=${EXIT_LAYERS},device=${DEVICE}"
MODEL_ARGS+=",dtype=${DTYPE},attn_implementation=${ATTENTION}"

exec python -m lmms_eval \
  --model flashpruner_qwen2_5_vl \
  --model_args "${MODEL_ARGS}" \
  --batch_size 1 \
  "$@"
