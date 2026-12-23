set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
PRUNER_CHECKPOINT="${PRUNER_CHECKPOINT:-${ROOT}/../OPD/output/qwen2_5_vl_7b_flashpruner_opd/pruner.pt}"

python -m flashpruner.cli \
  --model_path "${MODEL_PATH}" \
  --pruner_checkpoint "${PRUNER_CHECKPOINT}" \
  --retention_ratio "${RETENTION_RATIO:-0.10}" \
  --gamma "${GAMMA:-6}" \
  --early_exit_layers "${EXIT_LAYERS:-7}" \
  "$@"
