set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${ROOT}/src:${ROOT}/../infer/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-VL-7B-Instruct}"
DATA_PATH="${DATA_PATH:?Set DATA_PATH to the Qwen-VL-Series-Finetune training data}"
IMAGE_FOLDER="${IMAGE_FOLDER:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/output/qwen2_5_vl_7b_flashpruner}"
NUM_GPUS="${NUM_GPUS:-8}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-4}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-$((GLOBAL_BATCH_SIZE / (PER_DEVICE_BATCH_SIZE * NUM_GPUS)))}"

EXTRA=()
if [[ -n "${PRUNER_CHECKPOINT:-}" ]]; then
  EXTRA+=(--pruner_checkpoint "${PRUNER_CHECKPOINT}")
fi
if [[ -n "${IMAGE_FOLDER}" ]]; then
  EXTRA+=(--image_folder "${IMAGE_FOLDER}")
fi

deepspeed "${ROOT}/src/train/train_sft.py" \
  --deepspeed "${ROOT}/scripts/zero3_offload.json" \
  --model_id "${MODEL_ID}" \
  --data_path "${DATA_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --freeze_vision_tower True \
  --freeze_llm True \
  --freeze_merger True \
  --use_liger_kernel False \
  --bf16 True \
  --fp16 False \
  --disable_flash_attn2 False \
  --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
  --num_train_epochs "${NUM_EPOCHS:-1}" \
  --learning_rate "${LEARNING_RATE:-5e-5}" \
  --weight_decay "${WEIGHT_DECAY:-0}" \
  --warmup_ratio "${WARMUP_RATIO:-0.03}" \
  --lr_scheduler_type cosine \
  --logging_steps "${LOGGING_STEPS:-10}" \
  --save_strategy steps \
  --save_steps "${SAVE_STEPS:-500}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT:-3}" \
  --tf32 True \
  --gradient_checkpointing True \
  --report_to none \
  --lazy_preprocess True \
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-4}" \
  "${EXTRA[@]}" \
  "$@"
