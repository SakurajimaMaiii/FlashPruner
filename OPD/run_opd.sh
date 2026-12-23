set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${ROOT}:${ROOT}/../infer/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
TEACHER_PATH="${TEACHER_PATH:-${MODEL_PATH}}"
DATA_PATH="${DATA_PATH:?Set DATA_PATH to the KDFlow multimodal training data}"
IMAGE_KEY="${IMAGE_KEY:-image}"
PRUNER_CHECKPOINT="${PRUNER_CHECKPOINT:?Set PRUNER_CHECKPOINT to the SFT pruner.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/output/qwen2_5_vl_7b_flashpruner_opd}"
NUM_GPUS="${NUM_GPUS:-8}"
ROLLOUT_NUM_ENGINES="${ROLLOUT_NUM_ENGINES:-8}"

if ! ray status >/dev/null 2>&1; then
  ray start --head --num-gpus "${NUM_GPUS}"
fi

OPTS=()
OPTS+=(--num_nodes 1)
OPTS+=(--num_gpus_per_node "${NUM_GPUS}")
OPTS+=(--backend fsdp2)
OPTS+=(--train_batch_size "${TRAIN_BATCH_SIZE:-64}")
OPTS+=(--micro_train_batch_size "${MICRO_TRAIN_BATCH_SIZE:-8}")
OPTS+=(--learning_rate "${LEARNING_RATE:-1e-6}")
OPTS+=(--lr_scheduler constant)
OPTS+=(--lr_warmup_ratio 0.0)
OPTS+=(--weight_decay 0.0)
OPTS+=(--adam_betas "(0.9, 0.98)")
OPTS+=(--max_norm 1.0)
OPTS+=(--num_epochs "${NUM_EPOCHS:-1}")
OPTS+=(--chunked_loss_size "${CHUNKED_LOSS_SIZE:-256}")
OPTS+=(--save_path "${OUTPUT_DIR}")
OPTS+=(--save_steps "${SAVE_STEPS:-50}")
OPTS+=(--save_training_state True)
OPTS+=(--bf16 True)
OPTS+=(--gradient_checkpointing True)
OPTS+=(--enable_sleep True)
OPTS+=(--student_name_or_path "${MODEL_PATH}")
OPTS+=(--teacher_name_or_path "${TEACHER_PATH}")
OPTS+=(--flashpruner_checkpoint "${PRUNER_CHECKPOINT}")
OPTS+=(--attn_implementation flash_attention_2)
OPTS+=(--rollout_batch_size "${ROLLOUT_BATCH_SIZE:-64}")
OPTS+=(--rollout_num_engines "${ROLLOUT_NUM_ENGINES}")
OPTS+=(--rollout_tp_size "${ROLLOUT_TP_SIZE:-1}")
OPTS+=(--rollout_mem_fraction_static "${ROLLOUT_MEM_FRACTION:-0.6}")
OPTS+=(--n_samples_per_prompt 1)
OPTS+=(--temperature "${ROLLOUT_TEMPERATURE:-0.8}")
OPTS+=(--top_p "${ROLLOUT_TOP_P:-0.95}")
OPTS+=(--generate_max_len "${ROLLOUT_MAX_NEW_TOKENS:-2048}")
OPTS+=(--rollout_flashpruner_retention_ratios "${RETENTION_RATIOS:-0.05,0.10,0.15,0.20}")
OPTS+=(--rollout_flashpruner_pooling_size 32)
OPTS+=(--rollout_flashpruner_window_size 16)
OPTS+=(--train_dataset_path "${DATA_PATH}")
OPTS+=(--max_len "${MAX_LEN:-8192}")
OPTS+=(--prompt_max_len 2048)
OPTS+=(--generate_max_len "${ROLLOUT_MAX_NEW_TOKENS:-2048}")
OPTS+=(--input_key conversations)
OPTS+=(--image_key "${IMAGE_KEY}")
OPTS+=(--apply_chat_template True)
OPTS+=(--packing_samples False)
OPTS+=(--kd_ratio 1.0)
OPTS+=(--kd_loss_fn kl)
OPTS+=(--kd_algorithm loft)
OPTS+=(--kd_temperature 1.0)
OPTS+=(--loft_early_exit_layers "${EXIT_LAYERS:-7}")
OPTS+=(--loft_early_exit_probability "${EXIT_PROBABILITY:-0.5}")
OPTS+=(--teacher_dp_size "${TEACHER_DP_SIZE:-2}")
OPTS+=(--teacher_tp_size "${TEACHER_TP_SIZE:-4}")
OPTS+=(--teacher_mem_fraction_static "${TEACHER_MEM_FRACTION:-0.6}")
OPTS+=(--logging_steps "${LOGGING_STEPS:-1}")
OPTS+=(--wandb_mode offline)
OPTS+=(--wandb_dir "${OUTPUT_DIR}")

python -m kdflow.cli.train_kd_on_policy "${OPTS[@]}" "$@"
