#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable not found: $PYTHON_BIN" >&2
    exit 1
fi

MODEL_PATH="${MODEL_PATH:-$CODE_DIR/outputs/opsd}"
TRAIN_DATA="${TRAIN_DATA:-${1:-$CODE_DIR/../grpo_all.jsonl}}"
TRAIN_DATA="$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$TRAIN_DATA")"
OUTPUT_DIR="${OUTPUT_DIR:-$CODE_DIR/outputs/grpo}"
DATA_CONFIG="${DATA_CONFIG:-$CODE_DIR/configs/grpo_data.yaml}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-$CODE_DIR/configs/zero3_grpo.json}"
RUBRIC_EMBEDDER_PATH="${RUBRIC_EMBEDDER_PATH:-Qwen/Qwen3-Embedding-0.6B}"
RUBRIC_EMB_PATH="${RUBRIC_EMB_PATH:-$CODE_DIR/outputs/rl_rubric_embeddings.pt}"

if [[ ! -f "$TRAIN_DATA" ]]; then
    echo "GRPO dataset not found: $TRAIN_DATA" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
GPUS_PER_NODE="${GPUS_PER_NODE:-${#GPU_IDS[@]}}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-16666}"

export TRAIN_DATA RUBRIC_EMBEDDER_PATH RUBRIC_EMB_PATH
export EMOTION_WHEEL_DIR="${EMOTION_WHEEL_DIR:-$CODE_DIR/assets/emotion_wheel}"
export PYTHONPATH="$CODE_DIR/grpo:$CODE_DIR/grpo/affect_r1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

POLICY_MODEL_PATH="$MODEL_PATH"
if [[ "${DRY_RUN:-0}" != "1" && -f "$MODEL_PATH/config.json" ]]; then
    MODEL_TYPE="$("$PYTHON_BIN" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("model_type", ""))' "$MODEL_PATH/config.json")"
    if [[ "$MODEL_TYPE" != "qwen2_5_omni_thinker" ]]; then
        THINKER_DIR="${THINKER_DIR:-$OUTPUT_DIR/initial_policy_thinker}"
        "$PYTHON_BIN" "$CODE_DIR/grpo/convert_thinker.py" --source "$MODEL_PATH" --out "$THINKER_DIR"
        POLICY_MODEL_PATH="$THINKER_DIR"
    fi
fi
REFERENCE_MODEL_PATH="${REFERENCE_MODEL_PATH:-$POLICY_MODEL_PATH}"

REWARD_FUNCS=(
    affect_reward.emotion_wheel_reward
    affect_reward.format_reward
    affect_reward.rubric_perc_reward_with_matrices
    affect_reward.rubric_coh_reward
)
REWARD_WEIGHTS=(1.0 0.1 0.5 0.5)

COMMAND=(
    "$PYTHON_BIN" -m torch.distributed.run
    --nproc_per_node "$GPUS_PER_NODE"
    --nnodes 1
    --node_rank 0
    --master_addr "$MASTER_ADDR"
    --master_port "$MASTER_PORT"
    "$CODE_DIR/grpo/open_r1/grpo_qwenomni.py"
    --deepspeed "$DEEPSPEED_CONFIG"
    --output_dir "$OUTPUT_DIR"
    --model_name_or_path "$POLICY_MODEL_PATH"
    --reference_model_name_or_path "$REFERENCE_MODEL_PATH"
    --dataset_name "$DATA_CONFIG"
    --learning_rate "${LEARNING_RATE:-2e-6}"
    --beta "${BETA:-0.04}"
    --epsilon "${EPSILON:-0.2}"
    --max_prompt_length "${MAX_PROMPT_LENGTH:-2048}"
    --max_completion_length "${MAX_COMPLETION_LENGTH:-1024}"
    --num_generations "${NUM_GENERATIONS:-4}"
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE:-4}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}"
    --freeze_vision_modules true
    --logging_steps 1
    --bf16
    --torch_dtype bfloat16
    --data_seed 42
    --report_to "${REPORT_TO:-none}"
    --scale_rewards false
    --reward_funcs "${REWARD_FUNCS[@]}"
    --reward_weights "${REWARD_WEIGHTS[@]}"
    --use_audio_in_video true
    --gradient_checkpointing true
    --log_completions true
    --attn_implementation flash_attention_2
    --num_train_epochs "${NUM_TRAIN_EPOCHS:-1}"
    --max_steps "${MAX_STEPS:--1}"
    --run_name "${RUN_NAME:-egscd_grpo}"
    --save_steps "${SAVE_STEPS:-500}"
    --save_strategy steps
    --save_total_limit "${SAVE_TOTAL_LIMIT:-2}"
    --save_final_model true
    --save_only_model false
    --max_grad_norm 1.0
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-1}"
    --optim adamw_torch
    --omni_perception_enabled false
)

if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
    COMMAND+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "$OUTPUT_DIR"
exec "${COMMAND[@]}"
