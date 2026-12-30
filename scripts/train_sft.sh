#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable not found: $PYTHON_BIN" >&2
    exit 1
fi

DATASET_JSONL="${DATASET_JSONL:-${1:-$CODE_DIR/../sft.jsonl}}"
DATASET_JSONL="$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$DATASET_JSONL")"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Omni-3B}"
OUTPUT_DIR="${OUTPUT_DIR:-$CODE_DIR/outputs/sft}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-$CODE_DIR/configs/zero3_gpu.json}"

export PYTHONPATH="$CODE_DIR/ms-swift:$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export ENABLE_AUDIO_OUTPUT=0
export ENABLE_TALKER=False
export USE_AUDIO_IN_VIDEO=False
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MAX_PIXELS="${MAX_PIXELS:-200704}"
export FPS="${FPS:-2.0}"
export FPS_MIN_FRAMES="${FPS_MIN_FRAMES:-4}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-16}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29561}"
unset SWIFT_SINGLE_DEVICE_MODE RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE VLLM_PLUGINS

IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
NPROC_PER_NODE="${NPROC_PER_NODE:-${#GPU_IDS[@]}}"
export NPROC_PER_NODE

if [[ -z "${GRADIENT_ACCUMULATION_STEPS:-}" ]]; then
    if (( 16 % NPROC_PER_NODE == 0 )); then
        GRADIENT_ACCUMULATION_STEPS="$((16 / NPROC_PER_NODE))"
    else
        GRADIENT_ACCUMULATION_STEPS="2"
    fi
fi

if [[ ! -f "$DATASET_JSONL" ]]; then
    echo "SFT dataset not found: $DATASET_JSONL" >&2
    exit 1
fi
if [[ ! -f "$DEEPSPEED_CONFIG" ]]; then
    echo "DeepSpeed config not found: $DEEPSPEED_CONFIG" >&2
    exit 1
fi

COMMAND=(
    "$PYTHON_BIN" -m torch.distributed.run
    "--nproc_per_node=$NPROC_PER_NODE"
    --nnodes=1
    --node_rank=0
    "--master_addr=$MASTER_ADDR"
    "--master_port=$MASTER_PORT"
    -m swift.cli.sft
    --model "$MODEL_PATH"
    --dataset "$DATASET_JSONL"
    --output_dir "$OUTPUT_DIR"
    --train_type full
    --freeze_vit true
    --torch_dtype bfloat16
    --loss_scale "${LOSS_SCALE:-default}"
    --remove_unused_columns false
    --strict true
    --load_from_cache_file false
    --streaming false
    --split_dataset_ratio "${SPLIT_DATASET_RATIO:-0}"
    --dataset_shuffle true
    --train_dataloader_shuffle true
    --num_train_epochs "${NUM_TRAIN_EPOCHS:-2}"
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS"
    --learning_rate "${LEARNING_RATE:-2e-5}"
    --warmup_ratio "${WARMUP_RATIO:-0.05}"
    --gradient_checkpointing true
    --deepspeed "$DEEPSPEED_CONFIG"
    --save_steps "${SAVE_STEPS:-100}"
    --save_total_limit "${SAVE_TOTAL_LIMIT:-2}"
    --logging_steps 1
    --max_length "${MAX_LENGTH:-24000}"
    --truncation_strategy delete
    --attn_impl "${ATTN_IMPL:-flash_attn}"
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-0}"
    --dataset_num_proc "${DATASET_NUM_PROC:-1}"
    --report_to "${REPORT_TO:-none}"
)

if [[ -n "${MAX_STEPS:-}" ]]; then
    COMMAND+=(--max_steps "$MAX_STEPS")
fi
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
    COMMAND+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT" --resume_only_model false --add_version false)
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "$OUTPUT_DIR"
exec "${COMMAND[@]}"
