#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable not found: $PYTHON_BIN" >&2
    exit 1
fi

MODEL_PATH="${MODEL_PATH:-$CODE_DIR/outputs/sft}"
EVIDENCE_OPSD_JSONL="${EVIDENCE_OPSD_JSONL:-${1:-$CODE_DIR/../opsd_all.jsonl}}"
EVIDENCE_OPSD_JSONL="$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$EVIDENCE_OPSD_JSONL")"
OUTPUT_DIR="${OUTPUT_DIR:-$CODE_DIR/outputs/opsd}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-$CODE_DIR/configs/zero3_gpu.json}"
OPSD_SYSTEM_PROMPT="${OPSD_SYSTEM_PROMPT:-$CODE_DIR/prompts/student_system.txt}"
REWARD_PLUGIN="${REWARD_PLUGIN:-$CODE_DIR/plugins/emotion_wheel_reward.py}"

if [[ ! -f "$EVIDENCE_OPSD_JSONL" ]]; then
    echo "OPSD dataset not found: $EVIDENCE_OPSD_JSONL" >&2
    exit 1
fi
if [[ ! -f "$DEEPSPEED_CONFIG" ]]; then
    echo "DeepSpeed config not found: $DEEPSPEED_CONFIG" >&2
    exit 1
fi

export EVIDENCE_OPSD_JSONL
export PYTHONPATH="$CODE_DIR/ms-swift:$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${#GPU_IDS[@]}}"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-3}"
export OPSD_CPU_THREADS="${OPSD_CPU_THREADS:-$OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export OPSD_PARTITIONED_EMA="${OPSD_PARTITIONED_EMA:-1}"
export OPSD_COMPACT_EMA_COPY="${OPSD_COMPACT_EMA_COPY:-1}"
export OPSD_PARALLEL_EMA="${OPSD_PARALLEL_EMA:-1}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
export ENABLE_AUDIO_OUTPUT=0
export ENABLE_TALKER=False
export USE_AUDIO_IN_VIDEO=False
export MAX_PIXELS="${MAX_PIXELS:-200704}"
export FPS="${FPS:-2.0}"
export FPS_MIN_FRAMES="${FPS_MIN_FRAMES:-4}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-16}"
export OPSD_SCHEDULE_STEPS="${OPSD_SCHEDULE_STEPS:-2620}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29567}"
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE SWIFT_SINGLE_DEVICE_MODE

EXTRA_ARGS=()
MAX_STEPS="${MAX_STEPS-1310}"
if [[ -n "$MAX_STEPS" ]]; then
    EXTRA_ARGS+=(--max_steps "$MAX_STEPS")
fi
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
    EXTRA_ARGS+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi

REWARD_ARGS=(--reward_training_weight 0)
if [[ "${REWARD_TRAINING_WEIGHT:-1.0}" != "0" ]]; then
    REWARD_ARGS=(
        --external_plugins "$REWARD_PLUGIN"
        --reward_funcs think_emotion_wheel
        --reward_weights 1
        --reward_training_weight "${REWARD_TRAINING_WEIGHT:-1.0}"
        --reward_baseline_type batch_mean
        --scale_rewards batch
    )
fi

VLLM_ARGS=(--use_vllm false)
if [[ "${USE_VLLM:-true}" == "true" ]]; then
    VLLM_ARGS=(
        --use_vllm true
        --vllm_mode colocate
        --vllm_tensor_parallel_size 1
        --vllm_gpu_memory_utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.35}"
        --vllm_max_model_len "${VLLM_MAX_MODEL_LEN:-32768}"
        --vllm_max_num_seqs "${VLLM_MAX_NUM_SEQS:-4}"
        --vllm_enforce_eager "${VLLM_ENFORCE_EAGER:-false}"
        --vllm_enable_prefix_caching false
        --vllm_limit_mm_per_prompt '{"image":0,"video":1,"audio":1}'
        --vllm_engine_kwargs '{"max_num_batched_tokens":32768,"enable_chunked_prefill":false,"compilation_config":{"cudagraph_capture_sizes":[1,2,4]}}'
        --sleep_level 2
        --move_model_batches 8
        --offload_model false
        --offload_optimizer false
    )
fi

COMMAND=(
    "$PYTHON_BIN" -m torch.distributed.run
    --nproc_per_node "$NPROC_PER_NODE"
    --master_addr "$MASTER_ADDR"
    --master_port "$MASTER_PORT"
    -m swift.cli.rlhf
    --rlhf_type opsd
    --opsd_prompt_mode "${OPSD_PROMPT_MODE:-evidence_correction}"
    --model "$MODEL_PATH"
    --model_type qwen2_5_omni
    --custom_register_path "$CODE_DIR/data/dataset_opsd.py"
    --dataset EGSC_OPSD
    --load_from_cache_file false
    --split_dataset_ratio 0
    --dataset_num_proc 1
    --strict true
    --remove_unused_columns true
    --system "$OPSD_SYSTEM_PROMPT"
    --loss_scale default
    --reason_first false
    --fixed_teacher false
    --use_ema_teacher true
    --ema_decay "${EMA_DECAY:-0.999}"
    --uopsd_enabled false
    "${REWARD_ARGS[@]}"
    --lmbda 1
    --beta 0.5
    --temperature 1
    --use_tinker_loss false
    --use_liger_kernel false
    --opsd_batch_rollouts "${OPSD_BATCH_ROLLOUTS:-true}"
    --ds3_gather_for_generation true
    --train_type full
    --freeze_vit true
    --torch_dtype bfloat16
    --attn_impl "${ATTN_IMPL:-flash_attn}"
    --deepspeed "$DEEPSPEED_CONFIG"
    --per_device_train_batch_size "${TRAIN_MICRO_BATCH_SIZE:-2}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}"
    --gradient_checkpointing true
    --num_train_epochs "${NUM_TRAIN_EPOCHS:-1}"
    --learning_rate "${LEARNING_RATE:-1e-6}"
    --warmup_ratio "${WARMUP_RATIO:-0.05}"
    --max_length "${MAX_LENGTH:-24000}"
    --max_completion_length "${MAX_COMPLETION_LENGTH:-1024}"
    --truncation_strategy delete
    --dataloader_num_workers 0
    --dataloader_pin_memory false
    --dataloader_persistent_workers false
    --dataset_shuffle true
    --train_dataloader_shuffle true
    --seed 42
    --save_strategy "${SAVE_STRATEGY:-steps}"
    --save_steps "${SAVE_STEPS:-100}"
    --save_total_limit "${SAVE_TOTAL_LIMIT:-2}"
    --logging_steps 1
    --output_dir "$OUTPUT_DIR"
    --add_version false
    --log_completions true
    --report_to "${REPORT_TO:-none}"
    "${VLLM_ARGS[@]}"
    "${EXTRA_ARGS[@]}"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "$OUTPUT_DIR"
exec "${COMMAND[@]}"
