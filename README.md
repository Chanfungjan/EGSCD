# EGSCD

Constructed data can be found in https://huggingface.co/datasets/Chinnhoukinn/EGSCD.

## Setup

```bash
bash install.sh
```

## Training

Stage 1 (SFT):

```bash
MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
DATASET_JSONL=../sft.jsonl \
OUTPUT_DIR=outputs/sft \
bash scripts/train_sft.sh
```

Stage 2 (OPSD):

```bash
MODEL_PATH=outputs/sft/checkpoint-626 \
EVIDENCE_OPSD_JSONL=../opsd_all.jsonl \
OUTPUT_DIR=outputs/opsd \
bash scripts/train_opsd.sh
```

Stage 3 (Optional GRPO):

```bash
python grpo/affect_r1/build_rubric_embeddings.py \
  --data_path ../grpo_all.jsonl \
  --embedder_path Qwen/Qwen3-Embedding-0.6B \
  --output_path outputs/rl_rubric_embeddings.pt

MODEL_PATH=outputs/opsd/checkpoint-1310 \
TRAIN_DATA=../grpo_all.jsonl \
RUBRIC_EMB_PATH=outputs/rl_rubric_embeddings.pt \
OUTPUT_DIR=outputs/grpo \
bash scripts/train_grpo.sh
```
