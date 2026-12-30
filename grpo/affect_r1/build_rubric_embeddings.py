#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

CODE_DIR = Path(__file__).resolve().parents[2]


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    seq_len = attention_mask.sum(dim=1) - 1
    batch_idx = torch.arange(last_hidden_states.size(0), device=last_hidden_states.device)
    return last_hidden_states[batch_idx, seq_len]


def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def encode_phrases(
    phrases: List[str],
    tokenizer: AutoTokenizer,
    model: AutoModel,
    device: torch.device,
    max_length: int = 128,
) -> torch.Tensor:
    if not phrases:
        return torch.empty(0, model.config.hidden_size)
    inputs = tokenizer(
        phrases,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
        emb = last_token_pool(outputs.last_hidden_state, inputs["attention_mask"])
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb.cpu()


def build_rubric_db(
    data_path: str,
    tokenizer: AutoTokenizer,
    model: AutoModel,
    device: torch.device,
) -> Dict[str, Dict[str, torch.Tensor]]:
    db: Dict[str, Dict[str, torch.Tensor]] = {}
    for sample in tqdm(load_jsonl(data_path), desc="processing"):
        path = sample.get("path")
        clues = sample.get("extracted_clues") or {}
        if not path:
            continue
        visual = clues.get("visual_clues") or []
        audio = clues.get("audio_clues") or []
        logic = clues.get("reasoning_emotions") or []
        if not visual and not audio and not logic:
            continue
        db[path] = {
            "visual": encode_phrases(visual, tokenizer, model, device),
            "audio": encode_phrases(audio, tokenizer, model, device),
            "logic": encode_phrases(logic, tokenizer, model, device),
        }
    return db


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default=str(CODE_DIR.parent / "grpo_all.jsonl"))
    parser.add_argument("--embedder_path", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--output_path", type=str, default=str(CODE_DIR / "outputs" / "rl_rubric_embeddings.pt"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.embedder_path)
    tokenizer.padding_side = "left"
    model = AutoModel.from_pretrained(args.embedder_path).to(device)
    model.eval()

    db = build_rubric_db(args.data_path, tokenizer, model, device)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    torch.save(db, args.output_path)
    print(f"Saved rubric embeddings to {args.output_path}, samples={len(db)}")


if __name__ == "__main__":
    main()
