#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors.torch import load_file, save_file

PROCESSOR_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)
THINKER_ARCHITECTURE = "Qwen2_5OmniThinkerForConditionalGeneration"
PREFIX = "thinker."


def build_config(source: Path) -> dict:
    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") == "qwen2_5_omni_thinker":
        thinker = dict(config)
    else:
        thinker = dict(config["thinker_config"])
    thinker.pop("_name_or_path", None)
    thinker["architectures"] = [THINKER_ARCHITECTURE]
    thinker["model_type"] = "qwen2_5_omni_thinker"
    thinker.setdefault("use_cache", True)
    thinker.setdefault(
        "vocab_size",
        config.get("thinker_config", {}).get("text_config", {}).get("vocab_size"),
    )
    thinker["vocab_size"] = thinker["vocab_size"] or thinker["text_config"]["vocab_size"]
    return thinker


def convert_weights(source: Path, destination: Path) -> None:
    index_path = source / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Checkpoint index not found: {index_path}")
    index = json.loads(index_path.read_text())
    weight_map = index["weight_map"]
    shards = sorted(set(weight_map.values()))

    new_map = {}
    for name in shards:
        tensors = load_file(str(source / name))
        renamed = {
            (key[len(PREFIX):] if key.startswith(PREFIX) else key): value
            for key, value in tensors.items()
        }
        save_file(renamed, str(destination / name), metadata={"format": "pt"})
        for key in tensors:
            new_key = key[len(PREFIX):] if key.startswith(PREFIX) else key
            new_map[new_key] = name
        del tensors, renamed

    total = sum((destination / name).stat().st_size for name in shards)
    (destination / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": new_map}, indent=2) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source = args.source.resolve()
    destination = args.out.resolve()
    if destination.exists() and any(destination.glob("*.safetensors")) and not args.force:
        return
    destination.mkdir(parents=True, exist_ok=True)

    config = build_config(source)
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in PROCESSOR_FILES:
        origin = source / name
        if not origin.is_file():
            continue
        target = destination / name
        if target.is_symlink() or target.exists():
            target.unlink()
        target.symlink_to(origin)

    convert_weights(source, destination)


if __name__ == "__main__":
    main()
