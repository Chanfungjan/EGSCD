from __future__ import annotations

from functools import lru_cache
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from swift.plugin import ORM, orms

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
DEFAULT_WHEEL_DIR = Path(__file__).resolve().parent.parent / "assets" / "emotion_wheel"


def _wheel_dir() -> Path:
    root = Path(os.environ.get("EMOTION_WHEEL_DIR", str(DEFAULT_WHEEL_DIR))).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Emotion wheel directory not found: {root}")
    return root


def _string_to_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    if text[0] == "[":
        text = text[1:]
    if text and text[-1] == "]":
        text = text[:-1]
    return [item.strip() for item in re.split(r"[\"',]", text) if item.strip() not in {"", ","}]


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value:
        first = value[0]
        return str(first.get("content") or "") if isinstance(first, dict) else str(first)
    if isinstance(value, dict):
        return str(value.get("content") or "")
    return str(value)


def extract_answer(text: str) -> str:
    match = ANSWER_RE.search(text or "")
    return match.group(1).strip() if match else (text or "").strip()


def _normalize_words(words: Iterable[str]) -> List[str]:
    return [token for word in words if (token := word.lower().strip())]


def _read_wheel_to_map(xlsx_path: Path) -> Dict[str, Dict[str, List[str]]]:
    store_map: Dict[str, Dict[str, List[str]]] = {}
    level1 = level2 = ""
    df = pd.read_excel(xlsx_path)
    for _, row in df.iterrows():
        if not pd.isna(row["level1"]):
            level1 = row["level1"]
        if not pd.isna(row["level2"]):
            level2 = row["level2"]
        if pd.isna(row["level3"]):
            continue
        l1 = str(level1).lower().strip()
        l2 = str(level2).lower().strip()
        l3 = str(row["level3"]).lower().strip()
        store_map.setdefault(l1, {}).setdefault(l2, []).append(l3)
    return store_map


@lru_cache(None)
def _format_mapping(wheel_root: str) -> Dict[str, List[str]]:
    df = pd.read_csv(Path(wheel_root) / "format.csv")
    mapping: Dict[str, List[str]] = {}
    for _, row in df.iterrows():
        name = str(row["name"]).lower().strip()
        mapping.setdefault(name, []).append(name)
        for fmt in _string_to_list(row["format"]):
            mapping.setdefault(fmt.lower().strip(), []).append(name)
    return mapping


@lru_cache(None)
def _synonym_mapping(wheel_root: str) -> Dict[str, List[str]]:
    df = pd.read_excel(Path(wheel_root) / "synonym.xlsx")
    mapping: Dict[str, List[str]] = {}
    for run_idx in range(1, 9):
        run_name = f"run{run_idx}"
        run_map: Dict[str, List[str]] = {}
        for _, row in df.iterrows():
            raw = str(row[f"word_{run_name}"]).strip().lower()
            run_map.setdefault(raw, []).append(raw)
            for syn in _string_to_list(row[f"synonym_{run_name}"]):
                run_map.setdefault(syn.strip().lower(), []).append(raw)
        for key, value in run_map.items():
            if key in mapping:
                mapping[key] = sorted(set(mapping[key] + value))
            else:
                mapping[key] = list(value)
    return mapping


@lru_cache(None)
def _wheel_level1_mapping(wheel_root: str, wheel: str) -> Dict[str, str]:
    wheel_map_raw = _read_wheel_to_map(Path(wheel_root) / f"{wheel}.xlsx")
    mapping: Dict[str, str] = {}
    for level1, group in wheel_map_raw.items():
        mapping[level1] = level1
        for level2, level3s in group.items():
            mapping[level2] = level1
            for level3 in level3s:
                mapping[level3] = level1
    return mapping


def _map_label(label: str, wheel: str, wheel_root: str) -> str:
    fmt = _format_mapping(wheel_root)
    if label not in fmt:
        return ""
    raw_map = _synonym_mapping(wheel_root)
    wheel_map = _wheel_level1_mapping(wheel_root, wheel)
    stage2: List[str] = []
    for cand in fmt[label]:
        stage2.extend(raw_map.get(cand, []))
    for candidate in sorted(stage2):
        if candidate in wheel_map:
            return wheel_map[candidate]
    return ""


def _set_f1(preds: List[str], gts: List[str]) -> float:
    if not preds or not gts:
        return 0.0
    pred_set, gt_set = set(preds), set(gts)
    inter = len(pred_set & gt_set)
    if inter == 0:
        return 0.0
    precision = inter / len(pred_set)
    recall = inter / len(gt_set)
    return 2.0 * precision * recall / (precision + recall)


def compute_emotion_wheel_f1(pred_text: str, gt_labels: List[str], wheel_root: str) -> float:
    pred_norm = _normalize_words(p.strip() for p in pred_text.split(","))
    gt_norm = _normalize_words(gt_labels)
    scores = []
    for idx in range(1, 6):
        wheel = f"wheel{idx}"
        gt_mapped = [m for label in gt_norm if (m := _map_label(label, wheel, wheel_root))]
        pred_mapped = [m for label in pred_norm if (m := _map_label(label, wheel, wheel_root))]
        scores.append(_set_f1(pred_mapped, gt_mapped))
    return float(np.mean(scores))


class ThinkEmotionWheelReward(ORM):
    def __init__(self):
        self._wheel_root = str(_wheel_dir())
        required = ["format.csv", "synonym.xlsx"] + [f"wheel{i}.xlsx" for i in range(1, 6)]
        missing = [name for name in required if not (Path(self._wheel_root) / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing emotion wheel files in {self._wheel_root}: {missing}")
        _format_mapping(self._wheel_root)
        _synonym_mapping(self._wheel_root)
        for i in range(1, 6):
            _wheel_level1_mapping(self._wheel_root, f"wheel{i}")

    def __call__(
        self,
        completions: List[str],
        *,
        solution: List[Any],
        task: List[str],
        **kwargs,
    ) -> List[Optional[float]]:
        batch_size = len(completions)
        if solution is None or len(solution) != batch_size:
            raise ValueError("solution and completions must have the same batch size")
        if task is None or len(task) != batch_size:
            raise ValueError("task and completions must have the same batch size")

        rewards: List[Optional[float]] = [None] * batch_size
        for idx in range(batch_size):
            if task[idx] != "think":
                continue
            pred_text = extract_answer(_as_text(completions[idx]))
            gt_text = extract_answer(_as_text(solution[idx]))
            gt_labels = [label.strip() for label in gt_text.split(",") if label.strip()]
            score = compute_emotion_wheel_f1(pred_text, gt_labels, self._wheel_root)
            if not math.isfinite(score):
                raise ValueError(f"Non-finite emotion wheel reward at index {idx}: {score!r}")
            rewards[idx] = score
        return rewards


class ThinkFormatReward(ORM):
    def __call__(self, completions: List[str], *, task: List[str], **kwargs) -> List[Optional[float]]:
        rewards: List[Optional[float]] = []
        for idx, completion in enumerate(completions):
            if idx < len(task) and task[idx] != "think":
                rewards.append(None)
                continue
            text = _as_text(completion)
            ok = "<think>" in text and "</think>" in text and "<answer>" in text and "</answer>" in text
            rewards.append(1.0 if ok else 0.0)
        return rewards


orms["think_emotion_wheel"] = ThinkEmotionWheelReward
orms["think_format"] = ThinkFormatReward
