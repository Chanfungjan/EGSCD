from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from swift.llm import DatasetMeta, ResponsePreprocessor, register_dataset


def _as_path_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value if item]


class EmotionOPSDPreprocessor(ResponsePreprocessor):
    def __init__(self, output_field: str = "solution"):
        super().__init__(columns=None, dataset_sample=None, random_state=42, traceback_limit=10)
        self.output_field = output_field

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        videos = _as_path_list(row.get("videos") or row.get("path"))
        if not videos or not Path(videos[0]).is_file():
            return None
        target = row.get(self.output_field) or row.get("solution") or row.get("response")
        if not target or "<answer>" not in str(target):
            return None
        query = (row.get("query") or "").strip()
        if not query:
            return None
        item: Dict[str, Any] = {
            "query": query,
            self.output_field: target,
            "task": row.get("task") or "think",
            "videos": videos,
            "video_id": row.get("video_id") or Path(videos[0]).stem,
        }
        audios = [p for p in _as_path_list(row.get("audios") or row.get("audio_path")) if Path(p).is_file()]
        if audios:
            item["audios"] = audios
        return super().preprocess(item)


register_dataset(
    DatasetMeta(
        dataset_name="EGSC_OPSD",
        dataset_path=os.environ["EVIDENCE_OPSD_JSONL"],
        preprocess_func=EmotionOPSDPreprocessor(output_field="solution"),
    )
)
