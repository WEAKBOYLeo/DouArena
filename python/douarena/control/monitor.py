"""Structured JSONL and console monitor for DouArena training runs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict


class MetricsMonitor:
    def __init__(self, out_dir: str | Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.out_dir / "metrics.jsonl"
        self.t0 = time.monotonic()

    def log(self, update: int, metrics: Dict[str, float]) -> None:
        rec = {"update": update, "elapsed_s": round(time.monotonic() - self.t0, 3)}
        rec.update({k: round(float(v), 6) for k, v in metrics.items()})
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
