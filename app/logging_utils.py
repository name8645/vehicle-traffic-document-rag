"""请求级观测日志：每次请求记录耗时、命中数、是否拒答（方案书 §四 观测）。"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import get_settings

logger = logging.getLogger("vehicle_rag")


def setup_logging() -> None:
    settings = get_settings()
    if logger.handlers:
        return
    logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s"))
    logger.addHandler(handler)


def log_request(payload: dict[str, Any]) -> None:
    """追加一行 JSON 到 logs/requests.jsonl。"""
    settings = get_settings()
    path: Path = settings.log_dir / settings.request_log_file
    record = {"ts": datetime.now(timezone.utc).isoformat(), **payload}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


class Timer:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    def ms(self) -> float:
        return round((time.perf_counter() - self.start) * 1000, 2)
