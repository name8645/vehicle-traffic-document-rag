"""多模态向量索引：独立图文向量集合，不与文本向量混维度；无编码器时明确不可用。"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable

from app.config import get_settings
from app.vision.vlm_client import VisionUnavailable

_LOCK = threading.RLock()


def _cosine(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = sum(x * x for x in a) ** 0.5
    db = sum(y * y for y in b) ** 0.5
    return num / (da * db) if da and db else 0.0


class MultimodalIndex:
    """以图搜图 / 按图找页面；编码器由外部注入（Chinese-CLIP / SigLIP），权重缺失不伪造向量。"""

    def __init__(self, encoder: Callable[[Any], list[float]] | None = None) -> None:
        self.encoder = encoder

    def _db(self) -> Path:
        p = Path(get_settings().runtime_dir) / "multimodal_index.sqlite3"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db()), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE IF NOT EXISTS image_vectors ("
            "id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, page INTEGER NOT NULL DEFAULT 1, "
            "label TEXT NOT NULL DEFAULT '', vector TEXT NOT NULL)"
        )
        conn.commit()
        return conn

    def status(self) -> dict[str, Any]:
        with _LOCK, self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM image_vectors").fetchone()[0]
        return {"encoder_ready": self.encoder is not None, "indexed_images": int(n)}

    def upsert(self, item_id: str, image: Any, doc_id: str = "", page: int = 1, label: str = "") -> None:
        if self.encoder is None:
            raise VisionUnavailable("未配置 CLIP/SigLIP 图文编码器，无法建立图像向量索引")
        vec = [float(x) for x in self.encoder(image)]
        with _LOCK, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO image_vectors(id,doc_id,page,label,vector) VALUES(?,?,?,?,?)",
                (item_id, doc_id, page, label, json.dumps(vec)),
            )

    def search_by_image(self, image: Any, top_k: int = 5) -> list[dict[str, Any]]:
        if self.encoder is None:
            raise VisionUnavailable("未配置 CLIP/SigLIP 图文编码器，无法以图搜图")
        q = [float(x) for x in self.encoder(image)]
        with _LOCK, self._connect() as conn:
            rows = conn.execute("SELECT id,doc_id,page,label,vector FROM image_vectors").fetchall()
        scored = [
            {"id": r["id"], "doc_id": r["doc_id"], "page": r["page"], "label": r["label"],
             "score": round(_cosine(q, json.loads(r["vector"])), 4)}
            for r in rows
        ]
        scored.sort(key=lambda x: -x["score"])
        return scored[:top_k]

    def delete_doc(self, doc_id: str) -> int:
        with _LOCK, self._connect() as conn:
            cur = conn.execute("DELETE FROM image_vectors WHERE doc_id=?", (doc_id,))
            return cur.rowcount
