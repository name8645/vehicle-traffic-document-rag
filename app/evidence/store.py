"""证据落盘与索引：按 trace_id 归集，支持引用 ID 程序校验与轨迹回放。"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path

from app.config import get_settings
from app.evidence.models import EvidenceItem, EvidenceRef

_LOCK = threading.RLock()


def _db_path() -> Path:
    path = Path(get_settings().runtime_dir) / "evidence.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS evidence (
            evidence_id TEXT PRIMARY KEY,
            trace_id TEXT NOT NULL,
            source_type TEXT NOT NULL,
            doc_id TEXT NOT NULL DEFAULT '',
            payload TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_evidence_trace ON evidence(trace_id)")
    conn.commit()
    return conn


def put_evidence(item: EvidenceItem) -> EvidenceItem:
    import time

    with _LOCK, _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO evidence(evidence_id,trace_id,source_type,doc_id,payload,created_at) VALUES(?,?,?,?,?,?)",
            (item.evidence_id, item.trace_id, item.source_type, item.doc_id,
             json.dumps(item.model_dump(mode="json"), ensure_ascii=False), time.time()),
        )
    return item


def new_evidence_id() -> str:
    return "ev_" + uuid.uuid4().hex[:16]


def get_evidence(evidence_id: str) -> EvidenceItem | None:
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT payload FROM evidence WHERE evidence_id=?", (evidence_id,)).fetchone()
    return EvidenceItem.model_validate(json.loads(row["payload"])) if row else None


def list_evidence(trace_id: str) -> list[EvidenceItem]:
    with _LOCK, _connect() as conn:
        rows = conn.execute(
            "SELECT payload FROM evidence WHERE trace_id=? ORDER BY created_at", (trace_id,)
        ).fetchall()
    return [EvidenceItem.model_validate(json.loads(r["payload"])) for r in rows]


def verify_refs(refs: list[EvidenceRef], trace_id: str = "") -> dict[str, object]:
    """程序硬校验：每个 evidence_id 必须真实存在且属于同一次运行（trace_id 非空时）。"""
    if not refs:
        return {"ok": True, "total": 0, "missing": [], "cross_trace": []}
    existing = {
        e.evidence_id: e for e in (get_evidence(r.evidence_id) for r in refs) if e
    }
    missing = [r.evidence_id for r in refs if r.evidence_id not in existing]
    cross_trace = [
        r.evidence_id for r in refs
        if r.evidence_id in existing and trace_id and existing[r.evidence_id].trace_id != trace_id
    ]
    return {"ok": not missing and not cross_trace, "total": len(refs), "missing": missing, "cross_trace": cross_trace}
