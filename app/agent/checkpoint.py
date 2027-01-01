"""SQLite Checkpoint：AgentRun 全量落库，支持审批恢复、轨迹回放与指标审计。"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config import get_settings

_LOCK = threading.RLock()


class AgentRun(BaseModel):
    run_id: str = Field(default_factory=lambda: "run_" + uuid.uuid4().hex[:16])
    session_id: str | None = None
    owner_id: str = "default"
    trace_id: str = ""
    query: str
    answer: str = ""
    standalone_query: str = ""
    plan: dict[str, Any] = Field(default_factory=dict)
    step_results: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    status: str = "pending"  # pending / running / awaiting_approval / completed / failed / rejected
    error: str = ""
    approval_token: str = ""
    events: list[dict[str, Any]] = Field(default_factory=list)
    tool_result_cache: dict[str, Any] = Field(default_factory=dict)
    call_hash_counts: dict[str, int] = Field(default_factory=dict)
    created_at: float = 0.0
    updated_at: float = 0.0


def _db_path() -> Path:
    p = Path(get_settings().runtime_dir) / "agent_runs.sqlite3"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_runs (
            run_id TEXT PRIMARY KEY, session_id TEXT, owner_id TEXT NOT NULL,
            query TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL,
            created_at REAL NOT NULL, updated_at REAL NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_owner ON agent_runs(owner_id, updated_at)")
    conn.commit()
    return conn


def save_run(run: AgentRun) -> AgentRun:
    now = time.time()
    if not run.created_at:
        run.created_at = now
    run.updated_at = now
    with _LOCK, _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO agent_runs(run_id,session_id,owner_id,query,status,payload,created_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (run.run_id, run.session_id, run.owner_id, run.query, run.status,
             json.dumps(run.model_dump(mode="json"), ensure_ascii=False), run.created_at, run.updated_at),
        )
    return run


def load_run(run_id: str, owner_id: str = "default") -> AgentRun | None:
    with _LOCK, _connect() as conn:
        row = conn.execute(
            "SELECT payload FROM agent_runs WHERE run_id=? AND owner_id=?", (run_id, owner_id or "default")
        ).fetchone()
    return AgentRun.model_validate(json.loads(row["payload"])) if row else None


def list_runs(owner_id: str = "default", session_id: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
    with _LOCK, _connect() as conn:
        if session_id:
            rows = conn.execute(
                "SELECT run_id,session_id,query,status,created_at,updated_at FROM agent_runs "
                "WHERE owner_id=? AND session_id=? ORDER BY updated_at DESC LIMIT ?",
                (owner_id or "default", session_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT run_id,session_id,query,status,created_at,updated_at FROM agent_runs "
                "WHERE owner_id=? ORDER BY updated_at DESC LIMIT ?",
                (owner_id or "default", limit),
            ).fetchall()
    return [dict(r) for r in rows]
