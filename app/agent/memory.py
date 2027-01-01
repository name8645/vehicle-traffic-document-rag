"""会话记忆与指代消解（计划书 M1，解决 P2-02 零话题追问漂移）。

不传 session_id 时完全保持原有单轮无状态行为；传入后启用 SQLite 持久化、
滚动摘要和确定性指代改写（standalone_query），绝不把整段历史无脑塞进提示词。
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from typing import Any, Callable

from app.config import get_settings

_LOCK = threading.RLock()
_ANAPHORA_RE = re.compile(r"^(那|它|他|她|这个|那个|该|上述|前面|刚才|还有呢|具体说说|再说说|呢|吗|？|\?|，|,|\s)+$")
_PRONOUN_RE = re.compile(r"(它|他|这|那|该|上述|前面|这个|那个)")
_TOPIC_STRIP = re.compile(r"^(?:请问|帮我|我想问|告诉我|什么|哪些|怎么|如何|关于|的种类|有哪些|是多少|呢|吗|？|\?)+|[:：].*$")


def _db_path():
    from pathlib import Path

    path = Path(get_settings().runtime_dir) / "sessions.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY, owner_id TEXT NOT NULL DEFAULT 'default', title TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL, updated_at REAL NOT NULL, summary TEXT NOT NULL DEFAULT '',
            last_attachment_ids TEXT NOT NULL DEFAULT '[]'
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL,
            content TEXT NOT NULL, citations_json TEXT NOT NULL DEFAULT '[]',
            run_id TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
        CREATE INDEX IF NOT EXISTS idx_sessions_owner ON sessions(owner_id, updated_at);
        """
    )
    conn.commit()
    return conn


def extract_topic(query: str) -> str:
    """从上一轮查询中抽取稳定话题词，供零话题代词追问锚定。"""
    s = (query or "").strip()
    s = _TOPIC_STRIP.sub("", s).strip()
    s = re.split(r"[？?。！!；;\n]", s)[0].strip()
    s = re.sub(r"^(是什么|有哪些|怎么算|如何办理|多少|吗|呢)+", "", s).strip()
    return s[:40]


def resolve_standalone_query(
    query: str,
    history: list[dict[str, Any]],
    llm_rewrite: Callable[[str, str], str] | None = None,
) -> tuple[str, bool, str]:
    """返回 (standalone_query, rewrite_used, reason)。

    规则先行：零话题纯代词/省略追问直接用上一轮话题锚定；
    若配置了 llm_rewrite 且规则未命中复杂指代，则尝试模型改写并校验非空。
    """
    q = (query or "").strip()
    if not history or not q:
        return q, False, ""
    last_user = next((m["content"] for m in reversed(history) if m.get("role") == "user"), "")
    topic = extract_topic(last_user)
    if not topic:
        return q, False, ""

    is_bare = bool(_ANAPHORA_RE.fullmatch(q)) or (len(q) <= 12 and bool(_PRONOUN_RE.search(q)))
    if is_bare:
        # 「那它呢？再具体说说。」→「机动车驾驶证有效期：那它呢？再具体说说。」
        # 把话题置于查询前，确保检索不漂移到无关法条
        standalone = f"{topic}：{q}" if q not in topic else topic
        return standalone, True, "anaphora_topic_anchor"
    if llm_rewrite and _PRONOUN_RE.search(q):
        try:
            rewritten = (llm_rewrite(q, "; ".join(m["content"] for m in history[-4:])) or "").strip()
            if rewritten and len(rewritten) <= 200:
                return rewritten, True, "llm_coref_rewrite"
        except Exception:
            pass
    return q, False, ""


class SessionStore:
    def __init__(self, max_recent_turns: int = 6, compact_threshold: int = 12) -> None:
        self.max_recent_turns = max_recent_turns
        self.compact_threshold = compact_threshold

    def create_session(self, owner_id: str = "default", title: str = "") -> dict[str, Any]:
        sid = uuid.uuid4().hex[:16]
        now = time.time()
        with _LOCK, _connect() as conn:
            conn.execute(
                "INSERT INTO sessions(id,owner_id,title,created_at,updated_at) VALUES(?,?,?,?,?)",
                (sid, owner_id or "default", title or "新会话", now, now),
            )
        return self.get_session(sid, owner_id) or {}

    def get_session(self, session_id: str, owner_id: str = "default") -> dict[str, Any] | None:
        with _LOCK, _connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE id=? AND owner_id=?", (session_id, owner_id or "default")
            ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["last_attachment_ids"] = json.loads(data.get("last_attachment_ids") or "[]")
        return data

    def list_sessions(self, owner_id: str = "default", limit: int = 50) -> list[dict[str, Any]]:
        with _LOCK, _connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE owner_id=? ORDER BY updated_at DESC LIMIT ?",
                (owner_id or "default", limit),
            ).fetchall()
        return [{**dict(r), "last_attachment_ids": json.loads(r["last_attachment_ids"] or "[]")} for r in rows]

    def delete_session(self, session_id: str, owner_id: str = "default") -> bool:
        with _LOCK, _connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE id=? AND owner_id=?", (session_id, owner_id or "default"))
            conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
            return cur.rowcount > 0

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        run_id: str = "",
        attachment_ids: list[str] | None = None,
        owner_id: str = "default",
    ) -> bool:
        with _LOCK, _connect() as conn:
            row = conn.execute("SELECT id FROM sessions WHERE id=? AND owner_id=?", (session_id, owner_id or "default")).fetchone()
            if not row:
                return False
            conn.execute(
                "INSERT INTO messages(session_id,role,content,citations_json,run_id,created_at) VALUES(?,?,?,?,?,?)",
                (session_id, role, content, json.dumps(citations or [], ensure_ascii=False), run_id, time.time()),
            )
            if attachment_ids:
                conn.execute("UPDATE sessions SET last_attachment_ids=?, updated_at=? WHERE id=?",
                             (json.dumps(attachment_ids, ensure_ascii=False), time.time(), session_id))
            else:
                conn.execute("UPDATE sessions SET updated_at=? WHERE id=?", (time.time(), session_id))
        return True

    def get_messages(self, session_id: str, owner_id: str = "default", limit: int = 100) -> list[dict[str, Any]]:
        if not self.get_session(session_id, owner_id):
            return []
        with _LOCK, _connect() as conn:
            rows = conn.execute(
                "SELECT * FROM (SELECT * FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?) ORDER BY id",
                (session_id, limit),
            ).fetchall()
        return [{**dict(r), "citations": json.loads(r["citations_json"] or "[]")} for r in rows]

    def build_context(
        self,
        session_id: str,
        owner_id: str = "default",
        summarizer: Callable[[list[dict[str, Any]]], str] | None = None,
    ) -> tuple[str, str]:
        """返回 (上下文文本, summary)；超过阈值且提供 summarizer 时生成滚动摘要。"""
        session = self.get_session(session_id, owner_id)
        if not session:
            return "", ""
        msgs = self.get_messages(session_id, owner_id)
        summary = session.get("summary") or ""
        if summarizer and len(msgs) >= self.compact_threshold:
            old, msgs = msgs[: -self.max_recent_turns], msgs[-self.max_recent_turns :]
            if old:
                summary = (summarizer(old) or summary).strip()[:1200]
                with _LOCK, _connect() as conn:
                    conn.execute("UPDATE sessions SET summary=? WHERE id=?", (summary, session_id))
        recent = msgs[-self.max_recent_turns :]
        parts = []
        if summary:
            parts.append(f"历史摘要：{summary}")
        parts.extend(f"{'用户' if m['role'] == 'user' else '助手'}：{m['content'][:500]}" for m in recent)
        return "\n".join(parts), summary


_STORE: SessionStore | None = None


def get_session_store() -> SessionStore:
    global _STORE
    with _LOCK:
        if _STORE is None:
            _STORE = SessionStore()
        return _STORE
