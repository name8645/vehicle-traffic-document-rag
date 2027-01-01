"""会话管理 API：/api/v1/sessions（旧 /sessions 兼容），按 X-Owner-Id 归属隔离。"""
from __future__ import annotations

from fastapi import APIRouter, Header, HTTPException

from app.agent.memory import get_session_store
from app.attachment_store import normalize_owner

router = APIRouter(tags=["sessions"])


@router.get("/sessions")
def list_sessions(x_owner_id: str | None = Header(default=None, alias="X-Owner-Id")):
    owner = normalize_owner(x_owner_id)
    return {"owner_id": owner, "sessions": get_session_store().list_sessions(owner)}


@router.post("/sessions", status_code=201)
def create_session(body: dict | None = None, x_owner_id: str | None = Header(default=None, alias="X-Owner-Id")):
    owner = normalize_owner(x_owner_id)
    title = str((body or {}).get("title") or "")[:80]
    return get_session_store().create_session(owner, title)


@router.get("/sessions/{session_id}")
def get_session(session_id: str, x_owner_id: str | None = Header(default=None, alias="X-Owner-Id")):
    owner = normalize_owner(x_owner_id)
    store = get_session_store()
    sess = store.get_session(session_id, owner)
    if not sess:
        raise HTTPException(status_code=404, detail={"code": "SESSION_NOT_FOUND", "message": "会话不存在"})
    return {**sess, "messages": store.get_messages(session_id, owner)}


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str, x_owner_id: str | None = Header(default=None, alias="X-Owner-Id")):
    owner = normalize_owner(x_owner_id)
    if not get_session_store().delete_session(session_id, owner):
        raise HTTPException(status_code=404, detail={"code": "SESSION_NOT_FOUND", "message": "会话不存在"})
    return {"deleted": True, "session_id": session_id}
