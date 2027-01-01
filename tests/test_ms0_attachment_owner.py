"""MS0 阶段 0 回归：附件 owner_id 归属隔离与完整 UUID4 标识。"""
from __future__ import annotations

import json
import re
import time

from fastapi.testclient import TestClient

from app import attachment_store as store
from app.api import agent as agent_api
from app.api import attachments as attachments_api
from app.main import app

client = TestClient(app)


def _upload(owner: str | None = None, filename: str = "owner_case.txt", content: bytes = b"alpha beta gamma"):
    headers = {"X-Owner-Id": owner} if owner else {}
    return client.post(
        "/api/attachments",
        files={"file": (filename, content, "text/plain")},
        headers=headers,
    )


def _wait_ready(aid: str, owner: str | None = None):
    headers = {"X-Owner-Id": owner} if owner else {}
    for _ in range(60):
        r = client.get(f"/api/attachments/{aid}", headers=headers)
        if r.status_code == 200 and r.json()["status"] == "ready":
            return r.json()
        time.sleep(0.05)
    return None


def test_new_attachment_id_is_full_uuid4_hex(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "attachment_root", lambda: tmp_path)
    monkeypatch.setattr(attachments_api.store, "attachment_root", lambda: tmp_path)
    r = _upload("alice")
    assert r.status_code == 202, r.text
    info = r.json()
    assert len(info["attachment_id"]) == 32
    assert re.fullmatch(r"[0-9a-f]{32}", info["attachment_id"])
    assert info["owner_id"] == "alice"
    client.delete(f"/api/attachments/{info['attachment_id']}", headers={"X-Owner-Id": "alice"})


def test_cross_owner_get_retry_delete_preview_return_404(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "attachment_root", lambda: tmp_path)
    monkeypatch.setattr(attachments_api.store, "attachment_root", lambda: tmp_path)
    aid = _upload("alice").json()["attachment_id"]
    assert _wait_ready(aid, "alice") is not None
    other = {"X-Owner-Id": "bob"}
    for method, path in [
        ("get", f"/api/attachments/{aid}"),
        ("post", f"/api/attachments/{aid}/retry"),
        ("get", f"/api/attachments/{aid}/preview"),
        ("delete", f"/api/attachments/{aid}"),
    ]:
        resp = getattr(client, method)(path, headers=other)
        assert resp.status_code == 404, (method, path, resp.text)
        assert resp.json()["code"] == "ATTACHMENT_NOT_FOUND"
    assert client.get(f"/api/attachments/{aid}", headers={"X-Owner-Id": "alice"}).status_code == 200
    assert client.delete(f"/api/attachments/{aid}", headers={"X-Owner-Id": "alice"}).status_code == 200


def test_cross_owner_chat_attachment_returns_404(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "attachment_root", lambda: tmp_path)
    aid = _upload("alice").json()["attachment_id"]
    assert _wait_ready(aid, "alice") is not None
    resp = client.post(
        "/chat",
        json={"query": "附件内容是什么", "mode": "json", "attachment_ids": [aid]},
        headers={"X-Owner-Id": "bob"},
    )
    assert resp.status_code == 404 and resp.json()["code"] == "ATTACHMENT_NOT_FOUND"
    client.delete(f"/api/attachments/{aid}", headers={"X-Owner-Id": "alice"})


def test_invalid_owner_header_returns_403_envelope():
    resp = client.get("/api/attachments/" + "a" * 32, headers={"X-Owner-Id": "bad/owner!"})
    assert resp.status_code == 403
    body = resp.json()
    assert body["code"] == "INVALID_OWNER" and "message" in body and "detail" in body


def test_legacy_12_hex_record_defaults_to_default_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "attachment_root", lambda: tmp_path)
    monkeypatch.setattr(store, "_RECORDS", {})
    legacy_id = "abcdef123456"
    folder = tmp_path / legacy_id
    folder.mkdir()
    meta = {
        "attachment_id": legacy_id,
        "filename": "legacy.txt",
        "category": "document",
        "status": "ready",
        "stage": "done",
        "progress": 100,
        "created_at": time.time(),
        "updated_at": time.time(),
    }
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    info = store.get_attachment(legacy_id)
    assert info.owner_id == "default"
    assert store.get_attachment(legacy_id, owner_id="default").owner_id == "default"
    assert store._load_info(legacy_id, owner_id="other") is None


def test_build_chat_hits_enforces_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "attachment_root", lambda: tmp_path)
    monkeypatch.setattr(store, "_RECORDS", {})
    aid = "11223344556677889900aabbccddeeff"
    folder = tmp_path / aid
    folder.mkdir()
    meta = {
        "attachment_id": aid,
        "owner_id": "alice",
        "filename": "private.txt",
        "category": "document",
        "status": "ready",
        "stage": "done",
        "progress": 100,
        "created_at": time.time(),
        "updated_at": time.time(),
    }
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (folder / "segments.json").write_text(
        json.dumps([{"text": "应急电源维护周期为37天。", "page": 1, "label": "正文"}], ensure_ascii=False),
        encoding="utf-8",
    )
    from app.errors import AppError

    try:
        store.build_chat_hits([aid], query="应急电源", owner_id="bob")
        raise AssertionError("跨归属应被拒绝")
    except AppError as e:
        assert e.status_code == 404
    hits, _ = store.build_chat_hits([aid], query="应急电源", owner_id="alice")
    assert hits and "37天" in hits[0].chunk.content


def test_agent_initial_state_carries_owner():
    from app.schemas import ChatRequest

    state = agent_api._initial_state(ChatRequest(query="测试"), "trace1", "carol")
    assert state["owner_id"] == "carol"
