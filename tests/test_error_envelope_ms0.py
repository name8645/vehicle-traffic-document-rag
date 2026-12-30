"""阶段 0 回归测试：非预期普通 Exception 统一错误信封与密钥防回显。"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api import chat as chat_api
from app.main import app


def test_unexpected_exception_returns_unified_envelope_without_secret(monkeypatch):
    secret = "sk-this-secret-must-never-be-echoed"

    def _boom(_req):
        raise RuntimeError(f"backend failure with {secret}")

    monkeypatch.setattr(chat_api, "_prepare", _boom)
    resp = TestClient(app, raise_server_exceptions=False).post(
        "/chat", json={"query": "机动车驾驶证有效期分为哪几种？", "mode": "json"}
    )
    assert resp.status_code == 500
    body = resp.json()
    assert body["code"] == "INTERNAL_ERROR"
    assert body["message"] == "服务器内部错误，请查看服务日志"
    assert secret not in resp.text
