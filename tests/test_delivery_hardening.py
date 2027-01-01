"""交付加固测试：配置容错、边界校验、任务表容量、SSE 合法性与错误脱敏。"""
from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.api import chat as chat_api
from app.api import eval as eval_api
from app.api import ingest as ingest_api
from app.api import llm as llm_api
from app.config import get_settings
from app.generation.llm import LLMClient
from app.llm_config import LLMConfigError, apply_llm_config, get_state, initialize_llm_settings
from app.main import app, index_page
from app.schemas import IngestJob


def test_initialize_llm_settings_tolerates_corrupt_runtime_file(tmp_path, monkeypatch):
    settings = get_settings()
    cfg = tmp_path / "llm_config.json"
    monkeypatch.setattr(settings, "llm_config_path", cfg)
    cfg.write_text('["not", "an", "object"]', encoding="utf-8")
    initialize_llm_settings(settings)  # 不得抛 AttributeError
    assert settings.llm_provider in ("local", "api")

    cfg.write_text('{"provider": "api", "profiles": "broken"}', encoding="utf-8")
    initialize_llm_settings(settings)
    assert settings.llm_provider == "api"

    cfg.write_text("{invalid json", encoding="utf-8")
    initialize_llm_settings(settings)
    assert settings.llm_provider == "api"


def test_get_state_timeout_matches_settings():
    settings = get_settings()
    assert get_state(settings)["timeout"] == float(settings.llm_timeout)
    default_settings = settings.model_copy(update={"llm_timeout": 120.0})
    assert get_state(default_settings)["timeout"] == 120.0


def test_apply_llm_config_rejects_unknown_provider():
    with pytest.raises(LLMConfigError, match="未知 provider"):
        apply_llm_config(get_settings(), "unknown")


def test_ping_cache_bounded(monkeypatch):
    monkeypatch.setattr(llm_api, "MAX_PING_CACHE_ENTRIES", 3)
    llm_api._PING_CACHE.clear()
    monkeypatch.setattr(
        LLMClient,
        "ping_values",
        staticmethod(lambda base_url, model, api_key, timeout=60.0: (True, "OK")),
    )
    for i in range(6):
        res = llm_api.probe_profile("https://example.com/v1", f"m{i}", "k", use_cache=False)
        assert res["ok"] is True
    assert len(llm_api._PING_CACHE) <= 3
    llm_api._PING_CACHE.clear()


def test_safe_name_limits_length_and_strips_dangerous_chars():
    name = ingest_api._safe_name("../../" + "a" * 200 + ".pdf")
    assert "/" not in name and "\\" not in name
    assert len(name) <= ingest_api.MAX_FILENAME_CHARS
    assert name.endswith(".pdf")
    assert ingest_api._safe_name("   ") == "upload"


def test_record_job_bounded_and_keeps_running(monkeypatch):
    monkeypatch.setattr(ingest_api, "MAX_JOB_HISTORY", 5)
    ingest_api.JOBS.clear()
    for i in range(6):
        ingest_api._record_job(IngestJob(job_id=f"done-{i}", status="done"))
    assert len(ingest_api.JOBS) == 5
    assert "done-0" not in ingest_api.JOBS
    for i in range(5):
        ingest_api._record_job(IngestJob(job_id=f"run-{i}", status="running"))
    # 运行中的任务不被淘汰，终态旧任务被清理，容量维持在上限
    assert len(ingest_api.JOBS) == 5
    assert all(f"run-{i}" in ingest_api.JOBS for i in range(5))
    ingest_api.JOBS.clear()


def test_sse_rejects_non_finite_numbers():
    with pytest.raises(ValueError):
        chat_api._sse("done", {"confidence": float("nan")})
    assert '"ok": true' in chat_api._sse("done", {"ok": True})


def test_index_page_missing_dist_returns_envelope(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DIST_DIR", tmp_path)
    resp = asyncio.run(index_page())
    assert resp.status_code == 503
    assert json.loads(resp.body)["code"] == "FRONTEND_NOT_BUILT"
    (tmp_path / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    resp = asyncio.run(index_page())
    assert resp.status_code == 200


def test_eval_requires_both_indexes(monkeypatch):
    class _HalfReady:
        def counts(self):
            return {"vector": 10, "bm25": 0}

    monkeypatch.setattr(eval_api, "HybridRetriever", _HalfReady)
    client = TestClient(app)
    resp = client.post("/eval", json={})
    assert resp.status_code == 503
    assert resp.json()["code"] == "INDEX_NOT_READY"


def test_put_llm_config_failure_hint_mentions_local_fallback(tmp_path, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "llm_config_path", tmp_path / "llm_config.json")
    monkeypatch.setattr(settings, "llm_api_fallback_to_local", True)
    monkeypatch.setattr(settings, "local_llm_base_url", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(settings, "local_llm_model", "qwen3.5-9b")
    monkeypatch.setattr(settings, "local_llm_api_key", "ollama")
    monkeypatch.setattr(
        LLMClient,
        "ping_values",
        staticmethod(lambda base_url, model, api_key, timeout=60.0: (False, "HTTP 401: Unauthorized")),
    )
    client = TestClient(app)
    resp = client.put(
        "/api/llm/config",
        json={
            "provider": "api",
            "base_url": "https://api.example.com/v1",
            "model": "cloud-x",
            "api_key": "sk-secret-1234567890",
        },
    )
    assert resp.status_code == 200
    assert "自动切回本地模型" in resp.json()["message"]
    assert "sk-secret-1234567890" not in resp.text


def test_stream_double_failure_redacts_local_secret(monkeypatch):
    secret_api = "sk-api-1234567890abcdef"
    secret_local = "sk-local-1234567890abcdef"

    class _FailLLM:
        def __init__(self, key, provider, fail_text):
            self.settings = get_settings().model_copy(update={"llm_api_key": key})
            self.provider = provider
            self.model = "m"
            self.base_url = "https://api.example.com/v1"
            self.fail_text = fail_text

        def stream(self, query, context):
            raise RuntimeError(self.fail_text)
            yield ""

    monkeypatch.setattr(chat_api, "_prepare", lambda req, owner_id=None: (None, [], [], "ctx", type("D", (), {"refused": False, "score": 0.9, "signal": "", "threshold_refused": False, "judge_verdict": ""})()))
    monkeypatch.setattr(chat_api, "LLMClient", lambda: _FailLLM(secret_api, "api", f"API down {secret_api}"))
    monkeypatch.setattr(
        chat_api,
        "local_fallback_client",
        lambda settings, llm: _FailLLM(secret_local, "local", f"local down {secret_local}"),
    )
    client = TestClient(app)
    with client.stream("POST", "/chat", json={"query": "闯红灯扣几分", "mode": "stream"}) as r:
        text = "".join(r.iter_text())
    assert secret_api not in text and secret_local not in text
    assert "event: done" in text
