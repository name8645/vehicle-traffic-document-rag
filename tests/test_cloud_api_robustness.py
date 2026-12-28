"""真实云端 API 鲁棒性：密钥防回显、限流/5xx 重试、流式建连重试。"""
from __future__ import annotations

import json

import httpx

from app.generation import llm as llm_mod
from app.generation.llm import LLMClient, sanitize_error

SECRET = "sk-bb2f27c85d5b43f18cb24978ef5de1d2"


_REAL_CLIENT = httpx.Client


def _client_factory(monkeypatch, handler):
    def factory(*args, **kwargs):
        return _REAL_CLIENT(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(llm_mod.httpx, "Client", factory)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda _: None)


def _make_client():
    return LLMClient.for_profile(
        "api", "https://api.deepseek.com/v1", "deepseek-flash", SECRET
    )


def test_sanitize_error_removes_key_and_bearer():
    raw = (
        f'HTTP 401: {{"message":"Invalid key {SECRET}, Authorization: Bearer {SECRET}"}}'
    )
    cleaned = sanitize_error(raw, SECRET)
    assert SECRET not in cleaned
    assert "sk-****" in cleaned or "****" in cleaned
    assert "Bearer ****" in cleaned


def test_generate_retries_429_then_succeeds(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "一次记6分[1]"}}]},
        )

    _client_factory(monkeypatch, handler)
    answer = _make_client().generate("闯红灯扣几分", "【资料】一次记6分。")
    assert answer == "一次记6分[1]"
    assert len(calls) == 2


def test_generate_does_not_retry_401_and_sanitizes_echoed_key(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            401, text=f'{{"message":"Your api key: {SECRET} is invalid"}}'
        )

    _client_factory(monkeypatch, handler)
    try:
        _make_client().generate("闯红灯扣几分", "【资料】一次记6分。")
    except RuntimeError as e:
        assert SECRET not in str(e)
        assert "HTTP 401" in str(e)
    else:
        raise AssertionError("401 应抛出异常")
    assert len(calls) == 1


def test_ping_values_sanitizes_server_error(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f'{{"message":"Invalid key {SECRET}"}}')

    _client_factory(monkeypatch, handler)
    ok, detail = LLMClient.ping_values(
        "https://api.deepseek.com/v1", "deepseek-flash", SECRET, timeout=5.0
    )
    assert ok is False
    assert SECRET not in detail
    assert "HTTP 401" in detail


def test_stream_retries_429_before_body(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        chunks = [
            f"data: {json.dumps({'choices': [{'delta': {'content': '一次记'}}]})}\n\n",
            f"data: {json.dumps({'choices': [{'delta': {'content': '6分[1]'}}]})}\n\n",
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, content="".join(chunks).encode("utf-8"))

    _client_factory(monkeypatch, handler)
    text = "".join(_make_client().stream("闯红灯扣几分", "【资料】一次记6分。"))
    assert text == "一次记6分[1]"
    assert len(calls) == 2
