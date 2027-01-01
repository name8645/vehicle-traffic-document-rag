"""LLM 生成客户端与降级（方案书 §四 降级）。

走 OpenAI 兼容接口，密钥与地址读取当前生效的模型服务配置（本地 / 云端 API 可在运行时切换）；
不可用时返回检索片段与引用，不编造答案。
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator

import httpx

from app.config import get_settings
from app.generation.citations import page_label
from app.generation.prompts import SYSTEM_PROMPT
from app.schemas import Citation, RetrievedHit

# 云端 API 常见瞬时故障：限流与网关 5xx；其余 4xx（如 401/400）不重试
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 2
RETRY_BACKOFF_SEC = (0.5, 1.5)


def sanitize_error(text: str, api_key: str | None = None) -> str:
    """清理错误信息中的密钥，避免云厂商错误体回显密钥进入日志或前端。"""
    s = str(text or "")
    if api_key and len(api_key) >= 6:
        s = s.replace(api_key, "****")
    s = re.sub(r"(?i)(bearer\s+)\S+", r"\1****", s)
    s = re.sub(r"(?i)\b(api[_-]?key\s*[:=]\s*)\S+", r"\1****", s)
    s = re.sub(r"\bsk-[A-Za-z0-9_\-]{6,}\b", "sk-****", s)
    return s[:300]


def _post_with_retry(
    client: httpx.Client, url: str, headers: dict[str, str], payload: dict
) -> httpx.Response:
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in RETRYABLE_STATUS and attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SEC[attempt])
                continue
            return resp
        except httpx.TransportError:
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SEC[attempt])
                continue
            raise
    raise RuntimeError("unreachable")


def _stream_with_retry(
    client: httpx.Client, url: str, headers: dict[str, str], payload: dict
) -> httpx.Response:
    """流式建连阶段做瞬时故障重试；一旦开始读流则不再重试，避免重复输出。"""
    req = client.build_request("POST", url, headers=headers, json=payload)
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = client.send(req, stream=True)
            if resp.status_code in RETRYABLE_STATUS and attempt < MAX_RETRIES:
                resp.close()
                time.sleep(RETRY_BACKOFF_SEC[attempt])
                continue
            return resp
        except httpx.TransportError:
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SEC[attempt])
                continue
            raise
    raise RuntimeError("unreachable")


class LLMClient:
    def __init__(self):
        self.settings = get_settings()

    @property
    def provider(self) -> str:
        p = (getattr(self.settings, "llm_provider", "") or "").strip().lower()
        if p in ("local", "api"):
            return p
        from app.llm_config import is_local_url

        return "local" if is_local_url(self.settings.llm_base_url) else "api"

    @property
    def model(self) -> str:
        return self.settings.llm_model

    @property
    def base_url(self) -> str:
        return self.settings.llm_base_url

    @property
    def available(self) -> bool:
        return bool(self.settings.llm_api_key and self.settings.llm_base_url)

    @staticmethod
    def ping_values(
        base_url: str, model: str, api_key: str, timeout: float = 60.0
    ) -> tuple[bool, str]:
        """对任意 profile 实测一次最小对话请求，返回 (ok, 详情/错误)。"""
        if not api_key:
            return False, "API Key 未配置"
        if not base_url:
            return False, "base_url 未配置"
        url = f"{base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": model,
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "只回复 OK"}],
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = _post_with_retry(client, url, headers, payload)
                if resp.status_code >= 400:
                    return False, sanitize_error(f"HTTP {resp.status_code}: {resp.text[:200]}", api_key)
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                content = (choice.get("message") or {}).get("content")
                if content is None:
                    return False, sanitize_error(f"返回 content 为空: {str(data)[:200]}", api_key)
                return True, (content.strip() or "OK")
        except Exception as e:
            return False, sanitize_error(f"{type(e).__name__}: {e}", api_key)

    def ping(self, timeout: float = 60.0) -> tuple[bool, str]:
        """实测当前生效的 LLM 服务与模型 alias 可用。"""
        return self.ping_values(
            self.settings.llm_base_url, self.settings.llm_model, self.settings.llm_api_key, timeout
        )

    @classmethod
    def for_profile(
        cls,
        provider: str,
        base_url: str,
        model: str,
        api_key: str,
        settings=None,
    ) -> "LLMClient":
        """基于指定 profile 构造独立客户端（settings 副本），不影响全局生效配置。"""
        s = (settings or get_settings()).model_copy(
            update={
                "llm_provider": provider,
                "llm_base_url": base_url,
                "llm_model": model,
                "llm_api_key": api_key,
            }
        )
        obj = cls.__new__(cls)
        obj.settings = s
        return obj

    def _payload(self, query: str, context: str, stream: bool) -> dict:
        return {
            "model": self.settings.llm_model,
            "stream": stream,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"【资料】\n{context}\n\n【问题】\n{query}"},
            ],
        }

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint(self) -> str:
        return f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"

    def generate(self, query: str, context: str) -> str:
        if not self.available:
            raise RuntimeError("LLM_API_KEY 未配置")
        key = self.settings.llm_api_key
        with httpx.Client(timeout=self.settings.llm_timeout) as client:
            resp = _post_with_retry(
                client, self._endpoint(), self._headers(), self._payload(query, context, False)
            )
            if resp.status_code >= 400:
                raise RuntimeError(
                    sanitize_error(f"LLM HTTP {resp.status_code}: {resp.text[:200]}", key)
                )
            data = resp.json()
            return ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

    def chat_message(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
    ) -> dict:
        """通用非流式对话并返回 OpenAI message 字典（供 LangGraph 工具调用复用同一密钥/端点/重试）。"""
        if not self.available:
            raise RuntimeError("LLM_API_KEY 未配置")
        payload: dict = {
            "model": self.settings.llm_model,
            "stream": False,
            "temperature": temperature,
            "messages": messages,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        key = self.settings.llm_api_key
        with httpx.Client(timeout=self.settings.llm_timeout) as client:
            resp = _post_with_retry(client, self._endpoint(), self._headers(), payload)
            if resp.status_code >= 400:
                raise RuntimeError(
                    sanitize_error(f"LLM HTTP {resp.status_code}: {resp.text[:200]}", key)
                )
            data = resp.json()
            choices = data.get("choices") or []
            message = (choices[0] or {}).get("message") if choices else None
            if not isinstance(message, dict):
                raise RuntimeError(f"LLM 返回缺少 choices[0].message：{str(data)[:200]}")
            return message

    def chat_messages(
        self, messages: list[dict[str, str]], temperature: float = 0.0, max_tokens: int | None = None
    ) -> str:
        """通用非流式对话（供拒答判官与忠实度判官复用），保持原有 str 返回契约不变。"""
        message = self.chat_message(messages, temperature=temperature, max_tokens=max_tokens)
        return message.get("content") or ""

    def stream(self, query: str, context: str) -> Iterator[str]:
        if not self.available:
            raise RuntimeError("LLM_API_KEY 未配置")
        key = self.settings.llm_api_key
        with httpx.Client(timeout=self.settings.llm_timeout) as client:
            resp = _stream_with_retry(
                client, self._endpoint(), self._headers(), self._payload(query, context, True)
            )
            try:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="ignore")[:200]
                    raise RuntimeError(sanitize_error(f"LLM HTTP {resp.status_code}: {body}", key))
                for line in resp.iter_lines():
                    line = line.decode("utf-8", errors="ignore") if isinstance(line, bytes) else line
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        yield content
            finally:
                resp.close()


def fallback_answer(hits: list[RetrievedHit], citations: list[Citation]) -> str:
    """降级：LLM 不可用时直接返回检索片段与引用，不做生成。"""
    parts = ["[降级模式：LLM 不可用，以下为检索片段原文]\n"]
    for c in citations:
        hit = next((h for h in hits if h.chunk.chunk_id == c.chunk_id), None)
        body = hit.chunk.content if hit else c.excerpt
        parts.append(f"[{c.index}] 《{c.title}》{page_label(c.page, c.page_end)}\n{body}\n来源：{c.source_url}")
    return "\n".join(parts)


def local_fallback_client(settings=None, active: LLMClient | None = None) -> LLMClient | None:
    """云端 API 失败时的本地回退客户端；本地 profile 未配置或与当前生效地址相同则返回 None。"""
    s = settings or get_settings()
    base = (getattr(s, "local_llm_base_url", "") or "").strip().rstrip("/")
    model = (getattr(s, "local_llm_model", "") or "").strip()
    key = (getattr(s, "local_llm_api_key", "") or "").strip()
    if not (base and model and key):
        return None
    if active is not None and (base == active.base_url and model == active.model):
        return None
    return LLMClient.for_profile("local", base, model, key, settings=s)
