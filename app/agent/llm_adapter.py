"""将现有 LLMClient 适配为 LangChain BaseChatModel，不引入第二套密钥或端点。

与说明书示例的差异修复：
1. 说明书示例只调 chat_messages()（只返回 str 且不发送 tools），无法产生真实 tool_calls；
   这里改调 LLMClient.chat_message(..., tools=..., tool_choice=...) 解析 OpenAI tool_calls。
2. 完整保留 assistant.tool_calls 与 role=tool(tool_call_id) 消息映射，满足 OpenAI/llama.cpp 校验。
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_tool

from app.generation.llm import LLMClient


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text") or ""))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)


def _lc_tool_calls_to_openai(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for tc in tool_calls or []:
        args = tc.get("args", {})
        if not isinstance(args, str):
            args = json.dumps(args or {}, ensure_ascii=False)
        out.append(
            {
                "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": tc.get("name", ""), "arguments": args},
            }
        )
    return out


def _messages_to_openai(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for m in messages:
        text = _content_to_text(m.content)
        if m.type == "system":
            payload.append({"role": "system", "content": text})
        elif m.type == "human":
            payload.append({"role": "user", "content": text})
        elif m.type == "ai":
            tool_calls = getattr(m, "tool_calls", None) or []
            openai_tcs = (
                _lc_tool_calls_to_openai(tool_calls)
                if tool_calls
                else (m.additional_kwargs or {}).get("tool_calls")
            )
            item: dict[str, Any] = {"role": "assistant", "content": text or None}
            if openai_tcs:
                item["tool_calls"] = openai_tcs
            payload.append(item)
        elif m.type == "tool":
            payload.append(
                {
                    "role": "tool",
                    "tool_call_id": getattr(m, "tool_call_id", "") or "",
                    "content": text,
                }
            )
        else:
            payload.append({"role": "user", "content": text})
    return payload


def _openai_tools(tools: list[Any] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    converted = []
    for t in tools:
        if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
            converted.append(t)
        else:
            converted.append(convert_to_openai_tool(t))
    return converted


def _parse_openai_tool_calls(raw_tcs: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    parsed = []
    for tc in raw_tcs or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        invalid = False
        if isinstance(raw_args, dict):
            args = raw_args
        else:
            try:
                obj = json.loads(raw_args or "{}")
                args = obj if isinstance(obj, dict) else {}
            except (json.JSONDecodeError, TypeError):
                args = {"_invalid_arguments": str(raw_args)[:300]}
                invalid = True
        entry = {
            "name": str(fn.get("name") or ""),
            "args": args,
            "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
            "type": "tool_call",
        }
        if invalid:
            entry["invalid"] = True
        parsed.append(entry)
    return parsed


class RagChatModel(BaseChatModel):
    """将现有 LLMClient 适配为 LangChain BaseChatModel，复用密钥、重试与降级设置。"""

    client: Any

    @property
    def _llm_type(self) -> str:
        return "vehicle-rag-llmclient"

    def bind_tools(
        self,
        tools: list[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable:
        """langchain-core 0.3 的 BaseChatModel.bind_tools 默认抛 NotImplementedError，这里显式实现。"""
        converted = _openai_tools(list(tools))
        return self.bind(tools=converted, tool_choice=tool_choice, **kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        payload = _messages_to_openai(messages)
        tools = _openai_tools(kwargs.get("tools"))
        tool_choice = kwargs.get("tool_choice")
        if isinstance(tool_choice, dict) and "name" in tool_choice and "type" not in tool_choice:
            tool_choice = {"type": "function", "function": {"name": tool_choice["name"]}}
        temperature = kwargs.get("temperature", 0.0)
        max_tokens = kwargs.get("max_tokens")

        if hasattr(self.client, "chat_message"):
            msg = self.client.chat_message(
                payload,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                tool_choice=tool_choice,
            )
        else:
            # 兼容仅实现旧 chat_messages 接口的外部测试替身（无工具调用）
            text = self.client.chat_messages(payload, temperature=temperature, max_tokens=max_tokens)
            msg = {"role": "assistant", "content": text}

        content = msg.get("content") or ""
        if stop and content:
            positions = [content.find(s) for s in stop if s and content.find(s) >= 0]
            if positions:
                content = content[: min(positions)]
        tool_calls = _parse_openai_tool_calls(msg.get("tool_calls"))
        ai_message = AIMessage(
            content=content,
            tool_calls=tool_calls,
            response_metadata={"model": self.client.model, "provider": self.client.provider}
            if hasattr(self.client, "model")
            else {},
        )
        return ChatResult(generations=[ChatGeneration(message=ai_message)])
