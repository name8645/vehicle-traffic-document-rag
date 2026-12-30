"""POST /agent/chat：LangGraph 编排入口，与原 POST /chat 并存。

- 复用 ChatRequest 参数校验（含 config/top_k/city/use_rewrite/attachment_ids/mode）。
- mode=json 返回 ChatResponse 兼容结构 + steps + tool_calls；mode=stream 返回与 /chat 同序的 SSE 事件，
  并在 references/done 事件内附带 steps/tool_calls，前端现有 SSE 解析器无需改动。
- 未安装 requirements-agent.txt 时原应用正常启动，仅本路由返回 503 AGENT_DEPENDENCY_MISSING。
"""
from __future__ import annotations

import importlib.util
import logging
import uuid
from collections.abc import Iterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import Field

from app.config import get_settings
from app.errors import AppError, GenerationError
from app.generation.llm import sanitize_error
from app.generation.prompts import PROMPT_VERSION
from app.logging_utils import Timer
from app.schemas import ChatRequest, ChatResponse

logger = logging.getLogger("vehicle_rag.agent")

router = APIRouter(prefix="/agent", tags=["agent"])


class AgentChatResponse(ChatResponse):
    steps: list[str] = Field(default_factory=list)
    tool_calls: list[dict] = Field(default_factory=list)


class AgentDependencyError(AppError):
    code = "AGENT_DEPENDENCY_MISSING"
    status_code = 503


def _ensure_agent_deps() -> None:
    if importlib.util.find_spec("langchain_core") is None or importlib.util.find_spec("langgraph") is None:
        raise AgentDependencyError(
            "LangGraph 可选依赖未安装，请先执行 pip install -r requirements-agent.txt",
            {"install": "pip install -r requirements-agent.txt"},
        )


@router.post("/chat", response_model=AgentChatResponse)
def agent_chat(req: ChatRequest):
    _ensure_agent_deps()
    from app.api.chat import _log, _sse
    from app.agent import build_graph

    timer = Timer()
    trace_id = uuid.uuid4().hex[:12]
    try:
        compiled = build_graph().compile()
        final_state = compiled.invoke(
            {
                "query": req.query,
                "mode": req.mode,
                "config": req.config,
                "top_k": req.top_k,
                "city": req.city,
                "use_rewrite": req.use_rewrite,
                "attachment_ids": list(req.attachment_ids or []),
                "trace_id": trace_id,
            }
        )
    except AppError:
        raise
    except Exception as e:
        key = get_settings().llm_api_key
        reason = sanitize_error(f"{type(e).__name__}: {e}", key)
        logger.exception("Agent 图执行失败 trace_id=%s", trace_id)
        raise GenerationError("Agent 编排执行失败", {"reason": reason, "trace_id": trace_id}) from e

    latency = timer.ms()
    answer = final_state.get("answer") or ""
    citations = final_state.get("citations") or []
    refused = bool(final_state.get("refused", False))
    degraded = bool(final_state.get("degraded", False))
    degraded_reason = final_state.get("degraded_reason") or ""
    judge_verdict = final_state.get("judge_verdict") or ""
    provider = final_state.get("llm_provider") or ""
    model = final_state.get("llm_model") or ""
    generation_source = final_state.get("generation_source") or ("refused" if refused else "")
    steps = list(final_state.get("steps") or [])
    tool_calls = list(final_state.get("tool_calls") or [])

    response = AgentChatResponse(
        answer=answer,
        citations=citations,
        hit=bool(final_state.get("hit", not refused)),
        refused=refused,
        degraded=degraded,
        degraded_reason=degraded_reason,
        latency_ms=latency,
        trace_id=trace_id,
        judge_verdict=judge_verdict,
        llm_provider=provider,
        llm_model=model,
        generation_source=generation_source,
        attachment_ids=list(req.attachment_ids or []),
        steps=steps,
        tool_calls=tool_calls,
    )

    if req.mode == "json":
        _log(
            req, trace_id, len(citations), refused, degraded, latency,
            judge_verdict, provider, model, generation_source, degraded_reason,
            list(req.attachment_ids or []),
        )
        return response

    decision = final_state.get("decision")

    def event_stream() -> Iterator[str]:
        yield _sse(
            "references",
            {
                "trace_id": trace_id,
                "citations": [c.model_dump() for c in citations],
                "refused": refused,
                "confidence": getattr(decision, "score", 0.0),
                "refusal_signal": getattr(decision, "signal", ""),
                "threshold_refused": getattr(decision, "threshold_refused", False),
                "judge_verdict": judge_verdict,
                "prompt_version": PROMPT_VERSION,
                "llm_provider": provider,
                "llm_model": model,
                "attachment_ids": list(req.attachment_ids or []),
                "steps": steps,
                "tool_calls": tool_calls,
            },
        )
        yield _sse("delta", {"text": answer})
        yield _sse(
            "done",
            {
                "hit": response.hit,
                "refused": refused,
                "degraded": degraded,
                "degraded_reason": degraded_reason,
                "confidence": getattr(decision, "score", 0.0),
                "refusal_signal": getattr(decision, "signal", ""),
                "threshold_refused": getattr(decision, "threshold_refused", False),
                "judge_verdict": judge_verdict,
                "latency_ms": latency,
                "llm_provider": provider,
                "llm_model": model,
                "generation_source": generation_source,
                "attachment_ids": list(req.attachment_ids or []),
                "steps": steps,
                "tool_calls": tool_calls,
            },
        )
        _log(
            req, trace_id, len(citations), refused, degraded, latency,
            judge_verdict, provider, model, generation_source, degraded_reason,
            list(req.attachment_ids or []),
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
