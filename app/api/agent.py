"""POST /agent/chat：LangGraph 编排入口，与原 POST /chat 并存。

- 复用 ChatRequest 参数校验（含 config/top_k/city/use_rewrite/attachment_ids/mode）。
- mode=json 返回 ChatResponse 兼容结构 + steps + tool_calls；编译图单例缓存，避免每请求重编译。
- mode=stream 先出 references（含 steps/tool_calls），再接 llm.stream 真 token 分块输出 delta，
  最后 done 附带 steps/tool_calls，前端现有 SSE 解析器无需改动。
- 未安装 requirements-agent.txt 时原应用正常启动，仅本路由返回 503 AGENT_DEPENDENCY_MISSING。
"""
from __future__ import annotations

import importlib.util
import inspect
import logging
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Header
from fastapi.responses import StreamingResponse
from pydantic import Field

from app.attachment_store import normalize_owner
from app.config import get_settings
from app.errors import AppError, GenerationError
from app.generation.citations import refine_matched_quotes, separate_refusal_citations
from app.generation.llm import LLMClient, fallback_answer, local_fallback_client, sanitize_error
from app.generation.prompts import PROMPT_VERSION
from app.logging_utils import Timer
from app.retrieval.query_rewrite import CONFIG_D_NOTE
from app.schemas import ChatRequest, ChatResponse

logger = logging.getLogger("vehicle_rag.agent")

router = APIRouter(prefix="/agent", tags=["agent"])

REFUSAL_MARKER = "资料中未找到相关内容"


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


def _initial_state(req: ChatRequest, trace_id: str, owner_id: str = "default") -> dict[str, Any]:
    return {
        "owner_id": owner_id,
        "query": req.query,
        "mode": req.mode,
        "config": req.config,
        "top_k": req.top_k,
        "city": req.city,
        "use_rewrite": req.use_rewrite,
        "attachment_ids": list(req.attachment_ids or []),
        "trace_id": trace_id,
    }


def _make_graph(final_answer: bool) -> Any:
    """流式模式跳过图内 generate，由本模块接 llm.stream；兼容只接受 0 参数的注入工厂。"""
    import app.agent as agent_pkg

    if "final_answer" in inspect.signature(agent_pkg.build_graph).parameters:
        graph = agent_pkg.build_graph(final_answer=final_answer)
    else:
        graph = agent_pkg.build_graph()
    return graph.compile()


@router.post("/chat", response_model=AgentChatResponse)
def agent_chat(
    req: ChatRequest,
    x_owner_id: str | None = Header(default=None, alias="X-Owner-Id"),
):
    _ensure_agent_deps()
    from app.api.chat import _log, _sse
    from app.agent import get_compiled_graph

    timer = Timer()
    trace_id = uuid.uuid4().hex[:12]
    try:
        compiled = get_compiled_graph() if req.mode == "json" else _make_graph(False)
        final_state = compiled.invoke(_initial_state(req, trace_id, normalize_owner(x_owner_id)))
    except AppError:
        raise
    except Exception as e:
        key = get_settings().llm_api_key
        reason = sanitize_error(f"{type(e).__name__}: {e}", key)
        logger.exception("Agent 图执行失败 trace_id=%s", trace_id)
        raise GenerationError("Agent 编排执行失败", {"reason": reason, "trace_id": trace_id}) from e

    steps = list(final_state.get("steps") or [])
    tool_calls = list(final_state.get("tool_calls") or [])
    citations = list(final_state.get("citations") or [])
    decision = final_state.get("decision")
    judge_verdict = final_state.get("judge_verdict") or ""
    provider = final_state.get("llm_provider") or ""
    model = final_state.get("llm_model") or ""
    refused = bool(final_state.get("refused", False))
    degraded = bool(final_state.get("degraded", False))
    degraded_reason = final_state.get("degraded_reason") or ""
    answer = final_state.get("answer") or ""
    generation_source = final_state.get("generation_source") or ("refused" if refused else "")

    hits = list(final_state.get("hits") or [])

    def _reference_payload(
        visible: list | None = None,
        nearby: list | None = None,
        is_refused: bool | None = None,
    ) -> dict[str, Any]:
        vis = citations if visible is None else visible
        near = [] if nearby is None else nearby
        ref = refused if is_refused is None else is_refused
        return {
            "trace_id": trace_id,
            "citations": [c.model_dump() for c in vis],
            "nearby_unadopted_hits": [c.model_dump() for c in near],
            "refused": ref,
            "confidence": getattr(decision, "score", 0.0),
            "refusal_signal": getattr(decision, "signal", ""),
            "threshold_refused": getattr(decision, "threshold_refused", False),
            "judge_verdict": judge_verdict,
            "prompt_version": PROMPT_VERSION,
            "llm_provider": provider,
            "llm_model": model,
            "attachment_ids": list(req.attachment_ids or []),
            "config_note": CONFIG_D_NOTE if (req.config == "D" or req.use_rewrite) else "",
            "steps": steps,
            "tool_calls": tool_calls,
        }

    def _done_payload(ans: str, is_refused: bool, is_degraded: bool, reason: str, source: str, latency: int) -> dict[str, Any]:
        visible = [] if is_refused else refine_matched_quotes(citations, hits, req.query, ans)
        return {
            "citations": [c.model_dump() for c in visible],
            "nearby_unadopted_hits": [c.model_dump() for c in (citations if is_refused else [])],
            "hit": not is_refused,
            "refused": is_refused,
            "degraded": is_degraded,
            "degraded_reason": reason,
            "confidence": getattr(decision, "score", 0.0),
            "refusal_signal": getattr(decision, "signal", ""),
            "threshold_refused": getattr(decision, "threshold_refused", False),
            "judge_verdict": judge_verdict,
            "latency_ms": latency,
            "llm_provider": provider,
            "llm_model": model,
            "generation_source": source,
            "attachment_ids": list(req.attachment_ids or []),
            "config_note": CONFIG_D_NOTE if (req.config == "D" or req.use_rewrite) else "",
            "steps": steps,
            "tool_calls": tool_calls,
            "answer_chars": len(ans),
        }

    if req.mode == "json":
        latency = timer.ms()
        visible_citations = [] if refused else refine_matched_quotes(citations, hits, req.query, answer)
        nearby_hits = citations if refused else []
        response = AgentChatResponse(
            answer=answer,
            citations=visible_citations,
            nearby_unadopted_hits=nearby_hits,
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
            config_note=CONFIG_D_NOTE if (req.config == "D" or req.use_rewrite) else "",
            steps=steps,
            tool_calls=tool_calls,
        )
        _log(
            req, trace_id, len(visible_citations), refused, degraded, latency,
            judge_verdict, provider, model, generation_source, degraded_reason,
            list(req.attachment_ids or []),
        )
        return response

    def event_stream() -> Iterator[str]:
        nonlocal provider, model
        visible_initial, nearby_initial = separate_refusal_citations(citations, refused)
        yield _sse("references", _reference_payload(visible_initial, nearby_initial, refused))
        chunks: list[str] = []
        source = generation_source
        is_refused = refused
        is_degraded = degraded
        reason = degraded_reason

        if answer:
            # 注入工厂未跳过 generate 节点时，仍将完整答案分块推送，保证多 delta 事件序列
            for i in range(0, len(answer), 16):
                piece = answer[i : i + 16]
                chunks.append(piece)
                yield _sse("delta", {"text": piece})
        else:
            from app.generation.refusal import refusal_response

            llm = LLMClient()
            provider = getattr(llm, "provider", None) or provider
            model = getattr(llm, "model", None) or model
            settings = get_settings()
            context = final_state.get("context") or ""
            hist = final_state.get("hits") or []
            if refused:
                piece = refusal_response()
                chunks.append(piece)
                yield _sse("delta", {"text": piece})
                source = "refused"
            elif getattr(llm, "available", False):
                key = getattr(getattr(llm, "settings", None), "llm_api_key", None)
                try:
                    for piece in llm.stream(req.query, context):
                        chunks.append(piece)
                        yield _sse("delta", {"text": piece})
                    source = "llm"
                except Exception as e:
                    api_reason = sanitize_error(f"{type(e).__name__}: {e}", key)
                    fb = (
                        local_fallback_client(settings, llm)
                        if getattr(llm, "provider", "") == "api" and settings.llm_api_fallback_to_local
                        else None
                    )
                    if fb is not None:
                        try:
                            for piece in fb.stream(req.query, context):
                                chunks.append(piece)
                                yield _sse("delta", {"text": piece})
                            provider, model = getattr(fb, "provider", provider), getattr(fb, "model", model)
                            is_degraded = True
                            reason = f"流式调用失败，已自动切换本地模型：{api_reason}"[:300]
                            source = "llm_local_fallback"
                        except Exception:
                            piece = fallback_answer(hist, citations)
                            chunks.append(piece)
                            yield _sse("delta", {"text": piece})
                            is_degraded = True
                            reason = sanitize_error(f"流式与本地模型均失败：{api_reason}", key)
                            source = "fallback"
                    else:
                        piece = fallback_answer(hist, citations)
                        chunks.append(piece)
                        yield _sse("delta", {"text": piece})
                        is_degraded = True
                        reason = api_reason
                        source = "fallback"
            else:
                piece = fallback_answer(hist, citations)
                chunks.append(piece)
                yield _sse("delta", {"text": piece})
                is_degraded = True
                reason = "当前模型服务未配置 API Key"
                source = "fallback"

        final_text = "".join(chunks)
        if final_text and REFUSAL_MARKER in final_text and not is_refused:
            is_refused, source = True, "llm_refusal"
            yield _sse("references", _reference_payload([], citations, True))
        steps.append(f"generate:完成（{source}，流式 {len(chunks)} 个 delta）")
        latency = timer.ms()
        yield _sse("done", _done_payload(final_text, is_refused, is_degraded, reason, source, latency))
        _log(
            req, trace_id, len(citations), is_refused, is_degraded, latency,
            judge_verdict, provider, model, source, reason,
            list(req.attachment_ids or []),
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
