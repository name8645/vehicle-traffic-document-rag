"""POST /chat：SSE 流式（先出引用，再出答案）与 JSON 非流式。

流式顺序：references → delta* →（异常时 error）→ done；LLM 未配置或调用失败时降级返回检索片段与引用。
JSON 与流式共用同一拒答判据与“答案自拒答”识别口径，并在响应中携带当前模型服务（provider/model）用于追踪。
"""
from __future__ import annotations

import json
import uuid
from collections.abc import Iterator

from fastapi import APIRouter, Header
from fastapi.responses import StreamingResponse

from app.agent.memory import get_session_store, resolve_standalone_query
from app.attachment_store import build_chat_hits, normalize_owner
from app.config import get_settings
from app.errors import IndexNotReadyError, RetrievalError
from app.generation.citations import build_context, refine_matched_quotes, separate_refusal_citations
from app.generation.judge import get_default_judges
from app.generation.llm import LLMClient, fallback_answer, local_fallback_client, sanitize_error
from app.generation.prompts import PROMPT_VERSION, REFUSAL_MESSAGE
from app.generation.refusal import RefusalDecision, decide_refusal, refusal_response
from app.logging_utils import Timer, log_request
from app.retrieval.query_rewrite import CONFIG_D_NOTE
from app.retrieval.hybrid import HybridRetriever
from app.schemas import ChatRequest, ChatResponse, Citation, RetrievalTrace, RetrievedHit

router = APIRouter(prefix="/chat", tags=["chat"])

REFUSAL_MARKER = "资料中未找到相关内容"


def _get_judges():
    """默认判官单例（与评测/脚本共用；切换模型后按 settings 动态生效）。"""
    return get_default_judges()


def _llm_identity(llm: LLMClient) -> tuple[str, str]:
    s = get_settings()
    provider = getattr(llm, "provider", None)
    model = getattr(llm, "model", None)
    if not isinstance(provider, str) or not provider:
        provider = s.llm_provider or "local"
    if not isinstance(model, str) or not model:
        model = s.llm_model
    return provider, model


def _is_self_refusal(text: str) -> bool:
    return REFUSAL_MARKER in (text or "")


def _config_note(req: ChatRequest) -> str:
    return CONFIG_D_NOTE if (req.config == "D" or req.use_rewrite) else ""


def _session_context(
    req: ChatRequest, owner_id: str | None
) -> tuple[str, bool, str, str, ChatRequest]:
    """会话存在时做指代消解并把历史摘要/近期原文作为上下文前缀；无 session_id 零开销。"""
    store = get_session_store()
    if not req.session_id or not store.get_session(req.session_id, owner_id):
        return req.query, False, "", "", req
    history = store.get_messages(req.session_id, owner_id)
    standalone, used, reason = resolve_standalone_query(req.query, history)
    history_ctx, _ = store.build_context(req.session_id, owner_id)
    effective = req.model_copy(update={"query": standalone}) if standalone != req.query else req
    return standalone, used, reason, history_ctx, effective


def _persist_turn(
    req: ChatRequest, owner_id: str | None, original_query: str,
    answer: str, citations: list[Citation], trace_id: str,
) -> None:
    if not req.session_id:
        return
    store = get_session_store()
    if not store.get_session(req.session_id, owner_id):
        return
    store.append_message(
        req.session_id, "user", original_query,
        attachment_ids=list(req.attachment_ids or []), owner_id=owner_id,
    )
    store.append_message(
        req.session_id, "assistant", answer,
        citations=[c.model_dump() for c in citations], run_id=trace_id, owner_id=owner_id,
    )


def _prepare(
    req: ChatRequest, owner_id: str | None = None
) -> tuple[RetrievalTrace, list[RetrievedHit], list[Citation], str, object]:
    # 先校验附件存在性、归属与就绪状态，避免附件未就绪时白跑检索与 LLM 判官
    attachment_hits, _ = build_chat_hits(list(req.attachment_ids or []), query=req.query, owner_id=owner_id)
    try:
        retriever = HybridRetriever()
        counts = retriever.counts()
        if counts.get("vector", 0) == 0 or counts.get("bm25", 0) == 0:
            raise IndexNotReadyError(
                "索引未就绪或两路索引不一致，先执行 POST /ingest 或 scripts/run_ingest.py",
                {"counts": counts},
            )
        trace = retriever.retrieve(
            req.query,
            config=req.config,
            top_k=req.top_k,
            city=req.city,
            use_rewrite=req.use_rewrite,
        )
    except IndexNotReadyError:
        raise
    except (ImportError, FileNotFoundError) as e:
        raise IndexNotReadyError("索引未就绪，先执行入库与建索引", {"reason": f"{type(e).__name__}: {e}"}) from e
    except ValueError as e:
        raise RetrievalError(f"检索参数错误：{e}", {"reason": str(e)}) from e
    except Exception as e:
        raise RetrievalError("检索失败，请检查索引与服务日志", {"reason": f"{type(e).__name__}: {e}"}) from e

    # 附件片段与知识库命中统一编号进【资料】，复用引用、判官、LLM 自拒答与离线摘录降级
    combined_hits = [*trace.final_hits, *attachment_hits]
    trace.final_hits = combined_hits
    context, citations = build_context(combined_hits, query=req.query)
    decision = decide_refusal(trace, judges=_get_judges())
    if attachment_hits and decision.refused:
        # 用户显式附加文件时，不因库内 top1 阈值误拒附件问题；最终仍受 LLM 无依据自拒答约束
        decision = RefusalDecision(
            False,
            decision.threshold_refused,
            decision.signal,
            decision.score,
            decision.judge_verdict,
            "已提供用户附件，交由生成模型依据资料作答并执行无依据自拒答检查",
        )
    return trace, combined_hits, citations, context, decision


def _sse(event: str, data: dict) -> str:
    # allow_nan=False：避免 NaN/Infinity 写出非法 JSON 破坏 SSE 解析
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, allow_nan=False)}\n\n"


def _log(
    req: ChatRequest,
    trace_id: str,
    citation_count: int,
    refused: bool,
    degraded: bool,
    latency_ms: float,
    judge_verdict: str = "",
    llm_provider: str = "",
    llm_model: str = "",
    generation_source: str = "",
    degraded_reason: str = "",
    attachment_ids: list[str] | None = None,
) -> None:
    log_request(
        {
            "trace_id": trace_id,
            "query": req.query,
            "config": req.config,
            "top_k": req.top_k,
            "mode": req.mode,
            "city": req.city,
            "hit_count": citation_count,
            "refused": refused,
            "judge_verdict": judge_verdict,
            "degraded": degraded,
            "degraded_reason": degraded_reason[:200],
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "generation_source": generation_source,
            "prompt_version": PROMPT_VERSION,
            "attachment_ids": list(attachment_ids or []),
            "attachment_count": len(attachment_ids or []),
            "latency_ms": latency_ms,
        }
    )


@router.post("")
def chat(
    req: ChatRequest,
    x_owner_id: str | None = Header(default=None, alias="X-Owner-Id"),
):
    timer = Timer()
    trace_id = uuid.uuid4().hex[:12]
    owner = normalize_owner(x_owner_id)
    original_query = req.query
    standalone, rewrite_used, rewrite_reason, history_ctx, effective = _session_context(req, owner)
    trace, hits, citations, context, decision = _prepare(effective, owner_id=owner)
    if history_ctx:
        context = history_ctx + "\n\n【本次检索资料】\n" + context
    req = effective
    settings = get_settings()
    llm = LLMClient()
    provider, model = _llm_identity(llm)
    refused = decision.refused
    hit = not refused
    answer = refusal_response() if refused else ""

    if req.mode == "json":
        degraded = False
        degraded_reason = ""
        generation_source = "refused" if refused else ""
        if not refused:
            if llm.available:
                try:
                    answer = llm.generate(req.query, context)
                    if _is_self_refusal(answer):
                        refused = True
                        hit = False
                        generation_source = "llm_refusal"
                    else:
                        hit = True
                        generation_source = "llm"
                except Exception as e:
                    api_reason = sanitize_error(
                        f"{type(e).__name__}: {e}", getattr(getattr(llm, "settings", None), "llm_api_key", None)
                    )
                    fb = (
                        local_fallback_client(settings, llm)
                        if llm.provider == "api" and settings.llm_api_fallback_to_local
                        else None
                    )
                    if fb is not None:
                        try:
                            answer = fb.generate(req.query, context)
                            provider, model = fb.provider, fb.model
                            degraded = True
                            degraded_reason = f"API 调用失败，已自动切换本地模型：{api_reason}"[:300]
                            refused = _is_self_refusal(answer)
                            hit = not refused
                            generation_source = "llm_refusal" if refused else "llm_local_fallback"
                        except Exception as fe:
                            answer = fallback_answer(hits, citations)
                            degraded = True
                            degraded_reason = sanitize_error(
                                f"API 与本地模型均失败：{api_reason} / {type(fe).__name__}: {fe}",
                                getattr(getattr(llm, "settings", None), "llm_api_key", None),
                            )
                            hit = True
                            generation_source = "fallback"
                    else:
                        answer = fallback_answer(hits, citations)
                        degraded = True
                        degraded_reason = api_reason
                        hit = True
                        generation_source = "fallback"
            else:
                answer = fallback_answer(hits, citations)
                degraded = True
                degraded_reason = "当前模型服务未配置 API Key"
                hit = True
                generation_source = "fallback"
        latency = timer.ms()
        visible_citations = (
            [] if refused else refine_matched_quotes(citations, hits, req.query, answer)
        )
        nearby_hits = citations if refused else []
        _persist_turn(req, owner, original_query, answer, visible_citations, trace_id)
        _log(
            req, trace_id, len(visible_citations), refused, degraded, latency,
            decision.judge_verdict, provider, model, generation_source, degraded_reason,
            list(req.attachment_ids or []),
        )
        return ChatResponse(
            answer=answer,
            citations=visible_citations,
            nearby_unadopted_hits=nearby_hits,
            hit=hit,
            refused=refused,
            degraded=degraded,
            degraded_reason=degraded_reason,
            latency_ms=latency,
            trace_id=trace_id,
            judge_verdict=decision.judge_verdict,
            llm_provider=provider,
            llm_model=model,
            generation_source=generation_source,
            attachment_ids=list(req.attachment_ids or []),
            config_note=_config_note(req),
            standalone_query=standalone,
            rewrite_used=rewrite_used,
            session_id=req.session_id,
        )

    def event_stream() -> Iterator[str]:
        refused_final = refused
        hit_final = not refused
        degraded_local = False
        degraded_reason_local = ""
        provider_final, model_final = provider, model
        source = "refused" if refused else ""

        def _reference_event(visible: list[Citation], nearby: list[Citation], is_refused: bool) -> str:
            return _sse(
                "references",
                {
                    "trace_id": trace_id,
                    "citations": [c.model_dump() for c in visible],
                    "nearby_unadopted_hits": [c.model_dump() for c in nearby],
                    "refused": is_refused,
                    "confidence": decision.score,
                    "refusal_signal": decision.signal,
                    "threshold_refused": decision.threshold_refused,
                    "judge_verdict": decision.judge_verdict,
                    "prompt_version": PROMPT_VERSION,
                    "llm_provider": provider_final,
                    "llm_model": model_final,
                    "attachment_ids": list(req.attachment_ids or []),
                    "config_note": _config_note(req),
                    "standalone_query": standalone,
                    "rewrite_used": rewrite_used,
                },
            )

        visible_initial, nearby_initial = separate_refusal_citations(citations, refused)
        yield _reference_event(visible_initial, nearby_initial, refused)
        full_text = ""
        try:
            if refused:
                source = "refused"
                yield _sse("delta", {"text": refusal_response()})
            elif llm.available:
                emitted = False
                try:
                    for chunk in llm.stream(req.query, context):
                        if not chunk:
                            continue
                        emitted = True
                        full_text += chunk
                        yield _sse("delta", {"text": chunk})
                except Exception as e:
                    degraded_local = True
                    api_reason = sanitize_error(
                        f"{type(e).__name__}: {e}", getattr(getattr(llm, "settings", None), "llm_api_key", None)
                    )
                    degraded_reason_local = api_reason
                    if not emitted:
                        fb = (
                            local_fallback_client(settings, llm)
                            if llm.provider == "api" and settings.llm_api_fallback_to_local
                            else None
                        )
                        if fb is not None:
                            try:
                                full_text = ""
                                for chunk in fb.stream(req.query, context):
                                    if not chunk:
                                        continue
                                    full_text += chunk
                                    yield _sse("delta", {"text": chunk})
                                provider_final, model_final = fb.provider, fb.model
                                degraded_reason_local = f"API 调用失败，已自动切换本地模型：{api_reason}"[:300]
                                if _is_self_refusal(full_text):
                                    refused_final = True
                                    hit_final = False
                                    source = "llm_refusal"
                                    yield _reference_event([], citations, True)
                                else:
                                    source = "llm_local_fallback"
                            except Exception as fe:
                                local_reason = sanitize_error(
                                    f"{type(fe).__name__}: {fe}",
                                    getattr(getattr(fb, "settings", None), "llm_api_key", None),
                                )
                                degraded_reason_local = sanitize_error(
                                    f"API 与本地模型均失败：{api_reason} / {local_reason}",
                                    getattr(getattr(llm, "settings", None), "llm_api_key", None),
                                )
                                source = "fallback"
                                yield _sse("delta", {"text": fallback_answer(hits, citations)})
                        else:
                            source = "fallback"
                            yield _sse("delta", {"text": fallback_answer(hits, citations)})
                    else:
                        source = "llm"
                        yield _sse(
                            "error",
                            {
                                "code": "STREAM_INTERRUPTED",
                                "message": "大模型流式生成中断，已保留已输出内容，可重试",
                                "detail": degraded_reason_local,
                            },
                        )
                if not degraded_local:
                    source = "llm"
                    if _is_self_refusal(full_text):
                        refused_final = True
                        hit_final = False
                        source = "llm_refusal"
                        yield _reference_event([], citations, True)
            else:
                degraded_local = True
                degraded_reason_local = "当前模型服务未配置 API Key"
                source = "fallback"
                yield _sse("delta", {"text": fallback_answer(hits, citations)})
        except Exception as e:
            degraded_reason_local = degraded_reason_local or sanitize_error(
                f"{type(e).__name__}: {e}", getattr(getattr(llm, "settings", None), "llm_api_key", None)
            )
            yield _sse(
                "error",
                {"code": "GENERATION_ERROR", "message": "生成过程异常，请稍后重试", "detail": degraded_reason_local},
            )
        latency = timer.ms()
        visible_final = (
            [] if refused_final else refine_matched_quotes(citations, hits, req.query, full_text)
        )
        yield _sse(
            "done",
            {
                "citations": [c.model_dump() for c in visible_final],
                "nearby_unadopted_hits": [c.model_dump() for c in (citations if refused_final else [])],
                "hit": hit_final,
                "refused": refused_final,
                "degraded": degraded_local,
                "degraded_reason": degraded_reason_local,
                "confidence": decision.score,
                "refusal_signal": decision.signal,
                "threshold_refused": decision.threshold_refused,
                "judge_verdict": decision.judge_verdict,
                "latency_ms": latency,
                "llm_provider": provider_final,
                "llm_model": model_final,
                "generation_source": source,
                "attachment_ids": list(req.attachment_ids or []),
                "config_note": _config_note(req),
                "standalone_query": standalone,
                "rewrite_used": rewrite_used,
                "session_id": req.session_id,
            },
        )
        _persist_turn(req, owner, original_query, full_text or answer, visible_final, trace_id)
        _log(
            req, trace_id, len(visible_final), refused_final, degraded_local, latency,
            decision.judge_verdict, provider_final, model_final, source, degraded_reason_local,
            list(req.attachment_ids or []),
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
