"""LangGraph 状态图：router → call_tools（≤MAX_TOOL_ROUNDS 轮）→ decide → generate / END。

只新增编排层，复用现有 HybridRetriever、build_context、decide_refusal、LLMClient 与降级函数。
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from app.agent.llm_adapter import RagChatModel
from app.agent.state import AgentState
from app.agent.tools import _run_retrieve, compact_tool_json, run_tool_for_graph
from app.agent.tools import TOOLS, TOOLS_BY_NAME
from app.attachment_store import build_chat_hits
from app.config import get_settings
from app.errors import AppError
from app.generation.citations import build_context
from app.generation.judge import get_default_judges
from app.generation.llm import LLMClient, fallback_answer, local_fallback_client, sanitize_error
from app.generation.prompts import SYSTEM_PROMPT
from app.generation.refusal import RefusalDecision, decide_refusal, refusal_response
from app.schemas import Citation, RetrievalTrace, RetrievedHit

MAX_TOOL_ROUNDS = 2
MAX_TOOL_CALLS_PER_ROUND = 3
MAX_CONTEXT_CHARS = 9000
REFUSAL_MARKER = "资料中未找到相关内容"

# 路由节点专用提示词：不直接套用答案生成 SYSTEM_PROMPT。
# 实测 qwen3.5-9b 在路由节点看到答案生成 SYSTEM_PROMPT 时会凭记忆直接作答并编造 [1] 引用而不调用工具；
# 最终生成节点仍严格使用原 SYSTEM_PROMPT + llm.generate(query, context)，与 /chat 口径一致。
ROUTER_SYSTEM_PROMPT = """你是车辆交管法规知识库的检索路由器。
你的唯一职责是调用给定的只读检索工具收集资料，暂不直接回答用户问题（最终答案由后续节点统一撰写）。
1. 只能调用给定的 hybrid_retrieve（单项资料检索）和 compare_articles（两条规定/两个城市/两个口径对比）工具，不要虚构工具名。
2. 简单单事项调用 hybrid_retrieve；涉及两个独立对象对比、不同城市口径差异或明显多子问题时，调用 compare_articles 或多个 hybrid_retrieve。
3. 检索词保留车型、违法行为、分值/期限/数值口径与法规关键词；城市问题可传 city 参数。"""


class _UnavailableJudges:
    available = False


def _rule_tool_fallback(query: str) -> dict[str, Any]:
    """LLM 不可用或工具调用失败时的确定性规则路由（保守默认走混合检索）。"""
    q = query.strip()
    if re.search(r"对比|区别|差异|相比|不同之处", q):
        parts = [p.strip() for p in re.split(r"[；;]|分别|和|与|、", q) if len(p.strip()) >= 4]
        if len(parts) >= 2:
            return {"name": "compare_articles", "args": {"query_a": parts[0], "query_b": parts[1]}}
    return {"name": "hybrid_retrieve", "args": {"query": q}}


def _dedup_hits(hits: list[RetrievedHit]) -> list[RetrievedHit]:
    seen: set[str] = set()
    out: list[RetrievedHit] = []
    for h in hits or []:
        cid = h.chunk.chunk_id
        if cid not in seen:
            seen.add(cid)
            out.append(h)
    return out


def _merge_context(
    traces: list[RetrievalTrace],
    query: str,
    config: str,
    top_k: int,
    attachment_hits: list[RetrievedHit],
) -> tuple[RetrievalTrace, list[RetrievedHit], list[Citation], str]:
    """合并多轮/多工具检索结果，保持 chunk_id 去重与引用编号一致。"""
    vector_hits = _dedup_hits([h for t in traces for h in (t.vector_hits or [])])
    vector_hits.sort(key=lambda h: h.score, reverse=True)
    bm25_hits = _dedup_hits([h for t in traces for h in (t.bm25_hits or [])])[:20]
    fused_hits = _dedup_hits([h for t in traces for h in (t.fused_hits or [])])[:20]

    # 多工具命中跨查询的 rerank_score 不可直接横向比较，采用轮询交织保证每个子查询的证据席位；
    # 单 trace 时保持原顺序不变。知识库命中数上限与 /chat 的 top_k 一致，避免上下文稀释。
    lists = [list(t.final_hits or []) for t in traces]
    kb_pool: list[RetrievedHit] = []
    seen_kb: set[str] = set()
    pos = 0
    while True:
        added = False
        for lst in lists:
            if pos < len(lst):
                h = lst[pos]
                if h.chunk.chunk_id not in seen_kb:
                    seen_kb.add(h.chunk.chunk_id)
                    kb_pool.append(h)
                added = True
        if not added:
            break
        pos += 1
    kb_hits = kb_pool[: max(1, int(top_k or 5))]
    final_hits = [*kb_hits, *_dedup_hits(attachment_hits)]

    # 上下文长度预算：优先保留前序命中与用户附件，超预算时从知识库尾部裁剪，保证引用与上下文严格对齐
    context, citations = build_context(final_hits)
    while len(context) > MAX_CONTEXT_CHARS and len(final_hits) > max(1, len(attachment_hits)):
        removable = len(final_hits) - len(attachment_hits) - 1
        if removable < 0:
            break
        final_hits.pop(removable)
        context, citations = build_context(final_hits, query=query)

    trace = RetrievalTrace(
        config=config,
        query=query,
        vector_hits=vector_hits[:20],
        bm25_hits=bm25_hits,
        fused_hits=fused_hits,
        final_hits=list(final_hits),
        rewrite_used=any(bool(t.rewrite_used) for t in traces),
        rewritten_query=next((t.rewritten_query for t in traces if t.rewritten_query), ""),
    )
    hits = list(trace.final_hits)
    return trace, hits, citations, context


def _llm_identity(llm: Any) -> tuple[str, str]:
    s = get_settings()
    provider = getattr(llm, "provider", None)
    model = getattr(llm, "model", None)
    return (
        provider if isinstance(provider, str) and provider else (s.llm_provider or "local"),
        model if isinstance(model, str) and model else s.llm_model,
    )


def _is_self_refusal(text: str) -> bool:
    return REFUSAL_MARKER in (text or "")


def _has_more_rounds(state: AgentState) -> bool:
    return bool(state.get("needs_continue")) and int(state.get("tool_round") or 0) < MAX_TOOL_ROUNDS


def _is_refused(state: AgentState) -> bool:
    return bool(state.get("refused"))


def _generate_text(llm: Any, query: str, context: str) -> str:
    if hasattr(llm, "generate"):
        return llm.generate(query, context)
    return llm.chat_messages(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【资料】\n{context}\n\n【问题】\n{query}"},
        ],
        temperature=0.0,
    )


def build_graph(
    llm_factory: Callable[[], Any] | None = None,
    model_factory: Callable[[Any], Any] | None = None,
    judges: Any | None = None,
    final_answer: bool = True,
) -> StateGraph:
    """构建未编译的 StateGraph，便于调用方检查拓扑或自行 compile()。

    依赖通过参数注入以便单测替换；默认实现每次节点执行读取当前生效 LLMClient 配置。
    """
    get_llm = llm_factory or (lambda: LLMClient())
    make_model = model_factory or (lambda client: RagChatModel(client=client))

    def _judges():
        if judges is not None:
            return judges
        try:
            return get_default_judges()
        except Exception:
            return _UnavailableJudges()

    def router(state: AgentState) -> dict[str, Any]:
        query = state["query"]
        city = state.get("city") or None
        attachment_ids = list(state.get("attachment_ids") or [])
        # 与 /chat 一致：先校验附件存在与就绪状态（失败抛统一 AppError 信封），附件片段不入全局索引
        attachment_hits, _ = build_chat_hits(attachment_ids, query=query, owner_id=state.get("owner_id"))
        messages = [
            SystemMessage(content=ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=query + (f"\n（城市限定：{city}）" if city else "")),
        ]
        return {
            "query": query,
            "mode": state.get("mode") or "json",
            "config": state.get("config") or "C",
            "top_k": state.get("top_k") or 5,
            "city": city,
            "use_rewrite": bool(state.get("use_rewrite", False)),
            "attachment_ids": attachment_ids,
            "attachment_hits": attachment_hits,
            "messages": messages,
            "tool_calls": [],
            "steps": ["router:初始化工具路由上下文"],
            "tool_round": 0,
            "needs_continue": True,
            "traces": [],
        }

    def call_tools(state: AgentState) -> dict[str, Any]:
        steps = list(state.get("steps") or [])
        tool_records = list(state.get("tool_calls") or [])
        traces = list(state.get("traces") or [])
        messages = list(state.get("messages") or [])
        round_no = int(state.get("tool_round") or 0) + 1
        config = state.get("config") or "C"
        top_k = int(state.get("top_k") or 5)
        city = state.get("city")
        use_rewrite = bool(state.get("use_rewrite", False))

        # 第 1 轮先做原始问题基准检索锚定（约几十至几百毫秒），防止模型改写子查询导致核心法条被挤掉
        if not traces:
            anchor = _run_retrieve(
                state["query"], city, config, top_k, use_rewrite=use_rewrite
            )
            traces.append(anchor["trace"])
            steps.append("call_tools:原始问题基准检索锚定完成")

        llm = get_llm()
        api_key = getattr(getattr(llm, "settings", None), "llm_api_key", None)
        ai_msg: Any = None
        model_err = ""

        if getattr(llm, "available", False):
            try:
                bound = make_model(llm).bind_tools(TOOLS)
                ai_msg = bound.invoke(messages, max_tokens=512)
            except Exception as e:
                model_err = sanitize_error(f"{type(e).__name__}: {e}", api_key)
                steps.append(f"call_tools:模型工具调用异常，回退规则路由（{model_err[:80]}）")
        else:
            steps.append("call_tools:LLM 未配置 API Key，使用确定性规则路由")

        raw_tcs: list[dict[str, Any]] = []
        if ai_msg is not None:
            raw_tcs = list(getattr(ai_msg, "tool_calls", None) or [])
            messages.append(ai_msg if isinstance(ai_msg, AIMessage) else AIMessage(content=str(ai_msg)))

        executed_new_traces = 0
        needs_continue = False
        last_chosen = state.get("chosen_tool") or ""

        if raw_tcs:
            if len(raw_tcs) > MAX_TOOL_CALLS_PER_ROUND:
                steps.append(f"call_tools:单轮请求 {len(raw_tcs)} 个工具，截取前 {MAX_TOOL_CALLS_PER_ROUND} 个")
            for idx, tc in enumerate(raw_tcs):
                tc_id = tc.get("id") or f"call_round{round_no}_{idx}"
                name = str(tc.get("name") or "")
                args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                if idx >= MAX_TOOL_CALLS_PER_ROUND:
                    messages.append(
                        ToolMessage(content="超过单轮工具数量上限，本次未执行", tool_call_id=tc_id, name=name)
                    )
                    steps.append(f"call_tools:跳过超限工具 {name}")
                    continue

                fallback_reason = ""
                if name not in TOOLS_BY_NAME:
                    fallback_reason = f"非法工具名 {name or '(空)'}"
                try:
                    if fallback_reason:
                        raise ValueError(fallback_reason)
                    payload_json, new_traces = run_tool_for_graph(
                        name,
                        args,
                        default_city=city,
                        config=config,
                        top_k=top_k,
                        use_rewrite=use_rewrite,
                    )
                    traces.extend(new_traces)
                    executed_new_traces += len(new_traces)
                    tool_records.append(
                        {
                            "id": tc_id,
                            "name": name,
                            "args": args,
                            "round": round_no,
                            "status": "ok",
                            "ok": True,
                        }
                    )
                    steps.append(f"call_tools:第{round_no}轮执行 {name}")
                    tool_text = compact_tool_json(payload_json)
                    messages.append(ToolMessage(content=tool_text, tool_call_id=tc_id, name=name))
                    last_chosen = name
                except AppError:
                    # 索引未就绪/检索服务等基础设施错误必须按统一错误信封上抛，不能降级成模型拒答
                    raise
                except Exception as e:
                    reason = sanitize_error(f"{type(e).__name__}: {e}", api_key)
                    steps.append(f"call_tools:工具 {name} 失败（{reason[:80]}），回退 hybrid_retrieve")
                    try:
                        payload_json, new_traces = run_tool_for_graph(
                            "hybrid_retrieve",
                            {"query": state["query"]},
                            default_city=city,
                            config=config,
                            top_k=top_k,
                            use_rewrite=use_rewrite,
                        )
                        traces.extend(new_traces)
                        executed_new_traces += len(new_traces)
                        tool_records.append(
                            {
                                "id": tc_id,
                                "name": "hybrid_retrieve",
                                "args": {"query": state["query"]},
                                "round": round_no,
                                "status": "fallback",
                                "ok": True,
                                "fallback_for": name,
                                "reason": reason[:200],
                            }
                        )
                        tool_text = compact_tool_json(payload_json)
                    except Exception as fe:
                        tool_text = f'{{"error": "检索回退失败：{sanitize_error(str(fe), api_key)[:120]}"}}'
                        tool_records.append(
                            {
                                "id": tc_id,
                                "name": "hybrid_retrieve",
                                "args": {"query": state["query"]},
                                "round": round_no,
                                "status": "failed",
                                "ok": False,
                                "fallback_for": name,
                            }
                        )
                    messages.append(ToolMessage(content=tool_text, tool_call_id=tc_id, name="hybrid_retrieve"))
                    last_chosen = "hybrid_retrieve"

            # 模型显式发起了工具调用：进入下一轮让模型查看结果并决定补充或结束（受 MAX_TOOL_ROUNDS 限制）
            needs_continue = True
            chosen_tool = last_chosen
        else:
            chosen_tool = last_chosen
            if not tool_records:
                # 无任何检索证据时（模型未调用工具/不支持 tools/服务不可用）按规则兜底检索一次
                plan = _rule_tool_fallback(state["query"])
                try:
                    payload_json, new_traces = run_tool_for_graph(
                        plan["name"],
                        plan["args"],
                        default_city=city,
                        config=config,
                        top_k=top_k,
                        use_rewrite=use_rewrite,
                    )
                    traces.extend(new_traces)
                    tool_records.append(
                        {
                            "name": plan["name"],
                            "args": plan["args"],
                            "round": round_no,
                            "status": "rule_fallback",
                            "ok": True,
                        }
                    )
                    chosen_tool = plan["name"]
                    steps.append(f"call_tools:无 tool_calls，规则回退执行 {plan['name']} 获取证据")
                except Exception:
                    raise
            else:
                steps.append(f"call_tools:第{round_no}轮模型未再请求工具，结束工具循环")
            needs_continue = False

        merged_trace, hits, citations, context = _merge_context(
            traces, state["query"], config, top_k, state.get("attachment_hits") or []
        )
        if needs_continue:
            # 基于证据覆盖度的充分性判断：本轮已执行检索工具且产出足量证据时，
            # 不再强制进入下一轮空问模型「还要不要调工具」，省掉一次完整 LLM 往返。
            sufficient = executed_new_traces > 0 and len(hits) >= 1
            needs_continue = not sufficient and round_no < MAX_TOOL_ROUNDS
            if not needs_continue:
                steps.append(f"call_tools:第{round_no}轮证据覆盖充分，跳过冗余确认轮")
        return {
            "messages": messages,
            "tool_calls": tool_records,
            "steps": steps,
            "tool_round": round_no,
            "chosen_tool": chosen_tool,
            "needs_continue": needs_continue,
            "traces": traces,
            "trace": merged_trace,
            "hits": hits,
            "citations": citations,
            "context": context,
        }

    def decide(state: AgentState) -> dict[str, Any]:
        steps = list(state.get("steps") or [])
        trace = state.get("trace")
        if trace is None:
            trace, _, _, _ = _merge_context(
                [], state["query"], state.get("config") or "C", int(state.get("top_k") or 5), []
            )
        try:
            j = _judges()
        except Exception:
            j = _UnavailableJudges()
        try:
            decision = decide_refusal(trace, judges=j)
        except Exception:
            decision = decide_refusal(trace, judges=_UnavailableJudges())

        if state.get("attachment_hits") and decision.refused:
            # 与 /chat 完全一致：显式附件不被库内阈值误拒，仍交给生成模型做无依据自拒答检查
            decision = RefusalDecision(
                False,
                decision.threshold_refused,
                decision.signal,
                decision.score,
                decision.judge_verdict,
                "已提供用户附件，交由生成模型依据资料作答并执行无依据自拒答检查",
            )

        llm = get_llm()
        provider, model = _llm_identity(llm)
        out: dict[str, Any] = {
            "decision": decision,
            "judge_verdict": decision.judge_verdict,
            "llm_provider": provider,
            "llm_model": model,
            "steps": steps,
        }
        if decision.refused:
            steps.append("decide:阈值/判官判定无依据，直接拒答")
            out.update(
                {
                    "refused": True,
                    "hit": False,
                    "answer": refusal_response(),
                    "generation_source": "refused",
                    "degraded": False,
                    "degraded_reason": "",
                }
            )
        else:
            steps.append("decide:拒答检查通过，进入生成")
            out["refused"] = False
        return out

    def generate(state: AgentState) -> dict[str, Any]:
        settings = get_settings()
        steps = list(state.get("steps") or [])
        llm = get_llm()
        api_key = getattr(getattr(llm, "settings", None), "llm_api_key", None)
        query = state["query"]
        context = state.get("context") or ""
        hits = state.get("hits") or []
        citations = state.get("citations") or []
        decision = state.get("decision")

        provider, model = _llm_identity(llm)
        refused = False
        hit = True
        degraded = False
        degraded_reason = ""
        generation_source = ""

        if getattr(llm, "available", False):
            try:
                answer = _generate_text(llm, query, context)
                if _is_self_refusal(answer):
                    refused, hit, generation_source = True, False, "llm_refusal"
                else:
                    generation_source = "llm"
            except Exception as e:
                api_reason = sanitize_error(f"{type(e).__name__}: {e}", api_key)
                fb = (
                    local_fallback_client(settings, llm)
                    if getattr(llm, "provider", "") == "api" and settings.llm_api_fallback_to_local
                    else None
                )
                if fb is not None:
                    try:
                        answer = _generate_text(fb, query, context)
                        provider, model = _llm_identity(fb)
                        degraded = True
                        degraded_reason = f"API 调用失败，已自动切换本地模型：{api_reason}"[:300]
                        refused = _is_self_refusal(answer)
                        hit = not refused
                        generation_source = "llm_refusal" if refused else "llm_local_fallback"
                    except Exception as fe:
                        answer = fallback_answer(hits, citations)
                        degraded = True
                        degraded_reason = sanitize_error(
                            f"API 与本地模型均失败：{api_reason} / {type(fe).__name__}: {fe}", api_key
                        )
                        generation_source = "fallback"
                else:
                    answer = fallback_answer(hits, citations)
                    degraded = True
                    degraded_reason = api_reason
                    generation_source = "fallback"
        else:
            answer = fallback_answer(hits, citations)
            degraded = True
            degraded_reason = "当前模型服务未配置 API Key"
            generation_source = "fallback"

        steps.append(f"generate:完成（{generation_source}）")
        return {
            "answer": answer,
            "refused": refused,
            "hit": hit,
            "degraded": degraded,
            "degraded_reason": degraded_reason,
            "generation_source": generation_source,
            "llm_provider": provider,
            "llm_model": model,
            "judge_verdict": getattr(decision, "judge_verdict", "") if decision is not None else "",
            "steps": steps,
        }

    graph = StateGraph(AgentState)
    graph.add_node("router", router)
    graph.add_node("call_tools", call_tools)
    graph.add_node("decide", decide)
    graph.add_node("generate", generate)

    def _route_after_decide(state: AgentState):
        # 流式模式由 API 层接 llm.stream 逐 token 输出，图本身在 decide 后即结束
        if not final_answer or _is_refused(state):
            return END
        return "generate"

    graph.add_edge(START, "router")
    graph.add_edge("router", "call_tools")
    graph.add_conditional_edges("call_tools", _has_more_rounds, {True: "call_tools", False: "decide"})
    graph.add_conditional_edges("decide", _route_after_decide)
    graph.add_edge("generate", END)
    return graph
