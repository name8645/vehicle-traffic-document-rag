"""LangGraph 只读检索工具：复用现有 HybridRetriever、build_context 与 refusal_signal。

不改写检索内核；工具本身返回 JSON 字符串供模型阅读，图节点通过 run_tool_for_graph
同步拿到结构化 trace/citations，避免从字符串反解析或依赖隐式 ContextVar。
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from app.errors import IndexNotReadyError, RetrievalError
from app.generation.citations import build_context
from app.generation.refusal import refusal_signal
from app.retrieval.hybrid import HybridRetriever
from app.schemas import RetrievalTrace

MAX_TOOL_CONTEXT_CHARS = 3400


def _run_retrieve(
    query: str,
    city: str | None = None,
    config: str = "C",
    top_k: int = 5,
    *,
    use_rewrite: bool = False,
    retriever: Any | None = None,
) -> dict[str, Any]:
    query = str(query or "").strip()
    if not query:
        raise ValueError("检索 query 不能为空")
    if config not in {"A", "B", "C", "D"}:
        raise ValueError(f"未知检索配置：{config}")
    top_k = max(1, min(20, int(top_k or 5)))

    try:
        import app.agent.tools as _tools_pkg

        retriever_cls = getattr(_tools_pkg, "HybridRetriever", HybridRetriever)
        r = retriever or retriever_cls()
        if hasattr(r, "counts"):
            counts = r.counts()
            if counts.get("vector", 0) == 0 or counts.get("bm25", 0) == 0:
                raise IndexNotReadyError(
                    "索引未就绪或两路索引不一致，先执行 POST /ingest 或 scripts/run_ingest.py",
                    {"counts": counts},
                )
        trace = r.retrieve(
            query,
            config=config,
            top_k=top_k,
            city=city,
            use_rewrite=use_rewrite,
        )
    except IndexNotReadyError:
        raise
    except (ImportError, FileNotFoundError) as e:
        raise IndexNotReadyError(
            "索引未就绪，先执行入库与建索引", {"reason": f"{type(e).__name__}: {e}"}
        ) from e
    except ValueError as e:
        raise RetrievalError(f"检索参数错误：{e}", {"reason": str(e)}) from e
    except Exception as e:
        raise RetrievalError("检索失败，请检查索引与服务日志", {"reason": f"{type(e).__name__}: {e}"}) from e

    context, citations = build_context(trace.final_hits)
    score, signal = refusal_signal(trace)
    return {
        "trace": trace,
        "context": context,
        "citations": [c.model_dump() for c in citations],
        "confidence": score,
        "signal": signal,
    }


def _single_json_payload(res: dict[str, Any]) -> dict[str, Any]:
    return {
        "citations": res["citations"],
        "confidence": res["confidence"],
        "signal": res["signal"],
        "context": res["context"],
    }


@tool
def hybrid_retrieve(query: str, city: str | None = None, config: str = "C", top_k: int = 5) -> str:
    """在车辆交管文档知识库中做向量+BM25混合检索与重排，返回带页码出处的资料片段与置信度。"""
    res = _run_retrieve(query, city, config, top_k)
    return json.dumps(_single_json_payload(res), ensure_ascii=False)


@tool
def compare_articles(query_a: str, query_b: str, city: str | None = None, config: str = "C") -> str:
    """对比两条交管规定或两个城市口径的原文差异，分别返回带出处的资料片段。"""
    a = _run_retrieve(query_a, city, config, 5)
    b = _run_retrieve(query_b, city, config, 5)
    return json.dumps(
        {
            "a": {"citations": a["citations"], "context": a["context"]},
            "b": {"citations": b["citations"], "context": b["context"]},
        },
        ensure_ascii=False,
    )


TOOLS = [hybrid_retrieve, compare_articles]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def run_tool_for_graph(
    name: str,
    args: dict[str, Any],
    *,
    default_city: str | None = None,
    config: str = "C",
    top_k: int = 5,
    use_rewrite: bool = False,
) -> tuple[str, list[RetrievalTrace]]:
    """图节点直接执行工具并返回 (JSON 字符串, 结构化 traces)；config/top_k 服从请求参数口径。

    检索 config/top_k 与 use_rewrite 跟随用户请求，避免模型自行改档导致 A/B/C/D 语义漂移；
    模型自主决定调用哪个工具、检索什么问题子句。
    """
    if name not in TOOLS_BY_NAME:
        raise ValueError(f"非法工具名：{name}")
    args = dict(args or {})
    if "_invalid_arguments" in args:
        raise ValueError("模型工具参数 JSON 解析失败")

    city = args.get("city") if isinstance(args.get("city"), str) and args.get("city").strip() else default_city
    city = city.strip() if isinstance(city, str) else None

    if name == "hybrid_retrieve":
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("hybrid_retrieve 缺少非空 query")
        res = _run_retrieve(query, city, config, top_k, use_rewrite=use_rewrite)
        return json.dumps(_single_json_payload(res), ensure_ascii=False), [res["trace"]]

    query_a = str(args.get("query_a") or "").strip()
    query_b = str(args.get("query_b") or "").strip()
    if not query_a or not query_b:
        raise ValueError("compare_articles 需要非空 query_a 与 query_b")
    a = _run_retrieve(query_a, city, config, top_k, use_rewrite=use_rewrite)
    b = _run_retrieve(query_b, city, config, top_k, use_rewrite=use_rewrite)
    payload = {
        "a": {"citations": a["citations"], "context": a["context"], "confidence": a["confidence"]},
        "b": {"citations": b["citations"], "context": b["context"], "confidence": b["confidence"]},
    }
    return json.dumps(payload, ensure_ascii=False), [a["trace"], b["trace"]]


def compact_tool_json(payload_json: str, max_chars: int = MAX_TOOL_CONTEXT_CHARS) -> str:
    """压缩回传给工具路由模型的 ToolMessage，避免多轮 8192 上下文被大段重复原文撑爆。

    完整原文仍保留在图的 state.trace / state.context 中供最终生成使用，这里只精简中间模型视野。
    """
    try:
        obj = json.loads(payload_json)
    except (json.JSONDecodeError, TypeError):
        return str(payload_json)[:max_chars]

    def _shrink(item: dict[str, Any], ctx_chars: int, cite_n: int) -> dict[str, Any]:
        cites = []
        for c in (item.get("citations") or [])[:cite_n]:
            cc = dict(c)
            cc["excerpt"] = str(cc.get("excerpt") or "")[:100]
            cites.append(cc)
        out: dict[str, Any] = {
            "citations": cites,
            "context": str(item.get("context") or "")[:ctx_chars],
        }
        for k in ("confidence", "signal"):
            if k in item:
                out[k] = item[k]
        return out

    if isinstance(obj, dict) and isinstance(obj.get("a"), dict) and isinstance(obj.get("b"), dict):
        compact = {
            "a": _shrink(obj["a"], 1400, 2),
            "b": _shrink(obj["b"], 1400, 2),
            "note": "中间检索摘要，完整片段已保留给最终作答",
        }
    elif isinstance(obj, dict):
        compact = _shrink(obj, 2600, 3)
    else:
        return str(payload_json)[:max_chars]
    text = json.dumps(compact, ensure_ascii=False)
    if len(text) <= max_chars:
        return text
    return json.dumps({"context": text[: max(0, max_chars - 120)], "truncated": True}, ensure_ascii=False)
