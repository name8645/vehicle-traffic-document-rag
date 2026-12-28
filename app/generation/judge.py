"""LLM 判官：拒答「无依据判官」与忠实度/生成质量判官（方案书 §三.4、§六 忠实度）。

安全原则：
- 只有配置了 `LLM_API_KEY` 且 `LLM_JUDGE_ENABLED=true` 才调用外部 LLM；否则 `available=False`。
- 判官超时、接口异常、返回非 JSON 一律返回 `unknown`，调用方回退到已标定的阈值判据，绝不因判官故障阻断问答。
- 结果按 (query, top chunk_ids) 进程内缓存，避免同一问题在流式/JSON/评测中重复计费。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

from app.config import get_settings
from app.generation.citations import build_context, page_label
from app.schemas import RetrievedHit

EVIDENCE_JUDGE_SYSTEM = """你是车辆交管知识库的证据审查员，判断【资料】是否足以直接回答【问题】。
严格规则：
1. 只能依据给出的资料片段判断，不得使用你自己的知识补充。
2. 问题中的事项、城市/地区、车型、数值口径必须在资料中有对应依据。注意：口语俗称与法规规范术语指同一事项时必须视为同一条目，例如「闯红灯」就是「不按交通信号灯指示通行」，「扣分/扣几分」就是「记分/一次记」；不得因字面用词不同而判 unsupported。
   只有名称相近但实质不同的制度、地区、收费标准或条款（例如用南宁收费答南京问题、用交强险保险期间代替责任限额）时，才判 unsupported。
3. 资料只是话题沾边、但没有回答问题所需的具体数值/流程/条件时，判 unsupported。
4. 判 supported 时必须在 reason 中写明资料支持的具体结论（如具体分值、时限或条件），不要只写「有依据」。
只输出 JSON，不要多余文字：{"verdict":"supported 或 unsupported","reason":"40字以内理由（supported 时写明具体分值/要点）"}"""

FAITHFULNESS_JUDGE_SYSTEM = """你是 RAG 答案质量评估员。给定【问题】【资料】【参考答案（可空）】【待评答案】，评估待评答案。
只输出 JSON：
{"total_claims": 整数, "supported_claims": 整数, "unsupported_claims": [], "relevance": 1到5整数, "completeness": 1到5整数}
评分口径：
- total_claims / supported_claims：待评答案中的事实性陈述总数、以及能被【资料】支持的事实陈述数；纯拒答句不算编造，资料外答案若仅说「资料中未找到相关内容」则 total_claims=0, supported_claims=0。
- unsupported_claims：仅列出资料无法支撑的原句，没有则输出空数组 []，不要填写占位文字。
- relevance：答案是否直接回应问题（5=完全直接回应，1=完全跑题或只给无关片段）。
- completeness：对照参考答案与资料，关键要点覆盖程度（5=要点齐全，1=缺失全部关键要点）。降级摘录拼接若覆盖原文但不提炼，completeness 按要点是否可得给分并注明。"""

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_json(text: str) -> dict | None:
    m = _JSON_OBJ_RE.search(text or "")
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except (json.JSONDecodeError, ValueError):
        return None


@dataclass
class JudgeVerdict:
    verdict: str = "unknown"  # supported / unsupported / unknown
    reason: str = ""
    error: str = ""


@dataclass
class QualityVerdict:
    score: float | None = None  # supported_claims / total_claims
    relevance: float | None = None
    completeness: float | None = None
    unsupported_claims: list[str] = field(default_factory=list)
    error: str = ""


class LLMJudges:
    """统一封装拒答判官与忠实度判官，便于单测替换 `llm`。"""

    def __init__(self, llm=None, settings=None):
        self.settings = settings or get_settings()
        if llm is None:
            from app.generation.llm import LLMClient

            llm = LLMClient()
        self.llm = llm
        self._evidence_cache: dict[str, JudgeVerdict] = {}

    @property
    def available(self) -> bool:
        return bool(self.settings.llm_judge_enabled and self.llm.available)

    def evidence(self, query: str, hits: list[RetrievedHit]) -> JudgeVerdict:
        if not self.available or not hits:
            return JudgeVerdict("unknown", "LLM 判官未启用或无命中")
        use_hits = hits[: max(1, self.settings.llm_judge_max_hits)]
        # 缓存键包含当前模型服务标识，切换本地/API 后不会误用上一家模型的判官结论
        svc = "|".join(
            str(getattr(self.settings, k, "") or "")
            for k in ("llm_provider", "llm_base_url", "llm_model")
        )
        key = hashlib.md5(
            (svc + "|" + query + "|" + "|".join(h.chunk.chunk_id for h in use_hits)).encode("utf-8")
        ).hexdigest()
        if key in self._evidence_cache:
            return self._evidence_cache[key]

        parts = []
        for i, h in enumerate(use_hits, start=1):
            c = h.chunk
            parts.append(
                f"[{i}] 《{c.title}》{page_label(c.page, c.page_end)} / {c.doc_id}\n{c.content}"
            )
        context = "\n\n".join(parts)
        try:
            raw = self.llm.chat_messages(
                [
                    {"role": "system", "content": EVIDENCE_JUDGE_SYSTEM},
                    {"role": "user", "content": f"【资料】\n{context}\n\n【问题】\n{query}"},
                ],
                max_tokens=512,
            )
            obj = _parse_json(raw)
            verdict = str((obj or {}).get("verdict", "")).strip().lower()
            reason = str((obj or {}).get("reason", "")).strip()[:80]
            if verdict not in {"supported", "unsupported"}:
                res = JudgeVerdict("unknown", reason, error=f"非法返回: {raw[:80]}")
            else:
                res = JudgeVerdict(verdict, reason)
        except Exception as e:  # 网络超时/接口报错/限流 -> unknown 回退阈值
            res = JudgeVerdict("unknown", "判官调用失败，回退阈值", error=f"{type(e).__name__}: {e}")
        self._evidence_cache[key] = res
        return res

    def faithfulness(
        self, query: str, answer: str, hits: list[RetrievedHit], gold_answer: str = ""
    ) -> QualityVerdict:
        """对单条生成答案做忠实度与相关性/完整性判官评分。"""
        if not (self.llm.available and self.settings.llm_faithfulness_enabled):
            return QualityVerdict(error="LLM 忠实度判官未启用")
        context, _ = build_context(hits[:5])
        try:
            raw = self.llm.chat_messages(
                [
                    {"role": "system", "content": FAITHFULNESS_JUDGE_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"【问题】\n{query}\n\n【资料】\n{context}\n\n"
                            f"【参考答案】\n{gold_answer or '（无）'}\n\n【待评答案】\n{answer}"
                        ),
                    },
                ],
                max_tokens=512,
            )
            obj = _parse_json(raw)
            if not obj:
                return QualityVerdict(error=f"非法 JSON: {raw[:80]}")
            total = float(obj.get("total_claims", 0) or 0)
            sup = float(obj.get("supported_claims", 0) or 0)
            score = (sup / total) if total > 0 else 1.0
            score = max(0.0, min(1.0, score))
            rel = float(obj["relevance"]) / 5.0 if obj.get("relevance") is not None else None
            comp = float(obj["completeness"]) / 5.0 if obj.get("completeness") is not None else None
            return QualityVerdict(
                score=round(score, 4),
                relevance=round(rel, 4) if rel is not None else None,
                completeness=round(comp, 4) if comp is not None else None,
                unsupported_claims=[
                    str(x) for x in (obj.get("unsupported_claims") or [])[:10]
                    if str(x).strip() and str(x).strip() != "无依据的原句"
                ],
            )
        except Exception as e:
            return QualityVerdict(error=f"{type(e).__name__}: {e}")


_DEFAULT_JUDGES: LLMJudges | None = None


def get_default_judges() -> LLMJudges:
    global _DEFAULT_JUDGES
    if _DEFAULT_JUDGES is None:
        _DEFAULT_JUDGES = LLMJudges()
    return _DEFAULT_JUDGES


def clear_judge_cache() -> None:
    """清空默认判官的进程内证据判定缓存（模型服务切换后调用）。"""
    if _DEFAULT_JUDGES is not None:
        _DEFAULT_JUDGES._evidence_cache.clear()
