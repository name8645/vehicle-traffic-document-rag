"""拒答控制（方案书 §三.4 生成必须能拒答）。

两级判据：检索命中度阈值 + LLM 输出无依据判定。阈值由 scripts/calibrate_threshold.py 标定。

判据口径按配置自动选择，量纲不同不可混用：
- 有重排分（配置 C/D，/chat 默认）→ top1 cross-encoder 重排分（logit），阈值 refuse_rerank_threshold；
- 无重排分（配置 A/B）→ 原始 query 与 top20 向量命中的最高余弦相似度，阈值 refuse_score_threshold。
（RRF 分数量纲约 0.03，既不能当相似度也不能当重排分。）
"""
from __future__ import annotations

from app.config import get_settings
from app.generation.prompts import REFUSAL_MESSAGE
from app.schemas import RetrievalTrace, RetrievedHit


def retrieval_confidence(trace: RetrievalTrace | None) -> float:
    """原始 query 与 top20 向量命中的最高余弦相似度（A/B 配置拒答判据，也是统一口径的观测值）。"""
    if trace is None or not trace.vector_hits:
        return 0.0
    return round(max(h.score for h in trace.vector_hits), 6)


def best_score(hits: list[RetrievedHit]) -> float:
    if not hits:
        return 0.0
    return max((h.rerank_score if h.rerank_score is not None else h.score) for h in hits)


def refusal_signal(trace: RetrievalTrace | None) -> tuple[float, str]:
    """返回 (拒答判据分值, 口径)。有重排分用 top1 重排分，否则用向量余弦置信度。"""
    if trace is not None and trace.final_hits:
        rerank_scores = [h.rerank_score for h in trace.final_hits if h.rerank_score is not None]
        if rerank_scores:
            return round(max(rerank_scores), 6), "rerank"
    return retrieval_confidence(trace), "vector"


def should_refuse(
    hits: list[RetrievedHit],
    threshold: float | None = None,
    llm_says_no_evidence: bool = False,
    confidence: float | None = None,
    signal: str = "vector",
) -> bool:
    """无命中、LLM 判无依据、或检索置信度低于阈值时拒答。

    signal="rerank" 时按重排 logit 阈值判定（不适用 [0,1] 相似度兜底）；
    signal="vector" 且未显式传入 confidence 时，仅在分数处于 [0,1] 相似度区间才启用阈值，
    避免把 RRF / cross-encoder 原始分数误当相似度。
    """
    s = get_settings()
    if signal == "rerank":
        th = threshold if threshold is not None else s.refuse_rerank_threshold
    else:
        th = threshold if threshold is not None else s.refuse_score_threshold
    if not hits:
        return True
    if llm_says_no_evidence:
        return True
    if signal == "rerank":
        score = confidence if confidence is not None else best_score(hits)
        return score < th
    if confidence is not None:
        return confidence < th
    best = best_score(hits)
    if 0.0 <= best <= 1.0:
        return best < th
    return False


def refusal_response() -> str:
    return REFUSAL_MESSAGE


class RefusalDecision:
    """阈值 + LLM 无依据判官的最终拒答决策（judge_verdict 为空表示未启用判官）。"""

    def __init__(
        self,
        refused: bool,
        threshold_refused: bool,
        signal: str,
        score: float,
        judge_verdict: str = "",
        judge_reason: str = "",
    ):
        self.refused = refused
        self.threshold_refused = threshold_refused
        self.signal = signal
        self.score = score
        self.judge_verdict = judge_verdict
        self.judge_reason = judge_reason

    @property
    def source(self) -> str:
        if self.judge_verdict == "supported" and self.threshold_refused:
            return "judge_rescue"
        if self.judge_verdict == "unsupported" and not self.threshold_refused:
            return "judge_block"
        return "threshold"


def decide_refusal(trace: RetrievalTrace | None, judges=None) -> RefusalDecision:
    """先按阈值判拒答，再让 LLM 无依据判官双向兜底（仅在判官可用时生效）：

    - 阈值判拒（短口语重排分常偏低）→ 判官认为资料足够则救回（judge_rescue）；
    - 阈值放行（文档外问题重排分也可能很高）→ 判官认为无依据则拦截（judge_block）；
    - 判官返回 unknown / 未配置 key → 维持阈值结论，绝不因判官故障改变可用性。
    """
    hits = trace.final_hits if trace is not None else []
    score, signal = refusal_signal(trace)
    th_refused = should_refuse(hits, confidence=score, signal=signal)
    if judges is None:
        from app.generation.judge import get_default_judges

        judges = get_default_judges()
    if not hits or not getattr(judges, "available", False):
        return RefusalDecision(th_refused, th_refused, signal, score)
    res = judges.evidence(trace.query if trace is not None else "", hits)
    refused = th_refused
    if res.verdict == "supported":
        refused = False
    elif res.verdict == "unsupported":
        refused = True
    return RefusalDecision(refused, th_refused, signal, score, res.verdict, res.reason)
