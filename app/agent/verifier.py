"""Verifier：程序硬校验证据存在性、步骤完整性、计算一致性；不通过触发有限重规划。"""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from app.agent.planner import Plan
from app.evidence.models import EvidenceRef
from app.evidence.store import verify_refs

MAX_REPLANS = 2


class VerificationResult(BaseModel):
    ok: bool
    reasons: list[str] = Field(default_factory=list)
    missing_steps: list[str] = Field(default_factory=list)
    evidence_check: dict[str, Any] = Field(default_factory=dict)
    replan_needed: bool = False
    incomplete: bool = False


def verify_plan_execution(
    plan: Plan,
    records: list[Any],
    trace_id: str = "",
    answer: str = "",
    refs: list[EvidenceRef] | None = None,
) -> VerificationResult:
    reasons: list[str] = []
    failed = [r.step_id for r in records if getattr(r, "status", "") == "failed"]
    skipped = [r.step_id for r in records if getattr(r, "status", "") == "skipped"]
    paused = [r.step_id for r in records if getattr(r, "status", "") == "awaiting_approval"]
    if failed:
        reasons.append(f"失败步骤：{','.join(failed)}")
    if skipped:
        reasons.append(f"跳过步骤：{','.join(skipped)}")
    if paused:
        reasons.append(f"等待人工审批：{','.join(paused)}")

    collected_ids: list[str] = []
    for r in records:
        res = getattr(r, "result", None)
        if res is not None and getattr(res, "evidence_ids", None):
            collected_ids.extend(res.evidence_ids)
    check = verify_refs(refs or [EvidenceRef(citation_index=i + 1, evidence_id=eid)
                                 for i, eid in enumerate(collected_ids)], trace_id)
    if not check["ok"]:
        reasons.append(f"证据引用校验失败：missing={check['missing']} cross_trace={check['cross_trace']}")

    # 程序校验答案中的 [n] 编号不得越界（沿用原 RAG 底线）
    cited = [int(x) for x in re.findall(r"\[(\d+)\]", answer or "")]
    if cited and max(cited) > max(1, len(collected_ids)):
        reasons.append(f"答案含越界引用编号：{cited}")

    ok = not reasons
    return VerificationResult(
        ok=ok, reasons=reasons, missing_steps=failed + skipped + paused,
        evidence_check=check, replan_needed=not ok and plan.replans < MAX_REPLANS and not paused,
        incomplete=not ok,
    )
