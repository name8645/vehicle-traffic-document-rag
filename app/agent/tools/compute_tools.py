"""纯 Python 确定性计算工具：记分求和、罚款区间与期限届满日（禁止 LLM 心算）。"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any


def score_calculator(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    items = args.get("rule_items") or []
    total = 0
    details = []
    for item in items:
        try:
            pts = int(item.get("score"))
        except (TypeError, ValueError) as exc:
            raise ValueError("记分项 score 必须为整数") from exc
        if pts < 0 or pts > 12:
            raise ValueError("单项记分必须在 0–12 之间")
        total += pts
        details.append({"violation": str(item.get("violation") or ""), "score": pts,
                        "article": str(item.get("article") or "")})
    return {
        "total_score": total, "details": details, "reaches_12_threshold": total >= 12,
        "note": "纯整数求和，结果来自计算工具而非模型心算",
    }


def penalty_and_deadline_calc(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    start_raw = args.get("start_date")
    days = int(args.get("deadline_days") or 0)
    if days < 0 or days > 3650:
        raise ValueError("期限天数必须在 0–3650 之间")
    start = None
    if start_raw:
        try:
            start = datetime.fromisoformat(str(start_raw).replace("/", "-")).date()
        except ValueError as exc:
            raise ValueError("start_date 需为 YYYY-MM-DD") from exc
    due = (start + timedelta(days=days)).isoformat() if start else ""
    low, high = args.get("fine_min"), args.get("fine_max")
    fine = None
    if low is not None or high is not None:
        low_i, high_i = int(low or 0), int(high or 0)
        if low_i < 0 or high_i < low_i:
            raise ValueError("罚款区间非法")
        fine = {"min_cny": low_i, "max_cny": high_i}
    return {
        "start_date": start.isoformat() if start else "",
        "deadline_days": days,
        "due_date": due,
        "fine_range": fine,
        "detention_days": int(args.get("detention_days") or 0),
    }
