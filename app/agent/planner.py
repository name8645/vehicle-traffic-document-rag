"""Planner：半结构化任务模板 + DAG 拓扑校验（计划书 M5.1，适配 9B 本地小模型）。"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

_TOOL_NAMES = {
    "hybrid_retrieve", "compare_articles", "get_article_context", "image_ocr_layout",
    "detect_traffic_objects", "recognize_traffic_signs", "recognize_plate", "parse_table_structure",
    "vlm_inspect", "score_calculator", "penalty_and_deadline_calc", "video_extract_events",
    "transcribe_audio", "image_similarity_search", "build_comparison_table", "export_report",
}


class PlanStep(BaseModel):
    step_id: str
    title: str
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    status: Literal["pending", "running", "succeeded", "failed", "skipped", "awaiting_approval"] = "pending"
    retry_count: int = 0
    budget_s: float = 20.0
    error: str = ""


class Plan(BaseModel):
    plan_id: str = Field(default_factory=lambda: "plan_" + uuid.uuid4().hex[:12])
    goal: str
    template: str = "fast_path"
    complexity: Literal["simple", "complex"] = "simple"
    steps: list[PlanStep] = Field(default_factory=list)
    replans: int = 0


def topological_order(steps: list[PlanStep]) -> list[str]:
    """Kahn 拓扑排序；存在环或未知依赖时抛 ValueError（禁止执行非法 DAG）。"""
    by_id = {s.step_id: s for s in steps}
    if len(by_id) != len(steps):
        raise ValueError("step_id 重复")
    indeg = {sid: 0 for sid in by_id}
    for s in steps:
        for dep in s.depends_on:
            if dep not in by_id:
                raise ValueError(f"未知依赖步骤：{dep}")
            indeg[s.step_id] += 1
    queue = [sid for sid, d in indeg.items() if d == 0]
    out: list[str] = []
    while queue:
        cur = queue.pop(0)
        out.append(cur)
        for s in steps:
            if cur in s.depends_on:
                indeg[s.step_id] -= 1
                if indeg[s.step_id] == 0:
                    queue.append(s.step_id)
    if len(out) != len(steps):
        raise ValueError("Plan DAG 存在环，已拒绝执行")
    return out


def validate_plan(plan: Plan, max_steps: int = 12) -> Plan:
    if not plan.steps:
        raise ValueError("Plan 至少包含一个步骤")
    if len(plan.steps) > max_steps:
        raise ValueError(f"Plan 步数超过上限 {max_steps}")
    for s in plan.steps:
        if s.tool_name not in _TOOL_NAMES:
            raise ValueError(f"非法工具名：{s.tool_name}")
    topological_order(plan.steps)
    return plan


def plan_from_json(raw: str, goal: str = "") -> Plan:
    """解析 LLM 输出的 Plan JSON（允许 ```json 代码块），失败抛 ValueError 供重试。"""
    text = (raw or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Plan JSON 解析失败：{exc.msg}") from exc
    if isinstance(data, dict) and "steps" in data:
        plan = Plan.model_validate({"goal": goal or data.get("goal", ""),
                                    "template": data.get("template", "llm_plan"),
                                    "complexity": data.get("complexity", "complex"),
                                    "steps": data["steps"]})
    else:
        plan = Plan(goal=goal or "LLM 规划", template="llm_plan", complexity="complex",
                    steps=[PlanStep.model_validate(x) for x in data if isinstance(x, dict)])
    return validate_plan(plan)


def build_default_plan(
    query: str,
    attachment_ids: list[str] | None = None,
    attachment_categories: dict[str, str] | None = None,
) -> Plan:
    """按交管任务脚手架生成默认 DAG；任何 Plan JSON 解析失败都回退到此安全计划。"""
    q = (query or "").strip()
    ids = attachment_ids or []
    cats = attachment_categories or {}
    has_img = any(c == "image" for c in cats.values())
    has_video = any(c == "video" for c in cats.values())
    has_audio = any(c == "audio" for c in cats.values())
    aid = ids[0] if ids else ""

    if has_video or has_audio:
        steps = []
        if has_video:
            steps.append(PlanStep(step_id="s1", title="视频事件时间轴提取", tool_name="video_extract_events",
                                  args={"attachment_id": aid}, budget_s=90))
        if has_audio:
            steps.append(PlanStep(step_id="s2", title="音轨 ASR 转写", tool_name="transcribe_audio",
                                  args={"attachment_id": aid}, budget_s=60))
        steps.append(PlanStep(step_id="s3", title="核查相关法条与期限", tool_name="hybrid_retrieve",
                              args={"query": q, "top_k": 5}, depends_on=[s.step_id for s in steps], budget_s=10))
        return Plan(goal=q, template="video_timeline", complexity="complex", steps=steps)

    if has_img:
        return Plan(goal=q, template="evidence_review", complexity="complex", steps=[
            PlanStep(step_id="s1", title="图像质量与 OCR 版面", tool_name="image_ocr_layout",
                     args={"attachment_id": aid}, budget_s=20),
            PlanStep(step_id="s2", title="交通目标/标志检测", tool_name="detect_traffic_objects",
                     args={"attachment_id": aid}, depends_on=["s1"], budget_s=15),
            PlanStep(step_id="s3", title="检索适用法条", tool_name="hybrid_retrieve",
                     args={"query": q, "top_k": 5}, depends_on=["s1"], budget_s=10),
        ])

    if any(k in q for k in ("对比", "区别", "差异", "分别")):
        return Plan(goal=q, template="comparison_matrix", complexity="complex", steps=[
            PlanStep(step_id="s1", title="双侧独立检索", tool_name="compare_articles",
                     args={"query_a": q, "query_b": q}, budget_s=15),
            PlanStep(step_id="s2", title="构建对比矩阵", tool_name="build_comparison_table",
                     args={"columns": ["甲方", "乙方"], "rows": []}, depends_on=["s1"], budget_s=5),
        ])

    art = re.search(r"第\s*([一二三四五六七八九十百零0-9]+)\s*条", q)
    if art:
        return Plan(goal=q, template="article_lookup", complexity="simple", steps=[
            PlanStep(step_id="s1", title="法条树精确取条", tool_name="get_article_context",
                     args={"article_no": f"第{art.group(1)}条"}, budget_s=5),
        ])
    return Plan(goal=q, template="fast_path", complexity="simple", steps=[
        PlanStep(step_id="s1", title="混合检索与重排", tool_name="hybrid_retrieve",
                 args={"query": q, "top_k": 5}, budget_s=10),
    ])
