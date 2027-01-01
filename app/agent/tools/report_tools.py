"""受控写工具（L2）：对比矩阵与报告导出，路径白名单防穿越。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import get_settings

EXPORT_ROOT = Path("data/exports")


def _safe_export_path(name: str) -> Path:
    root = (Path(get_settings().project_root) / EXPORT_ROOT).resolve()
    clean = Path(name).name
    if clean != name or not clean.lower().endswith((".md", ".json")):
        raise ValueError("导出文件名仅允许不含路径分隔符的 .md 或 .json")
    target = (root / clean).resolve()
    if target.parent != root:
        raise ValueError("导出路径越界，已拒绝")
    return target


def build_comparison_table(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    rows = args.get("rows") or []
    cols = [str(c) for c in (args.get("columns") or [])]
    header = "| 项目 | " + " | ".join(cols) + " |"
    sep = "|---|" + "|".join("---" for _ in cols) + "|"
    body = [
        "| " + str(r.get("item", "")) + " | " + " | ".join(str(r.get(col, "资料未载明")) for col in cols) + " |"
        for r in rows
    ]
    return {"markdown": "\n".join([header, sep, *body]), "row_count": len(rows), "evidence_ids": []}


def export_report(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    """L2：必须经过审批令牌才可执行；写文件限定在 data/exports/ 目录内。"""
    target = _safe_export_path(str(args["filename"]))
    target.parent.mkdir(parents=True, exist_ok=True)
    content = str(args.get("content") or "")
    if len(content) > 500_000:
        raise ValueError("报告内容超过 500KB 上限")
    target.write_text(content, encoding="utf-8")
    return {"path": str(target.relative_to(get_settings().project_root)), "bytes": len(content.encode("utf-8")),
            "exported_at": datetime.now().isoformat(timespec="seconds"), "evidence_ids": []}
