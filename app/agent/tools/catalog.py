"""14+ 核心工具目录与 JSON Schema 定义（计划书 §5.2）。"""
from __future__ import annotations

from app.agent.tools import compute_tools, media_tools, report_tools, retrieval_tools, vision_tools
from app.agent.tools.registry import ToolRegistry, ToolSpec


def _schema(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or [], "additionalProperties": False}


def register_all_tools(reg: ToolRegistry) -> None:
    s = reg.register
    str_p = {"type": "string"}
    int_p = {"type": "integer"}

    s(ToolSpec("hybrid_retrieve", "按问题执行混合检索与重排，返回带证据 ID 的法规片段",
               _schema({"query": str_p, "city": str_p, "config": {"type": "string", "enum": ["A", "B", "C", "D"]},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 20}, "use_rewrite": {"type": "boolean"}},
                       ["query"]), retrieval_tools.hybrid_retrieve, "L0", timeout_s=10))
    s(ToolSpec("compare_articles", "对两个查询分别独立检索，形成双侧证据组",
               _schema({"query_a": str_p, "query_b": str_p, "city": str_p,
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 10}}, ["query_a", "query_b"]),
               retrieval_tools.compare_articles, "L0", timeout_s=15))
    s(ToolSpec("get_article_context", "按法规名与条号精确取完整条文及关联款项",
               _schema({"law_name": str_p, "article_no": str_p}, ["article_no"]),
               retrieval_tools.get_article_context, "L0", timeout_s=5))

    s(ToolSpec("image_ocr_layout", "对图像做 OCR 并保留行级 bbox 与置信度（含质量门禁）",
               _schema({"attachment_id": str_p, "image_path": str_p, "page": int_p}),
               vision_tools.image_ocr_layout, "L0", timeout_s=20))
    s(ToolSpec("detect_traffic_objects", "检测交通目标并给出归一化 bbox 与模型版本",
               _schema({"attachment_id": str_p, "image_path": str_p,
                        "conf_threshold": {"type": "number", "minimum": 0, "maximum": 1},
                        "classes": {"type": "array", "items": str_p}}),
               vision_tools.detect_traffic_objects, "L1", timeout_s=15))
    s(ToolSpec("recognize_traffic_signs", "检测交通标志类别与位置",
               _schema({"attachment_id": str_p, "image_path": str_p}),
               vision_tools.recognize_traffic_signs, "L1", timeout_s=15))
    s(ToolSpec("recognize_plate", "识别车牌并默认脱敏展示",
               _schema({"attachment_id": str_p, "image_path": str_p, "mask_plate": {"type": "boolean"}}),
               vision_tools.recognize_plate, "L1", timeout_s=15))
    s(ToolSpec("parse_table_structure", "解析表格结构输出 HTML 与单元格坐标",
               _schema({"attachment_id": str_p, "image_path": str_p, "page": int_p}),
               vision_tools.parse_table_structure, "L1", timeout_s=25))
    s(ToolSpec("vlm_inspect", "VLM 像素语义观察（不作为法规事实依据）",
               _schema({"attachment_id": str_p, "image_path": str_p, "question": str_p,
                        "backend": {"type": "string", "enum": ["local", "api"]},
                        "detail": {"type": "string", "enum": ["low", "high"]},
                        "max_side": {"type": "integer", "minimum": 256, "maximum": 4096},
                        "response_schema": {"type": "object"}}, ["question"]),
               vision_tools.vlm_inspect, "L1", timeout_s=45))

    s(ToolSpec("score_calculator", "纯整数计算记分合计与是否达 12 分阈值",
               _schema({"rule_items": {"type": "array", "items": _schema(
                   {"violation": str_p, "score": int_p, "article": str_p}, ["score"])}},
                       ["rule_items"]), compute_tools.score_calculator, "L1", timeout_s=2))
    s(ToolSpec("penalty_and_deadline_calc", "计算罚款区间与期限届满日",
               _schema({"start_date": str_p, "deadline_days": int_p, "fine_min": int_p,
                        "fine_max": int_p, "detention_days": int_p}),
               compute_tools.penalty_and_deadline_calc, "L1", timeout_s=2))

    s(ToolSpec("video_extract_events", "事件驱动视频抽帧与时间轴事件合并",
               _schema({"attachment_id": str_p}, ["attachment_id"]),
               media_tools.video_extract_events, "L1", timeout_s=90))
    s(ToolSpec("transcribe_audio", "CPU int8 ASR 转写并输出带时间戳分段",
               _schema({"attachment_id": str_p, "language": str_p}, ["attachment_id"]),
               media_tools.transcribe_audio_tool, "L1", timeout_s=60))
    s(ToolSpec("image_similarity_search", "以图搜图/按图找页面，需配置图文编码器",
               _schema({"attachment_id": str_p, "query": str_p,
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 20}}),
               media_tools.image_similarity_search, "L1", timeout_s=20))

    s(ToolSpec("build_comparison_table", "按已检索证据生成对比矩阵 Markdown（不落盘）",
               _schema({"columns": {"type": "array", "items": str_p},
                        "rows": {"type": "array", "items": {"type": "object"}}}, ["columns", "rows"]),
               report_tools.build_comparison_table, "L1", timeout_s=5))
    s(ToolSpec("export_report", "受控导出报告到 data/exports/，必须人工审批",
               _schema({"filename": str_p, "content": str_p}, ["filename", "content"]),
               report_tools.export_report, "L2", timeout_s=10,
               risk_note="将向 data/exports/ 写入报告文件，需人工核对目标文件名与内容后批准"))
