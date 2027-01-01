"""视觉工具：OCR 版面、目标/标志检测、车牌、表格结构、VLM 语义观察。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from app.attachment_store import _load_info, _source_path
from app.evidence.models import EvidenceItem, TimeSpan
from app.evidence.store import new_evidence_id, put_evidence
from app.vision.detector import TrafficDetector
from app.vision.image_quality import check_image_quality
from app.vision.ocr_layout import extract_ocr_layout, to_plain_text
from app.vision.plate import PlateRecognizer
from app.vision.table_struct import parse_table_from_ocr
from app.vision.vlm_client import ImageInput, VisionLLMClient, VisionUnavailable


def _resolve_image_ref(args: dict[str, Any]) -> Path:
    if args.get("image_path"):
        p = Path(str(args["image_path"]))
        if p.is_file():
            return p
        raise FileNotFoundError(f"图片不存在：{p}")
    aid = str(args.get("attachment_id") or "")
    info = _load_info(aid)
    if info is None:
        raise FileNotFoundError(f"附件不存在：{aid}")
    p = _source_path(info)
    if not p.is_file():
        raise FileNotFoundError("附件源文件不存在")
    return p


def _record_evidence(text: str, trace_id: str, source_type: str = "attachment_img", bbox=None, model_name: str = "") -> str:
    eid = new_evidence_id()
    put_evidence(EvidenceItem(
        evidence_id=eid, source_type=source_type, trace_id=trace_id,
        bbox=bbox, text=text, quote_span=text[:300], model_name=model_name,
    ))
    return eid


def image_ocr_layout(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    p = _resolve_image_ref(args)
    quality = check_image_quality(p)
    if quality.quality_gate == "fail":
        return {"status": "rejected", "quality": quality.model_dump(), "lines": [], "evidence_ids": []}
    lines = extract_ocr_layout(p, page=int(args.get("page", 1)))
    trace_id = str(ctx.get("trace_id") or ctx.get("run_id") or "")
    ids = [
        _record_evidence(l.text, trace_id, bbox=l.bbox.as_list(), model_name="rapidocr")
        for l in lines[:40]
    ]
    return {
        "text": to_plain_text(lines),
        "lines": [l.model_dump(mode="json") for l in lines[:80]],
        "quality": quality.model_dump(),
        "evidence_ids": ids,
    }


def detect_traffic_objects(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    p = _resolve_image_ref(args)
    det = TrafficDetector(conf_threshold=float(args.get("conf_threshold", 0.25)))
    boxes = det.detect(p, classes=args.get("classes"))
    trace_id = str(ctx.get("trace_id") or ctx.get("run_id") or "")
    ids = [
        _record_evidence(f"{b.label} conf={b.conf:.2f}", trace_id, bbox=b.bbox.as_list(), model_name=det.model_version)
        for b in boxes[:40]
    ]
    return {"boxes": [b.model_dump(mode="json") for b in boxes[:50]], "evidence_ids": ids}


def recognize_traffic_signs(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    out = detect_traffic_objects({**args, "classes": ["限速标志", "禁令标志", "指示标志"]}, ctx)
    return {"signs": out["boxes"], "evidence_ids": out["evidence_ids"]}


def recognize_plate(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    p = _resolve_image_ref(args)
    rec = PlateRecognizer(mask_plate_output=bool(args.get("mask_plate", True)))
    plates = rec.recognize(p)
    trace_id = str(ctx.get("trace_id") or ctx.get("run_id") or "")
    ids = []
    for pl in plates:
        visible = pl.masked if args.get("mask_plate", True) else pl.plate
        ids.append(_record_evidence(f"车牌：{visible}", trace_id, bbox=pl.bbox, model_name=pl.model_version))
    return {"plates": [pl.model_dump(mode="json") for pl in plates], "evidence_ids": ids}


def parse_table_structure(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    p = _resolve_image_ref(args)
    lines = extract_ocr_layout(p, page=int(args.get("page", 1)))
    with __import__("PIL.Image", fromlist=["Image"]) as PIL:
        w, h = PIL.Image.open(p).size
    table = parse_table_from_ocr(lines, page=int(args.get("page", 1)), width=w, height=h)
    eid = _record_evidence(table.html, str(ctx.get("trace_id") or ctx.get("run_id") or ""),
                           source_type="attachment_pdf", bbox=table.bbox.as_list() if table.bbox else None,
                           model_name="ocr_table_geometry")
    return {**table.model_dump(mode="json"), "evidence_ids": [eid]}


def vlm_inspect(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    p = _resolve_image_ref(args)
    client = VisionLLMClient(backend=args.get("backend"))
    result = client.inspect_images(
        [ImageInput.from_path(p, detail=args.get("detail", "high"), max_side=int(args.get("max_side", 1280)))],
        prompt=str(args.get("question") or "客观描述画面中的交通标志、车辆状态与颜色，不要推断未出现的目标"),
        response_schema=args.get("response_schema"),
    )
    eid = _record_evidence(result.text[:3000], str(ctx.get("trace_id") or ctx.get("run_id") or ""),
                           model_name=f"{client.provider}:{client.model}")
    return {
        "text": result.text, "provider": result.provider, "model": result.model,
        "degraded": result.degraded, "image_tokens_est": result.image_tokens_est,
        "latency_ms": result.latency_ms, "evidence_ids": [eid],
    }
