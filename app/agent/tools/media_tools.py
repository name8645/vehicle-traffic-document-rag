"""视频与音频工具：事件时间轴、ASR 转写、以图搜图。"""
from __future__ import annotations

from typing import Any

from app.attachment_store import _load_info, _source_path
from app.evidence.models import EvidenceItem
from app.evidence.store import new_evidence_id, put_evidence
from app.vision.asr import transcribe_audio
from app.vision.multimodal_index import MultimodalIndex
from app.vision.video_events import extract_video_events


def _resolve_media_path(attachment_id: str):
    info = _load_info(attachment_id)
    if info is None:
        raise FileNotFoundError(f"附件不存在：{attachment_id}")
    return _source_path(info)


def video_extract_events(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    p = _resolve_media_path(str(args["attachment_id"]))
    trace_id = str(ctx.get("trace_id") or ctx.get("run_id") or "")
    from app.attachment_store import _ocr_rgb

    analysis = extract_video_events(p, ocr_fn=lambda rgb: _ocr_rgb(rgb)[0])
    ids = []
    for ev in analysis.events:
        ts = TimeSpan(start_s=ev.start_s, end_s=ev.end_s)
        eid = new_evidence_id()
        put_evidence(EvidenceItem(
            evidence_id=eid, source_type="video", trace_id=trace_id,
            time_span=ts, text=ev.ocr_text or ",".join(ev.labels),
            model_name="event_video_sampler",
        ))
        ev.evidence_id = eid
        ids.append(eid)
    return {**analysis.model_dump(mode="json"), "evidence_ids": ids}


def transcribe_audio_tool(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    p = _resolve_media_path(str(args["attachment_id"]))
    res = transcribe_audio(p, language=str(args.get("language", "zh")))
    trace_id = str(ctx.get("trace_id") or ctx.get("run_id") or "")
    ids = []
    for seg in res.segments:
        eid = new_evidence_id()
        put_evidence(EvidenceItem(
            evidence_id=eid, source_type="audio", trace_id=trace_id,
            time_span=TimeSpan(start_s=seg.start_s, end_s=seg.end_s),
            text=seg.text, model_name=f"faster-whisper:{res.model}",
        ))
        ids.append(eid)
    return {**res.model_dump(mode="json"), "evidence_ids": ids}


def image_similarity_search(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    idx = MultimodalIndex(encoder=ctx.get("image_encoder"))
    if args.get("attachment_id"):
        p = _resolve_media_path(str(args["attachment_id"]))
        hits = idx.search_by_image(str(p), top_k=int(args.get("top_k", 5)))
    else:
        hits = idx.search_by_image(str(args.get("query", "")), top_k=int(args.get("top_k", 5)))
    return {"hits": hits, "evidence_ids": []}
