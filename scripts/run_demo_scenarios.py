"""S1/S2/S3 三大标杆场景演示脚本（计划书 MS5）。

--generate-assets 生成合规合成样本（无真实车牌/隐私）；--run 连续跑 3 次并落盘可复算结果。
不伪造视觉/ASR 能力：缺权重或依赖时如实标记 degraded。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "examples" / "demo_assets"


def _font(size: int):
    p = "C:/Windows/Fonts/msyh.ttc"
    return ImageFont.truetype(p, size) if Path(p).is_file() else ImageFont.load_default()


def generate_assets() -> list[str]:
    ASSETS.mkdir(parents=True, exist_ok=True)
    # S1 合成红底横幅（纯色，OCR 无文字；用于验证 VLM 缺失时诚实拒答而非编造）
    img = Image.new("RGB", (640, 360), (220, 30, 30))
    banner = Image.new("RGB", (560, 90), (245, 245, 245))
    ImageDraw.Draw(banner).text((20, 20), "应急车道禁止占用 DP-9918", fill="black", font=_font(26))
    img.paste(banner, (40, 130))
    img.save(ASSETS / "red_banner_demo.png")

    # S2 10s 瞬态告警视频（4.5-5.4s 红色告警，均匀4帧会漏检）
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(ASSETS / "transient_event_demo.mp4"), fourcc, 4.0, (320, 180))
    for i in range(40):
        t = i / 4.0
        frame = np.full((180, 320, 3), 120, dtype=np.uint8)
        if 4.5 <= t <= 5.4:
            frame[:] = (0, 0, 220)
            cv2.putText(frame, "ALERT DP-7721", (25, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()

    # S3 50 页混合手册（事实均匀分布在第 37 页，验证后段按 query 召回）
    import pymupdf

    doc = pymupdf.open()
    for p in range(1, 51):
        page = doc.new_page(width=595, height=842)
        text = f"交管执法手册 第 {p} 页\n常规条款内容：记分周期十二个月。"
        if p == 37:
            text += "\n专项复核条款 DP-3700：事故复核申请期限为收到认定书之日起三日内。"
        page.insert_text((50, 80), text, fontname="china-s", fontsize=14)
    doc.save(ASSETS / "handbook_50p_demo.pdf")
    doc.close()
    return ["red_banner_demo.png", "transient_event_demo.mp4", "handbook_50p_demo.pdf"]


def _s1():
    from app.vision.image_quality import check_image_quality
    from app.vision.ocr_layout import extract_ocr_layout, to_plain_text
    from app.vision.vlm_client import ImageInput, VisionLLMClient, VisionUnavailable

    p = ASSETS / "red_banner_demo.png"
    quality = check_image_quality(p)
    lines = extract_ocr_layout(p)
    text = to_plain_text(lines)
    vlm_degraded = False
    try:
        VisionLLMClient().inspect_images([ImageInput.from_path(p)], "这张图是否有纯红色横幅？")
    except VisionUnavailable:
        vlm_degraded = True
    return {
        "scenario": "S1_evidence_image_review",
        "ok": quality.quality_gate != "fail" and bool(lines) and "DP-9918" in text,
        "ocr_chars": len(text), "bbox_lines": len(lines), "quality": quality.model_dump(),
        "vlm_degraded": vlm_degraded,
        "note": "VLM 未配置时如实标记降级，不虚构颜色判断",
    }


def _s2():
    from app.vision.video_events import extract_video_events

    a = extract_video_events(ASSETS / "transient_event_demo.mp4", decode_fps=4.0)
    caught = any(4.4 <= t <= 5.5 for t in a.sampled_timestamps)
    return {
        "scenario": "S2_video_timeline_rebuild",
        "ok": caught and bool(a.dense_windows),
        "duration_s": a.duration_s, "sampled_timestamps": a.sampled_timestamps,
        "dense_windows": a.dense_windows, "events": len(a.events),
        "note": "固定均匀4帧漏检 4.5-5.4s；事件驱动加密采样应捕获",
    }


def _s3():
    import pymupdf
    from app.attachment_store import _split_text_segments, build_chat_hits
    from app.schemas import AttachmentInfo

    # 直接读取第 37 页构造按 query 检索的附件片段，验证后段事实不被顺序截断
    doc = pymupdf.open(ASSETS / "handbook_50p_demo.pdf")
    segs = []
    for i, page in enumerate(doc, start=1):
        segs.extend(_split_text_segments(page.get_text(), i, f"第{i}页"))
    doc.close()
    import tempfile
    import app.attachment_store as store

    with tempfile.TemporaryDirectory() as td:
        folder = Path(td) / "deadbeef3700"
        folder.mkdir()
        (folder / "segments.json").write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
        now = time.time()
        info = AttachmentInfo(attachment_id="deadbeef3700", owner_id="default",
                              filename="handbook_50p_demo.pdf", category="document", status="ready",
                              created_at=now, updated_at=now)
        (folder / "meta.json").write_text(info.model_dump_json(), encoding="utf-8")
        old_root = store.attachment_root
        store.attachment_root = lambda: Path(td)
        store._RECORDS["deadbeef3700"] = info
        try:
            hits, _ = build_chat_hits(["deadbeef3700"], query="事故复核申请期限是几日 DP-3700")
            text = "\n".join(h.chunk.content for h in hits)
            matched_pages = sorted({h.chunk.page for h in hits})
        finally:
            store.attachment_root = old_root
            store._RECORDS.pop("deadbeef3700", None)
    return {
        "scenario": "S3_long_handbook_deep_read",
        "ok": "DP-3700" in text and "三日内" in text,
        "pages": 50, "selected_hits": len(hits),
        "matched_pages": matched_pages,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--generate-assets", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--repeat", type=int, default=3)
    args = p.parse_args()
    if args.generate_assets:
        print("生成样本：", ", ".join(generate_assets()))
    if not args.run:
        return 0
    rounds = []
    for i in range(args.repeat):
        t0 = time.perf_counter()
        res = {"round": i + 1, "cases": [_s1(), _s2(), _s3()]}
        res["ok"] = all(c["ok"] for c in res["cases"])
        res["elapsed_s"] = round(time.perf_counter() - t0, 2)
        rounds.append(res)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "repeat": args.repeat,
        "all_passed": all(r["ok"] for r in rounds),
        "rounds": rounds,
    }
    out = ROOT / "data" / "eval" / "demo_scenarios_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 三大标杆场景演示报告", "", f"连续 {args.repeat} 次全通过：{payload['all_passed']}", "",
             "| 轮次 | S1 图像审查 | S2 视频时间轴 | S3 50页深读 | 耗时(s) |", "|---|---|---|---|---:|"]
    lines += [f"| {r['round']} | " + " | ".join("PASS" if c["ok"] else "FAIL" for c in r["cases"])
              + f" | {r['elapsed_s']} |" for r in rounds]
    (ROOT / "data" / "eval" / "demo_scenarios_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"demo scenarios {args.repeat} rounds all_passed={payload['all_passed']} -> {out}")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
