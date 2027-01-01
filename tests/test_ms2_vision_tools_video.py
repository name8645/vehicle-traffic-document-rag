"""MS2 回归：检测 NMS、车牌脱敏、表格结构、视频瞬态事件采样、ASR 与图文向量索引。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.attachment_store import _extract_video
from app.evidence.models import BoundingBox, DetBox, OcrLine
from app.vision.asr import transcribe_audio
from app.vision.detector import TrafficDetector, nms
from app.vision.multimodal_index import MultimodalIndex
from app.vision.plate import PlateRecognizer, mask_plate, parse_plate_text
from app.vision.table_struct import ParsedTable, TableCell, matrix_to_html, parse_table_from_ocr, teds_like_score
from app.vision.video_events import extract_video_events, hamming, phash
from app.vision.vlm_client import VisionUnavailable

FONT = "C:/Windows/Fonts/msyh.ttc"


def _make_transient_video(path: Path, fps: float = 4.0, seconds: float = 10.0) -> Path:
    """合成 10s 视频：4.5–5.4s 出现红底瞬态告警卡，其余为静态灰底。"""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 180))
    assert writer.isOpened()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i in range(int(fps * seconds)):
        t = i / fps
        frame = np.full((180, 320, 3), 120, dtype=np.uint8)
        if 4.5 <= t <= 5.4:
            frame[:] = (0, 0, 220)
            cv2.putText(frame, "ALERT", (60, 100), font, 1.2, (255, 255, 255), 3)
        writer.write(frame)
    writer.release()
    return path


def test_detector_nms_and_missing_weights(tmp_path: Path):
    a = DetBox(label="机动车", conf=0.9, bbox=BoundingBox(x0=0.1, y0=0.1, x1=0.5, y1=0.5))
    b = DetBox(label="机动车", conf=0.8, bbox=BoundingBox(x0=0.12, y0=0.12, x1=0.52, y1=0.52))
    c = DetBox(label="行人", conf=0.7, bbox=BoundingBox(x0=0.12, y0=0.12, x1=0.52, y1=0.52))
    assert [x.conf for x in nms([b, a, c])] == [0.9, 0.7]
    det = TrafficDetector(model_path=tmp_path / "missing.pt")
    assert det.status()["available"] is False
    with pytest.raises(VisionUnavailable) as exc:
        det.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert "不会伪造检测框" in str(exc.value)
    injected = TrafficDetector(infer_fn=lambda _arr: [a, c])
    assert [x.label for x in injected.detect(np.zeros((100, 100, 3), dtype=np.uint8))] == ["机动车", "行人"]


def test_plate_parse_and_mask():
    assert parse_plate_text("京A·12345") == "京A12345"
    assert parse_plate_text("粤B D12345") == "粤BD12345"
    assert parse_plate_text("无关文字") == ""
    assert mask_plate("京A12345") == "京A***45"
    rec = PlateRecognizer(infer_fn=lambda _img: [{"plate": "京A12345", "confidence": 0.95}])
    out = rec.recognize("x")
    assert out[0].plate == "京A12345" and out[0].masked == "京A***45"


def test_table_struct_and_teds_like_score():
    cells = [
        TableCell(row=0, col=0, text="车型"), TableCell(row=0, col=1, text="记分"),
        TableCell(row=1, col=0, text="闯红灯"), TableCell(row=1, col=1, text="6分"),
    ]
    table = ParsedTable(page=1, rows=2, cols=2, cells=cells, html=matrix_to_html(2, 2, cells))
    assert "<td>车型</td>" in table.html and "<td>6分</td>" in table.html
    assert teds_like_score(table, table) == 1.0
    assert teds_like_score(table, ParsedTable(page=1, rows=1, cols=1, cells=[])) == 0.0
    lines = [
        OcrLine(text="车型", bbox=BoundingBox(x0=0.05, y0=0.10, x1=0.2, y1=0.15)),
        OcrLine(text="记分", bbox=BoundingBox(x0=0.45, y0=0.10, x1=0.6, y1=0.15)),
        OcrLine(text="闯红灯", bbox=BoundingBox(x0=0.05, y0=0.30, x1=0.2, y1=0.35)),
        OcrLine(text="6分", bbox=BoundingBox(x0=0.45, y0=0.30, x1=0.6, y1=0.35)),
    ]
    parsed = parse_table_from_ocr(lines)
    assert parsed.rows == 2 and parsed.cols == 2 and parsed.cells[3].text == "6分"


def test_video_transient_event_captured(tmp_path: Path):
    video = _make_transient_video(tmp_path / "transient.mp4")
    analysis = extract_video_events(video, decode_fps=4.0, max_samples=30)
    assert analysis.duration_s == pytest.approx(10.0, abs=0.3)
    assert analysis.dense_windows, "运动突增应触发加密采样"
    assert any(4.4 <= t <= 5.5 for t in analysis.sampled_timestamps), (
        f"应采到 4.5-5.4s 瞬态告警帧，实际采样={analysis.sampled_timestamps}"
    )
    assert phash(np.full((64, 64, 3), 10, dtype=np.uint8)) == phash(np.full((64, 64, 3), 10, dtype=np.uint8))
    assert hamming(0b1010, 0b1000) == 1


def test_attachment_video_uses_event_driven_extraction(tmp_path: Path):
    video = _make_transient_video(tmp_path / "clip.mp4")
    folder = tmp_path / "out"
    folder.mkdir()
    segments, meta, warning, preview = _extract_video(video, folder)
    assert preview and (folder / "preview.jpg").is_file()
    assert meta["extraction"] == "event_driven_ocr"
    assert meta["sampled_frames"] >= 1
    assert meta["dense_windows"]
    assert isinstance(segments, list)


def test_asr_unavailable_honest(tmp_path: Path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    with pytest.raises(VisionUnavailable) as exc:
        transcribe_audio(audio)
    assert "不会伪造" in str(exc.value) or "未安装" in str(exc.value)


def test_multimodal_index_with_injected_encoder(tmp_path, monkeypatch):
    monkeypatch.setattr("app.vision.multimodal_index.get_settings", lambda: type("S", (), {"runtime_dir": tmp_path})())
    idx = MultimodalIndex(encoder=lambda _x: [1.0, 0.0, 0.0])
    idx.upsert("img1", "a", doc_id="doc1", page=2, label="限速标志")
    idx.upsert("img2", "b", doc_id="doc2", page=1, label="禁停标志")
    hits = idx.search_by_image("query", top_k=2)
    assert len(hits) == 2 and hits[0]["score"] == 1.0
    assert idx.delete_doc("doc1") == 1
    assert idx.status()["indexed_images"] == 1
    bare = MultimodalIndex()
    with pytest.raises(VisionUnavailable):
        bare.search_by_image("query")
