"""聊天附件接口、限制校验、状态流转、失败重试移除及 /chat 衔接测试。"""
from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import attachment_store as store
from app.api import chat as chat_api
from app.api import ingest as ingest_api
from app.generation.judge import JudgeVerdict  # noqa: F401 - 保留判官模块导入检查
from app.main import app
from app.schemas import Chunk, IngestJob, RetrievedHit, RetrievalTrace


@pytest.fixture(autouse=True)
def isolated_attachment_root(tmp_path, monkeypatch):
    root = tmp_path / "runtime" / "attachments"
    monkeypatch.setattr(store, "attachment_root", lambda: root)
    store._RECORDS.clear()
    yield root
    store._RECORDS.clear()


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (160, 60), "white").save(buf, format="PNG")
    return buf.getvalue()


def _wav_bytes(seconds: float = 0.25, rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def test_limits_and_reject_unsupported_empty_corrupt_and_oversize(monkeypatch):
    client = TestClient(app)
    limits = client.get("/api/attachments/limits")
    assert limits.status_code == 200
    body = limits.json()
    assert body["max_files_per_message"] == 5
    assert set(body["categories"]) == {"image", "document", "audio", "video"}
    assert body["categories"]["video"]["max_bytes"] == 100 * 1024 * 1024
    assert body["kb_upload"]["max_mb"] == 30

    r = client.post("/api/attachments", files={"file": ("run.exe", b"MZ123", "application/octet-stream")})
    assert r.status_code == 422 and r.json()["code"] == "ATTACHMENT_TYPE_UNSUPPORTED"

    r = client.post("/api/attachments", files={"file": ("fake.png", b"not a png", "image/png")})
    assert r.status_code == 422 and r.json()["code"] == "ATTACHMENT_CORRUPT"
    # 同步校验失败不得残留孤儿目录
    assert list(store.attachment_root().iterdir()) == []

    r = client.post("/api/attachments", files={"file": ("empty.txt", b"   ", "text/plain")})
    assert r.status_code == 422 and r.json()["code"] == "ATTACHMENT_CORRUPT"

    monkeypatch.setitem(store.CATEGORY_SPECS["document"], "max_bytes", 64)
    r = client.post("/api/attachments", files={"file": ("big.txt", "a" * 100, "text/plain")})
    assert r.status_code == 413 and r.json()["code"] == "ATTACHMENT_TOO_LARGE"
    assert not [p for p in store.attachment_root().iterdir() if p.is_dir()]


def test_video_decode_failure_retry_remove_and_send_guard(isolated_attachment_root):
    client = TestClient(app)
    # 伪造合法 ftyp 容器头：POST 通过，后台 OpenCV 解码阶段转为 failed
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 128
    created = client.post("/api/attachments", files={"file": ("broken.mp4", fake_mp4, "video/mp4")})
    assert created.status_code == 202
    aid = created.json()["attachment_id"]
    folder = isolated_attachment_root / aid
    assert folder.is_dir()

    got = client.get(f"/api/attachments/{aid}").json()
    assert got["status"] == "failed"
    assert got["error_code"] == "ATTACHMENT_VIDEO_DECODE"
    assert "解码" in got["error_message"]

    # 失败附件不能被 /chat 静默忽略或当作正文使用
    denied = client.post("/chat", json={"query": "看视频", "attachment_ids": [aid]})
    assert denied.status_code == 422 and denied.json()["code"] == "ATTACHMENT_FAILED"

    retried = client.post(f"/api/attachments/{aid}/retry")
    assert retried.status_code == 202 and retried.json()["retry_count"] == 1
    assert client.get(f"/api/attachments/{aid}").json()["status"] == "failed"
    # 非 failed 状态重试返回 409（直接置为 processing，避免后台任务在响应后再次完成）
    store._RECORDS[aid].status = "processing"
    conflict = client.post(f"/api/attachments/{aid}/retry")
    assert conflict.status_code == 409 and conflict.json()["code"] == "ATTACHMENT_RETRY_CONFLICT"

    preview_missing = client.get(f"/api/attachments/{aid}/preview")
    assert preview_missing.status_code == 404

    deleted = client.delete(f"/api/attachments/{aid}")
    assert deleted.status_code == 200 and deleted.json()["removed"] is True
    assert not folder.exists()
    assert client.get(f"/api/attachments/{aid}").status_code == 404
    assert client.delete(f"/api/attachments/{aid}").status_code == 404


class _Retriever:
    def __init__(self, low=False):
        self.low = low

    def counts(self):
        return {"vector": 1, "bm25": 1}

    def retrieve(self, query, config="C", top_k=5, city=None, use_rewrite=False):
        chunk = Chunk(
            chunk_id="kb1", doc_id="kb__1", title="库内规定", page=1, type="text",
            content="库内相关规定片段。", kind="text",
        )
        hit = RetrievedHit(chunk=chunk, score=0.1, rerank_score=-5.0 if self.low else 8.0, rank=1)
        return RetrievalTrace(config=config, query=query, vector_hits=[hit], final_hits=[hit], fused_hits=[hit])


class _NoJudge:
    available = False


class _CaptureLLM:
    last_context = ""

    def __init__(self):
        self.available = True
        self.provider = "local"
        self.model = "mock"

    def generate(self, query, context):
        _CaptureLLM.last_context = context
        return "测试专用车辆检验周期为37个月[2]"

    def stream(self, query, context):
        yield from self.generate(query, context)


def test_text_attachment_flows_into_chat_context_and_citations(monkeypatch):
    client = TestClient(app)
    secret_fact = "附件补充规定：测试专用车辆检验周期为37个月，仅限测试场景。"
    up = client.post(
        "/api/attachments",
        files={"file": ("notice.txt", secret_fact.encode("utf-8"), "text/plain")},
    )
    assert up.status_code == 202
    aid = up.json()["attachment_id"]
    info = client.get(f"/api/attachments/{aid}").json()
    assert info["status"] == "ready" and info["text_chars"] >= len(secret_fact)
    assert "37个月" in info["excerpt"]

    monkeypatch.setattr(chat_api, "HybridRetriever", lambda: _Retriever(low=True))
    monkeypatch.setattr(chat_api, "_get_judges", lambda: _NoJudge())
    monkeypatch.setattr(chat_api, "LLMClient", lambda: _CaptureLLM())
    logs = []
    monkeypatch.setattr(chat_api, "log_request", lambda payload: logs.append(payload))

    resp = client.post(
        "/chat",
        json={"query": "测试专用车辆检验周期是多少？", "mode": "json", "attachment_ids": [aid]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["refused"] is False
    assert data["attachment_ids"] == [aid]
    assert "37个月" in _CaptureLLM.last_context
    assert f"[附件] notice.txt" in _CaptureLLM.last_context
    assert any(c["doc_id"] == f"attachment__{aid}" for c in data["citations"])
    assert logs[-1]["attachment_ids"] == [aid] and logs[-1]["attachment_count"] == 1

    # SSE 同样传递 attachment_ids，且先完成引用事件
    with client.stream(
        "POST", "/chat",
        json={"query": "周期？", "mode": "stream", "attachment_ids": [aid]},
    ) as sr:
        sse_text = "".join(sr.iter_text())
    assert "event: references" in sse_text and "event: done" in sse_text
    payloads = [json.loads(ln[6:]) for ln in sse_text.splitlines() if ln.startswith("data: ")]
    assert all(p.get("attachment_ids") == [aid] for p in payloads if "attachment_ids" in p)

    # 数量上限、非法 ID 与不存在 ID 的边界
    too_many = client.post("/chat", json={"query": "x", "attachment_ids": [f"id{i}" for i in range(6)]})
    assert too_many.status_code == 422
    bad_id = client.post("/chat", json={"query": "x", "attachment_ids": ["../escape"]})
    assert bad_id.status_code == 422
    missing = client.post("/chat", json={"query": "x", "attachment_ids": ["a" * 12]})
    assert missing.status_code == 404 and missing.json()["code"] == "ATTACHMENT_NOT_FOUND"


def test_processing_attachment_returns_409_and_can_be_removed(monkeypatch):
    client = TestClient(app)
    monkeypatch.setattr(store, "process_attachment", lambda aid: None)
    up = client.post("/api/attachments", files={"file": ("a.txt", b"hello world", "text/plain")})
    aid = up.json()["attachment_id"]
    assert client.get(f"/api/attachments/{aid}").json()["status"] == "queued"

    monkeypatch.setattr(chat_api, "HybridRetriever", lambda: _Retriever())
    not_ready = client.post("/chat", json={"query": "hello", "attachment_ids": [aid]})
    assert not_ready.status_code == 409 and not_ready.json()["code"] == "ATTACHMENT_NOT_READY"
    retry_conflict = client.post(f"/api/attachments/{aid}/retry")
    assert retry_conflict.status_code == 409
    assert client.delete(f"/api/attachments/{aid}").status_code == 200


def test_image_video_audio_processing_paths(monkeypatch):
    monkeypatch.setattr(store, "_ocr_rgb", lambda arr: ("机动车违法记分 6 分", 0.98))
    client = TestClient(app)

    img = client.post("/api/attachments", files={"file": ("law.png", _png_bytes(), "image/png")})
    img_info = client.get(f"/api/attachments/{img.json()['attachment_id']}").json()
    assert img_info["status"] == "ready" and img_info["media_info"]["width"] == 160
    assert client.get(f"/api/attachments/{img_info['attachment_id']}/preview").status_code == 200

    wav = client.post("/api/attachments", files={"file": ("note.wav", _wav_bytes(), "audio/wav")})
    wav_info = client.get(f"/api/attachments/{wav.json()['attachment_id']}").json()
    assert wav_info["status"] == "ready"
    assert wav_info["media_info"]["duration_seconds"] == 0.25
    assert "未配置语音转写" in wav_info["warning"]
    # 未转写音频转成明确的元数据片段，不伪造语音内容
    hits, _ = store.build_chat_hits([wav_info["attachment_id"]])
    assert "非内容转写" in hits[0].chunk.content

    # 用 OpenCV 生成 0.6 秒真实 MP4，验证关键帧解码 + OCR 链路
    import cv2
    import numpy as np

    mp4_path = Path(store.attachment_root()).parent / "sample.mp4"
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 90))
    if writer.isOpened():
        for i in range(6):
            frame = np.full((90, 160, 3), 255, dtype=np.uint8)
            cv2.putText(frame, f"Rule {i}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            writer.write(frame)
        writer.release()
        with mp4_path.open("rb") as f:
            vid = client.post("/api/attachments", files={"file": ("clip.mp4", f, "video/mp4")})
        assert vid.status_code == 202
        vid_info = client.get(f"/api/attachments/{vid.json()['attachment_id']}").json()
        assert vid_info["status"] == "ready"
        assert vid_info["media_info"]["sampled_frames"] >= 1
        assert "画面文字" in vid_info["excerpt"]
        assert client.get(f"/api/attachments/{vid_info['attachment_id']}/preview").status_code == 200
    else:
        writer.release()


def test_legacy_ingest_upload_contract_still_works(isolated_attachment_root, tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    settings = get_settings_for_test()
    monkeypatch.setattr(settings, "raw_dir", raw)

    pdf_path = tmp_path / "sample.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Traffic rule test page content with enough characters.")
    pdf.save(str(pdf_path))
    pdf.close()

    def fake_run(job_id, doc_ids, force, extra_docs):
        job = ingest_api.JOBS[job_id]
        job.status = "done"
        job.stage = "done"
        job.chunk_count = 1
        job.processed = 1

    monkeypatch.setattr(ingest_api, "_run_job", fake_run)
    client = TestClient(app)
    with pdf_path.open("rb") as f:
        resp = client.post("/ingest/upload", files={"file": ("sample.pdf", f, "application/pdf")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["job_id"] and body["status"] == "queued"
    polled = client.get(f"/ingest/{body['job_id']}")
    assert polled.status_code == 200 and polled.json()["status"] == "done"
    assert list((raw / "uploads").glob("*.pdf"))


def get_settings_for_test():
    from app.config import get_settings

    return get_settings()
