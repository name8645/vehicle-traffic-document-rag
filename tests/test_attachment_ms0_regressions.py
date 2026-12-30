"""阶段 0 回归测试：P1-01 附件顺序截断、P1-02 重启后孤儿 TTL 误删。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import attachment_store as store
from app.main import app


@pytest.fixture(autouse=True)
def isolated_root(tmp_path, monkeypatch):
    root = tmp_path / "runtime" / "attachments"
    monkeypatch.setattr(store, "attachment_root", lambda: root)
    store._RECORDS.clear()
    yield root
    store._RECORDS.clear()


def _make_8page_pdf(path: Path) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    for page_no in range(1, 9):
        page = doc.new_page(width=595, height=842)
        fact = f"第 {page_no} 页专属条款 DP-{9000 + page_no}：本页核验周期为 {page_no * 7} 天。"
        page.insert_text((50, 80), fact, fontname="china-s", fontsize=14)
        for filler in range(3):
            page.insert_text(
                (50, 130 + filler * 24),
                f"第 {page_no} 页补充说明段落 {filler + 1}：用于填充正文长度，模拟真实执法手册版面内容。",
                fontname="china-s",
                fontsize=11,
            )
    data = doc.tobytes()
    doc.close()
    return data


def test_p1_01_tail_page_fact_is_retrieved_by_query(isolated_root):
    """8 页 PDF 第 6 页事实必须按问题召回，不能因顺序前 4 段被静默截断。"""
    client = TestClient(app)
    pdf_bytes = _make_8page_pdf(isolated_root.parent / "manual.pdf")
    up = client.post("/api/attachments", files={"file": ("manual.pdf", pdf_bytes, "application/pdf")})
    assert up.status_code == 202
    aid = up.json()["attachment_id"]
    info = client.get(f"/api/attachments/{aid}").json()
    assert info["status"] == "ready"
    assert info["media_info"]["pages"] == 8

    # 复现核心：问第 6 页事实，命中片段应包含第 6 页 DP-9006
    hits, _ = store.build_chat_hits([aid], query="第 6 页专属条款 DP-9006 的核验周期是多少天？")
    content = "\n".join(h.chunk.content for h in hits)
    assert "DP-9006" in content, f"第 6 页事实未被召回：{content[:600]}"
    assert all(h.chunk.doc_id == f"attachment__{aid}" for h in hits)
    assert any(h.chunk.page == 6 for h in hits)
    assert all(h.chunk.page >= 1 for h in hits)
    # 覆盖说明应明确告知命中页码范围，杜绝静默截断
    assert any("第 6 页" in " ".join(h.chunk.title_path) for h in hits)


def test_p1_01_multi_page_tail_facts_are_ranked_not_truncated(isolated_root):
    """不同页事实按与问题的相关性排序，不被顺序前 N 段挤掉。"""
    client = TestClient(app)
    text = "\n".join(f"第 {i} 页规则 RP-{100 + i}：某事项编号为 {i}，审核期限 {i * 3} 天。" for i in range(1, 13))
    up = client.post("/api/attachments", files={"file": ("rules.txt", text.encode("utf-8"), "text/plain")})
    aid = up.json()["attachment_id"]
    hits, _ = store.build_chat_hits([aid], query="RP-111 审核期限")
    content = "\n".join(h.chunk.content for h in hits)
    assert "RP-111" in content


def test_p1_02_restart_preserves_valid_attachment_older_than_ttl(isolated_root, monkeypatch):
    """重启后内存表为空，但磁盘 meta.json 有效的附件不得被孤儿 TTL 清理误删。"""
    client = TestClient(app)
    up = client.post("/api/attachments", files={"file": ("kept.txt", b"important evidence content", "text/plain")})
    aid = up.json()["attachment_id"]
    folder = isolated_root / aid
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    # 磁盘 meta.json 显示附件创建于 2 小时前（未过期），但目录 mtime 因系统时钟/同步异常超过 24 小时
    recent_ts = time.time() - 2 * 3600
    meta["created_at"] = recent_ts
    meta["updated_at"] = recent_ts
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    import os

    old_mtime = time.time() - 25 * 3600
    os.utime(folder, (old_mtime, old_mtime))

    # 模拟服务重启：内存记录清空，只留磁盘状态
    store._RECORDS.clear()
    # 新的上传会触发孤儿清理
    up2 = client.post("/api/attachments", files={"file": ("new.txt", b"fresh upload", "text/plain")})
    assert up2.status_code == 202
    assert folder.is_dir(), "有效旧附件被重启后孤儿清理误删"
    got = client.get(f"/api/attachments/{aid}")
    assert got.status_code == 200
    assert got.json()["status"] == "ready"
    assert got.json()["filename"] == "kept.txt"


def test_p1_02_only_expired_terminal_records_are_cleaned(isolated_root):
    """超过 TTL 的终态附件按规则清理，未过期附件保留。"""
    client = TestClient(app)
    old = client.post("/api/attachments", files={"file": ("old.txt", b"old evidence", "text/plain")}).json()["attachment_id"]
    fresh = client.post("/api/attachments", files={"file": ("fresh.txt", b"new evidence", "text/plain")}).json()["attachment_id"]

    old_meta = isolated_root / old / "meta.json"
    meta = json.loads(old_meta.read_text(encoding="utf-8"))
    old_ts = time.time() - 25 * 3600
    meta["created_at"] = old_ts
    meta["updated_at"] = old_ts
    old_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    import os

    os.utime(isolated_root / old, (old_ts, old_ts))
    store._RECORDS.clear()

    client.post("/api/attachments", files={"file": ("trigger.txt", b"trigger", "text/plain")})
    assert not (isolated_root / old).exists()
    assert (isolated_root / fresh).is_dir()


def test_p1_02_interrupted_records_restored_as_failed_not_deleted(isolated_root):
    """重启时 queued/processing 附件标记为 ATTACHMENT_INTERRUPTED，文件与元数据保留可重试。"""
    client = TestClient(app)
    aid = client.post("/api/attachments", files={"file": ("pending.txt", b"pending", "text/plain")}).json()["attachment_id"]
    folder = isolated_root / aid
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["status"] = "processing"
    meta["stage"] = "extract"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    store._RECORDS.clear()

    got = client.get(f"/api/attachments/{aid}")
    assert got.status_code == 200
    assert got.json()["status"] == "failed"
    assert got.json()["error_code"] == "ATTACHMENT_INTERRUPTED"
    assert folder.is_dir()
    assert (folder / "source.txt").is_file()
