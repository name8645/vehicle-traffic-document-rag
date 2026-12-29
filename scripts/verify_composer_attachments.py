"""输入框宽窄与附件上传端到端验收（真实后端 + 浏览器 UI + 受控模拟恢复路径）。

运行：D:/Anaconda3/python.exe scripts/verify_composer_attachments.py
说明：
- 不在线上索引执行「上传并入库」，只验证旧表单已迁移、客户端限制与现有 /ingest/upload 契约（后者由单测覆盖）。
- 真实上传的测试附件在结束时通过 DELETE 清理，保证知识库 1396 块不变。
"""
from __future__ import annotations

import atexit
import json
import re
import tempfile
import time
import wave
from pathlib import Path

import httpx
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"


def check(results: list[dict], name: str, ok: bool, detail) -> None:
    results.append({"name": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


_SCRIPT_ROOT = Path(__file__).resolve().parents[1]


def cleanup_test_artifacts(root: Path = _SCRIPT_ROOT / "data" / "runtime" / "attachments") -> int:
    """只删除脚本专属特征文件（不动用户同名文件）。"""
    removed = 0
    for meta in root.glob("*/meta.json"):
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            fname = data.get("filename") or ""
            matched = False
            if fname == "chat_attach_e2e.txt":
                seg = meta.parent / "segments.json"
                matched = seg.is_file() and "AX-7731" in seg.read_text(encoding="utf-8")
            elif fname == "broken.mp4":
                src = meta.parent / "source.mp4"
                matched = src.is_file() and src.read_bytes() == b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 256
            elif fname == "sample.wav":
                matched = data.get("size_bytes") == 4044
            elif fname == "sample.png":
                mi = data.get("media_info") or {}
                matched = mi.get("width") == 420 and mi.get("height") == 100
            elif fname.startswith("bulk_") and fname.endswith(".txt"):
                matched = data.get("size_bytes", 0) < 40
            if matched:
                r = httpx.delete(f"{BASE}/api/attachments/{data['attachment_id']}", timeout=10)
                if r.status_code == 200:
                    removed += 1
        except Exception:
            pass
    return removed


def main() -> int:
    results: list[dict] = []
    cleanup_test_artifacts()
    atexit.register(cleanup_test_artifacts)
    tmp = Path(tempfile.mkdtemp(prefix="rag_ui_e2e_"))

    # 准备测试文件
    fact_file = tmp / "chat_attach_e2e.txt"
    fact_file.write_text("附件规则编号 AX-7731：测试专用清洁能源洒水车保养周期为43天，仅限演示环境。", encoding="utf-8")
    wav_path = tmp / "sample.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * 2000)
    img_path = tmp / "sample.png"
    canvas = Image.new("RGB", (420, 100), "white")
    ImageDraw.Draw(canvas).text((16, 38), "Traffic rule test 6 points", fill="black")
    canvas.save(img_path)
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 256

    # 后端接口直接验证 413 超限与不支持格式（前端同样预检）
    big_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * (20 * 1024 * 1024 + 1)
    r_big = httpx.post(f"{BASE}/api/attachments", files={"file": ("huge.png", big_png, "image/png")}, timeout=60)
    check(results, "live_api_image_over_20MB_413", r_big.status_code == 413 and r_big.json()["code"] == "ATTACHMENT_TOO_LARGE", {"status": r_big.status_code, "code": r_big.json().get("code")})
    r_exe = httpx.post(f"{BASE}/api/attachments", files={"file": ("bad.exe", b"MZ123456", "application/octet-stream")}, timeout=30)
    check(results, "live_api_exe_rejected_422", r_exe.status_code == 422 and r_exe.json()["code"] == "ATTACHMENT_TYPE_UNSUPPORTED", {"status": r_exe.status_code, "code": r_exe.json().get("code")})

    overview_before = httpx.get(f"{BASE}/api/overview", timeout=30).json()["index_counts"]

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(headless=True)
        except Exception:
            browser = p.chromium.launch(channel="chrome", headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 980})
        page = context.new_page()
        chat_bodies: list[dict] = []
        page.on("request", lambda req: chat_bodies.append(req.post_data_json) if req.url.endswith("/chat") and req.method == "POST" and req.post_data_json else None)

        try:
            page.goto(f"{BASE}/", wait_until="networkidle")
            box = page.locator('[data-testid="composer-box"]')
            box.wait_for(state="visible")
            w_wide0 = box.bounding_box()["width"]
            page.click('[data-testid="width-narrow"]')
            page.wait_for_timeout(300)
            w_narrow = box.bounding_box()["width"]
            page.click('[data-testid="width-standard"]')
            page.wait_for_timeout(300)
            w_standard = box.bounding_box()["width"]
            page.click('[data-testid="width-wide"]')
            page.wait_for_timeout(300)
            w_wide = box.bounding_box()["width"]
            check(results, "ui_width_mapping_and_980_cap", w_narrow < w_standard < w_wide and w_wide <= 981, {
                "narrow": round(w_narrow, 1), "standard": round(w_standard, 1), "wide_initial_and_after": [round(w_wide0, 1), round(w_wide, 1)]
            })

            page.set_viewport_size({"width": 700, "height": 980})
            page.click('[data-testid="width-wide"]')
            page.wait_for_timeout(300)
            w_small_wide = box.bounding_box()["width"]
            page.click('[data-testid="width-narrow"]')
            page.wait_for_timeout(300)
            w_small_narrow = box.bounding_box()["width"]
            # 700px 视口下外层内宽约 676px：宽档不得超过容器内宽与原 980 上限，窄档仍为 640px
            check(results, "ui_width_mobile_container_boundary", w_small_wide <= 677 and w_small_narrow <= 641 and w_small_narrow < w_small_wide, {"viewport": 700, "wide": round(w_small_wide, 1), "narrow": round(w_small_narrow, 1)})
            page.set_viewport_size({"width": 1440, "height": 980})
            page.wait_for_timeout(300)

            page.click('[data-testid="toggle-limits"]')
            limits_text = page.locator('[data-testid="attachment-limits"]').inner_text()
            check(results, "ui_limits_spec_visible", all(s in limits_text for s in ["20MB", "30MB", "50MB", "100MB", "5 个", ".mp3", ".mp4", ".docx"]), limits_text[:180])

            # KnowledgePanel 独立表单已迁移验证
            page.get_by_role("radio", name="知识库管理").check() if False else page.locator('label:has-text("知识库管理")').click()
            page.locator('[data-testid="kb-upload-moved-notice"]').wait_for(state="visible")
            standalone_inputs = page.locator('.kb-panel input[type="file"]').count()
            check(results, "standalone_kb_upload_removed", standalone_inputs == 0, {"standalone_file_inputs": standalone_inputs})
            page.click('[data-testid="go-chat-upload"]')
            page.click('[data-testid="mode-kb"]')
            kb_inside = page.locator('[data-testid="composer-box"] [data-testid="kb-upload-panel"]').count()
            kb_file_input = page.locator('[data-testid="kb-file-input"]')
            kb_file_input.set_input_files({"name": "notes.txt", "mimeType": "text/plain", "buffer": b"plain text not allowed in kb"})
            page.locator('[data-testid="upload-notice"]').wait_for(state="visible")
            kb_notice = page.locator('[data-testid="upload-notice"]').inner_text()
            check(results, "kb_upload_migrated_into_composer_and_limits", kb_inside == 1 and "知识库入库不支持" in kb_notice, {"inside_composer": kb_inside, "notice": kb_notice[:100]})
            page.click('[data-testid="mode-chat"]')

            file_input = page.locator('[data-testid="chat-file-input"]')
            # 数量上限：一次选 6 个，最多进 5 个；随后移除全部并确认服务端同步删除
            six = [{"name": f"bulk_{i}.txt", "mimeType": "text/plain", "buffer": f"测试批量附件 {i}".encode("utf-8")} for i in range(6)]
            file_input.set_input_files(six)
            page.locator('[data-testid="upload-notice"]').filter(has_text="单次最多").wait_for(state="visible", timeout=10000)
            count_before_remove = page.locator('[data-testid="attachment-item"]').count()
            page.locator('[data-status="ready"]').first.wait_for(state="visible", timeout=15000)
            page.wait_for_function("Array.from(document.querySelectorAll('[data-testid=\"attachment-item\"]')).every(e => e.dataset.status === 'ready')", timeout=20000)
            # 逐一点击移除并检查前端列表清空（接口删除行为由后端单测覆盖）
            while page.locator('[data-testid="attachment-list"] button:has-text("移除")').count():
                page.locator('[data-testid="attachment-list"] button:has-text("移除")').first.click()
                page.wait_for_timeout(120)
            check(results, "ui_batch_count_limit_and_remove_all", count_before_remove == 5 and page.locator('[data-testid="attachment-item"]').count() == 0, {"kept_items": count_before_remove})

            # 真实损坏 MP4：处理失败 -> 发送拦截 -> 重试仍失败但状态清晰 -> 移除
            file_input.set_input_files({"name": "broken.mp4", "mimeType": "video/mp4", "buffer": fake_mp4})
            bad_item = page.locator('[data-testid="attachment-item"][data-status="failed"]')
            bad_item.wait_for(state="visible", timeout=20000)
            err_text = bad_item.inner_text()
            before_user_msgs = page.locator(".msg-user-bubble").count()
            page.locator('textarea[data-testid="chat-textarea"]').fill("看这个视频说了什么")
            page.click('[data-testid="send-btn"]')
            page.wait_for_timeout(500)
            still_no_user_msg = page.locator(".msg-user-bubble").count() == before_user_msgs
            bad_item.locator('button:has-text("重试")').click()
            page.wait_for_timeout(300)
            page.locator('[data-testid="attachment-item"][data-status="failed"]').wait_for(state="visible", timeout=20000)
            retry_err = page.locator('[data-testid="attachment-item"][data-status="failed"]').inner_text()
            bad_item = page.locator('[data-testid="attachment-item"][data-status="failed"]')
            bad_item.locator('button:has-text("移除")').click()
            page.locator('[data-testid="attachment-item"]').first.wait_for(state="detached", timeout=5000)
            check(results, "ui_failed_retry_guard_and_remove", "解析失败" in err_text and "ATTACHMENT_VIDEO_DECODE" in err_text and still_no_user_msg and "解析失败" in retry_err and page.locator('[data-testid="attachment-item"]').count() == 0, {
                "initial_error": err_text[-140:], "send_blocked": still_no_user_msg, "retry_error": retry_err[-140:]
            })

            # 图片 OCR + 缩略图真实链路
            file_input.set_input_files(str(img_path))
            page.locator('[data-testid="attachment-item"][data-status="ready"]').wait_for(state="visible", timeout=60000)
            thumb = page.locator(".att-thumb").first
            thumb.wait_for(state="visible")
            check(results, "ui_image_ocr_and_preview", thumb.evaluate("el => el.complete && el.naturalWidth > 0"), page.locator('[data-testid="attachment-success-detail"]').inner_text()[:120])
            page.locator('button:has-text("移除")').last.click()
            page.wait_for_timeout(200)

            # 音频默认元数据路径：成功上传 + 明示未伪造转写 + 移除
            file_input.set_input_files(str(wav_path))
            page.locator('[data-testid="attachment-item"][data-status="ready"]').wait_for(state="visible", timeout=20000)
            audio_text = page.locator('[data-testid="attachment-item"]').inner_text()
            page.locator('button:has-text("移除")').last.click()
            page.wait_for_timeout(200)
            check(results, "ui_audio_metadata_warning_not_faked", "未配置语音转写" in audio_text and "成功" in audio_text, audio_text[-150:])

            # 真实文本附件 -> /chat attachment_ids -> GPU qwen3.5-9b 回答与附件引用
            file_input.set_input_files(str(fact_file))
            page.locator('[data-testid="attachment-item"][data-status="ready"]').wait_for(state="visible", timeout=20000)
            page.locator('textarea[data-testid="chat-textarea"]').fill("附件规则 AX-7731 中测试专用清洁能源洒水车的保养周期是多少天？")
            page.click('[data-testid="send-btn"]')
            page.locator(".msg-user-bubble").first.wait_for(state="visible", timeout=10000)
            # 等待 AI 生成完成：流式光标消失或错误提示出现
            page.wait_for_function(
                "() => { const cards = document.querySelectorAll('.msg-ai'); if (!cards.length) return false; const c = cards[cards.length-1]; return !c.querySelector('.streaming-cursor') && (c.querySelector('.answer-html')?.innerText || c.querySelector('.el-alert')?.innerText || '').length > 5 }",
                timeout=150000,
            )
            page.wait_for_timeout(300)
            last_ai_text = page.locator(".msg-ai .ai-body").last.inner_text()
            ref_titles = page.locator(".msg-ai .ref-title").all_inner_texts()
            sent_payload = chat_bodies[-1] if chat_bodies else {}
            sent_ids = sent_payload.get("attachment_ids") or []
            check(results, "ui_chat_attachment_ids_handoff_and_answer", len(sent_ids) == 1 and "43" in last_ai_text and any("[附件]" in t and "chat_attach_e2e" in t for t in ref_titles), {
                "attachment_ids": sent_ids, "answer_head": last_ai_text[:180], "citation_titles_tail": ref_titles[-3:]
            })
            check(results, "composer_cleared_after_send", page.locator('[data-testid="attachment-item"]').count() == 0, {"remaining": page.locator('[data-testid="attachment-item"]').count()})

            # 受控模拟：失败后重试可恢复为成功，再移除
            sim_page = context.new_page()
            state = {"get_calls": 0, "retry_calls": 0, "deleted": 0}
            sim_meta = {
                "attachment_id": "sim000000001", "filename": "sim.txt", "category": "document", "mime_type": "text/plain",
                "size_bytes": 100, "status": "queued", "stage": "queued", "progress": 0, "text_chars": 0, "segment_count": 0,
                "excerpt": "", "warning": "", "media_info": {}, "error_code": "", "error_message": "", "retry_count": 0,
                "has_preview": False, "created_at": time.time(), "updated_at": time.time()
            }

            def handle_sim(route):
                url, method = route.request.url, route.request.method
                if url.endswith("/limits"):
                    return route.fulfill(status=200, content_type="application/json", body=httpx.get(f"{BASE}/api/attachments/limits").text)
                if method == "POST" and url.endswith("/api/attachments"):
                    return route.fulfill(status=202, content_type="application/json", body=json.dumps(sim_meta))
                if method == "POST" and url.endswith("/retry"):
                    state["retry_calls"] += 1
                    sim_meta["status"] = "queued"
                    return route.fulfill(status=202, content_type="application/json", body=json.dumps(sim_meta))
                if method == "DELETE":
                    state["deleted"] += 1
                    return route.fulfill(status=200, content_type="application/json", body=json.dumps({"attachment_id": sim_meta["attachment_id"], "removed": True}))
                # GET 单条：第 1 次失败，重试后第 2 次成功
                if method == "GET":
                    state["get_calls"] += 1
                    body = dict(sim_meta)
                    if state["retry_calls"] == 0:
                        body.update(status="failed", error_code="OCR_BUSY", error_message="模拟瞬时 OCR 故障")
                    else:
                        body.update(status="ready", progress=100, stage="done", text_chars=88, error_message="", error_code="")
                    return route.fulfill(status=200, content_type="application/json", body=json.dumps(body))
                return route.continue_()

            # 精确匹配无尾斜杠的 POST /api/attachments 及其子路径，防止模拟请求漏到真实服务器
            sim_page.route(re.compile(r"/api/attachments($|/)"), handle_sim)
            sim_page.goto(f"{BASE}/", wait_until="networkidle")
            sim_page.locator('[data-testid="chat-file-input"]').set_input_files({"name": "sim.txt", "mimeType": "text/plain", "buffer": b"hello world sim text"})
            sim_page.locator('[data-status="failed"]').wait_for(state="visible", timeout=10000)
            sim_page.locator('[data-status="failed"] button:has-text("重试")').click()
            sim_page.locator('[data-status="ready"]').wait_for(state="visible", timeout=10000)
            sim_detail = sim_page.locator('[data-testid="attachment-success-detail"]').inner_text()
            sim_page.locator('[data-testid="attachment-item"] button:has-text("移除")').click()
            sim_page.locator('[data-testid="attachment-item"]').wait_for(state="detached", timeout=5000)
            check(results, "ui_transient_failure_retry_success_remove", state["retry_calls"] == 1 and "88 字" in sim_detail and state["deleted"] == 1, state)
            sim_page.close()

            # 截图留档到 logs（不入 Git）
            page.screenshot(path="logs/composer_attachments_verified.png", full_page=False)
        finally:
            # 兜底清理本次页面上传但未释放的附件目录（只删带 AX-7731/sim 等本次特征的文件名目录由服务端记录查得）
            context.close()
            browser.close()

    overview_after = httpx.get(f"{BASE}/api/overview", timeout=30).json()["index_counts"]
    check(results, "global_index_untouched_1396", overview_before == overview_after == {"vector": 1396, "bm25": 1396}, {"before": overview_before, "after": overview_after})

    cleaned = cleanup_test_artifacts()
    leftover_ax = 0
    for meta in (Path(__file__).resolve().parents[1] / "data" / "runtime" / "attachments").glob("*/segments.json"):
        try:
            if "AX-7731" in meta.read_text(encoding="utf-8"):
                leftover_ax += 1
        except OSError:
            pass
    att_root = Path(__file__).resolve().parents[1] / "data" / "runtime" / "attachments"
    remaining_dirs = [p.name for p in att_root.iterdir() if p.is_dir()] if att_root.exists() else []
    check(results, "test_attachment_server_cleanup", leftover_ax == 0 and not remaining_dirs, {"removed_remaining": cleaned, "leftover_ax_artifacts": leftover_ax, "remaining_dirs": remaining_dirs})

    out = Path("logs/composer_attachment_verification.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    failed = [x for x in results if not x["ok"]]
    print(f"\nSUMMARY: {len(results) - len(failed)}/{len(results)} PASS -> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
