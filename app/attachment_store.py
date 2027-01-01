"""随问题提交的聊天附件存储、解析与检索衔接。

与 ``/ingest/upload``（全局知识库重建索引）严格分离：聊天附件落在
``data/runtime/attachments/<attachment_id>/``，不写入 sources.csv、uploads_manifest.json，
也不会触发向量库/BM25 全量重建。客户端只向 ``/chat`` 传 attachment_id，文本内容以服务端解析结果为准。
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import threading
import time
import uuid
import wave
import zipfile
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
import pymupdf
from fastapi import UploadFile

from app.config import get_settings
from app.errors import AppError, ParseError
from app.ingest.ocr import IMAGE_SUFFIXES, ScanPdfOcr
from app.schemas import AttachmentInfo, AttachmentLimitsResponse, Chunk, RetrievedHit

DOC_SUFFIXES = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}
AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv"}

CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    "image": {
        "label": "图片",
        "extensions": sorted(IMAGE_SUFFIXES),
        "max_bytes": 20 * 1024 * 1024,
        "max_mb": 20,
    },
    "document": {
        "label": "文档",
        "extensions": sorted(DOC_SUFFIXES),
        "max_bytes": 30 * 1024 * 1024,
        "max_mb": 30,
    },
    "audio": {
        "label": "音频",
        "extensions": sorted(AUDIO_SUFFIXES),
        "max_bytes": 50 * 1024 * 1024,
        "max_mb": 50,
    },
    "video": {
        "label": "视频",
        "extensions": sorted(VIDEO_SUFFIXES),
        "max_bytes": 100 * 1024 * 1024,
        "max_mb": 100,
    },
}

EXT_TO_CATEGORY = {
    ext: category for category, spec in CATEGORY_SPECS.items() for ext in spec["extensions"]
}
MAX_ATTACHMENTS_PER_MESSAGE = 5
MAX_FILENAME_CHARS = 120
MAX_STORED_TEXT_CHARS = 120_000
CHAT_ATTACHMENT_TOTAL_CHARS = 3_600
CHAT_MAX_SEGMENTS_PER_FILE = 6
MAX_PDF_OCR_PAGES = 8
MAX_VIDEO_SECONDS = 10 * 60
MAX_AUDIO_SECONDS = 30 * 60
MAX_ATTACHMENT_RECORDS = 200
ORPHAN_TTL_SECONDS = 24 * 3600
DEFAULT_OWNER_ID = "default"
_OWNER_ID_RE = re.compile(r"[A-Za-z0-9._@\-]{1,64}")

KB_UPLOAD_LIMITS = {
    "extensions": sorted({".pdf", ".html", ".htm"} | IMAGE_SUFFIXES),
    "max_bytes": 30 * 1024 * 1024,
    "max_mb": 30,
    "max_files_per_batch": 1,
    "endpoint": "/ingest/upload",
}

_RECORDS: dict[str, AttachmentInfo] = {}
_LOCK = threading.RLock()
_PROCESS_LOCK = threading.Lock()
_OCR: ScanPdfOcr | None = None
_WHISPER: tuple[str, Any] | None = None


class AttachmentAPIError(AppError):
    """带明确机器码与 HTTP 状态的附件接口异常。"""

    def __init__(self, status_code: int, code: str, message: str, detail: object | None = None):
        self.status_code = status_code
        self.code = code
        super().__init__(message, detail)


def attachment_root() -> Path:
    return Path(get_settings().project_root) / "data" / "runtime" / "attachments"


def _attachment_dir(attachment_id: str) -> Path:
    return attachment_root() / attachment_id


def _source_path(info: AttachmentInfo) -> Path:
    ext = Path(info.filename).suffix.lower()
    return _attachment_dir(info.attachment_id) / f"source{ext}"


def _safe_filename(raw: str) -> str:
    base = Path(raw or "upload").name
    base = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", base).strip("._") or "upload"
    if len(base) <= MAX_FILENAME_CHARS:
        return base
    suffix = Path(base).suffix[:16]
    stem = Path(base).stem[: MAX_FILENAME_CHARS - len(suffix)]
    return (stem + suffix).strip("._") or "upload"


def _now() -> float:
    return time.time()


_ATTACHMENT_ID_RE = re.compile(r"[0-9a-f]{12}(?:[0-9a-f]{20})?")


def normalize_owner(owner_id: str | None) -> str:
    """归属标识校验；未传时沿用 default，兼容既有单用户客户端与测试。"""
    if owner_id is None or not str(owner_id).strip():
        return DEFAULT_OWNER_ID
    owner = str(owner_id).strip()
    if not _OWNER_ID_RE.fullmatch(owner):
        raise AttachmentAPIError(403, "INVALID_OWNER", "附件归属标识格式非法")
    return owner


def _remove_folder(folder: Path) -> bool:
    """仅删除单个 hex 附件目录内的普通文件后 rmdir，不递归遍历或跟随符号链接。

    meta.json 最后删除：若前面文件因占用失败，目录仍保留完整元数据，用户可重试移除而不丢状态。
    返回目录是否已完全移除。
    """
    try:
        root = attachment_root().resolve()
        target = Path(folder).resolve()
        if target.parent != root or not _ATTACHMENT_ID_RE.fullmatch(target.name):
            return False
        if not target.exists():
            return True
        if not target.is_dir():
            return False
        entries = sorted(target.iterdir(), key=lambda p: (p.name == "meta.json", p.name))
        all_files_removed = True
        for entry in entries:
            try:
                if entry.is_file() or entry.is_symlink():
                    entry.unlink(missing_ok=True)
            except OSError:
                all_files_removed = False
        if all_files_removed:
            try:
                target.rmdir()
            except OSError:
                pass
        return not target.exists()
    except OSError:
        return False


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _save_meta_locked(info: AttachmentInfo) -> None:
    info.updated_at = _now()
    _write_json_atomic(_attachment_dir(info.attachment_id) / "meta.json", info.model_dump())
    _prune_records_locked()


def _prune_records_locked() -> None:
    """限制内存与磁盘历史，只淘汰最老的终态记录，绝不动排队/处理中的任务。"""
    if len(_RECORDS) <= MAX_ATTACHMENT_RECORDS:
        return
    terminal = sorted(
        (x for x in _RECORDS.values() if x.status in ("ready", "failed")),
        key=lambda x: x.created_at,
    )
    overflow = len(_RECORDS) - MAX_ATTACHMENT_RECORDS
    for old in terminal:
        if overflow <= 0:
            break
        if _remove_folder(_attachment_dir(old.attachment_id)):
            _RECORDS.pop(old.attachment_id, None)
            overflow -= 1
        else:
            break


def _read_disk_info(folder: Path) -> AttachmentInfo | None:
    meta = folder / "meta.json"
    if not meta.is_file():
        return None
    try:
        return AttachmentInfo.model_validate(json.loads(meta.read_text(encoding="utf-8")))
    except Exception:
        return None


def _restore_records_from_disk_locked() -> None:
    """启动时或清理前扫描磁盘 meta.json 恢复记录，不删除任何文件。"""
    root = attachment_root()
    if not root.exists():
        return
    for child in root.iterdir():
        if not (child.is_dir() and _ATTACHMENT_ID_RE.fullmatch(child.name)):
            continue
        if child.name in _RECORDS:
            continue
        info = _read_disk_info(child)
        if info is None:
            continue
        if info.status in ("queued", "processing"):
            info.status = "failed"
            info.stage = "failed"
            info.error_code = "ATTACHMENT_INTERRUPTED"
            info.error_message = "服务重启导致附件处理中断，请点击重试"
            _write_json_atomic(child / "meta.json", info.model_dump())
        _RECORDS[child.name] = info


def _cleanup_orphans_locked() -> None:
    """仅清理无元数据的真孤儿或磁盘 meta.json 中超 TTL 的终态附件。

    重启后必须以磁盘 meta.json 为准，严禁仅凭内存 _RECORDS 缺失判定孤儿。
    """
    root = attachment_root()
    if not root.exists():
        return
    _restore_records_from_disk_locked()
    cutoff = _now() - ORPHAN_TTL_SECONDS
    for child in root.iterdir():
        if not (child.is_dir() and _ATTACHMENT_ID_RE.fullmatch(child.name)):
            continue
        try:
            disk_info = _read_disk_info(child)
            if disk_info is None:
                if child.stat().st_mtime < cutoff and _remove_folder(child):
                    _RECORDS.pop(child.name, None)
                continue
            info = _RECORDS.get(child.name) or disk_info
            if info.status in ("queued", "processing"):
                continue
            if info.status in ("ready", "failed") and disk_info.created_at < cutoff:
                if _remove_folder(child):
                    _RECORDS.pop(child.name, None)
        except OSError:
            continue


def category_for_filename(filename: str) -> tuple[str, str]:
    ext = Path(filename).suffix.lower()
    category = EXT_TO_CATEGORY.get(ext)
    if not category:
        supported = sorted(EXT_TO_CATEGORY)
        raise AttachmentAPIError(
            422,
            "ATTACHMENT_TYPE_UNSUPPORTED",
            f"不支持的附件格式 {ext or '（无扩展名）'}；支持：图片 {CATEGORY_SPECS['image']['extensions']}、"
            f"文档 {CATEGORY_SPECS['document']['extensions']}、音频 {CATEGORY_SPECS['audio']['extensions']}、"
            f"视频 {CATEGORY_SPECS['video']['extensions']}",
            {"supported_extensions": supported},
        )
    return category, ext


def _decode_text(raw: bytes, filename: str) -> str:
    for enc in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise AttachmentAPIError(422, "ATTACHMENT_ENCODING_UNSUPPORTED", f"文档 {filename} 编码无法识别，请使用 UTF-8 编码文本")


def validate_file_content(path: Path, category: str, ext: str) -> None:
    """同步内容与容器头校验：拦截空文件、改后缀伪装与损坏图片/PDF/压缩包。"""
    head = path.read_bytes()[:4096]
    if not head:
        raise AttachmentAPIError(422, "ATTACHMENT_EMPTY", "上传文件为空")
    try:
        if category == "image":
            from PIL import Image

            with Image.open(path) as im:
                im.verify()
            return
        if ext == ".pdf":
            if not head.startswith(b"%PDF-"):
                raise ValueError("缺少 %PDF- 文件头")
            with pymupdf.open(path) as pdf:
                if pdf.page_count <= 0:
                    raise ValueError("PDF 页数为 0")
            return
        if ext == ".docx":
            if not zipfile.is_zipfile(path):
                raise ValueError("不是有效的 DOCX 压缩包")
            with zipfile.ZipFile(path) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise ValueError("DOCX 缺少 word/document.xml")
            return
        if ext in {".txt", ".md"}:
            text = _decode_text(path.read_bytes(), path.name)
            if "\x00" in text[:10000] or not text.strip():
                raise ValueError("文本为空或包含二进制 NUL 字符")
            return
        if ext in {".html", ".htm"}:
            raw = path.read_bytes()
            html = None
            for enc in ("utf-8", "gb18030"):
                try:
                    html = raw.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            text = BeautifulSoup(html or raw.decode("utf-8", errors="ignore"), "lxml").get_text(" ", strip=True)
            if not text:
                raise ValueError("HTML 正文为空")
            return
        if category == "audio":
            ok = False
            if ext == ".wav":
                ok = head[:4] == b"RIFF" and head[8:12] == b"WAVE"
            elif ext == ".flac":
                ok = head.startswith(b"fLaC")
            elif ext == ".ogg":
                ok = head.startswith(b"OggS")
            elif ext == ".mp3":
                ok = head.startswith(b"ID3") or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)
            elif ext == ".m4a":
                ok = head[4:8] == b"ftyp"
            if not ok:
                raise ValueError(f"文件头与 {ext} 音频格式不符")
            return
        if category == "video":
            ok = head[4:8] == b"ftyp" if ext in {".mp4", ".mov"} else head[:4] == b"\x1a\x45\xdf\xa3"
            if not ok:
                raise ValueError(f"文件头与 {ext} 视频格式不符")
            return
    except AttachmentAPIError:
        raise
    except Exception as e:
        raise AttachmentAPIError(
            422, "ATTACHMENT_CORRUPT", f"附件内容校验失败：{str(e)[:160]}"
        ) from e


async def create_from_upload(file: UploadFile, owner_id: str | None = None) -> AttachmentInfo:
    """流式写入并同步校验格式/大小/容器；解析在后台任务完成。"""
    raw_name = file.filename or "upload"
    category, ext = category_for_filename(raw_name)
    max_bytes = int(CATEGORY_SPECS[category]["max_bytes"])
    root = attachment_root()
    root.mkdir(parents=True, exist_ok=True)

    with _LOCK:
        _cleanup_orphans_locked()

    owner = normalize_owner(owner_id)
    attachment_id = uuid.uuid4().hex
    folder = root / attachment_id
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / f"source{ext}"
    size = 0
    try:
        with target.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise AttachmentAPIError(
                        413,
                        "ATTACHMENT_TOO_LARGE",
                        f"{CATEGORY_SPECS[category]['label']}附件超过 {CATEGORY_SPECS[category]['max_mb']}MB 限制",
                        {"max_bytes": max_bytes, "limit_category": category},
                    )
                out.write(chunk)
        if size == 0:
            raise AttachmentAPIError(422, "ATTACHMENT_EMPTY", "上传文件为空")
        validate_file_content(target, category, ext)
        filename = _safe_filename(raw_name)
        mime = file.content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"
        now = _now()
        info = AttachmentInfo(
            attachment_id=attachment_id,
            owner_id=owner,
            filename=filename,
            category=category,  # type: ignore[arg-type]
            mime_type=mime,
            size_bytes=size,
            status="queued",
            stage="queued",
            progress=0,
            created_at=now,
            updated_at=now,
        )
        with _LOCK:
            _RECORDS[attachment_id] = info
            _save_meta_locked(info)
        return info
    except Exception:
        _remove_folder(folder)
        raise


def _load_info(attachment_id: str, owner_id: str | None = None) -> AttachmentInfo | None:
    if not _ATTACHMENT_ID_RE.fullmatch(attachment_id or ""):
        return None
    expected_owner = normalize_owner(owner_id)
    with _LOCK:
        if attachment_id in _RECORDS:
            info = _RECORDS[attachment_id]
        else:
            info = _read_disk_info(_attachment_dir(attachment_id))
            if info is None:
                return None
        # 归属不匹配一律视作不存在，避免泄露其他用户的附件元数据
        if (info.owner_id or DEFAULT_OWNER_ID) != expected_owner:
            return None
        if attachment_id not in _RECORDS and info.status in ("queued", "processing"):
            info.status = "failed"
            info.stage = "failed"
            info.error_code = "ATTACHMENT_INTERRUPTED"
            info.error_message = "服务重启导致附件处理中断，请点击重试"
            _save_meta_locked(info)
        _RECORDS[attachment_id] = info
        return info


def get_attachment(attachment_id: str, owner_id: str | None = None) -> AttachmentInfo:
    info = _load_info(attachment_id, owner_id)
    if info is None:
        raise AttachmentAPIError(404, "ATTACHMENT_NOT_FOUND", f"附件不存在或已移除：{attachment_id}")
    return info


def _get_ocr() -> ScanPdfOcr:
    global _OCR
    if _OCR is None:
        _OCR = ScanPdfOcr()
    return _OCR


def _ocr_rgb(img_rgb) -> tuple[str, float]:
    ocr = _get_ocr()
    raw = ocr._ocr_ndarray(img_rgb)
    raw = [r for r in raw if r[2] >= ocr.min_conf and r[1]]
    lines = ocr._cluster_lines(raw)
    text = "\n".join(t for t, _ in lines).strip()
    conf = sum(c for _, c in lines) / len(lines) if lines else 0.0
    return text, round(conf, 4)


def _split_text_segments(text: str, page: int = 1, label: str = "", max_chars: int = 1800) -> list[dict[str, Any]]:
    text = text.strip()
    if not text:
        return []
    pieces: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if buf and buf_len + len(line) + 1 > max_chars:
            pieces.append("\n".join(buf))
            buf, buf_len = [], 0
        while len(line) > max_chars:
            if buf:
                pieces.append("\n".join(buf))
                buf, buf_len = [], 0
            pieces.append(line[:max_chars])
            line = line[max_chars:]
        if line:
            buf.append(line)
            buf_len += len(line) + 1
    if buf:
        pieces.append("\n".join(buf))
    return [{"page": page, "label": label, "text": p} for p in pieces]


def _truncate_segments(segments: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    kept: list[dict[str, Any]] = []
    total = 0
    truncated = False
    for seg in segments:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        if total >= MAX_STORED_TEXT_CHARS:
            truncated = True
            break
        room = MAX_STORED_TEXT_CHARS - total
        if len(text) > room:
            seg = {**seg, "text": text[:room]}
            truncated = True
        kept.append(seg)
        total += len(seg["text"])
    return kept, truncated


def _extract_pdf(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    pages_text: list[tuple[int, str]] = []
    total_chars = 0
    with pymupdf.open(path) as pdf:
        page_count = pdf.page_count
        if page_count > 200:
            raise AttachmentAPIError(422, "ATTACHMENT_PAGE_LIMIT", "PDF 超过单次附件解析 200 页限制")
        for i, page in enumerate(pdf, start=1):
            txt = page.get_text("text").strip()
            pages_text.append((i, txt))
            total_chars += len(txt)
    warning = ""
    if total_chars < 50:
        import numpy as np

        segments: list[dict[str, Any]] = []
        try:
            with pymupdf.open(path) as pdf:
                for pno in range(1, min(page_count, MAX_PDF_OCR_PAGES) + 1):
                    pix = pdf[pno - 1].get_pixmap(dpi=180, colorspace=pymupdf.csRGB, alpha=False)
                    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
                    txt, _ = _ocr_rgb(arr)
                    segments.extend(_split_text_segments(txt, pno, f"第 {pno} 页 OCR"))
        except Exception as e:
            raise ParseError(f"扫描 PDF OCR 识别失败：{e}") from e
        if not segments:
            raise ParseError("扫描 PDF 未识别到可用文字")
        if page_count > MAX_PDF_OCR_PAGES:
            warning = f"扫描 PDF 共 {page_count} 页，单次附件仅对前 {MAX_PDF_OCR_PAGES} 页执行 OCR"
        segments, trunc = _truncate_segments(segments)
        if trunc:
            warning = (warning + "；" if warning else "") + "文本超出 12 万字符保存上限，已截断"
        return segments, {"pages": page_count, "extraction": "ocr", "ocr_pages": min(page_count, MAX_PDF_OCR_PAGES)}, warning

    segments = []
    for pno, txt in pages_text:
        segments.extend(_split_text_segments(txt, pno, f"第 {pno} 页"))
    segments, trunc = _truncate_segments(segments)
    if trunc:
        warning = "文本超出 12 万字符保存上限，已截断"
    return segments, {"pages": page_count, "extraction": "text"}, warning


def _extract_image(path: Path, folder: Path) -> tuple[list[dict[str, Any]], dict[str, Any], str, bool]:
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        rgb_img = ImageOps.exif_transpose(im).convert("RGB")
        width, height = rgb_img.size
        thumb = rgb_img.copy()
        thumb.thumbnail((900, 900))
        thumb.save(folder / "preview.png", format="PNG")
        arr = np.ascontiguousarray(np.asarray(rgb_img))
    text, conf = _ocr_rgb(arr)
    segments = _split_text_segments(text, 1, "图片 OCR")
    warning = "" if segments else "图片已上传，但未识别到清晰文字；后续问答只能使用图片元数据，不会虚构画面内容"
    return segments, {"width": width, "height": height, "ocr_avg_confidence": conf}, warning, True


def _extract_document(path: Path, ext: str) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    meta: dict[str, Any] = {}
    if ext == ".pdf":
        return _extract_pdf(path)
    if ext == ".docx":
        import docx

        doc = docx.Document(str(path))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for ti, table in enumerate(doc.tables, start=1):
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    parts.append(f"表{ti}：" + " | ".join(cells))
        meta = {"paragraphs": len(doc.paragraphs), "tables": len(doc.tables)}
        text = "\n".join(parts)
    elif ext in {".txt", ".md"}:
        text = _decode_text(path.read_bytes(), path.name)
        meta = {"encoding": "utf-8/gb18030"}
    else:
        raw = path.read_bytes()
        soup = None
        for enc in ("utf-8", "gb18030"):
            try:
                soup = BeautifulSoup(raw.decode(enc), "lxml")
                break
            except UnicodeDecodeError:
                continue
        soup = soup or BeautifulSoup(raw.decode("utf-8", errors="ignore"), "lxml")
        for tag in soup(["script", "style", "noscript", "nav", "footer"]):
            tag.decompose()
        text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
        meta = {"title": (soup.title.string.strip() if soup.title and soup.title.string else "")}
    segments = _split_text_segments(text)
    segments, trunc = _truncate_segments(segments)
    if not segments:
        raise ParseError("文档未提取到有效正文")
    warning = "文本超出 12 万字符保存上限，已截断" if trunc else ""
    return segments, meta, warning


def _transcribe_audio(path: Path) -> tuple[str, dict[str, Any]] | None:
    model_name = os.environ.get("ATTACHMENT_WHISPER_MODEL", "").strip()
    if not model_name:
        return None
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise ParseError("已配置 ATTACHMENT_WHISPER_MODEL，但未安装 faster-whisper（pip install faster-whisper）") from e

    global _WHISPER
    device = os.environ.get("ATTACHMENT_WHISPER_DEVICE", "cpu").strip() or "cpu"
    key = f"{model_name}@{device}"
    if _WHISPER is None or _WHISPER[0] != key:
        compute_type = "float16" if device.startswith("cuda") else "int8"
        _WHISPER = (key, WhisperModel(model_name, device=device, compute_type=compute_type))
    model = _WHISPER[1]
    raw_segments, info = model.transcribe(str(path), vad_filter=True)
    text = "\n".join(s.text.strip() for s in raw_segments if s.text.strip()).strip()
    return text, {
        "transcription": "faster-whisper",
        "model": model_name,
        "language": getattr(info, "language", ""),
        "duration_seconds": round(float(getattr(info, "duration", 0.0) or 0.0), 2),
    }


def _extract_audio(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    meta: dict[str, Any] = {}
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                rate = wf.getframerate()
                frames = wf.getnframes()
                duration = frames / float(rate) if rate else 0.0
                meta.update(
                    {
                        "duration_seconds": round(duration, 2),
                        "sample_rate": rate,
                        "channels": wf.getnchannels(),
                    }
                )
                if duration > MAX_AUDIO_SECONDS:
                    raise AttachmentAPIError(422, "ATTACHMENT_DURATION_LIMIT", "音频超过 30 分钟时长限制")
        except AttachmentAPIError:
            raise
        except Exception:
            meta["container_note"] = "非标准 PCM WAV，未能读取时长"

    transcribed = _transcribe_audio(path)
    if transcribed is not None:
        text, info = transcribed
        meta.update(info)
        segments = _split_text_segments(text)
        if not segments:
            return [], meta, "语音转写完成但未识别到有效语音文本"
        segments, trunc = _truncate_segments(segments)
        warning = "语音转写文本超长已截断" if trunc else ""
        return segments, meta, warning

    warning = (
        "音频已接收并保存，但当前服务未配置语音转写（ATTACHMENT_WHISPER_MODEL + faster-whisper）；"
        "后续问答仅传递音频文件元数据，不会伪造转写内容"
    )
    return [], meta, warning


def _extract_video(path: Path, folder: Path) -> tuple[list[dict[str, Any]], dict[str, Any], str, bool]:
    """事件驱动视频抽帧（场景切分 + 运动触发加密 + pHash 去重），替代固定均匀 4 帧。"""
    import cv2
    from app.vision.video_events import extract_video_events

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise AttachmentAPIError(422, "ATTACHMENT_VIDEO_DECODE", "视频无法解码或文件已损坏")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
        if duration > MAX_VIDEO_SECONDS:
            raise AttachmentAPIError(422, "ATTACHMENT_DURATION_LIMIT", "视频超过 10 分钟时长限制")
    finally:
        cap.release()

    try:
        analysis = extract_video_events(path, ocr_fn=lambda rgb: _ocr_rgb(rgb)[0], decode_fps=4.0, max_samples=30)
    except ValueError as exc:
        raise AttachmentAPIError(422, "ATTACHMENT_VIDEO_DECODE", str(exc)) from exc

    preview_at = analysis.events[0].best_frame_s if analysis.events else 0.0
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, preview_at * 1000)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if ok and frame is not None:
            (folder / "preview.jpg").write_bytes(
                cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])[1].tobytes()
            )
    finally:
        cap.release()

    segments: list[dict[str, Any]] = []
    ocr_chars = 0
    for ev in analysis.events:
        txt = (ev.ocr_text or "").strip()
        ocr_chars += len(txt)
        if txt:
            for part in _split_text_segments(txt, 1, f"视频 {ev.start_s:.1f}-{ev.end_s:.1f} 秒事件")[:1]:
                part["text"] = f"视频约 {ev.start_s:.1f}-{ev.end_s:.1f} 秒处画面文字：{part['text']}"
                segments.append(part)
    segments, trunc = _truncate_segments(segments)
    meta = {
        "duration_seconds": round(analysis.duration_s, 2),
        "fps": round(analysis.fps, 2),
        "frame_count": frame_count,
        "sampled_frames": len(analysis.sampled_timestamps),
        "scene_count": analysis.scene_count,
        "dense_windows": analysis.dense_windows,
        "dedup_dropped": analysis.dedup_dropped,
        "video_events": [e.model_dump() for e in analysis.events],
        "ocr_text_chars": ocr_chars,
        "extraction": "event_driven_ocr",
    }
    warning = analysis.warning
    if not segments:
        warning = (
            f"视频已事件驱动采样 {len(analysis.sampled_timestamps)} 帧（场景切换 {analysis.scene_count} 次、"
            f"加密窗口 {len(analysis.dense_windows)} 个），但未识别到画面文字；"
            "当前文本模型不直接接收视频像素，不会虚构画面内容"
        )
    elif trunc:
        warning = "视频关键帧文字超长已截断"
    return segments, meta, warning, True


def process_attachment(attachment_id: str) -> None:
    """后台解析入口（串行执行，避免多路 OCR/解码争抢内存）。"""
    with _PROCESS_LOCK:
        with _LOCK:
            info = _RECORDS.get(attachment_id)
            if info is None:
                return
            info.status = "processing"
            info.stage = "extract"
            info.progress = 10
            info.error_code = ""
            info.error_message = ""
            _save_meta_locked(info)
            path = _source_path(info)
            category, filename, ext = info.category, info.filename, Path(info.filename).suffix.lower()
            folder = _attachment_dir(attachment_id)

        try:
            has_preview = False
            if category == "image":
                segments, media_info, warning, has_preview = _extract_image(path, folder)
            elif category == "document":
                segments, media_info, warning = _extract_document(path, ext)
            elif category == "audio":
                segments, media_info, warning = _extract_audio(path)
            else:
                segments, media_info, warning, has_preview = _extract_video(path, folder)
        except Exception as e:
            with _LOCK:
                info = _RECORDS.get(attachment_id)
                if info is None:
                    return
                info.status = "failed"
                info.stage = "failed"
                info.progress = 100
                info.error_code = getattr(e, "code", None) or "ATTACHMENT_EXTRACT_FAILED"
                detail = getattr(e, "message", None) or str(e)
                info.error_message = f"{type(e).__name__}: {detail}"[:300]
                _save_meta_locked(info)
            return

        with _LOCK:
            info = _RECORDS.get(attachment_id)
            # 用户在处理中点击移除：不重建目录、不覆盖已删除状态
            if info is None or not folder.is_dir():
                return
            _write_json_atomic(folder / "segments.json", segments)
            full_text = "\n".join(s["text"] for s in segments)
            info.status = "ready"
            info.stage = "done"
            info.progress = 100
            info.text_chars = len(full_text)
            info.segment_count = len(segments)
            info.excerpt = full_text[:180]
            info.warning = warning
            info.media_info = media_info
            info.has_preview = has_preview
            info.error_code = ""
            info.error_message = ""
            _save_meta_locked(info)


def retry_attachment(attachment_id: str, owner_id: str | None = None) -> AttachmentInfo:
    with _LOCK:
        info = get_attachment(attachment_id, owner_id)
        if info.status != "failed":
            raise AttachmentAPIError(
                409, "ATTACHMENT_RETRY_CONFLICT", f"仅失败附件可重试，当前状态为 {info.status}"
            )
        if not _source_path(info).is_file():
            raise AttachmentAPIError(410, "ATTACHMENT_SOURCE_MISSING", "附件原文件已不存在，请移除后重新选择文件")
        info.status = "queued"
        info.stage = "queued"
        info.progress = 0
        info.retry_count += 1
        info.error_code = ""
        info.error_message = ""
        info.warning = ""
        _save_meta_locked(info)
        return info


def remove_attachment(attachment_id: str, owner_id: str | None = None) -> None:
    with _LOCK:
        info = _load_info(attachment_id, owner_id)
        if info is None:
            raise AttachmentAPIError(404, "ATTACHMENT_NOT_FOUND", f"附件不存在或已移除：{attachment_id}")
        folder = _attachment_dir(attachment_id)
        if not _remove_folder(folder):
            raise AttachmentAPIError(
                409, "ATTACHMENT_DELETE_BUSY", f"附件「{info.filename}」文件仍被占用，请稍后重试移除"
            )
        _RECORDS.pop(attachment_id, None)


def preview_file(attachment_id: str, owner_id: str | None = None) -> Path:
    info = get_attachment(attachment_id, owner_id)
    folder = _attachment_dir(info.attachment_id)
    png = folder / "preview.png"
    jpg = folder / "preview.jpg"
    if png.is_file():
        return png
    if jpg.is_file():
        return jpg
    raise AttachmentAPIError(404, "ATTACHMENT_PREVIEW_NOT_FOUND", "该附件没有可用预览图")


def _metadata_only_segment(info: AttachmentInfo) -> dict[str, Any]:
    dur = info.media_info.get("duration_seconds")
    parts = [
        "【附件元数据，非内容转写】",
        f"文件名：{info.filename}，类别：{CATEGORY_SPECS[info.category]['label']}，大小：{info.size_bytes} 字节。",
    ]
    if dur:
        parts.append(f"时长约 {dur} 秒。")
    parts.append(info.warning or "当前未提取到该附件的正文文本，不得根据文件名编造其内容。")
    return {"page": 1, "label": "附件元数据（未转写）", "text": "".join(parts)}


def _rank_segments(segments: list[dict[str, Any]], query: str) -> list[int]:
    """按问题对附件片段做轻量 BM25 排序，返回得分降序下标；失败时退回原顺序。"""
    q = (query or "").strip()
    if not q or not segments:
        return list(range(len(segments)))
    try:
        from rank_bm25 import BM25Okapi

        from app.retrieval.bm25_index import BM25Index

        tokenizer = BM25Index()
        tokens = [tokenizer.tokenize(f"{s.get('label', '')} {s.get('text', '')}") for s in segments]
        bm25 = BM25Okapi(tokens)
        scores = bm25.get_scores(tokenizer.tokenize(q))
        return sorted(range(len(segments)), key=lambda i: (-float(scores[i]), i))
    except Exception:
        return list(range(len(segments)))


def build_chat_hits(
    attachment_ids: list[str], query: str = "", owner_id: str | None = None
) -> tuple[list[RetrievedHit], list[AttachmentInfo]]:
    """按问题从已就绪附件召回片段，转成带页码/覆盖说明的 RetrievedHit。

    query 非空时用附件级 BM25 检索，避免顺序前 N 段截断导致后段事实静默丢失；
    query 为空时保持顺序取段，兼容既有单轮调用契约。附件片段绝不写入全局索引。
    """
    if len(attachment_ids) > MAX_ATTACHMENTS_PER_MESSAGE:
        raise AttachmentAPIError(
            422, "ATTACHMENT_COUNT_LIMIT", f"单次问答最多携带 {MAX_ATTACHMENTS_PER_MESSAGE} 个附件"
        )
    infos: list[AttachmentInfo] = []
    per_budget = max(500, CHAT_ATTACHMENT_TOTAL_CHARS // max(1, len(attachment_ids)))
    hits: list[RetrievedHit] = []
    import json

    for aid in attachment_ids:
        info = _load_info(aid, owner_id)
        if info is None:
            raise AttachmentAPIError(404, "ATTACHMENT_NOT_FOUND", f"附件不存在或已被移除：{aid}")
        if info.status == "failed":
            raise AttachmentAPIError(
                422, "ATTACHMENT_FAILED", f"附件「{info.filename}」解析失败：{info.error_message or '请重试或移除'}"
            )
        if info.status != "ready":
            raise AttachmentAPIError(
                409, "ATTACHMENT_NOT_READY", f"附件「{info.filename}」仍在处理中（{info.progress}%），请完成或移除后再发送"
            )
        infos.append(info)
        seg_file = _attachment_dir(aid) / "segments.json"
        try:
            segments = json.loads(seg_file.read_text(encoding="utf-8")) if seg_file.is_file() else []
        except Exception:
            segments = []
        if not segments:
            segments = [_metadata_only_segment(info)]

        budget = per_budget
        chosen: list[dict[str, Any]] = []
        for idx in _rank_segments(segments, query):
            if budget <= 0 or len(chosen) >= CHAT_MAX_SEGMENTS_PER_FILE:
                break
            seg = segments[idx]
            text = str(seg.get("text") or "")[:budget].strip()
            if not text:
                continue
            chosen.append({**seg, "text": text})
            budget -= len(text)

        all_pages = sorted({int(s.get("page") or 1) for s in segments})
        hit_pages = sorted({int(s.get("page") or 1) for s in chosen})
        pages_desc = "、".join(str(p) for p in hit_pages)
        coverage = (
            f"附件共 {len(all_pages)} 页/{len(segments)} 段，本轮按问题命中第 {pages_desc} 页"
            f"（纳入 {len(chosen)} 段）"
        )
        if len(chosen) < len(segments) or budget < per_budget:
            coverage += "；其余页码/段落本轮未纳入上下文，如需核查请指定页码或缩小范围"

        for seg in chosen:
            is_ocr = info.category == "image" or "OCR" in str(seg.get("label", ""))
            chunk = Chunk(
                chunk_id=f"attachment:{aid}:{len(hits)}",
                doc_id=f"attachment__{aid}",
                title=f"[附件] {info.filename}",
                title_path=[seg.get("label") or "附件正文", coverage],
                page=int(seg.get("page") or 1),
                type="scan" if is_ocr else "text",
                content=seg["text"],
                source_url="",
                kind="ocr" if is_ocr else "text",
            )
            hits.append(RetrievedHit(chunk=chunk, score=1.0, rerank_score=None, rank=len(hits) + 1))
    return hits, infos


def get_limits() -> AttachmentLimitsResponse:
    accept = ",".join(sorted(EXT_TO_CATEGORY))
    whisper_ready = bool(os.environ.get("ATTACHMENT_WHISPER_MODEL", "").strip())
    return AttachmentLimitsResponse(
        max_files_per_message=MAX_ATTACHMENTS_PER_MESSAGE,
        max_filename_chars=MAX_FILENAME_CHARS,
        categories={
            k: {**v, "extensions": list(v["extensions"])} for k, v in CATEGORY_SPECS.items()
        },
        accept=accept,
        kb_upload=dict(KB_UPLOAD_LIMITS),
        notes=[
            "聊天附件不进入全局知识库；上传并解析完成后，通过 /chat 的 attachment_ids 传入本轮问答。",
            "图片执行 OCR；PDF/DOCX/TXT/MD/HTML 提取正文；视频抽取最多 4 个关键帧做 OCR。",
            "音频默认保存文件并传递元数据；配置 ATTACHMENT_WHISPER_MODEL（需 faster-whisper）后才传递语音转写文本。",
            f"单次问答最多 {MAX_ATTACHMENTS_PER_MESSAGE} 个附件，注入模型的附件正文总预算 {CHAT_ATTACHMENT_TOTAL_CHARS} 字符。",
            f"知识库入库上传独立于附件：仅 PDF/HTML/图片、单文件 ≤30MB，需全量重建索引；当前本地语音转写{'已配置' if whisper_ready else '未配置'}。",
        ],
    )
