"""POST /ingest 后台入库 + GET /ingest/{job_id} 进度查询 + POST /ingest/upload 上传入库。

多模态文档输入契约：
- PDF：text（文本 PDF）/ scan（扫描件，走 OCR）；
- HTML：table（表格 + 正文）/ web（网页正文）；
- 图片：png / jpg / jpeg / webp / bmp / tif / tiff → 按 scan 走图片 OCR。
显式传入 doc_type 时会校验与文件格式兼容，避免“HTML 当文本 PDF 解析”这类错配。
"""
from __future__ import annotations

import re
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile

from app.config import get_settings
from app.errors import ParseError
from app.ingest.base import doc_id_from_file, load_manifest, record_uploads_manifest
from app.ingest.ocr import IMAGE_SUFFIXES
from app.ingest.pipeline import IngestPipeline
from app.retrieval.bm25_index import BM25Index
from app.retrieval.vector_store import VectorStore
from app.schemas import DocumentMeta, IngestJob, IngestRequest

router = APIRouter(prefix="/ingest", tags=["ingest"])

JOBS: dict[str, IngestJob] = {}
ALLOWED_SUFFIXES = {".pdf", ".html", ".htm"} | IMAGE_SUFFIXES
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_FILENAME_CHARS = 120
MAX_JOB_HISTORY = 200
# 后台入库与索引重建串行执行，避免并发写坏 Chroma / BM25 文件
INGEST_LOCK = threading.Lock()

_DOC_TYPES_BY_SUFFIX: dict[str, set[str]] = {
    ".pdf": {"text", "scan"},
    ".html": {"table", "web"},
    ".htm": {"table", "web"},
    **{suffix: {"scan"} for suffix in IMAGE_SUFFIXES},
}


def _set_stage(job: IngestJob, stage: str, message: str = "") -> None:
    job.stage = stage
    if message:
        job.message = message


def _record_job(job: IngestJob) -> None:
    """登记入库任务并限制历史容量，只淘汰已终态的旧任务，不影响运行中任务。"""
    JOBS[job.job_id] = job
    if len(JOBS) <= MAX_JOB_HISTORY:
        return
    overflow = len(JOBS) - MAX_JOB_HISTORY
    for jid in list(JOBS):
        if overflow <= 0:
            break
        old = JOBS[jid]
        if old.status in ("done", "failed"):
            del JOBS[jid]
            overflow -= 1


def _rebuild_indexes(chunks, job: IngestJob) -> None:
    _set_stage(job, "vector_index", f"正在重建向量索引（{len(chunks)} 块）…")
    try:
        VectorStore().rebuild(chunks)
    except Exception as e:  # 索引失败要显式失败，避免 /chat 读到旧库却报 done
        job.errors.append(f"向量索引重建失败：{type(e).__name__}: {e}")
        job.status = "failed"
        return
    _set_stage(job, "bm25_index", "正在重建关键词索引…")
    try:
        BM25Index().build(chunks)
    except Exception as e:
        job.errors.append(f"关键词索引重建失败：{type(e).__name__}: {e}")
        job.status = "failed"
        return
    try:
        v_count = VectorStore().count()
        b_count = BM25Index().count()
        if v_count != len(chunks) or b_count != len(chunks):
            job.errors.append(
                f"索引块数不一致：期望 {len(chunks)}，向量 {v_count}，BM25 {b_count}"
            )
            job.status = "failed"
    except Exception as e:
        job.errors.append(f"索引一致性校验失败：{type(e).__name__}: {e}")
        job.status = "failed"


def _run_job(
    job_id: str,
    doc_ids: list[str] | None,
    force: bool,
    extra_docs: list[DocumentMeta] | None,
) -> None:
    job = JOBS[job_id]
    job.status = "running"
    _set_stage(job, "queued", "等待其他入库任务完成…")
    with INGEST_LOCK:
        try:
            manifest = load_manifest()
            merged = {m.doc_id: m for m in manifest}
            for d in extra_docs or []:  # 同 doc_id 重传时以本次上传的标题/元数据为准
                merged[d.doc_id] = d
            docs = list(merged.values())
            if doc_ids:
                doc_ids_set = set(doc_ids)
                docs = [d for d in docs if d.doc_id in doc_ids_set]
            job.total = len(docs)
            if not docs:
                job.status = "failed"
                job.errors.append("未匹配到任何文档")
                _set_stage(job, "failed", "未匹配到任何文档")
                return
            _set_stage(job, "parse", f"正在解析、清洗与切分 {len(docs)} 篇文档…")

            def _on_progress(done: int, total: int, doc_id: str) -> None:
                job.processed = done
                job.total = total
                job.message = f"已处理 {done}/{total}：{doc_id}"

            pipeline = IngestPipeline(
                doc_ids=doc_ids, force=force, extra_docs=extra_docs, progress_cb=_on_progress
            )
            chunks, report = pipeline.run()
            job.chunk_count = len(chunks)
            job.errors = list(report["errors"])
            if not chunks:
                job.status = "failed"
                job.errors.append("没有任何可用知识块，未重建索引")
                _set_stage(job, "failed", "入库失败：未生成知识块")
                return
            _rebuild_indexes(chunks, job)
            if job.status != "failed":
                try:
                    record_uploads_manifest(extra_docs or [])
                except Exception as e:
                    job.errors.append(f"上传文档清单登记失败：{type(e).__name__}: {e}")
                job.status = "done"
                _set_stage(job, "done", f"入库完成，共 {len(chunks)} 个知识块")
        except Exception as e:
            job.status = "failed"
            job.errors.append(f"{type(e).__name__}: {e}")
            _set_stage(job, "failed", "入库任务异常终止")


@router.post("", response_model=IngestJob)
def ingest(req: IngestRequest, background_tasks: BackgroundTasks) -> IngestJob:
    extra: list[DocumentMeta] | None = None
    doc_ids = list(req.doc_ids or [])
    if req.path:
        raw_dir = get_settings().raw_dir.resolve()
        target = (raw_dir / req.path).resolve()
        if raw_dir not in target.parents and target != raw_dir:
            raise HTTPException(status_code=400, detail="path 必须位于 data/raw 目录内")
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"文件不存在：{req.path}")
        rel = target.relative_to(raw_dir).as_posix()
        matched = [d for d in load_manifest() if Path(d.file).as_posix() == rel]
        if not matched:
            raise HTTPException(
                status_code=422,
                detail=f"{req.path} 未在 data/raw/sources.csv 登记，请使用 /ingest/upload 或先登记清单",
            )
        doc_ids = list({*doc_ids, *(d.doc_id for d in matched)})
    job = IngestJob(job_id=uuid.uuid4().hex[:12], status="queued", stage="queued", message="已入队")
    _record_job(job)
    background_tasks.add_task(_run_job, job.job_id, doc_ids or None, req.force, extra)
    return job


@router.get("/{job_id}", response_model=IngestJob)
def get_job(job_id: str) -> IngestJob:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail=f"未知 job_id：{job_id}")
    return JOBS[job_id]


def _safe_name(name: str) -> str:
    base = Path(name or "upload").name
    base = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", base).strip("._") or "upload"
    if len(base) <= MAX_FILENAME_CHARS:
        return base
    suffix = Path(base).suffix[:16]
    stem = Path(base).stem[: MAX_FILENAME_CHARS - len(suffix)]
    return (stem + suffix).strip("._") or "upload"


def _detect_upload_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        try:
            from PIL import Image

            with Image.open(path) as im:
                im.verify()
        except Exception as e:
            raise ParseError(f"图片文件无法解析：{e}") from e
        return "scan"
    if suffix == ".pdf":
        import pymupdf

        try:
            with pymupdf.open(path) as pdf:
                chars = sum(len(page.get_text("text").strip()) for page in list(pdf)[:3])
        except Exception as e:
            raise ParseError(f"PDF 文件无法解析：{e}") from e
        return "text" if chars >= 50 else "scan"
    from bs4 import BeautifulSoup

    from app.ingest.table_parser import extract_rows

    soup = BeautifulSoup(path.read_bytes(), "lxml")
    for t in soup.find_all("table"):
        if len(extract_rows(t)) >= 2:
            return "table"
    return "web"


@router.post("/upload", response_model=IngestJob)
async def upload_ingest(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    doc_type: str | None = Form(default=None),
) -> IngestJob:
    filename = _safe_name(file.filename or "upload.pdf")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=422, detail=f"不支持的文件类型 {suffix or '（无扩展名）'}，仅支持 {sorted(ALLOWED_SUFFIXES)}"
        )
    explicit_type = (doc_type or "").strip().lower()
    if explicit_type and explicit_type not in _DOC_TYPES_BY_SUFFIX.get(suffix, set()):
        allowed = sorted(_DOC_TYPES_BY_SUFFIX.get(suffix, set()))
        raise HTTPException(
            status_code=422,
            detail=f"doc_type={explicit_type} 与文件类型 {suffix} 不兼容，可选：{allowed}",
        )
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=422, detail="上传文件为空")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="文件超过 30MB 限制")

    raw_dir = get_settings().raw_dir
    upload_dir = raw_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / filename
    path.write_bytes(content)
    rel = path.relative_to(raw_dir).as_posix()
    doc_id = doc_id_from_file(rel)
    if explicit_type:
        detected = explicit_type
    else:
        try:
            detected = _detect_upload_type(path)
        except Exception as e:
            path.unlink(missing_ok=True)
            detail = getattr(e, "message", None) or str(e)
            raise HTTPException(status_code=422, detail=f"文件解析失败：{detail}") from e

    doc = DocumentMeta(
        doc_id=doc_id,
        title=(title or "").strip() or Path(filename).stem,
        type=detected,  # type: ignore[arg-type]
        file=rel,
        pages=1,
        purpose="用户上传文档",
        source_url="",
        source_org="",
        notes="POST /ingest/upload 上传",
    )
    job = IngestJob(job_id=uuid.uuid4().hex[:12], status="queued", total=1, stage="queued", message="已入队")
    _record_job(job)
    background_tasks.add_task(_run_job, job.job_id, [doc_id], False, [doc])
    return job
