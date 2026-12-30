"""FastAPI 入口：统一异常结构、路由注册、启动日志。"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.api import agent as agent_api, attachments as attachments_api, chat, eval as eval_api, health, ingest, llm, ui
from app.config import get_settings
from app.errors import register_exception_handlers
from app.logging_utils import setup_logging


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.ensure_dirs()
    setup_logging()
    yield


app = FastAPI(
    title="车辆 / 交管文档知识库 RAG 系统",
    version="0.1.0",
    description="文本 PDF / 扫描件 PDF / 图片 OCR / 表格 / 网页多形态文档入库，带引用的可溯源问答、模型服务切换与评测闭环",
    lifespan=lifespan,
)

DIST_DIR = Path(__file__).parent / "static" / "dist"

register_exception_handlers(app)
app.include_router(health.router)
app.include_router(ingest.router)
app.include_router(chat.router)
app.include_router(eval_api.router)
app.include_router(ui.router)
app.include_router(llm.router)
app.include_router(attachments_api.router)
app.include_router(agent_api.router)
if (DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")


@app.get("/", include_in_schema=False)
async def index_page() -> Response:
    index_html = DIST_DIR / "index.html"
    if not index_html.is_file():
        return JSONResponse(
            status_code=503,
            content={
                "code": "FRONTEND_NOT_BUILT",
                "message": "前端产物未构建，请执行 cd frontend && npm install && npm run build",
                "detail": None,
            },
        )
    return FileResponse(index_html)
