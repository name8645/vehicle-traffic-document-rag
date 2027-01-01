"""FastAPI 入口：统一异常结构、路由注册、启动日志。"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles

from app.api import agent as agent_api, attachments as attachments_api, chat, eval as eval_api, health, ingest, llm, runs, sessions, ui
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

# 统一 /api/v1 前缀，旧路径（/chat、/agent/chat、/api/attachments 等）保持完全兼容
v1_router = APIRouter(prefix="/api/v1", tags=["v1"])


def _mount_v1(source: APIRouter, strip_prefix: str = "") -> None:
    for route in source.routes:
        if not isinstance(route, APIRoute):
            continue
        path = route.path
        if strip_prefix and path.startswith(strip_prefix):
            path = path[len(strip_prefix) :]
        v1_router.add_api_route(
            path or "/",
            route.endpoint,
            methods=sorted(route.methods or {"GET"}),
            response_model=route.response_model,
            status_code=route.status_code,
            tags=list(route.tags or []),
            include_in_schema=route.include_in_schema,
            name=f"{route.name}_v1",
        )


for _router, _strip in (
    (health.router, ""),
    (ingest.router, ""),
    (chat.router, ""),
    (eval_api.router, ""),
    (ui.router, "/api"),
    (llm.router, "/api"),
    (attachments_api.router, "/api"),
    (agent_api.router, ""),
    (sessions.router, ""),
    (runs.router, ""),
):
    app.include_router(_router)
    _mount_v1(_router, _strip)

app.include_router(v1_router)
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
