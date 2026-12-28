"""统一异常结构与 FastAPI 异常处理器。

所有错误响应统一为：{"code": "机器可读错误码", "message": "面向用户的中文说明", "detail": ...}，
校验错误保留字段级明细在 detail 中，前端 extractErrMsg 优先展示 message。
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("vehicle_rag.requests")


class AppError(Exception):
    code = "INTERNAL_ERROR"
    status_code = 500

    def __init__(self, message: str, detail: object | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail


class ParseError(AppError):
    code = "PARSE_ERROR"
    status_code = 422


class IndexNotReadyError(AppError):
    code = "INDEX_NOT_READY"
    status_code = 503


class RetrievalError(AppError):
    code = "RETRIEVAL_ERROR"
    status_code = 500


class GenerationError(AppError):
    code = "GENERATION_ERROR"
    status_code = 500


_HTTP_CODES = {
    400: "BAD_REQUEST",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    422: "UNPROCESSABLE_ENTITY",
    503: "SERVICE_UNAVAILABLE",
}


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=jsonable_encoder({"code": exc.code, "message": exc.message, "detail": exc.detail}),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
        msg = str(first.get("msg", "请求参数校验失败"))
        message = f"{loc}: {msg}" if loc else msg
        return JSONResponse(
            status_code=422,
            content={
                "code": "VALIDATION_ERROR",
                "message": message,
                "detail": jsonable_encoder(errors),
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail
        if isinstance(detail, dict):
            message = str(detail.get("message") or detail.get("detail") or detail)
        else:
            message = str(detail)
        return JSONResponse(
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
            content=jsonable_encoder(
                {
                    "code": _HTTP_CODES.get(exc.status_code, "HTTP_ERROR"),
                    "message": message,
                    "detail": detail,
                }
            ),
        )

    @app.exception_handler(Exception)
    async def _unhandled(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("未处理异常：%s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "code": "INTERNAL_ERROR",
                "message": "服务器内部错误，请查看服务日志",
                "detail": None,
            },
        )
