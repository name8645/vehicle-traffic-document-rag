"""聊天附件接口：随问题提交（非全局入库）的图片/文档/音频/视频上传、轮询、重试与移除。

归属通过可选请求头 ``X-Owner-Id`` 传递（缺省为 ``default``，兼容既有单用户客户端）；
跨归属访问统一返回 404，不泄露附件是否存在。
"""
from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, File, Header, UploadFile
from fastapi.responses import FileResponse

from app import attachment_store as store
from app.schemas import (
    AttachmentInfo,
    AttachmentLimitsResponse,
    AttachmentRemoveResponse,
)

router = APIRouter(prefix="/api/attachments", tags=["attachments"])


def _process(attachment_id: str) -> None:
    store.process_attachment(attachment_id)


def _owner(x_owner_id: str | None) -> str:
    return store.normalize_owner(x_owner_id)


@router.get("/limits", response_model=AttachmentLimitsResponse)
def attachment_limits() -> AttachmentLimitsResponse:
    return store.get_limits()


@router.post("", response_model=AttachmentInfo, status_code=202)
async def upload_attachment(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    x_owner_id: str | None = Header(default=None, alias="X-Owner-Id"),
) -> AttachmentInfo:
    owner = _owner(x_owner_id)
    info = await store.create_from_upload(file, owner_id=owner)
    background_tasks.add_task(_process, info.attachment_id)
    return info


@router.get("/{attachment_id}", response_model=AttachmentInfo)
def get_attachment(
    attachment_id: str,
    x_owner_id: str | None = Header(default=None, alias="X-Owner-Id"),
) -> AttachmentInfo:
    return store.get_attachment(attachment_id, owner_id=_owner(x_owner_id))


@router.post("/{attachment_id}/retry", response_model=AttachmentInfo, status_code=202)
def retry_attachment(
    attachment_id: str,
    background_tasks: BackgroundTasks,
    x_owner_id: str | None = Header(default=None, alias="X-Owner-Id"),
) -> AttachmentInfo:
    info = store.retry_attachment(attachment_id, owner_id=_owner(x_owner_id))
    background_tasks.add_task(_process, attachment_id)
    return info


@router.delete("/{attachment_id}", response_model=AttachmentRemoveResponse)
def delete_attachment(
    attachment_id: str,
    x_owner_id: str | None = Header(default=None, alias="X-Owner-Id"),
) -> AttachmentRemoveResponse:
    store.remove_attachment(attachment_id, owner_id=_owner(x_owner_id))
    return AttachmentRemoveResponse(attachment_id=attachment_id, removed=True)


@router.get("/{attachment_id}/preview", include_in_schema=False)
def attachment_preview(
    attachment_id: str,
    x_owner_id: str | None = Header(default=None, alias="X-Owner-Id"),
) -> FileResponse:
    path = store.preview_file(attachment_id, owner_id=_owner(x_owner_id))
    media_type = "image/png" if path.suffix == ".png" else "image/jpeg"
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": "private, max-age=60"})
