"""AgentRun API：启动 PEV 运行、审批恢复与轨迹回放（/api/v1/runs + 旧路径兼容）。"""
from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agent.checkpoint import load_run, list_runs
from app.agent.pev_graph import PEVOrchestrator
from app.attachment_store import normalize_owner
from app.errors import AppError

router = APIRouter(tags=["runs"])


class RunRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    mode: str = Field(default="json", pattern="^(json|stream)$")
    session_id: str | None = None
    attachment_ids: list[str] = Field(default_factory=list, max_length=5)


class ApprovalRequest(BaseModel):
    decision: str = Field(..., pattern="^(approve|reject)$")
    approval_token: str = ""
    edited_args: dict[str, Any] | None = None


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, allow_nan=False)}\n\n"


def _summary(run) -> dict[str, Any]:
    return {
        "run_id": run.run_id, "trace_id": run.trace_id, "session_id": run.session_id,
        "status": run.status, "answer": run.answer, "plan": run.plan,
        "step_results": run.step_results, "tool_calls": run.tool_calls,
        "evidence_ids": run.evidence_ids, "metrics": run.metrics,
        "approval_token": run.approval_token if run.status == "awaiting_approval" else "",
        "events": run.events,
    }


def _orchestrator() -> PEVOrchestrator:
    return PEVOrchestrator()


@router.post("/runs")
def start_run(req: RunRequest, x_owner_id: str | None = Header(default=None, alias="X-Owner-Id")):
    owner = normalize_owner(x_owner_id)
    orch = _orchestrator()
    if req.mode == "stream":
        def event_stream():
            buffered: list[dict[str, Any]] = []
            run = orch.start(
                req.query, owner_id=owner, session_id=req.session_id,
                attachment_ids=list(req.attachment_ids),
                on_delta=lambda text: buffered.append({"event": "delta", "data": {"text": text}}),
            )
            seen = 0
            for ev in run.events:
                if ev["event"] == "delta":
                    continue
                yield _sse(ev["event"], ev["data"])
                seen += 1
            for d in buffered[-1:]:
                yield _sse(d["event"], d["data"])
        return StreamingResponse(event_stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    return _summary(orch.start(req.query, owner_id=owner, session_id=req.session_id,
                               attachment_ids=list(req.attachment_ids)))


@router.get("/runs")
def get_runs(x_owner_id: str | None = Header(default=None, alias="X-Owner-Id"), session_id: str | None = None):
    return {"runs": list_runs(normalize_owner(x_owner_id), session_id)}


@router.get("/runs/{run_id}")
def get_run(run_id: str, x_owner_id: str | None = Header(default=None, alias="X-Owner-Id")):
    run = load_run(run_id, normalize_owner(x_owner_id))
    if not run:
        raise HTTPException(status_code=404, detail={"code": "RUN_NOT_FOUND", "message": "运行记录不存在"})
    return _summary(run)


@router.get("/runs/{run_id}/trace")
def get_trace(run_id: str, x_owner_id: str | None = Header(default=None, alias="X-Owner-Id")):
    run = load_run(run_id, normalize_owner(x_owner_id))
    if not run:
        raise HTTPException(status_code=404, detail={"code": "RUN_NOT_FOUND", "message": "运行记录不存在"})
    return {"run_id": run.run_id, "query": run.query, "standalone_query": run.standalone_query,
            "plan": run.plan, "step_results": run.step_results, "tool_calls": run.tool_calls,
            "evidence_ids": run.evidence_ids, "events": run.events, "metrics": run.metrics,
            "status": run.status}


@router.post("/runs/{run_id}/approve")
def approve_run(
    run_id: str,
    body: ApprovalRequest,
    x_owner_id: str | None = Header(default=None, alias="X-Owner-Id"),
):
    owner = normalize_owner(x_owner_id)
    try:
        run = _orchestrator().approve(
            run_id, owner_id=owner, decision=body.decision,
            approval_token=body.approval_token, edited_args=body.edited_args,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "RUN_NOT_FOUND", "message": "运行记录不存在"}) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail={"code": "INVALID_APPROVAL_TOKEN", "message": "审批令牌无效"}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "RUN_STATE_CONFLICT", "message": str(exc)}) from exc
    except AppError as exc:
        raise HTTPException(status_code=exc.status_code,
                            detail={"code": exc.code, "message": exc.message, "detail": exc.detail}) from exc
    return _summary(run)
