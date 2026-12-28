"""POST /eval 一键跑对照评测。"""
from __future__ import annotations

from fastapi import APIRouter

from app.errors import IndexNotReadyError, ParseError
from app.evaluator import evaluate, load_eval_set
from app.retrieval.hybrid import HybridRetriever
from app.schemas import EvalReport, EvalRequest

router = APIRouter(prefix="/eval", tags=["eval"])


@router.post("", response_model=EvalReport)
def run_eval(req: EvalRequest) -> EvalReport:
    try:
        items = load_eval_set(req.eval_set_path)
        retriever = HybridRetriever()
        counts = retriever.counts()
        if counts.get("vector", 0) == 0 or counts.get("bm25", 0) == 0:
            raise IndexNotReadyError("索引未就绪或两路索引不一致，先执行入库与建索引", {"counts": counts})
    except FileNotFoundError as e:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise ParseError(f"评测集格式错误：{e}") from e
    except ImportError as e:
        raise IndexNotReadyError("索引未就绪，先执行入库与建索引", {"reason": str(e)}) from e

    return evaluate(retriever, items, configs=req.configs)
