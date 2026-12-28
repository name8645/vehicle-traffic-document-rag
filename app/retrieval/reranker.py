"""cross-encoder 重排（方案书 §四 重排）。

支持两种本地加载方式（延迟导入，按模型目录内容自动选择）：
1. PyTorch cross-encoder（sentence-transformers CrossEncoder，如 BAAI/bge-reranker-base）；
2. ONNX int8 量化 cross-encoder（onnxruntime，默认跨语言 mmarco-mMiniLMv2-L12-H384-v1）。

留痕：重排前后 Recall@5 与延迟。
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.schemas import RetrievedHit

MAX_LEN = 512

# 进程内复用重排模型（首次加载 15~20s，不能每次 /chat 都重载）
_TORCH_MODEL_CACHE: dict[tuple[str, str], object] = {}
_PREDICT_LOCK = threading.Lock()


class CrossEncoderReranker:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or get_settings().rerank_model
        self._model = None
        self._tokenizer = None
        self._session = None
        self._backend = ""

    def _find_onnx(self, model_dir: Path) -> Path | None:
        preferred = model_dir / "onnx" / "model_quint8_avx2.onnx"
        if preferred.exists():
            return preferred
        onnx_dir = model_dir / "onnx"
        if onnx_dir.is_dir():
            files = sorted(onnx_dir.glob("*.onnx"))
            if files:
                return files[0]
        return None

    def _get_model(self):
        if self._model is not None or self._session is not None:
            return self._model
        s = get_settings()
        model_ref = s.resolve_model_path(self.model_name)
        model_dir = Path(model_ref)
        onnx_path = self._find_onnx(model_dir) if model_dir.is_dir() else None
        if onnx_path is not None:
            import onnxruntime as ort
            from transformers import AutoTokenizer

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(onnx_path), providers=providers)
            self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
            self._backend = "onnx"
            return None
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise ImportError("先安装重排依赖：pip install sentence-transformers") from e
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        key = (str(model_ref), device)
        if key not in _TORCH_MODEL_CACHE:
            _TORCH_MODEL_CACHE[key] = CrossEncoder(model_ref, device=device)
        self._model = _TORCH_MODEL_CACHE[key]
        self._backend = "torch"
        return self._model

    def _score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        self._get_model()
        if self._backend == "onnx":
            enc = self._tokenizer(
                [p[0] for p in pairs],
                [p[1] for p in pairs],
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="np",
            )
            names = {i.name for i in self._session.get_inputs()}
            feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in names}
            logits = self._session.run(None, feeds)[0]
            return [float(x) for x in np.asarray(logits).reshape(-1)]
        with _PREDICT_LOCK:  # 共享模型实例，避免并发推理互相干扰
            scores = self._model.predict(pairs, show_progress_bar=False)
        return [float(x) for x in np.asarray(scores).reshape(-1)]

    def rerank(self, query: str, hits: list[RetrievedHit], top_k: int = 5) -> list[RetrievedHit]:
        if not hits:
            return []
        pairs = [(query, h.chunk.content[:1200]) for h in hits]
        scores = self._score_pairs(pairs)
        ranked = [
            h.model_copy(update={"rerank_score": round(float(s), 6)})
            for h, s in zip(hits, scores)
        ]
        ranked.sort(key=lambda h: -h.rerank_score)
        for rank, h in enumerate(ranked, start=1):
            h.rank = rank
        return ranked[:top_k]
