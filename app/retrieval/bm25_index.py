"""中文分词 + BM25 关键词索引（方案书 §四 关键词索引）。

jieba / rank_bm25 延迟导入；索引序列化到 data/index/bm25.pkl。
"""
from __future__ import annotations

import pickle
from pathlib import Path

from app.config import get_settings
from app.schemas import Chunk, RetrievedHit

# 进程内缓存已加载的索引（按路径 + mtime 失效，重建索引后自动重新载入）
_LOAD_CACHE: dict[str, tuple[float, list[Chunk], list[list[str]], object]] = {}


class BM25Index:
    def __init__(self, index_path: Path | None = None):
        s = get_settings()
        self.index_path = index_path or (s.index_dir / "bm25.pkl")
        self._bm25 = None
        self._chunks: list[Chunk] = []
        self._tokens: list[list[str]] = []

    def tokenize(self, text: str) -> list[str]:
        try:
            import jieba
        except ImportError as e:
            raise ImportError("先安装 BM25 依赖：pip install jieba rank_bm25") from e
        return [t for t in jieba.lcut(text.lower()) if t.strip() and not t.isspace()]

    def build(self, chunks: list[Chunk]) -> None:
        from rank_bm25 import BM25Okapi

        self._chunks = list(chunks)
        self._tokens = [self.tokenize(c.content + " " + " ".join(c.title_path)) for c in chunks]
        self._bm25 = BM25Okapi(self._tokens)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self.index_path.open("wb") as f:
            pickle.dump({"chunks": self._chunks, "tokens": self._tokens}, f)

    def load(self) -> bool:
        if not self.index_path.exists():
            return False
        key = str(self.index_path)
        mtime = self.index_path.stat().st_mtime
        cached = _LOAD_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            self._chunks, self._tokens, self._bm25 = cached[1], cached[2], cached[3]
            return True
        with self.index_path.open("rb") as f:
            data = pickle.load(f)
        self._chunks = data["chunks"]
        self._tokens = data["tokens"]
        from rank_bm25 import BM25Okapi

        self._bm25 = BM25Okapi(self._tokens)
        _LOAD_CACHE[key] = (mtime, self._chunks, self._tokens, self._bm25)
        return True

    def search(self, query: str, top_k: int = 20) -> list[RetrievedHit]:
        if self._bm25 is None and not self.load():
            return []
        scores = self._bm25.get_scores(self.tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        return [
            RetrievedHit(
                chunk=self._chunks[i],
                score=float(scores[i]),
                bm25_rank=rank,
                rank=rank,
            )
            for rank, i in enumerate(order, start=1)
            if scores[i] > 0
        ]

    def count(self) -> int:
        """返回索引块数；尚未加载时从磁盘载入，避免新实例误报 0（/health 与 /chat 就绪判断依赖它）。"""
        if not self._chunks and self.index_path.exists():
            self.load()
        return len(self._chunks)
