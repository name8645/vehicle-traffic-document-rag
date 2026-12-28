"""中文向量索引：bge-small-zh + Chroma 嵌入式持久化（方案书 §四 向量索引）。

选型理由：嵌入式免独立服务，自带 metadata 与持久化，适合单机演示与 Docker 挂载卷。
"""
from __future__ import annotations

from pathlib import Path

import torch

from app.config import get_settings
from app.schemas import Chunk, RetrievedHit

# 进程内复用 embedding 模型：/chat 每次请求都会新建 VectorStore，重复加载模型会让单次请求多花数秒
_ENCODER_CACHE: dict[tuple[str, str], object] = {}


def _load_encoder(model_ref: str, device: str):
    key = (model_ref, device)
    if key not in _ENCODER_CACHE:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError("先安装向量依赖：pip install sentence-transformers") from e
        _ENCODER_CACHE[key] = SentenceTransformer(model_ref, device=device)
    return _ENCODER_CACHE[key]


class VectorStore:
    def __init__(self, persist_dir: Path | None = None, collection: str = "vehicle_rag"):
        s = get_settings()
        self.persist_dir = persist_dir or (s.index_dir / "chroma")
        self.collection_name = collection
        self._client = None
        self._collection = None
        self._encoder = None

    def _get_encoder(self):
        if self._encoder is None:
            s = get_settings()
            model_ref = s.resolve_model_path(s.embedding_model)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._encoder = _load_encoder(model_ref, device)
        return self._encoder

    def _chroma_path(self) -> str:
        """传给 Chroma 的路径：同盘优先用相对路径，规避 hnswlib C++ mmap 对含中文绝对路径落盘失败。

        实测：D:\\DeepLearningCode\\车辆交管文档知识库RAG系统\\... 绝对路径传给 Chroma 1.5.9 时，
        hnswlib 不生成 data_level0.bin 等 mmap 文件（只留下 index_metadata.pickle），跨进程重开报
        'Error loading hnsw index'；相对路径（data/index/chroma）则完整落盘。
        """
        import os

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        abs_p = self.persist_dir.resolve()
        try:
            rel = os.path.relpath(str(abs_p), start=os.getcwd())
            if not rel.startswith(".."):
                return rel
        except ValueError:
            pass
        return str(abs_p)

    def _get_collection(self, create: bool = True):
        if self._collection is None:
            import chromadb

            self._client = chromadb.PersistentClient(path=self._chroma_path())
            if create:
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            else:
                self._collection = self._client.get_collection(self.collection_name)
        return self._collection

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._get_encoder().encode(
            texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32
        )
        return [v.tolist() for v in vecs]

    def _doc_text(self, c: Chunk) -> str:
        path = " > ".join(c.title_path)
        return f"{c.title} {path}\n{c.content}"

    def add_chunks(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        col = self._get_collection()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [self._doc_text(c) for c in batch]
            col.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=self.embed(texts),
                documents=[c.content for c in batch],
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "title_path": " > ".join(c.title_path),
                        "page": c.page,
                        "page_end": c.page_end if c.page_end is not None else c.page,
                        "type": c.type,
                        "kind": c.kind,
                        "source_url": c.source_url,
                        "table_id": c.table_id or "",
                    }
                    for c in batch
                ],
            )

    def reset(self) -> None:
        """清空集合，供全量重建索引使用。"""
        import chromadb

        self._client = chromadb.PersistentClient(path=self._chroma_path())
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:  # 集合不存在时忽略
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def close(self) -> None:
        """关闭底层 Chroma PersistentClient，触发异步 compactor 刷盘 HNSW 索引。

        Chroma 1.5 Rust 后端异步落盘：进程直接退出会遗留未写入段文件的队列记录，
        下次打开报 'Error loading hnsw index'。rebuild 末尾显式 close 可保证跨进程可读。
        """
        if self._client is not None:
            self._client.close()
        self._client = None
        self._collection = None

    def rebuild(self, chunks: list[Chunk]) -> None:
        self.reset()
        try:
            if chunks:
                self.add_chunks(chunks)
        finally:
            self.close()

    def search(self, query: str, top_k: int = 20) -> list[RetrievedHit]:
        col = self._get_collection(create=False)
        count = col.count()
        if count == 0:
            return []
        s = get_settings()
        q_text = s.embedding_query_instruction + query
        res = col.query(
            query_embeddings=self.embed([q_text]),
            n_results=min(top_k, count),
            include=["metadatas", "documents", "distances"],
        )
        hits: list[RetrievedHit] = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]),
            start=1,
        ):
            hits.append(
                RetrievedHit(
                    chunk=Chunk(
                        chunk_id=cid,
                        doc_id=meta["doc_id"],
                        title=meta["title"],
                        title_path=meta["title_path"].split(" > ") if meta["title_path"] else [],
                        page=int(meta["page"]),
                        page_end=(int(meta["page_end"]) if meta.get("page_end") and int(meta["page_end"]) > int(meta["page"]) else None),
                        type=meta["type"],
                        content=doc,
                        source_url=meta.get("source_url", ""),
                        kind=meta.get("kind", "text"),
                        table_id=meta.get("table_id") or None,
                    ),
                    score=round(1.0 - float(dist), 6),  # cosine distance -> similarity
                    vector_rank=rank,
                    rank=rank,
                )
            )
        return hits

    def count(self) -> int:
        try:
            return self._get_collection(create=False).count()
        except Exception:
            return 0
