"""解析层公共契约与 sources.csv 清单读取。"""
from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from pathlib import Path

from app.config import get_settings
from app.schemas import DocumentMeta, ParsedBlock


def doc_id_from_file(rel_path: str) -> str:
    """由相对路径生成稳定 doc_id：text/162_mps.pdf -> text__162_mps。"""
    p = Path(rel_path)
    return f"{p.parent.name}__{p.stem}"


UPLOADS_MANIFEST_NAME = "uploads_manifest.json"


def uploads_manifest_path() -> Path:
    return get_settings().raw_dir / "uploads" / UPLOADS_MANIFEST_NAME


def load_uploads_manifest() -> list[DocumentMeta]:
    """读取用户上传文档的补充清单（与 sources.csv 合并进知识库清单，不污染原始 22 份语料清单）。"""
    path = uploads_manifest_path()
    if not path.exists():
        return []
    try:
        import json

        raw = json.loads(path.read_text(encoding="utf-8"))
        return [DocumentMeta.model_validate(x) for x in raw if isinstance(x, dict)]
    except Exception:
        return []


def record_uploads_manifest(docs: list[DocumentMeta]) -> None:
    """上传文档入库成功后的清单登记（同 doc_id 覆盖，原子写）。"""
    uploaded = [d for d in docs if Path(d.file).parts and Path(d.file).parts[0] == "uploads"]
    if not uploaded:
        return
    import json
    import os

    path = uploads_manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    current = {d.doc_id: d for d in load_uploads_manifest()}
    for d in uploaded:
        current[d.doc_id] = d
    payload = [d.model_dump() for d in current.values()]
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_manifest(csv_path: Path | None = None) -> list[DocumentMeta]:
    path = csv_path or (get_settings().raw_dir / "sources.csv")
    if not path.exists():
        raise FileNotFoundError(f"数据清单不存在：{path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    docs: list[DocumentMeta] = []
    for r in rows:
        docs.append(
            DocumentMeta(
                doc_id=doc_id_from_file(r["file"]),
                title=r["title"].strip(),
                type=r["type"].strip(),  # type: ignore[arg-type]
                file=r["file"].strip(),
                pages=int(r["pages"] or 1),
                purpose=r.get("purpose", ""),
                source_url=r.get("source_url", ""),
                source_org=r.get("source_org", ""),
                notes=r.get("notes", ""),
            )
        )
    if csv_path is None:
        known = {d.doc_id for d in docs}
        docs.extend(d for d in load_uploads_manifest() if d.doc_id not in known)
    return docs


class BaseParser(ABC):
    @abstractmethod
    def parse(self, doc: DocumentMeta) -> list[ParsedBlock]:
        """把单份原始文档解析成带页码、标题路径的块列表。"""
