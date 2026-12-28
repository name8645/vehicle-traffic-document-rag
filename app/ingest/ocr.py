"""扫描件 OCR 解析（方案书 §四 解析扫描件）。

流程：PyMuPDF 按页渲染 → OCR（优先 RapidOCR/ONNXRuntime，其次 PaddleOCR）→
按坐标聚类成行 → 跨页重复页眉页脚与页码过滤 → 复用标题规则输出 ocr 块。
留痕：每页平均置信度写入 `page_confidence`，由 pipeline 汇总进 ingest_stats.json；
识别前后对照与字符准确率抽样见 scripts/ocr_accuracy.py。
"""
from __future__ import annotations

import re
from collections import Counter

import pymupdf

from app.config import get_settings
from app.errors import ParseError
from app.ingest.base import BaseParser
from app.ingest.cleaner import PAGE_NUMBER_RE
from app.ingest.parser import _lines_to_blocks, is_noise_line
from app.schemas import DocumentMeta, ParsedBlock


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


class ScanPdfOcr(BaseParser):
    def __init__(self, lang: str | None = None, dpi: int = 200, min_conf: float = 0.3, backend: str = "auto"):
        settings = get_settings()
        self.lang = lang or settings.ocr_lang
        self.dpi = dpi
        self.min_conf = min_conf
        self.backend = backend
        self._engine = None
        self._engine_name = ""
        self.page_confidence: dict[int, float] = {}

    # ---- OCR 引擎（延迟初始化，避免未装 OCR 依赖时影响主线） ----
    def _get_engine(self):
        if self._engine is not None:
            return self._engine
        errors: list[str] = []
        if self.backend in ("auto", "rapidocr"):
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
                self._engine_name = "rapidocr"
                return self._engine
            except ImportError as e:
                errors.append(f"rapidocr: {e}")
        if self.backend in ("auto", "paddleocr"):
            try:
                from paddleocr import PaddleOCR

                self._engine = PaddleOCR(use_angle_cls=True, lang=self.lang, show_log=False)
                self._engine_name = "paddleocr"
                return self._engine
            except ImportError as e:
                errors.append(f"paddleocr: {e}")
        raise ParseError(
            "OCR 依赖未安装，先执行 pip install -r requirements-ocr.txt",
            {"missing": "rapidocr_onnxruntime / paddleocr", "detail": errors},
        )

    def _ocr_ndarray(self, img: "np.ndarray") -> list[tuple[list[float], str, float]]:
        """对 RGB uint8 图像做 OCR，返回 [(bbox[x0,y0,x1,y1], text, score)]。"""
        engine = self._get_engine()
        if self._engine_name == "rapidocr":
            result, _ = engine(img)
            out: list[tuple[list[float], str, float]] = []
            for item in result or []:
                box, text, score = item[0], str(item[1]), float(item[2])
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                out.append(([min(xs), min(ys), max(xs), max(ys)], text.strip(), score))
            return out
        # PaddleOCR：返回 [[ [box, (text, score)], ... ]]
        import numpy as np

        bgr = np.ascontiguousarray(img[:, :, ::-1])
        result = engine.ocr(bgr, cls=True) or []
        out = []
        for page in result:
            for line in page or []:
                box, (text, score) = line[0], line[1]
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                out.append(([min(xs), min(ys), max(xs), max(ys)], str(text).strip(), float(score)))
        return out

    def _ocr_page(self, pix: pymupdf.Pixmap) -> list[tuple[list[float], str, float]]:
        """把 PyMuPDF 页面渲染结果转 RGB 后 OCR。"""
        import numpy as np

        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
        if pix.n == 4:  # RGBA -> RGB
            img = img[:, :, :3]
        elif pix.n == 1:
            img = np.repeat(img, 3, axis=2)
        return self._ocr_ndarray(np.ascontiguousarray(img))

    @staticmethod
    def _cluster_lines(items: list[tuple[list[float], str, float]]) -> list[tuple[str, float]]:
        """按纵坐标聚类成行，行内按横坐标排序拼接。"""
        if not items:
            return []
        items = sorted(items, key=lambda it: ((it[0][1] + it[0][3]) / 2, it[0][0]))
        lines: list[list[tuple[list[float], str, float]]] = []
        for it in items:
            yc = (it[0][1] + it[0][3]) / 2
            h = max(1.0, it[0][3] - it[0][1])
            if lines:
                last = lines[-1]
                lyc = sum((x[0][1] + x[0][3]) / 2 for x in last) / len(last)
                lh = max(1.0, sum(x[0][3] - x[0][1] for x in last) / len(last))
                if abs(yc - lyc) <= min(h, lh) * 0.6:
                    last.append(it)
                    continue
            lines.append([it])
        out: list[tuple[str, float]] = []
        for group in lines:
            group.sort(key=lambda x: x[0][0])
            text = "".join(g[1] for g in group).strip()
            conf = sum(g[2] for g in group) / len(group)
            if text:
                out.append((text, conf))
        return out

    def _cache_path(self, doc: DocumentMeta):
        return get_settings().processed_dir / "ocr_cache" / f"{doc.doc_id}.json"

    def parse(self, doc: DocumentMeta) -> list[ParsedBlock]:
        path = get_settings().raw_dir / doc.file
        self.page_confidence = {}
        cache_file = self._cache_path(doc)
        pages_lines: list[list[tuple[str, float]]] = []
        if cache_file.exists():
            try:
                import json

                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                pages_lines = [[(t, float(c)) for t, c in page] for page in cached.get("pages", [])]
                self.page_confidence = {int(k): float(v) for k, v in (cached.get("confidence") or {}).items()}
            except (OSError, ValueError, TypeError):
                pages_lines = []
        if not pages_lines:
            pdf = pymupdf.open(path)
            try:
                for page in pdf:
                    pix = page.get_pixmap(dpi=self.dpi, colorspace=pymupdf.csRGB, alpha=False)
                    raw = self._ocr_page(pix)
                    raw = [r for r in raw if r[2] >= self.min_conf and r[1]]
                    pages_lines.append(self._cluster_lines(raw))
            finally:
                pdf.close()
            # 缓存 OCR 原始行，避免重复解析耗时（重跑仅需秒级）
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            import json

            cache_file.write_text(
                json.dumps(
                    {
                        "doc_id": doc.doc_id,
                        "pages": [[[t, round(c, 4)] for t, c in lines] for lines in pages_lines],
                        "confidence": {str(k): round(v, 4) for k, v in self.page_confidence.items()},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        self._apply_page_confidence(pages_lines)
        return self._blocks_from_pages(doc, pages_lines)

    def _apply_page_confidence(self, pages_lines: list[list[tuple[str, float]]]) -> None:
        for pno, lines in enumerate(pages_lines, start=1):
            if lines:
                self.page_confidence[pno] = sum(c for _, c in lines) / len(lines)

    def _blocks_from_pages(self, doc: DocumentMeta, pages_lines: list[list[tuple[str, float]]]) -> list[ParsedBlock]:
        # 跨页重复的页眉 / 页脚（出现在 >= 3 页且占页数一半以上）
        edge_counter: Counter[str] = Counter()
        for lines in pages_lines:
            if not lines:
                continue
            edges = {t for t, _ in lines[:2] + lines[-2:]}
            for t in edges:
                edge_counter[re.sub(r"\d+", "#", t)] += 1
        page_threshold = max(3, len(pages_lines) // 2)

        blocks: list[ParsedBlock] = []
        for pno, lines in enumerate(pages_lines, start=1):
            kept: list[str] = []
            n = len(lines)
            for idx, (text, conf) in enumerate(lines):
                norm = re.sub(r"\d+", "#", text)
                is_edge = idx < 2 or idx >= n - 2
                if PAGE_NUMBER_RE.match(text) or is_noise_line(text):
                    continue
                if is_edge and edge_counter.get(norm, 0) >= page_threshold and len(text) < 60:
                    continue
                kept.append(text)
            if kept:
                blocks.extend(_lines_to_blocks(kept, doc, kind="ocr", start_page=pno))
        return blocks


class ImageOcrParser(BaseParser):
    """单张图片（PNG/JPEG/WebP/BMP/TIFF）OCR，复用扫描件的引擎、行聚类与去噪规则。"""

    def __init__(self, **kwargs):
        self._ocr = ScanPdfOcr(**kwargs)
        self.page_confidence: dict[int, float] = {}

    def parse(self, doc: DocumentMeta) -> list[ParsedBlock]:
        path = get_settings().raw_dir / doc.file
        try:
            import numpy as np
            from PIL import Image, ImageOps

            pages_lines: list[list[tuple[str, float]]] = []
            with Image.open(path) as im:
                # 多页 TIFF / 动图逐帧 OCR，页码与扫描件 PDF 一致从 1 递增
                for pno in range(getattr(im, "n_frames", 1)):
                    im.seek(pno)
                    frame = ImageOps.exif_transpose(im).convert("RGB")
                    arr = np.ascontiguousarray(np.asarray(frame))
                    raw = self._ocr._ocr_ndarray(arr)
                    raw = [r for r in raw if r[2] >= self._ocr.min_conf and r[1]]
                    pages_lines.append(self._ocr._cluster_lines(raw))
        except Exception as e:
            raise ParseError(f"图片无法读取：{path.name}", {"reason": f"{type(e).__name__}: {e}"}) from e
        self.page_confidence = {}
        for pno, lines in enumerate(pages_lines, start=1):
            if lines:
                self.page_confidence[pno] = round(sum(c for _, c in lines) / len(lines), 4)
        self._ocr.page_confidence = self.page_confidence
        return self._ocr._blocks_from_pages(doc, pages_lines)
