"""清洗：去页眉页脚、页码、站点导航噪声、重复行、断行合并（方案书 §四 清洗）。

留痕：清洗前后 chunk 差异统计（CleanStats）。
表格块只规范化空白，不做断行合并，避免破坏「表头 + 行」结构。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.schemas import ParsedBlock

PAGE_NUMBER_RE = re.compile(r"^\s*[-—–第]?\s*\d{1,4}\s*[页/]?\s*[-—–]?\s*$")
FOOTER_RE = re.compile(
    r"版权所有|ICP备|公安备案|当前位置[：:]|打印本页|关闭窗口|上一篇|下一篇|"
    r"网站标识码|网站地图|CopyRight|Copyright|All Rights Reserved|"
    r"^\s*(主办单位|承办单位|扫一扫.*|访问量[：:].*|字体[：:].*|分享到[：:].*|返回顶部|无障碍|长者助手|智能问答|相关文章|相关链接)\s*$"
)
# 行尾无句读且下一行非新条目时，视为断行
SENTENCE_END_RE = re.compile(r"[。；;：:！？!?）)\]】”\"']$")
NEW_ITEM_RE = re.compile(
    r"^第[一二三四五六七八九十百零\d]+[章节条]|^[（(][一二三四五六七八九十\d]+[)）]|"
    r"^\d+(\.\d+)*[\s、.．]|^[一二三四五六七八九十]+、"
)


@dataclass
class CleanStats:
    before_chars: int = 0
    after_chars: int = 0
    removed_lines: int = 0
    merged_lines: int = 0
    per_doc: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def removed_ratio(self) -> float:
        return round(1 - self.after_chars / self.before_chars, 4) if self.before_chars else 0.0


class Cleaner:
    def __init__(self, drop_repeat_lines: bool = True):
        self.drop_repeat_lines = drop_repeat_lines

    def clean_block(self, block: ParsedBlock) -> tuple[ParsedBlock, dict[str, int]]:
        before = len(block.content)
        lines = [ln.strip() for ln in block.content.splitlines() if ln.strip()]

        # 表格块：保持行结构，只做空白规范化
        if block.kind == "table":
            cleaned = block.model_copy(update={"content": "\n".join(lines)})
            return cleaned, {
                "before_chars": before,
                "after_chars": len(cleaned.content),
                "removed_lines": 0,
                "merged_lines": 0,
            }

        kept: list[str] = []
        removed = 0
        seen: set[str] = set()
        for ln in lines:
            if PAGE_NUMBER_RE.match(ln) or FOOTER_RE.search(ln):
                removed += 1
                continue
            if self.drop_repeat_lines and ln in seen and len(ln) > 12:
                removed += 1
                continue
            seen.add(ln)
            kept.append(ln)

        merged = 0
        out: list[str] = []
        for ln in kept:
            if (
                out
                and not SENTENCE_END_RE.search(out[-1])
                and not NEW_ITEM_RE.match(ln)
                and len(out[-1]) + len(ln) < 1200
            ):
                out[-1] += ln
                merged += 1
            else:
                out.append(ln)

        cleaned = block.model_copy(update={"content": "\n".join(out)})
        return cleaned, {
            "before_chars": before,
            "after_chars": len(cleaned.content),
            "removed_lines": removed,
            "merged_lines": merged,
        }

    def clean(self, blocks: list[ParsedBlock]) -> tuple[list[ParsedBlock], CleanStats]:
        stats = CleanStats()
        result: list[ParsedBlock] = []
        for b in blocks:
            cb, d = self.clean_block(b)
            if cb.content:
                result.append(cb)
            stats.before_chars += d["before_chars"]
            stats.after_chars += d["after_chars"]
            stats.removed_lines += d["removed_lines"]
            stats.merged_lines += d["merged_lines"]
            agg = stats.per_doc.setdefault(
                b.doc_id,
                {"before_chars": 0, "after_chars": 0, "removed_lines": 0, "merged_lines": 0},
            )
            for k, v in d.items():
                agg[k] += v
        return result, stats
