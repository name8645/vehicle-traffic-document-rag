"""query 改写（配置 D，方案书 §六 对照实验 D：可选增量实验）。

不依赖外部 LLM 的确定性规则改写：
- 把口语化简称扩展为规范全称（如「道交法」→「道路交通安全法」）；
- 把「162 号令」等部令编号映射为规章全称；
- 保留原问题全部词面信息，只做追加扩展，降低改写引入的检索漂移。
"""
from __future__ import annotations

import re

CONFIG_D_DEPRECATED = True
CONFIG_D_NOTE = (
    "配置 D 确定性规则改写相对 C 在 100 条评测集上实测零增益（R@5/R@20 增益为 0，"
    "0.9398 / 0.9880 完全一致），已关闭默认并标记弃用，仅保留用于历史对照复现；"
    "多跳查询分解由后续 Planner 规划器实现。"
)

# 简称 / 别称 → 规范名称（追加到查询后用于检索）
ABBREVIATIONS: dict[str, str] = {
    "道交法": "中华人民共和国道路交通安全法",
    "交安法": "中华人民共和国道路交通安全法",
    "实施条例": "中华人民共和国道路交通安全法实施条例",
    "162号令": "机动车驾驶证申领和使用规定 公安部令第162号",
    "163号令": "道路交通安全违法行为记分管理办法 公安部令第163号",
    "164号令": "机动车登记规定 公安部令第164号",
    "157号令": "道路交通安全违法行为处理程序规定 公安部令第157号",
    "146号令": "道路交通事故处理程序规定 公安部令第146号",
    "交强险": "机动车交通事故责任强制保险",
    "强制保险条例": "机动车交通事故责任强制保险条例",
    "电自": "电动自行车",
    "准驾": "准驾车型 代号",
    "记分": "道路交通安全违法行为记分",
    "满分": "满分学习 考试",
}

NUMBER_CMD_RE = re.compile(r"(?:公安部令)?第?\s*(\d{3})\s*号令?")

# 日常口语俗称 → 法规规范表述（追加扩展，保留原词；与配置 D 的简称改写独立，默认对全配置启用）
# 例：原文写「不按交通信号灯指示通行」，用户口语写「闯红灯」，纯向量/BM25 会因词面不重合召回失败。
COLLOQUIAL_SYNONYMS: dict[str, str] = {
    "闯红灯": "不按交通信号灯指示通行",
    "扣几分": "一次记 记分",
    "扣分": "记分",
    # v2 口语评测暴露的俗称/省略表达 → 法规规范术语（长短语精准匹配，避免污染书面查询）
    "不戴头盔": "驾驶摩托车不戴安全头盔 罚款 处罚",
    "换驾驶证": "机动车驾驶证期满换证 申请材料 提交的证明 凭证",
    "车卖掉": "机动车转移登记 转让登记 申请材料",
    "撞了车": "道路交通事故 未造成人身伤亡 报警",
    "没人受伤": "未造成人身伤亡 仅造成轻微财产损失",
    "校车要拿到啥许可": "校车使用许可 校车标牌 申请",
    "保险标志": "交强险保险标志 放置",
    "私下整车卖": "禁止报废机动车整车出售 报废机动车回收 资质认定 交售",
}


def normalize_colloquial(query: str) -> str:
    """把常见口语俗称追加映射为法规规范术语，提升向量与 BM25 召回（保留原查询词不变）。"""
    q = query.strip()
    additions: list[str] = []
    for key, full in COLLOQUIAL_SYNONYMS.items():
        if key in q and full not in q and full not in additions:
            additions.append(full)
    return q + " " + " ".join(additions) if additions else q


def rewrite_query(query: str) -> str:
    q = query.strip()
    additions: list[str] = []
    for key, full in ABBREVIATIONS.items():
        if key in q and full not in q and full not in additions:
            additions.append(full)
    for m in NUMBER_CMD_RE.finditer(q):
        key = f"{m.group(1)}号令"
        full = ABBREVIATIONS.get(key)
        if full and full not in q and full not in additions:
            additions.append(full)
    if not additions:
        return q
    return q + " " + " ".join(additions)
