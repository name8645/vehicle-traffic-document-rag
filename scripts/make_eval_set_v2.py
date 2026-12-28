# -*- coding: utf-8 -*-
"""构建评测集 v2（共 100 条）：

- v1 核心 75 条原样保留（冻结副本存于 `data/eval/eval_set_v1.json`）；
- 既有 10 条短口语探针原样固化为 `colloquial_001`–`colloquial_010`（`colloquial_group="probe10"`）；
- 新造 15 条短口语题为 `colloquial_011`–`colloquial_025`（`colloquial_group="new15"`）：
  13 条库内可答（覆盖正文/跨页表/扫描 OCR/地方收费表，部分专测限制条件）+ 2 条短口语应拒答。

gold 选取原则（防刷分）：只按原文依据锚点定位 gold_chunk_ids，绝不在生成前按检索排名挑块。
输出：
  data/eval/eval_set.json        默认评测集（升级为 v2，100 条）
  data/eval/eval_set_v1.json     v1 75 条冻结基线（首次运行写入，此后不覆盖）

用法：
  D:/Anaconda3/python.exe scripts/make_eval_set_v2.py
  D:/Anaconda3/python.exe scripts/make_eval_set_v2.py --verify-only
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402

# (qid, question, gold_answer, anchors, prefix, extra, must_in_gold)
NEW_COLLOQUIAL_SPEC: list[dict] = [
    # ---- 既有 10 条短口语探针（题干逐字来自 scripts/eval_refusal_judge.py COLLOQUIAL_PROBES） ----
    dict(
        id="colloquial_001", group="probe10",
        question="闯红灯扣几分",
        gold_answer="一次记6分。驾驶机动车不按交通信号灯指示通行的，一次记6分。",
        anchors=["驾驶机动车不按交通信号灯指示通行的"],
        prefix="text__163_jifen__",
        extra={}, must=["第十条", "一次记6分"],
    ),
    dict(
        id="colloquial_002", group="probe10",
        question="车子年检去哪办",
        gold_answer="向车辆管理所申请检验合格标志（有效期满前三个月内）；除大型载客汽车、校车外，异地也可向车辆所在地车辆管理所申请。申请前须将交通违法和交通事故处理完毕。",
        anchors=["机动车所有人可以在机动车检验有效期满前三个月内向车辆管理所申请检验合格标志"],
        prefix="text__164_mps__", extra={}, must=["车辆管理所"],
    ),
    dict(
        id="colloquial_003", group="probe10",
        question="不戴头盔罚多少钱",
        gold_answer="非机动车驾驶人违反道路通行规定（含骑乘不戴头盔类通行违法）处警告或者五元以上五十元以下罚款；机动车驾驶人拒绝接受罚款处罚的可以扣留其非机动车。",
        anchors=["处警告或者五元以上五十元以下罚款"],
        prefix="text__daojiaofa__", extra={}, must=["警告"],
    ),
    dict(
        id="colloquial_004", group="probe10",
        question="号牌丢了怎么补办",
        gold_answer="向登记地车辆管理所申请补领、换领，确认申请信息并提交身份证明；受理之日起十五日内补发、换发（原号牌号码不变），补领期间可申领有效期不超过十五日的临时行驶车号牌。",
        anchors=["机动车号牌灭失、丢失或者损毁的，机动车所有人应当向登记地车辆管理所申请补领"],
        prefix="text__164_mps__", extra={}, must=["十五日内", "身份证明"],
    ),
    dict(
        id="colloquial_005", group="probe10",
        question="换驾驶证要啥材料",
        gold_answer="确认申请信息，并提交：1. 机动车驾驶人的身份证明；2. 医疗机构出具的有关身体条件的证明。",
        anchors=["机动车驾驶人应当于机动车驾驶证有效期满前九十日内"],
        prefix="text__162_mps__", extra={}, must=["身份证明", "身体条件的证明"],
    ),
    dict(
        id="colloquial_006", group="probe10",
        question="摩托车不戴头盔扣几分",
        gold_answer="一次记1分。",
        anchors=["驾驶摩托车，不戴安全头盔的"],
        prefix="text__163_jifen__", extra={}, must=["一次记1分"],
    ),
    dict(
        id="colloquial_007", group="probe10",
        question="实习期多长时间",
        gold_answer="初次取得汽车类准驾车型或者初次取得摩托车类准驾车型后的12个月为实习期。",
        anchors=["12个月为实习期"],
        prefix="text__162_mps__", extra={}, must=["第七十六条"],
    ),
    dict(
        id="colloquial_008", group="probe10",
        question="酒驾扣几分",
        gold_answer="饮酒后驾驶机动车的，一次记12分（另依道路交通安全法处暂扣六个月驾驶证并处罚款）。",
        anchors=["饮酒后驾驶机动车的；"],
        prefix="text__163_jifen__", extra={}, must=["一次记12分", "第八条"],
    ),
    dict(
        id="colloquial_009", group="probe10",
        question="车卖掉过户要什么材料",
        gold_answer="申请转让登记应交验机动车，提交：1. 现机动车所有人的身份证明；2. 机动车所有权转让的证明、凭证；3. 机动车登记证书；4. 机动车行驶证等（海关监管车辆另附海关证明）。申请前须处理完毕交通违法和事故。",
        anchors=["申请转让登记的，现机动车所有人应当交验机动车"],
        prefix="text__164_mps__", extra={}, must=["登记证书", "行驶证"],
    ),
    dict(
        id="colloquial_010", group="probe10",
        question="驾照期满换证去哪办",
        gold_answer="于驾驶证有效期满前九十日内，向机动车驾驶证核发地或者核发地以外的车辆管理所申请换证。",
        anchors=["机动车驾驶人应当于机动车驾驶证有效期满前九十日内"],
        prefix="text__162_mps__", extra={}, must=["核发地以外的车辆管理所"],
    ),
    # ---- 新造 15 条短口语（13 非拒答 + 2 应拒答） ----
    dict(
        id="colloquial_011", group="new15",
        question="电动车最高能骑多快",
        gold_answer="使用电驱动行驶时最高车速不应超过最高设计车速，且最高设计车速不应超过25km/h；车速超过25km/h时电动机不应提供动力输出（连续下坡等情况下车速可能超过25km/h）。",
        anchors=["最高设计车速不应超过25km/h"],
        prefix="text__gb17761_2024__", extra={}, must=["25km/h"],
    ),
    dict(
        id="colloquial_012", group="new15",
        question="电动车连电池最重能多重",
        gold_answer="装配完整的电动自行车整车质量（含电池）：使用铅酸蓄电池的小于或等于63kg，其他类型的小于或等于55kg。",
        anchors=["使用铅酸蓄电池的装配完整的电动自行车整车质量"],
        prefix="text__gb17761_2024__", extra={}, must=["63kg", "55kg"],
    ),
    dict(
        id="colloquial_013", group="new15",
        question="新车上正式牌前临牌能开多久",
        gold_answer="购买后尚未注册登记（含未销售、赠予等第四十六条第一、二、三项情形）申领的临时行驶车号牌有效期不超过三十日；科研、定型试验情形不超过六个月，特型机动车（超国标不予注册）不超过九十日。",
        anchors=["核发有效期不超过三十日的临时行驶车号牌"],
        prefix="text__164_mps__", extra={}, must=["不超过三十日", "六个月", "九十日"],
    ),
    dict(
        id="colloquial_014", group="new15",
        question="驾驶证过期一年没换会咋样",
        gold_answer="超过机动车驾驶证有效期一年以上未换证的，车辆管理所应当注销其机动车驾驶证（有第八项情形被注销未超过二年的，参加道路交通安全法律、法规和相关知识考试合格后可以恢复驾驶资格，可向核发地或核发地以外车管所申请）。",
        anchors=["超过机动车驾驶证有效期一年以上未换证的"],
        prefix="text__162_mps__", extra={}, must=["注销", "未超过二年", "恢复驾驶资格"],
    ),
    dict(
        id="colloquial_015", group="new15",
        question="撞了车没人受伤要不要报警",
        gold_answer="未造成人身伤亡且当事人对事实及成因无争议的，可以即行撤离现场、恢复交通、自行协商处理，不必先等交警到场；但不即行撤离现场的应迅速报告交警。对事实及成因有争议的应迅速报警；仅造成轻微财产损失且基本事实清楚的应先撤离再协商。",
        anchors=["未造成人身伤亡，当事人对事实及成因无争议的，可以即行撤离现场"],
        prefix="text__daojiaofa__", extra={}, must=["轻微财产损失"],
    ),
    dict(
        id="colloquial_016", group="new15",
        question="校车要拿到啥许可才能接学生",
        gold_answer="使用校车应当取得校车使用许可。条件包括：车辆符合校车安全国家标准、取得检验合格证明并已注册登记；有取得校车驾驶资格的驾驶人；有合理可行的运行方案；有健全的安全管理制度；已投保机动车承运人责任保险。向县级或设区市级教育行政部门申请。",
        anchors=["取得校车使用许可应当符合下列条件"],
        prefix="scan__xiaoche_scan__", extra={}, must=["驾驶人", "责任保险"],
    ),
    dict(
        id="colloquial_017", group="new15",
        question="报废车能私下整车卖给别人吗",
        gold_answer="不能。禁止报废机动车整车交易（除依法交售给报废机动车回收企业外），并禁止利用报废机动车“五大总成”和其他零部件拼装机动车及交易拼装的机动车。",
        anchors=["禁止报废机动车整车交易"],
        prefix="scan__baofei_huishou_scan__", extra={}, must=["五大总成"],
    ),
    dict(
        id="colloquial_018", group="new15",
        question="交强险保险标志要放车上吗",
        gold_answer="要。签订交强险合同后保险公司应签发保险单、保险标志，被保险人应当在被保险机动车上放置保险标志；驾驶机动车上路应放置检验合格标志、保险标志并随车携带行驶证。",
        anchors=["被保险人应当在被保险机动车上放置保险标志", "放置检验合格标志、保险标志"],
        prefix=None, extra={}, must=["保险标志"],
        per_anchor_prefix=["scan__jiaoqiangxian_scan__", "text__daojiaofa__"],
    ),
    dict(
        id="colloquial_019", group="new15",
        question="绍兴补个驾驶证本多少钱",
        gold_answer="驾驶证工本费 10元/本（调换、遗失补领按同类证件收费）。",
        anchors=["驾驶证工本费 | 10元/本"],
        prefix="table__shaoxing_", extra={"city": "绍兴"}, must=["10元/本"],
    ),
    dict(
        id="colloquial_020", group="new15",
        question="南宁考个汽车科目一交多少考试费",
        gold_answer="汽车类（A1、A2、A3、B1、B2、C1、C2、C6）科目一收费标准为 100.00 元/人（摩托车类科目一为 75.00 元/人）。",
        anchors=["1、科目一 | 元/人 | 100.00"],
        prefix="table__nanning_", extra={"city": "南宁"}, must=["100.00"],
    ),
    dict(
        id="colloquial_021", group="new15",
        question="南宁考驾照第一次没过补考要钱不",
        gold_answer="第一次（首次）考试不合格免费，可免费补考一次；第二次及其以后补考按上述同类考试的收费标准收费。",
        anchors=["每一科目首次考试不合格者，可免费补考一次"],
        prefix="table__nanning_", extra={"city": "南宁"}, must=["第二次"],
    ),
    dict(
        id="colloquial_022", group="new15",
        question="C1驾照能不能开摩托",
        gold_answer="不能开普通摩托车。按准驾车型表，C1（小型汽车）准驾小型、微型载客汽车及轻型、微型载货汽车、轻型微型专项作业车，准予驾驶的其他准驾车型仅为 C2、C3、C4，不含摩托车（D、E 等）。",
        anchors=["小型、微型载客汽车以及轻型、微型载货汽车；轻型、微型专项作业车"],
        prefix="table__beijing_", extra={"city": "北京"}, must=["C2、C3、C4"],
    ),
    dict(
        id="colloquial_023", group="new15",
        question="电动车塑料件最多占多重比例",
        gold_answer="电动自行车使用的塑料总质量不应超过整车质量的5.5%。其中电池组外壳（含提手、把手）计入塑料质量，铅酸蓄电池模块/模组外壳不计入，导线绝缘层、轮胎、后视镜外壳等注2所列部件也不计入塑料质量。",
        anchors=["塑料的总质量不应超过整车质量的5.5%"],
        prefix="text__gb17761_2024__", extra={}, must=["5.5%", "不计入"],
    ),
    dict(
        id="colloquial_024", group="new15",
        question="开网约车要什么资格证",
        gold_answer="", anchors=None, prefix=None,
        extra={"note": "文档库中无网约车驾驶员/经营资格规定（库内检索“网约车”为 0 命中），应拒答"},
    ),
    dict(
        id="colloquial_025", group="new15",
        question="二手车过户要交多少增值税",
        gold_answer="", anchors=None, prefix=None,
        extra={"note": "文档库中无税收/增值税税率规定（库内检索“增值税”为 0 命中），应拒答"},
    ),
]


def _resolve(anchor: str, chunks: list[dict], prefix: str | None) -> str:
    matches = [c for c in chunks if anchor in c["content"] and (not prefix or c["chunk_id"].startswith(prefix))]
    if not matches:
        raise ValueError(f"锚点未命中（prefix={prefix}）：{anchor}")
    matches.sort(key=lambda c: len(c["content"]))
    return matches[0]["chunk_id"]


def build_items(chunks: list[dict], v1_items: list[dict]) -> list[dict]:
    by_id = {c["chunk_id"]: c for c in chunks}
    out = [dict(i) for i in v1_items]
    for spec in NEW_COLLOQUIAL_SPEC:
        qid = spec["id"]
        if spec["anchors"] is None:
            item = {
                "id": qid,
                "question": spec["question"],
                "type": "colloquial",
                "gold_answer": spec["gold_answer"],
                "gold_chunk_ids": [],
                "should_refuse": True,
                "colloquial": True,
                "colloquial_group": spec["group"],
                "source": "existing_probe" if spec["group"] == "probe10" else "v2_new",
                **spec["extra"],
            }
            out.append(item)
            continue
        per_prefix = spec.get("per_anchor_prefix") or [spec["prefix"]] * len(spec["anchors"])
        gold_ids: list[str] = []
        for anchor, pref in zip(spec["anchors"], per_prefix):
            cid = _resolve(anchor, chunks, pref)
            if cid not in gold_ids:
                gold_ids.append(cid)
        for req in spec.get("must", []):
            if not any(req in by_id[cid]["content"] for cid in gold_ids):
                raise AssertionError(f"{qid} gold 内容缺少校验片段 {req!r}：{gold_ids}")
        doc_ids = sorted({by_id[cid]["doc_id"] for cid in gold_ids})
        item = {
            "id": qid,
            "question": spec["question"],
            "type": "colloquial",
            "gold_answer": spec["gold_answer"],
            "gold_chunk_ids": gold_ids,
            "should_refuse": False,
            "colloquial": True,
            "colloquial_group": spec["group"],
            "source": "existing_probe" if spec["group"] == "probe10" else "v2_new",
            "doc_count": len(doc_ids),
            "gold_doc_ids": doc_ids,
            **spec["extra"],
        }
        out.append(item)
    return out


def verify(items: list[dict], chunks: list[dict]) -> None:
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids)), "评测集 id 重复"
    assert len(items) == 100, f"v2 总数应为 100，实际 {len(items)}"
    chunk_ids = {c["chunk_id"] for c in chunks}
    req = {"id", "question", "type", "gold_answer", "gold_chunk_ids", "should_refuse"}
    for it in items:
        assert req <= set(it), f"{it['id']} 缺必填字段"
        assert isinstance(it["should_refuse"], bool), f"{it['id']} should_refuse 非 bool"
        for cid in it["gold_chunk_ids"]:
            assert cid in chunk_ids, f"{it['id']} gold_chunk_id 不在当前索引块中：{cid}"
        if not it["should_refuse"]:
            assert it["gold_chunk_ids"], f"{it['id']} 非拒答缺 gold_chunk_ids"
        else:
            assert not it["gold_chunk_ids"], f"{it['id']} 拒答题不应带 gold_chunk_ids"


def main() -> int:
    ap = argparse.ArgumentParser(description="构建/校验评测集 v2（100 条）")
    ap.add_argument("--verify-only", action="store_true", help="只校验已有文件，不重写")
    args = ap.parse_args()
    s = get_settings()
    chunks = [json.loads(line) for line in (s.processed_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    v1_path = s.eval_dir / "eval_set_v1.json"
    v2_path = s.eval_dir / "eval_set.json"

    if args.verify_only:
        items = json.loads(v2_path.read_text(encoding="utf-8"))
        verify(items, chunks)
        v1_frozen = json.loads(v1_path.read_text(encoding="utf-8"))
        assert items[:75] == v1_frozen, "前 75 条与冻结 v1 不一致"
        print("v2 校验通过：100 条，前 75 条与 eval_set_v1.json 完全一致，锚点全部在库。")
        return 0

    if v1_path.exists():
        v1_items = json.loads(v1_path.read_text(encoding="utf-8"))
    else:
        # 首次运行：把当前 75 条原样冻结为 v1 基线
        current = json.loads(v2_path.read_text(encoding="utf-8"))
        assert len(current) == 75, f"首次冻结时预期当前 eval_set.json 为 75 条，实际 {len(current)}"
        v1_items = current
        v1_path.write_text(json.dumps(v1_items, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已冻结 v1 基线到 {v1_path}（{len(v1_items)} 条）")

    assert len(v1_items) == 75, f"v1 基线应为 75 条，实际 {len(v1_items)}"
    items = build_items(chunks, v1_items)
    assert items[:75] == v1_items
    verify(items, chunks)
    v2_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    counts = Counter(i["type"] for i in items)
    n_col = sum(1 for i in items if i.get("colloquial"))
    n_col_ref = sum(1 for i in items if i.get("colloquial") and i["should_refuse"])
    print(f"已写入 v2 评测集：{v2_path}（{len(items)} 条）")
    print("题型分布：", dict(counts))
    print(f"短口语共 {n_col} 条：探针 10 + 新造 15（其中应拒答 {n_col_ref} 条）；非拒答总数 {sum(1 for i in items if not i['should_refuse'])}")
    for it in items[75:]:
        print(f"  {it['id']} [{'REFUSE' if it['should_refuse'] else 'ANS'}] {it['question']} -> {it['gold_chunk_ids']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
