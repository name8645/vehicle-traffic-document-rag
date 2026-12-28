# -*- coding: utf-8 -*-
"""评测集构建脚本（方案书 §六）：从 data/processed/chunks.jsonl 反向造题并核对 gold_answer。

题型分层（共 75 条）：
  single_hop 20 / multi_hop 15 / table 15 / refuse 15 / scan 10
每条顶层字段：id, question, type, gold_answer, gold_chunk_ids, should_refuse
（另附 city / doc_count / table_file / source_type 等辅助字段，便于坏例分析）

做法：题目、gold_answer 与定位锚点（原文片段）人工核对后写入 QUESTIONS；
脚本在真实 chunk 中按锚点定位 gold_chunk_ids，锚点缺失会显式报错，避免造出「找不到依据」的假题。
地方收费表题目均带城市限定，避免不同城市口径冲突。

用法:
    D:/Anaconda3/python.exe scripts/make_eval_set.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.ingest.base import load_manifest  # noqa: E402

# (id, type, question, gold_answer, [锚点片段...], 额外字段)
QUESTIONS: list[dict] = [
    # ---------------- single_hop 20 ----------------
    {"id": "single_hop_001", "type": "single_hop", "question": "机动车驾驶证有效期分为哪几种？", "gold_answer": "分为六年、十年和长期。", "anchors": ["机动车驾驶证有效期分为六年、十年和长期"]},
    {"id": "single_hop_002", "type": "single_hop", "question": "机动车驾驶人的记分周期是多长？满分是多少分？", "gold_answer": "记分周期为十二个月，满分为12分。", "anchors": ["记分周期为十二个月，满分为12分"]},
    {"id": "single_hop_003", "type": "single_hop", "question": "道路交通安全违法行为一次记分的分值分为哪几档？", "gold_answer": "12分、9分、6分、3分、1分。", "anchors": ["一次记分的分值为12分、9分、6分、3分、1分"]},
    {"id": "single_hop_004", "type": "single_hop", "question": "机动车驾驶人在一个记分周期内累积记分满12分的，应当参加为期多少天的道路交通安全法律、法规和相关知识学习？", "gold_answer": "七天。", "anchors": ["应当参加为期七天的道路交通安全法律"]},
    {"id": "single_hop_005", "type": "single_hop", "question": "机动车驾驶人参加交通安全教育扣减记分，一个记分周期内累计最高扣减多少分？", "gold_answer": "最高扣减6分。", "anchors": ["在一个记分周期内累计最高扣减6分"]},
    {"id": "single_hop_006", "type": "single_hop", "question": "高速公路标明的最高车速和最低车速分别是多少？", "gold_answer": "最高车速不得超过每小时120公里，最低车速不得低于每小时60公里。", "anchors": ["最高车速不得超过每小时120 公里，最低车速不得低于每小时60 公里"]},
    {"id": "single_hop_007", "type": "single_hop", "question": "机动车驾驶人初次取得汽车类准驾车型后的实习期是多长？", "gold_answer": "12个月。", "anchors": ["初次取得汽车类准驾车型或者初次取得摩托车类准驾车型后的12个月为实习期"]},
    {"id": "single_hop_008", "type": "single_hop", "question": "在学习驾驶证明有效期内，科目二和科目三道路驾驶技能考试预约考试的次数分别不得超过几次？", "gold_answer": "分别不得超过五次。", "anchors": ["预约考试的次数分别不得超过五次"]},
    {"id": "single_hop_009", "type": "single_hop", "question": "已注册登记的机动车所有权发生转让的，现机动车所有人应当自机动车交付之日起多少日内申请转让登记？", "gold_answer": "三十日内。", "anchors": ["自机动车交付之日起三十日内向登记地车辆管理所申请转让登记"]},
    {"id": "single_hop_010", "type": "single_hop", "question": "机动车号牌灭失、丢失或者损毁申请补领、换领的，车辆管理所应当自受理之日起多少日内补发、换发号牌？", "gold_answer": "十五日内。", "anchors": ["自受理之日起十五日内补发、换发号牌"]},
    {"id": "single_hop_011", "type": "single_hop", "question": "机动车所有人可以在机动车检验有效期满前几个月内向车辆管理所申请检验合格标志？", "gold_answer": "有效期满前三个月内。", "anchors": ["检验有效期满前三个月内"]},
    {"id": "single_hop_012", "type": "single_hop", "question": "申请校车驾驶资格对年龄和驾驶经历有什么要求？", "gold_answer": "取得相应准驾车型驾驶证并具有三年以上驾驶经历，年龄在25周岁以上、不超过60周岁。", "anchors": ["年龄在25周岁以上、不超过60周岁"]},
    {"id": "single_hop_013", "type": "single_hop", "question": "交通技术监控设备收集违法行为记录资料后多少日内应当进行审核？", "gold_answer": "五日内审核，经审核无误后录入道路交通违法信息管理系统。", "anchors": ["收集违法行为记录资料后五日内"]},
    {"id": "single_hop_014", "type": "single_hop", "question": "对扣留的车辆，公安机关交通管理部门核实的时间一般不得超过多少日？经批准可以延长至多少日？", "gold_answer": "一般不得超过十日；经批准可以延长至十五日。", "anchors": ["核实的时间不得超过十日"]},
    {"id": "single_hop_015", "type": "single_hop", "question": "GB 17761—2024 规定电动自行车使用的塑料总质量不应超过整车质量的百分之多少？", "gold_answer": "不应超过整车质量的5.5%。", "anchors": ["塑料的总质量不应超过整车质量的5.5%"]},
    {"id": "single_hop_016", "type": "single_hop", "question": "GB 17761—2024 对电动自行车电池组标示的标称电压上限是多少？", "gold_answer": "标示值不应超过48V。", "anchors": ["标示值不应超过48V"]},
    {"id": "single_hop_017", "type": "single_hop", "question": "GB 17761—2024 规定电动自行车电动机的输出功率应小于或等于多少瓦？", "gold_answer": "应小于或等于400W。", "anchors": ["输出功率,应小于或等于400 W"]},
    {"id": "single_hop_018", "type": "single_hop", "question": "《道路交通安全法》规定的对道路交通安全违法行为的处罚种类包括哪些？", "gold_answer": "警告、罚款、暂扣或者吊销机动车驾驶证、拘留。", "anchors": ["处罚种类包括：警告、罚款、暂扣或者吊销机动车驾驶证、拘留"]},
    {"id": "single_hop_019", "type": "single_hop", "question": "广州市公安局交管支队车辆管理大队公告中，何锦抄等多少名驾驶人因逾期未提交身体条件证明被注销机动车驾驶证？", "gold_answer": "431名。", "anchors": ["何锦抄等431名驾驶人"]},
    {"id": "single_hop_020", "type": "single_hop", "question": "呼和浩特市2025年9月1日前购买的电动自行车办理登记上牌的截止日期是哪天？", "gold_answer": "2025年11月30日（含当日）。", "anchors": ["截止日期为2025年11月30日"]},
    # ---------------- multi_hop 15 ----------------
    {"id": "multi_hop_001", "type": "multi_hop", "question": "记分周期多长、满分多少分？一个记分周期内累积记分满12分后应当参加多长时间的学习？", "gold_answer": "记分周期十二个月、满分12分；累积记满12分应参加为期七天的道路交通安全法律、法规和相关知识学习。", "anchors": ["记分周期为十二个月，满分为12分", "应当参加为期七天的道路交通安全法律"]},
    {"id": "multi_hop_002", "type": "multi_hop", "question": "《机动车驾驶证申领和使用规定》和《校车安全管理条例》对校车驾驶人的记分周期记录分别有什么要求？", "gold_answer": "162号令要求最近连续三个记分周期内没有被记满12分记录；《校车安全管理条例》要求最近连续3个记分周期内没有被记满分记录。", "anchors": ["最近连续三个记分周期内没有被记满12分记录", "最近连续3个记分周期内没有被记满分记录"]},
    {"id": "multi_hop_003", "type": "multi_hop", "question": "赤峰市和呼和浩特市对2025年9月1日前购买的电动自行车登记上牌时间要求分别是什么？", "gold_answer": "赤峰要求未取得号牌的应在2025年11月30日前办理登记；呼和浩特截止日期为2025年11月30日（含当日）。", "anchors": ["应当在11月", "截止日期为2025年11月30日"]},
    {"id": "multi_hop_004", "type": "multi_hop", "question": "机动车驾驶证有效期分为哪几种？《机动车驾驶证业务工作规范》中车辆管理所办理的换证业务包括哪些情形？", "gold_answer": "驾驶证有效期分为六年、十年和长期；换证业务包括有效期满换证、达到规定年龄换证、自愿降低准驾车型换证、驾驶人信息发生变化换证、驾驶证损毁换证和因身体条件变化降低准驾车型换证。", "anchors": ["机动车驾驶证有效期分为六年、十年和长期", "有效期满换证、达到规定年龄换证"]},
    {"id": "multi_hop_005", "type": "multi_hop", "question": "机动车驾驶人一个记分周期内累积记分满12分应参加多久学习？满12分后三十日内拒不参加学习、考试的有什么后果？", "gold_answer": "应参加为期七天的学习；拒不参加学习、考试的，由公安机关交通管理部门公告其机动车驾驶证停止使用。", "anchors": ["应当参加为期七天的道路交通安全法律", "公告其机动车驾驶证停止使用"]},
    {"id": "multi_hop_006", "type": "multi_hop", "question": "当事人对道路交通事故认定有异议的，申请复核的期限是多少日？上一级公安机关交通管理部门作出复核结论的期限是多少日？", "gold_answer": "自道路交通事故认定书送达之日起三日内提出书面复核申请；上一级公安机关交通管理部门自受理复核申请之日起三十日内作出复核结论。", "anchors": ["送达之日起三日内提出书面复核申请", "自受理复核申请之日起三十日内"]},
    {"id": "multi_hop_007", "type": "multi_hop", "question": "当事人申请公安机关交通管理部门调解损害赔偿的期限是多少日？参加损害赔偿调解的人员每方不得超过几人？", "gold_answer": "自收到道路交通事故认定书等之日起十日内一致书面申请；参加损害赔偿调解的人员每方不得超过三人。", "anchors": ["收到道路交通事故认定书", "每方不得超过三人"]},
    {"id": "multi_hop_008", "type": "multi_hop", "question": "从事报废机动车回收活动应向哪个部门申请资质认定？机动车所有人办理报废注销登记时应向谁交售机动车？", "gold_answer": "向省、自治区、直辖市人民政府负责报废机动车回收管理的部门提出申请；办理注销登记时应向报废机动车回收企业交售机动车。", "anchors": ["向省、自治区、直辖市人民政府负责报废机动车回收管理的部门提出申请", "向报废机动车回收企业交售机动车"]},
    {"id": "multi_hop_009", "type": "multi_hop", "question": "《道路交通安全法》规定对累积记分达到规定分值的驾驶人如何处理？《记分管理办法》规定满12分后学习期限是多久？", "gold_answer": "扣留机动车驾驶证，进行道路交通安全法律、法规教育，重新考试，考试合格的发还驾驶证；满12分的应参加为期七天的学习。", "anchors": ["重新考试；考试合格的，发还其机动车驾驶证", "应当参加为期七天的道路交通安全法律"]},
    {"id": "multi_hop_010", "type": "multi_hop", "question": "GB 17761—2024 对电动自行车最高设计车速和塑料总质量占比分别有什么要求？", "gold_answer": "最高设计车速不超过25km/h；塑料总质量不应超过整车质量的5.5%。", "anchors": ["最高设计车速是否超过25km/h", "塑料的总质量不应超过整车质量的5.5%"]},
    {"id": "multi_hop_011", "type": "multi_hop", "question": "福州市通告中，C1、C3准驾车型科目二考试内容是什么？科目三考试里程要求不少于多少公里？", "gold_answer": "科目二考倒车入库、坡道定点停车和起步、侧方停车、曲线行驶、直角转弯；科目三考试里程不少于3公里。", "anchors": ["倒车入库、坡道定点停车和起步、侧方停车、曲线行驶、直角转弯", "不少于 3 公里"]},
    {"id": "multi_hop_012", "type": "multi_hop", "question": "申请小型汽车准驾车型驾驶证的最低年龄是多少？年龄在70周岁以上的驾驶人身体条件证明提交有什么要求？", "gold_answer": "小型汽车准驾车型18周岁以上；70周岁以上驾驶人在一个记分周期结束后一年内未提交身体条件证明的，将被注销驾驶证。", "anchors": ["在18周岁以上", "年龄在70周岁以上，在一个记分周期结束后一年内未提交身体条件证明的"]},
    {"id": "multi_hop_013", "type": "multi_hop", "question": "《校车安全管理条例》和《机动车登记规定》分别对校车安全技术检验周期作了什么规定？", "gold_answer": "校车应当每半年进行一次机动车安全技术检验；专用校车自注册登记之日起每半年进行一次安全技术检验。", "anchors": ["校车应当每半年进行一次机动车安全技术检验", "专用校车应当自注册登记之日起每半年"]},
    {"id": "multi_hop_014", "type": "multi_hop", "question": "机动车驾驶人满分学习共几天？其中现场学习和网络学习的天数有什么要求？", "gold_answer": "满分学习为期七天；现场学习、网络学习天数累计不得少于五天，其中现场学习的天数不得少于二天。", "anchors": ["应当参加为期七天的道路交通安全法律", "现场学习的天数不得少于二天"]},
    {"id": "multi_hop_015", "type": "multi_hop", "question": "交强险条例规定保险公司在哪些情形下垫付抢救费用并有权追偿？道路交通事故社会救助基金在哪些情形下先行垫付？", "gold_answer": "驾驶人未取得驾驶资格或者醉酒、被保险机动车被盗抢期间肇事、被保险人故意制造道路交通事故的，保险公司垫付抢救费用并有权追偿；抢救费用超过责任限额、肇事机动车未参加交强险、机动车肇事后逃逸的，由救助基金先行垫付。", "anchors": ["驾驶人未取得驾驶资格或者醉酒的", "抢救费用超过机动车交通事故责任强制保险责任限额的"]},
    # ---------------- table 15 ----------------
    {"id": "table_001", "type": "table", "question": "北京市准驾车型及代号表中，代号 A1 对应的准驾车型和准驾车辆是什么？", "gold_answer": "大型客车，准驾车辆为大型载客汽车。", "anchors": ["大型客车 | A1 | 大型载客汽车"], "city": "北京"},
    {"id": "table_002", "type": "table", "question": "北京市准驾车型及代号表中，代号 C6 的准驾车型名称及其准驾车辆是什么？", "gold_answer": "轻型牵引挂车，准驾车辆为总质量小于（不包含等于）4500kg的汽车列车。", "anchors": ["轻型牵引挂车 | C6 | 总质量小于（不包含等于）4500kg的汽车列车"], "city": "北京"},
    {"id": "table_003", "type": "table", "question": "福州市通告中，A1、A2、A3、B1、B2 准驾车型科目三道路驾驶技能考试里程要求不少于多少公里？", "gold_answer": "不少于10公里；其中初次申领A3、B2准驾车型的，白天考试里程不少于5公里，夜间考试里程不少于3公里。", "anchors": ["不少于 10 公里"], "city": "福州"},
    {"id": "table_004", "type": "table", "question": "福州市通告中，A1、A2、A3、B1、B2 准驾车型科目二考试内容包括哪些项目？", "gold_answer": "桩考、坡道定点停车和起步、侧方停车、通过单边桥、曲线行驶、直角转弯、通过限宽门、窄路掉头，以及模拟高速公路、连续急弯山区路、隧道、雨（雾）天、湿滑路、紧急情况处置。", "anchors": ["桩考、坡道定点停车和起步、侧方停车、通过单边桥、曲线行驶、直角转弯、通过限宽门"], "city": "福州"},
    {"id": "table_005", "type": "table", "question": "福州市通告中，A1、A2、A3、B1、B2 准驾车型科目三道路驾驶技能考试项目包括哪些？", "gold_answer": "上车准备、起步、直线行驶、加减挡位操作、变更车道、靠边停车、直行通过路口、路口左转弯、路口右转弯、通过人行横道线、通过学校区域、通过公共汽车站、会车、超车、掉头、夜间行驶。", "anchors": ["上车准备、起步、直线行驶、加减挡位操作、变更车道、靠边停车"], "city": "福州"},
    {"id": "table_006", "type": "table", "question": "福州市通告的准驾车型表中，代号 C1 准予驾驶的其他准驾车型包括哪些？", "gold_answer": "C2、C3、C4。", "anchors": ["小型汽车 | C1 | 小型、微型载客汽车"], "city": "福州"},
    {"id": "table_007", "type": "table", "question": "绍兴市车辆管理所收费目录中，汽车号牌（反光）的收费标准是多少元/副？", "gold_answer": "100元/副。", "anchors": ["汽车号牌：反光100元/副"], "city": "绍兴"},
    {"id": "table_008", "type": "table", "question": "绍兴市车辆管理所收费目录中，汽车驾驶人科目二场地驾驶技能考试收费标准是多少元/人次？", "gold_answer": "180元/人次。", "anchors": ["科目二 场地驾驶技能 | 180元/人次"], "city": "绍兴"},
    {"id": "table_009", "type": "table", "question": "南宁市收费公示中，汽车反光号牌的收费标准是多少元/副？", "gold_answer": "100元/副。", "anchors": ["1、汽车反光号牌 | 元/副 | 100.00"], "city": "南宁"},
    {"id": "table_010", "type": "table", "question": "南宁市收费公示中，电动自行车牌证收费合计多少元/辆？其中号牌工本费和行驶证工本费各是多少？", "gold_answer": "电动自行车牌证收费10元/辆，其中号牌（含临时号牌）工本费8元/块，行驶证工本费2元/本（个）。", "anchors": ["1、电动自行车牌证收费 | 元/辆 | 10.00"], "city": "南宁"},
    {"id": "table_011", "type": "table", "question": "昆明市车辆管理所收费项目中，机动车行驶证工本费的收费标准是多少元/本？", "gold_answer": "10元/本。", "anchors": ["机动车行驶证工本费 | 元/本 | 10 | 发改价格[2017]1186号"], "city": "昆明"},
    {"id": "table_012", "type": "table", "question": "昆明市车辆管理所收费项目中，汽车（含轮式自行机械车）道路驾驶考试费（科目三）是多少元/人次？", "gold_answer": "270元/人次。", "anchors": ["汽车（含轮式自行机械车）道路驾驶考试费（科目三） | 元/人次 | 270"], "city": "昆明"},
    {"id": "table_013", "type": "table", "question": "济源市公安交通管理收费项目中，汽车年度检测检验（含移动检测）的收费标准是多少元/次？", "gold_answer": "100元/次（人工检测减半收费，第一次检验不合格的机动车复检不得收费）。", "anchors": ["汽车年度检测检验（含移动检测） | 次 | 100"], "city": "济源"},
    {"id": "table_014", "type": "table", "question": "济源市公安交通管理收费项目中，申请C型驾照实际道路驾驶（道路驾驶技能考试）收费标准是多少元/人次？", "gold_answer": "150元/人次。", "anchors": ["申请C型驾照 |  | 150"], "city": "济源"},
    {"id": "table_015", "type": "table", "question": "济源市公安交通管理收费项目中，单独补发安装号牌架时，铁质号牌架和铝合金号牌架每只分别收费多少元？", "gold_answer": "铁质号牌架及同类产品每只5元，铝合金号牌架及同类产品每只10元。", "anchors": ["铁质号牌架及同类产品每只5元，铝合金号牌架及同类产品每只10元"], "city": "济源"},
    # ---------------- refuse 15（文档库中不存在依据） ----------------
    {"id": "refuse_001", "type": "refuse", "question": "深圳市电动自行车登记上牌需要哪些材料？", "gold_answer": "", "anchors": []},
    {"id": "refuse_002", "type": "refuse", "question": "2026年新能源汽车购置税减免政策的具体标准是什么？", "gold_answer": "", "anchors": []},
    {"id": "refuse_003", "type": "refuse", "question": "杭州市小客车车牌摇号的中签率是多少？", "gold_answer": "", "anchors": []},
    {"id": "refuse_004", "type": "refuse", "question": "成都市摩托车在市区限行的具体时间和区域是什么？", "gold_answer": "", "anchors": []},
    {"id": "refuse_005", "type": "refuse", "question": "机动车交通事故责任强制保险的责任限额具体是多少万元？", "gold_answer": "", "anchors": []},
    {"id": "refuse_006", "type": "refuse", "question": "机动车驾驶人科目一考试题库共有多少道题？", "gold_answer": "", "anchors": []},
    {"id": "refuse_007", "type": "refuse", "question": "驾校C1培训班的收费标准是多少元？", "gold_answer": "", "anchors": []},
    {"id": "refuse_008", "type": "refuse", "question": "特斯拉FSD完全自动驾驶功能在中国道路发生事故时如何划分责任？", "gold_answer": "", "anchors": []},
    {"id": "refuse_009", "type": "refuse", "question": "民用无人机实名登记的流程是什么？", "gold_answer": "", "anchors": []},
    {"id": "refuse_010", "type": "refuse", "question": "北京市小客车指标配置的年度配额是多少？", "gold_answer": "", "anchors": []},
    {"id": "refuse_011", "type": "refuse", "question": "海口市电动自行车登记上牌的时间安排是什么？", "gold_answer": "", "anchors": []},
    {"id": "refuse_012", "type": "refuse", "question": "南京市机动车号牌工本费的收费标准是多少？", "gold_answer": "", "anchors": []},
    {"id": "refuse_013", "type": "refuse", "question": "西安市驾校科目二考场预约需要提前几天？", "gold_answer": "", "anchors": []},
    {"id": "refuse_014", "type": "refuse", "question": "机动车驾驶证自学直考车辆改装的具体技术标准是什么？", "gold_answer": "", "anchors": []},
    {"id": "refuse_015", "type": "refuse", "question": "上海市新能源汽车专用牌照额度如何申请？", "gold_answer": "", "anchors": []},
    # ---------------- scan 10（答案仅存于扫描件 OCR 文本） ----------------
    {"id": "scan_001", "type": "scan", "question": "当事人对道路交通事故认定有异议的，可以自道路交通事故认定书送达之日起多少日内提出书面复核申请？", "gold_answer": "三日内提出书面复核申请；同一事故的复核以一次为限。", "anchors": ["送达之日起三日内提出书面复核申请"]},
    {"id": "scan_002", "type": "scan", "question": "上一级公安机关交通管理部门自受理复核申请之日起多少日内作出复核结论？", "gold_answer": "三十日内。", "anchors": ["自受理复核申请之日起三十日内"]},
    {"id": "scan_003", "type": "scan", "question": "道路交通事故检验、鉴定完成的期限一般不得超过多少日？经批准最长不得超过多少日？", "gold_answer": "确定的期限不得超过三十日；经批准最长不得超过六十日。", "anchors": ["确定的期限不得超过三十日"]},
    {"id": "scan_004", "type": "scan", "question": "哪些道路交通事故可以适用简易程序处理？", "gold_answer": "财产损失事故，以及受伤当事人伤势轻微、各方当事人一致同意适用简易程序处理的伤人事故（有交通肇事、危险驾驶犯罪嫌疑的除外）。", "anchors": ["受伤当事人伤势轻微，各方当事人一致同意适用简易程序处理的伤人事故"]},
    {"id": "scan_005", "type": "scan", "question": "除简易程序外，交通警察调查道路交通事故时不得少于几人？", "gold_answer": "不得少于二人。", "anchors": ["交通警察不得少于二人"]},
    {"id": "scan_006", "type": "scan", "question": "机动车交通事故责任强制保险的保险期间一般为多久？", "gold_answer": "1年。", "anchors": ["保险期间为1年"]},
    {"id": "scan_007", "type": "scan", "question": "投保人对重要事项未履行如实告知义务的，保险公司解除合同前应书面通知，投保人应当自收到通知之日起几日内履行如实告知义务？", "gold_answer": "5日内。", "anchors": ["自收到通知之日起5日内履行如实告知义务"]},
    {"id": "scan_008", "type": "scan", "question": "《校车安全管理条例》所称校车是指什么车辆？", "gold_answer": "依照本条例取得使用许可，用于接送接受义务教育的学生上下学的7座以上的载客汽车。", "anchors": ["用于接送接受义务教育的学生上下学的7座以上的载客汽车"]},
    {"id": "scan_009", "type": "scan", "question": "《校车安全管理条例》规定校车应当多久进行一次机动车安全技术检验？", "gold_answer": "每半年一次。", "anchors": ["校车应当每半年进行一次机动车安全技术检验"]},
    {"id": "scan_010", "type": "scan", "question": "《报废机动车回收管理办法》自何时起施行？", "gold_answer": "自2019年6月1日起施行。", "anchors": ["自2019年6月1日起施行"]},
]


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="构建 v1 75 条评测集（默认写冻结基线 eval_set_v1.json，不覆盖 v2）")
    ap.add_argument("--out", default="", help="输出路径（默认 data/eval/eval_set_v1.json）")
    args = ap.parse_args()
    settings = get_settings()
    chunks_path = settings.processed_dir / "chunks.jsonl"
    if not chunks_path.exists():
        print(f"缺少 {chunks_path}，先运行 scripts/run_ingest.py")
        return 1
    chunks = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest = {d.doc_id: d for d in load_manifest()}
    by_id = {c["chunk_id"]: c for c in chunks}

    items: list[dict] = []
    missing: list[str] = []
    for q in QUESTIONS:
        anchors = q.get("anchors", [])
        gold_ids: list[str] = []
        if not q["type"] == "refuse":
            for anchor in anchors:
                matches = [c for c in chunks if anchor in c["content"]]
                if not matches:
                    missing.append(f"{q['id']}: 锚点未命中 -> {anchor}")
                    continue
                # 命中多个时优先取更短（更具体）的 chunk
                matches.sort(key=lambda c: len(c["content"]))
                gold_ids.append(matches[0]["chunk_id"])
        should_refuse = q["type"] == "refuse"
        item = {
            "id": q["id"],
            "question": q["question"],
            "type": q["type"],
            "gold_answer": q["gold_answer"],
            "gold_chunk_ids": gold_ids,
            "should_refuse": should_refuse,
        }
        if q.get("city"):
            item["city"] = q["city"]
        if should_refuse:
            item["note"] = "文档库中无依据，应拒答"
        else:
            doc_ids = sorted({by_id[cid]["doc_id"] for cid in gold_ids if cid in by_id})
            item["doc_count"] = len(doc_ids)
            item["gold_doc_ids"] = doc_ids
            if q["type"] == "table":
                item["table_file"] = manifest[doc_ids[0]].file if doc_ids and doc_ids[0] in manifest else ""
            if q["type"] == "scan":
                item["source_type"] = "scan"
        items.append(item)

    if missing:
        print("以下锚点未命中，请校对：")
        for m in missing:
            print("  -", m)
        return 1

    # 自检：字段与分层数量
    counts = Counter(i["type"] for i in items)
    assert len({i["id"] for i in items}) == len(items)
    assert all(i["gold_chunk_ids"] for i in items if not i["should_refuse"])
    for i in items:
        for cid in i["gold_chunk_ids"]:
            assert cid in by_id, cid

    out = Path(args.out) if args.out else (settings.eval_dir / "eval_set_v1.json")
    out.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"评测集已写入 {out}")
    print("题型分布：", dict(counts), "总计：", len(items))
    # 多跳题自检：gold chunk 数 >= 2
    for i in items:
        if i["type"] == "multi_hop" and len(set(i["gold_chunk_ids"])) < 2:
            print(f"  [warn] {i['id']} 多跳题仅命中 {len(set(i['gold_chunk_ids']))} 个 chunk")
    return 0


if __name__ == "__main__":
    sys.exit(main())
