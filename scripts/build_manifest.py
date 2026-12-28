# -*- coding: utf-8 -*-
"""
扫描 data/raw 下的数据文件，统计页数/字符数/表格数，生成 data/raw/sources.csv。
若再次采集，只需更新下方 META 中的条目后重跑本脚本。

用法:
    D:/Anaconda3/python.exe scripts/build_manifest.py
"""
import csv
import os

import pymupdf
from bs4 import BeautifulSoup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(RAW, "sources.csv")
COLLECTED_AT = "2026-12-24"

# file(相对 data/raw) -> 元信息
META = [
    # ---------------- 纯文本 PDF ----------------
    dict(
        file="text/daojiaofa.pdf",
        title="中华人民共和国道路交通安全法（2021年第三次修正）",
        type="text",
        purpose="主干语料：上位法，通行规则与法律责任总纲",
        source_url="https://www.masbwq.gov.cn/xxgk/download/?mod=site_attach&_id=629ea36c886688892b8b45ef",
        source_org="马鞍山市人民政府网（转载全国人大法律文本）",
        notes="官方页面附件 PDF，14 页，含文本层",
    ),
    dict(
        file="text/daojiaofa_shishi_tiaoli.pdf",
        title="中华人民共和国道路交通安全法实施条例",
        type="text",
        purpose="主干语料：车辆登记、驾驶许可、通行与事故处理细则",
        source_url="https://xzfg.moj.gov.cn/law/download?LawID=75&type=pdf",
        source_org="司法部 国家行政法规库",
        notes="官方 PDF 下载接口（LawID=75），36 页",
    ),
    dict(
        file="text/162_mps.pdf",
        title="机动车驾驶证申领和使用规定（公安部令第162号）",
        type="text",
        purpose="主干语料：驾驶证申领条件、考试内容、换证/审验/校车驾驶人管理",
        source_url="https://gaj.zhanjiang.gov.cn/attachment/0/83/83725/1560448.pdf",
        source_org="湛江市公安局（公安部令转载附件）",
        notes="网页打印型 PDF，首页与页脚含站点导航噪声，待清洗",
    ),
    dict(
        file="text/164_mps.pdf",
        title="机动车登记规定（公安部令第164号）",
        type="text",
        purpose="主干语料：注册/变更/转让/抵押/注销登记与牌证核发",
        source_url="https://gdga.gd.gov.cn/attachment/0/478/478132/3740258.pdf",
        source_org="广东省公安厅",
        notes="网页打印型 PDF，含站点导航噪声",
    ),
    dict(
        file="text/163_jifen.pdf",
        title="道路交通安全违法行为记分管理办法（公安部令第163号）",
        type="text",
        purpose="主干语料：记分分值（12/9/6/3/1分）、满分处理、记分减免",
        source_url="https://gdga.gd.gov.cn/attachment/0/478/478131/3740257.pdf",
        source_org="广东省公安厅",
        notes="网页打印型 PDF，含站点导航噪声",
    ),
    dict(
        file="text/157_chengxu.pdf",
        title="道路交通安全违法行为处理程序规定（公安部令第157号，2020年修正）",
        type="text",
        purpose="主干语料：违法处理程序、交通技术监控、行政强制措施",
        source_url="https://gdga.gd.gov.cn/attachment/0/412/412620/2977616.pdf",
        source_org="广东省公安厅",
        notes="官方 PDF 附件",
    ),
    dict(
        file="text/gb17761_2024.pdf",
        title="电动自行车安全技术规范（GB 17761—2024）",
        type="text",
        purpose="主干语料 + 参数表：整车质量、塑料占比、北斗定位、防篡改等强制指标",
        source_url="https://gxt.hebei.gov.cn/hbgyhxxht/zcfg30/gnzc/2025042121422713642/2025011509364118276.pdf",
        source_org="河北省工业和信息化厅（国家标准全文公开系统版本）",
        notes="强制性国家标准 PDF，43 页，含多项技术参数表",
    ),
    # ---------------- 扫描件 PDF ----------------
    dict(
        file="scan/146_shigu.pdf",
        title="道路交通事故处理程序规定（公安部令第146号）",
        type="scan",
        purpose="多模态解析证据：真实扫描件，事故报警受案、现场调查、责任认定、复核",
        source_url="https://gat.hunan.gov.cn/attach/0/1710261122071095806.pdf",
        source_org="湖南省公安厅（政策文件附件）",
        notes="真实扫描件：纯图像 PDF，无文本层（PyMuPDF 可提取字符为 0），40 页",
    ),
    dict(
        file="scan/jiaoqiangxian_scan.pdf",
        title="机动车交通事故责任强制保险条例（扫描副本）",
        type="scan",
        purpose="多模态解析证据：交强险投保、赔偿、费率与费率浮动",
        source_url="https://xzfg.moj.gov.cn/law/download?LawID=162&type=pdf",
        source_org="司法部 国家行政法规库（原文本由官方 PDF 渲染退化）",
        notes="扫描模拟件：官方 PDF 经 scripts/make_scan_copies.py 渲染为灰度图+旋转/噪声/JPEG 压缩，无文本层",
    ),
    dict(
        file="scan/xiaoche_scan.pdf",
        title="校车安全管理条例（扫描副本）",
        type="scan",
        purpose="多模态解析证据：校车使用许可、校车驾驶人条件、通行规则、法律责任",
        source_url="https://www.fzcl.gov.cn/xjwz/zwgk/zfxxgkzdgz/jy/xyaq/201910/P020191028403477219484.pdf",
        source_org="福州市长乐区人民政府（原文本由官方 PDF 渲染退化）",
        notes="扫描模拟件：官方 PDF 经 scripts/make_scan_copies.py 退化生成，无文本层",
    ),
    dict(
        file="scan/baofei_huishou_scan.pdf",
        title="报废机动车回收管理办法（国务院令第715号，扫描副本）",
        type="scan",
        purpose="多模态解析证据：报废机动车回收、五大总成与注销登记",
        source_url="https://www.benxi.gov.cn/Upload/main/InfoPublicity/PublicInformation/File/2019/05/10/%E6%8A%A5%E5%BA%9F%E6%9C%BA%E5%8A%A8%E8%BD%A6%E5%9B%9E%E6%94%B6%E7%AE%A1%E7%90%86%E5%8A%9E%E6%B3%95.pdf",
        source_url_show="https://www.benxi.gov.cn/Upload/main/InfoPublicity/PublicInformation/File/2019/05/10/报废机动车回收管理办法.pdf",
        source_org="本溪市人民政府（原文本由官方 PDF 渲染退化）",
        notes="扫描模拟件：官方 PDF 经 scripts/make_scan_copies.py 退化生成，无文本层",
    ),
    # ---------------- 含表格文档（HTML） ----------------
    dict(
        file="table/beijing_zhunjia_chexing.html",
        title="准驾车型及代号（北京市交管局办事指南）",
        type="table",
        purpose="表格抽取证据：17 类准驾车型 / 代号 / 准驾车辆 / 可驾驶的其他车型对照",
        source_url="https://jtgl.beijing.gov.cn/jgj/93950/bszn/117864/index.html",
        source_org="北京市公安局公安交通管理局",
        notes="HTML 表格页（1 张表，17 行）",
    ),
    dict(
        file="table/fuzhou_kaoshi_neirong.html",
        title="机动车驾驶人考试内容与合格标准（福州交警交管动态）",
        type="table",
        purpose="表格抽取证据：分车型科目二/科目三考试项目、合格标准与记分规则",
        source_url="https://gaj.fuzhou.gov.cn/jwxx/ztlm/rjzc/jgdt/202403/t20240305_4786675.htm",
        source_org="福州市公安局",
        notes="HTML 表格页（4 张表）",
    ),
    dict(
        file="table/shaoxing_cheguansuo_shoufei.html",
        title="绍兴市公安局交管支队车辆管理所事业性收费目录清单",
        type="table",
        purpose="表格抽取证据：号牌、行驶证、驾驶证、考试费等收费项目与标准",
        source_url="https://ga.sx.gov.cn/col/col1229503730/art/2025/art_f0111cc020fd46ee841c5efe9bba7d48.html",
        source_org="绍兴市公安局",
        notes="HTML 表格页（5 张表）",
    ),
    dict(
        file="table/nanning_jiaojing_shoufei.html",
        title="南宁市公安局交通警察支队行政事业性收费公示",
        type="table",
        purpose="表格抽取证据：牌证工本费、驾驶许可考试费、电动自行车牌证费",
        source_url="https://gaj.nanning.gov.cn/xxgk/zwgk/czxx/qtczxx/t6520906.html",
        source_org="南宁市公安局",
        notes="HTML 表格页（1 张表）",
    ),
    dict(
        file="table/kunming_cheguansuo_shoufei.html",
        title="昆明市公安局车辆管理所行政事业性收费项目",
        type="table",
        purpose="表格抽取证据：收费项目、计费单位、标准与收费依据文号",
        source_url="https://gaj.km.gov.cn/c/2025-12-26/4772672.shtml",
        source_org="昆明市公安局",
        notes="HTML 表格页（2 张表）",
    ),
    dict(
        file="table/jiyuan_jiaoguan_shoufei.html",
        title="公安交通管理收费项目及标准（济源）",
        type="table",
        purpose="表格抽取证据：证照费、机动车安全检验费、驾驶员管理收费",
        source_url="https://gaj.jiyuan.gov.cn/14190/15132/19029/t723218.html",
        source_org="济源产城融合示范区公安局",
        notes="HTML 表格页（3 张表）",
    ),
    # ---------------- 网页 HTML（公告 / 规范） ----------------
    dict(
        file="web/shanghai_jiashizheng_yewu_guifan.html",
        title="机动车驾驶证业务工作规范（公交管〔2022〕73号）",
        type="web",
        purpose="覆盖面：车管所岗位设置、初次申领/增驾/换证/审验业务流程与审核材料",
        source_url="https://gaj.sh.gov.cn/shga/wzXxfbGj/detail?pa=1b89c2c9c1e7a00e75f273a780304db7d452c31ff8d86fedeaa53713f5d7bba64b09dcf339c0563f42e7c5afb7be7d93f89cd8d0bb43e938",
        source_org="上海市公安局",
        notes="长文本规章网页（约 4.1 万字），正文无表格",
    ),
    dict(
        file="web/shanghai_dengji_gongzuo_guifan.html",
        title="机动车登记工作规范（公交管〔2022〕75号）",
        type="web",
        purpose="覆盖面：注册/变更/转让/抵押/注销登记流程、机动车查验、牌证发放",
        source_url="https://gaj.sh.gov.cn/shga/wzXxfbGj/detail?pa=1b89c2c9c1e7a00e75f273a780304db7d452c31ff8d86fedeaa53713f5d7bba6c53e59fcd35a3acd1722082bf4285349f89cd8d0bb43e938",
        source_org="上海市公安局",
        notes="长文本规章网页（约 3.6 万字），正文无表格",
    ),
    dict(
        file="web/guangzhou_zhuxiao_gonggao.html",
        title="车辆管理大队关于何锦抄等驾驶证作废的公告",
        type="web",
        purpose="覆盖面：地方车管所公告类短文书（含人名列表附件引用）",
        source_url="https://gaj.gz.gov.cn/zwdt/tzgg/content/post_11159482.html",
        source_org="广州市公安局",
        notes="短公告页，正文约 700 字",
    ),
    dict(
        file="web/huhehaote_dianzixing_che_tonggao.html",
        title="关于不符合国家强制性规定的电动自行车办理登记上牌的通告（呼和浩特）",
        type="web",
        purpose="覆盖面：电动自行车过渡期号牌、登记材料、网点与处罚口径",
        source_url="https://gaj.huhhot.gov.cn/gaj_jmhd/jffb/202511/t20251103_1946458.html",
        source_org="呼和浩特市公安局车辆和驾驶人管理所",
        notes="地方通告，含网点列表文本",
    ),
    dict(
        file="web/chifeng_dianzixing_che_dengji.html",
        title="关于开展电动自行车登记的通告（赤峰）",
        type="web",
        purpose="覆盖面：电动自行车登记时间、车型范围、材料、法律责任与过渡期号牌",
        source_url="http://gaj.chifeng.gov.cn/zzllms/zzllmstzgg/202508/t20250827_2646966.html",
        source_org="赤峰市公安局交通管理支队",
        notes="地方通告，正文约 2000 字",
    ),
]


def pdf_stats(path):
    doc = pymupdf.open(path)
    chars = sum(len(p.get_text()) for p in doc)
    pages = doc.page_count
    images = sum(len(p.get_images()) for p in doc)
    doc.close()
    return pages, chars, images


def html_stats(path):
    soup = BeautifulSoup(open(path, encoding="utf-8", errors="ignore").read(), "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(" ", strip=True)
    tables = len(soup.find_all("table"))
    return 1, len(text), tables


def main():
    rows = []
    for m in META:
        abs_path = os.path.join(RAW, m["file"].replace("/", os.sep))
        if not os.path.exists(abs_path):
            print(f"[missing] {m['file']}")
            continue
        if m["file"].endswith(".pdf"):
            pages, chars, images = pdf_stats(abs_path)
            tables = ""
        else:
            pages, chars, tables = html_stats(abs_path)
            images = ""
        rows.append({
            "file": m["file"],
            "title": m["title"],
            "type": m["type"],
            "pages": pages,
            "purpose": m["purpose"],
            "source_url": m.get("source_url_show") or m["source_url"],
            "source_org": m["source_org"],
            "text_chars": chars,
            "tables": tables,
            "images": images,
            "notes": m["notes"],
            "collected_at": COLLECTED_AT,
        })

    fields = ["file", "title", "type", "pages", "purpose", "source_url",
              "source_org", "text_chars", "tables", "images", "notes", "collected_at"]
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # 汇总
    print(f"写入 {OUT}，共 {len(rows)} 条")
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        a = agg[r["type"]]
        a[0] += 1
        a[1] += int(r["pages"])
        a[2] += int(r["text_chars"])
    for k in ["text", "scan", "table", "web"]:
        n, p, c = agg[k]
        print(f"  {k:5s} n={n:2d}  pages={p:3d}  chars={c:6d}")
    print("  合计 pages =", sum(v[1] for v in agg.values()))


if __name__ == "__main__":
    main()
