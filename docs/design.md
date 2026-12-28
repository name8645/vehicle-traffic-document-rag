# 设计说明与取舍

对应方案书第十章交付清单。记录已落地实现的设计决策、关键参数与已知局限；所有数字均来自本机实测（`docs/eval_report.md`、`data/processed/ingest_stats.json`、`data/eval/threshold_calibration.json`）。

## 1. 数据口径

- 已采集 22 份官方公开文档，合计 300 页：`text` 7 份（213 页）、`scan` 4 份（76 页）、`table` 6 份、 `web` 5 份（明细见 `data/raw/sources.csv`）。
- `scan/146_shigu.pdf` 为真实扫描件（0 字符层）；另 3 份为官方文本 PDF 经 `scripts/make_scan_copies.py` 退化生成的无文本层副本，清单中逐条标注“扫描模拟件”，只用于验证 OCR 链路，不冒充真实扫描质量。
- 4 份收费表分属绍兴、南宁、昆明、济源，口径不同；造题强制带城市，检索层 `_prefer_city` 对命中城市的块做软过滤（命中则前置，无命中保持原序）。

## 2. 解析与切分

- 文本 PDF：PyMuPDF 按块取文本 → 行级清洗 → 标题层级识别（第X章 / 第X条 / （X） / 数字编号），条款标题既写进 `title_path` 也保留在正文块内，避免「第X条」脱离正文。
- 表格 HTML：`table_parser` 展开 colspan/rowspan，独占整行的合并单元格识别为表题行，定位真实表头后输出「表名 + 表头 + 行」；元信息表、纯布局表丢弃。正文由 `HtmlParser(exclude_tables=True)` 单独解析，不与表格块重复入库。
- PDF 矢量表格与跨页合并（`app/ingest/pdf_table.py`）：先用 `page.find_tables()` 按框线定位表格区域（≥2 列且 ≥3 行，自动排除目录页误检），从正文流中剔除表格 bbox 与表题 bbox 内的行避免重复；单元格清洗还原被 PDF 字距拆开的条款号（`51\n.`→`5.1`、`641b)\n..`→`6.4.1b)`、`610\n.`→`6.10`）。跨页合并条件：相邻页、同表号、同表头，且满足「`（续）` 标记」或「上页表底部 ≥ 75% 页高且本页表顶部 ≤ 180pt」。合并为同一逻辑表块（续页重复表头只留一次），超 800 字时按行组切块，**每块重复表名+表头**，`page`/`page_end` 记录该组数据行的真实页码区间，`table_id` 全表共享。
- 噪声：网页正文容器优先（`WEB_MAIN_SELECTORS`），去噪容器、导航面包屑、目录页（点线目录 + 章节页切换）、页脚网站标识/主办单位/“扫一扫”等。
- 扫描件 OCR（`app/ingest/ocr.py`）：RapidOCR（ONNX，默认）或 PaddleOCR 双后端；200 DPI 渲染 → 坐标行聚类 → 跨页页眉页脚计数过滤（出现页数 ≥ 50% 的行剔除）→ 按页断块（OCR 不跨页拼块）→ 记录页均置信度；原始行缓存 `data/processed/ocr_cache/<doc_id>.json` 便于复查。选 RapidOCR 而非 PaddleOCR：Windows + Python 3.14 下 PaddlePaddle 无可用 wheel，RapidOCR 纯 ONNX 依赖可直接装。
- 切分：不按固定字数切。先按标题层级聚合，单块 400–800 字，超长按句切并保留 10% 重叠，表格独立成块，OCR 跨页断开；`seq` 用 `组号*100+块内序号`，保证同组顺序稳定。早期实测 558 chunks（正文 389 / OCR 148 / 表格 21）；2026-12-25 重新入库后当前为 **1396 chunks（text 1032 / ocr 344 / table 20）**，与冻结评测主表（558 块）不是同一版索引。GB 17761 的表2 原本按页拆散，现已跨 27–29 页合并为同一 `table_id`（`text__gb17761_2024__t2`）的 4 个行组块（页码区间 27-28、28、28-29、29 附注），每个行组块都带完整表头。

## 3. 索引与融合

- 向量：`BAAI/bge-small-zh-v1.5`（512 维，ModelScope 下载到 `models/`）+ Chroma 嵌入式持久化；query 侧加 BGE 检索指令前缀（`embedding_query_instruction`），文档侧不加，这是 BGE 的推荐用法。选型理由：单机演示无需独立服务，自带 metadata 与持久化，Docker volume 挂载即可。
- 关键词：jieba 分词 + BM25Okapi，补向量对条款号、专有名词、数字不敏感的问题。
- 融合：RRF（k=60），保留两路排序明细。不直接相加分数，余弦相似度与 BM25 分数量纲不可比。
- 重排：默认 `BAAI/bge-reranker-base`（PyTorch CrossEncoder，约 1.1GB，GPU 约 300ms/题，sigmoid 分数 0~1）。选型过程有实测依据：先用 ONNX int8 `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`（118MB，CPU 可跑）跑完一轮评测，C 配置 Recall@5 仅 0.9333，且「记分周期多长？」这类短口语查询 top1 排错到「第一章 总则」，重排分接近 0；换 `bge-reranker-base` 后同一查询 top1 命中 162 号令第七十一条，C 配置 Recall@5 升到 0.9583，单题耗时从 2.8s（ONNX CPU）降到约 0.3s（GPU）。`reranker.py` 按模型目录是否存在 `onnx/` 自动选后端，换回 ONNX 模型只需改 `RERANK_MODEL`。
- 进程内模型缓存：`/chat` 每次请求新建 `HybridRetriever`，若不缓存会反复加载 embedding 与重排模型（单请求 3~15s）。`VectorStore` 缓存 SentenceTransformer、`CrossEncoderReranker` 缓存 CrossEncoder（并发推理加锁）、`BM25Index` 按文件 mtime 缓存已加载索引。热态单请求 0.3s，首请求冷启动约 14.5s。
- 改写（配置 D）：不依赖外部 LLM 的确定性规则改写（`app/retrieval/query_rewrite.py`），扩展简称与部令号（如“道交法”→“道路交通安全法”，“162 号令”→“公安部令第162号”），可解释、可复现、零成本。

## 4. 生成与拒答

- 系统提示词版本 `v1.1`（`app/generation/prompts.py`）：仅依据资料、逐条标注引用、数值逐字核对、无依据拒答；v1.1 在 2026-12-28 增加「完整性约束」——要求通读表格整行（含「备注」「说明」「注」列）与括号/分号补充，把同一条款或同一表格行配套的减免、特殊档位、次数/期限、例外条件逐条写出，并以「限制条件：」分段输出（没有则不出该段）。
- 上下文构造：每块带 `doc_id / 表名 / 页码`，正文截断 240 字；`Citation` 带 `doc_id / chunk_id / title / page / source_url / excerpt`，答案可回链原始文档与页码。
- 两级拒答：
  - A/B（无重排分）：原始 query 与 top20 向量命中的最高余弦相似度 < `REFUSE_SCORE_THRESHOLD=0.63` 拒答。
  - C/D（有重排分）：top1 cross-encoder 重排分 < `REFUSE_RERANK_THRESHOLD=0.93` 拒答（bge-reranker 输出为 sigmoid 概率）。
  - **LLM 无依据判官双向兜底（`app/generation/judge.py` + `decide_refusal`）**：配置了 `LLM_API_KEY` 且 `LLM_JUDGE_ENABLED=true` 时，在阈值结论之外调 LLM 审查 top5 证据片段——阈值要拒但判官判 `supported` 则救回（`judge_rescue`），阈值放行但判官判 `unsupported` 则拦截（`judge_block`）；判官超时/异常/非 JSON 返回 `unknown` 自动回退阈值结论，绝不阻断服务；结果按 `(query, chunk_ids)` 进程内缓存。未配置 key 时不调用外部服务，行为与纯阈值完全一致。
  - LLM 生成阶段自身判无依据（返回「资料中未找到相关内容」）同样标记 `refused=True`；统一回「资料中未找到相关内容。」。
  - 阈值由 `scripts/calibrate_threshold.py` 在 75 条评测集上扫描标定：约束非拒答题误拒率 ≤ 5%，目标 `拒答准确率 - 误拒率`，允许 1 道题的松弛后取最宽松阈值（避免贴在单个样本分数上）。
  - 实测分布（bge-reranker）：应拒答 top1 分 0.013–0.996（中位 0.579），非拒答 0.956–1.000（中位 0.999）；0.93 阈值下拒答准确率 0.80、误拒 0。余弦分布应拒答 0.452–0.763、非拒答 0.620–0.872，重叠严重（0.63 阈值下拒答准确率 0.6667、误拒 0.0167）。
  - 为什么 0.93 而不是扫描最优的 0.95：0.95 只比最低的非拒答分（0.956）低 0.006，实测 10 条自然短查询里有 1 条合法问题得分 0.94 会被误拒；0.93 用 1 道拒答题换更稳的线上表现。
  - 两类判据量纲不同，不可混用；换重排模型必须重新标定。
- 降级：LLM 不可用（未配 `LLM_API_KEY` 或调用失败）时返回检索片段 + 引用 + 「降级模式」标识，不编造答案。
- `/chat` SSE 顺序：先 `references`（含 citations / refused / confidence / refusal_signal / prompt_version），再 `delta`，最后 `done`（hit / refused / degraded / latency_ms）；`mode=json` 供压测与非流式调用。

## 5. 评测口径

- 评测集 v2 共 100 条：冻结 v1 核心 75 条（single_hop 20 / multi_hop 15 / table 15 / refuse 15 / scan 10）+ 25 条短口语（原 10 探针原样固化 + 15 条新造题，含 2 条库外拒答），`scripts/make_eval_set_v2.py` 生成并自校验，人工核对 gold_answer，锚点自动定位 gold_chunk_ids，全部命中；`scripts/make_eval_set.py` 默认只改写冻结的 `eval_set_v1.json`。
- Recall@5：最终 top5 与 gold_chunk_ids 的召回比例；Recall@20：检索候选池（A=向量 top20，其余=RRF 融合 top20）召回；拒答准确率：应拒答题中被判拒答的比例；P95：单题检索耗时 95 分位。
- 误拒率：非拒答题被判拒答的比例（`false_refusal_rate`），与拒答准确率一起报告。
- 忠实度与生成质量：
  - LLM 判官（`LLMJudges.faithfulness`）：配置 `LLM_API_KEY` 且 `LLM_FAITHFULNESS_ENABLED=true` 时，`evaluate()` 对每个配置抽 `FAITHFULNESS_SAMPLE_SIZE=30` 条非拒答题生成真实答案，由 LLM 判官按「supported_claims/total_claims」给忠实度分，并给相关性、完整性（归一化 0–1）打分，明细落盘 `data/eval/faithfulness_details_<cfg>.json`；未配 key 时 `faithfulness` 保持 `None` 并写 `faithfulness_note`，不填假数。
  - 人工抽样 30 条（`scripts/sample_faithfulness.py`）：分层抽 30 条（单跳 8/多跳 6/表格 6/扫描 4/拒答 6），人工核对结论存 `data/eval/faithfulness_human_review.json`，重跑脚本即可合并进 `docs/faithfulness_sample30.md`。本机降级模式实测：非拒答 24 条 gold 原文块 100% 进入引用 top5，参考答案字符二元组平均覆盖率 0.9575；逐条人工复核为 27 合格 / 1 部分覆盖 / 2 漏拒（合格率 0.90）。注意降级模式返回原文摘录，这反映的是「证据展示与引用质量」，不等于生成模型的忠实度。
- 坏例分类：生成越界/应拒答未拒答、非拒答题误拒、检索未召回、排序靠后（top20 内未进 top5，A/B）、重排排错（C/D）、表格解析错/切分丢信息。
- OCR 字符准确率：`scripts/ocr_accuracy.py` 对 163 号令第 2–4 页做退化渲染（灰度 + ±0.6° 旋转 + 模糊 + 噪声 + JPEG60）后跑 OCR 与原文比对，平均 97.80%。

## 6. 已知局限与后续

- 2026-12-26 主表重跑（当前 1396 块索引 + LLM 判官 + 忠实度判官，本地 Qwen3.5-9B）：四配置拒答准确率均 **1.0000**，误拒率 A 0.0667 / B 0.0500 / C/D 0.0167；判官每配置调用 75 次、unknown 0、救回 0、拦截 A/B/C/D 12/11/5/5。Recall@5 为 A 0.8667 / B 0.8917 / C 0.9250 / D 0.9250，低于旧 558 块基线（C 0.9500、D 0.9583），原因是重新切分为 1396 块后候选干扰变多，与判官开关无关。C/D 的 P95（1410.84 / 1326.15ms）含本地 LLM 与重排器共用 8GB GPU 的显存竞争开销，不代表纯检索性能。旧 558 块纯阈值基线（A/B 拒答 0.6667、C/D 0.8000；短口语探针误拒率纯阈值 40%、判官 20%）保留在报告 §6 与 `data/eval/backups/`。
- 评测集查询偏书面长句，Recall 指标高于真实短口语流量表现。
- 忠实度：2026-12-26 主表已用 LLM 判官实测（每配置抽样 30 条非拒答题，生成/判官异常 0），均值 A 0.9833 / B 1.0000 / C 0.9889 / D 1.0000；同源模型自评偏宽，独立人工核对仍以旧 558 块 30 条抽样为准（26 合格 / 4 部分覆盖，合格率 0.8667，失分均为漏限制条件）。
- 评测 P95 含首题冷启动（约 15s 模型加载，75 题里 1 题被抬高）；早期无 LLM 并行时热态稳态约 0.3–0.5s/题，见 `logs/benchmark_c1.json`（单并发 P50 328ms / P95 349ms，4 并发 P95 1193ms，并发在重排处串行）；2026-12-26 主表重跑因本地 LLM 同占 GPU，C/D 的 P95 升至约 1.3–1.4s。
- GB 17761 跨页表格已合并：表2（27–29 页）合成同一逻辑表（4 个重复表头的行组块），跨页查询实测「塑料占比检验的型式试验和确认检验项目要求」top1 命中 28-29 页行组块（rr=0.988）。局限：PDF 可变层级列（1~3 级检验项目大类）按非空路径拼接，合并单元格中被省略的父级标签不做臆测补全；表注部分文字受 PDF 字序影响有空格错位。
- Docker 待用户本机装好 Docker Desktop 后验证（用户当前暂缓该项）；`Dockerfile` 已先装 CPU torch 并补 OCR 系统库，`docker-compose.yml` 加 `models` 只读挂载与 `MODELS_DIR`，另加 `.dockerignore`；容器为 CPU 环境，重排建议换轻量 ONNX 模型或接受 CPU 推理延迟。
- 3 份扫描件为退化模拟件，OCR 准确率 97.80% 只代表“清晰度尚可的退化文本页”，不代表 146 号令真实扫描件（字迹、印章、表格线）的质量。

## 7. 多模态输入与模型服务切换（2026-12-26 增补）

- **多模态输入契约**：`POST /ingest/upload` 接受 PDF（`text`/`scan`）、HTML（`table`/`web`）与图片 PNG/JPG/JPEG/WebP/BMP/TIF/TIFF（按 `scan` 走图片 OCR）。上传时校验 `doc_type` 与扩展名兼容（不兼容返回 422 统一信封）；超过大小限制在读满 `MAX_UPLOAD_BYTES+1` 后再判，避免大文件截断入库。
- **图片 OCR**：`ImageOcrParser` 用 PIL 读图（含 EXIF 转置）→ 复用 `ScanPdfOcr._ocr_ndarray(img RGB uint8)` → 行聚类 → 既有 `_lines_to_blocks` 输出块（`kind=ocr`，带页均置信度）。`select_parsers` 在 `scan` 分支按后缀走图片或 PDF 路径；不改动既有 PDF OCR 逻辑与缓存格式。
- **上传可追踪**：上传入库成功后把文档元数据写入 `data/raw/uploads/uploads_manifest.json`，`load_manifest()` 默认路径时与 `sources.csv` 合并，因此上传文档在 `/api/overview` 的 `documents` / `doc_type_counts` 可见；`/ingest/upload` 入库串行化（`INGEST_LOCK`），任务带 `stage`（`queued / parse / vector_index / bm25_index / done / failed`）与 `message`；重建后校验 vector/bm25 块数一致，异常显式失败而非假 `done`。
- **编码修复**：HTML 解析改为 `BeautifulSoup(path.read_bytes(), "lxml")`，由解析器嗅探 GBK/UTF-8，修复中文 GBK 网页乱码。
- **运行时模型切换**：`Settings` 增加 `llm_provider`（`local`/`api`）及 `local_llm_*` / `api_llm_*` 双档；`app/llm_config.py` 负责读写 `data/runtime/llm_config.json`（原子写、0600、gitignore）。`get_settings()` 启动时把当前档写回 `llm_base_url/llm_model/llm_api_key/llm_provider`，因此 `LLMClient`、判官、评测脚本沿用原配置读取口径，无需改调用方。
- **配置接口与密钥安全**：`GET /api/llm/config` 只返回掩码（`mask_key`）；`PUT /api/llm/config` 的 `api_key` 留空或含 `*` 表示不改，API 模式首次必须填 key；`POST /api/llm/test` 走 20s 超时探针（覆盖本地模型冷启动），结果缓存 15s；切换时失效探针缓存并清空判官缓存，判官缓存键加入 `provider|base_url|model`，避免切模型后复用旧判官结论。
- **输出与可追踪**：`/chat` JSON 与 SSE 共用同一准备与拒答判定逻辑，响应/`done` 事件带 `llm_provider`、`llm_model`、`generation_source`（`llm` / `llm_refusal` / `fallback` / `refused`）、`degraded_reason`；SSE 自拒答按累计全文统一判定 `refused=true`；流式中断发 `error` 事件（统一信封），已输出部分时不追加降级文本。`Citation.kind` 标记 `text/table/ocr` 并带 `table_id`。请求日志记录 provider/model/source/degraded_reason。
- **统一错误信封**：`app/errors.py` 将 `AppError`、`RequestValidationError`（422 `VALIDATION_ERROR`）、`StarletteHTTPException`、兜底 `Exception` 统一为 `{"code","message","detail"}`；`/api/eval` 的 `ValueError` 改为 `ParseError` 映射，不改变评测口径。
- **健康状态**：`/health` 增加 `warnings`，双索引为 0 或不一致时 `status=degraded`；`/api/overview` 返回 `index_counts / index_ready / llm_reachable / llm_provider / llm_model / llm_base_url / llm / documents / doc_type_counts`。
- **验证**：`tests/test_multimodal_llm_switch.py` 覆盖图片 OCR 与选择器、GBK HTML、错误信封、不兼容上传、引用 modality、JSON/SSE 自拒答一致、流式中断 error 事件、配置切换/掩码/持久化/恢复、判官缓存随 provider 变化；`tests/test_eval_v2.py` 覆盖 v2 评测集与子集指标；`tests/test_fallback_and_multipage.py` 覆盖 API 失败自动回退本地（JSON/SSE/双失败/开关关闭）、多页 TIFF OCR；`tests/test_cloud_api_robustness.py` 覆盖密钥防回显、`429` 重试后成功、`401` 不重试且脱敏、流式建连重试；`tests/test_delivery_hardening.py` 覆盖运行配置损坏容错、探测缓存容量、文件名与任务表边界、SSE 非法数值、前端产物缺失降级、双路索引就绪校验与双失败脱敏；全量 `pytest tests -q` **74 passed**。实机验证：local 模式真实生成与 SSE、真实 DeepSeek 云端 API（`/api/llm/test`、JSON/SSE `/chat`、判官与忠实度判官、真实 401 失败自动回退 local）、图片上传入库与引用 `kind=ocr`。
