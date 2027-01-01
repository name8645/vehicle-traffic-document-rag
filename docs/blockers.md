# 状态与遗留清单

> 快照日期：2026-12-29（全量 GPU 重跑：`D:\Anaconda3` GPU PyTorch + 本地 `qwen3.5-9b` CUDA llama-server；评测集 v2 + 提示词 v1.1 + 口语词表扩展，1396 块索引重新入库后 A/B/C/D 主表与 30 条忠实度抽样全量复验） ｜ 状态：主线已跑通并完成实测（入库 → 双索引 → 检索/重排 → 拒答/引用 → 评测/压测）。
> 本文档替代早期“卡点清单”，只记录当前事实、已解决项与真正遗留的问题。

## 0. 当前状态快照

| 项 | 实测值 |
|---|---|
| 语料 | 22 份 / 300 页：text 7（213 页）、scan 4（76 页）、table 6、web 5；另支持上传图片（PNG/JPG/JPEG/WebP/BMP/TIF/TIFF）走 OCR |
| 入库 | 当前索引 **1396 chunks（text 1032 / ocr 344 / table 20）**，0 错误；12 张 HTML 表全部还原表头；GB 17761 表2 跨 27–29 页合并为同一 table_id（4 个重复表头行组块，带页码区间）；上传文档写入 `uploads_manifest.json` 并入清单 |
| 索引 | Chroma 1396 条 + BM25 1396 条；`/health` 返回 `{"vector":1396,"bm25":1396}`，warnings=[] |
| 评测集 | v2 100 条（冻结 v1 核心 75 条 + 25 条短口语：原 10 探针 + 15 新题，其中 2 条库外拒答），锚点全部命中 |
| 主表（2026-12-29 全量 GPU 重跑，1396 块 + v2 100 条 + 提示词 v1.1 + 口语词表扩展 + 判官 + 忠实度判官） | Recall@5 A 0.8253 / B 0.8614 / C 0.9398 / D 0.9398；Recall@20 A 0.9458 / B/C/D 0.9880；拒答准确率四配置均 1.0000；误拒率 A 0.0964 / B 0.0602 / C/D 0.0120；忠实度 A 0.9500 / B 0.9000 / C 1.0000 / D 1.0000；P95 A 28.51 / B 40.37 / C 799.86 / D 783.22 ms（C/D 含本地 LLM 与重排器共用 GPU 的显存竞争开销）。核心 75 条子集与 v1 主表逐项一致；口语 25 条 C/D R@5 0.9783、误拒 0.0000 |
| 判官 | 每配置调用 100 次：unknown 0、救回 A/B/C/D 5/4/4/4、拦截 15/11/5/5；忠实度抽样 30 条/配置，生成异常 0、判官异常 0；30 条人工抽样复核（C 配置，v1.1）忠实度/相关性/完整性均 1.0000、拒答正确 6/6、误拒 1 条（`multi_hop_008`） |
| 旧基线（558 块纯阈值，2026-12-25） | Recall@5 A 0.8500 / B 0.9000 / C 0.9500 / D 0.9583；拒答准确率 A/B 0.6667、C/D 0.8000；旧证据保留在 `docs/eval_report.md` §6 与 `data/eval/backups/`，不可与当前主表混比 |
| 模型服务 | `local`（llama-server 11434，qwen3.5-9b）与 `api`（DeepSeek 真实云端 `deepseek-flash`/`deepseek-v4-pro` 端到端实测）运行时切换；配置持久化 `data/runtime/llm_config.json`；`/chat` JSON/SSE 带 provider/model/generation_source/degraded_reason；云端异常含 429/5xx 重试与密钥防回显脱敏 |
| OCR | 文本/扫描/图片三类链路；退化页抽样平均字符准确率 97.80%（旧口径） |
| 测试 | `pytest tests -q` **125 passed**（2027-01-01 MS0 阶段 0 收口后：原 95 项 + 阶段 0 新增 30 项回归，覆盖附件按 query 召回/重启孤儿 TTL 保护/中断恢复/owner 归属 404/UUID4 标识、`matched_quote` 命中句引用与拒答引用隔离、Agent 编译图单例/无冗余确认轮/真流式多 delta、统一异常信封、配置 D 弃用标注、`/api/v1` 兼容与密钥环境变量优先；前端 `test:unit` 5 passed、生产构建成功、浏览器 E2E 16/16 PASS） |
| 接口冒烟 | `/health`、`/api/overview`、`/api/llm/config`、`/api/llm/test`、`/chat` json/SSE、`/ingest`、`/eval` 正常；错误统一 `{"code","message","detail"}` |

## 1. 已解决（早期卡点）

| 原卡点 | 结论 |
|---|---|
| 检索依赖未装 | 已装并锁定版本（见 `requirements.txt`），Python 3.14 下全部可用 |
| 模型权重未下载 | `models/bge-small-zh-v1.5`（92MB）、`models/bge-reranker-base`（1.1GB）、`models/mmarco-mMiniLMv2-L12-H384-v1`（135MB，ONNX）均已落地，默认离线加载 |
| 扫描件 OCR 未实现 | 用 RapidOCR ONNX 实现（PaddlePaddle 在 Windows + Python 3.14 无 wheel），4 份 scan 全部入库，平均置信度 0.869–0.889 |
| 评测集未造 | 75 条已生成，锚点定位全部命中 |
| 配置 D 未实现 | 确定性规则改写（简称/部令号扩展），当前 1396 块主表 Recall@5 与 C 持平（0.9250） |
| 忠实度判官未实现 | 2026-12-26 主表已实测：每配置抽样 30 条、生成/判官异常均 0，忠实度均值 0.9833–1.0000（同源自评偏宽，另有人工核对） |
| 拒答阈值未标定 | `scripts/calibrate_threshold.py` 双口径标定：向量 0.63、重排 0.93 |
| 观测统计脚本未写 | `scripts/stats_logs.py` 已实现 |
| 网页噪声 / 目录页 / 表题行 | parser + cleaner + table_parser 已处理，抽样核对无面包屑、无目录混入正文 |
| 表格 HTML 双解析重复入库 | 正文解析用 `HtmlParser(exclude_tables=True)`，表格块与正文块不重复 |
| 城市口径冲突 | 检索层 `_prefer_city` 软过滤 + 评测 `city` 传递；4 城市收费表题均带城市限定 |
| 短查询重排失效 | 换 `bge-reranker-base` 后解决（见 `docs/design.md` §3） |
| 每请求重载模型 | 进程内缓存 embedding / reranker / BM25，热态 0.3s |
| GB 17761 跨页表格按页拆块 | 新增 `app/ingest/pdf_table.py`：框线定位表格区 + 还原拆分条款号 + 同表号同表头跨页（含续表）合并，超长表按行组切块重复表名表头并记录真实页码区间（`page_end`） |

## 2. 真正遗留

| # | 问题 | 影响 | 建议动作 |
|---|---|---|---|
| 1 | ~~LLM 生成忠实度未实测~~ → 已随主表重跑实测（2026-12-26），残余为完整性漏项与自评口径偏宽 | 每配置抽样 30 条、生成/判官异常 0，忠实度 A 0.9833 / B 1.0000 / C 0.9889 / D 1.0000；旧索引 24 条人工独立核对 **26 合格 / 4 部分覆盖（0.8667）**，4 条部分覆盖均因漏限制条件（`table_003`/`table_013`/`scan_001`/`multi_hop_008`） | 主表见 `docs/eval_report.md` §1，人工结论见 §6、`docs/faithfulness_sample30.md`、`data/eval/faithfulness_human_review_llm.json`；如需更强完整性可针对“限制条件不要漏”优化生成提示词，另抽不同来源模型交叉复核 |
| 2 | ~~拒答判官未实测~~ → 已并入主表（2026-12-28）：四配置拒答准确率均 1.0000，误拒率 A 0.0964 / B 0.0602 / C/D 0.0120，unknown=0 | 每配置判官调用 100 次，拦截 A/B/C/D 15/11/5/5、救回 5/4/4/4；口语扩词后 C/D 短口语误拒降至 0.0000，A/B 因纯向量/BM25 排序与阈值仍偏高 | A/B 误拒主要来自阈值与检索排序，可调 `LLM_JUDGE_MAX_HITS` 或改用 C/D 重排链路；当前主表已包含判官结果，重跑命令见 §3 |
| 3 | ~~评测集查询偏书面长句~~ → 已升级 v2（2026-12-28）：100 条含 25 条短口语，并扩展 8 条口语规范化映射 | 扩展前 C 口语 R@5 0.8043 / 误拒 0.0870；扩展后 C 口语 R@5 **0.9783** / 误拒 **0.0000**，核心 75 条零退化 | 已完成；残余 2 条 C 配置坏例均为多跳（`multi_hop_004` 第二跳未进 top20、`multi_hop_008` 判官误拦），需 query 分解/扩大判官窗口再评估，暂列长尾 |
| 4 | ~~Docker 构建/运行待验证~~ → **已实测通过（2026-12-28 最终重建 + 18/18 验收）**，但本机 bind mount 损坏改用 `docker cp` 灌数据 | 镜像 `rag-app:latest`（3.53GB，CPU torch + RapidOCR）基于最新代码重建；容器 `vehicle-rag-app` 映射 `8001:8000`，`scripts/docker_acceptance.py` 18/18 PASS：`/health` ok（1396/1396）、`overview` `llm_reachable=true`、真实云端 `/api/llm/test` 与 JSON/SSE `/chat`（核心 + 口语 + 拒答 + 闯红灯 6 分，provider=api/deepseek-flash）、真实 401 自动回退本地模型且密钥无回显、前端与中文图片上传 OCR（1396→1397）、日志 0 ERROR；验收后恢复 1396 块干净状态 | **发现并修复真 bug**：`requirements.txt` 漏 `python-multipart`，干净容器导入 `/ingest/upload` 崩溃（已补 `0.0.34`），并拆分 `Dockerfile` builder pip 层缓存；本机 Docker Desktop 迁移数据目录后 virtiofs 挂载报 `Invalid argument`（纯 ASCII 路径同样失败，`/host_mnt/d` 挂载 create 超时），故本机复现用 `D:/Anaconda3/python.exe scripts/docker_run_nobind.py --recreate`，其他正常机器仍用 `docker compose up --build -d`。容器内 CPU 重排 + 宿主机 9B 模型，单题端到端 5–19s，详见 #7 |
| 5 | 3 份扫描件为退化模拟件 | OCR 97.80% 不代表真实扫描件（146 号令 40 页）质量 | 抽 146 号令若干页人工转录比对 |
| 6 | 跨页表格合并的残余精度局限 | GB 17761 表注部分空格/标点错位；可变层级列合并单元格的父级标签未臆造补全（按非空路径拼接） | 需要精确层级标签时，可改走版面坐标列线对齐策略 |
| 7 | 4 并发在重排处串行（P95 1193ms） | 高并发吞吐受限 | 重排批量化 / 多 worker + 各自模型副本，或换轻量 ONNX 模型 |
| 8 | ~~跨页条文列表丢失上级条标题~~（已修复，2026-12-25） | 「第十条 一次记6分」等上级标题已注入续行块，重入库后「闯红灯扣几分」实测答「一次记 6 分 [1]」 | 已随 2026-12-26 主表重跑回流 |
| 9 | ~~评测主表与当前索引不一致~~（已解决，2026-12-26） | `scripts/run_eval.py` 已修复：§6 拆到 `docs/eval_report_section6.md` 并合并回报告，notes 按判官/忠实度实际状态动态生成，重跑前自动备份并做 LLM 预检；主表已在 1396 块索引重跑（旧报告备份于 `data/eval/backups/eval_report_before_rerun_20261226.md`） | 后续如需改变索引或提示词，重跑即可；对比时须注明当前主表为 1396 块 + 判官口径，§6 为旧 558 块基线 |
| 10 | ~~提示词完整性漏项~~ → 已升级 v1.1 并完成主表/抽样对齐（2026-12-28） | 30 条 v1.1 人工抽样 23 条真实生成，忠实度/相关性/完整性均 1.0000、引用合法 100%，18/23 含「限制条件」段；v1.0 下 4 条部分覆盖中 `table_003`/`table_013`/`scan_001` 已修，`multi_hop_008` 仍因第二跳块未进 top5 被判官误拦 | 已随主表重跑回流；残余 `multi_hop_008` 属多跳检索长尾，见 #3 |
| 11 | 图片 OCR 多页已补齐，真实图片与短 OCR 块仍待覆盖 | `ImageOcrParser` 已支持多页 TIFF/动图逐帧 OCR 并记录页码（单测覆盖）；未覆盖真实拍照/低清/印章/复杂表格线；单条短 OCR 块 BM25 可能无命中（向量可命中） | 后续补真实拍照样张；必要时为图片 OCR 块增加元数据/关键词兜底 |
| 12 | ~~云端 API 仅 mock 验证~~ → **真实 DeepSeek API 全链路实测通过（2026-12-28）** | `https://api.deepseek.com/v1`（`deepseek-flash` / `deepseek-v4-pro`）按 `/api/llm/test` → `PUT /api/llm/config` → `/chat` JSON/SSE → 判官/忠实度判官 → 真实错误 key 401 触发回退 local 顺序验证全部通过；实测发现并修复：云厂商错误体可能回显密钥（`sanitize_error` 脱敏）、429/5xx/传输抖动无重试（指数退避最多 2 次）、默认 30s 超时偏紧（改 120s，`.env` 为 180s）、compose/nobind 硬编码 `LLM_PROVIDER=local` 导致真实云端配置无法在容器生效 | **残余**：未测其他厂商的兼容差异与真实限流；云端调用费用与主表口径（local/qwen3.5-9b 100 条 ×4）不同，未重跑主表；`deepseek-v4-pro` 单题实测最高 81s，默认推荐 `deepseek-flash`（6–13s/题） |
| 13 | `data/runtime/llm_config.json` 明文存 key | 运行时切换会落盘 API key（已 gitignore；类 Unix chmod 0600，Windows 继承 NTFS ACL），换机/备份需注意 | 如需更严可改环境变量注入或 Windows DPAPI / 系统凭据存储；当前按接口掩码返回不泄露明文 |

## 3. 接续命令

```bash
D:/Anaconda3/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
D:/Anaconda3/python.exe scripts/run_benchmark.py --n 30
D:/Anaconda3/python.exe scripts/stats_logs.py
D:/Anaconda3/python.exe scripts/run_eval.py --configs A,B,C,D
D:/Anaconda3/python.exe -m pytest tests -q
D:/Anaconda3/python.exe scripts/sample_faithfulness.py   # LLM 预检后跑 30 条生成+判官；--merge-review 只合并人工复核
D:/Anaconda3/python.exe scripts/eval_refusal_judge.py --config C   # 预检后对比纯阈值 vs 阈值+判官（含短口语探针）
D:/Anaconda3/python.exe scripts/docker_run_nobind.py --recreate    # 本机无 bind mount 重建容器
D:/Anaconda3/python.exe scripts/docker_acceptance.py --cleanup    # Docker 18 项端到端验收 + 恢复 1396 干净态
```
