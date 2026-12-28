# 车辆 / 交管文档知识库 RAG 系统

面向车辆与交通管理领域文档的知识库问答系统：支持纯文本 PDF、扫描件 PDF、含表格网页，以及上传图片（PNG/JPG/JPEG/WebP/BMP/TIF/TIFF，走 OCR）四类模态入库，提供带引用的可溯源回答、本地大模型 / 云端 OpenAI 兼容 API 运行时切换，配套自建评测集、A/B/C/D 对照实验与 Docker 部署。

## 当前状态

主线已跑通并完成实测：**22 份文档 + 可上传文本/扫描/网页/图片**，当前双索引为 **1396 blocks / 1396 blocks**（kind：text 1032 / ocr 344 / table 20；由 2026-12-25 08:27 的重新入库生成）→ 混合检索 + 重排 → 带引用回答/拒答（含 LLM 判官兜底）。**A/B/C/D 主表已于 2026-12-28 在 v2 100 条评测集 + 提示词 v1.1 + 口语规范化词表扩展下完成整体重跑**（`provider=local`，`model=qwen3.5-9b`，判官 unknown=0）；旧 558 块纯阈值基线保留在 `docs/eval_report.md` §6 与 `data/eval/backups/`（不可与当前主表逐项混比）。

当前 A/B/C/D 主表（1396 块索引 + v2 100 条 + 提示词 v1.1 + LLM 判官 + 忠实度判官，2026-12-28）：

| 配置 | 说明 | Recall@5 | Recall@20 | 拒答准确率 | 误拒率 | 忠实度 | 检索 P95(ms) |
|---|---|---|---|---|---|---|---|
| A | 纯向量 | 0.8253 | 0.9458 | 1.0000 | 0.0964 | 0.9500 | 23.40 |
| B | 向量 + BM25（RRF） | 0.8614 | 0.9880 | 1.0000 | 0.0602 | 0.9000 | 34.56 |
| C | B + 重排（bge-reranker-base） | 0.9398 | 0.9880 | 1.0000 | 0.0120 | 1.0000 | 773.62 |
| D | C + query 改写（规则扩展） | 0.9398 | 0.9880 | 1.0000 | 0.0120 | 1.0000 | 781.68 |

- 评测集 v2 共 100 条（v1 核心 75 条逐字冻结 + 25 条短口语：原 10 条探针原样固化 + 15 条新造题，含 2 条库外拒答），锚点全部命中。子集指标：核心 75 条 C/D R@5 0.9250 / 误拒 0.0167；短口语 25 条 C/D R@5 **0.9783** / 误拒 **0.0000**（既有探针 10 条 R@5 1.0000、新题 15 条 0.9615）。主表为「阈值 + LLM 无依据判官」联合口径，每配置判官调用 100 次、unknown=0、救回 A/B/C/D 5/4/4/4、拦截 15/11/5/5；四配置拒答准确率均 1.0。
- 忠实度：每配置抽样 30 条真实生成 + LLM 判官评分，生成异常 0、判官异常 0；均值 A 0.9500 / B 0.9000 / C 1.0000 / D 1.0000；30 条人工抽样复核（C 配置，v1.1）23 条 LLM 生成、忠实度/相关性/完整性均 1.0000、引用合法 100%、gold 入 top5 100%、拒答正确 6/6、误拒 1 条（`multi_hop_008` 第二跳漏召回），人工结论列留「待人工核对」，见 `docs/faithfulness_sample30.md`。同源模型自评偏宽，旧索引独立人工复核 26 合格/4 部分覆盖见 §6。
- Recall@5 相对旧 558 块基线下降（C 0.9500→0.9398、D 0.9583→0.9398），来自重新切分后的 1396 块索引（更细粒度、候选干扰更多）+ v2 新增口语题，不能与旧基线直接对比；C/D 的 P95 约 774/782ms 含评测时本地 9B 模型与重排器共用 8GB GPU 显存的竞争开销，不代表纯检索延迟。
- **GB 17761 跨页表格已合并**：表2（27–29 页）合成同一逻辑表 `table_id`（4 个重复表头的行组块），页码区间溯源到 `第28-29页`；跨页查询「塑料占比检验的型式试验和确认检验项目要求」实测 top1 命中。
- **旧 558 块索引补充实测（2026-12-25，见报告 §6）**：判官消除 3 条高分漏拒、代价是误拦 3 条非拒答与 1 条短口语探针（短口语探针误拒率 40%→20%）；30 条人工核对 26 合格 / 4 部分覆盖（合格率 0.8667），失分主因是漏限制条件而非编造。跨页条标题坏例已修复并随新索引重跑。
- OCR 字符准确率 97.80%（退化模拟页 3 页抽样，见报告 §4）。
- 端到端压测（热态，旧基线条件）：单并发 P50 328ms / P95 349ms；4 并发 P95 1193ms；首请求冷启动约 14.5s（加载 embedding + 重排模型）。

## 架构（两条线）

| 线 | 流程 |
|---|---|
| 离线入库 | 采集 → 解析（文本 / OCR / 表格）→ 清洗 → 结构感知切分 → 元数据挂载 → 向量 + BM25 双索引 |
| 在线问答 | query → 向量 top20 + BM25 top20 → RRF 融合 → cross-encoder 重排 top5 → 带引用上下文 → LLM 生成（无 key 降级）→ 拒答控制 → SSE 流式 / JSON |


## Web 前端（Vue 3 + Element Plus，全中文界面）

生产访问：后端启动后直接打开 **http://127.0.0.1:8000/**（无需另开端口；Swagger 仍在 `/docs`）。

功能：智能问答（SSE 流式逐字生成、判官救回/拒答标签、`degraded_reason` 降级原因、按 `kind` 区分正文/表格/OCR 的引用卡片、点击答案 `[编号]` 定位引用原文与页码区间、官方原文外链）、知识库管理（统计卡片、22 份文档检索表格、PDF/HTML/图片上传与按阶段 `queued→parse→vector_index→bm25_index→done/failed` 的入库进度轮询）、「模型服务」面板（本地大模型 / 云端 API 切换、Base URL / 模型 / API Key 配置、测试连接、保存并切换、密钥掩码回显）、侧边运行状态（向量/BM25 双索引是否就绪、LLM 在线检测与 provider/model、刷新失败提示与最近刷新时间）；窄屏（含右侧预览面板）自动切换为抽屉式设置栏。

后端接口：`GET /health`（含 `warnings` 与 `index_counts`）、`GET /api/overview`、`GET/PUT /api/llm/config`、`POST /api/llm/test`、`POST /ingest`、`POST /ingest/upload`、`GET /ingest/{job_id}`、`POST /chat`（`mode=stream` SSE / `mode=json`）、`POST /eval`。全部错误统一为 `{"code","message","detail"}` 信封；运行时模型配置持久化在 `data/runtime/llm_config.json`（含明文密钥，已 gitignore，注意本机文件权限与备份）。

前端源码在 `frontend/`（Node 在 `D://nodejs`）：

```bash
cd frontend
npm install      # .npmrc 已配 npmmirror 国内镜像与 D:/npm-cache 缓存
npm run build    # 打包到 app/static/dist，刷新 http://127.0.0.1:8000/ 即可生效
npm run dev      # 可选：开发热更新模式（127.0.0.1:5173，自动代理 /chat /ingest /api 到 8000）
```

## 目录

```
app/
├─ main.py             FastAPI 入口
├─ config.py           路径、切分、检索阈值、模型与开关（含 local/api 双档配置）
├─ schemas.py          全链路 Pydantic 数据契约
├─ errors.py           统一异常结构（AppError / 校验 422 / HTTP / 兜底）
├─ llm_config.py       本地/API 双档模型配置读写、掩码与切换
├─ logging_utils.py    请求级观测日志
├─ evaluator.py        A/B/C/D 对照评测执行器
├─ api/                health / ingest / chat / eval / ui / llm（模型服务配置与探针）路由
├─ static/dist/        Vue 3 前端生产构建产物（由 FastAPI 在 / 与 /assets 提供）
frontend/              Vue 3 + Element Plus（中文包）+ Vite 前端源码工程
├─ ingest/             parser / ocr / table_parser / cleaner / chunker / pipeline
├─ retrieval/          vector_store / bm25_index / rrf / reranker / query_rewrite / hybrid
└─ generation/         prompts / citations / refusal / llm（含降级）/ judge（拒答与忠实度 LLM 判官）
data/raw/              原始文档 + sources.csv
data/processed/        chunks.jsonl / ingest_stats.json / parse_samples.json / ocr_cache / ocr_accuracy.json
data/index/            Chroma 向量 + bm25.pkl（volume 挂载）
data/eval/             eval_set.json / threshold_calibration.json
docs/                  design.md / eval_report.md / blockers.md / faithfulness_sample30.md
scripts/               download_models / run_ingest / make_eval_set / run_eval / calibrate_threshold / ocr_accuracy / run_benchmark / stats_logs / make_scan_copies / build_manifest
models/                本地模型权重（bge-small-zh-v1.5、bge-reranker-base、mmarco ONNX）
Dockerfile / docker-compose.yml / requirements*.txt / .env.example
```

## 环境

- 本机开发：`D:/Anaconda3/python.exe`（Python 3.14.6，torch 2.11.0+cu128 CUDA 可用）
- 安装依赖：`D:/Anaconda3/python.exe -m pip install -r requirements.txt`
- 扫描件 OCR：`D:/Anaconda3/python.exe -m pip install -r requirements-ocr.txt`（RapidOCR ONNX，主线不装也能跑）
- 模型下载：`D:/Anaconda3/python.exe scripts/download_models.py`（ModelScope 下 embedding，hf-mirror 下重排；本机已下载到 `models/`，默认离线可用）
- 磁盘：缓存与权重都放项目目录（`models/`、`huggingface_cache/`、`modelscope_cache/`、`pip_cache/`），不占 C 盘
- 密钥：复制 `.env.example` 为 `.env` 后填写 `LLM_API_KEY`，不入库

## 一键启动

```bash
# 本地
D:/Anaconda3/python.exe -m uvicorn app.main:app --reload --port 8000

# Docker（镜像 CPU 版 torch + RapidOCR，磁盘约 3.53GB；宿主 8000 留给本机后端，容器映射 8001）
PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ docker compose build app
docker compose up -d --no-build
docker compose ps                     # 等 healthy
curl -s http://127.0.0.1:8001/health
```

Docker 注意事项：

- **已实测（2026-12-28 最终验收 18/18 通过）**：`rag-app:latest` 基于最新代码重建并运行，容器内代码 `PROMPT_VERSION=v1.1`、口语映射 11 条、`sanitize_error` 已加载；`/health` 返回 `ok`（vector/bm25 均 1396，warnings=[]）、`overview` 中 `llm_reachable=true`；provider 由 `.env` 注入为真实云端 `api / deepseek-flash`（`/api/llm/test` ok，`/chat` JSON/SSE 均真实调用 DeepSeek：核心题、3 条新口语扩词题、库外拒答、闯红灯 6 分），真实错误 key 401 触发自动回退宿主 `qwen3.5-9b` 且密钥不回显；前端 `/` 与 `/assets`、带中文文字图片上传 OCR（1396→1397 块、`errors=[]`）、容器日志 0 ERROR 均通过。验收后已重建容器恢复 1396 块干净交付状态。验收复现：`D:/Anaconda3/python.exe scripts/docker_acceptance.py`（需先启动容器与宿主 llama-server）。`requirements.txt` 已补 `python-multipart==0.0.34`（此前漏写导致干净容器启动崩溃）；`Dockerfile` 已将 torch、OCR、主依赖拆为独立缓存层。
- **本机文件共享异常时的替代启动**：本机 Docker Desktop 迁移 `vm-data` 后 virtiofs 挂载报 `Invalid argument`（纯 ASCII 路径亦如此），可使用无 bind mount 方式把数据灌入容器原生文件系统：`D:/Anaconda3/python.exe scripts/docker_run_nobind.py --recreate`（端口同为 8001）。正常机器直接用上面的 `docker compose` 即可。
- 存储位置与内存：本机 `DataFolder=D:\Docker`，虚拟磁盘位于 `D:\Docker\vm-data\DockerDesktop.raw`（上限 32GB）。注意 Docker Desktop 禁止把磁盘镜像放在安装目录内（`D:\Docker\Docker\vm-data` 会被拒绝）。`MemoryMiB` 设为 `4096`（16GB 主机更稳；设 8192 时宿主可用内存紧张曾导致 VM 崩溃退出）。
- 基础镜像 `python:3.11-slim` 若 Docker Hub 直连失败，可在 Docker Engine 配 `registry-mirrors`；pip 源通过环境变量 `PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/` 传给 build arg。
- `.env` 可选：不存在时 compose 不报错，`/chat` 走降级模式（容器内判官默认仍受 key/连通性约束，实测本地 `LLM_API_KEY` 非空即可启用）。
- 容器内无 GPU，默认 `RERANK_MODEL=BAAI/bge-reranker-base` 走 CPU，单题约 1–2s；要快就把 `.env` 改成 `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`（ONNX int8，但需同步重标定拒答阈值）。

接口总览：`GET /health`、`GET /api/overview`、`GET/PUT /api/llm/config`、`POST /api/llm/test`、`POST /ingest`、`POST /ingest/upload`、`GET /ingest/{job_id}`、`POST /chat`（`mode=stream` SSE / `mode=json`）、`POST /eval`。

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"query":"机动车驾驶证记分周期是多长时间？","mode":"json"}'
curl -s -N -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"query":"绍兴市汽车反光号牌多少钱？","mode":"stream","city":"绍兴"}'
```

## 复现命令

```bash
D:/Anaconda3/python.exe scripts/run_ingest.py           # 解析清洗切分 + 建双索引（当前全量 1396 chunks，含跨页表格合并）
D:/Anaconda3/python.exe scripts/make_eval_set_v2.py     # 生成/校验评测集 v2（100 条，含 25 条口语）
D:/Anaconda3/python.exe scripts/run_eval.py             # A/B/C/D 对照评测 → docs/eval_report.md
D:/Anaconda3/python.exe scripts/calibrate_threshold.py  # 拒答阈值标定 → data/eval/threshold_calibration.json
D:/Anaconda3/python.exe scripts/ocr_accuracy.py         # OCR 退化抽样字符准确率
D:/Anaconda3/python.exe scripts/run_benchmark.py --n 30 # /chat 压测（需先起服务）
D:/Anaconda3/python.exe scripts/stats_logs.py           # 请求日志统计
D:/Anaconda3/python.exe scripts/sample_faithfulness.py  # 分层抽 30 条：LLM 判官评分 / 无 key 时降级核对表
D:/Anaconda3/python.exe scripts/eval_refusal_judge.py   # 对比纯阈值 vs 阈值+LLM判官的拒答率/误拒率（含短口语探针）
D:/Anaconda3/python.exe -m pytest tests -q              # 58 个单测
```

## 关键假设与已知限制

- 无 `LLM_API_KEY` 时 `/chat` 返回检索片段 + 引用（`degraded=true`），LLM 拒答判官与忠实度判官自动关闭；填入 `.env` 且 LLM 服务可达时自动启用（开关 `LLM_JUDGE_ENABLED` / `LLM_FAITHFULNESS_ENABLED`）。本地 llama-server 复现要点：`.env` 用 `LLM_API_KEY=ollama`（llama.cpp 默认不校验，非空即视为启用）、`LLM_BASE_URL=http://localhost:11434/v1`、`LLM_MODEL=qwen3.5-9b`；服务端需 `--alias qwen3.5-9b --jinja -rea off -c 8192 -np 1 -ngl 99` 启动，且 `D:\Docker\llama-cuda` 须含 `cudart64_12.dll`/`cublas64_12.dll`/`cublasLt64_12.dll`（本机由 `D:\Anaconda3\Lib\site-packages\torch\lib` 复制）。评测脚本开跑前会 ping LLM 预检，不可达直接退出不覆盖旧文件。
- 拒答口径：旧 558 块纯阈值基线（A/B 向量余弦 `0.63` 拒答 0.6667，C/D 重排 `0.93` 拒答 0.8000）；当前 1396 块主表已启用 LLM 判官（四配置拒答准确率均 1.0，误拒率 A 0.0667 / B 0.0500 / C/D 0.0167，unknown=0）。原跨页条款列表丢失上级标题导致「闯红灯扣几分」错答 3 分的坏例已修复并重入库，实测答「一次记 6 分」。
- 提示词当前为 `v1.1`（2026-12-28 补完整性/限制条件约束），主表与 30 条忠实度抽样均已在 v1.1 下重跑对齐；口语规范化词表扩展 8 条高频俗称（长短语精准匹配），使 C 配置口语 R@5 0.8043→0.9783、口语误拒 0.0870→0.0000，核心 75 条指标零退化。
- 云端 API 失败自动回退：当 `provider=api` 且调用失败、本地 profile 已配置且 `LLM_API_FALLBACK_TO_LOCAL=true` 时，自动用本地模型重试（JSON/SSE 均支持），响应标记 `generation_source=llm_local_fallback`、`degraded=true`、`llm_provider=local`；本地也失败才降级返回检索片段。流式已输出部分内容后中断不发回退，保持 `STREAM_INTERRUPTED` 语义。
- 评测口径注意：当前主表（1396 块索引）与 §6（2026-12-25 旧 558 块索引、提示词 v1.0）不是同一基线，不能逐项比较；本轮主表 C/D 检索 P95 含本地 LLM 与重排器共用 GPU 的显存竞争开销，不能当作纯检索性能。`scripts/run_eval.py` 重跑前会自动备份旧报告到 `data/eval/backups/`，并把 §6 从 `docs/eval_report_section6.md` 合并回报告；LLM 预检失败会直接中止，避免产出降级混杂指标。
- 多模态新增图片 OCR 上传（PNG/JPG/JPEG/WebP/BMP/TIF/TIFF）：复用 RapidOCR，多页 TIFF/动图已支持逐帧 OCR 并记录真实页码；合成样张端到端验证（入库→索引→引用标签 `kind=ocr`）；真实拍照/印章/表格线/低清图片、以及单条短 OCR 块在 BM25 下可能无命中（向量可命中）尚未覆盖。
- 模型服务切换：本地 llama-server 与真实云端 API（DeepSeek `https://api.deepseek.com/v1`，模型 `deepseek-flash` / `deepseek-v4-pro`）均实测可用（2026-12-28）：`/api/llm/test` → `PUT /api/llm/config` → `/chat` JSON/SSE → 判官与忠实度判官 → 真实 401 故障触发回退 local 全链路通过，未使用模拟响应。API 调用增加 429/5xx/传输抖动指数退避重试（最多 2 次）、密钥防回显脱敏（`sanitize_error`）、默认超时 120s（`.env` 可覆盖）。运行时配置落盘 `data/runtime/llm_config.json` 含明文 key（已 gitignore，类 Unix 默认 0600；Windows 仅继承 NTFS ACL），切换后判官/探针缓存会失效重算，但不会自动重跑评测；本地 A/B/C/D 主表仍为 `local/qwen3.5-9b` 口径，云端口径需另行重跑。
- 3 份扫描件为官方文本 PDF 退化生成的无文本层副本，OCR 准确率只代表退化文本页，不代表真实扫描件（146 号令）质量。
- Docker：镜像已构建并在容器内实测通过（端口 8001，容器内本地回退 profile 用 `host.docker.internal:11434`，provider 与云端 key 由 `.env` 注入，不再硬编码 `LLM_PROVIDER=local`）。本机 Docker Desktop 的 virtiofs 目录挂载异常（`Invalid argument`），本机验证容器使用 `scripts/docker_run_nobind.py` 无 bind mount 方式运行，数据更新需重跑该脚本 `--recreate` 或手动 `docker cp`。

详见 `docs/eval_report.md`（指标与坏例）、`docs/design.md`（设计取舍）、`docs/blockers.md`（状态与遗留）、`docs/faithfulness_sample30.md`（30 条人工抽样核对）。
