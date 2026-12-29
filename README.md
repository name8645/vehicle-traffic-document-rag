# 基于混合检索与评测闭环的车辆交管多模态知识库 RAG 系统

面向车辆与交通管理领域文档的可溯源问答系统。支持文本 PDF、扫描件 PDF、含表格网页与上传图片（PNG/JPG/JPEG/WebP/BMP/TIF/TIFF）四类模态入库，提供「混合检索 + 重排 + 带引用生成/拒答」在线链路，配套自建 100 条评测集、A/B/C/D 对照实验、本地/云端模型运行时切换与 Docker 部署。

## 1. 核心能力与当前实测基线

| 维度 | 现状 |
|---|---|
| 语料与索引 | 22 份文档 / 300 页 + 可上传图片；当前双索引 **1396 blocks / 1396 blocks**（text 1032 / ocr 344 / table 20），`/health` warnings=[] |
| 在线链路 | query → 向量 top20 + BM25 top20 → RRF 融合 → cross-encoder 重排 top5 → 带引用上下文 → LLM 生成（含「限制条件」段）→ 拒答控制 → JSON / SSE |
| 模型服务 | 本地 llama-server（`qwen3.5-9b`）与真实云端 DeepSeek（`deepseek-flash` / `deepseek-v4-pro`）运行时切换；API 失败自动回退本地，再失败降级检索片段 |
| 评测集 | v2 共 100 条：冻结 v1 核心 75 条 + 25 条短口语（10 条原探针固化 + 15 条新造，含 2 条库外拒答），锚点全部命中 |
| 主表（1396 块 + v2 + 提示词 v1.1 + 判官 + 忠实度判官，local 口径） | Recall@5 A 0.8253 / B 0.8614 / **C 0.9398 / D 0.9398**；拒答准确率四配置均 1.0000；误拒率 A 0.0964 / B 0.0602 / **C/D 0.0120**；忠实度 C/D 1.0000；C/D 短口语 R@5 0.9783、误拒 0.0000 |
| 测试与验收 | `pytest tests -q` **74 passed**；`scripts/docker_acceptance.py --cleanup` **18/18 PASS** 且自动恢复 1396 块干净态 |

两条主线：

- **离线入库**：采集 → 解析（文本 / OCR / 跨页表格还原）→ 清洗 → 结构感知切分 → 元数据挂载 → Chroma 向量 + BM25 双索引。
- **在线问答**：检索 → 重排 → 拒答判定（标定阈值 + LLM 无依据判官）→ 引用组装 → LLM 生成 / 自拒答识别 → SSE 流式或 JSON 响应。

详细指标、坏例与设计取舍见 `docs/eval_report.md`、`docs/design.md`、`docs/blockers.md`。

## 2. 目录结构

```
.
├── app/                           后端源码（FastAPI）
│   ├── main.py                    应用入口、异常注册、静态前端托管
│   ├── config.py                  路径、切分、检索阈值、模型与开关
│   ├── schemas.py                 全链路 Pydantic 数据契约
│   ├── errors.py                  统一错误信封（AppError / 422 / HTTP / 500）
│   ├── llm_config.py              本地/API 双档配置读写、掩码与原子切换
│   ├── logging_utils.py           请求级观测日志
│   ├── evaluator.py               A/B/C/D 对照评测执行器
│   ├── api/                       health / ingest / chat / eval / ui / llm 路由
│   ├── ingest/                    parser / ocr / pdf_table / table_parser / cleaner / chunker / pipeline / base
│   ├── retrieval/                 vector_store / bm25_index / rrf / reranker / query_rewrite / hybrid
│   ├── generation/                prompts / citations / refusal / llm（含降级与重试）/ judge（拒答与忠实度）
│   └── static/dist/               Vue 3 前端生产构建产物（由 / 与 /assets 提供）
├── frontend/                      Vue 3 + Element Plus + Vite 前端源码（中文界面）
├── data/
│   ├── raw/                       原始文档 + sources.csv + uploads/
│   ├── processed/                 chunks.jsonl / ingest_stats.json / parse_samples.json / ocr_cache
│   ├── index/                     Chroma 向量库 + bm25.pkl
│   ├── eval/                      eval_set.json（v2 100 条）、阈值标定、预测与抽样结果
│   └── runtime/                   llm_config.json（运行时切换配置，含明文 key，已 gitignore）
├── docs/                          方案书、设计说明、评测报告、状态与遗留清单、忠实度抽样
├── scripts/                       入库、造题、评测、OCR 准确率、压测、统计与 Docker 部署/验收脚本
├── tests/                         9 个 pytest 测试模块（74 个用例）
├── models/                        本地权重（bge-small-zh-v1.5、bge-reranker-base、mmarco ONNX）
├── Dockerfile / docker-compose.yml / .dockerignore
├── requirements.txt / requirements-ocr.txt / .env.example / .gitignore
└── README.md
```

缓存目录 `huggingface_cache/`、`modelscope_cache/`、`pip_cache/` 与权重目录默认留在项目内，不占 C 盘；`models/` 与 `.env*` 已被 `.gitignore` 排除。

## 3. 环境要求

| 项 | 要求 |
|---|---|
| Python | 3.11+（容器为 3.11-slim；本机开发验证于 `D:/Anaconda3/python.exe` 3.14.6，torch 2.11.0+cu128 CUDA 可用） |
| 核心依赖 | `requirements.txt` 已锁版本（fastapi 0.168.4、pydantic 2.14.4、chromadb 1.5.9、sentence-transformers 6.3.0 等）；宿主机 CUDA 版 torch 勿用该文件覆盖 |
| OCR 依赖 | `requirements-ocr.txt`（RapidOCR ONNX + opencv + pillow）；主线文本/表格不装也能跑 |
| 模型权重 | `models/` 下三个本地模型已就绪；缺失时运行 `scripts/download_models.py`（ModelScope + hf-mirror） |
| 前端构建 | Node.js（本机 `D:/nodejs`）与 npm；生产产物已提交在 `app/static/dist/`，不重新构建也能直接启动 |
| LLM 服务 | 云端 OpenAI 兼容 API（当前 `.env` 为 DeepSeek）或本地 llama-server / Ollama（11434） |
| Docker | Docker Desktop / Engine 29.x；镜像含 CPU 版 `torch==2.16.0+cpu` 与 RapidOCR，约 3.53GB |
| 磁盘与内存 | 权重约 1.3GB，镜像约 3.53GB；宿主建议保留 4GB+ 可用内存，Docker VM 内存上限建议 4096MB |

## 4. 配置说明

配置来源优先级（低到高）：`Settings` 默认值 → `.env` 环境变量 → 环境变量 `LOCAL_LLM_*` / `API_LLM_*` → `data/runtime/llm_config.json`（前端「模型服务」面板保存）→ 容器 `environment` 强制覆盖项。

| 配置组 | 关键项 | 说明 |
|---|---|---|
| 路径 | `PROJECT_ROOT`、`RAW_DIR`、`PROCESSED_DIR`、`INDEX_DIR`、`EVAL_DIR`、`LOG_DIR`、`MODELS_DIR` | 默认均相对项目根目录 |
| 切分 | `CHUNK_MIN_CHARS=400`、`CHUNK_MAX_CHARS=800`、`CHUNK_OVERLAP_RATIO=0.10` | 结构感知切分参数 |
| 检索 | `VECTOR_TOP_K=20`、`BM25_TOP_K=20`、`RRF_K=60`、`RERANK_TOP_K=5`、`COLLOQUIAL_EXPAND_ENABLED=true` | 口语规范化词表默认开启 |
| 拒答阈值 | `REFUSE_SCORE_THRESHOLD=0.63`、`REFUSE_RERANK_THRESHOLD=0.93`、`LLM_JUDGE_ENABLED=true`、`LLM_JUDGE_MAX_HITS=5` | 阈值 + LLM 无依据判官联合口径，判官异常回退阈值 |
| 模型 | `EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5`、`RERANK_MODEL=BAAI/bge-reranker-base` | 优先加载 `models/<名称>`，缺失时回退 HF 名称 |
| 双档 LLM | `LLM_PROVIDER=api\|local`、`LLM_BASE_URL`、`LLM_MODEL`、`LLM_API_KEY`、`LLM_TIMEOUT=120` | 当前生效配置；`LOCAL_LLM_*` / `API_LLM_*` 为两套持久化档位 |
| 降级与判官 | `LLM_FALLBACK_ENABLED=true`、`LLM_API_FALLBACK_TO_LOCAL=true`、`LLM_FAITHFULNESS_ENABLED=true` | API 失败先切本地 profile，再失败返回检索片段；流式已输出内容后中断发 `STREAM_INTERRUPTED` |
| OCR | `OCR_ENABLED=true`、`OCR_LANG=ch`、`OCR_DPI=200` | 扫描 PDF 与上传图片共用 RapidOCR |

`.env` 复制自 `.env.example` 后填写，不入库。运行时切换通过前端「模型服务」面板或 `PUT /api/llm/config`，密钥在 GET 响应中仅掩码回显（如 `sk-****d2`）。云端异常统一经 `sanitize_error` 脱敏，对 429/5xx/传输异常指数退避最多 2 次，401/400 不重试。

## 5. 安装与启动步骤

### 5.1 本地启动（conda / Anaconda）

```bash
# 1) 安装依赖（首次）
D:/Anaconda3/python.exe -m pip install -r requirements.txt
D:/Anaconda3/python.exe -m pip install -r requirements-ocr.txt   # 需要扫描件/图片 OCR 时

# 2) 配置 .env（复制模板并填 LLM_API_KEY）
cp .env.example .env

# 3) 启动后端（GPU 统一入口 / 普通 uvicorn / 开发热重载）
D:/Anaconda3/python.exe scripts/start_gpu.py                          # 强制 D:\Anaconda3 + GPU PyTorch + LLM 预检
D:/Anaconda3/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
D:/Anaconda3/python.exe -m uvicorn app.main:app --reload --port 8000   # 开发热重载
```

> 本机注意：当前系统 `PATH` 中裸 `python` 可能解析到 WorkBuddy 自带的 Python 3.13 而非 `D:\Anaconda3`。`scripts/start_gpu.py` 即使被裸 `python` 调用也会自动切回 `D:\Anaconda3\python.exe` 重新执行，并校验 `torch+cu` 与 `cuda.is_available()`；其它脚本也请始终使用 `D:/Anaconda3/python.exe`。

若需要生成与判官也走 GPU，先在本机启动 CUDA 版 llama-server（如 `D:\Docker\llama-cuda\llama-server.exe`，`-ngl 99 --port 11434 --alias qwen3.5-9b`），并在前端「模型服务」面板切换到 `local`（或 `PUT /api/llm/config`）。OCR 使用 RapidOCR（onnxruntime CPU 推理），向量编码与 CrossEncoder 重排自动使用 `cuda:0`。

打开 `http://127.0.0.1:8000/` 使用前端，接口文档在 `http://127.0.0.1:8000/docs`。

若需从零重建索引：先放好 `data/raw/` 与 `sources.csv`，执行 `D:/Anaconda3/python.exe scripts/run_ingest.py`。

### 5.2 前端重新构建（可选）

```bash
cd frontend
npm install      # .npmrc 已配置国内镜像与 D:/npm-cache 缓存
npm run build    # 输出到 app/static/dist
npm run dev      # 可选开发模式（127.0.0.1:5173，自动代理到 8000）
```

### 5.3 Docker 启动

见第 8 节。本机 Docker Desktop 文件共享异常时，用无挂载脚本启动；正常机器直接用 compose。

## 6. 常用命令

```bash
# 服务与测试
D:/Anaconda3/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
D:/Anaconda3/python.exe -m pytest tests -q                      # 80 个后端单测
npm --prefix frontend run test:unit                            # 5 个前端宽度/上传边界单测
npm --prefix frontend run build                                # 构建前端到 app/static/dist
D:/Anaconda3/python.exe scripts/verify_composer_attachments.py # 16 项浏览器端到端验收（不破坏 1396 索引）

# 数据与评测
D:/Anaconda3/python.exe scripts/run_ingest.py                   # 全量解析切分 + 双索引重建（1396 chunks）
D:/Anaconda3/python.exe scripts/make_eval_set_v2.py             # 生成并校验评测集 v2（100 条）
D:/Anaconda3/python.exe scripts/calibrate_threshold.py          # 拒答阈值标定
D:/Anaconda3/python.exe scripts/run_eval.py --configs A,B,C,D   # 主表 → docs/eval_report.md（自动备份旧报告并预检 LLM）
D:/Anaconda3/python.exe scripts/sample_faithfulness.py          # 30 条忠实度抽样；--merge-review 合并人工复核
D:/Anaconda3/python.exe scripts/eval_refusal_judge.py --config C
D:/Anaconda3/python.exe scripts/ocr_accuracy.py                 # 退化抽样 OCR 字符准确率
D:/Anaconda3/python.exe scripts/run_benchmark.py --n 30         # /chat 压测（需服务在线）
D:/Anaconda3/python.exe scripts/stats_logs.py                   # 请求日志统计

# Docker
PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ docker compose build app
D:/Anaconda3/python.exe scripts/docker_run_nobind.py --recreate [--build] [--save-uploads]
D:/Anaconda3/python.exe scripts/docker_acceptance.py --cleanup  # 18 项验收 + 恢复 1396 干净态
```

## 7. API 总览

| 方法与路径 | 用途 |
|---|---|
| `GET /health` | 状态、`index_counts`、`warnings` 与当前生效模型配置 |
| `GET /api/overview` | 文档清单、类型统计、双索引就绪、LLM 可达性与双档配置 |
| `GET/PUT /api/llm/config` | 查询/保存并切换 local/api 档位（密钥掩码） |
| `POST /api/llm/test` | 测试表单配置连通性（不落盘、不切换） |
| `POST /ingest` | 按 `path` / `doc_ids` 后台入库，返回 `job_id` |
| `POST /ingest/upload` | 上传 PDF/HTML/图片并自动识别类型，返回 `job_id` |
| `GET /ingest/{job_id}` | 查询 `queued→parse→vector_index→bm25_index→done/failed` 进度 |
| `GET /api/attachments/limits` | 查询聊天附件四类格式、分类型大小、单轮数量与知识库入库上限 |
| `POST /api/attachments` | multipart 上传单个聊天附件（字段 `file`），202 返回 `AttachmentInfo`（初始 `queued`），后台解析 |
| `GET /api/attachments/{id}` | 查询附件状态 `queued/processing/ready/failed`、进度、提取字数、预览标记与错误信息 |
| `POST /api/attachments/{id}/retry` | 仅对 `failed` 附件重试（`retry_count+1`），其余状态返回 409 |
| `DELETE /api/attachments/{id}` | 删除附件元数据、原文件、解析片段和预览；不存在返回 404（前端重复移除幂等处理） |
| `GET /api/attachments/{id}/preview` | 获取图片缩略图或视频首帧预览 JPEG/PNG（无预览 404） |
| `POST /chat` | `mode=stream`（SSE：`references→delta*→done/error`）或 `mode=json`；可选 `attachment_ids: string[]`（≤5） |
| `POST /eval` | 按评测集跑 A/B/C/D 对照评测 |

### 7.1 输入框附件与宽窄控制契约

- **入口迁移**：`KnowledgePanel.vue` 不再保留独立上传表单，只显示文档清单与「前往输入框上传」跳转；原 PDF/HTML/图片、30MB、标题、`doc_type`、任务轮询与重建索引链路完整迁入 `ChatPanel.vue` 内的 `AttachmentComposer.vue`（「上传并入库」模式），接口仍为 `POST /ingest/upload`。
- **随问题附带（默认模式）**：输入框内点击「添加附件」、拖拽文件到输入框或粘贴截图触发上传。客户端把就绪项的 `attachment_ids` 连同 `query/top_k/config/city/use_rewrite` 传给 `/chat`。后端在 `/chat` 中只信任服务端按 ID 读取的解析结果，转成 `[附件] 文件名` 形式的 `RetrievedHit` 与知识库命中统一编号进上下文、引用列表、判官与离线摘录降级；SSE `references`/`done`、JSON `ChatResponse.attachment_ids` 和请求日志均回传附件 ID。单次注入模型的附件正文总预算 3600 字符（防止撑爆 8192 上下文）。
- **限制**：图片 20MB（`.png/.jpg/.jpeg/.webp/.bmp/.tif/.tiff`）、文档 30MB（`.pdf/.docx/.txt/.md/.html/.htm`）、音频 50MB（`.mp3/.wav/.m4a/.ogg/.flac`，≤30 分钟）、视频 100MB（`.mp4/.mov/.webm/.mkv`，≤10 分钟）；单轮最多 5 个、文件名最长 120 字符。服务端同步拦截空文件、错误容器头/改后缀、损坏图片与 PDF、超限大小（413）与不支持类型（422）；后台解析失败进入 `failed`（带 `error_code/error_message`），不会污染全局知识库索引。
- **视频/音频边界**：视频用 OpenCV 抽最多 4 个关键帧 OCR；当前文本 LLM 不直接接收视频像素。音频默认上传保存并传明确标注的元数据块，**只有**配置 `ATTACHMENT_WHISPER_MODEL`（且安装 `faster-whisper`）后才传语音转写文本，绝不伪造转写。
- **附件上下文错误码**：不存在/已删除返回 404 `ATTACHMENT_NOT_FOUND`；仍处理中返回 409 `ATTACHMENT_NOT_READY`；解析失败返回 422 `ATTACHMENT_FAILED`；单次超过 5 个或 ID 含路径分隔符返回 422。UI 在存在上传中/解析中/失败附件时拦截「发送」，须先等待、重试或移除。
- **宽窄调节**：源码原无输入框宽窄控件（`App.vue` 的 `isNarrow` 是左侧栏 1100px 抽屉断点，未反转）。新增窄/标准/宽三档映射 640/820/980px，所有档位限制在 `[640, 980]`，宽档保持原 `max-width: 980px`，窄屏继续由外层容器宽度约束。

所有错误统一为 `{"code","message","detail"}` 信封。示例：

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"query":"机动车驾驶证记分周期是多长时间？","mode":"json"}'
curl -s -N -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"query":"绍兴市汽车反光号牌多少钱？","mode":"stream","city":"绍兴"}'
```

## 8. Docker 部署说明

### 8.1 标准部署（正常机器）

```bash
PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ docker compose build app
docker compose up -d --no-build
docker compose ps                       # 等待 healthy
curl -s http://127.0.0.1:8001/health
```

### 8.2 本机无挂载部署（virtiofs 异常时）

本机 Docker Desktop 迁移 `vm-data` 后 virtiofs bind mount 报 `Invalid argument`（纯 ASCII 路径同样失败），改用 `docker cp` 灌数据：

```bash
D:/Anaconda3/python.exe scripts/docker_run_nobind.py --recreate [--save-uploads]
D:/Anaconda3/python.exe scripts/docker_acceptance.py --cleanup
```

两条路径已对齐：宿主机端口 `8001→8000`；容器本地回退 profile 强制 `LOCAL_LLM_BASE_URL=http://host.docker.internal:11434/v1` 并配置 `extra_hosts: host.docker.internal:host-gateway`；provider 与云端密钥由 `.env` 注入（`.env` 缺失时 compose `required: false`、nobind 跳过 `--env-file`）；灌入/挂载清单对应 `data/raw`、`data/processed`、`data/index`、`data/eval`、`models`；`huggingface_cache` 非空时同步灌入。

**数据持久化差异**：compose 用 bind mount 实时共享宿主 `data/`，上传文件直接落 `data/raw/uploads`；nobind 下 `/app/data` 在容器可写层，`--recreate` 会丢弃运行期新上传文件，重建前加 `--save-uploads` 回拷到 `data/backup_docker_uploads_<时间戳>/`，并把文件放回 `data/raw/uploads` 才能随下一次重建恢复索引。验收脚本带 `--cleanup` 时会自动重建容器恢复 1396 块干净态。

### 8.3 可复现性要点

- 基础镜像 `python:3.11-slim`；builder 分三层缓存：CPU 版 `torch==2.16.0+cpu`（实测锁定，官方 PyTorch CPU 源）→ `requirements-ocr.txt` → `requirements.txt`。PyPI 的 Linux torch 默认捆绑 CUDA，故单独走 CPU 源。
- 所有 Python 依赖在 `requirements*.txt` 中精确锁版本；`.dockerignore` 排除 `models/`、`.env`、`frontend/`、`docs/`、`tests/`、缓存与日志，构建上下文仅含 `app/` 与 `scripts/`。
- 可选 `ollama` 服务位于 `local-llm` profile，默认不启动；`ollama:latest` 不保证跨时间可复现，正式启用前请改为固定 tag。
- 宿主 8000 留给本地后端，容器映射 8001，两边可并存；容器 `restart: unless-stopped`，启动顺序上不依赖额外服务，但 API 故障回退本地需宿主机 llama-server（11434）在线。
- 存储位置：本机 Docker `DataFolder=D:\Docker`，虚拟磁盘在 `D:\Docker\vm-data`（不可放在安装目录 `D:\Docker\Docker` 内）；`MemoryMiB=4096`。
- 验收：`scripts/docker_acceptance.py --cleanup` 覆盖宿主模型在线、容器代码版本、健康与 overview、配置掩码、真实 `/api/llm/test`、`/chat` JSON（核心/口语/拒答）与 SSE、前端与静态资源、中文图片上传 OCR、真实 401 自动回退本地且密钥无回显、容器日志 0 ERROR 与收尾恢复。

## 9. 注意事项与已知限制

1. **主表口径**：当前 A/B/C/D 主表为 `local/qwen3.5-9b` 口径；云端 DeepSeek 已实测问答/判官/回退链路，但未按云端重跑主表（费用与口径不同）。旧 558 块纯阈值基线见 `docs/eval_report.md` §6，不可与当前主表逐项比较。
2. **长尾坏例**：C 配置剩余 2 条多跳坏例（`multi_hop_004` 第二跳未进 top20、`multi_hop_008` 判官误拦）；多跳 query 分解未实现。
3. **同源自评偏宽**：忠实度判官与生成器同用 `qwen3.5-9b`，30 条人工复核结论列留「待人工核对」；旧索引独立人工核对为 26 合格 / 4 部分覆盖（0.8667），失分主因是漏限制条件，已由提示词 v1.1 改善。
4. **扫描与图片样本**：3 份扫描件为官方文本 PDF 退化生成的模拟件，OCR 97.80% 不代表真实拍照/印章/低清扫描质量；单条短 OCR 块在 BM25 下可能无命中（向量可命中）。
5. **并发与延迟**：容器内 CPU 重排 + 云端 API，单题端到端约 6–19s（`deepseek-v4-pro` 实测最高 81s，不建议默认）；4 并发在重排处串行（旧压测 P95 1193ms），高并发吞吐受限。
6. **密钥存储**：`data/runtime/llm_config.json` 明文保存 key（已 gitignore，类 Unix 默认 0600，Windows 继承 NTFS ACL）；接口仅返回掩码，换机与备份时注意该文件。
7. **Docker Desktop GUI**：本机 29.x 在混合显卡（AMD 核显 + NVIDIA 独显）上 Electron GPU 进程崩溃，GUI 弹 Error 窗口；引擎与容器不受影响，按第 8.2 节命令行使用即可。根治需降级 Docker Desktop 4.61.0 并保留 `DisableHardwareAcceleration=always`。

## 10. 文档索引

- `docs/RAG项目方案书_车辆交管文档知识库.md`：总体方案
- `docs/项目执行方案.md`：实施计划
- `docs/design.md`：架构、关键设计取舍与验证记录
- `docs/eval_report.md`：A/B/C/D 主表、坏例分析与旧基线（§6）
- `docs/faithfulness_sample30.md`：30 条忠实度分层抽样核对表
- `docs/blockers.md`：当前状态快照、已解决项与真正遗留问题
