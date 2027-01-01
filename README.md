# 基于混合检索与评测闭环的车辆交管多模态知识库 RAG 系统

面向车辆与交通管理领域法规、规章、地方标准与国标文档的可溯源问答系统。后端基于 FastAPI + Chroma + BM25 + CrossEncoder 重排，前端基于 Vue 3 + Element Plus，支持本地 GPU（llama-server `qwen3.5-9b`）与云端 OpenAI 兼容 API（DeepSeek 等）运行时切换与自动降级。

核心能力：
- **知识库入库**：支持文本 PDF、扫描件 PDF/图片 OCR、表格网页（HTML）解析与结构感知切分，构建向量 + BM25 双索引。
- **输入框多模态问答**：输入框内可直接附带图片、文档、音频、视频进行提问（附件解析结果与库内检索命中统一编号、引用与判官复核），也可在输入框内切换「上传并入库」把 PDF/HTML/图片写入全局知识库。原知识库页的独立上传卡片已迁入输入框。
- **可溯源与拒答控制**：检索重排后经标定阈值 + LLM 无依据判官联合判定拒答，生成带编号引用的回答（含「限制条件」段），支持 JSON 与 SSE 流式输出。
- **评测与验收闭环**：自建 v2 100 条评测集、A/B/C/D 四配置对照实验、忠实度抽样与 Docker 端到端验收脚本。
- **可选 Agent 编排（LangGraph）**：在不改动原 `/chat` 主链路的前提下，新增基于 `langgraph` 的「路由 → 工具调用（≤2 轮）→ 拒答判定 → 生成」图与只读工具 `POST /agent/chat`，详见 §8。
- **显式规划-执行-验证 Agent（PEV）**：`POST /runs` + `POST /runs/{id}/approve` + `GET /runs/{id}/trace`，16 个分级工具（L0/L1/L2）经注册中心校验，L2 导出必须人工审批，断点可恢复、轨迹可回放。
- **视觉与证据链**：`app/vision/` 提供 VLM 网关（本地/云端）、OCR 版面 bbox、图像质量门禁、YOLO 检测/车牌脱敏/表格结构/视频事件驱动采样/ASR 工具；`app/evidence/` 提供统一证据台账与 `evidence_id` 校验；`ModelManager` 在 8 GB 显存上执行 Mode T/V/C 互斥预检。
- **会话记忆与多轮指代**：`app/agent/memory.py` + `/sessions`，支持会话内追问与指代消解。
- **测试与安全平台**：`eval_platform/` 四维评测（检索/视觉/VQA/Agent 轨迹）+ 门禁；`scripts/chaos_drill.py`、`security_eval.py`、`security_scan.py`；`.github/workflows/` 双层 CI；视觉基准与 180 条 Agent 任务集（`data/eval/benchmarks/`）。

## 1. 当前实测基线

| 维度 | 现状 |
|---|---|
| 语料与索引 | 22 份文档 / 300 页；当前双索引 **1396 blocks / 1396 blocks**（text 1032 / ocr 344 / table 20），`/health` `warnings=[]` |
| 在线链路 | query（可带 `attachment_ids`）→ 向量 top20 + BM25 top20 → RRF 融合 → 重排 top5 → 合并服务端附件片段 → 拒答判定 → 带引用生成 / 降级摘录 → JSON / SSE |
| 模型服务 | 本地 llama-server（`qwen3.5-9b`，GPU）与云端 DeepSeek（`deepseek-flash` / `deepseek-v4-pro`）运行时切换；API 失败自动回退本地，再失败降级检索片段并脱敏报错 |
| 输入框能力 | 随问题附带四类附件（单次 ≤5 个）；知识库入库上传（PDF/HTML/图片 ≤30MB）内置在输入框；输入框宽窄三档 640 / 820 / 980px |
| 评测集 | v2 共 100 条：冻结 v1 核心 75 条 + 25 条短口语（含 2 条库外拒答），锚点全部命中 |
| 主表（1396 块 + v2 + 提示词 v1.1 + 判官 + 忠实度判官，local GPU 口径） | Recall@5 A 0.8253 / B 0.8614 / **C 0.9398 / D 0.9398**；拒答准确率四配置均 1.0000；误拒率 A 0.0964 / B 0.0602 / **C/D 0.0120**；忠实度 0.95 / 0.90 / **C/D 1.0000**；C/D 短口语 R@5 0.9783、误拒 0.0000 |
| 测试与验收 | 后端 `pytest` **155 passed**（22 个测试文件，含 MS0–MS5 新增回归；约 54s）；前端 Node 单测 **5 passed**、生产构建成功（vendor 分包后主包 58 kB，`vendor-element` 951 kB 仍有体积告警）；Playwright 浏览器端到端验收 **16/16 PASS**；故障注入 **6/6**；安全对抗 **34/34**；三大演示场景连续 **3/3** 轮全 PASS；Docker 验收 `scripts/docker_acceptance.py --cleanup` **18/18 PASS**（2027-01-01 重建镜像后复验，含 MS5 代码，另本地模型档补测 6/6） |
| 视觉/Agent 能力 | VLM 网关与显存互斥调度、OCR bbox/质量门禁、视频事件驱动采样、16 工具注册中心与 PEV 规划-执行-验证、L2 审批/断点恢复、会话记忆；VQA/mAP/CER/Agent TCR 真机指标待模型权重与全量评测（见 `docs/测试与消融总报告.md` §8） |

两条主线：
- **离线入库**：采集 → 解析（文本 / OCR / 跨页表格还原）→ 清洗 → 结构感知切分 → 元数据挂载 → Chroma 向量 + BM25 双索引。
- **在线问答**：检索 → 重排 → 合并本轮聊天附件片段 → 拒答判定（标定阈值 + LLM 无依据判官）→ 引用组装 → LLM 生成 / 自拒答识别 → SSE 流式或 JSON 响应。

详细指标、坏例与设计取舍见 `docs/eval_report.md`、`docs/design.md`、`docs/blockers.md`。

## 2. 目录结构

```
.
├── app/                           后端源码（FastAPI）
│   ├── main.py                    应用入口、统一异常处理、路由注册、静态前端托管
│   ├── config.py                  路径、切分、检索阈值、模型与开关
│   ├── schemas.py                 全链路 Pydantic 数据契约（含 ChatRequest.attachment_ids）
│   ├── errors.py                  统一错误信封（AppError / 422 / HTTP / 500）
│   ├── attachment_store.py        聊天附件落盘、容器头/大小校验、四类解析、清理与 RetrievedHit 组装
│   ├── llm_config.py              本地/API 双档配置读写、掩码与原子切换
│   ├── logging_utils.py           请求级观测日志（写 logs/requests.jsonl）
│   ├── evaluator.py               A/B/C/D 对照评测执行器
│   ├── api/                       health / ingest / chat / attachments / eval / ui / llm / agent / sessions / runs 路由（/api/v1 同构别名）
│   ├── agent/                     编排包：graph（旧 LangGraph 工具路由）、planner / executor / verifier / pev_graph（PEV）、checkpoint、memory、state、llm_adapter、tools/（registry + catalog 16 工具 + 分组实现 + legacy）
│   ├── vision/                    视觉层：vlm_client、model_manager、ocr_layout、image_quality、detector、plate、table_struct、video_events、asr、multimodal_index
│   ├── evidence/                  证据台账：models（BoundingBox/EvidenceItem/VideoEvent 等）、store（SQLite evidence_id 校验）
│   ├── ingest/                    parser / ocr / pdf_table / table_parser / cleaner / chunker / pipeline / base
│   ├── retrieval/                 vector_store / bm25_index / rrf / reranker / query_rewrite / hybrid
│   ├── generation/                prompts / citations（matched_quote）/ refusal / llm（含降级、脱敏、重试与工具调用 chat_message）/ judge
│   └── static/dist/               Vue 3 生产构建产物（已纳入 Git，由后端 / 与 /assets 直接托管）
├── eval_platform/                 统一评测平台：metrics（CER/mAP/R@5/VQA/TCR）、runner（门禁与坏例）、报告渲染
├── frontend/                      Vue 3 + Element Plus + Vite 前端源码
│   ├── package.json / package-lock.json   依赖声明与 npm 锁文件
│   ├── vite.config.js             构建输出到 ../app/static/dist，开发代理 5173→8000
│   ├── src/
│   │   ├── App.vue                主框架、左侧设置栏（1100px 抽屉断点）、模型服务面板与页签切换
│   │   ├── api.js                 fetch / SSE / 附件上传查询删除预览封装与引用渲染
│   │   ├── attachmentRules.js     客户端附件格式、大小、数量边界校验
│   │   ├── composerWidth.js       输入框窄/标准/宽 640/820/980px 映射与 [640, 980] 边界约束
│   │   └── components/            ChatPanel.vue（输入框与消息流）、AttachmentComposer.vue（框内附件/入库）、KnowledgePanel.vue（库内文档清单）
│   └── tests/                     Node 内置 test runner 前端边界单测
├── tests/                         pytest 测试目录（22 个测试文件，155 个用例，含 MS0–MS5 回归与 test_agent.py）
├── scripts/                       入库、下载权重（download_models.py / download_models_v2.py）、造题、评测、压测、统计、GPU/视觉启动、Docker 部署/验收、eval_agent_vs_rag.py、benchmarks 生成与校验、chaos_drill、security_eval、security_scan、run_eval_platform、check_regression、run_demo_scenarios、export_platform_input、migrate_keys_to_env 等
├── examples/demo_assets/          三大演示场景的合成合规素材（50 页 PDF、横幅图、瞬态事件视频，由 run_demo_scenarios.py --generate-assets 生成）
├── data/
│   ├── raw/                       原始文档（text/scan/table/web）+ sources.csv + README.md；uploads/ 有上传时生成
│   ├── processed/                 chunks.jsonl / ingest_stats.json / parse_samples.json / ocr_cache
│   ├── index/                     Chroma 向量库 + bm25.pkl（可重建）
│   ├── eval/                      eval_set.json（v2 100 条）、阈值标定、预测、评测平台/安全/混沌/演示/基准报告与 backups/（历史报告快照）
│   ├── eval/benchmarks/           D-TextLayout / D-TrafficDet / D-VQA-Auto / D-Video-Event / agent_task_set.json（固定种子合成）
│   └── runtime/                   llm_config.json（运行配置）、attachments/、sessions.sqlite3、evidence.sqlite3、multimodal_index.sqlite3
├── docs/                          方案书、设计说明、架构说明书 v2、Agent 工具与权限规范、数据集卡、运维手册、测试与消融总报告、作品集、面试 20 问等
├── models/                        本地模型权重（bge-small-zh-v1.5、bge-reranker-base、备选 mmarco ONNX int8；其余可选权重不入 Git）
├── MODEL_CARD.md                  模型资产卡与已知失败场景
├── logs/                          本地运行与验收产物（已 gitignore；仅保留有效日志、被引用基准 JSON 与最新验收结果）
├── huggingface_cache/             HuggingFace 缓存目录（供 docker-compose 挂载，默认空）
├── Dockerfile / docker-compose.yml / .dockerignore
├── requirements.txt / requirements-ocr.txt   核心与 OCR Python 依赖声明（精确锁版本）
├── requirements-agent.txt         可选 LangGraph 编排依赖（langchain-core / langgraph，不并入主线与 Docker）
└── .env.example / .gitignore / README.md
```

目录约定：
- 历史评测快照统一放在 `data/eval/backups/`（已被 `.gitignore` 的 `data/eval/backup*` 规则覆盖，不入库）。`data/` 根下不再保留零散 `backup_*` 目录。
- `logs/` 中 `benchmark_c1.json`、`benchmark_c4.json` 被 `docs/` 与 `scripts/run_eval.py` 报告模板引用，`logs/requests.jsonl` 由后端持续写入，清理或外移日志时须保留这三个文件。
- 权重与缓存目录留在项目内不占 C 盘；`models/`、`.env`（含 `.env.*` 私有备份，仅放行 `.env.example`）已 gitignore。

## 3. 环境要求与依赖声明

| 项 | 要求 |
|---|---|
| Python | 3.11+（Docker 镜像为 3.11-slim；本机开发验证于 `D:/Anaconda3/python.exe` 3.14.6，torch 2.11.0+cu128，CUDA 可用） |
| Python 依赖 | `requirements.txt` 已精确锁版本（fastapi、pydantic、chromadb、sentence-transformers、python-docx 等）；本机 GPU 环境安装后请确认 torch 仍为 CUDA 版，勿被 CPU 版覆盖 |
| OCR / 视频抽帧 | `requirements-ocr.txt`（RapidOCR ONNX + onnxruntime + opencv + pillow） |
| 可选 Agent 编排 | `requirements-agent.txt`（`langchain-core>=0.3,<1.0`、`langgraph>=0.2,<1.0`）；不安装时原功能与测试不受影响，`/agent/chat` 返回 503；Docker 镜像已包含 |
| 模型权重 | 默认使用 `models/bge-small-zh-v1.5` 与 `models/bge-reranker-base`；缺失时运行 `D:/Anaconda3/python.exe scripts/download_models.py` 或 `scripts/download_models_v2.py --status/--download`（清单与 SHA256 见 `data/models_manifest_v2.json`、`MODEL_CARD.md`） |
| 可选视觉依赖 | VLM 权重（Qwen2.5-VL GGUF + mmproj）、faster-whisper、YOLO 权重均按需；缺失时工具明确报不可用，不伪造结果 |
| 前端构建 | Node.js + npm；`package-lock.json` 已锁定前端依赖。生产产物已提交在 `app/static/dist/`，不构建前端也能直接启动后端 |
| LLM 服务 | 云端 OpenAI 兼容 API（如 DeepSeek）或本地 llama-server / Ollama（默认 `http://127.0.0.1:11434/v1`） |
| Docker | Docker Engine / Docker Desktop（镜像内置 `torch==2.16.0+cpu` 与 RapidOCR，`Dockerfile` 已复制 `requirements-agent.txt` 并复制 `eval_platform/`；`docker-compose.yml` 提供默认 app(8001)、`gpu` profile(8002) 与 `local-llm` profile） |

## 4. 配置说明

配置优先级（低到高）：`Settings` 默认值 → `.env` → 环境变量 `LOCAL_LLM_*` / `API_LLM_*` → `data/runtime/llm_config.json`（前端「模型服务」面板保存）→ 容器 `environment` 强制覆盖项。

| 配置组 | 关键项 | 说明 |
|---|---|---|
| 路径 | `RAW_DIR`、`PROCESSED_DIR`、`INDEX_DIR`、`EVAL_DIR`、`LOG_DIR`、`MODELS_DIR` | 默认均相对项目根目录 |
| 切分 | `CHUNK_MIN_CHARS=400`、`CHUNK_MAX_CHARS=800`、`CHUNK_OVERLAP_RATIO=0.10` | 结构感知切分参数 |
| 检索 | `VECTOR_TOP_K=20`、`BM25_TOP_K=20`、`RRF_K=60`、`RERANK_TOP_K=5`、`COLLOQUIAL_EXPAND_ENABLED=true` | 口语规范化词表默认开启 |
| 拒答 | `REFUSE_SCORE_THRESHOLD=0.63`、`REFUSE_RERANK_THRESHOLD=0.93`、`LLM_JUDGE_ENABLED=true`、`LLM_JUDGE_MAX_HITS=5` | 阈值 + LLM 无依据判官联合判定，判官异常回退阈值 |
| 模型权重 | `EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5`、`RERANK_MODEL=BAAI/bge-reranker-base` | 优先加载 `models/<名称>` 本地目录，缺失回退 HF 名称；备选 ONNX 重排 `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| 双档 LLM | `LLM_PROVIDER=api\|local`、`LLM_BASE_URL`、`LLM_MODEL`、`LLM_API_KEY`、`LLM_TIMEOUT=120`（`.env` 示例 180） | 当前生效档位；`LOCAL_LLM_*` / `API_LLM_*` 为两套持久化档位 |
| 降级与判官 | `LLM_FALLBACK_ENABLED=true`、`LLM_API_FALLBACK_TO_LOCAL=true`、`LLM_FAITHFULNESS_ENABLED=true` | API 失败先切本地 profile，再失败返回检索片段；429/5xx/传输异常退避重试最多 2 次，401/400 不重试，错误信息经 `sanitize_error` 脱敏 |
| OCR 与附件 | `OCR_ENABLED=true`、`OCR_LANG=ch`、`OCR_DPI=200`；可选 `ATTACHMENT_WHISPER_MODEL` | 扫描 PDF/图片共用 RapidOCR；附件音频仅在配置 Whisper 模型（需装 `faster-whisper`）时做真实语音转写，否则只传元数据 |

`.env` 由 `.env.example` 复制生成，不入库；密钥不要写入 README 或 Git。运行时切换通过前端「模型服务」面板或 `PUT /api/llm/config`，密钥在 GET 响应中仅掩码回显。密钥优先来自环境变量 / gitignored `.env`（`API_LLM_API_KEY`、`DEEPSEEK_API_KEY`、`LOCAL_LLM_API_KEY`），来自环境变量的密钥不回写 `data/runtime/llm_config.json`；历史明文 key 可用 `scripts/migrate_keys_to_env.py` 迁移。

## 5. 安装与运行说明

### 5.1 本地安装（Anaconda / 虚拟环境）

```bash
# 首次安装依赖
D:/Anaconda3/python.exe -m pip install -r requirements.txt
D:/Anaconda3/python.exe -m pip install -r requirements-ocr.txt

# 可选：安装 LangGraph Agent 编排依赖（加 --no-cache-dir 避免在项目根目录生成 pip_cache/）
D:/Anaconda3/python.exe -m pip install --no-cache-dir -r requirements-agent.txt

# 首次配置环境变量（按需填入 LLM_API_KEY）
cp .env.example .env
```

### 5.2 本地 GPU 启动顺序（重要）

`scripts/start_gpu.py` 启动前会强制预检：① 解释器为 `D:\Anaconda3\python.exe`；② PyTorch 为 `+cu` 构建且 `torch.cuda.is_available()=True`；③ **当前生效 LLM profile 可达**（默认本地 11434）。若 11434 未启动且未加 `--no-llm-check`，脚本会以退出码 3 拒绝启动。

正确启动顺序（开两个终端）：

```bash
# 终端 1：启动本地 GPU 模型服务（当前已关机，需先手动拉起；模型路径按本机实际调整）
"D:/Docker/llama-cuda/llama-server.exe" \
  -m "E:/.lmstudio/Models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf" \
  --alias qwen3.5-9b --device CUDA0 -ngl 99 -fa on -c 8192 -np 1 --jinja -rea off --port 11434

# 终端 2：启动项目后端 + 生产前端（uvicorn 托管 app/static/dist）
D:/Anaconda3/python.exe scripts/start_gpu.py --host 127.0.0.1 --port 8000
```

- 若只想起后端、暂不校验 LLM（或使用云端 API 但本地离线）：加 `--no-llm-check`，或直接用 `D:/Anaconda3/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`（开发热重载加 `--reload`）。
- 切换云端 DeepSeek：在前端右上角「模型服务」面板切换为 `api`（key 已在本机 `.env`），或调用 `PUT /api/llm/config`；无需本地 llama-server 在线。
- 若是从零重建索引：确认 `data/raw/` 与 `sources.csv` 就位后执行 `D:/Anaconda3/python.exe scripts/run_ingest.py`。

启动后访问：
- 前端页面：`http://127.0.0.1:8000/`
- 交互式接口文档：`http://127.0.0.1:8000/docs`

停止服务：
- 在运行 uvicorn 的终端按 `Ctrl+C` 停止后端，在 llama-server 终端按 `Ctrl+C` 停止模型服务。
- 若后台运行找不到窗口，Windows 下按监听端口查 PID 后终止（Git Bash 执行）：
  `tasklist //FI "IMAGENAME eq python.exe"` 查 PID，`taskkill //PID <PID> //F`；模型进程同理用 `taskkill //IM llama-server.exe //F`。

### 5.3 前端构建与测试

```bash
npm --prefix frontend ci          # 推荐：严格按 package-lock.json 复现安装（或 npm install）
npm --prefix frontend run test:unit
npm --prefix frontend run build   # 输出并覆盖到 app/static/dist
npm --prefix frontend run dev     # 可选：开发模式 127.0.0.1:5173，自动代理 /chat /api /ingest /health 到 8000
```

## 6. 常用命令

```bash
# 测试与验收
D:/Anaconda3/python.exe -m pytest tests -q                      # 155 个后端用例（无需外部服务在线）
npm --prefix frontend run test:unit                            # 5 个前端宽窄/附件边界单测
npm --prefix frontend run build                                # 前端生产构建到 app/static/dist
D:/Anaconda3/python.exe scripts/verify_composer_attachments.py # 16 项真实浏览器端到端验收（需 8000 与本地 LLM 在线）
D:/Anaconda3/python.exe scripts/run_demo_scenarios.py --run --repeat 3   # 三大业务场景连续 3 轮（PASS 判定）
D:/Anaconda3/python.exe scripts/chaos_drill.py && D:/Anaconda3/python.exe scripts/security_eval.py && D:/Anaconda3/python.exe scripts/security_scan.py
D:/Anaconda3/python.exe scripts/run_eval_platform.py --input data/eval/platform_input.json --fail-on-gate
D:/Anaconda3/python.exe scripts/check_regression.py --baseline data/eval/baseline_metrics.json --current data/eval/platform_report.json

# 视觉/Agent 基础设施
D:/Anaconda3/python.exe scripts/start_traffic_vision.py --mode T        # 显存预检 + llama-server + 后端统一入口
D:/Anaconda3/python.exe scripts/build_vision_benchmarks.py              # 重建 4 套视觉基准 + 180 条 Agent 任务集
D:/Anaconda3/python.exe scripts/validate_datasets.py                    # 数据集 Schema 与防泄漏校验
D:/Anaconda3/python.exe scripts/download_models_v2.py --status          # 模型资产清单与 SHA256 校验

# 数据、索引与评测
D:/Anaconda3/python.exe scripts/run_ingest.py --force          # 全量重解析重建双索引（1396 chunks）
D:/Anaconda3/python.exe scripts/make_eval_set_v2.py            # 生成并校验评测集 v2（100 条）
D:/Anaconda3/python.exe scripts/calibrate_threshold.py         # 拒答阈值标定
D:/Anaconda3/python.exe scripts/run_eval.py --configs A,B,C,D  # 重跑主表 → docs/eval_report.md（自动备份旧报告至 data/eval/backups/）
D:/Anaconda3/python.exe scripts/sample_faithfulness.py         # 30 条忠实度抽样；--merge-review 合并人工复核
D:/Anaconda3/python.exe scripts/eval_refusal_judge.py --config C
D:/Anaconda3/python.exe scripts/eval_agent_vs_rag.py --limit 100 --llm-provider local --resume  # 原 /chat vs Agent 全量对照（支持 --limit 小规模与断点续跑）
D:/Anaconda3/python.exe scripts/ocr_accuracy.py                # 退化抽样 OCR 字符准确率
D:/Anaconda3/python.exe scripts/run_benchmark.py --n 30        # /chat 压测（需服务在线）
D:/Anaconda3/python.exe scripts/stats_logs.py                  # 统计 logs/requests.jsonl

# Docker
PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ docker compose build app
D:/Anaconda3/python.exe scripts/docker_run_nobind.py --recreate [--build] [--save-uploads]
D:/Anaconda3/python.exe scripts/docker_acceptance.py --cleanup  # 18 项 Docker 验收 + 恢复 1396 干净态
```

注意：本机 `PATH` 中裸 `python` 可能解析到 WorkBuddy 自带的 Python 3.13。请统一使用 `D:/Anaconda3/python.exe`（`scripts/start_gpu.py` 即使被其它解释器调用也会自动切回 `D:\Anaconda3\python.exe` 重新执行）。

## 7. API 总览与输入框契约

| 方法与路径 | 用途 |
|---|---|
| `GET /health` | 状态、`index_counts`、`warnings` 与当前生效模型配置 |
| `GET /api/overview` | 文档清单、类型统计、双索引就绪、LLM 可达性与双档配置 |
| `GET/PUT /api/llm/config` | 查询/保存并切换 local/api 档位（密钥掩码） |
| `POST /api/llm/test` | 测试表单配置连通性（不落盘、不切换） |
| `POST /ingest` | 按 `path` / `doc_ids` 后台入库，返回 `job_id` |
| `POST /ingest/upload` | 上传 PDF/HTML/图片入库并重建索引（≤30MB，单文件），返回 `job_id` |
| `GET /ingest/{job_id}` | 查询 `queued→parse→vector_index→bm25_index→done/failed` 进度 |
| `GET /api/attachments/limits` | 查询聊天附件四类格式、分类型大小、单轮数量与知识库入库上限 |
| `POST /api/attachments` | multipart 上传单个聊天附件（字段 `file`），202 返回 `AttachmentInfo`（初始 `queued`），后台解析 |
| `GET /api/attachments/{id}` | 查询附件状态 `queued/processing/ready/failed`、进度、提取字数、错误码/信息 |
| `POST /api/attachments/{id}/retry` | 仅对 `failed` 附件重试（`retry_count+1`），其余状态返回 409 |
| `DELETE /api/attachments/{id}` | 删除附件元数据、原文件、解析片段和预览；不存在返回 404（前端幂等处理） |
| `GET /api/attachments/{id}/preview` | 获取图片缩略 PNG 或视频首帧 JPEG（无预览 404） |
| `POST /chat` | `mode=stream`（SSE：`references→delta*→done/error`）或 `mode=json`；可选 `attachment_ids: string[]`（≤5） |
| `POST /agent/chat` | 可选 LangGraph 问答入口（需 `requirements-agent.txt`）；参数复用 `ChatRequest`，JSON 返回 `ChatResponse` 超集（多 `steps`、`tool_calls`），`mode=stream` 返回同序 SSE 并在 `references/done` 附带 `steps/tool_calls` |
| `POST /runs` | PEV 规划-执行-验证入口：`mode=json/stream`、`session_id`、`attachment_ids`；JSON 返回 run 摘要（plan/step_results/tool_calls/evidence_ids/metrics/events），`awaiting_approval` 时返回 `approval_token` |
| `GET /runs`、`GET /runs/{id}` | 列出/查询运行记录（含状态与审批令牌） |
| `POST /runs/{id}/approve` | 审批 L2 步骤：`decision=approve/reject`、`approval_token`、可选 `edited_args`；批准后恢复执行 |
| `GET /runs/{id}/trace` | 轨迹回放（事件序列与步骤明细） |
| `POST /sessions`、`GET/DELETE /sessions[/{id}]` | 会话记忆：创建/列出/查询/删除，支持多轮指代与追问 |
| `POST /eval` | 按评测集跑 A/B/C/D 对照评测 |
| `/api/v1/*` | 上述路由（health/ingest/chat/agent/attachments/eval/ui/llm/sessions/runs/overview）均提供 `/api/v1` 同构别名，旧路径保留兼容 |

输入框关键约定：
- **两种上传模式**（`AttachmentComposer.vue`）：默认「随问题附带」不写全局索引，解析就绪后把 `attachment_ids` 传给 `/chat`；「上传并入库」走 `POST /ingest/upload` 并轮询 `/ingest/{job_id}`。存在上传中/解析中/失败附件时前端拦截发送。
- **四类限制**：图片 ≤20MB（`.png/.jpg/.jpeg/.webp/.bmp/.tif/.tiff`）、文档 ≤30MB（`.pdf/.docx/.txt/.md/.html/.htm`）、音频 ≤50MB（`.mp3/.wav/.m4a/.ogg/.flac`，≤30 分钟）、视频 ≤100MB（`.mp4/.mov/.webm/.mkv`，≤10 分钟）；单轮最多 5 个、文件名 ≤120 字符。前后端双重校验扩展名与容器头，防改后缀伪装。
- **附件上下文处理**：后端只信任服务端按 ID 读取的解析片段；按本轮 query 对 `segments.json` 做 BM25 片段召回（总预算 3600 字符，不再顺序取前 4 段），上下文显式写明「共 N 页 / 命中第 x 页 / 其余未纳入」；构造成 `[附件] 文件名` 的 `RetrievedHit` 参与引用编号、判官与生成；SSE `references`/`done` 与 JSON `ChatResponse.attachment_ids` 均回传附件 ID。附件归属由 `X-Owner-Id` 校验，跨归属 404。
- **视频/音频边界**：视频经 `app/vision/video_events.py` 场景切分 + 运动能量加密采样 + pHash 去重合并时间轴事件（扫描版附件回退为关键帧 OCR）；音频配置 `ATTACHMENT_WHISPER_MODEL` 且安装 `faster-whisper` 时走 CPU int8 ASR，否则仅传明确标注的元数据，不伪造语音转写。
- **错误码**：413 `ATTACHMENT_TOO_LARGE`；422 `ATTACHMENT_TYPE_UNSUPPORTED` / `ATTACHMENT_CORRUPT` / `ATTACHMENT_EMPTY` / `ATTACHMENT_FAILED`（或超量）；404 `ATTACHMENT_NOT_FOUND`；409 `ATTACHMENT_NOT_READY`（仍在处理）/ `ATTACHMENT_RETRY_CONFLICT`。所有错误统一为 `{"code","message","detail"}` 信封。
- **宽窄调节**：窄/标准/宽映射 640/820/980px，限制在 `[640, 980]` 且受外层容器宽度约束（`App.vue` 的 `isNarrow` 是左侧栏 1100px 抽屉断点，与输入框无关，未改动）。

## 8. Agent 编排（LangGraph，可选）

### 8.1 定位与复用关系

Agent 是叠加在自研 RAG 之上的**编排层**，不替换任何现有模块：入库、切分、OCR、Chroma、BM25、RRF、reranker 与默认 `/chat` 完全未改。`requirements-agent.txt` 独立声明依赖（MS5 起 Docker 镜像也会安装）；未安装时后端照常启动，仅 `/agent/chat` 返回 `503 AGENT_DEPENDENCY_MISSING`。MS3 起的 PEV 运行入口为 `/runs`（见 §10.8），原 `/agent/chat` 保留兼容。

```
POST /agent/chat  (app/api/agent.py)
  └─ app/agent/graph.py (StateGraph: router → call_tools ⇄ [≤MAX_TOOL_ROUNDS=2 轮] → decide → generate / END)
       ├─ app/agent/llm_adapter.py (RagChatModel: LLMClient ↔ BaseChatModel，传 tools、解析 tool_calls、回传 role=tool)
       ├─ app/agent/tools/legacy.py (只读 @tool: hybrid_retrieve / compare_articles → HybridRetriever.retrieve + build_context + refusal_signal；由 tools/__init__.py 统一导出)
       ├─ 原始问题基准检索锚定 + 多 trace 轮询交织合并（知识库命中数 ≤ top_k）
       ├─ app/attachment_store.py  (build_chat_hits，沿用附件校验与「附件不因库内阈值误拒」规则)
       ├─ app/generation/refusal.py + judge.py (decide_refusal / refusal_response / get_default_judges)
       └─ app/generation/llm.py    (LLMClient.generate / local_fallback_client / fallback_answer / sanitize_error)
```

两个只读工具：
- `hybrid_retrieve(query, city=None, config="C", top_k=5)`：混合检索 + 重排，返回带页码出处的 JSON 片段、置信度与拒答信号。
- `compare_articles(query_a, query_b, city=None, config="C")`：对两个子问题分别检索，返回 `a`/`b` 两组带出处的资料。

调用示例：

```bash
# mode=json
curl -X POST http://127.0.0.1:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"闯红灯扣几分","mode":"json","config":"C"}'

# mode=stream（SSE：references → delta → done，references/done 额外携带 steps 与 tool_calls）
curl -N -X POST http://127.0.0.1:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"闯红灯和超速记分有什么区别？","mode":"stream","config":"C"}'
```

- 循环与防爆上限：`MAX_TOOL_ROUNDS=2`、`MAX_TOOL_CALLS_PER_ROUND=3`，单轮模型工具 JSON 超长截断回包为合法 JSON；回传给路由模型的 `ToolMessage` 压缩至 ≤3400 字符防止撑爆 8192 上下文，完整原文保留在图的 `state.context` 供最终作答。
- 工具失败策略：非法工具名、参数缺失或工具执行异常自动回退 `hybrid_retrieve` 并在 `steps` 与 `tool_calls[].status` 记录 `fallback`；但 `IndexNotReadyError` 等基础设施 `AppError` 会直接按原错误码上抛（如 503 `INDEX_NOT_READY`），绝不伪装成正常拒答。
- 默认链路不变：前端仍调用 `/chat`；Agent 仅作为独立可选接口开放。对照结果见 `docs/eval_agent_vs_rag.md`（由 `scripts/eval_agent_vs_rag.py` 实测生成）。
- **已完成的小规模实测（pilot n=6 分层子集、同环境成对）**：Recall@5 **0.90 → 1.00**（`multi_hop_001` 从 0.50 提升到 1.00），Recall@20 均为 1.0，判官与最终响应口径拒答准确率/误拒率均 **1.0 / 0.0** 持平，6/6 查询触发真实 `tool_calls`（另实测对比题可单轮并行 2 次工具调用）。全量 100 条尚未在当前共享 GPU 负载下执行，命令见下节与报告。

### 8.2 与《LangChain_LangGraph接入说明书》的差异及兼容处理（实测依据）

| 说明书条目 | 现状 / 冲突点 | 兼容处理方案 |
|---|---|---|
| 基线测试数「63 passed」 | 当时主线基线已是 **80 passed**（含附件改造；MS5 收口后为 155 passed） | 历史值：以 80 为真实基线，接入后为 **92 passed**（80 原有用例零改动全过 + 12 个 Agent 用例） |
| 评测集路径 `data/eval/eval_set_v2.json` | 该文件不存在；v2 100 条实际存于 `data/eval/eval_set.json`（另有旧版 `eval_set_v1.json`） | 评测脚本默认读 `eval_set.json`；若显式传入不存在的 `eval_set_v2.json` 会自动回退并在报告中注明 |
| §4.2 适配器只调 `chat_messages()` 且不传 `tools` | `chat_messages()` 只返回 `str` 且 payload 不含 `tools`，`bind_tools` 在 langchain-core 0.3 默认抛 `NotImplementedError`，照抄只会得到假 Agent | 保留 `chat_messages()` 原签名与 `str` 返回不变；`LLMClient` 新增 `chat_message()` 返回完整 message dict 并支持 `tools/tool_choice`；`RagChatModel` 覆写 `bind_tools`，完整映射 `assistant.tool_calls` 与 `ToolMessage` |
| §4.4 路由节点 SystemMessage 含完整答案生成 `SYSTEM_PROMPT` | 真机实测（qwen3.5-9b）：完整 `SYSTEM_PROMPT` 让模型在「闯红灯扣几分」时凭记忆直接答「6分 [1]」而**不调用工具**，编造引用；换用精简路由提示词后 3/3 真实触发 `tool_calls` | 路由节点用专用 `ROUTER_SYSTEM_PROMPT`（职责限定只调工具、不直接作答）；最终 `generate` 节点仍严格复用原 `SYSTEM_PROMPT` 与 `llm.generate(query, context)` |
| §4.4 工具异常回退 `hybrid_retrieve` | 若索引为空/未就绪（`IndexNotReadyError`）也回退并吞错，会在 LLM 在线时返回 200 拒答而非 503 | `except AppError: raise` 优先于通用异常回退，索引未就绪仍返回 503 错误信封 |
| §4.4 多轮工具合并 trace | 跨查询直接比 `rerank_score` 或放宽 top_k 上限，会让改写子查询挤掉原问题核心法条、引发误拒（实测对比题从误拒变为正确作答） | 第 1 轮加入原问题基准检索锚定 trace；多 trace 用轮询交织合并、知识库命中上限固定为请求的 `top_k`（与 `/chat` 一致） |
| §5.3 平均工具调用次数「>1.0 才算真 Agent」 | 单事项问题模型自主只调 1 次 `hybrid_retrieve` 也是真实工具调用；该均值受题型结构影响 | 保留该指标展示，同时在报告补充「触发工具调用的查询占比」与逐题工具记录，不用均值硬判真假 |
| §6.2 `git push origin main` 与 100 条全量对照 | 当前云端 DeepSeek 实测返回 **402 余额不足**；本地 `llama-server` 全量占约 5.4GB 显存，而 4060（8GB）正被用户无人机检测任务占用约 3.7–5.8GB | 不擅自覆盖运行配置，先在低显存 `-ngl 12` 部分卸载下完成真实 3 类问题与对比题冒烟；全量 100 条提供可断点续跑脚本，在 GPU 空闲或云端充值后执行 |

## 9. Docker 部署说明

### 9.1 标准部署（正常机器）

```bash
PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ docker compose build app
docker compose up -d --no-build
docker compose ps                       # 等待 healthy
curl -s http://127.0.0.1:8001/health
```

### 9.2 本机无挂载部署（virtiofs bind mount 异常时）

本机 Docker Desktop 迁移 `vm-data` 后 virtiofs bind mount 报 `Invalid argument`（纯 ASCII 路径同样失败），改用 `docker cp` 灌数据：

```bash
D:/Anaconda3/python.exe scripts/docker_run_nobind.py --recreate [--build] [--save-uploads]
D:/Anaconda3/python.exe scripts/docker_acceptance.py --cleanup
```

两条路径约定：宿主机端口 `8001→8000`（避开本地后端 8000）；容器本地回退 profile 强制 `LOCAL_LLM_BASE_URL=http://host.docker.internal:11434/v1` 并配置 `extra_hosts: host.docker.internal:host-gateway`；provider 与密钥由 `.env` 注入（`.env` 缺失时 compose `required: false`、nobind 跳过 `--env-file`）；数据目录对应 `data/raw`、`data/processed`、`data/index`、`data/eval`、`models`，`huggingface_cache` 非空时同步灌入或挂载。

**数据持久化差异**：compose 用 bind mount 实时共享宿主 `data/`；nobind 下 `/app/data` 在容器可写层，`--recreate` 会丢弃运行期新上传文件，重建前加 `--save-uploads` 可回拷到 `data/backup_docker_uploads_<时间戳>/`（属临时恢复备份，恢复完成后可自行清理），并把文件放回 `data/raw/uploads` 后才能随下一次重建进入索引。验收脚本加 `--cleanup` 会自动重建容器恢复 1396 干净态。

### 9.3 可复现性要点

- 基础镜像 `python:3.11-slim`；分层安装 CPU 版 `torch==2.16.0+cpu` → `requirements-ocr.txt` → `requirements.txt`（避免 PyPI Linux torch 默认拉取 CUDA 依赖）。
- `.dockerignore` 排除 `models/`、`data/`、`.env`、`frontend/`、`docs/`、`tests/` 与缓存日志，构建上下文保持精简。
- 可选 `ollama` 服务位于 `local-llm` profile，默认不启动；`ollama:latest` 不保证跨时间可复现，正式启用前请固定 tag。
- 镜像内默认 CPU torch；若要容器内跑 GPU 重排/编码需自行改为 GPU 版 PyTorch 并配置 NVIDIA Container Toolkit。

## 10. 注意事项、已知限制与待确认项

1. **主表口径**：当前 A/B/C/D 主表为 `local/qwen3.5-9b` GPU 口径；云端 DeepSeek 已实测问答/判官/401 回退链路，但未按云端重跑主表（费用与口径不同）。旧 558 块纯阈值基线见 `docs/eval_report.md` §6，不可与当前主表直接混比。
2. **Docker 构建与验收状态**：`Dockerfile` 已复制 `requirements-agent.txt` 与 `eval_platform/`，`docker-compose.yml` 含 `gpu` profile（8002）与可选 `.env`（`required: false`）。2027-01-01 已重建 `rag-app:latest` 并完成复验：`scripts/docker_run_nobind.py --recreate` + `scripts/docker_acceptance.py --cleanup` **18/18 PASS**（云端 DeepSeek 档全过，含 OCR 上传 1396→1397、错误 key 回退本地、日志 0 报错、cleanup 恢复 1396 干净态）。注意：默认 pypi.org 易超时，构建请带 `PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/`；Docker 虚拟磁盘写满会让容器内 Chroma 报 SQLite `code 13`（`/health` 出现 `vector=0`），可用 `docker volume prune -f` 回收匿名卷。
3. **长尾坏例与人工复核**：C 配置剩余 2 条多跳坏例（`multi_hop_004` 第二跳未进 top20、`multi_hop_008` 判官误拦）；忠实度判官与生成器同用 `qwen3.5-9b`，30 条人工复核列仍留「待人工核对」。
4. **样本与并发限制**：3 份扫描件为官方文本 PDF 退化生成的模拟件，OCR 97.80% 不代表真实拍照/印章质量；4 并发在重排处串行；音视频理解依赖 OCR/元数据，非原生视频音频大模型。
5. **密钥与外部文件**：
   - 密钥优先从环境变量 / gitignored `.env` 读取（`API_LLM_API_KEY`、`DEEPSEEK_API_KEY`、`LOCAL_LLM_API_KEY`），来自环境变量的密钥不落盘到 `data/runtime/llm_config.json`；历史明文 key 可用 `D:/Anaconda3/python.exe scripts/migrate_keys_to_env.py` 一键迁移到 `.env`，再用 `D:/Anaconda3/python.exe scripts/security_scan.py` 做 `gitleaks` / `pip-audit`（未安装时自动降级为内置明文扫描）基线核查；勿提交或外发 `.env` 与运行配置。
   - `.idea/` 为本机 IDE 配置（已 gitignore），按个人使用习惯保留。
6. **Docker Desktop GUI**：本机 Docker Desktop 29.x 在混合显卡（AMD 核显 + NVIDIA 独显）上 Electron GPU 进程崩溃弹窗，引擎与容器本身正常；可继续用命令行操作，或降级到 4.61.0。虚拟磁盘放在 `D:\Docker\vm-data`（勿放入安装目录 `D:\Docker\Docker`）。

### 10.7 阶段 0 工程约定（MS0）

- 统一路由前缀 `/api/v1/...`（如 `/api/v1/chat`、`/api/v1/agent/chat`、`/api/v1/attachments`、`/api/v1/health`），旧路径完全保留兼容。
- 附件归属由可选请求头 `X-Owner-Id` 标识（缺省 `default`），跨归属查询/重试/预览/删除及 `/chat`、`/agent/chat` 引用统一返回 404；新附件 ID 为完整 UUID4 hex（兼容旧 12 位 hex 记录）。
- 引用卡片优先显示 `matched_quote` 命中句窗口（≤300 字），旧 `excerpt`（前 240 字）保留兼容；拒答时 `citations` 为空，检索候选仅存 `nearby_unadopted_hits` 供审计。
- 配置 D 规则改写相对 C 实测零增益，已关闭默认并标记弃用，仅保留历史对照复现；接口在 `config_note` / `/api/v1/overview.config_notes` 给出结论说明。

### 10.8 阶段 1–5 工程约定（MS1–MS5）

- **视觉与证据（MS1/MS2）**：`app/vision/vlm_client.py` 统一本地/云端 VLM 网关（本地默认 `127.0.0.1:11435/v1`）；`ModelManager` 强制显存预检（Mode T/V/C + 1 GiB 安全水位）；`app/evidence/` 记录 `EvidenceItem` 与 `evidence_id`；OCR 保留行级归一化 bbox；视频附件走事件驱动采样；所有缺失权重返回不可用，不伪造。
- **PEV Agent（MS3）**：`POST /runs` 触发 `planner → executor → verifier`；16 个工具经 `app/agent/tools/registry.py`（JSON Schema、循环熔断、幂等缓存、L2 审批）；`approve` 恢复执行，`trace` 回放；`/sessions` 与会话记忆提供多轮指代。
- **评测与安全（MS4）**：`eval_platform/` 四维指标 + 门禁 + 坏例；`scripts/chaos_drill.py`（6 类故障）、`scripts/security_eval.py`（34 条对抗）、`scripts/security_scan.py`；`.github/workflows/pr-gate.yml`（无 GPU 回放基线门禁）与 `nightly-gpu-gate.yml`（夜间真机）；`data/eval/benchmarks/` 四套视觉基准 + 180 条 Agent 任务集，`scripts/validate_datasets.py` 校验。
- **交付与作品集（MS5）**：`MODEL_CARD.md`、`docs/架构设计说明书_v2.md`、`docs/Agent工具与权限规范.md`、`docs/视觉评测数据集卡.md`、`docs/显存调度与运维手册.md`、`docs/测试与消融总报告.md`、`docs/求职作品集_项目亮点与指标速查.md`、`docs/面试自测20问.md`；演示场景脚本与运维手册见 §6 常用命令。
- **未实测项**（不得写入简历数字）：VQA 准确率、YOLO mAP、ASR CER、表格 TEDS、Agent 180 条 TCR；完整清单见 `docs/测试与消融总报告.md` §8。

## 11. 文档索引

- `docs/RAG项目方案书_车辆交管文档知识库.md`：总体方案书
- `docs/项目执行方案.md`：实施计划与阶段拆解
- `docs/design.md`：架构、关键设计取舍与验证记录
- `docs/eval_report.md`：A/B/C/D 主表、坏例分析与 §6 旧基线（重跑 `run_eval.py` 自动更新）
- `docs/eval_report_section6.md`：供 `scripts/run_eval.py` 读取并拼接进报告 §6 的独立片段源文件（**勿删或随意改名**，非重复报告）
- `docs/faithfulness_sample30.md`：30 条忠实度分层抽样核对表
- `docs/blockers.md`：当前状态快照、已解决项与遗留问题
- `docs/LangChain_LangGraph接入说明书.md`：LangGraph 接入原始需求说明（差异与兼容处理见本 README §8.2）
- `docs/eval_agent_vs_rag.md`：原 `/chat` 与 LangGraph `/agent/chat` 实测对照报告（`scripts/eval_agent_vs_rag.py` 生成）
- `docs/本地大模型功能测试报告.md`：本地 Qwen3.5-9B 真机功能验证、缺陷复现与分级改进项
- `docs/项目深化计划书_视觉Agent方向.md`：面向视觉优先 Agent 系统的阶段目标、模块、测试方案与里程碑
- `docs/架构设计说明书_v2.md`：MS1–MS5 后的系统架构与模块职责（文字与表格）
- `docs/Agent工具与权限规范.md`：16 个工具的分级、参数 Schema、审批与审计约定
- `docs/视觉评测数据集卡.md`：4 套视觉基准 + Agent 任务集的来源、标注、隔离与限制
- `docs/显存调度与运维手册.md`：Mode T/V/C 显存档位、启动与故障排查、Docker 部署
- `docs/测试与消融总报告.md`：MS0–MS5 实测结果、消融、安全/故障演练与未实测清单
- `docs/求职作品集_项目亮点与指标速查.md`、`docs/面试自测20问.md`：求职封装材料
- `MODEL_CARD.md`：模型资产卡（用途、显存、SHA256 基线、已知失败场景）

## 12. 变更记录（最近）

- **2027-01-01 清理与文档同步**：删除被包遮蔽的重复旧文件 `app/agent/tools.py`（已由 `app/agent/tools/` 包 + `legacy.py` 取代）、过期复核快照 `data/eval/faithfulness_human_review_v1_prompt10.json`、非项目文件 `logs/settings-store.backup.json`；README 对齐 Docker 验收现状、测试文件数与目录结构。
- **2027-01-01 Docker 复验**：修正 `scripts/docker_acceptance.py` 拒答断言（拒答时 `citations=[]`），重建 `rag-app:latest` 后 `docker_run_nobind.py --recreate` + `docker_acceptance.py --cleanup` 18/18 通过。
- **2027-01-01 MS5 收口（`24c3671`）**：Docker 打包（agent 依赖 + `eval_platform/` + `gpu` profile）、视觉基准与 180 条 Agent 任务集、`MODEL_CARD.md`、文档包与作品集。
- **2027-01-01 MS1–MS4**：视觉证据链与会话记忆（`app/vision/`、`app/evidence/`）、视觉工具箱与事件驱动视频采样、PEV 规划-执行-验证与 16 工具注册中心（`/runs`）、统一评测平台（`eval_platform/`）+ 故障注入/安全对抗 + 双层 CI。
- **2026-12-29 MS0 与 LangGraph**：`/api/v1` 与统一错误信封、拒答空引用、附件归属隔离、引用 `matched_quote`、配置 D 弃用；`langgraph` `/agent/chat` 可选编排接入。
