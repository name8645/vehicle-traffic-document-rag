# MODEL_CARD.md — 模型资产卡（MS5 交付）

本文件记录项目使用的全部模型/权重资产：用途、版本、本地路径、显存占用、实测表现与已知失败场景。模型清单与 SHA256 基线以 `data/models_manifest_v2.json` 为准，校验脚本 `scripts/download_models_v2.py`；最近一次检查报告 `data/eval/models_status_report.json`。

## 1. 资产清单

| 资产 | 角色 | 版本/来源 | 本地路径 | 状态 |
|---|---|---|---|---|
| Qwen3.5-9B Q4_K_M（GGUF） | 本地文本 LLM（Mode T） | llama.cpp `llama-server`，OpenAI 兼容 `/v1` | `E:/.lmstudio/Models/lmstudio-community/Qwen3.5-9B-GGUF/`（仓库外） | 本机可用，不入 Git |
| `bge-small-zh-v1.5` | 文本向量（embedding） | ModelScope `BAAI/bge-small-zh-v1.5`，MIT | `models/bge-small-zh-v1.5` | 已随仓库本地保存，SHA256 已记录（9/9 文件） |
| `bge-reranker-base` | 重排（rerank，GPU） | hf-mirror `BAAI/bge-reranker-base`，MIT | `models/bge-reranker-base` | 已本地保存，SHA256 已记录（6/6 文件） |
| `mmarco-mMiniLMv2-L12-H384-v1` | 轻量 rerank 备选（CPU/ONNX） | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`，Apache-2.0 | `models/mmarco-mMiniLMv2-L12-H384-v1` | 部分存在（5/6，缺 ONNX 量化文件） |
| RapidOCR（ONNX Runtime） | 图片/扫描件/视频帧 OCR、版面 bbox | pip 包 `rapidocr_onnxruntime` | 随 Python 环境 | 可用（CPU） |
| Qwen2.5-VL-3B-Instruct GGUF + mmproj | 本地视觉语言模型（Mode V） | 候选项见 `download_models_v2.py` 清单 | `models/qwen2.5-vl-3b`（待下载） | 缺失；未配置时 `vlm_inspect` 明确报不可用，不伪造描述 |
| `faster-whisper-base` | 音频转写（CPU int8，Mode 不占显存） | `Systran/faster-whisper-base`，MIT | `models/faster-whisper-base`（待下载） | 缺失（且依赖包未安装）；音频附件仅保留元数据并告警 |
| traffic-yolo `best.pt` | 交通目标/标志检测微调权重 | 自训（未开始） | `models/traffic_yolo/best.pt` | 缺失；检测工具明确返回不可用 |
| Chinese-CLIP / SigLIP 图文编码器 | 以图搜图/按图找页面 | 未选定 | — | 缺失；`MultimodalIndex` 无编码器时诚实不可用 |
| DeepSeek 云端 API（`deepseek-flash`） | 云端 LLM（Mode C，可选） | `https://api.deepseek.com/v1` | 凭据在 gitignored `.env` | 接口已接入；上次实测账户返回 HTTP 402 余额不足，当前不可用 |

> 说明：`download_models_v2.py --record-sha` 记录的 SHA256 是本机实际文件的完整性基线（用于发现文件损坏/替换），不等同于对上游发布方签名的独立审计。`qwen2.5-vl-3b-gguf` 等可选项在下载前显示 0/0 文件，不视为通过。

## 2. 本地模型显存与运行档位（RTX 4060 Laptop 8 GB）

| 档位 | 组成 | 需求估算（含 1 GiB 安全水位外） | 门禁（`app/vision/model_manager.py`） |
|---|---|---|---|
| Mode T（本地文本） | bge + reranker + 9B Q4 | 5200 MiB + 1024 MiB | 整机余量不足则拒绝加载，不抢显存 |
| Mode V（本地视觉） | YOLO 小模型 + 3B VLM Q4 + mmproj | 4500 MiB + 1024 MiB | 同上 |
| Mode C（云端协同） | 本地仅 OCR/检测/向量，VLM 走云端 | 1500 MiB + 1024 MiB | 同上 |

实测补充：
- 9B Q4_K_M 全量 GPU 卸载时，实测显存占用约 5.2 GB（与 8 GB 卡余量匹配，需避开后台占用任务）；部分卸载 `-ngl 12` 可在后台任务占用 97% GPU 时运行，但延迟明显升高。
- `bge-reranker-base` GPU 重排纯检索 P95：独占约 482–488 ms；与 9B LLM 同卡常驻时约 783–800 ms（资源竞争，见 `docs/本地大模型功能测试报告.md`）。

## 3. 微调记录（如实说明：未训练）

| 项目 | 现状 |
|---|---|
| 交通目标/标志检测权重 | 未训练、未提供。`app/vision/detector.py` 为 Ultralytics YOLO 懒加载 + NMS 后处理接口，权重缺失时返回不可用；无 mAP 数字可报告。计划书中的训练数据构成、超参、mAP 目标待训练完成后回填。 |
| 本地 VLM 微调 | 未进行；当前仅网关与提示词约束。 |
| 文本 LLM 微调 | 未进行；沿用基座模型 + 提示词版本 `v1.1`。 |
| 标注与数据 | 合成基准见 `docs/视觉评测数据集卡.md`；真实交通图像微调集未建立。 |

## 4. 已观察到的失败场景（实测，附出处）

| 场景 | 现象 | 出处 |
|---|---|---|
| 9B 路由节点直接使用完整生成提示词 | 模型凭记忆直接回答「6分[1]」并伪造引用、不调用工具 | `docs/本地大模型功能测试报告.md`（LangGraph 接入对比） |
| 长附件顺序截断 | 8 页 PDF 第 1 页事实答对、第 6 页拒答且无告警；修复后改为按 query BM25 片段召回并标注页码覆盖 | 同上；回归 `tests/test_attachment_ms0_regressions.py` |
| 视频均匀 4 帧抽样 | 4.5–5.4 s 的瞬态告警位于采样点之间，100% 漏检 | 同上；`app/vision/video_events.py` 事件驱动加密采样；基准 `D-Video-Event` |
| 纯文本模型看像素 | 纯色横幅图不能识别颜色、音频无 ASR 时只保留元数据；模型选择拒答而非编造 | 同上（D 组探针） |
| 无多轮记忆（已补会话记忆） | 第 2 轮零话题指代「那它呢？再具体说说。」检索漂移并拒答；MS1 新增 `sessions` API 与指代消解 | `app/agent/memory.py`、`app/api/sessions.py` |
| 同源模型自评偏宽 | 忠实度判官 7/7 得 1.0，历史人工盲审存在漏项 | `docs/faithfulness_sample30.md`、`data/eval/local_llm_extra_probes.json` |
| 云端 LLM | DeepSeek 实测 HTTP 402 余额不足，需降级本地或充值 | `data/eval/local_llm_functional_results.json` 备注 |

## 5. 已知能力边界

- `vlm_inspect` 仅作像素观察，**不作为法规事实依据**；法条与数值结论必须来自检索证据或纯 Python 计算工具。
- 无权重/无网络时，各视觉工具按设计抛出 `VisionUnavailable` 或返回结构化「不可用」结果，不编造检测框、转写文本或相似度。
- 完整校验命令：
  ```bash
  D:/Anaconda3/python.exe scripts/download_models_v2.py --status
  D:/Anaconda3/python.exe scripts/download_models_v2.py --json-out data/eval/models_status_report.json
  ```
