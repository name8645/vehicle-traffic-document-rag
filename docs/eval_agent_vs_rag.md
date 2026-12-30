# 原 RAG vs LangGraph Agent 对照评测

> 报告生成时间：2026-12-30 09:31:47 ｜ 实测口径：**小规模分层抽样实测（pilot，n=6，非全量 100 条）**
> 本文数字全部由 `scripts/eval_agent_vs_rag.py` 实际运行生成，无任何预估或代填数据。

## 1. 运行环境与口径

| 项目 | 值 |
|---|---|
| Python 解释器 | `D:\Anaconda3\python.exe`（Python 3.14.6） |
| 生效 LLM | `local` / `qwen3.5-9b`（`http://127.0.0.1:11434/v1`） |
| 提示词版本 | `v1.1` |
| 检索配置 | `config=C`，`top_k=5`，`use_rewrite=False` |
| Agent 循环上限 | `MAX_TOOL_ROUNDS=2` |
| 评测集 | `data/eval/eval_set.json`（池大小 100，本次实测 6 条） |
| 总耗时 | 13.3 分钟 |
| 运行备注 | 本机 4060 部分层卸载(-ngl 12)运行 qwen3.5-9b；运行期间用户无人机检测任务(PID 9172)占用 GPU（利用率约 97%，显存约 3.7GB），因此端到端延迟显著高于独占全量 GPU 历史基线；DeepSeek 云端账户实测返回 402 余额不足不可用。本次为 6 条分层 pilot，全量 100 条需在 GPU 空闲或云端充值后用 --resume 续跑。 |

> 本次逐题与完整配置原始数据已归档：`data/eval/agent_vs_rag_pilot.json`。

## 2. 指标对照

### 2.1 本次同环境成对实测（唯一可直接横向比较的口径）

| 指标 | 原 `/chat` | LangGraph `/agent/chat` |
|---|---:|---:|
| 样本量（非拒答 / 拒答） | 5 / 1 | 5 / 1 |
| Recall@5（非拒答题） | 0.9 | 1.0 |
| Recall@20（候选池上限 20） | 1.0 | 1.0 |
| 拒答准确率（判官判定口径） | 1.0 | 1.0 |
| 误拒率（判官判定口径） | 0.0 | 0.0 |
| 拒答准确率（最终响应口径） | 1.0 | 1.0 |
| 误拒率（最终响应口径） | 0.0 | 0.0 |
| 平均工具调用次数 | — | 1.0 |
| 触发真实/回退工具调用的查询占比 | — | 1.0 |
| 平均端到端延迟（秒） | 44.99 | 86.55 |
| P50 / P95 端到端延迟（秒） | 46.07 / 65.07 | 95.62 / 123.75 |

工具调用分布：`{"hybrid_retrieve": 6}`。

### 2.2 说明书引用的历史全量基线（仅作背景参照，不与子集/异构负载直接判胜负）

来源：docs/eval_report.md 配置 C（2026-12-29 全量 GPU、100 条 v2、提示词 v1.1、生成前判官口径）。

| 指标 | 历史全量 C 基线 | 本次实测说明 |
|---|---:|---|
| Recall@5 | 0.9398 | 本次样本量 n=6、运行期 GPU 负载见备注，不作等价比对 |
| Recall@20 | 0.988 | 同上 |
| 拒答准确率 | 1.0 | 历史主表为判官判定口径 |
| 误拒率 | 0.012 | 历史主表为判官判定口径 |

说明书 §5.3 的「平均工具调用次数 > 1.0」判据需要修正理解：单事项问题调用 1 次 `hybrid_retrieve` 本身就是真实 function calling；
对比/多子问题会触发单轮并行多工具或多轮调用使均值 >1，但它受题型结构影响，不能单独作为「真假 Agent」判据（真假看 `tool_calls` 是否真实发给模型并执行）。

## 3. 逐题结果与坏例

| ID | 类型 | 应拒答 | 原 RAG 拒答 | Agent 拒答 | Agent R@5 | 工具调用（轮次/名称） | 耗时 原/Agent (s) |
|---|---|---|---|---|---:|---|---:|
| `colloquial_001` | colloquial | 0 | 0 | 0 | 1.0 | R1:hybrid_retrieve | 40.9 / 34.3 |
| `multi_hop_001` | multi_hop | 0 | 0 | 0 | 1.0 | R1:hybrid_retrieve | 64.1 / 123.8 |
| `refuse_001` | refuse | 1 | 1 | 1 | 1.0 | R1:hybrid_retrieve | 18.5 / 115.8 |
| `scan_001` | scan | 0 | 0 | 0 | 1.0 | R1:hybrid_retrieve | 35.2 / 65.7 |
| `single_hop_001` | single_hop | 0 | 0 | 0 | 1.0 | R1:hybrid_retrieve | 65.1 / 95.6 |
| `table_001` | table | 0 | 0 | 0 | 1.0 | R1:hybrid_retrieve | 46.1 / 84.1 |

## 4. 如何跑满 100 条并更新本文

```bash
# 建议在本机无其他 GPU 训练/测试任务时，全量 GPU 卸载 llama-server（-ngl 99）后执行：
D:/Anaconda3/python.exe scripts/eval_agent_vs_rag.py --limit 100 --llm-provider local --resume

# 若使用已充值的云端 API（如 DeepSeek），则不占本地生成显存：
D:/Anaconda3/python.exe scripts/eval_agent_vs_rag.py --limit 100 --llm-provider api --model deepseek-flash --resume
```

- checkpoint 默认写入 `logs/eval_agent_vs_rag_checkpoint.jsonl`，中断后加 `--resume` 自动跳过已完成样本；更换模型或检索配置后请删除旧 checkpoint 再跑，避免混口径。
- 按说明书 §5.3：若 Agent 全量指标退化，原 `/chat` 保持默认，Agent 仅作可选能力展示。
