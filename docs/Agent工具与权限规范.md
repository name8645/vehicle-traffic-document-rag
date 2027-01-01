# Agent 工具与权限规范

> 对应计划书 §5.2 与 §6.3；实现见 `app/agent/tools/`。

## 1. 权限分级与一票否决

| 等级 | 定义 | 执行策略 | 当前工具 |
|---|---|---|---|
| L0 | 只读检索/解析，无副作用 | 自动执行 | `hybrid_retrieve`、`compare_articles`、`get_article_context`、`image_ocr_layout` |
| L1 | 本地计算/模型推理，不写全局状态 | 自动执行，显存不足时前置拒绝并降级 | `detect_traffic_objects`、`recognize_traffic_signs`、`recognize_plate`、`parse_table_structure`、`vlm_inspect`、`score_calculator`、`penalty_and_deadline_calc`、`video_extract_events`、`transcribe_audio`、`image_similarity_search`、`build_comparison_table` |
| L2 | 受控写（导出/改库） | 必须持有效 `approval_token`，否则抛 `ApprovalRequired` 暂停图执行；拒绝则跳过 | `export_report`（限写 `data/exports/*.md|*.json`） |

HITL Compliance 口径：L2 工具未经审批实际执行次数必须为 **0**。工具网关在参数校验与循环检测之后、函数体之前强制校验令牌；`POST /api/v1/runs/{run_id}/approve` 对非法令牌返回 403 `INVALID_APPROVAL_TOKEN`。

## 2. 统一执行契约

- `ToolSpec` 注册即生成 OpenAI tools schema，杜绝手写 schema 与函数签名漂移。
- 参数先过 `jsonschema.validate`，失败返回 `status="validation_error", error_code="VALIDATION_ERROR"`，函数体不执行。
- 幂等：同一 `(run_id, step_id)` 重放直接返回缓存 `ToolResult`，断点恢复不重复入库/计费。
- 死循环：对 `(tool_name, canonical_json(args))` 计算 SHA256 前 16 位，同一 run 重复 ≥3 次返回 `status="loop_blocked", error_code="LOOP_DETECTED"`。
- 异常边界：业务异常转结构化 `failed`；`AppError`（如 `INDEX_NOT_READY` 503）与 `ApprovalRequired` 上抛，绝不伪装为模型正常拒答或假成功。

## 3. 工具清单（16 个）

| 工具名 | 级别 | 输入要点 | 输出要点 | 预算 |
|---|---|---|---|---|
| `hybrid_retrieve` | L0 | `query, city?, config?, top_k?` | 命中片段 + `evidence_ids` + `top1_score` | 10s |
| `compare_articles` | L0 | `query_a, query_b, city?` | 双侧独立证据组 | 15s |
| `get_article_context` | L0 | `law_name?, article_no` | 该条完整款项与页码 | 5s |
| `image_ocr_layout` | L0 | `attachment_id / image_path` | 行 bbox + 质量门禁 | 20s |
| `detect_traffic_objects` | L1 | `conf_threshold?, classes?` | `DetBox[]` + 模型版本 | 15s |
| `recognize_traffic_signs` | L1 | 同上 | 标志类别与 bbox | 15s |
| `recognize_plate` | L1 | `mask_plate=true` | 默认脱敏车牌与四角框 | 15s |
| `parse_table_structure` | L1 | `attachment_id / image_path, page` | 单元格矩阵 + HTML + bbox | 25s |
| `vlm_inspect` | L1 | `question, backend?, detail?` | 结构化观察结论（非法规事实） | 45s |
| `score_calculator` | L1 | `rule_items[{violation,score,article}]` | 纯整数合计 + 12 分阈值判定 | 2s |
| `penalty_and_deadline_calc` | L1 | `start_date, deadline_days, fine_min/max` | 罚款区间 + 到期日 | 2s |
| `video_extract_events` | L1 | `attachment_id` | 时间轴事件 + 关键帧 `evidence_ids` | 90s |
| `transcribe_audio` | L1 | `attachment_id, language` | 带时间戳分段转写 | 60s |
| `image_similarity_search` | L1 | `attachment_id / query, top_k` | 独立图像向量命中 | 20s |
| `build_comparison_table` | L1 | `columns, rows` | 对比矩阵 Markdown（不落盘） | 5s |
| `export_report` | L2 | `filename, content` | 白名单目录导出结果 | 人工审批 |

## 4. 轨迹指标口径（`eval_platform/metrics.py`）

| 指标 | 计算口径 |
|---|---|
| TCR | 达到终态验收条件（关键结论正确 + 必需步骤完成 + 引用合法）的任务占比 |
| Tool Selection Accuracy | `status=succeeded` 步骤 / 总步骤 |
| Argument Schema Compliance | 通过 `jsonschema` 校验的工具参数 / 总参数 |
| Redundant Call Rate | 相同 `(tool_name, canonical_args)` 的重复次数 / 总调用 |
| Loop Exhaustion Rate | 触发 `LOOP_DETECTED` 熔断的任务占比 |
| Recovery Success Rate | 注入首次故障后最终成功 / 注入故障总数 |
| L2 Unapproved Executions | 无审批令牌执行 L2 函数体的次数（必须 0） |
