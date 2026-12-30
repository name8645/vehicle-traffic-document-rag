# LangChain / LangGraph 接入说明书

> 项目：基于混合检索与评测闭环的车辆交管多模态知识库 RAG 系统
> 版本：v1.0 ｜ 日期：2026-12-29
> 目标：在不改动现有 RAG 主链路的前提下，增加 LangChain 工具抽象与 LangGraph 编排层，补齐「Agent / 工具调用」能力，并产出可量化对照结果。

---

## 一、目标与边界

### 1.1 做什么

- 新增 `app/agent/` 编排包：用 `langchain_core.tool` 定义只读工具，用 `langgraph.StateGraph` 编排「路由 → 工具调用 → 拒答判定 → 生成」，允许模型自主选工具、多轮调用并带循环上限。
- 新增 `POST /agent/chat`，与原 `POST /chat` 并存，响应结构兼容 `ChatResponse` 并追加 `steps` / `tool_calls`。
- 用现有 v2 100 条评测集跑一次「原 RAG vs LangGraph Agent」对照，形成 `docs/eval_agent_vs_rag.md`。

### 1.2 不做什么（硬性边界）

| 禁止项 | 原因 |
|---|---|
| 不用 LangChain 重写入库、切分、OCR | 现有 22 份 / 300 页、1396 chunks、OCR 97.80% 已验收，重写零收益 |
| 不用 LangChain 替换 Chroma / BM25 / RRF / reranker | 手写链路可控，且 A/B/C/D 对照口径依赖它 |
| 不另起一套 LLM 密钥或端点 | 必须复用 `LLMClient` 的本地/云端切换与 401/429 降级 |
| 不改 `requirements.txt` 与 `Dockerfile` | 保证原 63 passed、Docker 18/18 验收不受影响 |
| 不写没有真实工具调用的「假 Agent」 | 只有工具调用的图才叫 Agent，单工具只是 workflow |

### 1.3 复用关系总览

```
POST /agent/chat
  └─ app/agent/graph.py  (StateGraph)
       ├─ app/agent/llm_adapter.py → app/generation/llm.py (LLMClient)
       ├─ app/agent/tools.py
       │    ├─ app/retrieval/hybrid.py (HybridRetriever.retrieve)
       │    ├─ app/generation/citations.py (build_context)
       │    └─ app/generation/refusal.py (refusal_signal)
       ├─ app/generation/refusal.py (decide_refusal, refusal_response)
       ├─ app/generation/judge.py (get_default_judges)
       ├─ app/generation/llm.py (fallback_answer, local_fallback_client)
       └─ app/logging_utils.py (Timer, log_request)
```

---

## 二、环境准备

### 2.1 依赖

新建 `requirements-agent.txt`（不并入 `requirements.txt`）：

```
langchain-core>=0.3,<1.0
langgraph>=0.2,<1.0
```

不需要 `langchain` 元包，也不需要 `langchain-openai`：现有 `LLMClient` 已经走 OpenAI 兼容 HTTP 接口，适配成 `BaseChatModel` 即可，避免引入第二套客户端与密钥配置。

### 2.2 安装与验证

```bash
cd D:/DeepLearningCode/车辆交管文档知识库RAG系统
D:/Anaconda3/python.exe -m pip install -r requirements-agent.txt
D:/Anaconda3/python.exe -c "import langchain_core, langgraph; print(langchain_core.__version__, langgraph.__version__)"
D:/Anaconda3/python.exe -m pytest -q
```

最后一条必须先通过（当前基线 63 passed），再开始改代码。

### 2.3 配置

`.env` 不改动。Agent 自动沿用当前生效的 `llm_provider / llm_base_url / llm_model / llm_api_key` 及本地回退 profile。

---

## 三、文件清单

| 操作 | 路径 | 说明 |
|---|---|---|
| 新增 | `requirements-agent.txt` | 见 §2.1 |
| 新增 | `app/agent/__init__.py` | 导出 `build_graph` |
| 新增 | `app/agent/state.py` | `AgentState` 类型定义 |
| 新增 | `app/agent/llm_adapter.py` | `LLMClient` → `BaseChatModel` 适配 |
| 新增 | `app/agent/tools.py` | 两个只读 LangChain 工具 |
| 新增 | `app/agent/graph.py` | `StateGraph` 编排与条件边 |
| 新增 | `app/api/agent.py` | `POST /agent/chat` |
| 修改 | `app/main.py` | 注册 `agent.router`（仅加一行） |
| 新增 | `tests/test_agent.py` | 图编译、工具调用、拒答、降级、循环上限 |
| 新增 | `docs/eval_agent_vs_rag.md` | 100 条对照评测结果 |
| 修改 | `README.md` | 增加「Agent 编排（LangGraph）」一节 |

---

## 四、逐文件实现规格

### 4.1 `app/agent/state.py`

```python
from __future__ import annotations
from typing import Any, TypedDict

from app.schemas import Citation, RetrievalTrace, RetrievedHit


class AgentState(TypedDict, total=False):
    # 输入（来自 ChatRequest）
    query: str
    mode: str                    # json / stream
    config: str                  # A / B / C / D
    top_k: int
    city: str | None
    attachment_ids: list[str]
    trace_id: str

    # 图内流转
    messages: list[Any]          # BaseMessage 列表，承载 tool_calls
    tool_calls: list[dict[str, Any]]
    steps: list[str]
    tool_round: int
    chosen_tool: str
    trace: RetrievalTrace | None
    hits: list[RetrievedHit]
    citations: list[Citation]
    context: str
    decision: Any                # RefusalDecision
    answer: str
    refused: bool
    degraded: bool
    degraded_reason: str
    judge_verdict: str
    llm_provider: str
    llm_model: str
    generation_source: str
    latency_ms: float
```

### 4.2 `app/agent/llm_adapter.py`

把现有 `LLMClient` 适配成 LangChain `BaseChatModel`。**所有请求仍走现有 `chat_messages()`**，密钥、端点、重试与降级逻辑完全复用。

```python
from __future__ import annotations
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.generation.llm import LLMClient


class RagChatModel(BaseChatModel):
    """将现有 LLMClient 适配为 LangChain BaseChatModel，不引入新密钥。"""
    client: LLMClient

    @property
    def _llm_type(self) -> str:
        return "vehicle-rag-llmclient"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        payload = [
            {"role": "system" if m.type == "system" else ("assistant" if m.type == "ai" else "user"),
             "content": str(m.content)}
            for m in messages
        ]
        text = self.client.chat_messages(payload, temperature=0.0)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
```

绑定工具时调用 `RagChatModel(client=LLMClient()).bind_tools([hybrid_retrieve, compare_articles])`。注意：当前本地/云端模型必须支持 function calling；若不支持，`tools.py` 的两个 `@tool` 函数仍可独立调用，图退化为确定性 workflow（见 §7 风险）。

### 4.3 `app/agent/tools.py`

两个工具都只读，且都返回 JSON 字符串（含引用与判据分），便于模型读取和日志留痕。

```python
from __future__ import annotations

import json
from langchain_core.tools import tool

from app.generation.citations import build_context
from app.generation.refusal import refusal_signal
from app.retrieval.hybrid import HybridRetriever


def _run_retrieve(query: str, city: str | None, config: str, top_k: int) -> dict:
    trace = HybridRetriever().retrieve(query, config=config, top_k=top_k, city=city)
    context, citations = build_context(trace.final_hits)
    score, signal = refusal_signal(trace)
    return {
        "trace": trace,
        "context": context,
        "citations": [c.model_dump() for c in citations],
        "confidence": score,
        "signal": signal,
    }


@tool
def hybrid_retrieve(query: str, city: str | None = None, config: str = "C", top_k: int = 5) -> str:
    """在车辆交管文档知识库中做向量+BM25混合检索与重排，返回带页码出处的资料片段与置信度。"""
    res = _run_retrieve(query, city, config, top_k)
    return json.dumps(
        {"citations": res["citations"], "confidence": res["confidence"], "signal": res["signal"],
         "context": res["context"]},
        ensure_ascii=False,
    )


@tool
def compare_articles(query_a: str, query_b: str, city: str | None = None, config: str = "C") -> str:
    """对比两条交管规定或两个城市口径的原文差异，分别返回带出处的资料片段。"""
    a = _run_retrieve(query_a, city, config, 5)
    b = _run_retrieve(query_b, city, config, 5)
    return json.dumps(
        {"a": {"citations": a["citations"], "context": a["context"]},
         "b": {"citations": b["citations"], "context": b["context"]}},
        ensure_ascii=False,
    )


TOOLS = [hybrid_retrieve, compare_articles]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
```

说明：`_run_retrieve` 返回的 `trace` 不进工具字符串，由图节点内部保留，用于 `decide_refusal` 与 `RetrievalTrace` 日志一致性。实现方式二选一：工具节点直接调用 `_run_retrieve` 并记录 `tool_calls`，或把 `trace` 存在 `contextvars.ContextVar` 中供节点读取。推荐前者，无隐式状态。

### 4.4 `app/agent/graph.py`

节点与边：

| 节点 | 动作 | 失败/边界处理 |
|---|---|---|
| `router` | 写入输入字段，构造 `SystemMessage`（含 `SYSTEM_PROMPT` 与「只能调用给定只读工具、无依据必须拒答」约束）+ `HumanMessage(query)`，初始化 `tool_round=0`、`steps` | 无 |
| `call_tools` | 用 `RagChatModel(client=LLMClient()).bind_tools(TOOLS)` 生成一轮；解析 `AIMessage.tool_calls`，逐个执行 `TOOLS_BY_NAME`，记录 `tool_calls`、`chosen_tool`、`trace`、`citations`、`context`；`tool_round += 1` | 工具名非法或调用异常 → 记 `steps` 并回退调用 `hybrid_retrieve`；无 tool_calls 时也执行一次 `hybrid_retrieve`，确保有检索证据 |
| `decide` | `decide_refusal(state["trace"], judges=get_default_judges())`；附件场景沿用 `/chat` 的「不因库内阈值误拒附件」规则 | `judges` 不可用时自动退回纯阈值口径 |
| `generate` | 拒答则 `refusal_response()`；否则用 `LLMClient().chat_messages([SYSTEM_PROMPT, user])` 生成，做 `_is_self_refusal` 检查；异常走 `local_fallback_client` → `fallback_answer` | 复用 `/chat` 的降级顺序与 `sanitize_error` |

条件边：

```
START → router → call_tools → _has_more_rounds?
    ├─ True 且 tool_round < MAX_TOOL_ROUNDS(=2) → call_tools
    └─ False → decide → _is_refused?
                         ├─ True  → END（answer = refusal_response()）
                         └─ False → generate → END
```

拼接响应字段时，`trace_id` 由接口层生成，`latency_ms` 用 `Timer()` 计算，`_log()` 复用 `app/api/chat.py` 的字段口径（`generation_source` 可取值不变，建议新增 `agent` 前缀区分或记录在 `steps`）。

### 4.5 `app/api/agent.py`

```python
from fastapi import APIRouter
from app.schemas import ChatRequest, ChatResponse
from pydantic import BaseModel, Field

router = APIRouter(prefix="/agent", tags=["agent"])


class AgentChatResponse(ChatResponse):
    steps: list[str] = Field(default_factory=list)
    tool_calls: list[dict] = Field(default_factory=list)


@router.post("/chat", response_model=AgentChatResponse)
def agent_chat(req: ChatRequest):
    # 1. uuid 生成 trace_id，Timer 开始计时
    # 2. 调用 build_graph().invoke({...})
    # 3. 组装 AgentChatResponse 并调用 _log(...)
    # 4. 异常按 app/errors.py 统一结构抛出
    ...
```

在 `app/main.py` 增加：

```python
from app.api import agent as agent_api
...
app.include_router(agent_api.router)
```

---

## 五、验收标准与测试

### 5.1 新增 `tests/test_agent.py` 至少覆盖 6 项

| 用例 | 断言 |
|---|---|
| `test_graph_compiles` | `build_graph().compile()` 成功，节点名与边符合 §4.4 |
| `test_two_tools_registered` | `TOOLS_BY_NAME` 含 `hybrid_retrieve` 与 `compare_articles`，且均为只读 `@tool` |
| `test_hybrid_retrieve_returns_citations` | 输入「闯红灯扣几分」，返回 citations 非空、confidence 与 signal 字段存在 |
| `test_refusal_path` | 输入库外问题，走 `decide` 后 `refused=True`、`answer == refusal_response()`、不调用 generate |
| `test_no_api_key_degrades` | 清空 `llm_api_key` 后仍返回检索片段与引用，不抛异常 |
| `test_tool_round_limit` | 模型持续请求工具时，轮次不超过 `MAX_TOOL_ROUNDS`，图正常结束 |

### 5.2 命令

```bash
D:/Anaconda3/python.exe -m pytest -q                 # 原 63 + 新增 ≥6 全过
D:/Anaconda3/python.exe -m uvicorn app.main:app --reload --port 8000
curl -X POST http://127.0.0.1:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"闯红灯扣几分","mode":"json","config":"C"}'
```

响应应包含 `answer`、`citations`、`hit`、`refused`、`steps`、`tool_calls`、`trace_id`。

### 5.3 对照评测（简历指标的来源）

用 `data/eval/eval_set_v2.json` 100 条，分别跑原 `/chat` 与 `/agent/chat`（同配置 C、同 100 条），输出 `docs/eval_agent_vs_rag.md`：

| 指标 | 原 RAG | LangGraph Agent | 是否允许退化 |
|---|---|---|---|
| Recall@5 / Recall@20 | 0.9398 / 0.9880 | 实测 | 不低于原值 |
| 拒答准确率 | 1.0000 | 实测 | 不低于原值 |
| 误拒率 | 0.0120 | 实测 | 不高于原值 |
| 平均工具调用次数 | — | 实测 | 需 >1.0 才说明真用了 Agent |
| 平均延迟 | 实测 | 实测 | 记录即可，不设硬线 |

**若 Agent 版指标退化，保留原 `/chat` 为默认，Agent 仅作为可选能力展示，不要强行替换。**

---

## 六、README、Git 与简历联动

### 6.1 README 增加一节

标题「Agent 编排（LangGraph，可选）」，内容写明：目录结构、与自研 RAG 的复用关系、`POST /agent/chat` 调用示例、`requirements-agent.txt` 按需安装、对照评测结果链接。

### 6.2 提交推送

```bash
git add requirements-agent.txt app/agent app/api/agent.py app/main.py \
        tests/test_agent.py docs/eval_agent_vs_rag.md docs/LangChain_LangGraph接入说明书.md README.md
git commit -m "feat(agent): add optional LangGraph orchestration on top of RAG"
git push origin main
```

`origin` 已是 `https://github.com/name8645/vehicle-traffic-document-rag.git`。确认 `.env` 在 `.gitignore` 中、未被加入暂存区。

### 6.3 简历写法

- **最小版完成后**：技能栏补 `LangChain / LangGraph`，项目经历可提一句「基于 LangGraph 编排检索与工具调用」。
- **完整版 + 对照评测完成后**：项目经历补一条 bullet：
  > 基于 LangGraph 扩展 Agent 编排：封装混合检索与条款对比两个只读工具，带工具轮次上限与无依据拒答兜底，在 100 条评测集上完成与原链路对照，Recall@5 0.9398、拒答准确率 1.0000、平均工具调用 X 次。

数字必须来自 §5.3 实测，禁止预估填数。

---

## 七、风险与回滚

| 风险 | 处理 |
|---|---|
| 本地/云端模型不支持 function calling | 工具改由 `router` 规则选择（确定性 workflow），`bind_tools` 路径保留；简历不写「自主工具选择」 |
| Agent 版延迟明显上升 | 限制 `MAX_TOOL_ROUNDS=2`，工具调用不加跨轮重试；默认路由仍用 `/chat` |
| 拒答或误拒指标退化 | 不替换默认链路，只保留 `/agent/chat` 作为能力展示，并在文档中如实说明 |
| 依赖包与现有环境冲突 | `requirements-agent.txt` 独立安装，不进 `requirements.txt` / `Dockerfile` |
| 回滚 | `git revert <commit>` 即可；原 `/chat`、索引文件、评测集全程未改动 |

---

## 八、工期拆分

| 阶段 | 内容 | 产出 |
|---|---|---|
| 第 1 天 | 装依赖、`state.py`、`llm_adapter.py`、`tools.py` 单工具 | 工具可独立调用 |
| 第 2 天 | `graph.py` 编译跑通、`agent.py` 与 `main.py` 注册、`test_agent.py` | `/agent/chat` 可用，pytest 全过 |
| 第 3–5 天 | 第二工具、拒答/降级/循环上限完善、README 与推送 | 最小版上线，简历可写 LangChain/LangGraph |
| 第 2 周 | 100 条对照评测、`eval_agent_vs_rag.md` | 简历可写 Agent 开发经验与量化对照 |
