"""全链路统一数据契约：入库、检索、生成、评测共用。"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

DocType = Literal["text", "scan", "table", "web"]
EvalConfigName = Literal["A", "B", "C", "D"]
LLMProviderName = Literal["local", "api"]
AttachmentCategory = Literal["image", "document", "audio", "video"]
AttachmentStatus = Literal["queued", "processing", "ready", "failed"]


class DocumentMeta(BaseModel):
    doc_id: str = Field(..., description="稳定文档 ID，由文件名派生")
    title: str
    type: DocType
    file: str = Field(..., description="相对 data/raw 的路径")
    pages: int = 1
    purpose: str = ""
    source_url: str = ""
    source_org: str = ""
    notes: str = ""


class ParsedBlock(BaseModel):
    """解析阶段输出的最小单元（段落或表格）。"""

    doc_id: str
    page: int
    page_end: int | None = None
    title_path: list[str] = Field(default_factory=list)
    content: str
    kind: Literal["text", "table", "ocr"] = "text"
    table_id: str | None = None
    source_url: str = ""
    title: str = ""
    # 每行对应的原始页码（跨页表格切行组块时定位页码区间用），不入 JSON
    line_pages: list[int] = Field(default_factory=list, exclude=True)


class Chunk(BaseModel):
    """入库最小单元，必须带完整元数据用于溯源与评测定位。"""

    chunk_id: str
    doc_id: str
    title: str
    title_path: list[str] = Field(default_factory=list)
    page: int
    page_end: int | None = None
    type: DocType
    content: str
    source_url: str = ""
    kind: Literal["text", "table", "ocr"] = "text"
    table_id: str | None = None
    char_count: int = 0
    bbox: list[float] | None = Field(default=None, description="归一化坐标框 [x0,y0,x1,y1]，来自 OCR/检测框")
    evidence_id: str = Field(default="", description="证据层唯一 ID，供程序校验引用存在性")

    def model_post_init(self, __context: Any) -> None:
        if not self.char_count:
            self.char_count = len(self.content)


class RetrievedHit(BaseModel):
    chunk: Chunk
    score: float = 0.0
    vector_rank: int | None = None
    bm25_rank: int | None = None
    fused_rank: int | None = None
    rerank_score: float | None = None
    rank: int = 0


class RetrievalTrace(BaseModel):
    """保留各阶段排序明细，供 A/B/C/D 对照与坏例分析。"""

    config: str
    query: str
    vector_hits: list[RetrievedHit] = Field(default_factory=list)
    bm25_hits: list[RetrievedHit] = Field(default_factory=list)
    fused_hits: list[RetrievedHit] = Field(default_factory=list)
    final_hits: list[RetrievedHit] = Field(default_factory=list)
    rewrite_used: bool = False
    rewritten_query: str = ""


class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_id: str = ""
    title: str
    page: int
    page_end: int | None = None
    source_url: str
    excerpt: str
    matched_quote: str = Field(default="", description="按查询/答案句定位的支撑句窗口（≤300字）")
    kind: Literal["text", "table", "ocr"] = "text"
    table_id: str | None = None
    bbox: list[float] | None = Field(default=None, description="归一化坐标框 [x0,y0,x1,y1]")
    evidence_id: str = Field(default="", description="对应 EvidenceItem.evidence_id")
    time_span: str = Field(default="", description="视频/音频时间段标注，如 [00:04 - 00:06]")


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["stream", "json"] = "stream"
    config: EvalConfigName = "C"
    use_rewrite: bool = False
    city: str | None = Field(default=None, max_length=32, description="地方标准类问题的城市限定")
    attachment_ids: list[str] = Field(default_factory=list, max_length=5, description="本轮随问题提交的已就绪附件 ID")
    session_id: str | None = Field(default=None, max_length=64, description="可选会话 ID；不传保持原单轮无状态行为")

    @field_validator("attachment_ids")
    @classmethod
    def _clean_attachment_ids(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for raw in v or []:
            aid = str(raw or "").strip()
            if not aid or "/" in aid or "\\" in aid or len(aid) > 64:
                raise ValueError("attachment_id 格式非法")
            if aid not in out:
                out.append(aid)
        if len(out) > 5:
            raise ValueError("单次问答最多携带 5 个附件")
        return out

    @field_validator("query")
    @classmethod
    def _strip_query(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("query 不能为空或仅空白字符")
        return s

    @field_validator("city")
    @classmethod
    def _clean_city(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        return s or None


class ChatEvent(BaseModel):
    """SSE 事件载荷：先出 references，再出 delta / done。"""

    event: Literal["references", "delta", "done", "error"]
    data: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    hit: bool
    refused: bool
    degraded: bool = False
    degraded_reason: str = ""
    latency_ms: float = 0.0
    trace_id: str = ""
    judge_verdict: str = ""
    llm_provider: str = ""
    llm_model: str = ""
    generation_source: Literal["llm", "llm_refusal", "llm_local_fallback", "fallback", "refused", ""] = ""
    attachment_ids: list[str] = Field(default_factory=list)
    nearby_unadopted_hits: list[Citation] = Field(
        default_factory=list, description="拒答时未采用的检索候选，仅供审计，不作为参考来源展示"
    )
    config_note: str = Field(default="", description="已弃用配置/改写选项的实测说明")
    standalone_query: str = Field(default="", description="指代消解后的自包含检索查询")
    rewrite_used: bool = Field(default=False, description="是否发生多轮指代改写")
    session_id: str | None = Field(default=None)


class AttachmentInfo(BaseModel):
    """问答附件元数据（客户端只持有 ID，解析文本由服务端保存，禁止客户端伪造）。"""

    attachment_id: str
    owner_id: str = "default"
    filename: str
    category: AttachmentCategory
    mime_type: str = ""
    size_bytes: int = 0
    status: AttachmentStatus = "queued"
    stage: str = "queued"
    progress: int = 0
    text_chars: int = 0
    segment_count: int = 0
    excerpt: str = ""
    warning: str = ""
    media_info: dict[str, Any] = Field(default_factory=dict)
    error_code: str = ""
    error_message: str = ""
    retry_count: int = 0
    has_preview: bool = False
    created_at: float
    updated_at: float


class AttachmentLimitsResponse(BaseModel):
    max_files_per_message: int
    max_filename_chars: int
    categories: dict[str, dict[str, Any]]
    accept: str
    kb_upload: dict[str, Any]
    notes: list[str] = Field(default_factory=list)


class AttachmentRemoveResponse(BaseModel):
    attachment_id: str
    removed: bool = True


class IngestRequest(BaseModel):
    path: str | None = Field(default=None, description="相对 data/raw 的文件路径")
    doc_ids: list[str] | None = Field(default=None, description="按 doc_id 选择，为空则全量")
    force: bool = False


class IngestJob(BaseModel):
    job_id: str
    status: Literal["queued", "running", "done", "failed"]
    stage: str = "queued"
    message: str = ""
    total: int = 0
    processed: int = 0
    chunk_count: int = 0
    errors: list[str] = Field(default_factory=list)


class LLMConfigRequest(BaseModel):
    """模型服务配置：provider=local 走本地 llama-server，provider=api 走 OpenAI 兼容云端接口。

    base_url/model 留空（None）表示沿用该 provider 已保存的配置；api_key 留空或掩码值同样表示不改密钥。
    """

    provider: LLMProviderName
    base_url: str | None = Field(default=None, max_length=500)
    model: str | None = Field(default=None, max_length=200)
    api_key: str | None = Field(default=None, max_length=500)

    @field_validator("base_url")
    @classmethod
    def _check_base_url(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not s:
            raise ValueError("base_url 不能为空")
        if not s.startswith(("http://", "https://")):
            raise ValueError("base_url 必须以 http:// 或 https:// 开头")
        return s.rstrip("/")

    @field_validator("model")
    @classmethod
    def _check_model(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not s:
            raise ValueError("model 不能为空")
        return s

    @field_validator("api_key")
    @classmethod
    def _clean_key(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return v.strip()


class EvalRequest(BaseModel):
    eval_set_path: str | None = None
    configs: list[EvalConfigName] = Field(default_factory=lambda: ["A", "B", "C"], min_length=1)


class EvalMetrics(BaseModel):
    config: str
    recall_at_5: float = 0.0
    recall_at_20: float = 0.0
    refusal_accuracy: float = 0.0
    false_refusal_rate: float | None = None
    faithfulness: float | None = None
    faithfulness_note: str = ""
    generation_quality: dict[str, Any] = Field(default_factory=dict)
    p95_latency_ms: float = 0.0
    sample_count: int = 0
    recall_by_type: dict[str, float] = Field(default_factory=dict)
    badcases: list[dict[str, Any]] = Field(default_factory=list)


class EvalReport(BaseModel):
    eval_set: str
    metrics: list[EvalMetrics] = Field(default_factory=list)
    generated_at: str = ""


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    index_counts: dict[str, int] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
