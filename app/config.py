"""全局配置：路径、切分参数、检索阈值、模型与开关。

所有密钥只从环境变量 / .env 读取，不写入代码或索引文件。
模型可指向本地目录（默认 `models/<模型名>`，由 scripts/download_models.py 下载）。
"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- 路径 ----
    project_root: Path = PROJECT_ROOT
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    eval_dir: Path = PROJECT_ROOT / "data" / "eval"
    log_dir: Path = PROJECT_ROOT / "logs"
    models_dir: Path = PROJECT_ROOT / "models"
    runtime_dir: Path = PROJECT_ROOT / "data" / "runtime"
    llm_config_path: Path = PROJECT_ROOT / "data" / "runtime" / "llm_config.json"

    # ---- 切分（方案书 §三.1）----
    chunk_min_chars: int = 400
    chunk_max_chars: int = 800
    chunk_overlap_ratio: float = 0.10

    # ---- 检索与融合 ----
    vector_top_k: int = 20
    bm25_top_k: int = 20
    rrf_k: int = 60
    rerank_top_k: int = 5
    # 拒答阈值（scripts/calibrate_threshold.py 在 75 条评测集上标定）：
    # A/B 无重排：query 与 top20 向量命中的最高余弦相似度 < refuse_score_threshold 拒答
    # C/D 有重排：top1 cross-encoder 重排分（logit）< refuse_rerank_threshold 拒答
    refuse_score_threshold: float = 0.63
    refuse_rerank_threshold: float = 0.93
    # 口语俗称→规范术语追加扩展（query_rewrite.normalize_colloquial），默认开启
    colloquial_expand_enabled: bool = True

    # ---- 模型 ----
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dim: int = 512
    embedding_query_instruction: str = "为这个句子生成表示以用于检索相关文章："
    # 重排：默认 BAAI/bge-reranker-base（PyTorch CrossEncoder，中文效果好，GPU 约 300ms/题）
    # 备选：cross-encoder/mmarco-mMiniLMv2-L12-H384-v1（ONNX int8，118MB，CPU 可跑，但短查询分数偏低）
    rerank_model: str = "BAAI/bge-reranker-base"
    bm25_tokenizer: str = "jieba"

    # ---- LLM（OpenAI 兼容接口；llm_* 为当前生效配置，运行时由 llm_config 解析）----
    llm_provider: str = ""  # local / api；留空按 LLM_BASE_URL 是否本机地址自动推断
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout: float = 120.0  # 云端大模型首包偶发较慢，默认放宽；可用 .env LLM_TIMEOUT 覆盖
    # 双档模型服务配置（可选环境变量；更推荐在前端「模型服务」面板配置并保存到 data/runtime/llm_config.json）
    local_llm_base_url: str = ""
    local_llm_model: str = ""
    local_llm_api_key: str = ""
    api_llm_base_url: str = ""
    api_llm_model: str = ""
    api_llm_api_key: str = ""
    llm_fallback_enabled: bool = True  # LLM 不可用时返回检索片段与引用
    # API 模式调用失败时自动切回本地 profile 重试（需本地 profile 已配置且在线）；关闭后直接降级为检索片段
    llm_api_fallback_to_local: bool = True
    # LLM 无依据判官：仅在 llm_api_key 非空时生效；无 key 时自动退回纯阈值口径
    llm_judge_enabled: bool = True
    llm_judge_max_hits: int = 5
    # 评测中的 LLM 忠实度/生成质量判官：同样需 llm_api_key
    llm_faithfulness_enabled: bool = True

    # ---- 解析开关 ----
    ocr_enabled: bool = True
    ocr_lang: str = "ch"
    ocr_dpi: int = 200

    # ---- 评测 ----
    faithfulness_sample_size: int = 30

    # ---- 观测 ----
    log_level: str = "INFO"
    request_log_file: str = "requests.jsonl"

    def ensure_dirs(self) -> None:
        for d in (
            self.raw_dir,
            self.processed_dir,
            self.index_dir,
            self.eval_dir,
            self.log_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def resolve_model_path(self, model: str) -> str:
        """本地 models/<name> 存在则返回本地绝对路径，否则原样返回 HF 模型名。"""
        p = Path(model)
        if p.exists():
            return str(p)
        local = self.models_dir / model.split("/")[-1]
        if local.exists() and any(local.iterdir()):
            return str(local)
        return model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    # 解析本地/API 双档模型配置与 data/runtime/llm_config.json，并写入当前生效的 llm_* 字段
    from app.llm_config import initialize_llm_settings

    initialize_llm_settings(settings)
    return settings
