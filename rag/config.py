"""全局配置。

所有可调参数集中在这里,避免散落在各处。
优先级:环境变量(.env) > 代码里的默认值。

关于"多种模型服务混用":
生成、嵌入、重排是三件独立的事,天然可以来自不同厂商。
本项目支持的最实用组合是:
    生成 -> DeepSeek(便宜、中文好、OpenAI 兼容接口)
    嵌入 -> 阿里云百炼 text-embedding-v3(DeepSeek 官方不提供 embedding)
    重排 -> 阿里云百炼 qwen3.7-text-rerank
如果只用一家,把 LLM_PROVIDER 改成 dashscope 即可。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# ---------- 路径常量 ----------
# PROJECT_ROOT = 本文件的上上级目录(rag/config.py -> rag/ -> 项目根)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"          # 示例文档
UPLOAD_DIR = DATA_DIR / "uploads"     # 网页上传的文档
INDEX_DIR = DATA_DIR / "index"        # 索引落盘位置

# 读取 .env(不存在也不会报错)
# override=True 很重要:环境里可能预置了别的 Key(比如平台代发的),
# 如果不覆盖,.env 里填的值永远不生效,排查起来极其浪费时间。
load_dotenv(PROJECT_ROOT / ".env", override=True)

# 各供应商的默认对话模型
DEFAULT_LLM_MODELS = {
    "deepseek": "deepseek-chat",
    "dashscope": "qwen-plus",
}


def _env_str(key: str, default: str = "") -> str:
    value = os.getenv(key, "").strip()
    return value or default


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass
class Settings:


    # ============ 生成(LLM)============
    llm_provider: str = field(
        default_factory=lambda: _env_str("LLM_PROVIDER", "deepseek").lower()
    )
    llm_model: str = field(default_factory=lambda: _env_str("LLM_MODEL", ""))
    deepseek_api_key: str = field(
        default_factory=lambda: _env_str("DEEPSEEK_API_KEY", "")
    )
    deepseek_base_url: str = field(
        default_factory=lambda: _env_str("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    )

    # ============ 嵌入 + 重排(百炼)============

    dashscope_api_key: str = field(
        default_factory=lambda: _env_str("DASHSCOPE_API_KEY", "")
    )
    embedding_model: str = field(
        default_factory=lambda: _env_str("EMBEDDING_MODEL", "text-embedding-v3")
    )
    rerank_model: str = field(
        default_factory=lambda: _env_str("RERANK_MODEL", "qwen3.7-text-rerank")
    )

    # ============ 切分 ============
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 500))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 80))

    # ============ 检索 ============
    vector_top_k: int = field(default_factory=lambda: _env_int("VECTOR_TOP_K", 15))
    bm25_top_k: int = field(default_factory=lambda: _env_int("BM25_TOP_K", 15))
    rerank_top_n: int = field(default_factory=lambda: _env_int("RERANK_TOP_N", 5))
    # RRF 公式里的平滑常数,60 是论文常用值
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))

    # ============ 生成参数 ============
    temperature: float = 0.2
    max_context_chars: int = 6000  # 喂给 LLM 的上下文长度上限,防止超 token

    def __post_init__(self) -> None:
        # 模型名没显式指定时,按供应商给一个合理默认值
        if not self.llm_model:
            self.llm_model = DEFAULT_LLM_MODELS.get(self.llm_provider, "deepseek-chat")
        if self.llm_provider not in DEFAULT_LLM_MODELS:
            raise ValueError(
                f"不支持的 LLM_PROVIDER={self.llm_provider},"
                f"可选:{'/'.join(DEFAULT_LLM_MODELS)}"
            )

    # ---------- 能力判断 ----------
    # 关键设计:生成能力和嵌入能力要分开判断。
    # 以前只有一个 api_key,两个能力绑死;现在它们来自不同厂商,
    # 所以"能不能回答"和"能不能向量化"是两件事。
    @property
    def api_key(self) -> str:
        """百炼 Key 的别名,嵌入和重排用它。旧脚本不用改。"""
        return self.dashscope_api_key

    @property
    def can_generate(self) -> bool:
        """生成这一步是否可用。"""
        if self.llm_provider == "deepseek":
            return bool(self.deepseek_api_key)
        return bool(self.dashscope_api_key)

    @property
    def can_embed(self) -> bool:
        """向量化是否可用。

        没有百炼 Key 就没有向量检索 —— 这里不再降级成本地哈希向量,
        只用于启动前检查并把问题说清楚(见 embeddings.build_embedder)。
        """
        return bool(self.dashscope_api_key)

    def describe(self) -> str:
        """给界面用的一行状态描述。"""
        gen = f"{self.llm_provider}:{self.llm_model}" if self.can_generate else "不可用"
        emb = self.embedding_model if self.can_embed else "未配置"
        rer = self.rerank_model if self.can_embed else "未配置"
        return f"生成 {gen} | 嵌入 {emb} | 重排 {rer}"

    def ensure_dirs(self) -> None:
        for path in (DOCS_DIR, UPLOAD_DIR, INDEX_DIR):
            path.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """读取配置并保证目录存在。每次调用都重新读环境变量,方便测试。"""
    settings = Settings()
    settings.ensure_dirs()
    return settings
