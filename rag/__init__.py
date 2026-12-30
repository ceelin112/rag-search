"""RAG 知识库问答系统。

把各模块的能力收拢到这里,外部可以直接 `from rag import RAGPipeline`。
"""

from .config import Settings, get_settings
from .pipeline import RAGPipeline
from .retriever_types import Hit

__all__ = ["RAGPipeline", "Settings", "get_settings", "Hit"]
__version__ = "1.0.0"
