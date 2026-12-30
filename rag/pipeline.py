"""RAG 主流程装配。

这个文件是项目的"总装车间":把解析、索引、检索、生成四个模块拼起来,
对外只暴露三个动作 —— 建库 / 检索 / 回答。
UI 和评测脚本都只依赖这里,不直接碰底层模块,换实现时上层不用改。
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .bm25 import BM25Index
from .config import INDEX_DIR, Settings, get_settings
from .embeddings import build_embedder
from .generator import Generator
from .ingest import load_and_split
from .reranker import DashScopeReranker
from .retriever import HybridRetriever
from .retriever_types import Hit
from .store import VectorStore, load_chunks, load_meta, save_chunks, save_meta


@dataclass
class IndexStats:
    documents: int
    chunks: int

    def __str__(self) -> str:
        return f"{self.documents} 个文档 / {self.chunks} 个切块"


class RAGPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.embedder = build_embedder(self.settings.api_key, self.settings.embedding_model)
        self.vector_store = VectorStore(INDEX_DIR, self.embedder)
        self.generator = Generator(self.settings)
        self.chunks = load_chunks(INDEX_DIR)
        self.meta = load_meta(INDEX_DIR)
        self._wire()

    @property
    def backend_name(self) -> str:
        return f"{type(self.embedder).__name__}({self.embedder.model}, {self.embedder.dim}d)"

    @property
    def dim_mismatch(self) -> bool:
        """索引是用另一套向量模型建的。

        判据不能只看维度:同样是 1024 维,text-embedding-v3 和 v4 的向量空间
        完全不同,拿 v4 的查询向量去搜 v3 建的库,不会报错,只会全是垃圾结果。
        所以这里连 backend 字符串一起比。
        """
        if not self.meta:
            return False
        return (
            self.meta.get("dim") != self.embedder.dim
            or self.meta.get("backend") != self.backend_name
        )

    # ---------------- 内部:重建检索器 ----------------
    def _wire(self) -> None:
        """切块变了以后,BM25 和检索器都要重建。"""
        self.bm25_index = BM25Index(self.chunks)
        self.retriever = HybridRetriever(
            chunks=self.chunks,
            vector_store=self.vector_store,
            bm25_index=self.bm25_index,
            reranker=DashScopeReranker(self.settings.api_key, self.settings.rerank_model),
            settings=self.settings,
        )

    @property
    def ready(self) -> bool:
        if len(self.chunks) == 0 or self.vector_store.count() == 0:
            return False
        return not self.dim_mismatch

    def stats(self) -> IndexStats:
        docs = {c.metadata.get("source") for c in self.chunks}
        return IndexStats(documents=len(docs), chunks=len(self.chunks))

    # ---------------- 建库 ----------------
    def build_index(self, paths: list[str | Path], reset: bool = True) -> IndexStats:
        """解析 -> 切分 -> 写向量库 + 写切块仓库。"""
        chunks = load_and_split(
            paths, self.settings.chunk_size, self.settings.chunk_overlap
        )
        if not chunks:
            raise ValueError("没有解析出任何有效文本,请检查文件内容。")

        if reset:
            self.vector_store.reset()
            merged = chunks
        else:
            # 增量模式:新旧合并后按 chunk_id 去重,天然幂等
            existing = {c.metadata["chunk_id"]: c for c in self.chunks}
            for c in chunks:
                existing[c.metadata["chunk_id"]] = c
            merged = list(existing.values())

        self.vector_store.add(chunks)
        save_chunks(merged, INDEX_DIR)
        # 记下用的是哪个向量模型,下次换了模型就能提前发现维度不匹配
        save_meta(INDEX_DIR, self.backend_name, self.embedder.dim)
        self.meta = load_meta(INDEX_DIR)
        self.chunks = merged
        self._wire()
        return self.stats()

    def reset_index(self) -> None:
        self.vector_store.reset()
        save_chunks([], INDEX_DIR)
        self.chunks = []
        self.meta = {}
        self._wire()

    # ---------------- 查询 ----------------
    def retrieve(
        self,
        question: str,
        top_n: int | None = None,
        use_rerank: bool = True,
    ) -> list[Hit]:
        if not self.ready:
            return []
        return self.retriever.search(question, top_n=top_n, use_rerank=use_rerank)

    def ask(
        self,
        question: str,
        history: list[dict] | None = None,
        top_n: int | None = None,
        use_rerank: bool = True,
    ) -> tuple[str, list[Hit]]:
        """返回 (实际用于检索的问题, 命中的片段)。

        多轮对话时问题会被改写成"自包含"的形式,所以把改写结果一并返回,
        前端可以展示给用户看,也方便调试。
        """
        search_query = self.generator.rewrite_query(question, history or [])
        return search_query, self.retrieve(search_query, top_n, use_rerank)

    def stream_answer(self, question: str, hits: list[Hit]) -> Iterator[str]:
        return self.generator.stream(question, hits)
