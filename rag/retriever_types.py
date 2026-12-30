"""检索结果的统一数据结构。

单独放一个文件,是为了避免 retriever.py 和 reranker.py 互相 import 形成循环依赖。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.documents import Document


@dataclass
class Hit:
    """一条检索结果。

    score 的含义随 stage 变化,这点在实际调试时很重要:
    - stage="vector"    -> 余弦相似度,越大越好,范围约 [-1, 1]
    - stage="bm25"      -> BM25 原始分,无固定上界,只能同查询内比较
    - stage="fused"     -> RRF 融合分,量级很小(约 0.01~0.03),只用于排序
    - stage="reranked"  -> 重排相关性分数,[0, 1],可以直接当置信度看
    """

    chunk: Document
    score: float = 0.0
    stage: str = "vector"
    vector_rank: int = -1      # 在向量召回里的名次(从 0 开始,-1 表示没被召回)
    bm25_rank: int = -1        # 在 BM25 召回里的名次
    matched_terms: list[str] = field(default_factory=list)  # 命中的关键词,用于解释

    @property
    def source(self) -> str:
        return str(self.chunk.metadata.get("source", "unknown"))

    @property
    def page(self) -> int:
        return int(self.chunk.metadata.get("page", 0))

    @property
    def chunk_id(self) -> str:
        return str(self.chunk.metadata.get("chunk_id", ""))

    @property
    def text(self) -> str:
        return self.chunk.page_content

    def cite(self) -> str:
        """生成引用标签,如 "产品手册.pdf 第 3 页"。"""
        return f"{self.source} 第 {self.page} 页" if self.page else self.source
