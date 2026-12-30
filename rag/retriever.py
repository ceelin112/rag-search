"""混合检索:HNSW 向量召回 + BM25 召回,再用 RRF 融合。

为什么不直接把两路分数加权平均?
两种分数根本不可比 —— 余弦相似度在 [0,1],BM25 分数可能到 20 也可能到 200,
而且量级随查询长度剧烈变化。任何"加个权重"的做法都要针对数据集调参,很脆弱。

RRF(Reciprocal Rank Fusion)绕开了这个问题:它只用**名次**,不用分数。
    score(d) = Σ  1 / (k + rank_i(d))
- 一个文档如果在两路里都排前面,它的分数会自然叠加,排名上升
- 只有一路召回也不会被完全埋没
- k=60 是原论文的经验值,作用是压平"头部名次"的差距,避免单路第一碾压一切

这个公式在实际项目里几乎不需要调参,是工业界融合多路召回最常用的做法。
"""

from __future__ import annotations

from collections import defaultdict

from langchain_core.documents import Document

from .bm25 import BM25Index
from .config import Settings, get_settings
from .retriever_types import Hit
from .store import VectorStore


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Document],
        vector_store: VectorStore,
        bm25_index: BM25Index,
        reranker=None,
        settings: Settings | None = None,
    ):
        self.chunks = chunks
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.reranker = reranker
        self.settings = settings or get_settings()
        # chunk_id -> 块对象,融合时按 ID 归一,避免同一块出现在两条结果里
        self.by_id: dict[str, Document] = {
            str(c.metadata.get("chunk_id")): c for c in chunks
        }
        # 记录向量路最近一次失败原因,便于 UI 提示"当前退化为 BM25"
        self.vector_error: str | None = None

    # ---------------- 单路召回 ----------------
    def vector_search(self, query: str, k: int | None = None) -> list[Hit]:
        """向量召回。

        这里刻意吞掉异常并降级为空结果,原因是:
        向量路依赖外部 Embedding 服务,一旦欠费/超时/网络抖动,
        整个问答都应该还能靠 BM25 撑住,而不是直接报错白屏。
        """
        k = k or self.settings.vector_top_k
        hits: list[Hit] = []
        try:
            results = self.vector_store.search(query, k)
            self.vector_error = None
        except Exception as exc:  # noqa: BLE001
            self.vector_error = str(exc)
            print(f"[warn] 向量召回失败,本轮降级为纯 BM25: {exc}")
            return []

        for rank, (chunk_id, similarity) in enumerate(results):
            chunk = self.by_id.get(chunk_id)
            if chunk is None:
                continue
            hits.append(
                Hit(chunk=chunk, score=similarity, stage="vector", vector_rank=rank)
            )
        return hits

    def bm25_search(self, query: str, k: int | None = None) -> list[Hit]:
        k = k or self.settings.bm25_top_k
        hits: list[Hit] = []
        for rank, (index, score) in enumerate(self.bm25_index.search(query, k)):
            chunk = self.chunks[index]
            hits.append(
                Hit(
                    chunk=chunk,
                    score=score,
                    stage="bm25",
                    bm25_rank=rank,
                    matched_terms=self.bm25_index.matched_terms(query, index),
                )
            )
        return hits

    # ---------------- RRF 融合 ----------------
    def _fuse(self, vector_hits: list[Hit], bm25_hits: list[Hit]) -> list[Hit]:
        k = self.settings.rrf_k
        scores: dict[str, float] = defaultdict(float)
        merged: dict[str, Hit] = {}

        for rank, hit in enumerate(vector_hits):
            cid = hit.chunk_id
            scores[cid] += 1.0 / (k + rank + 1)
            merged[cid] = hit

        for rank, hit in enumerate(bm25_hits):
            cid = hit.chunk_id
            scores[cid] += 1.0 / (k + rank + 1)
            if cid in merged:
                # 两路都召回了:保留向量分数,补上 BM25 的信息,这是最可信的一类结果
                existing = merged[cid]
                existing.bm25_rank = rank
                existing.matched_terms = hit.matched_terms
            else:
                # 只有 BM25 召回,需要修正它在"向量视角"下的名次
                hit.vector_rank = -1
                merged[cid] = hit

        fused = []
        for cid, hit in merged.items():
            hit.score = scores[cid]
            hit.stage = "fused"
            fused.append(hit)
        fused.sort(key=lambda h: h.score, reverse=True)
        return fused

    # ---------------- 对外主入口 ----------------
    def search(
        self,
        query: str,
        top_n: int | None = None,
        use_rerank: bool = True,
    ) -> list[Hit]:
        """粗排召回 -> RRF 融合 -> 精排。"""
        top_n = top_n or self.settings.rerank_top_n
        vector_hits = self.vector_search(query)
        bm25_hits = self.bm25_search(query)
        fused = self._fuse(vector_hits, bm25_hits)

        if not fused:
            return []
        if use_rerank and self.reranker is not None:
            return self.reranker.rerank(query, fused, top_n)
        return fused[:top_n]
