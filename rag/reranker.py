"""重排(Rerank)。

检索和重排解决的是两个不同的问题:
- 检索(向量/BM25)是**双塔**结构:query 和 doc 各自编码,再算相似度。
  好处是快,可以预先建索引;代价是 query 和 doc 之间没有"逐词交互",精度有限。
- 重排是**交叉编码器**:把 (query, doc) 拼在一起过一遍模型,让模型直接判断相关性。
  精度显著更高,但每对都要算一次,所以只能对少量候选做。

标准做法就是这里写的:粗排召回 15~30 条 -> 精排取前 5 条。
"""

from __future__ import annotations

from .retriever_types import Hit


class DashScopeReranker:
    """调用百炼的重排模型。失败时降级为"不重排",保证链路不中断。

    注意这里的降级和 embedding 的处理不一样:重排是"锦上添花",
    挂了还有 RRF 融合顺序可用;而 embedding 挂了就完全没有向量检索,
    所以那里选择直接报错而不是悄悄换成别的实现。
    """

    def __init__(self, api_key: str, model: str = "qwen3.7-text-rerank"):
        self.api_key = api_key
        self.model = model
        self.last_error: str | None = None

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        if not hits:
            return []
        if not self.api_key:
            return hits[:top_n]

        from dashscope import TextReRank

        documents = [h.chunk.page_content for h in hits]
        try:
            resp = TextReRank.call(
                model=self.model,
                query=query,
                documents=documents,
                top_n=min(top_n, len(documents)),
                return_documents=False,
                api_key=self.api_key,
            )
        except Exception as exc:  # noqa: BLE001 - 重排是"锦上添花",挂了不能影响主流程
            self.last_error = str(exc)
            print(f"[warn] 重排失败,降级为融合排序: {exc}")
            return hits[:top_n]

        if resp.status_code != 200:
            self.last_error = f"{resp.status_code} {resp.message}"
            print(f"[warn] 重排返回异常,降级: {self.last_error}")
            return hits[:top_n]

        reranked: list[Hit] = []
        for item in resp.output["results"]:
            hit = hits[item["index"]]
            hit.score = float(item["relevance_score"])
            hit.stage = "reranked"
            reranked.append(hit)
        return reranked
