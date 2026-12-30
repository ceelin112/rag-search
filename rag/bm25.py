"""BM25 关键词索引。

为什么需要它?
向量检索擅长"语义相似",但对专有名词、型号、代码标识符很弱 ——
用户问 "Qwen2.5-7B 的上下文长度",向量模型可能召回一堆泛泛而谈的段落,
而 BM25 靠精确词匹配能一击命中。两者互补,这就是混合检索的动机。

BM25 是经典算法(1994),核心思想:一个词在当前文档里出现越多、在全局出现越少,
它的区分度就越高。不需要训练,不需要 GPU,是性价比极高的基线。
"""

from __future__ import annotations

import math
from collections import Counter

import jieba
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

# 中文停用词:高频但几乎不携带信息,留着只会稀释分数
# 单字虚词尤其要清掉 —— 像「的」「能」「在」几乎每段都有,
# 不滤掉的话它们会靠词频把无关段落抬到前面(BM25 只看词频和稀有度,不懂语法)。
STOPWORDS = set(
    """的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 它们 这个 那个
    这些 那些 自己 什么 怎么 如何 可以 因为 所以 但是 如果 虽然 然后 还是
    已经 不是 这样 那样 以及 通过 进行 对于 关于 其中 由于 因此 并且
    能 会 要 把 被 让 给 对 从 到 在 有 也 还 又 才 只 更 用 做 说 看
    吗 呢 吧 啊 呀 嘛 哦 的话 一些 一样 时候 现在
    应该""".split()
)
# 注意:不要盲目往这里加疑问词。
# 试过把"为什么/可能/是否"一起加进来,结果 BM25 单路变准了,
# 但混合检索的 MRR 从 1.000 掉到 0.892 —— 因为 RRF 依赖两路的相对名次,
# 一路重排会连带打乱融合结果。每次改这里都必须跑 evaluate.py 验证。

# 标点直接丢掉
_PUNCT = set("，。！？；：、（）《》“”‘’—…·,.;:!?()[]{}<>\"' \t\n\r")


def tokenize(text: str) -> list[str]:
    """中文分词。

    lcut_for_search 是 jieba 的"搜索引擎模式":长词会被额外切出更短的子词
    (如"自然语言处理" -> "自然语言" + "处理")。
    这对检索有利 —— 用户可能只输入了子词,也能匹配上。
    """
    tokens = jieba.lcut_for_search(text.lower())
    return [
        t for t in tokens
        if t not in _PUNCT and t not in STOPWORDS and len(t.strip()) > 0
    ]


class BM25Index:
    """内存索引。建库时喂入全部切块,检索时返回 (块下标, 分数)。"""

    def __init__(self, chunks: list[Document]):
        self.chunks = chunks
        self._corpus_tokens = [tokenize(c.page_content) for c in chunks]
        self._bm25: BM25Okapi | None = None
        self._idf_cache: dict[str, float] = {}
        if self._corpus_tokens and any(self._corpus_tokens):
            self._bm25 = BM25Okapi(self._corpus_tokens)
            self._idf_cache = self._build_idf_cache()

    def _build_idf_cache(self) -> dict[str, float]:
        """提前算好每个词的 IDF,用于给关键词"加权解释"(UI 里展示命中了哪些词)。"""
        n_docs = len(self._corpus_tokens)
        df: Counter = Counter()
        for tokens in self._corpus_tokens:
            df.update(set(tokens))
        return {
            word: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for word, freq in df.items()
        }

    def idf(self, word: str) -> float:
        return self._idf_cache.get(word, 0.0)

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if self._bm25 is None:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        # argsort 降序,取前 k 个,同时过滤掉 0 分(完全没匹配上)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(idx, float(score)) for idx, score in ranked[:k] if score > 0]

    def matched_terms(self, query: str, idx: int) -> list[str]:
        """该块命中了查询里的哪些词 —— 用于结果解释,让检索过程不再是黑盒。"""
        query_tokens = set(tokenize(query))
        doc_tokens = set(self._corpus_tokens[idx]) if idx < len(self._corpus_tokens) else set()
        return sorted(query_tokens & doc_tokens)
