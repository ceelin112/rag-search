"""存储层:向量库 + 原始切块的持久化。

设计取舍:
- 向量用 Chroma 持久化到本地,重启不用重新算 embedding(省钱又省时间)
- 切块原文额外存一份 JSONL。原因:BM25 索引需要原始文本,
  而且 Chroma 只适合存向量和短元数据,不适合当"文档仓库"用
"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.documents import Document

from .embeddings import Embedder


# --------------------------------------------------------------------------
# 一、切块仓库:chunks.jsonl
# --------------------------------------------------------------------------
CHUNKS_FILE = "chunks.jsonl"
META_FILE = "index_meta.json"


def save_chunks(chunks: list[Document], index_dir: Path) -> None:
    """一行一个 JSON,好处是能流式读写、坏了也只坏一行。"""
    path = index_dir / CHUNKS_FILE
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            record = {"text": chunk.page_content, "metadata": chunk.metadata}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_chunks(index_dir: Path) -> list[Document]:
    path = index_dir / CHUNKS_FILE
    if not path.exists():
        return []
    chunks: list[Document] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            chunks.append(
                Document(page_content=record["text"], metadata=record["metadata"])
            )
    return chunks


# --------------------------------------------------------------------------
# 索引元信息:记录建库时用的向量模型和维度
# --------------------------------------------------------------------------
def save_meta(index_dir: Path, backend: str, dim: int) -> None:
    """记录建库时用的 embedding 后端和维度。

    这一步看着多余,其实是防一个很常见的事故:
    换了 embedding 模型(比如 text-embedding-v2 -> v3,或者换了厂商),
    查询向量和库里的向量维度/空间不一致,Chroma 不会报错,
    只会返回一堆看着正常、实际毫无意义的排序结果。
    有了这个文件就能提前发现并提示"请重建索引"。
    注意 backend 字符串也要存 —— 同为 1024 维的不同模型,向量空间并不兼容。
    """
    path = index_dir / META_FILE
    path.write_text(
        json.dumps({"backend": backend, "dim": dim}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_meta(index_dir: Path) -> dict:
    path = index_dir / META_FILE
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


# --------------------------------------------------------------------------
# 二、向量库:Chroma
# --------------------------------------------------------------------------
class VectorStore:
    """对 Chroma 的薄封装,只暴露 add / search / count / reset 四个动作。

    为什么不用 LangChain 的 Chroma 包装?因为这里 embedding 是提前算好的,
    直接用原生 API 反而更透明,出问题也好排查。
    """

    COLLECTION = "chunks"

    def __init__(self, persist_dir: Path, embedder: Embedder):
        import chromadb

        persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        # cosine 距离对文本检索比默认的 L2 更合适
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        """清空向量库。删掉 collection 再重建,比逐条 delete 快得多。"""
        try:
            self.client.delete_collection(self.COLLECTION)
        except Exception:  # noqa: BLE001 - collection 不存在时忽略
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Document]) -> None:
        if not chunks:
            return
        # 用 chunk_id 当主键,重复建库不会产生重复条目(upsert 语义)
        self.collection.upsert(
            ids=[c.metadata["chunk_id"] for c in chunks],
            documents=[c.page_content for c in chunks],
            metadatas=[_sanitize(c.metadata) for c in chunks],
            embeddings=self.embedder.embed_documents([c.page_content for c in chunks]),
        )

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """返回 [(chunk_id, 相似度)],相似度已从余弦距离换算到 [0,1] 区间。"""
        if self.count() == 0:
            return []
        result = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=min(k, self.count()),
            include=["distances"],
        )
        ids = result["ids"][0]
        distances = result["distances"][0]
        return [(cid, 1.0 - float(dist)) for cid, dist in zip(ids, distances)]


def _sanitize(metadata: dict) -> dict:
    """Chroma 只接受 str/int/float/bool,这里做一次兜底转换。"""
    clean: dict = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean
