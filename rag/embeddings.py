

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    """向量模型的统一接口。

    上层(store / retriever)只依赖这三个成员,不关心背后是哪家模型。
    """

    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class DashScopeEmbedder:
    """封装 dashscope SDK,主要解决两件事:批量上限、失败重试。

    text-embedding-v3 单次最多 10 条文本,超了会报错,所以必须分批。
    """

    def __init__(self, api_key: str, model: str = "text-embedding-v3", batch_size: int = 10):
        if not api_key:
            raise ValueError("缺少 DASHSCOPE_API_KEY")
        self.api_key = api_key
        self.model = model
        self.batch_size = batch_size
        self.dim = 1024  # text-embedding-v3 默认输出 1024 维

    def _call(self, batch: list[str]) -> list[list[float]]:
        from dashscope import TextEmbedding

        last_error: Exception | None = None
        # 网络抖动很常见,重试两次足够;
        # 但 4xx 是"参数错/欠费/无权限",重试没有意义,只会让用户多等十几秒。
        for attempt in range(3):
            try:
                resp = TextEmbedding.call(
                    model=self.model, input=batch, api_key=self.api_key
                )
                if resp.status_code == 200:
                    # 返回顺序不保证和输入一致,按 text_index 还原
                    items = sorted(resp.output["embeddings"], key=lambda x: x["text_index"])
                    return [item["embedding"] for item in items]
                if 400 <= resp.status_code < 500:
                    raise RuntimeError(
                        f"Embedding 调用失败 code={resp.status_code} msg={resp.message}"
                    )
                last_error = RuntimeError(
                    f"Embedding 调用失败 code={resp.status_code} msg={resp.message}"
                )
            except RuntimeError:
                raise
            except Exception as exc:  # noqa: BLE001 - 网络层异常
                last_error = exc
            print(f"[warn] embedding 第 {attempt + 1} 次失败,重试中…")
        raise RuntimeError(f"Embedding 重试耗尽: {last_error}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            vectors.extend(self._call(texts[i : i + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._call([text])[0]


def build_embedder(api_key: str, model: str) -> Embedder:
    """根据配置,返回向量化模型。

    Args:
        api_key:百炼 API Key。
        model:向量化模型名称,目前只支持 "text-embedding-v3"。
    """
    if not api_key:
        raise ValueError(
            "缺少 DASHSCOPE_API_KEY:向量化必须使用百炼 text-embedding-v3,"
            "请在 .env 里填写 DASHSCOPE_API_KEY 后重试。"
        )
    return DashScopeEmbedder(api_key=api_key, model=model)
