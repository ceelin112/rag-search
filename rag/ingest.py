"""文档加载与切分。

RAG 的第一步:把各种格式的文件变成一段段"可检索的小块"(chunk)。
这块的工程质量直接决定后面检索的上限 —— 切得烂,再好的模型也救不回来。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 支持的文件后缀
SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".markdown", ".docx"}


# --------------------------------------------------------------------------
# 一、加载:把文件读成"整篇文本 + 元数据"
# --------------------------------------------------------------------------
def _load_pdf(path: Path) -> list[Document]:
    """PDF 逐页解析。按页切分是为了让引用能精确到"第几页"。"""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    docs: list[Document] = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue  # 扫描件没有文本层,直接跳过(需要 OCR 才能处理)
        docs.append(
            Document(
                page_content=text,
                metadata={"source": path.name, "page": page_no},
            )
        )
    return docs


def _load_docx(path: Path) -> list[Document]:
    """Word 文档按段落读取,拼成一篇文本。"""
    from docx import Document as DocxReader

    doc = DocxReader(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    text = "\n".join(paragraphs)
    if not text.strip():
        return []
    return [Document(page_content=text, metadata={"source": path.name, "page": 0})]


def _load_text(path: Path) -> list[Document]:
    """纯文本 / Markdown。优先 utf-8,失败再试 gbk(中文 Windows 常见)。"""
    for encoding in ("utf-8", "gbk"):
        try:
            text = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"无法识别文件编码: {path.name}")

    if not text.strip():
        return []
    # 记下格式:Markdown 可以按标题结构切分,纯文本只能按字符数切
    fmt = "markdown" if path.suffix.lower() in {".md", ".markdown"} else "text"
    return [
        Document(
            page_content=text,
            metadata={"source": path.name, "page": 0, "format": fmt},
        )
    ]


def load_file(path: str | Path) -> list[Document]:
    """根据后缀选择解析器,返回若干 Document(每页/每段一个)。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"不支持的文件类型: {suffix}")

    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    return _load_text(path)


# --------------------------------------------------------------------------
# 二、切分:长文本 -> 语义完整的小块
# --------------------------------------------------------------------------
# 关键设计:中文没有空格分词,不能照搬英文的 "\n\n\n" 递归规则。
# 这里按"语义边界从强到弱"排序:段落 -> 换行 -> 句号/问号/分号 -> 逗号 -> 字
# RecursiveCharacterTextSplitter 会优先在靠前的分隔符处断开,
# 保证切出来的块尽量是完整的句子/段落,而不是从中间截断。
CHINESE_SEPARATORS = [
    "\n\n",
    "\n",
    "。",
    "!",
    "?",
    "；",
    ";",
    ". ",
    ",",
    " ",
    "",
]


def _clean(text: str) -> str:
    """压缩多余空白,去掉 PDF 解析常见的孤立换行。"""
    text = text.replace("\u3000", " ")          # 全角空格
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Markdown 标题层级。按标题切分是为了让每个块"主题单一"。
# 反例:纯按 500 字符硬切,会把 "4.2 备份 / 4.3 插件 / 4.4 协作" 三节压进同一块,
# 块的主语变成第一个小标题,重排模型读到"数据备份"就判定与"权限"无关,直接排到后面。
MARKDOWN_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def _split_markdown(
    text: str,
    chunk_size: int,
    fallback_splitter: RecursiveCharacterTextSplitter,
) -> list[Document]:
    """先按标题切开,过长的节再用字符切分兜底。

    两级切分是必要的:标题保证主题边界,字符切分保证长度可控。
    只用标题切,遇到没有小标题的长章节会切出超大块;只用字符切,主题会混杂。
    """
    from langchain_text_splitters import MarkdownHeaderTextSplitter

    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=MARKDOWN_HEADERS,
        strip_headers=False,        # 标题保留在正文里,让块自带上下文
    )
    sections = md_splitter.split_text(text)
    if not sections:                # 整篇没有标题,退回纯字符切分
        return [Document(page_content=p) for p in fallback_splitter.split_text(text)]

    pieces: list[Document] = []
    for sec in sections:
        if len(sec.page_content) <= chunk_size:
            pieces.append(sec)
        else:
            pieces.extend(fallback_splitter.split_documents([sec]))
    return pieces


def split_documents(
    docs: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Document]:
    """把加载好的文档切成块,并给每块补上稳定的 chunk_id。

    chunk_id 用 "文件名-页码-块内序号" 组成,作用是:
    1. 混合检索融合结果时,能唯一标识同一个块(向量库和 BM25 各返回一份)
    2. 重复建库时可以据此去重
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=CHINESE_SEPARATORS,
        length_function=len,          # 按字符数计,对中文更直观
        keep_separator=True,          # 保留句号等,避免句子粘在一起
    )

    chunks: list[Document] = []
    for doc in docs:
        cleaned = _clean(doc.page_content)
        if not cleaned:
            continue

        # Markdown 走"标题优先"切分,其他格式只能按字符切
        if doc.metadata.get("format") == "markdown":
            pieces = _split_markdown(cleaned, chunk_size, splitter)
        else:
            pieces = [Document(page_content=p) for p in splitter.split_text(cleaned)]

        for i, piece in enumerate(pieces):
            text = piece.page_content.strip()
            if len(text) < 10:        # 丢掉过短的碎片,它们几乎不含信息
                continue
            meta = dict(doc.metadata)
            meta.pop("format", None)  # 内部标记不必写进索引
            # 章节标题留在元数据里,前端展示引用时能看出这段讲的是哪一节
            for key in ("h1", "h2", "h3"):
                if piece.metadata.get(key):
                    meta[key] = piece.metadata[key]
            meta["chunk_index"] = i
            meta["chunk_id"] = _make_chunk_id(meta, text)
            chunks.append(Document(page_content=text, metadata=meta))
    return chunks


def _make_chunk_id(meta: dict, text: str) -> str:
    """生成稳定 ID。用内容哈希,同一块重复建库得到同一个 ID,天然幂等。"""
    raw = f"{meta.get('source', '')}|{meta.get('page', 0)}|{text}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]


def load_and_split(paths: list[str | Path], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """串起"加载 + 切分"两步,失败的文件只警告不中断。"""
    all_docs: list[Document] = []
    for p in paths:
        try:
            all_docs.extend(load_file(p))
        except Exception as exc:  # noqa: BLE001 - 单个文件失败不应影响整批
            print(f"[warn] 跳过 {Path(p).name}: {exc}")
    return split_documents(all_docs, chunk_size, chunk_overlap)
