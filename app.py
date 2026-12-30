"""Streamlit 前端。

页面分两块:
1. 对话页 —— 面向普通使用者,提问 -> 回答 -> 可展开的引用来源
2. 检索调试页 —— 面向开发和演示,能直观对比四种检索策略的召回差异

后者是刻意加的:被问"你怎么证明混合检索比纯向量好"时,
直接切到这个页面点一下,比口头解释有说服力得多。
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from rag import RAGPipeline
from rag.config import DOCS_DIR, UPLOAD_DIR, get_settings
from rag.ingest import SUPPORTED_SUFFIXES

st.set_page_config(page_title="文档智能问答 · RAG", page_icon="📚", layout="wide")

# 侧边栏宽度和正文字号微调,让引用卡片更紧凑
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    [data-testid="stSidebar"] .block-container {padding-top: 1.5rem;}
    .src-card {
        border-left: 3px solid #4C78A8;
        background: #F7F9FC;
        padding: 10px 14px;
        border-radius: 4px;
        margin-bottom: 10px;
        font-size: 0.88rem;
        line-height: 1.6;
    }
    .src-meta {color: #6B7280; font-size: 0.78rem; margin-bottom: 4px;}
    .stage-tag {
        display:inline-block; padding:1px 8px; border-radius:10px;
        font-size:0.72rem; background:#E8F0FE; color:#1F4E79; margin-right:6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# 资源初始化:整个会话只建一次 pipeline,避免每次交互都重载索引
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


def refresh_pipeline() -> None:
    """建库后索引变了,必须清缓存重建,否则还在查旧数据。"""
    get_pipeline.clear()


def to_records(hits) -> list[dict]:
    """把 Hit 转成可放进 session_state 的纯 dict(存对象在热重载时容易出问题)。"""
    return [
        {
            "cite": h.cite(),
            "text": h.text,
            "score": round(float(h.score), 4),
            "stage": h.stage,
            "vector_rank": h.vector_rank,
            "bm25_rank": h.bm25_rank,
            "matched_terms": h.matched_terms,
        }
        for h in hits
    ]


def render_sources(records: list[dict], expanded: bool = False) -> None:
    if not records:
        return
    with st.expander(f"📎 引用来源 · {len(records)} 条", expanded=expanded):
        for i, rec in enumerate(records, start=1):
            tags = f'<span class="stage-tag">{rec["stage"]}</span>'
            terms = " ".join(rec["matched_terms"][:8])
            terms_html = f" · 命中词:{terms}" if terms else ""
            st.markdown(
                f'<div class="src-card">'
                f'<div class="src-meta">{tags}[{i}] {rec["cite"]} · 相关度 {rec["score"]}{terms_html}</div>'
                f'{rec["text"]}'
                f"</div>",
                unsafe_allow_html=True,
            )


# 没有百炼 Key 就没有向量检索,而且没有降级方案。
# 与其让 RAGPipeline() 抛一个栈信息给用户看,不如在这里说清楚怎么修。
if not get_settings().can_embed:
    st.error(
        "**缺少 `DASHSCOPE_API_KEY`,无法启动。**\n\n"
        "向量化依赖百炼的 `text-embedding-v3`,没有本地降级方案 —— "
        "换成哈希向量能跑,但检索结果没有语义,等于假系统。\n\n"
        "在项目根目录的 `.env` 里填上 Key 后重启:\n\n"
        "```\nDASHSCOPE_API_KEY=sk-xxxxxx\n```\n\n"
        "申请地址:<https://bailian.console.aliyun.com/> (API-KEY 管理)",
        icon="🔑",
    )
    st.stop()

pipeline = get_pipeline()
settings = pipeline.settings

# --------------------------------------------------------------------------
# 侧边栏:知识库管理
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("📚 知识库")

    # 生成和嵌入可能来自不同厂商,分开显示,缺哪个一眼能看出来
    if settings.can_generate:
        st.success(f"生成:{settings.llm_provider} · {settings.llm_model}", icon="✅")
    else:
        key_name = (
            "DEEPSEEK_API_KEY"
            if settings.llm_provider == "deepseek"
            else "DASHSCOPE_API_KEY"
        )
        st.warning(f"未配置 `{key_name}`,无法生成回答(检索仍可用)。", icon="⚠️")

    # 到这里 Key 一定是有的(上面 can_embed 已经拦过),直接显示模型名
    st.caption(f"嵌入:{settings.embedding_model} · 重排:{settings.rerank_model}")

    st.divider()
    st.subheader("1. 添加文档")
    uploaded = st.file_uploader(
        "支持 PDF / Markdown / TXT / Word",
        type=[s.lstrip(".") for s in SUPPORTED_SUFFIXES],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    docs_on_disk = sorted(
        p for p in DOCS_DIR.glob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    st.caption(f"`data/docs` 下已有 {len(docs_on_disk)} 个文档")

    st.subheader("2. 建立索引")
    col_a, col_b = st.columns([1, 1])
    with col_a:
        build_clicked = st.button("重建索引", type="primary", use_container_width=True)
    with col_b:
        append_clicked = st.button("增量追加", use_container_width=True)

    if build_clicked or append_clicked:
        paths: list[Path] = list(docs_on_disk)
        for f in uploaded or []:
            dest = UPLOAD_DIR / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(f.getbuffer())
            paths.append(dest)

        if not paths:
            st.error("请先上传文档,或在 data/docs 放入文件。")
        else:
            with st.spinner("正在解析、切分、向量化…"):
                try:
                    stats = pipeline.build_index(paths, reset=build_clicked)
                    refresh_pipeline()
                    st.success(f"索引完成:{stats}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"建库失败:{exc}")

    if pipeline.ready:
        stats = pipeline.stats()
        st.caption(f"当前索引:{stats}")

    st.divider()
    st.subheader("3. 检索设置")
    top_n = st.slider("送入模型的片段数", 1, 10, settings.rerank_top_n)
    use_rerank = st.toggle("启用重排(Rerank)", value=True)
    use_rewrite = st.toggle("多轮查询改写", value=True, help="追问时把问题补全,如「那价格呢」→「XX 的价格」")

    if st.button("🗑 清空知识库", use_container_width=True):
        pipeline.reset_index()
        refresh_pipeline()
        st.session_state.messages = []
        st.success("已清空")

# --------------------------------------------------------------------------
# 主体:两个标签页
# --------------------------------------------------------------------------
st.title("文档智能问答")
st.caption("基于混合检索(HNSW 向量 + BM25)与重排的 RAG 系统 · 答案可溯源")

tab_chat, tab_debug = st.tabs(["💬 对话", "🔍 检索调试"])

# ---------------------------- 对话页 ----------------------------
with tab_chat:
    if pipeline.dim_mismatch:
        st.warning(
            f"索引是用 **{pipeline.meta.get('backend', '未知模型')}** 建立的,"
            f"而当前向量模型是 **{pipeline.backend_name}**,维度对不上,无法查询。\n\n"
            "点左侧的 **重建索引** 即可(会用当前模型重新向量化全部文档)。",
            icon="🔄",
        )
    elif not pipeline.ready:
        st.info(
            "知识库还是空的。在左侧上传文档后点 **重建索引** 即可开始。\n\n"
            "也可以直接点「重建索引」使用 `data/docs` 里的示例文档。"
        )
    else:
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # 回放历史
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    render_sources(msg.get("hits", []))

        question = st.chat_input("就文档内容提问,例如:这份手册里怎么配置超时时间?")

        if question:
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ]

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("检索中…"):
                    try:
                        search_query, hits = pipeline.ask(
                            question,
                            history=history if use_rewrite else [],
                            top_n=top_n,
                            use_rerank=use_rerank,
                        )
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"检索失败:{exc}")
                        hits, search_query = [], question

                if search_query != question:
                    st.caption(f"已改写检索式:{search_query}")

                # 向量服务不可用时如实告知,避免用户误以为是检索效果差
                if pipeline.retriever.vector_error:
                    st.warning(
                        "向量检索本轮不可用(Embedding 服务异常),已自动降级为纯关键词检索。\n\n"
                        f"原因:{pipeline.retriever.vector_error[:120]}",
                        icon="⚠️",
                    )

                if not hits:
                    answer = "没有在知识库中找到相关内容。可以换个说法,或补充相关文档后再试。"
                    st.markdown(answer)
                elif not settings.can_generate:
                    answer = (
                        "⚠️ 当前未配置可用的生成模型 Key,无法生成回答。\n\n"
                        f"不过检索是通的,下面 {len(hits)} 条片段就是最相关的资料,"
                        "你可以直接查看内容确认检索效果。"
                    )
                    st.markdown(answer)
                else:
                    try:
                        answer = st.write_stream(pipeline.stream_answer(question, hits))
                    except Exception as exc:  # noqa: BLE001
                        answer = f"生成失败:{exc}"
                        st.error(answer)

                render_sources(to_records(hits), expanded=True)

            st.session_state.messages.append({"role": "user", "content": question})
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "hits": to_records(hits),
                }
            )

# ---------------------------- 调试页 ----------------------------
with tab_debug:
    st.markdown("对比四种检索策略,直观看到 **RRF 融合** 和 **重排** 各自带来了什么。")

    if not pipeline.ready:
        st.info("请先建立索引。")
    else:
        query = st.text_input("检索语句", placeholder="例如:如何配置超时时间")
        strategy = st.radio(
            "策略",
            ["纯向量", "纯 BM25", "混合(RRF)", "混合 + 重排"],
            horizontal=True,
        )

        if query:
            with st.spinner("检索中…"):
                if strategy == "纯向量":
                    hits = pipeline.retriever.vector_search(query, 10)
                elif strategy == "纯 BM25":
                    hits = pipeline.retriever.bm25_search(query, 10)
                elif strategy == "混合(RRF)":
                    hits = pipeline.retriever.search(query, top_n=10, use_rerank=False)
                else:
                    hits = pipeline.retriever.search(query, top_n=10, use_rerank=True)

            if not hits:
                st.warning("无召回结果。")
            else:
                import pandas as pd

                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "排名": i,
                                "来源": h.cite(),
                                "分数": round(float(h.score), 4),
                                "阶段": h.stage,
                                "向量名次": h.vector_rank if h.vector_rank >= 0 else "—",
                                "BM25名次": h.bm25_rank if h.bm25_rank >= 0 else "—",
                                "内容摘要": h.text[:80].replace("\n", " "),
                            }
                            for i, h in enumerate(hits, start=1)
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                both = sum(1 for h in hits if h.vector_rank >= 0 and h.bm25_rank >= 0)
                st.caption(f"共 {len(hits)} 条,其中 {both} 条被向量与 BM25 同时召回(通常是最可靠的)。")
