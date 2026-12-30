"""慢动作回放:把一次查询的每个中间环节都打印出来。

这个脚本不是给用户用的,是给"想看懂系统怎么跑"的人用的。
正常运行时,所有这些中间结果都被封装在函数里,你只能看到最终答案;
而调试、排查效果问题时,你需要的正是这些中间态。

用法:
    python scripts/trace.py
    python scripts/trace.py -q "退款政策是什么"
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jieba  # noqa: E402

jieba.setLogLevel(logging.ERROR)  # 关掉分词器的启动日志,别干扰输出

from rag.bm25 import tokenize  # noqa: E402
from rag.generator import build_context  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402


def rule(char: str = "─", width: int = 78) -> None:
    print(char * width)


def section(title: str) -> None:
    print()
    rule("━")
    print(f" {title}")
    rule("━")


def show_hit(index: int, score, source: str, text: str, extra: str = "") -> None:
    """一行显示一条结果:名次、分数、来源、内容摘要。"""
    snippet = text.replace("\n", " ").strip()
    if len(snippet) > 46:
        snippet = snippet[:46] + "…"
    print(f"  {index:>2}. [{score:>7.4f}] {source:<24} {snippet}")
    if extra:
        print(f"      {extra}")


def main() -> None:
    parser = argparse.ArgumentParser(description="追踪一次 RAG 查询的全过程")
    parser.add_argument("-q", "--question", default="附件最大能传多大?", help="要追踪的问题")
    parser.add_argument("-k", "--top-k", type=int, default=5, help="每路召回条数(展示用)")
    args = parser.parse_args()

    pipeline = RAGPipeline()

    if not pipeline.ready:
        if pipeline.dim_mismatch:
            print(
                f"索引是用 {pipeline.meta.get('backend')} 建的,"
                f"当前查询模型是 {pipeline.backend_name},向量空间不兼容。"
            )
            print("请重建索引:python scripts/build_index.py")
        else:
            print("索引为空,请先运行:python scripts/build_index.py")
        return

    question = args.question
    retriever = pipeline.retriever

    print()
    rule("═")
    print(f"  问题:{question}")
    print(f"  索引:{pipeline.stats()}  |  向量模型:{pipeline.backend_name}")
    rule("═")

    # ---------------------------------------------------------------
    section("第 1 步 · 向量检索(懂「意思相近」)")
    # ---------------------------------------------------------------
    print("  做什么:把问题也编码成向量,在向量库里找方向上最接近的块。")
    print("  关键:它不知道字面是否相同,只比较「意思像不像」。")
    print()
    vector_hits = retriever.vector_search(question, args.top_k)
    if retriever.vector_error:
        print(f"  ✗ 向量检索不可用:{retriever.vector_error[:70]}")
        print("    (这种情况下系统不会崩,会自动只用 BM25 —— 这就是降级设计)")
    elif not vector_hits:
        print("  (无结果)")
    else:
        for i, h in enumerate(vector_hits, 1):
            show_hit(i, h.score, h.source, h.text)
        print()
        print(f"  → 得到 {len(vector_hits)} 条候选")

    # ---------------------------------------------------------------
    section("第 2 步 · BM25 关键词检索(懂「字面对得上」)")
    # ---------------------------------------------------------------
    print("  做什么:先分词,再按「词命中 + 词稀有度」打分。")
    tokens = tokenize(question)
    print(f"  分词结果:{tokens}")
    print()
    bm25_hits = retriever.bm25_search(question, args.top_k)
    if not bm25_hits:
        print("  (无结果:问题里的词一个都没在文档中出现)")
    else:
        for i, h in enumerate(bm25_hits, 1):
            terms = "、".join(h.matched_terms[:6])
            show_hit(i, h.score, h.source, h.text, extra=f"命中的词:{terms}")
        print()
        print(f"  → 得到 {len(bm25_hits)} 条候选")

    # ---------------------------------------------------------------
    section("第 3 步 · RRF 融合(把两份名单合成一份)")
    # ---------------------------------------------------------------
    print("  公式:score = 1/(60 + 向量名次) + 1/(60 + BM25名次)")
    print("  注意:名次从 0 开始算,所以第 1 名是 1/(60+0)。")
    print()
    # 用完整召回量(15+15)做融合,才能看出融合的真实效果
    full_vector = retriever.vector_search(question, pipeline.settings.vector_top_k)
    full_bm25 = retriever.bm25_search(question, pipeline.settings.bm25_top_k)
    fused = retriever._fuse(full_vector, full_bm25)

    print(f"  {'':4}{'块':<10}{'向量名次':>10}{'BM25名次':>10}{'RRF分数':>12}   来源")
    for i, h in enumerate(fused[:8], 1):
        vid = f"{h.vector_rank + 1}" if h.vector_rank >= 0 else "—"
        bid = f"{h.bm25_rank + 1}" if h.bm25_rank >= 0 else "—"
        print(
            f"  {i:>2}. {h.chunk_id[:8]:<10}{vid:>10}{bid:>10}{h.score:>12.5f}   {h.source}"
        )
    print()
    both = sum(1 for h in fused if h.vector_rank >= 0 and h.bm25_rank >= 0)
    print(f"  两条路同时命中的块:{both} 个 —— 这类块最可信,往往排在最前面。")
    print("  只在单路出现的块分数会砍半,但不会被丢掉(这是 RRF 的取舍)。")

    # ---------------------------------------------------------------
    section("第 4 步 · 重排(逐条细读,只留最相关的)")
    # ---------------------------------------------------------------
    print("  做什么:把「问题 + 候选块」拼起来送进模型,让它直接判断相关性。")
    print("  代价:每对都要推理一次,所以只能对少量候选做。")
    print()
    final = retriever.search(question, top_n=args.top_k, use_rerank=True)
    if final and final[0].stage == "reranked":
        print(f"  {'':4}{'原融合名次':<14}{'重排后分数':>12}   来源")
        for i, h in enumerate(final, 1):
            origin = next(
                (j for j, f in enumerate(fused, 1) if f.chunk_id == h.chunk_id), "?"
            )
            print(
                f"  {i:>2}. {origin:<14}{h.score:>12.4f}   {h.source}"
            )
        print()
        print("  对比「原融合名次」和当前行号,就能看出重排把谁提上来了、把谁压下去了。")
    else:
        print("  (重排未启用或调用失败,已回退到融合顺序 —— 这也是降级设计)")

    # ---------------------------------------------------------------
    section("第 5 步 · 组装成最终发给大模型的内容")
    # ---------------------------------------------------------------
    if not final:
        print("  没有可用片段,流程在这里终止。")
        return
    context = build_context(final, pipeline.settings.max_context_chars)
    print(f"  共 {len(final)} 条片段,总长度 {len(context)} 字")
    print()
    for line in context.split("\n"):
        print(f"  │ {line[:70]}")
        if len(line) > 70:
            print(f"  │ …")
    print()
    print("  ↑ 这段文本会连同问题一起塞进 Prompt。模型被要求「只依据它回答」。")
    print("    编号 [1][2] 就是答案里引用标记的来源。")

    # ---------------------------------------------------------------
    if not pipeline.settings.can_generate:
        print()
        rule()
        print("  当前没有可用的生成模型 Key,生成这一步跳过。")
        print("  上面的检索结果已经是真实数据,可以先观察排序是否合理。")
        rule()


if __name__ == "__main__":
    main()
