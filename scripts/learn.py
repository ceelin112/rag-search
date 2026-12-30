"""分步教学脚本:把 RAG 的每一步拆开,让你亲眼看到数据是怎么变的。

用法:
    python scripts/learn.py          # 看学习地图
    python scripts/learn.py 1        # 第 1 关:文档 -> 切块
    python scripts/learn.py 2        # 第 2 关:文字 -> 向量
    python scripts/learn.py 3        # 第 3 关:关键词检索 BM25
    python scripts/learn.py 4        # 第 4 关:RRF 融合两路
    python scripts/learn.py 5        # 第 5 关:重排精排
    python scripts/learn.py 6        # 第 6 关:拼 Prompt + 生成

为什么单独写这个脚本?
trace.py 是"一次查询的完整快照",信息密度高但需要你已经懂。
learn.py 是"一次只讲一件事",每关的输出都很少,适合第一遍学。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import DOCS_DIR  # noqa: E402

W = 76  # 输出宽度


# --------------------------------------------------------------------------
# 输出小工具
# --------------------------------------------------------------------------
def title(no: int, text: str) -> None:
    print()
    print("=" * W)
    print(f"  第 {no} 关  {text}")
    print("=" * W)


def sec(text: str) -> None:
    print(f"\n-- {text} " + "-" * max(0, W - len(text) - 4))


def note(text: str) -> None:
    """讲解段落。缩进两格,和真实数据区分开。"""
    for line in text.strip().splitlines():
        print(f"  {line.strip()}")


def short(text: str, n: int = 70) -> str:
    """压成一行,方便表格化展示。"""
    one = " ".join(text.split())
    return one if len(one) <= n else one[:n] + "…"


def load_pipeline():
    from rag.pipeline import RAGPipeline

    p = RAGPipeline()
    if not p.ready:
        print("\n索引还没建好,先运行:python scripts/build_index.py")
        raise SystemExit(1)
    return p


# --------------------------------------------------------------------------
# 第 1 关:文档 -> 切块
# --------------------------------------------------------------------------
def step1(size: int = 500) -> None:
    from rag.ingest import load_and_split

    files = sorted(DOCS_DIR.glob("*.md"))
    target = files[0]
    raw = target.read_text(encoding="utf-8")

    # 先切分,这样标题里能写真实数字(而不是写死一个可能过期的值)
    one_doc = load_and_split([target], size, 80)
    all_chunks = load_and_split(files, size, 80)

    title(1, f"{len(files)} 篇文档是怎么变成 {len(all_chunks)} 个块的")

    sec("原始文件")
    print(f"  文件:{target.name}")
    print(f"  字数:{len(raw)}")
    print(f"  开头几行是 Markdown 源文:")
    for line in raw.splitlines()[:6]:
        print(f"    {line[:88]}")

    sec("切分参数")
    print(f"  chunk_size    = {size}   一个块最多 {size} 字(不是硬上限,按语义边界优先)")
    print("  chunk_overlap = 80    相邻块重叠 80 字,防止关键句被切断")

    sec(f"这一篇({target.name})切出 {len(one_doc)} 个块")
    lengths = sorted(len(c.page_content) for c in one_doc)
    print(f"  长度:最短 {lengths[0]} / 中位 {lengths[len(lengths) // 2]} "
          f"/ 最长 {lengths[-1]} 字")
    print(f"\n  前 4 个块长这样:")
    for c in one_doc[:4]:
        h2 = c.metadata.get("h2", "-")
        h3 = c.metadata.get("h3", "-")
        print(f"\n  [{c.metadata['chunk_index']}] {len(c.page_content)} 字"
              f"   h2={h2}  h3={h3}")
        print(f"      {short(c.page_content, 88)}")

    sec(f"全部 {len(files)} 篇合起来")
    print(f"  共 {len(all_chunks)} 个块")
    print(f"  每篇贡献:" + "、".join(
        f"{f.stem} {len([c for c in all_chunks if c.metadata['source'] == f.name])}"
        for f in files
    ))

    from rag.config import INDEX_DIR
    from rag.store import load_chunks

    indexed = len(load_chunks(INDEX_DIR))
    if size != 500:
        print(f"\n  注意:这只是演示,索引没有变。索引里现在是 {indexed} 块。")
        print(f"  想真的换参数,改 .env 的 CHUNK_SIZE 后跑 python scripts/build_index.py")
    else:
        print(f"  索引里实际存的就是 {indexed} 块")
    print(f"  (块数决定检索难度:块越少,越容易全都召回,反而区分不出高下)")

    sec("为什么要切")
    all_lengths = sorted(len(c.page_content) for c in all_chunks)
    median = all_lengths[len(all_lengths) // 2]
    note(f"""
模型一次能读的字数有限,而且塞太多无关内容会稀释重点。
所以要把长文档切成"一块讲一件事"的小段,检索时只捞最相关的几块。

为什么块的中位数只有 {median} 字,远小于 {size}?
因为切分是"标题优先"的:先按 ### 小标题断开,每节通常只有一两百字,
根本不触发 {size} 字的硬切。只有超长的节才会再按句子切。

这就是切分的取舍:
  只按字数切  -> 会把多个主题压进一块,主题混杂(这个项目踩过这个坑)
  只按标题切  -> 遇到没有小标题的长章节,会切出超大块
  两级切分    -> 先保证主题单一,再保证长度可控  <- 本项目做法
""".strip())


# --------------------------------------------------------------------------
# 第 2 关:文字 -> 向量
# --------------------------------------------------------------------------
def step2() -> None:
    import math

    p = load_pipeline()
    emb = p.embedder

    title(2, "一句话是怎么变成一个 1024 维坐标的")

    sec("向量模型")
    print(f"  后端:{p.backend_name}")
    print(f"  维度:{emb.dim}   也就是说,每句话被表示成 {emb.dim} 个小数")

    query = "附件最大能传多大?"
    vec = emb.embed_query(query)
    norm = math.sqrt(sum(v * v for v in vec))

    sec(f"把这句话变成向量:{query}")
    print(f"  向量长度:{len(vec)}")
    print(f"  前 8 维:  {[round(v, 4) for v in vec[:8]]}")
    print(f"  第 500~504 维:{[round(v, 4) for v in vec[500:505]]}")
    print(f"  向量模长:{norm:.4f}")

    sec("向量之间怎么比相似")

    def cos(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb or 1.0)

    samples = [
        ("单个附件最大支持 50MB,超过需要分片上传。", "答案原文(字面几乎不重合)"),
        ("上传大文件时会先申请上传地址,再分片传。", "同一主题的另一段"),
        ("退款需在购买后 7 天内提交申请。", "完全无关的内容"),
    ]
    qv = emb.embed_query(query)
    print(f"\n  查询:{query}\n")
    for text, tag in samples:
        score = cos(qv, emb.embed_query(text))
        bar = "#" * int(max(0, score) * 40)
        print(f"  相似度 {score:+.4f}  {bar}")
        print(f"           {short(text, 46)}   ({tag})")

    sec("这个数字意味着什么")
    note("""
向量就是"意思的坐标"。语义相近的句子,坐标也靠得近。

注意第一句根本没说"多大",它只是陈述了上限,
但相似度依然最高 —— 模型认出来它们在说同一件事。
再看第三句,明明是"退款"这个完全不同的话题,却也有 0.43。
这说明相似度不是绝对值,只能横向比较:0.43 看着不低,但比 0.84 差了一大截,
排序靠的就是这个相对差距。

余弦相似度的算法:两个向量的点积,除以各自长度。
取值范围 -1~1,越接近 1 越像。之所以要除长度,
是为了让"长句子"和"短句子"可比 —— 否则长文本天然点积更大。
""".strip())


# --------------------------------------------------------------------------
# 第 3 关:BM25 关键词检索
# --------------------------------------------------------------------------
def step3() -> None:
    p = load_pipeline()
    bm = p.bm25_index
    query = "错误码 429 应该怎么处理?"

    title(3, "不靠向量,只靠词频也能检索(BM25)")

    sec(f"查询:{query}")

    from rag.bm25 import tokenize

    tokens = tokenize(query)
    print(f"  分词结果({len(tokens)} 个):{tokens}")

    print(f"\n  每个词的 IDF(稀有度权重,越大越稀有、越关键):")
    for t in sorted(set(tokens), key=lambda x: -bm.idf(x)):
        print(f"    {t:<10} IDF={bm.idf(t):.3f}")

    sec("检索结果 top 5")
    for rank, (idx, score) in enumerate(bm.search(query, 5), 1):
        chunk = bm.chunks[idx]
        terms = bm.matched_terms(query, idx)
        print(f"\n  {rank}. 得分 {score:.3f}   {chunk.metadata.get('source')}")
        print(f"     命中词:{terms}")
        print(f"     {short(chunk.page_content, 78)}")

    sec("BM25 在算什么")
    note("""
BM25 的本质是"加权的词频统计",三个因素相乘:

  1. 这个词在本块出现几次        (TF,出现越多越相关)
  2. 这个词在全库有多稀有        (IDF,越稀有越有区分度)
  3. 块有多长                    (长块要打折,否则长文天然占便宜)

看第 1 名:它同时命中了 5 个词,得分 12.674,是第 2 名(4.000)的 3 倍多。
BM25 的分数是"逐个词累加"的 —— 命中越多、词越稀有,累得越高。
所以一块里如果整段都在讲错误码,分数会拉开一个量级。

再看 "错误" / "误码" / "错误码" 三个词的 IDF 一模一样(3.655)。
这不是 bug:jieba 的搜索模式会把一个长词额外切出子词,
三个粒度都参与打分,等于给"错误码"这个主题加了三次权重。
好处是用户只输入"误码"也能命中;代价是同一个主题被重复计分。
检索场景宁可重复计分,也不要漏召回 —— 这个取舍是有意的。

最后说个更真实的事:上面这份输出,是我改过之后的样子。
第一次跑的时候,"应该"这个词没被过滤,IDF 高达 3.144,
导致第 5 名是一条完全不相关的块,它命中的词只有 "应该" 一个。
补进停用词表后,那条噪声就消失了。
停用词表就是这么一条条补出来的,没有一次写对的版本。
""".strip())


# --------------------------------------------------------------------------
# 第 4 关:RRF 融合
# --------------------------------------------------------------------------
def step4() -> None:
    p = load_pipeline()
    r = p.retriever
    query = "错误码 429 应该怎么处理?"

    title(4, "两路召回怎么合并成一路(RRF)")

    sec(f"查询:{query}")

    vec = r.vector_search(query, 5)
    bm = r.bm25_search(query, 5)

    print(f"\n  向量路 top 5(按语义相似度):")
    for i, h in enumerate(vec, 1):
        print(f"    {i}. {h.score:.4f}  {h.source}   {short(h.text, 40)}")

    print(f"\n  BM25 路 top 5(按关键词得分):")
    for i, h in enumerate(bm, 1):
        print(f"    {i}. {h.score:.3f}  {h.source}   {short(h.text, 40)}")

    sec("现在把它们合起来")
    fused = r._fuse(vec, bm)
    k = p.settings.rrf_k
    print(f"  RRF 公式:score = Σ 1 / (k + 名次)   本项目的 k = {k}\n")
    print(f"  {'名次':<5}{'向量':<7}{'BM25':<7}{'融合分':<11}来源")
    for i, h in enumerate(fused[:6], 1):
        vr = "-" if h.vector_rank < 0 else h.vector_rank + 1
        br = "-" if h.bm25_rank < 0 else h.bm25_rank + 1
        print(f"  {i:<5}{str(vr):<7}{str(br):<7}{h.score:<11.5f}{h.source}")

    top = fused[0]
    vr = "-" if top.vector_rank < 0 else top.vector_rank + 1
    br = "-" if top.bm25_rank < 0 else top.bm25_rank + 1
    print(f"\n  手算第 1 名的分数:")
    if isinstance(vr, int) and isinstance(br, int):
        print(f"    向量第 {vr} 名 -> 1/({k}+{vr}) = {1 / (k + vr):.5f}")
        print(f"    BM25 第 {br} 名 -> 1/({k}+{br}) = {1 / (k + br):.5f}")
        print(f"    合计                              {1 / (k + vr) + 1 / (k + br):.5f}")
    else:
        only = vr if isinstance(vr, int) else br
        print(f"    只被一路召回(第 {only} 名)-> 1/({k}+{only}) = {1 / (k + only):.5f}")

    sec("三个关键点")
    note("""
1) 只用名次,不用分数。
   向量分是 0~1 的小数,BM25 分可能是 3 也可能是 200,
   两者相加等于"谁的数字大谁说了算"。RRF 直接抛弃分数,只看排第几,
   所以两路无论量纲差多少都不影响结果 —— 这是它几乎不用调参的原因。

2) 两路都靠前的块会加分。
   1/(60+1) + 1/(60+2) 明显大于 1/(60+1),
   所以"向量说相关、BM25 也说相关"的块会浮到最上面,这类结果最可信。

3) k 的作用是压平头部差距。
   k=60 时,第 1 名和第 2 名的系数是 1/61 和 1/62,几乎一样;
   k=1 时变成 1/2 和 1/3,差了一半 —— 第一名会碾压一切。
   小k = 更信任单路的最优结果,大k = 更看重两路共识。
   跑 RRF_K=1 python scripts/trace.py 就能亲眼看到排序变化。
""".strip())


# --------------------------------------------------------------------------
# 第 5 关:重排
# --------------------------------------------------------------------------
def step5() -> None:
    p = load_pipeline()
    r = p.retriever
    query = "我想让同事只能在我文章底下说两句,但别动我的字,该给他什么身份?"

    title(5, "最后一道精排:让模型直接读(问题, 段落)")

    sec(f"查询:{query}")
    print(f"  重排模型:{p.settings.rerank_model}")

    vec = r.vector_search(query, 15)
    bm = r.bm25_search(query, 15)
    fused = r._fuse(vec, bm)[:10]

    print(f"\n  送进重排的 {len(fused)} 条候选(RRF 顺序):")
    for i, h in enumerate(fused, 1):
        print(f"    {i}. {short(h.text, 72)}")

    sec("重排之后")
    try:
        reranked = r.reranker.rerank(query, fused, len(fused))
    except Exception as exc:  # noqa: BLE001
        print(f"  重排不可用:{exc}")
        return

    if all(h.stage != "reranked" for h in reranked):
        print("  重排没有生效(可能是 Key 不可用),已降级为融合顺序。")
        return

    print(f"  {'新名次':<8}{'旧名次':<8}{'相关性分':<11}内容")
    old = {h.chunk_id: i for i, h in enumerate(fused, 1)}
    for i, h in enumerate(reranked, 1):
        move = ""
        if old[h.chunk_id] > i:
            move = f" ↑{old[h.chunk_id] - i}"
        elif old[h.chunk_id] < i:
            move = f" ↓{i - old[h.chunk_id]}"
        print(f"  {i:<8}{old[h.chunk_id]:<8}{h.score:<11.4f}{short(h.text, 50)}{move}")

    scores = [h.score for h in reranked]
    print(f"\n  分数区间:{min(scores):.4f} ~ {max(scores):.4f}")

    sec("为什么要多这一步")
    note("""
前面两步(向量 + BM25)都是"双塔":问题和段落各自编码成向量,再算距离。
好处是段落可以提前算好向量、建索引,快;
坏处是两者从头到尾没见过面,模型不知道"这个词在这句话里是什么角色"。

重排是"交叉编码器":把问题和段落拼成一句,整段喂给模型,
让它逐词判断相关性。精度高得多,但每一对都要现算,慢。
所以只能对少量候选做 —— 这就是"粗排召回 15 条,精排留 5 条"的由来。

看这一关的结果:第 1 名没变,RRF 本来就把正确答案排对了。
但重排做了另一件事 —— 把明显无关的候选压下去:
  "文本切分"   第 2 -> 第 8
  "回退方案"   第 4 -> 第 9
分数 0.9388 对 0.3573,差 2.6 倍,后面几条直接掉到 0.01 以下。

这带来两个实际用处:
1) 交给大模型的上下文更干净。如果只取前 3 条,
   拿到的是真正相关的三段,而不是"第 2 名那条其实无关的噪声"。
   上下文里的噪声是幻觉的主要来源之一。
2) 分数可以当置信度用。0.93 说明这条基本确定;
   如果前 5 条全是 0.05 这种,说明知识库里可能根本没答案,
   这时更该让模型说"不知道",而不是硬编一个。
""".strip())


# --------------------------------------------------------------------------
# 第 6 关:Prompt 与生成
# --------------------------------------------------------------------------
def step6(query: str | None = None) -> None:
    from rag.generator import SYSTEM_PROMPT, build_context

    p = load_pipeline()
    query = query or "错误码 429 应该怎么处理?"

    title(6, "模型到底看到了什么:Prompt 拆解")

    hits = p.retrieve(query, top_n=3, use_rerank=True)

    sec("检索到的 3 段(这就是模型的全部信息来源)")
    for i, h in enumerate(hits, 1):
        print(f"  [{i}] {h.cite()}  score={h.score:.4f}")
        print(f"      {short(h.text, 76)}")

    context = build_context(hits, p.settings.max_context_chars)

    sec("拼接后的上下文(会原样塞进 Prompt)")
    for line in context.splitlines()[:14]:
        print(f"  | {line[:96]}")
    print(f"  | …(共 {len(context)} 字)")

    sec("System Prompt(决定模型的行为边界)")
    for line in SYSTEM_PROMPT.splitlines():
        if line.strip():
            print(f"  {line}")

    sec("实际发给模型的两条消息")
    msgs = p.generator.prompt.format_messages(context=context, question=query)
    for m in msgs:
        print(f"  [{m.type}] {len(m.content)} 字")
        print(f"        {short(m.content, 88)}")

    sec("生成结果")
    if not p.settings.can_generate:
        print("  未配置生成模型 Key,跳过。检索部分是真实的,可以先看上面。")
        return

    print("  ", end="", flush=True)
    buf: list[str] = []
    try:
        for piece in p.stream_answer(query, hits):
            buf.append(piece)
            print(piece, end="", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"\n  生成失败:{exc}")
        return
    print(f"\n\n  共 {len(''.join(buf))} 字,流式分 {len(buf)} 次送达")

    sec("注意回答里的 [1] [2]")
    note("""
那不是装饰,是整个 RAG 的信任基础:
模型每说一句,都要标明这话来自第几段资料。
用户点开就能核对原文,模型也就没法随口编 —— 因为编的那句没有编号。

反过来,如果资料里根本没有答案,Prompt 第 3 条要求它直接说"无法回答"。
这三条约束(只依据资料 / 标注来源 / 不知道就说不知道)
是 RAG 比"直接问大模型"可信的全部原因。
""".strip())


# --------------------------------------------------------------------------
# 地图
# --------------------------------------------------------------------------
STEPS = {
    1: ("文档 -> 切块", "为什么切、切完长什么样、标题优先切分", step1),
    2: ("文字 -> 向量", "向量是什么、余弦相似度怎么算", step2),
    3: ("关键词检索", "BM25 怎么靠词频打分、IDF 是什么", step3),
    4: ("两路融合", "RRF 只用名次不用分数,为什么", step4),
    5: ("重排精排", "双塔 vs 交叉编码器,精排好在哪", step5),
    6: ("Prompt 与生成", "模型看到什么、引用编号为什么重要", step6),
}


def show_map() -> None:
    print("=" * W)
    print("  RAG 项目学习地图")
    print("=" * W)
    print("""
  一条数据在系统里有两条路:

  建库(离线,只跑一次)          提问(在线,每次提问都跑)
  ─────────────────             ─────────────────
  文档                         问题
   ↓ 1 解析+切分                 ↓ 2 变成向量
  若干小块         ┌──────────→ ↓ 3 BM25 关键词检索
   ↓ 2 变成向量     │              ↓ 4 RRF 融合两路
  存进 Chroma       │              ↓ 5 重排精排
   ↓ 3 建 BM25 索引 ┘              ↓ 6 拼 Prompt + 生成
                                   带引用的回答

  六个关卡对应上面六个环节,建议按顺序走一遍:
""".strip())
    for no, (name, desc, _) in STEPS.items():
        print(f"    第 {no} 关  {name:<14} {desc}")
    print(f"""
  运行方式:
    python scripts/learn.py 1        # 从第 1 关开始
    python scripts/learn.py 2        # 以此类推

  学完六关之后,用这两个工具继续深入:
    python scripts/trace.py -q "你的问题"     # 一次查询的全链路快照
    python scripts/evaluate.py                # 量化四种策略的好坏
""".rstrip())
    print("=" * W)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 分步教学")
    parser.add_argument("step", nargs="?", type=int, help="关卡号 1-6,不填则显示地图")
    parser.add_argument("--question", "-q", help="第 6 关可以换成自己的问题")
    parser.add_argument("--chunk-size", type=int, default=500, help="第 1 关的切分长度,默认 500")
    args = parser.parse_args()

    if args.step is None:
        show_map()
        return
    if args.step not in STEPS:
        print(f"没有第 {args.step} 关,可选 1-6")
        return

    func = STEPS[args.step][2]
    if args.step == 1:
        func(args.chunk_size)
    elif args.step == 6:
        func(args.question)
    else:
        func()
    print("\n" + "=" * W)
    if args.step < 6:
        print(f"  下一关:python scripts/learn.py {args.step + 1}")
    else:
        print("  六关走完了。下一步:python scripts/evaluate.py 看量化对比")
    print("=" * W + "\n")


if __name__ == "__main__":
    main()
