"""生成端评测:幻觉、引用、拒答。

检索评测(scripts/evaluate.py)只看"有没有找到正确文档",完全没评价
DeepSeek 写出来的答案好不好。这个脚本补那一块,三个指标:

1. 引用命中率   答案里至少有一个 [n] 指向了正确文档的题数占比
                 —— 纯字符串解析,零成本,最客观
2. 引用精确率   指向正确文档的引用数 / 有效引用总数
                 —— 防止"每句都标 [1][2][3]"来蒙混
3. 忠实度       答案里每条陈述能否由检索到的上下文直接推出
                 —— 用 LLM 当裁判,是幻觉率的反向指标
4. 拒答准确率   问库里没有答案的问题,是否承认"资料不足"
                 —— 用 data/eval/unanswerable.jsonl

用法:
    python scripts/eval_generation.py                 # 全部指标
    python scripts/eval_generation.py --limit 5       # 只跑 5 题,先看通不通
    python scripts/eval_generation.py --no-faith      # 跳过忠实度(省一半调用)

关于裁判模型的诚实说明:
忠实度这一步是让 DeepSeek 评 DeepSeek 自己写的答案,同族自评通常偏高
5~12 分。所以这个分数应当当作上限看,真实值更低。要严格评测,得换一个
不同厂商的裁判模型 —— 这是这个方案最大的局限，对外说明时要讲清楚。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import DATA_DIR  # noqa: E402
from rag.generator import build_context  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

QUESTIONS_FILE = DATA_DIR / "eval" / "questions.jsonl"
UNANSWERABLE_FILE = DATA_DIR / "eval" / "unanswerable.jsonl"

CITATION_RE = re.compile(r"\[(\d+)\]")

# 拒答的标志词。宁可宽一点:模型换个说法说"我不知道",也算它答对了。
ABSTAIN_MARKERS = (
    "无法回答",
    "无法确定",
    "无法根据",
    "资料中未",
    "资料中没",
    "未提及",
    "没有提到",
    "没有相关",
    "不足以",
    "缺少",
    "不具备",
    "没有涉及",
)

FAITH_PROMPT = """你是严格的评审员。给你一段【参考资料】和一段【答案】。

请完成两件事:
1. 把【答案】拆成若干条独立的事实性陈述(一条陈述只讲一件事)。
2. 逐条判断:这条陈述能否仅从【参考资料】中直接推出?

判定规则:
- 只能依据【参考资料】,不能使用你自己的常识或外部知识
- 资料里有明确依据的,判 supported 为 true
- 资料里没有、或者需要推测才能得出的,判 supported 为 false
- 如果答案本身是拒答(说资料不足),没有任何事实陈述,就输出空数组 []

只输出 JSON 数组,不要任何解释、不要 markdown 代码块:
[{"claim": "陈述原文", "supported": true}]

【参考资料】
<<CONTEXT>>

【答案】
<<ANSWER>>
"""


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("//"):
            items.append(json.loads(line))
    return items


def extract_citations(answer: str) -> list[int]:
    """取出答案里所有的 [n] 编号,去重排序。"""
    return sorted({int(n) for n in CITATION_RE.findall(answer)})


def is_abstention(answer: str) -> bool:
    return any(marker in answer for marker in ABSTAIN_MARKERS)


def parse_claim_json(text: str) -> list[dict]:
    """从模型输出里抠出 JSON 数组。

    模型经常加 ```json 包裹,或前后带说明文字,所以不能直接 json.loads,
    要先定位第一个 [ 和最后一个 ]。
    """
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [d for d in data if isinstance(d, dict) and "claim" in d]


def score_faithfulness(judge, answer: str, context: str) -> tuple[float | None, int, int]:
    """返回 (忠实度, 有支持的陈述数, 总陈述数)。拒答类答案返回 (None, 0, 0)。

    这里用 replace 而不是 str.format —— 因为 prompt 里的 JSON 示例含有 {},
    format 会把它们当成占位符,直接报 KeyError: '"claim"'。这是个经典坑。
    """
    prompt = FAITH_PROMPT.replace("<<CONTEXT>>", context).replace("<<ANSWER>>", answer)
    raw = judge.invoke(prompt).content
    claims = parse_claim_json(raw if isinstance(raw, str) else str(raw))
    if not claims:
        return None, 0, 0
    supported = sum(1 for c in claims if c.get("supported") is True)
    return supported / len(claims), supported, len(claims)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成端评测:引用 / 忠实度 / 拒答")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题")
    parser.add_argument("--no-faith", action="store_true", help="跳过忠实度(省一半调用)")
    args = parser.parse_args()

    pipeline = RAGPipeline()
    if not pipeline.ready:
        print("索引为空,先运行 python scripts/build_index.py")
        return
    if not pipeline.settings.can_generate:
        print("没有可用的生成模型,无法评测生成端。请在 .env 配置 DEEPSEEK_API_KEY")
        return

    questions = load_jsonl(QUESTIONS_FILE)
    if args.limit:
        questions = questions[: args.limit]

    print(f"生成模型 {pipeline.settings.llm_model} | 可回答题 {len(questions)} 条")
    print("提示:忠实度用同一个模型自评,分数偏高,只能当上限看\n")

    # 裁判实例只建一次,避免每题都重新初始化
    judge = None if args.no_faith else pipeline.generator._llm(streaming=False)

    print("=" * 64)
    print("一、可回答的问题")
    print("=" * 64)

    n = len(questions)
    cite_hit = 0        # 至少引用对一次的题数
    cite_total = 0      # 有效引用编号总数
    cite_correct = 0    # 指向正确文档的引用数
    no_citation = 0     # 一个引用都没标的答案
    faith_scores: list[float] = []
    no_claim = 0        # 拆不出陈述的答案

    for i, item in enumerate(questions, start=1):
        gold = item["gold_source"]
        hits = pipeline.retrieve(item["question"])
        answer = pipeline.generator.invoke(item["question"], hits)

        # --- 引用检查 ---
        nums = extract_citations(answer)
        valid = [x for x in nums if 1 <= x <= len(hits)]
        wrong = [x for x in nums if x > len(hits)]
        correct = [x for x in valid if hits[x - 1].source == gold]

        if not nums:
            no_citation += 1
        cite_total += len(valid)
        cite_correct += len(correct)
        if correct:
            cite_hit += 1

        line = f"[{i}/{n}] 引用 {nums if nums else '无'}"
        if wrong:
            line += f" (越界 {wrong})"
        line += f" | 命中 {'是' if correct else '否'}"

        # --- 忠实度 ---
        if judge is not None:
            context = build_context(hits, pipeline.settings.max_context_chars)
            score, sup, tot = score_faithfulness(judge, answer, context)
            if score is None:
                no_claim += 1
                line += " | 忠实度 —"
            else:
                faith_scores.append(score)
                line += f" | 忠实度 {score:.2f} ({sup}/{tot})"

        print(line)

    # --- 二、拒答题 ---
    unanswerable = load_jsonl(UNANSWERABLE_FILE)
    abstained = 0
    if unanswerable:
        print()
        print("=" * 64)
        print("二、知识库里没有答案的问题")
        print("=" * 64)
        for i, item in enumerate(unanswerable, start=1):
            hits = pipeline.retrieve(item["question"])
            answer = pipeline.generator.invoke(item["question"], hits)
            ok = is_abstention(answer)
            abstained += ok
            print(f"[{i}/{len(unanswerable)}] {'正确拒答' if ok else '硬答了  '}  {item['question']}")
            if not ok:
                print(f"          答: {answer[:70].replace(chr(10), ' ')}...")

    # --- 汇总 ---
    print()
    print("=" * 64)
    print("结果")
    print("=" * 64)
    print(f"  引用命中率   {cite_hit}/{n} = {cite_hit / n:.3f}    (至少一个引用指向正确文档)")
    if cite_total:
        print(f"  引用精确率   {cite_correct}/{cite_total} = {cite_correct / cite_total:.3f}    (引用里有多少是对的)")
    print(f"  无引用答案   {no_citation}/{n}")
    if faith_scores:
        avg = sum(faith_scores) / len(faith_scores)
        low = sum(1 for s in faith_scores if s < 0.8)
        print(f"  忠实度均值   {avg:.3f}    (基于 {len(faith_scores)} 条,其中 {low} 条低于 0.8)")
        if no_claim:
            print(f"  拆不出陈述   {no_claim} 条(通常是拒答)")
    else:
        print("  忠实度       未测")
    if unanswerable:
        print(f"  拒答准确率   {abstained}/{len(unanswerable)} = {abstained / len(unanswerable):.3f}")


if __name__ == "__main__":
    main()
