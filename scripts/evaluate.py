"""检索效果评测脚本。

RAG 项目最容易犯的错是"感觉效果还行"就交差。有评测才能说清楚:
- 混合检索到底比纯向量好多少?
- 重排是不是真的有用,还是只是增加了延迟?

评测集格式(data/eval/questions.jsonl,一行一个 JSON):
    {"question": "问题", "gold_source": "答案所在文件名",
     "type": "semantic|keyword|numeric", "note": "备注"}

按题型分组统计是刻意的设计:只有分开看,才能说明
"向量擅长语义、BM25 擅长精确匹配、两者融合才覆盖全面"。

指标:
- Hit@k : 前 k 条里有没有命中正确文档(衡量"能不能找到")
- MRR   : 正确结果排名的倒数均值(衡量"排得够不够靠前")

用法:
    python scripts/evaluate.py
    python scripts/evaluate.py --no-rerank     # 跳过重排(省 API 调用)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import DATA_DIR  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

QUESTIONS_FILE = DATA_DIR / "eval" / "questions.jsonl"

LABELS = {
    "vector": "纯向量检索",
    "bm25": "纯 BM25",
    "hybrid": "混合(RRF)",
    "hybrid_rerank": "混合 + 重排",
}

TYPE_LABELS = {"semantic": "语义题", "keyword": "关键词题", "numeric": "数值题"}


def load_questions(path: Path) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("//"):
                items.append(json.loads(line))
    return items


def retrieve(pipeline: RAGPipeline, question: str, strategy: str, k: int):
    """按策略取回结果。刻意绕过 pipeline.search,方便单独比较每一路。"""
    if strategy == "vector":
        return pipeline.retriever.vector_search(question, k)
    if strategy == "bm25":
        return pipeline.retriever.bm25_search(question, k)
    if strategy == "hybrid":
        return pipeline.retriever.search(question, top_n=k, use_rerank=False)
    return pipeline.retriever.search(question, top_n=k, use_rerank=True)


def evaluate(pipeline: RAGPipeline, questions: list[dict], strategy: str, k: int) -> dict:
    """跑一个策略,同时返回整体指标和分题型指标。"""
    overall_hit = 0
    overall_rr: list[float] = []
    by_type: dict[str, list[float]] = defaultdict(list)
    by_type_hit: dict[str, int] = defaultdict(int)
    by_type_count: dict[str, int] = defaultdict(int)

    for item in questions:
        qtype = item.get("type", "semantic")
        hits = retrieve(pipeline, item["question"], strategy, k)
        ranks = [i for i, h in enumerate(hits, start=1) if h.source == item["gold_source"]]

        rr = 1.0 / ranks[0] if ranks else 0.0
        if ranks:
            overall_hit += 1
            by_type_hit[qtype] += 1
        overall_rr.append(rr)
        by_type[qtype].append(rr)
        by_type_count[qtype] += 1

    n = len(questions)
    return {
        "strategy": strategy,
        f"Hit@{k}": overall_hit / n,
        "MRR": sum(overall_rr) / n,
        "by_type": {
            t: {
                "mrr": sum(v) / len(v),
                "hit": by_type_hit[t] / by_type_count[t],
                "n": by_type_count[t],
            }
            for t, v in by_type.items()
        },
    }


def fmt(value: float) -> str:
    return f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="评测检索策略")
    parser.add_argument("--k", type=int, default=5, help="评估前 k 条")
    parser.add_argument("--no-rerank", action="store_true", help="不做重排对比")
    args = parser.parse_args()

    if not QUESTIONS_FILE.exists():
        print(f"缺少评测集:{QUESTIONS_FILE}")
        return

    pipeline = RAGPipeline()
    if not pipeline.ready:
        print("索引为空,请先运行 python scripts/build_index.py")
        return

    questions = load_questions(QUESTIONS_FILE)
    print(f"评测集 {len(questions)} 条 | 索引 {pipeline.stats()} | 向量模型 {pipeline.backend_name}\n")

    strategies = ["vector", "bm25", "hybrid"]
    if not args.no_rerank:
        strategies.append("hybrid_rerank")

    rows = [evaluate(pipeline, questions, s, args.k) for s in strategies]

    # --- 整体结果 ---
    print(f"{'策略':<14}{'Hit@' + str(args.k):>9}{'MRR':>9}")
    print("-" * 32)
    for row in rows:
        print(f"{LABELS[row['strategy']]:<14}{fmt(row[f'Hit@{args.k}']):>9}{fmt(row['MRR']):>9}")

    # --- 分题型 MRR ---
    types = ["semantic", "keyword", "numeric"]
    types = [t for t in types if any(t in r["by_type"] for r in rows)]
    print(f"\n分题型 MRR(共 {args.k} 条候选)")
    header = f"{'策略':<14}" + "".join(f"{TYPE_LABELS[t]:>10}" for t in types)
    print(header)
    print("-" * len(header))
    for row in rows:
        cells = "".join(
            f"{fmt(row['by_type'][t]['mrr']):>10}" if t in row["by_type"] else f"{'—':>10}"
            for t in types
        )
        print(f"{LABELS[row['strategy']]:<14}{cells}")

    # --- 结论 ---
    base = rows[0]
    best = max(rows, key=lambda r: r["MRR"])
    print(
        f"\n最优策略:{LABELS[best['strategy']]},"
        f"MRR {fmt(best['MRR'])} (纯向量 {fmt(base['MRR'])},"
        f"提升 {best['MRR'] - base['MRR']:+.3f})"
    )
    for t in types:
        vec = rows[0]["by_type"].get(t, {}).get("mrr", 0)
        bm = next((r["by_type"][t]["mrr"] for r in rows if r["strategy"] == "bm25"), 0)
        hy = next((r["by_type"][t]["mrr"] for r in rows if r["strategy"] == "hybrid"), 0)
        winner = "向量" if vec > bm else "BM25"
        print(
            f"  {TYPE_LABELS[t]}:向量 {fmt(vec)} / BM25 {fmt(bm)} / 混合 {fmt(hy)}"
            f"  → 单路最优是{winner},混合{'优于' if hy >= max(vec, bm) else '劣于'}单路最优"
        )


if __name__ == "__main__":
    main()
