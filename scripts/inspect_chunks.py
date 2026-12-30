"""检查切分结果:一个文件到底被切成了什么样。

调 chunk_size 的时候用它,比反复重建索引快得多。

用法:
    .venv\\Scripts\\python.exe scripts\\inspect_chunks.py
    .venv\\Scripts\\python.exe scripts\\inspect_chunks.py data/docs/星尘笔记_产品使用手册.md
    .venv\\Scripts\\python.exe scripts\\inspect_chunks.py data/docs/xxx.md --size 300 --show 6
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.ingest import load_file, split_documents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default=None, help="要检查的文件,默认 data/docs 第一篇")
    parser.add_argument("--size", type=int, default=500, help="chunk_size,默认 500")
    parser.add_argument("--overlap", type=int, default=80, help="chunk_overlap,默认 80")
    parser.add_argument("--show", type=int, default=0, help="打印前 N 块的完整正文")
    args = parser.parse_args()

    if args.path:
        path = Path(args.path)
    else:
        candidates = sorted(Path("data/docs").glob("*.md"))
        if not candidates:
            print("data/docs 下没有 md 文件")
            return
        path = candidates[0]

    if not path.exists():
        print(f"文件不存在: {path}")
        return

    docs = load_file(path)
    raw_len = sum(len(d.page_content) for d in docs)
    chunks = split_documents(docs, args.size, args.overlap)

    print("=" * 68)
    print(f"文件      {path.name}")
    print(f"解析结果  {len(docs)} 个 Document,共 {raw_len} 字符")
    print(f"切分参数  chunk_size={args.size}  overlap={args.overlap}")
    print(f"切成      {len(chunks)} 块")
    if chunks:
        lengths = [len(c.page_content) for c in chunks]
        print(f"块长度    最短 {min(lengths)} / 平均 {sum(lengths)//len(lengths)} / 最长 {max(lengths)}")
    print("=" * 68)
    print(f"{'#':>3}  {'字数':>4}  {'id':<16}  标题 / 开头")
    print("-" * 68)

    for c in chunks:
        m = c.metadata
        title = " / ".join(x for x in (m.get("h1"), m.get("h2"), m.get("h3")) if x)
        head = c.page_content[:32].replace("\n", " ")
        mark = "!" if len(c.page_content) < 80 else " "
        print(f"{m['chunk_index']:>3}{mark} {len(c.page_content):>4}  {m['chunk_id']:<16}  {title or '(无标题)'}")
        print(f"          {'':16}  {head}...")

    short = [c for c in chunks if len(c.page_content) < 80]
    if short:
        print()
        print(f"注意:有 {len(short)} 块少于 80 字(标了 !)。短块不一定坏 ——")
        print("      如果是精确答案(型号、数字、术语定义),它反而最容易命中;")
        print("      如果只是标题或目录,占索引空间但几乎不会被召回。")

    if args.show:
        for c in chunks[: args.show]:
            print()
            print("=" * 68)
            print(f"第 {c.metadata['chunk_index']} 块全文  ({len(c.page_content)} 字)")
            print("=" * 68)
            print(c.page_content)


if __name__ == "__main__":
    main()
