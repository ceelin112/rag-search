"""命令行建库脚本。

用法:
    python scripts/build_index.py                    # 索引 data/docs 下所有文档
    python scripts/build_index.py --append           # 增量追加(不删旧数据)
    python scripts/build_index.py -d ./my_docs       # 指定目录
    python scripts/build_index.py -f a.pdf -f b.md   # 指定文件

需要 DASHSCOPE_API_KEY:向量化依赖百炼 text-embedding-v3,没有本地降级方案。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 让脚本能 import 到项目根目录下的 rag 包
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import DOCS_DIR, get_settings  # noqa: E402
from rag.ingest import SUPPORTED_SUFFIXES  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402


def collect_files(dirs: list[Path], files: list[Path]) -> list[Path]:
    paths: list[Path] = list(files)
    for d in dirs:
        if not d.exists():
            print(f"[warn] 目录不存在,跳过: {d}")
            continue
        paths.extend(
            sorted(p for p in d.glob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
        )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="为 RAG 知识库建立索引")
    parser.add_argument("-d", "--dir", action="append", default=[], help="文档目录,可重复")
    parser.add_argument("-f", "--file", action="append", default=[], help="单个文件,可重复")
    parser.add_argument("--append", action="store_true", help="增量追加,不重建")
    args = parser.parse_args()

    # 先检查 Key:没有就立刻退出,别等切分完了才发现向量化不了
    if not get_settings().can_embed:
        print("错误:缺少 DASHSCOPE_API_KEY,无法向量化。")
        print("      请在项目根目录的 .env 里填写,然后重新运行:")
        print("          DASHSCOPE_API_KEY=sk-xxxxxx")
        print("      申请地址:https://bailian.console.aliyun.com/  (API-KEY 管理)")
        sys.exit(1)

    dirs = [Path(d) for d in args.dir] or [DOCS_DIR]
    files = [Path(f) for f in args.file]
    paths = collect_files(dirs, files)

    if not paths:
        print("没有找到可索引的文档。请把 PDF/MD/TXT/DOCX 放进 data/docs。")
        return

    print(f"待处理 {len(paths)} 个文件:")
    for p in paths:
        print(f"  - {p.name}")

    pipeline = RAGPipeline()

    print("\n开始建库…")
    stats = pipeline.build_index(paths, reset=not args.append)
    print(f"\n完成:{stats}")
    print(f"索引位置:{pipeline.vector_store.client.get_settings().persist_directory}")


if __name__ == "__main__":
    main()
