"""环境自检:填完 .env 后跑一下,确认 Key 格式和可用性。

    python scripts/check_env.py

只做一件事:告诉你三个能力(生成 / 嵌入 / 重排)现在到底能不能用,
以及如果不能,卡在哪一步。比直接开界面瞎试快得多。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import PROJECT_ROOT, get_settings  # noqa: E402

OK = "  [OK]  "
NO = "  [!!]  "


def check_file() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        print(NO + f"找不到 {env_path}")
        print("       复制 .env.example 为 .env 后填写。")
    else:
        print(OK + f"配置文件存在:{env_path}")


def check_key_format(name: str, value: str, expect_prefix: str = "sk-") -> bool:
    """Key 填错最常见的三种情况:空值、带引号、被截断。"""
    if not value:
        print(NO + f"{name} 为空")
        return False
    if value != value.strip():
        print(NO + f"{name} 首尾有空格,请删掉(否则鉴权会失败)")
        return False
    if value[0] in "\"'" or value[-1] in "\"'":
        print(NO + f"{name} 带了引号,请去掉")
        return False
    if not value.startswith(expect_prefix):
        print(NO + f"{name} 前缀不是 {expect_prefix},可能复制错了")
        return False
    print(OK + f"{name} 已填写(长度 {len(value)})")
    return True


def main() -> None:
    print("\n=== 1. 配置文件 ===")
    check_file()

    settings = get_settings()
    print(f"       生成供应商:{settings.llm_provider}")
    print(f"       生成模型  :{settings.llm_model}")

    print("\n=== 2. Key 格式 ===")
    gen_ok = False
    if settings.llm_provider == "deepseek":
        gen_ok = check_key_format("DEEPSEEK_API_KEY", settings.deepseek_api_key)
    else:
        gen_ok = check_key_format("DASHSCOPE_API_KEY", settings.dashscope_api_key)
    emb_ok = check_key_format("DASHSCOPE_API_KEY", settings.dashscope_api_key)

    if settings.dashscope_api_key and len(settings.dashscope_api_key) != 35:
        print(
            f"       提示:百炼 Key 通常是 35 个字符,你这个是 {len(settings.dashscope_api_key)}。"
        )
        print("             长度差太多的话,确认是否拿到的是别的平台代发的 Key。")

    print("\n=== 3. 真实调用测试 ===")
    if not gen_ok:
        print(NO + "跳过生成测试(Key 未填)")
    else:
        try:
            from rag.generator import Generator
            from langchain_core.messages import HumanMessage

            reply = (
                Generator(settings)
                ._llm(streaming=False)
                .invoke([HumanMessage(content="只回复两个字:可用")])
            )
            print(OK + f"生成可用,模型回复:{reply.content[:20]}")
        except Exception as exc:  # noqa: BLE001
            print(NO + f"生成失败:{type(exc).__name__} {str(exc)[:110]}")

    if not emb_ok:
        print(NO + "跳过嵌入测试(Key 未填)")
    else:
        try:
            from rag.embeddings import build_embedder

            vec = build_embedder(settings.dashscope_api_key, settings.embedding_model).embed_query("测试")
            print(OK + f"嵌入可用,向量维度 {len(vec)}")
        except Exception as exc:  # noqa: BLE001
            print(NO + f"嵌入失败:{type(exc).__name__} {str(exc)[:110]}")
            if "Arrearage" in str(exc):
                print("       原因:账号欠费。去阿里云 费用与成本 -> 充值汇款。")

    print("\n=== 结论 ===")
    if gen_ok and emb_ok:
        print("  两个 Key 都就绪。接下来重建索引,让新的向量模型生效:")
        print("      python scripts/build_index.py")
        print("  然后启动界面:")
        print("      streamlit run app.py")
    elif gen_ok and not emb_ok:
        print("  可以生成,但无法建索引/检索:向量化必须要有百炼 Key,没有降级方案。")
        print("  填上 DASHSCOPE_API_KEY 后运行:python scripts/build_index.py")
    elif emb_ok and not gen_ok:
        print("  能检索,但无法生成回答。请补上生成模型的 Key。")
    else:
        print("  两个 Key 都不可用:没有向量化就建不了索引,程序无法运行。")
        print("  先填 DASHSCOPE_API_KEY(必须),DEEPSEEK_API_KEY 用于生成回答。")
    print()


if __name__ == "__main__":
    main()
