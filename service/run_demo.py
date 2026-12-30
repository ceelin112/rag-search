"""service/run_demo.py —— 一条链路的四个演示。

运行：
    .venv\\Scripts\\python.exe -m service.run_demo all
    .venv\\Scripts\\python.exe -m service.run_demo order
    .venv\\Scripts\\python.exe -m service.run_demo ticket
    .venv\\Scripts\\python.exe -m service.run_demo rate
    .venv\\Scripts\\python.exe -m service.run_demo log

每个演示都会打印"它到底省了什么/挡了什么"，这是最有价值的部分。
"""

from __future__ import annotations

import sys
import time

from . import repo, tools
from .agent import scripted_kb_agent, scripted_order_agent, scripted_ticket_agent
from .cache import cache
from .db import pool

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def line(title: str = "") -> None:
    print("\n" + "=" * 72)
    if title:
        print(title)
        print("=" * 72)


def pick_order(user_id: int = 1) -> dict:
    row = pool.query_one(
        "SELECT order_no, status FROM orders WHERE user_id = %s ORDER BY id LIMIT 1",
        (user_id,),
    )
    if row:
        return row
    # 兜底：随便取一条
    return pool.query_one("SELECT order_no, status FROM orders ORDER BY id LIMIT 1")


# ------------------------------------------------------------
# 演示 1：缓存
# ------------------------------------------------------------
def demo_order() -> None:
    line("演示 1 · 查订单：第一次回源，第二次命中缓存")
    order = pick_order()
    print(f"用单号 {order['order_no']}（数据库里的状态是 {order['status']}）\n")

    agent = scripted_order_agent(order["order_no"])

    t0 = time.perf_counter()
    a1 = agent.run(f"我的订单 {order['order_no']} 到哪了？", user_id=1)
    cost1 = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    a2 = agent.run(f"再帮我确认下 {order['order_no']} 的状态", user_id=1)
    cost2 = (time.perf_counter() - t0) * 1000

    print(f"第 1 次：{cost1:6.1f} ms  缓存={a1.calls[0]['cache']}")
    print(f"第 2 次：{cost2:6.1f} ms  缓存={a2.calls[0]['cache']}")
    print(f"\n回答：{a1.text}")

    print("\n【要能讲出来】")
    print("  第 1 次是 miss：Redis 没有 → 查 MySQL → 回填，TTL 60 秒")
    print("  第 2 次是 hit ：只走 Redis，一次 MySQL 都不碰")
    print("  省下的不是那几毫秒，是 MySQL 的连接和 IO —— 并发上来时这是生死线")


# ------------------------------------------------------------
# 演示 2：事务 + 幂等
# ------------------------------------------------------------
def demo_ticket() -> None:
    line("演示 2 · 建工单：事务保证两表一致，幂等挡住重复提交")
    order = pick_order()
    user_id = 1
    before = pool.query_one(
        "SELECT COUNT(*) AS n FROM tickets WHERE user_id = %s", (user_id,)
    )["n"]

    agent = scripted_ticket_agent(
        order["order_no"],
        "订单一直没收到",
        "下单 7 天了物流没更新，要求核实并补偿。",
    )

    a1 = agent.run("帮我转人工，这单一直没到", user_id=user_id)
    print(f"第 1 次调用：{a1.text}")
    for c in a1.calls:
        print(f"   step{c['step']} {c['tool']:<14} ok={c['ok']} code={c['code'] or '-'}")

    # 用户手滑，又点了一次
    a2 = agent.run("帮我转人工，这单一直没到", user_id=user_id)
    print(f"\n第 2 次（重复提交）：{a2.text}")

    after = pool.query_one(
        "SELECT COUNT(*) AS n FROM tickets WHERE user_id = %s", (user_id,)
    )["n"]
    print(f"\n工单数：{before} → {after}（只多了 {after - before} 张）")

    latest = pool.query_one(
        "SELECT id, ticket_no, status, version FROM tickets WHERE user_id = %s ORDER BY id DESC LIMIT 1",
        (user_id,),
    )
    events = repo.list_ticket_events(latest["id"])
    print(f"最新工单：{latest['ticket_no']} 状态={latest['status']} version={latest['version']}")
    print(f"流水 {len(events)} 条（创建时自动写的，和主表在同一个事务里）")

    print("\n【要能讲出来】")
    print("  主表和流水表必须同事务：否则会出现'有工单没记录'或'记录指向不存在的单'")
    print("  幂等靠 Redis SET NX：5 分钟内同一用户+同一问题只建一张")
    print("  创建失败要删掉幂等占位，否则用户 5 分钟内再也提交不了")


# ------------------------------------------------------------
# 演示 3：限流
# ------------------------------------------------------------
def demo_rate() -> None:
    line("演示 3 · 限流：60 秒 20 次，第 21 次被挡")
    user = 999
    cache.r.delete(cache.key("rl", f"agent:u{user}"))
    allowed_n = 0
    blocked_at = None
    for i in range(1, 26):
        ok, count, retry_after = cache.rate_limit(f"agent:u{user}", 20, 60_000)
        if ok:
            allowed_n += 1
        else:
            blocked_at = blocked_at or i
            print(f"  第 {i:2d} 次：拒绝（当前 {count}/20，{retry_after}ms 后可重试）")
            if i > blocked_at + 2:
                break
        if i <= 3:
            print(f"  第 {i:2d} 次：放行（{count}/20）")

    print(f"\n放行 {allowed_n} 次，第 {blocked_at} 次开始拒绝")
    print("\n【要能讲出来】")
    print("  用 ZSET 存每次请求的时间戳，只统计'最近 60 秒'")
    print("  固定窗口（INCR+EXPIRE）在窗口边界会放过 2 倍流量，滑动窗口没有这个问题")
    print("  限流挡在 Agent 入口，比挡在模型调用处便宜 —— 后者已经烧了 token")


# ------------------------------------------------------------
# 演示 4：可观测性
# ------------------------------------------------------------
def demo_log() -> None:
    line("演示 4 · 工具调用日志：Agent 的'黑匣子'")
    rows = pool.query(
        """
        SELECT trace_id, step, tool_name, ok, latency_ms, error_code, created_at
        FROM tool_calls ORDER BY id DESC LIMIT 8
        """
    )
    print(f"{'trace':<18}{'step':<6}{'tool':<18}{'ok':<5}{'ms':<8}code")
    print("-" * 72)
    for r in rows:
        print(f"{r['trace_id']:<18}{r['step']:<6}{r['tool_name']:<18}"
              f"{'✓' if r['ok'] else '✗':<5}{r['latency_ms']:<8}{r['error_code'] or '-'}")

    print("\n按工具聚合（哪个慢、哪个容易挂）：")
    for r in repo.slow_tools():
        print(f"  {r['tool_name']:<18} 调用 {r['calls']:>3} 次  "
              f"平均 {r['avg_ms']:>6} ms  最大 {r['max_ms']:>5} ms  失败 {r['fail_pct']}%")

    print("\n【要能讲出来】")
    print("  trace_id 把一次会话的多个 step 串起来，能完整回放")
    print("  日志写失败不能影响主流程 —— 可观测性不能拖垮业务")
    print("  有了这张表，'Agent 效果差'才能拆成'调错工具'还是'工具慢'")


# ------------------------------------------------------------
# 演示 5：知识库（可能失败，失败也是一种演示）
# ------------------------------------------------------------
def demo_kb() -> None:
    line("演示 5 · 知识库检索：工具失败时模型该说什么")
    question = "发票怎么开，需要提供什么资料？"

    # 先探一次，决定这次演的是"查得到"还是"查不到"。
    # 两种情况都必须能演 —— 只演示成功路径的 demo，等于没做过工程。
    probe = tools.search_kb({"question": question, "top_n": 2}, {})
    if probe.ok:
        first = probe.data[0]
        answer = f"根据《{first['出处']}》：{first['内容'][:80]}……"
    elif probe.error_code == "KB_UNAVAILABLE":
        answer = "这块资料我这边暂时查不到，帮您转人工核实，避免给您错误信息。"
    else:
        answer = "资料里没有关于开票的内容，我帮您转人工确认。"

    agent = scripted_kb_agent(question, answer)
    a = agent.run("发票怎么开？", user_id=2)
    for c in a.calls:
        print(f"  {c['tool']} ok={c['ok']} code={c['code'] or '-'}")
    print(f"回答：{a.text}")
    if a.calls and not a.calls[0]["ok"]:
        print("\n注意：知识库不可用时，返回的是 KB_UNAVAILABLE 而不是'没找到'。")
        print("这两者必须区分：一个是我查不了，一个是我查了没有。")
        print("对应到回答上：'我查不到，转人工' ≠ '文档里没写'。前者是系统问题，后者是事实结论。")


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    table = {
        "order": demo_order,
        "ticket": demo_ticket,
        "rate": demo_rate,
        "log": demo_log,
        "kb": demo_kb,
    }
    if what == "all":
        for fn in (demo_order, demo_ticket, demo_rate, demo_kb, demo_log):
            fn()
    elif what in table:
        table[what]()
    else:
        print(f"未知参数 {what}，可选：all/order/ticket/rate/kb/log")


if __name__ == "__main__":
    main()
