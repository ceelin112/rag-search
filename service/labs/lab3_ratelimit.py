"""service/labs/lab3_ratelimit.py —— 限流：固定窗口的边界漏洞。

运行：
    .venv\\Scripts\\python.exe -m service.labs.lab3_ratelimit

核心结论：
    固定窗口（INCR + EXPIRE）实现最简单，但在窗口交界处会放过 2 倍流量。
    滑动窗口（ZSET）任何时刻只看"最近 N 秒"，没有这个问题。
"""

from __future__ import annotations

import sys
import time

from ..cache import cache

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WINDOW_MS = 2000        # 2 秒一个窗口，方便肉眼观察
LIMIT = 10


def title(s: str) -> None:
    print("\n" + "=" * 70)
    print(s)
    print("=" * 70)


def fixed_window(identity: str, limit: int, window_ms: int) -> tuple[bool, int]:
    """固定窗口：按时间戳分桶，每个桶一个计数器。

    优点：一次 INCR，O(1)，内存极小。
    缺点：桶的边界是"硬切"的，跨边界能过 2 倍。
    """
    now_ms = int(time.time() * 1000)
    bucket = now_ms // window_ms
    key = cache.key("fw", f"{identity}:{bucket}")
    n = cache.r.incr(key)
    if n == 1:
        cache.r.pexpire(key, window_ms)
    return n <= limit, int(n)


def wait_until_window_tail(reserve_ms: int = 400) -> None:
    """等到当前窗口快结束的位置（留出 reserve_ms 余量）。

    这样才能制造"前半段打满、后半段再打满"的边界场景。
    """
    now_ms = int(time.time() * 1000)
    remain = WINDOW_MS - (now_ms % WINDOW_MS)
    sleep_ms = remain - reserve_ms
    if sleep_ms > 0:
        time.sleep(sleep_ms / 1000)


def exp_fixed_boundary() -> None:
    title("实验 1 · 固定窗口的边界漏洞：2 秒内过了 20 次（限制是 10）")
    identity = "u_fixed_demo"
    # 清掉可能残留的桶
    for k in cache.r.scan_iter(cache.key("fw", f"{identity}:*")):
        cache.r.delete(k)

    wait_until_window_tail()
    print(f"  现在是窗口末尾，先打 {LIMIT} 次：")
    pass_a = 0
    for _ in range(LIMIT):
        ok, n = fixed_window(identity, LIMIT, WINDOW_MS)
        pass_a += ok
    print(f"    放行 {pass_a}/{LIMIT}（本窗口计数已满）")

    time.sleep(0.5)     # 跨过窗口边界
    print(f"  跨过边界，立刻再打 {LIMIT} 次：")
    pass_b = 0
    for _ in range(LIMIT):
        ok, n = fixed_window(identity, LIMIT, WINDOW_MS)
        pass_b += ok
    print(f"    放行 {pass_b}/{LIMIT}（新窗口，计数从 0 开始）")

    print(f"\n  结果：约 1 秒内通过了 {pass_a + pass_b} 次，而限制是 {LIMIT} 次/{WINDOW_MS // 1000} 秒")
    print("  原因：两个窗口各自合规，但合起来是 2 倍。")


def exp_sliding() -> None:
    title("实验 2 · 滑动窗口：同一个边界场景，第二次全被拦")
    identity = "u_slide_demo"
    cache.r.delete(cache.key("rl", identity))

    wait_until_window_tail()
    print(f"  窗口末尾先打 {LIMIT} 次：")
    pass_a = 0
    for _ in range(LIMIT):
        ok, count, _ = cache.rate_limit(identity, LIMIT, WINDOW_MS)
        pass_a += ok
    print(f"    放行 {pass_a}/{LIMIT}（最近 2 秒内有 {LIMIT} 次了）")

    time.sleep(0.5)
    print(f"  跨过边界，立刻再打 {LIMIT} 次：")
    pass_b = 0
    for _ in range(LIMIT):
        ok, count, retry_after = cache.rate_limit(identity, LIMIT, WINDOW_MS)
        pass_b += ok
    print(f"    放行 {pass_b}/{LIMIT}，被拒时建议等待 {retry_after} ms")

    print(f"\n  结果：总共只通过 {pass_a + pass_b} 次，限流生效。")
    print("  原因：滑动窗口不按'桶'切，而是每次都算'最近 2 秒内有多少次'。")
    print("        边界对它没有意义。")

    cache.r.delete(cache.key("rl", identity))


def exp_cost() -> None:
    title("实验 3 · 两种方案的成本对比（常问'为什么不用滑动窗口'）")
    identity = "u_cost"
    cache.r.delete(cache.key("rl", identity))

    t0 = time.perf_counter()
    for _ in range(2000):
        fixed_window(identity + "_c", LIMIT, WINDOW_MS)
    fixed_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    for _ in range(2000):
        cache.rate_limit(identity + "_c", LIMIT, WINDOW_MS)
    slide_ms = (time.perf_counter() - t0) * 1000

    print(f"  固定窗口 2000 次：{fixed_ms:7.1f} ms（每次 1 个 INCR）")
    print(f"  滑动窗口 2000 次：{slide_ms:7.1f} ms（每次 1 个 Lua：清理 + 计数 + 写入）")
    print(f"  倍数：约 {slide_ms / fixed_ms:.1f}x")
    print("\n  结论：滑动窗口更准，但每个 key 要存 N 个时间戳，内存和 CPU 都更贵。")
    print("        所以：普通接口用固定窗口够用；支付、登录、模型调用这种")
    print("        边界敏感的场景才上滑动窗口，或者令牌桶。")

    for k in cache.r.scan_iter(cache.key("rl", "u_cost*")):
        cache.r.delete(k)
    for k in cache.r.scan_iter(cache.key("fw", "u_cost*")):
        cache.r.delete(k)


def main() -> None:
    print(f"配置：{LIMIT} 次 / {WINDOW_MS // 1000} 秒")
    exp_fixed_boundary()
    exp_sliding()
    exp_cost()
    print("\n三种方案怎么选：")
    print("  固定窗口  实现最简、最省内存，能容忍边界误差 → 普通读接口")
    print("  滑动窗口  精确，内存随 QPS 涨 → 登录、下单、模型调用")
    print("  令牌桶    允许突发流量（桶里攒着），平均速率受控 → 对外 API")


if __name__ == "__main__":
    main()
