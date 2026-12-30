"""service/labs/lab1_cache.py —— 缓存三大问题：穿透、击穿、雪崩。

运行：
    .venv\\Scripts\\python.exe -m service.labs.lab1_cache

每个实验都给出"改前 vs 改后"的真实数字。讲数字，比讲概念可信十倍。
"""

from __future__ import annotations

import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from ..cache import NULL, cache

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def title(s: str) -> None:
    print("\n" + "=" * 70)
    print(s)
    print("=" * 70)


class Counter:
    def __init__(self):
        self.n = 0
        self._lock = threading.Lock()

    def inc(self) -> None:
        with self._lock:
            self.n += 1


# ============================================================
# 实验 1：缓存穿透 —— 查一个根本不存在的 key
# ============================================================
def exp_penetration() -> None:
    title("实验 1 · 缓存穿透：1 万次查询不存在的单号")

    fake_key = cache.key("lab1", "order", "SO_NOT_EXIST_999")
    cache.delete(fake_key)
    loader_calls = Counter()

    def loader_none():
        loader_calls.inc()          # 模拟"查库发现不存在"
        return None

    # --- 方案 A：不缓存空值 ---
    t0 = time.perf_counter()
    for _ in range(10000):
        hit, val = cache.get_json(fake_key)
        if not hit:
            loader_none()
    cost_a = (time.perf_counter() - t0) * 1000
    calls_a = loader_calls.n

    # --- 方案 B：缓存空值（TTL 30 秒）---
    cache.delete(fake_key)
    loader_calls.n = 0
    t0 = time.perf_counter()
    for _ in range(10000):
        cache.cache_aside(fake_key, ttl=60, loader=loader_none, null_ttl=30)
    cost_b = (time.perf_counter() - t0) * 1000
    calls_b = loader_calls.n

    print(f"  不缓存空值：回源 {calls_a:>6} 次（每次都要查库），耗时 {cost_a:7.1f} ms")
    print(f"  缓存空值  ：回源 {calls_b:>6} 次（其余命中缓存）")
    print(f"  实测耗时  ：{cost_b:7.1f} ms")
    print("\n  结论：不存在的 key 也必须缓存，TTL 给短（30 秒）。")
    print("        否则有人拿随机单号刷接口，每个请求都打到 MySQL。")

    cache.delete(fake_key)


# ============================================================
# 实验 2：缓存击穿 —— 热点 key 过期的瞬间
# ============================================================
def exp_breakdown() -> None:
    title("实验 2 · 缓存击穿：热点 key 刚过期，50 个请求同时到达")

    key = cache.key("lab1", "hot", "order")
    loader_calls = Counter()

    def slow_loader():
        loader_calls.inc()
        time.sleep(0.05)            # 模拟一次 50ms 的数据库查询
        return {"order_no": "SO_HOT", "status": "PAID"}

    # --- 方案 A：没有互斥，谁 miss 谁回源 ---
    cache.delete(key)
    loader_calls.n = 0
    barrier = threading.Barrier(50)

    def worker_no_lock(_):
        barrier.wait()              # 50 个线程卡在同一时刻起跑
        hit, val = cache.get_json(key)
        if not hit:
            slow_loader()

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=50) as ex:
        list(ex.map(worker_no_lock, range(50)))
    cost_a = (time.perf_counter() - t0) * 1000
    calls_a = loader_calls.n

    # --- 方案 B：加锁 + 双重检查（cache_aside 内部已实现）---
    cache.delete(key)
    loader_calls.n = 0
    barrier = threading.Barrier(50)

    def worker_locked(_):
        barrier.wait()
        cache.cache_aside(key, ttl=60, loader=slow_loader, lock_ttl=3, wait=2.0)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=50) as ex:
        list(ex.map(worker_locked, range(50)))
    cost_b = (time.perf_counter() - t0) * 1000
    calls_b = loader_calls.n

    print(f"  无互斥：回源 {calls_a:>3} 次，总耗时 {cost_a:7.1f} ms  ← 数据库被打穿")
    print(f"  有互斥：回源 {calls_b:>3} 次，总耗时 {cost_b:7.1f} ms  ← 只有 1 个去查")
    print(f"\n  结论：热点 key 过期时，{calls_a} 个请求同时回源 = 一次小型 DDoS。")
    print("        加锁后其余请求等 50ms 拿结果，用少量延迟换数据库的命。")

    cache.delete(key)


# ============================================================
# 实验 3：缓存雪崩 —— 大批 key 同时过期
# ============================================================
def exp_avalanche() -> None:
    title("实验 3 · 缓存雪崩：100 个 key 在同一秒过期")

    keys = [cache.key("lab1", "avalanche", str(i)) for i in range(100)]

    def probe() -> int:
        for k in keys:
            cache.delete(k)
            cache.set_json(k, {"v": 1}, ttl=3)
        time.sleep(3.2)             # 等到过期
        miss = 0
        for k in keys:
            hit, _ = cache.get_json(k)
            if not hit:
                miss += 1                # 全部要回源
        return miss

    def probe_jitter() -> int:
        for k in keys:
            cache.delete(k)
            # TTL 加 ±50% 抖动：基准 3 秒的 key 实际在 2~4 秒之间过期
            ttl = max(1, round(3 * random.uniform(0.5, 1.5)))
            cache.set_json(k, {"v": 1}, ttl=ttl)
        time.sleep(3.2)
        miss = 0
        for k in keys:
            hit, _ = cache.get_json(k)
            if not hit:
                miss += 1
        return miss

    miss_a = probe()
    miss_b = probe_jitter()

    print(f"  固定 TTL=3s ：3.2 秒后 {miss_a:>3}/100 个 key 同时失效 → 全量回源")
    print(f"  TTL ±50% 抖动：3.2 秒后 {miss_b:>3}/100 个 key 失效 → 回源被打散")
    print("\n  结论：雪崩的本质是'过期时间撞在一起'。")
    print("        解法是给 TTL 加随机量（jitter），把峰值摊平。")
    print("        注意抖动是加在 TTL 上，不是加在请求上 —— 后者叫重试抖动，解决的是另一个问题。")

    for k in keys:
        cache.delete(k)


def main() -> None:
    print(f"Redis: {cache.info()}")
    exp_penetration()
    exp_breakdown()
    exp_avalanche()
    print("\n全部完成。这三个实验对应最高频的'缓存三兄弟'，")
    print("记住一句话：穿透是查不存在的，击穿是热点过期，雪崩是批量过期。")


if __name__ == "__main__":
    main()
