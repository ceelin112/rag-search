"""service/labs/lab2_lock.py —— 分布式锁：互斥、过期、误删。

运行：
    .venv\\Scripts\\python.exe -m service.labs.lab2_lock

这三个演示对应最常问的三连：
    锁怎么保证互斥 → 锁过期了怎么办 → 为什么会误删别人的锁
"""

from __future__ import annotations

import sys
import time

from ..cache import cache

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def title(s: str) -> None:
    print("\n" + "=" * 70)
    print(s)
    print("=" * 70)


def exp_mutex() -> None:
    title("实验 1 · 互斥：同一把锁，第二个持有者拿不到")
    key = cache.key("lab2", "mutex")
    cache.delete(key)

    with cache.lock(key, ttl=3, wait=0) as a:
        with cache.lock(key, ttl=3, wait=0) as b:
            print(f"  A 拿锁：{a}   B 同时拿锁：{b}")
            print(f"  Redis 里这把锁的值：{cache.r.get(key)[:8]}...（是 A 的 token）")
    print(f"  释放后锁还在吗：{cache.r.exists(key)}（0 = 已释放）")

    print("\n  结论：SET key token NX EX ttl 是原子的 —— 判断'不存在'和'写入'")
    print("        在 Redis 内部一次完成，不存在两个客户端同时成功的窗口。")


def exp_expire() -> None:
    title("实验 2 · 锁过期：业务跑得比 TTL 久，锁自动释放了")
    key = cache.key("lab2", "expire")
    cache.delete(key)

    cache.r.set(key, "token-A", ex=1)          # A 拿锁，TTL 1 秒
    print("  A 拿到锁，TTL=1s，开始跑一个 1.5 秒的业务...")
    time.sleep(1.5)

    got = cache.r.set(key, "token-B", nx=True, ex=5)
    print(f"  A 还在跑，但锁已过期 → B 拿锁成功：{bool(got)}")
    print(f"  现在锁的持有者是：{cache.r.get(key)}")

    print("\n  结论：锁一定会过期（不然进程崩了就死锁），所以'业务比 TTL 久'必然发生。")
    print("        两个解法：① 业务拆短；② 看门狗续期（Redisson 的做法）。")
    print("        但续期也不是万能的 —— A 如果卡在 GC 或网络，续期线程也可能停。")


def exp_wrong_unlock() -> None:
    title("实验 3 · 误删别人的锁（这是分布式锁最经典的 bug）")
    key = cache.key("lab2", "unlock")

    # --- 错误写法：直接 DEL ---
    cache.delete(key)
    cache.r.set(key, "token-A", ex=1)
    time.sleep(1.5)                             # A 的业务跑超时
    cache.r.set(key, "token-B", nx=True, ex=5)  # B 拿到锁
    print(f"  B 拿到锁，值是 {cache.r.get(key)}")
    cache.r.delete(key)                         # A 跑完了，直接 DEL
    print(f"  A 直接 DEL 之后：锁={cache.r.get(key)}  ← B 的锁被 A 删了！")

    # --- 正确写法：比对 token 再删（Lua 原子）---
    cache.delete(key)
    cache.r.set(key, "token-A", ex=1)
    time.sleep(1.5)
    cache.r.set(key, "token-B", nx=True, ex=5)
    released = cache._unlock(keys=[key], args=["token-A"])
    print(f"\n  A 用 token 比对释放：返回值={released}（0 = 不是我的锁，不删）")
    print(f"  B 的锁还在吗：{cache.r.get(key)}  ← 保住了")

    print("\n  结论：释放锁必须'比对 token + 删除'原子完成。")
    print("        写成 if get(k)==token: del(k) 一样有窗口 ——")
    print("        两步之间锁可能刚好过期并被 C 拿走，你删的就是 C 的。")
    print("        所以要用 Lua 脚本，Redis 单线程执行 Lua，中间不会被打断。")

    cache.delete(key)


def exp_watchdog_idea() -> None:
    title("实验 4 · 如果不加 TTL 会怎样（反例）")
    key = cache.key("lab2", "no-ttl")
    cache.delete(key)
    cache.r.set(key, "token-X")                 # 没有 EX
    print(f"  设了一个永不过期的锁，然后'进程崩了'（这里用不释放模拟）")
    print(f"  锁还在：{cache.r.get(key)}")
    print("  → 这把锁永远不会释放，所有后续请求全部阻塞，只能人工删 key。")
    print("\n  结论：锁必须有 TTL。宁可在极端情况下多一次并发，也不能死锁。")
    cache.delete(key)


def main() -> None:
    exp_mutex()
    exp_expire()
    exp_wrong_unlock()
    exp_watchdog_idea()
    print("\n一句话总结：锁 = SET NX EX + Lua 比对释放 + TTL 兜底 + 业务尽量短。")


if __name__ == "__main__":
    main()
