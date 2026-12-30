"""service/labs/lab4_optimistic.py —— 三种并发更新方式的正面对比。

运行：
    .venv\\Scripts\\python.exe -m service.labs.lab4_optimistic

同一个场景：12 个 agent 同时想把同一张工单从 OPEN 改成 PROCESSING。
    A 无条件更新      → 12 个全"成功"，数据烂掉
    B 乐观锁          → 1 个成功，11 个拿到明确失败原因
    C 悲观锁 FOR UPDATE → 1 个成功，11 个跳过，但慢
"""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .. import repo
from ..db import pool

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

N = 12
TITLE = "并发实验"


def title(s: str) -> None:
    print("\n" + "=" * 70)
    print(s)
    print("=" * 70)


def new_ticket() -> dict:
    return repo.create_ticket(1, TITLE, "用于并发实验，可随意删除", priority=2)


def cleanup() -> None:
    pool.execute("DELETE FROM ticket_events WHERE ticket_id IN (SELECT id FROM tickets WHERE title=%s)", (TITLE,))
    pool.execute("DELETE FROM tickets WHERE title=%s", (TITLE,))


def run_workers(fn, n: int = N) -> tuple[list, float]:
    barrier = threading.Barrier(n)
    out: list = []
    lock = threading.Lock()

    def wrapper(i):
        barrier.wait()
        r = fn(i)
        with lock:
            out.append(r)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as ex:
        list(ex.map(wrapper, range(n)))
    return out, (time.perf_counter() - t0) * 1000


# ------------------------------------------------------------
def exp_raw_update() -> None:
    title("方案 A · 无条件 UPDATE：12 个全部'成功'")
    t = new_ticket()
    tid = t["id"]

    def worker(i):
        # 只按主键更新，不检查当前状态、不检查版本
        n = pool.execute(
            "UPDATE tickets SET status='PROCESSING', version=version+1 WHERE id=%s",
            (tid,),
        )
        return n

    results, cost = run_workers(worker)
    latest = repo.get_ticket(tid)
    events = repo.list_ticket_events(tid)

    print(f"  影响行数为 1 的次数：{sum(1 for r in results if r == 1)}/{N}")
    print(f"  最终 version：{latest['version']}（被加了 {latest['version']} 次）")
    print(f"  事件流水：{len(events)} 条（只有创建那 1 条）")
    print(f"  耗时：{cost:.1f} ms")
    print("\n  问题：12 个都以为自己成功了，但只有 1 个真的改了状态。")
    print("        流水表也没记，事后完全无法追溯是谁改的。")


# ------------------------------------------------------------
def exp_optimistic() -> None:
    title("方案 B · 乐观锁：1 个成功，11 个被明确拒绝")
    t = new_ticket()
    tid = t["id"]

    def worker(i):
        r = repo.transition_ticket(tid, "PROCESSING", f"agent{i}")
        return r.code

    results, cost = run_workers(worker)
    from collections import Counter
    stat = Counter(results)
    latest = repo.get_ticket(tid)
    events = repo.list_ticket_events(tid)

    print(f"  结果分布：{dict(stat)}")
    print(f"  最终 version：{latest['version']}（只加了 1）")
    print(f"  事件流水：{len(events)} 条（创建 + 1 次真实流转）")
    print(f"  耗时：{cost:.1f} ms")
    print("\n  好在哪里：失败的人知道自己为什么失败 ——")
    print("    stale_version  → 状态还是 OPEN，但已经被别人抢先改了（版本对不上）")
    print("    bad_state      → 状态已经变成 PROCESSING 了，这个转换本来就不合法")
    print("  这两种失败，上层可以决定'重试'还是'放弃'，而不是一脸懵。")


# ------------------------------------------------------------
def exp_pessimistic() -> None:
    title("方案 C · 悲观锁 SELECT ... FOR UPDATE：排队、稳、慢")
    t = new_ticket()
    tid = t["id"]

    def worker(i):
        with pool.tx() as cur:
            cur.execute(
                "SELECT status FROM tickets WHERE id=%s FOR UPDATE", (tid,)
            )
            row = cur.fetchone()
            if row["status"] != "OPEN":
                return "skip"
            time.sleep(0.02)          # 模拟业务处理耗时
            cur.execute(
                "UPDATE tickets SET status='PROCESSING', version=version+1 WHERE id=%s",
                (tid,),
            )
            cur.execute(
                "INSERT INTO ticket_events (ticket_id, from_status, to_status, operator, note)"
                " VALUES (%s, 'OPEN', 'PROCESSING', %s, '悲观锁')",
                (tid, f"agent{i}"),
            )
            return "ok"

    results, cost = run_workers(worker)
    from collections import Counter
    stat = Counter(results)

    print(f"  结果分布：{dict(stat)}")
    print(f"  耗时：{cost:.1f} ms  ← 12 个排队拿锁；真正处理的只有 1 个（等了 20ms），")
    print("                          其余 11 个拿到锁一看状态不对，立刻退出")
    print("\n  悲观锁的成本不在'等待'，在'串行'：同一行同一时刻只能有一个事务碰。")
    print("  什么时候该用它：冲突概率高、或者'读-算-写'必须连续（比如扣库存）。")
    print("  乐观锁在冲突高时会疯狂重试，这时候悲观锁反而更划算。")


def exp_aba() -> None:
    title("补充 · 只有 status 没有 version 会怎样（ABA）")
    t = new_ticket()
    tid = t["id"]
    r1 = repo.transition_ticket(tid, "PROCESSING", "agent-A")
    r2 = repo.transition_ticket(tid, "RESOLVED", "agent-A")
    # 用户不满意，重新打开：状态又回到 PROCESSING
    r3 = repo.transition_ticket(tid, "PROCESSING", "agent-B")
    cur = repo.get_ticket(tid)
    print(f"  OPEN → PROCESSING → RESOLVED → PROCESSING")
    print(f"  当前状态={cur['status']}  version={cur['version']}")
    print(f"  三条流转是否都成功：{r1.ok}, {r2.ok}, {r3.ok}")

    # A 手里还拿着最开始的 version=0，想再改一次
    stale = repo.transition_ticket(tid, "RESOLVED", "agent-A", expect_version=0)
    print(f"\n  A 拿着最早的 version=0 再提交：{stale.code} — {stale.message}")
    print("\n  结论：状态'看起来对'不代表'还是那一轮'。")
    print("        status 防的是'状态不同'，version 防的是'状态相同但轮次不同'。")


def main() -> None:
    cleanup()
    exp_raw_update()
    exp_optimistic()
    exp_pessimistic()
    exp_aba()
    cleanup()
    print("\n选型口诀：冲突少用乐观锁，冲突多用悲观锁，")
    print("          但无论哪种，都要有一条'状态 + 版本'的完整校验。")


if __name__ == "__main__":
    main()
