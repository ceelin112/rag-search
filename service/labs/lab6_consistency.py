"""service/labs/lab6_consistency.py —— 缓存和数据库怎么保证一致。

运行：
    .venv\\Scripts\\python.exe -m service.labs.lab6_consistency

结论先说：
    没有"强一致"的缓存方案，只有"把不一致窗口压到足够小"。
    工程上默认接受"最终一致"，关键是：
        1. 用删除缓存，不要用更新缓存
        2. 先更新数据库，再删缓存
        3. 加一次延迟双删，兜住并发读回填的旧值
"""

from __future__ import annotations

import sys
import time

from .. import repo
from ..cache import cache
from ..db import pool

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def title(s: str) -> None:
    print("\n" + "=" * 74)
    print(s)
    print("=" * 74)


def pick_order() -> str:
    row = pool.query_one(
        "SELECT order_no FROM orders WHERE status = 'PAID' ORDER BY id LIMIT 1"
    )
    return row["order_no"]


def read_cache_or_db(order_no: str) -> dict:
    """模拟一次业务读：缓存优先，miss 回源并回填。"""
    key = cache.key("order", order_no)
    hit, val = cache.get_json(key)
    if hit:
        return {"source": "cache", "data": val}
    data = repo.get_order_by_no(order_no)
    cache.set_json(key, data, ttl=60)
    return {"source": "db", "data": data}


def update_db(order_no: str, status: str) -> None:
    pool.execute(
        "UPDATE orders SET status=%s, version=version+1 WHERE order_no=%s",
        (status, order_no),
    )


# ============================================================
# 场景 1：先删缓存，再更新数据库 —— 危险
# ============================================================
def exp_delete_then_update() -> None:
    title("场景 1 · 先删缓存再更新 DB：缓存永久脏（直到 TTL 过期）")
    order_no = pick_order()
    key = cache.key("order", order_no)

    # 预热：缓存里是旧状态 PAID
    old = repo.get_order_by_no(order_no)
    cache.set_json(key, old, ttl=300)
    print(f"  初始：DB={old['status']}  缓存=PAID")

    # A 线程：删缓存（准备更新）
    cache.delete(key)
    print("  ① A 删掉缓存，还没来得及更新数据库")

    # B 线程：此时来读，miss → 查库（还是旧值）→ 回填
    got = read_cache_or_db(order_no)
    print(f"  ② B 读缓存 miss → 回源读到 {got['data']['status']} → 回填缓存")

    # A 线程：终于更新了数据库
    update_db(order_no, "SHIPPED")
    print("  ③ A 把数据库更新成 SHIPPED")

    final_db = repo.get_order_by_no(order_no)["status"]
    final_cache = cache.get_json(key)[1]["status"]
    print(f"\n  最终：DB={final_db}  缓存={final_cache}  ← 不一致！")
    print("  而且这个不一致会一直存在，直到 TTL 到期。")

    print("\n  原因：删缓存和更新 DB 之间有一个时间窗口，")
    print("        读请求在这个窗口里回源，读到的是旧值，还把旧值写回了缓存。")

    # 复原
    update_db(order_no, "PAID")
    cache.delete(key)


# ============================================================
# 场景 2：先更新数据库，再删缓存 —— 相对安全
# ============================================================
def exp_update_then_delete() -> None:
    title("场景 2 · 先更新 DB 再删缓存：绝大多数情况安全")
    order_no = pick_order()
    key = cache.key("order", order_no)

    old = repo.get_order_by_no(order_no)
    cache.set_json(key, old, ttl=300)

    update_db(order_no, "SHIPPED")
    cache.delete(key)
    print(f"  ① 更新 DB → ② 删缓存，顺序正确")

    got = read_cache_or_db(order_no)
    print(f"  ③ 后续读：来源={got['source']}，状态={got['data']['status']}")
    print("\n  为什么这个顺序更安全：")
    print("    更新 DB 是'先落地'，就算删缓存失败，最坏也就是缓存旧一会儿（有 TTL 兜底）。")
    print("    反过来（先删缓存），删完到更新之间那段窗口，读请求必然读到旧值。")

    print("\n  ⚠️ 但它不是 100% 安全，还有一个极窄的窗口：")
    print("     B 读 miss → 查库读到旧值 → （A 更新 DB + 删缓存）→ B 把旧值写回缓存")
    print("     这个窗口靠'延迟双删'兜：更新后删一次，睡几百毫秒再删一次。")

    update_db(order_no, "PAID")
    cache.delete(key)


# ============================================================
# 场景 3：延迟双删
# ============================================================
def exp_double_delete() -> None:
    title("场景 3 · 延迟双删：把并发读回填的旧值再清一次")
    order_no = pick_order()
    key = cache.key("order", order_no)

    old = repo.get_order_by_no(order_no)
    cache.set_json(key, old, ttl=300)

    # 模拟：B 已经查完库（拿到旧值），但还没来得及写回
    b_read_old = repo.get_order_by_no(order_no)
    print(f"  B 查库拿到旧值：{b_read_old['status']}（此时还没写回缓存）")

    # A 正常更新 + 第一次删
    update_db(order_no, "SHIPPED")
    cache.delete(key)
    print("  A 更新 DB 并删缓存（第一次）")

    # B 现在才写回旧值
    cache.set_json(key, b_read_old, ttl=60)
    print(f"  B 把旧值写回缓存 → 缓存现在又脏了：{cache.get_json(key)[1]['status']}")

    # A 延迟再删一次
    time.sleep(0.3)
    cache.delete(key)
    print("  A 延迟 300ms 再删一次（第二次）")

    got = read_cache_or_db(order_no)
    print(f"  最终读：来源={got['source']}，状态={got['data']['status']}  ← 干净了")

    print("\n  延迟多久：要大于'一次读请求的最长耗时'（查库 + 写缓存）。")
    print("  代价：多一次 DEL，多一个 sleep。所以只对'写少读多且要求高'的数据用。")
    print("  更彻底的做法：订阅 binlog（Canal），数据库一变就删缓存，不靠业务代码自觉。")

    update_db(order_no, "PAID")
    cache.delete(key)


def main() -> None:
    exp_delete_then_update()
    exp_update_then_delete()
    exp_double_delete()
    print("\n" + "=" * 74)
    print("标准答法（记住这三句）：")
    print("  1. 用 Cache-Aside：读走缓存，写走数据库，写完删缓存（不是更新缓存）")
    print("  2. 顺序是'先更新 DB 再删缓存'，反过来会有读回填旧值的窗口")
    print("  3. 极端并发下用延迟双删或订阅 binlog，接受秒级最终一致")
    print("=" * 74)


if __name__ == "__main__":
    main()
