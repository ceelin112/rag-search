"""service/seed.py —— 造测试数据。

为什么需要 5 万行：
    表里只有 200 行时，MySQL 优化器会认为"全表扫比走索引还快"，
    你 EXPLAIN 出来的永远是 type=ALL，实验做不出对比。
    数据量上去（一般过万）优化器才会真的用索引，这时候指标才有意义。

运行：
    .venv\\Scripts\\python.exe -m service.seed          # 重置并造 5 万单
    .venv\\Scripts\\python.exe -m service.seed --orders 20000
"""

from __future__ import annotations

import argparse
import random
import time
from datetime import datetime, timedelta

from .db import pool

PRODUCTS = [
    "企业版年度授权", "团队版月度订阅", "个人专业版", "对象存储 1TB",
    "CDN 流量包 500G", "短信包 1 万条", "数据库只读实例", "视频转码套餐",
]
STATUS_DIST = (
    ["PAID"] * 30 + ["SHIPPED"] * 25 + ["DELIVERED"] * 35
    + ["CLOSED"] * 8 + ["REFUNDING"] * 2
)


def truncate_all() -> None:
    """清空数据。TRUNCATE 比 DELETE 快得多：
    它直接丢弃数据页重建表，不写 undo log、逐行删。
    代价是不能回滚、不能带 WHERE。测试数据重建场景正合适。
    """
    with pool.tx() as cur:
        for table in ("tool_calls", "ticket_events", "tickets", "orders", "users"):
            cur.execute(f"TRUNCATE TABLE {table}")


def seed(users: int = 500, orders: int = 50000, tickets: int = 200) -> dict:
    t0 = time.perf_counter()
    truncate_all()

    # ---- 用户 ----
    with pool.tx() as cur:
        cur.executemany(
            "INSERT INTO users (id, name, phone) VALUES (%s, %s, %s)",
            [(i, f"用户{i:04d}", f"138{i:08d}") for i in range(1, users + 1)],
        )

    # ---- 订单 ----
    now = datetime.now()
    rows = []
    for i in range(1, orders + 1):
        created = now - timedelta(
            days=random.randint(0, 180),
            seconds=random.randint(0, 86399),
        )
        rows.append((
            f"SO{created.strftime('%Y%m%d')}{i:08d}",
            random.randint(1, users),
            random.choice(PRODUCTS),
            round(random.uniform(29, 9999), 2),
            random.choice(STATUS_DIST),
            created,
            created,
        ))

    # 分批插入。一次 5 万行单条 INSERT 会撑爆 max_allowed_packet（默认 64MB），
    # 而且一个大事务会长时间持有 undo，影响其他写入。
    BATCH = 2000
    for start in range(0, len(rows), BATCH):
        chunk = rows[start:start + BATCH]
        with pool.tx() as cur:
            cur.executemany(
                """
                INSERT INTO orders
                    (order_no, user_id, product, amount, status, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                chunk,
            )

    # ---- 工单 ----
    t_rows, e_rows = [], []
    statuses = ["OPEN"] * 40 + ["PROCESSING"] * 30 + ["RESOLVED"] * 20 + ["CLOSED"] * 10
    for i in range(1, tickets + 1):
        created = now - timedelta(hours=random.randint(0, 720))
        t_rows.append((
            f"T{created.strftime('%Y%m%d')}{i:06d}",
            random.randint(1, users),
            None,
            random.choice(["发票怎么开", "订单一直没发货", "想退款", "账号登录不上", "套餐能升级吗"]),
            "用户描述的问题内容，用于演示工单流程。",
            random.choice(statuses),
            random.randint(1, 3),
            created,
        ))
    with pool.tx() as cur:
        cur.executemany(
            """
            INSERT INTO tickets (ticket_no, user_id, order_no, title, content, status, priority, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            t_rows,
        )
        cur.execute("SELECT id, status FROM tickets")
        for row in cur.fetchall():
            e_rows.append((row["id"], None, "OPEN", "user:seed", "创建"))
        cur.executemany(
            "INSERT INTO ticket_events (ticket_id, from_status, to_status, operator, note)"
            " VALUES (%s, %s, %s, %s, %s)",
            e_rows,
        )

    cost = time.perf_counter() - t0
    stat = {
        "users": users,
        "orders": orders,
        "tickets": tickets,
        "seconds": round(cost, 2),
    }
    return stat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=500)
    ap.add_argument("--orders", type=int, default=50000)
    ap.add_argument("--tickets", type=int, default=200)
    args = ap.parse_args()

    print("正在造数据（5 万行大约 10~30 秒）...")
    stat = seed(args.users, args.orders, args.tickets)
    print("完成：", stat)

    for sql in (
        "SELECT COUNT(*) AS 订单数 FROM orders",
        "SELECT status AS 状态, COUNT(*) AS 数量 FROM orders GROUP BY status ORDER BY 数量 DESC",
        "SELECT COUNT(*) AS 工单数 FROM tickets",
    ):
        print("\n" + sql)
        for row in pool.query(sql):
            print("  ", row)


if __name__ == "__main__":
    main()
