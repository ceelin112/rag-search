"""service/labs/lab5_index.py —— 索引的五个真相，全部用 EXPLAIN 现场证明。

运行：
    .venv\\Scripts\\python.exe -m service.labs.lab5_index

不看结论，看输出：每一条都给出 type / key / rows / Extra 四个字段。
"""

from __future__ import annotations

import sys
import time

from ..db import pool

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def title(s: str) -> None:
    print("\n" + "=" * 78)
    print(s)
    print("=" * 78)


def show(label: str, sql: str, args=None) -> dict:
    row = pool.explain(sql, args)[0]
    print(f"  {label:<26} type={row['type']:<8} key={str(row['key'] or 'NULL'):<22} "
          f"rows={str(row['rows']):<8} Extra={row['Extra']}")
    return row


def timed(sql: str, args=None, times: int = 5) -> float:
    """跑多次取中位数，避免第一次冷启动（Buffer Pool 未命中）干扰。"""
    costs = []
    for _ in range(times):
        t0 = time.perf_counter()
        pool.query(sql, args)
        costs.append((time.perf_counter() - t0) * 1000)
    costs.sort()
    return costs[len(costs) // 2]


def main() -> None:
    total = pool.query_one("SELECT COUNT(*) AS n FROM orders")["n"]
    print(f"orders 表共 {total} 行")

    # ------------------------------------------------------------
    title("一、三种访问路径：const / ref / ALL")
    # ------------------------------------------------------------
    show("主键点查", "SELECT * FROM orders WHERE id = 12345")
    show("唯一索引点查", "SELECT * FROM orders WHERE order_no = (SELECT order_no FROM orders WHERE id=12345)")
    show("联合索引前缀", "SELECT id, created_at FROM orders WHERE user_id = 42 ORDER BY created_at DESC LIMIT 20")
    show("强制全表扫", "SELECT id FROM orders IGNORE INDEX(idx_user_created, idx_status_created) WHERE user_id = 42 LIMIT 20")

    print("""
  读法：
    const —— 最多一行，B+ 树一次定位就结束（主键/唯一索引等值）
    ref   —— 普通索引等值，可能多行，但只用扫这一小段
    ALL   —— 全表扫描，5 万行就是 5 万次比较""")

    # ------------------------------------------------------------
    title("二、最左前缀：第二列单独用会怎样（MySQL 8 有个例外）")
    # ------------------------------------------------------------
    show("用第一列 user_id（走）", "SELECT id FROM orders WHERE user_id = 42")
    show("只用第二列 created_at", "SELECT id FROM orders WHERE created_at > '2026-11-01'")
    show("完全没索引的列 amount", "SELECT id FROM orders WHERE amount > 1000")

    print("""
  第一条：ref，走 idx_user_created 的前缀，只扫 103 行。
  第二条：range + "Using index for skip scan" —— 注意，它居然用上了索引！
  第三条：ALL，amount 没有任何索引，只能全表扫 5 万行。

  【重点一】为什么第二条能走？
      MySQL 5.7 及以前，WHERE created_at > ? 对 (user_id, created_at) 是走不了的，
      因为 created_at 在索引里只在"同一个 user_id 内部"有序，全局乱序。
      MySQL 8.0.13 加了 Skip Scan：如果第一列的基数很低，优化器就"每个第一列值
      各扫一遍"，等价于变相跳过第一列。
      所以严格说，最左前缀不是铁律，是"能不能在有序数据上二分"的推论。
      可以补一句"MySQL 8 有 skip scan 例外"，层次立刻不一样。

  【重点二】那还需要遵守最左前缀吗？需要。
      skip scan 只在"第一列基数很低 + 能覆盖"时才划算，
      它本质是 N 次小范围扫描，N = 第一列的去重值个数。
      第一列有 500 个 user_id 时，它要扫 500 段，还不如直接给你建个 (created_at) 索引。
      所以设计索引时仍然应该：等值字段在前，范围/排序字段在后。""")

    # ------------------------------------------------------------
    title("三、覆盖索引：要的字段索引里都有，就不用回表")
    # ------------------------------------------------------------
    show("只查索引列（覆盖）", "SELECT user_id, created_at FROM orders WHERE user_id = 42")
    show("查其他列（回表）", "SELECT user_id, created_at, product FROM orders WHERE user_id = 42")
    show("SELECT *（回表）", "SELECT * FROM orders WHERE user_id = 42")

    print("""
  区别就在 Extra：
    Using index        —— 只用索引树，叶子节点里就有全部数据，一次都不用回表
    没有 Using index   —— 拿到主键后还要回聚簇索引再查一次，这就是回表
  所以调度/列表接口不要写 SELECT *，不是为了省带宽，是为了少 N 次随机 IO。""")

    # ------------------------------------------------------------
    title("四、索引失效的两种真实写法")
    # ------------------------------------------------------------
    show("对列做函数", "SELECT id FROM orders WHERE DATE(created_at) = '2026-11-01'")
    show("改成范围（能走）", "SELECT id FROM orders WHERE created_at >= '2026-11-01' AND created_at < '2026-11-02'")
    show("左模糊", "SELECT id FROM orders WHERE order_no LIKE '%0001'")
    show("右模糊（能走）", "SELECT id FROM orders WHERE order_no LIKE 'SO2026%'")

    print("""
  注意看 type=index 是什么意思：**遍历整棵索引树**，而不是用索引定位。
  它比 ALL 快，只是因为索引比表小（索引里没有 product/content 这些大字段），
  复杂度仍然是 O(N)，数据量翻倍它就翻倍。

  第一条：WHERE DATE(created_at) = ... 让索引列被函数包住了。
          索引里存的是"原始时间值"，不是"DATE 之后的值"，所以没法二分。
          改成范围查询（第二条）就能走索引 —— 这就是"日期查询别用函数"的原因。
  第三条：LIKE '%0001' 左边有通配符，索引按前缀排序，前缀不确定就没法定位。
          第四条 LIKE 'SO2026%' 前缀确定，就能用范围扫描。""")

    # ------------------------------------------------------------
    title("五、深分页：LIMIT 40000, 20 到底慢在哪")
    # ------------------------------------------------------------
    sql_offset = """
        SELECT id, order_no, product, amount, status, created_at
        FROM orders
        ORDER BY id
        LIMIT 20 OFFSET 40000
    """
    show("OFFSET 深分页", sql_offset)

    anchor = pool.query_one(
        "SELECT id FROM orders ORDER BY id LIMIT 1 OFFSET 40000"
    )
    sql_cursor = """
        SELECT id, order_no, product, amount, status, created_at
        FROM orders
        WHERE id > %s
        ORDER BY id
        LIMIT 20
    """
    show("游标分页", sql_cursor, (anchor["id"],))

    # 先预热，再各跑 5 次取中位数
    pool.query(sql_offset)
    pool.query(sql_cursor, (anchor["id"],))
    ms_offset = timed(sql_offset)
    ms_cursor = timed(sql_cursor, (anchor["id"],))
    print(f"\n  实测中位数：OFFSET {ms_offset:6.2f} ms  vs  游标 {ms_cursor:6.2f} ms"
          f"（{ms_offset / max(ms_cursor, 0.01):.1f}x）")
    print("""
  OFFSET 的执行过程是"扫 40020 行 → 扔掉前 40000 行 → 返回 20 行"，
  扫描代价全付了，只是结果被丢弃。
  游标分页直接定位到"上一页最后一行之后"，扫 20 行就停。

  注意：游标分页的字段必须"唯一且有序"，所以要用 (created_at, id) 这样的复合游标，
  只用时间会有重复值，导致漏行或重复。""")

    # ------------------------------------------------------------
    title("六、索引的代价：写入变慢")
    # ------------------------------------------------------------
    print("  每多一个索引，每次 INSERT/UPDATE 都要多维护一棵 B+ 树。")
    print("  下面看 orders 表有几个索引、占了多少空间：\n")
    for row in pool.query(
        """
        SELECT INDEX_NAME AS 索引, GROUP_CONCAT(COLUMN_NAME ORDER BY SEQ_IN_INDEX) AS 列,
               NON_UNIQUE AS 非唯一
        FROM information_schema.STATISTICS
        WHERE TABLE_SCHEMA = 'rag_ops' AND TABLE_NAME = 'orders'
        GROUP BY INDEX_NAME, NON_UNIQUE
        """
    ):
        print(f"    {row['索引']:<22} ({row['列']})  非唯一={row['非唯一']}")

    print("""
  规则：只给"有查询支撑"的列建索引。
        没有 SQL 用得上的索引，就是纯粹的写入税。""")

    print("\n全部完成。回家作业：把上面任意一条 SQL 的 WHERE 改一改，")
    print("用 EXPLAIN 猜结果，再跑一次验证 —— 猜对了才算真懂。")


if __name__ == "__main__":
    main()
