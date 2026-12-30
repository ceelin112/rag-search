"""service/repo.py —— 数据访问层（仓储层）。

这一层只做一件事：把 SQL 封装成有业务含义的函数。
    get_order_by_no()     而不是  SELECT * FROM orders WHERE ...
    create_ticket()       而不是 三条 INSERT 散落在业务代码里

好处：SQL 只在这一层出现，改索引、改查询只改一处；
      上层（agent/工具）不用关心表结构。
"""

from __future__ import annotations

import random
import string
from datetime import datetime, timedelta

from .db import pool


# ============================================================
# 一、订单查询
# ============================================================
def get_order_by_no(order_no: str) -> dict | None:
    """按单号查订单。

    走 uk_order_no 唯一索引，type=const，最多 1 行。
    这里故意不写 SELECT *：
        SELECT * 会把所有字段都读出来，其中有些字段（比如 content 大文本）
        我们根本不用。宽表上这会让每一行都多读几百字节，
        行数一多就是几十 MB 的无谓 IO。
    """
    return pool.query_one(
        """
        SELECT id, order_no, user_id, product, amount, status, created_at, updated_at
        FROM orders
        WHERE order_no = %s
        """,
        (order_no,),
    )


def list_orders_by_user(user_id: int, limit: int = 10, cursor: tuple | None = None) -> list[dict]:
    """我的订单列表，游标分页。

    为什么不用 LIMIT offset, n：
        offset=100000 时，MySQL 要先扫过前 10 万行再扔掉，扫描代价全付了。
        游标分页把"第几页"换成"从哪一行之后"，可以直接用索引定位。

    为什么游标要带 id：
        created_at 可能重复（同一毫秒创建两单）。只用时间做游标，
        会漏掉或重复边界上的数据；加上唯一的 id 才能严格有序。
    """
    if cursor is None:
        sql = """
            SELECT id, order_no, product, amount, status, created_at
            FROM orders
            WHERE user_id = %s
            ORDER BY created_at DESC, id DESC
            LIMIT %s
        """
        args = (user_id, limit)
    else:
        last_time, last_id = cursor
        sql = """
            SELECT id, order_no, product, amount, status, created_at
            FROM orders
            WHERE user_id = %s
              AND (created_at < %s OR (created_at = %s AND id < %s))
            ORDER BY created_at DESC, id DESC
            LIMIT %s
        """
        args = (user_id, last_time, last_time, last_id, limit)
    return pool.query(sql, args)


def count_orders_by_status(status: str) -> int:
    row = pool.query_one("SELECT COUNT(*) AS n FROM orders WHERE status = %s", (status,))
    return int(row["n"]) if row else 0


# ============================================================
# 二、工单：创建（事务）
# ============================================================
def _gen_no(prefix: str) -> str:
    day = datetime.now().strftime("%Y%m%d")
    rand = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
    return f"{prefix}{day}{rand}"


def create_ticket(user_id: int, title: str, content: str,
                  order_no: str | None = None, priority: int = 2) -> dict:
    """创建工单：主表 + 流水表必须同时成功。

    这就是事务最典型的场景：如果只插了 tickets 没插 ticket_events，
    工单会"凭空出现"，没有任何创建记录；如果反过来，
    流水指向一个不存在的工单。两种都是脏数据。

    注意：这里没有 try/except，因为 db.tx() 已经统一处理了
    ——异常自动 rollback，正常自动 commit。
    """
    ticket_no = _gen_no("T")
    with pool.tx() as cur:
        cur.execute(
            """
            INSERT INTO tickets (ticket_no, user_id, order_no, title, content, status, priority)
            VALUES (%s, %s, %s, %s, %s, 'OPEN', %s)
            """,
            (ticket_no, user_id, order_no, title[:200], content, priority),
        )
        ticket_id = cur.lastrowid
        cur.execute(
            """
            INSERT INTO ticket_events (ticket_id, from_status, to_status, operator, note)
            VALUES (%s, NULL, 'OPEN', %s, %s)
            """,
            (ticket_id, f"user:{user_id}", "用户创建"),
        )
    return get_ticket(ticket_id)


def get_ticket(ticket_id: int) -> dict | None:
    return pool.query_one(
        """
        SELECT id, ticket_no, user_id, order_no, title, content,
               status, priority, assignee, version, created_at, updated_at
        FROM tickets WHERE id = %s
        """,
        (ticket_id,),
    )


def get_ticket_by_no(ticket_no: str) -> dict | None:
    return pool.query_one(
        "SELECT * FROM tickets WHERE ticket_no = %s", (ticket_no,)
    )


def list_tickets_by_user(user_id: int, status: str | None = None,
                         limit: int = 10) -> list[dict]:
    if status:
        return pool.query(
            """
            SELECT id, ticket_no, title, status, priority, created_at
            FROM tickets
            WHERE user_id = %s AND status = %s
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (user_id, status, limit),
        )
    return pool.query(
        """
        SELECT id, ticket_no, title, status, priority, created_at
        FROM tickets
        WHERE user_id = %s
        ORDER BY created_at DESC
        LIMIT %s
        """,
        (user_id, limit),
    )


def list_ticket_events(ticket_id: int) -> list[dict]:
    return pool.query(
        """
        SELECT from_status, to_status, operator, note, created_at
        FROM ticket_events
        WHERE ticket_id = %s
        ORDER BY id
        """,
        (ticket_id,),
    )


# ============================================================
# 三、工单流转：乐观锁（整个项目最核心的一段 SQL）
# ============================================================
# 合法转换表。写法与常见任务状态机一致：不在表里的转换直接拒绝。
TICKET_TRANSITIONS: dict[str, set[str]] = {
    "OPEN":       {"PROCESSING", "CLOSED"},
    "PROCESSING": {"RESOLVED", "CLOSED"},
    "RESOLVED":   {"CLOSED", "PROCESSING"},   # 用户不满意可以重新打开
    "CLOSED":     set(),                       # 终态，没有出边
}


class TransitionResult:
    """流转结果。区分三种失败原因，比只返回 True/False 有用得多。"""

    OK = "ok"
    NO_TICKET = "no_ticket"
    BAD_STATE = "bad_state"          # 当前状态不允许这么转
    STALE = "stale_version"          # 状态对，但已经被别人改过一轮

    def __init__(self, code: str, message: str = "", ticket: dict | None = None):
        self.code = code
        self.message = message
        self.ticket = ticket

    @property
    def ok(self) -> bool:
        return self.code == self.OK

    def __repr__(self) -> str:
        return f"<TransitionResult {self.code} {self.message}>"


def transition_ticket(ticket_id: int, to_status: str, operator: str,
                      expect_version: int | None = None,
                      note: str | None = None) -> TransitionResult:
    """工单状态流转，用一条带条件的 UPDATE 保证原子。

    SQL 拆解：
        WHERE id = ?                  → 走主键，锁住这一行，锁粒度最小
          AND status = ?              → 防止"状态不同"（比如已被关闭）
          AND version = ?             → 防止 ABA（状态一样但轮次不同）

    影响行数 = 1 → 抢到了；= 0 → 被别人抢先，要区分是状态不对还是版本不对。
    """
    ticket = get_ticket(ticket_id)
    if not ticket:
        return TransitionResult(TransitionResult.NO_TICKET, f"工单 {ticket_id} 不存在")

    from_status = ticket["status"]
    if to_status not in TICKET_TRANSITIONS.get(from_status, set()):
        return TransitionResult(
            TransitionResult.BAD_STATE,
            f"不允许 {from_status} → {to_status}",
            ticket,
        )

    version = ticket["version"] if expect_version is None else expect_version
    updated = False
    with pool.tx() as cur:
        n = cur.execute(
            """
            UPDATE tickets
               SET status = %s, version = version + 1, assignee = %s
             WHERE id = %s AND status = %s AND version = %s
            """,
            (to_status, operator, ticket_id, from_status, version),
        )
        if n == 1:
            cur.execute(
                """
                INSERT INTO ticket_events (ticket_id, from_status, to_status, operator, note)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (ticket_id, from_status, to_status, operator, note),
            )
            updated = True

    if updated:
        # ★ 注意这一行在 with 块外面。
        #   如果在事务内部调用 get_ticket()，它会再向连接池借一个连接——
        #   而当前线程已经占着一个。12 个并发 × 每人占 2 个 = 池（8）被占死，
        #   所有线程互相等对方释放，直接 PoolTimeout 死锁。
        #   规矩：持有连接/事务时，绝不再去借连接。
        return TransitionResult(TransitionResult.OK, "", get_ticket(ticket_id))

    # n == 0：没抢到。再查一次，看看到底是"状态变了"还是"版本变了"
    latest = get_ticket(ticket_id)
    if latest and latest["status"] != from_status:
        return TransitionResult(
            TransitionResult.BAD_STATE,
            f"状态已被改成 {latest['status']}",
            latest,
        )
    return TransitionResult(
        TransitionResult.STALE,
        f"版本已更新（当前 {latest['version'] if latest else '?'}）",
        latest,
    )


# ============================================================
# 四、Agent 工具调用日志
# ============================================================
def log_tool_call(trace_id: str, step: int, tool_name: str, args: dict,
                  ok: bool, latency_ms: int, error_code: str | None = None) -> None:
    import json
    pool.execute(
        """
        INSERT INTO tool_calls (trace_id, step, tool_name, args_json, ok, latency_ms, error_code)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (trace_id, step, tool_name, json.dumps(args, ensure_ascii=False, default=str),
         1 if ok else 0, latency_ms, error_code),
    )


def trace_calls(trace_id: str) -> list[dict]:
    return pool.query(
        """
        SELECT step, tool_name, ok, latency_ms, error_code, created_at
        FROM tool_calls WHERE trace_id = %s ORDER BY step
        """,
        (trace_id,),
    )


def slow_tools(limit: int = 5) -> list[dict]:
    """哪个工具最慢、失败率多少 —— 可观测性问题就靠这个回答。"""
    return pool.query(
        """
        SELECT tool_name,
               COUNT(*)                                   AS calls,
               ROUND(AVG(latency_ms), 1)                  AS avg_ms,
               MAX(latency_ms)                            AS max_ms,
               ROUND(SUM(1 - ok) / COUNT(*) * 100, 1)     AS fail_pct
        FROM tool_calls
        GROUP BY tool_name
        ORDER BY avg_ms DESC
        LIMIT %s
        """,
        (limit,),
    )
