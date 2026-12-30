"""service/db.py —— MySQL 连接池 + 事务封装。

这一个文件只解决三件事：
    1. 连接复用（不要每次请求都新建连接）
    2. 事务边界（commit / rollback 只在一个地方写）
    3. 把 pymysql 的元组结果变成 dict（上层不用记字段顺序）

为什么不用 SQLAlchemy：
    这个项目的目的是"把 SQL 讲清楚"。ORM 会把 SQL 藏起来，
    而实际排查时关心的恰恰是"这条 SQL 走没走索引"。所以这里坚持裸 SQL。
"""

from __future__ import annotations

import queue
import threading
import time
from contextlib import contextmanager

import pymysql
from pymysql.cursors import DictCursor

from .config import DB, DBConfig


class PoolTimeout(RuntimeError):
    """池里拿不到连接。生产上这个异常要报警，它意味着"连接耗尽了"。"""


class ConnectionPool:
    """极简连接池：预建 N 个连接放进队列，借出/归还。

    为什么需要池：
        建一次 MySQL 连接 = TCP 三次握手 + 认证 + 权限加载，本地约 3~10ms。
        一个 QPS 100 的服务如果每次新建连接，光连接就烧掉 30%~100% 的 CPU。
        池把这份开销从"每次请求"降到"进程启动时一次"。

    为什么要"预建"而不是"懒建"：
        懒建的话，第一个高峰来临时，所有请求同时去建连接，
        会出现"建连接把数据库打满"的雪崩。预建把风险前移到启动阶段——
        启动时连不上，你立刻就知道，而不是半夜被报警叫醒。
    """

    def __init__(self, cfg: DBConfig | None = None):
        self.cfg = cfg or DB
        self._q: queue.LifoQueue = queue.LifoQueue(maxsize=self.cfg.pool_size)
        self._lock = threading.Lock()
        self._closed = False
        for _ in range(self.cfg.pool_size):
            self._q.put(self._connect())

    # ---------------- 连接的生死 ----------------
    def _connect(self):
        return pymysql.connect(
            host=self.cfg.host,
            port=self.cfg.port,
            user=self.cfg.user,
            password=self.cfg.password,
            database=self.cfg.database,
            charset=self.cfg.charset,
            cursorclass=DictCursor,      # 结果直接是 dict，比元组好读
            autocommit=False,            # 关键：默认不开自动提交，事务由我们显式控制
            connect_timeout=self.cfg.connect_timeout,
        )

    @contextmanager
    def acquire(self, timeout: float = 5.0):
        """借一个连接，用完自动归还。

        归还前一定要 rollback：如果上一个使用者中途抛异常没回滚，
        脏事务会跟着连接回到池里，下一个使用者可能莫名其妙看到旧数据。
        """
        if self._closed:
            raise PoolTimeout("连接池已关闭")
        try:
            conn = self._q.get(timeout=timeout)
        except queue.Empty:
            raise PoolTimeout(
                f"{timeout}s 内没拿到连接（池大小 {self.cfg.pool_size}）。"
                "要么有慢查询占着连接，要么池太小。"
            ) from None

        # 借出时探活：连接可能被 MySQL 的 wait_timeout 掐掉了
        try:
            conn.ping(reconnect=True)
        except Exception:
            try:
                conn.close()
            finally:
                conn = self._connect()

        try:
            yield conn
        finally:
            try:
                conn.rollback()          # 清掉可能残留的未提交事务
            except Exception:
                # 连接已经废了，换一个新的放回去，别把坏连接传染给别人
                try:
                    conn.close()
                except Exception:
                    pass
                conn = self._connect()
            if not self._closed:
                self._q.put(conn)

    def close_all(self) -> None:
        self._closed = True
        while True:
            try:
                conn = self._q.get_nowait()
            except queue.Empty:
                break
            try:
                conn.close()
            except Exception:
                pass

    # ---------------- 三个最常用的入口 ----------------
    @contextmanager
    def tx(self):
        """事务上下文：正常走 commit，异常自动 rollback。

        用法：
            with db.tx() as cur:
                cur.execute(...)      # 多条 SQL 要么全成，要么全败
        """
        with self.acquire() as conn:
            cur = conn.cursor()
            try:
                yield cur
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                cur.close()

    def query(self, sql: str, args=None) -> list[dict]:
        with self.acquire() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, args)
                return cur.fetchall()

    def query_one(self, sql: str, args=None) -> dict | None:
        rows = self.query(sql, args)
        return rows[0] if rows else None

    def execute(self, sql: str, args=None) -> int:
        """返回影响行数。乐观锁就是靠这个数字判断"抢没抢到"。"""
        with self.acquire() as conn:
            with conn.cursor() as cur:
                n = cur.execute(sql, args)
                conn.commit()
                return n

    # ---------------- 排查工具 ----------------
    def explain(self, sql: str, args=None) -> list[dict]:
        """EXPLAIN 一条 SQL。实验里全靠它证明"索引到底走没走"。"""
        return self.query("EXPLAIN " + sql, args)

    def timed(self, sql: str, args=None) -> tuple[list[dict], float]:
        """跑一条查询并返回耗时（毫秒）。用于做"有没有索引"的对比实验。"""
        t0 = time.perf_counter()
        rows = self.query(sql, args)
        return rows, (time.perf_counter() - t0) * 1000


# 全局单例：整个进程共用一个池
pool = ConnectionPool()
