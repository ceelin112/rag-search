"""
任务状态机最小实现 —— 教学与演示用

不是生产代码。它是把「长耗时异步任务的状态机」这一套逻辑剥出来，
用 sqlite 模拟 MySQL，让你能亲手跑、亲手改、亲眼看每个行为。

跑法：
    python scripts/state_machine_lab.py

七个实验分别对应七个常见问题：
    1 正常流程        —— 状态机长什么样
    2 重复回调        —— 幂等怎么实现
    3 非法转移        —— 为什么用表不用 if/else
    4 并发抢占        —— 原子性怎么保证
    5 失败重试        —— 重试和状态机怎么分工
    6 租约过期        —— 卡住的任务怎么被发现
    7 重试耗尽        —— 边界条件怎么收尾
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta
from enum import Enum


# ============================================================
# 一、状态定义
#
# 关键点：终态（TERMINAL）是「出度为 0」的状态。
# 出度为 0 意味着从它出发没有任何合法转移 —— 这就是「不可逆」
# 在代码里的落地方式，不是靠注释提醒"不要改"，是结构上改不了。
# ============================================================
class Status(str, Enum):
    PENDING = "PENDING"      # 待调度：已创建，等 worker 来领
    RUNNING = "RUNNING"      # 执行中：某个 worker 已领走，持有租约
    RETRYING = "RETRYING"    # 等重试：失败了，等到 next_run_at 再跑
    TIMEOUT = "TIMEOUT"      # 超时：疑似卡死，等治理器判定怎么处置
    SUCCESS = "SUCCESS"      # 成功（终态）
    FAILED = "FAILED"        # 失败（终态）


TERMINAL = frozenset({Status.SUCCESS, Status.FAILED})


# ============================================================
# 二、转移表
#
# 整个状态机的全部规则，就是这一张表。没有别处。
# 好处：能画图、能穷举测试、能一眼看出哪个状态是终态。
# 坏处：加状态要改这张表 —— 但这恰恰是好事，强迫你思考每条边。
# ============================================================
TRANSITIONS: dict[Status, frozenset[Status]] = {
    # 待调度：只能被领走，或者被取消/校验失败直接判死
    Status.PENDING:  frozenset({Status.RUNNING, Status.FAILED}),

    # 执行中：正常完成、失败、可重试的失败、超时
    Status.RUNNING:  frozenset({Status.SUCCESS, Status.FAILED,
                                Status.RETRYING, Status.TIMEOUT}),

    # 等重试：到点了重新跑，或者次数用完判死
    Status.RETRYING: frozenset({Status.RUNNING, Status.FAILED}),

    # 超时：治理器判完，要么再试一次，要么判死
    Status.TIMEOUT:  frozenset({Status.RETRYING, Status.FAILED}),

    # 两个终态：出度为 0
    Status.SUCCESS:  frozenset(),
    Status.FAILED:   frozenset(),
}


def is_legal(frm: Status, to: Status) -> bool:
    return to in TRANSITIONS[frm]


# ============================================================
# 三、三种失败，必须分开处理
#
# 这是整个状态机设计里最容易做错的地方：
#   IllegalTransition —— 表里没这条边，说明代码有 bug，要报警
#   AlreadyInState    —— 已经在目标状态，重复回调，正常现象，静默忽略
#   VersionConflict   —— 被别人抢先改了，业务上正常，让调用方决定
#
# 把三者混成一个异常，会导致「正常的重复回调」也被当成故障刷告警。
# ============================================================
class IllegalTransition(Exception):
    """转移表里没有这条边 —— 这是 bug，不是业务异常。"""


class AlreadyInState(Exception):
    """已经在目标状态 —— 重复回调，静默忽略即可。"""


class VersionConflict(Exception):
    """状态或版本已被别人改动 —— 抢输了。"""


def _fmt(dt: datetime) -> str:
    """统一时间格式，字符串比较等价于时间比较。"""
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")


# ============================================================
# 四、存储 + 原子转移
# ============================================================
class TaskStore:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("""
            CREATE TABLE tasks (
                id              TEXT PRIMARY KEY,
                status          TEXT    NOT NULL,
                version         INTEGER NOT NULL DEFAULT 0,
                worker_id       TEXT,
                lease_expire_at TEXT,
                retry_count     INTEGER NOT NULL DEFAULT 0,
                max_retry       INTEGER NOT NULL DEFAULT 3,
                next_run_at     TEXT,
                last_error      TEXT,
                updated_at      TEXT    NOT NULL
            )
        """)

    # ---------- 创建 ----------
    def create(self, task_id: str, max_retry: int = 3) -> None:
        self.conn.execute(
            "INSERT INTO tasks (id, status, max_retry, updated_at) VALUES (?, ?, ?, ?)",
            (task_id, Status.PENDING.value, max_retry, _fmt(datetime.now())),
        )
        self.conn.commit()

    def get(self, task_id: str) -> sqlite3.Row:
        return self.conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()

    # ---------- 核心：一次原子转移 ----------
    def transition(self, task_id: str, to: Status, *,
                   expect_from: Status,
                   expect_version: int,
                   worker_id: str | None = None,
                   lease_seconds: int = 60,
                   backoff_seconds: int | None = None,
                   error: str | None = None) -> int:
        """
        返回受影响行数：1 = 转移成功，0 = 抢输了（状态或版本不匹配）。

        为什么这一个函数能保证原子性：
        整个「检查 + 更新」被压进了同一条 UPDATE。
        WHERE 里既有 status 又有 version，数据库在执行时会持有行锁，
        别的连接不可能在检查之后、更新之前插进来。
        所以不存在「读到 RUNNING，改的时候已经是 SUCCESS」这个窗口。
        """
        if not is_legal(expect_from, to):
            raise IllegalTransition(
                f"{expect_from.value} -> {to.value} 不在转移表里"
            )

        now = datetime.now()
        sets = ["status = ?", "version = version + 1", "updated_at = ?"]
        args: list = [to.value, _fmt(now)]

        if to is Status.RUNNING:
            # 领任务：绑定 worker，同时签发租约
            sets += ["worker_id = ?", "lease_expire_at = ?"]
            args += [worker_id, _fmt(now + timedelta(seconds=lease_seconds))]
        elif to is Status.RETRYING:
            # 进重试：次数 +1，算好下次时间，释放 worker 归属
            sets += ["retry_count = retry_count + 1",
                     "next_run_at = ?",
                     "worker_id = NULL",
                     "lease_expire_at = NULL"]
            args += [_fmt(now + timedelta(seconds=backoff_seconds or 30))]
        elif to in TERMINAL:
            # 终态：释放 worker 和租约，别让治理器再来扫
            sets += ["worker_id = NULL", "lease_expire_at = NULL"]

        if error is not None:
            sets += ["last_error = ?"]
            args.append(error)

        sql = (f"UPDATE tasks SET {', '.join(sets)} "
               f"WHERE id = ? AND status = ? AND version = ?")
        args += [task_id, expect_from.value, expect_version]

        cur = self.conn.execute(sql, args)
        self.conn.commit()
        return cur.rowcount

    # ---------- 模型回调的统一入口（幂等在这里） ----------
    def apply_result(self, task_id: str, ok: bool,
                     error: str | None = None) -> str:
        """
        幂等实现的关键：先看当前状态，再决定要不要动。

        - 已经是终态  -> 直接忽略（重复回调、延迟到达的回调）
        - 不是 RUNNING -> 直接忽略（已经超时被收走了）
        - 是 RUNNING   -> 才真正转移

        为什么不靠「唯一约束」或「去重表」：
        因为状态本身就是一个天然的幂等标记，终态不可逆。
        """
        row = self.get(task_id)
        cur = Status(row["status"])

        if cur in TERMINAL:
            return f"忽略：已经是 {cur.value}，终态不可逆"
        if cur is not Status.RUNNING:
            return f"忽略：当前是 {cur.value}，不在执行中"

        if ok:
            target = Status.SUCCESS
            n = self.transition(task_id, target, expect_from=cur,
                                expect_version=row["version"])
        else:
            exhausted = row["retry_count"] >= row["max_retry"]
            target = Status.FAILED if exhausted else Status.RETRYING
            backoff = 5 * (2 ** (row["retry_count"] + 1))
            n = self.transition(task_id, target, expect_from=cur,
                                expect_version=row["version"],
                                backoff_seconds=backoff, error=error)

        return f"{cur.value} -> {target.value}" if n == 1 else "抢输了（版本冲突）"

    # ---------- 治理器：扫出卡住的 RUNNING ----------
    def reap_expired(self, now: datetime | None = None) -> list[str]:
        """
        只认「租约过期」，不认「跑了多久」。
        因为租约过期说明 worker 不再续约 = 它没了；
        而跑了多久只说明任务慢，不能说明它死了。
        """
        now = now or datetime.now()
        rows = self.conn.execute(
            "SELECT id, version FROM tasks "
            "WHERE status = ? AND lease_expire_at IS NOT NULL AND lease_expire_at < ?",
            (Status.RUNNING.value, _fmt(now)),
        ).fetchall()

        reaped = []
        for r in rows:
            n = self.transition(
                r["id"], Status.TIMEOUT,
                expect_from=Status.RUNNING,
                expect_version=r["version"],
                error="租约过期，疑似 worker 失联",
            )
            if n == 1:
                reaped.append(r["id"])
        return reaped

    # ---------- 治理器第二步：超时的任务怎么处置 ----------
    def settle_timeout(self, task_id: str) -> str:
        row = self.get(task_id)
        if Status(row["status"]) is not Status.TIMEOUT:
            return f"跳过：当前是 {row['status']}，不是 TIMEOUT"

        if row["retry_count"] < row["max_retry"]:
            backoff = 5 * (2 ** (row["retry_count"] + 1))
            self.transition(task_id, Status.RETRYING,
                            expect_from=Status.TIMEOUT,
                            expect_version=row["version"],
                            backoff_seconds=backoff)
            return (f"TIMEOUT -> RETRYING（第 {row['retry_count'] + 1} 次重试，"
                    f"{backoff}s 后）")

        self.transition(task_id, Status.FAILED,
                        expect_from=Status.TIMEOUT,
                        expect_version=row["version"],
                        error="超时且重试次数耗尽")
        return "TIMEOUT -> FAILED（重试耗尽）"


# ============================================================
# 五、七个实验
# ============================================================
def section(title: str) -> None:
    print(f"\n{'=' * 66}\n{title}\n{'=' * 66}")


def show(store: TaskStore, tid: str, label: str = "") -> None:
    r = store.get(tid)
    print(f"  {label:<24} status={r['status']:<9} version={r['version']} "
          f"retry={r['retry_count']} worker={r['worker_id'] or '-'}")


def main() -> None:
    print("任务状态机 · 七个实验")
    print("\n转移表：")
    for frm, tos in TRANSITIONS.items():
        out = ", ".join(sorted(t.value for t in tos)) or "（终态，无出边）"
        print(f"  {frm.value:<9} -> {out}")

    # ---------- 实验 1 ----------
    section("实验 1｜正常流程：PENDING -> RUNNING -> SUCCESS")
    s = TaskStore()
    s.create("t1")
    show(s, "t1", "创建")

    r = s.get("t1")
    n = s.transition("t1", Status.RUNNING, expect_from=Status.PENDING,
                     expect_version=r["version"], worker_id="worker-A")
    print(f"  worker-A 尝试领任务，rowcount={n}")
    show(s, "t1", "领取后")

    print("  模型回调：成功")
    print(f"  结果：{s.apply_result('t1', ok=True)}")
    show(s, "t1", "完成后")

    # ---------- 实验 2 ----------
    section("实验 2｜重复回调：同一个 SUCCESS 又来了两次")
    print(f"  第 2 次：{s.apply_result('t1', ok=True)}")
    print(f"  第 3 次：{s.apply_result('t1', ok=True)}")
    print("\n  结论：状态本身是天然的幂等标记 —— 终态不可逆，重复回调自动失效。")
    print("        不需要额外的去重表或唯一约束。")

    # ---------- 实验 3 ----------
    section("实验 3｜非法转移：SUCCESS 想变回 RUNNING")
    try:
        s.transition("t1", Status.RUNNING, expect_from=Status.SUCCESS,
                     expect_version=999, worker_id="worker-X")
    except IllegalTransition as e:
        print(f"  拒绝：{e}")
    print("\n  注意这是「查表」拒的，不是靠 if/else 一层层判。")
    print("  差别：表可以被穷举测试；if/else 只能靠人记得写没写。")

    # ---------- 实验 4 ----------
    section("实验 4｜并发抢占：两个 worker 同时盯上同一个任务")
    s.create("t2")
    v = s.get("t2")["version"]
    print(f"  两个 worker 都读到 version={v}，都认为任务还是 PENDING")
    n1 = s.transition("t2", Status.RUNNING, expect_from=Status.PENDING,
                      expect_version=v, worker_id="worker-A")
    n2 = s.transition("t2", Status.RUNNING, expect_from=Status.PENDING,
                      expect_version=v, worker_id="worker-B")
    print(f"  worker-A rowcount={n1}  ← 抢到了")
    print(f"  worker-B rowcount={n2}  ← 0，status 和 version 都对不上了")
    show(s, "t2", "最终归属")

    # ---------- 实验 5 ----------
    section("实验 5｜失败重试：RUNNING -> RETRYING -> RUNNING -> SUCCESS")
    print(f"  模型回调：失败（下游 503）")
    print(f"  结果：{s.apply_result('t2', ok=False, error='下游 503')}")
    show(s, "t2", "进入重试")
    r = s.get("t2")
    print(f"  next_run_at = {r['next_run_at']}  ← 指数退避，不是立刻重跑")

    print("  等到 next_run_at 之后，worker-C 重新领走")
    s.transition("t2", Status.RUNNING, expect_from=Status.RETRYING,
                 expect_version=r["version"], worker_id="worker-C")
    show(s, "t2", "重新执行")

    print(f"  模型回调：成功 -> {s.apply_result('t2', ok=True)}")
    show(s, "t2", "最终")

    # ---------- 实验 6 ----------
    section("实验 6｜租约过期：卡住的任务怎么被发现")
    s.create("t3")
    r = s.get("t3")
    s.transition("t3", Status.RUNNING, expect_from=Status.PENDING,
                 expect_version=r["version"], worker_id="worker-D",
                 lease_seconds=1)
    print("  worker-D 领走，租约 1 秒")
    show(s, "t3", "刚领走")

    print("  模拟 worker-D 死掉：不再续约，等 1.1 秒…")
    time.sleep(1.1)

    reaped = s.reap_expired()
    print(f"  治理器扫到：{reaped}")
    show(s, "t3", "被判定超时")

    print(f"  处置：{s.settle_timeout('t3')}")
    show(s, "t3", "治理后")

    # ---------- 实验 7 ----------
    section("实验 7｜重试耗尽：反复超时，最后一次判死")
    s.create("t4", max_retry=2)
    print("  max_retry=2，看它第几次被判死")

    for i in range(1, 5):
        row = s.get("t4")
        cur = Status(row["status"])
        if cur in TERMINAL:
            print(f"  第 {i} 轮：已经是 {cur.value}，停止")
            break
        if cur is Status.PENDING:
            s.transition("t4", Status.RUNNING, expect_from=Status.PENDING,
                         expect_version=row["version"], worker_id=f"w{i}",
                         lease_seconds=1)
        elif cur is Status.RETRYING:
            s.transition("t4", Status.RUNNING, expect_from=Status.RETRYING,
                         expect_version=row["version"], worker_id=f"w{i}",
                         lease_seconds=1)
        time.sleep(1.05)
        s.reap_expired()
        print(f"  第 {i} 轮：{s.settle_timeout('t4')}")

    show(s, "t4", "最终")
    print(f"  last_error = {s.get('t4')['last_error']}")
    print("\n  注意：最终状态能查到，但错误信息也留着 —— 不然排查时只知道失败，")
    print("        不知道为什么失败。")

    # ---------- 实验 8 ----------
    section("实验 8｜ABA：旧 worker 复活，把新一轮的结果覆盖掉")
    print("  这个实验回答一个问题：status 条件已经能防并发，为什么还要 version？")
    print()

    s.create("t5")
    r = s.get("t5")
    s.transition("t5", Status.RUNNING, expect_from=Status.PENDING,
                 expect_version=r["version"], worker_id="worker-A",
                 lease_seconds=1)
    stale_v = s.get("t5")["version"]
    print(f"  1) worker-A 领走，它手里记住 version={stale_v}")

    time.sleep(1.05)
    s.reap_expired()
    print(f"  2) A 失联 -> {s.settle_timeout('t5')}")
    r = s.get("t5")
    s.transition("t5", Status.RUNNING, expect_from=Status.RETRYING,
                 expect_version=r["version"], worker_id="worker-B",
                 lease_seconds=60)
    r = s.get("t5")
    print(f"  3) worker-B 重新领走：status={r['status']} version={r['version']} "
          f"worker={r['worker_id']}")
    print(f"  4) 此刻 worker-A 复活了，拿着旧 version={stale_v} 来提交结果")

    n = s.transition("t5", Status.SUCCESS, expect_from=Status.RUNNING,
                     expect_version=stale_v)
    print(f"     [带 version 条件]   rowcount={n}   <- 被拒，正确")

    # 手动执行一条去掉 version 的 SQL，模拟「只靠 status 判断」
    sql = ("UPDATE tasks SET status=?, version=version+1, updated_at=updated_at "
           "WHERE id=? AND status=?")
    cur = s.conn.execute(sql, (Status.SUCCESS.value, "t5", Status.RUNNING.value))
    s.conn.commit()
    print(f"     [去掉 version 条件] rowcount={cur.rowcount}   <- 成功了，事故")
    print(f"     此时 status={s.get('t5')['status']}，"
          f"worker-B 还在跑，但任务已经被判成功")

    print("\n  结论：status 只能防「状态不一样」，防不住「状态一样但属于不同轮次」。")
    print("        version 防的正是后者 —— 分布式里管这个叫 ABA 问题。")
    print("        所以两个条件都要，少一个就有漏洞。")

    section("实验结束")
    print("  三件事已经验证：")
    print("    1. 原子性靠「条件更新」一条 SQL，不靠先查后改")
    print("    2. 幂等靠「终态不可逆」，不靠额外的去重表")
    print("    3. 超时靠「租约过期」，而不是「跑了多久」")
    print("  还有一件：")
    print("    4. status + version 两个条件缺一不可，version 防的是 ABA")
    print("\n  留两个问题给你自己改代码验证：")
    print("    Q1 把 transition 里的 expect_from 检查去掉（只留 DB 的 WHERE），")
    print("       实验 3 还会拒绝吗？为什么「查表」比「靠 WHERE 兜底」更好？")
    print("    Q2 把 apply_result 里的 TERMINAL 判断删掉，实验 2 会打印什么？")


if __name__ == "__main__":
    main()
