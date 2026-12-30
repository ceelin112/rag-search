"""
三层抽象（Task / Stage / Context）与失败传播 —— 教学与演示


它回答两个问题：
    1. worker 领了任务之后失败了，整个任务就挂了吗？
       —— 不挂。而且"挂"这个词要分三层看。
    2. Task / Stage / Context 三层各自的状态怎么分工？
       —— Task 的状态不是自己维护的，是从 Stage 聚合出来的。

跑法：
    python scripts/task_stage_lab.py

七个实验：
    1 单阶段失败          —— Stage 挂了，Task 还活着
    2 worker 崩了         —— 租约过期，Stage 回 RETRYING
    3 Stage 重试耗尽      —— 这时候 Task 才真的挂
    4 Task 状态是派生的   —— 全成功后 Task 才变 SUCCESS，没人手工改它
    5 Context 的可见性    —— 重跑第 1 步时读不到第 2 步写的东西
    6 手工改 Task 状态    —— 造出"两层不一致"的脏状态
    7 并行分支部分成功    —— PARTIAL 这个状态为什么必须存在
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta
from enum import Enum


# ============================================================
# 一、Stage 的状态机（6 个，和单层版本完全一样）
#
# 关键认知：这一层才是"真正在跑东西"的那一层。
# worker 领的是 Stage，不是 Task。
# ============================================================
class StageStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    RETRYING = "RETRYING"
    TIMEOUT = "TIMEOUT"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"


STAGE_TRANSITIONS: dict[StageStatus, frozenset[StageStatus]] = {
    StageStatus.PENDING:  frozenset({StageStatus.RUNNING, StageStatus.FAILED}),
    StageStatus.RUNNING:  frozenset({StageStatus.SUCCESS, StageStatus.FAILED,
                                     StageStatus.RETRYING, StageStatus.TIMEOUT}),
    StageStatus.RETRYING: frozenset({StageStatus.RUNNING, StageStatus.FAILED}),
    StageStatus.TIMEOUT:  frozenset({StageStatus.RETRYING, StageStatus.FAILED}),
    StageStatus.SUCCESS:  frozenset(),
    StageStatus.FAILED:   frozenset(),
}

STAGE_TERMINAL = frozenset({StageStatus.SUCCESS, StageStatus.FAILED})


# ============================================================
# 二、Task 的状态集（4 个 + PARTIAL）
#
# 注意差别：Task 没有 RETRYING / TIMEOUT。
# 因为"重试"和"超时"是执行细节，属于 Stage 层。
# 对用户来说，"你这个任务在重试"和"在跑"是一回事 —— 都是"还没结果"。
#
# 这就是分层的第一条判据：
#   **对外暴露的状态要粗，对内管理的状态要细。**
# ============================================================
class TaskStatus(str, Enum):
    PENDING = "PENDING"      # 还没开始
    RUNNING = "RUNNING"      # 有阶段在跑/在等重试/在等超时处置
    PARTIAL = "PARTIAL"      # 并行分支部分成功（串行链不会出现）
    SUCCESS = "SUCCESS"      # 所有阶段都成功
    FAILED = "FAILED"        # 有阶段彻底失败，且无法继续


TASK_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.PENDING: frozenset({TaskStatus.RUNNING, TaskStatus.FAILED}),
    TaskStatus.RUNNING: frozenset({TaskStatus.SUCCESS, TaskStatus.FAILED,
                                   TaskStatus.PARTIAL}),
    TaskStatus.PARTIAL: frozenset(),   # 终态：要不要补齐，由用户新建任务
    TaskStatus.SUCCESS: frozenset(),
    TaskStatus.FAILED:  frozenset(),
}


def _fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")


# ============================================================
# 三、引擎：三张表对应三层抽象
#
#   tasks    1 行  = 一个任务（用户视角的"一件事"）
#   stages   N 行  = 任务拆出来的步骤（执行视角的"一次调用"）
#   context  N 行  = 步骤之间传的数据（不是状态，是数据）
# ============================================================
class Engine:
    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
            CREATE TABLE tasks (
                id          TEXT PRIMARY KEY,
                status      TEXT NOT NULL,
                version     INTEGER NOT NULL DEFAULT 0,
                updated_at  TEXT NOT NULL
            );
            CREATE TABLE stages (
                task_id         TEXT NOT NULL,
                stage_index     INTEGER NOT NULL,
                name            TEXT NOT NULL,
                branch          TEXT NOT NULL DEFAULT 'main',
                status          TEXT NOT NULL,
                version         INTEGER NOT NULL DEFAULT 0,
                retry_count     INTEGER NOT NULL DEFAULT 0,
                max_retry       INTEGER NOT NULL DEFAULT 3,
                worker_id       TEXT,
                lease_expire_at TEXT,
                next_run_at     TEXT,
                last_error      TEXT,
                PRIMARY KEY (task_id, stage_index)
            );
            CREATE TABLE context (
                task_id          TEXT NOT NULL,
                key              TEXT NOT NULL,
                value            TEXT NOT NULL,
                produced_by_stage INTEGER NOT NULL,
                PRIMARY KEY (task_id, key)
            );
        """)

    # ---------------- 建任务 ----------------
    def create(self, task_id: str, stage_names: list[str],
               branches: list[str] | None = None,
               max_retry: int = 2) -> None:
        now = _fmt(datetime.now())
        self.conn.execute(
            "INSERT INTO tasks (id, status, updated_at) VALUES (?, ?, ?)",
            (task_id, TaskStatus.PENDING.value, now),
        )
        branches = branches or ["main"] * len(stage_names)
        for i, (name, br) in enumerate(zip(stage_names, branches)):
            self.conn.execute(
                "INSERT INTO stages (task_id, stage_index, name, branch, status, "
                "max_retry) VALUES (?, ?, ?, ?, ?, ?)",
                (task_id, i, name, br, StageStatus.PENDING.value, max_retry),
            )
        self.conn.commit()
        self._refresh_task(task_id)

    # ---------------- 查 ----------------
    def stage(self, task_id: str, index: int) -> sqlite3.Row:
        return self.conn.execute(
            "SELECT * FROM stages WHERE task_id=? AND stage_index=?",
            (task_id, index)).fetchone()

    def stages(self, task_id: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM stages WHERE task_id=? ORDER BY stage_index",
            (task_id,)).fetchall()

    def task(self, task_id: str) -> sqlite3.Row:
        return self.conn.execute(
            "SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()

    # ---------------- worker 领阶段 ----------------
    def claim_stage(self, task_id: str, index: int, worker: str,
                    lease_seconds: int = 60) -> int:
        row = self.stage(task_id, index)
        cur = StageStatus(row["status"])
        if cur not in (StageStatus.PENDING, StageStatus.RETRYING):
            return 0

        now = datetime.now()
        sql = ("UPDATE stages SET status=?, version=version+1, worker_id=?, "
               "lease_expire_at=? WHERE task_id=? AND stage_index=? "
               "AND status=? AND version=?")
        n = self.conn.execute(sql, (
            StageStatus.RUNNING.value, worker,
            _fmt(now + timedelta(seconds=lease_seconds)),
            task_id, index, cur.value, row["version"],
        )).rowcount
        self.conn.commit()
        if n:
            self._refresh_task(task_id)
        return n

    # ---------------- 阶段回报（幂等入口） ----------------
    def finish_stage(self, task_id: str, index: int, ok: bool,
                     error: str | None = None) -> str:
        row = self.stage(task_id, index)
        cur = StageStatus(row["status"])

        if cur in STAGE_TERMINAL:
            return f"[stage {index}] 忽略：已是 {cur.value}，终态不可逆"
        if cur is not StageStatus.RUNNING:
            return f"[stage {index}] 忽略：当前是 {cur.value}，不在执行中"

        if ok:
            target = StageStatus.SUCCESS
            backoff = None
        else:
            exhausted = row["retry_count"] >= row["max_retry"]
            target = StageStatus.FAILED if exhausted else StageStatus.RETRYING
            backoff = 5 * (2 ** (row["retry_count"] + 1))

        sets = ["status=?", "version=version+1", "worker_id=NULL",
                "lease_expire_at=NULL"]
        args: list = [target.value]
        if target is StageStatus.RETRYING:
            sets += ["retry_count=retry_count+1", "next_run_at=?"]
            args.append(_fmt(datetime.now() + timedelta(seconds=backoff)))
        if error:
            sets += ["last_error=?"]
            args.append(error)
        args += [task_id, index, cur.value, row["version"]]

        n = self.conn.execute(
            f"UPDATE stages SET {', '.join(sets)} "
            f"WHERE task_id=? AND stage_index=? AND status=? AND version=?",
            args).rowcount
        self.conn.commit()
        if n:
            self._refresh_task(task_id)
        return (f"[stage {index}] {cur.value} -> {target.value}"
                + (f"（第 {row['retry_count'] + 1} 次重试，{backoff}s 后）"
                   if target is StageStatus.RETRYING else "")
                if n == 1 else f"[stage {index}] 抢输了")

    # ---------------- 治理器 ----------------
    def reap(self) -> list[str]:
        now = _fmt(datetime.now())
        rows = self.conn.execute(
            "SELECT task_id, stage_index, version FROM stages "
            "WHERE status=? AND lease_expire_at IS NOT NULL AND lease_expire_at<?",
            (StageStatus.RUNNING.value, now)).fetchall()
        out = []
        for r in rows:
            n = self.conn.execute(
                "UPDATE stages SET status=?, version=version+1, worker_id=NULL, "
                "lease_expire_at=NULL, last_error=? "
                "WHERE task_id=? AND stage_index=? AND status=? AND version=?",
                (StageStatus.TIMEOUT.value, "租约过期，疑似 worker 失联",
                 r["task_id"], r["stage_index"], StageStatus.RUNNING.value,
                 r["version"])).rowcount
            if n:
                out.append(f"stage{r['stage_index']}")
                self._refresh_task(r["task_id"])
        self.conn.commit()
        return out

    def settle_timeout(self, task_id: str, index: int) -> str:
        row = self.stage(task_id, index)
        if StageStatus(row["status"]) is not StageStatus.TIMEOUT:
            return f"[stage {index}] 跳过：当前是 {row['status']}"
        if row["retry_count"] < row["max_retry"]:
            backoff = 5 * (2 ** (row["retry_count"] + 1))
            self.conn.execute(
                "UPDATE stages SET status=?, version=version+1, retry_count=retry_count+1, "
                "next_run_at=? WHERE task_id=? AND stage_index=? AND status=? AND version=?",
                (StageStatus.RETRYING.value,
                 _fmt(datetime.now() + timedelta(seconds=backoff)),
                 task_id, index, StageStatus.TIMEOUT.value, row["version"]))
            self.conn.commit()
            self._refresh_task(task_id)
            return f"[stage {index}] TIMEOUT -> RETRYING（{backoff}s 后）"
        self.conn.execute(
            "UPDATE stages SET status=?, version=version+1, last_error=? "
            "WHERE task_id=? AND stage_index=? AND status=? AND version=?",
            (StageStatus.FAILED.value, "超时且重试耗尽",
             task_id, index, StageStatus.TIMEOUT.value, row["version"]))
        self.conn.commit()
        self._refresh_task(task_id)
        return f"[stage {index}] TIMEOUT -> FAILED（重试耗尽）"

    # ---------------- 核心：Task 状态是「派生」的 ----------------
    def derive_task_status(self, task_id: str) -> TaskStatus:
        """
        Task 的状态不独立维护，每次都从所有 Stage 状态算出来。

        这就是「单一真相源」：Stage 是真数据，Task 是视图。
        好处：永远不会出现「Task 说成功、Stage 还在跑」这种矛盾。
        代价：每次都要读一遍所有 Stage（用索引/缓存可以接受）。
        """
        rows = self.stages(task_id)
        statuses = [StageStatus(r["status"]) for r in rows]

        # 1. 全部成功 -> Task 成功
        if all(s is StageStatus.SUCCESS for s in statuses):
            return TaskStatus.SUCCESS

        # 2. 串行链上有阶段彻底失败，且它后面还有没跑完的 -> Task 失败
        for r in rows:
            if StageStatus(r["status"]) is StageStatus.FAILED:
                return TaskStatus.FAILED

        # 3. 还有阶段在跑/在等重试/在等处置 -> Task 还在跑
        alive = {StageStatus.RUNNING, StageStatus.RETRYING, StageStatus.TIMEOUT}
        if any(s in alive for s in statuses):
            return TaskStatus.RUNNING

        # 4. 没有失败、没有在跑的，但也不是全成功（串行链中间卡住）
        if any(s is StageStatus.SUCCESS for s in statuses):
            return TaskStatus.RUNNING

        # 5. 全都没开始
        return TaskStatus.PENDING

    def _refresh_task(self, task_id: str) -> None:
        """把派生结果写回 tasks 表。只在 Stage 落状态后调用，同一事务语义。"""
        new = self.derive_task_status(task_id)
        cur = TaskStatus(self.task(task_id)["status"])
        if new is cur:
            return
        if new not in TASK_TRANSITIONS[cur]:
            # Task 状态机也受约束：不允许从终态跳出去
            return
        self.conn.execute(
            "UPDATE tasks SET status=?, version=version+1, updated_at=? WHERE id=?",
            (new.value, _fmt(datetime.now()), task_id))
        self.conn.commit()

    # ---------------- Context：数据层，不是状态层 ----------------
    def put_context(self, task_id: str, key: str, value: str, stage_index: int) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO context (task_id, key, value, produced_by_stage) "
            "VALUES (?, ?, ?, ?)", (task_id, key, value, stage_index))
        self.conn.commit()

    def read_context(self, task_id: str, stage_index: int) -> dict[str, str]:
        """
        可见性规则：只能读「我前面的阶段」写的东西。

        为什么必须加这个限制：重跑第 1 步的时候，第 3 步可能已经跑过并写了
        key。如果第 1 步能读到，它会基于「未来的数据」做决策，结果就不可复现了。
        """
        rows = self.conn.execute(
            "SELECT key, value FROM context WHERE task_id=? AND produced_by_stage<? "
            "ORDER BY produced_by_stage", (task_id, stage_index)).fetchall()
        return {r["key"]: r["value"] for r in rows}

    def all_context(self, task_id: str) -> dict[str, tuple[str, int]]:
        rows = self.conn.execute(
            "SELECT key, value, produced_by_stage FROM context WHERE task_id=?",
            (task_id,)).fetchall()
        return {r["key"]: (r["value"], r["produced_by_stage"]) for r in rows}


# ============================================================
# 四、实验
# ============================================================
def section(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def show_task(e: Engine, tid: str) -> None:
    t = e.task(tid)
    print(f"  Task  {t['status']:<8} (v{t['version']})")
    for r in e.stages(tid):
        print(f"    stage{r['stage_index']} {r['name']:<10} {r['branch']:<6} "
              f"{r['status']:<9} retry={r['retry_count']}/{r['max_retry']} "
              f"worker={r['worker_id'] or '-'}")


def main() -> None:
    print("三层抽象 · 失败传播 · 七个实验")

    # ---------- 实验 1 ----------
    section("实验 1｜一个阶段失败了，整个任务挂了吗？")
    e = Engine()
    e.create("t1", ["文生图", "图生视频", "配音", "合成"])
    print("  任务：4 个阶段串行，max_retry=2")
    print("  stage0 由 worker-A 领走，然后下游返回 503 失败\n")

    e.claim_stage("t1", 0, "worker-A")
    print("  worker-A 回报失败 ->", e.finish_stage("t1", 0, ok=False, error="下游 503"))
    show_task(e, "t1")
    print("\n  ★ Task 仍然是 RUNNING，没有挂。")
    print("    因为失败落在 Stage 层，而 Stage 还有 2 次重试预算没用。")
    print("    「任务失败」是 Stage 层预算耗尽之后才会向上传播的事件。")

    # ---------- 实验 2 ----------
    section("实验 2｜worker 进程被杀（不是返回错误，是没了）")
    print("  worker-B 领走 stage0，租约 1 秒，然后不再续约\n")
    e.claim_stage("t1", 0, "worker-B", lease_seconds=1)
    show_task(e, "t1")
    print("\n  模拟 1.1 秒过去，治理器扫表…")
    time.sleep(1.1)
    print("  扫到：", e.reap())
    show_task(e, "t1")
    print("\n  ★ 依然没挂。worker 崩了只是「这一轮没人负责了」，")
    print("    治理器把它标记成 TIMEOUT，再交回重试队列，换个 worker 接着跑。")
    print("    这是异步系统最基本的一条：worker 是可替换的，任务不是。")

    # ---------- 实验 3 ----------
    section("实验 3｜重试预算耗尽，这时候 Task 才真的挂")
    print("  当前 retry_count=1，max_retry=2，还有一次机会\n")
    print("  ", e.settle_timeout("t1", 0))
    e.claim_stage("t1", 0, "worker-C", lease_seconds=1)
    print("  worker-C 领走后又失联…")
    time.sleep(1.1)
    e.reap()
    print("  ", e.settle_timeout("t1", 0), "  <- 第 3 次失败，预算耗尽")
    show_task(e, "t1")
    print("\n  ★ 到这里 Task 才是 FAILED。")
    print("    从「第一次领任务」到「任务判死」，中间隔了 3 次尝试")
    print("    （1 次初试 + 2 次重试）和 2 次换 worker。")
    print("    注意 stage1/2/3 全程 retry=0/2、状态一直是 PENDING ——")
    print("    重试只重跑失败的那一个 Stage，前面没动过。")
    print("    所以这题的正确说法是：")
    print("    「失败不会直接击穿到任务层，中间有两级缓冲：重试预算、worker 替换。」")

    # ---------- 实验 4 ----------
    section("实验 4｜Task 的状态是「算」出来的，不是「改」出来的")
    e.create("t2", ["文生图", "图生视频", "配音"])
    print("  新建任务，看它什么时候从 PENDING 变 RUNNING：")
    show_task(e, "t2")
    print("\n  注意：create 之后 Task 是 PENDING，没有人显式写 RUNNING。")
    print("  下面走完整流程，观察 Task 状态是怎么自己跟上来的：\n")

    for i in range(3):
        e.claim_stage("t2", i, f"w{i}")
        t = e.task("t2")
        print(f"  领走 stage{i} -> Task={t['status']}")
        e.finish_stage("t2", i, ok=True)
        t = e.task("t2")
        print(f"  完成 stage{i} -> Task={t['status']}")
    print()
    show_task(e, "t2")
    print("\n  ★ 没有任何一行代码写「把 Task 改成 SUCCESS」。")
    print("    它是在最后一个 Stage 落 SUCCESS 时，由聚合规则推导出来的。")
    print("    这叫单一真相源：Stage 是真数据，Task 是视图。")

    # ---------- 实验 5 ----------
    section("实验 5｜Context 的可见性：重跑第 1 步读不到第 2 步的数据")
    e.put_context("t2", "image_url", "oss://img/001.png", stage_index=0)
    e.put_context("t2", "video_url", "oss://vid/001.mp4", stage_index=1)
    e.put_context("t2", "audio_url", "oss://aud/001.mp3", stage_index=2)

    print("  context 表现有 3 条（分别由 stage0/1/2 写入）")
    print("  stage0 视角看到的：", e.read_context("t2", 0) or "{}")
    print("  stage1 视角看到的：", list(e.read_context("t2", 1)))
    print("  stage2 视角看到的：", list(e.read_context("t2", 2)))
    print("\n  ★ 阶段 N 只能看到 N 之前写入的 key。")
    print("    假设 stage0 要重跑，它读不到 video_url / audio_url —— 这是对的。")
    print("    如果能读到，stage0 就会基于「后面才产生的数据」做决策，")
    print("    同样的输入第二次跑出不同结果，问题再也复现不了。")

    # ---------- 实验 6 ----------
    section("实验 6｜手工改 Task 状态会怎样（两层不一致）")
    print("  现在 t2 是 SUCCESS，我们把它手工改回 RUNNING，模拟「同时维护两套状态」：")
    e.conn.execute("UPDATE tasks SET status='RUNNING', version=version+1 WHERE id='t2'")
    e.conn.commit()
    show_task(e, "t2")
    print("\n  ★ 出现了矛盾：Task 说在跑，三个 Stage 全是 SUCCESS。")
    print("    用户看到「处理中」永远不结束；告警说「有任务卡住」；")
    print("    而实际上什么都没在跑。这种脏状态没有自动恢复路径。")
    print("    根因不是「谁忘了改」，而是「有两份真相」。")
    print("    所以 Task 状态只能派生，不能维护。")
    print()
    print("    ⚠️ 派生方案也有它自己的风险，只是风险点不同：")
    print("    如果「Stage 落终态」和「重算 Task」不在同一事务里，")
    print("    中间进程被杀，Task 就会永久停在 RUNNING —— 因为没有任何 Stage")
    print("    还会再触发一次重算。所以派生方案必须配一个定时对账任务")
    print("    （扫「Stage 全终态但 Task 非终态」的记录并修正）。")
    print("    派生解决的是「不一致」，对账解决的是「没算到」—— 两个都要。")

    # ---------- 实验 7 ----------
    section("实验 7｜并行分支部分成功：PARTIAL 为什么必须存在")
    e.create("t3", ["文生图", "图生视频A", "图生视频B"], branches=["main", "a", "b"])
    print("  一个任务分两条并行分支：A 成功，B 失败（重试耗尽）\n")
    e.claim_stage("t3", 0, "w0"); e.finish_stage("t3", 0, ok=True)
    e.claim_stage("t3", 1, "w1"); e.finish_stage("t3", 1, ok=True)
    e.claim_stage("t3", 2, "w2"); e.finish_stage("t3", 2, ok=True)
    print("  先让三条都成功，确认能到 SUCCESS：")
    show_task(e, "t3")

    print("\n  换个场景：B 彻底失败（把 max_retry 用完）")
    e2 = Engine()
    e2.create("t4", ["文生图", "图生视频A", "图生视频B"],
              branches=["main", "a", "b"], max_retry=0)
    e2.claim_stage("t4", 0, "w0"); e2.finish_stage("t4", 0, ok=True)
    e2.claim_stage("t4", 1, "w1"); e2.finish_stage("t4", 1, ok=True)
    e2.claim_stage("t4", 2, "w2"); e2.finish_stage("t4", 2, ok=False, error="模型审核不通过")
    show_task(e2, "t4")
    derived = e2.derive_task_status("t4")
    print(f"\n  按当前聚合规则推出来 = {derived.value}")
    print("\n  ★ 这个结果是错的。A 分支的产物是好的、可交付的，")
    print("    直接判 FAILED 等于把已经花掉的钱和算力全扔了。")
    print("    这就是 PARTIAL 存在的理由：失败不总是全局的。")
    print("    正确规则应该是：按分支分组看，全成功=SUCCESS，")
    print("    全失败=FAILED，一部分成功=PARTIAL（并且要告诉用户哪部分成了）。")
    print("\n  → 这是留给你的改动题，见文档第 5 章练习 1。")

    # ---------- 收尾 ----------
    section("三条结论")
    print("  1. worker 领的是 Stage，不是 Task。")
    print("     失败落在 Stage 层，中间隔着「重试预算」和「worker 替换」两级缓冲，")
    print("     不会直接击穿到任务层。")
    print()
    print("  2. Task 的状态是派生的，不是维护的。")
    print("     Stage 是真数据，Task 是视图。两套真相必然不一致。")
    print()
    print("  3. Context 没有状态，它属于数据层。")
    print("     但它有一条必须遵守的规则：只能读自己之前阶段写的东西。")
    print("     否则重跑不可复现。")


if __name__ == "__main__":
    main()
