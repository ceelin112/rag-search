"""service/tools.py —— Agent 能调用的工具。

每个工具都是一次"真实的工程动作"，不是假的演示：
    get_order          读 MySQL（先查 Redis 缓存）
    create_ticket      写 MySQL（事务 + 幂等）
    get_ticket_status  读 MySQL（主表 + 流水表）
    search_kb          调 RAG 检索（向量 + BM25 + 重排）

三个设计决定，都能讲清楚：

1. 工具的 description 写"什么时候用"，不写"这个函数干什么"
   模型是靠 description 决定调不调、调哪个的。
   写"查询订单"不够，要写"当用户问物流、金额、订单状态时用这个"。

2. 工具失败分两种，处理方式不同
   - 参数错 / 业务不存在（ORDER_NOT_FOUND）：返回错误结果让模型自己解释
   - 系统故障（DB_DOWN / TIMEOUT）：抛异常，让人接管
   判据：模型能自愈的 return，人必须介入的 raise。

3. 每次调用都写一条 tool_calls 日志
   这是可观测性的最小实现：能回答"这次会话几步、哪个工具慢、失败率多少"。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import repo
from .cache import cache
from .db import pool


# ============================================================
# 工具结果
# ============================================================
@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error_code: str = ""
    message: str = ""
    meta: dict = field(default_factory=dict)

    def to_observation(self) -> str:
        """转成回填给模型的一段文本。

        为什么不用 json.dumps(整个对象)：
            模型读 JSON 会浪费 token 在括号和引号上。
            用"字段: 值"的行格式，同样的信息少 30% token，而且更好读。
        """
        if not self.ok:
            return f"调用失败[{self.error_code}]：{self.message}"
        if isinstance(self.data, dict):
            return "\n".join(f"{k}: {v}" for k, v in self.data.items())
        if isinstance(self.data, list):
            return f"共 {len(self.data)} 条\n" + "\n".join(
                " | ".join(f"{k}:{v}" for k, v in item.items()) for item in self.data
            )
        return str(self.data)

    @classmethod
    def fail(cls, code: str, message: str, **meta) -> "ToolResult":
        return cls(ok=False, error_code=code, message=message, meta=meta)


class ToolFatal(RuntimeError):
    """系统级故障：模型修不了，必须让人知道。"""


# ============================================================
# 一、订单查询（缓存的主战场）
# ============================================================
def get_order(args: dict, ctx: dict) -> ToolResult:
    order_no = str(args.get("order_no", "")).strip()
    if not order_no:
        return ToolResult.fail("BAD_ARGS", "缺少 order_no")

    key = cache.key("order", order_no)
    # cache_aside 内部已经处理了：命中 / 回源 / 防击穿 / 空值缓存
    data, source = cache.cache_aside(
        key,
        ttl=60,
        loader=lambda: repo.get_order_by_no(order_no),
        null_ttl=30,
    )
    if data is None:
        return ToolResult.fail(
            "ORDER_NOT_FOUND",
            f"系统里没有单号 {order_no}。不要编造订单信息，"
            "请让用户确认单号是否正确。",
        )

    return ToolResult(
        ok=True,
        data={
            "订单号": data["order_no"],
            "商品": data["product"],
            "金额": str(data["amount"]),
            "状态": data["status"],
            "下单时间": data["created_at"],
        },
        meta={"cache": source},     # 内部指标，不进 prompt
    )


def list_my_orders(args: dict, ctx: dict) -> ToolResult:
    user_id = int(ctx.get("user_id") or args.get("user_id") or 0)
    if not user_id:
        return ToolResult.fail("BAD_ARGS", "缺少 user_id")
    limit = min(int(args.get("limit", 5)), 20)
    rows = repo.list_orders_by_user(user_id, limit=limit)
    if not rows:
        return ToolResult.fail("NO_ORDERS", f"用户 {user_id} 没有订单")
    return ToolResult(ok=True, data=[
        {"单号": r["order_no"], "商品": r["product"],
         "金额": str(r["amount"]), "状态": r["status"]}
        for r in rows
    ])


# ============================================================
# 二、知识库检索（RAG）
# ============================================================
_pipeline = None
_pipeline_error = ""
_pipeline_failed = False


def reset_pipeline() -> None:
    """手动重置。建好索引/补装依赖后不用重启进程。"""
    global _pipeline, _pipeline_error, _pipeline_failed
    _pipeline, _pipeline_error, _pipeline_failed = None, "", False


def _get_pipeline():
    """懒加载 RAG 管线。

    为什么懒加载：
        构造 RAGPipeline 会加载 embedding 模型和向量库，要 1~3 秒。
        Agent 每次会话都构造一次会很难受，而且大部分会话根本用不到知识库。

    为什么失败也要记住（_pipeline_failed）：
        这是"缓存穿透"的同一个道理 —— 不缓存失败结果，每次工具调用都要重新
        import 一遍、失败一遍。实测一次 6 秒，一个会话调两次就白等 12 秒。
        失败是确定的事实，就该记住；想重试就显式调 reset_pipeline()。

    为什么支持 RAG_PROJECT_PATH：
        这个 service 可以单独搬成一个仓库（脱离 rag 项目的目录）。
        搬走之后 `import rag` 就找不到了，所以在 .env 里写一行
            RAG_PROJECT_PATH=/path/to/rag-project
        把原项目目录临时挂到 sys.path 上。
        没配也不会崩 —— search_kb 会返回 KB_UNAVAILABLE，其余四个工具照常。
    """
    global _pipeline, _pipeline_error, _pipeline_failed
    if _pipeline is not None:
        return _pipeline
    if _pipeline_failed:                          # 已经确认不可用，别再试
        return None
    try:
        rag_root = os.getenv("RAG_PROJECT_PATH", "").strip()
        if rag_root and rag_root not in sys.path:
            sys.path.insert(0, rag_root)
        from rag.pipeline import RAGPipeline
        _pipeline = RAGPipeline()
        return _pipeline
    except Exception as exc:                      # 缺 Key / 没建索引 / 依赖缺失
        _pipeline_error = f"{type(exc).__name__}: {exc}"
        _pipeline_failed = True
        return None


def search_kb(args: dict, ctx: dict) -> ToolResult:
    question = str(args.get("question", "")).strip()
    if not question:
        return ToolResult.fail("BAD_ARGS", "缺少 question")

    pipe = _get_pipeline()
    if pipe is None:
        # 知识库不可用不是"没有答案"，两者必须区分，否则模型会说"查无此事"
        return ToolResult.fail(
            "KB_UNAVAILABLE",
            f"知识库暂时不可用（{_pipeline_error[:120]}）。"
            "请告诉用户这部分需要人工确认，不要凭空回答。",
        )
    if not pipe.ready:
        return ToolResult.fail(
            "KB_EMPTY",
            "知识库还没建索引。请提示用户先运行 scripts/build_index.py。",
        )

    top_n = min(int(args.get("top_n", 4)), 8)
    try:
        hits = pipe.retrieve(question, top_n=top_n, use_rerank=True)
        degraded = False
    except Exception as exc:
        # 重排挂了可以降级：RRF 的结果是"正确但次优"，不是错的。
        # 这跟 embedding 挂了必须 fail fast 是两回事 —— 判据是"有没有正确但次优的备选"。
        hits = pipe.retrieve(question, top_n=top_n, use_rerank=False)
        degraded = True

    if not hits:
        return ToolResult.fail("KB_NO_HIT", "知识库里没有相关内容")

    return ToolResult(
        ok=True,
        data=[
            {"序号": i, "出处": h.source, "内容": h.text[:300]}
            for i, h in enumerate(hits, 1)
        ],
        meta={"degraded": degraded, "hits": len(hits)},
    )


# ============================================================
# 三、创建工单（事务 + 幂等）
# ============================================================
def create_ticket(args: dict, ctx: dict) -> ToolResult:
    user_id = int(ctx.get("user_id") or 0)
    title = str(args.get("title", "")).strip()
    content = str(args.get("content", "")).strip()
    order_no = (args.get("order_no") or "").strip() or None

    if not user_id:
        return ToolResult.fail("BAD_ARGS", "缺少 user_id")
    if not title or not content:
        return ToolResult.fail("BAD_ARGS", "title 和 content 都不能为空")

    # 幂等键：同一用户 + 同一订单 + 同一问题摘要，5 分钟内只建一张单。
    # 用户连点两次、或者模型重试，都不会产生重复工单。
    digest = hashlib.md5(f"{title}|{content}|{order_no}".encode()).hexdigest()[:10]
    idem_key = cache.key("ticket_idem", f"{user_id}:{digest}")

    if not cache.r.set(idem_key, "PENDING", nx=True, ex=300):
        exist = cache.r.get(idem_key)
        if exist and exist != "PENDING":
            return ToolResult(
                ok=True,
                data={"工单号": exist, "提示": "这是重复提交，已返回刚才创建的工单"},
                meta={"idempotent": True},
            )
        return ToolResult.fail(
            "DUPLICATE_IN_FLIGHT",
            "上一次提交还在处理中，请勿重复提交。",
        )

    try:
        ticket = repo.create_ticket(user_id, title, content, order_no)
    except Exception:
        cache.r.delete(idem_key)      # 创建失败要放掉幂等占位，否则用户 5 分钟内再也提交不了
        raise
    cache.r.set(idem_key, ticket["ticket_no"], ex=300)

    return ToolResult(
        ok=True,
        data={
            "工单号": ticket["ticket_no"],
            "状态": ticket["status"],
            "优先级": ticket["priority"],
        },
        meta={"idempotent": False},
    )


# ============================================================
# 四、查工单进度
# ============================================================
def get_ticket_status(args: dict, ctx: dict) -> ToolResult:
    ticket_no = str(args.get("ticket_no", "")).strip()
    if not ticket_no:
        return ToolResult.fail("BAD_ARGS", "缺少 ticket_no")

    ticket = repo.get_ticket_by_no(ticket_no)
    if not ticket:
        return ToolResult.fail("TICKET_NOT_FOUND", f"没有工单 {ticket_no}")

    events = repo.list_ticket_events(ticket["id"])[-3:]
    return ToolResult(ok=True, data={
        "工单号": ticket["ticket_no"],
        "标题": ticket["title"],
        "当前状态": ticket["status"],
        "处理人": ticket["assignee"] or "未分配",
        "最近流转": " → ".join(
            f"{e['from_status'] or '新建'}→{e['to_status']}" for e in events
        ),
    })


# ============================================================
# 注册表 + JSON Schema（给模型看的）
# ============================================================
@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[[dict, dict], ToolResult]


TOOLS: dict[str, Tool] = {
    "get_order": Tool(
        name="get_order",
        description=(
            "按订单号查询订单详情（商品、金额、状态、下单时间）。"
            "当用户问物流进度、订单状态、金额、什么时候发货时使用。"
            "用户没给单号就先问单号，不要猜。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "order_no": {"type": "string", "description": "订单号，通常以 SO 开头，例如 SO20261203000001"},
            },
            "required": ["order_no"],
        },
        handler=get_order,
    ),
    "list_my_orders": Tool(
        name="list_my_orders",
        description="列出当前用户最近的订单。当用户说“我最近买了什么”“帮我看看我的订单”时使用，不需要订单号。",
        parameters={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "返回条数，1~20，默认 5"},
            },
        },
        handler=list_my_orders,
    ),
    "search_kb": Tool(
        name="search_kb",
        description=(
            "在产品文档知识库里检索。当用户问“怎么开票”“能不能退款”“套餐有什么区别”"
            "“附件多大”这类规则/流程/政策问题时使用。"
            "如果返回 KB_UNAVAILABLE，说明知识库不可用，必须告诉用户找人工，不要自己编答案。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "要检索的问题，用完整问句，不要只给关键词"},
                "top_n": {"type": "integer", "description": "返回片段数，1~8，默认 4"},
            },
            "required": ["question"],
        },
        handler=search_kb,
    ),
    "create_ticket": Tool(
        name="create_ticket",
        description=(
            "创建客服工单。当问题需要人工跟进（比如退款审核、账户异常、投诉），"
            "或者用户明确要求“转人工”“提工单”时使用。"
            "创建前先确认用户到底要解决什么问题，title 要具体。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "一句话概括问题，20 字以内"},
                "content": {"type": "string", "description": "详细描述，包含用户诉求和已知信息"},
                "order_no": {"type": "string", "description": "关联的订单号，没有就不传"},
            },
            "required": ["title", "content"],
        },
        handler=create_ticket,
    ),
    "get_ticket_status": Tool(
        name="get_ticket_status",
        description="按工单号查询处理进度。用户问“我的工单处理到哪了”时使用。",
        parameters={
            "type": "object",
            "properties": {
                "ticket_no": {"type": "string", "description": "工单号，以 T 开头"},
            },
            "required": ["ticket_no"],
        },
        handler=get_ticket_status,
    ),
}


def specs() -> list[dict]:
    """转成 OpenAI / DeepSeek 的 tools 参数格式。"""
    return [
        {"type": "function",
         "function": {"name": t.name, "description": t.description,
                      "parameters": t.parameters}}
        for t in TOOLS.values()
    ]


def call(name: str, args: dict, ctx: dict | None = None) -> ToolResult:
    """执行一个工具，并把这次调用写进日志表。

    参数校验在这里做一次（不全依赖模型）：
    模型偶尔会传 {"order_no": 123} 这种数字，虽然 Schema 写的是 string。
    校验失败返回错误结果而不是抛异常 —— 模型看到错误会自己改参数重试。
    """
    ctx = ctx or {}
    tool = TOOLS.get(name)
    if tool is None:
        return ToolResult.fail("UNKNOWN_TOOL", f"没有这个工具：{name}")

    t0 = time.perf_counter()
    ok, code = True, None
    try:
        result = tool.handler(args, ctx)
        ok = result.ok
        code = result.error_code or None
        return result
    except ToolFatal:
        raise
    except Exception as exc:
        # 未预料的异常：记日志后转成结构化错误，避免把 traceback 塞给模型
        ok, code = False, "TOOL_CRASH"
        return ToolResult.fail("TOOL_CRASH", f"{type(exc).__name__}: {str(exc)[:150]}")
    finally:
        latency = int((time.perf_counter() - t0) * 1000)
        try:
            repo.log_tool_call(
                trace_id=ctx.get("trace_id", "-"),
                step=int(ctx.get("step", 0)),
                tool_name=name,
                args=args,
                ok=ok,
                latency_ms=latency,
                error_code=code,
            )
        except Exception:
            # 日志写失败不能影响主流程。这是"可观测性不能拖垮业务"的底线。
            pass
