"""service/agent.py —— 手写 ReAct 循环。

为什么不用现成框架：
    这个文件只有 150 行，但把 Agent 的全部本质都摊开了：
    一次模型调用 → 有 tool_calls 就执行 → 结果原样回填 → 再调模型 → 直到不再调工具。

    用框架也能跑，但常见的问题是"循环怎么终止的""多个 tool_call 顺序怎么保证"
    "工具报错了模型怎么知道"，只有自己写过才答得出来。

两种 brain：
    LLMBrain       真模型（DeepSeek），演示"模型自己决定调什么"
    ScriptedBrain  写死的剧本，用于离线演示和回归测试（不花钱、不需要网）
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from . import repo, tools
from .cache import cache

SYSTEM_PROMPT = """你是某 SaaS 产品的客服助手。必须遵守：

1. 涉及订单事实（状态、金额、下单时间、物流），先调 get_order。不许凭印象回答。
2. 涉及规则、流程、政策（发票、退款、套餐、限制），先调 search_kb。
   回答只能来自检索结果，并注明出处（文档名）。
   检索不到就说"资料里没有相关内容"，不要用常识补。
3. 需要人工跟进的（退款审核、账户异常、投诉、用户要求转人工），调 create_ticket。
4. 工具返回失败时，如实告诉用户失败原因，并给出下一步建议。绝不编造。
5. 一次只解决一件事。用户问多个问题时，先解决第一个，再问是否继续。
6. 中文回答，不超过 150 字。"""


# ============================================================
# 数据结构
# ============================================================
@dataclass
class Decision:
    """模型这一步的决定。"""
    content: str | None = None
    tool_calls: list[dict] = field(default_factory=list)   # [{id, name, args}]


class Brain(Protocol):
    def decide(self, messages: list[dict]) -> Decision: ...


@dataclass
class Answer:
    text: str
    steps: int
    trace_id: str
    calls: list[dict] = field(default_factory=list)
    stopped_by: str = "model"       # model / max_steps / error

    def __str__(self) -> str:
        return self.text


# ============================================================
# 一、真模型
# ============================================================
class LLMBrain:
    def __init__(self, model: str | None = None):
        from openai import OpenAI
        key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise RuntimeError("没有 DEEPSEEK_API_KEY，无法使用真模型；请用 --scripted 模式")
        self.client = OpenAI(
            api_key=key,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )
        self.model = model or os.getenv("LLM_MODEL", "").strip() or "deepseek-chat"

    def decide(self, messages: list[dict]) -> Decision:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools.specs(),
            temperature=0.2,          # 客服场景要稳，不要发挥
            timeout=30,
        )
        msg = resp.choices[0].message
        calls = []
        for tc in (msg.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except ValueError:
                args = {}
            calls.append({"id": tc.id, "name": tc.function.name, "args": args})
        return Decision(content=msg.content, tool_calls=calls)


# ============================================================
# 二、剧本模式（离线演示 / 回归测试）
# ============================================================
class ScriptedBrain:
    """按预设剧本返回 tool_calls。

    它不是"假的 agent"——循环、工具执行、结果回填、日志全是真代码，
    只有"模型这一步想干什么"是写死的。这正是测试替身该做的事：
    只替换不可控的外部依赖（模型），其余全跑真逻辑。
    """

    def __init__(self, plan: list[dict], answer: str | Callable[[list[dict]], str]):
        self.plan = plan
        self._answer = answer

    def decide(self, messages: list[dict]) -> Decision:
        done = sum(1 for m in messages if m.get("role") == "tool")
        if done < len(self.plan):
            step = self.plan[done]
            return Decision(tool_calls=[{
                "id": f"call_{done + 1}",
                "name": step["tool"],
                "args": step.get("args", {}),
            }])
        text = self._answer(messages) if callable(self._answer) else self._answer
        return Decision(content=text)


# ============================================================
# 三、循环本体
# ============================================================
class Agent:
    def __init__(self, brain: Brain, max_steps: int = 6,
                 rate_limit: tuple[int, int] | None = (20, 60)):
        self.brain = brain
        self.max_steps = max_steps
        # (次数, 秒)：每个用户 60 秒最多 20 次会话请求
        self.rate_limit = rate_limit

    def run(self, user_input: str, user_id: int = 1,
            session_id: str | None = None) -> Answer:
        trace_id = uuid.uuid4().hex[:16]
        session_id = session_id or f"u{user_id}"

        # ---- 入口限流：先花 1 次 Redis 往返，挡掉超量请求 ----
        if self.rate_limit:
            allowed, count, retry_after = cache.rate_limit(
                f"agent:u{user_id}", self.rate_limit[0], self.rate_limit[1] * 1000
            )
            if not allowed:
                return Answer(
                    text=f"请求太频繁（{count}/{self.rate_limit[0]}），请 {retry_after // 1000 + 1} 秒后再试。",
                    steps=0, trace_id=trace_id, stopped_by="rate_limited",
                )

        # ---- 拼上下文：system + Redis 里的历史 + 本轮输入 ----
        history = cache.session_get(session_id)
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [{"role": m["role"], "content": m["content"]} for m in history]
        messages.append({"role": "user", "content": user_input})

        calls: list[dict] = []
        answer_text, stopped_by = "", "max_steps"

        for step in range(1, self.max_steps + 1):
            decision = self.brain.decide(messages)

            if not decision.tool_calls:
                answer_text = decision.content or ""
                stopped_by = "model"
                break

            # ★ 关键：assistant 的 tool_calls 必须"原样"回填。
            #   少了 id 或改了 arguments，下一轮请求会被 API 拒绝，
            #   或者模型认不出哪个结果对应哪个调用。
            messages.append({
                "role": "assistant",
                "content": decision.content,
                "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"],
                                  "arguments": json.dumps(c["args"], ensure_ascii=False)}}
                    for c in decision.tool_calls
                ],
            })

            for call in decision.tool_calls:
                result = tools.call(
                    call["name"], call["args"],
                    {"trace_id": trace_id, "step": step, "user_id": user_id},
                )
                calls.append({
                    "step": step, "tool": call["name"], "args": call["args"],
                    "ok": result.ok, "code": result.error_code,
                    "cache": result.meta.get("cache"),
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": result.to_observation(),
                })

        # ---- 落会话（只存人话，不存 tool 消息：省 token，模型也不需要历史工具结果）----
        cache.session_append(session_id, "user", user_input)
        if answer_text:
            cache.session_append(session_id, "assistant", answer_text)

        return Answer(text=answer_text, steps=step, trace_id=trace_id,
                      calls=calls, stopped_by=stopped_by)


# ============================================================
# 四、三个现成剧本（run_demo.py 用）
# ============================================================
def scripted_order_agent(order_no: str) -> Agent:
    return Agent(ScriptedBrain(
        plan=[{"tool": "get_order", "args": {"order_no": order_no}}],
        answer="您的订单已发货，预计 2~3 天送达。如果超过 5 天还没收到，我可以帮您转人工核实。",
    ), max_steps=4)


def scripted_kb_agent(question: str, answer: str) -> Agent:
    return Agent(ScriptedBrain(
        plan=[{"tool": "search_kb", "args": {"question": question}}],
        answer=answer,
    ), max_steps=4)


def scripted_ticket_agent(order_no: str, title: str, content: str) -> Agent:
    return Agent(ScriptedBrain(
        plan=[
            {"tool": "get_order", "args": {"order_no": order_no}},
            {"tool": "create_ticket",
             "args": {"title": title, "content": content, "order_no": order_no}},
        ],
        answer="已经帮您建好工单，客服会在 24 小时内联系您。可以凭工单号查询进度。",
    ), max_steps=5)
