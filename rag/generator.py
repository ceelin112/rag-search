"""生成层:把检索到的片段 + 用户问题,组装成 Prompt 交给大模型。

这一步决定了答案"可不可信",三个要点:
1. 明确约束"只依据资料回答",抑制模型自由发挥(幻觉的最大来源)
2. 要求标注 [1][2] 引用编号,让用户能点开核对 —— 这是 RAG 相对纯 LLM 的核心价值
3. 资料里找不到答案时,必须说"不知道",而不是编一个像样的答案

支持两种后端:
- DeepSeek:走 OpenAI 兼容接口,用 langchain-openai 的 ChatOpenAI
- 百炼通义:用 langchain-community 的 ChatTongyi
两者对外只暴露 invoke / stream,上层不关心用的是哪家。
"""

from __future__ import annotations

from collections.abc import Iterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from .config import Settings
from .retriever_types import Hit

SYSTEM_PROMPT = """你是一个严谨的知识库问答助手。请遵守以下规则:

1. 只使用【参考资料】中的信息回答,不要引入资料之外的知识,也不要凭常识推测。
2. 每个结论后面用 [编号] 标注来源,编号对应参考资料前的序号,可以多个,如 [1][3]。
3. 如果参考资料不足以回答问题,直接回答"根据已有资料无法回答该问题",并说明缺少什么信息。
4. 用简体中文回答,结构清晰。简单问题直接作答,复杂问题分点说明。
5. 不要复述问题,不要写"根据您提供的资料"这类客套开场。"""

USER_TEMPLATE = """【参考资料】
{context}

【问题】
{question}"""


def build_context(hits: list[Hit], max_chars: int = 6000) -> str:
    """把检索结果拼成带编号的上下文。

    编号从 1 开始,和模型输出的 [1] 一一对应,前端据此渲染可点击的来源卡片。
    超过 max_chars 就截断,防止超出模型上下文窗口导致报错或效果劣化。
    """
    blocks: list[str] = []
    used = 0
    for i, hit in enumerate(hits, start=1):
        header = f"[{i}] 来源:{hit.cite()}"
        block = f"{header}\n{hit.text.strip()}"
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


class Generator:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", USER_TEMPLATE),
            ]
        )

    def _llm(self, streaming: bool = True):
        """按配置创建对话模型实例。

        两家 SDK 的参数名差异都在这一个函数里消化,不污染业务代码:
        - ChatTongyi 的模型参数叫 model_name(不是 model)
        - 温度这类参数在 ChatTongyi 里要走 model_kwargs
        """
        if self.settings.llm_provider == "deepseek":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=self.settings.llm_model,
                api_key=self.settings.deepseek_api_key,
                base_url=self.settings.deepseek_base_url,
                temperature=self.settings.temperature,
                streaming=streaming,
            )

        from langchain_community.chat_models.tongyi import ChatTongyi

        return ChatTongyi(
            model_name=self.settings.llm_model,
            dashscope_api_key=self.settings.dashscope_api_key,
            streaming=streaming,
            model_kwargs={"temperature": self.settings.temperature},
        )

    def _require_llm(self) -> None:
        if not self.settings.can_generate:
            key_name = (
                "DEEPSEEK_API_KEY"
                if self.settings.llm_provider == "deepseek"
                else "DASHSCOPE_API_KEY"
            )
            raise RuntimeError(
                f"未配置 {key_name},无法调用大模型。请在 .env 中填入后重试。"
            )

    def stream(self, question: str, hits: list[Hit]) -> Iterator[str]:
        """流式生成:模型吐一个字,前端显示一个字,首字延迟从几秒降到几百毫秒。"""
        self._require_llm()
        context = build_context(hits, self.settings.max_context_chars)
        chain = self.prompt | self._llm(streaming=True)
        for chunk in chain.stream({"context": context, "question": question}):
            text = chunk.content
            if text:
                yield text if isinstance(text, str) else str(text)

    def invoke(self, question: str, hits: list[Hit]) -> str:
        """非流式版本,评测脚本和命令行调试用。"""
        self._require_llm()
        context = build_context(hits, self.settings.max_context_chars)
        chain = self.prompt | self._llm(streaming=False)
        return chain.invoke({"context": context, "question": question}).content

    def rewrite_query(self, question: str, history: list[dict]) -> str:
        """多轮对话的查询改写。

        用户追问"那它的价格呢"时,这句话单独拿去做检索是废的 —— 没有主语。
        这里让模型结合上文把问题补全成"XX 产品的价格是多少",再拿去检索。
        只改问题、不改回答,所以即使改写失败也不影响主流程。
        """
        if not self.settings.can_generate or not history:
            return question
        recent = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:])
        messages = [
            SystemMessage(
                content=(
                    "把用户的最新问题改写成一个不依赖上下文、可以独立检索的完整问题。"
                    "只输出改写后的问题本身,不要任何解释。如果原问题已经完整,原样输出。"
                )
            ),
            HumanMessage(content=f"对话历史:\n{recent}\n\n最新问题:{question}"),
        ]
        try:
            result = self._llm(streaming=False).invoke(messages)
            rewritten = (result.content or "").strip()
            return rewritten or question
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 查询改写失败,使用原问题: {exc}")
            return question


__all__ = ["Generator", "build_context", "SYSTEM_PROMPT", "AIMessage"]
