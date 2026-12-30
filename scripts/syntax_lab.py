"""语法实验室:把项目里最绕的几行代码拆出来,单独跑给你看。

用法(在项目根目录):
    .venv\\Scripts\\python.exe scripts\\syntax_lab.py

它不 import 项目里的任何模块,只用标准库。
哪段没看懂,就把那段复制出来改一改,再跑一次。
"""

import os
from dataclasses import dataclass, field


def line(title: str) -> None:
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


# ---------------------------------------------------------------
# 实验 1:@ 符号到底是什么
# ---------------------------------------------------------------
def exp1_decorator() -> None:
    line("实验 1:@ 不是魔法,只是『把函数塞进另一个函数』")

    def add_exclaim(func):
        """接收一个函数,返回一个新函数。就这么简单。"""
        def wrapper():
            return func() + "!!!"
        return wrapper

    def hello():
        return "你好"

    # ---- 写法 A:手动套 ----
    hello_a = add_exclaim(hello)
    print("写法 A 手动套 ->", hello_a())

    # ---- 写法 B:用 @ 套 ----
    @add_exclaim
    def hello2():
        return "你好"

    print("写法 B 用 @   ->", hello2())

    print()
    print("结论:两种写法完全等价。")
    print("      @add_exclaim 写在 hello2 上面,")
    print("      等于 hello2 = add_exclaim(hello2)")


# ---------------------------------------------------------------
# 实验 2:不用 dataclass,手写得写多少
# ---------------------------------------------------------------
def exp2_manual_class() -> None:
    line("实验 2:如果不用 @dataclass,你得自己写这些")

    class ManualSettings:
        def __init__(self, provider="deepseek", model="deepseek-chat", chunk=500):
            self.provider = provider
            self.model = model
            self.chunk = chunk

        def __repr__(self):
            return f"ManualSettings(provider={self.provider!r}, model={self.model!r})"

        def __eq__(self, other):
            if not isinstance(other, ManualSettings):
                return NotImplemented
            return (self.provider, self.model, self.chunk) == (
                other.provider, other.model, other.chunk)

    a = ManualSettings()
    b = ManualSettings(chunk=800)
    print("手写版 a =", a)
    print("手写版 b =", b)
    print("a == 另一个同参数的:", a == ManualSettings())

    @dataclass
    class AutoSettings:
        provider: str = "deepseek"
        model: str = "deepseek-chat"
        chunk: int = 500

    print()
    print("@dataclass 版 a =", AutoSettings())
    print("@dataclass 版 b =", AutoSettings(chunk=800))
    print("a == 同参数的:", AutoSettings() == AutoSettings())
    print()
    print("结论:两者功能一模一样,但自动版只写了 3 行字段声明。")
    print("      @dataclass 读你的『字段声明』,自动补上 __init__ / __repr__ / __eq__。")


# ---------------------------------------------------------------
# 实验 3:直接赋值 vs default_factory —— 求值时机
# ---------------------------------------------------------------
def exp3_timing() -> None:
    line("实验 3:全项目最容易看错的一行 —— 求值时机")

    os.environ["LAB_KEY"] = "第一次的值"

    # 写法 A:直接赋值。这行在『class 定义时』就执行完了。
    class DirectValue:
        value = os.getenv("LAB_KEY")

    # 写法 B:交给 default_factory。它只记下『怎么算』,这一步还没算。
    @dataclass
    class FactoryValue:
        value: str = field(default_factory=lambda: os.getenv("LAB_KEY"))

    print("A 类刚定义完,A.value =", DirectValue.value)
    print("(注意:此刻 os.getenv 已经被调用过一次了)")
    print()

    os.environ["LAB_KEY"] = "改过的值"
    print(">>> 现在把环境变量改成:", os.environ["LAB_KEY"])
    print()
    print("重新创建对象:")
    print("  DirectValue().value  =", DirectValue().value, "  <-- 冻住了,还是旧值")
    print("  FactoryValue().value =", FactoryValue().value, "  <-- 现算的,拿到新值")
    print()
    print("结论:")
    print("  value = os.getenv(...)              在『class 那一行』算一次,之后永不更新")
    print("  value = field(default_factory=函数) 在『每次创建对象』时才算")
    print()
    print("本项目要的是后者:每次 get_settings() 都重新读 .env。")

    # ---- 附赠:证明 factory 每次实例化都被调用 ----
    line("实验 3.5:factory 到底被调了几次")
    counter = {"n": 0}

    def counting_factory() -> int:
        counter["n"] += 1
        print(f"    >>> factory 第 {counter['n']} 次被调用")
        return counter["n"]

    @dataclass
    class Counted:
        x: int = field(default_factory=counting_factory)

    print("创建第 1 个对象:")
    Counted()
    print("创建第 2 个对象:")
    Counted()
    print("创建第 3 个对象:")
    Counted()
    print(f"  -> factory 共被调 {counter['n']} 次,等于实例化了 {counter['n']} 个对象。")


# ---------------------------------------------------------------
# 实验 4:lambda 是什么,为什么必须包一层
# ---------------------------------------------------------------
def exp4_lambda() -> None:
    line("实验 4:lambda = 没有名字的一次性小函数")

    def named(key: str) -> str:
        return key.upper()

    unnamed = lambda key: key.upper()

    print("有名字的 def ->", named("abc"))
    print("lambda       ->", unnamed("abc"))
    print("行为完全相同。lambda 只是省掉了 def 那两行。")
    print()

    line("实验 4.5:传『函数本身』还是传『调用结果』")

    def read_config() -> str:
        print("    >>> read_config() 被调用了")
        return "deepseek"

    print("写 read_config    (不带括号) ->", read_config)
    print("写 read_config()  (带括号)   ->", read_config())
    print()
    print("field(default_factory=read_config)   <-- 传函数本身,dataclass 稍后自己调")
    print("field(default_factory=read_config()) <-- 传的是结果,时机提前到类定义那一刻")
    print()
    print("所以 config.py 里必须包一层 lambda:")
    print("    field(default_factory=lambda: _env_str('LLM_PROVIDER', 'deepseek'))")
    print("等价于先定义一个小函数再传进去:")
    print("    def _临时() -> str:")
    print("        return _env_str('LLM_PROVIDER', 'deepseek')")
    print("    field(default_factory=_临时)")
    print()
    print("lambda 的意义:省掉这个只出现一次的小函数名。")


# ---------------------------------------------------------------
# 实验 5:@property 的效果
# ---------------------------------------------------------------
def exp5_property() -> None:
    line("实验 5:@property 只做一件事:去掉调用时的括号")

    class PlainMethod:
        def can_generate(self) -> bool:
            return True

    class PropertyAttr:
        @property
        def can_generate(self) -> bool:
            return True

    a, b = PlainMethod(), PropertyAttr()
    print("普通方法  a.can_generate() =", a.can_generate())
    print("属性      b.can_generate   =", b.can_generate, "  <-- 不用括号")
    try:
        b.can_generate()
    except TypeError as e:
        print("属性加括号 b.can_generate()  ->", e)
    print()
    print("它内部不存值,每次读都重新执行函数:")
    print("  属性版实例的 __dict__ =", b.__dict__, "  <-- 空的")
    print()
    print("所以 settings.can_generate 每次都重新看 Key 有没有填。")
    print("改了 Key 它立刻跟着变,不需要手动同步。")


def main() -> None:
    exp1_decorator()
    exp2_manual_class()
    exp3_timing()
    exp4_lambda()
    exp5_property()
    print()
    print("=" * 60)
    print("跑完了。")
    print("=" * 60)


if __name__ == "__main__":
    main()
