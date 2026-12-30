"""service —— 客服工单 Agent：RAG + MySQL + Redis 的一条完整链路。

目录：
    config.py   配置（MySQL / Redis 地址）
    db.py       连接池 + 事务封装
    cache.py    缓存 / 锁 / 限流 / 幂等 / 会话
    repo.py     数据访问层（所有 SQL 在这里）
    tools.py    Agent 可调用的工具
    agent.py    ReAct 循环（真模型 / 脚本模式）
    seed.py     造测试数据
    labs/       五个可跑的对比实验
"""
