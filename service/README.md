# service —— 客服工单 Agent（RAG + MySQL + Redis）

一条真实链路，把数据库和缓存的常见工程问题全串起来：

```
用户提问
   ↓
Agent（ReAct 循环，最多 6 步）
   ├─ 限流（Redis 滑动窗口）
   ├─ get_order      → Redis 缓存 → MySQL（穿透/击穿/雪崩都在这）
   ├─ search_kb      → 你的 RAG 管线（向量 + BM25 + 重排）
   ├─ create_ticket  → 幂等（Redis SETNX）+ 事务（MySQL 两表）
   └─ 每次调用 → tool_calls 表（可观测性）
```

## 三步跑起来

```bash
# ① 第一次：建库建表（只需要一次，按提示输入 MySQL 密码）
mysql -u root -p -h 127.0.0.1 --default-character-set=utf8mb4 < service/schema.sql

# ② 造 5 万条测试数据（约 3 秒）
.venv\Scripts\python.exe -m service.seed

# ③ 看四个演示
.venv\Scripts\python.exe -m service.run_demo all
```

## 六个实验（每个都能跑出对比数字）

```bash
.venv\Scripts\python.exe -m service.labs.lab1_cache         # 穿透 / 击穿 / 雪崩
.venv\Scripts\python.exe -m service.labs.lab2_lock          # 互斥 / 过期 / 误删
.venv\Scripts\python.exe -m service.labs.lab3_ratelimit     # 固定窗口的边界漏洞
.venv\Scripts\python.exe -m service.labs.lab4_optimistic    # 三种并发更新正面对比
.venv\Scripts\python.exe -m service.labs.lab5_index         # EXPLAIN 五连 + 深分页
.venv\Scripts\python.exe -m service.labs.lab6_consistency   # 缓存和数据库的一致性
```

## 文件职责

| 文件 | 只负责 |
|---|---|
| `config.py` | 连接参数 |
| `db.py` | 连接池 + 事务边界 |
| `cache.py` | 缓存 / 锁 / 限流 / 幂等 / 会话 |
| `repo.py` | 所有 SQL（改索引只改这里） |
| `tools.py` | Agent 能调的五个工具 |
| `agent.py` | ReAct 循环（真模型 + 剧本模式） |
| `schema.sql` | 表结构与每个索引的用途 |
| `labs/` | 六个可跑的对比实验 |
