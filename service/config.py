"""service/config.py —— 数据库与缓存配置。

优先级：环境变量(.env) > 这里的默认值。
默认值对应本地开发用的 MySQL / Redis（账号 app/app123），所以不改任何东西也能跑。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)   # 不覆盖已有环境变量


def _s(key: str, default: str) -> str:
    return os.getenv(key, "").strip() or default


def _i(key: str, default: int) -> int:
    raw = os.getenv(key, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass
class DBConfig:
    host: str = field(default_factory=lambda: _s("MYSQL_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _i("MYSQL_PORT", 3306))
    user: str = field(default_factory=lambda: _s("MYSQL_USER", "app"))
    password: str = field(default_factory=lambda: _s("MYSQL_PASSWORD", "app123"))
    database: str = field(default_factory=lambda: _s("MYSQL_DB", "rag_ops"))
    charset: str = "utf8mb4"
    # 池大小不是越大越好：每个连接占一个 MySQL 线程 + 内存，
    # 8~16 对单机应用足够；真正的并发上限由 max_connections 和业务耗时决定。
    pool_size: int = field(default_factory=lambda: _i("MYSQL_POOL_SIZE", 8))
    connect_timeout: int = 5


@dataclass
class RedisConfig:
    host: str = field(default_factory=lambda: _s("REDIS_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _i("REDIS_PORT", 6379))
    db: int = field(default_factory=lambda: _i("REDIS_DB", 0))
    password: str = field(default_factory=lambda: _s("REDIS_PASSWORD", ""))
    # Redis 5.0 不支持 RESP3 的 HELLO 命令，必须显式指定 protocol=2
    protocol: int = 2
    socket_timeout: float = 3.0
    # key 统一前缀，避免和别的项目撞车（也是"命名空间"的实践）
    prefix: str = "ragops:"


DB = DBConfig()
CACHE = RedisConfig()
