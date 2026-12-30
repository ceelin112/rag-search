"""service/cache.py —— Redis 封装：缓存、锁、限流、幂等、会话。

Redis 在这个项目里不是"为了用而用"，每个能力都对应一个真实问题：

    能力            解决什么问题                      对应方法
    ------------------------------------------------------------------
    缓存            订单详情每次查库太慢              cache_aside()
    空值缓存        查一个不存在的单号，请求全打到库    cache_aside(null_ttl=)
    互斥重建        热点 key 过期瞬间，100 个请求同时回源 lock()
    分布式锁        同一订单不能两个客服同时处理        lock()
    限流            防止有人刷接口 / 控制模型调用成本     rate_limit()
    幂等            用户连点两次"提交工单"，只建一条      idempotent()
    会话记忆        多轮对话要记住上文                   session_*
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable

import redis

from .config import CACHE, RedisConfig

# 空值哨兵：缓存里存它表示"这个 key 确实不存在"，用来防穿透
NULL = {"__null__": True}

# 释放锁必须"比对 token 再删"，而且要比对+删除原子完成。
# 如果写成 if get(k)==token: delete(k)，两步之间锁可能已过期并被别人拿走，
# 你就会删掉别人的锁 —— 这是分布式锁最经典的 bug。
_LUA_UNLOCK = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
else
    return 0
end
"""

# 滑动窗口限流：ZSET 的 score 存毫秒时间戳，member 存唯一 id
_LUA_RATE = """
local key    = KEYS[1]
local now    = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit  = tonumber(ARGV[3])
local member = ARGV[4]
redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local n = redis.call('ZCARD', key)
if n >= limit then
    local first = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    return {0, n, tonumber(first[2])}
end
redis.call('ZADD', key, now, member)
redis.call('PEXPIRE', key, window)
return {1, n + 1, 0}
"""


class Cache:
    def __init__(self, cfg: RedisConfig | None = None):
        self.cfg = cfg or CACHE
        self.r = redis.Redis(
            host=self.cfg.host,
            port=self.cfg.port,
            db=self.cfg.db,
            password=self.cfg.password or None,
            decode_responses=True,
            protocol=self.cfg.protocol,       # Redis 5.0 只支持 RESP2
            socket_timeout=self.cfg.socket_timeout,
        )
        self._unlock = self.r.register_script(_LUA_UNLOCK)
        self._rate = self.r.register_script(_LUA_RATE)
        self.prefix = self.cfg.prefix

    def key(self, *parts: str) -> str:
        return self.prefix + ":".join(parts)

    def ping(self) -> bool:
        return bool(self.r.ping())

    # ---------------- 一、最基础的 JSON 读写 ----------------
    def set_json(self, key: str, value: Any, ttl: int) -> None:
        """写缓存并设过期时间。

        TTL 一定要给。不给 TTL 的缓存迟早会把内存吃满，
        而且数据一变旧版本永远不消失（这叫"缓存永不过期"的坑）。
        """
        self.r.set(key, json.dumps(value, ensure_ascii=False, default=str), ex=ttl)

    def get_json(self, key: str) -> tuple[bool, Any]:
        """返回 (是否命中, 值)。

        为什么要返回二元组而不是直接返回 None：
            "缓存里没有"和"缓存里存的就是空"是两件事。
            前者要回源查库，后者要直接返回"不存在"。分不清就会每次都穿到库里。
        """
        raw = self.r.get(key)
        if raw is None:
            return False, None
        value = json.loads(raw)
        if value == NULL:
            return True, None          # 命中，但值确实是空
        return True, value

    def delete(self, *keys: str) -> int:
        return self.r.delete(*keys) if keys else 0

    # ---------------- 二、Cache-Aside + 防穿透 + 防击穿 ----------------
    def cache_aside(
        self,
        key: str,
        ttl: int,
        loader: Callable[[], Any],
        *,
        null_ttl: int = 30,
        lock_ttl: int = 5,
        wait: float = 1.0,
    ) -> tuple[Any, str]:
        """标准的旁路缓存。返回 (数据, 来源)，来源用于统计命中率。

        流程：
            1. 读缓存，命中直接返回
            2. 没命中 → 抢锁 → 抢到的去查库并回填
            3. 没抢到锁 → 稍等一下再读缓存（别人大概率已经回填了）

        第 2、3 步就是"防击穿"：热点 key 过期的那一瞬间，
        如果 100 个请求同时回源，数据库会被打穿。加了锁只有一个去查，
        其余的等结果，代价是几十毫秒的延迟，换来数据库的命。
        """
        hit, value = self.get_json(key)
        if hit:
            return value, "hit"

        lock_key = self.key("lock", "rebuild", key)
        with self.lock(lock_key, ttl=lock_ttl, wait=wait) as got:
            if not got:
                # 没抢到锁：说明已经有人在重建了。短暂等待后再读一次。
                time.sleep(0.05)
                hit, value = self.get_json(key)
                if hit:
                    return value, "hit-after-wait"
                # 等不到就自己查（降级：宁可多查一次，也不能让请求失败）
                return loader(), "fallback"

            # 双重检查：可能在我抢锁的这一瞬间，别人已经写完了
            hit, value = self.get_json(key)
            if hit:
                return value, "hit-after-lock"

            value = loader()
            if value is None:
                # 防穿透：不存在的 key 也缓存，但 TTL 要短。
                # 否则有人拿随机单号刷接口，每个请求都会落到数据库。
                self.set_json(key, NULL, null_ttl)
            else:
                self.set_json(key, value, ttl)
            return value, "miss" if value is not None else "miss-null"

    # ---------------- 三、分布式锁 ----------------
    @contextmanager
    def lock(self, key: str, ttl: float = 10, wait: float = 0, token: str | None = None):
        """非阻塞/限时等待的互斥锁。yield 一个 bool 表示有没有抢到。

        三个参数各自的作用：
            ttl  —— 锁的自动过期时间。进程崩了锁不能永远不释放，否则死锁。
            wait —— 最多等多久。0 表示抢不到立刻返回 False（非阻塞）。
            token—— 锁的持有者凭证。释放时要比对，防止"删掉别人的锁"。

        为什么必须用 token + Lua：
            场景：A 拿到锁（ttl=3s），业务跑了 5s，锁自动过期，B 拿到锁。
            此时 A 跑完调 unlock —— 如果直接 DEL，就把 B 的锁删了。
            正确做法是"只删自己那把"：比对 token 相等才删，且比对+删除要原子。
        """
        token = token or uuid.uuid4().hex
        deadline = time.monotonic() + max(wait, 0)
        got = False

        while True:
            got = bool(self.r.set(key, token, nx=True, ex=max(int(ttl), 1)))
            if got or time.monotonic() >= deadline:
                break
            time.sleep(0.05)

        try:
            yield got
        finally:
            if got:
                self._unlock(keys=[key], args=[token])

    # ---------------- 四、限流 ----------------
    def rate_limit(self, identity: str, limit: int, window_ms: int) -> tuple[bool, int, int]:
        """滑动窗口限流。返回 (是否放行, 当前计数, 建议重试等待毫秒)。

        为什么不用 incr + expire 的固定窗口：
            固定窗口在边界会放过 2 倍流量。
            比如限制 100 次/分钟：第 59 秒来 100 次，第 61 秒又来 100 次，
            两个窗口分别都"没超限"，但实际 2 秒内过了 200 次。
            滑动窗口用 ZSET 记录每次请求的时间戳，任何时刻都只看"最近 60 秒"，
            边界问题是天然不存在的。
        """
        now_ms = int(time.time() * 1000)
        key = self.key("rl", identity)
        allowed, count, oldest = self._rate(
            keys=[key],
            args=[now_ms, window_ms, limit, f"{now_ms}-{uuid.uuid4().hex[:8]}"],
        )
        retry_after = 0 if allowed else max(0, window_ms - (now_ms - int(oldest)))
        return bool(allowed), int(count), int(retry_after)

    # ---------------- 五、幂等 ----------------
    def idempotent(self, key: str, ttl: int = 60) -> bool:
        """占位成功返回 True，说明是第一次；返回 False 说明重复提交。

        这是"防重复提交"最轻的方案：SET NX EX 本身是原子的，
        不需要先 GET 再 SET（那就有并发窗口了）。
        """
        return bool(self.r.set(self.key("idem", key), "1", nx=True, ex=ttl))

    # ---------------- 六、会话记忆 ----------------
    def session_append(self, sid: str, role: str, content: str,
                       ttl: int = 1800, keep: int = 20) -> None:
        """把一轮对话追加到 Redis List，只保留最近 keep 条。

        为什么用 List 不用 String：
            List 支持 RPUSH + LTRIM，天然是"滑动窗口"，
            不用每次读出来、拼字符串、再写回去（那样既慢又有并发问题）。
        """
        key = self.key("session", sid)
        pipe = self.r.pipeline()
        pipe.rpush(key, json.dumps({"role": role, "content": content}, ensure_ascii=False))
        pipe.ltrim(key, -keep, -1)
        pipe.expire(key, ttl)
        pipe.execute()

    def session_get(self, sid: str) -> list[dict]:
        raw = self.r.lrange(self.key("session", sid), 0, -1)
        return [json.loads(x) for x in raw]

    def session_clear(self, sid: str) -> None:
        self.r.delete(self.key("session", sid))

    # ---------------- 七、观测 ----------------
    def info(self) -> dict:
        data = self.r.info()
        hits = int(data.get("keyspace_hits", 0))
        misses = int(data.get("keyspace_misses", 0))
        total = hits + misses
        return {
            "version": data.get("redis_version"),
            "used_memory_human": data.get("used_memory_human"),
            "connected_clients": data.get("connected_clients"),
            "hit_rate": round(hits / total, 4) if total else 0.0,
            "keyspace_hits": hits,
            "keyspace_misses": misses,
        }


cache = Cache()
