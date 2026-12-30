-- ============================================================
-- rag_ops：客服工单 Agent 的业务库
--
-- 用 root 执行一次：
--   dbs\mysql\bin\mysql.exe -u root -proot123 -h 127.0.0.1 --default-character-set=utf8mb4 < service/schema.sql
--
-- 设计原则：
--   1. 每张表都写清楚"哪个查询在用它"，没有查询支撑的索引一律不建
--   2. 时间统一 DATETIME(3)，毫秒精度（秒级精度会让并发判断出现 1 秒窗口）
--   3. 金额用 DECIMAL 不用 FLOAT（浮点会有 0.1+0.2 的问题）
--   4. 状态字段一律 VARCHAR 存大写枚举，不用数字（可读性 >> 省 4 字节）
-- ============================================================

CREATE DATABASE IF NOT EXISTS rag_ops
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_0900_ai_ci;

-- 应用账号只给这一个库的权限（最小权限原则）
-- 注意：这里写的是 'app'@'127.0.0.1' 和 'app'@'localhost'，与 my.ini 初始化时建的一致。
-- 如果写成 'app'@'%'，MySQL 会当成"要新建一个用户"，报 1410 错误。
GRANT ALL PRIVILEGES ON rag_ops.* TO 'app'@'127.0.0.1';
GRANT ALL PRIVILEGES ON rag_ops.* TO 'app'@'localhost';
FLUSH PRIVILEGES;

USE rag_ops;

-- ------------------------------------------------------------
-- 用户表：只为了让订单有归属，能演示"我的订单"这类查询
-- ------------------------------------------------------------
DROP TABLE IF EXISTS users;
CREATE TABLE users (
    id          BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    name        VARCHAR(32)     NOT NULL,
    phone       VARCHAR(20)     NOT NULL,
    created_at  DATETIME(3)     NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    PRIMARY KEY (id),
    UNIQUE KEY uk_phone (phone)          -- 手机号登录用；也是"唯一约束做幂等"的例子
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='用户';

-- ------------------------------------------------------------
-- 订单表：读多写少，是"缓存"和"索引"两个主题的主战场
-- ------------------------------------------------------------
DROP TABLE IF EXISTS orders;
CREATE TABLE orders (
    id          BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    order_no    VARCHAR(32)     NOT NULL COMMENT '业务单号，对外暴露的是它，不是自增 id',
    user_id     BIGINT UNSIGNED NOT NULL,
    product     VARCHAR(64)     NOT NULL,
    amount      DECIMAL(10,2)   NOT NULL,
    status      VARCHAR(16)     NOT NULL COMMENT 'PAID/SHIPPED/DELIVERED/CLOSED/REFUNDING',
    created_at  DATETIME(3)     NOT NULL,
    updated_at  DATETIME(3)     NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
    version     BIGINT UNSIGNED NOT NULL DEFAULT 0,
    PRIMARY KEY (id),

    -- ① 点查：WHERE order_no = ?
    --    唯一索引，既保证不重复，又让"按单号查"一次 B+ 树命中
    UNIQUE KEY uk_order_no (order_no),

    -- ② 我的订单列表：WHERE user_id = ? ORDER BY created_at DESC LIMIT 20
    --    等值字段在前、排序字段在后 —— 否则 ORDER BY 会退化成 filesort
    KEY idx_user_created (user_id, created_at),

    -- ③ 后台按状态捞单：WHERE status = ? ORDER BY created_at DESC LIMIT 20
    --    status 区分度低（只有 5 个值），单独建没用，必须带上排序字段
    KEY idx_status_created (status, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='订单';

-- ------------------------------------------------------------
-- 工单表：状态机 + 乐观锁，对应常见的任务状态机设计
-- ------------------------------------------------------------
DROP TABLE IF EXISTS tickets;
CREATE TABLE tickets (
    id          BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    ticket_no   VARCHAR(32)     NOT NULL,
    user_id     BIGINT UNSIGNED NOT NULL,
    order_no    VARCHAR(32)     NULL,
    title       VARCHAR(200)    NOT NULL,
    content     TEXT            NOT NULL,
    status      VARCHAR(16)     NOT NULL COMMENT 'OPEN/PROCESSING/RESOLVED/CLOSED',
    priority    TINYINT         NOT NULL DEFAULT 2 COMMENT '1高 2中 3低',
    assignee    VARCHAR(32)     NULL,
    version     BIGINT UNSIGNED NOT NULL DEFAULT 0,
    created_at  DATETIME(3)     NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    updated_at  DATETIME(3)     NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
    PRIMARY KEY (id),
    UNIQUE KEY uk_ticket_no (ticket_no),

    -- 我的工单：WHERE user_id = ? AND status = ? ORDER BY created_at DESC
    KEY idx_user_status (user_id, status, created_at),

    -- 客服工作台：WHERE status = ? ORDER BY priority, created_at
    KEY idx_status_priority (status, priority, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='工单';

-- ------------------------------------------------------------
-- 工单事件表：append-only 的流水
-- 为什么单独一张表：状态变了"谁改的、从什么改到什么、什么时候"必须留痕，
-- 塞进 tickets 表的 JSON 字段里就查不动了（"这个客服今天改了多少单"没法索引）
-- ------------------------------------------------------------
DROP TABLE IF EXISTS ticket_events;
CREATE TABLE ticket_events (
    id          BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    ticket_id   BIGINT UNSIGNED NOT NULL,
    from_status VARCHAR(16)     NULL,
    to_status   VARCHAR(16)     NOT NULL,
    operator    VARCHAR(32)     NOT NULL,
    note        VARCHAR(200)    NULL,
    created_at  DATETIME(3)     NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    PRIMARY KEY (id),
    KEY idx_ticket (ticket_id, id)   -- 按工单查流水，按 id 升序
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='工单状态流水';

-- ------------------------------------------------------------
-- Agent 工具调用日志：这是"可观测性"，也是很好讲的一块
-- 每次 agent 调一个工具就写一行，能回答：
--   「这次会话一共几步、每步多久、哪个工具最慢、失败率多少」
-- ------------------------------------------------------------
DROP TABLE IF EXISTS tool_calls;
CREATE TABLE tool_calls (
    id          BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    trace_id    CHAR(32)        NOT NULL COMMENT '一次会话的 id，串起多步',
    step        INT             NOT NULL COMMENT '第几步',
    tool_name   VARCHAR(32)     NOT NULL,
    args_json   JSON            NOT NULL,
    ok          TINYINT         NOT NULL DEFAULT 1,
    latency_ms  INT             NOT NULL DEFAULT 0,
    error_code  VARCHAR(32)     NULL,
    created_at  DATETIME(3)     NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    PRIMARY KEY (id),
    KEY idx_trace (trace_id, step),        -- 回放一次会话
    KEY idx_created (created_at)           -- 按时间扫最近调用
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='Agent 工具调用日志';

-- ------------------------------------------------------------
-- 演示用：把"订单状态"和"工单状态"的合法转换写进注释，代码里再实现一遍
--   订单：PAID → SHIPPED → DELIVERED → CLOSED
--         PAID/SHIPPED/DELIVERED → REFUNDING → CLOSED
--   工单：OPEN → PROCESSING → RESOLVED → CLOSED
--         RESOLVED → PROCESSING（用户不满意，重新打开）
-- ------------------------------------------------------------
