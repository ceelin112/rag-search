# 星尘笔记 API 接入指南

适用版本:v3.0 及以上

## 一、概述

星尘笔记开放平台提供 REST 接口,允许第三方应用读写工作区数据。所有接口基于 HTTPS,仅支持 JSON 请求体,字符编码固定为 UTF-8。

本地版用户可以开启「本地 API 服务」,默认监听 `127.0.0.1:7788`,不需要网络请求,也不需要鉴权令牌。云版用户走 `https://api.xingchen.app/v3`,必须携带访问令牌。

## 二、鉴权

### 2.1 令牌类型

- **Personal Access Token(PAT)**:用户在设置页手动创建,用于个人脚本,最长有效期 365 天
- **OAuth2 应用令牌**:第三方应用经用户授权后获取,有效期 2 小时,配合 refresh_token 续期
- **工作区令牌**:团队版专用,权限范围可精确到单个工作区,不能跨区访问

请求头格式:

    Authorization: Bearer <token>

### 2.2 权限范围

创建令牌时需要勾选 scope,可选值包括 `notes:read`、`notes:write`、`attachments:read`、`attachments:write`、`workspace:admin`。未勾选的 scope 调用对应接口会返回 403。

最小权限原则很重要:只读脚本不要申请 `notes:write`,否则令牌泄露会导致数据被篡改。

### 2.3 令牌轮换

PAT 支持最多 5 个同时有效的令牌,便于无缝轮换:先创建新令牌,切换服务,再吊销旧令牌。

## 三、限流

按令牌维度限流,默认配额如下:

| 接口类型 | 配额 |
| --- | --- |
| 读接口 | 600 次 / 分钟 |
| 写接口 | 120 次 / 分钟 |
| 批量接口 | 20 次 / 分钟 |

响应头会返回 `X-RateLimit-Remaining` 和 `X-RateLimit-Reset`。触发限流时返回 429,并附带 `Retry-After` 秒数。建议客户端实现指数退避,初始等待 1 秒,最多重试 3 次。

批量接口单次最多处理 100 条记录。超过限制需要分批,否则返回 400。

## 四、核心接口

### 4.1 创建笔记

    POST /v3/notes
    Content-Type: application/json

    {
      "title": "会议纪要",
      "content": "## 结论\n本季度目标……",
      "tags": ["工作", "周会"],
      "parent_id": null
    }

成功返回 201,响应体包含 `id`(ULID 格式,26 位)与 `created_at`。`parent_id` 为空时创建在根目录。

### 4.2 查询笔记

支持按标签、时间范围、全文关键词过滤:

    GET /v3/notes?tag=工作&updated_after=2026-01-01&q=超时&page=1&page_size=50

`page_size` 上限 200,默认 50。深分页(page 超过 1000)需要改用游标方式,传 `cursor` 参数,否则响应会变慢。

### 4.3 上传附件

分两步:先申请上传地址,再 PUT 二进制内容。

    POST /v3/attachments/presign
    {"filename": "report.pdf", "size": 1048576}

返回的 `upload_url` 有效期 15 分钟,过期需重新申请。上传完成后调用 `POST /v3/attachments/{id}/commit` 确认,否则附件处于 pending 状态,不会出现在笔记里。

单个附件上限 200 MB,与客户端一致。

## 五、Webhook

工作区数据变更时可推送事件到指定地址。支持的事件类型:`note.created`、`note.updated`、`note.deleted`、`attachment.uploaded`。

投递采用至少一次语义,可能出现重复,接收端必须按 `event_id` 幂等处理。签名校验方式:把 `timestamp` 与原始请求体拼接后做 HMAC-SHA256,密钥为创建 webhook 时生成的 secret,结果放在 `X-XC-Signature` 头里。

时间戳与服务器时间相差超过 300 秒的请求应直接拒绝,防止重放攻击。

## 六、错误码

| 状态码 | 含义 | 处理建议 |
| --- | --- | --- |
| 400 | 参数错误 | 检查必填字段与类型 |
| 401 | 令牌无效或过期 | 重新获取令牌 |
| 403 | 权限不足 | 检查 scope 配置 |
| 404 | 资源不存在 | 确认 ID 是否正确 |
| 409 | 版本冲突 | 重新拉取最新版本后再提交 |
| 413 | 请求体过大 | 拆分请求或改用附件接口 |
| 429 | 触发限流 | 按 Retry-After 退避 |
| 500 | 服务端异常 | 重试,持续失败请联系支持 |

### 6.1 版本冲突的处理

写接口支持乐观锁。请求头带 `If-Match: <etag>` 时,若服务端版本已变则返回 409。这时应该重新 GET 拿到最新内容和 etag,合并修改后再提交,而不是盲目覆盖。

## 七、SDK

官方提供 Python 与 TypeScript 两个 SDK。Python 版安装方式:

    pip install xingchen-sdk

初始化后即可调用,SDK 内部已处理重试、分页与签名:

    from xingchen import Client

    client = Client(token="xc_pat_xxx")
    note = client.notes.create(title="测试", content="正文")
    for item in client.notes.iter_all(tag="工作"):
        print(item.title)

SDK 最低要求 Python 3.9。TypeScript 版本要求 Node.js 18 以上,支持 ESM 与 CJS 双模块。
