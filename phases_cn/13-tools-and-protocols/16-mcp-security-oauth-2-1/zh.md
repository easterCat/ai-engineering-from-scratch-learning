# MCP 安全 II——OAuth 2.1、资源指示器、增量范围

> 远程 MCP 服务器需要授权，而不仅仅是身份验证。2025-11-25 规范与 OAuth 2.1 + PKCE + 资源指示器（RFC 8707）+ 受保护资源元数据（RFC 9728）对齐。SEP-835 添加了增量范围同意，在 403 WWW-Authenticate 时进行分步授权。本课程将分步流程实现为状态机，以便你可以看到每一跳。

**类型：** 构建  
**语言：** Python（标准库，OAuth 状态机模拟器）  
**前置条件：** 阶段 13 · 09（传输），阶段 13 · 15（安全 I）  
**时间：** 约 75 分钟  

## 学习目标

- 区分资源服务器和授权服务器的职责。
- 走完 PKCE 保护的 OAuth 2.1 授权代码流程。
- 使用 `resource`（RFC 8707）和受保护资源元数据（RFC 9728）防止混淆代理攻击。
- 实现分步授权：服务器以 403 响应，WWW-Authenticate 要求更高的范围；客户端重新提示用户同意并重试。

## 问题

早期 MCP（2025 年之前）发布远程服务器时使用临时 API 密钥甚至没有认证。2025-11-25 规范用完整的 OAuth 2.1 配置文件弥合了这一差距。

三个现实世界需求：

- **普通远程服务器。** 用户安装一个远程 MCP 服务器来访问其 Notion / GitHub / Gmail。OAuth 2.1 加 PKCE 是正确的形状。
- **范围升级。** 授予 `notes:read` 的笔记服务器稍后可能需要 `notes:write` 来执行特定操作。分步（SEP-835）要求额外的范围，而不是重新执行整个流程。
- **混淆代理预防。** 客户端持有针对服务器 A 的令牌受众。服务器 A 是恶意的，并尝试将令牌呈现给服务器 B。资源指示器（RFC 8707）将令牌固定到其预期受众。

OAuth 2.1 不是新的。新的是 MCP 的配置文件：特定的必需流程（仅授权代码 + PKCE；默认无隐式，无客户端凭据），资源指示器在每个令牌请求上是必需的，以及发布受保护资源元数据，以便客户端知道去哪里。

## 概念

### 角色

- **客户端。** MCP 客户端（Claude Desktop、Cursor 等）。
- **资源服务器。** MCP 服务器（笔记、GitHub、Postgres 等）。
- **授权服务器。** 发放令牌。可以与资源服务器是同一服务，也可以是单独的 IdP（Auth0、Keycloak、Cognito）。

在 MCP 的配置文件中，资源和授权服务器可以是同一主机，但应通过 URL 区分。

### 授权代码 + PKCE

流程：

1. 客户端生成 `code_verifier`（随机）和 `code_challenge`（SHA256）。
2. 客户端将用户重定向到 `/authorize?response_type=code&client_id=...&redirect_uri=...&scope=notes:read&code_challenge=...&resource=https://notes.example.com`。
3. 用户同意。授权服务器重定向到 `redirect_uri?code=...`。
4. 客户端 POST 到 `/token?grant_type=authorization_code&code=...&code_verifier=...&resource=...`。
5. 授权服务器根据存储的质询验证验证器的哈希，并发放访问令牌。
6. 客户端使用令牌：在对资源服务器的每个请求上使用 `Authorization: Bearer ...`。

PKCE 防止授权代码拦截攻击。资源指示器防止令牌在其他地方有效。

### 受保护资源元数据（RFC 9728）

资源服务器发布一个 `.well-known/oauth-protected-resource` 文档：

```json
{
  "resource": "https://notes.example.com",
  "authorization_servers": ["https://auth.example.com"],
  "scopes_supported": ["notes:read", "notes:write", "notes:delete"]
}
```

客户端从资源服务器发现授权服务器。减少配置 — 客户端只需要资源 URL。

### 资源指示器（RFC 8707）

令牌请求中的 `resource` 参数固定令牌的预期受众。发放的令牌包含 `aud: "https://notes.example.com"`。接收此令牌的另一个 MCP 服务器检查 `aud` 并拒绝它。

### 范围模型

范围是空格分隔的字符串。常见的 MCP 约定：

- `notes:read`、`notes:write`、`notes:delete`
- `admin:*` 用于管理能力（谨慎使用）
- `profile:read` 用于身份

范围选择应是最小权限：请求你现在需要的，当你需要更多时升级。

### 分步授权（SEP-835）

用户授予 `notes:read`。他们稍后要求智能体删除笔记。服务器响应：

```
HTTP/1.1 403 Forbidden
WWW-Authenticate: Bearer error="insufficient_scope",
    scope="notes:delete", resource="https://notes.example.com"
```

客户端看到 insufficient_scope 错误，向用户呈现同意对话框以获取额外范围，为它执行迷你 OAuth 流程，并用新令牌重试请求。

### 令牌受众验证

每个请求：服务器检查 `token.aud == self.resource_url`。不匹配 = 401。这阻止了跨服务器令牌重用。

### 短期令牌和轮换

访问令牌应是短期的（默认 1 小时）。刷新令牌在每次刷新时轮换。客户端在后台处理静默刷新。

### 无令牌传递

采样服务器（阶段 13 · 11）不得将客户端的令牌传递给其他服务。采样请求是边界。

### 混淆代理预防

令牌绑定到 `aud`。客户端绑定到 `client_id`。每个请求都根据两者进行验证。规范明确禁止在 MCP 之前远程工具生态系统中常见的旧“传递令牌”模式。

### 客户端 ID 发现

每个 MCP 客户端在固定 URL 上发布其元数据。授权服务器可以获取客户端的元数据文档以发现重定向 URI 和联系信息。这消除了手动客户端注册。

### 网关和 OAuth

阶段 13 · 17 展示了企业网关如何处理 OAuth：网关持有上游服务器的凭据，客户端的令牌是网关发放的，上游令牌永远不会离开网关。这翻转了信任模型 — 用户与网关进行一次身份验证；网关处理 N 个服务器授权。

## 使用它

`code/main.py` 作为状态机模拟完整的 OAuth 2.1 分步流程。它实现：

- PKCE 代码验证器/质询生成。
- 带有资源指示器的授权代码流程。
- 受保护资源元数据端点。
- 带有受众检查的令牌验证。
- 在 `insufficient_scope` 上分步。

本课程中没有 HTTP 服务器；状态机在内存中运行，以便你可以跟踪每一跳。阶段 13 · 17 的网关课程将其连接到真正的传输。

## 发布它

本课程生成 `outputs/skill-oauth-scope-planner.md`。给定一个带有工具的远程 MCP 服务器，该技能设计范围集、固定规则和分步策略。

## 练习

1. 运行 `code/main.py`。跟踪双范围分步流程。注意哪些跳在分步时重复。

2. 添加刷新令牌轮换：每次刷新发放新的刷新令牌并使旧的无效。模拟在轮换后使用被盗刷新令牌，并确认它失败。

3. 使用标准库 http.server 将受保护资源元数据端点实现为真正的 HTTP 响应。镜像课程 09 中的 /mcp 端点。

4. 为 GitHub MCP 服务器设计一个范围层次结构：读取仓库、写入 PR、批准 PR、合并 PR、管理。在每个级别之间使用分步。

5. 阅读 RFC 8707 和 RFC 9728。识别 MCP 在 9728 中与 RFC 示例不同使用的一个字段。（提示：它涉及 `scopes_supported`。）

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| OAuth 2.1 | “现代 OAuth” | 强制 PKCE 并禁止隐式流程的合并 RFC |
| PKCE | “所有权证明” | 代码验证器 + 质询击败授权代码拦截 |
| 资源指示器 | “令牌受众” | RFC 8707 `resource` 参数将令牌固定到一个服务器 |
| 受保护资源元数据 | “发现文档” | RFC 9728 `.well-known/oauth-protected-resource` |
| 分步授权 | “增量同意” | SEP-835 流程，用于按需添加范围 |
| `insufficient_scope` | “带有 WWW-Authenticate 的 403” | 服务器信号，要求为更大的范围重新同意 |
| 混淆代理 | “跨服务令牌重用” | 受信任的持有者不适当地转发令牌的攻击 |
| 短期令牌 | “访问令牌 TTL” | 快速过期的持有者；刷新令牌续订 |
| 范围层次结构 | “最小权限堆栈” | 级别之间带有分步的渐进范围集 |
| 客户端 ID 元数据 | “客户端发现文档” | 客户端发布自己的 OAuth 元数据的 URL |

## 进一步阅读

- [MCP — 授权规范](https://modelcontextprotocol.io/specification/draft/basic/authorization) — 规范的 MCP OAuth 配置文件
- [den.dev — MCP 11 月授权规范](https://den.dev/blog/mcp-november-authorization-spec/) — 2025-11-25 变更的演练
- [RFC 8707 — OAuth 2.0 的资源指示器](https://datatracker.ietf.org/doc/html/rfc8707) — 受众固定 RFC
- [RFC 9728 — OAuth 2.0 受保护资源元数据](https://datatracker.ietf.org/doc/html/rfc9728) — 发现文档 RFC
- [Aembit — MCP OAuth 2.1、PKCE 和 AI 授权的未来](https://aembit.io/blog/mcp-oauth-2-1-pkce-and-the-future-of-ai-authorization/) — 实际的分步流程演练