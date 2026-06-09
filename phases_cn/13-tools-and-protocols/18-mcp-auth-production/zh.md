# 生产中的 MCP 认证——DCR、JWKS 轮换、具有固定令牌的 iii 原语上的受众

> 课程 16 在内存中建立了 OAuth 2.1 状态机。到 2026 年，你部署到真实组织的每个 MCP 服务器都位于生产认证之后：动态客户端注册（RFC 7591）、授权服务器元数据发现（RFC 8414）、不会在凌晨 3 点中断令牌验证的 JWKS 轮换，以及拒绝混淆代理重用的受众固定令牌。本课程通过 iii 原语连接所有这些 — `iii.registerTrigger` 用于 HTTP 和 cron，`iii.registerFunction` 用于认证逻辑，`state::set/get` 用于缓存密钥 — 使认证表面可观察、可重启、可重放，就像引擎中的每个其他工作负载一样。

**类型：** 构建  
**语言：** Python（标准库，iii 原语在课程环境中模拟）  
**前置条件：** 阶段 13 · 16（OAuth 2.1 状态机），阶段 13 · 17（网关）  
**时间：** 约 90 分钟  

## 学习目标

- 通过 RFC 8414 元数据发现授权服务器并验证契约。
- 实现 RFC 7591 动态客户端注册，以便 MCP 客户端无需管理员干预即可注册。
- 使用 cron 触发器缓存和轮换 JWKS 密钥，使签名验证在密钥轮换后仍然有效。
- 使用 RFC 8707 资源指示器将令牌固定到单个 MCP 资源，并拒绝混淆代理重用。
- 将每个端点和后台作业连接为 iii 原语 — HTTP 触发器、cron 触发器、命名函数和 `state::*` 读取 — 以便单次重启可以重建认证表面。
- 读取 IdP 能力矩阵，并在 IdP 无法满足 MCP 的认证配置文件时拒绝部署。

## 问题

课程 16 模拟器在内存中运行 OAuth 2.1。生产有三个内存模拟器看不到的操作差距。

第一个差距是注册。一个真实的组织运行数百个 MCP 服务器和数千个 MCP 客户端。操作员不会手动将每个 Cursor 用户注册为 OAuth 客户端。RFC 7591 动态客户端注册允许客户端 `POST /register` 到授权服务器，并当场接收 `client_id`（以及可选的 `client_secret`）。服务器在其 RFC 8414 元数据中发布 `registration_endpoint`；客户端无需带外配置即可发现它。

第二个差距是密钥轮换。JWT 验证依赖于授权服务器的签名密钥，这些密钥作为 JSON Web 密钥集（JWKS）发布。授权服务器按计划轮换这些密钥（通常每小时，有时在事件响应下更快）。在启动时获取一次 JWKS 的 MCP 服务器在轮换窗口之前验证良好 — 然后每个请求都失败，直到重启。生产将 JWKS 连接为缓存值，具有一个刷新作业，在旧密钥过期之前覆盖缓存，加上在缓存未命中时的回退获取，以防由比缓存更新的密钥签名的令牌到达。

第三个差距是受众绑定。课程 16 介绍了 RFC 8707 资源指示器。在生产中，该指示器成为每个请求上的硬声明检查。MCP 服务器将 `token.aud` 与其自己的规范资源 URL 进行比较，并以 HTTP 401 拒绝不匹配。这是防止上游 MCP 服务器（或持有为一个服务器设计的令牌的恶意客户端）在同一信任网格中针对另一个服务器重放该令牌的唯一防御。

本课程将每个这些差距视为一个 iii 原语。元数据文档是一个 HTTP 触发器，返回函数的输出。JWKS 轮换是一个 cron 触发器，调用 `auth::rotate-jwks`，写入 `state::set("auth/jwks/<issuer>", ...)`。JWT 验证是一个其他函数通过 `iii.trigger("auth::validate-jwt", token)` 调用的函数。MCP 服务器本身只是另一个 HTTP 触发器，在分发之前调用验证。重启引擎：触发器注册表重建；状态保留；认证表面无需手动协调即可运行。

## 概念

### RFC 8414 — OAuth 授权服务器元数据

位于 `/.well-known/oauth-authorization-server` 的文档描述了客户端需要的一切：

```json
{
  "issuer": "https://auth.example.com",
  "authorization_endpoint": "https://auth.example.com/authorize",
  "token_endpoint": "https://auth.example.com/token",
  "jwks_uri": "https://auth.example.com/.well-known/jwks.json",
  "registration_endpoint": "https://auth.example.com/register",
  "response_types_supported": ["code"],
  "grant_types_supported": ["authorization_code", "refresh_token"],
  "code_challenge_methods_supported": ["S256"],
  "scopes_supported": ["mcp:tools.read", "mcp:tools.invoke"],
  "token_endpoint_auth_methods_supported": ["none", "private_key_jwt"]
}
```

给定 MCP 资源 URL 的客户端链式发现：RFC 9728 的 `oauth-protected-resource`（资源服务器的文档）命名颁发者，然后 `oauth-authorization-server`（本 RFC）命名每个端点。客户端从不硬编码授权 URL。

在信任 IdP 用于 MCP 之前验证的契约：

- `code_challenge_methods_supported` 包含 `S256`（PKCE 根据 RFC 7636）。
- `grant_types_supported` 包含 `authorization_code` 并拒绝 `password` 和 `implicit`。
- `registration_endpoint` 存在（RFC 7591 支持）。
- `response_types_supported` 对于 OAuth 2.1 是精确的 `["code"]`。

如果其中任何一个缺失，MCP 服务器拒绝针对此 IdP 部署。部署清单是错误的，而不是代码。

### RFC 9728（回顾）— 受保护资源元数据

课程 16 涵盖了 RFC 9728。生产中的差异：此文档是客户端查找受此 MCP 服务器信任的授权服务器的唯一地方。单个 MCP 服务器可能接受来自多个 IdP 的令牌（一个用于员工，一个用于合作伙伴）。RFC 9728 声明该集；RFC 8414 记录每个 IdP 支持的内容。

```json
{
  "resource": "https://notes.example.com",
  "authorization_servers": ["https://auth.example.com", "https://partners.example.com"],
  "scopes_supported": ["mcp:tools.invoke"],
  "bearer_methods_supported": ["header"],
  "resource_documentation": "https://notes.example.com/docs"
}
```

### RFC 7591 — 动态客户端注册

没有 DCR，每个 MCP 客户端（Cursor、Claude Desktop、自定义智能体）都需要与 IdP 管理员进行带外交换。有了 DCR，客户端发布：

```json
POST /register
Content-Type: application/json

{
  "redirect_uris": ["http://127.0.0.1:7333/callback"],
  "grant_types": ["authorization_code", "refresh_token"],
  "response_types": ["code"],
  "token_endpoint_auth_method": "none",
  "scope": "mcp:tools.invoke",
  "client_name": "Cursor",
  "software_id": "com.cursor.cursor",
  "software_version": "0.42.0"
}
```

服务器响应 `client_id` 和 `registration_access_token` 用于以后的更新：

```json
{
  "client_id": "c_3e7f1a",
  "client_id_issued_at": 1769472000,
  "redirect_uris": ["http://127.0.0.1:7333/callback"],
  "grant_types": ["authorization_code", "refresh_token"],
  "registration_access_token": "regt_b2...",
  "registration_client_uri": "https://auth.example.com/register/c_3e7f1a"
}
```

`token_endpoint_auth_method: none` 对于在用户设备上运行的 MCP 客户端是正确的默认值。它们只获得 `client_id` — 没有 `client_secret` 可以泄露。PKCE 提供公共客户端需要的所有权证明。

三个生产陷阱：

- 注册端点必须按源 IP 进行速率限制。如果没有，敌对行为者会编写数百万个假注册并耗尽 `client_id` 命名空间。iii 使这变得微不足道：注册 HTTP 触发器在调度到注册器之前调用 `auth::rate-limit` 函数。
- `software_statement`（一个签名的 JWT 为客户端担保）是一些企业 IdP 所必需的。课程的模拟跳过了它；生产连接一个验证步骤，拒绝来自非 localhost 重定向 URI 的未签名注册。
- `registration_access_token` 必须存储为哈希，而不是明文。此令牌被盗意味着攻击者可以重写客户端的重定向 URI。

### RFC 8707（回顾）— 资源指示器

课程 16 建立了形状。生产规则：每个令牌请求包含 `resource=<canonical-mcp-url>`，MCP 服务器在每个调用上验证 `token.aud` 是否与其自己的资源 URL 匹配。如果 MCP 服务器可通过 `https://notes.example.com/mcp` 访问，则规范 URL 是 `https://notes.example.com` — 路径组件被排除，以便单个服务器在一个受众下托管多个路径。

### RFC 7636（回顾）— PKCE

PKCE 在 OAuth 2.1 中是强制性的。课程的授权代码流程始终携带 `code_challenge` 和 `code_verifier`。服务器拒绝任何没有验证器或验证器未哈希到存储质询的令牌请求。

### MCP 规范 2025-11-25 认证配置文件

MCP 规范（2025-11-25）精确说明了 MCP 服务器的授权层必须做什么：

- 发布 `/.well-known/oauth-protected-resource`（RFC 9728）。
- 仅通过 `Authorization: Bearer ...` 接受令牌。
- 根据每个请求验证 `aud`、`iss`、`exp` 和必需范围。
- 对每个 401 和 403 响应 `WWW-Authenticate`，携带 `Bearer error=...` 指令，在适用时包含 `scope=` 和 `resource=` 参数。
- 拒绝 `aud` 与规范资源不匹配的令牌。
- 拒绝 `iss` 不在受保护资源元数据的 `authorization_servers` 列表中的令牌。

OAuth 2.1 草案是基质；RFC 8414/7591/8707/9728 + RFC 7636 是表面；MCP 规范是配置文件。

### IdP 能力矩阵

并非每个 IdP 都支持完整的 MCP 配置文件。下表记录了截至 2025-11-25 规范的事实能力声明。它是一个*部署门控*，而不是推荐。

| IdP 类别 | RFC 8414 元数据 | RFC 7591 DCR | RFC 8707 资源 | RFC 7636 S256 PKCE | 备注 |
|----------|-----------------|--------------|---------------|-------------------|------|
| 自托管（Keycloak） | 是 | 是 | 是（自 24.x） | 是 | 本课程中 MCP 配置文件的参考 IdP；支持每个 RFC 端到端。 |
| 企业 SSO（Microsoft Entra ID） | 是 | 是（高级层） | 是 | 是 | DCR 可用性因租户层而异；部署前在目标租户中验证。 |
| 企业 SSO（Okta） | 是 | 是（Okta CIC / Auth0） | 是 | 是 | DCR 在 Auth0（现在是 Okta CIC）上可用；经典 Okta 组织需要管理员预注册。 |
| 社交登录 IdP（通用） | 各异 | 很少 | 很少 | 是 | 大多数社交 IdP 将客户端视为静态合作伙伴；不要依赖 DCR。仅用作身份来源，在其上分层自己的 MCP 感知授权服务器。 |
| 自定义/自研 | 取决于 | 取决于 | 取决于 | 取决于 | 如果你发布自己的，请发布完整的配置文件。跳过上述四个 RFC 中的任何一个都会中断 MCP 认证契约。 |

部署清单的拒绝规则：如果所选 IdP 未返回 `registration_endpoint` 且未在 `code_challenge_methods_supported` 中列出 `S256`，MCP 服务器拒绝启动。没有降级模式。

### 使用 iii 的 JWKS 轮换模式

生产故障模式是过时的 JWKS 缓存。使用 cron 触发器和 `state::*` 缓存解决它：

```python
iii.registerTrigger(
    "cron",
    {"schedule": "0 */6 * * *", "name": "auth::jwks-refresh"},
    "auth::rotate-jwks",
)
```

每六小时，cron 触发器调用 `auth::rotate-jwks`，获取 `<issuer>/.well-known/jwks.json` 并写入 `state::set("auth/jwks/<issuer>", {keys, fetched_at})`。验证器从 `state::get` 读取。`kid` 在缓存中缺失的令牌触发同步的 `auth::rotate-jwks` 调用作为回退。这同时处理两种情况：计划轮换（cron）和密钥重叠窗口（同步回退）。

状态形状：

```json
{
  "auth/jwks/https://auth.example.com": {
    "keys": [
      {"kid": "k_2026_03", "kty": "RSA", "n": "...", "e": "AQAB", "alg": "RS256", "use": "sig"},
      {"kid": "k_2026_04", "kty": "RSA", "n": "...", "e": "AQAB", "alg": "RS256", "use": "sig"}
    ],
    "fetched_at": 1772668800
  }
}
```

同时有两个密钥是稳定状态。授权服务器通过在退役旧密钥（`k_2026_03`）之前引入下一个密钥（`k_2026_04`）来轮换，以便在旧密钥下颁发的令牌在过期之前保持有效。缓存持有并集；验证器按 `kid` 选择。

### iii 原语连接（本课程实际关于的部分）

五个原语组合认证表面：

```python
# 1. RFC 8414 元数据文档
iii.registerTrigger(
    "http",
    {"path": "/.well-known/oauth-authorization-server", "method": "GET"},
    "auth::serve-asm",
)

# 2. RFC 7591 动态客户端注册
iii.registerTrigger(
    "http",
    {"path": "/register", "method": "POST"},
    "auth::register-client",
)

# 3. JWT 验证作为可调用函数（资源服务器触发它）
iii.registerFunction("auth::validate-jwt", validate_jwt_handler)

# 4. 增量范围的分步颁发（来自 L16 的 SEP-835）
iii.registerFunction("auth::issue-step-up", issue_step_up_handler)

# 5. Cron 驱动的 JWKS 轮换
iii.registerTrigger(
    "cron",
    {"schedule": "0 */6 * * *"},
    "auth::rotate-jwks",
)
iii.registerFunction("auth::rotate-jwks", rotate_jwks_handler)
```

MCP 服务器本身从不直接调用验证。它执行：

```python
result = iii.trigger("auth::validate-jwt", {"token": bearer_token, "resource": self.resource})
if not result["valid"]:
    return {"status": 401, "WWW-Authenticate": result["www_authenticate"]}
```

这种间接是 iii 的赌注。明天你将验证器替换为并行咨询两个 IdP 的扇出，或者添加 span 发出器，或者缓存正向验证。MCP 服务器不会改变。

### 使用受众绑定的混淆代理演练

服务器 A（`notes.example.com`）和服务器 B（`tasks.example.com`）都在同一授权服务器上注册。服务器 A 被入侵。攻击者获取用户的笔记令牌并针对服务器 B 重放它。

服务器 B 的验证器：

1. 解码 JWT，按 `kid` 获取 JWKS，验证签名。
2. 根据其受保护资源元数据的 `authorization_servers` 检查 `iss`。（通过 — 同一 IdP。）
3. 检查 `aud == "https://tasks.example.com"`。（失败 — 令牌的 `aud` 是 `https://notes.example.com`。）
4. 返回 401，`WWW-Authenticate: Bearer error="invalid_token", error_description="audience mismatch"`。

受众声明是在协议层防御此攻击的唯一防御。为性能跳过它是生产中最常见的错误；验证器必须在每个请求上运行，而不仅仅是在会话开始时。

### 故障模式

- **过时的 JWKS。** 验证器在密钥轮换后拒绝有效令牌。修复方法是上面的 cron+回退模式。永远不要缓存没有刷新作业的 JWKS。
- **缺少 `aud` 声明。** 一些 IdP 默认省略 `aud`，除非令牌请求中存在 `resource`。验证器必须拒绝缺少 `aud` 的令牌，而不是将缺失视为通配符。
- **范围升级竞争。** 同一用户的两个并发分步流程都可以成功，并产生两个具有不同范围的访问令牌。验证器必须使用请求上呈现的令牌，而不是查找“用户当前的范围” — 那会创建一个 TOCTOU 窗口。
- **注册令牌被盗。** 泄露的 `registration_access_token` 让攻击者重写重定向 URI。在静态时哈希这些；要求客户端在每次更新时呈现明文；在怀疑时轮换。
- **`iss` 未固定。** 接受任何 `iss` 的验证器让攻击者建立自己的授权服务器，为目标受众注册客户端，并颁发令牌。受保护资源元数据的 `authorization_servers` 列表是允许列表；强制执行它。

## 使用它

`code/main.py` 使用标准库 Python 和一个小型 `iii_mock` 注册表（模拟 `iii.registerFunction`、`iii.registerTrigger`、`iii.trigger` 和 `state::set/get`）来走完完整的生产流程。流程：

1. 授权服务器在 `/.well-known/oauth-authorization-server` 发布 RFC 8414 元数据。
2. MCP 客户端调用元数据端点，发现注册端点。
3. MCP 客户端 POST 到 `/register`（RFC 7591）并接收 `client_id`。
4. MCP 客户端运行带有 `resource` 指示器（RFC 8707）的 PKCE 保护授权代码流程（RFC 7636）。
5. MCP 客户端使用 `Authorization: Bearer ...` 在 MCP 服务器上调用工具。
6. MCP 服务器触发 `auth::validate-jwt`，从 `state::get` 读取 JWKS。
7. cron 触发器触发 `auth::rotate-jwks`，替换状态中的 JWKS。
8. 下一次调用针对新密钥进行验证，无需重启。
9. 针对不同 MCP 资源的混淆代理尝试以 401 受众不匹配返回。

这里的模拟 JWT 使用 HS256 和共享密钥（因此课程仅在标准库上运行）。生产使用 RS256 或 EdDSA 和上面的 JWKS 模式；验证逻辑否则相同。

## 发布它

本课程生成 `outputs/skill-mcp-auth-iii.md`。给定 MCP 服务器配置和 IdP 能力集，该技能发出要注册的 iii 原语、JWKS 轮换计划、范围映射，以及在 IdP 不支持完整 RFC 配置文件时应用的拒绝规则。

## 练习

1. 运行 `code/main.py`。跟踪 9 步流程。注意 `state::get` 在 `auth::rotate-jwks` 覆盖它之前立即返回过时数据的位置，以及下一次请求现在如何针对新密钥进行验证。

2. 向受保护资源元数据的 `authorization_servers` 列表添加新的 IdP。颁发由新 IdP 签名的令牌，并确认验证器接受它。颁发由未列出的 IdP 签名的令牌，并确认验证器以 `WWW-Authenticate: Bearer error="invalid_token", error_description="iss not allowed"` 拒绝。

3. 将 `auth::rate-limit` 实现为 iii 函数，并在注册器运行之前从注册 HTTP 触发器内部调用它。使用 `state::set("auth/ratelimit/<ip>", ...)` 中按源 IP 持有的令牌桶。

4. 阅读 RFC 7591 并识别两个课程的 `/register` 处理程序未验证的字段。添加验证。（提示：`software_statement` 和 `redirect_uris` URI 方案。）

5. 阅读 MCP 规范 2025-11-25 授权部分。找到课程验证器当前未发出的关于 `WWW-Authenticate` 头的规范要求。添加它。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| ASM | “OAuth 元数据文档” | RFC 8414 `/.well-known/oauth-authorization-server` JSON |
| DCR | “自助客户端注册” | RFC 7591 `POST /register` 流程 |
| JWKS | “用于 JWT 验证的公钥” | JSON Web 密钥集，从 `jwks_uri` 获取，按 `kid` 索引 |
| 资源指示器 | “受众参数” | RFC 8707 `resource` 参数将令牌固定到一个服务器 |
| `aud` 声明 | “受众” | 验证器与规范资源 URL 比较的 JWT 声明 |
| 混淆代理 | “令牌重放” | 为服务器 A 颁发的令牌被呈现给服务器 B 的攻击 |
| `iss` 允许列表 | “受信任的授权服务器” | 受保护资源元数据 `authorization_servers` 中命名的集合 |
| 密钥轮换 | “滚动 JWKS” | 具有重叠窗口的签名密钥定期替换 |
| 公共客户端 | “原生或浏览器客户端” | 没有 `client_secret` 的 OAuth 客户端；PKCE 补偿 |
| `WWW-Authenticate` | “401/403 响应头” | 携带 `Bearer error=...` 指令，驱动客户端恢复 |

## 进一步阅读

- [MCP — 授权规范（2025-11-25）](https://modelcontextprotocol.io/specification/draft/basic/authorization) — 本课程实现的 MCP 认证配置文件
- [RFC 8414 — OAuth 2.0 授权服务器元数据](https://datatracker.ietf.org/doc/html/rfc8414) — 发现契约
- [RFC 7591 — OAuth 2.0 动态客户端注册协议](https://datatracker.ietf.org/doc/html/rfc7591) — DCR
- [RFC 7636 — 代码交换证明密钥（PKCE）](https://datatracker.ietf.org/doc/html/rfc7636) — 公共客户端所有权证明
- [RFC 8707 — OAuth 2.0 资源指示器](https://datatracker.ietf.org/doc/html/rfc8707) — 受众固定
- [RFC 9728 — OAuth 2.0 受保护资源元数据](https://datatracker.ietf.org/doc/html/rfc9728) — 资源服务器发现
- [OAuth 2.1 草案](https://datatracker.ietf.org/doc/html/draft-ietf-oauth-v2-1) — 合并的 OAuth 基质