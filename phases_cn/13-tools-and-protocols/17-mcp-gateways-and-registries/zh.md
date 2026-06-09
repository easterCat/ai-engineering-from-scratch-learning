# MCP 网关和注册表——企业控制平面

> 企业不能让每个开发者安装随机的 MCP 服务器。网关集中认证、RBAC、审计、速率限制、缓存和工具投毒检测，然后将合并的工具表面公开为单个 MCP 端点。官方 MCP 注册表（Anthropic + GitHub + PulseMCP + Microsoft，命名空间验证）是规范的上游。本课程命名网关的位置，介绍最小实现，并调查 2026 年的供应商格局。

**类型：** 学习  
**语言：** Python（标准库，最小网关）  
**前置条件：** 阶段 13 · 15（工具投毒），阶段 13 · 16（OAuth 2.1）  
**时间：** 约 45 分钟  

## 学习目标

- 解释 MCP 网关的位置（在 MCP 客户端和多个后端 MCP 服务器之间）。
- 实现五项网关职责：认证、RBAC、审计、速率限制、策略。
- 在网关层强制执行固定工具哈希清单。
- 区分官方 MCP 注册表和元注册表（Glama、MCPMarket、MCP.so、Smithery、LobeHub）。

## 问题

财富 500 强有 30 个批准的 MCP 服务器、5000 名开发者、合规和审计要求，以及一个希望集中策略的安全团队。让每个开发者在其 IDE 中安装任意服务器是不可行的。

网关模式：

1. 网关作为单个 Streamable HTTP 端点运行，开发者连接到它。
2. 网关持有每个后端 MCP 服务器的凭据。
3. 每个开发者请求都通过网关自己的 OAuth 进行身份验证和范围限定。
4. 网关将调用路由到后端服务器，应用策略。
5. 所有调用记录用于审计。

Cloudflare MCP Portals、Kong AI Gateway、IBM ContextForge、MintMCP、TrueFoundry、Envoy AI Gateway — 全部在 2025-2026 年发布了网关或网关功能。

与此同时，官方 MCP 注册表作为规范的上游推出：精心策划的、命名空间验证的、反向 DNS 命名的服务器，网关可以从中拉取。元注册表（Glama、MCPMarket、MCP.so、Smithery、LobeHub）聚合来自多个来源的服务器。

## 概念

### 五项网关职责

1. **认证。** OAuth 2.1 识别开发者；映射到用户角色。
2. **RBAC。** 每个用户策略：哪些服务器、哪些工具、哪些范围。
3. **审计。** 每个调用记录谁、什么、何时、结果。
4. **速率限制。** 每个用户/每个工具/每个服务器的上限，以防止滥用。
5. **策略。** 拒绝投毒描述，强制执行两人规则，编辑 PII。

### 网关作为单个端点

对开发者来说，网关看起来像一个 MCP 服务器。内部它路由到 N 个后端。会话 ID（阶段 13 · 09）在边界处重写。

### 凭据保管

开发者永远看不到后端令牌。网关持有它们（或代理到身份提供者）。在网关上具有 `notes:read` 的开发者可以传递访问具有网关自己的后端凭据的笔记 MCP 服务器 — 但仅在绑定传递访问的策略下。

### 网关上的工具哈希固定

网关持有已批准工具描述的清单（SHA256 哈希）。在发现时，它获取每个后端的 `tools/list`，将哈希与清单进行比较，并移除任何描述已更改的工具。这是阶段 13 · 15 中集中应用的 rug pull 防御。

### 策略即代码

高级网关在 OPA/Rego、Kyverno 或 Styra 中表达策略。诸如“用户 `alice` 只能在组织 `acme` 的仓库上调用 `github.open_pr`”之类的规则是声明性编码的。简单网关使用手写的 Python。两种形状都有效。

### 会话感知路由

当用户的会话包含混合服务器时，网关多路复用：开发者的单个 MCP 会话持有 N 个后端会话，每个服务器一个。来自任何后端的通知通过网关路由到开发者的会话。

### 命名空间合并

网关合并来自所有后端的工具命名空间，通常在冲突时加前缀。`github.open_pr`、`notes.search`。这使路由明确。

### 注册表

- **官方 MCP 注册表（`registry.modelcontextprotocol.io`）。** 在 Anthropic、GitHub、PulseMCP、Microsoft 管理下推出。命名空间验证（反向 DNS：`io.github.user/server`）。经过基本质量预筛选。
- **Glama。** 以搜索为中心的元注册表，聚合多个来源。
- **MCPMarket。** 商业倾向的目录，包含供应商列表。
- **MCP.so。** 社区目录；开放提交。
- **Smithery。** 包管理器风格的安装流程。
- **LobeHub。** 在其 LobeChat 应用中的 UI 集成注册表。

企业网关默认从官方注册表拉取，允许管理员策划的来自元注册表的添加，并拒绝任何未固定的。

### 反向 DNS 命名

官方注册表要求公共服务器使用反向 DNS 名称：`io.github.alice/notes`。命名空间防止抢占并使信任委托更清晰。

### 供应商调查，2026 年 4 月

| 供应商 | 优势 |
|--------|------|
| Cloudflare MCP Portals | 边缘托管；OAuth 集成；免费层 |
| Kong AI Gateway | K8s 原生；细粒度策略；记录到 OpenTelemetry |
| IBM ContextForge | 企业 IAM；合规；审计导出 |
| TrueFoundry | DevOps 倾向；指标优先 |
| MintMCP | 以开发者平台为导向 |
| Envoy AI Gateway | 开源；可定制过滤器 |

阶段 17（生产基础设施）深入介绍网关操作。

## 使用它

`code/main.py` 发布一个约 150 行的最小网关：通过假 Bearer 令牌对用户进行身份验证，持有每个用户的 RBAC 策略，将请求路由到两个后端 MCP 服务器，将每个调用写入审计日志，强制执行速率限制，并拒绝任何描述哈希与固定清单不匹配的后端工具。

要看什么：

- `RBAC` dict 按 `user_id` 键控，包含允许的 `server_tool` 条目。
- `AUDIT_LOG` 是一个仅追加的事件列表。
- 速率限制使用每个用户的令牌桶。
- 固定清单是 `server::tool -> hash` 的 dict。

## 发布它

本课程生成 `outputs/skill-gateway-bootstrap.md`。给定一个企业 MCP 计划（用户、后端、合规），该技能生成一个网关配置规范。

## 练习

1. 运行 `code/main.py`。以允许的用户身份进行调用；然后以不允许的用户身份；然后是超出速率限制的突发。验证所有三个流程。

2. 添加一个策略，在返回给客户端之前从结果中编辑 PII。使用简单的正则表达式匹配 SSN 形状的字符串；注意差距（电子邮件、电话号码）。

3. 扩展审计日志以发出 OpenTelemetry GenAI span。阶段 13 · 20 涵盖确切的属性。

4. 为一个拥有五个后端（笔记、github、postgres、jira、slack）的 50 人开发团队设计 RBAC 策略。谁在每个上获得只读？谁获得写入？

5. 从头到尾阅读 Cloudflare 企业 MCP 文章。识别 Cloudflare 发布的一个功能，此标准库网关没有。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| 网关 | “MCP 代理” | 客户端和后端之间的集中服务器 |
| 凭据保管 | “后端令牌保持在服务器端” | 开发者永远看不到上游令牌 |
| 会话感知路由 | “多后端会话” | 网关为每个开发者会话多路复用 N 个后端会话 |
| 工具哈希固定 | “已批准清单” | 每个已批准工具描述的 SHA256；集中阻止 rug pull |
| RBAC | “每个用户策略” | 基于角色的工具和服务器访问控制 |
| 策略即代码 | “声明性规则” | 在网关强制执行的 OPA/Rego、Kyverno、Styra 策略 |
| 审计日志 | “谁、什么、何时” | 用于合规的仅追加事件日志 |
| 速率限制 | “每个用户令牌桶” | 每分钟上限以防止滥用 |
| 官方 MCP 注册表 | “规范上游” | `registry.modelcontextprotocol.io`，命名空间验证 |
| 反向 DNS 命名 | “注册表命名空间” | `io.github.user/server` 约定 |

## 进一步阅读

- [官方 MCP 注册表](https://registry.modelcontextprotocol.io/) — 规范上游，命名空间验证
- [Cloudflare — 企业 MCP](https://blog.cloudflare.com/enterprise-mcp/) — 带有 OAuth 和策略的网关模式
- [agentic-community — MCP 网关注册表](https://github.com/agentic-community/mcp-gateway-registry) — 开源参考网关
- [TrueFoundry — 什么是 MCP 网关？](https://www.truefoundry.com/blog/what-is-mcp-gateway) — 功能比较文章
- [IBM — MCP 上下文锻造](https://github.com/IBM/mcp-context-forge) — 来自 IBM 的企业网关