# MCP 基础——原语、生命周期、JSON-RPC 基础

> MCP 之前的每个集成都是一次性的。模型上下文协议（MCP）由 Anthropic 于 2024 年 11 月首次发布，现在由 Linux 基金会的代理 AI 基金会管理，标准化了发现和调用，使任何客户端都能与任何服务器通信。2025-11-25 规范命名了六个原语（三个服务器，三个客户端）、三阶段生命周期和 JSON-RPC 2.0 线路格式。学习这些，本阶段的 MCP 章节其余部分就变成了阅读。

**类型：** 学习  
**语言：** Python（标准库，JSON-RPC 解析器）  
**前置条件：** 阶段 13 · 01 到 05（工具接口和函数调用）  
**时间：** 约 45 分钟  

## 学习目标

- 命名所有六个 MCP 原语（服务器上的工具、资源、提示；客户端上的根、采样、引出）并给出一个用例。
- 走完三阶段生命周期（初始化、操作、关闭），并说明每个阶段谁发送哪条消息。
- 解析和发出 JSON-RPC 2.0 请求、响应和通知信封。
- 解释 `initialize` 中的能力协商是什么，以及没有它会中断什么。

## 问题

在 MCP 之前，每个使用工具的智能体都有自己的协议。Cursor 有一个 MCP 形状但不兼容的工具系统。Claude Desktop 发布时带有不同的系统。VS Code 的 Copilot 扩展有第三个。构建“Postgres 查询”工具的团队将同一工具编写了三次，每次针对不同主机的 API。重用它需要复制代码。

结果是一次性集成的寒武纪大爆发和生态系统速度的上限。

MCP 通过标准化线路格式来解决这个问题。单个 MCP 服务器在每个 MCP 客户端中工作：Claude Desktop、ChatGPT、Cursor、VS Code、Gemini、Goose、Zed、Windsurf，到 2026 年 4 月有 300 多个客户端。每月 1.1 亿次 SDK 下载。10,000 多个公共服务器。Linux 基金会于 2025 年 12 月在新的代理 AI 基金会下接管管理。

本阶段使用的规范版本是 **2025-11-25**。它添加了异步任务（SEP-1686）、URL 模式引出（SEP-1036）、带工具的采样（SEP-1577）、增量范围同意（SEP-835）和 OAuth 2.1 资源指示器语义。阶段 13 · 09 到 16 涵盖这些扩展。本课程仅限于基础。

## 概念

### 三个服务器原语

1. **工具。** 可调用操作。与阶段 13 · 01 中相同的四步循环。
2. **资源。** 公开的数据。可通过 URI 寻址的只读内容：`file:///path`、`db://query/...`、自定义方案。
3. **提示。** 可重用模板。主机 UI 中的斜杠命令；服务器提供模板，客户端填充参数。

### 三个客户端原语

4. **根。** 服务器被允许接触的 URI 集。客户端声明它们；服务器遵守它们。
5. **采样。** 服务器请求客户端的模型执行完成。启用服务器托管的智能体循环，无需服务器端 API 密钥。
6. **引出。** 服务器在中途要求客户端用户提供结构化输入。表单或 URL（SEP-1036）。

MCP 中的每个能力都恰好属于这六个之一。阶段 13 · 10 到 14 深入介绍每个原语。

### 线路格式：JSON-RPC 2.0

每条消息都是一个 JSON 对象，包含以下字段：

- 请求：`{jsonrpc: "2.0", id, method, params}`。
- 响应：`{jsonrpc: "2.0", id, result | error}`。
- 通知：`{jsonrpc: "2.0", method, params}` — 没有 `id`，不期望响应。

基础规范有大约 15 个方法，按原语分组。重要的有：

- `initialize` / `initialized`（握手）
- `tools/list`、`tools/call`
- `resources/list`、`resources/read`、`resources/subscribe`
- `prompts/list`、`prompts/get`
- `sampling/createMessage`（服务器到客户端）
- `notifications/tools/list_changed`、`notifications/resources/updated`、`notifications/progress`

### 三阶段生命周期

**阶段 1：初始化。**

客户端发送 `initialize`，包含其 `capabilities` 和 `clientInfo`。服务器响应其自己的 `capabilities`、`serverInfo` 和它使用的规范版本。客户端在消化响应后发送 `notifications/initialized`。从此时起，双方都可以根据协商的能力发送请求。

**阶段 2：操作。**

双向。客户端调用 `tools/list` 进行发现，然后调用 `tools/call` 进行调用。如果服务器声明了该能力，它可能会发送 `sampling/createMessage`。当其工具集发生更改时，服务器可能会发送 `notifications/tools/list_changed`。当用户更改根范围时，客户端可能会发送 `notifications/roots/list_changed`。

**阶段 3：关闭。**

任一方关闭传输。MCP 中没有结构化的关闭方法；传输（stdio 或 Streamable HTTP，阶段 13 · 09）承载连接结束信号。

### 能力协商

`initialize` 握手中的 `capabilities` 是契约。来自服务器的示例：

```json
{
  "tools": {"listChanged": true},
  "resources": {"subscribe": true, "listChanged": true},
  "prompts": {"listChanged": true}
}
```

服务器声明它可以发出 `tools/list_changed` 通知并支持 `resources/subscribe`。客户端通过声明自己的来同意：

```json
{
  "roots": {"listChanged": true},
  "sampling": {},
  "elicitation": {}
}
```

如果客户端不声明 `sampling`，服务器不得调用 `sampling/createMessage`。对称地：如果服务器不声明 `resources.subscribe`，客户端不得尝试订阅。

这就是防止生态系统漂移的原因。不支持采样的客户端仍然是有效的 MCP 客户端；不调用 `sampling` 的服务器仍然是有效的 MCP 服务器。它们只是不一起使用该功能。

### 结构化内容和错误形状

`tools/call` 返回一个类型化块的 `content` 数组：`text`、`image`、`resource`。阶段 13 · 14 向该列表添加 MCP 应用（`ui://` 交互式 UI）。

错误使用 JSON-RPC 错误代码。规范定义的补充：`-32002` “资源未找到”、`-32603` “内部错误”，加上 MCP 特定的错误数据作为 `error.data`。

### 客户端能力与工具调用细节

一个常见的混淆：`capabilities.tools` 是客户端是否支持工具列表更改通知。客户端是否将调用特定工具是运行时选择，由其模型驱动，而不是能力标志。能力标志是规范级别的契约。模型的选择是正交的。

### 为什么是 JSON-RPC 而不是 REST？

JSON-RPC 2.0（2010）是一个轻量级双向协议。REST 是客户端发起的。MCP 需要服务器发起的消息（采样、通知），因此具有对称请求/响应形状的 JSON-RPC 是自然的选择。JSON-RPC 也可以在 stdio 和 WebSocket/Streamable HTTP 上干净地组合，而无需重新发明 HTTP 的请求形状。

## 使用它

`code/main.py` 发布一个最小的 JSON-RPC 2.0 解析器和发出器，然后手动走完 `initialize` → `tools/list` → `tools/call` → `shutdown` 序列，打印每条消息。没有真正的传输；只有消息形状。与“进一步阅读”中链接的规范进行比较，以验证每个信封。

要看什么：

- `initialize` 双向声明能力；响应包含 `serverInfo` 和 `protocolVersion: "2025-11-25"`。
- `tools/list` 返回一个 `tools` 数组；每个条目包含 `name`、`description`、`inputSchema`。
- `tools/call` 使用 `params.name` 和 `params.arguments`。
- 响应 `content` 是 `{type, text}` 块的数组。

## 发布它

本课程生成 `outputs/skill-mcp-handshake-tracer.md`。给定 MCP 客户端-服务器交互的 pcap 风格转录，该技能用哪个原语、哪个生命周期阶段以及依赖哪个能力来注释每条消息。

## 练习

1. 运行 `code/main.py`。识别发生能力协商的行，并描述如果服务器不声明 `tools.listChanged` 会发生什么变化。

2. 扩展解析器以处理 `notifications/progress`。消息形状：`{method: "notifications/progress", params: {progressToken, progress, total}}`。在长时间运行的 `tools/call` 进行期间发出它，并确认客户端处理程序将显示进度条。

3. 从头到尾阅读 MCP 2025-11-25 规范——整个文档大约 80 页。识别大多数服务器不需要的一个能力标志。提示：它与资源订阅有关。

4. 在纸上勾勒一个假设的“cron 作业”功能将属于哪个原语。（提示：服务器希望客户端在计划的时间调用它。目前六个原语都不适合。）MCP 的 2026 路线图有一个为此起草的 SEP。

5. 解析 GitHub 上一个开放 MCP 服务器的一个会话日志。计算请求与响应与通知消息的数量。计算生命周期与操作的流量比例。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| MCP | “模型上下文协议” | 用于模型到工具发现和调用的开放协议 |
| 服务器原语 | “服务器公开的内容” | 工具（操作）、资源（数据）、提示（模板） |
| 客户端原语 | “客户端让服务器使用的内容” | 根（范围）、采样（LLM 回调）、引出（用户输入） |
| JSON-RPC 2.0 | “线路格式” | 对称的请求/响应/通知信封 |
| `initialize` 握手 | “能力协商” | 第一条消息对；服务器和客户端声明它们支持的功能 |
| `tools/list` | “发现” | 客户端向服务器询问其当前工具集 |
| `tools/call` | “调用” | 客户端要求服务器使用参数执行工具 |
| `notifications/*_changed` | “更改事件” | 服务器告诉客户端其原语列表已更改 |
| 内容块 | “类型化结果” | 工具结果中的 `{type: "text" \| "image" \| "resource" \| "ui_resource"}` |
| SEP | “规范演进提案” | 命名的草案提案（例如异步任务的 SEP-1686） |

## 进一步阅读

- [模型上下文协议 — 规范 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25) — 规范文档
- [模型上下文协议 — 架构概念](https://modelcontextprotocol.io/docs/concepts/architecture) — 六原语思维模型
- [Anthropic — 引入模型上下文协议](https://www.anthropic.com/news/model-context-protocol) — 2024 年 11 月发布文章
- [MCP 博客 — 首个 MCP 周年纪念](https://blog.modelcontextprotocol.io/posts/2025-11-25-first-mcp-anniversary/) — 一年回顾和 2025-11-25 规范变更
- [WorkOS — MCP 2025-11-25 规范更新](https://workos.com/blog/mcp-2025-11-25-spec-update) — SEP-1686、1036、1577、835 和 1724 的摘要