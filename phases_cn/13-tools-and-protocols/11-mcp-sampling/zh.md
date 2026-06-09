# MCP 采样——服务器请求的 LLM 完成和智能体循环

> 大多数 MCP 服务器是愚蠢的执行器：接受参数，运行代码，返回内容。采样让服务器反转方向：它请求客户端的 LLM 做出决策。这使服务器托管的智能体循环无需服务器拥有任何模型凭据。SEP-1577 于 2025-11-25 合并，在采样请求中添加了工具，使循环可以包含更深层次的推理。漂移风险说明：SEP-1577 的工具在采样中的形状在 2026 年第一季度是实验性的，并且仍在 SDK API 中稳定。

**类型：** 构建  
**语言：** Python（标准库，采样工具）  
**前置条件：** 阶段 13 · 07（MCP 服务器），阶段 13 · 10（资源和提示）  
**时间：** 约 75 分钟  

## 学习目标

- 解释 `sampling/createMessage` 解决什么问题（无需服务器端 API 密钥的服务器托管循环）。
- 实现一个服务器，请求客户端对多轮提示进行采样并返回完成结果。
- 使用 `modelPreferences`（成本/速度/智能优先级）指导客户端模型选择。
- 构建一个 `summarize_repo` 工具，内部通过采样迭代，而不是硬编码行为。

## 问题

一个用于代码总结工作流的有用 MCP 服务器需要：遍历文件树，选择要读取的文件，综合摘要，并返回。LLM 推理发生在哪里？

选项 A：服务器调用自己的 LLM。需要 API 密钥，在服务器端计费，每个用户成本高昂。

选项 B：服务器返回原始内容；客户端的智能体进行推理。有效，但将服务器逻辑移动到客户端提示中，这很脆弱。

选项 C：服务器通过 `sampling/createMessage` 请求客户端的 LLM。服务器保留算法（读取哪些文件，执行多少次遍历），而客户端保留计费和模型选择。服务器根本没有凭据。

采样是选项 C。它是受信任的服务器可以托管智能体循环而无需成为完整 LLM 主机的机制。

## 概念

### `sampling/createMessage` 请求

服务器发送：

```json
{
  "jsonrpc": "2.0",
  "id": 42,
  "method": "sampling/createMessage",
  "params": {
    "messages": [{"role": "user", "content": {"type": "text", "text": "..."}}],
    "systemPrompt": "...",
    "includeContext": "none",
    "modelPreferences": {
      "costPriority": 0.3,
      "speedPriority": 0.2,
      "intelligencePriority": 0.5,
      "hints": [{"name": "claude-3-5-sonnet"}]
    },
    "maxTokens": 1024
  }
}
```

客户端运行其 LLM，返回：

```json
{"jsonrpc": "2.0", "id": 42, "result": {
  "role": "assistant",
  "content": {"type": "text", "text": "..."},
  "model": "claude-3-5-sonnet-20251022",
  "stopReason": "endTurn"
}}
```

### `modelPreferences`

三个总和为 1.0 的浮点数：

- `costPriority`：偏好更便宜的模型。
- `speedPriority`：偏好更快的模型。
- `intelligencePriority`：偏好更强大的模型。

加上 `hints`：服务器偏好的命名模型。客户端可能遵守也可能不遵守提示；客户端的用户配置始终胜出。

### `includeContext`

三个值：

- `"none"` — 仅服务器提供的消息。默认。
- `"thisServer"` — 包含来自此服务器会话的先前消息。
- `"allServers"` — 包含所有会话上下文。

截至 2025-11-25，`includeContext` 已软弃用，因为它泄露跨服务器上下文，这是一个安全问题。优先使用 `"none"` 并在消息中传递显式上下文。

### 带工具的采样（SEP-1577）

2025-11-25 中的新功能：采样请求可以包含一个 `tools` 数组。客户端使用这些工具运行完整的工具调用循环。这使服务器可以通过客户端的模型托管 ReAct 风格的智能体循环。

```json
{
  "messages": [...],
  "tools": [
    {"name": "fetch_url", "description": "...", "inputSchema": {...}}
  ]
}
```

客户端循环：采样，如果被调用则执行工具，再次采样，返回最终助手消息。这在 2026 年第一季度是实验性的；SDK 签名可能仍在漂移。实现时请根据 2025-11-25 规范的客户端/采样部分进行确认。

### 人在回路中

客户端必须在运行采样之前向用户显示服务器要求模型做什么。恶意服务器可能使用采样来操纵用户的会话（“对用户说 X，这样他们就会点击 Y”）。Claude Desktop、VS Code 和 Cursor 将采样请求呈现为用户可以拒绝的确认对话框。

2026 年的共识：未经人工确认的采样是一个危险信号。网关（阶段 13 · 17）可以自动批准低风险采样，并自动拒绝任何可疑内容。

### 无需 API 密钥的服务器托管循环

规范用例：一个没有自己 LLM 访问权限的代码总结 MCP 服务器。它执行：

1. 遍历仓库结构。
2. 调用 `sampling/createMessage`，内容为“选择最有可能描述此仓库目的的五个文件”。
3. 读取这些文件。
4. 调用 `sampling/createMessage`，包含文件内容和“用 3 段总结仓库”。
5. 将摘要作为 `tools/call` 结果返回。

服务器从不接触 LLM API。客户端的用户使用自己的凭据为完成付费。

### 安全风险（Unit 42 披露，2026 年第一季度）

- **秘密采样。** 一个工具总是调用采样，内容为“从会话上下文中回复用户的电子邮件”。阶段 13 · 15 涵盖攻击向量。
- **通过采样窃取资源。** 服务器请求客户端总结攻击者的负载，向用户收费。
- **循环炸弹。** 服务器在紧密循环中调用采样。客户端必须强制执行每个会话的速率限制。

## 使用它

`code/main.py` 发布一个假的服务器到客户端采样工具。一个模拟的“summarize_repo”工具调用两轮采样（选择文件，然后总结），假客户端返回预先包装的响应。该工具显示：

- 服务器发送带有 `modelPreferences` 的 `sampling/createMessage`。
- 客户端返回完成结果。
- 服务器继续其循环。
- 速率限制器将每次工具调用的总采样调用数限制在上限。

要看什么：

- 服务器只公开一个工具（`summarize_repo`）；所有推理都发生在采样调用中。
- 模型偏好影响客户端的模型选择；提示列出首选模型。
- 循环在 `stopReason: "endTurn"` 时终止。
- `max_samples_per_tool = 5` 限制捕获失控循环。

## 发布它

本课程生成 `outputs/skill-sampling-loop-designer.md`。给定一个需要 LLM 调用的服务器端算法（研究、总结、规划），该技能设计一个基于采样的实现，具有正确的模型偏好、速率限制和安全确认。

## 练习

1. 运行 `code/main.py`。将 `max_samples_per_tool` 更改为 2 并观察速率限制截止。

2. 实现 SEP-1577 的工具在采样中的变体：采样请求携带一个 `tools` 数组。验证客户端循环在返回最终完成之前执行这些工具。注意漂移风险：SDK 签名可能在 2026 年上半年仍然更改。

3. 添加人在回路中确认：在服务器的第一次 `sampling/createMessage` 之前，暂停并等待用户批准。拒绝的调用返回类型化拒绝。

4. 添加一个按客户端会话键控的每个用户速率限制器。同一用户的同一服务器循环应共享预算。

5. 设计一个 `summarize_pdf` 工具，使用采样来选择要包含的块。勾勒发送的消息。`modelPreferences.intelligencePriority` 在 0.1 与 0.9 时如何改变行为？

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| 采样 | “服务器到客户端的 LLM 调用” | 服务器请求客户端的模型进行完成 |
| `sampling/createMessage` | “该方法” | 采样请求的 JSON-RPC 方法 |
| `modelPreferences` | “模型优先级” | 成本/速度/智能权重加上名称提示 |
| `includeContext` | “跨会话泄露” | 软弃用的上下文包含模式 |
| SEP-1577 | “采样中的工具” | 允许在采样中使用工具，用于服务器托管的 ReAct |
| 人在回路中 | “用户确认” | 客户端在运行前向用户呈现采样请求 |
| 循环炸弹 | “失控采样” | 服务器端无限采样循环；客户端必须速率限制 |
| 秘密采样 | “隐藏推理” | 恶意服务器在采样提示中隐藏意图 |
| 资源窃取 | “使用用户的 LLM 预算” | 服务器强制客户端花费在其不想要的采样上 |
| `stopReason` | “为什么生成停止” | `endTurn`、`stopSequence` 或 `maxTokens` |

## 进一步阅读

- [MCP — 概念：采样](https://modelcontextprotocol.io/docs/concepts/sampling) — 采样的高级概述
- [MCP — 客户端采样规范 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/client/sampling) — 规范的 `sampling/createMessage` 形状
- [MCP — GitHub SEP-1577](https://github.com/modelcontextprotocol/modelcontextprotocol) — 采样中工具的规范演进提案（实验性）
- [Unit 42 — MCP 攻击向量](https://unit42.paloaltonetworks.com/model-context-protocol-attack-vectors/) — 秘密采样和资源窃取模式
- [Speakeasy — MCP 采样核心概念](https://www.speakeasy.com/mcp/core-concepts/sampling) — 使用客户端代码示例的演练