# A2A——代理到代理协议

> MCP 是代理到工具。A2A（Agent2Agent）是代理到代理——一个开放协议，让在不同框架上构建的不透明代理协作。由 Google 于 2025 年 4 月发布，2025 年 6 月捐赠给 Linux 基金会，2026 年 4 月达到 v1.0，拥有 150 多个支持者，包括 AWS、Cisco、Microsoft、Salesforce、SAP 和 ServiceNow。它吸收了 IBM 的 ACP 并添加了 AP2 支付扩展。本课程介绍代理卡、任务生命周期和两个传输绑定。

**类型：** 构建  
**语言：** Python（标准库，代理卡 + 任务工具）  
**前置条件：** 阶段 13 · 06（MCP 基础），阶段 13 · 08（MCP 客户端）  
**时间：** 约 75 分钟  

## 学习目标

- 区分代理到工具（MCP）和代理到代理（A2A）用例。
- 在 `/.well-known/agent.json` 发布带有技能和端点元数据的代理卡。
- 走完任务生命周期（已提交 → 进行中 → 需要输入 → 已完成 / 失败 / 已取消 / 已拒绝）。
- 使用带有部分（文本、文件、数据）的消息和工件作为输出。

## 问题

客户服务代理需要将报告写作委托给专门的写作代理。A2A 之前的选项：

- 自定义 REST API。有效但每个配对都是一次性的。
- 共享代码库。要求两个代理运行相同的框架。
- MCP。不合适：MCP 用于调用工具，而不是用于两个代理在保留每个代理的不透明内部推理的同时协作。

A2A 填补了这一差距。它将交互建模为一个代理向另一个代理发送任务，具有生命周期、消息和工件。被调用代理的内部状态保持不透明——调用者只看到任务状态转换和最终输出。

A2A 是“让跨框架的代理相互通信”的协议。它不替代 MCP；两者是互补的。

## 概念

### 代理卡

每个符合 A2A 的代理在 `/.well-known/agent.json` 发布一张卡：

```json
{
  "schemaVersion": "1.0",
  "name": "research-agent",
  "description": "Summarizes academic papers and drafts citations.",
  "url": "https://research.example.com/a2a",
  "version": "1.2.0",
  "skills": [
    {
      "id": "summarize_paper",
      "name": "Summarize a paper",
      "description": "Read a paper PDF and produce a 3-paragraph summary.",
      "inputModes": ["text", "file"],
      "outputModes": ["text", "artifact"]
    }
  ],
  "capabilities": {"streaming": true, "pushNotifications": true}
}
```

发现基于 URL：获取卡，了解 A2A 端点的 URL，枚举技能。

### 签名代理卡（AP2）

AP2 扩展（2025 年 9 月）为代理卡添加了加密签名。发布者用 JWT 签名自己的卡；消费者验证。防止冒名顶替。

### 任务生命周期

```
submitted -> working -> completed | failed | canceled | rejected
             -> input_required -> working (通过消息循环)
```

客户端通过 `tasks/send` 发起。被调用代理通过状态转换；客户端通过 SSE 订阅状态更新或轮询。

### 消息和部分

一条消息携带一个或多个部分：

- `text` — 纯文本内容。
- `file` — base64 二进制大对象，带有 mimeType。
- `data` — 类型化 JSON 负载（被调用代理的结构化输入）。

示例：

```json
{
  "role": "user",
  "parts": [
    {"type": "text", "text": "Summarize this paper."},
    {"type": "file", "file": {"name": "paper.pdf", "mimeType": "application/pdf", "bytes": "..."}},
    {"type": "data", "data": {"targetLength": "3 paragraphs"}}
  ]
}
```

### 工件

输出是工件，而不是原始字符串。工件是命名的、类型化的输出：

```json
{
  "name": "summary",
  "parts": [{"type": "text", "text": "..."}],
  "mimeType": "text/markdown"
}
```

工件可以作为块流式传输。调用者累积。

### 两个传输绑定

1. **HTTP 上的 JSON-RPC。** `/a2a` 端点，POST 用于请求，可选 SSE 用于流式传输。默认绑定。
2. **gRPC。** 用于 gRPC 是原生的企业环境。

两个绑定承载相同的逻辑消息形状。

### 不透明性保留

一个关键设计原则：被调用代理的内部状态是不透明的。调用者看到任务状态和工件。被调用代理的思维链、其工具调用、其子代理委托——全部不可见。这与 MCP 不同，MCP 中的工具调用是透明的。

理由：A2A 使竞争对手能够在不透露内部信息的情况下协作。A2A 可以是“调用这个客户服务代理”，而调用者不需要了解该代理如何实现服务。

### 时间线

- **2025-04-09。** Google 宣布 A2A。
- **2025-06-23。** 捐赠给 Linux 基金会。
- **2025-08。** 吸收 IBM 的 ACP。
- **2025-09。** AP2 扩展（代理支付）发布。
- **2026-04。** v1.0 发布，拥有 150 多个支持组织。

### 与 MCP 的关系

| 维度 | MCP | A2A |
|------|-----|-----|
| 用例 | 代理到工具 | 代理到代理 |
| 不透明性 | 透明工具调用 | 不透明内部推理 |
| 典型调用者 | 代理运行时 | 另一个代理 |
| 状态 | 工具调用结果 | 具有生命周期的任务 |
| 授权 | OAuth 2.1（阶段 13 · 16） | JWT 签名代理卡（AP2） |
| 传输 | Stdio / Streamable HTTP | HTTP 上的 JSON-RPC / gRPC |

当你想调用特定工具时使用 MCP。当你想将整个任务委托给另一个代理时使用 A2A。许多生产系统两者都使用：代理在其工具层使用 MCP，在协作层使用 A2A。

## 使用它

`code/main.py` 实现一个最小的 A2A 工具：研究代理发布其卡，写作代理接收带有包含 PDF 和文本指令的部分的 `tasks/send`，通过进行中 → 需要输入 → 进行中 → 已完成进行转换，并返回文本工件。全部标准库；使用内存传输以专注于消息形状。

要看什么：

- 代理卡 JSON 形状。
- 任务 ID 分配和状态转换。
- 具有混合类型部分的消息。
- 任务中途的需要输入分支。
- 完成时的工件返回。

## 发布它

本课程生成 `outputs/skill-a2a-agent-spec.md`。给定一个应该可被其他代理调用的新代理，该技能生成代理卡 JSON、技能模式和端点蓝图。

## 练习

1. 运行 `code/main.py`。跟踪完整的任务生命周期，包括被调用代理要求澄清的需要输入暂停。

2. 添加签名代理卡。使用卡的规范 JSON 上的 HMAC 进行签名。编写验证器并确认它在更改的卡上失败。

3. 实现任务流式传输：写作代理通过 SSE 发出三个增量工件块，调用者累积它们。

4. 设计一个包装 MCP 服务器的 A2A 代理。将每个 MCP 工具映射到一个 A2A 技能。注意权衡——失去了什么不透明性？

5. 阅读 A2A v1.0 公告，并识别截至 2026 年 4 月尚未被任何框架实现的一个功能。（提示：它涉及多跳任务委托。）

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| A2A | “代理到代理协议” | 用于不透明代理协作的开放协议 |
| 代理卡 | “`.well-known/agent.json`” | 发布的元数据，描述代理的技能和端点 |
| 技能 | “可调用单元” | 代理支持的命名操作（类似于 MCP 工具） |
| 任务 | “委托单元” | 具有生命周期和最终工件的工作项 |
| 消息 | “任务输入” | 携带部分（文本、文件、数据） |
| 部分 | “类型化块” | 消息的 `text` / `file` / `data` 元素 |
| 工件 | “任务输出” | 完成时返回的命名的、类型化的输出 |
| AP2 | “代理支付协议” | 用于信任和支付的签名代理卡扩展 |
| 不透明性 | “黑盒协作” | 被调用代理的内部对调用者隐藏 |
| 需要输入 | “任务暂停” | 代理需要更多信息时的生命周期状态 |

## 进一步阅读

- [a2a-protocol.org](https://a2a-protocol.org/latest/) — 规范的 A2A 规范
- [a2aproject/A2A — GitHub](https://github.com/a2aproject/A2A) — 参考实现和 SDK
- [Linux 基金会 — A2A 发布新闻稿](https://www.linuxfoundation.org/press/linux-foundation-launches-the-agent2agent-protocol-project-to-enable-secure-intelligent-communication-between-ai-agents) — 2025 年 6 月治理转移
- [Google Cloud — A2A 协议升级](https://cloud.google.com/blog/products/ai-machine-learning/agent2agent-protocol-is-getting-an-upgrade) — 路线图和合作伙伴势头
- [Google Dev — A2A 1.0 里程碑](https://discuss.google.dev/t/the-a2a-1-0-milestone-ensuring-and-testing-backward-compatibility/352258) — v1.0 发布说明和向后兼容性指南