# MCP 资源和提示——超越工具的上下文暴露

> 工具获得了 90% 的 MCP 关注。其他两个服务器原语解决不同的问题。资源公开数据供读取；提示公开可重用模板作为斜杠命令。许多服务器应该使用资源而不是将读取包装在工具中，使用提示而不是在客户端提示中硬编码工作流。本课程命名决策规则并介绍 `resources/*` 和 `prompts/*` 消息。

**类型：** 构建  
**语言：** Python（标准库，资源 + 提示处理程序）  
**前置条件：** 阶段 13 · 07（MCP 服务器）  
**时间：** 约 45 分钟  

## 学习目标

- 决定为给定领域将能力公开为工具、资源还是提示。
- 实现 `resources/list`、`resources/read`、`resources/subscribe` 并处理 `notifications/resources/updated`。
- 实现带有参数模板的 `prompts/list` 和 `prompts/get`。
- 识别主机何时将提示呈现为斜杠命令 vs 自动注入的上下文。

## 问题

一个笔记应用的简单 MCP 服务器将所有内容公开为工具：`notes_read`、`notes_list`、`notes_search`。这将每次数据访问包装在模型驱动的工具调用中。后果：

- 模型必须决定是否为每个可能从上下文中受益的查询调用 `notes_read`。
- 只读内容无法被订阅或流式传输到主机的侧面板。
- 客户端 UI（Claude Desktop 的资源附件面板、Cursor 的“包含文件”选择器）无法呈现数据。

正确的划分：将数据公开为资源，将更改或计算操作公开为工具，将可重用的多步骤工作流公开为提示。每个原语都有其用户体验的可用性和访问模式。

## 概念

### 工具 vs 资源 vs 提示——决策规则

| 能力 | 原语 |
|------|------|
| 用户想要搜索、过滤或转换数据 | 工具 |
| 用户希望主机将此数据作为上下文包含 | 资源 |
| 用户想要一个可以重新运行的模板化工作流 | 提示 |

指导原则：如果模型会受益于在每个相关查询上调用它，则是工具。如果用户会受益于将其附加到对话中，则是资源。如果整个多步骤工作流是用户想要重用的单元，则是提示。

### 资源

`resources/list` 返回 `{resources: [{uri, name, mimeType, description?}]}`。`resources/read` 接受 `{uri}` 并返回 `{contents: [{uri, mimeType, text | blob}]}`。

URI 可以是任何可寻址的内容：

- `file:///Users/alice/notes/mcp.md`
- `postgres://my-db/query/SELECT ...`
- `notes://note-14`（自定义方案）
- `memory://session-2026-04-22/recent`（服务器特定）

`contents[]` 支持文本和二进制。二进制使用 `blob` 作为 base64 编码的字符串，加上 `mimeType`。

### 资源订阅

在能力中声明 `{resources: {subscribe: true}}`。客户端调用 `resources/subscribe {uri}`。当资源更改时，服务器发送 `notifications/resources/updated {uri}`。客户端重新读取。

用例：资源是磁盘上文件的笔记服务器；文件监视器触发更新通知；Claude Desktop 在主机外部编辑文件时将其重新拉入上下文。

### 资源模板（2025-11-25 补充）

`resourceTemplates` 让你公开一个参数化的 URI 模式：`notes://{id}`，其中 `id` 作为完成目标。客户端可以在资源选择器中自动完成 ID。

### 提示

`prompts/list` 返回 `{prompts: [{name, description, arguments?}]}`。`prompts/get` 接受 `{name, arguments}` 并返回 `{description, messages: [{role, content}]}`。

提示是一个模板，填充为主机提供给其模型的消息列表。例如，一个 `code_review` 提示接受一个 `file_path` 参数，并返回三消息序列：一条系统消息、一条包含文件正文的用户消息，以及一条带有推理模板的助手启动消息。

### 主机和提示

Claude Desktop、VS Code 和 Cursor 在聊天 UI 中将提示呈现为斜杠命令。用户输入 `/code_review` 并从表单中选择参数。服务器的提示是“用户快捷方式”和“发送给模型的完整提示”之间的契约。

并非每个客户端都支持提示 — 检查能力协商。声明了提示能力但客户端不支持提示的服务器根本不会看到斜杠命令。

### “列表已更改”通知

当集合发生更改时，资源和提示都会发出 `notifications/list_changed`。刚刚导入 20 个新笔记的笔记服务器发出 `notifications/resources/list_changed`；客户端重新调用 `resources/list` 以获取新增内容。

### 内容类型约定

对于文本：`mimeType: "text/plain"`、`text/markdown`、`application/json`。
对于二进制：`image/png`、`application/pdf`，加上 `blob` 字段。
对于 MCP 应用（课程 14）：`ui://` URI 中的 `text/html;profile=mcp-app`。

### 动态资源

资源 URI 不必对应于静态文件。`notes://recent` 可以在每次读取时返回最新的五个笔记。`db://query/users/active` 可以执行参数化查询。服务器可以自由地动态计算内容。

规则：如果客户端可以按 URI 缓存，则 URI 必须是稳定的。如果计算是一次性的，URI 应包含时间戳或随机数，以便客户端缓存不会过时。

### 订阅 vs 轮询

支持订阅的客户端通过 `notifications/resources/updated` 获取服务器推送。不支持订阅的客户端或主机通过重新读取进行轮询。两者都符合规范。服务器的能力声明告诉客户端它支持哪个。

订阅的成本：服务器上的每个会话状态（谁订阅了什么）。保持订阅集有界；断开连接的客户端应超时。

### 提示 vs 系统提示

MCP 中的提示不是系统提示。主机的系统提示（其自己的操作说明）和 MCP 提示（用户调用的服务器提供的模板）并存。行为良好的客户端从不允许服务器提示覆盖其自己的系统提示；它将它们分层。

## 使用它

`code/main.py` 扩展了课程 07 中的笔记服务器，增加了：

- 每个笔记的资源（`notes://note-1` 等），支持 `resources/subscribe`。
- 一个 `review_note` 提示，渲染为三消息模板。
- 一个文件监视器模拟，在笔记被修改时发出 `notifications/resources/updated`。
- 一个 `notes://recent` 动态资源，始终返回最新的五个笔记。

运行演示以查看完整流程。

## 发布它

本课程生成 `outputs/skill-primitive-splitter.md`。给定一个提议的 MCP 服务器，该技能将每个能力分类为工具/资源/提示，并给出理由。

## 练习

1. 运行 `code/main.py`。观察初始资源列表，然后触发笔记编辑，并验证 `notifications/resources/updated` 事件触发。

2. 添加一个 `resources/list_changed` 发出器：当创建新笔记时，发送通知，以便客户端重新发现。

3. 为 GitHub MCP 服务器设计三个提示：`summarize_pr`、`triage_issue`、`release_notes`。每个都有参数模式。提示正文应无需进一步编辑即可运行。

4. 获取课程 07 服务器中的一个现有工具，并分类它是否应该仍然是工具，还是应该拆分为资源加工具对。用一句话证明。

5. 阅读规范的 `server/resources` 和 `server/prompts` 部分。识别 `resources/read` 中一个很少填充但规范支持的字段。提示：查看资源内容上的 `_meta`。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| 资源 | “公开的数据” | 主机可以读取的 URI 可寻址内容 |
| 资源 URI | “数据指针” | 方案前缀的标识符（`file://`、`notes://` 等） |
| `resources/subscribe` | “监视更改” | 客户端选择加入的服务器推送更新，用于特定 URI |
| `notifications/resources/updated` | “资源已更改” | 告诉客户端已订阅的资源有新内容的信号 |
| 资源模板 | “参数化 URI” | 带有用于主机选择器的完成提示的 URI 模式 |
| 提示 | “斜杠命令模板” | 带有参数槽的命名多消息模板 |
| 提示参数 | “模板输入” | 主机在渲染前收集的类型化参数 |
| `prompts/get` | “渲染模板” | 服务器返回填充的消息列表 |
| 内容块 | “类型化块” | `{type: text \| image \| resource \| ui_resource}` |
| 斜杠命令 UX | “用户快捷方式” | 主机将提示呈现为以 `/` 开头的命令 |

## 进一步阅读

- [MCP — 概念：资源](https://modelcontextprotocol.io/docs/concepts/resources) — 资源 URI、订阅和模板
- [MCP — 概念：提示](https://modelcontextprotocol.io/docs/concepts/prompts) — 提示模板和斜杠命令集成
- [MCP — 服务器资源规范 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/server/resources) — 完整的 `resources/*` 消息参考
- [MCP — 服务器提示规范 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/server/prompts) — 完整的 `prompts/*` 消息参考
- [MCP — 协议信息站点：资源](https://modelcontextprotocol.info/docs/concepts/resources/) — 扩展官方文档的社区指南