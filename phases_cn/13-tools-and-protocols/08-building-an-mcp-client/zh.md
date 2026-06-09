# 构建 MCP 客户端——发现、调用、会话管理

> 大多数 MCP 内容发布服务器教程并对客户端挥手带过。客户端代码是复杂编排所在的地方：进程生成、能力协商、跨多个服务器的工具列表合并、采样回调、重新连接和命名空间冲突解决。本课程构建一个多服务器客户端，将三个不同的 MCP 服务器提升为模型的一个扁平工具命名空间。

**类型：** 构建  
**语言：** Python（标准库，多服务器 MCP 客户端）  
**前置条件：** 阶段 13 · 07（构建 MCP 服务器）  
**时间：** 约 75 分钟  

## 学习目标

- 将 MCP 服务器作为子进程生成，完成 `initialize`，并发送 `notifications/initialized`。
- 维护每个服务器的会话状态（能力、工具列表、最后看到的通知 ID）。
- 将跨多个服务器的工具列表合并到一个命名空间中，并处理冲突。
- 将工具调用路由到拥有它的服务器，并重组响应。

## 问题

一个真正的智能体主机（Claude Desktop、Cursor、Goose、Gemini CLI）一次加载多个 MCP 服务器。用户可能同时运行文件系统服务器、Postgres 服务器和 GitHub 服务器。客户端的工作：

1. 生成每个服务器。
2. 独立握手每个服务器。
3. 在每个服务器上调用 `tools/list` 并扁平化结果。
4. 当模型发出 `notes_search` 时，在合并的命名空间中查找它并路由到正确的服务器。
5. 处理来自任何服务器的通知（`tools/list_changed`），而不阻塞。
6. 在传输失败时重新连接。

手动完成所有这些是将“玩具”与“可用”区分开来的东西。官方 SDK 包装了这个，但思维模型必须是你自己的。

## 概念

### 子进程生成

`subprocess.Popen`，设置 `stdin=PIPE, stdout=PIPE, stderr=PIPE`。设置 `bufsize=1` 并使用文本模式进行逐行读取。每个服务器是一个进程；客户端为每个服务器保持一个 `Popen` 句柄。

### 每个服务器的会话状态

每个服务器的 `Session` 对象包含：

- `process` — Popen 句柄。
- `capabilities` — 服务器在 `initialize` 时声明的内容。
- `tools` — 最后一次 `tools/list` 的结果。
- `pending` — 请求 ID 到等待响应的 promise/future 的映射。

请求本质上是异步的；在服务器 B 调用中途发送到服务器 A 的 `tools/call` 不能阻塞。使用带有队列的线程或 asyncio。

### 合并的命名空间

当客户端看到聚合的工具列表时，名称可能冲突。两个服务器可能都公开 `search`。客户端有三个选项：

1. **按服务器名称加前缀。** `notes/search`、`files/search`。清晰但难看。
2. **静默先到先得。** 后来服务器的 `search` 覆盖早期的。有风险；隐藏冲突。
3. **冲突拒绝。** 拒绝加载第二个服务器；通知用户。对安全敏感的主机最安全。

Claude Desktop 使用按服务器加前缀。Cursor 使用冲突拒绝并给出明确错误。VS Code MCP 也采用按服务器加前缀。

### 路由

合并后，分发表将 `tool_name -> session` 映射。模型按名称发出调用；客户端找到会话并向该服务器的 stdin 写入 `tools/call` 消息，然后等待响应。

### 采样回调

如果服务器在 `initialize` 时声明了 `sampling` 能力，它可能会发送 `sampling/createMessage`，要求客户端运行其 LLM。客户端必须：

1. 阻止对该服务器的进一步请求，直到采样解决，或者如果其实现支持并发，则使用管道。
2. 调用其 LLM 提供商。
3. 将响应发送回服务器。

课程 11 介绍端到端的采样。本课程为了完整性而存根。

### 通知处理

`notifications/tools/list_changed` 意味着重新调用 `tools/list`。`notifications/resources/updated` 意味着如果资源正在使用，则重新读取它。通知不得产生响应——不要尝试确认它们。

一个常见的客户端错误：在 `tools/call` 上阻塞读取循环，而通知停留在流中。使用一个后台读取器线程，将每条消息推送到队列中；主线程出队并分发。

### 重新连接

传输可能失败：服务器崩溃、操作系统杀死进程、stdio 管道断裂。客户端在 stdout 上检测到 EOF 并将会话视为死亡。选项：

- 静默重启服务器并重新握手。对于纯只读服务器可以。
- 向用户呈现失败。对于具有用户可见会话的有状态服务器可以。

阶段 13 · 09 介绍 Streamable HTTP 重新连接语义；stdio 更简单。

### 保活和会话 ID

Streamable HTTP 使用 `Mcp-Session-Id` 头。Stdio 没有会话 ID — 进程身份就是会话。保活 ping 是可选的；stdio 管道在不活动下不会中断。

## 使用它

`code/main.py` 作为子进程生成三个模拟 MCP 服务器，与每个握手，合并它们的工具列表，并将工具调用路由到正确的服务器。“服务器”实际上是运行玩具响应器的其他 Python 进程（没有真正的 LLM）。运行它以查看：

- 三个初始化，每个都有自己的能力集。
- 三个 `tools/list` 结果合并到一个 7 工具的命名空间中。
- 基于工具名称的路由决策。
- 通过命名空间加前缀防止的冲突。

要看什么：

- `Session` 数据类干净地保持每个服务器的状态。
- 后台读取器线程从 stdout 出队每一行，而不阻塞主线程。
- 分发表是一个简单的 `dict[str, Session]`。
- 冲突处理是显式的：当两个服务器声明相同的名称时，后一个使用前缀重命名。

## 发布它

本课程生成 `outputs/skill-mcp-client-harness.md`。给定一个声明性的 MCP 服务器列表（名称、命令、参数），该技能生成一个工具，生成它们，合并工具列表，并提供一个具有冲突解决功能的路由函数。

## 练习

1. 运行 `code/main.py` 并观察服务器生成日志。用 SIGTERM 杀死一个模拟服务器进程，并观察客户端如何检测 EOF 并将该会话标记为死亡。

2. 实现命名空间加前缀。当两个服务器公开 `search` 时，将第二个重命名为 `<server>/search`。更新分发表并验证工具调用正确路由。

3. 添加一个连接池风格的退避用于服务器重启：连续失败时指数退避，上限 30 秒，在三次失败后向用户发出通知。

4. 勾勒一个支持 100 个并发 MCP 服务器的客户端。什么数据结构替换了简单的分发 dict？（提示：用于前缀命名空间的 trie，加上每个服务器工具数量的指标。）

5. 将客户端移植到官方 MCP Python SDK。SDK 包装 `stdio_client` 和 `ClientSession`。代码应从大约 200 行缩减到大约 40 行，同时保留多服务器路由。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| MCP 客户端 | “智能体主机” | 生成服务器并编排工具调用的进程 |
| 会话 | “每个服务器的状态” | 能力、工具列表和待处理请求簿记 |
| 合并的命名空间 | “一个工具列表” | 所有活动服务器的扁平工具名称集 |
| 命名空间冲突 | “两个服务器相同工具” | 客户端必须加前缀、拒绝或先到先得处理重复项 |
| 路由 | “谁得到这个调用？” | 从工具名称到拥有服务器的分发 |
| 后台读取器 | “非阻塞 stdout” | 将服务器 stdout 排入队列的线程或任务 |
| 采样回调 | “LLM 即服务” | 客户端处理来自服务器的 `sampling/createMessage` |
| `notifications/*_changed` | “原语已更改” | 信号客户端必须重新发现或重新读取 |
| 重新连接策略 | “服务器死亡时” | 传输失败时的重启语义 |
| Stdio 会话 | “进程 = 会话” | 没有会话 ID；子进程生命周期就是会话 |

## 进一步阅读

- [模型上下文协议 — 客户端规范](https://modelcontextprotocol.io/specification/2025-11-25/client) — 规范客户端行为
- [MCP — 快速入门客户端指南](https://modelcontextprotocol.io/quickstart/client) — 使用 Python SDK 的 hello-world 客户端教程
- [MCP Python SDK — 客户端模块](https://github.com/modelcontextprotocol/python-sdk) — 参考 `ClientSession` 和 `stdio_client`
- [MCP TypeScript SDK — 客户端](https://github.com/modelcontextprotocol/typescript-sdk) — TS 并行
- [VS Code — 扩展中的 MCP](https://code.visualstudio.com/api/extension-guides/ai/mcp) — VS Code 如何在单个编辑器主机中多路复用多个 MCP 服务器