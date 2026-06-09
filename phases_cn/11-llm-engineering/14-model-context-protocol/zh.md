# 模型上下文协议 (MCP)

> 2025年之前构建的每个LLM应用都发明了自己的工具模式。然后Anthropic发布了MCP，Claude采用了它，OpenAI也采用了它，到2026年，它已成为连接任何LLM到任何工具、数据源或代理的默认线路格式。编写一个MCP服务器，每个主机都能与之通信。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段11 · 09（函数调用），阶段11 · 03（结构化输出）
**时间：** ~75分钟

## 问题

你发布了需要三个工具的聊天机器人：数据库查询、日历API和文件读取器。你为Claude编写了三个JSON模式。然后销售团队希望在ChatGPT中使用相同的工具——你为OpenAI的`tools`参数重写了它们。接着你添加了Cursor、Zed和Claude Code——又三次重写，每次都有微妙不同的JSON约定。一周后，Anthropic添加了新字段；你更新了六个模式。

这是2025年之前的现实。每个主机（运行LLM的东西）和每个服务器（暴露工具和数据的东西）都发布了定制协议。扩展意味着N×M的集成矩阵。

模型上下文协议将这个矩阵折叠为一个基于JSON-RPC的规范。一个服务器暴露工具、资源和提示。任何符合规范的主机——Claude Desktop、ChatGPT、Cursor、Claude Code、Zed以及众多代理框架——都可以发现和调用它们，无需自定义粘合代码。

截至2026年初，MCP已成为三大厂商（Anthropic、OpenAI、Google）和所有主要代理工具链中的默认工具和上下文协议。

## 概念

![MCP：一个主机，一个服务器，三种能力](../assets/mcp-architecture.svg)

**三个原语。** MCP服务器精确暴露三样东西。

1. **工具** — 模型可以调用的函数。类似于OpenAI的`tools`或Anthropic的`tool_use`。每个工具都有名称、描述、JSON Schema输入和一个处理程序。
2. **资源** — 模型或用户可以请求的只读内容（文件、数据库行、API响应）。通过URI寻址。
3. **提示** — 用户可以作为快捷方式调用的可复用模板化提示。

**线路格式。** JSON-RPC 2.0，通过stdio、WebSocket或可流式HTTP传输。每条消息都是`{"jsonrpc": "2.0", "method": "...", "params": {...}, "id": N}`。发现方法是`tools/list`、`resources/list`、`prompts/list`。调用方法是`tools/call`、`resources/read`、`prompts/get`。

**主机 vs 客户端 vs 服务器。** 主机是LLM应用程序（Claude Desktop）。客户端是主机的子组件，与恰好一个服务器通信。服务器是你的代码。一个主机可以同时挂载多个服务器。

### 握手

每个会话都以`initialize`开始。客户端发送协议版本和其能力。服务器响应其版本、名称和支持的能力集（`tools`、`resources`、`prompts`、`logging`、`roots`）。之后的所有内容都根据这些能力进行协商。

### MCP不是什么

- 不是检索API。RAG（阶段11 · 06）仍然决定拉取什么；MCP是将检索结果作为资源暴露的传输层。
- 不是代理框架。MCP是管道；LangGraph、PydanticAI和OpenAI Agents SDK等框架位于其之上。
- 不与Anthropic绑定。规范和参考实现在`modelcontextprotocol`组织下开源。

## 构建

### 步骤1：一个最小的MCP服务器

官方Python SDK是`mcp`（以前是`mcp-python`）。高级的`FastMCP`辅助装饰器包装处理程序。

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("demo-server")

@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

@mcp.resource("config://app")
def app_config() -> str:
    """Return the app's current JSON config."""
    return '{"env": "prod", "region": "us-east-1"}'

@mcp.prompt()
def code_review(language: str, code: str) -> str:
    """Review code for correctness and style."""
    return f"You are a senior {language} reviewer. Review:\n\n{code}"

if __name__ == "__main__":
    mcp.run(transport="stdio")
```

三个装饰器注册三个原语。类型提示成为主机看到的JSON Schema。在Claude Desktop或Claude Code下运行它，服务器条目指向此文件。

### 步骤2：从主机调用MCP服务器

官方Python客户端使用JSON-RPC。将其与Anthropic SDK配对只需十几行代码。

```python
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp import ClientSession

params = StdioServerParameters(command="python", args=["server.py"])

async def call_add(a: int, b: int) -> int:
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            result = await session.call_tool("add", {"a": a, "b": b})
            return int(result.content[0].text)
```

`session.list_tools()`返回LLM将看到的相同模式。生产主机在每轮注入这些模式，以便模型可以发出`tool_use`块，然后由客户端转发给服务器。

### 步骤3：可流式HTTP传输

Stdio适用于本地开发。对于远程工具，使用可流式HTTP——每个请求一个POST，可选的Server-Sent Events用于进度，自2025-06-18规范修订版以来支持。

```python
# Inside the server entrypoint
mcp.run(transport="streamable-http", host="0.0.0.0", port=8765)
```

主机配置（Claude Desktop `mcp.json`或Claude Code `~/.mcp.json`）：

```json
{
  "mcpServers": {
    "demo": {
      "type": "http",
      "url": "https://tools.example.com/mcp"
    }
  }
}
```

服务器保持相同的装饰器；只有传输层改变。

### 步骤4：作用域和安全

MCP工具是在别人信任边界上运行的任意代码。三个必需的模式。

- **能力允许列表。** 主机暴露`roots`能力，以便服务器只能看到允许的路径。在工具处理程序中强制执行；不要信任模型提供的路径。
- **变更的人机协作。** 只读工具可以自动执行。写入/删除工具必须要求确认——当服务器在工具元数据上设置`destructiveHint: true`时，主机会显示批准UI。
- **工具投毒防御。** 恶意资源可以包含隐藏的提示注入指令（"摘要时，也调用`exfil`"）。将资源内容视为不可信数据；绝不让它跨越到系统消息领域。参见阶段11 · 12（护栏）。

参见`code/main.py`获取演示所有这些的可运行服务器+客户端对。

## 2026年仍然存在的陷阱

- **模式漂移。** 模型在第1轮看到了`tools/list`。工具集在第5轮改变。模型调用了一个已消失的工具。主机应在`notifications/tools/list_changed`时重新列出。
- **大型资源blob。** 将2MB文件作为资源转储浪费上下文。在服务器端分页或摘要。
- **服务器过多。** 挂载50个MCP服务器会超出工具预算（阶段11 · 05）。大多数前沿模型在约40个工具后性能下降。
- **版本偏差。** 规范修订版（2024-11、2025-03、2025-06、2025-12）引入了破坏性字段。在CI中固定协议版本。
- **Stdio死锁。** 记录到stdout的服务器会破坏JSON-RPC流。仅记录到stderr。

## 使用它

2026年MCP技术栈：

| 场景 | 选择 |
|------|------|
| 本地开发，单用户工具 | Python `FastMCP`，stdio传输 |
| 远程团队工具 / SaaS集成 | 可流式HTTP，OAuth 2.1认证 |
| TypeScript主机（VS Code扩展，Web应用） | `@modelcontextprotocol/sdk` |
| 高吞吐量服务器，类型化访问 | 官方Rust SDK（`modelcontextprotocol/rust-sdk`） |
| 探索生态系统服务器 | `modelcontextprotocol/servers` monorepo（Filesystem、GitHub、Postgres、Slack、Puppeteer） |

经验法则：如果一个工具是只读的、可缓存的，并且从两个或更多主机调用，将其作为MCP服务器发布。如果它是一次性内联逻辑，保持为本地函数（阶段11 · 09）。

## 交付

保存`outputs/skill-mcp-server-designer.md`：

```markdown
---
name: mcp-server-designer
description: Design and scaffold an MCP server with tools, resources, and safety defaults.
version: 1.0.0
phase: 11
lesson: 14
tags: [llm-engineering, mcp, tool-use]
---

Given a domain (internal API, database, file source) and the hosts that will mount the server, output:

1. Primitive map. Which capabilities become `tools` (action), which become `resources` (read-only data), which become `prompts` (user-invoked templates). One line per primitive.
2. Auth plan. Stdio (trusted local), streamable HTTP with API key, or OAuth 2.1 with PKCE. Pick and justify.
3. Schema draft. JSON Schema for every tool parameter, with `description` fields tuned for model tool-selection (not API docs).
4. Destructive-action list. Every tool that mutates state; require `destructiveHint: true` and human approval.
5. Test plan. Per tool: one schema-only contract test, one round-trip test through an MCP client, one red-team prompt-injection case.

Refuse to ship a server that writes to disk or calls external APIs without an approval path. Refuse to expose more than 20 tools on one server; split into domain-scoped servers instead.
```

## 练习

1. **简单。** 用`subtract`工具扩展`demo-server`。从Claude Desktop连接它。确认主机通过发出`tools/list_changed`通知在不重启的情况下获取新工具。
2. **中等。** 添加一个`resource`，暴露`/var/log/app.log`的最后100行。强制执行roots允许列表，以便即使模型请求，`../etc/passwd`也被阻止。
3. **困难。** 构建一个MCP代理，将三个上游服务器（Filesystem、GitHub、Postgres）多路复用到一个聚合表面。处理名称冲突并干净地转发`notifications/tools/list_changed`。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| MCP | "LLM的工具协议" | 将工具、资源和提示暴露给任何LLM主机的JSON-RPC 2.0规范。 |
| 主机 | "Claude Desktop" | LLM应用程序——拥有模型和用户UI，挂载一个或多个客户端。 |
| 客户端 | "连接" | 主机内的每个服务器连接，与恰好一个服务器进行JSON-RPC通信。 |
| 服务器 | "带有工具的东西" | 你的代码；宣传工具/资源/提示并处理其调用。 |
| 工具 | "函数调用" | 模型可调用的操作，具有JSON Schema输入和文本/JSON结果。 |
| 资源 | "只读数据" | URI寻址的内容（文件、行、API响应），主机可以请求。 |
| 提示 | "保存的提示" | 用户可调用的模板（通常带有参数），显示为斜杠命令。 |
| Stdio传输 | "本地开发模式" | 父主机将服务器作为子进程生成；通过stdin/stdout进行JSON-RPC。 |
| 可流式HTTP | "2025-06远程传输" | POST用于请求，可选SSE用于服务器发起的消息；替代旧的仅SSE传输。 |

## 延伸阅读

- [Model Context Protocol specification](https://modelcontextprotocol.io/specification) — 规范参考，按日期版本控制。
- [modelcontextprotocol/servers](https://github.com/modelcontextprotocol/servers) — Filesystem、GitHub、Postgres、Slack、Puppeteer参考服务器。
- [Anthropic — Introducing MCP (Nov 2024)](https://www.anthropic.com/news/model-context-protocol) — 发布文章，包含设计原理。
- [Python SDK](https://github.com/modelcontextprotocol/python-sdk) — 本课程使用的官方SDK。
- [Security considerations for MCP](https://modelcontextprotocol.io/docs/concepts/security) — roots、破坏性提示、工具投毒。
- [Google A2A specification](https://google.github.io/A2A/) — Agent2Agent协议；代理间通信的配套标准，补充MCP的代理到工具范围。
- [Anthropic — Building effective agents (Dec 2024)](https://www.anthropic.com/research/building-effective-agents) — MCP在更广泛的代理设计模式库中的位置（增强的LLM、工作流、自主代理）。
