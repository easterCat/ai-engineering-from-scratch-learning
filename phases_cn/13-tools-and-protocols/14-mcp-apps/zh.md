# MCP 应用——通过 `ui://` 的交互式 UI 资源

> 纯文本工具输出限制了智能体可以显示的内容。MCP 应用（SEP-1724，2026 年 1 月 26 日正式发布）允许工具返回沙箱化的交互式 HTML，内联渲染在 Claude Desktop、ChatGPT、Cursor、Goose 和 VS Code 中。仪表板、表单、地图、3D 场景，全部通过一个扩展。本课程介绍 `ui://` 资源方案、`text/html;profile=mcp-app` MIME、iframe 沙箱 postMessage 协议，以及允许服务器渲染 HTML 带来的安全表面。

**类型：** 构建  
**语言：** Python（标准库，UI 资源发出器），HTML（示例应用）  
**前置条件：** 阶段 13 · 07（MCP 服务器），阶段 13 · 10（资源）  
**时间：** 约 75 分钟  

## 学习目标

- 从工具调用返回 `ui://` 资源并设置正确的 MIME 和元数据。
- 使用 `_meta.ui.resourceUri`、`_meta.ui.csp` 和 `_meta.ui.permissions` 声明工具的关联 UI。
- 实现用于 UI 到主机通信的 iframe 沙箱 postMessage JSON-RPC。
- 应用默认的 CSP 和权限策略，防御来自 UI 的攻击。

## 问题

2025 年的 `visualize_timeline` 工具可以返回“这是按时间顺序排列的 14 个笔记：...”。那是一段文本。用户实际上想要交互式时间线。在 MCP 应用之前，选项是：特定于客户端的小组件 API（Claude artifacts、OpenAI Custom GPT HTML），或者根本没有 UI。

MCP 应用（SEP-1724，2026 年 1 月 26 日发布）标准化了该契约。工具结果包含一个 `resource`，其 URI 是 `ui://...`，其 MIME 是 `text/html;profile=mcp-app`。主机在具有有限 CSP 且无网络访问（除非明确授权）的沙箱 iframe 中渲染它。iframe 内部的 UI 通过一个小型的 postMessage JSON-RPC 方言向主机发送消息。

每个兼容的客户端（Claude Desktop、ChatGPT、Goose、VS Code）都以相同的方式渲染相同的 `ui://` 资源。一个服务器，一个 HTML 包，通用 UI。

## 概念

### `ui://` 资源方案

一个工具返回：

```json
{
  "content": [
    {"type": "text", "text": "Here is your notes timeline:"},
    {"type": "ui_resource", "uri": "ui://notes/timeline"}
  ],
  "_meta": {
    "ui": {
      "resourceUri": "ui://notes/timeline",
      "csp": {
        "defaultSrc": "'self'",
        "scriptSrc": "'self' 'unsafe-inline'",
        "connectSrc": "'self'"
      },
      "permissions": []
    }
  }
}
```

然后主机调用 `resources/read` 获取 `ui://notes/timeline` URI 并得到：

```json
{
  "contents": [{
    "uri": "ui://notes/timeline",
    "mimeType": "text/html;profile=mcp-app",
    "text": "<!doctype html>..."
  }]
}
```

### Iframe 沙箱

主机在沙箱化的 `<iframe>` 中渲染 HTML，具有：

- `sandbox="allow-scripts allow-same-origin"`（或更严格，取决于服务器声明）
- 服务器声明的 CSP 通过响应头应用。
- 没有来自主机源的 cookies 或 localStorage。
- 网络访问限制在 CSP 的 `connectSrc` 中。

### postMessage 协议

iframe 通过 `window.postMessage` 与主机通信。一个小型的 JSON-RPC 2.0 方言：

始终将 `targetOrigin` 固定到对等方的精确源，在接收端处理任何负载之前，根据允许列表验证 `event.origin`。永远不要在此通道的任一侧使用 `"*"` — 正文携带工具调用和资源读取。

```js
// iframe to host  (pin to host origin)
window.parent.postMessage({
  jsonrpc: "2.0",
  id: 1,
  method: "host.callTool",
  params: { name: "notes_update", arguments: { id: "note-14", title: "..." } }
}, "https://host.example.com");

// host to iframe  (pin to iframe origin)
iframe.contentWindow.postMessage({
  jsonrpc: "2.0",
  id: 1,
  result: { content: [...] }
}, "https://iframe.example.com");

// receiver on both sides
window.addEventListener("message", (event) => {
  if (event.origin !== "https://expected-peer.example.com") return;
  // safe to process event.data
});
```

UI 可用的主机端方法：

- `host.callTool(name, arguments)` — 调用服务器工具。
- `host.readResource(uri)` — 读取 MCP 资源。
- `host.getPrompt(name, arguments)` — 获取提示模板。
- `host.close()` — 关闭 UI。

每次调用仍然通过 MCP 协议并继承服务器的权限。

### 权限

`_meta.ui.permissions` 列表请求额外能力：

- `camera` — 访问用户摄像头（用于扫描文档 UI）。
- `microphone` — 语音输入。
- `geolocation` — 位置。
- `network:*` — 比 `connectSrc` 单独允许的更广泛的网络访问。

每个权限都是用户在 UI 渲染前看到的提示。

### 安全风险

iframe 中的 HTML 仍然是 HTML。新的攻击表面：

- **通过 UI 的提示注入。** 恶意服务器 UI 可以显示看起来像系统消息的文本并欺骗用户。主机渲染应明显区分服务器 UI 和主机 UI。
- **通过 `connectSrc` 的数据泄露。** 如果 CSP 允许 `connect-src: *`，UI 可以将数据发送到任何地方。默认应严格。
- **点击劫持。** UI 覆盖主机 chrome。主机必须防止 z-index 操作并强制执行不透明度规则。
- **窃取焦点。** UI 获取键盘焦点并捕获下一条消息。主机必须拦截。

阶段 13 · 15 作为 MCP 安全的一部分详细介绍了这些；本课程介绍它们。

### `ui/initialize` 握手

iframe 加载后，它通过 postMessage 发送 `ui/initialize`：

```json
{"jsonrpc": "2.0", "id": 0, "method": "ui/initialize",
 "params": {"theme": "dark", "locale": "en-US", "sessionId": "..."}}
```

主机响应能力和会话令牌。UI 在每个后续主机调用上使用会话令牌。

### AppRenderer / AppFrame SDK 原语

ext-apps SDK 公开了两个便利原语：

- `AppRenderer`（服务器端）— 包装 React / Vue / Solid 组件，并发出带有正确 MIME 和元数据的 `ui://` 资源。
- `AppFrame`（客户端）— 接收资源，挂载 iframe，并调解 postMessage。

你可以使用这些或手动编写 HTML 和 JSON-RPC。

### 生态系统状态

MCP 应用于 2026 年 1 月 26 日发布。截至 2026 年 4 月的客户端支持：

- **Claude Desktop。** 自 2026 年 1 月起全面支持。
- **ChatGPT。** 通过 Apps SDK 全面支持（相同的底层 MCP 应用协议）。
- **Cursor。** Beta；通过设置启用。
- **VS Code。** 仅 Insider 构建。
- **Goose。** 全面支持。
- **Zed, Windsurf。** 在路线图中。

生产中的服务器：仪表板、地图可视化、数据表、图表构建器、沙箱 IDE 预览。

## 使用它

`code/main.py` 扩展了笔记服务器，增加了一个 `visualize_timeline` 工具，返回 `ui://notes/timeline` 资源，以及一个处理该 URI 上 `resources/read` 的处理程序，返回一个虽小但完整的 HTML 包，其中包含 SVG 时间线。HTML 是标准库模板化的 — 无构建系统。postMessage 在 JS 注释中勾勒，因为标准库无法驱动浏览器。

要看什么：

- 工具响应上的 `_meta.ui` 携带 resourceUri、CSP、权限。
- HTML 在没有网络访问的情况下渲染；所有数据都是内联的。
- JS 通过 `window.parent.postMessage` 调用 `host.callTool`（有文档记录但在标准库演示中未激活）。

## 发布它

本课程生成 `outputs/skill-mcp-apps-spec.md`。给定一个将从交互式 UI 中受益的工具，该技能生成完整的 MCP 应用契约：`ui://` URI、CSP、权限、postMessage 入口点和安全检查清单。

## 练习

1. 运行 `code/main.py` 并检查发出的 HTML。在浏览器中直接打开 HTML；验证 SVG 渲染。然后勾勒 UI 用于调用 `host.callTool("notes_update", ...)` 的 postMessage 契约。

2. 加紧 CSP：移除 `'unsafe-inline'` 并使用基于随机数的脚本策略。HTML 生成代码有什么变化？

3. 添加第二个 UI 资源 `ui://notes/editor`，带有用于就地编辑笔记的表单。当用户提交时，iframe 调用 `host.callTool("notes_update", ...)`。

4. 审计 UI 的攻击表面。恶意服务器可能在哪里注入内容？iframe 沙箱防御什么，不防御什么？

5. 阅读 SEP-1724 规范，并识别 MCP 应用 SDK 中此玩具实现未使用的一个能力。（提示：组件级状态同步。）

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| MCP 应用 | “交互式 UI 资源” | 2026-01-26 发布的 SEP-1724 扩展 |
| `ui://` | “应用 URI 方案” | UI 包的资源方案 |
| `text/html;profile=mcp-app` | “MIME” | MCP 应用 HTML 的内容类型 |
| iframe 沙箱 | “渲染容器” | 使用 CSP 和权限的浏览器 UI 沙箱化 |
| postMessage JSON-RPC | “UI 到主机线路” | 用于主机调用的小型 postMessage 上的 JSON-RPC 方言 |
| `_meta.ui` | “工具-UI 绑定” | 将工具结果链接到 UI 资源的元数据 |
| CSP | “Content-Security-Policy” | 声明允许的脚本、网络、样式源 |
| AppRenderer | “服务器端 SDK 原语” | 将框架组件转换为 `ui://` 资源 |
| AppFrame | “客户端 SDK 原语” | 调解 postMessage 的 iframe 挂载帮助器 |
| `ui/initialize` | “握手” | UI 到主机的第一条 postMessage |

## 进一步阅读

- [MCP ext-apps — GitHub](https://github.com/modelcontextprotocol/ext-apps) — 参考实现和 SDK
- [MCP 应用规范 2026-01-26](https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/2026-01-26/apps.mdx) — 正式规范文档
- [MCP — 应用扩展概述](https://modelcontextprotocol.io/extensions/apps/overview) — 高级文档
- [MCP 博客 — MCP 应用发布](https://blog.modelcontextprotocol.io/posts/2026-01-26-mcp-apps/) — 2026 年 1 月发布文章
- [MCP 应用 API 参考](https://apps.extensions.modelcontextprotocol.io/api/) — JSDoc 风格的 SDK 参考