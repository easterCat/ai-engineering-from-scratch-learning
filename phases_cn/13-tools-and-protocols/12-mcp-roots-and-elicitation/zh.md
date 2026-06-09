# 根和引出——范围限定和中途用户输入

> 硬编码的路径在用户打开不同项目时会中断。预填充的工具参数在用户指定不足时会中断。根将服务器范围限定到用户控制的 URI 集；引出在工具调用中途暂停，通过表单或 URL 向用户请求结构化输入。两个客户端原语，两个常见 MCP 失败模式的修复。SEP-1036（URL 模式引出，2025-11-25）在 2026 年上半年是实验性的 — 依赖它之前请检查 SDK 版本。

**类型：** 构建  
**语言：** Python（标准库，根 + 引出演示）  
**前置条件：** 阶段 13 · 07（MCP 服务器）  
**时间：** 约 45 分钟  

## 学习目标

- 声明 `roots` 并响应 `notifications/roots/list_changed`。
- 将服务器文件操作限制在声明的根集内的 URI 中。
- 使用 `elicitation/create` 在工具调用中途向用户请求确认或结构化输入。
- 在表单模式和 URL 模式引出之间做出选择（后者是实验性的；注意漂移风险）。

## 问题

笔记 MCP 服务器在生产中遇到的两个具体故障。

**路径假设中断。** 服务器针对 `~/notes` 编写。另一台机器上笔记在 `~/Documents/Notes` 的用户收到一个静默失败（未找到文件）或更糟的工具调用，写入了错误的位置。

**用户知道的缺失参数。** 用户要求“删除旧的 TPS 报告笔记”。模型调用 `notes_delete(title: "TPS report")`，但有三个来自 2023、2024 和 2025 年的匹配笔记。工具无法猜测。以“模糊”失败很烦人；在所有三个上运行是灾难性的。

根修复了第一个：客户端在 `initialize` 时声明服务器可能接触的 URI 集。引出修复了第二个：服务器暂停工具调用并发送 `elicitation/create`，要求用户选择哪一个。

## 概念

### 根

客户端在 `initialize` 时声明根列表：

```json
{
  "capabilities": {"roots": {"listChanged": true}}
}
```

服务器随后可以调用 `roots/list`：

```json
{"roots": [{"uri": "file:///Users/alice/Documents/Notes", "name": "Notes"}]}
```

服务器必须将根视为边界：任何根集之外的文件读取或写入都被拒绝。这不是由客户端强制执行的（服务器仍然是用户信任的代码），但符合规范的服务器会遵守它。

当用户添加或删除根时，客户端发送 `notifications/roots/list_changed`。服务器重新调用 `roots/list` 并更新其边界。

### 为什么根是客户端原语

根由客户端声明，因为它们代表用户的同意模型。用户告诉 Claude Desktop “让这个笔记服务器访问这两个目录”。服务器无法扩大该范围。

### 引出：表单模式默认

`elicitation/create` 接受一个表单模式加上自然语言提示：

```json
{
  "method": "elicitation/create",
  "params": {
    "message": "Delete 'TPS report'? Multiple notes match; pick one.",
    "requestedSchema": {
      "type": "object",
      "properties": {
        "note_id": {
          "type": "string",
          "enum": ["note-3", "note-7", "note-14"]
        },
        "confirm": {"type": "boolean"}
      },
      "required": ["note_id", "confirm"]
    }
  }
}
```

客户端呈现一个表单，收集用户的答案，返回：

```json
{
  "action": "accept",
  "content": {"note_id": "note-14", "confirm": true}
}
```

三个可能的操作：`accept`（用户填写了）、`decline`（用户关闭了）、`cancel`（用户中止了整个工具调用）。

表单模式是扁平的 — v1 中不支持嵌套对象。SDK 通常拒绝比单层更复杂的任何内容。

### 引出：URL 模式（SEP-1036，实验性）

2025-11-25 中的新功能。服务器发送一个 URL 而不是模式：

```json
{
  "method": "elicitation/create",
  "params": {
    "message": "Sign in to GitHub",
    "url": "https://github.com/login/oauth/authorize?client_id=..."
  }
}
```

客户端在浏览器中打开 URL，等待完成，当用户返回时返回。适用于 OAuth 流程、支付授权和文档签名，其中表单不够用。

漂移风险说明：SEP-1036 响应形状仍在稳定中；一些 SDK 返回回调 URL，其他返回完成令牌。在生产中使用 URL 模式之前，请阅读 SDK 的发布说明。

### 何时引出是正确的工具

- 破坏性操作前的用户确认（破坏性提示 + 引出）。
- 消歧（从 N 个匹配中选择一个）。
- 首次运行设置（API 密钥、目录、首选项）。
- OAuth 风格的流程（URL 模式）。

### 何时引出是错误的

- 填充工具必需参数，而模型本可以在文本中询问。使用常规重新提示，而不是引出对话框。
- 高频调用。引出中断对话；不要在循环内触发它。
- 服务器事后可以验证的任何内容。验证，返回错误，让模型以文本形式询问用户。

### 人在回路中桥接

引出加采样共同实现 MCP 的“人在回路中”模型。服务器的智能体循环可以为用户输入（引出）或模型推理（采样）而暂停。阶段 13 · 11 涵盖了采样；本课程涵盖引出。将它们组合起来以获得完整的循环中控制。

## 使用它

`code/main.py` 扩展了笔记服务器，增加了：

- 服务器在根列表更改通知后重新查询的 `roots/list` 响应。
- 一个 `notes_delete` 工具，当多个笔记匹配时使用 `elicitation/create` 进行消歧。
- 一个 `notes_setup` 工具，使用 URL 模式引出打开首次运行配置页面（模拟）。
- 一个边界检查，拒绝在声明的根之外的 URI 上执行操作。

演示运行三个场景：愉快路径（一个匹配）、消歧（三个匹配，引出触发）、根外写入（被拒绝）。

## 发布它

本课程生成 `outputs/skill-elicitation-form-designer.md`。给定一个可能需要用户确认或消歧的工具，该技能设计引出表单模式和消息模板。

## 练习

1. 运行 `code/main.py`。触发消歧路径；确认模拟用户答案被路由回工具。

2. 添加一个新工具 `notes_archive`，每次都需要引出确认（破坏性提示）。检查用户体验：这与模型在文本中重新询问相比如何？

3. 为首次运行 OAuth 流程实现 URL 模式引出。注意漂移风险并添加 SDK 版本保护。

4. 扩展 `roots/list` 处理：当通知到达时，服务器应原子地重新读取并重新扫描可能现在超出范围的打开文件句柄。

5. 阅读 GitHub 上的 SEP-1036 问题讨论线程。识别一个影响服务器应如何处理 URL 模式回调的开放问题。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| 根 | “同意边界” | 客户端允许服务器接触的 URI |
| `roots/list` | “服务器请求范围” | 客户端返回当前根集 |
| `notifications/roots/list_changed` | “用户更改了范围” | 客户端信号根集已更改 |
| 引出 | “在调用中途询问用户” | 服务器发起的结构化用户输入请求 |
| `elicitation/create` | “该方法” | 用于引出请求的 JSON-RPC 方法 |
| 表单模式 | “模式驱动的表单” | 在客户端 UI 中呈现为表单的扁平 JSON Schema |
| URL 模式 | “浏览器重定向” | SEP-1036 实验性；打开一个 URL 并等待 |
| `accept` / `decline` / `cancel` | “用户响应结果” | 服务器处理的三个分支 |
| 消歧 | “选择一个” | 工具有 N 个候选项时的常见引出用例 |
| 扁平表单 | “仅顶级属性” | 引出模式不能嵌套 |

## 进一步阅读

- [MCP — 客户端根规范](https://modelcontextprotocol.io/specification/draft/client/roots) — 规范根参考
- [MCP — 客户端引出规范](https://modelcontextprotocol.io/specification/draft/client/elicitation) — 规范引出参考
- [Cisco — MCP 引出、结构化内容、OAuth 增强中的新增内容](https://blogs.cisco.com/developer/whats-new-in-mcp-elicitation-structured-content-and-oauth-enhancements) — 2025-11-25 补充内容演练
- [MCP — GitHub SEP-1036](https://github.com/modelcontextprotocol/modelcontextprotocol) — URL 模式引出提案（实验性，漂移风险）
- [The New Stack — 引出如何将人在回路中引入 AI 工具](https://thenewstack.io/how-elicitation-in-mcp-brings-human-in-the-loop-to-ai-tools/) — 用户体验演练