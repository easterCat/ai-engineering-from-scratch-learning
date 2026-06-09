# 函数调用深入探讨——OpenAI、Anthropic、Gemini

> 三大前沿提供商在 2024 年趋同于相同的工具调用循环，然后在其他所有方面分道扬镳。OpenAI 使用 `tools` 和 `tool_calls`。Anthropic 使用 `tool_use` 和 `tool_result` 块。Gemini 使用 `functionDeclarations` 和唯一 ID 关联。本课程并排比较这三者，以便在某个提供商上发布的代码在移植时不会中断。

**类型：** 构建  
**语言：** Python（标准库，模式转换器）  
**前置条件：** 阶段 13 · 01（工具接口）  
**时间：** 约 75 分钟  

## 学习目标

- 说明 OpenAI、Anthropic 和 Gemini 函数调用负载之间的三个形状差异（声明、调用、结果）。
- 将一个工具声明转换为所有三种提供商格式，并预测严格模式约束的差异位置。
- 在每个提供商中使用 `tool_choice` 来强制、禁止或自动选择工具调用。
- 了解每个提供商的硬限制（工具数量、模式深度、参数长度）以及违反限制时发出的错误签名。

## 问题

函数调用请求的形状因提供商而异。来自 2026 年生产堆栈的三个具体示例：

**OpenAI Chat Completions / Responses API。** 你传递 `tools: [{type: "function", function: {name, description, parameters, strict}}]`。模型的响应包含 `choices[0].message.tool_calls: [{id, type: "function", function: {name, arguments}}]`，其中 `arguments` 是你必须解析的 JSON 字符串。严格模式（`strict: true`）通过受限解码强制模式合规。

**Anthropic Messages API。** 你传递 `tools: [{name, description, input_schema}]`。响应以 `content: [{type: "text"}, {type: "tool_use", id, name, input}]` 形式返回。`input` 已经被解析（是一个对象，而不是字符串）。你用包含 `{type: "tool_result", tool_use_id, content}` 块的新 `user` 消息进行回复。

**Google Gemini API。** 你传递 `tools: [{functionDeclarations: [{name, description, parameters}]}]`（嵌套在 `functionDeclarations` 下）。响应以 `candidates[0].content.parts: [{functionCall: {name, args, id}}]` 形式到达，其中 `id` 在 Gemini 3 及更高版本中唯一，用于并行调用关联。你用 `{functionResponse: {name, id, response}}` 进行回复。

相同的循环。不同的字段名称、不同的嵌套、不同的字符串与对象约定、不同的关联机制。一个团队在 OpenAI 上编写天气智能体，移植到 Anthropic 需要两天，移植到 Gemini 又需要一天，仅仅是为了管道工作。

本课程构建一个转换器，将三种格式统一为一个规范工具声明，并在边缘进行路由。阶段 13 · 17 将相同的模式泛化为 LLM 网关。

## 概念

### 公共结构

每个提供商需要五件事：

1. **工具列表。** 每个工具的名称、描述和输入模式。
2. **工具选择。** 强制特定工具、禁止工具，或让模型决定。
3. **调用发出。** 指定工具和参数的结构化输出。
4. **调用 ID。** 将响应与正确的调用关联（对并行调用重要）。
5. **结果注入。** 将结果与调用关联的消息或块。

### 形状差异，逐字段比较

| 方面 | OpenAI | Anthropic | Gemini |
|------|--------|-----------|--------|
| 声明信封 | `{type: "function", function: {...}}` | `{name, description, input_schema}` | `{functionDeclarations: [{...}]}` |
| 模式字段 | `parameters` | `input_schema` | `parameters` |
| 响应容器 | 助手消息上的 `tool_calls[]` | 类型为 `tool_use` 的 `content[]` | 类型为 `functionCall` 的 `parts[]` |
| 参数类型 | 字符串化 JSON | 已解析对象 | 已解析对象 |
| ID 格式 | `call_...`（OpenAI 生成） | `toolu_...`（Anthropic） | UUID（Gemini 3+） |
| 结果块 | 角色 `tool`，`tool_call_id` | 带有 `tool_result` 的 `user`，`tool_use_id` | 带有匹配 `id` 的 `functionResponse` |
| 强制特定工具 | `tool_choice: {type: "function", function: {name}}` | `tool_choice: {type: "tool", name}` | `tool_config: {function_calling_config: {mode: "ANY"}}` |
| 禁止工具 | `tool_choice: "none"` | `tool_choice: {type: "none"}` | `mode: "NONE"` |
| 严格模式 | `strict: true` | 模式即模式（始终强制） | 请求级别的 `responseSchema` |

### 你将实际遇到的限制

- **OpenAI。** 每个请求 128 个工具。模式深度 5。参数字符串 <= 8192 字节。严格模式要求没有 `$ref`，没有重叠的 `oneOf`/`anyOf`/`allOf`，每个属性都在 `required` 中列出。
- **Anthropic。** 每个请求 64 个工具。模式深度实际上无界，但实际限制为 10。没有严格模式标志；模式是契约，模型倾向于遵守。
- **Gemini。** 每个请求 64 个函数。模式类型是 OpenAPI 3.0 子集（与 JSON Schema 2020-12 略有不同）。并行调用从 Gemini 3 开始使用唯一 ID。

### `tool_choice` 行为

三个每个人都支持的模式，名称不同。

- **自动。** 模型选择工具或文本。默认。
- **必需 / 任何。** 模型必须调用至少一个工具。
- **无。** 模型不得调用工具。

加上每个提供商独有的一个模式：

- **OpenAI。** 按名称强制特定工具。
- **Anthropic。** 按名称强制特定工具；`disable_parallel_tool_use` 标志区分单个与多个。
- **Gemini。** `mode: "VALIDATED"` 无论模型意图如何，都将每个响应通过模式验证器。

### 并行调用

OpenAI 的 `parallel_tool_calls: true`（默认）在一个助手中发出多个调用。你运行所有这些调用，并用一个包含每个 `tool_call_id` 一个条目的批量工具角色消息进行回复。Anthropic 历史上是单次调用；`disable_parallel_tool_use: false`（从 Claude 3.5 开始默认）启用多个调用。Gemini 2 允许并行调用但未提供稳定 ID；Gemini 3 添加了 UUID，以便无序响应可以干净地关联。

### 流式传输

三者都支持流式工具调用。线路格式不同：

- **OpenAI。** `tool_calls[i].function.arguments` 的增量块增量到达。你累积直到 `finish_reason: "tool_calls"`。
- **Anthropic。** 块开始/块增量/块停止事件。`input_json_delta` 块携带部分参数。
- **Gemini。** `streamFunctionCallArguments`（Gemini 3 中的新功能）发出带有 `functionCallId` 的块，以便多个并行调用可以交织。

阶段 13 · 03 深入探讨并行 + 流式重组。本课程专注于声明和单次调用形状。

### 错误和修复

无效参数错误看起来也不同。

- **OpenAI（非严格）。** 模型返回 `arguments: "{bad json}"`，你的 JSON 解析失败，你注入错误消息并重新调用。
- **OpenAI（严格）。** 验证在解码期间发生；无效 JSON 不可能出现，但 `refusal` 可能出现。
- **Anthropic。** `input` 可能包含意外字段；模式是建议性的。在服务器端验证。
- **Gemini。** OpenAPI 3.0 的怪癖：对象字段上的 `enum` 被静默忽略；自己验证。

### 转换器模式

你代码中的规范工具声明如下所示（你选择形状）：

```python
Tool(
    name="get_weather",
    description="Use when ...",
    input_schema={"type": "object", "properties": {...}, "required": [...]},
    strict=True,
)
```

三个小函数将其转换为三种提供商形状。`code/main.py` 中的工具正是这样做的，然后通过每个提供商的响应形状来回传输一个假工具调用。不需要网络——本课程教授形状，而不是 HTTP。

生产团队将此转换器包装在 `AbstractToolset`（Pydantic AI）、`UniversalToolNode`（LangGraph）或 `BaseTool`（LlamaIndex）中。阶段 13 · 17 发布了一个网关，在任何三种提供商前面公开 OpenAI 形状的 API。

## 使用它

`code/main.py` 定义一个规范 `Tool` 数据类和三个转换器，分别发出 OpenAI、Anthropic 和 Gemini 声明 JSON。然后它将每种形状的手工制作的提供商响应解析为相同的规范调用对象，演示语义在表面之下是相同的。运行它并并排比较三个声明。

要看什么：

- 三个声明块仅在信封和字段名称上不同。
- 三个响应块在调用所在位置不同（顶级 `tool_calls`、`content[]` 块、`parts[]` 条目）。
- 一个 `canonical_call()` 函数从所有三种响应形状中提取 `{id, name, args}`。

## 发布它

本课程生成 `outputs/skill-provider-portability-audit.md`。给定针对一个提供商的函数调用集成，该技能生成可移植性审计：它依赖哪些提供商限制，哪些字段需要重命名，以及移植到其他提供商时哪些会中断。

## 练习

1. 运行 `code/main.py` 并验证三个提供商声明 JSON 都序列化相同的底层 `Tool` 对象。修改规范工具以添加枚举参数，并确认只有 Gemini 转换器需要处理 OpenAPI 的怪癖。

2. 为每个提供商添加一个 `ListToolsResponse` 解析器，提取模型在 `list_tools` 或发现调用后返回的工具列表。OpenAI 没有原生支持；注意这种不对称性。

3. 实现 `tool_choice` 转换：将规范 `ToolChoice(mode="force", tool_name="x")` 映射到所有三种提供商形状。然后映射 `mode="any"` 和 `mode="none"`。检查课程的差异表。

4. 选择三个提供商之一，从头到尾阅读其函数调用指南。在其模式规范中找到一个其他两个不支持的字段。候选：OpenAI `strict`、Anthropic `disable_parallel_tool_use`、Gemini `function_calling_config.allowed_function_names`。

5. 编写一个测试向量：一个参数违反声明模式的工具调用。通过每个提供商的验证器运行它（课程 01 中的标准库版本可以作为代理），并记录哪些错误被触发。记录你在生产中会使用哪个提供商以获得严格性。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| 函数调用 | “工具使用” | 提供商级别的结构化工具调用发出 API |
| 工具声明 | “工具规范” | 名称 + 描述 + JSON Schema 输入负载 |
| `tool_choice` | “强制 / 禁止” | 自动 / 必需 / 无 / 特定名称模式 |
| 严格模式 | “模式强制” | OpenAI 标志，约束解码以匹配模式 |
| `tool_use` 块 | “Anthropic 的调用形状” | 内联内容块，包含 id、name、input |
| `functionCall` 部分 | “Gemini 的调用形状” | 包含 name、args 和 id 的 `parts[]` 条目 |
| 参数作为字符串 | “字符串化 JSON” | OpenAI 将 args 作为 JSON 字符串而不是对象返回 |
| 并行工具调用 | “一轮中的扇出” | 一个助手消息中的多个工具调用 |
| 拒绝 | “模型拒绝” | 仅严格模式的拒绝块，而不是调用 |
| OpenAPI 3.0 子集 | “Gemini 模式怪癖” | Gemini 使用类似于 JSON Schema 的方言，有细微差别 |

## 进一步阅读

- [OpenAI — 函数调用指南](https://platform.openai.com/docs/guides/function-calling) — 规范参考，包括严格模式和并行调用
- [Anthropic — 工具使用概述](https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/overview) — `tool_use` 和 `tool_result` 块语义
- [Google — Gemini 函数调用](https://ai.google.dev/gemini-api/docs/function-calling) — 并行调用、唯一 ID 和 OpenAPI 子集
- [Vertex AI — 函数调用参考](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/function-calling) — Gemini 的企业界面
- [OpenAI — 结构化输出](https://platform.openai.com/docs/guides/structured-outputs) — 严格模式模式强制细节