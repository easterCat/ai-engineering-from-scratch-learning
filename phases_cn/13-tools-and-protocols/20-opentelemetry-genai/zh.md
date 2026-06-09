# OpenTelemetry GenAI——端到端跟踪工具调用

> 一个代理调用五个工具、三个 MCP 服务器和两个子代理。你需要一个跨所有内容的跟踪。OpenTelemetry GenAI 语义约定（v1.37 及更高版本中的稳定属性）是 2026 年的标准，被 Datadog、Langfuse、Arize Phoenix、OpenLLMetry 和 AgentOps 原生支持。本课程命名必需的属性，介绍 span 层次结构（代理 → LLM → 工具），并发布一个可以插入任何 OTel 导出器的标准库 span 发出器。

**类型：** 构建  
**语言：** Python（标准库，OTel span 发出器）  
**前置条件：** 阶段 13 · 07（MCP 服务器），阶段 13 · 08（MCP 客户端）  
**时间：** 约 75 分钟  

## 学习目标

- 命名 LLM span 和工具执行 span 所需的 OTel GenAI 属性。
- 构建覆盖代理循环、LLM 调用、工具调用和 MCP 客户端分发的跟踪层次结构。
- 决定捕获（选择加入）与编辑（默认）哪些内容。
- 将 span 发出到本地收集器（Jaeger、Langfuse），而无需重写工具代码。

## 问题

2026 年 2 月的一次调试：用户报告“我的代理有时需要 30 秒才能响应；其他时候 3 秒。”没有跟踪。日志显示 LLM 调用，但没有工具分发，没有 MCP 服务器往返，没有子代理。你猜测。最终你发现：一个 MCP 服务器偶尔在冷启动时挂起。

没有端到端跟踪，你无法找到这个。OTel GenAI 修复了它。

约定在 2025-2026 年期间在 OpenTelemetry 语义约定组下确定。它们定义了稳定的属性名称，以便 Datadog、Langfuse、Phoenix、OpenLLMetry 和 AgentOps 都解析相同的 span。一次检测；发送到任何后端。

## 概念

### Span 层次结构

```
agent.invoke_agent  (top, INTERNAL span)
 ├── llm.chat       (CLIENT span)
 ├── tool.execute   (INTERNAL)
 │    └── mcp.call  (CLIENT span)
 ├── llm.chat       (CLIENT span)
 └── subagent.invoke (INTERNAL)
```

整个内容嵌套在一个跟踪 ID 下。Span ID 链接父子关系。

### 必需属性

根据 2025-2026 semconv：

- `gen_ai.operation.name` — `"chat"`、`"text_completion"`、`"embeddings"`、`"execute_tool"`、`"invoke_agent"`。
- `gen_ai.provider.name` — `"openai"`、`"anthropic"`、`"google"`、`"azure_openai"`。
- `gen_ai.request.model` — 请求的模型字符串（例如 `"gpt-4o-2024-08-06"`）。
- `gen_ai.response.model` — 实际服务的模型。
- `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens`。
- `gen_ai.response.id` — 提供商响应 ID，用于关联。

对于工具 span：

- `gen_ai.tool.name` — 工具标识符。
- `gen_ai.tool.call.id` — 特定调用 ID。
- `gen_ai.tool.description` — 工具描述（可选）。

对于代理 span：

- `gen_ai.agent.name` / `gen_ai.agent.id` / `gen_ai.agent.description`。

### Span 种类

- `SpanKind.CLIENT` 用于跨越进程边界的调用（LLM 提供商、MCP 服务器）。
- `SpanKind.INTERNAL` 用于代理自己的循环步骤和工具执行。

### 选择加入的内容捕获

默认情况下，span 携带指标和计时——而不是提示或完成。大型负载和 PII 默认关闭。设置 `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` 和特定的内容捕获环境变量以包含内容。在生产中启用之前请仔细审查。

### Span 上的事件

令牌级事件可以作为 span 事件添加：

- `gen_ai.content.prompt` — 输入消息。
- `gen_ai.content.completion` — 输出消息。
- `gen_ai.content.tool_call` — 记录的工具调用。

事件在 span 内按时间排序，用于详细重放。

### 导出器

OTel span 导出到：

- **Jaeger / Tempo。** OSS，本地部署。
- **Langfuse。** LLM 可观察性专用；可视化令牌使用。
- **Arize Phoenix。** 评估 + 跟踪组合。
- **Datadog。** 商业；原生解析 `gen_ai.*` 属性。
- **Honeycomb。** 列式；查询友好。

所有人都说 OTLP，线路格式。你的代码不关心。

### 跨 MCP 的传播

当 MCP 客户端调用服务器时，将 W3C traceparent 头注入请求。Streamable HTTP 支持标准头。Stdio 不原生携带 HTTP 头；规范的 2026 路线图讨论在 JSON-RPC 调用上添加 `_meta.traceparent` 字段。

在该功能发布之前：在每个请求的 `_meta` 中手动包含 traceparent。服务器记录跟踪 ID。

### 指标

与 span 一起，GenAI semconv 定义了指标：

- `gen_ai.client.token.usage` — 直方图。
- `gen_ai.client.operation.duration` — 直方图。
- `gen_ai.tool.execution.duration` — 直方图。

将这些用于不需要每次调用详细信息的仪表板。

### AgentOps 层

AgentOps（成立于 2024 年）专门从事 GenAI 可观察性。它包装流行的框架（LangGraph、Pydantic AI、CrewAI）以自动发出 OTel span。如果你的堆栈使用受支持的框架，这很有用；否则使用手动检测。

## 使用它

`code/main.py` 将 OTel 形状的 span 发出到 stdout（以 OTLP-JSON 风格的格式），用于一个调用 LLM、分发两个工具并进行一次 MCP 往返的代理。没有真正的导出器——本课程专注于 span 形状和属性集。将输出粘贴到 OTLP 兼容的查看器中，或者直接阅读它。

要看什么：

- 跟踪 ID 在所有 span 中共享。
- 父子链接通过 `parentSpanId` 编码。
- 必需的 `gen_ai.*` 属性已填充。
- 内容捕获默认关闭；一个场景通过环境变量打开它。

## 发布它

本课程生成 `outputs/skill-otel-genai-instrumentation.md`。给定一个代理代码库，该技能生成一个检测计划：在哪里添加 span，填充哪些属性，以及目标哪些导出器。

## 练习

1. 运行 `code/main.py`。计算 span 并识别哪个是 CLIENT vs INTERNAL。

2. 打开内容捕获（环境变量）并确认 `gen_ai.content.prompt` 和 `gen_ai.content.completion` 事件出现。注意对 PII 的影响。

3. 添加工具执行指标 `gen_ai.tool.execution.duration`，并将其作为每次调用的直方图样本发出。

4. 从父代理 span 将 traceparent 传播到 MCP 请求的 `_meta.traceparent` 字段。验证 MCP 服务器会看到相同的跟踪 ID。

5. 阅读 OTel GenAI semconv 规范。识别 semconv 中列出的一个属性，本课程的代码未发出。添加它。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| OTel | “OpenTelemetry” | 跟踪、指标、日志的开放标准 |
| GenAI semconv | “GenAI 语义约定” | LLM / 工具 / 代理 span 的稳定属性名称 |
| `gen_ai.*` | “属性命名空间” | 所有 GenAI 属性共享此前缀 |
| Span | “计时操作” | 具有开始、结束和属性的工作单元 |
| Trace | “跨 span 祖先” | 共享跟踪 ID 的 span 树 |
| SpanKind | “CLIENT / SERVER / INTERNAL” | 关于 span 方向的提示 |
| OTLP | “OpenTelemetry 行协议” | 导出器的线路格式 |
| 选择加入的内容 | “提示 / 完成捕获” | 默认关闭；环境变量启用 |
| traceparent | “W3C 头” | 跨服务传播跟踪上下文 |
| 导出器 | “特定于后端的发送器” | 将 span 发送到 Jaeger / Datadog 等的组件 |

## 进一步阅读

- [OpenTelemetry — GenAI semconv](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — GenAI span、指标和事件的规范约定
- [OpenTelemetry — GenAI span](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/) — LLM 和工具执行 span 属性列表
- [OpenTelemetry — GenAI 代理 span](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/) — 代理级 `invoke_agent` span
- [open-telemetry/semantic-conventions — GenAI span](https://github.com/open-telemetry/semantic-conventions/blob/main/docs/gen-ai/gen-ai-spans.md) — GitHub 托管的真实来源
- [Datadog — LLM OTel 语义约定](https://www.datadoghq.com/blog/llm-otel-semantic-convention/) — 生产集成演练