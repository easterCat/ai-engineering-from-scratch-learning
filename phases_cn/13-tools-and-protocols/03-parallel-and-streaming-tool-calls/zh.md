# 并行工具调用和流式传输

> 三个独立的天气查询串行化是三次往返。并行运行它们，总时间缩减为最慢的单次调用。每个前沿提供商现在在一轮中发出多个工具调用。回报是真实的；管道是微妙的。本课程涵盖两部分：并行扇出和流式参数重组，重点关注 ID 关联陷阱。

**类型：** 构建  
**语言：** Python（标准库，线程池 + 流式传输工具）  
**前置条件：** 阶段 13 · 02（函数调用深入探讨）  
**时间：** 约 75 分钟  

## 学习目标

- 解释为什么存在 `parallel_tool_calls: true` 以及何时禁用它。
- 在并行扇出期间，将流式参数块关联到正确的工具调用 ID。
- 将部分 `arguments` 字符串重组为完整的 JSON，而不提前解析。
- 运行一个三城市天气基准测试，演示顺序与并行的延迟差异。

## 问题

没有并行调用，一个回答“班加罗尔、东京和苏黎世的天气如何”的智能体会这样做：

```
user -> LLM
LLM -> call get_weather(Bengaluru)
host -> run executor, reply with result
LLM -> call get_weather(Tokyo)
host -> run executor, reply with result
LLM -> call get_weather(Zurich)
host -> run executor, reply with result
LLM -> final text answer
```

三次 LLM 往返，每次还要支付执行器延迟。大约是理想挂钟时间的 4 倍。

有了并行调用：

```
user -> LLM
LLM -> call get_weather(Bengaluru); call get_weather(Tokyo); call get_weather(Zurich)
host -> run all three executors concurrently, reply with three results
LLM -> final text answer
```

一次 LLM 往返。执行器时间是三者的最大值，而不是总和。OpenAI、Anthropic 和 Gemini 的生产基准测试显示，在扇出工作负载上挂钟时间减少了 60% 到 70%。

代价是关联复杂性。当三个调用无序完成时，你的结果必须携带匹配的 `tool_call_id`，以便模型可以将它们排列整齐。当结果流式传输时，你必须在执行前将部分参数片段组装成完整的 JSON。Gemini 3 添加唯一 ID 的部分原因是为了解决一个现实世界的问题：对同一工具的两个并行调用无法区分。

## 概念

### 启用并行

- **OpenAI。** `parallel_tool_calls: true` 默认开启。设置 `false` 以强制串行。
- **Anthropic。** 通过 `disable_parallel_tool_use: false` 启用并行（Claude 3.5 及更高版本默认）。设置 `true` 为串行。
- **Gemini。** 始终具备并行能力；`tool_config.function_calling_config.mode = "AUTO"` 让模型决定。

当工具具有排序依赖性（`create_file` 然后 `write_file`），当一个调用的输出为另一个调用的输入提供信息，或者当速率限制器无法处理扇出时，禁用并行。

### ID 关联

模型发出的每个调用都有一个 `id`。主机返回的每个结果必须包含相同的 ID。没有这个，结果是模糊的。

- **OpenAI。** 每个工具角色消息上的 `tool_call_id`。
- **Anthropic。** 每个 `tool_result` 块上的 `tool_use_id`。
- **Gemini。** 每个 `functionResponse` 上的 `id`（Gemini 3 及更高版本；Gemini 2 按名称匹配，这对于同名并行调用会中断）。

### 并发运行调用

主机在自己的线程、协程或远程工作器上运行每个调用的执行器。最简单的工具使用线程池；生产使用带有 `asyncio.gather` 或结构化并发的 asyncio。完成顺序是不可预测的——ID 是标识符。

一个常见错误：按调用列表顺序而不是完成顺序回复结果。这通常有效，因为模型只关心 `tool_call_id`，但如果结果被丢弃或重复，无序提交会使调试更困难。最好按完成顺序回复，并带有显式 ID。

### 流式工具调用

当模型流式传输时，`arguments` 分片到达。三个并行调用的三个独立流在线路上交织。你需要每个 ID 一个累加器。

按提供商划分的形状：

- **OpenAI。** 每个块是 `choices[0].delta.tool_calls[i].function.arguments`（部分字符串）。块携带 `index`（调用列表中的位置）。你按索引累积，首次出现时读取 `id`，并在 `finish_reason = "tool_calls"` 时解析 JSON。
- **Anthropic。** 流事件是 `message_start`，然后每个块一个 `content_block_start`，类型为 `tool_use`（包含 id、name、空 input）。`content_block_delta` 事件携带 `input_json_delta` 块。`content_block_stop` 关闭每个块。
- **Gemini。** `streamFunctionCallArguments`（Gemini 3 及更高版本）发出带有 `functionCallId` 的块，以便调用可以干净地交织。在 Gemini 3 之前，流式传输一次返回一个完整调用。

### 部分 JSON 和提前解析陷阱

你无法在 `arguments` 完成之前解析它。部分 JSON 例如 `{"city": "Beng` 无效并会引发错误。正确的门控是提供商的调用结束信号：OpenAI 的 `finish_reason = "tool_calls"`、Anthropic 的 `content_block_stop` 或 Gemini 的流结束事件。只有那时才尝试 `json.loads`。更健壮的方法使用增量 JSON 解析器，在结构完成时产生事件；OpenAI 的流式传输指南建议将其用于显示实时“思考”指示器的用户体验。花括号计数作为完整性测试不可靠（引号字符串或转义内容中的花括号会导致误报），应仅用作非正式调试启发式方法。

### 无序完成

```
call_A: fast API, returns first
call_B: slow API, returns second
call_C: median API, returns third
```

主机回复仍必须引用 ID：

```
[{role: "tool", tool_call_id: "call_A", content: ...},
 {role: "tool", tool_call_id: "call_B", content: ...},
 {role: "tool", tool_call_id: "call_C", content: ...}]
```

在 OpenAI 或 Anthropic 上，回复顺序对正确性无关紧要。Gemini 接受任何顺序，只要 ID 匹配。

### 基准测试：顺序与并行

`code/main.py` 中的工具模拟了三个执行器，延迟分别为 400、600 和 800 毫秒。顺序运行总耗时 1800 毫秒。并行运行耗时 max(400, 600, 800) = 800 毫秒。差异是恒定的，而不是成比例的，因此节省随工具数量增长。

现实世界的警告：并行调用会给下游 API 带来压力。对速率限制服务的 10 路扇出会失败。阶段 13 · 17 涵盖网关级别的背压；重试语义计划在未来的阶段中介绍。

### 流式扇出挂钟时间

如果模型本身流式传输，你可以在一个调用的参数完成后立即开始执行，而不是等待所有调用最终确定。这是 OpenAI 文档中记录但并非所有 SDK 都公开的优化。本课程中的工具这样做：一旦模拟流产生完整的参数对象，主机就启动该调用。

## 使用它

`code/main.py` 有两部分。第一部分使用 `concurrent.futures.ThreadPoolExecutor` 顺序和并行运行三个模拟天气调用，并打印挂钟时间。第二部分重放一个假的流式响应——三个并行调用的 `arguments` 块在一个流上交织——并使用 `StreamAccumulator` 按 ID 重组它们。没有 LLM，没有网络，只有重组逻辑。

要看什么：

- 顺序计时器达到 1.8 秒。并行计时器在相同的假延迟下达到 0.8 秒。
- 累加器通过按 ID 缓冲并仅在每个调用的 JSON 完成时解析来处理乱序到达的块。
- 一旦 ID 的参数最终确定，执行器就启动，而不是在所有流结束后。

## 发布它

本课程生成 `outputs/skill-parallel-call-safety-check.md`。给定一个工具注册表，该技能审计哪些工具可以安全并行化，哪些具有排序依赖性，哪些会压倒下游速率限制——返回一个带有每个工具 `parallel_safe` 标志的修订注册表。

## 练习

1. 运行 `code/main.py` 并改变模拟延迟。确认并行与顺序的比率大约为 `max/sum`（实际运行由于线程调度、序列化和工具开销而略有偏离理想值）。在什么延迟分布下并行停止重要？

2. 扩展累加器以处理“调用在流中被取消”的情况，方法是丢弃其缓冲区并发出 `cancelled` 事件。哪个提供商明确记录了这种情况？检查 Anthropic 的 `content_block_stop` 语义和 OpenAI 的 `finish_reason: "length"` 行为。

3. 用 `asyncio.gather` 替换线程池。对两者进行基准测试。你应该看到异步的小幅改进，因为上下文切换成本更低，但前提是执行器执行真实的 I/O。

4. 选择两个不应并行化的工具（例如 `create_file` 然后 `write_file`）。向注册表添加 `ordering_dependency` 图，并基于该图门控并行扇出。这是依赖感知调度的最小机制，未来的代理工程阶段将其形式化。

5. 阅读 OpenAI 的并行函数调用部分和 Anthropic 的 `disable_parallel_tool_use` 文档。识别 Anthropic 建议禁用并行性的一种现实世界工具类型。（提示：对同一资源的产生后果的更改。）

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| 并行工具调用 | “一轮中的扇出” | 模型在一个助手中发出多个工具调用 |
| `parallel_tool_calls` | “OpenAI 的标志” | 启用或禁用多调用发出 |
| `disable_parallel_tool_use` | “Anthropic 的反向标志” | 退出标志；默认是启用并行 |
| 工具调用 ID | “关联句柄” | 每个调用的标识符，结果消息必须回应 |
| 累加器 | “流缓冲区” | 部分 `arguments` 块的每 ID 字符串缓冲区 |
| 无序完成 | “最快的先完成” | 并行调用以不可预测的顺序完成；ID 是粘合剂 |
| 依赖图 | “排序约束” | 输出馈入其他工具输入的工具；不能并行化 |
| 提前解析陷阱 | “JSON.parse 爆炸了” | 尝试解析不完整的 `arguments` 字符串 |
| `streamFunctionCallArguments` | “Gemini 3 功能” | 带有每个调用唯一 ID 的流式参数块 |
| 完成顺序回复 | “不要等待全部” | 结果到达时立即回复，按 ID 键控 |

## 进一步阅读

- [OpenAI — 并行函数调用](https://platform.openai.com/docs/guides/function-calling#parallel-function-calling) — 默认行为和退出标志
- [Anthropic — 工具使用：实现工具使用](https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/implementing-tool-use) — `disable_parallel_tool_use` 和结果批处理
- [Google — Gemini 函数调用并行部分](https://ai.google.dev/gemini-api/docs/function-calling) — Gemini 3 中的 ID 关联并行调用
- [OpenAI — 带工具的流式响应](https://platform.openai.com/docs/api-reference/responses-streaming) — OpenAI 流的分块参数重组
- [Anthropic — 流式消息](https://docs.anthropic.com/en/api/messages-streaming) — 带有 `input_json_delta` 的 `content_block_delta`