# 结构化输出——JSON Schema、Pydantic、Zod、受限解码

> “礼貌地要求模型返回 JSON”在前沿模型上也有 5% 到 15% 的失败率。结构化输出通过受限解码弥合了这一差距：模型被字面阻止发出违反模式的令牌。OpenAI 的严格模式、Anthropic 的模式类型化工具使用、Gemini 的 `responseSchema`、Pydantic AI 的 `output_type` 和 Zod 的 `.parse` 是同一想法的五种表面形式。本课程构建模式验证器和严格模式契约，学习者将在每个生产提取管道中使用它们。

**类型：** 构建  
**语言：** Python（标准库，JSON Schema 2020-12 子集）  
**前置条件：** 阶段 13 · 02（函数调用深入探讨）  
**时间：** 约 75 分钟  

## 学习目标

- 使用正确的约束（enum、min/max、required、pattern）为提取目标编写 JSON Schema 2020-12。
- 解释为什么严格模式和受限解码提供与“生成后验证”不同的保证。
- 区分三种失败模式：解析错误、模式违反、模型拒绝。
- 发布一个带有类型化修复和类型化拒绝处理的提取管道。

## 问题

一个读取采购订单电子邮件的智能体需要将自由文本转换为 `{customer, line_items, total_usd}`。三种方法。

**方法一：提示 JSON。** “以 JSON 格式回复，字段为 customer、line_items、total_usd。”在前沿模型上成功率为 85% 到 95%。失败方式有六种：缺少花括号、尾随逗号、错误类型、虚构字段、在令牌限制处截断、泄露文本如“这是你的 JSON：”。

**方法二：生成后验证。** 自由生成，解析，根据模式验证，失败时重试。可靠但昂贵——你为每次重试付费，截断错误每次出现都多付出一轮。

**方法三：受限解码。** 提供商在解码时强制执行模式。无效令牌从采样分布中屏蔽。输出保证可解析并保证通过验证。失败折叠为一种模式：拒绝（模型决定输入不符合模式）。

每个 2026 年的前沿提供商都发布了某种形式的方法三。

- **OpenAI。** `response_format: {type: "json_schema", strict: true}` 加上响应中的 `refusal`（如果模型拒绝）。
- **Anthropic。** `tool_use` 输入上的模式强制；`stop_reason: "refusal"` 不存在，但没有工具调用的 `end_turn` 是信号。
- **Gemini。** 请求级别的 `responseSchema`；2026 年 Gemini 为选定类型发布令牌级语法约束。
- **Pydantic AI。** `output_type=InvoiceModel` 发出类型化为 `InvoiceModel` 的结构化 `RunResult`。
- **Zod（TypeScript）。** 运行时解析器，根据 Zod 模式验证提供商输出；与 OpenAI 的 `beta.chat.completions.parse` 配对。

共同点：声明一次模式，端到端强制执行。

## 概念

### JSON Schema 2020-12——通用语言

每个提供商都接受 JSON Schema 2020-12。你最常用的构造：

- `type`：`object`、`array`、`string`、`number`、`integer`、`boolean`、`null` 之一。
- `properties`：字段名到子模式的映射。
- `required`：必须出现的字段名列表。
- `enum`：允许值的封闭集合。
- `minimum` / `maximum`（数字），`minLength` / `maxLength` / `pattern`（字符串）。
- `items`：应用于每个数组元素的子模式。
- `additionalProperties`：`false` 禁止额外字段（默认值因模式而异）。

OpenAI 严格模式添加三个要求：每个属性必须在 `required` 中列出，所有地方 `additionalProperties: false`，并且没有未解析的 `$ref`。如果你违反这些，API 在请求时返回 400。

### Pydantic，Python 绑定

Pydantic v2 通过 `model_json_schema()` 从数据类形状的模型生成 JSON Schema。Pydantic AI 包装了这个，所以你编写：

```python
class Invoice(BaseModel):
    customer: str
    line_items: list[LineItem]
    total_usd: Decimal
```

代理框架在边缘将模式转换为 OpenAI 严格模式、Anthropic `input_schema` 或 Gemini `responseSchema`。模型的输出作为类型化的 `Invoice` 实例返回。验证错误引发带有类型化错误路径的 `ValidationError`。

### Zod，TypeScript 绑定

Zod（`z.object({customer: z.string(), ...})`）是 TS 的等效物。OpenAI 的 Node SDK 公开 `zodResponseFormat(Invoice)`，它转换为 API 的 JSON Schema 负载。

### 拒绝

严格模式无法强制模型回答。如果输入无法适应模式（“电子邮件是一首诗，不是发票”），模型会发出一个包含原因的 `refusal` 字段。你的代码必须将此作为一等结果处理，而不是失败。拒绝也用作安全信号：被要求从受保护内容电子邮件中提取信用卡号的模型会返回带有安全原因的拒绝。

### 开放环境中的受限解码

开放权重实现使用三种技术。

1. **基于语法的解码**（`outlines`、`guidance`、`lm-format-enforcer`）：从模式构建确定性有限自动机；在每一步，屏蔽会违反 FSM 的令牌的 logits。
2. **带有 JSON 解析器的 Logit 屏蔽**：与模型同步运行流式 JSON 解析器；在每一步，计算有效的下一令牌集。
3. **带有验证器的推测解码**：廉价的草稿模型提议令牌，验证器强制执行模式。

商业提供商在幕后选择其中之一。2026 年的最新技术对于短结构化输出比纯生成更快，对于长结构化输出速度大致相同。

### 三种失败模式

1. **解析错误。** 输出不是有效的 JSON。在严格模式下不可能发生。在非严格提供商上仍可能发生。
2. **模式违反。** 输出解析了但违反了模式。在严格模式下不可能发生。在严格模式之外很常见。
3. **拒绝。** 模型拒绝。必须作为类型化结果处理。

### 重试策略

当你在严格模式之外（Anthropic 工具使用、非严格 OpenAI、旧版 Gemini）时，恢复模式是：

```
generate -> parse -> validate -> if fail, inject error and retry, max 3x
```

一次重试通常足够。三次重试可以捕获弱模型的不稳定。超过三次是模式糟糕的迹象：模型无法满足某些输入，需要修复提示或模式。

### 小模型支持

受限解码适用于小模型。具有语法强制的 3B 参数开放模型在结构化任务上优于具有原始提示的 70B 参数模型。这是结构化输出对生产重要的主要原因：它将可靠性与模型大小解耦。

## 使用它

`code/main.py` 在标准库中发布一个最小的 JSON Schema 2020-12 验证器（类型、必需、枚举、最小/最大、模式、项目、additionalProperties）。它包装一个 `Invoice` 模式，并将假 LLM 输出通过验证器运行，演示解析错误、模式违反和拒绝路径。在生产中将假输出替换为任何提供商的真实响应。

要看什么：

- 验证器返回一个类型化的 `[ValidationError]` 列表，包含路径和消息。这是你想要呈现给重试提示的形状。
- 拒绝分支不重试。它记录并返回类型化拒绝。阶段 14 · 09 将拒绝用作安全信号。
- `additionalProperties: false` 检查在对抗性测试输入上触发，显示为什么严格模式关上了虚构字段的大门。

## 发布它

本课程生成 `outputs/skill-structured-output-designer.md`。给定一个自由文本提取目标（发票、支持工单、简历等），该技能生成一个与严格模式兼容的 JSON Schema 2020-12 和一个镜像它的 Pydantic 模型，其中类型化拒绝和重试处理已存根。

## 练习

1. 运行 `code/main.py`。添加第四个测试用例，其 `total_usd` 为负数。确认验证器以 `minimum` 约束路径拒绝它。

2. 扩展验证器以支持带有判别器的 `oneOf`。常见情况：`line_item` 是产品或服务，由 `kind` 标记。严格模式在这里有微妙的规则；检查 OpenAI 的结构化输出指南。

3. 将相同的 Invoice 模式编写为 Pydantic BaseModel，并将 `model_json_schema()` 输出与你手工编写的模式进行比较。识别 Pydantic 默认设置但手工版本省略的一个字段。

4. 测量拒绝率。构建十个不应被提取的输入（一首歌词、一个数学证明、一封空白电子邮件），并通过严格模式的真实提供商运行它们。计算拒绝与虚构输出的数量。这是你感知拒绝重试的基准事实。

5. 从头到尾阅读 OpenAI 的结构化输出指南。识别一个它在严格模式下明确禁止但纯 JSON Schema 允许的构造。然后设计一个使用被禁止构造但非本质的模式，并重构为严格兼容。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| JSON Schema 2020-12 | “模式规范” | IETF 草案模式方言，每个现代提供商都使用 |
| 严格模式 | “保证模式” | OpenAI 标志，通过受限解码强制执行模式 |
| 受限解码 | “Logit 屏蔽” | 解码时强制执行，屏蔽无效的下一令牌 |
| 拒绝 | “模型拒绝” | 输入无法适应模式时的类型化结果 |
| 解析错误 | “无效 JSON” | 输出未解析为 JSON；在严格模式下不可能 |
| 模式违反 | “错误形状” | 解析了但违反了类型/必需/枚举/范围 |
| `additionalProperties: false` | “不允许额外内容” | 禁止未知字段；OpenAI 严格模式必需 |
| Pydantic BaseModel | “类型化输出” | 发出并验证 JSON Schema 的 Python 类 |
| Zod 模式 | “TypeScript 输出类型” | 用于提供商输出验证的 TS 运行时模式 |
| 语法强制 | “开放权重受限解码” | 基于 FSM 的 logit 屏蔽，如 outlines / guidance |

## 进一步阅读

- [OpenAI — 结构化输出](https://platform.openai.com/docs/guides/structured-outputs) — 严格模式、拒绝和模式要求
- [OpenAI — 引入结构化输出](https://openai.com/index/introducing-structured-outputs-in-the-api/) — 2024 年 8 月发布文章，解释解码保证
- [Pydantic AI — 输出](https://ai.pydantic.dev/output/) — 类型化 output_type 绑定，可序列化到每个提供商
- [JSON Schema — 2020-12 发布说明](https://json-schema.org/draft/2020-12/release-notes) — 规范规范
- [Microsoft — Azure OpenAI 中的结构化输出](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/structured-outputs) — 企业部署说明和严格模式注意事项