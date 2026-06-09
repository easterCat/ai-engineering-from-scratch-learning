# 结构化输出与约束解码

> 要求 LLM 返回 JSON。大多数时候得到 JSON。在生产中，"大多数"是问题。约束解码通过在采样前编辑 logit 将"大多数"变成"总是"。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 5 · 17 (聊天机器人), 阶段 5 · 19 (子词分词)
**时间：** ~60 分钟

## 问题描述

分类器提示 LLM："返回 {positive, negative, neutral} 之一。"模型返回"情感是积极的——这条评论压倒性地有利，因为客户明确表示他们……"你的解析器崩溃了。你的分类器 F1 是 0.0。

自由形式生成不是合同。它是建议。生产系统需要合同。

2026 年存在三层。

1. **提示。** 礼貌请求。"只返回 JSON 对象。"在前沿模型上约 80% 有效，较小模型更少。
2. **原生结构化输出 API。** OpenAI `response_format`、Anthropic 工具使用、Gemini JSON 模式。在支持的模式上可靠。供应商锁定。
3. **约束解码。** 在每个生成步骤修改 logit，使模型*无法*发出无效 token。结构上 100% 有效。适用于任何本地模型。

本课构建三者的直觉并命名何时使用哪个。

## 核心概念

![约束解码在每一步屏蔽无效 token](../assets/constrained-decoding.svg)

**约束解码如何工作。** 在每个生成步骤，LLM 在完整词汇（约 100k token）上产生 logit 向量。一个 *logit 处理器*位于模型和采样器之间。它计算给定目标语法——JSON Schema、正则表达式、上下文无关语法——当前位置哪些 token 有效，并将所有无效 token 的 logit 设置为负无穷。剩余 logit 上的 softmax 仅将概率质量放在有效延续上。

2026 年的实现：

- **Outlines。** 将 JSON Schema 或正则表达式编译为有限状态机。每个 token 获得 O(1) 有效下一 token 查找。基于 FSM，因此递归模式需要展平。
- **XGrammar / llguidance。** 上下文无关语法引擎。处理递归 JSON Schema。近零解码开销。OpenAI 在其 2025 结构化输出实现中感谢了 llguidance。
- **vLLM 引导解码。** 内置 `guided_json`、`guided_regex`、`guided_choice`、`guided_grammar`，通过 Outlines、XGrammar 或 lm-format-enforcer 后端。
- **Instructor。** 基于 Pydantic 的包装器，适用于任何 LLM。验证失败时重试。跨供应商，但不修改 logit——它依赖重试 + 结构化输出感知提示。

### 反直觉的结果

约束解码通常*比*无约束生成*更快*。两个原因。首先，它缩小了下一 token 搜索空间。其次，聪明的实现对于强制 token（如 `{"name": "` 这样的脚手架——每个字节都是确定的）完全跳过 token 生成。

### 代价高昂的陷阱

字段顺序很重要。将 `answer` 放在 `reasoning` 之前，模型在思考之前就做出了答案。JSON 有效。答案错误。没有验证能捕获它。

```json
// BAD
{"answer": "yes", "reasoning": "because ..."}

// GOOD
{"reasoning": "... therefore ...", "answer": "yes"}
```

Schema 字段顺序是逻辑，不是格式。

## 动手实践

### 步骤 1：从零开始的正则约束生成

见 `code/main.py` 的独立 FSM 实现。30 行的核心思想：

```python
def mask_logits(logits, valid_token_ids):
    mask = [float("-inf")] * len(logits)
    for tid in valid_token_ids:
        mask[tid] = logits[tid]
    return mask


def generate_constrained(model, tokenizer, prompt, fsm):
    ids = tokenizer.encode(prompt)
    state = fsm.initial_state
    while not fsm.is_accept(state):
        logits = model.next_token_logits(ids)
        valid = fsm.valid_tokens(state, tokenizer)
        logits = mask_logits(logits, valid)
        tok = sample(logits)
        ids.append(tok)
        state = fsm.transition(state, tok)
    return tokenizer.decode(ids)
```

FSM 跟踪我们已满足语法的哪些部分。`valid_tokens(state, tokenizer)` 计算哪些词汇 token 可以推进 FSM 而不离开接受路径。

### 步骤 2：Outlines 用于 JSON Schema

```python
from pydantic import BaseModel
from typing import Literal
import outlines


class Review(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float
    evidence_span: str


model = outlines.models.transformers("meta-llama/Llama-3.2-3B-Instruct")
generator = outlines.generate.json(model, Review)

result = generator("Classify: 'The wait staff was attentive and the food arrived hot.'")
print(result)
# Review(sentiment='positive', confidence=0.93, evidence_span='attentive ... hot')
```

零验证错误。永远。FSM 使无效输出不可达。

### 步骤 3：Instructor 用于供应商无关的 Pydantic

```python
import instructor
from anthropic import Anthropic
from pydantic import BaseModel, Field


class Invoice(BaseModel):
    vendor: str
    total_usd: float = Field(ge=0)
    line_items: list[str]


client = instructor.from_anthropic(Anthropic())
invoice = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=1024,
    response_model=Invoice,
    messages=[{"role": "user", "content": "Extract from: 'Acme Corp $420. Widget, Gizmo.'"}],
)
```

不同机制。Instructor 不接触 logit。它将模式格式化到提示中，解析输出，并在验证失败时重试（默认 3 次）。适用于任何供应商。重试增加延迟和成本。跨供应商可移植性是卖点。

### 步骤 4：原生供应商 API

```python
from openai import OpenAI

client = OpenAI()
response = client.responses.create(
    model="gpt-5",
    input=[{"role": "user", "content": "Classify: 'The food was cold.'"}],
    text={"format": {"type": "json_schema", "name": "sentiment",
          "schema": {"type": "object", "required": ["sentiment"],
                     "properties": {"sentiment": {"type": "string",
                                                  "enum": ["positive", "negative", "neutral"]}}}}},
)
print(response.output_parsed)
```

服务器端约束解码。与 Outlines 在支持模式上的可靠性持平。无本地模型管理。将你锁定到供应商。

## 陷阱

- **递归模式。** Outlines 将递归展平到固定深度。树结构输出（嵌套注释、AST）需要 XGrammar 或 llguidance（基于 CFG）。
- **巨大枚举。** 10,000 选项枚举编译缓慢或超时。切换到检索器：先预测 top-k 候选，约束到这些。
- **语法太严格。** 强制 `date: "YYYY-MM-DD"` 正则，模型无法为缺失日期输出 `"unknown"`。模型通过发明日期来补偿。允许 `null` 或哨兵。
- **过早承诺。** 见上述字段顺序陷阱。始终将推理放在前面。
- **没有模式的供应商 JSON 模式。** 纯 JSON 模式仅保证有效 JSON，不保证对你的用例有效。始终提供完整模式。

## 实际应用

2026 年技术栈：

| 情况 | 选择 |
|------|------|
| OpenAI/Anthropic/Google 模型，简单模式 | 原生供应商结构化输出 |
| 任何供应商，Pydantic 工作流，可容忍重试 | Instructor |
| 本地模型，需要 100% 有效性，扁平模式 | Outlines (FSM) |
| 本地模型，递归模式 | XGrammar 或 llguidance |
| 自托管推理服务器 | vLLM 引导解码 |
| 可接受重试的批量处理 | Instructor + 最便宜的模型 |

## 交付成果

保存为 `outputs/skill-structured-output-picker.md`：

```markdown
---
name: structured-output-picker
description: 选择结构化输出方法、模式设计和验证计划。
version: 1.0.0
phase: 5
lesson: 20
tags: [nlp, llm, structured-output]
---

给定用例（供应商、延迟预算、模式复杂度、故障容忍度），输出：

1. 机制。原生供应商结构化输出、Instructor 重试、Outlines FSM 或 XGrammar CFG。一句话原因。
2. 模式设计。字段顺序（推理在前，答案在后）、"未知"的可空字段、枚举 vs 正则、必填字段。
3. 故障策略。最大重试次数、回退模型、优雅 `null` 处理、分布外拒绝。
4. 验证计划。模式合规率（目标 100%）、语义有效性（LLM 判断）、字段覆盖率、延迟 p50/p99。

拒绝任何将 `answer` 或 `decision` 放在推理字段之前的设计。拒绝使用没有模式的裸 JSON 模式。标记递归模式在仅 FSM 库后面。
```

## 练习

1. **简单。** 提示小型开源模型（如 Llama-3.2-3B）不使用约束解码来生成 `Review(sentiment, confidence, evidence_span)`。测量 100 条评论中解析为有效 JSON 的比例。
2. **中等。** 相同语料库使用 Outlines JSON 模式。比较合规率、延迟和语义准确率。
3. **困难。** 从零开始为电话号码（`\d{3}-\d{3}-\d{4}`）实现正则约束解码器。验证 1000 个样本中零无效输出。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Constrained decoding | 强制有效输出 | 在每个生成步骤屏蔽无效 token logit。 |
| Logit processor | 约束的东西 | 函数：`(logits, state) -> masked_logits`。 |
| FSM | 有限状态机 | 编译的语法表示；O(1) 有效下一 token 查找。 |
| CFG | 上下文无关语法 | 处理递归的语法；比 FSM 慢但更有表达力。 |
| Schema field order | 重要吗？ | 重要——第一个字段承诺；始终将推理放在答案之前。 |
| Guided decoding | vLLM 的名称 | 相同概念，集成到推理服务器中。 |
| JSON mode | OpenAI 的早期版本 | 保证 JSON 语法；不保证模式匹配。 |

## 延伸阅读

- [Willard, Louf (2023). Efficient Guided Generation for LLMs](https://arxiv.org/abs/2307.09702) — Outlines 论文。
- [XGrammar paper (2024)](https://arxiv.org/abs/2411.15100) — 快速基于 CFG 的约束解码。
- [vLLM — Structured Outputs](https://docs.vllm.ai/en/latest/features/structured_outputs.html) — 推理服务器集成。
- [OpenAI — Structured Outputs guide](https://platform.openai.com/docs/guides/structured-outputs) — API 参考 + 注意事项。
- [Instructor library](https://python.useinstructor.com/) — Pydantic + 跨供应商重试。
- [JSONSchemaBench (2025)](https://arxiv.org/abs/2501.10868) — 6 个约束解码框架的基准测试。
