# 提示缓存与上下文缓存

> 你的系统提示是4,000个token。你的RAG上下文是20,000个token。你每次都发送这两个。你也为这两个付费——每次都付费。提示缓存让提供商在他们那边保持该前缀温暖，并在重用时按正常费率的10%计费。正确使用时，它将推理成本降低50-90%，首token延迟降低40-85%。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段11 · 01（提示工程），阶段11 · 05（上下文工程），阶段11 · 11（缓存与成本）
**时间：** ~60分钟

## 问题

一个编码代理在对话的每一轮都向Claude发送相同的15,000 token系统提示。20轮，输入token每美元3美元，仅输入成本就是0.90美元——还没算用户实际消息。乘以每天10,000次对话，账单达到每天9,000美元，而这些文本从未改变。

你无法在不损害质量的情况下缩小提示。你无法避免发送它——模型每一轮都需要它。唯一的办法是停止为提供商已经见过的前缀支付全价。

这个办法就是提示缓存。Anthropic在2024年8月发布了它（2025年有1小时扩展TTL变体），OpenAI在那年晚些时候自动化了它，Google在Gemini 1.5旁边发布了显式上下文缓存，现在三者都在其前沿模型上将其作为一等特性提供。

## 概念

![提示缓存：一次写入，廉价读取](../assets/prompt-caching.svg)

**机制。** 当请求的前缀与最近请求匹配时，提供商从上一次运行提供KV-cache，而不是重新编码token。你第一次支付少量写入溢价，之后每次支付大量读取折扣。

**2026年的三种提供商风格。**

| 提供商 | API风格 | 命中折扣 | 写入溢价 | 默认TTL | 最小可缓存 |
|--------|---------|----------|----------|---------|------------|
| Anthropic | 在内容块上显式`cache_control`标记 | 输入降价90% | 25%附加费 | 5分钟（可延长至1小时） | 1,024 token（Sonnet/Opus），2,048（Haiku） |
| OpenAI | 自动前缀检测 | 输入降价50% | 无 | 最长1小时（尽力而为） | 1,024 token |
| Google (Gemini) | 显式`CachedContent` API | 按存储计费；读取约为正常费率的25% | 每token·小时存储费 | 用户设置（默认1小时） | 4,096 token（Flash），32,768（Pro） |

**不变量。** 三者都只缓存前缀。如果任何token在请求之间不同，第一个不同token之后的所有内容都是未命中。将*稳定*部分放在顶部，*可变*部分放在底部。

### 缓存友好的布局

```
[system prompt]          <-- 缓存这个
[tool definitions]       <-- 缓存这个
[few-shot examples]      <-- 缓存这个
[retrieved documents]    <-- 如果重用则缓存，否则不缓存
[conversation history]   <-- 缓存到上一轮
[current user message]   <-- 永不缓存（每次都不同）
```

违反顺序——将用户消息放在系统提示之上，在few-shot之间交错动态检索——缓存永远不会命中。

### 盈亏平衡计算

Anthropic的25%写入溢价意味着缓存块必须至少读取两次才能净省钱。1次写入 + 1次读取平均每次请求0.675倍成本（节省32%）；1次写入 + 10次读取平均0.205倍（节省80%）。经验法则：缓存任何你预期在TTL内至少重用3次的内容。

## 构建

### 步骤1：Anthropic提示缓存与显式标记

```python
import anthropic

client = anthropic.Anthropic()

SYSTEM = [
    {
        "type": "text",
        "text": "You are a senior Python reviewer. Follow the rubric exactly.\n\n" + RUBRIC_15K_TOKENS,
        "cache_control": {"type": "ephemeral"},
    }
]

def review(code: str):
    return client.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        system=SYSTEM,
        messages=[{"role": "user", "content": code}],
    )
```

`cache_control`标记告诉Anthropic存储该块5分钟。在该窗口内重用会命中；过期后重用会再次写入。

**响应使用字段：**

```python
response = review(code_a)
response.usage
# InputTokensUsage(
#     input_tokens=120,
#     cache_creation_input_tokens=15023,   # paid at 1.25x
#     cache_read_input_tokens=0,
#     output_tokens=340,
# )

response_b = review(code_b)
response_b.usage
# cache_creation_input_tokens=0
# cache_read_input_tokens=15023           # paid at 0.1x
```

在CI中检查这两个字段——如果`cache_read_input_tokens`在请求间保持为零，你的缓存键在漂移。

### 步骤2：1小时扩展TTL

对于长时间运行的批处理作业，5分钟默认值会在作业间过期。设置`ttl`：

```python
{"type": "text", "text": RUBRIC, "cache_control": {"type": "ephemeral", "ttl": "1h"}}
```

1小时TTL的写入溢价是2倍（比基线高50%而不是25%），但对于任何重用前缀超过5次的批处理，它很快就能收回。

### 步骤3：OpenAI自动缓存

OpenAI不提供任何配置。任何超过1,024 token的前缀如果与最近请求匹配，自动获得50%折扣。

```python
from openai import OpenAI
client = OpenAI()

resp = client.chat.completions.create(
    model="gpt-5",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},   # long and stable
        {"role": "user", "content": user_msg},
    ],
)
resp.usage.prompt_tokens_details.cached_tokens  # the discounted portion
```

相同的缓存友好的布局规则适用。有两件事会杀死OpenAI的缓存但不会杀死Anthropic的：更改`user`字段（用作缓存键组件）和重新排序工具。

### 步骤4：Gemini显式上下文缓存

Gemini将缓存视为一等对象，你可以创建和命名：

```python
from google import genai
from google.genai import types

client = genai.Client()

cache = client.caches.create(
    model="gemini-3-pro",
    config=types.CreateCachedContentConfig(
        display_name="rubric-v3",
        system_instruction=RUBRIC,
        contents=[FEW_SHOT_EXAMPLES],
        ttl="3600s",
    ),
)

resp = client.models.generate_content(
    model="gemini-3-pro",
    contents=["Review this code:\n" + code],
    config=types.GenerateContentConfig(cached_content=cache.name),
)
```

Gemini在缓存存活期间按token·小时收取存储费，并以约正常输入费率的25%读取。当你在多天内跨多个会话重用相同的巨型提示时，这是正确的形式。

### 步骤5：在生产中测量命中率

参见`code/main.py`获取模拟的三提供商记账器，跟踪写入/读取/未命中计数并计算每1K请求的混合成本。根据目标命中率设置部署门限——大多数生产Anthropic设置在预热后应看到>80%的读取比例。

## 2026年仍然存在的陷阱

- **顶部的动态时间戳。** 系统提示顶部的"Current time: 2026-04-22 15:30:02"。每个请求都未命中。将时间戳移到缓存断点下方。
- **工具重新排序。** 以稳定顺序序列化工具——部署间的字典重排会破坏每次命中。
- **自由文本近似重复。** "You are helpful." vs "You are a helpful assistant." — 一字节差异 = 完全未命中。
- **太小的块。** Anthropic强制1,024 token下限（Haiku为2,048）。较小的块静默地不缓存。
- **盲目成本仪表板。** 将"输入token"分为缓存和未缓存。否则流量下降看起来像缓存获胜。

## 使用它

2026年缓存技术栈：

| 场景 | 选择 |
|------|------|
| 具有稳定10k+系统提示的代理，多轮 | Anthropic `cache_control`，5分钟TTL |
| 重用前缀30分钟以上的批处理作业 | Anthropic，`ttl: "1h"` |
| GPT-5上的无服务器端点，无自定义基础设施 | OpenAI自动（只需使你的前缀稳定且长） |
| 多天重用大型代码/文档语料库 | Gemini显式`CachedContent` |
| 跨提供商回退 | 在提供商间保持可缓存前缀布局相同，以便任何命中都有效 |

与语义缓存（阶段11 · 11）结合用于用户消息层：提示缓存处理*token相同*的重用，语义缓存处理*含义相同*的重用。

## 交付

保存`outputs/skill-prompt-caching-planner.md`：

```markdown
---
name: prompt-caching-planner
description: Design a cache-friendly prompt layout and pick the right provider caching mode.
version: 1.0.0
phase: 11
lesson: 15
tags: [llm-engineering, caching, cost]
---

Given a prompt (system + tools + few-shot + retrieval + history + user) and a usage profile (requests per hour, TTL needed, provider), output:

1. Layout. Reordered sections with a single cache breakpoint marked; explain which sections are stable, which are volatile.
2. Provider mode. Anthropic cache_control, OpenAI automatic, or Gemini CachedContent. Justify from TTL and reuse pattern.
3. Break-even. Expected reads per write within TTL; net cost vs no-cache with math.
4. Verification plan. CI assertion that cache_read_input_tokens > 0 on the second identical request; dashboard split by cached vs uncached tokens.
5. Failure modes. List the three most likely reasons the cache will miss in this setup (dynamic timestamp, tool reorder, near-duplicate text) and how you will prevent each.

Refuse to ship a cache plan that places a dynamic field above the breakpoint. Refuse to enable 1h TTL without a reuse count that makes the 2x write premium pay back.
```

## 练习

1. **简单。** 对Claude进行10轮对话，使用5,000 token系统提示。不带`cache_control`运行一次，然后带`cache_control`运行一次。报告每次的输入token账单。
2. **中等。** 编写一个测试工具，给定提示模板和请求日志，计算每个提供商（Anthropic 5m、Anthropic 1h、OpenAI自动、Gemini显式）的预期命中率和美元节省。
3. **困难。** 构建一个布局优化器：给定提示和标记为`stable=True/False`的字段列表，在不丢失信息的情况下重写提示，将单个缓存断点放在最大缓存友好位置。在真实Anthropic端点上验证。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| 提示缓存 | "使长提示变便宜" | 重用提供商端的KV-cache用于匹配前缀；重复输入token的50-90%折扣。 |
| `cache_control` | "Anthropic标记" | 声明"到这里为止都是可缓存的"的内容块属性；`{"type": "ephemeral"}`。 |
| 缓存写入 | "支付溢价" | 填充缓存的第一次请求；在Anthropic上按~1.25倍输入费率计费，OpenAI免费。 |
| 缓存读取 | "折扣" | 匹配前缀的后续请求；按10%（Anthropic）、50%（OpenAI）、~25%（Gemini）计费。 |
| TTL | "存活时间" | 缓存保持温暖的秒数；Anthropic默认5分钟（可延长1小时），OpenAI尽力最长1小时，Gemini用户设置。 |
| 扩展TTL | "1小时Anthropic缓存" | `{"type": "ephemeral", "ttl": "1h"}`；2倍写入溢价，但对于批处理重用值得。 |
| 前缀匹配 | "为什么我的缓存未命中" | 只有当从开头到断点的每个token都字节相同时，缓存才会命中。 |
| 上下文缓存（Gemini） | "显式那个" | Google的命名、存储计费缓存对象；最适合大型语料库的多天重用。 |

## 延伸阅读

- [Anthropic — Prompt caching](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching) — `cache_control`、1小时TTL、盈亏平衡表。
- [OpenAI — Prompt caching](https://platform.openai.com/docs/guides/prompt-caching) — 自动前缀匹配。
- [Google — Context caching](https://ai.google.dev/gemini-api/docs/caching) — `CachedContent` API和存储定价。
- [Anthropic engineering — Prompt caching for long-context workloads](https://www.anthropic.com/news/prompt-caching) — 原始发布文章，包含延迟数据。
- 阶段11 · 05（上下文工程）——在哪里切分提示以便缓存可以命中。
- 阶段11 · 11（缓存与成本）——在用户消息上将提示缓存与语义缓存配对。
- [Pope et al., "Efficiently Scaling Transformer Inference" (2022)](https://arxiv.org/abs/2211.05102) — 提示缓存暴露给用户的KV-cache内存模型；解释了为什么缓存前缀的重读比重新计算便宜约10倍。
- [Agrawal et al., "SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills" (2023)](https://arxiv.org/abs/2308.16369) — 预填充是提示缓存捷径的阶段；本文解释了为什么TTFT在缓存命中时急剧下降而TPOT不受影响。
- [Leviathan et al., "Fast Inference from Transformers via Speculative Decoding" (2023)](https://arxiv.org/abs/2211.17192) — 提示缓存与推测解码、Flash Attention和MQA/GQA并列为弯曲推理成本曲线的杠杆；阅读本文了解其他三个。
