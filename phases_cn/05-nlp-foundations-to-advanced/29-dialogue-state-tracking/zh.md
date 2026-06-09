# 共指消解

> "她给他打了电话。他没接。医生在吃午饭。"三个指代指向两个人，没人被命名。共指消解弄清楚谁是谁。

**类型：** 学习
**语言：** Python
**前置课程：** 阶段 5 · 06 (NER), 阶段 5 · 07 (词性标注与句法分析)
**时间：** ~60 分钟

## 问题描述

从一篇 300 字文章中提取 Apple Inc. 的每个提及。当文章说"Apple"时很容易。当它说"这家公司"、"他们"、"库比蒂诺的科技巨头"或"乔布斯的公司"时就难了。如果不将这些提及解析到同一实体，你的 NER 管道会遗漏 60-80% 的提及。

共指消解将每个指代同一现实世界实体的表达链接到一个聚类。它是表面级 NLP（NER、句法分析）和下游语义（IE、QA、摘要、KG）之间的粘合剂。

为什么在 2026 年仍然重要尽管有 LLM：

- 受监管领域（银行、医疗、航空预订）需要确定性槽值，而不是自由形式生成。
- 工具使用智能体在调用 API 之前仍然需要槽解析。
- 多轮纠正比看起来更难："实际上不，改成周四。"

现代管道：经典 DST 概念 + LLM 提取器 + 结构化输出护栏。

## 核心概念

![DST：对话历史 → 槽值状态](../assets/dst.svg)

**任务结构。** 模式定义领域（餐厅、酒店、出租车）及其槽（菜系、区域、价格、人数）。每个槽可以为空、用封闭集合中的值填充（价格：{便宜, 中等, 昂贵}），或自由形式值（名称："The Copper Kettle"）。

**两种 DST 公式。**

- **分类。** 对每个（槽, 候选值）对预测是/否。适用于封闭词汇槽。2020 年前的标准。
- **生成。** 给定对话，作为自由文本生成槽值。适用于开放词汇槽。现代默认。

**指标。** 联合目标准确率（JGA）——*每个*槽都正确的轮次比例。全或无。MultiWOZ 2.4 排行榜在 2026 年约 83% 封顶。

**架构。**

1. **基于规则（槽正则 + 关键词）。** 狭窄领域的强基线。可调试。
2. **TripPy / BERT-DST。** 带 BERT 编码的基于复制的生成。LLM 前标准。
3. **LDST（LLaMA + LoRA）。** 带领域槽提示的指令调优 LLM。在 MultiWOZ 2.4 上达到 ChatGPT 级质量。
4. **无本体（2024-26）。** 跳过模式；直接生成槽名和值。处理开放领域。
5. **提示 + 结构化输出（2024-26）。** 带 Pydantic 模式 + 约束解码的 LLM。5 行代码，生产就绪。

### 经典失败模式

- **跨轮次共指。** "让我们坚持第一个选项。"需要解析哪个选项。
- **覆盖 vs 追加。** 用户说"加意大利菜"。你替换菜系还是追加？
- **隐式确认。** "好的"——那接受了提供的预订吗？
- **纠正。** "实际上改成晚上 7 点。"必须更新时间而不清除其他槽。
- **对先前系统话语的共指。** "是的，那个。"哪个"那个"？

## 动手实践

### 步骤 1：基于规则的槽提取器

见 `code/main.py`。正则 + 同义词词典覆盖狭窄领域中 70% 的经典话语：

```python
CUISINE_SYNONYMS = {
    "italian": ["italian", "pasta", "pizza", "italy"],
    "chinese": ["chinese", "chow mein", "noodles"],
}


def extract_cuisine(utterance):
    for canonical, synonyms in CUISINE_SYNONYMS.items():
        if any(syn in utterance.lower() for syn in synonyms):
            return canonical
    return None
```

在经典词汇之外很脆弱。适用于确定性槽确认。

### 步骤 2：状态更新循环

```python
def update_state(state, utterance):
    new_state = dict(state)
    for slot, extractor in SLOT_EXTRACTORS.items():
        value = extractor(utterance)
        if value is not None:
            new_state[slot] = value
    for slot in NEGATION_CLEARS:
        if is_negated(utterance, slot):
            new_state[slot] = None
    return new_state
```

三个不变量：

- 永不重置用户未触及的槽。
- 显式否定（"别管菜系了"）必须清除。
- 用户纠正（"实际上..."）必须覆盖，不是追加。

### 步骤 3：带结构化输出的 LLM 驱动 DST

```python
from pydantic import BaseModel
from typing import Literal, Optional
import instructor

class RestaurantState(BaseModel):
    cuisine: Optional[Literal["italian", "chinese", "indian", "thai", "any"]] = None
    area: Optional[Literal["north", "south", "east", "west", "center"]] = None
    price: Optional[Literal["cheap", "moderate", "expensive"]] = None
    people: Optional[int] = None
    day: Optional[str] = None


def llm_dst(history, llm):
    prompt = f"""You track the slot values of a restaurant booking across turns.
Dialogue so far:
{render(history)}

Update the state based on the latest user turn. Output only the JSON state."""
    return llm(prompt, response_model=RestaurantState)
```

Instructor + Pydantic 保证有效的状态对象。无正则，无模式不匹配，无幻觉槽。

### 步骤 4：JGA 评估

```python
def joint_goal_accuracy(predicted_states, gold_states):
    correct = sum(1 for p, g in zip(predicted_states, gold_states) if p == g)
    return correct / len(predicted_states)
```

校准：系统多少比例的轮次正确获得所有槽？对于 MultiWOZ 2.4，2026 年 top 系统：80-83%。你的领域系统应在你的狭窄词汇上超过那个，否则 LLM 基线会击败你。

### 步骤 5：处理纠正

```python
CORRECTION_CUES = {"actually", "no wait", "on second thought", "change that to"}


def is_correction(utterance):
    return any(cue in utterance.lower() for cue in CORRECTION_CUES)
```

检测到纠正时，覆盖最后更新的槽而不是追加。没有 LLM 帮助很难正确。现代模式：始终让 LLM 从历史重新生成整个状态而不是增量更新——这自然处理纠正。

## 陷阱

- **全历史重新生成成本。** 让 LLM 每轮重新生成状态总成本 O(n²) token。限制历史或总结较旧轮次。
- **模式漂移。** 事后添加新槽破坏旧训练数据。版本化你的模式。
- **大小写敏感。** "Italian"与"italian"与"ITALIAN"——处处归一化。
- **隐式继承。** 如果用户之前指定"4 人"，新请求不同时间不应清除人数。始终传递完整历史。
- **自由形式 vs 封闭集。** 名称、时间、地址需要自由形式槽；菜系和区域是封闭的。在模式中混合两者。

## 实际应用

2026 年技术栈：

| 情况 | 方法 |
|------|------|
| 狭窄领域（一两个意图） | 基于规则 + 正则 |
| 广泛领域，有标注数据可用 | LDST（LLaMA + LoRA 在 MultiWOZ 风格数据上） |
| 广泛领域，无标签，生产就绪 | LLM + Instructor + Pydantic 模式 |
| 语音/口头 | ASR + 归一化器 + LLM-DST |
| 多领域预订流程 | 带每领域 Pydantic 模式的模式引导 LLM |
| 受监管 | 基于规则为主，LLM 回退带确认流程 |

## 交付成果

保存为 `outputs/skill-dst-designer.md`：

```markdown
---
name: dst-designer
description: 设计对话状态跟踪器——模式、提取器、更新策略、评估。
version: 1.0.0
phase: 5
lesson: 29
tags: [nlp, dialogue, task-oriented]
---

给定用例（领域、语言、词汇开放度、合规需求），输出：

1. 模式。领域列表，每领域槽，每槽开放 vs 封闭词汇。
2. 提取器。基于规则/seq2seq/带 Pydantic 的 LLM。理由。
3. 更新策略。重新生成整个状态/增量；纠正处理；否定处理。
4. 评估。保留对话集上的联合目标准确率，槽级精确/召回，最难槽上的混淆。
5. 确认流程。何时显式要求用户确认（破坏性操作、低置信度提取）。

拒绝为受监管槽使用纯 LLM DST 而没有基于规则的二级检查。拒绝无法在用户纠正时回滚槽的 DST。标记没有版本标签的模式。
```

## 练习

1. **简单。** 在 `code/main.py` 中为 3 个槽（菜系、区域、价格）构建基于规则的状态跟踪器。在 10 个手工对话上测试。测量 JGA。
2. **中等。** 相同数据集使用 Instructor + Pydantic + 小型 LLM。比较 JGA。检查最难的轮次。
3. **困难。** 实现两者并路由：基于规则为主，基于规则发出 <2 个高置信度槽时 LLM 回退。测量组合 JGA 和每轮推理成本。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| DST | 对话状态跟踪 | 跨对话轮次维护槽值字典。 |
| Slot | 用户意图单元 | 后端需要的命名参数（菜系、日期）。 |
| Domain | 任务领域 | 餐厅、酒店、出租车——槽的集合。 |
| JGA | 联合目标准确率 | 每个槽都正确的轮次比例。全或无。 |
| MultiWOZ | 基准 | 多领域 WOZ 数据集；标准 DST 评估。 |
| Ontology-free DST | 无模式 | 直接生成槽名和值，无固定列表。 |
| Correction | "实际上..." | 覆盖先前填充槽的轮次。 |

## 延伸阅读

- [Budzianowski et al. (2018). MultiWOZ — A Large-Scale Multi-Domain Wizard-of-Oz](https://arxiv.org/abs/1810.00278) — 经典基准。
- [Feng et al. (2023). Towards LLM-driven Dialogue State Tracking (LDST)](https://arxiv.org/abs/2310.14970) — LLaMA + LoRA 指令调优用于 DST。
- [Heck et al. (2020). TripPy — A Triple Copy Strategy for Value Independent Neural Dialog State Tracking](https://arxiv.org/abs/2005.02877) — 基于复制的 DST 主力。
- [King, Flanigan (2024). Unsupervised End-to-End Task-Oriented Dialogue with LLMs](https://arxiv.org/abs/2404.10753) — 基于 EM 的无监督 TOD。
- [MultiWOZ leaderboard](https://github.com/budzianowski/multiwoz) — 经典 DST 结果。
