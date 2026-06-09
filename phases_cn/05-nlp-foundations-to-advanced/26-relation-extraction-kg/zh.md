# 关系抽取与知识图谱构建

> NER 找到了实体。实体链接锚定了它们。关系抽取找到它们之间的边。知识图谱是节点、边及其来源的总和。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 5 · 06 (NER), 阶段 5 · 25 (实体链接)
**时间：** ~60 分钟

## 问题描述

分析师阅读："Tim Cook 于 2011 年成为 Apple 的 CEO。"四个事实：

- `(Tim Cook, role, CEO)`
- `(Tim Cook, employer, Apple)`
- `(Tim Cook, start_date, 2011)`
- `(Apple, type, Organization)`

关系抽取（RE）将自由文本转换为结构化三元组 `(subject, relation, object)`。跨语料库聚合你就有了知识图谱。聚合并查询你就有了 RAG、分析或合规审计的推理基底。

2026 年的问题：LLM 热情地抽取关系。太热情了。它们幻觉出源文本不支持的三元组。没有来源，你无法区分真实三元组和看似合理的虚构。2026 年的答案是 AEVS 风格的锚定-验证管道。

## 核心概念

![文本 → 三元组 → 知识图谱](../assets/relation-extraction.svg)

**三元组形式。** `(subject_entity, relation_type, object_entity)`。关系来自封闭本体（Wikidata 属性、FIBO、UMLS）或开放集（OpenIE 风格，任何都可以）。

**三种抽取方法。**

1. **规则/模式。** Hearst 模式："X such as Y" → `(Y, isA, X)`。加手工正则。脆弱、精确、可解释。
2. **监督分类器。** 给定句子中的两个实体提及，从固定集合预测关系。在 TACRED、ACE、KBP 上训练。2015-2022 年的标准。
3. **生成式 LLM。** 提示模型发射三元组。开箱即用。需要来源，否则幻觉看似合理的垃圾。

**AEVS（锚定-抽取-验证-补充，2026）。** 当前的幻觉缓解框架：

- **锚定。** 用精确位置识别每个实体片段和关系短语片段。
- **抽取。** 生成链接到锚定片段的三元组。
- **验证。** 将每个三元组元素匹配回源文本；拒绝任何不被支持的。
- **补充。** 覆盖通道确保没有锚定片段被丢弃。

幻觉急剧下降。需要更多计算但可审计。

**开放 vs 封闭的权衡。**

- **封闭本体。** 固定属性列表（例如 Wikidata 的 11,000+ 属性）。可预测。可查询。难以发明。
- **开放 IE。** 任何动词短语成为关系。高召回。低精确。查询混乱。

生产 KG 通常混合：开放 IE 用于发现，然后在合并到主图谱之前将关系规范化到封闭本体。

## 动手实践

### 步骤 1：基于模式的抽取

```python
PATTERNS = [
    (r"(?P<s>[A-Z]\w+) (?:is|was) (?:a|an|the) (?P<o>[A-Z]?\w+)", "isA"),
    (r"(?P<s>[A-Z]\w+) (?:is|was) born in (?P<o>\w+)", "bornIn"),
    (r"(?P<s>[A-Z]\w+) works? (?:at|for) (?P<o>[A-Z]\w+)", "worksAt"),
    (r"(?P<s>[A-Z]\w+) founded (?P<o>[A-Z]\w+)", "founded"),
]
```

见 `code/main.py` 的完整玩具抽取器。Hearst 模式仍在领域特定管道中使用，因为它们可调试。

### 步骤 2：监督关系分类

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained("Babelscape/rebel-large")
model = AutoModelForSequenceClassification.from_pretrained("Babelscape/rebel-large")

text = "Tim Cook was born in Alabama. He later became CEO of Apple."
encoded = tok(text, return_tensors="pt", truncation=True)
output = model.generate(**encoded, max_length=200)
triples = tok.batch_decode(output, skip_special_tokens=False)
```

REBEL 是 seq2seq 关系抽取器：文本输入，三元组输出，已经是 Wikidata 属性 id。在远程监督数据上微调。标准开放权重基线。

### 步骤 3：带锚定的 LLM 提示抽取

```python
prompt = f"""Extract (subject, relation, object) triples from the text.
For each triple, include the exact character span in the source text.

Text: {text}

Output JSON:
[{{"subject": {{"text": "...", "span": [start, end]}},
   "relation": "...",
   "object": {{"text": "...", "span": [start, end]}}}}, ...]

Only include triples fully supported by the text. No inference beyond what is stated.
"""
```

对照源验证每个返回的片段。拒绝任何 `text[start:end] != triple_entity` 的。这是 AEVS "验证"步骤的最小形式。

### 步骤 4：规范化到封闭本体

```python
RELATION_MAP = {
    "is the CEO of": "P169",       # "chief executive officer"
    "was born in":   "P19",         # "place of birth"
    "founded":        "P112",       # "founded by" (inverted subject/object)
    "works at":       "P108",       # "employer"
}


def canonicalize(relation):
    rel_low = relation.lower().strip()
    if rel_low in RELATION_MAP:
        return RELATION_MAP[rel_low]
    return None   # drop unmapped open relations or route to manual review
```

规范化通常占工程工作的 60-80%。为此预算。

### 步骤 5：构建小型图谱并查询

```python
triples = extract(text)
graph = {}
for s, r, o in triples:
    graph.setdefault(s, []).append((r, o))


def neighbors(node, relation=None):
    return [(r, o) for r, o in graph.get(node, []) if relation is None or r == relation]


print(neighbors("Tim Cook", relation="P108"))    # -> [(P108, Apple)]
```

这是每个 RAG-over-KG 系统的原子。用 RDF 三元组存储（Blazegraph、Virtuoso）、属性图（Neo4j）或向量增强图存储扩展它。

## 陷阱

- **RE 之前的共指。** "He founded Apple"——RE 需要知道"he"是谁。先运行共指（第 24 课）。
- **实体规范化。** "Apple Inc"和"Apple"必须解析到同一节点。先实体链接（第 25 课）。
- **幻觉三元组。** LLM 发射文本不支持的三元组。强制片段验证。
- **关系规范化漂移。** 开放 IE 关系不一致（"was born in"、"came from"、"is a native of"）。合并到规范 id 或图谱不可查询。
- **时间错误。** "Tim Cook is CEO of Apple"——现在为真，2005 年为假。许多关系有时间限制。使用限定符（`P580` 开始时间、`P582` 结束时间 in Wikidata）。
- **领域不匹配。** REBEL 在 Wikipedia 上训练。法律、医学和科学文本通常需要领域微调的 RE 模型。

## 实际应用

2026 年技术栈：

| 情况 | 选择 |
|------|------|
| 快速生产，通用领域 | REBEL 或 LlamaPred 配合 Wikidata 规范化 |
| 领域特定（生物医学、法律） | SciREX 风格领域微调 + 自定义本体 |
| LLM 提示，审计输出 | AEVS 管道：锚定 → 抽取 → 验证 → 补充 |
| 高量新闻 IE | 基于模式 + 监督混合 |
| 从零构建 KG | 开放 IE + 手工规范化通道 |
| 时间 KG | 带限定符抽取（开始/结束时间、时间点） |

集成模式：NER → 共指 → 实体链接 → 关系抽取 → 本体映射 → 图谱加载。每个阶段都是潜在的质量门。

## 交付成果

保存为 `outputs/skill-re-designer.md`：

```markdown
---
name: re-designer
description: 设计带来源和规范化的关系抽取管道。
version: 1.0.0
phase: 5
lesson: 26
tags: [nlp, relation-extraction, knowledge-graph]
---

给定语料库（领域、语言、量）和下游用途（KG-RAG、分析、合规），输出：

1. 抽取器。基于模式/监督/LLM/AEVS 混合。与精确 vs 召回目标相关的理由。
2. 本体。封闭属性列表（Wikidata / 领域）或开放 IE 带规范化通道。
3. 来源。每个三元组带源片段 + 文档 id。审计不可协商。
4. 合并策略。规范实体 id + 关系 id + 时间限定符；去重策略。
5. 评估。200 个手工标注三元组上的精确/召回 + LLM 抽取样本上的幻觉率。

拒绝任何没有片段验证（源来源）的基于 LLM 的 RE 管道。拒绝开放 IE 输出流入生产图谱而没有规范化。标记没有时间限定符的时间关系管道（雇主、配偶、职位）。
```

## 练习

1. **简单。** 在 5 个新闻文章句子上运行 `code/main.py` 中的模式抽取器。手动检查精确率。
2. **中等。** 在相同句子上使用 REBEL（或小型 LLM）。比较三元组。哪个抽取器精确率更高？召回率更高？
3. **困难。** 构建 AEVS 管道：用 LLM 抽取 + 对照源验证片段。在验证步骤前后测量 50 个 Wikipedia 风格句子上的幻觉率。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Triple | 主语-关系-宾语 | KG 的原子单元的 `(s, r, o)` 元组。 |
| Open IE | 抽取任何内容 | 开放词汇关系短语；高召回，低精确。 |
| Closed ontology | 固定模式 | 关系类型的有界集合（Wikidata、UMLS、FIBO）。 |
| Canonicalization | 归一化一切 | 将表面名称/关系映射到规范 id。 |
| AEVS | 有根据的抽取 | 锚定-抽取-验证-补充管道（2026）。 |
| Provenance | 真实来源链接 | 每个三元组带文档 id + 源字符片段。 |
| Distant supervision | 廉价标签 | 将文本与现有 KG 对齐以创建训练数据。 |

## 延伸阅读

- [Mintz et al. (2009). Distant supervision for relation extraction without labeled data](https://www.aclweb.org/anthology/P09-1113.pdf) — 远程监督论文。
- [Huguet Cabot, Navigli (2021). REBEL: Relation Extraction By End-to-end Language generation](https://aclanthology.org/2021.findings-emnlp.204.pdf) — seq2seq RE 主力。
- [Wadden et al. (2019). Entity, Relation, and Event Extraction with Contextualized Span Representations (DyGIE++)](https://arxiv.org/abs/1909.03546) — 联合 IE。
- [AEVS — Anchor-Extraction-Verification-Supplement framework](https://www.mdpi.com/2073-431X/15/3/178) — 2026 年幻觉缓解设计。
- [Wikidata SPARQL tutorial](https://www.wikidata.org/wiki/Wikidata:SPARQL_tutorial) — 经典图谱查询。
