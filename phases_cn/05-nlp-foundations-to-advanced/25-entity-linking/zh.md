# 实体链接与消歧

> NER 找到了"Paris"。实体链接决定：法国巴黎？帕丽斯·希尔顿？德克萨斯巴黎？（特洛伊王子）巴黎？没有链接，你的知识图谱保持模糊。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 5 · 06 (NER), 阶段 5 · 24 (共指消解)
**时间：** ~60 分钟

## 问题描述

一个句子写道："Jordan beat the press。"你的 NER 将"Jordan"标记为 PERSON。很好。但*哪个* Jordan？

- Michael Jordan（篮球）？
- Michael B. Jordan（演员）？
- Michael I. Jordan（伯克利 ML 教授——是的，这种混淆在 ML 论文中是真实的）？
- Jordan（国家）？
- Jordan（希伯来语名字）？

实体链接（EL）将每个提及解析到知识库中的唯一条目：Wikidata、Wikipedia、DBpedia 或你的领域 KB。两个子任务：

1. **候选生成。** 给定"Jordan"，哪些 KB 条目是合理的？
2. **消歧。** 给定上下文，哪个候选是正确的？

两个步骤都可学习。都有基准。组合管道已经稳定了十年——变化的是消歧器的质量。

## 核心概念

![实体链接管道：提及 → 候选 → 消歧实体](../assets/entity-linking.svg)

**候选生成。** 给定提及表面形式（"Jordan"），在别名索引中查找候选。Wikipedia 别名词典覆盖大多数命名实体："JFK" → John F. Kennedy、Jacqueline Kennedy、JFK 机场、JFK（电影）。典型索引每个提及返回 10-30 个候选。

**消歧：三种方法。**

1. **先验 + 上下文（Milne & Witten，2008）。** `P(entity | mention) × context-similarity(entity, text)`。效果好、快速、无需训练。
2. **基于嵌入（ESS / REL / Blink）。** 编码提及 + 上下文。编码每个候选的描述。选择最大余弦。2020-2024 年的默认。
3. **生成式（GENRE，2021；基于 LLM，2023+）。** 逐字符解码实体的规范名称。约束到有效实体名称的 trie，输出保证是有效 KB id。

**端到端 vs 管道。** 现代模型（ELQ、BLINK、ExtEnD、GENRE）一次运行 NER + 候选生成 + 消歧。管道系统在生产中仍占主导，因为你可以交换组件。

### 两个测量

- **提及召回率（候选生成）。** 正确 KB 条目出现在候选列表中的黄金提及比例。整个管道的底线。
- **消歧准确率 / F1。** 给定正确候选，top-1 正确的频率。

始终报告两者。在 80% 候选召回率上有 99% 消歧的系统是 80% 的管道。

## 动手实践

### 步骤 1：从 Wikipedia 重定向构建别名索引

```python
alias_to_entities = {
    "jordan": ["Q41421 (Michael Jordan)", "Q810 (Jordan, country)", "Q254110 (Michael B. Jordan)"],
    "paris":  ["Q90 (Paris, France)", "Q663094 (Paris, Texas)", "Q55411 (Paris Hilton)"],
    "apple":  ["Q312 (Apple Inc.)", "Q89 (apple, fruit)"],
}
```

Wikipedia 别名数据：约 18M（别名, 实体）对。从 Wikidata 转储下载。存储为倒排索引。

### 步骤 2：基于上下文的消歧

```python
def disambiguate(mention, context, alias_index, entity_desc):
    candidates = alias_index.get(mention.lower(), [])
    if not candidates:
        return None, 0.0
    context_words = set(tokenize(context))
    best, best_score = None, -1
    for entity_id in candidates:
        desc_words = set(tokenize(entity_desc[entity_id]))
        union = len(context_words | desc_words)
        score = len(context_words & desc_words) / union if union else 0.0
        if score > best_score:
            best, best_score = entity_id, score
    return best, best_score
```

Jaccard 重叠是玩具。用嵌入上的余弦相似度替换（见 `code/main.py` 步骤 2 的 transformer 版本）。

### 步骤 3：基于嵌入（BLINK 风格）

```python
from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed_mention(text, mention_span):
    start, end = mention_span
    marked = f"{text[:start]} [MENTION] {text[start:end]} [/MENTION] {text[end:]}"
    return encoder.encode([marked], normalize_embeddings=True)[0]

def embed_entity(entity_id, description):
    return encoder.encode([f"{entity_id}: {description}"], normalize_embeddings=True)[0]
```

索引时，嵌入每个 KB 实体一次。查询时，嵌入提及 + 上下文一次，对候选池点积，选择最大值。

### 步骤 4：生成式实体链接（概念）

GENRE 逐字符解码实体的 Wikipedia 标题。约束解码（见第 20 课）确保只能输出有效标题。与 KB 支持的 trie 紧密集成。现代后代是 REL-GEN 和带结构化输出的 LLM 提示 EL。

```python
prompt = f"""Text: {text}
Mention: {mention}
List the best Wikipedia title for this mention.
Respond with JSON: {{"title": "..."}}"""
```

与白名单（Outlines `choice`）结合，这是 2026 年最简单的 EL 管道。

### 步骤 5：在 AIDA-CoNLL 上评估

AIDA-CoNLL 是标准 EL 基准：1,393 篇 Reuters 文章，34k 提及，Wikipedia 实体。报告 KB 内准确率（`P@1`）和 KB 外 NIL 检测率。

## 陷阱

- **NIL 处理。** 一些提及不在 KB 中（新兴实体、不知名的人）。系统必须预测 NIL 而不是猜测错误实体。单独测量。
- **提及边界错误。** 上游 NER 遗漏部分片段（"Bank of America"仅标记为"Bank"）。EL 召回率下降。
- **流行度偏差。** 训练系统过度预测频繁实体。ML 论文中"Michael I. Jordan"的提及通常链接到篮球 Jordan。
- **跨语言 EL。** 将中文文本中的提及映射到英语 Wikipedia 实体。需要多语言编码器或翻译步骤。
- **KB 过时。** 新公司、事件、人员不在去年的 Wikipedia 转储中。生产管道需要刷新循环。

## 实际应用

2026 年技术栈：

| 情况 | 选择 |
|------|------|
| 通用英语 + Wikipedia | BLINK 或 REL |
| 跨语言，KB = Wikipedia | mGENRE |
| LLM 友好，少量提及/天 | 提示 Claude/GPT-4 配合候选列表 + 约束 JSON |
| 领域特定 KB（医学、法律） | 自定义 BERT 配合 KB 感知检索 + 领域 AIDA 风格集微调 |
| 极低延迟 | 仅精确匹配先验（Milne-Witten 基线） |
| 研究 SOTA | GENRE / ExtEnD / 生成式 LLM-EL |

2026 年发布的生产模式：NER → 共指 → 每个提及的 EL → 将聚类折叠为每个聚类一个规范实体。输出：文档中每个实体一个 KB id，而不是每个提及一个。

## 交付成果

保存为 `outputs/skill-entity-linker.md`：

```markdown
---
name: entity-linker
description: 设计实体链接管道——KB、候选生成器、消歧器、评估。
version: 1.0.0
phase: 5
lesson: 25
tags: [nlp, entity-linking, knowledge-graph]
---

给定用例（领域 KB、语言、量、延迟预算），输出：

1. 知识库。Wikidata / Wikipedia / 自定义 KB。版本日期。刷新节奏。
2. 候选生成器。别名索引、嵌入或混合。目标提及召回率 @ K。
3. 消歧器。先验 + 上下文、基于嵌入、生成式或 LLM 提示。
4. 策略。top 分数阈值、分类器或显式 NIL 候选。
5. 评估。提及召回率 @ 30、top-1 准确率、保留集上的 NIL 检测 F1。

拒绝任何没有提及召回率基线的 EL 管道（你无法在不知道候选生成是否浮现正确实体的情况下评估消歧器）。拒绝任何使用 LLM 提示 EL 而没有约束输出到有效 KB id 的管道。标记流行度偏差影响少数实体（例如名称冲突）而没有领域微调的系统。
```

## 练习

1. **简单。** 在 10 个模糊提及（Paris、Jordan、Apple）上实现 `code/main.py` 中的先验+上下文消歧器。手动标注正确实体。测量准确率。
2. **中等。** 用句子转换器编码 50 个模糊提及。嵌入每个候选的描述。比较基于嵌入的消歧与 Jaccard 上下文重叠。
3. **困难。** 构建 1k 实体的领域 KB（例如你公司的员工 + 产品）。实现端到端 NER + EL。在 100 个保留句子上测量精确和召回。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Entity linking (EL) | 链接到 Wikipedia | 将提及映射到唯一 KB 条目。 |
| Candidate generation | 可能是谁？ | 返回合理 KB 条目的简短列表。 |
| Disambiguation | 选择正确的 | 使用上下文对候选评分，选择获胜者。 |
| Alias index | 查找表 | 从表面形式 → 候选实体的映射。 |
| NIL | 不在 KB 中 | 显式预测没有 KB 条目匹配。 |
| KB | 知识库 | Wikidata、Wikipedia、DBpedia 或你的领域 KB。 |
| AIDA-CoNLL | 基准 | 1,393 篇带黄金实体链接的 Reuters 文章。 |

## 延伸阅读

- [Milne, Witten (2008). Learning to Link with Wikipedia](https://www.cs.waikato.ac.nz/~ihw/papers/08-DM-IHW-LearningToLinkWithWikipedia.pdf) — 基础性的先验+上下文方法。
- [Wu et al. (2020). Zero-shot Entity Linking with Dense Entity Retrieval (BLINK)](https://arxiv.org/abs/1911.03814) — 基于嵌入的主力。
- [De Cao et al. (2021). Autoregressive Entity Retrieval (GENRE)](https://arxiv.org/abs/2010.00904) — 带约束解码的生成式 EL。
- [Hoffart et al. (2011). Robust Disambiguation of Named Entities in Text (AIDA)](https://www.aclweb.org/anthology/D11-1072.pdf) — 基准论文。
- [REL: An Entity Linker Standing on the Shoulders of Giants (2020)](https://arxiv.org/abs/2006.01969) — 开放生产堆栈。
