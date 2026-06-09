# 共指消解

> "她给他打了电话。他没接。医生在吃午饭。"三个指代指向两个人，没人被命名。共指消解弄清楚谁是谁。

**类型：** 学习
**语言：** Python
**前置课程：** 阶段 5 · 06 (NER), 阶段 5 · 07 (词性标注与句法分析)
**时间：** ~60 分钟

## 问题描述

从一篇 300 字文章中提取 Apple Inc. 的每个提及。当文章说"Apple"时很容易。当它说"这家公司"、"他们"、"库比蒂诺的科技巨头"或"乔布斯的公司"时就难了。如果不将这些提及解析到同一实体，你的 NER 管道会遗漏 60-80% 的提及。

共指消解将每个指代同一现实世界实体的表达链接到一个聚类。它是表面级 NLP（NER、句法分析）和下游语义（IE、QA、摘要、KG）之间的粘合剂。

为什么在 2026 年仍然重要：

- 摘要："CEO 宣布..."与"Tim Cook 宣布..."——摘要应命名 CEO。
- 问答："她给谁打了电话？"需要解析"她"。
- 信息抽取：知识图谱中"PER1 创立了 Apple"和"Jobs 创立了 Apple"作为单独条目是错误的。
- 多文档 IE：跨关于同一事件的文章合并提及是跨文档共指。

## 核心概念

![共指聚类：提及 → 实体](../assets/coref.svg)

**任务。** 输入：文档。输出：提及（片段）的聚类，每个聚类指代一个实体。

**提及类型。**

- **命名实体。** "Tim Cook"
- **名词性。** "CEO"、"公司"
- **代词性。** "he"、"she"、"they"、"it"
- **同位语。** "Tim Cook, Apple 的 CEO,"

**架构。**

1. **基于规则（Hobbs，1978）。** 基于语法树的代词解析，使用语法规则。好的基线。在代词上出奇地难击败。
2. **提及对分类器。** 对每对提及 (m_i, m_j)，预测它们是否共指。通过传递闭包聚类。2016 年前的标准。
3. **提及排序。** 对每个提及，排序候选先行词（包括"无先行词"）。选择 top。
4. **基于片段的端到端（Lee et al., 2017）。** Transformer 编码器。枚举所有长度上限内的候选片段。预测提及分数。预测每个片段的先行词概率。贪心聚类。现代默认。
5. **生成式（2024+）。** 提示 LLM："列出本文中每个代词及其先行词。"在简单案例上效果好，在长文档和稀有指代上挣扎。

**评估指标。** 五个标准指标（MUC、B³、CEAF、BLANC、LEA），因为没有单一指标能捕获聚类质量。报告前三个的平均值作为 CoNLL F1。2026 年 CoNLL-2012 上的最先进：约 83 F1。

**已知难题。**

- 指代数页前引入实体的限定描述。
- 桥接回指（"轮子" → 先前提到的汽车）。
- 中文和日语中的零回指。
- 下指（代词在指代前）："当**她**走进来时，Mary 微笑了。"

## 动手实践

### 步骤 1：预训练神经共指（AllenNLP / spaCy-experimental）

```python
import spacy
nlp = spacy.load("en_coreference_web_trf")   # experimental model
doc = nlp("Apple announced new products. The company said they would ship soon.")
for cluster in doc._.coref_clusters:
    print(cluster, "->", [m.text for m in cluster])
```

在较长文档上，你会得到类似：
- 聚类 1：[Apple, The company, they]
- 聚类 2：[new products]

### 步骤 2：基于规则的代词解析器（教学）

见 `code/main.py` 的 stdlib-only 实现：

1. 提取提及：命名实体（大写片段）、代词（字典查找）、限定描述（"the X"）。
2. 对每个代词，查看前 K 个提及并按以下评分：
   - 性/数一致（启发式）
   - 最近性（更近获胜）
   - 句法角色（优先主语）
3. 链接最高分的先行词。

无法与神经模型竞争。但它展示了搜索空间和端到端模型必须做出的决策。

### 步骤 3：使用 LLM 进行共指

```python
prompt = f"""Text: {text}

List every pronoun and noun phrase that refers to a person or company.
Cluster them by what they refer to. Output JSON:
[{{"entity": "Apple", "mentions": ["Apple", "the company", "it"]}}, ...]
"""
```

两个需要关注的失败模式。首先，LLM 过度合并（"him"和"her"指代两个不同的人）。其次，LLM 在长文档中静默丢弃提及。始终用片段偏移检查验证。

### 步骤 4：评估

标准 conll-2012 脚本计算 MUC、B³、CEAF-φ4 并报告平均值。对于内部评估，从标注测试集上的片段级精确和召回开始，然后添加提及链接 F1。

## 陷阱

- **单例爆炸。** 一些系统将每个提及报告为自己的聚类。B³ 宽容。MUC 惩罚这个。始终检查所有三个指标。
- **长上下文中的代词。** 在超过 2,000 token 的文档上性能下降约 15 F1。仔细分块。
- **性别假设。** 硬编码性别规则在非二元指代、组织、动物上失败。使用学习模型或中性评分。
- **长文档上的 LLM 漂移。** 单次 API 调用无法可靠地跨 50+ 段落聚类提及。使用滑动窗口 + 合并。

## 实际应用

2026 年技术栈：

| 情况 | 选择 |
|------|------|
| 英语，单文档 | `en_coreference_web_trf`（spaCy-experimental）或 AllenNLP 神经共指 |
| 多语言 | 在 OntoNotes 或 Multilingual CoNLL 上训练的 SpanBERT / XLM-R |
| 跨文档事件共指 | 专门的端到端模型（2025-26 SOTA） |
| 快速 LLM 基线 | GPT-4o / Claude 配合结构化输出共指提示 |
| 生产对话系统 | 基于规则回退 + 神经为主 + 关键槽人工审查 |

2026 年发布的集成模式：先运行 NER，运行共指，将共指聚类合并到 NER 实体。下游任务看到每个聚类一个实体，而不是每个提及一个。

## 交付成果

保存为 `outputs/skill-coref-picker.md`：

```markdown
---
name: coref-picker
description: 选择共指方法、评估计划和集成策略。
version: 1.0.0
phase: 5
lesson: 24
tags: [nlp, coref, information-extraction]
---

给定用例（单文档/多文档、领域、语言），输出：

1. 方法。基于规则/神经基于片段/LLM 提示/混合。一句话原因。
2. 模型。如果是神经的，命名检查点。
3. 集成。操作顺序：分词 → NER → 共指 → 下游任务。
4. 评估。保留集上的 CoNLL F1（MUC + B³ + CEAF-φ4 平均）+ 20 个文档上的人工聚类审查。

拒绝在没有滑动窗口合并的情况下对超过 2,000 token 的文档使用纯 LLM 共指。拒绝任何没有提及级精确-召回报告的共指管道。标记在人口多样化文本中部署的性别启发式系统。
```

## 练习

1. **简单。** 在 5 个手工段落上运行 `code/main.py` 中的基于规则解析器。与真实情况比较提及链接准确率。
2. **中等。** 在新闻文章上使用预训练神经共指模型。与你自己的人工标注比较聚类。它在哪里失败了？
3. **困难。** 构建共指增强的 NER 管道：先 NER，然后通过共指聚类合并。在 100 篇文章上测量相对于仅 NER 的实体覆盖率改进。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Mention | 一个指代 | 指代实体的文本片段（名称、代词、名词短语）。 |
| Antecedent | "it"指代什么 | 后一个提及与之共指的更早提及。 |
| Cluster | 实体的提及 | 都指代同一现实世界实体的提及集合。 |
| Anaphora | 后向指代 | 后一个提及指代更早的（"he" → "John"）。 |
| Cataphora | 前向指代 | 更早提及指代更后面的（"When he arrived, John..."）。 |
| Bridging | 隐式指代 | "我买了一辆车。轮子很坏。"（那辆车的轮子。） |
| CoNLL F1 | 排行榜上的数字 | MUC、B³、CEAF-φ4 F1 分数的平均值。 |

## 延伸阅读

- [Jurafsky & Martin, SLP3 Ch. 26 — Coreference Resolution and Entity Linking](https://web.stanford.edu/~jurafsky/slp3/26.pdf) — 经典教科书章节。
- [Lee et al. (2017). End-to-end Neural Coreference Resolution](https://arxiv.org/abs/1707.07045) — 基于片段的端到端。
- [Joshi et al. (2020). SpanBERT](https://arxiv.org/abs/1907.10529) — 改进共指的预训练。
- [Pradhan et al. (2012). CoNLL-2012 Shared Task](https://aclanthology.org/W12-4501/) — 基准。
- [Hobbs (1978). Resolving Pronoun References](https://www.sciencedirect.com/science/article/pii/0024384178900064) — 基于规则的经典。
